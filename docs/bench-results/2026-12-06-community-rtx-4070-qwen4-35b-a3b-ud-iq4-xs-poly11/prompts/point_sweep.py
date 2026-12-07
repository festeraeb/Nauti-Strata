"""Four-point speed sweep, shaped like the RX 7600 XT report (#485).

Sends one chat completion per target prompt length (43 / 138 / 841 / 3235
tokens), 16 output tokens, reasoning off, and prints the engine timings.
A unique random prefix per request keeps the prompt cache from turning the
prefill into a cache hit; `cache_n` is reported so that can be checked.

Usage: python point_sweep.py <out.csv> [base_url]
"""
import csv
import json
import random
import string
import sys
import time
import urllib.request

OUT = sys.argv[1]
BASE = sys.argv[2] if len(sys.argv) > 2 else 'http://127.0.0.1:8080'
TARGETS = [43, 138, 841, 3235]
SENT = ("The quick brown fox jumps over the lazy dog while the engine keeps "
        "its expert cache warm and the router picks the next token. ")
MODEL = 'qwen4-35b-a3b-ud-iq4_xs'

rows = []
raw_all = []
for target in TARGETS:
    prefix = '[probe %s] ' % ''.join(random.choices(string.ascii_lowercase + string.digits, k=16))
    # Approximate repeats; the actual count comes back in usage.prompt_tokens.
    # The short point is just the unique prefix plus one sentence.
    if target <= 50:
        repeats = 0
    elif target <= 200:
        repeats = int(target * 3.6 / len(SENT)) + 1
    else:
        repeats = int(target * 4.8 / len(SENT)) + 1
    text = prefix + SENT * repeats
    body = {
        'model': MODEL,
        'messages': [{'role': 'user', 'content': text}],
        'max_tokens': 16,
        'temperature': 0.7,
        'top_p': 0.8,
        'top_k': 20,
        'reasoning_effort': 'none',
        'stream': False,
    }
    req = urllib.request.Request(
        BASE + '/v1/chat/completions',
        data=json.dumps(body).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        data = json.loads(r.read())
    wall = time.time() - t0
    t = data.get('timings') or {}
    u = data.get('usage') or {}
    row = {
        'target': target,
        'prompt_n': u.get('prompt_tokens'),
        'cache_n': t.get('cache_n'),
        'prompt_ms': t.get('prompt_ms'),
        'prefill_tps': t.get('prompt_per_second'),
        'out_n': u.get('completion_tokens'),
        'decode_ms': t.get('predicted_ms'),
        'decode_tps': t.get('predicted_per_second'),
        'draft_n': t.get('draft_n'),
        'draft_accepted': t.get('draft_n_accepted'),
        'wall_s': round(wall, 1),
    }
    rows.append(row)
    raw_all.append({'request': {'target': target, 'prompt_chars': len(text)}, 'response': data})
    print('ROW|%s' % json.dumps(row, ensure_ascii=False), flush=True)

with open(OUT, 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
with open(OUT + '.raw.json', 'w', encoding='utf-8') as f:
    json.dump(raw_all, f, ensure_ascii=False, indent=1)
print('WROTE|%s' % OUT)
