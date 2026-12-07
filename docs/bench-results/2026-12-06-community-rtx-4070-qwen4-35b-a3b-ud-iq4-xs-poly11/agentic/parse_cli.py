import json, sys, collections, os

path = sys.argv[1]
steps = 0
tok_in = tok_out = tok_reason = 0
reasons = collections.Counter()
tools = collections.Counter()
texts = 0
first = last = None

with open(path, encoding='utf-8-sig') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        ts = ev.get('timestamp')
        if ts:
            first = first or ts
            last = ts
        t = ev.get('type')
        part = ev.get('part') or {}
        if t == 'step_finish':
            steps += 1
            tk = part.get('tokens') or {}
            tok_in += tk.get('input', 0) or 0
            tok_out += tk.get('output', 0) or 0
            tok_reason += tk.get('reasoning', 0) or 0
            reasons[part.get('reason')] += 1
        elif t == 'tool_use':
            tools[part.get('tool')] += 1
        elif t == 'text':
            texts += 1

print('file=%s' % os.path.basename(path))
if first and last:
    print('span_min=%.1f' % ((last - first) / 60000.0))
print('steps=%d texts=%d' % (steps, texts))
print('tokens input=%d output=%d reasoning=%d total_out=%d' % (tok_in, tok_out, tok_reason, tok_out + tok_reason))
print('stop_reasons=%s' % dict(reasons))
print('tools=%s' % dict(tools))
