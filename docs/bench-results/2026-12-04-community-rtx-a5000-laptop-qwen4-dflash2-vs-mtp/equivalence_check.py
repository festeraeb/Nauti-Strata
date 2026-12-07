#!/usr/bin/env python3
"""Do two drafter settings give the same text? Five fixed prompts, temperature 0, thinking off.

Run it once against each server setting (DFlash2, MTP, no draft), each time on a freshly started server:

    python equivalence_check.py run  --url http://127.0.0.1:8080 --out dflash2.json [--api-key KEY or STRATA_KEY]
    python equivalence_check.py compare dflash2.json mtp.json nodraft.json

`run` sends the prompts one after the other as plain (non-streamed) chat requests with the benchmark's own request settings
(temperature 0, thinking off, up to 256 new tokens) and saves each answer. `compare` says, per prompt, whether the answers are
identical and where the first difference is. This checks the text only; it is a small check on five prompts, not a proof.
"""
import argparse
import hashlib
import json
import os
import sys
import urllib.request

PROMPTS = (
    "Write a Python function that merges two sorted lists into one sorted list, with a docstring and two tests.",
    "Explain in two paragraphs how a refrigerator moves heat from inside to outside.",
    "List ten practical tips for learning a new language as an adult, one sentence each.",
    "A train leaves a station at 60 km/h. A second train leaves the same station 30 minutes later at 90 km/h on the same track. "
    "After how many hours of the first train's travel does the second one catch up? Show the steps.",
    "Write a SQL query that returns the three customers with the highest total order value, from the tables "
    "customers(id, name) and orders(id, customer_id, total).",
)


def ask(url, key, prompt, max_tokens):
    body = {
        "model": "strata", "stream": False, "max_tokens": max_tokens, "temperature": 0,
        "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": prompt}],
    }
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + key} if key else {})})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())


def run(a):
    key = a.api_key or os.environ.get("STRATA_KEY", "")
    out = []
    for i, p in enumerate(PROMPTS):
        d = ask(a.url, key, p, a.max_tokens)
        ch = d["choices"][0]
        text = (ch.get("message") or {}).get("content") or ""
        out.append({"prompt": i, "finish_reason": ch.get("finish_reason"),
                    "completion_tokens": (d.get("usage") or {}).get("completion_tokens"),
                    "sha256": hashlib.sha256(text.encode()).hexdigest()[:16], "text": text})
        print(f"prompt {i}: {out[-1]['completion_tokens']} tokens, {out[-1]['finish_reason']}, {out[-1]['sha256']}")
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"max_tokens": a.max_tokens, "answers": out}, f, indent=1, ensure_ascii=False)


def compare(a):
    runs = []
    for p in a.files:
        with open(p, encoding="utf-8") as f:
            runs.append((os.path.basename(p), json.load(f)["answers"]))
    same_all = True
    for i in range(len(PROMPTS)):
        texts = [r[1][i]["text"] for r in runs]
        if all(t == texts[0] for t in texts):
            print(f"prompt {i}: identical in all {len(runs)} files ({runs[0][1][i]['completion_tokens']} tokens)")
            continue
        same_all = False
        base = texts[0]
        for (name, ans), t in list(zip(runs, texts))[1:]:
            if t == base:
                continue
            k = next((j for j, (x, y) in enumerate(zip(base, t)) if x != y), min(len(base), len(t)))
            print(f"prompt {i}: {name} differs from {runs[0][0]} at character {k} "
                  f"({runs[0][1][i]['completion_tokens']} against {ans[i]['completion_tokens']} tokens)")
    print("all identical" if same_all else "some answers differ")
    return 0 if same_all else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--url", default="http://127.0.0.1:8080")
    r.add_argument("--api-key", default="")
    r.add_argument("--max-tokens", type=int, default=256)
    r.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("files", nargs="+")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a)
        return 0
    return compare(a)


if __name__ == "__main__":
    sys.exit(main())
