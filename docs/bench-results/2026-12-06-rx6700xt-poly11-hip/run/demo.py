"""demo.py - the same 5 fixed prompts (demo/prompts.json) sent to an OpenAI-compatible server at its default thinking
(no reasoning/thinking/max_tokens fields sent; temperature 0). Saves each full reply: reasoning and answer separately,
tool calls, token counts (server usage), first-token and total time (client clock)."""
import argparse, json, os, re, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True); ap.add_argument("--prompts", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--api-key", default=""); ap.add_argument("--timeout", type=float, default=1800)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
P = json.load(open(a.prompts))
summary = []
for p in P["prompts"]:
    body = {"model": "strata", "messages": [{"role": "user", "content": p["prompt"]}], "stream": True, "temperature": 0,
            "stream_options": {"include_usage": True}}
    if p.get("tools"): body["tools"] = P["tools"]
    h = {"Content-Type": "application/json"}
    if a.api_key: h["Authorization"] = "Bearer " + a.api_key
    req = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(), h)
    t0 = time.time(); first = None; reasoning = []; content = []; tools = {}; usage = None; finish = None; err = ""
    try:
        with urllib.request.urlopen(req, timeout=a.timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: ") or line == "data: [DONE]": continue
                ev = json.loads(line[6:])
                if ev.get("usage"): usage = ev["usage"]
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    rs = d.get("reasoning_content") or d.get("reasoning") or ""
                    if rs or d.get("content") or d.get("tool_calls"):
                        if first is None: first = time.time() - t0
                    if rs: reasoning.append(rs)
                    if d.get("content"): content.append(d["content"])
                    for tc in d.get("tool_calls") or []:
                        e = tools.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                        f = tc.get("function") or {}
                        e["name"] += f.get("name") or ""; e["arguments"] += f.get("arguments") or ""
                    if ch.get("finish_reason"): finish = ch["finish_reason"]
    except Exception as e:
        err = repr(e)
    total = time.time() - t0
    rtxt = "".join(reasoning); ctxt = "".join(content)
    m = re.match(r"(?s)\s*<think>(.*?)</think>\s*(.*)", ctxt)  # a server that sends thinking inline
    if m and not rtxt: rtxt, ctxt = m.group(1), m.group(2)
    u = usage or {}
    det = (u.get("completion_tokens_details") or {})
    rec = {"id": p["id"], "kind": p["kind"], "finish_reason": finish, "error": err, "first_token_s": round(first, 2) if first else None,
           "total_s": round(total, 2), "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
           "reasoning_tokens": det.get("reasoning_tokens"), "reasoning_chars": len(rtxt), "answer_chars": len(ctxt),
           "tool_calls": list(tools.values()),
           "decode_tok_s": round(u["completion_tokens"] / (total - first), 2) if u.get("completion_tokens") and first and total > first else None}
    summary.append(rec)
    with open(f"{a.out}/{p['id']}.json", "w") as f: json.dump({**rec, "reasoning": rtxt, "answer": ctxt, "usage": usage}, f, indent=1)
    with open(f"{a.out}/{p['id']}.txt", "w") as f:
        f.write(f"PROMPT ({p['kind']}):\n{p['prompt']}\n\n--- REASONING ({rec['reasoning_tokens']} tokens per server, {len(rtxt)} chars) ---\n{rtxt}\n\n"
                f"--- ANSWER ({len(ctxt)} chars) ---\n{ctxt}\n\n--- TOOL CALLS ---\n{json.dumps(rec['tool_calls'], indent=1)}\n\n"
                f"--- STATS ---\nprompt_tokens {rec['prompt_tokens']}  completion_tokens {rec['completion_tokens']}  first_token {rec['first_token_s']} s  "
                f"total {rec['total_s']} s  decode {rec['decode_tok_s']} tok/s  finish {finish}  error {err}\n")
    print(f"{p['id']}: finish={finish} first={rec['first_token_s']}s total={rec['total_s']}s completion={rec['completion_tokens']} "
          f"reasoning={rec['reasoning_tokens']} answer_chars={len(ctxt)} tools={len(tools)} {err}", flush=True)
json.dump(summary, open(f"{a.out}/demo-summary.json", "w"), indent=1)
bad = [s["id"] for s in summary if s["error"] or (not s["answer_chars"] and not s["tool_calls"])]
print("EMPTY_OR_ERROR:", ",".join(bad) if bad else "none")
