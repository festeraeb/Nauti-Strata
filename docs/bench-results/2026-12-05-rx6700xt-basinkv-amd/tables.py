"""Recompute the tables in tables.md from the raw files in this folder.

The speed and recall tables come from <config>/A/*.json (polystrata.py benchmark) and NEEDLE.csv, as before. The
Results table of the report template in docs/COMMUNITY_BENCHMARKS.md is recomputed from the same A/*.json, with the
reused tokens from the engine's own per-request lines (<config>/engine-requests.csv). It checks:
- every A request against its engine-requests.csv row (prompt tokens, prefill and decode speed, generated tokens);
- the medians against SUMMARY.csv and context-ramp/SUMMARY.csv;
- that README.md carries the template table unchanged.

Run: python tables.py   (writes tables.md next to this file; the checks go to stderr; exit 1 on a mismatch)
"""
import json, glob, csv, statistics as st, sys, os

_out = []
_print = print


def print(*a, file=None, **k):   # the tables go to tables.md, the checks to stderr
    if file is not None:
        return _print(*a, file=file, **k)
    _out.append(" ".join(str(x) for x in a))


HERE = os.path.dirname(os.path.abspath(__file__))
E = sys.argv[1] if len(sys.argv) > 1 else (os.path.join(HERE, "export") if os.path.isdir(os.path.join(HERE, "export")) else HERE)
CF = {"q4-bkv128k": "Qwen4-35B-A3B UD-Q4_K_XL, BasinKV", "q4-128k": "Qwen4-35B-A3B UD-Q4_K_XL, plain",
      "q36-bkv128k": "Qwen3.6-35B-A3B UD-Q4_K_M, BasinKV", "q36-128k": "Qwen3.6-35B-A3B UD-Q4_K_M, plain"}
def rng(v, f="{:,.1f}"):
    return f.format(v[0]) if len(v) == 1 else f"{f.format(st.median(v))} ({f.format(min(v))}–{f.format(max(v))})"
# ---- report-template Results table
TEMPLATE_HEAD = ["| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | "
                 "Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |",
                 "| --- | ---: | ---: | ---: | ---: | --- | --- | --- |"]
R0 = sys.argv[2] if len(sys.argv) > 2 else f"{E}/context-ramp"
TC = [("q4-bkv128k", E, "Qwen4 UD-Q4_K_XL, BasinKV, 128K context"), ("q4-128k", E, "Qwen4 UD-Q4_K_XL, plain, 128K context"),
      ("q4-bkv196k", R0, "Qwen4 UD-Q4_K_XL, BasinKV, 196K context"), ("q4-bkv262k", R0, "Qwen4 UD-Q4_K_XL, BasinKV, 262K context"),
      ("q4-262k", R0, "Qwen4 UD-Q4_K_XL, plain, 262K context"),
      ("q36-bkv128k", E, "Qwen3.6 UD-Q4_K_M, BasinKV, 128K context"), ("q36-128k", E, "Qwen3.6 UD-Q4_K_M, plain, 128K context")]


def tfmt(v, f):
    if not v:
        return "not measured"
    if len(v) == 1:
        return f.format(v[0])
    return f"{f.format(st.median(v))} ({f.format(min(v))}-{f.format(max(v))})"


tbad, trows = [], []
summ = {(r["config"], r["prompt"]): r for r in csv.DictReader(open(f"{E}/SUMMARY.csv", encoding="utf-8"))}
summ.update({(r["config"], r["prompt"]): r for r in csv.DictReader(open(f"{R0}/SUMMARY.csv", encoding="utf-8"))})
for c, base, label in TC:
    eng = list(csv.DictReader(open(f"{base}/{c}/engine-requests.csv", encoding="utf-8")))
    by = {}
    for f in sorted(glob.glob(f"{base}/{c}/A/*.json")):
        run = os.path.basename(f)[:-len(".json")]
        for r in json.load(open(f, encoding="utf-8"))["runs"]:
            if r["prompt"] == "short":
                continue
            e = [x for x in eng if x["run"] == run and int(x["prompt_tokens"]) == r["prompt_tokens"]]
            if len(e) != 1:
                tbad.append(f"{c} {run}: {len(e)} engine-requests rows for {r['prompt_tokens']} tokens")
                continue
            e = e[0]
            for a, b in (("prefill_tok_s", "prefill_tok_s"), ("decode_tok_s", "decode_tok_s"), ("output_tokens", "generated")):
                if abs(float(r[a]) - float(e[b])) > 1e-9:
                    tbad.append(f"{c} {run} {a}: A {r[a]} vs engine {e[b]}")
            by.setdefault(r["prompt"], []).append((r, int(e["reused"])))
    for prompt in sorted(by, key=lambda k: int(k.split("-")[1])):
        rs = by[prompt]
        R = [r for r, _ in rs]
        trows.append([f"{label}, `--prompt-tokens {prompt.split('-')[1]}`", tfmt([r["prompt_tokens"] for r in R], "{:,}"),
                      tfmt([u for _, u in rs], "{:,}"), tfmt([r["output_tokens"] for r in R], "{:,}"), str(len(R)),
                      tfmt([r["prefill_tok_s"] for r in R], "{:,.1f}"), tfmt([r["decode_tok_s"] for r in R], "{:,.1f}"),
                      tfmt([r["ttft_s"] for r in R], "{:,.2f}")])
        s = summ.get((c, prompt))
        if s is None:
            tbad.append(f"{c} {prompt}: not in SUMMARY.csv")
            continue
        for col, vals, nd in (("prompt_tokens", [r["prompt_tokens"] for r in R], 0), ("ttft_s", [r["ttft_s"] for r in R], 1),
                              ("prefill_tok_s", [r["prefill_tok_s"] for r in R], 1), ("decode_tok_s", [r["decode_tok_s"] for r in R], 1)):
            if round(float(st.median(vals)), nd) != round(float(s[col]), nd):
                tbad.append(f"{c} {prompt} {col}: {st.median(vals)} vs SUMMARY {s[col]}")
        if int(s["n_fresh_loads"]) != len(R):
            tbad.append(f"{c} {prompt}: {len(R)} loads vs SUMMARY {s['n_fresh_loads']}")
template = TEMPLATE_HEAD + ["| " + " | ".join(r) + " |" for r in trows]
readme = os.path.join(HERE, "README.md") if os.path.isfile(os.path.join(HERE, "README.md")) else os.path.join(HERE, "README.draft.md")
if not os.path.isfile(readme) or "\n".join(template) not in open(readme, encoding="utf-8").read():
    tbad.append(f"{os.path.basename(readme)} does not carry the template Results table as written here")
print("#### Report-template Results table (`polystrata.py benchmark`, A/*.json; reused tokens from engine-requests.csv)\n")
for line in template:
    print(line)
print("")
print("#### Speed: `polystrata.py benchmark --prompt-tokens N`, one N per fresh load, median (min–max)\n")
print("| Config | Prompt, tokens | Loads | Prefill, tok/s | TTFT, s | Decode, tok/s | MTP kept |")
print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
for c, name in CF.items():
    rows = {}
    for f in sorted(glob.glob(f"{E}/{c}/A/*.json")):
        for r in json.load(open(f))["runs"]:
            if r["prompt"] != "short":
                rows.setdefault(r["prompt_tokens"], []).append(r)
    for k in sorted(rows):
        rs = rows[k]; off = sum(r["mtp_offered"] for r in rs)
        print(f"| {name} | {k:,} | {len(rs)} | {rng([r['prefill_tok_s'] for r in rs])} | {rng([r['ttft_s'] for r in rs])} | "
              f"{rng([r['decode_tok_s'] for r in rs])} | {sum(r['mtp_accepted'] for r in rs)/off*100:.0f}% |")
print("\n#### Recall: `terminal/tools/needle_bench.py --lengths 32k,64k,128k --depths 10,50,90`\n")
print("| Config | Length (real prompt tokens) | Depths 10 / 50 / 90 % |")
print("| --- | --- | --- |")
N = {}
for r in csv.DictReader(open(f"{E}/NEEDLE.csv")):
    N.setdefault((r["config"], r["length"]), []).append(r)
for (c, l), rs in N.items():
    print(f"| {CF[c]} | {l} ({int(rs[0]['prompt_tokens']):,}) | {' / '.join('found' if r['result']=='FOUND' else r['result'] for r in sorted(rs, key=lambda r:int(r['depth_pct'])))} |")
R = sys.argv[2] if len(sys.argv) > 2 else f"{E}/context-ramp"
RC = {"q4-bkv196k": ("Qwen4-35B-A3B UD-Q4_K_XL, BasinKV", "196,608"), "q4-bkv262k": ("Qwen4-35B-A3B UD-Q4_K_XL, BasinKV", "262,144"),
      "q4-262k": ("Qwen4-35B-A3B UD-Q4_K_XL, plain", "262,144")}
print("\n#### Context ramp (`context-ramp/`): `polystrata.py benchmark --prompt-tokens N`, one fresh load per config, n = 1\n")
print("| Config | Context | Prompt, tokens | Prefill, tok/s | TTFT, s | Decode, tok/s | MTP kept |")
print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
for c, (name, ctx) in RC.items():
    for f in sorted(glob.glob(f"{R}/{c}/A/*.json")):
        for r in json.load(open(f))["runs"]:
            if r["prompt"] != "short":
                print(f"| {name} | {ctx} | {r['prompt_tokens']:,} | {r['prefill_tok_s']:,.1f} | {r['ttft_s']:,.1f} | "
                      f"{r['decode_tok_s']:,.1f} | {r['mtp_accepted']/r['mtp_offered']*100:.0f}% |")
print("\n#### Context ramp recall: `needle_bench.py --depths 50`, one fresh load per config\n")
print("| Config | Context | Length (real prompt tokens) | Depth 50 % |")
print("| --- | ---: | --- | --- |")
for r in csv.DictReader(open(f"{R}/NEEDLE.csv")):
    name, ctx = RC[r["config"]]
    print(f"| {name} | {ctx} | {r['length']} ({int(r['prompt_tokens']):,}) | {'found' if r['result']=='FOUND' else r['result']} |")
with open(os.path.join(HERE, "tables.md"), "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(_out) + "\n")
_print("template table and SUMMARY checks:", "MATCH" if not tbad else tbad, file=sys.stderr)
sys.exit(1 if tbad else 0)
