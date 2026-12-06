"""Recompute the tables in tables.md from the raw JSON in this folder and check them against SUMMARY.csv.

It also writes the Results table of the report template in docs/COMMUNITY_BENCHMARKS.md from each
<config>/B-strata_bench/results.json, checks it against the table strata_bench.py wrote into the README.md beside it,
and checks that this folder's README.md carries it unchanged.

Run: python tables.py   (writes tables.md next to this file; the checks go to stderr; exit 1 on a mismatch)
"""
import json, glob, csv, statistics as st, re, sys, os
import statistics

# ---- Report-template Results table (docs/COMMUNITY_BENCHMARKS.md), from strata_bench.py's results.json
# Every cell is recomputed from the individual requests in results.json, with the statistics strata_bench.py uses
# (median and range over the requests that returned a token, rounded to 3 places before printing).
# The agent row adds two cells the tool prints as "see below": the reused tokens at the last turn and the prompt
# speed over the follow-up turns. The 4K/16K/32K rows give the generated tokens as counted (the tool prints "24 cap").
# The other cells are checked against the Results table that strata_bench.py wrote into its own README.md.
TEMPLATE_HEAD = ["| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | "
                 "Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |",
                 "| --- | ---: | ---: | ---: | ---: | --- | --- | --- |"]


def sb_stat(values):
    v = [x for x in values if isinstance(x, (int, float))]
    if not v:
        return None
    return {"median": round(statistics.median(v), 3), "min": round(min(v), 3), "max": round(max(v), 3), "n": len(v)}


def sb_fmt(s, digits=1):
    if not s:
        return "not measured"
    return f"{s['median']:.{digits}f} ({s['min']:.{digits}f}-{s['max']:.{digits}f})"


def sb_template_rows(results_path, label):
    """[(row cells), ...] for one strata_bench.py results.json; cells as strings."""
    R = json.load(open(results_path, encoding="utf-8"))["results"]
    rows = []
    good = [q for q in R["chat"]["requests"] if q["ok"]]
    if good:
        rows.append([f"{label}, short chat", sb_fmt(sb_stat(q["prompt_tokens"] for q in good), 0), "0",
                     sb_fmt(sb_stat(q["generated_tokens"] for q in good), 0), str(len(good)), "not measured",
                     sb_fmt(sb_stat(q["decode_tps"] for q in good)), sb_fmt(sb_stat(q["ttft_s"] for q in good), 2)])
    for k, v in R["prompts"].items():
        good = [q for q in v["requests"] if q["ok"]]
        rows.append([f"{label}, {k} prompt, fresh", sb_fmt(sb_stat(q["prompt_tokens"] for q in good), 0),
                     sb_fmt(sb_stat(q["reused_tokens"] or 0 for q in good), 0),
                     sb_fmt(sb_stat(q["generated_tokens"] for q in good), 0), str(len(good)),
                     sb_fmt(sb_stat(q["prompt_tps"] for q in good)), "not measured",
                     sb_fmt(sb_stat(q["ttft_s"] for q in good), 2)])
    a = R.get("agent")
    if a:
        follow = [[d for d in s if d["ok"] and d["turn"] > 0] for s in a["sessions"]]
        follow = [s for s in follow if s]
        turns = [d for s in follow for d in s]
        rows.append([f"{label}, agent session, follow-up turns",
                     sb_fmt(sb_stat(s[-1]["prompt_tokens"] for s in follow), 0) + " at the last turn",
                     sb_fmt(sb_stat(s[-1]["reused_tokens"] for s in follow), 0) + " at the last turn",
                     "up to 64", str(len(follow)), sb_fmt(sb_stat(d["prompt_tps"] for d in turns)),
                     sb_fmt(sb_stat(d["decode_tps"] for d in turns)), sb_fmt(sb_stat(d["ttft_s"] for d in turns), 2)])
    return rows


def sb_tool_rows(readme_path):
    """The Results table rows that strata_bench.py wrote into its README.md, keyed by configuration."""
    out, on = {}, False
    for line in open(readme_path, encoding="utf-8"):
        if line.startswith("| Configuration |"):
            on = True
            continue
        if on and line.startswith("| ---"):
            continue
        if on and line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            out[cells[0]] = cells
        elif on:
            break
    return out


def sb_check(rows, label, readme_path):
    """Differences between our rows and the tool's own table (the cells we fill differently are skipped)."""
    tool, bad = sb_tool_rows(readme_path), []
    for r in rows:
        key = r[0][len(label) + 2:]
        t = tool.get(key)
        if t is None:
            bad.append(f"{label} {key}: not in the tool's README")
            continue
        for i, (mine, theirs) in enumerate(zip(r, t)):
            if i == 0:
                continue
            if key.endswith("prompt, fresh") and i == 3:
                # the tool prints "24 cap"; we print the counted tokens, which must all be 24
                if theirs != "24 cap" or mine != "24 (24-24)":
                    bad.append(f"{label} {key} generated: {mine} vs {theirs}")
                continue
            if key.startswith("agent") and i in (2, 5):
                if theirs != "see below":
                    bad.append(f"{label} {key} col {i}: tool has {theirs}")
                continue
            if mine != theirs:
                bad.append(f"{label} {key} col {i}: {mine} vs {theirs}")
    return bad


def md_rows(rows):
    return ["| " + " | ".join(r) + " |" for r in rows]


def readme_has(readme_path, lines):
    """True when the README carries these table lines, in order, as one block."""
    if not os.path.isfile(readme_path):
        return False
    text = open(readme_path, encoding="utf-8").read()
    return "\n".join(lines) in text


E = os.path.dirname(os.path.abspath(__file__))
CFGS = [r["config"] for r in csv.DictReader(open(f"{E}/SUMMARY.csv"))]
SUM = {r["config"]: r for r in csv.DictReader(open(f"{E}/SUMMARY.csv"))}
def med(v): return st.median(v) if v else None
def rng(v, f="{:,.1f}"):
    v=[x for x in v if x is not None]
    return "—" if not v else f"{f.format(st.median(v))} ({f.format(min(v))}–{f.format(max(v))})"
out=[];p=out.append;mism=[]
def chk(cfg,col,mine,tol=0.051):
    s=SUM[cfg][col]
    if s=="" and mine is None: return
    if s=="" or mine is None or abs(float(s)-mine)>tol*max(1,abs(mine))/ (1 if tol<1 else 1): mism.append((cfg,col,s,mine))
A=[];B=[];X=[]
for c in CFGS:
    rows={}
    nfiles={}
    for kind in ["default","24000"]:
        fs=sorted(glob.glob(f"{E}/{c}/A-polystrata-benchmark/A-{kind}-run*.json")); nfiles[kind]=len(fs)
        for f in fs:
            for r in json.load(open(f))["runs"]:
                key=r["prompt"] if r["prompt"]!="long-24000" else "24000"
                rows.setdefault(key,[]).append(r)
    keys=list(rows)
    def g(k,fld): return [r[fld] for r in rows.get(k,[])]
    # keys: short, 2000, 8000, 24000 (names as the tool writes them)
    ks=[k for k in keys if k!="24000"]
    short,p3k,p10k=ks[0],ks[1],ks[2]
    allr=[r for rs in rows.values() for r in rs]
    off=sum(r["mtp_offered"] for r in allr); mtp=sum(r["mtp_accepted"] for r in allr)/off if off else None
    accs=[r["mtp_acceptance"] for r in allr if r.get("mtp_acceptance") is not None]
    A.append((c,rows,short,p3k,p10k,mtp,nfiles))
    chk(c,"A_short_decode",med(g(short,"decode_tok_s")))
    chk(c,"A_3K_prefill",med(g(p3k,"prefill_tok_s")))
    chk(c,"A_10K_prefill",med(g(p10k,"prefill_tok_s")))
    chk(c,"A_31K_prefill",med(g("24000","prefill_tok_s")))
    chk(c,"A_31K_ttft_s",med(g("24000","ttft_s")))
    chk(c,"A_31K_decode",med(g("24000","decode_tok_s")))
    chk(c,"A_mtp_acceptance_median",med(accs),0.002)
    R=json.load(open(f"{E}/{c}/B-strata_bench/results.json"))["results"]
    allreq=R["chat"]["requests"]+[q for k in R["prompts"] for q in (R["prompts"][k].get("request_list") or [])]
    bfail=sum(1 for q in R["chat"]["requests"] if not q["ok"])+len(R["failures"])+R["clients"]["errors"]
    ch=R["chat"]["requests"]; bm=sum(q["drafts_accepted"] for q in ch)/max(1,sum(q["drafts_offered"] for q in ch))
    B.append((c,R,bm,bfail))
    chk(c,"B_chat_decode",R["chat"]["decode_tps"]["median"]); chk(c,"B_4K_prompt",R["prompts"]["4K"]["prompt_tps"]["median"])
    chk(c,"B_16K_prompt",R["prompts"]["16K"]["prompt_tps"]["median"]); chk(c,"B_agent_decode",R["agent"]["turn_decode_tps"]["median"])
    chk(c,"B_2clients_total",R["clients"]["total_tps"]["median"])
    # loads / requests
    L=list(csv.DictReader(open(f"{E}/{c}/loads.csv")))
    er=list(csv.DictReader(open(f"{E}/{c}/engine-requests.csv")))
    X.append((c,L,len(er),[l["expert_slots_vram"] for l in L],{l["conversation_cache_mib"] for l in L},{l["images"] for l in L},{l["health_loaded"] for l in L}))
names={"qwen36-ud-q4_k_m":"Qwen3.6-35B-A3B UD-Q4_K_M","qwen36-ud-q3_k_m":"Qwen3.6-35B-A3B UD-Q3_K_M","gemma4-ud-q4_k_m":"Gemma 4 26B-A4B UD-Q4_K_M","gemma4-ud-q3_k_m":"Gemma 4 26B-A4B UD-Q3_K_M","gemma4-qat-ud-q4_k_xl":"Gemma 4 26B-A4B QAT UD-Q4_K_XL","groot-q4_k_m":"Groot 19B-A3B Q4_K_M","ornith-apex-i-compact":"Ornith 1.5 35B-A3B APEX-I-Compact","tiel-ud-q3_k_xl":"Tiel Coder 35B-A3B UD-Q3_K_XL","qwen4-ud-q4_k_xl":"Qwen4-35B-A3B UD-Q4_K_XL","inkling-ud-q4_k_xl":"Inkling 2 Mini UD-Q4_K_XL"}
trows, tbad = [], []
for c in CFGS:
    rows = sb_template_rows(f"{E}/{c}/B-strata_bench/results.json", names[c])
    tbad += sb_check(rows, names[c], f"{E}/{c}/B-strata_bench/README.md")
    trows += rows
template = TEMPLATE_HEAD + md_rows(trows)
if not readme_has(f"{E}/README.md", template):
    tbad.append("README.md does not carry the template Results table as written here")
p("#### Report-template Results table (B: strata_bench.py, results.json)\n")
out.extend(template)
p("")
p("#### Headline (medians; A = 3 fresh loads per prompt, B = strata_bench)\n")
p("| Model | Short-prompt decode | ~31K prefill | ~31K decode | B chat decode | B 4K prefill | B 16K prefill | 2-client total | MTP kept (A) |")
p("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
for (c,rows,short,p3k,p10k,mtp,_),(_,R,bm,_) in zip(A,B):
    m=lambda k,f: med([r[f] for r in rows[k]])
    p(f"| {names[c]} | {m(short,'decode_tok_s'):.1f} | {m('24000','prefill_tok_s'):,.0f} | {m('24000','decode_tok_s'):.1f} | {R['chat']['decode_tps']['median']:.1f} | {R['prompts']['4K']['prompt_tps']['median']:,.0f} | {R['prompts']['16K']['prompt_tps']['median']:,.0f} | {R['clients']['total_tps']['median']:.1f} | {mtp*100:.0f}% |" if mtp else
      f"| {names[c]} | {m(short,'decode_tok_s'):.1f} | {m('24000','prefill_tok_s'):,.0f} | {m('24000','decode_tok_s'):.1f} | {R['chat']['decode_tps']['median']:.1f} | {R['prompts']['4K']['prompt_tps']['median']:,.0f} | {R['prompts']['16K']['prompt_tps']['median']:,.0f} | {R['clients']['total_tps']['median']:.1f} | n/a |")
p("\n#### A detail: polystrata.py benchmark, median (min–max) of 3 fresh loads; the short prompt is pooled over all 6 loads\n")
p("| Model | Prompt, tokens | Prefill, tok/s | Decode, tok/s | TTFT, s | Peak card VRAM |")
p("| --- | ---: | ---: | ---: | ---: | ---: |")
for c,rows,*_ in A:
    for k,rs in rows.items():
        pts=sorted({r['prompt_tokens'] for r in rs})
        p(f"| {names[c]} | {'/'.join(f'{x:,}' for x in pts)} | {rng([r['prefill_tok_s'] for r in rs])} | {rng([r['decode_tok_s'] for r in rs])} | {rng([r['ttft_s'] for r in rs],'{:.2f}')} | {max(r['vram_peak_gib'] for r in rs):.2f} GiB |")
p("\n#### Loads\n")
p("| Model | Loads | Engine requests | Experts in VRAM, load 1 → 7 | Conversation cache | Images |")
p("| --- | ---: | ---: | --- | --- | --- |")
for c,L,ner,ex,cc,im,hl in X:
    p(f"| {names[c]} | {len(L)} ({'all healthy' if hl=={'True'} else hl}) | {ner} | {ex[0]} → {ex[-1]} | {'/'.join(cc)} MiB | {'off' if im=={'False'} else im} |")
with open(f"{E}/tables.md", "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(out) + "\n")
print("\n<!-- checks -->",file=sys.stderr)
for c,_,_,_,_,_,nf in A: 
    if nf!={"default":3,"24000":3}: print("FILECOUNT",c,nf,file=sys.stderr)
for c,_,_,bf in B:
    if bf: print("BFAIL",c,bf,file=sys.stderr)
print("SUMMARY mismatches:",mism,file=sys.stderr)
print("template table mismatches:", tbad, file=sys.stderr)
sys.exit(1 if (mism or tbad) else 0)
