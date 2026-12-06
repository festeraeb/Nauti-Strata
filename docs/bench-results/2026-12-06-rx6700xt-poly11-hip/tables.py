#!/usr/bin/env python3
"""Recompute every table in tables.md from the raw files in this folder, and check them against SUMMARY.csv and
COMPARE-poly10-poly11.csv.

poly.11 numbers come from the raw results: A/*/results.json (tools/strata_bench.py), mirror/*.json, needle/*.json,
memavail.txt and vram.txt.  The poly.10 numbers are the rows in REFERENCE/, copied unchanged from two earlier exports
(their raw files are in those exports, not here).

It also writes the Results table of the report template in docs/COMMUNITY_BENCHMARKS.md from A/*/results.json,
checks it against the table strata_bench.py wrote into A/*/README.md, and checks that README.md carries it unchanged.

Run: python tables.py            (writes tables.md next to this file and prints the check)
Exit 1 if a recomputed number does not match SUMMARY.csv, COMPARE-poly10-poly11.csv or the tool's own table, or if
README.md does not carry the template table.
"""
import csv
import glob
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# Draft layout keeps the export in export/; the PR layout has the same files beside this script.
D = os.path.join(HERE, "export") if os.path.isdir(os.path.join(HERE, "export")) else HERE

P11 = ["P11-qwen4-q4kxl", "P11-qwen36-q4km"]
REF = {"P11-qwen4-q4kxl": ["P-qwen4-q4kxl", "P-qwen4-q4kxl-ts0"], "P11-qwen36-q4km": ["P-qwen36-q4km"]}
NAME = {"P11-qwen4-q4kxl": "Qwen4-35B-A3B UD-Q4_K_XL", "P11-qwen36-q4km": "Qwen3.6-35B-A3B UD-Q4_K_M (tail skip 6)",
        "P-qwen4-q4kxl": "poly.10 run 1", "P-qwen4-q4kxl-ts0": "poly.10 run 2", "P-qwen36-q4km": "poly.10"}


def rnd(x, nd):
    # Python's own float formatting, as strata_bench.py and the export's CSVs print numbers
    return float(f"{x:.{nd}f}")


def med(xs):
    return statistics.median(xs)


def p(*parts):
    return os.path.join(D, *parts)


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


def bench(cfg):
    f = glob.glob(p(cfg, "A", "*", "results.json"))
    assert len(f) == 1, f
    r = json.load(open(f[0], encoding="utf-8"))
    R = r["results"]
    # medians recomputed from the individual requests, not copied from the file's summary fields
    ok = lambda reqs: [q for q in reqs if q.get("ok")]
    chat = ok(R["chat"]["requests"])
    out = {
        "chat_decode_tok/s": rnd(med([q["decode_tps"] for q in chat]), 2),
        "chat_first_token_(s)": rnd(med([q["ttft_s"] for q in chat]), 2),
    }
    for k in ("4K", "16K", "32K"):
        qs = ok(R["prompts"][k]["requests"])
        out[f"{k}_prompt_tok/s"] = rnd(med([q["prompt_tps"] for q in qs]), 2)
        out[f"{k}_first_token_(s)"] = rnd(med([q["ttft_s"] for q in qs]), 2)
    turns = [t for s in R["agent"]["sessions"] for t in s if t.get("ok")]
    later = [t for t in turns if t["turn"] > 0]
    out["agent_decode_tok/s"] = rnd(med([t["decode_tps"] for t in later]), 2)  # turns 1-5, as strata_bench (n=15)
    out["agent_turn_first_token_(s)"] = rnd(med([t["ttft_s"] for t in later]), 2)
    hits = []
    for s in R["agent"]["sessions"]:
        prompt = sum(t["prompt_tokens"] for t in s if t["turn"] > 0)
        reused = sum(t["reused_tokens"] for t in s if t["turn"] > 0)
        hits.append(100.0 * reused / prompt)
    out["agent_cache_hit_%"] = rnd(med(hits), 2)
    out["2_clients_total_tok/s"] = rnd(med([x["total_tps"] for x in R["clients"]["rounds"]]), 2)
    out["_ram_gib"] = r["machine"]["ram_gib"]
    out["_drafts"] = sum(q.get("drafts_accepted") or 0 for q in chat), sum(q.get("drafts_offered") or 0 for q in chat)
    return out


def mirror(cfg):
    runs = {}
    for f in glob.glob(p(cfg, "mirror", "mirror-*-run*.json")):
        b = os.path.basename(f)[len("mirror-"):-len(".json")]
        s, n = b.rsplit("-run", 1)
        runs[(s, int(n))] = {x["prompt"]: x for x in json.load(open(f, encoding="utf-8"))["runs"]}
    cold_short = [runs[(s, 1)]["short"]["decode_tok_s"] for s in ("default", "24000")]
    warm_short = [runs[(s, n)]["short"]["decode_tok_s"] for s in ("default", "24000") for n in (2, 3)]
    c24 = runs[("24000", 1)]["long-24000"]
    w24 = [runs[("24000", n)]["long-24000"] for n in (2, 3)]
    return {
        "mirror_short_decode_cold": rnd(med(cold_short), 1),
        "mirror_short_decode_warm_runs2-3": rnd(med(warm_short), 1),
        "mirror_24000_prefill_tok_s_cold": rnd(c24["prefill_tok_s"], 1),
        "mirror_24000_ttft_s_cold": rnd(c24["ttft_s"], 1),
        "mirror_24000_ttft_s_warm_runs2-3": rnd(med([x["ttft_s"] for x in w24]), 1),
        "mirror_24000_cached_tokens_warm": rnd(med([x["cached_tokens"] for x in w24]), 1),
        "_rows": runs,
    }


def needle(cfg):
    n = json.load(open(p(cfg, "needle", "needle.json"), encoding="utf-8"))
    lad = json.load(open(p(cfg, "needle", "ladder.json"), encoding="utf-8"))
    return {"needle_32k": f"{sum(x['found'] for x in n)}/{len(n)}",
            "needle_ladder_8k-60k": f"{sum(x['found'] for x in lad)}/{len(lad)}", "_ladder": lad}


def memory(cfg, ram_gib):
    m = [int(l.split()[1]) for l in open(p(cfg, "memavail.txt"), encoding="utf-8") if l.strip()]
    v = [int(l.split()[1]) for l in open(p(cfg, "vram.txt"), encoding="utf-8") if l.strip()]
    # LABEL.txt: peak RAM = MemTotal - min MemAvailable (container), in GB; MemTotal = results.json machine.ram_gib
    return {"ram_peak_gb": rnd((ram_gib * 1024 - min(m)) * 2 ** 20 / 1e9, 2), "vram_peak_gib": rnd(max(v) / 2 ** 30, 2)}


def read_csv(name):
    with open(p(*name.split("/")), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return s


def pct(a, b):
    return f"{(a / b - 1) * 100:+.1f}%"


def fmt(x):
    if isinstance(x, float):
        return f"{x:,.2f}".rstrip("0").rstrip(".") if abs(x) < 1e6 else f"{x:,.0f}"
    return str(x)


def main():
    got = {}
    for c in P11:
        b = bench(c)
        row = {k: v for k, v in b.items() if not k.startswith("_")}
        mi = mirror(c)
        row.update({k: v for k, v in mi.items() if not k.startswith("_")})
        ne = needle(c)
        row.update({k: v for k, v in ne.items() if not k.startswith("_")})
        row.update(memory(c, b["_ram_gib"]))
        got[c] = (row, mi, ne)

    summary = {r["config"]: r for r in read_csv("SUMMARY.csv")}
    compare = read_csv("COMPARE-poly10-poly11.csv")
    ref = {}
    for f in ("REFERENCE/SUMMARY-poly10-lastnight.csv", "REFERENCE/SUMMARY-poly10-ts0-today.csv"):
        ref.update({r["config"]: r for r in read_csv(f)})

    # ---- check against the export's own CSVs
    bad, n_checked = [], 0
    for c in P11:
        row = got[c][0]
        for k, v in row.items():
            s = summary[c].get(k)
            n_checked += 1
            if isinstance(v, str) or not isinstance(num(s), float):
                if str(v) != str(s):
                    bad.append(f"SUMMARY {c} {k}: recomputed {v} vs {s}")
            elif abs(v - float(s)) > 1e-9:
                bad.append(f"SUMMARY {c} {k}: recomputed {v} vs {s}")
    for r in compare:
        c, k = r["poly11_config"], r["metric"]
        v = got[c][0][k]
        n_checked += 1
        if isinstance(v, str):
            if v != r["poly11"]:
                bad.append(f"COMPARE {c} {k}: {v} vs {r['poly11']}")
            continue
        if abs(v - float(r["poly11"])) > 1e-9:
            bad.append(f"COMPARE {c} {k}: {v} vs {r['poly11']}")
        base = REF[c][0]
        want = r["poly11_vs_lastnight"]
        mine = pct(v, float(ref[base][k]))
        if mine != want:
            bad.append(f"COMPARE {c} {k} change: {mine} vs {want}")
        for rc, col in zip(REF[c], [x for x in r if x.startswith("poly10_") and r[x]]):
            n_checked += 1
            if abs(float(ref[rc][k]) - float(r[col])) > 1e-9:
                bad.append(f"COMPARE {c} {k} {col}: REFERENCE {ref[rc][k]} vs {r[col]}")

    # ---- report-template Results table
    TLABEL = {"P11-qwen4-q4kxl": "Qwen4 UD-Q4_K_XL, poly.11", "P11-qwen36-q4km": "Qwen3.6 UD-Q4_K_M, poly.11"}
    trows = []
    for c in P11:
        rj = glob.glob(p(c, "A", "*", "results.json"))[0]
        rows = sb_template_rows(rj, TLABEL[c])
        n_checked += 1
        bad += sb_check(rows, TLABEL[c], os.path.join(os.path.dirname(rj), "README.md"))
        trows += rows
    template = TEMPLATE_HEAD + md_rows(trows)
    readme = os.path.join(HERE, "README.md")
    if not os.path.isfile(readme):
        readme = os.path.join(HERE, "README.draft.md")
    n_checked += 1
    if not readme_has(readme, template):
        bad.append(f"{os.path.basename(readme)} does not carry the template Results table as written here")

    # ---- tables.md
    L = ["# Tables (written by tables.py from the raw files; do not edit by hand)", "",
         "poly.11 numbers are recomputed from `A/*/results.json`, `mirror/*.json`, `needle/*.json`, `memavail.txt` and",
         "`vram.txt` of each config. poly.10 numbers are the rows in `REFERENCE/`, copied unchanged from two earlier exports.",
         "Change = poly.11 against poly.10 run 1 (last night), as in `COMPARE-poly10-poly11.csv`. Medians over 3 runs",
         "(chat: 9 requests; agent: 15 turns). tok/s = tokens per second; s = seconds.", ""]

    L.append("## Report-template Results table (strata_bench.py, poly.11 runs)")
    L.append("")
    L += template
    L.append("")
    L.append("Medians and ranges over the requests that returned a token. The agent row covers turns 1-5 of 3 sessions.")
    L.append("")

    def cmp_table(c, metrics, title):
        refs = REF[c]
        L.append(f"## {title}")
        L.append("")
        L.append("| Metric | poly.11 | " + " | ".join(NAME[x] for x in refs) + " | Change |")
        L.append("| --- | ---: | " + " | ".join("---:" for _ in refs) + " | ---: |")
        row = got[c][0]
        for k, label in metrics:
            v = row[k]
            rv = [num(ref[x][k]) for x in refs]
            ch = "" if isinstance(v, str) else pct(v, rv[0])
            L.append(f"| {label} | {fmt(v)} | " + " | ".join(fmt(x) for x in rv) + f" | {ch} |")
        L.append("")

    M = [("chat_decode_tok/s", "Chat, writing (tok/s)"), ("chat_first_token_(s)", "Chat, first token (s)"),
         ("4K_prompt_tok/s", "4K prompt, reading (tok/s)"), ("4K_first_token_(s)", "4K prompt, first token (s)"),
         ("16K_prompt_tok/s", "16K prompt, reading (tok/s)"), ("16K_first_token_(s)", "16K prompt, first token (s)"),
         ("32K_prompt_tok/s", "32K prompt, reading (tok/s)"), ("32K_first_token_(s)", "32K prompt, first token (s)"),
         ("agent_decode_tok/s", "Agent session, writing (tok/s)"),
         ("agent_turn_first_token_(s)", "Agent turn, first token (s)"), ("agent_cache_hit_%", "Agent cache hit (%)"),
         ("2_clients_total_tok/s", "2 clients, total writing (tok/s)"),
         ("mirror_short_decode_cold", "mirror.py short, writing, cold (tok/s)"),
         ("mirror_24000_prefill_tok_s_cold", "mirror.py 24K, reading, cold (tok/s)"),
         ("mirror_24000_ttft_s_cold", "mirror.py 24K, first token, cold (s)"),
         ("mirror_24000_ttft_s_warm_runs2-3", "mirror.py 24K, first token, warm (s)"),
         ("needle_32k", "Needle at 32k (found)"), ("vram_peak_gib", "Peak VRAM (GiB)"),
         ("ram_peak_gb", "Peak RAM in use (GB)")]
    cmp_table("P11-qwen4-q4kxl", M, "Qwen4-35B-A3B UD-Q4_K_XL, 64K: poly.11 against two poly.10 runs")
    cmp_table("P11-qwen36-q4km", M, "Qwen3.6-35B-A3B UD-Q4_K_M, 64K, tail skip 6: poly.11 against one poly.10 run")

    L.append("## Spread between the two poly.10 Qwen4 runs (same config, same day)")
    L.append("")
    L.append("| Metric | poly.10 run 1 | poly.10 run 2 | Difference |")
    L.append("| --- | ---: | ---: | ---: |")
    for k, label in M[:12]:
        a, b = float(ref["P-qwen4-q4kxl"][k]), float(ref["P-qwen4-q4kxl-ts0"][k])
        L.append(f"| {label} | {fmt(a)} | {fmt(b)} | {pct(b, a)} |")
    L.append("")

    L.append("## poly.11 runs in detail (median, with the range over the runs)")
    L.append("")
    L.append("| Config | Chat writing (tok/s) | 4K reading | 16K reading | 32K reading | 32K first token (s) | 2 clients (tok/s) |")
    L.append("| --- | --- | --- | --- | --- | --- | --- |")
    for c in P11:
        r = json.load(open(glob.glob(p(c, "A", "*", "results.json"))[0], encoding="utf-8"))["results"]
        def rng(xs, nd=1):
            return f"{fmt(rnd(med(xs), 2))} ({min(xs):,.{nd}f} to {max(xs):,.{nd}f})"
        ch = [q["decode_tps"] for q in r["chat"]["requests"]]
        pr = {k: [q["prompt_tps"] for q in r["prompts"][k]["requests"]] for k in ("4K", "16K", "32K")}
        t32 = [q["ttft_s"] for q in r["prompts"]["32K"]["requests"]]
        cl = [x["total_tps"] for x in r["clients"]["rounds"]]
        L.append(f"| {NAME[c]} | {rng(ch)} | {rng(pr['4K'])} | {rng(pr['16K'])} | {rng(pr['32K'])} | "
                 f"{rng(t32, 2)} | {rng(cl, 2)} |")
    L.append("")

    L.append("## Needle ladder, poly.11 (needle_bench.py, thinking off; 3 depths per step: 10%, 50%, 90%)")
    L.append("")
    L.append("| Config | Step | Prompt tokens | Found |")
    L.append("| --- | --- | ---: | ---: |")
    for c in P11:
        lad = got[c][2]["_ladder"]
        for step in dict.fromkeys(x["length"] for x in lad):
            xs = [x for x in lad if x["length"] == step]
            L.append(f"| {NAME[c]} | {step} | {min(x['prompt_tokens'] for x in xs):,} to "
                     f"{max(x['prompt_tokens'] for x in xs):,} | {sum(x['found'] for x in xs)}/{len(xs)} |")
    L.append("")

    L.append("## Check")
    L.append("")
    status = "MATCH" if not bad else "MISMATCH"
    L.append(f"{status}: {n_checked} checks of recomputed values against SUMMARY.csv, COMPARE-poly10-poly11.csv, "
             f"the tool's own tables and README.md, "
             f"{len(bad)} differ.")
    L += [f"- {b}" for b in bad]
    L.append("")
    with open(os.path.join(HERE, "tables.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L))
    print(f"{status}: {n_checked} values checked, {len(bad)} differ")
    for b in bad:
        print(" ", b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
