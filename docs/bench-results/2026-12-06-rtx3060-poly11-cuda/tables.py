#!/usr/bin/env python3
"""Regenerate tables.md and reconcile all SUMMARY.csv rows with the export."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent
EXPORT = ROOT / "export"
RUN = EXPORT / "P11-qwen4-ud-q4kxl"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def table(headers, rows):
    def line(cells):
        return "| " + " | ".join(str(cell) for cell in cells) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)])


def measured(rows, key):
    return [row[key] for row in rows if row.get(key) is not None]


def spread(values, digits):
    if not values:
        return "not measured"
    mid, low, high = (f"{v:.{digits}f}" for v in (median(values), min(values), max(values)))
    return f"{mid} ({low}–{high})"


def good(rows):
    return [row for row in rows if row["ok"]]


def request_row(label, rows):
    keys = ["prompt_tokens", "reused_tokens", "generated_tokens"]
    rates = ["prompt_tps", "decode_tps", "ttft_s"]
    return [label, *(spread(measured(rows, k), 0) for k in keys), len(rows),
            *(spread(measured(rows, k), d) for k, d in zip(rates, (1, 1, 2)))]


def percentile(values, p):
    ordered = sorted(values)
    index = (len(ordered) - 1) * p
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def recall_counts(rows):
    for row in rows:
        if "found" in row and row["found"] != (row["word"] in row["answer"]):
            raise ValueError(f"Recall flag disagrees with saved answer: {row}")
    return f"{sum(row.get('found', False) for row in rows)}/{len(rows)}"


def check_summary(suite, chat, prompts, follow, hits, bursts, recall, diagnostics, load, peak, minimum):
    expected = {}

    def record(tool, case, metric, value, unit, digits=None):
        expected[tool, case, metric] = (str(value) if digits is None else f"{value:.{digits}f}", unit)

    quick = "strata_bench --clients 2 --long"
    record(quick, "chat", "decode median", median(measured(chat, "decode_tps")), "tok/s", 1)
    record(quick, "chat", "first token median", median(measured(chat, "ttft_s")), "s", 2)
    for label, rows in prompts.items():
        case = f"prompt-{label.lower()}"
        record(quick, case, "prompt", median(measured(rows, "prompt_tps")), "tok/s", 1)
        record(quick, case, "first token", median(measured(rows, "ttft_s")), "s", 2)
    for label, reason in suite["skipped"].items():
        context = reason.removeprefix("the context is ").removesuffix(" tokens")
        record(quick, f"prompt-{label.lower()}", "skipped by the tool", "", f"context {context}")
    record(quick, "agent", "decode", median(measured(follow, "decode_tps")), "tok/s", 1)
    record(quick, "agent", "conversation cache hit", median(hits), "%", 2)
    record(quick, "agent", "turn first token", median(measured(follow, "ttft_s")), "s", 2)
    record(quick, "2 clients", "total decode", median(measured(bursts, "total_tps")), "tok/s", 2)

    needle, ladder = recall
    skipped = [r for r in read_csv(EXPORT / "NEEDLE.csv") if r["found"].startswith("not run")]
    skipped_labels = "/".join(r["length"] for r in skipped)
    needle_depths = len({row["depth"] for row in needle})
    ladder_depths = len({row["depth"] for row in ladder})
    ladder_lengths = "/".join(dict.fromkeys(row["length"] for row in ladder))
    record("needle_bench", f"{needle[0]['length']} x{needle_depths} depths", "found", recall_counts(needle), "")
    record("needle_bench ladder", f"{ladder_lengths} x{ladder_depths} depths", "found",
           recall_counts(ladder), f"{skipped_labels} exceed context")

    for row in diagnostics:
        case = row["prompt"]
        record("polystrata.py benchmark", case, "decode", row["decode_tok_s"], "tok/s", 1)
        if case == "short":
            record("polystrata.py benchmark", case, "TTFT", row["ttft_s"], "s", 3)
        else:
            record("polystrata.py benchmark", case, "prefill", row["prefill_tok_s"], "tok/s", 1)

    record("run", "load", "model load", load["load_s"], "s")
    record("run", "whole run", "peak VRAM", peak, "MiB")
    # The export's SUMMARY.csv labels a decimal rescale of the MiB count as GB.
    # Check its published convention and use the original MiB count in the report.
    record("run", "whole run", "min MemAvailable", minimum / 1000, "GB", 1)

    summary = read_csv(EXPORT / "SUMMARY.csv")
    actual = {(r["tool"], r["case"], r["metric"]): (r["value"], r["unit"]) for r in summary}
    if len(actual) != len(summary) or actual != expected:
        differences = [f"{key}: CSV {actual.get(key)!r}, computed {expected.get(key)!r}"
                       for key in sorted(actual.keys() | expected.keys()) if actual.get(key) != expected.get(key)]
        raise ValueError("SUMMARY.csv mismatch (or duplicate row)\n" + "\n".join(differences))
    return len(summary)


def render():
    source, = (RUN / "A").glob("*/results.json")
    quick = read_json(source)
    suite = quick["results"]
    chat = good(suite["chat"]["requests"])
    prompts = {name: good(group["requests"]) for name, group in suite["prompts"].items()}
    sessions = [good(session) for session in suite["agent"]["sessions"]]
    follow_by_session = [[r for r in s if r["turn"] > 0] for s in sessions]
    follow = [r for s in follow_by_session for r in s]
    hits = [100 * sum(r["reused_tokens"] for r in s) / sum(r["prompt_tokens"] for r in s)
            for s in follow_by_session if s]
    reread = [sum(max(0, prev["prompt_tokens"] + prev["generated_tokens"] - curr["reused_tokens"])
                  for prev, curr in zip(s, s[1:])) for s in sessions]
    new_tokens = [sum(r["read_tokens"] for r in s) - old for s, old in zip(follow_by_session, reread)]
    bursts = suite["clients"]["rounds"]
    firsts = [v for r in bursts for v in r["first_s"]]
    latencies = [v for r in bursts for v in r["latency_s"]]
    errors = sum(r["error_count"] for r in bursts)
    needle, ladder = (read_json(RUN / "needle" / name) for name in ("needle.json", "ladder.json"))
    diagnostics = read_json(RUN / "polybench" / "polystrata-benchmark.json")["runs"]
    loads = read_csv(RUN / "loads.csv")
    load, = (r for r in loads if r["load"] == "benchmark")
    vram = [int(line.split()[1].rstrip(",")) for line in (RUN / "metrics/vram.txt").read_text().splitlines()]
    mem = [int(line.split()[1]) for line in (RUN / "metrics/memavail.txt").read_text().splitlines()]
    verified = check_summary(suite, chat, prompts, follow, hits, bursts, (needle, ladder), diagnostics,
                             load, max(vram), min(mem))

    primary = table(
        ["Configuration", "Actual prompt tokens", "Reused tokens", "Generated tokens", "Runs",
         "Prompt tok/s median and range", "Decode tok/s median and range", "TTFT seconds median and range"],
        [request_row("Short chat", chat),
         *(request_row(f"{label} prompt, fresh", rows) for label, rows in prompts.items()),
         request_row("Agent session, follow-up turns", follow)],
    )
    headline = table(
        ["Quick-suite measurement", "Median"],
        [["Short chat decode", f"{median(measured(chat, 'decode_tps')):.1f} tok/s"],
         *[[f"{label} fresh prefill", f"{median(measured(rows, 'prompt_tps')):.1f} tok/s"]
           for label, rows in prompts.items()],
         ["Agent follow-up decode", f"{median(measured(follow, 'decode_tps')):.1f} tok/s"]],
    )
    recall_rows = []
    for label, rows in (("Default needle", needle), ("Ladder", ladder)):
        for length in dict.fromkeys(r["length"] for r in rows):
            cases = [r for r in rows if r["length"] == length]
            recall_rows.append([label, length, "/".join(str(r["depth"]) for r in cases),
                                spread(measured(cases, "prompt_tokens"), 0), recall_counts(cases)])

    parts = [
        "# Regenerated results",
        f"All {verified} rows in `export/SUMMARY.csv` match their source data. "
        "Run `python tables.py --check` to verify the saved tables.",
        "## Quick speed suite", primary,
        "The agent row pools successful follow-up turns. Each turn counts as one request.",
        "## PR headline", headline,
        "## Agent sessions",
        table(["Sessions", "Last turn prompt tokens", "Cache reuse %", "Earlier tokens reread",
               "New tokens read", "Opening TTFT (s)"],
              [[len(sessions), spread([s[-1]["prompt_tokens"] for s in follow_by_session if s], 0),
                spread(hits, 2), spread(reread, 0), spread(new_tokens, 0),
                spread([s[0]["ttft_s"] for s in sessions if s], 2)]]),
        "## Two-client bursts",
        table(["Rounds", "Total tok/s", "TTFT p50 / p95 (s)", "Latency p50 / p95 (s)", "Errors"],
              [[len(bursts), spread(measured(bursts, "total_tps"), 2),
                " / ".join(f"{percentile(firsts, p):.3f}" for p in (.5, .95)),
                " / ".join(f"{percentile(latencies, p):.3f}" for p in (.5, .95)), errors]]),
        "Burst throughput uses the tool's per-round tokens divided by unrounded wall time. "
        "The logged wall times have only two decimals.",
        "## Needle retrieval",
        table(["Set", "Label", "Depths (%)", "Actual input tokens", "Found"], recall_rows),
        f"Default total {recall_counts(needle)}. Ladder total {recall_counts(ladder)}.",
        "## Separate polystrata.py diagnostic",
        table(["Case", "Prompt tokens", "Output tokens", "TTFT (s)", "Prefill tok/s", "Decode tok/s",
               "Expert hit %", "MTP accepted / offered", "Peak VRAM GiB", "Peak RAM GiB"],
              [[r["prompt"], r["prompt_tokens"], r["output_tokens"], r["ttft_s"], r["prefill_tok_s"],
                r["decode_tok_s"], f"{r['cache_hit_rate'] * 100:.1f}",
                f"{r['mtp_accepted']}/{r['mtp_offered']}", r["vram_peak_gib"], r["ram_peak_gib"]]
               for r in diagnostics]),
        "## Load and memory",
        table(["Observation", "Value"],
              [[f"{r['load']} load (s)", r["load_s"]] for r in loads] +
              [["Experts in GPU cache at load", f"{load['expert_slots']} / {load['expert_slots_total']}"],
               ["Expert cache at load (MiB)", load["expert_cache_mib"]],
               ["Free VRAM after load (MiB)", load["vram_free_mib_after_load"]],
               ["Peak sampled device VRAM (MiB)", max(vram)], ["Minimum sampled available RAM (MiB)", min(mem)]]),
        "The CSV's 24.5 GB label uses MiB divided by 1,000. The RAM logger measured MiB.",
        "## Skips and failures",
        *(f"- Quick suite {name} skipped because {reason}." for name, reason in suite["skipped"].items()),
        *(f"- Ladder {r['length']} {r['found']}." for r in read_csv(EXPORT / "NEEDLE.csv")
          if r["found"].startswith("not run")),
        f"- Quick-suite request failures recorded by the suite: {len(suite['failures'])}.",
    ]
    return "\n\n".join(parts) + "\n", primary, headline, verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output, primary, _, verified = render()
    target = ROOT / "tables.md"
    if args.check:
        if target.read_bytes() != output.encode("utf-8"):
            parser.exit(1, "tables.md differs from the export-derived tables\n")
        if primary not in (ROOT / "README.md").read_text(encoding="utf-8"):
            parser.exit(1, "README.md results table differs from the export-derived table\n")
    else:
        target.write_text(output, encoding="utf-8", newline="\n")
    print(f"SUMMARY.csv: {verified} rows checked")


if __name__ == "__main__":
    main()
