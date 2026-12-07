# Regenerated results

All 22 rows in `export/SUMMARY.csv` match their source data. Run `python tables.py --check` to verify the saved tables.

## Quick speed suite

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Short chat | 57 (54–62) | 0 (0–0) | 100 (100–100) | 9 | 67.6 (24.4–132.9) | 53.7 (28.2–70.2) | 0.87 (0.43–2.31) |
| 4K prompt, fresh | 4020 (4020–4020) | 0 (0–0) | 24 (24–24) | 3 | 995.1 (950.0–1033.1) | 65.4 (64.2–66.2) | 4.07 (3.94–4.25) |
| 16K prompt, fresh | 16058 (16058–16058) | 0 (0–0) | 24 (24–24) | 3 | 1274.2 (1169.6–1280.5) | 78.7 (68.8–78.8) | 12.74 (12.61–13.76) |
| Agent session, follow-up turns | 9077 (4055–14939) | 5772 (559–11991) | 55 (43–64) | 15 | 671.4 (444.4–823.8) | 74.0 (54.2–79.3) | 4.37 (2.62–6.21) |

The agent row pools successful follow-up turns. Each turn counts as one request.

## PR headline

| Quick-suite measurement | Median |
| --- | --- |
| Short chat decode | 53.7 tok/s |
| 4K fresh prefill | 995.1 tok/s |
| 16K fresh prefill | 1274.2 tok/s |
| Agent follow-up decode | 74.0 tok/s |

## Agent sessions

| Sessions | Last turn prompt tokens | Cache reuse % | Earlier tokens reread | New tokens read | Opening TTFT (s) |
| --- | --- | --- | --- | --- | --- |
| 3 | 14913 (14912–14939) | 69.03 (69.02–69.07) | 5 (5–5) | 14142 (14141–14142) | 1.24 (1.22–1.43) |

## Two-client bursts

| Rounds | Total tok/s | TTFT p50 / p95 (s) | Latency p50 / p95 (s) | Errors |
| --- | --- | --- | --- | --- |
| 3 | 32.37 (30.75–40.22) | 2.894 / 5.235 | 5.145 / 8.220 | 0 |

Burst throughput uses the tool's per-round tokens divided by unrounded wall time. The logged wall times have only two decimals.

## Needle retrieval

| Set | Label | Depths (%) | Actual input tokens | Found |
| --- | --- | --- | --- | --- |
| Default needle | 32k | 10/50/90 | 28044 (28044–28045) | 3/3 |
| Ladder | 8k | 10/50/90 | 7325 (7325–7326) | 3/3 |
| Ladder | 16k | 10/50/90 | 14376 (14376–14378) | 3/3 |
| Ladder | 32k | 10/50/90 | 28044 (28044–28045) | 3/3 |

Default total 3/3. Ladder total 9/9.

## Separate polystrata.py diagnostic

| Case | Prompt tokens | Output tokens | TTFT (s) | Prefill tok/s | Decode tok/s | Expert hit % | MTP accepted / offered | Peak VRAM GiB | Peak RAM GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| short | 33 | 256 | 0.526 | 64.4 | 35.7 | 75.6 | 133/180 | 10.49 | 30.45 |
| long-2000 | 2959 | 256 | 5.899 | 514.4 | 44.1 | 80.7 | 117/164 | 10.84 | 29.61 |
| long-8000 | 10326 | 256 | 14.079 | 595.2 | 64.5 | 87.7 | 129/173 | 10.84 | 30.19 |

## Load and memory

| Observation | Value |
| --- | --- |
| package-check load (s) | 46.9 |
| benchmark load (s) | 50 |
| Experts in GPU cache at load | 3354 / 10496 |
| Expert cache at load (MiB) | 6697 |
| Free VRAM after load (MiB) | 978 |
| Peak sampled device VRAM (MiB) | 11556 |
| Minimum sampled available RAM (MiB) | 24504 |

The CSV's 24.5 GB label uses MiB divided by 1,000. The RAM logger measured MiB.

## Skips and failures

- Quick suite 32K skipped because the context is 32768 tokens.

- Ladder 48k not run: beyond context 32768.

- Ladder 60k not run: beyond context 32768.

- Quick-suite request failures recorded by the suite: 0.
