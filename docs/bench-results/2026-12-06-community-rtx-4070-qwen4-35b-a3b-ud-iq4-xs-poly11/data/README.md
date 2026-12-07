# Raw data

All values are measured by the scripts in this folder; decimal separator is a
dot. Times are seconds unless marked ms, speeds are tokens/s. Memory and disk
figures are MiB (2^20 bytes); the OS counters behind them are bytes.

## ab_poly11_results.csv

The A/B matrix: short rows (698 -> 8,000, two runs per browser state) and the
`state=long` rows (101,571 -> 128, one per build); only the engine binary differs.

- `state` - `open` or `closed` for the short rows, `long` for the 101K rows:
  Chrome running (45-51 processes during the A/B) or zero Chrome processes.
- `build`, `run`, `engine_src` - engine label, run number and `BUILD.json` src.
- `prompt_tokens`, `out_tokens` - actual prompt and completion tokens.
- `wall_s` - client wall time for the request.
- `decode_tps`, `prefill_tps` - server `timings.predicted_per_second` and the
  engine's prompt throughput.
- `ttft_ms` - server `timings.prompt_ms`.
- `drafts`, `accepted`, `accept_pct` - MTP draft proposals and acceptance.
- `disk_mean_mibps`, `disk_total_mib`, `disk_mib_token` - **logical process I/O**
  (`psutil` style `read_bytes`); these are not physical disk reads.
- `ram_start_mib`, `ram_end_mib`, `ram_min_mib` - available physical RAM.
- `vram_max_mib` - peak engine VRAM figure.
- `load_s` - model load time.
- `experts_vram`, `experts_gib` - routed experts resident in VRAM and their size.

## phys_results.csv

The physical-disk run, browser closed, 698 -> 8,000 tokens.

- `decode_tps` - decode speed.
- `proc_total_mib`, `proc_mib_token`, `proc_mean_mibps` - logical process reads.
- `sys_total_mib`, `sys_mib_token`, `sys_mean_mibps` - **physical** system reads
  from `psutil.disk_io_counters`, the figure used in the report.
- `samples` - number of counter samples in the run.

The report rounds two figures: `77.0` is CSV `77`, `0.31` is CSV `0.307`, and
`2,460` is CSV `2,459.8`. `82.4` and `1,405.3` are exact in the CSV.

## prompt_sweep.csv and prompt_sweep_raw.json

Four cold poly.11 requests, `reasoning_effort: none`, `max_tokens: 16`, browser
open. `prompt_sweep.csv` has target/actual prompt tokens, `cache_n`, prompt and
decode timings, MTP drafts; `prompt_sweep_raw.json` keeps the full responses.

## long/

`resp_long_poly10_1.json` and `resp_long_poly11_1.json` are the two
101,571-token responses; `.meta.json` files hold wall time, usage and timings.

## agentic_summary.csv

Aggregate of the poly.11 landing-page run: wall time, steps, tool calls, output
tokens, generation and overall throughput, tool execution time, failed calls.
The earlier poly.10 agentic run used a different config and is not included as a
comparison.

## expert-profile.txt and expert-profile.sha256

The fixed 4,523-experts profile restored before every A/B start; the `.sha256`
file is its checksum. It contains only numeric expert counts. This is a numeric
table: a text search for `5060` or `768` matches expert counts, not hardware or
reserve claims.

## engine-BUILD.json and run-config.json

`engine-BUILD.json` is the poly.11 build metadata. `run-config.json` is the
abbreviated server config used in the A/B, with local paths replaced by
`<PolyStrata>` and `<PolyStrata-data>` placeholders.

## prompts/ and agentic/

`prompts/ab_prompt.json` is the short A/B request body; `build_long.py` repeats
its text for the 101K prompt; `point_sweep.py` is the cold sweep. In `agentic/`,
`prompt.md` is the landing-page task and `parse_cli.py` is the CLI-log parser
used for the step/token summary. The seed is a private three-file static page
(`index.html` 24,097 B, `script.js` 11,428 B, `style.css` 27,094 B); it is
described in the main report but not included here.
