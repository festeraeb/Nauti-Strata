# Community benchmark on RTX 4070 12 GB: Qwen4-35B-A3B UD-IQ4_XS, PolyStrata poly.10 vs poly.11

Measured on 2026-12-06 by sarqant. A controlled A/B of **v0.2.20-poly.10 and
v0.2.20-poly.11** on the same model, config and expert profile, plus a 101K
long-context run, a physical-disk measurement, a prompt-length sweep and one
agentic landing-page task. The main limitation is scale: one machine, two runs
per short-decode state, one long-context run per build and one agentic run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 4070, 12,282 MiB; driver 621.40. Peak engine
  figure during the long runs: 11,543-11,703 MiB; about 0.6 GiB headroom.
- CPU: AMD Ryzen 5 7500F, 6 cores / 12 threads, Zen 4, AVX-512 and VNNI.
- RAM: 31.6 GB, DDR5-6000 CL38, dual-channel.
- Storage: Kingston NV3 1 TB, NVMe, DRAM-less.
- OS: Windows 10 Pro.
- Engine: v0.2.20-poly.11, `strata-poly` 0.1.66, CUDA 13.0 build,
  archive `strata-poly-windows-x64-2b4f42c548a8bd87.zip`, SHA-256
  `a15a184b385a1c84d26f7cbbe066ce39b2781100b4e61cc7a23bb6bc797c1b93`;
  `BUILD.json` src `e46c569f3d3b738d`. The poly.10 binary used src
  `da0e075dee237a14`.
- Background: the "open" runs had the normal desktop browser, 45-51 `chrome.exe`
  processes (15-20 tabs, YouTube, web apps; about 8 GiB RAM and 0.45 GiB VRAM even
  with tabs idle). The "closed" runs had zero Chrome processes. No other GPU
  compute workload was running. Power limit and wall power were not recorded.

## Model and configuration

- Model: `Qwen4-35B-A3B-UD-IQ4_XS` (Unsloth), two GGUF shards plus
  `mmproj-BF16.gguf`. Shard 1 is the trunk with the embedded MTP block; shard 2
  is the shared PLE / n-gram table. Vision was off in every run.
- Expert placement: 4,523 of 10,496 routed experts in VRAM (7.2 GiB); the rest
  on the CPU. The profile was restored from a fixed copy before every start and
  is included in `data/`, with its SHA-256.
- Context: 131,072; `--basinkv`; `--vram-reserve-mib 512`; embedded MTP on
  (no `--no-draft`).
- Reasoning: the request body did not set `reasoning_effort`, so the config's
  `reasoning_effort: high` and `reasoning_budget_tokens: 16384` applied.
  `max_tokens` was 8,000 for the short A/B and 128 for the long run. Both hit
  the cap (`finish_reason: length`); the short responses contain both
  `reasoning_content` and the answer, so the 8,000 completion tokens include
  reasoning. These are decode-throughput figures with reasoning on, not
  answer-only figures.
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.

```text
strata-poly.exe --serve \
  --model <PolyStrata-data>/models/qwen4-35b-a3b-ud-iq4_xs/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --max-context 131072 \
  --expert-profile <PolyStrata-data>/packs/qwen4-qwen4-35b-a3b-ud-iq4_xs/expert-profile.txt \
  --basinkv \
  --vram-reserve-mib 512
```

The server was started through `serve\server.py --engine strata --config
strata-qwen4-qwen4-35b-a3b-ud-iq4_xs.json --port 8080`. The full config, with
local paths replaced by placeholders, is in `data/run-config.json`.

## Method

- A/B order was alternated: poly.11, poly.10, poly.11, poly.10. Only the engine
  binary and `BUILD.json` differed; the model files, config, sampling, context
  and the restored 4,523-expert profile were identical.
- Warm-up: 2,000 generated tokens, then the measured run. Short run: 698 prompt
  tokens to 8,000 output tokens, two runs with the browser closed and two with
  it open.
- Numbers come from the server's own `timings` object: `prompt_ms`,
  `predicted_ms`, `predicted_per_second`, `draft_n`, `draft_n_accepted`. TTFT is
  the engine's `prompt_ms`, not a client-side measurement.
- Long run: 101,571-token prompt (150 repeats of one text), 128 output tokens,
  one run per build.
- Disk: Windows process `read_bytes` is logical I/O and includes cache. The
  physical figure is the system `disk_io_counters` delta over the run. No
  per-file ETW trace was captured.
- Agentic task: the same landing-page prompt and a three-file static seed
  (`index.html` 24,097 B, `script.js` 11,428 B, `style.css` 27,094 B) for the
  poly.11 run, through `opencode run --model
  polystrata/qwen4-35b-a3b-ud-iq4_xs --auto --format json`, 90-minute cap. The
  seed is a private starting page, not part of the measurements, and is not
  included in this PR. An earlier poly.10 agentic run used a different config;
  it is not used as a controlled comparison.

## Results

### Short decode, 698 -> 8,000 output tokens

| State | poly.10, t/s | poly.11, t/s | Change |
| --- | ---: | ---: | ---: |
| Browser open, run 1 | 67.2 | **82.4** | +22.6% |
| Browser open, run 2 | 61.0 | **77.0** | +26.2% |
| Browser closed, run 1 | 87.6 | **94.2** | +7.5% |
| Browser closed, run 2 | 87.0 | **98.8** | +13.6% |
| Browser closed, physical-disk run | 86.5 | **91.6** | +5.9% |

MTP acceptance was lower on poly.11 (67-70%) than on poly.10 (70-76%), yet
decode was faster in every pair. Run-to-run spread within one build was
5-6 t/s, so the closed-browser gain is partly noise; the open-browser gain is
larger and consistent in both pairs.

### Long context, 101,571-token prompt, 128 output tokens

| | poly.10 | poly.11 | Change |
| --- | ---: | ---: | ---: |
| Prefill, t/s | 1,271.3 | **1,405.3** | +10.5% |
| TTFT, s | 79.9 | **72.3** | -7.6 s |
| Decode, t/s | 35.2 | **54.8** | +55.7% (one run, repeated prompt) |
| RAM available min, MiB | 3,300 | **9,369** | +6.1 GiB |
| VRAM max, MiB | 11,703 | 11,543 | -160 MiB |

Both builds completed 101K without `!!!!` output and without a crash. The
long-decode figure is one run per build on repeated synthetic text, which
narrows expert routing; the direction is consistent with the short runs, but
the +55.7% magnitude (one run, repeated prompt) should not be read as a
general long-decode number.

### Physical disk reads

| 698 -> 8,000, browser closed | poly.10 | poly.11 |
| --- | ---: | ---: |
| Process logical reads, MiB/token | 18.60 | **0** |
| Physical system reads, MiB/token | 3.95 | **0.31** |
| Physical reads per run, MiB | 31,601 | **2,460** |

The poly.10 figure matches an earlier phase-2 measurement on the same machine
(3.51 MiB/token). poly.11 reduces physical reads about 13x, to background noise.
Even if all 0.31 MiB/token were the PLE shard, that is an order of magnitude
below the previous 3.5 MiB/token, so there is no sign of the table being evicted
and re-read. The logical counter is not a disk measurement: it was 4.7x the
physical figure here because it includes cache and is not proof of disk traffic.

### Prompt-length sweep, poly.11 only

Four cold requests (`cache_n` 0), `reasoning_effort: none`, `max_tokens: 16`,
browser open with tabs idle. The prompt was built by repeating one sentence, so
the actual lengths differ slightly from the 43/138/841/3235 targets.

| Prompt tokens | Prefill, t/s |
| ---: | ---: |
| 40 | 51.2 |
| 140 | 237.4 |
| 864 | 869.9 |
| 3,138 | 1,144.8 |

Prefill scales from 51 t/s at 40 tokens (startup-dominated) to 1,145 t/s at
3,138. Decode on 16 tokens was noisy (44-72 t/s) and is not reported; the
prefill trend is the useful part.

### Agentic task, poly.11

| Metric | Value |
| --- | ---: |
| Wall time | 14.5 min |
| Model steps | 85 |
| Tool calls | 100 |
| Output tokens | 45,357 |
| Generation speed | 76.3 t/s |
| Overall output / wall | 52.0 t/s |
| Tool execution time | 278 s |
| Failed tool calls | 5 (3 execute, 2 edit) |

The run completed the page (hero with Three.js, request-path infographic,
features, integration tabs, pricing, FAQ, CTA) and the page loaded without
console errors. This is one sample of behaviour and output quality; wall time
is not an engine metric and is not used as a speed claim. The controlled speed
comparison is the short A/B above.

## Correctness and limitations

- One machine, one driver, one Windows build. Results may differ elsewhere.
- The closed-browser deltas are partly run-to-run noise (5-6 t/s spread).
- The 101K decode was one run per build on repeated synthetic text; only the
  direction is reliable, not the +55.7% magnitude (one run, repeated prompt).
- The agentic task is one sample; it is not a distribution or a quality ranking.
  Its poly.10 reference used a different config and is deliberately excluded.
- Reasoning was on in the A/B and the 8,000-token cap includes reasoning; the
  prompt-length sweep used reasoning off and only its prefill is reported.
- MTP draft acceptance was lower on poly.11. No token-by-token equivalence check
  between builds was done.
- VRAM headroom is about 0.6 GiB at peak. The open browser used about 0.45 GiB of
  it; parallel GPU work can cause OOM or stalls.
- Vision was off in every run. The image encoder is a separate CUDA program.
- The logical process I/O counter includes cache (4.7x the physical figure
  here); conclusions about disk use rest on the system counter. No per-file ETW
  trace was captured, so shard-2 attribution is inferred from the total.

## Data and files

- `data/ab_poly11_results.csv` - the A/B matrix: the short rows plus the
  `state=long` rows (101,571 -> 128). Units: t/s for
  `decode_tps`/`prefill_tps`, ms for `ttft_ms`, MiB for RAM/VRAM, s for
  `load_s`; `disk_*` columns are logical process I/O in MiB or MiB/s.
- `data/phys_results.csv` - physical-disk runs: `proc_*` are process
  `read_bytes`, `sys_*` are the system physical counter; MiB/token and MiB.
- `data/prompt_sweep.csv`, `data/prompt_sweep_raw.json` - the four cold
  requests and their full timing responses.
- `data/long/` - the two 101,571-token responses and their timing metadata.
- `data/agentic_summary.csv` - the agentic run aggregate.
- `data/expert-profile.txt`, `data/expert-profile.sha256` - the fixed
  4,523-expert profile and its checksum.
- `data/engine-BUILD.json`, `data/run-config.json` - engine build and the
  sanitized run config.
- `prompts/ab_prompt.json`, `prompts/build_long.py`, `prompts/point_sweep.py` -
  the short prompt body, the long-prompt builder and the sweep script.
- `agentic/prompt.md`, `agentic/parse_cli.py` - the landing-page prompt and the
  CLI-log parser used for the step/token summary. The three-file seed is
  described in the Method section but is not included in this PR.

Decimal separator in the CSVs is a dot. Disk and memory counters are byte
counters; MiB = 2^20 bytes, and the CSVs use `_mib`/`_mibps` suffixes. Older
source logs may call the same figures `_mb`; the values are MiB. The model files
themselves are not included; the exact filenames and the launch command are
above.
