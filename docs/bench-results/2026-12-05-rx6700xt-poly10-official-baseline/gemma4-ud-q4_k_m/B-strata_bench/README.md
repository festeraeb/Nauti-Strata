# Community benchmark on AMD Radeon

Measured on 2026-12-05 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon, 12 GiB VRAM
- CPU: AMD Ryzen 5 3600 6-Core Processor (6 cores, 10 threads); installed RAM: 56.0 GiB; storage: nvme0n1 INTEL SSDPEKNW010T8                      nvme
- OS: Linux 7.0.14-29-pve; GPU driver: not read; CUDA (driver supports up to): not read
- PolyStrata: project 0.1.66, commit not a git checkout; engine 0.1.66
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: gemma-4-26b-a4b-ud-q4_k_m
- Context: 32768 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py --clients 2 --long` against the HTTP API of a PolyStrata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 48 (45-53) | 0 | 100 (100-100) | 9 | not measured | 75.9 (63.0-96.3) | 0.87 (0.78-0.89) |
| 4K prompt, fresh | 4101 (4101-4101) | 0 (0-0) | 24 cap | 3 | 1008.2 (744.9-1153.6) | not measured | 4.33 (4.14-6.07) |
| 16K prompt, fresh | 16390 (16390-16390) | 0 (0-0) | 24 cap | 3 | 1008.4 (940.3-1038.6) | not measured | 16.96 (16.63-17.96) |
| agent session, follow-up turns | 15318 (15313-15325) at the last turn | see below | up to 64 | 3 | see below | 71.0 (20.8-80.7) | 4.08 (2.44-7.87) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 68.0 % (68.0-68.0); earlier-turn tokens read again per session: 263 (258-270) (earlier turns that the cache did not hold; the 14694 (14694-14694) new tokens of the files are read once); first turn (nothing cached) first token: 1.93 s (1.30-3.00). Corpus: `repo_docs` (53cd19872111) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 396 | 0 | 396 | 284.8 | 1.933 | 70.6 |
| 1 | 4119 | 389 | 3730 | 766.1 | 4.932 | 74.4 |
| 2 | 5832 | 4112 | 1720 | 855.5 | 2.793 | 70.7 |
| 3 | 9307 | 5825 | 3482 | 470.9 | 7.868 | 73.7 |
| 4 | 12213 | 9300 | 2913 | 813.6 | 4.066 | 76.5 |
| 5 | 15318 | 12206 | 3112 | 645.3 | 5.354 | 67.7 |

### Concurrency: 2 clients

Total 44.1 tok/s (29.1-44.8); first token p50 2.424 s, p95 6.05 s; request latency p50 4.354 s, p95 8.057 s; errors 0. Server parallel slots: 1 (requests beyond that wait their turn).

### Skipped and failed

- skipped 32K: the context is 32768 tokens

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 199 s.
