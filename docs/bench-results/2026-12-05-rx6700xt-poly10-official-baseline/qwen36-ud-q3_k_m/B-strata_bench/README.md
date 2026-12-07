# Community benchmark on AMD Radeon

Measured on 2026-12-04 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon, 12 GiB VRAM
- CPU: AMD Ryzen 5 3600 6-Core Processor (6 cores, 10 threads); installed RAM: 56.0 GiB; storage: nvme0n1 INTEL SSDPEKNW010T8                      nvme
- OS: Linux 7.0.14-29-pve; GPU driver: not read; CUDA (driver supports up to): not read
- PolyStrata: project 0.1.66, commit not a git checkout; engine 0.1.66
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen3.6-35b-a3b-ud-q3_k_m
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
| short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 108.4 (98.5-143.8) | 0.89 (0.85-0.93) |
| 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 cap | 3 | 1482.9 (1186.5-1497.8) | not measured | 3.46 (3.43-3.52) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 1176.0 (1168.7-1233.8) | not measured | 14.44 (13.97-14.46) |
| agent session, follow-up turns | 14952 (14938-14957) at the last turn | see below | up to 64 | 3 | see below | 100.3 (80.0-114.1) | 4.06 (2.44-4.71) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 68.7 % (68.7-68.7); earlier-turn tokens read again per session: 247 (233-252) (earlier turns that the cache did not hold; the 14131 (14131-14131) new tokens of the files are read once); first turn (nothing cached) first token: 1.64 s (1.62-2.35). Corpus: `repo_docs` (53cd19872111) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 609 | 0 | 609 | 388.5 | 2.349 | 124.1 |
| 1 | 4128 | 602 | 3526 | 771.4 | 4.659 | 93.5 |
| 2 | 5766 | 4121 | 1645 | 973.3 | 2.479 | 114.1 |
| 3 | 9115 | 5759 | 3356 | 966.8 | 4.244 | 89.2 |
| 4 | 11957 | 9108 | 2849 | 876.6 | 4.01 | 107.3 |
| 5 | 14952 | 11950 | 3002 | 774.6 | 4.631 | 80.0 |

### Concurrency: 2 clients

Total 58.2 tok/s (51.2-58.4); first token p50 2.218 s, p95 3.498 s; request latency p50 3.413 s, p95 4.848 s; errors 0. Server parallel slots: 1 (requests beyond that wait their turn).

### Skipped and failed

- skipped 32K: the context is 32768 tokens

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 162 s.
