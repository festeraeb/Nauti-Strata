# Community benchmark on NVIDIA GeForce RTX 3060

Measured on 2026-12-06 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 3060, 12 GiB VRAM
- CPU: Intel(R) Xeon(R) W-2145 CPU @ 3.70GHz (8 cores, 16 threads); installed RAM: 63.6 GiB; storage: TEAM TM8FP6512G SSD/NVMe; WDC WD4005FZBX-00K5WB0 HDD/SATA; T-FORCE 1TB SSD/SATA
- OS: Windows 11 (10.0.26300); GPU driver: 591.59; CUDA (driver supports up to): 13.1
- PolyStrata: project 0.1.66, commit not a git checkout; engine 0.1.66
- GPU detail (after the run, near idle): power_limit_w=170.00, power_draw_w=114.57, pcie=gen3 x16, pstate=P2, temp_c=60
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-q4_k_xl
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 53.7 (28.2-70.2) | 0.87 (0.43-2.31) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 995.1 (950.0-1033.1) | not measured | 4.07 (3.94-4.25) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 1274.2 (1169.6-1280.5) | not measured | 12.74 (12.61-13.76) |
| agent session, follow-up turns | 14913 (14912-14939) at the last turn | see below | up to 64 | 3 | see below | 74.0 (54.2-79.3) | 4.37 (2.62-6.21) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.0 % (69.0-69.1); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14142 (14141-14142) new tokens of the files are read once); first turn (nothing cached) first token: 1.24 s (1.22-1.43). Corpus: `repo_docs` (53cd19872111) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 446.8 | 1.237 | 27.6 |
| 1 | 4055 | 559 | 3496 | 653.7 | 5.375 | 54.2 |
| 2 | 5717 | 4118 | 1599 | 444.4 | 3.683 | 56.4 |
| 3 | 9085 | 5780 | 3305 | 536.7 | 6.213 | 72.9 |
| 4 | 11938 | 9139 | 2799 | 621.6 | 4.541 | 77.4 |
| 5 | 14939 | 11991 | 2948 | 497.2 | 5.971 | 70.7 |

### Concurrency: 2 clients

Total 32.4 tok/s (30.8-40.2); first token p50 2.894 s, p95 5.235 s; request latency p50 5.145 s, p95 8.22 s; errors 0. Server parallel slots: 1 (requests beyond that wait their turn).

### Skipped and failed

- skipped 32K: the context is 32768 tokens

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 207 s.
