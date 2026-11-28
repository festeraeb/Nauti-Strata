# Community benchmark on NVIDIA GeForce RTX 2060 SUPER

Measured on 2026-11-28 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 2060 SUPER, 8 GiB VRAM
- CPU: AMD Ryzen 5 5600G with Radeon Graphics (6 cores, 12 threads); installed RAM: 31.4 GiB; storage: WALRAM 1TB SSD/NVMe; WDC WD10EZEX-08WN4A0 HDD/SATA
- OS: Windows 11 (10.0.26200); GPU driver: 621.24; CUDA (driver supports up to): 13.5; engine built for CUDA 13.0
- PolyStrata: project 0.1.66, commit 42e489d14 (main); engine 0.1.66
- GPU detail (after the run, near idle): power_limit_w=175.00, power_draw_w=93.82, pcie=gen3 x16, pstate=P2, temp_c=73.80
- Background workloads: no model server or benchmark was running; about 0.7 GiB of VRAM was in use by the desktop before the model loaded. Other desktop activity was not recorded (GPU power limit/draw read above).

## Model and configuration

- Model and quantization: inkling-2-mini-ud-q4_k_xl
- Context: 131072 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
strata-poly.exe --model Inkling-2-Mini-UD-Q4_K_XL.gguf --max-context 131072 --expert-profile expert-profile.txt --conversation-cache-mib auto --attn-requant q5_k --loop-bf16 --tail-skip 4
```

## Method

Run by `python tools/strata_bench.py --long` against the HTTP API of a PolyStrata server (started by the benchmark from the install configuration); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 44 (43-50) | 0 | 100 (100-100) | 9 | not measured | 45.6 (42.0-47.1) | 0.93 (0.88-1.04) |
| 4K prompt, fresh | 4075 (4075-4075) | 0 (0-0) | 24 cap | 3 | 597.9 (590.6-598.2) | not measured | 6.88 (6.88-6.94) |
| 16K prompt, fresh | 16128 (16128-16128) | 0 (0-0) | 24 cap | 3 | 757.5 (756.8-758.2) | not measured | 21.35 (21.32-21.39) |
| 32K prompt, fresh | 32208 (32208-32208) | 0 (0-0) | 24 cap | 3 | 775.7 (773.4-779.5) | not measured | 41.67 (41.36-41.77) |
| agent session, follow-up turns | 15688 (15683-15689) at the last turn | see below | up to 64 | 3 | see below | 42.0 (40.4-43.1) | 7.95 (4.82-9.26) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

Memory: the engine adapts its expert cache to the free VRAM. The log shows 4.5-5.0 GiB resident (1,085-1,200 experts) with 128-224 MiB of VRAM left after each request. Peak VRAM was not sampled separately.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 68.8 % (68.8-68.8); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14899 (14899-14899) new tokens of the files are read once); first turn (nothing cached) first token: 2.20 s (2.17-2.23). Corpus: `repo_docs` (53e7037ff848) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 555 | 0 | 555 | 252.6 | 2.204 | 43.4 |
| 1 | 4170 | 581 | 3589 | 405.8 | 8.894 | 41.7 |
| 2 | 5965 | 4226 | 1739 | 361.3 | 4.885 | 43.1 |
| 3 | 9441 | 6018 | 3423 | 371.5 | 9.26 | 41.9 |
| 4 | 12494 | 9486 | 3008 | 387.0 | 7.807 | 42.1 |
| 5 | 15689 | 12544 | 3145 | 397.1 | 7.949 | 40.4 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 407 s.
