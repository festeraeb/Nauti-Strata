# Community benchmark on NVIDIA GeForce RTX 2060 SUPER

Measured on 2026-11-28 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 2060 SUPER, 8 GiB VRAM
- CPU: AMD Ryzen 5 5600G with Radeon Graphics (6 cores, 12 threads); installed RAM: 31.4 GiB; storage: WALRAM 1TB SSD/NVMe; WDC WD10EZEX-08WN4A0 HDD/SATA
- OS: Windows 11 (10.0.26200); GPU driver: 621.24; CUDA (driver supports up to): 13.5; engine built for CUDA 13.0
- PolyStrata: project 0.1.66, commit 42e489d14 (main); engine 0.1.66
- GPU detail (after the run, near idle): power_limit_w=175.00, power_draw_w=150.26, pcie=gen3 x16, pstate=P2, temp_c=72.30
- Background workloads: no application was open during the run. Windows itself and the processes that stay in the notification area held about 1.2 GiB of VRAM before the model loaded; other desktop activity was not recorded (GPU power limit/draw read above).

## Model and configuration

- Model and quantization: ornith-1.5-35b-a3b-apex-i-quality
- Context: 131072 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
strata-poly.exe --model Ornith-1.5-35B-A3B-APEX-MTP-I-Quality.gguf --max-context 131072 --expert-profile expert-profile.txt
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
| short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 55.6 (45.2-56.8) | 0.65 (0.54-0.79) |
| 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 cap | 3 | 758.6 (746.6-763.4) | not measured | 5.36 (5.31-5.42) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 959.8 (957.7-962.0) | not measured | 16.79 (16.73-16.84) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 908.6 (907.5-911.0) | not measured | 35.31 (35.21-35.38) |
| agent session, follow-up turns | 14920 (14910-14924) at the last turn | see below | up to 64 | 3 | see below | 51.9 (45.7-58.3) | 6.28 (4.18-6.68) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

Memory: the engine sizes its expert cache to the free VRAM at each request. The log shows 3.3-4.2 GiB resident (1,930-2,572 experts) with 525-571 MiB of VRAM left after each request, for a 22.1 GB model on an 8 GiB card. The first of the three chat runs decodes at 45-48 tok/s and the next two at 55-57 as that cache fills; the median covers all nine requests.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 68.6 % (68.6-68.6); earlier-turn tokens read again per session: 268 (258-272) (earlier turns that the cache did not hold; the 14078 (14078-14078) new tokens of the files are read once); first turn (nothing cached) first token: 1.88 s (1.88-1.91). Corpus: `repo_docs` (53e7037ff848) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 609 | 0 | 609 | 327.5 | 1.908 | 51.2 |
| 1 | 4080 | 602 | 3478 | 557.3 | 6.28 | 47.7 |
| 2 | 5718 | 4073 | 1645 | 395.4 | 4.225 | 50.6 |
| 3 | 9071 | 5711 | 3360 | 509.0 | 6.665 | 54.1 |
| 4 | 11921 | 9064 | 2857 | 478.1 | 6.008 | 50.5 |
| 5 | 14910 | 11914 | 2996 | 457.5 | 6.604 | 45.7 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 356 s.
