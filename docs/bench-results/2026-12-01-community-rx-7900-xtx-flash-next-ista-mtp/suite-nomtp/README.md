# Community benchmark on AMD Radeon RX 7900 XTX

Measured on 2026-12-01 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon RX 7900 XTX, 24 GiB VRAM
- CPU: AMD Ryzen 7 7800X3D 8-Core Processor (8 cores, 16 threads); installed RAM: 90.0 GiB; storage: sda     Samsung SSD 860 PRO 2TB sata; zram0; nvme0n1 CT1000T700SSD3          nvme
- OS: Linux 7.3.6-3-cachyos; GPU driver: not read; CUDA (driver supports up to): not read
- PolyStrata: project 0.1.66, commit not a git checkout; engine 0.1.66
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: ista-qwen3.8-flash-next-gsq-rco-iq3_s
- Context: 262144 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged (hip backend); thinking off for the suite; temperature 0

```text
strata --pack ista-iq3_s --native Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf --ple-gguf Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf --expert-profile expert-profile.bin --expert-cache auto --prefill auto:16384 --spec 4 --spec-min-p 0.5 --max-context 262144 --kv int8 --vision --kv-resident 32768 --vram-reserve-mib 1024 --conversation-cache-mib 8192 --conversation-cache-slots 8 --prompt-cache 12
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
| short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 54.8 (52.8-57.6) | 0.58 (0.52-0.79) |
| 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 cap | 3 | 1783.4 (1687.5-1858.8) | not measured | 2.27 (2.18-2.40) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 2829.7 (2465.5-3151.7) | not measured | 5.70 (5.12-6.54) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 3439.8 (3336.5-3442.5) | not measured | 9.35 (9.34-9.64) |
| agent session, follow-up turns | 14987 (14916-14988) at the last turn | see below | up to 64 | 3 | see below | 60.4 (52.5-66.1) | 1.71 (1.18-2.61) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.3 % (69.2-69.3); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14101 (14100-14102) new tokens of the files are read once); first turn (nothing cached) first token: 1.56 s (1.27-3.44). Corpus: `repo_docs` (53e7037ff848) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 609 | 0 | 609 | 178.4 | 3.435 | 55.0 |
| 1 | 4074 | 629 | 3445 | 1702.9 | 2.049 | 52.5 |
| 2 | 5738 | 4137 | 1601 | 1300.0 | 1.256 | 54.3 |
| 3 | 9109 | 5801 | 3308 | 1671.0 | 2.008 | 58.0 |
| 4 | 11974 | 9172 | 2802 | 1795.9 | 1.586 | 58.0 |
| 5 | 14988 | 12037 | 2951 | 1743.8 | 1.718 | 58.6 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 130 s.
