# Community benchmark on NVIDIA RTX A5000 Laptop GPU

Measured on 2026-12-04 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA RTX A5000 Laptop GPU, 16 GiB VRAM
- CPU: Intel(R) Xeon(R) W-11855M CPU @ 3.20GHz (6 cores, 12 threads); installed RAM: 127.2 GiB; storage: Msft Virtual Disk SSD/File Backed Virtual; NVMe BIWIN NV7400 2TB SSD/RAID; NVMe Samsung SSD 970 EVO Plus 2TB SSD/RAID; NVMe KXG60ZNV1T02 NVMe KIOXIA 1024GB SSD/RAID
- OS: Windows 11 (10.0.26300); GPU driver: 621.40; CUDA (driver supports up to): 13.5; engine built for CUDA 13.0
- PolyStrata: project 0.1.66, main at df2c3ff30 (plus one unrelated local change to terminal/setup.py), ready-made engine 0.1.66 (src da0e075dee237a14, CUDA 13.0)
- GPU detail (after the run, near idle): power_limit_w=[N/A], power_draw_w=100.62, pcie=gen4 x8, pstate=P0, temp_c=60.84
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-q4_k_xl (the run config copy has `"drafting": "mtp"`: the embedded MTP layer drafts, no DFlash2)
- Context: 131072 tokens; parallel slots: 1
- Settings: the install's configuration with `"drafting": "mtp"` added (the server then removes the DFlash2 `--draft-model` argument at start); thinking off for the suite; temperature 0

```text
strata-poly.exe --model Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --max-context 131072 --expert-profile expert-profile.txt --conversation-cache-mib auto
```

## Method

Run by `python tools/strata_bench.py --long` against the HTTP API of a PolyStrata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 89.6 (73.7-107.5) | 0.35 (0.32-0.51) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 1114.6 (1114.0-1114.7) | not measured | 3.65 (3.63-3.65) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 1321.9 (1315.3-1327.6) | not measured | 12.23 (12.12-12.26) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 1308.6 (1302.0-1317.8) | not measured | 24.56 (24.36-24.69) |
| agent session, follow-up turns | 14924 (14919-14938) at the last turn | see below | up to 64 | 3 | see below | 94.6 (80.0-101.9) | 3.76 (2.46-4.07) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.0 % (69.0-69.1); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14142 (14141-14142) new tokens of the files are read once); first turn (nothing cached) first token: 0.93 s (0.91-1.00). Corpus: `repo_docs` (53cd19872111) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 573.2 | 0.998 | 71.2 |
| 1 | 4053 | 557 | 3496 | 938.9 | 3.752 | 87.1 |
| 2 | 5715 | 4116 | 1599 | 653.1 | 2.518 | 93.4 |
| 3 | 9071 | 5766 | 3305 | 822.1 | 4.065 | 96.5 |
| 4 | 11923 | 9124 | 2799 | 779.8 | 3.632 | 96.0 |
| 5 | 14924 | 11976 | 2948 | 766.1 | 3.889 | 80.0 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 210 s.
