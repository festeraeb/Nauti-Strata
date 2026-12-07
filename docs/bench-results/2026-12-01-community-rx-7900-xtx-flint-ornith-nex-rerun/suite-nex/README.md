# Community benchmark on AMD Radeon RX 7900 XTX (gfx1100)

Measured on 2026-12-01 with `terminal/tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon RX 7900 XTX (gfx1100), 24 GiB (24,560 MiB), one card; the desktop also uses it
- CPU: AMD Ryzen 7 7800X3D (8 cores, 16 threads); installed RAM: 90.0 GiB (96 GB DDR5-6000); storage: NVMe CT1000T700SSD3 and a Samsung SSD 860 PRO 2TB SATA
- OS: CachyOS Linux, kernel 7.3.6-3-cachyos; ROCm 10.2.0 in `/opt/rocm` (installed package set mixed 10.1/10.2); HIP backend
- PolyStrata: **v0.2.20-poly.6**, source checkout `ce7010d6cd1e15e6defed027360fd49de9afb246`; engine 0.1.66 (`strata --version`). `strata_commit` in `results.json` is `null` because the `strata-poly` binary is not a git checkout; the commit above is the source revision it was built from.
- Background load: `llama-swap` was stopped, the GPU was exclusive; `bge-m3-embed.service` (llama-server, CPU, port 8081) kept running. Its load was not measured.

## Model and configuration

- Model: **Nex-N2.5-mini IQ4_XS**, file size 19,886,930,048 B, SHA-256 `0ade6400…c1690`. The earlier `results.json` files carry no size or hash; the hash here is the file present now and matches the value recorded at download time (the `whole` marker).
- Model id: `nex-agi_nex-n2.5-mini-iq4_xs`; quantization IQ4_XS.
- Context: 65536 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged (hip backend); thinking off for the suite; temperature 0

```text
strata-poly --model nex-agi_Nex-N2.5-mini-IQ4_XS.gguf --max-context 65536 --expert-profile expert-profile.txt --conversation-cache-mib auto --tail-skip 6 --prompt-batch 2048 --kv-whole
```


## Method

Run by `python terminal/tools/strata_bench.py --long` against the HTTP API of a PolyStrata server (started by the benchmark from the install configuration); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `terminal/tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 44 (41-49) | 0 | 100 (100-100) | 9 | not measured | 135.8 (133.8-141.5) | 0.44 (0.44-0.48) |
| 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 cap | 3 | 3393.3 (3287.3-3481.2) | not measured | 1.26 (1.23-1.31) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 3176.1 (3167.8-3180.7) | not measured | 5.13 (5.12-5.15) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 2388.3 (2379.8-2399.4) | not measured | 13.50 (13.44-13.55) |
| agent session, follow-up turns | 14970 (14960-14975) at the last turn | see below | up to 64 | 3 | see below | 122.9 (109.2-137.3) | 1.43 (0.90-1.66) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 68.7 % (68.7-68.7); earlier-turn tokens read again per session: 275 (264-279) (earlier turns that the cache did not hold; the 14094 (14093-14094) new tokens of the files are read once); first turn (nothing cached) first token: 0.58 s (0.58-0.61). Corpus: `repo_docs` (53e7037ff848) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 607 | 0 | 607 | 1132.7 | 0.612 | 150.2 |
| 1 | 4075 | 606 | 3469 | 3190.5 | 1.162 | 130.1 |
| 2 | 5732 | 4074 | 1658 | 2034.9 | 0.905 | 137.3 |
| 3 | 9102 | 5731 | 3371 | 2429.2 | 1.468 | 119.3 |
| 4 | 11964 | 9101 | 2863 | 2103.0 | 1.441 | 121.4 |
| 5 | 14975 | 11963 | 3012 | 1906.1 | 1.662 | 109.2 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Compared with the earlier run

The same model was measured before on the same card with PolyStrata 0.1.45. The old values, the difference in percent and every known condition change are in the [folder README](../README.md). This page stays the plain record of the 2026-12-01 run. The old run used `tools/strata_bench.py` (now `terminal/tools/strata_bench.py`).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, the amdgpu sysfs counter and the OS; background load is not recorded. The paths in `results.json` are relative; the engine log excerpt has placeholders for the private paths. Total time of the suite: 104 s.
