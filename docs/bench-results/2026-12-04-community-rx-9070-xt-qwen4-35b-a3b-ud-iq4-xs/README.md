# Community benchmark on AMD Radeon RX 9070 XT

Measured on 2026-12-04 by `@shoeb0x` with `tools/strata_bench.py --long` (suite 1, 3 runs per test, medians with ranges) and a supplementary controlled long-context `--basinkv` + NIAH sweep (`8K` to `505K` cold tokens, `n=1` per depth). First physical AMD RDNA4 (`gfx1201`) verification of the prebuilt `v0.2.20-poly.10` Windows HIP archive and `--basinkv`.

## Hardware and software

- GPU and VRAM: AMD Radeon RX 9070 XT, 16 GiB VRAM (`gfx1201`, headless discrete GPU — display driven by Ryzen 9 9950X3D integrated RDNA2 graphics; full 16 GiB uncontested)
- PCIe link: Gen5 x16 (`DEVPKEY_PciDevice_CurrentLinkSpeed=5`, `CurrentLinkWidth=16`)
- CPU: AMD Ryzen 9 9950X3D 16-Core Processor (16 cores, 32 threads); installed RAM: 61.6 GiB (64 GB DDR5-6000); storage: WD_BLACK SN7100 2TB SSD/NVMe
- OS: Windows 11 Pro (10.0.26200); GPU driver: Adrenalin 26.11.2 (`32.0.32029.2010`); ROCm runtime (bundled): `10.2.0a20260930` (`hipblaslt_version=100500`)
- PolyStrata: `v0.2.20-poly.10` (`df2c3ff3002cd8af4c914c7fe4ee21379a5210d3`); prebuilt release archive `strata-poly-windows-x64-hip-rdna4-da0e075dee237a14.zip` (`strata-poly.exe` SHA-256 `13F3FF01D5663EA866593237BCD2CDE4E8B1752B9FB200FCD135B4FC098B5282`, engine reports `0.1.66`)
- Background workloads: desktop idle (display on iGPU); default stock GPU power limit (no overclock or undervolt)

## Model and configuration

- Model and quantization: `unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ4_XS` (`Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` + `00002-of-00002.gguf`, 29.84 GB total; embedded MTP `blk.40` present)
- Context: `524288` tokens (`262144` for the `--no-draft` control arm); parallel slots: `1`
- Settings: HIP backend (`gfx1201`), `--basinkv` (default `quest` INT8 block index, `int8` pinned host KV, `2048`-token FP16 hot slab), `--threads 12`, `expert_slots=6328` (`10364 MiB` GPU expert cache); thinking off for both suites; greedy decoding (`temperature=0`)

```text
strata-poly.exe --model Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --max-context 524288 --threads 12 --basinkv
```

## Method

### 1. Official speed suite (`tools/strata_bench.py --long`)

Run by `python tools/strata_bench.py --long` against the HTTP API of a PolyStrata server (`serve.server --engine strata --offline`, model loaded in `12.5 s`, loading not timed). One warm-up chat and a 1K calibration prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs (`n=9`)
- 4K / 16K / 32K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each (`n=3`)
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers, 64 new tokens per turn, 3 sessions (`n=15` follow-up turns)

### 2. Controlled BasinKV long-context + NIAH sweep (`8K` to `505K`)

Run by `bench_basinkv_controlled.py` against the same `strata-poly.exe` binary (`v0.2.20-poly.10`) with three explicit controls:
1. Two untimed warmup requests before each arm (HIP graphs captured and GPU expert cache warmed).
2. Unique token-0 UUID per request with explicit assertion `cache_n == 0` (zero KV/prefix reuse).
3. Each request plants a unique archive audit tag at ~48% depth in a multi-topic haystack and asks for the tag on line 1 followed by a 4-sentence technical explanation of an unrelated topic (`max_tokens=160`), preventing haystack-echo MTP inflation. Both `--no-draft` (Arm B, 256K) and embedded MTP (Arm A, 512K) were tested (`n=1` per context length).

## Results

### Official suite (`tools/strata_bench.py --long`)

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 85.6 (55.1-103.7) | 0.21 (0.20-0.32) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 2140.9 (2112.7-2202.7) | not measured | 1.90 (1.85-1.93) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 2682.9 (2539.8-2708.5) | not measured | 6.08 (5.99-6.36) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 2519.7 (2498.0-2526.0) | not measured | 12.75 (12.73-12.86) |
| agent session, follow-up turns | 14937 (14935-14947) at the last turn | see below | up to 64 | 3 | see below | 110.8 (97.0-127.6) | 1.86 (1.23-2.01) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token. Zero failed or skipped requests (`elapsed_s=120.5 s`). Aggregate embedded MTP draft acceptance across all 36 requests in `results.json`: `1048 / 1498` (`70.0%`).

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.1 % (69.1-69.1); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14142 (14141-14142) new tokens of the files are read once); first turn (nothing cached) first token: 0.42 s (0.42-0.44). Corpus: `repo_docs` (53cd19872111) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 1337.6 | 0.436 | 87.5 |
| 1 | 4058 | 562 | 3496 | 1926.8 | 1.842 | 99.5 |
| 2 | 5720 | 4121 | 1599 | 1350.8 | 1.229 | 97.0 |
| 3 | 9085 | 5780 | 3305 | 1702.7 | 1.969 | 105.1 |
| 4 | 11937 | 9138 | 2799 | 1559.9 | 1.813 | 117.1 |
| 5 | 14947 | 11999 | 2948 | 1543.5 | 1.931 | 100.8 |

Per-request data: `results.json`.

### Controlled BasinKV long-context + NIAH sweep (`8K` to `505K`, `cache_n = 0`, `n = 1` per point)

| Arm / Run | Cold prompt tokens | `cache_n` | Generated tokens | Prompt tok/s | Decode tok/s | MTP accept | Expert cache hit | Dedicated VRAM (after) | RAM free (after) | Wall (s) | NIAH (48% depth) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `nodraft_8k` *(first BasinKV >2K)* | 8335 | 0 | 160 | 2409.7 | 54.3 | off (`--no-draft`) | 95.6% | 13.99 GB | 21.12 GB | 6.54 | PASS |
| `nodraft_64k` *(warm baseline)* | 66669 | 0 | 160 | 1977.3 | 71.6 | off (`--no-draft`) | 97.5% | 14.27 GB | 19.52 GB | 36.12 | PASS |
| `mtp_8k` *(first BasinKV >2K)* | 8334 | 0 | 160 | 2291.6 | 62.4 | 66.4% (`71/107`) | 91.8% | 14.00 GB | 17.12 GB | 6.35 | PASS |
| `mtp_32k` | 32897 | 0 | 160 | 2324.9 | 76.8 | 74.0% (`57/77`) | 94.6% | 13.69 GB | 14.77 GB | 16.40 | PASS |
| `mtp_64k` | 66667 | 0 | 160 | 1933.4 | 86.9 | 71.3% (`72/101`) | 95.8% | 14.22 GB | 14.63 GB | 36.69 | PASS |
| `mtp_128k` | 134316 | 0 | 142 | 1431.4 | 79.9 | 69.2% (`54/78`) | 95.2% | 14.22 GB | 14.83 GB | 95.81 | PASS |
| `mtp_256k` | 267808 | 0 | 160 | 938.1 | 76.2 | 66.0% (`66/100`) | 95.1% | 14.22 GB | 15.24 GB | 287.82 | PASS |
| `mtp_500k` | 505091 | 0 | 160 | 578.8 | 83.2 | 64.5% (`69/107`) | 95.7% | 14.28 GB | 15.30 GB | 874.98 | PASS |

Per-run JSON and script: `basinkv_8k_to_505k_rigorous.json`, `bench_basinkv_controlled.py`. Dedicated VRAM and free RAM are Windows Performance Counter / CIM snapshots taken immediately after each request (decimal GB).

## Notes from the submitter

- **Physical AMD RDNA4 (`gfx1201`) HIP + BasinKV verification:** The `v0.2.20-poly.10` release notes and `docs/BASINKV.md` note that AMD HIP and BasinKV were compiled cleanly under ROCm `10.2.0a20260930` but not yet run on physical AMD GPU hardware. On a Windows 11 RX 9070 XT (`gfx1201`, Adrenalin `26.11.2`), the official prebuilt `strata-poly-windows-x64-hip-rdna4-da0e075dee237a14.zip` loaded and ran with zero HIP errors, zero TDR resets, flat dedicated VRAM (`13.69-14.28 GB` from `8K` to `505K`), and `8/8` exact NIAH recall across `8,334` to `505,091` cold tokens.
- **Embedded MTP (`blk.40`) on RDNA4:** Unlike the Strata PR `#7774` sidecar issue reported in `#433`, `strata-poly` embedded MTP (`blk.40`) worked out of the box on `gfx1201` (`70.0%` aggregate acceptance across `results.json`; `64.5%-74.0%` on novel technical prose in `basinkv_8k_to_505k_rigorous.json`). One minor telemetry quirk: `/metrics` (`engine_info.drafting`) reported `"off"` even though `timings.draft_n` and `timings.draft_n_accepted` were active on every request.
- **Thermal & clock stability under sustained `505K` load:** Sampled via AMD ADL2 (`atiadlxx.dll`) mid-prefill during the `14.6 min` `505,091`-token run: RX 9070 XT held `99%` compute at `2863 MHz`, Edge `63 C`, Hotspot `89 C`, VRAM `81 C`, Fan `1987 RPM` (`39%`); Ryzen 9 9950X3D SoC `59 C`, `89 W` package, `THROTTLER_STATUS=0`.

## Correctness and limitations

- The `tools/strata_bench.py --long` suite measures speed only (`n=3` per test, `0` failures).
- The `basinkv_8k_to_505k_rigorous.json` sweep verified exact needle recall (`8/8` PASS at ~48% depth across `8K-505K`) and `cache_n == 0` on every run, with `n=1` per context depth.
- **Observed boundary / failure:** An initial `14,750`-entry `500K` prompt (`~523.2K` prompt tokens + `160` max_tokens + framing slack) exceeded the `524,288` context cap and returned `HTTP 400` cleanly without crashing the server; resizing to `14,100` entries (`505,091` prompt tokens) succeeded.
- **Not run:** Dense KV without `--basinkv` (`--kv fp16`, `--kv q8_0`), `--basinkv-index sphere` / `wht_int4`, external `DFlash2` drafter, vision (`mmproj`), `--batch > 1`, thinking-on suites, and multi-GPU splits.
