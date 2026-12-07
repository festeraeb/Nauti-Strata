# Community benchmark on AMD Radeon RX 7900 XTX

Measured on 2026-12-01 by @dontaskmeformyname. Flint, Ornith and Nex re-run on PolyStrata 0.2.20-poly.6
on one RX 7900 XTX (gfx1100). Measurement only, no engine changes. Three earlier community runs were repeated with the
current engine on the same card: Flint (PR #156) and Ornith 1.5 plus Nex-N2.5-mini (PR #182). The same Ornith GGUF
was also run through `tools/bench/bench_vs_llama.py` against llama.cpp, as in the earlier report. This is not a
controlled A/B: the engine, the OS, the ROCm stack, llama.cpp and the installed RAM all changed. Every known
difference is listed under [Differences from the earlier runs](#differences-from-the-earlier-runs).

## Thanks

Thanks to **VecSzn**, who merged the earlier reports (#156 and #182) and maintains PolyStrata's AMD/HIP path, its MTP
draft layer and its benchmark tool. The numbers below are the result: decode is 4.5–20.0 % faster than on 0.1.45 on
all three models. The same runs also measured regressions: 4K prefill is 15.9 % slower on Flint and 17.4 % slower
on Nex, the short-chat first token is about 0.3 s later on all three models, and at 32K PolyStrata's decode lead over
plain llama.cpp fell from +16.9 % to +0.8 %. They are reported as measured, not smoothed away.

## Hardware and software

| | Old (2026-11-10 / 2026-11-15) | New (2026-12-01) |
| --- | --- | --- |
| GPU | AMD Radeon RX 7900 XTX (gfx1100), 24 GiB, one card | Same card, 25,753,026,560 B (24,560 MiB); it only drives the monitor, the desktop renders on the integrated GPU |
| CPU | AMD Ryzen 7 7800X3D, 8 cores / 16 threads | Same |
| RAM | **30.6 GiB** | **90.0 GiB** (96 GB DDR5-6000 installed; 90.0 GiB visible to the OS) |
| OS / kernel | CachyOS, 7.3.3-1 (Flint) and 7.3.4-1 (Ornith, Nex) | CachyOS, 7.3.6-3-cachyos |
| ROCm | 7.2.4 | 10.2.0 in `/opt/rocm`; installed package set mixed (`rocm-core` 10.2-1.1, `hip-runtime-amd` 10.1-2, `hipblaslt` 10.1-1, `rocblas` 10.1-2) |
| PolyStrata | Flint: `0.1.45-poly.7` (PR #156; its `results.json` records engine 0.1.45, commit `fabae0d6`). Ornith/Nex: 0.1.45 (PR #182; Ornith `67dde645`, Nex `4eab97d5`) | **v0.2.20-poly.6**, commit `ce7010d6cd1e15e6defed027360fd49de9afb246` |
| Engine | 0.1.45, built on this machine | 0.1.66 (`~/models/bin/strata-poly`, SHA-256 `ef701f73…`; same commit as `~/models/bin/strata`, SHA-256 `12775147…`); the build uses `-DSTRATA_Q6K_EXPERTS=ON` |
| llama.cpp (only `vs-llama`) | `0a66ac7`, version `0.9.0-dev`, HIP source build | `9a278b02b`, `1.1.0-dev` build 12855, HIP source build |

## Model and configuration

The old `results.json` files contain only the model name and quantization, no file size or hash, so a byte-for-byte
comparison with the old files is not possible. The files used now are:

| Model | File | Size | SHA-256 |
| --- | --- | ---: | --- |
| Flint 40B-A2.5B UD-Q3_K_XL | `flint-UD-Q3_K_XL.gguf` | 18,494,977,472 B | `91b8d85a…c350c` |
| Ornith 1.5 35B-A3B APEX-MTP-I-Compact | `Ornith-1.5-35B-A3B-APEX-MTP-I-Compact.gguf` | 17,437,861,408 B | `67e6cdff…f4165` |
| Nex-N2.5-mini IQ4_XS | `nex-agi_Nex-N2.5-mini-IQ4_XS.gguf` | 19,886,930,048 B | `0ade6400…c1690` |

The hashes match the values recorded at download time (the `.done` markers; Nex has only a `whole` marker).

## Method

The community guide's quick suite, `terminal/tools/strata_bench.py --runs 3 --long`, started the server from each
model's configuration. Flint ran without `--long`, exactly as in the old run. Model loading is not timed; one warm-up
chat and a 1K prompt are discarded; every measured prompt carries a unique tag, so the conversation cache cannot
help the fresh-prompt tests. Speeds are the engine's own `prompt_per_second` / `predicted_per_second`; first-token
time is measured by the client over loopback HTTP. Each model ran in its own systemd unit
(`systemd-run --user --wait --unit=alte-… -p MemorySwapMax=0`), with `HIP_VISIBLE_DEVICES=0`, `llama-swap` stopped
and the GPU exclusive. `bge-m3-embed.service` (llama-server, CPU, port 8081) kept running; it did not run in the old
measurements, and its load was not recorded.

Configurations:

- **Flint:** production config, 65,536 context, `--expert-profile`, `--kv-whole`, `--prompt-batch 2048`,
  `--conversation-cache-mib 0`. The old run did not start the server (`started_server: false`), so its command is
  not recorded.
- **Ornith:** 65,536 context, `--expert-profile`, `--conversation-cache-mib auto`, `--vram-reserve-mib 0`,
  `--kv-whole`. Its GGUF contains an MTP head; the log shows draft acceptance, so the embedded head was active.
- **Nex:** 65,536 context, `--expert-profile`, `--conversation-cache-mib auto`, `--tail-skip 6`,
  `--prompt-batch 2048`, `--kv-whole`. Its GGUF has no `mtp.*` tensors, so it reads one token at a time.

## Results

Medians. Δ is (new − old) / old; positive is faster for throughput and slower for TTFT. The old values are the
medians from PR #156 and PR #182; the new values and their ranges are in the sub-folders.

### Flint 40B-A2.5B UD-Q3_K_XL

| Metric | Old (0.1.45-poly.7) | New (0.2.20-poly.6) | Δ |
| --- | ---: | ---: | ---: |
| Chat decode tok/s | 120.9 | **139.1** | **+15.1 %** |
| Agent session decode tok/s | 111.4 | **116.4** | **+4.5 %** |
| 4K prompt tok/s | 3495.9 | 2941.6 | **−15.9 %** |
| 16K prompt tok/s | 2315.4 | 2273.8 | −1.8 % |
| 32K prompt tok/s | not run | not run | — |
| Agent cache hit | 68.3 % | 68.2 % | −0.1 % |

### Ornith 1.5 35B-A3B APEX-MTP-I-Compact

| Metric | Old (0.1.45) | New (0.2.20-poly.6) | Δ |
| --- | ---: | ---: | ---: |
| Chat decode tok/s | 153.7 | **176.6** | **+14.9 %** |
| Agent session decode tok/s | 138.3 | **157.5** | **+13.9 %** |
| 4K prompt tok/s | 3434.7 | **3882.7** | **+13.0 %** |
| 16K prompt tok/s | 2798.7 | **3028.3** | **+8.2 %** |
| 32K prompt tok/s | 2188.6 | **2287.1** | **+4.5 %** |
| Agent cache hit | 68.6 % | 68.6 % | +0.0 % |

### Nex-N2.5-mini IQ4_XS

| Metric | Old (0.1.45) | New (0.2.20-poly.6) | Δ |
| --- | ---: | ---: | ---: |
| Chat decode tok/s | 113.2 | **135.8** | **+20.0 %** |
| Agent session decode tok/s | 105.8 | **122.9** | **+16.2 %** |
| 4K prompt tok/s | 4106.9 | 3393.3 | **−17.4 %** |
| 16K prompt tok/s | 3065.1 | **3176.1** | **+3.6 %** |
| 32K prompt tok/s | 2261.0 | **2388.3** | **+5.6 %** |
| Agent cache hit | 68.6 % | 68.7 % | +0.0 % |

The Nex 4K drop is stable over all three new requests (3287–3481 tok/s), so it is not one outlier. The cause was not
isolated; the launch arguments are the same here, so this run points at the engine's 4K
prefill path, not at a setting.

### First-token time

| Model | Chat TTFT s | 4K TTFT s | 16K TTFT s | 32K TTFT s |
| --- | ---: | ---: | ---: | ---: |
| Flint | 0.094 → **0.481** (+412 %) | 1.198 → 1.496 (+24.9 %) | 7.106 → 7.313 (+2.9 %) | — |
| Ornith | 0.153 → **0.473** (+209 %) | 1.198 → 1.415 (+18.1 %) | 5.766 → 5.682 (−1.5 %) | 14.670 → 14.439 (−1.6 %) |
| Nex | 0.118 → **0.443** (+275 %) | 1.002 → 1.257 (+25.4 %) | 5.263 → 5.135 (−2.4 %) | 14.205 → 13.501 (−5.0 %) |

All three short-chat first tokens are about 0.3 s later. The new engine's own log records 69–131 ms of prompt time
for Ornith's 43–51-token chat prompts and 234–397 ms for Flint and Nex, while the client's medians were
0.44–0.48 s on all three. The old client saw 0.09–0.15 s. For 4K, the new engine logs 0.96–1.39 s of prompt time
and the client saw 1.26–1.50 s. This report does not separate engine, server and client contributions, and does
not name a cause. It reports the difference as measured.

## VRAM and RAM

**RAM:** 30.6 GiB at the old measurements, **90.0 GiB now** (96 GB DDR5-6000). The conversation cache is auto-sized
from free RAM, so it grew: Ornith 7,424 → 8,192 MiB, Nex 7,936 → 8,192 MiB. Flint's auto `pool_workers` value fell
16 → 11. The expert cache also moved slightly: Flint 15,807 → 15,855 MiB (11,995 → 12,032 slots), Ornith
14,973 → 15,039 MiB (10,475 → 10,496), Nex 16,447 → 16,451 MiB (10,238 → 10,240). These are condition changes, not
model changes; they are part of why this is not a clean A/B.

**VRAM:** all three models fit at 65,536 context. The new engine logs, quoted in each sub-folder's
`engine-log-excerpt.txt`:

| Model | Engine line | VRAM free at the end |
| --- | --- | ---: |
| Flint | 12,032 of 12,032 routed experts in VRAM (15.5 GiB) | 2,841 MiB |
| Ornith | 10,496 of 10,496 routed experts in VRAM (14.7 GiB) | 4,504 MiB |
| Nex | 10,240 of 10,240 routed experts in VRAM (16.1 GiB) | 2,056 MiB |

For the old runs, the result files report 11,995 / 10,475 / 10,238 expert slots and 3,631 / 5,150 / 2,686 MiB free.
The old Ornith/Nex report states that all experts ran from VRAM. The old Flint run has no engine log in this folder
(it did not start the server), so its expert placement is not proven by a log line.

## PolyStrata vs llama.cpp on the same Ornith file (`vs-llama/`)

Run exactly as `docs/COMMUNITY_BENCHMARKS.md` describes: `bench_vs_llama.py run --rounds 3`, then `summary`.
Configs: `polystrata` (the install's config with `--max-context 36864`), `llama-mtp`
(`--fit on -fa on -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 2`) and `llama` (the same without
speculation). Context 36,864 for all three; 256 new tokens per request; the 4K prompt twice and the 32K prompt once
per round, at temperature 0 and 0.7. The rounds alternate the engine order; no errors.

| Config | Cell | Temp | n | Decode tok/s, old → new (Δ) | Prompt tok/s, old → new (Δ) | TTFT s, old → new (Δ) |
| --- | --- | ---: | ---: | --- | --- | --- |
| polystrata | 4K | 0.0 | 6 | 136.10 → **157.60** (+15.8 %) | 3515.2 → **4095.2** (+16.5 %) | 1.15 → 0.99 (−13.9 %) |
| polystrata | 4K | 0.7 | 6 | 141.60 → **152.80** (+7.9 %) | 3489.2 → **4082.0** (+17.0 %) | 1.16 → 0.99 (−14.7 %) |
| polystrata | 32K | 0.0 | 3 | 104.70 → **111.90** (+6.9 %) | 2104.5 → **2289.8** (+8.8 %) | 15.23 → 14.00 (−8.1 %) |
| polystrata | 32K | 0.7 | 3 | 101.70 → **109.20** (+7.4 %) | 2074.4 → **2273.5** (+9.6 %) | 15.45 → 14.10 (−8.7 %) |
| llama | 4K | 0.0 | 6 | 113.26 → **122.10** (+7.8 %) | 3350.5 → **4024.1** (+20.1 %) | 1.21 → 1.01 (−16.5 %) |
| llama | 4K | 0.7 | 6 | 113.32 → **122.08** (+7.7 %) | 3345.4 → **4006.6** (+19.8 %) | 1.21 → 1.01 (−16.5 %) |
| llama | 32K | 0.0 | 3 | 89.54 → **111.00** (+24.0 %) | 2664.3 → **3135.1** (+17.7 %) | 12.03 → 10.22 (−15.0 %) |
| llama | 32K | 0.7 | 3 | 89.39 → **111.02** (+24.2 %) | 2650.7 → **3148.7** (+18.8 %) | 12.09 → 10.18 (−15.8 %) |
| llama-mtp | 4K | 0.0 | 6 | 117.09 → 113.25 (−3.3 %) | 3222.8 → **3839.3** (+19.1 %) | 1.26 → 1.06 (−15.9 %) |
| llama-mtp | 4K | 0.7 | 6 | 111.34 → **119.89** (+7.7 %) | 3210.7 → **3832.3** (+19.4 %) | 1.26 → 1.06 (−15.9 %) |
| llama-mtp | 32K | 0.0 | 3 | 103.59 → **108.55** (+4.8 %) | 2501.0 → **2951.9** (+18.0 %) | 12.81 → 10.86 (−15.2 %) |
| llama-mtp | 32K | 0.7 | 3 | 101.27 → 97.18 (−4.0 %) | 2496.4 → **2939.8** (+17.8 %) | 12.84 → 10.90 (−15.1 %) |

Draft acceptance: PolyStrata 0.58–0.62 (old 0.61–0.66); llama-mtp 0.29–0.38 (old 0.30–0.37). VRAM peak: PolyStrata
19,418 MiB (old 18,938), llama 17,354 (old 16,709), llama-mtp 18,592 (old 18,116), on a 24,560 MiB card. The
PolyStrata engine log proves 10,496 of 10,496 routed experts in VRAM at 36,864 context; the llama.cpp server log does
not print its backend buffer sizes, so its placement rests on the card peak and the 17.4 GB file, not on a log line.

Computed from the medians above (temperature 0; old value in brackets):

| | Decode vs llama | Decode vs llama-mtp | Prompt vs llama | Prompt vs llama-mtp |
| --- | ---: | ---: | ---: | ---: |
| 4K | **+29.1 %** (+20.2 %) | **+39.2 %** (+16.2 %) | +1.8 % (+4.9 %) | +6.7 % (+9.1 %) |
| 32K | +0.8 % (+16.9 %) | +3.1 % (+1.1 %) | −27.0 % (−21.0 %) | −22.4 % (−15.9 %) |

What this shows on gfx1100, for this file:

- **4K:** PolyStrata decodes 29.1 % faster than plain llama.cpp and 39.2 % faster than llama.cpp with `draft-mtp`
  (old +20.2 % / +16.2 %). The lead grew.
- **32K:** PolyStrata and llama.cpp with `draft-mtp` decode about the same (+3.1 %); against plain llama.cpp the
  lead fell to +0.8 %, because llama.cpp itself gained 24.0 % against its old build.
- **Prompt at 32K:** llama.cpp reads it 27.0 % faster, so the first token comes 3.8 s earlier (10.2 s vs 14.0 s).
- **llama.cpp also improved on its own:** decode +7.7–24.2 %, prompt +17.7–20.1 % against the old llama.cpp build.
  The changed PolyStrata-vs-llama ratio therefore mixes two improvements; it is not a PolyStrata regression alone.

## What this shows

- Decode improved on all three models: +4.5…+20.0 % chat, +4.5…+16.2 % agent session. Ornith, whose GGUF contains
  an MTP head, has the highest decode (176.6 tok/s chat, 157.5 tok/s agent).
- Prefill is mixed. Ornith improves at every length (+4.5…+13.0 %); Nex improves at 16K/32K (+3.6/+5.6 %) but drops
  17.4 % at 4K; Flint drops 15.9 % at 4K and is flat at 16K.
- Short-chat first-token time is about 0.3 s later on all three models. The engine's own prompt time (69–397 ms
  depending on the model) does not account for the whole difference; the old client saw 0.09–0.15 s. This is a
  measured regression, not a rounding effect.
- Against llama.cpp, PolyStrata is clearly ahead at 4K decode and level at 32K decode; its 32K prompt is 27.0 %
  slower. Both engines got faster than their old builds.
- All three models fit in VRAM at 65,536 context. The extra RAM changed auto-sized caches; it did not change whether
  the models fit in VRAM.

## Differences from the earlier runs

- **RAM:** 30.6 GiB → 90.0 GiB (96 GB DDR5-6000). Auto-sized settings changed: conversation cache Ornith
  7,424 → 8,192 MiB and Nex 7,936 → 8,192 MiB; Flint `pool_workers` 16 → 11; expert cache slots as listed under
  [VRAM and RAM](#vram-and-ram).
- **PolyStrata and engine:** 0.1.45 (Flint `0.1.45-poly.7`) → v0.2.20-poly.6, engine 0.1.45 → 0.1.66. The old
  `strata-poly` was built in the checkout; the new binary is the production build (same commit as `strata`). The new
  build uses `-DSTRATA_Q6K_EXPERTS=ON`.
- **OS and ROCm:** kernel 7.3.3-1 / 7.3.4-1 → 7.3.6-3-cachyos; ROCm 7.2.4 → 10.2.0, with a mixed 10.1/10.2 package
  set.
- **llama.cpp:** `0a66ac7` (`0.9.0-dev`) → `9a278b02b` (`1.1.0-dev`, build 12855). This is a different engine
  version, not only a different PolyStrata version; its own numbers moved by up to +24.2 %.
- **Flint:** the old run did not start the server (`started_server: false`, `config: {}`, `launch: null`), so its
  command is not recorded. The new run used the production config with `--prompt-batch 2048`; whether the old run had
  that flag is unknown. The old run also had no `--long`, so there is no old 32K value.
- **Ornith/Nex:** the launch arguments are the old ones (absolute paths instead of relative). Ornith's MTP head is
  the one inside the GGUF, unchanged; Nex still has no MTP head.
- **Benchmark tool:** `tools/strata_bench.py` → `terminal/tools/strata_bench.py` (+179/−29 lines), but the test
  definitions (chat questions, 4K/16K/32K, agent session, sampling) are unchanged. New: the agent corpus is resolved
  through `doc_root()` and logged as `corpus_sha256` (`repo_docs`, `53e7037ff848`).
- **Agent corpus:** the project documents grew, so the last agent turn has slightly different token counts: Flint
  13,383 → 13,511, Ornith 15,030 → 14,937, Nex 15,062 → 14,970.
- **Background load:** `bge-m3-embed.service` (CPU) ran during all new runs; the old runs did not record it.
- **First-token time:** the short-chat values are about 0.3 s higher; see [First-token time](#first-token-time).
  This report does not assign a cause.
- **Order and repetition:** the old numbers are single runs from their own days; the new numbers are one run per
  model on 2026-12-01, with 3 requests per case. The ranges in the sub-folders are within that run, not a second-day
  repeat. Run-to-run drift is therefore unknown.

## Correctness and limitations

- One machine, one day, one quantization and one file per model. No second file, no vision, no recall, no long-context
  needle test, no concurrency run.
- Speed only. The suite has no pass/fail task, so this is not a quality or accuracy statement.
- Not a controlled A/B: the engine, OS, ROCm, llama.cpp and RAM all changed. The old Flint command is not recorded.
  A clean comparison would need the old build on this machine on the same day; that was not part of this run.
- The card also drives the monitor (the desktop renders on the integrated GPU); clocks and temperatures were not
  logged. The GPU was otherwise idle.
- Old model hashes are unavailable, so the old and new runs cannot be proven to use byte-identical files.
- Paths in the copied raw data are placeholders (`<models>`, `<PolyStrata>`, `<results>`).

Sub-folders: [`suite-flint/`](suite-flint/), [`suite-ornith/`](suite-ornith/), [`suite-nex/`](suite-nex/),
[`vs-llama/`](vs-llama/). The three suite folders each have `README.md`, `results.json` and an
`engine-log-excerpt.txt`; `vs-llama/` has the raw `.jsonl` files, `machine.json`, `summary.txt` and an
`engine-log-excerpt.txt`.
