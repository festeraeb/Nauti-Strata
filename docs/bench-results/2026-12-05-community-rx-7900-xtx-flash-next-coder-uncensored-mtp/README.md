# Community benchmark on AMD Radeon RX 7900 XTX

Measured on 2026-12-05 by @dontaskmeformyname. Qwen3.8-Flash-Next Coder IQ1_M and Qwen3.8-Flash-Next
Uncensored IQ3_XXS on this card, each with and without `--mtp`. Measurement only, no engine changes. The same
PolyStrata build and the same model files ran twice without MTP and once with the MTP draft head per model, on
one card, in the order Coder no MTP → Coder MTP → Coder no MTP → Uncensored no MTP → Uncensored MTP →
Uncensored no MTP. All six arms exited 0.

## Hardware and software

- GPU: AMD Radeon RX 7900 XTX (gfx1100), 24 GiB (24,560 MiB), one card. It only drives the monitor (HDMI); the
  desktop renders on the CPU's integrated GPU (KWin with `KWIN_DRM_DEVICES`, integrated GPU first).
- CPU / RAM: AMD Ryzen 7 7800X3D (8 cores, 16 threads); 90.0 GiB installed RAM.
- Storage: NVMe CT1000T700SSD3 and a Samsung SSD 860 PRO 2TB SATA; model files on the NVMe.
- OS: CachyOS Linux, kernel 7.3.7-2-cachyos.
- ROCm: 10.2.0 in `/opt/rocm/.info/version`; installed packages `rocm-core` 10.2-1.1, `hip-runtime-amd` 10.2-1,
  `hipblaslt` 10.2-2, `rocblas` 10.2-2. HIP backend. `hipconfig --version` reports `7.17.0-0000000`.
- PolyStrata: **v0.2.20-poly.7**, source checkout `0d73bb2946`; engine 0.1.66 (`strata --version`), the
  production build installed as `~/models/bin/strata`. The `strata_commit` field in `results.json` is `null`
  because that binary is not a git checkout; the commit above is the production source revision it was built
  from.
- Background load: nothing else on the GPU; other desktop programs were not closed or measured.

## Models and configuration

- **Coder**: **Qwen3.8-Flash-Next GSQ-RCO Coder IQ1_M** from
  [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF),
  upload revision not recorded, two shards: `Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf`
  (29,608,446,496 B) and `...-00002-of-00002.gguf` (28,800,138,432 B), 58.4 GB in all. Pack `ista-coder-iq1_m`,
  tokenizer from that pack, expert profile `terminal/data/expert-profile-coder.bin`, context 262,144, KV `int8`,
  `--kv-resident 32768`, PLE table from shard 00002, vision on (not exercised by this suite).
- **Uncensored**: **OrcaRouter Qwen3.8-Flash-Next Uncensored IQ3_XXS** from
  [orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF),
  upload revision not recorded, two shards: `Qwen3.8-Flash-Next-Uncensored-IQ3_XXS-00001-of-00002.gguf`
  (44,637,691,008 B) and `...-00002-of-00002.gguf` (40,564,977,024 B), 85.2 GB in all. The PLE table is in
  shard 00001, so `--native` and `--ple-gguf` name the same first shard, as [ORCA.md](../../ORCA.md) describes.
  Pack `orca-iq3_xxs` built with `--compat-bf16`, tokenizer from that pack, expert profile
  `terminal/data/expert-profile.bin`, context 262,144, KV `int8`, `--kv-resident 32768`, vision on (not
  exercised).
- Both GGUFs are larger than the card. The engine keeps the expert arena in RAM and streams the experts that the
  cache does not hold: the engine logs `loaded 23.42 GiB` (Coder) and `loaded 49.80 GiB` (Uncensored), and
  [ORCA.md](../../ORCA.md) gives about 49.8 GiB of free system RAM for the Orca expert arena alone.
- The GSQ-RCO Coder GGUF contains no MTP head, and neither does the OrcaRouter GGUF. Both MTP arms use the head
  from the ISTA set of this PR, prepared from the BF16 checkpoint
  [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) revision
  `de4b8e4d43b917e7706784d8bb445c9af86a3540`: 31 `mtp.*` tensors fetched and SHA-256-verified (5.214 GB),
  packed as Q2_0 (`mtp-q2_0.gguf`, 889,017,216 B, SHA-256
  `a22206a4d74eafbf31063a84610292535fb3b49af9a339963817fd04aed81e4d`), and written as the runtime folder
  `rt/` with `experts.bin` (707,788,800 B, SHA-256
  `09398406be61f1f54c93861f449e48b8df0bfccbc9ec9b2b7636775a6ea9244f`), `dense.bin` (116,099,072 B,
  SHA-256 `c724dc0b0822ada5d2977bf5bde821605feabaa64ea2e0045b67ca656329070a`), `dense.txt`, and
  `draft_vocab.bin` (425,196 B, SHA-256 `b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91`).
  In both MTP arms the engine log says `draft layer loaded (Q2_0 S2), 835 MiB of VRAM (experts 675, dense 111)`
  and `draft head over 106299 tokens` (212.9 MiB for the Coder, 178.4 MiB for the Uncensored arm). With the head
  the expert cache holds 8,280 slots instead of 8,846 (Coder) and 8,465 instead of 8,975 (Uncensored).

The launch command for the Coder MTP arm (the no-MTP arm is identical without the last two lines; the
Uncensored config differs in the pack, model files and expert profile):

```text
strata --pack <models>/packs/ista-coder-iq1_m \
  --native <models>/ista-flash-next-coder-iq1_m/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf \
  --ple-gguf <models>/ista-flash-next-coder-iq1_m/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00002-of-00002.gguf \
  --expert-profile <PolyStrata>/terminal/data/expert-profile-coder.bin \
  --expert-cache auto --prefill auto:16384 --spec 4 --spec-min-p 0.5 \
  --max-context 262144 --kv int8 --vision --kv-resident 32768 --vram-reserve-mib 1024 \
  --conversation-cache-mib 8192 --conversation-cache-slots 8 --prompt-cache 12 \
  --mtp <models>/packs/qwen38-flash-next-mtp/rt
```

Both models ran with the production `cmd_prefix` environment: `STRATA_HIPBLASLT_TUNING` pointing at the gfx1100
table `gfx1100-hipblaslt-100401.txt`, `STRATA_SCORES_THREAD=1`, `STRATA_KV_HOST_DMA=1`, `STRATA_EXPDEC=1`. The
only configuration difference between the arms of a model is `--mtp` (their log paths also differ). Thinking is
off for this suite, as the tool does it. The four configs are in the arm folders (`config.json`), with
`<models>`, `<PolyStrata>` and `<results>` in place of the local paths.

## Method

The community guide's quick suite, exactly `python terminal/tools/strata_bench.py --url http://127.0.0.1:8095
--config <cfg> --runs 3 --long`, with the server started from the run config
(`server.py --engine strata --config <cfg> --port 8095`) and stopped after each arm. Model loading is not timed.
One warm-up chat and a 1K prompt are discarded; every measured prompt carries a unique tag, so the fresh-prompt
tests cannot reuse the conversation cache. Speeds are the engine's own `prompt_per_second` /
`predicted_per_second`; first-token time is measured by the client over loopback HTTP. No request was retried.
Suite duration after loading: Coder 138 s / 132 s / 144 s; Uncensored 145 s / 183 s / 179 s (no MTP r1 / MTP /
no MTP r2). This is **not** the draft standard protocol (`strata bench run`); it is the quick speed check the
community guide and the earlier reports in this folder use.

## Results

Medians over three runs; ranges are the lowest and highest run. `n` is 9 for chat, 3 for each prompt test and
15 for the agent follow-up turns per arm. Chat sent 46 (43-51) prompt tokens and 100 generated tokens per
request; the prompt tests sent 4,019 / 16,058 / 32,049 tokens with 0 reused and a 24-token cap; the agent's last
turn carried 14,929-14,990 tokens per arm (medians) at a 69.19-69.27 % cache hit with a 64-token cap. Per-request
data is in each arm's `results.json`.

### Coder IQ1_M

| Case | no MTP r1 | MTP | no MTP r2 | MTP vs mean |
| --- | ---: | ---: | ---: | ---: |
| Chat decode tok/s | 61.5 (59.1-63.4) | **91.0 (76.9-111.3)** | 63.1 (60.7-65.5) | **+46.1 %** |
| Agent decode tok/s | 64.1 (58.7-75.0) | **97.7 (85.9-124.6)** | 63.4 (22.7-72.5) | **+53.3 %** |
| 4K prompt tok/s | 2,273.4 (2,262.1-2,284.0) | 2,333.1 (2,325.9-2,348.9) | 2,059.8 (1,784.6-2,333.2) | +7.7 % |
| 16K prompt tok/s | 2,278.1 (2,259.7-2,398.7) | 2,666.3 (2,663.8-2,673.0) | 2,411.7 (2,409.5-2,425.6) | **+13.7 %** |
| 32K prompt tok/s | 2,539.4 (2,295.9-2,569.0) | 2,166.3 (2,145.0-2,513.7) | 2,517.5 (2,341.0-2,584.2) | **−14.3 %** |
| Chat TTFT s | 0.27 (0.23-0.83) | 0.27 (0.23-1.71) | 0.35 (0.23-0.78) | −0.04 s |
| Agent TTFT s | 1.73 (1.00-2.32) | 1.56 (1.01-2.47) | 2.11 (1.57-2.30) | −0.36 s |
| 32K TTFT s | 12.65 (12.51-13.99) | 14.83 (12.79-14.98) | 12.77 (12.44-13.72) | +2.12 s |
| Draft acceptance | 37.0 % (110/297) | 58.3 % (1,196/2,051) | 33.5 % (75/224) | — |
| Expert cache slots | 8,846 of 12,288 | 8,280 of 12,288 | 8,847 of 12,288 | −566 |

`MTP vs mean` is the MTP median compared with the arithmetic mean of the two no-MTP medians. Worked example,
chat decode: (61.5 + 63.1) / 2 = 62.3 tok/s, and 91.0 / 62.3 − 1 = +46.1 %. Every row uses that formula. The two
no-MTP runs differ by +2.6 % (chat decode), −9.4 % (4K prompt), +5.9 % (16K prompt), −0.9 % (32K prompt) and
−1.1 % (agent decode); that spread is this machine's run-to-run drift on that day.

### Uncensored IQ3_XXS

| Case | no MTP r1 | MTP | no MTP r2 | MTP vs mean |
| --- | ---: | ---: | ---: | ---: |
| Chat decode tok/s | 52.3 (50.8-55.0) | **73.9 (71.7-92.6)** | 51.9 (49.7-54.9) | **+41.8 %** |
| Agent decode tok/s | 61.7 (51.6-77.9) | **86.1 (32.5-108.3)** | 63.1 (17.0-75.0) | **+38.0 %** |
| 4K prompt tok/s | 1,605.9 (1,333.0-1,609.7) | 1,405.2 (1,077.1-1,563.7) | 1,511.8 (1,332.6-1,525.4) | −9.9 % |
| 16K prompt tok/s | 2,526.4 (2,510.1-2,530.8) | 2,145.7 (1,878.4-2,178.0) | 2,152.7 (1,810.0-2,438.1) | −8.3 % |
| 32K prompt tok/s | 2,549.0 (2,475.5-2,559.7) | 2,164.5 (1,825.6-2,482.0) | 2,582.7 (2,144.8-2,584.6) | **−15.6 %** |
| Chat TTFT s | 0.33 (0.30-0.37) | 0.86 (0.43-1.56) | 1.16 (0.59-1.73) | +0.12 s |
| Agent TTFT s | 2.31 (1.24-3.32) | 2.73 (1.43-4.96) | 2.53 (1.95-4.04) | +0.31 s |
| 32K TTFT s | 12.61 (12.55-12.98) | 14.84 (12.95-17.59) | 12.44 (12.43-14.98) | +2.32 s |
| Draft acceptance | 35.3 % (122/346) | 57.5 % (1,046/1,819) | 41.8 % (84/201) | — |
| Expert cache slots | 8,975 of 24,576 | 8,465 of 24,576 | 8,980 of 24,576 | −505 to −515 |

Worked example, chat decode: (52.3 + 51.9) / 2 = 52.1 tok/s, and 73.9 / 52.1 − 1 = +41.8 %. The two no-MTP
runs differ by −0.8 % (chat decode), −5.9 % (4K prompt), −14.8 % (16K prompt), +1.3 % (32K prompt) and +2.3 %
(agent decode). The 16K no-MTP r2 value (2,152.7) sits below both the 4K and the 32K result of the same arm and
pulls the no-MTP mean down; the −8.3 % at 16K is reported as measured, not corrected.

### Agent session

| Arm | Cache hit | Re-read tokens per session | Decode tok/s | Turn-0 TTFT s |
| --- | ---: | ---: | ---: | ---: |
| Coder no MTP r1 | 69.27 % | 5 | 64.1 (58.7-75.0) | 1.37 (1.24-2.23) |
| Coder MTP | 69.23 % | 5 | 97.7 (85.9-124.6) | 1.73 (0.68-4.42) |
| Coder no MTP r2 | 69.22 % | 5 | 63.4 (22.7-72.5) | 2.06 (1.22-2.14) |
| Uncensored no MTP r1 | 69.22 % | 5 | 61.7 (51.6-77.9) | 0.99 (0.95-1.80) |
| Uncensored MTP | 69.21 % | 5 | 86.1 (32.5-108.3) | 5.33 (3.27-5.86) |
| Uncensored no MTP r2 | 69.19 % | 5 | 63.1 (17.0-75.0) | 3.57 (1.06-6.64) |

The corpus is the tool's `repo_docs` (`README.md`, `docs/HOW_IT_WORKS.md`, `docs/DETAILS.md`,
`docs/INSTALL.md`, `docs/MODELS.md`, SHA-256 prefix `53e7037ff848`). The Uncensored MTP arm's first agent turn
needed 5.33 s to its first token (3.27-5.86), against 0.99 s in its no-MTP r1 arm and 3.57 s in r2; the engine
log gives no reason, and the follow-up turns of the same arm decode at 86.1 tok/s.

### Memory

| Arm | Expert cache slots | Cache in VRAM | VRAM free after load | Highest 2-s VRAM sample |
| --- | ---: | ---: | ---: | ---: |
| Coder no MTP r1 | 8,846 of 12,288 | 16.84 GiB | 1,159 MiB | 22.89 GiB |
| Coder MTP | 8,280 of 12,288 | 15.76 GiB | 986 MiB | 23.06 GiB |
| Coder no MTP r2 | 8,847 of 12,288 | 16.85 GiB | 1,159 MiB | 22.89 GiB |
| Uncensored no MTP r1 | 8,975 of 24,576 | 18.19 GiB | 1,163 MiB | 22.88 GiB |
| Uncensored MTP | 8,465 of 24,576 | 17.15 GiB | 1,205 MiB | 22.84 GiB |
| Uncensored no MTP r2 | 8,980 of 24,576 | 18.20 GiB | 1,164 MiB | 22.88 GiB |

`VRAM free after load` is the engine's `N MiB of VRAM free with everything loaded` line. The last column is the
maximum of a 2-s `mem_info_vram_used` sample over each arm, so it is a lower bound on the true peak, not a
measurement of it. The startup lines are in each arm's `engine-log-excerpt.txt`.

## Correctness and limitations

- This suite is a speed check, not an accuracy test. It includes no task with a pass/fail answer.
- Both models are larger than the 24 GiB card: 58.4 GB (Coder, two shards) and 85.2 GB (Uncensored, two shards).
  The engine keeps the expert arena in RAM and streams experts into the card; the cache held 8,280-8,980 slots of
  12,288 (Coder) and 24,576 (Uncensored). The Uncensored cache therefore covers 34-37 % of its experts, and its
  decode and prompt numbers depend on the RAM and the PCIe link, not only on the GPU.
- With MTP the Coder cache loses 566 slots (8,846/8,847 → 8,280) and the Uncensored cache 505-515 slots
  (8,975/8,980 → 8,465), because the draft layer and its packed head need about 1 GiB of VRAM. The 32K prompt
  drop in both models and the 4K/16K prompt drop in the Uncensored model are reported as measured; this run
  cannot separate the smaller cache from the order (each MTP arm ran second) or from clock/thermal drift, which
  was not logged.
- The two no-MTP runs of a model differ by up to 9.4 % (Coder, 4K prompt) and 14.8 % (Uncensored, 16K prompt).
  That drift is the noise floor of this machine that day; differences below it are not effects.
- This set ran on **v0.2.20-poly.7** (`0d73bb2946`), while the other sets in this PR ran on **v0.2.20-poly.6**
  (`ce7010d6`). Both report engine 0.1.66, but absolute numbers are not comparable across the sets.
- The MTP head comes from the BF16 base checkpoint, not from either quantization uploader. The Uncensored model
  is a fine-tune; its own draft head was not tested, so the 57.5 % acceptance there is the base checkpoint's
  head on this fine-tune, not a head prepared from the fine-tune.
- One card, one day, one quantization per model; the order was `no MTP → MTP → no MTP` per model, not
  randomized. No `--clients` concurrency run. No vision, recall, coding or long-context needle test.
- `gpu_driver` and `cuda` are `null` in `results.json`: the tool does not read an AMD driver version and this
  machine has no CUDA. The ROCm line above was read from the installed packages.
- This is the community guide's quick suite, not the draft standard protocol; the report makes no
  standard-benchmark claim.
