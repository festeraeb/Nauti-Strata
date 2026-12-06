# Community benchmark on AMD Radeon RX 6700 XT

Measured on 2026-12-04/05 (UTC) by @firetussin. Ten models on PolyStrata **v0.2.20-poly.10** (`df2c3ff3`) with the
ready-made rdna2 HIP engine `strata-poly` 0.1.66, downloaded by `setup.py` itself. **Every config was written by
poly.10's own `setup.py` with its defaults for this PC, and nothing was edited by hand.** There is no locally built
engine, no hand-written config and no wrapper. `setup.py` says of this package that it was "built, not tested on a
real RX 6000 card". This report is that test. As far as we know, the Qwen4-35B-A3B numbers are the first on RX 6000
hardware; `docs/models/qwen4.md` notes that AMD HIP "has not yet been measured on physical AMD GPU hardware". Main
limitation: one card, one attempt per config, and speed only.

## Hardware and software

- GPU: AMD Radeon RX 6700 XT 12 GB (gfx1031), PCIe 4.0 x16, stock power cap 211 W.
- CPU: Ryzen 5 3600 (6 cores, 10 threads visible to the container). RAM: 56 GiB visible to the container. Storage:
  NVMe SSD.
- OS: Debian 13 in an LXC container on Proxmox VE 9, Python 3.13.5. Driver: the in-tree amdgpu of kernel
  7.0.14-29-pve. ROCm 10.2.0a20260930, bundled with the engine. Firmware versions are in `ENV.txt`.
- PolyStrata v0.2.20-poly.10, tag commit `df2c3ff3002cd8af4c914c7fe4ee21379a5210d3`: a fresh checkout, with the server
  venv from its `requirements.txt`.
- Engine: release binary. `setup.py` downloaded `strata-poly-linux-x64-hip-rdna2-da0e075dee237a14.tar.gz` (179,709,258
  bytes, SHA-256 `36fc737d…3e74`) and checked it against the GitHub asset digest. `BUILD.json`: engine 0.1.66, source
  `da0e075dee237a14`, archs gfx1030/1031/1032, bundled ROCm 10.2.0a20260930, vision none.
- Background workloads: this PC's own PolyStrata server was stopped for the whole run (23:37:33Z to 01:08:00Z), and
  nothing else used the GPU.

## Model and configuration

Ten configs, in run order:

- Qwen3.6-35B-A3B UD-Q4_K_M and UD-Q3_K_M
- Gemma 4 26B-A4B UD-Q4_K_M, UD-Q3_K_M and QAT-UD-Q4_K_XL
- Groot 19B-A3B Q4_K_M
- Ornith 1.5 35B-A3B APEX-I-Compact
- Tiel Coder 35B-A3B UD-Q3_K_XL
- **Qwen4-35B-A3B** UD-Q4_K_XL
- Inkling 2 Mini UD-Q4_K_XL

Settings and files:

- Model files: every file was checked against `setup.py`'s byte and SHA-256 pins before the runs, and all match
  (`run/pincheck.json`). Inkling 2 Mini UD-Q4_K_XL was downloaded by `setup.py` for this run: 17,629,760,736 bytes,
  `e6427665…3cd3`, equal to the pin. The other files were reused from earlier downloads. MiniCPM-V and LFM2.5 were
  removed from this PC beforehand and are not measured.
- **Images are off for every config.** `setup.py` turns images off on AMD ("the image encoder is a CUDA program"), so
  the Gemma 4 and Groot results here are text only. The earlier vision-on runs are summarised
  [below](#earlier-poly9-runs-on-this-card).
- Defaults `setup.py` chose for this card: `--max-context 32768`, `--conversation-cache-mib auto` and `--kv-whole`,
  bound to 127.0.0.1 with no key. No thread or VRAM-reserve flag; the engine chose 7 CPU threads.
- Family extras: Qwen3.6 `--tail-skip 6`. Inkling `--attn-requant q5_k --loop-bf16 --tail-skip 4`, setup's small-card
  mode. Gemma 4 gets its MTP draft file (`--draft-model mtp-gemma-4-26B-A4B-it-Q8_0.gguf`).
- `--conversation-cache-mib auto` resolved to 8,192 MiB with 4 parked conversations, at all 70 loads.
- Expert profiles start empty, because setup ships none for these families. The engine writes its counts into the pack
  on stop, so loads 2–7 of each config used the counts left by the earlier loads.
- **Inkling 2 Mini:** drafting is off by design. poly.10's `setup.py` skips Inkling's DFlash2 drafter on AMD HIP (and
  when only part of the experts fit, as here), as `docs/models/inkling.md` says. It does not download the drafter, which
  is a separate repo, not part of the GGUF. The engine reported `drafting: off` at every load and offered 0 drafts, as
  expected.
- No calibration or speed-projection flag is in any config.
- Each run of `setup.py` had its own HOME, so settings and caches stayed apart from this PC's everyday install. Its
  console and the files it wrote are in `<config>/setup/`: `setup-console.txt`, `strata-<config>.json` and
  `run-<config>.sh`. The server was started with that `run-<config>.sh`.

```text
# poly.10 setup.py, once per config (<f> <size>: qwen36 UD-Q4_K_M, qwen36 UD-Q3_K_M, gemma4 UD-Q4_K_M,
# gemma4 UD-Q3_K_M, gemma4 QAT-UD-Q4_K_XL, groot Q4_K_M, ornith APEX-I-COMPACT, tiel UD-Q3_K_XL, qwen4 UD-Q4_K_XL,
# inkling UD-Q4_K_XL)
python setup.py --family <f> --model <size> --yes --no-start --data-dir <data-dir> --host 127.0.0.1 --port 8099

# engine arguments setup wrote (<config>/setup/strata-<config>.json), for example
qwen4-ud-q4_k_xl: --model <data-dir>/models/qwen4-UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --max-context 32768 --expert-profile <data-dir>/packs/qwen4-ud-q4_k_xl/expert-profile.txt --conversation-cache-mib auto --kv-whole
qwen36-ud-q4_k_m: --model <data-dir>/models/qwen36-UD-Q4_K_M/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --max-context 32768 --expert-profile <data-dir>/packs/qwen36-ud-q4_k_m/expert-profile.txt --conversation-cache-mib auto --tail-skip 6 --kv-whole
gemma4-ud-q4_k_m: --model <data-dir>/models/gemma4-UD-Q4_K_M/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf --max-context 32768 --expert-profile <data-dir>/packs/gemma4-ud-q4_k_m/expert-profile.txt --draft-model <data-dir>/models/gemma4-UD-Q4_K_M/mtp-gemma-4-26B-A4B-it-Q8_0.gguf --conversation-cache-mib auto --kv-whole
inkling-ud-q4_k_xl: --model <data-dir>/models/inkling-UD-Q4_K_XL/Inkling-2-Mini-UD-Q4_K_XL.gguf --max-context 32768 --expert-profile <data-dir>/packs/inkling-ud-q4_k_xl/expert-profile.txt --conversation-cache-mib auto --attn-requant q5_k --loop-bf16 --tail-skip 4 --kv-whole
```

## Method

`strata bench run` (the draft protocol) was not used. The tools are the two that the model docs and the community
quick check use.

- **A: `polystrata.py benchmark --model <name> --port 8099`** (the poly.10 copy).
  - The tool's defaults: 256 output tokens, a short prompt plus about 3K and 10K tokens. The benchmark sends no
    thinking setting (`--think` applies only to `polystrata.py chat`), so each model ran at the server's default
    thinking.
  - Run 3 times, then 3 more times with `--prompt-tokens 24000` (about 31–32K tokens).
  - Each run had a fresh server start.
  - Every run also sends the short prompt, so the short-prompt figures are pooled over all 6 loads.
- **B: `tools/strata_bench.py --runs 3 --clients 2 --long`** (SHA-256 `ab049046…115f`, the same copy as earlier
  reports), on a fresh server start. The tool skips its 32K step because the context is 32K. It turns thinking off and
  uses temperature 0. Speeds are the engine's own timings; the first token is timed by the client over HTTP.
- Isolation:
  - Every server was bound to 127.0.0.1, and the clients ran on the same machine.
  - Every request the engine served is in `<config>/engine-requests.csv`: 58 per config, with the count per load in
    `loads.csv`.
  - `/metrics` was saved before and after every load, and health at every load (`metrics/`).
- One attempt per config. All medians in the tables were recomputed from the raw JSON and match `SUMMARY.csv`.

## Results

B (`strata_bench.py`), from each config's `B-strata_bench/results.json`:

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Qwen3.6-35B-A3B UD-Q4_K_M, short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 102.0 (87.1-123.2) | 0.95 (0.86-0.97) |
| Qwen3.6-35B-A3B UD-Q4_K_M, 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 (24-24) | 3 | 1200.1 (1045.2-1210.9) | not measured | 4.01 (3.92-4.02) |
| Qwen3.6-35B-A3B UD-Q4_K_M, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 1153.9 (1148.0-1155.7) | not measured | 14.84 (14.59-14.88) |
| Qwen3.6-35B-A3B UD-Q4_K_M, agent session, follow-up turns | 14972 (14972-14981) at the last turn | 11971 (11965-11981) at the last turn | up to 64 | 3 | 785.9 (685.3-882.4) | 92.6 (70.3-101.4) | 4.28 (2.83-5.11) |
| Qwen3.6-35B-A3B UD-Q3_K_M, short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 108.4 (98.5-143.8) | 0.89 (0.85-0.93) |
| Qwen3.6-35B-A3B UD-Q3_K_M, 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 (24-24) | 3 | 1482.9 (1186.5-1497.8) | not measured | 3.46 (3.43-3.52) |
| Qwen3.6-35B-A3B UD-Q3_K_M, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 1176.0 (1168.7-1233.8) | not measured | 14.44 (13.97-14.46) |
| Qwen3.6-35B-A3B UD-Q3_K_M, agent session, follow-up turns | 14952 (14938-14957) at the last turn | 11950 (11941-11957) at the last turn | up to 64 | 3 | 950.7 (759.1-988.0) | 100.3 (80.0-114.1) | 4.06 (2.44-4.71) |
| Gemma 4 26B-A4B UD-Q4_K_M, short chat | 48 (45-53) | 0 | 100 (100-100) | 9 | not measured | 75.9 (63.0-96.3) | 0.87 (0.78-0.89) |
| Gemma 4 26B-A4B UD-Q4_K_M, 4K prompt, fresh | 4101 (4101-4101) | 0 (0-0) | 24 (24-24) | 3 | 1008.2 (744.9-1153.6) | not measured | 4.33 (4.14-6.07) |
| Gemma 4 26B-A4B UD-Q4_K_M, 16K prompt, fresh | 16390 (16390-16390) | 0 (0-0) | 24 (24-24) | 3 | 1008.4 (940.3-1038.6) | not measured | 16.96 (16.63-17.96) |
| Gemma 4 26B-A4B UD-Q4_K_M, agent session, follow-up turns | 15318 (15313-15325) at the last turn | 12206 (12203-12213) at the last turn | up to 64 | 3 | 813.6 (470.9-948.8) | 71.0 (20.8-80.7) | 4.08 (2.44-7.87) |
| Gemma 4 26B-A4B UD-Q3_K_M, short chat | 48 (45-53) | 0 | 100 (100-100) | 9 | not measured | 76.8 (69.9-106.4) | 0.85 (0.81-0.86) |
| Gemma 4 26B-A4B UD-Q3_K_M, 4K prompt, fresh | 4101 (4101-4101) | 0 (0-0) | 24 (24-24) | 3 | 1153.3 (1032.0-1301.7) | not measured | 3.96 (3.64-4.66) |
| Gemma 4 26B-A4B UD-Q3_K_M, 16K prompt, fresh | 16390 (16390-16390) | 0 (0-0) | 24 (24-24) | 3 | 1017.1 (998.8-1084.5) | not measured | 16.78 (15.73-17.42) |
| Gemma 4 26B-A4B UD-Q3_K_M, agent session, follow-up turns | 15308 (15302-15317) at the last turn | 12194 (12188-12201) at the last turn | up to 64 | 3 | 907.6 (765.9-1030.8) | 74.1 (62.7-91.3) | 4.02 (2.42-4.94) |
| Gemma 4 26B-A4B QAT UD-Q4_K_XL, short chat | 48 (45-53) | 0 | 100 (100-100) | 9 | not measured | 85.5 (74.2-101.2) | 0.93 (0.85-0.97) |
| Gemma 4 26B-A4B QAT UD-Q4_K_XL, 4K prompt, fresh | 4101 (4101-4101) | 0 (0-0) | 24 (24-24) | 3 | 1058.9 (902.3-1327.7) | not measured | 3.93 (3.93-5.11) |
| Gemma 4 26B-A4B QAT UD-Q4_K_XL, 16K prompt, fresh | 16390 (16390-16390) | 0 (0-0) | 24 (24-24) | 3 | 1048.5 (1012.1-1124.0) | not measured | 16.35 (15.67-16.84) |
| Gemma 4 26B-A4B QAT UD-Q4_K_XL, agent session, follow-up turns | 15320 (15316-15328) at the last turn | 12207 (12207-12208) at the last turn | up to 64 | 3 | 895.5 (741.3-990.3) | 77.7 (67.7-91.3) | 4.14 (2.47-4.98) |
| Groot 19B-A3B Q4_K_M, short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 88.5 (79.3-124.1) | 0.81 (0.78-0.84) |
| Groot 19B-A3B Q4_K_M, 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 (24-24) | 3 | 1699.1 (1367.8-1713.7) | not measured | 3.04 (3.02-3.05) |
| Groot 19B-A3B Q4_K_M, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 1234.7 (1183.5-1244.5) | not measured | 13.87 (13.57-14.36) |
| Groot 19B-A3B Q4_K_M, agent session, follow-up turns | 15003 (14986-15007) at the last turn | 12004 (11989-12005) at the last turn | up to 64 | 3 | 1153.0 (897.3-1224.6) | 89.5 (85.3-98.0) | 3.62 (2.07-4.11) |
| Ornith 1.5 35B-A3B APEX-I-Compact, short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 90.0 (78.2-100.0) | 0.97 (0.91-1.02) |
| Ornith 1.5 35B-A3B APEX-I-Compact, 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 (24-24) | 3 | 1282.8 (1080.6-1365.3) | not measured | 3.87 (3.80-3.98) |
| Ornith 1.5 35B-A3B APEX-I-Compact, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 1117.2 (1087.3-1127.9) | not measured | 15.49 (15.15-15.61) |
| Ornith 1.5 35B-A3B APEX-I-Compact, agent session, follow-up turns | 14979 (14968-15006) at the last turn | 11971 (11966-11990) at the last turn | up to 64 | 3 | 891.2 (731.4-934.6) | 84.1 (61.7-92.7) | 4.25 (2.57-4.98) |
| Tiel Coder 35B-A3B UD-Q3_K_XL, short chat | 224 (221-229) | 0 | 100 (100-100) | 9 | not measured | 93.9 (78.4-108.3) | 1.09 (1.00-1.17) |
| Tiel Coder 35B-A3B UD-Q3_K_XL, 4K prompt, fresh | 4025 (4025-4025) | 0 (0-0) | 24 (24-24) | 3 | 1187.1 (1122.8-1454.2) | not measured | 3.49 (3.48-4.28) |
| Tiel Coder 35B-A3B UD-Q3_K_XL, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 1194.5 (1151.8-1213.7) | not measured | 14.39 (13.95-14.67) |
| Tiel Coder 35B-A3B UD-Q3_K_XL, agent session, follow-up turns | 15211 (15192-15211) at the last turn | 12261 (12242-12261) at the last turn | up to 64 | 3 | 893.0 (730.8-994.0) | 83.8 (66.3-100.6) | 3.91 (2.35-4.87) |
| Qwen4-35B-A3B UD-Q4_K_XL, short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 67.2 (61.5-74.5) | 0.96 (0.88-1.01) |
| Qwen4-35B-A3B UD-Q4_K_XL, 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 (24-24) | 3 | 938.4 (851.7-939.8) | not measured | 4.86 (4.79-4.89) |
| Qwen4-35B-A3B UD-Q4_K_XL, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 1036.4 (1030.2-1060.7) | not measured | 16.21 (16.05-16.23) |
| Qwen4-35B-A3B UD-Q4_K_XL, agent session, follow-up turns | 14919 (14918-14938) at the last turn | 11971 (11970-11990) at the last turn | up to 64 | 3 | 708.4 (615.8-748.7) | 72.3 (54.6-79.2) | 4.83 (3.08-5.40) |
| Inkling 2 Mini UD-Q4_K_XL, short chat | 44 (43-50) | 0 | 100 (100-100) | 9 | not measured | 45.2 (43.2-45.7) | 1.03 (0.99-1.13) |
| Inkling 2 Mini UD-Q4_K_XL, 4K prompt, fresh | 4075 (4075-4075) | 0 (0-0) | 24 (24-24) | 3 | 579.1 (519.1-593.5) | not measured | 7.08 (6.92-7.89) |
| Inkling 2 Mini UD-Q4_K_XL, 16K prompt, fresh | 16128 (16128-16128) | 0 (0-0) | 24 (24-24) | 3 | 558.7 (539.3-565.5) | not measured | 28.91 (28.58-29.97) |
| Inkling 2 Mini UD-Q4_K_XL, agent session, follow-up turns | 15763 (15726-15794) at the last turn | 12618 (12581-12647) at the last turn | up to 64 | 3 | 415.4 (382.4-479.7) | 43.3 (40.8-45.2) | 7.73 (4.16-9.61) |

Medians and ranges over the requests that returned a token. The 32K row is not measured: the tool skips it at a 32K
context. The agent row covers turns 1 to 5 of 3 sessions; its prompt speed counts only the tokens read fresh.
[`tables.py`](tables.py) writes this table from the per-request data and checks it against the table
`strata_bench.py` wrote into each `B-strata_bench/README.md`.

### Headline

Medians, in tokens per second. "Short-prompt decode" is A's short prompt over 6 loads. "~31K" is A with
`--prompt-tokens 24000` over 3 loads. The B columns are as `strata_bench` printed them. "MTP kept" is pooled over every
A request.

| Model | Experts in VRAM (load 1) | Short-prompt decode | ~31K prefill | ~31K decode | B chat decode | B 4K prefill | B 16K prefill | B 2-client total | MTP kept (A) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.6-35B-A3B UD-Q4_K_M | 4,257 of 10,496 | 98.6 | 852 | 74.9 | 102.0 | 1,200 | 1,154 | 55.4 | 83% |
| Qwen3.6-35B-A3B UD-Q3_K_M | 5,828 of 10,496 | 114.0 | 899 | 81.4 | 108.4 | 1,483 | 1,176 | 58.2 | 81% |
| Gemma 4 26B-A4B UD-Q4_K_M | 1,858 of 3,840 | 86.2 | 830 | 58.9 | 75.9 | 1,008 | 1,008 | 44.1 | 72% |
| Gemma 4 26B-A4B UD-Q3_K_M | 2,659 of 3,840 | 87.5 | 884 | 70.3 | 76.8 | 1,153 | 1,017 | 45.2 | 70% |
| Gemma 4 26B-A4B QAT-UD-Q4_K_XL | 2,472 of 3,840 | 88.8 | 864 | 67.2 | 85.5 | 1,059 | 1,048 | 44.2 | 70% |
| Groot 19B-A3B Q4_K_M | 4,356 of 5,248 | 98.5 | 930 | 79.6 | 88.5 | 1,699 | 1,235 | 51.6 | 76% |
| Ornith 1.5 35B-A3B APEX-I-Compact | 5,906 of 10,496 | 92.4 | 845 | 65.2 | 90.0 | 1,283 | 1,117 | 49.1 | 78% |
| Tiel Coder 35B-A3B UD-Q3_K_XL | 5,852 of 10,496 | 91.2 | 882 | 71.3 | 93.9 | 1,187 | 1,194 | 47.5 | 72% |
| **Qwen4-35B-A3B UD-Q4_K_XL** | 3,525 of 10,496 | 68.3 | 1,013 | 65.6 | 67.2 | 938 | 1,036 | 44.4 | 75% |
| Inkling 2 Mini UD-Q4_K_XL | 1,707 of 3,072 | 45.3 | 480 | 38.1 | 45.2 | 579 | 559 | 33.6 | drafting off |

- **Qwen4** decodes slower than the other 35B-A3B models on this card (about 67–68 against 90–114), but it has the
  fastest prefill at 31K (1,013 tok/s, 31.8 s to the first token).
- **Inkling 2 Mini:** drafting is off by design (see [Model and configuration](#model-and-configuration)).
- **VRAM:** "VRAM" in `polystrata.py benchmark` is the whole card's peak use, 11.57–11.66 GiB in every run.

Per-prompt detail for A, as median (min–max) over the loads, and the loads are in [`tables.md`](tables.md).

### Against earlier reports from this card

The settings differ from the poly.9 runs in #424 and #449 (hand-written configs, vision on/off), so this is not a
controlled engine test. Still, the Gemma 4 figures line up (Q4_K_M / Q3_K_M / QAT):

- `strata_bench` chat decode, the same tool copy: 75.9 / 76.8 / 85.5 here, against 73 / 74 / 85 on poly.9.
- `polystrata.py benchmark` prefill at 31K: 830 / 884 / 864 here, against 821 / 855 / 842.

`polystrata.py benchmark`'s short-prompt decode is higher here (86–89 against 57–72). Part of that is the pooling over
6 loads described above, so we do not read it as an engine gain.

### Earlier poly.9 runs on this card

Two earlier PRs measured this card on v0.2.20-poly.9 (engine 0.1.66, `b9eced7b`) with hand-written configs. We closed
them in favour of this all-official baseline. The parts this baseline cannot repeat with setup defaults are summarised
here; their raw files stay in those PRs.

- **Gemma 4 26B-A4B, three sizes, vision on and off** ([#449](https://github.com/simplexai-labs/PolyStrata/pull/449)).
  - Vision used a CPU `strata-vision` compiled from the poly.9 checkout, because the AMD package has no picture reader.
    Vision on and off measured the same within noise, and a one-image smoke test passed for each size.
  - Extended context, UD-Q4_K_M only: a 249,017-token prompt, at the full 262,144 context, read at 221 tok/s (18.8 min
    of prefill) in both vision modes. It is not a standard suite, and the prompts were about 9% under target.
- **Groot 19B-A3B Q4_K_M** ([#424](https://github.com/simplexai-labs/PolyStrata/pull/424)).
  - Extended context: a 261,487-token prompt at the full 262,144 context read at 191 tok/s, 22.8 min to the first
    token, in both vision modes.
  - 64K tuning, labelled nonstandard: `--kv q8_0` with `STRATA_HIP_SPLIT_ATTEND=2` raised decode after a 62,573-token
    prompt from about 56 to about 78 tok/s, with prefill unchanged.
    - These appear to be the first RDNA2 numbers for that setting (AMD_HIP.md measured RDNA1).
    - A planted-fact recall check at 60K passed 3/3 with and without it.
    - `--kv q8_0` alone, a 512 MiB reserve and 6 threads gave no gain. Each config ran twice.

### Per-run data and logs

- `<config>/`, one folder for each of the 10 configs, holds:
  - `setup/`: `setup.py`'s console, and the config and start script it wrote (paths replaced).
  - `A-polystrata-benchmark/`: JSON and console for each run.
  - `B-strata_bench/`: `results.json`, the tool's `README.md` and its console.
  - `metrics/`: health and `/metrics` before and after each of the 7 loads.
  - `journal/`: the server console per load, scrubbed of paths and addresses.
  - `engine-requests.csv` (load 1–6 = A default runs 1–3 then 24000 runs 1–3, load 7 = B), `loads.csv`,
    `experts-at-load.txt` and `server-starts.txt`.
- `SUMMARY.csv`: medians per config.
- `FAILURES.txt` and `ENV.txt`: full setup, hashes, hardware and times.
- `run/`: the scripts and logs that drove setup and the runs, and the pin checks.
- `SHA256SUMS`: covers every file above. `tables.md`, `tables.py` and this README are added beside it.

## Correctness and limitations

There were **0 failures and 0 refusals**:

- Every `setup.py` exited 0.
- Every load of the 70 reached `health: loaded`.
- Every tool exited 0.
- Every `strata_bench` run had 0 failed requests.
- Nothing was rerun or repaired.

Limits:

- This is speed only: no quality or vision data. All results come from one card, one attempt per config.
- **Short prompt:** with 256 output tokens and the server's default thinking, it often ends while the model is still
  thinking. That is the tool's default and is reported as it is.
- The comparison with poly.9 is not a controlled engine test (see above).
