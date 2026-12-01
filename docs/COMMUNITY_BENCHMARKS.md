# Community benchmark results

Share measurements from your own hardware so other users can judge how Strata
might run on a similar machine. This guide suggests a report format and a pull
request workflow; a single model, GPU, or context length is enough to contribute.
There are two ways to measure. For results other people can compare with, run the **standard benchmark**: `strata bench run`
follows the draft protocol in [BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md) (fixed prompts, thinking on, the model card's
sampling, twelve sanity checks, about 2 to 4 minutes after the model has loaded on a fast card, more on a slow one) and writes `results.json` with
the hardware, versions and every request. For a quick look at your own machine, [`tools/BENCH.bat` / `tools/bench.sh`](#run-the-benchmark)
takes 3 to 10 minutes and writes a report in the format below.

The protocol is still a draft until a pilot has run on two kinds of hardware. The reports listed below were made before
it existed and are not standard results; they stay valid under this guide.

Existing [benchmark reports](bench-results/) provide examples. The
[engine 0.1.26 speed report](bench-results/2026-09-29-speed-0126/README.md)
includes hardware, settings, and per-run JSON. The
[technical details](DETAILS.md#speed-measured) explain the published measurements
and their limits. Report what you actually measured and label estimates separately.

## The models PolyStrata adds

Qwen3.6-35B-A3B, Ornith 1.5, Gemma 4 26B-A4B and GLM 5.3 Flash run on PolyStrata's own engine, `strata-poly`, so
their reports are listed here, apart from Strata's. The three below were posted on Reddit by people who ran the
engine of v0.1.41-poly.1 or an earlier one. The numbers are the posters' own, and "not stated" marks what a post
leaves out.

| Reported by | GPU | CPU, RAM, system | Model and file | Context | MTP | Writes, tokens/s | Reads, tokens/s | Before, or compared with |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [u/Present_Resource4022](https://www.reddit.com/r/LocalLLM/s/skrEbN9f48) | RTX 4070 SUPER 12 GB | CPU not stated; 32 GB DDR5-6000; Windows 11 | Qwen3.6-35B-A3B, HauhauCS uncensored Aggressive TTQ Q4_K_M | about 8K / about 32K | on | 140 / 100 | 2,800 to 3,300 | llama.cpp at 8K: about 77 writing and 2,600 reading, settings not stated |
| [u/hope_it_helps](https://www.reddit.com/r/LocalLLM/comments/1x22inc/comment/pf1lr00/) | RTX 4070 Ti 12 GB | not stated | Ornith 1.5 APEX-I-Compact | not stated | not stated | about 90, 60 at the slowest | not stated | usually 40 before, engine not stated |
| [u/Sensitive_Song4219](https://www.reddit.com/r/LocalLLM/comments/1x22inc/comment/pf3r111/) | RTX 5060 Laptop 8 GB | Core Ultra 9 275HX; 32 GB DDR5; system not stated | Tiel Coder 35B-A3B, file not stated | not stated | not stated | maybe 20% faster than before, no figure | 1,000 to 1,500; 1,016 at the slowest on a large read, over 1,400 in an auto-compact | 200 to 350 reading before, engine not stated |
| [iMilnb](https://github.com/simplexai-labs/PolyStrata/issues/13) | RX 7600 8 GB (gfx1102), the AMD beta | Ryzen 5 5600X; 30 GB; Linux, ROCm from AMD's wheels | Qwen3.6-35B-A3B UD-Q2_K_XL, and Ornith 1.5 APEX-I-Mini | 32K; the 24,000-token prompt is 31,834 tokens; `--kv-whole` | on | Qwen3.6: 74 in a short chat, 53 after the long prompt; Ornith: 40 and 43 | Qwen3.6 481, Ornith 444 | the first run of this engine on an AMD card, through the author's own port (#11) |
| [biurquezjoselina-design](https://github.com/simplexai-labs/PolyStrata/issues/10) | RTX 5090 D v2 24 GB | Core i7-14700KF, 13 threads; 128 GB DDR5; Windows 10 | GLM 5.3 Flash 3.0BIT (neuralll), 113.6 GB, with the draft block; 1,483 experts in VRAM | 32K, and 256K to 1M set in the run config | on | 26 to 30 after a short prompt, 23 to 30 after 2.5K to 10K | 213 to 395 at 2.5K to 10K; 488 at 112K down to 286 at 557K in one request each, every planted fact found; with 0.1.44.1-poly.5, 1,002,452 tokens in one request in 45.7 min (366 tok/s; 66.3 min with poly.2), the three facts found, and 17.7 tok/s writing after it | the first run of GLM on Windows; this project's 32 GB Linux pod reads 29K at 740 to 820 |
| [biurquezjoselina-design](https://github.com/simplexai-labs/PolyStrata/issues/21) | RTX 5090 D v2 24 GB | Core i7-14700KF, 13 threads; 128 GB DDR5; Windows 10 | DeepSeek V4 Flash UD-IQ2_XXS (Unsloth), 90.9 GB, on the release's ready-made engine | 32K, and 256K to 1M set in the run config | no MTP; guesses from repeated text | 35 to 36 after a short prompt, 29 to 34 after 2.5K to 10K | 303 to 469 at 2.5K, 688 to 805 at 10K; 393 at 252K, 247 at 504K and 138 at 1,008K in one request each, every planted fact found | the first run of DeepSeek V4 Flash on Windows; this project's 32 GB Linux pod read 487,529 tokens in 1,923 s |
| [biurquezjoselina-design](https://github.com/simplexai-labs/PolyStrata/issues/21) | RTX 5090 D v2 24 GB | Core i7-14700KF, 13 threads; 128 GB DDR5; Windows 10 | DeepSeek V4 Flash UD-IQ3_XXS (Unsloth), 104.2 GB, with 0.1.44.1-poly.5; 1,367 experts in VRAM | 32K, and 512K set in the run config | no MTP; guesses from repeated text | 27 to 31 after up to 10K tokens | 502 at 100K; 519,757 tokens in one request at 231 (705 at the start, 95 to 157 at the end), every planted fact found; RAM at most 119.8 of 127.8 GB | UD-IQ2_XXS on the same PC: 31 to 33 writing, 600 at 100K and 243 at 512K |
| [biurquezjoselina-design](https://github.com/simplexai-labs/PolyStrata/issues/21) | RTX 5090 D v2 24 GB | Core i7-14700KF, 13 threads; 128 GB DDR5; Windows 10 | DeepSeek V4 Flash UD-IQ4_XS (Unsloth), 136.7 GB, more than the RAM; 992 experts in VRAM | 32K, 256K set in the run config | no MTP; guesses from repeated text | with 0.1.44.1-poly.6: 3.4 after a short prompt, 2.2 to 2.8 after 2.5K to 10K; with poly.5: 1.0 to 2.1 | poly.6: 50 at 2.5K, 100 at 10K; poly.5: 23 and 53 | RAM at its 127.6 GiB ceiling and the rest paged from the disk; poly.6 loads in 28 s where poly.5 took 110 s and kept 58 GiB of converted MXFP4 experts in RAM; llama.cpp b11706, experts on the CPU, the same file and prompt: 8.6; with UD-Q4_K_XL (155 GB), llama.cpp 9.5 to 10.6 and poly.6 1.4 to 2.2 |
| [Haroldyolo](https://github.com/simplexai-labs/PolyStrata/discussions/47) | RTX 4070 Ti SUPER 16 GB | Ryzen 7 7800X3D; 30.9 GiB; Windows 11 | Qwen3.6-35B-A3B UD-Q3_K_M, 0.1.45-poly.1, `BENCH.bat` | 64K | on | 165 in a short chat (121 to 196), 143 in an agent session | 3,287 at 4K, 3,615 at 16K | the same PC runs Qwen3.8-Flash-Next Coder IQ1_M on the Strata project's engine at 59 writing, 2,033 and 2,646 reading |
| [Haroldyolo](https://github.com/simplexai-labs/PolyStrata/discussions/47) | RTX 4070 Ti SUPER 16 GB | Ryzen 7 7800X3D; 30.9 GiB; Windows 11 | Qwen3.6-35B-A3B UD-Q4_K_M, 0.1.45-poly.1, `BENCH.bat` | 128K | on | 164 in a short chat (119 to 212), 157 in an agent session | 2,043 at 4K, 3,078 at 16K | |
| [Haroldyolo](https://github.com/simplexai-labs/PolyStrata/discussions/56) | RTX 4070 Ti SUPER 16 GB | Ryzen 7 7800X3D; 30.9 GiB; Windows 11 | Tiel Coder 35B-A3B UD-Q4_K_XL, main at a418c11a, `tools/strata_bench.py` | 64K | on | 141 in a short chat (113 to 166), 118 in an agent session | 1,959 at 4K, 2,989 at 16K | the Qwen3.6 UD-Q4_K_M rows above, on the same PC |
| [Haroldyolo](https://github.com/simplexai-labs/PolyStrata/discussions/67) | RTX 4070 Ti SUPER 16 GB | Ryzen 7 7800X3D; 30.9 GiB; Windows 11 | MiniCPM-V 4.7 35B-A3B Q4_K_M, main at a418c11a, `tools/strata_bench.py` | 64K | no | 134 in a short chat (95 to 142), 123 in an agent session | 1,998 at 4K, 3,180 at 16K | the Tiel Coder and Qwen3.6 rows above, on the same PC |
| [Danielkgr](https://github.com/simplexai-labs/PolyStrata/pull/64#issuecomment-6376226685) | RX 7900 XTX 24 GB (gfx1100) and Radeon AI PRO R9700 32 GB (gfx1201, on a chipset x4 link), the layers split over both | Core i5-14600KF, 9 threads; 96 GB DDR4-3200; Linux, ROCm 7.14.1 from AMD's wheels | Ornith 1.5 122B Q5_K_M (ornith-ai), 82.6 GiB, main at 90347087; 6,213 of 12,544 experts in VRAM | 128K, `--kv-whole` | on, 65% to 85% of the guesses kept on short replies | 20.7 to 22.0 at 98K to 100K tokens; 28 to 31 in a short reply | 536 for a 98K-token prompt with `--prompt-batch 2048`, 472 with 1,024; later turns of the session 1.8 to 2.0 s | llama.cpp Vulkan, the same cards, file and session: 527 s for the first prompt where PolyStrata took 184, 6.9 s for later turns, 13.5 writing at 100K; against llama.cpp on the CPU, the same most likely token at 93% of 281 steps |
| [Dampfinchen](https://github.com/simplexai-labs/PolyStrata/discussions/44) | RTX 2060 | Core i7-9750H; 32 GB; system not stated | Gemma 4 26B-A4B QAT, file not stated; 555 experts in VRAM, `--vram-reserve-mib 120` | 64K, measured at 18K | not stated | 30 at 18K; slower as the context grows, about llama.cpp's speed near 85K | 900 at 18K | llama.cpp at 18K: 16 writing and 470 reading, steady as the context grows |
| [HaldunEymen](https://github.com/simplexai-labs/PolyStrata/issues/92) | RTX 3060 12 GB, PCIe 3.0 | Ryzen 5 5600G; 63 GB DDR4; Linux Mint 22.3, the models on a SATA hard disk | Tiel Coder 35B-A3B UD-Q3_K_XL and Ornith 1.5 APEX-I-Compact, main at 5e16c627, `polystrata.py benchmark --prompt-tokens 24000` | 32K; the long prompt is 32,201 tokens for Tiel, 32,022 for Ornith | on; Tiel 71% to 81% of the guesses kept, Ornith 74% to 95% | Tiel: 73 to 85 in a short chat, 52 to 60 after the long prompt; Ornith: 80 to 82 and 58 to 59 | Tiel 1,078, Ornith 1,141 to 1,166 for the long prompt; its first token after 79 s and 28 s | Qwen3.8-Flash-Next IQ3_XXS on the Strata project's engine, the same PC: 41 to 44 writing |
| [DRojasLey](https://github.com/simplexai-labs/PolyStrata/issues/98) | RX 7800 XT 16 GB (gfx1101) | Ryzen 7 5700X; 31.3 GB; Ubuntu 24.04.5, ROCm from AMD's wheels | Tiel Coder 35B-A3B UD-Q3_K_XL, main at 7b700758, `tools/strata_bench.py` | 128K, `--kv-whole`, `--kv q8_0`, `--vram-reserve-mib 4096` | on, 67% to 79% of the guesses kept | 86 in a short chat (80 to 102), 67 after a 32K prompt | 885 at 4K, 873 at 16K, 661 at 32K | the first report of Tiel Coder on an RX 7800 XT |
| [Csavoldi](https://github.com/simplexai-labs/PolyStrata/issues/88) | 2x Tesla V100-PCIE-32GB (sm_70), the layers split over both | Xeon E5-2682 v4; 47 GB; Linux | Qwen3.6-35B-A3B UD-Q3_K_M, main at 7b700758 built with CUDA 12.9.1 and `-DSTRATA_EXPERIMENTAL_SM60=ON`, `tools/strata_bench.py` | 32K | not stated | 157.5 in a short chat (135 to 196), 134.2 in an agent session | 2,615 at 4K, 2,778 at 16K | the first report of strata-poly on a Volta card |
| [GodrezJr2](https://github.com/simplexai-labs/PolyStrata/issues/107) | RTX 4060 Laptop 8 GB | Core i9-14900HX, 8 threads for the experts; 31.7 GB; Windows 11 | Qwen3.6-35B-A3B UD-Q3_K_M, 0.1.45-poly.4's ready-made engine, a 117,977-token prompt and 64-token answers | 128K, `--kv q8_0`, `--tail-skip 6` | not stated | 32.1 after the long prompt; 51.0 with `STRATA_FDEC=1` | 814; 1,318 with `STRATA_FATTN=1` | the two switches at 118K, which DETAILS.md measured only on an RTX 3070: 1.62x reading, 1.60x writing; both together 1,308 / 51.4 |
| [brocasm](https://github.com/simplexai-labs/PolyStrata/issues/115) | RX 7900 XTX 24 GB (gfx1100) | Ryzen 7 5700X; 31.2 GiB; CachyOS Linux, the HIP backend | Clover-35B-A3B-Preview Q4_K_M, 0.1.45-poly.6 (20d839db), `tools/strata_bench.py` | 128K, `--kv-whole` | not stated | 123 in a short chat (116 to 126), 112 in an agent session | 3,990 at 4K, 3,021 at 16K | |
| [LionelColaso](https://github.com/simplexai-labs/PolyStrata/pull/111) | GTX 1650 4 GB | Core i5-9300H; 23.9 GiB; Windows 11 | Clover-35B-A3B-Preview APEX-I-NanoPlus, 0.1.45-poly.6 (20d839d), `tools/strata_bench.py` | 32K | 13 of 33 guesses kept | 11.6 in a short chat (10.6 to 13.7), 9.4 in an agent session | 136 at 4K, 110 at 16K | |
| [LionelColaso](https://github.com/simplexai-labs/PolyStrata/pull/111) | GTX 1650 4 GB | Core i5-9300H; 23.9 GiB; Windows 11 | MiniCPM-V 4.7 35B-A3B mix_q3gud_im, 0.1.45-poly.6 (20d839d), `tools/strata_bench.py` | 32K | 26 of 60 guesses kept | 17.8 in a short chat (15.6 to 20.6), 15.0 in an agent session | 147 at 4K, 116 at 16K | the Clover row above, on the same PC |
| [HexhamAllstar](https://github.com/simplexai-labs/PolyStrata/pull/113) | RTX 3080 10 GB | Ryzen 7 5700X3D; 63.9 GiB; Windows 11 | Tiel Coder 35B-A3B UD-Q4_K_XL, 0.1.45, `tools/strata_bench.py` | 64K | on, 73% of the guesses kept | 77 in a short chat (66 to 85), 80 in an agent session | 1,420 at 4K, 2,527 at 16K | |
| [benchman-ai](https://github.com/simplexai-labs/PolyStrata/pull/127) | RTX 5070 Ti 16 GB | Ryzen 7 5700X3D; 63.9 GiB; Windows 10 | Qwen3.6-35B-A3B UD-Q4_K_M, 0.1.45, `tools/strata_bench.py` | 32K | on, 78% of the guesses kept | 164 in a short chat (134 to 201), 153 in an agent session | 2,158 at 4K, 3,105 at 16K | |
| [benchman-ai](https://github.com/simplexai-labs/PolyStrata/pull/127) | RTX 5070 Ti 16 GB | Ryzen 7 5700X3D; 63.9 GiB; Windows 10 | DeepSeek V4 Flash UD-IQ2_XXS, 0.1.45, `tools/strata_bench.py` | 32K | 52 of 120 guesses kept | 3.4 in a short chat (2.4 to 3.9), 1.7 in an agent session | 104 at 4K, 129 at 16K | the 90.9 GB file does not fit in 64 GB of RAM: the disk was busy while it wrote |
| [Hazelhof](https://github.com/simplexai-labs/PolyStrata/pull/134) | 4x RTX 5080 16 GB on a PEX89048 PCIe 5.0 switch, Gen5 x8 each, the layers split over all four | Core Ultra 7 270K Plus; 125.2 GiB DDR5-6400; Linux, CUDA 13.3 | GLM 5.3 Flash GSQ-RCO 3.0bit, main at 2d6a8f9b built from source; 4,652 of 12,384 experts in VRAM | 32K | on, 75% of the guesses kept | 64 in a short chat (51 to 72), 62 in an agent session | 479 at 4K, 573 at 16K | a one-hour soak: 1,621 requests, no failures, decode 69.4 tok/s median in every quarter of the hour |
| [shindocha](https://github.com/simplexai-labs/PolyStrata/issues/153) | RTX 5060 Ti 16 GB | Xeon E5-2697 v4, 16 threads; 61.8 GiB; Linux 7.0, driver 610.43 | Qwen3.6-35B-A3B UD-Q4_K_XL, 0.1.45 (a82999fd), `tools/strata_bench.py` | 180K, the install's own configuration | not stated | 138 in a short chat (117 to 161), 131 in an agent session | 1,470 at 4K, 2,565 at 16K | |
| [dontaskmeformyname](https://github.com/simplexai-labs/PolyStrata/pull/156) | RX 7900 XTX 24 GB (gfx1100) | Ryzen 7 7800X3D; 30.6 GiB; CachyOS Linux, the HIP backend | Flint 40B-A2.5B UD-Q3_K_XL, 0.1.45-poly.7 (fabae0d6), `tools/strata_bench.py` | 64K, `--kv-whole` | not stated | 121 in a short chat (114 to 145), 111 in an agent session | 3,496 at 4K, 2,315 at 16K | the first report of Flint on an AMD card; an 8-task agent harness passed every task |
| [narical](https://github.com/simplexai-labs/PolyStrata/pull/165) | RTX 2080 8 GB | Core i3-10100, 4 cores; 31.2 GiB; Linux 7.3.4 | Gemma 4 26B-A4B UD-Q4_K_XL with the Q8_0 draft file, 0.1.45, `tools/strata_bench.py` | 17K | not stated | 46.6 in a short chat (43.7 to 63.2), 48.7 in an agent session | 1,245 at 4K, 1,878 at 16K | |
| [Keoian](https://github.com/simplexai-labs/PolyStrata/pull/177) | 2x RX 5700 XT 8 GB (gfx1010), the layers split over both | Core i7-3770 (AVX, no AVX2), 6 threads; 32 GB DDR3-1600; Ubuntu 26.04.1, ROCm from AMD's wheels | Cyber-Tiel Coder 35B-A3B UD-Q4_K_XL, main at 67dde645, `tools/strata_bench.py`; 4,053 of 10,496 experts in VRAM | 256K, `--kv-whole`, `--kv q8_0`, `--cache-bias 0.5`, `--vram-reserve-mib 512` | not stated | 77.2 in a short chat (60.5 to 95.2), 75.1 in an agent session | 430 at 4K, 454 at 16K, 419 at 32K | the first report of strata-poly on gfx1010 under Linux; without a named reserve the engine faulted there when the expert cache grew |
| [dontaskmeformyname](https://github.com/simplexai-labs/PolyStrata/pull/182) | RX 7900 XTX 24 GB (gfx1100) | Ryzen 7 7800X3D; 30.6 GiB; CachyOS Linux, the HIP backend | Ornith 1.5 APEX-I-Compact, main at 67dde645, `tools/strata_bench.py` | 64K, `--kv-whole` | on | 153.7 in a short chat (146.0 to 186.8), 138.3 in an agent session | 3,435 at 4K, 2,799 at 16K, 2,189 at 32K | llama.cpp 0a66ac7 on the same file at a 36,864 context: after a 4K prompt PolyStrata wrote at 136 and llama.cpp at 113 (117 with `draft-mtp`); after a 32K prompt 105 against 90 (104), and llama.cpp read that prompt at 2,664 where PolyStrata read it at 2,105 |
| [dontaskmeformyname](https://github.com/simplexai-labs/PolyStrata/pull/182) | RX 7900 XTX 24 GB (gfx1100) | Ryzen 7 7800X3D; 30.6 GiB; CachyOS Linux, the HIP backend | Nex-N2.5-mini IQ4_XS (bartowski), installed with `--custom-gguf`, main at 67dde645, `tools/strata_bench.py` | 64K, `--kv-whole` | none: the file has no MTP block | 113.2 in a short chat (93.0 to 114.1), 105.8 in an agent session | 4,107 at 4K, 3,065 at 16K, 2,261 at 32K | the Ornith row above, on the same PC |
| [vsech](https://github.com/simplexai-labs/PolyStrata/pull/190) | RX 7600 XT 16 GB | Ryzen 7 5700X; 63.9 GiB; Windows 10, the HIP backend | Gemma 4 26B-A4B UD-Q4_K_M with the Q8_0 draft file, main at acd46131, `tools/strata_bench.py` | 32K, `--kv-whole` | not stated | 66.7 in a short chat (55.2 to 81.0), 58.3 in an agent session | 1,026 at 4K, 939 at 16K | |
| [vsech](https://github.com/simplexai-labs/PolyStrata/pull/190) | RX 7600 XT 16 GB | Ryzen 7 5700X; 63.9 GiB; Windows 10, the HIP backend | Qwen3.6-35B-A3B UD-Q4_K_M, main at acd46131, `tools/strata_bench.py` | 131K, `--kv-whole` | not stated | 74.2 in a short chat (55.6 to 82.7), 67.2 in an agent session | 702 at 4K, 777 at 16K | the Gemma 4 row above, on the same PC |
| [vsech](https://github.com/simplexai-labs/PolyStrata/pull/190) | RX 7600 XT 16 GB | Ryzen 7 5700X; 63.9 GiB; Windows 10, the HIP backend | Tiel Coder 35B-A3B UD-Q4_K_XL, main at acd46131, `tools/strata_bench.py` | 32K, `--kv-whole` | not stated | 60.2 in a short chat (42.5 to 70.4), 52.0 in an agent session | 762 at 4K, 802 at 16K | the two rows above, on the same PC |
| [JuggyBob](https://github.com/simplexai-labs/PolyStrata/issues/189) | RX 7600 XT 16 GB (gfx1102) | Ryzen 5 7600X; 31.1 GB; Windows 11, the HIP backend | LFM2.5-24B-A2B UD-Q3_K_XL, main at 7a6c0983, the prompts of an agent CLI, about 12K tokens each; 2,432 of 2,432 experts in VRAM | 64K, `--kv-whole` | none: the file has no MTP block | 90.0 over 81 requests (65.4 to 130.3) | up to 1,534 on a fresh 12K prompt | |
| [cobra91](https://github.com/simplexai-labs/PolyStrata/pull/216) | RTX 5080 16 GB | Ryzen 7 9800X3D; 30.9 GiB; Windows 11 | Inkling 2 Mini UD-Q4_K_XL (the inkling2_loop file), main at d1f711e1, the ready-made engine, `tools/strata_bench.py` | 32K | none: no draft configured | 75.0 in a short chat (46.1 to 93.1), 73.1 in an agent session (70.6 to 80.4) | 2,761 at 4K, 3,563 at 16K | the first report of Inkling 2 Mini on an RTX 5080; the 17.6 GB Q4 file does not fit the card, the engine keeps the rest of its experts in RAM |
| [cobra91](https://github.com/simplexai-labs/PolyStrata/pull/216) | RTX 4060 Ti 16 GB, on the chipset at gen4 x2 | Ryzen 7 9800X3D; 30.9 GiB; Windows 11 | Inkling 2 Mini UD-Q4_K_XL, main at d1f711e1, `tools/strata_bench.py` | 32K | none | 39.3 in a short chat (31.3 to 42.6), 33.1 in an agent session | 662 at 4K, 870 at 16K | the same PC and file as the RTX 5080 row, on a slower card that the board wires at gen4 x2 (the report's GPU detail records `pcie=gen4 x2`): the two rows differ in the card and the link, so they do not say what the link alone costs |
| [KurrynDev13](https://github.com/simplexai-labs/PolyStrata/issues/256) | RTX 3060 12 GB | Ryzen 7 5700X; 32 GB DDR4-3200; Windows 11 | Inkling 2 Mini UD-Q4_K_XL, strata-poly built with local changes (`--cache-bias` opened for Inkling 2, a pinned-memory offload); about 1,200 of 3,072 experts in VRAM | 32K, `--kv k8v4`, `--cache-bias 0.2`, `--attn-requant q5_0`, `--loop-bf16` | not stated | 59.4 in a short chat, 57.9 writing code (1,500 tokens) | 1,152 at 32K | HumanEval 159 of 164, HumanEval+ 152 of 164; Inkling 2 has `--cache-bias` in PolyStrata now (opt-in) on its own scale: F is added to the sigmoid-plus-bias pick score, so the reporter's 0.2 (added to the score before the sigmoid) is about 0.05 there; these numbers are from the reporter's build |
| [KurrynDev13](https://github.com/simplexai-labs/PolyStrata/issues/256) | RTX 3060 12 GB | Ryzen 7 5700X; 32 GB DDR4-3200; Windows 11 | Inkling 2 Mini UD-Q3_K_XL, the same build and settings | 32K | not stated | 68.2 in a short chat, 67.5 writing code (1,500 tokens) | 1,249 at 32K | HumanEval 157 of 164, HumanEval+ 150 of 164 |
| [robwiss](https://github.com/simplexai-labs/PolyStrata/pull/200#issuecomment-7088513740) | RTX 3080 Ti 12 GB | CPU not stated; 64 GB; Windows | Inkling 2 Mini IQ4_NL (the inkling2_loop file), PR 200's inkling2 branch built from source with two local build fixes, `polystrata.py benchmark` | 64K | not stated | 62.9 in a short chat, 46.6 after a 32,461-token prompt | 1,325 for that prompt (25.0 s to the first token) | the first report of Inkling 2 Mini on an RTX 3080 Ti; peak use of the whole machine 11.7 GiB of VRAM and 37.9 GiB of RAM |
| [smashdog](https://github.com/simplexai-labs/PolyStrata/pull/214#issuecomment-7095849463) | RX 7900 XTX 24 GB (gfx1100) | CPU and system not stated; the HIP backend | Inkling 2 Mini UD-Q4_K_XL, PR 214's `--kv q8_0` on PR 217's AMD support (a local merge), greedy, `STRATA_FREEZE_EXPERTS=1` | not stated; the default cache and `--kv q8_0` | not stated | 42.9, 44.3 and 47.8 after 8K, 16K and 30K prompts; 43.2, 44.9 and 48.8 with `--kv q8_0` | 547 for a 16,211-token prompt, 545 with `--kv q8_0` | the first report of Inkling 2 Mini on an AMD card; with `--kv q8_0` 38 of 40 test chats gave the same tokens as the default cache, and at 32K 464 MiB more VRAM stayed free |
| [moodygit](https://github.com/simplexai-labs/PolyStrata/issues/263) | RTX 4080 Laptop 12 GB | Core i7-13650HX; 31 GiB; Linux, PCIe 4.0 x8 | Qwen3.6-35B-A3B UD-Q4_K_M, 0.2.20-poly.1 built from source, `tools/bench.sh` | 256K, `--kv q8_0`, `--cache-bias 0.5` | not stated | 147.2 in a short chat, 143.0 in an agent session | 2,003 at 4K, 3,031 at 16K | poly.10 on the same PC: 156.4 in a short chat, 152.3 in an agent session, 1,793 at 4K, 2,877 at 16K; the first answers after a load were slower on Linux over an x8 link, fixed on main in 5d25761c1 |
| [moodygit](https://github.com/simplexai-labs/PolyStrata/issues/263) | RTX 4080 Laptop 12 GB | Core i7-13650HX; 31 GiB; Linux, PCIe 4.0 x8 | Ornith 1.5 35B-A3B Q4_K_M (ornith-ai), the same build | 256K, `--kv q8_0`, `--cache-bias 0.5` | not stated | 145.9 in a short chat, 134.2 in an agent session | 2,048 at 4K, 2,934 at 16K | poly.10: 165.3, 149.4, 1,818 and 2,831 |
| [moodygit](https://github.com/simplexai-labs/PolyStrata/issues/263) | RTX 4080 Laptop 12 GB | Core i7-13650HX; 31 GiB; Linux, PCIe 4.0 x8 | Tiel Coder 35B-A3B MTP UD-Q4_K_XL, the same build | 256K, `--kv q8_0`, `--cache-bias 0.5` | not stated | 118.7 in a short chat, 103.4 in an agent session | 1,957 at 4K, 2,930 at 16K | poly.10: 125.0, 125.5, 1,751 and 2,794 |
| [moodygit](https://github.com/simplexai-labs/PolyStrata/issues/263) | RTX 4080 Laptop 12 GB | Core i7-13650HX; 31 GiB; Linux, PCIe 4.0 x8 | Cyber-Tiel Coder 35B-A3B MTP UD-Q4_K_XL, the same build | 256K, `--kv q8_0`, `--cache-bias 0.5` | not stated | 124.1 in a short chat, 115.6 in an agent session | 1,964 at 4K, 2,958 at 16K | poly.10: 130.1, 126.4, 1,744 and 2,801 |
| [moodygit](https://github.com/simplexai-labs/PolyStrata/issues/263) | RTX 4080 Laptop 12 GB | Core i7-13650HX; 31 GiB; Linux, PCIe 4.0 x8 | Qwen3.8-35B-A3B-Distill Q4_K_M (empero-ai), the same build | 256K, `--kv q8_0`, `--cache-bias 0.5` | not stated | 146.8 in a short chat, 146.6 in an agent session | 2,048 at 4K, 2,976 at 16K | poly.10: 172.7, 158.3, 1,842 and 2,891 |
| [EastCoastRoachKing](https://github.com/simplexai-labs/PolyStrata/issues/263#issuecomment-7099187392) | RTX 3080 10 GB | Core i9-10980HK, 8 cores; 32 GB DDR4-3200; Windows 11 | Ornith 1.5 35B-A3B Huihui Sangreal MTP, 17.5 GiB, the 0.2.20-poly.1 package | 400K, `--kv q8_0`, `--cache-bias 0.5` | on, 29 of 33 drafts kept at 27K | 28.3 after a 122,418-token prompt, 62.8 after 27K | 1,582 for the 122K prompt | poly.10 on the same PC: 53.5 and 69.1, read 2,214; at a `--max-context` of 262144 and up 0.2.20 turned its fast decode attention off, fixed on main in cc02708a1 |
| [MagicMuzhik1](https://github.com/simplexai-labs/PolyStrata/issues/263#issuecomment-7102952213) | RTX 4080 Laptop 12 GB | Ryzen 9 7945HX; 31.2 GiB; Windows 11 | Ornith 1.5 35B-A3B APEX-I-Quality, 0.2.20-poly.1 | 256K, `--kv q8_0`, `--ram-experts-mib -1 --window 4 --expert-swaps 32` | not stated | 27.8 after a 228,976-token prompt | 996.6 for that prompt, about 1,889 at 4K, 2,921 at 16K | poly.10 on the same PC: 36.0 to 42.1 and 1,830.5 for the 229K prompt; the decode drop at a `--max-context` of 262144 is fixed on main in cc02708a1 |
| [moodygit](https://github.com/simplexai-labs/PolyStrata/issues/263#issuecomment-7106165470) | RTX 4080 Laptop 12 GB | Core i7-13650HX; 31 GiB; Linux, PCIe 4.0 x8 | Qwen3.6-35B-A3B UD-Q4_K_M, main at 5688c09d built from source, `tools/bench.sh` | 256K, `--kv q8_0`, `--cache-bias 0.5` | not stated | 162.2 in a short chat, 154.6 in an agent session | 2,081 at 4K, 3,434 at 16K | poly.10 on the same PC the same day: 151.0 in a short chat, 155.5 in an agent session, 1,789 at 4K, 2,853 at 16K; `tools/bench.sh --long` read a 32K prompt at 3,688; a 126,733-token prompt (model not stated) read at 2,960 where poly.10 read 2,478 |
| [moodygit](https://github.com/simplexai-labs/PolyStrata/issues/263#issuecomment-7106165470) | RTX 4080 Laptop 12 GB | Core i7-13650HX; 31 GiB; Linux, PCIe 4.0 x8 | Qwen3.8-35B-A3B-Distill Q4_K_M (empero-ai), the same build | 256K, `--kv q8_0`, `--cache-bias 0.5` | not stated | 168.7 in a short chat, 171.3 in an agent session | 2,110 at 4K, 3,391 at 16K | poly.10 the same day: 159.8, 161.5, 1,826 and 2,855 |
| [moodygit](https://github.com/simplexai-labs/PolyStrata/issues/263#issuecomment-7106165470) | RTX 4080 Laptop 12 GB | Core i7-13650HX; 31 GiB; Linux, PCIe 4.0 x8 | Ornith 1.5 35B-A3B Q4_K_M (ornith-ai), the same build | 256K, `--kv q8_0`, `--cache-bias 0.5` | not stated | 159.2 in a short chat, 155.6 in an agent session | 2,102 at 4K, 3,301 at 16K | poly.10 the same day: 159.0, 147.4, 1,825 and 2,819 |
| [moodygit](https://github.com/simplexai-labs/PolyStrata/issues/263#issuecomment-7106165470) | RTX 4080 Laptop 12 GB | Core i7-13650HX; 31 GiB; Linux, PCIe 4.0 x8 | Tiel Coder 35B-A3B MTP UD-Q4_K_XL, the same build | 256K, `--kv q8_0`, `--cache-bias 0.5` | not stated | 130.7 in a short chat, 128.6 in an agent session | 2,012 at 4K, 3,338 at 16K | poly.10 the same day: 130.1, 129.5, 1,730 and 2,748 |
| [moodygit](https://github.com/simplexai-labs/PolyStrata/issues/263#issuecomment-7106165470) | RTX 4080 Laptop 12 GB | Core i7-13650HX; 31 GiB; Linux, PCIe 4.0 x8 | Cyber-Tiel Coder 35B-A3B MTP UD-Q4_K_XL, the same build | 256K, `--kv q8_0`, `--cache-bias 0.5` | not stated | 126.7 in a short chat, 140.5 in an agent session | 2,011 at 4K, 3,348 at 16K | poly.10 the same day: 138.3, 124.1, 1,741 and 2,798 |
| [kzzalews](https://github.com/simplexai-labs/PolyStrata/issues/323) | RX 9070 XT 16 GB (gfx1201) | Ryzen 9 5950X, 22 threads; 64 GB; Windows 11, the HIP backend that setup built (ROCm 10.2 from AMD's wheels) | Inkling 2 Mini UD-Q4_K_XL (the inkling2_loop file), main at 36e654b1, setup's settings; 1,782 of 3,072 experts in VRAM | 32K, `--kv-whole` | none | 37.8 after a 21-token prompt, 47.9 after 39 tokens, 51.7 after a 2,847-token prompt | 191 for the 2,847-token prompt, the first long one | the first report of Inkling 2 Mini on native Windows with an AMD card; the desktop held 3.4 GB of the card |
| [kzzalews](https://github.com/simplexai-labs/PolyStrata/issues/347) | RX 9070 XT 16 GB (gfx1201) | Ryzen 9 5950X, 22 threads; 64 GB; Windows 11, the HIP backend that setup built (ROCm 10.2 from AMD's wheels) | Inkling 2 Mini UD-Q4_K_XL (the inkling2_loop file), v0.2.20-poly.5 (d62dfacbe), setup's small-card settings; 2,107 of 3,072 experts in VRAM at 32K | 32K fp16, 128K fp16, and 256K `--kv q8_0` (`--kv-whole`) | none | 32K: 46.8 to 49.9; 128K: 37.9 to 46.7 (26.0 after 99K); 256K q8_0: 34.3 to 44.7 (23.4 after 197K) | 32K: 1,036 at 2.8K, 1,104 at 8K (828 / 907 with `STRATA_PF_I8MMA=0`); 128K: 884 at 99K; 256K q8_0: 653 at 197K | retest of #323 on v0.2.20-poly.5: 5.4x faster reading at 2.8K; also confirms `--kv q8_0` works on AMD Windows up to 256K |
| [kzzalews](https://github.com/simplexai-labs/PolyStrata/issues/347) | RX 9070 XT 16 GB (gfx1201) | Ryzen 9 5950X, 22 threads; 64 GB; Windows 11, the same v0.2.20-poly.5 build | Inkling 2 Mini UD-Q2_K_XL (the inkling2_loop file), all 3,072 of 3,072 experts in VRAM at 32K | 32K fp16, and 512K `--kv q8_0` (`--kv-whole`) | off / DSpark Q8_0 | 32K no-draft: 54.8 to 60.8; 32K + DSpark: 70.3 to 88.0 on longer replies (40.2 on a 7-token reply); 512K q8_0: 32.3 to 37.4 (17.8 after 395K) | 32K: 1,993 at 2.8K, 2,061 at 8K; 512K q8_0: 381 at 395K | with all experts resident, DSpark gave +27% to +61% writing on longer replies; on partial-VRAM Q4 above, DSpark was 2% to 13% slower |
| [myway880](https://github.com/simplexai-labs/PolyStrata/issues/344) | RX 5700 XT 8 GB (gfx1010, clock capped −12%) | Ryzen 7 3700X; 32 GB; Windows 10, HIP from AMD's wheels | Inkling 2 Mini UD-Q3_K_XL; 957 of 3,072 experts in VRAM | 32K and 128K (without `--kv-whole`, with `--vram-pool`) | none | short: ~20 to 26; long run without `--vram-pool` fell to 5.3 to 5.7 (WDDM spill), held ~20 with `--vram-pool` | baseline 60 to 100, ~155 with `--vram-pool` | `--vram-pool` cut shared GPU memory spill from 1.5–3 GB to ~536 MiB and kept long decode near 20 tok/s; reporter also notes an RDNA1 Windows Adrenalin 2 s TDR bug on long prefills |
| [MikManenti](https://github.com/simplexai-labs/PolyStrata/issues/351) | Radeon 780M iGPU (gfx1103, 512 MiB carve-out, 20 GiB GTT) | Ryzen 7 255; 22 GiB RAM; Fedora 44, ROCm TheRock wheels | Qwen3.6-35B-A3B UD-Q2_K_XL, v0.2.20-poly.5 (d62dfacbe) built from source for gfx1103; 98.6% to 99.5% experts from GPU memory | 64K, `--kv-whole`, `--kv q8_0`, `--tail-skip 6`, `--prompt-batch 2048` | none | not stated | 282 to 320 at 2K, 211 to 278 at 8K (3 runs each) | v0.2.20-poly.4-hotfix (and poly.5 with `STRATA_PF_I8MMA=0`) read ~101 at 2K and ~100 at 8K; poly.5's default int8 prompt path is ~2.8x faster with 100% top-1 parity over 64 teacher-forced steps |
| [KurrynDev13](https://github.com/simplexai-labs/PolyStrata/issues/352) | RTX 4070 SUPER 12 GB | Ryzen 9 7900X, 12 threads; 32 GB DDR5-6000; Windows 11 | Inkling 2 Mini UD-Q4_K_XL, official v0.2.20-poly.5 ready-made engine; 1,766 to 1,815 of 3,072 experts in VRAM | 128K, `--kv fp8`, `--vram-reserve-mib 768`, `--prompt-batch 1024` | off / DSpark Q8_0 | raw no-draft: 66.0 after 345 tok, 46.6 to 62.9 after 2K to 32K; small-card + `--vram-pool`: 81.3 after 345 tok, 79.5 at 2K, 78.9 at 8K, 74.5 at 16K, 68.7 at 32K (median of 3) | raw: 777 at 2K, 1,285 at 8K, 1,205 at 16K, 1,107 at 32K; small-card + `--vram-pool`: 1,018 to 1,232 at 2K to 32K | `--vram-pool` eliminated occasional Windows WDDM eviction stalls seen on non-pool runs; forcing DSpark on this 12 GB partial-VRAM run evicted 229 experts and ran slower (49.3 to 72.2); issue also compares the reporter's local fork |
| [SafinWasi](https://github.com/simplexai-labs/PolyStrata/pull/370) | RX 6600 XT 8 GB (gfx1032) | Ryzen 7 5700X; 62.7 GiB; Arch Linux, local HIP build | Qwen3.6-35B-A3B UD-Q4_K_M, 0.1.66, `tools/strata_bench.py` | 128K, `--kv-whole`, `--lock-experts`, `--tail-skip 6`, `--vram-reserve-mib 1024` | on | 58.1 in a short chat (48.6 to 70.3), 50.9 in an agent session | 857 at 4K, 920 at 16K | [results](bench-results/2026-11-28-community-unknown-qwen3-6-35b-a3b-ud-q4-k-m/README.md) |
| [SafinWasi](https://github.com/simplexai-labs/PolyStrata/pull/370) | RX 6600 XT 8 GB (gfx1032) | Ryzen 7 5700X; 62.7 GiB; Arch Linux, local HIP build | Flint 40B-A2.5B UD-Q4_K_XL, 0.1.66, `tools/strata_bench.py` | 128K, `--kv-whole`, `--kv q8_0`, `--prompt-batch 2048`, `--vram-reserve-mib 1024` | on | 41.4 in a short chat (34.8 to 46.7), 39.8 in an agent session | 836 at 4K, 666 at 16K | [results](bench-results/2026-11-28-community-unknown-flint-40b-a2-5b-ud-q4-k-xl/README.md) |
| [SafinWasi](https://github.com/simplexai-labs/PolyStrata/pull/370) | RX 6600 XT 8 GB (gfx1032) | Ryzen 7 5700X; 62.7 GiB; Arch Linux, local HIP build | Inkling 2 Mini UD-Q4_K_XL, 0.1.66, `tools/strata_bench.py` | 64K, `--kv-whole`, `--attn-requant q5_k`, `--loop-bf16`, `--vram-reserve-mib 1024` | none | 21.9 in a short chat (21.1 to 23.1), 21.5 in an agent session | 355 at 4K, 328 at 16K | [results](bench-results/2026-11-28-community-unknown-inkling-2-mini-ud-q4-k-xl/README.md) |
| [ismaeloliveiraa](https://github.com/simplexai-labs/PolyStrata/pull/375) | RTX 2060 SUPER 8 GB | Ryzen 5 5600G; 31.4 GiB; Windows 11, ready-made CUDA 13 engine | Inkling 2 Mini UD-Q4_K_XL, 0.1.66 (42e489d14), `tools/strata_bench.py --long` | 131K, `--attn-requant q5_k`, `--loop-bf16`, `--tail-skip 4` | none | 45.6 in a short chat (42.0 to 47.1), 42.0 in an agent session | 598 at 4K, 758 at 16K, 776 at 32K | [results](bench-results/2026-11-28-community-rtx-2060-super-inkling-2-mini-ud-q4-k-xl/README.md) |
| [ismaeloliveiraa](https://github.com/simplexai-labs/PolyStrata/pull/376) | RTX 2060 SUPER 8 GB | Ryzen 5 5600G; 31.4 GiB; Windows 11, ready-made CUDA 13 engine | Ornith 1.5 35B-A3B APEX-I-Quality, 0.1.66 (42e489d14), `tools/strata_bench.py --long` | 131K | on | 55.6 in a short chat (45.2 to 56.8), 51.9 in an agent session | 759 at 4K, 960 at 16K, 909 at 32K | [results](bench-results/2026-11-28-community-rtx-2060-super-ornith-1-5-35b-a3b-apex-i-quality/README.md) |
| [KurrynDev13](https://github.com/simplexai-labs/PolyStrata/issues/364) | RTX 4070 SUPER 12 GB | Ryzen 9 7900X, 12 threads; 31.1 GiB DDR5-6000; Windows 11 Pro, CUDA 13 | Inkling 2 Mini UD-Q4_K_XL, official v0.2.20-poly.5 ready-made engine and reporter's ZHA+DSpark fork (`ccb4a18eb`) | 131K (`--kv fp8`, official) / 1M (`--kv k8v4`, fork with dynamic 64K-to-1M pinned leaves) | off (official) / DSpark Q8_0 `--window 4` (fork) | official v5 small-card: 41.9 at 32K, 26.3 at 131K, 24.1 at 192K (raw: 35.5 / 22.3); fork tuned ZHA+DSpark: 47.2 at 32K, 44.1 at 131K, and 37.7 down to 25.6 across a 32K-to-1M multi-turn ramp | official v5 small-card: 1,037 at 32K, 1,123 at 131K, 983 at 192K (OOM near 231.5K); fork tuned: 1,444 at 32K, 1,427 at 131K, 602 incremental at 1M | needle recall passed at every tested depth; shrinking the fork's 1M pinned host-RAM leaves back to 64K on a 1K prompt reclaimed 8.9 GiB working set |
| [JuggyBob](https://github.com/simplexai-labs/PolyStrata/issues/397) | RX 7600 XT 16 GB (gfx1102) | CPU not stated, 8 threads; 31 GB; Windows 11, standalone HIP (`strata-inkling` 0.1.70 RDNA3) | Inkling 2 Mini GSQ-RCO IQ3_S, Q2_K_XL, and abliterated Mix-12G; all 3,072 experts in VRAM; 27 runs | 16K, `--kv fp16`, no tail-skip | off | 25.1 to 26.5 across all three files at 900 to 6.7K prompts (mean of 3 runs; Mix-12G held ~25.1 across a 4,096-token reply) | 530 to 541 at 0.9K, 592 to 603 at 3.4K, 602 to 620 at 6.7K (cold run 1) | Windows RDNA3 baseline after noting v0.2.20-poly.7 shipped CUDA-only on Windows |
| [JuggyBob](https://github.com/simplexai-labs/PolyStrata/issues/403) | RX 7600 XT 16 GB (gfx1102) | CPU not stated, 8 threads; 31 GB; Windows 11, Adrenalin 26.11.2, local HIP build (ROCm 10.2) | Inkling 2 Mini GSQ-RCO IQ3_S and Q2_K_XL, `inkling2-amd-preview-3` (`55ca812`) built locally with four Windows HIP patches; 100% expert cache hit | 16K, `--kv fp16`, `--kv-whole`, no tail-skip | off | IQ3_S: 46.9 / 46.2 / 45.0 at 0.9K / 3.4K / 6.9K prompts; Q2_K_XL: 50.5 / 49.8 / 48.3 | not stated (engine load 29.2 s for IQ3_S, 25.6 s for Q2_K_XL) | about 1.8x to 2x faster writing and shorter load (~26–29 s vs ~40 s) than `strata-inkling` 0.1.70 in #397 on the same card; all 6 runs ended at the 4,096-token cap (`finish_reason=length`) |

Setup offers Tiel Coder now (`--family tiel`), and not the HauhauCS file. How to give setup such a file is in the
[FAQ](FAQ.md#can-i-run-a-fine-tune-or-another-model-with-the-same-architecture).

To add yours, open an issue at [simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata/issues) with what
[What to record](#what-to-record) lists. `python polystrata.py benchmark --model <name> --prompt-tokens 24000`
gives the two speeds the README uses ([what it sends and prints](BACKENDS.md#benchmark)).

An upstream-suite report from an [RX 6700 XT 12 GB, Ryzen 5 3600 and 32 GB RAM](bench-results/2026-10-19-community-rx6700xt-polystrata/README.md)
includes Qwen3.6, Ornith, Tiel Coder, Gemma 4, MiniCPM-V and LFM2.5 at 32K and 64K,
with per-request data, exact settings and a separate Qwen UD-Q4_K_M speed control. A second one from an
[RX 6700 XT 12 GB, Ryzen 5 5600X and 32 GB RAM](bench-results/2026-10-22-community-rx6700xt-5600x-polystrata/README.md)
has Qwen3.6, LFM2.5, Tiel Coder and Gemma 4 QAT at 32K and 64K, a rerun of Qwen on a newer commit and a Gemma
draft A/B; its Qwen3.6 and LFM2.5 rows land within a few percent of the first.

An official-suite report from an [RTX 3060 12 GB, Xeon W-2145 and 32 GB RAM](bench-results/2026-10-24-community-rtx3060-polystrata-poly2-poly3/README.md)
compares **v0.1.45-poly.2 and v0.1.45-poly.3** on Windows: five model configurations at 32K, a Qwen MMA pair,
and Qwen 64K/128K allocations with about 32K actual input. It includes thirteen suites with per-request data,
exact release commits and binary hashes, two retained LFM request failures, and an older-driver appendix.
These October 22/24 results do not test v0.1.45-poly.4 or later releases.

A [follow-up on the RX 6700 XT / Ryzen 5 3600, now with 64 GB RAM](bench-results/2026-10-26-community-rx6700xt-poly2-poly4-memory/README.md)
compares **v0.1.45-poly.2 and v0.1.45-poly.4** at 28 and 52 GiB container memory limits, all at 64K configured context.
It includes 28 official suites, frozen expert-profile seeds, exact native HIP build hashes and four retained LFM
agent-request failures. The earlier report stays intact; the new limits compare available capacity on the upgraded
machine rather than recreating its old physical RAM.

The same RX 6700 XT on [v0.1.45-poly.9](bench-results/2026-11-10-community-rx6700xt-poly9/README.md), the HIP engine
built for gfx1031: Qwen3.6 UD-Q3_K_M, UD-Q4_K_M and UD-Q4_K_XL, Gemma 4 UD-Q4_K_M and Tiel Coder UD-Q3_K_XL at 64K
configured context, the official suite with 36 requests each and no failures. Chats wrote 72 to 90 tokens/s, and
prompts near 32K read at 819 to 859.

The official suite on a [GTX 1650 4 GB with Clover APEX-I-NanoPlus](bench-results/2026-10-30-community-gtx-1650-clover-35b-a3b-preview-apex-i-nanoplus/README.md)
and [with MiniCPM-V mix_q3gud_im](bench-results/2026-10-30-community-gtx-1650-minicpm-v-4-7-35b-a3b-mix-q3gud-im/README.md),
and on an [RTX 3080 10 GB with Tiel Coder UD-Q4_K_XL](bench-results/2026-10-30-community-rtx-3080-tiel-coder-35b-a3b-ud-q4-k-xl/README.md),
all three with v0.1.45-poly.6 and per-request data; their rows are in the table above.

The official suite on an [RX 7900 XTX with Flint UD-Q3_K_XL](bench-results/2026-11-10-community-unknown-flint-40b-a2-5b-ud-q3-k-xl/README.md)
adds an 8-task agent harness run through Hermes Agent: every task made the right file, and one of them took two
minutes because the model kept re-reading its input.

### Comparing with llama.cpp

`bench/bench_vs_llama.py` is the script Strata used for
[its own comparison](bench-results/2026-10-06-llamacpp-0.6.0/README.md). It starts PolyStrata and llama.cpp's
`llama-server` in turns on the same GGUF, one engine on the card at a time, sends both the same prompts and prints
the medians. With a size that setup has installed:

1. Stop PolyStrata and anything else that uses the card.
2. Download `llama-server` from llama.cpp's [releases](https://github.com/ggml-org/llama.cpp/releases), the CUDA
   build for an NVIDIA card. Qwen3.6's draft block needs `--spec-type draft-mtp`, which b11540 has.
3. Make a folder for the run and copy `prompt-4k.txt` and `prompt-32k.txt` into it from
   `docs/bench-results/2026-10-06-llamacpp-0.6.0/`: the first 4,000 and 32,000 tokens of Strata's docs.
4. Save a file like this one as `machine.json` in the PolyStrata folder, with your paths: the size's GGUF,
   `llama-server`, the run config setup wrote for the size (`strata-<size>.json` in the PolyStrata folder), the
   PolyStrata folder's `serve` folder and the PolyStrata folder.

   ```json
   {
    "gguf": "D:/PolyStrata-data/models/qwen36-UD-Q3_K_M/Qwen3.6-35B-A3B-UD-Q3_K_M.gguf",
    "llama_server": "D:/llama.cpp/llama-server.exe",
    "strata_cfg": "D:/PolyStrata/strata-qwen36-ud-q3_k_m.json",
    "serve": "D:/PolyStrata/serve",
    "cwd": "D:/PolyStrata",
    "configs": [
     {"name": "polystrata", "kind": "strata", "args": [], "override": {"--max-context": "36864"}},
     {"name": "llama-mtp", "kind": "llama", "args": ["--fit", "on", "-c", "36864", "-fa", "on",
      "-ctk", "q8_0", "-ctv", "q8_0", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]},
     {"name": "llama", "kind": "llama", "args": ["--fit", "on", "-c", "36864", "-fa", "on",
      "-ctk", "q8_0", "-ctv", "q8_0"]}
    ]
   }
   ```

5. Run it from the PolyStrata folder with setup's Python (`.venv/bin/python` on Linux), then print the table:

   ```
   .venv\Scripts\python.exe bench\bench_vs_llama.py run --machine machine.json --out <run folder> --rounds 3
   .venv\Scripts\python.exe bench\bench_vs_llama.py summary --out <run folder>
   ```

A round starts one engine, warms it up with two requests, sends the 4K prompt twice and the 32K prompt once at
temperature 0 and again at 0.7, each for up to 256 tokens of answer, and stops it; then the next engine starts.
Rounds alternate the order of the engines. The summary gives medians: prompt and answer speed, the server's prompt
time, the share of draft tokens accepted and the peak VRAM. Every request, and the command that started each
engine, is in `<run folder>/raw/`, and the engines' logs are in the run folder.

`--fit on` lets llama.cpp decide how many layers' experts go to the processor. A number picked by hand with
`-ngl 99 --n-cpu-moe N` can be faster; on the README's 8 GB laptop it was N = 30 for Qwen3.6 UD-Q3_K_M. The
context of 36,864 on both sides leaves room for the 32K prompt and its answer, and `-fa on` with the q8_0 cache is
how Strata's comparison ran llama.cpp. The example is for Qwen3.6 UD-Q3_K_M.

The README's laptop ran it on 2026-10-11 with the engine of 2ba29a383baf and llama.cpp b11540, for
[Qwen3.6 UD-Q3_K_M](bench-results/2026-10-11-laptop-qwen36-llamacpp-b11540/README.md) and
[Tiel Coder UD-Q3_K_XL](bench-results/2026-10-11-laptop-tiel-llamacpp-b11540/README.md). Against llama.cpp's
fastest setting in each cell, PolyStrata read the prompts 2.7 to 3.5 times as fast and wrote 1.5 to 1.8 times as
fast.

## Community reports

- [2026-09-30: RTX 5090, Core Ultra 9 285K, 64 GB RAM](bench-results/2026-09-30-community-rtx-5090/README.md):
  Strata 0.1.29, original Flash-Next IQ2_XS, 131,072-token context; three runs
  each at 4,096, 32,768, and 128,000 prompt tokens, plus six recall checks.
- [2026-10-08: 2x TITAN RTX 24 GB (sm_75, NVLink present but unused), Xeon E5-2696 v4 without AVX-512, 125 GiB RAM](bench-results/2026-10-08-community-2x-titan-rtx-0.1.40.3/README.md):
  Strata v0.1.40.3 source build, original Flash-Next IQ3_S, 262,144-token context (the model native window) with --vision and --reasoning-budget-tokens 12000; three runs each at 4,096, 32,768 and 128,000 prompt tokens. Decode 70.9/77.3/71.1 tok/s, prompt 868.9/1548.9/1626.9 tok/s at those three lengths, 8,649 cached experts, needles 6/6 at 32k and 128k. Notes that NVLink is not used by the engine.
- [2026-10-03: 2x AMD Instinct MI50 16 GB (gfx906), Xeon E5-2666 v3, 32 GB RAM](bench-results/2026-10-03-community-2x-mi50/README.md):
  the gfx906 build (#638) with #639 and #640, Coder IQ1_M, 131,072-token context, layer split across both cards;
  three runs each at 4,096, 32,768, and 128,000 prompt tokens, plus six recall checks.
- [2026-10-04: 2x Intel Arc Pro B60 24 GB, Ryzen 5 5600, 64 GB RAM](bench-results/2026-10-04-community-2x-arc-pro-b60/README.md):
  the SYCL port at `6f32ec0` with two fixes, Coder IQ1_M and Flash-Next IQ2_XS, 8,192-token context, layer split across both cards;
  short prompts and 2K-token prompts, plus one run on a single B60. Intel's SYCL engine, no 4,096/32,768/128,000-token sweep.
- [2026-10-07: 2x NVIDIA Quadro RTX 4000 8 GB, Xeon E5-2620 v3, 96 GB RAM](bench-results/2026-10-07-community-2x-rtx-4000/README.md):
  Strata 0.1.38, Swift-Qwen3.8-Flash-Next IQ2_XS, 131,072-token context, layer split across dual GPUs with RAM-tiered expert cache;
  measured deep-context prompt ingestion (73k–74k tokens at 100–250 tok/s, 18–23 tok/s decode) and production pipeline comparison against a 12B model.
- [2026-10-08: Tesla V100-SXM2-32GB (sm_70), Threadripper 2990WX without AVX-512, 96 GB RAM](bench-results/2026-10-08-community-v100-sm70-table/README.md):
  Strata `fb58e0d` (v0.1.41) source build for sm_70, Unsloth UD-IQ4_XS with a native-experts pack,
  262,144-token context, `--kv int8`, `--prefill auto`; **confirms the opt-in Volta decode kernels**
  (`STRATA_SM70_TABLE=1`) that [NVIDIA_V100.md](NVIDIA_V100.md) asks a V100 owner to check: decode
  **+9.8% and +15.0%** in two order-swapped pairs (28.16/28.64 → 30.92/32.94 tok/s), prompt throughput
  unchanged, and the generated tokens **bit-identical** in all four runs. Also notes that
  `terminal/tools/ab_engine.py`'s three short chats are below this machine's noise floor (the long-prompt arm
  points the same way, +5%).
- [2026-10-08: one AMD Radeon AI PRO R9700 32 GB, two EPYC 9334 CPUs, 503 GiB RAM](bench-results/2026-10-08-community-r9700-linux/README.md):
  Linux/ROCm 7.2.3, frozen experimental 0.1.40.3 source, original Flash-Next IQ3_S fresh 1K/4K/32K/128K
  at three repeats each; separate IQ3_S five-pair and IQ2_XS two-pair short-increment comparisons for #1107.
  Includes per-request data and regressions; no all-workload recommendation or newer-main measurement.
- [2026-10-09: Radeon 8060S / Ryzen AI Max+ 395 Strix Halo laptop (HP ZBook Ultra G1a, 70 W), 128 GB unified memory](bench-results/2026-10-09-community-strix-halo-laptop-70w/README.md):
  Strata v0.1.41 source build, ROCm 7.14.1, Unsloth UD-IQ4_XS, `docs/STRIX_HALO.md` §5 fast config with `--spec 5 --mtp-window 8192`;
  4–6 fresh-process runs at 8,192 / 32,768 / 131,072 prompt tokens: prompt 969 / 1,067 / 1,031 tok/s, decode 59.2 / 57.8 / 42.0 tok/s
  (medians). Prompt is power-limited (70 W package limit); needle 15/15, agentic 5/5.
- [2026-10-09: RTX 3060 12 GB, Core i7-12700, 64 GB RAM](bench-results/2026-10-09-community-rtx-3060-0141/README.md):
  Strata v0.1.41 official Windows release, original Flash-Next Q2_0, IQ2_XS, IQ3_XXS and IQ3_S; prompt sweep from 128 to 128K tokens (260K for three of the four), plus recall, HumanEval 0-39, cache, MTP and concurrency checks.
- [2026-10-10: AMD Radeon RX 9070 16 GB (gfx1201), Ryzen 7 5800X3D, 64 GB RAM](bench-results/2026-10-10-community-rx-9070/README.md):
  Strata 0.1.41 prebuilt Windows HIP engine, Flash-Next IQ3_XXS, 131,072-token context; three runs each at 4,195,
  33,467 and about 130,000 prompt tokens with a 256-token cap, plus six recall checks. Decode 58.7/57.9/57.9 tok/s,
  prompt 586/804/833 tok/s at those three lengths, needles 6/6 at 33.5k and 130k; one engine session, no clock capture.
- [2026-10-10: AMD Radeon RX 9060 XT 16 GB (gfx1200), Ryzen 7 9800X3D, 64 GB RAM](bench-results/2026-10-10-community-rx-9060-xt/README.md):
  Strata 0.1.40.3 prebuilt Windows HIP engine, Flash-Next IQ2_XS and IQ3_XXS: a prefill-size sweep (8,192 best), a matched 32K coding comparison (9/9 tasks each, IQ2_XS about 17% faster decode), one 113K recall request. Sanitized data, fixtures and scripts included.
- [2026-10-10: 2x Tesla P40 24 GB, Xeon E5-2699 v3, 125 GB RAM](bench-results/2026-10-10-community-2x-p40-iq3_s/README.md):
  Strata 0.1.41 CUDA 12 source build (sm_61), Flash-Next IQ3_S, 131,072-token context, layer split; decode 35.0 tok/s, prompt 350/558 tok/s at 3.9K/21.9K, needles 6/6, conversation checkpoints.
- [2026-10-12: Tesla P40 24 GB (sm_61), 20 vCPUs of a Xeon E5-2695 v4 without AVX-512, 98 GB RAM](bench-results/2026-10-12-p40-sm61-kernels/README.md):
  Strata `a0116b2` (0.1.43.1) CUDA 12.4 source build, Flash-Next IQ3_S, 262,144-token context, the profile of a prompt and of a decode window on Pascal and four bitwise changes for sm_61:
  a 565-token prompt 205 -> 255 tok/s, decode 34-35 -> 37-38 tok/s, and with the opt-in `STRATA_DENSE_F32=1` a 7K prompt 360-432 -> 464-474 tok/s. Short and 7K prompts only; cuBLAS 12.4 only.
- [2026-10-09: RTX 5060 Ti 16 GB + Xeon E5-2680 v4 (Windows 10)](bench-results/2026-10-09-community-rtx-5060-ti-e5-2680-v4/README.md):
  Strata 0.1.41, Coder IQ1_M and abliterated Q2_0 at 262K; prompt and decode at 4K / 32K / 128K.
- [2026-10-09: RTX 5060 Ti 16 GB under WSL2, Ryzen 7 3700X, 128 GB RAM](bench-results/2026-10-09-community-rtx-5060ti-wsl2-iq3_s-0141/README.md):
  Strata 0.1.41 source build, IQ3_S with experimental speed projection; single runs only (decode 48.2/47.7 tok/s, prompt 343/598 tok/s at 3.8K/19.2K), no needle test, no TTFT.
- [2026-10-09: Radeon Pro VII 16 GB (gfx906), Xeon E5-2666 v3, 125.7 GiB RAM](bench-results/2026-10-09-community-radeon-pro-vii-16gb/README.md):
  Source builds of 0.1.40.4 and 0.1.41 on the distribution's ROCm 6.2 (host patches in BUILD.json), IQ2_XS at 131K with KV streaming; decode 24.2/24.0/23.7 tok/s, prompt 350/339/284 tok/s at 4K/32K/128K, two sweeps with telemetry. Build logs trimmed (TRIMMED.md).
- [2026-10-08: RTX 4070 12 GB, Core i5-12600KF, 32 GB DDR4](bench-results/2026-10-08-community-rtx4070-iq2-xs/README.md):
  IQ2_XS with adaptive cache E4/S24: 48.23 accepted-decode tok/s (median of 5) on a modified, locally built engine (not an official release; source commit and hashes in provenance.json, steps in REPRODUCE.md).
- [2026-10-12: Radeon 780M (gfx1103), Ryzen 7 8745HS, 60 GB RAM, GTT 50 GiB](bench-results/2026-10-12-community-gfx1103/README.md):
  the gfx1103 port (native dot4, the gfx11 WMMA kernels, the exact speed switches and a calibrated hipBLASLt table), hand-built on ROCm 10.1, Q2_0 + MTP at 32K: prompts 90 tok/s plain, 186 with the table, 277 with the WMMA opt-ins (4K), decode 13.1 -> 14.3 tok/s; zero GPU resets.
- [2026-10-26: 2x Tesla V100-PCIE-32GB (sm_70), Xeon E5-2682 v4, 47 GB RAM](https://github.com/simplexai-labs/PolyStrata/issues/95):
  PolyStrata 0.1.45 in Docker on a CUDA 12.9 image built for sm_70, Qwen3.8-Flash-Next UD-IQ4_XS (Unsloth), 262,144-token context, `--kv int8`,
  split over both cards; `tools/strata_bench.py --long`: chat 53.9 tok/s (27 to 89 as the expert cache warms), prompt
  1,242 / 1,885 / 2,244 tok/s at 4K / 16K / 32K, agent turns 62.7 tok/s at a 69% cache hit.
- [2026-11-02: RTX 5070 Ti 16 GB, Ryzen 7 5700X3D, 64 GB RAM](bench-results/2026-11-02-community-rtx-5070-ti-qwen3-8-flash-next-iq2-xs/README.md):
  PolyStrata 0.1.45 on Windows 10, Qwen3.8-Flash-Next IQ2_XS and
  [IQ3_S](bench-results/2026-11-02-community-rtx-5070-ti-qwen3-8-flash-next-iq3-s/README.md), 32K context,
  `tools/strata_bench.py`: chat 93.1 / 66.3 tok/s, prompt 1,492 / 916 tok/s at 4K and 2,213 / 1,496 at 16K.
- [2026-11-03: RTX 5090 32 GB held to 450 W, Ryzen 7 9800X3D, 183 GiB RAM](bench-results/2026-11-03-community-rtx-5090-qwen38-flash-next-ud-q5-k-xl/README.md):
  Qwen3.8-Flash-Next UD-Q5_K_XL (158.3 GB), 1M context with `--kv int8 --kv-resident 32768`, headless Linux,
  v0.1.45-poly.6 and poly.7 built from source on the same host, one run a point: decode 70.0 -> 77.8 tok/s at 256K
  and 62.6 -> 66.8 at 1M, prompt 4,128 -> 4,217 tok/s at 256K and 3,230 -> 3,046 at 1M; RAM peak 5.3 GiB lower.
- [2026-11-17: RX 7600 XT 16 GB, Ryzen 7 5700X, 63.9 GiB RAM](bench-results/2026-11-17-community-rx-7600-xt-five-models/README.md):
  PolyStrata 0.1.45 on Windows 10 with the HIP backend, Qwen3.8-Flash-Next [IQ3_S](bench-results/2026-11-17-community-rx-7600-xt-qwen3-8-flash-next-iq3-s/README.md) and
  [Q2_0](bench-results/2026-11-17-community-rx-7600-xt-qwen3-8-flash-next-q2-0/README.md), `--kv int8 --kv-resident 32768`, `tools/strata_bench.py`: chat 22.1 / 11.3 tok/s
  (8.3 to 30.9 and 4.6 to 42.9 over the runs), prompt 169 / 114 tok/s at 4K and 187 / 111 at 16K. The same PC's strata-poly models are in the table above.
- [2026-12-01: Radeon 890M iGPU (gfx1150, 48 GiB VRAM), Ryzen AI 9 HX 470, 15.3 GiB RAM, Debian Linux](https://github.com/simplexai-labs/PolyStrata/issues/404):
  PolyStrata 0.1.66 with the HIP backend, Qwen3.8-Flash-Next IQ3_XXS, 196,608-token context, `--kv int8 --kv-resident 32768 --spec 4 --mtp rt`,
  `tools/strata_bench.py`: short chat 20.7 tok/s (19.3 to 35.2), prompt 145.8 / 143.5 tok/s at 4K / 16K, agent follow-up turns 18.7 tok/s (14.7 to 22.3) at a 69.3% cache hit.

## Run the standard benchmark

```sh
strata bench run --profile NAME --track default --track-notes "release 0.2.1, setup defaults"
strata bench run --url http://127.0.0.1:8080          # a server that is already running
```

With `--profile` the command starts that profile's engine, waits for the model, runs the protocol and stops the engine. With `--url`
it uses the server that is running. Start from a freshly loaded engine and close other programs that use the GPU: the
protocol counts a second run against the same engine as reuse of the cache and marks it `nonconforming`. The command prints a
summary when it ends and writes a folder `<date>-standard-<gpu>-<run id>` with `README.md`, `results.json`, `outputs.jsonl`,
the settings, the chat template and, when it started the engine, the engine log. `strata bench report FOLDER` shows it again.

A run is `complete`, `partial` (something was skipped or cancelled) or `nonconforming` (for example a remote server, a missing
commit or model hash, or reused prompt text). A complete run can still fail sanity checks; low scores and slow hardware are valid
results. The runner does not know the quantization repository's revision, the original weights' revision or what else ran on the
machine: pass `--model-revision`, `--source-revision` and `--background`, or the result says `null` with a reason. To share
a result, follow [Submit and review](BENCHMARK_PROTOCOL.md#submit-and-review) in the protocol, not the pull request steps below.

## Run the benchmark

The simplest report is one command after setup. Windows: double-click `tools/BENCH.bat`. Linux: `tools/bench.sh`. Or
`python terminal/tools/strata_bench.py` from the Strata folder. Setup also offers it at the end of an interactive install
(default no). The Terminal's `strata bench run` runs the standard benchmark (next section); its `--suite serving-smoke` and
other serving suites ([TERMINAL.md](TERMINAL.md)) write JSON evidence for your own comparisons, not a report in this format.

It starts the model with the settings you already have (the newest `strata-*.json`; `--config FILE` picks another one),
or uses a Strata server that is already running on that port (`--url http://127.0.0.1:8080` for another address). It then
sends a fixed suite through the HTTP API, three runs each, and reports medians with ranges. The default takes about
3 to 10 minutes once the model has loaded:

| Test | What it sends | What it reports |
| --- | --- | --- |
| chat | three short questions, up to 100 new tokens | decode tok/s, time to first token |
| 4K and 16K prompt | a fresh word-list prompt of about 4,096 and 16,384 tokens (skipped when your context is smaller) | prompt tok/s, time to first token |
| agent session | a system prompt and four tools, then five turns that each add about 1,500 words of a project file and continue from the model's own earlier answers | tokens the conversation cache reused, tokens read again, time to first token per turn |
| `--clients N` | N requests at the same moment (the server needs `--batch` to run them together) | total tok/s, p50 and p95 first-token time and latency |
| `--long` | the prompt test at about 32,768 tokens | prompt tok/s, time to first token |

Speeds are the engine's own timings (`prompt_per_second`, `predicted_per_second` in the answer); first-token time and
latency are measured by the client. Thinking is off for the suite so the answers are short and the runs comparable
(`--think` leaves it on). Every prompt carries a unique tag, so the fresh-prompt tests never get help from the cache.
Close other programs first: a browser or a game changes the numbers.

The result goes to `docs/bench-results/<date>-community-<gpu>-<model>/` (or `--out DIR`):

- `README.md` in the format below, with the GPU, VRAM, CPU, RAM, OS, driver, Strata and engine versions, model and
  quantization, context and your settings filled in from the machine and the server
- `results.json` with every request (tokens, timings, errors) and the machine facts
- `engine-log-excerpt.txt` with the engine's start-up lines (when the benchmark started the server)

Home folders, user and host names, local network addresses and API keys are replaced by placeholders before anything is
written. Read the report once before you share it: the benchmark cannot know what else you consider private.

To share it, open a pull request that adds the folder (see [Submit a report](#submit-a-report)), or paste
`README.md` into a GitHub issue. Add what the tool does not know: background load, power limits, storage.

To compare with an earlier run on the same machine (before and after an update or a setting change):

```bash
python terminal/tools/strata_bench.py --compare docs/bench-results/2026-10-01-community-rtx-3060-qwen3-8-flash-next
python terminal/tools/strata_bench.py --compare OLD_FOLDER --compare-only NEW_FOLDER   # two saved runs, nothing is started
```

The tool is a speed check, not a quality test. For recall and other checks, see [Optional correctness
checks](#optional-correctness-checks); for A/B tests of two builds use `terminal/tools/ab_engine.py`.

## What to record

Include enough information for someone else to repeat your run:

- **Hardware:** GPU model, VRAM, selected GPUs for a multi-GPU run, CPU, installed
  RAM, and storage type. Include PCIe link speed and width, GPU power limits, and
  other workloads when known or relevant.
- **Software:** OS, Strata commit and engine version, driver and CUDA version
  (or ROCm for HIP), and release binary or source build. Include changed build options.
- **Model:** exact repository and revision when available, quantization, GGUF
  filenames, and vision encoder if enabled. Identify custom packs, expert
  profiles, or draft vocabularies, with hashes or reproducible preparation steps.
- **Settings:** launch command and relevant run configuration, context limit, KV
  type and streaming window, expert cache, low-RAM mode, prefill size, CPU workers,
  MTP, reasoning effort, sampling, and vision. State whether calibration or
  experimental speed projection was enabled; attach the resulting settings.
- **Workload:** benchmark command or script, shareable prompts or instructions to
  build them, actual prompt and generated token counts, output cap, repetitions,
  and cache state for each run.

Use GB or GiB consistently and name the unit. Mark unavailable values explicitly
instead of guessing. Remove credentials and private content from configurations,
prompts, and logs before publishing them.

## How to measure

Start with a configuration that already works on your machine. You do not need to
download every model or test the largest context. A useful initial speed report
tests one short prompt and one longer prompt that fits, with a fixed output cap
(for example, 256 tokens). Record the actual output length if the model ends early.

For each configuration, try at least three measured runs and publish all of them
with a median and range. If you only have one run, say so. Explain any warm-up and
whether model loading is included in the timing.

Strata reuses conversation prefixes and adapts its expert cache. Separate prompts
that are fully processed from follow-ups that reuse tokens, and report the number
of reused and freshly read tokens from the engine log. Describe how you reset or
retained state between runs. A warmed expert cache and a reused prompt prefix are
different conditions; record both when possible.

Keep these measurements separate:

- **Prompt throughput:** freshly processed prompt tokens per second, from the
  engine's timing output. Keep the corresponding token count and duration.
- **Decode throughput:** generated tokens per second, from the engine's timing
  output. Count reasoning tokens too, or explain any different convention.
- **Time to first token:** seconds from sending the request to its first generated
  token. For a streaming API measurement, ignore keep-alives and empty deltas and
  state whether the first token is reasoning or answer text.
- **Total latency:** elapsed seconds for the whole request. State whether measured
  at the engine or client, and whether loading, vision encoding, or queueing is included.
- **Memory:** observed RAM and VRAM usage, including whether the value is a startup
  snapshot or a peak during inference. Report paging or out-of-memory failures.

Attach the engine timing lines and your measurement script if you used one. Avoid
calculating decode throughput by dividing generated tokens by total request time,
which also includes prompt processing. Cancelled or failed requests belong in the
report as failures, outside the successful throughput summary.

When comparing versions or settings, run both on the same machine and workload
and list every changed setting. Preserve the per-run results: output text and
draft acceptance can change speed even when the input is identical.

## Optional correctness checks

Speed measurements alone do not establish answer quality. Include a small check
relevant to your workload, such as a completed coding task with test results, a
tool call followed by its result, or an image question with an expected answer.

For long-context recall, the repository includes
[`terminal/tools/needle_bench.py`](../terminal/tools/needle_bench.py). With a running local server,
from the repository root:

```bash
python terminal/tools/needle_bench.py --help
python terminal/tools/needle_bench.py --url http://127.0.0.1:8080 --lengths 32k,128k --depths 10,50,90 --out needles.json
```

Choose lengths your configured context can hold. The script supports `--api-key`
for an authenticated server; keep that key out of published commands. Save the
reported actual prompt lengths, misses, errors, and skipped cases as well as
successes. A needle test measures recall on those inputs, not overall model quality.

## Submit a report

1. Fork Strata and create a branch for your report.
2. Add a folder such as `docs/bench-results/YYYY-MM-DD-community-rtx-5090/`. Use the
   measurement date and a short hardware label; add a suffix if the name exists.
3. Put a `README.md` based on the template below in that folder, together with
   per-run JSON or CSV and small scripts or prompts needed to repeat it. Use your
   own data format and document its fields and units. Keep large model files and
   generated packs out of the PR.
4. Open a pull request against `Niko1221/Strata:main`. Summarize the hardware,
   model, configurations tested, and limitations. Keep a results-only submission
   separate from engine changes so reviewers can assess the measurements directly.

Maintainers can review the report and decide where to include it. Adding a report
does not require changing the README's headline performance claims. For a failed
run or a suspected bug, a GitHub issue with the configuration and relevant logs
may be more useful than a benchmark PR.

## Report template

Copy this into your report's `README.md`, replace the placeholders, and remove
sections that do not apply. Use `not measured` for missing measurements; the table
contains no example performance numbers.

````markdown
# Community benchmark on GPU name

Measured on DATE by HANDLE. State what was tested and the main limitation.

## Hardware and software

- GPU and VRAM; CPU; installed RAM; storage; PCIe link if known:
- OS; driver; CUDA or ROCm:
- Strata commit; engine version; release binary or source build:
- Background workloads and any power limits:

## Model and configuration

- Model repository and revision; quantization; GGUF filenames:
- Vision encoder; custom packs or profiles:
- Context; KV type and streaming; cache; prefill; low-RAM mode:
- MTP; reasoning; sampling; calibration; experimental speed projection:

```text
Exact launch command and relevant configuration, with credentials removed.
```

## Method

Link prompts and scripts. Describe output cap, repetitions, warm-up, loading,
prompt reuse, expert-cache state, timing boundaries, and memory measurement.

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Fill in measured values | | | | | | | |

Link per-run data and logs. Include total latency and memory observations when
measured, with units and timing boundaries. List failures and skipped cases.

## Correctness and limitations

Describe checks, expected answers, observed results, and untested behavior.
````
