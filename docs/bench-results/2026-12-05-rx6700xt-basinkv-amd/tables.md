#### Report-template Results table (`polystrata.py benchmark`, A/*.json; reused tokens from engine-requests.csv)

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Qwen4 UD-Q4_K_XL, BasinKV, 128K context, `--prompt-tokens 6000` | 7,649 (7,649-7,649) | 0 (0-0) | 256 (256-256) | 3 | 961.6 (960.6-966.5) | 71.7 (71.3-74.0) | 8.39 (8.00-8.46) |
| Qwen4 UD-Q4_K_XL, BasinKV, 128K context, `--prompt-tokens 24000` | 31,892 (31,892-31,892) | 0 (0-0) | 246 (242-256) | 3 | 747.7 (745.2-749.4) | 72.1 (67.0-73.4) | 42.86 (42.65-42.89) |
| Qwen4 UD-Q4_K_XL, BasinKV, 128K context, `--prompt-tokens 47000` | 62,654 (62,654-62,654) | 0 (0-0) | 256 (250-256) | 3 | 528.8 (527.1-530.5) | 69.4 (66.4-71.9) | 118.83 (118.50-119.28) |
| Qwen4 UD-Q4_K_XL, BasinKV, 128K context, `--prompt-tokens 94000` | 125,129 (125,129-125,129) | 0 (0-0) | 256 (256-256) | 3 | 324.8 (324.7-325.3) | 69.5 (67.7-72.0) | 385.64 (385.06-385.80) |
| Qwen4 UD-Q4_K_XL, plain, 128K context, `--prompt-tokens 94000` | 125,129 | 0 | 256 | 1 | 863.6 | 49.5 | 145.03 |
| Qwen4 UD-Q4_K_XL, BasinKV, 196K context, `--prompt-tokens 133000` | 176,888 | 0 | 256 | 1 | 247.5 | 68.8 | 715.12 |
| Qwen4 UD-Q4_K_XL, BasinKV, 262K context, `--prompt-tokens 177500` | 236,135 | 0 | 256 | 1 | 191.0 | 67.5 | 1,236.84 |
| Qwen4 UD-Q4_K_XL, plain, 262K context, `--prompt-tokens 177500` | 236,135 | 0 | 222 | 1 | 716.6 | 36.6 | 329.73 |
| Qwen3.6 UD-Q4_K_M, BasinKV, 128K context, `--prompt-tokens 6000` | 7,637 (7,637-7,637) | 0 (0-0) | 256 (256-256) | 3 | 1,074.7 (1,066.3-1,088.6) | 97.5 (94.2-97.8) | 7.22 (7.16-7.32) |
| Qwen3.6 UD-Q4_K_M, BasinKV, 128K context, `--prompt-tokens 24000` | 31,880 (31,880-31,880) | 0 (0-0) | 256 (256-256) | 3 | 830.1 (829.2-831.4) | 101.9 (99.6-102.5) | 38.54 (38.46-38.56) |
| Qwen3.6 UD-Q4_K_M, BasinKV, 128K context, `--prompt-tokens 47000` | 62,642 (62,642-62,642) | 0 (0-0) | 256 (256-256) | 3 | 565.2 (564.7-566.5) | 102.7 (91.7-103.0) | 110.98 (110.70-111.06) |
| Qwen3.6 UD-Q4_K_M, BasinKV, 128K context, `--prompt-tokens 94000` | 125,117 (125,117-125,117) | 0 (0-0) | 256 (256-256) | 3 | 338.9 (338.3-338.9) | 102.3 (102.0-103.4) | 369.39 (369.33-370.03) |
| Qwen3.6 UD-Q4_K_M, plain, 128K context, `--prompt-tokens 94000` | 125,117 | 0 | 256 | 1 | 352.2 | 35.2 | 355.47 |

#### Speed: `polystrata.py benchmark --prompt-tokens N`, one N per fresh load, median (min–max)

| Config | Prompt, tokens | Loads | Prefill, tok/s | TTFT, s | Decode, tok/s | MTP kept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B UD-Q4_K_XL, BasinKV | 7,649 | 3 | 961.6 (960.6–966.5) | 8.4 (8.0–8.5) | 71.7 (71.3–74.0) | 80% |
| Qwen4-35B-A3B UD-Q4_K_XL, BasinKV | 31,892 | 3 | 747.7 (745.2–749.4) | 42.9 (42.6–42.9) | 72.1 (67.0–73.4) | 75% |
| Qwen4-35B-A3B UD-Q4_K_XL, BasinKV | 62,654 | 3 | 528.8 (527.1–530.5) | 118.8 (118.5–119.3) | 69.4 (66.4–71.9) | 74% |
| Qwen4-35B-A3B UD-Q4_K_XL, BasinKV | 125,129 | 3 | 324.8 (324.7–325.3) | 385.6 (385.1–385.8) | 69.5 (67.7–72.0) | 73% |
| Qwen4-35B-A3B UD-Q4_K_XL, plain | 125,129 | 1 | 863.6 | 145.0 | 49.5 | 70% |
| Qwen3.6-35B-A3B UD-Q4_K_M, BasinKV | 7,637 | 3 | 1,074.7 (1,066.3–1,088.6) | 7.2 (7.2–7.3) | 97.5 (94.2–97.8) | 77% |
| Qwen3.6-35B-A3B UD-Q4_K_M, BasinKV | 31,880 | 3 | 830.1 (829.2–831.4) | 38.5 (38.5–38.6) | 101.9 (99.6–102.5) | 82% |
| Qwen3.6-35B-A3B UD-Q4_K_M, BasinKV | 62,642 | 3 | 565.2 (564.7–566.5) | 111.0 (110.7–111.1) | 102.7 (91.7–103.0) | 80% |
| Qwen3.6-35B-A3B UD-Q4_K_M, BasinKV | 125,117 | 3 | 338.9 (338.3–338.9) | 369.4 (369.3–370.0) | 102.3 (102.0–103.4) | 84% |
| Qwen3.6-35B-A3B UD-Q4_K_M, plain | 125,117 | 1 | 352.2 | 355.5 | 35.2 | 85% |

#### Recall: `terminal/tools/needle_bench.py --lengths 32k,64k,128k --depths 10,50,90`

| Config | Length (real prompt tokens) | Depths 10 / 50 / 90 % |
| --- | --- | --- |
| Qwen4-35B-A3B UD-Q4_K_XL, BasinKV | 32k (28,044) | found / found / found |
| Qwen4-35B-A3B UD-Q4_K_XL, BasinKV | 64k (53,907) | found / found / found |
| Qwen4-35B-A3B UD-Q4_K_XL, BasinKV | 128k (107,785) | found / found / found |
| Qwen3.6-35B-A3B UD-Q4_K_M, BasinKV | 32k (28,033) | found / found / found |
| Qwen3.6-35B-A3B UD-Q4_K_M, BasinKV | 64k (53,896) | found / found / found |
| Qwen3.6-35B-A3B UD-Q4_K_M, BasinKV | 128k (107,774) | found / found / found |
| Qwen4-35B-A3B UD-Q4_K_XL, plain | 128k (107,785) | found / found / found |
| Qwen3.6-35B-A3B UD-Q4_K_M, plain | 128k (107,774) | found / found / found |

#### Context ramp (`context-ramp/`): `polystrata.py benchmark --prompt-tokens N`, one fresh load per config, n = 1

| Config | Context | Prompt, tokens | Prefill, tok/s | TTFT, s | Decode, tok/s | MTP kept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B UD-Q4_K_XL, BasinKV | 196,608 | 176,888 | 247.5 | 715.1 | 68.8 | 75% |
| Qwen4-35B-A3B UD-Q4_K_XL, BasinKV | 262,144 | 236,135 | 191.0 | 1,236.8 | 67.5 | 71% |
| Qwen4-35B-A3B UD-Q4_K_XL, plain | 262,144 | 236,135 | 716.6 | 329.7 | 36.6 | 75% |

#### Context ramp recall: `needle_bench.py --depths 50`, one fresh load per config

| Config | Context | Length (real prompt tokens) | Depth 50 % |
| --- | ---: | --- | --- |
| Qwen4-35B-A3B UD-Q4_K_XL, BasinKV | 196,608 | 192k (160,485) | found |
| Qwen4-35B-A3B UD-Q4_K_XL, BasinKV | 262,144 | 256k (210,354) | found |
| Qwen4-35B-A3B UD-Q4_K_XL, plain | 262,144 | 256k (210,354) | found |
