#### Report-template Results table (B: strata_bench.py, results.json)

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

#### Headline (medians; A = 3 fresh loads per prompt, B = strata_bench)

| Model | Short-prompt decode | ~31K prefill | ~31K decode | B chat decode | B 4K prefill | B 16K prefill | 2-client total | MTP kept (A) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.6-35B-A3B UD-Q4_K_M | 98.6 | 852 | 74.9 | 102.0 | 1,200 | 1,154 | 55.4 | 83% |
| Qwen3.6-35B-A3B UD-Q3_K_M | 114.0 | 899 | 81.4 | 108.4 | 1,483 | 1,176 | 58.2 | 81% |
| Gemma 4 26B-A4B UD-Q4_K_M | 86.2 | 830 | 58.9 | 75.9 | 1,008 | 1,008 | 44.1 | 72% |
| Gemma 4 26B-A4B UD-Q3_K_M | 87.5 | 884 | 70.3 | 76.8 | 1,153 | 1,017 | 45.2 | 70% |
| Gemma 4 26B-A4B QAT UD-Q4_K_XL | 88.8 | 864 | 67.2 | 85.5 | 1,059 | 1,048 | 44.2 | 70% |
| Groot 19B-A3B Q4_K_M | 98.5 | 930 | 79.6 | 88.5 | 1,699 | 1,235 | 51.6 | 76% |
| Ornith 1.5 35B-A3B APEX-I-Compact | 92.4 | 845 | 65.2 | 90.0 | 1,283 | 1,117 | 49.1 | 78% |
| Tiel Coder 35B-A3B UD-Q3_K_XL | 91.2 | 882 | 71.3 | 93.9 | 1,187 | 1,194 | 47.5 | 72% |
| Qwen4-35B-A3B UD-Q4_K_XL | 68.3 | 1,013 | 65.6 | 67.2 | 938 | 1,036 | 44.4 | 75% |
| Inkling 2 Mini UD-Q4_K_XL | 45.3 | 480 | 38.1 | 45.2 | 579 | 559 | 33.6 | n/a |

#### A detail: polystrata.py benchmark, median (min–max) of 3 fresh loads; the short prompt is pooled over all 6 loads

| Model | Prompt, tokens | Prefill, tok/s | Decode, tok/s | TTFT, s | Peak card VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.6-35B-A3B UD-Q4_K_M | 21 | 55.4 (41.9–56.8) | 98.6 (76.4–101.3) | 0.56 (0.54–0.86) | 11.66 GiB |
| Qwen3.6-35B-A3B UD-Q4_K_M | 2,947 | 839.8 (806.6–865.5) | 92.5 (85.2–94.1) | 3.60 (3.50–3.76) | 11.60 GiB |
| Qwen3.6-35B-A3B UD-Q4_K_M | 10,347 | 1,062.9 (998.5–1,090.5) | 96.9 (94.9–101.2) | 8.30 (8.24–9.01) | 11.60 GiB |
| Qwen3.6-35B-A3B UD-Q4_K_M | 31,880 | 852.0 (843.5–858.8) | 74.9 (72.2–75.2) | 37.55 (37.54–37.90) | 11.60 GiB |
| Qwen3.6-35B-A3B UD-Q3_K_M | 21 | 88.8 (42.1–89.8) | 114.0 (90.6–118.1) | 0.38 (0.38–0.65) | 11.65 GiB |
| Qwen3.6-35B-A3B UD-Q3_K_M | 2,947 | 1,034.1 (1,034.0–1,046.6) | 111.6 (111.1–115.6) | 2.93 (2.89–2.93) | 11.60 GiB |
| Qwen3.6-35B-A3B UD-Q3_K_M | 10,347 | 1,194.5 (1,142.7–1,195.8) | 107.0 (106.0–110.5) | 7.76 (7.71–7.88) | 11.60 GiB |
| Qwen3.6-35B-A3B UD-Q3_K_M | 31,880 | 899.3 (898.9–899.4) | 81.4 (80.8–81.5) | 35.53 (35.53–35.57) | 11.60 GiB |
| Gemma 4 26B-A4B UD-Q4_K_M | 26 | 59.4 (39.7–61.5) | 86.2 (75.7–88.6) | 0.62 (0.61–0.88) | 11.63 GiB |
| Gemma 4 26B-A4B UD-Q4_K_M | 3,043 | 901.2 (890.7–983.9) | 74.6 (72.2–77.0) | 3.47 (3.19–3.51) | 11.61 GiB |
| Gemma 4 26B-A4B UD-Q4_K_M | 10,687 | 994.1 (969.3–1,025.7) | 72.6 (71.7–75.0) | 9.15 (8.98–9.46) | 11.61 GiB |
| Gemma 4 26B-A4B UD-Q4_K_M | 31,059 | 829.5 (829.2–831.0) | 58.9 (58.6–59.7) | 37.52 (37.51–37.74) | 11.61 GiB |
| Gemma 4 26B-A4B UD-Q3_K_M | 26 | 61.4 (51.3–62.2) | 87.5 (84.6–87.9) | 0.60 (0.59–0.70) | 11.64 GiB |
| Gemma 4 26B-A4B UD-Q3_K_M | 3,043 | 1,108.4 (1,088.9–1,112.0) | 89.0 (81.3–91.6) | 2.84 (2.83–2.88) | 11.59 GiB |
| Gemma 4 26B-A4B UD-Q3_K_M | 10,687 | 1,104.9 (1,060.9–1,105.2) | 73.5 (73.0–78.4) | 8.52 (8.52–8.74) | 11.59 GiB |
| Gemma 4 26B-A4B UD-Q3_K_M | 31,059 | 884.4 (883.4–893.9) | 70.3 (70.0–70.9) | 35.18 (35.18–35.21) | 11.59 GiB |
| Gemma 4 26B-A4B QAT UD-Q4_K_XL | 26 | 72.3 (41.9–72.6) | 88.8 (85.6–91.0) | 0.57 (0.56–0.86) | 11.64 GiB |
| Gemma 4 26B-A4B QAT UD-Q4_K_XL | 3,043 | 977.3 (914.7–1,060.1) | 76.6 (75.2–80.0) | 3.20 (3.05–3.43) | 11.61 GiB |
| Gemma 4 26B-A4B QAT UD-Q4_K_XL | 10,687 | 1,074.8 (1,036.2–1,077.2) | 78.4 (78.3–86.1) | 8.79 (8.75–9.10) | 11.61 GiB |
| Gemma 4 26B-A4B QAT UD-Q4_K_XL | 31,059 | 864.4 (864.3–865.9) | 67.2 (63.4–67.9) | 36.00 (36.00–36.02) | 11.61 GiB |
| Groot 19B-A3B Q4_K_M | 21 | 121.7 (91.1–123.0) | 98.5 (88.3–100.8) | 0.31 (0.30–0.36) | 11.63 GiB |
| Groot 19B-A3B Q4_K_M | 2,947 | 1,306.0 (1,295.6–1,325.0) | 113.6 (112.7–115.3) | 2.34 (2.34–2.44) | 11.58 GiB |
| Groot 19B-A3B Q4_K_M | 10,347 | 1,291.6 (1,256.5–1,323.5) | 105.7 (104.1–109.0) | 7.12 (7.04–7.32) | 11.58 GiB |
| Groot 19B-A3B Q4_K_M | 31,880 | 930.5 (929.8–930.7) | 79.6 (79.6–83.4) | 34.35 (34.35–34.36) | 11.58 GiB |
| Ornith 1.5 35B-A3B APEX-I-Compact | 21 | 102.5 (46.5–103.5) | 92.4 (84.8–95.0) | 0.38 (0.38–0.63) | 11.64 GiB |
| Ornith 1.5 35B-A3B APEX-I-Compact | 2,947 | 969.5 (966.3–980.3) | 86.8 (83.2–89.9) | 3.13 (3.10–3.15) | 11.61 GiB |
| Ornith 1.5 35B-A3B APEX-I-Compact | 10,347 | 1,067.6 (1,051.5–1,085.9) | 87.2 (86.1–88.5) | 8.58 (8.50–8.59) | 11.61 GiB |
| Ornith 1.5 35B-A3B APEX-I-Compact | 31,880 | 844.8 (844.1–845.7) | 65.2 (64.9–67.9) | 37.83 (37.80–37.86) | 11.61 GiB |
| Tiel Coder 35B-A3B UD-Q3_K_XL | 200 | 485.5 (313.1–489.0) | 91.2 (72.8–93.5) | 0.55 (0.54–0.77) | 11.65 GiB |
| Tiel Coder 35B-A3B UD-Q3_K_XL | 3,126 | 1,064.0 (1,047.3–1,093.2) | 88.0 (87.7–90.7) | 3.02 (2.93–3.06) | 11.60 GiB |
| Tiel Coder 35B-A3B UD-Q3_K_XL | 10,526 | 1,178.6 (1,137.0–1,184.6) | 92.4 (89.8–95.7) | 7.91 (7.86–8.08) | 11.60 GiB |
| Tiel Coder 35B-A3B UD-Q3_K_XL | 32,059 | 882.5 (880.0–887.2) | 71.3 (70.6–71.9) | 36.42 (36.21–36.53) | 11.60 GiB |
| Qwen4-35B-A3B UD-Q4_K_XL | 33 | 94.8 (7.0–95.4) | 68.3 (39.8–70.4) | 0.48 (0.48–4.87) | 11.64 GiB |
| Qwen4-35B-A3B UD-Q4_K_XL | 2,959 | 718.3 (717.5–792.5) | 65.7 (63.2–67.5) | 4.19 (3.82–4.19) | 11.58 GiB |
| Qwen4-35B-A3B UD-Q4_K_XL | 10,359 | 912.5 (881.7–929.1) | 71.1 (67.2–72.4) | 9.55 (9.42–10.02) | 11.58 GiB |
| Qwen4-35B-A3B UD-Q4_K_XL | 31,892 | 1,013.2 (1,006.7–1,018.4) | 65.6 (64.4–66.4) | 31.79 (31.77–31.89) | 11.59 GiB |
| Inkling 2 Mini UD-Q4_K_XL | 25 | 38.8 (32.9–39.1) | 45.3 (43.6–45.4) | 0.85 (0.84–1.25) | 11.62 GiB |
| Inkling 2 Mini UD-Q4_K_XL | 2,757 | 503.9 (489.9–503.9) | 43.2 (42.8–43.5) | 5.56 (5.55–5.70) | 11.57 GiB |
| Inkling 2 Mini UD-Q4_K_XL | 10,522 | 526.4 (518.6–526.6) | 42.2 (42.0–42.3) | 16.20 (16.20–16.47) | 11.57 GiB |
| Inkling 2 Mini UD-Q4_K_XL | 30,779 | 479.8 (479.1–481.4) | 38.1 (38.0–38.1) | 64.22 (64.00–64.31) | 11.57 GiB |

#### Loads

| Model | Loads | Engine requests | Experts in VRAM, load 1 → 7 | Conversation cache | Images |
| --- | ---: | ---: | --- | --- | --- |
| Qwen3.6-35B-A3B UD-Q4_K_M | 7 (all healthy) | 58 | 4257 → 4258 | 8192 MiB | off |
| Qwen3.6-35B-A3B UD-Q3_K_M | 7 (all healthy) | 58 | 5828 → 5836 | 8192 MiB | off |
| Gemma 4 26B-A4B UD-Q4_K_M | 7 (all healthy) | 58 | 1858 → 1856 | 8192 MiB | off |
| Gemma 4 26B-A4B UD-Q3_K_M | 7 (all healthy) | 58 | 2659 → 2659 | 8192 MiB | off |
| Gemma 4 26B-A4B QAT UD-Q4_K_XL | 7 (all healthy) | 58 | 2472 → 2472 | 8192 MiB | off |
| Groot 19B-A3B Q4_K_M | 7 (all healthy) | 58 | 4356 → 4344 | 8192 MiB | off |
| Ornith 1.5 35B-A3B APEX-I-Compact | 7 (all healthy) | 58 | 5906 → 5915 | 8192 MiB | off |
| Tiel Coder 35B-A3B UD-Q3_K_XL | 7 (all healthy) | 58 | 5852 → 5834 | 8192 MiB | off |
| Qwen4-35B-A3B UD-Q4_K_XL | 7 (all healthy) | 58 | 3525 → 3553 | 8192 MiB | off |
| Inkling 2 Mini UD-Q4_K_XL | 7 (all healthy) | 58 | 1707 → 1712 | 8192 MiB | off |
