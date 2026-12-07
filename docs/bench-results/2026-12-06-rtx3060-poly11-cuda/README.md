# Community benchmark on NVIDIA GeForce RTX 3060

Measured on 2026-12-06 by @firetussin. This run used the ready-made PolyStrata poly.11 Windows CUDA package and the default Qwen4-35B-A3B setup. The server was configured for 32,768 tokens. The longest tested recall prompt was 28,045 tokens.

## Hardware and software

- NVIDIA GeForce RTX 3060 12 GiB (Ampere, sm_86), PCIe 3.0 x16, 170 W power limit. Intel Xeon W-2145, 8 cores and 16 threads. 64 GB RAM (63.6 GiB usable). Model shards on a TEAM TM8FP6512G NVMe SSD.
- Windows 11 Pro preview build 10.0.26300, NVIDIA driver 591.59 (CUDA 13.1 driver support), Python 3.12.10. The engine was built for CUDA 13.0. The venv provided cuBLAS 13.0.2.14 and CUDA runtime 13.0.96.
- PolyStrata v0.2.20-poly.11 source at `7cef9524a6e938cc12a62da17e0380333938b05d`. Setup could not obtain the release hash from the local package source. The independent SHA-256 check of `strata-poly-windows-x64-2b4f42c548a8bd87.zip` matched the published digest. Engine `strata-poly` 0.1.66, build source ID `e46c569f3d3b738d`. [Package verification](export/PACKAGE/README.txt), [build metadata](export/PACKAGE/BUILD.json).
- Steam and Meta Horizon were closed before the measurement, bringing device VRAM in use down from 1,712 to 690 MiB. One engine was loaded at a time.

## Model and configuration

- `unsloth/Qwen4-35B-A3B-GGUF`, UD-Q4_K_XL, setup pin `85a51187d937d87d799be9a10fa30732ee31432c`. The files were `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` and `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf`. Both match the pinned shard hashes. [Model guide](../../models/qwen4.md), [file hashes](export/run/qwen4-sha256.txt).
- Unedited `setup.py --family qwen4 --yes` config. Context 32,768 tokens, one parallel slot, setup's expert profile and `--conversation-cache-mib auto` (an 8,192 MiB host RAM budget for up to four parked conversations). Vision was disabled. KV and prefill settings were left at engine defaults, with no BasinKV flag or external drafter.
- Embedded MTP was active, as shown by offered and accepted drafts in the request timings. The generic `drafting` metadata says `off` because its detector checks for an explicit `--mtp` flag, whereas this engine enables the embedded head by default. [Server argument handling](../../../terminal/serve/server.py#L4300), [metadata detector](../../../terminal/strata_control/drafting.py#L1848).
- The quick suite and needle tool sent temperature 0 and disabled thinking in the request. The separate `polystrata.py benchmark` command sent temperature 0 and left reasoning to the server default.

Server launch from the terminal folder, with installation paths replaced by placeholders:

```text
"<poly11>\terminal\.venv\Scripts\python.exe" "<poly11>\terminal\serve\server.py" --engine strata --config "<poly11>\terminal\strata-qwen4-ud-q4_k_xl.json" --port 8099
```

The server bound to loopback. It started the native engine with the following command. [Setup-generated launcher](export/P11-qwen4-ud-q4kxl/setup/run-qwen4-ud-q4_k_xl.bat), [config](export/P11-qwen4-ud-q4kxl/setup/strata-qwen4-ud-q4_k_xl.json).

```text
<poly11>\terminal\engine-poly\strata-poly.exe --serve --model <poly11-data>\models\qwen4-UD-Q4_K_XL\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --max-context 32768 --expert-profile <poly11-data>\packs\qwen4-ud-q4_k_xl\expert-profile.txt --conversation-cache-mib auto
```

## Method

All commands targeted the running server on port 8099. Output paths are omitted here and recorded in the run script. [Run script](export/run/poly-bench.ps1).

- [Quick speed suite](../../../terminal/tools/strata_bench.py), `python tools/strata_bench.py --clients 2 --long`. Three short questions repeated three times, up to 100 new tokens each. Calibrated fresh 4K and 16K prompts ran three times each with a 24-token cap. Tags distinguish fresh requests. The agent workload ran three sessions with an opening turn and five follow-ups, four tool definitions, and up to 64 new tokens per turn. Each follow-up included an additional piece of project documentation and the conversation so far. The two-client test ran three bursts against the single-slot server.
- The load, the initial card smoke test, and the suite's warm-up chat, calibration and roughly 1K warm-up prompt were outside the timed results. The suite records engine prefill and decode rates and client time to first streamed token (TTFT). Memory sampling covered load through shutdown. Device VRAM samples came from `nvidia-smi` roughly every 2 s and available system RAM was sampled roughly every 5 s.
- [Needle tool](../../../terminal/tools/needle_bench.py), `python tools/needle_bench.py` at default 32K and again with `--lengths 8k,16k,32k --depths 10,50,90`. Each case requested a planted code word with a 256-token answer cap. The oracle searches the answer for the planted string.
- [Separate diagnostic](../../../terminal/polystrata.py), `python polystrata.py benchmark --model qwen4-35b-a3b-ud-q4_k_xl --port 8099`. One short request and two manual-excerpt prompts were recorded, with a 256-token cap. Per-request memory peaks come from polls of the server's hardware metrics.

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Short chat | 57 (54–62) | 0 (0–0) | 100 (100–100) | 9 | 67.6 (24.4–132.9) | 53.7 (28.2–70.2) | 0.87 (0.43–2.31) |
| 4K prompt, fresh | 4020 (4020–4020) | 0 (0–0) | 24 (24–24) | 3 | 995.1 (950.0–1033.1) | 65.4 (64.2–66.2) | 4.07 (3.94–4.25) |
| 16K prompt, fresh | 16058 (16058–16058) | 0 (0–0) | 24 (24–24) | 3 | 1274.2 (1169.6–1280.5) | 78.7 (68.8–78.8) | 12.74 (12.61–13.76) |
| Agent session, follow-up turns | 9077 (4055–14939) | 5772 (559–11991) | 55 (43–64) | 15 | 671.4 (444.4–823.8) | 74.0 (54.2–79.3) | 4.37 (2.62–6.21) |

Cells show medians and min–max across requests. The agent row pools 15 follow-up turns from three sessions. The last turn had a median 14,913 prompt tokens. The median per-session share of follow-up prompt tokens reused was 69.03%. Two-client bursts produced 32.37 tok/s in aggregate, with a 2.894 s p50 and 5.235 s p95 TTFT, including queueing on the single server slot.

The benchmark server reached loaded health in 50 s. At load it held 3,354 of 10,496 routed experts in VRAM (6,697 MiB) with 11 workers for CPU expert computation. The engine reported 978 MiB free after load and resized the expert cache under VRAM pressure. Whole-run device VRAM peaked at 11,556 MiB. Minimum sampled available system RAM was 24,504 MiB (23.93 GiB). The smoke prompt's engine prefill took 42.6 s after the server was ready.

[Raw suite requests](export/P11-qwen4-ud-q4kxl/A/2026-12-06-community-rtx-3060-qwen4-35b-a3b-ud-q4-k-xl/results.json), [engine log](export/P11-qwen4-ud-q4kxl/engine.log), [load records](export/P11-qwen4-ud-q4kxl/loads.csv), [telemetry](export/P11-qwen4-ud-q4kxl/metrics/), [regenerated tables](tables.md).

## Correctness and limitations

- The smoke test returned `ready`. The default needle run found 3/3 code words and the ladder found 9/9 across 8K, 16K and 32K labels. Actual input at the 32K label was 28,044–28,045 tokens. [Default needle results](export/P11-qwen4-ud-q4kxl/needle/needle.json), [ladder results](export/P11-qwen4-ud-q4kxl/needle/ladder.json).
- The quick suite skipped its 32K fresh-prompt case because the tool reserves space for the reply and overhead. Ladder lengths 48K and 60K were outside the configured context and were not attempted. The quick suite measured request speed. General answer quality, reasoning, vision, long multi-turn correctness and alternative drafters were untested.
- The result files were complete and the server remained healthy after the tests. The runner captured no tool exit codes and used a forced stop on its server process tree after graceful shutdown failed. [Run notes](export/FAILURES.txt).
- One build, quant, context setting and drafter were measured. The raw suite README lists the engine version as the project version and describes an optional engine excerpt generated when the suite starts the server. The package record and engine log linked above identify the actual release and startup.
- The raw memory summary labels the minimum available RAM as 24.5 GB by dividing the MiB count by 1,000. The figure above uses the sampled MiB and its binary conversion.

Run `python tables.py --check` from this folder to regenerate the results in memory and verify the displayed table and all 22 entries in `SUMMARY.csv`. The v2 evidence files retain their audited bytes, including trailing whitespace in some console logs. Git may check out Windows scripts with CRLF under the repository's launcher attributes. [Export summary](export/SUMMARY.csv), [export file hashes](export/SHA256SUMS), [v2 changes](export/CHANGES-v2.txt).
