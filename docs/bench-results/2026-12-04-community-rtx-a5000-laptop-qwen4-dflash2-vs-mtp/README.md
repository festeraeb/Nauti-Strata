# Community benchmark on NVIDIA RTX A5000 Laptop GPU: Qwen4-35B-A3B with DFlash2, with the embedded MTP and with no drafter

Measured on 2026-12-04 by DonGlover. Qwen4-35B-A3B UD-Q4_K_XL on a 16 GB laptop card: four runs of `tools/strata_bench.py --long`
(DFlash2, MTP, DFlash2 again, no drafter), a needle-in-a-haystack recall test at about 28K and 108K tokens, a repeatability check on
five prompts, and memory sampling. The main limit: one MTP run and one no-drafter run, on one machine, and a speed suite with one
recall test only.

## Summary

- Against no drafter (75.5 tok/s in chat, 76.9 in the agent session), the embedded MTP decoded 18.7% faster in chat and 23.0% faster
  in the agent session. DFlash2 (the mean of two runs) was 8.1% and 10.5% faster.
- So MTP was about 10% (chat) and 11% (agent) faster than DFlash2. The two DFlash2 runs differ from each other by 4% and 5%, so the
  gap is about twice the repeat spread. The ranges of single requests overlap.
- Prompt reading was highest with no drafter at 4K, 16K and 32K, by 1% to 8% over the other runs.
- Recall: both drafters found the planted code word 6 of 6 times, at about 28K and about 108K prompt tokens.
- Repeatability: with the engine's default settings the same server gave different text on a second run of the same five prompts at
  temperature 0 (0 of 5 identical). With the experts' split frozen, every setting repeated itself exactly (5 of 5), but the three settings
  still gave different text from each other on all five prompts.
- Experts in VRAM at start: 5,447 with no drafter, 5,401 with MTP, about 5,030 with DFlash2. The DFlash2 drafter takes 542.1 MiB of VRAM.
  The log does not say that this causes the difference in expert count, so that link is an inference.

## Hardware and software

- GPU and VRAM: NVIDIA RTX A5000 Laptop GPU, 16 GiB VRAM; PCIe 4.0 x8 (read after the runs: `pcie=gen4 x8`)
- CPU: Intel Xeon W-11855M, 6 cores, 12 threads (8 threads used for the experts outside VRAM); installed RAM: 127.2 GiB;
  storage: NVMe SSDs, the model files on one of them
- OS: Windows 11 (10.0.26300); GPU driver 621.40; CUDA 13.5 (what the driver supports); the engine is built for CUDA 13.0
- PolyStrata: main at `df2c3ff30` plus one unrelated local change to `terminal/setup.py` (menu labels, not the engine);
  ready-made `strata-poly` 0.1.66 downloaded by `setup.py --update` on 2026-12-04 (`BUILD.json`: release build, CUDA 13.0, src `da0e075dee237a14`)
- The NVIDIA card drives no display: the desktop runs on the PC's integrated Intel GPU. Background workloads were not recorded.
  The power limit is not reported (`[N/A]`); after each benchmark run the card read 58 to 61 degrees C at P0.

## Model and configuration

- Model: Unsloth `Qwen4-35B-A3B-UD-Q4_K_XL`, two GGUF files (`Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`, `...-00002-of-00002.gguf`),
  36.2 GB, downloaded by setup (`--family qwen4`) from the commit it pins
- Drafters: the model's embedded MTP layer (`blk.40`); the optional DFlash2 drafter `RadixArk/Qwen4-35B-A3B-Dflash2`
  (`model.safetensors`, 790 MB, loaded as Q8_0)
- Context 131,072; parallel slots 1; conversation cache `auto` (8,192 MiB); no vision; KV type, expert cache and prefill size
  not set (the engine's own choices); the setup's expert profile
- Experts outside VRAM stay in the memory-mapped model files: the engine's log says there is no pinned copy of them on Windows
- Reasoning: thinking off for the suite; sampling: temperature 0 (the suite's setting)

DFlash2 (runs 1 and 3), as the engine was started (`engine-log-excerpt.txt` in each folder):

```text
strata-poly.exe --serve --model Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --max-context 131072 --expert-profile expert-profile.txt --draft-model model.safetensors --conversation-cache-mib auto
```

Embedded MTP (run 2): the same config with `"drafting": "mtp"` added. The server removes the DFlash2 `--draft-model` argument when it
starts the engine:

```text
strata-poly.exe --serve --model Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --max-context 131072 --expert-profile expert-profile.txt --conversation-cache-mib auto
```

No drafter (run 4): `"drafting": "off"` added; the server removes `--draft-model` and adds `--no-draft`:

```text
strata-poly.exe --serve --model Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --max-context 131072 --expert-profile expert-profile.txt --conversation-cache-mib auto --no-draft
```

## Method

**Benchmark runs.** For each run the server was stopped and started again from a copy of the install's run config, and the benchmark was
pointed at the running server: `python terminal/tools/strata_bench.py --long --config <config> --out <folder>`. Runs 1 to 3 were DFlash2,
MTP and DFlash2, one after the other on the same morning. Run 4 (no drafter) was the first session after them (see below). Nothing else was started on the GPU by the reporter. Starting the engine took 22 to 24 s each
time (the engine's own load time was 6.8 to 8.6 s). Model loading is not timed by the benchmark. The suite is the tool's own: one
warm-up chat and a 1K prompt are discarded; three short questions, up to 100 new tokens, three runs each; fresh 4K, 16K and 32K
prompts, three each, 24 new tokens; and an agent session (a system prompt, four tools and five follow-up turns that each add about 1,500
words) three times. Every prompt starts with a unique tag, so the cache cannot help the fresh-prompt tests. The full description is in
each run's `README.md`. Runs 1 to 3 took 222 s, 210 s and 216 s.

**Other tests, each on a freshly started server.** Session order: no drafter (equivalence check, then the benchmark of run 4), DFlash2
(equivalence check, then the needle test), MTP (equivalence check, a repeat of it, then the needle test); then three more starts with the
experts' split frozen (below). The needle test is the repo's `terminal/tools/needle_bench.py --lengths 32k,128k --depths 10,50,90`.
Memory was sampled every 2 s during run 4 and the two needle tests (`memory/`).

## Repeat this on your PC

You need Qwen4 installed with its DFlash2 drafter (`setup.py --family qwen4 --model UD-Q4_K_XL --drafter dflash2`). The drafter is a
setting of the run config (`strata-<model>.json` in the `terminal` folder), not a different install:

1. Copy the run config and give the copy its own `"model_name"`, so the reports stay apart.
2. Set `"drafting"` in the copy: `"dflash2"` (the DFlash2 drafter), `"mtp"` (the embedded MTP layer) or `"off"` (no drafter).
3. Stop the server and start it again. Start from a freshly loaded engine and close other programs that use the GPU.
4. Run `python terminal/tools/strata_bench.py --long --config <the copy> --out <folder>`.
5. Repeat for the other settings. Run one setting twice, with the other in between, to see how much the machine drifts.
6. Optional: `python terminal/tools/needle_bench.py --url http://127.0.0.1:8080 --lengths 32k,128k --depths 10,50,90 --out needle.json`,
   and `python equivalence_check.py run --out <name>.json` (this folder), then `python equivalence_check.py compare <files>`.

Compare the decode and agent-session rows, and the number of experts in VRAM that the engine prints at start. This recipe was only tried
on Qwen4 UD-Q4_K_XL; the report does not say how the `"drafting"` key behaves for other models.

## Results

Median over the runs, with the range in brackets (chat: 9 requests; prompts: 3; agent turns: 15). The standard per-run tables are in the
four run subfolders.

| Measure | Run 1: DFlash2 | Run 2: MTP | Run 3: DFlash2 | Run 4: no drafter |
| --- | --- | --- | --- | --- |
| Chat decode, tok/s | 83.2 (61.2 to 112.4) | 89.6 (73.7 to 107.5) | 80.0 (62.9 to 102.2) | 75.5 (69.6 to 79.1) |
| Chat first token, s | 0.39 (0.35 to 0.54) | 0.35 (0.32 to 0.51) | 0.38 (0.34 to 0.55) | 0.35 (0.32 to 0.47) |
| 4K prompt (4,020 tokens), tok/s | 1,082.3 (1,077.0 to 1,082.6) | 1,114.6 (1,114.0 to 1,114.7) | 1,084.3 (1,082.3 to 1,086.0) | 1,124.4 (1,119.2 to 1,129.9) |
| 4K first token, s | 3.77 | 3.65 | 3.75 | 3.60 |
| 16K prompt (16,058 tokens), tok/s | 1,230.5 (1,208.4 to 1,304.9) | 1,321.9 (1,315.3 to 1,327.6) | 1,313.5 (1,303.4 to 1,325.0) | 1,335.8 (1,334.5 to 1,336.9) |
| 16K first token, s | 13.13 | 12.23 | 12.27 | 12.08 |
| 32K prompt (32,049 tokens), tok/s | 1,269.8 (1,267.3 to 1,271.4) | 1,308.6 (1,302.0 to 1,317.8) | 1,315.8 (1,303.4 to 1,324.0) | 1,330.1 (1,323.3 to 1,338.4) |
| 32K first token, s | 25.33 | 24.56 | 24.44 | 24.16 |
| Agent session decode, tok/s | 87.2 (76.9 to 103.5) | 94.6 (80.0 to 101.9) | 82.8 (75.6 to 93.5) | 76.9 (68.3 to 82.7) |
| Agent turn first token, s | 3.89 (2.57 to 4.17) | 3.76 (2.46 to 4.07) | 3.92 (2.59 to 4.17) | 3.76 (2.46 to 4.04) |
| Agent cache hit | 69.0% | 69.0% | 69.1% | 69.1% |
| Experts in VRAM at start | 5,019 of 10,240 (9.7 GiB) | 5,401 of 10,496 (10.5 GiB) | 5,032 of 10,240 (9.7 GiB) | 5,447 of 10,240 (10.5 GiB) |

How the summary figures were worked out (decode medians). MTP against the mean of the two DFlash2 runs: chat 89.6 against
(83.2 + 80.0) / 2 = 81.6 is +9.8%; agent 94.6 against (87.2 + 82.8) / 2 = 85.0 is +11.3%. Against no drafter: chat MTP 89.6 / 75.5 = +18.7%,
DFlash2 81.6 / 75.5 = +8.1%; agent MTP 94.6 / 76.9 = +23.0%, DFlash2 85.0 / 76.9 = +10.5%. The spread between the two DFlash2 runs is 83.2
against 80.0 (4.0%) and 87.2 against 82.8 (5.3%).

The expert totals differ because the MTP layer's own experts count in the MTP run (10,496 = 41 layers of 256; 10,240 = 40). The DFlash2
drafter's 542.1 MiB of VRAM is in `engine-log-excerpt.txt`. Failures: none in the four benchmark runs. Skipped: none.

### Recall (needle in a haystack), `needle/`

One planted code word, three depths, at the tool's "32k" and "128k" lengths. The prompts were really 28,044 to 28,045 and 107,784 to
107,786 tokens. Each time is that request's wall-clock time.

| Length | Depth | DFlash2 | MTP |
| --- | --- | --- | --- |
| 28K | 10% | found, 24 s | found, 24 s |
| 28K | 50% | found, 24 s | found, 24 s |
| 28K | 90% | found, 15 s | found, 15 s |
| 108K | 10% | found, 100 s | found, 101 s |
| 108K | 50% | found, 96 s | found, 92 s |
| 108K | 90% | found, 82 s | found, 80 s |

Both found 6 of 6. A recall test on these inputs, not a measure of answer quality. It was not run with no drafter.

### Repeatability of the text, `equivalence/`

`equivalence_check.py` sends five fixed prompts (code, a physics explanation, a list, a word problem, SQL) at temperature 0, thinking
off, up to 256 new tokens, and compares the answers. Two things were checked.

- **Engine defaults.** The same MTP server, run twice in a row: 0 of 5 prompts identical (first difference between character 33 and
  character 597). So a difference between two settings under the defaults cannot be put down to the drafter.
- **Experts' split frozen** (`STRATA_FREEZE_EXPERTS=1` in the config's `env`, and `--expert-swaps 0 --tail-skip 0 --cpu-share 0` added to
  the engine arguments; the engine's help says this gives the same greedy answer for the same request). Each of the three settings, on its
  own freshly started server, run twice: **5 of 5 prompts identical between its two runs, in every setting**. Across the settings: **0 of
  5 identical** between no drafter, MTP and DFlash2, in any pair; the first differences are between character 0 and character 739.

In the answers I looked at (the openings of the code and list prompts) the differences are rewordings, for example a heading and type hints in
one answer and not in another. No correctness check was made. The maintainers' Qwen4 page reports identical text across no drafter, MTP and
DFlash2 on an RTX 4090 D that holds about 96% of the experts in VRAM; here about half are computed on the CPU. Why the answers differ
here was not investigated.

### Memory, `memory/`

Sampled every 2 s with `nvidia-smi` (whole GPU) and Windows counters (whole machine).

| Session | Peak GPU memory in use | Peak machine RAM in use | Peak engine working set |
| --- | --- | --- | --- |
| No drafter, benchmark suite (about 200 s) | 15,149 MiB | 43.2 GiB | 26.8 GiB |
| DFlash2, needle test (28K and 108K) | 15,107 MiB | 48.9 GiB | 32.5 GiB |
| MTP, needle test (28K and 108K) | 15,151 MiB | 49.4 GiB | 32.7 GiB |

The sessions ran different workloads (the suite reads prompts up to 32K, the needle test up to 108K), so this does not compare the
drafters' memory use. It shows that GPU memory peaked within 1.3 GiB of the card's 16,384 MiB in all three. "Machine RAM in use" is the
installed RAM minus the figure Windows reports as free, so it includes other programs and may include file cache.

## Correctness and limitations

- No answer-quality check was made. The recall test is one planted word; the repeatability check is five prompts.
- One MTP run and one no-drafter run, two DFlash2 runs, on one machine. The laptop had been used for other tests for hours before these
  runs, which can move the numbers a few percent either way. MTP was the middle run among the first three and still the fastest of them.
- The suite turns thinking off and uses short answers. Drafting helps more or less depending on the text, so long thinking or document
  answers can behave differently. A thinking-on run was not made.
- The machine has 127.2 GiB of RAM, so the whole 36 GB model file can stay in the OS file cache. A PC with much less RAM is
  likely to read experts from the SSD and to be slower. This was not measured.
- The needle test was not run with no drafter, and the memory table compares sessions that ran different workloads.
- The tool's `README.md` and `results.json` for the MTP and no-drafter runs echo the config's arguments, including the `--draft-model` that
  the server removed at start. The engine's real command line is in each `engine-log-excerpt.txt`.

## What was edited after the tools wrote their files

- `results.json` (runs 1 to 4) and `needle/*.json`: only local folder paths were shortened to file names (the model path became
  `Qwen4-...gguf`). No measurement was changed.
- Each run's `README.md`: the line `commit not a git checkout` now names the commit and the engine build. In runs 2 and 4 the model
  line and the settings line say that `"drafting": "mtp"` or `"drafting": "off"` was used, and the `--draft-model` argument was removed
  from (or `--no-draft` added to) the launch-command line. No table was edited.
- `engine-log-excerpt.txt` was cut from the engine's log (from the line `engine started` to `ready for requests`) because these runs
  attached to a server that was already running, and local folder paths were shortened to file names.
- `memory/*.csv`, `equivalence/*.json` and `needle/*.log` are the raw output of the sampler, the script and the tool.
