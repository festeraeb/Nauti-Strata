# PolyStrata RSI Autotune

Automated recursive self-improvement (RSI) harness for PolyStrata's C++/CUDA kernels and runtime policies.

Instead of splitting the engine into Python micro-kernels, this harness keeps PolyStrata's native C++/CUDA compilation and cold-start binary intact: incremental `ninja` builds take a few seconds, Stage 1 operator tests and GPU-event microbenchmarks reject bad candidates in seconds, and Stage 2 validates surviving candidates with cold-start interleaved A/B runs and exact greedy token parity.

## Layout

- `contract.py`: Frozen task contract loader, deterministic SHA-256 identity hash, parameter bounds validator, and Gate 0 diff boundary checker.
- `gates.py`: Three-gate verification pipeline (Gate 0 static/boundary, Gate 1 fast operator correctness + microbench, Gate 2 interleaved cold-start A/B + 100% greedy token parity).
- `remote.py`: Execution backends (`LocalExecutor` and `SshExecutor` with incremental file sync).
- `rsi_eval.py`: Unified single-command evaluator for external RSI agents.
- `rsi_runner.py`: Evolutionary state ledger (`ledger.jsonl`) with automatic compositional stacking on `PROMOTED` and automatic rollback on `REJECTED`.
- `tasks/<task_id>/contract.json`: Frozen per-task specification (hardware target, file whitelist, parameter bounds, Stage 1 targets, Stage 2 scenarios, promotion criteria).
- `test_rsi_autotune.py`: Offline unit test suite (runs without a GPU).

## Three-Gate Verification

1. **Gate 0 (Boundary & Static Safety)**
   - Rejects any diff touching files outside `contract.json`'s `allowed_files` whitelist.
   - Blocks edits to evaluation harnesses, unit tests, CMake files, EOS termination logic, or vocabulary truncation.
   - Enforces `allowed_params` types and ranges.
   - Runs `tools/check_cuda_spills.py` (zero new register spills or local-memory growth) and `tools/check_isa_guard.py`.
2. **Gate 1 (Stage 1 Operator Fast Screen)**
   - Incremental `ninja` build of only the task's Stage 1 unit test / microbenchmark targets.
   - Runs numerical / bit-exactness unit tests first, then CUDA-event timing (`RSI_STAGE1_US`).
   - Immediately rejects compile failures, correctness failures, register spills (via `--spill-baseline` or `tools/cuda_spill_baseline.json`), or microbenchmark regressions without loading a full GGUF model.
3. **Gate 2 (Stage 2 Cold-Start Interleaved A/B + 100% Greedy Parity)**
   - Builds `strata-poly` and launches a fresh cold-start `--serve` process per arm in a balanced interleaved schedule (`B -> C -> C -> B -> B -> C`, at least 3 pairs per scenario). Each fresh instance runs one short warmup request (completing mmap touch, CUDA Graph capture, and P0 boost) before timing the measured greedy request and shutting down, isolating steady-state kernel speed without cross-run state.
   - Requires 100% identical greedy token sequences (`temperature=0`) across every prompt and scenario (covering both `--no-draft` and `--draft-model` paths) and identical `N of M routed experts in VRAM`.
   - Promotes (`PROMOTE`) only when parity is 100%, no guardrail scenario regresses past its limit, primary median decode speedup clears the promotion threshold, and the candidate wins a strict majority of interleaved pairs.

## External RSI Framework Integration

Any external search loop or coding agent only needs to edit whitelisted files (or pass candidate `--params`) and run one command:

```bash
python tools/research/rsi_autotune/rsi_eval.py \
  --task <task_id> \
  --stage all \
  --repo . \
  --build-dir /path/to/build \
  --baseline-bin /path/to/strata-poly-base \
  --gpu 0 \
  --model /path/to/model.gguf \
  --draft-model /path/to/drafter.gguf \
  --prompts-dir /path/to/prompts \
  --pairs 3
```

To drive a remote Linux GPU node from a laptop without copying the full repository, add `--remote <ssh-host> --target-repo <remote-work-dir> --cuda-bin /usr/local/cuda/bin`.

The last line printed to stdout is always machine-readable JSON:

```text
RSI_TASK_RESULT={"identity":"<sha256>","metrics":{...},"parity":{...},"reason":"...","stage":2,"verdict":"PASS"}
```

Exit code is `0` on `PASS` and `1` on `FAIL`.

## Compositional Stacking & Ledger

Use `rsi_runner.py` to execute multi-round searches with an append-only `ledger.jsonl`:

```bash
python tools/research/rsi_autotune/rsi_runner.py \
  --task <task_id> \
  --state-dir /path/to/rsi_state \
  --round-id r01 \
  --hypothesis "vectorize loop controller reduction" \
  --patch /path/to/r01.patch \
  --build-dir /path/to/build \
  --baseline-bin /path/to/strata-poly-base \
  --model /path/to/model.gguf \
  --draft-model /path/to/drafter.gguf \
  --prompts-dir /path/to/prompts
```

Render a Markdown trajectory table from any ledger:

```bash
python tools/research/rsi_autotune/rsi_runner.py --summary /path/to/rsi_state/ledger.jsonl
```

## Offline Self-Test

```bash
python -m unittest -v tools/research/rsi_autotune/test_rsi_autotune.py
```
