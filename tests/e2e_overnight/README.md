# PolyStrata Overnight E2E Test Suite (`tests/e2e_overnight`)

Opaque-box, requirement-driven 4-tier E2E test suite covering features **F1–F18** across Windows, Linux, and macOS.

## Structure (10 Files)

1. `__init__.py` — Package constants, feature inventory (`F1`–`F18`), tier definitions, and KLD bucket ranges.
2. `conftest.py` — Pytest options, `sys.path` wiring (`terminal/`, `terminal/tools/`), feature/mode/target filter hooks, `autouse` `e2e_lock` handoff, and mode-aware `e2e_server_factory` / `run_engine_cli` / `run_vision_cli` fixtures.
3. `locks.py` — Cross-platform hardware serialization (`msvcrt.locking` on Windows, `fcntl.flock` on Linux/macOS), Windows RAM/VRAM headroom preflight, macOS colleague workload check (`ps -Ao user,pcpu,args` with command-token basename matching), and `RamDiskContext` (`hdiutil detach` cleanup).
4. `harnesses.py` — HTTP/1.0 & HTTP/1.1 loopback client, SSE stream parser, protocol-faithful `FAKE_ENGINE_SCRIPT` & `FAKE_VISION_SCRIPT`, real `start_live_server` / `start_e2e_server`, `SVE1` (`0x31455653`) & `SharedMemory` helpers, `SLG1` + `LOGS` (`0x53474F4C`) sparse Top-K (`K=128`) KLD/PPL/Top-1 evaluator (`0-4K / 4-16K / 16-32K / 32K+`), `psutil` telemetry sampler, bounded RAM pressure helper, and live binary/CTest/bench wrappers.
5. `test_tier1_happy.py` — **90** isolated happy-path tests (`5` per feature `F1`–`F18`).
6. `test_tier2_boundary.py` — **90** isolated boundary, corner, and negative-error tests (`5` per feature `F1`–`F18`).
7. `test_tier3_pairwise.py` — **21** pairwise cross-feature combination tests covering `F1`–`F18`.
8. `test_tier4_scenarios.py` — **10** real-world multi-platform scenarios and `8K–32K+` KLD/PPL quality gates.
9. `run_e2e.py` — Unified CLI runner with hardware-lock gating and JSON report output.
10. `README.md` — Suite overview and usage guide.

## Usage

### Offline Mode (Zero GPU, Runs Everywhere Immediately)

```bash
python tests/e2e_overnight/run_e2e.py --tier all --mode offline --target auto
```

Filter by tier or feature:

```bash
python tests/e2e_overnight/run_e2e.py --tier 1 --feature F1,F4 --mode offline
python -m pytest tests/e2e_overnight --collect-only -q
```

### Live Mode (Hardware-Locked)

```bash
python tests/e2e_overnight/run_e2e.py \
  --tier all \
  --mode live \
  --target win \
  --lock-path path/to/.win_gpu.lock \
  --engine-bin path/to/strata-poly \
  --vision-bin path/to/strata-vision \
  --model-path path/to/model.gguf \
  --report-json report.json
```

### Hardware Safety Guards

- `--mode offline` never acquires GPU hardware locks and never loads models onto a GPU.
- `--mode live` acquires the configured platform lock (`--lock-path` or `STRATA_E2E_LOCK`), enforces Windows RAM/VRAM headroom before launch, and checks macOS active colleague workloads via `ps` without terminating any external processes.
