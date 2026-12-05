# Looped Qwen4 (`Looped-Qwen4-35B-A3B`) — Spec & `strata-poly` Implementation Note

## 1. Public Specification & Artifacts

- **Adapter release (MIT):** [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)
- **Reference code & spec:** [`jasontitus/loopedqwen-next`](https://github.com/jasontitus/loopedqwen-next) (`src/looped_qwen_next/loop_math.py`, `src/looped_qwen_next/mlx_sidecar.py`, `vllm_looped_qwen4_exp/modeling_looped_qwen4_exp.py`, `docs/SUSHI_QWEN4_35B.md`)
- **Base model:** `Qwen/Qwen4-35B-A3B` (`qwen4_moe` / GGUF `qwen4exp`: 40 layers = 10 × `[3 GDN + 1 QSA]`, `hc_count = 4`, `hidden_size = 2048`, `S = 4 × 2048 = 8192`, 256 routed experts + 1 shared expert, 3-gram PLE in Prelude).
- **Published author scorecard (`T=3` vs stock `T=1`, 8 suites / 681 problems, `Qwen4-35B-A3B-FP8`):**
  LiveCodeBench v6 `48.33% → 66.67%` (`+18.33 pp`), LCB Hard `18.18% → 30.30%` (`+12.12 pp`), AIME 2024 `86.67% → 93.33%` (`+6.67 pp`), AIME 2025 `86.67% → 90.00%` (`+3.33 pp`, `-13.9%` tokens), BFCL `90.00% → 93.33%` (`+3.33 pp`), zero regressions reported across the 8-suite scorecard.

### Loop Topology & Parameter Budget

Only the middle 16 layers (**Core `L12..L27`**, 4 `[3 GDN + 1 QSA]` macro-blocks) loop for `T = 2` or `T = 3` passes; **Prelude `L0..L11`** (including the PLE n-gram lookup) and **Coda `L28..L39`** run once per token.

The released `ckpt_best` checkpoint (Step 40, Open-Channel Phase A) has **zero active layer LoRA weights** (`lora_b == 0.0`, `coda_lora_layers = 0`), leaving only the 4-stream cross-pass bridges:

| Component | Tensors (`sushi/default_t3`) | Shape / Dtype | Parameters | Payload |
|---|---:|---|---:|---:|
| `HCWorkspaceEntry` norms (`norm_s`, `norm_a`) | 2 | `[4, 2048]` F32 (zero-centered `1 + w`) | 16,384 | 64 KiB |
| `HCWorkspaceEntry` projections (`entry_a_t`, `entry_b_t`) | 2 | `[16384, 128]`, `[128, 8192]` BF16 | 3,145,728 | 6.00 MiB |
| 4 × `HCCrossPassMixer` (`L15, 19, 23, 27`) norms | 4 | `[4, 2048]` F32 (zero-centered `1 + w`) | 32,768 | 128 KiB |
| 4 × `HCCrossPassMixer` projections (`mix_a_t`, `mix_b_t`) | 8 | `[8192, 128]`, `[128, 8192]` BF16 | 8,388,608 | 16.00 MiB |
| Per-pass gates (`p = 1, 2`: `gs_tanh`, `gm`, `gamma`, `one_plus_dkappa`) | 20 | `[4, 2048]` F32 | 163,840 | 640 KiB |
| **Total (`sushi/default_t3`, 36 tensors)** | **36** | — | **11,747,328** | **22.81 MiB** |

`mlx/default_t3` contains 54 tensors (23.38 MiB payload) — the same 36 tensors plus 18 redundant raw/pre-`tanh` gate tensors (`gm_tanh`, `gamma_tanh`, `one_plus_dkappa_tanh`). Verified directly on downloaded HF bundles: `max|mlx.*_tanh - sushi.*| == 0.00e+00` across all 20 gate tensors (`max|gs_tanh| = 0.03555`, `max|gm_tanh| = 0.00478`, `max|gamma_tanh| = 0.00368`).

---

## 2. Exact Forward Equations (Open-Channel `v4` & `v3`)

Let `eps = 1e-6`, `hc = 4`, `D = n_embd`, `S = hc * D`, `rms(u) = sqrt(mean_d(u^2) + eps)` per stream `c in [0, hc)`, and `rms_match(src, ref) = src * (rms(ref) / rms(src))`.

1. **Prelude (`L0..L11`):** runs once → saves `anchor = r_` (`[n, S]`).
2. **Core Pass 0 (`p = 0`, `L12..L27`):** runs untouched frozen layers with cache slot `(il, 0)` → saves `s_prev = s_0 = r_` (and `s_ref = s_0` if `LoopCD-Hidden` uses `ref="first"`).
3. **Core Extra Passes (`p = 1 .. T - 1`, `L12..L27`):**
   - **`HCWorkspaceEntry` before `L12`:**
     - `ns = (s_prev / rms(s_prev)) * (1 + norm_s)`, `na = (anchor / rms(anchor)) * (1 + norm_a)`
     - `s_hat = ns * rms(anchor)` (`s_hat_mode == "mul_ref_rms"`) or `rms_match(ns, anchor)` (`s_hat_mode == "rms_match"`)
     - `delta = ([ns | na] @ entry_a_t) @ entry_b_t`
     - `delta_eff = rms_match(delta, anchor)` if `delta_rms_match` else `delta`
     - `r_ = anchor + gs_tanh * (s_hat - anchor) + gm_eff * delta_eff` (with `gm_eff = tanh(gm)` when `delta_rms_match`)
   - **`HCCrossPassMixer` before each `lid in {15, 19, 23, 27}`:**
     - `m_src = s_prev` (`mixer_source == "core_exit"`) or pre-layer pass tap (`"layer_tap"`)
     - `u = (m_src / rms(m_src)) * (1 + norm)`, `delta = (u @ mix_a_t) @ mix_b_t`
     - `delta_eff = rms_match(delta, r_)` if `delta_rms_match` else `delta`
     - `r_ = one_plus_dkappa_eff * r_ + gamma_eff * delta_eff` (with `1 + tanh(dk)` and `tanh(gamma)` when `delta_rms_match`)
   - Frozen layer `il` runs with its **own pass-specific cache slot `(il, p)`**.
   - At `L27` exit: updates `s_prev = r_` for `p < T - 1`; on the final pass `p = T - 1`, optionally applies **`LoopCD-Hidden`**:
     `r_ = rms_match(r_ + omega * (r_ - s_ref), r_)` (per-stream or global RMS mode).
4. **Coda (`L28..L39`), Output HC, and MTP / DFlash2:** run once per token on the loop-exit residual (DFlash2 taps inside `[core_start, core_end)` fire only on the final pass `p = T - 1`).

---

## 3. `strata-poly` Implementation & Memory Budget

All changes are strictly isolated inside `engine/src/poly/` (**0 diff** in `engine/src/core`, `engine/src/program`, `engine/src/kernels`, `engine/include/strata/core`, `engine/include/strata/kernels`):

- **`engine/src/poly/qwen4_loop.hpp`:** Zero-dependency JSON + safetensors sidecar loader supporting both `mlx/default_t*` and `sushi/default_t*` bundles, folding `1 + w` norms and `tanh` gates on load, transposing `[n_in, n_out]` BF16 weights to `[n_out, n_in]` for `Engine::lin()`, and rejecting adapters with non-zero layer LoRAs.
- **`engine/src/poly/qwen4_kernels.hpp` & `engine/src/poly/qwen4.cu`:** 4 portable CUDA/HIP PDL kernels (`q4_loop_entry_prep`, `q4_loop_entry_combine`, `q4_loop_mixer_combine`, `q4_loop_cd_hidden`).
- **`engine/src/poly/qwen4.hpp` & `engine/src/poly/qwen4.cpp`:**
  - Splits mutable per-layer cache/state pointers out of `Block` into `CacheSlot` (`slots_[(il, pass)]`), giving every extra core pass isolated GDN `past`/`s`, QSA KV cache + `idx_raw_ring`/`idx_pool`/`extra_off`, BasinKV, `--kv-resident`, `--batch`, speculative snapshots, and conversation checkpoints with **0 duplicated base weights**.
  - Implements `next_layer()`, `current_pass()`, `reads_by_layer()`, `tail_by_rows()`, `carry_rows()`, `carry_at()`, `carried()`, `save_run()`, `head_key()`, `tail_key()`.
  - Temporary bridge buffers (`loop_cat_`, `loop_delta_`, `loop_lo_`, `loop_stats_`, 24,712 floats/row) alias the disjoint GDN/attention scratch arena (**0 extra scratch VRAM** since GDN uses 36,992 floats/row).
  - **VRAM delta at `T = 3` (Qwen4-35B-A3B):** `+22.81 MiB` adapter weights + `+50.25 MiB` extra GDN states (24 slots × 2.09 MiB) + `+80%` KV cache (18 QSA cache slots vs 10) + `0 B` base weight duplication.
  - **Default path (`--loop-adapter` omitted):** `loop_n_pass_ == 1`, `slots_` maps 1:1 to `blocks_`, `reads_by_layer() == true`, `carry_rows() == 0`, **byte-identical to main**.
- **CLI (`engine/src/poly/engine.hpp`, `engine.cpp`, `main.cpp`):**
  - `--loop-adapter PATH` (sidecar directory or `.safetensors`)
  - `--loop-passes N` / `--loop-depth N` (`1` = stock `T=1` control)
  - `--loopcd-hidden F` (`0..1`), `--loopcd-ref first|prev`

### Usage Example

```bash
strata-poly --model Qwen4-35B-A3B.gguf \
  --loop-adapter ./Looped-Qwen4-35B-A3B/mlx/default_t3 \
  --loop-passes 3 --tokens 1,2,3 --max-new 128
```

---

## 4. Validation Results (Windows CUDA 13.0, MSVC 19.44, RTX 4070 Laptop `sm_89`)

- **Built cleanly:** `poly_qwen4_test.exe` and `strata-poly.exe` (0 errors).
- **Passed:**
  - `ctest --test-dir build-win-cuda -R poly_qwen4_test`: all 10 Qwen4 GPU kernel + loader suites passed (`0.25s`), including `loop_kernels` (`entry_prep`, `entry_combine`, `mixer_combine`, `loop_cd_hidden` across `v3`/`v4`, `rms_match`/`mul_ref_rms`, `per_stream`/`global`, `rows=1/5`) and `loop_adapter_loader` (synthetic `mlx == sushi_compat` exact match, LoRA rejection guard, end-to-end BF16 GPU entry `max_diff = 1.19e-07` vs FP64).
  - Real HF weights parity (`STRATA_TEST_LOOP_ADAPTER_DIR` on downloaded `sliderforthewin/Looped-Qwen4-35B-A3B` `mlx/default_t3` and `sushi/default_t3`, `hc=4, D=2048, R=128`, 4 mixers, `p=1, 2`): **`entry_diff = 1.19e-07`, `mixer_diff = 1.19e-07`** on both bundles.
- **Not run:**
  - Full `strata-poly` end-to-end generation on a `Qwen4-35B-A3B` GGUF (no Qwen4 GGUF present on this 8 GB laptop).
  - AMD HIP and Apple Metal builds (HIP-portable C++ and `#if !defined(STRATA_GPU_METAL)` guards verified by inspection; not compiled on ROCm/macOS hardware here).
