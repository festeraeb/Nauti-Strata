# BasinKV: Sparse Long-Context KV Offload (`strata-poly`)

BasinKV is an **opt-in** sparse KV-cache offload and lookahead-prefetch mode for long contexts on `strata-poly`.
It is **off by default**. Without `--basinkv`, the default engine path and `--kv-resident` are unchanged.

It keeps a small, fixed FP16 working set in VRAM (default: `2,048` tokens per full-attention layer) and stores the full
KV history in pinned system RAM (`int8` or `wht_int4`). A compact GPU block index scores all older blocks after each
step and prefetches the highest-scoring blocks asynchronously over PCIe before the next token needs them.

Supported in v1:
- **Architectures**: `qwen35moe`, `clover_moe`, `qwen4exp`, and `inkling2` (`Qwen3.6-35B-A3B`, `Qwen4-35B-A3B`, `Groot 19B-A3B`, `Ornith 1.5`, `Tiel Coder`, `Clover`, `Inkling 2 Mini`) on `strata-poly`.
- **Backends**: CUDA (validated on NVIDIA RTX 4070 Laptop 8 GB on Windows and NVIDIA RTX 4090 D 24 GB on Linux) and HIP (shared `hip_compat` code; compiled and linked cleanly under ROCm `10.2.0a20260930` and community-verified on physical AMD Radeon RX 9070 XT 16 GB `gfx1201` with `UD-IQ4_XS` `8/8` exact NIAH `8K–505K` at flat `13.69–14.28 GB` VRAM — see [community RX 9070 XT report](bench-results/2026-12-04-community-rx-9070-xt-qwen4-35b-a3b-ud-iq4-xs/README.md)). Not supported on Metal unified memory (stubbed in `engine/metal/src/poly/unported.cpp`, compiled and passed 8/8 Metal `ctest` parity checks on Apple M5 Ultra).
- **Limits**: single sequence (`--batch 0`), not combined with `--kv-resident` or `--kv` (BasinKV manages its own FP16 hot slab and quantized host tier).
- **Speculative decoding**: compatible with embedded MTP (`qwen35moe` and `qwen4exp` `blk.40`) and external DFlash2 (`qwen4exp` `--draft-model`). On `inkling2`, `--draft-model` is not yet combined with `--basinkv`.

## When to use BasinKV vs `--kv-resident`

- **Default (dense KV in VRAM)**: fastest for short contexts when VRAM comfortably holds both KV and routed experts.
- **`--kv-resident N`**: keeps exact full-history attention by streaming every cold KV row over PCIe on every decode token. Good when every single past token must be attended exactly, at the cost of linear decode slowdown with context length.
- **`--basinkv`**: keeps VRAM KV fixed (`62–122 MiB` on Qwen4-35B-A3B at 128K, `84–204 MiB` at 256K; `69–137 MiB` on Qwen3.6-35B-A3B at 128K) so routed MoE experts stay in VRAM, and keeps decode time nearly constant (`O(1)` hot window + up to `--basinkv-cap` cold blocks prefetched per step). Best for long-context retrieval, coding, and agent sessions on 8–24 GB GPUs.

## Quick start

Direct `strata-poly` CLI:

```bash
# Quality default: Quest INT8 block index + INT8 pinned host KV (2,048 hot tokens)
strata-poly --model Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf --max-context 131072 --basinkv --serve

# Lowest memory footprint (256K context): SphereIndex INT4 + WHT-INT4 pinned host KV
strata-poly --model Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf --max-context 262144 \
  --basinkv --basinkv-index sphere --basinkv-kv-quant wht_int4 --serve

# Qwen3.6-35B-A3B (128K)
strata-poly --model Qwen3.6-35B-A3B-UD-Q3_K_M.gguf --max-context 131072 --basinkv --serve

# Inkling 2 Mini (128K; local window auto-clamps to >= 65 blocks for rel_extent=1024, recommended W=3072)
strata-poly --model Inkling-2-Mini-UD-Q2_K_XL.gguf --max-context 131072 \
  --basinkv --basinkv-resident 3072 --basinkv-index sphere --basinkv-kv-quant wht_int4 --serve
```

Via `terminal/setup.py`:

```bash
python terminal/setup.py --family qwen4 --context 131072 --basinkv
python terminal/setup.py --family qwen36 --context 131072 --basinkv
python terminal/setup.py --family inkling --context 131072 --basinkv --basinkv-resident 3072 --basinkv-index sphere --basinkv-kv-quant wht_int4
```

Via run config (`strata-*.json` read by `terminal/serve/server.py`):

```json
{
  "basinkv": true,
  "basinkv_resident": 2048,
  "basinkv_cap": 8,
  "basinkv_index": "quest",
  "basinkv_kv_quant": "int8"
}
```

## CLI options

| Flag | Default | Meaning |
|---|---|---|
| `--basinkv` (alias `--kv-sparse`) | off | Enable BasinKV sparse KV offload and lookahead prefetch. |
| `--basinkv-resident N` | `2048` | Fixed GPU FP16 hot-slab size in tokens (multiple of 256, `>= 256`). Split into sink + sparse + local ring + open tail (`B = 16` tokens/block; `2048` = `4` sink + `112` sparse + `12` local). |
| `--basinkv-cap N` | `8` | Maximum cold blocks admitted from RAM per KV head per decode step (`1..64`). |
| `--basinkv-index quest\|sphere` | `quest` | GPU block summary index: `quest` (outward-rounded INT8 min/max bounds, `2*D + 8` B/block) or `sphere` (WHT-rotated INT4 centroid + `(r_rope, r_nope)` radii, `D/2 + 8` B/block). |
| `--basinkv-kv-quant int8\|wht_int4` | `int8` | Pinned host RAM KV storage: `int8` (per-token symmetric INT8) or `wht_int4` (randomized Walsh-Hadamard + symmetric INT4, ~2x smaller host RAM). |
| `--basinkv-alpha F` | `-1` (auto) | Quest Shrunk-Box radius weight in `[0, 1]`. Auto picks `0.25` for `head_dim >= 256` (partial-RoPE hybrids) and `1.0` below. |
| `--basinkv-beta F` | `0.10` | SphereIndex subspace radius weight (`>= 0`). |

## How it works

1. **Short-context parity (`pos < basinkv_resident`)**: blocks fill the FP16 NHD hot slab linearly (`slot == block`), so `attend()` and `fdec_f16()` run unmodified and produce bit-identical outputs to dense FP16 KV caches.
2. **Zero-hole sparse steady state (`pos >= basinkv_resident`)**: slots `[0, sink)` hold fixed sink blocks, `[sink, lstart)` hold per-KV-head dynamic sparse blocks, `[lstart, W - 1)` hold the local ring of `local - 1` sealed blocks, and slot `W - 1` holds the open tail block. Every row in `[0, (W - 1)*B + open_valid)` is contiguous with no holes, so `strata-poly`'s unmodified attention kernels run without an attention mask.
3. **Exact chunked prefill + priming**: prompts longer than `basinkv_resident` run exact chunked online-softmax attention over materialized host KV, and prime the sparse working set with the last prompt query so the first generated token already has top-scoring cold blocks in VRAM.
4. **Lookahead prefetch & CUDA Graphs**: after each decode step, a background stream scores all eligible cold blocks, applies 1-hop successor co-fetch (`score'[b+1] = max(score[b+1], nextafter(score[b], -inf))`), runs 1-launch Radix Top-K + LRS eviction, and gathers admitted blocks via zero-copy UVA (with automatic non-UVA staging fallback). Single-token decode (`--window 1`) stays CUDA-graph-capturable across block boundaries; speculative decoding (`--window > 1` with MTP) steps across contiguous block segments with zero-sync intra-tail rollbacks.

## Measured validation

### Qwen4-35B-A3B (`UD-IQ2_XS`, RTX 4090 D 24 GB, Linux CUDA 13.0.88)

Measured on an idle `NVIDIA GeForce RTX 4090 D` (`24 GB` VRAM, `23.7 GiB` free before runs, `62 GiB` host RAM, `--threads 24`, greedy decoding, non-thinking `<think></think>` passkey NIAH prompts, `10` trunk full-attention layers + `1` embedded MTP layer when MTP is enabled):

- **Short-context bit-identical parity (`512` tokens, `--max-context 8192`)**: **7/7 generated tokens bit-exact** (through `<|im_end|>`) between native FP16 and `--basinkv` across `--no-draft`, embedded MTP (`217.32` tok/s), and DFlash2 (`187.56` tok/s).
- **Long-context NIAH recall (`8K` to `256K`)**: **100% pass rate across all tested BasinKV runs** (`8K` 50%, `32K` 15%/50%/80%, `64K` 50%, `128K` 15%/50%, `256K` 50%, plus 128K under an 8 GB VRAM cap). Note that these NIAH answers stop at `<|im_end|>` after 7 generated tokens, so `Decode tok/s` includes single-step CUDA Graph capture amortization.

| Context (Prompt) | Mode | BasinKV GPU / RAM | Peak VRAM | Prompt tok/s | Decode tok/s | NIAH Recall |
|---|---|---:|---:|---:|---:|---|
| 8K (7.5K, 50%) | Native FP16 (`--no-draft`) | — | 13,447 MiB | 5,014.8 | 124.99 | PASS |
| 8K (7.5K, 50%) | `--kv-resident 2048` (`--no-draft`) | — | 13,329 MiB | 207.5 | 71.20 | PASS |
| 8K (7.5K, 50%) | `--basinkv` (`quest` + `int8`, `--no-draft`) | 45.3 / 81.2 MiB | 13,281 MiB | 5,320.8 | 136.35 | PASS |
| 8K (7.5K, 50%) | `--basinkv` (`sphere` + `wht_int4`, `--no-draft`) | 41.6 / 41.2 MiB | 13,307 MiB | 5,866.6 | 136.19 | PASS |
| 8K (7.5K, 50%) | `--basinkv` (`quest` + `int8`, MTP / DFlash2) | 49.9 / 89.4 MiB | 13,997–14,057 MiB | 5,560–5,581 | 127.2–127.8 | PASS (both) |
| 32K (31.5K, 50%) | Native FP16 (`--no-draft`) | — | 13,917 MiB | 5,193.9 | 129.85 | PASS |
| 32K (31.5K, 15/50/80%) | `--basinkv` (`quest` + `int8`, `--no-draft`) | 60.7 / 325.0 MiB | 13,297 MiB | 5,009–5,052 | 125.8–133.9 | PASS (3/3) |
| 32K (31.5K, 50%) | `--basinkv` (`sphere` + `wht_int4`, `--no-draft`) | 45.7 / 165.0 MiB | 13,281 MiB | 5,303.9 | 138.73 | PASS |
| 32K (31.5K, 50%) | `--basinkv` (`quest` + `int8`, MTP / DFlash2) | 66.8 / 357.5 MiB | 13,993–14,071 MiB | 4,829–4,909 | 108.7–127.0 | PASS (both) |
| 64K (63.5K, 50%) | Native FP16 (`--no-draft`) | — | 14,597 MiB | 4,865.5 | 112.33 | PASS |
| 64K (63.5K, 50%) | `--basinkv` (`quest` + `int8`, `--no-draft`) | 81.2 / 650.0 MiB | 13,319 MiB | 3,653.8 | 120.36 | PASS |
| 64K (63.5K, 50%) | `--basinkv` (`sphere` + `wht_int4`, `--no-draft`) | 51.2 / 330.0 MiB | 13,289 MiB | 3,587.2 | 93.60 | PASS |
| 64K (63.5K, 50%) | `--basinkv` (`quest` + `int8`, MTP / DFlash2) | 89.3 / 715.0 MiB | 14,019–14,095 MiB | 3,411–3,550 | 121.5–182.8 | PASS (both) |
| 128K (126K, 50%) | Native FP16 (`--no-draft`) | — | 15,987 MiB | 4,392.9 | 117.64 | PASS |
| 128K (126K, 15/50%) | `--basinkv` (`quest` + `int8`, `--no-draft`) | 122.2 / 1,300.0 MiB | 13,389 MiB | 2,449–2,482 | 121.6–122.0 | PASS (2/2) |
| 128K (126K, 50%) | `--basinkv` (`sphere` + `wht_int4`, `--no-draft`) | 62.1 / 660.0 MiB | 13,299 MiB | 2,663.2 | 133.26 | PASS |
| 128K (126K, 50%) | `--basinkv` (`quest` + `int8`, MTP / DFlash2) | 134.4 / 1,430.0 MiB | 14,135–15,005 MiB | 2,323–2,415 | 130.0–154.3 | PASS (both) |
| 256K (254K, 50%) | `--basinkv` (`quest` + `int8`, `--no-draft`) | 204.1 / 2,600.0 MiB | 13,463 MiB | 1,443.0 | 110.26 | PASS |
| 256K (254K, 50%) | `--basinkv` (`sphere` + `wht_int4`, `--no-draft`) | 84.1 / 1,320.0 MiB | 13,323 MiB | 1,603.0 | 128.44 | PASS |
| 256K (254K, 50%) | `--basinkv` (`quest` + `int8`, MTP / DFlash2) | 224.5 / 2,860.0 MiB | 14,173–14,221 MiB | 1,446–1,468 | 98.7–147.8 | PASS (both) |
| 128K (7.5 GiB cap) | Native FP16 (`--vram-reserve-mib 16384`, `--no-draft`) | — | 7,781 MiB | 3,215.0 | 46.10 | PASS |
| 128K (7.5 GiB cap) | `--basinkv` (`quest` + `int8`, `--no-draft`) | 122.2 / 1,300.0 MiB | 7,851 MiB | 1,972.5 | 72.21 | PASS |
| 128K (7.5 GiB cap) | `--basinkv` (`quest` + `int8`, embedded MTP) | 134.4 / 1,430.0 MiB | 7,853 MiB | 1,956.7 | 79.36 | PASS |

### Qwen3.6-35B-A3B (`UD-Q3_K_M`, RTX 4070 Laptop 8 GB, Windows CUDA 13.0)

> **Important scope note**: The Qwen3.6 numbers below were measured on a Windows 11 laptop (`NVIDIA GeForce RTX 4070 Laptop GPU`,
> 8 GB VRAM, 32 GB RAM, CUDA 13.0, MSVC 19.44) with `Qwen3.6-35B-A3B-UD-Q3_K_M.gguf` (15.93 GiB) for **functional
> correctness, Needle-in-a-Haystack (NIAH) recall, and 8 GB VRAM non-OOM verification** (desktop apps closed; T3 Code
> active in the background, `7,228 MiB` VRAM free before runs).

### Short-context parity (`<= 2048` tokens)

With `STRATA_GPU_EXPERTS=256 STRATA_FREEZE_EXPERTS=1 --max-context 4096 --max-new 32`:
- `--window 1 --no-draft`: **32 / 32 tokens bit-identical** across dense FP16, `--basinkv` (CUDA graphs), and `--basinkv --no-graphs`.
- `--window 4` (MTP speculative decoding): **32 / 32 tokens identical** between dense FP16 and `--basinkv`.

### Long-context NIAH recall & footprint (`Qwen3.6-35B-A3B-UD-Q3_K_M`, `--max-new 64`, default `--window 4` MTP)

Passkey needle planted in varied multi-topic technical prose well outside the `2,048`-token hot slab:

| Context | Mode | KV GPU MiB | KV Pinned RAM | Experts Hit VRAM | Decode tok/s (laptop check) | Prompt tok/s | NIAH Recall |
|---|---|---|---|---|---|---|---|
| 32K (depth 50%) | Dense FP16 | ~704 (growing) | 0 | 36.7% | 55.32 | 2,146.7 | PASS |
| 32K (depth 50%) | `--kv-resident 2048` | ~70 | ~792 | 47.0% | 23.11 | 1,728.3 | PASS |
| 32K (depth 50%) | `--basinkv` (`quest` + `int8`) | 69.6 | 402.2 | 45.6% | 68.06 | 1,686.5 | PASS |
| 32K (depth 50%) | `--basinkv` (`sphere` + `wht_int4`) | 51.0 | 204.2 | 46.3% | 70.66 | 1,754.7 | PASS |
| 64K (depth 50%) | Dense FP16 | ~1,408 (growing) | 0 | 35.2% | 45.17 | 2,053.6 | PASS |
| 64K (depth 50%) | `--kv q8_0` | ~748 (growing) | 0 | 42.6% | 43.59 | 2,057.4 | PASS |
| 64K (depth 50%) | `--kv-resident 2048` | ~70 | ~1,496 | 48.9% | 8.98 | 1,254.8 | PASS |
| 64K (depth 50%) | `--basinkv` (`quest` + `int8`) | 92.1 | 759.7 | 45.7% | 66.39 | 1,271.7 | PASS |
| 64K (depth 50%) | `--basinkv` (`sphere` + `wht_int4`) | 57.0 | 385.7 | 48.3% | 69.44 | 1,309.5 | PASS |
| 128K (depth 50%) | Dense FP16 | ~2,816 (growing) | 0 | 12.5% | 39.28 | 1,674.1 | PASS |
| 128K (depth 50%) | `--kv-resident 2048` | ~70 | ~2,904 | 49.3% | 5.89 | 820.2 | PASS |
| 128K (depth 50%) | `--basinkv` (`quest` + `int8`) | 137.2 | 1,474.7 | 50.2% | 62.24 | 840.7 | PASS |
| 128K (depth 50%) | `--basinkv` (`sphere` + `wht_int4`) | 69.1 | 748.7 | 51.3% | 56.57 | 854.5 | PASS |
| 128K (depth 50%) | `--basinkv` (`quest`, `--window 1` Graph) | 124.7 | 1,340.6 | 58.7% | 45.05 | 839.8 | PASS |
| 128K (depth 15%) | `--basinkv` (`quest` + `int8`) | 137.2 | 1,474.7 | 50.8% | 57.62 | 822.7 | PASS |

Additional 32K depth sweeps (`--basinkv`, `quest` + `int8`) also passed NIAH at 15% and 80% depths (all tested BasinKV
NIAH runs passed).

### Known quality boundaries & untested areas

- **Quality boundary**: Sparse working-set attention preserves retrieval, NIAH, and coding well on hybrid GDN + full-attention models at `2,048` hot tokens, but uniform whole-document aggregation tasks (e.g., counting every word occurrence across 200K+ tokens at `< 1%` budget) can degrade; increase `--basinkv-resident` (e.g., `4096`) or use `--kv-resident` when exact full-document aggregation is required.
- **Not yet tested on hardware**: physical AMD GPU execution under HIP (ROCm `10.2.0a20260930` compilation and link verified; Apple Metal stub compiled and passed 8/8 Metal `ctest` parity checks on M5 Ultra).

## Acknowledgements

BasinKV in `strata-poly` is a clean-room native C++/CUDA/HIP implementation informed by:
- **BasinKV** by Zellige AI (`https://github.com/zellige-ai/basinkv`, Apache-2.0)
- **OasisKV** lookahead-prefetch sparse KV architecture (Xiao, Cho, et al., arXiv:2608.08097, 2026)
