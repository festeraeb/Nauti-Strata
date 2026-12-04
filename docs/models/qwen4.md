# Qwen4-35B-A3B

Back to [README.md](../../README.md)

**Qwen4-35B-A3B** (Apache 2.0) is a 35B mixture-of-experts model with 3B active parameters (40 trunk layers + 1 embedded
MTP layer, hidden size 2,048, 256 experts top-8, hybrid GDN + sparse full attention, and a PLE n-gram table). PolyStrata
runs it on **`strata-poly`**, reading Unsloth's 2-shard GGUF files directly with mmap (no `iq_pack.py` repack step)
alongside existing models without changing Flash-Next installs.

> **Status:** Setup, tokenizer, chat template, compact thinking, tool calling and server APIs are wired for `strata-poly`
> on **Windows / Linux (NVIDIA CUDA 13 & AMD HIP)**. **macOS Apple Silicon (Metal):** coming soon (not yet in Metal
> `strata-poly`). End-to-end GPU speed and memory benchmarks are **TBD** (pending hardware validation runs).

## Quick install

Run the installer with `--family qwen4` on Windows or Linux (NVIDIA CUDA 13 or AMD HIP; macOS Apple Silicon Metal is
coming soon):

```powershell
# Windows (NVIDIA CUDA or AMD HIP)
START-HERE.bat --family qwen4 --model UD-Q4_K_XL --yes --no-start
```

```bash
# Linux (NVIDIA CUDA 13 or AMD HIP)
./setup.sh --family qwen4 --model UD-Q4_K_XL --yes --no-start
```

Useful options:

- **Smaller PCs (16-24 GB RAM):** pick `--model UD-IQ2_XS`, `--model UD-Q2_K_XL` or `--model UD-Q3_K_XL`.
- **Compile locally:** pass `--build` to compile `strata-poly` from `engine/` instead of downloading a ready-made
  `strata-poly` release archive.
- **Vision (images, NVIDIA CUDA):** pass `--vision yes` (or `--vision gpu` / `--vision cpu`) to fetch Unsloth's pinned
  `mmproj-BF16.gguf` (902.8 MB, `qwen3vl_merger`). Uses the GPU encoder at 15.5 GB+ VRAM and the CPU encoder below that.
- **Speculative decoding:** embedded MTP is enabled by default on `strata-poly`; pass `--mtp off` or `--no-draft` to
  disable it (`--no-draft` in the run config). To fetch the optional DFlash2 drafter
  (`RadixArk/Qwen4-35B-A3B-Dflash2`, 790 MB), pass `--drafter dflash2` (passed via `--draft-model`).
- **Bring your own GGUF:** pass `--custom-gguf <path>` or inspect headers without downloading via
  `START-HERE.bat --inspect <file-or-folder>`.

## Quantization choices

All downloads come from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) pinned to commit
`742bc191ff171a5678cc369d5d82436612426e23` and checked by SHA-256. Each tier is a 2-shard GGUF: shard 1 holds the trunk
and embedded MTP weights, and shard 2 holds the PLE n-gram table (shared by hardlink across tiers that use the same PLE
table). `strata-poly` opens shard 1 via `--model` and maps shard 2 automatically.

| Size | Download (GB) | Routed experts (GB) | Dense weights (GB) | PLE table (GB) | Estimated RAM floor (GB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **UD-IQ2_XS** | 24.5 | 10.18 | 2.27 | 11.52 (IQ4_NL) | 16 |
| **UD-Q2_K_XL** | 27.7 | 13.27 | 2.39 | 11.52 (IQ4_NL) | 20 |
| **UD-Q3_K_XL** | 30.9 | 16.14 | 2.72 | 11.52 (IQ4_NL) | 24 |
| **UD-IQ4_XS** | 32.0 | 17.45 | 2.46 | 11.52 (IQ4_NL) | 24 |
| **UD-Q4_K_XL** (recommended for 32+ GB RAM) | 36.2 | 21.39 | 2.72 | 11.52 (IQ4_NL) | 32 |
| **UD-Q6_K_XL** | 52.2 | 26.42 | 3.10 | 21.76 (Q8_0) | 40 |
| **UD-Q8_K_XL** | 62.3 | 34.23 | 4.58 | 21.76 (Q8_0) | 48 |

Sizes above are read directly from the pinned GGUF file headers. The estimated RAM floor is a sizing guide, not a
measured peak RAM number.

Optional helper files (all pinned and SHA-256 verified):

- **Vision projector:** `mmproj-BF16.gguf` (902,822,144 bytes, `unsloth/Qwen4-35B-A3B-GGUF`).
- **Standalone MTP file:** `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (2,006,805,984 bytes, `unsloth/Qwen4-35B-A3B-GGUF`).
- **DFlash2 drafter:** `model.safetensors` (790,326,352 bytes) + `config.json` (2,072 bytes) from
  [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) commit
  `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`.

## Tokenizer, thinking and API behavior

- **Tokenizer (`tokenizer.ggml.pre = "qwen4"`):** 248,320-token tiktoken vocabulary (`ignore_merges = true`). Setup
  extracts the tokenizer straight from shard 1 with `tools/strata_tokenizer.py`. PolyStrata encodes plain spans by
  direct token-table longest match matching `Qwen/Qwen4-35B-A3B` (`tiktoken.model` / `tokenizer-compat/tokenizer.json`),
  while keeping control and special tokens (`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`,
  `</tool_call>`, `<tool_response>`, `</tool_response>`, `<|MASK|>`) protected against plain-text injection.
- **Compact thinking:** Qwen4 emits `<think>...</think>` without newline padding (and `<think></think>` when thinking is
  off). Even at non-`off` effort levels, the model may judge a task simple enough to answer directly with an empty
  `<think></think>` block before the final answer; PolyStrata parses that cleanly into `content` with no stray reasoning
  text. Tool results use the `<|im_start|>tool\n` role block.
- **Reasoning effort (`xhigh` / `high` / `low` / `off`):** supported across OpenAI Chat Completions
  (`/v1/chat/completions`), OpenAI Responses (`/v1/responses`) and Anthropic Messages (`/v1/messages`):
  - `"high"` is the default.
  - `"xhigh"` and `"low"` pass Qwen4's native reasoning effort levels (`"medium"` maps to `"high"`).
  - `"off"` / `"none"` (or `enable_thinking: false`) disables thinking (`<think></think>`).
- **`preserve_thinking`:** enabled by default in Qwen4's chat template (`preserve_thinking=true`), so multi-turn
  conversations keep prior reasoning blocks passed by the client. Pass `chat_template_kwargs: {"preserve_thinking": false}`
  to strip reasoning from turns before the last user message.
- **Official recommended sampling parameters (`Qwen/Qwen4-35B-A3B` model card):**

| Mode | `temperature` | `top_p` | `top_k` | `min_p` | `presence_penalty` | `repetition_penalty` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Thinking Mode** (`low` / `high` / `xhigh`) | `1.0` | `0.95` | `20` | `0.0` | `0.0` | `1.0` |
| **Non-thinking Mode** (`off` / `enable_thinking: false`) | `0.7` | `0.80` | `20` | `0.0` | `1.5` | `1.0` |

  PolyStrata's `MODEL_CARD_SAMPLING["qwen4exp"]` matches both sets (the engine's own defaults are `min_p=0.0`,
  `presence_penalty=0.0`, and `repetition_penalty=1.0`). **Note on MTP (`#3354`):** when MTP speculative decoding is
  active and a request omits all sampling parameters, the server keeps greedy decoding by default so MTP drafts stay
  active; pass explicit sampling parameters in the request (or in the run config's `sampling` block) to use them.
- **Tool calls:** XML `<tool_call><function=name><parameter=k>v</parameter></function></tool_call>` blocks parse cleanly
  both in streaming and non-streaming responses across all three APIs.

## Engine (`strata-poly`)

Qwen4-35B-A3B shares PolyStrata's standard `strata-poly` engine folder (`engine-poly/`) and release archives
(`strata-poly-windows-x64-{src}.zip`, `strata-poly-linux-x64-cuda13-{src}.tar.gz`, and the AMD HIP family archives
`strata-poly-*-hip-{family}-{src}.*`). macOS Apple Silicon Metal support in `strata-poly` is coming soon (the macOS
installer refuses `--family qwen4` before downloading any model files). See [docs/BACKENDS.md](../BACKENDS.md) for
`strata-poly` details.

## Measured speeds (TBD)

No hardware benchmark has been recorded yet for Qwen4-35B-A3B on `strata-poly`. Once measured, this table will list
exact hardware, quantization, prompt length, engine version and decode / prefill throughput:

| Hardware | Backend | Size | Context | Prefill (tokens/s) | Decode (tokens/s) | Peak VRAM / RAM |
| --- | --- | --- | ---: | ---: | ---: | --- |
| TBD (NVIDIA CUDA) | CUDA 13 | UD-Q4_K_XL | 32K | TBD | TBD | TBD |
| TBD (AMD HIP) | HIP | UD-Q4_K_XL | 32K | TBD | TBD | TBD |
| Coming soon (not yet in Metal `strata-poly`) | Metal | UD-Q4_K_XL | 32K | Coming soon | Coming soon | Coming soon |
