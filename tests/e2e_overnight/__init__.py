"""PolyStrata Overnight Campaign — 4-Tier E2E Test Suite (`tests/e2e_overnight`).

Opaque-box, requirement-driven verification covering F1-F18 across Windows,
Linux, and macOS in both deterministic `--mode offline` and hardware-gated
`--mode live` execution modes.
"""
from __future__ import annotations

from pathlib import Path

SUITE_VERSION = "1.0.0"

REPO_ROOT = Path(__file__).resolve().parents[2]
TERMINAL_DIR = REPO_ROOT / "terminal"
TOOLS_DIR = TERMINAL_DIR / "tools"

FEATURES: tuple[str, ...] = tuple(f"F{i}" for i in range(1, 19))

FEATURE_NAMES: dict[str, str] = {
    "F1": "Windows Bounded Pinned Pool (--lock-experts + --ram-experts-mib + --cold-lut)",
    "F2": "Runtime Host RAM Pressure Shrinkage (GlobalMemoryStatusEx + LRU conversation_cache)",
    "F3": "WDDM DXGI Local VRAM Guard & Multi-Seq KV Guard (--vram-pool, cuMemRelease)",
    "F4": "Windows P/E-Core Topology, Thread Priority & 503 Watchdog/Backpressure Fix",
    "F5": "Automated Windows Critical-Scenario Stress Suite (0 503s, 0 swap avalanche)",
    "F6": "Streaming 8K-32K Bucketed KLD / PPL / Top-1 Tool (logits_dump sparse Top-K)",
    "F7": "rsi-autotune Kernel Port (kDsSmTile=16, NVFP4/IQ3, SMEM IQ2/IQ3, sm_89)",
    "F8": "CUDA RSI, Megakernel / Graph Fusion & Quantized KV",
    "F9": "CPU Cold-Expert Engine & Dynamic Routing (tmac_avx2/512, --defer-rank, --tail-skip)",
    "F10": "Batched Speculative Decoding (--batch >= 2 + DFlash2 / DSpark / --batch-mtp / SuffixDrafter)",
    "F11": "Partial-Offload Concurrency (--batch >= 2 with card_far_ & vram_ahead)",
    "F12": "Interleaved Chunked Prefill + Decode & Foreground Preemption",
    "F13": "Shared Prefix KV & --batch > 0 kv_resident (strata_pin, PIN_CUR/PIN_LOAD)",
    "F14": "Deep Inkling 2 (12x3 LoopSpec Self-Speculation & Async Loop Pipeline)",
    "F15": "Metal Dispatch, run_icb, STRATA_SINGLE_SYNC & M5 Ultra GDN Specialization",
    "F16": "Metal INT8 Prefill, Native q8_0/q4_0/fp8 KV, GQA & mmvq_slots >= 32",
    "F17": "Vision SHM IPC & ViT Kernel Acceleration (.sve fallback, single-CB, FlashAttention)",
    "F18": "Python Server (server.py) Transport, IPC & Detokenizer",
}

TIERS: tuple[int, ...] = (1, 2, 3, 4)

DEFAULT_TOP_K = 128

KLD_BUCKETS: tuple[tuple[int, int | None, str], ...] = (
    (0, 4096, "0-4K"),
    (4096, 16384, "4-16K"),
    (16384, 32768, "16-32K"),
    (32768, None, "32K+"),
)
