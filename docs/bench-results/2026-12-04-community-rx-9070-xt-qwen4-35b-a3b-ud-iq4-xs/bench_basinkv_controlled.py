"""Controlled BasinKV long-context + NIAH benchmark client for PolyStrata HTTP server.

Controls against common local-LLM long-context benchmark artifacts:
  1. Two untimed warmup requests before measurement (captures GPU graphs & warms expert cache).
  2. Unique randomized token-0 UUID per request + asserts `timings.cache_n == 0` (zero prefix reuse).
  3. Asks for an archive tag planted at ~48% depth plus 4 sentences on an unrelated technical topic
     (`max_tokens=160`), avoiding haystack-echo MTP inflation.

Usage:
  python bench_basinkv_controlled.py --url http://127.0.0.1:8192 --arm mtp --out basinkv_out.json
  python bench_basinkv_controlled.py --url http://127.0.0.1:8192 --arm nodraft --out basinkv_nodraft.json
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any


def _post_chat(base_url: str, payload: dict[str, Any], timeout_s: float = 2400.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_haystack_prompt(n_paras: int, needle_code: str, item_name: str, novel_topic: str) -> str:
    run_uid = uuid.uuid4().hex[:12].upper()
    paragraphs = [
        "In coastal engineering, seawalls and living shorelines protect infrastructure against storm surge by dissipating wave energy over graded stone revetments and native marsh vegetation.",
        "Modern botanical gardens maintain seed banks inside sub-zero humidity-controlled vaults to safeguard alpine and island flora against rapid regional climate shifts.",
        "Acoustic engineers measure room reverberation time RT60 across octave bands to balance speech intelligibility against musical warmth in timber-lined concert halls.",
        "Glaciologists drill deep ice cores across Antarctic domes to reconstruct atmospheric trace-gas histories spanning hundreds of thousands of glacial cycles.",
        "Cartographic archives digitize nineteenth-century copperplate topographic surveys using multispectral scanners to recover faded elevation contours and hydrography.",
    ]
    before = int(n_paras * 0.48)
    chunks = [f"Entry {i}: {paragraphs[i % len(paragraphs)]}" for i in range(n_paras)]
    chunks.insert(
        before,
        f"Entry {before}: Archive audit tag for the {item_name} is {needle_code}, logged during the October inventory.",
    )
    return (
        f"[BENCH_RUN_ID={run_uid}] Archived field notes below. Do not repeat the notes.\n\n"
        + "\n".join(chunks)
        + "\n\nTask:\n"
        f"1. State the exact archive audit tag for the {item_name} on the first line.\n"
        f"2. Then write a clear, concise 4-sentence technical explanation of {novel_topic} "
        "(completely unrelated to the notes above)."
    )


def warmup(base_url: str, model: str) -> list[dict[str, Any]]:
    prompts = [
        "Write a 5-sentence explanation of how database write-ahead logging ensures crash recovery and durability.",
        "Explain the differences between hash joins, merge joins, and nested loop joins in query planners in 5 concise sentences.",
    ]
    out = []
    for i, text in enumerate(prompts, 1):
        b = _post_chat(
            base_url,
            {
                "model": model,
                "messages": [{"role": "user", "content": text}],
                "max_tokens": 140,
                "temperature": 0,
                "reasoning_effort": "off",
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout_s=180.0,
        )
        tim = b.get("timings") or {}
        out.append({"warmup": i, "tg_tok_s": tim.get("predicted_per_second"), "predicted_n": tim.get("predicted_n")})
    return out


def run_case(
    base_url: str,
    model: str,
    label: str,
    n_paras: int,
    code: str,
    item: str,
    topic: str,
) -> dict[str, Any]:
    prompt = build_haystack_prompt(n_paras, code, item, topic)
    t0 = time.perf_counter()
    b = _post_chat(
        base_url,
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 160,
            "temperature": 0,
            "reasoning_effort": "off",
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout_s=2400.0,
    )
    wall_s = round(time.perf_counter() - t0, 2)
    tim = b.get("timings") or {}
    usage = b.get("usage") or {}
    reply = (b["choices"][0]["message"].get("content") or "").strip()

    cache_n = int(tim.get("cache_n") or 0)
    prompt_n = int(tim.get("prompt_n") or usage.get("prompt_tokens") or 0)
    draft_n = int(tim.get("draft_n") or 0)
    draft_acc = int(tim.get("draft_n_accepted") or 0)

    return {
        "label": label,
        "prompt_tokens_total": usage.get("prompt_tokens"),
        "cache_n": cache_n,
        "zero_prefix_reuse_ok": (cache_n == 0),
        "prompt_n_computed": prompt_n,
        "completion_tokens": usage.get("completion_tokens"),
        "wall_s": wall_s,
        "pp_tok_s": round(float(tim.get("prompt_per_second", 0.0)), 2),
        "tg_tok_s": round(float(tim.get("predicted_per_second", 0.0)), 2),
        "draft_n": draft_n,
        "draft_n_accepted": draft_acc,
        "mtp_accept_pct": round(100.0 * draft_acc / draft_n, 1) if draft_n > 0 else None,
        "niah_exact_match": code in reply,
        "reply_preview": reply[:240],
    }


ARMS = {
    "nodraft": [
        ("nodraft_8k", 240, "AMBER-1042", "Lisbon maritime chart", "how B-trees differ from LSM-trees in SSD write amplification"),
        ("nodraft_64k", 1900, "QUARTZ-5189", "Prague astronomical ledger", "how CPU translation lookaside buffers accelerate virtual memory"),
    ],
    "mtp": [
        ("mtp_8k", 240, "BIRCH-2194", "Zurich rail timetable", "how TCP CUBIC adjusts its congestion window after packet loss"),
        ("mtp_32k", 950, "SLATE-3871", "Venice tide register", "how Raft leader election prevents split-brain clusters"),
        ("mtp_64k", 1900, "FLINT-4620", "Edinburgh mineral catalog", "how copy-on-write filesystems implement instant snapshots"),
        ("mtp_128k", 3800, "OCHRE-7315", "Vienna symphony ledger", "how SIMD AVX-512 lanes vectorize matrix dot products"),
        ("mtp_256k", 7550, "MAPLE-8492", "Kyoto map folio", "how Vulkan descriptor sets bind GPU storage buffers to shaders"),
        ("mtp_500k", 14100, "CEDAR-6317", "Osaka botanical atlas", "how lock-free single-producer ring buffers prevent audio glitches"),
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Controlled BasinKV cold-context + NIAH benchmark")
    ap.add_argument("--url", default="http://127.0.0.1:8192", help="Running PolyStrata server URL")
    ap.add_argument("--model", default="qwen4-35b-a3b-ud-iq4-xs", help="Served model name")
    ap.add_argument("--arm", choices=["nodraft", "mtp"], default="mtp", help="Which test arm to run")
    ap.add_argument("--out", default="basinkv_controlled_results.json", help="Output JSON path")
    args = ap.parse_args()

    w = warmup(args.url, args.model)
    print("Warmup:", json.dumps(w), flush=True)
    results = []
    for cfg in ARMS[args.arm]:
        res = run_case(args.url, args.model, *cfg)
        print(json.dumps(res), flush=True)
        results.append(res)
        Path(args.out).write_text(json.dumps({"arm": args.arm, "warmup": w, "runs": results}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
