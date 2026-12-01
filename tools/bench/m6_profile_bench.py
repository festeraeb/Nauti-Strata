#!/usr/bin/env python3
"""Baseline and A/B profiler for PolyStrata server transport, prompt/output pipelines, and vision IPC/ViT.

Measures genuine repository code paths across four server axes and vision encode/IPC/ingestion:
  1. http_roundtrip:       serve(Service(MockEngine(...))) HTTP/1.0 GET /health & POST /v1/chat/completions
  2. prompt_pipeline:      Service.render_prompt + PromptEncoder.encode + Service.encode_prompt
  3. token_ipc:            CSV token formatting (server.py), OS pipe roundtrip, and C++ parse_ids (main.cpp)
  4. output_pipeline_gil:  Detokenizer + OutputParser + StopMatcher + ToolMarkupHold + SSE JSON (1 vs 4 threads)
  5. vision:               strata-vision ENC -> .sve, Vision.normalize + write_temporary concat, strata-poly GENI/--images
"""
from __future__ import annotations

import argparse
import array
import hashlib
import http.client
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("PYTHONUTF8", "1")
sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[2]
TERMINAL_DIR = REPO_ROOT / "terminal"
TOOLS_DIR = TERMINAL_DIR / "tools"
for _p in (str(TERMINAL_DIR), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from serve.frontend import ChatTemplate, InklingOutputParser, OutputParser, mark_think_literals, unmark_think_literals  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, Vision, _fast_stream, load_tokenizer, serve  # noqa: E402
from serve.server_parts.base import write_temporary  # noqa: E402
from serve.server_parts.core import Detokenizer, StopMatcher, ToolMarkupHold  # noqa: E402
from strata_tokenizer import PromptEncoder  # noqa: E402


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _stats_ms(values_ms: list[float]) -> dict:
    if not values_ms:
        return {"count": 0, "min_ms": 0.0, "median_ms": 0.0, "mean_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0}
    return {
        "count": len(values_ms),
        "min_ms": round(min(values_ms), 3),
        "median_ms": round(statistics.median(values_ms), 3),
        "mean_ms": round(statistics.fmean(values_ms), 3),
        "p95_ms": round(_pct(values_ms, 95.0), 3),
        "p99_ms": round(_pct(values_ms, 99.0), 3),
        "max_ms": round(max(values_ms), 3),
    }


def _resolve_tokenizer_and_template(tokenizer_dir: str | None) -> tuple[object, ChatTemplate, str]:
    tpl_path = TERMINAL_DIR / "serve" / "chat_template.jinja"
    if tokenizer_dir is not None:
        if tokenizer_dir.strip().lower() in ("byte", "bytetokenizer"):
            return ByteTokenizer(), ChatTemplate(tpl_path), "ByteTokenizer"
        cand = Path(tokenizer_dir)
        has_vocab = (cand / "vocab.json").exists() or (cand / "tokenizer.json").exists()
        if not cand.is_dir() or not has_vocab or not (cand / "chat_template.jinja").exists():
            raise FileNotFoundError(f"Explicit --tokenizer-dir not found: {tokenizer_dir}")
        tok = load_tokenizer(cand)
        if tok is None:
            raise FileNotFoundError(f"Explicit --tokenizer-dir not found: {tokenizer_dir}")
        return tok, ChatTemplate(cand / "chat_template.jinja"), str(cand)

    packs_root = Path(os.environ["STRATA_PACKS_DIR"]) if os.environ.get("STRATA_PACKS_DIR") else (REPO_ROOT / "packs")
    candidates = [
        packs_root / "qwen36-ud-q3_k_m" / "tokenizer",
        REPO_ROOT / "terminal" / "packs" / "qwen36-ud-q3_k_m" / "tokenizer",
    ]
    for cand in candidates:
        if (cand / "vocab.json").exists() and (cand / "chat_template.jinja").exists():
            tok = load_tokenizer(cand)
            tpl = ChatTemplate(cand / "chat_template.jinja")
            if tok is not None:
                return tok, tpl, str(cand)
    return ByteTokenizer(), ChatTemplate(tpl_path), "ByteTokenizer"


def _sample_tools() -> list[dict]:
    return [
        {
            "name": "read_file",
            "description": "Read file contents from workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to file"},
                    "start_line": {"type": "integer", "description": "Optional start line"},
                },
                "required": ["path"],
            },
        },
        {
            "name": "run_tests",
            "description": "Execute test target.",
            "parameters": {
                "type": "object",
                "properties": {"suite": {"type": "string"}},
                "required": ["suite"],
            },
        },
    ]


# ------------------------------------------------------------------ Axis 1: HTTP Roundtrip
def bench_http_roundtrip(tok, tpl: ChatTemplate) -> dict:
    eng = MockEngine(tok, "ok", max_context=32768)
    svc = Service(eng, tok, tpl)
    httpd = serve(svc, host="127.0.0.1", port=0)
    port = httpd.server_address[1]

    def do_health_conn(conn: http.client.HTTPConnection) -> tuple[float, int, str, int]:
        t0 = time.perf_counter()
        conn.request("GET", "/health")
        resp = conn.getresponse()
        _ = resp.read()
        conn_hdr = (resp.getheader("Connection") or "").lower()
        return (time.perf_counter() - t0) * 1000.0, resp.status, conn_hdr, resp.version

    def do_health_once() -> tuple[float, int, str, int]:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            return do_health_conn(conn)
        finally:
            conn.close()

    def do_chat_conn(conn: http.client.HTTPConnection, stream: bool) -> tuple[float, float, int]:
        payload = json.dumps({
            "model": svc.model,
            "messages": [{"role": "user", "content": "Reply with one word: ok."}],
            "max_tokens": 16,
            "stream": stream,
        }).encode("utf-8")
        headers = {"Content-Type": "application/json", "Content-Length": str(len(payload))}
        t0 = time.perf_counter()
        ttft_ms = 0.0
        conn.request("POST", "/v1/chat/completions", body=payload, headers=headers)
        resp = conn.getresponse()
        if not stream:
            _ = resp.read()
            ttft_ms = (time.perf_counter() - t0) * 1000.0
        else:
            raw = resp.read()
            ttft_ms = (time.perf_counter() - t0) * 1000.0
            if b"data: [DONE]" not in raw:
                raise RuntimeError(f"missing [DONE] in SSE response: {raw[:200]!r}")
        total_ms = (time.perf_counter() - t0) * 1000.0
        return total_ms, ttft_ms or total_ms, resp.status

    def do_chat_once(stream: bool) -> tuple[float, float, int]:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            return do_chat_conn(conn, stream)
        finally:
            conn.close()

    try:
        # Warmup
        for _ in range(5):
            do_health_once()
        do_chat_once(False)
        do_chat_once(True)

        # 1) GET /health 100 sequential (new TCP per req, legacy comparison)
        h_seq_ms: list[float] = []
        conn_hdrs: set[str] = set()
        http_vers: set[int] = set()
        t0 = time.perf_counter()
        for _ in range(100):
            ms, st, ch, ver = do_health_once()
            if st != 200:
                raise RuntimeError(f"GET /health returned {st}")
            h_seq_ms.append(ms)
            http_vers.add(ver)
            if ch:
                conn_hdrs.add(ch)
        h_seq_wall = time.perf_counter() - t0

        # 1b) GET /health 100 sequential over 1 HTTP/1.1 Keep-Alive connection
        ka_h_seq_ms: list[float] = []
        ka_conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            do_health_conn(ka_conn)
            t0 = time.perf_counter()
            for _ in range(100):
                ms, st, _, _ = do_health_conn(ka_conn)
                if st != 200:
                    raise RuntimeError(f"keepalive GET /health returned {st}")
                ka_h_seq_ms.append(ms)
            ka_h_seq_wall = time.perf_counter() - t0
        finally:
            ka_conn.close()

        # 2) GET /health 4 threads x 50 (new TCP per req + keepalive)
        h_conc_ms: list[float] = []
        ka_h_conc_ms: list[float] = []
        errs: list[str] = []
        lock = threading.Lock()

        def worker(keepalive: bool, sink: list[float]):
            local_ms = []
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=30) if keepalive else None
            try:
                if c is not None:
                    do_health_conn(c)
                for _ in range(50):
                    ms, st, _, _ = do_health_conn(c) if c is not None else do_health_once()
                    if st != 200:
                        raise RuntimeError(f"GET /health returned {st}")
                    local_ms.append(ms)
            except Exception as exc:  # noqa: BLE001
                with lock:
                    errs.append(repr(exc))
            finally:
                if c is not None:
                    c.close()
            with lock:
                sink.extend(local_ms)

        threads = [threading.Thread(target=worker, args=(False, h_conc_ms)) for _ in range(4)]
        t0 = time.perf_counter()
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        h_conc_wall = time.perf_counter() - t0
        if errs:
            raise RuntimeError(f"health_4_conc errors: {errs}")

        threads = [threading.Thread(target=worker, args=(True, ka_h_conc_ms)) for _ in range(4)]
        t0 = time.perf_counter()
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        ka_h_conc_wall = time.perf_counter() - t0
        if errs:
            raise RuntimeError(f"keepalive_health_4_conc errors: {errs}")

        # 3) POST /v1/chat/completions non-stream 50 seq (new TCP & keepalive)
        ns_ms: list[float] = []
        t0 = time.perf_counter()
        for _ in range(50):
            ms, _, st = do_chat_once(False)
            if st != 200:
                raise RuntimeError(f"non-stream chat returned {st}")
            ns_ms.append(ms)
        ns_wall = time.perf_counter() - t0

        ka_ns_ms: list[float] = []
        ka_chat = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            do_chat_conn(ka_chat, False)
            t0 = time.perf_counter()
            for _ in range(50):
                ms, _, st = do_chat_conn(ka_chat, False)
                if st != 200:
                    raise RuntimeError(f"keepalive non-stream chat returned {st}")
                ka_ns_ms.append(ms)
            ka_ns_wall = time.perf_counter() - t0

            # 4b) keepalive stream chunked SSE 50 seq
            ka_st_tot_ms: list[float] = []
            ka_st_ttft_ms: list[float] = []
            do_chat_conn(ka_chat, True)
            t0 = time.perf_counter()
            for _ in range(50):
                ms, ttft, st = do_chat_conn(ka_chat, True)
                if st != 200:
                    raise RuntimeError(f"keepalive stream chat returned {st}")
                ka_st_tot_ms.append(ms)
                ka_st_ttft_ms.append(ttft)
            ka_st_wall = time.perf_counter() - t0
        finally:
            ka_chat.close()

        # 4) POST /v1/chat/completions stream=True 1-tok 50 seq (new TCP)
        st_tot_ms: list[float] = []
        st_ttft_ms: list[float] = []
        t0 = time.perf_counter()
        for _ in range(50):
            ms, ttft, st = do_chat_once(True)
            if st != 200:
                raise RuntimeError(f"stream chat returned {st}")
            st_tot_ms.append(ms)
            st_ttft_ms.append(ttft)
        st_wall = time.perf_counter() - t0

        return {
            "protocol_version": "HTTP/1.1" if 11 in http_vers else "HTTP/1.0",
            "connection_headers_observed": sorted(conn_hdrs),
            "health_100_seq": {
                "requests": 100,
                "tcp_connections": 100,
                "wall_ms": round(h_seq_wall * 1000.0, 2),
                "req_per_s": round(100.0 / h_seq_wall, 1),
                **_stats_ms(h_seq_ms),
            },
            "keepalive_health_100_seq": {
                "requests": 100,
                "tcp_connections": 1,
                "wall_ms": round(ka_h_seq_wall * 1000.0, 2),
                "req_per_s": round(100.0 / ka_h_seq_wall, 1),
                **_stats_ms(ka_h_seq_ms),
            },
            "health_4_conc": {
                "threads": 4,
                "requests": 200,
                "tcp_connections": 200,
                "wall_ms": round(h_conc_wall * 1000.0, 2),
                "req_per_s": round(200.0 / h_conc_wall, 1),
                **_stats_ms(h_conc_ms),
            },
            "keepalive_health_4_conc": {
                "threads": 4,
                "requests": 200,
                "tcp_connections": 4,
                "wall_ms": round(ka_h_conc_wall * 1000.0, 2),
                "req_per_s": round(200.0 / ka_h_conc_wall, 1),
                **_stats_ms(ka_h_conc_ms),
            },
            "chat_nonstream_seq": {
                "requests": 50,
                "tcp_connections": 50,
                "wall_ms": round(ns_wall * 1000.0, 2),
                "req_per_s": round(50.0 / ns_wall, 1),
                **_stats_ms(ns_ms),
            },
            "keepalive_chat_nonstream_seq": {
                "requests": 50,
                "tcp_connections": 1,
                "wall_ms": round(ka_ns_wall * 1000.0, 2),
                "req_per_s": round(50.0 / ka_ns_wall, 1),
                **_stats_ms(ka_ns_ms),
            },
            "chat_stream_1tok": {
                "requests": 50,
                "tcp_connections": 50,
                "wall_ms": round(st_wall * 1000.0, 2),
                "req_per_s": round(50.0 / st_wall, 1),
                "total": _stats_ms(st_tot_ms),
                "ttft": _stats_ms(st_ttft_ms),
            },
            "keepalive_chat_stream_1tok": {
                "requests": 50,
                "tcp_connections": 1,
                "wall_ms": round(ka_st_wall * 1000.0, 2),
                "req_per_s": round(50.0 / ka_st_wall, 1),
                "total": _stats_ms(ka_st_tot_ms),
                "ttft": _stats_ms(ka_st_ttft_ms),
            },
        }
    finally:
        httpd.shutdown()
        httpd.server_close()


# ------------------------------------------------------------------ Axis 2: Prompt Pipeline
def _build_varied_block(seed: int, words_count: int) -> str:
    rng = random.Random(seed)
    vocab = [
        "def", "compute_attention", "stride", "buffer", "matrix", "kernel", "offset", "scheduler",
        "kv_cache", "token_id", "latency", "throughput", "dispatch", "pipeline", "prefix", "template",
        "quantize", "block_size", "thread", "mutex", "return", "assert", "struct", "float32",
        "cudaStream_t", "memcpy", "hash_fnv1a", "embedding", "layer_norm", "softmax", "residual", "softmax_scale",
    ]
    lines = []
    for line_no in range(max(1, words_count // 12)):
        parts = [rng.choice(vocab) for _ in range(10)]
        lines.append(f"line_{seed}_{line_no}: " + " ".join(parts) + f" = {rng.randint(1, 9999)};")
    return "\n".join(lines)


def _make_conversation_targeting_tokens(svc: Service, tools: list[dict], target_tokens: int, turns: int) -> list[dict]:
    msgs = [{"role": "system", "content": "You are a precise systems engineering assistant."}]
    # Iteratively calibrate words per turn against the real tokenizer.
    words_per_turn = max(8, target_tokens // max(1, turns * 2))
    for _attempt in range(6):
        trial = list(msgs)
        for t in range(turns):
            trial.append({"role": "user", "content": f"Turn {t} question:\n" + _build_varied_block(t * 17 + 1, words_per_turn)})
            if t < turns - 1:
                trial.append({"role": "assistant", "content": f"Turn {t} analysis:\n" + _build_varied_block(t * 17 + 2, words_per_turn)})
        n_tok = len(svc.encode_prompt(trial, tools, {}, store=False))
        if abs(n_tok - target_tokens) <= max(64, int(target_tokens * 0.12)):
            return trial
        scale = target_tokens / max(1, n_tok)
        words_per_turn = max(4, int(words_per_turn * scale))
        msgs = [{"role": "system", "content": "You are a precise systems engineering assistant."}]
    return trial


def bench_prompt_pipeline(tok, tpl: ChatTemplate, iters: int, warmup: int) -> dict:
    tools = _sample_tools()
    eng = MockEngine(tok, "ok", max_context=131072)
    builder_svc = Service(eng, tok, tpl)

    short_msgs = [{"role": "user", "content": "Explain why prefix caching reduces prompt tokenization latency across multi-turn chats."}]
    med_msgs = _make_conversation_targeting_tokens(builder_svc, tools, 1000, turns=1)
    multi20_msgs = _make_conversation_targeting_tokens(builder_svc, tools, 4000, turns=20)
    multi21_msgs = list(multi20_msgs) + [
        {"role": "assistant", "content": "Here is the summary of turn 19."},
        {"role": "user", "content": "Now optimize the inner loop and verify the invariant on edge cases."},
    ]
    long32k_msgs = _make_conversation_targeting_tokens(builder_svc, tools, 32000, turns=12)
    long32k_next_msgs = list(long32k_msgs) + [
        {"role": "assistant", "content": "Verified all 12 previous sections and cache alignment."},
        {"role": "user", "content": "Proceed to step 13 and check memory overhead."},
    ]

    def measure_cold(label: str, msgs: list[dict], run_iters: int) -> dict:
        render_ms_list, enc_ms_list, total_ms_list = [], [], []
        n_tok = 0
        for it in range(warmup + run_iters):
            svc = Service(eng, tok, tpl)
            t0 = time.perf_counter()
            marked, marked_tools, changed = mark_think_literals(msgs, tools, svc.literals)
            prompt = svc.render_prompt(marked, marked_tools, {})
            plain = ()
            if changed:
                prompt, plain = unmark_think_literals(prompt, svc.literals)
            t1 = time.perf_counter()
            ids = svc.prompts.encode(prompt, plain, store=True) if svc.prompts is not None else svc.tok.encode(prompt, parse_special=True, plain=plain)
            t2 = time.perf_counter()

            svc2 = Service(eng, tok, tpl)
            t3 = time.perf_counter()
            ids2 = svc2.encode_prompt(msgs, tools, {}, store=True)
            t4 = time.perf_counter()

            if len(ids) != len(ids2):
                raise RuntimeError(f"{label}: mismatch {len(ids)} vs {len(ids2)}")
            n_tok = len(ids2)
            if it >= warmup:
                render_ms_list.append((t1 - t0) * 1000.0)
                enc_ms_list.append((t2 - t1) * 1000.0)
                total_ms_list.append((t4 - t3) * 1000.0)
        med_tot = statistics.median(total_ms_list)
        return {
            "mode": "cold",
            "tokens": n_tok,
            "last_reused_chars": 0,
            "render_prompt_ms": _stats_ms(render_ms_list),
            "prompt_encoder_ms": _stats_ms(enc_ms_list),
            "total_encode_prompt_ms": _stats_ms(total_ms_list),
            "tok_per_s": round(n_tok / (med_tot / 1000.0), 1) if med_tot > 0 else 0.0,
        }

    def measure_incremental(label: str, base_msgs: list[dict], next_msgs: list[dict], run_iters: int) -> dict:
        render_ms_list, enc_ms_list, total_ms_list = [], [], []
        n_tok = 0
        reused_chars = 0
        for it in range(warmup + run_iters):
            svc_a = Service(eng, tok, tpl)
            _ = svc_a.encode_prompt(base_msgs, tools, {}, store=True)
            t0 = time.perf_counter()
            marked, marked_tools, changed = mark_think_literals(next_msgs, tools, svc_a.literals)
            prompt = svc_a.render_prompt(marked, marked_tools, {})
            plain = ()
            if changed:
                prompt, plain = unmark_think_literals(prompt, svc_a.literals)
            t1 = time.perf_counter()
            ids = svc_a.prompts.encode(prompt, plain, store=True) if svc_a.prompts is not None else svc_a.tok.encode(prompt, parse_special=True, plain=plain)
            t2 = time.perf_counter()
            reused_chars = getattr(svc_a.prompts, "last_reused", 0) if svc_a.prompts is not None else 0

            svc_b = Service(eng, tok, tpl)
            _ = svc_b.encode_prompt(base_msgs, tools, {}, store=True)
            t3 = time.perf_counter()
            ids2 = svc_b.encode_prompt(next_msgs, tools, {}, store=True)
            t4 = time.perf_counter()

            if len(ids) != len(ids2):
                raise RuntimeError(f"{label}: mismatch {len(ids)} vs {len(ids2)}")
            n_tok = len(ids2)
            if it >= warmup:
                render_ms_list.append((t1 - t0) * 1000.0)
                enc_ms_list.append((t2 - t1) * 1000.0)
                total_ms_list.append((t4 - t3) * 1000.0)
        med_tot = statistics.median(total_ms_list)
        return {
            "mode": "incremental_+1_turn",
            "tokens": n_tok,
            "last_reused_chars": reused_chars,
            "render_prompt_ms": _stats_ms(render_ms_list),
            "prompt_encoder_ms": _stats_ms(enc_ms_list),
            "total_encode_prompt_ms": _stats_ms(total_ms_list),
            "tok_per_s": round(n_tok / (med_tot / 1000.0), 1) if med_tot > 0 else 0.0,
        }

    return {
        "short_50_cold": measure_cold("short_50", short_msgs, iters),
        "medium_1k_cold": measure_cold("medium_1k", med_msgs, iters),
        "multiturn_4k_20t_cold": measure_cold("multiturn_4k_cold", multi20_msgs, iters),
        "multiturn_4k_20t_inc": measure_incremental("multiturn_4k_inc", multi20_msgs, multi21_msgs, iters),
        "long_32k_cold": measure_cold("long_32k_cold", long32k_msgs, max(2, min(iters, 3))),
        "long_32k_inc": measure_incremental("long_32k_inc", long32k_msgs, long32k_next_msgs, max(2, min(iters, 3))),
    }


# ------------------------------------------------------------------ Axis 3: Token IPC
_CPP_PARSE_PROBE = r"""
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

static bool parse_ids(const char* s, std::vector<int32_t>& out) {
    out.clear();
    while (*s == ' ') ++s;
    while (*s != '\0') {
        char* end = nullptr;
        const long long v = std::strtoll(s, &end, 10);
        if (end == s || v < 0 || v > INT32_MAX) return false;
        out.push_back((int32_t) v);
        s = end;
        while (*s == ' ') ++s;
        if (*s == ',') ++s;
        else if (*s != '\0') return false;
    }
    return !out.empty();
}

static bool read_line_fp(FILE* fp, std::string& out) {
    out.clear();
    char buf[4096];
    while (std::fgets(buf, sizeof(buf), fp)) {
        size_t len = std::strlen(buf);
        if (len > 0 && buf[len - 1] == '\n') {
            --len;
            if (len > 0 && buf[len - 1] == '\r') --len;
            out.append(buf, len);
            return true;
        }
        out.append(buf, len);
    }
    return !out.empty();
}

int main() {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    std::string line;
    std::vector<int32_t> ids;
    while (read_line_fp(stdin, line)) {
        if (line == "QUIT") break;
        const char* p = line.c_str();
        const char* bin_p = std::strstr(p, "bin=");
        if (bin_p && (bin_p == p || bin_p[-1] == ' ')) {
            char* end = nullptr;
            const long long n = std::strtoll(bin_p + 4, &end, 10);
            if (end == bin_p + 4 || (*end != '\0' && *end != ' ') || n <= 0 || n > (1 << 24)) {
                std::printf("ERR bad_bin\n");
                std::fflush(stdout);
                continue;
            }
            auto t0 = std::chrono::steady_clock::now();
            ids.resize((size_t) n);
            size_t got = std::fread(ids.data(), sizeof(int32_t), (size_t) n, stdin);
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::printf("%s %zu %.3f\n", got == (size_t) n ? "OK" : "ERR", got, ms);
            std::fflush(stdout);
            continue;
        }
        while (*p && *p != ' ') ++p;
        while (*p == ' ') ++p;
        while (*p && *p != ' ') ++p;
        auto t0 = std::chrono::steady_clock::now();
        bool ok = parse_ids(p, ids);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("%s %zu %.3f\n", ok ? "OK" : "ERR", ids.size(), ms);
        std::fflush(stdout);
    }
    return 0;
}
"""


def _find_vcvars64() -> str | None:
    if os.name != "nt":
        return None
    for root in (
        os.environ.get("ProgramFiles", "C:/Program Files"),
        os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)"),
    ):
        for ver in ("18", "17", "2022", "2019"):
            for ed in ("Community", "Professional", "Enterprise", "BuildTools"):
                cand = Path(root) / "Microsoft Visual Studio" / ver / ed / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
                if cand.exists():
                    return str(cand)
    vswhere = Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)")) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if vswhere.exists():
        try:
            inst = subprocess.check_output(
                [
                    str(vswhere),
                    "-latest",
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                ],
                text=True,
                timeout=10,
            ).strip()
            if inst:
                cand = Path(inst.splitlines()[0].strip()) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
                if cand.exists():
                    return str(cand)
        except Exception:  # noqa: BLE001
            pass
    return None


def _build_cpp_parse_probe(tmp_dir: Path) -> Path | None:
    src = tmp_dir / "parse_ids_probe.cpp"
    src.write_text(_CPP_PARSE_PROBE, encoding="utf-8")
    exe = tmp_dir / ("parse_ids_probe.exe" if os.name == "nt" else "parse_ids_probe")
    if shutil.which("cl"):
        r = subprocess.run(["cl", "/nologo", "/O2", "/EHsc", "/std:c++17", str(src), f"/Fe:{exe}"], cwd=str(tmp_dir), capture_output=True, text=True)
        return exe if r.returncode == 0 and exe.exists() else None
    vcvars = _find_vcvars64()
    if vcvars:
        bat_path = tmp_dir / "build_probe.bat"
        bat_path.write_text(
            f'@echo off\r\ncall "{vcvars}" >nul\r\nif errorlevel 1 exit /b %errorlevel%\r\ncl /nologo /O2 /EHsc /std:c++17 "{src}" /Fe:"{exe}"\r\n',
            encoding="utf-8",
        )
        r = subprocess.run(["cmd", "/c", str(bat_path)], cwd=str(tmp_dir), capture_output=True, text=True)
        return exe if r.returncode == 0 and exe.exists() else None
    for cxx in ("clang++", "g++"):
        if shutil.which(cxx):
            r = subprocess.run([cxx, "-O3", "-std=c++17", str(src), "-o", str(exe)], capture_output=True, text=True)
            return exe if r.returncode == 0 and exe.exists() else None
    return None


def bench_token_ipc(iters: int, warmup: int, enable_cpp_parse: bool) -> dict:
    rng = random.Random(42)
    lengths = (4096, 32768, 100000)
    results = {}

    tmp_dir = Path(tempfile.mkdtemp(prefix="m6_ipc_probe_"))
    py_reader_code = (
        "import sys\n"
        "while True:\n"
        "    line = sys.stdin.buffer.readline()\n"
        "    if not line or line == b'QUIT\\n': break\n"
        "    if b' bin=' in line:\n"
        "        n = int(line.strip().split()[-1][4:])\n"
        "        raw = sys.stdin.buffer.read(n * 4)\n"
        "        sys.stdout.buffer.write(f'OK {len(line) + len(raw)}\\n'.encode())\n"
        "    else:\n"
        "        sys.stdout.buffer.write(f'OK {len(line)}\\n'.encode())\n"
        "    sys.stdout.buffer.flush()\n"
    )
    py_proc = subprocess.Popen(
        [sys.executable, "-u", "-c", py_reader_code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    cpp_exe = _build_cpp_parse_probe(tmp_dir) if enable_cpp_parse else None
    cpp_proc = None
    if cpp_exe is not None:
        cpp_proc = subprocess.Popen(
            [str(cpp_exe)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )

    try:
        for n in lengths:
            ids = [rng.randint(0, 151935) for _ in range(n)]
            fmt_ms, pipe_ms, cpp_total_ms, cpp_parse_ms = [], [], [], []
            bin_fmt_ms, bin_pipe_ms, bin_cpp_total_ms, bin_cpp_read_ms = [], [], [], []
            payload_bytes = 0
            bin_payload_bytes = 0
            for it in range(warmup + iters):
                # CSV path
                t0 = time.perf_counter()
                payload = f"GEN 128 {','.join(str(int(t)) for t in ids)}\n".encode("utf-8")
                t1 = time.perf_counter()
                payload_bytes = len(payload)

                p0 = time.perf_counter()
                assert py_proc.stdin and py_proc.stdout
                py_proc.stdin.write(payload)
                py_proc.stdin.flush()
                ack = py_proc.stdout.readline()
                p1 = time.perf_counter()
                if not ack.startswith(b"OK "):
                    raise RuntimeError(f"pipe ack failed: {ack!r}")

                if cpp_proc is not None:
                    assert cpp_proc.stdin and cpp_proc.stdout
                    c0 = time.perf_counter()
                    cpp_proc.stdin.write(payload)
                    cpp_proc.stdin.flush()
                    c_ack = cpp_proc.stdout.readline().decode("ascii").strip().split()
                    c1 = time.perf_counter()
                    if not c_ack or c_ack[0] != "OK" or int(c_ack[1]) != n:
                        raise RuntimeError(f"cpp parse_ids ack failed: {c_ack}")
                    c_parse = float(c_ack[2])

                # Binary IPC path (bin_tok=1)
                bt0 = time.perf_counter()
                arr = array.array("i", ids)
                if sys.byteorder != "little":
                    arr.byteswap()
                bhead = f"GEN 128 bin={n}\n".encode("ascii")
                bpayload = bhead + arr.tobytes()
                bt1 = time.perf_counter()
                bin_payload_bytes = len(bpayload)

                bp0 = time.perf_counter()
                py_proc.stdin.write(bpayload)
                py_proc.stdin.flush()
                back = py_proc.stdout.readline()
                bp1 = time.perf_counter()
                if not back.startswith(b"OK "):
                    raise RuntimeError(f"bin pipe ack failed: {back!r}")

                if cpp_proc is not None:
                    assert cpp_proc.stdin and cpp_proc.stdout
                    bc0 = time.perf_counter()
                    cpp_proc.stdin.write(bpayload)
                    cpp_proc.stdin.flush()
                    bc_ack = cpp_proc.stdout.readline().decode("ascii").strip().split()
                    bc1 = time.perf_counter()
                    if not bc_ack or bc_ack[0] != "OK" or int(bc_ack[1]) != n:
                        raise RuntimeError(f"cpp bin ack failed: {bc_ack}")
                    bc_read = float(bc_ack[2])

                if it >= warmup:
                    fmt_ms.append((t1 - t0) * 1000.0)
                    pipe_ms.append((p1 - p0) * 1000.0)
                    bin_fmt_ms.append((bt1 - bt0) * 1000.0)
                    bin_pipe_ms.append((bp1 - bp0) * 1000.0)
                    if cpp_proc is not None:
                        cpp_total_ms.append((c1 - c0) * 1000.0)
                        cpp_parse_ms.append(c_parse)
                        bin_cpp_total_ms.append((bc1 - bc0) * 1000.0)
                        bin_cpp_read_ms.append(bc_read)

            med_fmt = statistics.median(fmt_ms)
            med_pipe = statistics.median(pipe_ms)
            med_bfmt = statistics.median(bin_fmt_ms)
            med_bpipe = statistics.median(bin_pipe_ms)
            entry = {
                "tokens": n,
                "payload_bytes": payload_bytes,
                "bytes_per_token": round(payload_bytes / n, 2),
                "python_format_ms": _stats_ms(fmt_ms),
                "python_format_mb_s": round((payload_bytes / 1e6) / (med_fmt / 1000.0), 1) if med_fmt > 0 else 0.0,
                "pipe_roundtrip_ms": _stats_ms(pipe_ms),
                "pipe_roundtrip_mb_s": round((payload_bytes / 1e6) / (med_pipe / 1000.0), 1) if med_pipe > 0 else 0.0,
                "bin_payload_bytes": bin_payload_bytes,
                "bin_bytes_per_token": round(bin_payload_bytes / n, 2),
                "bin_python_format_ms": _stats_ms(bin_fmt_ms),
                "bin_python_format_mb_s": round((bin_payload_bytes / 1e6) / (med_bfmt / 1000.0), 1) if med_bfmt > 0 else 0.0,
                "bin_pipe_roundtrip_ms": _stats_ms(bin_pipe_ms),
                "bin_pipe_roundtrip_mb_s": round((bin_payload_bytes / 1e6) / (med_bpipe / 1000.0), 1) if med_bpipe > 0 else 0.0,
            }
            if cpp_proc is not None:
                med_parse = statistics.median(cpp_parse_ms)
                med_bread = statistics.median(bin_cpp_read_ms)
                entry["cpp_parse_ids_ms"] = _stats_ms(cpp_parse_ms)
                entry["cpp_parse_ids_mb_s"] = round((payload_bytes / 1e6) / (med_parse / 1000.0), 1) if med_parse > 0 else 0.0
                entry["cpp_pipe_plus_parse_ms"] = _stats_ms(cpp_total_ms)
                entry["bin_cpp_read_ms"] = _stats_ms(bin_cpp_read_ms)
                entry["bin_cpp_read_mb_s"] = round((bin_payload_bytes / 1e6) / (med_bread / 1000.0), 1) if med_bread > 0 else 0.0
                entry["bin_cpp_pipe_plus_read_ms"] = _stats_ms(bin_cpp_total_ms)
            else:
                entry["cpp_parse_ids_ms"] = "skipped"
            results[f"tokens_{n}"] = entry
    finally:
        for p, qmsg in ((py_proc, b"QUIT\n"), (cpp_proc, b"QUIT\n")):
            if p is not None:
                try:
                    if p.stdin:
                        p.stdin.write(qmsg)
                        p.stdin.flush()
                    p.wait(timeout=5)
                except Exception:  # noqa: BLE001
                    p.kill()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {"cpp_probe_compiled": cpp_exe is not None, "lengths": results}


# ------------------------------------------------------------------ Axis 4: Output Pipeline & GIL
def _build_output_token_sequence(tok, min_tokens: int = 2048) -> list[int]:
    sample_block = (
        "<think>\nLet us inspect the tokenizer pipeline, HTTP transport, and tool call parsing step by step. "
        "We need to verify UTF-8 byte boundary handling across multi-byte symbols like -> and CJK 测试字符.\n</think>\n"
        "Here is the refactored implementation:\n```python\ndef process_batch(items: list[int]) -> int:\n"
        "    total = 0\n    for x in items:\n        total += (x * 3 + 1)\n    return total\n```\n"
        "<tool_call>\n<function=read_file>\n<parameter=path>terminal/serve/server.py</parameter>\n"
        "<parameter=start_line>1150</parameter>\n</function>\n</tool_call>\n"
        "Done inspecting the requested region.\n"
    )
    unit = tok.encode(sample_block, parse_special=True)
    ids: list[int] = []
    while len(ids) < min_tokens:
        ids.extend(unit)
    return ids[:max(min_tokens, len(ids))]


def _sse_encode_events(evs: list, cid: str, created: int, model: str) -> int:
    total_bytes = 0
    for ev in evs:
        if ev.kind == "reasoning" and ev.text:
            delta = {"reasoning_content": ev.text}
        elif ev.kind == "content" and ev.text:
            delta = {"content": ev.text}
        elif ev.kind == "tool_start":
            delta = {"tool_calls": [{"index": 0, "id": ev.call.id, "type": "function",
                                     "function": {"name": ev.call.name, "arguments": ""}}]}
        elif ev.kind == "tool_args":
            delta = {"tool_calls": [{"index": 0, "function": {"arguments": ev.text}}]}
        elif ev.kind == "tool_call":
            delta = {"tool_calls": [{"index": 0, "id": ev.call.id, "type": "function",
                                     "function": {"name": ev.call.name, "arguments": json.dumps(ev.call.arguments, ensure_ascii=False)}}]}
        else:
            continue
        chunk = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                 "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
        total_bytes += len(b"data: " + json.dumps(chunk, ensure_ascii=False).encode("utf-8") + b"\n\n")
    return total_bytes


def _sse_encode_events_fast(evs: list, meta_pfx: tuple[bytes, bytes, bytes], cid: str, created: int, model: str, fast_ext) -> int:
    total_bytes = 0
    for ev in evs:
        if ev.kind == "reasoning" and ev.text:
            frame = fast_ext.sse_delta_frame(meta_pfx[1], ev.text, meta_pfx[2]) if fast_ext is not None else None
            if frame is not None:
                total_bytes += len(frame)
                continue
            delta = {"reasoning_content": ev.text}
        elif ev.kind == "content" and ev.text:
            frame = fast_ext.sse_delta_frame(meta_pfx[0], ev.text, meta_pfx[2]) if fast_ext is not None else None
            if frame is not None:
                total_bytes += len(frame)
                continue
            delta = {"content": ev.text}
        elif ev.kind == "tool_start":
            delta = {"tool_calls": [{"index": 0, "id": ev.call.id, "type": "function",
                                     "function": {"name": ev.call.name, "arguments": ""}}]}
        elif ev.kind == "tool_args":
            delta = {"tool_calls": [{"index": 0, "function": {"arguments": ev.text}}]}
        elif ev.kind == "tool_call":
            delta = {"tool_calls": [{"index": 0, "id": ev.call.id, "type": "function",
                                     "function": {"name": ev.call.name, "arguments": json.dumps(ev.call.arguments, ensure_ascii=False)}}]}
        else:
            continue
        chunk = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                 "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
        total_bytes += len(b"data: " + json.dumps(chunk, ensure_ascii=False).encode("utf-8") + b"\n\n")
    return total_bytes


def bench_output_pipeline_gil(tok, tpl: ChatTemplate, iters: int, warmup: int) -> dict:
    tools = _sample_tools()
    svc = Service(MockEngine(tok, "ok", max_context=32768), tok, tpl)
    token_ids = _build_output_token_sequence(tok, min_tokens=2048)
    n_tok = len(token_ids)
    fast_ext = _fast_stream()

    def make_parser():
        if svc.call_format == "inkling":
            return InklingOutputParser(thinking=True, tools=tools, stream_tools=True)
        return OutputParser(thinking=True, tools=tools, stream_tools=True, call_format=svc.call_format)

    def make_meta(cid: str, created: int) -> tuple[bytes, bytes, bytes]:
        head = (
            b'data: {"id": ' + json.dumps(cid, ensure_ascii=False).encode("utf-8")
            + b', "object": "chat.completion.chunk", "created": ' + str(created).encode("ascii")
            + b', "model": ' + json.dumps(svc.model, ensure_ascii=False).encode("utf-8")
            + b', "choices": [{"index": 0, "delta": {'
        )
        return head + b'"content": ', head + b'"reasoning_content": ', b'}, "finish_reason": null}]}\n\n'

    # Detailed single-stream stage breakdown
    detok_s, parser_s, cut_s, sse_s = [], [], [], []
    for it in range(warmup + max(3, iters)):
        detok = Detokenizer(tok)
        parser = make_parser()
        stops = StopMatcher(["<|STOP_MARKER|>"])
        hold = ToolMarkupHold(armed=True)
        cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
        meta = make_meta(cid, created)
        d_acc = p_acc = c_acc = s_acc = 0.0
        for t in token_ids:
            a0 = time.perf_counter()
            piece = detok.push(t)
            a1 = time.perf_counter()
            evs = parser.feed(piece)
            a2 = time.perf_counter()
            cut_evs = []
            for ev in evs:
                if stops.hit is not None:
                    break
                if ev.kind == "content":
                    txt = stops.push(ev.text or "")
                    if txt:
                        cut_evs.append(type(ev)("content", txt))
                else:
                    held = stops.flush()
                    if held:
                        cut_evs.append(type(ev)("content", held))
                    cut_evs.append(ev)
            final_evs = hold.push(cut_evs)
            a3 = time.perf_counter()
            _ = _sse_encode_events_fast(final_evs, meta, cid, created, svc.model, fast_ext)
            a4 = time.perf_counter()
            d_acc += a1 - a0
            p_acc += a2 - a1
            c_acc += a3 - a2
            s_acc += a4 - a3
        if it >= warmup:
            detok_s.append(d_acc * 1000.0)
            parser_s.append(p_acc * 1000.0)
            cut_s.append(c_acc * 1000.0)
            sse_s.append(s_acc * 1000.0)

    def run_streams(n_threads: int) -> dict:
        run_wall_ms = []
        per_tok_us_all = []
        rates = []
        for it in range(warmup + iters):
            barrier = threading.Barrier(n_threads)
            thread_tok_s = []
            thread_us = []
            lock = threading.Lock()

            def stream_worker():
                detok = Detokenizer(tok)
                parser = make_parser()
                stops = StopMatcher(["<|STOP_MARKER|>"])
                hold = ToolMarkupHold(armed=True)
                cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
                meta = make_meta(cid, created)
                local_us = []
                barrier.wait()
                w0 = time.perf_counter()
                for t in token_ids:
                    t0 = time.perf_counter()
                    piece = detok.push(t)
                    evs = parser.feed(piece)
                    cut_evs = []
                    for ev in evs:
                        if stops.hit is not None:
                            break
                        if ev.kind == "content":
                            txt = stops.push(ev.text or "")
                            if txt:
                                cut_evs.append(type(ev)("content", txt))
                        else:
                            held = stops.flush()
                            if held:
                                cut_evs.append(type(ev)("content", held))
                            cut_evs.append(ev)
                    final_evs = hold.push(cut_evs)
                    _ = _sse_encode_events_fast(final_evs, meta, cid, created, svc.model, fast_ext)
                    local_us.append((time.perf_counter() - t0) * 1e6)
                dt = time.perf_counter() - w0
                with lock:
                    thread_tok_s.append(n_tok / dt)
                    thread_us.extend(local_us)

            ths = [threading.Thread(target=stream_worker) for _ in range(n_threads)]
            t_start = time.perf_counter()
            for th in ths:
                th.start()
            for th in ths:
                th.join()
            wall = (time.perf_counter() - t_start) * 1000.0
            if it >= warmup:
                run_wall_ms.append(wall)
                rates.append((n_threads * n_tok) / (wall / 1000.0))
                per_tok_us_all.extend(thread_us)

        med_agg = statistics.median(rates)
        return {
            "threads": n_threads,
            "tokens_per_stream": n_tok,
            "wall_ms": _stats_ms(run_wall_ms),
            "aggregate_tok_per_s": round(med_agg, 1),
            "per_stream_tok_per_s": round(med_agg / n_threads, 1),
            "per_token_us": {
                "p50": round(_pct(per_tok_us_all, 50.0), 2),
                "p95": round(_pct(per_tok_us_all, 95.0), 2),
                "p99": round(_pct(per_tok_us_all, 99.0), 2),
            },
        }

    s1 = run_streams(1)
    s4 = run_streams(4)
    scaling = s4["aggregate_tok_per_s"] / (4.0 * s1["aggregate_tok_per_s"]) if s1["aggregate_tok_per_s"] > 0 else 0.0

    # Also measure GIL-released C batch fast path (feed_tokens_plain_sse) when available
    batch_gil = None
    if fast_ext is not None:
        detok_probe = Detokenizer(tok)
        for tid in token_ids:
            detok_probe.push(tid)
        if isinstance(detok_probe._str_table, list):
            plain_ids = [tid for tid in token_ids if 0 <= tid < len(detok_probe._str_table) and detok_probe._str_table[tid] and "<" not in detok_probe._str_table[tid] and "`" not in detok_probe._str_table[tid] and "\n" not in detok_probe._str_table[tid]]
            if len(plain_ids) >= 256:
                plain_ids = (plain_ids * ((2048 // len(plain_ids)) + 1))[:2048]
                def run_batch(n_th: int) -> float:
                    rates_b = []
                    for it in range(warmup + iters):
                        bar = threading.Barrier(n_th)
                        def bw():
                            meta = make_meta("chatcmpl-batch", 1)
                            bar.wait()
                            for off in range(0, len(plain_ids), 16):
                                _ = fast_ext.feed_tokens_plain_sse(plain_ids[off:off + 16], detok_probe._str_table, meta[0], meta[2], b"<", True)
                        ths = [threading.Thread(target=bw) for _ in range(n_th)]
                        t0 = time.perf_counter()
                        for th in ths:
                            th.start()
                        for th in ths:
                            th.join()
                        dt = time.perf_counter() - t0
                        if it >= warmup:
                            rates_b.append((n_th * len(plain_ids)) / dt)
                    return statistics.median(rates_b)
                b1 = run_batch(1)
                b4 = run_batch(4)
                batch_gil = {
                    "tokens_per_stream": len(plain_ids),
                    "stream_1_tok_per_s": round(b1, 1),
                    "stream_4_tok_per_s": round(b4, 1),
                    "gil_scaling_efficiency": round(b4 / (4.0 * b1), 3) if b1 > 0 else 0.0,
                }
    d_med = statistics.median(detok_s)
    p_med = statistics.median(parser_s)
    c_med = statistics.median(cut_s)
    se_med = statistics.median(sse_s)
    stage_sum = max(1e-6, d_med + p_med + c_med + se_med)
    return {
        "tokens": n_tok,
        "fast_stream_enabled": fast_ext is not None,
        "stage_breakdown_1stream": {
            "detokenizer_ms": round(d_med, 3),
            "output_parser_ms": round(p_med, 3),
            "stop_and_tool_hold_ms": round(c_med, 3),
            "sse_json_encode_ms": round(se_med, 3),
            "total_measured_ms": round(stage_sum, 3),
            "share_pct": {
                "detokenizer": round(100.0 * d_med / stage_sum, 1),
                "output_parser": round(100.0 * p_med / stage_sum, 1),
                "stop_and_tool_hold": round(100.0 * c_med / stage_sum, 1),
                "sse_json_encode": round(100.0 * se_med / stage_sum, 1),
            },
        },
        "stream_1": s1,
        "stream_4": s4,
        "gil_scaling_efficiency": round(scaling, 3),
        "fast_sse_batch_gil": batch_gil,
    }


# ------------------------------------------------------------------ Axis 5: Vision & GENI
def _nvidia_free_mib() -> int | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        ).strip().splitlines()
        if out and out[0].strip().isdigit():
            return int(out[0].strip())
    except Exception:  # noqa: BLE001
        return None
    return None


def _nvidia_pid_mem_mib(pid: int) -> int:
    if not shutil.which("nvidia-smi"):
        return 0
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        )
        for line in out.splitlines():
            p, _, mem = line.partition(",")
            if p.strip() == str(pid) and mem.strip().isdigit():
                return int(mem.strip())
    except Exception:  # noqa: BLE001
        return 0
    return 0


def _run_vision_resident(
    helper: Path,
    mmproj: Path,
    images: list[Path],
    gpu: bool,
    repeat: int,
    max_tokens: int,
    out_sve: Path,
    prof: bool = False,
) -> dict:
    args = [str(helper), "--mmproj", str(mmproj), "--model", "x", "--tower", "own", "--max-tokens", str(max_tokens)]
    if gpu:
        args.append("--gpu")
    env = dict(os.environ)
    if prof:
        env["STRATA_VIT_PROF"] = "1"
    else:
        env.pop("STRATA_VIT_PROF", None)

    t_start0 = time.perf_counter()
    p = subprocess.Popen(
        args,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE if prof else subprocess.DEVNULL,
        text=True,
        env=env,
    )
    assert p.stdout and p.stdin
    ready = p.stdout.readline().strip()
    if not ready.startswith("READY"):
        err_out = p.stderr.read() if p.stderr else ""
        p.kill()
        raise RuntimeError(f"strata-vision failed to start: ready={ready!r} stderr={err_out[:400]}")
    startup_ms = (time.perf_counter() - t_start0) * 1000.0
    n_embd = int(ready.split()[1])

    per_image = {}
    peak_mib = 0
    try:
        for img in images:
            enc_ms = []
            wall_ms = []
            toks = 0
            nx = ny = 0
            iters = 1 if prof else (repeat + 1)
            for i in range(iters):
                w0 = time.perf_counter()
                p.stdin.write(f"ENC {img.resolve()} {out_sve.resolve()}\n")
                p.stdin.flush()
                line = p.stdout.readline().strip().split()
                w1 = time.perf_counter()
                if not line or line[0] != "OK":
                    raise RuntimeError(f"ENC failed for {img}: {line}")
                toks, nx, ny = int(line[1]), int(line[2]), int(line[3])
                reported_ms = float(line[4])
                if gpu:
                    peak_mib = max(peak_mib, _nvidia_pid_mem_mib(p.pid))
                if prof or i > 0:
                    enc_ms.append(reported_ms)
                    wall_ms.append((w1 - w0) * 1000.0)
            sve_bytes = out_sve.stat().st_size if out_sve.exists() else 0
            per_image[img.name] = {
                "tokens": toks,
                "nx": nx,
                "ny": ny,
                "sve_bytes": sve_bytes,
                "reported_ms": _stats_ms(enc_ms),
                "ipc_wall_ms": _stats_ms(wall_ms),
            }
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        p.wait(timeout=30)
        prof_lines = []
        if prof and p.stderr:
            prof_lines = [ln.strip() for ln in p.stderr.read().splitlines() if "vit-prof" in ln or "warmed up" in ln or "loaded in" in ln]
    finally:
        if p.poll() is None:
            p.kill()

    out = {
        "backend": "gpu" if gpu else "cpu",
        "n_embd": n_embd,
        "startup_warmup_ms": round(startup_ms, 1),
        "peak_vram_mib": peak_mib,
        "images": per_image,
    }
    if prof:
        out["prof_stderr"] = prof_lines
    return out


def _bench_vision_python_roundtrip(helper: Path, mmproj: Path, images: list[Path], gpu: bool, max_tokens: int, tmp_dir: Path) -> dict:
    """Measures genuine Vision.normalize + .img write + ENC IPC + server_parts/base.py:write_temporary."""
    args = [str(helper), "--mmproj", str(mmproj), "--model", "x", "--tower", "own", "--max-tokens", str(max_tokens)]
    if gpu:
        args.append("--gpu")
    env = dict(os.environ)
    env.pop("STRATA_VIT_PROF", None)
    p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, cwd=str(tmp_dir), env=env)
    assert p.stdout and p.stdin
    ready = p.stdout.readline().strip()
    if not ready.startswith("READY"):
        p.kill()
        raise RuntimeError(f"reader failed: {ready!r}")

    def run_batch(batch_imgs: list[Path]) -> dict:
        norm_ms = write_img_ms = enc_ms = 0.0
        parts: list[Path] = []
        tokens_list: list[int] = []
        for idx, img_path in enumerate(batch_imgs):
            raw = img_path.read_bytes()
            t0 = time.perf_counter()
            data = Vision.normalize(raw)
            t1 = time.perf_counter()
            key = hashlib.sha256(data).hexdigest()[:32] + f"_{idx}"
            img_tmp = tmp_dir / f"{key}.img"
            sve_tmp = tmp_dir / f"{key}.sve"
            img_tmp.write_bytes(data)
            t2 = time.perf_counter()
            p.stdin.write(f"ENC {img_tmp.name} {sve_tmp.name}\n")
            p.stdin.flush()
            r = p.stdout.readline().strip().split()
            t3 = time.perf_counter()
            img_tmp.unlink(missing_ok=True)
            if not r or r[0] != "OK":
                raise RuntimeError(f"ENC failed: {r}")
            norm_ms += (t1 - t0) * 1000.0
            write_img_ms += (t2 - t1) * 1000.0
            enc_ms += (t3 - t2) * 1000.0
            parts.append(sve_tmp)
            tokens_list.append(int(r[1]))

        combined = tmp_dir / f"req-combined-{len(batch_imgs)}.sve"
        c0 = time.perf_counter()
        write_temporary(combined, parts)
        c1 = time.perf_counter()
        combined_bytes = combined.stat().st_size
        combined.unlink(missing_ok=True)
        for part in parts:
            part.unlink(missing_ok=True)
        return {
            "num_images": len(batch_imgs),
            "tokens_per_image": tokens_list,
            "combined_sve_bytes": combined_bytes,
            "normalize_ms": round(norm_ms, 3),
            "img_write_ms": round(write_img_ms, 3),
            "enc_ipc_ms": round(enc_ms, 3),
            "write_temporary_concat_ms": round((c1 - c0) * 1000.0, 3),
            "total_pipeline_ms": round(norm_ms + write_img_ms + enc_ms + (c1 - c0) * 1000.0, 3),
        }

    try:
        # Warmup 1 encode
        _ = run_batch([images[0]])
        single = run_batch([images[2]])  # big1024.png
        four = run_batch(images[:4])
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        p.wait(timeout=30)
    finally:
        if p.poll() is None:
            p.kill()
    return {"single_image": single, "four_images": four}


def _bench_poly_geni(
    poly_bin: Path,
    model_path: Path,
    sve_path: Path,
    image_tokens: int,
    image_pad: int,
    vram_reserve_mib: int,
) -> dict:
    """Measure strata-poly --serve GENI vs GEN baseline (takes_pictures fread+fnv1a + multimodal PP/TTFT)."""
    free_mib = _nvidia_free_mib()
    if free_mib is not None and free_mib < 1024:
        return {"skipped": f"free VRAM {free_mib} MiB < 1024 MiB"}

    cmd = [
        str(poly_bin),
        "--model", str(model_path),
        "--serve",
        "--max-context", "4096",
        "--vram-reserve-mib", str(vram_reserve_mib),
    ]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout and proc.stdin
    ready_line = ""
    while True:
        ln = proc.stdout.readline()
        if not ln:
            err = proc.stderr.read() if proc.stderr else ""
            proc.kill()
            raise RuntimeError(f"strata-poly exited before READY: {err[-600:]}")
        if ln.startswith("READY"):
            ready_line = ln.strip()
            break

    def send_cmd(line: str) -> dict:
        t0 = time.perf_counter()
        ttft_ms = 0.0
        done_line = ""
        proc.stdin.write(line + "\n")
        proc.stdin.flush()
        while True:
            out = proc.stdout.readline()
            if not out:
                raise RuntimeError("strata-poly closed stdout during command")
            s = out.strip()
            if ttft_ms == 0.0 and s.startswith("T "):
                ttft_ms = (time.perf_counter() - t0) * 1000.0
            if s.startswith("DONE"):
                done_line = s
                break
            if s.startswith(("ERR ", "FATAL ")):
                raise RuntimeError(f"strata-poly error: {s}")
        tot_ms = (time.perf_counter() - t0) * 1000.0
        return {"ttft_ms": round(ttft_ms, 2), "total_ms": round(tot_ms, 2), "done": done_line}

    try:
        # Text-only warmup + control of matching token length
        text_ids = [100 + (i % 500) for i in range(image_tokens + 16)]
        _ = send_cmd("GEN 1 " + ",".join(str(x) for x in text_ids[:32]))
        ctrl = send_cmd("GEN 1 " + ",".join(str(x) for x in text_ids))

        # Multimodal GENI with image_pad run
        geni_ids = [100] * 8 + [image_pad] * image_tokens + [200] * 8
        geni_runs = []
        for _ in range(3):
            # Vary trailing token slightly so conversation cache doesn't skip prefill completely
            geni_ids[-1] += 1
            geni_runs.append(send_cmd(f"GENI 1 image_pad={image_pad} {sve_path.resolve()} " + ",".join(str(x) for x in geni_ids)))
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()

    return {
        "ready": ready_line,
        "sve_bytes": sve_path.stat().st_size,
        "image_tokens": image_tokens,
        "text_control_same_len": ctrl,
        "geni_runs": geni_runs,
        "geni_median_ttft_ms": round(statistics.median(r["ttft_ms"] for r in geni_runs), 2),
    }


def bench_vision(args) -> dict:
    helper = Path(args.vision_helper)
    pics_dir = Path(args.pics_dir)
    img_names = ["shapes.png", "code4217.png", "big1024.png", "photo_1600x1200.jpg"]
    images = [pics_dir / n for n in img_names]
    for p in images:
        if not p.exists():
            raise FileNotFoundError(f"missing test image: {p}")

    tmp_dir = Path(tempfile.mkdtemp(prefix="m6_vis_"))
    out_sve = tmp_dir / "bench_out.sve"
    report: dict = {"images": img_names, "models": {}}

    try:
        targets = []
        if args.mmproj_inkling:
            targets.append(("inkling2_mini", Path(args.mmproj_inkling)))
        if args.mmproj_qwen:
            targets.append(("qwen36_35b_a3b", Path(args.mmproj_qwen)))

        for name, mmproj in targets:
            m_res: dict = {"mmproj": str(mmproj)}
            if args.include_cpu_vit:
                m_res["cpu_clean"] = _run_vision_resident(helper, mmproj, images, gpu=False, repeat=args.vision_repeat, max_tokens=1024, out_sve=out_sve, prof=False)
                m_res["cpu_prof"] = _run_vision_resident(helper, mmproj, [pics_dir / "big1024.png"], gpu=False, repeat=1, max_tokens=1024, out_sve=out_sve, prof=True)
            if args.include_cuda_vit or args.include_metal_vit:
                free_mib = _nvidia_free_mib()
                if free_mib is not None and free_mib < 1024:
                    m_res["gpu_clean"] = {"skipped": f"free VRAM {free_mib} MiB < 1024 MiB"}
                else:
                    m_res["gpu_clean"] = _run_vision_resident(helper, mmproj, images, gpu=True, repeat=args.vision_repeat, max_tokens=1024, out_sve=out_sve, prof=False)
                    m_res["gpu_prof"] = _run_vision_resident(helper, mmproj, [pics_dir / "code4217.png", pics_dir / "big1024.png"], gpu=True, repeat=1, max_tokens=1024, out_sve=out_sve, prof=True)
            report["models"][name] = m_res

        # Python Vision.normalize + .img + ENC + write_temporary roundtrip
        if targets:
            rt_name, rt_mmproj = targets[0]
            rt_gpu = bool(args.include_metal_vit) or (bool(args.include_cuda_vit) and (_nvidia_free_mib() or 9999) >= 1024)
            report["python_sve_roundtrip"] = {
                "model": rt_name,
                **_bench_vision_python_roundtrip(helper, rt_mmproj, images, gpu=rt_gpu, max_tokens=1024, tmp_dir=tmp_dir),
            }

        # strata-poly GENI ingestion
        if args.poly_bin and args.model_inkling and args.mmproj_inkling:
            # Generate big1024.sve for GENI
            geni_sve = tmp_dir / "geni_big1024.sve"
            res_enc = _run_vision_resident(helper, Path(args.mmproj_inkling), [pics_dir / "big1024.png"], gpu=False, repeat=1, max_tokens=1024, out_sve=geni_sve, prof=False)
            n_img_tok = res_enc["images"]["big1024.png"]["tokens"]
            report["poly_geni_inkling"] = _bench_poly_geni(
                Path(args.poly_bin),
                Path(args.model_inkling),
                geni_sve,
                image_tokens=n_img_tok,
                image_pad=args.inkling_image_pad,
                vram_reserve_mib=args.vram_reserve_mib,
            )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return report


def _render_markdown(data: dict) -> str:
    lines = ["# M6 Baseline Profile Report", ""]
    meta = data.get("meta", {})
    lines.append(f"- **Tokenizer**: `{meta.get('tokenizer', 'unknown')}`")
    lines.append(f"- **Platform**: `{meta.get('platform', sys.platform)}` | Python `{meta.get('python', '')}`")
    lines.append("")

    srv = data.get("server", {})
    if "http_roundtrip" in srv:
        h = srv["http_roundtrip"]
        lines.extend([
            "## Server Axis 1: HTTP Roundtrip",
            f"- Protocol: `{h['protocol_version']}` (`Connection`: `{h['connection_headers_observed']}`)",
            "",
            "| Benchmark | Requests | TCP Conns | Wall (ms) | Req/s | p50 (ms) | p95 (ms) | p99 (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            f"| `GET /health` seq | {h['health_100_seq']['requests']} | {h['health_100_seq']['tcp_connections']} | {h['health_100_seq']['wall_ms']} | {h['health_100_seq']['req_per_s']} | {h['health_100_seq']['median_ms']} | {h['health_100_seq']['p95_ms']} | {h['health_100_seq']['p99_ms']} |",
            f"| `GET /health` 4x conc | {h['health_4_conc']['requests']} | {h['health_4_conc']['tcp_connections']} | {h['health_4_conc']['wall_ms']} | {h['health_4_conc']['req_per_s']} | {h['health_4_conc']['median_ms']} | {h['health_4_conc']['p95_ms']} | {h['health_4_conc']['p99_ms']} |",
            f"| `POST /v1/chat/completions` non-stream | {h['chat_nonstream_seq']['requests']} | {h['chat_nonstream_seq']['tcp_connections']} | {h['chat_nonstream_seq']['wall_ms']} | {h['chat_nonstream_seq']['req_per_s']} | {h['chat_nonstream_seq']['median_ms']} | {h['chat_nonstream_seq']['p95_ms']} | {h['chat_nonstream_seq']['p99_ms']} |",
            f"| `POST /v1/chat/completions` stream 1-tok | {h['chat_stream_1tok']['requests']} | {h['chat_stream_1tok']['tcp_connections']} | {h['chat_stream_1tok']['wall_ms']} | {h['chat_stream_1tok']['req_per_s']} | {h['chat_stream_1tok']['total']['median_ms']} | {h['chat_stream_1tok']['total']['p95_ms']} | {h['chat_stream_1tok']['total']['p99_ms']} |",
            "",
        ])

    if "prompt_pipeline" in srv:
        pp = srv["prompt_pipeline"]
        lines.extend([
            "## Server Axis 2: Prompt Pipeline (`render_prompt` + `PromptEncoder`)",
            "",
            "| Case | Mode | Tokens | Reused Chars | `render_prompt` p50 (ms) | `PromptEncoder` p50 (ms) | Total p50 (ms) | Throughput (tok/s) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for k, v in pp.items():
            lines.append(
                f"| `{k}` | {v['mode']} | {v['tokens']} | {v['last_reused_chars']} | "
                f"{v['render_prompt_ms']['median_ms']} | {v['prompt_encoder_ms']['median_ms']} | "
                f"{v['total_encode_prompt_ms']['median_ms']} | {v['tok_per_s']} |"
            )
        lines.append("")

    if "token_ipc" in srv:
        ti = srv["token_ipc"]
        lines.extend([
            "## Server Axis 3: Token Pipe IPC",
            "",
            "| Tokens | Payload (bytes) | Py Format p50 (ms) | Py Format (MB/s) | Pipe Roundtrip p50 (ms) | Pipe (MB/s) | C++ `parse_ids` p50 (ms) | C++ `parse_ids` (MB/s) |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for v in ti["lengths"].values():
            cpp_ms = v["cpp_parse_ids_ms"]["median_ms"] if isinstance(v["cpp_parse_ids_ms"], dict) else v["cpp_parse_ids_ms"]
            cpp_mbs = v.get("cpp_parse_ids_mb_s", "-")
            lines.append(
                f"| {v['tokens']} | {v['payload_bytes']} | {v['python_format_ms']['median_ms']} | {v['python_format_mb_s']} | "
                f"{v['pipe_roundtrip_ms']['median_ms']} | {v['pipe_roundtrip_mb_s']} | {cpp_ms} | {cpp_mbs} |"
            )
        lines.append("")

    if "output_pipeline_gil" in srv:
        op = srv["output_pipeline_gil"]
        sb = op["stage_breakdown_1stream"]
        s1, s4 = op["stream_1"], op["stream_4"]
        lines.extend([
            "## Server Axis 4: Output Pipeline & GIL Contention",
            f"- 1-stream stage breakdown ({op['tokens']} tokens, median {sb['total_measured_ms']} ms): "
            f"`Detokenizer` {sb['detokenizer_ms']} ms ({sb['share_pct']['detokenizer']}%), "
            f"`OutputParser` {sb['output_parser_ms']} ms ({sb['share_pct']['output_parser']}%), "
            f"`Stop+ToolHold` {sb['stop_and_tool_hold_ms']} ms ({sb['share_pct']['stop_and_tool_hold']}%), "
            f"`SSE json.dumps` {sb['sse_json_encode_ms']} ms ({sb['share_pct']['sse_json_encode']}%)",
            "",
            "| Streams | Agg tok/s | Per-Stream tok/s | p50 (us/tok) | p95 (us/tok) | p99 (us/tok) | GIL Scaling |",
            "|---:|---:|---:|---:|---:|---:|---:|",
            f"| 1 | {s1['aggregate_tok_per_s']} | {s1['per_stream_tok_per_s']} | {s1['per_token_us']['p50']} | {s1['per_token_us']['p95']} | {s1['per_token_us']['p99']} | 1.000 |",
            f"| 4 | {s4['aggregate_tok_per_s']} | {s4['per_stream_tok_per_s']} | {s4['per_token_us']['p50']} | {s4['per_token_us']['p95']} | {s4['per_token_us']['p99']} | {op['gil_scaling_efficiency']} |",
            "",
        ])

    vis = data.get("vision")
    if vis:
        lines.extend(["## Vision Baseline", ""])
        for mname, mdata in vis.get("models", {}).items():
            for bk in ("cpu_clean", "gpu_clean"):
                b = mdata.get(bk)
                if not isinstance(b, dict) or "images" not in b:
                    continue
                lines.extend([
                    f"### `{mname}` — `{bk}` (startup {b['startup_warmup_ms']} ms, peak VRAM {b['peak_vram_mib']} MiB)",
                    "",
                    "| Image | Tokens | Grid | `.sve` Bytes | Median (ms) | Min (ms) | IPC Wall Median (ms) |",
                    "|---|---:|---|---:|---:|---:|---:|",
                ])
                for iname, idata in b["images"].items():
                    lines.append(
                        f"| `{iname}` | {idata['tokens']} | {idata['nx']}x{idata['ny']} | {idata['sve_bytes']} | "
                        f"{idata['reported_ms']['median_ms']} | {idata['reported_ms']['min_ms']} | {idata['ipc_wall_ms']['median_ms']} |"
                    )
                lines.append("")
        if "python_sve_roundtrip" in vis:
            rt = vis["python_sve_roundtrip"]
            lines.append("### Python `Vision.normalize` + `.img` + `ENC` + `write_temporary` Concat")
            lines.append("")
            lines.append("| Case | Combined `.sve` Bytes | `normalize` (ms) | `.img` write (ms) | `ENC` IPC (ms) | `write_temporary` (ms) | Total (ms) |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for ck in ("single_image", "four_images"):
                c = rt[ck]
                lines.append(
                    f"| `{ck}` | {c['combined_sve_bytes']} | {c['normalize_ms']} | {c['img_write_ms']} | "
                    f"{c['enc_ipc_ms']} | {c['write_temporary_concat_ms']} | {c['total_pipeline_ms']} |"
                )
            lines.append("")
        if "poly_geni_inkling" in vis:
            pg = vis["poly_geni_inkling"]
            lines.append("### `strata-poly` `GENI` Ingestion")
            lines.append(f"- Result: `{json.dumps(pg)}`")
            lines.append("")

    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description="PolyStrata M6 server & vision profiler")
    ap.add_argument("--mode", choices=("all", "server", "vision", "http_roundtrip", "prompt_pipeline", "token_ipc", "output_pipeline_gil"), default="server")
    ap.add_argument("--tokenizer-dir", default=None)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--cpp-parse", action="store_true", help="Compile scratch C++ parse_ids probe for Axis 3")
    ap.add_argument("--vision-helper", default=None)
    ap.add_argument("--poly-bin", default=None)
    ap.add_argument("--mmproj-inkling", default=None)
    ap.add_argument("--mmproj-qwen", default=None)
    ap.add_argument("--model-inkling", default=None)
    ap.add_argument("--inkling-image-pad", type=int, default=200054)
    ap.add_argument("--pics-dir", default=None)
    ap.add_argument("--include-cpu-vit", action="store_true")
    ap.add_argument("--include-cuda-vit", action="store_true")
    ap.add_argument("--include-metal-vit", action="store_true")
    ap.add_argument("--vram-reserve-mib", type=int, default=1536)
    ap.add_argument("--vision-repeat", type=int, default=5)
    ap.add_argument("--json", default=None)
    ap.add_argument("--md", default=None)
    a = ap.parse_args()

    out: dict = {
        "meta": {
            "platform": sys.platform,
            "python": sys.version.split()[0],
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "server": {},
    }

    run_srv = a.mode in ("all", "server", "http_roundtrip", "prompt_pipeline", "token_ipc", "output_pipeline_gil")
    if run_srv:
        tok, tpl, tok_src = _resolve_tokenizer_and_template(a.tokenizer_dir)
        out["meta"]["tokenizer"] = tok_src
        if a.mode in ("all", "server", "http_roundtrip"):
            out["server"]["http_roundtrip"] = bench_http_roundtrip(tok, tpl)
        if a.mode in ("all", "server", "prompt_pipeline"):
            out["server"]["prompt_pipeline"] = bench_prompt_pipeline(tok, tpl, a.iters, a.warmup)
        if a.mode in ("all", "server", "token_ipc"):
            out["server"]["token_ipc"] = bench_token_ipc(a.iters, a.warmup, a.cpp_parse)
        if a.mode in ("all", "server", "output_pipeline_gil"):
            out["server"]["output_pipeline_gil"] = bench_output_pipeline_gil(tok, tpl, a.iters, a.warmup)

    if a.mode in ("all", "vision"):
        if not a.vision_helper or not a.pics_dir:
            raise SystemExit("--vision-helper and --pics-dir are required for vision mode")
        out["vision"] = bench_vision(a)

    md_text = _render_markdown(out)
    print(md_text)
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    if a.md:
        Path(a.md).parent.mkdir(parents=True, exist_ok=True)
        Path(a.md).write_text(md_text, encoding="utf-8")


if __name__ == "__main__":
    main()
