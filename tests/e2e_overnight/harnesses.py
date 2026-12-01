"""Reusable opaque-box test harnesses, fake/live engine adapters, HTTP/SSE client, and sparse KLD/PPL evaluator."""
from __future__ import annotations

import contextlib
import http.client
import json
import math
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import psutil

from e2e_overnight import DEFAULT_TOP_K, KLD_BUCKETS, REPO_ROOT, TERMINAL_DIR, TOOLS_DIR


def ensure_terminal_paths() -> None:
    """Ensure `terminal/` and `terminal/tools/` are importable on `sys.path`."""
    for p in (str(TOOLS_DIR), str(TERMINAL_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)


ensure_terminal_paths()

from serve import server  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, Service, StrataEngine, serve  # noqa: E402


CHAT_TEMPLATE_PATH = TERMINAL_DIR / "serve" / "chat_template.jinja"
SVE1_MAGIC = 0x31455653  # 'SVE1' little-endian
SLG1_MAGIC = b"SLG1"


# --------------------------------------------------------------------------- HTTP & SSE Client


@dataclass
class HttpResponse:
    status: int
    reason: str
    headers: dict[str, str]
    body: bytes
    local_port: int | None = None
    reused_socket: bool = False

    def json(self) -> Any:
        return json.loads(self.body.decode("utf-8"))

    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")


@dataclass
class SseStreamResult:
    status: int
    headers: dict[str, str]
    events: list[dict[str, Any]] = field(default_factory=list)
    keepalives: int = 0
    done: bool = False
    error_events: list[dict[str, Any]] = field(default_factory=list)
    raw_lines: list[str] = field(default_factory=list)

    def content_text(self) -> str:
        out: list[str] = []
        for ev in self.events:
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if isinstance(delta.get("content"), str):
                    out.append(delta["content"])
        return "".join(out)


class LoopbackHttpClient:
    """HTTP/1.0 and HTTP/1.1 loopback client with keep-alive socket tracking & SSE stream parsing."""

    def __init__(self, host: str, port: int, http_version: str = "1.1", timeout: float = 30.0) -> None:
        self.host = host
        self.port = int(port)
        self.http_version = http_version
        self.timeout = timeout
        self._conn: http.client.HTTPConnection | None = None
        self._last_local_port: int | None = None

    def _get_conn(self) -> tuple[http.client.HTTPConnection, bool]:
        if self._conn is not None and self._conn.sock is not None:
            return self._conn, True
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        conn._http_vsn_str = f"HTTP/{self.http_version}"
        conn._http_vsn = 11 if self.http_version == "1.1" else 10
        self._conn = conn
        return conn, False

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None
                self._last_local_port = None

    def __enter__(self) -> LoopbackHttpClient:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def request(
        self,
        method: str,
        path: str,
        body: Any = None,
        headers: dict[str, str] | None = None,
        raw_body: bytes | None = None,
    ) -> HttpResponse:
        hdrs = dict(headers or {})
        payload: bytes | None = raw_body
        if payload is None and body is not None:
            payload = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        if self.http_version == "1.0":
            hdrs.setdefault("Connection", "close")
        else:
            hdrs.setdefault("Connection", "keep-alive")

        conn, had_sock = self._get_conn()
        try:
            conn.request(method, path, body=payload, headers=hdrs)
            local_port = conn.sock.getsockname()[1] if conn.sock else None
            reused = bool(had_sock and local_port is not None and local_port == self._last_local_port)
            self._last_local_port = local_port
            resp = conn.getresponse()
            raw = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            out = HttpResponse(
                status=resp.status,
                reason=resp.reason,
                headers=resp_headers,
                body=raw,
                local_port=local_port,
                reused_socket=reused,
            )
            if resp.will_close or resp_headers.get("connection", "").lower() == "close":
                conn.close()
                self._conn = None
            return out
        except Exception:
            self.close()
            raise

    def get(self, path: str, headers: dict[str, str] | None = None) -> HttpResponse:
        return self.request("GET", path, headers=headers)

    def post(
        self,
        path: str,
        body: Any = None,
        headers: dict[str, str] | None = None,
        raw_body: bytes | None = None,
    ) -> HttpResponse:
        return self.request("POST", path, body=body, headers=headers, raw_body=raw_body)

    def post_sse(
        self,
        path: str,
        body: dict[str, Any],
        headers: dict[str, str] | None = None,
    ) -> SseStreamResult:
        hdrs = {"Content-Type": "application/json", **(headers or {})}
        payload = json.dumps(body).encode("utf-8")
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        conn._http_vsn_str = f"HTTP/{self.http_version}"
        conn._http_vsn = 11 if self.http_version == "1.1" else 10
        try:
            conn.request("POST", path, body=payload, headers=hdrs)
            resp = conn.getresponse()
            result = SseStreamResult(
                status=resp.status,
                headers={k.lower(): v for k, v in resp.getheaders()},
            )
            if resp.status != 200:
                raw = resp.read().decode("utf-8", errors="replace")
                if raw:
                    result.raw_lines.append(raw)
                return result
            while True:
                line_b = resp.fp.readline()
                if not line_b:
                    break
                line = line_b.decode("utf-8", errors="replace").rstrip("\r\n")
                result.raw_lines.append(line)
                if line.startswith(":"):
                    if "keep-alive" in line:
                        result.keepalives += 1
                    continue
                if line.startswith("data: "):
                    data = line[6:].strip()
                    if data == "[DONE]":
                        result.done = True
                        break
                    try:
                        obj = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict) and "error" in obj:
                        result.error_events.append(obj)
                    else:
                        result.events.append(obj)
            return result
        finally:
            conn.close()

    def send_raw_chunked(
        self,
        path: str,
        chunks: list[bytes],
        headers: dict[str, str] | None = None,
        malformed: bool = False,
        raw_body: bytes | None = None,
    ) -> HttpResponse:
        """Send raw HTTP/1.1 Transfer-Encoding: chunked payload over a loopback TCP socket."""
        hdrs = {
            "Host": f"{self.host}:{self.port}",
            "Content-Type": "application/json",
            "Transfer-Encoding": "chunked",
            "Connection": "close",
            **(headers or {}),
        }
        head = f"POST {path} HTTP/1.1\r\n" + "".join(f"{k}: {v}\r\n" for k, v in hdrs.items()) + "\r\n"
        body_parts: list[bytes] = [head.encode("ascii")]
        if raw_body is not None:
            body_parts.append(raw_body)
        elif malformed:
            body_parts.append(b"ZZZZ\r\nhello\r\n")
        else:
            for c in chunks:
                body_parts.append(f"{len(c):x}\r\n".encode("ascii") + c + b"\r\n")
            body_parts.append(b"0\r\n\r\n")
        with socket.create_connection((self.host, self.port), timeout=self.timeout) as sock:
            sock.sendall(b"".join(body_parts))
            try:
                sock.shutdown(socket.SHUT_WR)
            except OSError:
                pass
            buf = bytearray()
            while True:
                part = sock.recv(65536)
                if not part:
                    break
                buf.extend(part)
        raw = bytes(buf)
        sep = raw.find(b"\r\n\r\n")
        if sep < 0:
            raise RuntimeError(f"malformed HTTP response: {raw[:200]!r}")
        head_lines = raw[:sep].decode("latin1").split("\r\n")
        status_parts = head_lines[0].split(" ", 2)
        status = int(status_parts[1])
        reason = status_parts[2] if len(status_parts) > 2 else ""
        resp_hdrs: dict[str, str] = {}
        for line in head_lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                resp_hdrs[k.strip().lower()] = v.strip()
        return HttpResponse(status=status, reason=reason, headers=resp_hdrs, body=raw[sep + 4 :])


# --------------------------------------------------------------------------- SVE1 Vision Binary Helpers


def write_sve1(path: str | Path, rows: np.ndarray, nx: int = 2, ny: int = 2) -> Path:
    """Write a valid `SVE1` (0x31455653) vision embeddings file compatible with `own_reader.cpp`."""
    arr = np.asarray(rows, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError("rows must be 2D (n, out_dim)")
    n, out_dim = arr.shape
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<5i", SVE1_MAGIC, int(n), int(nx), int(ny), int(out_dim))
    p.write_bytes(header + arr.tobytes(order="C"))
    return p


def read_sve1(path: str | Path) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """Read and validate an `SVE1` vision embeddings file."""
    data = Path(path).read_bytes()
    if len(data) < 20:
        raise ValueError("SVE1 file truncated (<20 bytes)")
    magic, n, nx, ny, out_dim = struct.unpack("<5i", data[:20])
    if magic != SVE1_MAGIC:
        raise ValueError(f"bad SVE1 magic: 0x{magic:08x}")
    expected_bytes = 20 + n * out_dim * 4
    if len(data) != expected_bytes:
        raise ValueError(f"SVE1 size mismatch: got {len(data)}, expected {expected_bytes}")
    arr = np.frombuffer(data[20:], dtype=np.float32).reshape((n, out_dim)).copy()
    return (n, nx, ny, out_dim), arr


def make_test_ppm_image(path: str | Path, width: int = 16, height: int = 16) -> Path:
    """Create a valid minimal RGB PNG image using stdlib `zlib` (compatible with PIL and vision encoders)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw_rows = bytearray()
    for y in range(height):
        raw_rows.append(0)  # filter type 0
        for x in range(width):
            raw_rows.extend(((x * 16) & 0xFF, (y * 16) & 0xFF, ((x + y) * 8) & 0xFF))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(bytes(raw_rows))) + _chunk(b"IEND", b"")
    p.write_bytes(png)
    return p


# --------------------------------------------------------------------------- Sparse Logits & KLD/PPL Evaluator (F6)


@dataclass
class SparseLogitRecord:
    pos: int
    token_id: int
    target_logp: float
    logsumexp: float
    top_k_ids: np.ndarray
    top_k_logps: np.ndarray


class SparseLogitsTrace:
    """Versioned compact binary sparse Top-K (`K=128`) trace reader/writer matching `PROJECT.md` F6 contract."""

    VERSION = 1

    @classmethod
    def write_binary(cls, path: str | Path, records: list[SparseLogitRecord], top_k: int = DEFAULT_TOP_K) -> Path:
        if top_k <= 0:
            raise ValueError("top_k must be >= 1")
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as fh:
            # Header: SLG1 (4B) + version (u32) + top_k (u32) + count (u32)
            fh.write(SLG1_MAGIC)
            fh.write(struct.pack("<III", cls.VERSION, int(top_k), len(records)))
            for rec in records:
                if len(rec.top_k_ids) != top_k or len(rec.top_k_logps) != top_k:
                    raise ValueError(f"record top_k length mismatch (expected {top_k})")
                if not (math.isfinite(rec.target_logp) and math.isfinite(rec.logsumexp)):
                    raise ValueError("non-finite target_logp or logsumexp")
                fh.write(struct.pack("<IIff", int(rec.pos), int(rec.token_id), float(rec.target_logp), float(rec.logsumexp)))
                fh.write(np.asarray(rec.top_k_ids, dtype=np.int32).tobytes())
                fh.write(np.asarray(rec.top_k_logps, dtype=np.float32).tobytes())
        return p

    @classmethod
    def read_binary(cls, path: str | Path) -> list[SparseLogitRecord]:
        data = Path(path).read_bytes()
        if len(data) < 16 or data[:4] != SLG1_MAGIC:
            raise ValueError("invalid sparse logits header (expected SLG1)")
        version, top_k, count = struct.unpack("<III", data[4:16])
        if version != cls.VERSION or top_k <= 0:
            raise ValueError(f"unsupported sparse logits version={version} top_k={top_k}")
        rec_bytes = 16 + top_k * 8
        expected = 16 + count * rec_bytes
        if len(data) != expected:
            raise ValueError(f"truncated/corrupt sparse logits file: {len(data)} != {expected}")
        out: list[SparseLogitRecord] = []
        off = 16
        for _ in range(count):
            pos, tok_id, t_logp, lse = struct.unpack("<IIff", data[off : off + 16])
            if not (math.isfinite(t_logp) and math.isfinite(lse)):
                raise ValueError(f"non-finite logit metadata at pos={pos}")
            ids_off = off + 16
            logps_off = ids_off + top_k * 4
            ids = np.frombuffer(data[ids_off:logps_off], dtype=np.int32).copy()
            logps = np.frombuffer(data[logps_off : off + rec_bytes], dtype=np.float32).copy()
            if not np.all(np.isfinite(logps)):
                raise ValueError(f"non-finite top_k_logps at pos={pos}")
            out.append(SparseLogitRecord(pos=pos, token_id=tok_id, target_logp=t_logp, logsumexp=lse,
                                         top_k_ids=ids, top_k_logps=logps))
            off += rec_bytes
        return out

    @classmethod
    def write_jsonl(cls, path: str | Path, records: list[SparseLogitRecord]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps({
                    "pos": rec.pos,
                    "token_id": rec.token_id,
                    "target_logp": rec.target_logp,
                    "logsumexp": rec.logsumexp,
                    "top_k_ids": rec.top_k_ids.tolist(),
                    "top_k_logps": rec.top_k_logps.tolist(),
                }) + "\n")
        return p


def _record_kl(ref: SparseLogitRecord, cand: SparseLogitRecord, floor_logp: float = -30.0) -> float:
    """Compute sparse KL(ref || cand) over Top-K union + residual tail probability mass."""
    ref_map = {int(tid): float(lp) for tid, lp in zip(ref.top_k_ids, ref.top_k_logps)}
    cand_map = {int(tid): float(lp) for tid, lp in zip(cand.top_k_ids, cand.top_k_logps)}
    kl = 0.0
    ref_mass = 0.0
    cand_mass = 0.0
    for tid, r_lp in ref_map.items():
        p = math.exp(min(0.0, r_lp))
        ref_mass += p
        c_lp = cand_map.get(tid, floor_logp)
        cand_mass += math.exp(min(0.0, c_lp)) if tid in cand_map else 0.0
        kl += p * (r_lp - c_lp)
    # Tail bucket if Top-K < 1.0 mass
    tail_ref = max(0.0, 1.0 - ref_mass)
    if tail_ref > 1e-12:
        tail_cand = max(1e-12, 1.0 - sum(math.exp(min(0.0, lp)) for lp in cand_map.values()))
        kl += tail_ref * math.log(tail_ref / tail_cand)
    return max(0.0, kl)


def compute_bucketed_kld_ppl_top1(
    ref_records: list[SparseLogitRecord],
    cand_records: list[SparseLogitRecord],
    buckets: tuple[tuple[int, int, str], ...] = KLD_BUCKETS,
) -> dict[str, Any]:
    """Evaluate Mean KLD, PPL, and Top-1 agreement overall and across length buckets (`0-4K / 4-16K / 16-32K`)."""
    if not ref_records or len(ref_records) != len(cand_records):
        raise ValueError(
            f"record count mismatch or empty trace: ref={len(ref_records)}, cand={len(cand_records)}"
        )
    by_bucket: dict[str, list[tuple[float, float, int]]] = {name: [] for _, _, name in buckets}
    overall: list[tuple[float, float, int]] = []
    for r, c in zip(ref_records, cand_records):
        if r.pos != c.pos:
            raise ValueError(f"misaligned position: ref.pos={r.pos} != cand.pos={c.pos}")
        kl = _record_kl(r, c)
        top1_match = 1 if int(r.top_k_ids[0]) == int(c.top_k_ids[0]) else 0
        entry = (kl, float(c.target_logp), top1_match)
        overall.append(entry)
        for lo, hi, name in buckets:
            if lo <= r.pos < hi:
                by_bucket[name].append(entry)
                break

    def summarize(items: list[tuple[float, float, int]]) -> dict[str, Any]:
        if not items:
            return {"count": 0, "mean_kld": None, "ppl": None, "top1_agree": None}
        kls = [x[0] for x in items]
        lps = [x[1] for x in items]
        t1s = [x[2] for x in items]
        mean_lp = sum(lps) / len(lps)
        return {
            "count": len(items),
            "mean_kld": sum(kls) / len(kls),
            "ppl": math.exp(-mean_lp),
            "top1_agree": sum(t1s) / len(t1s),
        }

    return {
        "overall": summarize(overall),
        "buckets": {name: summarize(by_bucket[name]) for _, _, name in buckets},
    }


def generate_synthetic_logits_pair(
    positions: list[int],
    top_k: int = DEFAULT_TOP_K,
    noise_std: float = 0.0,
    seed: int = 42,
) -> tuple[list[SparseLogitRecord], list[SparseLogitRecord]]:
    """Generate deterministic sparse Top-K reference and perturbed candidate traces."""
    rng = np.random.default_rng(seed)
    ref_list: list[SparseLogitRecord] = []
    cand_list: list[SparseLogitRecord] = []
    base_logits = np.empty(top_k, dtype=np.float64)
    base_logits[0] = 9.0
    if top_k > 1:
        base_logits[1:] = np.linspace(6.5, 0.0, top_k - 1, dtype=np.float64)
    for pos in positions:
        ids = np.arange(100, 100 + top_k, dtype=np.int32)
        r_raw = base_logits + rng.normal(0.0, 0.05, size=top_k)
        r_order = np.argsort(-r_raw)
        r_ids = ids[r_order]
        r_raw_sorted = r_raw[r_order]
        r_lse = float(np.log(np.exp(r_raw_sorted).sum()))
        r_logps = (r_raw_sorted - r_lse).astype(np.float32)

        if noise_std == 0.0:
            c_ids = r_ids.copy()
            c_logps = r_logps.copy()
            c_lse = r_lse
        else:
            c_raw = r_raw_sorted + rng.normal(0.0, noise_std, size=top_k)
            c_order = np.argsort(-c_raw)
            c_ids = r_ids[c_order]
            c_raw_sorted = c_raw[c_order]
            c_lse = float(np.log(np.exp(c_raw_sorted).sum()))
            c_logps = (c_raw_sorted - c_lse).astype(np.float32)

        target_id = int(r_ids[0])
        c_idx = int(np.where(c_ids == target_id)[0][0])
        ref_list.append(SparseLogitRecord(
            pos=pos, token_id=target_id, target_logp=float(r_logps[0]),
            logsumexp=r_lse, top_k_ids=r_ids, top_k_logps=r_logps,
        ))
        cand_list.append(SparseLogitRecord(
            pos=pos, token_id=target_id, target_logp=float(c_logps[c_idx]),
            logsumexp=c_lse, top_k_ids=c_ids, top_k_logps=c_logps,
        ))
    return ref_list, cand_list


# --------------------------------------------------------------------------- Fake Subprocess Engine & Vision


FAKE_ENGINE_SCRIPT = r'''import json, pathlib, queue, struct, sys, threading, time

args = sys.argv[1:]
if "--help" in args or "-h" in args:
    print("usage: strata-poly --model MODEL.gguf [--serve|--tokens ...] [options]", file=sys.stderr, flush=True)
    sys.exit(2)

def has_flag(name):
    return name in args

def flag_val(name, default=None):
    if name in args:
        i = args.index(name)
        if i + 1 >= len(args):
            print(f"strata-poly: {name} requires a value", file=sys.stderr, flush=True)
            sys.exit(2)
        return args[i + 1]
    return default

# Validate CLI contracts cleanly (mirroring main.cpp / engine.cpp)
kv_fmt = flag_val("--kv", "fp16")
if kv_fmt not in ("fp16", "q8_0", "q4_0", "int8", "int8k", "fp8", "auto"):
    print(f"strata-poly: unknown --kv format {kv_fmt}", file=sys.stderr, flush=True)
    sys.exit(2)

slots = int(flag_val("--batch", "0"))
max_slots = int(flag_val("--max-slots", "16"))
if slots < 0 or slots > max_slots:
    print(f"strata-poly: --batch must be 0..{max_slots}", file=sys.stderr, flush=True)
    sys.exit(2)

fit = int(flag_val("--fit", str(slots)))
ram_experts_mib = int(flag_val("--ram-experts-mib", "-2"))
if ram_experts_mib < -2:
    print("strata-poly: --ram-experts-mib must be >= -2", file=sys.stderr, flush=True)
    sys.exit(2)

lock_experts = has_flag("--lock-experts")
cold_lut = has_flag("--cold-lut")
vram_pool = has_flag("--vram-pool")
vram_reserve_mib = int(flag_val("--vram-reserve-mib", "512"))
if vram_reserve_mib < 0:
    print("strata-poly: --vram-reserve-mib must be >= 0", file=sys.stderr, flush=True)
    sys.exit(2)

threads = int(flag_val("--threads", "0"))
if threads < 0:
    print("strata-poly: --threads must be >= 0", file=sys.stderr, flush=True)
    sys.exit(2)

skip_weight = float(flag_val("--skip-weight", "0.0"))
if not (0.0 <= skip_weight < 1.0):
    print("strata-poly: --skip-weight must be in [0.0, 1.0)", file=sys.stderr, flush=True)
    sys.exit(1)

cache_bias = float(flag_val("--cache-bias", "0.0"))
if not (0.0 <= cache_bias <= 16.0):
    print("strata-poly: --cache-bias must be in [0.0, 16.0]", file=sys.stderr, flush=True)
    sys.exit(1)

defer_rank = flag_val("--defer-rank", "-1")
if defer_rank not in ("off", "none") and int(defer_rank) < -1:
    print("strata-poly: --defer-rank must be >= 0 or off", file=sys.stderr, flush=True)
    sys.exit(1)

tail_skip = int(flag_val("--tail-skip", "0"))
if tail_skip < 0:
    print("strata-poly: --tail-skip must be >= 0", file=sys.stderr, flush=True)
    sys.exit(1)

loopcd_hidden = float(flag_val("--loopcd-hidden", "0.0"))
if not (0.0 <= loopcd_hidden <= 1.0):
    print("strata-poly: --loopcd-hidden must be in [0.0, 1.0]", file=sys.stderr, flush=True)
    sys.exit(2)

window = int(flag_val("--window", "0"))
if window < 0 or window > 8:
    print("strata-poly: --window must be 0..8", file=sys.stderr, flush=True)
    sys.exit(1)

if has_flag("--fail-load"):
    print("ERR failed to load model weights", flush=True)
    print("strata-poly: failed to load model weights", file=sys.stderr, flush=True)
    sys.exit(1)

non_loop_model = has_flag("--non-loop-model")
loopspec = has_flag("--loopspec") and not non_loop_model
batch_mtp = has_flag("--batch-mtp") or (flag_val("--draft-model") is not None)
card_far = has_flag("--card-far")
vram_ahead = has_flag("--vram-ahead")
kv_resident = int(flag_val("--kv-resident", "0"))
max_ctx = int(flag_val("--max-context", "4096"))
vram_elastic = 0 if has_flag("--no-vram-elastic") else 1
binary_ipc = has_flag("--binary-ipc")
single_sync = has_flag("--single-sync")
fail_window = has_flag("--fail-window")
SR = has_flag("--slotread")
REUSE = has_flag("--reuse")
READF = has_flag("--readfield")
PINS_ON = has_flag("--pins")
DRAFTS = has_flag("--drafts") or batch_mtp or loopspec
PPK = int(flag_val("--pp-every", "1"))
SLOW_PREFILL = has_flag("--slow-prefill")
FREEZE_GEN = has_flag("--freeze-gen")
STEP = float(flag_val("--step-s", "0.015"))
CH = int(flag_val("--chunk-size", "32"))
LOG_PATH = flag_val("--log")
RAWLOG_PATH = flag_val("--rawlog")
log_fh = open(LOG_PATH, "a", encoding="utf-8") if LOG_PATH else None
raw_fh = open(RAWLOG_PATH, "a", encoding="utf-8") if RAWLOG_PATH else None

if "--serve" not in args:
    # Standalone --tokens mode
    toks_arg = flag_val("--tokens", "")
    if not toks_arg:
        print("strata-poly: need --serve or --tokens", file=sys.stderr, flush=True)
        sys.exit(2)
    print("111,107,44,32,100,111,110,101,46", flush=True)
    print("prompt 8 tokens = 0 reused + 8 read in 2.0 ms (4000.0 tok/s), generated 9 tokens in 5.0 ms (1800.0 tok/s)",
          file=sys.stderr, flush=True)
    if cold_lut:
        print("cold T-MAC LUT active", file=sys.stderr, flush=True)
    if defer_rank not in ("-1", "off", "none"):
        print("deferred 4 CPU expert evaluations", file=sys.stderr, flush=True)
    sys.exit(0)

pinned_ram = max(0, ram_experts_mib) if (lock_experts and ram_experts_mib >= 0) else (512 if lock_experts else 0)
pe_cores = threads if threads > 0 else 8
info_parts = [
    f"context={max_ctx}",
    "expert_slots=1200",
    "expert_cache_mib=3072",
    f"pool_workers={pe_cores}",
    "conversation_cache_mib=1024",
    "conversation_cache_slots=4",
    "conversation_cache_min_free_mib=2560",
    f"reserve_mib={vram_reserve_mib}",
    f"vram_free_mib={max(1024, 6144 - vram_reserve_mib)}",
    f"vram_elastic={vram_elastic}",
    f"ram_pinned_mib={pinned_ram}",
    f"cold_lut={int(cold_lut)}",
    f"vram_pool={int(vram_pool)}",
    f"pe_cores={pe_cores}",
    "worker_priority=below_normal",
    f"kv_fmt={kv_fmt}",
    f"kv_resident={kv_resident}",
    f"card_far={int(card_far)}",
    f"vram_ahead={int(vram_ahead)}",
    f"loopspec={int(loopspec)}",
    f"single_sync={int(single_sync)}",
    f"binary_ipc={int(binary_ipc)}",
    "sessions=1",
    "wddm_shared_mib=0",
]
if fit >= 2:
    info_parts.append(f"batch_slots={fit}")
if has_flag("--slotcache"):
    info_parts.append("slot_cache=1")
if SR:
    info_parts.append("slot_read=1")
if PINS_ON:
    info_parts.append("pinned_tokens=0 pinned_slots=0")
groups = int(flag_val("--says-groups", "0"))
if groups > 1:
    info_parts.append(f"batch_groups={groups}")
info_parts.append("engine=0.2.20-poly.8")

print("INFO " + " ".join(info_parts), flush=True)
print(f"READY {max_ctx} stop", flush=True)

lines_q, stop = queue.Queue(), threading.Event()
def reader():
    for l in sys.stdin:
        s = l.strip()
        if s == "STOP":
            stop.set()
        else:
            lines_q.put(s)
    lines_q.put(None)
threading.Thread(target=reader, daemon=True).start()

LONG = list(b"LONGREPLY")
def continued(ids):
    ids = [int(x) for x in ids]
    long_one = any(ids[i:i + len(LONG)] == LONG for i in range(len(ids)))
    R = list(b"ok, " + b"la " * 15 + b"done." if long_one else b"ok, done.") + [257]
    return R, max(k for k in range(len(R)) if k == 0 or ids[-k:] == R[:k])

def reply(ids):
    R, k = continued(ids)
    return R[k:]

active = {}
stopped = set()
slot_ids = {}
meta = {}
fired, nf_slots = set(), set()
pins = {}
pin_last = []
session_tokens = 0
vram_cur_reserve = vram_reserve_mib
conv_cache_bytes = 256 * 1024 * 1024

def reused(ids):
    iids = [int(x) for x in ids]
    if PINS_ON:
        pin_hit = max((len(p) for p in pins.values() if len(iids) > len(p) and iids[:len(p)] == p), default=0)
        if pin_hit:
            return pin_hit
    return 0 if not REUSE else (len(ids) - 1 if continued(ids)[1] else 3)

def window_step():
    if fail_window and len(active) >= 2:
        print("ERR verify batch: simulated batch window failure", flush=True)
        sys.exit(1)
    processed = len(active)
    for b in sorted(active):
        left, max_new, produced = active[b]
        if b in nf_slots and produced >= 2:
            nf_slots.discard(b)
            print(f"BDONE {b} {produced} nonfinite 1.0", flush=True)
            del active[b]
            meta.pop(b, None)
            slot_ids.pop(b, None)
            continue
        t = left.pop(0) if left else 257
        produced += 1
        print(f"BT {b} {t}", flush=True)
        if b in meta:
            meta[b][1].append(t)
        if t == 257 or produced >= max_new:
            fin = "stop" if t == 257 else ("cancel" if b in stopped else "length")
            stopped.discard(b)
            prompt_ids, emitted, in_slot = meta.pop(b, ([], [], False))
            slot_ids[b] = prompt_ids + emitted[:-1]
            print(
                f"BDONE {b} {produced} {fin} 1.0"
                + (" read=3.0" if in_slot else "")
                + (f" drafts={2 * produced}:{produced}" if DRAFTS else ""),
                flush=True,
            )
            del active[b]
        else:
            active[b] = [left, max_new, produced]
    if has_flag("--fake-batch-sample") and processed and not active:
        print(f"BSTAT 1 {processed} {processed} 20", flush=True)

while True:
    try:
        line = lines_q.get(timeout=STEP if active else None)
    except queue.Empty:
        line = ""
    if line is None or line == "QUIT":
        break
    if line.startswith("BYIELD "):
        continue
    if line.startswith("BSTOP "):
        b = int(line.split()[1])
        if log_fh:
            log_fh.write(f"BSTOP {b} {'active' if b in active else 'idle'}\n")
            log_fh.flush()
        if b in active:
            active[b][1] = 0
            stopped.add(b)
        continue
    if line.startswith("BCO "):
        parts = line.split()
        b = int(parts[1])
        c_ids = parts[2].split(",")
        print(f"BCOK {b} {len(c_ids)}", flush=True)
        continue
    if line == "VRAM" or line.startswith("VRAM "):
        if active:
            print("ERR VRAM: not while batch slots are writing", flush=True)
            continue
        if not vram_elastic:
            print("ERR VRAM needs an engine started with --vram-elastic", flush=True)
            continue
        parts = line.split()
        req_r = int(parts[1]) if len(parts) > 1 else vram_reserve_mib
        if req_r < 0 or req_r > 16384:
            print("ERR VRAM: reserve_mib out of range", flush=True)
            continue
        dev_s = f" device={parts[2]} vram_free_on_device_mib={req_r}" if len(parts) > 2 else ""
        vram_cur_reserve = req_r
        eslots = max(100, 4000 - req_r // 2)
        ecache = max(256, 4096 - req_r // 2)
        print(
            f"VRAM reserve_mib={req_r} expert_slots={eslots} expert_cache_mib={ecache} "
            f"expert_cache_full_mib=4096 vram_free_mib={req_r} prompt_chunk=2048{dev_s}",
            flush=True,
        )
        continue
    if line.startswith("SAVE "):
        path = line[5:].strip()
        if session_tokens <= 0:
            print("SERR invalid 0 no complete session to save", flush=True)
            continue
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"STRATA_SESS_V1" + str(session_tokens).encode("ascii"))
        print(f"SAVED {session_tokens} {p.stat().st_size} 5.0", flush=True)
        continue
    if line.startswith("RESTORE "):
        path = line[8:].strip()
        p = pathlib.Path(path)
        if not p.exists():
            print("SERR invalid 0 session file does not exist", flush=True)
            continue
        raw = p.read_bytes()
        if not raw.startswith(b"STRATA_SESS_V1"):
            print("SERR invalid 0 corrupt session file", flush=True)
            continue
        session_tokens = int(raw[len(b"STRATA_SESS_V1"):].decode("ascii"))
        print(f"RESTORED {session_tokens} {len(raw)} 4.0", flush=True)
        continue
    if line.startswith("PIN_CUR "):
        if active:
            print("SERR invalid 0 PIN_CUR requires all --batch slots to be idle", flush=True)
            continue
        rest = line[8:].strip()
        name = rest.split()[0]
        save_path = rest.split("path=", 1)[1].split()[0] if "path=" in rest else None
        pins[name] = list(pin_last)
        if save_path:
            p = pathlib.Path(save_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(pins[name]), encoding="utf-8")
        print(f"PINNED {len(pins[name])} {len(pins[name]) * 64} 1.0", flush=True)
        continue
    if line.startswith("PIN_LOAD "):
        if active:
            print("SERR invalid 0 PIN_LOAD requires all --batch slots to be idle", flush=True)
            continue
        _, name, path = line.split(" ", 2)
        p = pathlib.Path(path.strip())
        if not p.exists():
            print("SERR invalid 0 pin file missing", flush=True)
            continue
        pins[name] = json.loads(p.read_text(encoding="utf-8"))
        print(f"PINNED {len(pins[name])} {len(pins[name]) * 64} 1.0", flush=True)
        continue
    if line == "UNPIN" or line.startswith("UNPIN "):
        if line == "UNPIN":
            pins.clear()
        else:
            pins.pop(line[6:].split()[0], None)
        print("UNPINNED 0 0", flush=True)
        continue
    if line.startswith(("GEN ", "BGEN ", "GENI ", "BGENI ")):
        if raw_fh:
            raw_fh.write(line + "\n")
            raw_fh.flush()
        f = line.split()
        is_batch = f[0] in ("BGEN", "BGENI")
        is_img = f[0] in ("GENI", "BGENI")
        slot = int(f[1]) if is_batch else None
        max_new = int(f[2] if is_batch else f[1])
        prefill_only = (f[0] == "GEN") and ("prefill=1" in f[2:-1])
        ids = f[-1].split(",")
        if is_img:
            emb_path = f[-2]
            if not emb_path.startswith("SHM:"):
                ep = pathlib.Path(emb_path)
                if not ep.exists():
                    print("ERR embeddings file missing", flush=True)
                    continue
                edata = ep.read_bytes()
                if len(edata) < 20 or struct.unpack("<i", edata[:4])[0] != 0x31455653:
                    print("ERR bad SVE1 embeddings header", flush=True)
                    continue
        if prefill_only and active:
            print("ERR prefill=1 requires all --batch slots to be idle", flush=True)
            continue
        pb = bytes(int(x) & 255 for x in ids)
        if b"REFUSEME" in pb:
            print("ERR refused: images are not enabled", flush=True)
            continue
        if slot is not None and (b"BUSYALL" in pb or (b"BUSYSLOT" in pb and "busyslot" not in fired)):
            fired.add("busyslot")
            print(f"ERR BGEN: no such free slot (--batch {slots}) or a bad max_new", flush=True)
            if log_fh:
                log_fh.write(f"REFUSED {slot}\n")
                log_fh.flush()
            continue
        if log_fh:
            log_fh.write(f"{f[0]} {slot} {len(ids)} {len(active)}\n")
            log_fh.flush()
        mark = b"NFADMIT" if is_batch else b"NFSOLO"
        if mark in pb and mark not in fired:
            fired.add(mark)
            print(f"DONE 0 {len(ids)} 5.0 0.0 nonfinite 0 0 0", flush=True)
            if is_batch:
                print(f"BADM {slot} 0", flush=True)
            continue
        if is_batch and b"NFSLOT" in pb:
            nf_slots.add(slot)
        toks = reply(ids)
        iids = [int(x) for x in ids]
        has = slot_ids.get(slot, []) if slot is not None else []
        if SR and slot is not None and "slot_read=1" in f and 0 < len(has) < len(iids) and iids[:len(has)] == has:
            print(f"DONE 0 {len(iids)} 1.0 0.0 length 0 0 {len(has)} 0 0 0 0 0.0 {len(iids) - len(has)}", flush=True)
            print(f"BADM {slot} 1", flush=True)
            active[slot] = [toks, max_new, 0]
            meta[slot] = [iids, [], True]
            continue
        stop.clear()
        if FREEZE_GEN:
            time.sleep(0.25)
        given = None
        for q in range(CH, len(ids) - 1, CH):
            time.sleep(STEP / 2)
            if prefill_only and SLOW_PREFILL:
                time.sleep(STEP * 2)
            if (q // CH) % PPK:
                continue
            print(f"PP {q} {len(ids)} 1 1", flush=True)
            held = []
            while True:
                try:
                    l2 = lines_q.get_nowait()
                except queue.Empty:
                    break
                if l2 and l2.startswith("BYIELD "):
                    ys = int(l2.split()[1])
                    if len(ids) - 1 - q > CH and (slot is None or ys == slot) and given is None and not prefill_only:
                        given = (ys, q)
                elif l2 == "STOP":
                    stop.set()
                else:
                    held.append(l2)
            for l2 in held:
                lines_q.put(l2)
            if given or stop.is_set():
                break
            if active and (q // CH) % 2 == 0:
                window_step()
        if given:
            print(f"YIELDED {given[0]} {given[1]}", flush=True)
            print(f"DONE 0 {len(ids)} 5.0 0.0 cancel 0 0 {reused(ids)}", flush=True)
            if slot is not None:
                print(f"BADM {slot} 0", flush=True)
            continue
        if prefill_only:
            fin = "cancel" if stop.is_set() else "stop"
            if fin == "stop":
                pin_last = list(iids)
            print(f"DONE 0 {len(ids)} 5.0 0.0 {fin} 0 0 {reused(ids)}", flush=True)
            continue
        n = 1 if slot is not None else max_new
        out = 0
        for t in toks[:n]:
            if stop.is_set():
                break
            print(f"T {t}", flush=True)
            out += 1
            time.sleep(STEP)
        session_tokens = len(iids) + out
        fin = "stop" if out and toks[out - 1] == 257 else ("cancel" if stop.is_set() else "length")
        r_count = reused(ids)
        d_acc = out if DRAFTS else 0
        d_off = 2 * out if DRAFTS else 0
        read_tail = f" 0 0 0 0 0.0 {len(ids) - r_count}" if READF else ""
        print(f"DONE {out} {len(ids)} 5.0 {max(1.0, out * STEP * 1000):.1f} {fin} {d_acc} {d_off} {r_count}{read_tail}", flush=True)
        if slot is not None:
            cont = fin == "length" and max_new > 1
            if cont:
                active[slot] = [toks[1:], max_new, 1]
                meta[slot] = [iids, toks[:1], False]
            print(f"BADM {slot} {1 if cont else 0}", flush=True)
        continue
    if line:
        print("ERR unknown " + line[:32], flush=True)
        continue
    window_step()
'''


FAKE_VISION_SCRIPT = r'''import os, pathlib, struct, sys

args = sys.argv[1:]
gpu = "--gpu" in args
shm_mode = "--shm" in args or os.environ.get("STRATA_VISION_SHM") == "1"
fail_mode = os.environ.get("STRATA_VIT_TEST_FAIL", "").strip().lower()

if gpu and fail_mode == "gpu":
    print("ERR cudaMalloc failed: CUDA-capable device(s) is/are busy or unavailable", flush=True)
    sys.exit(3)
if fail_mode == "load":
    print("ERR failed to load mmproj weights", flush=True)
    sys.exit(1)
if fail_mode == "warmup":
    print("ERR warmup failed", flush=True)
    sys.exit(1)

out_dim = 64
print(f"READY {out_dim} own" + (" shm=1" if shm_mode else ""), flush=True)

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    if line == "QUIT":
        break
    if line.startswith("ENC "):
        rest = line[4:]
        idx = rest.rfind(" ")
        if idx <= 0:
            print("ERR expected ENC <image> <out>", flush=True)
            continue
        img_path = pathlib.Path(rest[:idx].strip())
        out_path = pathlib.Path(rest[idx + 1:].strip())
        if not img_path.exists():
            print("ERR image file not found", flush=True)
            continue
        raw_img = img_path.read_bytes()
        if b"CORRUPT" in raw_img or len(raw_img) < 8:
            print("ERR corrupt image data", flush=True)
            continue
        n, nx, ny = 4, 2, 2
        out_path.parent.mkdir(parents=True, exist_ok=True)
        header = struct.pack("<5i", 0x31455653, n, nx, ny, out_dim)
        payload = struct.pack(f"<{n * out_dim}f", *[0.125 * ((i % 7) + 1) for i in range(n * out_dim)])
        out_path.write_bytes(header + payload)
        print(f"OK {n} {nx} {ny} 2.5", flush=True)
        continue
    print("ERR unknown command", flush=True)
'''


# --------------------------------------------------------------------------- Telemetry & Bounded Pressure


@dataclass
class TelemetrySample:
    timestamp: float
    rss_mib: float
    cpu_pct: float
    ram_avail_mib: float
    vram_free_mib: int | None = None


class TelemetrySampler:
    """Lightweight `psutil` + optional `nvidia-smi` telemetry sampler."""

    def __init__(self, pid: int | None = None) -> None:
        self.proc = psutil.Process(pid or os.getpid())
        self.samples: list[TelemetrySample] = []

    def sample(self) -> TelemetrySample:
        rss_mib = self.proc.memory_info().rss / (1024 * 1024)
        cpu_pct = self.proc.cpu_percent(interval=None)
        ram_avail_mib = psutil.virtual_memory().available / (1024 * 1024)
        sample = TelemetrySample(
            timestamp=time.monotonic(),
            rss_mib=rss_mib,
            cpu_pct=cpu_pct,
            ram_avail_mib=ram_avail_mib,
            vram_free_mib=None,
        )
        self.samples.append(sample)
        return sample


class BoundedRamPressure:
    """Safe, strictly bounded host RAM pressure simulator (`<= 64 MiB` max)."""

    def __init__(self, target_mib: int = 16) -> None:
        self.target_mib = max(1, min(int(target_mib), 64))
        self._buf: bytearray | None = None

    def __enter__(self) -> BoundedRamPressure:
        avail_mib = psutil.virtual_memory().available // (1024 * 1024)
        if avail_mib < 512:
            raise RuntimeError(f"refusing pressure allocation with only {avail_mib} MiB available")
        self._buf = bytearray(self.target_mib * 1024 * 1024)
        # Touch one byte per 4 KiB page so OS commits pages cleanly
        for i in range(0, len(self._buf), 4096):
            self._buf[i] = 1
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._buf = None


# --------------------------------------------------------------------------- Server Context Managers


@dataclass
class RunningFakeServer:
    base_url: str
    host: str
    port: int
    engine: StrataEngine
    service: Service
    httpd: Any
    tmpdir: Path
    log_path: Path
    rawlog_path: Path
    engine_script: Path
    vision_script: Path

    def client(self, http_version: str = "1.1") -> LoopbackHttpClient:
        return LoopbackHttpClient(self.host, self.port, http_version=http_version)


@contextlib.contextmanager
def start_mock_server(
    script: str | list[str] = "ok, done.",
    max_context: int = 32768,
    delay_s: float = 0.0,
    tokenizer=None,
    **svc_attrs,
):
    """Spin up an in-process `MockEngine` + `Service` + loopback HTTP server."""
    tok = tokenizer or ByteTokenizer()
    eng = server.MockEngine(tok, script, max_context=max_context, delay_s=delay_s)
    svc = Service(eng, tok, ChatTemplate(CHAT_TEMPLATE_PATH))
    for k, v in svc_attrs.items():
        setattr(svc, k, v)
    httpd = serve(svc, port=0)
    host = "127.0.0.1"
    port = httpd.server_address[1]
    try:
        yield RunningFakeServer(
            base_url=f"http://{host}:{port}",
            host=host,
            port=port,
            engine=eng,
            service=svc,
            httpd=httpd,
            tmpdir=Path(tempfile.gettempdir()),
            log_path=Path(),
            rawlog_path=Path(),
            engine_script=Path(),
            vision_script=Path(),
        )
    finally:
        httpd.shutdown()
        httpd.server_close()


@contextlib.contextmanager
def start_fake_server(
    extra_args: tuple[str, ...] | list[str] = (),
    tokenizer=None,
    vision_cfg: dict[str, Any] | None = None,
    slot_save_path: str | Path | None = None,
    env_overrides: dict[str, str] | None = None,
    **svc_attrs,
):
    """Spin up real `StrataEngine`, `Service`, and HTTP server backed by `FAKE_ENGINE_SCRIPT`."""
    with tempfile.TemporaryDirectory(prefix="strata_e2e_srv_") as td:
        tmp = Path(td)
        eng_script = tmp / "fake_strata.py"
        eng_script.write_text(FAKE_ENGINE_SCRIPT, encoding="utf-8")
        vis_script = tmp / "fake_vision.py"
        vis_script.write_text(FAKE_VISION_SCRIPT, encoding="utf-8")
        log_path = tmp / "requests.log"
        rawlog_path = tmp / "raw.log"
        args = ["--log", str(log_path), "--rawlog", str(rawlog_path), *list(extra_args)]

        real_popen = server.popen

        def patched_popen(what: str, cmd: list, role: str = "engine", **kw):
            exe_name = Path(str(cmd[0])).name.lower()
            if role == "vision" or "vision" in exe_name:
                new_cmd = [sys.executable, str(vis_script), *cmd[1:]]
            else:
                new_cmd = [sys.executable, str(eng_script), *cmd[1:]]
            if env_overrides:
                env = dict(kw.get("env") or os.environ)
                env.update(env_overrides)
                kw["env"] = env
            return real_popen(what, new_cmd, role=role, **kw)

        tok = tokenizer or ByteTokenizer()
        with mock.patch.object(server, "popen", patched_popen):
            engine = StrataEngine("strata-poly", args)
            vis = None
            if vision_cfg is not None:
                vcfg = {
                    "exe": "strata-vision",
                    "mmproj": str(tmp / "mmproj.gguf"),
                    "model": str(tmp / "model.gguf"),
                    **vision_cfg,
                }
                vis = server.Vision(vcfg, env=env_overrides)
            svc = Service(engine, tok, ChatTemplate(CHAT_TEMPLATE_PATH), vision=vis)
            if slot_save_path is not None:
                svc.slot_save_path = str(slot_save_path)
            for k, v in svc_attrs.items():
                setattr(svc, k, v)
            httpd = serve(svc, port=0)
            host = "127.0.0.1"
            port = httpd.server_address[1]
            try:
                yield RunningFakeServer(
                    base_url=f"http://{host}:{port}",
                    host=host,
                    port=port,
                    engine=engine,
                    service=svc,
                    httpd=httpd,
                    tmpdir=tmp,
                    log_path=log_path,
                    rawlog_path=rawlog_path,
                    engine_script=eng_script,
                    vision_script=vis_script,
                )
            finally:
                httpd.shutdown()
                httpd.server_close()
                if vis is not None:
                    try:
                        vis.close()
                    except Exception:
                        pass
                engine.unload()


# --------------------------------------------------------------------------- Live Binary & Runner Wrappers


def probe_binary_capabilities(exe_path: str | Path, timeout: float = 10.0) -> dict[str, Any]:
    """Run lightweight `<exe> --help` without loading any model to inspect CLI capabilities."""
    p = Path(exe_path)
    if not p.exists():
        return {"exists": False, "returncode": None, "flags": set(), "raw": ""}
    res = subprocess.run(
        [str(p), "--help"],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    combined = (res.stdout or "") + "\n" + (res.stderr or "")
    flags = {
        tok
        for tok in combined.split()
        if tok.startswith("--") and len(tok) > 2
    }
    return {
        "exists": True,
        "returncode": res.returncode,
        "flags": flags,
        "raw": combined,
    }


def run_cli_probe(
    exe_path: str | Path,
    cli_args: list[str],
    env: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> subprocess.CompletedProcess[str]:
    merged_env = dict(os.environ)
    if env:
        merged_env.update(env)
    return subprocess.run(
        [str(exe_path), *cli_args],
        capture_output=True,
        text=True,
        env=merged_env,
        timeout=timeout,
        check=False,
    )


def run_ctest(build_dir: str | Path, regex: str | None = None, timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
    cmd = ["ctest", "--test-dir", str(build_dir), "--output-on-failure"]
    if regex:
        cmd += ["-R", regex]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def run_tools_check(steps: str, timeout: float = 300.0) -> subprocess.CompletedProcess[str]:
    check_script = REPO_ROOT / "tools" / "check"
    return subprocess.run(
        [sys.executable, str(check_script), "--only", steps],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
