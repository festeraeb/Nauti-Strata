"""Reusable opaque-box test harnesses, fake/live engine adapters, HTTP/SSE client, and sparse KLD/PPL evaluator."""
from __future__ import annotations

import contextlib
import ctypes
import gc
import hashlib
import http.client
import importlib.util
import json
import math
import os
import re
import secrets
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
from e2e_overnight.locks import HeadroomError


def ensure_terminal_paths() -> None:
    """Ensure `terminal/` and `terminal/tools/` are importable on `sys.path`."""
    for p in (str(TOOLS_DIR), str(TERMINAL_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)


ensure_terminal_paths()

import logits_dump  # noqa: E402
from serve import server  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, Service, StrataEngine, serve  # noqa: E402


CHAT_TEMPLATE_PATH = TERMINAL_DIR / "serve" / "chat_template.jinja"
SVE1_MAGIC = 0x31455653  # 'SVE1' little-endian
STPK_MAGIC = b"STPK"
STPK_VERSION = 1
STPK_HEADER_BYTES = 64
STPK_HEADER_STRUCT = struct.Struct("<4sIIIIIIIQ24s")
STPK_REC_PREFIX = struct.Struct("<Iiifff")
LOGS_MAGIC = logits_dump.MAGIC  # 0x53474F4C ('LOGS')
LOGS_HEADER_STRUCT = logits_dump.HEADER  # <iiiiq (24 bytes)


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


def make_dummy_safetensors(path: str | Path, payload_bytes: int = 2048) -> Path:
    """Write a non-trivial offline safetensors stub (>= 1 KiB) for fake-engine tests."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    header = json.dumps({"__metadata__": {"format": "pt"}, "dummy": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}}).encode("utf-8")
    pad = (8 - (len(header) % 8)) % 8
    header = header + b" " * pad
    body = b"\x00" * max(2, int(payload_bytes))
    p.write_bytes(struct.pack("<Q", len(header)) + header + body)
    return p


def make_vision_shm_name(prefix: str = "sv") -> str:
    """Generate an M6-B compliant unpredictable SHM name (`Local\\...` on Windows, `/...` <= 30 chars on POSIX)."""
    pid_x = f"{os.getpid():x}"
    rand_x = secrets.token_hex(6)
    if os.name == "nt":
        return f"Local\\{prefix}_{pid_x}_{rand_x}"[:64]
    return f"/{prefix}_{pid_x[-4:]}_{rand_x}"[:30]


class OsShmRegion:
    """Cross-platform OS shared memory helper matching M6-B `vision_shm.hpp` (`Local\\...` / `/...`)."""

    def __init__(self, name: str, size: int, *, handle=None, ptr: int | None = None, mm=None, unlink_on_close: bool = False) -> None:
        self.name = name
        self.size = size
        self._handle = handle
        self._ptr = ptr
        self._mm = mm
        self._unlink_on_close = unlink_on_close
        self._closed = False

    @classmethod
    def create(cls, name: str, nbytes: int, unlink_on_close: bool = False) -> OsShmRegion:
        if nbytes <= 0:
            raise ValueError("nbytes must be positive")
        if os.name == "nt":
            from ctypes import wintypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateFileMappingW.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.LPCWSTR]
            k32.CreateFileMappingW.restype = wintypes.HANDLE
            k32.MapViewOfFile.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.c_size_t]
            k32.MapViewOfFile.restype = ctypes.c_void_p
            k32.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
            k32.UnmapViewOfFile.restype = wintypes.BOOL
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            k32.CloseHandle.restype = wintypes.BOOL
            hi = (nbytes >> 32) & 0xFFFFFFFF
            lo = nbytes & 0xFFFFFFFF
            h = k32.CreateFileMappingW(wintypes.HANDLE(-1), None, 0x04, hi, lo, name)
            err = ctypes.get_last_error()
            if not h:
                raise OSError(err, f"CreateFileMappingW({name}) failed ({err})")
            if err == 183:  # ERROR_ALREADY_EXISTS
                k32.CloseHandle(h)
                raise FileExistsError(f"shared memory segment already exists: {name}")
            ptr = k32.MapViewOfFile(h, 0x0002 | 0x0004, 0, 0, nbytes)
            if not ptr:
                err2 = ctypes.get_last_error()
                k32.CloseHandle(h)
                raise OSError(err2, f"MapViewOfFile({name}) failed ({err2})")
            return cls(name, nbytes, handle=h, ptr=ptr, unlink_on_close=unlink_on_close)

        import mmap
        import _posixshmem

        fd = _posixshmem.shm_open(name, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        try:
            os.ftruncate(fd, nbytes)
            mm = mmap.mmap(fd, nbytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        except BaseException:
            os.close(fd)
            try:
                _posixshmem.shm_unlink(name)
            except OSError:
                pass
            raise
        os.close(fd)
        return cls(name, nbytes, mm=mm, unlink_on_close=unlink_on_close)

    @classmethod
    def open_readonly(cls, name: str, nbytes: int) -> OsShmRegion:
        if nbytes <= 0:
            raise ValueError("nbytes must be positive")
        if os.name == "nt":
            from ctypes import wintypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenFileMappingW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
            k32.OpenFileMappingW.restype = wintypes.HANDLE
            k32.MapViewOfFile.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.c_size_t]
            k32.MapViewOfFile.restype = ctypes.c_void_p
            h = k32.OpenFileMappingW(0x0004, False, name)
            if not h:
                err = ctypes.get_last_error()
                raise FileNotFoundError(f"OpenFileMappingW({name}) failed ({err})")
            ptr = k32.MapViewOfFile(h, 0x0004, 0, 0, nbytes)
            if not ptr:
                err = ctypes.get_last_error()
                k32.CloseHandle.argtypes = [wintypes.HANDLE]
                k32.CloseHandle(h)
                raise OSError(err, f"MapViewOfFile({name}) failed ({err})")
            return cls(name, nbytes, handle=h, ptr=ptr, unlink_on_close=False)

        import mmap
        import _posixshmem

        fd = _posixshmem.shm_open(name, os.O_RDONLY, 0)
        try:
            st_sz = os.fstat(fd).st_size
            if st_sz < nbytes:
                raise ValueError(f"shared memory {name} smaller than expected ({st_sz} < {nbytes})")
            mm = mmap.mmap(fd, nbytes, mmap.MAP_SHARED, mmap.PROT_READ)
        finally:
            os.close(fd)
        return cls(name, nbytes, mm=mm, unlink_on_close=False)

    @classmethod
    def open_readwrite(cls, name: str, nbytes: int) -> OsShmRegion:
        if nbytes <= 0:
            raise ValueError("nbytes must be positive")
        if os.name == "nt":
            from ctypes import wintypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenFileMappingW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
            k32.OpenFileMappingW.restype = wintypes.HANDLE
            k32.MapViewOfFile.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.c_size_t]
            k32.MapViewOfFile.restype = ctypes.c_void_p
            h = k32.OpenFileMappingW(0x0002, False, name)
            if not h:
                err = ctypes.get_last_error()
                raise FileNotFoundError(f"OpenFileMappingW({name}) failed ({err})")
            ptr = k32.MapViewOfFile(h, 0x0002, 0, 0, nbytes)
            if not ptr:
                err = ctypes.get_last_error()
                k32.CloseHandle.argtypes = [wintypes.HANDLE]
                k32.CloseHandle(h)
                raise OSError(err, f"MapViewOfFile({name}) failed ({err})")
            return cls(name, nbytes, handle=h, ptr=ptr, unlink_on_close=False)

        import mmap
        import _posixshmem

        fd = _posixshmem.shm_open(name, os.O_RDWR, 0)
        try:
            st_sz = os.fstat(fd).st_size
            if st_sz < nbytes:
                raise ValueError(f"shared memory {name} smaller than expected ({st_sz} < {nbytes})")
            mm = mmap.mmap(fd, nbytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        finally:
            os.close(fd)
        return cls(name, nbytes, mm=mm, unlink_on_close=False)

    def write(self, data: bytes) -> None:
        if self._closed:
            raise RuntimeError("OsShmRegion is closed")
        if len(data) > self.size:
            raise ValueError(f"payload ({len(data)}) exceeds SHM size ({self.size})")
        if os.name == "nt":
            if data:
                ctypes.memmove(self._ptr, data, len(data))
        else:
            self._mm[: len(data)] = data

    def read(self, nbytes: int | None = None) -> bytes:
        if self._closed:
            raise RuntimeError("OsShmRegion is closed")
        n = self.size if nbytes is None else min(int(nbytes), self.size)
        if os.name == "nt":
            return ctypes.string_at(self._ptr, n)
        return bytes(self._mm[:n])

    def unlink(self) -> None:
        if os.name != "nt":
            import _posixshmem

            try:
                _posixshmem.shm_unlink(self.name)
            except FileNotFoundError:
                pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if os.name == "nt":
            from ctypes import wintypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            if self._ptr is not None:
                k32.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
                k32.UnmapViewOfFile(self._ptr)
                self._ptr = None
            if self._handle is not None:
                k32.CloseHandle.argtypes = [wintypes.HANDLE]
                k32.CloseHandle(self._handle)
                self._handle = None
        else:
            if self._mm is not None:
                self._mm.close()
                self._mm = None
            if self._unlink_on_close:
                self.unlink()

    def __enter__(self) -> OsShmRegion:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def posix_shm_exists(name: str) -> bool:
    if os.name == "nt":
        return False
    import _posixshmem

    try:
        fd = _posixshmem.shm_open(name, os.O_RDONLY, 0)
        os.close(fd)
        return True
    except FileNotFoundError:
        return False


# --------------------------------------------------------------------------- Sparse Logits, STPK v1 & kld_bench.py (F6)


_KLD_BENCH_MOD_CACHE: dict[Path, Any] = {}


def resolve_kld_bench_path(explicit: Path | None = None) -> Path | None:
    """Resolve `terminal/tools/kld_bench.py` via explicit CLI (fail-closed) -> env -> repo tools -> sibling m2-p1-kld."""
    if explicit is not None:
        p = Path(explicit)
        return p.resolve() if p.is_file() else None
    candidates: list[Path] = []
    env_p = os.environ.get("STRATA_E2E_KLD_BENCH_PATH", "").strip()
    if env_p:
        candidates.append(Path(env_p))
    candidates.append(TOOLS_DIR / "kld_bench.py")
    candidates.append(REPO_ROOT.parent / "m2-p1-kld" / "terminal" / "tools" / "kld_bench.py")
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


def load_kld_bench(explicit: Path | None = None) -> Any:
    """Dynamically load `kld_bench.py` without mutating sys.modules collisions."""
    p = resolve_kld_bench_path(explicit)
    if p is None:
        raise FileNotFoundError("kld_bench.py not found via --kld-bench-path, TOOLS_DIR, or sibling m2-p1-kld")
    cached = _KLD_BENCH_MOD_CACHE.get(p)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location("strata_kld_bench_mod", str(p))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load kld_bench module from {p}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _KLD_BENCH_MOD_CACHE[p] = mod
    return mod


def run_kld_bench(
    kld_bench_path: str | Path,
    subcmd: str,
    args: list[str] | tuple[str, ...] = (),
    timeout: float = 600.0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(kld_bench_path), subcmd, *list(args)],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def run_kld_dense_check(
    kld_bench_path: str | Path,
    ref_stpk: str | Path,
    cand_stpk: str | Path,
    ref_raw: str | Path,
    cand_raw: str | Path,
    n_vocab: int | None = None,
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Run `kld_bench.py dense-check` and parse `dense_mean_kld`, `sparse_mean_kld`, `top1_parity`."""
    args = [
        "--ref-stpk", str(ref_stpk),
        "--cand-stpk", str(cand_stpk),
        "--ref-raw", str(ref_raw),
        "--cand-raw", str(cand_raw),
    ]
    if n_vocab is not None and n_vocab > 0:
        args.extend(["--vocab", str(int(n_vocab))])
    res = run_kld_bench(kld_bench_path, "dense-check", args, timeout=timeout)
    if res.returncode != 0:
        raise RuntimeError(f"kld_bench dense-check failed (rc={res.returncode}): {res.stdout}\n{res.stderr}")
    out_text = res.stdout.strip()
    m_d = re.search(r"dense_mean_kld=([^\s,]+)", out_text)
    m_s = re.search(r"sparse_mean_kld=([^\s,]+)", out_text)
    m_diff = re.search(r"max_abs_diff=([^\s,]+)", out_text)
    m_t1 = re.search(r"top1_parity=(\d+)/(\d+)", out_text)
    if not (m_d and m_s and m_t1):
        raise RuntimeError(f"unexpected dense-check output: {out_text!r}")
    matched = int(m_t1.group(1))
    total = max(1, int(m_t1.group(2)))
    return {
        "dense_mean_kld": float(m_d.group(1)),
        "sparse_mean_kld": float(m_s.group(1)),
        "max_abs_diff": float(m_diff.group(1)) if m_diff else None,
        "top1_parity": matched / total,
        "top1_matched": matched,
        "top1_total": total,
        "raw_stdout": out_text,
    }


def score_stpk_files(
    kld_bench_path: str | Path,
    ref_stpk: str | Path,
    cand_stpk: str | Path,
) -> dict[str, Any]:
    """Score two `STPK` v1 traces via `kld_bench.score_pair` and normalize `overall` + `buckets`."""
    kb = load_kld_bench(Path(kld_bench_path))
    raw = kb.score_pair(ref_stpk, cand_stpk)
    buckets = dict(raw["buckets"])
    overall = buckets.get("overall", {})
    return {
        **raw,
        "overall": overall,
        "buckets": buckets,
    }


def assert_kld_gate(
    report: dict[str, Any],
    *,
    max_mean_kld: float,
    max_abs_dppl_pct: float,
    min_top1_pct: float,
    required_buckets: tuple[str, ...] = ("overall",),
) -> None:
    """Enforce hard numeric gates on Mean KLD, exact dPPL (%), and Top-1 agreement (%) across buckets."""
    buckets = report.get("buckets") or {}
    if "overall" not in buckets and "overall" in report:
        buckets = {**buckets, "overall": report["overall"]}

    for bname in required_buckets:
        b = buckets.get(bname)
        assert b is not None and b.get("count", 0) > 0, f"missing or empty required KLD bucket {bname!r}: {report}"

    for bname, b in buckets.items():
        if not b or b.get("count", 0) == 0:
            continue
        mean_kld = b.get("mean_kld")
        assert mean_kld is not None and math.isfinite(mean_kld), f"invalid mean_kld in bucket {bname!r}: {b}"
        assert mean_kld <= max_mean_kld, (
            f"KLD gate failed in {bname}: mean_kld={mean_kld:.6e} > {max_mean_kld:.6e}"
        )

        rel_ppl_pct = b.get("rel_ppl_pct")
        assert rel_ppl_pct is not None and math.isfinite(rel_ppl_pct), f"missing exact rel_ppl_pct (dPPL) in {bname!r}: {b}"
        assert abs(rel_ppl_pct) <= max_abs_dppl_pct, (
            f"dPPL gate failed in {bname}: rel_ppl_pct={rel_ppl_pct:+.4f}% exceeds +/-{max_abs_dppl_pct:.4f}%"
        )

        top1_pct = b.get("top1_agree_pct")
        if top1_pct is None and b.get("top1_agree") is not None:
            top1_pct = 100.0 * float(b["top1_agree"])
        assert top1_pct is not None and math.isfinite(top1_pct), f"missing top1_agree_pct in {bname!r}: {b}"
        assert top1_pct >= min_top1_pct, (
            f"Top-1 gate failed in {bname}: top1_agree_pct={top1_pct:.2f}% < {min_top1_pct:.2f}%"
        )


def build_live_kld_corpus(
    kld_bench_path: str | Path,
    model_path: str | Path,
    out_dir: str | Path,
    n_tokens: int = 32769,
) -> tuple[Path, list[int]]:
    """Build a deterministic repo code+doc `.ids` corpus tokenized via GGUF tokenizer (`kld_bench.build_corpus_text`)."""
    kb = load_kld_bench(Path(kld_bench_path))
    from gguf_reader import GGUFFile
    from strata_tokenizer import Tokenizer

    mpath = Path(model_path).resolve()
    md = GGUFFile(mpath).metadata
    tok = Tokenizer.from_gguf(mpath)

    corpus_repo = REPO_ROOT if (REPO_ROOT / "engine" / "src" / "poly" / "engine.cpp").is_file() else Path(kld_bench_path).resolve().parents[2]
    base_text, _ = kb.build_corpus_text(corpus_repo)

    ids: list[int] = []
    add_bos = bool(md.get("tokenizer.ggml.add_bos_token", False))
    bos_id = md.get("tokenizer.ggml.bos_token_id")
    if add_bos and bos_id is not None:
        ids.append(int(bos_id))

    part = 0
    while len(ids) < n_tokens:
        seg = base_text if part == 0 else f"\n# === PART: {part} ===\n{base_text}"
        ids.extend(tok.encode(seg, parse_special=False))
        part += 1

    ids = [int(t) for t in ids[:n_tokens]]
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    ids_path = out_p / f"corpus_{n_tokens}.ids"
    ids_path.write_text(",".join(str(x) for x in ids) + "\n", encoding="utf-8")
    return ids_path, ids


def verify_stpk_header(path: str | Path, min_records: int = 1, min_vocab: int = 1) -> dict[str, Any]:
    """Read and validate an `STPK` v1 64-byte binary header without loading all records into RAM."""
    p = Path(path)
    if not p.is_file() or p.stat().st_size < STPK_HEADER_BYTES:
        raise ValueError(f"{p}: missing or truncated STPK header")
    with open(p, "rb") as fh:
        raw = fh.read(STPK_HEADER_BYTES)
    magic, version, hbytes, top_k, n_vocab, n_records, flags, rec_bytes, start_pos, _ = STPK_HEADER_STRUCT.unpack(raw)
    if magic != STPK_MAGIC:
        raise ValueError(f"{p}: invalid STPK magic {magic!r}")
    if version != STPK_VERSION or hbytes < STPK_HEADER_BYTES or top_k <= 0 or n_vocab < min_vocab:
        raise ValueError(f"{p}: invalid STPK header fields version={version} top_k={top_k} n_vocab={n_vocab} (min_vocab={min_vocab})")
    if rec_bytes != 24 + 8 * top_k:
        raise ValueError(f"{p}: invalid STPK record_bytes={rec_bytes} (expected {24 + 8 * top_k})")
    if n_records < min_records:
        raise ValueError(f"{p}: STPK n_records={n_records} < required {min_records}")
    expected_sz = hbytes + n_records * rec_bytes
    actual_sz = p.stat().st_size
    if actual_sz != expected_sz:
        raise ValueError(f"{p}: STPK file size {actual_sz} != expected {expected_sz}")
    return {
        "version": version,
        "header_bytes": hbytes,
        "top_k": top_k,
        "n_vocab": n_vocab,
        "n_records": n_records,
        "flags": flags,
        "record_bytes": rec_bytes,
        "eval_start_pos": start_pos,
    }


@dataclass
class SparseLogitRecord:
    pos: int
    token_id: int
    target_logp: float
    logsumexp: float
    top_k_ids: np.ndarray
    top_k_logps: np.ndarray
    target_token_id: int = -1
    tail_mass: float = 0.0

    def __post_init__(self) -> None:
        if self.target_token_id < 0 and self.token_id >= 0:
            self.target_token_id = int(self.token_id)


class SparseLogitsTrace:
    """STPK v1 (64B header + 24+8K record) & `LOGS` (0x53474F4C) sparse Top-K (`K=128`) reader/writer."""

    VERSION = STPK_VERSION
    DEFAULT_N_VOCAB = 32768

    @classmethod
    def _validate_record(cls, rec: SparseLogitRecord, top_k: int | None = None) -> None:
        if rec.pos < 0:
            raise ValueError(f"negative record position: {rec.pos}")
        if top_k is not None and (len(rec.top_k_ids) != top_k or len(rec.top_k_logps) != top_k):
            raise ValueError(f"record top_k length mismatch (expected {top_k})")
        if len(rec.top_k_ids) == 0 or len(rec.top_k_ids) != len(rec.top_k_logps):
            raise ValueError("empty or mismatched top_k arrays")
        if not (math.isfinite(rec.target_logp) and math.isfinite(rec.logsumexp)):
            raise ValueError("non-finite target_logp or logsumexp")
        if not np.all(np.isfinite(np.asarray(rec.top_k_logps, dtype=np.float64))):
            raise ValueError("non-finite top_k_logps")

    @classmethod
    def write_binary(
        cls,
        path: str | Path,
        records: list[SparseLogitRecord],
        top_k: int = DEFAULT_TOP_K,
        n_vocab: int = DEFAULT_N_VOCAB,
        eval_start_pos: int = 0,
    ) -> Path:
        if top_k <= 0:
            raise ValueError("top_k must be >= 1")
        if n_vocab <= 0:
            raise ValueError("n_vocab must be >= 1")
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        rec_bytes = 24 + 8 * int(top_k)
        with open(p, "wb") as fh:
            fh.write(
                STPK_HEADER_STRUCT.pack(
                    STPK_MAGIC,
                    STPK_VERSION,
                    STPK_HEADER_BYTES,
                    int(top_k),
                    int(n_vocab),
                    len(records),
                    3,
                    rec_bytes,
                    int(eval_start_pos),
                    b"\x00" * 24,
                )
            )
            for rec in records:
                cls._validate_record(rec, top_k=top_k)
                t_id = int(rec.target_token_id if rec.target_token_id >= 0 else rec.token_id)
                lps = np.asarray(rec.top_k_logps, dtype=np.float32)
                tail = float(rec.tail_mass) if rec.tail_mass > 0.0 else max(0.0, 1.0 - float(np.exp(lps.astype(np.float64)).sum()))
                fh.write(
                    STPK_REC_PREFIX.pack(
                        int(rec.pos),
                        int(rec.token_id),
                        t_id,
                        float(rec.target_logp),
                        float(rec.logsumexp),
                        float(tail),
                    )
                )
                fh.write(np.asarray(rec.top_k_ids, dtype="<i4").tobytes())
                fh.write(lps.astype("<f4").tobytes())
        return p

    @classmethod
    def read_binary(cls, path: str | Path) -> list[SparseLogitRecord]:
        p = Path(path)
        data = p.read_bytes()
        if len(data) < STPK_HEADER_BYTES or data[:4] != STPK_MAGIC:
            raise ValueError("invalid STPK sparse logits header (expected STPK)")
        magic, version, hbytes, top_k, n_vocab, n_records, _flags, rec_bytes, _start_pos, _ = STPK_HEADER_STRUCT.unpack(
            data[:STPK_HEADER_BYTES]
        )
        if magic != STPK_MAGIC or version != STPK_VERSION or hbytes < STPK_HEADER_BYTES or top_k <= 0 or n_vocab <= 0:
            raise ValueError(f"unsupported STPK header: version={version} hbytes={hbytes} top_k={top_k} n_vocab={n_vocab}")
        expected_rec = 24 + 8 * top_k
        if rec_bytes != expected_rec:
            raise ValueError(f"STPK record_bytes mismatch: {rec_bytes} != {expected_rec}")
        expected_total = hbytes + n_records * rec_bytes
        if len(data) != expected_total:
            raise ValueError(f"truncated/corrupt STPK file: {len(data)} != {expected_total}")
        out: list[SparseLogitRecord] = []
        off = hbytes
        for _ in range(n_records):
            pos, tok_id, tgt_id, t_logp, lse, tail = STPK_REC_PREFIX.unpack_from(data, off)
            if not (math.isfinite(t_logp) and math.isfinite(lse)):
                raise ValueError(f"non-finite logit metadata at pos={pos}")
            ids_off = off + 24
            logps_off = ids_off + top_k * 4
            ids = np.frombuffer(data[ids_off:logps_off], dtype="<i4").copy()
            logps = np.frombuffer(data[logps_off : off + rec_bytes], dtype="<f4").copy()
            if not np.all(np.isfinite(logps)):
                raise ValueError(f"non-finite top_k_logps at pos={pos}")
            out.append(
                SparseLogitRecord(
                    pos=pos,
                    token_id=tok_id,
                    target_logp=float(t_logp),
                    logsumexp=float(lse),
                    top_k_ids=ids,
                    top_k_logps=logps,
                    target_token_id=tgt_id,
                    tail_mass=float(tail),
                )
            )
            off += rec_bytes
        return out

    @classmethod
    def write_jsonl(cls, path: str | Path, records: list[SparseLogitRecord]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            for rec in records:
                cls._validate_record(rec)
                t_id = int(rec.target_token_id if rec.target_token_id >= 0 else rec.token_id)
                fh.write(json.dumps({
                    "pos": rec.pos,
                    "token_id": rec.token_id,
                    "target_token_id": t_id,
                    "target_logp": rec.target_logp,
                    "logsumexp": rec.logsumexp,
                    "tail_mass": rec.tail_mass,
                    "top_k_ids": np.asarray(rec.top_k_ids, dtype=np.int32).tolist(),
                    "top_k_logps": np.asarray(rec.top_k_logps, dtype=np.float32).tolist(),
                }) + "\n")
        return p

    @classmethod
    def read_jsonl(cls, path: str | Path) -> list[SparseLogitRecord]:
        out: list[SparseLogitRecord] = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            ids_raw = obj.get("top_k_ids", obj.get("topk_ids"))
            logps_raw = obj.get("top_k_logps", obj.get("topk_logps"))
            rec = SparseLogitRecord(
                pos=int(obj["pos"]),
                token_id=int(obj["token_id"]),
                target_logp=float(obj["target_logp"]),
                logsumexp=float(obj["logsumexp"]),
                top_k_ids=np.asarray(ids_raw, dtype=np.int32),
                top_k_logps=np.asarray(logps_raw, dtype=np.float32),
                target_token_id=int(obj.get("target_token_id", obj["token_id"])),
                tail_mass=float(obj.get("tail_mass", 0.0)),
            )
            cls._validate_record(rec)
            out.append(rec)
        return out

    @classmethod
    def from_logits_row(
        cls,
        pos: int,
        row: Any,
        token_id: int | None = None,
        top_k: int = DEFAULT_TOP_K,
    ) -> SparseLogitRecord:
        if pos < 0:
            raise ValueError(f"negative position: {pos}")
        if top_k <= 0:
            raise ValueError("top_k must be >= 1")
        arr = np.asarray(row, dtype=np.float64)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("logits row must be a non-empty 1D array")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"non-finite logit values at pos={pos}")
        m = float(np.max(arr))
        lse = float(m + math.log(float(np.exp(arr - m).sum())))
        logps = arr - lse
        k = min(int(top_k), arr.size)
        order = np.lexsort((np.arange(arr.size, dtype=np.int64), -logps))[:k]
        tid = int(order[0]) if token_id is None else int(token_id)
        if tid < 0 or tid >= arr.size:
            raise ValueError(f"token_id {tid} out of range [0, {arr.size})")
        top_lps = logps[order].astype(np.float32)
        tail = max(0.0, 1.0 - float(np.exp(top_lps.astype(np.float64)).sum()))
        return SparseLogitRecord(
            pos=int(pos),
            token_id=tid,
            target_logp=float(logps[tid]),
            logsumexp=lse,
            top_k_ids=order.astype(np.int32),
            top_k_logps=top_lps,
            target_token_id=tid,
            tail_mass=tail,
        )

    @classmethod
    def write_logs(
        cls,
        path: str | Path,
        rows_by_record: list[tuple[int, int, np.ndarray]],
    ) -> Path:
        """Write a `LOGS` (0x53474F4C) binary dump compatible with `terminal/tools/logits_dump.py`."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as fh:
            for rec_idx, start_pos, rows in rows_by_record:
                arr = np.asarray(rows, dtype=np.float32)
                if arr.ndim == 1:
                    arr = arr[None, :]
                if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
                    raise ValueError(f"invalid LOGS record shape: {arr.shape}")
                t_len, n_vocab = int(arr.shape[0]), int(arr.shape[1])
                fh.write(LOGS_HEADER_STRUCT.pack(LOGS_MAGIC, t_len, n_vocab, int(rec_idx), int(start_pos)))
                fh.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())
        return p

    @classmethod
    def read_logs(
        cls,
        path: str | Path,
        top_k: int = DEFAULT_TOP_K,
        target_ids: dict[int, int] | None = None,
    ) -> list[SparseLogitRecord]:
        """Parse a `LOGS` (0x53474F4C) binary dump via `terminal/tools/logits_dump.records`."""
        out: list[SparseLogitRecord] = []
        for _rec_idx, _t, _n_vocab, start_pos, rows in logits_dump.records(str(path)):
            for offset, row in enumerate(rows):
                pos = int(start_pos) + offset
                tid = target_ids.get(pos) if target_ids is not None else None
                out.append(cls.from_logits_row(pos=pos, row=row, token_id=tid, top_k=top_k))
        return out

    @classmethod
    def read_f32_dumps(
        cls,
        prompt_path: str | Path | None,
        decode_path: str | Path | None,
        n_vocab: int,
        prompt_len: int = 0,
        token_ids: list[int] | None = None,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[SparseLogitRecord]:
        """Read `poly_logits_dump` raw `.f32` (`prompt_logits.f32` / `decode_logits.f32`) files."""
        if n_vocab <= 0:
            raise ValueError("n_vocab must be > 0")
        out: list[SparseLogitRecord] = []
        pos_cursor = 0
        for p in (prompt_path, decode_path):
            if p is None:
                continue
            fp = Path(p)
            if not fp.exists() or fp.stat().st_size == 0:
                continue
            raw = np.fromfile(fp, dtype=np.float32)
            if raw.size % n_vocab != 0:
                raise ValueError(f"{fp}: float32 count {raw.size} not divisible by n_vocab={n_vocab}")
            mat = raw.reshape((-1, n_vocab))
            for r_idx in range(mat.shape[0]):
                pos = (prompt_len + r_idx) if (p == decode_path and prompt_len > 0 and pos_cursor == 0) else pos_cursor
                tid = token_ids[pos] if token_ids is not None and pos < len(token_ids) else None
                out.append(cls.from_logits_row(pos=pos, row=mat[r_idx], token_id=tid, top_k=top_k))
                pos_cursor = pos + 1
        return out

    @classmethod
    def read_any(
        cls,
        path: str | Path,
        top_k: int = DEFAULT_TOP_K,
        target_ids: dict[int, int] | None = None,
    ) -> list[SparseLogitRecord]:
        p = Path(path)
        head = p.read_bytes()[:4]
        if head == STPK_MAGIC:
            return cls.read_binary(p)
        if head == struct.pack("<i", LOGS_MAGIC):
            return cls.read_logs(p, top_k=top_k, target_ids=target_ids)
        return cls.read_jsonl(p)


def _record_kl(ref: SparseLogitRecord, cand: SparseLogitRecord) -> float:
    """Compute symmetric 4-partition sparse KL(ref || cand) over Top-K union + residual tail mass."""
    if len(ref.top_k_ids) == 0 or len(cand.top_k_ids) == 0:
        raise ValueError("empty top_k_ids in SparseLogitRecord")
    if not (math.isfinite(ref.target_logp) and math.isfinite(ref.logsumexp)):
        raise ValueError("non-finite ref metadata")
    if not (math.isfinite(cand.target_logp) and math.isfinite(cand.logsumexp)):
        raise ValueError("non-finite cand metadata")
    r_logps_arr = np.asarray(ref.top_k_logps, dtype=np.float64)
    c_logps_arr = np.asarray(cand.top_k_logps, dtype=np.float64)
    if not (np.all(np.isfinite(r_logps_arr)) and np.all(np.isfinite(c_logps_arr))):
        raise ValueError("non-finite top_k_logps")

    r_ids_arr = [int(x) for x in ref.top_k_ids]
    c_ids_arr = [int(x) for x in cand.top_k_ids]

    r_max = float(np.max(r_logps_arr))
    r_sum_raw = float(np.exp(r_logps_arr - r_max).sum() * math.exp(r_max))
    r_shift = math.log(r_sum_raw) if r_sum_raw > 1.0 else 0.0

    c_max = float(np.max(c_logps_arr))
    c_sum_raw = float(np.exp(c_logps_arr - c_max).sum() * math.exp(c_max))
    c_shift = math.log(c_sum_raw) if c_sum_raw > 1.0 else 0.0

    ref_map = {tid: float(lp) - r_shift for tid, lp in zip(r_ids_arr, r_logps_arr)}
    cand_map = {tid: float(lp) - c_shift for tid, lp in zip(c_ids_arr, c_logps_arr)}

    p_map = {tid: math.exp(lp) for tid, lp in ref_map.items()}
    q_map = {tid: math.exp(lp) for tid, lp in cand_map.items()}

    p_sum = min(1.0, sum(p_map.values()))
    q_sum = min(1.0, sum(q_map.values()))
    t_r = max(0.0, 1.0 - p_sum)
    t_c = max(0.0, 1.0 - q_sum)

    p_min = min(p_map.values())
    q_min = min(q_map.values())

    shared = set(ref_map) & set(cand_map)
    mr = [tid for tid in ref_map if tid not in cand_map]
    mc = [tid for tid in cand_map if tid not in ref_map]

    kl = 0.0
    for tid in shared:
        p = p_map[tid]
        if p > 0.0:
            kl += p * (ref_map[tid] - cand_map[tid])

    c_overshoot = c_sum_raw > 1.0 + 1e-6
    smooth_floor = (
        max(1e-3, max(0.0, c_sum_raw - 1.0), max(0.0, r_sum_raw - 1.0))
        if (c_overshoot or r_sum_raw > 1.0 + 1e-6)
        else 1e-12
    )

    q_mr_used = 0.0
    if mr:
        p_mr = sum(p_map[tid] for tid in mr)
        q_mr = min(t_c, len(mr) * q_min)
        q_mr_used = q_mr
        if q_mr <= 0.0:
            q_mr = min(1.0, smooth_floor) if (t_c <= 1e-9 and c_overshoot) else 1e-12
        if p_mr > 0.0:
            kl += p_mr * math.log(p_mr / q_mr)

    p_mc = 0.0
    if mc:
        p_mc = min(t_r, len(mc) * p_min)
        q_mc = sum(q_map[tid] for tid in mc)
        if p_mc > 0.0 and q_mc > 0.0:
            kl += p_mc * math.log(p_mc / q_mc)

    p_both = max(0.0, t_r - p_mc)
    q_both = max(0.0, t_c - q_mr_used)
    if p_both > 1e-12:
        if q_both < 1e-6:
            q_eff = max(q_both, smooth_floor if c_overshoot else 1e-12)
        else:
            q_eff = q_both
        kl += p_both * math.log(p_both / q_eff)

    if not math.isfinite(kl):
        raise ValueError(f"non-finite KL result: {kl}")
    return max(0.0, kl)


def _record_top1_id(rec: SparseLogitRecord) -> int:
    ids = np.asarray(rec.top_k_ids, dtype=np.int64)
    logps = np.asarray(rec.top_k_logps, dtype=np.float64)
    if ids.size == 0 or ids.size != logps.size:
        raise ValueError("invalid top_k record arrays")
    if not np.all(np.isfinite(logps)):
        raise ValueError("non-finite top_k_logps")
    best_idx = int(np.lexsort((ids, -logps))[0])
    return int(ids[best_idx])


def compute_bucketed_kld_ppl_top1(
    ref_records: list[SparseLogitRecord],
    cand_records: list[SparseLogitRecord],
    buckets: tuple[tuple[int, int | None, str], ...] = KLD_BUCKETS,
) -> dict[str, Any]:
    """Evaluate Mean KLD, exact ref/cand PPL & dPPL (%), and Top-1 agreement across length buckets."""
    if not ref_records or len(ref_records) != len(cand_records):
        raise ValueError(
            f"record count mismatch or empty trace: ref={len(ref_records)}, cand={len(cand_records)}"
        )
    by_bucket: dict[str, list[tuple[int, float, float, float, int]]] = {name: [] for _, _, name in buckets}
    overall: list[tuple[int, float, float, float, int]] = []
    for r, c in zip(ref_records, cand_records):
        if r.pos < 0:
            raise ValueError(f"negative position: {r.pos}")
        if r.pos != c.pos:
            raise ValueError(f"misaligned position: ref.pos={r.pos} != cand.pos={c.pos}")
        kl = _record_kl(r, c)
        top1_match = 1 if _record_top1_id(r) == _record_top1_id(c) else 0
        entry = (r.pos, kl, float(r.target_logp), float(c.target_logp), top1_match)
        overall.append(entry)
        matched = False
        for lo, hi, name in buckets:
            if r.pos >= lo and (hi is None or r.pos < hi):
                by_bucket[name].append(entry)
                matched = True
                break
        if not matched:
            raise ValueError(f"position {r.pos} did not match any KLD bucket")

    def summarize(items: list[tuple[int, float, float, float, int]]) -> dict[str, Any]:
        if not items:
            return {
                "count": 0,
                "mean_kld": None,
                "max_kld": None,
                "max_kld_pos": None,
                "ref_ppl": None,
                "ppl": None,
                "delta_ppl": None,
                "rel_ppl_pct": None,
                "top1_agree": None,
                "top1_agree_pct": None,
            }
        best = max(items, key=lambda x: x[1])
        mean_r_lp = sum(x[2] for x in items) / len(items)
        mean_c_lp = sum(x[3] for x in items) / len(items)
        ref_ppl = math.exp(-mean_r_lp)
        cand_ppl = math.exp(-mean_c_lp)
        delta_ppl = cand_ppl - ref_ppl
        rel_ppl_pct = (100.0 * delta_ppl / ref_ppl) if ref_ppl > 0.0 else 0.0
        t1 = sum(x[4] for x in items) / len(items)
        return {
            "count": len(items),
            "mean_kld": sum(x[1] for x in items) / len(items),
            "max_kld": best[1],
            "max_kld_pos": best[0],
            "ref_ppl": ref_ppl,
            "ppl": cand_ppl,
            "delta_ppl": delta_ppl,
            "rel_ppl_pct": rel_ppl_pct,
            "top1_agree": t1,
            "top1_agree_pct": 100.0 * t1,
        }

    overall_sum = summarize(overall)
    bucket_map = {name: summarize(by_bucket[name]) for _, _, name in buckets}
    bucket_map["overall"] = overall_sum
    return {
        "overall": overall_sum,
        "buckets": bucket_map,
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
            logsumexp=r_lse, top_k_ids=r_ids, top_k_logps=r_logps, target_token_id=target_id,
        ))
        cand_list.append(SparseLogitRecord(
            pos=pos, token_id=target_id, target_logp=float(c_logps[c_idx]),
            logsumexp=c_lse, top_k_ids=c_ids, top_k_logps=c_logps, target_token_id=target_id,
        ))
    return ref_list, cand_list


# --------------------------------------------------------------------------- Fake Subprocess Engine & Vision


FAKE_ENGINE_SCRIPT = r'''import ctypes, json, os, pathlib, queue, struct, sys, threading, time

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
            print(f"strata-poly: {name} needs a value", file=sys.stderr, flush=True)
            sys.exit(2)
        return args[i + 1]
    return default

# Validate CLI contracts cleanly (mirroring main.cpp loop BEFORE usage check at L2338)
model_path = flag_val("--model", "")
want_serve = has_flag("--serve")
toks_arg = flag_val("--tokens", "")

kv_fmt = flag_val("--kv", "fp16")
if kv_fmt not in ("fp16", "q8_0", "q4_0", "int8", "int8k", "fp8", "auto"):
    print(f"strata-poly: --kv {kv_fmt}: unknown format (use fp16, q8_0, q4_0, int8, int8k or fp8)", file=sys.stderr, flush=True)
    sys.exit(2)

metal_mem = flag_val("--metal-memory", "balanced")
if metal_mem not in ("legacy", "balanced"):
    print("strata-poly: --metal-memory requires legacy or balanced", file=sys.stderr, flush=True)
    sys.exit(2)

loopcd_hidden = float(flag_val("--loopcd-hidden", "0.0"))
if not (0.0 <= loopcd_hidden <= 1.0):
    print(f"strata-poly: --loopcd-hidden {loopcd_hidden}: expected a number from 0 to 1", file=sys.stderr, flush=True)
    sys.exit(2)

ram_experts_mib = int(flag_val("--ram-experts-mib", "-2"))
raw_vram_res = int(flag_val("--vram-reserve-mib", "512"))
raw_threads = int(flag_val("--threads", "0"))
max_ctx = int(flag_val("--max-context", "4096"))
prompt_batch = int(flag_val("--prompt-batch", "512"))
window = int(flag_val("--window", "0"))
tail_skip = int(flag_val("--tail-skip", "0"))
defer_rank = flag_val("--defer-rank", "-1")
skip_weight = float(flag_val("--skip-weight", "0.0"))
cache_bias = float(flag_val("--cache-bias", "0.0"))
slots = int(flag_val("--batch", "0"))
max_slots = int(flag_val("--max-slots", "16"))
prompt_cache = int(flag_val("--prompt-cache", "0"))
prompt_cache_every = int(flag_val("--prompt-cache-every", "0"))
pin_cache_mib = int(flag_val("--pin-cache-mib", "0"))
conv_mib_raw = flag_val("--conversation-cache-mib", "auto")
conv_slots = int(flag_val("--conversation-cache-slots", "4"))
conv_min_tokens = int(flag_val("--conversation-cache-min-tokens", "0"))
conv_min_free = int(flag_val("--conversation-cache-min-free-mib", "2560"))
draft_model_arg = flag_val("--draft-model")

if not model_path or (not want_serve and not toks_arg):
    print("usage: strata-poly --model MODEL.gguf [--serve|--tokens ...] [options]", file=sys.stderr, flush=True)
    sys.exit(2)

if slots < 0 or slots > max_slots:
    print("strata-poly: --batch takes 0 to 16", file=sys.stderr, flush=True)
    sys.exit(2)

most_mib = 1 << 24
conv_mib = 0 if conv_mib_raw == "auto" else int(conv_mib_raw)
if (prompt_cache < 0 or prompt_cache_every < 0 or conv_mib < 0 or conv_mib > most_mib
        or pin_cache_mib < 0 or pin_cache_mib > most_mib or conv_slots < 0 or conv_slots > 1024
        or conv_min_tokens < 0 or conv_min_free < 0 or conv_min_free > most_mib):
    print("strata-poly: a cache option is negative or too large", file=sys.stderr, flush=True)
    sys.exit(2)

fit = int(flag_val("--fit", str(slots)))
lock_experts = has_flag("--lock-experts")
cold_lut = has_flag("--cold-lut")
vram_pool = has_flag("--vram-pool")
vram_reserve_mib = 512 if raw_vram_res < 0 else raw_vram_res
threads = 0 if raw_threads <= 0 else raw_threads

if max_ctx < 16:
    print("strata-poly: the context must be at least 16 tokens", file=sys.stderr, flush=True)
    sys.exit(1)

if prompt_batch < 1 or prompt_batch > 4096:
    print("strata-poly: a prompt batch is 1 to 4096 tokens", file=sys.stderr, flush=True)
    sys.exit(1)

if window < 0 or window > 8:
    print("strata-poly: a window is 1 to 8 tokens, or 0 for the model's own", file=sys.stderr, flush=True)
    sys.exit(1)

if tail_skip < 0:
    print("strata-poly: --tail-skip (STRATA_ROUTE_TAIL_SKIP) cannot be negative", file=sys.stderr, flush=True)
    sys.exit(1)

if defer_rank not in ("off", "none") and int(defer_rank) < -1:
    print("strata-poly: --defer-rank (STRATA_DEFER_RANK) must be -1 (off) or non-negative", file=sys.stderr, flush=True)
    sys.exit(1)

if not (0.0 <= skip_weight < 1.0):
    print("strata-poly: --skip-weight is a share of a token's experts' weight: 0 (off) up to below 1", file=sys.stderr, flush=True)
    sys.exit(1)

if not (0.0 <= cache_bias <= 16.0):
    print("strata-poly: --cache-bias is added to a router score: 0 (off) up to 16", file=sys.stderr, flush=True)
    sys.exit(1)

def _model_loadable(mp):
    p = pathlib.Path(mp)
    if not p.exists():
        return False
    head = p.read_bytes()[:24]
    if head == b"GGUF":
        return True
    if len(head) < 24 or head[:4] != b"GGUF":
        return False
    _ver, n_tensors = struct.unpack("<IQ", head[4:16])
    return n_tensors <= 1_000_000

if has_flag("--fail-load") or not _model_loadable(model_path):
    if want_serve:
        print("ERR failed to load model weights", flush=True)
    print("strata-poly: failed to load model weights", file=sys.stderr, flush=True)
    sys.exit(1)

if draft_model_arg is not None:
    dp = pathlib.Path(draft_model_arg)
    if not dp.is_file() or dp.stat().st_size < 16:
        if want_serve:
            print("ERR failed to load draft model", flush=True)
        print(f"strata-poly: failed to load draft model {draft_model_arg}", file=sys.stderr, flush=True)
        sys.exit(1)

non_loop_model = has_flag("--non-loop-model")
loopspec = has_flag("--loopspec") and not non_loop_model
batch_mtp = has_flag("--batch-mtp")
dflash2 = draft_model_arg is not None
card_far = os.environ.get("STRATA_POLY_CARD_FAR") == "1"
vram_ahead = os.environ.get("STRATA_POLY_AHEAD") == "1"
kv_resident = int(flag_val("--kv-resident", "0"))
vram_elastic = 0 if has_flag("--no-vram-elastic") else 1
bin_tok = 0 if os.environ.get("STRATA_BIN_TOK", "1") == "0" else 1
fail_window = has_flag("--fail-window")
SR = has_flag("--slotread")
REUSE = has_flag("--reuse")
READF = has_flag("--readfield")
PINS_ON = has_flag("--pins") or (flag_val("--pin-dir") is not None)
DRAFTS = has_flag("--drafts") or batch_mtp or dflash2 or loopspec
PPK = int(flag_val("--pp-every", "1"))
SLOW_PREFILL = has_flag("--slow-prefill")
FREEZE_GEN = has_flag("--freeze-gen")
STEP = float(flag_val("--step-s", "0.015"))
CH = int(flag_val("--chunk-size", "32"))
LOG_PATH = flag_val("--log")
RAWLOG_PATH = flag_val("--rawlog")
log_fh = open(LOG_PATH, "a", encoding="utf-8") if LOG_PATH else None
raw_fh = open(RAWLOG_PATH, "a", encoding="utf-8") if RAWLOG_PATH else None

def _read_shm_readonly(name, nbytes):
    if os.name == "nt":
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenFileMappingW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
        k32.OpenFileMappingW.restype = wintypes.HANDLE
        k32.MapViewOfFile.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.c_size_t]
        k32.MapViewOfFile.restype = ctypes.c_void_p
        k32.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        h = k32.OpenFileMappingW(0x0004, False, name)
        if not h:
            raise FileNotFoundError(name)
        ptr = k32.MapViewOfFile(h, 0x0004, 0, 0, nbytes)
        if not ptr:
            k32.CloseHandle(h)
            raise OSError("MapViewOfFile failed")
        try:
            return ctypes.string_at(ptr, nbytes)
        finally:
            k32.UnmapViewOfFile(ptr)
            k32.CloseHandle(h)
    import mmap
    import _posixshmem
    fd = _posixshmem.shm_open(name, os.O_RDONLY, 0)
    try:
        st_sz = os.fstat(fd).st_size
        if st_sz < nbytes:
            raise ValueError("short shm")
        mm = mmap.mmap(fd, nbytes, mmap.MAP_SHARED, mmap.PROT_READ)
        try:
            return bytes(mm[:nbytes])
        finally:
            mm.close()
    finally:
        os.close(fd)

if not want_serve:
    print("111,107,44,32,100,111,110,101,46", flush=True)
    if vram_ahead and not card_far and not batch_mtp and ram_experts_mib == -1:
        print(
            "prompt 8 tokens 4000.0 tok/s, generated 9 tokens 1800.0 tok/s (length); experts from VRAM 50.0%, "
            "CPU experts 1.0 ms/token, router wait 0.1 ms/token, 0 experts swapped into VRAM, "
            "12 experts uploaded ahead for 6 uses, 0 left out, 0 of 0 guessed tokens right",
            file=sys.stderr,
            flush=True,
        )
    else:
        print("prompt 8 tokens = 0 reused + 8 read in 2.0 ms (4000.0 tok/s), generated 9 tokens in 5.0 ms (1800.0 tok/s)",
              file=sys.stderr, flush=True)
    if cold_lut:
        print("strata-poly: cold T-MAC LUT (native, avx2): repacked 128 cold experts in 0.12 s (1.50 GiB -> 0.90 GiB, 40.0% RAM saved)",
              file=sys.stderr, flush=True)
    if defer_rank not in ("-1", "off", "none"):
        print(f"strata-poly: expert deferral rank {defer_rank}: overlap enabled", file=sys.stderr, flush=True)
        print("deferred 4 CPU expert evaluations", file=sys.stderr, flush=True)
    sys.exit(0)

pe_cores = threads if threads > 0 else 8
if slots > 0 and kv_resident > 0:
    print("strata-poly: --kv-resident is disabled under --batch > 0 in this release", file=sys.stderr, flush=True)
elif slots == 0 and kv_resident > 0:
    print(f"strata-poly: KV resident: {kv_resident} cells in VRAM, 128 in pinned RAM (ping-pong streaming + GDN prefetch)",
          file=sys.stderr, flush=True)
if lock_experts and ram_experts_mib > 0:
    pool_mib = max(1, ram_experts_mib // 2)
    lut_mib = (ram_experts_mib - pool_mib) if cold_lut else 0
    print(
        f"strata-poly: bounded pinned RAM: asked={ram_experts_mib} MiB, safe_avail=16384 MiB, "
        f"budget={ram_experts_mib} MiB -> pool={pool_mib} MiB (512 slots), "
        f"cold_lut={lut_mib} MiB ({128 if cold_lut else 0}/512 experts), kept=0 MiB",
        file=sys.stderr, flush=True,
    )
    print(f"strata-poly: pinned host cold buffers: {ram_experts_mib} / {ram_experts_mib} MiB (locked)",
          file=sys.stderr, flush=True)
if cold_lut:
    print("strata-poly: cold T-MAC LUT (native, avx2): repacked 128 cold experts in 0.12 s (1.50 GiB -> 0.90 GiB, 40.0% RAM saved)",
          file=sys.stderr, flush=True)
if card_far:
    print("strata-poly: experts the card lacks: copied by the card from the mirror (STRATA_POLY_CARD_FAR=1)",
          file=sys.stderr, flush=True)
if kv_fmt == "q8_0":
    print("strata-poly: q8_0 KV cache: 2048 bytes a row", file=sys.stderr, flush=True)
elif kv_fmt == "q4_0":
    print("strata-poly: q4_0 KV cache: 1024 bytes a row (512 K + 512 V)", file=sys.stderr, flush=True)
if loopspec or loopcd_hidden > 0.0:
    print(f"strata-poly: LoopCD-Hidden active (omega={loopcd_hidden:.2f}, passes=3)", file=sys.stderr, flush=True)
elif has_flag("--loopspec") and non_loop_model:
    print("strata-poly: LoopCD-Hidden disabled (non-loop model)", file=sys.stderr, flush=True)
print(f"strata-poly: Metal optimize=on memory={metal_mem} kv={kv_fmt}", file=sys.stderr, flush=True)

quit_workers = threading.Event()
if os.name == "nt":
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    ready_ev = threading.Event()
    started = [0]
    started_lk = threading.Lock()
    def _worker_thread():
        k32.SetThreadPriority(ctypes.c_void_p(-2), ctypes.c_int(-1))  # THREAD_PRIORITY_BELOW_NORMAL
        with started_lk:
            started[0] += 1
            if started[0] >= pe_cores:
                ready_ev.set()
        quit_workers.wait()
    for _ in range(pe_cores):
        threading.Thread(target=_worker_thread, daemon=True).start()
    ready_ev.wait(timeout=2.0)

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
    "sessions=1",
    "vision_shm=1",
    f"bin_tok={bin_tok}",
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
    buf = sys.stdin.buffer
    while True:
        raw_l = buf.readline()
        if not raw_l:
            break
        s = raw_l.decode("utf-8", errors="replace").rstrip("\r\n").strip()
        if s == "STOP":
            stop.set()
            continue
        bin_ids = None
        if s.startswith(("GEN ", "BGEN ", "GENI ", "BGENI ")):
            sp = s.rfind(" ")
            if sp != -1 and s[sp + 1:].startswith("bin=") and s[sp + 5:].isdigit():
                n_tok = int(s[sp + 5:])
                need = n_tok * 4
                got = bytearray()
                while len(got) < need:
                    chunk = buf.read(need - len(got))
                    if not chunk:
                        break
                    got.extend(chunk)
                if len(got) != need:
                    break
                bin_ids = list(struct.unpack(f"<{n_tok}i", got))
                s = s[:sp]
        lines_q.put((s, bin_ids))
    lines_q.put((None, None))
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
co_pending = []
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
        item = lines_q.get(timeout=STEP if active else None)
    except queue.Empty:
        item = ("", None)
    line, bin_ids = item
    if line is None or line == "QUIT":
        quit_workers.set()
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
        if len(parts) >= 3:
            try:
                b = int(parts[1])
                c_ids = [int(x) for x in parts[2].split(",") if x != ""]
            except ValueError:
                b = -1
                c_ids = []
            if 0 <= b < slots and len(c_ids) >= 3 and all(x >= 0 for x in c_ids):
                co_pending.append((b, c_ids))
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
        vram_cur_reserve = req_r
        eslots = max(100, 4000 - req_r // 2)
        ecache = max(256, 4096 - req_r // 2)
        dev_s = (
            f" cards=0:{ecache}:{req_r}|1:2048:2048 device={parts[2]} vram_free_on_device_mib={req_r}"
            if len(parts) > 2
            else ""
        )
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
        kv_start = 3 if is_batch else 2
        ids = [str(x) for x in bin_ids] if bin_ids is not None else f[-1].split(",")
        tail_limit = len(f) if bin_ids is not None else len(f) - 1
        prefill_only = (f[0] == "GEN") and ("prefill=1" in f[kv_start:tail_limit])
        pad_id = None
        for kv_tok in f[kv_start:tail_limit]:
            if kv_tok.startswith("image_pad="):
                try:
                    pad_id = int(kv_tok.split("=", 1)[1])
                except ValueError:
                    pad_id = -1
        co_set = list(co_pending)
        co_pending.clear()
        co_used = []
        if is_batch and not is_img and slot is not None and 0 <= slot < slots:
            seen_co = set()
            for cb, cids in co_set:
                if cb != slot and cb not in active and cb not in seen_co:
                    seen_co.add(cb)
                    co_used.append((cb, cids))
        if is_img:
            emb_path = f[-1] if bin_ids is not None else f[-2]
            if emb_path.startswith("shm:"):
                seg = emb_path[4:]
                col = seg.rfind(":")
                if col <= 0 or col + 1 >= len(seg) or not seg[col + 1:].isdigit():
                    print("ERR bad shm picture segment", flush=True)
                    continue
                shm_name = seg[:col]
                nbytes = int(seg[col + 1:])
                if nbytes < 20:
                    print("ERR bad shm picture byte count", flush=True)
                    continue
                try:
                    data = _read_shm_readonly(shm_name, nbytes)
                except FileNotFoundError:
                    print(f"ERR cannot open shm {shm_name}", flush=True)
                    continue
                except Exception as exc:
                    print(f"ERR bad SVE1 shm: {exc}", flush=True)
                    continue
                magic, sn, snx, sny, sdim = struct.unpack("<5i", data[:20])
                need = 20 + sn * sdim * 4
                if magic != 0x31455653 or sn <= 0 or snx < 1 or sny < 1 or snx * sny != sn or sdim <= 0 or len(data) < need:
                    print("ERR bad SVE1 SHM payload", flush=True)
                    continue
                vals = struct.unpack(f"<{sn * sdim}f", data[20:need])
                if not all((-1e6 < v < 1e6) for v in vals):
                    print("ERR bad SVE1 SHM nonfinite", flush=True)
                    continue
                if pad_id is not None and pad_id >= 0:
                    iids_chk = [int(x) for x in ids]
                    if iids_chk.count(pad_id) != sn or (iids_chk and iids_chk[-1] == pad_id):
                        print("ERR picture token placeholder mismatch", flush=True)
                        continue
            else:
                ep = pathlib.Path(emb_path)
                if not ep.exists():
                    print(f"ERR cannot open {emb_path}", flush=True)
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
                    l2, b2 = lines_q.get_nowait()
                except queue.Empty:
                    break
                if l2 and l2.startswith("BYIELD "):
                    ys = int(l2.split()[1])
                    if len(ids) - 1 - q > CH and (slot is None or ys == slot) and given is None and not prefill_only:
                        given = (ys, q)
                elif l2 == "STOP":
                    stop.set()
                else:
                    held.append((l2, b2))
            for hitem in held:
                lines_q.put(hitem)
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
            for cb, cids in co_used:
                print(f"BCOK {cb} {len(cids)}", flush=True)
        continue
    if line:
        print("ERR unknown " + line[:32], flush=True)
        continue
    window_step()
'''


FAKE_VISION_SCRIPT = r'''import ctypes, os, pathlib, re, struct, sys

args = sys.argv[1:]
gpu = "--gpu" in args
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

def _valid_shm_name(name):
    if os.name == "nt":
        return bool(re.match(r"^Local\\[A-Za-z0-9_.-]+$", name)) and len(name) <= 64
    return bool(re.match(r"^/[A-Za-z0-9_.-]+$", name)) and len(name) <= 30

class _ShmReg:
    def __init__(self):
        self.name = ""
        self.size = 0
        self.handle = None
        self.ptr = None
        self.mm = None
        self.unlink_on_close = False

    def create(self, name, nbytes, unlink_when_closed):
        self.close()
        if not _valid_shm_name(name):
            return f"invalid shared memory name: {name}"
        if nbytes <= 0 or nbytes > (1 << 31):
            return "invalid shared memory size"
        if os.name == "nt":
            from ctypes import wintypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateFileMappingW.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.LPCWSTR]
            k32.CreateFileMappingW.restype = wintypes.HANDLE
            k32.MapViewOfFile.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.c_size_t]
            k32.MapViewOfFile.restype = ctypes.c_void_p
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            hi, lo = (nbytes >> 32) & 0xFFFFFFFF, nbytes & 0xFFFFFFFF
            h = k32.CreateFileMappingW(wintypes.HANDLE(-1), None, 0x04, hi, lo, name)
            err = ctypes.get_last_error()
            if not h:
                return f"CreateFileMappingW failed (error {err})"
            if err == 183:  # ERROR_ALREADY_EXISTS
                k32.CloseHandle(h)
                return f"shared memory segment already exists: {name}"
            p = k32.MapViewOfFile(h, 0x0002 | 0x0004, 0, 0, nbytes)
            if not p:
                err2 = ctypes.get_last_error()
                k32.CloseHandle(h)
                return f"MapViewOfFile failed (error {err2})"
            self.name, self.size, self.handle, self.ptr, self.unlink_on_close = name, nbytes, h, p, unlink_when_closed
            return ""
        import mmap
        import _posixshmem
        try:
            fd = _posixshmem.shm_open(name, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        except OSError as exc:
            return f"shm_open failed ({exc})"
        try:
            os.ftruncate(fd, nbytes)
            mm = mmap.mmap(fd, nbytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        except BaseException as exc:
            os.close(fd)
            try:
                _posixshmem.shm_unlink(name)
            except OSError:
                pass
            return f"mmap failed ({exc})"
        os.close(fd)
        self.name, self.size, self.mm, self.unlink_on_close = name, nbytes, mm, unlink_when_closed
        return ""

    def read_bytes(self, nbytes):
        if os.name == "nt":
            return ctypes.string_at(self.ptr, nbytes)
        return bytes(self.mm[:nbytes])

    def write_bytes(self, blob):
        if os.name == "nt":
            ctypes.memmove(self.ptr, blob, len(blob))
        else:
            self.mm[:len(blob)] = blob

    def unmap_view(self):
        if os.name == "nt" and self.ptr is not None:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
            k32.UnmapViewOfFile(self.ptr)
            self.ptr = None
        elif self.mm is not None:
            self.mm.close()
            self.mm = None

    def close(self):
        self.unmap_view()
        if os.name == "nt":
            if self.handle is not None:
                from ctypes import wintypes
                k32 = ctypes.WinDLL("kernel32", use_last_error=True)
                k32.CloseHandle.argtypes = [wintypes.HANDLE]
                k32.CloseHandle(self.handle)
                self.handle = None
        elif self.unlink_on_close and self.name:
            import _posixshmem
            try:
                _posixshmem.shm_unlink(self.name)
            except OSError:
                pass
        self.name, self.size, self.unlink_on_close = "", 0, False

def _open_ro(name, nbytes):
    if not _valid_shm_name(name):
        raise ValueError(f"invalid shared memory name: {name}")
    if os.name == "nt":
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenFileMappingW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
        k32.OpenFileMappingW.restype = wintypes.HANDLE
        k32.MapViewOfFile.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.c_size_t]
        k32.MapViewOfFile.restype = ctypes.c_void_p
        k32.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        h = k32.OpenFileMappingW(0x0004, False, name)
        if not h:
            raise FileNotFoundError(name)
        p = k32.MapViewOfFile(h, 0x0004, 0, 0, nbytes)
        if not p:
            k32.CloseHandle(h)
            raise OSError("MapViewOfFile failed")
        try:
            return ctypes.string_at(p, nbytes)
        finally:
            k32.UnmapViewOfFile(p)
            k32.CloseHandle(h)
    import mmap
    import _posixshmem
    fd = _posixshmem.shm_open(name, os.O_RDONLY, 0)
    try:
        mm = mmap.mmap(fd, nbytes, mmap.MAP_SHARED, mmap.PROT_READ)
        try:
            return bytes(mm[:nbytes])
        finally:
            mm.close()
    finally:
        os.close(fd)

out_dim = 64
print(f"READY {out_dim} own shm=1", flush=True)

in_shm = _ShmReg()
held_handles = {}
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    if line == "QUIT":
        break
    if line.startswith("REL "):
        out_name = line[4:].strip()
        reg = held_handles.pop(out_name, None)
        if reg is not None:
            reg.close()
        continue
    if line.startswith("INSHM "):
        parts = line.split()
        if len(parts) != 3 or not parts[2].isdigit():
            print("ERR expected: INSHM <name> <bytes>", flush=True)
            continue
        shm_name, shm_bytes = parts[1], int(parts[2])
        err = in_shm.create(shm_name, shm_bytes, True)
        if err:
            print(f"ERR {err}", flush=True)
            continue
        print(f"OK {shm_bytes}", flush=True)
        continue
    is_encs = line.startswith("ENCS ")
    if not is_encs and not line.startswith("ENC "):
        print("ERR expected: ENC <image> <output> or ENCS <in_spec> <out_spec>", flush=True)
        continue
    rest = line[5:] if is_encs else line[4:]
    idx = rest.rfind(" ")
    if idx <= 0:
        print("ERR expected: ENC <image> <output> or ENCS <in_spec> <out_spec>", flush=True)
        continue
    img_spec = rest[:idx].strip()
    out_spec = rest[idx + 1:].strip()

    if is_encs and img_spec.startswith("shm:"):
        seg = img_spec[4:]
        col = seg.rfind(":")
        if col <= 0 or col + 1 >= len(seg) or not seg[col + 1:].isdigit():
            print(f"ERR bad input shm spec {img_spec}", flush=True)
            continue
        in_name, in_bytes = seg[:col], int(seg[col + 1:])
        if in_shm.name == in_name:
            if in_bytes > in_shm.size:
                print(f"ERR input shm {in_name} smaller than {in_bytes} bytes", flush=True)
                continue
            raw_img = in_shm.read_bytes(in_bytes)
        else:
            try:
                raw_img = _open_ro(in_name, in_bytes)
            except Exception as exc:
                print(f"ERR {exc}", flush=True)
                continue
    else:
        if img_spec.lower().startswith("shm:"):
            print(f"ERR cannot read the image {img_spec}", flush=True)
            continue
        img_path = pathlib.Path(img_spec)
        if not img_path.exists():
            print("ERR image file not found", flush=True)
            continue
        raw_img = img_path.read_bytes()

    if b"CORRUPT" in raw_img or len(raw_img) < 8:
        print("ERR corrupt image data", flush=True)
        continue

    n, nx, ny = 4, 2, 2
    header = struct.pack("<5i", 0x31455653, n, nx, ny, out_dim)
    payload = struct.pack(f"<{n * out_dim}f", *[0.125 * ((i % 7) + 1) for i in range(n * out_dim)])
    blob = header + payload
    total_bytes = len(blob)

    if is_encs and out_spec.startswith("shm:"):
        out_name = out_spec[4:]
        reg = _ShmReg()
        err = reg.create(out_name, total_bytes, False)
        if err:
            print(f"ERR {err}", flush=True)
            continue
        reg.write_bytes(blob)
        reg.unmap_view()
        if os.name == "nt":
            held_handles[out_name] = reg
        else:
            reg.close()
        print(f"OK {n} {nx} {ny} 2 {total_bytes}", flush=True)
    else:
        if out_spec.lower().startswith("shm:"):
            print(f"ERR invalid output file {out_spec}", flush=True)
            continue
        out_path = pathlib.Path(out_spec)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(blob)
        print(f"OK {n} {nx} {ny} 2", flush=True)

for _reg in held_handles.values():
    _reg.close()
held_handles.clear()
in_shm.close()
'''


# --------------------------------------------------------------------------- Telemetry, PDH, Thread Priorities & Bounded Pressure


def _gpu_luid_prefix_win(device_idx: int = 0) -> str | None:
    if sys.platform != "win32":
        return None
    from ctypes import wintypes

    try:
        nv = ctypes.CDLL("nvcuda.dll")
        if nv.cuInit(0) != 0:
            return None
        dev = ctypes.c_int()
        if nv.cuDeviceGet(ctypes.byref(dev), device_idx) != 0:
            return None

        class _LUID(ctypes.Structure):
            _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

        luid = _LUID()
        node = ctypes.c_uint()
        if nv.cuDeviceGetLuid(ctypes.byref(luid), ctypes.byref(node), dev) != 0:
            return None
        return f"luid_0x{luid.HighPart & 0xFFFFFFFF:08X}_0x{luid.LowPart:08X}_phys_0".lower()
    except OSError:
        return None


if sys.platform == "win32":
    from ctypes import wintypes as _wt

    class _PDH_FMT_COUNTERVALUE_DOUBLE(ctypes.Structure):
        _fields_ = [("CStatus", _wt.DWORD), ("doubleValue", ctypes.c_double)]

    class _PDH_FMT_COUNTERVALUE_ITEM_DOUBLE(ctypes.Structure):
        _fields_ = [("szName", _wt.LPWSTR), ("FmtValue", _PDH_FMT_COUNTERVALUE_DOUBLE)]


class PdhMonitor:
    """Windows PDH telemetry for hard page faults (`Pages Input/sec`, `Page Reads/sec`) and WDDM GPU memory."""

    PDH_FMT_DOUBLE = 0x00000200
    PDH_MORE_DATA = 0x800007D2

    def __init__(self, luid_prefix: str | None = None) -> None:
        self.available = False
        self.q_sys = None
        self.q_proc = None
        self.sys_counters: dict[str, Any] = {}
        self.proc_counters: dict[str, Any] = {}
        self._last_pid: int | None = None
        if sys.platform != "win32":
            return
        from ctypes import wintypes as wt

        self.pdh = ctypes.WinDLL("pdh.dll")
        self.pdh.PdhOpenQueryW.argtypes = [wt.LPCWSTR, ctypes.c_void_p, ctypes.POINTER(wt.HANDLE)]
        self.pdh.PdhOpenQueryW.restype = wt.DWORD
        self.pdh.PdhCloseQuery.argtypes = [wt.HANDLE]
        self.pdh.PdhCloseQuery.restype = wt.DWORD
        self.pdh.PdhAddEnglishCounterW.argtypes = [wt.HANDLE, wt.LPCWSTR, ctypes.c_void_p, ctypes.POINTER(wt.HANDLE)]
        self.pdh.PdhAddEnglishCounterW.restype = wt.DWORD
        self.pdh.PdhCollectQueryData.argtypes = [wt.HANDLE]
        self.pdh.PdhCollectQueryData.restype = wt.DWORD
        self.pdh.PdhGetFormattedCounterValue.argtypes = [
            wt.HANDLE, wt.DWORD, ctypes.POINTER(wt.DWORD), ctypes.POINTER(_PDH_FMT_COUNTERVALUE_DOUBLE)
        ]
        self.pdh.PdhGetFormattedCounterValue.restype = wt.DWORD
        self.pdh.PdhGetFormattedCounterArrayW.argtypes = [
            wt.HANDLE, wt.DWORD, ctypes.POINTER(wt.DWORD), ctypes.POINTER(wt.DWORD), ctypes.c_void_p
        ]
        self.pdh.PdhGetFormattedCounterArrayW.restype = wt.DWORD

        self.luid_prefix = (luid_prefix or _gpu_luid_prefix_win() or "").lower()
        self.q_sys = wt.HANDLE()
        self.q_proc = wt.HANDLE()
        self._open_sys_query()
        self._open_proc_query()
        self.available = bool(self.q_sys or self.q_proc)

    def _open_sys_query(self) -> None:
        from ctypes import wintypes as wt

        if self.pdh.PdhOpenQueryW(None, None, ctypes.byref(self.q_sys)) != 0:
            self.q_sys = wt.HANDLE()
            return
        for name, path in {
            "pages_input_sec": r"\Memory\Pages Input/sec",
            "page_reads_sec": r"\Memory\Page Reads/sec",
        }.items():
            h = wt.HANDLE()
            if self.pdh.PdhAddEnglishCounterW(self.q_sys, path, None, ctypes.byref(h)) == 0:
                self.sys_counters[name] = h
        self.pdh.PdhCollectQueryData(self.q_sys)

    def _open_proc_query(self) -> None:
        from ctypes import wintypes as wt

        if self.q_proc:
            self.pdh.PdhCloseQuery(self.q_proc)
            self.q_proc = wt.HANDLE()
        self.proc_counters.clear()
        if self.pdh.PdhOpenQueryW(None, None, ctypes.byref(self.q_proc)) != 0:
            self.q_proc = wt.HANDLE()
            return
        for name, path in {
            "gpu_proc_ded": r"\GPU Process Memory(*)\Dedicated Usage",
            "gpu_proc_shr": r"\GPU Process Memory(*)\Shared Usage",
        }.items():
            h = wt.HANDLE()
            if self.pdh.PdhAddEnglishCounterW(self.q_proc, path, None, ctypes.byref(h)) == 0:
                self.proc_counters[name] = h
        self.pdh.PdhCollectQueryData(self.q_proc)

    def _read_scalar(self, h: Any) -> float | None:
        from ctypes import wintypes as wt

        if not h:
            return None
        val = _PDH_FMT_COUNTERVALUE_DOUBLE()
        ctype = wt.DWORD()
        rc = self.pdh.PdhGetFormattedCounterValue(h, self.PDH_FMT_DOUBLE, ctypes.byref(ctype), ctypes.byref(val))
        if rc == 0 and val.CStatus in (0, 1):
            return float(val.doubleValue)
        return None

    def _read_array(self, h: Any) -> list[tuple[str, float]]:
        from ctypes import wintypes as wt

        if not h:
            return []
        buf_sz = wt.DWORD(0)
        count = wt.DWORD(0)
        rc = self.pdh.PdhGetFormattedCounterArrayW(h, self.PDH_FMT_DOUBLE, ctypes.byref(buf_sz), ctypes.byref(count), None)
        if rc != self.PDH_MORE_DATA or buf_sz.value == 0:
            return []
        buf = ctypes.create_string_buffer(buf_sz.value)
        rc = self.pdh.PdhGetFormattedCounterArrayW(h, self.PDH_FMT_DOUBLE, ctypes.byref(buf_sz), ctypes.byref(count), buf)
        if rc != 0:
            return []
        arr = ctypes.cast(buf, ctypes.POINTER(_PDH_FMT_COUNTERVALUE_ITEM_DOUBLE))
        out: list[tuple[str, float]] = []
        for i in range(count.value):
            item = arr[i]
            if item.FmtValue.CStatus in (0, 1) and item.szName:
                out.append((item.szName.lower(), float(item.FmtValue.doubleValue)))
        return out

    def sample(self, target_pid: int | None = None) -> dict[str, float]:
        if sys.platform != "win32" or not self.available:
            return {}
        out: dict[str, float] = {}
        if self.q_sys:
            self.pdh.PdhCollectQueryData(self.q_sys)
            for k in ("pages_input_sec", "page_reads_sec"):
                v = self._read_scalar(self.sys_counters.get(k))
                if v is not None:
                    out[k] = v

        if target_pid is not None and target_pid != self._last_pid:
            self._last_pid = target_pid
            self._open_proc_query()

        if self.q_proc and target_pid is not None:
            self.pdh.PdhCollectQueryData(self.q_proc)
            tag = f"pid_{target_pid}_"
            d_items = self._read_array(self.proc_counters.get("gpu_proc_ded"))
            s_items = self._read_array(self.proc_counters.get("gpu_proc_shr"))
            p_ded = [v for n, v in d_items if tag in n and (not self.luid_prefix or self.luid_prefix in n)]
            p_shr = [v for n, v in s_items if tag in n and (not self.luid_prefix or self.luid_prefix in n)]
            if not p_ded and not p_shr:
                self._open_proc_query()
                self.pdh.PdhCollectQueryData(self.q_proc)
                d_items = self._read_array(self.proc_counters.get("gpu_proc_ded"))
                s_items = self._read_array(self.proc_counters.get("gpu_proc_shr"))
                p_ded = [v for n, v in d_items if tag in n and (not self.luid_prefix or self.luid_prefix in n)]
                p_shr = [v for n, v in s_items if tag in n and (not self.luid_prefix or self.luid_prefix in n)]
            if p_ded:
                out["wddm_proc_dedicated_mib"] = sum(p_ded) / (1024 * 1024)
            if p_shr:
                out["wddm_proc_shared_mib"] = sum(p_shr) / (1024 * 1024)
        return out

    def close(self) -> None:
        if sys.platform != "win32":
            return
        if self.q_sys:
            self.pdh.PdhCloseQuery(self.q_sys)
            self.q_sys = None
        if self.q_proc:
            self.pdh.PdhCloseQuery(self.q_proc)
            self.q_proc = None


def inspect_windows_thread_priorities(pid: int) -> list[int]:
    """Query Win32 `GetThreadPriority` for all threads of `pid` (`-1` == `THREAD_PRIORITY_BELOW_NORMAL`)."""
    if sys.platform != "win32":
        return []
    from ctypes import wintypes as wt

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenThread.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
    k32.OpenThread.restype = wt.HANDLE
    k32.GetThreadPriority.argtypes = [wt.HANDLE]
    k32.GetThreadPriority.restype = ctypes.c_int
    k32.CloseHandle.argtypes = [wt.HANDLE]
    k32.CloseHandle.restype = wt.BOOL

    THREAD_QUERY_LIMITED_INFORMATION = 0x0800
    THREAD_PRIORITY_ERROR_RETURN = 0x7FFFFFFF
    out: list[int] = []
    for th in psutil.Process(pid).threads():
        h = k32.OpenThread(THREAD_QUERY_LIMITED_INFORMATION, False, int(th.id))
        if not h:
            continue
        try:
            prio = int(k32.GetThreadPriority(h))
            if prio != THREAD_PRIORITY_ERROR_RETURN:
                out.append(prio)
        finally:
            k32.CloseHandle(h)
    return out


def detect_windows_p_core_count() -> tuple[int, int, int]:
    """Return `(p_cores, e_cores, total_physical_cores)` via Win32 `GetLogicalProcessorInformationEx`."""
    if sys.platform != "win32":
        return 0, 0, 0
    from ctypes import wintypes as wt

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetLogicalProcessorInformationEx.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(wt.DWORD)]
    k32.GetLogicalProcessorInformationEx.restype = wt.BOOL

    buf_len = wt.DWORD(0)
    k32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(buf_len))
    if buf_len.value == 0:
        return 0, 0, 0
    buf = ctypes.create_string_buffer(buf_len.value)
    if not k32.GetLogicalProcessorInformationEx(0, buf, ctypes.byref(buf_len)):
        return 0, 0, 0
    raw = buf.raw[: buf_len.value]
    off = 0
    effs: list[int] = []
    while off + 10 <= len(raw):
        rel, sz = struct.unpack_from("<II", raw, off)
        if sz < 10 or off + sz > len(raw):
            break
        if rel == 0:
            effs.append(raw[off + 9])
        off += sz
    if not effs:
        return 0, 0, 0
    max_eff = max(effs)
    if max_eff == 0:
        return len(effs), 0, len(effs)
    p_cores = sum(1 for e in effs if e == max_eff)
    e_cores = len(effs) - p_cores
    return p_cores, e_cores, len(effs)


def read_engine_stderr(srv: RunningServer) -> str:
    """Read captured engine stderr log (both offline `start_fake_server` and live `start_live_server`)."""
    p = srv.stderr_log_path if srv.stderr_log_path and srv.stderr_log_path.is_file() else srv.log_path
    if p and p.is_file():
        return p.read_text(encoding="utf-8", errors="replace")
    return ""


@dataclass
class TelemetrySample:
    timestamp: float
    rss_mib: float
    cpu_pct: float
    ram_avail_mib: float
    vram_free_mib: int | None = None
    pages_input_sec: float | None = None
    page_reads_sec: float | None = None
    wddm_proc_dedicated_mib: float | None = None
    wddm_proc_shared_mib: float | None = None


class TelemetrySampler:
    """`psutil` + Windows PDH (`Pages Input/sec`, `WDDM Dedicated/Shared`) telemetry sampler."""

    def __init__(self, pid: int | None = None, use_pdh: bool = True) -> None:
        self._pid = pid or os.getpid()
        self.proc = psutil.Process(self._pid)
        self.samples: list[TelemetrySample] = []
        self._pdh: PdhMonitor | None = PdhMonitor() if (use_pdh and sys.platform == "win32") else None

    def sample(self) -> TelemetrySample:
        rss_mib = self.proc.memory_info().rss / (1024 * 1024)
        cpu_pct = self.proc.cpu_percent(interval=None)
        ram_avail_mib = psutil.virtual_memory().available / (1024 * 1024)
        pdh_vals = self._pdh.sample(self._pid) if self._pdh is not None else {}
        sample = TelemetrySample(
            timestamp=time.monotonic(),
            rss_mib=rss_mib,
            cpu_pct=cpu_pct,
            ram_avail_mib=ram_avail_mib,
            vram_free_mib=None,
            pages_input_sec=pdh_vals.get("pages_input_sec"),
            page_reads_sec=pdh_vals.get("page_reads_sec"),
            wddm_proc_dedicated_mib=pdh_vals.get("wddm_proc_dedicated_mib"),
            wddm_proc_shared_mib=pdh_vals.get("wddm_proc_shared_mib"),
        )
        self.samples.append(sample)
        return sample

    def close(self) -> None:
        if self._pdh is not None:
            self._pdh.close()
            self._pdh = None


class BoundedRamPressure:
    """Scaled host RAM pressure simulator preserving OS/IDE safety floor (`>= 2560 MiB` or `10%` RAM)."""

    def __init__(
        self,
        target_mib: int | None = None,
        fraction_of_free: float | None = None,
        min_free_floor_mib: int | None = None,
    ) -> None:
        self.target_mib = int(target_mib) if target_mib is not None else None
        self.fraction_of_free = float(fraction_of_free) if fraction_of_free is not None else None
        total_mib = int(psutil.virtual_memory().total // (1024 * 1024))
        self.min_free_floor_mib = (
            int(min_free_floor_mib)
            if min_free_floor_mib is not None
            else max(2560, int(total_mib * 0.10))
        )
        self.pre_avail_mib: int = 0
        self.min_required_mib: int = 0
        self.allocated_mib: int = 0
        self.post_alloc_avail_mib: int = 0
        self._arr: np.ndarray | None = None

    def __enter__(self) -> BoundedRamPressure:
        avail_mib = int(psutil.virtual_memory().available // (1024 * 1024))
        self.pre_avail_mib = avail_mib
        if self.fraction_of_free is not None:
            want_mib = max(1, int(math.ceil(avail_mib * self.fraction_of_free)))
            max_safe_mib = max(0, avail_mib - self.min_free_floor_mib)
            if max_safe_mib < want_mib:
                raise HeadroomError(
                    f"insufficient free RAM ({avail_mib} MiB) to safely allocate {want_mib} MiB "
                    f"while preserving floor {self.min_free_floor_mib} MiB"
                )
            alloc_mib = want_mib
        else:
            alloc_mib = max(1, self.target_mib if self.target_mib is not None else 16)
            if avail_mib - alloc_mib < 512:
                raise RuntimeError(
                    f"refusing pressure allocation ({alloc_mib} MiB) with only {avail_mib} MiB available"
                )
        self.min_required_mib = alloc_mib
        arr = np.empty(alloc_mib * 1024 * 1024, dtype=np.uint8)
        arr[::4096] = 1
        self._arr = arr
        self.allocated_mib = alloc_mib
        self.post_alloc_avail_mib = int(psutil.virtual_memory().available // (1024 * 1024))
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._arr = None
        gc.collect()


# --------------------------------------------------------------------------- Server Context Managers


@dataclass
class RunningServer:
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
    is_live: bool = False
    stderr_log_path: Path = Path()
    engine_env: dict[str, str] = field(default_factory=dict)

    def client(self, http_version: str = "1.1") -> LoopbackHttpClient:
        return LoopbackHttpClient(self.host, self.port, http_version=http_version)


RunningFakeServer = RunningServer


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
        yield RunningServer(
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
            is_live=False,
        )
    finally:
        httpd.shutdown()
        httpd.server_close()


def _translate_offline_engine_args(
    extra_args: tuple[str, ...] | list[str],
    env_overrides: dict[str, str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Translate env-backed engine flags identically in offline mode (`--card-far`, `--vram-ahead`, `--single-sync`, `--binary-ipc`)."""
    out: list[str] = []
    env = dict(os.environ)
    if env_overrides:
        env.update(env_overrides)
    items = list(extra_args)
    i = 0
    while i < len(items):
        tok = items[i]
        if tok == "--card-far":
            env.setdefault("STRATA_POLY_CARD_FAR", "1")
            env.setdefault("STRATA_POLY_MIRROR", "1")
            i += 1
            continue
        if tok == "--vram-ahead":
            env.setdefault("STRATA_POLY_AHEAD", "1")
            env.setdefault("STRATA_POLY_MIRROR", "1")
            i += 1
            continue
        if tok == "--single-sync":
            env.setdefault("STRATA_SINGLE_SYNC", "1")
            i += 1
            continue
        if tok == "--binary-ipc":
            env.setdefault("STRATA_BIN_TOK", "1")
            i += 1
            continue
        out.append(tok)
        i += 1
    return out, env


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
        fake_model = tmp / "fake_model.gguf"
        fake_model.write_bytes(b"GGUF")
        log_path = tmp / "requests.log"
        rawlog_path = tmp / "raw.log"
        stderr_log_path = tmp / "engine.log"
        trans_extra, merged_env = _translate_offline_engine_args(extra_args, env_overrides=env_overrides)
        model_arg = [] if "--model" in trans_extra else ["--model", str(fake_model)]
        args = [*model_arg, "--log", str(log_path), "--rawlog", str(rawlog_path), *trans_extra]

        real_popen = server.popen

        def patched_popen(what: str, cmd: list, role: str = "engine", **kw):
            exe_name = Path(str(cmd[0])).name.lower()
            if role == "vision" or "vision" in exe_name:
                new_cmd = [sys.executable, str(vis_script), *cmd[1:]]
            else:
                new_cmd = [sys.executable, str(eng_script), *cmd[1:]]
            env = dict(kw.get("env") or merged_env)
            env.update(merged_env)
            kw["env"] = env
            return real_popen(what, new_cmd, role=role, **kw)

        tok = tokenizer or ByteTokenizer()
        with mock.patch.object(server, "popen", patched_popen):
            engine = StrataEngine("strata-poly", args, log=str(stderr_log_path), env=merged_env)
            vis = None
            if vision_cfg is not None:
                vcfg = {
                    "exe": "strata-vision",
                    "mmproj": str(tmp / "mmproj.gguf"),
                    "model": str(tmp / "model.gguf"),
                    **vision_cfg,
                }
                vis = server.Vision(vcfg, env=merged_env)
            svc = Service(engine, tok, ChatTemplate(CHAT_TEMPLATE_PATH), vision=vis)
            if slot_save_path is not None:
                svc.slot_save_path = str(slot_save_path)
            for k, v in svc_attrs.items():
                setattr(svc, k, v)
            httpd = serve(svc, port=0)
            host = "127.0.0.1"
            port = httpd.server_address[1]
            try:
                yield RunningServer(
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
                    is_live=False,
                    stderr_log_path=stderr_log_path,
                    engine_env=merged_env,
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


_LIVE_STRIP_VALUE_FLAGS = {
    "--log", "--rawlog", "--fit", "--says-groups", "--pp-every", "--step-s",
    "--max-slots", "--chunk-size", "--pins", "--draft-model",
}
_LIVE_STRIP_BOOL_FLAGS = {
    "--reuse", "--slotcache", "--slotread", "--readfield", "--drafts",
    "--slow-prefill", "--freeze-gen", "--fake-batch-sample", "--fail-window",
    "--fail-load", "--non-loop-model", "--no-vram-elastic",
}


def translate_live_cli_args(
    extra_args: tuple[str, ...] | list[str],
    model_path: Path | None = None,
    draft_model_path: Path | None = None,
    cap_flags: set[str] | None = None,
    pin_dir: Path | None = None,
    env_overrides: dict[str, str] | None = None,
    preserve_explicit_model: bool = False,
) -> tuple[list[str], dict[str, str]]:
    """Translate suite args into genuine `strata-poly` CLI flags and environment variables (fail-closed)."""
    out: list[str] = ["--model", str(model_path)] if model_path is not None else []
    env = dict(os.environ)
    if env_overrides:
        env.update(env_overrides)

    flags_set = cap_flags if cap_flags is not None else set()
    items = list(extra_args)
    i = 0
    while i < len(items):
        tok = items[i]
        if tok == "--model" and i + 1 < len(items):
            if preserve_explicit_model:
                out.extend(["--model", str(items[i + 1])])
            i += 2
            continue
        if tok == "--chunk-size" and i + 1 < len(items):
            out.extend(["--prompt-batch", str(items[i + 1])])
            i += 2
            continue
        if tok == "--pins":
            if pin_dir is not None:
                pin_dir.mkdir(parents=True, exist_ok=True)
                out.extend(["--pin-dir", str(pin_dir)])
            i += 1
            continue
        if tok == "--card-far":
            env.setdefault("STRATA_POLY_CARD_FAR", "1")
            env.setdefault("STRATA_POLY_MIRROR", "1")
            i += 1
            continue
        if tok == "--vram-ahead":
            env.setdefault("STRATA_POLY_AHEAD", "1")
            env.setdefault("STRATA_POLY_MIRROR", "1")
            i += 1
            continue
        if tok == "--single-sync":
            env.setdefault("STRATA_SINGLE_SYNC", "1")
            i += 1
            continue
        if tok == "--binary-ipc":
            env.setdefault("STRATA_BIN_TOK", "1")
            i += 1
            continue
        if tok == "--loopspec":
            if "--loopspec" not in flags_set:
                raise RuntimeError(
                    "--loopspec requested in live mode, but target strata-poly binary does not advertise --loopspec (M4.3 required)"
                )
            out.append("--loopspec")
            i += 1
            continue
        if tok == "--draft-model" and i + 1 < len(items):
            if draft_model_path is None or not draft_model_path.exists():
                raise FileNotFoundError(
                    "--draft-model requested in live mode without an existing --draft-model-path / STRATA_E2E_DRAFT_MODEL_PATH"
                )
            if draft_model_path.stat().st_size < 1024 * 1024:
                raise ValueError(
                    f"live --draft-model-path {draft_model_path} is too small ({draft_model_path.stat().st_size} B < 1 MiB)"
                )
            lname = draft_model_path.name.lower()
            if "--batch-mtp" not in items and (
                "dspark" in lname
                or lname.startswith("mtp-")
                or draft_model_path.suffix.lower() != ".safetensors"
                or "dflash2" not in lname
            ):
                raise ValueError(
                    f"live DFlash2 --draft-model requires *DFlash2*.safetensors (got {draft_model_path.name!r})"
                )
            out.extend(["--draft-model", str(draft_model_path)])
            i += 2
            continue
        if tok in _LIVE_STRIP_VALUE_FLAGS:
            i += 2
            continue
        if tok in _LIVE_STRIP_BOOL_FLAGS:
            i += 1
            continue
        out.append(tok)
        i += 1

    return out, env


def _translate_live_engine_args(
    extra_args: tuple[str, ...] | list[str],
    model_path: Path,
    draft_model_path: Path | None,
    cap_flags: set[str],
    pin_dir: Path,
    env_overrides: dict[str, str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    return translate_live_cli_args(
        extra_args,
        model_path=model_path,
        draft_model_path=draft_model_path,
        cap_flags=cap_flags,
        pin_dir=pin_dir,
        env_overrides=env_overrides,
    )


_GGUF_TOKENIZER_CACHE: dict[Path, tuple[Any, str | None]] = {}


def _resolve_live_tokenizer_and_template(
    model_path: Path,
    tokenizer_dir: Path | None,
    tmp_dir: Path,
) -> tuple[Any, ChatTemplate]:
    """Load real tokenizer & chat template for live `strata-poly` models."""
    if tokenizer_dir is not None and tokenizer_dir.exists():
        tok = server.load_tokenizer(tokenizer_dir)
        if tok is not None:
            tpl_file = tokenizer_dir / "chat_template.jinja"
            tpl_path = tpl_file if tpl_file.exists() else CHAT_TEMPLATE_PATH
            return tok, ChatTemplate(tpl_path)

    resolved = model_path.resolve()
    cached = _GGUF_TOKENIZER_CACHE.get(resolved)
    if cached is None:
        import strata_tokenizer as ST  # noqa: E402
        from gguf_reader import GGUFFile  # noqa: E402

        tok = ST.Tokenizer.from_gguf(resolved)
        tpl_raw = GGUFFile(resolved).metadata.get("tokenizer.chat_template")
        cached = (tok, tpl_raw if isinstance(tpl_raw, str) and tpl_raw.strip() else None)
        _GGUF_TOKENIZER_CACHE[resolved] = cached

    tok, tpl_raw = cached
    if tpl_raw:
        tpl_path = tmp_dir / "model_chat_template.jinja"
        tpl_path.write_text(tpl_raw, encoding="utf-8", newline="\n")
        return tok, ChatTemplate(tpl_path)
    return tok, ChatTemplate(CHAT_TEMPLATE_PATH)


def gguf_model_arch(model_path: Path | None) -> str:
    """Read `general.architecture` from a GGUF file header without loading weights."""
    if model_path is None or not Path(model_path).is_file():
        return ""
    try:
        from gguf_reader import GGUFFile  # noqa: E402

        return str(GGUFFile(Path(model_path).resolve()).metadata.get("general.architecture", "")).lower()
    except Exception:
        return ""


@contextlib.contextmanager
def start_live_server(
    e2e_config: Any,
    extra_args: tuple[str, ...] | list[str] = (),
    tokenizer=None,
    vision_cfg: dict[str, Any] | None = None,
    slot_save_path: str | Path | None = None,
    env_overrides: dict[str, str] | None = None,
    **svc_attrs,
):
    """Spin up real `StrataEngine`, `Service`, and HTTP server backed by live `strata-poly` (zero popen mocking)."""
    exe = e2e_config.require_live_engine()
    model = e2e_config.require_live_model()
    cap_flags = probe_binary_capabilities(exe).get("flags", set())

    with tempfile.TemporaryDirectory(prefix="strata_e2e_live_") as td:
        tmp = Path(td)
        log_path = tmp / "engine.log"
        vis_log_path = tmp / "vision.log"
        pin_dir = tmp / "pins"
        live_args, live_env = translate_live_cli_args(
            extra_args,
            model_path=model,
            draft_model_path=getattr(e2e_config, "draft_model_path", None),
            cap_flags=cap_flags,
            pin_dir=pin_dir,
            env_overrides=env_overrides,
        )
        if tokenizer is not None:
            tok, tpl = tokenizer, ChatTemplate(CHAT_TEMPLATE_PATH)
        else:
            tok, tpl = _resolve_live_tokenizer_and_template(
                model,
                getattr(e2e_config, "tokenizer_dir", None),
                tmp,
            )

        engine = StrataEngine(str(exe), live_args, log=str(log_path), env=live_env)
        vis = None
        vcfg: dict[str, Any] | None = None
        if vision_cfg is not None:
            vis_exe = e2e_config.require_live_vision()
            mmproj = e2e_config.require_live_mmproj()
            vcfg = {
                **vision_cfg,
                "exe": str(vis_exe),
                "mmproj": str(mmproj),
                "model": str(model),
            }
            vis = server.Vision(vcfg, log=str(vis_log_path), env=live_env)

        svc = Service(engine, tok, tpl, vision=vis)
        if slot_save_path is not None:
            svc.slot_save_path = str(slot_save_path)
        for k, v in svc_attrs.items():
            setattr(svc, k, v)
        httpd = serve(svc, port=0)
        host = "127.0.0.1"
        port = httpd.server_address[1]
        try:
            yield RunningServer(
                base_url=f"http://{host}:{port}",
                host=host,
                port=port,
                engine=engine,
                service=svc,
                httpd=httpd,
                tmpdir=tmp,
                log_path=log_path,
                rawlog_path=Path(),
                engine_script=Path(exe),
                vision_script=Path(vcfg["exe"]) if vision_cfg is not None else Path(),
                is_live=True,
                stderr_log_path=log_path,
                engine_env=live_env,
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


@contextlib.contextmanager
def start_e2e_server(
    e2e_config: Any,
    extra_args: tuple[str, ...] | list[str] = (),
    tokenizer=None,
    vision_cfg: dict[str, Any] | None = None,
    slot_save_path: str | Path | None = None,
    env_overrides: dict[str, str] | None = None,
    **svc_attrs,
):
    """Dispatch cleanly to `start_live_server` in `--mode live` or `start_fake_server` in `--mode offline`."""
    ctx_fn = start_live_server if getattr(e2e_config, "is_live", False) else start_fake_server
    args_prefix = (e2e_config,) if getattr(e2e_config, "is_live", False) else ()
    with ctx_fn(
        *args_prefix,
        extra_args=extra_args,
        tokenizer=tokenizer,
        vision_cfg=vision_cfg,
        slot_save_path=slot_save_path,
        env_overrides=env_overrides,
        **svc_attrs,
    ) as srv:
        yield srv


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
    cmd = ["ctest", "--test-dir", str(build_dir), "--output-on-failure", "--no-tests=error"]
    if regex:
        cmd += ["-R", regex]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def run_poly_logits_dump(
    logits_dump_bin: str | Path,
    model_path: str | Path,
    tokens: list[int] | Path | str,
    out_dir: str | Path,
    kv: str = "fp16",
    decode_ids: list[int] | None = None,
    greedy: int = 0,
    max_context: int | None = None,
    fmt: str = "bin",
    chunk_size: int | None = None,
    eval_from: int | None = None,
    eval_count: int | None = None,
    top_k: int = DEFAULT_TOP_K,
    prompt_batch: int | None = None,
    extra_args: tuple[str, ...] | list[str] = (),
    timeout: float = 600.0,
) -> tuple[subprocess.CompletedProcess[str], Path, Path]:
    """Execute `poly_logits_dump` via `--tokens-file` & `--format bin` (STPK) or `raw`, verifying STPK header."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    if isinstance(tokens, Path):
        tokens_file = tokens
        raw_txt = tokens.read_text(encoding="utf-8").replace("\n", ",")
        n_tokens = sum(1 for t in raw_txt.split(",") if t.strip())
    else:
        tok_list = [int(t.strip()) for t in tokens.split(",") if t.strip()] if isinstance(tokens, str) else [int(t) for t in tokens]
        n_tokens = len(tok_list)
        tokens_file = out_p / "prompt.ids"
        tokens_file.write_text(",".join(str(t) for t in tok_list) + "\n", encoding="utf-8")

    eff_ctx = max(int(max_context or 4096), n_tokens + int(greedy) + len(decode_ids or []) + 64)
    out_target = out_p / "logits.stpk" if fmt == "bin" else (out_p / "logits.jsonl" if fmt == "jsonl" else out_p)
    cmd = [
        str(logits_dump_bin),
        str(model_path),
        "--tokens-file", str(tokens_file),
        "--format", fmt,
        "--out", str(out_target),
        "--kv", kv,
        "--top-k", str(int(top_k)),
        "--max-context", str(eff_ctx),
    ]
    eff_pb = prompt_batch if prompt_batch is not None else (max(1024, int(chunk_size)) if chunk_size else None)
    if eff_pb is not None:
        cmd.extend(["--prompt-batch", str(int(eff_pb))])
    if chunk_size is not None:
        cmd.extend(["--chunk-size", str(int(chunk_size))])
    if eval_from is not None:
        cmd.extend(["--eval-from", str(int(eval_from))])
    if eval_count is not None:
        cmd.extend(["--eval-count", str(int(eval_count))])
    if decode_ids:
        cmd.extend(["--decode", ",".join(str(int(t)) for t in decode_ids)])
    if greedy > 0:
        cmd.extend(["--greedy", str(int(greedy))])
    cmd.extend(list(extra_args))

    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    if fmt == "bin":
        if res.returncode == 0:
            verify_stpk_header(out_target, min_records=1)
        return res, out_target, out_target
    if fmt == "jsonl":
        return res, out_target, out_target
    return res, out_p / "prompt_logits.f32", out_p / "decode_logits.f32"


def run_kv_agree(
    engine_bin: str | Path,
    model_path: str | Path,
    ref_kv: str = "fp16",
    cand_kv: str = "q8_0",
    prompts: int = 2,
    length: int = 32,
    max_new: int = 32,
    min_agree: float = 0.8,
    passthrough: tuple[str, ...] | list[str] = (),
    timeout: float = 600.0,
) -> subprocess.CompletedProcess[str]:
    script = TOOLS_DIR / "kv_agree.py"
    cmd = [
        sys.executable, str(script),
        "--model", str(model_path),
        "--bin", str(engine_bin),
        "--ref", ref_kv,
        "--kv", cand_kv,
        "--prompts", str(prompts),
        "--length", str(length),
        "--max-new", str(max_new),
        "--min-agree", str(min_agree),
    ]
    if passthrough:
        cmd.append("--")
        cmd.extend(list(passthrough))
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def run_bench_enc(
    vision_bin: str | Path,
    mmproj_path: str | Path,
    model_path: str | Path,
    image_path: str | Path,
    out_sve: str | Path,
    gpu: bool = False,
    repeat: int = 2,
    timeout: float = 180.0,
) -> subprocess.CompletedProcess[str]:
    script = TOOLS_DIR / "vision" / "own" / "bench_enc.py"
    cmd = [
        sys.executable, str(script),
        "--helper", str(vision_bin),
        "--mmproj", str(mmproj_path),
        "--model", str(model_path),
        "--image", str(image_path),
        "--out", str(out_sve),
        "--repeat", str(repeat),
    ]
    if gpu:
        cmd.append("--gpu")
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def run_answers_gate(
    box_json: str | Path,
    vision_bin: str | Path,
    out_dir: str | Path,
    images: list[str | Path],
    gpu: bool = False,
    timeout: float = 600.0,
) -> subprocess.CompletedProcess[str]:
    script = TOOLS_DIR / "vision" / "own" / "answers_gate.py"
    cmd = [
        sys.executable, str(script),
        "--box", str(box_json),
        "--helper", str(vision_bin),
        "--out", str(out_dir),
    ]
    if gpu:
        cmd.append("--gpu")
    cmd.extend(str(p) for p in images)
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def run_metal_bench(
    build_dir: str | Path,
    bench_name: str,
    args: tuple[str, ...] | list[str] = (),
    env: dict[str, str] | None = None,
    timeout: float = 180.0,
) -> subprocess.CompletedProcess[str]:
    bdir = Path(build_dir)
    candidates = [
        bdir / bench_name,
        bdir / "tests" / bench_name,
        bdir / "bin" / bench_name,
    ]
    exe = next((c for c in candidates if c.exists()), None)
    if exe is None:
        raise FileNotFoundError(f"Metal bench binary {bench_name!r} not found under {bdir}")
    merged = dict(os.environ)
    if env:
        merged.update(env)
    return subprocess.run(
        [str(exe), *list(args)],
        capture_output=True,
        text=True,
        env=merged,
        timeout=timeout,
        check=False,
    )


def run_metal_protocol_test(
    script_name: str,
    engine_bin: str | Path,
    model_path: str | Path,
    extra_args: tuple[str, ...] | list[str] = (),
    timeout: float = 180.0,
) -> subprocess.CompletedProcess[str]:
    script = REPO_ROOT / "engine" / "metal" / "poly_tests" / script_name
    return subprocess.run(
        [sys.executable, str(script), str(engine_bin), str(model_path), *list(extra_args)],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def run_bench_vs_llama(
    subcmd: str,
    args: tuple[str, ...] | list[str] = (),
    timeout: float = 600.0,
) -> subprocess.CompletedProcess[str]:
    script = REPO_ROOT / "tools" / "bench" / "bench_vs_llama.py"
    return subprocess.run(
        [sys.executable, str(script), subcmd, *list(args)],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
