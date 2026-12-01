#!/usr/bin/env python3
"""Automated Windows P0 stability & stress suite for PolyStrata.

Covers:
  - Win32 LockFileEx coordination on STRATA_WIN_GPU_LOCK (default <repo>/.win_gpu.lock;
    both for stress runs and via --lock-cmd for builds/ctest).
  - Zero-dependency Windows telemetry (PDH Hard Page Faults/s, WDDM Adapter &
    Process Dedicated/Shared GPU Memory via LUID, NVML, GlobalMemoryStatusEx,
    per-process psutil metrics).
  - Safe bounded pressure helpers (--helper-mode ram_hog|vram_hog) with Job
    Object + stdin EOF cleanup and hard safety floors (>=2560 MiB free RAM,
    >=1024 MiB free VRAM, <87 C GPU temp).
  - Critical Scenarios (a-e):
      a) Single-stream partial-offload decode & prefill
      b) Concurrent --batch 2 and --batch 4 with --vram-pool
      c) External Host RAM pressure (ram_hog) + conversation_cache paging
      d) External VRAM pressure (vram_hog) during --batch 2 + --vram-pool
      e) Long-context (8K+ tokens) multi-turn docking/resume + /health polling
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import ctypes.wintypes as wt
import json
import os
import queue
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import psutil


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCK_PATH = Path(os.environ.get("STRATA_WIN_GPU_LOCK", str(REPO_ROOT / ".win_gpu.lock")))
_CUDA_VENV_BIN = REPO_ROOT / "terminal" / ".venv" / "Lib" / "site-packages" / "nvidia" / "cu13" / "bin" / "x86_64"
CUDA_BIN_DIRS = [
    d for d in (
        os.environ.get("STRATA_CUDA_BIN_DIR", ""),
        str(_CUDA_VENV_BIN),
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin",
    )
    if d
]
DATA_PACKS_DIR = Path(os.environ.get("STRATA_PACKS_DIR", str(REPO_ROOT / "packs")))
MODELS_DIR = Path(os.environ.get("STRATA_MODELS_DIR", str(REPO_ROOT / "models")))

HARD_RAM_FLOOR_MIB = 2560
HARD_VRAM_FLOOR_MIB = 1024
HARD_THERMAL_LIMIT_C = 87.0

MODEL_PRESETS = {
    "qwen36": {
        "name": "qwen3.6-35b-a3b-ud-q3_k_m",
        "gguf": MODELS_DIR / "qwen36-UD-Q3_K_M" / "Qwen3.6-35B-A3B-UD-Q3_K_M.gguf",
        "expert_profile": DATA_PACKS_DIR / "qwen36-ud-q3_k_m" / "expert-profile.txt",
        "tokenizer": DATA_PACKS_DIR / "qwen36-ud-q3_k_m" / "tokenizer",
        "args": ["--tail-skip", "6", "--threads", "13"],
    },
    "lfm25": {
        "name": "lfm2.5-24b-a2b-ud-q4_k_xl",
        "gguf": MODELS_DIR / "lfm25-UD-Q4_K_XL" / "LFM2.5-24B-A2B-UD-Q4_K_XL.gguf",
        "expert_profile": DATA_PACKS_DIR / "lfm25-ud-q4_k_xl" / "expert-profile.txt",
        "tokenizer": DATA_PACKS_DIR / "lfm25-ud-q4_k_xl" / "tokenizer",
        "args": ["--prompt-batch", "2048", "--threads", "13"],
    },
    "inkling": {
        "name": "inkling-2-mini-ud-q3_k_xl",
        "gguf": MODELS_DIR / "inkling-UD-Q3_K_XL" / "Inkling-2-Mini-UD-Q3_K_XL.gguf",
        "expert_profile": DATA_PACKS_DIR / "inkling-ud-q3_k_xl" / "expert-profile.txt",
        "tokenizer": DATA_PACKS_DIR / "inkling-ud-q3_k_xl" / "tokenizer",
        "args": ["--attn-requant", "q5_k", "--loop-bf16", "--tail-skip", "4", "--threads", "13"],
    },
}


# --------------------------------------------------------------------------- Win32 Low-Level Helpers
class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", wt.DWORD),
        ("dwMemoryLoad", wt.DWORD),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


class _OVERLAPPED_DUMMY(ctypes.Structure):
    _fields_ = [
        ("Internal", ctypes.c_void_p),
        ("InternalHigh", ctypes.c_void_p),
        ("Offset", wt.DWORD),
        ("OffsetHigh", wt.DWORD),
        ("hEvent", wt.HANDLE),
    ]


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wt.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wt.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wt.DWORD),
        ("SchedulingClass", wt.DWORD),
    ]


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def _setup_kernel32():
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MEMORYSTATUSEX)]
    k32.GlobalMemoryStatusEx.restype = wt.BOOL
    k32.LockFileEx.argtypes = [wt.HANDLE, wt.DWORD, wt.DWORD, wt.DWORD, wt.DWORD, ctypes.POINTER(_OVERLAPPED_DUMMY)]
    k32.LockFileEx.restype = wt.BOOL
    k32.UnlockFileEx.argtypes = [wt.HANDLE, wt.DWORD, wt.DWORD, wt.DWORD, ctypes.POINTER(_OVERLAPPED_DUMMY)]
    k32.UnlockFileEx.restype = wt.BOOL
    k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wt.DWORD, wt.DWORD]
    k32.VirtualAlloc.restype = ctypes.c_void_p
    k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wt.DWORD]
    k32.VirtualFree.restype = wt.BOOL
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wt.LPCWSTR]
    k32.CreateJobObjectW.restype = wt.HANDLE
    k32.SetInformationJobObject.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD]
    k32.SetInformationJobObject.restype = wt.BOOL
    k32.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
    k32.AssignProcessToJobObject.restype = wt.BOOL
    k32.CloseHandle.argtypes = [wt.HANDLE]
    k32.CloseHandle.restype = wt.BOOL
    return k32


_K32 = _setup_kernel32()


def phys_mem_status() -> dict[str, float]:
    ms = MEMORYSTATUSEX()
    ms.dwLength = ctypes.sizeof(ms)
    if not _K32.GlobalMemoryStatusEx(ctypes.byref(ms)):
        raise ctypes.WinError(ctypes.get_last_error())
    return {
        "total_phys_mib": ms.ullTotalPhys / (1024 * 1024),
        "avail_phys_mib": ms.ullAvailPhys / (1024 * 1024),
        "avail_pagefile_mib": ms.ullAvailPageFile / (1024 * 1024),
        "mem_load_pct": float(ms.dwMemoryLoad),
    }


def _create_kill_on_close_job() -> wt.HANDLE | None:
    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    job = _K32.CreateJobObjectW(None, None)
    if not job:
        return None
    info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    ok = _K32.SetInformationJobObject(
        job,
        JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
        ctypes.byref(info),
        ctypes.sizeof(info),
    )
    if not ok:
        _K32.CloseHandle(job)
        return None
    return job


def _assign_pid_to_job(job: wt.HANDLE | None, proc: subprocess.Popen) -> None:
    if not job:
        return
    try:
        # Popen._handle is the Win32 process handle on CPython/Windows.
        h = getattr(proc, "_handle", None)
        if h is not None:
            _K32.AssignProcessToJobObject(job, wt.HANDLE(int(h)))
    except Exception:
        pass


# --------------------------------------------------------------------------- WinGpuLock
class WinGpuLock:
    """Exclusive LockFileEx lock at offset 0x10000 with JSON owner metadata at offset 0."""

    LOCK_OFFSET = 0x10000
    LOCKFILE_FAIL_IMMEDIATELY = 0x00000001
    LOCKFILE_EXCLUSIVE_LOCK = 0x00000002

    def __init__(self, path: Path = DEFAULT_LOCK_PATH, owner: str = "win_p0_stress", timeout_s: float = 3600.0):
        self.path = Path(path)
        self.owner = owner
        self.timeout_s = timeout_s
        self._fp = None
        self._locked = False

    def _handle(self) -> wt.HANDLE:
        import msvcrt

        return wt.HANDLE(msvcrt.get_osfhandle(self._fp.fileno()))

    def read_owner(self) -> str:
        try:
            with open(self.path, "rb") as f:
                raw = f.read(4096).rstrip(b"\x00 \r\n\t")
            return raw.decode("utf-8", errors="replace")
        except OSError:
            return ""

    def acquire(self, fail_immediately: bool = False) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Open/create without O_APPEND so seek(0); write(...) overwrites offset 0 cleanly.
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR | os.O_BINARY, 0o666)
        self._fp = os.fdopen(fd, "r+b", buffering=0)
        ov0 = _OVERLAPPED_DUMMY()
        ov0.Offset = 0
        ov0.OffsetHigh = 0
        ov = _OVERLAPPED_DUMMY()
        ov.Offset = self.LOCK_OFFSET
        ov.OffsetHigh = 0
        flags = self.LOCKFILE_EXCLUSIVE_LOCK | self.LOCKFILE_FAIL_IMMEDIATELY
        deadline = time.monotonic() + (0.0 if fail_immediately else self.timeout_s)
        last_warn = 0.0
        while True:
            ok0 = _K32.LockFileEx(self._handle(), flags, 0, 4096, 0, ctypes.byref(ov0))
            err = ctypes.get_last_error() if not ok0 else 0
            ok = False
            if ok0:
                ok = bool(_K32.LockFileEx(self._handle(), flags, 0, 1, 0, ctypes.byref(ov)))
                if not ok:
                    err = ctypes.get_last_error()
                    _K32.UnlockFileEx(self._handle(), 0, 4096, 0, ctypes.byref(ov0))
            if ok:
                self._locked = True
                meta = json.dumps(
                    {
                        "pid": os.getpid(),
                        "owner": self.owner,
                        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    }
                ).encode("utf-8")
                padded = meta[:4095].ljust(4096, b" ")
                self._fp.seek(0)
                self._fp.write(padded)
                self._fp.flush()
                return True
            if fail_immediately or time.monotonic() >= deadline:
                self._fp.close()
                self._fp = None
                if fail_immediately:
                    return False
                raise TimeoutError(f"Timed out waiting for WinGpuLock {self.path} (err={err}, owner={self.read_owner()})")
            now = time.monotonic()
            if now - last_warn >= 15.0:
                print(f"[lock] waiting for {self.path} (current owner: {self.read_owner()})", flush=True)
                last_warn = now
            time.sleep(1.0)

    def release(self) -> None:
        if self._fp is not None:
            try:
                if self._locked:
                    try:
                        self._fp.seek(0)
                        self._fp.write(b" " * 4096)
                        self._fp.flush()
                    except OSError:
                        pass
                    ov = _OVERLAPPED_DUMMY()
                    ov.Offset = self.LOCK_OFFSET
                    ov.OffsetHigh = 0
                    _K32.UnlockFileEx(self._handle(), 0, 1, 0, ctypes.byref(ov))
                    ov0 = _OVERLAPPED_DUMMY()
                    ov0.Offset = 0
                    ov0.OffsetHigh = 0
                    _K32.UnlockFileEx(self._handle(), 0, 4096, 0, ctypes.byref(ov0))
            finally:
                self._locked = False
                try:
                    self._fp.close()
                finally:
                    self._fp = None

    def __enter__(self) -> "WinGpuLock":
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


# --------------------------------------------------------------------------- CUDA Runtime & NVML
def load_cudart():
    candidates = [Path(d) / "cudart64_13.dll" for d in CUDA_BIN_DIRS]
    for p in candidates:
        if p.exists():
            lib = ctypes.CDLL(str(p))
            lib.cudaSetDevice.argtypes = [ctypes.c_int]
            lib.cudaSetDevice.restype = ctypes.c_int
            lib.cudaMemGetInfo.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
            lib.cudaMemGetInfo.restype = ctypes.c_int
            lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
            lib.cudaMalloc.restype = ctypes.c_int
            lib.cudaMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
            lib.cudaMemset.restype = ctypes.c_int
            lib.cudaDeviceSynchronize.argtypes = []
            lib.cudaDeviceSynchronize.restype = ctypes.c_int
            lib.cudaFree.argtypes = [ctypes.c_void_p]
            lib.cudaFree.restype = ctypes.c_int
            return lib
    raise FileNotFoundError("cudart64_13.dll not found in CUDA 13 paths")


def cuda_mem_info_mib(cudart=None) -> tuple[float, float]:
    lib = cudart or load_cudart()
    lib.cudaSetDevice(0)
    free_b = ctypes.c_size_t()
    total_b = ctypes.c_size_t()
    rc = lib.cudaMemGetInfo(ctypes.byref(free_b), ctypes.byref(total_b))
    if rc != 0:
        raise RuntimeError(f"cudaMemGetInfo failed with rc={rc}")
    return free_b.value / (1024 * 1024), total_b.value / (1024 * 1024)


def gpu_luid_str(device_idx: int = 0) -> str | None:
    try:
        nv = ctypes.CDLL("nvcuda.dll")
        if nv.cuInit(0) != 0:
            return None
        dev = ctypes.c_int()
        if nv.cuDeviceGet(ctypes.byref(dev), device_idx) != 0:
            return None

        class LUID(ctypes.Structure):
            _fields_ = [("LowPart", wt.DWORD), ("HighPart", wt.LONG)]

        luid = LUID()
        node = ctypes.c_uint()
        if nv.cuDeviceGetLuid(ctypes.byref(luid), ctypes.byref(node), dev) != 0:
            return None
        return f"luid_0x{luid.HighPart & 0xFFFFFFFF:08X}_0x{luid.LowPart:08X}_phys_0"
    except OSError:
        return None


class NvmlReader:
    class Util(ctypes.Structure):
        _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

    class Mem(ctypes.Structure):
        _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

    def __init__(self, index: int = 0):
        self.lib = self.dev = None
        names = [
            "nvml.dll",
            os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "NVIDIA Corporation", "NVSMI", "nvml.dll"),
        ]
        for n in names:
            try:
                self.lib = ctypes.CDLL(n)
                break
            except OSError:
                continue
        if self.lib is None:
            return
        try:
            init = getattr(self.lib, "nvmlInit_v2", None) or self.lib.nvmlInit
            if init() != 0:
                self.lib = None
                return
            h = ctypes.c_void_p()
            get = getattr(self.lib, "nvmlDeviceGetHandleByIndex_v2", None) or self.lib.nvmlDeviceGetHandleByIndex
            if get(ctypes.c_uint(index), ctypes.byref(h)) != 0:
                self.lib = None
                return
            self.dev = h
        except (AttributeError, OSError):
            self.lib = None

    def ok(self) -> bool:
        return self.lib is not None and self.dev is not None

    def read(self) -> dict[str, Any]:
        if not self.ok():
            return {}
        out: dict[str, Any] = {}
        u = self.Util()
        if self.lib.nvmlDeviceGetUtilizationRates(self.dev, ctypes.byref(u)) == 0:
            out["nvml_util_pct"] = int(u.gpu)
        m = self.Mem()
        if self.lib.nvmlDeviceGetMemoryInfo(self.dev, ctypes.byref(m)) == 0:
            out["nvml_mem_used_mib"] = m.used / (1024 * 1024)
            out["nvml_mem_free_mib"] = m.free / (1024 * 1024)
            out["nvml_mem_total_mib"] = m.total / (1024 * 1024)
        temp = ctypes.c_uint()
        if self.lib.nvmlDeviceGetTemperature(self.dev, ctypes.c_uint(0), ctypes.byref(temp)) == 0:
            out["gpu_temp_c"] = float(temp.value)
        mw = ctypes.c_uint()
        if self.lib.nvmlDeviceGetPowerUsage(self.dev, ctypes.byref(mw)) == 0:
            out["gpu_power_w"] = mw.value / 1000.0
        return out


# --------------------------------------------------------------------------- PDH Telemetry
class _PDH_FMT_COUNTERVALUE_DOUBLE(ctypes.Structure):
    _fields_ = [("CStatus", wt.DWORD), ("doubleValue", ctypes.c_double)]


class _PDH_FMT_COUNTERVALUE_ITEM_DOUBLE(ctypes.Structure):
    _fields_ = [("szName", wt.LPWSTR), ("FmtValue", _PDH_FMT_COUNTERVALUE_DOUBLE)]


class PdhMonitor:
    PDH_FMT_DOUBLE = 0x00000200
    PDH_MORE_DATA = 0x800007D2

    def __init__(self, luid_prefix: str | None):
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
            wt.HANDLE,
            wt.DWORD,
            ctypes.POINTER(wt.DWORD),
            ctypes.POINTER(_PDH_FMT_COUNTERVALUE_DOUBLE),
        ]
        self.pdh.PdhGetFormattedCounterValue.restype = wt.DWORD
        self.pdh.PdhGetFormattedCounterArrayW.argtypes = [
            wt.HANDLE,
            wt.DWORD,
            ctypes.POINTER(wt.DWORD),
            ctypes.POINTER(wt.DWORD),
            ctypes.c_void_p,
        ]
        self.pdh.PdhGetFormattedCounterArrayW.restype = wt.DWORD

        self.luid_prefix = (luid_prefix or "").lower()
        self.q_sys = wt.HANDLE()
        self.q_proc = wt.HANDLE()
        self.sys_counters: dict[str, wt.HANDLE] = {}
        self.proc_counters: dict[str, wt.HANDLE] = {}
        self._last_proc_pids: tuple[int | None, tuple[int, ...]] = (None, ())
        self._open_sys_query()
        self._open_proc_query()

    def _open_sys_query(self) -> None:
        if self.pdh.PdhOpenQueryW(None, None, ctypes.byref(self.q_sys)) != 0:
            self.q_sys = wt.HANDLE()
            return
        paths = {
            "pages_input_sec": r"\Memory\Pages Input/sec",
            "page_reads_sec": r"\Memory\Page Reads/sec",
            "page_faults_sec": r"\Memory\Page Faults/sec",
            "pdh_avail_mb": r"\Memory\Available MBytes",
            "sys_cpu_pct": r"\Processor(_Total)\% Processor Time",
            "gpu_adapter_ded": r"\GPU Adapter Memory(*)\Dedicated Usage",
            "gpu_adapter_shr": r"\GPU Adapter Memory(*)\Shared Usage",
        }
        for name, path in paths.items():
            h = wt.HANDLE()
            if self.pdh.PdhAddEnglishCounterW(self.q_sys, path, None, ctypes.byref(h)) == 0:
                self.sys_counters[name] = h
        self.pdh.PdhCollectQueryData(self.q_sys)

    def _open_proc_query(self) -> None:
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

    def _read_scalar(self, h: wt.HANDLE | None) -> float | None:
        if not h:
            return None
        val = _PDH_FMT_COUNTERVALUE_DOUBLE()
        ctype = wt.DWORD()
        rc = self.pdh.PdhGetFormattedCounterValue(h, self.PDH_FMT_DOUBLE, ctypes.byref(ctype), ctypes.byref(val))
        if rc == 0 and val.CStatus in (0, 1):
            return float(val.doubleValue)
        return None

    def _read_array(self, h: wt.HANDLE | None) -> list[tuple[str, float]]:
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
        out = []
        for i in range(count.value):
            item = arr[i]
            if item.FmtValue.CStatus in (0, 1) and item.szName:
                out.append((item.szName.lower(), float(item.FmtValue.doubleValue)))
        return out

    def sample(self, target_pid: int | None, hog_pids: list[int] | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.q_sys:
            self.pdh.PdhCollectQueryData(self.q_sys)
            for k in ("pages_input_sec", "page_reads_sec", "page_faults_sec", "pdh_avail_mb", "sys_cpu_pct"):
                v = self._read_scalar(self.sys_counters.get(k))
                if v is not None:
                    out[k] = v

            ded_items = self._read_array(self.sys_counters.get("gpu_adapter_ded"))
            shr_items = self._read_array(self.sys_counters.get("gpu_adapter_shr"))
            ded_sum = 0.0
            shr_sum = 0.0
            matched_ded = False
            matched_shr = False
            for name, val in ded_items:
                if not self.luid_prefix or self.luid_prefix in name:
                    ded_sum += val
                    matched_ded = True
            for name, val in shr_items:
                if not self.luid_prefix or self.luid_prefix in name:
                    shr_sum += val
                    matched_shr = True
            if matched_ded:
                out["wddm_sys_dedicated_mib"] = ded_sum / (1024 * 1024)
            if matched_shr:
                out["wddm_sys_shared_mib"] = shr_sum / (1024 * 1024)

        hog_tuple = tuple(hog_pids or ())
        pids_now = (target_pid, hog_tuple)
        if pids_now != self._last_proc_pids:
            self._last_proc_pids = pids_now
            if target_pid is not None or hog_tuple:
                self._open_proc_query()

        if self.q_proc and (target_pid is not None or hog_tuple):
            self.pdh.PdhCollectQueryData(self.q_proc)
            p_ded_items = self._read_array(self.proc_counters.get("gpu_proc_ded"))
            p_shr_items = self._read_array(self.proc_counters.get("gpu_proc_shr"))

            def _extract(pid_vals: tuple[int, ...]) -> tuple[list[float], list[float]]:
                if not pid_vals:
                    return [], []
                tags = tuple(f"pid_{pv}_" for pv in pid_vals)
                d = [v for n, v in p_ded_items if any(t in n for t in tags) and (not self.luid_prefix or self.luid_prefix in n)]
                s = [v for n, v in p_shr_items if any(t in n for t in tags) and (not self.luid_prefix or self.luid_prefix in n)]
                return d, s

            p_ded, p_shr = _extract((target_pid,) if target_pid is not None else ())
            h_ded, _ = _extract(hog_tuple)
            need_refresh = (target_pid is not None and not p_ded and not p_shr) or (bool(hog_tuple) and not h_ded)
            if need_refresh:
                # Wildcard counter opened before PID spawned -> refresh once.
                self._open_proc_query()
                self.pdh.PdhCollectQueryData(self.q_proc)
                p_ded_items = self._read_array(self.proc_counters.get("gpu_proc_ded"))
                p_shr_items = self._read_array(self.proc_counters.get("gpu_proc_shr"))
                p_ded, p_shr = _extract((target_pid,) if target_pid is not None else ())
                h_ded, _ = _extract(hog_tuple)
            if p_ded:
                out["wddm_proc_dedicated_mib"] = sum(p_ded) / (1024 * 1024)
            if p_shr:
                out["wddm_proc_shared_mib"] = sum(p_shr) / (1024 * 1024)
            if h_ded:
                out["wddm_hog_dedicated_mib"] = sum(h_ded) / (1024 * 1024)
        return out

    def close(self) -> None:
        if self.q_sys:
            self.pdh.PdhCloseQuery(self.q_sys)
            self.q_sys = wt.HANDLE()
        if self.q_proc:
            self.pdh.PdhCloseQuery(self.q_proc)
            self.q_proc = wt.HANDLE()


# --------------------------------------------------------------------------- Background Telemetry Sampler
class WinTelemetrySampler:
    CSV_FIELDS = [
        "ts_rel_s",
        "utc",
        "phase",
        "avail_phys_mib",
        "pdh_avail_mb",
        "sys_cpu_pct",
        "pages_input_sec",
        "page_reads_sec",
        "page_faults_sec",
        "wddm_sys_dedicated_mib",
        "wddm_sys_shared_mib",
        "wddm_proc_dedicated_mib",
        "wddm_proc_shared_mib",
        "wddm_hog_dedicated_mib",
        "nvml_util_pct",
        "nvml_mem_used_mib",
        "gpu_temp_c",
        "gpu_power_w",
        "strata_pid",
        "proc_cpu_pct",
        "proc_cpu_raw_pct",
        "proc_wset_mib",
        "proc_private_mib",
        "proc_pagefile_mib",
        "proc_faults_per_s",
        "proc_read_mb_s",
    ]

    def __init__(self, csv_path: Path | None = None, interval_s: float = 0.5):
        self.csv_path = csv_path
        self.interval_s = interval_s
        self.luid = gpu_luid_str(0)
        self.pdh = PdhMonitor(self.luid)
        self.nvml = NvmlReader(0)
        self.logical_cpus = os.cpu_count() or 1
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._server_pid: int | None = None
        self._hog_pid: int | None = None
        self._strata_proc: psutil.Process | None = None
        self._prev_faults: tuple[float, int] | None = None
        self._prev_io: tuple[float, int] | None = None
        self._phase = "init"
        self._rows: list[dict[str, Any]] = []
        self._t0 = time.monotonic()
        self.thermal_abort = False
        self._thread: threading.Thread | None = None

    def set_server_pid(self, pid: int | None) -> None:
        with self._lock:
            self._server_pid = pid
            self._strata_proc = None
            self._prev_faults = None
            self._prev_io = None

    def set_hog_pid(self, pid: int | None) -> None:
        with self._lock:
            self._hog_pid = pid

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self._phase = phase

    def _find_hog_pids(self, hog_pid: int | None) -> list[int]:
        if hog_pid is None:
            return []
        pids = [hog_pid]
        try:
            parent = psutil.Process(hog_pid)
            for c in parent.children(recursive=True):
                pids.append(c.pid)
        except psutil.Error:
            pass
        return pids

    def _find_strata_proc(self, server_pid: int | None) -> psutil.Process | None:
        if server_pid is None:
            return None
        if self._strata_proc is not None:
            try:
                if self._strata_proc.is_running():
                    return self._strata_proc
            except psutil.Error:
                self._strata_proc = None
        try:
            parent = psutil.Process(server_pid)
            for c in parent.children(recursive=True):
                try:
                    if "strata-poly" in (c.name() or "").lower():
                        c.cpu_percent(interval=None)
                        self._strata_proc = c
                        return c
                except psutil.Error:
                    continue
        except psutil.Error:
            pass
        return None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._t0 = time.monotonic()
        self._thread = threading.Thread(target=self._run, daemon=True, name="win-telemetry")
        self._thread.start()

    def _run(self) -> None:
        writer = None
        fp = None
        if self.csv_path is not None:
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            fp = open(self.csv_path, "w", newline="", encoding="utf-8")
            writer = csv.DictWriter(fp, fieldnames=self.CSV_FIELDS)
            writer.writeheader()
        try:
            while not self._stop.is_set():
                now_mono = time.monotonic()
                with self._lock:
                    server_pid = self._server_pid
                    hog_pid = self._hog_pid
                    phase = self._phase
                sproc = self._find_strata_proc(server_pid)
                spid = sproc.pid if sproc is not None else None
                hpids = self._find_hog_pids(hog_pid)

                row: dict[str, Any] = {
                    "ts_rel_s": round(now_mono - self._t0, 3),
                    "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "phase": phase,
                    "strata_pid": spid,
                }
                try:
                    ms = phys_mem_status()
                    row["avail_phys_mib"] = round(ms["avail_phys_mib"], 1)
                except Exception:
                    pass
                pdh_vals = self.pdh.sample(spid, hog_pids=hpids)
                for k, v in pdh_vals.items():
                    row[k] = round(v, 3) if isinstance(v, float) else v
                nv_vals = self.nvml.read()
                for k, v in nv_vals.items():
                    if k in self.CSV_FIELDS:
                        row[k] = round(v, 2) if isinstance(v, float) else v
                if nv_vals.get("gpu_temp_c") is not None and nv_vals["gpu_temp_c"] >= HARD_THERMAL_LIMIT_C:
                    self.thermal_abort = True

                if sproc is not None:
                    try:
                        raw_cpu = sproc.cpu_percent(interval=None)
                        row["proc_cpu_raw_pct"] = round(raw_cpu, 2)
                        row["proc_cpu_pct"] = round(raw_cpu / self.logical_cpus, 2)
                        mi = sproc.memory_info()
                        row["proc_wset_mib"] = round(getattr(mi, "wset", mi.rss) / (1024 * 1024), 1)
                        row["proc_private_mib"] = round(getattr(mi, "private", 0) / (1024 * 1024), 1)
                        row["proc_pagefile_mib"] = round(getattr(mi, "pagefile", 0) / (1024 * 1024), 1)
                        faults = getattr(mi, "num_page_faults", None)
                        if faults is not None:
                            if self._prev_faults is not None and now_mono > self._prev_faults[0]:
                                dt = now_mono - self._prev_faults[0]
                                row["proc_faults_per_s"] = round(max(0, faults - self._prev_faults[1]) / dt, 1)
                            self._prev_faults = (now_mono, faults)
                        io = sproc.io_counters()
                        if io is not None:
                            if self._prev_io is not None and now_mono > self._prev_io[0]:
                                dt = now_mono - self._prev_io[0]
                                row["proc_read_mb_s"] = round(
                                    max(0, io.read_bytes - self._prev_io[1]) / (1024 * 1024 * dt), 2
                                )
                            self._prev_io = (now_mono, io.read_bytes)
                    except psutil.Error:
                        pass

                with self._lock:
                    self._rows.append(row)
                if writer is not None:
                    writer.writerow({k: row.get(k, "") for k in self.CSV_FIELDS})
                    fp.flush()
                self._stop.wait(self.interval_s)
        finally:
            if fp is not None:
                fp.close()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        self.pdh.close()

    def rows(self, phase_prefix: str | None = None, exclude_teardown: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            rs = list(self._rows)
        if exclude_teardown:
            rs = [r for r in rs if not str(r.get("phase", "")).endswith("_teardown")]
        if phase_prefix is None:
            return rs
        return [r for r in rs if str(r.get("phase", "")).startswith(phase_prefix)]

    def preload_shared_mib(self) -> float | None:
        with self._lock:
            rs = list(self._rows)
        for r in rs:
            v = r.get("wddm_sys_shared_mib")
            if v is not None and v != "":
                return float(v)
        return None

    @staticmethod
    def summarize(rows: list[dict[str, Any]], preload_shr_mib: float | None = None) -> dict[str, Any]:
        def vals(key: str) -> list[float]:
            return [float(r[key]) for r in rows if r.get(key) is not None and r.get(key) != ""]

        def pct(xs: list[float], p: float) -> float | None:
            if not xs:
                return None
            s = sorted(xs)
            k = (len(s) - 1) * p
            lo, hi = int(k), min(int(k) + 1, len(s) - 1)
            return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 2)

        def stats(key: str) -> dict[str, float | None]:
            xs = vals(key)
            if not xs:
                return {"min": None, "mean": None, "p95": None, "max": None}
            return {
                "min": round(min(xs), 2),
                "mean": round(statistics.mean(xs), 2),
                "p95": pct(xs, 0.95),
                "max": round(max(xs), 2),
            }

        shr = vals("wddm_sys_shared_mib")
        shr_base = round(shr[0], 2) if shr else None
        shr_max = round(max(shr), 2) if shr else None
        shr_delta = round(max(shr) - shr[0], 2) if shr else None
        preload_base = round(preload_shr_mib, 2) if preload_shr_mib is not None else shr_base
        shr_delta_preload = round(max(shr) - preload_base, 2) if (shr and preload_base is not None) else shr_delta
        return {
            "samples": len(rows),
            "avail_phys_mib": stats("avail_phys_mib"),
            "pages_input_sec": stats("pages_input_sec"),
            "page_reads_sec": stats("page_reads_sec"),
            "sys_cpu_pct": stats("sys_cpu_pct"),
            "proc_cpu_pct": stats("proc_cpu_pct"),
            "proc_wset_mib": stats("proc_wset_mib"),
            "proc_private_mib": stats("proc_private_mib"),
            "proc_faults_per_s": stats("proc_faults_per_s"),
            "wddm_sys_dedicated_mib": stats("wddm_sys_dedicated_mib"),
            "wddm_sys_shared_mib": {
                **stats("wddm_sys_shared_mib"),
                "baseline": shr_base,
                "delta": shr_delta,
                "preload_baseline": preload_base,
                "delta_from_preload": shr_delta_preload,
            },
            "wddm_proc_dedicated_mib": stats("wddm_proc_dedicated_mib"),
            "wddm_proc_shared_mib": stats("wddm_proc_shared_mib"),
            "wddm_hog_dedicated_mib": stats("wddm_hog_dedicated_mib"),
            "nvml_mem_used_mib": stats("nvml_mem_used_mib"),
            "gpu_temp_c": stats("gpu_temp_c"),
        }


# --------------------------------------------------------------------------- Pressure Helper Entrypoints
def _watch_stdin_stop(stop_evt: threading.Event) -> None:
    def _reader():
        try:
            for line in sys.stdin:
                if line.strip().upper() == "STOP":
                    break
        except Exception:
            pass
        stop_evt.set()

    t = threading.Thread(target=_reader, daemon=True)
    t.start()


def run_ram_hog_helper(target_avail_mib: int, floor_mib: int, chunk_mib: int, max_alloc_mib: int) -> int:
    MEM_COMMIT = 0x1000
    MEM_RESERVE = 0x2000
    MEM_RELEASE = 0x8000
    PAGE_READWRITE = 0x04

    stop_evt = threading.Event()
    _watch_stdin_stop(stop_evt)

    floor_mib = max(floor_mib, HARD_RAM_FLOOR_MIB)
    target_avail_mib = max(target_avail_mib, floor_mib + 256)
    safe_margin_mib = floor_mib + 128
    chunk_bytes = chunk_mib * 1024 * 1024
    stride_count = chunk_bytes // 4096
    fill_pattern = b"\x5a" * stride_count
    allocs: list[int] = []
    ready_sent = False

    def free_one() -> bool:
        if not allocs:
            return False
        ptr = allocs.pop()
        _K32.VirtualFree(ctypes.c_void_p(ptr), 0, MEM_RELEASE)
        return True

    try:
        while not stop_evt.is_set():
            avail = phys_mem_status()["avail_phys_mib"]
            alloc_mib = len(allocs) * chunk_mib
            if avail < safe_margin_mib:
                while allocs and phys_mem_status()["avail_phys_mib"] < max(target_avail_mib, floor_mib + 256):
                    free_one()
                if not ready_sent:
                    ready_sent = True
                    avail2 = phys_mem_status()["avail_phys_mib"]
                    print(f"READY avail_mib={avail2:.1f} allocated_mib={len(allocs) * chunk_mib} floor_mib={floor_mib}", flush=True)
                stop_evt.wait(0.2)
            elif avail > target_avail_mib + 128 and (avail - chunk_mib) >= safe_margin_mib and alloc_mib + chunk_mib <= max_alloc_mib:
                ptr = _K32.VirtualAlloc(None, chunk_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
                if ptr:
                    arr = (ctypes.c_char * chunk_bytes).from_address(ptr)
                    arr[::4096] = fill_pattern
                    allocs.append(ptr)
                    # Check floor immediately after touching physical pages.
                    if phys_mem_status()["avail_phys_mib"] < safe_margin_mib:
                        free_one()
                else:
                    if not ready_sent:
                        ready_sent = True
                        print(f"READY avail_mib={avail:.1f} allocated_mib={len(allocs) * chunk_mib} floor_mib={floor_mib}", flush=True)
                    stop_evt.wait(0.2)
            else:
                if not ready_sent:
                    ready_sent = True
                    print(f"READY avail_mib={avail:.1f} allocated_mib={len(allocs) * chunk_mib} floor_mib={floor_mib}", flush=True)
                stop_evt.wait(0.2)
    finally:
        while allocs:
            free_one()
    return 0


def run_vram_hog_helper(target_mib: int, floor_mib: int, chunk_mib: int, emit_status: bool = False) -> int:
    stop_evt = threading.Event()
    _watch_stdin_stop(stop_evt)

    floor_mib = max(floor_mib, HARD_VRAM_FLOOR_MIB)
    cudart = load_cudart()
    cudart.cudaSetDevice(0)
    nvml = NvmlReader(0)
    chunk_bytes = chunk_mib * 1024 * 1024
    allocs: list[int] = []
    ready_sent = False
    shed_occurred = False
    last_status_t = 0.0
    last_status_mib = -1

    def effective_free_mib() -> float:
        cf, _ = cuda_mem_info_mib(cudart)
        nf = nvml.read().get("nvml_mem_free_mib")
        return min(cf, nf) if nf is not None else cf

    def free_one() -> bool:
        if not allocs:
            return False
        ptr = allocs.pop()
        cudart.cudaFree(ctypes.c_void_p(ptr))
        return True

    def maybe_emit_status(alloc_mib_now: int, free_now: float) -> None:
        nonlocal last_status_t, last_status_mib
        if not emit_status or not ready_sent:
            return
        now = time.monotonic()
        if alloc_mib_now != last_status_mib or (now - last_status_t) >= 0.5:
            last_status_t = now
            last_status_mib = alloc_mib_now
            print(f"STATUS allocated_mib={alloc_mib_now} free_mib={free_now:.1f}", flush=True)

    try:
        while not stop_evt.is_set():
            free_mib = effective_free_mib()
            alloc_mib = len(allocs) * chunk_mib
            alloc_floor = floor_mib + 256 if shed_occurred else floor_mib
            if free_mib < floor_mib:
                shed_occurred = True
                while allocs and effective_free_mib() < floor_mib + 256:
                    free_one()
                f2 = effective_free_mib()
                alloc_now = len(allocs) * chunk_mib
                if not ready_sent:
                    ready_sent = True
                    print(f"READY allocated_mib={alloc_now} free_mib={f2:.1f} floor_mib={floor_mib}", flush=True)
                maybe_emit_status(alloc_now, f2)
                stop_evt.wait(0.2)
            elif (free_mib - chunk_mib) >= alloc_floor and alloc_mib + chunk_mib <= target_mib:
                ptr = ctypes.c_void_p()
                rc = cudart.cudaMalloc(ctypes.byref(ptr), chunk_bytes)
                if rc == 0 and ptr.value:
                    rc_set = cudart.cudaMemset(ptr, 0x5A, chunk_bytes)
                    rc_sync = cudart.cudaDeviceSynchronize()
                    if rc_set != 0 or rc_sync != 0:
                        cudart.cudaFree(ptr)
                        f2 = effective_free_mib()
                        alloc_now = len(allocs) * chunk_mib
                        if not ready_sent:
                            ready_sent = True
                            print(f"READY allocated_mib={alloc_now} free_mib={f2:.1f} floor_mib={floor_mib}", flush=True)
                        maybe_emit_status(alloc_now, f2)
                        stop_evt.wait(0.2)
                        continue
                    allocs.append(int(ptr.value))
                    if effective_free_mib() < floor_mib:
                        shed_occurred = True
                        free_one()
                    maybe_emit_status(len(allocs) * chunk_mib, effective_free_mib())
                else:
                    f2 = effective_free_mib()
                    alloc_now = len(allocs) * chunk_mib
                    if not ready_sent:
                        ready_sent = True
                        print(f"READY allocated_mib={alloc_now} free_mib={f2:.1f} floor_mib={floor_mib}", flush=True)
                    maybe_emit_status(alloc_now, f2)
                    stop_evt.wait(0.2)
            else:
                if not ready_sent:
                    ready_sent = True
                    print(f"READY allocated_mib={alloc_mib} free_mib={free_mib:.1f} floor_mib={floor_mib}", flush=True)
                maybe_emit_status(alloc_mib, free_mib)
                stop_evt.wait(0.2)
    finally:
        while allocs:
            free_one()
    return 0


class PressureChild:
    def __init__(self, job: wt.HANDLE | None, mode: str, extra_args: list[str], track_status: bool = False):
        cmd_args = list(extra_args)
        if track_status and "--emit-status" not in cmd_args:
            cmd_args.append("--emit-status")
        cmd = [sys.executable, str(Path(__file__).resolve()), "--helper-mode", mode, *cmd_args]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        _assign_pid_to_job(job, self.proc)
        self.ready_line = ""
        self.track_status = track_status
        self._status_lock = threading.Lock()
        self._status_samples: list[tuple[float, int, float]] = []
        self._reader_thread: threading.Thread | None = None

    def _start_status_reader(self) -> None:
        if not self.track_status or self._reader_thread is not None or self.proc.stdout is None:
            return

        def _drain() -> None:
            try:
                for raw in self.proc.stdout:
                    line = raw.strip()
                    if not line.startswith("STATUS "):
                        continue
                    kv = {}
                    for part in line.split()[1:]:
                        if "=" in part:
                            k, v = part.split("=", 1)
                            kv[k] = v
                    if "allocated_mib" in kv and "free_mib" in kv:
                        with self._status_lock:
                            self._status_samples.append(
                                (time.monotonic(), int(float(kv["allocated_mib"])), float(kv["free_mib"]))
                            )
            except Exception:
                pass

        self._reader_thread = threading.Thread(target=_drain, daemon=True)
        self._reader_thread.start()

    def status_summary(self, since_mono: float | None = None) -> dict[str, Any]:
        with self._status_lock:
            rows = list(self._status_samples)
        if since_mono is not None:
            rows = [r for r in rows if r[0] >= since_mono]
        if not rows:
            return {
                "samples": 0,
                "min_allocated_mib": None,
                "mean_allocated_mib": None,
                "max_allocated_mib": None,
                "last_allocated_mib": None,
                "min_free_mib": None,
            }
        allocs = [r[1] for r in rows]
        frees = [r[2] for r in rows]
        return {
            "samples": len(rows),
            "min_allocated_mib": min(allocs),
            "mean_allocated_mib": round(statistics.mean(allocs), 1),
            "max_allocated_mib": max(allocs),
            "last_allocated_mib": allocs[-1],
            "min_free_mib": round(min(frees), 1),
        }

    def wait_ready(self, timeout_s: float = 30.0) -> str:
        q: queue.Queue[str | None] = queue.Queue()

        def _read():
            try:
                line = self.proc.stdout.readline()
                q.put(line.strip() if line else None)
            except Exception:
                q.put(None)

        t = threading.Thread(target=_read, daemon=True)
        t.start()
        try:
            line = q.get(timeout=timeout_s)
        except queue.Empty:
            raise TimeoutError(f"Pressure child {self.proc.pid} did not emit READY within {timeout_s}s")
        if line is None:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"Pressure child exited early rc={self.proc.poll()} stderr={err}")
        self.ready_line = line
        if self.track_status:
            kv = {}
            for part in line.split()[1:]:
                if "=" in part:
                    k, v = part.split("=", 1)
                    kv[k] = v
            if "allocated_mib" in kv and "free_mib" in kv:
                with self._status_lock:
                    self._status_samples.append(
                        (time.monotonic(), int(float(kv["allocated_mib"])), float(kv["free_mib"]))
                    )
            self._start_status_reader()
        return line

    def stop(self) -> None:
        try:
            if self.proc.stdin:
                try:
                    self.proc.stdin.write("STOP\n")
                    self.proc.stdin.flush()
                except Exception:
                    pass
                try:
                    self.proc.stdin.close()
                except Exception:
                    pass
            self.proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=5.0)
        if self._reader_thread is not None:
            self._reader_thread.join(timeout=2.0)


# --------------------------------------------------------------------------- Prompt Builder
class PromptFactory:
    def __init__(self, tokenizer_dir: Path):
        tok_tools = REPO_ROOT / "terminal" / "tools"
        if str(tok_tools) not in sys.path:
            sys.path.insert(0, str(tok_tools))
        import strata_tokenizer as st

        self.tok = st.Tokenizer.from_dir(tokenizer_dir)
        corpus_parts = []
        for rel in ("README.md", "docs/GLM.md", "engine/src/poly/main.cpp", "terminal/serve/server.py"):
            p = REPO_ROOT / rel
            if p.exists():
                corpus_parts.append(p.read_text(encoding="utf-8", errors="replace"))
        if not corpus_parts:
            corpus_parts.append("PolyStrata deterministic stress corpus block. " * 2000)
        raw_corpus = "\n\n".join(corpus_parts)
        self.base_ids = self.tok.encode(raw_corpus)
        while len(self.base_ids) < 20000:
            self.base_ids = self.base_ids + self.base_ids

    def make_prompt(self, session_tag: str, target_tokens: int, offset_tokens: int = 0) -> str:
        prefix = f"[{session_tag}] Analyze the following repository excerpts and summarize key modules:\n"
        suffix = "\n\nProvide a concise technical summary in 4 sentences."
        overhead = len(self.tok.encode(prefix + suffix)) + 32
        need = max(64, target_tokens - overhead)
        start = offset_tokens % max(1, len(self.base_ids) - need - 1)
        body = self.tok.decode(self.base_ids[start : start + need])
        return prefix + body + suffix


# --------------------------------------------------------------------------- Server Runner & HTTP Client
def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def kill_proc_tree(pid: int, timeout_s: float = 15.0) -> None:
    try:
        p = psutil.Process(pid)
    except psutil.Error:
        return
    kids = p.children(recursive=True)
    for c in kids + [p]:
        try:
            c.terminate()
        except psutil.Error:
            pass
    _, alive = psutil.wait_procs(kids + [p], timeout=timeout_s)
    for c in alive:
        try:
            c.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(alive, timeout=5.0)


def check_no_stray_processes(ignore_pids: set[int] | None = None) -> list[dict[str, Any]]:
    ignore = ignore_pids or set()
    stray = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            pid = p.info["pid"]
            if pid in ignore or pid == os.getpid():
                continue
            name = (p.info.get("name") or "").lower()
            cmd = " ".join(p.info.get("cmdline") or []).lower()
            is_python = "python" in name
            if "strata-poly" in name or (
                is_python and (("server.py" in cmd and "strata" in cmd) or ("--helper-mode" in cmd and " -c " not in cmd))
            ):
                stray.append({"pid": pid, "name": p.info.get("name"), "cmd": cmd[:200]})
        except psutil.Error:
            continue
    return stray


class ManagedServer:
    def __init__(
        self,
        job: wt.HANDLE | None,
        exe: Path,
        preset: dict[str, Any],
        extra_args: list[str],
        parallel: int,
        out_dir: Path,
        label: str,
    ):
        self.job = job
        self.exe = exe
        self.preset = preset
        self.extra_args = extra_args
        self.parallel = parallel
        self.out_dir = out_dir
        self.label = label
        self.port = pick_free_port()
        self.proc: subprocess.Popen | None = None
        self.server_log_path = out_dir / f"server_{label}.log"
        self.engine_log_path = out_dir / f"engine_{label}.log"
        self.cfg_path = out_dir / f"cfg_{label}.json"
        self.last_args: list[str] = []
        self._log_fp = None

    def start(self, timeout_s: float = 300.0, sampler: WinTelemetrySampler | None = None) -> float:
        args = [
            "--model",
            str(self.preset["gguf"]),
            "--max-context",
            "16384",
            "--expert-profile",
            str(self.preset["expert_profile"]),
            *self.preset["args"],
            *self.extra_args,
        ]
        self.last_args = list(args)
        cfg = {
            "exe": str(self.exe),
            "args": args,
            "cwd": str(REPO_ROOT / "terminal"),
            "tokenizer": str(self.preset["tokenizer"]),
            "model_name": self.preset["name"],
            "log": str(self.engine_log_path),
            "lib_dirs": CUDA_BIN_DIRS,
            "port": self.port,
            "gpu": 0,
            "open_browser": False,
        }
        self.cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        self.engine_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.engine_log_path.unlink(missing_ok=True)

        cmd = [
            sys.executable,
            str(REPO_ROOT / "terminal" / "serve" / "server.py"),
            "--engine",
            "strata",
            "--config",
            str(self.cfg_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--parallel",
            str(self.parallel),
        ]
        self._log_fp = open(self.server_log_path, "w", encoding="utf-8")
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        env["PATH"] = ";".join(CUDA_BIN_DIRS) + ";" + env.get("PATH", "")

        t0 = time.monotonic()
        self.proc = subprocess.Popen(
            cmd,
            stdout=self._log_fp,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=str(REPO_ROOT / "terminal"),
        )
        _assign_pid_to_job(self.job, self.proc)
        if sampler is not None:
            sampler.set_server_pid(self.proc.pid)

        health_url = f"http://127.0.0.1:{self.port}/health"
        while time.monotonic() - t0 < timeout_s:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server.py exited rc={self.proc.returncode}; see {self.server_log_path}")
            try:
                with urllib.request.urlopen(health_url, timeout=5.0) as resp:
                    if resp.status == 200:
                        data = json.loads(resp.read().decode("utf-8"))
                        if data.get("status") == "ok" and data.get("loaded"):
                            return time.monotonic() - t0
            except Exception:
                pass
            time.sleep(1.0)
        raise TimeoutError(f"Server {self.label} not ready/loaded within {timeout_s}s")

    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        if self.proc is not None:
            kill_proc_tree(self.proc.pid)
            self.proc = None
        if self._log_fp is not None:
            self._log_fp.close()
            self._log_fp = None


def send_chat_request(
    base_url: str,
    prompt: str,
    max_tokens: int = 192,
    stream: bool = True,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    body = {
        "model": "strata",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": stream,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_tok_s: float | None = None
    chunks_n = 0
    timings: dict[str, Any] = {}
    usage: dict[str, Any] = {}
    http_status = 0
    err_msg: str | None = None

    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            http_status = int(resp.status)
            if not stream:
                payload = json.loads(resp.read().decode("utf-8"))
                wall_s = time.perf_counter() - t0
                timings = payload.get("timings") or {}
                usage = payload.get("usage") or {}
                pred_n = timings.get("predicted_n", usage.get("completion_tokens", 0))
                return {
                    "ok": True,
                    "http_status": http_status,
                    "wall_s": wall_s,
                    "ttft_s": (timings["prompt_ms"] / 1000.0) if timings.get("prompt_ms") else wall_s,
                    "prompt_n": timings.get("prompt_n", usage.get("prompt_tokens", 0)),
                    "reused_n": timings.get("cache_n", (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)),
                    "pred_n": pred_n,
                    "prompt_tps": timings.get("prompt_per_second"),
                    "decode_tps": timings.get("predicted_per_second"),
                    "error": None,
                }

            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                d = line[5:].strip()
                if d == "[DONE]":
                    break
                try:
                    j = json.loads(d)
                except ValueError:
                    continue
                if "error" in j:
                    err_msg = json.dumps(j["error"])
                    continue
                for ch in j.get("choices", []):
                    dl = ch.get("delta") or {}
                    piece = (dl.get("content") or "") + (dl.get("reasoning_content") or "")
                    if piece:
                        if first_tok_s is None:
                            first_tok_s = time.perf_counter() - t0
                        chunks_n += 1
                if j.get("usage"):
                    usage = j["usage"]
                if j.get("timings"):
                    timings = j["timings"]
    except urllib.error.HTTPError as e:
        http_status = int(e.code)
        try:
            err_msg = e.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            err_msg = repr(e)
    except Exception as e:
        err_msg = repr(e)

    wall_s = time.perf_counter() - t0
    pred_n = int(timings.get("predicted_n") or usage.get("completion_tokens") or chunks_n)
    prompt_n = int(timings.get("prompt_n") or usage.get("prompt_tokens") or 0)
    reused_n = int(timings.get("cache_n") or (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    decode_tps = timings.get("predicted_per_second")
    if decode_tps is None and pred_n > 1 and first_tok_s is not None and wall_s > first_tok_s:
        decode_tps = (pred_n - 1) / (wall_s - first_tok_s)
    prompt_tps = timings.get("prompt_per_second")
    if prompt_tps is None and prompt_n > reused_n and first_tok_s and first_tok_s > 0:
        prompt_tps = (prompt_n - reused_n) / first_tok_s

    return {
        "ok": http_status == 200 and err_msg is None and pred_n > 0,
        "http_status": http_status,
        "wall_s": round(wall_s, 3),
        "ttft_s": round(first_tok_s, 3) if first_tok_s is not None else None,
        "prompt_n": prompt_n,
        "reused_n": reused_n,
        "pred_n": pred_n,
        "prompt_tps": round(float(prompt_tps), 2) if prompt_tps is not None else None,
        "decode_tps": round(float(decode_tps), 2) if decode_tps is not None else None,
        "error": err_msg,
    }


def _extract_log_highlights(log_path: Path) -> list[str]:
    if not log_path.exists():
        return []
    keywords = ("park", "evict", "shrink", "vram", "pool", "lock", "ram", "503", "error", "busy", "silent", "refus")
    hits = []
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        low = line.lower()
        if any(k in low for k in keywords):
            hits.append(line.strip()[:240])
    return hits[-30:]


def _agg_requests(reqs: list[dict[str, Any]], wall_s: float | None = None) -> dict[str, Any]:
    http_503 = sum(1 for r in reqs if r.get("http_status") == 503)
    errors = [r for r in reqs if not r.get("ok")]
    pp = [r["prompt_tps"] for r in reqs if r.get("prompt_tps")]
    tg = [r["decode_tps"] for r in reqs if r.get("decode_tps")]
    ttft = [r["ttft_s"] for r in reqs if r.get("ttft_s") is not None]
    total_pred = sum(int(r.get("pred_n") or 0) for r in reqs)
    agg_decode = (total_pred / wall_s) if (wall_s and wall_s > 0 and total_pred > 0) else None
    return {
        "requests_total": len(reqs),
        "requests_ok": len(reqs) - len(errors),
        "http_503_count": http_503,
        "error_count": len(errors),
        "errors_sample": [e.get("error") for e in errors[:3]],
        "total_pred_tokens": total_pred,
        "burst_wall_s": round(wall_s, 3) if wall_s is not None else None,
        "agg_throughput_tps": round(agg_decode, 2) if agg_decode is not None else None,
        "prefill_tps_median": round(statistics.median(pp), 2) if pp else None,
        "decode_tps_median": round(statistics.median(tg), 2) if tg else None,
        "ttft_s_median": round(statistics.median(ttft), 3) if ttft else None,
        "ttft_s_max": round(max(ttft), 3) if ttft else None,
    }


# --------------------------------------------------------------------------- Scenario Execution
def _pre_run_guard() -> None:
    ms = phys_mem_status()
    if ms["avail_phys_mib"] < HARD_RAM_FLOOR_MIB:
        raise RuntimeError(f"Aborting: avail physical RAM {ms['avail_phys_mib']:.1f} MiB < {HARD_RAM_FLOOR_MIB} MiB floor")
    nv = NvmlReader(0).read()
    free_vram = nv.get("nvml_mem_free_mib")
    if free_vram is not None and free_vram < HARD_VRAM_FLOOR_MIB:
        raise RuntimeError(f"Aborting: free VRAM {free_vram:.1f} MiB < {HARD_VRAM_FLOOR_MIB} MiB floor")
    if nv.get("gpu_temp_c") is not None and nv["gpu_temp_c"] >= HARD_THERMAL_LIMIT_C:
        raise RuntimeError(f"Aborting: GPU temp {nv['gpu_temp_c']} C >= {HARD_THERMAL_LIMIT_C} C")


def _expert_tier_args(profile_mode: str, conv_args: list[str]) -> list[str]:
    if profile_mode == "lock_only":
        return ["--lock-experts", *conv_args]
    extra = ["--ram-experts-mib", "4096", "--cold-lut", *conv_args]
    if profile_mode == "pinned":
        extra.append("--lock-experts")
    return extra


def run_scenario_a(
    job: wt.HANDLE | None, exe: Path, preset: dict[str, Any], pf: PromptFactory, out_dir: Path, profile_mode: str
) -> dict[str, Any]:
    _pre_run_guard()
    extra = _expert_tier_args(profile_mode, ["--conversation-cache-mib", "auto"])

    sampler = WinTelemetrySampler(out_dir / "timeseries_a_single_stream.csv", interval_s=0.5)
    srv = ManagedServer(job, exe, preset, extra, parallel=1, out_dir=out_dir, label="a_single_stream")
    reqs = []
    t_wall0 = time.monotonic()
    try:
        sampler.start()
        sampler.set_phase("a_load")
        load_s = srv.start(sampler=sampler)

        sampler.set_phase("a_warmup")
        send_chat_request(srv.base_url(), pf.make_prompt("a-warmup", 256, 0), max_tokens=32, stream=True)

        sampler.set_phase("a_run")
        t_run0 = time.perf_counter()
        for k in range(3):
            if sampler.thermal_abort:
                raise RuntimeError("Thermal guard triggered (>= 87 C)")
            r = send_chat_request(
                srv.base_url(),
                pf.make_prompt(f"a-req-{k}", 2048, offset_tokens=k * 2048),
                max_tokens=192,
                stream=True,
            )
            reqs.append(r)
        run_wall = time.perf_counter() - t_run0
    finally:
        sampler.set_phase("a_single_stream_teardown")
        srv.stop()
        sampler.stop()

    preload_shr = sampler.preload_shared_mib()
    return {
        "scenario": "a_single_stream",
        "engine_args": srv.last_args,
        "load_s": round(load_s, 2) if "load_s" in locals() else None,
        "wall_s": round(time.monotonic() - t_wall0, 2),
        "metrics": _agg_requests(reqs, wall_s=locals().get("run_wall")),
        "requests": reqs,
        "telemetry": WinTelemetrySampler.summarize(sampler.rows("a_run"), preload_shr_mib=preload_shr),
        "telemetry_all": WinTelemetrySampler.summarize(sampler.rows(exclude_teardown=True), preload_shr_mib=preload_shr),
        "log_highlights": _extract_log_highlights(srv.engine_log_path),
    }


def run_scenario_b(
    job: wt.HANDLE | None,
    exe: Path,
    preset: dict[str, Any],
    pf: PromptFactory,
    out_dir: Path,
    batch_n: int,
) -> dict[str, Any]:
    _pre_run_guard()
    name = f"b_batch{batch_n}"
    extra = ["--vram-pool", "--conversation-cache-mib", "auto"]
    sampler = WinTelemetrySampler(out_dir / f"timeseries_{name}.csv", interval_s=0.5)
    srv = ManagedServer(job, exe, preset, extra, parallel=batch_n, out_dir=out_dir, label=name)
    all_reqs: list[dict[str, Any]] = []
    round_walls: list[float] = []
    t_wall0 = time.monotonic()
    try:
        sampler.start()
        sampler.set_phase(f"{name}_load")
        load_s = srv.start(sampler=sampler)

        sampler.set_phase(f"{name}_warmup")
        send_chat_request(srv.base_url(), pf.make_prompt(f"{name}-warmup", 256, 0), max_tokens=32, stream=True)

        for rnd in range(2):
            if sampler.thermal_abort:
                raise RuntimeError("Thermal guard triggered (>= 87 C)")
            sampler.set_phase(f"{name}_r{rnd}")
            res_box: dict[int, dict[str, Any]] = {}

            def _worker(idx: int, rnd_idx: int = rnd) -> None:
                res_box[idx] = send_chat_request(
                    srv.base_url(),
                    pf.make_prompt(f"{name}-r{rnd_idx}-c{idx}", 3072, offset_tokens=(rnd_idx * batch_n + idx) * 1500),
                    max_tokens=192,
                    stream=True,
                )

            threads = [threading.Thread(target=_worker, args=(i,)) for i in range(batch_n)]
            t0 = time.perf_counter()
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            round_walls.append(time.perf_counter() - t0)
            for i in range(batch_n):
                all_reqs.append(res_box[i])
    finally:
        sampler.set_phase(f"{name}_teardown")
        srv.stop()
        sampler.stop()

    preload_shr = sampler.preload_shared_mib()
    return {
        "scenario": name,
        "batch": batch_n,
        "engine_args": srv.last_args,
        "load_s": round(load_s, 2) if "load_s" in locals() else None,
        "wall_s": round(time.monotonic() - t_wall0, 2),
        "metrics": _agg_requests(all_reqs, wall_s=sum(round_walls) if round_walls else None),
        "requests": all_reqs,
        "telemetry": WinTelemetrySampler.summarize(sampler.rows(f"{name}_r"), preload_shr_mib=preload_shr),
        "telemetry_all": WinTelemetrySampler.summarize(sampler.rows(exclude_teardown=True), preload_shr_mib=preload_shr),
        "log_highlights": _extract_log_highlights(srv.engine_log_path),
    }


def run_scenario_c(
    job: wt.HANDLE | None, exe: Path, preset: dict[str, Any], pf: PromptFactory, out_dir: Path, profile_mode: str
) -> dict[str, Any]:
    _pre_run_guard()
    extra = _expert_tier_args(
        profile_mode,
        [
            "--conversation-cache-mib",
            "4096",
            "--conversation-cache-slots",
            "4",
            "--conversation-cache-min-free-mib",
            "2560",
        ],
    )

    sampler = WinTelemetrySampler(out_dir / "timeseries_c_ram_pressure.csv", interval_s=0.5)
    srv = ManagedServer(job, exe, preset, extra, parallel=1, out_dir=out_dir, label="c_ram_pressure")
    hog: PressureChild | None = None
    pre_reqs: list[dict[str, Any]] = []
    press_reqs: list[dict[str, Any]] = []
    hog_ready = ""
    t_wall0 = time.monotonic()
    try:
        sampler.start()
        sampler.set_phase("c_load")
        load_s = srv.start(sampler=sampler)

        sampler.set_phase("c_pre")
        prompts_park = {}
        for idx, tag in enumerate(("alpha", "bravo", "charlie")):
            prompts_park[tag] = pf.make_prompt(f"c-{tag}", 2500, offset_tokens=idx * 2500)
            pre_reqs.append(send_chat_request(srv.base_url(), prompts_park[tag], max_tokens=128, stream=True))

        sampler.set_phase("c_hog_ramp")
        hog = PressureChild(
            job,
            "ram_hog",
            ["--target-avail-mib", "3072", "--floor-mib", "2560", "--chunk-mib", "64", "--max-alloc-mib", "14336"],
        )
        hog_ready = hog.wait_ready(timeout_s=45.0)

        sampler.set_phase("c_press")
        t_press0 = time.perf_counter()
        press_reqs.append(
            send_chat_request(
                srv.base_url(),
                pf.make_prompt("c-delta", 2500, offset_tokens=9000),
                max_tokens=128,
                stream=True,
            )
        )
        press_reqs.append(
            send_chat_request(
                srv.base_url(),
                prompts_park["alpha"] + "\n\nFollow-up: list the 3 highest-impact files mentioned above.",
                max_tokens=128,
                stream=True,
            )
        )
        press_wall = time.perf_counter() - t_press0
    finally:
        sampler.set_phase("c_ram_pressure_teardown")
        if hog is not None:
            hog.stop()
        srv.stop()
        sampler.stop()

    all_reqs = pre_reqs + press_reqs
    preload_shr = sampler.preload_shared_mib()
    return {
        "scenario": "c_ram_pressure",
        "engine_args": srv.last_args,
        "load_s": round(load_s, 2) if "load_s" in locals() else None,
        "wall_s": round(time.monotonic() - t_wall0, 2),
        "ram_hog_ready": hog_ready,
        "metrics": _agg_requests(all_reqs),
        "pre_pressure_metrics": _agg_requests(pre_reqs),
        "under_pressure_metrics": _agg_requests(press_reqs, wall_s=locals().get("press_wall")),
        "requests": all_reqs,
        "telemetry": WinTelemetrySampler.summarize(sampler.rows("c_press"), preload_shr_mib=preload_shr),
        "telemetry_pre": WinTelemetrySampler.summarize(sampler.rows("c_pre"), preload_shr_mib=preload_shr),
        "telemetry_all": WinTelemetrySampler.summarize(sampler.rows(exclude_teardown=True), preload_shr_mib=preload_shr),
        "log_highlights": _extract_log_highlights(srv.engine_log_path),
    }


def run_scenario_d(
    job: wt.HANDLE | None, exe: Path, preset: dict[str, Any], pf: PromptFactory, out_dir: Path
) -> dict[str, Any]:
    _pre_run_guard()
    extra = ["--vram-pool", "--vram-reserve-mib", "2560", "--conversation-cache-mib", "auto"]
    sampler = WinTelemetrySampler(out_dir / "timeseries_d_vram_pressure.csv", interval_s=0.5)
    srv = ManagedServer(job, exe, preset, extra, parallel=2, out_dir=out_dir, label="d_vram_pressure")
    hog: PressureChild | None = None
    reqs: list[dict[str, Any]] = []
    hog_ready = ""
    t_wall0 = time.monotonic()
    t_load0 = t_wall0
    t_press0 = t_wall0
    try:
        sampler.start()
        sampler.set_phase("d_hog_ramp")
        hog = PressureChild(
            job,
            "vram_hog",
            ["--target-mib", "1536", "--floor-mib", "1024", "--chunk-mib", "128"],
            track_status=True,
        )
        sampler.set_hog_pid(hog.proc.pid)
        hog_ready = hog.wait_ready(timeout_s=30.0)

        t_load0 = time.monotonic()
        sampler.set_phase("d_load")
        load_s = srv.start(sampler=sampler)

        sampler.set_phase("d_warmup")
        send_chat_request(srv.base_url(), pf.make_prompt("d-warmup", 1024, 0), max_tokens=32, stream=True)

        t_press0 = time.monotonic()
        sampler.set_phase("d_press")
        res_box: dict[int, dict[str, Any]] = {}

        def _worker(idx: int) -> None:
            res_box[idx] = send_chat_request(
                srv.base_url(),
                pf.make_prompt(f"d-press-{idx}", 3072, offset_tokens=idx * 2048),
                max_tokens=192,
                stream=True,
            )

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(2)]
        t0 = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        press_wall = time.perf_counter() - t0
        reqs = [res_box[0], res_box[1]]
    finally:
        sampler.set_phase("d_vram_pressure_teardown")
        sampler.set_hog_pid(None)
        if hog is not None:
            hog.stop()
        srv.stop()
        sampler.stop()

    preload_shr = sampler.preload_shared_mib()
    hog_run_stats = hog.status_summary(since_mono=t_load0) if hog is not None else {}
    hog_press_stats = hog.status_summary(since_mono=t_press0) if hog is not None else {}
    return {
        "scenario": "d_vram_pressure",
        "engine_args": srv.last_args,
        "load_s": round(load_s, 2) if "load_s" in locals() else None,
        "wall_s": round(time.monotonic() - t_wall0, 2),
        "vram_hog_ready": hog_ready,
        "vram_hog_stats": {
            "during_run": hog_run_stats,
            "during_press": hog_press_stats,
        },
        "metrics": _agg_requests(reqs, wall_s=locals().get("press_wall")),
        "requests": reqs,
        "telemetry": WinTelemetrySampler.summarize(sampler.rows("d_press"), preload_shr_mib=preload_shr),
        "telemetry_all": WinTelemetrySampler.summarize(sampler.rows(exclude_teardown=True), preload_shr_mib=preload_shr),
        "log_highlights": _extract_log_highlights(srv.engine_log_path),
    }


def run_scenario_d_dyn(
    job: wt.HANDLE | None, exe: Path, preset: dict[str, Any], pf: PromptFactory, out_dir: Path
) -> dict[str, Any]:
    """Dynamic WDDM DXGI guard without static --vram-reserve-mib: tests post-load vram_hog (--vram-pool)
    and pre-load vram_hog (non-pool) under concurrent --batch 2 traffic."""
    _pre_run_guard()
    t_wall0 = time.monotonic()
    all_reqs: list[dict[str, Any]] = []
    sub_highlights: list[str] = []
    hog_stats_summary: dict[str, Any] = {}

    # Sub-run 1: --vram-pool WITHOUT --vram-reserve-mib; spawn vram_hog POST-LOAD to trigger live shrink + cuMemRelease.
    sampler_pool = WinTelemetrySampler(out_dir / "timeseries_d_dyn_pool.csv", interval_s=0.5)
    srv_pool = ManagedServer(
        job,
        exe,
        preset,
        ["--vram-pool", "--conversation-cache-mib", "auto"],
        parallel=2,
        out_dir=out_dir,
        label="d_dyn_pool",
    )
    hog_pool: PressureChild | None = None
    hog_pool_stats: dict[str, Any] = {}
    t_load0 = t_wall0
    t_press0 = t_wall0
    hog_ready_pool = ""
    try:
        sampler_pool.start()
        sampler_pool.set_phase("d_dyn_pool_load")
        t_load0 = time.monotonic()
        load_pool_s = srv_pool.start(sampler=sampler_pool)

        sampler_pool.set_phase("d_dyn_pool_warmup")
        all_reqs.append(send_chat_request(srv_pool.base_url(), pf.make_prompt("ddyn-warmup", 1024, 0), max_tokens=32, stream=True))

        sampler_pool.set_phase("d_dyn_pool_hog_ramp")
        hog_pool = PressureChild(
            job,
            "vram_hog",
            ["--target-mib", "1536", "--floor-mib", "1024", "--chunk-mib", "128"],
            track_status=True,
        )
        sampler_pool.set_hog_pid(hog_pool.proc.pid)
        hog_ready_pool = hog_pool.wait_ready(timeout_s=30.0)

        t_press0 = time.monotonic()
        sampler_pool.set_phase("d_dyn_pool_press")
        res_box: dict[int, dict[str, Any]] = {}

        def _worker_pool(idx: int) -> None:
            res_box[idx] = send_chat_request(
                srv_pool.base_url(),
                pf.make_prompt(f"ddyn-pool-press-{idx}", 3072, offset_tokens=idx * 2048),
                max_tokens=192,
                stream=True,
            )

        threads = [threading.Thread(target=_worker_pool, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        all_reqs.extend([res_box[0], res_box[1]])

        sampler_pool.set_phase("d_dyn_pool_recover")
        hog_pool_stats = hog_pool.status_summary(since_mono=t_press0)
        hog_pool.stop()
        hog_pool = None
        sampler_pool.set_hog_pid(None)
        time.sleep(0.5)
        all_reqs.append(send_chat_request(srv_pool.base_url(), pf.make_prompt("ddyn-recover", 1024, 4096), max_tokens=64, stream=True))
    finally:
        sampler_pool.set_phase("d_dyn_pool_teardown")
        sampler_pool.set_hog_pid(None)
        if hog_pool is not None:
            hog_pool_stats = hog_pool.status_summary(since_mono=t_press0)
            hog_pool.stop()
        srv_pool.stop()
        sampler_pool.stop()

    preload_shr_pool = sampler_pool.preload_shared_mib()
    pool_press_tel = WinTelemetrySampler.summarize(sampler_pool.rows("d_dyn_pool_press"), preload_shr_mib=preload_shr_pool)
    pool_all_tel = WinTelemetrySampler.summarize(sampler_pool.rows(exclude_teardown=True), preload_shr_mib=preload_shr_pool)
    sub_highlights.extend(_extract_log_highlights(srv_pool.engine_log_path))
    hog_stats_summary["pool_postload"] = {"ready": hog_ready_pool, "press": hog_pool_stats}

    # Sub-run 2: non-pool WITHOUT --vram-reserve-mib; pre-load vram_hog + concurrent --batch 2.
    _pre_run_guard()
    sampler_np = WinTelemetrySampler(out_dir / "timeseries_d_dyn_nonpool.csv", interval_s=0.5)
    srv_np = ManagedServer(
        job,
        exe,
        preset,
        ["--conversation-cache-mib", "auto"],
        parallel=2,
        out_dir=out_dir,
        label="d_dyn_nonpool",
    )
    hog_np: PressureChild | None = None
    hog_ready_np = ""
    t_np_press0 = time.monotonic()
    try:
        sampler_np.start()
        sampler_np.set_phase("d_dyn_nonpool_hog_ramp")
        hog_np = PressureChild(
            job,
            "vram_hog",
            ["--target-mib", "1536", "--floor-mib", "1024", "--chunk-mib", "128"],
            track_status=True,
        )
        sampler_np.set_hog_pid(hog_np.proc.pid)
        hog_ready_np = hog_np.wait_ready(timeout_s=30.0)

        sampler_np.set_phase("d_dyn_nonpool_load")
        srv_np.start(sampler=sampler_np)

        t_np_press0 = time.monotonic()
        sampler_np.set_phase("d_dyn_nonpool_press")
        res_np: dict[int, dict[str, Any]] = {}

        def _worker_np(idx: int) -> None:
            res_np[idx] = send_chat_request(
                srv_np.base_url(),
                pf.make_prompt(f"ddyn-np-press-{idx}", 2048, offset_tokens=idx * 2048),
                max_tokens=128,
                stream=True,
            )

        threads = [threading.Thread(target=_worker_np, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        all_reqs.extend([res_np[0], res_np[1]])
    finally:
        sampler_np.set_phase("d_dyn_nonpool_teardown")
        sampler_np.set_hog_pid(None)
        if hog_np is not None:
            hog_np_stats = hog_np.status_summary(since_mono=t_np_press0)
            hog_np.stop()
        else:
            hog_np_stats = {}
        srv_np.stop()
        sampler_np.stop()

    preload_shr_np = sampler_np.preload_shared_mib()
    np_all_tel = WinTelemetrySampler.summarize(sampler_np.rows(exclude_teardown=True), preload_shr_mib=preload_shr_np)
    sub_highlights.extend(_extract_log_highlights(srv_np.engine_log_path))
    hog_stats_summary["nonpool_preload"] = {"ready": hog_ready_np, "press": hog_np_stats}

    combined_tel_all = dict(pool_all_tel)
    combined_tel_all["wddm_sys_shared_mib"] = {
        **pool_all_tel["wddm_sys_shared_mib"],
        "delta": round(
            max(
                float(pool_all_tel["wddm_sys_shared_mib"]["delta"] or 0.0),
                float(np_all_tel["wddm_sys_shared_mib"]["delta"] or 0.0),
            ),
            2,
        ),
    }
    combined_tel_all["wddm_proc_shared_mib"] = {
        **pool_all_tel["wddm_proc_shared_mib"],
        "max": round(
            max(
                float(pool_all_tel["wddm_proc_shared_mib"]["max"] or 0.0),
                float(np_all_tel["wddm_proc_shared_mib"]["max"] or 0.0),
            ),
            2,
        ),
    }
    return {
        "scenario": "d_dyn_vram_pressure",
        "engine_args": {"pool": srv_pool.last_args, "nonpool": srv_np.last_args},
        "load_s": round(load_pool_s, 2) if "load_pool_s" in locals() else None,
        "wall_s": round(time.monotonic() - t_wall0, 2),
        "vram_hog_ready": hog_ready_pool,
        "vram_hog_stats": hog_stats_summary,
        "metrics": _agg_requests(all_reqs),
        "requests": all_reqs,
        "telemetry": pool_press_tel,
        "telemetry_all": combined_tel_all,
        "telemetry_nonpool": np_all_tel,
        "log_highlights": sub_highlights,
    }


def run_scenario_e(
    job: wt.HANDLE | None, exe: Path, preset: dict[str, Any], pf: PromptFactory, out_dir: Path, profile_mode: str
) -> dict[str, Any]:
    _pre_run_guard()
    extra = _expert_tier_args(
        profile_mode,
        [
            "--conversation-cache-mib",
            "4096",
            "--conversation-cache-slots",
            "3",
            "--conversation-cache-min-free-mib",
            "2560",
            "--conversation-cache-min-tokens",
            "1024",
        ],
    )

    sampler = WinTelemetrySampler(out_dir / "timeseries_e_long_ctx.csv", interval_s=0.5)
    srv = ManagedServer(job, exe, preset, extra, parallel=1, out_dir=out_dir, label="e_long_ctx")
    reqs: list[dict[str, Any]] = []
    health_stop = threading.Event()
    health_lat_ms: list[float] = []
    health_errors: list[str] = []
    t_wall0 = time.monotonic()

    def _poll_health() -> None:
        url = f"{srv.base_url()}/health"
        while not health_stop.is_set():
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(url, timeout=5.0) as r:
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    if r.status == 200:
                        health_lat_ms.append(dt_ms)
                    else:
                        health_errors.append(f"status={r.status}")
            except Exception as exc:
                health_errors.append(repr(exc))
            health_stop.wait(1.0)

    poller: threading.Thread | None = None
    try:
        sampler.start()
        sampler.set_phase("e_load")
        load_s = srv.start(sampler=sampler)

        poller = threading.Thread(target=_poll_health, daemon=True)
        poller.start()

        sampler.set_phase("e_run")
        sessions = {}
        t_run0 = time.perf_counter()
        for idx in range(4):
            if sampler.thermal_abort:
                raise RuntimeError("Thermal guard triggered (>= 87 C)")
            p_text = pf.make_prompt(f"e-session-{idx}", 9000, offset_tokens=idx * 3000)
            sessions[idx] = p_text
            reqs.append(send_chat_request(srv.base_url(), p_text, max_tokens=96, stream=True))

        # Revisit S0 & S1 to trigger conversation_cache docking & resume.
        for idx in (0, 1):
            if sampler.thermal_abort:
                raise RuntimeError("Thermal guard triggered (>= 87 C)")
            reqs.append(
                send_chat_request(
                    srv.base_url(),
                    sessions[idx] + "\n\nTurn 2: give one concrete takeaway from the section above.",
                    max_tokens=96,
                    stream=True,
                )
            )
        run_wall = time.perf_counter() - t_run0
    finally:
        sampler.set_phase("e_long_ctx_teardown")
        health_stop.set()
        if poller is not None:
            poller.join(timeout=3.0)
        srv.stop()
        sampler.stop()

    health_summary = {
        "polls": len(health_lat_ms) + len(health_errors),
        "ok": len(health_lat_ms),
        "errors": len(health_errors),
        "p50_ms": round(statistics.median(health_lat_ms), 2) if health_lat_ms else None,
        "max_ms": round(max(health_lat_ms), 2) if health_lat_ms else None,
    }
    preload_shr = sampler.preload_shared_mib()
    return {
        "scenario": "e_long_ctx",
        "engine_args": srv.last_args,
        "load_s": round(load_s, 2) if "load_s" in locals() else None,
        "wall_s": round(time.monotonic() - t_wall0, 2),
        "metrics": _agg_requests(reqs, wall_s=locals().get("run_wall")),
        "health_poll": health_summary,
        "requests": reqs,
        "telemetry": WinTelemetrySampler.summarize(sampler.rows("e_run"), preload_shr_mib=preload_shr),
        "telemetry_all": WinTelemetrySampler.summarize(sampler.rows(exclude_teardown=True), preload_shr_mib=preload_shr),
        "log_highlights": _extract_log_highlights(srv.engine_log_path),
    }


# --------------------------------------------------------------------------- Self-Test Mode
def run_self_test_pressure(lock_path: Path, job: wt.HANDLE | None) -> int:
    print("[self-test] Step 1: Testing WinGpuLock exclusivity...", flush=True)
    with WinGpuLock(lock_path, owner="self_test_primary") as lk1:
        lk2 = WinGpuLock(lock_path, owner="self_test_secondary")
        acquired2 = lk2.acquire(fail_immediately=True)
        if acquired2:
            lk2.release()
            raise AssertionError("WinGpuLock allowed two simultaneous holders!")
        owner_str = lk2.read_owner()
        assert "self_test_primary" in owner_str, f"Unexpected lock owner metadata: {owner_str!r}"
        print(f"[self-test]   WinGpuLock ok (owner={owner_str.strip()})", flush=True)

        print("[self-test] Step 2: Testing PDH + NVML + LUID + GlobalMemoryStatusEx telemetry...", flush=True)
        sampler = WinTelemetrySampler(csv_path=None, interval_s=0.4)
        sampler.start()
        time.sleep(1.8)
        sampler.stop()
        rows = sampler.rows()
        assert len(rows) >= 2, f"Expected >=2 telemetry rows, got {len(rows)}"
        last = rows[-1]
        assert sampler.luid is not None, "cuDeviceGetLuid failed"
        assert "pages_input_sec" in last, "PDH Pages Input/sec missing"
        assert "wddm_sys_dedicated_mib" in last, "PDH WDDM Adapter Dedicated Usage missing"
        assert "nvml_mem_used_mib" in last and "gpu_temp_c" in last, "NVML metrics missing"
        print(
            f"[self-test]   Telemetry ok: luid={sampler.luid}, avail_ram={last.get('avail_phys_mib')} MiB, "
            f"wddm_ded={last.get('wddm_sys_dedicated_mib')} MiB, nvml_temp={last.get('gpu_temp_c')} C",
            flush=True,
        )

        print("[self-test] Step 3: Testing ram_hog safety floor (>= 2560 MiB) & clean release...", flush=True)
        base_ram = phys_mem_status()["avail_phys_mib"]
        target_avail = max(3072, int(base_ram - 1536))
        ram_hog = PressureChild(
            job,
            "ram_hog",
            ["--target-avail-mib", str(target_avail), "--floor-mib", str(HARD_RAM_FLOOR_MIB), "--chunk-mib", "64", "--max-alloc-mib", "4096"],
        )
        try:
            ready = ram_hog.wait_ready(timeout_s=30.0)
            print(f"[self-test]   ram_hog {ready}", flush=True)
            t_end = time.monotonic() + 2.5
            min_avail = 1e9
            while time.monotonic() < t_end:
                av = phys_mem_status()["avail_phys_mib"]
                min_avail = min(min_avail, av)
                assert av >= HARD_RAM_FLOOR_MIB, f"RAM floor breached: {av:.1f} < {HARD_RAM_FLOOR_MIB}"
                time.sleep(0.2)
        finally:
            ram_hog.stop()
        time.sleep(0.5)
        after_ram = phys_mem_status()["avail_phys_mib"]
        assert base_ram - min_avail >= 512, f"ram_hog did not visibly allocate RAM ({base_ram:.1f} -> {min_avail:.1f})"
        print(f"[self-test]   ram_hog released cleanly (min_during={min_avail:.1f} MiB, after={after_ram:.1f} MiB)", flush=True)

        print("[self-test] Step 4: Testing vram_hog safety floor (>= 1024 MiB) & clean release...", flush=True)
        nvml = NvmlReader(0)
        base_vram = float(nvml.read()["nvml_mem_free_mib"])
        vram_hog = PressureChild(job, "vram_hog", ["--target-mib", "1536", "--floor-mib", str(HARD_VRAM_FLOOR_MIB), "--chunk-mib", "128"])
        try:
            ready = vram_hog.wait_ready(timeout_s=30.0)
            print(f"[self-test]   vram_hog {ready}", flush=True)
            t_end = time.monotonic() + 2.5
            min_vram = 1e9
            while time.monotonic() < t_end:
                fv = float(nvml.read()["nvml_mem_free_mib"])
                min_vram = min(min_vram, fv)
                assert fv >= HARD_VRAM_FLOOR_MIB, f"VRAM floor breached: {fv:.1f} < {HARD_VRAM_FLOOR_MIB}"
                time.sleep(0.2)
            assert base_vram - min_vram >= 1024, f"vram_hog did not commit VRAM ({base_vram:.1f} -> {min_vram:.1f})"
        finally:
            vram_hog.stop()
        time.sleep(0.5)
        after_vram = float(nvml.read()["nvml_mem_free_mib"])
        print(
            f"[self-test]   vram_hog released cleanly (base={base_vram:.1f} MiB, min_during={min_vram:.1f} MiB, after={after_vram:.1f} MiB)",
            flush=True,
        )

    stray = check_no_stray_processes()
    assert not stray, f"Stray processes detected after self-test: {stray}"
    print("[self-test] ALL CHECKS PASSED.", flush=True)
    return 0


# --------------------------------------------------------------------------- Report Formatting
def write_markdown_report(summary: dict[str, Any], out_path: Path) -> None:
    lines = [
        f"# Windows P0 Stress Report ({summary['profile_mode']})",
        "",
        f"- **UTC**: `{summary['utc']}`",
        f"- **Model**: `{summary['model']}` (`{summary['gguf']}`)",
        f"- **Executable**: `{summary['exe']}`",
        f"- **Git HEAD**: `{summary['git_head']}`",
        "",
        "## Summary Matrix",
        "",
        "| Scenario | OK / Total | 503s | Prefill tok/s | Decode tok/s | Agg tok/s | TTFT med/max (s) | Pages Input/s (mean/max) | WDDM Ded max (MiB) | WDDM Shr delta (MiB) | WDDM Proc Shr max (MiB) | Avail RAM min (MiB) | CPU sys/proc (%) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for sc in summary["scenarios"]:
        m = sc["metrics"]
        t = sc["telemetry"]
        t_all = sc.get("telemetry_all") or t
        ttft = f"{m['ttft_s_median']}/{m['ttft_s_max']}"
        pi = f"{t['pages_input_sec']['mean']}/{t['pages_input_sec']['max']}"
        cpu = f"{t['sys_cpu_pct']['mean']}/{t['proc_cpu_pct']['mean']}"
        shr_delta = t_all["wddm_sys_shared_mib"]["delta"]
        proc_shr_max = t_all["wddm_proc_shared_mib"]["max"]
        lines.append(
            f"| {sc['scenario']} | {m['requests_ok']}/{m['requests_total']} | {m['http_503_count']} | "
            f"{m['prefill_tps_median']} | {m['decode_tps_median']} | {m['agg_throughput_tps']} | {ttft} | "
            f"{pi} | {t['wddm_sys_dedicated_mib']['max']} | {shr_delta} | {proc_shr_max} | "
            f"{t['avail_phys_mib']['min']} | {cpu} |"
        )
    lines.append("")
    for sc in summary["scenarios"]:
        lines.append(f"### {sc['scenario']}")
        if sc.get("ram_hog_ready"):
            lines.append(f"- `ram_hog`: `{sc['ram_hog_ready']}`")
            lines.append(f"- Pre-pressure decode TPS: `{sc['pre_pressure_metrics']['decode_tps_median']}` -> Under-pressure decode TPS: `{sc['under_pressure_metrics']['decode_tps_median']}`")
        if sc.get("vram_hog_ready"):
            lines.append(f"- `vram_hog`: `{sc['vram_hog_ready']}`")
        if sc.get("vram_hog_stats"):
            lines.append(f"- `vram_hog` live allocation: `{sc['vram_hog_stats']}`")
        hog_pdh = (sc.get("telemetry") or {}).get("wddm_hog_dedicated_mib")
        if hog_pdh and hog_pdh.get("max") is not None:
            lines.append(f"- `vram_hog` WDDM Dedicated during press (MiB): `min={hog_pdh['min']}, mean={hog_pdh['mean']}, max={hog_pdh['max']}`")
        if sc.get("health_poll"):
            lines.append(f"- `/health` polling: `{sc['health_poll']}`")
        if sc["metrics"].get("errors_sample"):
            lines.append(f"- Errors: `{sc['metrics']['errors_sample']}`")
        if sc.get("log_highlights"):
            lines.append("- Engine log highlights:")
            for hl in sc["log_highlights"][-8:]:
                lines.append(f"  - `{hl}`")
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- Main CLI
def main() -> int:
    ap = argparse.ArgumentParser(description="PolyStrata Windows P0 Critical-Scenario Stress Suite")
    ap.add_argument("--helper-mode", choices=["ram_hog", "vram_hog"], help=argparse.SUPPRESS)
    ap.add_argument("--target-avail-mib", type=int, default=3072)
    ap.add_argument("--target-mib", type=int, default=1792)
    ap.add_argument("--floor-mib", type=int, default=2560)
    ap.add_argument("--chunk-mib", type=int, default=64)
    ap.add_argument("--max-alloc-mib", type=int, default=14336)
    ap.add_argument("--emit-status", action="store_true", help=argparse.SUPPRESS)

    ap.add_argument("--lock-file", type=Path, default=DEFAULT_LOCK_PATH)
    ap.add_argument("--lock-tag", default="win_p0_stress")
    ap.add_argument("--lock-cmd", nargs=argparse.REMAINDER, help="Run command while holding WinGpuLock")

    ap.add_argument("--self-test-pressure", action="store_true", help="Run lock, telemetry, and bounded pressure dry-run")
    ap.add_argument("--model", choices=list(MODEL_PRESETS.keys()), default="qwen36")
    ap.add_argument("--exe", type=Path, help="Path to strata-poly.exe")
    ap.add_argument("--out", type=Path, help="Output directory for summary.json, report.md, timeseries_*.csv, and logs")
    ap.add_argument("--profile-mode", choices=["baseline", "pinned", "lock_only"], default="baseline")
    ap.add_argument(
        "--no-lock-experts",
        action="store_true",
        help="Force --lock-experts off (equivalent to --profile-mode baseline when running pinned presets)",
    )
    ap.add_argument(
        "--omit-threads",
        action="store_true",
        help="Omit hardcoded --threads from preset args so engine default_threads() runs live",
    )
    ap.add_argument(
        "--scenarios",
        default="a,b2,b4,c,d,e",
        help="Comma-separated scenario keys from a,b2,b4,c,d,d_dyn,e",
    )

    argv = sys.argv[1:]
    if "--lock-cmd" in argv:
        idx = argv.index("--lock-cmd")
        pre_args = ap.parse_args(argv[:idx])
        cmd = list(argv[idx + 1 :])
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            ap.error("--lock-cmd requires a command")
        with WinGpuLock(pre_args.lock_file, owner=pre_args.lock_tag):
            res = subprocess.run(cmd)
            return int(res.returncode)

    args = ap.parse_args(argv)

    if args.helper_mode == "ram_hog":
        return run_ram_hog_helper(args.target_avail_mib, args.floor_mib, args.chunk_mib, args.max_alloc_mib)
    if args.helper_mode == "vram_hog":
        return run_vram_hog_helper(args.target_mib, args.floor_mib, args.chunk_mib, emit_status=args.emit_status)

    job = _create_kill_on_close_job()
    try:
        if args.self_test_pressure:
            return run_self_test_pressure(args.lock_file, job)

        if not args.exe or not args.out:
            ap.error("--exe and --out are required for stress runs")
        exe = args.exe.resolve()
        if not exe.exists():
            raise FileNotFoundError(f"strata-poly.exe not found: {exe}")
        preset = dict(MODEL_PRESETS[args.model])
        if args.omit_threads:
            orig_args = list(preset["args"])
            filtered: list[str] = []
            skip_next = False
            for a in orig_args:
                if skip_next:
                    skip_next = False
                    continue
                if a == "--threads":
                    skip_next = True
                    continue
                filtered.append(a)
            preset["args"] = filtered
        effective_mode = "baseline" if (args.no_lock_experts and args.profile_mode == "pinned") else args.profile_mode
        if not preset["gguf"].exists():
            raise FileNotFoundError(f"Model GGUF not found: {preset['gguf']}")

        out_dir = args.out.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        pf = PromptFactory(preset["tokenizer"])
        selected = [s.strip() for s in args.scenarios.split(",") if s.strip()]

        try:
            git_head = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
        except Exception:
            git_head = "unknown"

        results: list[dict[str, Any]] = []
        with WinGpuLock(args.lock_file, owner=f"{args.lock_tag}:{effective_mode}"):
            for key in selected:
                print(f"[stress] === Running scenario {key} ({effective_mode}, model={args.model}, omit_threads={args.omit_threads}) ===", flush=True)
                if key == "a":
                    res = run_scenario_a(job, exe, preset, pf, out_dir, effective_mode)
                elif key == "b2":
                    res = run_scenario_b(job, exe, preset, pf, out_dir, batch_n=2)
                elif key == "b4":
                    res = run_scenario_b(job, exe, preset, pf, out_dir, batch_n=4)
                elif key == "c":
                    res = run_scenario_c(job, exe, preset, pf, out_dir, effective_mode)
                elif key == "d":
                    res = run_scenario_d(job, exe, preset, pf, out_dir)
                elif key == "d_dyn":
                    res = run_scenario_d_dyn(job, exe, preset, pf, out_dir)
                elif key == "e":
                    res = run_scenario_e(job, exe, preset, pf, out_dir, effective_mode)
                else:
                    raise ValueError(f"Unknown scenario key: {key}")
                results.append(res)
                print(
                    f"[stress] Done {res['scenario']}: ok={res['metrics']['requests_ok']}/{res['metrics']['requests_total']} "
                    f"503s={res['metrics']['http_503_count']} decode_tps={res['metrics']['decode_tps_median']} "
                    f"pages_in_max={res['telemetry']['pages_input_sec']['max']} "
                    f"wddm_shr_delta={res['telemetry_all']['wddm_sys_shared_mib']['delta']}",
                    flush=True,
                )

        summary = {
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "profile_mode": effective_mode,
            "omit_threads": bool(args.omit_threads),
            "model": args.model,
            "gguf": str(preset["gguf"]),
            "exe": str(exe),
            "git_head": git_head,
            "scenarios": results,
        }
        summary_path = out_dir / "summary.json"
        report_path = out_dir / "report.md"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        write_markdown_report(summary, report_path)

        stray = check_no_stray_processes()
        if stray:
            raise RuntimeError(f"Stray processes left running after stress suite: {stray}")
        print(f"[stress] Saved {summary_path} and {report_path}", flush=True)
        return 0
    finally:
        if job is not None:
            _K32.CloseHandle(job)


if __name__ == "__main__":
    raise SystemExit(main())
