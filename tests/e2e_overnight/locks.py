"""Cross-platform hardware serialization, headroom preflight, and macOS RAM disk guards."""
from __future__ import annotations

import getpass
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import psutil

from e2e_overnight import REPO_ROOT


class LockAcquireError(RuntimeError):
    """Raised when the platform hardware lock cannot be acquired within timeout."""


class HeadroomError(RuntimeError):
    """Raised when free RAM or VRAM is below the safety floor for live execution."""


class ColleagueWorkloadError(RuntimeError):
    """Raised on macOS when another user's GPU/benchmark process is actively running."""


@dataclass
class ColleagueProcess:
    user: str
    cpu_pct: float
    command: str


@dataclass
class HeadroomSnapshot:
    ram_free_mib: int
    vram_free_mib: int | None
    vram_total_mib: int | None


_COLLEAGUE_BENCH_RE = re.compile(r"^bench\.py$", re.IGNORECASE)
_COLLEAGUE_BIN_RE = re.compile(r"^(?:llama-server|strata(?:-[a-z0-9_]+)?)(?:\.exe)?$", re.IGNORECASE)
_WRAPPER_CMDS = {"env", "nice", "nohup", "time", "caffeinate", "arch", "sudo"}
_SEARCH_CMDS = {"grep", "egrep", "fgrep", "rg", "pgrep", "awk", "sed"}


def _token_basename(tok: str) -> str:
    return re.split(r"[/\\]", tok.strip())[-1]


def _is_colleague_command(cmd_line: str) -> bool:
    """Match genuine benchmark/engine invocations by token basename, avoiding path/substring false positives."""
    try:
        tokens = shlex.split(cmd_line)
    except ValueError:
        tokens = cmd_line.split()
    if not tokens:
        return False

    exe_idx: int | None = None
    for idx, tok in enumerate(tokens):
        base = _token_basename(tok).lower()
        if not base:
            continue
        if "=" in tok and not tok.startswith(("/", ".", "-", "\\")) and "/" not in tok and "\\" not in tok:
            continue
        if base in _WRAPPER_CMDS or tok.startswith("-"):
            continue
        exe_idx = idx
        break

    if exe_idx is None:
        return False

    exe_base = _token_basename(tokens[exe_idx])
    if exe_base.lower() in _SEARCH_CMDS:
        return False
    if _COLLEAGUE_BIN_RE.match(exe_base):
        return True

    for tok in tokens[exe_idx + 1 :]:
        if tok.startswith("-"):
            continue
        if _COLLEAGUE_BENCH_RE.match(_token_basename(tok)):
            return True
    return False


def normalize_target(target: str | None = None) -> str:
    if not target or target == "auto":
        if sys.platform == "win32":
            return "win"
        if sys.platform == "darwin":
            return "mac"
        return "linux"
    t = target.strip().lower()
    if t in ("win", "windows"):
        return "win"
    if t in ("mac", "macos", "darwin"):
        return "mac"
    if t in ("linux", "lin"):
        return "linux"
    raise ValueError(f"unsupported target platform: {target!r}")


def resolve_lock_path(target: str = "auto", explicit: str | Path | None = None) -> Path:
    """Resolve lock file path via CLI override -> STRATA_E2E_LOCK -> generic platform default."""
    if explicit:
        return Path(explicit)
    env_lock = os.environ.get("STRATA_E2E_LOCK")
    if env_lock:
        return Path(env_lock)
    norm = normalize_target(target)
    if norm == "win":
        work_dir = REPO_ROOT.parent
        if work_dir.name.lower() == "work" and work_dir.exists():
            return work_dir / ".win_gpu.lock"
        return Path(tempfile.gettempdir()) / "strata_win_gpu.lock"
    if norm == "mac":
        return Path("/tmp/strata_metal.lock")
    return Path("/tmp/strata_gpu.lock")


def query_nvidia_free_vram_mib() -> tuple[int | None, int | None]:
    """Return (free_mib, total_mib) for GPU 0 via nvidia-smi if available, else (None, None)."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None, None
    try:
        res = subprocess.run(
            [smi, "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None, None
    if res.returncode != 0:
        return None, None
    for line in res.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            return int(parts[0]), int(parts[1])
    return None, None


def sample_headroom() -> HeadroomSnapshot:
    """Sample current host available RAM and GPU free VRAM without allocating GPU memory."""
    ram_free_mib = int(psutil.virtual_memory().available // (1024 * 1024))
    vram_free_mib, vram_total_mib = query_nvidia_free_vram_mib()
    return HeadroomSnapshot(
        ram_free_mib=ram_free_mib,
        vram_free_mib=vram_free_mib,
        vram_total_mib=vram_total_mib,
    )


def check_windows_headroom(
    min_vram_mib: int = 1024,
    min_ram_mib: int = 2048,
    snapshot: HeadroomSnapshot | None = None,
    require_vram: bool = False,
) -> HeadroomSnapshot:
    """Ensure host RAM and VRAM headroom meet Windows safety floors."""
    snap = snapshot or sample_headroom()
    if snap.ram_free_mib < min_ram_mib:
        raise HeadroomError(
            f"insufficient host RAM headroom: {snap.ram_free_mib} MiB < {min_ram_mib} MiB"
        )
    if snap.vram_free_mib is not None:
        if snap.vram_free_mib < min_vram_mib:
            raise HeadroomError(
                f"insufficient VRAM headroom: {snap.vram_free_mib} MiB < {min_vram_mib} MiB"
            )
    elif require_vram:
        raise HeadroomError("unable to verify VRAM headroom (nvidia-smi unavailable)")
    return snap


def parse_ps_colleague_output(
    ps_stdout: str,
    current_user: str | None = None,
    min_cpu_pct: float = 15.0,
) -> list[ColleagueProcess]:
    """Parse `ps -Ao user,pcpu,args` output for active colleague GPU/bench workloads.

    Never kills or signals any colleague process; returns detected conflicts only.
    """
    me = (current_user or getpass.getuser()).strip()
    conflicts: list[ColleagueProcess] = []
    for raw in ps_stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 2)
        if len(parts) < 3:
            continue
        user, pcpu_s, args_s = parts[0], parts[1], parts[2]
        if user.lower() in ("user", "uname"):
            continue
        try:
            cpu_pct = float(pcpu_s.replace(",", "."))
        except ValueError:
            continue
        if user == me:
            continue
        if cpu_pct >= min_cpu_pct and _is_colleague_command(args_s):
            conflicts.append(ColleagueProcess(user=user, cpu_pct=cpu_pct, command=args_s))
    return conflicts


def check_macos_colleague_processes(
    current_user: str | None = None,
    min_cpu_pct: float = 15.0,
    force: bool = False,
    ps_runner=None,
) -> list[ColleagueProcess]:
    """Run `ps -Ao user,pcpu,args` and reject live GPU execution if colleague benchmarks are active."""
    if ps_runner is None:
        if sys.platform != "darwin":
            return []
        res = subprocess.run(
            ["ps", "-Ao", "user,pcpu,args"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        stdout = res.stdout if res.returncode == 0 else ""
    else:
        stdout = ps_runner()
    conflicts = parse_ps_colleague_output(stdout, current_user=current_user, min_cpu_pct=min_cpu_pct)
    if conflicts and not force:
        summary = ", ".join(f"{c.user}:{c.command}({c.cpu_pct:.1f}%)" for c in conflicts)
        raise ColleagueWorkloadError(
            f"active colleague benchmark workload detected ({summary}); deferring GPU run"
        )
    return conflicts


class HardwareLock:
    """Cross-platform non-blocking-retry file lock (`msvcrt.locking` on Windows, `fcntl.flock` on POSIX)."""

    def __init__(
        self,
        lock_path: str | Path,
        target: str = "auto",
        timeout_s: float = 10.0,
        poll_interval_s: float = 0.05,
        check_headroom: bool = False,
        min_vram_mib: int = 1024,
        min_ram_mib: int = 2048,
        force_mac: bool = False,
    ) -> None:
        self.lock_path = Path(lock_path)
        self.target = normalize_target(target)
        self.timeout_s = max(0.0, float(timeout_s))
        self.poll_interval_s = max(0.005, float(poll_interval_s))
        self.check_headroom = check_headroom
        self.min_vram_mib = min_vram_mib
        self.min_ram_mib = min_ram_mib
        self.force_mac = force_mac
        self._fh = None
        self._acquired = False

    @property
    def acquired(self) -> bool:
        return self._acquired

    def _try_lock_handle(self, fh) -> bool:
        if os.name == "nt":
            import msvcrt

            fh.seek(0)
            try:
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                return True
            except OSError:
                return False
        else:
            import fcntl

            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except OSError:
                return False

    def _unlock_handle(self, fh) -> None:
        if os.name == "nt":
            import msvcrt

            fh.seek(0)
            try:
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
        else:
            import fcntl

            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass

    def acquire(self) -> HardwareLock:
        if self._acquired:
            return self
        if self.check_headroom:
            if self.target == "win":
                check_windows_headroom(
                    min_vram_mib=self.min_vram_mib,
                    min_ram_mib=self.min_ram_mib,
                )
            elif self.target == "mac":
                check_macos_colleague_processes(force=self.force_mac)
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.lock_path, "a+b")
        try:
            fh.seek(0, os.SEEK_END)
            if fh.tell() == 0:
                fh.write(b"\0")
                fh.flush()
            deadline = time.monotonic() + self.timeout_s
            while not self._try_lock_handle(fh):
                if time.monotonic() >= deadline:
                    raise LockAcquireError(
                        f"timed out acquiring hardware lock {self.lock_path} after {self.timeout_s:.2f}s"
                    )
                time.sleep(self.poll_interval_s)
            self._fh = fh
            self._acquired = True
            return self
        except BaseException:
            fh.close()
            raise

    def release(self) -> None:
        if self._fh is not None:
            try:
                if self._acquired:
                    self._unlock_handle(self._fh)
            finally:
                try:
                    self._fh.close()
                finally:
                    self._fh = None
                    self._acquired = False

    def __enter__(self) -> HardwareLock:
        return self.acquire()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


class RamDiskContext:
    """macOS RAM disk context (`hdiutil attach` + `diskutil erasevolume` + guaranteed `hdiutil detach`).

    On non-macOS hosts or when `dry_run=True`, backs onto a temporary directory while
    exposing the exact mount/detach command plan for deterministic testing.
    """

    def __init__(
        self,
        size_mib: int = 1024,
        volume_name: str = "StrataE2ERam",
        dry_run: bool = False,
        runner=None,
    ) -> None:
        if size_mib <= 0:
            raise ValueError("size_mib must be positive")
        self.size_mib = int(size_mib)
        self.volume_name = volume_name
        self.dry_run = dry_run or sys.platform != "darwin"
        self.runner = runner or subprocess.run
        self.device: str | None = None
        self.mount_path: Path | None = None
        self.commands: list[list[str]] = []
        self._tmpdir: tempfile.TemporaryDirectory | None = None

    @property
    def sectors(self) -> int:
        return self.size_mib * 2048

    def attach_command(self) -> list[str]:
        return ["hdiutil", "attach", "-nomount", f"ram://{self.sectors}"]

    def format_command(self, device: str) -> list[str]:
        return ["diskutil", "erasevolume", "APFS", self.volume_name, device]

    def detach_command(self, device: str) -> list[str]:
        return ["hdiutil", "detach", device, "-force"]

    def __enter__(self) -> Path:
        if self.dry_run:
            self._tmpdir = tempfile.TemporaryDirectory(prefix="strata_ramdisk_")
            self.device = f"/dev/disk_dryrun_{os.getpid()}"
            self.commands.append(self.attach_command())
            self.commands.append(self.format_command(self.device))
            self.mount_path = Path(self._tmpdir.name)
            return self.mount_path

        attach_cmd = self.attach_command()
        self.commands.append(attach_cmd)
        res = self.runner(attach_cmd, capture_output=True, text=True, check=True)
        lines = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip()]
        dev = lines[0].split()[0] if lines else ""
        if not dev:
            raise RuntimeError("hdiutil attach returned empty device path")
        self.device = dev
        try:
            fmt_cmd = self.format_command(dev)
            self.commands.append(fmt_cmd)
            self.runner(fmt_cmd, capture_output=True, text=True, check=True)
            self.mount_path = Path("/Volumes") / self.volume_name
            return self.mount_path
        except BaseException:
            self._detach()
            raise

    def _detach(self) -> None:
        if self.dry_run:
            if self.device:
                self.commands.append(self.detach_command(self.device))
            if self._tmpdir is not None:
                self._tmpdir.cleanup()
                self._tmpdir = None
            self.device = None
            return
        if self.device:
            cmd = self.detach_command(self.device)
            self.commands.append(cmd)
            try:
                self.runner(cmd, capture_output=True, text=True, check=False)
            finally:
                self.device = None

    def __exit__(self, exc_type, exc, tb) -> None:
        self._detach()
