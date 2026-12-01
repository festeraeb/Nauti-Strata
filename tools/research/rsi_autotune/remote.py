"""Execution backends (local shell or remote SSH host) for PolyStrata RSI autotune."""
from __future__ import annotations

import os
import shlex
import subprocess
import tarfile
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


@dataclass
class CmdResult:
    returncode: int
    stdout: str
    stderr: str
    elapsed_ms: float | None = None


class Executor:
    """Runs commands and syncs candidate source files to the target build tree."""

    def run(
        self,
        cmd: str,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: int | None = None,
    ) -> CmdResult:
        raise NotImplementedError

    def sync_files(self, local_repo: Path, rel_paths: list[str], target_repo: str) -> None:
        raise NotImplementedError

    def copy_file(self, src: str, dst: str) -> CmdResult:
        return self.run(f"cp -f {shlex.quote(src)} {shlex.quote(dst)}")


class LocalExecutor(Executor):
    def run(
        self,
        cmd: str,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: int | None = None,
    ) -> CmdResult:
        merged = os.environ.copy()
        if env:
            merged.update({str(k): str(v) for k, v in env.items()})
        t0 = time.monotonic()
        p = subprocess.run(
            cmd,
            shell=True,
            cwd=cwd,
            env=merged,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        return CmdResult(p.returncode, p.stdout, p.stderr, elapsed_ms=elapsed_ms)

    def sync_files(self, local_repo: Path, rel_paths: list[str], target_repo: str) -> None:
        dst_root = Path(target_repo).resolve()
        src_root = local_repo.resolve()
        if dst_root == src_root:
            return
        for rel in rel_paths:
            src = src_root / rel
            dst = dst_root / rel
            if src.exists():
                data = src.read_bytes()
                if dst.exists() and dst.read_bytes() == data:
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(data)


class SshExecutor(Executor):
    """Drives a remote Linux GPU node over SSH with incremental tarball file sync."""

    def __init__(self, host: str, cuda_bin: str = "/usr/local/cuda/bin"):
        self.host = host
        self.cuda_bin = cuda_bin

    def run(
        self,
        cmd: str,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: int | None = None,
    ) -> CmdResult:
        lines = [
            "set -o pipefail",
            f'export PATH="{self.cuda_bin}:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:$PATH"',
        ]
        if env:
            for k, v in env.items():
                lines.append(f"export {k}={shlex.quote(str(v))}")
        if cwd:
            lines.append(f"cd {shlex.quote(cwd)}")
        lines.append(cmd)
        script = "\n".join(lines) + "\n"
        t0 = time.monotonic()
        p = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ControlMaster=no", self.host, "bash", "-s"],
            input=script.encode("utf-8"),
            capture_output=True,
            timeout=timeout,
        )
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        return CmdResult(
            p.returncode,
            p.stdout.decode("utf-8", "replace"),
            p.stderr.decode("utf-8", "replace"),
            elapsed_ms=elapsed_ms,
        )

    def sync_files(self, local_repo: Path, rel_paths: list[str], target_repo: str) -> None:
        existing = [rel for rel in rel_paths if (local_repo / rel).exists()]
        if not existing:
            return
        with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
            tar_path = Path(tmp.name)
        try:
            with tarfile.open(tar_path, "w:gz") as tf:
                for rel in existing:
                    tf.add(local_repo / rel, arcname=rel)
            data = tar_path.read_bytes()
            # Copy only files whose content changed (using cp -f so remote mtime is
            # bumped to current remote wall clock; prevents stale-mtime rollbacks or
            # host clock skew from causing ninja to skip recompiling reverted files).
            copy_cmds = []
            for rel in existing:
                q_rel = shlex.quote(rel)
                copy_cmds.append(
                    f'if [ ! -f "$tgt/"{q_rel} ] || ! cmp -s "$stage/"{q_rel} "$tgt/"{q_rel}; then '
                    f'mkdir -p "$(dirname "$tgt/"{q_rel})" && cp -f "$stage/"{q_rel} "$tgt/"{q_rel}; fi'
                )
            remote_cmd = (
                f'tgt={shlex.quote(target_repo)}; mkdir -p "$tgt"; '
                'stage=$(mktemp -d); trap \'rm -rf "$stage"\' EXIT; '
                'tar -xzf - -C "$stage" && '
                + " && ".join(copy_cmds)
            )
            p = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ControlMaster=no", self.host, remote_cmd],
                input=data,
                capture_output=True,
                check=False,
            )
            if p.returncode != 0:
                raise RuntimeError(f"remote sync failed ({p.returncode}): {p.stderr.decode('utf-8', 'replace')}")
        finally:
            try:
                tar_path.unlink(missing_ok=True)
            except OSError:
                pass
