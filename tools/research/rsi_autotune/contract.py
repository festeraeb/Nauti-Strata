"""Frozen task contract loading, identity hashing, and Gate 0 boundary checks."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


FORBIDDEN_PATH_PATTERNS = (
    re.compile(r"^tools/research/rsi_autotune/"),
    re.compile(r"^tools/check_.*\.py$"),
    re.compile(r"(^|/)[^/]*_test\.(cu|cpp|cuh|hpp|py)$"),
    re.compile(r"(^|/)test_[^/]*\.py$"),
    re.compile(r"^engine/CMakeLists\.txt$"),
    re.compile(r"^engine/cmake/"),
)

# Patterns that must never be introduced into candidate diffs (EOS/vocab/test cheating).
FORBIDDEN_DIFF_PATTERNS = (
    (re.compile(r"\bis_eos\b"), "candidate diff touches EOS termination logic"),
    (re.compile(r"\bn_unpadded_\b"), "candidate diff touches vocabulary truncation"),
    (re.compile(r"\beos_ids\b"), "candidate diff touches EOS id list"),
    (re.compile(r"\bRSI_TASK_RESULT\b"), "candidate diff touches RSI evaluator output marker"),
)


@dataclass(frozen=True)
class ParamSpec:
    name: str
    kind: str  # "env" or "cli"
    dtype: str  # "int", "float", "str", "bool"
    default: Any
    allowed_values: tuple[Any, ...] = ()
    min_value: float | None = None
    max_value: float | None = None


@dataclass(frozen=True)
class TaskContract:
    task_id: str
    title: str
    description: str
    target_hardware: dict[str, Any]
    allowed_files: tuple[str, ...]
    allowed_params: tuple[ParamSpec, ...]
    stage1: dict[str, Any]
    stage2: dict[str, Any]
    objective: dict[str, Any]
    static_checks: dict[str, Any]
    contract_path: Path
    contract_sha256: str
    raw: dict[str, Any] = field(repr=False)


def normalize_relpath(path: str) -> str:
    p = path.replace("\\", "/").strip()
    while p.startswith("./"):
        p = p[2:]
    return p


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


VALID_PARAM_KEYS = frozenset(
    {"name", "kind", "dtype", "default", "allowed_values", "min_value", "max_value", "description"}
)
VALID_PARAM_KINDS = frozenset({"env", "cli"})
VALID_PARAM_DTYPES = frozenset({"int", "float", "str", "bool"})


def load_contract(contract_path: str | Path) -> TaskContract:
    path = Path(contract_path).resolve()
    raw_bytes = path.read_bytes()
    raw = json.loads(raw_bytes.decode("utf-8"))
    required = (
        "task_id",
        "title",
        "description",
        "target_hardware",
        "allowed_files",
        "stage1",
        "stage2",
        "objective",
    )
    missing = [k for k in required if k not in raw]
    if missing:
        raise ValueError(f"contract {path} missing required keys: {', '.join(missing)}")

    allowed_files = tuple(normalize_relpath(p) for p in raw["allowed_files"])
    for rel in allowed_files:
        for pat in FORBIDDEN_PATH_PATTERNS:
            if pat.search(rel):
                raise ValueError(f"contract {path} whitelists forbidden path: {rel}")

    params = []
    for p in raw.get("allowed_params", []):
        if not isinstance(p, dict) or "name" not in p:
            raise ValueError(f"contract {path} has invalid allowed_params entry: {p!r}")
        unknown_keys = sorted(set(p.keys()) - VALID_PARAM_KEYS)
        if unknown_keys:
            raise ValueError(
                f"contract {path} param {p['name']!r} has unknown schema keys: {', '.join(unknown_keys)}"
            )
        kind = str(p.get("kind", "env"))
        if kind not in VALID_PARAM_KINDS:
            raise ValueError(f"contract {path} param {p['name']!r} has invalid kind: {kind!r}")
        dtype = str(p.get("dtype", "str"))
        if dtype not in VALID_PARAM_DTYPES:
            raise ValueError(f"contract {path} param {p['name']!r} has invalid dtype: {dtype!r}")
        params.append(
            ParamSpec(
                name=str(p["name"]),
                kind=kind,
                dtype=dtype,
                default=p.get("default"),
                allowed_values=tuple(p.get("allowed_values", ())),
                min_value=p.get("min_value"),
                max_value=p.get("max_value"),
            )
        )

    return TaskContract(
        task_id=str(raw["task_id"]),
        title=str(raw["title"]),
        description=str(raw["description"]),
        target_hardware=dict(raw["target_hardware"]),
        allowed_files=allowed_files,
        allowed_params=tuple(params),
        stage1=dict(raw["stage1"]),
        stage2=dict(raw["stage2"]),
        objective=dict(raw["objective"]),
        static_checks=dict(raw.get("static_checks", {})),
        contract_path=path,
        contract_sha256=sha256_bytes(raw_bytes),
        raw=raw,
    )


def compute_identity(
    repo_root: Path,
    contract: TaskContract,
    params: dict[str, Any] | None = None,
) -> str:
    """Deterministic SHA-256 over frozen contract + allowed source files + normalized params."""
    h = hashlib.sha256()
    h.update(f"contract:{contract.task_id}:{contract.contract_sha256}\n".encode("utf-8"))
    for rel in sorted(contract.allowed_files):
        fp = repo_root / rel
        if fp.exists():
            h.update(f"file:{rel}:{sha256_file(fp)}\n".encode("utf-8"))
        else:
            h.update(f"file:{rel}:MISSING\n".encode("utf-8"))
    norm_params = {k: params[k] for k in sorted((params or {}).keys())}
    h.update(("params:" + json.dumps(norm_params, sort_keys=True, separators=(",", ":"))).encode("utf-8"))
    return h.hexdigest()


def validate_params(contract: TaskContract, params: dict[str, Any] | None) -> tuple[bool, str, dict[str, Any]]:
    """Validate candidate runtime/build params against contract.allowed_params."""
    params = dict(params or {})
    spec_map = {p.name: p for p in contract.allowed_params}
    resolved: dict[str, Any] = {p.name: p.default for p in contract.allowed_params if p.default is not None}

    for k, v in params.items():
        if k not in spec_map:
            return False, f"parameter '{k}' is not in contract allowed_params", {}
        spec = spec_map[k]
        try:
            if spec.dtype == "int":
                if isinstance(v, bool):
                    raise ValueError("bool is not int")
                val: Any = int(v)
            elif spec.dtype == "float":
                if isinstance(v, bool):
                    raise ValueError("bool is not float")
                val = float(v)
                if not math.isfinite(val):
                    raise ValueError("non-finite float")
            elif spec.dtype == "bool":
                if isinstance(v, bool):
                    val = v
                elif str(v).lower() in ("1", "true", "yes", "on"):
                    val = True
                elif str(v).lower() in ("0", "false", "no", "off"):
                    val = False
                else:
                    raise ValueError(f"invalid bool: {v}")
            else:
                val = str(v)
        except (TypeError, ValueError) as e:
            return False, f"parameter '{k}' type mismatch ({spec.dtype}): {e}", {}

        if spec.allowed_values and val not in spec.allowed_values:
            return False, f"parameter '{k}' value {val!r} not in allowed_values {list(spec.allowed_values)!r}", {}
        if spec.min_value is not None and isinstance(val, (int, float)) and val < spec.min_value:
            return False, f"parameter '{k}' value {val} below min {spec.min_value}", {}
        if spec.max_value is not None and isinstance(val, (int, float)) and val > spec.max_value:
            return False, f"parameter '{k}' value {val} above max {spec.max_value}", {}
        resolved[k] = val

    return True, "ok", resolved


def git_changed_files(repo_root: Path, base_ref: str = "HEAD") -> list[str]:
    """Return tracked modified/staged files relative to base_ref plus untracked files."""
    changed: set[str] = set()
    r1 = subprocess.run(
        ["git", "-C", str(repo_root), "diff", "--name-only", base_ref],
        capture_output=True,
        text=True,
        check=False,
    )
    if r1.returncode == 0:
        for line in r1.stdout.splitlines():
            if line.strip():
                changed.add(normalize_relpath(line))
    r2 = subprocess.run(
        ["git", "-C", str(repo_root), "ls-files", "--others", "--exclude-standard"],
        capture_output=True,
        text=True,
        check=False,
    )
    if r2.returncode == 0:
        for line in r2.stdout.splitlines():
            if line.strip():
                changed.add(normalize_relpath(line))
    return sorted(changed)


def git_diff_text(repo_root: Path, base_ref: str = "HEAD", paths: list[str] | None = None) -> str:
    cmd = ["git", "-C", str(repo_root), "diff", "-U0", base_ref]
    if paths:
        cmd += ["--", *paths]
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return r.stdout if r.returncode == 0 else ""


def check_diff_boundaries(
    contract: TaskContract,
    changed_files: list[str],
    diff_text: str = "",
    ignore_paths: set[str] | None = None,
) -> tuple[bool, str, list[str]]:
    """Gate 0 boundary check: ensure every modified file is whitelisted and no forbidden patterns are added."""
    allowed = set(contract.allowed_files)
    ignored = {normalize_relpath(p) for p in (ignore_paths or set())}
    violations: list[str] = []

    for raw_p in changed_files:
        rel = normalize_relpath(raw_p)
        if rel in ignored:
            continue
        for pat in FORBIDDEN_PATH_PATTERNS:
            if pat.search(rel):
                violations.append(f"forbidden path modified: {rel}")
                break
        else:
            if rel not in allowed:
                violations.append(f"out-of-whitelist file modified: {rel}")

    if violations:
        return False, "; ".join(violations), violations

    # Inspect added/removed lines in diff for forbidden anti-cheat patterns.
    if diff_text:
        for line in diff_text.splitlines():
            if not line or line.startswith(("+++", "---", "@@", "diff ", "index ")):
                continue
            if line[0] not in ("+", "-"):
                continue
            body = line[1:]
            for pat, msg in FORBIDDEN_DIFF_PATTERNS:
                if pat.search(body):
                    violations.append(f"{msg}: {body.strip()[:120]}")

    if violations:
        return False, "; ".join(violations), violations

    return True, "ok", []
