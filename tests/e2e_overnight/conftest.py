"""Pytest configuration, CLI hooks, markers, and shared fixtures for `tests/e2e_overnight`."""
from __future__ import annotations

import contextlib
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parents[1])
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from e2e_overnight import FEATURES, REPO_ROOT
from e2e_overnight.harnesses import (
    FAKE_ENGINE_SCRIPT,
    FAKE_VISION_SCRIPT,
    ensure_terminal_paths,
    probe_binary_capabilities,
    run_cli_probe,
    start_fake_server,
    start_mock_server,
)
from e2e_overnight.locks import HardwareLock, normalize_target, resolve_lock_path

ensure_terminal_paths()


@dataclass
class E2EConfig:
    mode: str
    target: str
    features: set[str]
    engine_bin: Path | None
    vision_bin: Path | None
    logits_dump_bin: Path | None
    model_path: Path | None
    mmproj_path: Path | None
    draft_model_path: Path | None
    lock_path: Path
    build_dir: Path | None
    force_mac: bool

    @property
    def is_live(self) -> bool:
        return self.mode in ("live", "all")

    def require_live_engine(self) -> Path:
        if not self.engine_bin or not self.engine_bin.exists():
            pytest.fail("--e2e-mode live requires an existing --engine-bin / STRATA_E2E_ENGINE_BIN")
        return self.engine_bin

    def require_live_vision(self) -> Path:
        if not self.vision_bin or not self.vision_bin.exists():
            pytest.fail("--e2e-mode live requires an existing --vision-bin / STRATA_E2E_VISION_BIN")
        return self.vision_bin

    def require_live_logits_dump(self) -> Path:
        if not self.logits_dump_bin or not self.logits_dump_bin.exists():
            pytest.fail("--e2e-mode live requires an existing --logits-dump-bin / STRATA_E2E_LOGITS_DUMP_BIN")
        return self.logits_dump_bin

    def probe_live_flags(self) -> set[str]:
        if not self.engine_bin or not self.engine_bin.exists():
            return set()
        return probe_binary_capabilities(self.engine_bin).get("flags", set())


def pytest_addoption(parser: pytest.Parser) -> None:
    grp = parser.getgroup("e2e_overnight")
    grp.addoption("--e2e-mode", default=os.environ.get("STRATA_E2E_MODE", "offline"),
                  choices=("offline", "live", "all"), help="Execution mode (offline|live|all)")
    grp.addoption("--e2e-target", default=os.environ.get("STRATA_E2E_TARGET", "auto"),
                  choices=("auto", "win", "linux", "mac"), help="Target platform")
    grp.addoption("--e2e-feature", default=os.environ.get("STRATA_E2E_FEATURE", ""),
                  help="Comma-separated feature IDs to run (e.g. F1,F4)")
    grp.addoption("--engine-bin", default=os.environ.get("STRATA_E2E_ENGINE_BIN", ""),
                  help="Path to strata-poly executable for live tests")
    grp.addoption("--vision-bin", default=os.environ.get("STRATA_E2E_VISION_BIN", ""),
                  help="Path to strata-vision executable for live tests")
    grp.addoption("--logits-dump-bin", default=os.environ.get("STRATA_E2E_LOGITS_DUMP_BIN", ""),
                  help="Path to poly_logits_dump executable for live tests")
    grp.addoption("--model-path", default=os.environ.get("STRATA_E2E_MODEL_PATH", ""),
                  help="Path to GGUF model for live tests")
    grp.addoption("--mmproj-path", default=os.environ.get("STRATA_E2E_MMPROJ_PATH", ""),
                  help="Path to mmproj GGUF for live vision tests")
    grp.addoption("--draft-model-path", default=os.environ.get("STRATA_E2E_DRAFT_MODEL_PATH", ""),
                  help="Path to draft model for live specdec tests")
    grp.addoption("--lock-path", default=os.environ.get("STRATA_E2E_LOCK", ""),
                  help="Explicit hardware serialization lock file path")
    grp.addoption("--build-dir", default=os.environ.get("STRATA_E2E_BUILD_DIR", ""),
                  help="CMake/CTest build directory for live C++ tests")
    grp.addoption("--force-mac", action="store_true",
                  default=os.environ.get("STRATA_E2E_FORCE_MAC", "") == "1",
                  help="Bypass macOS colleague workload check")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "tier(n): E2E test tier (1, 2, 3, or 4)")
    config.addinivalue_line("markers", "feature(*ids): Covered feature IDs (F1..F18)")
    config.addinivalue_line("markers", "target_platform(name): Target platform (win|linux|mac|all)")
    config.addinivalue_line("markers", "live_only: Requires live hardware execution")


def _parse_feature_filter(raw: str) -> set[str]:
    if not raw.strip():
        return set(FEATURES)
    parts = {p.strip().upper() for p in raw.split(",") if p.strip()}
    unknown = parts - set(FEATURES)
    if unknown:
        raise pytest.UsageError(f"unknown --e2e-feature values: {sorted(unknown)}")
    return parts


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    wanted = _parse_feature_filter(config.getoption("--e2e-feature"))
    if wanted == set(FEATURES):
        return
    kept: list[pytest.Item] = []
    deselected: list[pytest.Item] = []
    for item in items:
        item_feats: set[str] = set()
        for mark in item.iter_markers("feature"):
            for arg in mark.args:
                item_feats.add(str(arg).upper())
        if not item_feats or (item_feats & wanted):
            kept.append(item)
        else:
            deselected.append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = kept


def _opt_path(val: str) -> Path | None:
    return Path(val) if val and val.strip() else None


@pytest.fixture(scope="session")
def e2e_config(request: pytest.FixtureRequest) -> E2EConfig:
    target = normalize_target(request.config.getoption("--e2e-target"))
    lock_explicit = request.config.getoption("--lock-path") or None
    return E2EConfig(
        mode=request.config.getoption("--e2e-mode"),
        target=target,
        features=_parse_feature_filter(request.config.getoption("--e2e-feature")),
        engine_bin=_opt_path(request.config.getoption("--engine-bin")),
        vision_bin=_opt_path(request.config.getoption("--vision-bin")),
        logits_dump_bin=_opt_path(request.config.getoption("--logits-dump-bin")),
        model_path=_opt_path(request.config.getoption("--model-path")),
        mmproj_path=_opt_path(request.config.getoption("--mmproj-path")),
        draft_model_path=_opt_path(request.config.getoption("--draft-model-path")),
        lock_path=resolve_lock_path(target, lock_explicit),
        build_dir=_opt_path(request.config.getoption("--build-dir")),
        force_mac=bool(request.config.getoption("--force-mac")),
    )


@pytest.fixture(scope="session")
def e2e_lock(e2e_config: E2EConfig):
    """Acquire hardware lock only in live/all mode; no-op in offline mode."""
    if not e2e_config.is_live:
        yield None
        return
    lock = HardwareLock(
        lock_path=e2e_config.lock_path,
        target=e2e_config.target,
        timeout_s=30.0,
        check_headroom=True,
        force_mac=e2e_config.force_mac,
    )
    with lock:
        yield lock


@pytest.fixture
def tmp_workspace():
    with tempfile.TemporaryDirectory(prefix="strata_e2e_ws_") as td:
        yield Path(td)


@pytest.fixture
def mock_server_factory():
    return start_mock_server


@pytest.fixture
def fake_server_factory():
    return start_fake_server


@pytest.fixture
def run_engine_cli(e2e_config: E2EConfig, tmp_workspace: Path):
    """Execute engine CLI probes against real binary (live) or protocol-faithful fake binary (offline)."""
    script = tmp_workspace / "fake_strata_cli.py"
    script.write_text(FAKE_ENGINE_SCRIPT, encoding="utf-8")

    def _run(cli_args: list[str], env: dict[str, str] | None = None, force_fake: bool = False):
        if e2e_config.is_live and not force_fake and e2e_config.engine_bin and e2e_config.engine_bin.exists():
            return run_cli_probe(e2e_config.engine_bin, cli_args, env=env)
        merged = dict(os.environ)
        if env:
            merged.update(env)
        return run_cli_probe(sys.executable, [str(script), *cli_args], env=merged)

    return _run


@pytest.fixture
def run_vision_cli(e2e_config: E2EConfig, tmp_workspace: Path):
    """Execute vision reader process against real binary (live) or protocol-faithful fake binary (offline)."""
    script = tmp_workspace / "fake_vision_cli.py"
    script.write_text(FAKE_VISION_SCRIPT, encoding="utf-8")

    def _spawn_cmd(extra_args: list[str]) -> list[str]:
        if e2e_config.is_live and e2e_config.vision_bin and e2e_config.vision_bin.exists():
            return [str(e2e_config.vision_bin), *extra_args]
        return [sys.executable, str(script), *extra_args]

    return _spawn_cmd
