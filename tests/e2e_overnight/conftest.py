"""Pytest configuration, CLI hooks, markers, and shared fixtures for `tests/e2e_overnight`."""
from __future__ import annotations

import functools
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parents[1])
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from e2e_overnight import FEATURES
from e2e_overnight.harnesses import (
    FAKE_ENGINE_SCRIPT,
    FAKE_VISION_SCRIPT,
    _translate_offline_engine_args,
    ensure_terminal_paths,
    probe_binary_capabilities,
    run_cli_probe,
    start_e2e_server,
    start_fake_server,
    start_mock_server,
    translate_live_cli_args,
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
    kld_bench_path: Path | None = None
    tokenizer_dir: Path | None = None
    vision_box_json: Path | None = None
    bench_machine_cfg: Path | None = None

    @property
    def is_live(self) -> bool:
        return self.mode == "live"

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

    def require_live_model(self) -> Path:
        if not self.model_path or not self.model_path.exists():
            pytest.fail("--e2e-mode live requires an existing --model-path / STRATA_E2E_MODEL_PATH")
        return self.model_path

    def require_live_mmproj(self) -> Path:
        if not self.mmproj_path or not self.mmproj_path.exists():
            pytest.fail("--e2e-mode live requires an existing --mmproj-path / STRATA_E2E_MMPROJ_PATH")
        return self.mmproj_path

    def require_live_draft_model(self, allow_dspark: bool = False, require_dflash2: bool = True) -> Path:
        if not self.draft_model_path or not self.draft_model_path.exists():
            pytest.fail("--e2e-mode live requires an existing --draft-model-path / STRATA_E2E_DRAFT_MODEL_PATH")
        if self.draft_model_path.stat().st_size < 1024 * 1024:
            pytest.fail(
                f"--draft-model-path {self.draft_model_path} is too small "
                f"({self.draft_model_path.stat().st_size} bytes < 1 MiB); dummy stubs are forbidden in live mode"
            )
        lname = self.draft_model_path.name.lower()
        if not allow_dspark and "dspark" in lname:
            pytest.fail(
                f"obsolete dspark draft model ({self.draft_model_path.name}) rejected; "
                "use Inkling-2-Mini-DFlash2-mix.safetensors for primary F10 tests"
            )
        if require_dflash2 and (
            self.draft_model_path.suffix.lower() != ".safetensors"
            or "dflash2" not in lname
            or lname.startswith("mtp-")
        ):
            pytest.fail(
                f"DFlash2 tests require a *DFlash2*.safetensors draft model, got {self.draft_model_path.name!r}"
            )
        return self.draft_model_path

    def require_kld_bench(self) -> Path:
        from e2e_overnight.harnesses import resolve_kld_bench_path

        resolved = resolve_kld_bench_path(self.kld_bench_path)
        if resolved is None or not resolved.is_file():
            pytest.fail(
                f"F6/KLD tests require terminal/tools/kld_bench.py "
                f"(--kld-bench-path / STRATA_E2E_KLD_BENCH_PATH; mode={self.mode}, explicit={self.kld_bench_path})"
            )
        return resolved

    def require_live_build_dir(self) -> Path:
        if not self.build_dir or not self.build_dir.exists():
            pytest.fail("--e2e-mode live requires an existing --build-dir / STRATA_E2E_BUILD_DIR")
        return self.build_dir

    def probe_live_flags(self) -> set[str]:
        if not self.engine_bin or not self.engine_bin.exists():
            return set()
        return probe_binary_capabilities(self.engine_bin).get("flags", set())


def pytest_addoption(parser: pytest.Parser) -> None:
    grp = parser.getgroup("e2e_overnight")
    grp.addoption("--e2e-mode", default=os.environ.get("STRATA_E2E_MODE", "offline"),
                  choices=("offline", "live"),
                  help="Execution mode (offline|live; use run_e2e.py --mode all for sequential execution)")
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
    grp.addoption("--kld-bench-path", default=os.environ.get("STRATA_E2E_KLD_BENCH_PATH", ""),
                  help="Path to terminal/tools/kld_bench.py for live KLD/STPK tests")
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
    grp.addoption("--tokenizer-dir", default=os.environ.get("STRATA_E2E_TOKENIZER_DIR", ""),
                  help="Optional extracted tokenizer directory for live server tests")
    grp.addoption("--vision-box-json", default=os.environ.get("STRATA_E2E_VISION_BOX", ""),
                  help="Optional answers_gate.py box JSON config for live vision gating")
    grp.addoption("--bench-machine-cfg", default=os.environ.get("STRATA_E2E_BENCH_CFG", ""),
                  help="Optional bench_vs_llama.py machine JSON config")
    grp.addoption("--force-mac", action="store_true",
                  default=os.environ.get("STRATA_E2E_FORCE_MAC", "") == "1",
                  help="Bypass macOS colleague workload check")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "tier(n): E2E test tier (1, 2, 3, or 4)")
    config.addinivalue_line("markers", "feature(*ids): Covered feature IDs (F1..F18)")
    config.addinivalue_line("markers", "target_platform(name): Target platform (win|linux|mac|all)")
    config.addinivalue_line("markers", "live_only: Requires live hardware execution")
    config.addinivalue_line("markers", "offline_only: Requires offline fake/mock fault injection (deselected in live mode)")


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
    mode = config.getoption("--e2e-mode")
    target = normalize_target(config.getoption("--e2e-target"))
    kept: list[pytest.Item] = []
    deselected: list[pytest.Item] = []
    for item in items:
        item_feats: set[str] = set()
        for mark in item.iter_markers("feature"):
            for arg in mark.args:
                item_feats.add(str(arg).upper())
        if wanted != set(FEATURES) and item_feats and not (item_feats & wanted):
            deselected.append(item)
            continue
        if mode == "live":
            if item.get_closest_marker("offline_only") is not None:
                deselected.append(item)
                continue
            plat_marks = list(item.iter_markers("target_platform"))
            if plat_marks:
                allowed = {str(a).lower() for m in plat_marks for a in m.args}
                if "all" not in allowed and target not in allowed:
                    deselected.append(item)
                    continue
        kept.append(item)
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
        kld_bench_path=_opt_path(request.config.getoption("--kld-bench-path")),
        tokenizer_dir=_opt_path(request.config.getoption("--tokenizer-dir")),
        vision_box_json=_opt_path(request.config.getoption("--vision-box-json")),
        bench_machine_cfg=_opt_path(request.config.getoption("--bench-machine-cfg")),
    )


@pytest.fixture(scope="session", autouse=True)
def e2e_lock(e2e_config: E2EConfig):
    """Acquire hardware lock automatically in live mode, cooperating with `run_e2e.py` owner handoff."""
    if not e2e_config.is_live:
        yield None
        return
    expected_owner = f"{os.getpid()}:{e2e_config.lock_path.resolve()}"
    if os.environ.get("STRATA_E2E_LOCK_OWNER") == expected_owner:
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
        prev_owner = os.environ.get("STRATA_E2E_LOCK_OWNER")
        os.environ["STRATA_E2E_LOCK_OWNER"] = expected_owner
        try:
            yield lock
        finally:
            if prev_owner is None:
                os.environ.pop("STRATA_E2E_LOCK_OWNER", None)
            else:
                os.environ["STRATA_E2E_LOCK_OWNER"] = prev_owner


@pytest.fixture
def tmp_workspace():
    with tempfile.TemporaryDirectory(prefix="strata_e2e_ws_") as td:
        yield Path(td)


@pytest.fixture
def mock_server_factory():
    return start_mock_server


@pytest.fixture
def e2e_server_factory(e2e_config: E2EConfig):
    """Mode-aware server factory: launches real `strata-poly` in `--mode live`, fake subprocess in `--mode offline`."""
    return functools.partial(start_e2e_server, e2e_config)


@pytest.fixture
def server_factory(e2e_server_factory):
    return e2e_server_factory


@pytest.fixture
def fake_server_factory(e2e_config: E2EConfig):
    """Strict offline-only fault-injection server factory; fails immediately if invoked in live mode."""
    def _start(*args, **kwargs):
        if e2e_config.is_live:
            pytest.fail("fake_server_factory is forbidden in --e2e-mode live")
        return start_fake_server(*args, **kwargs)
    return _start


@pytest.fixture
def run_engine_cli(e2e_config: E2EConfig, tmp_workspace: Path):
    """Execute engine CLI probes against real binary (live) or protocol-faithful fake binary (offline)."""
    script = tmp_workspace / "fake_strata_cli.py"
    script.write_text(FAKE_ENGINE_SCRIPT, encoding="utf-8")
    fake_model = tmp_workspace / "fake_model.gguf"
    fake_model.write_bytes(b"GGUF")

    def _run(cli_args: list[str], env: dict[str, str] | None = None, inject_model: bool = True):
        args = list(cli_args)
        if e2e_config.is_live:
            exe = e2e_config.require_live_engine()
            wants_help = "--help" in args or "-h" in args
            if wants_help:
                return run_cli_probe(exe, args, env=env, timeout=120.0)
            model_for_cli = (
                e2e_config.require_live_model()
                if (inject_model and "--model" not in args)
                else None
            )
            live_args, live_env = translate_live_cli_args(
                args,
                model_path=model_for_cli,
                draft_model_path=e2e_config.draft_model_path,
                cap_flags=e2e_config.probe_live_flags(),
                pin_dir=tmp_workspace / "cli_pins",
                env_overrides=env,
                preserve_explicit_model=True,
            )
            return run_cli_probe(exe, live_args, env=live_env, timeout=120.0)
        off_args, off_env = _translate_offline_engine_args(args, env_overrides=env)
        if inject_model and "--model" not in off_args and "--help" not in off_args and "-h" not in off_args:
            off_args = ["--model", str(fake_model), *off_args]
        return run_cli_probe(sys.executable, [str(script), *off_args], env=off_env)

    return _run


@pytest.fixture
def run_vision_cli(e2e_config: E2EConfig, tmp_workspace: Path):
    """Execute vision reader process against real binary (live) or protocol-faithful fake binary (offline)."""
    script = tmp_workspace / "fake_vision_cli.py"
    script.write_text(FAKE_VISION_SCRIPT, encoding="utf-8")

    def _spawn_cmd(extra_args: list[str], inject_paths: bool = True) -> list[str]:
        if e2e_config.is_live:
            exe = e2e_config.require_live_vision()
            args = list(extra_args)
            if inject_paths:
                cleaned: list[str] = []
                skip_next = False
                for i, tok in enumerate(args):
                    if skip_next:
                        skip_next = False
                        continue
                    if tok in ("--mmproj", "--model") and i + 1 < len(args):
                        skip_next = True
                        continue
                    cleaned.append(tok)
                args = [
                    "--mmproj", str(e2e_config.require_live_mmproj()),
                    "--model", str(e2e_config.require_live_model()),
                    *cleaned,
                ]
            return [str(exe), *args]
        return [sys.executable, str(script), *extra_args]

    return _spawn_cmd
