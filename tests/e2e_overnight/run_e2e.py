#!/usr/bin/env python3
"""Unified CLI runner for the 4-Tier PolyStrata Overnight E2E Test Suite."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest

SUITE_DIR = Path(__file__).resolve().parent
TESTS_DIR = SUITE_DIR.parent
REPO_ROOT = SUITE_DIR.parents[1]
for _p in (str(TESTS_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from e2e_overnight import SUITE_VERSION  # noqa: E402
from e2e_overnight.locks import HardwareLock, normalize_target, resolve_lock_path  # noqa: E402


TIER_FILES: dict[str, str] = {
    "1": "test_tier1_happy.py",
    "2": "test_tier2_boundary.py",
    "3": "test_tier3_pairwise.py",
    "4": "test_tier4_scenarios.py",
}


class _ResultCollector:
    """In-process pytest plugin capturing exact per-test outcomes without external plugins."""

    def __init__(self) -> None:
        self.outcomes: dict[str, str] = {}
        self.durations: dict[str, float] = {}
        self.messages: dict[str, str] = {}

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        nodeid = report.nodeid
        self.durations[nodeid] = self.durations.get(nodeid, 0.0) + float(getattr(report, "duration", 0.0))
        if report.when == "setup":
            if report.failed:
                self.outcomes[nodeid] = "error"
                self.messages[nodeid] = str(report.longrepr)
            elif report.skipped:
                self.outcomes[nodeid] = "skipped"
                self.messages[nodeid] = str(report.longrepr)
        elif report.when == "call":
            if report.failed:
                self.outcomes[nodeid] = "failed"
                self.messages[nodeid] = str(report.longrepr)
            elif report.skipped:
                self.outcomes[nodeid] = "skipped"
                self.messages[nodeid] = str(report.longrepr)
            elif nodeid not in self.outcomes:
                self.outcomes[nodeid] = "passed"
        elif report.when == "teardown":
            if report.failed and self.outcomes.get(nodeid) == "passed":
                self.outcomes[nodeid] = "error"
                self.messages[nodeid] = str(report.longrepr)
            elif nodeid not in self.outcomes:
                self.outcomes[nodeid] = "passed"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run the PolyStrata 4-Tier E2E Test Suite")
    p.add_argument("--tier", default="all", choices=("1", "2", "3", "4", "all"),
                   help="Test tier to execute (default: all)")
    p.add_argument("--feature", default="", help="Comma-separated feature IDs (e.g. F1,F4)")
    p.add_argument("--target", default="auto", choices=("win", "linux", "mac", "auto"),
                   help="Target platform (default: auto)")
    p.add_argument("--mode", default="offline", choices=("offline", "live", "all"),
                   help="Execution mode (default: offline)")
    p.add_argument("--lock-path", default="", help="Explicit hardware lock path for live mode")
    p.add_argument("--engine-bin", default="", help="Path to strata-poly executable")
    p.add_argument("--vision-bin", default="", help="Path to strata-vision executable")
    p.add_argument("--logits-dump-bin", default="", help="Path to poly_logits_dump executable")
    p.add_argument("--kld-bench-path", default="", help="Path to kld_bench.py")
    p.add_argument("--model-path", default="", help="Path to GGUF model")
    p.add_argument("--mmproj-path", default="", help="Path to mmproj GGUF")
    p.add_argument("--draft-model-path", default="", help="Path to draft model")
    p.add_argument("--build-dir", default="", help="CMake/CTest build directory")
    p.add_argument("--tokenizer-dir", default="", help="Extracted tokenizer directory for live server tests")
    p.add_argument("--vision-box-json", default="", help="answers_gate.py box JSON config")
    p.add_argument("--bench-machine-cfg", default="", help="bench_vs_llama.py machine JSON config")
    p.add_argument("--force-mac", action="store_true", help="Override macOS colleague workload deferral")
    p.add_argument("--report-json", default="", help="Write structured JSON test report to this path")
    p.add_argument("-v", "--verbose", action="store_true", help="Verbose pytest output")
    p.add_argument("-q", "--quiet", action="store_true", help="Quiet pytest output")
    return p


def _build_pytest_args(args: argparse.Namespace, passthrough: list[str], mode: str, target: str, targets: list[str]) -> list[str]:
    pytest_args: list[str] = [
        *targets,
        "--e2e-mode", mode,
        "--e2e-target", target,
    ]
    if args.feature:
        pytest_args += ["--e2e-feature", args.feature]
    if args.engine_bin:
        pytest_args += ["--engine-bin", args.engine_bin]
    if args.vision_bin:
        pytest_args += ["--vision-bin", args.vision_bin]
    if args.logits_dump_bin:
        pytest_args += ["--logits-dump-bin", args.logits_dump_bin]
    if args.kld_bench_path:
        pytest_args += ["--kld-bench-path", args.kld_bench_path]
    if args.model_path:
        pytest_args += ["--model-path", args.model_path]
    if args.mmproj_path:
        pytest_args += ["--mmproj-path", args.mmproj_path]
    if args.draft_model_path:
        pytest_args += ["--draft-model-path", args.draft_model_path]
    if args.lock_path:
        pytest_args += ["--lock-path", args.lock_path]
    if args.build_dir:
        pytest_args += ["--build-dir", args.build_dir]
    if args.tokenizer_dir:
        pytest_args += ["--tokenizer-dir", args.tokenizer_dir]
    if args.vision_box_json:
        pytest_args += ["--vision-box-json", args.vision_box_json]
    if args.bench_machine_cfg:
        pytest_args += ["--bench-machine-cfg", args.bench_machine_cfg]
    if args.force_mac:
        pytest_args.append("--force-mac")
    if args.verbose:
        pytest_args.append("-v")
    elif args.quiet:
        pytest_args.append("-q")
    pytest_args.extend(passthrough)
    return pytest_args


def _run_pass(
    mode: str,
    args: argparse.Namespace,
    passthrough: list[str],
    target: str,
    targets: list[str],
) -> tuple[int, _ResultCollector]:
    collector = _ResultCollector()
    pytest_args = _build_pytest_args(args, passthrough, mode, target, targets)
    prev_kb = os.environ.get("STRATA_E2E_KLD_BENCH_PATH")
    if args.kld_bench_path:
        os.environ["STRATA_E2E_KLD_BENCH_PATH"] = args.kld_bench_path
    try:
        if mode == "live":
            lock_file = resolve_lock_path(target, args.lock_path or None)
            owner_token = f"{os.getpid()}:{lock_file.resolve()}"
            with HardwareLock(
                lock_path=lock_file,
                target=target,
                timeout_s=30.0,
                check_headroom=True,
                force_mac=args.force_mac,
            ):
                prev_owner = os.environ.get("STRATA_E2E_LOCK_OWNER")
                os.environ["STRATA_E2E_LOCK_OWNER"] = owner_token
                try:
                    rc = int(pytest.main(pytest_args, plugins=[collector]))
                finally:
                    if prev_owner is None:
                        os.environ.pop("STRATA_E2E_LOCK_OWNER", None)
                    else:
                        os.environ["STRATA_E2E_LOCK_OWNER"] = prev_owner
            return rc, collector
        rc = int(pytest.main(pytest_args, plugins=[collector]))
        return rc, collector
    finally:
        if args.kld_bench_path:
            if prev_kb is None:
                os.environ.pop("STRATA_E2E_KLD_BENCH_PATH", None)
            else:
                os.environ["STRATA_E2E_KLD_BENCH_PATH"] = prev_kb


def main(argv: list[str] | None = None) -> int:
    args, passthrough = build_parser().parse_known_args(argv)
    target = normalize_target(args.target)
    targets = (
        [str(SUITE_DIR)]
        if args.tier == "all"
        else [str(SUITE_DIR / TIER_FILES[args.tier])]
    )

    modes = ["offline", "live"] if args.mode == "all" else [args.mode]
    t0 = time.monotonic()

    combined_outcomes: dict[str, str] = {}
    combined_durations: dict[str, float] = {}
    combined_messages: dict[str, str] = {}
    rc = 0
    for mode in modes:
        pass_rc, collector = _run_pass(mode, args, passthrough, target, targets)
        if pass_rc != 0 and rc == 0:
            rc = pass_rc
        for nid, st in collector.outcomes.items():
            key = f"[{mode}] {nid}" if len(modes) > 1 else nid
            combined_outcomes[key] = st
            combined_durations[key] = collector.durations.get(nid, 0.0)
            if nid in collector.messages:
                combined_messages[key] = collector.messages[nid]

    elapsed_s = round(time.monotonic() - t0, 3)

    counts = {"passed": 0, "failed": 0, "skipped": 0, "error": 0}
    for st in combined_outcomes.values():
        counts[st] = counts.get(st, 0) + 1
    total = len(combined_outcomes)

    summary: dict[str, Any] = {
        "suite_version": SUITE_VERSION,
        "tier": args.tier,
        "feature_filter": args.feature or "all",
        "target": target,
        "mode": args.mode,
        "exit_code": rc,
        "elapsed_s": elapsed_s,
        "total": total,
        "passed": counts["passed"],
        "failed": counts["failed"],
        "skipped": counts["skipped"],
        "errors": counts["error"],
        "results": [
            {
                "nodeid": nid,
                "outcome": st,
                "duration_s": round(combined_durations.get(nid, 0.0), 4),
                **({"message": combined_messages[nid]} if nid in combined_messages else {}),
            }
            for nid, st in sorted(combined_outcomes.items())
        ],
    }

    if args.report_json:
        out_path = Path(args.report_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"[e2e_overnight] tier={args.tier} mode={args.mode} target={target} "
        f"total={total} passed={counts['passed']} failed={counts['failed']} "
        f"skipped={counts['skipped']} errors={counts['error']} elapsed={elapsed_s}s rc={rc}"
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
