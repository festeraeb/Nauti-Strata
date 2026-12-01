#!/usr/bin/env python3
"""Single-command evaluator for PolyStrata RSI autotuning tasks.

External RSI agents (or rsi_runner.py) modify whitelisted files or pass candidate
parameters and run this script. The final stdout line is always machine-readable:

  RSI_TASK_RESULT={"verdict": "PASS"|"FAIL", "stage": 0|1|2, "identity": "<sha256>",
                   "metrics": {...}, "parity": {...}, "reason": "..."}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Support invocation both as `python -m tools.research.rsi_autotune.rsi_eval` and directly as a script.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from tools.research.rsi_autotune.contract import (
        TaskContract,
        compute_identity,
        git_changed_files,
        git_diff_text,
        load_contract,
    )
    from tools.research.rsi_autotune.gates import (
        GateResult,
        run_gate0_boundary,
        run_gate1_stage1,
        run_gate2_stage2,
    )
    from tools.research.rsi_autotune.remote import Executor, LocalExecutor, SshExecutor
else:
    from .contract import (
        TaskContract,
        compute_identity,
        git_changed_files,
        git_diff_text,
        load_contract,
    )
    from .gates import (
        GateResult,
        run_gate0_boundary,
        run_gate1_stage1,
        run_gate2_stage2,
    )
    from .remote import Executor, LocalExecutor, SshExecutor


RESULT_PREFIX = "RSI_TASK_RESULT="


def format_result_line(
    verdict: str,
    stage: int,
    identity: str,
    metrics: dict[str, Any],
    parity: dict[str, Any],
    reason: str,
) -> str:
    payload = {
        "verdict": verdict,
        "stage": stage,
        "identity": identity,
        "metrics": metrics,
        "parity": parity,
        "reason": reason,
    }
    return RESULT_PREFIX + json.dumps(payload, sort_keys=True, separators=(",", ":"))


def resolve_contract_path(task: str, repo_root: Path) -> Path:
    p = Path(task)
    if p.is_file():
        return p.resolve()
    cand = repo_root / "tools" / "research" / "rsi_autotune" / "tasks" / task / "contract.json"
    if cand.is_file():
        return cand.resolve()
    raise FileNotFoundError(f"task contract not found: {task} (looked at {cand})")


def evaluate_task(
    contract: TaskContract,
    repo_root: Path,
    executor: Executor,
    *,
    stage: str = "all",
    base_ref: str = "HEAD",
    params: dict[str, Any] | None = None,
    baseline_params: dict[str, Any] | None = None,
    target_repo: str | None = None,
    build_dir: str | None = None,
    baseline_bin: str | None = None,
    gpu_index: int = 0,
    model_path: str | None = None,
    draft_model_path: str | None = None,
    prompts_dir: str | None = None,
    pairs: int = 3,
    stage1_baseline_us: float | None = None,
    cuobjdump: str = "cuobjdump",
    ninja_jobs: int = 16,
    changed_files_override: list[str] | None = None,
    diff_text_override: str | None = None,
    ignore_paths: set[str] | None = None,
    skip_stage2_build: bool = False,
    spill_baseline: str | None = None,
) -> dict[str, Any]:
    """Run Gate 0 -> Gate 1 -> Gate 2 and return the structured RSI result dict."""
    changed = (
        changed_files_override
        if changed_files_override is not None
        else git_changed_files(repo_root, base_ref=base_ref)
    )
    diff_txt = (
        diff_text_override
        if diff_text_override is not None
        else git_diff_text(repo_root, base_ref=base_ref, paths=changed if changed else None)
    )

    g0 = run_gate0_boundary(contract, changed, diff_txt, params, ignore_paths=ignore_paths)
    resolved_params = g0.metrics.get("resolved_params", {}) if g0.passed else (params or {})
    identity = compute_identity(repo_root, contract, resolved_params)

    if not g0.passed:
        return {
            "verdict": "FAIL",
            "stage": 1,
            "identity": identity,
            "metrics": {"gate0": g0.metrics},
            "parity": {},
            "reason": g0.reason,
        }

    tgt_repo = target_repo or str(repo_root)
    bld_dir = build_dir or f"{tgt_repo}/build"

    # Sync only whitelisted files so remote builds stay sub-second.
    executor.sync_files(repo_root, list(contract.allowed_files), tgt_repo)

    combined_metrics: dict[str, Any] = {"gate0": g0.metrics}
    if stage in ("1", "all"):
        g1 = run_gate1_stage1(
            executor,
            contract,
            tgt_repo,
            bld_dir,
            gpu_index=gpu_index,
            resolved_params=resolved_params,
            stage1_baseline_us=stage1_baseline_us,
            cuobjdump=cuobjdump,
            ninja_jobs=ninja_jobs,
            spill_baseline=spill_baseline,
        )
        combined_metrics["stage1"] = g1.metrics
        if not g1.passed:
            return {
                "verdict": "FAIL",
                "stage": 1,
                "identity": identity,
                "metrics": combined_metrics,
                "parity": {},
                "reason": g1.reason,
            }
        if stage == "1":
            return {
                "verdict": "PASS",
                "stage": 1,
                "identity": identity,
                "metrics": combined_metrics,
                "parity": {},
                "reason": "Stage 1 passed",
            }

    if stage in ("2", "all"):
        if not model_path or not prompts_dir or not baseline_bin:
            return {
                "verdict": "FAIL",
                "stage": 2,
                "identity": identity,
                "metrics": combined_metrics,
                "parity": {},
                "reason": "Stage 2 requires --model, --prompts-dir, and --baseline-bin",
            }
        g2 = run_gate2_stage2(
            executor,
            contract,
            tgt_repo,
            bld_dir,
            baseline_bin=baseline_bin,
            gpu_index=gpu_index,
            resolved_params=resolved_params,
            baseline_params=baseline_params,
            model_path=model_path,
            draft_model_path=draft_model_path,
            prompts_dir=prompts_dir,
            pairs=pairs,
            cuobjdump=cuobjdump,
            ninja_jobs=ninja_jobs,
            skip_build=skip_stage2_build,
            spill_baseline=spill_baseline,
        )
        combined_metrics["stage2"] = g2.metrics
        return {
            "verdict": "PASS" if g2.passed else "FAIL",
            "stage": 2,
            "identity": identity,
            "metrics": combined_metrics,
            "parity": g2.parity,
            "reason": g2.reason,
        }

    return {
        "verdict": "FAIL",
        "stage": 1,
        "identity": identity,
        "metrics": combined_metrics,
        "parity": {},
        "reason": f"unknown stage: {stage}",
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="PolyStrata RSI Autotune single-command evaluator")
    ap.add_argument("--task", required=True, help="task_id under tasks/ or path to contract.json")
    ap.add_argument("--stage", choices=("1", "2", "all"), default="all")
    ap.add_argument("--repo", default=".", help="local git repository root")
    ap.add_argument("--base-ref", default="HEAD", help="git base ref for Gate 0 diff boundary check")
    ap.add_argument("--params", default="{}", help="JSON object of candidate parameters")
    ap.add_argument("--baseline-params", default="{}", help="JSON object of baseline parameters")
    ap.add_argument("--remote", default="", help="optional SSH host alias for remote GPU execution")
    ap.add_argument("--cuda-bin", default="/usr/local/cuda/bin", help="CUDA bin directory on execution host")
    ap.add_argument("--target-repo", default="", help="source root on execution host (default: --repo)")
    ap.add_argument("--build-dir", default="", help="CMake/Ninja build directory on execution host")
    ap.add_argument("--baseline-bin", default="", help="frozen baseline strata-poly binary for Stage 2 A/B")
    ap.add_argument("--gpu", type=int, default=0, help="GPU index (CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--model", default="", help="GGUF model path on execution host")
    ap.add_argument("--draft-model", default="", help="optional DSpark draft GGUF path on execution host")
    ap.add_argument("--prompts-dir", default="", help="directory holding tokenized .ids files on execution host")
    ap.add_argument("--pairs", type=int, default=3, help="interleaved A/B pairs for Stage 2 (minimum 3)")
    ap.add_argument("--stage1-baseline-us", type=float, default=None, help="baseline Stage 1 microseconds")
    ap.add_argument("--cuobjdump", default="cuobjdump", help="path to cuobjdump binary")
    ap.add_argument("--spill-baseline", default="", help="optional check_cuda_spills.py --baseline JSON path")
    ap.add_argument("--ninja-jobs", type=int, default=16)
    ap.add_argument("--ignore-path", action="append", default=[], help="extra repo-relative path ignored by Gate 0")
    ap.add_argument("--skip-stage2-build", action="store_true", help="skip ninja build before Stage 2 (param-only task)")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    repo_root = Path(args.repo).resolve()
    contract = load_contract(resolve_contract_path(args.task, repo_root))
    params = json.loads(args.params)
    baseline_params = json.loads(args.baseline_params)

    executor: Executor
    if args.remote:
        executor = SshExecutor(args.remote, cuda_bin=args.cuda_bin)
    else:
        executor = LocalExecutor()

    res = evaluate_task(
        contract,
        repo_root,
        executor,
        stage=args.stage,
        base_ref=args.base_ref,
        params=params,
        baseline_params=baseline_params,
        target_repo=args.target_repo or None,
        build_dir=args.build_dir or None,
        baseline_bin=args.baseline_bin or None,
        gpu_index=args.gpu,
        model_path=args.model or None,
        draft_model_path=args.draft_model or None,
        prompts_dir=args.prompts_dir or None,
        pairs=args.pairs,
        stage1_baseline_us=args.stage1_baseline_us,
        cuobjdump=args.cuobjdump,
        ninja_jobs=args.ninja_jobs,
        ignore_paths=set(args.ignore_path),
        skip_stage2_build=args.skip_stage2_build,
        spill_baseline=args.spill_baseline or None,
    )
    print(
        format_result_line(
            verdict=res["verdict"],
            stage=res["stage"],
            identity=res["identity"],
            metrics=res["metrics"],
            parity=res["parity"],
            reason=res["reason"],
        )
    )
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
