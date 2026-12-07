#!/usr/bin/env python3
"""Traceable evolutionary state ledger and compositional stacking runner (rsi-state style).

Each evolution round records:
  - round_id, timestamp_utc, task_id
  - parent_identity, candidate_identity
  - hypothesis, patch_path, params
  - stage1_us, stage1_baseline_us
  - stage2_metrics (per-scenario prefill & decode tok/s, median deltas, pairs won)
  - parity result
  - decision ("PROMOTED" | "REJECTED") and reason

When a round is PROMOTED, its source state, params, and compiled strata-poly binary
become the new stacked baseline for the next round. When REJECTED, whitelisted source
files are automatically restored to the last promoted baseline snapshot.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from tools.research.rsi_autotune.contract import TaskContract, compute_identity, load_contract
    from tools.research.rsi_autotune.remote import Executor, LocalExecutor, SshExecutor
    from tools.research.rsi_autotune.rsi_eval import evaluate_task, resolve_contract_path
else:
    from .contract import TaskContract, compute_identity, load_contract
    from .remote import Executor, LocalExecutor, SshExecutor
    from .rsi_eval import evaluate_task, resolve_contract_path


@dataclass
class CandidateProposal:
    round_id: str
    hypothesis: str
    patch_path: Path | None = None
    params: dict[str, Any] | None = None
    file_overrides: dict[str, str] | None = None  # optional direct file content map (used in tests/programmatic runs)


class EvolutionLedger:
    """Append-only JSONL ledger + snapshot store supporting compositional stacking."""

    def __init__(self, state_dir: str | Path):
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.state_dir / "ledger.jsonl"
        self.patches_dir = self.state_dir / "patches"
        self.patches_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir = self.state_dir / "snapshots"
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)

    def records(self) -> list[dict[str, Any]]:
        if not self.ledger_path.exists():
            return []
        out = []
        for line in self.ledger_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s:
                out.append(json.loads(s))
        return out

    def append(self, record: dict[str, Any]) -> None:
        with self.ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")

    def last_promoted(self) -> dict[str, Any] | None:
        promoted = [r for r in self.records() if r.get("decision") == "PROMOTED"]
        return promoted[-1] if promoted else None

    def snapshot_files(self, repo_root: Path, rel_paths: list[str], tag: str) -> Path:
        snap = self.snapshots_dir / tag
        if snap.exists():
            shutil.rmtree(snap)
        snap.mkdir(parents=True, exist_ok=True)
        for rel in rel_paths:
            src = repo_root / rel
            if src.exists():
                dst = snap / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        return snap

    def restore_files(self, repo_root: Path, rel_paths: list[str], snap: Path) -> None:
        for rel in rel_paths:
            src = snap / rel
            dst = repo_root / rel
            if src.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
            elif dst.exists():
                dst.unlink()


def _apply_patch(repo_root: Path, patch_path: Path) -> tuple[bool, str]:
    r = subprocess.run(
        ["git", "-C", str(repo_root), "apply", "--whitespace=nowarn", str(patch_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if r.returncode != 0:
        return False, (r.stderr or r.stdout).strip()
    return True, "ok"


def _capture_diff(repo_root: Path, snap_dir: Path, rel_paths: list[str]) -> str:
    """Create a portable unified diff between snapshot baseline and current working files."""
    chunks: list[str] = []
    import difflib

    for rel in sorted(rel_paths):
        old_p = snap_dir / rel
        new_p = repo_root / rel
        old_lines = old_p.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True) if old_p.exists() else []
        new_lines = new_p.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True) if new_p.exists() else []
        if old_lines == new_lines:
            continue
        diff = difflib.unified_diff(old_lines, new_lines, fromfile=f"a/{rel}", tofile=f"b/{rel}")
        chunks.append("".join(diff))
    return "".join(chunks)


def _changed_vs_snapshot(repo_root: Path, snap_dir: Path, all_tracked: list[str]) -> list[str]:
    changed = []
    for rel in sorted(set(all_tracked)):
        old_p = snap_dir / rel
        new_p = repo_root / rel
        old_b = old_p.read_bytes() if old_p.exists() else None
        new_b = new_p.read_bytes() if new_p.exists() else None
        if old_b != new_b:
            changed.append(rel)
    return changed


class RsiRunner:
    """Runs multi-round RSI evolution with automatic stacking on PROMOTED and rollback on REJECTED."""

    def __init__(
        self,
        contract: TaskContract,
        repo_root: Path,
        state_dir: Path,
        executor: Executor,
        *,
        target_repo: str | None = None,
        build_dir: str | None = None,
        baseline_bin: str | None = None,
        gpu_index: int = 0,
        model_path: str | None = None,
        draft_model_path: str | None = None,
        prompts_dir: str | None = None,
        pairs: int = 3,
        cuobjdump: str = "cuobjdump",
        ninja_jobs: int = 16,
        initial_params: dict[str, Any] | None = None,
        initial_stage1_us: float | None = None,
        skip_stage2_build: bool = False,
        spill_baseline: str | None = None,
    ):
        self.contract = contract
        self.repo_root = repo_root.resolve()
        self.ledger = EvolutionLedger(state_dir)
        self.executor = executor
        self.target_repo = target_repo or str(self.repo_root)
        self.build_dir = build_dir or f"{self.target_repo}/build"
        self.baseline_bin = baseline_bin or f"{self.target_repo}/strata-poly-base"
        self.gpu_index = gpu_index
        self.model_path = model_path
        self.draft_model_path = draft_model_path
        self.prompts_dir = prompts_dir
        self.pairs = pairs
        self.cuobjdump = cuobjdump
        self.ninja_jobs = ninja_jobs
        self.skip_stage2_build = skip_stage2_build
        self.spill_baseline = spill_baseline

        self.current_params: dict[str, Any] = dict(initial_params or {})
        self.current_stage1_us: float | None = initial_stage1_us
        self.current_identity = compute_identity(self.repo_root, self.contract, self.current_params)
        self.baseline_snap = self.ledger.snapshot_files(
            self.repo_root, list(self.contract.allowed_files), "current_baseline"
        )

    def run_round(self, proposal: CandidateProposal, stage: str = "all") -> dict[str, Any]:
        parent_identity = self.current_identity
        parent_params = dict(self.current_params)
        parent_stage1_us = self.current_stage1_us
        cand_params = dict(parent_params)
        if proposal.params:
            cand_params.update(proposal.params)

        applied_paths: list[str] = list(self.contract.allowed_files)
        extra_touched: list[str] = []
        apply_error: str | None = None

        if proposal.patch_path is not None:
            ok, msg = _apply_patch(self.repo_root, proposal.patch_path)
            if not ok:
                apply_error = f"failed to apply patch {proposal.patch_path}: {msg}"
        if proposal.file_overrides:
            for rel, content in proposal.file_overrides.items():
                p = self.repo_root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")
                if rel not in applied_paths:
                    extra_touched.append(rel)

        all_checked = sorted(set(applied_paths + extra_touched))
        changed = _changed_vs_snapshot(self.repo_root, self.baseline_snap, all_checked)
        diff_txt = _capture_diff(self.repo_root, self.baseline_snap, changed)
        saved_patch = self.ledger.patches_dir / f"{proposal.round_id}.patch"
        saved_patch.write_text(diff_txt, encoding="utf-8")

        if apply_error:
            eval_res = {
                "verdict": "FAIL",
                "stage": 1,
                "identity": compute_identity(self.repo_root, self.contract, cand_params),
                "metrics": {},
                "parity": {},
                "reason": apply_error,
            }
        else:
            eval_res = evaluate_task(
                self.contract,
                self.repo_root,
                self.executor,
                stage=stage,
                params=cand_params,
                baseline_params=parent_params,
                target_repo=self.target_repo,
                build_dir=self.build_dir,
                baseline_bin=self.baseline_bin,
                gpu_index=self.gpu_index,
                model_path=self.model_path,
                draft_model_path=self.draft_model_path,
                prompts_dir=self.prompts_dir,
                pairs=self.pairs,
                stage1_baseline_us=parent_stage1_us,
                cuobjdump=self.cuobjdump,
                ninja_jobs=self.ninja_jobs,
                changed_files_override=changed,
                diff_text_override=diff_txt,
                skip_stage2_build=self.skip_stage2_build,
                spill_baseline=self.spill_baseline,
            )

        promoted = eval_res["verdict"] == "PASS"
        decision = "PROMOTED" if promoted else "REJECTED"

        s1_metrics = eval_res.get("metrics", {}).get("stage1", {})
        s2_metrics = eval_res.get("metrics", {}).get("stage2", {})
        cand_s1_us = s1_metrics.get("stage1_us")

        if promoted:
            self.current_identity = eval_res["identity"]
            self.current_params = dict(cand_params)
            if cand_s1_us is not None:
                self.current_stage1_us = float(cand_s1_us)
            self.baseline_snap = self.ledger.snapshot_files(
                self.repo_root, list(self.contract.allowed_files), f"promoted_{proposal.round_id}"
            )
            # Promote candidate binary into baseline_bin for the next stacked round.
            if stage in ("2", "all") and not self.skip_stage2_build:
                cand_bin = f"{self.build_dir}/strata-poly"
                if cand_bin != self.baseline_bin:
                    self.executor.copy_file(cand_bin, self.baseline_bin)
        else:
            # Roll back candidate edits to the last promoted snapshot (and clean extra touched files).
            self.ledger.restore_files(self.repo_root, list(self.contract.allowed_files), self.baseline_snap)
            for rel in extra_touched:
                p = self.repo_root / rel
                if p.exists():
                    p.unlink()
            # Keep remote tree clean too.
            try:
                self.executor.sync_files(self.repo_root, list(self.contract.allowed_files), self.target_repo)
            except Exception:
                pass

        record = {
            "round_id": proposal.round_id,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "task_id": self.contract.task_id,
            "parent_identity": parent_identity,
            "candidate_identity": eval_res["identity"],
            "hypothesis": proposal.hypothesis,
            "patch_path": str(saved_patch.name),
            "params": cand_params,
            "stage_reached": eval_res["stage"],
            "stage1_baseline_us": parent_stage1_us,
            "stage1_us": cand_s1_us,
            "stage2_metrics": s2_metrics,
            "parity": eval_res.get("parity", {}),
            "decision": decision,
            "reason": eval_res["reason"],
        }
        self.ledger.append(record)
        return record


def render_ledger_markdown(ledger_path: Path) -> str:
    rows = []
    if ledger_path.exists():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    lines = [
        "| Round | Task | Hypothesis | Stage 1 (us) | Stage 2 Decode Gain | Parity | Decision |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        s1 = "-" if r.get("stage1_us") is None else f"{r['stage1_us']:.2f}"
        s2m = r.get("stage2_metrics") or {}
        gain = s2m.get("primary_geomean_decode_speedup_pct")
        s2_str = "-" if gain is None else f"{gain:+.2f}%"
        par = r.get("parity") or {}
        if "all_exact" in par:
            par_str = "100% exact" if (par["all_exact"] and par.get("vram_experts_match", True)) else "MISMATCH"
        else:
            par_str = "-"
        lines.append(
            f"| {r['round_id']} | {r['task_id']} | {r['hypothesis']} | {s1} | {s2_str} | {par_str} | **{r['decision']}** |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="PolyStrata RSI compositional stacking runner & ledger")
    ap.add_argument("--summary", default="", help="path to ledger.jsonl to summarize as markdown")
    ap.add_argument("--task", default="", help="task_id or path to contract.json")
    ap.add_argument("--repo", default=".")
    ap.add_argument("--state-dir", default="rsi_state")
    ap.add_argument("--round-id", default="r01")
    ap.add_argument("--hypothesis", default="")
    ap.add_argument("--patch", default="")
    ap.add_argument("--params", default="{}")
    ap.add_argument("--stage", choices=("1", "2", "all"), default="all")
    ap.add_argument("--remote", default="")
    ap.add_argument("--cuda-bin", default="/usr/local/cuda/bin")
    ap.add_argument("--target-repo", default="")
    ap.add_argument("--build-dir", default="")
    ap.add_argument("--baseline-bin", default="")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--model", default="")
    ap.add_argument("--draft-model", default="")
    ap.add_argument("--prompts-dir", default="")
    ap.add_argument("--pairs", type=int, default=3)
    ap.add_argument("--cuobjdump", default="cuobjdump")
    ap.add_argument("--spill-baseline", default="")
    ap.add_argument("--skip-stage2-build", action="store_true")
    args = ap.parse_args(argv)

    if args.summary:
        print(render_ledger_markdown(Path(args.summary)))
        return 0

    if not args.task:
        ap.error("--task is required unless --summary is given")

    repo_root = Path(args.repo).resolve()
    contract = load_contract(resolve_contract_path(args.task, repo_root))
    executor: Executor = SshExecutor(args.remote, cuda_bin=args.cuda_bin) if args.remote else LocalExecutor()
    runner = RsiRunner(
        contract,
        repo_root,
        Path(args.state_dir),
        executor,
        target_repo=args.target_repo or None,
        build_dir=args.build_dir or None,
        baseline_bin=args.baseline_bin or None,
        gpu_index=args.gpu,
        model_path=args.model or None,
        draft_model_path=args.draft_model or None,
        prompts_dir=args.prompts_dir or None,
        pairs=args.pairs,
        cuobjdump=args.cuobjdump,
        spill_baseline=args.spill_baseline or None,
        skip_stage2_build=args.skip_stage2_build,
    )
    prop = CandidateProposal(
        round_id=args.round_id,
        hypothesis=args.hypothesis or args.round_id,
        patch_path=Path(args.patch) if args.patch else None,
        params=json.loads(args.params),
    )
    rec = runner.run_round(prop, stage=args.stage)
    print(json.dumps(rec, indent=2))
    return 0 if rec["decision"] == "PROMOTED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
