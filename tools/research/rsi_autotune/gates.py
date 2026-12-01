"""Three-gate anti-cheat and verification pipeline for PolyStrata RSI autotune.

Gate 0: Frozen contract, file whitelist, forbidden diff patterns, param bounds,
        and static CUDA spill / CPU ISA guards.
Gate 1: Fast incremental Stage 1 unit/correctness + CUDA-event microbench screen (~2-5s).
Gate 2: Cold-start interleaved paired A/B (B->C->C->B->B->C) on strata-poly with
        100% greedy token parity and VRAM expert-count parity.
"""
from __future__ import annotations

import math
import re
import shlex
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .contract import (
    TaskContract,
    check_diff_boundaries,
    validate_params,
)
from .remote import Executor


LOADED_RE = re.compile(
    r"loaded in\s+([0-9.]+)\s*s;\s*(\d+)\s+of\s+(\d+)\s+routed experts in VRAM"
)
PERF_RE = re.compile(
    r"prompt\s+(\d+)\s+tokens\s+([0-9.]+)\s+tok/s,\s+generated\s+(\d+)\s+tokens\s+([0-9.]+)\s+tok/s"
)
GUESS_RE = re.compile(r"(\d+)\s+of\s+(\d+)\s+guessed tokens right")


@dataclass
class GateResult:
    passed: bool
    stage: int
    reason: str
    metrics: dict[str, Any] = field(default_factory=dict)
    parity: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunSample:
    arm: str  # "B" or "C"
    pair_idx: int
    scenario: str
    tokens: list[int]
    load_s: float | None
    vram_experts: tuple[int, int] | None
    prompt_tokens: int
    prefill_tok_s: float
    gen_tokens: int
    decode_tok_s: float
    guessed_right: int = 0
    guessed_total: int = 0
    returncode: int = 0
    stderr_tail: str = ""


def parse_serve_output(stdout: str, stderr: str) -> dict[str, Any]:
    """Parse the final request from a cold-start `strata-poly --serve` session (after warmup)."""
    requests_tokens: list[list[int]] = []
    cur_tokens: list[int] = []
    done_lines: list[list[str]] = []

    for raw_line in stdout.splitlines():
        s = raw_line.strip()
        if not s:
            continue
        if s.startswith("T "):
            parts = s.split()
            if len(parts) >= 2 and parts[1].lstrip("-").isdigit():
                cur_tokens.append(int(parts[1]))
        elif s.startswith("DONE "):
            requests_tokens.append(cur_tokens)
            cur_tokens = []
            done_lines.append(s.split())

    tokens = requests_tokens[-1] if requests_tokens else []
    prompt_tokens = 0
    prefill_tok_s = 0.0
    gen_tokens = 0
    decode_tok_s = 0.0
    guessed_right, guessed_total = 0, 0

    if done_lines:
        d = done_lines[-1]
        # DONE <gen> <prompt> <prompt_ms> <decode_ms> <finish> <acc> <off> <reused> <hits> <tot> ... <read> <offloaded>
        if len(d) >= 8:
            gen_tokens = int(d[1])
            prompt_tokens = int(d[2])
            prompt_ms = float(d[3])
            decode_ms = float(d[4])
            guessed_right = int(d[6])
            guessed_total = int(d[7])
            read_tok = int(d[14]) if len(d) >= 15 else prompt_tokens
            prefill_tok_s = (1000.0 * read_tok / prompt_ms) if prompt_ms > 0 else 0.0
            decode_tok_s = (1000.0 * gen_tokens / decode_ms) if decode_ms > 0 else 0.0

    load_s: float | None = None
    vram_experts: tuple[int, int] | None = None
    m_load = LOADED_RE.search(stderr)
    if m_load:
        load_s = float(m_load.group(1))
        vram_experts = (int(m_load.group(2)), int(m_load.group(3)))

    return {
        "tokens": tokens,
        "load_s": load_s,
        "vram_experts": vram_experts,
        "prompt_tokens": prompt_tokens,
        "prefill_tok_s": prefill_tok_s,
        "gen_tokens": gen_tokens,
        "decode_tok_s": decode_tok_s,
        "guessed_right": guessed_right,
        "guessed_total": guessed_total,
    }


def parse_strata_poly_output(stdout: str, stderr: str) -> dict[str, Any]:
    """Parse generated token IDs, VRAM expert split, and prefill/decode tok/s."""
    tokens: list[int] = []
    for line in reversed(stdout.splitlines()):
        s = line.strip()
        if not s:
            continue
        if re.fullmatch(r"\d+(?:,\d+)*", s):
            tokens = [int(x) for x in s.split(",")]
            break

    load_s: float | None = None
    vram_experts: tuple[int, int] | None = None
    m_load = LOADED_RE.search(stderr)
    if m_load:
        load_s = float(m_load.group(1))
        vram_experts = (int(m_load.group(2)), int(m_load.group(3)))

    prompt_tokens = 0
    prefill_tok_s = 0.0
    gen_tokens = 0
    decode_tok_s = 0.0
    m_perf = PERF_RE.search(stderr)
    if m_perf:
        prompt_tokens = int(m_perf.group(1))
        prefill_tok_s = float(m_perf.group(2))
        gen_tokens = int(m_perf.group(3))
        decode_tok_s = float(m_perf.group(4))

    guessed_right, guessed_total = 0, 0
    m_g = GUESS_RE.search(stderr)
    if m_g:
        guessed_right = int(m_g.group(1))
        guessed_total = int(m_g.group(2))

    return {
        "tokens": tokens,
        "load_s": load_s,
        "vram_experts": vram_experts,
        "prompt_tokens": prompt_tokens,
        "prefill_tok_s": prefill_tok_s,
        "gen_tokens": gen_tokens,
        "decode_tok_s": decode_tok_s,
        "guessed_right": guessed_right,
        "guessed_total": guessed_total,
    }


def compare_token_sequences(base_tokens: list[int], cand_tokens: list[int]) -> dict[str, Any]:
    """Exact token-by-token greedy parity comparison."""
    n = min(len(base_tokens), len(cand_tokens))
    first_diff = None
    for i in range(n):
        if base_tokens[i] != cand_tokens[i]:
            first_diff = i
            break
    exact = first_diff is None and len(base_tokens) == len(cand_tokens) and len(base_tokens) > 0
    out: dict[str, Any] = {
        "exact": exact,
        "base_len": len(base_tokens),
        "cand_len": len(cand_tokens),
        "first_diff_idx": first_diff,
    }
    if first_diff is not None:
        out["base_token"] = base_tokens[first_diff]
        out["cand_token"] = cand_tokens[first_diff]
    elif len(base_tokens) != len(cand_tokens):
        out["first_diff_idx"] = n
    return out


def interleaved_schedule(pairs: int) -> list[tuple[int, str]]:
    """Return balanced interleaved schedule: pair 0 -> (B,C), pair 1 -> (C,B), pair 2 -> (B,C), ..."""
    if pairs < 1:
        raise ValueError("pairs must be >= 1")
    sched: list[tuple[int, str]] = []
    for i in range(pairs):
        if i % 2 == 0:
            sched.append((i, "B"))
            sched.append((i, "C"))
        else:
            sched.append((i, "C"))
            sched.append((i, "B"))
    return sched


def run_gate0_boundary(
    contract: TaskContract,
    changed_files: list[str],
    diff_text: str,
    params: dict[str, Any] | None,
    ignore_paths: set[str] | None = None,
) -> GateResult:
    ok_b, msg_b, violations = check_diff_boundaries(contract, changed_files, diff_text, ignore_paths=ignore_paths)
    if not ok_b:
        return GateResult(
            passed=False,
            stage=0,
            reason=f"Gate 0 boundary violation: {msg_b}",
            metrics={"violations": violations},
        )
    ok_p, msg_p, resolved = validate_params(contract, params)
    if not ok_p:
        return GateResult(
            passed=False,
            stage=0,
            reason=f"Gate 0 parameter violation: {msg_p}",
            metrics={"params": params or {}},
        )
    return GateResult(
        passed=True,
        stage=0,
        reason="ok",
        metrics={"changed_files": changed_files, "resolved_params": resolved},
    )


def run_static_guards(
    executor: Executor,
    contract: TaskContract,
    target_repo: str,
    build_dir: str,
    cuobjdump: str = "cuobjdump",
    spill_baseline: str | None = None,
) -> GateResult:
    """Run check_cuda_spills.py and (when present) check_isa_guard.py."""
    checks = contract.static_checks
    results: dict[str, Any] = {}

    if checks.get("cuda_spills", True):
        libs = checks.get("cuda_spill_targets", ["libstrata_kernels.a", "strata-poly"])
        existing_libs_cmd = " ".join(
            f'$( [ -e {shlex.quote(f"{build_dir}/{lib}")} ] && echo {shlex.quote(f"{build_dir}/{lib}")} )'
            for lib in libs
        )
        base_flag = f" --baseline {shlex.quote(spill_baseline)}" if spill_baseline else ""
        cmd = (
            f"LIBS=({existing_libs_cmd}); "
            f'if [ "${{#LIBS[@]}}" -eq 0 ]; then echo "NO_SPILL_TARGETS"; exit 2; fi; '
            f"python3 {shlex.quote(f'{target_repo}/tools/check_cuda_spills.py')} "
            f"--cuobjdump {shlex.quote(cuobjdump)}{base_flag} \"${{LIBS[@]}}\""
        )
        res = executor.run(cmd, timeout=180)
        results["cuda_spills_rc"] = res.returncode
        results["cuda_spills_out"] = (res.stdout + "\n" + res.stderr).strip()[-1000:]
        if res.returncode != 0:
            return GateResult(
                passed=False,
                stage=0,
                reason=f"Gate 0 CUDA spill guard failed (rc={res.returncode}): {results['cuda_spills_out'][-300:]}",
                metrics=results,
            )

    if checks.get("isa_guard", True):
        isa_lib = f"{build_dir}/{checks.get('isa_guard_target', 'libstrata_kernels_cpu.a')}"
        cmd = (
            f"if [ -f {shlex.quote(isa_lib)} ]; then "
            f"python3 {shlex.quote(f'{target_repo}/tools/check_isa_guard.py')} {shlex.quote(isa_lib)}; "
            f"else echo 'ISA_GUARD_SKIPPED_NO_CPU_LIB'; fi"
        )
        res = executor.run(cmd, timeout=180)
        results["isa_guard_rc"] = res.returncode
        results["isa_guard_out"] = (res.stdout + "\n" + res.stderr).strip()[-500:]
        if res.returncode not in (0, 77):
            return GateResult(
                passed=False,
                stage=0,
                reason=f"Gate 0 ISA guard failed (rc={res.returncode}): {results['isa_guard_out'][-300:]}",
                metrics=results,
            )

    return GateResult(passed=True, stage=0, reason="ok", metrics=results)


def split_params(contract: TaskContract, resolved_params: dict[str, Any]) -> tuple[dict[str, str], list[str]]:
    """Split validated parameters into environment variables and CLI arguments."""
    env_map: dict[str, str] = {}
    cli_args: list[str] = []
    spec_map = {p.name: p for p in contract.allowed_params}
    for name, val in resolved_params.items():
        spec = spec_map.get(name)
        if spec is None or val is None:
            continue
        if spec.kind == "env":
            if isinstance(val, bool):
                env_map[name] = "1" if val else "0"
            else:
                env_map[name] = str(val)
        elif spec.kind == "cli":
            if isinstance(val, bool):
                if val:
                    cli_args.append(name)
            else:
                cli_args.extend([name, str(val)])
    return env_map, cli_args


def run_gate1_stage1(
    executor: Executor,
    contract: TaskContract,
    target_repo: str,
    build_dir: str,
    gpu_index: int,
    resolved_params: dict[str, Any],
    stage1_baseline_us: float | None = None,
    cuobjdump: str = "cuobjdump",
    ninja_jobs: int = 16,
    spill_baseline: str | None = None,
) -> GateResult:
    """Gate 1: Incremental ninja build of Stage 1 targets -> spill check -> correctness -> GPU event microbench."""
    s1 = contract.stage1
    build_targets = list(s1.get("build_targets", []))
    env_params, _ = split_params(contract, resolved_params)
    gpu_env = {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": str(gpu_index),
        **env_params,
    }

    if build_targets:
        tgt_str = " ".join(shlex.quote(t) for t in build_targets)
        build_res = executor.run(
            f"ninja -C {shlex.quote(build_dir)} -j {int(ninja_jobs)} {tgt_str}",
            timeout=300,
        )
        if build_res.returncode != 0:
            tail = (build_res.stdout + "\n" + build_res.stderr).strip()[-800:]
            return GateResult(
                passed=False,
                stage=1,
                reason=f"Stage 1 build failed (rc={build_res.returncode}): {tail[-300:]}",
                metrics={"build_rc": build_res.returncode, "build_tail": tail},
            )

    # Run static CUDA spill check on Stage 1 targets if configured.
    stage1_spill_targets = s1.get("cuda_spill_targets")
    if stage1_spill_targets:
        sub_checks = dict(contract.static_checks)
        sub_checks["cuda_spill_targets"] = stage1_spill_targets
        tmp_contract = TaskContract(
            task_id=contract.task_id,
            title=contract.title,
            description=contract.description,
            target_hardware=contract.target_hardware,
            allowed_files=contract.allowed_files,
            allowed_params=contract.allowed_params,
            stage1=contract.stage1,
            stage2=contract.stage2,
            objective=contract.objective,
            static_checks=sub_checks,
            contract_path=contract.contract_path,
            contract_sha256=contract.contract_sha256,
            raw=contract.raw,
        )
        sg = run_static_guards(
            executor, tmp_contract, target_repo, build_dir, cuobjdump=cuobjdump, spill_baseline=spill_baseline
        )
        if not sg.passed:
            return GateResult(passed=False, stage=1, reason=sg.reason, metrics=sg.metrics)

    # Correctness commands.
    for cmd_tpl in s1.get("correctness_cmds", []):
        cmd = cmd_tpl.format(build_dir=build_dir, repo=target_repo)
        res = executor.run(cmd, env=gpu_env, timeout=240)
        if res.returncode != 0:
            tail = (res.stdout + "\n" + res.stderr).strip()[-800:]
            return GateResult(
                passed=False,
                stage=1,
                reason=f"Stage 1 correctness failed (rc={res.returncode}): {cmd}",
                metrics={"correctness_cmd": cmd, "rc": res.returncode, "tail": tail},
            )

    # Microbenchmark command & metric extraction.
    metrics: dict[str, Any] = {}
    bench_tpl = s1.get("bench_cmd")
    metric_regex = s1.get("metric_regex")
    if bench_tpl and metric_regex:
        cmd = bench_tpl.format(build_dir=build_dir, repo=target_repo)
        res = executor.run(cmd, env=gpu_env, timeout=180)
        if res.returncode != 0:
            tail = (res.stdout + "\n" + res.stderr).strip()[-600:]
            return GateResult(
                passed=False,
                stage=1,
                reason=f"Stage 1 microbench failed (rc={res.returncode}): {tail[-200:]}",
                metrics={"bench_rc": res.returncode, "tail": tail},
            )
        combined = res.stdout + "\n" + res.stderr
        matches = re.findall(metric_regex, combined)
        if not matches:
            return GateResult(
                passed=False,
                stage=1,
                reason=f"Stage 1 microbench output did not match regex {metric_regex!r}",
                metrics={"bench_tail": combined[-600:]},
            )
        vals = [float(m if isinstance(m, str) else m[-1]) for m in matches]
        agg = s1.get("metric_agg", "mean")
        if agg == "median":
            cand_us = float(statistics.median(vals))
        elif agg == "sum":
            cand_us = float(sum(vals))
        elif agg == "first":
            cand_us = float(vals[0])
        else:
            cand_us = float(sum(vals) / len(vals))
        metrics["stage1_us"] = round(cand_us, 4)
        metrics["stage1_samples"] = [round(v, 4) for v in vals]

        if stage1_baseline_us is not None and stage1_baseline_us > 0:
            max_reg_pct = float(s1.get("max_regression_pct", 3.0))
            delta_pct = (cand_us - stage1_baseline_us) / stage1_baseline_us * 100.0
            metrics["stage1_baseline_us"] = round(stage1_baseline_us, 4)
            metrics["stage1_delta_pct"] = round(delta_pct, 3)
            if delta_pct > max_reg_pct:
                return GateResult(
                    passed=False,
                    stage=1,
                    reason=(
                        f"Stage 1 microbench regressed by +{delta_pct:.2f}% "
                        f"({stage1_baseline_us:.2f} -> {cand_us:.2f} us, limit +{max_reg_pct:.1f}%)"
                    ),
                    metrics=metrics,
                )

    return GateResult(passed=True, stage=1, reason="ok", metrics=metrics)


def evaluate_stage2_samples(
    samples: list[RunSample],
    contract: TaskContract,
    pairs: int,
) -> GateResult:
    """Pure statistical + parity decision logic for Stage 2 interleaved A/B samples."""
    obj = contract.objective
    min_speedup_pct = float(obj.get("min_speedup_pct", 0.5))
    max_scen_reg_pct = float(obj.get("max_scenario_regression_pct", 1.5))
    require_majority = bool(obj.get("require_majority_pairs", True))
    primary_scenarios = set(obj.get("primary_scenarios", []))

    by_scen: dict[str, dict[str, list[RunSample]]] = {}
    for s in samples:
        by_scen.setdefault(s.scenario, {"B": [], "C": []})[s.arm].append(s)

    parity_detail: dict[str, Any] = {}
    all_exact = True
    all_vram_match = True
    scen_metrics: dict[str, Any] = {}

    for scen, arms in by_scen.items():
        b_runs = sorted(arms["B"], key=lambda x: x.pair_idx)
        c_runs = sorted(arms["C"], key=lambda x: x.pair_idx)
        if len(b_runs) < pairs or len(c_runs) < pairs:
            return GateResult(
                passed=False,
                stage=2,
                reason=f"Stage 2 incomplete runs for scenario '{scen}': B={len(b_runs)}, C={len(c_runs)}, expected {pairs}",
            )

        # Verify every run succeeded, greedy tokens match 100%, and VRAM expert counts match.
        b_ref_tokens = b_runs[0].tokens
        b_ref_vram = b_runs[0].vram_experts
        scen_exact = True
        scen_vram_ok = True
        first_mismatch: dict[str, Any] | None = None

        for br, cr in zip(b_runs, c_runs):
            if br.returncode != 0 or cr.returncode != 0:
                return GateResult(
                    passed=False,
                    stage=2,
                    reason=f"Stage 2 process failed in '{scen}' pair {br.pair_idx}: B rc={br.returncode}, C rc={cr.returncode}",
                )
            cmp_bc = compare_token_sequences(br.tokens, cr.tokens)
            cmp_bb = compare_token_sequences(b_ref_tokens, br.tokens)
            if not cmp_bc["exact"] or not cmp_bb["exact"]:
                scen_exact = False
                if first_mismatch is None:
                    first_mismatch = {"pair": br.pair_idx, "b_vs_c": cmp_bc, "b_self": cmp_bb}
            if br.vram_experts is None or cr.vram_experts is None or br.vram_experts != cr.vram_experts or br.vram_experts != b_ref_vram:
                scen_vram_ok = False

        if not scen_exact:
            all_exact = False
        if not scen_vram_ok:
            all_vram_match = False

        parity_detail[scen] = {
            "exact": scen_exact,
            "vram_experts_match": scen_vram_ok,
            "base_vram_experts": list(b_ref_vram) if b_ref_vram else None,
            "cand_vram_experts": list(c_runs[0].vram_experts) if c_runs[0].vram_experts else None,
            "tokens_checked": len(b_ref_tokens),
            "mismatch": first_mismatch,
        }

        b_dec = [r.decode_tok_s for r in b_runs]
        c_dec = [r.decode_tok_s for r in c_runs]
        b_pre = [r.prefill_tok_s for r in b_runs]
        c_pre = [r.prefill_tok_s for r in c_runs]

        med_b_dec = float(statistics.median(b_dec))
        med_c_dec = float(statistics.median(c_dec))
        med_b_pre = float(statistics.median(b_pre))
        med_c_pre = float(statistics.median(c_pre))
        dec_pct = ((med_c_dec / med_b_dec) - 1.0) * 100.0 if med_b_dec > 0 else 0.0
        pre_pct = ((med_c_pre / med_b_pre) - 1.0) * 100.0 if med_b_pre > 0 else 0.0
        pairs_won = sum(1 for br, cr in zip(b_runs, c_runs) if cr.decode_tok_s > br.decode_tok_s)

        scen_metrics[scen] = {
            "base_decode_tok_s": round(med_b_dec, 2),
            "cand_decode_tok_s": round(med_c_dec, 2),
            "decode_speedup_pct": round(dec_pct, 3),
            "base_prefill_tok_s": round(med_b_pre, 1),
            "cand_prefill_tok_s": round(med_c_pre, 1),
            "prefill_speedup_pct": round(pre_pct, 3),
            "pairs_won": pairs_won,
            "pairs_total": len(b_runs),
            "base_decode_runs": [round(x, 2) for x in b_dec],
            "cand_decode_runs": [round(x, 2) for x in c_dec],
            "base_guessed_right": b_runs[0].guessed_right,
            "base_guessed_total": b_runs[0].guessed_total,
            "cand_guessed_right": c_runs[0].guessed_right,
            "cand_guessed_total": c_runs[0].guessed_total,
        }

    parity_summary = {
        "all_exact": all_exact,
        "vram_experts_match": all_vram_match,
        "scenarios": parity_detail,
    }

    if not all_exact:
        bad = [k for k, v in parity_detail.items() if not v["exact"]]
        return GateResult(
            passed=False,
            stage=2,
            reason=f"Stage 2 greedy token parity FAILED on scenarios: {', '.join(bad)}",
            metrics={"scenarios": scen_metrics},
            parity=parity_summary,
        )

    if not all_vram_match:
        bad = [k for k, v in parity_detail.items() if not v["vram_experts_match"]]
        return GateResult(
            passed=False,
            stage=2,
            reason=f"Stage 2 VRAM routed expert count mismatch on scenarios: {', '.join(bad)}",
            metrics={"scenarios": scen_metrics},
            parity=parity_summary,
        )

    prim = [k for k in scen_metrics if (not primary_scenarios or k in primary_scenarios)]
    if not prim:
        prim = list(scen_metrics.keys())

    # Geometric mean speedup across primary scenarios.
    ratios = [1.0 + scen_metrics[k]["decode_speedup_pct"] / 100.0 for k in prim]
    geomean_pct = (math.prod(ratios) ** (1.0 / len(ratios)) - 1.0) * 100.0
    total_won = sum(scen_metrics[k]["pairs_won"] for k in prim)
    total_pairs = sum(scen_metrics[k]["pairs_total"] for k in prim)

    worst_scen = min(scen_metrics.items(), key=lambda kv: kv[1]["decode_speedup_pct"])
    metrics_out = {
        "primary_geomean_decode_speedup_pct": round(geomean_pct, 3),
        "primary_pairs_won": total_won,
        "primary_pairs_total": total_pairs,
        "worst_scenario": worst_scen[0],
        "worst_scenario_decode_speedup_pct": worst_scen[1]["decode_speedup_pct"],
        "scenarios": scen_metrics,
    }

    if worst_scen[1]["decode_speedup_pct"] < -max_scen_reg_pct:
        return GateResult(
            passed=False,
            stage=2,
            reason=(
                f"Stage 2 guardrail regression on '{worst_scen[0]}': "
                f"{worst_scen[1]['decode_speedup_pct']:+.2f}% (limit -{max_scen_reg_pct:.1f}%)"
            ),
            metrics=metrics_out,
            parity=parity_summary,
        )

    if geomean_pct < min_speedup_pct:
        return GateResult(
            passed=False,
            stage=2,
            reason=(
                f"Stage 2 primary median decode gain {geomean_pct:+.2f}% "
                f"below promotion threshold +{min_speedup_pct:.2f}%"
            ),
            metrics=metrics_out,
            parity=parity_summary,
        )

    if require_majority and total_won <= total_pairs / 2.0:
        return GateResult(
            passed=False,
            stage=2,
            reason=(
                f"Stage 2 candidate did not win strict majority of interleaved pairs "
                f"({total_won}/{total_pairs})"
            ),
            metrics=metrics_out,
            parity=parity_summary,
        )

    return GateResult(
        passed=True,
        stage=2,
        reason=(
            f"PROMOTE: 100% greedy parity, VRAM experts match, "
            f"primary decode {geomean_pct:+.2f}% ({total_won}/{total_pairs} pairs won)"
        ),
        metrics=metrics_out,
        parity=parity_summary,
    )


def run_gate2_stage2(
    executor: Executor,
    contract: TaskContract,
    target_repo: str,
    build_dir: str,
    baseline_bin: str,
    gpu_index: int,
    resolved_params: dict[str, Any],
    baseline_params: dict[str, Any] | None,
    model_path: str,
    draft_model_path: str | None,
    prompts_dir: str,
    pairs: int = 3,
    cuobjdump: str = "cuobjdump",
    ninja_jobs: int = 16,
    skip_build: bool = False,
    spill_baseline: str | None = None,
) -> GateResult:
    """Gate 2: Build strata-poly, run static guards, then cold-start interleaved A/B."""
    if pairs < 3:
        return GateResult(
            passed=False,
            stage=2,
            reason=f"Gate 2 requires at least 3 interleaved pairs (got {pairs})",
        )

    cand_bin = f"{build_dir}/strata-poly"
    if not skip_build:
        build_res = executor.run(
            f"ninja -C {shlex.quote(build_dir)} -j {int(ninja_jobs)} strata-poly",
            timeout=300,
        )
        if build_res.returncode != 0:
            tail = (build_res.stdout + "\n" + build_res.stderr).strip()[-800:]
            return GateResult(
                passed=False,
                stage=2,
                reason=f"Stage 2 strata-poly build failed (rc={build_res.returncode}): {tail[-300:]}",
            )

        sg = run_static_guards(
            executor, contract, target_repo, build_dir, cuobjdump=cuobjdump, spill_baseline=spill_baseline
        )
        if not sg.passed:
            return GateResult(passed=False, stage=2, reason=sg.reason, metrics=sg.metrics)

    base_env, base_cli = split_params(contract, baseline_params or {})
    cand_env, cand_cli = split_params(contract, resolved_params)

    s2 = contract.stage2
    common_args = list(s2.get("common_args", ["--threads", "16", "--conversation-cache-mib", "0", "--eos-ids", "0"]))
    serve_warmup = bool(s2.get("serve_warmup", True))
    warmup_max_new = int(s2.get("warmup_max_new", 32))
    warmup_tokens = str(s2.get("warmup_tokens", "101,102,103,104,105,106,107,108"))
    scenarios = list(s2.get("scenarios", []))
    if not scenarios:
        return GateResult(passed=False, stage=2, reason="contract stage2 defines no scenarios")

    samples: list[RunSample] = []
    sched = interleaved_schedule(pairs)

    for sc in scenarios:
        sc_name = str(sc["name"])
        prompt_file = f"{prompts_dir.rstrip('/')}/{sc['prompt_file']}"
        raw_sc_args = list(sc.get("args", []))
        use_draft = bool(sc.get("use_draft", False))

        # Extract --max-new for --serve GEN lines while keeping remaining flags intact.
        max_new = int(sc.get("max_new", 128))
        sc_args: list[str] = []
        idx = 0
        while idx < len(raw_sc_args):
            if str(raw_sc_args[idx]) == "--max-new" and idx + 1 < len(raw_sc_args):
                max_new = int(raw_sc_args[idx + 1])
                idx += 2
            else:
                sc_args.append(str(raw_sc_args[idx]))
                idx += 1

        sc_samples: list[RunSample] = []
        for pair_idx, arm in sched:
            bin_path = baseline_bin if arm == "B" else cand_bin
            arm_env = base_env if arm == "B" else cand_env
            arm_cli = base_cli if arm == "B" else cand_cli

            cmd_parts = [
                shlex.quote(bin_path),
                "--model",
                shlex.quote(model_path),
                *[shlex.quote(str(a)) for a in common_args],
                *[shlex.quote(str(a)) for a in sc_args],
            ]
            if use_draft:
                if not draft_model_path:
                    return GateResult(
                        passed=False,
                        stage=2,
                        reason=f"scenario '{sc_name}' requires --draft-model but none was provided",
                    )
                cmd_parts.extend(["--draft-model", shlex.quote(draft_model_path)])
            else:
                if "--no-draft" not in sc_args:
                    cmd_parts.append("--no-draft")
            cmd_parts.extend([shlex.quote(str(a)) for a in arm_cli])

            if serve_warmup:
                if "--prompt-cache" not in common_args and "--prompt-cache" not in sc_args:
                    cmd_parts.extend(["--prompt-cache", "0"])
                cmd_parts.append("--serve")
                # Fresh cold-start process: 1 tiny warmup request (mmap touch + CUDA graph capture + P0 boost),
                # immediately followed by the measured greedy request, then QUIT.
                cmd_str = (
                    f"{{ printf 'GEN {warmup_max_new} {warmup_tokens}\\n'; "
                    f"printf 'GEN {max_new} '; tr -d '\\r\\n' < {shlex.quote(prompt_file)}; "
                    f"printf '\\nQUIT\\n'; }} | " + " ".join(cmd_parts)
                )
            else:
                cmd_parts.extend(["--max-new", str(max_new), "--tokens", shlex.quote(f"@{prompt_file}")])
                cmd_str = " ".join(cmd_parts)

            run_env = {
                "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                "CUDA_VISIBLE_DEVICES": str(gpu_index),
                **arm_env,
            }
            res = executor.run(cmd_str, env=run_env, timeout=300)
            parsed = (
                parse_serve_output(res.stdout, res.stderr)
                if serve_warmup
                else parse_strata_poly_output(res.stdout, res.stderr)
            )
            sample = RunSample(
                arm=arm,
                pair_idx=pair_idx,
                scenario=sc_name,
                tokens=parsed["tokens"],
                load_s=parsed["load_s"],
                vram_experts=parsed["vram_experts"],
                prompt_tokens=parsed["prompt_tokens"],
                prefill_tok_s=parsed["prefill_tok_s"],
                gen_tokens=parsed["gen_tokens"],
                decode_tok_s=parsed["decode_tok_s"],
                guessed_right=parsed["guessed_right"],
                guessed_total=parsed["guessed_total"],
                returncode=res.returncode,
                stderr_tail=res.stderr[-500:],
            )
            samples.append(sample)
            sc_samples.append(sample)

            # Fail fast after pair 0 finishes if crash, greedy parity mismatch, or VRAM expert split mismatch.
            if pair_idx == 0 and len(sc_samples) == 2:
                br = next(x for x in sc_samples if x.arm == "B")
                cr = next(x for x in sc_samples if x.arm == "C")
                if br.returncode != 0 or cr.returncode != 0:
                    return GateResult(
                        passed=False,
                        stage=2,
                        reason=f"Stage 2 process failed in '{sc_name}' pair 0: B rc={br.returncode}, C rc={cr.returncode}",
                        metrics={"base_stderr": br.stderr_tail, "cand_stderr": cr.stderr_tail},
                    )
                cmp_bc = compare_token_sequences(br.tokens, cr.tokens)
                if not cmp_bc["exact"]:
                    return GateResult(
                        passed=False,
                        stage=2,
                        reason=f"Stage 2 greedy token parity FAILED fast on '{sc_name}' at idx {cmp_bc['first_diff_idx']}",
                        parity={"all_exact": False, "scenarios": {sc_name: {"exact": False, "mismatch": cmp_bc}}},
                    )
                if br.vram_experts is None or cr.vram_experts is None or br.vram_experts != cr.vram_experts:
                    return GateResult(
                        passed=False,
                        stage=2,
                        reason=(
                            f"Stage 2 VRAM routed expert count mismatch on '{sc_name}': "
                            f"B={br.vram_experts} vs C={cr.vram_experts}"
                        ),
                        parity={
                            "all_exact": True,
                            "vram_experts_match": False,
                            "scenarios": {
                                sc_name: {
                                    "exact": True,
                                    "vram_experts_match": False,
                                    "base_vram_experts": list(br.vram_experts) if br.vram_experts else None,
                                    "cand_vram_experts": list(cr.vram_experts) if cr.vram_experts else None,
                                }
                            },
                        },
                    )

    return evaluate_stage2_samples(samples, contract, pairs)
