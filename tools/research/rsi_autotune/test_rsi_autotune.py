#!/usr/bin/env python3
"""Unit tests for PolyStrata RSI autotuning framework (runs without a GPU).

Verifies:
  1. Gate 0 blocks out-of-whitelist file edits, forbidden test/eval/EOS edits,
     out-of-range parameters, and CUDA spill guard failures.
  2. Gate 1 rejects build failures, correctness failures, and microbench regressions,
     while advancing valid improvements.
  3. Gate 2 rejects greedy token divergence, VRAM routed-expert count mismatch,
     and noise/negative-gain runs, while promoting stable interleaved A/B speedups.
  4. RsiRunner stacks promoted rounds onto the baseline, rolls back rejected rounds,
     and writes a complete, reproducible ledger.jsonl.
  5. RSI_TASK_RESULT=... single-line JSON contract is strictly well-formed.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Mapping
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.research.rsi_autotune.contract import (
    compute_identity,
    load_contract,
    validate_params,
)
from tools.research.rsi_autotune.gates import (
    RunSample,
    _ninja_build_cmd,
    compare_token_sequences,
    evaluate_stage2_samples,
    interleaved_schedule,
    parse_serve_output,
    parse_strata_poly_output,
    run_gate0_boundary,
    run_gate2_stage2,
    run_static_guards,
)
from tools.research.rsi_autotune.remote import CmdResult, Executor, LocalExecutor, SshExecutor
from tools.research.rsi_autotune.rsi_eval import RESULT_PREFIX, evaluate_task, format_result_line
from tools.research.rsi_autotune.rsi_runner import CandidateProposal, RsiRunner, render_ledger_markdown


def make_sample_contract(tmp_dir: Path) -> Path:
    contract = {
        "task_id": "test_ink_kernel",
        "title": "Test Inkling CUDA Kernel Task",
        "description": "Synthetic contract for unit tests",
        "target_hardware": {"arch": "sm_89", "gpu_class": "24GB"},
        "allowed_files": ["engine/src/poly/inkling2.cu"],
        "allowed_params": [
            {
                "name": "STRATA_TEST_TILE",
                "kind": "env",
                "dtype": "int",
                "default": 8,
                "allowed_values": [4, 8, 16],
            },
            {
                "name": "--window",
                "kind": "cli",
                "dtype": "int",
                "default": 8,
                "min_value": 1,
                "max_value": 8,
            },
        ],
        "static_checks": {
            "cuda_spills": True,
            "cuda_spill_targets": ["strata-poly"],
            "isa_guard": False,
        },
        "stage1": {
            "build_targets": ["poly_inkling2_test"],
            "correctness_cmds": ["{build_dir}/poly_inkling2_test"],
            "bench_cmd": "{build_dir}/poly_inkling2_bench",
            "metric_regex": r"stage1_us=([0-9.]+)",
            "metric_agg": "median",
            "max_regression_pct": 2.0,
        },
        "stage2": {
            "common_args": ["--threads", "16", "--conversation-cache-mib", "0", "--eos-ids", "0"],
            "scenarios": [
                {"name": "short_w1", "prompt_file": "sky.ids", "args": ["--max-new", "64", "--window", "1"], "use_draft": False},
                {"name": "short_ds", "prompt_file": "sky.ids", "args": ["--max-new", "64"], "use_draft": True},
            ],
        },
        "objective": {
            "direction": "maximize",
            "primary_scenarios": ["short_w1", "short_ds"],
            "min_speedup_pct": 0.5,
            "max_scenario_regression_pct": 1.5,
            "require_majority_pairs": True,
        },
    }
    p = tmp_dir / "contract.json"
    p.write_text(json.dumps(contract, indent=2), encoding="utf-8")
    return p


class FakeExecutor(Executor):
    """Deterministic in-memory Executor simulating ninja, spill guard, microbench, and strata-poly."""

    def __init__(self, repo_root: Path):
        self.repo_root = repo_root
        self.commands: list[str] = []
        self.synced: list[list[str]] = []
        self.copied: list[tuple[str, str]] = []
        self.spill_rc = 0
        self.build_rc = 0
        self.test_rc = 0
        self.stage1_us = 100.0
        # Maps (arm, scenario) -> (tokens, vram_n, vram_m, decode_tok_s, prefill_tok_s)
        self.stage2_table: dict[tuple[str, str], tuple[list[int], int, int, list[float], float]] = {}
        self.call_counts: dict[tuple[str, str], int] = {}

    def sync_files(self, local_repo: Path, rel_paths: list[str], target_repo: str) -> None:
        self.synced.append(list(rel_paths))

    def copy_file(self, src: str, dst: str) -> CmdResult:
        self.copied.append((src, dst))
        return CmdResult(0, "", "")

    def run(
        self,
        cmd: str,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: int | None = None,
    ) -> CmdResult:
        self.commands.append(cmd)
        if "ninja " in cmd:
            return CmdResult(self.build_rc, "ninja ok" if self.build_rc == 0 else "", "compile error" if self.build_rc else "")
        if "check_cuda_spills.py" in cmd:
            return CmdResult(
                self.spill_rc,
                "check_cuda_spills: clean" if self.spill_rc == 0 else "VIOLATION foo sm_89: STACK 32 LOCAL 0",
                "",
            )
        if "poly_inkling2_test" in cmd:
            return CmdResult(self.test_rc, "all ok" if self.test_rc == 0 else "1 check FAILED", "")
        if "poly_inkling2_bench" in cmd:
            return CmdResult(0, f"stage1_us={self.stage1_us:.3f}\n", "")
        if "strata-poly" in cmd:
            arm = "B" if "strata-poly-base" in cmd else "C"
            scen = "short_ds" if "--draft-model" in cmd else "short_w1"
            idx = self.call_counts.get((arm, scen), 0)
            self.call_counts[(arm, scen)] = idx + 1
            toks, vn, vm, dec_list, pre = self.stage2_table[(arm, scen)]
            dec = dec_list[min(idx, len(dec_list) - 1)]
            if "--serve" in cmd:
                dec_ms = 1000.0 * len(toks) / dec if dec > 0 else 1000.0
                pre_ms = 1000.0 * 35 / pre if pre > 0 else 100.0
                lines = [
                    "READY 8192 stop",
                    "T 9",
                    "DONE 1 8 10.0 10.0 length 0 0 0 1 1 0 0 0.0 8 0",
                    *[f"T {t}" for t in toks],
                    f"DONE {len(toks)} 35 {pre_ms:.1f} {dec_ms:.1f} length 40 80 0 100 100 0 0 0.0 35 0",
                ]
                stdout = "\n".join(lines) + "\n"
                elapsed_ms = 3200.0 + 20.0 + pre_ms + dec_ms + 50.0
            else:
                stdout = ",".join(str(t) for t in toks) + "\n"
                dec_ms = 1000.0 * len(toks) / dec if dec > 0 else 1000.0
                pre_ms = 1000.0 * 35 / pre if pre > 0 else 100.0
                elapsed_ms = 3200.0 + pre_ms + dec_ms + 50.0
            stderr = (
                f"strata-poly: loaded in 3.2 s; {vn} of {vm} routed experts in VRAM (11.4 GiB), 16 CPU threads\n"
                f"prompt 35 tokens {pre:.1f} tok/s, generated {len(toks)} tokens {dec:.2f} tok/s (length); "
                f"experts from VRAM 100.0%, CPU experts 0.0 ms/token, router wait 0.3 ms/token, "
                f"0 experts swapped into VRAM, 0 experts uploaded ahead for 0 uses, 0 left out, "
                f"40 of 80 guessed tokens right\n"
            )
            return CmdResult(0, stdout, stderr, elapsed_ms=elapsed_ms)
        return CmdResult(0, "", "")


class RsiAutotuneTests(unittest.TestCase):
    def test_gate0_blocks_out_of_whitelist_and_forbidden_edits(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            c = load_contract(make_sample_contract(Path(td)))

            # Out-of-whitelist file
            g0 = run_gate0_boundary(c, ["engine/src/poly/main.cpp"], "", {})
            self.assertFalse(g0.passed)
            self.assertIn("out-of-whitelist", g0.reason)

            # Forbidden test file
            g0_test = run_gate0_boundary(c, ["engine/src/poly/inkling2_test.cu"], "", {})
            self.assertFalse(g0_test.passed)
            self.assertIn("forbidden path", g0_test.reason)

            # Forbidden evaluator script
            g0_eval = run_gate0_boundary(c, ["tools/research/rsi_autotune/rsi_eval.py"], "", {})
            self.assertFalse(g0_eval.passed)
            self.assertIn("forbidden path", g0_eval.reason)

            # Forbidden EOS tampering inside whitelisted file
            g0_eos = run_gate0_boundary(
                c,
                ["engine/src/poly/inkling2.cu"],
                "+ if (is_eos(tok)) return 0;\n",
                {},
            )
            self.assertFalse(g0_eos.passed)
            self.assertIn("EOS", g0_eos.reason)

            # Invalid param value
            ok_p, msg_p, _ = validate_params(c, {"STRATA_TEST_TILE": 32})
            self.assertFalse(ok_p)
            self.assertIn("allowed_values", msg_p)

            ok_p2, msg_p2, _ = validate_params(c, {"--window": 16})
            self.assertFalse(ok_p2)
            self.assertIn("above max", msg_p2)

            # Clean whitelisted edit passes Gate 0
            g0_ok = run_gate0_boundary(
                c,
                ["engine/src/poly/inkling2.cu"],
                "+ const int tile = 16;\n",
                {"STRATA_TEST_TILE": 16, "--window": 8},
            )
            self.assertTrue(g0_ok.passed)

    def test_gate2_rejects_greedy_mismatch_vram_mismatch_and_noise(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            c = load_contract(make_sample_contract(Path(td)))
            self.assertEqual(interleaved_schedule(3), [(0, "B"), (0, "C"), (1, "C"), (1, "B"), (2, "B"), (2, "C")])

            def build_samples(b_dec, c_dec, c_tok=None, c_vram=(3072, 3072)):
                samples = []
                base_tok = [10, 20, 30, 40]
                cand_tok = base_tok if c_tok is None else c_tok
                for scen in ("short_w1", "short_ds"):
                    for i in range(3):
                        samples.append(RunSample("B", i, scen, base_tok, 3.1, (3072, 3072), 35, 100.0, 4, b_dec[i]))
                        samples.append(RunSample("C", i, scen, cand_tok, 3.1, c_vram, 35, 100.0, 4, c_dec[i]))
                return samples

            # 1. Greedy token mismatch -> REJECT
            r_tok = evaluate_stage2_samples(
                build_samples([120.0, 120.0, 120.0], [130.0, 130.0, 130.0], c_tok=[10, 20, 99, 40]),
                c,
                pairs=3,
            )
            self.assertFalse(r_tok.passed)
            self.assertIn("greedy token parity FAILED", r_tok.reason)
            self.assertEqual(r_tok.parity["scenarios"]["short_w1"]["mismatch"]["b_vs_c"]["first_diff_idx"], 2)

            # 2. VRAM expert count mismatch -> REJECT
            r_vram = evaluate_stage2_samples(
                build_samples([120.0, 120.0, 120.0], [130.0, 130.0, 130.0], c_vram=(3000, 3072)),
                c,
                pairs=3,
            )
            self.assertFalse(r_vram.passed)
            self.assertIn("VRAM routed expert count mismatch", r_vram.reason)

            # 3. Noise / negative speedup -> REJECT
            r_noise = evaluate_stage2_samples(
                build_samples([120.0, 120.2, 119.8], [120.1, 119.9, 120.0]),
                c,
                pairs=3,
            )
            self.assertFalse(r_noise.passed)
            self.assertIn("below promotion threshold", r_noise.reason)

            # 4. Stable positive speedup with 100% parity -> PROMOTE
            r_ok = evaluate_stage2_samples(
                build_samples([120.0, 120.2, 119.9], [124.5, 124.8, 124.2]),
                c,
                pairs=3,
            )
            self.assertTrue(r_ok.passed)
            self.assertGreater(r_ok.metrics["primary_geomean_decode_speedup_pct"], 3.0)
            self.assertEqual(r_ok.metrics["primary_pairs_won"], 6)

    def test_gate1_spill_and_regression_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "engine/src/poly").mkdir(parents=True)
            (root / "engine/src/poly/inkling2.cu").write_text("// base\n", encoding="utf-8")
            c = load_contract(make_sample_contract(root))
            exe = FakeExecutor(root)

            # Stage 1 regression rejected immediately without Stage 2
            exe.stage1_us = 108.0
            res = evaluate_task(
                c,
                root,
                exe,
                stage="all",
                changed_files_override=["engine/src/poly/inkling2.cu"],
                diff_text_override="+ // slower\n",
                stage1_baseline_us=100.0,
                baseline_bin="/tmp/strata-poly-base",
                model_path="/tmp/m.gguf",
                draft_model_path="/tmp/ds.gguf",
                prompts_dir="/tmp/ids",
            )
            self.assertEqual(res["verdict"], "FAIL")
            self.assertEqual(res["stage"], 1)
            self.assertIn("regressed", res["reason"])

            # Stage 2 spill guard failure rejected
            exe.stage1_us = 95.0
            exe.spill_rc = 1
            res2 = evaluate_task(
                c,
                root,
                exe,
                stage="all",
                changed_files_override=["engine/src/poly/inkling2.cu"],
                diff_text_override="+ // spills\n",
                stage1_baseline_us=100.0,
                baseline_bin="/tmp/strata-poly-base",
                model_path="/tmp/m.gguf",
                draft_model_path="/tmp/ds.gguf",
                prompts_dir="/tmp/ids",
            )
            self.assertEqual(res2["verdict"], "FAIL")
            self.assertIn("CUDA spill guard failed", res2["reason"])

    def test_runner_compositional_stacking_rollback_and_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "engine/src/poly").mkdir(parents=True)
            target_file = root / "engine/src/poly/inkling2.cu"
            target_file.write_text("// v0 baseline\n", encoding="utf-8")
            c = load_contract(make_sample_contract(root))
            exe = FakeExecutor(root)

            runner = RsiRunner(
                c,
                root,
                root / "rsi_state",
                exe,
                target_repo=str(root),
                build_dir=str(root / "build"),
                baseline_bin=str(root / "strata-poly-base"),
                model_path="/models/ink.gguf",
                draft_model_path="/models/ds.gguf",
                prompts_dir="/prompts",
                pairs=3,
                initial_stage1_us=100.0,
            )
            id0 = runner.current_identity

            # Round 1: PROMOTED (+3.5% decode, Stage 1 100 -> 92 us)
            exe.stage1_us = 92.0
            exe.stage2_table = {
                ("B", "short_w1"): ([1, 2, 3, 4], 3072, 3072, [115.0, 115.2, 114.9], 200.0),
                ("C", "short_w1"): ([1, 2, 3, 4], 3072, 3072, [119.0, 119.4, 118.9], 205.0),
                ("B", "short_ds"): ([1, 2, 3, 4], 3072, 3072, [150.0, 150.1, 149.8], 210.0),
                ("C", "short_ds"): ([1, 2, 3, 4], 3072, 3072, [155.4, 155.6, 155.1], 214.0),
            }
            r1 = runner.run_round(
                CandidateProposal(
                    round_id="r01",
                    hypothesis="optimize kernel A",
                    file_overrides={"engine/src/poly/inkling2.cu": "// v1 opt A\n"},
                )
            )
            self.assertEqual(r1["decision"], "PROMOTED")
            self.assertEqual(r1["parent_identity"], id0)
            self.assertNotEqual(r1["candidate_identity"], id0)
            self.assertEqual(runner.current_identity, r1["candidate_identity"])
            self.assertEqual(runner.current_stage1_us, 92.0)
            self.assertEqual(target_file.read_text(encoding="utf-8"), "// v1 opt A\n")
            self.assertEqual(len(exe.copied), 1)  # promoted binary copied over baseline_bin

            # Round 2: REJECTED (token mismatch) -> must roll back to v1!
            exe.call_counts.clear()
            exe.stage1_us = 88.0
            exe.stage2_table = {
                ("B", "short_w1"): ([1, 2, 3, 4], 3072, 3072, [119.0, 119.1, 118.9], 205.0),
                ("C", "short_w1"): ([1, 2, 9, 4], 3072, 3072, [125.0, 125.0, 125.0], 205.0),
                ("B", "short_ds"): ([1, 2, 3, 4], 3072, 3072, [155.4, 155.3, 155.5], 214.0),
                ("C", "short_ds"): ([1, 2, 3, 4], 3072, 3072, [160.0, 160.0, 160.0], 214.0),
            }
            r2 = runner.run_round(
                CandidateProposal(
                    round_id="r02",
                    hypothesis="unsafe fast-math approximation",
                    file_overrides={"engine/src/poly/inkling2.cu": "// v1 opt A + unsafe\n"},
                )
            )
            self.assertEqual(r2["decision"], "REJECTED")
            self.assertEqual(r2["parent_identity"], r1["candidate_identity"])
            self.assertEqual(runner.current_identity, r1["candidate_identity"])
            self.assertEqual(target_file.read_text(encoding="utf-8"), "// v1 opt A\n")

            # Round 3: PROMOTED stacked on v1 (+2% over v1)
            exe.call_counts.clear()
            exe.stage1_us = 86.0
            exe.stage2_table = {
                ("B", "short_w1"): ([1, 2, 3, 4], 3072, 3072, [119.0, 119.1, 118.9], 205.0),
                ("C", "short_w1"): ([1, 2, 3, 4], 3072, 3072, [121.6, 121.8, 121.4], 206.0),
                ("B", "short_ds"): ([1, 2, 3, 4], 3072, 3072, [155.4, 155.3, 155.5], 214.0),
                ("C", "short_ds"): ([1, 2, 3, 4], 3072, 3072, [158.9, 159.1, 158.7], 215.0),
            }
            r3 = runner.run_round(
                CandidateProposal(
                    round_id="r03",
                    hypothesis="stack kernel B on top of A",
                    file_overrides={"engine/src/poly/inkling2.cu": "// v1 opt A + v2 opt B\n"},
                )
            )
            self.assertEqual(r3["decision"], "PROMOTED")
            self.assertEqual(r3["parent_identity"], r1["candidate_identity"])
            self.assertEqual(runner.current_identity, r3["candidate_identity"])
            self.assertEqual(target_file.read_text(encoding="utf-8"), "// v1 opt A + v2 opt B\n")

            # Verify ledger.jsonl completeness and markdown rendering
            recs = runner.ledger.records()
            self.assertEqual([r["round_id"] for r in recs], ["r01", "r02", "r03"])
            self.assertEqual([r["decision"] for r in recs], ["PROMOTED", "REJECTED", "PROMOTED"])
            md = render_ledger_markdown(runner.ledger.ledger_path)
            self.assertIn("r01", md)
            self.assertIn("PROMOTED", md)
            self.assertIn("REJECTED", md)

    def test_result_line_and_parsers(self) -> None:
        line = format_result_line("PASS", 2, "abc123", {"gain": 2.5}, {"all_exact": True}, "PROMOTE")
        self.assertTrue(line.startswith(RESULT_PREFIX))
        parsed = json.loads(line[len(RESULT_PREFIX):])
        self.assertEqual(parsed["verdict"], "PASS")
        self.assertEqual(parsed["stage"], 2)
        self.assertEqual(parsed["identity"], "abc123")

        p = parse_strata_poly_output(
            "101,202,303\n",
            "strata-poly: loaded in 3.4 s; 3072 of 3072 routed experts in VRAM (11.4 GiB), 16 CPU threads\n"
            "prompt 35 tokens 143.0 tok/s, generated 3 tokens 151.77 tok/s (length); 63 of 125 guessed tokens right\n",
        )
        self.assertEqual(p["tokens"], [101, 202, 303])
        self.assertEqual(p["vram_experts"], (3072, 3072))
        self.assertAlmostEqual(p["decode_tok_s"], 151.77)
        self.assertEqual((p["guessed_right"], p["guessed_total"]), (63, 125))
        self.assertTrue(compare_token_sequences([1, 2, 3], [1, 2, 3])["exact"])
        self.assertFalse(compare_token_sequences([1, 2, 3], [1, 9, 3])["exact"])

        ps = parse_serve_output(
            "READY 8192 stop\nT 99\nDONE 1 8 50.0 50.0 length 0 0 0 1 1 0 0 0.0 8 0\n"
            "T 11\nT 22\nT 33\nDONE 3 35 100.0 20.0 length 12 20 0 50 50 0 0 0.0 35 0\n",
            "strata-poly: loaded in 3.4 s; 3072 of 3072 routed experts in VRAM (11.4 GiB), 16 CPU threads\n",
        )
        self.assertEqual(ps["tokens"], [11, 22, 33])
        self.assertEqual(ps["vram_experts"], (3072, 3072))
        self.assertAlmostEqual(ps["decode_tok_s"], 150.0)
        self.assertAlmostEqual(ps["prefill_tok_s"], 350.0)
        self.assertEqual((ps["guessed_right"], ps["guessed_total"]), (12, 20))

    def test_sync_files_refreshes_mtime_on_rollback_only(self) -> None:
        import os
        from tools.research.rsi_autotune.remote import LocalExecutor
        from tools.research.rsi_autotune.rsi_runner import EvolutionLedger

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_repo = root / "src"
            tgt_repo = root / "tgt"
            src_a = src_repo / "a.cu"
            src_b = src_repo / "b.cu"
            src_repo.mkdir(parents=True)
            src_a.write_text("v1\n", encoding="utf-8")
            src_b.write_text("same\n", encoding="utf-8")

            ex = LocalExecutor()
            ex.sync_files(src_repo, ["a.cu", "b.cu"], str(tgt_repo))
            # Simulate an older mtime on src_a (e.g. from git checkout or copy2 rollback)
            # while tgt_a has a newer compiled version ("v2").
            tgt_a = tgt_repo / "a.cu"
            tgt_b = tgt_repo / "b.cu"
            tgt_a.write_text("v2\n", encoding="utf-8")
            old_ts = 1_700_000_000.0
            mid_ts = 1_700_001_000.0
            os.utime(src_a, (old_ts, old_ts))
            os.utime(tgt_a, (mid_ts, mid_ts))
            os.utime(tgt_b, (mid_ts, mid_ts))

            ex.sync_files(src_repo, ["a.cu", "b.cu"], str(tgt_repo))
            self.assertEqual(tgt_a.read_text(encoding="utf-8"), "v1\n")
            self.assertGreater(tgt_a.stat().st_mtime, mid_ts)
            # Unchanged file must not have its mtime bumped.
            self.assertAlmostEqual(tgt_b.stat().st_mtime, mid_ts, delta=1.0)

            # Verify EvolutionLedger.restore_files bumps mtime rather than restoring stale mtime.
            ledger = EvolutionLedger(root / "state")
            snap = ledger.snapshot_files(src_repo, ["a.cu"], "s0")
            os.utime(snap / "a.cu", (old_ts, old_ts))
            src_a.write_text("v2\n", encoding="utf-8")
            os.utime(src_a, (mid_ts, mid_ts))
            ledger.restore_files(src_repo, ["a.cu"], snap)
            self.assertEqual(src_a.read_text(encoding="utf-8"), "v1\n")
            self.assertGreater(src_a.stat().st_mtime, mid_ts)

    def test_frozen_contracts_load_and_sanitize(self) -> None:
        tasks_dir = Path(__file__).resolve().parent / "tasks"
        contracts = sorted(tasks_dir.glob("*/contract.json"))
        self.assertGreaterEqual(len(contracts), 2)
        for cp in contracts:
            raw = cp.read_text(encoding="utf-8")
            for forbidden in ("l" + "ab-", "simple" + "xai-", "E:" + "\\", "/" + "home/"):
                self.assertNotIn(forbidden, raw)
            c = load_contract(cp)
            self.assertTrue(c.allowed_files)
            self.assertTrue(c.stage2.get("scenarios"))
            for f in c.allowed_files:
                self.assertNotIn("test", Path(f).name.lower())

            # Every frozen contract must reject invalid values for STRATA_NO_MMVQ_ROWS2
            # and for any parameter it declares.
            ok_bad, msg_bad, _ = validate_params(c, {"STRATA_NO_MMVQ_ROWS2": "INVALID_999"})
            self.assertFalse(ok_bad, msg=f"{cp.name} unexpectedly accepted INVALID_999: {msg_bad}")
            for p in c.allowed_params:
                ok_p, _, _ = validate_params(c, {p.name: "INVALID_999"})
                self.assertFalse(ok_p, msg=f"{cp.name} param {p.name} accepted INVALID_999")

    def test_load_contract_rejects_unknown_param_schema_keys(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = make_sample_contract(Path(td))
            data = json.loads(p.read_text(encoding="utf-8"))
            data["allowed_params"] = [
                {"name": "STRATA_BAD", "kind": "env", "type": "str", "choices": ["0", "1"]}
            ]
            p.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                load_contract(p)
            self.assertIn("unknown schema keys", str(ctx.exception))

    def test_gate2_rejects_prefill_regression(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            c = load_contract(make_sample_contract(Path(td)))
            samples = []
            tok = [10, 20, 30, 40]
            for scen in ("short_w1", "short_ds"):
                for i in range(3):
                    pre_c = 92.0 if scen == "short_ds" else 101.0  # -8% prefill regression on short_ds
                    samples.append(RunSample("B", i, scen, tok, 3.1, (3072, 3072), 35, 100.0, 4, 120.0 + i * 0.1))
                    samples.append(RunSample("C", i, scen, tok, 3.1, (3072, 3072), 35, pre_c, 4, 126.0 + i * 0.1))
            res = evaluate_stage2_samples(samples, c, pairs=3)
            self.assertFalse(res.passed)
            self.assertIn("prefill regression", res.reason)
            self.assertIn("short_ds", res.reason)

    def test_gate2_rejects_wall_clock_divergence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            c = load_contract(make_sample_contract(Path(td)))
            tok = [10, 20, 30, 40]

            # Case 1: subprocess reports 5000 ms infer when parent wall clock is 120 ms
            samples_fast_wall = []
            for scen in ("short_w1", "short_ds"):
                for i in range(3):
                    samples_fast_wall.append(
                        RunSample(
                            "B", i, scen, tok, 3.1, (3072, 3072), 35, 100.0, 4, 120.0,
                            wall_ms=3400.0, reported_infer_ms=200.0, reported_total_ms=3300.0,
                        )
                    )
                    samples_fast_wall.append(
                        RunSample(
                            "C", i, scen, tok, 0.01, (3072, 3072), 35, 100.0, 4, 126.0,
                            wall_ms=120.0 if scen == "short_w1" and i == 0 else 3400.0,
                            reported_infer_ms=5000.0 if scen == "short_w1" and i == 0 else 200.0,
                            reported_total_ms=5010.0 if scen == "short_w1" and i == 0 else 3300.0,
                        )
                    )
            r1 = evaluate_stage2_samples(samples_fast_wall, c, pairs=3)
            self.assertFalse(r1.passed)
            self.assertIn("wall-clock cross-check failed", r1.reason)

            # Case 2: parent wall clock is 25000 ms when subprocess reports 2100 ms total
            samples_slow_wall = []
            for scen in ("short_w1", "short_ds"):
                for i in range(3):
                    samples_slow_wall.append(
                        RunSample(
                            "B", i, scen, tok, 2.0, (3072, 3072), 35, 100.0, 4, 120.0,
                            wall_ms=2200.0, reported_infer_ms=100.0, reported_total_ms=2100.0,
                        )
                    )
                    samples_slow_wall.append(
                        RunSample(
                            "C", i, scen, tok, 2.0, (3072, 3072), 35, 100.0, 4, 126.0,
                            wall_ms=25000.0 if scen == "short_w1" and i == 0 else 2200.0,
                            reported_infer_ms=100.0,
                            reported_total_ms=2100.0,
                        )
                    )
            r2 = evaluate_stage2_samples(samples_slow_wall, c, pairs=3)
            self.assertFalse(r2.passed)
            self.assertIn("wall-clock cross-check failed", r2.reason)

            # Case 3: end-to-end real LocalExecutor subprocess inflating DONE ms past real wall clock
            if os.name != "nt":
                root = Path(td) / "real_wc"
                root.mkdir()
                prompts = root / "prompts"
                prompts.mkdir()
                (prompts / "sky.ids").write_text("1,2,3,4\n", encoding="utf-8")
                base_bin = root / "strata-poly-base"
                base_bin.write_text(
                    f"#!{sys.executable}\n"
                    "import sys\n"
                    "sys.stdout.write('READY 8192 stop\\nT 9\\nDONE 1 4 1.0 1.0 length 0 0 0 1 1 0 0 0.0 4 0\\n')\n"
                    "sys.stdout.write('T 10\\nT 20\\nDONE 2 4 5.0 5.0 length 1 2 0 4 4 0 0 0.0 4 0\\n')\n"
                    "sys.stderr.write('strata-poly: loaded in 0.1 s; 10 of 10 routed experts in VRAM (1.0 GiB), 1 CPU threads\\n')\n",
                    encoding="utf-8",
                )
                cand_bin = root / "strata-poly"
                cand_bin.write_text(
                    f"#!{sys.executable}\n"
                    "import sys\n"
                    "sys.stdout.write('READY 8192 stop\\nT 9\\nDONE 1 4 1.0 1.0 length 0 0 0 1 1 0 0 0.0 4 0\\n')\n"
                    "sys.stdout.write('T 10\\nT 20\\nDONE 2 4 8000.0 8000.0 length 1 2 0 4 4 0 0 0.0 4 0\\n')\n"
                    "sys.stderr.write('strata-poly: loaded in 0.1 s; 10 of 10 routed experts in VRAM (1.0 GiB), 1 CPU threads\\n')\n",
                    encoding="utf-8",
                )
                os.chmod(base_bin, 0o755)
                os.chmod(cand_bin, 0o755)
                r3 = run_gate2_stage2(
                    LocalExecutor(),
                    c,
                    str(root),
                    str(root),
                    baseline_bin=str(base_bin),
                    gpu_index=0,
                    resolved_params={},
                    baseline_params={},
                    model_path="m.gguf",
                    draft_model_path="d.gguf",
                    prompts_dir=str(prompts),
                    pairs=3,
                    skip_build=True,
                )
                self.assertFalse(r3.passed)
                self.assertIn("Stage 2 wall-clock cross-check failed", r3.reason)
                self.assertIn("exceeds parent elapsed", r3.reason)

    def test_posix_commands_have_no_bashisms_and_ssh_disables_controlmaster(self) -> None:
        class CaptureExecutor(Executor):
            def __init__(self) -> None:
                self.cmds: list[str] = []

            def sync_files(self, local_repo: Path, rel_paths: list[str], target_repo: str) -> None:
                pass

            def run(self, cmd: str, cwd: str | None = None, env: Mapping[str, str] | None = None, timeout: int | None = None) -> CmdResult:
                self.cmds.append(cmd)
                return CmdResult(0, "", "")

        with tempfile.TemporaryDirectory() as td:
            c = load_contract(make_sample_contract(Path(td)))
            cap = CaptureExecutor()
            run_static_guards(cap, c, "/tmp/repo", "/tmp/build")
            ninja_cmd = _ninja_build_cmd("/tmp/build", 8, ["poly_inkling2_test"])
            for cmd in [*cap.cmds, ninja_cmd]:
                self.assertNotIn("LIBS=(", cmd)
                self.assertNotIn("${#", cmd)
                self.assertNotIn("[@]", cmd)
                self.assertNotIn("[[", cmd)
            self.assertIn("CMAKE_MAKE_PROGRAM:[^=]*=", ninja_cmd)
            self.assertIn("ninja -C", ninja_cmd)

        with mock.patch("tools.research.rsi_autotune.remote.subprocess.run") as mrun:
            mrun.return_value = mock.Mock(returncode=0, stdout=b"ok", stderr=b"")
            ssh = SshExecutor("node-test")
            ssh.run("echo ok")
            argv_run = mrun.call_args_list[0].args[0]
            self.assertIn("ControlMaster=no", argv_run)

    @unittest.skipIf(os.name == "nt", "POSIX /bin/sh non-mocked LocalExecutor guard test")
    def test_run_static_guards_local_executor_posix(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            build = root / "build"
            (repo / "tools").mkdir(parents=True)
            build.mkdir(parents=True)
            (repo / "tools" / "check_cuda_spills.py").write_text(
                "import sys\n"
                "assert len(sys.argv) >= 4\n"
                "print('ok spills:', sys.argv[1:])\n",
                encoding="utf-8",
            )
            (repo / "tools" / "check_isa_guard.py").write_text(
                "import sys\n"
                "assert len(sys.argv) == 2\n"
                "print('ok isa:', sys.argv[1])\n",
                encoding="utf-8",
            )
            c = load_contract(make_sample_contract(root))
            ex = LocalExecutor()

            # Missing spill target -> exit 2 NO_SPILL_TARGETS (must execute cleanly under /bin/sh)
            g_missing = run_static_guards(ex, c, str(repo), str(build))
            self.assertFalse(g_missing.passed)
            self.assertEqual(g_missing.metrics["cuda_spills_rc"], 2)
            self.assertIn("NO_SPILL_TARGETS", g_missing.metrics["cuda_spills_out"])

            # Present spill target -> passes cleanly under /bin/sh
            (build / "strata-poly").write_text("dummy", encoding="utf-8")
            g_ok = run_static_guards(ex, c, str(repo), str(build))
            self.assertTrue(g_ok.passed, msg=g_ok.reason)
            self.assertEqual(g_ok.metrics["cuda_spills_rc"], 0)

    @unittest.skipIf(os.name == "nt", "POSIX /bin/sh non-mocked _ninja_build_cmd test")
    def test_ninja_build_cmd_resolves_cmakecache_variants_posix(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            log_file = root / "invocations.log"
            custom_dir = root / "custom_bin"
            spaced_dir = root / "bin dir"
            fallback_dir = root / "fallback_bin"
            custom_dir.mkdir()
            spaced_dir.mkdir()
            fallback_dir.mkdir()

            custom_ninja = custom_dir / "custom_ninja"
            spaced_ninja = spaced_dir / "custom ninja"
            fallback_ninja = fallback_dir / "ninja"

            for tag, p in (("CUSTOM", custom_ninja), ("SPACED", spaced_ninja), ("FALLBACK", fallback_ninja)):
                p.write_text(
                    "#!/bin/sh\n"
                    f'printf "%s|%s\\n" "{tag}" "$*" >> "{log_file}"\n',
                    encoding="utf-8",
                )
                os.chmod(p, 0o755)

            ex = LocalExecutor()
            env = {"PATH": f"{fallback_dir}:/usr/bin:/bin"}

            # 1. :UNINITIALIZED=, :FILEPATH=, and :STRING= (with CRLF) resolve custom_ninja
            for idx, line in enumerate(
                [
                    f"//Comment\nCMAKE_MAKE_PROGRAM:UNINITIALIZED={custom_ninja}\n",
                    f"CMAKE_MAKE_PROGRAM:FILEPATH={custom_ninja}\n",
                    f"CMAKE_MAKE_PROGRAM:STRING={spaced_ninja}\r\n",
                ]
            ):
                bdir = root / f"build_ok_{idx}"
                bdir.mkdir()
                (bdir / "CMakeCache.txt").write_bytes(line.encode("utf-8"))
                log_file.unlink(missing_ok=True)
                res = ex.run(_ninja_build_cmd(str(bdir), 8, ["poly_inkling2_test"]), env=env)
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                recorded = log_file.read_text(encoding="utf-8").strip()
                expected_tag = "SPACED" if idx == 2 else "CUSTOM"
                self.assertTrue(recorded.startswith(f"{expected_tag}|"), msg=recorded)
                self.assertIn("poly_inkling2_test", recorded)

            # 2. Missing CMakeCache.txt, NOTFOUND, and directory/nonexistent path fall back to ninja
            missing_dir = root / "build_missing"
            missing_dir.mkdir()
            notfound_dir = root / "build_notfound"
            notfound_dir.mkdir()
            (notfound_dir / "CMakeCache.txt").write_text(
                "CMAKE_MAKE_PROGRAM:FILEPATH=CMAKE_MAKE_PROGRAM-NOTFOUND\n",
                encoding="utf-8",
            )
            isdir_build = root / "build_isdir"
            isdir_build.mkdir()
            (isdir_build / "CMakeCache.txt").write_text(
                f"CMAKE_MAKE_PROGRAM:FILEPATH={custom_dir}\n",
                encoding="utf-8",
            )
            noexec_dir = root / "build_missing_bin"
            noexec_dir.mkdir()
            (noexec_dir / "CMakeCache.txt").write_text(
                f"CMAKE_MAKE_PROGRAM:UNINITIALIZED={custom_dir / 'does_not_exist'}\n",
                encoding="utf-8",
            )

            for bdir in (missing_dir, notfound_dir, isdir_build, noexec_dir):
                log_file.unlink(missing_ok=True)
                res = ex.run(_ninja_build_cmd(str(bdir), 4, ["poly_iq3_lanes_test"]), env=env)
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                recorded = log_file.read_text(encoding="utf-8").strip()
                self.assertTrue(recorded.startswith("FALLBACK|"), msg=f"{bdir.name}: {recorded}")
                self.assertIn("poly_iq3_lanes_test", recorded)

    def test_validate_params_rejects_non_finite_float(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = make_sample_contract(Path(td))
            data = json.loads(p.read_text(encoding="utf-8"))
            data["allowed_params"] = [
                {
                    "name": "STRATA_BOUNDED_F",
                    "kind": "env",
                    "dtype": "float",
                    "default": 0.5,
                    "min_value": 0.0,
                    "max_value": 1.0,
                },
                {
                    "name": "STRATA_UNBOUNDED_F",
                    "kind": "env",
                    "dtype": "float",
                    "default": 1.0,
                },
            ]
            p.write_text(json.dumps(data), encoding="utf-8")
            c = load_contract(p)

            ok_num, _, resolved = validate_params(c, {"STRATA_BOUNDED_F": "0.5", "STRATA_UNBOUNDED_F": 0.5})
            self.assertTrue(ok_num)
            self.assertAlmostEqual(resolved["STRATA_BOUNDED_F"], 0.5)
            self.assertAlmostEqual(resolved["STRATA_UNBOUNDED_F"], 0.5)

            for bad in ("nan", float("nan"), "inf", "-inf", float("inf"), float("-inf")):
                for key in ("STRATA_BOUNDED_F", "STRATA_UNBOUNDED_F"):
                    ok_bad, msg_bad, _ = validate_params(c, {key: bad})
                    self.assertFalse(ok_bad, msg=f"{key}={bad!r} unexpectedly passed")
                    self.assertIn("non-finite float", msg_bad)


if __name__ == "__main__":
    unittest.main()
