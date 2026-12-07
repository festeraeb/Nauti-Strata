#!/usr/bin/env python3
"""Reproducible Metal microbenchmark and strata-poly baseline/profile runner."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def run_cmd(cmd: list[str], env: dict[str, str] | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    merged = os.environ.copy()
    if env:
        merged.update(env)
    return subprocess.run(cmd, env=merged, text=True, capture_output=True, check=check)


def parse_single_stderr(stderr: str) -> dict[str, float | int | str]:
    out: dict[str, float | int | str] = {}
    m = re.search(
        r"prompt\s+(\d+)\s+tokens\s+([0-9.]+)\s+tok/s,\s+generated\s+(\d+)\s+tokens\s+([0-9.]+)\s+tok/s\s+\(([^)]+)\)",
        stderr,
    )
    if m:
        read_toks = int(m.group(1))
        pp = float(m.group(2))
        gen_toks = int(m.group(3))
        tg = float(m.group(4))
        out.update(
            {
                "prompt_tokens": read_toks,
                "pp_tok_s": pp,
                "ttft_ms": (1000.0 * read_toks / pp) if pp > 0 else 0.0,
                "generated_tokens": gen_toks,
                "tg_tok_s": tg,
                "finish": m.group(5),
            }
        )
    mg = re.search(r"(\d+)\s+of\s+(\d+)\s+guessed\s+tokens\s+right", stderr)
    if mg:
        right = int(mg.group(1))
        total = int(mg.group(2))
        out["draft_right"] = right
        out["draft_total"] = total
        out["draft_acc_pct"] = (100.0 * right / total) if total > 0 else 0.0
    return out


def parse_batch_stderr(stderr: str) -> dict[str, float | int]:
    out: dict[str, float | int] = {}
    m = re.search(
        r"check-batch:\s+(\d+)\s+prompts\s+read\s+in\s+([0-9.]+)\s+ms,\s+(\d+)\s+steps\s+of\s+(\d+)\s+tokens\s+in\s+([0-9.]+)\s+ms\s+\(([0-9.]+)\s+tok/s\s+together\)",
        stderr,
    )
    if m:
        out.update(
            {
                "batch": int(m.group(1)),
                "read_ms": float(m.group(2)),
                "steps": int(m.group(3)),
                "step_ms": float(m.group(5)),
                "agg_tg_tok_s": float(m.group(6)),
            }
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--src-dir", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--prompts-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--skip-micro", action="store_true")
    args = ap.parse_args()

    build = Path(args.build_dir)
    src = Path(args.src_dir)
    models = Path(args.models_dir)
    prompts = Path(args.prompts_dir)
    strata_poly = str(build / "strata-poly")

    report: dict[str, object] = {"microbenchmarks": {}, "models": {}, "prof_parity": {}}

    if not args.skip_micro:
        micro_cmds = {
            "rt_bench_all": [str(build / "rt_bench"), "all"],
            "rt_bench_dispatch": [str(build / "rt_bench"), "dispatch"],
            "mm_bench": [str(build / "mm_bench")],
            "poly_mm_bench": [str(build / "poly_mm_bench")],
            "poly_mv_bench": [str(build / "poly_mv_bench")],
            "mm_i8_bench": [str(build / "mm_i8_bench")],
            "df2_bench": [str(build / "df2_bench"), str(src / "engine/metal/src/engine/msl")],
            "gdn_chunk_bench": [str(build / "gdn_chunk_bench"), "--check"],
            "gdn_layer_bench": [str(build / "gdn_layer_bench")],
        }
        for name, cmd in micro_cmds.items():
            t0 = time.monotonic()
            res = run_cmd(cmd, check=False)
            report["microbenchmarks"][name] = {
                "rc": res.returncode,
                "elapsed_s": round(time.monotonic() - t0, 3),
                "stdout": res.stdout,
                "stderr": res.stderr,
            }

    q3 = str(models / "Inkling-2-Mini-UD-Q3_K_XL.gguf")
    q2 = str(models / "Inkling-2-Mini-UD-Q2_K_XL.gguf")
    dspark = str(models / "dspark-Inkling-2-Mini-Q8_0.gguf")
    p_sky = str(models / "prompt-sky.ids")
    p_8k = str(prompts / "prompt-8k.ids")
    p_32k = str(prompts / "prompt-32k.ids")

    def run_single(tag: str, model: str, prompt_path: str, ctx: int, extra_args: list[str], extra_env: dict[str, str] | None = None) -> dict[str, object]:
        cmd = [
            strata_poly,
            "--model", model,
            "--max-context", str(ctx),
            "--metal-optimize",
            "--metal-memory", "balanced",
            "--temperature", "0",
            "--max-new", str(args.max_new),
            "--tokens", f"@{prompt_path}",
            *extra_args,
        ]
        res = run_cmd(cmd, env=extra_env, check=True)
        entry = parse_single_stderr(res.stderr)
        entry["tokens"] = res.stdout.strip()
        entry["stderr_raw"] = res.stderr.strip()
        return entry

    # 1. Prof parity & overhead check on Q3_K_XL (sky and 8k)
    with tempfile.TemporaryDirectory() as td:
        for pname, ppath, ctx in [("sky", p_sky, 8192), ("8k", p_8k, 9216)]:
            r0 = run_single(f"q3_{pname}_prof0", q3, ppath, ctx, [])
            j1 = os.path.join(td, f"{pname}_p1.json")
            r1 = run_single(f"q3_{pname}_prof1", q3, ppath, ctx, [], {"STRATA_METAL_PROF": "1", "STRATA_METAL_PROF_JSON": j1})
            j2 = os.path.join(td, f"{pname}_p2.json")
            r2 = run_single(f"q3_{pname}_prof2", q3, ppath, ctx, [], {"STRATA_METAL_PROF": "2", "STRATA_METAL_PROF_JSON": j2})
            parity = (r0["tokens"] == r1["tokens"] == r2["tokens"])
            with open(j1, "r", encoding="utf-8") as f1:
                p1_json = json.load(f1)
            with open(j2, "r", encoding="utf-8") as f2:
                p2_json = json.load(f2)
            report["prof_parity"][pname] = {
                "token_parity": parity,
                "prof0": {k: v for k, v in r0.items() if k != "tokens"},
                "prof1": {k: v for k, v in r1.items() if k != "tokens"},
                "prof2": {k: v for k, v in r2.items() if k != "tokens"},
                "prof1_json": p1_json,
                "prof2_json": p2_json,
            }

        # 2. Q3 single 32k + dspark (default & SINGLE_SYNC=1)
        report["models"]["q3_32k"] = run_single("q3_32k", q3, p_32k, 34000, [])
        for pname, ppath, ctx in [("sky", p_sky, 8192), ("8k", p_8k, 9216)]:
            for sync in ["0", "1"]:
                jpath = os.path.join(td, f"dspark_{pname}_s{sync}.json")
                env = {"STRATA_METAL_PROF": "1", "STRATA_METAL_PROF_JSON": jpath}
                if sync == "1":
                    env["STRATA_SINGLE_SYNC"] = "1"
                r = run_single(f"dspark_{pname}_s{sync}", q3, ppath, ctx, ["--draft-model", dspark], env)
                with open(jpath, "r", encoding="utf-8") as f:
                    r["prof1_json"] = json.load(f)
                report["models"][f"q3_dspark_{pname}_sync{sync}"] = r
        jpath_ds2 = os.path.join(td, "dspark_sky_p2.json")
        r_ds2 = run_single(
            "dspark_sky_sync1_prof2",
            q3,
            p_sky,
            8192,
            ["--draft-model", dspark],
            {"STRATA_SINGLE_SYNC": "1", "STRATA_METAL_PROF": "2", "STRATA_METAL_PROF_JSON": jpath_ds2},
        )
        with open(jpath_ds2, "r", encoding="utf-8") as f:
            r_ds2["prof2_json"] = json.load(f)
        report["models"]["q3_dspark_sky_sync1_prof2"] = r_ds2

        # 3. Q2 single sky & 8k
        for pname, ppath, ctx in [("sky", p_sky, 8192), ("8k", p_8k, 9216)]:
            jpath = os.path.join(td, f"q2_{pname}_p1.json")
            r = run_single(f"q2_{pname}", q2, ppath, ctx, [], {"STRATA_METAL_PROF": "1", "STRATA_METAL_PROF_JSON": jpath})
            with open(jpath, "r", encoding="utf-8") as f:
                r["prof1_json"] = json.load(f)
            report["models"][f"q2_{pname}"] = r

        # 4. Batched --check-batch K for Q3 (sky & 8k) & Q2 (sky)
        batch_matrix = [
            ("q3", q3, "sky", p_sky),
            ("q3", q3, "8k", p_8k),
            ("q2", q2, "sky", p_sky),
        ]
        for mtag, mpath, ptag, ppath in batch_matrix:
            for k in (2, 4, 8):
                jpath = os.path.join(td, f"{mtag}_b{k}_{ptag}.json")
                cmd = [
                    strata_poly,
                    "--model", mpath,
                    "--max-context", "16384",
                    "--metal-optimize",
                    "--metal-memory", "balanced",
                    "--tokens", f"@{ppath}",
                    "--max-new", str(args.max_new),
                    "--batch", str(k),
                    "--check-batch", str(k),
                    "--no-draft",
                ]
                res = run_cmd(cmd, env={"STRATA_METAL_PROF": "1", "STRATA_METAL_PROF_JSON": jpath}, check=False)
                entry = parse_batch_stderr(res.stderr)
                entry["rc"] = res.returncode
                entry["stderr_raw"] = res.stderr.strip()
                if os.path.exists(jpath):
                    with open(jpath, "r", encoding="utf-8") as f:
                        entry["prof1_json"] = json.load(f)
                report["models"][f"{mtag}_batch{k}_{ptag}"] = entry

    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
