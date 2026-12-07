"""Tier 3: 20 pairwise cross-feature E2E combination tests."""
from __future__ import annotations

import base64
import os
import re
import struct
import subprocess
import sys
import threading
import time
from unittest import mock

import numpy as np
import pytest

from e2e_overnight.harnesses import (
    BoundedRamPressure,
    OsShmRegion,
    SparseLogitsTrace,
    TelemetrySampler,
    assert_kld_gate,
    build_live_kld_corpus,
    compute_bucketed_kld_ppl_top1,
    gguf_model_arch,
    inspect_windows_thread_priorities,
    make_dummy_safetensors,
    make_test_ppm_image,
    make_vision_shm_name,
    posix_shm_exists,
    probe_binary_capabilities,
    read_engine_stderr,
    run_ctest,
    run_kv_agree,
    run_poly_logits_dump,
    score_stpk_files,
    verify_stpk_header,
)
from e2e_overnight.locks import HardwareLock, RamDiskContext, check_windows_headroom
from serve import server
from serve.server import ByteTokenizer, Detokenizer, StopMatcher
from strata_tokenizer import PromptEncoder


pytestmark = pytest.mark.tier(3)


@pytest.mark.feature("F1", "F2")
def test_t3_01_f1_f2_lock_experts_with_dynamic_ram_pressure(e2e_config, e2e_server_factory):
    with e2e_server_factory(["--lock-experts", "--ram-experts-mib", "768", "--conversation-cache-mib", "512", "--reuse"]) as srv:
        assert int(srv.engine.info["expert_slots"]) >= 0
        stderr = read_engine_stderr(srv)
        assert "bounded pinned RAM:" in stderr and "pinned host cold buffers:" in stderr
        pressure = BoundedRamPressure(fraction_of_free=0.15) if e2e_config.is_live else BoundedRamPressure(target_mib=32)
        with pressure:
            with srv.client() as cli:
                r = cli.post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "f1 plus f2"}],
                    "max_tokens": 16,
                    "reasoning_effort": "none",
                })
                assert r.status == 200


@pytest.mark.feature("F1", "F9")
def test_t3_02_f1_f9_lock_experts_with_cold_lut_and_defer_rank(e2e_server_factory, run_engine_cli):
    res = run_engine_cli(["--lock-experts", "--ram-experts-mib", "512", "--cold-lut", "--defer-rank", "4", "--tokens", "1,2,3"])
    assert res.returncode == 0
    assert "cold T-MAC LUT" in res.stderr
    assert "expert deferral rank" in res.stderr or "deferred" in res.stderr
    with e2e_server_factory(["--lock-experts", "--ram-experts-mib", "512", "--cold-lut"]) as srv:
        stderr = read_engine_stderr(srv)
        assert "bounded pinned RAM:" in stderr
        assert "cold T-MAC LUT" in stderr
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "f1 f9 cold lut"}],
                "max_tokens": 12,
                "reasoning_effort": "none",
            })
            assert r.status == 200


@pytest.mark.feature("F2", "F3")
def test_t3_03_f2_f3_simultaneous_ram_and_vram_resize_pressure(e2e_config, e2e_server_factory):
    with e2e_server_factory(["--vram-pool", "--vram-reserve-mib", "768", "--conversation-cache-mib", "256"]) as srv:
        pressure = BoundedRamPressure(fraction_of_free=0.15) if e2e_config.is_live else BoundedRamPressure(target_mib=32)
        with pressure:
            with srv.client() as cli:
                v = cli.post("/v1/vram", {"reserve_mib": 1536})
                assert v.status == 200
                assert v.json()["reserve_mib"] == 1536
                c = cli.post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "pressure + vram"}],
                    "max_tokens": 16,
                    "reasoning_effort": "none",
                })
                assert c.status == 200


@pytest.mark.feature("F3", "F10")
def test_t3_04_f3_f10_wddm_vram_guard_with_batch2_dflash2(e2e_config, e2e_server_factory, tmp_workspace):
    draft = e2e_config.require_live_draft_model() if e2e_config.is_live else make_dummy_safetensors(tmp_workspace / "dflash2.safetensors")
    with e2e_server_factory(["--batch", "2", "--vram-pool", "--vram-reserve-mib", "1024", "--draft-model", str(draft)]) as srv:
        assert int(srv.engine.info["batch_slots"]) == 2
        assert int(srv.engine.info["vram_elastic"]) == 1
        stderr = read_engine_stderr(srv)
        assert "is not used" not in stderr and "runs one sequence" not in stderr
        sampler = TelemetrySampler(pid=srv.engine.proc.pid)
        try:
            before = sampler.sample()
            with srv.client() as cli:
                vr = cli.post("/v1/vram", {"reserve_mib": 1280})
                assert vr.status == 200
                assert cli.post("/v1/vram", {"reserve_mib": None}).status == 200
                r = cli.post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "Repeat verbatim: vram guard plus dflash2"}],
                    "temperature": 0.0,
                    "max_tokens": 24,
                    "reasoning_effort": "none",
                })
                assert r.status == 200
                timings = r.json()["timings"]
                assert timings.get("draft_n", 0) > 0
                assert timings.get("draft_n_accepted", 0) > 0
            after = sampler.sample()
            if srv.is_live and sys.platform == "win32":
                assert before.wddm_proc_shared_mib is not None and after.wddm_proc_shared_mib is not None
                assert (after.wddm_proc_shared_mib - before.wddm_proc_shared_mib) <= 256.0
        finally:
            sampler.close()


@pytest.mark.feature("F4", "F12")
def test_t3_05_f4_f12_pe_cores_below_normal_and_chunked_prefill_zero_503(e2e_server_factory):
    with e2e_server_factory(["--batch", "2", "--threads", "0", "--chunk-size", "16", "--pp-every", "1"]) as srv:
        assert int(srv.engine.info["batch_slots"]) == 2
        workers = int(srv.engine.info["pool_workers"])
        assert workers >= 1
        if sys.platform == "win32":
            prios = inspect_windows_thread_priorities(srv.engine.proc.pid)
            assert sum(1 for p in prios if p == -1) >= workers
        statuses = []
        def go(txt):
            with srv.client() as cli:
                statuses.append(cli.post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": txt}],
                    "max_tokens": 16,
                    "reasoning_effort": "none",
                }).status)
        t1 = threading.Thread(target=go, args=("long prefill " * 50,))
        t2 = threading.Thread(target=go, args=("short fg",))
        t1.start(); t2.start(); t1.join(30); t2.join(30)
        assert statuses == [200, 200]


@pytest.mark.feature("F6", "F8")
def test_t3_06_f6_f8_8k_32k_kld_gate_on_quantized_kv_and_attn_requant(e2e_config, run_engine_cli, tmp_workspace):
    res = run_engine_cli(["--kv", "q8_0", "--attn-requant", "q5_k", "--tokens", "1,2,3"])
    assert res.returncode == 0
    kb_path = e2e_config.require_kld_bench()
    if e2e_config.is_live:
        ld_bin = e2e_config.require_live_logits_dump()
        model = e2e_config.require_live_model()
        corpus_path, _ = build_live_kld_corpus(kb_path, model, tmp_workspace, n_tokens=8193)
        r_res, r_stpk, _ = run_poly_logits_dump(ld_bin, model, corpus_path, tmp_workspace / "ref", kv="fp16", fmt="bin", chunk_size=512)
        c_res, c_stpk, _ = run_poly_logits_dump(
            ld_bin, model, corpus_path, tmp_workspace / "cand", kv="fp8", fmt="bin", chunk_size=512,
            extra_args=["--attn-requant", "q5_k"],
        )
        assert r_res.returncode == 0 and c_res.returncode == 0
        rep = score_stpk_files(kb_path, r_stpk, c_stpk)
        assert_kld_gate(rep, max_mean_kld=0.08, max_abs_dppl_pct=2.0, min_top1_pct=90.0, required_buckets=("0-4K", "4-16K", "overall"))
        assert run_kv_agree(
            e2e_config.require_live_engine(),
            model,
            ref_kv="fp16",
            cand_kv="q8_0",
            prompts=1,
            length=16,
            max_new=16,
            min_agree=0.75,
            passthrough=["--attn-requant", "q5_k"],
        ).returncode == 0
        return
    rng = np.random.default_rng(306)
    pos_list = [
        *[128 + j for j in range(16)],
        *[8192 + j for j in range(16)],
        *[24576 + j for j in range(16)],
        *[32768 + j for j in range(16)],
    ]
    rows_r = rng.normal(0.0, 2.0, size=(len(pos_list), 256)).astype(np.float32)
    rows_c = (rows_r + rng.normal(0.0, 0.01, size=(len(pos_list), 256))).astype(np.float32)
    r_recs = [SparseLogitsTrace.from_logits_row(p, rows_r[i], token_id=int(np.argmax(rows_r[i])), top_k=128) for i, p in enumerate(pos_list)]
    c_recs = [SparseLogitsTrace.from_logits_row(p, rows_c[i], token_id=int(np.argmax(rows_r[i])), top_k=128) for i, p in enumerate(pos_list)]
    r_stpk = SparseLogitsTrace.write_binary(tmp_workspace / "ref306.stpk", r_recs, top_k=128, n_vocab=256)
    c_stpk = SparseLogitsTrace.write_binary(tmp_workspace / "cand306.stpk", c_recs, top_k=128, n_vocab=256)
    report = score_stpk_files(kb_path, r_stpk, c_stpk)
    assert_kld_gate(report, max_mean_kld=0.05, max_abs_dppl_pct=1.5, min_top1_pct=85.0, required_buckets=("0-4K", "4-16K", "16-32K", "overall"))


@pytest.mark.feature("F6", "F9")
def test_t3_07_f6_f9_8k_32k_kld_gate_on_tail_skip_cold_lut_defer_rank(e2e_config, run_engine_cli, tmp_workspace):
    res = run_engine_cli(["--tail-skip", "4", "--cold-lut", "--defer-rank", "4", "--tokens", "1,2,3"])
    assert res.returncode == 0
    kb_path = e2e_config.require_kld_bench()
    if e2e_config.is_live:
        ld_bin = e2e_config.require_live_logits_dump()
        model = e2e_config.require_live_model()
        corpus_path, _ = build_live_kld_corpus(kb_path, model, tmp_workspace / "corpus307", n_tokens=8193)

        # Phase A: --tail-skip 4 + --cold-lut (requires --chunk-size < 32 and < --stage-ahead)
        r_res, r_stpk, _ = run_poly_logits_dump(
            ld_bin, model, corpus_path, tmp_workspace / "pA_ref",
            kv="fp16", fmt="bin", chunk_size=16, extra_args=["--gpu-experts", "16"],
        )
        c_res, c_stpk, _ = run_poly_logits_dump(
            ld_bin, model, corpus_path, tmp_workspace / "pA_cand",
            kv="fp16", fmt="bin", chunk_size=16,
            extra_args=["--tail-skip", "4", "--cold-lut", "--gpu-experts", "16"],
        )
        assert r_res.returncode == 0, r_res.stderr
        assert c_res.returncode == 0, c_res.stderr
        assert "all_cached=false" in c_res.stderr, c_res.stderr
        assert "cold T-MAC LUT" in c_res.stderr, c_res.stderr
        assert re.search(r"\btail_skip\s+[1-9]\d*\b", c_res.stderr), c_res.stderr
        verify_stpk_header(r_stpk, min_vocab=1000, min_records=100)
        verify_stpk_header(c_stpk, min_vocab=1000, min_records=100)
        rep = score_stpk_files(kb_path, r_stpk, c_stpk)
        assert_kld_gate(rep, max_mean_kld=0.08, max_abs_dppl_pct=4.0, min_top1_pct=85.0, required_buckets=("0-4K", "4-16K", "overall"))

        # Phase B: --defer-rank 4 (requires --chunk-size 1 per logits_dump prefill-bypass guard)
        dr_res, dr_stpk, _ = run_poly_logits_dump(
            ld_bin, model, corpus_path, tmp_workspace / "pB_ref",
            kv="fp16", fmt="bin", chunk_size=1, eval_from=8064, eval_count=128,
            extra_args=["--gpu-experts", "16"],
        )
        dc_res, dc_stpk, _ = run_poly_logits_dump(
            ld_bin, model, corpus_path, tmp_workspace / "pB_cand",
            kv="fp16", fmt="bin", chunk_size=1, eval_from=8064, eval_count=128,
            extra_args=["--defer-rank", "4", "--gpu-experts", "16"],
        )
        assert dr_res.returncode == 0, dr_res.stderr
        assert dc_res.returncode == 0, dc_res.stderr
        assert "all_cached=false" in dc_res.stderr, dc_res.stderr
        assert re.search(r"\bdeferred\s+\d+\b", dc_res.stderr), dc_res.stderr
        verify_stpk_header(dr_stpk, min_vocab=1000, min_records=100)
        verify_stpk_header(dc_stpk, min_vocab=1000, min_records=100)
        d_rep = score_stpk_files(kb_path, dr_stpk, dc_stpk)
        assert_kld_gate(d_rep, max_mean_kld=0.08, max_abs_dppl_pct=4.0, min_top1_pct=85.0, required_buckets=("4-16K", "overall"))
        return
    rng = np.random.default_rng(307)
    pos_list = [64 + j for j in range(8)] + [4096 + j for j in range(8)] + [16384 + j for j in range(8)]
    rows_r = rng.normal(0.0, 2.0, size=(len(pos_list), 256)).astype(np.float32)
    rows_c = (rows_r + rng.normal(0.0, 0.02, size=(len(pos_list), 256))).astype(np.float32)
    r_recs = [SparseLogitsTrace.from_logits_row(p, rows_r[i], token_id=int(np.argmax(rows_r[i])), top_k=128) for i, p in enumerate(pos_list)]
    c_recs = [SparseLogitsTrace.from_logits_row(p, rows_c[i], token_id=int(np.argmax(rows_r[i])), top_k=128) for i, p in enumerate(pos_list)]
    r_stpk = SparseLogitsTrace.write_binary(tmp_workspace / "r307.stpk", r_recs, top_k=128, n_vocab=256)
    c_stpk = SparseLogitsTrace.write_binary(tmp_workspace / "c307.stpk", c_recs, top_k=128, n_vocab=256)
    report = score_stpk_files(kb_path, r_stpk, c_stpk)
    assert_kld_gate(report, max_mean_kld=0.05, max_abs_dppl_pct=1.5, min_top1_pct=80.0, required_buckets=("0-4K", "4-16K", "16-32K", "overall"))


@pytest.mark.feature("F6", "F14")
def test_t3_08_f6_f14_8k_32k_kld_gate_on_inkling2_loopspec(e2e_config, e2e_server_factory, tmp_workspace):
    kb_path = e2e_config.require_kld_bench()
    with e2e_server_factory(["--loopspec", "--loopcd-hidden", "0.25"]) as srv:
        assert "LoopCD-Hidden active" in read_engine_stderr(srv)
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "Repeat verbatim: loopspec kld probe"}],
                "temperature": 0.0,
                "max_tokens": 24,
                "reasoning_effort": "none",
            })
            assert r.status == 200
            timings = r.json()["timings"]
            assert timings.get("draft_n", 0) > 0
            assert timings.get("draft_n_accepted", 0) > 0
    if e2e_config.is_live:
        ld_bin = e2e_config.require_live_logits_dump()
        ld_flags = probe_binary_capabilities(ld_bin).get("flags", set())
        if "--loopspec" not in ld_flags:
            pytest.fail("--loopspec not supported by live poly_logits_dump binary (M4.3 required)")
        model = e2e_config.require_live_model()
        corpus_path, _ = build_live_kld_corpus(kb_path, model, tmp_workspace, n_tokens=32769)
        r_res, r_stpk, _ = run_poly_logits_dump(ld_bin, model, corpus_path, tmp_workspace / "ref", kv="fp16", fmt="bin", chunk_size=512)
        c_res, c_stpk, _ = run_poly_logits_dump(ld_bin, model, corpus_path, tmp_workspace / "cand", kv="fp16", fmt="bin", chunk_size=512, extra_args=["--loopspec"])
        assert r_res.returncode == 0 and c_res.returncode == 0
        rep = score_stpk_files(kb_path, r_stpk, c_stpk)
        assert_kld_gate(rep, max_mean_kld=1e-6, max_abs_dppl_pct=0.01, min_top1_pct=99.9, required_buckets=("0-4K", "4-16K", "16-32K", "overall"))
        return
    rng = np.random.default_rng(308)
    rows = rng.normal(0.0, 2.0, size=(4, 256)).astype(np.float32)
    pos_list = [0, 4096, 16384, 30000]
    recs = [SparseLogitsTrace.from_logits_row(p, rows[i], token_id=int(np.argmax(rows[i])), top_k=128) for i, p in enumerate(pos_list)]
    stpk_p = SparseLogitsTrace.write_binary(tmp_workspace / "loop308.stpk", recs, top_k=128, n_vocab=256)
    report = score_stpk_files(kb_path, stpk_p, stpk_p)
    assert_kld_gate(report, max_mean_kld=1e-9, max_abs_dppl_pct=1e-6, min_top1_pct=100.0, required_buckets=("0-4K", "4-16K", "16-32K", "overall"))


@pytest.mark.feature("F7", "F8")
def test_t3_09_f7_f8_rsi_autotune_and_kv_q8_0_server_decode(e2e_config, e2e_server_factory, tmp_workspace):
    with e2e_server_factory(["--kv", "q8_0", "--attn-requant", "q5_k"]) as srv:
        stderr = read_engine_stderr(srv)
        if not srv.is_live:
            assert "q8_0 KV cache:" in stderr or "kv=q8_0" in stderr
        elif e2e_config.target == "mac":
            assert "kv=q8_0" in stderr
        else:
            if "qwen35" in gguf_model_arch(e2e_config.model_path):
                assert "q8_0 KV cache:" in stderr
            engine = e2e_config.require_live_engine()
            model = e2e_config.require_live_model()
            assert run_kv_agree(
                engine, model, ref_kv="fp16", cand_kv="q8_0",
                prompts=1, length=16, max_new=16, min_agree=0.75,
                passthrough=["--attn-requant", "q5_k"],
            ).returncode == 0
            if e2e_config.logits_dump_bin and e2e_config.logits_dump_bin.exists():
                kb_path = e2e_config.require_kld_bench()
                _, toks = build_live_kld_corpus(kb_path, model, tmp_workspace / "t309_kld", n_tokens=257)
                rr, r_s, _ = run_poly_logits_dump(e2e_config.logits_dump_bin, model, toks, tmp_workspace / "t309_ref", kv="fp16", fmt="bin", chunk_size=128)
                cr, c_s, _ = run_poly_logits_dump(
                    e2e_config.logits_dump_bin, model, toks, tmp_workspace / "t309_cand",
                    kv="q8_0", fmt="bin", chunk_size=128, extra_args=["--attn-requant", "q5_k"],
                )
                assert rr.returncode == 0 and cr.returncode == 0
                rep = score_stpk_files(kb_path, r_s, c_s)
                assert rep["overall"]["mean_kld"] > 0.0
                assert_kld_gate(rep, max_mean_kld=0.08, max_abs_dppl_pct=2.0, min_top1_pct=88.0, required_buckets=("0-4K", "overall"))
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "kernel parity"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r.status == 200


@pytest.mark.feature("F8", "F10")
def test_t3_10_f8_f10_kv_q8_0_with_batch4_and_batch_mtp(e2e_config, e2e_server_factory, tmp_workspace):
    draft = e2e_config.require_live_draft_model() if e2e_config.is_live else make_dummy_safetensors(tmp_workspace / "dflash2_t310.safetensors")
    with e2e_server_factory(["--batch", "4", "--kv", "q8_0", "--draft-model", str(draft)]) as srv:
        assert int(srv.engine.info["batch_slots"]) == 4
        stderr = read_engine_stderr(srv)
        assert "is not used" not in stderr and "runs one sequence" not in stderr
        if not srv.is_live:
            assert "q8_0 KV cache:" in stderr or "kv=q8_0" in stderr
        elif e2e_config.target == "mac":
            assert "kv=q8_0" in stderr
        else:
            if "qwen35" in gguf_model_arch(e2e_config.model_path):
                assert "q8_0 KV cache:" in stderr
            assert run_kv_agree(
                e2e_config.require_live_engine(),
                e2e_config.require_live_model(),
                ref_kv="fp16",
                cand_kv="q8_0",
                prompts=1,
                length=16,
                max_new=16,
                min_agree=0.75,
            ).returncode == 0
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "Repeat verbatim: q8 batch dflash2"}],
                "temperature": 0.0,
                "max_tokens": 24,
                "reasoning_effort": "none",
            })
            assert r.status == 200
            timings = r.json()["timings"]
            assert timings.get("draft_n", 0) > 0
            assert timings.get("draft_n_accepted", 0) > 0


@pytest.mark.feature("F10", "F11")
@pytest.mark.target_platform("win", "linux")
def test_t3_11_f10_f11_batch2_dflash2_with_card_far_and_vram_ahead(e2e_config, e2e_server_factory, tmp_workspace):
    draft = e2e_config.require_live_draft_model() if e2e_config.is_live else make_dummy_safetensors(tmp_workspace / "dflash2_t311.safetensors")
    env_ov = {"STRATA_GPU_EXPERTS": "16"} if e2e_config.is_live else None
    with e2e_server_factory(["--batch", "2", "--draft-model", str(draft), "--card-far", "--ram-experts-mib", "-1"], env_overrides=env_ov) as srv:
        assert int(srv.engine.info["batch_slots"]) == 2
        stderr = read_engine_stderr(srv)
        assert "is not used" not in stderr and "runs one sequence" not in stderr
        assert "copied by the card from the mirror (STRATA_POLY_CARD_FAR=1)" in stderr
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "Repeat verbatim: partial offload specdec"}],
                "temperature": 0.0,
                "max_tokens": 24,
                "reasoning_effort": "none",
            })
            assert r.status == 200
            timings = r.json()["timings"]
            assert timings.get("draft_n", 0) > 0
            assert timings.get("draft_n_accepted", 0) > 0


@pytest.mark.feature("F10", "F12")
def test_t3_12_f10_f12_batch4_mtp_with_interleaved_chunked_prefill(e2e_config, e2e_server_factory, tmp_workspace):
    draft = e2e_config.require_live_draft_model() if e2e_config.is_live else make_dummy_safetensors(tmp_workspace / "dflash2_t312.safetensors")
    with e2e_server_factory(["--batch", "4", "--draft-model", str(draft), "--chunk-size", "16"]) as srv:
        assert int(srv.engine.info["batch_slots"]) == 4
        stderr = read_engine_stderr(srv)
        assert "is not used" not in stderr and "runs one sequence" not in stderr
        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 8192):
            results = []
            def worker(txt):
                with srv.client() as cli:
                    r = cli.post("/v1/chat/completions", {
                        "messages": [{"role": "user", "content": txt}],
                        "temperature": 0.0,
                        "max_tokens": 24,
                        "reasoning_effort": "none",
                    })
                    t = r.json().get("timings", {})
                    results.append((r.status, t.get("draft_n", 0), t.get("draft_n_accepted", 0)))
            t1 = threading.Thread(target=worker, args=("long " * 40,))
            t2 = threading.Thread(target=worker, args=("Repeat: short short short",))
            t1.start(); t2.start(); t1.join(30); t2.join(30)
            assert len(results) == 2
            assert all(st == 200 and offered > 0 and acc > 0 for st, offered, acc in results)


@pytest.mark.feature("F10", "F13")
def test_t3_13_f10_f13_batch2_mtp_with_strata_pin_and_kv_resident(e2e_config, e2e_server_factory, tmp_workspace):
    draft = e2e_config.require_live_draft_model() if e2e_config.is_live else make_dummy_safetensors(tmp_workspace / "dflash2_t313.safetensors")
    with e2e_server_factory(["--batch", "2", "--draft-model", str(draft), "--pins", "--reuse", "--kv-resident", "512"]) as srv:
        assert int(srv.engine.info["batch_slots"]) == 2
        stderr = read_engine_stderr(srv)
        assert "is not used" not in stderr and "runs one sequence" not in stderr
        assert "--kv-resident is disabled under --batch > 0" in stderr
        with srv.client() as cli:
            r1 = cli.post("/v1/chat/completions", {
                "messages": [
                    {"role": "system", "content": "Shared specdec pinned system prompt."},
                    {"role": "user", "content": "warm"},
                ],
                "max_tokens": 16,
                "reasoning_effort": "none",
                "strata_pin": {"name": "spec_pin", "prefill_only": True, "resident": "ram"},
            })
            assert r1.status == 200
            r2 = cli.post("/v1/chat/completions", {
                "messages": [
                    {"role": "system", "content": "Shared specdec pinned system prompt."},
                    {"role": "user", "content": "Repeat verbatim: go go go"},
                ],
                "temperature": 0.0,
                "max_tokens": 24,
                "reasoning_effort": "none",
            })
            assert r2.status == 200
            timings = r2.json()["timings"]
            assert timings["cache_n"] > 0
            assert timings.get("draft_n", 0) > 0
            assert timings.get("draft_n_accepted", 0) > 0


@pytest.mark.feature("F11", "F13")
@pytest.mark.target_platform("win", "linux")
def test_t3_14_f11_f13_partial_offload_batch2_with_kv_resident_and_pins(e2e_config, e2e_server_factory):
    env_ov = {"STRATA_GPU_EXPERTS": "16"} if e2e_config.is_live else None
    with e2e_server_factory(["--batch", "2", "--card-far", "--kv-resident", "1024", "--pins", "--reuse", "--ram-experts-mib", "-1"], env_overrides=env_ov) as srv:
        assert int(srv.engine.info["batch_slots"]) == 2
        stderr = read_engine_stderr(srv)
        assert "--kv-resident is disabled under --batch > 0" in stderr
        assert "copied by the card from the mirror (STRATA_POLY_CARD_FAR=1)" in stderr
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [
                    {"role": "system", "content": "Pinned system prompt with partial offload."},
                    {"role": "user", "content": "hi"},
                ],
                "max_tokens": 16,
                "reasoning_effort": "none",
                "strata_pin": {"name": "offload_pin", "prefill_only": True, "resident": "ram"},
            })
            assert r.status == 200


@pytest.mark.feature("F12", "F18")
def test_t3_15_f12_f18_chunked_prefill_with_sse_and_http_client(e2e_server_factory):
    with e2e_server_factory(["--batch", "2", "--chunk-size", "16", "--binary-ipc"]) as srv:
        assert int(srv.engine.info.get("bin_tok", 0)) == 1
        with srv.client(http_version="1.1") as cli:
            sse = cli.post_sse("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "chunked sse " * 20}],
                "stream": True,
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert sse.status == 200
            assert sse.done
            if srv.is_live:
                assert len(sse.content_text().strip()) > 0
            else:
                assert "done." in sse.content_text()


@pytest.mark.feature("F13", "F18")
def test_t3_16_f13_f18_strata_pin_with_incremental_prompt_encoder_and_detok(e2e_server_factory):
    tok = ByteTokenizer()
    enc = PromptEncoder(tok)
    detok = Detokenizer(tok)
    with e2e_server_factory(["--pins", "--reuse"], tokenizer=tok) as srv:
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [
                    {"role": "system", "content": "System prompt cached cleanly."},
                    {"role": "user", "content": "hello"},
                ],
                "max_tokens": 16,
                "reasoning_effort": "none",
                "strata_pin": {"name": "enc_pin", "prefill_only": True, "resident": "ram"},
            })
            assert r.status == 200
    shared = "<|im_start|>system\n" + ("System prompt cached cleanly. " * 5) + "<|im_end|>\n<|im_start|>user\na"
    enc.encode(shared)
    ids2 = enc.encode(shared + "<|im_end|>\n<|im_start|>assistant\nb")
    assert enc.last_reused > 10
    assert "".join(detok.push(i) for i in ids2) == shared + "<|im_end|>\n<|im_start|>assistant\nb"


@pytest.mark.feature("F15", "F16")
@pytest.mark.target_platform("mac")
def test_t3_17_f15_f16_metal_single_sync_q8_0_kv_and_batch32(e2e_config, e2e_server_factory):
    is_inkling = e2e_config.is_live and "inkling" in gguf_model_arch(e2e_config.model_path)
    req_batch = "0" if is_inkling else "4"
    with e2e_server_factory(["--single-sync", "--kv", "q8_0", "--batch", req_batch]) as srv:
        assert int(srv.engine.info.get("batch_slots", 0)) == int(req_batch)
        assert srv.engine_env.get("STRATA_SINGLE_SYNC") == "1"
        assert "kv=q8_0" in read_engine_stderr(srv)
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "metal q8 batch4"}],
                "max_tokens": 12,
                "reasoning_effort": "none",
            })
            assert r.status == 200


@pytest.mark.feature("F15", "F14")
@pytest.mark.target_platform("mac")
def test_t3_18_f15_f14_metal_single_sync_with_loopspec_self_speculation(e2e_server_factory):
    with e2e_server_factory(["--single-sync", "--loopspec"]) as srv:
        assert srv.engine_env.get("STRATA_SINGLE_SYNC") == "1"
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "Repeat verbatim: metal loopspec"}],
                "temperature": 0.0,
                "max_tokens": 24,
                "reasoning_effort": "none",
            })
            assert r.status == 200
            timings = r.json()["timings"]
            assert timings.get("draft_n", 0) > 0
            assert timings.get("draft_n_accepted", 0) > 0


@pytest.mark.feature("F17", "F18")
def test_t3_19_f17_f18_vision_sve1_encoding_with_server_bgeni(e2e_config, e2e_server_factory, run_vision_cli, tmp_workspace):
    img = make_test_ppm_image(tmp_workspace / "pic.png")
    img_bytes = img.read_bytes()
    b64 = base64.b64encode(img_bytes).decode("ascii")
    with e2e_server_factory(["--batch", "2", "--binary-ipc"], vision_cfg={"gpu": False}) as srv:
        assert int(srv.engine.info.get("vision_shm", 0)) == 1
        assert int(srv.engine.info.get("bin_tok", 0)) == 1
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe image"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r.status == 200
            assert len(r.json()["choices"][0]["message"]["content"].strip()) > 0

        # Verify M6-B INSHM + ENCS shm:<in>:<bytes> shm:<out> + BGENI shm:<out>:<total_bytes> + REL in BOTH offline & live
        in_name = make_vision_shm_name("sv_in")
        out_name = make_vision_shm_name("sv")
        cap = max(len(img_bytes), 4096)
        vis_proc = subprocess.Popen(
            run_vision_cli(["--mmproj", "m.gguf", "--model", "b.gguf"]),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        in_reg = None
        try:
            ready = vis_proc.stdout.readline().strip()
            assert ready.startswith("READY ") and "shm=1" in ready, ready
            vis_proc.stdin.write(f"INSHM {in_name} {cap}\n")
            vis_proc.stdin.flush()
            assert vis_proc.stdout.readline().strip() == f"OK {cap}"
            in_reg = OsShmRegion.open_readwrite(in_name, cap)
            in_reg.write(img_bytes)
            in_reg.close()
            in_reg = None

            vis_proc.stdin.write(f"ENCS shm:{in_name}:{len(img_bytes)} shm:{out_name}\n")
            vis_proc.stdin.flush()
            ok_line = vis_proc.stdout.readline().strip()
            parts = ok_line.split()
            assert len(parts) == 6 and parts[0] == "OK", ok_line
            n_img = int(parts[1])
            total_bytes = int(parts[5])

            pad_id = getattr(srv.service, "image_pad_id", None)
            if not isinstance(pad_id, int) or pad_id < 0:
                pad_id = 1
            prompt_ids = [65, *([pad_id] * n_img), 66, 67]
            tok_csv = ",".join(str(x) for x in prompt_ids)
            srv.engine.proc.stdin.write(f"BGENI 0 1 image_pad={pad_id} shm:{out_name}:{total_bytes} {tok_csv}\n")
            srv.engine.proc.stdin.flush()
            seen_done = False
            for _ in range(40):
                ln = srv.engine.lines.get(timeout=10).strip()
                assert not ln.startswith("ERR "), ln
                if ln.startswith(("DONE ", "BDONE ")):
                    seen_done = True
                    break
            assert seen_done
            # Drain any trailing BADM/BTOK line emitted after DONE before issuing next command
            for _ in range(4):
                try:
                    tail = srv.engine.lines.get(timeout=0.15).strip()
                    assert not tail.startswith("ERR "), tail
                except Exception:
                    break

            # Verify uppercase SHM: is rejected
            srv.engine.proc.stdin.write(f"BGENI 0 1 image_pad={pad_id} SHM:{out_name} {tok_csv}\n")
            srv.engine.proc.stdin.flush()
            err_ln = ""
            for _ in range(8):
                cand_ln = srv.engine.lines.get(timeout=10).strip()
                if cand_ln.startswith("ERR "):
                    err_ln = cand_ln
                    break
            assert err_ln.startswith("ERR "), f"expected ERR for uppercase SHM:, got {err_ln!r}"

            vis_proc.stdin.write(f"REL {out_name}\nQUIT\n")
            vis_proc.stdin.flush()
            assert vis_proc.wait(timeout=15) == 0
        finally:
            if in_reg is not None:
                in_reg.close()
            if vis_proc.poll() is None:
                vis_proc.kill()
            if os.name != "nt":
                OsShmRegion(in_name, cap).unlink()
                OsShmRegion(out_name, 1).unlink()


@pytest.mark.feature("F10", "F14", "F16", "F17", "F18")
def test_t3_20_f10_f14_f16_multimodal_batched_compound_stack(e2e_config, e2e_server_factory, tmp_workspace):
    draft = e2e_config.require_live_draft_model() if e2e_config.is_live else make_dummy_safetensors(tmp_workspace / "dflash2_t320.safetensors")
    img = make_test_ppm_image(tmp_workspace / "compound.png")
    b64 = base64.b64encode(img.read_bytes()).decode("ascii")
    with e2e_server_factory(
        ["--batch", "2", "--kv", "q8_0", "--loopspec", "--draft-model", str(draft), "--chunk-size", "16"],
        vision_cfg={"gpu": False},
    ) as srv:
        assert int(srv.engine.info["batch_slots"]) == 2
        stderr = read_engine_stderr(srv)
        assert "is not used" not in stderr and "runs one sequence" not in stderr
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Repeat verbatim: analyze compound analyze compound"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }],
                "temperature": 0.0,
                "max_tokens": 24,
                "reasoning_effort": "none",
            })
            assert r.status == 200
            timings = r.json()["timings"]
            assert timings.get("draft_n", 0) > 0
            assert timings.get("draft_n_accepted", 0) > 0


@pytest.mark.feature("F5", "F3")
@pytest.mark.target_platform("win")
def test_t3_21_f5_f3_windows_pressure_batch_stress_zero_503_zero_shared_spill(e2e_config, e2e_server_factory):
    with e2e_server_factory(["--batch", "2", "--vram-pool", "--vram-reserve-mib", "1024", "--lock-experts", "--ram-experts-mib", "512"]) as srv:
        sampler = TelemetrySampler(pid=srv.engine.proc.pid)
        try:
            before = sampler.sample()
            pressure = BoundedRamPressure(fraction_of_free=0.15) if e2e_config.is_live else BoundedRamPressure(target_mib=32)
            with pressure:
                during = sampler.sample()
                statuses = []
                def chat_worker(idx):
                    with srv.client() as cli:
                        statuses.append(cli.post("/v1/chat/completions", {
                            "messages": [{"role": "user", "content": f"win stress {idx}"}],
                            "max_tokens": 16,
                            "reasoning_effort": "none",
                        }).status)
                ts = [threading.Thread(target=chat_worker, args=(i,)) for i in range(4)]
                for t in ts:
                    t.start()
                for t in ts:
                    t.join(30)
                with srv.client() as cli:
                    v = cli.post("/v1/vram", {"reserve_mib": 1536})
                    assert v.status == 200
                    assert cli.post("/v1/vram", {"reserve_mib": None}).status == 200
                during_post = sampler.sample()
            after = sampler.sample()
            assert statuses == [200, 200, 200, 200]
            assert during.ram_avail_mib < before.ram_avail_mib
            assert all(s.ram_avail_mib > 0 and s.rss_mib > 0 for s in sampler.samples)
            if srv.is_live and sys.platform == "win32":
                assert during_post.pages_input_sec is not None and during_post.pages_input_sec < 200_000.0
                assert before.wddm_proc_shared_mib is not None and during_post.wddm_proc_shared_mib is not None
                assert (during_post.wddm_proc_shared_mib - before.wddm_proc_shared_mib) <= 256.0
        finally:
            sampler.close()
