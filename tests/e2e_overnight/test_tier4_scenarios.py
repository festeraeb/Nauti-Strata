"""Tier 4: 10 real-world multi-platform E2E scenarios & 8K-32K quality gates."""
from __future__ import annotations

import base64
import os
import sys
import threading

import numpy as np
import pytest

from e2e_overnight.harnesses import (
    BoundedRamPressure,
    SparseLogitsTrace,
    TelemetrySampler,
    assert_kld_gate,
    build_live_kld_corpus,
    inspect_windows_thread_priorities,
    make_dummy_safetensors,
    make_test_ppm_image,
    read_engine_stderr,
    run_answers_gate,
    run_bench_enc,
    run_bench_vs_llama,
    run_kld_dense_check,
    run_kv_agree,
    run_metal_protocol_test,
    run_poly_logits_dump,
    score_stpk_files,
    verify_stpk_header,
)
from e2e_overnight.locks import (
    RamDiskContext,
    check_macos_colleague_processes,
    check_windows_headroom,
)
from serve.server import ByteTokenizer, Detokenizer, StopMatcher


pytestmark = pytest.mark.tier(4)


@pytest.mark.feature("F1", "F2", "F3", "F4", "F5", "F9", "F11")
@pytest.mark.target_platform("win")
def test_t4_01_windows_8gb_constrained_laptop_full_stack(e2e_config, e2e_server_factory):
    if e2e_config.is_live:
        check_windows_headroom(min_vram_mib=1024, min_ram_mib=2048)
    args = [
        "--lock-experts", "--ram-experts-mib", "1024", "--cold-lut",
        "--batch", "2", "--card-far",
        "--vram-pool", "--vram-reserve-mib", "1024", "--threads", "0",
    ]
    with e2e_server_factory(args) as srv:
        assert int(srv.engine.info["batch_slots"]) == 2
        assert int(srv.engine.info["reserve_mib"]) == 1024
        assert int(srv.engine.info["vram_free_mib"]) >= 0
        assert srv.engine_env.get("STRATA_POLY_CARD_FAR") == "1"
        sampler = TelemetrySampler(pid=srv.engine.proc.pid)
        sampler.sample()
        if sys.platform == "win32":
            prios = inspect_windows_thread_priorities(srv.engine.proc.pid)
            assert prios, "no inspectable engine threads found"
            assert -1 in prios, f"expected THREAD_PRIORITY_BELOW_NORMAL (-1), got {prios}"
        statuses = []
        def run_chat(i):
            with srv.client() as cli:
                statuses.append(cli.post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": f"win stack {i}"}],
                    "max_tokens": 20,
                    "reasoning_effort": "none",
                }).status)
        t1 = threading.Thread(target=run_chat, args=(0,))
        t2 = threading.Thread(target=run_chat, args=(1,))
        t1.start(); t2.start(); t1.join(30); t2.join(30)
        sampler.sample()
        assert statuses == [200, 200]
        assert all(s.ram_avail_mib > 0 for s in sampler.samples)
        stderr_txt = read_engine_stderr(srv)
        assert "bounded pinned RAM:" in stderr_txt
        assert "cold T-MAC LUT" in stderr_txt
        s0, s1 = sampler.samples[0], sampler.samples[-1]
        if srv.is_live and sys.platform == "win32":
            assert s0.wddm_proc_shared_mib is not None and s1.wddm_proc_shared_mib is not None
            assert (s1.wddm_proc_shared_mib - s0.wddm_proc_shared_mib) <= 256.0


@pytest.mark.feature("F1", "F2", "F3", "F4", "F5")
@pytest.mark.target_platform("win")
def test_t4_02_windows_8gb_external_ram_vram_contention_recovery(e2e_config, e2e_server_factory):
    args = ["--lock-experts", "--ram-experts-mib", "512", "--batch", "4", "--vram-pool", "--vram-reserve-mib", "768"]
    pressure_kw = {"fraction_of_free": 0.15} if e2e_config.is_live else {"target_mib": 32}
    with e2e_server_factory(args) as srv:
        sampler = TelemetrySampler(pid=srv.engine.proc.pid)
        sampler.sample()
        with BoundedRamPressure(**pressure_kw) as pressure:
            assert pressure.allocated_mib >= pressure.min_required_mib
            assert pressure.post_alloc_avail_mib >= pressure.min_free_floor_mib
            with srv.client() as cli:
                v_shrink = cli.post("/v1/vram", {"reserve_mib": 1536})
                assert v_shrink.status == 200
                statuses = []
                def chat_worker(idx):
                    with srv.client() as wcli:
                        statuses.append(wcli.post("/v1/chat/completions", {
                            "messages": [{"role": "user", "content": f"contention {idx}"}],
                            "max_tokens": 16,
                            "reasoning_effort": "none",
                        }).status)
                ts = [threading.Thread(target=chat_worker, args=(i,)) for i in range(4)]
                for t in ts: t.start()
                for t in ts: t.join(30)
                sampler.sample()
                assert statuses == [200, 200, 200, 200]
                v_restore = cli.post("/v1/vram", {"reserve_mib": None})
                assert v_restore.status == 200
        if e2e_config.is_live and sys.platform == "win32":
            s_end = sampler.samples[-1]
            assert s_end.pages_input_sec is not None
            assert s_end.pages_input_sec < 2000.0


@pytest.mark.feature("F4", "F12", "F17", "F18")
@pytest.mark.target_platform("win")
def test_t4_03_windows_multimodal_long_context_coding_agent(e2e_server_factory, tmp_workspace):
    img = make_test_ppm_image(tmp_workspace / "ui_shot.png")
    b64 = base64.b64encode(img.read_bytes()).decode("ascii")
    tok = ByteTokenizer()
    detok = Detokenizer(tok)
    stop_matcher = StopMatcher(["\nEND"])
    with e2e_server_factory(["--max-context", "16384", "--chunk-size", "32"], vision_cfg={"gpu": False}) as srv:
        with srv.client() as cli:
            r1 = cli.post("/v1/chat/completions", {
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "inspect screenshot and summarize"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }],
                "max_tokens": 24,
                "reasoning_effort": "none",
            })
            assert r1.status == 200
            r2 = cli.post_sse("/v1/chat/completions", {
                "messages": [
                    {"role": "user", "content": "follow up code patch"},
                ],
                "stream": True,
                "max_tokens": 24,
                "reasoning_effort": "none",
            })
            assert r2.status == 200
            assert r2.done
            text = r2.content_text()
            if srv.is_live:
                assert len(text.strip()) > 0
            else:
                assert "done." in text
            re_decoded = "".join(detok.push(b) for b in text.encode("utf-8"))
            assert stop_matcher.push(re_decoded + "\nEND_IGNORED") == re_decoded


@pytest.mark.feature("F8", "F10", "F12", "F13", "F18")
@pytest.mark.target_platform("linux")
def test_t4_04_linux_24gb_high_concurrency_batch_dflash2_pin(e2e_config, e2e_server_factory, tmp_workspace):
    draft = (
        e2e_config.require_live_draft_model()
        if e2e_config.is_live
        else make_dummy_safetensors(tmp_workspace / "dflash2.safetensors")
    )
    args = ["--batch", "4", "--kv", "q8_0", "--draft-model", str(draft), "--pins", "--reuse", "--chunk-size", "16"]
    with e2e_server_factory(args) as srv:
        assert int(srv.engine.info["batch_slots"]) == 4
        stderr = read_engine_stderr(srv)
        assert "is not used" not in stderr and "runs one sequence" not in stderr
        with srv.client() as cli:
            pin_r = cli.post("/v1/chat/completions", {
                "messages": [
                    {"role": "system", "content": "Shared benchmark harness system prompt."},
                    {"role": "user", "content": "init"},
                ],
                "max_tokens": 16,
                "reasoning_effort": "none",
                "strata_pin": {"name": "bench_sys", "prefill_only": True, "resident": "ram"},
            })
            assert pin_r.status == 200
            outputs = []
            def worker(i):
                with srv.client() as wcli:
                    r = wcli.post("/v1/chat/completions", {
                        "messages": [
                            {"role": "system", "content": "Shared benchmark harness system prompt."},
                            {"role": "user", "content": f"task {i}"},
                        ],
                        "max_tokens": 16,
                        "reasoning_effort": "none",
                    })
                    tinfo = r.json().get("timings", {})
                    outputs.append((r.status, tinfo.get("cache_n", 0), tinfo.get("draft_n", 0), tinfo.get("draft_n_accepted", 0)))
            ts = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
            for t in ts: t.start()
            for t in ts: t.join(30)
            assert len(outputs) == 4
            assert all(st == 200 and cn > 0 and offered > 0 and da > 0 for st, cn, offered, da in outputs)
    if e2e_config.is_live and e2e_config.bench_machine_cfg and e2e_config.bench_machine_cfg.exists():
        b_res = run_bench_vs_llama("run", ["--machine", str(e2e_config.bench_machine_cfg), "--out", str(tmp_workspace / "bench_out"), "--rounds", "1"])
        assert b_res.returncode == 0


@pytest.mark.feature("F7", "F8", "F14")
@pytest.mark.target_platform("linux")
def test_t4_05_linux_24gb_inkling2_loopspec_and_cuda_fusion_parity(e2e_config, e2e_server_factory):
    with e2e_server_factory(["--kv", "fp16"]) as ref_srv, e2e_server_factory(["--kv", "q8_0", "--attn-requant", "q5_k", "--loopspec", "--loopcd-hidden", "0.25"]) as opt_srv:
        opt_stderr = read_engine_stderr(opt_srv)
        if not opt_srv.is_live:
            assert "kv=q8_0" in opt_stderr
        assert "LoopCD-Hidden active" in opt_stderr
        with ref_srv.client() as cr, opt_srv.client() as co:
            ref_txt = cr.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "inkling2 12x3 parity"}],
                "temperature": 0.0,
                "max_tokens": 16,
                "reasoning_effort": "none",
            }).json()["choices"][0]["message"]["content"]
            opt_resp = co.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "inkling2 12x3 parity"}],
                "temperature": 0.0,
                "max_tokens": 16,
                "reasoning_effort": "none",
            }).json()
            opt_txt = opt_resp["choices"][0]["message"]["content"]
            assert len(opt_txt.strip()) > 0
            assert opt_resp.get("timings", {}).get("draft_n", 0) > 0
            assert opt_resp.get("timings", {}).get("draft_n_accepted", 0) > 0
            if not opt_srv.is_live:
                assert opt_txt == ref_txt
            else:
                flags = e2e_config.probe_live_flags()
                assert "--kv" in flags and "--attn-requant" in flags
                kv_agree_res = run_kv_agree(
                    e2e_config.require_live_engine(),
                    e2e_config.require_live_model(),
                    ref_kv="fp16",
                    cand_kv="q8_0",
                    prompts=1,
                    length=16,
                    max_new=16,
                    min_agree=0.75,
                    passthrough=["--attn-requant", "q5_k"],
                )
                assert kv_agree_res.returncode == 0, kv_agree_res.stderr


@pytest.mark.feature("F6", "F8", "F9", "F14")
def test_t4_06_streaming_8k_32k_kld_ppl_top1_quality_matrix(e2e_config, tmp_workspace):
    if e2e_config.is_live:
        ld_bin = e2e_config.require_live_logits_dump()
        model = e2e_config.require_live_model()
        engine = e2e_config.require_live_engine()
        kb_path = e2e_config.require_kld_bench()
        _, toks = build_live_kld_corpus(kb_path, model, tmp_workspace / "corpus", n_tokens=32769)
        r_res, r_prompt, _ = run_poly_logits_dump(
            ld_bin, model, toks, tmp_workspace / "ref_fp16", kv="fp16", fmt="bin", greedy=0
        )
        assert r_res.returncode == 0, r_res.stderr
        verify_stpk_header(r_prompt, min_vocab=1000, min_records=100)

        for label, extra in (
            ("kv_fp8", {"kv": "fp8"}),
            ("kv_q8_0", {"kv": "q8_0"}),
            ("kv_q4_0", {"kv": "q4_0"}),
            ("loop_bf16", {"kv": "fp16", "extra_args": ("--loop-bf16",)}),
        ):
            c_res, c_prompt, _ = run_poly_logits_dump(
                ld_bin, model, toks, tmp_workspace / f"cand_{label}", fmt="bin", greedy=0, **extra
            )
            assert c_res.returncode == 0, f"{label}: {c_res.stderr}"
            verify_stpk_header(c_prompt, min_vocab=1000, min_records=100)
            rep = score_stpk_files(kb_path, r_prompt, c_prompt)
            for bname in ("0-4K", "4-16K", "16-32K"):
                assert rep["buckets"][bname]["count"] > 0
            assert_kld_gate(
                rep,
                max_mean_kld=0.05 if label != "kv_q4_0" else 0.12,
                max_abs_dppl_pct=2.0 if label != "kv_q4_0" else 4.0,
                min_top1_pct=85.0,
                required_buckets=("0-4K", "4-16K", "16-32K", "overall"),
            )

        # Cross-check 128-row STPK against dense FP32 reference dump via kld_bench dense-check
        short_toks = toks[:129]
        rr_stpk, r_bin_128, _ = run_poly_logits_dump(ld_bin, model, short_toks, tmp_workspace / "dense_r_bin", kv="fp16", fmt="bin", chunk_size=128)
        cr_stpk, c_bin_128, _ = run_poly_logits_dump(ld_bin, model, short_toks, tmp_workspace / "dense_c_bin", kv="q8_0", fmt="bin", chunk_size=128)
        rr_raw, r_raw_128, _ = run_poly_logits_dump(ld_bin, model, short_toks, tmp_workspace / "dense_r_raw", kv="fp16", fmt="raw", chunk_size=128)
        cr_raw, c_raw_128, _ = run_poly_logits_dump(ld_bin, model, short_toks, tmp_workspace / "dense_c_raw", kv="q8_0", fmt="raw", chunk_size=128)
        assert rr_stpk.returncode == 0 and cr_stpk.returncode == 0
        assert rr_raw.returncode == 0 and cr_raw.returncode == 0
        drep = run_kld_dense_check(kb_path, r_bin_128, c_bin_128, r_raw_128, c_raw_128)
        assert abs(float(drep["dense_mean_kld"]) - float(drep["sparse_mean_kld"])) < 5e-3
        assert float(drep["top1_parity"]) >= 0.98
        assert run_kv_agree(engine, model, ref_kv="fp16", cand_kv="q8_0", prompts=2, length=128, max_new=32, min_agree=0.9).returncode == 0
        return

    kb_path = e2e_config.require_kld_bench()
    rng = np.random.default_rng(406)
    n_vocab = 256
    seg_specs = [(0, 0, 16), (1, 4096, 16), (2, 16384, 16), (3, 32768, 4)]
    total_rows = sum(cnt for _, _, cnt in seg_specs)
    ref_mat = rng.normal(0.0, 2.0, size=(total_rows, n_vocab)).astype(np.float32)

    def _split_records(mat: np.ndarray) -> list[tuple[int, int, np.ndarray]]:
        out = []
        off = 0
        for rec_id, start_pos, cnt in seg_specs:
            out.append((rec_id, start_pos, mat[off : off + cnt]))
            off += cnt
        return out

    ref_logs = SparseLogitsTrace.write_logs(tmp_workspace / "fp16_ref.logs", _split_records(ref_mat))
    loaded_ref = SparseLogitsTrace.read_logs(ref_logs, top_k=128)
    ref_stpk = SparseLogitsTrace.write_binary(tmp_workspace / "fp16_ref.stpk", loaded_ref, top_k=128, n_vocab=n_vocab)
    verify_stpk_header(ref_stpk, min_vocab=256, min_records=total_rows)
    loaded_stpk = SparseLogitsTrace.read_any(ref_stpk)
    assert len(loaded_stpk) == total_rows

    matrix = {}
    for label, noise in (("fp16_self", 0.0), ("kv_q8_0", 0.008), ("kv_q4_0", 0.012), ("tail_skip_cold_lut", 0.01), ("loopspec", 0.0)):
        cand_mat = ref_mat if noise == 0.0 else (ref_mat + rng.normal(0.0, noise, size=ref_mat.shape)).astype(np.float32)
        cand_logs = SparseLogitsTrace.write_logs(tmp_workspace / f"{label}.logs", _split_records(cand_mat))
        cand_recs = SparseLogitsTrace.read_logs(cand_logs, top_k=128)
        cand_stpk = SparseLogitsTrace.write_binary(tmp_workspace / f"{label}.stpk", cand_recs, top_k=128, n_vocab=n_vocab)
        rep = score_stpk_files(kb_path, ref_stpk, cand_stpk)
        matrix[label] = rep
        assert rep["buckets"]["0-4K"]["count"] == 16
        assert rep["buckets"]["4-16K"]["count"] == 16
        assert rep["buckets"]["16-32K"]["count"] == 16
        assert rep["overall"]["count"] == total_rows
        assert_kld_gate(
            rep,
            max_mean_kld=0.05,
            max_abs_dppl_pct=2.5,
            min_top1_pct=90.0,
            required_buckets=("0-4K", "4-16K", "16-32K", "overall"),
        )

    # Also verify kld_bench dense-check on dense .f32 vs STPK v1 across all 10 rows
    ref_f32 = tmp_workspace / "prompt_ref.f32"
    cand_f32 = tmp_workspace / "prompt_cand.f32"
    ref_mat.tofile(ref_f32)
    cand_dense = (ref_mat + rng.normal(0.0, 0.01, size=ref_mat.shape)).astype(np.float32)
    cand_dense.tofile(cand_f32)
    cand_dense_logs = SparseLogitsTrace.write_logs(tmp_workspace / "cand_dense.logs", _split_records(cand_dense))
    cand_dense_stpk = SparseLogitsTrace.write_binary(
        tmp_workspace / "cand_dense.stpk",
        SparseLogitsTrace.read_logs(cand_dense_logs, top_k=128),
        top_k=128,
        n_vocab=n_vocab,
    )
    drep = run_kld_dense_check(kb_path, ref_stpk, cand_dense_stpk, ref_f32, cand_f32, n_vocab=n_vocab)
    assert abs(float(drep["dense_mean_kld"]) - float(drep["sparse_mean_kld"])) < 5e-4
    assert float(drep["top1_parity"]) >= 0.99
    f32_recs = SparseLogitsTrace.read_f32_dumps(ref_f32, None, n_vocab=n_vocab, top_k=128)
    assert len(f32_recs) == total_rows
    assert matrix["fp16_self"]["overall"]["mean_kld"] == pytest.approx(0.0, abs=1e-9)
    assert matrix["fp16_self"]["overall"]["rel_ppl_pct"] == pytest.approx(0.0, abs=1e-9)
    assert matrix["loopspec"]["overall"]["top1_agree_pct"] == pytest.approx(100.0)


@pytest.mark.feature("F15", "F16")
@pytest.mark.target_platform("mac")
def test_t4_07_macos_m5_ultra_metal_stack_with_ramdisk_and_colleague_guard(e2e_config, e2e_server_factory):
    if e2e_config.is_live:
        check_macos_colleague_processes(force=e2e_config.force_mac)
    else:
        check_macos_colleague_processes(current_user="current", ps_runner=lambda: "USER %CPU ARGS\ncurrent 12.0 /bin/zsh\n")
    ram_ctx = RamDiskContext(
        size_mib=256,
        volume_name=f"StrataE2ERam_{os.getpid()}",
        dry_run=not e2e_config.is_live,
    )
    ram_dir = None
    try:
        with ram_ctx as ram_dir:
            assert ram_dir.exists()
            with e2e_server_factory(["--single-sync", "--kv", "q8_0", "--batch", "4"]) as srv:
                assert int(srv.engine.info["batch_slots"]) == 4
                assert srv.engine_env.get("STRATA_SINGLE_SYNC") == "1"
                assert "kv=q8_0" in read_engine_stderr(srv)
                with srv.client() as cli:
                    assert cli.post("/v1/chat/completions", {
                        "messages": [{"role": "user", "content": "metal stack"}],
                        "max_tokens": 16,
                        "reasoning_effort": "none",
                    }).status == 200
    finally:
        if ram_dir is not None:
            assert not ram_dir.exists()
    if e2e_config.is_live:
        proto = run_metal_protocol_test("protocol_test.py", e2e_config.require_live_engine(), e2e_config.require_live_model())
        assert proto.returncode == 0, proto.stdout + "\n" + proto.stderr


@pytest.mark.feature("F15", "F17", "F18")
@pytest.mark.target_platform("mac")
def test_t4_08_macos_metal_vision_shm_and_multimodal_agent(e2e_config, e2e_server_factory, tmp_workspace):
    img = make_test_ppm_image(tmp_workspace / "metal_vis.png")
    b64 = base64.b64encode(img.read_bytes()).decode("ascii")
    with e2e_server_factory(["--single-sync"], vision_cfg={"gpu": False}, env_overrides={"STRATA_VISION_SHM": "1"}) as srv:
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "metal vision"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r.status == 200
    if e2e_config.is_live:
        vis_bin = e2e_config.require_live_vision()
        mmproj = e2e_config.require_live_mmproj()
        model = e2e_config.require_live_model()
        if e2e_config.vision_box_json and e2e_config.vision_box_json.exists():
            ag = run_answers_gate(e2e_config.vision_box_json, vis_bin, tmp_workspace / "ag", [img], gpu=False)
            assert ag.returncode == 0, ag.stdout + "\n" + ag.stderr
        else:
            be = run_bench_enc(vis_bin, mmproj, model, img, tmp_workspace / "enc.sve", gpu=False, repeat=1)
            assert be.returncode == 0, be.stdout + "\n" + be.stderr


@pytest.mark.feature("F6", "F15", "F16")
@pytest.mark.target_platform("mac")
def test_t4_09_macos_metal_8k_32k_quantized_kv_keepalive_gate(e2e_config, e2e_server_factory, tmp_workspace):
    with e2e_server_factory(["--single-sync", "--kv", "q8_0"], env_overrides={"STRATA_METAL_KEEPALIVE_MS": "250"}) as srv:
        assert srv.engine_env.get("STRATA_SINGLE_SYNC") == "1"
        assert "kv=q8_0" in read_engine_stderr(srv)
        with srv.client() as cli:
            assert cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "keepalive q8_0"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            }).status == 200
    if e2e_config.is_live:
        ld_bin = e2e_config.require_live_logits_dump()
        model = e2e_config.require_live_model()
        kb_path = e2e_config.require_kld_bench()
        _, toks = build_live_kld_corpus(kb_path, model, tmp_workspace / "corpus409", n_tokens=32769)
        r_res, r_p, _ = run_poly_logits_dump(ld_bin, model, toks, tmp_workspace / "ref", kv="fp16", fmt="bin")
        c_res, c_p, _ = run_poly_logits_dump(ld_bin, model, toks, tmp_workspace / "cand", kv="q8_0", fmt="bin")
        assert r_res.returncode == 0 and c_res.returncode == 0
        verify_stpk_header(r_p, min_vocab=1000, min_records=100)
        verify_stpk_header(c_p, min_vocab=1000, min_records=100)
        rep = score_stpk_files(kb_path, r_p, c_p)
        assert_kld_gate(
            rep,
            max_mean_kld=0.05,
            max_abs_dppl_pct=2.0,
            min_top1_pct=85.0,
            required_buckets=("0-4K", "4-16K", "16-32K", "overall"),
        )
        return
    kb_path = e2e_config.require_kld_bench()
    rng = np.random.default_rng(409)
    rows_r = rng.normal(0.0, 2.0, size=(64, 256)).astype(np.float32)
    rows_c = (rows_r + rng.normal(0.0, 0.01, size=(64, 256))).astype(np.float32)
    rp = SparseLogitsTrace.write_logs(
        tmp_workspace / "r409.logs",
        [(0, 0, rows_r[0:16]), (1, 4096, rows_r[16:32]), (2, 16384, rows_r[32:48]), (3, 28000, rows_r[48:64])],
    )
    cp = SparseLogitsTrace.write_logs(
        tmp_workspace / "c409.logs",
        [(0, 0, rows_c[0:16]), (1, 4096, rows_c[16:32]), (2, 16384, rows_c[32:48]), (3, 28000, rows_c[48:64])],
    )
    r_stpk = SparseLogitsTrace.write_binary(tmp_workspace / "r409.stpk", SparseLogitsTrace.read_logs(rp, top_k=128), top_k=128, n_vocab=256)
    c_stpk = SparseLogitsTrace.write_binary(tmp_workspace / "c409.stpk", SparseLogitsTrace.read_logs(cp, top_k=128), top_k=128, n_vocab=256)
    rep = score_stpk_files(kb_path, r_stpk, c_stpk)
    assert_kld_gate(
        rep,
        max_mean_kld=0.05,
        max_abs_dppl_pct=2.5,
        min_top1_pct=90.0,
        required_buckets=("0-4K", "4-16K", "16-32K", "overall"),
    )


@pytest.mark.feature("F2", "F3", "F4", "F13", "F18")
def test_t4_10_cross_platform_failover_save_restore_vram_and_drain_soak(e2e_server_factory, tmp_workspace):
    save_dir = tmp_workspace / "slots"
    save_dir.mkdir()
    with e2e_server_factory(["--max-context", "8192", "--vram-pool", "--vram-reserve-mib", "512"], slot_save_path=save_dir) as srv:
        with srv.client() as cli:
            assert cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "stateful turn"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            }).status == 200
            assert cli.post("/slots/0?action=save", {"filename": "soak.bin"}).status == 200
            assert cli.post("/v1/vram", {"reserve_mib": 1536}).status == 200
            srv.engine.close()
            assert not srv.engine.alive()
            r_after = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "recovered turn"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r_after.status == 200
            assert cli.post("/slots/0?action=restore", {"filename": "soak.bin"}).status == 200
            srv.service.draining = True
            drain_r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "during drain"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert drain_r.status == 503
            assert drain_r.json()["error"]["code"] == "server_draining"
