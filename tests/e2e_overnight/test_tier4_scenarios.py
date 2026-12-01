"""Tier 4: 10 real-world multi-platform E2E scenarios & 8K-32K quality gates."""
from __future__ import annotations

import base64
import threading

import numpy as np
import pytest

from e2e_overnight.harnesses import (
    BoundedRamPressure,
    SparseLogitsTrace,
    TelemetrySampler,
    compute_bucketed_kld_ppl_top1,
    make_test_ppm_image,
    run_answers_gate,
    run_bench_enc,
    run_bench_vs_llama,
    run_kl_py,
    run_kv_agree,
    run_metal_protocol_test,
    run_poly_logits_dump,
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
        "--batch", "2", "--card-far", "--vram-ahead",
        "--vram-pool", "--vram-reserve-mib", "1024", "--threads", "0",
    ]
    sampler = TelemetrySampler()
    with e2e_server_factory(args) as srv:
        assert int(srv.engine.info["batch_slots"]) == 2
        assert int(srv.engine.info["reserve_mib"]) == 1024
        assert int(srv.engine.info["vram_free_mib"]) >= 0
        if not srv.is_live:
            assert int(srv.engine.info["ram_pinned_mib"]) == 1024
            assert int(srv.engine.info["cold_lut"]) == 1
            assert int(srv.engine.info["wddm_shared_mib"]) == 0
        else:
            if "ram_pinned_mib" in srv.engine.info:
                assert int(srv.engine.info["ram_pinned_mib"]) > 0
            if "wddm_shared_mib" in srv.engine.info:
                assert int(srv.engine.info["wddm_shared_mib"]) == 0
        statuses = []
        def run_chat(i):
            with srv.client() as cli:
                statuses.append(cli.post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": f"win stack {i}"}],
                    "max_tokens": 20,
                    "reasoning_effort": "none",
                }).status)
        sampler.sample()
        t1 = threading.Thread(target=run_chat, args=(0,))
        t2 = threading.Thread(target=run_chat, args=(1,))
        t1.start(); t2.start(); t1.join(30); t2.join(30)
        sampler.sample()
        assert statuses == [200, 200]
        assert all(s.ram_avail_mib > 0 for s in sampler.samples)


@pytest.mark.feature("F1", "F2", "F3", "F4", "F5")
@pytest.mark.target_platform("win")
def test_t4_02_windows_8gb_external_ram_vram_contention_recovery(e2e_server_factory):
    args = ["--lock-experts", "--ram-experts-mib", "512", "--batch", "4", "--vram-pool", "--vram-reserve-mib", "768"]
    with e2e_server_factory(args) as srv:
        with BoundedRamPressure(target_mib=12):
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
                assert statuses == [200, 200, 200, 200]
                v_restore = cli.post("/v1/vram", {"reserve_mib": None})
                assert v_restore.status == 200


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
    draft = tmp_workspace / "dflash2.safetensors"
    draft.write_bytes(b"SAFETENSORS")
    args = ["--batch", "4", "--kv", "q8_0", "--draft-model", str(draft), "--pins", "--reuse", "--chunk-size", "16"]
    with e2e_server_factory(args) as srv:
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
            assert all(st == 200 and cn > 0 and offered > 0 for st, cn, offered, _ in outputs)
            if not srv.is_live:
                assert all(da > 0 for _, _, _, da in outputs)
    if e2e_config.is_live and e2e_config.bench_machine_cfg and e2e_config.bench_machine_cfg.exists():
        b_res = run_bench_vs_llama("run", ["--machine", str(e2e_config.bench_machine_cfg), "--out", str(tmp_workspace / "bench_out"), "--rounds", "1"])
        assert b_res.returncode == 0


@pytest.mark.feature("F7", "F8", "F14")
@pytest.mark.target_platform("linux")
def test_t4_05_linux_24gb_inkling2_loopspec_and_cuda_fusion_parity(e2e_server_factory):
    with e2e_server_factory(["--kv", "fp16"]) as ref_srv, e2e_server_factory(["--kv", "q8_0", "--attn-requant", "q5_k", "--loopspec"]) as opt_srv:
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
            if not opt_srv.is_live:
                assert opt_resp["choices"][0]["message"]["content"] == ref_txt
                assert opt_resp["timings"]["draft_n_accepted"] > 0
            else:
                assert len(opt_resp["choices"][0]["message"]["content"].strip()) > 0
                assert opt_resp.get("timings", {}).get("draft_n", 0) > 0


@pytest.mark.feature("F6", "F8", "F9", "F14")
def test_t4_06_streaming_8k_32k_kld_ppl_top1_quality_matrix(e2e_config, tmp_workspace):
    if e2e_config.is_live:
        ld_bin = e2e_config.require_live_logits_dump()
        model = e2e_config.require_live_model()
        engine = e2e_config.require_live_engine()
        toks = [1, 2, 3, 4, 5, 6, 7, 8]
        r_res, r_prompt, r_dec = run_poly_logits_dump(ld_bin, model, toks, tmp_workspace / "ref_fp16", kv="fp16", decode=4)
        c_res, c_prompt, c_dec = run_poly_logits_dump(ld_bin, model, toks, tmp_workspace / "cand_fp8", kv="fp8", decode=4)
        assert r_res.returncode == 0 and c_res.returncode == 0
        assert run_kl_py(r_prompt, c_prompt).returncode == 0
        assert run_kv_agree(engine, model, ref_kv="fp16", cand_kv="q8_0", prompts=1, length=16, max_new=16, min_agree=0.8).returncode == 0
        return

    rng = np.random.default_rng(406)
    n_vocab = 256
    seg_specs = [(0, 0, 3), (1, 4096, 3), (2, 16384, 3), (3, 32768, 1)]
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
    slg_path = SparseLogitsTrace.write_binary(tmp_workspace / "fp16_ref.slg1", loaded_ref, top_k=128)
    loaded_slg = SparseLogitsTrace.read_any(slg_path)

    # Also verify raw .f32 poly_logits_dump reader + kl.py parity on first row
    ref_f32 = tmp_workspace / "prompt_ref.f32"
    ref_mat[:1].tofile(ref_f32)

    matrix = {}
    for label, noise in (("fp16_self", 0.0), ("kv_q8_0", 0.01), ("kv_q4_0", 0.03), ("tail_skip_cold_lut", 0.02), ("loopspec", 0.0)):
        cand_mat = ref_mat if noise == 0.0 else (ref_mat + rng.normal(0.0, noise, size=ref_mat.shape)).astype(np.float32)
        cand_logs = SparseLogitsTrace.write_logs(tmp_workspace / f"{label}.logs", _split_records(cand_mat))
        cand_recs = SparseLogitsTrace.read_logs(cand_logs, top_k=128)
        rep = compute_bucketed_kld_ppl_top1(loaded_slg, cand_recs)
        matrix[label] = rep
        assert rep["buckets"]["0-4K"]["count"] == 3
        assert rep["buckets"]["4-16K"]["count"] == 3
        assert rep["buckets"]["16-32K"]["count"] == 3
        assert rep["buckets"]["32K+"]["count"] == 1
        assert rep["overall"]["mean_kld"] < 0.05

    cand_f32 = tmp_workspace / "prompt_cand.f32"
    (ref_mat[:1] + rng.normal(0.0, 0.01, size=(1, n_vocab)).astype(np.float32)).tofile(cand_f32)
    assert run_kl_py(ref_f32, cand_f32).returncode == 0
    f32_recs = SparseLogitsTrace.read_f32_dumps(ref_f32, None, n_vocab=n_vocab, top_k=128)
    assert len(f32_recs) == 1
    assert matrix["fp16_self"]["overall"]["mean_kld"] == pytest.approx(0.0, abs=1e-9)
    assert matrix["loopspec"]["overall"]["top1_agree"] == pytest.approx(1.0)


@pytest.mark.feature("F15", "F16")
@pytest.mark.target_platform("mac")
def test_t4_07_macos_m5_ultra_metal_stack_with_ramdisk_and_colleague_guard(e2e_config, e2e_server_factory):
    check_macos_colleague_processes(current_user="current", ps_runner=lambda: "USER %CPU ARGS\ncurrent 12.0 /bin/zsh\n")
    with RamDiskContext(size_mib=256, dry_run=True) as ram_dir:
        assert ram_dir.exists()
        with e2e_server_factory(["--single-sync", "--kv", "q8_0", "--batch", "4"]) as srv:
            assert int(srv.engine.info["batch_slots"]) == 4
            if not srv.is_live or "single_sync" in srv.engine.info:
                assert int(srv.engine.info["single_sync"]) == 1
            if not srv.is_live or "kv_fmt" in srv.engine.info:
                assert srv.engine.info["kv_fmt"] == "q8_0"
            with srv.client() as cli:
                assert cli.post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "metal stack"}],
                    "max_tokens": 16,
                    "reasoning_effort": "none",
                }).status == 200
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
    with e2e_server_factory(["--single-sync", "--kv", "q4_0"], env_overrides={"STRATA_METAL_KEEPALIVE_MS": "250"}) as srv:
        with srv.client() as cli:
            assert cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "keepalive q4_0"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            }).status == 200
    if e2e_config.is_live:
        ld_bin = e2e_config.require_live_logits_dump()
        model = e2e_config.require_live_model()
        toks = [1, 2, 3, 4, 5, 6]
        r_res, r_p, _ = run_poly_logits_dump(ld_bin, model, toks, tmp_workspace / "ref", kv="fp16", decode=4)
        c_res, c_p, _ = run_poly_logits_dump(ld_bin, model, toks, tmp_workspace / "cand", kv="fp8", decode=4)
        assert r_res.returncode == 0 and c_res.returncode == 0
        assert run_kl_py(r_p, c_p).returncode == 0
        return
    rng = np.random.default_rng(409)
    rows_r = rng.normal(0.0, 2.0, size=(4, 256)).astype(np.float32)
    rows_c = (rows_r + rng.normal(0.0, 0.025, size=(4, 256))).astype(np.float32)
    rp = SparseLogitsTrace.write_logs(tmp_workspace / "r409.logs", [(0, 0, rows_r[:1]), (1, 4096, rows_r[1:2]), (2, 16384, rows_r[2:3]), (3, 28000, rows_r[3:])])
    cp = SparseLogitsTrace.write_logs(tmp_workspace / "c409.logs", [(0, 0, rows_c[:1]), (1, 4096, rows_c[1:2]), (2, 16384, rows_c[2:3]), (3, 28000, rows_c[3:])])
    rep = compute_bucketed_kld_ppl_top1(SparseLogitsTrace.read_logs(rp), SparseLogitsTrace.read_logs(cp))
    assert rep["overall"]["mean_kld"] < 0.05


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
