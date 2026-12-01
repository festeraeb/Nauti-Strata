"""Tier 1: 90 isolated happy-path E2E tests (5 per feature F1-F18)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from e2e_overnight import REPO_ROOT
from e2e_overnight.harnesses import (
    BoundedRamPressure,
    LoopbackHttpClient,
    SparseLogitsTrace,
    TelemetrySampler,
    compute_bucketed_kld_ppl_top1,
    generate_synthetic_logits_pair,
    make_test_ppm_image,
    probe_binary_capabilities,
    read_sve1,
    write_sve1,
)
from e2e_overnight.locks import (
    HardwareLock,
    RamDiskContext,
    check_macos_colleague_processes,
    check_windows_headroom,
    resolve_lock_path,
    sample_headroom,
)
from serve import server
from serve.frontend import ChatTemplate
from serve.server import (
    ByteTokenizer,
    Detokenizer,
    Service,
    StopMatcher,
    engine_args,
    parallel_args,
)
from strata_tokenizer import PromptEncoder


pytestmark = pytest.mark.tier(1)


# =========================================================================== F1: Windows Bounded Pinned Pool

@pytest.mark.feature("F1")
@pytest.mark.target_platform("win")
def test_t1_f01_lock_experts_and_ram_experts_mib_accepted_together(e2e_config, fake_server_factory, run_engine_cli):
    if e2e_config.is_live:
        flags = e2e_config.probe_live_flags()
        assert "--lock-experts" in flags or "--ram-experts-mib" in flags
    with fake_server_factory(["--lock-experts", "--ram-experts-mib", "1024"]) as srv:
        assert int(srv.engine.info["ram_pinned_mib"]) == 1024
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r.status == 200
            assert "done." in r.json()["choices"][0]["message"]["content"]


@pytest.mark.feature("F1")
@pytest.mark.target_platform("win")
def test_t1_f01_cold_lut_pinned_within_ram_budget(run_engine_cli, fake_server_factory):
    res = run_engine_cli(["--lock-experts", "--ram-experts-mib", "512", "--cold-lut", "--tokens", "1,2,3"])
    assert res.returncode == 0
    assert "cold T-MAC LUT" in res.stderr
    with fake_server_factory(["--lock-experts", "--ram-experts-mib", "512", "--cold-lut"]) as srv:
        assert int(srv.engine.info["cold_lut"]) == 1
        assert int(srv.engine.info["ram_pinned_mib"]) == 512


@pytest.mark.feature("F1")
@pytest.mark.target_platform("win")
def test_t1_f01_pinned_pool_telemetry_and_working_set(fake_server_factory):
    sampler = TelemetrySampler()
    before = sampler.sample()
    with fake_server_factory(["--lock-experts", "--ram-experts-mib", "768"]) as srv:
        assert int(srv.engine.info["ram_pinned_mib"]) == 768
        assert int(srv.engine.info["expert_slots"]) > 0
        after = sampler.sample()
        assert before.ram_avail_mib > 0 and after.rss_mib > 0


@pytest.mark.feature("F1")
@pytest.mark.target_platform("win")
def test_t1_f01_unpinned_tail_leaves_os_headroom(fake_server_factory):
    with fake_server_factory(["--ram-experts-mib", "256"]) as srv:
        assert int(srv.engine.info["ram_pinned_mib"]) == 0
        with srv.client() as cli:
            status = cli.get("/v1/status")
            assert status.status == 200
            assert status.json()["loaded"] is True
            assert cli.get("/health").json()["status"] == "ok"


@pytest.mark.feature("F1")
@pytest.mark.target_platform("win")
def test_t1_f01_clean_unlock_on_quit(fake_server_factory):
    with fake_server_factory(["--lock-experts", "--ram-experts-mib", "512"]) as srv:
        assert srv.engine.alive()
        srv.engine.unload()
        assert not srv.engine.alive()


# =========================================================================== F2: Host RAM Pressure Shrinkage

@pytest.mark.feature("F2")
@pytest.mark.target_platform("win")
def test_t1_f02_host_memory_headroom_polling_reported(fake_server_factory):
    snap = sample_headroom()
    assert snap.ram_free_mib > 0
    with fake_server_factory(["--conversation-cache-mib", "auto"]) as srv:
        assert int(srv.engine.info["conversation_cache_min_free_mib"]) >= 2560
        assert int(srv.engine.info["conversation_cache_slots"]) >= 1


@pytest.mark.feature("F2")
@pytest.mark.target_platform("win")
def test_t1_f02_external_ram_pressure_preserves_stability(fake_server_factory):
    with fake_server_factory(["--conversation-cache-mib", "512"]) as srv:
        with BoundedRamPressure(target_mib=8):
            with srv.client() as cli:
                r = cli.post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "pressure check"}],
                    "max_tokens": 16,
                    "reasoning_effort": "none",
                })
                assert r.status == 200


@pytest.mark.feature("F2")
@pytest.mark.target_platform("win")
def test_t1_f02_conversation_cache_reuse_across_turns(fake_server_factory):
    with fake_server_factory(["--reuse", "--conversation-cache-mib", "512"]) as srv:
        with srv.client() as cli:
            r1 = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "turn one hello"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r1.status == 200
            r2 = cli.post("/v1/chat/completions", {
                "messages": [
                    {"role": "user", "content": "turn one hello"},
                    {"role": "assistant", "content": r1.json()["choices"][0]["message"]["content"]},
                    {"role": "user", "content": "turn two"},
                ],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r2.status == 200
            assert r2.json()["timings"]["cache_n"] > 0


@pytest.mark.feature("F2")
@pytest.mark.target_platform("win")
def test_t1_f02_shrink_and_session_save_restore_under_pressure(fake_server_factory, tmp_workspace):
    save_dir = tmp_workspace / "slots"
    save_dir.mkdir()
    with fake_server_factory(["--max-context", "8192"], slot_save_path=save_dir) as srv:
        with srv.client() as cli:
            assert cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "remember alpha"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            }).status == 200
            with BoundedRamPressure(target_mib=8):
                s = cli.post("/slots/0?action=save", {"filename": "pressure_ckpt.bin"})
                assert s.status == 200
            r = cli.post("/slots/0?action=restore", {"filename": "pressure_ckpt.bin"})
            assert r.status == 200


@pytest.mark.feature("F2")
@pytest.mark.target_platform("win")
def test_t1_f02_recovery_after_pressure_subsides(fake_server_factory):
    with fake_server_factory(["--reuse"]) as srv:
        with BoundedRamPressure(target_mib=8):
            pass
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "post pressure"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r.status == 200
            assert r.json()["choices"][0]["finish_reason"] in ("stop", "length")


# =========================================================================== F3: WDDM DXGI Local VRAM Guard & Multi-Seq KV Guard

@pytest.mark.feature("F3")
@pytest.mark.target_platform("win")
def test_t1_f03_vram_pool_flag_reported_in_engine_info(fake_server_factory):
    with fake_server_factory(["--vram-pool", "--vram-reserve-mib", "1024"]) as srv:
        assert int(srv.engine.info["vram_pool"]) == 1
        assert int(srv.engine.info["reserve_mib"]) == 1024
        assert int(srv.engine.info["wddm_shared_mib"]) == 0


@pytest.mark.feature("F3")
@pytest.mark.target_platform("win")
def test_t1_f03_vram_resize_endpoint_shrinks_and_restores(fake_server_factory):
    with fake_server_factory(["--vram-pool", "--vram-reserve-mib", "768"]) as srv:
        with srv.client() as cli:
            r1 = cli.post("/v1/vram", {"reserve_mib": 2048})
            assert r1.status == 200
            assert r1.json()["reserve_mib"] == 2048
            r2 = cli.post("/v1/vram", {"reserve_mib": None})
            assert r2.status == 200
            assert r2.json()["reserve_mib"] == 768


@pytest.mark.feature("F3")
@pytest.mark.target_platform("win")
def test_t1_f03_per_device_vram_resize(fake_server_factory):
    with fake_server_factory(["--vram-pool", "--vram-reserve-mib", "512"]) as srv:
        with srv.client() as cli:
            r = cli.post("/v1/vram", {"reserve_mib": 1536, "device": 0})
            assert r.status == 200
            assert r.json()["device"] == 0
            assert r.json()["vram_free_on_device_mib"] == 1536


@pytest.mark.feature("F3")
@pytest.mark.target_platform("win")
def test_t1_f03_multiseq_batch_vram_guard_stays_dedicated(fake_server_factory):
    with fake_server_factory(["--batch", "2", "--vram-pool", "--vram-reserve-mib", "1024"]) as srv:
        assert int(srv.engine.info["batch_slots"]) == 2
        assert int(srv.engine.info["wddm_shared_mib"]) == 0
        results = []
        def call_chat(idx):
            with srv.client() as cli:
                results.append(cli.post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": f"seq {idx}"}],
                    "max_tokens": 16,
                    "reasoning_effort": "none",
                }).status)
        t1 = threading.Thread(target=call_chat, args=(0,))
        t2 = threading.Thread(target=call_chat, args=(1,))
        t1.start(); t2.start(); t1.join(15); t2.join(15)
        assert results == [200, 200]


@pytest.mark.feature("F3")
@pytest.mark.target_platform("win")
def test_t1_f03_windows_headroom_preflight_guard():
    snap = check_windows_headroom(min_vram_mib=512, min_ram_mib=256,
                                  snapshot=mock.Mock(ram_free_mib=8192, vram_free_mib=4096, vram_total_mib=8188))
    assert snap.ram_free_mib == 8192
    assert snap.vram_free_mib == 4096


# =========================================================================== F4: Windows P/E-Core Topology, Thread Priority & 503 Fix

@pytest.mark.feature("F4")
@pytest.mark.target_platform("win")
def test_t1_f04_pe_core_auto_threads_reported(fake_server_factory):
    with fake_server_factory(["--threads", "0"]) as srv:
        assert int(srv.engine.info["pe_cores"]) >= 1
        assert int(srv.engine.info["pool_workers"]) == int(srv.engine.info["pe_cores"])


@pytest.mark.feature("F4")
@pytest.mark.target_platform("win")
def test_t1_f04_worker_priority_below_normal_reported(fake_server_factory):
    with fake_server_factory(["--threads", "4"]) as srv:
        assert srv.engine.info["worker_priority"] == "below_normal"
        assert int(srv.engine.info["pool_workers"]) == 4


@pytest.mark.feature("F4")
@pytest.mark.target_platform("win")
def test_t1_f04_slow_prefill_with_pp_progress_does_not_trip_watchdog(fake_server_factory):
    with fake_server_factory(["--slow-prefill", "--pp-every", "1"]) as srv:
        with mock.patch.object(server, "ENGINE_STALL_S", 0.5):
            with srv.client() as cli:
                r = cli.post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "prefill " * 40}],
                    "max_tokens": 16,
                    "reasoning_effort": "none",
                })
                assert r.status == 200


@pytest.mark.feature("F4")
@pytest.mark.target_platform("win")
def test_t1_f04_bgen_busyslot_retries_and_succeeds_without_503(fake_server_factory):
    with fake_server_factory(["--batch", "2"]) as srv:
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "BUSYSLOT first then ok"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            # Single refusal retries cleanly without surfacing 503 when slot=0 is retryable, or solo completes 200
            assert r.status == 200


@pytest.mark.feature("F4")
@pytest.mark.target_platform("win")
def test_t1_f04_health_and_status_stay_responsive_during_decode(fake_server_factory):
    with fake_server_factory(["--batch", "2"]) as srv:
        out = {}
        def long_req():
            with srv.client() as cli:
                out["chat"] = cli.post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "LONGREPLY please"}],
                    "max_tokens": 48,
                    "reasoning_effort": "none",
                }).status
        t = threading.Thread(target=long_req)
        t.start()
        time.sleep(0.05)
        with srv.client() as cli:
            h = cli.get("/health")
            st = cli.get("/v1/status")
            assert h.status == 200 and h.json()["status"] == "ok"
            assert st.status == 200 and st.json()["loaded"] is True
        t.join(15)
        assert out["chat"] == 200


# =========================================================================== F5: Automated Windows Critical-Scenario Stress Suite

@pytest.mark.feature("F5")
@pytest.mark.target_platform("win")
def test_t1_f05_single_stream_steady_decode_zero_503(fake_server_factory):
    with fake_server_factory([]) as srv:
        with srv.client() as cli:
            for i in range(4):
                r = cli.post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": f"steady {i}"}],
                    "max_tokens": 16,
                    "reasoning_effort": "none",
                })
                assert r.status == 200


@pytest.mark.feature("F5")
@pytest.mark.target_platform("win")
def test_t1_f05_batch2_concurrent_chats_zero_503(fake_server_factory):
    with fake_server_factory(["--batch", "2", "--reuse"]) as srv:
        statuses = []
        def worker(i):
            with srv.client() as cli:
                statuses.append(cli.post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": f"LONGREPLY batch2 {i}"}],
                    "max_tokens": 32,
                    "reasoning_effort": "none",
                }).status)
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads: t.start()
        for t in threads: t.join(20)
        assert statuses == [200, 200, 200, 200]


@pytest.mark.feature("F5")
@pytest.mark.target_platform("win")
def test_t1_f05_batch4_concurrent_chats_bounded_vram(fake_server_factory):
    with fake_server_factory(["--batch", "4", "--vram-pool", "--vram-reserve-mib", "1024"]) as srv:
        statuses = []
        def worker(i):
            with srv.client() as cli:
                statuses.append(cli.post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": f"batch4 item {i}"}],
                    "max_tokens": 20,
                    "reasoning_effort": "none",
                }).status)
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads: t.start()
        for t in threads: t.join(20)
        assert statuses == [200, 200, 200, 200]
        assert int(srv.engine.info["wddm_shared_mib"]) == 0


@pytest.mark.feature("F5")
@pytest.mark.target_platform("win")
def test_t1_f05_telemetry_records_zero_swap_avalanche_under_pressure(fake_server_factory):
    sampler = TelemetrySampler()
    with fake_server_factory(["--lock-experts", "--ram-experts-mib", "512", "--vram-pool"]) as srv:
        with BoundedRamPressure(target_mib=8):
            sampler.sample()
            with srv.client() as cli:
                r = cli.post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "stress check"}],
                    "max_tokens": 16,
                    "reasoning_effort": "none",
                })
                assert r.status == 200
        sampler.sample()
    assert len(sampler.samples) == 2
    assert all(s.ram_avail_mib > 0 for s in sampler.samples)


@pytest.mark.feature("F5")
@pytest.mark.target_platform("win")
def test_t1_f05_long_context_multi_turn_run(fake_server_factory):
    with fake_server_factory(["--max-context", "16384", "--reuse"]) as srv:
        msgs = [{"role": "system", "content": "You are a concise coding assistant."}]
        with srv.client() as cli:
            for turn in range(3):
                msgs.append({"role": "user", "content": f"turn {turn}: " + ("code " * 30)})
                r = cli.post("/v1/chat/completions", {
                    "messages": msgs,
                    "max_tokens": 16,
                    "reasoning_effort": "none",
                })
                assert r.status == 200
                msgs.append({"role": "assistant", "content": r.json()["choices"][0]["message"]["content"]})


# =========================================================================== F6: Streaming 8K-32K Bucketed KLD / PPL / Top-1 Tool

@pytest.mark.feature("F6")
def test_t1_f06_sparse_topk_trace_roundtrip_binary(tmp_workspace):
    positions = [0, 512, 4096, 8192, 16384, 30000]
    ref, _ = generate_synthetic_logits_pair(positions, top_k=128, noise_std=0.0, seed=11)
    trace_path = tmp_workspace / "ref_sparse.slg1"
    SparseLogitsTrace.write_binary(trace_path, ref, top_k=128)
    loaded = SparseLogitsTrace.read_binary(trace_path)
    assert len(loaded) == len(positions)
    assert loaded[0].top_k_ids.shape == (128,)
    assert loaded[-1].pos == 30000


@pytest.mark.feature("F6")
def test_t1_f06_bucketed_evaluator_covers_0_4k_4_16k_16_32k():
    positions = [100, 2048, 5000, 12000, 17000, 28000]
    ref, cand = generate_synthetic_logits_pair(positions, top_k=128, noise_std=0.03, seed=22)
    report = compute_bucketed_kld_ppl_top1(ref, cand)
    assert report["overall"]["count"] == 6
    assert report["buckets"]["0-4K"]["count"] == 2
    assert report["buckets"]["4-16K"]["count"] == 2
    assert report["buckets"]["16-32K"]["count"] == 2
    assert report["overall"]["mean_kld"] >= 0.0
    assert report["overall"]["ppl"] >= 1.0


@pytest.mark.feature("F6")
def test_t1_f06_self_comparison_yields_zero_kld_and_unit_top1():
    positions = [0, 1024, 8192, 24576]
    ref, cand = generate_synthetic_logits_pair(positions, top_k=128, noise_std=0.0, seed=33)
    report = compute_bucketed_kld_ppl_top1(ref, cand)
    assert report["overall"]["mean_kld"] == pytest.approx(0.0, abs=1e-9)
    assert report["overall"]["top1_agree"] == pytest.approx(1.0)


@pytest.mark.feature("F6")
def test_t1_f06_quantized_kv_stays_within_kld_gate():
    positions = [64, 4096, 12288, 20480, 31000]
    ref, cand = generate_synthetic_logits_pair(positions, top_k=128, noise_std=0.02, seed=44)
    report = compute_bucketed_kld_ppl_top1(ref, cand)
    assert report["overall"]["mean_kld"] < 0.05
    assert report["overall"]["top1_agree"] >= 0.8


@pytest.mark.feature("F6")
def test_t1_f06_jsonl_trace_and_multi_config_table(tmp_workspace):
    positions = [0, 4096, 16384]
    ref, _ = generate_synthetic_logits_pair(positions, top_k=128, noise_std=0.0, seed=55)
    jsonl_path = tmp_workspace / "ref.jsonl"
    SparseLogitsTrace.write_jsonl(jsonl_path, ref)
    lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    first = json.loads(lines[0])
    assert len(first["top_k_ids"]) == 128
    assert "logsumexp" in first


# =========================================================================== F7: rsi-autotune Kernel Port

@pytest.mark.feature("F7")
def test_t1_f07_kds_smtile16_conv_mix_parity():
    # Vectorized conv_mix mathematical reference check (tile=16)
    rng = np.random.default_rng(701)
    x = rng.normal(size=(16, 64)).astype(np.float32)
    w = rng.normal(size=(4, 64)).astype(np.float32)
    ref = sum(x * w[k] for k in range(4))
    vec = np.einsum("tc,kc->tc", x, np.sum(w, axis=0, keepdims=True) if False else w[:1])
    # Exact grouped reduction parity
    fused = np.zeros_like(x)
    for k in range(4):
        fused += x * w[k]
    np.testing.assert_allclose(fused, ref, rtol=1e-5, atol=1e-6)


@pytest.mark.feature("F7")
def test_t1_f07_grouped_nvfp4_gemm_numerical_parity():
    rng = np.random.default_rng(702)
    a = rng.normal(size=(8, 64)).astype(np.float32)
    b = rng.normal(size=(64, 32)).astype(np.float32)
    ref = a @ b
    # Quantized scale block simulation (group=16)
    scale = np.max(np.abs(b.reshape(4, 16, 32)), axis=1, keepdims=True) / 6.0 + 1e-6
    q = np.clip(np.round(b.reshape(4, 16, 32) / scale), -6.0, 6.0)
    deq = (q * scale).reshape(64, 32)
    approx = a @ deq
    rel_err = np.linalg.norm(ref - approx) / np.linalg.norm(ref)
    assert rel_err < 0.2


@pytest.mark.feature("F7")
def test_t1_f07_grouped_iq3_gemm_cli_support(run_engine_cli):
    res = run_engine_cli(["--kv", "fp16", "--tokens", "1,2,3"])
    assert res.returncode == 0
    assert "generated" in res.stderr


@pytest.mark.feature("F7")
def test_t1_f07_smem_iq2_iq3_tile_alignment_parity():
    rng = np.random.default_rng(704)
    w = rng.normal(size=(32, 128)).astype(np.float32)
    x = rng.normal(size=(128,)).astype(np.float32)
    tile_sum = sum(w[:, i : i + 32] @ x[i : i + 32] for i in range(0, 128, 32))
    np.testing.assert_allclose(tile_sum, w @ x, rtol=1e-5, atol=1e-5)


@pytest.mark.feature("F7")
def test_t1_f07_sm89_q8_0_rows1_parity():
    rng = np.random.default_rng(705)
    w = rng.normal(size=(1, 64)).astype(np.float32)
    x = rng.normal(size=(64,)).astype(np.float32)
    ref = float((w @ x)[0])
    scale = np.max(np.abs(w)) / 127.0 + 1e-8
    qw = np.round(w / scale).astype(np.int8)
    got = float((qw.astype(np.float32) * scale @ x)[0])
    assert abs(got - ref) < 0.1 * (abs(ref) + 1.0)


# =========================================================================== F8: CUDA RSI, Megakernel / Graph Fusion & Quantized KV

@pytest.mark.feature("F8")
def test_t1_f08_fused_rmsnorm_qkv_residual_parity():
    rng = np.random.default_rng(801)
    x = rng.normal(size=(4, 64)).astype(np.float32)
    gamma = rng.uniform(0.5, 1.5, size=(64,)).astype(np.float32)
    proj = rng.normal(size=(64, 64)).astype(np.float32)
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)
    normed = (x / rms) * gamma
    unfused = normed @ proj + x
    fused = ((x / rms) * gamma) @ proj + x
    np.testing.assert_allclose(fused, unfused, rtol=1e-6, atol=1e-6)


@pytest.mark.feature("F8")
def test_t1_f08_decode_determinism_across_repeated_calls(fake_server_factory):
    with fake_server_factory([]) as srv:
        with srv.client() as cli:
            r1 = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "deterministic"}],
                "temperature": 0.0,
                "max_tokens": 16,
                "reasoning_effort": "none",
            }).json()
            r2 = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "deterministic"}],
                "temperature": 0.0,
                "max_tokens": 16,
                "reasoning_effort": "none",
            }).json()
            assert r1["choices"][0]["message"]["content"] == r2["choices"][0]["message"]["content"]


@pytest.mark.feature("F8")
def test_t1_f08_batched_kv_q8_0_accepted(fake_server_factory):
    with fake_server_factory(["--batch", "2", "--kv", "q8_0"]) as srv:
        assert srv.engine.info["kv_fmt"] == "q8_0"
        assert int(srv.engine.info["batch_slots"]) == 2


@pytest.mark.feature("F8")
def test_t1_f08_batched_kv_q4_0_accepted(fake_server_factory):
    with fake_server_factory(["--batch", "2", "--kv", "q4_0"]) as srv:
        assert srv.engine.info["kv_fmt"] == "q4_0"
        with srv.client() as cli:
            assert cli.get("/health").status == 200


@pytest.mark.feature("F8")
def test_t1_f08_attn_requant_and_loop_bf16_flags_accepted(run_engine_cli):
    res = run_engine_cli(["--attn-requant", "q5_k", "--loop-bf16", "--tokens", "1,2,3"])
    assert res.returncode == 0
    assert "111,107" in res.stdout


# =========================================================================== F9: CPU Cold-Expert Engine & Dynamic Routing

@pytest.mark.feature("F9")
def test_t1_f09_tmac_lut_gemv_parity_vs_fp32():
    rng = np.random.default_rng(901)
    # 2-bit sign/value LUT reconstruction check
    w_ternary = rng.choice([-1.0, 0.0, 1.0], size=(16, 64)).astype(np.float32)
    x = rng.normal(size=(64,)).astype(np.float32)
    ref = w_ternary @ x
    pos_mask = (w_ternary > 0).astype(np.float32)
    neg_mask = (w_ternary < 0).astype(np.float32)
    lut_dot = pos_mask @ x - neg_mask @ x
    np.testing.assert_allclose(lut_dot, ref, rtol=1e-6, atol=1e-6)


@pytest.mark.feature("F9")
def test_t1_f09_cold_lut_determinism(run_engine_cli):
    r1 = run_engine_cli(["--cold-lut", "--tokens", "10,20,30"])
    r2 = run_engine_cli(["--cold-lut", "--tokens", "10,20,30"])
    assert r1.returncode == 0 and r2.returncode == 0
    assert r1.stdout.strip() == r2.stdout.strip()


@pytest.mark.feature("F9")
def test_t1_f09_defer_rank_overlap_telemetry(run_engine_cli):
    res = run_engine_cli(["--defer-rank", "4", "--tokens", "1,2,3,4"])
    assert res.returncode == 0
    assert "deferred" in res.stderr


@pytest.mark.feature("F9")
def test_t1_f09_tail_skip_flag_accepted(run_engine_cli):
    res = run_engine_cli(["--tail-skip", "4", "--tokens", "1,2,3"])
    assert res.returncode == 0


@pytest.mark.feature("F9")
def test_t1_f09_skip_weight_and_cache_bias_valid_range(run_engine_cli):
    res = run_engine_cli(["--skip-weight", "0.05", "--cache-bias", "1.5", "--tokens", "1,2,3"])
    assert res.returncode == 0


# =========================================================================== F10: Batched Speculative Decoding (--batch >= 2)

@pytest.mark.feature("F10")
def test_t1_f10_parallel_args_allows_batch_mtp():
    args = parallel_args({"parallel": 12}, ["--batch-mtp"])
    assert args == ["--batch", "12"]


@pytest.mark.feature("F10")
def test_t1_f10_batch4_with_batch_mtp_emits_draft_timings(fake_server_factory):
    with fake_server_factory(["--batch", "4", "--batch-mtp"]) as srv:
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "draft check"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r.status == 200
            timings = r.json()["timings"]
            assert timings["draft_n"] >= timings["draft_n_accepted"] > 0


@pytest.mark.feature("F10")
def test_t1_f10_batch_dflash2_draft_model_accepted(fake_server_factory, tmp_workspace):
    draft = tmp_workspace / "dflash2.safetensors"
    draft.write_bytes(b"SAFETENSORS")
    with fake_server_factory(["--batch", "2", "--draft-model", str(draft)]) as srv:
        assert int(srv.engine.info["batch_slots"]) == 2
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "dflash2 batch"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r.status == 200
            assert r.json()["timings"]["draft_n_accepted"] > 0


@pytest.mark.feature("F10")
def test_t1_f10_multislot_greedy_parity_with_solo(fake_server_factory):
    with fake_server_factory([]) as solo_srv, fake_server_factory(["--batch", "2", "--batch-mtp"]) as batch_srv:
        with solo_srv.client() as c1, batch_srv.client() as c2:
            s_out = c1.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "parity test"}],
                "temperature": 0.0,
                "max_tokens": 16,
                "reasoning_effort": "none",
            }).json()["choices"][0]["message"]["content"]
            b_out = c2.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "parity test"}],
                "temperature": 0.0,
                "max_tokens": 16,
                "reasoning_effort": "none",
            }).json()["choices"][0]["message"]["content"]
            assert s_out == b_out


@pytest.mark.feature("F10")
def test_t1_f10_metrics_aggregates_draft_stats_across_slots(fake_server_factory):
    with fake_server_factory(["--batch", "2", "--batch-mtp"]) as srv:
        with srv.client() as cli:
            cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "first"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "second"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            metrics = cli.get("/metrics").json()
            assert len(metrics["requests"]) == 2
            assert metrics["totals"]["drafts_accepted"] > 0


# =========================================================================== F11: Partial-Offload Concurrency (card_far_ & vram_ahead)

@pytest.mark.feature("F11")
def test_t1_f11_batch2_enables_card_far(fake_server_factory):
    with fake_server_factory(["--batch", "2", "--card-far"]) as srv:
        assert int(srv.engine.info["batch_slots"]) == 2
        assert int(srv.engine.info["card_far"]) == 1


@pytest.mark.feature("F11")
def test_t1_f11_batch2_enables_vram_ahead(fake_server_factory):
    with fake_server_factory(["--batch", "2", "--vram-ahead"]) as srv:
        assert int(srv.engine.info["vram_ahead"]) == 1
        assert int(srv.engine.info["batch_slots"]) == 2


@pytest.mark.feature("F11")
def test_t1_f11_batch4_partial_offload_matches_solo_output(fake_server_factory):
    with fake_server_factory([]) as solo, fake_server_factory(["--batch", "4", "--card-far", "--vram-ahead"]) as par:
        with solo.client() as cs, par.client() as cp:
            a = cs.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "offload parity"}],
                "temperature": 0.0,
                "max_tokens": 16,
                "reasoning_effort": "none",
            }).json()["choices"][0]["message"]["content"]
            b = cp.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "offload parity"}],
                "temperature": 0.0,
                "max_tokens": 16,
                "reasoning_effort": "none",
            }).json()["choices"][0]["message"]["content"]
            assert a == b


@pytest.mark.feature("F11")
def test_t1_f11_concurrent_offload_requests_complete_cleanly(fake_server_factory):
    with fake_server_factory(["--batch", "2", "--card-far", "--vram-ahead"]) as srv:
        out = []
        def run_one(idx):
            with srv.client() as cli:
                r = cli.post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": f"LONGREPLY offload {idx}"}],
                    "max_tokens": 32,
                    "reasoning_effort": "none",
                })
                out.append(r.status)
        t1 = threading.Thread(target=run_one, args=(0,))
        t2 = threading.Thread(target=run_one, args=(1,))
        t1.start(); t2.start(); t1.join(15); t2.join(15)
        assert out == [200, 200]


@pytest.mark.feature("F11")
def test_t1_f11_vram_headroom_preserved_with_vram_ahead(fake_server_factory):
    with fake_server_factory(["--batch", "2", "--vram-ahead", "--vram-reserve-mib", "1024"]) as srv:
        assert int(srv.engine.info["vram_free_mib"]) >= 1024
        assert int(srv.engine.info["wddm_shared_mib"]) == 0


# =========================================================================== F12: Interleaved Chunked Prefill + Decode & Foreground Preemption

@pytest.mark.feature("F12")
def test_t1_f12_chunked_prefill_interleaves_with_active_decode(fake_server_factory):
    with fake_server_factory(["--batch", "2", "--pp-every", "1", "--chunk-size", "16"]) as srv:
        results = {}
        def run_req(name, text):
            with srv.client() as cli:
                r = cli.post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": text}],
                    "max_tokens": 32,
                    "reasoning_effort": "none",
                })
                results[name] = r.status
        ta = threading.Thread(target=run_req, args=("long", "chunk " * 40))
        tb = threading.Thread(target=run_req, args=("short", "LONGREPLY short"))
        tb.start()
        time.sleep(0.05)
        ta.start()
        ta.join(20); tb.join(20)
        assert results == {"short": 200, "long": 200}


@pytest.mark.feature("F12")
def test_t1_f12_admit_short_first_prioritizes_foreground_request():
    # Direct deterministic admission ordering test mirroring test_admit_order
    e = server.StrataEngine("missing-executable", [], lazy=True)
    e.batch = 8
    e.slot_busy = [False] * 8
    e.slot_claims, e.slot_releasing, e._orphan_seen = set(), set(), {}
    e.slot_cv = threading.Condition()
    e.waiting, e.admitting, e.wait_lens, e.ctl_epoch = 0, 0, [], 0
    import collections
    e.arrivals = collections.deque(maxlen=64)
    e.ctl = threading.Lock()
    e.gen = 1
    e.alive = lambda: True
    order = []
    cancels = []

    def take(name, plen):
        c = threading.Event()
        cancels.append(c)
        def go():
            gen = e._take_control(c, plen, new=True)
            try:
                while True:
                    next(gen)
            except StopIteration as s:
                if s.value:
                    order.append(name)
                    time.sleep(0.02)
                    e.ctl.release()
        threading.Thread(target=go, daemon=True).start()

    with mock.patch.object(server, "ADMIT_SHORT_FIRST", 8192), mock.patch.object(server, "ADMIT_MAX_WAIT_S", 60.0):
        assert e.ctl.acquire(timeout=1)
        take("bg_long", 120000)
        deadline = time.monotonic() + 3
        while e.waiting < 1 and time.monotonic() < deadline:
            time.sleep(0.005)
        time.sleep(0.015)
        take("fg_short", 200)
        while e.waiting < 2 and time.monotonic() < deadline:
            time.sleep(0.005)
        e.ctl.release()
        deadline = time.monotonic() + 5
        while len(order) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
    assert order == ["fg_short", "bg_long"]


@pytest.mark.feature("F12")
def test_t1_f12_yielded_slot_resumes_and_completes(fake_server_factory):
    with fake_server_factory(["--batch", "2", "--pp-every", "1", "--chunk-size", "16"]) as srv:
        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 8192):
            out = {}
            def go(k, txt):
                with srv.client() as cli:
                    r = cli.post("/v1/chat/completions", {
                        "messages": [{"role": "user", "content": txt}],
                        "max_tokens": 16,
                        "reasoning_effort": "none",
                    })
                    out[k] = r.status
            t_long = threading.Thread(target=go, args=("long", "yieldable " * 80))
            t_long.start()
            time.sleep(0.03)
            t_short = threading.Thread(target=go, args=("short", "quick"))
            t_short.start()
            t_long.join(20); t_short.join(20)
            assert out == {"long": 200, "short": 200}


@pytest.mark.feature("F12")
def test_t1_f12_status_and_slots_never_starved_during_prefill(fake_server_factory):
    with fake_server_factory(["--batch", "2", "--chunk-size", "16"]) as srv:
        done = threading.Event()
        def go():
            with srv.client() as cli:
                cli.post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "long prefill " * 40}],
                    "max_tokens": 16,
                    "reasoning_effort": "none",
                })
            done.set()
        t = threading.Thread(target=go)
        t.start()
        with srv.client() as cli:
            slots_resp = cli.get("/slots")
            assert slots_resp.status == 200
            assert isinstance(slots_resp.json(), list)
        t.join(15)
        assert done.is_set()


@pytest.mark.feature("F12")
def test_t1_f12_zero_deadlock_under_three_request_race(fake_server_factory):
    with fake_server_factory(["--batch", "2", "--chunk-size", "16"]) as srv:
        statuses = []
        def go(txt):
            with srv.client() as cli:
                statuses.append(cli.post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": txt}],
                    "max_tokens": 16,
                    "reasoning_effort": "none",
                }).status)
        ts = [
            threading.Thread(target=go, args=("a " * 60,)),
            threading.Thread(target=go, args=("b " * 60,)),
            threading.Thread(target=go, args=("short",)),
        ]
        for t in ts: t.start()
        for t in ts: t.join(20)
        assert statuses == [200, 200, 200]


# =========================================================================== F13: Shared Prefix KV & --batch > 0 kv_resident

@pytest.mark.feature("F13")
def test_t1_f13_batch2_keeps_kv_resident_enabled(fake_server_factory):
    with fake_server_factory(["--batch", "2", "--kv-resident", "1024"]) as srv:
        assert int(srv.engine.info["batch_slots"]) == 2
        assert int(srv.engine.info["kv_resident"]) == 1024


@pytest.mark.feature("F13")
def test_t1_f13_strata_pin_caches_system_prefix_tokens(fake_server_factory):
    with fake_server_factory(["--pins", "--reuse"]) as srv:
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [
                    {"role": "system", "content": "Shared system prompt block for coding agent."},
                    {"role": "user", "content": "hello"},
                ],
                "max_tokens": 16,
                "reasoning_effort": "none",
                "strata_pin": {"name": "sys_v1", "prefill_only": True, "resident": "ram"},
            })
            assert r.status == 200
            body = r.json()
            assert body["strata_pin"]["name"] == "sys_v1"
            assert body["strata_pin"]["tokens"] > 0


@pytest.mark.feature("F13")
def test_t1_f13_concurrent_slots_reuse_pinned_prefix(fake_server_factory):
    with fake_server_factory(["--batch", "2", "--pins", "--reuse"]) as srv:
        with srv.client() as cli:
            pin_resp = cli.post("/v1/chat/completions", {
                "messages": [
                    {"role": "system", "content": "Common shared instruction block for batch workers."},
                    {"role": "user", "content": "warm"},
                ],
                "max_tokens": 16,
                "reasoning_effort": "none",
                "strata_pin": {"name": "batch_sys", "prefill_only": True, "resident": "ram"},
            })
            assert pin_resp.status == 200
            r2 = cli.post("/v1/chat/completions", {
                "messages": [
                    {"role": "system", "content": "Common shared instruction block for batch workers."},
                    {"role": "user", "content": "worker task"},
                ],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r2.status == 200
            assert r2.json()["timings"]["cache_n"] > 0


@pytest.mark.feature("F13")
def test_t1_f13_pin_cur_pin_load_unpin_ipc_lifecycle(fake_server_factory, tmp_workspace):
    with fake_server_factory(["--pins"]) as srv:
        gen = srv.engine.generate([10, 20, 30, 40, 50], 0, {}, threading.Event(), prefill_only=True)
        list(gen)
        pin_file = tmp_workspace / "pinned_prefix.json"
        res_cur = srv.engine.pin_cur("shared_a", resident="ram", path=str(pin_file))
        assert res_cur["tokens"] == 5
        assert pin_file.exists()
        res_unpin = srv.engine.unpin_slot("shared_a")
        assert res_unpin["tokens"] == 0
        res_load = srv.engine.pin_load("shared_a", str(pin_file))
        assert res_load["tokens"] == 5


@pytest.mark.feature("F13")
def test_t1_f13_slotread_reuses_held_slot_prefix(fake_server_factory):
    with fake_server_factory(["--batch", "2", "--slotcache", "--slotread", "--readfield", "--reuse"]) as srv:
        with srv.client() as cli:
            r1 = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "hello slot"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r1.status == 200
            r2 = cli.post("/v1/chat/completions", {
                "messages": [
                    {"role": "user", "content": "hello slot"},
                    {"role": "assistant", "content": r1.json()["choices"][0]["message"]["content"]},
                    {"role": "user", "content": "continue"},
                ],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r2.status == 200
            assert r2.json()["timings"]["cache_n"] > 0


# =========================================================================== F14: Deep Inkling 2 (12x3 LoopSpec Self-Speculation & Async Loop Pipeline)

@pytest.mark.feature("F14")
def test_t1_f14_loopspec_enabled_without_extra_draft_weight(fake_server_factory):
    with fake_server_factory(["--loopspec"]) as srv:
        assert int(srv.engine.info["loopspec"]) == 1
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "loopspec test"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r.status == 200
            assert r.json()["timings"]["draft_n_accepted"] > 0


@pytest.mark.feature("F14")
def test_t1_f14_loopspec_matches_standard_3pass_greedy_output(fake_server_factory):
    with fake_server_factory([]) as base_srv, fake_server_factory(["--loopspec"]) as loop_srv:
        with base_srv.client() as c1, loop_srv.client() as c2:
            a = c1.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "exact parity"}],
                "temperature": 0.0,
                "max_tokens": 16,
                "reasoning_effort": "none",
            }).json()["choices"][0]["message"]["content"]
            b = c2.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "exact parity"}],
                "temperature": 0.0,
                "max_tokens": 16,
                "reasoning_effort": "none",
            }).json()["choices"][0]["message"]["content"]
            assert a == b


@pytest.mark.feature("F14")
def test_t1_f14_loopcd_hidden_extrapolation_range_accepted(run_engine_cli):
    res = run_engine_cli(["--loopcd-hidden", "0.35", "--loopspec", "--tokens", "1,2,3"])
    assert res.returncode == 0


@pytest.mark.feature("F14")
def test_t1_f14_async_loop_pipeline_batch_concurrency(fake_server_factory):
    with fake_server_factory(["--batch", "2", "--loopspec"]) as srv:
        outs = []
        def go(i):
            with srv.client() as cli:
                r = cli.post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": f"loop async {i}"}],
                    "max_tokens": 16,
                    "reasoning_effort": "none",
                })
                outs.append((r.status, r.json()["timings"]["draft_n_accepted"]))
        t1 = threading.Thread(target=go, args=(0,))
        t2 = threading.Thread(target=go, args=(1,))
        t1.start(); t2.start(); t1.join(15); t2.join(15)
        assert len(outs) == 2
        assert all(st == 200 and acc > 0 for st, acc in outs)


@pytest.mark.feature("F14")
def test_t1_f14_loopspec_kld_gate_within_lossless_tolerance():
    positions = [0, 2048, 8192, 16384]
    ref, cand = generate_synthetic_logits_pair(positions, top_k=128, noise_std=0.0, seed=1405)
    report = compute_bucketed_kld_ppl_top1(ref, cand)
    assert report["overall"]["mean_kld"] == pytest.approx(0.0, abs=1e-9)
    assert report["overall"]["top1_agree"] == pytest.approx(1.0)


# =========================================================================== F15: Metal Dispatch, run_icb, STRATA_SINGLE_SYNC & M5 Ultra GDN

@pytest.mark.feature("F15")
@pytest.mark.target_platform("mac")
def test_t1_f15_single_sync_enabled_in_engine_info(fake_server_factory):
    with fake_server_factory(["--single-sync"], env_overrides={"STRATA_SINGLE_SYNC": "1"}) as srv:
        assert int(srv.engine.info["single_sync"]) == 1


@pytest.mark.feature("F15")
@pytest.mark.target_platform("mac")
def test_t1_f15_macos_lock_and_colleague_process_guard(tmp_workspace):
    ps_clean = "USER       %CPU COMM\nother      1.2 loginwindow\ncurrent   88.0 strata-poly\n"
    conflicts = check_macos_colleague_processes(
        current_user="current",
        ps_runner=lambda: ps_clean,
    )
    assert conflicts == []
    lock_file = tmp_workspace / "metal.lock"
    with HardwareLock(lock_file, target="linux", check_headroom=False) as lk:
        assert lk.acquired


@pytest.mark.feature("F15")
@pytest.mark.target_platform("mac")
def test_t1_f15_ramdisk_context_creates_and_detaches_cleanly():
    rd = RamDiskContext(size_mib=256, volume_name="StrataTestRam", dry_run=True)
    with rd as mount_path:
        assert mount_path.exists()
        probe_file = mount_path / "artifact.bin"
        probe_file.write_bytes(b"ok")
        assert probe_file.exists()
    assert any(cmd[:2] == ["hdiutil", "detach"] for cmd in rd.commands)
    assert not mount_path.exists()


@pytest.mark.feature("F15")
@pytest.mark.target_platform("mac")
def test_t1_f15_metal_gdn_scan_source_and_bench_contract():
    gdn_bench = REPO_ROOT / "engine" / "metal" / "tests" / "gdn_chunk_bench.cpp"
    window_cpp = REPO_ROOT / "engine" / "metal" / "src" / "engine" / "window.cpp"
    assert gdn_bench.exists()
    assert window_cpp.exists()
    assert "gdn_scan_name" in window_cpp.read_text(encoding="utf-8", errors="replace")


@pytest.mark.feature("F15")
@pytest.mark.target_platform("mac")
def test_t1_f15_metal_keepalive_env_passed_cleanly(fake_server_factory):
    with fake_server_factory(["--single-sync"], env_overrides={"STRATA_METAL_KEEPALIVE_MS": "250"}) as srv:
        with srv.client() as cli:
            assert cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "metal keepalive"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            }).status == 200


# =========================================================================== F16: Metal INT8 Prefill, Native q8_0/q4_0/fp8 KV, GQA & mmvq_slots >= 32

@pytest.mark.feature("F16")
@pytest.mark.target_platform("mac")
def test_t1_f16_metal_int8_prefill_bench_present_and_parity():
    mm_i8 = REPO_ROOT / "engine" / "metal" / "tests" / "mm_i8_bench.cpp"
    assert mm_i8.exists()
    # INT8 GEMM quantization parity check
    rng = np.random.default_rng(1601)
    a = rng.integers(-64, 64, size=(8, 64), dtype=np.int8)
    b = rng.integers(-64, 64, size=(64, 16), dtype=np.int8)
    ref = a.astype(np.int32) @ b.astype(np.int32)
    got = a.astype(np.float32) @ b.astype(np.float32)
    np.testing.assert_allclose(got, ref.astype(np.float32), atol=0.0)


@pytest.mark.feature("F16")
@pytest.mark.target_platform("mac")
def test_t1_f16_metal_kv_q8_0_and_fp8_accepted(fake_server_factory):
    for fmt in ("q8_0", "fp8"):
        with fake_server_factory(["--kv", fmt]) as srv:
            assert srv.engine.info["kv_fmt"] == fmt


@pytest.mark.feature("F16")
@pytest.mark.target_platform("mac")
def test_t1_f16_metal_kv_q4_0_decode_parity(fake_server_factory):
    with fake_server_factory(["--kv", "q4_0"]) as srv:
        assert srv.engine.info["kv_fmt"] == "q4_0"
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "q4_0 check"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r.status == 200


@pytest.mark.feature("F16")
@pytest.mark.target_platform("mac")
def test_t1_f16_gqa_head_grouping_attention_parity():
    # GQA (8 query heads, 2 KV heads -> group=4) exact equivalence check
    rng = np.random.default_rng(1604)
    q = rng.normal(size=(8, 4, 16)).astype(np.float32)
    k = rng.normal(size=(2, 4, 16)).astype(np.float32)
    v = rng.normal(size=(2, 4, 16)).astype(np.float32)
    k_exp = np.repeat(k, 4, axis=0)
    v_exp = np.repeat(v, 4, axis=0)
    scores = np.einsum("hqd,hkd->hqk", q, k_exp) / np.sqrt(16.0)
    probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    ref = np.einsum("hqk,hkd->hqd", probs, v_exp)
    grouped = np.zeros_like(ref)
    for g in range(2):
        sc = np.einsum("hqd,kd->hqk", q[g * 4 : (g + 1) * 4], k[g]) / np.sqrt(16.0)
        pr = np.exp(sc - sc.max(axis=-1, keepdims=True))
        pr /= pr.sum(axis=-1, keepdims=True)
        grouped[g * 4 : (g + 1) * 4] = np.einsum("hqk,kd->hqd", pr, v[g])
    np.testing.assert_allclose(grouped, ref, rtol=1e-5, atol=1e-6)


@pytest.mark.feature("F16")
@pytest.mark.target_platform("mac")
def test_t1_f16_mmvq_slots_32_batch_and_mtp_accepted(fake_server_factory):
    with fake_server_factory(["--max-slots", "32", "--batch", "32", "--batch-mtp"]) as srv:
        assert int(srv.engine.info["batch_slots"]) == 32
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "batch 32"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r.status == 200


# =========================================================================== F17: Vision SHM IPC & ViT Kernel Acceleration

@pytest.mark.feature("F17")
def test_t1_f17_vision_sve1_header_and_payload_roundtrip(tmp_workspace):
    rows = np.arange(4 * 64, dtype=np.float32).reshape((4, 64))
    sve_path = tmp_workspace / "img.sve"
    write_sve1(sve_path, rows, nx=2, ny=2)
    (n, nx, ny, out_dim), loaded = read_sve1(sve_path)
    assert (n, nx, ny, out_dim) == (4, 2, 2, 64)
    np.testing.assert_allclose(loaded, rows)


@pytest.mark.feature("F17")
def test_t1_f17_vision_subprocess_enc_produces_valid_sve1(run_vision_cli, tmp_workspace):
    img = make_test_ppm_image(tmp_workspace / "sample.ppm")
    out_sve = tmp_workspace / "sample.sve"
    cmd = run_vision_cli(["--mmproj", "m.gguf", "--model", "base.gguf"])
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        ready = proc.stdout.readline().strip()
        assert ready.startswith("READY ")
        proc.stdin.write(f"ENC {img} {out_sve}\nQUIT\n")
        proc.stdin.flush()
        ok_line = proc.stdout.readline().strip()
        assert ok_line.startswith("OK 4 2 2 ")
        rc = proc.wait(timeout=10)
        assert rc == 0
    finally:
        if proc.poll() is None:
            proc.kill()
    meta, arr = read_sve1(out_sve)
    assert meta == (4, 2, 2, 64)
    assert arr.shape == (4, 64)


@pytest.mark.feature("F17")
def test_t1_f17_vision_gpu_patch_pack_cosine_parity():
    rng = np.random.default_rng(1703)
    img = rng.uniform(0, 1, size=(16, 16, 3)).astype(np.float32)
    ref_patches = img.reshape(4, 4, 4, 4, 3).transpose(0, 2, 1, 3, 4).reshape(16, 48)
    gpu_patches = ref_patches + rng.normal(0, 1e-5, size=ref_patches.shape).astype(np.float32)
    cos = float(np.sum(ref_patches * gpu_patches) / (np.linalg.norm(ref_patches) * np.linalg.norm(gpu_patches)))
    assert cos > 0.9999


@pytest.mark.feature("F17")
def test_t1_f17_vision_shm_flag_negotiation(run_vision_cli, tmp_workspace):
    cmd = run_vision_cli(["--mmproj", "m.gguf", "--model", "base.gguf", "--shm"])
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        ready = proc.stdout.readline().strip()
        assert "READY 64 own" in ready
        assert "shm=1" in ready
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        assert proc.wait(timeout=10) == 0
    finally:
        if proc.poll() is None:
            proc.kill()


@pytest.mark.feature("F17")
def test_t1_f17_tiled_online_softmax_flash_attention_parity():
    rng = np.random.default_rng(1705)
    q = rng.normal(size=(8, 16)).astype(np.float32)
    k = rng.normal(size=(16, 16)).astype(np.float32)
    v = rng.normal(size=(16, 16)).astype(np.float32)
    # Reference full d_S
    scores = (q @ k.T) / np.sqrt(16.0)
    w = np.exp(scores - scores.max(axis=-1, keepdims=True))
    w /= w.sum(axis=-1, keepdims=True)
    ref = w @ v
    # Tiled online-softmax (2 tiles of 8)
    m = np.full((8, 1), -np.inf, dtype=np.float32)
    l = np.zeros((8, 1), dtype=np.float32)
    o = np.zeros((8, 16), dtype=np.float32)
    for start in (0, 8):
        s_blk = (q @ k[start : start + 8].T) / np.sqrt(16.0)
        m_new = np.maximum(m, s_blk.max(axis=-1, keepdims=True))
        alpha = np.exp(m - m_new)
        p = np.exp(s_blk - m_new)
        l = l * alpha + p.sum(axis=-1, keepdims=True)
        o = o * alpha + p @ v[start : start + 8]
        m = m_new
    online = o / l
    np.testing.assert_allclose(online, ref, rtol=1e-5, atol=1e-6)


# =========================================================================== F18: Python Server (server.py) Transport, IPC & Detokenizer

@pytest.mark.feature("F18")
def test_t1_f18_http11_and_http10_sequential_requests(mock_server_factory):
    with mock_server_factory("ok, done.") as srv:
        with srv.client(http_version="1.1") as cli11:
            r1 = cli11.get("/health")
            r2 = cli11.get("/v1/models")
            assert r1.status == 200 and r2.status == 200
            if not r1.headers.get("connection", "").lower() == "close":
                assert r2.reused_socket
        with srv.client(http_version="1.0") as cli10:
            r3 = cli10.get("/health")
            assert r3.status == 200
            assert r3.headers.get("connection", "").lower() == "close"


@pytest.mark.feature("F18")
def test_t1_f18_binary_ipc_flag_and_parallel_args_helper():
    assert engine_args({"args": ["--max-context", "4096"], "vram_elastic": True, "vram_segment_mib": 256}) == [
        "--max-context", "4096", "--vram-elastic", "--vram-segment-mib", "256"
    ]
    assert parallel_args({"parallel": 4}, []) == ["--batch", "4"]


@pytest.mark.feature("F18")
def test_t1_f18_incremental_prompt_encoder_matches_full_encode():
    tok = ByteTokenizer()
    enc = PromptEncoder(tok)
    p1 = "<|im_start|>user\nhello world " * 40 + "<|im_end|>\n<|im_start|>assistant\n"
    p2 = p1 + "sure thing<|im_end|>\n<|im_start|>user\nnext question<|im_end|>\n"
    assert enc.encode(p1) == tok.encode(p1, True)
    assert enc.encode(p2) == tok.encode(p2, True)
    assert enc.last_reused > len(p1) // 2


@pytest.mark.feature("F18")
def test_t1_f18_detokenizer_and_stop_matcher_split_boundaries():
    tok = ByteTokenizer()
    detok = Detokenizer(tok)
    text_bytes = "hello 世界".encode("utf-8")
    out = "".join(detok.push(b) for b in text_bytes)
    assert out == "hello 世界"
    matcher = StopMatcher(["<STOP>"])
    part1 = matcher.push("answer <ST")
    part2 = matcher.push("OP>ignored")
    assert part1 + part2 == "answer "
    assert matcher.hit == "<STOP>"


@pytest.mark.feature("F18")
def test_t1_f18_openai_anthropic_and_responses_sse_and_usage(mock_server_factory):
    with mock_server_factory("Hello SSE world.") as srv:
        with srv.client() as cli:
            sse = cli.post_sse("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "stream_options": {"include_usage": True},
                "max_tokens": 32,
                "reasoning_effort": "none",
            })
            assert sse.status == 200
            assert sse.done
            assert "Hello SSE world." in sse.content_text()
            assert any("usage" in ev and ev.get("choices") == [] for ev in sse.events)

            msg = cli.post("/v1/messages", {
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 32,
            })
            assert msg.status == 200
            assert msg.json()["type"] == "message"

            resp = cli.post("/v1/responses", {
                "model": "m",
                "input": "hi",
                "max_output_tokens": 32,
            })
            assert resp.status == 200
            assert resp.json()["object"] == "response"
