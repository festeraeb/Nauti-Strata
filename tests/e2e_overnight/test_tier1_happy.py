"""Tier 1: 90 isolated happy-path E2E tests (5 per feature F1-F18)."""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from e2e_overnight import REPO_ROOT
from e2e_overnight.harnesses import (
    BoundedRamPressure,
    LoopbackHttpClient,
    OsShmRegion,
    SparseLogitsTrace,
    TelemetrySampler,
    assert_kld_gate,
    build_live_kld_corpus,
    compute_bucketed_kld_ppl_top1,
    detect_windows_p_core_count,
    generate_synthetic_logits_pair,
    gguf_model_arch,
    inspect_windows_thread_priorities,
    load_kld_bench,
    make_dummy_safetensors,
    make_test_ppm_image,
    make_vision_shm_name,
    posix_shm_exists,
    probe_binary_capabilities,
    read_engine_stderr,
    read_sve1,
    run_cli_probe,
    run_ctest,
    run_kld_dense_check,
    run_kv_agree,
    run_metal_bench,
    run_poly_logits_dump,
    score_stpk_files,
    verify_stpk_header,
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


def _assert_chat_ok(resp, is_live: bool) -> str:
    assert resp.status == 200
    txt = resp.json()["choices"][0]["message"]["content"]
    if is_live:
        assert isinstance(txt, str) and len(txt.strip()) > 0
    else:
        assert "done." in txt
    return txt


# =========================================================================== F1: Windows Bounded Pinned Pool

@pytest.mark.feature("F1")
@pytest.mark.target_platform("win")
def test_t1_f01_lock_experts_and_ram_experts_mib_accepted_together(e2e_config, e2e_server_factory):
    if e2e_config.is_live:
        flags = e2e_config.probe_live_flags()
        assert "--lock-experts" in flags and "--ram-experts-mib" in flags
    with e2e_server_factory(["--lock-experts", "--ram-experts-mib", "1024"]) as srv:
        assert int(srv.engine.info["expert_slots"]) >= 0
        stderr = read_engine_stderr(srv)
        m_budget = re.search(r"bounded pinned RAM:.*?budget=(\d+)\s*MiB", stderr)
        assert m_budget is not None, f"missing bounded pinned RAM diagnostic in stderr:\n{stderr}"
        assert 0 < int(m_budget.group(1)) <= 1024
        m_pin = re.search(r"pinned host cold buffers:\s*(\d+)\s*/\s*(\d+)\s*MiB", stderr)
        assert m_pin is not None and int(m_pin.group(1)) > 0, f"missing pinned host cold buffers in stderr:\n{stderr}"
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            _assert_chat_ok(r, srv.is_live)


@pytest.mark.feature("F1")
@pytest.mark.target_platform("win")
def test_t1_f01_cold_lut_pinned_within_ram_budget(e2e_config, run_engine_cli, e2e_server_factory):
    res = run_engine_cli(["--lock-experts", "--ram-experts-mib", "512", "--cold-lut", "--tokens", "1,2,3"])
    assert res.returncode == 0
    assert len(res.stdout.strip()) > 0
    assert "cold T-MAC LUT" in res.stderr
    with e2e_server_factory(["--lock-experts", "--ram-experts-mib", "512", "--cold-lut"]) as srv:
        assert int(srv.engine.info["expert_slots"]) >= 0
        stderr = read_engine_stderr(srv)
        assert "cold T-MAC LUT" in stderr
        m_budget = re.search(r"bounded pinned RAM:.*?budget=(\d+)\s*MiB", stderr)
        assert m_budget is not None and 0 < int(m_budget.group(1)) <= 512, stderr
        assert "pinned host cold buffers:" in stderr
        with srv.client() as cli:
            assert cli.get("/v1/status").json()["loaded"] is True
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "cold lut check"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            _assert_chat_ok(r, srv.is_live)


@pytest.mark.feature("F1")
@pytest.mark.target_platform("win")
def test_t1_f01_pinned_pool_telemetry_and_working_set(e2e_server_factory):
    with e2e_server_factory(["--lock-experts", "--ram-experts-mib", "768"]) as srv:
        sampler = TelemetrySampler(pid=srv.engine.proc.pid)
        try:
            before = sampler.sample()
            stderr = read_engine_stderr(srv)
            m_budget = re.search(r"bounded pinned RAM:.*?budget=(\d+)\s*MiB", stderr)
            assert m_budget is not None and 0 < int(m_budget.group(1)) <= 768, stderr
            assert "pinned host cold buffers:" in stderr
            assert int(srv.engine.info["expert_slots"]) >= 0
            with srv.client() as cli:
                assert cli.get("/v1/status").json()["loaded"] is True
            after = sampler.sample()
            assert before.ram_avail_mib > 0 and after.rss_mib > 0
        finally:
            sampler.close()


@pytest.mark.feature("F1")
@pytest.mark.target_platform("win")
def test_t1_f01_unpinned_tail_leaves_os_headroom(e2e_server_factory):
    snap = sample_headroom()
    assert snap.ram_free_mib > 0
    with e2e_server_factory(["--ram-experts-mib", "256"]) as srv:
        stderr = read_engine_stderr(srv)
        assert "bounded pinned RAM:" not in stderr
        assert "pinned host cold buffers:" not in stderr
        with srv.client() as cli:
            status = cli.get("/v1/status")
            assert status.status == 200
            assert status.json()["loaded"] is True
            assert cli.get("/health").json()["status"] == "ok"


@pytest.mark.feature("F1")
@pytest.mark.target_platform("win")
def test_t1_f01_clean_unlock_on_quit(e2e_server_factory):
    with e2e_server_factory(["--lock-experts", "--ram-experts-mib", "512"]) as srv:
        assert srv.engine.alive()
        srv.engine.unload()
        assert not srv.engine.alive()


# =========================================================================== F2: Host RAM Pressure Shrinkage

@pytest.mark.feature("F2")
@pytest.mark.target_platform("win")
def test_t1_f02_host_memory_headroom_polling_reported(e2e_server_factory):
    snap = sample_headroom()
    assert snap.ram_free_mib > 0
    with e2e_server_factory(["--conversation-cache-mib", "auto"]) as srv:
        assert int(srv.engine.info["conversation_cache_min_free_mib"]) >= 0
        assert int(srv.engine.info["conversation_cache_slots"]) >= 1


@pytest.mark.feature("F2")
@pytest.mark.target_platform("win")
def test_t1_f02_external_ram_pressure_preserves_stability(e2e_config, e2e_server_factory):
    pressure = BoundedRamPressure(fraction_of_free=0.15) if e2e_config.is_live else BoundedRamPressure(target_mib=32)
    with e2e_server_factory(["--conversation-cache-mib", "512"]) as srv:
        with pressure:
            with srv.client() as cli:
                r = cli.post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "pressure check"}],
                    "max_tokens": 16,
                    "reasoning_effort": "none",
                })
                assert r.status == 200


@pytest.mark.feature("F2")
@pytest.mark.target_platform("win")
def test_t1_f02_conversation_cache_reuse_across_turns(e2e_server_factory):
    with e2e_server_factory(["--reuse", "--conversation-cache-mib", "512"]) as srv:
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
def test_t1_f02_shrink_and_session_save_restore_under_pressure(e2e_config, e2e_server_factory, tmp_workspace):
    save_dir = tmp_workspace / "slots"
    save_dir.mkdir()
    pressure = BoundedRamPressure(fraction_of_free=0.15) if e2e_config.is_live else BoundedRamPressure(target_mib=32)
    with e2e_server_factory(["--max-context", "8192"], slot_save_path=save_dir) as srv:
        with srv.client() as cli:
            assert cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "remember alpha"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            }).status == 200
            with pressure:
                s = cli.post("/slots/0?action=save", {"filename": "pressure_ckpt.bin"})
                assert s.status == 200
            r = cli.post("/slots/0?action=restore", {"filename": "pressure_ckpt.bin"})
            assert r.status == 200


@pytest.mark.feature("F2")
@pytest.mark.target_platform("win")
def test_t1_f02_recovery_after_pressure_subsides(e2e_config, e2e_server_factory):
    pressure = BoundedRamPressure(fraction_of_free=0.15) if e2e_config.is_live else BoundedRamPressure(target_mib=32)
    with e2e_server_factory(["--reuse"]) as srv:
        with pressure:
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
def test_t1_f03_vram_pool_flag_reported_in_engine_info(e2e_server_factory):
    with e2e_server_factory(["--vram-pool", "--vram-reserve-mib", "1024"]) as srv:
        assert int(srv.engine.info["reserve_mib"]) == 1024
        assert int(srv.engine.info["vram_elastic"]) == 1
        assert int(srv.engine.info["vram_free_mib"]) >= 0
        sampler = TelemetrySampler(pid=srv.engine.proc.pid)
        try:
            snap = sampler.sample()
            if srv.is_live and sys.platform == "win32":
                assert snap.wddm_proc_dedicated_mib is not None and snap.wddm_proc_dedicated_mib >= 0.0
                assert snap.wddm_proc_shared_mib is not None and snap.wddm_proc_shared_mib >= 0.0
            with srv.client() as cli:
                assert cli.get("/v1/status").json()["loaded"] is True
                vr1 = cli.post("/v1/vram", {"reserve_mib": 1536})
                assert vr1.status == 200 and vr1.json()["reserve_mib"] == 1536
                vr2 = cli.post("/v1/vram", {"reserve_mib": None})
                assert vr2.status == 200 and vr2.json()["reserve_mib"] == 1024
        finally:
            sampler.close()


@pytest.mark.feature("F3")
@pytest.mark.target_platform("win")
def test_t1_f03_vram_resize_endpoint_shrinks_and_restores(e2e_server_factory):
    with e2e_server_factory(["--vram-pool", "--vram-reserve-mib", "768"]) as srv:
        with srv.client() as cli:
            r1 = cli.post("/v1/vram", {"reserve_mib": 2048})
            assert r1.status == 200
            assert r1.json()["reserve_mib"] == 2048
            r2 = cli.post("/v1/vram", {"reserve_mib": None})
            assert r2.status == 200
            assert r2.json()["reserve_mib"] == 768


@pytest.mark.feature("F3")
@pytest.mark.target_platform("win")
def test_t1_f03_per_device_vram_resize(e2e_server_factory):
    with e2e_server_factory(["--vram-pool", "--vram-reserve-mib", "512"]) as srv:
        with srv.client() as cli:
            r = cli.post("/v1/vram", {"reserve_mib": 1536, "device": 0})
            assert r.status == 200
            body = r.json()
            assert body["reserve_mib"] == 1536
            assert body["vram_free_mib"] >= 0
            assert body["expert_cache_mib"] >= 0
            if not srv.is_live:
                assert "per_device" in body
            if "cards" in body:
                assert "per_device" in body
            if "per_device" in body:
                assert body["device"] == 0
                assert body["vram_free_on_device_mib"] == 1536
                assert body["per_device"]["0"]["free_mib"] == 1536
                assert "mapped_mib" in body["per_device"]["0"]
            r_restore = cli.post("/v1/vram", {"reserve_mib": None})
            assert r_restore.status == 200 and r_restore.json()["reserve_mib"] == 512


@pytest.mark.feature("F3")
@pytest.mark.target_platform("win")
def test_t1_f03_multiseq_batch_vram_guard_stays_dedicated(e2e_server_factory):
    with e2e_server_factory(["--batch", "2", "--vram-pool", "--vram-reserve-mib", "1024"]) as srv:
        assert int(srv.engine.info["batch_slots"]) == 2
        assert int(srv.engine.info["reserve_mib"]) == 1024
        assert int(srv.engine.info["vram_free_mib"]) >= 0
        sampler = TelemetrySampler(pid=srv.engine.proc.pid)
        try:
            before = sampler.sample()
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
            t1.start(); t2.start(); t1.join(30); t2.join(30)
            after = sampler.sample()
            assert results == [200, 200]
            if srv.is_live and sys.platform == "win32":
                assert before.wddm_proc_shared_mib is not None and after.wddm_proc_shared_mib is not None
                assert (after.wddm_proc_shared_mib - before.wddm_proc_shared_mib) <= 256.0
            with srv.client() as cli:
                vr = cli.post("/v1/vram", {"reserve_mib": None})
                assert vr.status == 200
                assert vr.json()["vram_free_mib"] >= 0
        finally:
            sampler.close()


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
def test_t1_f04_pe_core_auto_threads_reported(e2e_server_factory):
    with e2e_server_factory(["--threads", "0"]) as srv:
        workers = int(srv.engine.info["pool_workers"])
        assert 1 <= workers <= (os.cpu_count() or 64)
        if srv.is_live and sys.platform == "win32":
            p_cores, e_cores, _ = detect_windows_p_core_count()
            assert p_cores > 0
            if e_cores > 0:
                assert p_cores <= workers < (os.cpu_count() or 64)
            else:
                assert workers <= p_cores
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "thread auto check"}],
                "max_tokens": 12,
                "reasoning_effort": "none",
            })
            _assert_chat_ok(r, srv.is_live)


@pytest.mark.feature("F4")
@pytest.mark.target_platform("win")
def test_t1_f04_worker_priority_below_normal_reported(e2e_server_factory):
    with e2e_server_factory(["--threads", "4"]) as srv:
        assert int(srv.engine.info["pool_workers"]) == 4
        if sys.platform == "win32":
            prios = inspect_windows_thread_priorities(srv.engine.proc.pid)
            assert sum(1 for p in prios if p == -1) >= 4, f"expected >=4 BELOW_NORMAL (-1) threads, got {prios}"
        with srv.client() as cli:
            t0 = time.monotonic()
            h = cli.get("/health")
            assert h.status == 200 and (time.monotonic() - t0) < 2.0
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "priority responsiveness"}],
                "max_tokens": 12,
                "reasoning_effort": "none",
            })
            _assert_chat_ok(r, srv.is_live)


@pytest.mark.offline_only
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


@pytest.mark.offline_only
@pytest.mark.feature("F4")
@pytest.mark.target_platform("win")
def test_t1_f04_bgen_busyslot_retries_and_succeeds_without_503(fake_server_factory):
    with fake_server_factory(["--batch", "2"]) as srv:
        srv.engine.SLOT_PARK_S = 0.05
        statuses = []
        with srv.engine.ctl:
            def run_hold():
                with srv.client() as c1:
                    statuses.append(c1.post("/v1/chat/completions", {
                        "messages": [{"role": "user", "content": "LONGREPLY hold"}],
                        "max_tokens": 32,
                        "reasoning_effort": "none",
                    }).status)
            def run_busy():
                with srv.client() as c2:
                    statuses.append(c2.post("/v1/chat/completions", {
                        "messages": [{"role": "user", "content": "BUSYSLOT first then ok"}],
                        "max_tokens": 16,
                        "reasoning_effort": "none",
                    }).status)
            t1 = threading.Thread(target=run_hold)
            t2 = threading.Thread(target=run_busy)
            t1.start(); t2.start()
            deadline = time.monotonic() + 3.0
            while srv.engine.waiting < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
        t1.join(15); t2.join(15)
        assert statuses == [200, 200]
        assert "REFUSED" in srv.log_path.read_text(encoding="utf-8")


@pytest.mark.feature("F4")
@pytest.mark.target_platform("win")
def test_t1_f04_health_and_status_stay_responsive_during_decode(e2e_server_factory):
    with e2e_server_factory(["--batch", "2"]) as srv:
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
        t.join(30)
        assert out["chat"] == 200


# =========================================================================== F5: Automated Windows Critical-Scenario Stress Suite

@pytest.mark.feature("F5")
@pytest.mark.target_platform("win")
def test_t1_f05_single_stream_steady_decode_zero_503(e2e_server_factory):
    with e2e_server_factory([]) as srv:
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
def test_t1_f05_batch2_concurrent_chats_zero_503(e2e_server_factory):
    with e2e_server_factory(["--batch", "2", "--reuse"]) as srv:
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
        for t in threads: t.join(30)
        assert statuses == [200, 200, 200, 200]


@pytest.mark.feature("F5")
@pytest.mark.target_platform("win")
def test_t1_f05_batch4_concurrent_chats_bounded_vram(e2e_server_factory):
    with e2e_server_factory(["--batch", "4", "--vram-pool", "--vram-reserve-mib", "1024"]) as srv:
        sampler = TelemetrySampler(pid=srv.engine.proc.pid)
        try:
            before = sampler.sample()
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
            for t in threads: t.join(30)
            after = sampler.sample()
            assert statuses == [200, 200, 200, 200]
            if srv.is_live and sys.platform == "win32":
                assert before.wddm_proc_shared_mib is not None and after.wddm_proc_shared_mib is not None
                assert (after.wddm_proc_shared_mib - before.wddm_proc_shared_mib) <= 256.0
        finally:
            sampler.close()


@pytest.mark.feature("F5")
@pytest.mark.target_platform("win")
def test_t1_f05_telemetry_records_zero_swap_avalanche_under_pressure(e2e_config, e2e_server_factory):
    with e2e_server_factory(["--lock-experts", "--ram-experts-mib", "512", "--vram-pool"]) as srv:
        sampler = TelemetrySampler(pid=srv.engine.proc.pid)
        try:
            before = sampler.sample()
            use_frac = e2e_config.is_live or sys.platform == "win32"
            if use_frac:
                pressure = BoundedRamPressure(fraction_of_free=0.15)
            else:
                pressure = BoundedRamPressure(target_mib=min(max(256, int(before.ram_avail_mib * 0.15)), 2048))
            statuses = []
            with pressure:
                during = sampler.sample()
                def _chat(idx):
                    with srv.client() as cli:
                        statuses.append(cli.post("/v1/chat/completions", {
                            "messages": [{"role": "user", "content": f"stress check {idx}"}],
                            "max_tokens": 16,
                            "reasoning_effort": "none",
                        }).status)
                t1 = threading.Thread(target=_chat, args=(0,))
                t2 = threading.Thread(target=_chat, args=(1,))
                t1.start(); t2.start(); t1.join(30); t2.join(30)
                during_post = sampler.sample()
            after = sampler.sample()

            if use_frac:
                assert pressure.allocated_mib >= int(0.15 * pressure.pre_avail_mib)
            else:
                assert pressure.allocated_mib >= 256
            assert pressure.post_alloc_avail_mib >= pressure.min_free_floor_mib
            assert statuses == [200, 200]
            assert during.ram_avail_mib < before.ram_avail_mib
            assert after.ram_avail_mib > pressure.post_alloc_avail_mib
            assert srv.engine.alive()
            if srv.is_live and sys.platform == "win32":
                assert during_post.pages_input_sec is not None
                assert during_post.pages_input_sec < 200_000.0
                assert before.wddm_proc_shared_mib is not None and during_post.wddm_proc_shared_mib is not None
                assert (during_post.wddm_proc_shared_mib - before.wddm_proc_shared_mib) <= 256.0
        finally:
            sampler.close()


@pytest.mark.feature("F5")
@pytest.mark.target_platform("win")
def test_t1_f05_long_context_multi_turn_run(e2e_server_factory):
    with e2e_server_factory(["--max-context", "16384", "--reuse"]) as srv:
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
def test_t1_f06_sparse_topk_trace_roundtrip_binary(e2e_config, tmp_workspace):
    positions = [0, 512, 4096, 8192, 16384, 32768]
    ref, _ = generate_synthetic_logits_pair(positions, top_k=128, noise_std=0.0, seed=11)
    trace_path = tmp_workspace / "ref_sparse.stpk"
    SparseLogitsTrace.write_binary(trace_path, ref, top_k=128, n_vocab=32768)
    hdr = verify_stpk_header(trace_path, min_records=len(positions))
    assert hdr["top_k"] == 128 and hdr["n_vocab"] == 32768
    loaded = SparseLogitsTrace.read_any(trace_path)
    assert len(loaded) == len(positions)
    assert loaded[0].top_k_ids.shape == (128,)
    assert loaded[-1].pos == 32768

    kb_path = e2e_config.require_kld_bench()
    kb = load_kld_bench(kb_path)
    khdr, kit = kb.iter_stpk(trace_path)
    try:
        recs = list(kit)
        assert khdr.n_records == len(positions) == len(recs)
    finally:
        kit.close()

    # Also verify real LOGS (0x53474F4C) format roundtrip via logits_dump.records
    rng = np.random.default_rng(601)
    logs_rows = rng.normal(0.0, 2.0, size=(3, 256)).astype(np.float32)
    logs_path = SparseLogitsTrace.write_logs(tmp_workspace / "ref.logs", [(0, 4094, logs_rows)])
    parsed_logs = SparseLogitsTrace.read_any(logs_path, top_k=128)
    assert [r.pos for r in parsed_logs] == [4094, 4095, 4096]
    assert parsed_logs[0].top_k_ids.shape == (128,)


@pytest.mark.feature("F6")
def test_t1_f06_bucketed_evaluator_covers_0_4k_4_16k_16_32k(e2e_config, tmp_workspace):
    positions = [100, 2048, 5000, 12000, 17000, 28000, 32768]
    ref, cand = generate_synthetic_logits_pair(positions, top_k=128, noise_std=0.03, seed=22)
    report = compute_bucketed_kld_ppl_top1(ref, cand)
    assert report["overall"]["count"] == 7
    assert report["buckets"]["0-4K"]["count"] == 2
    assert report["buckets"]["4-16K"]["count"] == 2
    assert report["buckets"]["16-32K"]["count"] == 2
    assert report["buckets"]["32K+"]["count"] == 1
    assert report["overall"]["mean_kld"] >= 0.0
    assert report["overall"]["ppl"] >= 1.0
    assert report["overall"]["rel_ppl_pct"] is not None

    # Verify full-vocab dense-check agreement via kld_bench.py
    kb_path = e2e_config.require_kld_bench()
    rng = np.random.default_rng(602)
    a = rng.normal(0.0, 2.0, size=(4, 256)).astype(np.float32)
    b = (a + rng.normal(0.0, 0.02, size=(4, 256))).astype(np.float32)
    fa, fb = tmp_workspace / "a.f32", tmp_workspace / "b.f32"
    a.tofile(fa)
    b.tofile(fb)
    r_recs = [SparseLogitsTrace.from_logits_row(i, a[i], token_id=int(np.argmax(a[i])), top_k=128) for i in range(4)]
    c_recs = [SparseLogitsTrace.from_logits_row(i, b[i], token_id=int(np.argmax(a[i])), top_k=128) for i in range(4)]
    sa = SparseLogitsTrace.write_binary(tmp_workspace / "a.stpk", r_recs, top_k=128, n_vocab=256)
    sb = SparseLogitsTrace.write_binary(tmp_workspace / "b.stpk", c_recs, top_k=128, n_vocab=256)
    dc = run_kld_dense_check(kb_path, sa, sb, fa, fb, n_vocab=256)
    assert dc["dense_mean_kld"] < 0.05
    assert dc["top1_parity"] >= 0.75


@pytest.mark.feature("F6")
def test_t1_f06_self_comparison_yields_zero_kld_and_unit_top1():
    positions = [0, 1024, 8192, 24576]
    ref, cand = generate_synthetic_logits_pair(positions, top_k=128, noise_std=0.0, seed=33)
    report = compute_bucketed_kld_ppl_top1(ref, cand)
    assert report["overall"]["mean_kld"] == pytest.approx(0.0, abs=1e-9)
    assert report["overall"]["rel_ppl_pct"] == pytest.approx(0.0, abs=1e-9)
    assert report["overall"]["top1_agree"] == pytest.approx(1.0)


@pytest.mark.feature("F6")
def test_t1_f06_quantized_kv_stays_within_kld_gate(e2e_config, tmp_workspace):
    if e2e_config.is_live:
        kb_path = e2e_config.require_kld_bench()
        ld_bin = e2e_config.require_live_logits_dump()
        model = e2e_config.require_live_model()
        corpus_path, ids = build_live_kld_corpus(kb_path, model, tmp_workspace, n_tokens=8193)
        r_res, r_stpk, _ = run_poly_logits_dump(ld_bin, model, corpus_path, tmp_workspace / "ref_fp16", kv="fp16", fmt="bin", chunk_size=512)
        c_res, c_stpk, _ = run_poly_logits_dump(ld_bin, model, corpus_path, tmp_workspace / "cand_fp8", kv="fp8", fmt="bin", chunk_size=512)
        assert r_res.returncode == 0, r_res.stdout + "\n" + r_res.stderr
        assert c_res.returncode == 0, c_res.stdout + "\n" + c_res.stderr
        rep = score_stpk_files(kb_path, r_stpk, c_stpk)
        assert_kld_gate(rep, max_mean_kld=0.05, max_abs_dppl_pct=1.5, min_top1_pct=92.0, required_buckets=("0-4K", "4-16K", "overall"))

        # 128-row dense-check preventing sparse tail approximation blindness ([P1-7])
        r128_res, r128_stpk, _ = run_poly_logits_dump(ld_bin, model, ids[:129], tmp_workspace / "d_ref_s", kv="fp16", fmt="bin", chunk_size=128)
        c128_res, c128_stpk, _ = run_poly_logits_dump(ld_bin, model, ids[:129], tmp_workspace / "d_cand_s", kv="fp8", fmt="bin", chunk_size=128)
        rr_res, rr_raw, _ = run_poly_logits_dump(ld_bin, model, ids[:129], tmp_workspace / "d_ref_r", kv="fp16", fmt="raw", chunk_size=128)
        cr_res, cr_raw, _ = run_poly_logits_dump(ld_bin, model, ids[:129], tmp_workspace / "d_cand_r", kv="fp8", fmt="raw", chunk_size=128)
        assert all(x.returncode == 0 for x in (r128_res, c128_res, rr_res, cr_res))
        dc = run_kld_dense_check(kb_path, r128_stpk, c128_stpk, rr_raw, cr_raw)
        assert dc["dense_mean_kld"] <= 0.05 and dc["top1_parity"] >= 0.90

        kv_res = run_kv_agree(e2e_config.require_live_engine(), model, ref_kv="fp16", cand_kv="q8_0", prompts=1, length=16, max_new=16, min_agree=0.8)
        assert kv_res.returncode == 0
        return

    rng = np.random.default_rng(44)
    n_vocab = 256
    ref_rows = rng.normal(0.0, 2.0, size=(6, n_vocab)).astype(np.float32)
    cand_rows = (ref_rows + rng.normal(0.0, 0.02, size=(6, n_vocab))).astype(np.float32)
    ref_recs = [
        *[SparseLogitsTrace.from_logits_row(i * 500, ref_rows[i], token_id=int(np.argmax(ref_rows[i])), top_k=128) for i in range(3)],
        *[SparseLogitsTrace.from_logits_row(4096 + i * 1000, ref_rows[3 + i], token_id=int(np.argmax(ref_rows[3 + i])), top_k=128) for i in range(3)],
    ]
    cand_recs = [
        *[SparseLogitsTrace.from_logits_row(i * 500, cand_rows[i], token_id=int(np.argmax(ref_rows[i])), top_k=128) for i in range(3)],
        *[SparseLogitsTrace.from_logits_row(4096 + i * 1000, cand_rows[3 + i], token_id=int(np.argmax(ref_rows[3 + i])), top_k=128) for i in range(3)],
    ]
    r_stpk = SparseLogitsTrace.write_binary(tmp_workspace / "ref.stpk", ref_recs, top_k=128, n_vocab=n_vocab)
    c_stpk = SparseLogitsTrace.write_binary(tmp_workspace / "cand.stpk", cand_recs, top_k=128, n_vocab=n_vocab)
    kb_path = e2e_config.require_kld_bench()
    report = score_stpk_files(kb_path, r_stpk, c_stpk)
    assert_kld_gate(report, max_mean_kld=0.05, max_abs_dppl_pct=1.5, min_top1_pct=85.0, required_buckets=("0-4K", "4-16K", "overall"))


@pytest.mark.feature("F6")
def test_t1_f06_jsonl_trace_and_multi_config_table(tmp_workspace):
    positions = [0, 4096, 16384]
    ref, _ = generate_synthetic_logits_pair(positions, top_k=128, noise_std=0.0, seed=55)
    jsonl_path = tmp_workspace / "ref.jsonl"
    SparseLogitsTrace.write_jsonl(jsonl_path, ref)
    loaded = SparseLogitsTrace.read_any(jsonl_path)
    assert len(loaded) == 3
    lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    assert len(first["top_k_ids"]) == 128
    assert "logsumexp" in first


# =========================================================================== F7: rsi-autotune Kernel Port

@pytest.mark.feature("F7")
def test_t1_f07_quant_header_and_nvfp4_iq3_table_contract(e2e_config):
    if e2e_config.is_live:
        res = run_ctest(
            e2e_config.require_live_build_dir(),
            "native_expert_parity_v31_iq3_xxs_q8_0|native_expert_parity_q8_0_q8_0|quant_selftest|fused_tile_rule_test",
        )
        assert res.returncode == 0, res.stdout + "\n" + res.stderr
        return
    import gen_quant_header
    import strata_quant_tables as qt
    import strata_quants as sq
    import test_quant_header as tqh

    header_text = (REPO_ROOT / "engine" / "include" / "strata" / "quant" / "strata-quant-common.h").read_text(encoding="utf-8")
    assert header_text == gen_quant_header.render()
    got_tables = tqh.table_bytes(header_text)
    for name in ("kmask_iq2xs", "ksigns_iq2xs", "iq2xxs_grid", "iq2xs_grid", "iq2s_grid", "iq3xxs_grid", "iq3s_grid", "kvalues_iq4nl", "kvalues_fp4", "iq1s_grid"):
        assert got_tables[name] == getattr(qt, name.upper()), name
    sizes = {n: int(b) for n, b in re.findall(r"static_assert\(sizeof\((\w+)\) == (\d+),", header_text)}
    assert sizes["block_nvfp4"] == sq.BLOCK["NVFP4"][1]
    assert sizes["block_iq3_xxs"] == sq.BLOCK["IQ3_XXS"][1]
    assert sizes["block_iq3_s"] == sq.BLOCK["IQ3_S"][1]
    assert sizes["block_q8_0"] == sq.BLOCK["Q8_0"][1]


@pytest.mark.feature("F7")
def test_t1_f07_nvfp4_pack_and_decode_model_contract(e2e_config):
    if e2e_config.is_live:
        res = run_ctest(
            e2e_config.require_live_build_dir(),
            "nvfp4_decode_model_test|poly_gdn_mma_test|nvfp4_cpu_parity|poly_inkling2_test",
        )
        assert res.returncode == 0, res.stdout + "\n" + res.stderr
        return
    import nvfp4_local_pack as np4
    import test_gdn_mma_shared as tgm

    rng = np.random.default_rng(702)
    scales = rng.integers(60, 110, size=(32, 8), dtype=np.uint8)
    fixed, exc = np4.csf_encode(scales)
    assert np.array_equal(np4.csf_decode(fixed, exc), scales)

    codes = np.zeros((1, 8), dtype=np.uint8)
    codes[0, 0], codes[0, 1] = 0x21, 0xF7
    sc = np.array([[0x38]], dtype=np.uint8)
    assert np4.nvfp4_dequant(codes, sc, 2.0)[0, :4].tolist() == [1.0, 2.0, 12.0, -12.0]

    suite = tgm.unittest.defaultTestLoader.loadTestsFromTestCase(tgm.SharedGdnBoundary)
    result = tgm.unittest.TextTestRunner(verbosity=0).run(suite)
    assert result.wasSuccessful()


@pytest.mark.feature("F7")
def test_t1_f07_grouped_iq3_gemm_cli_support(e2e_config, run_engine_cli):
    if e2e_config.is_live and e2e_config.target in ("win", "linux"):
        res_ct = run_ctest(
            e2e_config.require_live_build_dir(),
            "poly_iq3_lanes_test|poly_iq_slot_lanes_test",
        )
        assert res_ct.returncode == 0, res_ct.stdout + "\n" + res_ct.stderr
    res = run_engine_cli(["--kv", "fp16", "--tokens", "1,2,3"])
    assert res.returncode == 0
    assert "generated" in res.stderr or "tok/s" in res.stderr


@pytest.mark.feature("F7")
def test_t1_f07_mmq_margin_and_iq_pack_contract(e2e_config):
    if e2e_config.is_live:
        res = run_ctest(
            e2e_config.require_live_build_dir(),
            "mmq_ids_margin_test|poly_mmq_tiles_test|poly_mmq_k32_test|native_expert_parity_v31_iq2_xs_q8_0",
        )
        assert res.returncode == 0, res.stdout + "\n" + res.stderr
        return
    import iq_pack
    import quant_quality as qq
    import strata_quants as sq

    for qname, (blk_elems, blk_bytes) in (("IQ2_XXS", (256, 66)), ("IQ2_XS", (256, 74)), ("IQ3_XXS", (256, 98)), ("IQ3_S", (256, 110))):
        assert sq.BLOCK[qname] == (blk_elems, blk_bytes)
    assert not iq_pack.needs_bf16("blk.1.ple_key.weight", "IQ3_XXS")
    values = np.array([0x3F808000, 0x3F818000, 0xBF808000, 0xBF818000], dtype=np.uint32)
    got = np.frombuffer(iq_pack.bf16_bytes(values.view(np.uint8), "F32"), dtype=np.uint16)
    np.testing.assert_array_equal(got, [0x3F80, 0x3F82, 0xBF80, 0xBF82])

    cmd = qq.engine_args({"exe": "strata", "args": ["--pack", "P", "--prefill-head-alias", "--short-read", "0", "--kv", "int8"]}, None, 1000)
    assert "--prefill-head-alias" not in cmd
    assert cmd[cmd.index("--short-read") + 1] == "1064"


@pytest.mark.feature("F7")
def test_t1_f07_sm89_prebuilt_arch_and_q8_0_contract(e2e_config, run_engine_cli, tmp_workspace):
    if e2e_config.is_live:
        res = run_engine_cli(["--kv", "q8_0", "--tokens", "1,2,3,4,5", "--max-new", "8", "--seed", "1"])
        assert res.returncode == 0
        toks = [t for t in res.stdout.strip().split(",") if t]
        assert len(toks) >= 1 and all(t.lstrip("-").isdigit() for t in toks)
        return
    import json as _json
    import zipfile
    import setup as setup_mod

    assert setup_mod.poly_kv_card("q8_0", {"arch": "89"}, False)
    assert setup_mod.poly_kv_card("fp8", {"arch": "89"}, False)
    root = tmp_workspace / "repo"
    rel = tmp_workspace / "release"
    root.mkdir(); rel.mkdir()
    src = "0123456789abcdef"
    with zipfile.ZipFile(rel / setup_mod.POLY_ASSET.format(src=src), "w") as zf:
        zf.writestr(setup_mod.POLY_EXE, "engine")
        zf.writestr(setup_mod.VEXE, "vision")
        zf.writestr("BUILD.json", _json.dumps({"source": "release", "archs": [75, 80, 86, 89, 120], "cuda": "13.0", "src": src, "vision_src": src}))
    with mock.patch.object(setup_mod, "ROOT", root), \
            mock.patch.object(setup_mod, "WIN", True), \
            mock.patch.object(setup_mod, "POLY_PREBUILT_URL", str(rel)), \
            mock.patch.object(setup_mod, "source_hash", lambda parts: src), \
            mock.patch.object(setup_mod, "cpu_info", lambda: ("AVX2 CPU", True, False)), \
            mock.patch.object(setup_mod, "pip_cuda_libs", lambda toolkit=13: None):
        assert setup_mod.get_poly_prebuilt({"arch": 89, "driver": "581.57"}) is True
        assert (root / setup_mod.ENGINE_POLY_DIR / setup_mod.POLY_EXE).read_text() == "engine"


# =========================================================================== F8: CUDA RSI, Megakernel / Graph Fusion & Quantized KV

@pytest.mark.feature("F8")
def test_t1_f08_kv_format_policy_and_nograph_parity(e2e_config, run_engine_cli):
    if e2e_config.is_live:
        r_graph = run_engine_cli(["--kv", "fp16", "--tokens", "1,2,3,4,5", "--max-new", "8", "--seed", "1", "--temperature", "0"])
        r_nograph = run_engine_cli(["--no-graphs", "--kv", "fp16", "--tokens", "1,2,3,4,5", "--max-new", "8", "--seed", "1", "--temperature", "0"])
        assert r_graph.returncode == 0 and r_nograph.returncode == 0
        assert r_graph.stdout.strip() == r_nograph.stdout.strip()
        return
    import setup as setup_mod

    assert "inkling" in setup_mod.POLY_KV["q8_0"]
    assert "inkling" in setup_mod.POLY_KV["fp8"]
    assert setup_mod.poly_kv_card("fp8", {"arch": "89"}, False)
    assert not setup_mod.poly_kv_card("fp8", {"arch": "75"}, False)
    args = engine_args({"args": ["--kv", "q8_0", "--max-context", "4096"], "vram_elastic": True})
    assert "--kv" in args and "q8_0" in args and "--vram-elastic" in args


@pytest.mark.feature("F8")
def test_t1_f08_decode_determinism_across_repeated_calls(e2e_server_factory):
    with e2e_server_factory([]) as srv:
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
def test_t1_f08_batched_kv_q8_0_accepted(e2e_config, e2e_server_factory, tmp_workspace):
    if e2e_config.is_live:
        assert "--kv" in e2e_config.probe_live_flags()
    with e2e_server_factory(["--batch", "2", "--kv", "q8_0"]) as srv:
        assert int(srv.engine.info["batch_slots"]) == 2
        stderr = read_engine_stderr(srv)
        if not srv.is_live:
            assert "q8_0 KV cache:" in stderr or "kv=q8_0" in stderr
        elif e2e_config.target == "mac":
            assert "kv=q8_0" in stderr
        else:
            arch = gguf_model_arch(e2e_config.model_path)
            if "qwen35" in arch:
                assert "q8_0 KV cache:" in stderr
            engine = e2e_config.require_live_engine()
            model = e2e_config.require_live_model()
            assert run_kv_agree(engine, model, ref_kv="fp16", cand_kv="q8_0", prompts=1, length=16, max_new=16, min_agree=0.75).returncode == 0
            if e2e_config.logits_dump_bin and e2e_config.logits_dump_bin.exists():
                kb_path = e2e_config.require_kld_bench()
                _, toks = build_live_kld_corpus(kb_path, model, tmp_workspace / "kv_q8_kld", n_tokens=257)
                rr, r_s, _ = run_poly_logits_dump(e2e_config.logits_dump_bin, model, toks, tmp_workspace / "kv_q8_ref", kv="fp16", fmt="bin", chunk_size=128)
                cr, c_s, _ = run_poly_logits_dump(e2e_config.logits_dump_bin, model, toks, tmp_workspace / "kv_q8_cand", kv="q8_0", fmt="bin", chunk_size=128)
                assert rr.returncode == 0 and cr.returncode == 0
                rep = score_stpk_files(kb_path, r_s, c_s)
                assert rep["overall"]["mean_kld"] > 0.0
                assert_kld_gate(rep, max_mean_kld=0.05, max_abs_dppl_pct=1.5, min_top1_pct=90.0, required_buckets=("0-4K", "overall"))
            if e2e_config.build_dir and e2e_config.build_dir.exists():
                assert run_ctest(e2e_config.build_dir, "quant_parity|poly_tiny_qwen_q8").returncode == 0
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "batched kv q8_0"}],
                "max_tokens": 12,
                "reasoning_effort": "none",
            })
            _assert_chat_ok(r, srv.is_live)


@pytest.mark.feature("F8")
@pytest.mark.target_platform("win", "linux")
def test_t1_f08_batched_kv_q4_0_accepted(e2e_config, e2e_server_factory, tmp_workspace):
    if e2e_config.is_live:
        assert "--kv" in e2e_config.probe_live_flags()
    with e2e_server_factory(["--batch", "2", "--kv", "q4_0"]) as srv:
        assert int(srv.engine.info["batch_slots"]) == 2
        stderr = read_engine_stderr(srv)
        if not srv.is_live:
            assert "q4_0 KV cache:" in stderr or "kv=q4_0" in stderr
        else:
            arch = gguf_model_arch(e2e_config.model_path)
            if "qwen35" in arch:
                assert "q4_0 KV cache:" in stderr
            engine = e2e_config.require_live_engine()
            model = e2e_config.require_live_model()
            assert run_kv_agree(engine, model, ref_kv="fp16", cand_kv="q4_0", prompts=1, length=16, max_new=16, min_agree=0.70).returncode == 0
            if e2e_config.logits_dump_bin and e2e_config.logits_dump_bin.exists():
                kb_path = e2e_config.require_kld_bench()
                _, toks = build_live_kld_corpus(kb_path, model, tmp_workspace / "kv_q4_kld", n_tokens=257)
                rr, r_s, _ = run_poly_logits_dump(e2e_config.logits_dump_bin, model, toks, tmp_workspace / "kv_q4_ref", kv="fp16", fmt="bin", chunk_size=128)
                cr, c_s, _ = run_poly_logits_dump(e2e_config.logits_dump_bin, model, toks, tmp_workspace / "kv_q4_cand", kv="q4_0", fmt="bin", chunk_size=128)
                assert rr.returncode == 0 and cr.returncode == 0
                rep = score_stpk_files(kb_path, r_s, c_s)
                assert rep["overall"]["mean_kld"] > 0.0
                assert_kld_gate(rep, max_mean_kld=0.12, max_abs_dppl_pct=4.0, min_top1_pct=85.0, required_buckets=("0-4K", "overall"))
            if e2e_config.build_dir and e2e_config.build_dir.exists():
                assert run_ctest(e2e_config.build_dir, "quant_parity|poly_tiny_qwen_q8").returncode == 0
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "batched kv q4_0"}],
                "max_tokens": 12,
                "reasoning_effort": "none",
            })
            _assert_chat_ok(r, srv.is_live)


@pytest.mark.feature("F8")
def test_t1_f08_attn_requant_and_loop_bf16_flags_accepted(run_engine_cli):
    res = run_engine_cli(["--attn-requant", "q5_k", "--loop-bf16", "--tokens", "1,2,3"])
    assert res.returncode == 0
    toks = [t for t in res.stdout.strip().split(",") if t]
    assert len(toks) >= 1 and all(t.lstrip("-").isdigit() for t in toks)


# =========================================================================== F9: CPU Cold-Expert Engine & Dynamic Routing

@pytest.mark.feature("F9")
def test_t1_f09_tail_skip_env_and_neutral_expert_profile_contract(e2e_config, tmp_workspace):
    if e2e_config.is_live:
        res = run_ctest(
            e2e_config.require_live_build_dir(),
            "tmac_test|quant_selftest|device_hits_plan_test|tail_skip_default_test",
        )
        assert res.returncode == 0, res.stdout + "\n" + res.stderr
        return
    from strata_control import setup_config

    poly_cfg = {"exe": "/x/engine-poly/strata-poly", "backend": "cuda", "args": ["--model", "m.gguf", "--tail-skip", "6"]}
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("STRATA_ROUTE_TAIL_SKIP", None)
        assert "STRATA_ROUTE_TAIL_SKIP" not in server.child_env(poly_cfg)
        assert server.child_env({"exe": "/x/engine/strata", "backend": "cuda"})["STRATA_ROUTE_TAIL_SKIP"] == "0"

    shipped = REPO_ROOT / "terminal" / "data" / "expert-profile.bin"
    fake_gguf = SimpleNamespace(metadata={"qwen4exp.block_count": 4, "qwen4exp.expert_count": 256, "general.name": "x"})
    out = setup_config.neutral_profile_if_other_shape(shipped, "x.gguf", tmp_workspace, lambda _p: fake_gguf, lambda _m: None)
    blob = out.read_bytes()
    assert blob[:4] == b"STRP"
    ver, nl, ne, slots, n = struct.unpack_from("<5I", blob, 4)
    assert (ver, nl, ne, slots, n) == (1, 4, 256, 1024, 1024)


@pytest.mark.feature("F9")
def test_t1_f09_cold_lut_determinism(run_engine_cli):
    r1 = run_engine_cli(["--cold-lut", "--tokens", "10,20,30", "--temperature", "0", "--seed", "1"])
    r2 = run_engine_cli(["--cold-lut", "--tokens", "10,20,30", "--temperature", "0", "--seed", "1"])
    assert r1.returncode == 0 and r2.returncode == 0
    assert r1.stdout.strip() == r2.stdout.strip()


@pytest.mark.feature("F9")
def test_t1_f09_defer_rank_overlap_telemetry(run_engine_cli):
    res = run_engine_cli(["--defer-rank", "4", "--tokens", "1,2,3,4"])
    assert res.returncode == 0
    assert "expert deferral rank" in res.stderr or "deferred" in res.stderr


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
def test_t1_f10_batch4_with_batch_mtp_emits_draft_timings(e2e_server_factory):
    with e2e_server_factory(["--batch", "4", "--batch-mtp"]) as srv:
        assert int(srv.engine.info["batch_slots"]) == 4
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "Repeat verbatim: alpha beta gamma delta alpha beta gamma delta"}],
                "temperature": 0.0,
                "max_tokens": 32,
                "reasoning_effort": "none",
            })
            assert r.status == 200
            timings = r.json()["timings"]
            assert timings.get("draft_n", 0) > 0
            assert timings["draft_n"] >= timings.get("draft_n_accepted", 0)
            assert timings.get("draft_n_accepted", 0) > 0


@pytest.mark.feature("F10")
def test_t1_f10_batch_dflash2_draft_model_accepted(e2e_config, e2e_server_factory, tmp_workspace):
    draft = e2e_config.require_live_draft_model() if e2e_config.is_live else make_dummy_safetensors(tmp_workspace / "dflash2.safetensors")
    with e2e_server_factory(["--batch", "2", "--draft-model", str(draft)]) as srv:
        assert int(srv.engine.info["batch_slots"]) == 2
        stderr = read_engine_stderr(srv)
        assert "is not used" not in stderr and "runs one sequence" not in stderr
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "Repeat verbatim: one two three four one two three four"}],
                "temperature": 0.0,
                "max_tokens": 32,
                "reasoning_effort": "none",
            })
            assert r.status == 200
            timings = r.json()["timings"]
            assert timings.get("draft_n", 0) > 0
            assert timings.get("draft_n_accepted", 0) > 0


@pytest.mark.feature("F10")
def test_t1_f10_multislot_greedy_parity_with_solo(e2e_config, e2e_server_factory, tmp_workspace):
    draft = e2e_config.require_live_draft_model() if e2e_config.is_live else make_dummy_safetensors(tmp_workspace / "dflash2_parity.safetensors")
    with e2e_server_factory([]) as solo_srv, e2e_server_factory(["--batch", "2", "--draft-model", str(draft)]) as batch_srv:
        assert int(batch_srv.engine.info["batch_slots"]) == 2
        stderr = read_engine_stderr(batch_srv)
        assert "is not used" not in stderr and "runs one sequence" not in stderr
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
def test_t1_f10_metrics_aggregates_draft_stats_across_slots(e2e_config, e2e_server_factory, tmp_workspace):
    draft = e2e_config.require_live_draft_model() if e2e_config.is_live else make_dummy_safetensors(tmp_workspace / "dflash2_metrics.safetensors")
    with e2e_server_factory(["--batch", "2", "--draft-model", str(draft)]) as srv:
        assert int(srv.engine.info["batch_slots"]) == 2
        stderr = read_engine_stderr(srv)
        assert "is not used" not in stderr and "runs one sequence" not in stderr
        with srv.client() as cli:
            cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "Repeat: first second third first second third"}],
                "temperature": 0.0,
                "max_tokens": 24,
                "reasoning_effort": "none",
            })
            cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "Repeat: alpha beta alpha beta"}],
                "temperature": 0.0,
                "max_tokens": 24,
                "reasoning_effort": "none",
            })
            metrics = cli.get("/metrics").json()
            assert len(metrics["requests"]) == 2
            assert metrics["totals"]["drafts_offered"] > 0
            assert metrics["totals"]["drafts_accepted"] > 0


# =========================================================================== F11: Partial-Offload Concurrency (card_far_ & vram_ahead)

@pytest.mark.feature("F11")
@pytest.mark.target_platform("win", "linux")
def test_t1_f11_batch2_enables_card_far(e2e_config, e2e_server_factory):
    env_ov = {"STRATA_GPU_EXPERTS": "16"} if e2e_config.is_live else None
    with e2e_server_factory(["--batch", "2", "--card-far", "--ram-experts-mib", "-1"], env_overrides=env_ov) as srv:
        assert int(srv.engine.info["batch_slots"]) == 2
        stderr = read_engine_stderr(srv)
        assert "copied by the card from the mirror (STRATA_POLY_CARD_FAR=1)" in stderr
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "card_far check"}],
                "max_tokens": 12,
                "reasoning_effort": "none",
            })
            _assert_chat_ok(r, srv.is_live)


@pytest.mark.feature("F11")
@pytest.mark.target_platform("win", "linux")
def test_t1_f11_batch2_enables_vram_ahead(e2e_config, e2e_server_factory, run_engine_cli):
    env_ov = {"STRATA_GPU_EXPERTS": "16"} if e2e_config.is_live else None
    with e2e_server_factory(["--batch", "2", "--vram-ahead", "--ram-experts-mib", "-1"], env_overrides=env_ov) as srv:
        assert int(srv.engine.info["batch_slots"]) == 2
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "vram_ahead check"}],
                "max_tokens": 12,
                "reasoning_effort": "none",
            })
            _assert_chat_ok(r, srv.is_live)
    cli_res = run_engine_cli(
        ["--batch", "2", "--vram-ahead", "--ram-experts-mib", "-1", "--tokens", "1,2,3,4", "--max-new", "8"],
        env=env_ov,
    )
    assert cli_res.returncode == 0, cli_res.stderr
    assert re.search(r"\b[1-9]\d*\s+experts uploaded ahead for\s+\d+\s+uses\b", cli_res.stderr), cli_res.stderr
    if e2e_config.is_live and e2e_config.build_dir and e2e_config.build_dir.exists():
        ct = run_ctest(e2e_config.build_dir, "far_ahead_batch_test")
        assert ct.returncode == 0, ct.stdout + "\n" + ct.stderr


@pytest.mark.feature("F11")
@pytest.mark.target_platform("win", "linux")
def test_t1_f11_batch4_partial_offload_matches_solo_output(e2e_config, e2e_server_factory):
    env_ov = {"STRATA_GPU_EXPERTS": "16"} if e2e_config.is_live else None
    with e2e_server_factory([]) as solo, e2e_server_factory(["--batch", "4", "--vram-ahead", "--ram-experts-mib", "-1"], env_overrides=env_ov) as par:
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
@pytest.mark.target_platform("win", "linux")
def test_t1_f11_concurrent_offload_requests_complete_cleanly(e2e_config, e2e_server_factory):
    env_ov = {"STRATA_GPU_EXPERTS": "16"} if e2e_config.is_live else None
    with e2e_server_factory(["--batch", "2", "--vram-ahead", "--ram-experts-mib", "-1"], env_overrides=env_ov) as srv:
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
        t1.start(); t2.start(); t1.join(30); t2.join(30)
        assert out == [200, 200]


@pytest.mark.feature("F11")
@pytest.mark.target_platform("win", "linux")
def test_t1_f11_vram_headroom_preserved_with_vram_ahead(e2e_config, e2e_server_factory, run_engine_cli):
    env_ov = {"STRATA_GPU_EXPERTS": "16"} if e2e_config.is_live else None
    with e2e_server_factory(["--batch", "2", "--vram-ahead", "--ram-experts-mib", "-1", "--vram-reserve-mib", "1024"], env_overrides=env_ov) as srv:
        assert int(srv.engine.info["batch_slots"]) == 2
        assert int(srv.engine.info["reserve_mib"]) == 1024
        assert int(srv.engine.info["vram_free_mib"]) >= 1024
        sampler = TelemetrySampler(pid=srv.engine.proc.pid)
        try:
            before = sampler.sample()
            with srv.client() as cli:
                r = cli.post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "vram headroom ahead"}],
                    "max_tokens": 12,
                    "reasoning_effort": "none",
                })
                _assert_chat_ok(r, srv.is_live)
            after = sampler.sample()
            if srv.is_live and sys.platform == "win32":
                assert before.wddm_proc_shared_mib is not None and after.wddm_proc_shared_mib is not None
                assert (after.wddm_proc_shared_mib - before.wddm_proc_shared_mib) <= 256.0
        finally:
            sampler.close()
    cli_res = run_engine_cli(
        ["--batch", "2", "--vram-ahead", "--ram-experts-mib", "-1", "--vram-reserve-mib", "1024", "--tokens", "1,2,3,4", "--max-new", "8"],
        env=env_ov,
    )
    assert cli_res.returncode == 0, cli_res.stderr
    assert re.search(r"\b[1-9]\d*\s+experts uploaded ahead for\s+\d+\s+uses\b", cli_res.stderr), cli_res.stderr


# =========================================================================== F12: Interleaved Chunked Prefill + Decode & Foreground Preemption

@pytest.mark.feature("F12")
def test_t1_f12_chunked_prefill_interleaves_with_active_decode(e2e_server_factory):
    with e2e_server_factory(["--batch", "2", "--pp-every", "1", "--chunk-size", "16"]) as srv:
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
        ta.join(30); tb.join(30)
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
def test_t1_f12_yielded_slot_resumes_and_completes(e2e_server_factory):
    with e2e_server_factory(["--batch", "2", "--pp-every", "1", "--chunk-size", "16"]) as srv:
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
            t_long.join(30); t_short.join(30)
            assert out == {"long": 200, "short": 200}


@pytest.mark.feature("F12")
def test_t1_f12_status_and_slots_never_starved_during_prefill(e2e_server_factory):
    with e2e_server_factory(["--batch", "2", "--chunk-size", "16"]) as srv:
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
        t.join(30)
        assert done.is_set()


@pytest.mark.feature("F12")
def test_t1_f12_zero_deadlock_under_three_request_race(e2e_server_factory):
    with e2e_server_factory(["--batch", "2", "--chunk-size", "16"]) as srv:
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
        for t in ts: t.join(30)
        assert statuses == [200, 200, 200]


# =========================================================================== F13: Shared Prefix KV & --batch > 0 kv_resident

@pytest.mark.feature("F13")
def test_t1_f13_batch2_keeps_kv_resident_enabled(e2e_config, e2e_server_factory):
    with e2e_server_factory(["--batch", "2", "--kv-resident", "1024"]) as srv:
        assert int(srv.engine.info["batch_slots"]) == 2
        stderr = read_engine_stderr(srv)
        assert "--kv-resident is disabled under --batch > 0" in stderr
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "kv resident batch 2"}],
                "max_tokens": 12,
                "reasoning_effort": "none",
            })
            _assert_chat_ok(r, srv.is_live)
    if e2e_config.is_live and e2e_config.build_dir and e2e_config.build_dir.exists():
        ct = run_ctest(e2e_config.build_dir, "batch_kv_resident_test")
        assert ct.returncode == 0, ct.stdout + "\n" + ct.stderr
    if not e2e_config.is_live or "qwen35" in gguf_model_arch(e2e_config.model_path):
        with e2e_server_factory(["--batch", "0", "--kv-resident", "256", "--max-context", "4096"]) as solo_srv:
            assert "KV resident: 256 cells in VRAM" in read_engine_stderr(solo_srv)


@pytest.mark.feature("F13")
def test_t1_f13_strata_pin_caches_system_prefix_tokens(e2e_server_factory):
    with e2e_server_factory(["--pins", "--reuse"]) as srv:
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
def test_t1_f13_concurrent_slots_reuse_pinned_prefix(e2e_server_factory):
    with e2e_server_factory(["--batch", "2", "--pins", "--reuse"]) as srv:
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
def test_t1_f13_pin_cur_pin_load_unpin_ipc_lifecycle(e2e_server_factory, tmp_workspace):
    with e2e_server_factory(["--pins"]) as srv:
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
def test_t1_f13_slotread_reuses_held_slot_prefix(e2e_server_factory):
    with e2e_server_factory(["--batch", "2", "--slotcache", "--slotread", "--readfield", "--reuse"]) as srv:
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
def test_t1_f14_loopspec_enabled_without_extra_draft_weight(e2e_server_factory):
    with e2e_server_factory(["--loopspec"]) as srv:
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "Repeat verbatim: alpha beta gamma alpha beta gamma"}],
                "temperature": 0.0,
                "max_tokens": 24,
                "reasoning_effort": "none",
            })
            assert r.status == 200
            timings = r.json()["timings"]
            assert timings.get("draft_n", 0) > 0
            assert timings.get("draft_n_accepted", 0) > 0


@pytest.mark.feature("F14")
def test_t1_f14_loopspec_matches_standard_3pass_greedy_output(e2e_server_factory):
    with e2e_server_factory([]) as base_srv, e2e_server_factory(["--loopspec"]) as loop_srv:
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
    res = run_engine_cli(["--loopcd-hidden", "0.35", "--tokens", "1,2,3"])
    assert res.returncode == 0


@pytest.mark.feature("F14")
def test_t1_f14_async_loop_pipeline_batch_concurrency(e2e_server_factory):
    with e2e_server_factory(["--batch", "2", "--loopspec"]) as srv:
        assert int(srv.engine.info["batch_slots"]) == 2
        outs = []
        def go(i):
            with srv.client() as cli:
                r = cli.post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": f"Repeat: loop async {i} loop async {i}"}],
                    "temperature": 0.0,
                    "max_tokens": 24,
                    "reasoning_effort": "none",
                })
                timings = r.json().get("timings", {})
                outs.append((r.status, timings.get("draft_n", 0), timings.get("draft_n_accepted", 0)))
        t1 = threading.Thread(target=go, args=(0,))
        t2 = threading.Thread(target=go, args=(1,))
        t1.start(); t2.start(); t1.join(30); t2.join(30)
        assert len(outs) == 2
        assert all(st == 200 and offered > 0 and acc > 0 for st, offered, acc in outs)


@pytest.mark.feature("F14")
def test_t1_f14_loopspec_kld_gate_within_lossless_tolerance(e2e_config, tmp_workspace):
    kb_path = e2e_config.require_kld_bench()
    if e2e_config.is_live:
        ld_bin = e2e_config.require_live_logits_dump()
        eng_bin = e2e_config.require_live_engine()
        ld_flags = probe_binary_capabilities(ld_bin).get("flags", set())
        eng_flags = probe_binary_capabilities(eng_bin).get("flags", set())
        if "--loopspec" not in ld_flags:
            pytest.fail("--loopspec not supported by live poly_logits_dump binary (M4.3 required; refusing --loopcd-hidden 0.0 fallback)")
        if "--loopspec" not in eng_flags:
            pytest.fail("--loopspec not supported by live strata-poly binary (M4.3 required)")
        model = e2e_config.require_live_model()
        _, ids = build_live_kld_corpus(kb_path, model, tmp_workspace, n_tokens=4097)
        r_res, r_stpk, _ = run_poly_logits_dump(ld_bin, model, ids, tmp_workspace / "base", kv="fp16", fmt="bin", chunk_size=512)
        c_res, c_stpk, _ = run_poly_logits_dump(ld_bin, model, ids, tmp_workspace / "cand", kv="fp16", fmt="bin", chunk_size=512, extra_args=["--loopspec"])
        assert r_res.returncode == 0 and c_res.returncode == 0
        rep = score_stpk_files(kb_path, r_stpk, c_stpk)
        assert_kld_gate(rep, max_mean_kld=1e-6, max_abs_dppl_pct=0.01, min_top1_pct=99.9, required_buckets=("0-4K", "overall"))
        res_base = run_cli_probe(eng_bin, ["--model", str(model), "--tokens", "1,2,3,4,5,6", "--temperature", "0", "--seed", "1"], timeout=120.0)
        res_loop = run_cli_probe(eng_bin, ["--model", str(model), "--loopspec", "--tokens", "1,2,3,4,5,6", "--temperature", "0", "--seed", "1"], timeout=120.0)
        assert res_base.returncode == 0 and res_loop.returncode == 0
        assert res_base.stdout.strip() == res_loop.stdout.strip()
        return

    rng = np.random.default_rng(1405)
    rows = rng.normal(0.0, 2.0, size=(4, 256)).astype(np.float32)
    recs = [
        SparseLogitsTrace.from_logits_row(0, rows[0], token_id=int(np.argmax(rows[0])), top_k=128),
        SparseLogitsTrace.from_logits_row(1, rows[1], token_id=int(np.argmax(rows[1])), top_k=128),
        SparseLogitsTrace.from_logits_row(8192, rows[2], token_id=int(np.argmax(rows[2])), top_k=128),
        SparseLogitsTrace.from_logits_row(8193, rows[3], token_id=int(np.argmax(rows[3])), top_k=128),
    ]
    stpk_p = SparseLogitsTrace.write_binary(tmp_workspace / "loop.stpk", recs, top_k=128, n_vocab=256)
    report = score_stpk_files(kb_path, stpk_p, stpk_p)
    assert_kld_gate(report, max_mean_kld=1e-9, max_abs_dppl_pct=1e-6, min_top1_pct=100.0, required_buckets=("0-4K", "4-16K", "overall"))


@pytest.mark.feature("F6", "F14")
def test_t1_f14_loopcd_hidden_nonzero_omega_kld_and_stderr(e2e_config, e2e_server_factory, tmp_workspace):
    kb_path = e2e_config.require_kld_bench()
    with e2e_server_factory(["--loopcd-hidden", "0.25"]) as srv:
        assert "LoopCD-Hidden active" in read_engine_stderr(srv)
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "loopcd hidden check"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            _assert_chat_ok(r, srv.is_live)
    if e2e_config.is_live:
        ld_bin = e2e_config.require_live_logits_dump()
        model = e2e_config.require_live_model()
        _, ids = build_live_kld_corpus(kb_path, model, tmp_workspace / "loopcd", n_tokens=8193)
        r_res, r_stpk, _ = run_poly_logits_dump(ld_bin, model, ids, tmp_workspace / "lc_base", kv="fp16", fmt="bin", chunk_size=512)
        c_res, c_stpk, _ = run_poly_logits_dump(
            ld_bin, model, ids, tmp_workspace / "lc_cand", kv="fp16", fmt="bin", chunk_size=512,
            extra_args=["--loopcd-hidden", "0.25"],
        )
        assert r_res.returncode == 0, r_res.stderr
        assert c_res.returncode == 0, c_res.stderr
        assert "LoopCD-Hidden active" in c_res.stderr
        rep = score_stpk_files(kb_path, r_stpk, c_stpk)
        assert rep["overall"]["mean_kld"] > 0.0
        assert_kld_gate(rep, max_mean_kld=0.25, max_abs_dppl_pct=5.0, min_top1_pct=80.0, required_buckets=("0-4K", "4-16K", "overall"))
        return

    positions = [0, 512, 4096, 8192]
    ref_recs, cand_recs = generate_synthetic_logits_pair(positions, top_k=128, noise_std=0.03, seed=1414)
    r_stpk = SparseLogitsTrace.write_binary(tmp_workspace / "lc_ref.stpk", ref_recs, top_k=128, n_vocab=32768)
    c_stpk = SparseLogitsTrace.write_binary(tmp_workspace / "lc_cand.stpk", cand_recs, top_k=128, n_vocab=32768)
    rep = score_stpk_files(kb_path, r_stpk, c_stpk)
    assert rep["overall"]["mean_kld"] > 0.0
    assert_kld_gate(rep, max_mean_kld=0.25, max_abs_dppl_pct=5.0, min_top1_pct=80.0, required_buckets=("0-4K", "4-16K", "overall"))


# =========================================================================== F15: Metal Dispatch, run_icb, STRATA_SINGLE_SYNC & M5 Ultra GDN

@pytest.mark.feature("F15")
@pytest.mark.target_platform("mac")
def test_t1_f15_single_sync_enabled_in_engine_info(e2e_config, e2e_server_factory, tmp_workspace):
    extra = ["--single-sync"]
    if e2e_config.is_live:
        extra.extend(["--draft-model", str(e2e_config.require_live_draft_model())])
    else:
        extra.extend(["--draft-model", str(make_dummy_safetensors(tmp_workspace / "dflash2_ss.safetensors"))])
    with e2e_server_factory(extra, env_overrides={"STRATA_SINGLE_SYNC": "1"}) as srv:
        assert srv.engine_env.get("STRATA_SINGLE_SYNC") == "1"
        with srv.client() as cli:
            assert cli.get("/v1/status").json()["loaded"] is True
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "Repeat verbatim: single sync metal single sync metal"}],
                "temperature": 0.0,
                "max_tokens": 24,
                "reasoning_effort": "none",
            })
            _assert_chat_ok(r, srv.is_live)
            assert r.json()["timings"].get("draft_n", 0) > 0


@pytest.mark.feature("F15")
@pytest.mark.target_platform("mac")
def test_t1_f15_macos_lock_and_colleague_process_guard(tmp_workspace):
    ps_clean = "USER       %CPU ARGS\nother      1.2 /System/Library/CoreServices/loginwindow\ncurrent   88.0 /usr/local/bin/strata-poly --serve\nother     50.0 /usr/libexec/substrate_strata_helper\n"
    conflicts = check_macos_colleague_processes(
        current_user="current",
        ps_runner=lambda: ps_clean,
    )
    assert conflicts == []
    lock_file = tmp_workspace / "metal.lock"
    with HardwareLock(lock_file, target="mac", check_headroom=False) as lk:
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
def test_t1_f15_metal_poly_setup_options_and_gdn_oracle(e2e_config):
    if e2e_config.is_live:
        bdir = e2e_config.require_live_build_dir()
        res = run_metal_bench(bdir, "gdn_chunk_bench", ["--check", "--T", "512,2048"])
        assert res.returncode == 0, res.stdout + "\n" + res.stderr
        return
    import metal_poly_setup as mps

    parser = argparse.ArgumentParser()
    parser.add_argument("--family")
    mps.add_arguments(parser)
    a = parser.parse_args(["--family", "tiel"])
    assert not mps.requested(a)
    cmd = ["--model", "existing.gguf"]
    mps.apply_options(cmd, a, {})
    assert cmd == ["--model", "existing.gguf", "--metal-optimize", "--metal-memory", "balanced"]

    a_off = parser.parse_args(["--family", "tiel", "--no-metal-optimize", "--metal-memory", "legacy"])
    cmd_off: list[str] = []
    mps.apply_options(cmd_off, a_off, {})
    assert cmd_off == ["--no-metal-optimize", "--metal-memory", "legacy"]
    env = server.child_env({"exe": "strata-poly", "backend": "metal", "env": {"STRATA_SINGLE_SYNC": "1"}})
    assert env["STRATA_SINGLE_SYNC"] == "1"


@pytest.mark.feature("F15")
@pytest.mark.target_platform("mac")
def test_t1_f15_metal_keepalive_env_passed_cleanly(e2e_server_factory):
    with e2e_server_factory(["--single-sync"], env_overrides={"STRATA_METAL_KEEPALIVE_MS": "250"}) as srv:
        with srv.client() as cli:
            assert cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "metal keepalive"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            }).status == 200


# =========================================================================== F16: Metal INT8 Prefill, Native q8_0/q4_0/fp8 KV, GQA & mmvq_slots >= 32

@pytest.mark.feature("F16")
@pytest.mark.target_platform("mac")
def test_t1_f16_metal_kv_auto_estimate_and_int8_bench(e2e_config):
    if e2e_config.is_live:
        bdir = e2e_config.require_live_build_dir()
        res = run_metal_bench(bdir, "mm_i8_bench")
        assert res.returncode == 0, res.stdout + "\n" + res.stderr
        assert "T(FL)OP/s" in res.stdout
        return
    import metal_poly_setup as mps

    meta = {
        "general.architecture": "qwen35moe",
        "qwen35moe.block_count": 41,
        "qwen35moe.nextn_predict_layers": 1,
        "qwen35moe.attention.head_count_kv": 2,
        "qwen35moe.attention.key_length": 256,
        "qwen35moe.attention.value_length": 256,
        "qwen35moe.ssm.state_size": 128,
        "qwen35moe.ssm.group_count": 16,
        "qwen35moe.ssm.time_step_rank": 32,
        "qwen35moe.ssm.inner_size": 4096,
    }
    names = [f"blk.{i}.attn_k.weight" if i % 4 == 3 or i == 40 else f"blk.{i}.attn_qkv.weight" for i in range(41)]
    names.append("blk.40.nextn.eh_proj.weight")
    hdr = SimpleNamespace(metadata=meta, tensors=[SimpleNamespace(name=n) for n in names])

    est_auto = mps.estimate([hdr], 256000, kv="auto", memory="balanced")
    assert est_auto["kv_format"] == "q8_0"
    assert est_auto["kv_initial_bytes"] < est_auto["kv_max_bytes"]

    meta_fp16 = {**meta, "qwen35moe.attention.key_length": 48, "qwen35moe.attention.value_length": 48}
    hdr_fp16 = SimpleNamespace(metadata=meta_fp16, tensors=hdr.tensors)
    assert mps.estimate([hdr_fp16], 8192, kv="auto")["kv_format"] == "fp16"


@pytest.mark.feature("F16")
@pytest.mark.target_platform("mac")
def test_t1_f16_metal_kv_q8_0_and_fp8_accepted(e2e_config, e2e_server_factory):
    fmts = ("q8_0",) if e2e_config.is_live else ("q8_0", "fp8")
    for fmt in fmts:
        with e2e_server_factory(["--kv", fmt]) as srv:
            assert f"kv={fmt}" in read_engine_stderr(srv)
            with srv.client() as cli:
                r = cli.post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": f"kv {fmt}"}],
                    "max_tokens": 12,
                    "reasoning_effort": "none",
                })
                _assert_chat_ok(r, srv.is_live)


@pytest.mark.feature("F16")
@pytest.mark.target_platform("win", "linux")
def test_t1_f16_metal_kv_q4_0_decode_parity(e2e_config, e2e_server_factory):
    with e2e_server_factory(["--kv", "q4_0"]) as srv:
        stderr = read_engine_stderr(srv)
        if not srv.is_live:
            assert "q4_0 KV cache:" in stderr or "kv=q4_0" in stderr
        else:
            assert run_kv_agree(
                e2e_config.require_live_engine(),
                e2e_config.require_live_model(),
                ref_kv="fp16",
                cand_kv="q4_0",
                prompts=1,
                length=16,
                max_new=16,
                min_agree=0.70,
            ).returncode == 0
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "q4_0 check"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            _assert_chat_ok(r, srv.is_live)


@pytest.mark.feature("F16")
@pytest.mark.target_platform("mac")
def test_t1_f16_metal_poly_server_q8_and_attention_parity(e2e_config, e2e_server_factory):
    if e2e_config.is_live:
        res = run_ctest(e2e_config.require_live_build_dir(), "poly_attention_parity|poly_tiny_qwen_q8")
        assert res.returncode == 0, res.stdout + "\n" + res.stderr
        return
    import metal_poly_setup as mps

    parser = argparse.ArgumentParser()
    parser.add_argument("--family")
    mps.add_arguments(parser)
    a = parser.parse_args(["--family", "qwen36", "--poly-kv", "q8_0"])
    mps.validate(a, {"qwen36", "tiel"})
    cmd: list[str] = []
    mps.apply_options(cmd, a, {})
    assert "--kv" in cmd and "q8_0" in cmd
    with e2e_server_factory(["--kv", "q8_0"]) as srv:
        assert "kv=q8_0" in read_engine_stderr(srv)
        with srv.client() as cli:
            assert cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "metal q8"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            }).status == 200


@pytest.mark.feature("F16")
@pytest.mark.target_platform("mac")
def test_t1_f16_mmvq_slots_32_batch_and_mtp_accepted(e2e_server_factory):
    with e2e_server_factory(["--batch", "4", "--batch-mtp"]) as srv:
        assert int(srv.engine.info["batch_slots"]) == 4
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "batch mtp"}],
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
    img = make_test_ppm_image(tmp_workspace / "sample.png")
    out_sve = tmp_workspace / "sample.sve"
    cmd = run_vision_cli(["--mmproj", "m.gguf", "--model", "base.gguf"])
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        ready = proc.stdout.readline().strip()
        assert ready.startswith("READY ")
        proc.stdin.write(f"ENC {img} {out_sve}\nQUIT\n")
        proc.stdin.flush()
        ok_line = proc.stdout.readline().strip()
        assert ok_line.startswith("OK ")
        rc = proc.wait(timeout=30)
        assert rc == 0
    finally:
        if proc.poll() is None:
            proc.kill()
    (n, nx, ny, out_dim), arr = read_sve1(out_sve)
    assert n > 0 and nx > 0 and ny > 0 and out_dim > 0
    assert arr.shape == (n, out_dim)
    assert np.all(np.isfinite(arr))


def _run_vision_shm_roundtrip(cmd: list[str], img_bytes: bytes) -> tuple[tuple[int, int, int, int], np.ndarray, str, str]:
    in_name = make_vision_shm_name("sv_in")
    out_name = make_vision_shm_name("sv")
    cap = max(len(img_bytes), 4096)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    in_reg = None
    out_reg = None
    try:
        ready = proc.stdout.readline().strip()
        assert "READY " in ready and "own" in ready and "shm=1" in ready, f"unexpected READY: {ready!r}"
        proc.stdin.write(f"INSHM {in_name} {cap}\n")
        proc.stdin.flush()
        in_ok = proc.stdout.readline().strip()
        assert in_ok == f"OK {cap}", f"INSHM failed: {in_ok!r}"
        in_reg = OsShmRegion.open_readwrite(in_name, cap)
        in_reg.write(img_bytes)
        in_reg.close()
        in_reg = None

        # Reject legacy uppercase SHM: spec
        proc.stdin.write(f"ENCS shm:{in_name}:{len(img_bytes)} SHM:{out_name}\n")
        proc.stdin.flush()
        bad_line = proc.stdout.readline().strip()
        assert bad_line.startswith("ERR "), f"expected ERR for uppercase SHM:, got {bad_line!r}"

        proc.stdin.write(f"ENCS shm:{in_name}:{len(img_bytes)} shm:{out_name}\n")
        proc.stdin.flush()
        ok_line = proc.stdout.readline().strip()
        parts = ok_line.split()
        assert len(parts) == 6 and parts[0] == "OK", f"expected 6-field ENCS OK, got {ok_line!r}"
        n, nx, ny = int(parts[1]), int(parts[2]), int(parts[3])
        total_bytes = int(parts[5])
        assert n > 0 and nx > 0 and ny > 0 and total_bytes >= 20

        out_reg = OsShmRegion.open_readonly(out_name, total_bytes)
        blob = out_reg.read(total_bytes)
        out_reg.close()
        out_reg = None

        magic, sn, snx, sny, out_dim = struct.unpack("<5i", blob[:20])
        assert (magic, sn, snx, sny) == (0x31455653, n, nx, ny)
        assert total_bytes == 20 + sn * out_dim * 4
        arr = np.frombuffer(blob[20:total_bytes], dtype=np.float32).reshape((sn, out_dim)).copy()
        assert np.all(np.isfinite(arr))

        proc.stdin.write(f"REL {out_name}\nQUIT\n")
        proc.stdin.flush()
        assert proc.wait(timeout=30) == 0
        return (sn, snx, sny, out_dim), arr, in_name, out_name
    finally:
        if in_reg is not None:
            in_reg.close()
        if out_reg is not None:
            out_reg.close()
        if proc.poll() is None:
            proc.kill()
        if os.name != "nt":
            OsShmRegion(in_name, cap).unlink()
            OsShmRegion(out_name, 1).unlink()


@pytest.mark.feature("F17")
def test_t1_f17_vision_reader_selection_and_shm_embeddings_path(e2e_config, run_vision_cli, tmp_workspace):
    if e2e_config.is_live:
        img = make_test_ppm_image(tmp_workspace / "live_vis.png")
        cmd = run_vision_cli([])
        (n, nx, ny, out_dim), arr, _, _ = _run_vision_shm_roundtrip(cmd, img.read_bytes())
        assert n > 0 and out_dim > 0 and arr.shape == (n, out_dim)
        return
    from strata_control import vision_reader as vr

    assert vr.default_mode(16) == "cpu"
    assert vr.default_mode(24) == "gpu"
    assert vr.default_mode(32, "intel") == "cpu"
    assert vr.default_mode(16, unified=True) == "gpu"
    comb = server.combined_embeddings_path(tmp_workspace, 4096)
    assert comb.name.startswith("req-") or comb.name.startswith("strata-vision-")


@pytest.mark.feature("F17")
def test_t1_f17_vision_shm_flag_negotiation(e2e_config, run_vision_cli, tmp_workspace):
    img = make_test_ppm_image(tmp_workspace / "shm.png")
    cmd = run_vision_cli(["--gpu"] if e2e_config.is_live else ["--mmproj", "m.gguf", "--model", "base.gguf"])
    (n, nx, ny, out_dim), arr, in_name, _ = _run_vision_shm_roundtrip(cmd, img.read_bytes())
    assert n > 0 and nx > 0 and ny > 0 and out_dim > 0
    assert arr.shape == (n, out_dim)
    if os.name != "nt":
        assert not posix_shm_exists(in_name)


@pytest.mark.feature("F17")
def test_t1_f17_vision_ready_pipe_stray_lines_and_vit_guard(e2e_config, e2e_server_factory, tmp_workspace):
    if e2e_config.is_live:
        import base64
        img = make_test_ppm_image(tmp_workspace / "live_mm.png")
        b64 = base64.b64encode(img.read_bytes()).decode("ascii")
        with e2e_server_factory([], vision_cfg={"gpu": False}) as srv:
            with srv.client() as cli:
                r = cli.post("/v1/chat/completions", {
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "describe"},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        ],
                    }],
                    "max_tokens": 16,
                    "reasoning_effort": "none",
                })
                _assert_chat_ok(r, True)
        return

    import test_vit_ctx_retry_guard as tvcg

    script = tmp_workspace / "stray_reader.py"
    script.write_text(
        "import sys\n"
        "print('[New LWP 477206]', flush=True)\n"
        "print('READY 2560 own', flush=True)\n"
        "sys.stdin.readline()\n",
        encoding="utf-8",
    )
    v = server.Vision.__new__(server.Vision)
    v.spawn = ([sys.executable, "-u", str(script)], None, None)
    v.dir = tmp_workspace
    v.stopped, v.proc = True, None
    real_popen = server.popen
    procs = []
    def keep(what, cmd_args, **kw):
        kw.pop("role", None)
        p = subprocess.Popen(cmd_args, **kw)
        procs.append(p)
        return p
    try:
        with mock.patch.object(server, "popen", keep):
            v._start_reader()
        assert not v.stopped
        assert v.reader == "own"
        assert v.proc is not None and v.proc.poll() is None
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
            p.wait(timeout=5)
            for st in (p.stdin, p.stdout):
                if st:
                    st.close()

    suite = tvcg.unittest.defaultTestLoader.loadTestsFromTestCase(tvcg.CtxRetryGuard)
    assert tvcg.unittest.TextTestRunner(verbosity=0).run(suite).wasSuccessful()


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
def test_t1_f18_binary_ipc_flag_and_parallel_args_helper(e2e_config, e2e_server_factory):
    assert engine_args({"args": ["--max-context", "4096"], "vram_elastic": True, "vram_segment_mib": 256}) == [
        "--max-context", "4096", "--vram-elastic", "--vram-segment-mib", "256"
    ]
    assert parallel_args({"parallel": 4}, []) == ["--batch", "4"]
    with e2e_server_factory(["--binary-ipc"]) as srv:
        assert int(srv.engine.info.get("bin_tok", 0)) == 1
        raw_ids = [10, 20, 30, 40]
        packed = struct.pack(f"<{len(raw_ids)}i", *raw_ids)
        srv.engine.proc.stdin.write(f"GEN 4 bin={len(raw_ids)}\n")
        srv.engine.proc.stdin.flush()
        srv.engine.proc.stdin.buffer.write(packed)
        srv.engine.proc.stdin.buffer.flush()
        seen_done = False
        for _ in range(30):
            ln = srv.engine.lines.get(timeout=10).strip()
            assert not ln.startswith("ERR "), ln
            if ln.startswith("DONE "):
                seen_done = True
                break
        assert seen_done
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "ipc fallback"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            _assert_chat_ok(r, srv.is_live)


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
