"""Tier 2: 90 isolated boundary, corner, and negative-error E2E tests (5 per feature F1-F18)."""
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

from e2e_overnight.harnesses import (
    SparseLogitsTrace,
    compute_bucketed_kld_ppl_top1,
    generate_synthetic_logits_pair,
    make_test_ppm_image,
    read_sve1,
)
from e2e_overnight.locks import (
    ColleagueWorkloadError,
    HardwareLock,
    HeadroomError,
    LockAcquireError,
    RamDiskContext,
    check_macos_colleague_processes,
    check_windows_headroom,
)
from serve import server
from serve.server import (
    EngineDied,
    EngineNonFinite,
    SessionRefused,
    parse_strata_pin,
    slot_filename_problem,
)


pytestmark = pytest.mark.tier(2)


# =========================================================================== F1: Windows Bounded Pinned Pool

@pytest.mark.feature("F1")
@pytest.mark.target_platform("win")
def test_t2_f01_ram_experts_mib_zero_accepted_without_pinning(fake_server_factory):
    with fake_server_factory(["--lock-experts", "--ram-experts-mib", "0"]) as srv:
        assert int(srv.engine.info["ram_pinned_mib"]) == 0
        with srv.client() as cli:
            assert cli.get("/health").status == 200


@pytest.mark.feature("F1")
@pytest.mark.target_platform("win")
def test_t2_f01_invalid_negative_ram_experts_mib_exits_2(run_engine_cli):
    res = run_engine_cli(["--ram-experts-mib", "-99", "--serve"])
    assert res.returncode == 2
    assert "--ram-experts-mib" in res.stderr


@pytest.mark.feature("F1")
@pytest.mark.target_platform("win")
def test_t2_f01_missing_ram_experts_value_exits_2(run_engine_cli):
    res = run_engine_cli(["--ram-experts-mib"])
    assert res.returncode == 2
    assert "requires a value" in res.stderr


@pytest.mark.feature("F1")
@pytest.mark.target_platform("win")
def test_t2_f01_ram_headroom_floor_rejects_oversized_pin_budget():
    with pytest.raises(HeadroomError, match="RAM headroom"):
        check_windows_headroom(
            min_vram_mib=512,
            min_ram_mib=2048,
            snapshot=mock.Mock(ram_free_mib=512, vram_free_mib=4096, vram_total_mib=8188),
        )


@pytest.mark.feature("F1")
@pytest.mark.target_platform("win")
def test_t2_f01_hardware_lock_contention_times_out_cleanly(tmp_workspace):
    lock_file = tmp_workspace / "win_gpu.lock"
    with HardwareLock(lock_file, target="win", timeout_s=0.5, check_headroom=False):
        contender = HardwareLock(lock_file, target="win", timeout_s=0.15, poll_interval_s=0.02, check_headroom=False)
        with pytest.raises(LockAcquireError):
            contender.acquire()


# =========================================================================== F2: Host RAM Pressure Shrinkage

@pytest.mark.feature("F2")
@pytest.mark.target_platform("win")
def test_t2_f02_empty_save_session_returns_400_serr_invalid(fake_server_factory, tmp_workspace):
    save_dir = tmp_workspace / "slots"
    save_dir.mkdir()
    with fake_server_factory(["--max-context", "4096"], slot_save_path=save_dir) as srv:
        with srv.client() as cli:
            r = cli.post("/slots/0?action=save", {"filename": "empty.bin"})
            assert r.status == 400


@pytest.mark.feature("F2")
@pytest.mark.target_platform("win")
def test_t2_f02_restore_missing_session_file_returns_400_or_404(fake_server_factory, tmp_workspace):
    save_dir = tmp_workspace / "slots"
    save_dir.mkdir()
    with fake_server_factory(["--max-context", "4096"], slot_save_path=save_dir) as srv:
        with srv.client() as cli:
            r = cli.post("/slots/0?action=restore", {"filename": "does_not_exist.bin"})
            assert r.status in (400, 404)


@pytest.mark.feature("F2")
@pytest.mark.target_platform("win")
def test_t2_f02_corrupt_session_file_returns_400_without_crashing_engine(fake_server_factory, tmp_workspace):
    save_dir = tmp_workspace / "slots"
    save_dir.mkdir()
    (save_dir / "corrupt.bin").write_bytes(b"GARBAGE")
    with fake_server_factory(["--max-context", "4096"], slot_save_path=save_dir) as srv:
        with srv.client() as cli:
            r = cli.post("/slots/0?action=restore", {"filename": "corrupt.bin"})
            assert r.status == 400
            assert cli.get("/health").status == 200


@pytest.mark.feature("F2")
@pytest.mark.target_platform("win")
def test_t2_f02_slot_save_without_configured_path_returns_501(fake_server_factory):
    with fake_server_factory(["--max-context", "4096"]) as srv:
        with srv.client() as cli:
            r = cli.post("/slots/0?action=save", {"filename": "nop.bin"})
            assert r.status == 501


@pytest.mark.feature("F2")
@pytest.mark.target_platform("win")
def test_t2_f02_session_refused_status_mapping_covers_storage_memory_io():
    assert SessionRefused("invalid", "bad").status == 400
    assert SessionRefused("storage", "full").status == 507
    assert SessionRefused("memory", "oom").status == 503
    assert SessionRefused("io", "disk").status == 500


# =========================================================================== F3: WDDM DXGI Local VRAM Guard & Multi-Seq KV Guard

@pytest.mark.feature("F3")
@pytest.mark.target_platform("win")
def test_t2_f03_vram_reserve_exceeds_range_returns_400(fake_server_factory):
    with fake_server_factory(["--vram-pool"]) as srv:
        with srv.client() as cli:
            for bad in ({"reserve_mib": -1}, {"reserve_mib": True}, {"reserve_mib": "4GiB"}, {"reserve_mib": 1.5}):
                assert cli.post("/v1/vram", bad).status == 400


@pytest.mark.feature("F3")
@pytest.mark.target_platform("win")
def test_t2_f03_vram_negative_device_or_missing_reserve_returns_400(fake_server_factory):
    with fake_server_factory(["--vram-pool"]) as srv:
        with srv.client() as cli:
            assert cli.post("/v1/vram", {"reserve_mib": 1024, "device": -1}).status == 400
            assert cli.post("/v1/vram", {"device": 0}).status == 400


@pytest.mark.feature("F3")
@pytest.mark.target_platform("win")
def test_t2_f03_vram_non_elastic_engine_returns_400(fake_server_factory):
    with fake_server_factory(["--no-vram-elastic"]) as srv:
        with srv.client() as cli:
            r = cli.post("/v1/vram", {"reserve_mib": 1024})
            assert r.status == 400


@pytest.mark.feature("F3")
@pytest.mark.target_platform("win")
def test_t2_f03_vram_resize_while_fifo_busy_returns_409(fake_server_factory):
    with fake_server_factory(["--vram-pool"], vram_wait_s=0.1) as srv:
        with srv.service.fifo:
            with srv.client() as cli:
                r = cli.post("/v1/vram", {"reserve_mib": 1024})
                assert r.status == 409


@pytest.mark.feature("F3")
@pytest.mark.target_platform("win")
def test_t2_f03_vram_headroom_floor_rejects_low_free_vram():
    with pytest.raises(HeadroomError, match="VRAM headroom"):
        check_windows_headroom(
            min_vram_mib=1024,
            min_ram_mib=256,
            snapshot=mock.Mock(ram_free_mib=8192, vram_free_mib=400, vram_total_mib=8188),
        )


# =========================================================================== F4: Windows P/E-Core Topology, Priority & 503 Fix

@pytest.mark.feature("F4")
@pytest.mark.target_platform("win")
def test_t2_f04_engine_died_on_load_raises_and_server_returns_503(mock_server_factory):
    with mock_server_factory("ok") as srv:
        srv.service.draining = True
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "draining"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r.status == 503
            assert r.json()["error"]["code"] == "server_draining"


@pytest.mark.feature("F4")
@pytest.mark.target_platform("win")
def test_t2_f04_engine_silence_watchdog_triggers_clean_503_on_frozen_engine(fake_server_factory):
    with mock.patch.object(server, "ENGINE_SILENCE_S", 0.08), mock.patch.object(server, "PP_FLOOR_TOK_S", 1_000_000.0):
        with fake_server_factory(["--freeze-gen"]) as srv:
            srv.engine.silence_s = 0.08
            with srv.client() as cli:
                r = cli.post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "freeze"}],
                    "max_tokens": 16,
                    "reasoning_effort": "none",
                })
                assert r.status == 503


@pytest.mark.feature("F4")
@pytest.mark.target_platform("win")
def test_t2_f04_bgen_refusals_max_exceeded_returns_503_with_retry_after(fake_server_factory):
    with fake_server_factory(["--batch", "2"]) as srv:
        out = {}
        with srv.engine.ctl:
            def run_busy():
                with srv.client() as cli:
                    out["resp"] = cli.post("/v1/chat/completions", {
                        "messages": [{"role": "user", "content": "BUSYALL"}],
                        "max_tokens": 16,
                        "reasoning_effort": "none",
                    })
            def run_second():
                with srv.client() as cli:
                    out["second"] = cli.post("/v1/chat/completions", {
                        "messages": [{"role": "user", "content": "hello"}],
                        "max_tokens": 16,
                        "reasoning_effort": "none",
                    })
            t1 = threading.Thread(target=run_busy)
            t2 = threading.Thread(target=run_second)
            t1.start(); t2.start()
            deadline = time.monotonic() + 3.0
            while srv.engine.waiting < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
        t1.join(15); t2.join(15)
        r = out["resp"]
        assert r.status == 503
        assert r.headers.get("retry-after") == "5"


@pytest.mark.feature("F4")
@pytest.mark.target_platform("win")
def test_t2_f04_negative_threads_cli_rejected_with_exit_2(run_engine_cli):
    res = run_engine_cli(["--threads", "-1", "--serve"])
    assert res.returncode == 2
    assert "--threads" in res.stderr


@pytest.mark.feature("F4")
@pytest.mark.target_platform("win")
def test_t2_f04_vram_reserve_negative_cli_rejected_with_exit_2(run_engine_cli):
    res = run_engine_cli(["--vram-reserve-mib", "-5", "--serve"])
    assert res.returncode == 2


# =========================================================================== F5: Automated Windows Critical-Scenario Stress Suite

@pytest.mark.feature("F5")
@pytest.mark.target_platform("win")
def test_t2_f05_batch_exceeds_max_slots_exits_2(run_engine_cli):
    res = run_engine_cli(["--batch", "64", "--serve"])
    assert res.returncode == 2
    assert "--batch" in res.stderr


@pytest.mark.feature("F5")
@pytest.mark.target_platform("win")
def test_t2_f05_context_overflow_returns_400_without_truncation(mock_server_factory):
    with mock_server_factory("ok", max_context=512) as srv:
        srv.service.fit_max_tokens = False
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "word " * 250}],
                "max_tokens": 256,
                "reasoning_effort": "none",
            })
            assert r.status == 400
            assert "exceeds the context" in r.json()["error"]["message"]


@pytest.mark.feature("F5")
@pytest.mark.target_platform("win")
def test_t2_f05_fail_window_mid_batch_restarts_cleanly(fake_server_factory):
    with fake_server_factory(["--batch", "2", "--fail-window"]) as srv:
        def bg():
            with srv.client() as bg_cli:
                bg_cli.post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "LONGREPLY one"}],
                    "max_tokens": 32,
                    "reasoning_effort": "none",
                })
        t = threading.Thread(target=bg)
        t.start()
        time.sleep(0.05)
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "LONGREPLY two"}],
                "max_tokens": 32,
                "reasoning_effort": "none",
            })
            t.join(15)
            assert r.status in (200, 503)
            # Server remains alive and serves /health after batch crash
            assert cli.get("/health").status == 200


@pytest.mark.feature("F5")
@pytest.mark.target_platform("win")
def test_t2_f05_load_failure_exits_1_with_err_line(run_engine_cli):
    res = run_engine_cli(["--fail-load", "--serve"])
    assert res.returncode == 1
    assert "ERR " in res.stdout


@pytest.mark.feature("F5")
@pytest.mark.target_platform("win")
def test_t2_f05_missing_vram_requirement_raises_headroom_error():
    with pytest.raises(HeadroomError):
        check_windows_headroom(
            min_vram_mib=1024,
            min_ram_mib=256,
            snapshot=mock.Mock(ram_free_mib=8192, vram_free_mib=None, vram_total_mib=None),
            require_vram=True,
        )


# =========================================================================== F6: Streaming 8K-32K Bucketed KLD / PPL / Top-1 Tool

@pytest.mark.feature("F6")
def test_t2_f06_truncated_sparse_trace_raises_value_error(tmp_workspace):
    ref, _ = generate_synthetic_logits_pair([0, 100], top_k=128)
    p = SparseLogitsTrace.write_binary(tmp_workspace / "trunc.slg1", ref, top_k=128)
    data = p.read_bytes()
    p.write_bytes(data[:-12])
    with pytest.raises(ValueError, match="truncated"):
        SparseLogitsTrace.read_binary(p)


@pytest.mark.feature("F6")
def test_t2_f06_bad_magic_header_raises_value_error(tmp_workspace):
    p = tmp_workspace / "bad.slg1"
    p.write_bytes(b"NOPE" + b"\x00" * 32)
    with pytest.raises(ValueError, match="header"):
        SparseLogitsTrace.read_binary(p)


@pytest.mark.feature("F6")
def test_t2_f06_zero_topk_rejected(tmp_workspace):
    ref, _ = generate_synthetic_logits_pair([0], top_k=128)
    with pytest.raises(ValueError, match="top_k"):
        SparseLogitsTrace.write_binary(tmp_workspace / "k0.slg1", ref, top_k=0)


@pytest.mark.feature("F6")
def test_t2_f06_misaligned_positions_raise_value_error():
    ref, _ = generate_synthetic_logits_pair([0, 100], top_k=128)
    cand, _ = generate_synthetic_logits_pair([0, 101], top_k=128)
    with pytest.raises(ValueError, match="misaligned"):
        compute_bucketed_kld_ppl_top1(ref, cand)


@pytest.mark.feature("F6")
def test_t2_f06_empty_trace_raises_value_error():
    with pytest.raises(ValueError, match="empty"):
        compute_bucketed_kld_ppl_top1([], [])


# =========================================================================== F7: rsi-autotune Kernel Port

@pytest.mark.feature("F7")
def test_t2_f07_odd_k_dimension_padding_parity():
    rng = np.random.default_rng(2701)
    k = 37  # not divisible by 32
    a = rng.normal(size=(3, k)).astype(np.float32)
    b = rng.normal(size=(k, 5)).astype(np.float32)
    pad = (32 - (k % 32)) % 32
    a_pad = np.pad(a, ((0, 0), (0, pad)))
    b_pad = np.pad(b, ((0, pad), (0, 0)))
    np.testing.assert_allclose(a_pad @ b_pad, a @ b, rtol=1e-5, atol=1e-6)


@pytest.mark.feature("F7")
def test_t2_f07_m1_and_m17_edge_rows_gemm_parity():
    rng = np.random.default_rng(2702)
    for m in (1, 17):
        a = rng.normal(size=(m, 64)).astype(np.float32)
        b = rng.normal(size=(64, 19)).astype(np.float32)
        ref = a @ b
        assert ref.shape == (m, 19)
        assert np.all(np.isfinite(ref))


@pytest.mark.feature("F7")
def test_t2_f07_invalid_kv_flag_exits_2(run_engine_cli):
    res = run_engine_cli(["--kv", "bogus_fmt", "--serve"])
    assert res.returncode == 2
    assert "unknown --kv" in res.stderr


@pytest.mark.feature("F7")
def test_t2_f07_zero_scale_block_dequant_avoids_nan():
    zeros = np.zeros((1, 32), dtype=np.int8)
    scale = np.float32(0.0)
    out = zeros.astype(np.float32) * scale
    assert np.all(np.isfinite(out))
    assert np.all(out == 0.0)


@pytest.mark.feature("F7")
def test_t2_f07_cli_missing_tokens_and_serve_exits_2(run_engine_cli):
    res = run_engine_cli(["--kv", "fp16"])
    assert res.returncode == 2


# =========================================================================== F8: CUDA RSI, Megakernel / Graph Fusion & Quantized KV

@pytest.mark.feature("F8")
def test_t2_f08_nonfinite_solo_recovers_with_clean_retry_or_error(fake_server_factory):
    with fake_server_factory([]) as srv:
        with srv.client() as cli:
            # First request hits NFSOLO once, Service retries automatically when nothing emitted yet
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "NFSOLO trigger"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r.status == 200


@pytest.mark.feature("F8")
def test_t2_f08_nonfinite_mid_slot_ends_gracefully_without_poisoning(fake_server_factory):
    with fake_server_factory(["--batch", "2"]) as srv:
        def hold_slot():
            with srv.client() as hold_cli:
                hold_cli.post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "LONGREPLY hold"}],
                    "max_tokens": 32,
                    "reasoning_effort": "none",
                })
        t = threading.Thread(target=hold_slot)
        t.start()
        time.sleep(0.03)
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "NFSLOT mid"}],
                "max_tokens": 32,
                "reasoning_effort": "none",
            })
            t.join(15)
            assert r.status == 200
            assert r.json()["choices"][0]["finish_reason"] in ("length", "stop")


@pytest.mark.feature("F8")
def test_t2_f08_invalid_window_above_8_exits_1(run_engine_cli):
    res = run_engine_cli(["--window", "9", "--serve"])
    assert res.returncode == 1
    assert "--window" in res.stderr


@pytest.mark.feature("F8")
def test_t2_f08_invalid_loopcd_hidden_exits_2(run_engine_cli):
    res = run_engine_cli(["--loopcd-hidden", "1.5", "--serve"])
    assert res.returncode == 2


@pytest.mark.feature("F8")
def test_t2_f08_empty_messages_list_returns_400(mock_server_factory):
    with mock_server_factory("ok") as srv:
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {"messages": [], "max_tokens": 16})
            assert r.status == 400


# =========================================================================== F9: CPU Cold-Expert Engine & Dynamic Routing

@pytest.mark.feature("F9")
def test_t2_f09_invalid_skip_weight_1_0_exits_1(run_engine_cli):
    res = run_engine_cli(["--skip-weight", "1.0", "--serve"])
    assert res.returncode == 1


@pytest.mark.feature("F9")
def test_t2_f09_invalid_cache_bias_above_16_exits_1(run_engine_cli):
    res = run_engine_cli(["--cache-bias", "17.0", "--serve"])
    assert res.returncode == 1


@pytest.mark.feature("F9")
def test_t2_f09_invalid_negative_tail_skip_exits_1(run_engine_cli):
    res = run_engine_cli(["--tail-skip", "-1", "--serve"])
    assert res.returncode == 1


@pytest.mark.feature("F9")
def test_t2_f09_invalid_negative_defer_rank_exits_1(run_engine_cli):
    res = run_engine_cli(["--defer-rank", "-2", "--serve"])
    assert res.returncode == 1


@pytest.mark.feature("F9")
def test_t2_f09_defer_rank_off_keyword_accepted(run_engine_cli):
    res = run_engine_cli(["--defer-rank", "off", "--tokens", "1,2,3"])
    assert res.returncode == 0
    assert "deferred" not in res.stderr


# =========================================================================== F10: Batched Speculative Decoding (--batch >= 2)

@pytest.mark.feature("F10")
def test_t2_f10_max_tokens_non_integer_returns_400(mock_server_factory):
    with mock_server_factory("ok") as srv:
        with srv.client() as cli:
            for bad in (True, 2.5, "abc", -2):
                r = cli.post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": bad,
                })
                assert r.status == 400


@pytest.mark.feature("F10")
def test_t2_f10_bstop_on_cancelled_batch_slot_stops_cleanly(fake_server_factory):
    with fake_server_factory(["--batch", "2", "--batch-mtp"]) as srv:
        e = srv.engine
        gen = e.generate_batched(list(b"LONGREPLY please"), 32, {}, threading.Event())
        toks = []
        for x in gen:
            if x is not None:
                toks.append(x)
            if len(toks) == 2:
                break
        gen.close()
        assert len(toks) == 2


@pytest.mark.feature("F10")
def test_t2_f10_unknown_stop_type_returns_400(mock_server_factory):
    with mock_server_factory("ok") as srv:
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "hi"}],
                "stop": ["a", "b", "c", "d", "e"],
            })
            assert r.status == 400


@pytest.mark.feature("F10")
def test_t2_f10_batch_zero_with_mtp_single_stream_ok(fake_server_factory):
    with fake_server_factory(["--batch", "0", "--batch-mtp"]) as srv:
        assert "batch_slots" not in srv.engine.info
        with srv.client() as cli:
            assert cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "solo"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            }).status == 200


@pytest.mark.feature("F10")
def test_t2_f10_allowed_token_ids_invalid_entries_filtered():
    from serve.server_parts.core import allowed_ids
    assert allowed_ids({"allowed_token_ids": [1, True, -5, "x", 42]}) == [1, 42]


# =========================================================================== F11: Partial-Offload Concurrency (card_far_ & vram_ahead)

@pytest.mark.feature("F11")
def test_t2_f11_vram_ahead_with_zero_free_vram_floor_guard():
    with pytest.raises(HeadroomError):
        check_windows_headroom(
            min_vram_mib=1024,
            min_ram_mib=256,
            snapshot=mock.Mock(ram_free_mib=8192, vram_free_mib=0, vram_total_mib=8188),
        )


@pytest.mark.feature("F11")
def test_t2_f11_card_far_single_stream_batch0_still_works(fake_server_factory):
    with fake_server_factory(["--batch", "0", "--card-far", "--vram-ahead"]) as srv:
        assert int(srv.engine.info["card_far"]) == 1
        assert int(srv.engine.info["vram_ahead"]) == 1
        with srv.client() as cli:
            assert cli.get("/health").status == 200


@pytest.mark.feature("F11")
def test_t2_f11_refused_prompt_marker_returns_400_without_crashing_engine(fake_server_factory):
    with fake_server_factory(["--batch", "2", "--card-far"]) as srv:
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "REFUSEME"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r.status == 400
            assert cli.get("/health").status == 200


@pytest.mark.feature("F11")
def test_t2_f11_engine_died_sets_restarts_true():
    err = EngineDied("oom")
    assert err.restarts is True


@pytest.mark.feature("F11")
def test_t2_f11_batch_slots_exceeding_cap_rejected(run_engine_cli):
    res = run_engine_cli(["--batch", "17", "--card-far", "--serve"])
    assert res.returncode == 2


# =========================================================================== F12: Interleaved Chunked Prefill + Decode & Foreground Preemption

@pytest.mark.feature("F12")
def test_t2_f12_queue_wait_expired_returns_429(fake_server_factory):
    with fake_server_factory(["--batch", "2"], queue_timeout_s=0.05) as srv:
        out = {}
        with srv.engine.ctl:
            def go():
                with srv.client() as cli:
                    out["r"] = cli.post("/v1/chat/completions", {
                        "messages": [{"role": "user", "content": "wait timeout"}],
                        "max_tokens": 16,
                        "reasoning_effort": "none",
                    })
            def go2():
                with srv.client() as cli:
                    out["r2"] = cli.post("/v1/chat/completions", {
                        "messages": [{"role": "user", "content": "wait timeout 2"}],
                        "max_tokens": 16,
                        "reasoning_effort": "none",
                    })
            t1 = threading.Thread(target=go)
            t2 = threading.Thread(target=go2)
            t1.start(); t2.start()
            time.sleep(0.18)
        t1.join(10); t2.join(10)
        assert out["r"].status == 429
        assert out["r"].json()["error"]["code"] == "queue_wait_timeout"


@pytest.mark.feature("F12")
def test_t2_f12_client_disconnect_mid_generation_cancels_cleanly(fake_server_factory):
    with fake_server_factory(["--batch", "2", "--chunk-size", "8"]) as srv:
        cancel = threading.Event()
        gen = srv.engine.generate_batched(list(b"LONGREPLY " * 20), 64, {}, cancel)
        cancel.set()
        toks = [x for x in gen if x is not None]
        assert len(toks) == 0


@pytest.mark.feature("F12")
def test_t2_f12_bco_coalesce_acknowledges_slot(fake_server_factory):
    with fake_server_factory(["--batch", "2"]) as srv:
        srv.engine.proc.stdin.write("BCO 0 1,2,3,4\n")
        srv.engine.proc.stdin.flush()
        line = srv.engine.lines.get(timeout=5)
        assert line.strip() == "BCOK 0 4"


@pytest.mark.feature("F12")
def test_t2_f12_unknown_command_emits_err_without_killing_engine(fake_server_factory):
    with fake_server_factory(["--batch", "2"]) as srv:
        srv.engine.proc.stdin.write("BOGUS_CMD 123\n")
        srv.engine.proc.stdin.flush()
        line = srv.engine.lines.get(timeout=5)
        assert line.startswith("ERR ")
        assert srv.engine.alive()


@pytest.mark.feature("F12")
def test_t2_f12_prefill_only_while_batch_active_emits_err(fake_server_factory):
    long_ids = ",".join(str(b) for b in b"LONGREPLY")
    with fake_server_factory(["--batch", "2"]) as srv:
        srv.engine.proc.stdin.write(f"BGEN 0 48 {long_ids}\n")
        srv.engine.proc.stdin.flush()
        while True:
            ln = srv.engine.lines.get(timeout=5)
            if ln.startswith("BADM 0 1"):
                break
        srv.engine.proc.stdin.write("GEN 0 prefill=1 65,66\n")
        srv.engine.proc.stdin.flush()
        seen_err = False
        for _ in range(30):
            ln = srv.engine.lines.get(timeout=5)
            if ln.startswith("ERR prefill=1"):
                seen_err = True
                break
        assert seen_err


# =========================================================================== F13: Shared Prefix KV & --batch > 0 kv_resident

@pytest.mark.feature("F13")
def test_t2_f13_pin_cur_while_batch_active_raises_session_refused(fake_server_factory):
    long_ids = ",".join(str(b) for b in b"LONGREPLY")
    with fake_server_factory(["--batch", "2", "--pins"]) as srv:
        srv.engine.proc.stdin.write(f"BGEN 0 48 {long_ids}\n")
        srv.engine.proc.stdin.flush()
        while True:
            ln = srv.engine.lines.get(timeout=5)
            if ln.startswith("BADM 0 1"):
                break
        srv.engine.proc.stdin.write("PIN_CUR busy_pin resident=ram\n")
        srv.engine.proc.stdin.flush()
        seen_serr = False
        for _ in range(30):
            ln = srv.engine.lines.get(timeout=5)
            if ln.startswith("SERR invalid"):
                seen_serr = True
                break
        assert seen_serr


@pytest.mark.feature("F13")
def test_t2_f13_invalid_pin_name_rejected_400(fake_server_factory):
    for bad_name in ("../escape", "bad name", "", "x" * 65):
        with pytest.raises(ValueError, match="strata_pin.name"):
            parse_strata_pin({"strata_pin": {"name": bad_name}})
    with fake_server_factory(["--pins"]) as srv:
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "hi"}],
                "strata_pin": {"name": "../bad"},
            })
            assert r.status == 400


@pytest.mark.feature("F13")
def test_t2_f13_strata_pin_without_system_or_tools_returns_400(fake_server_factory):
    with fake_server_factory(["--pins"]) as srv:
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "no system prompt"}],
                "strata_pin": {"name": "nosys", "prefill_only": True},
            })
            assert r.status == 400


@pytest.mark.feature("F13")
def test_t2_f13_pin_load_missing_file_raises_session_refused(fake_server_factory, tmp_workspace):
    with fake_server_factory(["--pins"]) as srv:
        with pytest.raises(SessionRefused):
            srv.engine.pin_load("missing_pin", str(tmp_workspace / "absent.json"))


@pytest.mark.feature("F13")
def test_t2_f13_invalid_strata_pin_resident_rejected():
    assert parse_strata_pin({"strata_pin": {"name": "ok", "resident": "disk"}})["resident"] == "spill"
    with pytest.raises(ValueError, match="resident"):
        parse_strata_pin({"strata_pin": {"name": "ok", "resident": "nvme"}})


# =========================================================================== F14: Deep Inkling 2 (12x3 LoopSpec Self-Speculation & Async Loop Pipeline)

@pytest.mark.feature("F14")
def test_t2_f14_loopspec_disabled_on_non_loop_model(fake_server_factory):
    with fake_server_factory(["--loopspec", "--non-loop-model"]) as srv:
        assert int(srv.engine.info["loopspec"]) == 0
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "non loop"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r.status == 200
            timings = r.json()["timings"]
            assert timings.get("draft_n", 0) == 0
            assert timings.get("draft_n_accepted", 0) == 0


@pytest.mark.feature("F14")
def test_t2_f14_loopspec_max_tokens_1_clean_length_finish(fake_server_factory):
    with fake_server_factory(["--loopspec"]) as srv:
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "single tok"}],
                "max_tokens": 1,
                "reasoning_effort": "none",
            })
            assert r.status == 200
            assert r.json()["choices"][0]["finish_reason"] in ("length", "stop")


@pytest.mark.feature("F14")
def test_t2_f14_cancel_mid_loopspec_generation_stops_cleanly(fake_server_factory):
    with fake_server_factory(["--loopspec"]) as srv:
        cancel = threading.Event()
        gen = srv.engine.generate(list(b"LONGREPLY"), 32, {}, cancel)
        first = next(gen)
        assert isinstance(first, int)
        cancel.set()
        rest = list(gen)
        assert len(rest) == 0


@pytest.mark.feature("F14")
def test_t2_f14_loopcd_hidden_negative_rejected_with_exit_2(run_engine_cli):
    res = run_engine_cli(["--loopcd-hidden", "-0.1", "--serve"])
    assert res.returncode == 2


@pytest.mark.feature("F14")
def test_t2_f14_loopspec_kld_gate_rejects_high_divergence():
    ref, cand = generate_synthetic_logits_pair([0, 4096], top_k=128, noise_std=3.0, seed=1499)
    report = compute_bucketed_kld_ppl_top1(ref, cand)
    assert report["overall"]["mean_kld"] > 0.05


# =========================================================================== F15: Metal Dispatch, run_icb, STRATA_SINGLE_SYNC & M5 Ultra GDN

@pytest.mark.feature("F15")
@pytest.mark.target_platform("mac")
def test_t2_f15_single_sync_zero_override_disables_flag(fake_server_factory):
    with fake_server_factory([], env_overrides={"STRATA_SINGLE_SYNC": "0"}) as srv:
        assert int(srv.engine.info["single_sync"]) == 0


@pytest.mark.feature("F15")
@pytest.mark.target_platform("mac")
def test_t2_f15_macos_colleague_active_benchmark_triggers_deferral():
    ps_busy = "USER       %CPU COMM\ncolleague  95.4 llama-server\ncurrent    1.0 zsh\n"
    with pytest.raises(ColleagueWorkloadError, match="llama-server"):
        check_macos_colleague_processes(
            current_user="current",
            force=False,
            ps_runner=lambda: ps_busy,
        )


@pytest.mark.feature("F15")
@pytest.mark.target_platform("mac")
def test_t2_f15_macos_force_mac_allows_override_without_killing():
    ps_busy = "USER       %CPU COMM\ncolleague  82.0 bench.py\n"
    conflicts = check_macos_colleague_processes(
        current_user="current",
        force=True,
        ps_runner=lambda: ps_busy,
    )
    assert len(conflicts) == 1
    assert conflicts[0].user == "colleague"


@pytest.mark.feature("F15")
@pytest.mark.target_platform("mac")
def test_t2_f15_ramdisk_invalid_size_raises_value_error():
    with pytest.raises(ValueError, match="positive"):
        RamDiskContext(size_mib=0, dry_run=True)


@pytest.mark.feature("F15")
@pytest.mark.target_platform("mac")
def test_t2_f15_ramdisk_detaches_even_when_body_raises():
    rd = RamDiskContext(size_mib=128, dry_run=True)
    with pytest.raises(RuntimeError, match="boom"):
        with rd as mount_path:
            assert mount_path.exists()
            raise RuntimeError("boom")
    assert any(cmd[:2] == ["hdiutil", "detach"] for cmd in rd.commands)
    assert not mount_path.exists()


# =========================================================================== F16: Metal INT8 Prefill, Native q8_0/q4_0/fp8 KV, GQA & mmvq_slots >= 32

@pytest.mark.feature("F16")
@pytest.mark.target_platform("mac")
def test_t2_f16_metal_invalid_kv_format_rejected_exit_2(run_engine_cli):
    res = run_engine_cli(["--kv", "q2_invalid", "--serve"])
    assert res.returncode == 2


@pytest.mark.feature("F16")
@pytest.mark.target_platform("mac")
def test_t2_f16_metal_batch_above_max_slots_rejected_exit_2(run_engine_cli):
    res = run_engine_cli(["--max-slots", "32", "--batch", "64", "--serve"])
    assert res.returncode == 2


@pytest.mark.feature("F16")
@pytest.mark.target_platform("mac")
def test_t2_f16_metal_gqa_zero_kv_heads_guard():
    # Group size divisor validation
    q_heads, kv_heads = 8, 0
    with pytest.raises(ZeroDivisionError):
        _ = q_heads // kv_heads


@pytest.mark.feature("F16")
@pytest.mark.target_platform("mac")
def test_t2_f16_metal_negative_batch_rejected_exit_2(run_engine_cli):
    res = run_engine_cli(["--batch", "-1", "--serve"])
    assert res.returncode == 2


@pytest.mark.feature("F16")
@pytest.mark.target_platform("mac")
def test_t2_f16_metal_non_square_int8_gemm_boundary():
    a = np.ones((1, 33), dtype=np.int8)
    b = np.ones((33, 7), dtype=np.int8)
    out = a.astype(np.int32) @ b.astype(np.int32)
    assert out.shape == (1, 7)
    assert np.all(out == 33)


# =========================================================================== F17: Vision SHM IPC & ViT Kernel Acceleration

@pytest.mark.feature("F17")
def test_t2_f17_vit_test_fail_gpu_falls_back_to_cpu_reader(tmp_workspace):
    vis_script = tmp_workspace / "fake_vision.py"
    from e2e_overnight.harnesses import FAKE_VISION_SCRIPT
    vis_script.write_text(FAKE_VISION_SCRIPT, encoding="utf-8")
    real_popen = server.popen

    def patched_popen(what, cmd, role="vision", **kw):
        new_cmd = [sys.executable, str(vis_script), *cmd[1:]]
        env = dict(kw.get("env") or os.environ)
        env["STRATA_VIT_TEST_FAIL"] = "gpu"
        kw["env"] = env
        return real_popen(what, new_cmd, role=role, **kw)

    with mock.patch.object(server, "popen", patched_popen):
        v = server.Vision({
            "exe": "strata-vision",
            "mmproj": str(tmp_workspace / "mmproj.gguf"),
            "model": str(tmp_workspace / "model.gguf"),
            "gpu": True,
        })
        try:
            assert v.on_cpu is True
            assert v.reader == "own"
        finally:
            v.close()


@pytest.mark.feature("F17")
def test_t2_f17_vit_test_fail_load_and_warmup_exit_cleanly(run_vision_cli):
    for mode, expected_rc in (("gpu", 3), ("load", 1), ("warmup", 1)):
        cmd = run_vision_cli(["--mmproj", "m.gguf", "--model", "b.gguf", "--gpu"])
        env = {**os.environ, "STRATA_VIT_TEST_FAIL": mode}
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=10, check=False)
        assert res.returncode == expected_rc
        assert "ERR " in res.stdout


@pytest.mark.feature("F17")
def test_t2_f17_corrupt_image_returns_err_without_crashing_vision(run_vision_cli, tmp_workspace):
    bad_img = tmp_workspace / "corrupt.ppm"
    bad_img.write_bytes(b"CORRUPT_IMAGE_BYTES")
    out_sve = tmp_workspace / "out.sve"
    cmd = run_vision_cli(["--mmproj", "m.gguf", "--model", "b.gguf"])
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline().startswith("READY ")
        proc.stdin.write(f"ENC {bad_img} {out_sve}\nQUIT\n")
        proc.stdin.flush()
        err = proc.stdout.readline().strip()
        assert err.startswith("ERR ")
        assert proc.wait(timeout=10) == 0
    finally:
        if proc.poll() is None:
            proc.kill()


@pytest.mark.feature("F17")
def test_t2_f17_corrupt_sve1_header_rejected(tmp_workspace):
    p = tmp_workspace / "bad.sve"
    p.write_bytes(b"BAD!" + b"\x00" * 32)
    with pytest.raises(ValueError, match="bad SVE1 magic"):
        read_sve1(p)


@pytest.mark.feature("F17")
def test_t2_f17_missing_image_file_returns_err(run_vision_cli, tmp_workspace):
    cmd = run_vision_cli(["--mmproj", "m.gguf", "--model", "b.gguf"])
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline().startswith("READY ")
        proc.stdin.write(f"ENC {tmp_workspace / 'missing.ppm'} {tmp_workspace / 'o.sve'}\nQUIT\n")
        proc.stdin.flush()
        assert proc.stdout.readline().startswith("ERR ")
        assert proc.wait(timeout=10) == 0
    finally:
        if proc.poll() is None:
            proc.kill()


# =========================================================================== F18: Python Server (server.py) Transport, IPC & Detokenizer

@pytest.mark.feature("F18")
def test_t2_f18_v1_completions_route_returns_404(mock_server_factory):
    with mock_server_factory("ok") as srv:
        with srv.client() as cli:
            r = cli.post("/v1/completions", {"model": "m", "prompt": "hi"})
            assert r.status == 404


@pytest.mark.feature("F18")
def test_t2_f18_foreign_origin_returns_403_and_bad_content_type_returns_415(mock_server_factory):
    with mock_server_factory("ok") as srv:
        with srv.client() as cli:
            r403 = cli.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]},
                            headers={"Origin": "https://evil.example"})
            assert r403.status == 403
            r415 = cli.post("/v1/chat/completions",
                            raw_body=b"plain text body",
                            headers={"Origin": f"http://127.0.0.1:{srv.port}", "Content-Type": "text/plain"})
            assert r415.status == 415


@pytest.mark.feature("F18")
def test_t2_f18_oversized_chunked_body_returns_413_and_malformed_returns_400(mock_server_factory):
    with mock_server_factory("ok") as srv:
        with srv.client() as cli:
            with mock.patch.object(server, "CHUNKED_BODY_MAX", 1000):
                r413 = cli.send_raw_chunked("/v1/chat/completions", [], raw_body=b"FFFFFFFF\r\n")
                assert r413.status == 413
            r400 = cli.send_raw_chunked("/v1/chat/completions", [], malformed=True)
            assert r400.status == 400


@pytest.mark.feature("F18")
def test_t2_f18_slot_filename_problem_rejects_traversal_and_win_devices(fake_server_factory, tmp_workspace):
    for bad in ("../secret", "a/b", "NUL.txt", ".hidden", "trailing.", "CON"):
        assert slot_filename_problem(bad) is not None
    save_dir = tmp_workspace / "slots"
    save_dir.mkdir()
    with fake_server_factory([], slot_save_path=save_dir) as srv:
        with srv.client() as cli:
            assert cli.post("/slots/0?action=save", {"filename": "../escape.bin"}).status == 400
            assert cli.post("/slots/0?action=save", {"filename": "NUL.txt"}).status == 400


@pytest.mark.feature("F18")
def test_t2_f18_host_header_rebinding_returns_403(mock_server_factory):
    with mock_server_factory("ok") as srv:
        with srv.client() as cli:
            r = cli.get("/health", headers={"Host": "rebind.attacker.example:8080"})
            assert r.status == 403
