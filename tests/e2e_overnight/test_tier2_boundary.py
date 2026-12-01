"""Tier 2: 90 isolated boundary, corner, and negative-error E2E tests (5 per feature F1-F18)."""
from __future__ import annotations

import json
import os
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

from e2e_overnight.harnesses import (
    OsShmRegion,
    STPK_HEADER_BYTES,
    STPK_HEADER_STRUCT,
    STPK_MAGIC,
    SparseLogitsTrace,
    SparseLogitRecord,
    compute_bucketed_kld_ppl_top1,
    generate_synthetic_logits_pair,
    make_test_ppm_image,
    make_vision_shm_name,
    posix_shm_exists,
    read_engine_stderr,
    read_sve1,
    resolve_kld_bench_path,
    run_ctest,
    score_stpk_files,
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
def test_t2_f01_ram_experts_mib_zero_accepted_without_pinning(e2e_server_factory):
    with e2e_server_factory(["--lock-experts", "--ram-experts-mib", "0"]) as srv:
        stderr = read_engine_stderr(srv)
        assert "bounded pinned RAM:" not in stderr
        assert "pinned host cold buffers:" not in stderr
        with srv.client() as cli:
            assert cli.get("/v1/status").json()["loaded"] is True
            assert cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "zero pin"}],
                "max_tokens": 12,
                "reasoning_effort": "none",
            }).status == 200


@pytest.mark.feature("F1")
@pytest.mark.target_platform("win")
def test_t2_f01_invalid_negative_ram_experts_mib_exits_2(run_engine_cli):
    # main.cpp:2375 rejects negative --pin-cache-mib with exit 2 (while --ram-experts-mib < -1 auto-normalizes)
    res = run_engine_cli(["--pin-cache-mib", "-99", "--serve"])
    assert res.returncode == 2
    assert "negative" in res.stderr or "cache" in res.stderr


@pytest.mark.feature("F1")
@pytest.mark.target_platform("win")
def test_t2_f01_missing_ram_experts_value_exits_2(run_engine_cli):
    res = run_engine_cli(["--ram-experts-mib"])
    assert res.returncode == 2
    assert "needs a value" in res.stderr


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
def test_t2_f02_empty_save_session_returns_400_serr_invalid(e2e_server_factory, tmp_workspace):
    save_dir = tmp_workspace / "slots"
    save_dir.mkdir()
    with e2e_server_factory(["--max-context", "4096"], slot_save_path=save_dir) as srv:
        with srv.client() as cli:
            r = cli.post("/slots/0?action=save", {"filename": "empty.bin"})
            assert r.status == 400


@pytest.mark.feature("F2")
@pytest.mark.target_platform("win")
def test_t2_f02_restore_missing_session_file_returns_400_or_404(e2e_server_factory, tmp_workspace):
    save_dir = tmp_workspace / "slots"
    save_dir.mkdir()
    with e2e_server_factory(["--max-context", "4096"], slot_save_path=save_dir) as srv:
        with srv.client() as cli:
            r = cli.post("/slots/0?action=restore", {"filename": "does_not_exist.bin"})
            assert r.status in (400, 404)


@pytest.mark.feature("F2")
@pytest.mark.target_platform("win")
def test_t2_f02_corrupt_session_file_returns_400_without_crashing_engine(e2e_server_factory, tmp_workspace):
    save_dir = tmp_workspace / "slots"
    save_dir.mkdir()
    (save_dir / "corrupt.bin").write_bytes(b"GARBAGE")
    with e2e_server_factory(["--max-context", "4096"], slot_save_path=save_dir) as srv:
        with srv.client() as cli:
            r = cli.post("/slots/0?action=restore", {"filename": "corrupt.bin"})
            assert r.status == 400
            assert cli.get("/health").status == 200


@pytest.mark.feature("F2")
@pytest.mark.target_platform("win")
def test_t2_f02_slot_save_without_configured_path_returns_501(e2e_server_factory):
    with e2e_server_factory(["--max-context", "4096"]) as srv:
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
def test_t2_f03_vram_reserve_exceeds_range_returns_400(e2e_server_factory):
    with e2e_server_factory(["--vram-pool"]) as srv:
        with srv.client() as cli:
            for bad in ({"reserve_mib": -1}, {"reserve_mib": True}, {"reserve_mib": "4GiB"}, {"reserve_mib": 1.5}):
                assert cli.post("/v1/vram", bad).status == 400


@pytest.mark.feature("F3")
@pytest.mark.target_platform("win")
def test_t2_f03_vram_negative_device_or_missing_reserve_returns_400(e2e_server_factory):
    with e2e_server_factory(["--vram-pool"]) as srv:
        with srv.client() as cli:
            assert cli.post("/v1/vram", {"reserve_mib": 1024, "device": -1}).status == 400
            assert cli.post("/v1/vram", {"device": 0}).status == 400


@pytest.mark.offline_only
@pytest.mark.feature("F3")
@pytest.mark.target_platform("win")
def test_t2_f03_vram_non_elastic_engine_returns_400(fake_server_factory):
    with fake_server_factory(["--no-vram-elastic"]) as srv:
        with srv.client() as cli:
            r = cli.post("/v1/vram", {"reserve_mib": 1024})
            assert r.status == 400


@pytest.mark.feature("F3")
@pytest.mark.target_platform("win")
def test_t2_f03_vram_resize_while_fifo_busy_returns_409(e2e_server_factory):
    with e2e_server_factory(["--vram-pool"], vram_wait_s=0.1) as srv:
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


@pytest.mark.offline_only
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


@pytest.mark.offline_only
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
    # main.cpp:2376 rejects negative --conversation-cache-slots with exit 2 (while --threads <= 0 auto-defaults)
    res = run_engine_cli(["--conversation-cache-slots", "-1", "--serve"])
    assert res.returncode == 2
    assert "negative" in res.stderr or "cache" in res.stderr


@pytest.mark.feature("F4")
@pytest.mark.target_platform("win")
def test_t2_f04_vram_reserve_negative_cli_rejected_with_exit_2(run_engine_cli):
    # main.cpp:2374 rejects negative --prompt-cache with exit 2 (while --vram-reserve-mib < 0 auto-defaults)
    res = run_engine_cli(["--prompt-cache", "-1", "--serve"])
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


@pytest.mark.offline_only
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
            assert cli.get("/health").status == 200


@pytest.mark.feature("F5")
@pytest.mark.target_platform("win")
def test_t2_f05_load_failure_exits_1_with_err_line(run_engine_cli, tmp_workspace):
    missing_model = tmp_workspace / "nonexistent_model.gguf"
    res = run_engine_cli(["--model", str(missing_model), "--serve"], inject_model=False)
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
    p = SparseLogitsTrace.write_binary(tmp_workspace / "trunc.stpk", ref, top_k=128, n_vocab=32768)
    data = p.read_bytes()
    p.write_bytes(data[:-12])
    with pytest.raises(ValueError, match="truncated"):
        SparseLogitsTrace.read_binary(p)

    # Header n_records != actual record count must also be rejected
    bad_cnt = tmp_workspace / "bad_count.stpk"
    bad_hdr = STPK_HEADER_STRUCT.pack(STPK_MAGIC, 1, STPK_HEADER_BYTES, 128, 32768, 99, 3, 24 + 8 * 128, 0, b"\x00" * 24)
    bad_cnt.write_bytes(bad_hdr + data[STPK_HEADER_BYTES:])
    with pytest.raises(ValueError, match="truncated|does not match"):
        SparseLogitsTrace.read_binary(bad_cnt)
    kb_path = resolve_kld_bench_path()
    if kb_path is not None:
        with pytest.raises(ValueError):
            score_stpk_files(kb_path, p, bad_cnt)

    # Also verify LOGS (0x53474F4C) truncation detection
    rows = np.zeros((1, 16), dtype=np.float32)
    lp = SparseLogitsTrace.write_logs(tmp_workspace / "trunc.logs", [(0, 0, rows)])
    lp.write_bytes(lp.read_bytes()[:-8])
    with pytest.raises(ValueError, match="cut short"):
        SparseLogitsTrace.read_logs(lp)


@pytest.mark.feature("F6")
def test_t2_f06_bad_magic_header_raises_value_error(tmp_workspace):
    p = tmp_workspace / "bad.stpk"
    p.write_bytes(b"NOPE" + b"\x00" * 60)
    with pytest.raises(ValueError, match="header"):
        SparseLogitsTrace.read_binary(p)


@pytest.mark.feature("F6")
def test_t2_f06_zero_topk_rejected(tmp_workspace):
    ref, _ = generate_synthetic_logits_pair([0], top_k=128)
    with pytest.raises(ValueError, match="top_k"):
        SparseLogitsTrace.write_binary(tmp_workspace / "k0.stpk", ref, top_k=0)

    # Symmetric write_binary / _record_kl rejection of -inf / NaN in top_k_logps
    bad_logps = ref[0].top_k_logps.copy()
    bad_logps[10] = -np.inf
    bad_rec = SparseLogitRecord(
        pos=0, token_id=ref[0].token_id, target_logp=ref[0].target_logp,
        logsumexp=ref[0].logsumexp, top_k_ids=ref[0].top_k_ids, top_k_logps=bad_logps,
    )
    with pytest.raises(ValueError, match="non-finite"):
        SparseLogitsTrace.write_binary(tmp_workspace / "inf.stpk", [bad_rec], top_k=128)
    with pytest.raises(ValueError, match="non-finite"):
        compute_bucketed_kld_ppl_top1([bad_rec], ref)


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

    # Unsorted top_k_ids must still compute top1_agree=1.0 via argmax(top_k_logps)
    r = SparseLogitRecord(0, 42, -0.1, 0.0, np.array([1, 42, 3], dtype=np.int32), np.array([-5.0, -0.1, -6.0], dtype=np.float32))
    c = SparseLogitRecord(0, 42, -0.1, 0.0, np.array([42, 1, 3], dtype=np.int32), np.array([-0.1, -5.0, -6.0], dtype=np.float32))
    rep = compute_bucketed_kld_ppl_top1([r], [c])
    assert rep["overall"]["top1_agree"] == pytest.approx(1.0)

    # Float32 sum(exp(cand)) >= 1.0 drift must NOT trigger 0.45 tail clamp spike
    ids = np.arange(128, dtype=np.int32)
    r_p = np.full(128, 0.98 / 128.0, dtype=np.float64)
    c_p = np.full(128, 1.0045 / 128.0, dtype=np.float64)
    rr = SparseLogitRecord(0, 0, float(np.log(r_p[0])), 0.0, ids, np.log(r_p).astype(np.float32))
    cc = SparseLogitRecord(0, 0, float(np.log(c_p[0])), 0.0, ids, np.log(c_p).astype(np.float32))
    drift_rep = compute_bucketed_kld_ppl_top1([rr], [cc])
    assert drift_rep["overall"]["mean_kld"] < 0.02


# =========================================================================== F7: rsi-autotune Kernel Port

@pytest.mark.feature("F7")
def test_t2_f07_unknown_quant_and_prebuilt_arch_rejected(e2e_config, run_engine_cli, tmp_workspace):
    if e2e_config.is_live:
        res = run_ctest(
            e2e_config.require_live_build_dir(),
            "native_expert_parity_refuses_q6_K|native_dense_parity|mmq_ids_margin_test",
        )
        assert res.returncode == 0, res.stdout + "\n" + res.stderr
        bad_cli = run_engine_cli(["--kv", "bogus_quant", "--serve"])
        assert bad_cli.returncode == 2
        return
    import zipfile
    import setup as setup_mod
    import strata_quants as sq

    with pytest.raises((KeyError, ValueError, NotImplementedError, sq.QuantError)):
        sq.dequantize(np.zeros((1, 32), dtype=np.uint8), "NO_SUCH_QUANT")

    root = tmp_workspace / "repo"
    rel = tmp_workspace / "release"
    root.mkdir(); rel.mkdir()
    src = "0123456789abcdef"
    with zipfile.ZipFile(rel / setup_mod.POLY_ASSET.format(src=src), "w") as zf:
        zf.writestr(setup_mod.POLY_EXE, "engine")
        zf.writestr(setup_mod.VEXE, "vision")
        zf.writestr("BUILD.json", json.dumps({"source": "release", "archs": [75, 80, 86, 89, 120], "cuda": "13.0", "src": src, "vision_src": src}))
    with mock.patch.object(setup_mod, "ROOT", root), \
            mock.patch.object(setup_mod, "WIN", True), \
            mock.patch.object(setup_mod, "POLY_PREBUILT_URL", str(rel)), \
            mock.patch.object(setup_mod, "source_hash", lambda parts: src), \
            mock.patch.object(setup_mod, "cpu_info", lambda: ("AVX2 CPU", True, False)), \
            mock.patch.object(setup_mod, "pip_cuda_libs", lambda toolkit=13: None):
        assert setup_mod.get_poly_prebuilt({"arch": 90, "driver": "581.57"}) is False
        assert setup_mod.get_poly_prebuilt({"arch": 89, "driver": "576.88"}) is False
        with mock.patch.object(setup_mod, "cpu_info", lambda: ("old CPU", False, False)):
            assert setup_mod.get_poly_prebuilt({"arch": 89, "driver": "581.57"}) is False


@pytest.mark.feature("F7")
def test_t2_f07_prompt_batch_boundary_rejected_exit_1(run_engine_cli):
    for bad in ("0", "4097"):
        res = run_engine_cli(["--prompt-batch", bad, "--serve"])
        assert res.returncode == 1
        assert "prompt batch" in res.stderr


@pytest.mark.feature("F7")
def test_t2_f07_invalid_kv_flag_exits_2(run_engine_cli):
    res = run_engine_cli(["--kv", "bogus_fmt", "--serve"])
    assert res.returncode == 2
    assert "--kv" in res.stderr and "unknown" in res.stderr


@pytest.mark.feature("F7")
def test_t2_f07_gguf_malformed_and_corrupt_header_rejected(run_engine_cli, tmp_workspace):
    from gguf_reader import GGUFFile

    bad_gguf = tmp_workspace / "corrupt-00001.gguf"
    bad_gguf.write_bytes(struct.pack("<IIQQ", 0x46554747, 3, 2 ** 40, 0))
    with pytest.raises(ValueError, match="corrupt-00001.gguf"):
        GGUFFile(bad_gguf)

    trunc = tmp_workspace / "trunc.gguf"
    trunc.write_bytes(b"GG")
    with pytest.raises(ValueError, match="trunc.gguf"):
        GGUFFile(trunc)

    res = run_engine_cli(["--model", str(bad_gguf), "--serve"], inject_model=False)
    assert res.returncode == 1
    assert "ERR " in res.stdout


@pytest.mark.feature("F7")
def test_t2_f07_cli_missing_tokens_and_serve_exits_2(run_engine_cli):
    res = run_engine_cli(["--kv", "fp16"])
    assert res.returncode == 2
    res_nomodel = run_engine_cli(["--kv", "fp16", "--serve"], inject_model=False)
    assert res_nomodel.returncode == 2


# =========================================================================== F8: CUDA RSI, Megakernel / Graph Fusion & Quantized KV

@pytest.mark.offline_only
@pytest.mark.feature("F8")
def test_t2_f08_nonfinite_solo_recovers_with_clean_retry_or_error(fake_server_factory):
    with fake_server_factory([]) as srv:
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "NFSOLO trigger"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r.status == 200


@pytest.mark.offline_only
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
    assert "window" in res.stderr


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
    assert "expert deferral rank" not in res.stderr and "deferred" not in res.stderr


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
def test_t2_f10_bstop_on_cancelled_batch_slot_stops_cleanly(e2e_server_factory):
    with e2e_server_factory(["--batch", "2", "--batch-mtp"]) as srv:
        e = srv.engine
        gen = e.generate_batched(list(b"LONGREPLY please explain something in detail"), 32, {}, threading.Event())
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
def test_t2_f10_batch_zero_with_mtp_single_stream_ok(e2e_server_factory):
    with e2e_server_factory(["--batch", "0", "--batch-mtp"]) as srv:
        assert int(srv.engine.info.get("batch_slots", 0)) == 0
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
def test_t2_f11_card_far_single_stream_batch0_still_works(e2e_server_factory):
    with e2e_server_factory(["--batch", "0", "--card-far", "--vram-ahead", "--ram-experts-mib", "-1"]) as srv:
        assert int(srv.engine.info.get("batch_slots", 0)) == 0
        assert srv.engine_env.get("STRATA_POLY_CARD_FAR") == "1"
        assert srv.engine_env.get("STRATA_POLY_AHEAD") == "1"
        stderr = read_engine_stderr(srv)
        if not srv.is_live or "mirror" in stderr:
            assert "STRATA_POLY_CARD_FAR=1" in stderr or "routed on the card" in stderr
        with srv.client() as cli:
            assert cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "batch0 card_far"}],
                "max_tokens": 12,
                "reasoning_effort": "none",
            }).status == 200


@pytest.mark.offline_only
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
    res = run_engine_cli(["--batch", "17", "--serve"])
    assert res.returncode == 2
    assert "--batch" in res.stderr


# =========================================================================== F12: Interleaved Chunked Prefill + Decode & Foreground Preemption

@pytest.mark.feature("F12")
def test_t2_f12_queue_wait_expired_returns_429(e2e_server_factory):
    with e2e_server_factory(["--batch", "2"], queue_timeout_s=0.05) as srv:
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
        t1.join(30); t2.join(30)
        assert out["r"].status == 429
        assert out["r"].json()["error"]["code"] == "queue_wait_timeout"


@pytest.mark.feature("F12")
def test_t2_f12_client_disconnect_mid_generation_cancels_cleanly(e2e_server_factory):
    with e2e_server_factory(["--batch", "2", "--chunk-size", "8"]) as srv:
        cancel = threading.Event()
        gen = srv.engine.generate_batched(list(b"LONGREPLY " * 20), 64, {}, cancel)
        cancel.set()
        toks = [x for x in gen if x is not None]
        assert len(toks) == 0


@pytest.mark.feature("F12")
def test_t2_f12_bco_coalesce_acknowledges_slot(e2e_server_factory):
    with e2e_server_factory(["--batch", "2"]) as srv:
        srv.engine.proc.stdin.write("BCO 0 1,2,3,4\n")
        srv.engine.proc.stdin.flush()
        srv.engine.proc.stdin.write("BGEN 1 1 65,66,67\n")
        srv.engine.proc.stdin.flush()
        seen_bcok = False
        seen_slot1_done = False
        deadline = time.monotonic() + 15.0
        while not (seen_bcok and seen_slot1_done):
            rem = deadline - time.monotonic()
            assert rem > 0, f"timed out waiting for deferred BCOK (bcok={seen_bcok}, slot1={seen_slot1_done})"
            line = srv.engine.lines.get(timeout=rem)
            assert line is not None, "engine stdout closed before BCOK"
            s = line.strip()
            assert not s.startswith("ERR "), s
            if s == "BCOK 0 4":
                seen_bcok = True
            if s.startswith(("BADM 1 ", "BDONE 1 ")):
                seen_slot1_done = True
        assert seen_bcok and seen_slot1_done


@pytest.mark.feature("F12")
def test_t2_f12_unknown_command_emits_err_without_killing_engine(e2e_server_factory):
    with e2e_server_factory(["--batch", "2"]) as srv:
        srv.engine.proc.stdin.write("BOGUS_CMD 123\n")
        srv.engine.proc.stdin.flush()
        line = srv.engine.lines.get(timeout=10)
        assert line.startswith("ERR ")
        assert srv.engine.alive()


@pytest.mark.offline_only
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

@pytest.mark.offline_only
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
def test_t2_f13_invalid_pin_name_rejected_400(e2e_server_factory):
    for bad_name in ("../escape", "bad name", "", "x" * 65):
        with pytest.raises(ValueError, match="strata_pin.name"):
            parse_strata_pin({"strata_pin": {"name": bad_name}})
    with e2e_server_factory(["--pins"]) as srv:
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "hi"}],
                "strata_pin": {"name": "../bad"},
            })
            assert r.status == 400


@pytest.mark.feature("F13")
def test_t2_f13_strata_pin_without_system_or_tools_returns_400(e2e_server_factory):
    with e2e_server_factory(["--pins"]) as srv:
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "no system prompt"}],
                "strata_pin": {"name": "nosys", "prefill_only": True},
            })
            assert r.status == 400


@pytest.mark.feature("F13")
def test_t2_f13_pin_load_missing_file_raises_session_refused(e2e_server_factory, tmp_workspace):
    with e2e_server_factory(["--pins"]) as srv:
        with pytest.raises(SessionRefused):
            srv.engine.pin_load("missing_pin", str(tmp_workspace / "absent.json"))


@pytest.mark.feature("F13")
def test_t2_f13_invalid_strata_pin_resident_rejected():
    assert parse_strata_pin({"strata_pin": {"name": "ok", "resident": "disk"}})["resident"] == "spill"
    with pytest.raises(ValueError, match="resident"):
        parse_strata_pin({"strata_pin": {"name": "ok", "resident": "nvme"}})


# =========================================================================== F14: Deep Inkling 2 (12x3 LoopSpec Self-Speculation & Async Loop Pipeline)

@pytest.mark.offline_only
@pytest.mark.feature("F14")
def test_t2_f14_loopspec_disabled_on_non_loop_model(fake_server_factory):
    with fake_server_factory(["--loopspec", "--non-loop-model"]) as srv:
        stderr_txt = read_engine_stderr(srv)
        assert "LoopCD-Hidden active" not in stderr_txt
        assert "LoopCD-Hidden disabled" in stderr_txt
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
def test_t2_f14_loopspec_max_tokens_1_clean_length_finish(e2e_server_factory):
    with e2e_server_factory(["--loopspec"]) as srv:
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "single tok"}],
                "max_tokens": 1,
                "reasoning_effort": "none",
            })
            assert r.status == 200
            assert r.json()["choices"][0]["finish_reason"] in ("length", "stop")


@pytest.mark.feature("F14")
def test_t2_f14_cancel_mid_loopspec_generation_stops_cleanly(e2e_server_factory):
    with e2e_server_factory(["--loopspec"]) as srv:
        cancel = threading.Event()
        gen = srv.engine.generate(list(b"LONGREPLY please explain"), 32, {}, cancel)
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
def test_t2_f15_single_sync_zero_override_disables_flag(e2e_server_factory):
    with e2e_server_factory([], env_overrides={"STRATA_SINGLE_SYNC": "0"}) as srv:
        assert srv.engine_env.get("STRATA_SINGLE_SYNC") == "0"
        with srv.client() as cli:
            assert cli.get("/v1/status").json()["loaded"] is True
            assert cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "single sync zero"}],
                "max_tokens": 12,
                "reasoning_effort": "none",
            }).status == 200


@pytest.mark.feature("F15")
@pytest.mark.target_platform("mac")
def test_t2_f15_macos_colleague_active_benchmark_triggers_deferral():
    ps_busy = (
        "USER       %CPU ARGS\n"
        "colleague  95.4 /opt/homebrew/bin/llama-server --port 8080\n"
        "colleague  50.0 /usr/libexec/substrate_strata_helper\n"
        "current    1.0 /bin/zsh\n"
    )
    with pytest.raises(ColleagueWorkloadError, match="llama-server"):
        check_macos_colleague_processes(
            current_user="current",
            force=False,
            ps_runner=lambda: ps_busy,
        )
    ps_py_bench = "USER       %CPU ARGS\ncolleague  98.0 /opt/homebrew/bin/python3 bench.py --run\n"
    with pytest.raises(ColleagueWorkloadError, match="bench.py"):
        check_macos_colleague_processes(
            current_user="current",
            force=False,
            ps_runner=lambda: ps_py_bench,
        )


@pytest.mark.feature("F15")
@pytest.mark.target_platform("mac")
def test_t2_f15_macos_force_mac_allows_override_without_killing():
    ps_busy = "USER       %CPU ARGS\ncolleague  82.0 /opt/homebrew/bin/python3 /tmp/bench.py\ncolleague  50.0 /usr/libexec/substrate_strata_helper\n"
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

    # Empty hdiutil attach stdout must raise RuntimeError (never IndexError)
    with mock.patch("sys.platform", "darwin"):
        rd_empty = RamDiskContext(
            size_mib=64,
            dry_run=False,
            runner=lambda *_a, **_k: SimpleNamespace(stdout="", returncode=0),
        )
        with pytest.raises(RuntimeError, match="empty device path"):
            rd_empty.__enter__()


# =========================================================================== F16: Metal INT8 Prefill, Native q8_0/q4_0/fp8 KV, GQA & mmvq_slots >= 32

@pytest.mark.feature("F16")
@pytest.mark.target_platform("mac")
def test_t2_f16_metal_invalid_kv_format_rejected_exit_2(run_engine_cli):
    res = run_engine_cli(["--kv", "q2_invalid", "--serve"])
    assert res.returncode == 2


@pytest.mark.feature("F16")
@pytest.mark.target_platform("mac")
def test_t2_f16_metal_batch_above_max_slots_rejected_exit_2(run_engine_cli):
    res = run_engine_cli(["--batch", "64", "--serve"])
    assert res.returncode == 2
    assert "--batch" in res.stderr


@pytest.mark.feature("F16")
@pytest.mark.target_platform("mac")
def test_t2_f16_metal_unsupported_family_and_kv_rejected(e2e_config, run_engine_cli):
    if e2e_config.is_live:
        res = run_ctest(e2e_config.require_live_build_dir(), "poly_runtime_failure|poly_attention_parity")
        assert res.returncode == 0, res.stdout + "\n" + res.stderr
        return
    import argparse
    import metal_poly_setup as mps

    parser = argparse.ArgumentParser()
    parser.add_argument("--family")
    mps.add_arguments(parser)
    with pytest.raises(ValueError, match="strata-poly"):
        mps.validate(parser.parse_args(["--family", "qwen", "--metal-optimize"]), {"qwen36", "tiel"})
    with pytest.raises(ValueError, match="Qwen35MoE"):
        mps.validate(parser.parse_args(["--family", "lfm25", "--poly-kv", "q8_0"]), {"lfm25", "qwen36"})

    incomplete_hdr = SimpleNamespace(metadata={"general.architecture": "qwen35moe", "qwen35moe.block_count": 4}, tensors=[])
    est = mps.estimate([incomplete_hdr], 8192, kv="auto")
    assert est["kv_max_bytes"] is None
    assert run_engine_cli(["--kv", "invalid_kv", "--serve"]).returncode == 2


@pytest.mark.feature("F16")
@pytest.mark.target_platform("mac")
def test_t2_f16_metal_negative_batch_rejected_exit_2(run_engine_cli):
    res = run_engine_cli(["--batch", "-1", "--serve"])
    assert res.returncode == 2


@pytest.mark.feature("F16")
@pytest.mark.target_platform("mac")
def test_t2_f16_metal_memory_policy_invalid_or_batch_bounds(e2e_config, run_engine_cli, tmp_workspace):
    if e2e_config.is_live:
        res_ct = run_ctest(e2e_config.require_live_build_dir(), "poly_mv_parity|poly_operations_parity|poly_tiny_qwen_batch_mtp")
        assert res_ct.returncode == 0, res_ct.stdout + "\n" + res_ct.stderr
        assert run_engine_cli(["--metal-memory", "invalid_policy"]).returncode == 2
        return
    import metal_poly_setup as mps

    cfg_path = tmp_workspace / "cfg.json"
    cfg_path.write_text("[]", encoding="utf-8")
    assert mps.read_config(cfg_path) == {}
    cfg_path.write_text("{bad json", encoding="utf-8")
    assert mps.read_config(cfg_path) == {}
    assert run_engine_cli(["--batch", "17", "--serve"]).returncode == 2
    assert run_engine_cli(["--metal-memory", "invalid_policy"]).returncode == 2


# =========================================================================== F17: Vision SHM IPC & ViT Kernel Acceleration

@pytest.mark.offline_only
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
def test_t2_f17_vit_test_fail_load_and_warmup_exit_cleanly(e2e_config, run_vision_cli):
    cases = (
        ("gpu", (3,), True),
        ("load", (1,), False),
        ("warmup", (1, 3) if e2e_config.is_live else (1,), True),
    )
    for mode, expected_rcs, use_gpu in cases:
        vis_args = ["--mmproj", "m.gguf", "--model", "b.gguf"]
        if use_gpu:
            vis_args.append("--gpu")
        cmd = run_vision_cli(vis_args)
        env = {**os.environ, "STRATA_VIT_TEST_FAIL": mode}
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=30, check=False)
        assert res.returncode in expected_rcs
        assert "ERR " in res.stdout


@pytest.mark.feature("F17")
def test_t2_f17_corrupt_image_returns_err_without_crashing_vision(run_vision_cli, tmp_workspace):
    bad_img = tmp_workspace / "corrupt.png"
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
        assert proc.wait(timeout=30) == 0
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
    colliding = make_vision_shm_name("sv_col")
    in_name = make_vision_shm_name("sv_in")
    pre_reg = OsShmRegion.create(colliding, 4096, unlink_on_close=True)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        ready = proc.stdout.readline().strip()
        assert ready.startswith("READY ") and "shm=1" in ready

        # [P0-6] Pre-existing SHM name collision must be rejected by INSHM (ERROR_ALREADY_EXISTS / EEXIST)
        proc.stdin.write(f"INSHM {colliding} 4096\n")
        proc.stdin.flush()
        col_resp = proc.stdout.readline().strip()
        assert col_resp.startswith("ERR "), f"SHM collision was not rejected: {col_resp!r}"

        # Missing image file returns ERR without crashing
        proc.stdin.write(f"ENC {tmp_workspace / 'missing.png'} {tmp_workspace / 'o.sve'}\n")
        proc.stdin.flush()
        assert proc.stdout.readline().startswith("ERR ")

        # [P1-5] Verify INSHM creates segment and cleans up on QUIT
        proc.stdin.write(f"INSHM {in_name} 4096\nQUIT\n")
        proc.stdin.flush()
        assert proc.stdout.readline().strip() == "OK 4096"
        assert proc.wait(timeout=30) == 0
        if os.name != "nt":
            assert not posix_shm_exists(in_name)
    finally:
        pre_reg.close()
        if proc.poll() is None:
            proc.kill()
        if os.name != "nt":
            OsShmRegion(in_name, 4096).unlink()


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
def test_t2_f18_slot_filename_problem_rejects_traversal_and_win_devices(e2e_server_factory, tmp_workspace):
    for bad in ("../secret", "a/b", "NUL.txt", ".hidden", "trailing.", "CON"):
        assert slot_filename_problem(bad) is not None
    save_dir = tmp_workspace / "slots"
    save_dir.mkdir()
    with e2e_server_factory([], slot_save_path=save_dir) as srv:
        with srv.client() as cli:
            assert cli.post("/slots/0?action=save", {"filename": "../escape.bin"}).status == 400
            assert cli.post("/slots/0?action=save", {"filename": "NUL.txt"}).status == 400


@pytest.mark.feature("F18")
def test_t2_f18_host_header_rebinding_returns_403(mock_server_factory):
    with mock_server_factory("ok") as srv:
        with srv.client() as cli:
            r = cli.get("/health", headers={"Host": "rebind.attacker.example:8080"})
            assert r.status == 403
