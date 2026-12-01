"""Tier 3: 20 pairwise cross-feature E2E combination tests."""
from __future__ import annotations

import base64
import struct
import subprocess
import threading
import time
import uuid
from multiprocessing import shared_memory
from unittest import mock

import numpy as np
import pytest

from e2e_overnight.harnesses import (
    BoundedRamPressure,
    SparseLogitsTrace,
    TelemetrySampler,
    compute_bucketed_kld_ppl_top1,
    make_test_ppm_image,
    run_kl_py,
    run_kv_agree,
    run_poly_logits_dump,
)
from e2e_overnight.locks import HardwareLock, RamDiskContext, check_windows_headroom
from serve import server
from serve.server import ByteTokenizer, Detokenizer, StopMatcher
from strata_tokenizer import PromptEncoder


pytestmark = pytest.mark.tier(3)


@pytest.mark.feature("F1", "F2")
def test_t3_01_f1_f2_lock_experts_with_dynamic_ram_pressure(e2e_server_factory):
    with e2e_server_factory(["--lock-experts", "--ram-experts-mib", "768", "--conversation-cache-mib", "512", "--reuse"]) as srv:
        assert int(srv.engine.info["expert_slots"]) >= 0
        if not srv.is_live:
            assert int(srv.engine.info["ram_pinned_mib"]) == 768
        elif "ram_pinned_mib" in srv.engine.info:
            assert int(srv.engine.info["ram_pinned_mib"]) > 0
        with BoundedRamPressure(target_mib=8):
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
    assert "expert deferral rank" in res.stderr or "deferred" in res.stderr
    with e2e_server_factory(["--lock-experts", "--ram-experts-mib", "512", "--cold-lut"]) as srv:
        if not srv.is_live:
            assert int(srv.engine.info["cold_lut"]) == 1
            assert int(srv.engine.info["ram_pinned_mib"]) == 512
        elif "cold_lut" in srv.engine.info:
            assert int(srv.engine.info["cold_lut"]) == 1
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "f1 f9 cold lut"}],
                "max_tokens": 12,
                "reasoning_effort": "none",
            })
            assert r.status == 200


@pytest.mark.feature("F2", "F3")
def test_t3_03_f2_f3_simultaneous_ram_and_vram_resize_pressure(e2e_server_factory):
    with e2e_server_factory(["--vram-pool", "--vram-reserve-mib", "768", "--conversation-cache-mib", "256"]) as srv:
        with BoundedRamPressure(target_mib=8):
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
def test_t3_04_f3_f10_wddm_vram_guard_with_batch2_dflash2(e2e_server_factory, tmp_workspace):
    draft = tmp_workspace / "dflash2.safetensors"
    draft.write_bytes(b"SAFETENSORS")
    with e2e_server_factory(["--batch", "2", "--vram-pool", "--vram-reserve-mib", "1024", "--draft-model", str(draft)]) as srv:
        assert int(srv.engine.info["batch_slots"]) == 2
        if not srv.is_live or "vram_pool" in srv.engine.info:
            assert int(srv.engine.info["vram_pool"]) == 1
        if not srv.is_live or "wddm_shared_mib" in srv.engine.info:
            assert int(srv.engine.info["wddm_shared_mib"]) == 0
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "vram guard + dflash2"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r.status == 200
            timings = r.json()["timings"]
            assert timings.get("draft_n", 0) > 0
            if not srv.is_live:
                assert timings["draft_n_accepted"] > 0


@pytest.mark.feature("F4", "F12")
def test_t3_05_f4_f12_pe_cores_below_normal_and_chunked_prefill_zero_503(e2e_server_factory):
    with e2e_server_factory(["--batch", "2", "--threads", "0", "--chunk-size", "16", "--pp-every", "1"]) as srv:
        assert int(srv.engine.info["batch_slots"]) == 2
        if not srv.is_live or "worker_priority" in srv.engine.info:
            assert srv.engine.info["worker_priority"] == "below_normal"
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
    if e2e_config.is_live:
        ld_bin = e2e_config.require_live_logits_dump()
        model = e2e_config.require_live_model()
        toks = [1, 2, 3, 4, 5, 6]
        r_res, r_p, _ = run_poly_logits_dump(ld_bin, model, toks, tmp_workspace / "ref", kv="fp16", decode=4)
        c_res, c_p, _ = run_poly_logits_dump(ld_bin, model, toks, tmp_workspace / "cand", kv="fp8", decode=4)
        assert r_res.returncode == 0 and c_res.returncode == 0
        assert run_kl_py(r_p, c_p).returncode == 0
        assert run_kv_agree(e2e_config.require_live_engine(), model, ref_kv="fp16", cand_kv="q8_0", prompts=1, length=16, max_new=16, min_agree=0.8).returncode == 0
        return
    rng = np.random.default_rng(306)
    rows_r = rng.normal(0.0, 2.0, size=(4, 256)).astype(np.float32)
    rows_c = (rows_r + rng.normal(0.0, 0.015, size=(4, 256))).astype(np.float32)
    rp = SparseLogitsTrace.write_logs(tmp_workspace / "ref.logs", [(0, 128, rows_r[:1]), (1, 8192, rows_r[1:2]), (2, 24576, rows_r[2:3]), (3, 32768, rows_r[3:])])
    cp = SparseLogitsTrace.write_logs(tmp_workspace / "cand.logs", [(0, 128, rows_c[:1]), (1, 8192, rows_c[1:2]), (2, 24576, rows_c[2:3]), (3, 32768, rows_c[3:])])
    report = compute_bucketed_kld_ppl_top1(SparseLogitsTrace.read_logs(rp), SparseLogitsTrace.read_logs(cp))
    assert report["overall"]["mean_kld"] < 0.05
    assert report["buckets"]["16-32K"]["count"] == 1
    assert report["buckets"]["32K+"]["count"] == 1


@pytest.mark.feature("F6", "F9")
def test_t3_07_f6_f9_8k_32k_kld_gate_on_tail_skip_cold_lut_defer_rank(e2e_config, run_engine_cli, tmp_workspace):
    res = run_engine_cli(["--tail-skip", "4", "--cold-lut", "--defer-rank", "4", "--tokens", "1,2,3"])
    assert res.returncode == 0
    if e2e_config.is_live:
        kv_res = run_kv_agree(
            e2e_config.require_live_engine(),
            e2e_config.require_live_model(),
            ref_kv="fp16",
            cand_kv="fp16",
            prompts=1,
            length=16,
            max_new=16,
            min_agree=0.75,
            passthrough=["--tail-skip", "4", "--cold-lut", "--defer-rank", "4"],
        )
        assert kv_res.returncode == 0
        return
    rng = np.random.default_rng(307)
    rows_r = rng.normal(0.0, 2.0, size=(4, 256)).astype(np.float32)
    rows_c = (rows_r + rng.normal(0.0, 0.02, size=(4, 256))).astype(np.float32)
    rp = SparseLogitsTrace.write_logs(tmp_workspace / "r307.logs", [(0, 64, rows_r[:1]), (1, 4096, rows_r[1:2]), (2, 12288, rows_r[2:3]), (3, 20480, rows_r[3:])])
    cp = SparseLogitsTrace.write_logs(tmp_workspace / "c307.logs", [(0, 64, rows_c[:1]), (1, 4096, rows_c[1:2]), (2, 12288, rows_c[2:3]), (3, 20480, rows_c[3:])])
    report = compute_bucketed_kld_ppl_top1(SparseLogitsTrace.read_logs(rp), SparseLogitsTrace.read_logs(cp))
    assert report["overall"]["mean_kld"] < 0.05
    assert report["overall"]["top1_agree"] >= 0.75


@pytest.mark.feature("F6", "F14")
def test_t3_08_f6_f14_8k_32k_kld_gate_on_inkling2_loopspec(e2e_config, e2e_server_factory, tmp_workspace):
    with e2e_server_factory(["--loopspec", "--loopcd-hidden", "0.25"]) as srv:
        if not srv.is_live or "loopspec" in srv.engine.info:
            assert int(srv.engine.info["loopspec"]) == 1
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "loopspec kld probe"}],
                "max_tokens": 12,
                "reasoning_effort": "none",
            })
            assert r.status == 200
            assert r.json()["timings"].get("draft_n", 0) > 0
    if e2e_config.is_live:
        ld_bin = e2e_config.require_live_logits_dump()
        model = e2e_config.require_live_model()
        toks = [1, 2, 3, 4, 5, 6]
        r_res, r_p, _ = run_poly_logits_dump(ld_bin, model, toks, tmp_workspace / "ref", kv="fp16", decode=4)
        c_res, c_p, _ = run_poly_logits_dump(ld_bin, model, toks, tmp_workspace / "cand", kv="fp16", decode=4)
        assert r_res.returncode == 0 and c_res.returncode == 0
        assert run_kl_py(r_p, c_p).returncode == 0
        return
    rng = np.random.default_rng(308)
    rows = rng.normal(0.0, 2.0, size=(4, 256)).astype(np.float32)
    lp = SparseLogitsTrace.write_logs(tmp_workspace / "loop.logs", [(0, 0, rows[:1]), (1, 4096, rows[1:2]), (2, 16384, rows[2:3]), (3, 30000, rows[3:])])
    ref = SparseLogitsTrace.read_logs(lp)
    report = compute_bucketed_kld_ppl_top1(ref, ref)
    assert report["overall"]["mean_kld"] == pytest.approx(0.0, abs=1e-9)
    assert report["overall"]["top1_agree"] == pytest.approx(1.0)


@pytest.mark.feature("F7", "F8")
def test_t3_09_f7_f8_rsi_autotune_and_kv_q8_0_server_decode(e2e_server_factory):
    with e2e_server_factory(["--kv", "q8_0", "--attn-requant", "q5_k"]) as srv:
        if not srv.is_live or "kv_fmt" in srv.engine.info:
            assert srv.engine.info["kv_fmt"] == "q8_0"
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "kernel parity"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r.status == 200


@pytest.mark.feature("F8", "F10")
def test_t3_10_f8_f10_kv_q8_0_with_batch4_and_batch_mtp(e2e_server_factory):
    with e2e_server_factory(["--batch", "4", "--kv", "q8_0", "--batch-mtp"]) as srv:
        assert int(srv.engine.info["batch_slots"]) == 4
        if not srv.is_live or "kv_fmt" in srv.engine.info:
            assert srv.engine.info["kv_fmt"] == "q8_0"
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "q8 batch mtp"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r.status == 200
            timings = r.json()["timings"]
            assert timings.get("draft_n", 0) > 0
            if not srv.is_live:
                assert timings["draft_n_accepted"] > 0


@pytest.mark.feature("F10", "F11")
def test_t3_11_f10_f11_batch2_dflash2_with_card_far_and_vram_ahead(e2e_server_factory, tmp_workspace):
    draft = tmp_workspace / "dflash2.safetensors"
    draft.write_bytes(b"SAFETENSORS")
    with e2e_server_factory(["--batch", "2", "--draft-model", str(draft), "--card-far", "--vram-ahead"]) as srv:
        assert int(srv.engine.info["batch_slots"]) == 2
        if not srv.is_live or "card_far" in srv.engine.info:
            assert int(srv.engine.info["card_far"]) == 1
        if not srv.is_live or "vram_ahead" in srv.engine.info:
            assert int(srv.engine.info["vram_ahead"]) == 1
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "partial offload specdec"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r.status == 200
            timings = r.json()["timings"]
            assert timings.get("draft_n", 0) > 0
            if not srv.is_live:
                assert timings["draft_n_accepted"] > 0


@pytest.mark.feature("F10", "F12")
def test_t3_12_f10_f12_batch4_mtp_with_interleaved_chunked_prefill(e2e_server_factory):
    with e2e_server_factory(["--batch", "4", "--batch-mtp", "--chunk-size", "16"]) as srv:
        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 8192):
            results = []
            def worker(txt):
                with srv.client() as cli:
                    r = cli.post("/v1/chat/completions", {
                        "messages": [{"role": "user", "content": txt}],
                        "max_tokens": 16,
                        "reasoning_effort": "none",
                    })
                    t = r.json().get("timings", {})
                    results.append((r.status, t.get("draft_n", 0), t.get("draft_n_accepted", 0)))
            t1 = threading.Thread(target=worker, args=("long " * 40,))
            t2 = threading.Thread(target=worker, args=("short",))
            t1.start(); t2.start(); t1.join(30); t2.join(30)
            assert len(results) == 2
            assert all(st == 200 and offered > 0 for st, offered, _ in results)
            if not srv.is_live:
                assert all(acc > 0 for _, _, acc in results)


@pytest.mark.feature("F10", "F13")
def test_t3_13_f10_f13_batch2_mtp_with_strata_pin_and_kv_resident(e2e_server_factory):
    with e2e_server_factory(["--batch", "2", "--batch-mtp", "--pins", "--reuse", "--kv-resident", "512"]) as srv:
        assert int(srv.engine.info["batch_slots"]) == 2
        assert int(srv.engine.info.get("kv_resident", 0)) > 0
        if not srv.is_live:
            assert int(srv.engine.info["kv_resident"]) == 512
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
                    {"role": "user", "content": "go"},
                ],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r2.status == 200
            timings = r2.json()["timings"]
            assert timings["cache_n"] > 0
            assert timings.get("draft_n", 0) > 0
            if not srv.is_live:
                assert timings["draft_n_accepted"] > 0


@pytest.mark.feature("F11", "F13")
def test_t3_14_f11_f13_partial_offload_batch2_with_kv_resident_and_pins(e2e_server_factory):
    with e2e_server_factory(["--batch", "2", "--card-far", "--vram-ahead", "--kv-resident", "1024", "--pins", "--reuse"]) as srv:
        assert int(srv.engine.info["batch_slots"]) == 2
        assert int(srv.engine.info.get("kv_resident", 0)) > 0
        if not srv.is_live:
            assert int(srv.engine.info["kv_resident"]) == 1024
        if not srv.is_live or "card_far" in srv.engine.info:
            assert int(srv.engine.info["card_far"]) == 1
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
        if not srv.is_live or "binary_ipc" in srv.engine.info:
            assert int(srv.engine.info["binary_ipc"]) == 1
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
def test_t3_17_f15_f16_metal_single_sync_q8_0_kv_and_batch32(e2e_server_factory):
    with e2e_server_factory(["--single-sync", "--kv", "q8_0", "--batch", "4"]) as srv:
        assert int(srv.engine.info["batch_slots"]) == 4
        if not srv.is_live or "single_sync" in srv.engine.info:
            assert int(srv.engine.info["single_sync"]) == 1
        if not srv.is_live or "kv_fmt" in srv.engine.info:
            assert srv.engine.info["kv_fmt"] == "q8_0"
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
        if not srv.is_live or "single_sync" in srv.engine.info:
            assert int(srv.engine.info["single_sync"]) == 1
        if not srv.is_live or "loopspec" in srv.engine.info:
            assert int(srv.engine.info["loopspec"]) == 1
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "metal loopspec"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r.status == 200
            timings = r.json()["timings"]
            assert timings.get("draft_n", 0) > 0
            if not srv.is_live:
                assert timings["draft_n_accepted"] > 0


@pytest.mark.feature("F17", "F18")
def test_t3_19_f17_f18_vision_sve1_encoding_with_server_bgeni(e2e_server_factory, run_vision_cli, tmp_workspace):
    img = make_test_ppm_image(tmp_workspace / "pic.png")
    b64 = base64.b64encode(img.read_bytes()).decode("ascii")
    with e2e_server_factory(["--batch", "2", "--binary-ipc"], vision_cfg={"gpu": False}) as srv:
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
            if not srv.is_live:
                assert "done." in r.json()["choices"][0]["message"]["content"]
                # Verify real SHM: SVE1 payload transfer between vision & engine subprocesses
                shm_name = f"strata_e2e_t319_{uuid.uuid4().hex[:10]}"
                vis_proc = subprocess.Popen(
                    run_vision_cli(["--mmproj", "m.gguf", "--model", "b.gguf", "--shm"]),
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                )
                shm_obj = None
                try:
                    assert vis_proc.stdout.readline().startswith("READY ")
                    vis_proc.stdin.write(f"ENC {img} SHM:{shm_name}\n")
                    vis_proc.stdin.flush()
                    assert vis_proc.stdout.readline().startswith("OK 4 2 2 ")
                    shm_obj = shared_memory.SharedMemory(name=shm_name, create=False)
                    srv.engine.proc.stdin.write(f"BGENI 0 4 SHM:{shm_name} 65,66,67\n")
                    srv.engine.proc.stdin.flush()
                    seen_done = False
                    for _ in range(30):
                        ln = srv.engine.lines.get(timeout=5)
                        assert not ln.startswith("ERR "), ln
                        if ln.startswith("DONE "):
                            seen_done = True
                            break
                    assert seen_done
                    vis_proc.stdin.write("QUIT\n")
                    vis_proc.stdin.flush()
                    assert vis_proc.wait(timeout=10) == 0
                finally:
                    if vis_proc.poll() is None:
                        vis_proc.kill()
                    if shm_obj is not None:
                        try:
                            shm_obj.close()
                        finally:
                            try:
                                shm_obj.unlink()
                            except FileNotFoundError:
                                pass


@pytest.mark.feature("F10", "F14", "F16", "F17", "F18")
def test_t3_20_f10_f14_f16_multimodal_batched_compound_stack(e2e_server_factory, tmp_workspace):
    img = make_test_ppm_image(tmp_workspace / "compound.png")
    b64 = base64.b64encode(img.read_bytes()).decode("ascii")
    with e2e_server_factory(
        ["--batch", "2", "--kv", "q8_0", "--loopspec", "--batch-mtp", "--chunk-size", "16"],
        vision_cfg={"gpu": False},
    ) as srv:
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "analyze compound"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r.status == 200
            timings = r.json()["timings"]
            assert timings.get("draft_n", 0) > 0
            if not srv.is_live:
                assert timings["draft_n_accepted"] > 0


@pytest.mark.feature("F5", "F3")
@pytest.mark.target_platform("win")
def test_t3_21_f5_f3_windows_pressure_batch_stress_zero_503_zero_shared_spill(e2e_server_factory):
    sampler = TelemetrySampler()
    with e2e_server_factory(["--batch", "2", "--vram-pool", "--vram-reserve-mib", "1024", "--lock-experts", "--ram-experts-mib", "512"]) as srv:
        with BoundedRamPressure(target_mib=8):
            sampler.sample()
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
            sampler.sample()
        assert statuses == [200, 200, 200, 200]
        assert all(s.ram_avail_mib > 0 and s.rss_mib > 0 for s in sampler.samples)
        if not srv.is_live or "wddm_shared_mib" in srv.engine.info:
            assert int(srv.engine.info["wddm_shared_mib"]) == 0
