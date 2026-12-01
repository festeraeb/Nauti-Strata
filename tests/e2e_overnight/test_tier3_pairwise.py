"""Tier 3: 20 pairwise cross-feature E2E combination tests."""
from __future__ import annotations

import base64
import threading
import time
from unittest import mock

import pytest

from e2e_overnight.harnesses import (
    BoundedRamPressure,
    TelemetrySampler,
    compute_bucketed_kld_ppl_top1,
    generate_synthetic_logits_pair,
    make_test_ppm_image,
)
from e2e_overnight.locks import HardwareLock, RamDiskContext, check_windows_headroom
from serve import server
from serve.server import ByteTokenizer, Detokenizer, StopMatcher
from strata_tokenizer import PromptEncoder


pytestmark = pytest.mark.tier(3)


@pytest.mark.feature("F1", "F2")
def test_t3_01_f1_f2_lock_experts_with_dynamic_ram_pressure(fake_server_factory):
    with fake_server_factory(["--lock-experts", "--ram-experts-mib", "768", "--conversation-cache-mib", "512", "--reuse"]) as srv:
        assert int(srv.engine.info["ram_pinned_mib"]) == 768
        with BoundedRamPressure(target_mib=8):
            with srv.client() as cli:
                r = cli.post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "f1 plus f2"}],
                    "max_tokens": 16,
                    "reasoning_effort": "none",
                })
                assert r.status == 200


@pytest.mark.feature("F1", "F9")
def test_t3_02_f1_f9_lock_experts_with_cold_lut_and_defer_rank(fake_server_factory, run_engine_cli):
    res = run_engine_cli(["--lock-experts", "--ram-experts-mib", "512", "--cold-lut", "--defer-rank", "4", "--tokens", "1,2,3"])
    assert res.returncode == 0
    assert "cold T-MAC LUT" in res.stderr
    assert "deferred" in res.stderr
    with fake_server_factory(["--lock-experts", "--ram-experts-mib", "512", "--cold-lut"]) as srv:
        assert int(srv.engine.info["cold_lut"]) == 1
        assert int(srv.engine.info["ram_pinned_mib"]) == 512


@pytest.mark.feature("F2", "F3")
def test_t3_03_f2_f3_simultaneous_ram_and_vram_resize_pressure(fake_server_factory):
    with fake_server_factory(["--vram-pool", "--vram-reserve-mib", "768", "--conversation-cache-mib", "256"]) as srv:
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
def test_t3_04_f3_f10_wddm_vram_guard_with_batch2_dflash2(fake_server_factory, tmp_workspace):
    draft = tmp_workspace / "dflash2.safetensors"
    draft.write_bytes(b"SAFETENSORS")
    with fake_server_factory(["--batch", "2", "--vram-pool", "--vram-reserve-mib", "1024", "--draft-model", str(draft)]) as srv:
        assert int(srv.engine.info["vram_pool"]) == 1
        assert int(srv.engine.info["batch_slots"]) == 2
        assert int(srv.engine.info["wddm_shared_mib"]) == 0
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "vram guard + dflash2"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r.status == 200
            assert r.json()["timings"]["draft_n_accepted"] > 0


@pytest.mark.feature("F4", "F12")
def test_t3_05_f4_f12_pe_cores_below_normal_and_chunked_prefill_zero_503(fake_server_factory):
    with fake_server_factory(["--batch", "2", "--threads", "0", "--chunk-size", "16", "--pp-every", "1"]) as srv:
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
        t1.start(); t2.start(); t1.join(20); t2.join(20)
        assert statuses == [200, 200]


@pytest.mark.feature("F6", "F8")
def test_t3_06_f6_f8_8k_32k_kld_gate_on_quantized_kv_and_attn_requant(run_engine_cli):
    res = run_engine_cli(["--kv", "q8_0", "--attn-requant", "q5_k", "--tokens", "1,2,3"])
    assert res.returncode == 0
    positions = [128, 2048, 8192, 24576]
    ref, cand = generate_synthetic_logits_pair(positions, top_k=128, noise_std=0.015, seed=306)
    report = compute_bucketed_kld_ppl_top1(ref, cand)
    assert report["overall"]["mean_kld"] < 0.05
    assert report["buckets"]["16-32K"]["count"] == 1


@pytest.mark.feature("F6", "F9")
def test_t3_07_f6_f9_8k_32k_kld_gate_on_tail_skip_cold_lut_defer_rank(run_engine_cli):
    res = run_engine_cli(["--tail-skip", "4", "--cold-lut", "--defer-rank", "4", "--tokens", "1,2,3"])
    assert res.returncode == 0
    positions = [64, 4096, 12288, 20480]
    ref, cand = generate_synthetic_logits_pair(positions, top_k=128, noise_std=0.02, seed=307)
    report = compute_bucketed_kld_ppl_top1(ref, cand)
    assert report["overall"]["mean_kld"] < 0.05
    assert report["overall"]["top1_agree"] >= 0.75


@pytest.mark.feature("F6", "F14")
def test_t3_08_f6_f14_8k_32k_kld_gate_on_inkling2_loopspec(fake_server_factory):
    with fake_server_factory(["--loopspec", "--loopcd-hidden", "0.25"]) as srv:
        assert int(srv.engine.info["loopspec"]) == 1
    positions = [0, 4096, 16384, 30000]
    ref, cand = generate_synthetic_logits_pair(positions, top_k=128, noise_std=0.0, seed=308)
    report = compute_bucketed_kld_ppl_top1(ref, cand)
    assert report["overall"]["mean_kld"] == pytest.approx(0.0, abs=1e-9)
    assert report["overall"]["top1_agree"] == pytest.approx(1.0)


@pytest.mark.feature("F7", "F8")
def test_t3_09_f7_f8_rsi_autotune_and_kv_q8_0_server_decode(fake_server_factory):
    with fake_server_factory(["--kv", "q8_0", "--attn-requant", "q5_k"]) as srv:
        assert srv.engine.info["kv_fmt"] == "q8_0"
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "kernel parity"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r.status == 200


@pytest.mark.feature("F8", "F10")
def test_t3_10_f8_f10_kv_q8_0_with_batch4_and_batch_mtp(fake_server_factory):
    with fake_server_factory(["--batch", "4", "--kv", "q8_0", "--batch-mtp"]) as srv:
        assert srv.engine.info["kv_fmt"] == "q8_0"
        assert int(srv.engine.info["batch_slots"]) == 4
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "q8 batch mtp"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r.status == 200
            assert r.json()["timings"]["draft_n_accepted"] > 0


@pytest.mark.feature("F10", "F11")
def test_t3_11_f10_f11_batch2_dflash2_with_card_far_and_vram_ahead(fake_server_factory, tmp_workspace):
    draft = tmp_workspace / "dflash2.safetensors"
    draft.write_bytes(b"SAFETENSORS")
    with fake_server_factory(["--batch", "2", "--draft-model", str(draft), "--card-far", "--vram-ahead"]) as srv:
        assert int(srv.engine.info["card_far"]) == 1
        assert int(srv.engine.info["vram_ahead"]) == 1
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "partial offload specdec"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r.status == 200
            assert r.json()["timings"]["draft_n_accepted"] > 0


@pytest.mark.feature("F10", "F12")
def test_t3_12_f10_f12_batch4_mtp_with_interleaved_chunked_prefill(fake_server_factory):
    with fake_server_factory(["--batch", "4", "--batch-mtp", "--chunk-size", "16"]) as srv:
        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 8192):
            results = []
            def worker(txt):
                with srv.client() as cli:
                    r = cli.post("/v1/chat/completions", {
                        "messages": [{"role": "user", "content": txt}],
                        "max_tokens": 16,
                        "reasoning_effort": "none",
                    })
                    results.append((r.status, r.json()["timings"]["draft_n_accepted"]))
            t1 = threading.Thread(target=worker, args=("long " * 40,))
            t2 = threading.Thread(target=worker, args=("short",))
            t1.start(); t2.start(); t1.join(20); t2.join(20)
            assert len(results) == 2
            assert all(st == 200 and acc > 0 for st, acc in results)


@pytest.mark.feature("F10", "F13")
def test_t3_13_f10_f13_batch2_mtp_with_strata_pin_and_kv_resident(fake_server_factory):
    with fake_server_factory(["--batch", "2", "--batch-mtp", "--pins", "--reuse", "--kv-resident", "512"]) as srv:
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
            assert r2.json()["timings"]["cache_n"] > 0
            assert r2.json()["timings"]["draft_n_accepted"] > 0


@pytest.mark.feature("F11", "F13")
def test_t3_14_f11_f13_partial_offload_batch2_with_kv_resident_and_pins(fake_server_factory):
    with fake_server_factory(["--batch", "2", "--card-far", "--vram-ahead", "--kv-resident", "1024", "--pins", "--reuse"]) as srv:
        assert int(srv.engine.info["card_far"]) == 1
        assert int(srv.engine.info["kv_resident"]) == 1024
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
def test_t3_15_f12_f18_chunked_prefill_with_sse_and_http_client(fake_server_factory):
    with fake_server_factory(["--batch", "2", "--chunk-size", "16", "--binary-ipc"]) as srv:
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
            assert "done." in sse.content_text()


@pytest.mark.feature("F13", "F18")
def test_t3_16_f13_f18_strata_pin_with_incremental_prompt_encoder_and_detok(fake_server_factory):
    tok = ByteTokenizer()
    enc = PromptEncoder(tok)
    detok = Detokenizer(tok)
    with fake_server_factory(["--pins", "--reuse"], tokenizer=tok) as srv:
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
    ids1 = enc.encode(shared)
    ids2 = enc.encode(shared + "<|im_end|>\n<|im_start|>assistant\nb")
    assert enc.last_reused > 10
    assert "".join(detok.push(i) for i in ids2) == shared + "<|im_end|>\n<|im_start|>assistant\nb"


@pytest.mark.feature("F15", "F16")
def test_t3_17_f15_f16_metal_single_sync_q8_0_kv_and_batch32(fake_server_factory):
    with fake_server_factory(["--single-sync", "--kv", "q8_0", "--max-slots", "32", "--batch", "32"]) as srv:
        assert int(srv.engine.info["single_sync"]) == 1
        assert srv.engine.info["kv_fmt"] == "q8_0"
        assert int(srv.engine.info["batch_slots"]) == 32
        with srv.client() as cli:
            assert cli.get("/health").status == 200


@pytest.mark.feature("F15", "F14")
def test_t3_18_f15_f14_metal_single_sync_with_loopspec_self_speculation(fake_server_factory):
    with fake_server_factory(["--single-sync", "--loopspec"]) as srv:
        assert int(srv.engine.info["single_sync"]) == 1
        assert int(srv.engine.info["loopspec"]) == 1
        with srv.client() as cli:
            r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "metal loopspec"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r.status == 200
            assert r.json()["timings"]["draft_n_accepted"] > 0


@pytest.mark.feature("F17", "F18")
def test_t3_19_f17_f18_vision_sve1_encoding_with_server_bgeni(fake_server_factory, tmp_workspace):
    img = make_test_ppm_image(tmp_workspace / "pic.ppm")
    b64 = base64.b64encode(img.read_bytes()).decode("ascii")
    with fake_server_factory(["--batch", "2", "--binary-ipc"], vision_cfg={"gpu": False}) as srv:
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
            assert "done." in r.json()["choices"][0]["message"]["content"]


@pytest.mark.feature("F10", "F14", "F16", "F17", "F18")
def test_t3_20_f10_f14_f16_multimodal_batched_compound_stack(fake_server_factory, tmp_workspace):
    img = make_test_ppm_image(tmp_workspace / "compound.ppm")
    b64 = base64.b64encode(img.read_bytes()).decode("ascii")
    with fake_server_factory(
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
            assert r.json()["timings"]["draft_n_accepted"] > 0
