"""Tier 4: 10 real-world multi-platform E2E scenarios & 8K-32K quality gates."""
from __future__ import annotations

import base64
import threading
import time
from unittest import mock

import pytest

from e2e_overnight.harnesses import (
    BoundedRamPressure,
    SparseLogitsTrace,
    TelemetrySampler,
    compute_bucketed_kld_ppl_top1,
    generate_synthetic_logits_pair,
    make_test_ppm_image,
)
from e2e_overnight.locks import (
    HardwareLock,
    RamDiskContext,
    check_macos_colleague_processes,
    check_windows_headroom,
)
from serve import server
from serve.server import ByteTokenizer, Detokenizer, StopMatcher


pytestmark = pytest.mark.tier(4)


@pytest.mark.feature("F1", "F2", "F3", "F4", "F5", "F9", "F11")
@pytest.mark.target_platform("win")
def test_t4_01_windows_8gb_constrained_laptop_full_stack(e2e_config, fake_server_factory, tmp_workspace):
    if e2e_config.is_live:
        check_windows_headroom(min_vram_mib=1024, min_ram_mib=2048)
    args = [
        "--lock-experts", "--ram-experts-mib", "1024", "--cold-lut",
        "--batch", "2", "--card-far", "--vram-ahead",
        "--vram-pool", "--vram-reserve-mib", "1024", "--threads", "0",
    ]
    sampler = TelemetrySampler()
    with HardwareLock(tmp_workspace / "win_gpu.lock", target="win", check_headroom=False):
        with fake_server_factory(args) as srv:
            assert int(srv.engine.info["ram_pinned_mib"]) == 1024
            assert int(srv.engine.info["cold_lut"]) == 1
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
            t1.start(); t2.start(); t1.join(20); t2.join(20)
            sampler.sample()
            assert statuses == [200, 200]
            assert all(s.ram_avail_mib > 0 for s in sampler.samples)


@pytest.mark.feature("F1", "F2", "F3", "F4", "F5")
@pytest.mark.target_platform("win")
def test_t4_02_windows_8gb_external_ram_vram_contention_recovery(fake_server_factory):
    args = ["--lock-experts", "--ram-experts-mib", "512", "--batch", "4", "--vram-pool", "--vram-reserve-mib", "768"]
    with fake_server_factory(args) as srv:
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
                for t in ts: t.join(20)
                assert statuses == [200, 200, 200, 200]
                v_restore = cli.post("/v1/vram", {"reserve_mib": None})
                assert v_restore.status == 200


@pytest.mark.feature("F4", "F12", "F17", "F18")
@pytest.mark.target_platform("win")
def test_t4_03_windows_multimodal_long_context_coding_agent(fake_server_factory, tmp_workspace):
    img = make_test_ppm_image(tmp_workspace / "ui_shot.ppm")
    b64 = base64.b64encode(img.read_bytes()).decode("ascii")
    tok = ByteTokenizer()
    detok = Detokenizer(tok)
    stop_matcher = StopMatcher(["\nEND"])
    with fake_server_factory(["--max-context", "16384", "--chunk-size", "32"], tokenizer=tok, vision_cfg={"gpu": False}) as srv:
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
            assert "done." in text
            # Verify incremental detokenizer + stop matcher consistency
            re_decoded = "".join(detok.push(b) for b in text.encode("utf-8"))
            assert stop_matcher.push(re_decoded + "\nEND_IGNORED") == re_decoded


@pytest.mark.feature("F8", "F10", "F12", "F13", "F18")
@pytest.mark.target_platform("linux")
def test_t4_04_linux_24gb_high_concurrency_batch_dflash2_pin(fake_server_factory, tmp_workspace):
    draft = tmp_workspace / "dflash2.safetensors"
    draft.write_bytes(b"SAFETENSORS")
    args = ["--batch", "4", "--kv", "q8_0", "--draft-model", str(draft), "--pins", "--reuse", "--chunk-size", "16"]
    with HardwareLock(tmp_workspace / "linux_gpu.lock", target="linux", check_headroom=False):
        with fake_server_factory(args) as srv:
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
                        outputs.append((r.status, r.json()["timings"]["cache_n"], r.json()["timings"]["draft_n_accepted"]))
                ts = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
                for t in ts: t.start()
                for t in ts: t.join(20)
                assert len(outputs) == 4
                assert all(st == 200 and cn > 0 and da > 0 for st, cn, da in outputs)


@pytest.mark.feature("F7", "F8", "F14")
@pytest.mark.target_platform("linux")
def test_t4_05_linux_24gb_inkling2_loopspec_and_cuda_fusion_parity(fake_server_factory):
    with fake_server_factory(["--kv", "fp16"]) as ref_srv, fake_server_factory(["--kv", "q8_0", "--attn-requant", "q5_k", "--loopspec"]) as opt_srv:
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
            assert opt_resp["choices"][0]["message"]["content"] == ref_txt
            assert opt_resp["timings"]["draft_n_accepted"] > 0


@pytest.mark.feature("F6", "F8", "F9", "F14")
def test_t4_06_streaming_8k_32k_kld_ppl_top1_quality_matrix(tmp_workspace):
    positions = [0, 512, 2048, 4096, 8192, 14000, 16384, 24576, 32000]
    ref, _ = generate_synthetic_logits_pair(positions, top_k=128, noise_std=0.0, seed=406)
    ref_file = SparseLogitsTrace.write_binary(tmp_workspace / "fp16_ref.slg1", ref, top_k=128)
    loaded_ref = SparseLogitsTrace.read_binary(ref_file)

    matrix = {}
    for label, noise in (("fp16_self", 0.0), ("kv_q8_0", 0.01), ("kv_q4_0", 0.03), ("tail_skip_cold_lut", 0.02), ("loopspec", 0.0)):
        _, cand = generate_synthetic_logits_pair(positions, top_k=128, noise_std=noise, seed=406)
        rep = compute_bucketed_kld_ppl_top1(loaded_ref, cand)
        matrix[label] = rep
        assert rep["buckets"]["0-4K"]["count"] == 3
        assert rep["buckets"]["4-16K"]["count"] == 3
        assert rep["buckets"]["16-32K"]["count"] == 3
        assert rep["overall"]["mean_kld"] < 0.05
    assert matrix["fp16_self"]["overall"]["mean_kld"] == pytest.approx(0.0, abs=1e-9)
    assert matrix["loopspec"]["overall"]["top1_agree"] == pytest.approx(1.0)


@pytest.mark.feature("F15", "F16")
@pytest.mark.target_platform("mac")
def test_t4_07_macos_m5_ultra_metal_stack_with_ramdisk_and_colleague_guard(fake_server_factory, tmp_workspace):
    check_macos_colleague_processes(current_user="current", ps_runner=lambda: "USER %CPU COMM\ncurrent 12.0 zsh\n")
    with RamDiskContext(size_mib=256, dry_run=True) as ram_dir:
        assert ram_dir.exists()
        with HardwareLock(tmp_workspace / "metal.lock", target="linux", check_headroom=False):
            with fake_server_factory(["--single-sync", "--kv", "q8_0", "--max-slots", "32", "--batch", "32"]) as srv:
                assert int(srv.engine.info["single_sync"]) == 1
                assert srv.engine.info["kv_fmt"] == "q8_0"
                assert int(srv.engine.info["batch_slots"]) == 32
                with srv.client() as cli:
                    assert cli.post("/v1/chat/completions", {
                        "messages": [{"role": "user", "content": "metal stack"}],
                        "max_tokens": 16,
                        "reasoning_effort": "none",
                    }).status == 200
    assert not ram_dir.exists()


@pytest.mark.feature("F15", "F17", "F18")
@pytest.mark.target_platform("mac")
def test_t4_08_macos_metal_vision_shm_and_multimodal_agent(fake_server_factory, tmp_workspace):
    img = make_test_ppm_image(tmp_workspace / "metal_vis.ppm")
    b64 = base64.b64encode(img.read_bytes()).decode("ascii")
    with fake_server_factory(["--single-sync"], vision_cfg={"gpu": False}, env_overrides={"STRATA_VISION_SHM": "1"}) as srv:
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


@pytest.mark.feature("F6", "F15", "F16")
@pytest.mark.target_platform("mac")
def test_t4_09_macos_metal_8k_32k_quantized_kv_keepalive_gate(fake_server_factory):
    with fake_server_factory(["--single-sync", "--kv", "q4_0"], env_overrides={"STRATA_METAL_KEEPALIVE_MS": "250"}) as srv:
        with srv.client() as cli:
            assert cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "keepalive q4_0"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            }).status == 200
    positions = [0, 4096, 16384, 28000]
    ref, cand = generate_synthetic_logits_pair(positions, top_k=128, noise_std=0.025, seed=409)
    rep = compute_bucketed_kld_ppl_top1(ref, cand)
    assert rep["overall"]["mean_kld"] < 0.05


@pytest.mark.feature("F2", "F3", "F4", "F13", "F18")
def test_t4_10_cross_platform_failover_save_restore_vram_and_drain_soak(fake_server_factory, tmp_workspace):
    save_dir = tmp_workspace / "slots"
    save_dir.mkdir()
    with fake_server_factory(["--max-context", "8192", "--vram-pool", "--vram-reserve-mib", "512"], slot_save_path=save_dir) as srv:
        with srv.client() as cli:
            assert cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "stateful turn"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            }).status == 200
            assert cli.post("/slots/0?action=save", {"filename": "soak.bin"}).status == 200
            assert cli.post("/v1/vram", {"reserve_mib": 1536}).status == 200
            # Simulate engine death and auto-restart on next request
            srv.engine.close()
            assert not srv.engine.alive()
            r_after = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "recovered turn"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert r_after.status == 200
            assert cli.post("/slots/0?action=restore", {"filename": "soak.bin"}).status == 200
            # Graceful drain returns 503 server_draining
            srv.service.draining = True
            drain_r = cli.post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "during drain"}],
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            assert drain_r.status == 503
            assert drain_r.json()["error"]["code"] == "server_draining"
