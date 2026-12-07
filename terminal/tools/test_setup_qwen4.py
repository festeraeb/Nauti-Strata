"""Tests for Qwen4-35B-A3B on strata-poly (--family qwen4, pinned Unsloth 2-shard GGUF & DFlash2 hashes,
strata-poly installer config, shard-2 PLE hardlink reuse, --inspect / --custom-gguf, and
strata_control.models.plan_import). No GPU or network needed.

    python -m pytest terminal/tools/test_setup_qwen4.py
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import struct
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import setup  # noqa: E402
import strata_inspect as SI  # noqa: E402
from strata_control import drafting, gguf_preflight, models as sc_models  # noqa: E402
from serve import server as S  # noqa: E402

HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")
GPU_NV = {"index": 0, "name": "RTX 4090", "vram_gb": 24.0, "arch": 89, "driver": "581.57", "count": 1}
GPU_AMD = {"index": 0, "name": "Radeon RX 9070 XT", "vram_gb": 16.0, "arch": "gfx1201", "archs": ["gfx1201"], "count": 1}


def quiet(fn, *args, **kw):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        return fn(*args, **kw), out.getvalue()


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_synthetic_gguf(
    path: Path,
    *,
    arch: str = "qwen4exp",
    embd: int = 2048,
    blocks: int = 41,
    nextn: int = 1,
    experts: int = 256,
    pre: str = "qwen4",
    include_merges: bool = True,
    extra_tensors: tuple[str, ...] = (),
) -> None:
    """Write a minimal valid GGUF v3 file with bounded metadata + small F32/Q8_0 tensors for inspect & preflight tests."""
    kvs: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, _gguf_str(arch)),
        ("general.alignment", 4, struct.pack("<I", 32)),
        (f"{arch}.embedding_length", 4, struct.pack("<I", embd)),
        (f"{arch}.block_count", 4, struct.pack("<I", blocks)),
        (f"{arch}.expert_count", 4, struct.pack("<I", experts)),
        ("tokenizer.ggml.model", 8, _gguf_str("gpt2")),
        ("tokenizer.ggml.pre", 8, _gguf_str(pre)),
        ("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 2) + _gguf_str("a") + _gguf_str("b")),
    ]
    if nextn:
        kvs.append((f"{arch}.nextn_predict_layers", 4, struct.pack("<I", nextn)))
    if include_merges:
        kvs.append(("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, 1) + _gguf_str("a b")))

    last_blk = blocks - 1
    tensor_specs = [
        ("output_norm.weight", [embd], 0, embd * 4),
        ("blk.0.ffn_gate_exps.weight", [32, 1, 1], 8, 34),
        (f"blk.{last_blk}.ffn_gate_exps.weight", [32, 1, 1], 8, 34),
        *((name, [8], 0, 32) for name in extra_tensors),
    ]
    buf = bytearray()
    buf += b"GGUF" + struct.pack("<IQQ", 3, len(tensor_specs), len(kvs))
    for k, vtype, raw in kvs:
        buf += _gguf_str(k) + struct.pack("<I", vtype) + raw
    off = 0
    payload = bytearray()
    for name, dims, ttype, nbytes in tensor_specs:
        buf += _gguf_str(name) + struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", ttype, off)
        payload += b"\x00" * nbytes
        pad = (-nbytes) % 32
        payload += b"\x00" * pad
        off += nbytes + pad
    pad_hdr = (-len(buf)) % 32
    buf += b"\x00" * pad_hdr
    buf += payload
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))


class Qwen4CatalogAndPins(unittest.TestCase):
    def test_qwen4_is_isolated_from_pinned_tables_and_uses_strata_poly(self):
        self.assertNotIn("qwen4", setup.FAMILIES)
        self.assertNotIn("qwen4", setup.OWN_PATH_FAMILIES)
        self.assertIn("qwen4", setup.QWEN4_FAMILIES)
        self.assertEqual(setup.QWEN4_FAMILIES["qwen4"]["engine"], "poly")
        self.assertFalse(hasattr(setup, "ENGINE_Q4_LITE_DIR"))
        self.assertFalse(hasattr(setup, "get_q4_lite_prebuilt"))

    def test_revisions_and_all_file_pins_are_valid(self):
        fam = setup.QWEN4_FAMILIES["qwen4"]
        self.assertRegex(setup.HF_REVISIONS[setup.QWEN4_REPO], HEX40)
        self.assertRegex(setup.HF_REVISIONS[setup.QWEN4_DFLASH2_REPO], HEX40)
        self.assertIn(setup.QWEN4_REPO, setup.REPO_PINS)
        self.assertIn(setup.QWEN4_DFLASH2_REPO, setup.REPO_PINS)
        self.assertEqual(fam["arch"], "qwen4exp")
        self.assertEqual(fam["tag"], "qwen4-")

        for m in ("UD-IQ2_XS", "UD-Q2_K_XL", "UD-Q3_K_XL", "UD-IQ4_XS", "UD-Q4_K_XL", "UD-Q6_K_XL", "UD-Q8_K_XL"):
            self.assertIn(m, fam["models"])
            for i in (1, 2):
                fname = fam["file"].format(q=m, i=i)
                self.assertIn(fname, fam["sha256"])
                sz, sha = fam["sha256"][fname]
                self.assertGreater(sz, 10_000_000_000)
                self.assertRegex(sha, HEX64)
                url = fam["hf"].format(q=m) + fname
                self.assertEqual(setup.file_pin(url), (sz, sha))

        # Shared 11.52 GB IQ4_NL PLE shard across UD-IQ2_XS..UD-Q4_K_XL
        iq4_ple = {fam["sha256"][fam["file"].format(q=m, i=2)]
                   for m in ("UD-IQ2_XS", "UD-Q2_K_XL", "UD-Q3_K_XL", "UD-IQ4_XS", "UD-Q4_K_XL")}
        self.assertEqual(len(iq4_ple), 1)
        # Shared 21.76 GB Q8_0 PLE shard across UD-Q6_K_XL & UD-Q8_K_XL
        q8_ple = {fam["sha256"][fam["file"].format(q=m, i=2)] for m in ("UD-Q6_K_XL", "UD-Q8_K_XL")}
        self.assertEqual(len(q8_ple), 1)
        self.assertNotEqual(iq4_ple, q8_ple)

        # Vision mmproj, optional standalone MTP, and DFlash2 drafter pins (verified LF bytes for config.json)
        self.assertEqual(setup.file_pin(fam["mmproj_hf"] + fam["mmproj"])[0], 902822144)
        self.assertEqual(setup.file_pin(fam["mtp_hf"] + fam["mtp_file"])[0], 2006805984)
        self.assertEqual(
            setup.file_pin(fam["dflash2_hf"] + "config.json"),
            (2072, "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f"),
        )
        self.assertEqual(
            setup.file_pin(fam["dflash2_hf"] + "model.safetensors"),
            (790326352, "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"),
        )

    def test_recommended_size_by_ram(self):
        fam = setup.QWEN4_FAMILIES["qwen4"]
        self.assertEqual(setup.qwen4_recommended_size(fam, 16.0), "UD-IQ2_XS")
        self.assertEqual(setup.qwen4_recommended_size(fam, 20.0), "UD-Q2_K_XL")
        self.assertEqual(setup.qwen4_recommended_size(fam, 24.0), "UD-Q3_K_XL")
        self.assertEqual(setup.qwen4_recommended_size(fam, 32.0), "UD-Q4_K_XL")
        self.assertEqual(setup.qwen4_recommended_size(fam, 64.0), "UD-Q4_K_XL")

    def test_hf_revisions_integrity_and_docs_sync(self):
        """Offline integrity guard for HF_REVISIONS (#471): valid repo/40-hex pins, no known-404 SHAs,
        and docs/models/qwen4.md stays in sync with setup.HF_REVISIONS[QWEN4_REPO]."""
        repo_re = re.compile(r"^[^/\s]+/[^/\s]+$")
        dead_revs = {
            "742bc191ff171a5678cc369d5d82436612426e23",  # unsloth/Qwen4-35B-A3B-GGUF (#471)
            "0912d33141f77e10705345a6732bfd83f0252fdc",  # LiquidAI/LFM2.5-24B-A2B-GGUF (#471)
        }
        self.assertGreaterEqual(len(setup.HF_REVISIONS), 30)
        for repo, rev in setup.HF_REVISIONS.items():
            with self.subTest(repo=repo):
                self.assertRegex(repo, repo_re)
                self.assertRegex(rev, HEX40)
                self.assertNotIn(rev, dead_revs)

        self.assertEqual(
            setup.HF_REVISIONS["unsloth/Qwen4-35B-A3B-GGUF"],
            "85a51187d937d87d799be9a10fa30732ee31432c",
        )
        self.assertEqual(
            setup.HF_REVISIONS["LiquidAI/LFM2.5-24B-A2B-GGUF"],
            "d790f111166905bfb36a81e12a403701ac23a1ca",
        )

        # Every hf() URL across setup catalogs must point to a pinned repo in HF_REVISIONS (or an explicit REV_PINS commit)
        url_re = re.compile(r"^https?://[^/]+/(?P<repo>[^/]+/[^/]+)/resolve/(?P<rev>[0-9a-f]{40})/")
        rev_pin_keys = set(setup.REV_PINS)
        for catalog in (setup.FAMILIES, setup.OWN_PATH_FAMILIES, setup.HY4_FAMILIES, setup.QWEN4_FAMILIES):
            for fam_name, fam in catalog.items():
                urls = [fam[k] for k in ("hf", "mmproj_hf", "draft_hf", "template_hf", "mtp_hf", "dflash2_hf")
                        if isinstance(fam.get(k), str)]
                for m_cfg in (fam.get("models") or {}).values():
                    if isinstance(m_cfg, dict):
                        for k in ("hf", "mmproj_hf", "draft_hf"):
                            if isinstance(m_cfg.get(k), str):
                                urls.append(m_cfg[k])
                for u in urls:
                    m = url_re.match(u)
                    self.assertIsNotNone(m, f"{fam_name}: unpinned URL {u}")
                    repo, rev = m.group("repo"), m.group("rev")
                    self.assertIn(repo, setup.HF_REVISIONS)
                    if (repo, rev) not in rev_pin_keys:
                        self.assertEqual(rev, setup.HF_REVISIONS[repo], f"{fam_name}: stale rev in {u}")

        qwen4_doc = (ROOT.parent / "docs" / "models" / "qwen4.md").read_text(encoding="utf-8")
        self.assertIn(setup.HF_REVISIONS[setup.QWEN4_REPO], qwen4_doc)
        self.assertNotIn("742bc191ff171a5678cc369d5d82436612426e23", qwen4_doc)

    @unittest.skipUnless(
        os.environ.get("STRATA_LIVE_HF_CHECK") == "1",
        "offline by default; set STRATA_LIVE_HF_CHECK=1 to verify all HF_REVISIONS against Hugging Face",
    )
    def test_hf_revisions_live_api(self):
        for repo, rev in setup.HF_REVISIONS.items():
            url = f"https://huggingface.co/api/models/{repo}/revision/{rev}"
            req = urllib.request.Request(url, headers={"User-Agent": "polystrata-hf-pin-check"})
            with self.subTest(repo=repo, rev=rev):
                with urllib.request.urlopen(req, timeout=20) as resp:
                    self.assertEqual(resp.status, 200)
                    payload = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(payload.get("sha"), rev)


class Qwen4InspectCustomGgufAndPreflight(unittest.TestCase):
    def test_inspect_and_plan_import_identify_qwen4_on_strata_poly(self):
        with tempfile.TemporaryDirectory() as tmp:
            q4 = Path(tmp) / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
            fn = Path(tmp) / "Qwen3.8-Flash-Next-Q2_0-00001-of-00002.gguf"
            _write_synthetic_gguf(q4, embd=2048, blocks=41, nextn=1, experts=256, pre="qwen4")
            _write_synthetic_gguf(fn, embd=2560, blocks=48, nextn=0, experts=512, pre="qwen35")

            from quantscope import Source
            arch_q4, ts_q4 = SI.read_headers([Source(q4.name, q4.stat().st_size, path=str(q4))])
            fp_q4 = SI.fingerprint(arch_q4, ts_q4)
            self.assertEqual(fp_q4.get("shape"), "q4_lite")
            kind, sentence = SI.verdict(fp_q4, SI.load_fingerprints())
            self.assertEqual(kind, "family")
            self.assertIn("Qwen4-35B-A3B", sentence)
            self.assertIn("strata-poly", sentence)
            self.assertNotIn("strata-q4-lite", sentence)
            self.assertIn("--family qwen4", sentence)

            arch_fn, ts_fn = SI.read_headers([Source(fn.name, fn.stat().st_size, path=str(fn))])
            fp_fn = SI.fingerprint(arch_fn, ts_fn)
            self.assertNotIn("shape", fp_fn)

            # setup.resolve_custom_gguf resolves Qwen4-35B-A3B -> ("qwen4", "UD-Q4_K_XL", [q4])
            fam, model, shards = setup.resolve_custom_gguf(str(q4))
            self.assertEqual((fam, model, shards), ("qwen4", "UD-Q4_K_XL", [q4]))

            # gguf_preflight + models.plan_import recognize Qwen4 on strata-poly even with empty merges
            q4_no_merges = Path(tmp) / "Qwen4-35B-A3B-UD-IQ2_XS.gguf"
            _write_synthetic_gguf(q4_no_merges, embd=2048, blocks=41, nextn=1, experts=256, pre="qwen4", include_merges=False)
            self.assertEqual(gguf_preflight.qwen4_geometry(q4_no_merges), (2048, 41))
            plan = sc_models.plan_import(str(q4_no_merges))
            self.assertEqual(plan["issues"], [])
            self.assertEqual(plan["candidate_selection"]["family"], "qwen4")
            self.assertEqual(plan["candidate_selection"]["model"], "UD-IQ2_XS")
            self.assertEqual(plan["candidate_selection"]["engine"], "strata-poly")

    def test_qwen4_mtp_sidecar_scans_later_shards(self):
        """Multi-shard custom GGUF where blk.40.nextn.eh_proj.weight resides in a later shard (#481)."""
        with tempfile.TemporaryDirectory() as tmp:
            s1 = Path(tmp) / "Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf"
            s2 = Path(tmp) / "Qwen4-35B-A3B-Q4_K_M-00002-of-00002.gguf"
            _write_synthetic_gguf(s1, embd=2048, blocks=41, nextn=1, experts=256, pre="qwen4")
            _write_synthetic_gguf(
                s2, embd=2048, blocks=41, nextn=1, experts=256, pre="qwen4",
                extra_tensors=("blk.40.nextn.eh_proj.weight",),
            )
            has_own, sidecar = setup.qwen4_mtp_sidecar([s1, s2])
            self.assertTrue(has_own)
            self.assertIsNone(sidecar)


class InstallQwen4OnStrataPoly(unittest.TestCase):
    def _base_args(self, t: Path, **overrides) -> argparse.Namespace:
        defaults = dict(
            family="qwen4", model="UD-Q4_K_XL", check=False, yes=True, vision="gpu",
            models_dir=str(t / "models"), gguf_dir=None, context=65536, rope_scaling=None,
            rope_scale=None, kv=None, resident_budget_gib=None, low_ram="auto",
            vram_reserve_mib=None, host=None, api_key=None, browser=None, no_start=True,
            data_dir=str(t / "data"), gpu=None, build=False, drafter=None, mtp=None,
            no_draft=False, max_compatibility=False, _custom_gguf_shards=None, warm_start=None,
            vision_tokens=None, parallel=None, layer_split=None,
        )
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    def _run_install(self, t: Path, a: argparse.Namespace | None, *, gpu=None, hip: bool = False, verify=None):
        gpu = gpu or GPU_NV
        eng = t / setup.ENGINE_POLY_DIR
        eng.mkdir(parents=True, exist_ok=True)
        (eng / setup.POLY_EXE).write_text("strata-poly", encoding="utf-8")
        (eng / setup.VEXE).write_text("strata-vision", encoding="utf-8")
        (eng / "BUILD.json").write_text(json.dumps({
            "source": "release", "backend": "hip" if hip else "cuda", "archs": [89], "version": "0.1.66",
        }), encoding="utf-8")

        ran_cmds: list[list[str]] = []
        downloaded: list[tuple[str, Path]] = []

        def fake_download(url, dst, what=None):
            downloaded.append((url, dst))
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(b"stub")
            setup.mark(dst)

        def fake_run(cmd, **kw):
            ran_cmds.append([str(c) for c in cmd])
            if any("strata_tokenizer.py" in str(c) for c in cmd):
                out_dir = Path(cmd[cmd.index("--out") + 1])
                (out_dir / "tokenizer").mkdir(parents=True, exist_ok=True)
                (out_dir / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")

        with mock.patch.object(setup, "ROOT", t), \
                mock.patch.object(setup, "home", lambda: t), \
                mock.patch.object(setup, "free_gb", lambda p: 500.0), \
                mock.patch.object(setup, "pip_install", lambda *a, **k: None), \
                mock.patch.object(setup, "get_llama_cpp", lambda: None), \
                mock.patch.object(setup, "get_poly_prebuilt", lambda g: True), \
                mock.patch.object(setup, "get_poly_prebuilt_hip", lambda g: True), \
                mock.patch.object(setup, "build_engine_poly", lambda *a, **k: eng), \
                mock.patch.object(setup, "build_engine_poly_hip", lambda *a, **k: eng), \
                mock.patch.object(setup, "engine_lib_dirs", lambda e: []), \
                mock.patch.object(setup, "download", fake_download), \
                mock.patch.object(setup, "check_shards", lambda shards: None), \
                mock.patch.object(setup, "verify_sha256", verify or (lambda *a, **k: None)), \
                mock.patch.object(setup, "run", fake_run), \
                mock.patch.object(setup, "write_run_script", lambda tag, cfg, port, *_: t / f"run-{tag}.bat"):
            if a is None:
                rc, out = quiet(setup.main)
            else:
                rc, out = quiet(setup.install_qwen4, a, "qwen4", gpu, hip, 13, [], 64.0, t / "data", [], 8080, None)
        return rc, out, eng, ran_cmds, downloaded

    def test_custom_gguf_finds_shared_projector(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            folder = t / "UD-IQ2_XS"
            folder.mkdir()
            model = folder / "Qwen4-35B-A3B-UD-IQ2_XS.gguf"
            _write_synthetic_gguf(model, embd=2048, blocks=41, nextn=1, experts=256, pre="qwen4")
            projector = t / "mmproj-BF16.gguf"
            projector.write_bytes(b"stub")
            fam = setup.QWEN4_FAMILIES["qwen4"]
            gpu = dict(GPU_NV, arch="89")
            argv = ["setup.py", "--custom-gguf", str(folder), "--vision", "gpu", "--mtp", "off", "--yes", "--no-start"]
            # Exercise CLI detection and dispatch with no explicit family, size or GGUF directory.
            with mock.patch.object(sys, "argv", argv), mock.patch.object(sys, "platform", "linux"), \
                    mock.patch.dict(fam["sha256"], {projector.name: (4, "unused")}), \
                    mock.patch.multiple(setup, GPU_PICK=None, OLD_GPUS=False, move_over_old_layout=lambda: None,
                                        installed_configs=lambda: [], data_folder_for=lambda a: (t / "data", []),
                                        gpus=lambda: [gpu], amd_gpus=lambda: [], gpu_info=lambda i: gpu,
                                        cpu_info=lambda: ("Test CPU", True, False), ram_gb=lambda: 64.0,
                                        page_file_gb=lambda: None, pcie_link=lambda i: None):
                rc, out, _, _, downloads = self._run_install(t, None)
            self.assertEqual(rc, 0, out)
            cfg = json.loads((t / "strata-qwen4-qwen4-35b-a3b-ud-iq2_xs.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["vision"]["model"], str(model))
            self.assertEqual(cfg["vision"]["mmproj"], str(projector))
            self.assertEqual(downloads, [])

    def test_gguf_dir_finds_vision_projector_in_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            fam = setup.QWEN4_FAMILIES["qwen4"]
            folder = t / "UD-IQ2_XS"
            folder.mkdir()
            for i in range(1, fam["shards"] + 1):
                (folder / fam["file"].format(q=folder.name, i=i)).touch()
            projector = t / fam["mmproj"]
            projector.write_bytes(b"stub")
            a = self._base_args(t, model=folder.name, gguf_dir=str(folder), mtp="off")
            real_verify = setup.verify_sha256

            def verify(path, *args, **kwargs):
                if path == projector:
                    real_verify(path, *args, **kwargs)

            digest = hashlib.sha256(b"stub").hexdigest()
            with mock.patch.dict(fam["sha256"], {projector.name: (4, digest)}), mock.patch.object(setup, "ROOT", t):
                rc, _, _, _, downloads = self._run_install(t, a, verify=verify)
                self.assertFalse(projector.with_name(projector.name + ".done").exists())
                self.assertEqual(setup._kept_mark(projector).read_text(), "sha256 " + digest)
            self.assertEqual(rc, 0)
            cfg = json.loads((t / "strata-qwen4-ud-iq2_xs.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["vision"]["mmproj"], str(projector))
            self.assertFalse(any(dst.name == projector.name for _, dst in downloads))

    def test_install_qwen4_uses_strata_poly_tokenizer_and_no_iq_pack(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            a = self._base_args(t, drafter="dflash2", vision="gpu", kv="q8_0")
            rc, _out, eng, ran_cmds, _dl = self._run_install(t, a)
            self.assertEqual(rc, 0)

            # Uses strata_tokenizer.py directly, NEVER iq_pack.py
            self.assertTrue(any("strata_tokenizer.py" in " ".join(c) for c in ran_cmds))
            self.assertFalse(any("iq_pack.py" in " ".join(c) for c in ran_cmds))

            cfg_path = t / "strata-qwen4-ud-q4_k_xl.json"
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(cfg["exe"], str(eng / setup.POLY_EXE))
            self.assertEqual(cfg["arch"], "qwen4exp")
            self.assertNotIn("shape", cfg)
            self.assertEqual(cfg["model_name"], "qwen4-35b-a3b-ud-q4_k_xl")
            self.assertEqual(cfg["drafting"], "dflash2")
            self.assertEqual(drafting.normalize(cfg["drafting"]), "dflash2")
            self.assertIn("--model", cfg["args"])
            self.assertTrue(cfg["args"][cfg["args"].index("--model") + 1].endswith("00001-of-00002.gguf"))
            self.assertNotIn("--pack", cfg["args"])
            self.assertNotIn("--ple-gguf", cfg["args"])
            self.assertNotIn("--vision", cfg["args"])   # strata-poly has no --vision CLI flag
            self.assertIn("--draft-model", cfg["args"])
            self.assertTrue(cfg["args"][cfg["args"].index("--draft-model") + 1].endswith("model.safetensors"))
            # server.engine_args() must preserve strata-poly's --draft-model when cfg["drafting"] == "dflash2"
            resolved_args = S.engine_args(cfg, announce=False)
            self.assertIn("--draft-model", resolved_args)
            self.assertEqual(resolved_args[resolved_args.index("--draft-model") + 1],
                             cfg["args"][cfg["args"].index("--draft-model") + 1])
            self.assertEqual(cfg["args"][cfg["args"].index("--kv") + 1], "q8_0")
            self.assertEqual(cfg["vision"]["exe"], str(eng / setup.VEXE))
            self.assertTrue(cfg["vision"]["gpu"])

            # Roundtrip via choices_from_config
            ch = setup.choices_from_config(cfg_path)
            self.assertEqual((ch["family"], ch["model"], ch["context"], ch["kv"], ch["vision"]),
                             ("qwen4", "UD-Q4_K_XL", 65536, "q8_0", "gpu"))

    def test_mtp_off_passes_no_draft_and_shard2_hardlink_reuses_ple_across_tiers(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            # Pre-seed UD-IQ2_XS shard 2 (same 11.52 GB IQ4_NL PLE hash as UD-Q4_K_XL)
            other_dir = t / "models" / "qwen4-UD-IQ2_XS"
            other_dir.mkdir(parents=True)
            other_ple = other_dir / "Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf"
            other_ple.write_bytes(b"ple-table-data")
            setup.mark(other_ple)

            a = self._base_args(t, mtp="off", vision="no")
            rc, _out, _eng, _cmds, dl = self._run_install(t, a)
            self.assertEqual(rc, 0)
            cfg = json.loads((t / "strata-qwen4-ud-q4_k_xl.json").read_text(encoding="utf-8"))
            self.assertIn("--no-draft", cfg["args"])
            self.assertFalse(cfg.get("mtp", True))
            self.assertNotIn("vision", cfg)
            # Only shard 1 was downloaded; shard 2 was hardlinked from UD-IQ2_XS
            dl_names = [p.name for _url, p in dl]
            self.assertEqual(dl_names, ["Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"])
            s2 = t / "models" / "qwen4-UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
            self.assertIn(s2.parent.name, {p.name for p in (t / "models").iterdir()})
            self.assertEqual(s2.read_bytes(), b"ple-table-data")

    def _single_file_model(self, folder: Path, *sidecars: str, probe: bool = True) -> Path:
        """A single-file GGUF without the draft block (llama.cpp --no-mtp: 40 blocks, no nextn key) and MTP sidecars."""
        main = folder / "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"
        _write_synthetic_gguf(main, blocks=40, nextn=0)
        for name in sidecars:
            _write_synthetic_gguf(folder / name, blocks=41, nextn=1,
                                  extra_tensors=("blk.40.nextn.eh_proj.weight",) if probe else ())
        return main

    def test_mtp_sidecar_is_found_for_a_file_without_the_draft_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            # Unsloth's layout: the block is in the file (blk.40, nextn_predict_layers = 1): no sidecar is looked for
            own = t / "own" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
            _write_synthetic_gguf(own, blocks=41, nextn=1, extra_tensors=("blk.40.nextn.eh_proj.weight",))
            _write_synthetic_gguf(own.with_name("mtp-Qwen4-35B-A3B-Q8_0.gguf"), blocks=41, nextn=1,
                                  extra_tensors=("blk.40.nextn.eh_proj.weight",))
            self.assertEqual(setup.qwen4_mtp_sidecar([own]), (True, None))

            # the model's own quantization before Q8_0, Q8_0 before any other
            both = self._single_file_model(t / "both", "mtp-Qwen4-35B-A3B-Uncensored-BF16.gguf",
                                           "mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf",
                                           "mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf")
            self.assertEqual(setup.qwen4_mtp_sidecar([both]),
                             (False, both.with_name("mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf")))
            q8 = self._single_file_model(t / "q8", "mtp-Qwen4-35B-A3B-Uncensored-BF16.gguf",
                                         "mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf")
            self.assertEqual(setup.qwen4_mtp_sidecar([q8]),
                             (False, q8.with_name("mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf")))

            # a sidecar named after this model before another model's, whatever its quantization; another model's
            # is taken when it is the only one
            mixed = self._single_file_model(t / "mixed", "mtp-Qwen4-35B-A3B-Q4_K_M.gguf",
                                            "mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf")
            self.assertEqual(setup.qwen4_mtp_sidecar([mixed]),
                             (False, mixed.with_name("mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf")))
            other = self._single_file_model(t / "other", "mtp-Qwen4-35B-A3B-Q8_0.gguf")
            self.assertEqual(setup.qwen4_mtp_sidecar([other]),
                             (False, other.with_name("mtp-Qwen4-35B-A3B-Q8_0.gguf")))

            # no sidecar, or one without the block after the model's last: nothing to pass
            self.assertEqual(setup.qwen4_mtp_sidecar([self._single_file_model(t / "none")]), (False, None))
            bad = self._single_file_model(t / "bad", "mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf", probe=False)
            self.assertEqual(setup.qwen4_mtp_sidecar([bad]), (False, None))

    def test_custom_single_file_gguf_passes_its_mtp_sidecar_as_draft_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            main = self._single_file_model(t / "mine", "mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf")
            sidecar = main.with_name("mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf")
            fam = setup.QWEN4_FAMILIES["qwen4"]
            size = dict(fam["models"]["UD-Q4_K_XL"], about="your own file")
            with mock.patch.dict(fam["models"], {"Q4_K_M": size}):
                a = self._base_args(t, model="Q4_K_M", vision="no", _custom_gguf_shards=[main])
                rc, out, _eng, _cmds, dl = self._run_install(t, a)
                self.assertEqual(rc, 0)
                self.assertEqual(dl, [])                   # one's own files: nothing is downloaded
                self.assertIn("MTP sidecar mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf", out)
                cfg = json.loads((t / "strata-qwen4-qwen4-35b-a3b-uncensored-q4_k_m.json").read_text(encoding="utf-8"))
                args = cfg["args"]
                self.assertEqual(args[args.index("--model") + 1], str(main))
                self.assertEqual(args[args.index("--draft-model") + 1], str(sidecar))
                self.assertNotIn("--no-draft", args)
                self.assertNotIn("drafting", cfg)          # the model's own MTP, not DFlash2
                # the server keeps a .gguf draft block for strata-poly, with drafting unset and with "mtp" asked by name
                for asked in (cfg, {**cfg, "drafting": "mtp"}):
                    resolved = S.engine_args(asked, announce=False)
                    self.assertEqual(resolved[resolved.index("--draft-model") + 1], str(sidecar))

                # --mtp off: no sidecar is passed
                a = self._base_args(t, model="Q4_K_M", vision="no", mtp="off", _custom_gguf_shards=[main])
                rc, _out, _eng, _cmds, _dl = self._run_install(t, a)
                self.assertEqual(rc, 0)
                cfg = json.loads((t / "strata-qwen4-qwen4-35b-a3b-uncensored-q4_k_m.json").read_text(encoding="utf-8"))
                self.assertNotIn("--draft-model", cfg["args"])
                self.assertIn("--no-draft", cfg["args"])

        # without a sidecar the model is installed, with a warning, and runs without drafting (a folder of its own:
        # the config above keeps "mtp": false until --mtp on)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            alone = self._single_file_model(t / "alone")
            with mock.patch.dict(fam["models"], {"Q4_K_M": size}):
                a = self._base_args(t, model="Q4_K_M", vision="no", _custom_gguf_shards=[alone])
                rc, out, _eng, _cmds, _dl = self._run_install(t, a)
                self.assertEqual(rc, 0)
                self.assertIn("no draft block of its own", out)
                cfg = json.loads((t / "strata-qwen4-qwen4-35b-a3b-uncensored-q4_k_m.json").read_text(encoding="utf-8"))
                self.assertNotIn("--draft-model", cfg["args"])

    def test_choices_from_config_prefers_longest_tag_without_shadowing_feed_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            feed_cfg = t / "strata-qwen4-test-iq3_s.json"
            feed_cfg.write_text(json.dumps({"args": ["--max-context", "32768"], "port": 8080}), encoding="utf-8")
            fake_fam = {
                "title": "Feed Test", "tag": "qwen4-test-", "models": {"IQ3_S": {}},
            }
            with mock.patch.dict(setup.FAMILIES, {"qwen4-test": fake_fam}):
                ch = setup.choices_from_config(feed_cfg)
            self.assertEqual((ch["family"], ch["model"]), ("qwen4-test", "IQ3_S"))

    def test_macos_setup_mac_supports_qwen4_on_strata_poly(self):
        metal_dir = str(ROOT.parent / "engine" / "metal")
        if metal_dir not in sys.path:
            sys.path.insert(0, metal_dir)
        import setup_mac as M  # noqa: E402

        # qwen4 is formally exposed as a Metal strata-poly family in --list-models
        self.assertIn("qwen4", M.MAC_POLY_FAMILIES)
        self.assertEqual(M.model_catalog()["qwen4"]["metal_engine"], "strata-poly")
        with mock.patch.dict(os.environ, {"STRATA_FEED_MODELS": "0"}):
            rc_list, out_list = quiet(M.main, ["--list-models"])
        self.assertEqual(rc_list, 0)
        self.assertIn("qwen4: Qwen4-35B-A3B", out_list)
        self.assertIn("UD-IQ2_XS", out_list)
        self.assertIn("UD-Q4_K_XL", out_list)

        # Install on Metal with embedded MTP on by default, --mtp off -> --no-draft, and shard-2 PLE hardlink reuse
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models_dir = root / "models"
            other_dir = models_dir / "qwen4-UD-IQ2_XS"
            other_dir.mkdir(parents=True)
            other_ple = other_dir / "Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf"
            other_ple.write_bytes(b"ple-table-data")
            setup.mark(other_ple)

            downloaded: list[Path] = []

            def fake_download(url, dst, what=None):
                downloaded.append(dst)
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(b"shard1-stub")
                setup.mark(dst)

            def fake_run(cmd, **kw):
                if any("strata_tokenizer.py" in str(c) for c in cmd):
                    out_dir = Path(cmd[cmd.index("--out") + 1])
                    (out_dir / "tokenizer").mkdir(parents=True, exist_ok=True)
                    (out_dir / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")

            with mock.patch.dict(os.environ, {"STRATA_FEED_MODELS": "0"}), \
                    mock.patch.object(M, "ROOT", root), \
                    mock.patch.object(setup, "_CONTROL_HOME", root), \
                    mock.patch.object(setup, "feed_models_setup"), \
                    mock.patch.object(M, "mac_configs", return_value=[]), \
                    mock.patch.object(M, "mac_info", return_value={
                        "chip": "Apple M5 Ultra", "ram_gb": 256, "macos": "27.2.1",
                        "arm64": True, "clt": "/tools", "perf_cores": 24,
                    }), \
                    mock.patch.object(setup, "data_folder", return_value=(root, [])), \
                    mock.patch.object(setup, "free_gb", return_value=500.0), \
                    mock.patch.object(setup, "pip_install"), \
                    mock.patch.object(setup, "llama_override", return_value=root / "llama"), \
                    mock.patch.object(M, "build_engine", return_value=root / "strata-poly"), \
                    mock.patch.object(setup, "download", side_effect=fake_download), \
                    mock.patch.object(setup, "verify_sha256"), \
                    mock.patch.object(setup, "check_shards"), \
                    mock.patch.object(setup, "run", side_effect=fake_run), \
                    mock.patch.object(setup, "find_in", return_value=None), \
                    mock.patch.object(setup, "write_run_script", return_value=root / "run.sh"), \
                    mock.patch.object(M, "start", side_effect=AssertionError("should not start")):
                rc, _ = quiet(M.main, [
                    "--family", "qwen4", "--model", "UD-Q4_K_XL", "--models-dir", str(models_dir),
                    "--yes", "--no-start", "--vision", "no",
                ])
                self.assertEqual(rc, 0)
                cfg_path = root / "strata-qwen4-ud-q4_k_xl.json"
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                self.assertEqual(cfg["backend"], "metal")
                self.assertEqual(cfg["arch"], "qwen4exp")
                self.assertEqual(Path(cfg["exe"]).name, "strata-poly")
                self.assertNotIn("--pack", cfg["args"])
                self.assertNotIn("--no-draft", cfg["args"])
                self.assertEqual([p.name for p in downloaded], ["Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"])
                s2 = models_dir / "qwen4-UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
                self.assertEqual(s2.read_bytes(), b"ple-table-data")

                # Re-running with --mtp off appends --no-draft and persists mtp=False
                rc2, _ = quiet(M.main, [
                    "--family", "qwen4", "--model", "UD-Q4_K_XL", "--models-dir", str(models_dir),
                    "--yes", "--no-start", "--vision", "no", "--mtp", "off",
                ])
                self.assertEqual(rc2, 0)
                cfg2 = json.loads(cfg_path.read_text(encoding="utf-8"))
                self.assertIn("--no-draft", cfg2["args"])
                self.assertFalse(cfg2.get("mtp", True))

                # Re-running with --mtp on --drafter dflash2 fetches DFlash2 and writes --draft-model + drafting="dflash2"
                rc3, _ = quiet(M.main, [
                    "--family", "qwen4", "--model", "UD-Q4_K_XL", "--models-dir", str(models_dir),
                    "--yes", "--no-start", "--vision", "no", "--mtp", "on", "--drafter", "dflash2",
                ])
                self.assertEqual(rc3, 0)
                cfg3 = json.loads(cfg_path.read_text(encoding="utf-8"))
                self.assertEqual(cfg3.get("drafting"), "dflash2")
                self.assertNotIn("--no-draft", cfg3["args"])
                self.assertIn("--draft-model", cfg3["args"])
                dm_val = cfg3["args"][cfg3["args"].index("--draft-model") + 1]
                self.assertTrue(dm_val.endswith("qwen4-dflash2" + os.sep + "model.safetensors"))
                self.assertTrue((root / "drafters" / "qwen4-dflash2" / "config.json").is_file())
                self.assertTrue((root / "drafters" / "qwen4-dflash2" / "model.safetensors").is_file())


if __name__ == "__main__":
    unittest.main()
