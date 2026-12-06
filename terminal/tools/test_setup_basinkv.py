#!/usr/bin/env python3
"""Unit tests for opt-in BasinKV CLI & config wiring in terminal/setup.py and terminal/serve/server.py."""
from __future__ import annotations

import argparse
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import setup  # noqa: E402
from serve import server  # noqa: E402


def _ns(**kwargs):
    defaults = dict(
        basinkv=False,
        basinkv_resident=None,
        basinkv_cap=None,
        basinkv_index=None,
        basinkv_kv_quant=None,
        basinkv_alpha=None,
        basinkv_beta=None,
    )
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


class TestBasinKvSetupAndServer(unittest.TestCase):
    def test_default_off_returns_empty(self):
        self.assertEqual(setup.poly_basinkv_args("qwen36", _ns(), is_mac=False), [])
        self.assertEqual(setup.poly_basinkv_args("qwen4", _ns(), is_mac=False), [])
        self.assertEqual(setup.poly_basinkv_args("groot", _ns(), is_mac=False), [])
        self.assertEqual(setup.poly_basinkv_args("inkling", _ns(), is_mac=False), [])
        self.assertEqual(server.poly_basinkv_args({}, ["--model", "x.gguf"]), [])
        self.assertEqual(server.poly_basinkv_args({"basinkv": False}, ["--model", "x.gguf"]), [])

    def test_opt_in_supported_families(self):
        for fam in ("qwen36", "qwen4", "groot", "ornith", "ornith122", "tiel", "clover", "inkling"):
            args = setup.poly_basinkv_args(
                fam,
                _ns(
                    basinkv=True,
                    basinkv_resident=4096,
                    basinkv_cap=12,
                    basinkv_index="sphere",
                    basinkv_kv_quant="wht_int4",
                    basinkv_alpha=0.25,
                    basinkv_beta=0.15,
                ),
                is_mac=False,
            )
            self.assertEqual(
                args,
                [
                    "--basinkv",
                    "--basinkv-resident", "4096",
                    "--basinkv-cap", "12",
                    "--basinkv-index", "sphere",
                    "--basinkv-kv-quant", "wht_int4",
                    "--basinkv-alpha", "0.25",
                    "--basinkv-beta", "0.15",
                ],
            )

    def test_unsupported_family_and_macos_return_empty(self):
        self.assertEqual(setup.poly_basinkv_args("gemma4", _ns(basinkv=True), is_mac=False), [])
        self.assertEqual(setup.poly_basinkv_args("glm", _ns(basinkv=True), is_mac=False), [])
        self.assertEqual(setup.poly_basinkv_args("qwen36", _ns(basinkv=True), is_mac=True), [])
        self.assertEqual(setup.poly_basinkv_args("qwen4", _ns(basinkv=True), is_mac=True), [])
        self.assertEqual(setup.poly_basinkv_args("groot", _ns(basinkv=True), is_mac=True), [])
        self.assertEqual(setup.poly_basinkv_args("inkling", _ns(basinkv=True), is_mac=True), [])

    def test_uma_igpu_skips_basinkv(self):
        for arch in ("gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1151:sramecc-:xnack-"):
            gpu = {"arch": arch, "archs": [arch], "vendor": "amd"}
            self.assertTrue(setup.is_uma_igpu(gpu))
            self.assertEqual(setup.poly_basinkv_args("qwen4", _ns(basinkv=True), is_mac=False, gpu=gpu), [])
            self.assertEqual(setup.poly_basinkv_args("qwen36", _ns(basinkv=True), is_mac=False, gpu=gpu), [])
            self.assertEqual(setup.poly_basinkv_args("inkling", _ns(basinkv=True), is_mac=False, gpu=gpu), [])
        # Generic UMA device flag (e.g. GB10 / Strix Halo) also skips BasinKV
        uma_gpu = {"arch": "sm_121", "vendor": "nvidia", "uma": True}
        self.assertTrue(setup.is_uma_igpu(uma_gpu))
        self.assertEqual(setup.poly_basinkv_args("qwen4", _ns(basinkv=True), is_mac=False, gpu=uma_gpu), [])
        # Discrete AMD dGPUs still allow opt-in --basinkv
        for arch in ("gfx1100", "gfx1101", "gfx1201", "gfx1201:sramecc-:xnack-"):
            dgpu = {"arch": arch, "archs": [arch], "vendor": "amd"}
            self.assertFalse(setup.is_uma_igpu(dgpu))
            self.assertEqual(setup.poly_basinkv_args("qwen4", _ns(basinkv=True), is_mac=False, gpu=dgpu), ["--basinkv"])

    def test_setup_validation_errors(self):
        with self.assertRaises(ValueError):
            setup.poly_basinkv_args("qwen36", _ns(basinkv=True, basinkv_resident=100), is_mac=False)
        with self.assertRaises(ValueError):
            setup.poly_basinkv_args("qwen36", _ns(basinkv=True, basinkv_cap=0), is_mac=False)
        with self.assertRaises(ValueError):
            setup.poly_basinkv_args("qwen36", _ns(basinkv=True, basinkv_cap=65), is_mac=False)
        with self.assertRaises(ValueError):
            setup.poly_basinkv_args("qwen36", _ns(basinkv=True, basinkv_index="bad"), is_mac=False)
        with self.assertRaises(ValueError):
            setup.poly_basinkv_args("qwen36", _ns(basinkv=True, basinkv_kv_quant="fp4"), is_mac=False)
        with self.assertRaises(ValueError):
            setup.poly_basinkv_args("qwen36", _ns(basinkv=True, basinkv_alpha=1.5), is_mac=False)
        with self.assertRaises(ValueError):
            setup.poly_basinkv_args("qwen36", _ns(basinkv=True, basinkv_beta=-0.1), is_mac=False)

    def test_server_config_passthrough_and_dedup(self):
        cfg = {
            "basinkv": True,
            "basinkv_resident": 2048,
            "basinkv_cap": 8,
            "basinkv_index": "quest",
            "basinkv_kv_quant": "int8",
            "basinkv_alpha": 0.25,
            "basinkv_beta": 0.1,
        }
        out = server.poly_basinkv_args(cfg, ["--model", "qwen36.gguf"])
        self.assertEqual(
            out,
            [
                "--basinkv",
                "--basinkv-resident", "2048",
                "--basinkv-cap", "8",
                "--basinkv-index", "quest",
                "--basinkv-kv-quant", "int8",
                "--basinkv-alpha", "0.25",
                "--basinkv-beta", "0.1",
            ],
        )
        # Does not duplicate flags already present in args
        existing = ["--basinkv", "--basinkv-resident", "4096"]
        out2 = server.poly_basinkv_args(cfg, existing)
        self.assertNotIn("--basinkv", out2)
        self.assertNotIn("--basinkv-resident", out2)
        self.assertIn("--basinkv-cap", out2)


if __name__ == "__main__":
    unittest.main()
