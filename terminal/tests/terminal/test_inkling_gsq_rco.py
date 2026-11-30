"""Inkling 2 Mini GSQ-RCO IQ3_S setup, download URL, DSpark gating, Mac fallback, and NVFP4 type tests."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT.parent / "engine" / "metal"))

import quantscope  # noqa: E402
import setup  # noqa: E402
import setup_mac  # noqa: E402


class InklingGsqRcoConfigTests(unittest.TestCase):
    def setUp(self):
        self.fam = setup.FAMILIES["inkling"]
        self.sizes = setup.family_models("inkling")
        self.iq3s = self.sizes["IQ3_S"]

    def test_iq3_s_revision_and_sha256_pin(self):
        repo = "ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF"
        self.assertEqual(setup.HF_REVISIONS[repo], "f0da1097633dd7c2f5733e4077cff861be122245")
        self.assertEqual(
            self.fam["sha256"]["Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"],
            (11425259648, "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"),
        )

    def test_download_urls_respect_per_size_remote_suffix(self):
        iq_file = setup.model_file(self.fam, "IQ3_S", 1)
        self.assertEqual(iq_file, "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf")
        iq_url = (
            self.iq3s.get("hf", self.fam["hf"])
            + iq_file
            + self.iq3s.get("remote_suffix", self.fam.get("remote_suffix", ""))
        )
        self.assertEqual(
            iq_url,
            "https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/"
            "f0da1097633dd7c2f5733e4077cff861be122245/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
        )
        self.assertFalse(iq_url.endswith("_file"))

        for model in ("UD-Q4_K_XL", "UD-Q3_K_XL", "UD-Q2_K_XL"):
            d = self.sizes[model]
            rel = setup.model_file(self.fam, model, 1)
            url = d.get("hf", self.fam["hf"]) + rel + d.get("remote_suffix", self.fam.get("remote_suffix", ""))
            self.assertIn("unsloth/Inkling-2-Mini-GGUF/resolve/", url)
            self.assertTrue(url.endswith(f"/Mainline_Support/Inkling-2-Mini-{model}.gguf_file"), url)

    def test_iq3_s_draft_model_uses_dflash2_mix_safetensors(self):
        draft_base = self.iq3s.get("draft_hf") or (
            self.iq3s["hf"] if "hf" in self.iq3s else self.fam.get("draft_hf", self.fam["hf"])
        )
        draft_url = draft_base + self.iq3s["draft_model"]
        self.assertEqual(
            draft_url,
            "https://huggingface.co/strata-engine/Inkling-2-Mini-DFlash2/resolve/"
            "04ecd36faef74e696f0a7b6b3c119264442a6234/Inkling-2-Mini-DFlash2-mix.safetensors",
        )
        self.assertIn("dspark-Inkling-2-Mini-Q8_0.gguf", self.fam["sha256"])

    def test_dspark_auto_gate_skips_8gb_and_12gb_enables_16gb_and_24gb(self):
        # Mirror setup.py's inkling_part condition: poly_held_gb(d, vram - 0.6) < d["arena_gb"]
        for vram_gb, expect_part in ((8.0, True), (12.0, True), (12.8, True), (16.0, False), (24.0, False)):
            is_part = setup.poly_held_gb(self.iq3s, vram_gb - 0.6) < self.iq3s["arena_gb"]
            self.assertEqual(is_part, expect_part, f"vram={vram_gb} GiB")

    def test_poly_default_prefers_iq3_s_over_ud_q3_k_xl_when_q4_exceeds_ram(self):
        self.assertEqual(setup.poly_default(self.sizes, ram=16.0, vram_gb=8.0), "IQ3_S")
        self.assertEqual(setup.poly_default(self.sizes, ram=12.0, vram_gb=8.0), "IQ3_S")
        self.assertEqual(setup.poly_default(self.sizes, ram=32.0, vram_gb=24.0), "UD-Q4_K_XL")

    def test_mac_measured_includes_iq3_s_first(self):
        measured = self.fam["mac_measured"]
        self.assertEqual(measured, ("IQ3_S", "UD-Q3_K_XL", "UD-Q2_K_XL"))
        fits = lambda m: self.sizes[m]["download_gb"] + setup_mac.OVERHEAD_GB <= 32.0 * setup_mac.GIB_GB  # noqa: E731
        chosen = next((m for m in measured if m in self.sizes and fits(m)), "UD-Q2_K_XL")
        self.assertEqual(chosen, "IQ3_S")
        # Verify setup_mac.py source respects per-size remote_suffix
        src = (ROOT.parent / "engine" / "metal" / "setup_mac.py").read_text(encoding="utf-8")
        self.assertIn('d.get("remote_suffix", fam.get("remote_suffix", ""))', src)

    def test_quantscope_decodes_nvfp4_type_40(self):
        self.assertEqual(quantscope.GGML_TYPES[40], "NVFP4")


if __name__ == "__main__":
    unittest.main()
