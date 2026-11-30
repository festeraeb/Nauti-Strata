"""--kv for Inkling 2 Mini at setup (issue #372): the engine takes --kv q8_0 and --kv fp8 for it (docs/models/inkling.md), so
setup must pass them on instead of printing "not used with Inkling 2 Mini" and leaving the caches fp16; fp8 needs an NVIDIA card
from Ampere on, so a Turing or an AMD card keeps fp16."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import setup as S  # noqa: E402


class PolyKvInkling(unittest.TestCase):
    def test_inkling_takes_q8_0_and_fp8(self):
        self.assertIn("inkling", S.POLY_KV["q8_0"])
        self.assertIn("inkling", S.POLY_KV["fp8"])

    def test_fp8_is_inklings_alone(self):
        self.assertEqual(S.POLY_KV["fp8"], ("inkling",))

    def test_the_other_families_keep_their_formats(self):
        for fam in ("qwen36", "ornith", "ornith122", "tiel", "minicpmv", "kolibri", "flint", "lfm25"):
            self.assertIn(fam, S.POLY_KV["q8_0"])
        self.assertEqual(S.POLY_KV["int8"], ("gemma4",))
        self.assertEqual(S.POLY_KV["int8k"], ("gemma4",))
        self.assertNotIn("inkling", S.POLY_KV["int8"])

    def test_fp8_needs_ampere_on_nvidia(self):
        self.assertFalse(S.poly_kv_card("fp8", {"arch": "75"}, False))    # RTX 2080 (Turing), the reporter's card
        self.assertTrue(S.poly_kv_card("fp8", {"arch": "80"}, False))
        self.assertTrue(S.poly_kv_card("fp8", {"arch": "89"}, False))     # RTX 4060
        self.assertFalse(S.poly_kv_card("fp8", {"arch": "89"}, True))     # AMD
        self.assertFalse(S.poly_kv_card("fp8", {}, False))                # an arch it cannot read

    def test_q8_0_and_fp16_need_nothing_of_the_card(self):
        for kv in ("q8_0", "fp16", None):
            self.assertTrue(S.poly_kv_card(kv, {"arch": "75"}, False))
            self.assertTrue(S.poly_kv_card(kv, {"arch": "gfx1201"}, True))

    def test_the_command_line_takes_fp8(self):
        text = (Path(S.__file__)).read_text(encoding="utf-8")
        self.assertIn('choices=["int8", "q4_0", "k8v4", "fp16", "q8_0", "int8k", "fp8"]', text)


if __name__ == "__main__":
    unittest.main()
