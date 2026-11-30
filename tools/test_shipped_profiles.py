"""The expert profiles that setup copies into a model's pack must exist, and Inkling 2 Mini's must fit the model.

setup.py names each profile as "profile": "<file>" in terminal/data/.  Setup copies the file with shutil.copyfile() the
first time it prepares a pack, so a name with no file stops that model's install; the engine reads the copy as
--expert-profile (lines of "layer expert count").

Fails when
  * a "profile" name in terminal/setup.py has no file in terminal/data/;
  * Inkling 2 Mini's profile is not 24 layers of 128 experts, a line a (layer, expert), counts of whole numbers.

Run:  python -m unittest tools.test_shipped_profiles   (or pytest tools/test_shipped_profiles.py)
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "terminal" / "data"
SETUP = ROOT / "terminal" / "setup.py"

INKLING_PROFILE = "expert-profile-inkling-mini.txt"
INKLING_LAYERS, INKLING_EXPERTS = 24, 128   # inkling2_loop.block_count and .expert_count of Inkling 2 Mini


class ShippedProfiles(unittest.TestCase):
    def test_every_named_profile_exists(self):
        names = sorted(set(re.findall(r'"profile":\s*"([^"]+)"', SETUP.read_text(encoding="utf-8"))))
        self.assertTrue(names, "no \"profile\" entry found in terminal/setup.py: has its layout changed?")
        missing = [n for n in names if not (DATA / n).is_file()]
        self.assertEqual(missing, [], "setup.py names expert profiles that terminal/data/ does not have")

    def test_inkling_profile_is_named_by_setup(self):
        self.assertIn(f'"profile": "{INKLING_PROFILE}"', SETUP.read_text(encoding="utf-8"))

    def test_inkling_profile_covers_every_expert_once(self):
        seen = set()
        for n, line in enumerate((DATA / INKLING_PROFILE).read_text(encoding="utf-8").splitlines(), 1):
            parts = line.split()
            self.assertEqual(len(parts), 3, f"line {n}: not 'layer expert count'")
            layer, expert, count = (int(p) for p in parts)   # (a non-integer fails here)
            self.assertTrue(0 <= layer < INKLING_LAYERS, f"line {n}: layer {layer}")
            self.assertTrue(0 <= expert < INKLING_EXPERTS, f"line {n}: expert {expert}")
            self.assertGreaterEqual(count, 0, f"line {n}: a negative count")
            self.assertNotIn((layer, expert), seen, f"line {n}: ({layer}, {expert}) twice")
            seen.add((layer, expert))
        self.assertEqual(len(seen), INKLING_LAYERS * INKLING_EXPERTS, "an expert has no line")


if __name__ == "__main__":
    unittest.main()
