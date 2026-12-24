"""Owner MR exit spec (restored 2026-12-24): TP1 1 @ +0.15%,
TP2 1 @ +0.30%, runner 1 with 0.12% trailing stop armed only
after BOTH TP1 and TP2 fill. Stop 0.30%, gates unchanged.
Paper only.
"""
import json
import unittest
from pathlib import Path

from backtest import PROMOTED_OVERRIDES, promoted_settings
from config import ALLOW_LIVE_ORDERS
from random_baseline import LEGS
from settings_store import load_settings
from strategies.mean_reversion import MR_BRACKET, PROMOTED_MR
from trader import trailing_allowed

ROOT = Path(__file__).resolve().parent.parent


class MrRunnerSpecTests(unittest.TestCase):
    def test_trail_is_012_everywhere(self):
        self.assertEqual(PROMOTED_MR["TRAIL_PCT"], 0.12)
        self.assertEqual(MR_BRACKET["trail_pct"], 0.12)
        self.assertEqual(PROMOTED_OVERRIDES["TRAIL_PCT"], 0.12)
        self.assertEqual(LEGS["MR"]["settings"]["TRAIL_PCT"], 0.12)
        raw = json.loads((ROOT / "settings.json").read_text())
        self.assertEqual(raw["TRAIL_PCT"], 0.12)
        self.assertEqual(raw["trail_pct"], 0.12)
        self.assertEqual(load_settings()["TRAIL_PCT"], 0.12)

    def test_bracket_geometry_unchanged(self):
        self.assertEqual(MR_BRACKET["stop_pct"], 0.30)
        self.assertEqual(MR_BRACKET["target_pct"], 0.30)
        self.assertEqual(PROMOTED_MR["STOP_LOSS_PCT"], 0.30)
        self.assertEqual(PROMOTED_MR["TAKE_PROFIT_PCT"], 0.30)

    def test_not_armed_before_tp2_arms_after_both(self):
        self.assertFalse(trailing_allowed(3, False, False))
        self.assertFalse(trailing_allowed(3, True, False))   # TP1 only
        self.assertFalse(trailing_allowed(3, False, True))   # TP2 only
        self.assertTrue(trailing_allowed(3, True, True))     # both

    def test_settings_and_promoted_overrides_agree(self):
        loaded = load_settings()
        promoted = promoted_settings(loaded)
        for key, value in PROMOTED_OVERRIDES.items():
            if key in PROMOTED_MR:
                self.assertEqual(PROMOTED_MR[key], value, key)
            if key in loaded and key != "MAX_DAILY_LOSS":
                self.assertEqual(promoted[key], value, key)
        self.assertEqual(loaded["TRAIL_PCT"], PROMOTED_OVERRIDES["TRAIL_PCT"])

    def test_paper_only(self):
        self.assertFalse(ALLOW_LIVE_ORDERS)


if __name__ == "__main__":
    unittest.main()
