"""Forward shadow ledger for MR confluence levels (2026-12-23).

Log-only: signals at 1/3, 2/3, 3/3 alignment record hypothetical
3-contract brackets resolved from 1m bars; live gating untouched.
"""

import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import shadow_ledger as shadow

CT = ZoneInfo("America/Chicago")
SETTINGS = {
    "SESSION_WINDOWS": [["08:50", "11:30"], ["13:30", "14:45"]],
    "STOP_LOSS_PCT": 0.30,
    "TAKE_PROFIT_PCT": 0.30,
    "TRAIL_PCT": 0.0,
    "ADX15_MAX_THRESHOLD": 25,
    "MIN_ATR15_PCT": 0.15,
    "ACTIVE_SYMBOLS": ["MNQ"],
    "CONFLUENCE_MIN_SCORE": 2,
}
NOW = datetime(2026, 12, 23, 9, 0, tzinfo=CT)


def _alert(symbol="QQQ", direction="SHORT", ref=28000.0, aligned=1):
    return {
        "type": "TTF OVERBOUGHT" if direction == "SHORT" else "TTF OVERSOLD",
        "symbol": symbol,
        "direction": direction,
        "reference_price": ref,
        "mr_alignment": {"count": aligned, "indexes": {"MNQ": True}},
    }


def _rows():
    return [{"symbol": "QQQ", "adx15": 18.0, "atr15_pct": 0.20},
            {"symbol": "SPY", "adx15": 19.0, "atr15_pct": 0.10}]


def _views(score=3):
    return {"QQQ": {"direction": "SHORT", "score": score,
                    "trade_ready": True, "extension_blocked": False},
            "SPY": {"direction": "SHORT", "score": score,
                    "trade_ready": True, "extension_blocked": False}}


def _bar(minutes, high, low, close):
    return {"time": NOW + timedelta(minutes=minutes),
            "high": high, "low": low, "close": close}


class ShadowLedgerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "shadow_ledger.json"

    def tearDown(self):
        self.tmp.cleanup()

    def _observe(self, alerts, now=NOW, bars=None):
        return shadow.observe(alerts, _views(), _rows(), SETTINGS, now,
                              bars_by_symbol=bars, path=self.path)

    def test_logs_below_confluence_and_dedupes_episode(self):
        lines = self._observe([_alert(aligned=1)])
        self.assertEqual(len(lines), 1)
        self.assertIn("SHADOW_OPEN MNQ SHORT", lines[0])
        self.assertIn("aligned=1/3", lines[0])
        # Same signal next cycle: no duplicate.
        self.assertEqual(self._observe([_alert(aligned=2)],
                                       now=NOW + timedelta(minutes=1)), [])
        ledger = shadow.load_ledger(self.path)
        self.assertEqual(len(ledger["entries"]), 1)
        entry = ledger["entries"][0]
        self.assertEqual(entry["aligned_count"], 1)
        self.assertEqual(entry["session_window"], "08:50-11:30")
        self.assertTrue(entry["gates"]["adx_pass"])
        self.assertTrue(entry["gates"]["atr_pass"])
        self.assertTrue(entry["gates"]["active_symbol"])
        # Signal clears but shadow still open: re-fire stays blocked.
        self._observe([], now=NOW + timedelta(minutes=2))
        self.assertEqual(self._observe([_alert(aligned=3)],
                                       now=NOW + timedelta(minutes=3)), [])
        # Close it (stop), clear the episode, re-fire logs a new one.
        bars = {"QQQ": [_bar(4, 28100, 28090, 28095)]}
        self._observe([], now=NOW + timedelta(minutes=5), bars=bars)
        self._observe([], now=NOW + timedelta(minutes=6))
        lines = self._observe([_alert(aligned=3)],
                              now=NOW + timedelta(minutes=7))
        self.assertEqual(len(lines), 1)
        self.assertEqual(len(shadow.load_ledger(self.path)["entries"]), 2)

    def test_outside_session_window_and_low_score_not_logged(self):
        early = datetime(2026, 12, 23, 8, 40, tzinfo=CT)
        self.assertEqual(self._observe([_alert()], now=early), [])
        lines = shadow.observe([_alert()], _views(score=1), _rows(),
                               SETTINGS, NOW, path=self.path)
        self.assertEqual(lines, [])
        self.assertEqual(shadow.load_ledger(self.path)["entries"], [])

    def test_bracket_tp1_tp2_runner_trail(self):
        self._observe([_alert(aligned=2)])
        # Short ref 28000: TP1 27958, TP2 27916, stop 28084.
        bars = {"QQQ": [
            _bar(1, 28010, 27950, 27960),   # TP1
            _bar(2, 27970, 27910, 27920),   # TP2, runner extreme 27916
            _bar(3, 27930, 27880, 27890),   # trail stop ~27949.6 not hit
            _bar(4, 27960, 27900, 27940),   # adverse 27960 > trail -> exit
        ]}
        lines = self._observe([], now=NOW + timedelta(minutes=5), bars=bars)
        self.assertEqual(len(lines), 1)
        self.assertIn("SHADOW_CLOSE", lines[0])
        entry = shadow.load_ledger(self.path)["entries"][0]
        self.assertEqual(entry["status"], "closed")
        self.assertEqual([leg["kind"] for leg in entry["legs"]],
                         ["TP1", "TP2", "RUNNER_TRAIL"])
        self.assertGreater(entry["pnl_usd"], 0)
        self.assertGreater(entry["r_multiple"], 0)

    def test_stop_first_when_bar_touches_both(self):
        self._observe([_alert(aligned=3)])
        bars = {"QQQ": [_bar(1, 28100, 27900, 28050)]}  # stop + TPs touched
        self._observe([], now=NOW + timedelta(minutes=2), bars=bars)
        entry = shadow.load_ledger(self.path)["entries"][0]
        self.assertEqual([leg["kind"] for leg in entry["legs"]],
                         ["STOP", "STOP", "STOP"])
        # 3 contracts x 84 pts x $2 = -$504, R = -1.
        self.assertAlmostEqual(entry["pnl_usd"], -504.0, places=1)
        self.assertAlmostEqual(entry["r_multiple"], -1.0, places=3)

    def test_expiry_marks_to_last_close(self):
        self._observe([_alert(aligned=1)])
        bars = {"QQQ": [_bar(1, 28020, 27990, 28010)]}
        self._observe([], now=NOW + timedelta(minutes=2), bars=bars)
        close_time = datetime(2026, 12, 23, 15, 1, tzinfo=CT)
        lines = self._observe([], now=close_time, bars=bars)
        self.assertEqual(len(lines), 1)
        entry = shadow.load_ledger(self.path)["entries"][0]
        self.assertEqual(entry["status"], "expired")
        self.assertEqual([leg["kind"] for leg in entry["legs"]],
                         ["EXPIRED_MARK"] * 3)
        self.assertAlmostEqual(entry["pnl_usd"], -60.0, places=1)

    def test_summary_by_alignment_excludes_pre_ledger(self):
        self._observe([_alert(aligned=1)])
        bars = {"QQQ": [_bar(1, 28100, 28090, 28095)]}  # stop out
        self._observe([], now=NOW + timedelta(minutes=2), bars=bars)
        ledger = shadow.load_ledger(self.path)
        ledger["entries"].append({
            "forward": False, "aligned_count": 2, "root": "MES",
            "status": "closed", "pnl_usd": 999.0,
            "pnl_contract_points": 99.0, "r_multiple": 9.0, "gates": {},
        })
        shadow.save_ledger(ledger, self.path)
        summary = shadow.summarize(path=self.path)
        self.assertEqual(summary["by_alignment"]["1/3"]["trades"], 1)
        self.assertEqual(summary["by_alignment"]["1/3"]["win_rate"], 0.0)
        self.assertEqual(summary["by_alignment"]["2/3"]["trades"], 0)
        self.assertEqual(summary["pre_ledger_examples"], 1)
        self.assertEqual(summary["by_root"]["MNQ"]["trades"], 1)

    def test_persistence_roundtrip_and_open_symbols(self):
        self._observe([_alert(aligned=2)])
        self.assertEqual(shadow.open_symbols(self.path), ["QQQ"])
        raw = json.loads(self.path.read_text())
        self.assertEqual(raw["entries"][0]["status"], "open")
        self.assertIn("QQQ:SHORT", raw["episodes"])


if __name__ == "__main__":
    unittest.main()
