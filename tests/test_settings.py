"""Settings reload, percent brackets, and the dashboard snapshot. No broker socket."""

import tempfile
import unittest
from pathlib import Path

from config import SYMBOLS, TRADE_SYMBOLS, display_name
from settings_store import (
    assemble_state,
    coerce_settings,
    consume_flatten,
    load_settings,
    request_flatten,
    save_settings,
    validate_settings,
)
from trader import bracket_prices, dollars_from_percent


class SettingsTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "settings.json"
        self.flatten = Path(self.directory.name) / "flatten_request.json"

    def tearDown(self):
        self.directory.cleanup()

    def test_missing_file_is_safe_defaults(self):
        loaded = load_settings(self.path)
        self.assertFalse(loaded["ENABLE_AUTO_TRADE"])
        self.assertEqual(
            set(loaded),
            {
                "RSI_OVERSOLD",
                "RSI_OVERBOUGHT",
                "ENABLE_AUTO_TRADE",
                "MAX_SHARES_PER_TRADE",
                "STOP_LOSS_PCT",
                "TAKE_PROFIT_PCT",
                "MAX_DAILY_LOSS",
            },
        )
        self.assertEqual(loaded["RSI_OVERSOLD"], 30)
        self.assertEqual(loaded["RSI_OVERBOUGHT"], 70)
        self.assertEqual(loaded["MAX_SHARES_PER_TRADE"], 10)
        self.assertEqual(loaded["MAX_DAILY_LOSS"], 500)
        self.assertTrue(self.path.is_file())

    def test_bad_auto_trade_flag_stays_off(self):
        self.path.write_text('{"ENABLE_AUTO_TRADE": "yes-please"}', encoding="utf-8")
        self.assertFalse(load_settings(self.path)["ENABLE_AUTO_TRADE"])
        self.assertFalse(coerce_settings({"ENABLE_AUTO_TRADE": "nope"})["ENABLE_AUTO_TRADE"])

    def test_save_roundtrip_and_reject_crossed_thresholds(self):
        saved = save_settings(
            {
                "RSI_OVERSOLD": 25,
                "RSI_OVERBOUGHT": 75,
                "UNUSED_FLAG": True,
                "ENABLE_AUTO_TRADE": False,
                "MAX_SHARES_PER_TRADE": 4,
                "STOP_LOSS_PCT": 0.25,
                "TAKE_PROFIT_PCT": 0.5,
                "MAX_DAILY_LOSS": 250,
            },
            self.path,
        )
        self.assertEqual(load_settings(self.path)["MAX_SHARES_PER_TRADE"], 4)
        self.assertNotIn("UNUSED_FLAG", saved)
        self.assertFalse(saved["ENABLE_AUTO_TRADE"])
        with self.assertRaises(ValueError):
            validate_settings({**saved, "RSI_OVERSOLD": 80, "RSI_OVERBOUGHT": 70})

    def test_flatten_request_is_one_shot(self):
        request_flatten(self.flatten)
        self.assertTrue(self.flatten.is_file())
        self.assertTrue(consume_flatten(self.flatten))
        self.assertFalse(self.flatten.exists())
        self.assertFalse(consume_flatten(self.flatten))

    def test_percent_distance_preserves_dollar_brackets_at_500(self):
        stop = dollars_from_percent(500, 0.10)
        target = dollars_from_percent(500, 0.20)
        self.assertAlmostEqual(stop, 0.50)
        self.assertAlmostEqual(target, 1.00)
        self.assertEqual(
            bracket_prices("BUY", 500, stop_dollars=stop, target_dollars=target),
            (500.10, 501.00, 499.50),
        )
        self.assertEqual(bracket_prices("BUY", 100), (100.10, 101.00, 99.50))

    def test_labels_map_to_cme_roots(self):
        self.assertEqual(set(SYMBOLS), {"SPY", "QQQ", "IWM"})
        self.assertEqual(SYMBOLS["SPY"], "ES")
        self.assertEqual(SYMBOLS["QQQ"], "NQ")
        self.assertEqual(SYMBOLS["IWM"], "M2K")
        self.assertEqual(TRADE_SYMBOLS, ["SPY", "QQQ", "IWM"])
        self.assertEqual(display_name("ES"), "SPY")
        self.assertEqual(display_name("NQ"), "QQQ")
        self.assertEqual(display_name("M2K"), "IWM")
        self.assertEqual(display_name("SPY"), "SPY")
        self.assertIsNone(display_name("XYZ"))

    def test_snapshot_keeps_the_three_labels(self):
        rows = [
            {"symbol": symbol, "rsi": {"1": 31.2, "3": None, "5": 80}, "price": {"1": 100.5}, "bar": {}, "signal": ""}
            for symbol in ("SPY", "QQQ", "IWM")
        ]
        state = assemble_state(
            rows=rows,
            recent_alerts=[{"type": "SPY TTF OVERSOLD", "symbol": "SPY"}],
            paper={"connected": False, "daily_pnl": None, "positions": [], "fills": []},
            settings=coerce_settings({}),
            ibkr={"connected": False, "host": "127.0.0.1", "port": 4001},
            generated_at="2026-12-04 00:02:00 ET",
        )
        self.assertEqual(list(state["symbols"]), ["SPY", "QQQ", "IWM"])
        self.assertEqual(state["symbols"]["IWM"]["rsi"]["5"], 80)
        self.assertFalse(state["auto_trade"])
        self.assertEqual(state["paper_port"], 4002)


if __name__ == "__main__":
    unittest.main()
