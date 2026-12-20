"""Index status cards: per-symbol regime fields, $750 cap, card HTML.

Offline: display_regime boundaries, ``main._plain_rows`` regime fields,
``/api/state`` enrichment against synthetic state/settings, the on-disk
settings cap, and the dashboard template's card/legend markup.
"""

import json
import unittest
from pathlib import Path
from unittest import mock

import web_dashboard
from config import MAX_DAILY_LOSS_USD
from main import _plain_rows
from regime import display_regime
from settings_store import SETTINGS_PATH, coerce_settings

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = (ROOT / "templates" / "index.html").read_text(encoding="utf-8")


class DisplayRegimeTests(unittest.TestCase):
    def test_adx_bands(self):
        self.assertEqual(display_regime(31.4, 0.262), "STRONG TREND")
        self.assertEqual(display_regime(30.0, 0.50), "STRONG TREND")
        self.assertEqual(display_regime(27.0, 0.50), "TRANSITION ZONE")
        self.assertEqual(display_regime(25.0, 0.50), "TRANSITION ZONE")
        self.assertEqual(display_regime(24.99, 0.50), "ACTIVE RANGING CHOP")
        self.assertEqual(display_regime(10.0, 0.50), "ACTIVE RANGING CHOP")

    def test_atr_extremes_win_over_adx(self):
        self.assertEqual(display_regime(90.0, 0.10), "DEAD TAPE")
        self.assertEqual(display_regime(90.0, 0.149), "DEAD TAPE")
        self.assertEqual(display_regime(5.0, 0.80), "CRASH STRESS")
        self.assertEqual(display_regime(90.0, 0.751), "CRASH STRESS")

    def test_missing_inputs(self):
        self.assertEqual(display_regime(40.0, None), "DEAD TAPE")
        self.assertEqual(display_regime(None, 0.50), "ACTIVE RANGING CHOP")

    def test_trend_floor_parameter(self):
        self.assertEqual(display_regime(28.0, 0.50, trend_adx_min=25.0), "STRONG TREND")


class DailyLossCapTests(unittest.TestCase):
    def test_config_default_is_750(self):
        self.assertEqual(MAX_DAILY_LOSS_USD, 750.0)
        self.assertEqual(coerce_settings({})["MAX_DAILY_LOSS_USD"], 750.0)

    def test_settings_file_is_750(self):
        raw = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        self.assertEqual(raw["MAX_DAILY_LOSS_USD"], 750.0)
        self.assertEqual(raw["MAX_DAILY_LOSS"], 750.0)
        self.assertEqual(raw["max_daily_loss_usd"], 750.0)
        self.assertEqual(raw["max_daily_loss"], 750.0)

    def test_no_stale_600_fallbacks(self):
        source = (ROOT / "web_dashboard.py").read_text(encoding="utf-8")
        self.assertNotIn("600.0", source)
        self.assertNotIn("$600", TEMPLATE)
        self.assertNotIn("|| 600", TEMPLATE)


def _symbol_row(adx15, atr15_pct, trend15, rsi1=54.2, price=6123.25):
    return {
        "rsi": {"1": rsi1, "3": 50.0, "5": 48.0},
        "price": {"1": price, "3": price, "5": price},
        "bar": {"1": "12-22 10:15 ET", "3": "—", "5": "—"},
        "adx15": adx15,
        "atr15_pct": atr15_pct,
        "trend15": trend15,
        "local_symbol": "MESH7",
        "signal": "",
    }


class ApiStateRegimeTests(unittest.TestCase):
    def _state(self):
        settings = coerce_settings({})
        settings.update(
            {
                "MAX_DAILY_LOSS_USD": 750.0,
                "MAX_DAILY_LOSS": 750.0,
                "STRATEGY_MODE": "both",
                "TREND_ADX_MIN": 30.0,
                "ENABLE_AUTO_TRADE": True,
            }
        )
        synthetic = {
            "timestamp": "2026-12-22 10:15:00 ET",
            "symbols": {
                "SPY": _symbol_row(31.4, 0.262, "UP"),
                "QQQ": _symbol_row(18.0, 0.30, "DOWN"),
                "IWM": _symbol_row(27.0, 0.162, None),
            },
            "paper": {
                "positions": [],
                "fills": [],
                "daily_pnl": -120.0,
                "daily_pnl_date": "2026-12-22",
            },
            "recent_alerts": [],
            "active_alerts": [],
        }
        with (
            mock.patch.object(web_dashboard, "read_state", return_value=dict(synthetic)),
            mock.patch.object(web_dashboard, "load_settings", return_value=dict(settings)),
        ):
            return web_dashboard.api_state()

    def test_per_symbol_regime_fields(self):
        state = self._state()
        symbols = state["symbols"]
        self.assertEqual(symbols["SPY"]["regime"], "STRONG TREND")
        self.assertEqual(symbols["QQQ"]["regime"], "ACTIVE RANGING CHOP")
        self.assertEqual(symbols["IWM"]["regime"], "TRANSITION ZONE")
        for name in ("SPY", "QQQ", "IWM"):
            row = symbols[name]
            self.assertIn("adx15", row)
            self.assertIn("atr15_pct", row)
            self.assertIn("trend15", row)
            self.assertIn("1", row["rsi"])
            self.assertIn("1", row["price"])
        self.assertEqual(symbols["SPY"]["trend15"], "UP")
        self.assertEqual(symbols["QQQ"]["trend15"], "DOWN")
        self.assertIsNone(symbols["IWM"]["trend15"])
        self.assertEqual(symbols["SPY"]["adx15"], 31.4)
        self.assertEqual(symbols["SPY"]["atr15_pct"], 0.262)

    def test_daily_loss_cap_in_state(self):
        state = self._state()
        self.assertEqual(state["daily_loss"]["limit_usd"], 750.0)
        self.assertEqual(state["strategy_mode"], "both")


class PlainRowsRegimeTests(unittest.TestCase):
    def test_runtime_state_rows_carry_regime_and_trend(self):
        row = {
            "symbol": "SPY",
            "rsi": {1: 54.2, 3: 50.0, 5: 48.0},
            "close": {1: 6123.25, 3: 6120.0, 5: 6118.0},
            "bar": {1: None, 3: None, 5: None},
            "ema9": {1: None, 3: None, 5: None},
            "ema50": {1: 6100.0, 3: None, 5: None},
            "ema50_1m": 6100.0,
            "ema20_5m": None,
            "ema20_slope_5m": None,
            "atr14_5m": None,
            "adx15": 31.4,
            "atr15_pct": 0.262,
            "trend15": "UP",
            "avg_range": None,
            "trigger_range": None,
            "trigger_move": None,
            "local_symbol": "MESH7",
            "signal": "",
        }
        plain = _plain_rows([row], trend_adx_min=30.0)
        self.assertEqual(plain[0]["regime"], "STRONG TREND")
        self.assertEqual(plain[0]["trend15"], "UP")
        self.assertEqual(plain[0]["adx15"], 31.4)


class DashboardCardHtmlTests(unittest.TestCase):
    def test_card_structure_and_labels(self):
        for fragment in (
            "rulesLegend",
            "regime-pill",
            "r-strong",
            "r-chop",
            "r-dead",
            "r-crash",
            "STRONG TREND",
            "ACTIVE RANGING CHOP",
            "CRASH STRESS",
            "TRANSITION ZONE",
            "Micro E-mini S&P 500",
            "Micro E-mini Nasdaq-100",
            "Micro E-mini Russell 2000",
            "DONCHIAN BREAKOUT (T3)",
            "RSI MEAN-REVERSION (TTF)",
            "OUTSIDE WINDOW",
            "WAITING",
            "metrics-line",
            "action-grid",
            "chop = ADX",
            "daily loss cap",
            "$750",
            "15m trend",
        ):
            self.assertIn(fragment, TEMPLATE, fragment)


if __name__ == "__main__":
    unittest.main()
