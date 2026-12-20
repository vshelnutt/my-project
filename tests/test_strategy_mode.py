"""STRATEGY_MODE routing, TREND_DONCHIAN live wiring, USD daily-loss limit.

Offline units: pure helpers, settings validation, the dashboard mode
endpoint against a scratch settings file, live Donchian alert shaping
from synthetic frames, and PaperTrader._consider trend bypasses with
instance-stubbed IBKR reads. No broker socket.
"""

import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from fastapi import HTTPException

import settings_store
import web_dashboard
from settings_store import (
    coerce_settings,
    load_settings,
    normalize_strategy_mode,
    validate_settings,
)
from signals import donchian_alerts
from trader import (
    TREND_DONCHIAN_STRATEGY,
    PaperTrader,
    alert_strategy,
    bracket_pcts_for_alert,
    filter_alerts_by_mode,
    guardrail_decision,
)

CT = ZoneInfo("America/Chicago")


def _clean_kwargs(**overrides):
    kwargs = dict(
        symbol="SPY",
        side="BUY",
        quantity=3,
        max_shares=3,
        position_qty=0.0,
        pending_entries=0,
        max_positions=1,
        last_order_at=None,
        now=1000.0,
        cooldown_seconds=300.0,
        daily_pnl=10.0,
        max_daily_loss=600.0,
        halted=False,
        fresh=True,
        score=3,
    )
    kwargs.update(overrides)
    return kwargs


class NormalizeModeTests(unittest.TestCase):
    def test_valid_spellings(self):
        self.assertEqual(normalize_strategy_mode("mr_only"), "mr_only")
        self.assertEqual(normalize_strategy_mode(" BOTH "), "both")
        self.assertEqual(normalize_strategy_mode("Trend_Only"), "trend_only")

    def test_invalid_falls_back_to_mr_only(self):
        self.assertEqual(normalize_strategy_mode("banana"), "mr_only")
        self.assertEqual(normalize_strategy_mode(None), "mr_only")
        self.assertEqual(normalize_strategy_mode(""), "mr_only")


class FilterByModeTests(unittest.TestCase):
    def setUp(self):
        self.mr = {"symbol": "SPY", "direction": "LONG"}
        self.trend = {
            "symbol": "QQQ",
            "direction": "LONG",
            "strategy": TREND_DONCHIAN_STRATEGY,
        }
        self.pool = [self.mr, self.trend]

    def test_mr_only_drops_trend(self):
        self.assertEqual(filter_alerts_by_mode(self.pool, "mr_only"), [self.mr])

    def test_trend_only_drops_mr(self):
        self.assertEqual(filter_alerts_by_mode(self.pool, "trend_only"), [self.trend])

    def test_both_keeps_all(self):
        self.assertEqual(filter_alerts_by_mode(self.pool, "both"), self.pool)

    def test_invalid_mode_falls_back_to_mr_only(self):
        self.assertEqual(filter_alerts_by_mode(self.pool, "junk"), [self.mr])

    def test_alert_strategy_tagging(self):
        self.assertEqual(alert_strategy(self.mr), "MR")
        self.assertEqual(alert_strategy(self.trend), TREND_DONCHIAN_STRATEGY)
        self.assertEqual(alert_strategy({"strategy": "trend_donchian"}), TREND_DONCHIAN_STRATEGY)


class BracketPctsTests(unittest.TestCase):
    def test_trend_leg_uses_trend_bracket(self):
        alert = {"strategy": TREND_DONCHIAN_STRATEGY}
        self.assertEqual(bracket_pcts_for_alert(alert, 0.30, 0.30, 0.0), (0.40, 0.60, 0.30))

    def test_mr_leg_uses_settings_bracket(self):
        self.assertEqual(bracket_pcts_for_alert({}, 0.30, 0.30, 0.0), (0.30, 0.30, 0.0))


class DailyLossUsdTests(unittest.TestCase):
    def test_guardrail_token_at_600(self):
        allowed, reason = guardrail_decision(**_clean_kwargs(daily_pnl=-600.0))
        self.assertFalse(allowed)
        self.assertTrue(reason.startswith("SKIP_DAILY_LOSS_LIMIT"), reason)
        allowed, _reason = guardrail_decision(**_clean_kwargs(daily_pnl=-599.99))
        self.assertTrue(allowed)

    def test_alias_spellings_drive_usd_value(self):
        self.assertEqual(coerce_settings({"max_daily_loss": 250})["MAX_DAILY_LOSS_USD"], 250.0)
        self.assertEqual(coerce_settings({"MAX_DAILY_LOSS": 700})["MAX_DAILY_LOSS_USD"], 700.0)
        cleaned = coerce_settings({"MAX_DAILY_LOSS_USD": 650})
        self.assertEqual(cleaned["MAX_DAILY_LOSS"], 650.0)
        self.assertEqual(cleaned["max_daily_loss_usd"], 650.0)

    def test_mode_and_trend_adx_validation(self):
        base = load_settings()
        with self.assertRaises(ValueError):
            validate_settings({**base, "STRATEGY_MODE": "banana"})
        self.assertEqual(
            validate_settings({**base, "STRATEGY_MODE": "Trend_Only"})["STRATEGY_MODE"],
            "trend_only",
        )
        # Absent keys default tolerantly (rollout safety), even strict.
        stripped = {
            k: v for k, v in base.items()
            if k not in ("STRATEGY_MODE", "strategy_mode", "TREND_ADX_MIN", "trend_adx_min")
        }
        cleaned = validate_settings(stripped)
        self.assertEqual(cleaned["STRATEGY_MODE"], "mr_only")
        self.assertEqual(cleaned["TREND_ADX_MIN"], 30.0)
        with self.assertRaises(ValueError):
            validate_settings({**base, "TREND_ADX_MIN": 140})


class DonchianLiveAlertTests(unittest.TestCase):
    def _ramp_frame(self, bars=900):
        minutes = pd.date_range(
            "2026-06-01 08:30", periods=bars, freq="1min", tz="America/Chicago"
        )
        price = 6000.0 + np.arange(bars) * 1.0
        return pd.DataFrame(
            {
                "date": minutes.tz_convert("UTC"),
                "open": price,
                "high": price + 0.5,
                "low": price - 0.5,
                "close": price + 0.2,
            }
        )

    def test_latest_only_trend_tagged_alert(self):
        alerts = donchian_alerts({"SPY": self._ramp_frame()}, adx_min=30.0)
        self.assertEqual(len(alerts), 1)
        alert = alerts[0]
        self.assertEqual(alert["strategy"], TREND_DONCHIAN_STRATEGY)
        self.assertEqual(alert["direction"], "LONG")
        self.assertEqual(alert["score"], 3)
        self.assertIn("close_ns", alert)

    def test_impossible_adx_floor_suppresses(self):
        self.assertEqual(donchian_alerts({"SPY": self._ramp_frame()}, adx_min=101.0), [])


class ConsiderTrendBypassTests(unittest.TestCase):
    def _trader(self):
        trader = PaperTrader()
        trader._entry_flat_block = lambda symbol: None
        trader._positions = lambda: {}
        trader._pending_counts = lambda: {}
        trader._live_adx15 = lambda symbol, alert=None: 40.0
        trader._live_atr15_pct = lambda symbol, alert=None: 0.5
        trader._live_trend5 = lambda symbol: None
        trader.cooldown_remaining_seconds = lambda symbol, now=None: 0.0
        trader._concurrent_open_count = lambda: 0
        trader._open_blackout_start = "08:30"
        trader._open_blackout_end = "08:50"
        trader._session_windows = [("08:50", "11:30")]
        trader._adx15_max_threshold = 25.0
        trader._min_atr15_pct = 0.15
        trader._max_loss = 600.0
        captured = {}

        def fake_submit(symbol, side, prices, now, **kwargs):
            captured.update(kwargs)
            captured["prices"] = prices
            return "submitted-stub"

        trader._submit_bracket = fake_submit
        return trader, captured

    def _alert(self, *, trend):
        alert = {
            "symbol": "SPY",
            "direction": "LONG",
            "reference_price": 6000.0,
            "bar_time": datetime.now(CT),
            "score": 3,
        }
        if trend:
            alert["strategy"] = TREND_DONCHIAN_STRATEGY
        return alert

    def test_trend_alert_bypasses_mr_chop_gate_with_trend_bracket(self):
        trader, captured = self._trader()
        now = datetime.now(CT).replace(hour=12, minute=0, second=0, microsecond=0)
        # 12:00 CT is inside the lunch gap of the MR session windows and
        # ADX hint 40 would trip the MR chop gate; trend legs use the
        # full RTH window + detector regime instead.
        alert = self._alert(trend=True)
        alert["bar_time"] = now
        line = trader._consider("SPY", "BUY", alert, now, 0.0)
        self.assertEqual(line, "submitted-stub")
        self.assertEqual(captured.get("strategy_tag"), TREND_DONCHIAN_STRATEGY)
        self.assertEqual(captured.get("stop_pct"), 0.40)
        self.assertEqual(captured.get("trail_pct"), 0.30)

    def test_mr_alert_still_blocked_by_chop_gate(self):
        trader, _captured = self._trader()
        now = datetime.now(CT).replace(hour=10, minute=0, second=0, microsecond=0)
        alert = self._alert(trend=False)
        alert["bar_time"] = now
        line = trader._consider("SPY", "BUY", alert, now, 0.0)
        self.assertIsNotNone(line)
        self.assertIn("SKIP_ADX_REGIME", line)
        self.assertTrue(line.endswith("[MR]"), line)


class DashboardModeEndpointTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "settings.json"
        self.path.write_text(Path(settings_store.SETTINGS_PATH).read_text())
        patcher = mock.patch.object(settings_store, "SETTINGS_PATH", self.path)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.directory.cleanup)

    def test_endpoint_saves_mode_immediately(self):
        out = web_dashboard.api_strategy_mode({"mode": "trend_only"})
        self.assertTrue(out["ok"])
        self.assertEqual(out["strategy_mode"], "trend_only")
        saved = json.loads(self.path.read_text())
        self.assertEqual(saved.get("STRATEGY_MODE"), "trend_only")
        self.assertEqual(saved.get("strategy_mode"), "trend_only")

    def test_endpoint_accepts_strategy_mode_spelling(self):
        out = web_dashboard.api_strategy_mode({"strategy_mode": "MR_ONLY"})
        self.assertEqual(out["strategy_mode"], "mr_only")

    def test_endpoint_rejects_invalid_and_leaves_file(self):
        before = self.path.read_text()
        with self.assertRaises(HTTPException) as ctx:
            web_dashboard.api_strategy_mode({"mode": "banana"})
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(self.path.read_text(), before)

    def test_state_exposes_mode_and_risk_fields(self):
        state = web_dashboard.api_state()
        self.assertEqual(state.get("strategy_mode"), "both")  # seeded from real file
        self.assertEqual(state.get("trend_adx_min"), 30.0)
        self.assertEqual((state.get("daily_loss") or {}).get("limit_usd"), 600.0)
        self.assertIn("drawdown_pct", state.get("risk_shield") or {})


if __name__ == "__main__":
    unittest.main()
