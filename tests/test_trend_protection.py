"""Trend-protection filters: opening blackout, 2-strike lockout, 5m EMA slope.

Pure helpers and the trader entry funnel only -- no broker socket. The
fake IB below mirrors tests/test_eod_and_guards (flat book, no fills);
blocked-path assertions also verify no order was placed.
"""

import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from indicators import atr_last, atr_series, ema_slope, ema_slope_blocked, trend5_metrics
from settings_store import coerce_settings, validate_settings
from signals import _atr15_pct_value, evaluate_frame
from trader import (
    PaperTrader,
    adx_regime_reason,
    low_atr_regime_reason,
    directional_strike_state,
    guardrail_decision,
    in_open_blackout,
    in_session_windows,
    open_blackout_reason,
    session_window_reason,
    session_windows_from,
    strike_lockout_reason,
    trend_slope_reason,
)

CT = ZoneInfo("America/Chicago")
ET = ZoneInfo("America/New_York")
DAY = datetime(2026, 12, 14, tzinfo=CT)  # Monday


def at(hour, minute, day=14):
    return datetime(2026, 12, day, hour, minute, tzinfo=CT)


class OpenBlackoutTests(unittest.TestCase):
    def test_boundaries_are_half_open_at_minute_granularity(self):
        self.assertFalse(in_open_blackout(at(8, 29)))
        self.assertTrue(in_open_blackout(at(8, 30)))
        self.assertTrue(in_open_blackout(at(8, 49)))
        self.assertFalse(in_open_blackout(at(8, 50)))
        self.assertFalse(in_open_blackout(at(9, 0)))

    def test_accepts_other_timezones(self):
        # 09:30 ET in December (EST) is 08:30 CT: blacked out.
        self.assertTrue(in_open_blackout(datetime(2026, 12, 14, 9, 30, tzinfo=ET)))
        # 09:50 ET is 08:50 CT: tradable again.
        self.assertFalse(in_open_blackout(datetime(2026, 12, 14, 9, 50, tzinfo=ET)))

    def test_custom_window_and_disabled(self):
        self.assertTrue(in_open_blackout(at(9, 15), "09:00", "09:30"))
        self.assertFalse(in_open_blackout(at(9, 30), "09:00", "09:30"))
        self.assertFalse(in_open_blackout(at(8, 35), "", ""))
        self.assertFalse(in_open_blackout(at(8, 35), None, None))
        self.assertFalse(in_open_blackout(at(8, 35), "08:50", "08:30"))

    def test_reason_token(self):
        reason = open_blackout_reason(at(8, 45))
        self.assertIsNotNone(reason)
        self.assertIn("SKIP_OPEN_BLACKOUT", reason)
        self.assertIn("08:30-08:50", reason)
        self.assertIsNone(open_blackout_reason(at(8, 50)))


def _decision(**overrides):
    params = dict(
        symbol="SPY",
        side="BUY",
        quantity=3,
        max_shares=3,
        position_qty=0.0,
        pending_entries=0,
        max_positions=1,
        last_order_at=None,
        now=1_000.0,
        cooldown_seconds=300,
        daily_pnl=0.0,
        max_daily_loss=500.0,
        halted=False,
        fresh=True,
        score=4,
    )
    params.update(overrides)
    return guardrail_decision(**params)


class TrendGuardrailTests(unittest.TestCase):
    def test_blackout_reason_blocks_before_rth_window(self):
        allowed, reason = _decision(
            rth_open=False,
            open_blackout_reason="SKIP_OPEN_BLACKOUT: entries blocked 08:30-08:50 CT",
        )
        self.assertFalse(allowed)
        self.assertIn("SKIP_OPEN_BLACKOUT", reason)

    def test_strike_reason_blocks_only_that_direction(self):
        reason = "SKIP_2STRIKE_LOCKOUT: SHORT locked for today"
        allowed, text = _decision(side="SELL", strike_lockout_reason=reason)
        self.assertFalse(allowed)
        self.assertIn("SKIP_2STRIKE_LOCKOUT", text)
        allowed, text = _decision(side="BUY", strike_lockout_reason=None)
        self.assertTrue(allowed, text)

    def test_slope_reason_blocks(self):
        allowed, text = _decision(
            ema_slope_reason="SKIP_EMA_SLOPE: LONG blocked"
        )
        self.assertFalse(allowed)
        self.assertIn("SKIP_EMA_SLOPE", text)

    def test_defaults_allow(self):
        allowed, text = _decision()
        self.assertTrue(allowed, text)
        self.assertEqual(text, "ok")


def _closed(symbol, direction, pnl, closed_at, status="CLOSED"):
    return {
        "symbol": symbol,
        "side": "SELL" if direction == "SHORT" else "BUY",
        "direction": direction,
        "status": status,
        "closed_at": closed_at,
        "pnl": pnl,
    }


# ET stamps on 2026-12-14 morning == same CT date.
T1 = "2026-12-14T09:05:00-05:00"
T2 = "2026-12-14T09:40:00-05:00"
T3 = "2026-12-14T10:15:00-05:00"
Y1 = "2026-12-11T10:00:00-05:00"  # prior Friday


class DirectionalStrikeTests(unittest.TestCase):
    def test_two_short_losses_across_symbols_lock_short_only(self):
        trades = [_closed("SPY", "SHORT", -30.0, T1), _closed("QQQ", "SHORT", -12.0, T2)]
        state = directional_strike_state(trades, now=at(11, 0))
        self.assertTrue(state["SHORT"]["locked"])
        self.assertEqual(state["SHORT"]["consecutive_losses"], 2)
        self.assertFalse(state["LONG"]["locked"])
        self.assertEqual(state["LONG"]["consecutive_losses"], 0)
        reason = strike_lockout_reason(state, "SHORT")
        self.assertIn("SKIP_2STRIKE_LOCKOUT", reason)
        self.assertIsNone(strike_lockout_reason(state, "LONG"))

    def test_win_resets_counter_before_lockout(self):
        trades = [
            _closed("SPY", "SHORT", -30.0, T1),
            _closed("QQQ", "SHORT", 18.0, T2),
            _closed("IWM", "SHORT", -9.0, T3),
        ]
        state = directional_strike_state(trades, now=at(11, 0))
        self.assertFalse(state["SHORT"]["locked"])
        self.assertEqual(state["SHORT"]["consecutive_losses"], 1)

    def test_scratch_close_counts_as_win_reset(self):
        trades = [_closed("SPY", "LONG", -5.0, T1), _closed("SPY", "LONG", 0.0, T2)]
        state = directional_strike_state(trades, now=at(11, 0))
        self.assertEqual(state["LONG"]["consecutive_losses"], 0)
        self.assertFalse(state["LONG"]["locked"])

    def test_lock_persists_after_later_win_until_next_day(self):
        trades = [
            _closed("SPY", "SHORT", -30.0, T1),
            _closed("QQQ", "SHORT", -12.0, T2),
            _closed("IWM", "SHORT", 25.0, T3),  # opened before the lockout
        ]
        state = directional_strike_state(trades, now=at(11, 0))
        self.assertTrue(state["SHORT"]["locked"])
        self.assertEqual(state["SHORT"]["consecutive_losses"], 0)
        # Next Chicago day: yesterday's strikes no longer count.
        next_day = directional_strike_state(trades, now=at(9, 0, day=15))
        self.assertFalse(next_day["SHORT"]["locked"])
        self.assertEqual(next_day["SHORT"]["consecutive_losses"], 0)

    def test_yesterday_open_and_unparsable_trades_ignored(self):
        trades = [
            _closed("SPY", "SHORT", -30.0, Y1),
            _closed("QQQ", "SHORT", -12.0, T1, status="OPEN"),
            _closed("IWM", "SHORT", -3.0, "not-a-date"),
        ]
        state = directional_strike_state(trades, now=at(11, 0))
        self.assertEqual(state["SHORT"]["consecutive_losses"], 0)
        self.assertFalse(state["SHORT"]["locked"])

    def test_side_fallback_when_direction_missing(self):
        trade = _closed("SPY", "SHORT", -30.0, T1)
        del trade["direction"]
        state = directional_strike_state([trade, _closed("QQQ", "SHORT", -1.0, T2)], now=at(11, 0))
        self.assertTrue(state["SHORT"]["locked"])


class IndicatorTests(unittest.TestCase):
    def test_atr_constant_range_bars(self):
        closes = [100.0] * 20
        highs = [101.0] * 20
        lows = [99.0] * 20
        self.assertAlmostEqual(atr_series(highs, lows, closes, 14)[13], 2.0)
        self.assertAlmostEqual(atr_series(highs, lows, closes, 14)[-1], 2.0)

    def test_atr_true_range_uses_prior_close(self):
        # TR: 1.0, max(1, |12-9.5|, |11-9.5|)=2.5, max(1, |12-11|, 0)=1.0
        highs = [10.0, 12.0, 12.0]
        lows = [9.0, 11.0, 11.0]
        closes = [9.5, 11.0, 11.5]
        series = atr_series(highs, lows, closes, period=2)
        self.assertAlmostEqual(series[1], 1.75)
        self.assertAlmostEqual(series[2], 1.375)

    def test_atr_insufficient_history(self):
        self.assertIsNone(atr_last([101.0] * 5, [99.0] * 5, [100.0] * 5, period=14))

    def test_ema_slope_constant_and_ramp(self):
        self.assertAlmostEqual(ema_slope([100.0] * 40), 0.0)
        ramp = [100.0 + i for i in range(100)]
        self.assertAlmostEqual(ema_slope(ramp), 1.0, delta=0.02)
        falling = [200.0 - i for i in range(100)]
        self.assertAlmostEqual(ema_slope(falling), -1.0, delta=0.02)

    def test_trend5_metrics_completed_bars_only(self):
        closes = [100.0 + i for i in range(30)]
        highs = [c + 0.5 for c in closes]
        lows = [c - 0.5 for c in closes]
        metrics = trend5_metrics(closes, highs, lows)
        self.assertIsNotNone(metrics)
        self.assertGreater(metrics["slope"], 0)
        self.assertIsNotNone(metrics["atr14"])
        # Dropping a forming final bar matches metrics on the truncated series.
        dropped = trend5_metrics(closes, highs, lows, drop_last=True)
        truncated = trend5_metrics(closes[:-1], highs[:-1], lows[:-1])
        self.assertEqual(dropped, truncated)

    def test_trend5_metrics_insufficient_history(self):
        closes = [100.0 + i for i in range(10)]
        self.assertIsNone(trend5_metrics(closes, closes, closes))

    def test_ema_slope_blocked_matrix(self):
        # SHORT: slope strictly above 0.20*ATR and price above EMA20.
        self.assertTrue(ema_slope_blocked("SHORT", 101.0, 100.0, 3.0, 10.0, 0.20))
        self.assertFalse(ema_slope_blocked("SHORT", 101.0, 100.0, 2.0, 10.0, 0.20))
        self.assertFalse(ema_slope_blocked("SHORT", 100.0, 100.0, 3.0, 10.0, 0.20))
        self.assertFalse(ema_slope_blocked("SHORT", 99.0, 100.0, 3.0, 10.0, 0.20))
        # LONG mirrors.
        self.assertTrue(ema_slope_blocked("LONG", 99.0, 100.0, -3.0, 10.0, 0.20))
        self.assertFalse(ema_slope_blocked("LONG", 99.0, 100.0, -2.0, 10.0, 0.20))
        self.assertFalse(ema_slope_blocked("LONG", 101.0, 100.0, -3.0, 10.0, 0.20))
        # Opposite trend never blocks; missing data fails open.
        self.assertFalse(ema_slope_blocked("LONG", 101.0, 100.0, 3.0, 10.0, 0.20))
        self.assertFalse(ema_slope_blocked("SHORT", 101.0, None, 3.0, 10.0, 0.20))
        self.assertFalse(ema_slope_blocked("SHORT", None, 100.0, 3.0, 10.0, 0.20))
        self.assertFalse(ema_slope_blocked("SHORT", 101.0, 100.0, 3.0, 0.0, 0.20))
        # A tighter multiplier blocks where the default allows.
        self.assertTrue(ema_slope_blocked("SHORT", 101.0, 100.0, 1.5, 10.0, 0.10))


class SlopeReasonTests(unittest.TestCase):
    def test_short_and_long_reasons_carry_token(self):
        up = {"ema20": 6000.0, "slope": 3.0, "atr14": 10.0}
        reason = trend_slope_reason("SHORT", 6010.0, up, 0.20)
        self.assertIn("SKIP_EMA_SLOPE", reason)
        self.assertIn("SHORT", reason)
        down = {"ema20": 6000.0, "slope": -3.0, "atr14": 10.0}
        reason = trend_slope_reason("LONG", 5990.0, down, 0.20)
        self.assertIn("SKIP_EMA_SLOPE", reason)
        self.assertIn("LONG", reason)

    def test_allowed_directions_and_missing_metrics(self):
        up = {"ema20": 6000.0, "slope": 3.0, "atr14": 10.0}
        self.assertIsNone(trend_slope_reason("LONG", 6010.0, up, 0.20))
        self.assertIsNone(trend_slope_reason("SHORT", 5990.0, up, 0.20))
        self.assertIsNone(trend_slope_reason("SHORT", 6010.0, None, 0.20))
        self.assertIsNone(trend_slope_reason("SHORT", 6010.0, {"ema20": 6000.0}, 0.20))


class SettingsTrendTests(unittest.TestCase):
    def test_defaults_and_aliases(self):
        loaded = coerce_settings({})
        self.assertEqual(loaded["OPEN_BLACKOUT_START_CT"], "08:30")
        self.assertEqual(loaded["OPEN_BLACKOUT_END_CT"], "08:50")
        self.assertEqual(loaded["EMA_SLOPE_ATR_MULTIPLIER"], 0.2)
        loaded = coerce_settings({"ema_slope_multiplier": 0.35})
        self.assertEqual(loaded["EMA_SLOPE_ATR_MULTIPLIER"], 0.35)
        self.assertEqual(loaded["slope_atr_multiplier"], 0.35)
        loaded = coerce_settings({"blackout_start_ct": "08:30", "blackout_end_ct": "08:45"})
        self.assertEqual(loaded["OPEN_BLACKOUT_END_CT"], "08:45")

    def test_strict_rejects_bad_values_and_coerce_falls_back(self):
        complete = coerce_settings({})
        with self.assertRaises(ValueError):
            validate_settings({**complete, "EMA_SLOPE_ATR_MULTIPLIER": -0.1})
        with self.assertRaises(ValueError):
            validate_settings(
                {**complete, "OPEN_BLACKOUT_START_CT": "08:50", "OPEN_BLACKOUT_END_CT": "08:30"}
            )
        loaded = coerce_settings({**complete, "EMA_SLOPE_ATR_MULTIPLIER": -1})
        self.assertEqual(loaded["EMA_SLOPE_ATR_MULTIPLIER"], 0.2)


class EvaluateFrameTrendTests(unittest.TestCase):
    def _frame(self, bars=30):
        dates = pd.date_range("2026-12-14 14:00", periods=bars, freq="5min", tz="UTC")
        closes = [6000.0 + i for i in range(bars)]
        return pd.DataFrame(
            {
                "date": dates,
                "open": closes,
                "high": [c + 0.5 for c in closes],
                "low": [c - 0.5 for c in closes],
                "close": closes,
            }
        )

    def test_5m_reading_carries_completed_bar_metrics(self):
        frame = self._frame()
        last_open = frame["date"].iloc[-1]
        # Inside the final bar: forming, so metrics drop it.
        reading = evaluate_frame(frame, 5, now=last_open + pd.Timedelta(minutes=2))
        self.assertIsNotNone(reading["ema20_5m"])
        expected = trend5_metrics(
            frame["close"].tolist(),
            frame["high"].tolist(),
            frame["low"].tolist(),
            drop_last=True,
        )
        self.assertAlmostEqual(reading["ema20_5m"], expected["ema20"], places=6)
        self.assertAlmostEqual(reading["ema20_slope_5m"], expected["slope"], places=6)
        self.assertAlmostEqual(reading["atr14_5m"], expected["atr14"], places=6)

    def test_1m_reading_has_no_trend5_fields(self):
        frame = self._frame()
        reading = evaluate_frame(frame, 1, now=frame["date"].iloc[-1] + pd.Timedelta(minutes=1))
        self.assertIsNone(reading["ema20_5m"])


class RegimeGateTests(unittest.TestCase):
    WINDOWS = [("08:50", "11:30"), ("13:30", "14:45")]

    def test_morning_afternoon_boundaries_inclusive(self):
        for hour, minute, expected in [
            (8, 49, False),
            (8, 50, True),
            (11, 30, True),
            (11, 31, False),
            (12, 0, False),
            (13, 29, False),
            (13, 30, True),
            (14, 45, True),
            (14, 46, False),
        ]:
            self.assertEqual(
                in_session_windows(at(hour, minute), self.WINDOWS), expected, (hour, minute)
            )
        reason = session_window_reason(at(12, 0), self.WINDOWS)
        self.assertIsNotNone(reason)
        self.assertIn("SKIP_SESSION_WINDOW", reason)
        self.assertIsNone(session_window_reason(at(10, 0), self.WINDOWS))
        self.assertIsNone(session_window_reason(at(12, 0), []))

    def test_session_windows_from_settings(self):
        self.assertEqual(
            session_windows_from(
                {"SESSION_WINDOWS": [["08:50", "11:30"], ["13:30", "14:45"]]}
            ),
            self.WINDOWS,
        )
        self.assertEqual(session_windows_from({}), [])
        self.assertEqual(session_windows_from(None), [])

    def test_adx_gate_boundaries(self):
        self.assertIsNone(adx_regime_reason(24.9, 25.0))
        blocked = adx_regime_reason(25.0, 25.0)
        self.assertIsNotNone(blocked)
        self.assertIn("SKIP_ADX_REGIME", blocked)
        unavailable = adx_regime_reason(None, 25.0)
        self.assertIn("SKIP_ADX_REGIME", unavailable)
        self.assertIn("unavailable", unavailable)
        self.assertIsNone(adx_regime_reason(None, 0))  # threshold 0 disables
        self.assertIsNone(adx_regime_reason(40.0, 0))
        self.assertIsNone(adx_regime_reason(40.0, None))

    def test_guardrail_tokens_and_precedence(self):
        allowed, reason = _decision(
            session_window_reason="SKIP_SESSION_WINDOW: outside session windows",
            strike_lockout_reason="SKIP_2STRIKE_LOCKOUT: LONG locked",
        )
        self.assertFalse(allowed)
        self.assertIn("SKIP_SESSION_WINDOW", reason)
        allowed, reason = _decision(
            adx_regime_reason="SKIP_ADX_REGIME: ADX15 30.0 >= 25 chop gate",
            strike_lockout_reason="SKIP_2STRIKE_LOCKOUT: LONG locked",
        )
        self.assertFalse(allowed)
        self.assertIn("SKIP_ADX_REGIME", reason)


class TraderIntegrationTests(unittest.TestCase):
    """_consider wiring: each filter blocks with its SKIP_* token."""

    class _FakeIB:
        def __init__(self):
            self.trades = []

        def isConnected(self):
            return True

        def positions(self):
            return []

        def openTrades(self):
            return []

        def sleep(self, _s):
            return None

        def placeOrder(self, contract, order):
            self.trades.append(order)
            raise AssertionError("blocked entries must never reach placeOrder")

    def _trader(self, directory):
        trader = PaperTrader(
            journal_path=Path(directory) / "trade_journal.json",
            cooldown_path=Path(directory) / "cooldown_state.json",
        )
        trader.ib = self._FakeIB()
        trader.account = "DU1"
        trader._max_shares = 3
        trader._stop_pct = 0.12
        trader._target_pct = 0.24
        trader._halted = False
        return trader

    def _alert(self, moment, direction="LONG", reference=6000.0):
        return {
            "symbol": "SPY",
            "direction": direction,
            "score": 3,
            "reference_price": reference,
            "bar_time": pd.Timestamp(moment - timedelta(seconds=20)),
        }

    def test_blackout_blocks_inside_rth_window_at_0847(self):
        # RTH opens 08:45 in settings, but the blackout runs to 08:50.
        with tempfile.TemporaryDirectory() as tmp:
            trader = self._trader(tmp)
            moment = at(8, 47)
            line = trader._consider("SPY", "BUY", self._alert(moment), moment, 0.0)
            self.assertIn("SKIP_OPEN_BLACKOUT", line)
            self.assertEqual(trader.ib.trades, [])

    def test_strike_lockout_blocks_short_but_long_reason_is_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader = self._trader(tmp)
            trader._trades = [
                _closed("SPY", "SHORT", -30.0, T1),
                _closed("QQQ", "SHORT", -12.0, T2),
            ]
            moment = at(10, 0)
            line = trader._consider(
                "SPY", "SELL", self._alert(moment, direction="SHORT"), moment, 0.0
            )
            self.assertIn("SKIP_2STRIKE_LOCKOUT", line)
            self.assertEqual(trader.ib.trades, [])
            state = directional_strike_state(trader._trades, now=moment)
            self.assertIsNone(strike_lockout_reason(state, "LONG"))

    def test_ema_slope_blocks_countertrend_short(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader = self._trader(tmp)
            trader.trend5_provider = {
                "SPY": {"ema20": 6000.0, "slope": 3.0, "atr14": 10.0}
            }
            moment = at(10, 0)
            line = trader._consider(
                "SPY",
                "SELL",
                self._alert(moment, direction="SHORT", reference=6010.0),
                moment,
                0.0,
            )
            self.assertIn("SKIP_EMA_SLOPE", line)
            self.assertEqual(trader.ib.trades, [])

    def _regime_trader(self, directory):
        trader = self._trader(directory)
        trader._session_windows = [("08:50", "11:30"), ("13:30", "14:45")]
        trader._adx15_max_threshold = 25.0
        # Quantity sentinel: once both regime gates pass, the decision
        # stops at the max-shares check instead of reaching placeOrder.
        trader._max_shares = 1
        return trader

    def test_session_window_blocks_midday(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader = self._regime_trader(tmp)
            trader._adx15_hints = {"SPY": 10.0}
            moment = at(12, 0)
            line = trader._consider("SPY", "BUY", self._alert(moment), moment, 0.0)
            self.assertIn("SKIP_SESSION_WINDOW", line)
            self.assertEqual(trader.ib.trades, [])

    def test_adx_gate_blocks_hot_and_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader = self._regime_trader(tmp)
            moment = at(10, 0)
            trader._adx15_hints = {"SPY": 30.0}
            line = trader._consider("SPY", "BUY", self._alert(moment), moment, 0.0)
            self.assertIn("SKIP_ADX_REGIME", line)
            self.assertEqual(trader.ib.trades, [])
            trader._adx15_hints = {}
            line = trader._consider("SPY", "BUY", self._alert(moment), moment, 0.0)
            self.assertIn("SKIP_ADX_REGIME", line)
            self.assertIn("unavailable", line)
            self.assertEqual(trader.ib.trades, [])

    def test_regime_pass_reaches_quantity_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader = self._regime_trader(tmp)
            trader._adx15_hints = {"SPY": 24.9}
            moment = at(10, 0)
            line = trader._consider("SPY", "BUY", self._alert(moment), moment, 0.0)
            self.assertNotIn("SKIP_SESSION_WINDOW", line)
            self.assertNotIn("SKIP_ADX_REGIME", line)
            self.assertIn("exactly 3", line)
            self.assertEqual(trader.ib.trades, [])

    def test_low_atr_gate_blocks_quiet_and_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader = self._regime_trader(tmp)
            trader._min_atr15_pct = 0.15
            trader._adx15_hints = {"SPY": 10.0}
            moment = at(10, 0)
            trader._atr15_pct_hints = {"SPY": 0.10}
            line = trader._consider("SPY", "BUY", self._alert(moment), moment, 0.0)
            self.assertIn("SKIP_LOW_ATR_REGIME", line)
            self.assertEqual(trader.ib.trades, [])
            trader._atr15_pct_hints = {}
            line = trader._consider("SPY", "BUY", self._alert(moment), moment, 0.0)
            self.assertIn("SKIP_LOW_ATR_REGIME", line)
            self.assertIn("unavailable", line)
            self.assertEqual(trader.ib.trades, [])
            trader._atr15_pct_hints = {"SPY": 0.21}
            line = trader._consider("SPY", "BUY", self._alert(moment), moment, 0.0)
            self.assertNotIn("SKIP_LOW_ATR_REGIME", line)
            self.assertIn("exactly 3", line)
            self.assertEqual(trader.ib.trades, [])

    def test_low_atr_regime_reason_boundaries(self):
        self.assertIsNone(low_atr_regime_reason(0.15, 0.15))
        self.assertIn("SKIP_LOW_ATR_REGIME", low_atr_regime_reason(0.149, 0.15))
        self.assertIn("unavailable", low_atr_regime_reason(None, 0.15))
        self.assertIsNone(low_atr_regime_reason(0.01, 0.0))
        self.assertIsNone(low_atr_regime_reason(None, 0.0))

    def test_atr15_pct_value_completed_buckets_only(self):
        start = pd.Timestamp("2026-12-14 13:00:00", tz="UTC")
        closes = [6000.0 + index * 0.25 for index in range(400)]
        frame = pd.DataFrame(
            {
                "date": [start + pd.Timedelta(minutes=index) for index in range(400)],
                "open": [close - 1.0 for close in closes],
                "high": [close + 2.0 for close in closes],
                "low": [close - 2.0 for close in closes],
                "close": closes,
            }
        )
        value = _atr15_pct_value(frame)
        self.assertIsNotNone(value)
        self.assertGreater(value, 0.0)
        self.assertIsNone(_atr15_pct_value(frame, now=start + pd.Timedelta(minutes=5)))
        self.assertIsNone(_atr15_pct_value(None))

    def test_ema_slope_toggle_off_skips_slope_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader = self._regime_trader(tmp)
            trader.trend5_provider = {
                "SPY": {"ema20": 6000.0, "slope": 3.0, "atr14": 10.0}
            }
            trader._adx15_hints = {"SPY": 10.0}
            moment = at(10, 0)
            alert = self._alert(moment, direction="SHORT", reference=6010.0)
            trader._enable_ema_slope_filter = True
            blocked = trader._consider("SPY", "SELL", alert, moment, 0.0)
            self.assertIn("SKIP_EMA_SLOPE", blocked)
            trader._enable_ema_slope_filter = False
            passed = trader._consider("SPY", "SELL", alert, moment, 0.0)
            self.assertNotIn("SKIP_EMA_SLOPE", passed)
            self.assertIn("exactly 3", passed)
            self.assertEqual(trader.ib.trades, [])

    def test_live_trend5_fail_open_without_data(self):
        # No provider, no hints, data feed not connected in tests: the
        # lookup must return None (and never open a socket) so the slope
        # guard fails open instead of blocking on missing data.
        with tempfile.TemporaryDirectory() as tmp:
            trader = self._trader(tmp)
            self.assertIsNone(trader._live_trend5("SPY"))
            trader._trend5_hints = {"SPY": {"ema20": 6000.0, "slope": 1.0, "atr14": 5.0}}
            self.assertEqual(
                trader._live_trend5("SPY"),
                {"ema20": 6000.0, "slope": 1.0, "atr14": 5.0},
            )
            trader.trend5_provider = {"SPY": {"ema20": -1.0, "slope": 1.0, "atr14": 5.0}}
            self.assertIsNone(trader._live_trend5("SPY"))


if __name__ == "__main__":
    unittest.main()
