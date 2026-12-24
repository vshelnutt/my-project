"""Trend detector bundles, trend simulator caps, MR spec pin. Offline only."""

import unittest
from datetime import datetime

import numpy as np
import pandas as pd

from backtest import (
    REGIME_MORNING_AFTERNOON_WINDOWS,
    Bar,
    Step,
    _trend_period_stats,
    promoted_guard_mode,
    simulate_portfolio,
    simulate_trend,
)
from config import TRADE_SYMBOLS
from regime import CRASH_STRESS, DEAD_TAPE, RANGING, TRENDING
from settings_store import load_settings
from strategies.mean_reversion import MR_BRACKET, PROMOTED_MR
from strategies.trend_following import (
    T1_ORB15,
    T1_ORB30,
    T2_EMA_PULLBACK,
    T3_DONCHIAN,
    T4_VWAP,
    build_symbol_series,
    candidate_signals,
    donchian_signals,
    ema_pullback_signals,
    orb_signals,
    passes_walk_forward,
    vwap_continuation_signals,
)

CT = pd.Timestamp("2026-06-01", tz="America/Chicago")
DAY = datetime(2026, 6, 1).toordinal()


def _ns(text: str) -> int:
    return int(pd.Timestamp(text, tz="America/Chicago").value)


def make_series(
    *,
    symbol="SPY",
    n1=120,
    n15=12,
    n5=40,
    regime=TRENDING,
    trend="UP",
    slope=1.0,
    close1=None,
    high1=None,
    low1=None,
    close5=None,
    high5=None,
    low5=None,
    ema20_5=None,
    rsi5=None,
    vwap1=None,
    sigma1=None,
    vwap_count1=None,
    adx15_value=30.0,
) -> dict:
    """Hand-built detector bundle on 2026-06-01 (CDT) from 08:30 CT."""
    start1 = _ns("2026-06-01 08:30")
    opens1 = start1 + np.arange(n1) * 60_000_000_000
    closes15 = _ns("2026-06-01 08:45") + np.arange(n15) * 15 * 60_000_000_000
    start5 = start1
    opens5 = start5 + np.arange(n5) * 5 * 60_000_000_000
    base1 = np.full(n1, 100.0) if close1 is None else np.asarray(close1, dtype=float)
    bundle = {
        "symbol": symbol,
        "opens1_ns": opens1,
        "closes1_ns": opens1 + 60_000_000_000,
        "open1": base1.copy(),
        "high1": base1 + 0.5 if high1 is None else np.asarray(high1, dtype=float),
        "low1": base1 - 0.5 if low1 is None else np.asarray(low1, dtype=float),
        "close1": base1,
        "minute1": 510 + np.arange(n1),
        "day1": np.full(n1, DAY, dtype=np.int64),
        "vwap1": np.full(n1, 100.0) if vwap1 is None else np.asarray(vwap1, dtype=float),
        "sigma1": np.full(n1, 2.0) if sigma1 is None else np.asarray(sigma1, dtype=float),
        "vwap_count1": (
            np.full(n1, 99, dtype=np.int64)
            if vwap_count1 is None
            else np.asarray(vwap_count1, dtype=np.int64)
        ),
        "opens15_ns": closes15 - 15 * 60_000_000_000,
        "closes15_ns": closes15,
        "adx15": [float(adx15_value)] * n15,
        "atr15_pct": [0.5] * n15,
        "regime15": [regime] * n15,
        "trend15": [trend] * n15,
        "slope15": np.full(n15, slope, dtype=float),
        "opens5_ns": opens5,
        "closes5_ns": opens5 + 5 * 60_000_000_000,
        "high5": (
            np.full(n5, 100.5) if high5 is None else np.asarray(high5, dtype=float)
        ),
        "low5": (
            np.full(n5, 99.5) if low5 is None else np.asarray(low5, dtype=float)
        ),
        "close5": (
            np.full(n5, 100.0) if close5 is None else np.asarray(close5, dtype=float)
        ),
        "ema20_5": (
            [float("nan")] * n5 if ema20_5 is None else [float(v) for v in ema20_5]
        ),
        "rsi5": (
            np.full(n5, np.nan) if rsi5 is None else np.asarray(rsi5, dtype=float)
        ),
    }
    return bundle


class OrbDetectorTests(unittest.TestCase):
    def _orb_series(self, *, slope=1.0, regime=RANGING):
        # 08:30-08:44 range 99.5-100.5; 08:45-08:46 inside; 08:47 close 101 breakout.
        close1 = np.full(41, 100.0)
        close1[17] = 101.0  # 08:47 bar
        close1[32] = 101.0  # 09:02 bar (ORB30 breakout after its range)
        return make_series(
            n1=41, n5=12, close1=close1,
            high1=np.full(41, 100.5), low1=np.full(41, 99.5),
            slope=slope, regime=regime,
        )

    def test_orb15_fires_on_first_close_beyond_range(self):
        signals = orb_signals(self._orb_series(), 15)
        self.assertEqual(len(signals), 1)
        self.assertEqual(signals[0]["direction"], "LONG")
        self.assertEqual(signals[0]["strategy"], T1_ORB15)
        self.assertEqual(signals[0]["close_ns"], _ns("2026-06-01 08:48"))

    def test_orb30_uses_the_wider_opening_range(self):
        signals = orb_signals(self._orb_series(), 30)
        self.assertEqual(len(signals), 1)
        self.assertEqual(signals[0]["close_ns"], _ns("2026-06-01 09:03"))

    def test_slope_misalignment_suppresses_orb(self):
        self.assertEqual(orb_signals(self._orb_series(slope=-1.0), 15), [])

    def test_dead_tape_and_crash_suppress_orb(self):
        self.assertEqual(orb_signals(self._orb_series(regime=DEAD_TAPE), 15), [])
        self.assertEqual(orb_signals(self._orb_series(regime=CRASH_STRESS), 15), [])


class EmaPullbackDetectorTests(unittest.TestCase):
    def _ramp(self, *, trend="UP", regime=TRENDING):
        n5 = 40
        close5 = 100.0 + np.arange(n5) * 0.3
        ema20_5 = (close5 - 1.0).tolist()
        high5 = close5 + 0.2
        low5 = close5 - 0.2
        low5[30] = ema20_5[30] - 0.1  # dip through EMA20, close back above
        return make_series(
            n5=n5, close5=close5, high5=high5, low5=low5,
            ema20_5=ema20_5, trend=trend, regime=regime,
        )

    def test_touch_and_hold_fires_long_in_uptrend(self):
        signals = ema_pullback_signals(self._ramp())
        hits = [s for s in signals if s["close_ns"] == _ns("2026-06-01 11:05")]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["direction"], "LONG")
        self.assertEqual(hits[0]["strategy"], T2_EMA_PULLBACK)

    def test_wrong_15m_trend_suppresses(self):
        signals = ema_pullback_signals(self._ramp(trend="DOWN"))
        self.assertEqual([s for s in signals if s["direction"] == "LONG"], [])

    def test_ranging_regime_suppresses(self):
        self.assertEqual(ema_pullback_signals(self._ramp(regime=RANGING)), [])

    def test_rsi_recovery_leg_fires_without_touch(self):
        series = self._ramp()
        series["low5"] = series["close5"] - 0.2  # remove the touch
        series["rsi5"] = np.full(40, np.nan)
        series["rsi5"][29] = 44.0
        series["rsi5"][30] = 46.0
        signals = ema_pullback_signals(series)
        hits = [s for s in signals if s["close_ns"] == _ns("2026-06-01 11:05")]
        self.assertEqual(len(hits), 1)


class DonchianDetectorTests(unittest.TestCase):
    def test_fresh_cross_fires_once_on_flat_then_jump(self):
        n5 = 40
        close5 = np.full(n5, 100.0)
        close5[30] = 101.0
        high5 = close5 + 0.1
        low5 = close5 - 0.1
        series = make_series(n5=n5, close5=close5, high5=high5, low5=low5)
        signals = donchian_signals(series)
        self.assertEqual(len(signals), 1)
        self.assertEqual(signals[0]["direction"], "LONG")
        self.assertEqual(signals[0]["close_ns"], _ns("2026-06-01 11:05"))

    def test_ranging_regime_suppresses(self):
        n5 = 40
        close5 = 100.0 + np.arange(n5)
        series = make_series(
            n5=n5, close5=close5, high5=close5 + 0.1, low5=close5 - 0.1,
            regime=RANGING,
        )
        self.assertEqual(donchian_signals(series), [])


class VwapDetectorTests(unittest.TestCase):
    def _vwap_series(self, *, pullback_close=102.5, vwap_count=None):
        # Session VWAP 100, sigma 2 -> band 102. Prior closes sit at 103.
        n5 = 40
        close5 = np.full(n5, 103.0)
        high5 = close5 + 0.3
        low5 = close5 - 0.3
        close5[30] = pullback_close
        low5[30] = 101.8  # touches the 102 band
        return make_series(
            n5=n5, close5=close5, high5=high5, low5=low5,
            vwap_count1=vwap_count,
        )

    def test_pullback_to_band_and_hold_fires(self):
        signals = vwap_continuation_signals(self._vwap_series())
        hits = [s for s in signals if s["close_ns"] == _ns("2026-06-01 11:05")]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["direction"], "LONG")
        self.assertEqual(hits[0]["strategy"], T4_VWAP)

    def test_close_back_below_band_no_fire(self):
        self.assertEqual(
            vwap_continuation_signals(self._vwap_series(pullback_close=101.5)), []
        )

    def test_thin_session_vwap_no_fire(self):
        series = self._vwap_series(vwap_count=np.full(120, 5, dtype=np.int64))
        self.assertEqual(vwap_continuation_signals(series), [])


class WalkForwardGateTests(unittest.TestCase):
    def _stats(self, trades, net, pf):
        return {"trades": trades, "net_pnl": net, "profit_factor": pf}

    def test_gate_requires_both_halves(self):
        good = self._stats(20, 500.0, 1.5)
        self.assertTrue(passes_walk_forward(good, good))
        self.assertFalse(passes_walk_forward(self._stats(20, 500.0, 1.25), good))
        self.assertFalse(passes_walk_forward(good, self._stats(20, -1.0, 1.5)))
        self.assertFalse(passes_walk_forward(self._stats(0, 0.0, 0.0), good))
        self.assertFalse(passes_walk_forward(None, good))

    def test_period_stats_slice_by_calendar_halves(self):
        trades = [
            {"pnl": 100.0, "closed_at": "2026-06-01T15:00:00-05:00"},
            {"pnl": -50.0, "closed_at": "2026-09-30T15:00:00-05:00"},
            {"pnl": 200.0, "closed_at": "2026-10-01T15:00:00-05:00"},
            {"pnl": 25.0, "closed_at": "junk"},
        ]
        periods = _trend_period_stats(trades)
        self.assertEqual(periods["is"]["trades"], 2)
        self.assertEqual(periods["oos"]["trades"], 1)
        self.assertEqual(periods["full"]["trades"], 4)


class SeriesBuildSmokeTests(unittest.TestCase):
    def test_build_symbol_series_aligns_arrays(self):
        minutes = pd.date_range("2026-06-01 08:30", periods=200, freq="1min", tz="America/Chicago")
        price = 6000.0 + np.cumsum(np.full(200, 0.7))
        frame = pd.DataFrame(
            {
                "date": minutes.tz_convert("UTC"),
                "open": price,
                "high": price + 0.5,
                "low": price - 0.5,
                "close": price + 0.2,
            }
        )
        series = build_symbol_series(frame, "SPY")
        self.assertEqual(len(series["close1"]), 200)
        self.assertGreater(len(series["closes15_ns"]), 0)
        self.assertGreater(len(series["close5"]), 0)
        self.assertTrue(all(label in (DEAD_TAPE, RANGING, TRENDING, CRASH_STRESS)
                            for label in series["regime15"]))
        grouped = candidate_signals(series)
        self.assertEqual(set(grouped), {T1_ORB15, T1_ORB30, T2_EMA_PULLBACK, T3_DONCHIAN, T4_VWAP})


class TrendSimulatorTests(unittest.TestCase):
    def _frames(self):
        minutes = pd.date_range("2026-06-01 08:30", periods=91, freq="1min", tz="America/Chicago")
        frames = {}
        for symbol in TRADE_SYMBOLS:
            frames[symbol] = pd.DataFrame(
                {
                    "date": minutes.tz_convert("UTC"),
                    "open": 6000.0,
                    "high": 6000.5,
                    "low": 5999.5,
                    "close": 6000.0,
                }
            )
        return frames

    def _signal(self, symbol, direction="LONG"):
        return {
            "time": pd.Timestamp("2026-06-01 09:00", tz="America/Chicago").to_pydatetime(),
            "close_ns": _ns("2026-06-01 09:00"),
            "symbol": symbol,
            "strategy": T3_DONCHIAN,
            "direction": direction,
            "side": "BUY" if direction == "LONG" else "SELL",
            "reference_price": 6000.0,
        }

    def test_single_signal_trades_once_and_flattens_at_session_end(self):
        result = simulate_trend(
            self._frames(), [self._signal("SPY")], load_settings(), label="T3_DONCHIAN"
        )
        self.assertEqual(len(result.trades), 1)
        self.assertEqual(result.trades[0]["symbol"], "SPY")

    def test_same_side_cap_blocks_second_symbol_same_minute(self):
        result = simulate_trend(
            self._frames(),
            [self._signal("QQQ"), self._signal("SPY")],
            load_settings(),
            label="T3_DONCHIAN",
        )
        self.assertEqual(len(result.trades), 1)
        self.assertEqual(result.trades[0]["symbol"], "SPY")  # basket order wins
        self.assertGreaterEqual(result.blocks.get("SKIP_BASKET_RANK", 0), 1)


class MeanReversionSpecTests(unittest.TestCase):
    def test_promoted_spec_matches_backtester_pins(self):
        from backtest import PROMOTED_OVERRIDES

        for key, value in PROMOTED_OVERRIDES.items():
            if key in PROMOTED_MR:
                self.assertEqual(PROMOTED_MR[key], value, key)
        self.assertEqual(
            MR_BRACKET,
            {"stop_pct": 0.30, "target_pct": 0.30, "trail_pct": 0.12, "dynamic_tp2": False},
        )


class AdxMinTighteningTests(unittest.TestCase):
    def _donchian_series(self, adx15_value):
        n5 = 40
        close5 = np.full(n5, 100.0)
        close5[30] = 101.0
        return make_series(
            n5=n5, close5=close5, high5=close5 + 0.1, low5=close5 - 0.1,
            adx15_value=adx15_value,
        )

    def test_donchian_adx_min_suppresses_below_threshold(self):
        series = self._donchian_series(26.0)
        self.assertEqual(len(donchian_signals(series)), 1)  # default gate 25
        self.assertEqual(donchian_signals(series, adx_min=28.0), [])
        self.assertEqual(len(donchian_signals(series, adx_min=26.0)), 1)

    def test_ema_pullback_adx_min_suppresses_below_threshold(self):
        n5 = 40
        close5 = 100.0 + np.arange(n5) * 0.3
        ema20_5 = (close5 - 1.0).tolist()
        low5 = close5 - 0.2
        low5[30] = ema20_5[30] - 0.1
        series = make_series(
            n5=n5, close5=close5, high5=close5 + 0.2, low5=low5,
            ema20_5=ema20_5, adx15_value=26.0,
        )
        self.assertGreaterEqual(len(ema_pullback_signals(series)), 1)
        self.assertEqual(ema_pullback_signals(series, adx_min=30.0), [])


class TrendSessionFilterTests(unittest.TestCase):
    def _frames(self):
        minutes = pd.date_range(
            "2026-06-01 08:30", periods=271, freq="1min", tz="America/Chicago"
        )
        return {
            symbol: pd.DataFrame(
                {
                    "date": minutes.tz_convert("UTC"),
                    "open": 6000.0, "high": 6000.5, "low": 5999.5, "close": 6000.0,
                }
            )
            for symbol in TRADE_SYMBOLS
        }

    def _lunch_signal(self):
        return {
            "time": pd.Timestamp("2026-06-01 12:00", tz="America/Chicago").to_pydatetime(),
            "close_ns": _ns("2026-06-01 12:00"),
            "symbol": "SPY",
            "strategy": T3_DONCHIAN,
            "direction": "LONG",
            "side": "BUY",
            "reference_price": 6000.0,
        }

    def test_morning_afternoon_filter_blocks_lunch_signal(self):
        result = simulate_trend(
            self._frames(), [self._lunch_signal()], load_settings(),
            label="T3_DONCHIAN", entry_windows=REGIME_MORNING_AFTERNOON_WINDOWS,
        )
        self.assertEqual(result.trades, [])
        self.assertGreaterEqual(result.blocks.get("SKIP_RTH_WINDOW", 0), 1)

    def test_full_rth_allows_lunch_signal(self):
        result = simulate_trend(
            self._frames(), [self._lunch_signal()], load_settings(), label="T3_DONCHIAN"
        )
        self.assertEqual(len(result.trades), 1)


class PortfolioSharedCapacityTests(unittest.TestCase):
    def _step(self, hhmm, *, alerts=None, adx=None, atr=None, close=6000.0, low=None):
        bars = {
            symbol: Bar(close, close + 1.0, (close - 1.0) if low is None else low, close)
            for symbol in TRADE_SYMBOLS
        }
        return Step(
            time=pd.Timestamp(f"2026-06-01 {hhmm}", tz="America/Chicago").to_pydatetime(),
            bars=bars,
            alerts=list(alerts or []),
            rows=[],
            trend5={},
            ema50={},
            adx15=dict(adx or {}),
            atr15_pct=dict(atr or {}),
        )

    def _mr_alert(self):
        return {
            "symbol": "SPY",
            "direction": "LONG",
            "type": "SPY TTF OVERSOLD",
            "reference_price": 6000.0,
            "score": 3,
            "spy_rsi": 25.0,
            "ema9_1m": 6005.0,
            "avg_range_1m": 2.0,
            "ema50_1m": 5990.0,
        }

    def _trend_signal(self, symbol, hhmm):
        return {
            "time": pd.Timestamp(f"2026-06-01 {hhmm}", tz="America/Chicago").to_pydatetime(),
            "close_ns": _ns(f"2026-06-01 {hhmm}"),
            "symbol": symbol,
            "strategy": T3_DONCHIAN,
            "direction": "LONG",
            "side": "BUY",
            "reference_price": 6000.0,
        }

    def test_shared_same_side_cap_mr_wins_over_trend_same_minute(self):
        settings = load_settings()
        steps = [
            self._step(
                "09:00", alerts=[self._mr_alert()],
                adx={"SPY": 10.0, "QQQ": 10.0}, atr={"SPY": 0.5, "QQQ": 0.5},
            ),
            self._step("09:01"),
            self._step("09:02"),
        ]
        result, info = simulate_portfolio(
            steps, [self._trend_signal("QQQ", "09:00")], settings,
            promoted_guard_mode(settings), label="test-portfolio",
        )
        self.assertEqual(len(result.trades), 1)
        self.assertEqual(result.trades[0]["symbol"], "SPY")
        self.assertEqual(result.trades[0].get("source"), "mr")
        self.assertEqual(info["trend_trades"], 0)
        self.assertGreaterEqual(result.blocks.get("SKIP_BASKET_RANK", 0), 1)

    def test_shared_drawdown_shield_latches_and_blocks_later_entries(self):
        settings = load_settings()
        steps = [
            self._step("09:00"),
            self._step("09:01"),  # fill at this open
            self._step("09:02", close=5970.0, low=5969.0),  # stop-out loss ~$460 (< daily $500 halt, >15% of $1,000 base)
            self._step("09:03"),
            self._step("09:04"),
        ]
        signals = [
            self._trend_signal("SPY", "09:00"),
            self._trend_signal("SPY", "09:03"),
        ]
        result, info = simulate_portfolio(
            steps, signals, settings, promoted_guard_mode(settings),
            equity_base=1000.0, max_account_drawdown_pct=15.0, label="test-shield",
        )
        self.assertTrue(info["shield_tripped"])
        self.assertEqual(len(result.trades), 1)  # second signal never entered
        self.assertGreaterEqual(result.blocks.get("SKIP_ACCOUNT_DRAWDOWN", 0), 1)


class GlobexDayFlattenTests(unittest.TestCase):
    """globex_day holds evening entries overnight, flattening at the halt."""

    def _step(self, day, hhmm):
        bars = {
            symbol: Bar(6000.0, 6001.0, 5999.0, 6000.0)
            for symbol in TRADE_SYMBOLS
        }
        return Step(
            time=pd.Timestamp(f"{day} {hhmm}", tz="America/Chicago").to_pydatetime(),
            bars=bars,
            alerts=[],
            rows=[],
            trend5={},
            ema50={},
            adx15={},
            atr15_pct={},
        )

    def _steps(self):
        return [
            self._step("2026-06-01", "20:00"),  # evening signal
            self._step("2026-06-01", "20:01"),  # fill at this open
            self._step("2026-06-01", "23:59"),
            self._step("2026-06-02", "00:00"),
            self._step("2026-06-02", "02:00"),
            self._step("2026-06-02", "15:59"),  # last pre-halt step
            self._step("2026-06-02", "17:00"),  # Globex reopen
        ]

    def _signal(self):
        return {
            "time": pd.Timestamp("2026-06-01 20:00", tz="America/Chicago").to_pydatetime(),
            "close_ns": _ns("2026-06-01 20:00"),
            "symbol": "SPY",
            "strategy": T3_DONCHIAN,
            "direction": "LONG",
            "side": "BUY",
            "reference_price": 6000.0,
        }

    def _closed_ct(self, result):
        return pd.Timestamp(result.trades[0]["closed_at"]).tz_convert("America/Chicago")

    def test_globex_day_holds_overnight_and_flattens_at_halt(self):
        settings = load_settings()
        result, _info = simulate_portfolio(
            self._steps(),
            [self._signal()],
            settings,
            promoted_guard_mode(settings),
            label="globex-hold",
            trend_entry_windows=((17 * 60, 23 * 60 + 59),),
            globex_day=True,
        )
        self.assertEqual(len(result.trades), 1)
        closed = self._closed_ct(result)
        self.assertEqual((closed.day, closed.hour, closed.minute), (2, 15, 59))

    def test_legacy_flatten_kills_evening_entry_same_step(self):
        # Legacy session_over (minute >= 15:15) clears pending at the
        # 20:00 step itself, so an evening signal can never fill.
        settings = load_settings()
        result, _info = simulate_portfolio(
            self._steps(),
            [self._signal()],
            settings,
            promoted_guard_mode(settings),
            label="legacy-flatten",
            trend_entry_windows=((17 * 60, 23 * 60 + 59),),
            globex_day=False,
        )
        self.assertEqual(len(result.trades), 0)


if __name__ == "__main__":
    unittest.main()
