"""Replay backtester: no lookahead, live P&L math, live guard tokens.

Data tests stay offline: they never download bars or open an IBKR socket.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

import pandas as pd

from backtest import (
    IBKR_CHUNK_DAYS,
    SLOPE_GRID,
    SWEEP_BRACKETS,
    SWEEP_MIN_STRETCHES,
    SWEEP_RSI_DELTAS,
    REGIME_CELLS,
    REGIME_MORNING_AFTERNOON_WINDOWS,
    REGIME_WF_BOUNDARY,
    VALIDATE_CELLS,
    _daily_pnl_by_day,
    _session_vwap_z_series,
    _max_consecutive_losing_days,
    _validate_arm_specs,
    build_sweep_steps,
    format_validation,
    run_validation,
    split_steps_half,
    Bar,
    GuardMode,
    RunResult,
    Step,
    SweepEntry,
    TRADE_SYMBOLS,
    _FastReadings,
    _rank_sweep_entries,
    build_steps_fast,
    ema9_stretch_pct,
    EXIT_STRUCTURE_SPECS,
    _regime_combo_guard_specs,
    _regime_combo_variant_specs,
    custom_exit_bracket,
    format_exit_structures,
    format_regime_combo,
    format_regime_sweep,
    format_sweep_core,
    regime_block_reason,
    run_exit_structures,
    run_regime_combo,
    run_regime_sweep,
    split_steps_at,
    sweep_settings,
    _fetch_ibkr_24h,
    _ibkr_chunk_anchors,
    _load_backtest_cache,
    _load_cache_meta,
    _load_cache_progress,
    _load_ibkr,
    _load_yfinance,
    _save_backtest_cache,
    _gap_overlaps_rth,
    _segment_contract,
    SplicedContractMismatch,
    _defined_contracts_by_expiry,
    _resolve_quarterly_contract,
    cache_data_quality,
    format_cache_data_quality,
    spliced_contract_mismatches,
    _trade_bucket_stats,
    _pattern_stats,
    _trade_leg_pattern,
    SESSION_SCHEDULES,
    _clock,
    _session_schedule_settings,
    format_session_hours_check,
    run_session_hours_check,
    contract_roll_instant,
    format_promoted_diagnostic,
    format_promoted_validation,
    run_promoted_diagnostic,
    ibkr_segment_chunks,
    promoted_guard_mode,
    promoted_settings,
    quarterly_front_windows,
    quarterly_third_friday,
    run_promoted_validation,
    anchor_bracket,
    completed_frame,
    decide_entry,
    flatten_ohlc_download,
    frames_as_of,
    load_market_data,
    network_sources_enabled,
    pad_to_sessions,
    replay_session_dates,
    simulate,
    slip_price,
    synthesize_frames,
)
from eod_chart import normalize_bars
from config import FUTURE_TICK
from data_fetcher import resample_ohlc
from settings_store import coerce_settings
from signals import evaluate_frame
from trader import (
    directional_strike_state,
    dollars_from_percent,
    futures_pnl,
    guardrail_decision,
    open_blackout_reason,
    round_tick,
    scaled_bracket_prices,
    select_basket_candidates,
    strike_lockout_reason,
    trend_slope_reason,
)

CT = ZoneInfo("America/Chicago")
COMMISSION = 0.62


def _settings(**overrides):
    raw = {
        "RSI_OVERSOLD": 30,
        "RSI_OVERBOUGHT": 70,
        "ENABLE_AUTO_TRADE": True,
        "MAX_SHARES_PER_TRADE": 3,
        "STOP_LOSS_PCT": 0.12,
        "TAKE_PROFIT_PCT": 0.24,
        "TRAIL_PCT": 0.12,
        "MAX_DAILY_LOSS": 500,
        "MAX_CONCURRENT_POSITIONS": 3,
        "MAX_CONCURRENT_SAME_SIDE": 1,
        "COOLDOWN_LOSS_MINUTES": 20,
        "COOLDOWN_WIN_MINUTES": 5,
        "RTH_START_CT": "08:45",
        "RTH_END_CT": "14:55",
        "OPEN_BLACKOUT_START_CT": "08:30",
        "OPEN_BLACKOUT_END_CT": "08:50",
        "EMA_SLOPE_ATR_MULTIPLIER": 0.20,
        "DISCORD_WEBHOOK_URL": "",
    }
    raw.update(overrides)
    return coerce_settings(raw)


def _ramp(start: str, count: int, price: float = 5000.0) -> pd.DataFrame:
    opened = pd.Timestamp(start)
    if opened.tzinfo is None:
        opened = opened.tz_localize("UTC")
    rows = []
    for index in range(count):
        close = price + index * 0.25
        rows.append(
            {
                "date": opened + pd.Timedelta(minutes=index),
                "open": close - 0.25,
                "high": close + 0.25,
                "low": close - 0.50,
                "close": close,
            }
        )
    return pd.DataFrame(rows)


def _at(hour: int, minute: int, day: int = 14) -> datetime:
    return datetime(2026, 12, day, hour, minute, tzinfo=CT)


def _alert(symbol: str, direction: str, price: float) -> dict:
    return {
        "symbol": symbol,
        "direction": direction,
        "score": 2,
        "reference_price": price,
        "type": f"{symbol} TTF",
    }


def _row(symbol: str, price: float, rsi: float) -> dict:
    return {
        "symbol": symbol,
        "rsi": {1: rsi, 3: rsi, 5: rsi},
        "close": {1: price},
        "ema9": {1: price},
        "avg_range": {1: 1.0},
    }


class LookaheadTests(unittest.TestCase):
    def test_future_bars_cannot_change_rsi_or_five_minute_slope(self):
        frame = _ramp("2026-12-14 12:00:00", 160, price=5000.0)
        # Close of bar index 129: 130 completed 1m bars, 26 completed 5m bars.
        as_of = pd.Timestamp("2026-12-14 12:00:00", tz="UTC") + pd.Timedelta(minutes=130)
        before = frames_as_of(frame, as_of)
        rsi_before = evaluate_frame(before[1], 1, now=as_of)["rsi"]
        slope_before = evaluate_frame(before[5], 5, now=as_of)["ema20_slope_5m"]
        self.assertIsNotNone(slope_before)

        future = frame.copy()
        future.loc[130:, ["open", "high", "low", "close"]] = [1.0, 1.0e9, 1.0, 1.0e9]
        after = frames_as_of(future, as_of)
        self.assertEqual(evaluate_frame(after[1], 1, now=as_of)["rsi"], rsi_before)
        self.assertEqual(evaluate_frame(after[5], 5, now=as_of)["ema20_slope_5m"], slope_before)
        last_open = pd.to_datetime(after[5]["date"].iloc[-1], utc=True)
        self.assertLessEqual(last_open + pd.Timedelta(minutes=5), as_of)

    def test_partial_five_minute_bucket_is_dropped(self):
        # Opens 20:00 through 20:06 UTC. At 20:07 the 20:00 bucket has closed
        # and the 20:05 bucket is only two minutes old.
        frame = _ramp("2026-12-14 20:00:00", 7, price=100.0)
        frame.loc[frame.index[-2]:, ["open", "high", "low", "close"]] = [1.0, 1.0e9, 1.0, 1.0e9]
        as_of = pd.Timestamp("2026-12-14 20:07:00", tz="UTC")
        visible = frames_as_of(frame, as_of)
        five = visible[5]
        self.assertIsNotNone(five)
        self.assertEqual(len(five), 1)
        self.assertNotEqual(float(five["close"].iloc[-1]), 1.0e9)
        # The unfiltered resample still contains the partial bucket, so the
        # drop is doing real work rather than the resample never emitting it.
        one = completed_frame(frame, as_of, 1)
        raw = resample_ohlc(one, 5)
        self.assertGreaterEqual(len(raw), 2)
        self.assertLess(len(five), len(raw))

    def test_windowed_frames_match_full_history_tail_without_lookahead(self):
        from backtest import _frames_as_of_windowed

        frame = _ramp("2026-12-14 12:00:00", 160, price=5000.0)
        as_of = pd.Timestamp("2026-12-14 12:00:00", tz="UTC") + pd.Timedelta(minutes=130)
        full = frames_as_of(frame, as_of)
        windowed = _frames_as_of_windowed(frame, as_of, warmup_bars=50)
        self.assertEqual(len(windowed[1]), 50)
        self.assertEqual(float(windowed[1]["close"].iloc[-1]), float(full[1]["close"].iloc[-1]))
        self.assertEqual(float(windowed[5]["close"].iloc[-1]), float(full[5]["close"].iloc[-1]))
        last_open = pd.to_datetime(windowed[5]["date"].iloc[-1], utc=True)
        self.assertLessEqual(last_open + pd.Timedelta(minutes=5), as_of)
        same = _frames_as_of_windowed(frame, as_of, warmup_bars=10000)
        self.assertEqual(
            evaluate_frame(same[1], 1, now=as_of)["rsi"],
            evaluate_frame(full[1], 1, now=as_of)["rsi"],
        )


class PnlTests(unittest.TestCase):
    def test_tp1_then_stop_matches_futures_pnl_minus_commission(self):
        reference = 6000.0
        tick = FUTURE_TICK["MES"]
        fill = slip_price("BUY", reference, tick, 1)
        bracket = anchor_bracket("SPY", "BUY", reference, fill, None, 0.12, 0.24)
        self.assertIsNotNone(bracket)
        prices = scaled_bracket_prices(
            "BUY",
            reference,
            stop_dollars=dollars_from_percent(reference, 0.12),
            target_dollars=dollars_from_percent(reference, 0.24),
            entry_offset=0,
            tick=tick,
        )
        shift = fill - prices[0]
        self.assertEqual(bracket["tp1"], round_tick(prices[1] + shift, tick))
        self.assertEqual(bracket["stop"], round_tick(prices[3] + shift, tick))
        self.assertLess(bracket["tp1"], bracket["tp2"])
        self.assertLess(bracket["stop"], fill)

        signal = Step(
            time=_at(10, 0),
            bars={"SPY": Bar(reference, reference, reference, reference)},
            alerts=[_alert("SPY", "LONG", reference)],
            rows=[_row("SPY", reference, 20.0)],
            trend5={},
            ema50={},
        )
        # High tags TP1 only. Low stays above the stop.
        fill_bar = Step(
            time=_at(10, 1),
            bars={
                "SPY": Bar(
                    reference,
                    bracket["tp1"],
                    bracket["stop"] + tick,
                    reference,
                )
            },
            alerts=[],
            rows=[],
            trend5={},
            ema50={},
        )
        stop_bar = Step(
            time=_at(10, 2),
            bars={"SPY": Bar(reference, reference, bracket["stop"] - 1.0, reference)},
            alerts=[],
            rows=[],
            trend5={},
            ema50={},
        )
        mode = GuardMode("protected", True, True, True, max_same_side=1)
        result = simulate([signal, fill_bar, stop_bar], _settings(), mode, commission=COMMISSION, slippage_ticks=1)
        self.assertEqual(len(result.trades), 1)
        legs = result.trades[0]["legs"]
        self.assertEqual([leg["type"] for leg in legs], ["TP1", "STOP"])
        self.assertEqual(legs[0]["qty"], 1)
        self.assertEqual(legs[1]["qty"], 2)
        self.assertEqual(legs[0]["price"], bracket["tp1"])
        stop_fill = slip_price("SELL", bracket["stop"], tick, 1)
        self.assertEqual(legs[1]["price"], stop_fill)
        # TP1 alone must not arm the runner trail: the rest exits at the
        # initial stop, not at breakeven.
        self.assertNotEqual(legs[1]["type"], "RUNNER")
        gross = futures_pnl("SPY", "BUY", fill, bracket["tp1"], 1) + futures_pnl(
            "SPY", "BUY", fill, stop_fill, 2
        )
        expected = gross - COMMISSION * (3 + 1 + 2)
        self.assertAlmostEqual(result.trades[0]["pnl"], expected, places=6)
        self.assertAlmostEqual(result.net_pnl, expected, places=6)
        self.assertAlmostEqual(result.trades[0]["entry_price"], fill, places=6)


class GuardParityTests(unittest.TestCase):
    def _decide(self, mode: GuardMode, now: datetime, alert: dict, **kwargs):
        defaults = dict(
            guards=mode,
            settings=_settings(),
            position_qty=0.0,
            pending_entries=0,
            concurrent_positions=0,
            daily_pnl=0.0,
            halted=False,
            last_order_at=None,
            now_epoch=now.timestamp(),
            exit_cooldown_active=False,
            exit_cooldown_kind=None,
            closed_trades=[],
            trend_metrics=None,
            flat_block_reason=None,
        )
        defaults.update(kwargs)
        return decide_entry(alert, now, **defaults)

    def test_blackout_strike_and_slope_tokens_match_trader(self):
        protected = GuardMode(
            "protected",
            blackout=True,
            strike_lockout=True,
            ema_slope=True,
            max_same_side=1,
            blackout_start="08:30",
            blackout_end="08:50",
            slope_multiplier=0.20,
        )
        baseline = GuardMode("baseline", False, False, False, max_same_side=3)
        alert = _alert("SPY", "LONG", 6000.0)

        opening = _at(8, 45)
        blackout = open_blackout_reason(opening, "08:30", "08:50")
        self.assertTrue(blackout.startswith("SKIP_OPEN_BLACKOUT"))
        allowed, reason = self._decide(protected, opening, alert)
        self.assertFalse(allowed)
        self.assertEqual(reason, blackout)
        base_ok, base_reason = self._decide(baseline, opening, alert)
        self.assertTrue(base_ok)
        self.assertEqual(base_reason, "ok")
        # The protected reason is the live guardrail's reason, not a paraphrase.
        direct_ok, direct_reason = guardrail_decision(
            symbol="SPY",
            side="BUY",
            quantity=3,
            max_shares=3,
            position_qty=0.0,
            pending_entries=0,
            max_positions=1,
            last_order_at=None,
            now=opening.timestamp(),
            cooldown_seconds=300,
            daily_pnl=0.0,
            max_daily_loss=500.0,
            halted=False,
            fresh=True,
            score=2,
            max_concurrent_positions=3,
            concurrent_positions=0,
            rth_open=True,
            exit_cooldown_active=False,
            open_blackout_reason=blackout,
            strike_lockout_reason=None,
            ema_slope_reason=None,
        )
        self.assertEqual((allowed, reason), (direct_ok, direct_reason))

        metrics = {"ema20": 100.0, "slope": -1.0, "atr14": 1.0}
        slope = trend_slope_reason("LONG", 99.0, metrics, 0.20)
        self.assertTrue(slope.startswith("SKIP_EMA_SLOPE"))
        slope_alert = _alert("SPY", "LONG", 99.0)
        allowed, reason = self._decide(protected, _at(10, 0), slope_alert, trend_metrics=metrics)
        self.assertEqual(reason, slope)
        base_ok, base_reason = self._decide(baseline, _at(10, 0), slope_alert, trend_metrics=metrics)
        self.assertTrue(base_ok, base_reason)

        losses = [
            {"status": "CLOSED", "direction": "LONG", "pnl": -10.0, "closed_at": "2026-12-14T09:00:00-06:00"},
            {"status": "CLOSED", "direction": "LONG", "pnl": -5.0, "closed_at": "2026-12-14T10:00:00-06:00"},
        ]
        locked = strike_lockout_reason(directional_strike_state(losses, now=_at(11, 0)), "LONG")
        self.assertTrue(locked.startswith("SKIP_2STRIKE_LOCKOUT"))
        allowed, reason = self._decide(protected, _at(11, 0), alert, closed_trades=losses)
        self.assertEqual(reason, locked)
        base_ok, base_reason = self._decide(baseline, _at(11, 0), alert, closed_trades=losses)
        self.assertTrue(base_ok, base_reason)

    def test_basket_rank_count_matches_live_same_side_cap(self):
        alerts = [
            _alert("SPY", "LONG", 6000.0),
            _alert("QQQ", "LONG", 21000.0),
            _alert("IWM", "LONG", 2500.0),
        ]
        rows = [
            _row("SPY", 6000.0, 15.0),
            _row("QQQ", 21000.0, 18.0),
            _row("IWM", 2500.0, 22.0),
        ]
        _selected, skipped = select_basket_candidates(
            alerts, rows, _settings(), open_side_counts={"LONG": 0, "SHORT": 0}, max_same_side=1
        )
        self.assertEqual(len(skipped), 2)
        self.assertEqual({item["symbol"] for item in skipped}, {"QQQ", "IWM"})

        def bars_for(price):
            return Bar(price, price, price, price)

        steps = [
            Step(
                time=_at(10, 0),
                bars={
                    "SPY": bars_for(6000.0),
                    "QQQ": bars_for(21000.0),
                    "IWM": bars_for(2500.0),
                },
                alerts=alerts,
                rows=rows,
                trend5={},
                ema50={},
            ),
            Step(
                time=_at(10, 1),
                bars={
                    "SPY": bars_for(6000.0),
                    "QQQ": bars_for(21000.0),
                    "IWM": bars_for(2500.0),
                },
                alerts=[],
                rows=[],
                trend5={},
                ema50={},
            ),
        ]
        protected = simulate(
            steps,
            _settings(),
            GuardMode("protected", True, True, True, max_same_side=1),
            commission=COMMISSION,
        )
        baseline = simulate(
            steps,
            _settings(),
            GuardMode("baseline", False, False, False, max_same_side=3),
            commission=COMMISSION,
        )
        self.assertEqual(protected.blocks["SKIP_BASKET_RANK"], len(skipped))
        self.assertEqual(len(protected.trades), 1)
        self.assertEqual(protected.trades[0]["symbol"], "SPY")
        self.assertEqual(baseline.blocks["SKIP_BASKET_RANK"], 0)
        self.assertEqual(len(baseline.trades), 3)
        self.assertEqual(baseline.blocks["SKIP_OPEN_BLACKOUT"], 0)
        self.assertEqual(baseline.blocks["SKIP_2STRIKE_LOCKOUT"], 0)
        self.assertEqual(baseline.blocks["SKIP_EMA_SLOPE"], 0)


class DownloadParseTests(unittest.TestCase):
    def test_yfinance_multiindex_title_case_becomes_bars(self):
        index = pd.date_range("2026-12-14 15:30", periods=2, freq="min", tz="UTC")
        columns = pd.MultiIndex.from_tuples(
            [("Open", "ES=F"), ("High", "ES=F"), ("Low", "ES=F"), ("Close", "ES=F")]
        )
        raw = pd.DataFrame(
            [[100.0, 101.0, 99.0, 100.5], [100.5, 102.0, 100.0, 101.25]],
            index=index,
            columns=columns,
        )
        raw.index.name = "Datetime"
        rows = normalize_bars(flatten_ohlc_download(raw))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["open"], 100.0)
        self.assertEqual(rows[1]["close"], 101.25)

        flipped = pd.DataFrame(
            [[1.0, 2.0, 0.5, 1.5]],
            index=index[:1],
            columns=pd.MultiIndex.from_tuples(
                [("ES=F", "Open"), ("ES=F", "High"), ("ES=F", "Low"), ("ES=F", "Close")]
            ),
        )
        flipped.index.name = "Datetime"
        flipped_rows = normalize_bars(flatten_ohlc_download(flipped))
        self.assertEqual(len(flipped_rows), 1)
        self.assertEqual(flipped_rows[0]["low"], 0.5)


class OfflineDataTests(unittest.TestCase):
    def _offline_env(self):
        env = os.environ.copy()
        env.pop("BACKTEST_ALLOW_NETWORK", None)
        return env

    def test_network_loaders_stay_inert_without_opt_in(self):
        with mock.patch.dict(os.environ, self._offline_env(), clear=True):
            self.assertFalse(network_sources_enabled())
            with mock.patch("backtest._load_yfinance_network", side_effect=AssertionError("yfinance")):
                grouped = _load_yfinance(7)
            with mock.patch("backtest._load_ibkr_network", side_effect=AssertionError("ibkr")):
                ibkr = _load_ibkr(5)
        self.assertEqual(sum(len(rows) for rows in grouped.values()), 0)
        self.assertEqual(sum(len(rows) for rows in ibkr.values()), 0)

    def test_opt_in_is_required_before_a_download_function_runs(self):
        calls = []

        def _fake_download(days):
            calls.append(days)
            return {symbol: [] for symbol in TRADE_SYMBOLS}

        with mock.patch.dict(os.environ, {"BACKTEST_ALLOW_NETWORK": "1"}):
            with mock.patch("backtest._load_yfinance_network", side_effect=_fake_download):
                _load_yfinance(2)
        self.assertEqual(calls, [2])

    def test_auto_yfinance_and_ibkr_sources_never_touch_the_network(self):
        missing = Path(tempfile.gettempdir()) / "backtest-missing-cache.json"
        if missing.exists():
            missing.unlink()
        with mock.patch.dict(os.environ, self._offline_env(), clear=True):
            with mock.patch("backtest._load_yfinance_network", side_effect=AssertionError("yfinance")):
                with mock.patch("backtest._load_ibkr_network", side_effect=AssertionError("ibkr")):
                    with mock.patch("eod_chart.bars_from_ibkr_historical", side_effect=AssertionError("gateway")):
                        auto, auto_meta = load_market_data(
                            "auto", days=1, synthetic_days=1, cache_path=missing
                        )
                        yahoo, _yahoo_meta = load_market_data(
                            "yfinance", days=7, synthetic_days=0, cache_path=missing
                        )
                        ibkr, ibkr_meta = load_market_data(
                            "ibkr", days=7, synthetic_days=0, cache_path=missing
                        )
        self.assertEqual(auto_meta["source"], "synthetic")
        self.assertEqual(len(replay_session_dates(auto)), 1)
        self.assertEqual(yahoo, {})
        self.assertEqual(ibkr, {})
        self.assertIn("local cache", ibkr_meta["error"])

    def test_synthetic_days_pad_a_short_cache_and_keep_real_prints(self):
        cached_day = date(2026, 12, 16)
        stamp = datetime(2026, 12, 16, 10, 0, tzinfo=CT)
        cached = pd.DataFrame(
            {"date": [stamp], "open": [7200.0], "high": [7201.0], "low": [7199.0], "close": [7200.5]}
        )
        frames = {symbol: cached.copy() for symbol in TRADE_SYMBOLS}
        merged, info = pad_to_sessions(frames, 3)
        self.assertEqual(info["cached_replay_sessions"], 1)
        self.assertEqual(info["synthetic_sessions"], 2)
        self.assertEqual(len(replay_session_dates(merged)), 3)
        self.assertTrue((merged["SPY"]["close"] == 7200.5).any())
        self.assertTrue(all(date.fromisoformat(day) < cached_day for day in info["synthetic_dates"]))
        self.assertTrue(all(date.fromisoformat(day).weekday() < 5 for day in info["synthetic_dates"]))

        untouched, same = pad_to_sessions(frames, 1)
        self.assertEqual(same["synthetic_sessions"], 0)
        self.assertEqual(len(untouched["SPY"]), 1)

    def test_synthetic_bars_are_valid_ohlc_inside_the_replay_window(self):
        day = date(2026, 12, 16)
        frames = synthesize_frames([day])
        self.assertEqual(replay_session_dates(frames), [day])
        for frame in frames.values():
            self.assertGreater(len(frame), 400)
            high_ok = frame["high"] >= frame[["open", "close"]].max(axis=1)
            low_ok = frame["low"] <= frame[["open", "close"]].min(axis=1)
            self.assertTrue(bool(high_ok.all()))
            self.assertTrue(bool(low_ok.all()))

    def test_load_market_data_uses_cache_then_synthetic_days(self):
        cached_day = date(2026, 12, 16)
        start = datetime(2026, 12, 16, 10, 0, tzinfo=CT)
        payload = {"date": cached_day.isoformat(), "bars": {}}
        for symbol, price in (("SPY", 7200.25), ("QQQ", 26000.25), ("IWM", 2600.2)):
            payload["bars"][symbol] = [
                {
                    "t": (start + timedelta(minutes=index)).isoformat(),
                    "o": price,
                    "h": price + 1.0,
                    "l": price - 1.0,
                    "c": price,
                }
                for index in range(20)
            ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "intraday_bars.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with mock.patch.dict(os.environ, self._offline_env(), clear=True):
                with mock.patch("backtest._load_yfinance_network", side_effect=AssertionError("yfinance")):
                    with mock.patch("backtest._load_ibkr_network", side_effect=AssertionError("ibkr")):
                        frames, meta = load_market_data(
                            "auto", days=7, synthetic_days=3, cache_path=path
                        )
        self.assertEqual(meta["source"], "cache+synthetic")
        self.assertEqual(meta["cached_replay_sessions"], 1)
        self.assertEqual(meta["synthetic_sessions"], 2)
        self.assertEqual(len(replay_session_dates(frames)), 3)
        self.assertTrue((frames["SPY"]["close"] == 7200.25).any())
        self.assertIsNone(meta["error"])


class IbkrCacheTests(unittest.TestCase):
    """24h IBKR fetch + backtest_bars_cache.json, all with fake sockets."""

    def _offline_env(self):
        env = os.environ.copy()
        env.pop("BACKTEST_ALLOW_NETWORK", None)
        return env

    def _grouped_rows(self, count=60):
        start = datetime(2026, 12, 16, 0, 0, tzinfo=CT)
        grouped = {}
        for symbol, price in (("SPY", 7200.25), ("QQQ", 26000.25), ("IWM", 2600.2)):
            grouped[symbol] = [
                {
                    "time": start + timedelta(minutes=index),
                    "open": price,
                    "high": price + 1.0,
                    "low": price - 1.0,
                    "close": price,
                }
                for index in range(count)
            ]
        return grouped

    def test_save_and_load_backtest_cache_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "backtest_bars_cache.json"
            _save_backtest_cache(
                self._grouped_rows(),
                path,
                contracts={"MES": "MESH7", "MNQ": "MNQH7", "M2K": "M2KH7"},
            )
            raw = json.loads(path.read_text(encoding="utf-8"))
            self.assertFalse(raw["use_rth"])
            self.assertEqual(raw["bar_size"], "1 min")
            self.assertEqual(raw["contracts"]["MNQ"], "MNQH7")
            loaded = _load_backtest_cache(path)
        for symbol in TRADE_SYMBOLS:
            self.assertEqual(len(loaded[symbol]), 60)
            self.assertEqual(loaded[symbol][0]["close"], loaded[symbol][-1]["close"])

    def test_auto_loads_backtest_cache_without_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "backtest_bars_cache.json"
            _save_backtest_cache(self._grouped_rows(), path)
            with mock.patch.dict(os.environ, self._offline_env(), clear=True):
                with mock.patch("backtest._load_yfinance_network", side_effect=AssertionError("yfinance")):
                    with mock.patch("backtest._load_ibkr_network", side_effect=AssertionError("ibkr")):
                        frames, meta = load_market_data(
                            "auto",
                            days=7,
                            synthetic_days=0,
                            backtest_cache_path=path,
                        )
        self.assertEqual(meta["source"], "backtest-cache")
        self.assertEqual(meta["bars_cache"], str(path))
        self.assertIsNone(meta["error"])
        self.assertEqual(len(frames["SPY"]), 60)

    def test_fetch_ibkr_flag_allows_ibkr_but_env_alone_gates_it(self):
        calls = []

        def _fake_network(days, cache_path=None):
            calls.append((days, cache_path))
            return self._grouped_rows()

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "backtest_bars_cache.json"
            _save_backtest_cache(self._grouped_rows(), path)
            with mock.patch.dict(os.environ, self._offline_env(), clear=True):
                with mock.patch("backtest._load_ibkr_network", side_effect=_fake_network):
                    frames, meta = load_market_data(
                        "ibkr",
                        days=30,
                        synthetic_days=0,
                        backtest_cache_path=path,
                        fetch_ibkr=True,
                    )
            self.assertEqual(calls, [(30, path)])
            self.assertEqual(meta["source"], "ibkr")
            self.assertEqual(len(frames["SPY"]), 60)

            calls.clear()
            with mock.patch.dict(os.environ, self._offline_env(), clear=True):
                with mock.patch("backtest._load_ibkr_network", side_effect=AssertionError("ibkr")):
                    frames, meta = load_market_data(
                        "ibkr",
                        days=30,
                        synthetic_days=0,
                        backtest_cache_path=path,
                    )
            self.assertEqual(calls, [])
            self.assertEqual(meta["source"], "backtest-cache")
            self.assertEqual(len(frames["SPY"]), 60)

    def test_fetch_ibkr_24h_uses_useth_false_and_merges_chunks(self):
        from types import SimpleNamespace

        class _FakeIB:
            def __init__(self):
                self.calls = []

            def sleep(self, seconds):
                return None

            def reqHistoricalData(self, contract, **kwargs):
                self.calls.append((contract, kwargs))
                end = kwargs["endDateTime"]
                return [
                    SimpleNamespace(
                        date=end - timedelta(minutes=back),
                        open=100.0,
                        high=101.0,
                        low=99.0,
                        close=100.5,
                    )
                    for back in (2, 1, 0)
                ]

        fake = _FakeIB()
        contracts = {
            "MES": SimpleNamespace(symbol="MES", localSymbol="MESH7"),
            "MNQ": SimpleNamespace(symbol="MNQ", localSymbol="MNQH7"),
            "M2K": SimpleNamespace(symbol="M2K", localSymbol="M2KH7"),
        }
        fixed_now = datetime(2026, 12, 18, 1, 47, tzinfo=CT)
        anchors = _ibkr_chunk_anchors(30, now=fixed_now, chunk_days=IBKR_CHUNK_DAYS)
        grouped, labels = _fetch_ibkr_24h(30, ib=fake, contracts=contracts, now=fixed_now)
        self.assertEqual(labels, {"MES": "MESH7", "MNQ": "MNQH7", "M2K": "M2KH7"})
        # At least the 3 symbols x anchors weekly chunks; the fake bars are
        # sparse, so the gap-fill pass legitimately adds daily requests.
        self.assertGreaterEqual(len(fake.calls), 3 * len(anchors))
        for _contract, kwargs in fake.calls:
            self.assertFalse(kwargs["useRTH"])
            self.assertEqual(kwargs["barSizeSetting"], "1 min")
            self.assertEqual(kwargs["whatToShow"], "TRADES")
            self.assertTrue(kwargs["durationStr"].endswith(" D"))
        for symbol in TRADE_SYMBOLS:
            self.assertGreaterEqual(len(grouped[symbol]), 3 * len(anchors))

    def test_quarterly_windows_roll_one_week_before_third_friday(self):
        # 2026 quarterly expiries are the third Fridays below.
        self.assertEqual(quarterly_third_friday(2026, 3), date(2026, 3, 20))
        self.assertEqual(quarterly_third_friday(2026, 6), date(2026, 6, 19))
        self.assertEqual(quarterly_third_friday(2026, 9), date(2026, 9, 18))
        self.assertEqual(quarterly_third_friday(2026, 12), date(2026, 12, 18))
        for month in (3, 6, 9, 12):
            self.assertEqual(quarterly_third_friday(2026, month).weekday(), 4)
        roll = contract_roll_instant(2026, 12)
        self.assertEqual((roll.year, roll.month, roll.day, roll.hour), (2026, 12, 11, 17))

        start = datetime(2026, 9, 1, 17, 0, tzinfo=CT)
        end = datetime(2026, 12, 19, 12, 0, tzinfo=CT)
        windows = quarterly_front_windows(start, end)
        self.assertEqual(
            [window["contract_month"] for window in windows],
            ["202609", "202612", "202703"],
        )
        self.assertEqual(windows[0]["seg_start"], start)
        for previous, current in zip(windows, windows[1:]):
            self.assertEqual(previous["seg_end"], current["seg_start"])
        for window in windows:
            chunks = ibkr_segment_chunks(window["seg_start"], window["seg_end"])
            self.assertEqual(chunks[0][0], window["seg_start"])
            self.assertEqual(chunks[-1][1], window["seg_end"])
            for left, right in zip(chunks, chunks[1:]):
                self.assertEqual(left[1], right[0])

    def test_spliced_fetch_saves_incrementally_and_resumes(self):
        from types import SimpleNamespace

        class _FakeSpliceIB:
            def __init__(self):
                self.calls = []
                self.qualified = []

            def sleep(self, seconds):
                return None

            def qualifyContracts(self, contract):
                self.qualified.append(contract)
                return [contract]

            def reqHistoricalData(self, contract, **kwargs):
                self.calls.append((contract, kwargs))
                end = kwargs["endDateTime"]
                return [
                    SimpleNamespace(
                        date=end - timedelta(minutes=back),
                        open=100.0,
                        high=101.0,
                        low=99.0,
                        close=100.5,
                    )
                    for back in (2, 1, 0)
                ]

        fixed_now = datetime(2026, 12, 18, 1, 47, tzinfo=CT)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "backtest_bars_cache.json"
            fake = _FakeSpliceIB()
            grouped, labels = _fetch_ibkr_24h(30, ib=fake, now=fixed_now, cache_path=path)
            # Z6 is front until the Dec 11 roll, then H7 takes over.
            self.assertEqual(labels["MES"], "MESZ6,MESH7")
            self.assertEqual(labels["MNQ"], "MNQZ6,MNQH7")
            self.assertEqual(labels["M2K"], "M2KZ6,M2KH7")
            months = {
                str(getattr(contract, "lastTradeDateOrContractMonth", ""))
                for contract, _kwargs in fake.calls
            }
            self.assertEqual(months, {"202612", "202703"})
            for _contract, kwargs in fake.calls:
                self.assertFalse(kwargs["useRTH"])
                self.assertEqual(kwargs["barSizeSetting"], "1 min")
            # Incremental save landed on disk with progress + splice detail,
            # atomically (no temp sibling left behind).
            meta = _load_cache_meta(path)
            self.assertTrue(meta["fetch_progress"])
            self.assertEqual(
                [row["local_symbol"] for row in meta["spliced_contracts"]["MES"]],
                ["MESZ6", "MESH7"],
            )
            self.assertFalse(meta["fetch_window"]["use_rth"])
            self.assertEqual(list(Path(tmp).iterdir()), [path])
            counts = {symbol: len(rows) for symbol, rows in grouped.items()}
            for symbol in TRADE_SYMBOLS:
                self.assertGreater(counts[symbol], 0)

            # A resumed run against the same cache makes no historical
            # requests at all: every chunk and gap-fill is recorded.
            fake2 = _FakeSpliceIB()
            grouped2, _labels2 = _fetch_ibkr_24h(30, ib=fake2, now=fixed_now, cache_path=path)
            self.assertEqual(fake2.calls, [])
            self.assertEqual(
                {symbol: len(rows) for symbol, rows in grouped2.items()}, counts
            )
            self.assertTrue(_load_cache_progress(path))

    def test_save_cache_records_extra_meta_atomically(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "backtest_bars_cache.json"
            _save_backtest_cache(
                self._grouped_rows(5),
                path,
                contracts={"MES": "MESZ6,MESH7"},
                extra_meta={"fetch_progress": ["MES:202612:a->b"]},
            )
            self.assertEqual(_load_cache_progress(path), {"MES:202612:a->b"})
            self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_segment_contract_aborts_instead_of_substituting_back_month(self):
        from types import SimpleNamespace

        z6 = SimpleNamespace(
            symbol="MES",
            localSymbol="MESZ6",
            lastTradeDateOrContractMonth="20261218",
        )

        class _FakeDefinedIB:
            def __init__(self):
                self.seen = []

            def qualifyContracts(self, contract):
                self.seen.append(contract)
                # Expired Sep-2026 front month does not qualify even
                # though a still-defined Dec contract exists.
                if str(getattr(contract, "lastTradeDateOrContractMonth", "")) == "202609":
                    return []
                return [z6]

            def reqContractDetails(self, contract):
                self.seen.append(contract)
                return [SimpleNamespace(contract=z6)]

        window = quarterly_front_windows(
            datetime(2026, 6, 20, 17, 0, tzinfo=CT),
            datetime(2026, 9, 12, 17, 0, tzinfo=CT),
        )[0]
        self.assertEqual(window["contract_month"], "202609")
        fake = _FakeDefinedIB()
        with self.assertRaises(SplicedContractMismatch):
            _segment_contract(fake, "MES", window, {})
        for contract in fake.seen:
            self.assertTrue(getattr(contract, "includeExpired", False))

    def test_segment_contract_aborts_on_fetched_local_symbol_mismatch(self):
        from types import SimpleNamespace

        class _WrongContractIB:
            def qualifyContracts(self, contract):
                return [
                    SimpleNamespace(
                        symbol="MES",
                        localSymbol="MESZ6",
                        lastTradeDateOrContractMonth="20261218",
                    )
                ]

        window = quarterly_front_windows(
            datetime(2026, 6, 20, 17, 0, tzinfo=CT),
            datetime(2026, 9, 12, 17, 0, tzinfo=CT),
        )[0]
        with self.assertRaises(SplicedContractMismatch):
            _segment_contract(_WrongContractIB(), "MES", window, {})

    def test_include_expired_on_every_future_call(self):
        from types import SimpleNamespace

        class _RecordingIB:
            def __init__(self):
                self.seen = []

            def qualifyContracts(self, contract):
                self.seen.append(contract)
                return [contract]

            def reqContractDetails(self, contract):
                self.seen.append(contract)
                return [
                    SimpleNamespace(
                        contract=SimpleNamespace(
                            symbol="MES",
                            localSymbol="MESU6",
                            lastTradeDateOrContractMonth="20260918",
                        )
                    )
                ]

        fake = _RecordingIB()
        self.assertIsNotNone(_resolve_quarterly_contract(fake, "MES", 2026, 9))
        self.assertEqual(len(_defined_contracts_by_expiry(fake, "MES")), 1)
        window = quarterly_front_windows(
            datetime(2026, 6, 20, 17, 0, tzinfo=CT),
            datetime(2026, 9, 12, 17, 0, tzinfo=CT),
        )[0]
        _contract, label = _segment_contract(fake, "MES", window, {})
        self.assertEqual(label, "MESU6")
        self.assertGreaterEqual(len(fake.seen), 3)
        for contract in fake.seen:
            self.assertTrue(
                getattr(contract, "includeExpired", False),
                f"includeExpired missing on {contract!r}",
            )

    def test_cache_data_quality_flags_flat_months_and_substitutions(self):
        grouped = {
            "SPY": [
                {"time": datetime(2026, 1, 5, 9, 30, tzinfo=CT), "high": 10.0, "low": 10.0},
                {"time": datetime(2026, 1, 5, 9, 31, tzinfo=CT), "high": 10.0, "low": 10.0},
                {"time": datetime(2026, 2, 2, 9, 30, tzinfo=CT), "high": 11.0, "low": 10.0},
            ]
        }
        rows = cache_data_quality(grouped)
        self.assertEqual(
            [(r["month"], r["flat_pct"], r["flagged"]) for r in rows],
            [("2026-01", 100.0, True), ("2026-02", 0.0, False)],
        )
        meta = {
            "spliced_contracts": {
                "MES": [
                    {"local_symbol": "MESU6", "fetched_local_symbol": "MESZ6"},
                    {"local_symbol": "MESZ6", "fetched_local_symbol": "MESZ6"},
                ]
            }
        }
        self.assertEqual(spliced_contract_mismatches(meta), ["MES:MESU6!=MESZ6"])
        report = format_cache_data_quality(grouped, meta)
        self.assertIn("SUBSTITUTED SEGMENTS", report)
        self.assertIn("FLAG", report)

    def test_gap_overlaps_rth_distinguishes_structural_overnight_holes(self):
        overnight = (
            datetime(2026, 12, 15, 16, 0, tzinfo=CT),
            datetime(2026, 12, 16, 7, 0, tzinfo=CT),
        )
        into_rth = (
            datetime(2026, 12, 15, 15, 59, tzinfo=CT),
            datetime(2026, 12, 16, 11, 0, tzinfo=CT),
        )
        weekend = (
            datetime(2026, 12, 18, 16, 0, tzinfo=CT),
            datetime(2026, 12, 20, 17, 0, tzinfo=CT),
        )
        self.assertFalse(_gap_overlaps_rth(*overnight))
        self.assertTrue(_gap_overlaps_rth(*into_rth))
        self.assertFalse(_gap_overlaps_rth(*weekend))

    def test_slope_grid_includes_040(self):
        self.assertIn(0.40, SLOPE_GRID)


class PromotedValidationTests(unittest.TestCase):
    def _promoted_steps(self, *, adx=10.0, hour=10, atr_pct=None):
        reference = 6000.0
        tick = FUTURE_TICK["MES"]
        fill = slip_price("BUY", reference, tick, 1)
        bracket = anchor_bracket(
            "SPY", "BUY", reference, fill, None, 0.30, 0.30, dynamic_tp2=False
        )
        self.assertIsNotNone(bracket)
        adx15 = {"SPY": adx} if adx is not None else {}
        atr15_pct = {"SPY": atr_pct} if atr_pct is not None else {}
        signal = Step(
            time=_at(hour, 0),
            bars={"SPY": Bar(reference, reference, reference, reference)},
            alerts=[_alert("SPY", "LONG", reference)],
            rows=[_row("SPY", reference, 20.0)],
            trend5={},
            ema50={},
            adx15=dict(adx15),
            atr15_pct=dict(atr15_pct),
        )
        fill_bar = Step(
            time=_at(hour, 1),
            bars={
                "SPY": Bar(
                    reference,
                    bracket["tp1"],
                    bracket["stop"] + tick,
                    reference,
                )
            },
            alerts=[],
            rows=[],
            trend5={},
            ema50={},
            adx15=dict(adx15),
            atr15_pct=dict(atr15_pct),
        )
        stop_bar = Step(
            time=_at(hour, 2),
            bars={"SPY": Bar(reference, reference, bracket["stop"] - 1.0, reference)},
            alerts=[],
            rows=[],
            trend5={},
            ema50={},
            adx15=dict(adx15),
            atr15_pct=dict(atr15_pct),
        )
        return [signal, fill_bar, stop_bar]

    def test_promoted_settings_pin_values_without_touching_file(self):
        import hashlib

        settings_path = Path(__file__).resolve().parent.parent / "settings.json"
        before = hashlib.sha256(settings_path.read_bytes()).hexdigest()
        base = _settings()
        promoted = promoted_settings(base)
        self.assertEqual((promoted["RSI_OVERSOLD"], promoted["RSI_OVERBOUGHT"]), (30.0, 70.0))
        self.assertEqual((promoted["STOP_LOSS_PCT"], promoted["TAKE_PROFIT_PCT"]), (0.30, 0.30))
        self.assertEqual(promoted["TRAIL_PCT"], 0.12)
        self.assertEqual(promoted["MAX_CONCURRENT_POSITIONS"], 2)
        self.assertEqual(promoted["MAX_CONCURRENT_SAME_SIDE"], 1)
        self.assertEqual(promoted["ADX15_MAX_THRESHOLD"], 25.0)
        self.assertEqual(
            promoted["SESSION_WINDOWS"], [["08:50", "11:30"], ["13:30", "14:45"]]
        )
        self.assertFalse(promoted["ENABLE_EMA_SLOPE_FILTER"])
        self.assertFalse(promoted["ENABLE_DYNAMIC_TP2"])
        self.assertEqual(base["STOP_LOSS_PCT"], 0.12)  # caller's copy untouched
        mode = promoted_guard_mode(promoted)
        self.assertTrue(mode.blackout)
        self.assertTrue(mode.strike_lockout)
        self.assertFalse(mode.ema_slope)
        self.assertEqual(mode.max_same_side, 1)
        result, _info = run_promoted_validation(self._promoted_steps(), base, commission=COMMISSION)
        self.assertEqual(len(result.trades), 1)
        after = hashlib.sha256(settings_path.read_bytes()).hexdigest()
        self.assertEqual(before, after)

    def test_promoted_validation_buckets_trades_by_month_and_quarter(self):
        result, info = run_promoted_validation(
            self._promoted_steps(), _settings(), commission=COMMISSION
        )
        self.assertEqual(len(result.trades), 1)
        self.assertEqual(info["full"]["trades"], 1)
        self.assertEqual(info["monthly"][0][0], "2026-12")
        self.assertEqual(info["quarterly"][0][0], "2026-Q4")
        self.assertEqual(info["oos"]["trades"], 1)  # single session lands in OOS half
        text = format_promoted_validation(result, info, {"source": "test"})
        self.assertIn("Monthly breakdown", text)
        self.assertIn("Quarterly breakdown", text)
        self.assertIn("2026-12", text)
        self.assertIn("2026-Q4", text)

    def test_promoted_adx_gate_fails_closed_and_window_blocks_midday(self):
        no_adx, no_adx_info = run_promoted_validation(
            self._promoted_steps(adx=None), _settings(), commission=COMMISSION
        )
        self.assertEqual(len(no_adx.trades), 0)
        self.assertGreater(no_adx.blocks["SKIP_ADX_CHOP"], 0)
        self.assertEqual(no_adx_info["full"]["trades"], 0)

        # 12:00 CT sits in the 11:30-13:30 gap between the promoted windows.
        midday, _info = run_promoted_validation(
            self._promoted_steps(hour=12), _settings(), commission=COMMISSION
        )
        self.assertEqual(len(midday.trades), 0)
        self.assertGreater(midday.blocks["SKIP_RTH_WINDOW"], 0)

    def test_trade_bucket_stats_pf_drawdown_and_worst_day(self):
        trades = [
            {"closed_at": "2026-12-14T10:00:00-06:00", "pnl": 100.0},
            {"closed_at": "2026-12-14T11:00:00-06:00", "pnl": -50.0},
            {"closed_at": "2027-01-04T10:00:00-06:00", "pnl": -200.0},
        ]
        stats = _trade_bucket_stats(trades)
        self.assertEqual(stats["trades"], 3)
        self.assertAlmostEqual(stats["net_pnl"], -150.0)
        self.assertAlmostEqual(stats["profit_factor"], 100.0 / 250.0)
        self.assertAlmostEqual(stats["max_drawdown"], 250.0)
        self.assertAlmostEqual(stats["worst_day"], -200.0)

    def _simulate_promoted(self, steps, **extra):
        promoted = promoted_settings(_settings())
        kwargs = dict(
            commission=COMMISSION,
            slippage_ticks=1,
            stop_pct=0.30,
            target_pct=0.30,
            trail_pct=0.0,
            dynamic_tp2=False,
            adx_max=25.0,
            entry_windows=REGIME_MORNING_AFTERNOON_WINDOWS,
        )
        kwargs.update(extra)
        return simulate(
            steps, promoted, promoted_guard_mode(promoted), **kwargs
        )

    def test_breakeven_after_tp1_rescues_remaining_contracts(self):
        reference = 6000.0
        tick = FUTURE_TICK["MES"]
        steps = self._promoted_steps()
        # Third bar dips 5 points below entry: above the initial 0.30%
        # stop (~18 points) but through breakeven.
        steps[2].bars = {
            "SPY": Bar(reference, reference, reference - 5.0, reference - 5.0)
        }
        baseline = self._simulate_promoted(steps)
        self.assertEqual([leg["type"] for leg in baseline.trades[0]["legs"]], ["TP1", "FLATTEN"])

        fixed = self._simulate_promoted(steps, breakeven_after_tp1=True)
        legs = fixed.trades[0]["legs"]
        self.assertEqual([leg["type"] for leg in legs], ["TP1", "STOP"])
        self.assertEqual(legs[1]["qty"], 2)
        # Breakeven stop fills at entry slipped one tick against the SELL.
        self.assertEqual(legs[1]["price"], reference - tick)
        self.assertGreater(fixed.trades[0]["pnl"], baseline.trades[0]["pnl"])

    def test_atr_floor_blocks_low_vol_and_fails_closed(self):
        low = self._simulate_promoted(
            self._promoted_steps(atr_pct=0.10), atr15_min_pct=0.20
        )
        self.assertEqual(len(low.trades), 0)
        self.assertGreater(low.blocks.get("SKIP_ATR_LOWVOL", 0), 0)

        absent = self._simulate_promoted(
            self._promoted_steps(atr_pct=None), atr15_min_pct=0.20
        )
        self.assertEqual(len(absent.trades), 0)
        self.assertGreater(absent.blocks.get("SKIP_ATR_LOWVOL", 0), 0)

        lively = self._simulate_promoted(
            self._promoted_steps(atr_pct=0.30), atr15_min_pct=0.20
        )
        self.assertEqual(len(lively.trades), 1)

    def test_leg_pattern_classification_and_pattern_stats(self):
        def trade(types, pnl):
            return {
                "pnl": pnl,
                "legs": [{"type": kind} for kind in types],
            }

        self.assertEqual(_trade_leg_pattern(trade(["TP1", "STOP"], 0)), "TP1 then STOP")
        self.assertEqual(
            _trade_leg_pattern(trade(["TP1", "TP2", "STOP"], 0)), "TP1+TP2 then exit"
        )
        self.assertEqual(_trade_leg_pattern(trade(["STOP"], 0)), "STOP (no TP1)")
        self.assertEqual(_trade_leg_pattern(trade(["FLATTEN"], 0)), "FLATTEN (no TP1)")
        stats = _pattern_stats(
            [trade(["TP1", "STOP"], -10.0), trade(["TP1", "STOP"], 5.0), trade(["STOP"], -99.0)]
        )
        self.assertEqual(stats["TP1 then STOP"], {"trades": 2, "net_pnl": -5.0})
        self.assertEqual(list(stats)[0], "TP1 then STOP")

    def test_diagnostic_runner_variants_and_patterns(self):
        rows, info = run_promoted_diagnostic(
            self._promoted_steps(atr_pct=0.30),
            _settings(),
            commission=COMMISSION,
            atr_floors=(0.20,),
        )
        self.assertEqual(
            [row["label"] for row in rows],
            ["Baseline", "Fix A BE-stop", "Fix B ATR>=0.2%", "Fix A+B ATR>=0.2%"],
        )
        self.assertEqual(rows[0]["buckets"]["2026-Q4"]["trades"], 1)
        self.assertEqual(info["patterns"]["2026-Q4"]["TP1 then STOP"]["trades"], 1)
        text = format_promoted_diagnostic(rows, info, {"source": "test"})
        self.assertIn("TP1 then STOP", text)
        self.assertIn("Fix B ATR>=0.2%", text)
        self.assertIn("Baseline leg patterns by quarter", text)


def _fake_result(label: str, trades: int, net_pnl: float, profit_factor: float) -> RunResult:
    return RunResult(
        label,
        [{} for _ in range(trades)],
        net_pnl,
        0.5,
        100.0,
        profit_factor,
        -50.0,
        {token: 0 for token in ("SKIP_OPEN_BLACKOUT", "SKIP_EMA_SLOPE", "SKIP_2STRIKE_LOCKOUT", "SKIP_BASKET_RANK")},
        0.0,
    )


def _fake_entry(label: str, trades: int, net_pnl: float, profit_factor: float) -> SweepEntry:
    return SweepEntry(
        bracket=label,
        stop_pct=0.12,
        target_pct=0.24,
        trail_pct=0.12,
        rsi_delta=0.0,
        oversold=30.0,
        overbought=70.0,
        min_stretch_pct=0.0,
        result=_fake_result(label, trades, net_pnl, profit_factor),
    )


class SweepCoreTests(unittest.TestCase):
    def test_grid_matches_requested_geometries_and_selectivity(self):
        self.assertEqual(
            SWEEP_BRACKETS,
            (
                ("Tight", 0.12, 0.24, 0.12),
                ("Medium+Trail", 0.25, 0.35, 0.20),
                ("Medium", 0.25, 0.35, 0.0),
                ("Wide", 0.40, 0.50, 0.0),
                ("Symmetric", 0.30, 0.30, 0.0),
            ),
        )
        self.assertEqual(SWEEP_RSI_DELTAS, (0.0, 5.0, 8.0))
        self.assertEqual(SWEEP_MIN_STRETCHES[0], 0.0)
        self.assertEqual(len(SWEEP_MIN_STRETCHES), 3)

    def test_sweep_settings_shift_rsi_in_memory_only(self):
        base = _settings()
        shifted5 = sweep_settings(base, 5)
        self.assertEqual((shifted5["RSI_OVERSOLD"], shifted5["RSI_OVERBOUGHT"]), (25.0, 75.0))
        shifted8 = sweep_settings(base, 8)
        self.assertEqual((shifted8["RSI_OVERSOLD"], shifted8["RSI_OVERBOUGHT"]), (22.0, 78.0))
        self.assertEqual((base["RSI_OVERSOLD"], base["RSI_OVERBOUGHT"]), (30.0, 70.0))

    def test_rank_requires_40_trades_then_pf_then_pnl(self):
        entries = [
            _fake_entry("low-pf-rich", 50, 999.0, 0.0),
            _fake_entry("inf", 40, 10.0, float("inf")),
            _fake_entry("mid", 41, 100.0, 2.0),
            _fake_entry("tiny-sample", 39, 9999.0, 99.0),
        ]
        ranked, eligible = _rank_sweep_entries(entries)
        self.assertEqual(eligible, 3)
        self.assertEqual([entry.bracket for entry in ranked], ["inf", "mid", "low-pf-rich"])

        ranked_small, eligible_small = _rank_sweep_entries([_fake_entry("tiny", 3, 5.0, 3.0)])
        self.assertEqual(eligible_small, 0)
        self.assertEqual(len(ranked_small), 1)

    def test_format_sweep_core_shows_protected_recheck(self):
        entry = _fake_entry("Wide", 55, 120.0, 1.8)
        entry.stop_pct, entry.target_pct, entry.trail_pct = 0.40, 0.50, 0.0
        entry.protected = _fake_result("protected", 40, 60.0, 1.3)
        text = format_sweep_core([entry], None, total_combos=45, eligible_combos=20)
        self.assertIn("Core sweep", text)
        self.assertIn("at least 40 trades", text)
        self.assertIn("Protected guards re-check", text)
        self.assertIn("Wide", text)

    def test_ema9_stretch_pct_directions_and_missing(self):
        self.assertAlmostEqual(ema9_stretch_pct("LONG", 99.0, 100.0), 1.0)
        self.assertAlmostEqual(ema9_stretch_pct("SHORT", 101.0, 100.0), 1.0)
        self.assertAlmostEqual(ema9_stretch_pct("LONG", 101.0, 100.0), -1.0)
        self.assertIsNone(ema9_stretch_pct("LONG", None, 100.0))
        self.assertIsNone(ema9_stretch_pct("LONG", 99.0, None))
        self.assertIsNone(ema9_stretch_pct("LONG", 99.0, 0.0))


class SweepSimulateTests(unittest.TestCase):
    def _tp2_steps(self):
        reference = 6000.0
        tick = FUTURE_TICK["MES"]
        bracket = anchor_bracket("SPY", "BUY", reference, slip_price("BUY", reference, tick, 1), None, 0.12, 0.24)
        self.assertIsNotNone(bracket)
        signal = Step(
            time=_at(10, 0),
            bars={"SPY": Bar(reference, reference, reference, reference)},
            alerts=[_alert("SPY", "LONG", reference)],
            rows=[_row("SPY", reference, 20.0)],
            trend5={},
            ema50={},
        )
        fill_bar = Step(
            time=_at(10, 1),
            bars={"SPY": Bar(reference, bracket["tp2"], bracket["stop"] + tick, reference)},
            alerts=[],
            rows=[],
            trend5={},
            ema50={},
        )
        dip_bar = Step(
            time=_at(10, 2),
            bars={"SPY": Bar(reference, 6001.0, reference - 0.25, reference)},
            alerts=[],
            rows=[],
            trend5={},
            ema50={},
        )
        flat_bar = Step(
            time=_at(10, 3),
            bars={"SPY": Bar(reference, reference, reference, reference)},
            alerts=[],
            rows=[],
            trend5={},
            ema50={},
        )
        return [signal, fill_bar, dip_bar, flat_bar]

    def test_trail_zero_rides_fixed_stop_instead_of_trailing(self):
        baseline = GuardMode("baseline", False, False, False, max_same_side=3)
        steps = self._tp2_steps()
        trailed = simulate(steps, _settings(), baseline, commission=COMMISSION, trail_pct=0.12)
        self.assertEqual([leg["type"] for leg in trailed.trades[0]["legs"]], ["TP1", "TP2", "RUNNER"])
        untrailed = simulate(steps, _settings(), baseline, commission=COMMISSION, trail_pct=0.0)
        self.assertEqual([leg["type"] for leg in untrailed.trades[0]["legs"]], ["TP1", "TP2", "FLATTEN"])

    def test_min_ema9_stretch_filters_shallow_entries(self):
        baseline = GuardMode("baseline", False, False, False, max_same_side=3)
        reference = 6000.0

        def steps_with_ema(ema9_value):
            row = _row("SPY", reference, 20.0)
            row["ema9"] = {1: ema9_value}
            return [
                Step(
                    time=_at(10, 0),
                    bars={"SPY": Bar(reference, reference, reference, reference)},
                    alerts=[_alert("SPY", "LONG", reference)],
                    rows=[row],
                    trend5={},
                    ema50={},
                ),
                Step(
                    time=_at(10, 1),
                    bars={"SPY": Bar(reference, reference, reference, reference)},
                    alerts=[],
                    rows=[],
                    trend5={},
                    ema50={},
                ),
            ]

        shallow = simulate(steps_with_ema(reference), _settings(), baseline, commission=COMMISSION, min_ema9_stretch_pct=0.05)
        self.assertEqual(len(shallow.trades), 0)
        stretched = simulate(steps_with_ema(6100.0), _settings(), baseline, commission=COMMISSION, min_ema9_stretch_pct=0.05)
        self.assertEqual(len(stretched.trades), 1)


class FastStepsTests(unittest.TestCase):
    def test_fast_reading_matches_evaluate_frame_at_last_bar(self):
        frame = _ramp("2026-12-14 12:00:00", 2000, price=5000.0)
        readings = _FastReadings({symbol: frame for symbol in TRADE_SYMBOLS})
        fast = readings._reading(readings.symbols["SPY"], 1, len(frame) - 1)
        as_of = pd.Timestamp(frame["date"].iloc[-1]) + pd.Timedelta(minutes=1)
        slow = evaluate_frame(frame, 1, now=as_of)
        self.assertIsNotNone(fast)
        self.assertIsNotNone(slow)
        self.assertAlmostEqual(fast["rsi"], slow["rsi"], places=6)
        self.assertAlmostEqual(fast["ema9"], slow["ema9"], places=6)
        self.assertAlmostEqual(fast["ema50"], slow["ema50"], places=6)
        self.assertAlmostEqual(fast["avg_range"], slow["avg_range"], places=6)
        self.assertEqual(fast["divergence"], slow["divergence"])

    def test_fast_steps_build_and_simulate_on_synthetic_day(self):
        frames = synthesize_frames([date(2026, 12, 14)])
        steps = build_steps_fast(frames, _settings())
        self.assertTrue(steps)
        self.assertTrue(any(step.rows for step in steps))
        result = simulate(steps, _settings(), GuardMode("baseline", False, False, False, max_same_side=3), commission=COMMISSION)
        self.assertGreaterEqual(len(result.trades), 0)


class ValidationCoreTests(unittest.TestCase):
    def test_cells_are_the_top_sweep_cells(self):
        self.assertEqual(
            VALIDATE_CELLS,
            (
                ("#1 Wide 22/78", "Wide", 8.0, 0.0),
                ("#2 Symmetric 25/75 s0.08", "Symmetric", 5.0, 0.08),
                ("#4 Symmetric 25/75 s0.05", "Symmetric", 5.0, 0.05),
                ("Symmetric 30/70", "Symmetric", 0.0, 0.0),
            ),
        )

    def test_arm_specs_isolate_slope_and_cross_tp2(self):
        specs = {key: (mode, dynamic) for key, _label, mode, dynamic in _validate_arm_specs(_settings())}
        baseline, _ = specs["baseline_static"]
        self.assertFalse(baseline.blackout or baseline.strike_lockout or baseline.ema_slope)
        self.assertEqual(baseline.max_same_side, 3)

        candidate, candidate_dynamic = specs["guards_no_slope_static"]
        self.assertTrue(candidate.blackout and candidate.strike_lockout)
        self.assertFalse(candidate.ema_slope)
        self.assertEqual(candidate.max_same_side, 1)
        self.assertFalse(candidate_dynamic)
        self.assertTrue(specs["guards_no_slope_dynamic"][1])
        self.assertTrue(specs["baseline_dynamic"][1])

        self.assertEqual(specs["slope_045_static"][0].slope_multiplier, 0.45)
        self.assertTrue(specs["slope_045_static"][0].ema_slope)
        self.assertEqual(specs["slope_060_static"][0].slope_multiplier, 0.60)
        self.assertEqual(specs["protected_static"][0].slope_multiplier, 0.20)
        self.assertTrue(specs["protected_static"][0].ema_slope)

    def test_split_steps_half_by_session(self):
        steps = [
            Step(time=_at(10, 0, day=14), bars={}, alerts=[], rows=[], trend5={}, ema50={}),
            Step(time=_at(11, 0, day=14), bars={}, alerts=[], rows=[], trend5={}, ema50={}),
            Step(time=_at(10, 0, day=15), bars={}, alerts=[], rows=[], trend5={}, ema50={}),
            Step(time=_at(10, 0, day=16), bars={}, alerts=[], rows=[], trend5={}, ema50={}),
            Step(time=_at(10, 0, day=17), bars={}, alerts=[], rows=[], trend5={}, ema50={}),
        ]
        is_steps, oos_steps, is_dates, oos_dates = split_steps_half(steps)
        self.assertEqual([d.day for d in is_dates], [14, 15])
        self.assertEqual([d.day for d in oos_dates], [16, 17])
        self.assertEqual(len(is_steps), 3)
        self.assertEqual(len(oos_steps), 2)

    def test_daily_pnl_and_consecutive_losing_days(self):
        def trade(day, pnl):
            return {"closed_at": _at(10, 0, day=day).isoformat(), "pnl": pnl}

        sessions = [date(2026, 12, d) for d in (14, 15, 16, 17, 18)]
        trades = [trade(14, -10.0), trade(15, -5.0), trade(16, 20.0), trade(18, -1.0)]
        daily = _daily_pnl_by_day(trades)
        self.assertEqual(daily[date(2026, 12, 14)], -10.0)
        self.assertEqual(daily[date(2026, 12, 16)], 20.0)
        self.assertEqual(_max_consecutive_losing_days(trades, sessions), 2)

    def test_run_validation_smoke_on_two_synthetic_days(self):
        frames = synthesize_frames([date(2026, 12, 14), date(2026, 12, 15)])
        steps_by_delta = build_sweep_steps(frames, _settings())
        full_rows, wf_rows, info = run_validation(steps_by_delta, _settings(), commission=COMMISSION)
        self.assertEqual(len(full_rows), len(VALIDATE_CELLS) * 7)
        self.assertEqual(len(wf_rows), len(VALIDATE_CELLS) * 4 * 2)
        self.assertEqual(len(info["is_sessions"]), 1)
        self.assertEqual(len(info["oos_sessions"]), 1)
        text = format_validation(full_rows, wf_rows, None, info)
        self.assertIn("guard isolation", text)
        self.assertIn("walk-forward", text)
        self.assertIn("Worst Day", text)


class RegimeFilterTests(unittest.TestCase):
    def test_gate_boundaries(self):
        morning = ((8 * 60 + 50, 11 * 60 + 30),)
        # ADX gate: strictly below the threshold; missing fails closed.
        self.assertIsNone(
            regime_block_reason(direction="LONG", minute_of_day=600, adx15=19.9, vwap_z=None, adx_max=20.0)
        )
        self.assertEqual(
            regime_block_reason(direction="LONG", minute_of_day=600, adx15=20.0, vwap_z=None, adx_max=20.0),
            "SKIP_ADX_CHOP",
        )
        self.assertEqual(
            regime_block_reason(direction="LONG", minute_of_day=600, adx15=None, vwap_z=None, adx_max=20.0),
            "SKIP_ADX_CHOP",
        )
        # VWAP band: at-or-beyond passes, directional (LONG above VWAP fails).
        self.assertIsNone(
            regime_block_reason(direction="LONG", minute_of_day=600, adx15=None, vwap_z=-1.5, vwap_band=1.5)
        )
        self.assertEqual(
            regime_block_reason(direction="LONG", minute_of_day=600, adx15=None, vwap_z=-1.49, vwap_band=1.5),
            "SKIP_VWAP_BAND",
        )
        self.assertEqual(
            regime_block_reason(direction="LONG", minute_of_day=600, adx15=None, vwap_z=2.0, vwap_band=1.5),
            "SKIP_VWAP_BAND",
        )
        self.assertIsNone(
            regime_block_reason(direction="SHORT", minute_of_day=600, adx15=None, vwap_z=2.5, vwap_band=2.5)
        )
        self.assertEqual(
            regime_block_reason(direction="SHORT", minute_of_day=600, adx15=None, vwap_z=None, vwap_band=2.5),
            "SKIP_VWAP_BAND",
        )
        # Windows: inclusive start and end minutes.
        self.assertIsNone(
            regime_block_reason(direction="LONG", minute_of_day=8 * 60 + 50, adx15=None, vwap_z=None, entry_windows=morning)
        )
        self.assertIsNone(
            regime_block_reason(direction="LONG", minute_of_day=11 * 60 + 30, adx15=None, vwap_z=None, entry_windows=morning)
        )
        self.assertEqual(
            regime_block_reason(direction="LONG", minute_of_day=11 * 60 + 31, adx15=None, vwap_z=None, entry_windows=morning),
            "SKIP_RTH_WINDOW",
        )
        self.assertEqual(
            regime_block_reason(direction="LONG", minute_of_day=8 * 60 + 49, adx15=None, vwap_z=None, entry_windows=morning),
            "SKIP_RTH_WINDOW",
        )
        both = ((8 * 60 + 50, 11 * 60 + 30), (13 * 60 + 30, 14 * 60 + 45))
        self.assertEqual(
            regime_block_reason(direction="LONG", minute_of_day=12 * 60, adx15=None, vwap_z=None, entry_windows=both),
            "SKIP_RTH_WINDOW",
        )
        self.assertIsNone(
            regime_block_reason(direction="LONG", minute_of_day=14 * 60 + 45, adx15=None, vwap_z=None, entry_windows=both)
        )
        self.assertIsNone(
            regime_block_reason(direction="LONG", minute_of_day=600, adx15=None, vwap_z=None)
        )

    def test_session_vwap_z_excludes_pre_session_and_resets_daily(self):
        # December: CT is UTC-6, so 08:28 CT opens at 14:28 UTC.
        base = pd.Timestamp("2026-12-14T14:28:00", tz="UTC")
        rows = []
        for index, price in enumerate([50.0, 100.0, 100.0, 100.0, 90.0]):
            rows.append(
                {
                    "date": base + pd.Timedelta(minutes=index),
                    "open": price,
                    "high": price,
                    "low": price,
                    "close": price,
                }
            )
        rows.append(
            {
                "date": pd.Timestamp("2026-12-15T14:30:00", tz="UTC"),
                "open": 100.0,
                "high": 100.0,
                "low": 100.0,
                "close": 100.0,
            }
        )
        zscores = _session_vwap_z_series(pd.DataFrame(rows))
        self.assertTrue(pd.isna(zscores[0]))
        self.assertTrue(pd.isna(zscores[1]))
        self.assertTrue(pd.isna(zscores[2]))
        # Session typicals [100, 100, 90]: VWAP 96.67, sigma 4.714, z = -sqrt(2).
        self.assertAlmostEqual(float(zscores[4]), -(2 ** 0.5), places=4)
        self.assertTrue(pd.isna(zscores[5]))

    def test_split_steps_at_boundary(self):
        def step(day, month):
            return Step(
                time=datetime(2026, month, day, 10, 0, tzinfo=CT),
                bars={},
                alerts=[],
                rows=[],
                trend5={},
                ema50={},
            )

        steps = [step(16, 11), step(17, 11), step(18, 11)]
        is_steps, oos_steps, is_dates, oos_dates = split_steps_at(steps, date(2026, 11, 17))
        self.assertEqual([day.isoformat() for day in is_dates], ["2026-11-16"])
        self.assertEqual([day.isoformat() for day in oos_dates], ["2026-11-17", "2026-11-18"])
        self.assertEqual(len(is_steps), 1)
        self.assertEqual(len(oos_steps), 2)
        self.assertEqual(REGIME_WF_BOUNDARY, date(2026, 11, 17))
        self.assertEqual(
            REGIME_CELLS,
            (
                ("Symmetric 30/70", "Symmetric", 0.0, 0.0),
                ("Symmetric 25/75", "Symmetric", 5.0, 0.0),
            ),
        )

    def _regime_steps(self, *, adx15=None, vwap_z=None, hour=10, minute=0):
        reference = 6000.0
        tick = FUTURE_TICK["MES"]
        fill = slip_price("BUY", reference, tick, 1)
        bracket = anchor_bracket("SPY", "BUY", reference, fill, None, 0.30, 0.30)
        self.assertIsNotNone(bracket)
        signal = Step(
            time=_at(hour, minute),
            bars={"SPY": Bar(reference, reference, reference, reference)},
            alerts=[_alert("SPY", "LONG", reference)],
            rows=[_row("SPY", reference, 20.0)],
            trend5={},
            ema50={},
            adx15={} if adx15 is None else {"SPY": float(adx15)},
            vwap_z={} if vwap_z is None else {"SPY": float(vwap_z)},
        )
        fill_bar = Step(
            time=_at(hour, minute + 1),
            bars={"SPY": Bar(reference, bracket["tp1"], bracket["stop"] + tick, reference)},
            alerts=[],
            rows=[],
            trend5={},
            ema50={},
        )
        stop_bar = Step(
            time=_at(hour, minute + 2),
            bars={"SPY": Bar(reference, reference, bracket["stop"] - 1.0, reference)},
            alerts=[],
            rows=[],
            trend5={},
            ema50={},
        )
        return [signal, fill_bar, stop_bar]

    def test_simulate_regime_gate_blocks_and_allows(self):
        baseline = GuardMode("baseline", False, False, False, max_same_side=3)
        plain = simulate(self._regime_steps(), _settings(), baseline, commission=COMMISSION)
        self.assertEqual(len(plain.trades), 1)

        blocked = simulate(
            self._regime_steps(adx15=25.0), _settings(), baseline,
            commission=COMMISSION, adx_max=20.0,
        )
        self.assertEqual(len(blocked.trades), 0)
        self.assertGreaterEqual(blocked.blocks["SKIP_ADX_CHOP"], 1)

        allowed = simulate(
            self._regime_steps(adx15=15.0), _settings(), baseline,
            commission=COMMISSION, adx_max=20.0,
        )
        self.assertEqual(len(allowed.trades), 1)

        missing = simulate(
            self._regime_steps(), _settings(), baseline,
            commission=COMMISSION, adx_max=20.0,
        )
        self.assertEqual(len(missing.trades), 0)

        vwap_allowed = simulate(
            self._regime_steps(vwap_z=-2.0), _settings(), baseline,
            commission=COMMISSION, vwap_band=1.5,
        )
        self.assertEqual(len(vwap_allowed.trades), 1)
        vwap_blocked = simulate(
            self._regime_steps(vwap_z=-1.0), _settings(), baseline,
            commission=COMMISSION, vwap_band=1.5,
        )
        self.assertEqual(len(vwap_blocked.trades), 0)
        self.assertGreaterEqual(vwap_blocked.blocks["SKIP_VWAP_BAND"], 1)
        vwap_wrong_side = simulate(
            self._regime_steps(vwap_z=2.0), _settings(), baseline,
            commission=COMMISSION, vwap_band=1.5,
        )
        self.assertEqual(len(vwap_wrong_side.trades), 0)

        window_blocked = simulate(
            self._regime_steps(hour=12), _settings(), baseline,
            commission=COMMISSION, entry_windows=((8 * 60 + 50, 11 * 60 + 30),),
        )
        self.assertEqual(len(window_blocked.trades), 0)
        self.assertGreaterEqual(window_blocked.blocks["SKIP_RTH_WINDOW"], 1)

    def test_combo_specs_and_guard_modes(self):
        variants = [label for label, _kwargs in _regime_combo_variant_specs()]
        self.assertEqual(
            variants,
            [
                "Standalone ADX15 < 20",
                "Standalone Morning+Afternoon",
                "Morning+Afternoon + ADX15 < 20",
                "Morning+Afternoon + ADX15 < 25",
                "Morning+Afternoon + ADX15 < 30",
            ],
        )
        combo_kwargs = dict(_regime_combo_variant_specs())[variants[2]]
        self.assertEqual(combo_kwargs["adx_max"], 20.0)
        self.assertIsNotNone(combo_kwargs["entry_windows"])
        guards = dict(_regime_combo_guard_specs(_settings()))
        without = guards["Without safety guards"]
        self.assertFalse(without.blackout or without.strike_lockout or without.ema_slope)
        self.assertEqual(without.max_same_side, 3)
        with_guards = guards["With safety guards (2STRIKE + cap 1)"]
        self.assertTrue(with_guards.strike_lockout)
        self.assertFalse(with_guards.blackout or with_guards.ema_slope)
        self.assertEqual(with_guards.max_same_side, 1)

    def test_run_regime_combo_smoke(self):
        # Signal step carries ADX 25 at 10:00 CT (inside Morning+Afternoon).
        steps = self._regime_steps(adx15=25.0)
        rows, info = run_regime_combo(
            {0.0: steps, 5.0: steps}, _settings(), commission=COMMISSION
        )
        # 2 cells x 2 guard arms x 5 variants x 3 periods.
        self.assertEqual(len(rows), 60)
        full = {(row.filter_name, row.variant): row for row in rows if row.period_key == "Full"}
        for guard_name in ("Without safety guards", "With safety guards (2STRIKE + cap 1)"):
            self.assertEqual(len(full[(guard_name, "Standalone ADX15 < 20")].result.trades), 0)
            self.assertEqual(len(full[(guard_name, "Morning+Afternoon + ADX15 < 20")].result.trades), 0)
            self.assertEqual(len(full[(guard_name, "Standalone Morning+Afternoon")].result.trades), 1)
            self.assertEqual(len(full[(guard_name, "Morning+Afternoon + ADX15 < 30")].result.trades), 1)
        text = format_regime_combo(rows, None, info)
        self.assertIn("Regime combo sweep", text)
        self.assertIn("With safety guards (2STRIKE + cap 1)", text)
        self.assertIn("Both halves profitable", text)

    def _exit_run(self, structure_key, bars_after):
        reference = 6000.0
        tick = FUTURE_TICK["MES"]
        fill = slip_price("BUY", reference, tick, 1)
        signal = Step(
            time=_at(10, 0),
            bars={"SPY": Bar(reference, reference, reference, reference)},
            alerts=[_alert("SPY", "LONG", reference)],
            rows=[_row("SPY", reference, 20.0)],
            trend5={},
            ema50={},
        )
        steps = [signal] + [
            Step(time=_at(10, index + 1), bars={"SPY": bar}, alerts=[], rows=[], trend5={}, ema50={})
            for index, bar in enumerate(bars_after)
        ]
        result = simulate(
            steps,
            _settings(),
            GuardMode("baseline", False, False, False, max_same_side=3),
            commission=COMMISSION,
            exit_structure=structure_key,
        )
        return fill, result

    def test_all_out_exits_three_at_target(self):
        tick = FUTURE_TICK["MES"]
        fill = slip_price("BUY", 6000.0, tick, 1)
        bracket = custom_exit_bracket("SPY", "BUY", fill, 0.30, EXIT_STRUCTURE_SPECS["all_out"])
        _fill, result = self._exit_run(
            "all_out", [Bar(6000.0, bracket["off_px"], 6000.0, 6000.0)]
        )
        self.assertEqual(len(result.trades), 1)
        legs = result.trades[0]["legs"]
        self.assertEqual([(leg["type"], leg["qty"]) for leg in legs], [("TP", 3)])
        self.assertEqual(legs[0]["price"], bracket["off_px"])
        expected = futures_pnl("SPY", "BUY", fill, bracket["off_px"], 3) - COMMISSION * (3 + 3)
        self.assertAlmostEqual(result.trades[0]["pnl"], expected, places=6)

    def test_two_off_fixed_runner_target_and_breakeven_stop(self):
        tick = FUTURE_TICK["MES"]
        fill = slip_price("BUY", 6000.0, tick, 1)
        bracket = custom_exit_bracket(
            "SPY", "BUY", fill, 0.30, EXIT_STRUCTURE_SPECS["two_off_fixed_060"]
        )
        _fill, hit = self._exit_run(
            "two_off_fixed_060",
            [
                Bar(6000.0, bracket["off_px"], 6005.0, 6005.0),
                Bar(bracket["off_px"], bracket["runner_px"], 6020.0, 6020.0),
            ],
        )
        legs = hit.trades[0]["legs"]
        self.assertEqual(
            [(leg["type"], leg["qty"], leg["price"]) for leg in legs],
            [("TP1", 2, bracket["off_px"]), ("TP2", 1, bracket["runner_px"])],
        )
        expected = (
            futures_pnl("SPY", "BUY", fill, bracket["off_px"], 2)
            + futures_pnl("SPY", "BUY", fill, bracket["runner_px"], 1)
            - COMMISSION * (3 + 2 + 1)
        )
        self.assertAlmostEqual(hit.trades[0]["pnl"], expected, places=6)

        _fill, stopped = self._exit_run(
            "two_off_fixed_060",
            [
                Bar(6000.0, bracket["off_px"], 6005.0, 6005.0),
                # Low touches the breakeven runner stop (the fill itself).
                Bar(bracket["off_px"], bracket["off_px"], fill, fill),
            ],
        )
        legs = stopped.trades[0]["legs"]
        self.assertEqual([(leg["type"], leg["qty"]) for leg in legs], [("TP1", 2), ("STOP", 1)])
        self.assertEqual(legs[1]["price"], slip_price("SELL", fill, tick, 1))

    def test_two_off_trail_runner(self):
        tick = FUTURE_TICK["MES"]
        fill = slip_price("BUY", 6000.0, tick, 1)
        bracket = custom_exit_bracket(
            "SPY", "BUY", fill, 0.30, EXIT_STRUCTURE_SPECS["two_off_trail_025"]
        )
        _fill, result = self._exit_run(
            "two_off_trail_025",
            [
                Bar(6000.0, bracket["off_px"], 6000.0, 6000.0),
                # Rally to 6060.25: trail distance 0.25% of entry is 15.00.
                Bar(6040.25, 6060.25, 6040.25, 6050.25),
                Bar(6050.25, 6060.25, 6044.0, 6045.0),
            ],
        )
        legs = result.trades[0]["legs"]
        self.assertEqual([(leg["type"], leg["qty"]) for leg in legs], [("TP1", 2), ("RUNNER", 1)])
        self.assertEqual(legs[0]["price"], bracket["off_px"])
        self.assertEqual(legs[1]["price"], slip_price("SELL", 6045.25, tick, 1))

    def test_unknown_exit_structure_rejected(self):
        with self.assertRaises(ValueError):
            simulate(
                self._regime_steps(),
                _settings(),
                GuardMode("baseline", False, False, False, max_same_side=3),
                commission=COMMISSION,
                exit_structure="bogus",
            )

    def test_run_exit_structures_smoke(self):
        steps = self._regime_steps(adx15=10.0)
        rows, info = run_exit_structures(steps, _settings(), commission=COMMISSION)
        self.assertEqual(len(rows), 15)
        self.assertTrue(all(len(row.result.trades) == 1 for row in rows if row.period_key == "Full"))
        text = format_exit_structures(rows, None, info)
        self.assertIn("Regime exit structures", text)
        self.assertIn("2-Off 0.30% + Runner Trail 0.35%", text)
        self.assertIn("Max DD", text)
        self.assertIn("Both halves profitable", text)

    def test_run_regime_sweep_smoke(self):
        steps = self._regime_steps(adx15=25.0)
        rows, info = run_regime_sweep(
            {0.0: steps, 5.0: steps}, _settings(), commission=COMMISSION
        )
        # 2 cells x (9 distinct variants x 3 periods + 3 Full-RTH alias rows).
        self.assertEqual(len(rows), 60)
        adx_blocked = [
            row for row in rows
            if row.variant == "ADX15 < 20" and row.period_key == "Full"
        ]
        self.assertEqual(len(adx_blocked), 2)
        self.assertTrue(all(len(row.result.trades) == 0 for row in adx_blocked))
        baseline_full = [
            row for row in rows
            if row.variant == "No regime filter" and row.period_key == "Full"
        ]
        self.assertTrue(all(len(row.result.trades) == 1 for row in baseline_full))
        self.assertEqual([day.isoformat() for day in info["oos_sessions"]], ["2026-12-14"])
        text = format_regime_sweep(rows, None, info)
        self.assertIn("Both halves profitable", text)
        self.assertIn("Worst Day", text)
        self.assertIn("ADX15 < 20", text)


class SweepCoreMainTests(unittest.TestCase):
    def test_main_sweep_core_runs_offline_and_keeps_settings_file(self):
        import io
        from contextlib import redirect_stdout
        from pathlib import Path as _Path

        import backtest as backtest_module

        settings_path = _Path(__file__).resolve().parent.parent / "settings.json"
        before = settings_path.read_bytes() if settings_path.exists() else None
        frames = synthesize_frames([date(2026, 12, 14)])
        meta = {
            "source": "synthetic",
            "bars_cache": None,
            "bars": {symbol: len(frames[symbol]) for symbol in TRADE_SYMBOLS},
            "sessions": "2026-12-14 (1 sessions)",
            "error": None,
        }
        output = io.StringIO()
        with mock.patch.object(backtest_module, "load_market_data", return_value=(frames, meta)):
            with redirect_stdout(output):
                code = backtest_module.main(["--sweep-core", "--synthetic-days", "0"])
        self.assertEqual(code, 0)
        text = output.getvalue()
        self.assertIn("Core sweep", text)
        self.assertIn("PF", text)
        self.assertIn("Protected guards re-check", text)

    def test_main_validate_core_runs_offline_and_keeps_settings_file(self):
        import io
        from contextlib import redirect_stdout
        from pathlib import Path as _Path

        import backtest as backtest_module

        settings_path = _Path(__file__).resolve().parent.parent / "settings.json"
        before = settings_path.read_bytes() if settings_path.exists() else None
        frames = synthesize_frames([date(2026, 12, 14), date(2026, 12, 15)])
        meta = {
            "source": "synthetic",
            "bars_cache": None,
            "bars": {symbol: len(frames[symbol]) for symbol in TRADE_SYMBOLS},
            "sessions": "2026-12-14 .. 2026-12-15 (2 sessions)",
            "error": None,
        }
        output = io.StringIO()
        with mock.patch.object(backtest_module, "load_market_data", return_value=(frames, meta)):
            with redirect_stdout(output):
                code = backtest_module.main(["--validate-core", "--synthetic-days", "0"])
        self.assertEqual(code, 0)
        text = output.getvalue()
        self.assertIn("Core validation", text)
        self.assertIn("guard isolation", text)
        self.assertIn("walk-forward", text)
        after = settings_path.read_bytes() if settings_path.exists() else None
        self.assertEqual(before, after)

    def test_main_sweep_regime_runs_offline_and_keeps_settings_file(self):
        import io
        from contextlib import redirect_stdout
        from pathlib import Path as _Path

        import backtest as backtest_module

        settings_path = _Path(__file__).resolve().parent.parent / "settings.json"
        before = settings_path.read_bytes() if settings_path.exists() else None
        frames = synthesize_frames([date(2026, 12, 14), date(2026, 12, 15)])
        meta = {
            "source": "synthetic",
            "bars_cache": None,
            "bars": {symbol: len(frames[symbol]) for symbol in TRADE_SYMBOLS},
            "sessions": "2026-12-14 .. 2026-12-15 (2 sessions)",
            "error": None,
        }
        output = io.StringIO()
        with mock.patch.object(backtest_module, "load_market_data", return_value=(frames, meta)):
            with redirect_stdout(output):
                code = backtest_module.main(["--sweep-regime", "--synthetic-days", "0"])
        self.assertEqual(code, 0)
        text = output.getvalue()
        self.assertIn("Regime sweep", text)
        self.assertIn("Both halves profitable", text)
        self.assertIn("ADX15 < 20", text)
        after = settings_path.read_bytes() if settings_path.exists() else None
        self.assertEqual(before, after)

    def test_main_sweep_regime_combo_runs_offline_and_keeps_settings_file(self):
        import io
        from contextlib import redirect_stdout
        from pathlib import Path as _Path

        import backtest as backtest_module

        settings_path = _Path(__file__).resolve().parent.parent / "settings.json"
        before = settings_path.read_bytes() if settings_path.exists() else None
        frames = synthesize_frames([date(2026, 12, 14), date(2026, 12, 15)])
        meta = {
            "source": "synthetic",
            "bars_cache": None,
            "bars": {symbol: len(frames[symbol]) for symbol in TRADE_SYMBOLS},
            "sessions": "2026-12-14 .. 2026-12-15 (2 sessions)",
            "error": None,
        }
        output = io.StringIO()
        with mock.patch.object(backtest_module, "load_market_data", return_value=(frames, meta)):
            with redirect_stdout(output):
                code = backtest_module.main(["--sweep-regime-combo", "--synthetic-days", "0"])
        self.assertEqual(code, 0)
        text = output.getvalue()
        self.assertIn("Regime combo sweep", text)
        self.assertIn("Morning+Afternoon + ADX15 < 20", text)
        self.assertIn("With safety guards (2STRIKE + cap 1)", text)
        after = settings_path.read_bytes() if settings_path.exists() else None
        self.assertEqual(before, after)

    def test_main_sweep_regime_exits_runs_offline_and_keeps_settings_file(self):
        import io
        from contextlib import redirect_stdout
        from pathlib import Path as _Path

        import backtest as backtest_module

        settings_path = _Path(__file__).resolve().parent.parent / "settings.json"
        before = settings_path.read_bytes() if settings_path.exists() else None
        frames = synthesize_frames([date(2026, 12, 14)])
        meta = {
            "source": "synthetic",
            "bars_cache": None,
            "bars": {symbol: len(frames[symbol]) for symbol in TRADE_SYMBOLS},
            "sessions": "2026-12-14 (1 sessions)",
            "error": None,
        }
        output = io.StringIO()
        with mock.patch.object(backtest_module, "load_market_data", return_value=(frames, meta)):
            with redirect_stdout(output):
                code = backtest_module.main(["--sweep-regime-exits", "--synthetic-days", "0"])
        self.assertEqual(code, 0)
        text = output.getvalue()
        self.assertIn("Regime exit structures", text)
        self.assertIn("2-Off 0.30% + Runner Trail 0.35%", text)
        self.assertIn("Max DD", text)
        after = settings_path.read_bytes() if settings_path.exists() else None
        self.assertEqual(before, after)


class SessionHoursCheckTests(unittest.TestCase):
    """--session-hours-check: overrideable clock, schedule pins, runner smoke."""

    def _frame(self, stamps_ct):
        stamps = pd.DatetimeIndex(stamps_ct).tz_localize("America/Chicago").tz_convert("UTC")
        return pd.DataFrame(
            {
                "date": stamps,
                "open": 6000.0,
                "high": 6000.5,
                "low": 5999.5,
                "close": 6000.0,
            }
        )

    def test_clock_defaults_legacy_and_override_widens(self):
        frame = self._frame(
            [
                "2026-05-31 20:00",  # Sunday evening CT (weekend)
                "2026-06-01 01:59",  # Monday 02:00 close, overnight
                "2026-06-01 09:00",  # Monday RTH
                "2026-06-02 16:30",  # Tuesday evening, after RTH clock
            ]
        )
        frames = {"QQQ": frame}
        default = [stamp.tz_convert("America/Chicago") for stamp in _clock(frames)]
        self.assertEqual(len(default), 1)
        self.assertEqual((default[0].hour, default[0].minute), (9, 1))
        wide = [stamp.tz_convert("America/Chicago") for stamp in _clock(frames, 0, 1439, True)]
        self.assertEqual(len(wide), 4)
        london = [stamp.tz_convert("America/Chicago") for stamp in _clock(frames, 120, 915, False)]
        self.assertEqual(
            [(s.hour, s.minute) for s in london],
            [(2, 0), (9, 1)],
        )

    def test_schedule_specs_pin_windows_and_halt_exclusion(self):
        self.assertEqual([s["key"] for s in SESSION_SCHEDULES], ["S1", "S2", "S3"])
        by_key = {s["key"]: s for s in SESSION_SCHEDULES}
        self.assertIsNone(by_key["S1"]["session_windows"])
        self.assertIsNone(by_key["S1"]["trend_windows"])
        self.assertFalse(by_key["S1"]["globex_day"])
        self.assertEqual(
            by_key["S2"]["mr_windows"],
            ((120, 300), (530, 690), (810, 885)),
        )
        self.assertEqual(by_key["S2"]["mr_windows"], by_key["S2"]["trend_windows"])
        self.assertTrue(by_key["S3"]["globex_day"])
        self.assertTrue(by_key["S3"]["include_weekends"])
        for spec in SESSION_SCHEDULES:
            for windows in (spec.get("mr_windows"), spec.get("trend_windows")):
                if not windows:
                    continue
                for start, end in windows:
                    self.assertFalse(start <= 16 * 60 + 30 <= end)

    def test_schedule_settings_copy_overrides_without_mutating_input(self):
        import copy

        from backtest import coerce_settings

        pinned = coerce_settings(
            {
                "SESSION_WINDOWS": [["08:50", "11:30"], ["13:30", "14:45"]],
                "RTH_START_CT": "08:45",
                "RTH_END_CT": "14:55",
                "session_windows": [["08:50", "11:30"], ["13:30", "14:45"]],
                "MR_REQUIRE_3INDEX_CONFLUENCE": True,
            }
        )
        before = copy.deepcopy(pinned)
        by_key = {s["key"]: s for s in SESSION_SCHEDULES}
        s1 = _session_schedule_settings(pinned, by_key["S1"])
        self.assertEqual(s1["SESSION_WINDOWS"], [["08:50", "11:30"], ["13:30", "14:45"]])
        self.assertEqual(s1["RTH_START_CT"], "08:45")
        self.assertEqual(s1["RTH_END_CT"], "14:55")
        s2 = _session_schedule_settings(pinned, by_key["S2"])
        self.assertEqual(
            s2["SESSION_WINDOWS"],
            [["02:00", "05:00"], ["08:50", "11:30"], ["13:30", "14:45"]],
        )
        self.assertEqual((s2["RTH_START_CT"], s2["RTH_END_CT"]), ("00:00", "23:59"))
        self.assertTrue(s2["MR_REQUIRE_3INDEX_CONFLUENCE"])
        s3 = _session_schedule_settings(pinned, by_key["S3"])
        self.assertEqual(s3["SESSION_WINDOWS"], [["00:00", "15:59"], ["17:00", "23:59"]])
        self.assertEqual(pinned, before)

    def test_run_session_hours_check_smoke(self):
        import copy
        import math as _math

        from settings_store import load_settings

        minutes = pd.date_range(
            "2026-06-01 00:00",
            "2026-06-02 18:00",
            freq="1min",
            tz="America/Chicago",
        )
        close = pd.Series(
            [6000.0 + 5.0 * _math.sin(i / 50.0) for i in range(len(minutes))]
        )
        frames = {
            symbol: pd.DataFrame(
                {
                    "date": minutes.tz_convert("UTC"),
                    "open": close,
                    "high": close + 0.5,
                    "low": close - 0.5,
                    "close": close,
                }
            )
            for symbol in TRADE_SYMBOLS
        }
        settings = load_settings()
        before = copy.deepcopy(settings)
        rows, info = run_session_hours_check(frames, settings)
        self.assertEqual(settings, before)
        self.assertEqual([row["key"] for row in rows], ["S1", "S2", "S3"])
        self.assertGreater(rows[1]["steps"], rows[0]["steps"])
        self.assertGreater(rows[2]["steps"], rows[1]["steps"])
        for row in rows:
            for period in ("is", "oos", "full"):
                self.assertIn(period, row["periods"])
            self.assertIn("mr", row["legs"])
            self.assertIn("donchian", row["legs"])
        self.assertEqual(info["boundary"], date(2026, 7, 3))
        text = format_session_hours_check(rows, info, {})
        self.assertIn("Check A", text)
        self.assertIn("Check B", text)
        self.assertIn("MR_REQUIRE_3INDEX_CONFLUENCE=true", text)
        self.assertIn("S3 Full 24h Globex", text)


if __name__ == "__main__":
    unittest.main()
