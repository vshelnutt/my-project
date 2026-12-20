"""Operational upgrades: stale-data guard, bracket watchdog, telemetry.

Covers SKIP_STALE_DATA (pure + guardrail order + _consider wiring),
the bracket-integrity watchdog (missing protective stop -> warning +
one Discord alert per episode), daily blocked-signal counters and
entry-slippage recording/aggregation (nightly_review), the EOD recap
section, and the read-only --symbol-breakdown aggregation. No broker
socket: the fake IB mirrors tests/test_trend_protection.
"""

import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd

import nightly_review
from backtest import (
    CONFLUENCE_BOOST4_SPLITS,
    CONFLUENCE_BOOST6_SPLITS,
    CONFLUENCE_VARIANTS,
    WALKFORWARD_VARIANTS,
    Bar,
    GuardMode,
    Step,
    _Position,
    _filter_steps_to_symbols,
    anchor_bracket,
    confluence_alignment,
    confluence_breakdown,
    format_symbol_breakdown,
    format_symbol_walkforward,
    format_test_confluence,
    simulate_portfolio,
    symbol_breakdown,
    walkforward_period_stats,
)
from eod_chart import format_discord_recap
from trader import (
    PaperTrader,
    bar_age_seconds,
    entry_slippage,
    guardrail_decision,
    has_working_protective_stop,
    stale_bar_reason,
)

CT = ZoneInfo("America/Chicago")


def at(hour, minute, day=14):
    return datetime(2026, 12, day, hour, minute, tzinfo=CT)


def _guardrail_kwargs(**overrides):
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
        daily_pnl=0.0,
        max_daily_loss=750.0,
        halted=False,
        fresh=True,
        score=3,
    )
    kwargs.update(overrides)
    return kwargs


class StaleBarReasonTests(unittest.TestCase):
    def test_boundary_exactly_at_limit_allowed_older_blocked(self):
        moment = at(10, 0)
        self.assertIsNone(stale_bar_reason(moment - timedelta(seconds=89), moment))
        self.assertIsNone(stale_bar_reason(moment - timedelta(seconds=90), moment))
        blocked = stale_bar_reason(moment - timedelta(seconds=91), moment)
        self.assertIn("SKIP_STALE_DATA", blocked)
        self.assertIn("91s old", blocked)

    def test_accepts_pandas_timestamps_and_strings(self):
        moment = at(10, 0)
        stamp = pd.Timestamp(moment - timedelta(seconds=120))
        self.assertIn("SKIP_STALE_DATA", stale_bar_reason(stamp, moment))
        self.assertIsNone(
            stale_bar_reason(pd.Timestamp(moment - timedelta(seconds=10)), moment)
        )
        self.assertIn(
            "SKIP_STALE_DATA",
            stale_bar_reason((moment - timedelta(seconds=300)).isoformat(), moment),
        )

    def test_missing_or_unparseable_fails_closed(self):
        moment = at(10, 0)
        self.assertIn("SKIP_STALE_DATA", stale_bar_reason(None, moment))
        self.assertIn("unavailable", stale_bar_reason(None, moment))
        self.assertIn("SKIP_STALE_DATA", stale_bar_reason("not-a-time", moment))

    def test_inactive_window_and_disabled_limit_are_silent(self):
        moment = at(10, 0)
        stale = moment - timedelta(seconds=3600)
        self.assertIsNone(stale_bar_reason(stale, moment, active_window=False))
        self.assertIsNone(stale_bar_reason(stale, moment, max_age_seconds=0))

    def test_future_bar_is_fresh_not_stale(self):
        moment = at(10, 0)
        future = moment + timedelta(seconds=30)
        self.assertEqual(bar_age_seconds(future, moment), 0.0)
        self.assertIsNone(stale_bar_reason(future, moment))

    def test_age_seconds_values(self):
        moment = at(10, 0)
        self.assertEqual(bar_age_seconds(moment - timedelta(seconds=45), moment), 45.0)
        self.assertIsNone(bar_age_seconds(None, moment))


class GuardrailStaleOrderingTests(unittest.TestCase):
    def test_stale_blocks_after_freshness(self):
        allowed, reason = guardrail_decision(
            **_guardrail_kwargs(stale_data_reason="SKIP_STALE_DATA: 120s old")
        )
        self.assertFalse(allowed)
        self.assertIn("SKIP_STALE_DATA", reason)

    def test_stale_beats_blackout_but_not_quote_freshness(self):
        allowed, reason = guardrail_decision(
            **_guardrail_kwargs(
                stale_data_reason="SKIP_STALE_DATA: 120s old",
                open_blackout_reason="SKIP_OPEN_BLACKOUT: 08:30-08:50 CT",
            )
        )
        self.assertFalse(allowed)
        self.assertIn("SKIP_STALE_DATA", reason)
        allowed, reason = guardrail_decision(
            **_guardrail_kwargs(
                fresh=False,
                stale_data_reason="SKIP_STALE_DATA: 120s old",
            )
        )
        self.assertFalse(allowed)
        self.assertEqual(reason, "quote is stale")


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


def _trader(directory):
    trader = PaperTrader(
        journal_path=Path(directory) / "trade_journal.json",
        cooldown_path=Path(directory) / "cooldown_state.json",
    )
    trader.ib = _FakeIB()
    trader.account = "DU1"
    trader._max_shares = 3
    trader._stop_pct = 0.30
    trader._target_pct = 0.30
    trader._halted = False
    return trader


def _alert(moment, age_seconds=20, direction="LONG", reference=6000.0):
    return {
        "symbol": "SPY",
        "direction": direction,
        "score": 3,
        "reference_price": reference,
        "bar_time": pd.Timestamp(moment - timedelta(seconds=age_seconds)),
    }


class StaleConsiderTests(unittest.TestCase):
    def test_stale_bar_blocks_with_token_and_no_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader = _trader(tmp)
            moment = at(10, 0)
            line = trader._consider("SPY", "BUY", _alert(moment, age_seconds=120), moment, 0.0)
            self.assertIn("SKIP_STALE_DATA", line)
            self.assertEqual(trader.ib.trades, [])

    def test_fresh_bar_passes_stale_guard_to_quantity_sentinel(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader = _trader(tmp)
            trader._max_shares = 1  # sentinel: stops at the qty check
            moment = at(10, 0)
            line = trader._consider("SPY", "BUY", _alert(moment, age_seconds=20), moment, 0.0)
            self.assertNotIn("SKIP_STALE_DATA", line)
            self.assertIn("exactly 3", line)
            self.assertEqual(trader.ib.trades, [])

    def test_resume_after_fresh_bar_arrives(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader = _trader(tmp)
            trader._max_shares = 1
            moment = at(10, 0)
            stale_line = trader._consider(
                "SPY", "BUY", _alert(moment, age_seconds=180), moment, 0.0
            )
            self.assertIn("SKIP_STALE_DATA", stale_line)
            fresh_line = trader._consider(
                "SPY", "BUY", _alert(moment, age_seconds=5), moment, 0.0
            )
            self.assertNotIn("SKIP_STALE_DATA", fresh_line)
            self.assertEqual(trader.ib.trades, [])

    def test_missing_bar_time_fails_closed_via_freshness(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader = _trader(tmp)
            moment = at(10, 0)
            alert = _alert(moment)
            alert["bar_time"] = None
            line = trader._consider("SPY", "BUY", alert, moment, 0.0)
            self.assertIn("quote is stale", line)
            self.assertEqual(trader.ib.trades, [])

    def test_outside_session_window_stale_guard_stays_silent(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader = _trader(tmp)
            trader._session_windows = [("08:50", "11:30"), ("13:30", "14:45")]
            moment = at(12, 0)
            line = trader._consider(
                "SPY", "BUY", _alert(moment, age_seconds=150), moment, 0.0
            )
            self.assertIn("SKIP_SESSION_WINDOW", line)
            self.assertNotIn("SKIP_STALE_DATA", line)
            self.assertEqual(trader.ib.trades, [])

    def test_latest_bar_wins_between_alert_and_hint(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader = _trader(tmp)
            trader._max_shares = 1  # sentinel: stops at the qty check
            moment = at(10, 0)
            # Alert bar is 150s old (fresh enough to pass signal
            # freshness, stale for the 90s guard), but the scanner-seeded
            # hint carries a 10s-old bar: the LATEST bar wins, so the
            # stale guard passes through to the quantity sentinel.
            trader._bar_time_hints = {
                "SPY": pd.Timestamp(moment - timedelta(seconds=10))
            }
            line = trader._consider(
                "SPY", "BUY", _alert(moment, age_seconds=150), moment, 0.0
            )
            self.assertNotIn("SKIP_STALE_DATA", line)
            self.assertIn("exactly 3", line)
            self.assertEqual(trader.ib.trades, [])

    def test_bar_time_provider_is_authoritative(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader = _trader(tmp)
            moment = at(10, 0)
            trader.bar_time_provider = {"SPY": moment - timedelta(seconds=150)}
            line = trader._consider(
                "SPY", "BUY", _alert(moment, age_seconds=10), moment, 0.0
            )
            self.assertIn("SKIP_STALE_DATA", line)
            self.assertEqual(trader.ib.trades, [])


class FakeTrade:
    def __init__(self, status="Submitted", order_type="STP", filled=0.0, qty=3.0):
        self.orderStatus = SimpleNamespace(status=status, filled=filled)
        self.order = SimpleNamespace(orderType=order_type, totalQuantity=qty)

    def isDone(self):
        return self.orderStatus.status in ("Filled", "Cancelled", "ApiCancelled", "Inactive")


class BracketWatchdogTests(unittest.TestCase):
    def test_has_working_protective_stop_state_leg(self):
        working = {"stop_trade": FakeTrade("Submitted")}
        self.assertTrue(has_working_protective_stop(working))
        dead = {"stop_trade": FakeTrade("Cancelled")}
        self.assertFalse(has_working_protective_stop(dead))
        filled = {"stop_trade": FakeTrade("Filled", filled=3.0)}
        self.assertFalse(has_working_protective_stop(filled))

    def test_has_working_protective_stop_from_working_orders(self):
        state = {"stop_trade": FakeTrade("Cancelled")}
        self.assertTrue(
            has_working_protective_stop(state, [FakeTrade("Submitted", "STP")])
        )
        self.assertTrue(
            has_working_protective_stop(state, [FakeTrade("PreSubmitted", "TRAIL")])
        )
        self.assertFalse(
            has_working_protective_stop(state, [FakeTrade("Submitted", "LMT")])
        )
        self.assertFalse(has_working_protective_stop(state, []))
        self.assertFalse(has_working_protective_stop(None, None))

    def test_runner_trail_counts_as_protection_only_when_working(self):
        active = {
            "trailing_active": True,
            "trailing_trade": FakeTrade("Submitted", "TRAIL"),
            "stop_trade": FakeTrade("Cancelled"),
        }
        self.assertTrue(has_working_protective_stop(active))
        dead_trail = dict(active, trailing_trade=FakeTrade("Cancelled", "TRAIL"))
        self.assertFalse(has_working_protective_stop(dead_trail))

    def test_check_alerts_once_per_episode_then_realerts(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader = _trader(tmp)
            sent = []
            trader._send_discord_text = lambda text: sent.append(text) or True
            state = {"side": "BUY", "stop_trade": FakeTrade("Cancelled")}
            lines = trader._check_bracket_integrity("SPY", state, 3.0, [])
            self.assertEqual(len(lines), 1)
            self.assertIn("BRACKET_WATCHDOG", lines[0])
            self.assertIn("missing protective stop", lines[0])
            self.assertEqual(len(sent), 1)
            self.assertIn("SPY", sent[0])
            # Same episode: journal line repeats, Discord does not.
            trader._check_bracket_integrity("SPY", state, 3.0, [])
            self.assertEqual(len(sent), 1)
            # Protection working again clears the episode silently.
            state["stop_trade"] = FakeTrade("Submitted")
            self.assertEqual(trader._check_bracket_integrity("SPY", state, 3.0, []), [])
            # A later episode alerts again.
            state["stop_trade"] = FakeTrade("Cancelled")
            trader._check_bracket_integrity("SPY", state, 2.0, [])
            self.assertEqual(len(sent), 2)

    def test_flat_position_never_alerts(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader = _trader(tmp)
            sent = []
            trader._send_discord_text = lambda text: sent.append(text) or True
            self.assertEqual(trader._check_bracket_integrity("QQQ", {}, 0.0, []), [])
            self.assertEqual(sent, [])


class EntrySlippageTests(unittest.TestCase):
    def test_long_adverse_ticks_and_dollars(self):
        slip = entry_slippage("SPY", "BUY", 6000.0, 6000.5, 3)
        self.assertEqual(slip["points"], 0.5)
        self.assertEqual(slip["ticks"], 2.0)  # MES tick 0.25
        self.assertEqual(slip["usd"], 7.5)  # 0.5pt x $5 x 3
        self.assertAlmostEqual(slip["pct"], 0.008333, places=5)

    def test_short_and_favourable_signs(self):
        adverse = entry_slippage("QQQ", "SELL", 25000.0, 24999.75, 3)
        self.assertEqual(adverse["ticks"], 1.0)  # MNQ tick 0.25
        self.assertEqual(adverse["usd"], 1.5)  # 0.25pt x $2 x 3
        favourable = entry_slippage("IWM", "BUY", 2600.0, 2599.9, 3)
        self.assertEqual(favourable["ticks"], -1.0)  # M2K tick 0.10
        self.assertLess(favourable["usd"], 0)

    def test_unusable_prices_return_none(self):
        self.assertIsNone(entry_slippage("SPY", "BUY", None, 6000.0, 3))
        self.assertIsNone(entry_slippage("SPY", "BUY", 6000.0, 0, 3))
        self.assertIsNone(entry_slippage("SPY", "BUY", 6000.0, 6001.0, 0))


class TelemetryCounterTests(unittest.TestCase):
    def test_record_counts_tracked_tokens_once_per_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader = _trader(tmp)
            trader._record(
                [
                    "skip SPY BUY: SKIP_STALE_DATA: latest 1m bar is 120s old [MR]",
                    "skip QQQ SELL: SKIP_ADX_REGIME: ADX15 30 >= 25 chop gate [MR]",
                    "kill switch: daily loss limit breached",
                    "submitted BUY SPY 3@6000.5 MKT tp1=6009 tp2=6018 stop=5982 via CME [MR]",
                ]
            )
            counts = trader._today_skip_counts()
            self.assertEqual(counts["SKIP_STALE_DATA"], 1)
            self.assertEqual(counts["SKIP_ADX_REGIME"], 1)
            self.assertEqual(counts["SKIP_DAILY_LOSS_LIMIT"], 1)
            self.assertEqual(counts["SKIP_LOW_ATR_REGIME"], 0)
            self.assertEqual(counts["SKIP_SESSION_WINDOW"], 0)
            self.assertEqual(counts["SKIP_2STRIKE_LOCKOUT"], 0)
            self.assertEqual(set(counts), set(nightly_review.TRACKED_SKIP_TOKENS))

    def test_snapshot_exposes_telemetry_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader = PaperTrader(
                journal_path=Path(tmp) / "trade_journal.json",
                cooldown_path=Path(tmp) / "cooldown_state.json",
            )
            snap = trader.snapshot()
            self.assertEqual(snap["stale_bar_max_age_seconds"], 90.0)
            self.assertEqual(snap["skip_counts_date"], datetime.now(CT).date().isoformat())
            self.assertEqual(set(snap["daily_skip_counts"]), set(nightly_review.TRACKED_SKIP_TOKENS))
            self.assertEqual(snap["daily_slippage"]["trades"], 0)
            self.assertEqual(snap["tracked_skip_tokens"], list(nightly_review.TRACKED_SKIP_TOKENS))


_TRADE_DAY = "2026-12-14"


def _slipped_trade(symbol="SPY", ticks=2.0, usd=7.5, day=_TRADE_DAY, hour=10):
    return {
        "symbol": symbol,
        "entry_time": f"{day}T{hour:02d}:00:00-06:00",
        "entry_slippage_ticks": ticks,
        "entry_slippage_pct": 0.008,
        "entry_slippage_usd": usd,
    }


class NightlyReviewTests(unittest.TestCase):
    def test_count_skip_lines_including_kill_switch_line(self):
        counts = nightly_review.count_skip_lines(
            [
                "skip SPY BUY: SKIP_SESSION_WINDOW: outside session windows [MR]",
                "skip SPY BUY: SKIP_SESSION_WINDOW: outside session windows [MR]",
                "kill switch: daily loss limit breached",
                "ordinary fill line",
                "skip IWM SELL: SKIP_2STRIKE_LOCKOUT: SHORT locked [MR]",
            ]
        )
        self.assertEqual(counts["SKIP_SESSION_WINDOW"], 2)
        self.assertEqual(counts["SKIP_DAILY_LOSS_LIMIT"], 1)
        self.assertEqual(counts["SKIP_2STRIKE_LOCKOUT"], 1)
        self.assertEqual(counts["SKIP_STALE_DATA"], 0)

    def test_summarize_slippage_day_filter_and_averages(self):
        trades = [
            _slipped_trade(ticks=2.0, usd=7.5),
            _slipped_trade(symbol="QQQ", ticks=1.0, usd=1.5),
            _slipped_trade(ticks=9.0, usd=99.0, day="2026-12-11"),
            {"symbol": "IWM", "entry_time": f"{_TRADE_DAY}T10:00:00-06:00"},
        ]
        summary = nightly_review.summarize_slippage(trades, day=_TRADE_DAY)
        self.assertEqual(summary["trades"], 2)
        self.assertEqual(summary["avg_ticks"], 1.5)
        self.assertEqual(summary["total_usd"], 9.0)
        self.assertEqual(summary["worst_ticks"], 2.0)
        self.assertEqual(nightly_review.summarize_slippage([], day=_TRADE_DAY)["trades"], 0)

    def test_build_review_ignores_stale_runtime_day(self):
        runtime = {
            "paper": {
                "daily_skip_counts": {"SKIP_STALE_DATA": 5},
                "skip_counts_date": "2026-12-11",
            }
        }
        review = nightly_review.build_daily_review(
            day=_TRADE_DAY, trades=[], runtime_state=runtime
        )
        self.assertEqual(review["skip_counts"]["SKIP_STALE_DATA"], 0)
        runtime["paper"]["skip_counts_date"] = _TRADE_DAY
        review = nightly_review.build_daily_review(
            day=_TRADE_DAY, trades=[], runtime_state=runtime
        )
        self.assertEqual(review["skip_counts"]["SKIP_STALE_DATA"], 5)
        self.assertEqual(review["skip_counts"]["SKIP_ADX_REGIME"], 0)

    def test_format_section_lists_all_tokens_and_slippage(self):
        review = nightly_review.build_daily_review(
            day=_TRADE_DAY,
            trades=[_slipped_trade(ticks=2.0, usd=7.5)],
            skip_counts={"SKIP_STALE_DATA": 3},
        )
        text = nightly_review.format_regime_gates_section(review)
        self.assertIn("Regime Gates & Slippage", text)
        for token in nightly_review.TRACKED_SKIP_TOKENS:
            self.assertIn(token, text)
        self.assertIn("SKIP_STALE_DATA: 3", text)
        self.assertIn("avg +2.00 ticks", text)
        self.assertIn("est cost $+7.50", text)

    def test_load_daily_review_from_files(self):
        import json

        with tempfile.TemporaryDirectory() as tmp:
            journal = Path(tmp) / "trade_journal.json"
            runtime = Path(tmp) / "runtime_state.json"
            journal.write_text(json.dumps([_slipped_trade()]), encoding="utf-8")
            runtime.write_text(
                json.dumps(
                    {
                        "paper": {
                            "daily_skip_counts": {"SKIP_LOW_ATR_REGIME": 4},
                            "skip_counts_date": _TRADE_DAY,
                        }
                    }
                ),
                encoding="utf-8",
            )
            review = nightly_review.load_daily_review(
                day=_TRADE_DAY, journal_path=journal, runtime_path=runtime
            )
            self.assertEqual(review["skip_counts"]["SKIP_LOW_ATR_REGIME"], 4)
            self.assertEqual(review["slippage"]["trades"], 1)


class EodRecapTelemetryTests(unittest.TestCase):
    def test_recap_excludes_regime_gates_section_when_present(self):
        # Discord EOD is trades-only: skip telemetry stays in the local
        # nightly_review CLI / dashboard even when the summary carries it.
        summary = {
            "date": _TRADE_DAY,
            "total_trades": 1,
            "closed_trades": 1,
            "wins": 1,
            "win_rate": 100.0,
            "net_pnl": 25.0,
            "daily_skip_counts": {"SKIP_STALE_DATA": 2, "SKIP_ADX_REGIME": 1},
            "slippage": {"trades": 1, "avg_ticks": 2.0, "avg_pct": 0.008, "total_usd": 7.5, "worst_ticks": 2.0},
        }
        text = format_discord_recap(summary, _TRADE_DAY)
        self.assertNotIn("Regime Gates & Slippage", text)
        self.assertNotIn("SKIP_STALE_DATA", text)
        self.assertNotIn("SKIP_ADX_REGIME", text)
        self.assertIn("HAL RSI-3000 EOD", text)
        self.assertIn("Net PnL: $+25.00", text)

    def test_recap_without_telemetry_unchanged(self):
        summary = {
            "date": _TRADE_DAY,
            "total_trades": 0,
            "closed_trades": 0,
            "wins": 0,
            "win_rate": 0.0,
            "net_pnl": 0.0,
        }
        text = format_discord_recap(summary, _TRADE_DAY)
        self.assertNotIn("Regime Gates & Slippage", text)
        self.assertIn("HAL RSI-3000 EOD", text)


def _closed(symbol, source, pnl, day="2026-12-14"):
    return {
        "symbol": symbol,
        "source": source,
        "status": "CLOSED",
        "pnl": pnl,
        "closed_at": f"{day}T15:00:00-06:00",
    }


class SymbolBreakdownTests(unittest.TestCase):
    def test_aggregation_by_root_and_strategy(self):
        trades = [
            _closed("SPY", "mr", 100.0),
            _closed("SPY", "mr", -50.0),
            _closed("SPY", "trend", 30.0),
            _closed("QQQ", "trend", -20.0),
            _closed("IWM", "mr", 10.0),
        ]
        breakdown = symbol_breakdown(trades)
        mes_mr = breakdown["MES"]["MR"]
        self.assertEqual(mes_mr["trades"], 2)
        self.assertEqual(mes_mr["win_rate"], 0.5)
        self.assertEqual(mes_mr["net_pnl"], 50.0)
        self.assertEqual(mes_mr["profit_factor"], 2.0)
        self.assertEqual(mes_mr["max_drawdown"], 50.0)
        self.assertEqual(breakdown["MES"]["Donchian"]["trades"], 1)
        self.assertEqual(breakdown["MES"]["ALL"]["net_pnl"], 80.0)
        self.assertEqual(breakdown["MNQ"]["Donchian"]["net_pnl"], -20.0)
        self.assertEqual(breakdown["MNQ"]["MR"]["trades"], 0)
        self.assertEqual(breakdown["TOTAL"]["ALL"]["trades"], 5)
        self.assertEqual(breakdown["TOTAL"]["Donchian"]["net_pnl"], 10.0)

    def test_format_table_lists_every_root_and_strategy(self):
        text = format_symbol_breakdown(symbol_breakdown([_closed("SPY", "mr", 5.0)]))
        for root in ("MES", "MNQ", "M2K", "TOTAL"):
            self.assertIn(root, text)
        for name in ("MR", "Donchian", "ALL"):
            self.assertIn(name, text)
        self.assertIn("settings.json is never written", text)


class SymbolWalkforwardTests(unittest.TestCase):
    def test_variants_cover_basket_mnq_legs_and_single_symbols(self):
        labels = [label for label, _symbols, _legs in WALKFORWARD_VARIANTS]
        self.assertEqual(len(labels), 6)
        self.assertTrue(any("Basket" in label for label in labels))
        self.assertEqual(sum("MNQ only" in label for label in labels), 3)
        legs = {(symbols, leg) for _label, symbols, leg in WALKFORWARD_VARIANTS}
        self.assertIn((("QQQ",), "mr"), legs)
        self.assertIn((("QQQ",), "trend"), legs)
        self.assertIn((("SPY",), "both"), legs)
        self.assertIn((("IWM",), "both"), legs)

    def test_filter_steps_keeps_only_requested_symbol(self):
        moment = at(10, 0)
        bar = Bar(open=1.0, high=2.0, low=0.5, close=1.5)
        step = Step(
            time=moment,
            bars={"SPY": bar, "QQQ": bar, "IWM": bar},
            alerts=[{"symbol": "SPY"}, {"symbol": "QQQ"}],
            rows=[{"symbol": "SPY"}, {"symbol": "QQQ"}, {"symbol": "IWM"}],
            trend5={"SPY": {}, "QQQ": {}},
            ema50={"SPY": 1.0, "QQQ": 2.0},
            adx15={"SPY": 10.0, "QQQ": 20.0},
            atr15_pct={"SPY": 0.2, "QQQ": 0.3},
        )
        filtered = _filter_steps_to_symbols([step], ("QQQ",))
        self.assertEqual(set(filtered[0].bars), {"QQQ"})
        self.assertEqual(filtered[0].alerts, [{"symbol": "QQQ"}])
        self.assertEqual(filtered[0].rows, [{"symbol": "QQQ"}])
        self.assertEqual(set(filtered[0].trend5), {"QQQ"})
        self.assertEqual(filtered[0].ema50, {"QQQ": 2.0})
        self.assertEqual(filtered[0].adx15, {"QQQ": 20.0})
        # Original step untouched; None keeps the full basket.
        self.assertEqual(set(step.bars), {"SPY", "QQQ", "IWM"})
        self.assertEqual(_filter_steps_to_symbols([step], None), [step])

    def test_period_stats_slice_at_is_boundary(self):
        from datetime import date

        is_sessions = [date(2026, 12, 14), date(2026, 12, 15)]
        trades = [
            _closed("SPY", "mr", 100.0, day="2026-12-14"),
            _closed("SPY", "mr", -50.0, day="2026-12-15"),
            _closed("QQQ", "trend", 30.0, day="2026-12-16"),
        ]
        periods = walkforward_period_stats(trades, is_sessions)
        self.assertEqual(periods["is"]["trades"], 2)
        self.assertEqual(periods["is"]["net_pnl"], 50.0)
        self.assertEqual(periods["is"]["profit_factor"], 2.0)
        self.assertEqual(periods["oos"]["trades"], 1)
        self.assertEqual(periods["oos"]["net_pnl"], 30.0)
        self.assertEqual(periods["full"]["trades"], 3)
        self.assertEqual(periods["full"]["net_pnl"], 80.0)

    def test_format_walkforward_table(self):
        from datetime import date

        trades = [_closed("QQQ", "mr", 10.0, day="2026-12-14")]
        periods = walkforward_period_stats(trades, [date(2026, 12, 14)])
        rows = [{"label": "MNQ only (both)", "periods": periods}]
        info = {
            "is_sessions": [date(2026, 12, 14)],
            "oos_sessions": [date(2026, 12, 15)],
            "boundary": date(2026, 12, 15),
        }
        text = format_symbol_walkforward(rows, {}, info)
        self.assertIn("MNQ only (both)", text)
        self.assertIn("IS Net", text)
        self.assertIn("OOS PF", text)
        self.assertIn("boundary 2026-12-15", text)
        self.assertIn("settings.json is never written", text)

    def test_backtest_help_renders_without_percent_crash(self):
        import io
        from contextlib import redirect_stdout

        from backtest import main as backtest_main

        buffer = io.StringIO()
        with redirect_stdout(buffer), self.assertRaises(SystemExit) as caught:
            backtest_main(["--help"])
        self.assertEqual(caught.exception.code, 0)
        output = buffer.getvalue()
        self.assertIn("--symbol-walkforward", output)
        self.assertIn("--symbol-breakdown", output)
        # Escaped %% in the source renders back as a single %.
        self.assertIn("15%", output)


def _conf_row(symbol, rsi_value, close=10000.0, ema9_value=10010.0):
    return {
        "symbol": symbol,
        "rsi": {1: rsi_value, 3: rsi_value, 5: rsi_value},
        "ema9": {1: ema9_value},
        "close": {1: close},
        "avg_range": {1: 5.0},
    }


def _conf_step(moment, bars, alerts, rows):
    return Step(
        time=moment,
        bars=bars,
        alerts=alerts,
        rows=rows,
        trend5={},
        ema50={"QQQ": 10000.0},
    )


class ConfluenceAlignmentTests(unittest.TestCase):
    def _step(self, rows):
        return Step(time=at(10, 0), bars={}, alerts=[], rows=rows, trend5={}, ema50={})

    def test_counts_aligned_indexes_long_and_short(self):
        settings = {"RSI_OVERSOLD": 30.0, "RSI_OVERBOUGHT": 70.0}
        rows = [_conf_row("SPY", 20.0), _conf_row("QQQ", 25.0), _conf_row("IWM", 50.0)]
        self.assertEqual(confluence_alignment(self._step(rows), "LONG", settings), 2)
        short_rows = [
            _conf_row("SPY", 80.0, close=10010.0, ema9_value=10000.0),
            _conf_row("QQQ", 75.0, close=10010.0, ema9_value=10000.0),
            _conf_row("IWM", 80.0, close=10010.0, ema9_value=10000.0),
        ]
        self.assertEqual(confluence_alignment(self._step(short_rows), "SHORT", settings), 3)

    def test_ema9_leg_and_missing_inputs(self):
        settings = {"RSI_OVERSOLD": 30.0, "RSI_OVERBOUGHT": 70.0}
        # SPY close 0.20% above EMA9 breaks the LONG EMA leg.
        rows = [
            _conf_row("SPY", 20.0, close=10020.0, ema9_value=10000.0),
            _conf_row("QQQ", 20.0),
            _conf_row("IWM", 20.0),
        ]
        self.assertEqual(confluence_alignment(self._step(rows), "LONG", settings), 2)
        # Missing RSI never aligns; missing EMA9 fails open.
        rows = [
            {"symbol": "SPY", "rsi": {1: None, 3: 20.0, 5: 20.0}},
            _conf_row("QQQ", 20.0),
            {"symbol": "IWM", "rsi": {1: 20.0, 3: 20.0, 5: 20.0}, "ema9": {1: None}, "close": {1: None}},
        ]
        self.assertEqual(confluence_alignment(self._step(rows), "LONG", settings), 2)
        # No rows at all floors at the MNQ signal itself.
        self.assertEqual(confluence_alignment(self._step([]), "LONG", settings), 1)

    def test_breakdown_buckets_sum_and_split_at_boundary(self):
        trades = [
            {**_closed("QQQ", "mr", 10.0, day="2026-07-02"), "confluence_indexes": 1},
            {**_closed("QQQ", "mr", 20.0, day="2026-07-03"), "confluence_indexes": 3},
            {**_closed("QQQ", "mr", -5.0, day="2026-12-18"), "confluence_indexes": 3},
            {**_closed("QQQ", "mr", 7.0, day="2026-07-03"), "confluence_indexes": 2},
        ]
        breakdown = confluence_breakdown(trades)
        self.assertEqual(sum(b["trades"] for b in breakdown.values()), 4)
        self.assertEqual(breakdown[1]["is_trades"], 1)
        self.assertEqual(breakdown[3]["oos_trades"], 2)
        self.assertEqual(breakdown[3]["net_pnl"], 15.0)
        self.assertEqual(breakdown[2]["trades"], 1)


class ConfluenceVariantReplayTests(unittest.TestCase):
    def _settings(self):
        from settings_store import coerce_settings

        active = coerce_settings({})
        active.update({"MAX_DAILY_LOSS": 999999.0, "MAX_CONCURRENT_POSITIONS": 2})
        return coerce_settings(active)

    def _steps(self):
        alert = {
            "symbol": "QQQ",
            "direction": "LONG",
            "type": "QQQ TTF OVERSOLD",
            "reference_price": 10000.0,
            "score": 3,
            "ema9_1m": 10010.0,
            "avg_range_1m": 5.0,
        }
        flat = Bar(open=10000.0, high=10001.0, low=9999.0, close=10000.0)
        rows1 = [_conf_row("SPY", 50.0), _conf_row("QQQ", 20.0), _conf_row("IWM", 50.0)]
        rows3 = [_conf_row("SPY", 20.0), _conf_row("QQQ", 20.0), _conf_row("IWM", 20.0)]
        return [
            _conf_step(at(10, 0), {"QQQ": flat}, [alert], rows1),
            _conf_step(at(10, 1), {"QQQ": flat}, [], []),
            _conf_step(
                at(10, 2),
                {"QQQ": Bar(open=9995.0, high=9996.0, low=9960.0, close=9970.0)},
                [],
                [],
            ),
            _conf_step(at(10, 30), {"QQQ": flat}, [alert], rows3),
            _conf_step(at(10, 31), {"QQQ": flat}, [], []),
            _conf_step(
                at(10, 32),
                {"QQQ": Bar(open=10010.0, high=10040.0, low=9995.0, close=10035.0)},
                [],
                [],
            ),
            _conf_step(
                at(15, 15),
                {"QQQ": Bar(open=10035.0, high=10036.0, low=10034.0, close=10035.0)},
                [],
                [],
            ),
        ]

    def _run(self, steps, **kwargs):
        guards = GuardMode(
            "test", blackout=False, strike_lockout=False, ema_slope=False, max_same_side=1
        )
        result, _shield = simulate_portfolio(
            steps,
            [],
            self._settings(),
            guards,
            stop_pct=0.30,
            target_pct=0.30,
            trail_pct=0.0,
            dynamic_tp2=False,
            adx_max=None,
            atr15_min_pct=None,
            mr_entry_windows=None,
            confluence_tag=True,
            **kwargs,
        )
        return result

    def test_variants_filter_and_boost(self):
        steps = self._steps()
        base = self._run(steps)
        self.assertEqual([t["confluence_indexes"] for t in base.trades], [1, 3])
        self.assertEqual([t["quantity"] for t in base.trades], [3, 3])
        self.assertLess(base.trades[0]["pnl"], 0.0)
        self.assertGreater(base.trades[1]["pnl"], 0.0)

        strict3 = self._run(steps, confluence_min_indexes=3)
        self.assertEqual(len(strict3.trades), 1)
        self.assertEqual(strict3.trades[0]["confluence_indexes"], 3)
        self.assertGreaterEqual(strict3.blocks.get("SKIP_CONFLUENCE", 0), 1)

        strict2 = self._run(steps, confluence_min_indexes=2)
        self.assertEqual(len(strict2.trades), 1)
        self.assertEqual(strict2.trades[0]["confluence_indexes"], 3)

        boost4 = self._run(steps, confluence_boost_splits=CONFLUENCE_BOOST4_SPLITS)
        self.assertEqual([t["quantity"] for t in boost4.trades], [3, 4])
        legs4 = {leg["type"]: leg["qty"] for leg in boost4.trades[1]["legs"]}
        self.assertEqual(legs4, {"TP1": 2, "TP2": 1, "FLATTEN": 1})
        self.assertGreater(boost4.trades[1]["pnl"], base.trades[1]["pnl"])

        boost6 = self._run(steps, confluence_boost_splits=CONFLUENCE_BOOST6_SPLITS)
        self.assertEqual([t["quantity"] for t in boost6.trades], [3, 6])
        legs6 = {leg["type"]: leg["qty"] for leg in boost6.trades[1]["legs"]}
        self.assertEqual(legs6, {"TP1": 2, "TP2": 2, "FLATTEN": 2})
        self.assertGreater(boost6.trades[1]["pnl"], boost4.trades[1]["pnl"])

    def test_anchor_bracket_splits_and_position_open_qty(self):
        default = anchor_bracket("QQQ", "BUY", 10000.0, 10000.0, None, 0.30, 0.30, dynamic_tp2=False)
        self.assertEqual((default["tp1_qty"], default["tp2_qty"], default["runner_qty"]), (1, 1, 1))
        boosted = anchor_bracket(
            "QQQ", "BUY", 10000.0, 10000.0, None, 0.30, 0.30,
            dynamic_tp2=False, splits=(2, 2, 2),
        )
        self.assertEqual((boosted["tp1_qty"], boosted["tp2_qty"], boosted["runner_qty"]), (2, 2, 2))
        self.assertIsNone(
            anchor_bracket(
                "QQQ", "BUY", 10000.0, 10000.0, None, 0.30, 0.30,
                dynamic_tp2=False, splits=(0, 0, 0),
            )
        )
        pos = _Position(
            symbol="QQQ", side="BUY", direction="LONG", entry_price=10000.0,
            entry_time=at(10, 0), qty=4, tp1=10015.0, tp2=10030.0, stop=9970.0,
            initial_stop=9970.0, tick=0.25, tp1_qty=2, tp2_qty=1, runner_qty=1,
            stop_pct=0.30, trail_pct=0.0,
        )
        self.assertEqual(pos.open_qty(), 4)
        pos.tp1_done = True
        self.assertEqual(pos.open_qty(), 2)
        pos.tp2_done = True
        self.assertEqual(pos.open_qty(), 1)

    def test_variant_specs_and_format(self):
        keys = [key for key, _label, _min, _boost in CONFLUENCE_VARIANTS]
        self.assertEqual(keys, ["A", "B", "C", "D", "E"])
        by_key = {key: (label, mn, boost) for key, label, mn, boost in CONFLUENCE_VARIANTS}
        self.assertEqual(by_key["B"][1], 3)
        self.assertEqual(by_key["C"][1], 2)
        self.assertEqual(by_key["D"][2], (2, 1, 1))
        self.assertEqual(by_key["E"][2], (2, 2, 2))
        trades = [{**_closed("QQQ", "mr", 10.0), "confluence_indexes": 3}]
        rows = [
            {
                "key": "A",
                "label": "A Baseline flat 3 (1/1/1)",
                "periods": {
                    "is": {"trades": 0, "net_pnl": 0.0, "profit_factor": 0.0, "max_drawdown": 0.0, "worst_day": 0.0},
                    "oos": {"trades": 1, "net_pnl": 10.0, "profit_factor": float("inf"), "max_drawdown": 0.0, "worst_day": 10.0},
                    "full": {"trades": 1, "net_pnl": 10.0, "profit_factor": float("inf"), "max_drawdown": 0.0, "worst_day": 10.0},
                },
                "full_max_drawdown": 0.0,
                "full_worst_day_loss": 10.0,
                "blocks": {},
            }
        ]
        from datetime import date

        info = {
            "is_sessions": [date(2026, 7, 2)],
            "oos_sessions": [date(2026, 7, 3)],
            "boundary": date(2026, 7, 3),
            "breakdown": confluence_breakdown(trades),
        }
        text = format_test_confluence(rows, info, {})
        self.assertIn("3-index", text)
        self.assertIn("IS", text)
        self.assertIn("OOS", text)
        self.assertIn("Full", text)
        self.assertIn("settings.json is never written", text)

    def test_help_lists_test_confluence(self):
        import io
        from contextlib import redirect_stdout

        from backtest import main as backtest_main

        buffer = io.StringIO()
        with redirect_stdout(buffer), self.assertRaises(SystemExit) as caught:
            backtest_main(["--help"])
        self.assertEqual(caught.exception.code, 0)
        self.assertIn("--test-confluence", buffer.getvalue())


class SymbolOverrideSettingsTests(unittest.TestCase):
    def test_normalize_roots_aliases_and_fields(self):
        from settings_store import normalize_active_symbols, normalize_symbol_overrides

        self.assertEqual(normalize_active_symbols(["SPY", "MNQ", "MNQ"]), ["MES", "MNQ"])
        self.assertEqual(normalize_active_symbols("MES, m2k"), ["MES", "M2K"])
        self.assertEqual(normalize_active_symbols([]), [])
        self.assertEqual(normalize_active_symbols(None), [])
        overrides = normalize_symbol_overrides(
            {
                "SPY": {"stop_pct": 0.22, "TAKE_PROFIT_PCT": 0.25, "MIN_ATR15_PCT": 0.10},
                "M2K": {"TREND_ADX_MIN": 28},
                "BOGUS": {"STOP_LOSS_PCT": 0.2},
            }
        )
        self.assertEqual(overrides["MES"]["STOP_LOSS_PCT"], 0.22)
        self.assertEqual(overrides["MES"]["TAKE_PROFIT_PCT"], 0.25)
        self.assertEqual(overrides["M2K"], {"TREND_ADX_MIN": 28.0})
        self.assertNotIn("BOGUS", overrides)

    def test_strict_rejects_bad_override_and_active(self):
        from settings_store import load_settings, validate_settings

        with tempfile.TemporaryDirectory() as tmp:
            base = load_settings(Path(tmp) / "settings.json")
        with self.assertRaises(ValueError):
            validate_settings({**base, "SYMBOL_OVERRIDES": {"XX": {"STOP_LOSS_PCT": 0.2}}})
        with self.assertRaises(ValueError):
            validate_settings({**base, "SYMBOL_OVERRIDES": {"MES": {"STOP_LOSS_PCT": 9.9}}})
        with self.assertRaises(ValueError):
            validate_settings({**base, "SYMBOL_OVERRIDES": {"MES": {"NOPE": 1.0}}})
        with self.assertRaises(ValueError):
            validate_settings({**base, "ACTIVE_SYMBOLS": ["DOG"]})
        cleaned = validate_settings(
            {
                **base,
                "SYMBOL_OVERRIDES": {"MES": {"STOP_LOSS_PCT": 0.22, "TAKE_PROFIT_PCT": 0.22, "MIN_ATR15_PCT": 0.1, "TREND_ADX_MIN": 28.0}},
                "ACTIVE_SYMBOLS": ["MNQ", "MES"],
            }
        )
        self.assertEqual(cleaned["ACTIVE_SYMBOLS"], ["MNQ", "MES"])
        self.assertEqual(cleaned["SYMBOL_OVERRIDES"]["MES"]["MIN_ATR15_PCT"], 0.1)

    def test_save_preserves_overrides_on_unrelated_update(self):
        from settings_store import load_settings, save_settings

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            save_settings(
                {
                    "SYMBOL_OVERRIDES": {"MES": {"STOP_LOSS_PCT": 0.22, "TAKE_PROFIT_PCT": 0.22, "MIN_ATR15_PCT": 0.1, "TREND_ADX_MIN": 28.0}},
                    "ACTIVE_SYMBOLS": ["MNQ"],
                },
                path=path,
            )
            save_settings({"RSI_OVERSOLD": 31}, path=path)
            loaded = load_settings(path)
            self.assertEqual(loaded["RSI_OVERSOLD"], 31)
            self.assertEqual(loaded["ACTIVE_SYMBOLS"], ["MNQ"])
            self.assertEqual(loaded["SYMBOL_OVERRIDES"]["MES"]["STOP_LOSS_PCT"], 0.22)

    def test_helpers_active_and_override_lookup(self):
        from settings_store import active_symbol_roots, symbol_is_active, symbol_override_for

        settings = {
            "ACTIVE_SYMBOLS": ["MNQ"],
            "SYMBOL_OVERRIDES": {"MES": {"STOP_LOSS_PCT": 0.22}},
        }
        self.assertEqual(active_symbol_roots(settings), ["MNQ"])
        self.assertTrue(symbol_is_active(settings, "QQQ"))
        self.assertTrue(symbol_is_active(settings, "MNQ"))
        self.assertFalse(symbol_is_active(settings, "SPY"))
        self.assertEqual(active_symbol_roots({}), ["MES", "MNQ", "M2K"])
        self.assertEqual(symbol_override_for(settings, "SPY"), {"STOP_LOSS_PCT": 0.22})
        self.assertEqual(symbol_override_for(settings, "QQQ"), {})


class SymbolOverrideTraderTests(unittest.TestCase):
    def test_filter_alerts_by_active_symbols(self):
        from trader import filter_alerts_by_active_symbols

        alerts = [{"symbol": "SPY"}, {"symbol": "QQQ"}, {"symbol": "IWM"}, {"note": "x"}]
        kept = filter_alerts_by_active_symbols(alerts, {"ACTIVE_SYMBOLS": ["MNQ"]})
        self.assertEqual([a.get("symbol") for a in kept], ["QQQ", None])
        self.assertEqual(len(filter_alerts_by_active_symbols(alerts, {})), 4)
        self.assertEqual(len(filter_alerts_by_active_symbols(alerts, None)), 4)

    def test_bracket_pcts_override_mr_only_not_trend(self):
        from trader import bracket_pcts_for_alert

        override = {"STOP_LOSS_PCT": 0.22, "TAKE_PROFIT_PCT": 0.22}
        mr = bracket_pcts_for_alert(
            {"strategy": "MR"}, 0.30, 0.30, 0.0, symbol_override=override
        )
        self.assertEqual(mr, (0.22, 0.22, 0.0))
        trend = bracket_pcts_for_alert(
            {"strategy": "TREND_DONCHIAN"}, 0.30, 0.30, 0.0, symbol_override=override
        )
        self.assertEqual(trend, (0.40, 0.60, 0.30))
        plain = bracket_pcts_for_alert({"strategy": "MR"}, 0.30, 0.30, 0.0)
        self.assertEqual(plain, (0.30, 0.30, 0.0))

    def test_atr_floor_override_relaxes_mes_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader = _trader(tmp)
            trader._max_shares = 1  # sentinel past the regime gates
            trader._min_atr15_pct = 0.15
            trader._atr15_pct_hints = {"SPY": 0.12}
            moment = at(10, 0)
            blocked = trader._consider("SPY", "BUY", _alert(moment), moment, 0.0)
            self.assertIn("SKIP_LOW_ATR_REGIME", blocked)
            trader._symbol_overrides = {"MES": {"MIN_ATR15_PCT": 0.10}}
            passed = trader._consider("SPY", "BUY", _alert(moment), moment, 0.0)
            self.assertNotIn("SKIP_LOW_ATR_REGIME", passed)
            self.assertIn("exactly 3", passed)
            self.assertEqual(trader.ib.trades, [])

    def test_snapshot_exposes_active_and_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader = PaperTrader(
                journal_path=Path(tmp) / "trade_journal.json",
                cooldown_path=Path(tmp) / "cooldown_state.json",
            )
            trader._active_roots = ["MNQ"]
            trader._symbol_overrides = {"MES": {"STOP_LOSS_PCT": 0.22}}
            snap = trader.snapshot()
            self.assertEqual(snap["active_symbols"], ["MNQ"])
            self.assertEqual(snap["symbol_overrides"], {"MES": {"STOP_LOSS_PCT": 0.22}})


class DonchianAdxOverrideTests(unittest.TestCase):
    def test_per_symbol_adx_min_passed_to_detector(self):
        from unittest import mock

        import signals as signals_mod

        calls = []

        def fake_series(frame, symbol):
            return {
                "close1": pd.Series([100.0] * 60),
                "high1": pd.Series([101.0] * 60),
                "low1": pd.Series([99.0] * 60),
                "adx15": [35.0],
                "atr15_pct": [0.2],
            }

        def fake_signals(bundle, adx_min=30.0):
            calls.append(float(adx_min))
            return [
                {
                    "direction": "LONG",
                    "reference_price": 100.0,
                    "time": at(10, 0),
                    "close_ns": 1,
                }
            ]

        frame = pd.DataFrame({"date": pd.date_range("2026-12-14", periods=60, freq="min", tz="UTC")})
        with (
            mock.patch.object(signals_mod, "build_symbol_series", fake_series),
            mock.patch.object(signals_mod, "donchian_signals", fake_signals),
        ):
            alerts = signals_mod.donchian_alerts(
                {"SPY": frame, "QQQ": frame},
                adx_min=30.0,
                adx_min_by_symbol={"MES": 25.0},
            )
        self.assertEqual(calls, [25.0, 30.0])  # SPY via root MES override, QQQ global
        self.assertEqual(len(alerts), 2)
        spy_alert = next(a for a in alerts if a["symbol"] == "SPY")
        self.assertIn("ADX15>= 25", spy_alert["note"])


class SymbolParamSweepGateTests(unittest.TestCase):
    def _periods(self, is_pf, oos_pf, is_n=20, oos_n=20):
        return {
            "is": {"trades": is_n, "profit_factor": is_pf, "net_pnl": 100.0},
            "oos": {"trades": oos_n, "profit_factor": oos_pf, "net_pnl": 200.0},
            "full": {"trades": is_n + oos_n, "profit_factor": 1.5, "net_pnl": 300.0},
        }

    def test_gate_boundaries_are_strict(self):
        from backtest import symbol_param_cell_passes

        self.assertTrue(symbol_param_cell_passes(self._periods(1.21, 1.26)))
        self.assertFalse(symbol_param_cell_passes(self._periods(1.20, 1.26)))
        self.assertFalse(symbol_param_cell_passes(self._periods(1.21, 1.25)))
        self.assertFalse(symbol_param_cell_passes(self._periods(1.21, 1.26, is_n=14)))
        self.assertFalse(symbol_param_cell_passes(self._periods(1.21, 1.26, oos_n=14)))

    def test_rank_passing_by_oos_pf_top5(self):
        from backtest import rank_symbol_param_cells

        cells = [
            {"bracket_pct": 0.18, "periods": self._periods(1.3, 1.4)},
            {"bracket_pct": 0.22, "periods": self._periods(1.3, 2.1)},
            {"bracket_pct": 0.25, "periods": self._periods(1.1, 3.0)},  # IS gate fails
            {"bracket_pct": 0.30, "periods": self._periods(1.4, 1.8)},
        ]
        ranked = rank_symbol_param_cells(cells)
        self.assertEqual([c["bracket_pct"] for c in ranked], [0.22, 0.30, 0.18])
        self.assertEqual(rank_symbol_param_cells(cells, top_n=2)[0]["bracket_pct"], 0.22)


class DashboardOverrideAnnotationTests(unittest.TestCase):
    def test_visible_state_annotates_active_and_override(self):
        from unittest import mock

        import web_dashboard
        from settings_store import coerce_settings

        settings = coerce_settings({})
        settings.update(
            {
                "ACTIVE_SYMBOLS": ["MNQ"],
                "SYMBOL_OVERRIDES": {"MES": {"TREND_ADX_MIN": 25.0}},
                "TREND_ADX_MIN": 30.0,
            }
        )
        synthetic = {
            "timestamp": "2026-12-22 10:15:00 ET",
            "settings": settings,
            "symbols": {
                "SPY": {"rsi": {"1": 50.0}, "price": {"1": 6000.0}, "adx15": 27.0, "atr15_pct": 0.5, "trend15": "UP"},
                "QQQ": {"rsi": {"1": 50.0}, "price": {"1": 25000.0}, "adx15": 27.0, "atr15_pct": 0.5, "trend15": "UP"},
            },
            "paper": {"positions": [], "fills": []},
            "recent_alerts": [],
            "active_alerts": [],
        }
        with mock.patch.object(web_dashboard, "load_settings", return_value=dict(settings)):
            state = web_dashboard._visible_state(dict(synthetic))
        self.assertFalse(state["symbols"]["SPY"]["active"])
        self.assertTrue(state["symbols"]["QQQ"]["active"])
        self.assertEqual(state["symbols"]["SPY"]["symbol_override"], {"TREND_ADX_MIN": 25.0})
        # SPY regime uses its 25.0 override floor (ADX 27 -> STRONG TREND);
        # QQQ keeps the global 30.0 (ADX 27 -> TRANSITION ZONE).
        self.assertEqual(state["symbols"]["SPY"]["regime"], "STRONG TREND")
        self.assertEqual(state["symbols"]["QQQ"]["regime"], "TRANSITION ZONE")


if __name__ == "__main__":
    unittest.main()

