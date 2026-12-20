"""Master-entry latch: standard alert at score 2, high alert at score 3 or 4."""

import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pandas as pd

from alerts import format_master_alert
from main import _cycle, _trade_alerts, _ttf_alerts
from master_entry import (
    MasterBook,
    all_neutral,
    ema9,
    extension_blocked,
    extension_reason,
    flags_for,
    guard_inputs_from_bars,
    trade_ready,
    ttf_direction,
)
from settings_store import assemble_state, coerce_settings
from signals import mr_alignment_for


ET = ZoneInfo("America/New_York")
T0 = datetime(2026, 12, 10, 10, 0, tzinfo=ET)


def _rsi(value):
    return {1: value, 3: value, 5: value}


OVERSOLD = _rsi(22.0)
OVERBOUGHT = _rsi(78.0)
NEUTRAL = {1: 40.0, 3: 60.0, 5: 50.0}


class _Trader:
    def __init__(self):
        self.seen = None

    def emergency_flatten(self):
        return []

    def snapshot(self):
        return {
            "connected": False,
            "account": None,
            "daily_pnl": None,
            "positions": [],
            "fills": [],
            "halted": False,
            "status": "off",
        }

    def process(self, alerts, settings=None):
        self.seen = list(alerts)
        return []

    def shutdown(self):
        return None


class _BookCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def book(self):
        return MasterBook(Path(self._tmp.name) / "entry_state.json")


def _step(book, **overrides):
    payload = {
        "symbol": "SPY",
        "now": T0,
        "direction": "LONG",
        "rsi": OVERSOLD,
        "divergence": False,
        "macd": False,
        "bounce": False,
        "reference_price": 6012.5,
        "bar_time": T0,
    }
    payload.update(overrides)
    symbol = payload.pop("symbol")
    return book.step(symbol, **payload)


class ScoreTests(_BookCase):
    def test_idle_until_ttf_aligns(self):
        book = self.book()
        self.assertIsNone(_step(book, direction=None, rsi=NEUTRAL))
        self.assertEqual(book.view("SPY")["label"], "IDLE")
        _step(book)
        view = book.view("SPY")
        self.assertEqual(view["state"], "ARMED")
        self.assertEqual(view["score"], 0)
        self.assertEqual(view["label"], "ARMED · Score: 0/4 - Waiting for Bounce")

    def test_divergence_plus_macd_fires_tier_1_only(self):
        book = self.book()
        _step(book, divergence=True)
        alert = _step(book, now=T0 + timedelta(minutes=1), macd=True)
        self.assertEqual(alert["tier"], "standard")
        self.assertEqual(alert["type"], "SPY 0DTE ENTRY: STANDARD CONFLUENCE (2/4)")
        self.assertEqual(alert["score"], 2)
        self.assertIn("Divergence", alert["note"])
        self.assertIn("MACD", alert["note"])
        self.assertNotIn("Trendline bounce", alert["note"])
        self.assertEqual(book.view("SPY")["label"], "PARTIAL_FIRED | Score: 2/4 - Watching for Bounce")
        again = _step(book, now=T0 + timedelta(minutes=2), divergence=True, macd=True)
        self.assertIsNone(again)
        self.assertEqual(book.view("SPY")["state"], "PARTIAL_FIRED")

    def test_divergence_plus_macd_then_bounce_upgrades_to_tier_2(self):
        book = self.book()
        standard = _step(book, divergence=True, macd=True)
        self.assertEqual(standard["type"], "SPY 0DTE ENTRY: STANDARD CONFLUENCE (2/4)")
        self.assertEqual(book.view("SPY")["state"], "PARTIAL_FIRED")
        upgrade = _step(book, now=T0 + timedelta(minutes=4), divergence=True, macd=True, bounce=True)
        self.assertEqual(upgrade["tier"], "high")
        self.assertEqual(upgrade["type"], "SPY 0DTE READY: HIGH CONFLUENCE ENTRY (3+/4)")
        self.assertEqual(upgrade["score"], 4)
        self.assertIn("Divergence", upgrade["note"])
        self.assertIn("MACD", upgrade["note"])
        self.assertIn("Trendline bounce", upgrade["note"])
        self.assertEqual(book.view("SPY")["state"], "FIRED")
        self.assertIsNone(_step(book, now=T0 + timedelta(minutes=5), divergence=True, macd=True, bounce=True))
        self.assertEqual(book.view("SPY")["state"], "FIRED")

    def test_each_category_counts_once(self):
        book = self.book()
        _step(book, divergence=True)
        _step(book, now=T0 + timedelta(minutes=1), divergence=True)
        self.assertEqual(book.view("SPY")["score"], 1)
        _step(book, now=T0 + timedelta(minutes=2), bounce=True)
        self.assertEqual(book.view("SPY")["state"], "FIRED")
        self.assertEqual(book.view("SPY")["score"], 3)

    def test_bounce_alone_fires_tier_1_and_can_upgrade(self):
        book = self.book()
        alert = _step(book, bounce=True)
        self.assertEqual(alert["type"], "SPY 0DTE ENTRY: STANDARD CONFLUENCE (2/4)")
        self.assertEqual(book.view("SPY")["score"], 2)
        self.assertEqual(book.view("SPY")["label"], "PARTIAL_FIRED | Score: 2/4 - Watching for MACD or divergence")
        upgrade = _step(book, now=T0 + timedelta(minutes=1), bounce=True, divergence=True)
        self.assertEqual(upgrade["type"], "SPY 0DTE READY: HIGH CONFLUENCE ENTRY (3+/4)")
        self.assertEqual(upgrade["score"], 3)
        self.assertEqual(book.view("SPY")["state"], "FIRED")

    def test_bounce_plus_divergence_fires_once(self):
        book = self.book()
        alert = _step(book, divergence=True, bounce=True)
        self.assertIsNotNone(alert)
        self.assertEqual(alert["module"], "master_entry")
        self.assertEqual(alert["type"], "SPY 0DTE READY: HIGH CONFLUENCE ENTRY (3+/4)")
        self.assertEqual(alert["tier"], "high")
        self.assertEqual(alert["score"], 3)
        self.assertEqual(alert["ttf_state"], "OVERSOLD")
        self.assertIn("Divergence", alert["note"])
        self.assertIn("Trendline bounce", alert["note"])
        again = _step(book, now=T0 + timedelta(minutes=1), divergence=True, macd=True, bounce=True)
        self.assertIsNone(again)
        self.assertEqual(book.view("SPY")["state"], "FIRED")
        self.assertEqual(book.view("SPY")["score"], 3)

    def test_all_three_categories_score_four(self):
        book = self.book()
        alert = _step(book, divergence=True, macd=True, bounce=True)
        self.assertEqual(alert["score"], 4)
        self.assertEqual(book.view("SPY")["label"], "FIRED · Score: 4/4")

    def test_flags_collapse_timeframes_and_ignore_the_other_side(self):
        divergence = [
            {"symbol": "SPY", "direction": "LONG", "type": "SPY BULLISH DIVERGENCE", "timeframe": minutes}
            for minutes in (1, 3, 5)
        ]
        macd = [{"symbol": "SPY", "direction": "SHORT", "type": "SPY MACD CURL"}]
        bounce = [{"symbol": "SPY", "direction": "LONG", "type": "SPY TTF 3m TRENDLINE BOUNCE"}]
        self.assertEqual(flags_for("SPY", "LONG", divergence, macd, bounce), (True, False, True))
        self.assertEqual(flags_for("SPY", None, divergence, macd, bounce), (False, False, False))

    def test_neutral_band_requires_every_timeframe(self):
        self.assertTrue(all_neutral({"1": 40, "3": 60, "5": 50}))
        self.assertFalse(all_neutral({1: 39.9, 3: 50, 5: 50}))
        self.assertFalse(all_neutral({1: 50, 3: 50}))
        self.assertFalse(all_neutral({1: 50, 3: None, 5: 50}))
        self.assertEqual(ttf_direction({"1": 20, "3": 20, "5": 20}, 30, 70), "LONG")
        self.assertEqual(ttf_direction(_rsi(80), 30, 70), "SHORT")
        self.assertIsNone(ttf_direction({1: 20, 3: 50, 5: 20}, 30, 70))

    def test_fired_holds_until_every_rsi_is_neutral(self):
        book = self.book()
        _step(book, divergence=True, bounce=True)
        self.assertIsNone(_step(book, now=T0 + timedelta(minutes=1), rsi={1: 50, 3: 50, 5: 70}))
        self.assertEqual(book.view("SPY")["state"], "FIRED")
        self.assertIsNone(_step(book, now=T0 + timedelta(minutes=2), rsi={1: 50, 3: 50}))
        self.assertEqual(book.view("SPY")["state"], "FIRED")
        self.assertIsNone(_step(book, now=T0 + timedelta(minutes=3), direction=None, rsi=NEUTRAL))
        self.assertEqual(book.view("SPY")["state"], "IDLE")

    def test_neutral_while_armed_resets_without_an_alert(self):
        book = self.book()
        _step(book, divergence=True)
        self.assertIsNone(_step(book, now=T0 + timedelta(minutes=1), direction=None, rsi=NEUTRAL))
        self.assertEqual(book.view("SPY")["state"], "IDLE")
        _step(book, now=T0 + timedelta(minutes=2))
        self.assertEqual(book.view("SPY")["state"], "ARMED")
        self.assertEqual(book.view("SPY")["score"], 0)

    def test_expiry_blocks_rearm_until_ttf_clears(self):
        book = self.book()
        _step(book, divergence=True)
        self.assertEqual(book.view("SPY")["state"], "ARMED")
        still = _step(book, now=T0 + timedelta(minutes=14, seconds=59), divergence=True)
        self.assertIsNone(still)
        self.assertEqual(book.view("SPY")["state"], "ARMED")
        expired = _step(book, now=T0 + timedelta(minutes=15), divergence=True)
        self.assertIsNone(expired)
        self.assertEqual(book.view("SPY")["state"], "IDLE")
        blocked = _step(book, now=T0 + timedelta(minutes=16), divergence=True, bounce=True)
        self.assertIsNone(blocked)
        self.assertEqual(book.view("SPY")["state"], "IDLE")
        _step(book, now=T0 + timedelta(minutes=17), direction=None, rsi=NEUTRAL)
        rearmed = _step(book, now=T0 + timedelta(minutes=18), bounce=True)
        self.assertEqual(rearmed["tier"], "standard")
        self.assertEqual(book.view("SPY")["state"], "PARTIAL_FIRED")
        self.assertEqual(book.view("SPY")["score"], 2)

    def test_expiry_still_allows_the_opposite_side(self):
        book = self.book()
        _step(book, divergence=True)
        self.assertIsNone(_step(book, now=T0 + timedelta(minutes=15)))
        self.assertEqual(book.view("SPY")["state"], "IDLE")
        _step(book, now=T0 + timedelta(minutes=16), direction="SHORT", rsi=OVERBOUGHT, bounce=True)
        view = book.view("SPY")
        self.assertEqual(view["state"], "PARTIAL_FIRED")
        self.assertEqual(view["direction"], "SHORT")
        self.assertEqual(view["score"], 2)

    def test_a_hit_on_the_expiry_bar_still_fires(self):
        book = self.book()
        _step(book, divergence=True)
        alert = _step(book, now=T0 + timedelta(minutes=15), bounce=True)
        self.assertIsNotNone(alert)
        self.assertEqual(book.view("SPY")["state"], "FIRED")

    def test_opposite_ttf_starts_a_new_arm(self):
        book = self.book()
        _step(book, now=T0, divergence=True)
        _step(book, now=T0 + timedelta(minutes=14), direction="SHORT", rsi=OVERBOUGHT)
        self.assertEqual(book.view("SPY")["direction"], "SHORT")
        self.assertEqual(book.view("SPY")["score"], 0)
        self.assertEqual(book.view("SPY")["state"], "ARMED")
        _step(book, now=T0 + timedelta(minutes=16), direction="SHORT", rsi=OVERBOUGHT)
        self.assertEqual(book.view("SPY")["state"], "ARMED")

    def test_unknown_symbol_is_ignored(self):
        book = self.book()
        self.assertIsNone(_step(book, symbol="XYZ"))
        self.assertEqual(set(book._symbols), {"SPY", "QQQ", "IWM"})

    def test_fired_survives_a_restart(self):
        book = self.book()
        _step(book, divergence=True, bounce=True)
        book.save()
        restored = MasterBook(book.path)
        alert = _step(restored, now=T0 + timedelta(minutes=1), divergence=True, bounce=True)
        self.assertIsNone(alert)
        self.assertEqual(restored.view("SPY")["state"], "FIRED")

    def test_partial_fired_survives_a_restart_and_can_upgrade(self):
        book = self.book()
        _step(book, divergence=True, macd=True)
        book.save()
        restored = MasterBook(book.path)
        self.assertIsNone(_step(restored, now=T0 + timedelta(minutes=1), divergence=True, macd=True))
        self.assertEqual(restored.view("SPY")["state"], "PARTIAL_FIRED")
        upgrade = _step(restored, now=T0 + timedelta(minutes=2), bounce=True)
        self.assertEqual(upgrade["type"], "SPY 0DTE READY: HIGH CONFLUENCE ENTRY (3+/4)")
        self.assertEqual(restored.view("SPY")["state"], "FIRED")

    def test_fired_lockout_ends_when_the_window_expires(self):
        book = self.book()
        _step(book, divergence=True, bounce=True)
        self.assertEqual(book.view("SPY")["state"], "FIRED")
        self.assertIsNone(_step(book, now=T0 + timedelta(minutes=15), divergence=True, bounce=True))
        self.assertEqual(book.view("SPY")["state"], "IDLE")
        self.assertIsNone(_step(book, now=T0 + timedelta(minutes=16), divergence=True, bounce=True))
        self.assertEqual(book.view("SPY")["state"], "IDLE")

    def test_discord_text_names_the_equity_and_the_future(self):
        text = format_master_alert(
            {
                "symbol": "SPY",
                "type": "SPY 0DTE READY: HIGH CONFLUENCE ENTRY (3+/4)",
                "ttf_state": "OVERSOLD",
                "note": "Score 3/4 · Divergence · Trendline bounce",
                "reference_price": 6012.5,
                "bar_time": pd.Timestamp("2026-12-10 15:04+00:00"),
            }
        )
        self.assertIn("**SPY 0DTE READY: HIGH CONFLUENCE ENTRY (3+/4)**", text)
        self.assertIn("TTF OVERSOLD", text)
        self.assertIn("Score 3/4 · Divergence · Trendline bounce", text)
        self.assertIn("Ref 6012.5 CME MES", text)

    def test_dashboard_state_keeps_the_entry_label(self):
        state = assemble_state(
            rows=[
                {
                    "symbol": "SPY",
                    "rsi": {},
                    "price": {},
                    "bar": {},
                    "signal": "",
                    "entry": {
                        "state": "PARTIAL_FIRED",
                        "score": 2,
                        "label": "PARTIAL_FIRED | Score: 2/4 - Watching for Bounce",
                    },
                }
            ],
            recent_alerts=[],
            paper={"connected": False, "daily_pnl": None, "positions": [], "fills": []},
            settings=coerce_settings({}),
            ibkr={"connected": False, "host": "127.0.0.1", "port": 4001},
            generated_at="2026-12-10 10:00:00 ET",
        )
        self.assertEqual(
            state["symbols"]["SPY"]["entry"]["label"],
            "PARTIAL_FIRED | Score: 2/4 - Watching for Bounce",
        )

    def test_ttf_filter_drops_divergence_only(self):
        kept = _ttf_alerts(
            [
                {"type": "SPY TTF OVERSOLD", "symbol": "SPY"},
                {"type": "SPY BULLISH DIVERGENCE", "symbol": "SPY"},
            ]
        )
        self.assertEqual([alert["type"] for alert in kept], ["SPY TTF OVERSOLD"])

    def test_trade_alerts_block_score_zero_and_one(self):
        alerts = [{"type": "SPY TTF OVERSOLD", "symbol": "SPY", "direction": "LONG"}]
        for score in (0, 1):
            entries = {"SPY": {"direction": "LONG", "score": score}}
            self.assertEqual(_trade_alerts(alerts, entries), [])
        for score in (2, 3, 4):
            entries = {"SPY": {"direction": "LONG", "score": score}}
            kept = _trade_alerts(alerts, entries)
            self.assertEqual(len(kept), 1)
            self.assertEqual(kept[0]["score"], score)
        # Direction mismatch or missing entry also blocks.
        self.assertEqual(_trade_alerts(alerts, {"SPY": {"direction": "SHORT", "score": 4}}), [])
        self.assertEqual(_trade_alerts(alerts, {}), [])


class ThreeIndexConfluenceGateTests(unittest.TestCase):
    def _reading(self, rsi, close=10000.0, ema9_value=10010.0):
        return {"rsi": rsi, "close": close, "ema9": ema9_value}

    def _data(self, rsi_by_symbol):
        return {
            symbol: {m: self._reading(value) for m in (1, 3, 5)}
            for symbol, value in rsi_by_symbol.items()
        }

    def test_alignment_counts_rsi_and_ema9_legs(self):
        data = self._data({"SPY": 20.0, "QQQ": 25.0, "IWM": 28.0})
        alignment = mr_alignment_for(data, "LONG", 30.0, 70.0)
        self.assertEqual(alignment["count"], 3)
        self.assertTrue(alignment["aligned"])
        self.assertEqual(
            alignment["indexes"], {"MES": True, "MNQ": True, "M2K": True}
        )
        # One timeframe out of extremity breaks that index.
        data["IWM"][5] = self._reading(50.0)
        alignment = mr_alignment_for(data, "LONG", 30.0, 70.0)
        self.assertEqual(alignment["count"], 2)
        self.assertFalse(alignment["indexes"]["M2K"])
        # 1m close more than 0.15% above EMA9 breaks the LONG EMA leg.
        data = self._data({"SPY": 20.0, "QQQ": 25.0, "IWM": 28.0})
        data["SPY"][1] = self._reading(20.0, close=10020.0, ema9_value=10000.0)
        alignment = mr_alignment_for(data, "LONG", 30.0, 70.0)
        self.assertEqual(alignment["count"], 2)
        self.assertFalse(alignment["indexes"]["MES"])
        # SHORT mirrors.
        data = {
            symbol: {
                m: self._reading(75.0, close=10010.0, ema9_value=10000.0)
                for m in (1, 3, 5)
            }
            for symbol in ("SPY", "QQQ", "IWM")
        }
        alignment = mr_alignment_for(data, "SHORT", 30.0, 70.0)
        self.assertEqual(alignment["count"], 3)

    def _alert(self, count):
        alert = {"type": "QQQ TTF OVERSOLD", "symbol": "QQQ", "direction": "LONG"}
        if count is not None:
            alert["mr_alignment"] = {
                "direction": "LONG",
                "count": count,
                "required": 3,
                "aligned": count >= 3,
                "indexes": {"MES": count >= 2, "MNQ": True, "M2K": count >= 3},
            }
        return alert

    def test_trade_alerts_gate_on_3index_flag(self):
        import io
        from contextlib import redirect_stdout

        entries = {"QQQ": {"direction": "LONG", "score": 3}}
        on = {"MR_REQUIRE_3INDEX_CONFLUENCE": True}
        off = {"MR_REQUIRE_3INDEX_CONFLUENCE": False}
        self.assertEqual(len(_trade_alerts([self._alert(3)], entries, on)), 1)
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            kept = _trade_alerts([self._alert(2)], entries, on)
        self.assertEqual(kept, [])
        self.assertIn("SKIP_3INDEX_CONFLUENCE", buffer.getvalue())
        self.assertIn("QQQ LONG", buffer.getvalue())
        self.assertIn("2/3", buffer.getvalue())
        # Missing alignment stamp fails closed while the flag is on.
        self.assertEqual(_trade_alerts([self._alert(None)], entries, on), [])
        # Flag off (or settings absent) keeps the incumbent behavior.
        self.assertEqual(len(_trade_alerts([self._alert(1)], entries, off)), 1)
        self.assertEqual(len(_trade_alerts([self._alert(1)], entries)), 1)


class ExtensionGuardTests(_BookCase):
    def test_ema9_and_extension_thresholds(self):
        closes = [100.0] * 9
        self.assertAlmostEqual(ema9(closes), 100.0)
        self.assertIsNone(ema9([100.0] * 8))
        # Exactly 0.15% above is allowed; more than that blocks. Mirror for SHORT.
        self.assertIsNone(extension_reason("LONG", 100.15, 100.0))
        self.assertIsNotNone(extension_reason("LONG", 100.16, 100.0))
        self.assertIsNone(extension_reason("SHORT", 99.85, 100.0))
        self.assertIsNotNone(extension_reason("SHORT", 99.84, 100.0))
        self.assertTrue(extension_blocked("LONG", 101.0, 100.0))
        self.assertFalse(extension_blocked("LONG", 100.10, 100.0))
        self.assertIsNone(extension_reason("LONG", 101.0, None))

    def test_exhausted_candle_range_in_entry_direction_only(self):
        self.assertIsNotNone(extension_reason("LONG", 100.0, None, 10.0, 4.0, 5.0))
        self.assertIsNone(extension_reason("LONG", 100.0, None, 10.0, 4.0, -5.0))
        self.assertIsNotNone(extension_reason("SHORT", 100.0, None, 10.0, 4.0, -5.0))
        self.assertIsNone(extension_reason("SHORT", 100.0, None, 10.0, 4.0, 5.0))
        # Exactly 2x average does not exceed it.
        self.assertIsNone(extension_reason("LONG", 100.0, None, 8.0, 4.0, 5.0))

    def test_guard_inputs_from_bars(self):
        bars = [{"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5}] * 9
        bars.append({"open": 100.5, "high": 110.0, "low": 100.0, "close": 109.0})
        inputs = guard_inputs_from_bars(bars)
        self.assertEqual(inputs["trigger_range"], 10.0)
        self.assertEqual(inputs["average_range"], 2.0)
        self.assertEqual(inputs["trigger_move"], 8.5)
        self.assertIsNotNone(inputs["ema9"])
        self.assertTrue(
            extension_blocked("LONG", 109.0, inputs["ema9"], inputs["trigger_range"], inputs["average_range"], inputs["trigger_move"])
        )

    def test_extended_long_blocks_alert_and_trade_ready_until_pullback(self):
        book = self.book()
        # Price 6012.5 vs EMA9 6000 is +0.21% extended: bounce flags latch (score 2)
        # but no alert fires and the trade gate stays closed.
        blocked = _step(book, bounce=True, ema9_value=6000.0)
        self.assertIsNone(blocked)
        view = book.view("SPY")
        self.assertEqual(view["score"], 2)
        self.assertTrue(view["extension_blocked"])
        self.assertIn("EMA9", view["extension_reason"])
        self.assertFalse(view["trade_ready"])
        self.assertFalse(trade_ready(book._symbols["SPY"]))
        # A later non-extended step fires the latched standard alert.
        alert = _step(book, now=T0 + timedelta(minutes=1), reference_price=6005.0, ema9_value=6000.0)
        self.assertIsNotNone(alert)
        self.assertEqual(alert["tier"], "standard")
        self.assertFalse(book.view("SPY")["extension_blocked"])

    def test_exhausted_candle_blocks_short_mirror(self):
        book = self.book()
        alert = _step(
            book,
            direction="SHORT",
            rsi=OVERBOUGHT,
            bounce=True,
            reference_price=6000.0,
            trigger_range=12.0,
            average_range=5.0,
            trigger_move=-10.0,
        )
        self.assertIsNone(alert)
        view = book.view("SPY")
        self.assertTrue(view["extension_blocked"])
        self.assertIn("exhausted candle", view["extension_reason"])
        self.assertFalse(view["trade_ready"])

    def test_trade_alerts_skip_extension_blocked_view(self):
        alerts = [{"type": "SPY TTF OVERSOLD", "symbol": "SPY", "direction": "LONG"}]
        entries = {"SPY": {"direction": "LONG", "score": 3, "trade_ready": False, "extension_blocked": True}}
        self.assertEqual(_trade_alerts(alerts, entries), [])


class CycleTests(_BookCase):
    def test_cycle_sends_only_the_confluence_alert(self):
        bar = pd.Timestamp("2026-12-10 15:04+00:00")

        def row(symbol, rsi, signal=""):
            return {
                "symbol": symbol,
                "rsi": {1: rsi, 3: rsi, 5: rsi},
                "bar": {1: bar, 3: bar, 5: bar},
                "close": {1: 6012.5, 3: 6010.0, 5: 6008.0},
                "bars": {1: 10, 3: 10, 5: 10},
                "signal": signal,
            }

        rows = [
            row("SPY", 22.0, "TTF OVERSOLD, BULLISH 1m"),
            row("QQQ", 55.0),
            row("IWM", 55.0),
        ]
        alerts = [
            {"type": "SPY TTF OVERSOLD", "symbol": "SPY", "direction": "LONG", "timeframe": "1/3/5", "reference_price": 6012.5},
            {"type": "SPY BULLISH DIVERGENCE", "symbol": "SPY", "direction": "LONG", "timeframe": 1},
            {"type": "QQQ BULLISH DIVERGENCE", "symbol": "QQQ", "direction": "LONG", "timeframe": 1},
        ]
        macd_alerts = [{"module": "macd_curl", "type": "SPY MACD CURL", "symbol": "SPY", "direction": "LONG", "timeframe": 1}]
        trend_alerts = [{"module": "trendline_bounce", "type": "SPY TTF 1m TRENDLINE BOUNCE", "symbol": "SPY", "direction": "LONG", "timeframe": 1}]
        sent = []
        captured = {}
        book = self.book()
        trader = _Trader()

        def capture(payload):
            captured["state"] = payload

        with patch("main.scan", return_value=(rows, alerts)), \
             patch("main.scan_macd_curl", return_value=macd_alerts), \
             patch("main.scan_trendline", return_value=(trend_alerts, {"SPY": {"status": "line"}})), \
             patch("main.load_settings", return_value=coerce_settings({})), \
             patch("main.consume_flatten", return_value=False), \
             patch("main._maybe_eod", return_value=None), \
             patch("main._write_bars_cache", return_value=None), \
             patch("main.read_state", side_effect=lambda: captured.get("state") or {}), \
             patch("main.write_state", side_effect=capture), \
             patch("alerts.send_alert", side_effect=sent.append), \
             patch("main.send_alert", side_effect=sent.append):
            self.assertEqual(_cycle(book, trader), 0)
            self.assertEqual(_cycle(book, trader), 0)

        kinds = [alert.get("type") for alert in sent]
        self.assertEqual(kinds, ["SPY 0DTE READY: HIGH CONFLUENCE ENTRY (3+/4)"])
        self.assertEqual([alert.get("type") for alert in trader.seen], ["SPY TTF OVERSOLD"])
        entry = captured["state"]["symbols"]["SPY"]["entry"]
        self.assertEqual(entry["state"], "FIRED")
        self.assertEqual(captured["state"]["symbols"]["SPY"]["trendline"]["status"], "line")
        recent = [alert["type"] for alert in captured["state"]["recent_alerts"]]
        self.assertEqual(recent, ["SPY 0DTE READY: HIGH CONFLUENCE ENTRY (3+/4)"])
        active = [alert["type"] for alert in captured["state"]["active_alerts"]]
        self.assertEqual(active, [])
        self.assertTrue((book.path).is_file())


if __name__ == "__main__":
    unittest.main()
