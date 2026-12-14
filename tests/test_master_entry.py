"""Master-entry latch: standard alert at score 2, high alert at score 3 or 4."""

import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pandas as pd

from alerts import format_master_alert
from main import _cycle, _ttf_alerts
from master_entry import MasterBook, all_neutral, flags_for, ttf_direction
from settings_store import assemble_state, coerce_settings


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
        self.assertIn("Ref 6012.5 CME ES", text)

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
