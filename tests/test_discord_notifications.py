"""Discord policy: trades-only notifications.

Discord receives ONLY actual trade lifecycle events: filled entries,
TP/SL/runner/flatten exits, critical safety halts, and the EOD
summary. Unexecuted scanner alerts (alerts.send_alert, the routers,
Donchian candidates in main.py) and every blocked/skipped signal
(SKIP_* guardrail denials, inactive-symbol and basket filters) stay
in the local log / dashboard and must never call the webhook.

No network: webhook sends are captured on the trader instance or
``requests.post`` is mocked and asserted uncalled. Lifecycle posts
are rich embeds: entry/exit/safety-halt webhook JSON payloads are
asserted for title, color bar, description lines, and footer.
"""

import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pandas as pd

import alerts
from alerts import AlertRouter, send_alert
from eod_chart import format_discord_recap
from macd_curl import MacdCurlRouter
from trader import (
    PaperTrader,
    build_entry_embed,
    build_exit_embed,
    build_safety_halt_embed,
    format_missing_stop_discord,
    format_trade_entry_discord,
    format_trade_exit_discord,
)
from trendline_bounce import TrendlineRouter

CT = ZoneInfo("America/Chicago")
ET = ZoneInfo("America/New_York")


def at(hour, minute, day=14):
    return datetime(2026, 12, day, hour, minute, tzinfo=CT)


class _Status:
    def __init__(self):
        self.status = "Submitted"
        self.filled = 0.0
        self.avgFillPrice = 0.0


class _Trade:
    def __init__(self, contract, order):
        self.contract = contract
        self.order = order
        self.orderStatus = _Status()

    def isDone(self):
        return self.orderStatus.status in {"Filled", "Cancelled", "ApiCancelled", "Inactive"}


class _ContractObj:
    symbol = "MES"
    localSymbol = "MESZ6"
    lastTradeDateOrContractMonth = "20261218"
    multiplier = "5"
    exchange = "CME"


class _BlockingIB:
    """Fake IB that fails the test if any order is placed (skip paths)."""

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
        raise AssertionError("blocked/skipped signals must never reach placeOrder")


class _FillingIB:
    """Fake IB whose first (parent/market) order fills immediately."""

    def __init__(self, auto_fill_parent=True):
        self.trades = []
        self.cancelled = []
        self.qty = 0.0
        self.auto_fill_parent = auto_fill_parent
        self._parent_filled_done = False
        self._next = 1

    def isConnected(self):
        return True

    def sleep(self, _s):
        return None

    def placeOrder(self, contract, order):
        if not getattr(order, "orderId", 0):
            order.orderId = self._next
            self._next += 1
        for trade in self.trades:
            if trade.order is order:
                return trade
        trade = _Trade(contract, order)
        self.trades.append(trade)
        if self.auto_fill_parent and not self._parent_filled_done:
            self._parent_filled_done = True
            trade.orderStatus.status = "Filled"
            trade.orderStatus.filled = float(order.totalQuantity or 0)
        return trade

    def cancelOrder(self, order):
        self.cancelled.append(order)
        for trade in self.trades:
            if trade.order is order:
                trade.orderStatus.status = "Cancelled"

    def openTrades(self):
        return [t for t in self.trades if not t.isDone()]

    def positions(self):
        if not self.qty:
            return []
        return [SimpleNamespace(contract=_ContractObj(), position=self.qty, account="DU1", avgCost=30002.5)]


def _trader(directory, ib):
    trader = PaperTrader(
        journal_path=Path(directory) / "trade_journal.json",
        cooldown_path=Path(directory) / "cooldown_state.json",
    )
    trader.ib = ib
    trader.account = "DU1"
    trader._max_shares = 3
    trader._stop_pct = 0.30
    trader._target_pct = 0.30
    trader._trail_pct = 0.12
    trader._halted = False
    sent = []
    trader._send_discord_text = lambda text: sent.append(text) or True
    return trader, sent


def _use_real_sender(trader):
    """Drop the capture lambda; post through the real sender with a fake URL."""
    trader.__dict__.pop("_send_discord_text", None)
    trader.discord_webhook_url = "https://discord.com/api/webhooks/test"
    return trader


def _post_capture():
    calls = []

    def fake_post(url, json=None, timeout=None):
        calls.append({"url": url, "json": json, "timeout": timeout})
        return SimpleNamespace(status_code=204)

    return calls, fake_post


def _embeds(calls):
    return [call["json"]["embeds"][0] for call in calls if (call["json"] or {}).get("embeds")]


def _entry_embeds(calls):
    return [e for e in _embeds(calls) if str(e.get("title") or "").startswith("🚨")]


def _alert(moment, age_seconds=20, direction="LONG", reference=6000.0, **extra):
    alert = {
        "symbol": "SPY",
        "direction": direction,
        "score": 3,
        "reference_price": reference,
        "bar_time": pd.Timestamp(moment - timedelta(seconds=age_seconds)),
    }
    alert.update(extra)
    return alert


class ScannerAlertSilenceTests(unittest.TestCase):
    """Unexecuted scanner alerts print locally; Discord stays silent."""

    def _assert_silent(self, fn):
        env = {"DISCORD_WEBHOOK_URL": "https://discord.com/api/webhooks/test"}
        with patch.dict(os.environ, env), patch("requests.post") as post, redirect_stdout(io.StringIO()):
            fn()
        post.assert_not_called()

    def test_send_alert_never_posts_for_any_module(self):
        cases = [
            {"module": "master_entry", "symbol": "SPY", "type": "SPY READY: ENTRY",
             "timeframe": 1, "ttf_state": "OVERSOLD", "reference_price": 6000.0, "bar_time": None},
            {"module": "macd_curl", "symbol": "SPY", "timeframe": 5, "ttf_state": "OVERSOLD",
             "macd": -1.25, "signal": -1.0, "histogram": -0.25, "reference_price": 6000.0, "bar_time": None},
            {"module": "trendline_bounce", "symbol": "SPY", "timeframe": 1, "ttf_state": "OVERSOLD",
             "trendline": 5990.0, "extreme": 5992.0, "atr": 3.0, "direction": "LONG",
             "reference_price": 6000.0, "bar_time": None},
            {"type": "SPY OVERSOLD", "timeframe": 1, "symbol": "SPY", "spy_rsi": 29.0,
             "reference_price": 6000.0, "bar_time": None},
        ]
        for alert in cases:
            with self.subTest(module=alert.get("module"), type=alert.get("type")):
                self._assert_silent(lambda a=alert: send_alert(a))

    def test_send_alert_still_prints_to_console(self):
        alert = {"module": "master_entry", "symbol": "QQQ", "type": "QQQ READY: ENTRY",
                 "timeframe": 1, "ttf_state": "OVERBOUGHT", "reference_price": 25000.0, "bar_time": None}
        out = io.StringIO()
        with redirect_stdout(out):
            send_alert(alert)
        self.assertIn("QQQ READY: ENTRY", out.getvalue())

    def test_routers_dispatch_without_discord(self):
        plain = {"type": "SPY OVERSOLD", "timeframe": 1, "symbol": "SPY",
                 "reference_price": 6000.0, "bar_time": None}
        macd = {"module": "macd_curl", "symbol": "SPY", "timeframe": 5, "ttf_state": "OVERSOLD",
                "macd": -1.0, "signal": -0.5, "histogram": -0.5, "bar_time": None}
        trend = {"module": "trendline_bounce", "symbol": "SPY", "timeframe": 1, "ttf_state": "OVERSOLD",
                 "trendline": 5990.0, "extreme": 5992.0, "atr": 3.0, "direction": "LONG",
                 "bar_time": pd.Timestamp(at(10, 0))}

        def run():
            self.assertEqual(AlertRouter().dispatch([plain]), [plain])
            router = MacdCurlRouter()
            self.assertEqual(len(router.dispatch([macd])), 1)
            self.assertEqual(router.dispatch([macd]), [])  # same episode: quiet
            self.assertEqual(len(TrendlineRouter().dispatch([trend])), 1)

        self._assert_silent(run)


class SkippedSignalSilenceTests(unittest.TestCase):
    """Blocked/skipped signals log locally only — no Discord webhook."""

    def test_stale_data_skip_is_silent(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader, sent = _trader(tmp, _BlockingIB())
            moment = at(10, 0)
            line = trader._consider("SPY", "BUY", _alert(moment, age_seconds=120), moment, 0.0)
            self.assertIn("SKIP_STALE_DATA", line)
            self.assertEqual(sent, [])
            self.assertEqual(trader.ib.trades, [])

    def test_session_window_skip_is_silent(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader, sent = _trader(tmp, _BlockingIB())
            trader._session_windows = [("08:50", "11:30"), ("13:30", "14:45")]
            moment = at(12, 0)
            line = trader._consider("SPY", "BUY", _alert(moment), moment, 0.0)
            self.assertIn("SKIP_SESSION_WINDOW", line)
            self.assertEqual(sent, [])
            self.assertEqual(trader.ib.trades, [])

    def test_adx_skip_is_silent(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader, sent = _trader(tmp, _BlockingIB())
            trader._session_windows = [("08:50", "11:30")]
            trader._adx15_max_threshold = 25.0
            trader._adx15_hints = {"SPY": 30.0}
            moment = at(10, 0)
            line = trader._consider("SPY", "BUY", _alert(moment), moment, 0.0)
            self.assertIn("SKIP_ADX_REGIME", line)
            self.assertEqual(sent, [])
            self.assertEqual(trader.ib.trades, [])

    def test_recorded_skip_lines_never_notify(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader, sent = _trader(tmp, _BlockingIB())
            trader._record(
                [
                    "skip SPY BUY: SKIP_ADX_REGIME: ADX15 30 >= 25 chop gate [MR]",
                    "skip QQQ SELL: SKIP_LOW_ATR_REGIME: ATR15% 0.05 < 0.15 [MR]",
                    "skip SPY BUY: SKIP_2STRIKE_LOCKOUT: LONG locked [MR]",
                    "skip SPY BUY: SKIP_DAILY_LOSS_LIMIT: daily PnL -800.00 [MR]",
                    "skip SPY BUY: SKIP_BASKET_RANK score=1.0 vs QQQ score=2.0",
                ]
            )
            self.assertEqual(sent, [])


class FormatterTests(unittest.TestCase):
    def test_entry_labels_mr_and_donchian(self):
        mr = format_trade_entry_discord("SPY", "BUY", "MR", 3, 6000.5, 5994.0, 6006.0, 6012.0)
        self.assertIn("**ENTRY FILLED** SPY LONG x3 [TTF (MR)]", mr)
        self.assertIn("Fill: 6000.50 | SL: 5994.00 | TP1: 6006.00 | TP2: 6012.00", mr)
        trend = format_trade_entry_discord("QQQ", "SELL", "TREND_DONCHIAN", 3, 22100.0, 22188.0, 22034.0, 21968.0)
        self.assertIn("**ENTRY FILLED** QQQ SHORT x3 [Donchian (Trend)]", trend)

    def test_exit_labels_and_pnl_lines(self):
        for kind, label in [("TP1", "TP1"), ("TP2", "TP2"), ("STOP", "Stop Loss"),
                            ("RUNNER", "Runner"), ("FLATTEN", "Flatten")]:
            with self.subTest(kind=kind):
                text = format_trade_exit_discord("MNQ", kind, 1, 22000.0, -45.0, daily_pnl=120.5)
                self.assertIn(f"**EXIT — {label}** MNQ x1 @ 22000.00", text)
                self.assertIn("Leg PnL: $-45.00", text)
                self.assertIn("Daily PnL: $+120.50", text)

    def test_exit_without_daily_pnl_omits_line(self):
        text = format_trade_exit_discord("SPY", "TP1", 1, 6006.0, 27.5)
        self.assertNotIn("Daily PnL", text)

    def test_missing_stop_body_is_safety_halt(self):
        text = format_missing_stop_discord("SPY", "BUY", 3)
        self.assertIn("**SAFETY HALT** SPY LONG x3", text)
        self.assertIn("missing its protective stop-loss order", text)

    def test_entry_embed_long_mr(self):
        embed = build_entry_embed(
            "SPY", "BUY", "MR", 3, 6000.50, 5994.00, 6006.00, 6012.00,
            trail_pct=0.12, regime_label="ACTIVE RANGING CHOP",
            adx15=18.2, atr15_pct=0.21,
            timestamp="2026-12-10T10:00:00-06:00", mode="Paper",
        )
        self.assertEqual(embed["title"], "🚨 MES Long @ 6000.50")
        self.assertEqual(embed["color"], 0x22C55E)
        desc = embed["description"]
        self.assertIn("🎯 TP1 6006.00 (+5.50 pts)", desc)
        self.assertIn("🎯 TP2 6012.00 (+11.50 pts)", desc)
        self.assertIn("🏃 Runner: 1 contract (trail 0.12% / active stop)", desc)
        self.assertIn("🛑 Stop 5994.00 (-6.50 pts)", desc)
        self.assertIn("💡 RSI Mean-Reversion (TTF), fading oversold 9-EMA stretch", desc)
        self.assertIn("📊 Regime: ACTIVE RANGING CHOP · ADX15 18.2 · ATR15% 0.21% · Qty 3", desc)
        self.assertIn("🤖 HAL RSI-3000 · Paper Mode · Not financial advice", embed["footer"]["text"])
        self.assertIn("2026-12-10T10:00:00-06:00", embed["footer"]["text"])
        self.assertEqual(embed["timestamp"], "2026-12-10T10:00:00-06:00")
        self.assertNotIn("thumbnail", embed)

    def test_entry_embed_short_trend(self):
        embed = build_entry_embed(
            "QQQ", "SELL", "TREND_DONCHIAN", 3, 22100.00, 22188.00, 22034.00, 21968.00,
            trail_pct=0.30, regime_label="STRONG TREND", adx15=32.0, atr15_pct=0.40,
            timestamp="2026-12-10T10:00:00-06:00", mode="Paper",
        )
        self.assertEqual(embed["title"], "🚨 MNQ Short @ 22100.00")
        self.assertEqual(embed["color"], 0xEF4444)
        desc = embed["description"]
        self.assertIn("🎯 TP1 22034.00 (+66.00 pts)", desc)
        self.assertIn("🎯 TP2 21968.00 (+132.00 pts)", desc)
        self.assertIn("🛑 Stop 22188.00 (-88.00 pts)", desc)
        self.assertIn("💡 Donchian Breakout (T3), riding 15m trend momentum", desc)

    def test_entry_embed_runner_active_stop_when_trail_disabled(self):
        embed = build_entry_embed("SPY", "BUY", "MR", 3, 6000.50, 5994.00, 6006.00, 6012.00, trail_pct=0.0)
        self.assertIn("🏃 Runner: 1 contract (active stop)", embed["description"])
        self.assertIn("ADX15 n/a", embed["description"])

    def test_entry_embed_thumbnail_only_when_set(self):
        with_thumb = build_entry_embed(
            "SPY", "BUY", "MR", 3, 6000.50, 5994.00, 6006.00, 6012.00,
            thumbnail_url="https://example.com/long.png",
        )
        self.assertEqual(with_thumb["thumbnail"], {"url": "https://example.com/long.png"})
        without = build_entry_embed("SPY", "BUY", "MR", 3, 6000.50, 5994.00, 6006.00, 6012.00)
        self.assertNotIn("thumbnail", without)

    def test_exit_embed_titles_colors_and_body(self):
        cases = [
            ("TP1", 27.50, 0x22C55E, "✅ MES TP1 Hit @ 6006.00"),
            ("TP2", 27.50, 0x22C55E, "✅ MES TP2 Hit @ 6012.00"),
            ("STOP", -97.50, 0xEF4444, "🛑 MES Stop Loss @ 5994.00"),
            ("RUNNER", 40.00, 0x22C55E, "🏁 MES Runner Exit @ 6008.00"),
            ("FLATTEN", -10.00, 0xEF4444, "🏁 MES Flatten @ 5999.00"),
        ]
        for kind, pnl, color, title in cases:
            with self.subTest(kind=kind):
                embed = build_exit_embed(
                    "SPY", kind, 1, 6006.00 if kind == "TP1" else 6012.00 if kind == "TP2" else 5994.00 if kind == "STOP" else 6008.00 if kind == "RUNNER" else 5999.00,
                    pnl, daily_pnl=120.50, remaining_qty=2,
                    timestamp="2026-12-10T10:05:00-06:00",
                )
                self.assertEqual(embed["title"], title)
                self.assertEqual(embed["color"], color)
                self.assertIn(f"Leg PnL: ${pnl:+.2f}", embed["description"])
                self.assertIn("Remaining open: 2 contracts", embed["description"])
                self.assertIn("Daily PnL: $+120.50", embed["description"])
                self.assertIn("🤖 HAL RSI-3000 · Not financial advice", embed["footer"]["text"])

    def test_safety_halt_embed_is_amber(self):
        embed = build_safety_halt_embed(
            "Daily loss limit triggered: daily PnL -800.00 breached -750.00.",
            timestamp="2026-12-10T10:00:00-06:00",
        )
        self.assertEqual(embed["title"], "⚠️ Safety Halt")
        self.assertEqual(embed["color"], 0xF59E0B)
        self.assertIn("Daily loss limit triggered", embed["description"])
        self.assertIn("Not financial advice", embed["footer"]["text"])


class EntryExitDiscordTests(unittest.TestCase):
    def _submit(self, trader, symbol="SPY", side="BUY", prices=(6000.50, 6006.00, 6012.00, 5994.00), **kwargs):
        now = datetime(2026, 12, 10, 10, 0, tzinfo=ET)
        with patch("trader.front_contract", return_value=_ContractObj()):
            line = trader._submit_bracket(symbol, side, prices, now, **kwargs)
        return line, now

    def test_filled_entry_posts_rich_embed_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader, _sent = _trader(tmp, _FillingIB())
            _use_real_sender(trader)
            trader._adx15_hints = {"SPY": 18.2}
            trader._atr15_pct_hints = {"SPY": 0.21}
            calls, fake_post = _post_capture()
            env = {"DISCORD_LONG_THUMBNAIL_URL": "", "DISCORD_SHORT_THUMBNAIL_URL": ""}
            with patch.dict(os.environ, env), patch("requests.post", side_effect=fake_post):
                line, _now = self._submit(trader)
            self.assertTrue(line.startswith("submitted BUY SPY"))
            self.assertEqual(len(calls), 1)
            payload = calls[0]["json"]
            self.assertIn("embeds", payload)
            self.assertNotIn("content", payload)
            embed = payload["embeds"][0]
            self.assertEqual(embed["title"], "🚨 MES Long @ 6000.50")
            self.assertEqual(embed["color"], 0x22C55E)
            desc = embed["description"]
            self.assertIn("🎯 TP1 6006.00 (+5.50 pts)", desc)
            self.assertIn("🎯 TP2 6012.00 (+11.50 pts)", desc)
            self.assertIn("🏃 Runner: 1 contract (trail 0.12% / active stop)", desc)
            self.assertIn("🛑 Stop 5994.00 (-6.50 pts)", desc)
            self.assertIn("💡 RSI Mean-Reversion (TTF), fading oversold 9-EMA stretch", desc)
            self.assertIn("📊 Regime: ACTIVE RANGING CHOP · ADX15 18.2 · ATR15% 0.21% · Qty 3", desc)
            self.assertIn("🤖 HAL RSI-3000 · Paper Mode · Not financial advice", embed["footer"]["text"])
            self.assertNotIn("thumbnail", embed)

    def test_filled_short_entry_posts_red_embed(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader, _sent = _trader(tmp, _FillingIB())
            _use_real_sender(trader)
            calls, fake_post = _post_capture()
            with patch("requests.post", side_effect=fake_post):
                self._submit(
                    trader, symbol="SPY", side="SELL",
                    prices=(6000.50, 5995.00, 5989.00, 6007.00),
                )
            embed = _embeds(calls)[0]
            self.assertEqual(embed["title"], "🚨 MES Short @ 6000.50")
            self.assertEqual(embed["color"], 0xEF4444)
            self.assertIn("🎯 TP1 5995.00 (+5.50 pts)", embed["description"])
            self.assertIn("🛑 Stop 6007.00 (-6.50 pts)", embed["description"])
            self.assertIn("fading overbought 9-EMA stretch", embed["description"])

    def test_filled_trend_entry_posts_donchian_embed(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader, _sent = _trader(tmp, _FillingIB())
            _use_real_sender(trader)
            calls, fake_post = _post_capture()
            with patch("requests.post", side_effect=fake_post):
                self._submit(
                    trader, symbol="QQQ",
                    prices=(22100.0, 22133.0, 22166.0, 22012.0),
                    strategy_tag="TREND_DONCHIAN",
                )
            self.assertEqual(len(calls), 1)
            embed = _embeds(calls)[0]
            self.assertEqual(embed["title"], "🚨 MNQ Long @ 22100.00")
            self.assertEqual(embed["color"], 0x22C55E)
            self.assertIn("🎯 TP1 22133.00 (+33.00 pts)", embed["description"])
            self.assertIn("💡 Donchian Breakout (T3), riding 15m trend momentum", embed["description"])

    def test_entry_thumbnail_from_env_when_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader, _sent = _trader(tmp, _FillingIB())
            _use_real_sender(trader)
            calls, fake_post = _post_capture()
            env = {"DISCORD_LONG_THUMBNAIL_URL": "https://example.com/long.png"}
            with patch.dict(os.environ, env), patch("requests.post", side_effect=fake_post):
                self._submit(trader)
            embed = _embeds(calls)[0]
            self.assertEqual(embed["thumbnail"], {"url": "https://example.com/long.png"})

    def test_unfilled_entry_is_silent(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader, sent = _trader(tmp, _FillingIB(auto_fill_parent=False))
            line, _now = self._submit(trader)
            self.assertTrue(line.startswith("submitted BUY SPY"))
            self.assertEqual(sent, [])

    def test_deferred_fill_posts_entry_filled_once_on_reconcile(self):
        # Submit poll misses the fill (deferred-until-fill, silent);
        # when reconcile discovers the live position it posts the
        # ENTRY FILLED alert exactly once, with the parent's actual
        # avg fill and the armed bracket levels.
        with tempfile.TemporaryDirectory() as tmp:
            fake = _FillingIB(auto_fill_parent=False)
            trader, _sent = _trader(tmp, fake)
            _use_real_sender(trader)
            calls, fake_post = _post_capture()
            with patch("requests.post", side_effect=fake_post):
                _line, now = self._submit(trader)
                self.assertEqual(calls, [])
                parent = trader._scaled_positions["SPY"]["parent_trade"]
                parent.orderStatus.status = "Filled"
                parent.orderStatus.filled = 3.0
                parent.orderStatus.avgFillPrice = 6000.75
                fake.qty = 3.0
                trader._manage_scaled_exits(now)
                # The discovery cycle may also post the missing-stop
                # SAFETY HALT (protection was absent until restore arms
                # it); the entry embed itself must fire exactly once.
                entries = _entry_embeds(calls)
                self.assertEqual(len(entries), 1)
                self.assertEqual(entries[0]["title"], "🚨 MES Long @ 6000.75")
                self.assertIn("🎯 TP1 6006.00 (+5.25 pts)", entries[0]["description"])
                self.assertIn("🛑 Stop 5994.00 (-6.75 pts)", entries[0]["description"])
                self.assertTrue(trader._trades[-1]["entry_discord_notified"])
                # Later cycles never re-post the entry.
                trader._manage_scaled_exits(now)
                self.assertEqual(len(_entry_embeds(calls)), 1)

    def test_deferred_fill_posts_once_across_restart_recovery(self):
        # Deferred fill, then a restart before reconcile: recovery
        # discovery posts ENTRY FILLED once (fill from the live
        # position's average cost, levels from the journal), persists
        # the flag, and a second restart stays silent.
        with tempfile.TemporaryDirectory() as tmp:
            fake1 = _FillingIB(auto_fill_parent=False)
            trader1, sent1 = _trader(tmp, fake1)
            self._submit(trader1)
            self.assertEqual(sent1, [])
            self.assertFalse(trader1._trades[-1]["entry_discord_notified"])

            fake2 = _FillingIB()
            fake2.qty = 3.0
            trader2, _sent2 = _trader(tmp, fake2)
            _use_real_sender(trader2)
            calls2, fake_post2 = _post_capture()
            with patch("requests.post", side_effect=fake_post2):
                trader2._manage_scaled_exits(datetime(2026, 12, 10, 10, 1, tzinfo=ET))
            entries2 = _entry_embeds(calls2)
            self.assertEqual(len(entries2), 1)
            self.assertEqual(entries2[0]["title"], "🚨 MES Long @ 6000.50")
            self.assertIn("🎯 TP1 6006.00 (+5.50 pts)", entries2[0]["description"])
            self.assertTrue(trader2._trades[-1]["entry_discord_notified"])

            fake3 = _FillingIB()
            fake3.qty = 3.0
            trader3, _sent3 = _trader(tmp, fake3)
            _use_real_sender(trader3)
            calls3, fake_post3 = _post_capture()
            with patch("requests.post", side_effect=fake_post3):
                trader3._manage_scaled_exits(datetime(2026, 12, 10, 10, 2, tzinfo=ET))
            self.assertEqual(_entry_embeds(calls3), [])

    def test_tp1_fill_posts_exit_embed_with_leg_and_daily_pnl(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = _FillingIB()
            trader, _sent = _trader(tmp, fake)
            _use_real_sender(trader)
            with patch("requests.post", side_effect=_post_capture()[1]):
                _line, now = self._submit(trader)
            calls, fake_post = _post_capture()
            state = trader._scaled_positions["SPY"]
            state["tp1_trade"].orderStatus.status = "Filled"
            state["tp1_trade"].orderStatus.filled = 1.0
            fake.qty = 2.0
            with patch("requests.post", side_effect=fake_post):
                actions = trader._manage_scaled_exits(now)
            self.assertTrue(any("TP1 filled SPY" in a for a in actions))
            self.assertEqual(len(calls), 1)
            embed = calls[0]["json"]["embeds"][0]
            self.assertEqual(embed["title"], "✅ MES TP1 Hit @ 6006.00")
            self.assertEqual(embed["color"], 0x22C55E)
            self.assertIn("Leg PnL: $+27.50", embed["description"])  # (6006-6000.5) x $5 MES
            self.assertIn("Remaining open: 2 contracts", embed["description"])
            self.assertIn("Daily PnL: $+27.50", embed["description"])
            self.assertIn("🤖 HAL RSI-3000 · Not financial advice", embed["footer"]["text"])

    def test_duplicate_exit_leg_posts_only_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader, _sent = _trader(tmp, _FillingIB())
            _use_real_sender(trader)
            with patch("requests.post", side_effect=_post_capture()[1]):
                _line, now = self._submit(trader)
            calls, fake_post = _post_capture()
            with patch("requests.post", side_effect=fake_post):
                first = trader._record_journal_exit("SPY", "STOP", 5994.0, 3, now)
                self.assertIsNotNone(first)  # closes the journal trade
                self.assertEqual(len(calls), 1)
                embed = calls[0]["json"]["embeds"][0]
                self.assertEqual(embed["title"], "🛑 MES Stop Loss @ 5994.00")
                self.assertEqual(embed["color"], 0xEF4444)
                self.assertIn("Leg PnL: $-97.50", embed["description"])  # (5994-6000.5) x $5 x 3
                self.assertIn("Remaining open: 0 contracts", embed["description"])
                again = trader._record_journal_exit("SPY", "STOP", 5994.0, 3, now)
                self.assertIsNone(again)
                self.assertEqual(len(calls), 1)


class _FakeTrade:
    def __init__(self, status="Submitted", order_type="STP"):
        self.orderStatus = SimpleNamespace(status=status, filled=0.0)
        self.order = SimpleNamespace(orderType=order_type, totalQuantity=3)

    def isDone(self):
        return self.orderStatus.status in ("Filled", "Cancelled", "ApiCancelled", "Inactive")


class SafetyHaltDiscordTests(unittest.TestCase):
    def test_drawdown_shield_latch_posts_amber_embed_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader, _sent = _trader(tmp, _BlockingIB())
            _use_real_sender(trader)
            trader._max_account_drawdown_pct = 15.0
            calls, fake_post = _post_capture()
            with patch("requests.post", side_effect=fake_post):
                self.assertIsNone(trader._refresh_drawdown_shield(100_000))
                self.assertEqual(calls, [])
                reason = trader._refresh_drawdown_shield(80_000)  # -20% from peak
                self.assertIn("SKIP_ACCOUNT_DRAWDOWN", reason)
                self.assertEqual(len(calls), 1)
                embed = calls[0]["json"]["embeds"][0]
                self.assertEqual(embed["title"], "⚠️ Safety Halt")
                self.assertEqual(embed["color"], 0xF59E0B)
                self.assertIn("Account drawdown shield triggered", embed["description"])
                self.assertIn("SKIP_ACCOUNT_DRAWDOWN", embed["description"])
                self.assertIn("🤖 HAL RSI-3000 · Not financial advice", embed["footer"]["text"])
                # Latched: later cycles never re-notify.
                trader._refresh_drawdown_shield(70_000)
                self.assertEqual(len(calls), 1)

    def test_daily_loss_trip_posts_amber_embed_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader, _sent = _trader(tmp, _BlockingIB())
            _use_real_sender(trader)
            calls, fake_post = _post_capture()
            with patch("requests.post", side_effect=fake_post):
                trader._trip("daily PnL -800.00 breached -750.00")
                self.assertTrue(trader._halted)
                self.assertEqual(len(calls), 1)
                embed = calls[0]["json"]["embeds"][0]
                self.assertEqual(embed["title"], "⚠️ Safety Halt")
                self.assertEqual(embed["color"], 0xF59E0B)
                self.assertIn("Daily loss limit triggered", embed["description"])
                self.assertIn("-750.00", embed["description"])
                trader._trip("daily PnL -800.00 breached -750.00")
                self.assertEqual(len(calls), 1)

    def test_missing_protective_stop_posts_amber_embed_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader, _sent = _trader(tmp, _BlockingIB())
            _use_real_sender(trader)
            calls, fake_post = _post_capture()
            state = {"side": "BUY", "stop_trade": _FakeTrade("Cancelled")}
            with patch("requests.post", side_effect=fake_post):
                lines = trader._check_bracket_integrity("SPY", state, 3.0, [])
                self.assertEqual(len(lines), 1)
                self.assertEqual(len(calls), 1)
                embed = calls[0]["json"]["embeds"][0]
                self.assertEqual(embed["title"], "⚠️ Safety Halt")
                self.assertEqual(embed["color"], 0xF59E0B)
                self.assertIn("SPY LONG x3", embed["description"])
                self.assertIn("missing its protective stop-loss order", embed["description"])
                trader._check_bracket_integrity("SPY", state, 3.0, [])
                self.assertEqual(len(calls), 1)
                # Flat positions never alert.
                self.assertEqual(trader._check_bracket_integrity("QQQ", {}, 0.0, []), [])
                self.assertEqual(len(calls), 1)


class EodRecapDiscordTests(unittest.TestCase):
    def test_recap_is_trades_only_without_skip_dumps(self):
        summary = {
            "date": "2026-12-14",
            "total_trades": 2,
            "closed_trades": 2,
            "wins": 1,
            "win_rate": 50.0,
            "net_pnl": 10.0,
            "daily_skip_counts": {"SKIP_STALE_DATA": 4, "SKIP_ADX_REGIME": 3},
            "slippage": {"trades": 2, "avg_ticks": 1.0, "total_usd": 5.0},
            "regime_gates": {"skip_counts": {"SKIP_SESSION_WINDOW": 9}},
        }
        text = format_discord_recap(summary, "2026-12-14")
        self.assertIn("HAL RSI-3000 EOD", text)
        self.assertIn("Net PnL: $+10.00", text)
        self.assertNotIn("SKIP_", text)
        self.assertNotIn("Regime Gates", text)

    def test_zero_trade_recap_still_formats_as_wrap_up(self):
        text = format_discord_recap({"date": "2026-12-14", "total_trades": 0, "net_pnl": 0.0}, "2026-12-14")
        self.assertIn("Total Trades: 0", text)
        self.assertNotIn("SKIP_", text)
