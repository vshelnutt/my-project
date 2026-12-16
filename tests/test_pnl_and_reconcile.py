"""Regression tests for the 2026-12-16 bugs.

1. Frozen DAILY PNL badge: yesterday's 161.52 carried over because the
   reqPnL subscription was never rolled at the Chicago trading-day
   boundary. Daily PnL must reset to today-only values (reqPnL fresh
   subscription, reqAccountSummary / today-journal fallback, else 0.0
   right after the roll).
2. Orphaned TP2 / runner trail: after a restart the in-memory bracket
   was gone, so a LONG x2 (TP1 HIT) that blew past TP2 never closed the
   TP2 leg or armed the runner trail. Startup/cycle reconciliation must
   rebuild the bracket from the journal + live IBKR state, restore
   missing TP1/TP2/STOP orders, market-close a missed TP2 leg, and arm
   the runner TRAIL. Past +0.40% the runner trail tightens 0.12 -> 0.06.
"""

import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zoneinfo import ZoneInfo

from trader import (
    PaperTrader,
    effective_runner_trail_pct,
    trade_profit_pct,
    trailing_amount,
)

ET = ZoneInfo("America/New_York")
CT = ZoneInfo("America/Chicago")
MULT = {"MES": "5", "MNQ": "2", "M2K": "5"}


class _Status:
    def __init__(self):
        self.status = "Submitted"
        self.filled = 0.0


class _Trade:
    def __init__(self, contract, order):
        self.contract = contract
        self.order = order
        self.orderStatus = _Status()

    def isDone(self):
        return self.orderStatus.status in {"Filled", "Cancelled", "ApiCancelled", "Inactive"}


class _ContractObj:
    def __init__(self, symbol="MES", local="MESZ6"):
        self.symbol = symbol
        self.localSymbol = local
        self.lastTradeDateOrContractMonth = "20270319"
        self.multiplier = MULT[symbol]


class _Pos:
    def __init__(self, contract, qty, quote):
        self.contract = contract
        self.position = qty
        self.account = "DU1"
        self.avgCost = quote * float(contract.multiplier)


class _FakeIB:
    """Minimal IB double: positions/prices/PnL are per-test controllable."""

    def __init__(self):
        self.trades = []
        self.cancelled = []
        self.cancelled_pnl = []
        self._next = 1
        self.positions_map = {}  # equity -> (qty, entry quote)
        self.price_map = {}  # root -> live price
        self.account_summary = {}  # tag -> float
        self.pnl_value = float("nan")
        self.fresh_pnl_value = float("nan")
        self.sleeps = []
        self.req_positions_calls = 0
        self.req_executions_calls = 0
        self.req_executions_filters = []
        self.executions_payload = []
        # When set, reqPositions() clears positions_map (fills "clear"
        # only on the forced re-request, like a slow flatten fill).
        self.clear_positions_on_req_positions = False
        # Simulate the marketable entry limit filling at once so
        # _submit_bracket's fill poll succeeds and exits arm.
        self.auto_fill_parent = True
        self._parent_filled_done = False

    def isConnected(self):
        return True

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        return None

    def placeOrder(self, contract, order):
        if not getattr(order, "orderId", 0):
            order.orderId = self._next
            self._next += 1
        else:
            self._next = max(self._next, int(order.orderId) + 1)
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

    def openOrders(self):
        return [t.order for t in self.openTrades()]

    def positions(self):
        rows = []
        for symbol, (qty, quote) in self.positions_map.items():
            root = {"SPY": "MES", "QQQ": "MNQ", "IWM": "M2K"}[symbol]
            rows.append(_Pos(_ContractObj(root), qty, quote))
        return rows

    def reqTickers(self, contract):
        price = self.price_map.get(contract.symbol)
        return [SimpleNamespace(marketPrice=lambda: price, last=price, close=price)]

    def reqPnL(self, account):
        return SimpleNamespace(dailyPnL=self.fresh_pnl_value)

    def cancelPnL(self, account):
        self.cancelled_pnl.append(account)

    def reqPositions(self):
        self.req_positions_calls += 1
        if self.clear_positions_on_req_positions:
            self.positions_map.clear()
        return self.positions()

    def reqExecutions(self, exec_filter=None):
        self.req_executions_calls += 1
        self.req_executions_filters.append(exec_filter)
        return list(self.executions_payload)

    def reqAccountSummary(self, *args, **kwargs):
        # ib_insync's real signature is reqAccountSummary() (all accounts);
        # accept the older (account, tag, group) shape too.
        if args and isinstance(args[1] if len(args) > 1 else "", str) and "," not in str(args[1] if len(args) > 1 else ""):
            tag = args[1]
            if tag not in self.account_summary:
                return []
            return [SimpleNamespace(tag=tag, value=str(self.account_summary[tag]))]
        return self.accountSummary()

    def accountSummary(self, account=""):
        return [
            SimpleNamespace(tag=tag, value=str(value), account="DU1")
            for tag, value in self.account_summary.items()
        ]


def _fake_trader():
    trader = PaperTrader()
    trader._test_tmp = tempfile.TemporaryDirectory()
    trader._journal_path = Path(trader._test_tmp.name) / "trade_journal.json"
    trader._cooldown_path = Path(trader._test_tmp.name) / "cooldown_state.json"
    trader._trades = []
    trader._journal = []
    trader._exit_cooldowns = {}
    fake = _FakeIB()
    trader.ib = fake
    trader.account = "DU1"
    trader.connected = True
    trader._max_shares = 3
    trader._stop_pct = 0.12
    trader._target_pct = 0.24
    trader._trail_pct = 0.12
    return trader, fake, _ContractObj()


def _submit_spy_long(trader, fake, contract, base):
    with patch("trader.front_contract", return_value=contract):
        line = trader._submit_bracket("SPY", "BUY", (6000.50, 6006.00, 6012.00, 5994.00), base)
    assert line.startswith("submitted BUY SPY"), line
    fake.positions_map["SPY"] = (3.0, 6000.50)
    fake.price_map["MES"] = 6000.50
    return trader._scaled_positions["SPY"]


def _fill_tp1(trader, fake, state, base):
    state["tp1_trade"].orderStatus.status = "Filled"
    state["tp1_trade"].orderStatus.filled = 1.0
    fake.positions_map["SPY"] = (2.0, 6000.50)
    return trader._manage_scaled_exits(base + timedelta(minutes=2))


class DailyPnlTests(unittest.TestCase):
    def test_new_chicago_day_resubscribes_and_uses_account_summary_fallback(self):
        trader, fake, _c = _fake_trader()
        # Yesterday's frozen subscription still shows +161.52.
        trader._pnl = SimpleNamespace(dailyPnL=161.52)
        trader._pnl_day = date(2026, 12, 15)
        # Fresh reqPnL after re-subscribe is still NaN (farm warming up),
        # but the account summary already has today's real numbers.
        fake.fresh_pnl_value = float("nan")
        fake.account_summary = {"RealizedPnL": -40.0, "UnrealizedPnL": -25.0}
        now = datetime(2026, 12, 16, 10, 0, tzinfo=CT)
        value = trader._daily_pnl(now)
        # Yesterday's 161.52 is never carried over; today-only fallback wins.
        self.assertEqual(value, -65.0)
        self.assertEqual(trader._pnl_day, date(2026, 12, 16))
        self.assertIn("DU1", fake.cancelled_pnl)
        # Split fields come from the same IBKR account values.
        acct = trader._account_pnl(now)
        self.assertEqual(acct["realized_pnl"], -40.0)
        self.assertEqual(acct["unrealized_pnl"], -25.0)

    def test_new_day_with_no_sources_is_none_never_stale_or_invented(self):
        trader, fake, _c = _fake_trader()
        trader._pnl = SimpleNamespace(dailyPnL=161.52)
        trader._pnl_day = date(2026, 12, 15)
        fake.fresh_pnl_value = float("nan")
        fake.account_summary = {}
        now = datetime(2026, 12, 16, 0, 30, tzinfo=CT)
        # No IBKR source yet: None (unknown), never yesterday's 161.52
        # and never a locally invented 0.0.
        self.assertIsNone(trader._daily_pnl(now))

    def test_same_day_fresh_req_pnl_wins(self):
        trader, fake, _c = _fake_trader()
        trader._pnl_day = date(2026, 12, 16)
        trader._pnl = SimpleNamespace(dailyPnL=-123.25)
        fake.account_summary = {"RealizedPnL": 999.0}
        now = datetime(2026, 12, 16, 10, 0, tzinfo=CT)
        self.assertEqual(trader._daily_pnl(now), -123.25)
        self.assertEqual(fake.cancelled_pnl, [])

    def test_journal_never_supplies_pnl_when_ibkr_unavailable(self):
        # SSOT rule (2026-12-16 flatten audit): local journal math must
        # never stand in for IBKR P&L, even when the journal has today's
        # exits. No IBKR source -> None, full stop.
        trader, fake, contract = _fake_trader()
        base = datetime(2026, 12, 16, 9, 51, tzinfo=CT)
        trader._record_open_trade("IWM", "BUY", (2604.60, 2607.50, 2610.70, 2601.30), contract, base)
        trader._record_journal_exit("IWM", "STOP", 2600.90, 3, base + timedelta(minutes=12))
        trader._pnl = SimpleNamespace(dailyPnL=float("nan"))
        trader._pnl_day = date(2026, 12, 16)
        fake.account_summary = {}
        self.assertIsNone(trader._daily_pnl(base + timedelta(minutes=20)))
        acct = trader._account_pnl(base + timedelta(minutes=20))
        self.assertIsNone(acct["realized_pnl"])
        self.assertIsNone(acct["daily_pnl"])

    def test_account_values_win_over_stale_req_pnl_after_flatten(self):
        # The reported freeze: dashboard stuck at 161.52 while IBKR's
        # account values already moved (+$800 flatten). AccountValues
        # RealizedPnL is authoritative and wins over the lagging
        # reqPnL subscription object.
        trader, fake, _c = _fake_trader()
        trader._pnl = SimpleNamespace(dailyPnL=161.52, realizedPnL=161.52, unrealizedPnL=800.0)
        trader._pnl_day = date(2026, 12, 16)
        fake.account_summary = {
            "RealizedPnL": 961.52,
            "UnrealizedPnL": 0.0,
            "NetLiquidation": 50123.45,
        }
        now = datetime(2026, 12, 16, 11, 0, tzinfo=CT)
        acct = trader._account_pnl(now)
        self.assertEqual(acct["realized_pnl"], 961.52)
        self.assertEqual(acct["unrealized_pnl"], 0.0)
        self.assertEqual(acct["net_liquidation"], 50123.45)
        self.assertEqual(acct["daily_pnl"], 961.52)

    def test_snapshot_emits_split_ibkr_pnl_fields(self):
        trader, fake, _c = _fake_trader()
        trader._pnl = SimpleNamespace(dailyPnL=float("nan"))
        trader._pnl_day = date(2026, 12, 16)
        fake.account_summary = {
            "RealizedPnL": -40.0,
            "UnrealizedPnL": 15.5,
            "NetLiquidation": 49975.5,
        }
        snap = trader.snapshot()
        self.assertEqual(snap["realized_pnl"], -40.0)
        self.assertEqual(snap["unrealized_pnl"], 15.5)
        self.assertEqual(snap["net_liquidation"], 49975.5)
        self.assertEqual(snap["daily_pnl"], -24.5)

    def test_req_pnl_fields_used_when_account_values_missing(self):
        trader, fake, _c = _fake_trader()
        trader._pnl = SimpleNamespace(dailyPnL=-10.0, realizedPnL=-30.0, unrealizedPnL=20.0)
        trader._pnl_day = date(2026, 12, 16)
        fake.account_summary = {}
        now = datetime(2026, 12, 16, 10, 0, tzinfo=CT)
        acct = trader._account_pnl(now)
        self.assertEqual(acct["realized_pnl"], -30.0)
        self.assertEqual(acct["unrealized_pnl"], 20.0)
        self.assertEqual(acct["daily_pnl"], -10.0)
        self.assertIsNone(acct["net_liquidation"])


class DashboardDailyPnlTests(unittest.TestCase):
    def test_stale_runtime_state_pnl_cleared_by_dashboard(self):
        from web_dashboard import _visible_state

        state = {
            "timestamp": "2026-12-15 13:00:00 ET",
            "symbols": {},
            "recent_alerts": [],
            "active_alerts": [],
            "paper": {
                "daily_pnl": 161.52,
                "realized_pnl": 161.52,
                "unrealized_pnl": 10.0,
                "net_liquidation": 50000.0,
                "positions": [],
                "fills": [],
            },
        }
        out = _visible_state(dict(state, paper=dict(state["paper"])))
        # Stale-day snapshot: IBKR values unknown -> None, never frozen,
        # never a locally invented 0.0.
        self.assertIsNone(out["paper"]["daily_pnl"])
        self.assertIsNone(out["paper"]["realized_pnl"])
        self.assertIsNone(out["paper"]["unrealized_pnl"])
        self.assertIsNone(out["paper"]["net_liquidation"])

    def test_today_runtime_state_pnl_kept(self):
        from web_dashboard import _visible_state

        stamp = datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S ET")
        state = {
            "timestamp": stamp,
            "symbols": {},
            "recent_alerts": [],
            "active_alerts": [],
            "paper": {"daily_pnl": -42.5, "positions": [], "fills": []},
        }
        out = _visible_state(dict(state, paper=dict(state["paper"])))
        self.assertEqual(out["paper"]["daily_pnl"], -42.5)


class ReconcileTests(unittest.TestCase):
    def test_restart_recovers_tp1_hit_and_market_closes_missed_tp2(self):
        trader, fake, contract = _fake_trader()
        base = datetime(2026, 12, 16, 10, 42, tzinfo=CT)
        state = _submit_spy_long(trader, fake, contract, base)
        _fill_tp1(trader, fake, state, base)
        stop_order = state["stop_order"]

        # Restart loses in-memory state; the TP2 limit is orphaned/dead
        # while price has already blown past TP2 (6015 > 6012).
        trader._scaled_positions.clear()
        state["tp2_trade"].orderStatus.status = "Cancelled"
        fake.price_map["MES"] = 6015.0

        actions = trader._manage_scaled_exits(base + timedelta(minutes=10))
        joined = " | ".join(actions)
        self.assertIn("TP2", joined)
        self.assertIn("market", joined.lower())
        recovered = trader._scaled_positions["SPY"]
        self.assertTrue(recovered["tp1_done"])
        self.assertTrue(recovered["tp2_done"])
        self.assertTrue(recovered["trailing_active"])
        self.assertEqual(recovered["trailing_qty"], 1)
        # Fixed stop cancelled, runner TRAIL armed at 0.12% of entry.
        self.assertIn(stop_order, fake.cancelled)
        trail = recovered["trailing_order"]
        self.assertEqual(trail.orderType, "TRAIL")
        self.assertEqual(trail.totalQuantity, 1)
        self.assertEqual(trail.auxPrice, trailing_amount(6000.50, 0.12, 0.25))
        self.assertEqual(trail.trailStopPrice, 6000.50)
        # A market-close TP2 leg (SELL 1 at the TP2 limit) was placed and
        # the journal recorded TP1 then TP2.
        closes = [
            t.order for t in fake.trades
            if t.order is not state["tp2_trade"].order
            and t.order.action == "SELL" and t.order.totalQuantity == 1
            and abs(float(getattr(t.order, "lmtPrice", 0) or 0) - 6012.00) < 1e-9
        ]
        self.assertEqual(len(closes), 1)
        trade = trader._open_journal_trade("SPY")
        self.assertEqual([e["type"] for e in trade["exits"]], ["TP1", "TP2"])

    def test_restart_restores_missing_tp2_and_stop_when_tp2_not_crossed(self):
        trader, fake, contract = _fake_trader()
        base = datetime(2026, 12, 16, 11, 12, tzinfo=CT)
        state = _submit_spy_long(trader, fake, contract, base)
        trader._scaled_positions.clear()  # restart
        state["tp2_trade"].orderStatus.status = "Cancelled"
        state["stop_trade"].orderStatus.status = "Cancelled"
        fake.price_map["MES"] = 6008.0  # below TP2 6012: restore, don't close
        trades_before = len(fake.trades)

        actions = trader._manage_scaled_exits(base + timedelta(minutes=3))
        joined = " | ".join(actions)
        self.assertIn("restored TP2", joined)
        self.assertIn("restored STOP", joined)
        new_orders = [t.order for t in fake.trades[trades_before:]]
        self.assertEqual(len(new_orders), 2)
        tp2 = [o for o in new_orders if getattr(o, "lmtPrice", None) == 6012.00]
        stop = [o for o in new_orders if o.orderType == "STP"]
        self.assertEqual(len(tp2), 1)
        self.assertEqual(len(stop), 1)
        self.assertEqual(stop[0].totalQuantity, 3)
        self.assertFalse(trader._scaled_positions["SPY"]["trailing_active"])

    def test_existing_state_dead_tp2_market_closes_once_price_crosses(self):
        trader, fake, contract = _fake_trader()
        base = datetime(2026, 12, 16, 10, 42, tzinfo=CT)
        state = _submit_spy_long(trader, fake, contract, base)
        _fill_tp1(trader, fake, state, base)
        # No restart: state intact, but the TP2 order died at IBKR.
        state["tp2_trade"].orderStatus.status = "Cancelled"
        actions = trader._manage_scaled_exits(
            base + timedelta(minutes=10), price_hints={"SPY": 6015.0}
        )
        self.assertTrue(any("market" in a.lower() and "TP2" in a for a in actions))
        self.assertTrue(trader._scaled_positions["SPY"]["trailing_active"])


class ResizeFixedStopTests(unittest.TestCase):
    def test_resize_replaces_done_stop_with_fresh_order(self):
        # Live 2026-12-16: IBKR cancelled the STP sibling when TP1 filled;
        # re-placing the done order raised AssertionError in ib_insync.
        trader, fake, contract = _fake_trader()
        base = datetime(2026, 12, 16, 10, 42, tzinfo=CT)
        state = _submit_spy_long(trader, fake, contract, base)
        old_stop = state["stop_order"]
        state["stop_trade"].orderStatus.status = "Cancelled"  # done at IBKR
        trader._resize_fixed_stop("SPY", state, 2)
        fresh = state["stop_order"]
        self.assertIsNot(old_stop, fresh)
        self.assertEqual(fresh.orderType, "STP")
        self.assertEqual(fresh.totalQuantity, 2)
        self.assertEqual(fresh.auxPrice, 5994.00)
        self.assertTrue(trader._trade_working(state["stop_trade"]))

    def test_resize_modifies_working_stop_in_place(self):
        trader, fake, contract = _fake_trader()
        base = datetime(2026, 12, 16, 10, 42, tzinfo=CT)
        state = _submit_spy_long(trader, fake, contract, base)
        old_stop = state["stop_order"]
        trader._resize_fixed_stop("SPY", state, 2)
        self.assertIs(old_stop, state["stop_order"])
        self.assertEqual(old_stop.totalQuantity, 2)


class RunnerTrailTightenTests(unittest.TestCase):
    def test_profit_pct_and_tighten_thresholds(self):
        self.assertAlmostEqual(trade_profit_pct(6000.50, 6030.0, "BUY"), 0.4917, places=3)
        self.assertAlmostEqual(trade_profit_pct(6000.50, 6030.0, "SELL"), -0.4917, places=3)
        # +0.49% long profit: tightened 0.06. +0.24%: still base 0.12.
        self.assertEqual(effective_runner_trail_pct(6000.50, 6030.0, "BUY"), 0.06)
        self.assertEqual(effective_runner_trail_pct(6000.50, 6015.0, "BUY"), 0.12)
        # Exactly +0.40% does not exceed the threshold.
        self.assertEqual(effective_runner_trail_pct(10000.0, 10040.0, "BUY"), 0.12)
        self.assertEqual(effective_runner_trail_pct(10000.0, 10040.01, "BUY"), 0.06)
        # Short mirror: price 0.5% below entry tightens.
        self.assertEqual(effective_runner_trail_pct(6000.0, 5970.0, "SELL"), 0.06)
        self.assertEqual(effective_runner_trail_pct(6000.0, 6030.0, "SELL"), 0.12)

    def test_runner_trail_tightens_past_plus_040_percent(self):
        trader, fake, contract = _fake_trader()
        base = datetime(2026, 12, 16, 11, 12, tzinfo=CT)
        state = _submit_spy_long(trader, fake, contract, base)
        _fill_tp1(trader, fake, state, base)
        state["tp2_trade"].orderStatus.status = "Filled"
        state["tp2_trade"].orderStatus.filled = 1.0
        fake.positions_map["SPY"] = (1.0, 6000.50)
        trader._manage_scaled_exits(base + timedelta(minutes=4))
        self.assertTrue(state["trailing_active"])
        self.assertEqual(state["trailing_order"].auxPrice, 7.25)  # 0.12% of entry
        old_trail = state["trailing_order"]

        # Runner unrealized profit +0.49% from entry: tighten to 0.06%.
        actions = trader._manage_scaled_exits(
            base + timedelta(minutes=6), price_hints={"SPY": 6030.0}
        )
        self.assertTrue(any("tighten" in a.lower() for a in actions), actions)
        self.assertIn(old_trail, fake.cancelled)
        self.assertTrue(state["runner_trail_tightened"])
        trail = state["trailing_order"]
        self.assertIsNot(old_trail, trail)
        self.assertEqual(trail.auxPrice, trailing_amount(6000.50, 0.06, 0.25))
        self.assertEqual(trail.trailStopPrice, 6026.50)

        # A second cycle at the same price does not replace it again.
        trades_before = len(fake.trades)
        trader._manage_scaled_exits(
            base + timedelta(minutes=7), price_hints={"SPY": 6030.0}
        )
        self.assertEqual(len(fake.trades), trades_before)


class PostFlattenSyncTests(unittest.TestCase):
    def test_emergency_flatten_reconciles_positions_executions_and_pnl(self):
        trader, fake, contract = _fake_trader()
        base = datetime(2026, 12, 16, 11, 0, tzinfo=CT)
        fake.positions_map["QQQ"] = (2.0, 26086.0)
        fake.price_map["MNQ"] = 26100.0
        fake.account_summary = {
            "RealizedPnL": 961.52,
            "UnrealizedPnL": 0.0,
            "NetLiquidation": 50123.45,
        }
        # The flatten fill only becomes visible once positions are
        # re-requested from IBKR (the 2s retry), like a real fill lag.
        fake.clear_positions_on_req_positions = True
        with patch("trader.front_contract", return_value=contract):
            lines = trader.emergency_flatten(base)
        joined = " | ".join(lines)
        self.assertIn("flatten sent for QQQ", joined)
        self.assertIn("post-flatten sync", joined)
        self.assertIn("961.52", joined)  # refreshed IBKR realized PnL logged
        # Forced sync really queried IBKR across all client IDs and
        # refreshed the reqPnL subscription.
        self.assertGreaterEqual(fake.req_positions_calls, 1)
        self.assertGreaterEqual(fake.req_executions_calls, 1)
        filt = fake.req_executions_filters[0]
        # ExecutionFilter(clientId=0) = all clients, or None fallback.
        self.assertTrue(filt is None or getattr(filt, "clientId", 0) == 0)
        self.assertIn("DU1", fake.cancelled_pnl)
        # The 2-second retry wait happened before the successful sync.
        self.assertIn(2, fake.sleeps)
        snap = trader.snapshot()
        self.assertEqual(snap["realized_pnl"], 961.52)
        self.assertEqual(snap["positions"], [])

    def test_resubscribe_all_refreshes_pnl_positions_executions_account(self):
        trader, fake, _c = _fake_trader()
        fake.account_summary = {"RealizedPnL": 5.0, "UnrealizedPnL": 1.0}
        trader._resubscribe_all()
        self.assertGreaterEqual(fake.req_positions_calls, 1)
        self.assertGreaterEqual(fake.req_executions_calls, 1)
        self.assertIsNotNone(trader._pnl)
        acct = trader._account_pnl(datetime(2026, 12, 16, 10, 0, tzinfo=CT))
        self.assertEqual(acct["realized_pnl"], 5.0)

    def test_disconnect_handler_drops_stale_pnl_and_marks_dirty(self):
        trader, fake, _c = _fake_trader()
        trader._pnl = SimpleNamespace(dailyPnL=161.52)
        trader._handle_disconnect()
        self.assertFalse(trader.connected)
        self.assertIsNone(trader._pnl)


if __name__ == "__main__":
    unittest.main()
