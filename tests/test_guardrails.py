"""Deterministic risk checks. These do not open a broker connection."""

import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from ib_insync import LimitOrder

from config import ENABLE_AUTO_TRADE, FUTURE_TICK, MAX_DAILY_LOSS, MAX_SHARES_PER_TRADE, ORDER_REF, SYMBOLS
from trader import (
    PaperTrader,
    bracket_prices,
    front_contract,
    breakeven_price,
    confluence_ok,
    entry_offset_dollars,
    guardrail_decision,
    initial_stop_breached,
    intent_from_alert,
    order_qty_ok,
    loss_limit_breached,
    marketable_limit,
    next_trailing_stop,
    paper_account,
    protective_orders_failed,
    quote_from_cost,
    route_exchange,
    scaled_bracket_prices,
    signal_is_fresh,
    split_take_profit_quantities,
    stop_quantity_after_fills,
    trailing_amount,
    runner_remaining,
    trailing_allowed,
)

ET = ZoneInfo("America/New_York")


def _decision(**overrides):
    params = dict(
        symbol="SPY",
        side="BUY",
        quantity=MAX_SHARES_PER_TRADE,
        max_shares=MAX_SHARES_PER_TRADE,
        position_qty=0.0,
        pending_entries=0,
        max_positions=1,
        last_order_at=None,
        now=1_000.0,
        cooldown_seconds=300,
        daily_pnl=0.0,
        max_daily_loss=MAX_DAILY_LOSS,
        halted=False,
        fresh=True,
        score=4,
    )
    params.update(overrides)
    return guardrail_decision(**params)


class GuardrailTests(unittest.TestCase):
    def test_auto_trade_is_off_and_does_not_connect(self):
        self.assertFalse(ENABLE_AUTO_TRADE)
        trader = PaperTrader()
        bar = pd.Timestamp("2026-12-04 01:21:00+00:00")
        actions = trader.process(
            [
                {
                    "symbol": "SPY",
                    "direction": "LONG",
                    "reference_price": 700.0,
                    "bar_time": bar,
                }
            ],
            settings={"ENABLE_AUTO_TRADE": False},
        )
        self.assertEqual(actions, [])
        self.assertFalse(trader.connected)
        self.assertIsNone(trader.ib)

    def test_allows_a_clean_entry(self):
        allowed, reason = _decision()
        self.assertTrue(allowed)
        self.assertEqual(reason, "ok")

    def test_blocks_second_position_cooldown_and_loss(self):
        self.assertFalse(_decision(position_qty=10)[0])
        self.assertFalse(_decision(pending_entries=1)[0])
        self.assertFalse(_decision(last_order_at=800, now=1_000, cooldown_seconds=300)[0])
        self.assertTrue(_decision(last_order_at=800, now=1_200, cooldown_seconds=300)[0])
        self.assertFalse(_decision(daily_pnl=-MAX_DAILY_LOSS)[0])
        self.assertFalse(_decision(daily_pnl=-MAX_DAILY_LOSS - 1)[0])
        self.assertTrue(_decision(daily_pnl=-MAX_DAILY_LOSS + 1)[0])
        self.assertFalse(_decision(halted=True)[0])
        self.assertFalse(_decision(fresh=False)[0])
        self.assertFalse(_decision(quantity=MAX_SHARES_PER_TRADE + 1)[0])
        self.assertFalse(_decision(symbol="XYZ")[0])

    def test_flat_before_entry_blocks_runner_and_working_exits(self):
        # Even 1 remaining runner contract blocks a new entry on the symbol.
        self.assertFalse(_decision(position_qty=1.0)[0])
        allowed, reason = _decision(flat_block_reason="flat-before-entry: SPY position 1 still open")
        self.assertFalse(allowed)
        self.assertIn("flat-before-entry", reason)
        allowed, reason = _decision(flat_block_reason="flat-before-entry: QQQ 2 working order(s)")
        self.assertFalse(allowed)
        self.assertIn("flat-before-entry", reason)
        self.assertTrue(_decision(flat_block_reason=None)[0])

    def test_loss_limit_ignores_missing_pnl(self):
        self.assertFalse(loss_limit_breached(None, 500))
        self.assertFalse(loss_limit_breached(float("nan"), 500))
        self.assertTrue(loss_limit_breached(-500, 500))

    def test_bracket_geometry(self):
        # Default tick 0.01: 2-tick offset is $0.02, not the old flat $0.10.
        # Halved dollar defaults: TP $0.50, stop $0.25.
        buy = bracket_prices("BUY", 100)
        self.assertEqual(buy, (100.02, 100.50, 99.75))
        sell = bracket_prices("SELL", 100)
        self.assertEqual(sell, (99.98, 99.50, 100.25))
        # MES/MNQ tick 0.25: 2-tick offset is $0.50, which collides with the
        # halved $0.50 default TP, so default geometry is invalid there.
        # Explicit larger brackets keep verifying the tick offset itself.
        self.assertIsNone(bracket_prices("BUY", 100, tick=0.25))
        self.assertEqual(
            bracket_prices("BUY", 100, tick=0.25, stop_dollars=0.50, target_dollars=1.00),
            (100.50, 101.00, 99.50),
        )
        self.assertEqual(
            bracket_prices("SELL", 100, tick=0.25, stop_dollars=0.50, target_dollars=1.00),
            (99.50, 99.00, 100.50),
        )
        self.assertEqual(bracket_prices("BUY", 100, entry_offset=0.10), (100.10, 100.50, 99.75))
        self.assertIsNone(bracket_prices("BUY", 0))
        self.assertIsNone(bracket_prices("BUY", 100, entry_offset=2, target_dollars=1))
        self.assertEqual(marketable_limit("SELL", 100, 1), 99.0)

    def test_micro_contracts_and_tick_offset(self):
        self.assertEqual(SYMBOLS, {"SPY": "MES", "QQQ": "MNQ", "IWM": "M2K"})
        self.assertEqual(FUTURE_TICK, {"MES": 0.25, "MNQ": 0.25, "M2K": 0.10})
        self.assertEqual(MAX_SHARES_PER_TRADE, 3)
        self.assertEqual(entry_offset_dollars(0.25), 0.50)
        self.assertEqual(entry_offset_dollars(0.10), 0.20)
        self.assertEqual(entry_offset_dollars(0.25, ticks=2), 0.50)

    def test_confluence_gate_blocks_score_below_two(self):
        self.assertFalse(_decision(score=0)[0])
        self.assertFalse(_decision(score=1)[0])
        self.assertEqual(_decision(score=1)[1], "confluence score below 2")
        self.assertFalse(_decision(score=None)[0])
        self.assertTrue(_decision(score=2)[0])
        self.assertTrue(_decision(score=3)[0])
        self.assertTrue(_decision(score=4)[0])
        self.assertFalse(confluence_ok({"score": 1}))
        self.assertTrue(confluence_ok({"score": 2}))
        self.assertFalse(confluence_ok({}))
        self.assertFalse(confluence_ok({"score": None}))

    def test_scaled_bracket_and_trailing_helpers(self):
        # tp1 must be strictly above limit; use a larger target so geometry is valid.
        prices = scaled_bracket_prices("BUY", 6000, stop_dollars=6.0, target_dollars=12.0, tick=0.25)
        self.assertEqual(prices, (6000.50, 6006.00, 6012.00, 5994.00))
        sell = scaled_bracket_prices("SELL", 6000, stop_dollars=6.0, target_dollars=12.0, tick=0.25)
        self.assertEqual(sell, (5999.50, 5994.00, 5988.00, 6006.00))
        self.assertEqual(split_take_profit_quantities(3), (1, 1, 1))
        self.assertEqual(stop_quantity_after_fills(3, False, False), 3)
        self.assertEqual(stop_quantity_after_fills(3, True, False), 2)
        self.assertEqual(stop_quantity_after_fills(3, True, True), 1)
        self.assertEqual(breakeven_price(6000.50, 0.25), 6000.50)
        # Strict gate: trail only after BOTH TPs fill with a runner left.
        self.assertFalse(trailing_allowed(3, False, False))
        self.assertFalse(trailing_allowed(3, True, False))
        self.assertFalse(trailing_allowed(3, False, True))
        self.assertTrue(trailing_allowed(3, True, True))
        self.assertFalse(trailing_allowed(2, True, True))
        self.assertFalse(trailing_allowed(1, True, True))
        self.assertEqual(runner_remaining(3, True, True), 1)
        self.assertEqual(runner_remaining(3, True, False), 0)
        self.assertEqual(runner_remaining(4, True, True), 2)
        self.assertEqual(trailing_amount(6000, 0.10, 0.25), 6.00)
        self.assertEqual(trailing_amount(6000, 0.20, 0.25), 12.00)
        # Long trailing stop only ratchets up; short only down.
        self.assertEqual(next_trailing_stop("BUY", 6000.50, 6012.0, 6.0, 0.25), 6006.00)
        self.assertEqual(next_trailing_stop("BUY", 6006.00, 6006.0, 6.0, 0.25), 6006.00)
        self.assertEqual(next_trailing_stop("SELL", 6000.50, 5988.0, 6.0, 0.25), 5994.00)
        self.assertEqual(next_trailing_stop("SELL", 5994.00, 5994.0, 6.0, 0.25), 5994.00)

    def test_protective_child_rejection_flattens_only_after_a_fill(self):
        self.assertTrue(protective_orders_failed("Filled", 10, "Cancelled", "Submitted"))
        self.assertFalse(protective_orders_failed("Submitted", 0, "Submitted", "Submitted"))
        self.assertFalse(protective_orders_failed("Cancelled", 0, "Cancelled", "Cancelled"))

    def test_paper_account_refuses_live_port_and_live_ids(self):
        self.assertIsNone(paper_account(4001, ["U19126111"]))
        self.assertIsNone(paper_account(4002, ["U19126111"]))
        self.assertEqual(paper_account(4002, ["U1", "DU999"]), "DU999")

    def test_route_and_freshness(self):
        for moment in (
            datetime(2026, 12, 3, 23, 21, tzinfo=ET),
            datetime(2026, 12, 3, 3, 0, tzinfo=ET),
            datetime(2026, 12, 3, 4, 0, tzinfo=ET),
            datetime(2026, 12, 3, 10, 0, tzinfo=ET),
            datetime(2026, 12, 3, 20, 0, tzinfo=ET),
        ):
            self.assertEqual(route_exchange(moment), "CME")

        opened = pd.Timestamp("2026-12-04 04:21:00+00:00")
        self.assertTrue(signal_is_fresh(opened, 1, opened + pd.Timedelta(seconds=30), 180))
        self.assertFalse(signal_is_fresh(opened, 1, opened + pd.Timedelta(minutes=10), 180))
        self.assertIsNone(intent_from_alert({"symbol": "XYZ", "direction": "LONG"}))
        self.assertEqual(intent_from_alert({"symbol": "QQQ", "direction": "SHORT"}), ("QQQ", "SELL"))

    def test_futures_cost_is_shown_as_the_equity_label(self):
        self.assertEqual(quote_from_cost(300000, "50"), 6000)
        self.assertEqual(quote_from_cost(100.5, "1"), 100.5)
        self.assertEqual(quote_from_cost(100.5, ""), 100.5)

        class _Contract:
            def __init__(self, symbol, multiplier):
                self.symbol = symbol
                self.multiplier = multiplier

        class _Position:
            def __init__(self, symbol, qty, multiplier, cost):
                self.contract = _Contract(symbol, multiplier)
                self.position = qty
                self.account = "DU1"
                self.avgCost = cost

        class _IB:
            def positions(self):
                return [
                    _Position("MES", 2, "5", 30000),
                    _Position("MNQ", -1, "2", 40000),
                    _Position("M2K", 0, "5", 1400),
                ]

        trader = PaperTrader()
        trader.ib = _IB()
        trader.account = "DU1"
        self.assertEqual(
            trader._position_rows(),
            [
                {"symbol": "SPY", "qty": 2.0, "avg_cost": 6000.0},
                {"symbol": "QQQ", "qty": -1.0, "avg_cost": 20000.0},
            ],
        )
        self.assertEqual(trader._positions(), {"SPY": 2.0, "QQQ": -1.0})


class ScaledExitTests(unittest.TestCase):
    def _fake_trader(self):
        from unittest.mock import patch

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

        class _Pos:
            def __init__(self, qty):
                self.contract = _ContractObj()
                self.position = qty
                self.account = "DU1"
                self.avgCost = 30002.5

        class _FakeIB:
            def __init__(self):
                self.trades = []
                self.cancelled = []
                self._next = 1
                # Flat before the entry fills; tests raise this to simulate fills.
                self.qty = 0.0
                # Simulate the market entry filling at once so
                # _submit_bracket's fill poll succeeds and exits arm.
                # parent_avg_fill_price, when set, is reported as the
                # entry's avgFillPrice for fill-anchored exit tests.
                self.auto_fill_parent = True
                self.parent_avg_fill_price = None
                self._parent_filled_done = False

            def isConnected(self):
                return True

            def sleep(self, _s):
                return None

            def placeOrder(self, contract, order):
                if not getattr(order, "orderId", 0):
                    order.orderId = self._next
                    self._next += 1
                else:
                    self._next = max(self._next, int(order.orderId) + 1)
                # Re-placing the same order (stop resize) reuses its trade.
                for trade in self.trades:
                    if trade.order is order:
                        return trade
                trade = _Trade(contract, order)
                self.trades.append(trade)
                if self.auto_fill_parent and not self._parent_filled_done:
                    self._parent_filled_done = True
                    trade.orderStatus.status = "Filled"
                    trade.orderStatus.filled = float(order.totalQuantity or 0)
                    if self.parent_avg_fill_price is not None:
                        trade.orderStatus.avgFillPrice = float(self.parent_avg_fill_price)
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
                return [_Pos(self.qty)] if self.qty else []

        trader = PaperTrader()
        # Isolate the trade journal/cooldown files from the live session.
        trader._test_tmp = tempfile.TemporaryDirectory()
        trader._journal_path = Path(trader._test_tmp.name) / "trade_journal.json"
        trader._cooldown_path = Path(trader._test_tmp.name) / "cooldown_state.json"
        trader._trades = []
        trader._exit_cooldowns = {}
        fake = _FakeIB()
        trader.ib = fake
        trader.account = "DU1"
        trader._max_shares = 3
        trader._stop_pct = 0.12
        trader._target_pct = 0.24
        trader._trail_pct = 0.12
        contract = _ContractObj()
        return trader, fake, contract, patch

    def test_front_contract_pins_same_december_contract_as_data(self):
        class _C:
            def __init__(self, localSymbol, expiry):
                self.symbol = "MNQ"
                self.localSymbol = localSymbol
                self.lastTradeDateOrContractMonth = expiry

        class _Detail:
            def __init__(self, contract):
                self.contract = contract

        dec = _C("MNQZ6", "20261218")
        mar = _C("MNQH7", "20270319")

        class _IB:
            def reqContractDetails(self, contract):
                return [_Detail(mar), _Detail(dec)]

            def qualifyContracts(self, contract):
                return [contract]

        from unittest.mock import patch as _patch

        with _patch("data_fetcher._today_key", return_value="20261213"), \
                self.assertLogs("scanner.data", level="INFO") as logs:
            picked = front_contract(_IB(), "QQQ")
        self.assertIs(picked, dec)
        self.assertTrue(any("localSymbol=MNQZ6" in line for line in logs.output))
        self.assertIsNone(front_contract(_IB(), "XYZ"))
        # Inside the 4-day rollover buffer (Dec 14, expiry Dec 18) order
        # routing rolls to March exactly like the data feed does.
        with _patch("data_fetcher._today_key", return_value="20261214"), \
                self.assertLogs("scanner.data", level="INFO") as logs:
            picked = front_contract(_IB(), "QQQ")
        self.assertIs(picked, mar)
        self.assertTrue(any("localSymbol=MNQH7" in line for line in logs.output))

    def test_scaled_submit_tp1_tp2_then_runner_trail_and_flatten_cancels(self):
        trader, fake, contract, patch = self._fake_trader()
        now = datetime(2026, 12, 10, 10, 0, tzinfo=ET)
        with patch("trader.front_contract", return_value=contract), \
                self.assertLogs("scanner.trader", level="INFO") as logs:
            line = trader._submit_bracket("SPY", "BUY", (6000.50, 6006.00, 6012.00, 5994.00), now)
        self.assertTrue(any("localSymbol=MESZ6" in entry for entry in logs.output))
        fake.qty = 3.0  # entry filled
        self.assertEqual(trader._scaled_positions["SPY"]["local_symbol"], "MESZ6")
        self.assertIn("tp1=6006.0", line)
        self.assertIn("tp2=6012.0", line)
        orders = [t.order for t in fake.trades]
        self.assertEqual([o.totalQuantity for o in orders], [3, 1, 1, 3])
        self.assertEqual(orders[1].lmtPrice, 6006.00)
        self.assertEqual(orders[2].lmtPrice, 6012.00)
        self.assertEqual(orders[3].orderType, "STP")
        # Regression (2026-12-16 x3 TP1 sale): exits must be STANDALONE.
        # IBKR rewrites bracket children (parentId set) to the parent
        # quantity, so TP1 must not be attached to the entry parent, and
        # no OCA group may link the exits (a TP1 fill must never cancel
        # TP2 or the stop).
        for child in orders[1:]:
            self.assertIn(getattr(child, "parentId", 0), (0, None))
            self.assertEqual(getattr(child, "ocaGroup", ""), "")
            self.assertEqual(getattr(child, "ocaType", 0), 0)
        state = trader._scaled_positions["SPY"]
        self.assertEqual(state["runner_qty"], 1)

        # Before TP1 fills nothing tightens: no trailing order, fixed stop intact.
        actions = trader._manage_scaled_exits()
        self.assertEqual(actions, [])
        self.assertFalse(state["trailing_active"])
        self.assertIsNone(state["trailing_order"])
        self.assertNotIn(state["stop_order"], fake.cancelled)

        # TP1 fills alone: NO trail and no breakeven move. The initial fixed
        # stop stays (same price), only resized 3 -> 2 contracts.
        state["tp1_trade"].orderStatus.status = "Filled"
        state["tp1_trade"].orderStatus.filled = 1.0
        fake.qty = 2.0
        actions = trader._manage_scaled_exits()
        self.assertTrue(any("TP1 filled" in a and "no trail until TP2" in a for a in actions))
        self.assertNotIn(state["stop_order"], fake.cancelled)
        self.assertEqual(state["stop_order"].totalQuantity, 2)
        self.assertEqual(state["stop_order"].auxPrice, 5994.00)
        self.assertFalse(state["trailing_active"])
        self.assertIsNone(state["trailing_order"])
        self.assertEqual(state["stop_price"], 5994.00)

        # Direct activation after TP1 alone must also refuse (strict gate).
        refused = trader._activate_trailing("SPY", state, 2)
        self.assertTrue(any("trailing refused" in a for a in refused))
        self.assertIsNone(state["trailing_order"])

        # TP2 fills: BOTH TPs done with 1 runner left -> fixed stop cancelled,
        # TRAIL armed on the runner only (trailStopPrice = entry).
        state["tp2_trade"].orderStatus.status = "Filled"
        state["tp2_trade"].orderStatus.filled = 1.0
        fake.qty = 1.0
        actions = trader._manage_scaled_exits()
        self.assertTrue(any("TP2 filled" in a for a in actions))
        self.assertTrue(any("TP1+TP2 filled" in a and "runner trail" in a for a in actions))
        self.assertIn(state["stop_order"], fake.cancelled)
        trail = state["trailing_order"]
        self.assertIsNotNone(trail)
        self.assertEqual(trail.orderType, "TRAIL")
        self.assertEqual(trail.totalQuantity, 1)
        self.assertEqual(trail.trailStopPrice, 6000.50)
        # Trailing distance is TRAIL_PCT (0.12%) of entry, tick-rounded:
        # 6000.50 * 0.12% = 7.2006 -> $7.25 on a 0.25 tick.
        self.assertEqual(trail.auxPrice, 7.25)
        self.assertTrue(state["trailing_active"])
        self.assertEqual(state["trailing_qty"], 1)

        # Emergency flatten / kill-switch path cancels every remaining child.
        trader._cancel_our_orders()
        self.assertEqual(trader._scaled_positions, {})
        self.assertIn(trail, fake.cancelled)

    def test_trail_zero_holds_fixed_stop_for_runner(self):
        # TRAIL_PCT=0 disables the runner trail: after TP1+TP2 the fixed
        # stop is resized to the runner and never cancelled for a trail.
        trader, fake, contract, patch = self._fake_trader()
        trader._trail_pct = 0.0
        now = datetime(2026, 12, 10, 10, 0, tzinfo=ET)
        with patch("trader.front_contract", return_value=contract):
            trader._submit_bracket("SPY", "BUY", (6000.50, 6006.00, 6012.00, 5994.00), now)
        state = trader._scaled_positions["SPY"]
        self.assertEqual(state["trail_pct"], 0.0)
        state["tp1_trade"].orderStatus.status = "Filled"
        state["tp1_trade"].orderStatus.filled = 1.0
        state["tp2_trade"].orderStatus.status = "Filled"
        state["tp2_trade"].orderStatus.filled = 1.0
        fake.qty = 1.0
        actions = trader._manage_scaled_exits()
        self.assertTrue(any("trail disabled" in a for a in actions))
        self.assertFalse(state["trailing_active"])
        self.assertIsNone(state["trailing_order"])
        self.assertNotIn(state["stop_order"], fake.cancelled)
        self.assertEqual(state["stop_order"].totalQuantity, 1)
        self.assertEqual(state["stop_order"].auxPrice, 5994.00)
        self.assertFalse(
            any(getattr(t.order, "orderType", "") == "TRAIL" for t in fake.trades)
        )

    def test_market_entry_anchors_exits_off_avg_fill_price(self):
        # Entries are MARKET orders (no resting limit, no tick offset);
        # TP1/TP2/STOP anchor off the actual avgFillPrice, shifted by
        # (fill - prospective entry level) with distances preserved.
        trader, fake, contract, patch = self._fake_trader()
        fake.parent_avg_fill_price = 6002.00  # BUY filled 1.50 above 6000.50
        now = datetime(2026, 12, 10, 10, 0, tzinfo=ET)
        with patch("trader.front_contract", return_value=contract):
            line = trader._submit_bracket("SPY", "BUY", (6000.50, 6006.00, 6012.00, 5994.00), now)
        orders = [t.order for t in fake.trades]
        self.assertEqual([o.totalQuantity for o in orders], [3, 1, 1, 3])
        entry = orders[0]
        self.assertEqual(entry.orderType, "MKT")
        self.assertEqual(entry.action, "BUY")
        self.assertEqual(entry.totalQuantity, 3)
        # ib_insync stamps MarketOrder.lmtPrice with the DBL_MAX sentinel.
        self.assertGreater(abs(float(getattr(entry, "lmtPrice", 0) or 0)), 1e100)
        # Exits shifted +1.50 off the fill, quantities unchanged.
        self.assertEqual(orders[1].lmtPrice, 6007.50)
        self.assertEqual(orders[2].lmtPrice, 6013.50)
        self.assertEqual(orders[3].orderType, "STP")
        self.assertEqual(orders[3].auxPrice, 5995.50)
        for child in orders[1:]:
            self.assertIn(getattr(child, "parentId", 0), (0, None))
            self.assertEqual(getattr(child, "ocaGroup", ""), "")
        state = trader._scaled_positions["SPY"]
        self.assertEqual(state["entry_price"], 6002.00)
        self.assertEqual(state["reference_price"], 6002.00)
        self.assertEqual(state["tp1_price"], 6007.50)
        self.assertEqual(state["tp2_price"], 6013.50)
        self.assertEqual(state["stop_price"], 5995.50)
        self.assertEqual(state["stop_price_initial"], 5995.50)
        journal = trader._trades[-1]
        self.assertEqual(journal["entry_price"], 6002.00)
        self.assertEqual(journal["tp1"], 6007.50)
        self.assertEqual(journal["tp2"], 6013.50)
        self.assertEqual(journal["stop"], 5995.50)
        self.assertIn("@6002.0 MKT", line)
        self.assertIn("tp1=6007.5", line)
        self.assertIn("tp2=6013.5", line)
        self.assertIn("stop=5995.5", line)

        # SELL mirror: fill below the prospective level shifts exits down.
        trader, fake, contract, patch = self._fake_trader()
        fake.parent_avg_fill_price = 5999.00  # SELL filled 0.50 below 5999.50
        with patch("trader.front_contract", return_value=contract):
            line = trader._submit_bracket("SPY", "SELL", (5999.50, 5994.00, 5988.00, 6006.00), now)
        orders = [t.order for t in fake.trades]
        self.assertEqual(orders[0].orderType, "MKT")
        self.assertEqual(orders[0].action, "SELL")
        self.assertEqual([o.totalQuantity for o in orders], [3, 1, 1, 3])
        self.assertEqual(orders[1].lmtPrice, 5993.50)
        self.assertEqual(orders[2].lmtPrice, 5987.50)
        self.assertEqual(orders[3].auxPrice, 6005.50)
        state = trader._scaled_positions["SPY"]
        self.assertEqual(state["entry_price"], 5999.00)
        self.assertEqual(trader._trades[-1]["entry_price"], 5999.00)
        self.assertIn("@5999.0 MKT", line)

    def test_stale_entry_limit_cancelled_when_flat_via_reconcile(self):
        # A working entry LIMIT left by the old code (flat book, e.g.
        # after restart) must be cancelled by startup/per-cycle
        # reconciliation so it cannot fill later at a stale price.
        trader, fake, contract, patch = self._fake_trader()
        fake.auto_fill_parent = False
        now = datetime(2026, 12, 10, 10, 0, tzinfo=ET)
        stale = LimitOrder("SELL", 3, 5999.50)
        stale.orderRef = ORDER_REF
        stale_trade = fake.placeOrder(contract, stale)
        self.assertTrue(trader._trade_working(stale_trade))
        fake.qty = 0.0  # flat: no position behind the resting limit
        actions = trader._manage_scaled_exits(now)
        self.assertIn(stale, fake.cancelled)
        self.assertFalse(trader._trade_working(stale_trade))
        self.assertTrue(any("cancelled stale entry limit SPY SELL x3" in a for a in actions), actions)

    def test_stale_entry_limit_kept_when_position_open_or_not_ours(self):
        # While a position is open, working LMTs are TP exits: never
        # cancelled. While flat, orders without our ORDER_REF (manual/
        # TWS) are never cancelled blindly either.
        trader, fake, contract, patch = self._fake_trader()
        fake.auto_fill_parent = False
        stale = LimitOrder("SELL", 3, 5999.50)
        stale.orderRef = ORDER_REF
        fake.placeOrder(contract, stale)
        manual = LimitOrder("SELL", 1, 5990.00)
        manual.orderRef = ""
        fake.placeOrder(contract, manual)
        open_detail = {"SPY": (3.0, 6000.50, contract)}
        actions = trader._cancel_stale_entry_limits(open_detail, trader._working_trades_by_symbol())
        self.assertEqual(actions, [])
        self.assertEqual(fake.cancelled, [])
        # Flat: only the ORDER_REF entry limit is cancelled.
        actions = trader._cancel_stale_entry_limits({}, trader._working_trades_by_symbol())
        self.assertEqual(fake.cancelled, [stale])
        self.assertTrue(any("cancelled stale entry limit SPY" in a for a in actions), actions)

    def test_tp1_fill_leaves_two_contracts_and_tp2_working(self):
        # Regression for 2026-12-16: TP1 sold x3 @ TP1 price because IBKR
        # resized the bracket-attached TP1 child to the parent qty (3).
        # With standalone exits, a TP1 fill closes exactly 1 contract,
        # IBKR still shows qty 2, TP2 stays working, and the fixed stop
        # is resized 3 -> 2 (never cancelled, never trailed yet).
        trader, fake, contract, patch = self._fake_trader()
        now = datetime(2026, 12, 10, 10, 0, tzinfo=ET)
        with patch("trader.front_contract", return_value=contract):
            trader._submit_bracket("SPY", "BUY", (6000.50, 6006.00, 6012.00, 5994.00), now)
        fake.qty = 3.0
        state = trader._scaled_positions["SPY"]
        self.assertEqual(state["tp1_trade"].order.totalQuantity, 1)
        self.assertEqual(state["tp2_trade"].order.totalQuantity, 1)
        self.assertEqual(state["stop_order"].totalQuantity, 3)

        state["tp1_trade"].orderStatus.status = "Filled"
        state["tp1_trade"].orderStatus.filled = 1.0
        fake.qty = 2.0  # IBKR position after selling exactly 1 at TP1
        trader._manage_scaled_exits(now)
        self.assertEqual(trader._positions().get("SPY"), 2.0)
        # TP2 was NOT cancelled by the TP1 fill and is still working.
        self.assertNotIn(state["tp2_trade"].order, fake.cancelled)
        self.assertTrue(trader._trade_working(state["tp2_trade"]))
        self.assertEqual(state["tp2_trade"].order.totalQuantity, 1)
        # Stop resized to the 2 remaining contracts at the same price.
        self.assertEqual(state["stop_order"].totalQuantity, 2)
        self.assertEqual(state["stop_order"].auxPrice, 5994.00)
        self.assertFalse(state["trailing_active"])

    def test_unfilled_entry_defers_exits_until_fill_then_reconcile_arms(self):
        # A resting (unfilled) entry must not leave standalone exits
        # working against a flat book. Exits arm via reconciliation once
        # IBKR shows the position, sized TP1=1 / TP2=1 / STOP=held.
        trader, fake, contract, patch = self._fake_trader()
        fake.auto_fill_parent = False
        now = datetime(2026, 12, 10, 10, 0, tzinfo=ET)
        with patch("trader.front_contract", return_value=contract):
            trader._submit_bracket("SPY", "BUY", (6000.50, 6006.00, 6012.00, 5994.00), now)
        self.assertEqual(len(fake.trades), 1)  # entry only
        state = trader._scaled_positions["SPY"]
        self.assertIsNone(state["tp1_trade"])
        self.assertIsNone(state["tp2_trade"])
        self.assertIsNone(state["stop_trade"])

        # Partial fill (1 lot): reconcile arms TP1/TP2 x1 and STOP x1.
        fake.qty = 1.0
        trader._manage_scaled_exits(now)
        self.assertEqual(state["tp1_trade"].order.totalQuantity, 1)
        self.assertEqual(state["tp2_trade"].order.totalQuantity, 1)
        self.assertEqual(state["stop_order"].totalQuantity, 1)
        for key in ("tp1_trade", "tp2_trade", "stop_trade"):
            self.assertIn(getattr(state[key].order, "parentId", 0), (0, None))

        # Entry completes (3 lots at IBKR): the working stop grows to 3.
        fake.qty = 3.0
        trader._manage_scaled_exits(now)
        self.assertEqual(state["stop_order"].totalQuantity, 3)
        self.assertEqual(state["tp1_trade"].order.totalQuantity, 1)
        self.assertEqual(state["tp2_trade"].order.totalQuantity, 1)

    def test_no_phantom_active_position_when_ibkr_flat(self):
        # Internal scaled state thinks 2 remain after TP1, but IBKR
        # positions() is flat: the snapshot must show NO active position
        # (qty_open mirrors ib.positions(), never local remaining).
        trader, fake, contract, patch = self._fake_trader()
        trader.connected = True
        base = datetime(2026, 12, 10, 10, 0, tzinfo=ET)
        with patch("trader.front_contract", return_value=contract):
            trader._submit_bracket("SPY", "BUY", (6000.50, 6006.00, 6012.00, 5994.00), base)
        fake.qty = 3.0
        state = trader._scaled_positions["SPY"]
        state["tp1_trade"].orderStatus.status = "Filled"
        state["tp1_trade"].orderStatus.filled = 1.0
        fake.qty = 2.0
        trader._manage_scaled_exits(base)
        self.assertEqual(trader.snapshot()["active_positions"]["SPY"]["qty_open"], 2)
        # IBKR now flat (e.g. all 3 sold): no phantom card may remain.
        fake.qty = 0.0
        self.assertEqual(trader._position_rows(), [])
        self.assertNotIn("SPY", trader.snapshot()["active_positions"])

    def test_two_contract_entry_refused_by_strict_qty_guard(self):
        # Strict all-or-nothing: order_qty != 3 refuses the entry outright
        # (no orders, no bracket state), log error via the skip line.
        for bad_qty in (1, 2, 4):
            trader, fake, contract, patch = self._fake_trader()
            trader._max_shares = bad_qty
            trader._max_concurrent = 2  # the "2 Max" toggle must not matter
            now = datetime(2026, 12, 10, 10, 0, tzinfo=ET)
            with patch("trader.front_contract", return_value=contract):
                line = trader._submit_bracket("SPY", "BUY", (6000.50, 6006.00, 6012.00, 5994.00), now)
            self.assertIn("exactly 3 contracts", line)
            self.assertEqual(fake.trades, [])
            self.assertNotIn("SPY", trader._scaled_positions)
            self.assertFalse(order_qty_ok(bad_qty))
        self.assertTrue(order_qty_ok(3))
        # Guardrail layer agrees, even when quantity == max_shares.
        allowed, reason = guardrail_decision(
            symbol="SPY", side="BUY", quantity=2, max_shares=2, position_qty=0.0,
            pending_entries=0, max_positions=1, last_order_at=None, now=1_000.0,
            cooldown_seconds=300, daily_pnl=0.0, max_daily_loss=MAX_DAILY_LOSS,
            halted=False, fresh=True, score=4,
        )
        self.assertFalse(allowed)
        self.assertIn("exactly 3", reason)

    def test_strict_three_contract_entry_when_concurrent_toggled_to_two_max(self):
        # Regression for the IWM 1-contract entry report: with concurrent
        # toggled to 2 Max, a tampered order_qty=1 is refused by both
        # _consider and _submit_bracket; nothing is submitted.
        trader, fake, contract, patch = self._fake_trader()
        trader._max_shares = 1
        trader._max_concurrent = 2
        base = datetime(2026, 12, 10, 10, 0, tzinfo=ET)  # 09:00 CT, in RTH
        line = trader._consider("IWM", "BUY", self._fresh_alert(base, symbol="IWM"), base, 0.0)
        self.assertIn("exactly 3", line)
        self.assertEqual(fake.trades, [])
        with patch("trader.front_contract", return_value=contract):
            line = trader._submit_bracket("IWM", "BUY", (2400.0, 2406.00, 2412.00, 2388.00), base)
        self.assertIn("exactly 3", line)
        self.assertEqual(fake.trades, [])

    def test_initial_stop_breach_helper_boundaries(self):
        self.assertTrue(initial_stop_breached("BUY", 5994.0, 5994.0))   # equality breaches
        self.assertTrue(initial_stop_breached("BUY", 5990.0, 5994.0))
        self.assertFalse(initial_stop_breached("BUY", 5994.25, 5994.0))
        self.assertTrue(initial_stop_breached("SELL", 6006.0, 6006.0))  # equality breaches
        self.assertTrue(initial_stop_breached("SELL", 6010.0, 6006.0))
        self.assertFalse(initial_stop_breached("SELL", 6005.75, 6006.0))
        self.assertFalse(initial_stop_breached("BUY", None, 5994.0))
        self.assertFalse(initial_stop_breached("BUY", 5990.0, None))
        self.assertFalse(initial_stop_breached("BUY", 5990.0, 0))

    def test_watchdog_flattens_remaining_one_contract_after_tp1_stop_breach(self):
        # Task scenario (QQQ/MNQH7): TP1 filled, 2 remain; the working
        # stop then closes only 1 of 2 and price is at/past the initial
        # stop with 1 contract still held. The hard watchdog must cancel
        # every working order for the symbol and market-flatten that
        # last contract — never leave it naked past the initial stop.
        trader, fake, contract, patch = self._fake_trader()
        now = datetime(2026, 12, 10, 10, 0, tzinfo=ET)
        with patch("trader.front_contract", return_value=contract):
            trader._submit_bracket("SPY", "BUY", (6000.50, 6006.00, 6012.00, 5994.00), now)
        fake.qty = 3.0
        state = trader._scaled_positions["SPY"]
        self.assertEqual(state["stop_price_initial"], 5994.00)
        # TP1 fills: stop resized 3 -> 2, TP2 still working.
        state["tp1_trade"].orderStatus.status = "Filled"
        state["tp1_trade"].orderStatus.filled = 1.0
        fake.qty = 2.0
        trader._manage_scaled_exits(now)
        self.assertEqual(state["stop_order"].totalQuantity, 2)
        # Bug state: that stop closes only 1 of the 2; 1 remains held.
        state["stop_trade"].orderStatus.status = "Filled"
        state["stop_trade"].orderStatus.filled = 1.0
        fake.qty = 1.0
        trades_before = len(fake.trades)
        # Price exactly AT the initial stop breaches (LONG: <=).
        actions = trader._manage_scaled_exits(now, price_hints={"SPY": 5994.0})
        self.assertTrue(any("hard initial-stop watchdog SPY" in a for a in actions), actions)
        self.assertTrue(any("market-flattened x1" in a for a in actions), actions)
        # TP2 (the only still-working order) was cancelled by the watchdog.
        self.assertIn(state["tp2_trade"].order, fake.cancelled)
        # Exactly one new order: a MARKET SELL x1 flatten of the remainder.
        new_orders = [t.order for t in fake.trades[trades_before:]]
        self.assertEqual(len(new_orders), 1)
        self.assertEqual(new_orders[0].orderType, "MKT")
        self.assertEqual(new_orders[0].action, "SELL")
        self.assertEqual(new_orders[0].totalQuantity, 1)
        # Bracket state dropped and the journal trade closed (TP1 + STOP).
        self.assertNotIn("SPY", trader._scaled_positions)
        journal = trader._trades[-1]
        self.assertEqual(journal["status"], "CLOSED")
        self.assertEqual({item["type"] for item in journal["exits"]}, {"TP1", "STOP"})

    def test_watchdog_no_action_above_stop_or_when_flat(self):
        trader, fake, contract, patch = self._fake_trader()
        now = datetime(2026, 12, 10, 10, 0, tzinfo=ET)
        with patch("trader.front_contract", return_value=contract):
            trader._submit_bracket("SPY", "SELL", (5999.50, 5994.00, 5988.00, 6006.00), now)
        fake.qty = -3.0
        state = trader._scaled_positions["SPY"]
        trades_before = len(fake.trades)
        # SHORT: price below the 6006 initial stop -> no breach.
        actions = trader._manage_scaled_exits(now, price_hints={"SPY": 6005.75})
        self.assertFalse(any("watchdog" in a for a in actions), actions)
        self.assertEqual(len(fake.trades), trades_before)
        # SHORT at/above the initial stop -> watchdog buys back all 3.
        actions = trader._manage_scaled_exits(now, price_hints={"SPY": 6006.0})
        self.assertTrue(any("hard initial-stop watchdog SPY" in a and "x3" in a for a in actions), actions)
        flat_order = fake.trades[-1].order
        self.assertEqual((flat_order.orderType, flat_order.action, flat_order.totalQuantity), ("MKT", "BUY", 3))
        self.assertNotIn("SPY", trader._scaled_positions)

    def test_place_qualifies_position_contract_missing_exchange(self):
        # Regression (Error 321 "Missing order exchange", 2026-12-16):
        # contracts from ib.positions() carry exchange="" and IBKR
        # rejects orders on them instantly (watchdog flattens and
        # restored stops never filled). _place must qualify first and
        # fall back to the CME exchange for futures roots.
        from ib_insync import MarketOrder

        trader, fake, contract, patch = self._fake_trader()
        self.assertEqual(getattr(contract, "exchange", ""), "")

        class _Qualified:
            symbol = "MES"
            localSymbol = "MESH7"
            exchange = "CME"
            multiplier = "5"

        qualified = _Qualified()
        fake.qualifyContracts = lambda c: [qualified]
        trader._place(contract, MarketOrder("SELL", 1))
        self.assertIs(fake.trades[-1].contract, qualified)

        # No qualifyContracts available: CME fallback sets the exchange.
        trader2, fake2, contract2, _patch2 = self._fake_trader()
        trader2._place(contract2, MarketOrder("SELL", 1))
        self.assertEqual(fake2.trades[-1].contract.exchange, "CME")

    def test_stop_quantity_matches_live_position_three_then_two(self):
        # Working STP totalQuantity ALWAYS equals abs(live IBKR qty):
        # x3 on entry, x2 after TP1 — corrected from live qty even when
        # local done-flags misreport progress.
        trader, fake, contract, patch = self._fake_trader()
        now = datetime(2026, 12, 10, 10, 0, tzinfo=ET)
        with patch("trader.front_contract", return_value=contract):
            trader._submit_bracket("SPY", "BUY", (6000.50, 6006.00, 6012.00, 5994.00), now)
        fake.qty = 3.0
        state = trader._scaled_positions["SPY"]
        stop_trade = state["stop_trade"]
        self.assertEqual(state["stop_order"].totalQuantity, 3)
        self.assertEqual(stop_trade.order.totalQuantity, 3)
        # TP1 fills at IBKR (live qty 3 -> 2) but local flags lag wrong
        # (tp2_done spuriously True would size the stop to 1 by flags).
        state["tp1_trade"].orderStatus.status = "Filled"
        state["tp1_trade"].orderStatus.filled = 1.0
        fake.qty = 2.0
        state["tp2_done"] = True
        trader._manage_scaled_exits(now)
        self.assertEqual(stop_trade.order.totalQuantity, 2)
        self.assertEqual(state["stop_order"].totalQuantity, 2)
        self.assertEqual(state["stop_order"].auxPrice, 5994.00)
        self.assertTrue(trader._trade_working(stop_trade))

    # --- Strict flat-before-reentry lock ---

    def _fresh_alert(self, moment, symbol="SPY", direction="LONG", reference=6000.0):
        return {
            "symbol": symbol,
            "direction": direction,
            "score": 3,
            "reference_price": reference,
            "bar_time": pd.Timestamp(moment - pd.Timedelta(seconds=20)),
        }

    def test_runner_blocks_reentry_until_flat_and_cooldown_expires(self):
        from datetime import timedelta

        trader, fake, contract, patch = self._fake_trader()
        trader._max_concurrent = 1
        base = datetime(2026, 12, 10, 10, 0, tzinfo=ET)  # 09:00 CT, inside RTH window
        with patch("trader.front_contract", return_value=contract):
            trader._submit_bracket("SPY", "BUY", (6000.50, 6006.00, 6012.00, 5994.00), base)
        fake.qty = 3.0
        state = trader._scaled_positions["SPY"]
        state["parent_trade"].orderStatus.status = "Filled"
        state["parent_trade"].orderStatus.filled = 3.0

        # TP1 fills: 2 contracts remain. No cooldown may start yet, and a
        # fresh same-symbol signal is blocked by the flat-before-entry lock.
        state["tp1_trade"].orderStatus.status = "Filled"
        state["tp1_trade"].orderStatus.filled = 1.0
        fake.qty = 2.0
        trader._manage_scaled_exits(base + timedelta(minutes=2))
        self.assertFalse(trader.is_in_cooldown("SPY", base + timedelta(minutes=2)))
        trades_before = len(fake.trades)
        line = trader._consider("SPY", "BUY", self._fresh_alert(base + timedelta(minutes=2)), base + timedelta(minutes=2), 0.0)
        self.assertIn("flat-before-entry", line)
        self.assertEqual(len(fake.trades), trades_before)

        # TP2 fills: 1 runner remains under the trailing stop. Still no
        # cooldown, still no re-entry on SPY -- and globally (max concurrent
        # 1) a QQQ signal is blocked too while the runner is open.
        state["tp2_trade"].orderStatus.status = "Filled"
        state["tp2_trade"].orderStatus.filled = 1.0
        fake.qty = 1.0
        trader._manage_scaled_exits(base + timedelta(minutes=4))
        self.assertTrue(state["trailing_active"])
        self.assertFalse(trader.is_in_cooldown("SPY", base + timedelta(minutes=4)))
        line = trader._consider("SPY", "BUY", self._fresh_alert(base + timedelta(minutes=4)), base + timedelta(minutes=4), 0.0)
        self.assertIn("flat-before-entry", line)
        line = trader._consider(
            "QQQ", "SELL",
            self._fresh_alert(base + timedelta(minutes=4), symbol="QQQ", direction="SHORT", reference=20000.0),
            base + timedelta(minutes=4), 0.0,
        )
        self.assertIn("flat-before-entry", line)
        self.assertEqual(len(fake.trades), trades_before + 1)  # only the TRAIL was placed

        # Runner exits flat: ONLY NOW does the post-exit cooldown start
        # (net win here -> 5 minutes). Re-entry is blocked during it, then
        # permitted once it expires and the book is flat with no working orders.
        trail = state["trailing_trade"]
        trail.orderStatus.status = "Filled"
        trail.orderStatus.filled = 1.0
        fake.qty = 0.0
        exit_at = base + timedelta(minutes=6)
        trader._manage_scaled_exits(exit_at)
        self.assertEqual(trader.cooldown_kind("SPY"), "win")
        self.assertTrue(trader.is_in_cooldown("SPY", exit_at + timedelta(minutes=4)))
        line = trader._consider("SPY", "BUY", self._fresh_alert(exit_at + timedelta(minutes=4)), exit_at + timedelta(minutes=4), 0.0)
        self.assertIn("cooldown active after win", line)
        with patch("trader.front_contract", return_value=contract):
            line = trader._consider("SPY", "BUY", self._fresh_alert(exit_at + timedelta(minutes=6)), exit_at + timedelta(minutes=6), 0.0)
        self.assertTrue(line.startswith("submitted BUY SPY"), line)

    def test_working_exit_orders_block_entry_when_flat(self):
        # After a restart the in-memory bracket is gone, but live IBKR still
        # shows working TP/stop orders: entry must stay blocked (fail strict
        # on live state, not just internal state).
        trader, fake, contract, patch = self._fake_trader()
        base = datetime(2026, 12, 10, 10, 0, tzinfo=ET)
        with patch("trader.front_contract", return_value=contract):
            trader._submit_bracket("SPY", "BUY", (6000.50, 6006.00, 6012.00, 5994.00), base)
        trader._scaled_positions.clear()  # simulate restart losing local state
        fake.qty = 0.0  # position flat, child exit orders still working
        trades_before = len(fake.trades)
        line = trader._consider("SPY", "BUY", self._fresh_alert(base), base, 0.0)
        self.assertIn("flat-before-entry", line)
        self.assertEqual(len(fake.trades), trades_before)

    def test_submit_bracket_itself_refuses_when_runner_open(self):
        # Defense in depth: even a direct _submit_bracket call (bypassing
        # _consider/guardrail_decision) must refuse while a runner is open.
        from datetime import timedelta

        trader, fake, contract, patch = self._fake_trader()
        base = datetime(2026, 12, 10, 10, 0, tzinfo=ET)
        with patch("trader.front_contract", return_value=contract):
            trader._submit_bracket("SPY", "BUY", (6000.50, 6006.00, 6012.00, 5994.00), base)
        fake.qty = 1.0  # 1 runner contract remains
        trades_before = len(fake.trades)
        with patch("trader.front_contract", return_value=contract):
            line = trader._submit_bracket("SPY", "BUY", (6000.50, 6006.00, 6012.00, 5994.00), base + timedelta(minutes=1))
        self.assertIn("flat-before-entry", line)
        self.assertEqual(len(fake.trades), trades_before)

    def test_unverifiable_live_state_fails_closed(self):
        # If IBKR positions cannot be read, the entry is blocked rather
        # than waved through on internal state alone.
        trader, fake, contract, patch = self._fake_trader()
        base = datetime(2026, 12, 10, 10, 0, tzinfo=ET)

        def _boom():
            raise RuntimeError("gateway hiccup")

        fake.positions = _boom
        line = trader._consider("SPY", "BUY", self._fresh_alert(base), base, 0.0)
        self.assertIn("flat-before-entry: live IBKR state unverified", line)
        self.assertEqual(fake.trades, [])

    def test_max_concurrent_two_allows_other_symbol_while_runner_open(self):
        # The global leg of the lock only applies at max_concurrent == 1;
        # with a cap of 2 a runner on SPY blocks SPY but not QQQ.
        from datetime import timedelta

        trader, fake, contract, patch = self._fake_trader()
        trader._max_concurrent = 2
        base = datetime(2026, 12, 10, 10, 0, tzinfo=ET)
        with patch("trader.front_contract", return_value=contract):
            trader._submit_bracket("SPY", "BUY", (6000.50, 6006.00, 6012.00, 5994.00), base)
        fake.qty = 1.0  # runner remains after TP1+TP2
        state = trader._scaled_positions["SPY"]
        state["parent_trade"].orderStatus.status = "Filled"
        state["parent_trade"].orderStatus.filled = 3.0
        state["tp1_trade"].orderStatus.status = "Filled"
        state["tp1_trade"].orderStatus.filled = 1.0
        state["tp2_trade"].orderStatus.status = "Filled"
        state["tp2_trade"].orderStatus.filled = 1.0
        trader._manage_scaled_exits(base + timedelta(minutes=4))
        self.assertTrue(state["trailing_active"])
        with patch("trader.front_contract", return_value=contract):
            line = trader._consider(
                "QQQ", "SELL",
                self._fresh_alert(base + timedelta(minutes=4), symbol="QQQ", direction="SHORT", reference=20000.0),
                base + timedelta(minutes=4), 0.0,
            )
        self.assertTrue(line.startswith("submitted SELL QQQ"), line)

    def test_per_symbol_lock_at_default_three_allows_other_index(self):
        # Default is 1-per-index (3 max): a SPY runner blocks only SPY
        # re-entry; QQQ may take its own independent setup. (Global lock
        # behaviour at max_concurrent == 1 is covered above.)
        from datetime import timedelta

        trader, fake, contract, patch = self._fake_trader()
        self.assertEqual(PaperTrader()._max_concurrent, 3)
        trader._max_concurrent = 3
        base = datetime(2026, 12, 10, 10, 0, tzinfo=ET)
        with patch("trader.front_contract", return_value=contract):
            trader._submit_bracket("SPY", "BUY", (6000.50, 6006.00, 6012.00, 5994.00), base)
        fake.qty = 2.0  # TP1 filled on SPY, 2 contracts remain
        state = trader._scaled_positions["SPY"]
        state["parent_trade"].orderStatus.status = "Filled"
        state["parent_trade"].orderStatus.filled = 3.0
        state["tp1_trade"].orderStatus.status = "Filled"
        state["tp1_trade"].orderStatus.filled = 1.0
        trader._manage_scaled_exits(base + timedelta(minutes=2))
        self.assertTrue(state["tp1_done"])
        # Same symbol: still blocked by the flat-before-reentry lock.
        line = trader._consider("SPY", "BUY", self._fresh_alert(base + timedelta(minutes=2)), base + timedelta(minutes=2), 0.0)
        self.assertIn("flat-before-entry", line)
        # Other symbol: allowed independent entry.
        with patch("trader.front_contract", return_value=contract):
            line = trader._consider(
                "QQQ", "SELL",
                self._fresh_alert(base + timedelta(minutes=2), symbol="QQQ", direction="SHORT", reference=20000.0),
                base + timedelta(minutes=2), 0.0,
            )
        self.assertTrue(line.startswith("submitted SELL QQQ"), line)

    def test_process_basket_rank_per_side_and_open_position_blocks_same_side(self):
        # Two-pass basket arbitrator: same-direction candidates collapse
        # to the highest-scored one (cap 1/side), the opposite direction
        # ranks independently, and a position already open in a direction
        # consumes that direction's only slot on later cycles.
        from settings_store import coerce_settings

        trader, fake, contract, patch = self._fake_trader()
        trader.connected = True
        base = datetime(2026, 12, 10, 10, 0, tzinfo=ET)  # 09:00 CT, in RTH window
        settings = coerce_settings({"ENABLE_AUTO_TRADE": True, "MAX_CONCURRENT_POSITIONS": 3})

        def _alert(symbol, direction, reference, score):
            return {
                "symbol": symbol, "direction": direction, "score": score,
                "reference_price": reference,
                "bar_time": pd.Timestamp(base - pd.Timedelta(seconds=20)),
            }

        cycle1 = [
            _alert("QQQ", "SHORT", 20000.0, 3),
            _alert("SPY", "LONG", 6000.0, 4),
            _alert("IWM", "LONG", 2400.0, 2),
        ]
        with patch("trader.front_contract", return_value=contract):
            actions = trader.process(cycle1, now=base, settings=settings)
        submitted = [a for a in actions if a.startswith("submitted")]
        # LONG winner SPY (confluence 4 > IWM 2 at equal weakest extremity)
        # and SHORT winner QQQ both submit; IWM is basket-skipped.
        self.assertEqual(len(submitted), 2, actions)
        self.assertIn("SPY", trader._scaled_positions)
        self.assertIn("QQQ", trader._scaled_positions)
        self.assertNotIn("IWM", trader._scaled_positions)
        basket_skips = [a for a in actions if "SKIP_BASKET_RANK" in a]
        self.assertEqual(len(basket_skips), 1, actions)
        self.assertIn("IWM", basket_skips[0])
        self.assertIn("vs SPY", basket_skips[0])
        fake.qty = 3.0  # SPY LONG still open at IBKR

        later = base + pd.Timedelta(minutes=1)
        later = later.to_pydatetime() if hasattr(later, "to_pydatetime") else later
        cycle2 = [_alert("IWM", "LONG", 2400.0, 2)]
        for item in cycle2:
            item["bar_time"] = pd.Timestamp(later - pd.Timedelta(seconds=20))
        with patch("trader.front_contract", return_value=contract):
            actions = trader.process(cycle2, now=later, settings=settings)
        submitted = [a for a in actions if a.startswith("submitted")]
        self.assertEqual(submitted, [], actions)
        basket_skips = [a for a in actions if "SKIP_BASKET_RANK" in a]
        self.assertEqual(len(basket_skips), 1, actions)
        self.assertIn("IWM", basket_skips[0])
        self.assertIn("open LONG=1", basket_skips[0])
        self.assertNotIn("IWM", trader._scaled_positions)

    def test_process_simultaneous_same_side_only_top_ranked_executes(self):
        # MES+MNQ+M2K all LONG on one cycle: only the highest normalized
        # setup score submits (QQQ wins on 9-EMA stretch despite SPY's
        # deeper RSI extremity); SPY/IWM log SKIP_BASKET_RANK vs QQQ.
        from settings_store import coerce_settings

        trader, fake, contract, patch = self._fake_trader()
        trader.connected = True
        base = datetime(2026, 12, 10, 10, 0, tzinfo=ET)  # 09:00 CT, in RTH window
        settings = coerce_settings(
            {
                "ENABLE_AUTO_TRADE": True,
                "MAX_CONCURRENT_POSITIONS": 3,
                "MAX_CONCURRENT_SAME_SIDE": 1,
            }
        )

        def _alert(symbol, reference, ema9, avg_range, rsi_min):
            return {
                "symbol": symbol, "direction": "LONG", "score": 3,
                "reference_price": reference, "ema9_1m": ema9, "avg_range_1m": avg_range,
                "rsi": {1: rsi_min, 3: rsi_min + 2.0, 5: rsi_min + 4.0},
                "bar_time": pd.Timestamp(base - pd.Timedelta(seconds=20)),
            }

        cycle = [
            _alert("SPY", 6000.0, 5998.0, 2.0, 20.0),  # ext 10, stretch 1.0 -> 12.00
            _alert("QQQ", 20000.0, 19970.0, 10.0, 22.0),  # ext 8, stretch 3.0 -> 14.00
            _alert("IWM", 2400.0, 2399.0, 2.0, 26.0),  # ext 4, stretch 0.5 -> 5.00
        ]
        with patch("trader.front_contract", return_value=contract):
            actions = trader.process(cycle, now=base, settings=settings)
        submitted = [a for a in actions if a.startswith("submitted")]
        self.assertEqual(len(submitted), 1, actions)
        self.assertIn("QQQ", submitted[0])
        self.assertEqual(set(trader._scaled_positions), {"QQQ"})
        market_entries = [t.order for t in fake.trades if t.order.orderType == "MKT"]
        self.assertEqual(len(market_entries), 1)
        basket_skips = [a for a in actions if "SKIP_BASKET_RANK" in a]
        self.assertEqual(len(basket_skips), 2, actions)
        self.assertTrue(
            any("SPY" in a and "score=12.00 vs QQQ score=14.00" in a for a in basket_skips),
            basket_skips,
        )
        self.assertTrue(
            any("IWM" in a and "score=5.00 vs QQQ score=14.00" in a for a in basket_skips),
            basket_skips,
        )

    def test_snapshot_active_positions_after_tp1(self):
        from datetime import timedelta

        trader, fake, contract, patch = self._fake_trader()
        trader.connected = True
        base = datetime(2026, 12, 10, 10, 0, tzinfo=ET)
        with patch("trader.front_contract", return_value=contract):
            trader._submit_bracket("SPY", "BUY", (6000.50, 6006.00, 6012.00, 5994.00), base)
        fake.qty = 3.0
        state = trader._scaled_positions["SPY"]
        state["parent_trade"].orderStatus.status = "Filled"
        state["parent_trade"].orderStatus.filled = 3.0
        snap = trader.snapshot()
        row = snap["active_positions"]["SPY"]
        self.assertEqual(row["side"], "LONG")
        self.assertEqual(row["qty_open"], 3)
        self.assertEqual(row["entry_price"], 6000.50)
        self.assertEqual(row["stage"], "INITIAL")
        self.assertEqual(row["tp1"], 6006.00)
        self.assertEqual(row["tp2"], 6012.00)
        self.assertEqual(row["stop_price"], 5994.00)
        state["tp1_trade"].orderStatus.status = "Filled"
        state["tp1_trade"].orderStatus.filled = 1.0
        fake.qty = 2.0
        trader._manage_scaled_exits(base + timedelta(minutes=2))
        row = trader.snapshot()["active_positions"]["SPY"]
        self.assertEqual(row["qty_open"], 2)
        self.assertEqual(row["stage"], "TP1 HIT")

    def test_cooldown_deferred_until_live_position_zero(self):
        # Journal says the trade closed, but IBKR still shows the runner:
        # the cooldown must not start until the live position reaches 0.
        from datetime import timedelta

        trader, fake, contract, _patch = self._fake_trader()
        base = datetime(2026, 12, 10, 10, 0, tzinfo=ET)
        trader._record_open_trade("SPY", "BUY", (6000.50, 6006.00, 6012.00, 5994.00), contract, base)
        trader._record_journal_exit("SPY", "TP1", 6006.00, 1, base + timedelta(minutes=2))
        closed = trader._record_journal_exit("SPY", "STOP", 5994.00, 2, base + timedelta(minutes=4))
        self.assertIsNotNone(closed)
        fake.qty = 1.0  # runner still open at IBKR despite journal close
        trader._finish_journal_trade("SPY", base + timedelta(minutes=4))
        self.assertIsNone(trader.cooldown_kind("SPY"))
        self.assertFalse(trader._trades[-1].get("_cooldown_recorded"))
        fake.qty = 0.0
        trader._finish_journal_trade("SPY", base + timedelta(minutes=5))
        self.assertEqual(trader.cooldown_kind("SPY"), "loss")
        self.assertTrue(trader._trades[-1].get("_cooldown_recorded"))


if __name__ == "__main__":
    unittest.main()
