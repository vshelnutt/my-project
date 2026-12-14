"""Deterministic risk checks. These do not open a broker connection."""

import unittest
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from config import ENABLE_AUTO_TRADE, MAX_DAILY_LOSS, MAX_SHARES_PER_TRADE
from trader import (
    PaperTrader,
    bracket_prices,
    guardrail_decision,
    intent_from_alert,
    loss_limit_breached,
    marketable_limit,
    paper_account,
    protective_orders_failed,
    quote_from_cost,
    route_exchange,
    signal_is_fresh,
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

    def test_loss_limit_ignores_missing_pnl(self):
        self.assertFalse(loss_limit_breached(None, 500))
        self.assertFalse(loss_limit_breached(float("nan"), 500))
        self.assertTrue(loss_limit_breached(-500, 500))

    def test_bracket_geometry(self):
        buy = bracket_prices("BUY", 100)
        self.assertEqual(buy, (100.10, 101.00, 99.50))
        sell = bracket_prices("SELL", 100)
        self.assertEqual(sell, (99.90, 99.00, 100.50))
        self.assertIsNone(bracket_prices("BUY", 0))
        self.assertIsNone(bracket_prices("BUY", 100, entry_offset=2, target_dollars=1))
        self.assertEqual(marketable_limit("SELL", 100, 1), 99.0)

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
                    _Position("ES", 2, "50", 300000),
                    _Position("NQ", -1, "20", 400000),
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


if __name__ == "__main__":
    unittest.main()
