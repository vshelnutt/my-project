"""TP2 (1M 50 EMA) tracking: floor clamp, live modify, crossed close.

TP2 sits at the tick-rounded live 1-minute 50-EMA clamped by the
minimum-profit floor entry * (1 +/- max(stop_pct*1.25, 0.15%)). Each
cycle it modifies in place (same orderId) when the EMA target moves by
at least a tick, market-closes at once when live price already crossed
the updated target, and only then (with TP1 also filled) arms the
0.12% runner trail. These tests use fake IB doubles; no socket opens.
"""

import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pandas as pd

from trader import (
    PaperTrader,
    dynamic_tp2_price,
    ema50_from_bars,
    ema50_from_closes,
    tp2_crossed,
    tp2_floor_price,
    tp2_profit_floor_pct,
    trailing_amount,
)

ET = ZoneInfo("America/New_York")


class PureHelperTests(unittest.TestCase):
    def test_profit_floor_pct(self):
        self.assertEqual(tp2_profit_floor_pct(0.12), 0.15)  # 0.12*1.25
        self.assertEqual(tp2_profit_floor_pct(0.04), 0.15)  # 0.0015 floor
        self.assertEqual(tp2_profit_floor_pct(0.20), 0.25)  # 0.20*1.25
        self.assertEqual(tp2_profit_floor_pct(0), 0.15)
        self.assertEqual(tp2_floor_price("BUY", 6000.0, 0.12, 0.25), 6009.00)
        self.assertEqual(tp2_floor_price("SELL", 6000.0, 0.12, 0.25), 5991.00)

    def test_initial_ema_clamping_long_and_short(self):
        # EMA below the floor (LONG): clamped up to the floor, never TP1.
        self.assertEqual(
            dynamic_tp2_price("BUY", 6000.0, 6003.0, 0.12, 0.25, fallback=6012.0, tp1_price=6006.0),
            6009.00,
        )
        # EMA above the floor: tick-rounded EMA wins.
        self.assertEqual(
            dynamic_tp2_price("BUY", 6000.0, 6020.13, 0.12, 0.25, fallback=6012.0, tp1_price=6006.0),
            6020.25,
        )
        # SHORT mirror: EMA above the floor clamps down to the floor.
        self.assertEqual(
            dynamic_tp2_price("SELL", 6000.0, 5997.0, 0.12, 0.25, fallback=5988.0, tp1_price=5994.0),
            5991.00,
        )
        self.assertEqual(
            dynamic_tp2_price("SELL", 6000.0, 5980.06, 0.12, 0.25, fallback=5988.0, tp1_price=5994.0),
            5980.00,
        )
        # No EMA: static fallback target stands.
        self.assertEqual(
            dynamic_tp2_price("BUY", 6000.0, None, 0.12, 0.25, fallback=6012.0, tp1_price=6006.0),
            6012.00,
        )
        # TP1 guard: a TP1 beyond the clamped target pushes TP2 one tick past TP1.
        self.assertEqual(
            dynamic_tp2_price("BUY", 6000.0, 6020.0, 0.12, 0.25, fallback=6012.0, tp1_price=6030.0),
            6030.25,
        )

    def test_crossed_helper(self):
        self.assertTrue(tp2_crossed("BUY", 6015.0, 6015.0))
        self.assertFalse(tp2_crossed("BUY", 6014.75, 6015.0))
        self.assertTrue(tp2_crossed("SELL", 5985.0, 5985.0))
        self.assertFalse(tp2_crossed("SELL", 5985.25, 5985.0))
        self.assertFalse(tp2_crossed("BUY", None, 6015.0))

    def test_ema50_from_closes_and_bars(self):
        self.assertIsNone(ema50_from_closes([6000.0] * 49))
        self.assertEqual(ema50_from_closes([6000.0] * 50), 6000.0)
        self.assertEqual(ema50_from_closes([6000.0] * 80), 6000.0)
        # A stray NaN inside the seed window (live IB frames, 2026-12-16)
        # must not prevent seeding: non-finite closes are dropped.
        with_nan = [6000.0] * 10 + [float("nan")] + [6000.0] * 60
        self.assertEqual(ema50_from_closes(with_nan), 6000.0)
        frame = pd.DataFrame({"close": [6000.0] * 60})
        self.assertEqual(ema50_from_bars(frame), 6000.0)
        self.assertIsNone(ema50_from_bars(None))

    def test_data_fetcher_and_signals_expose_ema50(self):
        from data_fetcher import one_minute_ema50
        from signals import evaluate_frame

        frame = pd.DataFrame(
            {
                "date": pd.date_range("2026-12-16 09:30", periods=60, freq="1min", tz="UTC"),
                "open": [6000.0] * 60,
                "high": [6001.0] * 60,
                "low": [5999.0] * 60,
                "close": [6000.0] * 60,
                "volume": [10] * 60,
            }
        )
        self.assertEqual(one_minute_ema50("SPY", frame=frame), 6000.0)
        nan_frame = frame.copy()
        nan_frame.loc[5, "close"] = float("nan")
        self.assertEqual(one_minute_ema50("SPY", frame=nan_frame), 6000.0)
        reading = evaluate_frame(frame, 1)
        self.assertIsNotNone(reading)
        self.assertEqual(reading["ema50"], 6000.0)

    def test_assemble_state_keeps_ema50_fields(self):
        # Regression (2026-12-16): assemble_state whitelists row keys, and
        # ema50/ema50_1m were dropped there, so the dashboard (and any
        # state-file reader) saw TP2's EMA as None despite signals
        # computing it correctly.
        from settings_store import assemble_state

        state = assemble_state(
            rows=[
                {
                    "symbol": "SPY",
                    "rsi": {"1": 50.0},
                    "price": {"1": 6000.0},
                    "bar": {"1": "x"},
                    "signal": "",
                    "local_symbol": "MESH7",
                    "ema50": {"1": 6001.5},
                    "ema50_1m": 6001.5,
                }
            ],
            recent_alerts=[],
            paper={},
            settings={},
            ibkr={},
            generated_at="t",
        )
        self.assertEqual(state["symbols"]["SPY"]["ema50"], {"1": 6001.5})
        self.assertEqual(state["symbols"]["SPY"]["ema50_1m"], 6001.5)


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
    localSymbol = "MESH7"
    lastTradeDateOrContractMonth = "20270319"
    multiplier = "5"


class _Pos:
    def __init__(self, qty, quote):
        self.contract = _ContractObj()
        self.position = qty
        self.account = "DU1"
        self.avgCost = quote * 5.0


class _FakeIB:
    def __init__(self):
        self.trades = []
        self.cancelled = []
        self._next = 1
        self.positions_map = {}
        self.price_map = {}
        self.auto_fill_parent = True
        self._parent_filled_done = False

    def isConnected(self):
        return True

    def sleep(self, _seconds):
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
        return [
            _Pos(qty, quote)
            for qty, quote in self.positions_map.values()
        ]

    def reqTickers(self, contract):
        price = self.price_map.get(contract.symbol)
        return [SimpleNamespace(marketPrice=lambda: price, last=price, close=price)]


def _fake_trader(ema_holder):
    trader = PaperTrader()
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
    trader.ema50_provider = lambda symbol: ema_holder.get(symbol)
    return trader, fake, _ContractObj()


class DynamicTp2TraderTests(unittest.TestCase):
    def _submit_long(self, trader, fake, contract, now):
        with patch("trader.front_contract", return_value=contract):
            trader._submit_bracket("SPY", "BUY", (6000.50, 6006.00, 6012.00, 5994.00), now)
        fake.positions_map = {"SPY": (3.0, 6000.50)}
        return trader._scaled_positions["SPY"]

    def test_initial_tp2_clamped_to_floor_off_fill(self):
        holder = {"SPY": 6002.0}  # below the 0.15% floor off the 6000.50 fill
        trader, fake, contract = _fake_trader(holder)
        now = datetime(2026, 12, 16, 10, 0, tzinfo=ET)
        state = self._submit_long(trader, fake, contract, now)
        # Floor: 6000.50 * 1.0015 = 6009.50075 -> 6009.50 on a 0.25 tick.
        self.assertEqual(state["tp2_price"], 6009.50)
        self.assertEqual(state["tp2_trade"].order.lmtPrice, 6009.50)
        self.assertEqual(state["tp2_trade"].order.totalQuantity, 1)
        self.assertEqual(state["ema50"], 6002.0)
        self.assertEqual(state["tp2_label"], "TP2 (1M 50 EMA)")
        self.assertEqual(trader._trades[-1]["tp2"], 6009.50)

        # EMA above the floor at entry: TP2 goes to the tick-rounded EMA.
        holder2 = {"SPY": 6020.13}
        trader, fake, contract = _fake_trader(holder2)
        state = self._submit_long(trader, fake, contract, now)
        self.assertEqual(state["tp2_price"], 6020.25)

        # No EMA available: static fill-anchored target fallback.
        trader, fake, contract = _fake_trader({})
        state = self._submit_long(trader, fake, contract, now)
        self.assertEqual(state["tp2_price"], 6012.00)
        self.assertIsNone(state["ema50"])

    def test_static_tp2_when_dynamic_disabled(self):
        trader, fake, contract = _fake_trader({"SPY": 6020.13})
        trader._enable_dynamic_tp2 = False
        now = datetime(2026, 12, 16, 10, 0, tzinfo=ET)
        state = self._submit_long(trader, fake, contract, now)
        # Static full target from the submitted prices, labelled FIXED
        # even though an EMA50 hint is available.
        self.assertEqual(state["tp2_price"], 6012.00)
        self.assertEqual(state["tp2_trade"].order.lmtPrice, 6012.00)
        self.assertEqual(state["tp2_label"], "TP2 (FIXED)")

    def test_initial_tp2_short_clamped_to_floor(self):
        trader, fake, contract = _fake_trader({"SPY": 5995.0})
        now = datetime(2026, 12, 16, 10, 0, tzinfo=ET)
        with patch("trader.front_contract", return_value=contract):
            trader._submit_bracket("SPY", "SELL", (5999.50, 5994.00, 5988.00, 6006.00), now)
        state = trader._scaled_positions["SPY"]
        # Floor: 5999.50 * (1 - 0.0015) = 5990.50075 -> 5990.50.
        self.assertEqual(state["tp2_price"], 5990.50)
        self.assertEqual(state["tp2_trade"].order.action, "BUY")
        self.assertEqual(state["tp2_trade"].order.totalQuantity, 1)

    def test_live_tp2_modifies_in_place_when_ema_shifts(self):
        holder = {"SPY": 6020.0}
        trader, fake, contract = _fake_trader(holder)
        now = datetime(2026, 12, 16, 10, 0, tzinfo=ET)
        state = self._submit_long(trader, fake, contract, now)
        tp2_trade = state["tp2_trade"]
        tp2_order = tp2_trade.order
        self.assertEqual(tp2_order.lmtPrice, 6020.00)
        order_id = tp2_order.orderId
        trades_before = len(fake.trades)

        # Next 1m bar: EMA shifts up 5 points, price still below target.
        holder["SPY"] = 6025.0
        actions = trader._manage_scaled_exits(
            now + timedelta(minutes=1), price_hints={"SPY": 6010.0}
        )
        self.assertTrue(any("TP2 updated SPY" in a and "6020 -> 6025" in a for a in actions), actions)
        # Modified in place: same trade/order object, same orderId, no new order.
        self.assertIs(state["tp2_trade"], tp2_trade)
        self.assertIs(state["tp2_trade"].order, tp2_order)
        self.assertEqual(tp2_order.orderId, order_id)
        self.assertEqual(tp2_order.lmtPrice, 6025.00)
        self.assertEqual(len(fake.trades), trades_before)
        self.assertEqual(state["tp2_price"], 6025.00)
        self.assertEqual(state["ema50"], 6025.0)
        self.assertTrue(trader._trade_working(tp2_trade))

        # Same EMA next cycle: tick-rounded target unchanged, no modify.
        actions = trader._manage_scaled_exits(
            now + timedelta(minutes=2), price_hints={"SPY": 6011.0}
        )
        self.assertFalse(any("TP2 updated" in a for a in actions), actions)
        self.assertEqual(len(fake.trades), trades_before)

    def test_crossed_updated_tp2_market_closes_and_arms_runner_trail(self):
        holder = {"SPY": 6020.0}
        trader, fake, contract = _fake_trader(holder)
        now = datetime(2026, 12, 16, 10, 0, tzinfo=ET)
        state = self._submit_long(trader, fake, contract, now)
        old_tp2_order = state["tp2_trade"].order
        stop_order = state["stop_order"]

        # TP1 fills first (ordinary limit fill at 6006), 2 contracts remain.
        state["tp1_trade"].orderStatus.status = "Filled"
        state["tp1_trade"].orderStatus.filled = 1.0
        fake.positions_map = {"SPY": (2.0, 6000.50)}
        trader._manage_scaled_exits(now + timedelta(minutes=1), price_hints={"SPY": 6005.0})
        self.assertTrue(state["tp1_done"])
        self.assertFalse(state["trailing_active"])

        # EMA target drops to 6015 while live price is already 6016 past
        # it (but below the resting 6020 limit): market-close TP2 now.
        holder["SPY"] = 6015.0
        actions = trader._manage_scaled_exits(
            now + timedelta(minutes=2), price_hints={"SPY": 6016.0}
        )
        joined = " | ".join(actions)
        self.assertIn("TP2 crossed SPY", joined)
        self.assertIn("market-closed TP2 leg x1", joined)
        self.assertIn(old_tp2_order, fake.cancelled)
        # A standalone MKT SELL x1 closed the leg; TP2 is recorded done.
        closes = [
            t.order for t in fake.trades
            if t.order is not old_tp2_order
            and t.order.orderType == "MKT"
            and t.order.action == "SELL"
            and t.order.totalQuantity == 1
        ]
        self.assertEqual(len(closes), 1)
        self.assertTrue(state["tp2_done"])
        self.assertEqual(state["tp2_price"], 6015.00)
        # Runner rule unchanged: fixed stop cancelled, 0.12% trail on x1.
        self.assertTrue(state["trailing_active"])
        self.assertEqual(state["trailing_qty"], 1)
        self.assertIn(stop_order, fake.cancelled)
        self.assertEqual(state["trailing_order"].auxPrice, trailing_amount(6000.50, 0.12, 0.25))
        self.assertEqual(state["trailing_order"].trailStopPrice, 6000.50)
        trade = trader._open_journal_trade("SPY")
        self.assertEqual([e["type"] for e in trade["exits"]], ["TP1", "TP2"])


class DashboardTp2LabelTests(unittest.TestCase):
    def test_active_position_synth_tp2_uses_row_ema50(self):
        from web_dashboard import build_active_positions, tiered_bracket_description

        self.assertEqual(
            tiered_bracket_description(3),
            "TP1 (1) -> TP2 (1M 50 EMA) -> Runner Trail (1)",
        )
        state = {
            "settings": {"STOP_LOSS_PCT": 0.12, "TAKE_PROFIT_PCT": 0.24},
            "symbols": {"SPY": {"price": {"1": 6010.0}, "ema50_1m": 6020.0}},
            "paper": {
                "positions": [{"symbol": "SPY", "qty": 3.0, "avg_cost": 6000.50}],
                "active_positions": {
                    "SPY": {
                        "side": "LONG",
                        "qty_open": 3,
                        "entry_price": 6000.50,
                        "stage": "INITIAL",
                        "tp1": 6006.0,
                        "tp2": None,
                        "stop_price": None,
                    }
                },
            },
        }
        active = build_active_positions(state)
        self.assertEqual(active["SPY"]["tp2"], 6020.00)
        self.assertEqual(active["SPY"]["tp2_label"], "TP2 (1M 50 EMA)")
        self.assertEqual(active["SPY"]["ema50"], 6020.0)


if __name__ == "__main__":
    unittest.main()
