"""Regression tests for the 2026-12-22 EOD bugs.

1. Exit journaling after restart: MNQ Donchian short 3 @ 27710.25
   stopped out while the scanner was down; trade_journal.json stayed
   OPEN/pnl 0, so cooldown/2-strike/nightly review missed -$748.50.
   Reconciliation must journal the IBKR closing fills, close the
   trade, record exit slippage vs the planned stop, and dedupe.
2. Donchian alert dedup was in-memory only: restarts re-alerted stale
   breakouts. The watermark must persist to disk and a restart must
   require a fresh 5m cross (close after process start).
"""

import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import main as main_mod
from trader import PaperTrader, entry_slippage, exit_slippage

ET = ZoneInfo("America/New_York")
CT = ZoneInfo("America/Chicago")


def _fill(root, local, side, qty, price, when, exec_id):
    return SimpleNamespace(
        contract=SimpleNamespace(symbol=root, localSymbol=local),
        execution=SimpleNamespace(
            side=side, shares=qty, price=price, time=when, execId=exec_id
        ),
    )


class _FakeIB:
    def __init__(self, fills):
        self._fills = fills

    def isConnected(self):
        return True

    def positions(self):
        return []

    def openTrades(self):
        return []

    def reqExecutions(self, exec_filter=None):
        return list(self._fills)


def _open_short_journal(path: Path) -> None:
    path.write_text(json.dumps([{
        "symbol": "QQQ",
        "root": "MNQ",
        "side": "SELL",
        "direction": "SHORT",
        "strategy": "TREND_DONCHIAN",
        "entry_time": datetime(2026, 12, 22, 8, 55, 50, tzinfo=CT).isoformat(),
        "entry_price": 27710.25,
        "signal_price": 27704.5,
        "tp1": 27627.25,
        "tp2": 27544.0,
        "stop": 27821.0,
        "quantity": 3,
        "local_symbol": "MNQH7",
        "exits": [],
        "pnl": 0.0,
        "status": "OPEN",
    }]))


class JournalExitReconcileTests(unittest.TestCase):
    def _trader(self, tmp, fills):
        journal = Path(tmp) / "trade_journal.json"
        _open_short_journal(journal)
        trader = PaperTrader(
            journal_path=journal,
            cooldown_path=Path(tmp) / "cooldown_state.json",
        )
        trader.ib = _FakeIB(fills)
        trader.account = "DU1"
        trader.connected = True
        trader.discord_webhook_url = ""  # no Discord in tests
        return trader, journal

    def test_stop_filled_while_down_is_journaled_and_closed(self):
        when = datetime(2026, 12, 22, 9, 21, 11, tzinfo=CT)
        fills = [
            _fill("MNQ", "MNQH7", "BOT", 1, 27816.50, when, "e1"),
            _fill("MNQ", "MNQH7", "BOT", 1, 27844.25, when, "e2"),
            _fill("MNQ", "MNQH7", "BOT", 1, 27844.25, when, "e3"),
            # Entry-side and other-root fills must be ignored.
            _fill("MNQ", "MNQH7", "SLD", 3, 27710.25, when, "entry"),
            _fill("MES", "MESH7", "BOT", 1, 6000.0, when, "other"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            trader, journal = self._trader(tmp, fills)
            actions = trader._reconcile_journal_exits(
                datetime(2026, 12, 22, 9, 30, tzinfo=CT), detail={}
            )
            self.assertEqual(len(actions), 1)
            self.assertIn("journal exit reconciled QQQ STOP x3", actions[0])
            trade = trader.load_trade_journal()[0]
            self.assertEqual(trade["status"], "CLOSED")
            self.assertEqual(len(trade["exits"]), 3)
            self.assertAlmostEqual(trade["pnl"], -748.50, places=2)
            # Exit slippage vs planned stop 27821: avg exit 27835 is
            # 14 pts adverse = $84 on 3 MNQ.
            self.assertAlmostEqual(trade["exit_slippage_usd"], 84.0, places=2)
            self.assertTrue(all(e["reconciled"] for e in trade["exits"]))
            self.assertTrue(all(e["planned_price"] == 27821.0 for e in trade["exits"]))
            # Persisted, and a second reconcile is a no-op (exec dedupe).
            saved = json.loads(journal.read_text())
            self.assertEqual(saved[0]["status"], "CLOSED")
            again = trader._reconcile_journal_exits(
                datetime(2026, 12, 22, 9, 31, tzinfo=CT), detail={}
            )
            self.assertEqual(again, [])
            self.assertEqual(len(trader.load_trade_journal()[0]["exits"]), 3)

    def test_live_tp1_not_double_counted_on_restart_reconcile(self):
        # 2026-12-24 audit Bug 1: TP1 filled + journaled live (no
        # exec_id on the recorded exit), then the stop filled x2
        # while the scanner was down. Reconcile must journal only
        # the two stop contracts, not TP1 again + one stop.
        # Short 3 @ 27710.25, TP1 27627.25 (+83 pts), stop fills
        # 27844.25 (-134 pts): true pnl = (83 - 268) x $2 = -$370.
        # The bug recorded TP1 twice + one stop = +$64 (a fake win).
        tp1_at = datetime(2026, 12, 22, 9, 0, tzinfo=CT)
        stop_at = datetime(2026, 12, 22, 9, 21, tzinfo=CT)
        fills = [
            _fill("MNQ", "MNQH7", "BOT", 1, 27627.25, tp1_at, "tp1-exec"),
            _fill("MNQ", "MNQH7", "BOT", 1, 27844.25, stop_at, "stop-1"),
            _fill("MNQ", "MNQH7", "BOT", 1, 27844.25, stop_at, "stop-2"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            trader, _journal = self._trader(tmp, fills)
            # Live TP1 journaling with no order trade at hand (the
            # inferred/watchdog/flatten paths): exec ID is looked up
            # from account-wide executions and persisted (round 2).
            trader._record_journal_exit("QQQ", "TP1", 27627.25, 1, tp1_at)
            trade = trader.load_trade_journal()[0]
            self.assertEqual(len(trade["exits"]), 1)
            self.assertEqual(trade["exits"][0].get("exec_id"), "tp1-exec")
            actions = trader._reconcile_journal_exits(
                datetime(2026, 12, 22, 9, 30, tzinfo=CT), detail={}
            )
            self.assertEqual(len(actions), 1)
            trade = trader.load_trade_journal()[0]
            self.assertEqual(trade["status"], "CLOSED")
            self.assertEqual([e["type"] for e in trade["exits"]],
                             ["TP1", "STOP", "STOP"])
            self.assertAlmostEqual(trade["pnl"], -370.0, places=2)

    def test_live_exit_persists_exec_id_and_dedupes(self):
        tp1_at = datetime(2026, 12, 22, 9, 0, tzinfo=CT)
        stop_at = datetime(2026, 12, 22, 9, 21, tzinfo=CT)
        fills = [
            _fill("MNQ", "MNQH7", "BOT", 1, 27627.25, tp1_at, "tp1-exec"),
            _fill("MNQ", "MNQH7", "BOT", 2, 27844.25, stop_at, "stop-exec"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            trader, _journal = self._trader(tmp, fills)
            trader._record_journal_exit(
                "QQQ", "TP1", 27627.25, 1, tp1_at, exec_id="tp1-exec")
            trade = trader.load_trade_journal()[0]
            self.assertEqual(trade["exits"][0]["exec_id"], "tp1-exec")
            trader._reconcile_journal_exits(
                datetime(2026, 12, 22, 9, 30, tzinfo=CT), detail={})
            trade = trader.load_trade_journal()[0]
            self.assertEqual([e["type"] for e in trade["exits"]],
                             ["TP1", "STOP"])
            self.assertAlmostEqual(trade["pnl"], -370.0, places=2)

    def test_inferred_exit_exec_id_lookup_excludes_recorded(self):
        # Round 2: two same-price exit fills; each inferred leg must
        # claim a distinct exec ID, never re-claim a journaled one.
        tp1_at = datetime(2026, 12, 22, 9, 0, tzinfo=CT)
        fills = [
            _fill("MNQ", "MNQH7", "BOT", 1, 27627.25, tp1_at, "tp1-a"),
            _fill("MNQ", "MNQH7", "BOT", 1, 27627.25, tp1_at, "tp1-b"),
            # Entry-side / wrong-root / pre-entry fills never match.
            _fill("MNQ", "MNQH7", "SLD", 1, 27627.25, tp1_at, "entry-side"),
            _fill("MES", "MESH7", "BOT", 1, 27627.25, tp1_at, "wrong-root"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            trader, _journal = self._trader(tmp, fills)
            trader._record_journal_exit("QQQ", "TP1", 27627.25, 1, tp1_at)
            trader._record_journal_exit("QQQ", "TP2", 27627.25, 1, tp1_at)
            exits = trader.load_trade_journal()[0]["exits"]
            self.assertEqual({e["exec_id"] for e in exits},
                             {"tp1-a", "tp1-b"})

    def test_no_matching_fills_leaves_trade_open(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader, _journal = self._trader(tmp, [])
            actions = trader._reconcile_journal_exits(
                datetime(2026, 12, 22, 9, 30, tzinfo=CT), detail={}
            )
            self.assertEqual(actions, [])
            self.assertEqual(trader.load_trade_journal()[0]["status"], "OPEN")

    def test_position_still_open_no_missing_qty_no_fetch_needed(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader, _journal = self._trader(tmp, [])
            detail = {"QQQ": (-3.0, 27710.25, None)}
            actions = trader._reconcile_journal_exits(
                datetime(2026, 12, 22, 9, 30, tzinfo=CT), detail=detail
            )
            self.assertEqual(actions, [])
            self.assertEqual(trader.load_trade_journal()[0]["status"], "OPEN")


class SlippageSignTests(unittest.TestCase):
    def test_entry_sell_filled_above_signal_is_favourable_negative(self):
        # 2026-12-22: SELL signal 27704.5 filled 27710.25. Selling
        # higher is favourable, so adverse slippage is negative.
        slip = entry_slippage("QQQ", "SELL", 27704.5, 27710.25, 3)
        self.assertEqual(slip["points"], -5.75)
        self.assertEqual(slip["usd"], -34.5)

    def test_exit_short_filled_above_stop_is_adverse_positive(self):
        slip = exit_slippage("QQQ", "SELL", 27821.0, 27835.0, 3)
        self.assertEqual(slip["points"], 14.0)
        self.assertEqual(slip["ticks"], 56.0)
        self.assertEqual(slip["usd"], 84.0)

    def test_exit_long_filled_below_stop_is_adverse_positive(self):
        slip = exit_slippage("SPY", "BUY", 5994.0, 5990.0, 3)
        self.assertEqual(slip["points"], 4.0)
        self.assertGreater(slip["usd"], 0)


class DonchianDedupTests(unittest.TestCase):
    def test_watermark_persists_and_blocks_realert_after_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trend_signal_seen.json"
            seen: dict[str, int] = {}
            alert = {"symbol": "QQQ", "close_ns": 1_000_000}
            fresh = main_mod._filter_new_trend_alerts(
                [alert], seen=seen, path=path, fresh_after_ns=0
            )
            self.assertEqual(fresh, [alert])
            # Simulated restart: reload from disk, same breakout drops.
            reloaded = main_mod._load_trend_signal_seen(path)
            self.assertEqual(reloaded, {"QQQ": 1_000_000})
            self.assertEqual(
                main_mod._filter_new_trend_alerts(
                    [alert], seen=reloaded, path=path, fresh_after_ns=0
                ),
                [],
            )

    def test_restart_requires_fresh_cross_after_process_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trend_signal_seen.json"
            seen: dict[str, int] = {}
            stale = {"symbol": "QQQ", "close_ns": 500}   # crossed during downtime
            fresh_alert = {"symbol": "QQQ", "close_ns": 2_000}  # after restart
            out = main_mod._filter_new_trend_alerts(
                [stale], seen=seen, path=path, fresh_after_ns=1_000
            )
            self.assertEqual(out, [])
            # Stale watermark still advances so it is never reconsidered.
            self.assertEqual(seen["QQQ"], 500)
            out = main_mod._filter_new_trend_alerts(
                [fresh_alert], seen=seen, path=path, fresh_after_ns=1_000
            )
            self.assertEqual(out, [fresh_alert])
            self.assertEqual(main_mod._load_trend_signal_seen(path), {"QQQ": 2_000})


if __name__ == "__main__":
    unittest.main()
