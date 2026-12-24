"""EOD chart/Discord, best-signal arbitration, cooldowns, and the RTH window.

No broker socket and no network: Discord posts and bar fetches are mocked,
charts render from synthetic bars into a temporary directory.
"""

import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pandas as pd

import eod_chart
from eod_chart import (
    collect_trades,
    eod_due,
    executions_to_trades,
    format_discord_recap,
    generate_and_post,
    generate_eod_chart,
    get_last_sent_date,
    mark_eod_sent,
    maybe_post_eod,
    next_eod_post_time,
    normalize_bars,
    normalize_trades,
    post_to_discord,
    resolve_discord_webhook,
    send_discord_webhook,
    summarize_trades,
)
from main import _arbitrate, _merge_fills
from settings_store import coerce_settings, load_settings, save_settings, validate_settings
from trader import (
    PaperTrader,
    classify_exit,
    cooldown_seconds_for_exit,
    guardrail_decision,
    in_entry_window,
    parse_hhmm,
    rank_signals,
    rsi_extremity,
    select_basket_candidates,
    select_best_signals,
    setup_score,
)

ET = ZoneInfo("America/New_York")
CT = ZoneInfo("America/Chicago")
MON = datetime(2026, 12, 14, tzinfo=ET)  # Monday


def _row(symbol, rsi):
    return {"symbol": symbol, "rsi": {1: rsi, 3: rsi, 5: rsi}}


def _alert(symbol, direction, score=3, **extra):
    alert = {"symbol": symbol, "direction": direction, "score": score}
    alert.update(extra)
    return alert


def _trade(symbol, side, entry, exits, quantity=3, entry_time="2026-12-14T15:02:00-05:00", **extra):
    trade = {
        "symbol": symbol,
        "side": side,
        "entry_time": entry_time,
        "entry_price": entry,
        "quantity": quantity,
        "exits": exits,
    }
    trade.update(extra)
    return trade


def _bars(start_price=6000.0, count=30):
    base = datetime(2026, 12, 14, 15, 0, tzinfo=ET)
    return [
        {
            "date": base + timedelta(minutes=i),
            "open": start_price + i,
            "high": start_price + i + 1.5,
            "low": start_price + i - 1.0,
            "close": start_price + i + 0.5,
        }
        for i in range(count)
    ]


class ArbitratorTests(unittest.TestCase):
    def test_long_lowest_rsi_wins(self):
        alerts = [_alert("QQQ", "LONG"), _alert("SPY", "LONG"), _alert("IWM", "LONG")]
        rows = [_row("SPY", 12.0), _row("QQQ", 21.0), _row("IWM", 18.0)]
        ranked = rank_signals(alerts, rows, coerce_settings({}))
        self.assertEqual([a["symbol"] for a in ranked], ["SPY", "IWM", "QQQ"])
        # Default cap is now 3 (1 per index): the utility returns the top 3
        # ranked, while the per-cycle arbitrator still keeps only the single
        # best signal for that exact scan cycle.
        self.assertEqual(
            [a["symbol"] for a in select_best_signals(alerts, rows, coerce_settings({}))],
            ["SPY", "IWM", "QQQ"],
        )
        self.assertEqual([a["symbol"] for a in _arbitrate(alerts, rows, coerce_settings({}))], ["SPY"])

    def test_arbitrate_keeps_single_best_per_cycle_at_max_three(self):
        # Even with 1-per-index (3 max) allowed across cycles, one scan
        # cycle that fires on every index submits only the strongest.
        alerts = [_alert("QQQ", "LONG"), _alert("SPY", "LONG"), _alert("IWM", "LONG")]
        rows = [_row("SPY", 12.0), _row("QQQ", 21.0), _row("IWM", 18.0)]
        settings = coerce_settings({"MAX_CONCURRENT_POSITIONS": 3})
        self.assertEqual([a["symbol"] for a in _arbitrate(alerts, rows, settings)], ["SPY"])
        self.assertEqual(
            [a["symbol"] for a in select_best_signals(alerts, rows, settings)],
            ["SPY", "IWM", "QQQ"],
        )

    def test_short_highest_rsi_wins(self):
        alerts = [_alert("IWM", "SHORT"), _alert("QQQ", "SHORT")]
        rows = [_row("IWM", 74.0), _row("QQQ", 88.0)]
        self.assertEqual(select_best_signals(alerts, rows)[0]["symbol"], "QQQ")

    def test_mixed_sides_compare_distance_beyond_threshold(self):
        # SPY long: 30-10=20 strong. QQQ short: 85-70=15. SPY wins.
        alerts = [_alert("QQQ", "SHORT"), _alert("SPY", "LONG")]
        rows = [_row("SPY", 10.0), _row("QQQ", 85.0)]
        self.assertEqual(rank_signals(alerts, rows)[0]["symbol"], "SPY")
        self.assertEqual(rsi_extremity("LONG", [10, 20, 25], 30, 70), 20.0)
        self.assertEqual(rsi_extremity("SHORT", [80, 85, 71], 30, 70), 15.0)
        self.assertEqual(rsi_extremity("LONG", [], 30, 70), float("-inf"))

    def test_tie_breaks_on_score_then_symbol_order(self):
        alerts = [_alert("QQQ", "LONG", score=2), _alert("SPY", "LONG", score=4)]
        rows = [_row("SPY", 15.0), _row("QQQ", 15.0)]
        self.assertEqual(rank_signals(alerts, rows)[0]["symbol"], "SPY")
        tied = [_alert("IWM", "LONG", score=3), _alert("QQQ", "LONG", score=3), _alert("SPY", "LONG", score=3)]
        rows = [_row("SPY", 15.0), _row("QQQ", 15.0), _row("IWM", 15.0)]
        self.assertEqual([a["symbol"] for a in rank_signals(tied, rows)], ["SPY", "QQQ", "IWM"])

    def test_max_concurrent_two_keeps_top_two(self):
        alerts = [_alert("SPY", "LONG"), _alert("QQQ", "LONG"), _alert("IWM", "LONG")]
        rows = [_row("SPY", 5.0), _row("QQQ", 25.0), _row("IWM", 15.0)]
        settings = coerce_settings({"MAX_CONCURRENT_POSITIONS": 2})
        self.assertEqual([a["symbol"] for a in select_best_signals(alerts, rows, settings)], ["SPY", "IWM"])
        self.assertEqual(select_best_signals(alerts, rows, settings, max_concurrent=0), [])

    def test_alert_rsi_fields_used_without_rows(self):
        alerts = [
            _alert("SPY", "LONG", spy_rsi=11.0),
            _alert("QQQ", "LONG", qqq_rsi=24.0),
            _alert("IWM", "LONG"),  # no RSI carried: weakest
        ]
        ranked = rank_signals(alerts)
        self.assertEqual([a["symbol"] for a in ranked], ["SPY", "QQQ", "IWM"])

    def test_setup_score_formula_long_and_short(self):
        # score = RSI extremity beyond threshold + 2.0 * (1m 9-EMA stretch
        # in average-range units); identical units across MES/MNQ/M2K.
        long_alert = _alert(
            "SPY", "LONG", reference_price=6000.0, ema9_1m=5998.0, avg_range_1m=2.0,
            rsi={1: 20.0, 3: 22.0, 5: 24.0},
        )
        comp = setup_score(long_alert)
        self.assertEqual(comp["extremity"], 10.0)  # 30 - min(20, 22, 24)
        self.assertEqual(comp["stretch"], 1.0)  # (6000 - 5998) / 2
        self.assertEqual(comp["score"], 12.0)
        short_alert = _alert(
            "QQQ", "SHORT", reference_price=20000.0, ema9_1m=20006.0, avg_range_1m=3.0,
            rsi={1: 80.0, 3: 84.0, 5: 82.0},
        )
        comp = setup_score(short_alert)
        self.assertEqual(comp["extremity"], 14.0)  # max(80, 84, 82) - 70
        self.assertEqual(comp["stretch"], 2.0)  # (20006 - 20000) / 3
        self.assertEqual(comp["score"], 18.0)
        # Missing RSI is weakest (-inf); missing EMA data adds no stretch.
        bare = setup_score(_alert("IWM", "LONG"))
        self.assertEqual(bare["score"], float("-inf"))
        no_ema = setup_score(_alert("IWM", "LONG", rsi={1: 25.0}))
        self.assertEqual(no_ema["stretch"], 0.0)
        self.assertEqual(no_ema["score"], 5.0)

    def test_basket_cap_one_per_side_opposite_direction_independent(self):
        alerts = [
            _alert("SPY", "LONG", rsi={1: 20.0}),
            _alert("QQQ", "LONG", rsi={1: 22.0}),
            _alert("IWM", "SHORT", rsi={1: 84.0}),
        ]
        selected, skipped = select_basket_candidates(alerts)
        # LONG winner (SPY, extremity 10) + the SHORT both pass; the
        # second LONG is skipped against the winner.
        self.assertEqual({a["symbol"] for a in selected}, {"SPY", "IWM"})
        self.assertEqual(len(skipped), 1)
        self.assertEqual(skipped[0]["symbol"], "QQQ")
        self.assertEqual(skipped[0]["winner_symbol"], "SPY")
        self.assertEqual(skipped[0]["cap"], 1)
        self.assertEqual(skipped[0]["open_count"], 0)

    def test_basket_open_position_counts_toward_cap(self):
        alerts = [
            _alert("QQQ", "LONG", rsi={1: 18.0}),
            _alert("IWM", "LONG", rsi={1: 24.0}),
            _alert("SPY", "SHORT", rsi={1: 86.0}),
        ]
        selected, skipped = select_basket_candidates(
            alerts, open_side_counts={"LONG": 1, "SHORT": 0}
        )
        # The open LONG consumes the only LONG slot: both LONGs skip,
        # the SHORT still ranks and passes on its own side.
        self.assertEqual([a["symbol"] for a in selected], ["SPY"])
        self.assertEqual({s["symbol"] for s in skipped}, {"QQQ", "IWM"})
        self.assertTrue(all(s["open_count"] == 1 for s in skipped))
        # Same through the main-cycle arbitrator entry point.
        rows = [_row("QQQ", 18.0), _row("IWM", 24.0), _row("SPY", 86.0)]
        kept = _arbitrate(alerts, rows, coerce_settings({}), open_side_counts={"LONG": 1})
        self.assertEqual([a["symbol"] for a in kept], ["SPY"])

    def test_basket_cap_two_selects_top_two_same_side(self):
        alerts = [
            _alert("SPY", "LONG", rsi={1: 10.0}),
            _alert("QQQ", "LONG", rsi={1: 20.0}),
            _alert("IWM", "LONG", rsi={1: 25.0}),
        ]
        selected, skipped = select_basket_candidates(
            alerts, settings=coerce_settings({"MAX_CONCURRENT_SAME_SIDE": 2})
        )
        self.assertEqual([a["symbol"] for a in selected], ["SPY", "QQQ"])
        self.assertEqual([s["symbol"] for s in skipped], ["IWM"])
        self.assertEqual(skipped[0]["cap"], 2)


class CooldownTests(unittest.TestCase):
    def test_asymmetric_seconds(self):
        self.assertEqual(classify_exit(-0.01), "loss")
        self.assertEqual(classify_exit(0), "win")
        self.assertEqual(classify_exit(25), "win")
        self.assertEqual(cooldown_seconds_for_exit(-1), 20 * 60)
        self.assertEqual(cooldown_seconds_for_exit(5), 5 * 60)
        self.assertEqual(cooldown_seconds_for_exit(0), 5 * 60)
        self.assertEqual(cooldown_seconds_for_exit(-1, loss_minutes=30, win_minutes=2), 30 * 60)
        self.assertEqual(cooldown_seconds_for_exit(5, loss_minutes=30, win_minutes=2), 2 * 60)

    def _trader(self, directory):
        trader = PaperTrader(
            journal_path=Path(directory) / "trade_journal.json",
            cooldown_path=Path(directory) / "cooldown_state.json",
        )
        return trader

    def test_loss_cooldown_twenty_minutes_win_five(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader = self._trader(tmp)
            exit_at = MON.replace(hour=11, minute=0)
            trader.record_exit_cooldown("SPY", -30.0, when=exit_at)
            self.assertTrue(trader.is_in_cooldown("SPY", exit_at + timedelta(minutes=19)))
            self.assertFalse(trader.is_in_cooldown("SPY", exit_at + timedelta(minutes=20)))
            self.assertEqual(trader.cooldown_kind("SPY"), "loss")
            trader.record_exit_cooldown("QQQ", 40.0, when=exit_at)
            self.assertTrue(trader.is_in_cooldown("QQQ", exit_at + timedelta(minutes=4)))
            self.assertFalse(trader.is_in_cooldown("QQQ", exit_at + timedelta(minutes=5)))
            self.assertEqual(trader.cooldown_kind("QQQ"), "win")
            # Other symbols are unaffected.
            self.assertFalse(trader.is_in_cooldown("IWM", exit_at))

    def test_configured_cooldown_minutes_apply(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader = self._trader(tmp)
            trader._cooldown_loss_minutes = 45
            trader._cooldown_win_minutes = 1
            exit_at = MON.replace(hour=11, minute=0)
            trader.record_exit_cooldown("SPY", -5, when=exit_at)
            self.assertAlmostEqual(trader.cooldown_remaining_seconds("SPY", exit_at), 45 * 60)

    def test_guardrail_reasons(self):
        base = dict(
            symbol="SPY", side="BUY", quantity=3, max_shares=3, position_qty=0.0,
            pending_entries=0, max_positions=1, last_order_at=None, now=1000.0,
            cooldown_seconds=300, daily_pnl=0.0, max_daily_loss=500, halted=False,
            fresh=True, score=4,
        )
        allowed, reason = guardrail_decision(**base, exit_cooldown_active=True, exit_cooldown_kind="loss")
        self.assertFalse(allowed)
        self.assertIn("cooldown", reason)
        allowed, reason = guardrail_decision(**base, rth_open=False)
        self.assertFalse(allowed)
        self.assertIn("RTH", reason)
        allowed, reason = guardrail_decision(**base, max_concurrent_positions=1, concurrent_positions=1)
        self.assertFalse(allowed)
        self.assertIn("concurrent", reason)
        allowed, _reason = guardrail_decision(**base, max_concurrent_positions=1, concurrent_positions=0)
        self.assertTrue(allowed)


class RthWindowTests(unittest.TestCase):
    def test_default_window_boundaries_winter(self):
        def at(hour, minute):
            return datetime(2026, 12, 14, hour, minute, tzinfo=CT)

        self.assertFalse(in_entry_window(at(8, 30)))
        self.assertFalse(in_entry_window(at(8, 44)))
        self.assertTrue(in_entry_window(at(8, 45)))
        self.assertTrue(in_entry_window(at(10, 0)))
        self.assertTrue(in_entry_window(at(14, 55)))
        self.assertFalse(in_entry_window(at(14, 56)))
        self.assertFalse(in_entry_window(at(15, 5)))

    def test_dst_summer_and_utc_instants(self):
        # July: 08:45 CDT == 13:45 UTC. December: 08:45 CST == 14:45 UTC.
        summer = datetime(2026, 7, 13, 13, 45, tzinfo=ZoneInfo("UTC"))
        self.assertTrue(in_entry_window(summer))
        self.assertFalse(in_entry_window(summer - timedelta(minutes=1)))
        winter = datetime(2026, 12, 14, 14, 45, tzinfo=ZoneInfo("UTC"))
        self.assertTrue(in_entry_window(winter))
        self.assertFalse(in_entry_window(winter - timedelta(minutes=1)))

    def test_custom_and_disabled_windows(self):
        morning = datetime(2026, 12, 14, 8, 50, tzinfo=CT)
        self.assertFalse(in_entry_window(morning, "09:00", "15:00"))
        self.assertTrue(in_entry_window(morning, "08:00", "15:00"))
        self.assertTrue(in_entry_window(morning, "", ""))
        self.assertTrue(in_entry_window(morning, None, None))
        self.assertEqual(parse_hhmm("08:45"), (8, 45))
        self.assertIsNone(parse_hhmm("25:00"))
        self.assertIsNone(parse_hhmm(""))


class NewSettingsTests(unittest.TestCase):
    def test_alias_inputs_sync(self):
        loaded = coerce_settings({
            "max_concurrent_positions": 2,
            "discord_webhook_url": "https://discord.com/api/webhooks/1/token",
            "cooldown_after_loss_minutes": 33,
            "entry_window_start": "09:15",
        })
        self.assertEqual(loaded["MAX_CONCURRENT_POSITIONS"], 2)
        self.assertEqual(loaded["DISCORD_WEBHOOK_URL"], "https://discord.com/api/webhooks/1/token")
        self.assertEqual(loaded["COOLDOWN_LOSS_MINUTES"], 33)
        self.assertEqual(loaded["RTH_START_CT"], "09:15")

    def test_lowercase_update_wins_over_saved_canonical(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            save_settings({"DISCORD_WEBHOOK_URL": "https://discord.com/api/webhooks/1/old"}, path)
            saved = save_settings({"discord_webhook_url": "https://discord.com/api/webhooks/1/new"}, path)
            self.assertEqual(saved["discord_webhook_url"], "https://discord.com/api/webhooks/1/new")
            self.assertEqual(load_settings(path)["DISCORD_WEBHOOK_URL"], "https://discord.com/api/webhooks/1/new")

    def test_strict_validation_rejects_bad_window_and_webhook(self):
        complete = coerce_settings({})
        with self.assertRaises(ValueError):
            validate_settings({**complete, "RTH_START_CT": "15:00", "RTH_END_CT": "09:00"})
        with self.assertRaises(ValueError):
            validate_settings({**complete, "discord_webhook_url": "not-a-url"})
        with self.assertRaises(ValueError):
            validate_settings({**complete, "RTH_START_CT": "9am"})


class EodScheduleTests(unittest.TestCase):
    def test_due_at_1605_et_not_before(self):
        self.assertFalse(eod_due(MON.replace(hour=16, minute=4), None))
        self.assertTrue(eod_due(MON.replace(hour=16, minute=5), None))
        self.assertTrue(eod_due(MON.replace(hour=16, minute=6), "2026-12-11"))
        self.assertFalse(eod_due(MON.replace(hour=11, minute=0), None))

    def test_1505_ct_is_the_same_instant(self):
        ct_close = datetime(2026, 12, 14, 15, 5, tzinfo=CT)
        self.assertTrue(eod_due(ct_close, None))
        self.assertFalse(eod_due(ct_close - timedelta(minutes=1), None))
        summer_ct = datetime(2026, 7, 13, 15, 5, tzinfo=CT)  # CDT Monday
        self.assertTrue(eod_due(summer_ct, None))

    def test_weekend_and_already_sent_never_due(self):
        saturday = datetime(2026, 12, 12, 17, 0, tzinfo=ET)
        self.assertFalse(eod_due(saturday, None))
        self.assertFalse(eod_due(MON.replace(hour=17, minute=0), "2026-12-14"))
        self.assertFalse(eod_due(MON.replace(hour=17, minute=0), MON.date()))

    def test_next_post_time_skips_weekend(self):
        friday_after = datetime(2026, 12, 11, 17, 0, tzinfo=ET)
        nxt = next_eod_post_time(friday_after)
        self.assertEqual((nxt.date().isoformat(), nxt.hour, nxt.minute), ("2026-12-14", 16, 5))

    def test_mark_sent_blocks_double_post(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "eod_state.json"
            self.assertIsNone(get_last_sent_date(path))
            mark_eod_sent("2026-12-14", path)
            self.assertEqual(get_last_sent_date(path), "2026-12-14")
            after_close = MON.replace(hour=16, minute=30)
            self.assertFalse(eod_due(after_close, get_last_sent_date(path)))


class SummarizeTests(unittest.TestCase):
    def _trades(self):
        return [
            _trade("SPY", "BUY", 6000, [
                {"type": "TP1", "price": 6006, "qty": 1},
                {"type": "TP2", "price": 6012, "qty": 1},
                {"type": "RUNNER", "price": 6015, "qty": 1},
            ]),
            _trade("QQQ", "SELL", 20000, [
                {"type": "STOP", "price": 20010, "qty": 3},
            ]),
            _trade("IWM", "BUY", 2500, [
                {"type": "TP1", "price": 2502.5, "qty": 1},
            ], quantity=1),
        ]

    def test_totals_win_rate_best_worst(self):
        stats = summarize_trades(self._trades(), "2026-12-14")
        self.assertEqual(stats["total_trades"], 3)
        self.assertEqual(stats["wins"], 2)
        self.assertEqual(stats["losses"], 1)
        self.assertAlmostEqual(stats["win_rate"], 66.67)
        # Gross MES 165, MNQ -60, M2K 12.5 = 117.50; net subtracts
        # $0.62/contract/side commissions (3.72+3.72+1.24=8.68).
        self.assertAlmostEqual(stats["gross_pnl"], 117.50)
        self.assertAlmostEqual(stats["net_pnl"], 108.82)
        self.assertEqual((stats["best_symbol"], stats["best_root"]), ("SPY", "MES"))
        self.assertEqual((stats["worst_symbol"], stats["worst_root"]), ("QQQ", "MNQ"))
        self.assertAlmostEqual(stats["per_symbol"]["SPY"]["net_pnl"], 161.28)

    def test_open_and_other_day_trades_excluded_from_closed_stats(self):
        trades = self._trades()
        trades.append(_trade("SPY", "BUY", 6100, [], quantity=3))
        trades.append(_trade("SPY", "BUY", 6100, [{"type": "TP1", "price": 6106, "qty": 3}],
                             quantity=3, entry_time="2026-12-13T15:02:00-05:00"))
        stats = summarize_trades(trades, "2026-12-14")
        # Total Trades counts entered trades (the chart banner basis, so it
        # agrees with the per-panel titles); closed trades drive win rate.
        self.assertEqual(stats["total_trades"], 4)
        self.assertEqual(stats["closed_trades"], 3)
        self.assertEqual(stats["trades_entered"], 4)
        self.assertEqual(stats["open_trades"], 1)
        self.assertEqual(stats["per_symbol"]["SPY"]["trades"], 2)
        self.assertEqual(stats["per_symbol"]["SPY"]["closed_trades"], 1)

    def test_root_spellings_and_provided_pnl(self):
        trades = [_trade("MES", "LONG", 6000, [{"type": "TP1", "price": 6001, "qty": 1, "pnl": 9.5}], quantity=1)]
        stats = summarize_trades(trades, "2026-12-14")
        self.assertEqual(stats["best_symbol"], "SPY")
        self.assertAlmostEqual(stats["net_pnl"], 8.26)  # 9.5 - 2*0.62


class DiscordTests(unittest.TestCase):
    def _summary(self):
        return summarize_trades(SummarizeTests()._trades(), "2026-12-14")

    def test_recap_contains_required_fields(self):
        text = format_discord_recap(self._summary(), "2026-12-14")
        self.assertIn("Net PnL: $+108.82", text)
        self.assertIn("Win Rate: 66.7%", text)
        self.assertIn("Total Trades: 3", text)
        self.assertIn("Best Symbol: MES (SPY)", text)
        self.assertIn("Worst Symbol: MNQ (QQQ)", text)
        self.assertIn("2026-12-14", text)

    def test_resolve_webhook_preference(self):
        with patch.dict(os.environ, {"DISCORD_WEBHOOK_URL": "https://discord.com/api/webhooks/env"}):
            self.assertEqual(
                resolve_discord_webhook({"discord_webhook_url": "https://discord.com/api/webhooks/settings"}),
                "https://discord.com/api/webhooks/settings",
            )
            self.assertEqual(
                resolve_discord_webhook({"discord_webhook_url": ""}),
                "https://discord.com/api/webhooks/env",
            )

    def test_post_uploads_png_and_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp) / "eod_2026-12-14.png"
            png.write_bytes(b"\x89PNG fake")
            captured = {}

            class _Response:
                status_code = 204

            def fake_post(url, files=None, data=None, timeout=None):
                captured["url"] = url
                captured["files"] = files
                captured["data"] = data
                return _Response()

            summary = self._summary()
            recap = format_discord_recap(summary, "2026-12-14")
            with patch.object(eod_chart.requests, "post", side_effect=fake_post):
                self.assertTrue(send_discord_webhook("https://discord.com/api/webhooks/x", png, recap, summary=summary))
            self.assertIn("files[0]", captured["files"])
            payload = json.loads(captured["data"]["payload_json"])
            self.assertIn("Net PnL: $+108.82", payload["content"])
            self.assertEqual(payload["embeds"][0]["fields"][0]["name"], "Net PnL")

    def test_post_flexible_wrapper_and_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp) / "eod_2026-12-14.png"
            png.write_bytes(b"\x89PNG fake")

            class _Ok:
                status_code = 200

            class _Bad:
                status_code = 500

            with patch.object(eod_chart.requests, "post", return_value=_Ok()):
                self.assertTrue(post_to_discord("https://discord.com/api/webhooks/x", png, self._summary(), date="2026-12-14"))
            with patch.object(eod_chart.requests, "post", return_value=_Bad()):
                self.assertFalse(send_discord_webhook("https://discord.com/api/webhooks/x", png, "x"))
            with patch.object(eod_chart.requests, "post") as mocked:
                self.assertFalse(send_discord_webhook("", png, "x"))
                self.assertFalse(send_discord_webhook("https://discord.com/api/webhooks/x", Path(tmp) / "missing.png", "x"))
                mocked.assert_not_called()


class ChartTests(unittest.TestCase):
    def test_chart_png_with_bars_and_markers(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "eod_2026-12-14.png"
            trades = SummarizeTests()._trades()
            bars = {"SPY": _bars(6000), "QQQ": _bars(20000), "M2K": _bars(2500)}
            path = generate_eod_chart("2026-12-14", bars_by_symbol=bars, trades=trades, out_path=out)
            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 10_000)
            self.assertEqual(path.read_bytes()[:4], b"\x89PNG")

    def test_chart_still_renders_without_bars_or_trades(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "eod_2026-12-14.png"
            path = generate_eod_chart("2026-12-14", bars_by_symbol={}, trades=[], out_path=out)
            self.assertTrue(path.is_file())
            self.assertEqual(path.read_bytes()[:4], b"\x89PNG")

    def test_dataframe_bars_normalize(self):
        frame = pd.DataFrame(_bars(6000, 5))
        rows = normalize_bars(frame)
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[0]["open"], 6000.0)

    def test_scanner_frame_utc_stamps_convert_to_ct_not_relabel(self):
        # Regression (2026-12-15 EOD): scanner frames carry true UTC
        # instants. Relabeling the UTC wall time as CT shifted bars +6h
        # and floated ENTRY markers ~40-50 MES points below the candles.
        frame = pd.DataFrame({
            "date": pd.to_datetime(
                ["2026-12-14T15:02:00", "2026-12-14T15:03:00"], utc=True
            ),
            "open": [6000.0, 6001.0],
            "high": [6002.0, 6003.0],
            "low": [5999.0, 6000.0],
            "close": [6001.0, 6002.0],
        })
        rows = normalize_bars(frame)
        # 15:02 UTC == 10:02 ET == 09:02 CT.
        self.assertEqual(rows[0]["time"].isoformat(), "2026-12-14T09:02:00-06:00")
        self.assertEqual(rows[0]["time"].tzinfo.key, "America/Chicago")
        # An ET journal entry at 15:02 UTC sits inside that bar.
        self.assertTrue(eod_chart.bars_plausible_for_trades(
            {"SPY": frame},
            [_trade("SPY", "BUY", 6001.0, [], entry_time="2026-12-14T10:02:33-05:00")],
        ))
        self.assertFalse(eod_chart.bars_plausible_for_trades(
            {"SPY": frame},
            [_trade("SPY", "BUY", 5950.0, [], entry_time="2026-12-14T10:02:33-05:00")],
        ))

    def test_chart_window_defaults_to_rth_and_expands(self):
        wanted = "2026-12-14"
        start, end = eod_chart._chart_window(wanted, [])
        self.assertEqual(start.isoformat(), "2026-12-14T08:30:00-06:00")
        self.assertEqual(end.isoformat(), "2026-12-14T15:15:00-06:00")
        early = normalize_trades([_trade(
            "SPY", "BUY", 6000, [], entry_time="2026-12-14T07:52:00-06:00",
        )])
        start, end = eod_chart._chart_window(wanted, early)
        self.assertLess(start.hour, 8)
        self.assertEqual(end.hour, 15)
        late = normalize_trades([_trade(
            "SPY", "BUY", 6000,
            [{"type": "STOP", "price": 5990, "qty": 3, "time": "2026-12-14T16:02:00-06:00"}],
            entry_time="2026-12-14T10:00:00-06:00",
        )])
        start, end = eod_chart._chart_window(wanted, late)
        self.assertEqual(start.hour, 8)
        self.assertGreaterEqual(end.hour, 16)

    def test_resample_bars_to_two_minutes(self):
        # Default chart candles are 2 minutes (~202 bars over the
        # 08:30-15:15 CT window) so crowded entries separate better.
        self.assertEqual(eod_chart.CHART_CANDLE_MINUTES, 2)
        base = datetime(2026, 12, 14, 9, 0, tzinfo=CT)
        bars = [
            {
                "time": base + timedelta(minutes=i),
                "open": 6000.0 + i, "high": 6002.0 + i,
                "low": 5999.0 + i, "close": 6001.0 + i,
            }
            for i in range(12)
        ]
        rows = eod_chart._resample_bars(bars)
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0]["time"].isoformat(), "2026-12-14T09:00:00-06:00")
        self.assertEqual(
            (rows[0]["open"], rows[0]["high"], rows[0]["low"], rows[0]["close"]),
            (6000.0, 6003.0, 5999.0, 6002.0),
        )
        self.assertEqual(rows[1]["time"].minute, 2)
        self.assertEqual(rows[5]["close"], 6012.0)
        # Explicit 5-minute resampling still works for callers that ask.
        rows5 = eod_chart._resample_bars(bars, minutes=5)
        self.assertEqual(len(rows5), 3)
        self.assertEqual(rows5[1]["time"].minute, 5)

    def test_staggered_labels_and_compact_entry(self):
        used = []
        first = eod_chart._staggered_dy(used, 40.0, 10)
        used.append((40.0, first))
        second = eod_chart._staggered_dy(used, 42.0, 10)
        self.assertNotEqual(first, second)
        far = eod_chart._staggered_dy(used, 80.0, 10)
        self.assertEqual(far, first)
        self.assertEqual(eod_chart._entry_label(True, crowded=False), "ENTRY")
        self.assertEqual(eod_chart._entry_label(True, crowded=True), "L")
        self.assertEqual(eod_chart._entry_label(False, crowded=True), "S")

    def test_chart_zoom_renders_rth_window_only(self):
        # Overnight + RTH 1m bars: only the 08:30-15:15 CT window plots,
        # resampled to 2m candles (~202 buckets for a full window).
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "eod_2026-12-14.png"
            base = datetime(2026, 12, 14, 0, 0, tzinfo=CT)
            bars = [
                {
                    "date": base + timedelta(minutes=i),
                    "open": 6000.0 + i, "high": 6001.0 + i,
                    "low": 5999.0 + i, "close": 6000.5 + i,
                }
                for i in range(0, 19 * 60, 5)
            ]
            trades = [_trade(
                "SPY", "BUY", 6050.0,
                [{"type": "TP1", "price": 6055.0, "qty": 1, "time": "2026-12-14T09:20:00-06:00"}],
                entry_time="2026-12-14T09:02:00-06:00",
            )]
            path = generate_eod_chart(
                "2026-12-14", bars_by_symbol={"SPY": bars}, trades=trades, out_path=out
            )
            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 10_000)

    def test_clamp_to_bar_sits_marker_on_candle(self):
        bar = {"low": 6000.0, "high": 6010.0}
        self.assertEqual(eod_chart._clamp_to_bar(6005.0, bar), 6005.0)
        self.assertEqual(eod_chart._clamp_to_bar(5950.0, bar), 6000.0)
        self.assertEqual(eod_chart._clamp_to_bar(6050.0, bar), 6010.0)
        self.assertEqual(eod_chart._clamp_to_bar(5950.0, None), 5950.0)

    def test_exit_short_labels_for_dots(self):
        self.assertEqual(eod_chart._exit_short_label("TP1"), "TP1")
        self.assertEqual(eod_chart._exit_short_label("TP2"), "TP2")
        self.assertEqual(eod_chart._exit_short_label("STOP"), "SL")
        self.assertEqual(eod_chart._exit_short_label("RUNNER"), "R")
        self.assertEqual(eod_chart._exit_short_label("TRAIL"), "R")
        self.assertEqual(eod_chart._exit_short_label("FLATTEN"), "FLT")

    def test_label_lane_dy_separates_same_bar_labels(self):
        lanes = (7, 16, 25, -11, -20)
        used = []
        first = eod_chart._label_lane_dy(used, 40.0, lanes)
        used.append((40.0, first))
        second = eod_chart._label_lane_dy(used, 40.5, lanes)
        used.append((40.5, second))
        self.assertNotEqual(first, second)
        self.assertGreaterEqual(abs(first - second), 8.0)
        # Far away labels reuse the first lane.
        self.assertEqual(eod_chart._label_lane_dy(used, 90.0, lanes), first)

    def test_panel_height_ratios_compress_zero_trade_symbols(self):
        trades = normalize_trades([
            _trade("SPY", "BUY", 6000, [], entry_time="2026-12-14T15:02:00-05:00"),
            _trade("SPY", "BUY", 6010, [], entry_time="2026-12-14T16:02:00-05:00"),
            _trade("IWM", "BUY", 2500, [], entry_time="2026-12-14T15:32:00-05:00"),
        ])
        # TRADE_SYMBOLS order is SPY, QQQ, IWM: QQQ has 0 trades (slim).
        self.assertEqual(
            eod_chart._panel_height_ratios(trades),
            [eod_chart.ACTIVE_PANEL_HEIGHT, eod_chart.INACTIVE_PANEL_HEIGHT, eod_chart.ACTIVE_PANEL_HEIGHT],
        )
        self.assertGreater(eod_chart.ACTIVE_PANEL_HEIGHT, eod_chart.INACTIVE_PANEL_HEIGHT)
        self.assertEqual(
            eod_chart._panel_height_ratios({"SPY": 0, "QQQ": 2, "IWM": 0})[1],
            eod_chart.ACTIVE_PANEL_HEIGHT,
        )
        self.assertEqual(
            eod_chart._panel_height_ratios([]),
            [eod_chart.INACTIVE_PANEL_HEIGHT] * 3,
        )
        self.assertGreater(eod_chart._ledger_height_ratio(9), eod_chart._ledger_height_ratio(1))

    def test_trade_numbers_and_ledger_rows(self):
        trades = normalize_trades([
            _trade("SPY", "BUY", 6984.25, [
                {"type": "TP1", "price": 6992.25, "qty": 1, "time": "2026-12-15T10:11:42-05:00"},
                {"type": "RUNNER", "price": 7000.0, "qty": 1, "time": "2026-12-15T10:20:00-05:00"},
                {"type": "STOP", "price": 6975.0, "qty": 1, "time": "2026-12-15T10:22:00-05:00"},
            ], entry_time="2026-12-15T10:05:33-05:00"),
            _trade("IWM", "SELL", 2611.0, [
                {"type": "STOP", "price": 2600.0, "qty": 3, "time": "2026-12-15T09:40:00-05:00"},
            ], entry_time="2026-12-15T09:31:00-05:00"),
            _trade("QQQ", "BUY", 20000, [], entry_time="2026-12-15T11:00:00-05:00"),
        ])
        numbered = eod_chart.assign_trade_numbers(trades)
        self.assertEqual(
            [(row["number"], row["symbol"]) for row in numbered],
            [(1, "IWM"), (2, "SPY"), (3, "QQQ")],
        )
        rows = eod_chart.ledger_rows(trades)
        self.assertEqual([row[0] for row in rows], ["#1", "#2", "#3"])
        self.assertEqual(rows[0][1], "IWM (M2K)")
        self.assertEqual(rows[0][2], "SHORT")
        self.assertEqual(rows[0][3], "08:31:00 · 2,611")
        # SHORT 2611 -> 2600 stop-cover is a $165 win (M2K x$5 x3).
        self.assertEqual(rows[0][4], "SL×3 @ 2,600 ($+165)")
        self.assertEqual(rows[0][5], "$+165.00")
        self.assertEqual(rows[1][2], "LONG")
        self.assertIn("TP1×1 @ 6,992.25 ($+40)", rows[1][4])
        self.assertIn("R×1 @ 7,000 ($+78.75)", rows[1][4])
        self.assertIn("SL×1 @ 6,975 ($-46.25)", rows[1][4])
        # Open trade with no exits reads OPEN in both legs and net P&L.
        self.assertEqual(rows[2][4:], ["OPEN", "OPEN"])
        self.assertEqual(eod_chart.LEDGER_COLUMNS, ["#", "Symbol", "Side", "Entry (CT)", "Exit Legs", "Net PnL"])

    def test_chart_renders_numbered_badges_and_ledger_on_crowded_day(self):
        # Closely spaced entries + a zero-trade symbol: the PNG must
        # still render (2m candles, slim QQQ panel, ledger table).
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "eod_2026-12-15.png"
            base = datetime(2026, 12, 15, 8, 30, tzinfo=CT)
            bars = [
                {
                    "date": base + timedelta(minutes=i),
                    "open": 7000.0 + i, "high": 7002.0 + i,
                    "low": 6999.0 + i, "close": 7001.0 + i,
                }
                for i in range(405)
            ]
            trades = [
                _trade("SPY", "BUY", 7090.0, [
                    {"type": "TP1", "price": 7098.0, "qty": 1, "time": "2026-12-15T09:48:00-06:00"},
                ], entry_time="2026-12-15T09:31:00-06:00"),
                _trade("SPY", "BUY", 7095.0, [
                    {"type": "STOP", "price": 7086.0, "qty": 3, "time": "2026-12-15T09:52:00-06:00"},
                ], entry_time="2026-12-15T09:33:00-06:00"),
                _trade("SPY", "BUY", 7100.0, [
                    {"type": "TP2", "price": 7116.0, "qty": 1, "time": "2026-12-15T10:02:00-06:00"},
                    {"type": "TRAIL", "price": 7110.0, "qty": 1, "time": "2026-12-15T10:10:00-06:00"},
                ], entry_time="2026-12-15T09:35:00-06:00"),
            ]
            path = generate_eod_chart(
                "2026-12-15",
                bars_by_symbol={"SPY": bars, "QQQ": bars, "IWM": bars},
                trades=trades, out_path=out,
            )
            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 10_000)
            self.assertEqual(path.read_bytes()[:4], b"\x89PNG")


class GenerateAndPostTests(unittest.TestCase):
    def _settings(self):
        return coerce_settings({"DISCORD_WEBHOOK_URL": "https://discord.com/api/webhooks/test"})

    def test_scheduled_post_once_then_never_again_same_day(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "eod_2026-12-14.png"
            state = Path(tmp) / "eod_state.json"
            bars = {"SPY": _bars(6000)}
            trades = SummarizeTests()._trades()
            after_close = MON.replace(hour=16, minute=6)

            class _Ok:
                status_code = 204

            with patch.object(eod_chart.requests, "post", return_value=_Ok()) as mocked:
                result = maybe_post_eod(
                    now=after_close, settings=self._settings(), trades=trades,
                    bars_by_symbol=bars, out_path=out, state_path=state,
                )
                self.assertTrue(result["posted"])
                self.assertTrue(out.is_file())
                self.assertEqual(get_last_sent_date(state), "2026-12-14")
                again = maybe_post_eod(
                    now=after_close, settings=self._settings(), trades=trades,
                    bars_by_symbol=bars, out_path=out, state_path=state,
                )
                self.assertFalse(again["posted"])
                self.assertEqual(mocked.call_count, 1)

    def test_not_due_before_close_and_force_posts_early(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "eod_2026-12-14.png"
            state = Path(tmp) / "eod_state.json"
            morning = MON.replace(hour=10, minute=0)
            early = maybe_post_eod(
                now=morning, settings=self._settings(), trades=[], bars_by_symbol={},
                out_path=out, state_path=state,
            )
            self.assertFalse(early["posted"])
            self.assertFalse(out.is_file())

            class _Ok:
                status_code = 204

            with patch.object(eod_chart.requests, "post", return_value=_Ok()):
                forced = generate_and_post(
                    date="2026-12-14", settings=self._settings(), trades=[],
                    bars_by_symbol={}, force=True, now=morning,
                    out_path=out, state_path=state,
                )
            self.assertTrue(forced["posted"])
            self.assertTrue(out.is_file())

    def test_generate_without_webhook_still_writes_chart(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "eod_2026-12-14.png"
            result = generate_and_post(
                date="2026-12-14", settings=coerce_settings({}), trades=[],
                bars_by_symbol={}, force=True, webhook_url="",
                now=MON.replace(hour=10), out_path=out,
                state_path=Path(tmp) / "eod_state.json",
            )
            self.assertTrue(result["generated"])
            self.assertFalse(result["posted"])
            self.assertIn("not configured", result["reason"])
            self.assertTrue(out.is_file())


class TraderGuardsIntegrationTests(unittest.TestCase):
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

    def _trader(self, directory):
        trader = PaperTrader(
            journal_path=Path(directory) / "trade_journal.json",
            cooldown_path=Path(directory) / "cooldown_state.json",
        )
        trader.ib = self._FakeIB()
        trader.account = "DU1"
        trader._max_shares = 3
        trader._stop_pct = 0.05
        trader._target_pct = 0.10
        trader._halted = False
        return trader

    def _alert_at(self, moment):
        return {
            "symbol": "SPY",
            "direction": "LONG",
            "score": 3,
            "reference_price": 6000.0,
            "bar_time": pd.Timestamp(moment - timedelta(seconds=20)),
        }

    def test_consider_blocks_opening_spike_window(self):
        # 08:30 CT is inside the opening blackout (08:30-08:50), which is
        # checked before the RTH window, so the reason is the blackout
        # token rather than the generic outside-window text.
        with tempfile.TemporaryDirectory() as tmp:
            trader = self._trader(tmp)
            spike = datetime(2026, 12, 14, 8, 30, tzinfo=CT)  # noisy open flush
            line = trader._consider("SPY", "BUY", self._alert_at(spike), spike, 0.0)
            self.assertIsNotNone(line)
            self.assertIn("SKIP_OPEN_BLACKOUT", line)

    def test_consider_blocks_during_loss_cooldown(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader = self._trader(tmp)
            now = datetime(2026, 12, 14, 10, 0, tzinfo=CT)
            trader.record_exit_cooldown("SPY", -25.0, when=now - timedelta(minutes=5))
            line = trader._consider("SPY", "BUY", self._alert_at(now), now, 0.0)
            self.assertIsNotNone(line)
            self.assertIn("cooldown active after loss", line)

    def test_halted_notice_logged_once_per_episode(self):
        # process() runs every scan cycle; the halt line must land in the
        # Paper Trade Log once, not once per cycle.
        with tempfile.TemporaryDirectory() as tmp:
            trader = self._trader(tmp)
            trader.connected = True
            trader._halted = True
            trader._halt_day = MON.date()
            now = MON.replace(hour=17, minute=0)
            settings = coerce_settings({"ENABLE_AUTO_TRADE": True})
            first = trader.process([], now=now, settings=settings)
            second = trader.process([], now=now + timedelta(minutes=1), settings=settings)
            third = trader.process([], now=now + timedelta(minutes=2), settings=settings)
            self.assertEqual(first, ["trading halted for the ET session"])
            self.assertEqual(second, [])
            self.assertEqual(third, [])
            texts = [row["text"] for row in trader._journal]
            self.assertEqual(texts.count("trading halted for the ET session"), 1)

    def test_record_dedupes_consecutive_identical_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader = self._trader(tmp)
            trader._record(["same line", "same line", "other", "same line"])
            self.assertEqual(
                [row["text"] for row in trader._journal],
                ["same line", "other", "same line"],
            )

    def test_journal_records_scaled_exits_and_starts_cooldown(self):
        with tempfile.TemporaryDirectory() as tmp:
            trader = self._trader(tmp)
            contract = SimpleNamespace(localSymbol="MESZ6")
            entry_at = MON.replace(hour=11, minute=0)
            trader._record_open_trade("SPY", "BUY", (6000.50, 6006.00, 6012.00, 5994.00), contract, entry_at)
            trader._record_journal_exit("SPY", "TP1", 6006.00, 1, entry_at + timedelta(minutes=2))
            closed = trader._record_journal_exit("SPY", "STOP", 5994.00, 2, entry_at + timedelta(minutes=4))
            self.assertIsNotNone(closed)
            # TP1: (6006-6000.5)*1*5=27.5. Stop: (5994-6000.5)*2*5=-65. Net -37.5 loss.
            self.assertAlmostEqual(closed["pnl"], -37.50)
            trader._finish_journal_trade("SPY", entry_at + timedelta(minutes=4))
            self.assertEqual(trader.cooldown_kind("SPY"), "loss")
            self.assertTrue(trader.is_in_cooldown("SPY", entry_at + timedelta(minutes=10)))
            saved = json.loads((Path(tmp) / "trade_journal.json").read_text(encoding="utf-8"))
            self.assertEqual(saved[0]["status"], "CLOSED")
            self.assertEqual(len(saved[0]["exits"]), 2)


class IbkrFallbackTests(unittest.TestCase):
    """Standalone IBKR downloads used when the journal/cache are empty."""

    def _fill(self, root, local, moment, side, qty, price):
        return SimpleNamespace(
            contract=SimpleNamespace(symbol=root, localSymbol=local),
            execution=SimpleNamespace(
                time=moment, side=side, shares=float(qty), price=price,
                avgPrice=price, realizedPNL=None, orderRef="ha-rsi-ttf",
            ),
        )

    def test_executions_reconstruct_round_trips_with_exact_prices(self):
        # Shapes mirror the 2026-12-14 IBKR fills (UTC times, partial fills).
        from datetime import timezone

        utc = timezone.utc
        fills = [
            self._fill("MES", "MESZ6", datetime(2026, 12, 14, 10, 37, 39, tzinfo=utc), "BOT", 2, 7081.0),
            self._fill("MES", "MESZ6", datetime(2026, 12, 14, 10, 37, 45, tzinfo=utc), "BOT", 1, 7081.0),
            self._fill("MES", "MESZ6", datetime(2026, 12, 14, 10, 44, 18, tzinfo=utc), "SLD", 3, 7077.5),
            self._fill("M2K", "M2KZ6", datetime(2026, 12, 14, 8, 13, 39, tzinfo=utc), "SLD", 3, 2665.0),
            self._fill("M2K", "M2KZ6", datetime(2026, 12, 14, 8, 16, 43, tzinfo=utc), "BOT", 3, 2664.4),
            # A prior-day fill must be filtered out by date.
            self._fill("MNQ", "MNQZ6", datetime(2026, 12, 13, 15, 0, 0, tzinfo=utc), "BOT", 3, 26000.0),
        ]
        trades = normalize_trades(executions_to_trades(fills, "2026-12-14"))
        self.assertEqual(len(trades), 2)
        summary = summarize_trades(trades, "2026-12-14")
        self.assertEqual(summary["total_trades"], 2)
        mes = next(row for row in trades if row["symbol"] == "SPY")
        self.assertEqual(mes["entry_price"], 7081.0)
        # 10:37:39 UTC converts to 04:37:39 CT before date filtering.
        self.assertEqual(mes["entry_time"].isoformat(), "2026-12-14T04:37:39-06:00")
        # Single losing close is classified STOP.
        self.assertEqual(mes["exits"][0]["type"], "STOP")
        self.assertEqual(mes["exits"][0]["price"], 7077.5)
        # Long MES: (7077.5 - 7081) * 3 * $5 = -52.50.
        self.assertEqual(mes["pnl"], -52.50)
        iwm = next(row for row in trades if row["symbol"] == "IWM")
        self.assertEqual(iwm["direction"], "SHORT")
        # Short M2K: (2665 - 2664.4) * 3 * $5 = +9.00.
        self.assertEqual(iwm["pnl"], 9.00)

    def test_collect_trades_falls_back_to_ibkr_when_journal_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty_journal = Path(tmp) / "trade_journal.json"
            sentinel = normalize_trades([
                {
                    "symbol": "SPY", "side": "BUY",
                    "entry_time": "2026-12-14T10:37:39-05:00", "entry_price": 7081.0,
                    "quantity": 3,
                    "exits": [{"type": "EXIT", "time": "2026-12-14T10:44:18-05:00",
                               "price": 7077.5, "qty": 3, "pnl": -52.5}],
                }
            ])
            with patch.object(eod_chart, "ibkr_trades_and_pnl", return_value=(sentinel, -333.30)) as mocked:
                trades, ib_pnl = collect_trades("2026-12-14", path=empty_journal)
            mocked.assert_called_once()
            self.assertEqual(len(trades), 1)
            self.assertEqual(ib_pnl, -333.30)

    def test_collect_trades_merges_ibkr_fills_into_journal(self):
        # Journal wins matched fills (kind/P&L kept, no double count);
        # IBKR-only afternoon trades are merged in, not dropped.
        with tempfile.TemporaryDirectory() as tmp:
            journal = Path(tmp) / "trade_journal.json"
            # Journal stamps are ET ISO for the same instants as the
            # 10:37/10:44 UTC IBKR fills below (05:37/05:44 ET = 04:37/04:44 CT).
            journal.write_text(json.dumps([{
                "symbol": "SPY", "side": "BUY",
                "entry_time": "2026-12-14T05:37:39-05:00", "entry_price": 7081.0,
                "quantity": 3,
                "exits": [{"type": "STOP", "time": "2026-12-14T05:44:18-05:00",
                           "price": 7077.5, "qty": 3, "pnl": -52.5}],
                "status": "CLOSED",
            }]), encoding="utf-8")
            from datetime import timezone

            utc = timezone.utc
            ib_raw = executions_to_trades([
                self._fill("MES", "MESZ6", datetime(2026, 12, 14, 10, 37, 39, tzinfo=utc), "BOT", 3, 7081.0),
                self._fill("MES", "MESZ6", datetime(2026, 12, 14, 10, 44, 18, tzinfo=utc), "SLD", 3, 7077.5),
                # Afternoon fill the journal missed: 18:30 UTC = 12:30 CT.
                self._fill("MNQ", "MNQZ6", datetime(2026, 12, 14, 18, 30, 0, tzinfo=utc), "BOT", 3, 26200.0),
                self._fill("MNQ", "MNQZ6", datetime(2026, 12, 14, 18, 35, 0, tzinfo=utc), "SLD", 1, 26210.0),
                self._fill("MNQ", "MNQZ6", datetime(2026, 12, 14, 18, 40, 0, tzinfo=utc), "SLD", 2, 26190.0),
            ], "2026-12-14")
            sentinel = normalize_trades(ib_raw)
            with patch.object(eod_chart, "ibkr_trades_and_pnl", return_value=(sentinel, -333.30)) as mocked:
                trades, ib_pnl = collect_trades("2026-12-14", path=journal)
            mocked.assert_called_once()
            self.assertEqual(ib_pnl, -333.30)
            self.assertEqual(len(trades), 2)
            mes = next(row for row in trades if row["symbol"] == "SPY")
            self.assertEqual(len(mes["exits"]), 1)  # matched fill not duplicated
            self.assertEqual(mes["exits"][0]["type"], "STOP")  # journal kind kept
            self.assertEqual(mes["pnl"], -52.50)
            mnq = next(row for row in trades if row["symbol"] == "QQQ")
            # 12:30 CT entry stays on 2026-12-14 (not dropped to next UTC date).
            self.assertEqual(mnq["entry_time"].isoformat(), "2026-12-14T12:30:00-06:00")
            self.assertEqual([e["type"] for e in mnq["exits"]], ["TP1", "STOP"])
            # TP1: +10.0*1*$2=+20. STOP: -10.0*2*$2=-40. Net -20.
            self.assertEqual(mnq["pnl"], -20.00)
            self.assertTrue(mnq["closed"])

    def test_collect_trades_keeps_journal_when_ibkr_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = Path(tmp) / "trade_journal.json"
            journal.write_text(json.dumps([{
                "symbol": "SPY", "side": "BUY",
                "entry_time": "2026-12-14T10:37:39-05:00", "entry_price": 7081.0,
                "quantity": 3,
                "exits": [{"type": "STOP", "time": "2026-12-14T10:44:18-05:00",
                           "price": 7077.5, "qty": 3, "pnl": -52.5}],
                "status": "CLOSED",
            }]), encoding="utf-8")
            with patch.object(eod_chart, "ibkr_trades_and_pnl", return_value=([], None)):
                trades, ib_pnl = collect_trades("2026-12-14", path=journal)
            self.assertEqual(len(trades), 1)
            self.assertIsNone(ib_pnl)

    def test_historical_bars_fallback_anchors_end_and_filters_date(self):
        captured = {}

        class _FakeIB:
            def __init__(self):
                self.disconnected = False

            def isConnected(self):
                return not self.disconnected

            def disconnect(self):
                self.disconnected = True

            def sleep(self, _seconds):
                return None

            def qualifyContracts(self, contract):
                return [contract]

            def reqContractDetails(self, contract):
                detail = SimpleNamespace(
                    contract=SimpleNamespace(
                        symbol=contract.symbol, exchange="CME", currency="USD",
                        localSymbol=f"{contract.symbol}Z6",
                        lastTradeDateOrContractMonth="20261218",
                    )
                )
                return [detail]

            def reqHistoricalData(self, contract, **kwargs):
                captured.setdefault(contract.symbol, []).append(kwargs)
                base = datetime(2026, 12, 14, 14, 30, tzinfo=ET)
                return [
                    SimpleNamespace(
                        date=base + timedelta(minutes=i),
                        open=6000.0 + i, high=6001.0 + i, low=5999.0 + i, close=6000.5 + i,
                    )
                    for i in range(5)
                ] + [
                    # Next ET day: must be filtered out.
                    SimpleNamespace(
                        date=datetime(2026, 12, 15, 15, 0, tzinfo=ET),
                        open=1.0, high=2.0, low=0.5, close=1.5,
                    )
                ]

        fake = _FakeIB()
        with patch("data_fetcher._today_key", return_value="20261214"):
            grouped = eod_chart.bars_from_ibkr_historical("2026-12-14", ib=fake)
        self.assertFalse(fake.disconnected)  # injected ib stays connected
        for label in ("SPY", "QQQ", "IWM"):
            self.assertEqual(len(grouped[label]), 5)
            self.assertTrue(all(r["time"].date().isoformat() == "2026-12-14" for r in grouped[label]))
        mes_kwargs = captured["MES"][0]
        self.assertEqual(mes_kwargs["durationStr"], "1 D")
        self.assertEqual(mes_kwargs["barSizeSetting"], "1 min")
        self.assertFalse(mes_kwargs["useRTH"])
        # Anchored at/before the end of the requested ET date, never future.
        self.assertLessEqual(mes_kwargs["endDateTime"].date().isoformat(), "2026-12-15")

    def test_historical_bars_pin_fill_contract_not_front_month(self):
        # Fills executed on MESZ6; even when the front resolver would roll
        # to MESH7, reqHistoricalData must request the exact fill contract.
        captured = {}

        class _FakeIB:
            def isConnected(self):
                return True

            def disconnect(self):
                return None

            def sleep(self, _seconds):
                return None

            def qualifyContracts(self, contract):
                return [contract]

            def reqContractDetails(self, contract):
                return [
                    SimpleNamespace(contract=SimpleNamespace(
                        symbol=contract.symbol, exchange="CME", currency="USD",
                        localSymbol=f"{contract.symbol}Z6",
                        lastTradeDateOrContractMonth="20261218",
                    )),
                    SimpleNamespace(contract=SimpleNamespace(
                        symbol=contract.symbol, exchange="CME", currency="USD",
                        localSymbol=f"{contract.symbol}H7",
                        lastTradeDateOrContractMonth="20270319",
                    )),
                ]

            def reqHistoricalData(self, contract, **kwargs):
                captured.setdefault(contract.symbol, []).append(contract.localSymbol)
                base = datetime(2026, 12, 15, 14, 30, tzinfo=ET)
                return [
                    SimpleNamespace(
                        date=base + timedelta(minutes=i),
                        open=6000.0 + i, high=6001.0 + i, low=5999.0 + i, close=6000.5 + i,
                    )
                    for i in range(3)
                ]

        hints = {"MES": "MESZ6", "MNQ": "MNQZ6", "M2K": "M2KZ6"}
        grouped = eod_chart.bars_from_ibkr_historical(
            "2026-12-15", ib=_FakeIB(), local_symbols=hints
        )
        for label, root in (("SPY", "MES"), ("QQQ", "MNQ"), ("IWM", "M2K")):
            self.assertEqual(len(grouped[label]), 3)
            self.assertTrue(captured[root])
            self.assertTrue(all(sym == f"{root}Z6" for sym in captured[root]))

    def test_local_symbols_by_root_takes_fill_contract(self):
        trades = [
            _trade("SPY", "BUY", 6000, [], local_symbol="MESZ6"),
            _trade("SPY", "BUY", 6010, [], local_symbol="MESZ6"),
            _trade("IWM", "BUY", 2500, [], local_symbol="M2KH7"),
            _trade("QQQ", "BUY", 20000, []),
        ]
        self.assertEqual(
            eod_chart.local_symbols_by_root(trades),
            {"MES": "MESZ6", "M2K": "M2KH7"},
        )

    def test_collect_bars_auto_uses_ibkr_historical_as_last_resort(self):
        wanted = {label: [] for label in ("SPY", "QQQ", "IWM")}
        sentinel = {"SPY": _bars(6000, 3), "QQQ": [], "IWM": []}
        empty = {label: [] for label in ("SPY", "QQQ", "IWM")}
        with patch.object(eod_chart, "bars_from_cache", return_value=dict(empty)), \
                patch.object(eod_chart, "bars_from_yfinance", return_value=dict(empty)), \
                patch.object(eod_chart, "bars_from_ibkr_historical", return_value=sentinel) as mocked, \
                patch("data_fetcher.connection_status", return_value={"connected": False}):
            grouped = eod_chart.collect_bars("2026-12-14", "auto")
        mocked.assert_called_once()
        self.assertIs(grouped, sentinel)
        self.assertEqual(wanted["SPY"], [])

    def test_bars_convert_to_ct_before_date_filtering(self):
        from datetime import timezone

        bars = [
            # Naive CME-local afternoon bar: 15:00 CT on the trading date.
            {"time": datetime(2026, 12, 14, 15, 0), "open": 1, "high": 2, "low": 1, "close": 2},
            # 18:30 UTC = 12:30 CT: same CT date even though UTC has passed noon.
            {"time": datetime(2026, 12, 14, 18, 30, tzinfo=timezone.utc), "open": 1, "high": 2, "low": 1, "close": 2},
            # IB string form and runtime ET suffix both parse.
            {"time": "20261214 14:55:00", "open": 1, "high": 2, "low": 1, "close": 2},
            {"time": "2026-12-14 10:00:00 ET", "open": 1, "high": 2, "low": 1, "close": 2},
            # Next CT date must be excluded.
            {"time": datetime(2026, 12, 15, 1, 0), "open": 1, "high": 2, "low": 1, "close": 2},
        ]
        rows = eod_chart.filter_bars_for_date(bars, "2026-12-14")
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(str(r["time"].tzinfo) == "America/Chicago" for r in rows))
        self.assertIn("2026-12-14T12:30:00-06:00", [r["time"].isoformat() for r in rows])
        self.assertIn("2026-12-14T15:00:00-06:00", [r["time"].isoformat() for r in rows])

    def test_merge_fills_collapses_halt_spam(self):
        halted = [
            {"time": f"2026-12-14 19:{40 + i:02d}:00 ET", "text": "trading halted for the ET session"}
            for i in range(10)
        ]
        merged = _merge_fills(
            {"fills": halted},
            {"paper": {"fills": halted}},
        )
        texts = [row["text"] for row in merged["fills"]]
        self.assertEqual(texts, ["trading halted for the ET session"])


class DashboardEndpointTests(unittest.TestCase):
    def test_generate_send_endpoint_returns_chart_url(self):
        import web_dashboard

        fake = {
            "ok": True,
            "generated": True,
            "posted": True,
            "date": "2026-12-14",
            "chart_url": "/reports/eod_2026-12-14.png",
            "summary": {"net_pnl": 10.0, "win_rate": 50.0, "total_trades": 2},
        }
        with patch.object(web_dashboard.eod_chart, "generate_and_post", return_value=dict(fake)) as mocked:
            result = web_dashboard.api_eod_generate_send({})
        self.assertTrue(result["posted"])
        self.assertEqual(result["chart_url"], "/reports/eod_2026-12-14.png")
        self.assertTrue(mocked.call_args.kwargs["force"])

    def test_visible_state_collapses_halt_spam_in_fills(self):
        import web_dashboard

        state = {
            "paper": {
                "positions": [],
                "fills": [
                    {"time": "2026-12-14 19:40:00 ET", "text": "submitted BUY SPY 3@7081.0"},
                    {"time": "2026-12-14 19:41:00 ET", "text": "trading halted for the ET session"},
                    {"time": "2026-12-14 19:42:00 ET", "text": "trading halted for the ET session"},
                    {"time": "2026-12-14 19:43:00 ET", "text": "trading halted for the ET session"},
                ],
            }
        }
        visible = web_dashboard._visible_state(state)
        self.assertEqual(
            [row["text"] for row in visible["paper"]["fills"]],
            ["submitted BUY SPY 3@7081.0", "trading halted for the ET session"],
        )

    def test_status_and_report_guards(self):
        import web_dashboard
        from fastapi import HTTPException

        status = web_dashboard.api_eod_status()
        for key in ("date", "last_sent_date", "due", "chart_exists", "discord_configured"):
            self.assertIn(key, status)
        settings = web_dashboard.api_settings()
        self.assertEqual(settings["MAX_CONCURRENT_POSITIONS"], settings["max_concurrent_positions"])
        self.assertEqual(settings["MIN_ATR15_PCT"], settings["min_atr15_pct"])
        self.assertIn("RTH_START_CT", settings)
        with self.assertRaises(HTTPException):
            web_dashboard.api_report("../settings.json")
        with self.assertRaises(HTTPException):
            web_dashboard.api_report("eod_1999-01-01.png")

    def test_dashboard_template_wires_atr_floor(self):
        html = (
            Path(__file__).resolve().parent.parent / "templates" / "index.html"
        ).read_text(encoding="utf-8")
        self.assertIn('id="minAtr15Pct"', html)
        self.assertIn("MIN_ATR15_PCT", html)
        self.assertIn("atr15_pct", html)
        self.assertIn("ATR15% floor OFF", html)


if __name__ == "__main__":
    unittest.main()
