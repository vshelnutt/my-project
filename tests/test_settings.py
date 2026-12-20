"""Settings reload, percent brackets, and the dashboard snapshot. No broker socket."""

import tempfile
import unittest
from pathlib import Path

from config import SYMBOLS, TRADE_SYMBOLS, display_name
from settings_store import (
    assemble_state,
    coerce_settings,
    consume_flatten,
    load_settings,
    request_flatten,
    save_settings,
    validate_settings,
)
from trader import bracket_prices, dollars_from_percent


class SettingsTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "settings.json"
        self.flatten = Path(self.directory.name) / "flatten_request.json"

    def tearDown(self):
        self.directory.cleanup()

    def test_missing_file_is_safe_defaults(self):
        loaded = load_settings(self.path)
        self.assertFalse(loaded["ENABLE_AUTO_TRADE"])
        self.assertEqual(
            set(loaded),
            {
                "RSI_OVERSOLD",
                "RSI_OVERBOUGHT",
                "ENABLE_AUTO_TRADE",
                "MAX_SHARES_PER_TRADE",
                "order_qty",
                "STOP_LOSS_PCT",
                "stop_pct",
                "TAKE_PROFIT_PCT",
                "target_pct",
                "TRAIL_PCT",
                "trail_pct",
                "trailing_pct",
                "MAX_DAILY_LOSS",
                "MAX_DAILY_LOSS_USD",
                "max_daily_loss_usd",
                "max_daily_loss",
                "STRATEGY_MODE",
                "strategy_mode",
                "TREND_ADX_MIN",
                "trend_adx_min",
                "MAX_ACCOUNT_DRAWDOWN_PCT",
                "max_account_drawdown_pct",
                "MAX_CONCURRENT_POSITIONS",
                "max_concurrent_positions",
                "MAX_CONCURRENT_SAME_SIDE",
                "max_concurrent_same_side",
                "COOLDOWN_LOSS_MINUTES",
                "cooldown_loss_minutes",
                "cooldown_after_loss_minutes",
                "COOLDOWN_WIN_MINUTES",
                "cooldown_win_minutes",
                "cooldown_after_win_minutes",
                "RTH_START_CT",
                "rth_start_ct",
                "entry_window_start",
                "rth_entry_start",
                "RTH_END_CT",
                "rth_end_ct",
                "entry_window_end",
                "rth_entry_end",
                "OPEN_BLACKOUT_START_CT",
                "open_blackout_start_ct",
                "blackout_start_ct",
                "OPEN_BLACKOUT_END_CT",
                "open_blackout_end_ct",
                "blackout_end_ct",
                "EMA_SLOPE_ATR_MULTIPLIER",
                "ema_slope_atr_multiplier",
                "ema_slope_multiplier",
                "slope_atr_multiplier",
                "ADX15_MAX_THRESHOLD",
                "adx15_max_threshold",
                "adx15_max",
                "adx_max_threshold",
                "MIN_ATR15_PCT",
                "min_atr15_pct",
                "atr15_min_pct",
                "min_atr15_percent",
                "SESSION_WINDOWS",
                "session_windows",
                "entry_session_windows",
                "ENABLE_EMA_SLOPE_FILTER",
                "enable_ema_slope_filter",
                "ENABLE_DYNAMIC_TP2",
                "enable_dynamic_tp2",
                "dynamic_tp2",
                "MR_REQUIRE_3INDEX_CONFLUENCE",
                "mr_require_3index_confluence",
                "SYMBOL_OVERRIDES",
                "symbol_overrides",
                "ACTIVE_SYMBOLS",
                "active_symbols",
                "DISCORD_WEBHOOK_URL",
                "discord_webhook_url",
                "discord_webhook",
            },
        )
        self.assertEqual(loaded["RSI_OVERSOLD"], 30)
        self.assertEqual(loaded["RSI_OVERBOUGHT"], 70)
        self.assertEqual(loaded["MAX_SHARES_PER_TRADE"], 3)
        self.assertEqual(loaded["order_qty"], 3)
        self.assertEqual(loaded["STOP_LOSS_PCT"], 0.12)
        self.assertEqual(loaded["stop_pct"], 0.12)
        self.assertEqual(loaded["TAKE_PROFIT_PCT"], 0.24)
        self.assertEqual(loaded["target_pct"], 0.24)
        self.assertEqual(loaded["TRAIL_PCT"], 0.12)
        self.assertEqual(loaded["trail_pct"], 0.12)
        self.assertEqual(loaded["MAX_DAILY_LOSS"], 750)
        self.assertEqual(loaded["MAX_DAILY_LOSS_USD"], 750)
        self.assertEqual(loaded["STRATEGY_MODE"], "mr_only")  # config fallback
        self.assertEqual(loaded["TREND_ADX_MIN"], 30.0)
        self.assertEqual(loaded["MAX_ACCOUNT_DRAWDOWN_PCT"], 15.0)
        self.assertEqual(loaded["max_account_drawdown_pct"], 15.0)
        self.assertEqual(loaded["MAX_CONCURRENT_POSITIONS"], 3)
        self.assertEqual(loaded["max_concurrent_positions"], 3)
        self.assertEqual(loaded["MAX_CONCURRENT_SAME_SIDE"], 1)
        self.assertEqual(loaded["max_concurrent_same_side"], 1)
        self.assertEqual(loaded["COOLDOWN_LOSS_MINUTES"], 20)
        self.assertEqual(loaded["COOLDOWN_WIN_MINUTES"], 5)
        self.assertEqual(loaded["RTH_START_CT"], "08:45")
        self.assertEqual(loaded["RTH_END_CT"], "14:55")
        self.assertEqual(loaded["OPEN_BLACKOUT_START_CT"], "08:30")
        self.assertEqual(loaded["OPEN_BLACKOUT_END_CT"], "08:50")
        self.assertEqual(loaded["open_blackout_start_ct"], "08:30")
        self.assertEqual(loaded["ADX15_MAX_THRESHOLD"], 0.0)
        self.assertEqual(loaded["MIN_ATR15_PCT"], 0.0)
        self.assertEqual(loaded["min_atr15_pct"], 0.0)
        self.assertEqual(loaded["SESSION_WINDOWS"], [])
        self.assertTrue(loaded["ENABLE_EMA_SLOPE_FILTER"])
        self.assertTrue(loaded["ENABLE_DYNAMIC_TP2"])
        self.assertFalse(loaded["MR_REQUIRE_3INDEX_CONFLUENCE"])  # config fallback off
        self.assertEqual(loaded["SYMBOL_OVERRIDES"], {})
        self.assertEqual(loaded["ACTIVE_SYMBOLS"], [])  # empty = all enabled
        self.assertEqual(loaded["EMA_SLOPE_ATR_MULTIPLIER"], 0.2)
        self.assertEqual(loaded["ema_slope_atr_multiplier"], 0.2)
        self.assertEqual(loaded["slope_atr_multiplier"], 0.2)
        self.assertEqual(loaded["discord_webhook_url"], "")
        self.assertTrue(self.path.is_file())

    def test_bad_auto_trade_flag_stays_off(self):
        self.path.write_text('{"ENABLE_AUTO_TRADE": "yes-please"}', encoding="utf-8")
        self.assertFalse(load_settings(self.path)["ENABLE_AUTO_TRADE"])
        self.assertFalse(coerce_settings({"ENABLE_AUTO_TRADE": "nope"})["ENABLE_AUTO_TRADE"])

    def test_regime_defaults_aliases_and_trail_zero(self):
        loaded = coerce_settings(
            {
                "adx15_max": 20,
                "atr15_min_pct": 0.15,
                "session_windows": "08:50-11:30,13:30-14:45",
                "enable_ema_slope_filter": False,
                "dynamic_tp2": False,
                "TRAIL_PCT": 0,
            }
        )
        self.assertEqual(loaded["ADX15_MAX_THRESHOLD"], 20.0)
        self.assertEqual(loaded["adx_max_threshold"], 20.0)
        self.assertEqual(loaded["MIN_ATR15_PCT"], 0.15)
        self.assertEqual(loaded["min_atr15_pct"], 0.15)
        self.assertEqual(loaded["atr15_min_pct"], 0.15)
        self.assertEqual(loaded["min_atr15_percent"], 0.15)
        self.assertEqual(
            loaded["SESSION_WINDOWS"], [["08:50", "11:30"], ["13:30", "14:45"]]
        )
        self.assertFalse(loaded["ENABLE_EMA_SLOPE_FILTER"])
        self.assertFalse(loaded["ENABLE_DYNAMIC_TP2"])
        self.assertEqual(loaded["TRAIL_PCT"], 0.0)
        self.assertEqual(loaded["trail_pct"], 0.0)
        base = coerce_settings({})
        self.assertEqual(base["MIN_ATR15_PCT"], 0.0)
        cleaned = validate_settings({**base, "TRAIL_PCT": 0.0, "MIN_ATR15_PCT": 0.0})
        self.assertEqual(cleaned["TRAIL_PCT"], 0.0)
        self.assertEqual(cleaned["MIN_ATR15_PCT"], 0.0)
        with self.assertRaises(ValueError):
            validate_settings({**base, "MIN_ATR15_PCT": 6})
        with self.assertRaises(ValueError):
            validate_settings({**base, "MIN_ATR15_PCT": -0.1})
        with self.assertRaises(ValueError):
            validate_settings({**base, "SESSION_WINDOWS": [["11:30", "08:50"]]})
        with self.assertRaises(ValueError):
            validate_settings({**base, "SESSION_WINDOWS": "not-a-window"})

    def test_3index_confluence_flag_aliases_and_strict(self):
        self.assertFalse(coerce_settings({})["MR_REQUIRE_3INDEX_CONFLUENCE"])
        on = coerce_settings({"MR_REQUIRE_3INDEX_CONFLUENCE": True})
        self.assertTrue(on["MR_REQUIRE_3INDEX_CONFLUENCE"])
        self.assertTrue(on["mr_require_3index_confluence"])
        alias_only = coerce_settings({"mr_require_3index_confluence": True})
        self.assertTrue(alias_only["MR_REQUIRE_3INDEX_CONFLUENCE"])
        self.assertFalse(
            coerce_settings({"mr_require_3index_confluence": False})[
                "MR_REQUIRE_3INDEX_CONFLUENCE"
            ]
        )
        base = coerce_settings({})
        cleaned = validate_settings({**base, "MR_REQUIRE_3INDEX_CONFLUENCE": True})
        self.assertTrue(cleaned["MR_REQUIRE_3INDEX_CONFLUENCE"])
        with self.assertRaises(ValueError):
            validate_settings({**base, "MR_REQUIRE_3INDEX_CONFLUENCE": "yes-please"})
        saved = save_settings({"MR_REQUIRE_3INDEX_CONFLUENCE": True}, self.path)
        self.assertTrue(saved["MR_REQUIRE_3INDEX_CONFLUENCE"])
        self.assertTrue(load_settings(self.path)["MR_REQUIRE_3INDEX_CONFLUENCE"])

    def test_save_roundtrip_and_reject_crossed_thresholds(self):
        saved = save_settings(
            {
                "RSI_OVERSOLD": 25,
                "RSI_OVERBOUGHT": 75,
                "UNUSED_FLAG": True,
                "ENABLE_AUTO_TRADE": False,
                "MAX_SHARES_PER_TRADE": 3,
                "STOP_LOSS_PCT": 0.25,
                "TAKE_PROFIT_PCT": 0.5,
                "MAX_DAILY_LOSS": 250,
            },
            self.path,
        )
        self.assertEqual(load_settings(self.path)["MAX_SHARES_PER_TRADE"], 3)
        self.assertNotIn("UNUSED_FLAG", saved)
        self.assertFalse(saved["ENABLE_AUTO_TRADE"])
        with self.assertRaises(ValueError):
            validate_settings({**saved, "RSI_OVERSOLD": 80, "RSI_OVERBOUGHT": 70})

    def test_lowercase_aliases_drive_canonical_values(self):
        # order_qty is locked to exactly 3: a coerced 2 comes back as 3.
        loaded = coerce_settings({"order_qty": 2, "stop_pct": 0.12, "target_pct": 0.24, "trail_pct": 0.10})
        self.assertEqual(loaded["MAX_SHARES_PER_TRADE"], 3)
        self.assertEqual(loaded["order_qty"], 3)
        self.assertEqual(loaded["STOP_LOSS_PCT"], 0.12)
        self.assertEqual(loaded["TAKE_PROFIT_PCT"], 0.24)
        self.assertEqual(loaded["TRAIL_PCT"], 0.10)
        with self.assertRaises(ValueError):
            save_settings({"order_qty": 4, "trail_pct": 0.15}, self.path)
        saved = save_settings({"order_qty": 3, "trail_pct": 0.15}, self.path)
        self.assertEqual(saved["MAX_SHARES_PER_TRADE"], 3)
        self.assertEqual(saved["TRAIL_PCT"], 0.15)
        self.assertEqual(load_settings(self.path)["order_qty"], 3)

    def test_order_qty_locked_to_three_when_toggling_concurrent_to_two_max(self):
        # Regression: toggling MAX_CONCURRENT_POSITIONS to 2 Max must
        # never change/divide order_qty; it stays locked at 3.
        saved = save_settings({"MAX_CONCURRENT_POSITIONS": 2}, self.path)
        self.assertEqual(saved["MAX_CONCURRENT_POSITIONS"], 2)
        self.assertEqual(saved["max_concurrent_positions"], 2)
        self.assertEqual(saved["MAX_SHARES_PER_TRADE"], 3)
        self.assertEqual(saved["order_qty"], 3)
        loaded = load_settings(self.path)
        self.assertEqual(loaded["MAX_CONCURRENT_POSITIONS"], 2)
        self.assertEqual(loaded["MAX_SHARES_PER_TRADE"], 3)
        # Any other saved quantity is rejected outright.
        with self.assertRaises(ValueError):
            save_settings({"order_qty": 1}, self.path)
        with self.assertRaises(ValueError):
            validate_settings({**coerce_settings({}), "MAX_SHARES_PER_TRADE": 1})
        # And a stale on-disk 1 coerces back to the locked 3 on load.
        self.path.write_text('{"MAX_SHARES_PER_TRADE": 1, "MAX_CONCURRENT_POSITIONS": 2}', encoding="utf-8")
        loaded = load_settings(self.path)
        self.assertEqual(loaded["MAX_SHARES_PER_TRADE"], 3)
        self.assertEqual(loaded["order_qty"], 3)
        self.assertEqual(loaded["MAX_CONCURRENT_POSITIONS"], 2)

    def test_max_concurrent_same_side_default_alias_and_validation(self):
        # Default 1: at most one index open per direction (basket cap).
        self.assertEqual(coerce_settings({})["MAX_CONCURRENT_SAME_SIDE"], 1)
        self.assertEqual(coerce_settings({})["max_concurrent_same_side"], 1)
        saved = save_settings({"max_concurrent_same_side": 2}, self.path)
        self.assertEqual(saved["MAX_CONCURRENT_SAME_SIDE"], 2)
        self.assertEqual(saved["max_concurrent_same_side"], 2)
        self.assertEqual(load_settings(self.path)["MAX_CONCURRENT_SAME_SIDE"], 2)
        # Strict saves reject out-of-range / fractional caps.
        for bad in (4, -1, 1.5):
            with self.assertRaises(ValueError):
                save_settings({"MAX_CONCURRENT_SAME_SIDE": bad}, self.path)
        # Coerce/load falls back to the default 1 instead of raising.
        self.assertEqual(coerce_settings({"MAX_CONCURRENT_SAME_SIDE": 4})["MAX_CONCURRENT_SAME_SIDE"], 1)
        self.assertEqual(coerce_settings({"MAX_CONCURRENT_SAME_SIDE": 1.5})["MAX_CONCURRENT_SAME_SIDE"], 1)
        self.path.write_text('{"MAX_CONCURRENT_SAME_SIDE": 3}', encoding="utf-8")
        self.assertEqual(load_settings(self.path)["MAX_CONCURRENT_SAME_SIDE"], 3)

    def test_flatten_request_is_one_shot(self):
        request_flatten(self.flatten)
        self.assertTrue(self.flatten.is_file())
        self.assertTrue(consume_flatten(self.flatten))
        self.assertFalse(self.flatten.exists())
        self.assertFalse(consume_flatten(self.flatten))

    def test_percent_distance_preserves_dollar_brackets_at_500(self):
        stop = dollars_from_percent(500, 0.05)
        target = dollars_from_percent(500, 0.10)
        self.assertAlmostEqual(stop, 0.25)
        self.assertAlmostEqual(target, 0.50)
        self.assertEqual(
            bracket_prices("BUY", 500, stop_dollars=stop, target_dollars=target),
            (500.02, 500.50, 499.75),
        )
        self.assertEqual(bracket_prices("BUY", 100), (100.02, 100.50, 99.75))
        # Tick 0.25 needs an explicit larger target: the halved $0.50 default
        # TP collides with the 2-tick ($0.50) entry offset, so geometry fails.
        self.assertIsNone(bracket_prices("BUY", 100, tick=0.25))
        self.assertEqual(
            bracket_prices("BUY", 100, tick=0.25, stop_dollars=0.50, target_dollars=1.00),
            (100.50, 101.00, 99.50),
        )

    def test_tiered_bracket_description_mirrors_three_leg_split(self):
        from web_dashboard import tiered_bracket_description

        self.assertEqual(tiered_bracket_description(3), "TP1 (1) -> TP2 (1M 50 EMA) -> Runner Trail (1)")
        self.assertEqual(tiered_bracket_description(4), "TP1 (1) -> TP2 (1M 50 EMA) -> Runner Trail (2)")
        self.assertEqual(tiered_bracket_description(2), "TP1 (1) -> TP2 (1M 50 EMA) -> Runner Trail (0)")
        self.assertEqual(tiered_bracket_description(None), "TP1 (1) -> TP2 (1M 50 EMA) -> Runner Trail (1)")

    def test_labels_map_to_cme_roots(self):
        self.assertEqual(set(SYMBOLS), {"SPY", "QQQ", "IWM"})
        self.assertEqual(SYMBOLS["SPY"], "MES")
        self.assertEqual(SYMBOLS["QQQ"], "MNQ")
        self.assertEqual(SYMBOLS["IWM"], "M2K")
        self.assertEqual(TRADE_SYMBOLS, ["SPY", "QQQ", "IWM"])
        self.assertEqual(display_name("MES"), "SPY")
        self.assertEqual(display_name("MNQ"), "QQQ")
        self.assertEqual(display_name("M2K"), "IWM")
        self.assertEqual(display_name("SPY"), "SPY")
        self.assertIsNone(display_name("XYZ"))

    def test_active_positions_from_live_position_and_price(self):
        from web_dashboard import build_active_positions

        state = {
            "symbols": {"SPY": {"price": {"1": 6010.0}}},
            "paper": {"positions": [{"symbol": "SPY", "qty": 2.0, "avg_cost": 6000.0}]},
            "settings": {"STOP_LOSS_PCT": 0.12, "TAKE_PROFIT_PCT": 0.24},
        }
        active = build_active_positions(state)
        self.assertEqual(set(active), {"SPY"})
        row = active["SPY"]
        self.assertEqual(row["side"], "LONG")
        self.assertEqual(row["qty_open"], 2)
        self.assertEqual(row["entry_price"], 6000.0)
        self.assertEqual(row["stage"], "INITIAL")
        # (6010-6000) * 2 contracts * $5/pt (MES) = $100
        self.assertEqual(row["unrealized_pnl"], 100.0)
        self.assertEqual(row["tp1"], 6007.25)
        self.assertEqual(row["tp2"], 6014.5)
        self.assertEqual(row["stop_price"], 5992.75)

    def test_active_positions_prefers_scanner_stage_and_levels(self):
        from web_dashboard import build_active_positions

        state = {
            "symbols": {"QQQ": {"price": {"1": 19990.0}}},
            "paper": {
                "positions": [{"symbol": "QQQ", "qty": -1.0, "avg_cost": 20000.0}],
                "active_positions": {
                    "QQQ": {
                        "side": "SHORT", "qty_open": 1, "entry_price": 20000.0,
                        "unrealized_pnl": None, "stage": "RUNNER TRAIL",
                        "tp1": 19952.0, "tp2": 19904.0, "stop_price": 20000.0,
                    }
                },
            },
            "settings": {"STOP_LOSS_PCT": 0.12, "TAKE_PROFIT_PCT": 0.24},
        }
        row = build_active_positions(state)["QQQ"]
        self.assertEqual(row["stage"], "RUNNER TRAIL")
        self.assertEqual(row["qty_open"], 1)
        self.assertEqual(row["stop_price"], 20000.0)
        # SHORT: (20000-19990) * 1 * $2/pt (MNQ) = $20
        self.assertEqual(row["unrealized_pnl"], 20.0)

    def test_active_positions_empty_when_flat(self):
        from web_dashboard import build_active_positions

        self.assertEqual(build_active_positions({"paper": {"positions": []}}), {})

    def test_active_positions_never_phantom_when_ibkr_flat(self):
        # Scanner state claims qty_open=2 (stale local remaining after a
        # TP1), but live IBKR paper.positions is flat: the card must
        # disappear entirely rather than echo the phantom quantity/PnL.
        from web_dashboard import build_active_positions

        state = {
            "symbols": {"QQQ": {"price": {"1": 26116.75}}},
            "paper": {
                "positions": [],
                "active_positions": {
                    "QQQ": {
                        "side": "LONG", "qty_open": 2, "entry_price": 26086.0,
                        "unrealized_pnl": 123.0, "stage": "TP1 HIT",
                        "tp1": 26116.75, "tp2": 26148.0, "stop_price": 26054.25,
                    }
                },
            },
            "settings": {"STOP_LOSS_PCT": 0.12, "TAKE_PROFIT_PCT": 0.24},
        }
        self.assertEqual(build_active_positions(state), {})

    def test_active_positions_qty_and_pnl_mirror_live_qty(self):
        # Stale scanner qty_open=3 vs live IBKR qty=2 (post-TP1): the
        # card shows the LIVE 2 and UnrealizedPnL computed on 2.
        from web_dashboard import build_active_positions

        state = {
            "symbols": {"SPY": {"price": {"1": 6010.0}}},
            "paper": {
                "positions": [{"symbol": "SPY", "qty": 2.0, "avg_cost": 6000.0}],
                "active_positions": {
                    "SPY": {
                        "side": "LONG", "qty_open": 3, "entry_price": 6000.0,
                        "unrealized_pnl": None, "stage": "INITIAL",
                        "tp1": 6007.25, "tp2": 6014.5, "stop_price": 5992.75,
                    }
                },
            },
            "settings": {"STOP_LOSS_PCT": 0.12, "TAKE_PROFIT_PCT": 0.24},
        }
        row = build_active_positions(state)["SPY"]
        self.assertEqual(row["qty_open"], 2)
        # (6010-6000) * 2 * $5 (MES) = $100 on the live qty, not $150.
        self.assertEqual(row["unrealized_pnl"], 100.0)

    def test_snapshot_keeps_the_three_labels(self):
        rows = [
            {
                "symbol": symbol,
                "rsi": {"1": 31.2, "3": None, "5": 80},
                "price": {"1": 100.5},
                "bar": {},
                "signal": "",
                "local_symbol": {"SPY": "MESZ6", "QQQ": "MNQZ6", "IWM": "M2KZ6"}[symbol],
            }
            for symbol in ("SPY", "QQQ", "IWM")
        ]
        state = assemble_state(
            rows=rows,
            recent_alerts=[{"type": "SPY TTF OVERSOLD", "symbol": "SPY"}],
            paper={"connected": False, "daily_pnl": None, "positions": [], "fills": []},
            settings=coerce_settings({}),
            ibkr={"connected": False, "host": "127.0.0.1", "port": 4001},
            generated_at="2026-12-04 00:02:00 ET",
        )
        self.assertEqual(list(state["symbols"]), ["SPY", "QQQ", "IWM"])
        self.assertEqual(state["symbols"]["SPY"]["local_symbol"], "MESZ6")
        self.assertEqual(state["symbols"]["QQQ"]["local_symbol"], "MNQZ6")
        self.assertEqual(state["symbols"]["IWM"]["local_symbol"], "M2KZ6")
        self.assertEqual(state["symbols"]["IWM"]["rsi"]["5"], 80)
        self.assertFalse(state["auto_trade"])
        self.assertEqual(state["paper_port"], 4002)


if __name__ == "__main__":
    unittest.main()
