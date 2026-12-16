"""1-minute trendline geometry, the TTF gate, and the bounce cooldown."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from alerts import format_trendline_alert
from settings_store import assemble_state, coerce_settings
from trendline_bounce import (
    TrendlineRouter,
    _ns,
    bounce_bar,
    _breaks_line,
    build_structure,
    closed_bars,
    contiguous_start,
    discover_episode,
    evaluate_symbol,
    last_closed_index,
    latest_alerts,
    project_price,
    wilder_atr,
)


def _frame(start, minutes, rows):
    dates = [pd.Timestamp(start) + pd.Timedelta(minutes=minutes * i) for i in range(len(rows))]
    return pd.DataFrame(
        {
            "date": dates,
            "open": [row[0] for row in rows],
            "high": [row[1] for row in rows],
            "low": [row[2] for row in rows],
            "close": [row[3] for row in rows],
        }
    )


def _ohlc(start, minutes, count, price=100.0):
    dates = pd.date_range(start, periods=count, freq=f"{minutes}min", tz="UTC")
    return pd.DataFrame(
        {
            "date": dates,
            "open": price,
            "high": price + 1,
            "low": price - 1,
            "close": price,
        }
    )


class GeometryTests(unittest.TestCase):
    def test_atr_seed_matches_the_simple_average(self):
        high = np.array([11.0, 12.0, 11.0, 13.0, 12.0])
        low = np.array([9.0, 10.0, 9.0, 10.0, 10.0])
        close = np.array([10.0, 10.0, 10.0, 10.0, 11.0])
        atr = wilder_atr(high, low, close, period=3)
        self.assertTrue(np.isnan(atr[2]))
        self.assertAlmostEqual(atr[3], 7.0 / 3.0)
        self.assertAlmostEqual(atr[4], 20.0 / 9.0)

    def test_projection_and_closed_bar_lookup(self):
        self.assertEqual(project_price(0, 100.0, 180, 103.0, 360), 106.0)
        self.assertIsNone(project_price(5, 1.0, 5, 2.0, 9))
        opens = pd.to_datetime(
            ["2026-12-10 15:00", "2026-12-10 15:03", "2026-12-10 15:06"], utc=True
        ).astype("int64").to_numpy()
        at = lambda text: _ns(pd.Timestamp(text))
        self.assertEqual(last_closed_index(opens, 3, at("2026-12-10 15:02+00:00")), -1)
        self.assertEqual(last_closed_index(opens, 3, at("2026-12-10 15:04+00:00")), 0)
        self.assertEqual(last_closed_index(opens, 3, at("2026-12-10 15:06+00:00")), 1)

    def test_anchor_waits_for_one_bar_on_the_right(self):
        start = "2026-12-10 15:00+00:00"
        lows = [10, 9, 8, 9, 10, 11, 12, 9, 10]
        rows = [(value, value + 2, value, 20) for value in lows]
        episode = _ns(pd.Timestamp("2026-12-10 15:05+00:00"))
        early = build_structure(_frame(start, 1, rows[:-1]), "LONG", episode)
        ready = build_structure(_frame(start, 1, rows), "LONG", episode)
        self.assertEqual(early["status"], "waiting")
        self.assertEqual(early["anchor1"]["price"], 8)
        self.assertEqual(ready["status"], "line")
        self.assertEqual(ready["anchor1"]["price"], 8)
        self.assertEqual(ready["anchor2"]["price"], 9)

    def test_lower_swing_or_a_close_through_the_line_clears_it(self):
        start = "2026-12-10 15:00+00:00"
        episode = _ns(pd.Timestamp("2026-12-10 15:05+00:00"))
        failed = [10, 9, 8, 9, 10, 11, 12, 7, 10]
        rows = [(value, value + 2, value, 20) for value in failed]
        cleared = build_structure(_frame(start, 1, rows), "LONG", episode)
        self.assertEqual(cleared["status"], "cleared")

        held = [10, 9, 8, 9, 10, 11, 12, 9, 10]
        broken = [(value, value + 2, value, 20) for value in held] + [(1, 2, 0, 1)]
        self.assertEqual(build_structure(_frame(start, 1, broken), "LONG", episode)["status"], "cleared")

    def test_a_shallow_pierce_keeps_the_line(self):
        self.assertFalse(_breaks_line("LONG", 99, 100, 10))
        self.assertTrue(_breaks_line("LONG", 97, 100, 10))
        self.assertFalse(_breaks_line("SHORT", 101, 100, 10))
        self.assertTrue(_breaks_line("SHORT", 103, 100, 10))
        self.assertTrue(_breaks_line("LONG", 99.9, 100, float("nan")))
        start = "2026-12-10 15:00+00:00"
        episode = _ns(pd.Timestamp("2026-12-10 15:05+00:00"))
        lows = [10, 9, 8, 9, 10, 11, 12, 9, 10]
        rows = [(value, value + 2, value, 20) for value in lows]
        with patch("trendline_bounce.wilder_atr", side_effect=lambda high, low, close, period=14: np.full(len(close), 10.0)):
            shallow = build_structure(_frame(start, 1, rows + [(9, 10, 8, 9)]), "LONG", episode)
            deep = build_structure(_frame(start, 1, rows + [(1, 2, 0, 1)]), "LONG", episode)
        self.assertEqual(shallow["status"], "line")
        self.assertEqual(deep["status"], "cleared")

    def test_bearish_line_uses_the_next_lower_high(self):
        start = "2026-12-10 15:00+00:00"
        episode = _ns(pd.Timestamp("2026-12-10 15:05+00:00"))
        highs = [10, 11, 12, 11, 10, 9, 8, 11, 10]
        rows = [(value - 2, value, value - 2, 0) for value in highs]
        built = build_structure(_frame(start, 1, rows), "SHORT", episode)
        self.assertEqual(built["status"], "line")
        self.assertEqual(built["anchor1"]["price"], 12)
        self.assertEqual(built["anchor2"]["price"], 11)

    def test_bounce_requires_a_tag_and_a_close_back_across_the_line(self):
        self.assertTrue(bounce_bar(direction="LONG", high=102, low=100.4, close=101.5, line=100, atr=10))
        self.assertTrue(bounce_bar(direction="LONG", high=110, low=97, close=105, line=100, atr=10))
        self.assertFalse(bounce_bar(direction="LONG", high=102, low=100.4, close=99, line=100, atr=10))
        self.assertFalse(bounce_bar(direction="LONG", high=110, low=94, close=105, line=100, atr=10))
        self.assertFalse(bounce_bar(direction="LONG", high=102, low=100.4, close=100, line=100, atr=10))
        self.assertTrue(bounce_bar(direction="SHORT", high=99.6, low=98, close=99, line=100, atr=10))
        self.assertTrue(bounce_bar(direction="SHORT", high=103, low=98, close=99, line=100, atr=10))
        self.assertFalse(bounce_bar(direction="SHORT", high=99.6, low=98, close=101, line=100, atr=10))
        self.assertFalse(bounce_bar(direction="SHORT", high=106, low=98, close=99, line=100, atr=10))

    def test_forming_bar_is_not_part_of_the_structure(self):
        start = pd.Timestamp("2026-12-10 15:00+00:00")
        frame = _ohlc(start, 3, 4)
        now = start + pd.Timedelta(minutes=10)
        self.assertTrue(now < start + pd.Timedelta(minutes=12))
        self.assertEqual(len(closed_bars(frame, 3, now)), 3)


class GateTests(unittest.TestCase):
    def test_episode_ignores_a_forming_higher_timeframe_bar(self):
        start = "2026-12-10 15:00+00:00"
        now = pd.Timestamp("2026-12-10 15:05:30+00:00")
        frame_1m = _ohlc(start, 1, 6)
        frame_3m = _ohlc(start, 3, 2)
        frame_5m = _ohlc(start, 5, 1)
        direction, _episode = discover_episode(
            frame_1m,
            np.full(6, 20.0),
            frame_3m,
            np.array([50.0, 20.0]),
            frame_5m,
            np.array([20.0]),
            30,
            70,
            now,
        )
        self.assertIsNone(direction)
        direction, episode = discover_episode(
            frame_1m,
            np.array([50.0, 50.0, 50.0, 50.0, 50.0, 20.0]),
            frame_3m,
            np.array([20.0, 90.0]),
            frame_5m,
            np.array([20.0]),
            30,
            70,
            now,
        )
        self.assertEqual(direction, "LONG")
        self.assertEqual(pd.Timestamp(episode, tz="UTC"), now)

    def test_contiguous_run_starts_at_the_first_bar_of_this_extreme(self):
        self.assertIsNone(contiguous_start([None, "LONG", None]))
        self.assertEqual(contiguous_start(["LONG", "LONG", "SHORT", "SHORT"]), 2)
        self.assertEqual(contiguous_start([None, "SHORT", "SHORT"]), 1)

    def test_short_history_draws_nothing(self):
        now = pd.Timestamp("2026-12-10 15:10+00:00")
        frame = _ohlc("2026-12-10 15:00+00:00", 1, 5)
        view, alerts = evaluate_symbol("SPY", frame, frame, frame, 30, 70, now)
        self.assertIsNone(view)
        self.assertEqual(alerts, [])


class AlertTests(unittest.TestCase):
    def _structure(self):
        start = _ns(pd.Timestamp("2026-12-10 15:00+00:00"))
        return {
            "status": "line",
            "direction": "LONG",
            "anchor1": {"index": 0, "epoch_ns": start, "price": 100.0},
            "anchor2": {"index": 1, "epoch_ns": start + 3 * 60 * 1_000_000_000, "price": 100.0, "confirmed_ns": start + 9 * 60 * 1_000_000_000},
        }

    def test_latest_closed_bar_alerts_and_a_forming_bar_does_not(self):
        structure = self._structure()
        bounce = _frame(
            "2026-12-10 15:10+00:00",
            1,
            [(100.5, 102.0, 100.2, 101.0)],
        )
        missed = _frame(
            "2026-12-10 15:10+00:00",
            1,
            [(100.5, 102.0, 100.2, 99.0)],
        )
        with patch("trendline_bounce.wilder_atr", side_effect=lambda high, low, close, period=14: np.full(len(close), 10.0)):
            self.assertEqual(latest_alerts("SPY", structure, bounce)[0]["timeframe"], 1)
            self.assertEqual(latest_alerts("SPY", structure, bounce)[0]["type"], "SPY TTF 1m TRENDLINE BOUNCE")
            self.assertEqual(latest_alerts("SPY", structure, missed), [])
            forming = _frame(
                "2026-12-10 15:09+00:00",
                1,
                [(100.0, 100.2, 99.0, 100.0), (100.5, 102.0, 100.2, 101.0)],
            )
            now = pd.Timestamp("2026-12-10 15:10:20+00:00")
            closed = closed_bars(forming, 1, now)
            self.assertEqual(latest_alerts("SPY", structure, closed), [])

    def test_router_fires_once_and_then_waits_three_bars(self):
        def alert(minute):
            return {
                "symbol": "QQQ",
                "timeframe": 1,
                "bar_time": pd.Timestamp(f"2026-12-10 15:{minute:02d}+00:00"),
                "type": "QQQ TTF 1m TRENDLINE BOUNCE",
            }

        router = TrendlineRouter()
        with patch("trendline_bounce.send_alert") as send:
            first = router.dispatch([alert(10)])
            same = router.dispatch([alert(10)])
            too_soon = router.dispatch([alert(13)])
            later = router.dispatch([alert(14)])
        self.assertEqual(len(first), 1)
        self.assertEqual(same, [])
        self.assertEqual(too_soon, [])
        self.assertEqual(len(later), 1)
        self.assertEqual(send.call_count, 2)

    def test_discord_text_keeps_the_equity_name_and_names_the_future(self):
        text = format_trendline_alert(
            {
                "symbol": "SPY",
                "timeframe": 1,
                "direction": "LONG",
                "ttf_state": "OVERSOLD",
                "trendline": 6010.25,
                "extreme": 6011.0,
                "atr": 4.2,
                "reference_price": 6012.5,
                "bar_time": pd.Timestamp("2026-12-10 15:04+00:00"),
            }
        )
        self.assertIn("**SPY TTF 1m TRENDLINE BOUNCE** (1m)", text)
        self.assertIn("TTF OVERSOLD", text)
        self.assertIn("Trendline 6010.25", text)
        self.assertIn("Low 6011.00", text)
        self.assertIn("ATR 4.20", text)
        self.assertIn("CME MES", text)

    def test_dashboard_state_keeps_the_line(self):
        state = assemble_state(
            rows=[
                {
                    "symbol": "SPY",
                    "rsi": {},
                    "price": {},
                    "bar": {},
                    "signal": "",
                    "trendline": {"status": "waiting", "active": True, "direction": "LONG"},
                }
            ],
            recent_alerts=[],
            paper={"connected": False, "daily_pnl": None, "positions": [], "fills": []},
            settings=coerce_settings({}),
            ibkr={"connected": False, "host": "127.0.0.1", "port": 4001},
            generated_at="2026-12-10 10:00:00 ET",
        )
        self.assertEqual(state["symbols"]["SPY"]["trendline"]["status"], "waiting")


if __name__ == "__main__":
    unittest.main()
