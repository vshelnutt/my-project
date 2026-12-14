"""CME session hours, reset window, and anti-repaint bar selection."""

import unittest
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from data_fetcher import (
    ET,
    drop_placeholder_bars,
    exchange_session_open,
    in_hmds_reset_window,
    market_is_open,
    resample_ohlc,
    subscription_frozen_seconds,
)
from signals import bar_is_forming, evaluate_frame, format_status_table, select_bar_index


def _bars(timestamps, price):
    return pd.DataFrame(
        {
            "date": pd.to_datetime(timestamps, utc=True),
            "open": price,
            "high": price,
            "low": price,
            "close": price,
        }
    )


class SessionTests(unittest.TestCase):
    def test_placeholder_bars_are_removed(self):
        frame = _bars(
            ["2026-12-04 15:00:00+00:00", "2026-12-04 15:01:00+00:00", "2026-12-04 15:02:00+00:00"],
            [10.0, 10.0, 11.0],
        )
        frame["volume"] = [100, 0, 50]
        frame["barCount"] = [2, 0, 1]
        cleaned = drop_placeholder_bars(frame)
        self.assertEqual(list(cleaned["close"]), [10.0, 11.0])

    def test_resample_uses_the_same_prints(self):
        dates = pd.date_range("2026-12-04 15:00", periods=6, freq="1min", tz="UTC")
        prices = [10, 11, 12, 13, 9, 14]
        frame = _bars(dates, prices)
        frame["high"] = [p + 1 for p in prices]
        frame["low"] = [p - 1 for p in prices]
        grouped = resample_ohlc(frame, 3)
        self.assertEqual(len(grouped), 2)
        self.assertEqual(grouped["open"].iloc[0], 10)
        self.assertEqual(grouped["high"].iloc[0], 13)
        self.assertEqual(grouped["low"].iloc[0], 9)
        self.assertEqual(grouped["close"].iloc[0], 12)
        self.assertEqual(grouped["open"].iloc[1], 13)
        self.assertEqual(grouped["close"].iloc[1], 14)

    def test_reset_window_and_market_hours(self):
        def et(hour, minute, weekday_date):
            return datetime(weekday_date[0], weekday_date[1], weekday_date[2], hour, minute, tzinfo=ET)

        wed = (2026, 12, 2)  # Wednesday
        fri = (2026, 12, 4)
        sat = (2026, 12, 5)
        sun = (2026, 12, 6)
        self.assertFalse(in_hmds_reset_window(et(20, 29, wed)))
        self.assertTrue(in_hmds_reset_window(et(20, 30, wed)))
        self.assertTrue(in_hmds_reset_window(et(21, 29, wed)))
        self.assertFalse(in_hmds_reset_window(et(21, 30, wed)))
        self.assertFalse(market_is_open(et(12, 0, sat)))
        self.assertFalse(market_is_open(et(17, 59, sun)))
        self.assertTrue(market_is_open(et(18, 0, sun)))
        self.assertTrue(market_is_open(et(16, 59, fri)))
        self.assertFalse(market_is_open(et(17, 0, fri)))
        self.assertTrue(market_is_open(et(3, 0, wed)))
        self.assertTrue(market_is_open(et(16, 59, wed)))
        self.assertFalse(market_is_open(et(17, 0, wed)))
        self.assertFalse(market_is_open(et(17, 59, wed)))
        self.assertTrue(market_is_open(et(18, 0, wed)))
        self.assertTrue(exchange_session_open("CME", et(10, 0, wed)))
        self.assertFalse(exchange_session_open("CME", et(17, 30, wed)))
        self.assertFalse(exchange_session_open("NONE", et(10, 0, wed)))


class FeedFreshnessTests(unittest.TestCase):
    def test_delayed_bars_stay_fresh_while_the_timestamp_advances(self):
        # 04:58 ET observed at 05:14 ET. Wall-clock lag is 16 minutes.
        # The old check cancelled this feed on every scan.
        old = pd.Timestamp("2026-12-07 09:58:00+00:00")
        newer = old + pd.Timedelta(minutes=1)
        frozen, progress = subscription_frozen_seconds(
            old,
            minutes=1,
            session_open=True,
            in_reset=False,
            progress=None,
            now=1000.0,
        )
        self.assertIsNone(frozen)
        frozen, progress = subscription_frozen_seconds(
            newer,
            minutes=1,
            session_open=True,
            in_reset=False,
            progress=progress,
            now=1060.0,
        )
        self.assertIsNone(frozen)
        self.assertIsNotNone(progress)

    def test_unchanged_bar_is_stale_only_after_the_freeze_limit(self):
        bar = pd.Timestamp("2026-12-07 09:58:00+00:00")
        frozen, progress = subscription_frozen_seconds(
            bar,
            minutes=1,
            session_open=True,
            in_reset=False,
            progress=None,
            now=1000.0,
        )
        self.assertIsNone(frozen)
        # 1-minute limit is 3 minutes plus 90 seconds.
        frozen, progress = subscription_frozen_seconds(
            bar,
            minutes=1,
            session_open=True,
            in_reset=False,
            progress=progress,
            now=1269.0,
        )
        self.assertIsNone(frozen)
        frozen, _progress = subscription_frozen_seconds(
            bar,
            minutes=1,
            session_open=True,
            in_reset=False,
            progress=progress,
            now=1271.0,
        )
        self.assertGreater(frozen, 270)

    def test_closed_session_and_reset_window_are_not_refreshed(self):
        bar = pd.Timestamp("2026-12-07 09:58:00+00:00")
        progress = (int(bar.value), 0.0)
        frozen, _progress = subscription_frozen_seconds(
            bar,
            minutes=1,
            session_open=False,
            in_reset=False,
            progress=progress,
            now=99999.0,
        )
        self.assertIsNone(frozen)
        frozen, _progress = subscription_frozen_seconds(
            None,
            minutes=1,
            session_open=True,
            in_reset=True,
            progress=None,
            now=1000.0,
        )
        self.assertIsNone(frozen)

    def test_empty_feed_is_stale_while_the_session_is_open(self):
        frozen, _progress = subscription_frozen_seconds(
            None,
            minutes=1,
            session_open=True,
            in_reset=False,
            progress=None,
            now=1000.0,
        )
        self.assertEqual(frozen, 0.0)


class BarIndexTests(unittest.TestCase):
    def test_select_bar_index_matches_pine_realtime_rule(self):
        self.assertEqual(select_bar_index(1, True), -1)
        self.assertEqual(select_bar_index(1, False), -1)
        self.assertEqual(select_bar_index(3, True), -2)
        self.assertEqual(select_bar_index(5, True), -2)
        self.assertEqual(select_bar_index(5, False), -1)

    def test_evaluate_live_versus_closed(self):
        dates = pd.date_range("2026-12-04 14:00", periods=40, freq="1min", tz="UTC")
        prices = [100 + i * 0.1 for i in range(len(dates))]
        frame = _bars(dates, prices)
        live_now = dates[-1] + pd.Timedelta(seconds=20)
        self.assertTrue(bar_is_forming(dates[-1], 1, now=live_now))
        live = evaluate_frame(frame, 1, now=live_now)
        higher = evaluate_frame(frame, 5, now=live_now)
        self.assertEqual(live["bar"], frame["date"].iloc[-1])
        self.assertEqual(higher["bar"], frame["date"].iloc[-2])
        self.assertEqual(live["bars"], len(frame))

        closed_now = dates[-1] + pd.Timedelta(minutes=10)
        closed = evaluate_frame(frame, 5, now=closed_now)
        self.assertEqual(closed["bar"], frame["date"].iloc[-1])

    def test_status_table_renders_missing_cells(self):
        rows = [
            {
                "symbol": "SPY",
                "rsi": {1: 31.2, 3: None, 5: 44.0},
                "bar": {
                    1: pd.Timestamp("2026-12-04 01:21:00+00:00"),
                    3: None,
                    5: pd.Timestamp("2026-12-04 01:15:00+00:00"),
                },
                "close": {1: 700.0, 3: None, 5: 700.0},
                "bars": {1: 1000, 3: 0, 5: 800},
                "signal": "",
            }
        ]
        text = format_status_table(rows, generated_at=datetime(2026, 12, 3, 23, 21, tzinfo=ET))
        self.assertIn("SPY", text)
        self.assertIn("31.20", text)
        self.assertIn("20:21 ET", text)
        self.assertIn("1m = live bar", text)


class TimezoneSanity(unittest.TestCase):
    def test_zone_is_new_york(self):
        self.assertEqual(ET.key, "America/New_York")
        self.assertEqual(ZoneInfo("America/New_York").key, ET.key)


if __name__ == "__main__":
    unittest.main()
