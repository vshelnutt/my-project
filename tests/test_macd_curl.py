"""MACD curl detection, the TTF gate, and the separate alert episode."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from alerts import format_alert, format_macd_alert
from macd_curl import (
    MacdCurlRouter,
    _ema,
    alerts_from_directions,
    calculate_macd,
    curl_matches,
    macd_snapshot,
)
from signals import ttf_directions


def _snap(**overrides):
    base = dict(
        macd=-0.20,
        prev_macd=-0.40,
        prev2_macd=-0.10,
        signal=-0.15,
        histogram=-0.05,
        prev_histogram=-0.25,
        prev2_histogram=-0.05,
        close=500.0,
        bar=pd.Timestamp("2026-12-08 05:00:00+00:00"),
    )
    base.update(overrides)
    return base


def _reading(rsi: float):
    return {"rsi": rsi}


class MacdMathTests(unittest.TestCase):
    def test_ema_uses_an_sma_seed(self):
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        ema = _ema(values, 3)
        self.assertTrue(np.isnan(ema[0]))
        self.assertTrue(np.isnan(ema[1]))
        self.assertAlmostEqual(ema[2], 2.0)
        self.assertAlmostEqual(ema[3], 3.0)
        self.assertAlmostEqual(ema[4], 4.0)

    def test_histogram_is_macd_minus_signal(self):
        prices = np.linspace(100, 110, 40)
        frame = pd.DataFrame({"close": prices})
        study = calculate_macd(frame)
        self.assertIsNotNone(study)
        last = study.dropna().iloc[-1]
        self.assertAlmostEqual(last["histogram"], last["macd"] - last["signal"])


class CurlTests(unittest.TestCase):
    def test_bullish_line_trough_and_bearish_line_peak(self):
        bullish = _snap(macd=-0.20, prev_macd=-0.40, prev2_macd=-0.10)
        self.assertTrue(curl_matches("LONG", bullish))
        self.assertFalse(curl_matches("SHORT", bullish))
        still_falling = _snap(
            macd=-0.50,
            prev_macd=-0.40,
            prev2_macd=-0.10,
            histogram=-0.40,
            prev_histogram=-0.20,
            prev2_histogram=-0.10,
        )
        self.assertFalse(curl_matches("LONG", still_falling))

        bearish = _snap(
            macd=0.20,
            prev_macd=0.40,
            prev2_macd=0.10,
            histogram=0.05,
            prev_histogram=0.25,
            prev2_histogram=0.05,
        )
        self.assertTrue(curl_matches("SHORT", bearish))
        self.assertFalse(curl_matches("LONG", bearish))

    def test_histogram_ticks_for_one_or_two_bars_only(self):
        falling_line = dict(macd=-0.50, prev_macd=-0.40, prev2_macd=-0.10)
        one = _snap(histogram=-0.10, prev_histogram=-0.30, prev2_histogram=-0.05, **falling_line)
        two = _snap(histogram=-0.10, prev_histogram=-0.20, prev2_histogram=-0.30, **falling_line)
        still_down = _snap(histogram=-0.40, prev_histogram=-0.20, prev2_histogram=-0.10, **falling_line)
        above = _snap(histogram=0.05, prev_histogram=-0.10, prev2_histogram=-0.20, **falling_line)
        self.assertTrue(curl_matches("LONG", one))
        self.assertTrue(curl_matches("LONG", two))
        self.assertFalse(curl_matches("LONG", still_down))
        self.assertFalse(curl_matches("LONG", above))

        rising_line = dict(macd=0.50, prev_macd=0.40, prev2_macd=0.10)
        down_one = _snap(histogram=0.10, prev_histogram=0.30, prev2_histogram=0.05, **rising_line)
        still_up = _snap(histogram=0.40, prev_histogram=0.20, prev2_histogram=0.10, **rising_line)
        self.assertTrue(curl_matches("SHORT", down_one))
        self.assertFalse(curl_matches("SHORT", still_up))


class ClosedBarTests(unittest.TestCase):
    def test_forming_bar_is_not_the_curl_bar(self):
        start = pd.Timestamp("2026-12-08 14:00:00+00:00")
        dates = [start + pd.Timedelta(minutes=i) for i in range(40)]
        close = np.linspace(100, 110, 40)
        close[-3] = 108.0
        close[-2] = 107.0
        close[-1] = 112.0
        frame = pd.DataFrame(
            {
                "date": dates,
                "open": close,
                "high": close + 0.1,
                "low": close - 0.1,
                "close": close,
            }
        )
        # 14:39 is the last bar. At 14:39:30 that bar is still forming.
        forming_now = dates[-1] + pd.Timedelta(seconds=30)
        closed_now = dates[-1] + pd.Timedelta(minutes=1)
        live = macd_snapshot(frame, 1, now=forming_now)
        closed = macd_snapshot(frame, 1, now=closed_now)
        self.assertEqual(live["bar"], dates[-2])
        self.assertEqual(closed["bar"], dates[-1])
        self.assertNotEqual(live["macd"], closed["macd"])


class GateTests(unittest.TestCase):
    def test_ttf_requires_every_timeframe(self):
        partial = {1: _reading(20), 3: _reading(25), 5: _reading(40)}
        full = {1: _reading(20), 3: _reading(25), 5: _reading(28)}
        overbought = {1: _reading(80), 3: _reading(75), 5: _reading(71)}
        self.assertEqual(ttf_directions(partial, 30, 70), [])
        self.assertEqual(ttf_directions(full, 30, 70), ["LONG"])
        self.assertEqual(ttf_directions(overbought, 30, 70), ["SHORT"])

    def test_curl_alerts_only_for_the_active_ttf_direction(self):
        bullish = _snap()
        alerts = alerts_from_directions("SPY", ["LONG"], {1: bullish, 3: None, 5: bullish})
        self.assertEqual([alert["timeframe"] for alert in alerts], [1, 5])
        self.assertTrue(all(alert["ttf_state"] == "OVERSOLD" for alert in alerts))
        self.assertEqual(alerts_from_directions("QQQ", [], {1: bullish}), [])


class DiscordAndStateTests(unittest.TestCase):
    def test_message_carries_the_curl_fields(self):
        alert = alerts_from_directions(
            "IWM",
            ["LONG"],
            {1: _snap(macd=-0.1234, signal=-0.1, histogram=-0.0234)},
        )[0]
        text = format_macd_alert(alert)
        self.assertIn("**IWM MACD CURL** (1m)", text)
        self.assertIn("TTF OVERSOLD", text)
        self.assertIn("MACD -0.1234", text)
        self.assertIn("Signal -0.1000", text)
        self.assertIn("Histogram -0.0234", text)
        self.assertIn("ET", text)
        self.assertIn("CME M2K", text)

    def test_rsi_alert_keeps_the_equity_name_and_names_the_future(self):
        text = format_alert(
            {
                "type": "SPY TTF OVERSOLD",
                "symbol": "SPY",
                "timeframe": "1/3/5",
                "note": "HA-RSI oversold on 1m, 3m, and 5m",
                "spy_rsi": 20.0,
                "reference_price": 6012.5,
                "bar_time": pd.Timestamp("2026-12-08 05:00:00+00:00"),
            }
        )
        self.assertIn("**SPY TTF OVERSOLD**", text)
        self.assertIn("Ref 6012.5 CME MES", text)

    def test_router_episode_is_separate_from_another_router(self):
        alert = alerts_from_directions("SPY", ["LONG"], {1: _snap()})[0]
        macd_router = MacdCurlRouter()
        other = MacdCurlRouter()
        with patch("macd_curl.send_alert") as send:
            first = macd_router.dispatch([alert])
            held = macd_router.dispatch([alert])
            # A second router has its own episode set, so the same curl still sends.
            separate = other.dispatch([alert])
            cleared = macd_router.dispatch([])
            returned = macd_router.dispatch([alert])
        self.assertEqual(first, [alert])
        self.assertEqual(held, [])
        self.assertEqual(separate, [alert])
        self.assertEqual(cleared, [])
        self.assertEqual(returned, [alert])
        self.assertEqual(send.call_count, 3)
        self.assertTrue(all(call.args[0]["module"] == "macd_curl" for call in send.call_args_list))
