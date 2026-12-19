"""Parity checks for Heikin Ashi and TradingView Wilder RSI."""

import unittest

import numpy as np
import pandas as pd

from indicators import adx_series, calculate_heikin_ashi, calculate_rsi_on_ha, detect_rsi_divergence, wilders_rsi


class HeikinAshiTests(unittest.TestCase):
    def test_seed_and_recursion(self):
        frame = pd.DataFrame(
            {
                "open": [10.0, 11.0, 12.0],
                "high": [12.0, 13.0, 14.0],
                "low": [9.0, 10.0, 11.0],
                "close": [11.0, 12.0, 13.0],
            }
        )
        ha = calculate_heikin_ashi(frame)
        self.assertIsNotNone(ha)
        self.assertAlmostEqual(ha["ha_close"].iloc[0], 10.5)
        self.assertAlmostEqual(ha["ha_open"].iloc[0], 10.5)
        self.assertAlmostEqual(ha["ha_close"].iloc[1], 11.5)
        self.assertAlmostEqual(ha["ha_open"].iloc[1], 10.5)
        self.assertAlmostEqual(ha["ha_close"].iloc[2], 12.5)
        self.assertAlmostEqual(ha["ha_open"].iloc[2], 11.0)
        self.assertAlmostEqual(ha["ha_high"].iloc[2], 14.0)
        self.assertAlmostEqual(ha["ha_low"].iloc[2], 11.0)


class WilderRsiTests(unittest.TestCase):
    def test_sma_seed_then_rma(self):
        # Hand-computed for period 3. First finite RSI sits on index 3,
        # the bar where 3 changes are available (TradingView ta.rsi).
        prices = pd.Series([10.0, 11.0, 12.0, 11.0, 10.0, 11.0, 13.0])
        rsi = wilders_rsi(prices, period=3)
        self.assertTrue(rsi.iloc[:3].isna().all())
        self.assertAlmostEqual(rsi.iloc[3], 100.0 - (100.0 / 3.0))
        self.assertAlmostEqual(rsi.iloc[4], 100.0 - (100.0 / 1.8))
        self.assertAlmostEqual(rsi.iloc[5], 100.0 - (100.0 / 2.7))
        self.assertAlmostEqual(rsi.iloc[6], 100.0 - (100.0 / 5.4))

    def test_flat_gain_is_100_and_flat_loss_is_0(self):
        rising = pd.Series(np.arange(20, dtype=float))
        falling = pd.Series(np.arange(20, 0, -1, dtype=float))
        self.assertEqual(wilders_rsi(rising, 14).iloc[-1], 100.0)
        self.assertEqual(wilders_rsi(falling, 14).iloc[-1], 0.0)

    def test_full_history_is_not_trimmed(self):
        # A trend followed by a short chop. Dropping the trend before the RSI
        # changes the last value, which is why the fetcher must not pre-trim.
        trend = np.linspace(100, 130, 30)
        chop = 130 + np.sin(np.linspace(0, 6, 40))
        prices = np.concatenate([trend, chop])
        frame = pd.DataFrame(
            {
                "open": prices,
                "high": prices + 0.2,
                "low": prices - 0.2,
                "close": prices,
            }
        )
        full = calculate_rsi_on_ha(frame)
        self.assertIsNotNone(full)
        self.assertEqual(len(full), len(frame))
        self.assertTrue(full.iloc[:14].isna().all())
        self.assertTrue(np.isfinite(full.iloc[14]))
        trimmed = calculate_rsi_on_ha(frame.iloc[30:].reset_index(drop=True))
        self.assertGreater(abs(float(full.iloc[-1]) - float(trimmed.iloc[-1])), 0.5)


class DivergenceTests(unittest.TestCase):
    def _flat(self, prices):
        return pd.DataFrame(
            {"open": prices, "high": prices, "low": prices, "close": prices}
        )

    def test_bullish_and_bearish_on_ha_close(self):
        prices = [10.0] * 20
        prices[-1] = 8.0
        rsi = pd.Series([40.0] * 20)
        rsi.iloc[:10] = 20.0
        rsi.iloc[-1] = 30.0
        self.assertEqual(detect_rsi_divergence(self._flat(prices), rsi, 20), "BULLISH")

        prices[-1] = 12.0
        rsi = pd.Series([40.0] * 20)
        rsi.iloc[:10] = 80.0
        rsi.iloc[-1] = 60.0
        self.assertEqual(detect_rsi_divergence(self._flat(prices), rsi, 20), "BEARISH")

    def test_no_divergence_when_rsi_confirms_price(self):
        prices = [10.0] * 20
        prices[-1] = 8.0
        rsi = pd.Series([40.0] * 20)
        rsi.iloc[-1] = 10.0
        self.assertIsNone(detect_rsi_divergence(self._flat(prices), rsi, 20))


class AdxTests(unittest.TestCase):
    def test_warmup_seed_index(self):
        closes = 100.0 + np.arange(60, dtype=float)
        adx = adx_series(closes + 0.25, closes - 0.25, closes, 14)
        self.assertEqual(len(adx), 60)
        self.assertTrue(all(np.isnan(value) for value in adx[:26]))
        self.assertTrue(np.isfinite(adx[26]))

    def test_strong_trend_is_high_and_chop_is_low(self):
        trend = 100.0 + np.arange(120, dtype=float)
        adx_trend = adx_series(trend + 0.25, trend - 0.25, trend, 14)
        self.assertGreater(adx_trend[-1], 60.0)
        chop = 100.0 + np.where(np.arange(240) % 2 == 0, 0.0, 2.0)
        adx_chop = adx_series(chop + 0.25, chop - 0.25, chop, 14)
        self.assertLess(adx_chop[-1], 20.0)

    def test_flat_is_zero_and_short_history_is_all_nan(self):
        flat = np.full(60, 100.0)
        self.assertEqual(adx_series(flat, flat, flat, 14)[-1], 0.0)
        short = adx_series([1.0, 2.0], [1.0, 2.0], [1.0, 2.0], 14)
        self.assertEqual(len(short), 2)
        self.assertTrue(all(np.isnan(value) for value in short))


if __name__ == "__main__":
    unittest.main()
