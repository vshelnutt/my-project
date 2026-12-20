"""Regime classifier boundaries and fail-closed rules. Offline, no broker."""

import unittest

from regime import (
    CRASH_STRESS,
    DEAD_TAPE,
    RANGING,
    TRENDING,
    classify_regime,
    ema20_50_trend,
    ema_trend_direction,
    mean_reversion_allowed,
    orb_allowed,
    regime_series,
    trend_allowed,
)


class RegimeClassifyTests(unittest.TestCase):
    def test_trending_and_ranging_inside_volatility_band(self):
        self.assertEqual(classify_regime(25.0, 0.50), TRENDING)
        self.assertEqual(classify_regime(60.0, 0.15), TRENDING)  # floor inclusive
        self.assertEqual(classify_regime(60.0, 0.75), TRENDING)  # ceiling inclusive
        self.assertEqual(classify_regime(24.99, 0.50), RANGING)
        self.assertEqual(classify_regime(0.0, 0.50), RANGING)

    def test_dead_tape_below_floor_regardless_of_adx(self):
        self.assertEqual(classify_regime(90.0, 0.149), DEAD_TAPE)
        self.assertEqual(classify_regime(90.0, 0.0), DEAD_TAPE)
        self.assertEqual(classify_regime(5.0, 0.10), DEAD_TAPE)

    def test_crash_stress_above_ceiling_regardless_of_adx(self):
        self.assertEqual(classify_regime(90.0, 0.751), CRASH_STRESS)
        self.assertEqual(classify_regime(5.0, 2.5), CRASH_STRESS)

    def test_missing_inputs_fail_closed(self):
        self.assertEqual(classify_regime(30.0, None), DEAD_TAPE)
        self.assertEqual(classify_regime(30.0, float("nan")), DEAD_TAPE)
        self.assertEqual(classify_regime(30.0, "n/a"), DEAD_TAPE)
        # ATR in band but no ADX evidence: never TRENDING.
        self.assertEqual(classify_regime(None, 0.50), RANGING)
        self.assertEqual(classify_regime(float("nan"), 0.50), RANGING)

    def test_series_maps_each_pair_and_stops_at_shorter(self):
        labels = regime_series([30.0, 10.0, 30.0, 30.0], [0.5, 0.5, 0.1, 0.9, 0.5])
        self.assertEqual(labels, [TRENDING, RANGING, DEAD_TAPE, CRASH_STRESS])

    def test_strategy_routing_helpers(self):
        self.assertTrue(mean_reversion_allowed(RANGING))
        self.assertFalse(mean_reversion_allowed(TRENDING))
        self.assertTrue(trend_allowed(TRENDING))
        self.assertFalse(trend_allowed(RANGING))
        self.assertTrue(orb_allowed(RANGING))
        self.assertTrue(orb_allowed(TRENDING))
        self.assertFalse(orb_allowed(DEAD_TAPE))
        self.assertFalse(orb_allowed(CRASH_STRESS))
        self.assertFalse(orb_allowed(None))

    def test_ema_trend_direction(self):
        self.assertEqual(ema_trend_direction(101.0, 100.0), "UP")
        self.assertEqual(ema_trend_direction(99.0, 100.0), "DOWN")
        self.assertIsNone(ema_trend_direction(100.0, 100.0))
        self.assertIsNone(ema_trend_direction(None, 100.0))
        self.assertIsNone(ema_trend_direction(101.0, float("nan")))

    def test_ema20_50_trend_on_ramp_and_flat(self):
        ramp = [100.0 + i for i in range(80)]
        trends = ema20_50_trend(ramp)
        self.assertIsNone(trends[0])
        self.assertEqual(trends[-1], "UP")
        flat = ema20_50_trend([100.0] * 80)
        self.assertIsNone(flat[-1])  # equal EMAs: no direction proof


if __name__ == "__main__":
    unittest.main()
