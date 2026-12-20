"""Hard account drawdown shield: math, guardrail token, latch. No broker socket."""

import unittest

from settings_store import coerce_settings, validate_settings
from trader import (
    PaperTrader,
    account_drawdown_pct,
    account_drawdown_reason,
    drawdown_limit_breached,
    guardrail_decision,
)


def _clean_kwargs(**overrides):
    kwargs = dict(
        symbol="SPY",
        side="BUY",
        quantity=3,
        max_shares=3,
        position_qty=0.0,
        pending_entries=0,
        max_positions=1,
        last_order_at=None,
        now=1000.0,
        cooldown_seconds=300.0,
        daily_pnl=10.0,
        max_daily_loss=500.0,
        halted=False,
        fresh=True,
        score=3,
    )
    kwargs.update(overrides)
    return kwargs


class DrawdownMathTests(unittest.TestCase):
    def test_percent_and_boundary(self):
        self.assertAlmostEqual(account_drawdown_pct(10000.0, 8500.0), 15.0)
        self.assertAlmostEqual(account_drawdown_pct(10000.0, 10000.0), 0.0)
        self.assertAlmostEqual(account_drawdown_pct(10000.0, 11000.0), 0.0)
        self.assertTrue(drawdown_limit_breached(10000.0, 8500.0, 15.0))  # reaches = trips
        self.assertFalse(drawdown_limit_breached(10000.0, 8500.01, 15.0))
        self.assertTrue(drawdown_limit_breached(10000.0, 8000.0, 15.0))

    def test_unknown_equity_never_breaches(self):
        self.assertIsNone(account_drawdown_pct(None, 8000.0))
        self.assertIsNone(account_drawdown_pct(10000.0, None))
        self.assertIsNone(account_drawdown_pct(0.0, 0.0))
        self.assertIsNone(account_drawdown_pct(10000.0, float("nan")))
        self.assertFalse(drawdown_limit_breached(None, 8000.0, 15.0))
        self.assertFalse(drawdown_limit_breached(10000.0, None, 15.0))

    def test_zero_or_missing_limit_disables(self):
        self.assertFalse(drawdown_limit_breached(10000.0, 100.0, 0.0))
        self.assertFalse(drawdown_limit_breached(10000.0, 100.0, None))
        self.assertIsNone(account_drawdown_reason(10000.0, 100.0, 0.0))

    def test_reason_token(self):
        reason = account_drawdown_reason(10000.0, 8000.0, 15.0)
        self.assertIsNotNone(reason)
        self.assertTrue(reason.startswith("SKIP_ACCOUNT_DRAWDOWN"))


class GuardrailShieldTests(unittest.TestCase):
    def test_clean_entry_still_allowed(self):
        allowed, reason = guardrail_decision(**_clean_kwargs())
        self.assertTrue(allowed, reason)

    def test_drawdown_reason_blocks_and_precedes_freshness(self):
        reason = account_drawdown_reason(10000.0, 8000.0, 15.0)
        allowed, got = guardrail_decision(
            **_clean_kwargs(account_drawdown_reason=reason, fresh=False)
        )
        self.assertFalse(allowed)
        self.assertEqual(got, reason)

    def test_daily_halt_precedes_drawdown(self):
        reason = account_drawdown_reason(10000.0, 8000.0, 15.0)
        allowed, got = guardrail_decision(
            **_clean_kwargs(account_drawdown_reason=reason, halted=True)
        )
        self.assertFalse(allowed)
        self.assertEqual(got, "daily loss halt is active")


class TraderLatchTests(unittest.TestCase):
    def test_peak_ratchet_latch_and_recovery_never_clears(self):
        trader = PaperTrader()
        self.assertIsNone(trader._refresh_drawdown_shield(10000.0))
        self.assertEqual(trader._equity_peak, 10000.0)
        self.assertIsNone(trader._refresh_drawdown_shield(9000.0))  # -10%
        self.assertIsNone(trader._refresh_drawdown_shield(11000.0))  # new peak
        self.assertEqual(trader._equity_peak, 11000.0)
        reason = trader._refresh_drawdown_shield(9350.0)  # exactly -15% from peak
        self.assertIsNotNone(reason)
        self.assertTrue(reason.startswith("SKIP_ACCOUNT_DRAWDOWN"))
        # Recovery and feed gaps never clear the latch.
        self.assertEqual(trader._refresh_drawdown_shield(12000.0), reason)
        self.assertEqual(trader._refresh_drawdown_shield(None), reason)

    def test_disabled_limit_clears_latch(self):
        trader = PaperTrader()
        trader._refresh_drawdown_shield(10000.0)
        self.assertIsNotNone(trader._refresh_drawdown_shield(8000.0))
        trader._max_account_drawdown_pct = 0.0
        self.assertIsNone(trader._refresh_drawdown_shield(8000.0))
        self.assertIsNone(trader._drawdown_reason)

    def test_snapshot_exposes_shield_state_when_disconnected(self):
        trader = PaperTrader()
        trader._refresh_drawdown_shield(10000.0)
        trader._refresh_drawdown_shield(9000.0)
        snap = trader.snapshot()
        self.assertEqual(snap["max_account_drawdown_pct"], 15.0)
        self.assertEqual(snap["equity_peak"], 10000.0)
        self.assertAlmostEqual(snap["account_drawdown_pct"], 10.0)
        self.assertFalse(snap["account_drawdown_halted"])


class SettingsShieldTests(unittest.TestCase):
    def test_absent_key_defaults_in_both_modes(self):
        # settings.json files predating the shield must keep working.
        self.assertEqual(coerce_settings({})["MAX_ACCOUNT_DRAWDOWN_PCT"], 15.0)
        # Strict validation tolerates the absent key too (first save
        # after rollout writes it back out).
        from settings_store import load_settings

        loaded = load_settings()
        loaded.pop("MAX_ACCOUNT_DRAWDOWN_PCT", None)
        loaded.pop("max_account_drawdown_pct", None)
        cleaned = validate_settings(loaded)
        self.assertEqual(cleaned["MAX_ACCOUNT_DRAWDOWN_PCT"], 15.0)

    def test_present_invalid_value_rejected_strict(self):
        from settings_store import load_settings

        loaded = load_settings()
        loaded["MAX_ACCOUNT_DRAWDOWN_PCT"] = 150.0
        with self.assertRaises(ValueError):
            validate_settings(loaded)
        loaded["MAX_ACCOUNT_DRAWDOWN_PCT"] = 0.0
        self.assertEqual(validate_settings(loaded)["MAX_ACCOUNT_DRAWDOWN_PCT"], 0.0)


if __name__ == "__main__":
    unittest.main()
