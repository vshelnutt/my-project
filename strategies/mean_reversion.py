"""Mean-reversion strategy spec (the promoted live paper config).

This module is the home of the mean-reversion *definition* for routing
and reporting: which regime it trades, its bracket geometry, and its
session/gate settings. It intentionally does not generate signals —
live detection stays in ``signals.evaluate_frame`` +
``master_entry`` (latching, extension guard) and execution in
``trader.PaperTrader``; the backtester replays the same helpers via
``backtest.build_steps`` / ``backtest.simulate``. Keeping the spec here
gives the regime switcher one place to ask "may mean reversion trade
in this regime?" without importing the live scanner.

The pinned values below mirror ``backtest.PROMOTED_OVERRIDES`` (the
2026-12-19 promotion). ``tests/test_trend_strategies.py`` asserts the
two stay equal; change both together, then forward-paper-validate.
"""

from __future__ import annotations

from regime import RANGING, mean_reversion_allowed

__all__ = [
    "PROMOTED_MR",
    "MR_BRACKET",
    "mean_reversion_allowed",
    "mr_regime",
]

# Pinned promoted live values (mirror of backtest.PROMOTED_OVERRIDES).
PROMOTED_MR = {
    "RSI_OVERSOLD": 30.0,
    "RSI_OVERBOUGHT": 70.0,
    "STOP_LOSS_PCT": 0.30,
    "TAKE_PROFIT_PCT": 0.30,
    "TRAIL_PCT": 0.12,
    "MAX_CONCURRENT_POSITIONS": 2,
    "MAX_CONCURRENT_SAME_SIDE": 1,
    "SESSION_WINDOWS": [["08:50", "11:30"], ["13:30", "14:45"]],
    "ADX15_MAX_THRESHOLD": 25.0,
    "MIN_ATR15_PCT": 0.15,
    "ENABLE_EMA_SLOPE_FILTER": False,
    "ENABLE_DYNAMIC_TP2": False,
    "OPEN_BLACKOUT_START_CT": "08:30",
    "OPEN_BLACKOUT_END_CT": "08:50",
}

# Scaled bracket: TP1 1 @ +0.15% (half target), TP2 1 @ +0.30% static,
# 1 runner with 0.12% trailing stop armed only after BOTH TP1+TP2 fill
# (owner spec restored 2026-12-24). Anchored off the fill.
MR_BRACKET = {
    "stop_pct": 0.30,
    "target_pct": 0.30,
    "trail_pct": 0.12,
    "dynamic_tp2": False,
}


def mr_regime() -> str:
    """The regime label mean reversion trades in (ADX<25 chop band)."""
    return RANGING
