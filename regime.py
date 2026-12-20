"""Modular market-regime classifier on completed 15-minute bars.

Pure functions over the last completed 15m ADX(14) and ATR(14) percent
(the same inputs the live ``SKIP_ADX_REGIME`` / ``SKIP_LOW_ATR_REGIME``
gates read). No IBKR socket, no files: callers (live hints, backtester,
``strategies/`` detectors) precompute the two readings and this module
only maps them to a label, so the live mean-reversion path and the
offline trend candidates share one definition.

Labels (ATR15% checked first, then ADX15):

- ``CRASH_STRESS``: ATR15% > 0.75% — volatility blow-off; no entries.
- ``DEAD_TAPE``: ATR15% < 0.15% — nothing moves enough to pay brackets.
- ``TRENDING``: 0.15% <= ATR15% <= 0.75% and ADX15 >= 25.
- ``RANGING``: 0.15% <= ATR15% <= 0.75% and ADX15 < 25.

Missing/non-finite inputs fail closed: a missing ATR% reads
``DEAD_TAPE`` (no strategy trades), and a missing ADX in the tradable
volatility band reads ``RANGING`` — never ``TRENDING`` without ADX
evidence. The live mean-reversion gates additionally fail closed on a
missing ADX themselves; this label alone never grants an entry.
"""

from __future__ import annotations

import math

import numpy as np

from indicators import ema_series

DEAD_TAPE = "DEAD_TAPE"
RANGING = "RANGING"
TRENDING = "TRENDING"
CRASH_STRESS = "CRASH_STRESS"

REGIME_LABELS = (DEAD_TAPE, RANGING, TRENDING, CRASH_STRESS)

# Volatility band shared with the live ATR floor (MIN_ATR15_PCT) and the
# crash ceiling. Boundaries are inclusive inside the band: exactly
# 0.15% or 0.75% is tradable, strictly outside is not.
ATR15_PCT_MIN = 0.15
ATR15_PCT_MAX = 0.75
ADX15_TREND_MIN = 25.0


def _finite(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def classify_regime(adx15, atr15_pct) -> str:
    """Regime label for one completed-15m reading pair.

    ``atr15_pct`` is ATR(14) as a percent of its bar's close. The crash
    and dead-tape checks run before ADX, so a volatility extreme is
    labelled the same whatever the trend strength is.
    """
    atr = _finite(atr15_pct)
    if atr is None:
        return DEAD_TAPE
    if atr > ATR15_PCT_MAX:
        return CRASH_STRESS
    if atr < ATR15_PCT_MIN:
        return DEAD_TAPE
    adx = _finite(adx15)
    if adx is not None and adx >= ADX15_TREND_MIN:
        return TRENDING
    return RANGING


def regime_series(adx_values, atr_pct_values) -> list[str]:
    """Per-bar labels for aligned ADX/ATR% series (NaN fails closed)."""
    adx_list = list(adx_values or [])
    atr_list = list(atr_pct_values or [])
    count = min(len(adx_list), len(atr_list))
    return [classify_regime(adx_list[i], atr_list[i]) for i in range(count)]


# Dashboard display bands (human labels for the index cards). ATR
# extremes are checked first, matching classify_regime; the ADX bands
# then split on the chop gate (25) and the trend floor (TREND_ADX_MIN,
# 30 in settings): ADX >= trend floor reads STRONG TREND, 25..floor
# reads TRANSITION ZONE (trend classifier already says TRENDING at
# >=25, but the live Donchian leg needs the stricter floor).
DISPLAY_STRONG_TREND = "STRONG TREND"
DISPLAY_RANGING_CHOP = "ACTIVE RANGING CHOP"
DISPLAY_DEAD_TAPE = "DEAD TAPE"
DISPLAY_CRASH_STRESS = "CRASH STRESS"
DISPLAY_TRANSITION = "TRANSITION ZONE"

DISPLAY_REGIME_LABELS = (
    DISPLAY_STRONG_TREND,
    DISPLAY_RANGING_CHOP,
    DISPLAY_DEAD_TAPE,
    DISPLAY_CRASH_STRESS,
    DISPLAY_TRANSITION,
)


def display_regime(adx15, atr15_pct, trend_adx_min: float = 30.0) -> str:
    """Human regime label for one completed-15m reading pair.

    ATR15% > 0.75 reads ``CRASH STRESS`` and < 0.15 (or missing) reads
    ``DEAD TAPE`` regardless of ADX; inside the volatility band the
    label follows ADX15: >= ``trend_adx_min`` -> ``STRONG TREND``,
    >= 25 -> ``TRANSITION ZONE``, otherwise (incl. missing ADX) ->
    ``ACTIVE RANGING CHOP``.
    """
    atr = _finite(atr15_pct)
    if atr is None:
        return DISPLAY_DEAD_TAPE
    if atr > ATR15_PCT_MAX:
        return DISPLAY_CRASH_STRESS
    if atr < ATR15_PCT_MIN:
        return DISPLAY_DEAD_TAPE
    adx = _finite(adx15)
    if adx is None:
        return DISPLAY_RANGING_CHOP
    try:
        floor = float(trend_adx_min)
    except (TypeError, ValueError):
        floor = 30.0
    if adx >= floor:
        return DISPLAY_STRONG_TREND
    if adx >= ADX15_TREND_MIN:
        return DISPLAY_TRANSITION
    return DISPLAY_RANGING_CHOP


def mean_reversion_allowed(regime: str | None) -> bool:
    """True when the regime label permits mean-reversion entries.

    The promoted live config is an ADX<25 chop-gated fade, which maps
    to ``RANGING``. (The live gate itself stays in ``trader.py``; this
    helper is the shared vocabulary for offline routing/reporting.)
    """
    return regime == RANGING


def trend_allowed(regime: str | None) -> bool:
    """True when trend-following entries T2/T3/T4 may fire (TRENDING)."""
    return regime == TRENDING


def orb_allowed(regime: str | None) -> bool:
    """True when an Opening Range Breakout may fire.

    ORB needs tradable volatility but no ADX trend proof, so both the
    ranging and trending bands qualify; dead tape and crash stress
    never do.
    """
    return regime in (RANGING, TRENDING)


def ema_trend_direction(ema_fast, ema_slow) -> str | None:
    """``UP``/``DOWN`` from a fast/slow EMA pair, or None when unusable."""
    fast = _finite(ema_fast)
    slow = _finite(ema_slow)
    if fast is None or slow is None:
        return None
    if fast > slow:
        return "UP"
    if fast < slow:
        return "DOWN"
    return None


def ema20_50_trend(closes) -> list[str | None]:
    """15m 20/50 EMA trend per bar (None until both EMAs are seeded).

    ``closes`` must be completed bars only. Wilder-style seeds match
    ``indicators.ema_series`` exactly, so offline and live readings
    agree bar for bar.
    """
    values = [float(v) for v in (closes or [])]
    fast = ema_series(values, 20)
    slow = ema_series(values, 50)
    return [ema_trend_direction(fast[i], slow[i]) for i in range(len(values))]


def ema20_slope_series(closes, lookback: int = 3) -> list[float]:
    """Per-bar 15m EMA20 slope: (EMA20[i] - EMA20[i-lookback]) / lookback.

    NaN until both endpoints are seeded; callers treat NaN as no proof
    of slope alignment (fail closed for breakout entries).
    """
    values = [float(v) for v in (closes or [])]
    series = ema_series(values, 20)
    out = np.full(len(values), np.nan)
    step = max(1, int(lookback))
    for i in range(step, len(values)):
        latest, earlier = series[i], series[i - step]
        if math.isfinite(latest) and math.isfinite(earlier):
            out[i] = (latest - earlier) / step
    return [float(v) for v in out]
