"""Heikin Ashi candles and TradingView-compatible Wilder RSI."""

import numpy as np
import pandas as pd

from config import DIVERGENCE_LOOKBACK, RSI_PERIOD


def ema_series(values, period: int = 9) -> list[float]:
    """EMA aligned with ``values``; NaN until the SMA seed at ``period - 1``."""
    cleaned = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = float("nan")
        cleaned.append(number)
    out = [float("nan")] * len(cleaned)
    if period < 1 or len(cleaned) < period:
        return out
    seed_values = cleaned[:period]
    if any(np.isnan(v) for v in seed_values):
        return out
    ema = sum(seed_values) / period
    out[period - 1] = ema
    alpha = 2.0 / (period + 1)
    for i in range(period, len(cleaned)):
        if np.isnan(cleaned[i]):
            out[i] = float("nan")
            continue
        ema = alpha * cleaned[i] + (1.0 - alpha) * ema
        out[i] = ema
    return out


def ema_last(values, period: int = 9) -> float | None:
    """Last seeded EMA value, or None when there is not enough finite data."""
    series = ema_series([v for v in values if v is not None], period)
    for value in reversed(series):
        if isinstance(value, float) and np.isfinite(value):
            return float(value)
    return None


def range_values(highs, lows) -> list[float]:
    """Per-bar high-low ranges for finite paired values."""
    ranges = []
    for high, low in zip(highs, lows):
        try:
            ranges.append(float(high) - float(low))
        except (TypeError, ValueError):
            continue
    return ranges


def average_range(highs, lows, lookback: int = 20) -> float | None:
    """Mean of the last ``lookback`` bar ranges, or None when no bar qualifies."""
    ranges = [value for value in range_values(highs, lows) if np.isfinite(value)]
    if not ranges or lookback < 1:
        return None
    tail = ranges[-lookback:]
    return sum(tail) / len(tail)


def _finite_floats(values) -> list[float]:
    cleaned = []
    for value in values:
        try:
            cleaned.append(float(value))
        except (TypeError, ValueError):
            cleaned.append(float("nan"))
    return cleaned


def atr_series(highs, lows, closes, period: int = 14) -> list[float]:
    """Wilder ATR aligned with the bars; NaN until the SMA seed.

    True range uses the prior close: TR[0] = high-low, then
    TR[i] = max(high-low, |high-prev_close|, |low-prev_close|). The seed
    at index ``period - 1`` is the simple average of the first ``period``
    true ranges; later bars smooth Wilder-style:
    ATR[i] = (ATR[i-1] * (period - 1) + TR[i]) / period. A non-finite bar
    anywhere in the seed window leaves every value NaN (mirrors
    :func:`ema_series`), so callers fail open on unusable data.
    """
    high_list = _finite_floats(highs)
    low_list = _finite_floats(lows)
    close_list = _finite_floats(closes)
    count = min(len(high_list), len(low_list), len(close_list))
    out = [float("nan")] * count
    if period < 1 or count < period:
        return out
    true_ranges = []
    for i in range(count):
        high, low = high_list[i], low_list[i]
        if not (np.isfinite(high) and np.isfinite(low)):
            true_ranges.append(float("nan"))
        elif i == 0 or not np.isfinite(close_list[i - 1]):
            true_ranges.append(high - low if np.isfinite(high - low) else float("nan"))
        else:
            prev_close = close_list[i - 1]
            true_ranges.append(
                max(
                    high - low,
                    abs(high - prev_close),
                    abs(low - prev_close),
                )
            )
    seed = true_ranges[:period]
    if any(np.isnan(value) for value in seed):
        return out
    atr = sum(seed) / period
    out[period - 1] = atr
    for i in range(period, count):
        if np.isnan(true_ranges[i]):
            out[i] = float("nan")
            continue
        atr = (atr * (period - 1) + true_ranges[i]) / period
        out[i] = atr
    return out


def atr_last(highs, lows, closes, period: int = 14) -> float | None:
    """Last seeded ATR value, or None when there is not enough finite data."""
    for value in reversed(atr_series(highs, lows, closes, period)):
        if isinstance(value, float) and np.isfinite(value):
            return float(value)
    return None


def adx_series(highs, lows, closes, period: int = 14) -> list[float]:
    """Wilder ADX aligned with the bars; NaN until seeded.

    True range and +/-DM follow the same seed convention as
    :func:`atr_series`: TR[0] = high-low, the first smoothed value at
    index ``period - 1`` is the simple average of the first ``period``
    values, and later values smooth Wilder-style. DX is seeded the same
    way over its first ``period`` values, so the first finite ADX sits
    at index ``2 * period - 2``. A non-finite bar inside a seed window
    leaves the series NaN (callers fail closed on NaN).
    """
    high_list = _finite_floats(highs)
    low_list = _finite_floats(lows)
    close_list = _finite_floats(closes)
    count = min(len(high_list), len(low_list), len(close_list))
    out = [float("nan")] * count
    if period < 1 or count < 2 * period - 1:
        return out
    true_ranges: list[float] = []
    plus_dm: list[float] = []
    minus_dm: list[float] = []
    for i in range(count):
        high, low = high_list[i], low_list[i]
        if not (np.isfinite(high) and np.isfinite(low)):
            true_ranges.append(float("nan"))
            plus_dm.append(float("nan"))
            minus_dm.append(float("nan"))
            continue
        if i == 0 or not np.isfinite(close_list[i - 1]):
            true_ranges.append(high - low)
        else:
            prev_close = close_list[i - 1]
            true_ranges.append(
                max(high - low, abs(high - prev_close), abs(low - prev_close))
            )
        if i == 0 or not (
            np.isfinite(high_list[i - 1]) and np.isfinite(low_list[i - 1])
        ):
            plus_dm.append(0.0)
            minus_dm.append(0.0)
            continue
        up = high - high_list[i - 1]
        down = low_list[i - 1] - low
        plus_dm.append(up if (up > down and up > 0) else 0.0)
        minus_dm.append(down if (down > up and down > 0) else 0.0)
    seed = slice(0, period)
    if (
        any(np.isnan(value) for value in true_ranges[seed])
        or any(np.isnan(value) for value in plus_dm[seed])
        or any(np.isnan(value) for value in minus_dm[seed])
    ):
        return out
    sm_tr = sum(true_ranges[seed]) / period
    sm_plus = sum(plus_dm[seed]) / period
    sm_minus = sum(minus_dm[seed]) / period
    dx = [float("nan")] * count
    for i in range(period - 1, count):
        if i >= period:
            sm_tr = sm_tr + (true_ranges[i] - sm_tr) / period
            sm_plus = sm_plus + (plus_dm[i] - sm_plus) / period
            sm_minus = sm_minus + (minus_dm[i] - sm_minus) / period
        if np.isfinite(sm_tr) and sm_tr > 0:
            pdi = 100.0 * sm_plus / sm_tr
            mdi = 100.0 * sm_minus / sm_tr
        elif np.isfinite(sm_tr):
            pdi = 0.0
            mdi = 0.0
        else:
            pdi = float("nan")
            mdi = float("nan")
        denom = pdi + mdi
        if denom > 0:
            dx[i] = 100.0 * abs(pdi - mdi) / denom
        elif np.isfinite(denom):
            dx[i] = 0.0
    seed_index = 2 * period - 2
    window = dx[period - 1 : seed_index + 1]
    if len(window) == period and all(np.isfinite(value) for value in window):
        out[seed_index] = sum(window) / period
        for i in range(seed_index + 1, count):
            out[i] = (out[i - 1] * (period - 1) + dx[i]) / period
    return out


def ema_slope(closes, period: int = 20, lookback: int = 3) -> float | None:
    """Per-bar EMA slope: (EMA[-1] - EMA[-1-lookback]) / lookback.

    ``closes`` must already be restricted to the bars being measured
    (completed bars only for the 5-minute trend filter). Returns None
    when either endpoint is unseeded.
    """
    if lookback < 1:
        lookback = 1
    series = ema_series(closes, period)
    if len(series) <= lookback:
        return None
    latest = series[-1]
    earlier = series[-1 - lookback]
    if not (np.isfinite(latest) and np.isfinite(earlier)):
        return None
    return (float(latest) - float(earlier)) / lookback


def trend5_metrics(closes, highs, lows, *, drop_last: bool = False) -> dict | None:
    """5-minute trend-filter inputs from completed bars, or None.

    Computes the 20-period EMA (last completed value plus its slope over
    the last 3 completed bars) and the 14-period Wilder ATR, all on the
    completed series: pass ``drop_last=True`` when the final bar is still
    forming so it never leaks into the slope or ATR. Returns None when
    any input is unseeded, so callers fail open (allow the entry).
    """
    close_list = _finite_floats(closes)
    high_list = _finite_floats(highs)
    low_list = _finite_floats(lows)
    if drop_last and close_list:
        close_list = close_list[:-1]
        high_list = high_list[:-1]
        low_list = low_list[:-1]
    ema20 = ema_last(close_list, period=20)
    slope = ema_slope(close_list, period=20, lookback=3)
    atr14 = atr_last(high_list, low_list, close_list, period=14)
    if ema20 is None or slope is None or atr14 is None:
        return None
    return {"ema20": float(ema20), "slope": float(slope), "atr14": float(atr14)}


def ema_slope_blocked(
    direction,
    price,
    ema20,
    slope,
    atr14,
    multiplier: float = 0.20,
) -> bool:
    """True when the 5m EMA-slope trend filter blocks ``direction``.

    SHORT blocks when slope is strictly greater than
    ``multiplier * atr14`` and price sits above the 5m EMA20; LONG
    mirrors strictly below both thresholds. Missing or non-finite
    inputs never block (fail open, like the extension guard).
    """
    if direction not in ("LONG", "SHORT"):
        return False
    try:
        current = float(price)
        ema_value = float(ema20)
        slope_value = float(slope)
        atr_value = float(atr14)
        threshold = float(multiplier)
    except (TypeError, ValueError):
        return False
    if not all(
        np.isfinite(value)
        for value in (current, ema_value, slope_value, atr_value, threshold)
    ):
        return False
    if atr_value <= 0 or threshold < 0:
        return False
    if direction == "SHORT":
        return slope_value > threshold * atr_value and current > ema_value
    return slope_value < -(threshold * atr_value) and current < ema_value


def calculate_heikin_ashi(df: pd.DataFrame) -> pd.DataFrame | None:
    """Heikin Ashi on the native bars.

    ha_close = (open + high + low + close) / 4
    ha_open[0] = (open[0] + close[0]) / 2
    ha_open[i] = (ha_open[i-1] + ha_close[i-1]) / 2
    """
    if df is None or df.empty:
        return None
    required = {"open", "high", "low", "close"}
    if not required.issubset(df.columns):
        return None

    open_ = df["open"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    if len(open_) < 1 or not (
        np.isfinite(open_).all()
        and np.isfinite(high).all()
        and np.isfinite(low).all()
        and np.isfinite(close).all()
    ):
        return None

    ha_close = (open_ + high + low + close) / 4.0
    ha_open = np.empty(len(df), dtype=float)
    ha_open[0] = (open_[0] + close[0]) / 2.0
    for i in range(1, len(df)):
        ha_open[i] = (ha_open[i - 1] + ha_close[i - 1]) / 2.0

    ha_high = np.maximum(high, np.maximum(ha_open, ha_close))
    ha_low = np.minimum(low, np.minimum(ha_open, ha_close))
    return pd.DataFrame(
        {
            "ha_open": ha_open,
            "ha_high": ha_high,
            "ha_low": ha_low,
            "ha_close": ha_close,
        },
        index=df.index,
    )


def wilders_rsi(series: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    """Wilder RSI matching TradingView ``ta.rsi(close, length)``.

    The first bar has no change, so the seed is the simple average of the
    first ``period`` changes and is written on bar index ``period``
    (the 15th bar when period is 14). Every later bar uses Wilder's RMA:

        avg = (1/period) * value + (1 - 1/period) * avg_prev

    The series is never shortened. Warmup bars stay NaN so a later
    ``tail(300)`` cannot be confused with a fully seeded RSI.
    """
    values = series.to_numpy(dtype=float)
    n = len(values)
    rsi = np.full(n, np.nan)
    if period < 1 or n <= period:
        return pd.Series(rsi, index=series.index)

    delta = np.empty(n, dtype=float)
    delta[0] = np.nan
    delta[1:] = values[1:] - values[:-1]
    up = np.where(np.isnan(delta), np.nan, np.clip(delta, 0, None))
    down = np.where(np.isnan(delta), np.nan, np.clip(-delta, 0, None))

    # Changes live at indices 1..n-1. The first `period` of them end at `period`.
    avg_up = float(np.nanmean(up[1 : period + 1]))
    avg_down = float(np.nanmean(down[1 : period + 1]))
    rsi[period] = _rsi_from_averages(avg_up, avg_down)

    alpha = 1.0 / period
    for i in range(period + 1, n):
        avg_up = alpha * up[i] + (1.0 - alpha) * avg_up
        avg_down = alpha * down[i] + (1.0 - alpha) * avg_down
        rsi[i] = _rsi_from_averages(avg_up, avg_down)

    return pd.Series(rsi, index=series.index)


def _rsi_from_averages(avg_up: float, avg_down: float) -> float:
    if np.isnan(avg_up) or np.isnan(avg_down):
        return np.nan
    # TradingView: no average loss -> 100, no average gain -> 0.
    if avg_down == 0:
        return 100.0
    if avg_up == 0:
        return 0.0
    rs = avg_up / avg_down
    return 100.0 - (100.0 / (1.0 + rs))


def calculate_rsi_on_ha(df: pd.DataFrame, period: int = RSI_PERIOD) -> pd.Series | None:
    """RSI of ha_close on the full frame. Returns None when history is too short."""
    if df is None or len(df) <= period:
        return None
    ha = calculate_heikin_ashi(df)
    if ha is None:
        return None
    rsi = wilders_rsi(ha["ha_close"], period)
    if len(rsi) != len(df):
        raise RuntimeError("RSI length diverged from the source bars")
    return rsi


def detect_rsi_divergence(
    df: pd.DataFrame,
    rsi: pd.Series,
    lookback: int = DIVERGENCE_LOOKBACK,
) -> str | None:
    """Bullish/bearish RSI divergence measured on ha_close.

    Bullish: ha_close undercuts the low of the first half of the window
    while RSI holds a higher low. Bearish is the mirror image.
    """
    if df is None or rsi is None or lookback < 4:
        return None
    if len(df) < lookback or len(rsi) < lookback:
        return None

    ha = calculate_heikin_ashi(df)
    if ha is None:
        return None

    recent_price = ha["ha_close"].tail(lookback)
    recent_rsi = rsi.tail(lookback)
    if recent_price.isna().any() or recent_rsi.isna().any():
        return None

    half = lookback // 2
    earlier = recent_price.iloc[:half]
    earlier_rsi = recent_rsi.iloc[:half]
    price_now = float(recent_price.iloc[-1])
    rsi_now = float(recent_rsi.iloc[-1])

    if price_now < float(earlier.min()) and rsi_now > float(earlier_rsi.min()):
        return "BULLISH"
    if price_now > float(earlier.max()) and rsi_now < float(earlier_rsi.max()):
        return "BEARISH"
    return None
