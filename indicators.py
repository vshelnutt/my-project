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
