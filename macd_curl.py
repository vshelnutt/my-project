"""MACD curl alerts for SPY, QQQ, and IWM.

The bars are CME MES, MNQ, and M2K. The alert text uses SPY, QQQ, and IWM.
The alert runs only while the existing triple-timeframe RSI gate is active
on that ticker. It has its own episode tracker and its own Discord message,
so an RSI divergence alert in the same window does not suppress it and it
does not place orders.

MACD is the standard 12, 26, 9 study on trade close. The curl is read from
the last closed bar. A forming bar is ignored until it closes.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from alerts import send_alert
from config import SYMBOLS, TIMEFRAMES, TRADE_SYMBOLS
from data_fetcher import fetch_bars
from settings_store import coerce_settings, load_settings
from signals import bar_is_forming, evaluate_frame, ttf_directions

log = logging.getLogger("scanner.macd")

MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9


def _ema(values: np.ndarray, period: int) -> np.ndarray:
    """TradingView ``ta.ema``: SMA seed, then ``alpha = 2 / (period + 1)``."""
    out = np.full(len(values), np.nan)
    if period < 1:
        return out
    alpha = 2.0 / (period + 1.0)
    window: list[float] = []
    seeded = False
    previous = np.nan
    for i, value in enumerate(values):
        if not np.isfinite(value):
            window = []
            seeded = False
            previous = np.nan
            continue
        if not seeded:
            window.append(float(value))
            if len(window) == period:
                previous = float(np.mean(window))
                out[i] = previous
                seeded = True
            continue
        previous = alpha * float(value) + (1.0 - alpha) * previous
        out[i] = previous
    return out


def calculate_macd(df: pd.DataFrame | None) -> pd.DataFrame | None:
    """MACD line, signal, and histogram aligned to ``df``. None when too short."""
    if df is None or df.empty or "close" not in df.columns:
        return None
    close = df["close"].to_numpy(dtype=float)
    if len(close) < MACD_SLOW + MACD_SIGNAL - 1 or not np.isfinite(close).all():
        return None
    fast = _ema(close, MACD_FAST)
    slow = _ema(close, MACD_SLOW)
    macd = fast - slow
    signal = _ema(macd, MACD_SIGNAL)
    return pd.DataFrame(
        {"macd": macd, "signal": signal, "histogram": macd - signal},
        index=df.index,
    )


def _finite(value) -> bool:
    return value is not None and np.isfinite(value)


def macd_snapshot(df: pd.DataFrame | None, minutes: int, now=None) -> dict | None:
    """MACD at the last closed bar, plus the two bars before it."""
    study = calculate_macd(df)
    if study is None or df is None or "date" not in df.columns or len(df) < 3:
        return None
    forming = bar_is_forming(df["date"].iloc[-1], minutes, now=now)
    current = len(df) - 2 if forming else len(df) - 1
    prev = current - 1
    prev2 = current - 2
    if prev2 < 0:
        return None
    row = {
        "bar": df["date"].iloc[current],
        "close": float(df["close"].iloc[current]),
        "macd": float(study["macd"].iloc[current]),
        "signal": float(study["signal"].iloc[current]),
        "histogram": float(study["histogram"].iloc[current]),
        "prev_macd": float(study["macd"].iloc[prev]),
        "prev2_macd": float(study["macd"].iloc[prev2]),
        "prev_histogram": float(study["histogram"].iloc[prev]),
        "prev2_histogram": float(study["histogram"].iloc[prev2]),
    }
    if not all(_finite(row[key]) for key in row if key != "bar"):
        return None
    return row


def _line_trough(snap: dict) -> bool:
    return snap["macd"] > snap["prev_macd"] and snap["prev_macd"] <= snap["prev2_macd"]


def _line_peak(snap: dict) -> bool:
    return snap["macd"] < snap["prev_macd"] and snap["prev_macd"] >= snap["prev2_macd"]


def _histogram_ticks_up(snap: dict) -> bool:
    """Below zero and higher for one or two bars, not a longer rise."""
    hist = snap["histogram"]
    prev = snap["prev_histogram"]
    prev2 = snap["prev2_histogram"]
    if not (hist < 0 and hist > prev):
        return False
    one_bar = prev <= prev2
    two_bars = prev < 0 and prev > prev2
    return one_bar or two_bars


def _histogram_ticks_down(snap: dict) -> bool:
    """Above zero and lower for one or two bars, not a longer decline."""
    hist = snap["histogram"]
    prev = snap["prev_histogram"]
    prev2 = snap["prev2_histogram"]
    if not (hist > 0 and hist < prev):
        return False
    one_bar = prev >= prev2
    two_bars = prev > 0 and prev < prev2
    return one_bar or two_bars


def curl_matches(direction: str, snap: dict) -> bool:
    """Bullish curl in an oversold window, bearish curl in an overbought window."""
    if direction == "LONG":
        return _line_trough(snap) or _histogram_ticks_up(snap)
    if direction == "SHORT":
        return _line_peak(snap) or _histogram_ticks_down(snap)
    return False


def _alert(symbol: str, minutes: int, direction: str, snap: dict) -> dict:
    state = "OVERSOLD" if direction == "LONG" else "OVERBOUGHT"
    return {
        "module": "macd_curl",
        "type": f"{symbol} MACD CURL",
        "symbol": symbol,
        "direction": direction,
        "timeframe": minutes,
        "ttf_state": state,
        "note": f"TTF {state} + MACD curl on the closed {minutes}m bar",
        "reference_price": round(snap["close"], 2),
        "bar_time": snap["bar"],
        "macd": snap["macd"],
        "signal": snap["signal"],
        "histogram": snap["histogram"],
    }


def alerts_from_directions(symbol: str, directions: list[str], snapshots: dict[int, dict | None]) -> list[dict]:
    """Curl alerts for one ticker whose TTF directions are already known."""
    found: list[dict] = []
    for direction in directions:
        for minutes in TIMEFRAMES:
            snap = snapshots.get(minutes)
            if snap is None or not curl_matches(direction, snap):
                continue
            found.append(_alert(symbol, minutes, direction, snap))
    return found


def scan_macd_curl(now=None, settings: dict | None = None) -> list[dict]:
    """MACD curl alerts for SPY, QQQ, and IWM. Empty when TTF is not active."""
    active = coerce_settings(settings) if settings is not None else load_settings()
    oversold_level = float(active["RSI_OVERSOLD"])
    overbought_level = float(active["RSI_OVERBOUGHT"])

    data: dict[str, dict] = {symbol: {} for symbol in SYMBOLS}
    frames: dict[tuple[str, int], pd.DataFrame | None] = {}
    for minutes in TIMEFRAMES:
        for symbol in SYMBOLS:
            try:
                frame = fetch_bars(symbol, minutes)
            except Exception:
                log.exception("Failed to load %s %sm for MACD", symbol, minutes)
                frame = None
            frames[(symbol, minutes)] = frame
            data[symbol][minutes] = evaluate_frame(frame, minutes, now=now)

    alerts: list[dict] = []
    for symbol in TRADE_SYMBOLS:
        directions = ttf_directions(data[symbol], oversold_level, overbought_level)
        if not directions:
            continue
        snapshots = {
            minutes: macd_snapshot(frames.get((symbol, minutes)), minutes, now=now)
            for minutes in TIMEFRAMES
        }
        alerts.extend(alerts_from_directions(symbol, directions, snapshots))
    return alerts


class MacdCurlRouter:
    """Send each curl once per episode. State is not shared with RSI alerts."""

    def __init__(self):
        self._open: set[tuple] = set()

    def dispatch(self, alerts: list[dict]) -> list[dict]:
        def key(alert: dict) -> tuple:
            return (alert.get("symbol"), alert.get("timeframe"), alert.get("ttf_state"))

        current = {key(alert) for alert in alerts}
        fresh = [alert for alert in alerts if key(alert) not in self._open]
        self._open = current
        for alert in fresh:
            send_alert(alert)
        return fresh
