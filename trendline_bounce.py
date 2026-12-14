"""1-minute trendline bounce while the triple-timeframe RSI gate is active.

The line is built only from closed 1-minute bars. Anchor 2 is a swing that
already has one bar to its right, so a later bar cannot redraw it. A bounce
is read from the last closed 1-minute bar. This module does not place orders.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from alerts import send_alert
from config import SYMBOLS, TIMEFRAMES
from data_fetcher import fetch_bars
from indicators import calculate_rsi_on_ha
from settings_store import coerce_settings, load_settings
from signals import bar_is_forming, evaluate_frame, format_bar_time, ttf_directions

log = logging.getLogger("scanner.trendline")

ATR_PERIOD = 14
LINE_MINUTES = 1
PROXIMITY = 0.40
BREAK_BUFFER = 0.20
PIVOT_SIDE = 1
ANCHOR_LOOKBACK = 15
COOLDOWN_BARS = 3
CHART_BARS = 40
_NS = 1_000_000_000


def wilder_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = ATR_PERIOD) -> np.ndarray:
    """Wilder ATR. The seed is the simple average of the first ``period`` true ranges."""
    n = len(close)
    atr = np.full(n, np.nan)
    if period < 1 or n <= period:
        return atr
    prev_close = np.empty(n, dtype=float)
    prev_close[0] = np.nan
    prev_close[1:] = close[:-1]
    true_range = np.maximum(high - low, np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))
    true_range[0] = np.nan
    seed = true_range[1 : period + 1]
    if seed.size < period or not np.isfinite(seed).all():
        return atr
    atr[period] = float(np.mean(seed))
    for i in range(period + 1, n):
        atr[i] = (atr[i - 1] * (period - 1) + true_range[i]) / period
    return atr


def project_price(t1: int, price1: float, t2: int, price2: float, at: int) -> float | None:
    """Price of the line through the two anchors at time ``at`` (nanoseconds)."""
    span = t2 - t1
    if span == 0:
        return None
    return price1 + (price2 - price1) * ((at - t1) / span)


def last_closed_index(opens_ns: np.ndarray, minutes: int, as_of_ns: int) -> int:
    """Last bar whose close is at or before ``as_of_ns``. -1 when none has closed."""
    if len(opens_ns) == 0:
        return -1
    limit = as_of_ns - minutes * 60 * _NS
    return int(np.searchsorted(opens_ns, limit, side="right") - 1)


def contiguous_start(directions: list[str | None]) -> int | None:
    """Start of the trailing run of the latest LONG or SHORT. None when the latest bar is idle."""
    if not directions or directions[-1] not in ("LONG", "SHORT"):
        return None
    want = directions[-1]
    start = len(directions) - 1
    while start > 0 and directions[start - 1] == want:
        start -= 1
    return start


def _as_utc(timestamp) -> pd.Timestamp:
    opened = pd.Timestamp(timestamp)
    if opened.tzinfo is None:
        return opened.tz_localize("UTC")
    return opened.tz_convert("UTC")


def _ns(timestamp) -> int:
    return int(_as_utc(timestamp).value)


def _opens_ns(frame: pd.DataFrame) -> np.ndarray:
    return pd.to_datetime(frame["date"], utc=True).astype("int64").to_numpy()


def closed_bars(frame: pd.DataFrame | None, minutes: int, now) -> pd.DataFrame | None:
    """Drop a still-forming last bar. Bounce and pivot reads use this frame only."""
    if frame is None or frame.empty or "date" not in frame.columns:
        return None
    view = frame.reset_index(drop=True)
    if bar_is_forming(view["date"].iloc[-1], minutes, now=now):
        view = view.iloc[:-1].reset_index(drop=True)
    if view.empty:
        return None
    return view


def _one_direction(rsi_1, rsi_3, rsi_5, oversold: float, overbought: float) -> str | None:
    if rsi_1 is None or rsi_3 is None or rsi_5 is None:
        return None
    if not (np.isfinite(rsi_1) and np.isfinite(rsi_3) and np.isfinite(rsi_5)):
        return None
    found = ttf_directions(
        {1: {"rsi": float(rsi_1)}, 3: {"rsi": float(rsi_3)}, 5: {"rsi": float(rsi_5)}},
        oversold,
        overbought,
    )
    if found == ["LONG"]:
        return "LONG"
    if found == ["SHORT"]:
        return "SHORT"
    return None


def _rsi_at(rsi: np.ndarray | None, index: int) -> float | None:
    if rsi is None or index < 0 or index >= len(rsi):
        return None
    value = float(rsi[index])
    if not np.isfinite(value):
        return None
    return value


def discover_episode(
    frame_1m: pd.DataFrame,
    rsi_1m: np.ndarray,
    frame_3m: pd.DataFrame,
    rsi_3m: np.ndarray,
    frame_5m: pd.DataFrame,
    rsi_5m: np.ndarray,
    oversold: float,
    overbought: float,
    now,
) -> tuple[str | None, int | None]:
    """Current TTF direction and the time the current run started.

    3-minute and 5-minute RSI are the last bar that had closed at each
    decision time. A forming higher-timeframe bar is not part of the gate.
    """
    opens_1 = _opens_ns(frame_1m)
    opens_3 = _opens_ns(frame_3m)
    opens_5 = _opens_ns(frame_5m)
    as_of_now = _ns(now)
    forming = bar_is_forming(frame_1m["date"].iloc[-1], 1, now=now)
    last_closed = len(frame_1m) - 2 if forming else len(frame_1m) - 1
    if last_closed < 0 and not forming:
        return None, None

    points: list[tuple[int, str | None]] = []
    for index in range(last_closed + 1):
        as_of = int(opens_1[index]) + 60 * _NS
        direction = _one_direction(
            _rsi_at(rsi_1m, index),
            _rsi_at(rsi_3m, last_closed_index(opens_3, 3, as_of)),
            _rsi_at(rsi_5m, last_closed_index(opens_5, 5, as_of)),
            oversold,
            overbought,
        )
        points.append((as_of, direction))
    if forming:
        direction = _one_direction(
            _rsi_at(rsi_1m, len(frame_1m) - 1),
            _rsi_at(rsi_3m, last_closed_index(opens_3, 3, as_of_now)),
            _rsi_at(rsi_5m, last_closed_index(opens_5, 5, as_of_now)),
            oversold,
            overbought,
        )
        points.append((as_of_now, direction))
    start = contiguous_start([direction for _as_of, direction in points])
    if start is None:
        return None, None
    return points[start][1], points[start][0]


def _pivot(values: np.ndarray, index: int, kind: str) -> bool:
    """True when ``index`` is a strict swing with one bar on each side."""
    if index < PIVOT_SIDE or index + PIVOT_SIDE >= len(values):
        return False
    center = values[index]
    for step in range(1, PIVOT_SIDE + 1):
        left = values[index - step]
        right = values[index + step]
        if kind == "low" and (left <= center or right <= center):
            return False
        if kind == "high" and (left >= center or right >= center):
            return False
    return True


def _close_ns(opens_ns: np.ndarray, index: int, minutes: int) -> int:
    return int(opens_ns[index]) + minutes * 60 * _NS


def _breaks_line(direction: str, close: float, line: float, atr: float) -> bool:
    """True when the close clears the line by more than a fraction of ATR.

    A one-tick nick does not erase the line. Without a usable ATR, any close
    through the line still clears it.
    """
    cushion = BREAK_BUFFER * atr if np.isfinite(atr) and atr > 0 else 0.0
    if direction == "LONG":
        return close < line - cushion
    if direction == "SHORT":
        return close > line + cushion
    return False


def build_structure(frame: pd.DataFrame | None, direction: str, episode_ns: int) -> dict | None:
    """Anchor the 1-minute line, or mark it cleared when the swing fails.

    Returns None when the episode has no closed 1-minute bar yet.
    """
    if frame is None or frame.empty:
        return None
    opens = _opens_ns(frame)
    lows = frame["low"].to_numpy(dtype=float)
    highs = frame["high"].to_numpy(dtype=float)
    closes = frame["close"].to_numpy(dtype=float)
    atr = wilder_atr(highs, lows, closes)
    eligible = [index for index in range(len(frame)) if _close_ns(opens, index, LINE_MINUTES) <= episode_ns]
    window = eligible[-ANCHOR_LOOKBACK:]
    if not window:
        return None
    if direction == "LONG":
        anchor_index = min(window, key=lambda index: (lows[index], index))
        anchor_price = float(lows[anchor_index])
    else:
        anchor_index = max(window, key=lambda index: (highs[index], -index))
        anchor_price = float(highs[anchor_index])
    anchor1 = {"index": anchor_index, "epoch_ns": int(opens[anchor_index]), "price": anchor_price}

    anchor2 = None
    for index in range(anchor_index + 1, len(frame) - PIVOT_SIDE):
        if direction == "LONG" and _pivot(lows, index, "low"):
            if float(lows[index]) <= anchor_price:
                return {"direction": direction, "status": "cleared", "anchor1": anchor1, "anchor2": None}
            anchor2 = {"index": index, "epoch_ns": int(opens[index]), "price": float(lows[index])}
            break
        if direction == "SHORT" and _pivot(highs, index, "high"):
            if float(highs[index]) >= anchor_price:
                return {"direction": direction, "status": "cleared", "anchor1": anchor1, "anchor2": None}
            anchor2 = {"index": index, "epoch_ns": int(opens[index]), "price": float(highs[index])}
            break
    if anchor2 is None:
        return {"direction": direction, "status": "waiting", "anchor1": anchor1, "anchor2": None}

    confirmed = anchor2["index"] + PIVOT_SIDE
    anchor2["confirmed_ns"] = _close_ns(opens, confirmed, LINE_MINUTES)
    for index in range(confirmed, len(frame)):
        projected = project_price(
            anchor1["epoch_ns"],
            anchor1["price"],
            anchor2["epoch_ns"],
            anchor2["price"],
            _close_ns(opens, index, LINE_MINUTES),
        )
        if projected is None:
            continue
        bar_atr = float(atr[index]) if index < len(atr) else float("nan")
        if _breaks_line(direction, float(closes[index]), projected, bar_atr):
            return {"direction": direction, "status": "cleared", "anchor1": anchor1, "anchor2": anchor2}
    return {"direction": direction, "status": "line", "anchor1": anchor1, "anchor2": anchor2}


def bounce_bar(
    *,
    direction: str,
    high: float,
    low: float,
    close: float,
    line: float,
    atr: float,
) -> bool:
    """True when the extreme tags the line and the close rejects it."""
    if not np.isfinite(atr) or atr <= 0 or not np.isfinite(line):
        return False
    tolerance = PROXIMITY * atr
    if direction == "LONG":
        return abs(low - line) <= tolerance and close > line
    if direction == "SHORT":
        return abs(high - line) <= tolerance and close < line
    return False


def _bar_bounce(structure: dict, opens: np.ndarray, highs, lows, closes, atr: np.ndarray, index: int, minutes: int) -> dict | None:
    if structure.get("status") != "line":
        return None
    anchor2 = structure["anchor2"]
    # The swing is known only after the 1-minute bar to its right has closed.
    confirmed_ns = anchor2.get("confirmed_ns")
    if confirmed_ns is None:
        confirmed_ns = anchor2["epoch_ns"] + (PIVOT_SIDE + 1) * LINE_MINUTES * 60 * _NS
    close_ns = _close_ns(opens, index, minutes)
    if close_ns < confirmed_ns:
        return None
    anchor1 = structure["anchor1"]
    projected = project_price(anchor1["epoch_ns"], anchor1["price"], anchor2["epoch_ns"], anchor2["price"], close_ns)
    if projected is None or index >= len(atr) or not np.isfinite(atr[index]):
        return None
    if not bounce_bar(
        direction=structure["direction"],
        high=float(highs[index]),
        low=float(lows[index]),
        close=float(closes[index]),
        line=projected,
        atr=float(atr[index]),
    ):
        return None
    return {"line": float(projected), "atr": float(atr[index]), "index": index}


def _alert(symbol: str, structure: dict, minutes: int, frame: pd.DataFrame, hit: dict) -> dict:
    index = hit["index"]
    direction = structure["direction"]
    extreme = float(frame["low"].iloc[index] if direction == "LONG" else frame["high"].iloc[index])
    return {
        "module": "trendline_bounce",
        "type": f"{symbol} TTF 1m TRENDLINE BOUNCE",
        "symbol": symbol,
        "direction": direction,
        "timeframe": minutes,
        "ttf_state": "OVERSOLD" if direction == "LONG" else "OVERBOUGHT",
        "note": "1m trendline bounce while TTF is active",
        "reference_price": round(float(frame["close"].iloc[index]), 2),
        "bar_time": frame["date"].iloc[index],
        "trendline": round(hit["line"], 2),
        "extreme": round(extreme, 2),
        "atr": round(hit["atr"], 2),
    }


def _point(epoch_ns: int, price: float) -> dict:
    stamp = pd.to_datetime(epoch_ns, utc=True)
    return {"time": format_bar_time(stamp), "epoch": int(stamp.timestamp()), "price": round(float(price), 2)}


def public_view(structure: dict | None, frame: pd.DataFrame | None) -> dict | None:
    """Dashboard payload. A cleared or missing line carries no points to plot."""
    if structure is None:
        return None
    state = "OVERSOLD" if structure["direction"] == "LONG" else "OVERBOUGHT"
    if structure["status"] != "line" or frame is None:
        return {
            "active": structure["status"] == "waiting",
            "status": structure["status"],
            "direction": structure["direction"],
            "state": state,
        }
    opens = _opens_ns(frame)
    highs = frame["high"].to_numpy(dtype=float)
    lows = frame["low"].to_numpy(dtype=float)
    closes = frame["close"].to_numpy(dtype=float)
    atr = wilder_atr(highs, lows, closes)
    anchor1 = structure["anchor1"]
    anchor2 = structure["anchor2"]
    start = max(0, len(frame) - CHART_BARS)
    bars = []
    for index in range(start, len(frame)):
        hit = _bar_bounce(structure, opens, highs, lows, closes, atr, index, LINE_MINUTES)
        bars.append(
            {
                "epoch": int(pd.to_datetime(int(opens[index]), utc=True).timestamp()),
                "high": round(float(highs[index]), 2),
                "low": round(float(lows[index]), 2),
                "close": round(float(closes[index]), 2),
                "bounce": hit is not None,
            }
        )
    projected = project_price(
        anchor1["epoch_ns"],
        anchor1["price"],
        anchor2["epoch_ns"],
        anchor2["price"],
        _close_ns(opens, len(frame) - 1, LINE_MINUTES),
    )
    return {
        "active": True,
        "status": "line",
        "direction": structure["direction"],
        "state": state,
        "anchor1": _point(anchor1["epoch_ns"], anchor1["price"]),
        "anchor2": _point(anchor2["epoch_ns"], anchor2["price"]),
        "projected": None if projected is None else round(float(projected), 2),
        "bars": bars,
    }


def latest_alerts(symbol: str, structure: dict | None, frame_1m: pd.DataFrame | None) -> list[dict]:
    """Bounce on the newest closed 1-minute bar."""
    if structure is None or structure.get("status") != "line" or frame_1m is None or frame_1m.empty:
        return []
    opens = _opens_ns(frame_1m)
    highs = frame_1m["high"].to_numpy(dtype=float)
    lows = frame_1m["low"].to_numpy(dtype=float)
    closes = frame_1m["close"].to_numpy(dtype=float)
    atr = wilder_atr(highs, lows, closes)
    hit = _bar_bounce(structure, opens, highs, lows, closes, atr, len(frame_1m) - 1, LINE_MINUTES)
    if hit is None:
        return []
    return [_alert(symbol, structure, LINE_MINUTES, frame_1m, hit)]


def evaluate_symbol(
    symbol: str,
    frame_1m: pd.DataFrame | None,
    frame_3m: pd.DataFrame | None,
    frame_5m: pd.DataFrame | None,
    oversold: float,
    overbought: float,
    now,
    direction: str | None = None,
    episode_ns: int | None = None,
) -> tuple[dict | None, list[dict]]:
    """Return the dashboard structure and any bounce alerts for one symbol."""
    if direction is None or episode_ns is None:
        if frame_1m is None or frame_3m is None or frame_5m is None:
            return None, []
        rsi_1m = calculate_rsi_on_ha(frame_1m)
        rsi_3m = calculate_rsi_on_ha(frame_3m)
        rsi_5m = calculate_rsi_on_ha(frame_5m)
        if rsi_1m is None or rsi_3m is None or rsi_5m is None:
            return None, []
        direction, episode_ns = discover_episode(
            frame_1m,
            rsi_1m.to_numpy(dtype=float),
            frame_3m,
            rsi_3m.to_numpy(dtype=float),
            frame_5m,
            rsi_5m.to_numpy(dtype=float),
            oversold,
            overbought,
            now,
        )
    if direction is None or episode_ns is None:
        return None, []
    # The live gate is the same read the RSI table uses. A history-only
    # episode cannot keep a line the table has already cleared.
    if frame_1m is not None and frame_3m is not None and frame_5m is not None:
        readings = {minutes: evaluate_frame(frame, minutes, now=now) for minutes, frame in ((1, frame_1m), (3, frame_3m), (5, frame_5m))}
        live = ttf_directions(readings, oversold, overbought)
        if direction not in live:
            return None, []
    closed_1 = closed_bars(frame_1m, LINE_MINUTES, now)
    structure = build_structure(closed_1, direction, episode_ns)
    plotted = closed_1 if structure and structure.get("status") == "line" else None
    return public_view(structure, plotted), latest_alerts(symbol, structure, closed_1)


def scan_trendline(now=None, settings: dict | None = None) -> tuple[list[dict], dict]:
    """Bounce alerts plus one dashboard structure per symbol."""
    active = coerce_settings(settings) if settings is not None else load_settings()
    oversold = float(active["RSI_OVERSOLD"])
    overbought = float(active["RSI_OVERBOUGHT"])
    current = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if current.tzinfo is None:
        current = current.tz_localize("UTC")
    alerts: list[dict] = []
    views: dict[str, dict] = {}
    frames: dict[tuple[str, int], pd.DataFrame | None] = {}
    for minutes in TIMEFRAMES:
        for symbol in SYMBOLS:
            try:
                frames[(symbol, minutes)] = fetch_bars(symbol, minutes)
            except Exception:
                log.exception("Failed to load %s %sm for the trendline", symbol, minutes)
                frames[(symbol, minutes)] = None
    for symbol in SYMBOLS:
        try:
            view, found = evaluate_symbol(
                symbol,
                frames.get((symbol, 1)),
                frames.get((symbol, 3)),
                frames.get((symbol, 5)),
                oversold,
                overbought,
                current,
            )
        except Exception:
            log.exception("Trendline failed for %s", symbol)
            view, found = None, []
        if view is not None:
            views[symbol] = view
        alerts.extend(found)
    return alerts, views


class TrendlineRouter:
    """Send one bounce per closed bar, then stay quiet for three bars of that timeframe."""

    def __init__(self):
        self._last: dict[tuple, pd.Timestamp] = {}

    def dispatch(self, alerts: list[dict]) -> list[dict]:
        fresh = []
        for alert in alerts:
            key = (alert.get("symbol"), alert.get("timeframe"))
            opened = _as_utc(alert.get("bar_time"))
            minutes = int(alert.get("timeframe") or 1)
            previous = self._last.get(key)
            if previous is not None:
                gap = (opened - previous).total_seconds() / (minutes * 60)
                if gap < COOLDOWN_BARS + 1:
                    continue
            self._last[key] = opened
            fresh.append(alert)
        for alert in fresh:
            send_alert(alert)
        return fresh
