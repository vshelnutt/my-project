"""Trend-following candidate detectors T1–T4 (offline, pure).

Each detector consumes a per-symbol series bundle built once from the
full 1-minute history (``build_symbol_series``) and emits signal dicts
``{time, close_ns, symbol, strategy, direction, side,
reference_price}`` where ``time`` is the CT close of the completed bar
that triggered. Zero lookahead: every input at bar *i* comes from bars
closed at or before bar *i* (15m regime/trend from the last completed
15m bucket, VWAP levels from 1m bars completed before the 5m bar
opens). The replay engine in ``backtest.py`` fills signals on the next
1m open and owns basket caps, the 2-strike lockout, cooldowns, and the
session flatten — detectors never see positions.

Candidates (all use the shared trend bracket in backtest: stop 0.40%,
TP1 1 @ +0.30%, TP2 1 @ +0.60% static, runner trail 0.30%):

- ``T1_ORB15`` / ``T1_ORB30`` — Opening Range Breakout. OR = high/low
  of 08:30–08:45 (or 08:30–09:00) CT 1m bars. The first 1m close beyond
  the range after it completes emits in the breakout direction when
  aligned with the 15m EMA20 slope and the regime is RANGING or
  TRENDING (ATR15% inside [0.15, 0.75]). One shot per symbol-day: a
  misaligned first close ends that day's ORB.
- ``T2_EMA_PULLBACK`` — TRENDING regime + 15m EMA20/50 trend. LONG
  trigger: completed 5m bar touches the 5m EMA20 and closes back above
  it, or 5m RSI recovers from <=45 to above 45 with close above EMA20
  (SHORT mirrors at 55). Reference is the 5m close.
- ``T3_DONCHIAN`` — TRENDING + 15m trend. LONG: 5m close makes a fresh
  cross above the prior-20-bar 5m high (SHORT mirrors below the low).
- ``T4_VWAP`` — TRENDING + 15m trend. LONG: 5m pullback to the
  session VWAP+1.0σ band (prior close above the band, current low
  touches it, current close back above). SHORT mirrors at VWAP−1.0σ.
  Session VWAP/σ are equal-weighted over typical prices from 08:30 CT
  (the bar cache carries no volume), matching
  ``backtest._session_vwap_z_series``.

Entry time-of-day gating (RTH window, opening blackout) lives in the
backtest runner, mirroring the live guards.
"""

from __future__ import annotations

import math
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from data_fetcher import resample_ohlc
from indicators import adx_series, atr_series, ema_series, wilders_rsi
from regime import (
    TRENDING,
    classify_regime,
    ema20_50_trend,
    ema20_slope_series,
    orb_allowed,
)

CT = ZoneInfo("America/Chicago")

# Shared trend bracket (percent distances, anchored off the fill).
TREND_STOP_PCT = 0.40
TREND_TARGET_PCT = 0.60  # TP1 at half target = +0.30%
TREND_TRAIL_PCT = 0.30

ORB_START_MIN = 8 * 60 + 30  # 08:30 CT
ORB_WINDOWS = (15, 30)
DONCHIAN_BARS = 20
VWAP_BAND_SIGMA = 1.0
VWAP_MIN_SESSION_BARS = 10
VWAP_SESSION_START_MIN = 8 * 60 + 30

T1_ORB15 = "T1_ORB15"
T1_ORB30 = "T1_ORB30"
T2_EMA_PULLBACK = "T2_EMA_PULLBACK"
T3_DONCHIAN = "T3_DONCHIAN"
T4_VWAP = "T4_VWAP"
TREND_CANDIDATES = (T1_ORB15, T1_ORB30, T2_EMA_PULLBACK, T3_DONCHIAN, T4_VWAP)


def _close_ns(opens_ns: np.ndarray, minutes: int) -> np.ndarray:
    return opens_ns + int(minutes) * 60 * 1_000_000_000


def _signal(series: dict, close_ns: int, strategy: str, direction: str, reference: float) -> dict:
    return {
        "time": pd.Timestamp(int(close_ns), tz="UTC").tz_convert(CT).to_pydatetime(),
        "close_ns": int(close_ns),
        "symbol": series["symbol"],
        "strategy": strategy,
        "direction": direction,
        "side": "BUY" if direction == "LONG" else "SELL",
        "reference_price": float(reference),
    }


def _last15_index(series: dict, close_ns: int) -> int:
    """Last completed 15m bucket index at ``close_ns`` (-1 = none)."""
    closes15 = series["closes15_ns"]
    if len(closes15) == 0:
        return -1
    return int(np.searchsorted(closes15, int(close_ns), side="right") - 1)


def build_symbol_series(frame_1m: pd.DataFrame | None, symbol: str) -> dict:
    """Precompute completed-bar indicator arrays for one symbol's 1m frame.

    Arrays are aligned to their own bar opens (``*_ns`` columns are UTC
    nanosecond opens; ``closes*_ns`` adds the bar length). Regime/trend
    lookups always resolve through the last bucket whose close is at or
    before the signal bar's close.
    """
    series: dict = {
        "symbol": symbol,
        "opens1_ns": np.empty(0, dtype=np.int64),
        "closes1_ns": np.empty(0, dtype=np.int64),
    }
    if frame_1m is None or getattr(frame_1m, "empty", True):
        for key in (
            "open1", "high1", "low1", "close1", "minute1", "day1",
            "vwap1", "sigma1", "vwap_count1",
            "opens15_ns", "closes15_ns", "opens5_ns", "closes5_ns",
            "high5", "low5", "close5", "ema20_5", "rsi5",
        ):
            series[key] = np.empty(0, dtype=float)
        series["adx15"] = []
        series["atr15_pct"] = []
        series["regime15"] = []
        series["trend15"] = []
        series["slope15"] = np.empty(0, dtype=float)
        return series

    frame = frame_1m.copy()
    frame["date"] = pd.to_datetime(frame["date"], utc=True)
    frame = frame.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    opens1 = pd.to_datetime(frame["date"], utc=True)
    opens1_ns = opens1.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    ct_stamps = opens1.dt.tz_convert(CT)
    minute1 = (ct_stamps.dt.hour * 60 + ct_stamps.dt.minute).to_numpy(dtype=np.int64)
    day1 = np.array([d.toordinal() for d in ct_stamps.dt.date], dtype=np.int64)
    high1 = frame["high"].to_numpy(dtype=float)
    low1 = frame["low"].to_numpy(dtype=float)
    close1 = frame["close"].to_numpy(dtype=float)

    # Session VWAP / sigma levels per 1m bar (typical price, from 08:30 CT).
    count = len(close1)
    vwap1 = np.full(count, np.nan)
    sigma1 = np.full(count, np.nan)
    vwap_count1 = np.zeros(count, dtype=np.int64)
    typical = (high1 + low1 + close1) / 3.0
    current_day = None
    bar_count = 0
    total = 0.0
    total_sq = 0.0
    for i in range(count):
        day = int(day1[i])
        if day != current_day:
            current_day = day
            bar_count = 0
            total = 0.0
            total_sq = 0.0
        if int(minute1[i]) < VWAP_SESSION_START_MIN:
            continue
        price = float(typical[i])
        bar_count += 1
        total += price
        total_sq += price * price
        vwap_count1[i] = bar_count
        if bar_count >= 2:
            vwap = total / bar_count
            variance = total_sq / bar_count - vwap * vwap
            vwap1[i] = vwap
            sigma1[i] = math.sqrt(variance) if variance > 0 else 0.0

    frame15 = resample_ohlc(frame, 15)
    if frame15 is not None and not frame15.empty:
        opens15_ns = (
            pd.to_datetime(frame15["date"], utc=True).to_numpy(dtype="datetime64[ns]").astype(np.int64)
        )
        closes15_arr = frame15["close"].to_numpy(dtype=float)
        adx15 = [float(v) for v in adx_series(frame15["high"], frame15["low"], frame15["close"], 14)]
        atr_values = atr_series(frame15["high"], frame15["low"], frame15["close"], 14)
        atr15_pct = [
            (float(a) / float(c) * 100.0) if (math.isfinite(float(a)) and float(c) > 0) else float("nan")
            for a, c in zip(atr_values, closes15_arr)
        ]
        regime15 = [classify_regime(adx15[i], atr15_pct[i]) for i in range(len(adx15))]
        trend15 = ema20_50_trend(closes15_arr.tolist())
        slope15 = np.asarray(ema20_slope_series(closes15_arr.tolist(), lookback=3), dtype=float)
        closes15_ns = _close_ns(opens15_ns, 15)
    else:
        opens15_ns = np.empty(0, dtype=np.int64)
        closes15_ns = np.empty(0, dtype=np.int64)
        adx15, atr15_pct, regime15, trend15 = [], [], [], []
        slope15 = np.empty(0, dtype=float)

    frame5 = resample_ohlc(frame, 5)
    if frame5 is not None and not frame5.empty:
        opens5_ns = (
            pd.to_datetime(frame5["date"], utc=True).to_numpy(dtype="datetime64[ns]").astype(np.int64)
        )
        close5 = frame5["close"].to_numpy(dtype=float)
        ema20_5 = ema_series(close5.tolist(), 20)
        rsi5 = wilders_rsi(pd.Series(close5), 14).to_numpy(dtype=float)
        closes5_ns = _close_ns(opens5_ns, 5)
    else:
        opens5_ns = np.empty(0, dtype=np.int64)
        closes5_ns = np.empty(0, dtype=np.int64)
        close5 = np.empty(0, dtype=float)
        ema20_5 = []
        rsi5 = np.empty(0, dtype=float)

    series.update(
        {
            "opens1_ns": opens1_ns,
            "closes1_ns": _close_ns(opens1_ns, 1),
            "open1": frame["open"].to_numpy(dtype=float),
            "high1": high1,
            "low1": low1,
            "close1": close1,
            "minute1": minute1,
            "day1": day1,
            "vwap1": vwap1,
            "sigma1": sigma1,
            "vwap_count1": vwap_count1,
            "opens15_ns": opens15_ns,
            "closes15_ns": closes15_ns,
            "adx15": adx15,
            "atr15_pct": atr15_pct,
            "regime15": regime15,
            "trend15": trend15,
            "slope15": slope15,
            "opens5_ns": opens5_ns,
            "closes5_ns": closes5_ns,
            "high5": frame5["high"].to_numpy(dtype=float) if frame5 is not None and not frame5.empty else np.empty(0),
            "low5": frame5["low"].to_numpy(dtype=float) if frame5 is not None and not frame5.empty else np.empty(0),
            "close5": close5,
            "ema20_5": ema20_5,
            "rsi5": rsi5,
        }
    )
    return series


def _regime_trend_at(series: dict, close_ns: int) -> tuple[str | None, str | None, float, float]:
    """(regime, 15m trend, 15m EMA20 slope, ADX15) from the last completed 15m bar."""
    idx = _last15_index(series, close_ns)
    if idx < 0:
        return None, None, float("nan"), float("nan")
    regime = series["regime15"][idx] if idx < len(series["regime15"]) else None
    trend = series["trend15"][idx] if idx < len(series["trend15"]) else None
    slope = float(series["slope15"][idx]) if idx < len(series["slope15"]) else float("nan")
    adx = float(series["adx15"][idx]) if idx < len(series["adx15"]) else float("nan")
    return regime, trend, slope, adx


def orb_signals(series: dict, or_minutes: int = 15) -> list[dict]:
    """T1 Opening Range Breakout signals for one symbol (see module doc)."""
    label = T1_ORB15 if int(or_minutes) == 15 else T1_ORB30
    signals: list[dict] = []
    day1 = series["day1"]
    minute1 = series["minute1"]
    if len(day1) == 0:
        return signals
    or_end = ORB_START_MIN + int(or_minutes)
    for day in sorted({int(d) for d in day1}):
        day_idx = np.flatnonzero(day1 == day)
        minutes = minute1[day_idx]
        or_mask = (minutes >= ORB_START_MIN) & (minutes < or_end)
        if int(or_mask.sum()) < 5:
            continue
        or_positions = day_idx[or_mask]
        or_high = float(np.max(series["high1"][or_positions]))
        or_low = float(np.min(series["low1"][or_positions]))
        for pos in day_idx[minutes >= or_end]:
            close = float(series["close1"][pos])
            if close > or_high:
                direction = "LONG"
            elif close < or_low:
                direction = "SHORT"
            else:
                continue
            close_ns = int(series["closes1_ns"][pos])
            regime, _trend, slope, _adx = _regime_trend_at(series, close_ns)
            aligned = slope > 0 if direction == "LONG" else slope < 0
            if aligned and orb_allowed(regime):
                signals.append(_signal(series, close_ns, label, direction, close))
            break  # first close beyond the range decides the day
    return signals


def ema_pullback_signals(series: dict, adx_min: float = 25.0) -> list[dict]:
    """T2 5m EMA20 pullback signals (TRENDING regime, 15m trend aligned).

    ``adx_min`` tightens the trend gate beyond the classifier's 25:
    only bars whose last completed 15m ADX is at least ``adx_min``
    fire (missing ADX never fires).
    """
    signals: list[dict] = []
    closes5 = series["close5"]
    count = len(closes5)
    if count < 2:
        return signals
    close_ns5 = series["closes5_ns"]
    for i in range(1, count):
        close_ns = int(close_ns5[i])
        regime, trend, _slope, adx = _regime_trend_at(series, close_ns)
        if regime != TRENDING or trend not in ("UP", "DOWN"):
            continue
        if not math.isfinite(adx) or adx < float(adx_min):
            continue
        ema20 = series["ema20_5"][i] if i < len(series["ema20_5"]) else float("nan")
        if not math.isfinite(float(ema20)):
            continue
        ema20 = float(ema20)
        close = float(closes5[i])
        rsi_prev = float(series["rsi5"][i - 1])
        rsi_now = float(series["rsi5"][i])
        if trend == "UP":
            touch_hold = float(series["low5"][i]) <= ema20 <= close
            rsi_recover = (
                math.isfinite(rsi_prev) and math.isfinite(rsi_now)
                and rsi_prev <= 45.0 and rsi_now > 45.0 and close > ema20
            )
            if touch_hold or rsi_recover:
                signals.append(_signal(series, close_ns, T2_EMA_PULLBACK, "LONG", close))
        else:
            touch_hold = float(series["high5"][i]) >= ema20 >= close
            rsi_recover = (
                math.isfinite(rsi_prev) and math.isfinite(rsi_now)
                and rsi_prev >= 55.0 and rsi_now < 55.0 and close < ema20
            )
            if touch_hold or rsi_recover:
                signals.append(_signal(series, close_ns, T2_EMA_PULLBACK, "SHORT", close))
    return signals


def donchian_signals(series: dict, adx_min: float = 25.0) -> list[dict]:
    """T3 5m 20-bar Donchian breakout signals (TRENDING, trend aligned).

    ``adx_min`` tightens the trend gate as in :func:`ema_pullback_signals`.
    """
    signals: list[dict] = []
    closes5 = series["close5"]
    highs5 = series["high5"]
    lows5 = series["low5"]
    count = len(closes5)
    if count <= DONCHIAN_BARS:
        return signals
    close_ns5 = series["closes5_ns"]
    for i in range(DONCHIAN_BARS, count):
        close_ns = int(close_ns5[i])
        regime, trend, _slope, adx = _regime_trend_at(series, close_ns)
        if regime != TRENDING or trend not in ("UP", "DOWN"):
            continue
        if not math.isfinite(adx) or adx < float(adx_min):
            continue
        close = float(closes5[i])
        prev_close = float(closes5[i - 1])
        if trend == "UP":
            prior_high = float(np.max(highs5[i - DONCHIAN_BARS:i]))
            if close > prior_high and prev_close <= prior_high:
                signals.append(_signal(series, close_ns, T3_DONCHIAN, "LONG", close))
        else:
            prior_low = float(np.min(lows5[i - DONCHIAN_BARS:i]))
            if close < prior_low and prev_close >= prior_low:
                signals.append(_signal(series, close_ns, T3_DONCHIAN, "SHORT", close))
    return signals


def vwap_continuation_signals(series: dict) -> list[dict]:
    """T4 VWAP band pullback-continuation signals (TRENDING, aligned)."""
    signals: list[dict] = []
    closes5 = series["close5"]
    count = len(closes5)
    if count < 2:
        return signals
    opens1 = series["opens1_ns"]
    if len(opens1) == 0:
        return signals
    close_ns5 = series["closes5_ns"]
    opens5 = series["opens5_ns"]
    for i in range(1, count):
        close_ns = int(close_ns5[i])
        regime, trend, _slope, _adx = _regime_trend_at(series, close_ns)
        if regime != TRENDING or trend not in ("UP", "DOWN"):
            continue
        # VWAP levels from 1m bars completed before this 5m bar opens.
        j = int(np.searchsorted(opens1, int(opens5[i]), side="right") - 1)
        if j < 0 or int(series["vwap_count1"][j]) < VWAP_MIN_SESSION_BARS:
            continue
        vwap = float(series["vwap1"][j])
        sigma = float(series["sigma1"][j])
        if not (math.isfinite(vwap) and math.isfinite(sigma) and sigma > 0):
            continue
        close = float(closes5[i])
        prev_close = float(closes5[i - 1])
        if trend == "UP":
            band = vwap + VWAP_BAND_SIGMA * sigma
            if prev_close > band and float(series["low5"][i]) <= band and close > band:
                signals.append(_signal(series, close_ns, T4_VWAP, "LONG", close))
        else:
            band = vwap - VWAP_BAND_SIGMA * sigma
            if prev_close < band and float(series["high5"][i]) >= band and close < band:
                signals.append(_signal(series, close_ns, T4_VWAP, "SHORT", close))
    return signals


def candidate_signals(series: dict, adx_min: float = 25.0) -> dict[str, list[dict]]:
    """All five candidate signal lists for one symbol's series bundle.

    ``adx_min`` tightens only T2/T3 (see their detectors); T1/T4 keep
    the classifier's TRENDING gate at 25.
    """
    return {
        T1_ORB15: orb_signals(series, 15),
        T1_ORB30: orb_signals(series, 30),
        T2_EMA_PULLBACK: ema_pullback_signals(series, adx_min=adx_min),
        T3_DONCHIAN: donchian_signals(series, adx_min=adx_min),
        T4_VWAP: vwap_continuation_signals(series),
    }


def all_candidate_signals(
    series_by_symbol: dict[str, dict], adx_min: float = 25.0
) -> dict[str, list[dict]]:
    """Signals for every symbol merged per candidate, sorted by time."""
    merged: dict[str, list[dict]] = {key: [] for key in TREND_CANDIDATES}
    for series in (series_by_symbol or {}).values():
        for key, rows in candidate_signals(series, adx_min=adx_min).items():
            merged[key].extend(rows)
    for rows in merged.values():
        rows.sort(key=lambda row: (int(row["close_ns"]), str(row["symbol"])))
    return merged


def passes_walk_forward(is_stats: dict | None, oos_stats: dict | None) -> bool:
    """Strict promotion gate: positive PnL and PF > 1.25 in BOTH halves.

    ``is_stats`` / ``oos_stats`` are bucket-stat dicts with ``trades``,
    ``net_pnl``, and ``profit_factor`` keys (see
    ``backtest._trade_bucket_stats``). Zero-trade halves never pass.
    """
    for stats in (is_stats, oos_stats):
        if not stats or int(stats.get("trades") or 0) <= 0:
            return False
        if float(stats.get("net_pnl") or 0.0) <= 0:
            return False
        if not float(stats.get("profit_factor") or 0.0) > 1.25:
            return False
    return True
