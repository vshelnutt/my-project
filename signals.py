"""Triple-timeframe HA-RSI signals.

1m (the chart timeframe) reads the live forming bar.
3m and 5m read the last confirmed bar while a new bar is forming, matching
Pine ``rsiact[barstate.isrealtime ? 1 : 0]``. RSI itself is always calculated
on the full fetched history before that index is chosen.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime

import pandas as pd

from config import (
    DIVERGENCE_LOOKBACK,
    SYMBOLS,
    TIMEFRAMES,
    TRADE_SYMBOLS,
)
from checklist import DONCHIAN_BARS, build_mr_alignment
from data_fetcher import ET, fetch_bars, fetch_summary, front_contract_labels, resample_ohlc
from indicators import adx_series, atr_series, average_range, calculate_rsi_on_ha, detect_rsi_divergence, ema_last, trend5_metrics
from regime import ema20_50_trend
from settings_store import coerce_settings, load_settings
from strategies.trend_following import build_symbol_series, donchian_signals

log = logging.getLogger("scanner.signals")


def select_bar_index(timeframe_minutes: int, last_bar_forming: bool) -> int:
    """Bar position to read. -1 is the newest bar, -2 is the prior closed bar."""
    if timeframe_minutes == 1 or not last_bar_forming:
        return -1
    return -2


def bar_is_forming(timestamp, minutes: int, now=None) -> bool:
    """True when the wall clock is still inside the bar that opens at ``timestamp``."""
    opened = pd.Timestamp(timestamp)
    if opened.tzinfo is None:
        opened = opened.tz_localize("UTC")
    else:
        opened = opened.tz_convert("UTC")
    current = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if current.tzinfo is None:
        current = current.tz_localize("UTC")
    else:
        current = current.tz_convert("UTC")
    return current < opened + pd.Timedelta(minutes=minutes)


def _as_utc(timestamp) -> pd.Timestamp:
    opened = pd.Timestamp(timestamp)
    if opened.tzinfo is None:
        return opened.tz_localize("UTC")
    return opened.tz_convert("UTC")


def format_bar_time(timestamp) -> str:
    if timestamp is None:
        return "—"
    et = _as_utc(timestamp).tz_convert(ET)
    return et.strftime("%m-%d %H:%M ET")


def evaluate_frame(df: pd.DataFrame | None, minutes: int, now=None) -> dict | None:
    """RSI, divergence, and the bar they were read from. None when the frame is unusable."""
    if df is None or df.empty or "date" not in df.columns:
        return None
    rsi = calculate_rsi_on_ha(df)
    if rsi is None or len(rsi) != len(df):
        return None

    forming = bar_is_forming(df["date"].iloc[-1], minutes, now=now)
    index = select_bar_index(minutes, forming)
    if index == -2 and len(df) < 2:
        return None

    value = rsi.iloc[index]
    if pd.isna(value):
        return None

    if index == -2:
        view_df = df.iloc[:-1]
        view_rsi = rsi.iloc[:-1]
    else:
        view_df = df
        view_rsi = rsi

    close = df["close"].iloc[index]
    if pd.isna(close):
        return None

    # Extension-guard inputs for the chosen bar: EMA9 of closes up to this
    # bar, this bar's range/directional move, and the average range of the
    # prior 20 bars (the trigger bar itself is excluded from the average).
    position = index if index >= 0 else len(df) + index
    # ``index`` is -1 for the live 1m bar: iloc[:index+1] would be empty,
    # so slice by the resolved position ("closes up to this bar").
    prefix = df.iloc[: position + 1]
    open_price = float(df["open"].iloc[index]) if "open" in df.columns else float(close)
    high_price = float(df["high"].iloc[index]) if "high" in df.columns else float(close)
    low_price = float(df["low"].iloc[index]) if "low" in df.columns else float(close)
    if "high" in df.columns and "low" in df.columns and position > 0:
        avg_range = average_range(df["high"].iloc[:position], df["low"].iloc[:position])
    elif "high" in df.columns and "low" in df.columns:
        avg_range = average_range(prefix["high"], prefix["low"])
    else:
        avg_range = None

    # 5-minute trend-filter inputs (EMA20 slope + ATR14) are measured on
    # COMPLETED 5m bars only: a still-forming last bar is dropped so it
    # cannot leak into the slope the trader's SKIP_EMA_SLOPE guard uses.
    trend5 = None
    if minutes == 5 and "high" in df.columns and "low" in df.columns:
        trend5 = trend5_metrics(
            df["close"].tolist(),
            df["high"].tolist(),
            df["low"].tolist(),
            drop_last=bool(forming),
        )

    return {
        "rsi": float(value),
        "bar": df["date"].iloc[index],
        "close": float(close),
        "forming": forming,
        "ema20_5m": None if trend5 is None else trend5["ema20"],
        "ema20_slope_5m": None if trend5 is None else trend5["slope"],
        "atr14_5m": None if trend5 is None else trend5["atr14"],
        "divergence": detect_rsi_divergence(view_df, view_rsi, DIVERGENCE_LOOKBACK),
        "bars": len(df),
        "ema9": ema_last(prefix["close"].tolist()),
        # 50-period EMA of closes up to this bar; on 1m it drives the
        # dynamic TP2 target (TP2 (1M 50 EMA)) in the trader/dashboard.
        "ema50": ema_last(
            [float(c) for c in prefix["close"].tolist() if c is not None and math.isfinite(float(c))],
            period=50,
        ),
        "open": open_price,
        "high": high_price,
        "low": low_price,
        "trigger_range": high_price - low_price,
        "trigger_move": float(close) - open_price,
        "avg_range": avg_range,
    }


def _rsi_fields(data: dict, minutes: int) -> dict:
    def _rounded(symbol: str):
        readings = data.get(symbol) or {}
        reading = readings.get(minutes)
        if reading is None:
            return None
        return round(reading["rsi"], 2)

    return {
        "spy_rsi": _rounded("SPY"),
        "qqq_rsi": _rounded("QQQ"),
        "iwm_rsi": _rounded("IWM"),
    }


def ttf_directions(
    readings: dict,
    oversold_level: float,
    overbought_level: float,
) -> list[str]:
    """LONG and/or SHORT when every timeframe on this ticker is past the threshold."""
    oversold = all(
        readings.get(minutes) is not None and readings[minutes]["rsi"] <= oversold_level
        for minutes in TIMEFRAMES
    )
    overbought = all(
        readings.get(minutes) is not None and readings[minutes]["rsi"] >= overbought_level
        for minutes in TIMEFRAMES
    )
    directions: list[str] = []
    if oversold:
        directions.append("LONG")
    if overbought:
        directions.append("SHORT")
    return directions


def mr_alignment_for(data, direction, oversold_level=30.0, overbought_level=70.0) -> dict:
    """MES/MNQ/M2K MR alignment over scan readings ``data[symbol][minutes]``.

    Same definition as ``backtest.py --test-confluence``: per index,
    1m/3m/5m HA RSI all beyond the thresholds in ``direction`` plus
    the 1m EMA9 leg (see ``checklist.build_mr_alignment``). Readings
    are the live ``evaluate_frame`` outputs for this scan cycle.
    """
    index_values = {}
    for symbol, root in SYMBOLS.items():
        by_tf = (data or {}).get(symbol) or {}
        one = by_tf.get(1) or {}
        rsi_map = {minutes: (by_tf.get(minutes) or {}).get("rsi") for minutes in TIMEFRAMES}
        index_values[root] = (rsi_map, one.get("close"), one.get("ema9"))
    return build_mr_alignment(index_values, direction, oversold_level, overbought_level)


def _alert(symbol: str, kind: str, timeframe, note: str, direction: str, data: dict, anchor_minutes: int) -> dict:
    reading = data[symbol].get(1) or data[symbol].get(anchor_minutes)
    payload = {
        "type": f"{symbol} {kind}",
        "symbol": symbol,
        "direction": direction,
        "timeframe": timeframe,
        "note": note,
        "reference_price": None if reading is None else round(reading["close"], 2),
        "bar_time": None if reading is None else reading["bar"],
        # 1m EMA9 / average range feed the trader's normalized basket
        # setup score (ATR-style stretch leg); see trader.setup_score.
        "ema9_1m": None if reading is None else reading.get("ema9"),
        "avg_range_1m": None if reading is None else reading.get("avg_range"),
        "ema50_1m": None if reading is None else reading.get("ema50"),
        "ema20_5m": None if not data[symbol].get(5) else data[symbol][5].get("ema20_5m"),
        "ema20_slope_5m": None if not data[symbol].get(5) else data[symbol][5].get("ema20_slope_5m"),
        "atr14_5m": None if not data[symbol].get(5) else data[symbol][5].get("atr14_5m"),
    }
    payload.update(_rsi_fields(data, anchor_minutes if not isinstance(timeframe, int) else timeframe))
    return payload


def _completed_buckets(frame, minutes: int, now=None):
    """Clock-aligned buckets closed at or before ``now`` (or None).

    ``now`` defaults to the last 1m close in the frame, so a
    still-forming bucket never reaches the regime gates.
    """
    if frame is None or getattr(frame, "empty", True):
        return None
    buckets = resample_ohlc(frame, minutes)
    if buckets is None or buckets.empty:
        return None
    closes = pd.to_datetime(buckets["date"], utc=True) + pd.Timedelta(minutes=int(minutes))
    if now is not None:
        as_of = pd.Timestamp(now)
        as_of = as_of.tz_localize("UTC") if as_of.tzinfo is None else as_of.tz_convert("UTC")
    else:
        as_of = pd.to_datetime(frame["date"], utc=True).max() + pd.Timedelta(minutes=1)
    buckets = buckets.loc[closes <= as_of]
    return buckets if not buckets.empty else None


def _completed_15m_buckets(frame, now=None):
    """Completed 15m buckets for the regime gates (see _completed_buckets)."""
    return _completed_buckets(frame, 15, now=now)


def _donchian_channel_value(frame, now=None) -> dict:
    """Live 5m 20-bar Donchian channel from completed 5m buckets.

    Levels are the prior-20-bar high/low excluding the latest completed
    5m bar (the same window the T3 detector breaks out of); ``close_5m``
    is that latest completed close. Display-only: this helper never
    feeds entries, so a still-forming 5m bar cannot move the levels.
    """
    result = {
        "high_20": None,
        "low_20": None,
        "close_5m": None,
        "prev_close_5m": None,
        "raw_breakout_direction": None,
        "fresh_cross": False,
    }
    try:
        buckets = _completed_buckets(frame, 5, now=now)
        if buckets is None or len(buckets) <= DONCHIAN_BARS:
            return result
        highs = [float(v) for v in buckets["high"].tolist()]
        lows = [float(v) for v in buckets["low"].tolist()]
        closes = [float(v) for v in buckets["close"].tolist()]
        idx = len(closes) - 1
        high_20 = max(highs[idx - DONCHIAN_BARS:idx])
        low_20 = min(lows[idx - DONCHIAN_BARS:idx])
        close = closes[idx]
        prev_close = closes[idx - 1]
        raw = "LONG" if close > high_20 else "SHORT" if close < low_20 else None
        result.update(
            {
                "high_20": high_20,
                "low_20": low_20,
                "close_5m": close,
                "prev_close_5m": prev_close,
                "raw_breakout_direction": raw,
                "fresh_cross": bool(
                    (close > high_20 and prev_close <= high_20)
                    or (close < low_20 and prev_close >= low_20)
                ),
            }
        )
    except Exception:
        log.debug("Donchian channel computation failed", exc_info=True)
    return result


def _adx15_value(frame, now=None) -> float | None:
    """Last completed 15m ADX(14) from 1m bars, or None when unavailable.

    Buckets are the shared clock-aligned ``resample_ohlc`` 15m bars; only
    buckets closed at or before ``now`` (default: the last 1m close in
    the frame) count, so a still-forming 15m bar never reaches the
    SKIP_ADX_REGIME gate. Wilder seeding needs 27 buckets.
    """
    try:
        buckets = _completed_15m_buckets(frame, now=now)
        if buckets is None:
            return None
        for value in reversed(adx_series(buckets["high"], buckets["low"], buckets["close"], 14)):
            if math.isfinite(value):
                return float(value)
    except Exception:
        log.debug("ADX15 computation failed", exc_info=True)
    return None


def _atr15_pct_value(frame, now=None) -> float | None:
    """Last completed 15m ATR(14) as percent of its close, or None.

    Same completed-bucket rule as :func:`_adx15_value`; the value feeds
    the SKIP_LOW_ATR_REGIME minimum-volatility gate (missing ATR fails
    closed there). Percent of the ATR bar's own close.
    """
    try:
        buckets = _completed_15m_buckets(frame, now=now)
        if buckets is None:
            return None
        atr_values = atr_series(buckets["high"], buckets["low"], buckets["close"], 14)
        closes = buckets["close"]
        pairs = list(zip(atr_values, closes))
        for atr_value, close in reversed(pairs):
            try:
                atr_float = float(atr_value)
                close_float = float(close)
            except (TypeError, ValueError):
                continue
            if math.isfinite(atr_float) and math.isfinite(close_float) and close_float > 0:
                return atr_float / close_float * 100.0
    except Exception:
        log.debug("ATR15 computation failed", exc_info=True)
    return None


def _trend15_value(frame, now=None) -> str | None:
    """Last completed 15m EMA20/50 trend (``UP``/``DOWN``) or None.

    Same completed-bucket rule as the ADX/ATR15% gates; the dashboard
    index cards show it beside ADX15/ATR15%.
    """
    try:
        buckets = _completed_15m_buckets(frame, now=now)
        if buckets is None:
            return None
        for value in reversed(ema20_50_trend(buckets["close"].tolist())):
            if value in ("UP", "DOWN"):
                return value
    except Exception:
        log.debug("15m trend computation failed", exc_info=True)
    return None


def scan(now=None, settings: dict | None = None) -> tuple[list[dict], list[dict]]:
    """Return (status rows, alerts). Rows cover every configured symbol.

    One symbol failing to load does not drop the others.
    """
    active = coerce_settings(settings) if settings is not None else load_settings()
    oversold_level = float(active["RSI_OVERSOLD"])
    overbought_level = float(active["RSI_OVERBOUGHT"])

    data: dict[str, dict] = {symbol: {} for symbol in SYMBOLS}
    frames_1m: dict[str, object] = {}
    for minutes in TIMEFRAMES:
        for symbol in SYMBOLS:
            try:
                frame = fetch_bars(symbol, minutes)
            except Exception:
                log.exception("Failed to load %s %sm", symbol, minutes)
                frame = None
            data[symbol][minutes] = evaluate_frame(frame, minutes, now=now)
            if minutes == 1:
                frames_1m[symbol] = frame

    alerts: list[dict] = []
    rows: list[dict] = []
    contract_labels = front_contract_labels()
    # 3-index MR alignment per direction (Variant B gate stamp; the
    # checklist/gate read it, Donchian alerts never carry it).
    alignments = {
        direction: mr_alignment_for(data, direction, oversold_level, overbought_level)
        for direction in ("LONG", "SHORT")
    }
    for symbol in SYMBOLS:
        readings = data[symbol]
        directions = ttf_directions(readings, oversold_level, overbought_level)
        labels: list[str] = []

        if symbol in TRADE_SYMBOLS and "LONG" in directions:
            labels.append("TTF OVERSOLD")
            ttf_alert = _alert(
                symbol,
                "TTF OVERSOLD",
                "1/3/5",
                "HA-RSI oversold on 1m, 3m, and 5m",
                "LONG",
                data,
                1,
            )
            ttf_alert["mr_alignment"] = alignments["LONG"]
            alerts.append(ttf_alert)
            for minutes in TIMEFRAMES:
                reading = readings[minutes]
                if reading and reading["divergence"] == "BULLISH":
                    labels.append(f"BULLISH {minutes}m")
                    divergence_alert = _alert(
                        symbol,
                        "BULLISH DIVERGENCE",
                        minutes,
                        "TTF oversold + bullish divergence on ha_close",
                        "LONG",
                        data,
                        minutes,
                    )
                    divergence_alert["mr_alignment"] = alignments["LONG"]
                    alerts.append(divergence_alert)

        if symbol in TRADE_SYMBOLS and "SHORT" in directions:
            labels.append("TTF OVERBOUGHT")
            ttf_alert = _alert(
                symbol,
                "TTF OVERBOUGHT",
                "1/3/5",
                "HA-RSI overbought on 1m, 3m, and 5m",
                "SHORT",
                data,
                1,
            )
            ttf_alert["mr_alignment"] = alignments["SHORT"]
            alerts.append(ttf_alert)
            for minutes in TIMEFRAMES:
                reading = readings[minutes]
                if reading and reading["divergence"] == "BEARISH":
                    labels.append(f"BEARISH {minutes}m")
                    divergence_alert = _alert(
                        symbol,
                        "BEARISH DIVERGENCE",
                        minutes,
                        "TTF overbought + bearish divergence on ha_close",
                        "SHORT",
                        data,
                        minutes,
                    )
                    divergence_alert["mr_alignment"] = alignments["SHORT"]
                    alerts.append(divergence_alert)

        adx15_value = _adx15_value(frames_1m.get(symbol), now=now)
        atr15_pct_value = _atr15_pct_value(frames_1m.get(symbol), now=now)
        trend15_value = _trend15_value(frames_1m.get(symbol), now=now)
        donchian_channel_value = _donchian_channel_value(frames_1m.get(symbol), now=now)
        rows.append(
            {
                "symbol": symbol,
                "rsi": {minutes: None if readings[minutes] is None else readings[minutes]["rsi"] for minutes in TIMEFRAMES},
                "bar": {minutes: None if readings[minutes] is None else readings[minutes]["bar"] for minutes in TIMEFRAMES},
                "close": {minutes: None if readings[minutes] is None else readings[minutes]["close"] for minutes in TIMEFRAMES},
                "ema9": {minutes: None if readings[minutes] is None else readings[minutes].get("ema9") for minutes in TIMEFRAMES},
                "ema50": {minutes: None if readings[minutes] is None else readings[minutes].get("ema50") for minutes in TIMEFRAMES},
                "ema50_1m": None if readings[1] is None else readings[1].get("ema50"),
                "ema20_5m": None if readings[5] is None else readings[5].get("ema20_5m"),
                "ema20_slope_5m": None if readings[5] is None else readings[5].get("ema20_slope_5m"),
                "atr14_5m": None if readings[5] is None else readings[5].get("atr14_5m"),
                "adx15": adx15_value,
                "atr15_pct": atr15_pct_value,
                "trend15": trend15_value,
                "donchian_channel": donchian_channel_value,
                "avg_range": {minutes: None if readings[minutes] is None else readings[minutes].get("avg_range") for minutes in TIMEFRAMES},
                "trigger_range": {minutes: None if readings[minutes] is None else readings[minutes].get("trigger_range") for minutes in TIMEFRAMES},
                "trigger_move": {minutes: None if readings[minutes] is None else readings[minutes].get("trigger_move") for minutes in TIMEFRAMES},
                "bars": {minutes: 0 if readings[minutes] is None else readings[minutes]["bars"] for minutes in TIMEFRAMES},
                "signal": ", ".join(labels),
                "mr_alignment": (
                    alignments["LONG"]
                    if "LONG" in directions
                    else alignments["SHORT"]
                    if "SHORT" in directions
                    else None
                ),
                "local_symbol": contract_labels.get(symbol),
            }
        )
    return rows, alerts


def donchian_alerts(
    frames_1m_by_symbol: dict,
    adx_min: float = 30.0,
    adx_min_by_symbol: dict | None = None,
) -> list[dict]:
    """Latest T3 Donchian breakout alert per symbol from live 1m frames.

    Runs the offline ``strategies.trend_following`` detector over each
    symbol's shared-feed 1m frame and keeps only the newest signal per
    symbol (completed-bar semantics: the signal bar is the last 5m
    close). The scanner loop deduplicates across cycles by ``close_ns``
    so one breakout alerts/orders once. Alert shape mirrors MR alerts
    plus ``strategy="TREND_DONCHIAN"``; ``score`` carries 3 so the
    shared guardrail confluence check passes by design (the detector's
    TRENDING + ADX gates are this leg's entry proof, not the MR
    confluence latch).

    ``adx_min_by_symbol`` carries per-symbol TREND_ADX_MIN overrides
    (keyed by equity label or CME root, from settings SYMBOL_OVERRIDES);
    symbols without an entry fall back to ``adx_min``.
    """
    alerts: list[dict] = []
    overrides = adx_min_by_symbol or {}
    for symbol, frame in (frames_1m_by_symbol or {}).items():
        if frame is None or getattr(frame, "empty", True):
            continue
        symbol_adx_min = float(
            overrides.get(symbol, overrides.get(SYMBOLS.get(symbol, ""), adx_min))
        )
        try:
            bundle = build_symbol_series(frame, symbol)
            signals = donchian_signals(bundle, adx_min=symbol_adx_min)
        except Exception:
            log.debug("Donchian signal build failed for %s", symbol, exc_info=True)
            continue
        if not signals:
            continue
        latest = max(signals, key=lambda row: int(row["close_ns"]))
        adx_last = None
        for value in reversed(bundle.get("adx15") or []):
            if math.isfinite(float(value)):
                adx_last = float(value)
                break
        atr_last = None
        for value in reversed(bundle.get("atr15_pct") or []):
            if math.isfinite(float(value)):
                atr_last = float(value)
                break
        alerts.append(
            {
                "type": "T3 DONCHIAN BREAKOUT",
                "strategy": "TREND_DONCHIAN",
                "symbol": symbol,
                "direction": latest["direction"],
                "timeframe": 5,
                "note": (
                    f"TREND_DONCHIAN T3 20-bar Donchian breakout "
                    f"(ADX15>= {symbol_adx_min:g})"
                ),
                "reference_price": float(latest["reference_price"]),
                "bar_time": latest["time"],
                "close_ns": int(latest["close_ns"]),
                "score": 3,
                "ema9_1m": ema_last(bundle["close1"].tolist(), 9),
                "ema50_1m": ema_last(bundle["close1"].tolist(), 50),
                "avg_range_1m": average_range(bundle["high1"].tolist(), bundle["low1"].tolist()),
                "adx15": adx_last,
                "atr15_pct": atr_last,
            }
        )
    alerts.sort(key=lambda row: (int(row["close_ns"]), str(row["symbol"])))
    return alerts


def format_status_table(rows: list[dict], generated_at: datetime | None = None) -> str:
    """Fixed-width HA-RSI table plus the history window used for each value."""
    stamp = (generated_at or datetime.now(ET)).astimezone(ET).strftime("%Y-%m-%d %H:%M:%S ET")
    header = (
        f"{'Symbol':<6}  {'1m RSI':>7}  {'1m Bar':<16}  "
        f"{'3m RSI':>7}  {'3m Bar':<16}  {'5m RSI':>7}  {'5m Bar':<16}  Signal"
    )
    lines = [
        f"HA-RSI  {stamp}",
        "1m = live bar    3m/5m = last closed bar while that bar is still forming",
        header,
        "-" * len(header),
    ]
    if not rows:
        lines.append("(no symbols)")
    for row in rows:
        cells = []
        for minutes in TIMEFRAMES:
            rsi = row["rsi"].get(minutes)
            cells.append(f"{rsi:7.2f}" if rsi is not None else "      —")
            cells.append(f"{format_bar_time(row['bar'].get(minutes)):<16}")
        lines.append(
            f"{row['symbol']:<6}  {cells[0]}  {cells[1]}  {cells[2]}  {cells[3]}  {cells[4]}  {cells[5]}  {row['signal']}"
        )

    summary = fetch_summary()
    if summary:
        lines.append("")
        lines.append("History (real trades only; 3m/5m aggregated from 1m):")
        for symbol in SYMBOLS:
            bits = []
            for minutes in TIMEFRAMES:
                meta = summary.get((SYMBOLS[symbol], minutes))
                if not meta:
                    bits.append(f"{minutes}m=—")
                    continue
                start = format_bar_time(meta["first"])
                end = format_bar_time(meta["last"])
                root = SYMBOLS[symbol]
                bits.append(f"{minutes}m={meta['bars']} {root} {start} → {end}")
            lines.append(f"  {symbol:<4} " + " | ".join(bits))
    return "\n".join(lines)
