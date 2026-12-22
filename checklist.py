"""Display confluence checklists (TTF mean-reversion + T3 Donchian).

Pure builders over already-computed readings (RSI/entry flags, completed
15m ADX/ATR%, 15m EMA trend, and the 5m 20-bar Donchian channel). They
shape the payloads the scanner writes to ``runtime_state.json`` and the
dashboard serves from ``/api/state``; they never gate or place trades
(the live gates stay in ``trader.py``/``signals.py``), and thresholds
here mirror the existing regime/trend definitions rather than
redefining them: ADX floor defaults to the live ``TREND_ADX_MIN``
(30.0) and the volatility floor reuses ``regime.ATR15_PCT_MIN`` (0.15%).
"""

from __future__ import annotations

import math

from regime import ATR15_PCT_MAX, ATR15_PCT_MIN

DONCHIAN_ADX_MIN = 30.0
DONCHIAN_ATR_MIN_PCT = float(ATR15_PCT_MIN)  # 0.15%
DONCHIAN_ATR_MAX_PCT = float(ATR15_PCT_MAX)  # 0.75% crash-stress ceiling
DONCHIAN_BARS = 20

# 3-index MR confluence (Variant B, backtest --test-confluence): an
# index aligns when its 1m/3m/5m RSI are all beyond the live
# oversold/overbought thresholds in the trade direction and its 1m
# close is within the live 9-EMA extension tolerance (0.15%,
# master_entry.EXTENSION_MAX_PCT) on the mean-reversion side; the EMA
# leg fails open when EMA9/close are unavailable, like the live guard.
MR_CONFLUENCE_ROOTS = ("MES", "MNQ", "M2K")
MR_CONFLUENCE_EMA9_TOLERANCE_PCT = 0.15

STRATEGY_MODES = ("mr_only", "trend_only", "both")


def _finite(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _price(value) -> float | None:
    number = _finite(value)
    return round(number, 2) if number is not None else None


def _first(source: dict, *keys):
    for key in keys:
        if isinstance(source, dict) and source.get(key) is not None:
            return source[key]
    return None


def normalize_mode(value, default: str = "mr_only") -> str:
    text = str(value).strip().lower() if value is not None else ""
    if text in STRATEGY_MODES:
        return text
    fallback = str(default or "mr_only").strip().lower()
    return fallback if fallback in STRATEGY_MODES else "mr_only"


def breakout_for(trend15, close_5m, channel_high, channel_low):
    """(status, aligned_direction, raw_direction) for one 5m close.

    Aligned means the breakout side matches the 15m EMA trend (the T3
    detector's proof): LONG above the prior-20-bar high with trend UP,
    SHORT below the prior-20-bar low with trend DOWN. A close beyond
    the channel against the trend reads ABOVE/BELOW CHANNEL, not a
    breakout, and never passes the channel item.
    """
    close = _finite(close_5m)
    high = _finite(channel_high)
    low = _finite(channel_low)
    if close is None or high is None or low is None:
        return "INSUFFICIENT DATA", None, None
    trend = trend15 if trend15 in ("UP", "DOWN") else None
    if close > high:
        return ("LONG BREAKOUT", "LONG", "LONG") if trend == "UP" else ("ABOVE CHANNEL", None, "LONG")
    if close < low:
        return ("SHORT BREAKOUT", "SHORT", "SHORT") if trend == "DOWN" else ("BELOW CHANNEL", None, "SHORT")
    return "INSIDE CHANNEL", None, None


def build_donchian_checklist(
    adx15=None,
    atr15_pct=None,
    trend15=None,
    *,
    donchian_high=None,
    donchian_low=None,
    close_5m=None,
    adx_min=DONCHIAN_ADX_MIN,
    atr_min=DONCHIAN_ATR_MIN_PCT,
    breakout_status=None,
    breakout_direction=None,
    is_breakout=None,
    atr_max=DONCHIAN_ATR_MAX_PCT,
    prev_close_5m=None,
    fresh_cross=None,
    **aliases,
) -> dict:
    """T3 Donchian checklist (score /4) over one symbol's live readings.

    Channel levels accept the scanner's ``high_20``/``low_20``/
    ``close_5m`` aliases. A supplied ``breakout_status`` (from the
    scanner's channel computation) wins over recomputation only when
    the caller passes it explicitly; alignment still follows
    :func:`breakout_for` whenever levels and a close are present.
    """
    if donchian_high is None:
        donchian_high = _first(aliases, "high_20", "donchian_high_20", "channel_high", "high")
    if donchian_low is None:
        donchian_low = _first(aliases, "low_20", "donchian_low_20", "channel_low", "low")
    if close_5m is None:
        close_5m = _first(aliases, "donchian_close_5m", "close5", "close")
    adx = _finite(adx15)
    atr = _finite(atr15_pct)
    trend = trend15 if trend15 in ("UP", "DOWN") else None
    try:
        adx_floor = float(adx_min)
    except (TypeError, ValueError):
        adx_floor = DONCHIAN_ADX_MIN
    if not math.isfinite(adx_floor):
        adx_floor = DONCHIAN_ADX_MIN
    try:
        atr_floor = float(atr_min)
    except (TypeError, ValueError):
        atr_floor = DONCHIAN_ATR_MIN_PCT
    if not math.isfinite(atr_floor):
        atr_floor = DONCHIAN_ATR_MIN_PCT
    try:
        atr_ceiling = float(atr_max)
    except (TypeError, ValueError):
        atr_ceiling = DONCHIAN_ATR_MAX_PCT
    if not math.isfinite(atr_ceiling):
        atr_ceiling = DONCHIAN_ATR_MAX_PCT
    prev_close = _price(prev_close_5m if prev_close_5m is not None else _first(aliases, "prev_close_5m"))
    if fresh_cross is None and prev_close is not None and close_5m is not None:
        _c, _h, _l = _finite(close_5m), _finite(donchian_high), _finite(donchian_low)
        if None not in (_c, _h, _l):
            fresh_cross = bool((_c > _h and prev_close <= _h) or (_c < _l and prev_close >= _l))

    high = _price(donchian_high)
    low = _price(donchian_low)
    close = _price(close_5m)
    computed_status, aligned, raw = breakout_for(trend, close, high, low)
    if breakout_status and (close is None or high is None or low is None):
        status = str(breakout_status)
    else:
        status = computed_status
    if breakout_direction in ("LONG", "SHORT") and (close is None or high is None or low is None):
        aligned = str(breakout_direction)
    channel_passed = bool(is_breakout) if is_breakout is not None else aligned is not None
    # Detector fires only on a fresh cross (prev 5m close inside the
    # channel); a stale beyond-channel close must not read as passed.
    if fresh_cross is False:
        channel_passed = False

    adx_label = (
        "Trend Strength: 15m ADX(14) >= 30.0"
        if adx_floor == DONCHIAN_ADX_MIN
        else f"Trend Strength: 15m ADX(14) >= {adx_floor:.1f}"
    )
    atr_label = f"Volatility Band: 15m ATR% {atr_floor:.2f}%-{atr_ceiling:.2f}%"
    if high is not None and low is not None:
        close_text = f"{close:.2f}" if close is not None else "—"
        channel_detail = f"High {high:.2f} · Low {low:.2f} · Close 5m {close_text} · {status}"
        if raw is not None:
            if fresh_cross:
                channel_detail += " · fresh cross"
            elif fresh_cross is False:
                prev_text = f"{prev_close:.2f}" if prev_close is not None else "—"
                channel_detail += f" · no fresh cross (prev 5m {prev_text})"
    else:
        channel_detail = f"High — · Low — · {status}"

    items = [
        {
            "key": "trend_strength",
            "label": adx_label,
            "detail": f"ADX15 {adx:.2f}" if adx is not None else "ADX15 —",
            "passed": bool(adx is not None and adx >= adx_floor),
            "value": adx,
        },
        {
            "key": "volatility_floor",
            "label": atr_label,
            "detail": f"ATR15% {atr:.2f}%" if atr is not None else "ATR15% —",
            "passed": bool(atr is not None and atr_floor <= atr <= atr_ceiling),
            "value": atr,
        },
        {
            "key": "ema_trend_alignment",
            "label": "15m EMA Trend Alignment",
            "detail": trend or "—",
            "passed": trend is not None,
            "value": trend,
        },
        {
            "key": "donchian_channel",
            "label": "5m 20-Bar Donchian Channel",
            "detail": channel_detail,
            "passed": channel_passed,
            "value": {
                "high_20": high,
                "low_20": low,
                "close_5m": close,
                "breakout_status": status,
                "breakout_direction": aligned,
                "prev_close_5m": prev_close,
                "fresh_cross": fresh_cross,
            },
        },
    ]
    for item in items:
        item["done"] = item["passed"]
    return {
        "strategy": "TREND_DONCHIAN",
        "title": "DONCHIAN CONFLUENCE CHECKLIST",
        "score": sum(1 for item in items if item["passed"]),
        "max_score": 4,
        "items": items,
        "adx15": adx,
        "atr15_pct": atr,
        "trend15": trend,
        "adx_min": adx_floor,
        "atr_min_pct": atr_floor,
        "atr_max_pct": atr_ceiling,
        "donchian_prev_close_5m": prev_close,
        "fresh_cross": fresh_cross,
        "donchian_high_20": high,
        "donchian_low_20": low,
        "donchian_close_5m": close,
        "breakout_status": status,
        "breakout_direction": aligned,
        "breakout_raw_direction": raw,
        "is_breakout": channel_passed,
    }


def _rsi_value(rsi, minutes):
    if not isinstance(rsi, dict):
        return None
    if minutes in rsi:
        return _finite(rsi[minutes])
    return _finite(rsi.get(str(minutes)))


def mr_index_aligned(rsi_by_tf, close_1m, ema9_1m, direction, oversold=30.0, overbought=70.0) -> bool:
    """One index MR-aligned (TTF RSI extremity + 1m EMA9 leg)."""
    if direction not in ("LONG", "SHORT"):
        return False
    try:
        lo = float(oversold)
        hi = float(overbought)
    except (TypeError, ValueError):
        lo, hi = 30.0, 70.0
    values = [_rsi_value(rsi_by_tf, minutes) for minutes in (1, 3, 5)]
    if any(value is None for value in values):
        return False
    if direction == "LONG":
        if not all(value <= lo + 1e-9 for value in values):
            return False
    elif not all(value >= hi - 1e-9 for value in values):
        return False
    close = _finite(close_1m)
    ema = _finite(ema9_1m)
    if close is not None and ema is not None and ema > 0 and close > 0:
        if direction == "LONG":
            if (close / ema - 1.0) * 100.0 > MR_CONFLUENCE_EMA9_TOLERANCE_PCT + 1e-9:
                return False
        elif (1.0 - close / ema) * 100.0 > MR_CONFLUENCE_EMA9_TOLERANCE_PCT + 1e-9:
            return False
    return True


def build_mr_alignment(index_values, direction, oversold=30.0, overbought=70.0) -> dict:
    """MES/MNQ/M2K alignment payload for one MR direction.

    ``index_values`` maps a CME root to ``(rsi_by_tf, close_1m,
    ema9_1m)``; missing roots count as not aligned.
    """
    indexes = {}
    for root in MR_CONFLUENCE_ROOTS:
        aligned = False
        values = (index_values or {}).get(root)
        if values is not None:
            try:
                rsi_map, close_1m, ema9_1m = values
            except (TypeError, ValueError):
                rsi_map = close_1m = ema9_1m = None
            aligned = mr_index_aligned(rsi_map, close_1m, ema9_1m, direction, oversold, overbought)
        indexes[root] = bool(aligned)
    count = sum(1 for aligned in indexes.values() if aligned)
    return {
        "direction": direction,
        "count": count,
        "required": 3,
        "aligned": count >= 3,
        "indexes": indexes,
    }


def build_ttf_checklist(
    rsi=None,
    entry=None,
    oversold=30.0,
    overbought=70.0,
    mr_alignment=None,
    require_3index_confluence=False,
) -> dict:
    """TTF mean-reversion checklist mirroring the dashboard's rows.

    Score mirrors ``master_entry.score_of`` (divergence + MACD +
    2x trendline bounce, max 4) when the entry view carries no score;
    the triple-TF row and the extension row are display items exactly
    as the panel has always rendered them. When
    ``require_3index_confluence`` is set (Variant B gate on), a
    display-only 3-index item is appended from ``mr_alignment`` (see
    :func:`build_mr_alignment`); it never changes the score.
    """
    safe = entry if isinstance(entry, dict) else {}
    try:
        lo = float(oversold)
    except (TypeError, ValueError):
        lo = 30.0
    try:
        hi = float(overbought)
    except (TypeError, ValueError):
        hi = 70.0
    values = {minutes: _rsi_value(rsi, minutes) for minutes in (1, 3, 5)}
    triple = all(value is not None for value in values.values()) and (
        all(value <= lo for value in values.values())
        or all(value >= hi for value in values.values())
    )
    divergence = bool(safe.get("divergence"))
    macd = bool(safe.get("macd"))
    bounce = bool(safe.get("bounce"))
    computed_score = (1 if divergence else 0) + (1 if macd else 0) + (2 if bounce else 0)
    raw_score = _finite(safe.get("score"))
    score = int(raw_score) if raw_score is not None else computed_score
    score = max(0, min(4, score))

    def _fmt(value):
        return f"{value:.2f}" if value is not None else "—"

    items = [
        {
            "key": "triple_ttf_rsi",
            "label": "Triple-TF RSI (1m / 3m / 5m HA RSI)",
            "detail": (
                f"RSI 1m {_fmt(values[1])} · 3m {_fmt(values[3])} · 5m {_fmt(values[5])}"
            ),
            "passed": bool(triple),
            "value": dict(values),
        },
        {
            "key": "macd_curl",
            "label": "MACD Curl",
            "detail": "",
            "passed": macd,
            "value": macd,
        },
        {
            "key": "rsi_divergence",
            "label": "RSI Divergence",
            "detail": "",
            "passed": divergence,
            "value": divergence,
        },
        {
            "key": "trend_bounce",
            "label": "Trend Bounce",
            "detail": "",
            "passed": bounce,
            "value": bounce,
        },
        {
            "key": "not_extended",
            "label": "Not Extended (≤0.15% vs EMA9, no exhausted candle)",
            "detail": "",
            "passed": not bool(safe.get("extension_blocked")),
            "value": not bool(safe.get("extension_blocked")),
        },
    ]
    alignment = mr_alignment if isinstance(mr_alignment, dict) else None
    if require_3index_confluence:
        indexes = alignment.get("indexes") if alignment else None
        if isinstance(indexes, dict) and indexes:
            detail = (
                " · ".join(
                    f"{root} {'✓' if indexes.get(root) else '✕'}"
                    for root in MR_CONFLUENCE_ROOTS
                )
                + f" · {alignment.get('count', 0)}/3"
            )
            confluence_passed = bool(alignment.get("aligned"))
        else:
            detail = "—"
            confluence_passed = False
        items.append(
            {
                "key": "three_index_confluence",
                "label": "3-Index Confluence (MES / MNQ / M2K)",
                "detail": detail,
                "passed": confluence_passed,
                "value": alignment,
            }
        )
    for item in items:
        item["done"] = item["passed"]
    return {
        "strategy": "TTF_MEAN_REVERSION",
        "title": "TTF MEAN-REVERSION CHECKLIST",
        "score": score,
        "max_score": 4,
        "items": items,
        "trade_ready": bool(safe.get("trade_ready")) or score >= 2,
        "mr_alignment": alignment,
        "require_3index_confluence": bool(require_3index_confluence),
    }


def select_primary_checklist(strategy_mode=None, regime_label=None, adx15=None, adx_min=DONCHIAN_ADX_MIN) -> str:
    """Which checklist the detail panel leads with: donchian/ttf/dual.

    Mode wins first (trend_only -> Donchian, mr_only -> TTF). In
    ``both`` the display regime routes: STRONG TREND (ADX >= floor)
    leads Donchian, ACTIVE RANGING CHOP (ADX < 25) leads TTF, and the
    in-between/extreme states (DEAD TAPE, TRANSITION ZONE, CRASH
    STRESS, or no usable label) show the dual toggle so both sets of
    thresholds stay inspectable.
    """
    mode = normalize_mode(strategy_mode)
    if mode == "trend_only":
        return "donchian"
    if mode == "mr_only":
        return "ttf"
    label = str(regime_label or "").strip().upper()
    if label == "STRONG TREND":
        return "donchian"
    if label == "ACTIVE RANGING CHOP":
        return "ttf"
    if label in ("DEAD TAPE", "TRANSITION ZONE", "CRASH STRESS"):
        return "dual"
    adx = _finite(adx15)
    if adx is not None:
        try:
            floor = float(adx_min)
        except (TypeError, ValueError):
            floor = DONCHIAN_ADX_MIN
        if math.isfinite(adx) and math.isfinite(floor) and adx >= floor:
            return "donchian"
        if math.isfinite(adx) and adx < 25.0:
            return "ttf"
    return "dual"
