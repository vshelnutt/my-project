"""Tunable scanner settings and the dashboard snapshot files.

The web process and the scanner share three JSON files. Neither this module
nor the dashboard opens an IBKR socket. The scanner reloads settings.json on
every cycle and is the only process that writes runtime_state.json.
"""

from __future__ import annotations

import json
import math
import os
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from config import (
    ACTIVE_SYMBOLS,
    ADX15_MAX_THRESHOLD,
    COOLDOWN_LOSS_MINUTES,
    COOLDOWN_WIN_MINUTES,
    EMA_SLOPE_ATR_MULTIPLIER,
    ENABLE_AUTO_TRADE,
    ENABLE_DYNAMIC_TP2,
    ENABLE_EMA_SLOPE_FILTER,
    IB_DATA_PORT,
    IB_HOST,
    IB_PAPER_PORT,
    MAX_CONCURRENT_POSITIONS,
    MAX_ACCOUNT_DRAWDOWN_PCT,
    MAX_CONCURRENT_SAME_SIDE,
    MAX_DAILY_LOSS_USD,
    MAX_SHARES_PER_TRADE,
    MIN_ATR15_PCT,
    MR_REQUIRE_3INDEX_CONFLUENCE,
    OPEN_BLACKOUT_END_CT,
    OPEN_BLACKOUT_START_CT,
    RSI_OVERBOUGHT,
    REQUIRED_ORDER_QTY,
    RSI_OVERSOLD,
    RTH_END_CT,
    RTH_START_CT,
    SESSION_WINDOWS,
    STOP_LOSS_PCT,
    STRATEGY_MODE,
    SYMBOL_OVERRIDES,
    TAKE_PROFIT_PCT,
    TRAIL_PCT,
    TREND_ADX_MIN,
)

ET = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parent
SETTINGS_PATH = ROOT / "settings.json"
STATE_PATH = ROOT / "runtime_state.json"
FLATTEN_PATH = ROOT / "flatten_request.json"

# Stop, target, and trailing distances are percents of the reference price.
# Defaults: qty 3 (TP1 x1 -> TP2 x1 -> runner x1), stop 0.12%, target 0.24%
# (TP1 at 0.12%, TP2 at 0.24%), runner trailing distance 0.12% armed only
# after BOTH TP1 and TP2 have filled.
DEFAULTS = {
    "RSI_OVERSOLD": float(RSI_OVERSOLD),
    "RSI_OVERBOUGHT": float(RSI_OVERBOUGHT),
    "ENABLE_AUTO_TRADE": bool(ENABLE_AUTO_TRADE),
    "MAX_SHARES_PER_TRADE": int(MAX_SHARES_PER_TRADE),
    "STOP_LOSS_PCT": float(STOP_LOSS_PCT),
    "TAKE_PROFIT_PCT": float(TAKE_PROFIT_PCT),
    "TRAIL_PCT": float(TRAIL_PCT),
    "MAX_DAILY_LOSS_USD": float(MAX_DAILY_LOSS_USD),
    "STRATEGY_MODE": str(STRATEGY_MODE),
    "TREND_ADX_MIN": float(TREND_ADX_MIN),
    "MAX_ACCOUNT_DRAWDOWN_PCT": float(MAX_ACCOUNT_DRAWDOWN_PCT),
    "MAX_CONCURRENT_POSITIONS": int(MAX_CONCURRENT_POSITIONS),
    "MAX_CONCURRENT_SAME_SIDE": int(MAX_CONCURRENT_SAME_SIDE),
    "COOLDOWN_LOSS_MINUTES": float(COOLDOWN_LOSS_MINUTES),
    "COOLDOWN_WIN_MINUTES": float(COOLDOWN_WIN_MINUTES),
    "RTH_START_CT": RTH_START_CT,
    "RTH_END_CT": RTH_END_CT,
    "OPEN_BLACKOUT_START_CT": OPEN_BLACKOUT_START_CT,
    "OPEN_BLACKOUT_END_CT": OPEN_BLACKOUT_END_CT,
    "EMA_SLOPE_ATR_MULTIPLIER": float(EMA_SLOPE_ATR_MULTIPLIER),
    "ADX15_MAX_THRESHOLD": float(ADX15_MAX_THRESHOLD),
    "MIN_ATR15_PCT": float(MIN_ATR15_PCT),
    "SESSION_WINDOWS": [list(pair) for pair in SESSION_WINDOWS],
    "ENABLE_EMA_SLOPE_FILTER": bool(ENABLE_EMA_SLOPE_FILTER),
    "ENABLE_DYNAMIC_TP2": bool(ENABLE_DYNAMIC_TP2),
    "MR_REQUIRE_3INDEX_CONFLUENCE": bool(MR_REQUIRE_3INDEX_CONFLUENCE),
    "SYMBOL_OVERRIDES": {root: dict(row) for root, row in (SYMBOL_OVERRIDES or {}).items()},
    "ACTIVE_SYMBOLS": list(ACTIVE_SYMBOLS),
    "DISCORD_WEBHOOK_URL": "",
}

# Lowercase / alias spellings accepted on input and emitted alongside the
# canonical uppercase keys so either spelling reads back the same value.
_ALIASES = {
    "MAX_SHARES_PER_TRADE": ("order_qty",),
    "STOP_LOSS_PCT": ("stop_pct",),
    "TAKE_PROFIT_PCT": ("target_pct",),
    "TRAIL_PCT": ("trail_pct", "trailing_pct"),
    "MAX_ACCOUNT_DRAWDOWN_PCT": ("max_account_drawdown_pct",),
    "MAX_DAILY_LOSS_USD": ("MAX_DAILY_LOSS", "max_daily_loss_usd", "max_daily_loss"),
    "STRATEGY_MODE": ("strategy_mode",),
    "TREND_ADX_MIN": ("trend_adx_min",),
    "MAX_CONCURRENT_POSITIONS": ("max_concurrent_positions",),
    "MAX_CONCURRENT_SAME_SIDE": ("max_concurrent_same_side",),
    "COOLDOWN_LOSS_MINUTES": ("cooldown_loss_minutes", "cooldown_after_loss_minutes"),
    "COOLDOWN_WIN_MINUTES": ("cooldown_win_minutes", "cooldown_after_win_minutes"),
    "RTH_START_CT": ("rth_start_ct", "entry_window_start", "rth_entry_start"),
    "RTH_END_CT": ("rth_end_ct", "entry_window_end", "rth_entry_end"),
    "OPEN_BLACKOUT_START_CT": ("open_blackout_start_ct", "blackout_start_ct"),
    "OPEN_BLACKOUT_END_CT": ("open_blackout_end_ct", "blackout_end_ct"),
    "EMA_SLOPE_ATR_MULTIPLIER": (
        "ema_slope_atr_multiplier",
        "ema_slope_multiplier",
        "slope_atr_multiplier",
    ),
    "ADX15_MAX_THRESHOLD": ("adx15_max_threshold", "adx15_max", "adx_max_threshold"),
    "MIN_ATR15_PCT": ("min_atr15_pct", "atr15_min_pct", "min_atr15_percent"),
    "SESSION_WINDOWS": ("session_windows", "entry_session_windows"),
    "ENABLE_EMA_SLOPE_FILTER": ("enable_ema_slope_filter",),
    "ENABLE_DYNAMIC_TP2": ("enable_dynamic_tp2", "dynamic_tp2"),
    "MR_REQUIRE_3INDEX_CONFLUENCE": ("mr_require_3index_confluence",),
    "SYMBOL_OVERRIDES": ("symbol_overrides",),
    "ACTIVE_SYMBOLS": ("active_symbols",),
    "DISCORD_WEBHOOK_URL": ("discord_webhook_url", "discord_webhook"),
}
_HHMM_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


def _pick(source: dict, *keys: str):
    """First present spelling, preferring a non-empty value.

    Keys are listed canonical-first: a non-empty canonical value wins, but
    an empty canonical twin never shadows a non-empty lowercase alias (and
    vice versa the first non-empty alias wins when canonical is absent).
    """
    present = [(key, source[key]) for key in keys if key in source and source[key] is not None]
    if not present:
        return None, False
    for _key, value in present:
        if not (isinstance(value, str) and not value.strip()):
            return value, True
    return present[0][1], True


STRATEGY_MODES = ("mr_only", "trend_only", "both")


def normalize_strategy_mode(value, default: str = "mr_only") -> str:
    """Canonical STRATEGY_MODE spelling, or ``default`` when unusable.

    Accepts any case/whitespace variant of the three modes. Anything
    else (including None) falls back to ``default`` — the code fallback
    is mr_only, the incumbent live behavior.
    """
    fallback = str(default or "mr_only").strip().lower()
    if fallback not in STRATEGY_MODES:
        fallback = "mr_only"
    try:
        text = str(value).strip().lower() if value is not None else ""
    except (TypeError, ValueError):
        return fallback
    return text if text in STRATEGY_MODES else fallback


def hhmm_minutes(value) -> int | None:
    """Minutes after midnight for an ``HH:MM`` string, or None when invalid/empty."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if not _HHMM_RE.match(text):
        return None
    hours, minutes = text.split(":")
    return int(hours) * 60 + int(minutes)


def _minutes_value(raw_value, lo: float, hi: float, default: float, strict: bool, label: str):
    if raw_value is None:
        return int(default) if float(default).is_integer() else default
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        return _fail(strict, f"{label} must be a number", default)
    if not math.isfinite(value) or value < lo or value > hi:
        return _fail(strict, f"{label} must be between {lo} and {hi}", default)
    return int(value) if float(value).is_integer() else round(value, 2)


def _hhmm_value(raw_value, default: str, strict: bool, label: str) -> str:
    if raw_value is None:
        return default
    text = str(raw_value).strip()
    if not text:
        # Empty disables the window filter.
        return ""
    if not _HHMM_RE.match(text):
        return _fail(strict, f"{label} must be HH:MM (24h America/Chicago)", default)
    return text


def _webhook_value(raw_value, strict: bool) -> str:
    if raw_value is None:
        return ""
    text = str(raw_value).strip()
    if not text:
        return ""
    if not (text.startswith("https://") or text.startswith("http://")):
        return _fail(strict, "DISCORD_WEBHOOK_URL must be an http(s) URL", "")
    return text

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def read_json(path: Path) -> dict | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return None
    return raw if isinstance(raw, dict) else None


def _fail(strict: bool, message: str, default):
    if strict:
        raise ValueError(message)
    return default


def _bool(raw: dict, key: str, default: bool, strict: bool) -> bool:
    if key not in raw or raw[key] is None:
        return _fail(strict, f"{key} is required", default)
    value = raw[key]
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in _TRUE | _FALSE:
        return value.strip().lower() in _TRUE
    return _fail(strict, f"{key} must be true or false", default)


def _bool_pick(source: dict, canonical: str, aliases: tuple, default: bool, strict: bool) -> bool:
    raw_value, present = _pick(source, canonical, *aliases)
    if not present:
        return _fail(strict, f"{canonical} is required", default)
    return _bool({canonical: raw_value}, canonical, default, strict)


def _session_windows_value(raw_value, strict: bool) -> list:
    """Normalize SESSION_WINDOWS to [[start, end], ...] HH:MM CT pairs.

    Accepts a list of [start, end] pairs (or {start, end} dicts) and the
    dashboard text form "08:50-11:30,13:30-14:45". Empty means no session
    windows are configured and the legacy single RTH window applies.
    """
    if raw_value is None:
        return []
    pairs: list[tuple] = []
    if isinstance(raw_value, str):
        text = raw_value.strip()
        if not text:
            return []
        for chunk in text.split(","):
            chunk = chunk.strip()
            if not chunk:
                continue
            parts = chunk.split("-")
            if len(parts) != 2:
                return _fail(strict, "SESSION_WINDOWS must be HH:MM-HH:MM pairs", [])
            pairs.append((parts[0].strip(), parts[1].strip()))
    elif isinstance(raw_value, (list, tuple)):
        for item in raw_value:
            if isinstance(item, dict):
                start = item.get("start") or item.get("from")
                end = item.get("end") or item.get("to")
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                start, end = item
            else:
                return _fail(strict, "SESSION_WINDOWS entries must be [start, end] pairs", [])
            pairs.append((start, end))
    else:
        return _fail(strict, "SESSION_WINDOWS must be a list of HH:MM pairs", [])
    cleaned = []
    for start, end in pairs:
        start_min = hhmm_minutes(start)
        end_min = hhmm_minutes(end)
        if start_min is None or end_min is None or start_min >= end_min:
            return _fail(
                strict,
                "SESSION_WINDOWS entries must be HH:MM-HH:MM with start before end",
                [],
            )
        cleaned.append([str(start).strip(), str(end).strip()])
    return cleaned


# --- Per-symbol overrides + active-symbol gate ---
# Roots are canonical; equity labels (SPY/QQQ/IWM) are accepted and
# normalized to their CME root (MES/MNQ/M2K).
FUTURE_ROOTS = ("MES", "MNQ", "M2K")
_ROOT_BY_ANY = {
    "MES": "MES", "MNQ": "MNQ", "M2K": "M2K",
    "SPY": "MES", "QQQ": "MNQ", "IWM": "M2K",
}
# field -> (lo, hi) validation ranges for SYMBOL_OVERRIDES entries.
SYMBOL_OVERRIDE_RANGES = {
    "STOP_LOSS_PCT": (0.01, 2.0),
    "TAKE_PROFIT_PCT": (0.01, 2.0),
    "MIN_ATR15_PCT": (0.0, 2.0),
    "TREND_ADX_MIN": (0.0, 100.0),
}


def root_for_symbol(value) -> str | None:
    """CME root (MES/MNQ/M2K) for a root or equity label, or None."""
    if value is None:
        return None
    return _ROOT_BY_ANY.get(str(value).strip().upper())


def _active_symbols_value(raw_value, strict: bool) -> list:
    """Normalize ACTIVE_SYMBOLS to root list; [] means all enabled."""
    if raw_value is None:
        return []
    if isinstance(raw_value, str):
        items = [part.strip() for part in raw_value.split(",")]
    elif isinstance(raw_value, (list, tuple, set)):
        items = list(raw_value)
    else:
        return _fail(strict, "ACTIVE_SYMBOLS must be a list of futures roots", [])
    cleaned: list[str] = []
    for item in items:
        if item is None or (isinstance(item, str) and not item.strip()):
            continue
        root = root_for_symbol(item)
        if root is None:
            if strict:
                raise ValueError(f"ACTIVE_SYMBOLS entry {item!r} is not MES/MNQ/M2K")
            continue  # coerce: drop the bad entry, keep the valid roots
        if root not in cleaned:
            cleaned.append(root)
    return cleaned


def normalize_active_symbols(raw) -> list:
    """Coerced ACTIVE_SYMBOLS ([] = all enabled)."""
    return _active_symbols_value(raw, False)


def _symbol_overrides_value(raw_value, strict: bool) -> dict:
    """Normalize SYMBOL_OVERRIDES to {root: {field: float}}."""
    if raw_value is None:
        return {}
    if not isinstance(raw_value, dict):
        return _fail(strict, "SYMBOL_OVERRIDES must be an object keyed by futures root", {})
    cleaned: dict[str, dict[str, float]] = {}
    for key, entry in raw_value.items():
        root = root_for_symbol(key)
        if root is None:
            if strict:
                raise ValueError(f"SYMBOL_OVERRIDES key {key!r} is not MES/MNQ/M2K")
            continue  # coerce: drop the bad root, keep the valid rows
        if not isinstance(entry, dict):
            if strict:
                raise ValueError(f"SYMBOL_OVERRIDES[{root}] must be an object")
            continue
        row: dict[str, float] = {}
        for field, value in entry.items():
            canonical = str(field).strip().upper()
            # Accept the lowercase spellings of the override fields too.
            canonical = {
                "STOP_PCT": "STOP_LOSS_PCT",
                "TARGET_PCT": "TAKE_PROFIT_PCT",
            }.get(canonical, canonical)
            if canonical not in SYMBOL_OVERRIDE_RANGES:
                if strict:
                    raise ValueError(
                        f"SYMBOL_OVERRIDES[{root}] field {field!r} is not supported"
                    )
                continue
            lo, hi = SYMBOL_OVERRIDE_RANGES[canonical]
            try:
                number = float(value)
            except (TypeError, ValueError):
                if strict:
                    raise ValueError(f"SYMBOL_OVERRIDES[{root}].{canonical} must be a number")
                continue
            if not math.isfinite(number) or number < lo or number > hi:
                if strict:
                    raise ValueError(
                        f"SYMBOL_OVERRIDES[{root}].{canonical} must be between {lo} and {hi}"
                    )
                continue
            row[canonical] = round(float(number), 4)
        cleaned[root] = row
    return cleaned


def normalize_symbol_overrides(raw) -> dict:
    """Coerced SYMBOL_OVERRIDES ({root: {field: float}})."""
    return _symbol_overrides_value(raw, False)


def active_symbol_roots(settings: dict | None) -> list:
    """Enabled roots for a settings dict; all three when gate is empty."""
    active = normalize_active_symbols((settings or {}).get("ACTIVE_SYMBOLS"))
    if not active and isinstance(settings, dict):
        active = normalize_active_symbols(settings.get("active_symbols"))
    return list(active) if active else list(FUTURE_ROOTS)


def symbol_override_for(settings: dict | None, symbol) -> dict:
    """Override row for an equity symbol or root ({} when none)."""
    root = root_for_symbol(symbol)
    if root is None or not isinstance(settings, dict):
        return {}
    overrides = normalize_symbol_overrides(
        settings.get("SYMBOL_OVERRIDES") or settings.get("symbol_overrides")
    )
    return dict(overrides.get(root) or {})


def symbol_is_active(settings: dict | None, symbol) -> bool:
    """True when ``symbol`` (equity label or root) passes ACTIVE_SYMBOLS."""
    root = root_for_symbol(symbol)
    if root is None:
        return False
    return root in active_symbol_roots(settings)


def _number(raw: dict, key: str, lo: float, hi: float, default: float, strict: bool) -> float:
    if key not in raw or raw[key] is None:
        return _fail(strict, f"{key} is required", default)
    return _validated_number(raw[key], lo, hi, default, strict, key)


def _validated_number(raw_value, lo: float, hi: float, default: float, strict: bool, label: str) -> float:
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        return _fail(strict, f"{label} must be a number", default)
    if not math.isfinite(value) or value < lo or value > hi:
        return _fail(strict, f"{label} must be between {lo} and {hi}", default)
    return value


def interpret_settings(raw: dict | None, *, strict: bool) -> dict:
    """Return a complete settings dict. Strict mode raises on a bad value."""
    source = raw or {}
    oversold = _number(source, "RSI_OVERSOLD", 1, 49, DEFAULTS["RSI_OVERSOLD"], strict)
    overbought = _number(source, "RSI_OVERBOUGHT", 51, 99, DEFAULTS["RSI_OVERBOUGHT"], strict)
    if oversold >= overbought:
        if strict:
            raise ValueError("RSI_OVERSOLD must be below RSI_OVERBOUGHT")
        oversold = DEFAULTS["RSI_OVERSOLD"]
        overbought = DEFAULTS["RSI_OVERBOUGHT"]
    raw_shares, shares_present = _pick(
        source, "MAX_SHARES_PER_TRADE", *_ALIASES["MAX_SHARES_PER_TRADE"]
    )
    shares = (
        _validated_number(raw_shares, 1, 500, DEFAULTS["MAX_SHARES_PER_TRADE"], strict, "MAX_SHARES_PER_TRADE")
        if shares_present
        else _fail(strict, "MAX_SHARES_PER_TRADE is required", DEFAULTS["MAX_SHARES_PER_TRADE"])
    )
    if not float(shares).is_integer():
        if strict:
            raise ValueError("MAX_SHARES_PER_TRADE must be a whole number")
        shares = DEFAULTS["MAX_SHARES_PER_TRADE"]
    # Strict 3-contract lock (all-or-nothing): order_qty is ALWAYS 3 so
    # the TP1 (1) -> TP2 (1) -> Runner (1) system never runs half-baked
    # at 1 or 2 contracts. Toggling MAX_CONCURRENT_POSITIONS (e.g. to
    # 2 Max) never touches this value, and saving any other quantity is
    # rejected (strict) or coerced back to 3 (load/coerce).
    if int(shares) != int(REQUIRED_ORDER_QTY):
        if strict:
            raise ValueError(
                f"MAX_SHARES_PER_TRADE must be exactly {int(REQUIRED_ORDER_QTY)} contracts"
            )
        shares = DEFAULTS["MAX_SHARES_PER_TRADE"]

    raw_concurrent, _ = _pick(source, "MAX_CONCURRENT_POSITIONS", *_ALIASES["MAX_CONCURRENT_POSITIONS"])
    concurrent = _minutes_value(
        raw_concurrent, 0, 3, DEFAULTS["MAX_CONCURRENT_POSITIONS"], strict, "MAX_CONCURRENT_POSITIONS"
    )
    if isinstance(concurrent, float) and not float(concurrent).is_integer():
        if strict:
            raise ValueError("MAX_CONCURRENT_POSITIONS must be a whole number")
        concurrent = DEFAULTS["MAX_CONCURRENT_POSITIONS"]
    concurrent = int(concurrent)

    # Same-direction basket cap (0-3): how many indices may be open in
    # one direction at once. 0 blocks every entry; the default 1 keeps
    # correlated MES/MNQ/M2K exposure to a single index per direction.
    raw_same_side, _ = _pick(source, "MAX_CONCURRENT_SAME_SIDE", *_ALIASES["MAX_CONCURRENT_SAME_SIDE"])
    same_side = _minutes_value(
        raw_same_side, 0, 3, DEFAULTS["MAX_CONCURRENT_SAME_SIDE"], strict, "MAX_CONCURRENT_SAME_SIDE"
    )
    if isinstance(same_side, float) and not float(same_side).is_integer():
        if strict:
            raise ValueError("MAX_CONCURRENT_SAME_SIDE must be a whole number")
        same_side = DEFAULTS["MAX_CONCURRENT_SAME_SIDE"]
    same_side = int(same_side)

    raw_loss_cd, _ = _pick(
        source, "COOLDOWN_LOSS_MINUTES", "STOP_LOSS_COOLDOWN_MINUTES", *_ALIASES["COOLDOWN_LOSS_MINUTES"]
    )
    raw_win_cd, _ = _pick(
        source, "COOLDOWN_WIN_MINUTES", "WIN_COOLDOWN_MINUTES", *_ALIASES["COOLDOWN_WIN_MINUTES"]
    )
    cooldown_loss = _minutes_value(
        raw_loss_cd, 0, 240, DEFAULTS["COOLDOWN_LOSS_MINUTES"], strict, "COOLDOWN_LOSS_MINUTES"
    )
    cooldown_win = _minutes_value(
        raw_win_cd, 0, 240, DEFAULTS["COOLDOWN_WIN_MINUTES"], strict, "COOLDOWN_WIN_MINUTES"
    )

    raw_rth_start, _ = _pick(source, "RTH_START_CT", *_ALIASES["RTH_START_CT"])
    raw_rth_end, _ = _pick(source, "RTH_END_CT", *_ALIASES["RTH_END_CT"])
    rth_start = _hhmm_value(raw_rth_start, DEFAULTS["RTH_START_CT"], strict, "RTH_START_CT")
    rth_end = _hhmm_value(raw_rth_end, DEFAULTS["RTH_END_CT"], strict, "RTH_END_CT")
    start_min = hhmm_minutes(rth_start)
    end_min = hhmm_minutes(rth_end)
    if start_min is not None and end_min is not None and start_min >= end_min:
        if strict:
            raise ValueError("RTH_START_CT must be before RTH_END_CT")
        rth_start, rth_end = DEFAULTS["RTH_START_CT"], DEFAULTS["RTH_END_CT"]

    # Opening-session blackout (first 20 minutes of RTH by default). An
    # empty bound disables the filter, mirroring the RTH window.
    raw_blackout_start, _ = _pick(source, "OPEN_BLACKOUT_START_CT", *_ALIASES["OPEN_BLACKOUT_START_CT"])
    raw_blackout_end, _ = _pick(source, "OPEN_BLACKOUT_END_CT", *_ALIASES["OPEN_BLACKOUT_END_CT"])
    blackout_start = _hhmm_value(
        raw_blackout_start, DEFAULTS["OPEN_BLACKOUT_START_CT"], strict, "OPEN_BLACKOUT_START_CT"
    )
    blackout_end = _hhmm_value(
        raw_blackout_end, DEFAULTS["OPEN_BLACKOUT_END_CT"], strict, "OPEN_BLACKOUT_END_CT"
    )
    blackout_start_min = hhmm_minutes(blackout_start)
    blackout_end_min = hhmm_minutes(blackout_end)
    if (
        blackout_start_min is not None
        and blackout_end_min is not None
        and blackout_start_min >= blackout_end_min
    ):
        if strict:
            raise ValueError("OPEN_BLACKOUT_START_CT must be before OPEN_BLACKOUT_END_CT")
        blackout_start = DEFAULTS["OPEN_BLACKOUT_START_CT"]
        blackout_end = DEFAULTS["OPEN_BLACKOUT_END_CT"]

    raw_slope_mult, slope_mult_present = _pick(
        source, "EMA_SLOPE_ATR_MULTIPLIER", *_ALIASES["EMA_SLOPE_ATR_MULTIPLIER"]
    )
    slope_multiplier = (
        _validated_number(
            raw_slope_mult, 0, 5, DEFAULTS["EMA_SLOPE_ATR_MULTIPLIER"], strict, "EMA_SLOPE_ATR_MULTIPLIER"
        )
        if slope_mult_present
        else _fail(strict, "EMA_SLOPE_ATR_MULTIPLIER is required", DEFAULTS["EMA_SLOPE_ATR_MULTIPLIER"])
    )

    def _pct_setting(canonical: str, lo: float = 0.01) -> float:
        raw_value, present = _pick(source, canonical, *_ALIASES[canonical])
        if not present:
            return _fail(strict, f"{canonical} is required", DEFAULTS[canonical])
        return _validated_number(raw_value, lo, 20, DEFAULTS[canonical], strict, canonical)

    stop_pct = _pct_setting("STOP_LOSS_PCT")
    target_pct = _pct_setting("TAKE_PROFIT_PCT")
    # TRAIL_PCT=0 is a real value (runner rides the fixed stop, no trail),
    # so its floor is 0 rather than the generic percent floor.
    trail_pct = _pct_setting("TRAIL_PCT", lo=0.0)

    raw_adx_max, adx_max_present = _pick(
        source, "ADX15_MAX_THRESHOLD", *_ALIASES["ADX15_MAX_THRESHOLD"]
    )
    adx15_max = (
        _validated_number(
            raw_adx_max, 0, 100, DEFAULTS["ADX15_MAX_THRESHOLD"], strict, "ADX15_MAX_THRESHOLD"
        )
        if adx_max_present
        else _fail(strict, "ADX15_MAX_THRESHOLD is required", DEFAULTS["ADX15_MAX_THRESHOLD"])
    )
    # MIN_ATR15_PCT=0 disables the volatility floor (real value, like
    # TRAIL_PCT=0), so its floor is 0; 15m ATR% above 5% is not a setting.
    raw_min_atr, min_atr_present = _pick(
        source, "MIN_ATR15_PCT", *_ALIASES["MIN_ATR15_PCT"]
    )
    min_atr15_pct = (
        _validated_number(
            raw_min_atr, 0, 5, DEFAULTS["MIN_ATR15_PCT"], strict, "MIN_ATR15_PCT"
        )
        if min_atr_present
        else _fail(strict, "MIN_ATR15_PCT is required", DEFAULTS["MIN_ATR15_PCT"])
    )
    # MAX_ACCOUNT_DRAWDOWN_PCT=0 disables the account shield (real
    # value, like TRAIL_PCT=0). An ABSENT key defaults to 15.0 even in
    # strict mode: settings.json files predating the shield must keep
    # loading and saving (the first save writes the key back out).
    # A present-but-invalid value still fails strict validation.
    raw_drawdown, drawdown_present = _pick(
        source, "MAX_ACCOUNT_DRAWDOWN_PCT", *_ALIASES["MAX_ACCOUNT_DRAWDOWN_PCT"]
    )
    max_drawdown_pct = (
        _validated_number(
            raw_drawdown, 0, 100, DEFAULTS["MAX_ACCOUNT_DRAWDOWN_PCT"], strict, "MAX_ACCOUNT_DRAWDOWN_PCT"
        )
        if drawdown_present
        else DEFAULTS["MAX_ACCOUNT_DRAWDOWN_PCT"]
    )
    # Daily-loss kill switch in USD (MAX_DAILY_LOSS is its legacy alias,
    # emitted with the same value). Required in strict mode like the
    # pre-USD key; either spelling drives the same number.
    raw_daily_usd, daily_usd_present = _pick(
        source, "MAX_DAILY_LOSS_USD", *_ALIASES["MAX_DAILY_LOSS_USD"]
    )
    max_daily_loss_usd = (
        _validated_number(
            raw_daily_usd, 1, 1_000_000, DEFAULTS["MAX_DAILY_LOSS_USD"], strict, "MAX_DAILY_LOSS_USD"
        )
        if daily_usd_present
        else _fail(strict, "MAX_DAILY_LOSS_USD is required", DEFAULTS["MAX_DAILY_LOSS_USD"])
    )
    # Strategy mode: absent key defaults to the code fallback (mr_only)
    # even in strict mode (rollout safety for older settings files);
    # a present-but-invalid value fails strict validation.
    raw_mode, mode_present = _pick(source, "STRATEGY_MODE", *_ALIASES["STRATEGY_MODE"])
    if mode_present:
        mode_text = str(raw_mode).strip().lower() if raw_mode is not None else ""
        if mode_text not in STRATEGY_MODES:
            if strict:
                raise ValueError(
                    "STRATEGY_MODE must be one of mr_only, trend_only, both"
                )
            strategy_mode = DEFAULTS["STRATEGY_MODE"]
        else:
            strategy_mode = mode_text
    else:
        strategy_mode = DEFAULTS["STRATEGY_MODE"]
    # Trend ADX floor: absent defaults to 30.0 in both modes (same
    # rollout rule as MAX_ACCOUNT_DRAWDOWN_PCT).
    raw_trend_adx, trend_adx_present = _pick(
        source, "TREND_ADX_MIN", *_ALIASES["TREND_ADX_MIN"]
    )
    trend_adx_min = (
        _validated_number(
            raw_trend_adx, 0, 100, DEFAULTS["TREND_ADX_MIN"], strict, "TREND_ADX_MIN"
        )
        if trend_adx_present
        else DEFAULTS["TREND_ADX_MIN"]
    )
    raw_session_windows, _session_present = _pick(
        source, "SESSION_WINDOWS", *_ALIASES["SESSION_WINDOWS"]
    )
    session_windows = _session_windows_value(raw_session_windows, strict)
    enable_ema_slope = _bool_pick(
        source,
        "ENABLE_EMA_SLOPE_FILTER",
        _ALIASES["ENABLE_EMA_SLOPE_FILTER"],
        DEFAULTS["ENABLE_EMA_SLOPE_FILTER"],
        strict,
    )
    enable_dynamic_tp2 = _bool_pick(
        source,
        "ENABLE_DYNAMIC_TP2",
        _ALIASES["ENABLE_DYNAMIC_TP2"],
        DEFAULTS["ENABLE_DYNAMIC_TP2"],
        strict,
    )
    mr_require_3index = _bool_pick(
        source,
        "MR_REQUIRE_3INDEX_CONFLUENCE",
        _ALIASES["MR_REQUIRE_3INDEX_CONFLUENCE"],
        DEFAULTS["MR_REQUIRE_3INDEX_CONFLUENCE"],
        strict,
    )

    # Per-symbol overrides + active gate: absent keys default to
    # no-overrides / all-enabled in both modes (rollout-safe for older
    # settings files, same rule as STRATEGY_MODE); present-but-invalid
    # values fail strict validation.
    raw_overrides, overrides_present = _pick(
        source, "SYMBOL_OVERRIDES", *_ALIASES["SYMBOL_OVERRIDES"]
    )
    symbol_overrides = (
        _symbol_overrides_value(raw_overrides, strict) if overrides_present else {}
    )
    raw_active, active_present = _pick(source, "ACTIVE_SYMBOLS", *_ALIASES["ACTIVE_SYMBOLS"])
    active_symbols = _active_symbols_value(raw_active, strict) if active_present else []

    raw_webhook, _ = _pick(source, "DISCORD_WEBHOOK_URL", *_ALIASES["DISCORD_WEBHOOK_URL"])
    webhook = _webhook_value(raw_webhook, strict)

    cleaned = {
        "RSI_OVERSOLD": round(oversold, 2),
        "RSI_OVERBOUGHT": round(overbought, 2),
        "ENABLE_AUTO_TRADE": _bool(source, "ENABLE_AUTO_TRADE", DEFAULTS["ENABLE_AUTO_TRADE"], strict),
        "MAX_SHARES_PER_TRADE": int(shares),
        "STOP_LOSS_PCT": round(stop_pct, 4),
        "TAKE_PROFIT_PCT": round(target_pct, 4),
        "TRAIL_PCT": round(trail_pct, 4),
        "MAX_DAILY_LOSS_USD": round(float(max_daily_loss_usd), 2),
        "STRATEGY_MODE": strategy_mode,
        "TREND_ADX_MIN": round(float(trend_adx_min), 4),
        "MAX_ACCOUNT_DRAWDOWN_PCT": round(float(max_drawdown_pct), 4),
        "MAX_CONCURRENT_POSITIONS": concurrent,
        "MAX_CONCURRENT_SAME_SIDE": same_side,
        "COOLDOWN_LOSS_MINUTES": cooldown_loss,
        "COOLDOWN_WIN_MINUTES": cooldown_win,
        "RTH_START_CT": rth_start,
        "RTH_END_CT": rth_end,
        "OPEN_BLACKOUT_START_CT": blackout_start,
        "OPEN_BLACKOUT_END_CT": blackout_end,
        "EMA_SLOPE_ATR_MULTIPLIER": round(float(slope_multiplier), 4),
        "ADX15_MAX_THRESHOLD": round(float(adx15_max), 4),
        "MIN_ATR15_PCT": round(float(min_atr15_pct), 4),
        "SESSION_WINDOWS": session_windows,
        "ENABLE_EMA_SLOPE_FILTER": bool(enable_ema_slope),
        "ENABLE_DYNAMIC_TP2": bool(enable_dynamic_tp2),
        "MR_REQUIRE_3INDEX_CONFLUENCE": bool(mr_require_3index),
        "SYMBOL_OVERRIDES": symbol_overrides,
        "ACTIVE_SYMBOLS": active_symbols,
        "DISCORD_WEBHOOK_URL": webhook,
    }
    for canonical, aliases in _ALIASES.items():
        for alias in aliases:
            cleaned[alias] = cleaned[canonical]
    return cleaned


def coerce_settings(raw: dict | None) -> dict:
    return interpret_settings(raw, strict=False)


def validate_settings(raw: dict | None) -> dict:
    return interpret_settings(raw, strict=True)


def load_settings(path: Path | None = None) -> dict:
    """Read settings.json, or the defaults when the file is missing or unreadable.

    A bad file does not enable auto-trade. The existing IBKR session is left alone.
    """
    target = Path(path) if path is not None else SETTINGS_PATH
    raw = read_json(target)
    if raw is None:
        settings = coerce_settings({})
        if not target.exists():
            write_json(target, settings)
        return settings
    return coerce_settings(raw)


_CANONICAL_KEYS = {
    "RSI_OVERSOLD",
    "RSI_OVERBOUGHT",
    "ENABLE_AUTO_TRADE",
    "MAX_SHARES_PER_TRADE",
    "STOP_LOSS_PCT",
    "TAKE_PROFIT_PCT",
    "TRAIL_PCT",
    "MAX_DAILY_LOSS_USD",
    "STRATEGY_MODE",
    "TREND_ADX_MIN",
    "MAX_CONCURRENT_POSITIONS",
    "MAX_CONCURRENT_SAME_SIDE",
    "COOLDOWN_LOSS_MINUTES",
    "COOLDOWN_WIN_MINUTES",
    "RTH_START_CT",
    "RTH_END_CT",
    "OPEN_BLACKOUT_START_CT",
    "OPEN_BLACKOUT_END_CT",
    "EMA_SLOPE_ATR_MULTIPLIER",
    "ADX15_MAX_THRESHOLD",
    "MIN_ATR15_PCT",
    "SESSION_WINDOWS",
    "ENABLE_EMA_SLOPE_FILTER",
    "ENABLE_DYNAMIC_TP2",
    "MR_REQUIRE_3INDEX_CONFLUENCE",
    "SYMBOL_OVERRIDES",
    "ACTIVE_SYMBOLS",
    "DISCORD_WEBHOOK_URL",
}


def save_settings(updates: dict, path: Path | None = None) -> dict:
    """Merge, validate, and atomically replace settings.json."""
    target = Path(path) if path is not None else SETTINGS_PATH
    # Start from canonical keys only so a lowercase-only update cannot be
    # shadowed by a stale uppercase twin kept in the loaded settings.
    current = {key: value for key, value in load_settings(target).items() if key in _CANONICAL_KEYS}
    if not isinstance(updates, dict):
        raise ValueError("settings must be an object")
    merged = dict(current)
    # When an update touches any spelling of a setting, drop the saved
    # canonical twin first so the new spelling is the one that validates.
    for canonical, aliases in _ALIASES.items():
        group = (canonical, *aliases)
        if any(key in updates for key in group):
            for key in group:
                merged.pop(key, None)
    merged.update(updates)
    cleaned = validate_settings(merged)
    write_json(target, cleaned)
    return cleaned


def request_flatten(path: Path | None = None) -> dict:
    target = Path(path) if path is not None else FLATTEN_PATH
    payload = {"requested_at": datetime.now(ET).isoformat()}
    write_json(target, payload)
    return payload


def consume_flatten(path: Path | None = None) -> bool:
    """Claim a one-shot flatten request. A second call is a no-op."""
    target = Path(path) if path is not None else FLATTEN_PATH
    if not target.is_file():
        return False
    try:
        target.unlink()
    except OSError:
        return False
    return True


def read_state(path: Path | None = None) -> dict | None:
    return read_json(Path(path) if path is not None else STATE_PATH)


def write_state(payload: dict, path: Path | None = None) -> None:
    write_json(Path(path) if path is not None else STATE_PATH, payload)


def assemble_state(
    *,
    rows: list[dict],
    recent_alerts: list[dict],
    paper: dict,
    settings: dict,
    ibkr: dict,
    generated_at: str | None,
    active_alerts: list[dict] | None = None,
    flatten: dict | None = None,
    scan_error: str | None = None,
    scanner: str = "ok",
) -> dict:
    symbols = {}
    for row in rows:
        symbols[row["symbol"]] = {
            "rsi": row.get("rsi") or {},
            "price": row.get("price") or {},
            "bar": row.get("bar") or {},
            "signal": row.get("signal") or "",
            "local_symbol": row.get("local_symbol"),
            "ema9": row.get("ema9"),
            "ema50": row.get("ema50"),
            "ema50_1m": row.get("ema50_1m"),
            "ema20_5m": row.get("ema20_5m"),
            "ema20_slope_5m": row.get("ema20_slope_5m"),
            "atr14_5m": row.get("atr14_5m"),
            "avg_range": row.get("avg_range"),
            "trigger_range": row.get("trigger_range"),
            "trigger_move": row.get("trigger_move"),
            # Regime/Donchian display fields (2026-12-22 audit): plain
            # rows carry these, but this whitelist dropped them, so
            # runtime_state.json/dashboard showed null ADX/ATR/trend,
            # 0/4 INSUFFICIENT DATA and DEAD TAPE while true values
            # existed. Trading gates never read state; display only.
            "adx15": row.get("adx15"),
            "atr15_pct": row.get("atr15_pct"),
            "trend15": row.get("trend15"),
            "regime": row.get("regime"),
            "donchian_channel": row.get("donchian_channel"),
            "donchian_high_20": row.get("donchian_high_20"),
            "donchian_low_20": row.get("donchian_low_20"),
            "donchian_close_5m": row.get("donchian_close_5m"),
            "donchian_breakout_status": row.get("donchian_breakout_status"),
            "donchian_breakout_direction": row.get("donchian_breakout_direction"),
            "donchian_is_breakout": row.get("donchian_is_breakout"),
            "donchian_checklist": row.get("donchian_checklist"),
            "ttf_checklist": row.get("ttf_checklist"),
            "mr_alignment": row.get("mr_alignment"),
        }
        if row.get("trendline"):
            symbols[row["symbol"]]["trendline"] = row["trendline"]
        if row.get("entry"):
            symbols[row["symbol"]]["entry"] = row["entry"]
    return {
        "timestamp": generated_at,
        "ibkr": ibkr,
        "paper_port": IB_PAPER_PORT,
        "auto_trade": bool(settings.get("ENABLE_AUTO_TRADE")),
        "symbols": symbols,
        "recent_alerts": list(recent_alerts)[-30:],
        "active_alerts": list(active_alerts or []),
        "paper": paper,
        "settings": settings,
        "flatten": flatten,
        "scan_error": scan_error,
        "scanner": scanner,
        "data_host": IB_HOST,
        "data_port": IB_DATA_PORT,
    }


def empty_state() -> dict:
    return assemble_state(
        rows=[],
        recent_alerts=[],
        paper={
            "connected": False,
            "account": None,
            "daily_pnl": None,
            "positions": [],
            "halted": False,
            "fills": [],
            "status": "waiting for scanner",
        },
        settings=load_settings(),
        ibkr={"connected": False, "host": IB_HOST, "port": IB_DATA_PORT},
        generated_at=None,
        scanner="waiting",
    )
