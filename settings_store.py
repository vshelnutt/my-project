"""Tunable scanner settings and the dashboard snapshot files.

The web process and the scanner share three JSON files. Neither this module
nor the dashboard opens an IBKR socket. The scanner reloads settings.json on
every cycle and is the only process that writes runtime_state.json.
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from config import (
    ENABLE_AUTO_TRADE,
    IB_DATA_PORT,
    IB_HOST,
    IB_PAPER_PORT,
    MAX_DAILY_LOSS,
    MAX_SHARES_PER_TRADE,
    RSI_OVERBOUGHT,
    RSI_OVERSOLD,
)

ET = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parent
SETTINGS_PATH = ROOT / "settings.json"
STATE_PATH = ROOT / "runtime_state.json"
FLATTEN_PATH = ROOT / "flatten_request.json"

# Stop and target are percents of the reference price.
# 0.10% / 0.20% is about $0.50 / $1.00 on a $500 ETF (the old dollar brackets).
DEFAULTS = {
    "RSI_OVERSOLD": float(RSI_OVERSOLD),
    "RSI_OVERBOUGHT": float(RSI_OVERBOUGHT),
    "ENABLE_AUTO_TRADE": bool(ENABLE_AUTO_TRADE),
    "MAX_SHARES_PER_TRADE": int(MAX_SHARES_PER_TRADE),
    "STOP_LOSS_PCT": 0.10,
    "TAKE_PROFIT_PCT": 0.20,
    "MAX_DAILY_LOSS": float(MAX_DAILY_LOSS),
}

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


def _number(raw: dict, key: str, lo: float, hi: float, default: float, strict: bool) -> float:
    if key not in raw or raw[key] is None:
        return _fail(strict, f"{key} is required", default)
    try:
        value = float(raw[key])
    except (TypeError, ValueError):
        return _fail(strict, f"{key} must be a number", default)
    if not math.isfinite(value) or value < lo or value > hi:
        return _fail(strict, f"{key} must be between {lo} and {hi}", default)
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
    shares = _number(source, "MAX_SHARES_PER_TRADE", 1, 500, DEFAULTS["MAX_SHARES_PER_TRADE"], strict)
    if not float(shares).is_integer():
        if strict:
            raise ValueError("MAX_SHARES_PER_TRADE must be a whole number")
        shares = DEFAULTS["MAX_SHARES_PER_TRADE"]
    return {
        "RSI_OVERSOLD": round(oversold, 2),
        "RSI_OVERBOUGHT": round(overbought, 2),
        "ENABLE_AUTO_TRADE": _bool(source, "ENABLE_AUTO_TRADE", DEFAULTS["ENABLE_AUTO_TRADE"], strict),
        "MAX_SHARES_PER_TRADE": int(shares),
        "STOP_LOSS_PCT": round(
            _number(source, "STOP_LOSS_PCT", 0.01, 20, DEFAULTS["STOP_LOSS_PCT"], strict), 4
        ),
        "TAKE_PROFIT_PCT": round(
            _number(source, "TAKE_PROFIT_PCT", 0.01, 20, DEFAULTS["TAKE_PROFIT_PCT"], strict), 4
        ),
        "MAX_DAILY_LOSS": round(
            _number(source, "MAX_DAILY_LOSS", 1, 1_000_000, DEFAULTS["MAX_DAILY_LOSS"], strict), 2
        ),
    }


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


def save_settings(updates: dict, path: Path | None = None) -> dict:
    """Merge, validate, and atomically replace settings.json."""
    target = Path(path) if path is not None else SETTINGS_PATH
    current = load_settings(target)
    if not isinstance(updates, dict):
        raise ValueError("settings must be an object")
    merged = dict(current)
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
