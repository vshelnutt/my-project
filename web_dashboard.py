"""Lightweight HAL RSI-3000 dashboard.

Serves templates/index.html and JSON files the scanner already writes.
This process does not import the broker client and does not open a socket
to IBKR Gateway.

    ./venv/bin/python web_dashboard.py
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from jinja2 import Environment, FileSystemLoader, select_autoescape

import eod_chart
from checklist import build_donchian_checklist, build_mr_alignment, build_ttf_checklist, select_primary_checklist
from config import FUTURE_MULTIPLIER, FUTURE_TICK, IB_PAPER_PORT, MAX_DAILY_LOSS_USD, SYMBOLS, TRADE_SYMBOLS
from regime import display_regime
from settings_store import ET, active_symbol_roots, empty_state, load_settings, normalize_strategy_mode, normalize_symbol_overrides, read_state, request_flatten, save_settings

CT_ZONE = ZoneInfo("America/Chicago")

ROOT = Path(__file__).resolve().parent
TEMPLATES = ROOT / "templates"
REPORTS_DIR = ROOT / "reports"
_EOD_FILE_RE = re.compile(r"^eod_\d{4}-\d{2}-\d{2}\.png$")

_env = Environment(
    loader=FileSystemLoader(TEMPLATES),
    autoescape=select_autoescape(["html", "xml"]),
)

app = FastAPI(title="HAL RSI-3000", docs_url=None, redoc_url=None, openapi_url=None)


TP2_LABEL = "TP2 (1M 50 EMA)"


def tiered_bracket_description(order_qty, dynamic_tp2: bool = True) -> str:
    """Strict 3-leg exit label, mirroring trader.split_take_profit_quantities.

    TP2 tracks the live 1m 50-EMA when dynamic TP2 is enabled, so its
    leg is labelled by source (``TP2 (1M 50 EMA)``, qty 1); with dynamic
    TP2 off it is labelled ``TP2 (FIXED)`` at the static full target.
    """
    label = TP2_LABEL if dynamic_tp2 else "TP2 (FIXED)"
    try:
        qty = int(order_qty)
    except (TypeError, ValueError):
        qty = 3
    if qty >= 3:
        return f"TP1 (1) -> {label} -> Runner Trail ({qty - 2})"
    if qty == 2:
        return f"TP1 (1) -> {label} -> Runner Trail (0)"
    if qty == 1:
        return "TP1 (1) -> Runner Trail (0)"
    return f"TP1 (1) -> {label} -> Runner Trail (1)"


def _round_tick(price: float, tick: float) -> float:
    if tick <= 0:
        return round(float(price), 2)
    return round(round(float(price) / tick) * tick, 2)


def _dynamic_tp2(side: str, entry: float, ema50, stop_pct: float, tick: float, fallback, tp1):
    """TP2 (1M 50 EMA) target mirroring trader.dynamic_tp2_price.

    Tick-rounded live 1m 50-EMA clamped by the minimum-profit floor
    entry +/- entry * max(stop_pct * 1.25, 0.15%) and kept strictly
    beyond TP1 by a tick; the static full-target fallback stands when
    no EMA is available.
    """
    direction = 1.0 if side == "LONG" else -1.0
    try:
        ema_value = float(ema50) if ema50 is not None else None
    except (TypeError, ValueError):
        ema_value = None
    if ema_value is None or ema_value <= 0 or not entry:
        return fallback
    floor_pct = max(float(stop_pct or 0.12) * 1.25, 0.15)
    floor_px = _round_tick(entry + direction * entry * floor_pct / 100.0, tick)
    ema_px = _round_tick(ema_value, tick)
    tp2 = max(ema_px, floor_px) if direction > 0 else min(ema_px, floor_px)
    if tp1:
        beyond = _round_tick(float(tp1) + direction * tick, tick)
        tp2 = max(tp2, beyond) if direction > 0 else min(tp2, beyond)
    return tp2


def _bracket_levels(side: str, entry: float, stop_pct: float, target_pct: float, tick: float, ema50=None):
    """TP1 (0.5x target) / TP2 (1M 50 EMA, static fallback) / fixed stop."""
    direction = 1.0 if side == "LONG" else -1.0
    target_dist = entry * target_pct / 100.0
    stop_dist = entry * stop_pct / 100.0
    tp1 = _round_tick(entry + direction * 0.5 * target_dist, tick)
    tp2_static = _round_tick(entry + direction * target_dist, tick)
    tp2 = _dynamic_tp2(side, entry, ema50, stop_pct, tick, tp2_static, tp1)
    return (
        tp1,
        tp2,
        _round_tick(entry - direction * stop_dist, tick),
    )


def build_active_positions(state: dict) -> dict:
    """Live active-trade map keyed by SPY/QQQ/IWM for the position banner.

    Combines the scanner's ``paper.active_positions`` (stage and bracket
    levels from the scaled-bracket state) with live ``paper.positions``
    and the scanner's live price per symbol. ``qty_open`` and
    ``unrealized_pnl`` ALWAYS mirror the live IBKR positions reading
    (``paper.positions``, built from ``ib.positions()`` by the trader):
    when that list is present a symbol absent from it is flat at IBKR
    and is omitted outright -- the scanner's local ``qty_open`` is never
    echoed as a phantom position. ``unrealized_pnl`` is recomputed
    here from the live price, entry, and that live quantity whenever a
    live price is available. Symbols with no open quantity are omitted.
    """
    if not isinstance(state, dict):
        return {}
    settings = state.get("settings") if isinstance(state.get("settings"), dict) else {}
    try:
        stop_pct = float(settings.get("STOP_LOSS_PCT", settings.get("stop_pct", 0.12)) or 0.12)
    except (TypeError, ValueError):
        stop_pct = 0.12
    try:
        target_pct = float(
            settings.get("TAKE_PROFIT_PCT", settings.get("target_pct", 0.24)) or 0.24
        )
    except (TypeError, ValueError):
        target_pct = 0.24
    paper = state.get("paper") if isinstance(state.get("paper"), dict) else {}
    scanner_map = paper.get("active_positions") if isinstance(paper.get("active_positions"), dict) else {}
    live_map: dict[str, dict] = {}
    for row in paper.get("positions") or []:
        if isinstance(row, dict) and row.get("symbol") in SYMBOLS:
            try:
                if float(row.get("qty") or 0) != 0:
                    live_map[row["symbol"]] = row
            except (TypeError, ValueError):
                continue
    # A present paper.positions list IS the live IBKR reading: a symbol
    # missing from it is flat, whatever local state claims.
    positions_known = isinstance(paper.get("positions"), list)
    symbols_state = state.get("symbols") if isinstance(state.get("symbols"), dict) else {}
    active: dict[str, dict] = {}
    for symbol in TRADE_SYMBOLS:
        scanned = scanner_map.get(symbol) if isinstance(scanner_map.get(symbol), dict) else {}
        live_row = live_map.get(symbol)
        if not scanned and live_row is None:
            continue
        if live_row is None and positions_known:
            continue  # flat at IBKR: never echo a phantom qty_open
        # Quantity: live IBKR qty; local scanner qty only when there is
        # no live positions reading at all.
        qty_open = None
        if live_row is not None:
            qty_open = abs(float(live_row.get("qty") or 0))
        elif scanned.get("qty_open") is not None:
            try:
                qty_open = abs(float(scanned["qty_open"]))
            except (TypeError, ValueError):
                qty_open = None
        if not qty_open:
            continue
        side = str(scanned.get("side") or "").upper()
        if side in {"BUY", "LONG"}:
            side = "LONG"
        elif side in {"SELL", "SHORT"}:
            side = "SHORT"
        elif live_row is not None and float(live_row.get("qty") or 0) < 0:
            side = "SHORT"
        else:
            side = "LONG"
        entry = scanned.get("entry_price")
        if entry is None and live_row is not None:
            entry = live_row.get("avg_cost")
        try:
            entry_price = round(float(entry), 2) if entry is not None else None
        except (TypeError, ValueError):
            entry_price = None
        stage = str(scanned.get("stage") or "INITIAL").upper()
        if stage not in {"INITIAL", "TP1 HIT", "RUNNER TRAIL"}:
            stage = "INITIAL"
        tick = float(FUTURE_TICK.get(SYMBOLS.get(symbol, ""), 0.25))
        tp1 = scanned.get("tp1")
        tp2 = scanned.get("tp2")
        stop_price = scanned.get("stop_price")
        # Live 1m 50-EMA for the TP2 (1M 50 EMA) readout: scanner state
        # first, then the scan row's ema50_1m / ema50["1"].
        row_state_for_ema = symbols_state.get(symbol) if isinstance(symbols_state.get(symbol), dict) else {}
        ema50_value = scanned.get("ema50")
        if ema50_value is None:
            ema50_value = row_state_for_ema.get("ema50_1m")
        if ema50_value is None and isinstance(row_state_for_ema.get("ema50"), dict):
            ema50_value = row_state_for_ema["ema50"].get("1", row_state_for_ema["ema50"].get(1))
        if (tp1 is None or tp2 is None or stop_price is None) and entry_price:
            synth_tp1, synth_tp2, synth_stop = _bracket_levels(
                side, entry_price, stop_pct, target_pct, tick, ema50=ema50_value
            )
            tp1 = synth_tp1 if tp1 is None else tp1
            tp2 = synth_tp2 if tp2 is None else tp2
            stop_price = synth_stop if stop_price is None else stop_price
        # UnrealizedPnL mirrors the LIVE quantity: recompute from the
        # live price whenever one is available; the scanner's figure is
        # only a fallback for when no live price exists.
        unrealized = None
        if entry_price:
            row_state = symbols_state.get(symbol) if isinstance(symbols_state.get(symbol), dict) else {}
            prices = row_state.get("price") if isinstance(row_state.get("price"), dict) else {}
            live_price = prices.get("1", prices.get(1))
            if live_price is not None:
                try:
                    direction = 1.0 if side == "LONG" else -1.0
                    multiplier = float(FUTURE_MULTIPLIER.get(SYMBOLS.get(symbol, ""), 1.0))
                    unrealized = round(
                        direction * (float(live_price) - entry_price) * qty_open * multiplier, 2
                    )
                except (TypeError, ValueError):
                    unrealized = None
        if unrealized is None:
            unrealized = scanned.get("unrealized_pnl")
        active[symbol] = {
            "side": side,
            "qty_open": int(qty_open) if float(qty_open).is_integer() else qty_open,
            "entry_price": entry_price,
            "unrealized_pnl": (
                round(float(unrealized), 2) if unrealized is not None else None
            ),
            "stage": stage,
            "tp1": round(float(tp1), 2) if tp1 is not None else None,
            "tp2": round(float(tp2), 2) if tp2 is not None else None,
            "tp2_label": scanned.get("tp2_label") or TP2_LABEL,
            "ema50": ema50_value,
            "stop_price": round(float(stop_price), 2) if stop_price is not None else None,
            "strategy": scanned.get("strategy"),
        }
    return active


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return _env.get_template("index.html").render()


def _state_ct_date(state: dict):
    """Chicago trading-day date a runtime_state snapshot belongs to, or None."""
    paper = state.get("paper") if isinstance(state.get("paper"), dict) else {}
    stamped = paper.get("daily_pnl_date")
    if stamped:
        try:
            return datetime.strptime(str(stamped)[:10], "%Y-%m-%d").date()
        except ValueError:
            pass
    stamp = str(state.get("timestamp") or "")
    try:
        moment = datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S ET")
    except ValueError:
        return None
    return moment.replace(tzinfo=ET).astimezone(CT_ZONE).date()


def _apply_today_only_pnl(state: dict) -> dict:
    """Never show yesterday's frozen P&L badges.

    The trader binds every P&L field to IBKR (accountValues/reqPnL)
    for the current Chicago day; this is the dashboard-side guard
    for a stale runtime_state.json (scanner down/errored overnight):
    a snapshot from an earlier CT date has its IBKR P&L fields
    cleared to None (unknown) instead of carrying yesterday's
    figure — and never a locally invented 0.0.
    """
    paper = state.get("paper") if isinstance(state.get("paper"), dict) else None
    if paper is None:
        return state
    if all(
        paper.get(field) is None
        for field in ("daily_pnl", "realized_pnl", "unrealized_pnl", "net_liquidation")
    ):
        return state
    ref_date = _state_ct_date(state)
    if ref_date is not None and ref_date != datetime.now(CT_ZONE).date():
        for field in ("daily_pnl", "realized_pnl", "unrealized_pnl", "net_liquidation"):
            paper[field] = None
    return state


def _visible_state(state: dict) -> dict:
    """Keep the dashboard on the three equity labels. Older state files are trimmed here."""
    _apply_today_only_pnl(state)
    state["active_positions"] = build_active_positions(state)
    symbols = state.get("symbols")
    if isinstance(symbols, dict):
        state["symbols"] = {name: row for name, row in symbols.items() if name in SYMBOLS}
        # Per-symbol regime readout for the index cards: recomputed here
        # from the row's completed-15m ADX/ATR% so /api/state always
        # carries it even when runtime_state.json predates the field.
        _settings = state.get("settings") if isinstance(state.get("settings"), dict) else {}
        try:
            _trend_adx_min = float(
                _settings.get("TREND_ADX_MIN", _settings.get("trend_adx_min", 30.0)) or 30.0
            )
        except (TypeError, ValueError):
            _trend_adx_min = 30.0
        # Per-symbol overrides + active gate (SYMBOL_OVERRIDES /
        # ACTIVE_SYMBOLS): annotate each card row so the UI can show
        # disabled symbols and their effective trend-ADX threshold.
        _active_roots = set(active_symbol_roots(_settings))
        _overrides = normalize_symbol_overrides(_settings.get("SYMBOL_OVERRIDES"))

        def _threshold(*keys, default):
            for _key in keys:
                if _settings.get(_key) is not None:
                    try:
                        return float(_settings[_key])
                    except (TypeError, ValueError):
                        return default
            return default

        _oversold = _threshold("RSI_OVERSOLD", "rsi_oversold", default=30.0)
        _overbought = _threshold("RSI_OVERBOUGHT", "rsi_overbought", default=70.0)
        _strategy_mode = normalize_strategy_mode(_settings.get("STRATEGY_MODE"))
        _require_3index = bool(
            _settings.get(
                "MR_REQUIRE_3INDEX_CONFLUENCE",
                _settings.get("mr_require_3index_confluence", False),
            )
        )

        def _row_rsi(row_, minutes):
            mapping = row_.get("rsi") if isinstance(row_.get("rsi"), dict) else {}
            raw = mapping.get(minutes, mapping.get(str(minutes)))
            try:
                return float(raw)
            except (TypeError, ValueError):
                return None

        # Per-root (RSI map, 1m close, 1m EMA9) for the live 3-index
        # alignment readout; plain rows use "price", older rows "close".
        _index_values = {}
        for _sym, _r in (state.get("symbols") or {}).items():
            _rt = SYMBOLS.get(str(_sym))
            if not _rt or not isinstance(_r, dict):
                continue
            _closes = _r.get("price") if isinstance(_r.get("price"), dict) else {}
            if not _closes and isinstance(_r.get("close"), dict):
                _closes = _r["close"]
            _emas = _r.get("ema9") if isinstance(_r.get("ema9"), dict) else {}
            _index_values[_rt] = (
                _r.get("rsi") if isinstance(_r.get("rsi"), dict) else {},
                _closes.get("1", _closes.get(1)),
                _emas.get("1", _emas.get(1)),
            )
        for _name, row in state["symbols"].items():
            if isinstance(row, dict):
                _root = SYMBOLS.get(str(_name))
                _override = _overrides.get(_root or "") or {}
                row["active"] = _root in _active_roots
                row["symbol_override"] = dict(_override)
                try:
                    _row_trend_adx = float(_override.get("TREND_ADX_MIN", _trend_adx_min))
                except (TypeError, ValueError):
                    _row_trend_adx = _trend_adx_min
                row["regime"] = display_regime(
                    row.get("adx15"), row.get("atr15_pct"), _row_trend_adx
                )
                if row.get("trend15") not in ("UP", "DOWN"):
                    row["trend15"] = None
                # Dynamic confluence checklists: rebuilt here from the
                # row's live readings (scanner channel fields when
                # present, ADX/ATR%/trend always) so /api/state carries
                # both panels even for a runtime_state.json written by
                # an older scanner. Display only — no trading logic.
                _channel = row.get("donchian_channel") if isinstance(row.get("donchian_channel"), dict) else {}
                _existing_don = row.get("donchian_checklist") if isinstance(row.get("donchian_checklist"), dict) else {}
                _donchian = build_donchian_checklist(
                    row.get("adx15"),
                    row.get("atr15_pct"),
                    row.get("trend15"),
                    donchian_high=row.get(
                        "donchian_high_20", _channel.get("high_20", _existing_don.get("donchian_high_20"))
                    ),
                    donchian_low=row.get(
                        "donchian_low_20", _channel.get("low_20", _existing_don.get("donchian_low_20"))
                    ),
                    close_5m=row.get(
                        "donchian_close_5m", _channel.get("close_5m", _existing_don.get("donchian_close_5m"))
                    ),
                    adx_min=_row_trend_adx,
                    breakout_status=row.get("donchian_breakout_status") or _existing_don.get("breakout_status"),
                    breakout_direction=row.get("donchian_breakout_direction") or _existing_don.get("breakout_direction"),
                    is_breakout=row.get("donchian_is_breakout", _existing_don.get("is_breakout")),
                    prev_close_5m=_channel.get("prev_close_5m", _existing_don.get("donchian_prev_close_5m")),
                    fresh_cross=_channel.get("fresh_cross", _existing_don.get("fresh_cross")),
                )
                row["donchian_checklist"] = _donchian
                row["donchian_high_20"] = _donchian["donchian_high_20"]
                row["donchian_low_20"] = _donchian["donchian_low_20"]
                row["donchian_close_5m"] = _donchian["donchian_close_5m"]
                row["donchian_breakout_status"] = _donchian["breakout_status"]
                row["donchian_breakout_direction"] = _donchian["breakout_direction"]
                row["donchian_is_breakout"] = _donchian["is_breakout"]
                _alignment = row.get("mr_alignment") if isinstance(row.get("mr_alignment"), dict) else None
                if _alignment is None and _require_3index:
                    _rsi_values = [_row_rsi(row, m) for m in (1, 3, 5)]
                    _direction = None
                    if all(v is not None for v in _rsi_values):
                        if all(v <= _oversold for v in _rsi_values):
                            _direction = "LONG"
                        elif all(v >= _overbought for v in _rsi_values):
                            _direction = "SHORT"
                    if _direction is not None:
                        _alignment = build_mr_alignment(
                            _index_values, _direction, _oversold, _overbought
                        )
                if _alignment is not None:
                    row["mr_alignment"] = _alignment
                _ttf = build_ttf_checklist(
                    row.get("rsi"),
                    row.get("entry") if isinstance(row.get("entry"), dict) else None,
                    oversold=_oversold,
                    overbought=_overbought,
                    mr_alignment=_alignment,
                    require_3index_confluence=_require_3index,
                )
                row["ttf_checklist"] = _ttf
                row["checklists"] = {"donchian": _donchian, "ttf": _ttf}
                row["checklist_primary"] = select_primary_checklist(
                    _strategy_mode, row.get("regime"), row.get("adx15"), adx_min=_row_trend_adx
                )
    for key in ("recent_alerts", "active_alerts"):
        rows = state.get(key)
        if isinstance(rows, list):
            state[key] = [row for row in rows if isinstance(row, dict) and row.get("symbol") in SYMBOLS]
    paper = state.get("paper")
    if isinstance(paper, dict) and isinstance(paper.get("positions"), list):
        paper["positions"] = [
            row for row in paper["positions"] if isinstance(row, dict) and row.get("symbol") in SYMBOLS
        ]
    if isinstance(paper, dict) and isinstance(paper.get("fills"), list):
        # Defense in depth: collapse consecutive repeats (the per-cycle
        # "trading halted" notice) so fills stay visible in the log.
        collapsed: list[dict] = []
        for row in paper["fills"]:
            if collapsed and collapsed[-1].get("text") == row.get("text"):
                continue
            collapsed.append(row)
        paper["fills"] = collapsed
    return state


def _eod_status() -> dict:
    today = datetime.now(ET).date().isoformat()
    last_sent = eod_chart.get_last_sent_date()
    chart = REPORTS_DIR / f"eod_{today}.png"
    return {
        "date": today,
        "last_sent_date": last_sent,
        "due": eod_chart.eod_due(last_sent=last_sent),
        "chart_exists": chart.is_file(),
        "chart_url": f"/reports/eod_{today}.png" if chart.is_file() else None,
        "discord_configured": bool(eod_chart.resolve_discord_webhook(load_settings())),
        "post_time_et": "16:05",
        "post_time_ct": "15:05",
    }


@app.get("/api/state")
def api_state() -> dict:
    state = read_state()
    if not state:
        state = empty_state()
    settings = load_settings()
    # The webhook field stays blank when the .env value is in effect, so an
    # unrelated save never copies the .env secret into settings.json. Typing
    # a URL there overrides .env (settings win in resolve_discord_webhook).
    state["settings"] = settings
    state["bracket_description"] = tiered_bracket_description(
        settings.get("MAX_SHARES_PER_TRADE", settings.get("order_qty", 3)),
        dynamic_tp2=all(
            str(settings.get(key, "")).strip().lower() not in {"false", "0", "no", "off"}
            for key in ("ENABLE_DYNAMIC_TP2", "enable_dynamic_tp2")
            if key in settings
        )
        if any(key in settings for key in ("ENABLE_DYNAMIC_TP2", "enable_dynamic_tp2"))
        else True,
    )
    state["eod"] = _eod_status()
    state["active_positions"] = build_active_positions(state)
    state["auto_trade"] = bool(settings["ENABLE_AUTO_TRADE"])
    state["paper_port"] = state.get("paper_port") or IB_PAPER_PORT
    state = _visible_state(state)
    # Strategy-mode + risk readouts for the header toggle/badges. Values
    # come from the saved settings and the trader snapshot only (the
    # dashboard never computes PnL itself); unknown PnL stays None.
    paper = state.get("paper") if isinstance(state.get("paper"), dict) else {}
    try:
        daily_limit = float(
            settings.get("MAX_DAILY_LOSS_USD", settings.get("MAX_DAILY_LOSS", MAX_DAILY_LOSS_USD))
            or MAX_DAILY_LOSS_USD
        )
    except (TypeError, ValueError):
        daily_limit = float(MAX_DAILY_LOSS_USD)
    daily_pnl = paper.get("daily_pnl")
    progress = None
    if daily_pnl is not None and daily_limit > 0:
        try:
            progress = round(max(0.0, min(100.0, -float(daily_pnl) / daily_limit * 100.0)), 1)
        except (TypeError, ValueError):
            progress = None
    state["strategy_mode"] = normalize_strategy_mode(settings.get("STRATEGY_MODE"))
    state["trend_adx_min"] = settings.get("TREND_ADX_MIN", settings.get("trend_adx_min"))
    state["daily_loss"] = {
        "limit_usd": daily_limit,
        "daily_pnl": daily_pnl,
        "progress_pct": progress,
        "breached": bool(progress is not None and progress >= 100.0),
    }
    state["risk_shield"] = {
        "drawdown_pct": paper.get("account_drawdown_pct"),
        "max_pct": paper.get("max_account_drawdown_pct"),
        "peak": paper.get("equity_peak"),
        "halted": bool(paper.get("account_drawdown_halted")),
    }
    return state


@app.get("/api/settings")
def api_settings() -> dict:
    return load_settings()


@app.post("/api/settings")
def api_save_settings(payload: dict = Body(...)) -> dict:
    try:
        return save_settings(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/strategy-mode")
def api_strategy_mode(payload: dict = Body(...)) -> dict:
    """Switch STRATEGY_MODE from the header toggle; saves immediately.

    Accepts {"mode": "mr_only"|"trend_only"|"both"} (or the
    "strategy_mode" spelling). The scanner reloads settings.json every
    cycle, so no restart is needed. Invalid modes are a 400 and leave
    settings.json untouched.
    """
    raw = None
    if isinstance(payload, dict):
        raw = payload.get("mode", payload.get("strategy_mode"))
    mode_text = str(raw).strip().lower() if raw is not None else ""
    if mode_text not in ("mr_only", "trend_only", "both"):
        raise HTTPException(
            status_code=400,
            detail="mode must be one of mr_only, trend_only, both",
        )
    try:
        cleaned = save_settings({"STRATEGY_MODE": mode_text})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "ok": True,
        "strategy_mode": cleaned.get("STRATEGY_MODE", mode_text),
        "settings": cleaned,
    }


@app.get("/api/eod/status")
def api_eod_status() -> dict:
    return _eod_status()


@app.post("/api/eod/generate-send")
@app.post("/api/eod")
def api_eod_generate_send(payload: dict = Body(default=None)) -> dict:
    """Generate today's EOD chart now and post it to Discord (manual button).

    Bars come from the scanner-written cache (or yfinance) so this web
    process still never opens an IBKR socket. A successful manual post
    marks the date sent, so the 16:05 ET automatic post will not repeat it.
    """
    date_text = None
    if isinstance(payload, dict):
        date_text = payload.get("date") or None
    try:
        result = eod_chart.generate_and_post(
            date=date_text,
            settings=load_settings(),
            force=True,
            bars_source="dashboard",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # keep the dashboard message readable
        raise HTTPException(status_code=500, detail=f"EOD generation failed: {exc}") from exc
    result["ok"] = bool(result.get("generated"))
    result["chart_url"] = result.get("chart_url") or (
        f"/reports/eod_{result.get('date')}.png" if result.get("date") else None
    )
    return result


generate_todays_eod = api_eod_generate_send


@app.get("/reports/{filename}")
def api_report(filename: str):
    if not _EOD_FILE_RE.match(filename):
        raise HTTPException(status_code=404, detail="report not found")
    target = (REPORTS_DIR / filename).resolve()
    if target.parent != REPORTS_DIR.resolve() or not target.is_file():
        raise HTTPException(status_code=404, detail="report not found")
    return FileResponse(target, media_type="image/png")


@app.post("/api/flatten")
def api_flatten() -> dict:
    request_flatten()
    return {
        "ok": True,
        "message": f"Flatten queued. The scanner sends it on the paper gateway ({IB_PAPER_PORT}).",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8501, log_level="info", access_log=False)
