"""HA-RSI triple-timeframe scanner.

One pass::

    ./venv/bin/python main.py --once

Continuous scan (keeps the IBKR subscriptions warm)::

    ./venv/bin/python main.py

Each cycle reloads settings.json and writes runtime_state.json. The dashboard
reads those files and does not open its own IBKR connection.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from datetime import datetime

from alerts import send_alert
from checklist import build_donchian_checklist, build_ttf_checklist
from config import IB_DATA_PORT, IB_HOST, IB_PAPER_PORT, SCAN_INTERVAL_SECONDS, SYMBOLS
from data_fetcher import ET, connection_status, fetch_bars, front_contract_labels, shutdown, wait
from ib_loop import ensure_event_loop
from macd_curl import scan_macd_curl
from master_entry import MasterBook, advance_book, entry_views
from settings_store import assemble_state, consume_flatten, load_settings, read_state, symbol_is_active, symbol_override_for, write_state
from regime import display_regime
import shadow_ledger
from signals import donchian_alerts, format_bar_time, format_status_table, scan
from trader import PaperTrader, filter_alerts_by_active_symbols, filter_alerts_by_mode, format_setup_score, normalize_strategy_mode, rank_signals, select_basket_candidates, select_best_signals, setup_score
from random_baseline import record_gate_state
from trendline_bounce import scan_trendline


def configure_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    # Farm "connection is OK" chatter stays off the status table.
    logging.getLogger("ib_insync").setLevel(logging.CRITICAL)


def banner(settings: dict):
    mode = "ON" if settings.get("ENABLE_AUTO_TRADE") else "OFF"
    print(
        f"HA-RSI scanner | SPY QQQ IWM on CME MES MNQ M2K | one master entry on TTF confluence | "
        f"data {IB_HOST}:{IB_DATA_PORT} | paper {IB_HOST}:{IB_PAPER_PORT} | "
        f"auto-trade {mode} | strategy={settings.get('STRATEGY_MODE', 'mr_only')} | settings reload each cycle",
        flush=True,
    )


def _mr_require_3index(settings) -> bool:
    """Variant B gate flag (canonical key wins, lowercase alias accepted)."""
    if not isinstance(settings, dict):
        return False
    raw = settings.get(
        "MR_REQUIRE_3INDEX_CONFLUENCE",
        settings.get("mr_require_3index_confluence", False),
    )
    return bool(raw)


def _plain_entry_thresholds(settings: dict) -> tuple[float, float]:
    def _pick(*keys, default):
        for key in keys:
            if isinstance(settings, dict) and settings.get(key) is not None:
                try:
                    return float(settings[key])
                except (TypeError, ValueError):
                    return default
        return default

    return (
        _pick("RSI_OVERSOLD", "rsi_oversold", default=30.0),
        _pick("RSI_OVERBOUGHT", "rsi_overbought", default=70.0),
    )


def _plain_rows(
    rows: list[dict],
    trend_adx_min: float = 30.0,
    oversold: float = 30.0,
    overbought: float = 70.0,
    require_3index_confluence: bool = False,
) -> list[dict]:
    plain = []
    for row in rows:
        channel = row.get("donchian_channel") if isinstance(row.get("donchian_channel"), dict) else {}
        existing_donchian = row.get("donchian_checklist") if isinstance(row.get("donchian_checklist"), dict) else {}
        channel_high = row.get("donchian_high_20", channel.get("high_20", existing_donchian.get("donchian_high_20")))
        channel_low = row.get("donchian_low_20", channel.get("low_20", existing_donchian.get("donchian_low_20")))
        channel_close = row.get("donchian_close_5m", channel.get("close_5m", existing_donchian.get("donchian_close_5m")))
        donchian_checklist = build_donchian_checklist(
            row.get("adx15"),
            row.get("atr15_pct"),
            row.get("trend15"),
            donchian_high=channel_high,
            donchian_low=channel_low,
            close_5m=channel_close,
            adx_min=trend_adx_min,
            prev_close_5m=channel.get("prev_close_5m"),
            fresh_cross=channel.get("fresh_cross") if "fresh_cross" in channel else None,
        )
        ttf_checklist = build_ttf_checklist(
            row.get("rsi"),
            row.get("entry"),
            oversold=oversold,
            overbought=overbought,
            mr_alignment=row.get("mr_alignment") if isinstance(row.get("mr_alignment"), dict) else None,
            require_3index_confluence=bool(require_3index_confluence),
        )
        plain.append(
            {
                "symbol": row["symbol"],
                "rsi": {
                    str(minutes): None if row["rsi"].get(minutes) is None else round(float(row["rsi"][minutes]), 2)
                    for minutes in (1, 3, 5)
                },
                "price": {
                    str(minutes): None if row["close"].get(minutes) is None else round(float(row["close"][minutes]), 2)
                    for minutes in (1, 3, 5)
                },
                "bar": {str(minutes): format_bar_time(row["bar"].get(minutes)) for minutes in (1, 3, 5)},
                "signal": row.get("signal") or "",
                "local_symbol": row.get("local_symbol"),
                "ema9": {str(k): (None if (row.get("ema9") or {}).get(k) is None else round(float(row["ema9"][k]), 2)) for k in (1, 3, 5)} if isinstance(row.get("ema9"), dict) else row.get("ema9"),
                "ema50": {str(k): (None if (row.get("ema50") or {}).get(k) is None else round(float(row["ema50"][k]), 2)) for k in (1, 3, 5)} if isinstance(row.get("ema50"), dict) else row.get("ema50"),
                "ema50_1m": (None if row.get("ema50_1m") is None else round(float(row["ema50_1m"]), 2)) if row.get("ema50_1m") is not None else ((row.get("ema50") or {}).get(1) if isinstance(row.get("ema50"), dict) else None),
                "ema20_5m": (None if row.get("ema20_5m") is None else round(float(row["ema20_5m"]), 2)),
                "ema20_slope_5m": (None if row.get("ema20_slope_5m") is None else round(float(row["ema20_slope_5m"]), 4)),
                "atr14_5m": (None if row.get("atr14_5m") is None else round(float(row["atr14_5m"]), 4)),
                "adx15": (None if row.get("adx15") is None else round(float(row["adx15"]), 2)),
                "atr15_pct": (None if row.get("atr15_pct") is None else round(float(row["atr15_pct"]), 4)),
                "trend15": row.get("trend15") if row.get("trend15") in ("UP", "DOWN") else None,
                "donchian_channel": {
                    "high_20": donchian_checklist["donchian_high_20"],
                    "low_20": donchian_checklist["donchian_low_20"],
                    "close_5m": donchian_checklist["donchian_close_5m"],
                    "prev_close_5m": (None if channel.get("prev_close_5m") is None else round(float(channel["prev_close_5m"]), 2)),
                    "raw_breakout_direction": channel.get("raw_breakout_direction"),
                    "fresh_cross": bool(channel.get("fresh_cross")),
                },
                "donchian_high_20": donchian_checklist["donchian_high_20"],
                "donchian_low_20": donchian_checklist["donchian_low_20"],
                "donchian_close_5m": donchian_checklist["donchian_close_5m"],
                "donchian_breakout_status": donchian_checklist["breakout_status"],
                "donchian_breakout_direction": donchian_checklist["breakout_direction"],
                "donchian_is_breakout": donchian_checklist["is_breakout"],
                "donchian_checklist": donchian_checklist,
                "ttf_checklist": ttf_checklist,
                "mr_alignment": row.get("mr_alignment") if isinstance(row.get("mr_alignment"), dict) else None,
                "regime": display_regime(row.get("adx15"), row.get("atr15_pct"), trend_adx_min),
                "avg_range": row.get("avg_range"),
                "trigger_range": row.get("trigger_range"),
                "trigger_move": row.get("trigger_move"),
            }
        )
    return plain


def _public_alert(alert: dict, stamp: str) -> dict:
    return {
        "time": stamp,
        "type": alert.get("type"),
        "symbol": alert.get("symbol"),
        "direction": alert.get("direction"),
        "timeframe": None if alert.get("timeframe") is None else str(alert.get("timeframe")),
        "price": alert.get("reference_price"),
    }


def _merge_fills(paper: dict, previous: dict) -> dict:
    fresh = list(paper.get("fills") or [])
    prior = list((previous.get("paper") or {}).get("fills") or [])
    merged = list(prior)
    seen = {(item.get("time"), item.get("text")) for item in merged}
    for item in fresh:
        key = (item.get("time"), item.get("text"))
        if key not in seen:
            merged.append(item)
            seen.add(key)
    # Collapse runs of the same text (the per-cycle "trading halted"
    # notice) so repeated lines cannot evict real fills from the log.
    collapsed: list[dict] = []
    for item in merged:
        if collapsed and collapsed[-1].get("text") == item.get("text"):
            continue
        collapsed.append(item)
    updated = dict(paper)
    updated["fills"] = collapsed[-40:]
    return updated


def _listed(alert: dict) -> bool:
    symbol = alert.get("symbol")
    if symbol:
        return symbol in SYMBOLS
    head = str(alert.get("type") or "").split(" ", 1)[0]
    return head in SYMBOLS


def _ttf_alerts(alerts: list[dict]) -> list[dict]:
    """TTF rows for the order path. Divergence stays a scoring flag."""
    return [alert for alert in alerts if "DIVERGENCE" not in str(alert.get("type") or "")]


def _trade_alerts(alerts: list[dict], entries: dict | None, settings: dict | None = None) -> list[dict]:
    """Enrich TTF alerts with the confluence score and keep only score >= 2.

    An order may fire only while the triple-timeframe RSI direction is
    active (the TTF alert itself) and the master-entry score is at least 2.
    Raw score 0 or 1 TTF signals are blocked here and again in the trader.
    With ``MR_REQUIRE_3INDEX_CONFLUENCE`` on (Variant B), an MR alert
    additionally needs all of MES/MNQ/M2K aligned on the signal bar
    (``signals.mr_alignment_for`` stamp); fewer than 3 logs
    ``SKIP_3INDEX_CONFLUENCE`` and never reaches the trader. Donchian
    trend alerts never pass through here and stay untouched.
    """
    require_3index = _mr_require_3index(settings)
    ready: list[dict] = []
    for alert in _ttf_alerts(alerts):
        view = (entries or {}).get(alert.get("symbol") or "")
        if not view:
            continue
        if view.get("direction") != alert.get("direction"):
            continue
        if view.get("extension_blocked"):
            continue
        if "trade_ready" in view and not view.get("trade_ready"):
            continue
        score = view.get("score")
        if score is None or int(score) < 2:
            continue
        enriched = dict(alert)
        enriched["score"] = int(score)
        if require_3index:
            alignment = alert.get("mr_alignment") if isinstance(alert.get("mr_alignment"), dict) else {}
            try:
                aligned_count = int(alignment.get("count") or 0)
            except (TypeError, ValueError):
                aligned_count = 0
            if aligned_count < 3:
                print(
                    f"SKIP_3INDEX_CONFLUENCE {alert.get('symbol')} {alert.get('direction')} "
                    f"aligned={aligned_count}/3 MR_REQUIRE_3INDEX_CONFLUENCE=true",
                    flush=True,
                )
                continue
            enriched["mr_alignment_count"] = aligned_count
        ready.append(enriched)
    return ready


def _arbitrate_detailed(
    alerts: list[dict], rows: list[dict], settings: dict, open_side_counts: dict | None = None
) -> tuple[list[dict], list[dict]]:
    """Basket-ranked selection for ONE scan cycle, with skip details.

    Candidates (already filtered by the master-entry score/extension
    gate in ``_trade_alerts``) rank per direction by normalized setup
    score (``trader.setup_score``); per direction at most
    MAX_CONCURRENT_SAME_SIDE (default 1) candidates pass, after
    subtracting positions already open in that direction. The trader
    re-runs the same selection against live IBKR counts before ordering.
    """
    return select_basket_candidates(alerts, rows, settings, open_side_counts=open_side_counts)


def _arbitrate(
    alerts: list[dict],
    rows: list[dict],
    settings: dict,
    open_side_counts: dict | None = None,
) -> list[dict]:
    """Selected candidates for one cycle (see ``_arbitrate_detailed``)."""
    selected, _skipped = _arbitrate_detailed(alerts, rows, settings, open_side_counts=open_side_counts)
    return selected


arbitrate_signals = _arbitrate


# Last TREND_DONCHIAN signal close (ns) already emitted per symbol, so a
# 5m breakout still newest next cycle does not re-alert/re-order.
# Persisted to disk (2026-12-22): restarts used to forget this and
# re-alert stale breakouts all day (e.g. 13:06 CT ref 27583 vs market
# ~27796), saved from re-entry only by downstream guards.
_TREND_SIGNAL_SEEN_PATH = Path(__file__).resolve().parent / "trend_signal_seen.json"
# A Donchian cross that completed before this process started is stale
# by definition (it filled/alerted in a previous life, or happened
# during downtime at a price that no longer exists): after a restart,
# only a fresh 5m cross completing after startup may alert/order.
_PROCESS_START_NS = time.time_ns()


def _load_trend_signal_seen(path=None) -> dict[str, int]:
    """Persisted per-symbol last-emitted Donchian close_ns ({} if none)."""
    target = Path(path) if path is not None else _TREND_SIGNAL_SEEN_PATH
    try:
        raw = json.loads(target.read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    seen: dict[str, int] = {}
    for symbol, value in raw.items():
        try:
            seen[str(symbol)] = int(value)
        except (TypeError, ValueError):
            continue
    return seen


def _save_trend_signal_seen(seen: dict[str, int], path=None) -> None:
    target = Path(path) if path is not None else _TREND_SIGNAL_SEEN_PATH
    try:
        target.write_text(json.dumps(seen, sort_keys=True))
    except OSError:
        logging.getLogger("scanner").debug("Trend signal seen save failed", exc_info=True)


_TREND_SIGNAL_SEEN: dict[str, int] = _load_trend_signal_seen()


def _filter_new_trend_alerts(alerts, seen=None, path=None, fresh_after_ns=None) -> list[dict]:
    """Drop already-emitted/stale Donchian alerts; persist the watermark.

    An alert passes only when its 5m cross close_ns is newer than both
    the persisted per-symbol watermark and ``fresh_after_ns`` (process
    start by default, so a restart requires a fresh cross). Dropped
    stale alerts still advance the watermark so they are never
    reconsidered. The watermark is saved before the caller alerts or
    orders, so a crash mid-cycle cannot re-emit the same breakout.
    """
    if seen is None:
        seen = _TREND_SIGNAL_SEEN
    floor = _PROCESS_START_NS if fresh_after_ns is None else int(fresh_after_ns)
    fresh: list[dict] = []
    changed = False
    for alert in alerts or []:
        symbol = str(alert.get("symbol") or "")
        try:
            close_ns = int(alert.get("close_ns"))
        except (TypeError, ValueError):
            continue
        if close_ns <= max(int(seen.get(symbol, 0)), floor):
            if close_ns > int(seen.get(symbol, 0)):
                seen[symbol] = close_ns
                changed = True
            continue
        seen[symbol] = close_ns
        changed = True
        fresh.append(alert)
    if changed:
        _save_trend_signal_seen(seen, path)
    return fresh


def _write_bars_cache(now: datetime) -> None:
    """Cache today's 1m bars so the dashboard can chart without opening IBKR."""
    try:
        if not connection_status().get("connected"):
            return
        from eod_chart import write_bars_cache

        bars = {symbol: fetch_bars(symbol, 1) for symbol in SYMBOLS}
        write_bars_cache(bars, now.date())
    except Exception:
        logging.getLogger("scanner").debug("Intraday bars cache failed", exc_info=True)


def _maybe_eod(settings: dict, now: datetime) -> None:
    """Post the EOD chart once at the NY close (16:05 ET); never twice a day."""
    try:
        from eod_chart import maybe_post_eod

        def bars_provider(for_date, trades=None):
            # Pin bars to the contract the fills executed on when the
            # scanner feed has already rolled past it (rollover buffer):
            # next-quarter bars would float the markers by the calendar
            # spread. Same-contract days keep the live feed bars.
            from eod_chart import bars_from_ibkr_historical, local_symbols_by_root

            hints = local_symbols_by_root(trades or [])
            labels = front_contract_labels()
            label_by_root = {root: label for label, root in SYMBOLS.items()}
            for root, hint in hints.items():
                current = labels.get(label_by_root.get(root, ""))
                if current and current.upper() != str(hint).upper():
                    return bars_from_ibkr_historical(for_date, local_symbols=hints)
            return {symbol: fetch_bars(symbol, 1) for symbol in SYMBOLS}

        result = maybe_post_eod(now=now, settings=settings, bars_provider=bars_provider)
        if result.get("posted"):
            print(f"EOD posted to Discord: {result.get('path')}", flush=True)
    except Exception:
        logging.getLogger("scanner").exception("EOD post failed")


def _publish(rows, alerts, fresh, paper, settings, stamp, flatten_lines, trendlines=None, entries=None) -> None:
    previous = read_state() or {}
    recent = [item for item in (previous.get("recent_alerts") or []) if _listed(item)]
    for alert in fresh:
        if _listed(alert):
            recent.append(_public_alert(alert, stamp))
    active = [_public_alert(alert, stamp) for alert in alerts if _listed(alert)]
    try:
        _trend_adx_min = float(settings.get("TREND_ADX_MIN", 30.0))
    except (TypeError, ValueError):
        _trend_adx_min = 30.0
    _oversold, _overbought = _plain_entry_thresholds(settings)
    _require_3index = _mr_require_3index(settings)
    plain = _plain_rows(
        rows,
        trend_adx_min=_trend_adx_min,
        oversold=_oversold,
        overbought=_overbought,
        require_3index_confluence=_require_3index,
    )
    for row in plain:
        view = (trendlines or {}).get(row["symbol"])
        if view:
            row["trendline"] = view
        entry = (entries or {}).get(row["symbol"])
        if entry:
            row["entry"] = entry
            row["ttf_checklist"] = build_ttf_checklist(
                row.get("rsi"),
                entry,
                oversold=_oversold,
                overbought=_overbought,
                mr_alignment=row.get("mr_alignment") if isinstance(row.get("mr_alignment"), dict) else None,
                require_3index_confluence=_require_3index,
            )
    payload = assemble_state(
        rows=plain,
        recent_alerts=recent[-30:],
        active_alerts=active,
        paper=_merge_fills(paper, previous),
        settings=settings,
        ibkr=connection_status(),
        generated_at=stamp,
        flatten={"time": stamp, "lines": flatten_lines} if flatten_lines else previous.get("flatten"),
        scan_error=None,
        scanner="ok",
    )
    write_state(payload)


def _write_error(name: str) -> None:
    previous = read_state() or {}
    # Never persist yesterday's IBKR P&L through an overnight error:
    # a stale-day snapshot's P&L fields clear to None (unknown) on the
    # Chicago trading day — never carried, never invented as 0.0.
    paper = previous.get("paper") if isinstance(previous.get("paper"), dict) else None
    pnl_fields = ("daily_pnl", "realized_pnl", "unrealized_pnl", "net_liquidation")
    if paper is not None and any(paper.get(field) is not None for field in pnl_fields):
        from zoneinfo import ZoneInfo

        ct = ZoneInfo("America/Chicago")
        ref = paper.get("daily_pnl_date") or str(previous.get("timestamp") or "")[:10]
        try:
            stale = str(ref)[:10] != datetime.now(ct).date().isoformat()
        except Exception:
            stale = False
        if stale:
            paper = dict(paper)
            for field in pnl_fields:
                paper[field] = None
            previous["paper"] = paper
    settings = load_settings()
    previous["timestamp"] = datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S ET")
    previous["scan_error"] = name
    previous["settings"] = settings
    previous["auto_trade"] = bool(settings.get("ENABLE_AUTO_TRADE"))
    previous["scanner"] = "error"
    write_state(previous)


def _cycle(book: MasterBook, trader: PaperTrader) -> int:
    settings = load_settings()
    now = datetime.now(ET)
    stamp = now.strftime("%Y-%m-%d %H:%M:%S ET")
    flatten_lines: list[str] = []
    if consume_flatten():
        try:
            flatten_lines = trader.emergency_flatten()
        except Exception:
            logging.getLogger("scanner").exception("Flatten failed")
            flatten_lines = ["flatten not sent: paper gateway error"]
        for line in flatten_lines:
            print(line, flush=True)

    # Read positions while a flatten socket is still up, then drop it if
    # auto-trade is off so the paper gateway is not held open.
    pre_paper = trader.snapshot()
    if not settings.get("ENABLE_AUTO_TRADE"):
        trader.shutdown()
    rows, alerts = scan(settings=settings)
    macd_alerts = scan_macd_curl(settings=settings)
    trend_alerts, trendlines = scan_trendline(settings=settings)
    print(format_status_table(rows), flush=True)
    master_alerts = advance_book(book, rows, alerts, macd_alerts, trend_alerts, settings, now)
    for alert in master_alerts:
        send_alert(alert)
    entries = entry_views(book)
    for symbol, view in entries.items():
        if view["state"] != "IDLE":
            print(f"{symbol} {view['label']}", flush=True)

    # Forward shadow ledger (2026-12-23): log MR signals at every
    # 3-index alignment level and resolve hypothetical brackets.
    # Log-only — never orders, never gates the live path below; a
    # shadow failure must not break scanning/trading.
    try:
        shadow_bars = {}
        for shadow_symbol in shadow_ledger.open_symbols():
            frame = fetch_bars(shadow_symbol, 1)
            if frame is not None and not frame.empty:
                shadow_bars[shadow_symbol] = [
                    {"time": row.date, "high": row.high,
                     "low": row.low, "close": row.close}
                    for row in frame.itertuples()
                ]
        for shadow_line in shadow_ledger.observe(
                alerts, entries, rows, settings, now,
                bars_by_symbol=shadow_bars):
            print(shadow_line, flush=True)
    except Exception:
        logging.getLogger("scanner").warning(
            "Shadow ledger failed", exc_info=True)

    qualifying = _trade_alerts(alerts, entries, settings)
    # Strategy-mode routing: trend legs (T3 Donchian) join the shared
    # basket pool when the mode allows; mr_only never generates them.
    strategy_mode = normalize_strategy_mode(settings.get("STRATEGY_MODE"))
    trend_live_alerts: list[dict] = []
    if strategy_mode in ("trend_only", "both"):
        try:
            # ACTIVE_SYMBOLS gate + per-symbol TREND_ADX_MIN overrides:
            # inactive symbols skip the detector entirely; active ones
            # use their SYMBOL_OVERRIDES row when present.
            trend_frames = {
                symbol: fetch_bars(symbol, 1)
                for symbol in SYMBOLS
                if symbol_is_active(settings, symbol)
            }
            adx_min_by_symbol = {
                symbol: float(symbol_override_for(settings, symbol)["TREND_ADX_MIN"])
                for symbol in trend_frames
                if "TREND_ADX_MIN" in symbol_override_for(settings, symbol)
            }
            for trend_alert in _filter_new_trend_alerts(
                donchian_alerts(
                    trend_frames,
                    adx_min=float(settings.get("TREND_ADX_MIN", 30.0)),
                    adx_min_by_symbol=adx_min_by_symbol or None,
                )
            ):
                trend_live_alerts.append(trend_alert)
                send_alert(trend_alert)
        except Exception:
            logging.getLogger("scanner").warning("Trend Donchian scan failed", exc_info=True)
    candidates = filter_alerts_by_mode(list(qualifying) + trend_live_alerts, strategy_mode)
    # Active-symbol gate (trader.process re-checks as defense in depth).
    candidates = filter_alerts_by_active_symbols(candidates, settings)
    # Open-position side counts from the pre-scan snapshot so the basket
    # cap is visible before ordering; trader.process re-counts live
    # IBKR positions authoritatively and enforces the same cap.
    open_side_counts = {"LONG": 0, "SHORT": 0}
    for position in pre_paper.get("positions") or []:
        if not isinstance(position, dict):
            continue
        try:
            qty_value = float(position.get("qty"))
        except (TypeError, ValueError):
            continue
        if qty_value > 0:
            open_side_counts["LONG"] += 1
        elif qty_value < 0:
            open_side_counts["SHORT"] += 1
    ranked, basket_skipped = _arbitrate_detailed(
        candidates, rows, settings, open_side_counts=open_side_counts
    )
    for skip in basket_skipped:
        print(
            f"SKIP_BASKET_RANK {skip['symbol']} {skip['direction']} "
            f"score={format_setup_score(skip['score'])} vs {skip['winner_symbol']} "
            f"score={format_setup_score(skip['winner_score'])} "
            f"(same-side cap {skip['cap']}, open {skip['direction']}={skip['open_count']})",
            flush=True,
        )
    if basket_skipped:
        kept = ", ".join(
            f"{alert.get('symbol')} ({alert.get('direction')})" for alert in ranked
        ) or "none"
        print(
            f"Basket arbitrator: {len(candidates)} qualifying -> {len(ranked)} selected "
            f"(same-side cap {settings.get('MAX_CONCURRENT_SAME_SIDE', 1)}; "
            f"max concurrent {settings.get('MAX_CONCURRENT_POSITIONS', 3)}): {kept}",
            flush=True,
        )
    # Seed the trader's live 1m 50-EMA hints from this cycle's scan rows
    # so TP2 tracking updates even for open positions with no fresh alert.
    try:
        trader._ema50_hints = {
            row["symbol"]: float(row["ema50_1m"])
            for row in rows
            if isinstance(row, dict)
            and row.get("symbol")
            and row.get("ema50_1m") is not None
        }
    except Exception:
        logging.getLogger("scanner").debug("EMA50 hint seeding failed", exc_info=True)
    # Seed live 1m price hints from the scan rows so the trader's hard
    # initial-stop watchdog can flatten open positions on symbols with
    # no fresh alert this cycle (process() also reads reqTickers).
    try:
        trader._price_hints = {
            row["symbol"]: float(row["close"][1])
            for row in rows
            if isinstance(row, dict)
            and row.get("symbol")
            and isinstance(row.get("close"), dict)
            and row["close"].get(1) is not None
        }
    except Exception:
        logging.getLogger("scanner").debug("Price hint seeding failed", exc_info=True)
    # Seed the trader's 5m EMA-slope hints from this cycle's scan rows so
    # the SKIP_EMA_SLOPE guard sees completed-bar EMA20/slope/ATR14 even
    # on symbols whose fresh alert does not carry them.
    try:
        trader._trend5_hints = {
            row["symbol"]: {
                "ema20": float(row["ema20_5m"]),
                "slope": float(row["ema20_slope_5m"]),
                "atr14": float(row["atr14_5m"]),
            }
            for row in rows
            if isinstance(row, dict)
            and row.get("symbol")
            and row.get("ema20_5m") is not None
            and row.get("ema20_slope_5m") is not None
            and row.get("atr14_5m") is not None
        }
    except Exception:
        logging.getLogger("scanner").debug("Trend5 hint seeding failed", exc_info=True)
    # Seed the trader's 15m ADX hints from this cycle's scan rows so the
    # SKIP_ADX_REGIME chop gate sees the last completed 15m ADX(14) even
    # on symbols whose fresh alert does not carry it.
    try:
        trader._adx15_hints = {
            row["symbol"]: float(row["adx15"])
            for row in rows
            if isinstance(row, dict)
            and row.get("symbol")
            and row.get("adx15") is not None
        }
    except Exception:
        logging.getLogger("scanner").debug("ADX15 hint seeding failed", exc_info=True)
    # Seed the trader's 15m ATR% hints from this cycle's scan rows so the
    # SKIP_LOW_ATR_REGIME volatility floor sees the last completed 15m
    # ATR(14) percent even on symbols whose fresh alert does not carry it.
    try:
        trader._atr15_pct_hints = {
            row["symbol"]: float(row["atr15_pct"])
            for row in rows
            if isinstance(row, dict)
            and row.get("symbol")
            and row.get("atr15_pct") is not None
        }
    except Exception:
        logging.getLogger("scanner").debug("ATR15 hint seeding failed", exc_info=True)
    # Seed the trader's latest-1m-bar timestamps from this cycle's scan
    # rows so the SKIP_STALE_DATA guard sees each symbol's newest bar
    # even on symbols whose fresh alert does not carry it.
    try:
        trader._bar_time_hints = {
            row["symbol"]: row["bar"][1]
            for row in rows
            if isinstance(row, dict)
            and row.get("symbol")
            and isinstance(row.get("bar"), dict)
            and row["bar"].get(1) is not None
        }
    except Exception:
        logging.getLogger("scanner").debug("Bar-time hint seeding failed", exc_info=True)
    # Archive live gate state (ADX15/ATR15%/basket rank) per minute
    # so a future random-entry baseline can draw only from
    # gate-passing bars (2026-12-24 round 8). Log-only, best-effort:
    # a failure must never break scanning/trading.
    try:
        rows_by_symbol = {row["symbol"]: row for row in rows
                          if isinstance(row, dict) and row.get("symbol")}
        basket = [
            {"rank": rank, "symbol": alert.get("symbol"),
             "direction": alert.get("direction"),
             "score": setup_score(alert, rows_by_symbol.get(alert.get("symbol")), settings)["score"],
             "selected": True}
            for rank, alert in enumerate(ranked, start=1)
        ] + [
            {"rank": None, "symbol": skip["symbol"],
             "direction": skip["direction"], "score": skip["score"],
             "selected": False}
            for skip in basket_skipped
        ]
        record_gate_state(rows, basket=basket, now=now)
    except Exception:
        logging.getLogger("scanner").warning("Gate-state archive failed", exc_info=True)
    actions = trader.process(ranked, settings=settings)
    for line in actions:
        print(line, flush=True)
    if settings.get("ENABLE_AUTO_TRADE"):
        paper = trader.snapshot()
    else:
        print("Auto-trade OFF (ENABLE_AUTO_TRADE = False). Paper orders are not sent.", flush=True)
        paper = dict(pre_paper)
        paper["connected"] = False
        paper["account"] = None
        paper["status"] = flatten_lines[-1] if flatten_lines else "auto-trade off"
        paper["fills"] = trader.snapshot()["fills"]

    published_alerts = list(master_alerts) + trend_live_alerts
    _publish(
        rows,
        published_alerts,
        published_alerts,
        paper,
        settings,
        stamp,
        flatten_lines,
        trendlines,
        entries,
    )
    _write_bars_cache(now)
    _maybe_eod(settings, now)
    has_rsi = any(value is not None for row in rows for value in row["rsi"].values())
    return 0 if has_rsi else 1


def run_once() -> int:
    try:
        return _cycle(MasterBook(), PaperTrader())
    except Exception as exc:
        logging.getLogger("scanner").exception("Scan failed")
        _write_error(type(exc).__name__)
        return 1


def run_forever():
    book = MasterBook()
    trader = PaperTrader()
    try:
        while True:
            try:
                _cycle(book, trader)
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                logging.getLogger("scanner").exception("Scan failed")
                _write_error(type(exc).__name__)
            wait(SCAN_INTERVAL_SECONDS)
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    finally:
        trader.shutdown()
        shutdown()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HA-RSI triple timeframe scanner")
    parser.add_argument("--once", action="store_true", help="Scan once, print the table, and exit")
    args = parser.parse_args(argv)
    configure_logging()
    ensure_event_loop()
    settings = load_settings()
    banner(settings)
    if args.once:
        try:
            return run_once()
        finally:
            shutdown()
    run_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
