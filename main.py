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
import logging
import sys
from datetime import datetime

from alerts import send_alert
from config import IB_DATA_PORT, IB_HOST, IB_PAPER_PORT, SCAN_INTERVAL_SECONDS, SYMBOLS
from data_fetcher import ET, connection_status, shutdown, wait
from ib_loop import ensure_event_loop
from macd_curl import scan_macd_curl
from master_entry import MasterBook, advance_book, entry_views
from settings_store import assemble_state, consume_flatten, load_settings, read_state, write_state
from signals import format_bar_time, format_status_table, scan
from trader import PaperTrader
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
        f"HA-RSI scanner | SPY QQQ IWM on CME ES NQ M2K | one master entry on TTF confluence | "
        f"data {IB_HOST}:{IB_DATA_PORT} | paper {IB_HOST}:{IB_PAPER_PORT} | "
        f"auto-trade {mode} | settings reload each cycle",
        flush=True,
    )


def _plain_rows(rows: list[dict]) -> list[dict]:
    plain = []
    for row in rows:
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
    updated = dict(paper)
    updated["fills"] = merged[-40:]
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


def _publish(rows, alerts, fresh, paper, settings, stamp, flatten_lines, trendlines=None, entries=None) -> None:
    previous = read_state() or {}
    recent = [item for item in (previous.get("recent_alerts") or []) if _listed(item)]
    for alert in fresh:
        if _listed(alert):
            recent.append(_public_alert(alert, stamp))
    active = [_public_alert(alert, stamp) for alert in alerts if _listed(alert)]
    plain = _plain_rows(rows)
    for row in plain:
        view = (trendlines or {}).get(row["symbol"])
        if view:
            row["trendline"] = view
        entry = (entries or {}).get(row["symbol"])
        if entry:
            row["entry"] = entry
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
    for symbol, view in entry_views(book).items():
        if view["state"] != "IDLE":
            print(f"{symbol} {view['label']}", flush=True)

    actions = trader.process(_ttf_alerts(alerts), settings=settings)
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

    _publish(
        rows,
        master_alerts,
        master_alerts,
        paper,
        settings,
        stamp,
        flatten_lines,
        trendlines,
        entry_views(book),
    )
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
