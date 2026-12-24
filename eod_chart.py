"""End-of-day chart and Discord recap for the HA-RSI paper session.

Generates a dark-mode PNG (``reports/eod_YYYY-MM-DD.png``) with one
candlestick panel per CME micro future (MES, MNQ, M2K) plotted as
2-minute candles over 08:30-15:15 CT. Trades are marked with small
numbered entry triangles (``#1``, ``#2``, ...) dotted-linked to small
exit dots (TP1/TP2/R/SL) — no floating text boxes over the candles —
and every trade is listed in a Trade Ledger table at the bottom of
the PNG. Symbols with no trades get a slim sparkline panel so traded
symbols get taller panels. A summary header shows total trades, win
rate, and net P&L. The chart plus a text recap can be
posted to Discord through a webhook at the New York close
(15:05 America/Chicago / 16:05 America/New_York), once per trading day.

CLI::

    ./venv/bin/python eod_chart.py --date 2026-12-14 --post-discord
    ./venv/bin/python eod_chart.py                 # chart only, no post

Trades come from the structured journal the trader writes
(``trade_journal.json``) merged with every fill from a dedicated
read-only IBKR connection (clientId 99 on ``IB_HOST:IB_DATA_PORT``):
``reqExecutions(ExecutionFilter())`` reconstruction supplies fills
the journal missed (bot restart, lost journal, afternoon legs),
while anchored ``reqHistoricalData`` supplies bars when the scanner
feed/cache miss the requested session, plus ``reqPnL`` daily P&L
when the requested date is today. All bar and fill timestamps are
converted to America/Chicago before date filtering and plotting, so
afternoon trades stay on their CT trading date. Every public helper
also accepts plain lists of trade dicts so reports can rebuild in
tests without a broker.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from bisect import bisect_left
from datetime import date as date_cls
from datetime import datetime, time as dt_time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

from config import (
    CME_EXCHANGE,
    DISCORD_WEBHOOK,
    FUTURE_MULTIPLIER,
    FUTURE_TICK,
    IB_DATA_PORT,
    IB_EOD_CLIENT_ID,
    IB_HOST,
    SYMBOLS,
    TRADE_SYMBOLS,
)
from settings_store import ET, ROOT, load_settings, read_json, write_json

log = logging.getLogger("scanner.eod")

CT = ZoneInfo("America/Chicago")
REPORTS_DIR = ROOT / "reports"
EOD_STATE_PATH = ROOT / "eod_state.json"
TRADE_JOURNAL_PATH = ROOT / "trade_journal.json"
BARS_CACHE_PATH = ROOT / "intraday_bars.json"
EOD_POST_TIME_ET = dt_time(16, 5)
EOD_POST_TIME_CT = dt_time(15, 5)
NEW_YORK_CLOSE_ET = EOD_POST_TIME_ET
_ROOT_TO_LABEL = {root: label for label, root in SYMBOLS.items()}
_YF_TICKERS = {"MES": "ES=F", "MNQ": "NQ=F", "M2K": "RTY=F"}

EXIT_COLORS = {
    "TP1": "#00e676",
    "TP2": "#00b248",
    "STOP": "#ff3b5c",
    "RUNNER": "#ffb020",
    "TRAIL": "#ffb020",
    "FLATTEN": "#8b96ab",
}


def _to_et(moment: datetime) -> datetime:
    return moment.astimezone(ET) if moment.tzinfo else moment.replace(tzinfo=ET)


def _to_ct(moment: datetime) -> datetime:
    """Canonical trading-zone wall time (America/Chicago).

    Aware stamps convert to CT; naive stamps are exchange-local wall
    times (CME bars/fills) and are labeled CT instead of being shifted.
    Journal stamps written by ``trader._as_wall`` are aware ET ISO
    strings, so they convert to the correct CT instant unchanged.
    """
    return moment.astimezone(CT) if moment.tzinfo else moment.replace(tzinfo=CT)


def _parse_dt(value) -> datetime | None:
    """Parse any bar/fill timestamp to an aware America/Chicago datetime.

    Filtering by ``--date`` and plotting both use this CT value, so an
    afternoon fill at 12:30 CT (17:30 UTC) stays on its CT trading date
    instead of rolling into the next UTC/ET date.
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        return _to_ct(value)
    if isinstance(value, date_cls):
        return datetime(value.year, value.month, value.day, tzinfo=CT)
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value), tz=CT)
    text = str(value).strip()
    if not text:
        return None
    # Suffixes such as "2026-12-14 19:49:37 ET" (runtime fill stamps).
    zone = None
    upper = text.upper()
    for suffix, named in ((" ET", ET), (" CT", CT), (" UTC", ZoneInfo("UTC"))):
        if upper.endswith(suffix):
            zone = named
            text = text[: -len(suffix)].strip()
            break
    parsed = None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        for fmt in ("%Y%m%d %H:%M:%S", "%Y%m%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
            try:
                parsed = datetime.strptime(text, fmt)
                break
            except ValueError:
                continue
    if parsed is None:
        return None
    if parsed.tzinfo is None and zone is not None:
        parsed = parsed.replace(tzinfo=zone)
    return _to_ct(parsed)


def _parse_date(value) -> date_cls:
    if value is None:
        return datetime.now(CT).date()
    if isinstance(value, datetime):
        return _to_ct(value).date()
    if isinstance(value, date_cls):
        return value
    text = str(value).strip()[:10]
    return date_cls.fromisoformat(text)


def _date_text(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, dict):
        value = value.get("last_sent_date") or value.get("date")
        if value is None:
            return None
    if isinstance(value, datetime):
        return _to_et(value).date().isoformat()
    if isinstance(value, date_cls):
        return value.isoformat()
    text = str(value).strip()
    if not text:
        return None
    parsed = _parse_dt(text)
    return parsed.date().isoformat() if parsed else text[:10]


def normalize_symbol(value) -> tuple[str, str]:
    """(equity label, CME root) for SPY/MES-style values in either spelling."""
    text = str(value or "").strip().upper()
    if text in SYMBOLS:
        return text, SYMBOLS[text]
    if text in _ROOT_TO_LABEL:
        return _ROOT_TO_LABEL[text], text
    for root, label in _ROOT_TO_LABEL.items():
        if text.startswith(root):
            return label, root
    return text, ""


def _float_or_none(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number


def _first_value(mapping: dict, *keys: str):
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _exit_pnl(trade: dict, exit_row: dict, entry_price, is_long: bool) -> float:
    provided = _float_or_none(exit_row.get("pnl"))
    if provided is not None:
        return round(provided, 2)
    price = _float_or_none(_first_value(exit_row, "price", "exit_price"))
    qty = _float_or_none(_first_value(exit_row, "qty", "quantity")) or 0
    if price is None or entry_price is None:
        return 0.0
    root = normalize_symbol(trade.get("symbol"))[1]
    multiplier = float(FUTURE_MULTIPLIER.get(root, 1.0))
    direction = 1.0 if is_long else -1.0
    return round(direction * (price - float(entry_price)) * float(qty) * multiplier, 2)


def normalize_trades(trades) -> list[dict]:
    """Canonical trade dicts: label/root, LONG side, CT times, computed P&L."""
    normalized: list[dict] = []
    for raw in trades or []:
        if not isinstance(raw, dict):
            continue
        label, root = normalize_symbol(_first_value(raw, "symbol", "label", "root"))
        entry_price = _float_or_none(_first_value(raw, "entry_price", "entry", "price"))
        if entry_price is None:
            continue
        side_text = str(_first_value(raw, "side", "direction") or "").upper()
        is_long = side_text not in ("SELL", "SHORT")
        exits: list[dict] = []
        for item in raw.get("exits") or []:
            if not isinstance(item, dict):
                continue
            exits.append(
                {
                    "type": str(_first_value(item, "type", "kind") or "EXIT").upper(),
                    "time": _parse_dt(_first_value(item, "time", "exit_time", "closed_at")),
                    "price": _float_or_none(_first_value(item, "price", "exit_price")),
                    "qty": int(_float_or_none(_first_value(item, "qty", "quantity")) or 0),
                    "pnl": _exit_pnl(raw, item, entry_price, is_long),
                }
            )
        exited_qty = sum(item["qty"] for item in exits)
        quantity = int(
            _float_or_none(_first_value(raw, "quantity", "qty", "contracts")) or exited_qty or 1
        )
        status_text = str(raw.get("status") or "").upper()
        closed = status_text == "CLOSED" or (quantity > 0 and exited_qty >= quantity)
        if exits:
            pnl = round(sum(item["pnl"] for item in exits), 2)
        else:
            pnl = round(_float_or_none(raw.get("pnl")) or 0.0, 2)
        # Journal pnl is GROSS. Net subtracts commissions: journal
        # commission field when present, else $0.62/contract/side on
        # entry + exit qty (Dec 22: -$748.50 gross, -$752.16 IBKR net;
        # gross alone would miss the $750 kill flag).
        commission = _float_or_none(
            _first_value(raw, "commission", "commissions", "commission_usd"))
        if commission is None:
            commission = COMMISSION_PER_CONTRACT_SIDE * (
                (quantity or exited_qty) + (exited_qty or quantity))
        commission = round(abs(commission), 2)
        net_pnl = round(pnl - commission, 2)
        normalized.append(
            {
                "symbol": label,
                "root": root,
                "side": "BUY" if is_long else "SELL",
                "direction": "LONG" if is_long else "SHORT",
                "entry_time": _parse_dt(_first_value(raw, "entry_time", "time", "opened_at")),
                "entry_price": float(entry_price),
                "tp1": _float_or_none(_first_value(raw, "tp1", "tp1_price")),
                "tp2": _float_or_none(_first_value(raw, "tp2", "tp2_price")),
                "stop": _float_or_none(_first_value(raw, "stop", "stop_price")),
                "quantity": quantity,
                "exits": exits,
                "pnl": pnl,
                "gross_pnl": pnl,
                "commission_usd": commission,
                "net_pnl": net_pnl,
                "status": "CLOSED" if closed else "OPEN",
                "closed": closed,
                "local_symbol": raw.get("local_symbol"),
                # Leg tag from the journal (MR / TREND_DONCHIAN); IBKR
                # reconstruction has no tag -> UNKNOWN, never guessed.
                "strategy": str(
                    _first_value(raw, "strategy", "strategy_tag", "leg")
                    or "UNKNOWN"
                ).strip().upper(),
            }
        )
    return normalized


LEG_LABELS = {"MR": "MR (TTF)", "TREND_DONCHIAN": "Donchian",
              "UNKNOWN": "Untagged"}
# Journal-net approximation of the $750 daily-loss kill for reporting:
# the live kill trips on IBKR daily PnL (incl. commissions/unrealized),
# so a journal net at/past -$750 flags the day; near-misses can differ.
DAILY_LOSS_KILL_USD = 750.0
COMMISSION_PER_CONTRACT_SIDE = 0.62  # shadow/backtest cost model


def summarize_trades(trades, for_date=None) -> dict:
    """Win rate / net P&L / best and worst symbol over closed trades.

    ``total_trades`` counts every trade entered on the date (the same
    basis as the per-panel chart titles and the per-symbol recap lines,
    so the banner and panels always agree); ``closed_trades`` counts the
    fully exited trades the win rate and net P&L are computed over.
    """
    rows = normalize_trades(trades)
    if for_date is not None:
        wanted = _parse_date(for_date)
        rows = [
            row for row in rows
            if row["entry_time"] is not None and row["entry_time"].date() == wanted
        ]
    closed = [row for row in rows if row["closed"]]
    wins = sum(1 for row in closed if row["net_pnl"] > 0)
    losses = sum(1 for row in closed if row["net_pnl"] < 0)
    per_symbol: dict[str, dict] = {}
    for label in TRADE_SYMBOLS:
        entered = [row for row in rows if row["symbol"] == label]
        if not entered:
            continue
        subset = [row for row in entered if row["closed"]]
        subset_wins = sum(1 for row in subset if row["net_pnl"] > 0)
        net = round(sum(row["net_pnl"] for row in subset), 2)
        per_symbol[label] = {
            "symbol": label,
            "root": SYMBOLS.get(label, ""),
            "trades": len(entered),
            "closed_trades": len(subset),
            "wins": subset_wins,
            "losses": sum(1 for row in subset if row["net_pnl"] < 0),
            "win_rate": round(subset_wins * 100.0 / len(subset), 2) if subset else 0.0,
            "net_pnl": net,
        }
    # Leg-separated reporting (2026-12-24 audit): STRATEGY_MODE=both is
    # a labeled experiment, so MR and Donchian P&L/trades are always
    # reported apart, and a kill-switch day is flagged — a Donchian
    # loss tripping the $750 kill blocks MR for the rest of the day
    # and skews the MR sample if the legs are pooled.
    per_leg: dict[str, dict] = {}
    for leg in ("MR", "TREND_DONCHIAN", "UNKNOWN"):
        entered = [row for row in rows if row.get("strategy") == leg]
        if not entered:
            continue
        subset = [row for row in entered if row["closed"]]
        subset_wins = sum(1 for row in subset if row["net_pnl"] > 0)
        gross_win = sum(row["net_pnl"] for row in subset if row["net_pnl"] > 0)
        gross_loss = -sum(row["net_pnl"] for row in subset if row["net_pnl"] < 0)
        per_leg[leg] = {
            "leg": leg,
            "label": LEG_LABELS[leg],
            "trades": len(entered),
            "closed_trades": len(subset),
            "wins": subset_wins,
            "losses": sum(1 for row in subset if row["net_pnl"] < 0),
            "win_rate": round(subset_wins * 100.0 / len(subset), 2) if subset else 0.0,
            "net_pnl": round(sum(row["net_pnl"] for row in subset), 2),
            "gross_pnl": round(sum(row["gross_pnl"] for row in subset), 2),
            "profit_factor": (round(gross_win / gross_loss, 4)
                              if gross_loss > 0 else None),
        }
    net_pnl = round(sum(row["net_pnl"] for row in closed), 2)
    kill_switch_day = bool(closed) and net_pnl <= -DAILY_LOSS_KILL_USD
    ranked = sorted(
        (row for row in per_symbol.values() if row["closed_trades"] > 0),
        key=lambda row: row["net_pnl"],
        reverse=True,
    )
    best = ranked[0] if ranked else None
    worst = ranked[-1] if ranked else None
    return {
        "date": _parse_date(for_date).isoformat() if for_date is not None else None,
        "total_trades": len(rows),
        "closed_trades": len(closed),
        "trades_entered": len(rows),
        "open_trades": len(rows) - len(closed),
        "wins": wins,
        "losses": losses,
        "win_rate": round(wins * 100.0 / len(closed), 2) if closed else 0.0,
        "net_pnl": net_pnl,
        "gross_pnl": round(sum(row["gross_pnl"] for row in closed), 2),
        "best_symbol": best["symbol"] if best else None,
        "best_root": best["root"] if best else None,
        "best_net_pnl": best["net_pnl"] if best else None,
        "worst_symbol": worst["symbol"] if worst else None,
        "worst_root": worst["root"] if worst else None,
        "worst_net_pnl": worst["net_pnl"] if worst else None,
        "per_symbol": per_symbol,
        "per_leg": per_leg,
        "kill_switch_day": kill_switch_day,
        "daily_loss_kill_usd": DAILY_LOSS_KILL_USD,
    }


summarize = summarize_trades
compute_summary = summarize_trades
trade_statistics = summarize_trades


def load_trades(path: Path | None = None) -> list[dict]:
    """Read the trader journal (list, or ``{"trades": [...]}``) normalized."""
    target = Path(path) if path is not None else TRADE_JOURNAL_PATH
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return []
    if isinstance(raw, dict):
        raw = raw.get("trades") or []
    return normalize_trades(raw if isinstance(raw, list) else [])


def trades_for_date(for_date, trades=None, path: Path | None = None) -> list[dict]:
    rows = normalize_trades(trades) if trades is not None else load_trades(path)
    wanted = _parse_date(for_date)
    return [
        row for row in rows
        if row["entry_time"] is not None and row["entry_time"].date() == wanted
    ]


def local_symbols_by_root(trades) -> dict[str, str]:
    """CME root -> the ``localSymbol`` its fills executed on (most common).

    Journal rows carry ``local_symbol`` (e.g. ``MESZ6``) and IBKR
    reconstruction carries the fill contract's ``localSymbol``; the EOD
    bar download pins this exact contract so markers cannot drift onto
    the next quarter's bars (Mar H7) after a rollover.
    """
    counts: dict[str, dict[str, int]] = {}
    for row in normalize_trades(trades or []):
        root = row.get("root") or ""
        local = str(row.get("local_symbol") or "").strip().upper()
        if root and local:
            bucket = counts.setdefault(root, {})
            bucket[local] = bucket.get(local, 0) + 1
    return {
        root: max(bucket.items(), key=lambda item: item[1])[0]
        for root, bucket in counts.items()
        if bucket
    }


def contract_for_local_symbol(ib, root: str, local_symbol: str):
    """Exact-contract resolver for EOD bars (see data_fetcher)."""
    from data_fetcher import contract_for_local_symbol as _resolve_exact

    return _resolve_exact(ib, root, local_symbol, CME_EXCHANGE)


# --- IBKR executions fallback (journal empty after a restart) ---

EOD_IB_CLIENT_ID = IB_EOD_CLIENT_ID


def _connect_eod_ib(client_id: int = EOD_IB_CLIENT_ID, timeout: float = 15):
    """Dedicated read-only IBKR connection for EOD downloads (clientId 99)."""
    from ib_insync import IB

    ib = IB()
    ib.RequestTimeout = 30
    ib.connect(IB_HOST, IB_DATA_PORT, clientId=int(client_id), timeout=timeout, readonly=True)
    return ib


def _disconnect_quietly(ib) -> None:
    try:
        if ib is not None and ib.isConnected():
            ib.disconnect()
    except Exception:
        log.debug("EOD IBKR disconnect failed", exc_info=True)


def _fill_parts(fill) -> dict | None:
    """One execution as plain fields, from an ib_insync Fill or a dict."""
    if isinstance(fill, dict):
        contract = fill.get("contract") if isinstance(fill.get("contract"), dict) else fill
        execution = fill.get("execution") if isinstance(fill.get("execution"), dict) else fill
        symbol = _first_value(contract, "symbol", "root", "localSymbol")
        moment = _parse_dt(_first_value(execution, "time", "timestamp", "date"))
        price = _float_or_none(_first_value(execution, "price", "avgPrice", "avg_price"))
        shares = _float_or_none(_first_value(execution, "shares", "quantity", "qty"))
        side = str(_first_value(execution, "side", "action") or "").upper()
        local_symbol = _first_value(contract, "localSymbol", "local_symbol")
    else:
        contract = getattr(fill, "contract", None)
        execution = getattr(fill, "execution", fill)
        symbol = getattr(contract, "symbol", None)
        local_symbol = getattr(contract, "localSymbol", None)
        moment = _parse_dt(getattr(execution, "time", None))
        # Execution.price is this fill's own price; avgPrice is the
        # order's cumulative average and is wrong for partial fills.
        price = _float_or_none(getattr(execution, "price", None) or getattr(execution, "avgPrice", None))
        shares = _float_or_none(getattr(execution, "shares", None))
        side = str(getattr(execution, "side", "") or "").upper()
    if moment is None or price is None or shares is None or not shares:
        return None
    label, root = normalize_symbol(symbol)
    if root not in FUTURE_MULTIPLIER:
        return None
    return {
        "symbol": label,
        "root": root,
        "time": moment,
        "price": float(price),
        "signed_qty": float(shares) if side in ("BOT", "BUY", "B") else -float(shares),
        "local_symbol": local_symbol,
    }


def executions_to_trades(executions, for_date=None) -> list[dict]:
    """Rebuild round-trip trades from raw fills, per CME root, in time order.

    Opening fills (position building in one direction) are volume-weighted
    into one entry; opposite fills close it as ``EXIT`` rows priced by
    ``FUTURE_MULTIPLIER``. A fill larger than the open position closes the
    trade and opens the remainder in the other direction. Output dicts use
    the journal shape, so ``normalize_trades`` accepts them unchanged.
    """
    wanted = _parse_date(for_date) if for_date is not None else None
    fills = []
    for fill in executions or []:
        parts = _fill_parts(fill)
        if parts is None:
            continue
        if wanted is not None and parts["time"].date() != wanted:
            continue
        fills.append(parts)
    fills.sort(key=lambda row: row["time"])

    trades: list[dict] = []
    open_by_root: dict[str, dict] = {}
    for fill in fills:
        root = fill["root"]
        remaining = fill["signed_qty"]
        while remaining:
            trade = open_by_root.get(root)
            if trade is None:
                trade = {
                    "symbol": fill["symbol"],
                    "root": root,
                    "side": "BUY" if remaining > 0 else "SELL",
                    "direction": "LONG" if remaining > 0 else "SHORT",
                    "entry_time": fill["time"].isoformat(),
                    "entry_price": fill["price"],
                    "quantity": int(abs(remaining)),
                    "local_symbol": fill["local_symbol"],
                    "exits": [],
                    "pnl": 0.0,
                    "status": "OPEN",
                }
                open_by_root[root] = trade
                trades.append(trade)
                remaining = 0.0
                continue
            is_long = trade["side"] == "BUY"
            same_direction = (remaining > 0) == is_long
            position_qty = int(trade["quantity"]) - sum(e["qty"] for e in trade["exits"])
            if same_direction:
                new_qty = position_qty + abs(remaining)
                trade["entry_price"] = (
                    trade["entry_price"] * position_qty + fill["price"] * abs(remaining)
                ) / new_qty
                trade["quantity"] = int(new_qty)
                remaining = 0.0
                continue
            closing = min(abs(remaining), float(position_qty))
            direction = 1.0 if is_long else -1.0
            pnl = round(
                direction
                * (fill["price"] - trade["entry_price"])
                * closing
                * float(FUTURE_MULTIPLIER.get(root, 1.0)),
                2,
            )
            trade["exits"].append(
                {
                    "type": "EXIT",
                    "time": fill["time"].isoformat(),
                    "price": fill["price"],
                    "qty": int(closing),
                    "pnl": pnl,
                }
            )
            remaining -= -closing if is_long else closing
            if sum(e["qty"] for e in trade["exits"]) >= int(trade["quantity"]):
                trade["status"] = "CLOSED"
                open_by_root.pop(root, None)
    for trade in trades:
        trade["pnl"] = round(sum(e["pnl"] for e in trade["exits"]), 2)
        if trade["exits"] and sum(e["qty"] for e in trade["exits"]) >= int(trade["quantity"]):
            trade["status"] = "CLOSED"
        _classify_execution_exits(trade)
    return trades


def _classify_execution_exits(trade: dict) -> None:
    """Label reconstructed closing fills TP1/TP2/RUNNER/STOP by sequence.

    Partial closes in order are the scaled TP1 then TP2 legs; the fill
    that flattens the position is RUNNER when it booked a profit and
    STOP when it booked a loss. Journal merges override these labels
    with the trader's recorded kinds for matched fills.
    """
    exits = trade.get("exits") or []
    partials = exits[:-1] if len(exits) > 1 else []
    for index, item in enumerate(partials):
        item["type"] = "TP1" if index == 0 else "TP2"
    if exits:
        last = exits[-1]
        last["type"] = "RUNNER" if float(last.get("pnl") or 0) >= 0 else "STOP"


def _ibkr_daily_pnl(ib, for_date) -> float | None:
    """Account daily P&L from ``reqPnL``; only meaningful for today (ET)."""
    if _parse_date(for_date) != datetime.now(CT).date():
        return None
    total = 0.0
    seen = False
    for account in ib.managedAccounts():
        pnl = ib.reqPnL(account)
        try:
            # dailyPnL starts as NaN until the subscription delivers;
            # poll briefly instead of reporting the placeholder.
            value = None
            for wait in (0.5, 1.0, 2.0):
                ib.sleep(wait)
                candidate = _float_or_none(getattr(pnl, "dailyPnL", None))
                if candidate is not None and candidate == candidate:  # not NaN
                    value = candidate
                    break
            if value is not None:
                total += float(value)
                seen = True
        finally:
            try:
                ib.cancelPnL(account)
            except Exception:
                log.debug("cancelPnL failed for %s", account, exc_info=True)
    return round(total, 2) if seen else None


daily_pnl_from_ib = _ibkr_daily_pnl


def ibkr_trades_and_pnl(for_date, client_id: int = EOD_IB_CLIENT_ID, ib=None):
    """(normalized trades, IBKR daily P&L) from ``reqExecutions``/``reqPnL``.

    One dedicated read-only connection (clientId 99 by default). Any
    failure returns ``([], None)`` so a missing gateway never breaks the
    journal-only report. An injected ``ib`` stays connected (test doubles).
    """
    owned = ib is None
    try:
        if owned:
            ib = _connect_eod_ib(client_id)
        try:
            from ib_insync import ExecutionFilter

            fills = ib.reqExecutions(ExecutionFilter())
        except TypeError:
            fills = ib.reqExecutions()
        raw = executions_to_trades(fills, for_date)
        pnl = None
        try:
            pnl = _ibkr_daily_pnl(ib, for_date)
        except Exception:
            log.warning("IBKR reqPnL failed for EOD fallback", exc_info=True)
        return normalize_trades(raw), pnl
    except Exception:
        log.warning("IBKR executions fallback failed for %s", _parse_date(for_date), exc_info=True)
        return [], None
    finally:
        if owned:
            _disconnect_quietly(ib)


trades_from_ibkr = ibkr_trades_and_pnl


def trades_from_ib(for_date, client_id: int = EOD_IB_CLIENT_ID, ib=None) -> list[dict]:
    trades, _pnl = ibkr_trades_and_pnl(for_date, client_id=client_id, ib=ib)
    return trades


def _same_exit(journal_exit: dict, fill_exit: dict) -> bool:
    if int(journal_exit.get("qty") or 0) != int(fill_exit.get("qty") or 0):
        return False
    if journal_exit.get("price") is None or fill_exit.get("price") is None:
        return False
    if abs(float(journal_exit["price"]) - float(fill_exit["price"])) > 0.26:
        return False
    start, end = journal_exit.get("time"), fill_exit.get("time")
    if start is None or end is None:
        return True
    return abs((end - start).total_seconds()) <= 300


def _find_journal_match(ib_trade: dict, journal: list[dict], used: set[int]) -> int | None:
    best = None
    best_score = None
    for index, row in enumerate(journal):
        if index in used or row["root"] != ib_trade["root"] or row["direction"] != ib_trade["direction"]:
            continue
        if row["entry_time"] is None or ib_trade["entry_time"] is None:
            continue
        seconds = abs((ib_trade["entry_time"] - row["entry_time"]).total_seconds())
        if seconds > 900:
            continue
        score = (seconds, abs(float(ib_trade["entry_price"]) - float(row["entry_price"])))
        if best_score is None or score < best_score:
            best, best_score = index, score
    return best


def merge_trades(journal_trades, ibkr_trades) -> list[dict]:
    """Union journal trades with IBKR-reconstructed trades for one date.

    IBKR fills are ground truth for anything the journal missed (bot
    restart, a leg recorded after the journal save, afternoon fills
    after a midday restart): an IBKR trade matching a journal trade
    (same root/direction, entry within 15 minutes) contributes its
    unmatched exits, while the journal exit keeps its TP1/TP2/STOP/
    RUNNER kind and P&L for matched fills. Unmatched IBKR trades are
    appended whole; unmatched journal trades are kept as recorded.
    """
    journal = normalize_trades(journal_trades)
    reconstructed = normalize_trades(ibkr_trades)
    merged = [dict(row, exits=list(row["exits"])) for row in journal]
    used: set[int] = set()
    for ib_trade in reconstructed:
        index = _find_journal_match(ib_trade, merged[: len(journal)], used)
        if index is None:
            merged.append(ib_trade)
            continue
        used.add(index)
        target = merged[index]
        for fill_exit in ib_trade["exits"]:
            if any(_same_exit(recorded, fill_exit) for recorded in target["exits"]):
                continue
            target["exits"].append(dict(fill_exit))
        target["quantity"] = max(int(target["quantity"]), int(ib_trade["quantity"]))
        if not target.get("tp1"):
            target["tp1"] = ib_trade.get("tp1")
        if not target.get("tp2"):
            target["tp2"] = ib_trade.get("tp2")
        if not target.get("stop"):
            target["stop"] = ib_trade.get("stop")
        target["exits"].sort(key=lambda item: item["time"] or datetime.min.replace(tzinfo=CT))
    for row in merged:
        row["pnl"] = round(sum(item["pnl"] for item in row["exits"]), 2) if row["exits"] else row["pnl"]
        exited = sum(item["qty"] for item in row["exits"])
        row["closed"] = bool(row["exits"]) and exited >= int(row["quantity"])
        row["status"] = "CLOSED" if row["closed"] else "OPEN"
    merged.sort(key=lambda row: row["entry_time"] or datetime.max.replace(tzinfo=CT))
    return merged


def collect_trades(for_date, trades=None, path: Path | None = None, ib_fallback: bool = True):
    """All journal trades for the CT date merged with IBKR executions.

    Returns (trades, ib_daily_pnl). The journal is never trusted alone:
    IBKR fills the journal missed (including afternoon fills after a
    restart) are merged in via ``merge_trades``. When the gateway is
    unreachable the journal trades are returned unchanged.
    """
    journal = trades_for_date(for_date, trades, path) if trades is not None else trades_for_date(for_date, path=path)
    if not ib_fallback:
        return journal, None
    ib_trades, ib_pnl = ibkr_trades_and_pnl(for_date)
    merged = merge_trades(journal, ib_trades)
    if ib_trades:
        log.info(
            "EOD trades for %s: %s journal + %s IBKR fills -> %s merged",
            _parse_date(for_date), len(journal), len(ib_trades), len(merged),
        )
    elif journal:
        log.info(
            "EOD trades for %s: IBKR executions unavailable; using %s journal trades",
            _parse_date(for_date), len(journal),
        )
    return merged, ib_pnl


collect_trades_and_pnl = collect_trades


# --- Bars ---


def normalize_bars(bars) -> list[dict]:
    """List of ``{time (ET), open, high, low, close}`` from a frame or dicts."""
    if bars is None:
        return []
    rows = []
    if hasattr(bars, "columns") and hasattr(bars, "to_dict"):
        try:
            rows = bars.to_dict("records")
            # Scanner frames carry true UTC instants: data_fetcher labels
            # IBKR bar stamps UTC and the gateway stamps are UTC (verified
            # live 2026-12-15: journal fills written in ET line up with
            # bars only when the UTC instant converts to CT, not when the
            # UTC wall time is relabeled CT, which shifted every bar +6h
            # and floated the markers 40-50 MES points below the candles).
            # _parse_dt converts aware stamps to CT, so leave zones intact.
        except Exception:
            rows = []
    elif isinstance(bars, (list, tuple)):
        rows = list(bars)
    normalized = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        moment = _parse_dt(_first_value(row, "time", "date", "timestamp", "t", "datetime"))
        open_ = _float_or_none(_first_value(row, "open", "o"))
        high = _float_or_none(_first_value(row, "high", "h"))
        low = _float_or_none(_first_value(row, "low", "l"))
        close = _float_or_none(_first_value(row, "close", "c"))
        if moment is None or None in (open_, high, low, close):
            continue
        normalized.append(
            {"time": moment, "open": open_, "high": high, "low": low, "close": close}
        )
    normalized.sort(key=lambda row: row["time"])
    return normalized


def filter_bars_for_date(bars, for_date) -> list[dict]:
    wanted = _parse_date(for_date)
    return [row for row in normalize_bars(bars) if row["time"].date() == wanted]


def _bars_by_label(bars_by_symbol, for_date) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {label: [] for label in TRADE_SYMBOLS}
    for key, bars in (bars_by_symbol or {}).items():
        label, _root = normalize_symbol(key)
        if label in grouped:
            grouped[label].extend(filter_bars_for_date(bars, for_date))
    for rows in grouped.values():
        rows.sort(key=lambda row: row["time"])
    return grouped


def bars_from_cache(for_date, path: Path | None = None) -> dict[str, list[dict]]:
    target = Path(path) if path is not None else BARS_CACHE_PATH
    raw = read_json(target) or {}
    grouped = raw.get("bars") if isinstance(raw.get("bars"), dict) else raw
    if not isinstance(grouped, dict):
        return {label: [] for label in TRADE_SYMBOLS}
    return _bars_by_label(grouped, for_date)


def bars_from_yfinance(for_date) -> dict[str, list[dict]]:
    """1-minute ES/NQ/RTY bars for the date. Empty when offline/unavailable."""
    grouped: dict[str, list[dict]] = {label: [] for label in TRADE_SYMBOLS}
    try:
        import yfinance as yf
    except Exception:
        return grouped
    wanted = _parse_date(for_date)
    # Query a padded window; rows are converted to CT and filtered by
    # CT date in normalize_bars/filter_bars_for_date.
    start = datetime(wanted.year, wanted.month, wanted.day, tzinfo=CT) - timedelta(days=1)
    end = start + timedelta(days=3)
    for label in TRADE_SYMBOLS:
        ticker = _YF_TICKERS.get(SYMBOLS.get(label, ""))
        if not ticker:
            continue
        try:
            frame = yf.download(
                ticker,
                start=start.date().isoformat(),
                end=end.date().isoformat(),
                interval="1m",
                progress=False,
                auto_adjust=False,
            )
        except Exception:
            log.warning("yfinance bars failed for %s", ticker, exc_info=True)
            continue
        if frame is None or len(frame) == 0:
            continue
        try:
            frame = frame.copy()
            if hasattr(frame.columns, "nlevels") and frame.columns.nlevels > 1:
                frame.columns = frame.columns.get_level_values(0)
            frame = frame.reset_index().rename(columns={"index": "date", "Datetime": "date", "Date": "date"})
            grouped[label] = filter_bars_for_date(frame, wanted)
        except Exception:
            log.warning("yfinance bar parse failed for %s", ticker, exc_info=True)
    return grouped


def bars_from_ib(for_date, local_symbols: dict[str, str] | None = None) -> dict[str, list[dict]]:
    """1m CME bars through the scanner data feed, else the standalone IBKR
    historical download (the shared feed only holds a rolling window and
    refuses new requests in the HMDS reset window with no cache).

    ``local_symbols`` (root -> exact ``localSymbol`` from the fills) pins
    the download to the executed contract: when the scanner feed has
    already rolled to the next quarter (e.g. MESH7 bars after the Dec 14
    rollover buffer fired) its bars would sit a calendar spread away
    from the MESZ6 fills, so the pinned historical download is used.
    """
    grouped: dict[str, list[dict]] = {label: [] for label in TRADE_SYMBOLS}
    hints = dict(local_symbols or {})
    try:
        from data_fetcher import connection_status, fetch_bars, front_contract_labels

        connected = bool(connection_status().get("connected"))
    except Exception:
        connected = False
        front_contract_labels = None  # type: ignore[assignment]
    if connected and hints and front_contract_labels is not None:
        try:
            scanner_labels = front_contract_labels()
        except Exception:
            scanner_labels = {}
        root_by_label = {root: label for label, root in SYMBOLS.items()}
        for root, hint in hints.items():
            label = root_by_label.get(root)
            current = scanner_labels.get(label) if label else None
            if label and current and current.upper() != str(hint).upper():
                log.info(
                    "EOD bars pinned to fill contract %s (%s); scanner feed is on %s",
                    root, hint, current,
                )
                return bars_from_ibkr_historical(for_date, local_symbols=hints)
    if connected:
        for label in TRADE_SYMBOLS:
            try:
                grouped[label] = filter_bars_for_date(fetch_bars(label, 1), for_date)
            except Exception:
                log.warning("IB bars failed for %s", label, exc_info=True)
        if _any_bars(grouped):
            return grouped
    return bars_from_ibkr_historical(for_date, local_symbols=hints or None)


def _bar_row(bar) -> dict | None:
    if isinstance(bar, dict):
        return bar
    try:
        return {
            "date": getattr(bar, "date"),
            "open": getattr(bar, "open"),
            "high": getattr(bar, "high"),
            "low": getattr(bar, "low"),
            "close": getattr(bar, "close"),
        }
    except Exception:
        return None


def bars_from_ibkr_historical(
    for_date, client_id: int = EOD_IB_CLIENT_ID, ib=None, local_symbols: dict[str, str] | None = None
) -> dict[str, list[dict]]:
    """Download the requested session directly from IBKR (clientId 99).

    ``reqHistoricalData`` per root: ``1 D`` of ``1 min`` bars
    (``useRTH=False``, resampled to the plotted 2-minute candles),
    falling back to ``2 mins`` then ``5 mins`` bars when 1-minute
    history comes back empty. ``local_symbols`` (root -> exact
    ``localSymbol`` from the fills) pins each request to the executed
    contract (e.g. MESZ6) instead of today's front month (e.g. MESH7
    after the rollover buffer), by ``localSymbol``/expiry match on
    contract details; roots without a hint use the front resolver.
    Anchoring ``endDateTime`` matters twice
    over (verified live 2026-12-14): a future end is clamped by IBKR,
    and an end inside the evening session reopened at 18:00 ET returns
    only that new session. So the day session is fetched with an end at
    the wanted date's 17:00 ET close, and when the wanted date evening
    session exists a second request ending at the next ET midnight
    (capped at now) fetches it; results merge by bar time. Bars are
    filtered to the requested CT date. An injected ``ib`` stays
    connected (test doubles); an owned connection is disconnected
    before returning.
    """
    grouped: dict[str, list[dict]] = {label: [] for label in TRADE_SYMBOLS}
    wanted = _parse_date(for_date)
    now_ct = datetime.now(CT)
    midnight = datetime(wanted.year, wanted.month, wanted.day, tzinfo=CT)
    # Same instants as 17:00/18:00 ET, anchored in CT (the session zone).
    session_close = midnight.replace(hour=16)
    evening_open = midnight.replace(hour=17)
    ends = [min(session_close, now_ct) if now_ct >= midnight else now_ct]
    if now_ct > evening_open:
        ends.append(min(midnight + timedelta(days=1), now_ct))
    if ends[0] <= midnight:
        ends[0] = now_ct
    owned = ib is None
    try:
        if owned:
            ib = _connect_eod_ib(client_id)
        from data_fetcher import contract_label, resolve_front_contract

        hints = dict(local_symbols or {})
        for label in TRADE_SYMBOLS:
            root = SYMBOLS.get(label, "")
            try:
                hint = hints.get(root)
                contract = None
                if hint:
                    contract = contract_for_local_symbol(ib, root, hint)
                    if contract is None:
                        log.warning(
                            "Fill contract %s (%s) unresolved; falling back to front month",
                            root, hint,
                        )
                if contract is None:
                    contract = resolve_front_contract(ib, root, CME_EXCHANGE)
                if contract is None:
                    log.warning("No IBKR front contract for %s (EOD bars)", root)
                    continue
                rows: list[dict] = []
                for bar_size in ("1 min", "2 mins", "5 mins"):
                    merged: dict[str, dict] = {}
                    for end_dt in ends:
                        bars = ib.reqHistoricalData(
                            contract,
                            endDateTime=end_dt,
                            durationStr="1 D",
                            barSizeSetting=bar_size,
                            whatToShow="TRADES",
                            useRTH=False,
                            formatDate=2,
                            timeout=30,
                        )
                        for bar in bars or []:
                            row = _bar_row(bar)
                            if row:
                                merged[str(_first_value(row, "date", "time"))] = row
                        try:
                            ib.sleep(1.0)
                        except Exception:
                            pass
                    rows = filter_bars_for_date(list(merged.values()), wanted)
                    if rows:
                        break
                    log.info(
                        "IBKR %s bars empty for %s %s; trying next size",
                        bar_size, root, wanted,
                    )
                grouped[label] = rows
                log.info(
                    "IBKR historical bars %s %s localSymbol=%s (%s bars for %s)",
                    root, label, contract_label(contract), len(rows), wanted,
                )
            except Exception:
                log.warning("IBKR historical bars failed for %s", label, exc_info=True)
            try:
                ib.sleep(1.0)
            except Exception:
                pass
    except Exception:
        log.warning("Standalone IBKR historical download failed", exc_info=True)
        return {label: [] for label in TRADE_SYMBOLS}
    finally:
        if owned:
            _disconnect_quietly(ib)
    return grouped


bars_from_ibkr = bars_from_ibkr_historical
bars_historical_from_ib = bars_from_ibkr_historical


def _any_bars(grouped: dict) -> bool:
    return any(grouped.get(label) for label in TRADE_SYMBOLS)


def _nearest_bar_index(bars: list[dict], moment) -> int | None:
    if not bars:
        return None
    return max(0, min(int(round(_x_for_time(moment, bars))), len(bars) - 1))


def _marker_distance(price: float, bars: list[dict], moment) -> float | None:
    """Points from ``price`` to the nearest bar's range at ``moment``."""
    index = _nearest_bar_index(bars, moment)
    if index is None:
        return None
    bar = bars[index]
    if price < bar["low"]:
        return float(bar["low"] - price)
    if price > bar["high"]:
        return float(price - bar["high"])
    return 0.0


def bars_plausible_for_trades(bars_by_symbol, trades, tolerance_ticks: float = 8.0) -> bool:
    """True when entry markers sit on (or beside) their candles.

    Guards against feeding the chart bars from the wrong contract or a
    stale cache written with shifted timestamps: for each symbol with
    both bars and trades, the median distance from entry prices to the
    nearest bar range must stay within ``tolerance_ticks`` ticks (the
    2026-12-15 shifted cache missed by 120-360 ticks). Symbols without
    trades or bars do not vote.
    """
    rows = normalize_trades(trades or [])
    grouped = bars_by_symbol
    for row in rows:
        if row["entry_time"] is not None:
            grouped = _bars_by_label(bars_by_symbol, row["entry_time"].date())
            break
    for label in TRADE_SYMBOLS:
        bars = (grouped or {}).get(label) or []
        symbol_trades = [
            row for row in rows
            if row["symbol"] == label and row["entry_time"] is not None
        ]
        if not bars or not symbol_trades:
            continue
        tick = float(FUTURE_TICK.get(SYMBOLS.get(label, ""), 0.25))
        distances = sorted(
            distance
            for distance in (
                _marker_distance(row["entry_price"], bars, row["entry_time"])
                for row in symbol_trades
            )
            if distance is not None
        )
        if not distances:
            continue
        median = distances[len(distances) // 2]
        if median > tolerance_ticks * tick:
            log.warning(
                "EOD bars for %s miss fill prices (median offset %.2f > %.2f); rejecting source",
                label, median, tolerance_ticks * tick,
            )
            return False
    return True


def bars_cache_contracts(path: Path | None = None) -> dict[str, str]:
    """Equity label -> ``localSymbol`` recorded when the bars cache was written."""
    target = Path(path) if path is not None else BARS_CACHE_PATH
    raw = read_json(target) or {}
    contracts = raw.get("contracts") if isinstance(raw, dict) else None
    if not isinstance(contracts, dict):
        return {}
    return {str(k).upper(): str(v) for k, v in contracts.items() if v}


def _cache_matches_hints(hints: dict[str, str]) -> bool:
    """True when the cache's recorded contracts match the fill contracts.

    Caches written before contracts were recorded (or by a feed already
    rolled to the next quarter) return True here and are judged by the
    price-plausibility check instead.
    """
    if not hints:
        return True
    recorded = bars_cache_contracts()
    if not recorded:
        return True
    for root, hint in hints.items():
        label = _ROOT_TO_LABEL.get(root)
        current = recorded.get(label) if label else None
        if current and current.upper() != str(hint).upper():
            log.warning(
                "Bars cache is on %s (%s); fills executed on %s — rejecting cache",
                label, current, hint,
            )
            return False
    return True


def collect_bars(
    for_date,
    source: str = "auto",
    trades=None,
    local_symbols: dict[str, str] | None = None,
) -> dict[str, list[dict]]:
    """Bars by equity label. ``auto`` prefers a live IB feed, then the scanner
    cache file, then yfinance, then a standalone IB attempt (CLI use).

    When ``trades`` carry fill contracts, bar sources are verified
    against the fill prices (``bars_plausible_for_trades``) and the
    standalone IB download is pinned to the executed ``localSymbol``,
    so a stale cache or post-rollover front month cannot float the
    markers. Implausible sources are skipped; the first source with
    bars is the last-resort fallback so a chart always renders.
    """
    mode = str(source or "auto").lower()
    hints = dict(local_symbols or local_symbols_by_root(trades or []))
    if mode == "none":
        return {label: [] for label in TRADE_SYMBOLS}
    if mode == "cache":
        return bars_from_cache(for_date)
    if mode == "yfinance":
        return bars_from_yfinance(for_date)
    if mode in ("ib", "ibkr"):
        return bars_from_ib(for_date, local_symbols=hints or None)
    if mode in ("dashboard", "no-ib", "cache-yfinance"):
        cached = bars_from_cache(for_date)
        if _any_bars(cached) and _cache_matches_hints(hints) and bars_plausible_for_trades(cached, trades):
            return cached
        fetched = bars_from_yfinance(for_date)
        if _any_bars(fetched) and bars_plausible_for_trades(fetched, trades):
            return fetched
        return cached if _any_bars(cached) else fetched
    # auto / scanner
    try:
        from data_fetcher import connection_status

        connected = bool(connection_status().get("connected"))
    except Exception:
        connected = False
    fallback: dict[str, list[dict]] | None = None

    def _accept(grouped: dict[str, list[dict]]) -> dict[str, list[dict]] | None:
        nonlocal fallback
        if not _any_bars(grouped):
            return None
        if trades is not None and not bars_plausible_for_trades(grouped, trades):
            if fallback is None:
                fallback = grouped
            return None
        return grouped

    if connected:
        accepted = _accept(bars_from_ib(for_date, local_symbols=hints or None))
        if accepted is not None:
            return accepted
    if hints:
        accepted = _accept(bars_from_ibkr_historical(for_date, local_symbols=hints))
        if accepted is not None:
            return accepted
    if _cache_matches_hints(hints):
        accepted = _accept(bars_from_cache(for_date))
        if accepted is not None:
            return accepted
    accepted = _accept(bars_from_yfinance(for_date))
    if accepted is not None:
        return accepted
    # Last resort: standalone IBKR historical download on clientId 99, so a
    # restarted bot (empty cache, rolling feed window missed the date) still
    # renders full candlesticks for the requested session.
    accepted = _accept(bars_from_ibkr_historical(for_date, local_symbols=hints or None))
    if accepted is not None:
        return accepted
    return fallback if fallback is not None else {label: [] for label in TRADE_SYMBOLS}


def write_bars_cache(bars_by_symbol, for_date=None, path: Path | None = None) -> Path:
    """Persist today's 1m bars so the dashboard can chart without IBKR."""
    wanted = _parse_date(for_date)
    grouped = _bars_by_label(bars_by_symbol, wanted)
    contracts: dict[str, str] = {}
    try:
        from data_fetcher import front_contract_labels

        contracts = front_contract_labels()
    except Exception:
        contracts = {}
    payload = {
        "date": wanted.isoformat(),
        "contracts": contracts,
        "bars": {
            label: [
                {
                    "t": row["time"].isoformat(),
                    "o": row["open"],
                    "h": row["high"],
                    "l": row["low"],
                    "c": row["close"],
                }
                for row in rows
            ]
            for label, rows in grouped.items()
        },
    }
    target = Path(path) if path is not None else BARS_CACHE_PATH
    write_json(target, payload)
    return target


# --- Discord webhook ---


def resolve_discord_webhook(settings: dict | None = None) -> str:
    """Settings webhook (``discord_webhook_url``) first, then ``.env``."""
    if settings:
        for key in ("discord_webhook_url", "DISCORD_WEBHOOK_URL", "discord_webhook", "DISCORD_WEBHOOK"):
            value = str(settings.get(key) or "").strip()
            if value:
                return value
    return str(os.getenv("DISCORD_WEBHOOK_URL") or DISCORD_WEBHOOK or "").strip()


get_discord_webhook_url = resolve_discord_webhook
resolve_webhook = resolve_discord_webhook


def _money(value) -> str:
    try:
        amount = float(value)
    except (TypeError, ValueError):
        amount = 0.0
    return f"${amount:+.2f}"


def format_discord_recap(summary_or_date, date_or_summary=None) -> str:
    """Recap text uploaded with the chart. Accepts (summary, date) either way."""
    summary: dict = {}
    date_value = None
    for arg in (summary_or_date, date_or_summary):
        if isinstance(arg, dict):
            summary = arg
        elif arg is not None:
            date_value = arg
    date_text = _date_text(date_value) or summary.get("date") or datetime.now(ET).date().isoformat()
    total = int(summary.get("total_trades") or 0)
    wins = int(summary.get("wins") or 0)
    closed = summary.get("closed_trades")
    closed = int(closed) if closed is not None else int(summary.get("wins") or 0) + int(summary.get("losses") or 0)
    win_rate = float(summary.get("win_rate") or 0.0)
    lines = [
        f"**HAL RSI-3000 EOD — {date_text}**",
        f"Net PnL: {_money(summary.get('net_pnl'))}",
        f"Win Rate: {win_rate:.1f}% ({wins}/{closed} closed trades)",
        f"Total Trades: {total}",
    ]
    if summary.get("ib_daily_pnl") is not None:
        lines.append(
            f"IBKR Daily PnL: {_money(summary.get('ib_daily_pnl'))} (account, incl. commissions)"
        )
    if summary.get("best_symbol"):
        lines.append(
            f"Best Symbol: {summary.get('best_root') or ''} ({summary.get('best_symbol')}) "
            f"{_money(summary.get('best_net_pnl'))}".replace("  ", " ").strip()
        )
    else:
        lines.append("Best Symbol: —")
    if summary.get("worst_symbol"):
        lines.append(
            f"Worst Symbol: {summary.get('worst_root') or ''} ({summary.get('worst_symbol')}) "
            f"{_money(summary.get('worst_net_pnl'))}".replace("  ", " ").strip()
        )
    else:
        lines.append("Worst Symbol: —")
    per_symbol = summary.get("per_symbol") or {}
    for label in TRADE_SYMBOLS:
        row = per_symbol.get(label)
        if row:
            lines.append(
                f"• {row.get('root') or SYMBOLS.get(label, label)} ({label}): "
                f"{_money(row.get('net_pnl'))} · {row.get('trades', 0)} trades · "
                f"{float(row.get('win_rate') or 0):.1f}% win"
            )
        else:
            lines.append(f"• {SYMBOLS.get(label, label)} ({label}): $+0.00 · 0 trades · 0.0% win")
    # Legs reported separately (both-mode experiment): pooling MR and
    # Donchian hides which leg made/lost the money.
    per_leg = summary.get("per_leg") or {}
    for leg in ("MR", "TREND_DONCHIAN", "UNKNOWN"):
        row = per_leg.get(leg)
        if not row:
            continue
        pf = row.get("profit_factor")
        lines.append(
            f"Leg {row.get('label') or leg}: {_money(row.get('net_pnl'))} · "
            f"{row.get('closed_trades', 0)} closed · "
            f"{float(row.get('win_rate') or 0):.1f}% win · "
            f"PF {'—' if pf is None else f'{pf:.2f}'}"
        )
    if summary.get("kill_switch_day"):
        lines.append(
            "⚠️ Kill-switch day: journal net at/past the "
            f"-${float(summary.get('daily_loss_kill_usd') or 750):.0f} "
            "daily-loss kill — new entries (incl. MR) blocked for the "
            "rest of the day; MR sample that day is truncated."
        )
    # Discord EOD is trades-only: regime-gate skip counters and other
    # nightly_review telemetry deliberately stay OUT of this recap
    # (local nightly_review CLI + dashboard only), even when summaries
    # carry them for API consumers. No SKIP_* dumps on Discord.
    return "\n".join(lines)


format_discord_message = format_discord_recap
build_discord_recap = format_discord_recap
format_eod_summary = format_discord_recap
eod_recap_text = format_discord_recap


def build_discord_payload(content: str, summary: dict | None = None, date_value=None) -> dict:
    """Discord JSON body: recap content plus a matching embed when summarized."""
    payload: dict = {"content": str(content)}
    if summary:
        date_text = _date_text(date_value) or summary.get("date") or datetime.now(ET).date().isoformat()
        net = float(summary.get("net_pnl") or 0)
        payload["embeds"] = [
            {
                "title": f"HAL RSI-3000 EOD — {date_text}",
                "color": 0x00E676 if net >= 0 else 0xFF3B5C,
                "fields": [
                    {"name": "Net PnL", "value": _money(net), "inline": True},
                    {
                        "name": "Win Rate",
                        "value": f"{float(summary.get('win_rate') or 0):.1f}%",
                        "inline": True,
                    },
                    {
                        "name": "Total Trades",
                        "value": str(int(summary.get("total_trades") or 0)),
                        "inline": True,
                    },
                    {
                        "name": "Best Symbol",
                        "value": str(summary.get("best_symbol") or "—"),
                        "inline": True,
                    },
                    {
                        "name": "Worst Symbol",
                        "value": str(summary.get("worst_symbol") or "—"),
                        "inline": True,
                    },
                ],
            }
        ]
    return payload


def send_discord_webhook(webhook_url, png_path, content, summary=None, date_value=None, timeout: float = 10) -> bool:
    """Upload the PNG chart (multipart) with the recap. False on any failure."""
    webhook = str(webhook_url or "").strip()
    target = Path(png_path) if png_path else None
    if not webhook:
        log.warning("Discord webhook is not configured; EOD post skipped")
        return False
    if target is None or not target.is_file():
        log.warning("EOD chart missing at %s; Discord post skipped", png_path)
        return False
    payload = build_discord_payload(str(content), summary, date_value)
    try:
        with target.open("rb") as handle:
            files = {"files[0]": (target.name, handle, "image/png")}
            response = requests.post(
                webhook,
                files=files,
                data={"payload_json": json.dumps(payload)},
                timeout=timeout,
            )
        if response.status_code >= 400:
            log.warning("Discord EOD post failed (HTTP %s)", response.status_code)
            return False
        return True
    except Exception:
        log.warning("Discord EOD post failed", exc_info=True)
        return False


def post_to_discord(*args, webhook_url=None, png_path=None, content=None, message=None,
                    summary=None, date=None, timeout: float = 10) -> bool:
    """Flexible wrapper: positional PNG path / webhook URL / summary / text."""
    for arg in args:
        if isinstance(arg, dict):
            summary = arg
        elif isinstance(arg, (Path,)) or (isinstance(arg, str) and arg.endswith(".png")):
            png_path = arg
        elif isinstance(arg, str) and arg.startswith(("http://", "https://")):
            webhook_url = arg
        elif isinstance(arg, str) and content is None:
            content = arg
    text = content or message
    if text is None and summary is not None:
        text = format_discord_recap(summary, date)
    if text is None:
        text = format_discord_recap(summary or {}, date)
    return send_discord_webhook(
        webhook_url, png_path, text, summary=summary, date_value=date, timeout=timeout
    )


post_eod_to_discord = post_to_discord
send_eod_to_discord = post_to_discord
send_to_discord = post_to_discord


# --- NY close scheduling (15:05 CT / 16:05 ET, once per trading day) ---


def _load_state(path: Path | None = None) -> dict:
    target = Path(path) if path is not None else EOD_STATE_PATH
    return read_json(target) or {}


def get_last_sent_date(path: Path | None = None) -> str | None:
    return _date_text(_load_state(path))


last_sent_date = get_last_sent_date


def mark_eod_sent(for_date=None, path: Path | None = None) -> dict:
    target_date = _parse_date(for_date if for_date is not None else datetime.now(ET))
    payload = {
        "last_sent_date": target_date.isoformat(),
        "date": target_date.isoformat(),
        "last_sent_at": datetime.now(ET).isoformat(),
    }
    write_json(Path(path) if path is not None else EOD_STATE_PATH, payload)
    return payload


mark_sent = mark_eod_sent


def is_trading_day(moment: datetime) -> bool:
    return _to_et(moment).weekday() < 5


def eod_due(now: datetime | None = None, last_sent=None, settings: dict | None = None) -> bool:
    """True at/after 16:05 ET on a weekday that has not been posted yet."""
    current = _to_et(now) if now is not None else datetime.now(ET)
    if current.weekday() >= 5:
        return False
    if current.time() < EOD_POST_TIME_ET:
        return False
    sent = _date_text(last_sent)
    if sent is None and isinstance(settings, dict):
        sent = _date_text(settings.get("last_sent_date"))
    return sent != current.date().isoformat()


should_post_eod = eod_due
is_eod_due = eod_due
should_send_eod = eod_due
ny_close_due = eod_due
is_eod_time = eod_due


def next_eod_post_time(now: datetime | None = None) -> datetime:
    current = _to_et(now) if now is not None else datetime.now(ET)
    candidate = current.replace(
        hour=EOD_POST_TIME_ET.hour, minute=EOD_POST_TIME_ET.minute, second=0, microsecond=0
    )
    if current < candidate and current.weekday() < 5:
        return candidate
    candidate += timedelta(days=1)
    while candidate.weekday() >= 5:
        candidate += timedelta(days=1)
    return candidate


# --- Chart rendering (matplotlib, dark terminal theme) ---

# Plotted window: the active US session in CT. Overnight bars are dropped
# so RTH fills the panel; the window expands (plus one candle) whenever a
# trade entered or exited outside it. Candles are resampled to 2 minutes
# (~202 bars over 08:30-15:15 CT) so closely spaced entries get wider
# horizontal separation than 5-minute candles allowed, without the
# unreadable density of raw 1-minute bars. Trade detail that used to
# live in floating text boxes over the candles now lives in the Trade
# Ledger table at the bottom of the PNG; on the candles themselves
# only small numbered entry badges and short exit-dot labels remain.
CHART_WINDOW_START_CT = dt_time(8, 30)
CHART_WINDOW_END_CT = dt_time(15, 15)
CHART_CANDLE_MINUTES = 2
_LABEL_LANES = (10, 20, 30, -14, -24)
_LABEL_LANE_WIDTH = 10.0  # candles
# Dynamic panel heights (GridSpec height ratios): a symbol that traded
# gets a tall panel; a symbol with zero trades (e.g. MNQ on
# 2026-12-15) is compressed to a slim sparkline banner.
ACTIVE_PANEL_HEIGHT = 1.6
INACTIVE_PANEL_HEIGHT = 0.45
LEDGER_COLUMNS = ["#", "Symbol", "Side", "Entry (CT)", "Exit Legs", "Net PnL"]
_EXIT_SHORT_LABELS = {
    "TP1": "TP1",
    "TP2": "TP2",
    "STOP": "SL",
    "SL": "SL",
    "RUNNER": "R",
    "TRAIL": "R",
    "R": "R",
    "FLATTEN": "FLT",
}


def _exit_short_label(kind) -> str:
    """Tiny on-candle label for an exit dot: TP1, TP2, R, SL, ..."""
    text = str(kind or "EXIT").upper().strip()
    return _EXIT_SHORT_LABELS.get(text, text[:4] or "EXIT")


def assign_trade_numbers(trades) -> list[dict]:
    """Copies of ``trades`` sorted by entry time, each numbered from 1.

    Numbering is global across symbols (chronological), so the ``#N``
    badge on a candle and the ``#N`` row of the Trade Ledger always
    refer to the same trade.
    """
    rows = [dict(row) for row in (trades or []) if isinstance(row, dict)]

    def _key(item):
        moment = item.get("entry_time")
        moment = _to_ct(moment) if isinstance(moment, datetime) else None
        return (moment is None, moment, str(item.get("symbol") or ""))

    rows.sort(key=_key)
    for index, row in enumerate(rows, start=1):
        row["number"] = index
    return rows


def _format_price(value) -> str:
    amount = _float_or_none(value)
    return f"{amount:,.2f}" if amount is not None else "—"


def _entry_ledger_text(trade: dict) -> str:
    moment = trade.get("entry_time")
    stamp = _to_ct(moment).strftime("%H:%M:%S") if isinstance(moment, datetime) else "—"
    return f"{stamp} · {_compact_price(trade.get('entry_price'))}"


def _compact_money(value) -> str:
    amount = _float_or_none(value)
    if amount is None:
        return _money(0)
    text = f"${amount:+.2f}"
    return text[:-3] if text.endswith(".00") else text


def _compact_price(value) -> str:
    amount = _float_or_none(value)
    if amount is None:
        return "—"
    return f"{amount:,.0f}" if float(amount).is_integer() else f"{amount:,.2f}"


def _exit_legs_text(trade: dict) -> str:
    """Compact exit-leg list for one ledger row (same short labels as
    the on-candle dots), e.g. ``TP1×1 @ 7,013 (+$40) · R×1 @ ...``.
    Compact forms keep multi-leg trades inside their table cell."""
    legs = []
    for exit_row in trade.get("exits") or []:
        if not isinstance(exit_row, dict):
            continue
        kind = str(exit_row.get("type") or "EXIT").upper()
        short = _exit_short_label(kind)
        qty = exit_row.get("qty") or 0
        part = f"{short}×{qty} " if qty else f"{short} "
        part += f"@ {_compact_price(exit_row.get('price'))} ({_compact_money(exit_row.get('pnl'))})"
        legs.append(part)
    if legs:
        return " · ".join(legs)
    return "OPEN" if not trade.get("closed") else "—"


def ledger_rows(trades) -> list[list[str]]:
    """Trade Ledger rows (``#N`` chronological): symbol, side, entry
    time & price, exit legs, and net P&L. Trades already carrying a
    ``number`` (from :func:`assign_trade_numbers`) keep it."""
    rows = []
    for trade in assign_trade_numbers(trades):
        number = trade.get("number")
        label = str(trade.get("symbol") or "—")
        root = str(trade.get("root") or "")
        symbol = f"{label} ({root})" if root else label
        direction = str(trade.get("direction") or "").upper()
        if direction not in ("LONG", "SHORT"):
            direction = "LONG" if str(trade.get("side") or "").upper() != "SELL" else "SHORT"
        # Realized P&L once any leg has exited; OPEN only with no exits.
        net_pnl = _money(trade.get("pnl")) if (trade.get("closed") or trade.get("exits")) else "OPEN"
        rows.append(
            [
                f"#{number}",
                symbol,
                direction,
                _entry_ledger_text(trade),
                _exit_legs_text(trade),
                net_pnl,
            ]
        )
    return rows


build_ledger_rows = ledger_rows
_ledger_rows = ledger_rows


def _panel_height_ratios(trades_or_counts, labels=None) -> list[float]:
    """GridSpec height ratio per symbol panel.

    Symbols with >0 trades get :data:`ACTIVE_PANEL_HEIGHT`; symbols
    with 0 trades are compressed to :data:`INACTIVE_PANEL_HEIGHT`.
    Accepts a trade list, a ``{label: count}`` mapping, or a plain
    list of counts aligned with ``labels`` (default TRADE_SYMBOLS).
    """
    labels = list(labels or TRADE_SYMBOLS)
    counts: dict[str, int] = {label: 0 for label in labels}
    if isinstance(trades_or_counts, dict):
        for label in labels:
            counts[label] = int(trades_or_counts.get(label) or 0)
    elif isinstance(trades_or_counts, (list, tuple)):
        if trades_or_counts and all(
            isinstance(item, (int, float)) for item in trades_or_counts
        ):
            for label, count in zip(labels, trades_or_counts):
                counts[label] = int(count)
        else:
            for trade in trades_or_counts or []:
                if isinstance(trade, dict) and trade.get("symbol") in counts:
                    counts[trade["symbol"]] += 1
    return [
        ACTIVE_PANEL_HEIGHT if counts.get(label, 0) > 0 else INACTIVE_PANEL_HEIGHT
        for label in labels
    ]


panel_height_ratios = _panel_height_ratios


def _ledger_height_ratio(trade_count: int) -> float:
    """GridSpec height ratio for the Trade Ledger, growing with rows."""
    return round(min(0.55 + max(int(trade_count or 0), 0) * 0.12, 2.0), 3)


def _label_lane_dy(used, x: float, lanes, width: float = 4.0, min_gap: float = 8.0) -> float:
    """First tiny-label dy free near ``x`` (candles).

    Used only for the small badge/exit-dot labels: a lane is free when
    no already-placed label sits within ``width`` candles at a similar
    dy. Keeps same-bar exit labels (TP1 + R + SL) from printing on top
    of each other without bringing back floating text boxes.
    """
    for dy in lanes:
        if all(abs(x - ux) >= width or abs(dy - udy) >= min_gap for ux, udy in used):
            return dy
    return lanes[-1]


def _floor_to_candle(moment: datetime, minutes: int = CHART_CANDLE_MINUTES) -> datetime:
    return moment.replace(
        minute=(moment.minute // minutes) * minutes, second=0, microsecond=0
    )


def _chart_window(wanted, symbol_trades) -> tuple[datetime, datetime]:
    """(start, end) aware CT datetimes plotted for one symbol.

    Defaults to 08:30-15:15 CT on ``wanted``; expands by one candle past
    the nearest candle boundary whenever an entry or exit falls outside.
    """
    start = datetime.combine(_parse_date(wanted), CHART_WINDOW_START_CT, tzinfo=CT)
    end = datetime.combine(_parse_date(wanted), CHART_WINDOW_END_CT, tzinfo=CT)
    for trade in symbol_trades or []:
        moments = []
        if trade.get("entry_time") is not None:
            moments.append(_to_ct(trade["entry_time"]))
        for exit_row in trade.get("exits") or []:
            if exit_row.get("time") is not None:
                moments.append(_to_ct(exit_row["time"]))
        for moment in moments:
            if moment < start:
                start = min(start, _floor_to_candle(moment) - timedelta(minutes=CHART_CANDLE_MINUTES))
            elif moment >= end:
                end = max(end, _floor_to_candle(moment) + 2 * timedelta(minutes=CHART_CANDLE_MINUTES))
    return start, end


def _resample_bars(bars, minutes: int = CHART_CANDLE_MINUTES) -> list[dict]:
    """Clock-aligned OHLC buckets of ``minutes`` minutes (CT wall time)."""
    if minutes <= 1:
        return list(bars or [])
    buckets: dict[datetime, dict] = {}
    order: list[datetime] = []
    for bar in bars or []:
        key = _floor_to_candle(bar["time"], minutes)
        bucket = buckets.get(key)
        if bucket is None:
            bucket = {
                "time": key,
                "open": bar["open"],
                "high": bar["high"],
                "low": bar["low"],
                "close": bar["close"],
            }
            buckets[key] = bucket
            order.append(key)
        else:
            bucket["high"] = max(bucket["high"], bar["high"])
            bucket["low"] = min(bucket["low"], bar["low"])
            bucket["close"] = bar["close"]
    return [buckets[key] for key in sorted(order)]


# Legacy floating-label helpers kept for compatibility; the chart now
# uses numbered badges + the Trade Ledger instead of staggered text.
def _staggered_dy(used: list[tuple[float, float]], x: float, preferred: float) -> float:
    """First label dy whose lane is free near ``x`` (candles), else last lane."""
    candidates = [preferred] + [lane for lane in _LABEL_LANES if lane != preferred]
    for dy in candidates:
        if all(abs(x - ux) >= _LABEL_LANE_WIDTH or dy != udy for ux, udy in used):
            return dy
    return candidates[-1]


def _entry_label(is_long: bool, crowded: bool) -> str:
    """Full ENTRY text when isolated; compact L/S when trades cluster."""
    if crowded:
        return "L" if is_long else "S"
    return "ENTRY"


def _x_for_time(moment, bars: list[dict]) -> float:
    if not bars:
        return 0.5
    if moment is None:
        return float(len(bars) - 1)
    times = [row["time"] for row in bars]
    index = bisect_left(times, moment)
    if index <= 0:
        return 0.0
    if index >= len(bars):
        return float(len(bars) - 1)
    before = (moment - times[index - 1]).total_seconds()
    after = (times[index] - moment).total_seconds()
    return float(index - 1 if before <= after else index)


def _clamp_to_bar(price: float, bar: dict | None) -> float:
    """Clamp a marker price into its bar's range so it sits on the candle.

    Last-resort guard for residual contract/timestamp mismatch: with the
    exact-contract bars and UTC->CT conversion the entry price is already
    inside (or within a tick of) the bar, so clamping moves nothing.
    """
    if bar is None:
        return float(price)
    return min(max(float(price), float(bar["low"])), float(bar["high"]))


def _marker_y(price: float, bars: list[dict], moment, root: str, kind: str) -> float:
    """Plotted marker Y: clamped to the nearest bar, with a loud log when
    the clamp had to move the marker more than a few ticks."""
    index = _nearest_bar_index(bars, moment)
    if index is None:
        return float(price)
    bar = bars[index]
    clamped = _clamp_to_bar(price, bar)
    tick = float(FUTURE_TICK.get(root, 0.25))
    if abs(clamped - float(price)) > 4 * tick:
        log.warning(
            "EOD %s marker clamped for %s: %.2f -> %.2f (bar %s..%s at %s)",
            kind, root, float(price), clamped, bar["low"], bar["high"], bar["time"],
        )
    return clamped


def generate_eod_chart(date=None, bars_by_symbol=None, trades=None, out_path=None, summary=None) -> Path:
    """Render ``reports/eod_YYYY-MM-DD.png`` and return its path."""
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/hal-rsi-matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from matplotlib.patches import Rectangle

    wanted = _parse_date(date)
    grouped = _bars_by_label(bars_by_symbol, wanted)
    day_trades = trades_for_date(wanted, trades) if trades is not None else trades_for_date(wanted)
    stats = summary if summary is not None else summarize_trades(day_trades, wanted)
    target = Path(out_path) if out_path is not None else REPORTS_DIR / f"eod_{wanted.isoformat()}.png"
    target.parent.mkdir(parents=True, exist_ok=True)

    # Global chronological numbering (#1..#N) shared by the on-candle
    # badges and the Trade Ledger rows at the bottom of the PNG.
    numbered_trades = assign_trade_numbers(day_trades)
    panel_ratios = _panel_height_ratios(numbered_trades)
    ledger_ratio = _ledger_height_ratio(len(numbered_trades))
    # Extra height so the ledger keeps readable rows on crowded days.
    fig_height = 10.0 + max(0.0, ledger_ratio - 0.55) * 1.6
    fig, axes = plt.subplots(
        4,
        1,
        figsize=(14, fig_height),
        sharex=False,
        gridspec_kw={"height_ratios": [*panel_ratios, ledger_ratio]},
    )
    chart_axes = axes[:3]
    ledger_ax = axes[3]
    fig.patch.set_facecolor("#0b0e14")
    header = (
        f"HAL RSI-3000 EOD — {wanted.isoformat()} (CT)   ·   "
        f"Total Trades: {stats.get('total_trades', 0)}   ·   "
        f"Win Rate: {float(stats.get('win_rate') or 0):.1f}%   ·   "
        f"Net PnL: {_money(stats.get('net_pnl'))}"
    )
    fig.suptitle(header, color="#eef2f8", fontsize=15, fontweight="bold", y=0.98)

    for ax, label in zip(chart_axes, TRADE_SYMBOLS):
        root = SYMBOLS.get(label, "")
        all_bars = grouped.get(label) or []
        symbol_trades = [row for row in numbered_trades if row["symbol"] == label]
        is_active = len(symbol_trades) > 0
        symbol_pnl = round(sum(row["pnl"] for row in symbol_trades if row["closed"]), 2)
        # Zoom to the active session (expanding for out-of-window trades)
        # and resample to 2-minute candles filling the panel. A symbol
        # with no trades renders as a slim sparkline (see panel_ratios).
        win_start, win_end = _chart_window(wanted, symbol_trades)
        bars = _resample_bars(
            [bar for bar in all_bars if win_start <= bar["time"] < win_end],
            minutes=CHART_CANDLE_MINUTES,
        )
        ax.set_facecolor("#131722")
        ax.grid(True, color="#1e2536", linewidth=0.6, alpha=0.9)
        ax.set_title(
            f"{label} ({root})  ·  {len(bars)}×{CHART_CANDLE_MINUTES}m bars  ·  "
            f"{win_start:%H:%M}-{win_end:%H:%M} CT  ·  {len(symbol_trades)} trades  ·  PnL {_money(symbol_pnl)}",
            color="#eef2f8",
            fontsize=12 if is_active else 10,
            loc="left",
        )
        for spine in ax.spines.values():
            spine.set_color("#1e2536")
        ax.tick_params(colors="#8b96ab", labelsize=8 if is_active else 7)

        # Y range comes from the plotted window only (plus clamped marker
        # positions, which lie inside bar ranges by construction).
        prices: list[float] = []
        for index, bar in enumerate(bars):
            prices.extend([bar["high"], bar["low"]])
            up = bar["close"] >= bar["open"]
            color = "#00e676" if up else "#ff3b5c"
            ax.plot([index, index], [bar["low"], bar["high"]], color=color, linewidth=0.9, zorder=2)
            ax.add_patch(
                Rectangle(
                    (index - 0.35, min(bar["open"], bar["close"])),
                    0.7,
                    max(abs(bar["close"] - bar["open"]), 1e-9),
                    facecolor=color,
                    edgecolor=color,
                    zorder=3,
                )
            )

        # Numbered badges only: a small entry triangle labelled #N
        # (the Trade Ledger row with the same number carries the full
        # times/prices/P&L), dotted-linked to small exit dots labelled
        # TP1/TP2/R/SL. No text boxes over the candles, no level lines.
        used_labels: list[tuple[float, float]] = []
        for trade in symbol_trades:
            entry_y = _marker_y(trade["entry_price"], bars, trade["entry_time"], root, "ENTRY")
            prices.append(entry_y)
            entry_x = _x_for_time(trade["entry_time"], bars)
            is_long = trade["direction"] == "LONG"
            badge = f"#{trade.get('number')}" if trade.get("number") else "#?"
            exits_to_plot = []
            for exit_row in trade["exits"]:
                if not exit_row.get("price"):
                    continue
                kind = str(exit_row.get("type") or "EXIT").upper()
                exit_y = _marker_y(float(exit_row["price"]), bars, exit_row.get("time"), root, kind)
                prices.append(exit_y)
                exits_to_plot.append(
                    (kind, EXIT_COLORS.get(kind, "#8b96ab"), _x_for_time(exit_row.get("time"), bars), exit_y, exit_row)
                )
            for kind, color, exit_x, exit_y, _row in exits_to_plot:
                ax.plot(
                    [entry_x, exit_x],
                    [entry_y, exit_y],
                    color=color,
                    linewidth=0.8,
                    linestyle=(0, (1, 2)),
                    alpha=0.55,
                    zorder=4,
                )
            ax.scatter(
                [entry_x],
                [entry_y],
                marker="^" if is_long else "v",
                s=75,
                color="#00e676" if is_long else "#ff3b5c",
                edgecolors="#0b0e14",
                linewidths=0.7,
                zorder=6,
            )
            badge_dy = _label_lane_dy(
                used_labels, entry_x, (10, 19, 28, -15) if is_long else (-15, -24, 10)
            )
            used_labels.append((entry_x, badge_dy))
            ax.annotate(
                badge,
                (entry_x, entry_y),
                textcoords="offset points",
                xytext=(0, badge_dy),
                ha="center",
                va="center",
                fontsize=7.5,
                fontweight="bold",
                color="#00e676" if is_long else "#ff3b5c",
                path_effects=[pe.withStroke(linewidth=2.5, foreground="#0b0e14")],
                zorder=7,
            )
            for leg_index, (kind, color, exit_x, exit_y, _exit_row) in enumerate(exits_to_plot):
                is_stop = kind in ("STOP", "SL")
                ax.scatter(
                    [exit_x],
                    [exit_y],
                    marker="X" if is_stop else "o",
                    s=60 if is_stop else 42,
                    color=color,
                    edgecolors="#0b0e14",
                    linewidths=0.7,
                    zorder=6,
                )
                near_right = exit_x > max(0, len(bars) - 12)
                # Tiny dy lanes so same-bar exits (TP1 then RUNNER,
                # journal + IBKR duplicates) do not print on top of
                # each other. No bbox anywhere.
                dy = _label_lane_dy(used_labels, exit_x, (7, 16, 25, -11, -20))
                used_labels.append((exit_x, dy))
                ax.annotate(
                    _exit_short_label(kind),
                    (exit_x, exit_y),
                    textcoords="offset points",
                    xytext=(-5, dy) if near_right else (5, dy),
                    ha="right" if near_right else "left",
                    va="center",
                    fontsize=6.5,
                    fontweight="bold",
                    color=color,
                    path_effects=[pe.withStroke(linewidth=2.5, foreground="#0b0e14")],
                    zorder=7,
                )

        if is_active:
            ax.set_xlabel(
                f"CT ({win_start:%H:%M}–{win_end:%H:%M})", color="#8b96ab", fontsize=8
            )
        if bars:
            ax.set_xlim(-1, len(bars))
            ticks = [
                i for i, bar in enumerate(bars)
                if bar["time"].astimezone(CT).minute == 0
            ]
            if len(ticks) < 3:
                step = max(1, len(bars) // 8)
                ticks = list(range(0, len(bars), step))
            ax.set_xticks(ticks)
            ax.set_xticklabels([bars[i]["time"].astimezone(CT).strftime("%H:%M") for i in ticks])
        else:
            ax.set_xlim(0, 1)
            ax.set_xticks([])
            ax.text(0.5, 0.5, "No bars available for this date", ha="center", va="center", color="#8b96ab", transform=ax.transAxes)
        if prices:
            lo, hi = min(prices), max(prices)
            pad = max((hi - lo) * 0.08, 0.5)
            ax.set_ylim(lo - pad, hi + pad)

    # Trade Ledger: every numbered trade (#1..#N) in one compact
    # dark-mode table at the bottom of the PNG, so no detail has to
    # float over the candles.
    ledger_ax.set_facecolor("#131722")
    ledger_ax.axis("off")
    for spine in ledger_ax.spines.values():
        spine.set_color("#1e2536")
    rows = ledger_rows(numbered_trades)
    ledger_ax.set_title(
        f"Trade Ledger — {len(rows)} trade(s)  ·  badge #N on each candle matches row #N below",
        color="#eef2f8",
        fontsize=11,
        fontweight="bold",
        loc="left",
        pad=10,
    )
    # Escape $ for matplotlib: unescaped pairs would be parsed as
    # mathtext ($...$) and italicize/collapse spaces between exit legs.
    table_data = [
        [cell.replace("$", r"\$") for cell in row]
        for row in (rows or [["—", "—", "—", "No trades on this date", "—", "—"]])
    ]
    table = ledger_ax.table(
        cellText=table_data,
        colLabels=LEDGER_COLUMNS,
        loc="center",
        cellLoc="left",
        colWidths=[0.05, 0.12, 0.09, 0.20, 0.40, 0.14],
        bbox=[0, 0, 1, 1],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    for (row_idx, col_idx), cell in table.get_celld().items():
        cell.set_edgecolor("#1e2536")
        cell.set_linewidth(0.8)
        if row_idx == 0:
            cell.set_facecolor("#1e2536")
            cell.set_text_props(color="#eef2f8", fontweight="bold")
            continue
        cell.set_facecolor("#0b0e14" if row_idx % 2 else "#131722")
        cell.set_text_props(color="#c9d4e6")
        trade_row = rows[row_idx - 1] if 0 < row_idx <= len(rows) else None
        if trade_row:
            if col_idx == 0:
                cell.set_text_props(color="#eef2f8", fontweight="bold")
            elif col_idx == 2:
                cell.set_text_props(
                    color="#00e676" if trade_row[2] == "LONG" else "#ff3b5c",
                    fontweight="bold",
                )
            elif col_idx == 5:
                if trade_row[5].startswith("$-"):
                    cell.set_text_props(color="#ff3b5c", fontweight="bold")
                elif trade_row[5].startswith("$+"):
                    cell.set_text_props(color="#00e676", fontweight="bold")

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(target, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return target


build_eod_chart = generate_eod_chart
create_eod_chart = generate_eod_chart
render_eod_chart = generate_eod_chart


def eod_chart_path(for_date=None) -> Path:
    return REPORTS_DIR / f"eod_{_parse_date(for_date).isoformat()}.png"


def _attach_nightly_review(stats: dict, wanted) -> dict:
    """Attach read-only regime-gate/slippage telemetry to EOD stats.

    Counts come from runtime_state (trader snapshot) and slippage from
    the trade journal via ``nightly_review.load_daily_review``; any
    failure leaves the recap unchanged. Never writes settings.json.
    The telemetry rides the stats/API summary only — the Discord recap
    itself is trades-only and never includes skip diagnostics.
    """
    try:
        from nightly_review import load_daily_review

        review = load_daily_review(day=wanted)
        stats["regime_gates"] = review
        stats["daily_skip_counts"] = review.get("skip_counts") or {}
        stats["slippage"] = review.get("slippage") or {}
    except Exception:
        log.debug("Nightly review enrichment unavailable", exc_info=True)
    return stats


def generate_and_post(
    date=None,
    settings: dict | None = None,
    trades=None,
    bars_by_symbol=None,
    bars_source: str = "auto",
    bars_provider=None,
    webhook_url: str | None = None,
    force: bool = False,
    now: datetime | None = None,
    mark_sent_flag: bool = True,
    out_path=None,
    state_path: Path | None = None,
    ib_fallback: bool | None = None,
) -> dict:
    """Generate today's chart and (when due or forced) post it to Discord.

    Trades come from the journal; when it is empty for the date they are
    reconstructed from IBKR executions (clientId 99) unless ``ib_fallback``
    is False. The dashboard passes ``bars_source="dashboard"`` so its web
    process never opens an IBKR socket; the scanner and CLI use the
    fallback. The IBKR lookup runs only when a chart will actually be
    generated, never on the every-cycle not-due check.
    """
    current = _to_et(now) if now is not None else datetime.now(ET)
    wanted = _parse_date(date) if date is not None else _to_ct(current).date()
    active = settings if settings is not None else load_settings()
    last_sent = _date_text(_load_state(state_path))
    due = eod_due(current, last_sent)
    path = Path(out_path) if out_path is not None else eod_chart_path(wanted)
    chart_url = f"/reports/{path.name}"
    if not force and not due:
        preview = trades_for_date(wanted, trades) if trades is not None else trades_for_date(wanted)
        return {
            "ok": False,
            "generated": False,
            "posted": False,
            "due": False,
            "date": wanted.isoformat(),
            "path": str(path) if path.is_file() else None,
            "chart_url": chart_url if path.is_file() else None,
            "summary": summarize_trades(preview, wanted),
            "message": format_discord_recap(summarize_trades(preview, wanted), wanted),
            "reason": "EOD not due yet (posts 16:05 ET / 15:05 CT on trading days)",
        }
    if trades is not None:
        day_trades = trades_for_date(wanted, trades)
        ib_daily_pnl = None
    else:
        use_ib = (str(bars_source or "auto").lower() != "dashboard") if ib_fallback is None else bool(ib_fallback)
        day_trades, ib_daily_pnl = collect_trades(wanted, ib_fallback=use_ib)
    stats = summarize_trades(day_trades, wanted)
    if ib_daily_pnl is not None:
        stats["ib_daily_pnl"] = ib_daily_pnl
    _attach_nightly_review(stats, wanted)
    # Archive today's 1m bars so the random-entry baseline universe
    # accumulates (intraday_bars.json is overwritten daily).
    try:
        from random_baseline import archive_intraday_bars

        archive_intraday_bars()
    except Exception:
        log.debug("Bar archive unavailable", exc_info=True)
    if bars_by_symbol is None:
        if bars_provider is not None:
            try:
                bars_by_symbol = bars_provider(wanted, trades=day_trades)
            except TypeError:
                bars_by_symbol = bars_provider(wanted)
        else:
            bars_by_symbol = collect_bars(wanted, bars_source, trades=day_trades)
    generate_eod_chart(wanted, bars_by_symbol=bars_by_symbol, trades=day_trades, out_path=path, summary=stats)
    message = format_discord_recap(stats, wanted)
    webhook = webhook_url if webhook_url is not None else resolve_discord_webhook(active)
    posted = False
    reason = ""
    if webhook:
        posted = send_discord_webhook(webhook, path, message, summary=stats, date_value=wanted)
        if posted and mark_sent_flag:
            mark_eod_sent(wanted, state_path)
        elif not posted:
            reason = "Discord post failed (see scanner log)"
    else:
        reason = "Discord webhook not configured (set DISCORD_WEBHOOK_URL in .env or discord_webhook_url in settings)"
    return {
        "ok": True,
        "generated": True,
        "posted": posted,
        "due": due,
        "date": wanted.isoformat(),
        "path": str(path),
        "chart_url": chart_url,
        "summary": stats,
        "message": message,
        "reason": reason,
        "ib_daily_pnl": ib_daily_pnl,
    }


def maybe_post_eod(now: datetime | None = None, settings: dict | None = None, **kwargs) -> dict:
    """Scheduled check used by the scanner loop: post once at the NY close."""
    current = _to_et(now) if now is not None else datetime.now(ET)
    active = settings if settings is not None else load_settings()
    if not eod_due(current, get_last_sent_date(kwargs.get("state_path"))):
        return {
            "ok": False,
            "generated": False,
            "posted": False,
            "due": False,
            "date": current.date().isoformat(),
            "reason": "EOD not due yet (posts 16:05 ET / 15:05 CT on trading days)",
        }
    kwargs.setdefault("bars_source", "auto")
    return generate_and_post(now=current, settings=active, force=False, **kwargs)


maybe_send_eod = maybe_post_eod
auto_post_eod = maybe_post_eod
check_eod_post = maybe_post_eod


def post_todays_eod(settings: dict | None = None, **kwargs) -> dict:
    kwargs["force"] = True
    return generate_and_post(settings=settings, **kwargs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HA-RSI-3000 end-of-day chart")
    parser.add_argument("--date", default=None, help="Trading date YYYY-MM-DD (default: today ET)")
    parser.add_argument("--post-discord", action="store_true", help="Also post the chart to Discord")
    parser.add_argument("--out", default=None, help="Output PNG path (default: reports/eod_DATE.png)")
    parser.add_argument("--bars-source", default="auto", choices=["auto", "ib", "ibkr", "cache", "yfinance", "none"])
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    settings = load_settings()
    wanted = _parse_date(args.date)
    day_trades, ib_daily_pnl = collect_trades(wanted)
    stats = summarize_trades(day_trades, wanted)
    if ib_daily_pnl is not None:
        stats["ib_daily_pnl"] = ib_daily_pnl
    _attach_nightly_review(stats, wanted)
    bars = collect_bars(wanted, args.bars_source, trades=day_trades)
    path = generate_eod_chart(wanted, bars_by_symbol=bars, trades=day_trades, out_path=args.out, summary=stats)
    print(format_discord_recap(stats, wanted), flush=True)
    print(f"EOD chart: {path}", flush=True)
    if not args.post_discord:
        return 0
    message = format_discord_recap(stats, wanted)
    webhook = resolve_discord_webhook(settings)
    if not webhook:
        print(
            "Discord webhook not configured (set DISCORD_WEBHOOK_URL in .env or discord_webhook_url in settings)",
            flush=True,
        )
        return 1
    if not send_discord_webhook(webhook, path, message, summary=stats, date_value=wanted):
        print("Discord post failed", flush=True)
        return 1
    mark_eod_sent(wanted)
    print("Posted EOD chart to Discord", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
