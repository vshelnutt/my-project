"""Audit today's IBKR fills and realized P&L from the source: IBKR itself.

Read-only, dedicated clientId (IB_AUDIT_CLIENT_ID, default 98). It asks
IBKR for account-wide executions — ``ExecutionFilter`` with the default
clientId=0 means ALL client IDs, so fills placed by the paper trader
(11), TWS, or a manual Emergency Flatten on any client are all listed
with their exact fill prices. It then cross-checks three authoritative
numbers IBKR reports itself:

- FIFO realized P&L computed from yesterday-agnostic raw fills TODAY
  (per contract, using each fill's real price and contract multiplier),
- ``reqPnL`` (dailyPnL / realizedPnL / unrealizedPnL), and
- accountValues tags RealizedPnL / UnrealizedPnL / NetLiquidation.

Usage (compact form):
    ./venv/bin/python audit_today_fills.py [--date YYYY-MM-DD]

``--date`` defaults to today (America/Chicago). If the gateway is
unreachable the script says so and exits 2 — it never invents numbers.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import deque
from datetime import date, datetime
from zoneinfo import ZoneInfo

from config import (
    IB_AUDIT_CLIENT_ID,
    IB_HOST,
    IB_PAPER_PORT,
    TRADE_SYMBOLS,
    display_name,
)

CT = ZoneInfo("America/Chicago")


def _parse_exec_time(value) -> datetime | None:
    """Execution timestamp -> aware CT datetime (naive stamps read as CT)."""
    moment = None
    if isinstance(value, datetime):
        moment = value
    elif value:
        text = str(value).strip()
        for fmt in ("%Y%m%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S%z"):
            try:
                moment = datetime.strptime(text, fmt)
                break
            except ValueError:
                continue
        if moment is None:
            try:
                moment = datetime.fromisoformat(text)
            except ValueError:
                return None
    if moment is None:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=CT)
    return moment.astimezone(CT)


def _clean(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def _fmt_money(value) -> str:
    return "—" if value is None else f"{value:+.2f}"


def fifo_realized(fills: list[dict]) -> dict:
    """Realized P&L + net open qty per contract by FIFO-matching raw fills.

    Fill dicts: side (BUY/SELL), qty (>0), price (fill price),
    multiplier, local_symbol. Returns {local_symbol: {realized, open_qty}}.
    """
    books: dict[str, deque] = {}
    realized: dict[str, float] = {}
    nets: dict[str, float] = {}
    for fill in fills:
        local = fill["local_symbol"]
        book = books.setdefault(local, deque())
        qty = float(fill["qty"])
        price = float(fill["price"])
        multiplier = float(fill.get("multiplier") or 1.0)
        nets[local] = nets.get(local, 0.0) + (qty if fill["side"] == "BUY" else -qty)
        remaining = qty
        while remaining > 0 and book and book[0][0] != fill["side"]:
            _, open_qty, open_price = book[0]
            matched = min(remaining, open_qty)
            if fill["side"] == "BUY":  # closing a short
                pnl = (open_price - price) * matched * multiplier
            else:  # closing a long
                pnl = (price - open_price) * matched * multiplier
            realized[local] = realized.get(local, 0.0) + pnl
            remaining -= matched
            if matched >= open_qty:
                book.popleft()
            else:
                book[0] = (book[0][0], open_qty - matched, open_price)
        if remaining > 0:
            book.append((fill["side"], remaining, price))
    return {
        local: {"realized": round(realized.get(local, 0.0), 2), "open_qty": nets.get(local, 0.0)}
        for local in sorted(set(list(books) + list(nets)))
    }


def audit(for_date: date, client_id: int = IB_AUDIT_CLIENT_ID, port: int = IB_PAPER_PORT, ib=None) -> dict:
    """Query IBKR for one CT date. Raises on connect failure (no fabrication)."""
    from ib_insync import IB, ExecutionFilter

    own_connection = ib is None
    if own_connection:
        ib = IB()
        ib.RequestTimeout = 30
        ib.connect(IB_HOST, port, clientId=int(client_id), timeout=15, readonly=True)
    try:
        accounts = list(ib.managedAccounts())
        account = next((a for a in accounts if str(a).startswith("DU")), accounts[0] if accounts else "")
        fills_raw = ib.reqExecutions(ExecutionFilter())
        if fills_raw is None:
            fills_raw = ib.reqExecutions()

        fills: list[dict] = []
        for fill in fills_raw or []:
            execution = getattr(fill, "execution", fill)
            contract = getattr(fill, "contract", None)
            moment = _parse_exec_time(getattr(execution, "time", None))
            if moment is None or moment.date() != for_date:
                continue
            fills.append(
                {
                    "time_ct": moment,
                    "local_symbol": getattr(contract, "localSymbol", "") or getattr(contract, "symbol", ""),
                    "root": getattr(contract, "symbol", ""),
                    "multiplier": _clean(getattr(contract, "multiplier", None)) or 1.0,
                    # IBKR reports BOT/SLD on executions (not BUY/SELL).
                    "side": {"BOT": "BUY", "SLD": "SELL"}.get(
                        str(getattr(execution, "side", "") or "").upper(),
                        str(getattr(execution, "side", "") or "").upper(),
                    ),
                    "qty": abs(float(getattr(execution, "shares", 0) or 0)),
                    "price": _clean(getattr(execution, "price", None)),
                    "client_id": getattr(execution, "clientId", None),
                    "exec_id": getattr(execution, "execId", None),
                    "order_id": getattr(execution, "orderId", None),
                }
            )
        fills.sort(key=lambda row: row["time_ct"])
        per_contract = fifo_realized(fills)

        pnl_row = None
        for _attempt in range(3):
            # ib_insync auto-subscribes reqPnL at connect; a second
            # reqPnL for the same account asserts. Cancel first.
            if account:
                try:
                    ib.cancelPnL(account)
                except Exception:
                    pass
            candidate = ib.reqPnL(account) if account else None
            if candidate is not None and _clean(getattr(candidate, "dailyPnL", None)) is not None:
                pnl_row = candidate
                break
            pnl_row = candidate
            ib.sleep(1)
        req_pnl = {
            "daily": _clean(getattr(pnl_row, "dailyPnL", None)) if pnl_row else None,
            "realized": _clean(getattr(pnl_row, "realizedPnL", None)) if pnl_row else None,
            "unrealized": _clean(getattr(pnl_row, "unrealizedPnL", None)) if pnl_row else None,
        }

        ib.reqAccountSummary()
        values: dict[str, float] = {}
        for row in ib.accountSummary(account):
            row_account = getattr(row, "account", "") or ""
            if row_account and account and row_account != account:
                continue
            value = _clean(getattr(row, "value", None))
            if getattr(row, "tag", None) and value is not None:
                values[str(row.tag)] = value

        positions = []
        for position in ib.positions():
            if account and getattr(position, "account", "") not in {"", account}:
                continue
            if float(getattr(position, "position", 0) or 0) != 0:
                positions.append(
                    {
                        "local_symbol": getattr(position.contract, "localSymbol", ""),
                        "qty": float(position.position),
                    }
                )
        return {
            "date": for_date.isoformat(),
            "account": account,
            "fills": fills,
            "per_contract": per_contract,
            "req_pnl": req_pnl,
            "account_values": {
                "realized": values.get("RealizedPnL"),
                "unrealized": values.get("UnrealizedPnL"),
                "net_liquidation": values.get("NetLiquidation"),
            },
            "positions": positions,
        }
    finally:
        if own_connection:
            ib.disconnect()


def _print_report(report: dict) -> None:
    print(f"IBKR fills audit — {report['date']} (America/Chicago), account {report['account']}")
    print("Source: reqExecutions(ExecutionFilter clientId=0 = ALL clients) + reqPnL + accountValues")
    print()
    fills = report["fills"]
    print(f"Fills ({len(fills)}):")
    if not fills:
        print("  (none today)")
    for fill in fills:
        stamp = fill["time_ct"].strftime("%H:%M:%S")
        label = display_name(fill["root"]) or fill["root"] or "?"
        price = "—" if fill["price"] is None else f"{fill['price']:.2f}"
        print(
            f"  {stamp} CT  {fill['local_symbol']:<8} ({label:<4}) "
            f"{fill['side']:<4} x{fill['qty']:.0f} @ {price}  "
            f"clientId={fill['client_id']} execId={fill['exec_id']}"
        )
    print()
    print("FIFO realized P&L from those fills:")
    total_fifo = 0.0
    for local, row in report["per_contract"].items():
        root = local.rstrip("FGHJKMNQUVXZ0123456789") or local
        print(f"  {local:<8} realized {_fmt_money(row['realized'])}  net open qty {row['open_qty']:+.0f}")
        total_fifo += row["realized"]
    print(f"  TOTAL FIFO realized (today fills only): {_fmt_money(round(total_fifo, 2))}")
    print()
    # Highlight the QQQ/MNQ flatten leg explicitly.
    qqq = [f for f in fills if (display_name(f["root"]) == "QQQ" or f["root"] == "MNQ")]
    if qqq:
        print(f"QQQ/MNQ fills today ({len(qqq)}):")
        for fill in qqq:
            price = "—" if fill["price"] is None else f"{fill['price']:.2f}"
            print(f"  {fill['time_ct']:%H:%M:%S} {fill['local_symbol']} {fill['side']} x{fill['qty']:.0f} @ {price}")
        for local, row in report["per_contract"].items():
            if local.startswith("MNQ"):
                print(f"  MNQ FIFO realized: {_fmt_money(row['realized'])} (net open {row['open_qty']:+.0f})")
        print()
    req_pnl = report["req_pnl"]
    values = report["account_values"]
    print("IBKR's own account numbers right now:")
    print(f"  reqPnL:        daily={_fmt_money(req_pnl['daily'])} realized={_fmt_money(req_pnl['realized'])} unrealized={_fmt_money(req_pnl['unrealized'])}")
    print(f"  accountValues: RealizedPnL={_fmt_money(values['realized'])} UnrealizedPnL={_fmt_money(values['unrealized'])} NetLiquidation={_fmt_money(values['net_liquidation'])}")
    print()
    total_fifo = round(total_fifo, 2)
    if req_pnl["realized"] is not None:
        diff = round(total_fifo - req_pnl["realized"], 2)
        print(
            f"Cross-check: FIFO gross today {_fmt_money(total_fifo)} vs reqPnL realized "
            f"{_fmt_money(req_pnl['realized'])} → difference {_fmt_money(diff)} (commissions; "
            "IBKR books them in realized, raw-fill FIFO here is gross)"
        )
    if values["realized"] is not None:
        note = (
            "matches IBKR RealizedPnL"
            if abs(total_fifo - values["realized"]) < 0.51
            else "differs from IBKR RealizedPnL — IBKR also books fills from other dates/clients in RealizedPnL; raw fills above are ground truth"
        )
        print(f"Cross-check: FIFO today {_fmt_money(total_fifo)} vs IBKR RealizedPnL {_fmt_money(values['realized'])} → {note}")
    positions = report["positions"]
    print(f"Open positions now: {positions if positions else 'flat (none)'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit today's IBKR fills (reqExecutions) and realized P&L")
    parser.add_argument("--date", default=None, help="CT date YYYY-MM-DD (default: today)")
    parser.add_argument("--client-id", type=int, default=IB_AUDIT_CLIENT_ID)
    parser.add_argument("--port", type=int, default=IB_PAPER_PORT)
    args = parser.parse_args(argv)
    for_date = date.fromisoformat(args.date) if args.date else datetime.now(CT).date()
    try:
        report = audit(for_date, client_id=args.client_id, port=args.port)
    except Exception as exc:
        print(f"AUDIT FAILED: cannot reach IBKR at {IB_HOST}:{args.port} ({type(exc).__name__}: {exc!r})", file=sys.stderr)
        print("No numbers shown — the audit never fabricates fills or P&L.", file=sys.stderr)
        return 2
    _print_report(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
