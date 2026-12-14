"""Opt-in IBKR paper execution for HA-RSI signals.

ENABLE_AUTO_TRADE defaults to False. When it is turned on, orders go to the
paper gateway (port 4002) only. Each entry is a bracket (limit entry, take
profit, stop). A daily loss breach cancels those orders, flattens the
strategy symbols, and stops new entries until the next ET date.
"""

from __future__ import annotations

import logging
import math
import time
from datetime import datetime

import pandas as pd
from ib_insync import Future, IB, LimitOrder

from config import (
    ALLOW_LIVE_ORDERS,
    CME_EXCHANGE,
    ENTRY_OFFSET_DOLLARS,
    FLATTEN_OFFSET_DOLLARS,
    FUTURE_TICK,
    IB_HOST,
    IB_PAPER_CLIENT_ID,
    IB_PAPER_PORT,
    MAX_DAILY_LOSS,
    MAX_OPEN_POSITIONS_PER_SYMBOL,
    MAX_SHARES_PER_TRADE,
    MAX_SIGNAL_AGE_SECONDS,
    ORDER_COOLDOWN_SECONDS,
    ORDER_REF,
    STOP_LOSS_DOLLARS,
    SYMBOLS,
    TAKE_PROFIT_DOLLARS,
    TRADE_SYMBOLS,
    display_name,
)
from data_fetcher import ET
from ib_loop import ensure_event_loop
from settings_store import coerce_settings, load_settings

log = logging.getLogger("scanner.trader")

_DEAD_ORDER = {"Cancelled", "ApiCancelled", "Inactive"}


def loss_limit_breached(daily_pnl: float | None, max_daily_loss: float) -> bool:
    if daily_pnl is None:
        return False
    if isinstance(daily_pnl, float) and math.isnan(daily_pnl):
        return False
    return float(daily_pnl) <= -abs(max_daily_loss)


def round_tick(price: float, tick: float = 0.01) -> float:
    return round(round(float(price) / tick) * tick, 2)


def bracket_prices(
    side: str,
    reference: float,
    stop_dollars: float = STOP_LOSS_DOLLARS,
    target_dollars: float = TAKE_PROFIT_DOLLARS,
    entry_offset: float = ENTRY_OFFSET_DOLLARS,
    tick: float = 0.01,
) -> tuple[float, float, float] | None:
    """Return (limit, take_profit, stop) or None when the geometry is invalid."""
    if reference <= 0 or stop_dollars <= 0 or target_dollars <= 0 or entry_offset < 0 or tick <= 0:
        return None
    if side == "BUY":
        limit = round_tick(reference + entry_offset, tick)
        take = round_tick(reference + target_dollars, tick)
        stop = round_tick(reference - stop_dollars, tick)
        if stop > 0 and stop < reference <= limit < take:
            return limit, take, stop
        return None
    if side == "SELL":
        limit = round_tick(max(tick, reference - entry_offset), tick)
        take = round_tick(reference - target_dollars, tick)
        stop = round_tick(reference + stop_dollars, tick)
        if 0 < take < limit <= reference < stop:
            return limit, take, stop
        return None
    return None


def dollars_from_percent(reference: float, percent: float) -> float:
    """Convert a percent of price into a dollar distance for bracket_prices."""
    return float(reference) * float(percent) / 100.0


def marketable_limit(side: str, reference: float, cushion: float, tick: float = 0.01) -> float | None:
    if reference <= 0 or cushion < 0 or tick <= 0:
        return None
    if side == "BUY":
        return round_tick(reference + cushion, tick)
    if side == "SELL":
        return round_tick(max(tick, reference - cushion), tick)
    return None


def quote_from_cost(avg_cost: float, multiplier) -> float:
    """IBKR stores a futures position cost as price times the contract multiplier."""
    try:
        scale = float(multiplier) if multiplier not in (None, "", "0") else 1.0
    except (TypeError, ValueError):
        scale = 1.0
    if scale <= 0:
        scale = 1.0
    return float(avg_cost or 0) / scale


def route_exchange(now: datetime) -> str:
    """Orders use the CME future that supplied the signal."""
    return CME_EXCHANGE


def front_contract(ib: IB, display: str):
    """Nearest CME expiry for the equity name's futures root."""
    root = SYMBOLS.get(display)
    if not root:
        return None
    try:
        details = ib.reqContractDetails(Future(root, exchange=CME_EXCHANGE, currency="USD"))
    except Exception:
        log.warning("Contract details failed for %s", root, exc_info=True)
        return None
    today = datetime.now(ET).strftime("%Y%m%d")
    live = []
    for item in details or []:
        expiry = item.contract.lastTradeDateOrContractMonth or ""
        if expiry >= today:
            live.append(item.contract)
    if not live:
        return None
    live.sort(key=lambda contract: contract.lastTradeDateOrContractMonth)
    return live[0]


def signal_is_fresh(bar_time, bar_minutes: int, now, max_age_seconds: float) -> bool:
    """True while the bar is forming or has been closed for less than max_age_seconds."""
    if bar_time is None:
        return False
    opened = pd.Timestamp(bar_time)
    if opened.tzinfo is None:
        opened = opened.tz_localize("UTC")
    else:
        opened = opened.tz_convert("UTC")
    current = pd.Timestamp(now)
    if current.tzinfo is None:
        current = current.tz_localize("UTC")
    else:
        current = current.tz_convert("UTC")
    bar_end = opened + pd.Timedelta(minutes=bar_minutes)
    return current <= bar_end + pd.Timedelta(seconds=max_age_seconds)


def guardrail_decision(
    *,
    symbol: str,
    side: str,
    quantity: int,
    max_shares: int,
    position_qty: float,
    pending_entries: int,
    max_positions: int,
    last_order_at: float | None,
    now: float,
    cooldown_seconds: float,
    daily_pnl: float | None,
    max_daily_loss: float,
    halted: bool,
    fresh: bool,
) -> tuple[bool, str]:
    """Deterministic allow/deny. The reason is stable and safe to log."""
    if symbol not in TRADE_SYMBOLS:
        return False, "symbol is not tradable"
    if side not in {"BUY", "SELL"}:
        return False, "side is not BUY or SELL"
    if halted:
        return False, "daily loss halt is active"
    if not fresh:
        return False, "quote is stale"
    if quantity < 1 or quantity > max_shares:
        return False, "order size exceeds max shares per trade"
    if loss_limit_breached(daily_pnl, max_daily_loss):
        return False, "daily loss limit breached"
    if last_order_at is not None and (now - last_order_at) < cooldown_seconds:
        return False, "cooldown active"
    open_slots = (1 if position_qty != 0 else 0) + max(0, pending_entries)
    if open_slots >= max_positions:
        return False, "max open positions reached for symbol"
    if abs(position_qty) + quantity > max_shares * max(1, max_positions):
        return False, "position size cap reached"
    return True, "ok"


def protective_orders_failed(
    parent_status: str,
    parent_filled: float,
    take_profit_status: str,
    stop_status: str,
) -> bool:
    """True when the entry filled and a protective child was rejected."""
    filled = parent_filled > 0 or parent_status == "Filled"
    child_dead = take_profit_status in _DEAD_ORDER or stop_status in _DEAD_ORDER
    return bool(filled and child_dead)


def paper_account(port: int, accounts: list[str]) -> str | None:
    """Paper account id, or None when this gateway must not receive orders."""
    if port == 4001 and not ALLOW_LIVE_ORDERS:
        return None
    paper = [account for account in accounts if account.upper().startswith(("DU", "DF"))]
    if paper:
        return paper[0]
    if ALLOW_LIVE_ORDERS and accounts:
        return accounts[0]
    return None


def intent_from_alert(alert: dict) -> tuple[str, str] | None:
    symbol = alert.get("symbol")
    direction = alert.get("direction")
    if symbol not in TRADE_SYMBOLS:
        return None
    if direction == "LONG":
        return symbol, "BUY"
    if direction == "SHORT":
        return symbol, "SELL"
    return None


class PaperTrader:
    def __init__(self):
        self.ib: IB | None = None
        self.account: str | None = None
        self.connected = False
        self._pnl = None
        self._halted = False
        self._halt_day = None
        self._cooldown: dict[tuple[str, str], float] = {}
        self._batch_pending: set[str] = set()
        self._next_connect_attempt = 0.0
        self._logged_disabled = False
        self._logged_pnl_gap = False
        self._journal: list[dict] = []
        self._max_shares = MAX_SHARES_PER_TRADE
        self._max_loss = MAX_DAILY_LOSS
        self._stop_pct = 0.10
        self._target_pct = 0.20
        self._enabled = False

    def process(self, alerts: list[dict], now: datetime | None = None, settings: dict | None = None) -> list[str]:
        """Apply guardrails and, when enabled, submit brackets. Returns log lines.

        Settings are read on each call. Turning auto-trade off does not touch
        the market-data connection. This method does not connect while the
        flag is off.
        """
        active = load_settings() if settings is None else coerce_settings(settings)
        self._enabled = bool(active["ENABLE_AUTO_TRADE"])
        if not self._enabled:
            if self.connected:
                self.shutdown()
            if not self._logged_disabled:
                log.info("Auto-trade is off (ENABLE_AUTO_TRADE = False). No orders will be sent.")
                self._logged_disabled = True
            return []

        self._logged_disabled = False
        self._max_shares = int(active["MAX_SHARES_PER_TRADE"])
        self._max_loss = float(active["MAX_DAILY_LOSS"])
        self._stop_pct = float(active["STOP_LOSS_PCT"])
        self._target_pct = float(active["TAKE_PROFIT_PCT"])

        current = now or datetime.now(ET)
        self._roll_halt_day(current)
        if not self._ensure_connected():
            return self._record(["paper gateway unavailable; entries skipped"])

        assert self.ib is not None
        self.ib.sleep(0.2)
        pnl = self._daily_pnl()
        if loss_limit_breached(pnl, self._max_loss):
            self._trip(f"daily PnL {pnl:.2f} breached -{self._max_loss:.2f}")
            return self._record(["kill switch: daily loss limit breached"])

        if self._halted:
            self._flatten_positions(current)
            return self._record(["trading halted for the ET session"])

        self._batch_pending.clear()
        actions: list[str] = []
        for alert in alerts:
            parsed = intent_from_alert(alert)
            if parsed is None:
                continue
            symbol, side = parsed
            line = self._consider(symbol, side, alert, current, pnl)
            if line:
                actions.append(line)
        return self._record(actions)

    def emergency_flatten(self, now: datetime | None = None) -> list[str]:
        """Flatten strategy positions on the paper gateway only.

        Used by the dashboard button. Never opens the live data port.
        """
        current = now or datetime.now(ET)
        if not self._ensure_connected():
            return self._record(["flatten not sent: paper gateway unavailable"])
        self._cancel_our_orders()
        held = list(self._positions())
        if not held:
            return self._record(["flatten: no open paper positions"])
        self._flatten_positions(current)
        return self._record([f"flatten sent for {', '.join(held)}"])

    def snapshot(self) -> dict:
        """Paper P&L, positions, and the local fill log. Safe when disconnected."""
        connected = bool(self.connected and self.ib is not None and self.ib.isConnected())
        positions: list[dict] = []
        pnl = None
        account = self.account if connected else None
        if connected:
            try:
                positions = self._position_rows()
                pnl = self._daily_pnl()
            except Exception:
                log.warning("Paper snapshot failed", exc_info=True)
                connected = False
                account = None
        if connected:
            status = "connected"
        elif self._enabled:
            status = "paper gateway unavailable"
        else:
            status = "auto-trade off"
        return {
            "connected": connected,
            "account": account,
            "daily_pnl": None if pnl is None else round(float(pnl), 2),
            "positions": positions,
            "halted": self._halted,
            "fills": list(self._journal[-40:]),
            "status": status,
        }

    def _record(self, lines: list[str]) -> list[str]:
        stamp = datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S ET")
        for line in lines:
            self._journal.append({"time": stamp, "text": line})
        del self._journal[:-40]
        return lines

    def _position_rows(self) -> list[dict]:
        assert self.ib is not None
        rows = []
        for position in self.ib.positions():
            if self.account and position.account not in {"", self.account}:
                continue
            symbol = display_name(position.contract.symbol)
            if symbol in TRADE_SYMBOLS and position.position != 0:
                rows.append(
                    {
                        "symbol": symbol,
                        "qty": float(position.position),
                        "avg_cost": round(quote_from_cost(position.avgCost, position.contract.multiplier), 2),
                    }
                )
        return rows

    def shutdown(self):
        if self.ib is not None and self.ib.isConnected():
            if self.account and self._pnl is not None:
                try:
                    self.ib.cancelPnL(self.account)
                except Exception:
                    log.debug("cancelPnL failed", exc_info=True)
            self.ib.disconnect()
        self.connected = False

    def _ensure_connected(self) -> bool:
        if self.connected and self.ib is not None and self.ib.isConnected() and self.account:
            return True
        if time.monotonic() < self._next_connect_attempt:
            return False
        self._next_connect_attempt = time.monotonic() + 30
        try:
            ensure_event_loop()
            if self.ib is None:
                self.ib = IB()
                self.ib.RequestTimeout = 20
            if self.ib.isConnected():
                self.ib.disconnect()
            self.ib.connect(
                IB_HOST,
                IB_PAPER_PORT,
                clientId=IB_PAPER_CLIENT_ID,
                timeout=10,
                readonly=False,
            )
            account = paper_account(IB_PAPER_PORT, list(self.ib.managedAccounts()))
            if account is None:
                log.error(
                    "Refusing orders on %s:%s. No paper DU/DF account "
                    "(ALLOW_LIVE_ORDERS is false).",
                    IB_HOST,
                    IB_PAPER_PORT,
                )
                self.ib.disconnect()
                self.connected = False
                return False
            self.account = account
            self._pnl = self.ib.reqPnL(account)
            self.ib.sleep(1.0)
            self.connected = True
            self._logged_pnl_gap = False
            log.info("Paper trading connected %s:%s account %s", IB_HOST, IB_PAPER_PORT, account)
            return True
        except Exception as exc:
            log.warning("Paper gateway %s:%s unavailable (%s)", IB_HOST, IB_PAPER_PORT, exc)
            self.connected = False
            return False

    def _daily_pnl(self) -> float | None:
        if self._pnl is None:
            return None
        value = self._pnl.dailyPnL
        if value is None or (isinstance(value, float) and math.isnan(value)):
            if not self._logged_pnl_gap:
                log.warning("Account daily PnL is not available yet; loss kill switch waits for it")
                self._logged_pnl_gap = True
            return None
        self._logged_pnl_gap = False
        return float(value)

    def _roll_halt_day(self, now: datetime):
        today = now.astimezone(ET).date() if now.tzinfo else now.date()
        if self._halted and self._halt_day is not None and today != self._halt_day:
            log.info("New ET date; daily loss halt cleared")
            self._halted = False
            self._halt_day = None

    def _positions(self) -> dict[str, float]:
        assert self.ib is not None
        held: dict[str, float] = {}
        for position in self.ib.positions():
            if self.account and position.account not in {"", self.account}:
                continue
            symbol = display_name(position.contract.symbol)
            if symbol in TRADE_SYMBOLS and position.position != 0:
                held[symbol] = float(position.position)
        return held

    def _pending_counts(self) -> dict[str, int]:
        assert self.ib is not None
        counts = {symbol: 0 for symbol in TRADE_SYMBOLS}
        for trade in self.ib.openTrades():
            order = trade.order
            if order.orderRef != ORDER_REF or order.parentId:
                continue
            if trade.isDone():
                continue
            symbol = display_name(trade.contract.symbol)
            if symbol in counts:
                counts[symbol] += 1
        return counts

    def _consider(self, symbol: str, side: str, alert: dict, now: datetime, pnl: float | None) -> str | None:
        reference = alert.get("reference_price")
        if reference:
            root = SYMBOLS.get(symbol, "")
            prices = bracket_prices(
                side,
                float(reference),
                stop_dollars=dollars_from_percent(float(reference), self._stop_pct),
                target_dollars=dollars_from_percent(float(reference), self._target_pct),
                tick=FUTURE_TICK.get(root, 0.01),
            )
        else:
            prices = None
        fresh = signal_is_fresh(alert.get("bar_time"), 1, now, MAX_SIGNAL_AGE_SECONDS)
        position_qty = self._positions().get(symbol, 0.0)
        pending = self._pending_counts().get(symbol, 0)
        if symbol in self._batch_pending:
            pending += 1
        allowed, reason = guardrail_decision(
            symbol=symbol,
            side=side,
            quantity=self._max_shares,
            max_shares=self._max_shares,
            position_qty=position_qty,
            pending_entries=pending,
            max_positions=MAX_OPEN_POSITIONS_PER_SYMBOL,
            last_order_at=self._cooldown.get((symbol, side)),
            now=time.monotonic(),
            cooldown_seconds=ORDER_COOLDOWN_SECONDS,
            daily_pnl=pnl,
            max_daily_loss=self._max_loss,
            halted=self._halted,
            fresh=fresh,
        )
        if not allowed:
            log.info("Skip %s %s: %s", symbol, side, reason)
            return f"skip {symbol} {side}: {reason}"
        if prices is None:
            log.info("Skip %s %s: no valid bracket from ref %s", symbol, side, reference)
            return f"skip {symbol} {side}: invalid bracket"
        # Reserve the slot before the next alert in this same scan can duplicate it.
        self._cooldown[(symbol, side)] = time.monotonic()
        self._batch_pending.add(symbol)
        return self._submit_bracket(symbol, side, prices, now)

    def _submit_bracket(self, symbol: str, side: str, prices: tuple[float, float, float], now: datetime) -> str:
        assert self.ib is not None
        limit, take, stop = prices
        exchange = route_exchange(now)
        contract = front_contract(self.ib, symbol)
        if contract is None:
            return f"skip {symbol} {side}: {exchange} contract unavailable"

        parent, take_profit, stop_loss = self.ib.bracketOrder(
            side, self._max_shares, limit, take, stop
        )
        for order in (parent, take_profit, stop_loss):
            order.outsideRth = True
            order.tif = "GTC"
            order.orderRef = ORDER_REF
            order.account = self.account or ""

        trades = [self.ib.placeOrder(contract, order) for order in (parent, take_profit, stop_loss)]
        self.ib.sleep(1.0)
        parent_trade, take_trade, stop_trade = trades
        log.info(
            "Bracket %s %s %s qty=%s limit=%s tp=%s stop=%s status=%s",
            exchange,
            side,
            symbol,
            self._max_shares,
            limit,
            take,
            stop,
            parent_trade.orderStatus.status,
        )
        if protective_orders_failed(
            parent_trade.orderStatus.status,
            parent_trade.orderStatus.filled,
            take_trade.orderStatus.status,
            stop_trade.orderStatus.status,
        ):
            log.error("Protective orders rejected for %s; flattening", symbol)
            self._flatten_symbol(symbol, now)
            return f"flattened {symbol}: protective orders rejected"
        return (
            f"submitted {side} {symbol} {self._max_shares}@{limit} "
            f"tp={take} stop={stop} via {exchange}"
        )

    def _trip(self, reason: str):
        log.error("KILL SWITCH: %s", reason)
        self._halted = True
        self._halt_day = datetime.now(ET).date()
        self._cancel_our_orders()
        self._flatten_positions(datetime.now(ET))

    def _cancel_our_orders(self):
        if self.ib is None or not self.ib.isConnected():
            return
        for trade in list(self.ib.openTrades()):
            if trade.order.orderRef != ORDER_REF or trade.isDone():
                continue
            try:
                self.ib.cancelOrder(trade.order)
            except Exception:
                log.warning("Cancel failed for order %s", trade.order.orderId, exc_info=True)
        self.ib.sleep(0.3)

    def _flatten_positions(self, now: datetime):
        for symbol in list(self._positions()):
            self._flatten_symbol(symbol, now)

    def _flatten_symbol(self, symbol: str, now: datetime):
        if self.ib is None or not self.ib.isConnected():
            return
        self._cancel_our_orders()
        quantity = self._positions().get(symbol, 0.0)
        if quantity == 0:
            return
        side = "SELL" if quantity > 0 else "BUY"
        reference = self._reference_price(symbol, quantity)
        root = SYMBOLS.get(symbol, "")
        tick = FUTURE_TICK.get(root, 0.01)
        limit = marketable_limit(side, reference, max(FLATTEN_OFFSET_DOLLARS, reference * 0.005), tick)
        if limit is None:
            log.error("Cannot flatten %s; no reference price", symbol)
            return
        contract = front_contract(self.ib, symbol)
        if contract is None:
            log.error("Cannot flatten %s; contract qualify failed", symbol)
            return
        order = LimitOrder(side, abs(int(quantity)), limit)
        order.outsideRth = True
        order.tif = "GTC"
        order.orderRef = ORDER_REF
        order.account = self.account or ""
        self.ib.placeOrder(contract, order)
        log.error("Flatten %s %s %s @ %s", side, abs(int(quantity)), symbol, limit)
        self.ib.sleep(0.5)

    def _reference_price(self, symbol: str, quantity: float) -> float:
        assert self.ib is not None
        for position in self.ib.positions():
            if display_name(position.contract.symbol) == symbol and position.avgCost:
                return quote_from_cost(position.avgCost, position.contract.multiplier)
        return 0.0
