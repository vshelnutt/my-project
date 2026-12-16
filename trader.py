"""Opt-in IBKR paper execution for HA-RSI signals.

ENABLE_AUTO_TRADE defaults to False. When it is turned on, orders go to the
paper gateway (port 4002) only. An entry needs a triple-timeframe RSI
direction and a confluence score of at least 2 out of 4. Each entry uses
the configured order quantity (3 contracts by default) split into three
legs: 1 contract at TP1 (half target), 1 at TP2 (full target), and
1 runner. One fixed hard stop protects every remaining contract until
BOTH TP1 and TP2 have filled; no trailing stop is attached on entry or
after TP1 alone. Only once both TPs filled and a runner remains is the
fixed stop cancelled and a TRAIL (TRAIL_PCT of entry) placed on the
runner. With order_qty < 3 there is no runner, so no trail is ever
placed. A daily loss breach cancels those orders, flattens the strategy
symbols, and stops new entries until the next ET date.

Strict flat-before-reentry lock: no new entry is submitted while the
target symbol (or, when max_concurrent_positions == 1, any symbol) has
a non-zero live/internal position or any working order at IBKR. The
per-symbol post-exit cooldown starts only when the final contract has
closed and the live position is verified at 0.
"""

from __future__ import annotations

import json
import logging
import math
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from ib_insync import IB, LimitOrder, Order, StopOrder

from config import (
    ALLOW_LIVE_ORDERS,
    CME_EXCHANGE,
    CONFLUENCE_MIN_SCORE,
    ENTRY_OFFSET_DOLLARS,
    ENTRY_OFFSET_TICKS,
    FLATTEN_OFFSET_DOLLARS,
    FUTURE_MULTIPLIER,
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
    ROLLOVER_DAYS_BEFORE_EXPIRY,
    STOP_LOSS_DOLLARS,
    SYMBOLS,
    TAKE_PROFIT_DOLLARS,
    TRAIL_PCT,
    TRADE_SYMBOLS,
    display_name,
)
from data_fetcher import ET, contract_label, resolve_front_contract
from ib_loop import ensure_event_loop
from settings_store import ROOT, coerce_settings, hhmm_minutes, load_settings

log = logging.getLogger("scanner.trader")

_DEAD_ORDER = {"Cancelled", "ApiCancelled", "Inactive"}
CT = ZoneInfo("America/Chicago")
TRADE_JOURNAL_PATH = ROOT / "trade_journal.json"
COOLDOWN_STATE_PATH = ROOT / "cooldown_state.json"
_SYMBOL_ORDER = {symbol: index for index, symbol in enumerate(TRADE_SYMBOLS)}
def runner_remaining(total: int, tp1_filled: bool, tp2_filled: bool) -> int:
    """Runner contracts left after both TP fills (qty 3 -> 1, qty < 3 -> 0)."""
    if not (tp1_filled and tp2_filled):
        return 0
    return int(split_take_profit_quantities(total)[2])


def trailing_allowed(total: int, tp1_filled: bool, tp2_filled: bool) -> bool:
    """True only after BOTH TP1 and TP2 filled with a runner still open."""
    return runner_remaining(total, tp1_filled, tp2_filled) > 0


# Runner trailing distance (percent of entry); armed only after TP1+TP2 fill.
DEFAULT_TRAIL_PCT = float(TRAIL_PCT)


def loss_limit_breached(daily_pnl: float | None, max_daily_loss: float) -> bool:
    if daily_pnl is None:
        return False
    if isinstance(daily_pnl, float) and math.isnan(daily_pnl):
        return False
    return float(daily_pnl) <= -abs(max_daily_loss)


def round_tick(price: float, tick: float = 0.01) -> float:
    return round(round(float(price) / tick) * tick, 2)


def entry_offset_dollars(tick: float, ticks: int = ENTRY_OFFSET_TICKS) -> float:
    """Tick-based entry offset: ``ticks`` ticks rounded to the contract tick."""
    if tick <= 0 or ticks < 0:
        return 0.0
    return round_tick(float(ticks) * float(tick), float(tick))


# Alias with a name that reads as a price.
entry_offset_for_tick = entry_offset_dollars


def confluence_ok(alert: dict, minimum: int = CONFLUENCE_MIN_SCORE) -> bool:
    """True only when the alert carries a confluence score >= minimum (2)."""
    try:
        score = alert.get("score")
    except AttributeError:
        return False
    if score is None:
        return False
    try:
        return int(score) >= int(minimum)
    except (TypeError, ValueError):
        try:
            return float(score) >= float(minimum)
        except (TypeError, ValueError):
            return False


def bracket_prices(
    side: str,
    reference: float,
    stop_dollars: float = STOP_LOSS_DOLLARS,
    target_dollars: float = TAKE_PROFIT_DOLLARS,
    entry_offset: float | None = None,
    tick: float = 0.01,
    entry_offset_ticks: int = ENTRY_OFFSET_TICKS,
) -> tuple[float, float, float] | None:
    """Return (limit, take_profit, stop) or None when the geometry is invalid.

    The entry offset defaults to ``entry_offset_ticks`` ticks (2 by default)
    instead of a flat dollar amount, so MES/MNQ orders are marketable.
    """
    if entry_offset is None:
        entry_offset = entry_offset_dollars(tick, entry_offset_ticks)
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


def scaled_bracket_prices(
    side: str,
    reference: float,
    stop_dollars: float = STOP_LOSS_DOLLARS,
    target_dollars: float = TAKE_PROFIT_DOLLARS,
    entry_offset: float | None = None,
    tick: float = 0.01,
    entry_offset_ticks: int = ENTRY_OFFSET_TICKS,
) -> tuple[float, float, float, float] | None:
    """Return (limit, tp1, tp2, stop) for the scaled exit.

    TP1 is at 0.5 * target, TP2 at 1.0 * target, and the stop is the single
    fixed hard stop for all contracts. It stays in place (resized down as
    TPs fill) until BOTH TP1 and TP2 have filled; only then is it replaced
    by a trailing stop on the runner. No trailing stop exists before that.
    """
    if entry_offset is None:
        entry_offset = entry_offset_dollars(tick, entry_offset_ticks)
    if reference <= 0 or stop_dollars <= 0 or target_dollars <= 0 or entry_offset < 0 or tick <= 0:
        return None
    if side == "BUY":
        limit = round_tick(reference + entry_offset, tick)
        tp1 = round_tick(reference + 0.5 * target_dollars, tick)
        tp2 = round_tick(reference + target_dollars, tick)
        stop = round_tick(reference - stop_dollars, tick)
        if stop > 0 and stop < reference <= limit < tp1 < tp2:
            return limit, tp1, tp2, stop
        return None
    if side == "SELL":
        limit = round_tick(max(tick, reference - entry_offset), tick)
        tp1 = round_tick(reference - 0.5 * target_dollars, tick)
        tp2 = round_tick(reference - target_dollars, tick)
        stop = round_tick(reference + stop_dollars, tick)
        if 0 < tp2 < tp1 < limit <= reference < stop:
            return limit, tp1, tp2, stop
        return None
    return None


def split_take_profit_quantities(total: int) -> tuple[int, int, int]:
    """(tp1_qty, tp2_qty, runner_qty). For 3 contracts this is (1, 1, 1)."""
    total = int(total)
    if total <= 0:
        return 0, 0, 0
    if total == 1:
        return 1, 0, 0
    if total == 2:
        return 1, 1, 0
    return 1, 1, total - 2


def stop_quantity_after_fills(total: int, tp1_filled: bool, tp2_filled: bool) -> int:
    """Stop quantity still needed after each TP fills (3 -> 2 -> 1)."""
    tp1_qty, tp2_qty, _runner = split_take_profit_quantities(total)
    remaining = int(total)
    if tp1_filled:
        remaining -= tp1_qty
    if tp2_filled:
        remaining -= tp2_qty
    return max(0, remaining)


def breakeven_price(entry_price: float, tick: float = 0.01) -> float:
    return round_tick(entry_price, tick)


def trailing_amount(entry_price: float, trail_pct: float, tick: float = 0.01) -> float:
    """Trailing distance: trail_pct of entry, rounded to tick, at least 1 tick."""
    if entry_price <= 0 or trail_pct <= 0 or tick <= 0:
        return round_tick(tick, tick)
    return max(round_tick(float(entry_price) * float(trail_pct) / 100.0, tick), round_tick(tick, tick))


def next_trailing_stop(
    entry_side: str,
    current_stop: float,
    best_price: float,
    trail_amount: float,
    tick: float = 0.01,
) -> float:
    """Ratchet a trailing stop in favour of the trade; it never moves back."""
    if entry_side == "BUY":
        candidate = round_tick(float(best_price) - float(trail_amount), tick)
        return max(float(current_stop), candidate)
    if entry_side == "SELL":
        candidate = round_tick(float(best_price) + float(trail_amount), tick)
        return min(float(current_stop), candidate)
    return float(current_stop)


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


def front_contract(
    ib: IB, display: str, rollover_days: int = ROLLOVER_DAYS_BEFORE_EXPIRY
):
    """Front-month CME contract for the equity name's futures root.

    Delegates to ``data_fetcher.resolve_front_contract`` so order routing
    pins the exact same expiry (localSymbol) as market-data fetching,
    including the shared rollover buffer: with the default
    ``ROLLOVER_DAYS_BEFORE_EXPIRY`` (4), both data and orders roll from
    Dec Z6 to Mar H7 four days before the December expiry.
    """
    root = SYMBOLS.get(display)
    if not root:
        return None
    return resolve_front_contract(ib, root, CME_EXCHANGE, rollover_days=rollover_days)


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
    score: int | float | None = None,
    confluence_min: int = CONFLUENCE_MIN_SCORE,
    max_concurrent_positions: int | None = None,
    concurrent_positions: int = 0,
    rth_open: bool = True,
    exit_cooldown_active: bool = False,
    exit_cooldown_kind: str | None = None,
    flat_block_reason: str | None = None,
) -> tuple[bool, str]:
    """Deterministic allow/deny. The reason is stable and safe to log."""
    if symbol not in TRADE_SYMBOLS:
        return False, "symbol is not tradable"
    if side not in {"BUY", "SELL"}:
        return False, "side is not BUY or SELL"
    if score is None or float(score) < float(confluence_min):
        return False, "confluence score below 2"
    if halted:
        return False, "daily loss halt is active"
    if not fresh:
        return False, "quote is stale"
    if not rth_open:
        return False, "outside RTH entry window"
    if exit_cooldown_active:
        kind = exit_cooldown_kind or "exit"
        return False, f"cooldown active after {kind}"
    if flat_block_reason:
        return False, flat_block_reason
    if max_concurrent_positions is not None and int(concurrent_positions) >= int(max_concurrent_positions):
        return False, "max concurrent positions reached"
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


# --- Smart anti-overtrading: RTH window, asymmetric cooldowns, arbitrator ---


def parse_hhmm(value) -> tuple[int, int] | None:
    """(hour, minute) for an ``HH:MM`` string, or None when invalid/empty."""
    minutes = hhmm_minutes(value)
    if minutes is None:
        return None
    return divmod(minutes, 60)


def in_entry_window(now: datetime, start: str | None = "08:45", end: str | None = "14:55", tz=None) -> bool:
    """True inside the configurable RTH entry window (America/Chicago).

    Minute granularity, inclusive at both ends: 08:45 is in, 08:44 is out,
    14:55 is in, 14:56 is out. An empty bound disables the filter.
    """
    zone = tz or CT
    start_min = hhmm_minutes(start) if start else None
    end_min = hhmm_minutes(end) if end else None
    if start_min is None or end_min is None:
        return True
    current = now.astimezone(zone) if now.tzinfo else now.replace(tzinfo=zone)
    minute = current.hour * 60 + current.minute
    if start_min <= end_min:
        return start_min <= minute <= end_min
    return minute >= start_min or minute <= end_min


is_in_rth_window = in_entry_window
within_entry_window = in_entry_window
entry_window_open = in_entry_window


def classify_exit(pnl: float | None) -> str:
    """``loss`` for a losing exit (pnl < 0), otherwise ``win`` (scratch counts as win)."""
    try:
        value = float(pnl)
    except (TypeError, ValueError):
        return "loss"
    return "loss" if value < 0 else "win"


exit_was_loss = lambda pnl: classify_exit(pnl) == "loss"  # noqa: E731


def cooldown_seconds_for_exit(pnl: float | None, loss_minutes: float = 20, win_minutes: float = 5) -> float:
    """Asymmetric cooldown: longer after a loss than after a win."""
    minutes = float(loss_minutes if classify_exit(pnl) == "loss" else win_minutes)
    return max(0.0, minutes) * 60.0


cooldown_seconds_for_pnl = cooldown_seconds_for_exit
cooldown_for_exit = cooldown_seconds_for_exit


def cooldown_until(exit_at: datetime, pnl: float | None, loss_minutes: float = 20, win_minutes: float = 5) -> datetime:
    return exit_at + timedelta(seconds=cooldown_seconds_for_exit(pnl, loss_minutes, win_minutes))


def _rsi_values_from_row(row) -> list[float]:
    if not isinstance(row, dict):
        return []
    rsi = row.get("rsi") if isinstance(row.get("rsi"), dict) else row
    values = []
    for key in (1, "1", 3, "3", 5, "5"):
        if key in rsi and rsi.get(key) is not None:
            try:
                values.append(float(rsi[key]))
            except (TypeError, ValueError):
                pass
    return values


def rsi_extremity(direction: str | None, rsi_values, oversold: float = 30.0, overbought: float = 70.0) -> float:
    """Distance beyond the threshold. Larger is stronger; missing data is weakest."""
    values = [float(value) for value in rsi_values if value is not None]
    if direction not in ("LONG", "SHORT") or not values:
        return float("-inf")
    if direction == "LONG":
        return float(oversold) - min(values)
    return max(values) - float(overbought)


def extremity_from_alert(alert: dict, oversold: float = 30.0, overbought: float = 70.0) -> float:
    """HA-RSI extremity carried on the alert itself (per-symbol RSI fields)."""
    symbol = str(alert.get("symbol") or "").upper()
    key = {"SPY": "spy_rsi", "QQQ": "qqq_rsi", "IWM": "iwm_rsi"}.get(symbol)
    values = []
    if isinstance(alert.get("rsi"), dict):
        values = _rsi_values_from_row(alert)
    if not values and key:
        raw = alert.get(key)
        if isinstance(raw, dict):
            values = _rsi_values_from_row({"rsi": raw})
        elif raw is not None:
            values = [raw]
    if not values:
        for name in ("rsi_1m", "rsi1", "rsi_3m", "rsi3", "rsi_5m", "rsi5"):
            if alert.get(name) is not None:
                values.append(alert[name])
    return rsi_extremity(alert.get("direction"), values, oversold, overbought)


signal_strength = extremity_from_alert
rsi_strength = rsi_extremity


def _settings_value(settings: dict | None, *keys: str, default=None):
    if not settings:
        return default
    for key in keys:
        if key in settings and settings[key] is not None:
            return settings[key]
    return default


def _rsi_map_from_rows(rows) -> dict[str, list[float]]:
    mapping: dict[str, list[float]] = {}
    if isinstance(rows, dict):
        for symbol, row in rows.items():
            values = _rsi_values_from_row(row)
            if values:
                mapping[str(symbol).upper()] = values
        return mapping
    for row in rows or []:
        if isinstance(row, dict) and row.get("symbol"):
            values = _rsi_values_from_row(row)
            if values:
                mapping[str(row["symbol"]).upper()] = values
    return mapping


def rank_signals(alerts: list[dict], rows=None, settings: dict | None = None) -> list[dict]:
    """Rank qualifying signals strongest HA-RSI extreme first.

    Longs rank by lowest HA-RSI (furthest below oversold first); shorts by
    highest HA-RSI. Ties break on confluence score, then SPY/QQQ/IWM order.
    """
    active = coerce_settings(settings) if settings is not None else coerce_settings({})
    oversold = float(active.get("RSI_OVERSOLD", 30))
    overbought = float(active.get("RSI_OVERBOUGHT", 70))
    by_symbol = _rsi_map_from_rows(rows)

    def key(alert: dict):
        symbol = str(alert.get("symbol") or "").upper()
        if symbol in by_symbol:
            strength = rsi_extremity(alert.get("direction"), by_symbol[symbol], oversold, overbought)
        else:
            strength = extremity_from_alert(alert, oversold, overbought)
        try:
            score = float(alert.get("score") or 0)
        except (TypeError, ValueError):
            score = 0.0
        return (strength, score, -_SYMBOL_ORDER.get(symbol, 99))

    return sorted(alerts or [], key=key, reverse=True)


def select_best_signals(
    alerts: list[dict],
    rows=None,
    settings: dict | None = None,
    max_concurrent: int | None = None,
) -> list[dict]:
    """Top ``max_concurrent`` ranked signals (default 1: single best signal only)."""
    if max_concurrent is None:
        raw = _settings_value(
            settings, "max_concurrent_positions", "MAX_CONCURRENT_POSITIONS", default=1
        )
        try:
            max_concurrent = int(raw)
        except (TypeError, ValueError):
            max_concurrent = 1
    limit = max(0, int(max_concurrent))
    if limit == 0:
        return []
    return rank_signals(alerts, rows, settings)[:limit]


arbitrate_signals = select_best_signals
pick_best_signals = select_best_signals
best_signals = select_best_signals


def futures_pnl(symbol: str, side: str, entry_price: float, exit_price: float, qty: float) -> float:
    """Realized dollars for a scaled micro-futures exit."""
    root = SYMBOLS.get(symbol, symbol)
    multiplier = float(FUTURE_MULTIPLIER.get(root, 1.0))
    direction = 1.0 if str(side).upper() in ("BUY", "LONG") else -1.0
    return direction * (float(exit_price) - float(entry_price)) * float(qty) * multiplier


def _read_json_list(path: Path) -> list:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return []
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict) and isinstance(raw.get("trades"), list):
        return raw["trades"]
    return []


def _write_json_list(path: Path, payload: list) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(target)


class PaperTrader:
    def __init__(self, journal_path: Path | None = None, cooldown_path: Path | None = None):
        self.ib: IB | None = None
        self.account: str | None = None
        self.connected = False
        self._pnl = None
        self._halted = False
        self._halt_day = None
        self._halt_logged = False
        self._cooldown: dict[tuple[str, str], float] = {}
        self._batch_pending: set[str] = set()
        self._next_connect_attempt = 0.0
        self._logged_disabled = False
        self._logged_pnl_gap = False
        self._journal: list[dict] = []
        self._max_shares = MAX_SHARES_PER_TRADE
        self._max_loss = MAX_DAILY_LOSS
        self._stop_pct = 0.12
        self._target_pct = 0.24
        self._trail_pct = DEFAULT_TRAIL_PCT
        self._enabled = False
        # Smart anti-overtrading settings (refreshed from settings.json each cycle).
        self._max_concurrent = 1
        self._cooldown_loss_minutes = 20.0
        self._cooldown_win_minutes = 5.0
        self._rth_start = "08:45"
        self._rth_end = "14:55"
        self._journal_path = Path(journal_path) if journal_path is not None else TRADE_JOURNAL_PATH
        self._cooldown_path = Path(cooldown_path) if cooldown_path is not None else COOLDOWN_STATE_PATH
        self._trades: list[dict] = _read_json_list(self._journal_path)
        self._exit_cooldowns: dict[str, dict] = {}
        self._load_exit_cooldowns()
        # Live scaled brackets keyed by equity label, for TP/trailing management.
        self._scaled_positions: dict[str, dict] = {}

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
        try:
            self._trail_pct = float(active.get("TRAIL_PCT", active.get("trail_pct", DEFAULT_TRAIL_PCT)))
        except (TypeError, ValueError):
            self._trail_pct = DEFAULT_TRAIL_PCT
        if self._trail_pct <= 0:
            self._trail_pct = DEFAULT_TRAIL_PCT
        try:
            self._max_concurrent = int(active.get("MAX_CONCURRENT_POSITIONS", 1))
        except (TypeError, ValueError):
            self._max_concurrent = 1
        self._cooldown_loss_minutes = float(active.get("COOLDOWN_LOSS_MINUTES", 20))
        self._cooldown_win_minutes = float(active.get("COOLDOWN_WIN_MINUTES", 5))
        self._rth_start = str(active.get("RTH_START_CT", "08:45") or "")
        self._rth_end = str(active.get("RTH_END_CT", "14:55") or "")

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
            # Log the halt once per episode. process() runs every scan
            # cycle (~1 min), so recording it each time floods the Paper
            # Trade Log and pushes real fills out of the capped journal.
            if self._halt_logged:
                return []
            self._halt_logged = True
            return self._record(["trading halted for the ET session"])
        self._halt_logged = False

        # Disconnect check: a dropped socket cannot manage runners.
        if not self._is_connected():
            self.connected = False
            return self._record(["paper gateway disconnected; entries skipped"])

        self._batch_pending.clear()
        actions: list[str] = []
        actions.extend(self._manage_scaled_exits(current))
        # Start any deferred post-exit cooldown whose trade is now verified
        # flat at IBKR (e.g. a flatten that filled between cycles).
        self._reconcile_closed_trade_cooldowns(current)
        # Single best-signal arbitrator: correlated index signals in one cycle
        # collapse to the strongest HA-RSI extreme (top max_concurrent).
        alerts = select_best_signals(alerts, settings=active, max_concurrent=self._max_concurrent)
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
        cooldowns = {}
        for symbol, row in self._exit_cooldowns.items():
            remaining = self.cooldown_remaining_seconds(symbol)
            if remaining > 0:
                cooldowns[symbol] = {
                    "kind": row.get("kind"),
                    "until": row.get("until"),
                    "remaining_seconds": round(remaining, 1),
                    "pnl": row.get("pnl"),
                }
        return {
            "connected": connected,
            "account": account,
            "daily_pnl": None if pnl is None else round(float(pnl), 2),
            "positions": positions,
            "halted": self._halted,
            "fills": list(self._journal[-40:]),
            "status": status,
            "cooldowns": cooldowns,
            "max_concurrent_positions": self._max_concurrent,
        }

    def _record(self, lines: list[str]) -> list[str]:
        stamp = datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S ET")
        for line in lines:
            # Never store the same line twice in a row: repeated cycle
            # notices (halt, skips) would otherwise evict real fills
            # from the 40-entry Paper Trade Log.
            if self._journal and self._journal[-1].get("text") == line:
                continue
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
        # On disconnect, drop local trailing state; live child orders share
        # ORDER_REF and are cancelled by flatten/kill-switch while connected.
        self._scaled_positions.clear()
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
            self._halt_logged = False

    # --- Asymmetric per-symbol exit cooldowns (persisted best effort) ---

    def _load_exit_cooldowns(self) -> None:
        try:
            raw = json.loads(self._cooldown_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeError):
            return
        if isinstance(raw, dict):
            for symbol, row in raw.items():
                if isinstance(row, dict) and row.get("until"):
                    self._exit_cooldowns[str(symbol)] = dict(row)

    def _save_exit_cooldowns(self) -> None:
        try:
            target = Path(self._cooldown_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + ".tmp")
            temporary.write_text(json.dumps(self._exit_cooldowns, indent=2), encoding="utf-8")
            temporary.replace(target)
        except OSError:
            log.debug("Cooldown state save failed", exc_info=True)

    @staticmethod
    def _as_wall(moment: datetime | None) -> datetime:
        current = moment or datetime.now(ET)
        return current.astimezone(ET) if current.tzinfo else current.replace(tzinfo=ET)

    def record_exit_cooldown(self, symbol: str, pnl: float | None, when: datetime | None = None) -> dict:
        """Start the asymmetric cooldown for ``symbol`` after a closed trade."""
        exit_at = self._as_wall(when)
        kind = classify_exit(pnl)
        seconds = cooldown_seconds_for_exit(
            pnl, self._cooldown_loss_minutes, self._cooldown_win_minutes
        )
        until = exit_at + timedelta(seconds=seconds)
        row = {
            "exit_at": exit_at.isoformat(),
            "until": until.isoformat(),
            "pnl": None if pnl is None else round(float(pnl), 2),
            "kind": kind,
            "cooldown_seconds": seconds,
        }
        self._exit_cooldowns[symbol] = row
        self._save_exit_cooldowns()
        return row

    record_exit = record_exit_cooldown
    register_exit = record_exit_cooldown

    def cooldown_remaining_seconds(self, symbol: str, when: datetime | None = None) -> float:
        row = self._exit_cooldowns.get(symbol)
        if not row or not row.get("until"):
            return 0.0
        try:
            until = datetime.fromisoformat(str(row["until"]))
        except ValueError:
            return 0.0
        until = self._as_wall(until)
        remaining = (until - self._as_wall(when)).total_seconds()
        return max(0.0, remaining)

    def cooldown_kind(self, symbol: str) -> str | None:
        row = self._exit_cooldowns.get(symbol) or {}
        return row.get("kind")

    def is_in_cooldown(self, symbol: str, when: datetime | None = None) -> bool:
        return self.cooldown_remaining_seconds(symbol, when) > 0

    in_cooldown = is_in_cooldown
    is_cooling_down = is_in_cooldown

    def _concurrent_open_count(self) -> int:
        # Fail closed: an unverifiable live book counts as fully occupied so
        # the concurrent cap can never wave an entry through on stale data.
        symbols: set[str] = set(self._batch_pending)
        symbols.update(self._scaled_positions)
        try:
            symbols.update(symbol for symbol, qty in self._positions().items() if qty != 0)
        except Exception:
            return len(TRADE_SYMBOLS) + 1
        try:
            counts, unknown = self._working_order_counts()
            symbols.update(symbol for symbol, count in counts.items() if count > 0)
            if unknown:
                return len(TRADE_SYMBOLS) + 1
        except Exception:
            return len(TRADE_SYMBOLS) + 1
        try:
            symbols.update(
                symbol for symbol, count in self._pending_counts().items() if count > 0
            )
        except Exception:
            return len(TRADE_SYMBOLS) + 1
        return len(symbols)

    # --- Structured trade journal for the EOD report (best effort) ---

    def _save_journal(self) -> None:
        try:
            _write_json_list(self._journal_path, self._trades[-500:])
        except OSError:
            log.debug("Trade journal save failed", exc_info=True)

    def _open_journal_trade(self, symbol: str) -> dict | None:
        for trade in reversed(self._trades):
            if trade.get("symbol") == symbol and trade.get("status") == "OPEN":
                return trade
        return None

    def load_trade_journal(self) -> list[dict]:
        return list(self._trades)

    def _record_open_trade(self, symbol, side, prices, contract, now) -> None:
        try:
            if len(prices) == 4:
                limit, tp1, tp2, stop = prices
            else:
                limit, tp2, stop = prices
                tp1 = tp2
            self._trades.append(
                {
                    "symbol": symbol,
                    "root": SYMBOLS.get(symbol, ""),
                    "side": side,
                    "direction": "LONG" if side == "BUY" else "SHORT",
                    "entry_time": self._as_wall(now).isoformat(),
                    "entry_price": float(limit),
                    "tp1": float(tp1),
                    "tp2": float(tp2),
                    "stop": float(stop),
                    "quantity": int(self._max_shares),
                    "local_symbol": contract_label(contract) if contract is not None else None,
                    "exits": [],
                    "pnl": 0.0,
                    "status": "OPEN",
                }
            )
            self._save_journal()
        except Exception:
            log.debug("Journal open-trade record failed", exc_info=True)

    def _record_journal_exit(self, symbol, kind, price, qty, when) -> dict | None:
        """Append one scaled exit. Returns the trade when it just closed, else None."""
        try:
            trade = self._open_journal_trade(symbol)
            if trade is None or price is None or float(price) <= 0 or int(qty) <= 0:
                return None
            if any(str(item.get("type") or "").upper() == str(kind).upper() for item in trade.get("exits") or []):
                return None
            pnl = futures_pnl(
                symbol, trade.get("side", ""), float(trade["entry_price"]), float(price), int(qty)
            )
            trade.setdefault("exits", []).append(
                {
                    "type": str(kind).upper(),
                    "time": self._as_wall(when).isoformat(),
                    "price": round(float(price), 4),
                    "qty": int(qty),
                    "pnl": round(pnl, 2),
                }
            )
            trade["pnl"] = round(sum(float(item.get("pnl") or 0) for item in trade["exits"]), 2)
            exited = sum(int(item.get("qty") or 0) for item in trade["exits"])
            closed = exited >= int(trade.get("quantity") or 0)
            if closed:
                trade["status"] = "CLOSED"
                trade["closed_at"] = self._as_wall(when).isoformat()
            self._save_journal()
            return trade if closed else None
        except Exception:
            log.debug("Journal exit record failed", exc_info=True)
            return None

    def _finish_journal_trade(self, symbol, when) -> None:
        trade = self._open_journal_trade(symbol)
        if trade is not None:
            return
        for item in reversed(self._trades):
            if item.get("symbol") == symbol and item.get("status") == "CLOSED":
                if not item.get("_cooldown_recorded"):
                    # The cooldown starts only when the final contract has
                    # closed AND the live IBKR position is verified at 0.
                    # TP1/TP2 partial fills never reach this branch (the
                    # journal trade is still OPEN), and a journal that
                    # closed early (e.g. a flatten order just placed) is
                    # deferred here until IBKR confirms flat; the sweep in
                    # process() retries it on a later cycle.
                    if not self._symbol_is_flat_live(symbol):
                        return
                    item["_cooldown_recorded"] = True
                    self._save_journal()
                    self.record_exit_cooldown(symbol, float(item.get("pnl") or 0), when)
                return

    def _reconcile_closed_trade_cooldowns(self, when=None) -> None:
        """Start deferred cooldowns for journal-closed trades now verified flat."""
        for symbol in TRADE_SYMBOLS:
            if symbol in self._scaled_positions:
                continue
            if self._open_journal_trade(symbol) is not None:
                continue
            if any(
                item.get("symbol") == symbol
                and item.get("status") == "CLOSED"
                and not item.get("_cooldown_recorded")
                for item in self._trades
            ):
                self._finish_journal_trade(symbol, when)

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

    # --- Strict flat-before-reentry lock (live IBKR + internal state) ---

    @staticmethod
    def _order_is_working(trade) -> bool:
        """True for an order that can still fill (not done/dead/fully filled)."""
        try:
            if trade.isDone():
                return False
        except Exception:
            pass
        status = getattr(getattr(trade, "orderStatus", None), "status", "") or ""
        if status in _DEAD_ORDER or status == "Filled":
            return False
        try:
            filled = float(getattr(getattr(trade, "orderStatus", None), "filled", 0) or 0)
            qty = float(getattr(getattr(trade, "order", None), "totalQuantity", 0) or 0)
        except (TypeError, ValueError):
            return True
        return not (qty > 0 and filled >= qty)

    def _working_order_counts(self) -> tuple[dict[str, int], int]:
        """Per-symbol working-order counts from live IBKR, plus unattributed.

        Counts every working order (entries, TP1/TP2/stop/trail children,
        flatten orders) attributed by contract via ``openTrades()``.
        ``openOrders()`` is cross-checked for our own orders the trade list
        has not caught up with yet; those count as unattributed blockers.
        """
        assert self.ib is not None
        counts = {symbol: 0 for symbol in TRADE_SYMBOLS}
        seen: set = set()
        unknown = 0
        for trade in list(self.ib.openTrades()):
            if not self._order_is_working(trade):
                continue
            order_id = getattr(getattr(trade, "order", None), "orderId", None)
            if order_id:
                seen.add(order_id)
            try:
                symbol = display_name(trade.contract.symbol)
            except Exception:
                symbol = None
            if symbol in counts:
                counts[symbol] += 1
            else:
                unknown += 1
        open_orders = getattr(self.ib, "openOrders", None)
        if callable(open_orders):
            for order in list(open_orders()):
                order_id = getattr(order, "orderId", None)
                if order_id and order_id in seen:
                    continue
                if getattr(order, "orderRef", None) == ORDER_REF:
                    unknown += 1
                    if order_id:
                        seen.add(order_id)
        return counts, unknown

    def _symbol_is_flat_live(self, symbol: str) -> bool:
        """True only when IBKR is connected and shows no position on ``symbol``."""
        if self.ib is None:
            return False
        try:
            if not self.ib.isConnected():
                return False
            return self._positions().get(symbol, 0.0) == 0
        except Exception:
            return False

    def _entry_flat_block(self, symbol: str) -> str | None:
        """Strict flat-before-reentry reason for ``symbol``, or None when flat.

        Blocks when the target symbol has any non-zero live position (even
        1 runner contract left after TP1/TP2), any internal scaled state,
        or any working order at IBKR. With max_concurrent_positions == 1
        the same checks apply across ALL symbols. Fails closed: any live
        state that cannot be verified blocks the entry.
        """
        unverified = "flat-before-entry: live IBKR state unverified"
        if self.ib is None:
            return unverified
        try:
            if not self.ib.isConnected():
                return unverified
        except Exception:
            return unverified
        try:
            positions = self._positions()
        except Exception:
            log.warning("Flat-before-entry position check failed", exc_info=True)
            return unverified
        try:
            working, unknown_working = self._working_order_counts()
        except Exception:
            log.warning("Flat-before-entry working-order check failed", exc_info=True)
            return unverified
        internal = set(self._scaled_positions)
        qty = positions.get(symbol, 0.0)
        if qty != 0:
            return f"flat-before-entry: {symbol} position {qty:g} still open"
        if symbol in internal:
            return f"flat-before-entry: {symbol} trade still active internally"
        if working.get(symbol, 0) > 0:
            return f"flat-before-entry: {symbol} has {working[symbol]} working order(s)"
        try:
            max_concurrent = int(self._max_concurrent or 0)
        except (TypeError, ValueError):
            max_concurrent = 0
        if max_concurrent == 1:
            blockers: list[str] = []
            for other, other_qty in sorted(positions.items()):
                if other != symbol and other_qty != 0:
                    blockers.append(f"{other} position {other_qty:g}")
            for other in sorted(internal):
                if other != symbol:
                    blockers.append(f"{other} internal trade")
            for other, count in sorted(working.items()):
                if other != symbol and count > 0:
                    blockers.append(f"{other} {count} working order(s)")
            if unknown_working:
                blockers.append(f"{unknown_working} unattributed working order(s)")
            if blockers:
                return (
                    "flat-before-entry: "
                    + ", ".join(blockers)
                    + " still open (max concurrent 1)"
                )
        return None

    def _consider(self, symbol: str, side: str, alert: dict, now: datetime, pnl: float | None) -> str | None:
        reference = alert.get("reference_price")
        root = SYMBOLS.get(symbol, "")
        tick = FUTURE_TICK.get(root, 0.01)
        if reference:
            prices = scaled_bracket_prices(
                side,
                float(reference),
                stop_dollars=dollars_from_percent(float(reference), self._stop_pct),
                target_dollars=dollars_from_percent(float(reference), self._target_pct),
                tick=tick,
            )
        else:
            prices = None
        fresh = signal_is_fresh(alert.get("bar_time"), 1, now, MAX_SIGNAL_AGE_SECONDS)
        # Strict flat-before-reentry: verified against live IBKR positions,
        # ALL working orders, and internal scaled state. Unverifiable live
        # state fails closed (the position/pending reads below then only
        # feed the legacy slot math; the flat reason dominates).
        flat_block = self._entry_flat_block(symbol)
        try:
            position_qty = self._positions().get(symbol, 0.0)
        except Exception:
            position_qty = 0.0
        try:
            pending = self._pending_counts().get(symbol, 0)
        except Exception:
            pending = 0
        if symbol in self._batch_pending:
            pending += 1
        try:
            score = alert.get("score")
        except AttributeError:
            score = None
        exit_remaining = self.cooldown_remaining_seconds(symbol, now)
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
            score=score,
            max_concurrent_positions=self._max_concurrent,
            concurrent_positions=self._concurrent_open_count(),
            rth_open=in_entry_window(now, self._rth_start or None, self._rth_end or None),
            exit_cooldown_active=exit_remaining > 0,
            exit_cooldown_kind=self.cooldown_kind(symbol),
            flat_block_reason=flat_block,
        )
        if not allowed and exit_remaining > 0 and reason.startswith("cooldown active after"):
            reason = f"cooldown active after {self.cooldown_kind(symbol) or 'exit'} ({exit_remaining / 60:.1f} min left)"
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

    def _submit_bracket(
        self,
        symbol: str,
        side: str,
        prices: tuple[float, float, float, float] | tuple[float, float, float],
        now: datetime,
    ) -> str:
        assert self.ib is not None
        # Defense in depth: _consider already enforces this via the
        # guardrails, but no caller may submit an entry bracket while a
        # position, internal trade, or working order is still open.
        block = self._entry_flat_block(symbol)
        if block:
            log.info("Skip %s %s: %s", symbol, side, block)
            return f"skip {symbol} {side}: {block}"
        if len(prices) == 4:
            limit, tp1, tp2, stop = prices
        else:  # legacy 3-tuple: single TP at full target
            limit, tp2, stop = prices  # type: ignore[misc]
            tp1 = tp2
        exchange = route_exchange(now)
        contract = front_contract(self.ib, symbol)
        if contract is None:
            return f"skip {symbol} {side}: {exchange} contract unavailable"
        root = SYMBOLS.get(symbol, "")
        tick = FUTURE_TICK.get(root, 0.01)
        quantity = int(self._max_shares)
        tp1_qty, tp2_qty, runner_qty = split_take_profit_quantities(quantity)
        exit_side = "SELL" if side == "BUY" else "BUY"

        parent = LimitOrder(side, quantity, limit)
        parent.transmit = False
        parent_trade = self._place(contract, parent)

        children: list = []
        tp1_trade = tp2_trade = None
        if tp1_qty:
            tp1_order = LimitOrder(exit_side, tp1_qty, tp1)
            tp1_order.parentId = parent.orderId
            tp1_order.transmit = False
            tp1_trade = self._place(contract, tp1_order)
            children.append(tp1_trade)
        if tp2_qty and runner_qty >= 0 and len(prices) == 4:
            tp2_order = LimitOrder(exit_side, tp2_qty, tp2)
            tp2_order.parentId = parent.orderId
            tp2_order.transmit = False
            tp2_trade = self._place(contract, tp2_order)
            children.append(tp2_trade)
        stop_order = StopOrder(exit_side, quantity, stop)
        stop_order.parentId = parent.orderId
        stop_order.transmit = True
        stop_trade = self._place(contract, stop_order)
        children.append(stop_trade)

        self.ib.sleep(1.0)
        log.info(
            "Scaled bracket %s %s %s localSymbol=%s qty=%s limit=%s tp1=%s tp2=%s stop=%s status=%s",
            exchange, side, symbol, contract_label(contract), quantity, limit, tp1, tp2, stop,
            parent_trade.orderStatus.status,
        )
        # Any dead protective child after a fill flattens the symbol.
        child_statuses = [t.orderStatus.status for t in children]
        if parent_trade.orderStatus.filled > 0 or parent_trade.orderStatus.status == "Filled":
            if any(status in _DEAD_ORDER for status in child_statuses):
                log.error("Protective orders rejected for %s; flattening", symbol)
                self._flatten_symbol(symbol, now)
                return f"flattened {symbol}: protective orders rejected"
        elif protective_orders_failed(
            parent_trade.orderStatus.status,
            parent_trade.orderStatus.filled,
            child_statuses[0] if child_statuses else "Submitted",
            child_statuses[-1] if child_statuses else "Submitted",
        ):
            log.error("Protective orders rejected for %s; flattening", symbol)
            self._flatten_symbol(symbol, now)
            return f"flattened {symbol}: protective orders rejected"

        self._scaled_positions[symbol] = {
            "symbol": symbol,
            "side": side,
            "exit_side": exit_side,
            "entry_price": float(limit),
            "entry_time": self._as_wall(now).isoformat(),
            "tp1_price": float(tp1),
            "tp2_price": float(tp2),
            "stop_price_initial": float(stop),
            "reference_price": float(limit),
            "tick": tick,
            "quantity": quantity,
            "tp1_qty": tp1_qty,
            "tp2_qty": tp2_qty,
            "runner_qty": runner_qty,
            "contract": contract,
            "local_symbol": contract_label(contract),
            "contract_label": contract_label(contract),
            "parent_trade": parent_trade,
            "tp1_trade": tp1_trade,
            "tp2_trade": tp2_trade,
            "stop_trade": stop_trade,
            "stop_order": stop_order,
            "trailing_trade": None,
            "trailing_order": None,
            "trailing_qty": 0,
            "trail_pct": float(getattr(self, "_trail_pct", DEFAULT_TRAIL_PCT) or DEFAULT_TRAIL_PCT),
            "tp1_done": False,
            "tp2_done": False,
            "trailing_active": False,
            "stop_price": float(stop),
            "best_price": float(limit),
        }
        self._record_open_trade(symbol, side, prices, contract, now)
        return (
            f"submitted {side} {symbol} {quantity}@{limit} "
            f"tp1={tp1} tp2={tp2} stop={stop} via {exchange}"
        )

    # Backwards-compatible alias used by older callers/tests.
    _submit_scaled_bracket = _submit_bracket

    def _place(self, contract, order):
        order.outsideRth = True
        order.tif = "GTC"
        order.orderRef = ORDER_REF
        order.account = self.account or ""
        return self.ib.placeOrder(contract, order)

    def _is_connected(self) -> bool:
        if self.ib is None:
            return False
        try:
            return bool(self.ib.isConnected())
        except Exception:
            return bool(getattr(self, "connected", False))

    @staticmethod
    def _trade_filled(trade) -> bool:
        if trade is None:
            return False
        status = getattr(trade.orderStatus, "status", "")
        filled = float(getattr(trade.orderStatus, "filled", 0) or 0)
        qty = float(getattr(trade.order, "totalQuantity", 0) or 0)
        return status == "Filled" or (qty > 0 and filled >= qty)

    @staticmethod
    def _fill_price(trade, fallback) -> float:
        status = getattr(trade, "orderStatus", None) if trade is not None else None
        for attr in ("avgFillPrice", "avg_fill_price"):
            value = getattr(status, attr, None) if status is not None else None
            try:
                if value is not None and float(value) > 0:
                    return float(value)
            except (TypeError, ValueError):
                pass
        return float(fallback or 0)

    def _resize_fixed_stop(self, symbol: str, state: dict, remaining: int) -> None:
        """Shrink the fixed hard stop to ``remaining`` contracts (price unchanged)."""
        assert self.ib is not None
        stop_order = state.get("stop_order")
        if stop_order is None or int(remaining) <= 0:
            return
        stop_order.totalQuantity = int(remaining)
        try:
            state["stop_trade"] = self.ib.placeOrder(state["contract"], stop_order)
        except Exception:
            log.warning("Stop quantity resize failed for %s", symbol, exc_info=True)

    def _manage_scaled_exits(self, now: datetime | None = None) -> list[str]:
        """Strict 3-leg exits: fixed stop until BOTH TP1 and TP2 fill, then trail.

        Legs (qty 3): TP1 x1, TP2 x1, runner x1. The initial fixed stop
        protects all remaining contracts and is only resized down as each
        TP fills. NO trailing (or breakeven) stop exists on entry or after
        TP1 alone. Only after both TP1 and TP2 have filled with a runner
        still open is the fixed stop cancelled and a TRAIL placed on the
        runner. With order_qty < 3 there is no runner, so no trail ever.
        """
        if not self._is_connected():
            return []
        when = self._as_wall(now)
        actions: list[str] = []
        for symbol, state in list(self._scaled_positions.items()):
            # Clean up finished brackets.
            try:
                held_qty = self._positions().get(symbol, 0.0)
            except Exception:
                held_qty = None
            # A TP limit that filled this cycle must be recorded below before
            # any flat-position cleanup mislabels it as a trailing-stop exit.
            _tp_pending = (
                self._trade_filled(state.get("tp1_trade")) and not state.get("tp1_done")
            ) or (
                self._trade_filled(state.get("tp2_trade")) and not state.get("tp2_done")
            )
            if not _tp_pending and (
                self._trade_filled(state.get("trailing_trade"))
                or (state.get("trailing_active") and held_qty == 0)
            ):
                runner_price = self._fill_price(
                    state.get("trailing_trade"),
                    state.get("current_trailing_stop") or state.get("stop_price"),
                )
                # Contracts not already closed by TP1/TP2 limits exited via the trail.
                runner_qty = stop_quantity_after_fills(
                    int(state.get("quantity") or 0),
                    bool(state.get("tp1_done")),
                    bool(state.get("tp2_done")),
                )
                if not runner_qty:
                    runner_qty = int(state.get("trailing_qty") or state.get("runner_qty") or 0)
                if runner_qty:
                    self._record_journal_exit(symbol, "RUNNER", runner_price, runner_qty, when)
                self._finish_journal_trade(symbol, when)
                self._scaled_positions.pop(symbol, None)
                continue
            if (
                not state.get("trailing_active")
                and self._trade_filled(state.get("stop_trade"))
                and held_qty == 0
            ):
                stop_price = self._fill_price(
                    state.get("stop_trade"),
                    state.get("stop_price_initial") or state.get("stop_price"),
                )
                remaining = stop_quantity_after_fills(
                    int(state.get("quantity") or 0), bool(state.get("tp1_done")), bool(state.get("tp2_done"))
                )
                if remaining:
                    self._record_journal_exit(symbol, "STOP", stop_price, remaining, when)
                self._finish_journal_trade(symbol, when)
                self._scaled_positions.pop(symbol, None)
                continue
            if (
                not state.get("trailing_active")
                and held_qty == 0
                and int(state.get("quantity") or 0) > 0
                and stop_quantity_after_fills(
                    int(state.get("quantity") or 0),
                    bool(state.get("tp1_done")),
                    bool(state.get("tp2_done")),
                )
                == 0
                and (state.get("tp1_done") or state.get("tp2_done"))
            ):
                # Every contract closed by TP limits and the trail was cancelled.
                self._finish_journal_trade(symbol, when)
                self._scaled_positions.pop(symbol, None)
                continue
            tp1_filled = self._trade_filled(state.get("tp1_trade"))
            tp2_filled = self._trade_filled(state.get("tp2_trade"))
            tp1_new = bool(tp1_filled and not state["tp1_done"])
            tp2_new = bool(tp2_filled and not state["tp2_done"])
            if tp1_new:
                state["tp1_done"] = True
                self._record_journal_exit(
                    symbol, "TP1", state.get("tp1_price"), int(state.get("tp1_qty") or 0), when
                )
                actions.append(f"TP1 filled {symbol}")
            if tp2_new:
                state["tp2_done"] = True
                self._record_journal_exit(
                    symbol, "TP2", state.get("tp2_price"), int(state.get("tp2_qty") or 0), when
                )
                actions.append(f"TP2 filled {symbol}")
            if tp1_new or tp2_new:
                total_qty = int(state.get("quantity") or 0)
                remaining = stop_quantity_after_fills(
                    total_qty, bool(state["tp1_done"]), bool(state["tp2_done"])
                )
                if trailing_allowed(total_qty, bool(state["tp1_done"]), bool(state["tp2_done"])):
                    # BOTH TP1 and TP2 filled and a runner remains: this is
                    # the only point a trailing stop may be attached.
                    actions.extend(self._activate_trailing(symbol, state, remaining))
                elif remaining > 0:
                    # TP1 alone (or TP2 alone): keep the initial fixed stop,
                    # resized to what is left. No trail, no breakeven move.
                    self._resize_fixed_stop(symbol, state, remaining)
                    if tp1_new and not state["tp2_done"]:
                        actions.append(
                            f"TP1 filled {symbol}: stop qty -> {remaining} (fixed stop held, no trail until TP2)"
                        )
                    elif tp2_new and not state["tp1_done"]:
                        actions.append(f"TP2 filled {symbol}: stop qty -> {remaining}")
                else:
                    # Every contract closed by the TP limits (qty < 3 after
                    # TP1+TP2, or TP1 alone on qty 1): no runner, no trail.
                    self._cancel_stop_and_trailing(symbol, state)
                    actions.append(
                        f"TP1+TP2 filled {symbol}: scaled exits complete, no runner trail, protective stops cancelled"
                        if state["tp1_done"] and state["tp2_done"]
                        else f"TP filled {symbol}: scaled exits complete, protective stops cancelled"
                    )
            # Manual ratchet bookkeeping for the runner (IB TRAIL also ratchets).
            if state.get("trailing_active"):
                hint = state.get("last_price")
                if hint is not None:
                    state["best_price"] = (
                        max(state["best_price"], float(hint))
                        if state["side"] == "BUY"
                        else min(state["best_price"], float(hint))
                    )
                    trail = trailing_amount(
                        state["entry_price"],
                        float(state.get("trail_pct") or getattr(self, "_trail_pct", DEFAULT_TRAIL_PCT) or DEFAULT_TRAIL_PCT),
                        state["tick"],
                    )
                    state["current_trailing_stop"] = next_trailing_stop(
                        state["side"], state.get("current_trailing_stop", breakeven_price(state["entry_price"], state["tick"])),
                        state["best_price"], trail, state["tick"],
                    )
        return actions

    def _cancel_stop_and_trailing(self, symbol: str, state: dict) -> None:
        assert self.ib is not None
        for key in ("stop_trade", "trailing_trade"):
            trade = state.get(key)
            if trade is not None:
                try:
                    self.ib.cancelOrder(trade.order)
                except Exception:
                    log.warning("Cancel %s failed for %s", key, symbol, exc_info=True)
        state["trailing_active"] = False
        state["trailing_qty"] = 0

    def _activate_trailing(self, symbol: str, state: dict, remaining: int) -> list[str]:
        """Replace the fixed stop with a TRAIL on the runner. TP1+TP2 gate only.

        Refuses to arm unless BOTH TP1 and TP2 have filled and at least
        1 runner contract remains, so no caller can attach a trail on
        entry or after TP1 alone. ``remaining`` is the runner quantity.
        """
        assert self.ib is not None
        remaining = int(remaining or 0)
        if not trailing_allowed(
            int(state.get("quantity") or 0), bool(state.get("tp1_done")), bool(state.get("tp2_done"))
        ):
            log.warning("Trailing refused for %s: TP1+TP2 not both filled with a runner", symbol)
            return [f"trailing refused {symbol}: TP1+TP2 not both filled"]
        if remaining <= 0:
            return []
        entry = float(state["entry_price"])
        tick = float(state["tick"])
        be = breakeven_price(entry, tick)
        trail_pct = float(
            state.get("trail_pct") or getattr(self, "_trail_pct", DEFAULT_TRAIL_PCT) or DEFAULT_TRAIL_PCT
        )
        trail = trailing_amount(entry, trail_pct, tick)
        if state.get("trailing_active") and state.get("trailing_order") is not None:
            state["trailing_order"].totalQuantity = remaining
            state["trailing_qty"] = remaining
            try:
                state["trailing_trade"] = self.ib.placeOrder(state["contract"], state["trailing_order"])
            except Exception:
                log.warning("Trailing stop resize failed for %s", symbol, exc_info=True)
                return [f"TP1+TP2 filled {symbol}: trailing stop resize failed"]
            return [f"stop -> breakeven {be} trailing {trail} x{remaining}"]
        # Cancel the fixed stop before placing the trailing stop.
        stop_trade = state.get("stop_trade")
        if stop_trade is not None:
            try:
                self.ib.cancelOrder(stop_trade.order)
            except Exception:
                log.warning("Cancel fixed stop failed for %s", symbol, exc_info=True)
        trail_order = Order(
            orderType="TRAIL",
            action=state["exit_side"],
            totalQuantity=remaining,
            auxPrice=trail,
            trailStopPrice=be,
        )
        trail_order.outsideRth = True
        trail_order.tif = "GTC"
        trail_order.orderRef = ORDER_REF
        trail_order.account = self.account or ""
        try:
            trail_trade = self.ib.placeOrder(state["contract"], trail_order)
        except Exception:
            log.warning("Trailing stop placement failed for %s", symbol, exc_info=True)
            return [f"TP1+TP2 filled {symbol}: trailing stop failed"]
        state["trailing_trade"] = trail_trade
        state["trailing_order"] = trail_order
        state["trailing_active"] = True
        state["trailing_qty"] = remaining
        state["stop_price"] = be
        state["current_trailing_stop"] = be
        state["best_price"] = entry
        return [f"TP1+TP2 filled {symbol}: stop -> breakeven {be} runner trail {trail} x{remaining}"]

    def _trip(self, reason: str):
        log.error("KILL SWITCH: %s", reason)
        self._halted = True
        self._halt_day = datetime.now(ET).date()
        self._cancel_our_orders()
        self._flatten_positions(datetime.now(ET))

    def _cancel_our_orders(self):
        # Cancels every remaining child (TP1, TP2, fixed stop, trailing stop)
        # because they all share ORDER_REF. Local scaled state is dropped.
        self._scaled_positions.clear()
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
        log.error(
            "Flatten %s %s %s localSymbol=%s @ %s",
            side, abs(int(quantity)), symbol, contract_label(contract), limit,
        )
        self._record_journal_exit(symbol, "FLATTEN", float(limit), abs(int(quantity)), now)
        self._finish_journal_trade(symbol, now)
        self.ib.sleep(0.5)

    def _reference_price(self, symbol: str, quantity: float) -> float:
        assert self.ib is not None
        for position in self.ib.positions():
            if display_name(position.contract.symbol) == symbol and position.avgCost:
                return quote_from_cost(position.avgCost, position.contract.multiplier)
        return 0.0
