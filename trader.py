"""Opt-in IBKR paper execution for HA-RSI signals.

ENABLE_AUTO_TRADE defaults to False. When it is turned on, orders go to the
paper gateway (port 4002) only. An entry needs a triple-timeframe RSI
direction and a confluence score of at least 2 out of 4. Each entry uses
the configured order quantity (3 contracts by default) split into three
legs: 1 contract at TP1 (half target), 1 at TP2, and 1 runner.
TP2 tracks the live 1-minute 50-EMA: it is placed at the tick-rounded
EMA clamped by a minimum-profit floor entry*(1 +/- max(stop_pct*1.25,
0.15%)) so it never sits closer than that floor (or TP1), is modified
in place (same orderId) each cycle when the EMA target moves by at
least a tick, and is market-closed at once when live price has already
crossed the updated target. One fixed hard stop protects every remaining contract until
BOTH TP1 and TP2 have filled; no trailing stop is attached on entry or
after TP1 alone. Only once both TPs filled and a runner remains is the
fixed stop cancelled and a TRAIL (TRAIL_PCT of entry) placed on the
runner. order_qty is locked to exactly 3 (settings + entry guard):
any other quantity refuses the entry. Exits are STANDALONE orders (no parentId, no OCA group), never
bracket-attached children: live probing on 2026-12-16 proved IBKR
rewrites bracket children to the parent quantity (a TP1 submitted x1
sold x3 @ TP1), and bracket siblings cancel each other on fill. The
code therefore places TP1 x1 / TP2 x1 / STOP x3 unattached once the
entry fills (or via per-cycle reconciliation), resizes the stop by
modify as legs fill. Entries are MARKET orders (no resting limit):
valid RTH signals fill immediately, and the standalone exits anchor
off the actual average fill price (avgFillPrice), never the signal
reference. Any stale working entry LIMIT left over from before this
switch is cancelled during startup/per-cycle reconciliation whenever
the symbol shows no open position, so it cannot fill later.
This code manages every sibling explicitly. A daily loss breach cancels those orders, flattens the strategy
symbols, and stops new entries until the next ET date. A separate hard
account shield (MAX_ACCOUNT_DRAWDOWN_PCT, default 15%) latches new
entries off once IBKR NetLiquidation falls that far below the equity
peak seen since process start (SKIP_ACCOUNT_DRAWDOWN); unlike the daily
kill switch it never flattens — open-position exits keep working. Daily PnL is
today-only on the America/Chicago trading day and is a SINGLE SOURCE
OF TRUTH from IBKR: realized/unrealized/net-liquidation come from the
accountValues stream (RealizedPnL/UnrealizedPnL/NetLiquidation tags,
freshly requested each snapshot) with the reqPnL subscription fields
as the only fallback. Local journal math NEVER supplies P&L; when no
IBKR source is live the value is None (unknown), never a carried or
invented number. At the CT boundary the reqPnL subscription is
cancelled and re-subscribed so yesterday's figure never carries over.
Emergency Flatten (and the kill switch) runs a forced post-flatten
sync: reqExecutions (ExecutionFilter clientId=0, i.e. ALL client IDs,
so manual/other-client fills are never missed), a fresh reqPositions,
and a renewed reqPnL subscription, repeated after a 2-second retry
wait so the dashboard settles to IBKR's numbers as fills clear. On
every (re)connect the trader re-subscribes reqPnL, positions,
executions, and account values. Every cycle also reconciles live IBKR positions against
openTrades(): lost bracket state is rebuilt from the journal, missing
TP1/TP2/stop children are restored, a TP2 leg price has already crossed
is market-closed with the runner trail armed at once, and the runner
trail steps down 0.12% -> 0.06% once unrealized profit exceeds +0.40%.

Strict flat-before-reentry lock, per symbol by default: no new entry is
submitted while the SAME symbol has a non-zero live/internal position or
any working order at IBKR, so MES/MNQ/M2K each hold at most one active
trade (max_concurrent_positions defaults to 3). Setting
max_concurrent_positions == 1 restores the global lock across all symbols.
The per-symbol post-exit cooldown starts only when the final contract has
closed and the live position is verified at 0. Within one scan cycle the
two-pass basket arbitrator (see ``select_basket_candidates``) ranks every
qualifying candidate by normalized setup score and submits per direction
only up to ``max_concurrent_same_side`` (default 1), counting positions
already open in that direction; the opposite direction ranks separately.

Three trend-protection filters sit alongside the cooldown in the entry
guardrails, each with its own SKIP_* log token: no new entries during the
opening blackout (default 08:30-08:50 CT, SKIP_OPEN_BLACKOUT; indicators
keep updating), a cross-symbol 2-strike directional lockout derived from
the journal (SKIP_2STRIKE_LOCKOUT; two consecutive losing closes in one
direction across MES/MNQ/M2K lock that direction for the Chicago day, a
win resets the counter, all strikes reset each day), and a 5-minute
EMA-slope filter (SKIP_EMA_SLOPE; SHORT blocked when the completed-bar
5m 20-EMA slope over 3 bars exceeds EMA_SLOPE_ATR_MULTIPLIER x 5m ATR14
with price above the EMA20, LONG mirrored). Missing trend data fails
open. The strike count is derived from journal CLOSED trades on demand,
so it survives restarts with no extra state file.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from ib_insync import IB, LimitOrder, MarketOrder, Order, StopOrder

from config import (
    ADX15_MAX_THRESHOLD,
    ALLOW_LIVE_ORDERS,
    CME_EXCHANGE,
    CONFLUENCE_MIN_SCORE,
    DIRECTION_LOSS_STRIKE_LIMIT,
    DISCORD_LONG_THUMBNAIL_URL,
    DISCORD_SHORT_THUMBNAIL_URL,
    DISCORD_WEBHOOK,
    EMA_SLOPE_ATR_MULTIPLIER,
    ENABLE_DYNAMIC_TP2,
    ENABLE_EMA_SLOPE_FILTER,
    ENTRY_OFFSET_DOLLARS,
    ENTRY_OFFSET_TICKS,
    FLATTEN_OFFSET_DOLLARS,
    FUTURE_MULTIPLIER,
    FUTURE_TICK,
    IB_HOST,
    IB_PAPER_CLIENT_ID,
    IB_PAPER_PORT,
    MAX_CONCURRENT_POSITIONS as DEFAULT_MAX_CONCURRENT_POSITIONS,
    MAX_CONCURRENT_SAME_SIDE as DEFAULT_MAX_CONCURRENT_SAME_SIDE,
    MAX_ACCOUNT_DRAWDOWN_PCT,
    MAX_DAILY_LOSS,
    STRATEGY_MODE as DEFAULT_STRATEGY_MODE,
    MAX_OPEN_POSITIONS_PER_SYMBOL,
    MAX_SHARES_PER_TRADE,
    MAX_SIGNAL_AGE_SECONDS,
    MIN_ATR15_PCT,
    OPEN_BLACKOUT_END_CT,
    OPEN_BLACKOUT_START_CT,
    ORDER_COOLDOWN_SECONDS,
    ORDER_REF,
    REQUIRED_ORDER_QTY,
    ROLLOVER_DAYS_BEFORE_EXPIRY,
    RUNNER_TRAIL_TIGHTEN_AT_PCT,
    RUNNER_TRAIL_TIGHTENED_PCT,
    STALE_BAR_MAX_AGE_SECONDS,
    STOP_LOSS_DOLLARS,
    SYMBOLS,
    TAKE_PROFIT_DOLLARS,
    TRAIL_PCT,
    TRADE_SYMBOLS,
    display_name,
)
from data_fetcher import ET, contract_label, resolve_front_contract
from ib_loop import ensure_event_loop
from indicators import ema_last, ema_slope_blocked
from nightly_review import TRACKED_SKIP_TOKENS, normalize_skip_counts, skip_token_for_line, summarize_slippage
from settings_store import ROOT, active_symbol_roots, coerce_settings, hhmm_minutes, load_settings, normalize_strategy_mode, normalize_symbol_overrides, symbol_override_for
from strategies.trend_following import TREND_STOP_PCT, TREND_TARGET_PCT, TREND_TRAIL_PCT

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


def order_qty_ok(quantity) -> bool:
    """Strict all-or-nothing entry size: exactly 3 contracts, never 1/2/4."""
    try:
        return float(quantity).is_integer() and int(float(quantity)) == int(REQUIRED_ORDER_QTY)
    except (TypeError, ValueError):
        return False


def initial_stop_breached(side: str, price, initial_stop_price) -> bool:
    """True when live price has reached/breached the initial hard stop.

    LONG/BUY: ``price <= initial_stop_price``. SHORT/SELL:
    ``price >= initial_stop_price``. Equality counts as a breach.
    Unusable prices never breach (no quote, no watchdog action).
    """
    try:
        live = float(price) if price is not None else None
        stop = float(initial_stop_price) if initial_stop_price is not None else None
    except (TypeError, ValueError):
        return False
    if not live or not stop or live <= 0 or stop <= 0:
        return False
    if str(side).upper() in ("SELL", "SHORT"):
        return live >= stop
    return live <= stop


# Runner trailing distance (percent of entry); armed only after TP1+TP2 fill.
DEFAULT_TRAIL_PCT = float(TRAIL_PCT)


def trade_profit_pct(entry_price: float, price: float, side: str) -> float:
    """Signed unrealized profit percent from entry, in the trade's favour."""
    try:
        entry = float(entry_price)
        current = float(price)
    except (TypeError, ValueError):
        return 0.0
    if entry <= 0 or current <= 0:
        return 0.0
    direction = 1.0 if str(side).upper() in ("BUY", "LONG") else -1.0
    return direction * (current - entry) / entry * 100.0


def effective_runner_trail_pct(
    entry_price: float,
    price: float,
    side: str,
    base_trail_pct: float = DEFAULT_TRAIL_PCT,
) -> float:
    """Runner trail distance, stepped down past +0.40% unrealized profit.

    Once the runner is more than RUNNER_TRAIL_TIGHTEN_AT_PCT (0.40%) in
    profit from entry, the trailing distance tightens from the base
    TRAIL_PCT (0.12%) to RUNNER_TRAIL_TIGHTENED_PCT (0.06%) to lock in
    the big move. Exactly +0.40% does not trigger the step-down.
    """
    base = float(base_trail_pct or DEFAULT_TRAIL_PCT)
    if trade_profit_pct(entry_price, price, side) > float(RUNNER_TRAIL_TIGHTEN_AT_PCT):
        return min(base, float(RUNNER_TRAIL_TIGHTENED_PCT))
    return base


def loss_limit_breached(daily_pnl: float | None, max_daily_loss: float) -> bool:
    if daily_pnl is None:
        return False
    if isinstance(daily_pnl, float) and math.isnan(daily_pnl):
        return False
    return float(daily_pnl) <= -abs(max_daily_loss)


def account_drawdown_pct(peak_equity, current_equity) -> float | None:
    """Peak-to-valley drawdown percent, or None when unknowable.

    Both equities must be finite and the peak positive; a missing IBKR
    reading returns None (the shield waits, like the daily loss limit)
    rather than inventing a number.
    """
    try:
        peak = float(peak_equity) if peak_equity is not None else None
        current = float(current_equity) if current_equity is not None else None
    except (TypeError, ValueError):
        return None
    if peak is None or current is None:
        return None
    if not (math.isfinite(peak) and math.isfinite(current)) or peak <= 0:
        return None
    return max(0.0, (peak - current) / peak * 100.0)


def drawdown_limit_breached(peak_equity, current_equity, max_drawdown_pct) -> bool:
    """True once peak-to-valley drawdown reaches ``max_drawdown_pct``.

    A limit of 0 (or None/non-finite) disables the shield. Unknown
    equity never breaches on its own — the caller latches the halt once
    a real reading trips it, so a later gap in the feed cannot clear it.
    """
    try:
        limit = float(max_drawdown_pct) if max_drawdown_pct is not None else None
    except (TypeError, ValueError):
        return False
    if limit is None or not math.isfinite(limit) or limit <= 0:
        return False
    drawdown = account_drawdown_pct(peak_equity, current_equity)
    return drawdown is not None and drawdown >= limit


def account_drawdown_reason(peak_equity, current_equity, max_drawdown_pct) -> str | None:
    """SKIP_ACCOUNT_DRAWDOWN reason text, or None when the shield allows."""
    if not drawdown_limit_breached(peak_equity, current_equity, max_drawdown_pct):
        return None
    drawdown = account_drawdown_pct(peak_equity, current_equity)
    return (
        f"SKIP_ACCOUNT_DRAWDOWN: account drawdown {drawdown:.2f}% from peak "
        f"reached {float(max_drawdown_pct):g}% limit"
    )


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


# TP2 tracks the live 1-minute 50-period EMA (labelled in the dashboard
# readouts as "TP2 (1M 50 EMA)"). The EMA target is clamped to a minimum
# profit floor so TP2 can never sit closer to entry than that floor:
# floor_pct = max(stop_pct * 1.25, 0.15) in percent units (0.15% = the
# 0.0015 fraction in entry * (1 +/- max(stop_pct * 1.25, 0.0015))).
TP2_EMA_PERIOD = 50
TP2_LABEL = "TP2 (1M 50 EMA)"
TP2_MIN_FLOOR_PCT = 0.15


def tp2_profit_floor_pct(stop_pct: float) -> float:
    """Minimum TP2 profit distance from entry, in percent of entry."""
    try:
        stop = float(stop_pct)
    except (TypeError, ValueError):
        stop = 0.0
    if stop <= 0:
        return TP2_MIN_FLOOR_PCT
    return max(stop * 1.25, TP2_MIN_FLOOR_PCT)


def tp2_floor_price(side: str, entry_price: float, stop_pct: float, tick: float = 0.01) -> float:
    """Tick-rounded minimum-profit floor price for a LONG/SHORT TP2 target."""
    entry = float(entry_price or 0)
    dist = entry * tp2_profit_floor_pct(stop_pct) / 100.0
    if str(side).upper() in ("SELL", "SHORT"):
        return round_tick(entry - dist, tick)
    return round_tick(entry + dist, tick)


def dynamic_tp2_price(
    side: str,
    entry_price: float,
    ema50: float | None,
    stop_pct: float,
    tick: float = 0.01,
    fallback: float | None = None,
    tp1_price: float | None = None,
) -> float | None:
    """Tick-rounded 1m 50-EMA TP2 target, clamped by the profit floor.

    LONG (BUY): max(EMA50, entry * (1 + floor)) tick-rounded.
    SHORT (SELL): min(EMA50, entry * (1 - floor)) tick-rounded.
    With no usable EMA the tick-rounded ``fallback`` (the static full
    target) is kept. A final guard keeps TP2 strictly beyond TP1 by at
    least one tick in the profit direction.
    """
    try:
        entry = float(entry_price or 0)
    except (TypeError, ValueError):
        entry = 0.0
    if entry <= 0 or tick <= 0:
        return round_tick(float(fallback), tick) if fallback else None
    is_buy = str(side).upper() not in ("SELL", "SHORT")
    floor_px = tp2_floor_price("BUY" if is_buy else "SELL", entry, stop_pct, tick)
    try:
        ema_value = float(ema50) if ema50 is not None else None
    except (TypeError, ValueError):
        ema_value = None
    if ema_value is None or ema_value <= 0 or math.isnan(ema_value):
        if fallback:
            return round_tick(float(fallback), tick)
        return floor_px
    ema_px = round_tick(ema_value, tick)
    tp2 = max(ema_px, floor_px) if is_buy else min(ema_px, floor_px)
    try:
        tp1_value = float(tp1_price) if tp1_price is not None else None
    except (TypeError, ValueError):
        tp1_value = None
    if tp1_value and tp1_value > 0:
        if is_buy:
            tp2 = max(tp2, round_tick(tp1_value + tick, tick))
        else:
            tp2 = min(tp2, round_tick(tp1_value - tick, tick))
    return tp2


def tp2_crossed(side: str, price: float | None, tp2_price: float | None) -> bool:
    """True when the live price has already crossed the TP2 target."""
    try:
        live = float(price) if price is not None else None
        target = float(tp2_price) if tp2_price is not None else None
    except (TypeError, ValueError):
        return False
    if not live or not target or live <= 0 or target <= 0:
        return False
    if str(side).upper() in ("SELL", "SHORT"):
        return live <= target
    return live >= target


def ema50_from_closes(values) -> float | None:
    """Last seeded 50-period EMA of a close series, or None.

    Non-finite closes are dropped first: IB frames can carry a stray
    NaN close inside the first 50 bars, and ``indicators.ema_series``
    refuses to seed over any NaN in the seed window.
    """
    try:
        closes = [
            float(v)
            for v in (values or [])
            if v is not None and math.isfinite(float(v))
        ]
    except (TypeError, ValueError):
        return None
    if len(closes) < TP2_EMA_PERIOD:
        return None
    return ema_last(closes, TP2_EMA_PERIOD)


def ema50_from_bars(bars) -> float | None:
    """1m 50-EMA from a bar frame (``close`` column) or close-like rows."""
    if bars is None:
        return None
    closes = None
    if hasattr(bars, "columns"):
        if "close" not in bars.columns:
            return None
        closes = list(bars["close"])
    elif isinstance(bars, (list, tuple)):
        closes = []
        for bar in bars:
            if isinstance(bar, dict):
                closes.append(bar.get("close"))
            else:
                closes.append(getattr(bar, "close", bar))
    else:
        closes = list(bars)
    return ema50_from_closes(closes)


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
    open_blackout_reason: str | None = None,
    strike_lockout_reason: str | None = None,
    ema_slope_reason: str | None = None,
    session_window_reason: str | None = None,
    adx_regime_reason: str | None = None,
    low_atr_regime_reason: str | None = None,
    account_drawdown_reason: str | None = None,
    stale_data_reason: str | None = None,
) -> tuple[bool, str]:
    """Deterministic allow/deny. The reason is stable and safe to log.

    The trend-protection reasons (opening blackout, cross-symbol
    2-strike directional lockout, 5m EMA slope, session windows, 15m
    ADX chop gate, 15m ATR minimum-volatility floor) are precomputed
    by the caller and carried verbatim so the SKIP_* tokens land in
    the log exactly as built. The blackout check runs before the
    RTH/session window so the whole 08:30-08:50 CT opening flush
    reports SKIP_OPEN_BLACKOUT. A configured session-window reason
    takes the RTH slot (SKIP_SESSION_WINDOW); with none configured the
    legacy ``rth_open`` check applies. The ATR floor sits immediately
    after the ADX chop gate. The account drawdown shield
    (``account_drawdown_reason``, SKIP_ACCOUNT_DRAWDOWN) is a hard stop
    checked right after the daily-loss halt, before freshness. The
    stale-data guard (``stale_data_reason``, SKIP_STALE_DATA) sits
    right after the freshness check: an active-window symbol whose
    latest 1m bar is too old blocks before any regime/session logic.
    """
    if symbol not in TRADE_SYMBOLS:
        return False, "symbol is not tradable"
    if side not in {"BUY", "SELL"}:
        return False, "side is not BUY or SELL"
    if score is None or float(score) < float(confluence_min):
        return False, "confluence score below 2"
    if halted:
        return False, "daily loss halt is active"
    if account_drawdown_reason:
        return False, account_drawdown_reason
    if not fresh:
        return False, "quote is stale"
    if stale_data_reason:
        return False, stale_data_reason
    if open_blackout_reason:
        return False, open_blackout_reason
    if session_window_reason:
        return False, session_window_reason
    if not rth_open:
        return False, "outside RTH entry window"
    if adx_regime_reason:
        return False, adx_regime_reason
    if low_atr_regime_reason:
        return False, low_atr_regime_reason
    if exit_cooldown_active:
        kind = exit_cooldown_kind or "exit"
        return False, f"cooldown active after {kind}"
    if flat_block_reason:
        return False, flat_block_reason
    if strike_lockout_reason:
        return False, strike_lockout_reason
    if ema_slope_reason:
        return False, ema_slope_reason
    if max_concurrent_positions is not None and int(concurrent_positions) >= int(max_concurrent_positions):
        return False, "max concurrent positions reached"
    if not order_qty_ok(quantity):
        return False, f"order quantity must be exactly {int(REQUIRED_ORDER_QTY)} contracts"
    if quantity < 1 or quantity > max_shares:
        return False, "order size exceeds max shares per trade"
    if loss_limit_breached(daily_pnl, max_daily_loss):
        return False, (
            f"SKIP_DAILY_LOSS_LIMIT: daily PnL {float(daily_pnl):.2f} "
            f"breached -${abs(float(max_daily_loss)):.2f} daily loss limit"
        )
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


TREND_DONCHIAN_STRATEGY = "TREND_DONCHIAN"
MR_STRATEGY = "MR"


def alert_strategy(alert: dict) -> str:
    """Strategy tag for one alert: TREND_DONCHIAN or MR (the default)."""
    if isinstance(alert, dict) and (
        str(alert.get("strategy") or "").strip().upper() == TREND_DONCHIAN_STRATEGY
    ):
        return TREND_DONCHIAN_STRATEGY
    return MR_STRATEGY


def strategy_discord_label(strategy_tag) -> str:
    """Discord label for a strategy tag: Donchian (Trend) or TTF (MR)."""
    if str(strategy_tag or "").strip().upper() == TREND_DONCHIAN_STRATEGY:
        return "Donchian (Trend)"
    return "TTF (MR)"


EXIT_DISCORD_LABELS = {
    "TP1": "TP1",
    "TP2": "TP2",
    "STOP": "Stop Loss",
    "RUNNER": "Runner",
    "FLATTEN": "Flatten",
}


def _discord_side_label(side) -> str:
    text = str(side or "").strip().upper()
    if text in ("BUY", "LONG"):
        return "LONG"
    if text in ("SELL", "SHORT"):
        return "SHORT"
    return text or "?"


def _discord_money(value) -> str:
    try:
        return f"${float(value):+,.2f}"
    except (TypeError, ValueError):
        return "n/a"


def _discord_price(value) -> str:
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "n/a"


def format_trade_entry_discord(symbol, side, strategy_tag, quantity, fill_price, stop_price, tp1_price, tp2_price) -> str:
    """Discord body for a filled entry. Pure formatter (no I/O)."""
    try:
        qty = int(round(float(quantity)))
    except (TypeError, ValueError):
        qty = 0
    return "\n".join(
        [
            f"**ENTRY FILLED** {symbol} {_discord_side_label(side)} x{qty} "
            f"[{strategy_discord_label(strategy_tag)}]",
            f"Fill: {_discord_price(fill_price)} | SL: {_discord_price(stop_price)} | "
            f"TP1: {_discord_price(tp1_price)} | TP2: {_discord_price(tp2_price)}",
        ]
    )


def format_trade_exit_discord(symbol, kind, quantity, price, pnl, daily_pnl=None) -> str:
    """Discord body for one recorded exit leg. Pure formatter (no I/O)."""
    label = EXIT_DISCORD_LABELS.get(str(kind or "").strip().upper(), str(kind or "").strip().upper())
    try:
        qty = int(round(float(quantity)))
    except (TypeError, ValueError):
        qty = 0
    lines = [
        f"**EXIT — {label}** {symbol} x{qty} @ {_discord_price(price)}",
        f"Leg PnL: {_discord_money(pnl)}",
    ]
    if daily_pnl is not None:
        lines.append(f"Daily PnL: {_discord_money(daily_pnl)}")
    return "\n".join(lines)


def format_safety_halt_discord(detail) -> str:
    """Discord body for a critical safety halt. Pure formatter (no I/O)."""
    return f"**SAFETY HALT** {detail}"


def missing_stop_detail(symbol, side, quantity) -> str:
    """Safety-halt detail for the missing-protective-stop watchdog."""
    try:
        held = int(round(float(quantity)))
    except (TypeError, ValueError):
        held = 0
    return (
        f"{symbol} {_discord_side_label(side)} x{held}: open position is "
        "missing its protective stop-loss order; auto-restore running "
        "this cycle — check the scanner log."
    )


def format_missing_stop_discord(symbol, side, quantity) -> str:
    """Discord body for the missing-protective-stop watchdog. Pure formatter."""
    return format_safety_halt_discord(missing_stop_detail(symbol, side, quantity))


# --- Rich Discord embeds (pro trading-feed style) -------------------
# Entry: emerald LONG / crimson SHORT. Exit: green/red by leg PnL.
# Safety halt: amber. Builders are pure (no I/O); _notify_* supplies
# live context (regime hints, trail, mode, thumbnail) at send time.

DISCORD_COLOR_LONG = 0x22C55E
DISCORD_COLOR_SHORT = 0xEF4444
DISCORD_COLOR_HALT = 0xF59E0B

EXIT_DISCORD_TITLES = {
    "TP1": "✅ {root} TP1 Hit @ {price}",
    "TP2": "✅ {root} TP2 Hit @ {price}",
    "STOP": "🛑 {root} Stop Loss @ {price}",
    "RUNNER": "🏁 {root} Runner Exit @ {price}",
    "FLATTEN": "🏁 {root} Flatten @ {price}",
}


def _discord_root(symbol) -> str:
    return SYMBOLS.get(symbol) or str(symbol or "")


def _discord_ts(timestamp=None) -> str:
    if timestamp is None:
        return datetime.now(ET).isoformat()
    if isinstance(timestamp, datetime):
        return timestamp.isoformat()
    return str(timestamp)


def _discord_footer(timestamp=None, mode=None) -> dict:
    text = f"🤖 HAL RSI-3000 · Not financial advice · {_discord_ts(timestamp)}"
    if mode:
        text = f"🤖 HAL RSI-3000 · {mode} Mode · Not financial advice · {_discord_ts(timestamp)}"
    return {"text": text}


def _discord_profit_pts(level, fill_price, side_label) -> float | None:
    try:
        level_f = float(level)
        fill_f = float(fill_price)
    except (TypeError, ValueError):
        return None
    return (fill_f - level_f) if side_label == "SHORT" else (level_f - fill_f)


def _discord_pts_text(level, fill_price, side_label) -> str:
    pts = _discord_profit_pts(level, fill_price, side_label)
    return "n/a" if pts is None else f"{pts:+.2f}"


def strategy_setup_summary(strategy_tag, side) -> str:
    """One-line 💡 setup summary for an entry embed."""
    if str(strategy_tag or "").strip().upper() == TREND_DONCHIAN_STRATEGY:
        return "Donchian Breakout (T3), riding 15m trend momentum"
    if _discord_side_label(side) == "SHORT":
        return "RSI Mean-Reversion (TTF), fading overbought 9-EMA stretch"
    return "RSI Mean-Reversion (TTF), fading oversold 9-EMA stretch"


def build_entry_embed(symbol, side, strategy_tag, quantity, fill_price, stop_price, tp1_price, tp2_price, trail_pct=None, regime_label=None, adx15=None, atr15_pct=None, timestamp=None, mode=None, thumbnail_url=None) -> dict:
    """Rich ENTRY embed for a filled entry. Pure builder (no I/O)."""
    side_label = _discord_side_label(side)
    root = _discord_root(symbol)
    try:
        qty = int(round(float(quantity)))
    except (TypeError, ValueError):
        qty = 0
    try:
        trail = float(trail_pct) if trail_pct is not None else None
    except (TypeError, ValueError):
        trail = None
    runner_line = (
        f"🏃 Runner: 1 contract (trail {trail:g}% / active stop)"
        if trail
        else "🏃 Runner: 1 contract (active stop)"
    )
    adx_text = "n/a"
    try:
        if adx15 is not None:
            adx_text = f"{float(adx15):.1f}"
    except (TypeError, ValueError):
        adx_text = "n/a"
    atr_text = "n/a"
    try:
        if atr15_pct is not None:
            atr_text = f"{float(atr15_pct):.2f}%"
    except (TypeError, ValueError):
        atr_text = "n/a"
    description = "\n".join(
        [
            f"🎯 TP1 {_discord_price(tp1_price)} ({_discord_pts_text(tp1_price, fill_price, side_label)} pts)",
            f"🎯 TP2 {_discord_price(tp2_price)} ({_discord_pts_text(tp2_price, fill_price, side_label)} pts)",
            runner_line,
            f"🛑 Stop {_discord_price(stop_price)} ({_discord_pts_text(stop_price, fill_price, side_label)} pts)",
            f"💡 {strategy_setup_summary(strategy_tag, side)}",
            f"📊 Regime: {regime_label or 'n/a'} · ADX15 {adx_text} · ATR15% {atr_text} · Qty {qty}",
        ]
    )
    side_word = "Short" if side_label == "SHORT" else "Long" if side_label == "LONG" else side_label
    embed: dict = {
        "title": f"🚨 {root} {side_word} @ {_discord_price(fill_price)}",
        "color": DISCORD_COLOR_SHORT if side_label == "SHORT" else DISCORD_COLOR_LONG,
        "description": description,
        "timestamp": _discord_ts(timestamp),
        "footer": _discord_footer(timestamp, mode),
    }
    url = str(thumbnail_url or "").strip()
    if url:
        embed["thumbnail"] = {"url": url}
    return embed


def build_exit_embed(symbol, kind, quantity, price, pnl, daily_pnl=None, remaining_qty=None, timestamp=None) -> dict:
    """Rich EXIT embed for one recorded exit leg. Pure builder (no I/O)."""
    root = _discord_root(symbol)
    kind_key = str(kind or "").strip().upper()
    template = EXIT_DISCORD_TITLES.get(kind_key, "✅ {root} {kind} @ {price}")
    title = template.format(root=root, kind=kind_key, price=_discord_price(price))
    try:
        pnl_value = float(pnl)
    except (TypeError, ValueError):
        pnl_value = 0.0
    lines = [f"Leg PnL: {_discord_money(pnl)}"]
    if remaining_qty is not None:
        try:
            remaining = int(round(float(remaining_qty)))
        except (TypeError, ValueError):
            remaining = None
        if remaining is not None:
            noun = "contract" if remaining == 1 else "contracts"
            lines.append(f"Remaining open: {remaining} {noun}")
    if daily_pnl is not None:
        lines.append(f"Daily PnL: {_discord_money(daily_pnl)}")
    return {
        "title": title,
        "color": DISCORD_COLOR_LONG if pnl_value >= 0 else DISCORD_COLOR_SHORT,
        "description": "\n".join(lines),
        "timestamp": _discord_ts(timestamp),
        "footer": _discord_footer(timestamp),
    }


def build_safety_halt_embed(detail, timestamp=None) -> dict:
    """Rich SAFETY HALT embed (amber). Pure builder (no I/O)."""
    return {
        "title": "⚠️ Safety Halt",
        "color": DISCORD_COLOR_HALT,
        "description": str(detail),
        "timestamp": _discord_ts(timestamp),
        "footer": _discord_footer(timestamp),
    }


def filter_alerts_by_mode(alerts, mode) -> list[dict]:
    """Alerts allowed under STRATEGY_MODE (mr_only / trend_only / both).

    Untagged alerts are MR. Invalid modes fall back to mr_only via
    ``normalize_strategy_mode``. Order is preserved; the shared basket
    arbitrator still ranks/caps the survivors per direction.
    """
    normalized = normalize_strategy_mode(mode)
    if normalized == "both":
        return list(alerts or [])
    keep_trend = normalized == "trend_only"
    return [
        alert
        for alert in (alerts or [])
        if (alert_strategy(alert) == TREND_DONCHIAN_STRATEGY) == keep_trend
    ]


def bracket_pcts_for_alert(alert: dict, stop_pct, target_pct, trail_pct, symbol_override: dict | None = None) -> tuple[float, float, float]:
    """(stop %, target %, trail %) for one alert's strategy leg.

    Trend (Donchian) legs use the validated trend bracket (stop 0.40%,
    target 0.60% with TP1 at half, runner trail 0.30%) — per-symbol
    overrides never change it. MR legs use the configured settings
    bracket, with STOP_LOSS_PCT / TAKE_PROFIT_PCT replaced by the
    symbol's SYMBOL_OVERRIDES row when present (TP1 stays at half the
    target via scaled_bracket_prices).
    """
    if alert_strategy(alert) == TREND_DONCHIAN_STRATEGY:
        return float(TREND_STOP_PCT), float(TREND_TARGET_PCT), float(TREND_TRAIL_PCT)
    override = symbol_override or {}
    return (
        float(override.get("STOP_LOSS_PCT", stop_pct)),
        float(override.get("TAKE_PROFIT_PCT", target_pct)),
        float(trail_pct),
    )


def filter_alerts_by_active_symbols(alerts, settings: dict | None) -> list[dict]:
    """Alerts whose symbol passes ACTIVE_SYMBOLS (empty/absent = all).

    Defense in depth behind main.py's identical filter (mirrors the
    STRATEGY_MODE double gate): inactive-symbol alerts never reach
    basket ranking or _consider. Alerts without a symbol pass through
    (intent parsing downstream rejects them as before).
    """
    roots = set(active_symbol_roots(settings))
    if len(roots) >= 3:
        return list(alerts or [])
    kept: list[dict] = []
    for alert in alerts or []:
        root = SYMBOLS.get(str(alert.get("symbol") or "")) if isinstance(alert, dict) else None
        if root is None or root in roots:
            kept.append(alert)
    return kept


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


def session_windows_from(settings: dict | None) -> list[tuple[str, str]]:
    """Configured SESSION_WINDOWS as (start, end) HH:MM pairs, or []."""
    raw = (settings or {}).get("SESSION_WINDOWS") or []
    windows: list[tuple[str, str]] = []
    if isinstance(raw, (list, tuple)):
        for item in raw:
            start = end = None
            if isinstance(item, (list, tuple)) and len(item) == 2:
                start, end = item
            elif isinstance(item, dict):
                start = item.get("start") or item.get("from")
                end = item.get("end") or item.get("to")
            if start is None or end is None:
                continue
            start_text, end_text = str(start).strip(), str(end).strip()
            if hhmm_minutes(start_text) is not None and hhmm_minutes(end_text) is not None:
                windows.append((start_text, end_text))
    return windows


def in_session_windows(now: datetime, windows: list[tuple[str, str]], tz=None) -> bool:
    """True inside any configured session window (CT, inclusive ends)."""
    if not windows:
        return True
    zone = tz or CT
    current = now.astimezone(zone) if now.tzinfo else now.replace(tzinfo=zone)
    minute = current.hour * 60 + current.minute
    valid = False
    for start, end in windows:
        start_min = hhmm_minutes(start)
        end_min = hhmm_minutes(end)
        if start_min is None or end_min is None:
            continue
        valid = True
        if start_min <= minute <= end_min:
            return True
    return not valid


def session_window_reason(now: datetime, windows: list[tuple[str, str]], tz=None) -> str | None:
    """SKIP_SESSION_WINDOW reason text, or None inside a session window."""
    if not windows or in_session_windows(now, windows, tz=tz):
        return None
    labels = ", ".join(f"{start}-{end}" for start, end in windows)
    return f"SKIP_SESSION_WINDOW: outside session windows ({labels} CT)"


def adx_regime_reason(adx15, threshold) -> str | None:
    """SKIP_ADX_REGIME reason text, or None when the chop gate allows.

    The gate allows entries only strictly below ``threshold`` on the
    last completed 15m ADX(14). A missing/non-finite ADX fails closed.
    A threshold of 0 (or None) disables the gate.
    """
    try:
        thr = float(threshold) if threshold is not None else None
    except (TypeError, ValueError):
        return None
    if thr is None or thr <= 0 or not math.isfinite(thr):
        return None
    try:
        value = float(adx15) if adx15 is not None else None
    except (TypeError, ValueError):
        value = None
    if value is None or not math.isfinite(value):
        return f"SKIP_ADX_REGIME: 15m ADX unavailable (gate < {thr:g})"
    if value >= thr:
        return f"SKIP_ADX_REGIME: ADX15 {value:.1f} >= {thr:g} chop gate"
    return None


def low_atr_regime_reason(atr15_pct, threshold) -> str | None:
    """SKIP_LOW_ATR_REGIME reason text, or None when the vol floor allows.

    The gate allows entries only when the last completed 15m ATR(14)
    percent (of its close) is at least ``threshold``. A missing/
    non-finite ATR% fails closed. A threshold of 0 (or None) disables
    the gate.
    """
    try:
        thr = float(threshold) if threshold is not None else None
    except (TypeError, ValueError):
        return None
    if thr is None or thr <= 0 or not math.isfinite(thr):
        return None
    try:
        value = float(atr15_pct) if atr15_pct is not None else None
    except (TypeError, ValueError):
        value = None
    if value is None or not math.isfinite(value):
        return f"SKIP_LOW_ATR_REGIME: 15m ATR% unavailable (gate >= {thr:g}%)"
    if value < thr:
        return f"SKIP_LOW_ATR_REGIME: ATR15 {value:.3f}% < {thr:g}% minimum volatility gate"
    return None


def bar_age_seconds(bar_time, now: datetime) -> float | None:
    """Seconds from a 1m bar's open timestamp to ``now``, or None.

    Future timestamps (clock skew) clamp to 0 — fresh, never stale.
    Unparseable/missing timestamps return None (callers fail closed).
    """
    if bar_time is None:
        return None
    try:
        opened = pd.Timestamp(bar_time)
    except Exception:
        return None
    if opened is None or pd.isna(opened):
        return None
    opened = opened.tz_localize("UTC") if opened.tzinfo is None else opened.tz_convert("UTC")
    current = pd.Timestamp(now)
    current = current.tz_localize("UTC") if current.tzinfo is None else current.tz_convert("UTC")
    return max(0.0, (current - opened).total_seconds())


def stale_bar_reason(
    bar_time,
    now: datetime,
    max_age_seconds: float = STALE_BAR_MAX_AGE_SECONDS,
    active_window: bool = True,
) -> str | None:
    """SKIP_STALE_DATA reason text, or None when the feed is fresh.

    Only applies during active entry windows (``active_window``);
    outside them the session/RTH gates block anyway. A bar exactly at
    the limit is allowed — only strictly older blocks. Missing or
    unparseable timestamps fail closed. The check is stateless, so
    entries resume automatically on the first cycle with a fresh bar.
    """
    if not active_window:
        return None
    try:
        limit = float(max_age_seconds)
    except (TypeError, ValueError):
        limit = float(STALE_BAR_MAX_AGE_SECONDS)
    if limit <= 0 or not math.isfinite(limit):
        return None
    age = bar_age_seconds(bar_time, now)
    if age is None:
        return (
            f"SKIP_STALE_DATA: latest 1m bar timestamp unavailable "
            f"(gate <= {limit:g}s old during entry windows)"
        )
    if age > limit:
        return (
            f"SKIP_STALE_DATA: latest 1m bar is {age:.0f}s old "
            f"(> {limit:g}s limit); entries resume when fresh bars arrive"
        )
    return None


def entry_slippage(symbol: str, side: str, signal_price, fill_price, quantity) -> dict | None:
    """Signed adverse entry slippage: fill vs the signal trigger price.

    Positive ticks/pct/usd = the fill was worse than the signal
    reference (paid up on a LONG, sold down on a SHORT); negative is a
    favourable fill. Returns None when either price is unusable, so
    pre-telemetry/recovered trades simply record no slippage.
    """
    try:
        signal = float(signal_price)
        fill = float(fill_price)
        qty = float(quantity)
    except (TypeError, ValueError):
        return None
    if signal <= 0 or fill <= 0 or qty <= 0 or not (math.isfinite(signal) and math.isfinite(fill)):
        return None
    root = SYMBOLS.get(symbol, symbol)
    tick = float(FUTURE_TICK.get(root, 0.01) or 0.01)
    multiplier = float(FUTURE_MULTIPLIER.get(root, 1.0) or 1.0)
    direction = 1.0 if str(side).upper() in ("BUY", "LONG") else -1.0
    adverse_points = direction * (fill - signal)
    return {
        "ticks": round(adverse_points / tick, 4) if tick > 0 else 0.0,
        "points": round(adverse_points, 4),
        "pct": round(adverse_points / signal * 100.0, 6),
        "usd": round(adverse_points * multiplier * qty, 2),
    }


def exit_slippage(symbol: str, side: str, planned_price, fill_price, quantity) -> dict | None:
    """Signed adverse exit slippage: actual fill vs the planned exit level.

    ``side`` is the ENTRY side. Positive = worse than planned (a LONG
    exit filled below its stop/TP, a SHORT exit filled above it);
    negative is favourable. Mirrors ``entry_slippage``'s convention.
    Returns None when either price is unusable.
    """
    try:
        planned = float(planned_price)
        fill = float(fill_price)
        qty = float(quantity)
    except (TypeError, ValueError):
        return None
    if planned <= 0 or fill <= 0 or qty <= 0 or not (math.isfinite(planned) and math.isfinite(fill)):
        return None
    root = SYMBOLS.get(symbol, symbol)
    tick = float(FUTURE_TICK.get(root, 0.01) or 0.01)
    multiplier = float(FUTURE_MULTIPLIER.get(root, 1.0) or 1.0)
    direction = 1.0 if str(side).upper() in ("BUY", "LONG") else -1.0
    adverse_points = -direction * (fill - planned)
    return {
        "ticks": round(adverse_points / tick, 4) if tick > 0 else 0.0,
        "points": round(adverse_points, 4),
        "pct": round(adverse_points / planned * 100.0, 6),
        "usd": round(adverse_points * multiplier * qty, 2),
    }


def _planned_exit_price(trade: dict, kind) -> float | None:
    """Planned level for an exit kind from the journal trade, if known."""
    key = {"TP1": "tp1", "TP2": "tp2", "STOP": "stop"}.get(str(kind or "").upper())
    if key is None:
        return None
    try:
        value = float(trade.get(key))
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def _execution_parts(fill) -> dict | None:
    """One IBKR execution as plain fields (Fill object or dict)."""
    if isinstance(fill, dict):
        contract = fill.get("contract") if isinstance(fill.get("contract"), dict) else fill
        execution = fill.get("execution") if isinstance(fill.get("execution"), dict) else fill
        def _get(src, *keys):
            for key in keys:
                if isinstance(src, dict) and src.get(key) is not None:
                    return src.get(key)
            return None
        root = _get(contract, "symbol", "root")
        local_symbol = _get(contract, "localSymbol", "local_symbol")
        moment_raw = _get(execution, "time", "timestamp", "date")
        price_raw = _get(execution, "price", "avgPrice", "avg_price")
        shares_raw = _get(execution, "shares", "quantity", "qty")
        side = str(_get(execution, "side", "action") or "").upper()
        exec_id = _get(execution, "execId", "exec_id", "id")
    else:
        contract = getattr(fill, "contract", None)
        execution = getattr(fill, "execution", fill)
        root = getattr(contract, "symbol", None)
        local_symbol = getattr(contract, "localSymbol", None)
        moment_raw = getattr(execution, "time", None)
        price_raw = getattr(execution, "price", None) or getattr(execution, "avgPrice", None)
        shares_raw = getattr(execution, "shares", None)
        side = str(getattr(execution, "side", "") or "").upper()
        exec_id = getattr(execution, "execId", None)
    try:
        price = float(price_raw)
        shares = float(shares_raw)
    except (TypeError, ValueError):
        return None
    if not root or price <= 0 or shares == 0:
        return None
    moment = moment_raw
    if isinstance(moment, str):
        try:
            moment = datetime.fromisoformat(moment.replace("Z", "+00:00"))
        except ValueError:
            moment = None
    if not isinstance(moment, datetime):
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=ET)
    return {
        "root": str(root).upper(),
        "local_symbol": local_symbol,
        "time": moment,
        "price": price,
        "qty": int(round(abs(shares))),
        "side": "BUY" if side in ("BOT", "BUY", "B") else "SELL",
        "exec_id": str(exec_id) if exec_id else None,
    }


def has_working_protective_stop(state: dict | None, working_trades=None) -> bool:
    """True when an open bracket currently has live downside protection.

    Protective = the fixed stop leg working, a working STP/TRAIL order
    among the symbol's working trades (covers legs the in-memory state
    lost track of), or — once the runner trail is active — a working
    trail leg. Duck-typed so tests can pass lightweight fakes.
    """
    state = state if isinstance(state, dict) else {}

    def _working(trade) -> bool:
        if trade is None:
            return False
        try:
            return bool(PaperTrader._order_is_working(trade))
        except Exception:
            return False

    if _working(state.get("stop_trade")):
        return True
    if state.get("trailing_active") and _working(state.get("trailing_trade")):
        return True
    for trade in working_trades or []:
        order_type = str(getattr(getattr(trade, "order", None), "orderType", "") or "").upper()
        if order_type.startswith("STP") or order_type == "TRAIL":
            if _working(trade):
                return True
    return False


def in_open_blackout(
    now: datetime,
    start: str | None = OPEN_BLACKOUT_START_CT,
    end: str | None = OPEN_BLACKOUT_END_CT,
    tz=None,
) -> bool:
    """True inside the opening-session blackout (default 08:30-08:50 CT).

    Half-open at minute granularity: 08:30 is blacked out, 08:50 is
    tradable again. An empty or invalid bound (or start >= end) disables
    the filter. Only order submission is blocked; indicators keep
    updating so the bot is ready the moment the window ends.
    """
    zone = tz or CT
    start_min = hhmm_minutes(start) if start else None
    end_min = hhmm_minutes(end) if end else None
    if start_min is None or end_min is None or start_min >= end_min:
        return False
    current = now.astimezone(zone) if now.tzinfo else now.replace(tzinfo=zone)
    minute = current.hour * 60 + current.minute
    return start_min <= minute < end_min


def open_blackout_reason(
    now: datetime,
    start: str | None = OPEN_BLACKOUT_START_CT,
    end: str | None = OPEN_BLACKOUT_END_CT,
) -> str | None:
    """SKIP_OPEN_BLACKOUT reason text, or None outside the blackout."""
    if not in_open_blackout(now, start, end):
        return None
    current = now.astimezone(CT) if now.tzinfo else now.replace(tzinfo=CT)
    return (
        f"SKIP_OPEN_BLACKOUT: entries blocked {start}-{end} CT "
        f"(now {current:%H:%M} CT)"
    )


def _trade_ct_date(trade: dict):
    """Chicago date a journal trade closed on, or None when unknown."""
    raw = trade.get("closed_at")
    if not raw:
        return None
    try:
        closed = datetime.fromisoformat(str(raw))
    except ValueError:
        return None
    if closed.tzinfo is None:
        return closed.replace(tzinfo=CT).date()
    return closed.astimezone(CT).date()


def directional_strike_state(
    trades,
    day=None,
    *,
    now: datetime | None = None,
    strike_limit: int = DIRECTION_LOSS_STRIKE_LIMIT,
) -> dict:
    """Per-direction consecutive-loss strikes from closed journal trades.

    Counts across the whole MES/MNQ/M2K basket combined (symbol is
    ignored): a losing close (total pnl < 0) adds a strike to its
    direction, a win/scratch close (pnl >= 0, matching
    :func:`classify_exit`) resets that direction's counter. Reaching
    ``strike_limit`` consecutive losses locks the direction for the rest
    of the Chicago day; a later win resets the counter but never unlocks
    it. Only trades closed on ``day`` (default: today's CT date) count,
    so every lockout resets at the next session automatically. Derived
    from the journal on demand, which makes it restart-safe.
    """
    target_day = day
    if target_day is None:
        current = now or datetime.now(CT)
        target_day = (
            current.replace(tzinfo=CT).date()
            if current.tzinfo is None
            else current.astimezone(CT).date()
        )
    state = {
        "LONG": {"consecutive_losses": 0, "locked": False},
        "SHORT": {"consecutive_losses": 0, "locked": False},
    }
    closed_trades = []
    for trade in trades or []:
        if not isinstance(trade, dict) or trade.get("status") != "CLOSED":
            continue
        if _trade_ct_date(trade) != target_day:
            continue
        direction = str(trade.get("direction") or "").upper()
        if direction not in state:
            side = str(trade.get("side") or "").upper()
            direction = "LONG" if side == "BUY" else "SHORT" if side == "SELL" else ""
        if direction not in state:
            continue
        try:
            closed_key = str(trade.get("closed_at") or "")
            pnl = float(trade.get("pnl") or 0)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(pnl):
            continue
        closed_trades.append((closed_key, direction, pnl))
    closed_trades.sort(key=lambda item: item[0])
    limit = max(1, int(strike_limit))
    for _closed_key, direction, pnl in closed_trades:
        row = state[direction]
        if pnl < 0:
            row["consecutive_losses"] += 1
            if row["consecutive_losses"] >= limit:
                row["locked"] = True
        else:
            row["consecutive_losses"] = 0
    return state


def strike_lockout_reason(state: dict | None, direction: str | None) -> str | None:
    """SKIP_2STRIKE_LOCKOUT reason text, or None when direction is free."""
    if direction not in ("LONG", "SHORT") or not isinstance(state, dict):
        return None
    row = state.get(direction) or {}
    if not row.get("locked"):
        return None
    losses = int(row.get("consecutive_losses") or 0)
    return (
        f"SKIP_2STRIKE_LOCKOUT: {direction} locked for today after "
        f"{losses} consecutive losses across MES/MNQ/M2K"
    )


def trend_slope_reason(direction, price, metrics: dict | None, multiplier: float) -> str | None:
    """SKIP_EMA_SLOPE reason text, or None when the trend filter allows.

    ``metrics`` carries the completed-bar 5m ``ema20``/``slope``/``atr14``
    values. Missing metrics fail open (None), exactly like the extension
    guard's missing-input rule.
    """
    if direction not in ("LONG", "SHORT") or not isinstance(metrics, dict):
        return None
    ema20 = metrics.get("ema20")
    slope = metrics.get("slope")
    atr14 = metrics.get("atr14")
    if not ema_slope_blocked(direction, price, ema20, slope, atr14, multiplier):
        return None
    try:
        mult = float(multiplier)
        threshold = mult * float(atr14)
    except (TypeError, ValueError):
        return None
    if direction == "SHORT":
        return (
            f"SKIP_EMA_SLOPE: SHORT blocked, 5m EMA20 slope {float(slope):.4f} "
            f"> {mult:.2f}xATR14 {float(atr14):.4f} (thr {threshold:.4f}) "
            f"and price {float(price):.2f} above EMA20 {float(ema20):.2f}"
        )
    return (
        f"SKIP_EMA_SLOPE: LONG blocked, 5m EMA20 slope {float(slope):.4f} "
        f"< -{mult:.2f}xATR14 {float(atr14):.4f} (thr {-threshold:.4f}) "
        f"and price {float(price):.2f} below EMA20 {float(ema20):.2f}"
    )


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


def _alert_rsi_values(alert: dict) -> list[float]:
    """RSI values carried on the alert itself (per-symbol RSI fields)."""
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
    return values


def extremity_from_alert(alert: dict, oversold: float = 30.0, overbought: float = 70.0) -> float:
    """HA-RSI extremity carried on the alert itself (per-symbol RSI fields)."""
    return rsi_extremity(alert.get("direction"), _alert_rsi_values(alert), oversold, overbought)


# --- Cross-index basket ranking: normalized setup score -------------------
# Two-pass execution: the scan collects every qualifying candidate first
# (master-entry score/extension gate in main.py, then the trader
# guardrails in _consider), and only then does the basket arbitrator rank
# and cap them. Ranking uses ONE normalized score so MES, MNQ, and M2K
# setups compare on an equal scale regardless of index price level:
#
#   extremity (RSI points beyond the entry threshold)
#     LONG:  oversold_threshold  - min(RSI_1m, RSI_3m, RSI_5m)
#     SHORT: max(RSI_1m, RSI_3m, RSI_5m) - overbought_threshold
#   stretch (average-range units from the 1m 9-EMA, signed with the trade)
#     LONG:  (reference_price - ema9_1m) / avg_range_1m
#     SHORT: (ema9_1m - reference_price) / avg_range_1m
#   score = extremity + SETUP_STRETCH_WEIGHT * stretch
#
# Missing RSI data scores -inf (weakest, mirroring rsi_extremity);
# missing EMA9/average-range/reference data contributes stretch 0.0.
SETUP_STRETCH_WEIGHT = 2.0


def _finite_float(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _one_minute_value(*candidates) -> float | None:
    """First finite value from per-timeframe dicts ({1: v}) or scalars."""
    for candidate in candidates:
        if isinstance(candidate, dict):
            for key in (1, "1"):
                if candidate.get(key) is not None:
                    value = _finite_float(candidate.get(key))
                    if value is not None:
                        return value
        elif candidate is not None:
            value = _finite_float(candidate)
            if value is not None:
                return value
    return None


def _confluence_score(alert: dict) -> float:
    try:
        return float(alert.get("score") or 0)
    except (TypeError, ValueError):
        return 0.0


def _score_components(alert: dict, row, oversold: float, overbought: float) -> dict:
    direction = str(alert.get("direction") or "").upper()
    values = _rsi_values_from_row(row) if isinstance(row, dict) else []
    if not values:
        values = _alert_rsi_values(alert)
    extremity = rsi_extremity(direction, values, oversold, overbought)
    stretch = 0.0
    if direction in ("LONG", "SHORT"):
        reference = _one_minute_value(alert.get("reference_price"))
        if reference is None and isinstance(row, dict):
            reference = _one_minute_value(row.get("close"))
        ema9 = _one_minute_value(
            row.get("ema9") if isinstance(row, dict) else None,
            alert.get("ema9_1m"),
            alert.get("ema9"),
        )
        avg_range = _one_minute_value(
            row.get("avg_range") if isinstance(row, dict) else None,
            alert.get("avg_range_1m"),
            alert.get("avg_range"),
        )
        if reference is not None and ema9 is not None and avg_range is not None and avg_range > 0:
            if direction == "LONG":
                stretch = (reference - ema9) / avg_range
            else:
                stretch = (ema9 - reference) / avg_range
    score = extremity + SETUP_STRETCH_WEIGHT * stretch if math.isfinite(extremity) else float("-inf")
    return {"direction": direction, "extremity": extremity, "stretch": stretch, "score": score}


def setup_score(alert: dict, row=None, settings: dict | None = None) -> dict:
    """Normalized cross-index setup score for one candidate alert.

    Returns {"direction", "extremity", "stretch", "score"}; see the
    formula block above. RSI values prefer the scan row (full 1m/3m/5m
    set), then the alert's own RSI fields; EMA9/average-range prefer the
    row's 1m entries, then the alert's ``ema9_1m``/``avg_range_1m``.
    Thresholds come from settings (RSI_OVERSOLD/RSI_OVERBOUGHT).
    """
    active = coerce_settings(settings) if settings is not None else coerce_settings({})
    return _score_components(
        alert, row, float(active.get("RSI_OVERSOLD", 30)), float(active.get("RSI_OVERBOUGHT", 70))
    )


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


def _rows_by_symbol(rows) -> dict[str, dict]:
    """Scan rows keyed by upper-cased symbol (list rows or a symbol dict)."""
    mapping: dict[str, dict] = {}
    if isinstance(rows, dict):
        for symbol, row in rows.items():
            if isinstance(row, dict):
                mapping[str(symbol).upper()] = row
        return mapping
    for row in rows or []:
        if isinstance(row, dict) and row.get("symbol"):
            mapping[str(row["symbol"]).upper()] = row
    return mapping


def rank_signals(alerts: list[dict], rows=None, settings: dict | None = None) -> list[dict]:
    """Rank qualifying signals by normalized setup score, strongest first.

    ``score = extremity + SETUP_STRETCH_WEIGHT * stretch`` (see
    ``setup_score``). Ties break on extremity, then confluence score,
    then SPY/QQQ/IWM order. With no EMA9/average-range data the stretch
    leg is 0 and ranking reduces to the previous HA-RSI extremity order.
    """
    active = coerce_settings(settings) if settings is not None else coerce_settings({})
    oversold = float(active.get("RSI_OVERSOLD", 30))
    overbought = float(active.get("RSI_OVERBOUGHT", 70))
    row_by_symbol = _rows_by_symbol(rows)

    def key(alert: dict):
        symbol = str(alert.get("symbol") or "").upper()
        components = _score_components(alert, row_by_symbol.get(symbol), oversold, overbought)
        return (
            components["score"],
            components["extremity"],
            _confluence_score(alert),
            -_SYMBOL_ORDER.get(symbol, 99),
        )

    return sorted(alerts or [], key=key, reverse=True)


def select_best_signals(
    alerts: list[dict],
    rows=None,
    settings: dict | None = None,
    max_concurrent: int | None = None,
) -> list[dict]:
    """Top ``max_concurrent`` ranked signals (default: configured cap, 3)."""
    if max_concurrent is None:
        raw = _settings_value(
            settings,
            "max_concurrent_positions",
            "MAX_CONCURRENT_POSITIONS",
            default=DEFAULT_MAX_CONCURRENT_POSITIONS,
        )
        try:
            max_concurrent = int(raw)
        except (TypeError, ValueError):
            max_concurrent = int(DEFAULT_MAX_CONCURRENT_POSITIONS)
    limit = max(0, int(max_concurrent))
    if limit == 0:
        return []
    return rank_signals(alerts, rows, settings)[:limit]


def select_single_best(
    alerts: list[dict],
    rows=None,
    settings: dict | None = None,
) -> list[dict]:
    """Single best-signal arbitrator for one scan cycle.

    At most one signal submits per cycle (the strongest HA-RSI extreme),
    even when max_concurrent_positions allows 1 trade per index (3)
    across cycles. A cap of 0 still blocks every cycle.
    """
    raw = _settings_value(
        settings,
        "max_concurrent_positions",
        "MAX_CONCURRENT_POSITIONS",
        default=DEFAULT_MAX_CONCURRENT_POSITIONS,
    )
    try:
        cap = int(raw)
    except (TypeError, ValueError):
        cap = int(DEFAULT_MAX_CONCURRENT_POSITIONS)
    if cap <= 0:
        return []
    return rank_signals(alerts, rows, settings)[:1]


def _same_side_cap(settings: dict | None = None, override: int | None = None) -> int:
    """MAX_CONCURRENT_SAME_SIDE (default 1), defensively clamped to 0..3."""
    if override is not None:
        try:
            return max(0, min(3, int(override)))
        except (TypeError, ValueError):
            pass
    raw = _settings_value(
        settings,
        "max_concurrent_same_side",
        "MAX_CONCURRENT_SAME_SIDE",
        default=DEFAULT_MAX_CONCURRENT_SAME_SIDE,
    )
    try:
        cap = int(raw)
    except (TypeError, ValueError):
        cap = int(DEFAULT_MAX_CONCURRENT_SAME_SIDE)
    return max(0, min(3, cap))


def format_setup_score(value: float) -> str:
    number = _finite_float(value)
    return "n/a" if number is None else f"{number:.2f}"


def select_basket_candidates(
    alerts: list[dict],
    rows=None,
    settings: dict | None = None,
    *,
    open_side_counts: dict | None = None,
    max_same_side: int | None = None,
) -> tuple[list[dict], list[dict]]:
    """Two-pass basket selection: rank per direction, cap same-side count.

    Candidates are scored with ``setup_score`` and ranked within their
    direction (LONG and SHORT rank independently). At most
    ``max_same_side`` candidates per direction are selected, after
    subtracting positions already open in that direction
    (``open_side_counts``, e.g. {"LONG": 1, "SHORT": 0}) — so with the
    default cap of 1, one open MES LONG blocks every other LONG this
    cycle while SHORTs still rank on their own. Skipped candidates are
    returned with their score, the winning symbol/score for that
    direction, the cap, and the open count, so callers can log
    ``SKIP_BASKET_RANK`` with the comparison. Alerts with a
    missing/unknown direction pass through unranked (``intent_from_alert``
    drops them downstream, as before). Returns (selected, skipped) with
    selected ordered strongest-first across both directions.
    """
    active = coerce_settings(settings) if settings is not None else coerce_settings({})
    cap = _same_side_cap(active, max_same_side)
    oversold = float(active.get("RSI_OVERSOLD", 30))
    overbought = float(active.get("RSI_OVERBOUGHT", 70))
    counts = {"LONG": 0, "SHORT": 0}
    for direction, count in (open_side_counts or {}).items():
        key = str(direction).upper()
        if key in counts:
            try:
                counts[key] = max(0, int(count))
            except (TypeError, ValueError):
                pass
    row_by_symbol = _rows_by_symbol(rows)

    scored = []
    passthrough = []
    for alert in alerts or []:
        if not isinstance(alert, dict):
            passthrough.append(alert)
            continue
        symbol = str(alert.get("symbol") or "").upper()
        components = _score_components(alert, row_by_symbol.get(symbol), oversold, overbought)
        if components["direction"] not in ("LONG", "SHORT"):
            passthrough.append(alert)
            continue
        scored.append((alert, components))

    def rank_key(item):
        alert, components = item
        symbol = str(alert.get("symbol") or "").upper()
        return (
            components["score"],
            components["extremity"],
            _confluence_score(alert),
            -_SYMBOL_ORDER.get(symbol, 99),
        )

    selected: list[tuple[dict, dict]] = []
    skipped: list[dict] = []
    for direction in ("LONG", "SHORT"):
        group = sorted(
            (item for item in scored if item[1]["direction"] == direction),
            key=rank_key,
            reverse=True,
        )
        if not group:
            continue
        slots = max(0, cap - counts[direction])
        winners, losers = group[:slots], group[slots:]
        selected.extend(winners)
        winner_alert, winner_components = winners[0] if winners else group[0]
        for alert, components in losers:
            skipped.append(
                {
                    "symbol": str(alert.get("symbol") or "").upper(),
                    "direction": direction,
                    "score": components["score"],
                    "extremity": components["extremity"],
                    "stretch": components["stretch"],
                    "winner_symbol": str(winner_alert.get("symbol") or "").upper(),
                    "winner_score": winner_components["score"],
                    "cap": cap,
                    "open_count": counts[direction],
                }
            )
    selected.sort(key=rank_key, reverse=True)
    return [alert for alert, _components in selected] + passthrough, skipped


# Backwards-compatible name for the per-cycle arbitrator.
arbitrate_single_best = select_single_best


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
        self._pnl_day = None  # America/Chicago date the reqPnL sub belongs to
        self._subs_dirty = False  # set on (dis)connect; resubscribe next chance
        self._events_wired = False
        self._halted = False
        self._halt_day = None
        self._halt_logged = False
        # One Discord safety-halt alert per daily-loss episode (cleared
        # with the halt on the next ET trading day).
        self._halt_discord_notified = False
        self._cooldown: dict[tuple[str, str], float] = {}
        self._batch_pending: set[str] = set()
        self._next_connect_attempt = 0.0
        self._logged_disabled = False
        self._logged_pnl_gap = False
        self._journal: list[dict] = []
        self._max_shares = MAX_SHARES_PER_TRADE
        self._max_loss = MAX_DAILY_LOSS
        self._strategy_mode = normalize_strategy_mode(DEFAULT_STRATEGY_MODE)
        # Hard account drawdown shield: peak NetLiquidation since process
        # start, last equity seen, and the latched halt reason. The latch
        # never clears within the process (a restart re-seeds the peak at
        # the then-current equity); refreshed each process() cycle.
        self._max_account_drawdown_pct = float(MAX_ACCOUNT_DRAWDOWN_PCT)
        self._equity_peak: float | None = None
        self._last_equity: float | None = None
        self._drawdown_reason: str | None = None
        self._stop_pct = 0.12
        self._target_pct = 0.24
        self._trail_pct = DEFAULT_TRAIL_PCT
        self._enabled = False
        # Smart anti-overtrading settings (refreshed from settings.json each cycle).
        # Default 3 = 1 active trade per index; 1 = global lock.
        self._max_concurrent = int(DEFAULT_MAX_CONCURRENT_POSITIONS)
        # Same-direction basket cap (default 1): at most one index open
        # per direction at any moment; refreshed each process() cycle.
        self._max_concurrent_same_side = int(DEFAULT_MAX_CONCURRENT_SAME_SIDE)
        self._cooldown_loss_minutes = 20.0
        self._cooldown_win_minutes = 5.0
        self._rth_start = "08:45"
        self._rth_end = "14:55"
        # Trend-protection settings (refreshed from settings.json each cycle).
        self._open_blackout_start = OPEN_BLACKOUT_START_CT
        self._open_blackout_end = OPEN_BLACKOUT_END_CT
        self._ema_slope_multiplier = float(EMA_SLOPE_ATR_MULTIPLIER)
        self._enable_ema_slope_filter = bool(ENABLE_EMA_SLOPE_FILTER)
        self._enable_dynamic_tp2 = bool(ENABLE_DYNAMIC_TP2)
        self._adx15_max_threshold = float(ADX15_MAX_THRESHOLD)
        self._min_atr15_pct = float(MIN_ATR15_PCT)
        self._session_windows: list[tuple[str, str]] = []
        self._journal_path = Path(journal_path) if journal_path is not None else TRADE_JOURNAL_PATH
        self._cooldown_path = Path(cooldown_path) if cooldown_path is not None else COOLDOWN_STATE_PATH
        self._trades: list[dict] = _read_json_list(self._journal_path)
        self._exit_cooldowns: dict[str, dict] = {}
        self._load_exit_cooldowns()
        # Live scaled brackets keyed by equity label, for TP/trailing management.
        self._scaled_positions: dict[str, dict] = {}
        # 1m 50-EMA hints keyed by equity label (fed by main.py from the
        # scan rows and by process() from alerts). ``ema50_provider`` may
        # be set (callable(symbol) -> float|None, or a dict) by tests /
        # embedders to supply the EMA without the data feed; when set it
        # is authoritative. With neither, _live_ema50 reads the shared
        # data feed only when it is already connected (never opens a
        # socket itself), else TP2 keeps its static fallback target.
        self._ema50_hints: dict[str, float] = {}
        # Live 1m price hints keyed by equity label (fed by main.py from
        # the scan rows each cycle). Used by the hard initial-stop
        # watchdog for open symbols with no fresh alert this cycle.
        self._price_hints: dict[str, float] = {}
        self.ema50_provider = None
        # 5m trend hints keyed by equity label (fed by main.py from the
        # scan rows and by process() from alerts): completed-bar EMA20,
        # its 3-bar slope, and ATR14 for the SKIP_EMA_SLOPE guard.
        # ``trend5_provider`` (callable(symbol) -> dict|None, or a dict)
        # is authoritative when set, for tests/embedders; with neither,
        # _live_trend5 reads the shared data feed only when already
        # connected (never opens a socket), else the filter fails open.
        self._trend5_hints: dict[str, dict] = {}
        self.trend5_provider = None
        # Last completed 15m ADX(14) hints keyed by equity label (fed by
        # main.py from the scan rows and by process() from alerts) for
        # the SKIP_ADX_REGIME chop gate.
        self._adx15_hints: dict[str, float] = {}
        # Last completed 15m ATR(14) percent hints, same feeders, for
        # the SKIP_LOW_ATR_REGIME minimum-volatility floor.
        self._atr15_pct_hints: dict[str, float] = {}
        # Per-symbol overrides + active gate (refreshed from settings
        # each process() cycle; defaults = no overrides, all active).
        self._symbol_overrides: dict[str, dict] = {}
        self._active_roots: list[str] = ["MES", "MNQ", "M2K"]
        # Latest 1m bar-open timestamps per symbol (fed by main.py from
        # the scan rows and by process() from alerts) for the
        # SKIP_STALE_DATA guard. ``bar_time_provider`` (callable/dict)
        # is authoritative when set, for tests/embedders.
        self._bar_time_hints: dict[str, object] = {}
        self.bar_time_provider = None
        # Daily blocked-signal telemetry (nightly_review.TRACKED_SKIP_TOKENS):
        # CT date -> token counts, incremented in _record as denials are
        # logged and exposed via snapshot()/runtime_state.json.
        self._daily_skip_counts: dict[str, dict[str, int]] = {}
        # Bracket-integrity watchdog state: symbols already Discord-
        # alerted for a missing protective stop in the current episode
        # (cleared as soon as protection is seen working again).
        self._missing_stop_alerted: set[str] = set()
        # Discord webhook override for watchdog alerts (tests/embedders);
        # None resolves DISCORD_WEBHOOK_URL from the environment/config.
        self.discord_webhook_url: str | None = None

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
        if not order_qty_ok(self._max_shares):
            # Defense in depth (settings already lock order_qty to 3):
            # refuse every new entry this cycle; open-position exit
            # management/watchdog below still runs.
            log.error(
                "order_qty=%s is not exactly %s contracts; refusing all new entries",
                self._max_shares, REQUIRED_ORDER_QTY,
            )
        try:
            self._max_loss = float(
                active.get(
                    "MAX_DAILY_LOSS_USD",
                    active.get("MAX_DAILY_LOSS", MAX_DAILY_LOSS),
                )
            )
        except (TypeError, ValueError):
            self._max_loss = float(MAX_DAILY_LOSS)
        if not math.isfinite(self._max_loss) or self._max_loss <= 0:
            self._max_loss = float(MAX_DAILY_LOSS)
        self._strategy_mode = normalize_strategy_mode(active.get("STRATEGY_MODE"))
        # Regime label context for entry embeds (display only).
        try:
            self._trend_adx_min = float(active.get("TREND_ADX_MIN", 30.0))
        except (TypeError, ValueError):
            self._trend_adx_min = 30.0
        if not math.isfinite(self._trend_adx_min):
            self._trend_adx_min = 30.0
        try:
            self._max_account_drawdown_pct = float(
                active.get("MAX_ACCOUNT_DRAWDOWN_PCT", MAX_ACCOUNT_DRAWDOWN_PCT)
            )
        except (TypeError, ValueError):
            self._max_account_drawdown_pct = float(MAX_ACCOUNT_DRAWDOWN_PCT)
        if not math.isfinite(self._max_account_drawdown_pct) or self._max_account_drawdown_pct < 0:
            self._max_account_drawdown_pct = float(MAX_ACCOUNT_DRAWDOWN_PCT)
        self._stop_pct = float(active["STOP_LOSS_PCT"])
        self._target_pct = float(active["TAKE_PROFIT_PCT"])
        try:
            self._trail_pct = float(active.get("TRAIL_PCT", active.get("trail_pct", DEFAULT_TRAIL_PCT)))
        except (TypeError, ValueError):
            self._trail_pct = DEFAULT_TRAIL_PCT
        # TRAIL_PCT=0 is a real setting (runner rides the fixed stop with
        # no trailing stop); only a missing/non-finite/negative value
        # falls back to the default.
        if not math.isfinite(self._trail_pct) or self._trail_pct < 0:
            self._trail_pct = DEFAULT_TRAIL_PCT
        try:
            self._max_concurrent = int(
                active.get("MAX_CONCURRENT_POSITIONS", DEFAULT_MAX_CONCURRENT_POSITIONS)
            )
        except (TypeError, ValueError):
            self._max_concurrent = int(DEFAULT_MAX_CONCURRENT_POSITIONS)
        self._max_concurrent_same_side = _same_side_cap(active)
        self._cooldown_loss_minutes = float(active.get("COOLDOWN_LOSS_MINUTES", 20))
        self._cooldown_win_minutes = float(active.get("COOLDOWN_WIN_MINUTES", 5))
        self._rth_start = str(active.get("RTH_START_CT", "08:45") or "")
        self._rth_end = str(active.get("RTH_END_CT", "14:55") or "")
        self._open_blackout_start = str(
            active.get("OPEN_BLACKOUT_START_CT", OPEN_BLACKOUT_START_CT) or ""
        )
        self._open_blackout_end = str(
            active.get("OPEN_BLACKOUT_END_CT", OPEN_BLACKOUT_END_CT) or ""
        )
        try:
            self._ema_slope_multiplier = float(
                active.get("EMA_SLOPE_ATR_MULTIPLIER", EMA_SLOPE_ATR_MULTIPLIER)
            )
        except (TypeError, ValueError):
            self._ema_slope_multiplier = float(EMA_SLOPE_ATR_MULTIPLIER)
        if not math.isfinite(self._ema_slope_multiplier) or self._ema_slope_multiplier < 0:
            self._ema_slope_multiplier = float(EMA_SLOPE_ATR_MULTIPLIER)
        self._enable_ema_slope_filter = bool(
            active.get("ENABLE_EMA_SLOPE_FILTER", ENABLE_EMA_SLOPE_FILTER)
        )
        self._enable_dynamic_tp2 = bool(active.get("ENABLE_DYNAMIC_TP2", ENABLE_DYNAMIC_TP2))
        try:
            self._adx15_max_threshold = float(
                active.get("ADX15_MAX_THRESHOLD", ADX15_MAX_THRESHOLD)
            )
        except (TypeError, ValueError):
            self._adx15_max_threshold = float(ADX15_MAX_THRESHOLD)
        if not math.isfinite(self._adx15_max_threshold) or self._adx15_max_threshold < 0:
            self._adx15_max_threshold = float(ADX15_MAX_THRESHOLD)
        try:
            self._min_atr15_pct = float(active.get("MIN_ATR15_PCT", MIN_ATR15_PCT))
        except (TypeError, ValueError):
            self._min_atr15_pct = float(MIN_ATR15_PCT)
        if not math.isfinite(self._min_atr15_pct) or self._min_atr15_pct < 0:
            self._min_atr15_pct = float(MIN_ATR15_PCT)
        self._session_windows = session_windows_from(active)
        self._symbol_overrides = normalize_symbol_overrides(active.get("SYMBOL_OVERRIDES"))
        self._active_roots = active_symbol_roots(active)

        current = now or datetime.now(ET)
        self._roll_halt_day(current)
        # Daily PnL is today-only (America/Chicago): roll the reqPnL
        # subscription at the CT trading-day boundary so yesterday's
        # figure can never freeze on the badge / kill switch.
        self._roll_pnl_day(current)
        if not self._ensure_connected():
            return self._record(["paper gateway unavailable; entries skipped"])
        if self._subs_dirty:
            self._resubscribe_all()

        assert self.ib is not None
        self.ib.sleep(0.2)
        acct = self._account_pnl(current)
        pnl = acct["daily_pnl"]
        # Hard account drawdown shield: refresh the peak/latch from this
        # cycle's NetLiquidation before any order is considered. A trip
        # blocks NEW entries only (see _consider); exit management below
        # still runs, unlike the daily-loss kill switch.
        self._refresh_drawdown_shield(acct.get("net_liquidation"))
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
        price_hints = {
            str(alert.get("symbol")): float(alert["reference_price"])
            for alert in alerts
            if isinstance(alert, dict) and alert.get("symbol") and alert.get("reference_price")
        }
        # Scanner-row price hints (main.py) fill symbols with no fresh
        # alert, so the initial-stop watchdog sees a live price for
        # every open position each cycle.
        for hint_symbol, hint_price in (getattr(self, "_price_hints", None) or {}).items():
            try:
                hint_value = float(hint_price)
            except (TypeError, ValueError):
                continue
            if hint_value > 0:
                price_hints.setdefault(str(hint_symbol), hint_value)
        # Alert-carried 1m 50-EMA values refresh the TP2 tracking hints
        # (main.py also seeds hints from the scan rows each cycle, which
        # covers open positions on symbols with no fresh alert).
        for alert in alerts:
            if not isinstance(alert, dict) or not alert.get("symbol"):
                continue
            raw_ema = alert.get("ema50_1m")
            if raw_ema is None and isinstance(alert.get("ema50"), dict):
                raw_ema = alert["ema50"].get(1, alert["ema50"].get("1"))
            elif raw_ema is None:
                raw_ema = alert.get("ema50")
            try:
                ema_value = float(raw_ema) if raw_ema is not None else None
            except (TypeError, ValueError):
                ema_value = None
            if ema_value is not None and ema_value > 0:
                self._ema50_hints[str(alert["symbol"])] = ema_value
        # Alert-carried 5m trend values refresh the SKIP_EMA_SLOPE hints
        # (main.py also seeds hints from the scan rows each cycle).
        for alert in alerts:
            if not isinstance(alert, dict) or not alert.get("symbol"):
                continue
            try:
                trend_hint = {
                    "ema20": float(alert.get("ema20_5m")),
                    "slope": float(alert.get("ema20_slope_5m")),
                    "atr14": float(alert.get("atr14_5m")),
                }
            except (TypeError, ValueError):
                continue
            if all(math.isfinite(value) for value in trend_hint.values()):
                if not hasattr(self, "_trend5_hints") or self._trend5_hints is None:
                    self._trend5_hints = {}
                self._trend5_hints[str(alert["symbol"])] = trend_hint
        # Alert-carried 15m ADX values refresh the SKIP_ADX_REGIME hints
        # (main.py also seeds hints from the scan rows each cycle).
        for alert in alerts:
            if not isinstance(alert, dict) or not alert.get("symbol"):
                continue
            try:
                adx_value = float(alert.get("adx15")) if alert.get("adx15") is not None else None
            except (TypeError, ValueError):
                adx_value = None
            if adx_value is not None and math.isfinite(adx_value):
                if not hasattr(self, "_adx15_hints") or self._adx15_hints is None:
                    self._adx15_hints = {}
                self._adx15_hints[str(alert["symbol"])] = adx_value
        # Alert-carried 15m ATR% values refresh the SKIP_LOW_ATR_REGIME
        # hints (main.py also seeds hints from the scan rows each cycle).
        for alert in alerts:
            if not isinstance(alert, dict) or not alert.get("symbol"):
                continue
            try:
                atr_value = float(alert.get("atr15_pct")) if alert.get("atr15_pct") is not None else None
            except (TypeError, ValueError):
                atr_value = None
            if atr_value is not None and math.isfinite(atr_value):
                if not hasattr(self, "_atr15_pct_hints") or self._atr15_pct_hints is None:
                    self._atr15_pct_hints = {}
                self._atr15_pct_hints[str(alert["symbol"])] = atr_value
        # Alert-carried latest-1m-bar timestamps refresh the SKIP_STALE_DATA
        # hints (main.py also seeds hints from the scan rows each cycle).
        for alert in alerts:
            if not isinstance(alert, dict) or not alert.get("symbol"):
                continue
            bar_time = alert.get("bar_time") or alert.get("latest_bar_time")
            if bar_time is not None:
                if not hasattr(self, "_bar_time_hints") or self._bar_time_hints is None:
                    self._bar_time_hints = {}
                self._bar_time_hints[str(alert["symbol"])] = bar_time
        actions.extend(self._manage_scaled_exits(current, price_hints=price_hints))
        # Start any deferred post-exit cooldown whose trade is now verified
        # flat at IBKR (e.g. a flatten that filled between cycles).
        self._reconcile_closed_trade_cooldowns(current)
        # Two-pass basket selection: every qualifying candidate was
        # collected above; now rank per direction by normalized setup
        # score and cap same-side exposure, counting positions already
        # open in that direction. Losers log SKIP_BASKET_RANK with their
        # score vs the direction winner; the opposite direction ranks
        # independently. _consider still re-checks every guardrail
        # (blackout/strike/slope/cooldown/flat-lock) before submitting,
        # and a denied winner does not backfill lower-ranked candidates.
        # Strategy-mode gate (defense in depth behind main.py's filter):
        # mr_only drops TREND_DONCHIAN alerts, trend_only drops MR alerts,
        # both passes everything into the shared basket.
        mode_now = normalize_strategy_mode(getattr(self, "_strategy_mode", "mr_only"))
        filtered_alerts = filter_alerts_by_mode(alerts, mode_now)
        if len(filtered_alerts) != len(alerts):
            log.info(
                "STRATEGY_MODE=%s: filtered %d alert(s) before basket",
                mode_now, len(alerts) - len(filtered_alerts),
            )
        alerts = filtered_alerts
        # Active-symbol gate (defense in depth behind main.py): alerts
        # for symbols outside ACTIVE_SYMBOLS never reach the basket.
        active_filtered = filter_alerts_by_active_symbols(alerts, active)
        if len(active_filtered) != len(alerts):
            log.info(
                "ACTIVE_SYMBOLS=%s: filtered %d alert(s) before basket",
                ",".join(getattr(self, "_active_roots", []) or []),
                len(alerts) - len(active_filtered),
            )
        alerts = active_filtered
        open_counts = self._open_side_counts()
        alerts, basket_skipped = select_basket_candidates(
            alerts,
            settings=active,
            open_side_counts=open_counts,
            max_same_side=getattr(
                self, "_max_concurrent_same_side", int(DEFAULT_MAX_CONCURRENT_SAME_SIDE)
            ),
        )
        for skip in basket_skipped:
            side = "BUY" if skip["direction"] == "LONG" else "SELL"
            line = (
                f"skip {skip['symbol']} {side}: SKIP_BASKET_RANK "
                f"score={format_setup_score(skip['score'])} vs {skip['winner_symbol']} "
                f"score={format_setup_score(skip['winner_score'])} "
                f"(same-side cap {skip['cap']}, open {skip['direction']}={skip['open_count']})"
            )
            log.info("%s", line)
            actions.append(line)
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
        lines = [f"flatten sent for {', '.join(held)}"]
        # Forced post-flatten reconciliation: fills/PnL at IBKR lag the
        # order placement, so re-query positions, executions (all
        # client IDs), and PnL now and again after a 2s retry wait.
        # Without this the dashboard badge froze at its pre-flatten
        # value while IBKR had already booked the closing fills.
        try:
            lines.extend(self._post_flatten_sync(held))
        except Exception:
            log.warning("Post-flatten sync failed", exc_info=True)
            lines.append("post-flatten sync failed; next cycle will re-read IBKR state")
        return self._record(lines)

    def snapshot(self) -> dict:
        """Paper P&L, positions, and the local fill log. Safe when disconnected.

        P&L fields are IBKR's own numbers only (accountValues
        RealizedPnL/UnrealizedPnL/NetLiquidation, fresh request, with
        reqPnL fields as fallback): realized_pnl, unrealized_pnl,
        net_liquidation, and daily_pnl (realized+unrealized, or the
        reqPnL dailyPnL when only one split leg is available). No
        local/journal arithmetic ever fills these in.
        """
        # A socket that dropped since the last cycle reconnects here
        # (throttled inside _ensure_connected) instead of serving a
        # frozen badge until the next scan cycle.
        if self.connected and self.ib is not None:
            try:
                alive = self.ib.isConnected()
            except Exception:
                alive = False
            if not alive:
                self._ensure_connected()
        connected = bool(self.connected and self.ib is not None and self.ib.isConnected())
        if connected and self._subs_dirty:
            self._resubscribe_all()
        positions: list[dict] = []
        acct = {"realized_pnl": None, "unrealized_pnl": None, "net_liquidation": None, "daily_pnl": None, "source": None}
        account = self.account if connected else None
        if connected:
            try:
                positions = self._position_rows()
                acct = self._account_pnl()
            except Exception:
                log.warning("Paper snapshot failed", exc_info=True)
                connected = False
                account = None
                acct = {"realized_pnl": None, "unrealized_pnl": None, "net_liquidation": None, "daily_pnl": None, "source": None}
        pnl = acct.get("daily_pnl")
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
        drawdown_pct = account_drawdown_pct(
            getattr(self, "_equity_peak", None), getattr(self, "_last_equity", None)
        )
        return {
            "connected": connected,
            "account": account,
            "daily_pnl": None if pnl is None else round(float(pnl), 2),
            "realized_pnl": None if acct.get("realized_pnl") is None else round(float(acct["realized_pnl"]), 2),
            "unrealized_pnl": None if acct.get("unrealized_pnl") is None else round(float(acct["unrealized_pnl"]), 2),
            "net_liquidation": None if acct.get("net_liquidation") is None else round(float(acct["net_liquidation"]), 2),
            "pnl_source": acct.get("source"),
            "daily_pnl_date": self._ct_today().isoformat(),
            "positions": positions,
            "active_positions": self._active_positions_snapshot(positions),
            "halted": self._halted,
            "fills": list(self._journal[-40:]),
            "status": status,
            "cooldowns": cooldowns,
            "max_concurrent_positions": self._max_concurrent,
            "max_concurrent_same_side": getattr(
                self, "_max_concurrent_same_side", int(DEFAULT_MAX_CONCURRENT_SAME_SIDE)
            ),
            "directional_strikes": directional_strike_state(self._trades),
            "open_blackout_active": in_open_blackout(
                datetime.now(CT),
                getattr(self, "_open_blackout_start", OPEN_BLACKOUT_START_CT),
                getattr(self, "_open_blackout_end", OPEN_BLACKOUT_END_CT),
            ),
            "ema_slope_atr_multiplier": getattr(
                self, "_ema_slope_multiplier", float(EMA_SLOPE_ATR_MULTIPLIER)
            ),
            "ema_slope_filter_enabled": bool(
                getattr(self, "_enable_ema_slope_filter", ENABLE_EMA_SLOPE_FILTER)
            ),
            "dynamic_tp2_enabled": bool(
                getattr(self, "_enable_dynamic_tp2", ENABLE_DYNAMIC_TP2)
            ),
            "adx15_max_threshold": float(
                getattr(self, "_adx15_max_threshold", float(ADX15_MAX_THRESHOLD))
            ),
            "min_atr15_pct": float(
                getattr(self, "_min_atr15_pct", float(MIN_ATR15_PCT))
            ),
            "session_windows": [
                [start, end] for start, end in getattr(self, "_session_windows", [])
            ],
            "account_drawdown_pct": None if drawdown_pct is None else round(drawdown_pct, 2),
            "max_account_drawdown_pct": float(
                getattr(self, "_max_account_drawdown_pct", float(MAX_ACCOUNT_DRAWDOWN_PCT))
            ),
            "equity_peak": (
                None
                if getattr(self, "_equity_peak", None) is None
                else round(float(self._equity_peak), 2)
            ),
            "account_drawdown_halted": bool(getattr(self, "_drawdown_reason", None)),
            "strategy_mode": normalize_strategy_mode(getattr(self, "_strategy_mode", "mr_only")),
            "daily_skip_counts": self._today_skip_counts(),
            "skip_counts_date": self._ct_today().isoformat(),
            "daily_slippage": summarize_slippage(
                getattr(self, "_trades", []) or [], day=self._ct_today()
            ),
            "active_symbols": list(getattr(self, "_active_roots", []) or []),
            "symbol_overrides": {
                root: dict(row)
                for root, row in (getattr(self, "_symbol_overrides", None) or {}).items()
            },
            "stale_bar_max_age_seconds": float(STALE_BAR_MAX_AGE_SECONDS),
            "tracked_skip_tokens": list(TRACKED_SKIP_TOKENS),
        }

    def _active_positions_snapshot(self, live_positions: list[dict] | None = None) -> dict:
        """Per-symbol active-trade map for the dashboard banner.

        Keyed by SPY/QQQ/IWM with side, qty_open, entry_price,
        unrealized_pnl (None here; the dashboard fills it from the live
        scanner price), stage (INITIAL / TP1 HIT / RUNNER TRAIL), and the
        tp1/tp2/stop_price levels. qty_open ALWAYS mirrors the live
        IBKR positions() reading passed in: when a live reading was
        taken (``live_positions`` is a list, as snapshot() passes) a
        symbol absent from it is flat at IBKR and is omitted outright --
        local bracket ``remaining`` is never echoed, so a stale internal
        state can never show phantom contracts. Only when no live
        reading was taken at all (None) does local remaining supply the
        quantity. Scaled-bracket state supplies stage/levels, with a
        bracket synthesized from the live average cost after a restart
        loses local state.
        """
        live_known = live_positions is not None
        live = {
            row["symbol"]: row
            for row in (live_positions or [])
            if isinstance(row, dict) and row.get("symbol") in TRADE_SYMBOLS
        }
        active: dict[str, dict] = {}
        for symbol in TRADE_SYMBOLS:
            state = self._scaled_positions.get(symbol)
            live_row = live.get(symbol)
            if state is None and live_row is None:
                continue
            if state is not None:
                if live_row is None and live_known:
                    # IBKR flat on this symbol: no phantom card.
                    continue
                total = int(state.get("quantity") or 0)
                remaining = stop_quantity_after_fills(
                    total, bool(state.get("tp1_done")), bool(state.get("tp2_done"))
                )
                if state.get("trailing_active"):
                    remaining = int(state.get("trailing_qty") or remaining)
                qty_open = abs(float(live_row["qty"])) if live_row else float(remaining)
                if qty_open <= 0:
                    continue
                side = "LONG" if state.get("side") == "BUY" else "SHORT"
                if live_row and float(live_row.get("qty") or 0) != 0:
                    side = "LONG" if float(live_row["qty"]) > 0 else "SHORT"
                entry = float(state.get("entry_price") or 0)
                stage = (
                    "RUNNER TRAIL"
                    if state.get("trailing_active")
                    else "TP1 HIT"
                    if state.get("tp1_done")
                    else "INITIAL"
                )
                stop_price = (
                    state.get("current_trailing_stop") or state.get("stop_price")
                    if state.get("trailing_active")
                    else state.get("stop_price_initial") or state.get("stop_price")
                )
                active[symbol] = {
                    "side": side,
                    "qty_open": int(qty_open) if float(qty_open).is_integer() else qty_open,
                    "entry_price": round(entry, 2) if entry else None,
                    "unrealized_pnl": None,
                    "stage": stage,
                    "tp1": round(float(state.get("tp1_price") or 0), 2) or None,
                    "tp2": round(float(state.get("tp2_price") or 0), 2) or None,
                    "tp2_label": state.get("tp2_label") or self._tp2_label(),
                    "ema50": state.get("ema50"),
                    "stop_price": round(float(stop_price or 0), 2) or None,
                    "strategy": state.get("strategy"),
                }
                continue
            # Live position with no in-memory bracket (e.g. after a restart):
            # synthesize INITIAL levels from the live average cost.
            qty = float(live_row.get("qty") or 0)
            if qty == 0:
                continue
            entry = float(live_row.get("avg_cost") or 0)
            side_name = "LONG" if qty > 0 else "SHORT"
            root = SYMBOLS.get(symbol, "")
            tick = FUTURE_TICK.get(root, 0.01)
            prices = scaled_bracket_prices(
                "BUY" if qty > 0 else "SELL",
                entry,
                stop_dollars=dollars_from_percent(entry, self._stop_pct),
                target_dollars=dollars_from_percent(entry, self._target_pct),
                tick=tick,
            ) if entry > 0 else None
            tp1 = tp2 = stop = None
            if prices is not None:
                _limit, tp1, tp2, stop = prices
            synth_ema50 = self._live_ema50(symbol)
            if synth_ema50 and entry > 0 and self._dynamic_tp2_enabled():
                dynamic_tp2 = dynamic_tp2_price(
                    "BUY" if qty > 0 else "SELL",
                    entry,
                    synth_ema50,
                    float(getattr(self, "_stop_pct", 0.12) or 0.12),
                    tick,
                    fallback=tp2,
                    tp1_price=tp1,
                )
                if dynamic_tp2:
                    tp2 = dynamic_tp2
            active[symbol] = {
                "side": side_name,
                "qty_open": int(abs(qty)) if float(abs(qty)).is_integer() else abs(qty),
                "entry_price": round(entry, 2) if entry else None,
                "unrealized_pnl": None,
                "stage": "INITIAL",
                "tp1": tp1,
                "tp2": tp2,
                "tp2_label": self._tp2_label(),
                "ema50": synth_ema50,
                "stop_price": stop,
                "strategy": None,
            }
        return active

    def _count_skip_lines(self, lines, when=None) -> None:
        """Increment today's per-token blocked-signal counters (CT day)."""
        try:
            moment = when or datetime.now(CT)
            day_key = (
                moment.replace(tzinfo=CT).date().isoformat()
                if moment.tzinfo is None
                else moment.astimezone(CT).date().isoformat()
            )
        except Exception:
            return
        today = normalize_skip_counts(
            (getattr(self, "_daily_skip_counts", None) or {}).get(day_key)
        )
        changed = False
        for line in lines or []:
            token = skip_token_for_line(line)
            if token is not None:
                today[token] += 1
                changed = True
        if changed:
            if not hasattr(self, "_daily_skip_counts") or self._daily_skip_counts is None:
                self._daily_skip_counts = {}
            self._daily_skip_counts[day_key] = today

    def _today_skip_counts(self, when=None) -> dict[str, int]:
        """Zero-filled tracked skip counts for the CT day of ``when``."""
        try:
            moment = when or datetime.now(CT)
            day_key = (
                moment.replace(tzinfo=CT).date().isoformat()
                if moment.tzinfo is None
                else moment.astimezone(CT).date().isoformat()
            )
        except Exception:
            day_key = datetime.now(CT).date().isoformat()
        return normalize_skip_counts(
            (getattr(self, "_daily_skip_counts", None) or {}).get(day_key)
        )

    def _record(self, lines: list[str]) -> list[str]:
        stamp = datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S ET")
        self._count_skip_lines(lines)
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
        # The next connect reconciles any surviving live position against
        # ib.openTrades() before managing exits (see _reconcile_* below).
        self._scaled_positions.clear()
        if self.ib is not None and self.ib.isConnected():
            if self.account and self._pnl is not None:
                try:
                    self.ib.cancelPnL(self.account)
                except Exception:
                    log.debug("cancelPnL failed", exc_info=True)
            self._pnl = None
            self.ib.disconnect()
        self.connected = False

    def _wire_ib_events(self, ib) -> None:
        """Mark subscriptions dirty on Gateway (re)connect / drop.

        ib_insync fires connectedEvent/disconnectedEvent on the same
        IB object across reconnects, so handlers are attached once at
        creation. A disconnect drops the (possibly stale) reqPnL
        object immediately; a connect flags _subs_dirty so the next
        _ensure_connected/snapshot/process re-subscribes everything.
        """
        if self._events_wired or ib is None:
            return
        self._events_wired = True
        for event_name, handler in (
            ("connectedEvent", self._handle_connected),
            ("disconnectedEvent", self._handle_disconnect),
        ):
            event = getattr(ib, event_name, None)
            if event is None:
                continue
            try:
                event += handler
            except Exception:
                log.debug("Could not wire %s", event_name, exc_info=True)

    def _handle_connected(self, *args) -> None:
        self._subs_dirty = True
        log.info("IBKR paper socket (re)connected; subscriptions marked dirty")

    def _handle_disconnect(self, *args) -> None:
        self.connected = False
        self._pnl = None  # never serve a subscription from a dead socket
        self._subs_dirty = True
        log.warning("IBKR paper socket disconnected; PnL/execution subscriptions dropped")

    def _ensure_connected(self) -> bool:
        if self.connected and self.ib is not None and self.ib.isConnected() and self.account:
            if self._subs_dirty:
                self._resubscribe_all()
            return True
        if time.monotonic() < self._next_connect_attempt:
            return False
        self._next_connect_attempt = time.monotonic() + 30
        try:
            ensure_event_loop()
            if self.ib is None:
                self.ib = IB()
                self.ib.RequestTimeout = 20
                self._wire_ib_events(self.ib)
            if self.ib.isConnected():
                # Cleanly cancel the old PnL subscription before dropping
                # the socket so a reconnect never inherits yesterday's
                # stale dailyPnL object.
                if self.account and self._pnl is not None:
                    try:
                        self.ib.cancelPnL(self.account)
                    except Exception:
                        log.debug("cancelPnL on reconnect failed", exc_info=True)
                self._pnl = None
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
            self._pnl = None  # drop any stale object; subscribe fresh below
            # Reconnect resilience: every fresh session re-subscribes
            # reqPnL, positions, executions (all client IDs), and
            # account values, so a Gateway reset never leaves the
            # dashboard reading a dead subscription.
            self._resubscribe_all()
            self.ib.sleep(1.0)
            self.connected = True
            self._logged_pnl_gap = False
            log.info("Paper trading connected %s:%s account %s", IB_HOST, IB_PAPER_PORT, account)
            return True
        except Exception as exc:
            log.warning("Paper gateway %s:%s unavailable (%s)", IB_HOST, IB_PAPER_PORT, exc)
            self.connected = False
            return False

    @staticmethod
    def _ct_today(now: datetime | None = None):
        """America/Chicago trading-day date for ``now`` (naive = CT wall)."""
        current = now or datetime.now(CT)
        if current.tzinfo is None:
            return current.replace(tzinfo=CT).date()
        return current.astimezone(CT).date()

    def _subscribe_pnl(self, now: datetime | None = None):
        """Cancel any old reqPnL subscription and subscribe fresh for today.

        ``now`` stamps the Chicago date the subscription belongs to. A
        day-roll passes the same instant it just resolved, so a replayed
        clock is not overwritten by the wall clock.
        """
        if self.ib is None or not self.account:
            self._pnl = None
            return None
        if self._pnl is not None:
            cancel = getattr(self.ib, "cancelPnL", None)
            if callable(cancel):
                try:
                    cancel(self.account)
                except Exception:
                    log.debug("cancelPnL failed", exc_info=True)
        request = getattr(self.ib, "reqPnL", None)
        try:
            self._pnl = request(self.account) if callable(request) else None
        except Exception:
            log.debug("reqPnL subscribe failed", exc_info=True)
            self._pnl = None
        self._pnl_day = self._ct_today(now)
        return self._pnl

    def _refresh_executions(self) -> list:
        """Fresh executions from IBKR for ALL client IDs (never missed).

        ``ExecutionFilter()`` defaults to clientId=0, which IBKR
        reads as "every client on this account" — the same query the
        EOD fallback (read-only client 99) uses to recover fills the
        paper trader (client 11) placed. Manual/TWS flatten fills are
        therefore visible here too. Falls back to the no-filter
        request, then the local executions cache.
        """
        if self.ib is None:
            return []
        request = getattr(self.ib, "reqExecutions", None)
        if callable(request):
            fills = None
            exec_filter = None
            try:
                from ib_insync import ExecutionFilter

                exec_filter = ExecutionFilter()
            except Exception:
                exec_filter = None
            try:
                fills = request(exec_filter) if exec_filter is not None else request()
            except TypeError:
                try:
                    fills = request()
                except Exception:
                    log.debug("reqExecutions failed", exc_info=True)
                    fills = None
            except Exception:
                log.debug("reqExecutions failed", exc_info=True)
                fills = None
            if fills is not None:
                return list(fills)
        executions = getattr(self.ib, "executions", None)
        if callable(executions):
            try:
                return list(executions())
            except Exception:
                return []
        return []

    def _request_positions(self) -> None:
        """Force a fresh reqPositions round-trip (best effort)."""
        if self.ib is None:
            return
        request = getattr(self.ib, "reqPositions", None)
        if not callable(request):
            return
        try:
            request()
        except TypeError:
            try:
                request(self.account)  # type: ignore[arg-type]
            except Exception:
                log.debug("reqPositions failed", exc_info=True)
        except Exception:
            log.debug("reqPositions failed", exc_info=True)

    def _resubscribe_all(self) -> None:
        """(Re)subscribe every account stream after a (re)connect.

        reqPnL (fresh object), positions, executions (all client
        IDs), and the accountValues/account-summary stream. Safe on
        partial fakes: missing pieces are skipped, never fatal.
        """
        if self.ib is None or not self.account:
            return
        self._subscribe_pnl()
        self._request_positions()
        self._refresh_executions()
        self._account_values()
        self._subs_dirty = False

    def _post_flatten_sync(self, symbols: list[str]) -> list[str]:
        """Forced IBKR reconciliation right after flatten orders are sent.

        Two passes with a 2-second retry wait between them: refresh
        executions (all client IDs) and positions from IBKR, renew
        the reqPnL subscription, and re-read the authoritative
        account values, so the next snapshot/dashboard poll shows
        IBKR's realized P&L instead of the pre-flatten figure while
        fills are still clearing.
        """
        held = [str(s) for s in symbols]
        lines: list[str] = []
        remaining = list(held)
        for attempt in (1, 2):
            if attempt == 2:
                try:
                    self.ib.sleep(2)
                except Exception:
                    time.sleep(2)
            fills = self._refresh_executions()
            self._request_positions()
            try:
                self.ib.sleep(0.2)
            except Exception:
                pass
            try:
                positions = self._positions()
            except Exception:
                positions = {}
            self._subscribe_pnl()
            acct = self._account_pnl()

            def _fmt(value, signed=True):
                if value is None:
                    return "—"
                return f"{float(value):+.2f}" if signed else f"{float(value):.2f}"

            remaining = [s for s in held if float(positions.get(s, 0) or 0) != 0]
            lines.append(
                f"post-flatten sync attempt {attempt}: "
                f"positions={positions or 'flat'} executions={len(fills)} "
                f"realized={_fmt(acct.get('realized_pnl'))} "
                f"unrealized={_fmt(acct.get('unrealized_pnl'))} "
                f"net_liq={_fmt(acct.get('net_liquidation'), signed=False)} "
                f"daily={_fmt(acct.get('daily_pnl'))} source={acct.get('source') or '—'}"
            )
        if remaining:
            lines.append(
                f"post-flatten sync: still open {', '.join(remaining)} at IBKR; "
                "flatten orders may still be working"
            )
        else:
            lines.append("post-flatten sync: flat confirmed at IBKR")
        return lines

    def _roll_pnl_day(self, now: datetime | None = None) -> bool:
        """Reset daily PnL at the Chicago trading-day boundary.

        Returns True only when the day actually rolled (an existing
        subscription belonged to an earlier CT date): the stale reqPnL
        subscription is cancelled and re-subscribed so yesterday's
        figure is never carried over.
        """
        today = self._ct_today(now)
        if self._pnl_day is None:
            self._pnl_day = today
            return False
        if today == self._pnl_day:
            return False
        log.info(
            "New Chicago trading day %s; resetting daily PnL (stale subscription from %s)",
            today,
            self._pnl_day,
        )
        self._pnl_day = today
        self._subscribe_pnl(now)
        return True

    @staticmethod
    def _clean_number(value) -> float | None:
        """Float or None; IBKR NaN placeholders are 'not yet', not 0."""
        if value is None or isinstance(value, bool):
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return None if math.isnan(number) else number

    def _account_values(self) -> dict[str, float]:
        """Fresh IBKR account values by tag (authoritative, requested now).

        ib_insync's ``reqAccountSummary()`` takes NO account argument
        (all accounts, subscription kept updated, blocks until filled)
        — the previous code called it as ``(account, tag, "")`` per
        tag, which raised TypeError and silently fell back to the
        stale ``accountSummary()`` cache. That stale cache is how the
        badge froze. Here the no-arg request runs first, then the
        populated summary stream is read and filtered to our account.
        The (account, tags, group) shape is still tried for other
        client doubles.
        """
        values: dict[str, float] = {}
        if self.ib is None or not self.account:
            return values
        request = getattr(self.ib, "reqAccountSummary", None)
        if callable(request):
            for args in (
                (),
                (self.account,),
                (self.account, "RealizedPnL,UnrealizedPnL,NetLiquidation", ""),
            ):
                try:
                    request(*args)
                    break
                except TypeError:
                    continue
                except Exception:
                    log.debug("reqAccountSummary failed", exc_info=True)
                    break
        summary = getattr(self.ib, "accountSummary", None)
        rows = None
        if callable(summary):
            for args in ((self.account,), ()):
                try:
                    rows = summary(*args)
                    break
                except TypeError:
                    continue
                except Exception:
                    rows = None
                    break
        for row in rows or []:
            row_account = getattr(row, "account", "") or ""
            if row_account and row_account != self.account:
                continue
            tag = getattr(row, "tag", None)
            value = self._clean_number(getattr(row, "value", None))
            if tag and value is not None:
                values[str(tag)] = value
        return values

    def _account_pnl(self, now: datetime | None = None) -> dict:
        """Split P&L from IBKR only. Never local/journal math.

        realized/unrealized/net_liquidation: accountValues tags
        (RealizedPnL / UnrealizedPnL / NetLiquidation) when present,
        else the same-day reqPnL subscription fields. daily_pnl:
        realized+unrealized when both split legs are known (this
        beats a lagging cached reqPnL dailyPnL — the freeze), else
        the reqPnL dailyPnL. All None when IBKR has not answered yet.
        """
        acct = {
            "realized_pnl": None,
            "unrealized_pnl": None,
            "net_liquidation": None,
            "daily_pnl": None,
            "source": None,
        }
        if self.ib is None or not self.account:
            return acct
        try:
            self._roll_pnl_day(now)
        except Exception:
            log.debug("PnL day roll failed", exc_info=True)
        today = self._pnl_day or self._ct_today(now)
        values = self._account_values()
        realized = values.get("RealizedPnL")
        unrealized = values.get("UnrealizedPnL")
        net_liquidation = values.get("NetLiquidation")
        from_account_values = realized is not None and unrealized is not None

        def _req_pnl_fields():
            if self._pnl is None or self._pnl_day != today:
                return None, None, None
            return (
                self._clean_number(getattr(self._pnl, "dailyPnL", None)),
                self._clean_number(getattr(self._pnl, "realizedPnL", None)),
                self._clean_number(getattr(self._pnl, "unrealizedPnL", None)),
            )

        pnl_daily, pnl_realized, pnl_unrealized = _req_pnl_fields()
        if realized is None and unrealized is None and pnl_daily is None:
            # A fresh reqPnL subscription starts as NaN placeholders
            # until the farm answers (verified live: account summary
            # carries NetLiquidation but no RealizedPnL tag, so the
            # split legs ride on reqPnL). Pump the event loop once
            # and re-read instead of serving empty/None after a
            # post-flatten resubscribe.
            try:
                self.ib.sleep(1)
            except Exception:
                pass
            pnl_daily, pnl_realized, pnl_unrealized = _req_pnl_fields()
        if realized is None:
            realized = pnl_realized
        if unrealized is None:
            unrealized = pnl_unrealized

        daily = None
        source = None
        if realized is not None and unrealized is not None:
            daily = realized + unrealized
            source = "accountValues" if from_account_values else "reqPnL"
        elif pnl_daily is not None:
            daily = pnl_daily
            source = "reqPnL"

        acct["realized_pnl"] = realized
        acct["unrealized_pnl"] = unrealized
        acct["net_liquidation"] = net_liquidation
        acct["daily_pnl"] = daily
        acct["source"] = source
        if daily is not None:
            self._logged_pnl_gap = False
        elif not self._logged_pnl_gap:
            log.warning("Account daily PnL is not available yet; loss kill switch waits for it")
            self._logged_pnl_gap = True
        return acct

    def _daily_pnl(self, now: datetime | None = None) -> float | None:
        """IBKR daily P&L (see _account_pnl). None = IBKR has not answered."""
        return self._account_pnl(now)["daily_pnl"]

    def _refresh_drawdown_shield(self, net_liquidation) -> str | None:
        """Update the equity peak and latch the drawdown halt; return reason.

        The peak only ratchets up within the process and the latch never
        clears once tripped (an equity recovery does not re-arm entries;
        a restart re-seeds the peak at the then-current equity). Unknown
        equity leaves both untouched. A limit of 0 disables the shield
        and clears the latch. No flatten: exits keep working while
        halted.
        """
        try:
            limit = float(getattr(self, "_max_account_drawdown_pct", MAX_ACCOUNT_DRAWDOWN_PCT))
        except (TypeError, ValueError):
            limit = float(MAX_ACCOUNT_DRAWDOWN_PCT)
        if not math.isfinite(limit) or limit < 0:
            limit = float(MAX_ACCOUNT_DRAWDOWN_PCT)
        try:
            equity = float(net_liquidation) if net_liquidation is not None else None
        except (TypeError, ValueError):
            equity = None
        if equity is not None and (not math.isfinite(equity) or equity <= 0):
            equity = None
        if equity is not None:
            self._last_equity = equity
            if self._equity_peak is None or equity > self._equity_peak:
                self._equity_peak = equity
        if limit <= 0:
            self._drawdown_reason = None
            return None
        if getattr(self, "_drawdown_reason", None):
            return self._drawdown_reason
        reason = account_drawdown_reason(
            getattr(self, "_equity_peak", None), equity, limit
        )
        if reason is not None:
            self._drawdown_reason = reason
            log.error("ACCOUNT DRAWDOWN SHIELD: %s", reason)
            # Discord once, at the latch moment only. Per-alert
            # SKIP_ACCOUNT_DRAWDOWN denials afterwards stay local.
            self._notify_safety_halt(
                f"Account drawdown shield triggered: {reason}. "
                "New entries are blocked; open positions remain managed."
            )
        return self._drawdown_reason

    def _roll_halt_day(self, now: datetime):
        today = now.astimezone(ET).date() if now.tzinfo else now.date()
        if self._halted and self._halt_day is not None and today != self._halt_day:
            log.info("New ET date; daily loss halt cleared")
            self._halted = False
            self._halt_day = None
            self._halt_logged = False
            self._halt_discord_notified = False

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

    def _open_side_counts(self) -> dict[str, int]:
        """Open positions per direction (LONG/SHORT) across the basket.

        Live IBKR quantities decide the side (qty > 0 LONG, < 0 SHORT);
        internal scaled state fills symbols IBKR does not report.
        Fails closed like ``_concurrent_open_count``: an unverifiable
        book returns counts above any cap, so the basket arbitrator
        selects nothing this cycle instead of guessing.
        """
        counts = {"LONG": 0, "SHORT": 0}
        try:
            live = self._positions()
        except Exception:
            return {"LONG": len(TRADE_SYMBOLS) + 1, "SHORT": len(TRADE_SYMBOLS) + 1}
        sides: dict[str, str] = {}
        for symbol, qty in live.items():
            if qty != 0:
                sides[symbol] = "LONG" if qty > 0 else "SHORT"
        for symbol, state in (self._scaled_positions or {}).items():
            if symbol in sides:
                continue
            side = str(state.get("side") or "").upper() if isinstance(state, dict) else ""
            if side in ("BUY", "LONG"):
                sides[symbol] = "LONG"
            elif side in ("SELL", "SHORT"):
                sides[symbol] = "SHORT"
        for side in sides.values():
            counts[side] += 1
        return counts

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

    def _record_open_trade(
        self, symbol, side, prices, contract, now,
        strategy_tag: str | None = None,
        signal_price: float | None = None,
        slippage: dict | None = None,
        entry_discord_notified: bool | None = None,
    ) -> None:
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
                    "strategy": (
                        TREND_DONCHIAN_STRATEGY
                        if str(strategy_tag or "").strip().upper() == TREND_DONCHIAN_STRATEGY
                        else MR_STRATEGY
                    ),
                    "entry_time": self._as_wall(now).isoformat(),
                    "entry_price": float(limit),
                    # Signal trigger vs actual fill (nightly_review
                    # aggregates these; None when unrecorded, e.g. a
                    # restart-recovered trade with no signal price).
                    "signal_price": (None if signal_price is None else float(signal_price)),
                    "entry_slippage_ticks": (None if not slippage else float(slippage.get("ticks"))),
                    "entry_slippage_points": (None if not slippage else float(slippage.get("points"))),
                    "entry_slippage_pct": (None if not slippage else float(slippage.get("pct"))),
                    "entry_slippage_usd": (None if not slippage else float(slippage.get("usd"))),
                    "tp1": float(tp1),
                    "tp2": float(tp2),
                    "stop": float(stop),
                    "quantity": int(self._max_shares),
                    # ENTRY FILLED Discord already posted at submit?
                    # False = deferred fill (poll missed) still owed one
                    # when reconcile discovers the live position; None =
                    # legacy/direct records (unknown). Persisted so a
                    # restart's recovery does not re-post filled entries.
                    "entry_discord_notified": (
                        None if entry_discord_notified is None else bool(entry_discord_notified)
                    ),
                    "local_symbol": contract_label(contract) if contract is not None else None,
                    "exits": [],
                    "pnl": 0.0,
                    "status": "OPEN",
                }
            )
            self._save_journal()
        except Exception:
            log.debug("Journal open-trade record failed", exc_info=True)

    @staticmethod
    def _trade_exec_id(trade) -> str | None:
        """First IBKR execution ID on a filled order trade, if present.

        Persisted on live journal exits so restart reconciliation can
        dedupe by exec ID instead of re-journaling a TP that already
        filled while the scanner was up (2026-12-24 audit, Bug 1).
        """
        for fill in getattr(trade, "fills", None) or []:
            execution = getattr(fill, "execution", fill)
            exec_id = getattr(execution, "execId", None)
            if exec_id:
                return str(exec_id)
        return None

    def _lookup_exit_exec_id(self, symbol, trade, price, qty) -> str | None:
        """IBKR exec ID for an exit fill matching this journal leg.

        Exit paths that infer a fill (quantity deficit after restart,
        watchdog/flatten market orders) have no filled order trade to
        read the exec ID from; without one, restart reconciliation
        falls back to kind/price/qty claiming, which is inexact
        (2026-12-24 audit round 2). Match account-wide executions on
        root, exit side, time >= entry, price tolerance, and qty,
        excluding exec IDs already journaled. Latest match wins.
        """
        try:
            root = str(trade.get("root") or SYMBOLS.get(symbol, "")).upper()
            exit_side = "SELL" if str(trade.get("side") or "").upper() \
                in ("BUY", "LONG") else "BUY"
            try:
                entry_time = datetime.fromisoformat(str(trade.get("entry_time")))
            except (TypeError, ValueError):
                entry_time = None
            if entry_time is not None and entry_time.tzinfo is None:
                entry_time = entry_time.replace(tzinfo=ET)
            recorded = {str(item.get("exec_id"))
                        for item in trade.get("exits") or []
                        if item.get("exec_id")}
            price = float(price)
            best = None
            for fill in self._refresh_executions():
                parts = _execution_parts(fill)
                if not parts or not parts.get("exec_id"):
                    continue
                if parts["exec_id"] in recorded:
                    continue
                if parts["root"] != root or parts["side"] != exit_side:
                    continue
                if entry_time is not None and parts["time"] < entry_time:
                    continue
                if parts["qty"] < int(qty):
                    continue
                if abs(parts["price"] - price) > max(1.0, price * 0.001):
                    continue
                if best is None or parts["time"] >= best["time"]:
                    best = parts
            return best["exec_id"] if best else None
        except Exception:
            log.debug("Exit exec-ID lookup failed", exc_info=True)
            return None

    def _record_journal_exit(self, symbol, kind, price, qty, when,
                             exec_id=None) -> dict | None:
        """Append one scaled exit. Returns the trade when it just closed, else None."""
        try:
            trade = self._open_journal_trade(symbol)
            if trade is None or price is None or float(price) <= 0 or int(qty) <= 0:
                return None
            if not exec_id:
                exec_id = self._lookup_exit_exec_id(symbol, trade, price, qty)
            if any(str(item.get("type") or "").upper() == str(kind).upper() for item in trade.get("exits") or []):
                return None
            pnl = futures_pnl(
                symbol, trade.get("side", ""), float(trade["entry_price"]), float(price), int(qty)
            )
            planned = _planned_exit_price(trade, kind)
            slip = exit_slippage(symbol, trade.get("side", ""), planned, float(price), int(qty))
            trade.setdefault("exits", []).append(
                {
                    "type": str(kind).upper(),
                    "time": self._as_wall(when).isoformat(),
                    "price": round(float(price), 4),
                    "qty": int(qty),
                    "pnl": round(pnl, 2),
                    "planned_price": planned,
                    "exit_slippage_ticks": (None if not slip else slip["ticks"]),
                    "exit_slippage_points": (None if not slip else slip["points"]),
                    "exit_slippage_usd": (None if not slip else slip["usd"]),
                    "exec_id": (str(exec_id) if exec_id else None),
                }
            )
            trade["pnl"] = round(sum(float(item.get("pnl") or 0) for item in trade["exits"]), 2)
            _slip_usd = [float(item["exit_slippage_usd"]) for item in trade["exits"] if item.get("exit_slippage_usd") is not None]
            trade["exit_slippage_usd"] = round(sum(_slip_usd), 2) if _slip_usd else None
            exited = sum(int(item.get("qty") or 0) for item in trade["exits"])
            closed = exited >= int(trade.get("quantity") or 0)
            if closed:
                trade["status"] = "CLOSED"
                trade["closed_at"] = self._as_wall(when).isoformat()
            self._save_journal()
            # Discord: every recorded exit leg (TP1/TP2/STOP/RUNNER/
            # FLATTEN) is a real filled position event. Duplicate kinds
            # returned above without notifying, so this fires exactly
            # once per leg across all exit managers/watchdogs.
            leg = trade["exits"][-1]
            self._notify_exit_filled(
                symbol, kind, int(qty), float(price),
                float(leg.get("pnl") or 0), when,
                remaining_qty=max(0, int(trade.get("quantity") or 0) - exited),
            )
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

    def _reconcile_journal_exits(self, when=None, detail=None) -> list[str]:
        """Close OPEN journal trades whose exits filled while we were down.

        Restart case (2026-12-22): the stop filled at IBKR during a
        scanner gap, so no live exit manager ever journaled it and the
        trade stayed OPEN/pnl 0 forever — cooldown, 2-strike and the
        nightly review all missed the loss. Every cycle, for each OPEN
        journal trade whose remaining qty exceeds the live IBKR
        position, pull executions (all client IDs) and journal the
        missing closing fills after entry_time, with exit slippage vs
        the planned stop/TP. Exec IDs dedupe re-runs; prices are never
        invented — no matching fills means the trade stays OPEN.
        """
        actions: list[str] = []
        if not self._is_connected():
            return actions
        when = self._as_wall(when)
        open_trades = [t for t in self._trades if t.get("status") == "OPEN"]
        if not open_trades:
            return actions
        if detail is None:
            try:
                detail = self._live_position_detail()
            except Exception:
                log.warning("Journal-exit reconciliation: positions unreadable", exc_info=True)
                return actions
        # Only fetch executions when some journal trade is missing qty.
        pending = []
        for trade in open_trades:
            symbol = trade.get("symbol")
            exited = sum(int(item.get("qty") or 0) for item in trade.get("exits") or [])
            remaining = int(trade.get("quantity") or 0) - exited
            held = 0
            if symbol in (detail or {}):
                try:
                    held = int(round(abs(float(detail[symbol][0]))))
                except (TypeError, ValueError, IndexError):
                    held = 0
            if remaining > held:
                pending.append((trade, remaining - held))
        if not pending:
            return actions
        fills = [parts for parts in (_execution_parts(f) for f in self._refresh_executions()) if parts]
        if not fills:
            return actions
        fills.sort(key=lambda row: row["time"])
        for trade, missing in pending:
            symbol = trade.get("symbol")
            root = str(trade.get("root") or SYMBOLS.get(symbol, "")).upper()
            exit_side = "SELL" if str(trade.get("side") or "").upper() in ("BUY", "LONG") else "BUY"
            try:
                entry_time = datetime.fromisoformat(str(trade.get("entry_time")))
            except (TypeError, ValueError):
                continue
            if entry_time.tzinfo is None:
                entry_time = entry_time.replace(tzinfo=ET)
            recorded_ids = {
                str(item.get("exec_id"))
                for item in trade.get("exits") or []
                if item.get("exec_id")
            }

            def _classify(fill) -> str:
                # Classify by planned levels: at/past stop adverse =
                # STOP, near a TP = that TP, else plain EXIT.
                stop = _planned_exit_price(trade, "STOP")
                is_long = exit_side == "SELL"
                if stop is not None and (
                    (is_long and fill["price"] <= stop)
                    or (not is_long and fill["price"] >= stop)
                    # Stop fills can print slightly inside the stop
                    # (2026-12-22: 27816.50 vs stop 27821); near-stop
                    # adverse fills are still the stop leg.
                    or abs(fill["price"] - stop) <= max(1.0, stop * 0.001)
                ):
                    return "STOP"
                for tp_kind in ("TP1", "TP2"):
                    level = _planned_exit_price(trade, tp_kind)
                    if level is not None and abs(fill["price"] - level) <= max(1.0, level * 0.001):
                        return tp_kind
                return "EXIT"

            def _eligible(fill) -> bool:
                if fill["root"] != root or fill["side"] != exit_side:
                    return False
                if fill["time"] < entry_time:
                    return False
                local = trade.get("local_symbol")
                if local and fill.get("local_symbol") and str(fill["local_symbol"]).upper() != str(local).upper():
                    return False
                return not (fill.get("exec_id") and fill["exec_id"] in recorded_ids)

            # Claim fills already journaled live (2026-12-24 audit,
            # Bug 1): live exits recorded before exec IDs were
            # persisted have no exec_id to dedupe on, so without this
            # a TP1 that filled while the scanner was up is journaled
            # a second time here and a stop contract is dropped.
            # Each recorded exit claims matching fill qty (same
            # classified kind, price within tolerance of the recorded
            # price); only unclaimed fill qty is journaled below.
            claimed: dict[int, int] = {}
            for item in trade.get("exits") or []:
                if item.get("exec_id"):
                    continue  # deduped by exec ID in _eligible
                want = int(item.get("qty") or 0)
                kind_want = str(item.get("type") or "").upper()
                try:
                    price_want = float(item.get("price"))
                except (TypeError, ValueError):
                    continue
                for idx, fill in enumerate(fills):
                    if want <= 0:
                        break
                    if not _eligible(fill):
                        continue
                    if kind_want in ("TP1", "TP2", "STOP") \
                            and _classify(fill) != kind_want:
                        continue
                    if abs(fill["price"] - price_want) > max(1.0, price_want * 0.001):
                        continue
                    take = min(want, int(fill["qty"]) - claimed.get(idx, 0))
                    if take > 0:
                        claimed[idx] = claimed.get(idx, 0) + take
                        want -= take
            recorded = 0
            recorded_pnl = 0.0
            last_price = None
            last_kind = "EXIT"
            for idx, fill in enumerate(fills):
                if recorded >= missing:
                    break
                if not _eligible(fill):
                    continue
                qty = min(int(fill["qty"]) - claimed.get(idx, 0),
                          missing - recorded)
                if qty <= 0:
                    continue
                kind = _classify(fill)
                planned = _planned_exit_price(trade, kind)
                slip = exit_slippage(symbol, trade.get("side", ""), planned, fill["price"], qty)
                pnl = futures_pnl(symbol, trade.get("side", ""), float(trade["entry_price"]), fill["price"], qty)
                trade.setdefault("exits", []).append(
                    {
                        "type": kind,
                        "time": self._as_wall(fill["time"]).isoformat(),
                        "price": round(float(fill["price"]), 4),
                        "qty": int(qty),
                        "pnl": round(pnl, 2),
                        "planned_price": planned,
                        "exit_slippage_ticks": (None if not slip else slip["ticks"]),
                        "exit_slippage_points": (None if not slip else slip["points"]),
                        "exit_slippage_usd": (None if not slip else slip["usd"]),
                        "exec_id": fill.get("exec_id"),
                        "reconciled": True,
                    }
                )
                recorded += qty
                recorded_pnl += pnl
                last_price = fill["price"]
                last_kind = kind
            if not recorded:
                continue
            trade["pnl"] = round(sum(float(item.get("pnl") or 0) for item in trade["exits"]), 2)
            slip_usd = [float(item["exit_slippage_usd"]) for item in trade["exits"] if item.get("exit_slippage_usd") is not None]
            trade["exit_slippage_usd"] = round(sum(slip_usd), 2) if slip_usd else None
            exited_total = sum(int(item.get("qty") or 0) for item in trade["exits"])
            closed = exited_total >= int(trade.get("quantity") or 0)
            if closed:
                trade["status"] = "CLOSED"
                trade["closed_at"] = self._as_wall(when).isoformat()
            self._save_journal()
            actions.append(
                f"journal exit reconciled {symbol} {last_kind} x{recorded} "
                f"@ {last_price:g} pnl {recorded_pnl:+.2f} "
                f"({'CLOSED' if closed else 'still OPEN'}; exit filled while scanner was down)"
            )
            self._notify_exit_filled(
                symbol, last_kind, recorded, float(last_price or 0),
                round(recorded_pnl, 2), when,
                remaining_qty=max(0, int(trade.get("quantity") or 0) - exited_total),
            )
            if closed:
                self._finish_journal_trade(symbol, when)
        return actions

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

        Per-symbol isolation (the default, max_concurrent_positions == 3):
        blocks ONLY when the target symbol itself has any non-zero live
        position (even 1 runner contract left after TP1/TP2), any internal
        scaled state, or any working order at IBKR. A position, runner, or
        working exit on another symbol (e.g. MES while entering MNQ) does
        not block this symbol. Only in explicit 1-Global mode
        (max_concurrent_positions == 1) do the same checks apply across ALL
        symbols. Fails closed: any live state that cannot be verified
        blocks the entry.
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
        strategy_tag = alert_strategy(alert)
        is_trend = strategy_tag == TREND_DONCHIAN_STRATEGY
        # Per-symbol override row (process()-refreshed; {} in direct
        # _consider tests unless seeded). MR bracket + ATR floor only;
        # trend legs keep the validated trend bracket/gates.
        symbol_override = dict(
            (getattr(self, "_symbol_overrides", None) or {}).get(root) or {}
        )
        stop_pct_leg, target_pct_leg, trail_pct_leg = bracket_pcts_for_alert(
            alert, self._stop_pct, self._target_pct, self._trail_pct,
            symbol_override=symbol_override,
        )
        if reference:
            # Entry is a MARKET order, so there is no limit offset to
            # validate against: entry_offset=0 anchors the prospective
            # exits at the signal reference here, and _submit_bracket
            # re-anchors them off the actual avgFillPrice once filled.
            prices = scaled_bracket_prices(
                side,
                float(reference),
                stop_dollars=dollars_from_percent(float(reference), stop_pct_leg),
                target_dollars=dollars_from_percent(float(reference), target_pct_leg),
                entry_offset=0,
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
        # Trend-protection filters (each carries its own SKIP_* token):
        # opening blackout, cross-symbol 2-strike directional lockout
        # derived from today's closed journal trades, and the completed-
        # bar 5m EMA-slope guard against the alert's reference price.
        direction = "LONG" if side == "BUY" else "SHORT"
        blackout_reason = open_blackout_reason(
            now,
            getattr(self, "_open_blackout_start", OPEN_BLACKOUT_START_CT),
            getattr(self, "_open_blackout_end", OPEN_BLACKOUT_END_CT),
        )
        strike_reason = strike_lockout_reason(
            directional_strike_state(self._trades, now=now), direction
        )
        slope_reason = None
        if reference and not is_trend and getattr(self, "_enable_ema_slope_filter", ENABLE_EMA_SLOPE_FILTER):
            slope_reason = trend_slope_reason(
                direction,
                float(reference),
                self._live_trend5(symbol),
                getattr(self, "_ema_slope_multiplier", float(EMA_SLOPE_ATR_MULTIPLIER)),
            )
        session_windows = list(getattr(self, "_session_windows", []) or [])
        # Trend (Donchian) legs carry their own regime/session gates from
        # the detector (TRENDING + ADX>=TREND_ADX_MIN, full RTH), so the
        # MR session-window / ADX-chop / ATR-floor / EMA-slope gates do
        # not apply to them. Blackout, 2-strike, flat lock, cooldowns,
        # and the shared caps/shield below still apply to both legs.
        session_reason = (
            None if is_trend or not session_windows
            else session_window_reason(now, session_windows)
        )
        adx_reason = None if is_trend else adx_regime_reason(
            self._live_adx15(symbol, alert),
            getattr(self, "_adx15_max_threshold", float(ADX15_MAX_THRESHOLD)),
        )
        atr_reason = None if is_trend else low_atr_regime_reason(
            self._live_atr15_pct(symbol, alert),
            float(
                symbol_override.get(
                    "MIN_ATR15_PCT",
                    getattr(self, "_min_atr15_pct", float(MIN_ATR15_PCT)),
                )
            ),
        )
        # Stale-data guard (SKIP_STALE_DATA): only during active entry
        # windows — the MR session windows when configured, else the
        # single RTH window; trend legs follow the RTH window exactly
        # like their rth_open slot below. Outside those windows the
        # session/RTH gates block anyway, so the guard stays silent.
        if is_trend or not session_windows:
            stale_active = in_entry_window(
                now, self._rth_start or None, self._rth_end or None
            )
        else:
            stale_active = in_session_windows(now, session_windows)
        stale_reason = stale_bar_reason(
            self._live_bar_time(symbol, alert, now),
            now,
            float(STALE_BAR_MAX_AGE_SECONDS),
            active_window=stale_active,
        )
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
            rth_open=(
                in_entry_window(now, self._rth_start or None, self._rth_end or None)
                if (is_trend or not session_windows)
                else True
            ),
            exit_cooldown_active=exit_remaining > 0,
            exit_cooldown_kind=self.cooldown_kind(symbol),
            flat_block_reason=flat_block,
            open_blackout_reason=blackout_reason,
            strike_lockout_reason=strike_reason,
            ema_slope_reason=slope_reason,
            session_window_reason=session_reason,
            adx_regime_reason=adx_reason,
            low_atr_regime_reason=atr_reason,
            account_drawdown_reason=getattr(self, "_drawdown_reason", None),
            stale_data_reason=stale_reason,
        )
        if not allowed and exit_remaining > 0 and reason.startswith("cooldown active after"):
            reason = f"cooldown active after {self.cooldown_kind(symbol) or 'exit'} ({exit_remaining / 60:.1f} min left)"
        if not allowed:
            log.info("Skip %s %s [%s]: %s", symbol, side, strategy_tag, reason)
            return f"skip {symbol} {side}: {reason} [{strategy_tag}]"
        if prices is None:
            log.info("Skip %s %s [%s]: no valid bracket from ref %s", symbol, side, strategy_tag, reference)
            return f"skip {symbol} {side}: invalid bracket [{strategy_tag}]"
        # Reserve the slot before the next alert in this same scan can duplicate it.
        self._cooldown[(symbol, side)] = time.monotonic()
        self._batch_pending.add(symbol)
        return self._submit_bracket(
            symbol, side, prices, now,
            strategy_tag=strategy_tag, stop_pct=stop_pct_leg, trail_pct=trail_pct_leg,
            signal_price=float(reference) if reference else None,
        )

    def _submit_bracket(
        self,
        symbol: str,
        side: str,
        prices: tuple[float, float, float, float] | tuple[float, float, float],
        now: datetime,
        strategy_tag: str | None = None,
        stop_pct: float | None = None,
        trail_pct: float | None = None,
        signal_price: float | None = None,
    ) -> str:
        assert self.ib is not None
        leg_tag = (
            TREND_DONCHIAN_STRATEGY
            if str(strategy_tag or "").strip().upper() == TREND_DONCHIAN_STRATEGY
            else MR_STRATEGY
        )
        is_trend_leg = leg_tag == TREND_DONCHIAN_STRATEGY
        # Hard account drawdown shield (defense in depth behind
        # _consider's guardrail check): no entry order while latched.
        drawdown_reason = getattr(self, "_drawdown_reason", None)
        if drawdown_reason:
            log.info("Skip %s %s: %s", symbol, side, drawdown_reason)
            return f"skip {symbol} {side}: {drawdown_reason}"
        # Strict 3-contract all-or-nothing guard: never submit a
        # 1- or 2-contract entry (the TP1/TP2/runner split needs 3).
        if not order_qty_ok(getattr(self, "_max_shares", None)):
            log.error(
                "Refusing %s %s entry: order_qty=%s is not exactly %s contracts",
                symbol, side, getattr(self, "_max_shares", None), REQUIRED_ORDER_QTY,
            )
            return (
                f"skip {symbol} {side}: order quantity must be exactly "
                f"{int(REQUIRED_ORDER_QTY)} contracts (order_qty={getattr(self, '_max_shares', None)})"
            )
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

        # MARKET entry: fills immediately in RTH instead of resting as
        # a limit that can sit working (and fill late) after the signal
        # has moved on. The prospective exit levels in ``prices`` are
        # anchored at the signal reference; once filled they are
        # re-anchored off the actual avgFillPrice below.
        parent = MarketOrder(side, quantity)
        parent.transmit = True
        parent_trade = self._place(contract, parent)

        # Brief fill poll (market orders fill in well under a second).
        # Exits are STANDALONE orders placed only against a filled
        # entry: bracket-attached children are unsafe at IBKR --
        # it rewrites them to the parent quantity
        # (TP1 x1 submitted sold x3 on 2026-12-16) and cancels siblings
        # on fill. If the entry has not filled after the poll, exits
        # stay unplaced (never working against a flat book) and the
        # per-cycle reconciliation arms them as soon as IBKR shows the
        # position, sized to what is actually held.
        for _ in range(20):
            if self._trade_filled(parent_trade):
                break
            try:
                self.ib.sleep(0.25)
            except Exception:
                break
        entry_filled = self._trade_filled(parent_trade)

        # Anchor the exits off the ACTUAL fill: TP1/TP2/STOP shift by
        # (avgFillPrice - prospective entry level), preserving their
        # distances while moving them onto the filled entry. Without a
        # reported fill price the prospective level is the fallback
        # (shift 0), which keeps direct-call legacy behaviour intact.
        fill_price = self._fill_price(parent_trade, limit) if entry_filled else float(limit)
        # Entry-slippage telemetry (nightly_review): signed adverse
        # ticks from the signal trigger to the actual fill. Falls back
        # to the prospective anchor (``limit``) when a direct caller
        # supplied no signal price — normally identical, so slippage 0.
        slip = (
            entry_slippage(symbol, side, signal_price or float(limit), fill_price, quantity)
            if entry_filled
            else None
        )
        if entry_filled and fill_price > 0 and abs(fill_price - float(limit)) > 1e-9:
            shift = float(fill_price) - float(limit)
            tp1 = round_tick(float(tp1) + shift, tick)
            tp2 = round_tick(float(tp2) + shift, tick)
            stop = round_tick(float(stop) + shift, tick)
        # TP2 tracks the live 1m 50-EMA instead of the static full target:
        # at entry it is placed at the tick-rounded EMA clamped by the
        # minimum-profit floor off the ACTUAL fill price. With no EMA
        # available it keeps the fill-shifted static target as fallback;
        # per-cycle reconciliation re-anchors deferred (unfilled-entry)
        # exits the same way once the position appears.
        tp2_ema50 = self._live_ema50(symbol)
        # Trend legs keep TP2 static at the trend target (no 1m EMA tracking).
        if entry_filled and len(prices) == 4 and tp2_qty and tp2_ema50 and self._dynamic_tp2_enabled() and not is_trend_leg:
            dynamic_tp2 = dynamic_tp2_price(
                side,
                float(fill_price),
                tp2_ema50,
                float(stop_pct if stop_pct is not None else (getattr(self, "_stop_pct", 0.12) or 0.12)),
                tick,
                fallback=float(tp2),
                tp1_price=float(tp1),
            )
            if dynamic_tp2:
                tp2 = dynamic_tp2
        geometry_ok = (
            stop > 0
            and (stop < fill_price < tp1 <= tp2 if side == "BUY" else tp2 <= tp1 < fill_price < stop)
        ) if entry_filled else True
        if entry_filled and not geometry_ok:
            log.error(
                "Fill-anchored bracket invalid for %s %s fill=%s tp1=%s tp2=%s stop=%s; flattening",
                symbol, side, fill_price, tp1, tp2, stop,
            )
            self._flatten_symbol(symbol, now)
            return f"flattened {symbol}: fill-anchored bracket invalid"

        children: list = []
        tp1_trade = tp2_trade = None
        stop_order = None
        stop_trade = None
        if entry_filled:
            if tp1_qty:
                tp1_order = self._standalone_exit(LimitOrder(exit_side, tp1_qty, tp1))
                tp1_trade = self._place(contract, tp1_order)
                children.append(tp1_trade)
            if tp2_qty and runner_qty >= 0 and len(prices) == 4:
                tp2_order = self._standalone_exit(LimitOrder(exit_side, tp2_qty, tp2))
                tp2_trade = self._place(contract, tp2_order)
                children.append(tp2_trade)
            stop_order = self._standalone_exit(StopOrder(exit_side, quantity, stop))
            stop_trade = self._place(contract, stop_order)
            children.append(stop_trade)
            self.ib.sleep(0.5)

        log.info(
            "Scaled bracket %s %s %s localSymbol=%s qty=%s type=MKT fill=%s limit=%s tp1=%s tp2=%s stop=%s status=%s "
            "tp1_qty=%s tp2_qty=%s runner_qty=%s exits=%s tp2_source=%s ema50=%s strategy=%s",
            exchange, side, symbol, contract_label(contract), quantity, fill_price, limit, tp1, tp2, stop,
            parent_trade.orderStatus.status, tp1_qty, tp2_qty, runner_qty,
            "armed" if entry_filled else "deferred-until-fill",
            (TP2_LABEL if tp2_ema50 and self._dynamic_tp2_enabled() and not is_trend_leg else "static"),
            tp2_ema50, leg_tag,
        )
        # Any dead protective exit right after a fill flattens the symbol.
        if entry_filled and children:
            child_statuses = [t.orderStatus.status for t in children]
            if any(status in _DEAD_ORDER for status in child_statuses):
                log.error("Protective orders rejected for %s; flattening", symbol)
                self._flatten_symbol(symbol, now)
                return f"flattened {symbol}: protective orders rejected"

        self._scaled_positions[symbol] = {
            "symbol": symbol,
            "side": side,
            "exit_side": exit_side,
            "entry_price": float(fill_price),
            "entry_time": self._as_wall(now).isoformat(),
            "tp1_price": float(tp1),
            "tp2_price": float(tp2),
            "tp2_label": self._tp2_label(),
            "ema50": float(tp2_ema50) if tp2_ema50 else None,
            "tp2_ema50": float(tp2_ema50) if tp2_ema50 else None,
            "strategy": leg_tag,
            "stop_pct": float(
                stop_pct if stop_pct is not None else (getattr(self, "_stop_pct", 0.12) or 0.12)
            ),
            "stop_price_initial": float(stop),
            "reference_price": float(fill_price),
            "tick": tick,
            "quantity": quantity,
            "tp1_qty": tp1_qty,
            "tp2_qty": tp2_qty,
            "runner_qty": runner_qty,
            "contract": contract,
            "local_symbol": contract_label(contract),
            "contract_label": contract_label(contract),
            "parent_trade": parent_trade,
            "signal_price": float(signal_price) if signal_price else float(limit),
            "entry_slippage": slip,
            "tp1_trade": tp1_trade,
            "tp2_trade": tp2_trade,
            "stop_trade": stop_trade,
            "stop_order": stop_order,
            "trailing_trade": None,
            "trailing_order": None,
            "trailing_qty": 0,
            "trail_pct": float(trail_pct) if trail_pct is not None else self._trail_pct_for(),
            "trail_pct_effective": float(trail_pct) if trail_pct is not None else self._trail_pct_for(),
            "runner_trail_tightened": False,
            "last_price": None,
            "tp1_done": False,
            "tp2_done": False,
            "trailing_active": False,
            "stop_price": float(stop),
            "best_price": float(fill_price),
            # ENTRY FILLED posts here when filled; a deferred entry
            # (poll missed the fill) posts once when reconcile first
            # discovers the live position. See _reconcile_symbol.
            "entry_discord_notified": bool(entry_filled),
        }
        anchored_prices = (
            (float(fill_price), float(tp1), float(tp2), float(stop))
            if len(prices) == 4
            else (float(fill_price), float(tp2), float(stop))
        )
        self._record_open_trade(
            symbol, side, anchored_prices, contract, now,
            strategy_tag=leg_tag,
            signal_price=float(signal_price) if signal_price else float(limit),
            slippage=slip,
            entry_discord_notified=bool(entry_filled),
        )
        # Discord: only a filled entry is a real trade event. A
        # deferred entry (fill poll missed) posts its ENTRY FILLED
        # once when reconcile discovers the live position (see
        # _reconcile_symbol); until then it stays silent.
        if entry_filled:
            self._notify_entry_filled(
                symbol, side, leg_tag, quantity,
                float(fill_price), float(stop), float(tp1), float(tp2),
                trail_pct=float(trail_pct) if trail_pct is not None else self._trail_pct_for(),
            )
        return (
            f"submitted {side} {symbol} {quantity}@{fill_price} MKT "
            f"tp1={tp1} tp2={tp2} stop={stop} via {exchange} [{leg_tag}]"
        )

    # Backwards-compatible alias used by older callers/tests.
    _submit_scaled_bracket = _submit_bracket

    def _qualified_contract(self, contract):
        """Contract ready for order routing (exchange populated).

        Contracts taken from ``ib.positions()`` carry an EMPTY exchange;
        IBKR rejects every order on them instantly (Error 321 "Missing
        order exchange") — proven live 2026-12-16 when watchdog market
        flattens and restored stops placed on position contracts never
        filled. Qualify via IBKR first; for CME futures roots fall back
        to the CME exchange so a placement can never die that way.
        """
        if contract is None or self.ib is None:
            return contract
        if getattr(contract, "exchange", ""):
            return contract
        qualify = getattr(self.ib, "qualifyContracts", None)
        if callable(qualify):
            try:
                qualified = qualify(contract)
                if isinstance(qualified, (list, tuple)):
                    qualified = qualified[0] if qualified else None
                if qualified is not None:
                    if getattr(qualified, "exchange", ""):
                        return qualified
                    contract = qualified
            except Exception:
                log.debug("qualifyContracts failed; using CME exchange fallback", exc_info=True)
        try:
            if getattr(contract, "symbol", "") in FUTURE_TICK and not getattr(contract, "exchange", ""):
                contract.exchange = CME_EXCHANGE
        except Exception:
            log.debug("Could not set exchange fallback on contract", exc_info=True)
        return contract

    def _place(self, contract, order):
        contract = self._qualified_contract(contract)
        order.outsideRth = True
        order.tif = "GTC"
        order.orderRef = ORDER_REF
        order.account = self.account or ""
        # Every order this trader sends is standalone: never a bracket
        # child (IBKR resizes those to the parent qty) and never in an
        # OCA group (siblings would cancel/reduce each other on fill).
        order.parentId = 0
        order.ocaGroup = ""
        order.ocaType = 0
        return self.ib.placeOrder(contract, order)

    @staticmethod
    def _standalone_exit(order):
        """Make an exit order independent: no parent, no OCA linkage.

        IBKR rewrites bracket-attached children (parentId set) to the
        parent quantity and cancels OCA siblings when one fills, either
        of which breaks the 1/1/1 scaled split. Standalone exits keep
        their submitted totalQuantity (verified live 2026-12-16), and
        this code resizes/cancels them explicitly as legs fill.
        """
        order.parentId = 0
        order.ocaGroup = ""
        order.ocaType = 0
        order.transmit = True
        return order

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
        """Shrink the fixed hard stop to ``remaining`` contracts (price unchanged).

        Live IBKR cancels the STP sibling when TP1 fills (seen 2026-12-16:
        re-placing the done order raises ib_insync's AssertionError and
        left TP2/stop orphaned). A working stop is resized in place; a
        done/dead one is replaced with a fresh StopOrder at the same price.
        """
        assert self.ib is not None
        # ``remaining`` must always be abs(live IBKR position qty) at the
        # call sites (3 on entry, 2 after TP1, 1 after TP2): the working
        # STP then matches what IBKR actually holds, so it can neither
        # under-close (stray naked contract) nor over-close (flip).
        stop_order = state.get("stop_order") or getattr(state.get("stop_trade"), "order", None)
        if stop_order is None or int(remaining) <= 0:
            return
        state["stop_order"] = stop_order
        stop_price = float(
            getattr(stop_order, "auxPrice", 0)
            or state.get("stop_price_initial")
            or state.get("stop_price")
            or 0
        )
        if self._trade_working(state.get("stop_trade")):
            stop_order.totalQuantity = int(remaining)
            try:
                state["stop_trade"] = self.ib.placeOrder(
                    self._qualified_contract(state["contract"]), stop_order
                )
                return
            except Exception:
                log.warning("Stop quantity resize failed for %s", symbol, exc_info=True)
        if stop_price <= 0:
            return
        fresh = StopOrder(str(state.get("exit_side") or "SELL"), int(remaining), stop_price)
        state["stop_trade"] = self._place(state["contract"], fresh)
        state["stop_order"] = fresh
        log.info("Stop re-placed fresh for %s x%s @ %s (previous stop was done)", symbol, remaining, stop_price)

    def _live_ema50(self, symbol: str) -> float | None:
        """Live 1-minute 50-period EMA for ``symbol`` (SPY/QQQ/IWM), or None.

        Resolution order: explicit ``ema50_provider`` (authoritative when
        set), then scanner hints (``_ema50_hints``, fed each cycle by
        main.py / alert enrichment), then the shared data_fetcher 1m
        frame -- but only when that feed is already connected, so a
        trader-only/test process never opens a market-data socket here.
        None means "no EMA available": callers keep the static TP2 target.
        """
        provider = getattr(self, "ema50_provider", None)
        if provider is not None:
            value = None
            try:
                if callable(provider):
                    value = provider(symbol)
                elif isinstance(provider, dict):
                    value = provider.get(symbol)
            except Exception:
                log.debug("ema50_provider failed for %s", symbol, exc_info=True)
                return None
            try:
                number = float(value) if value is not None else None
            except (TypeError, ValueError):
                number = None
            return number if (number is not None and number > 0 and not math.isnan(number)) else None
        hint = (getattr(self, "_ema50_hints", None) or {}).get(symbol)
        try:
            hint_value = float(hint) if hint is not None else None
        except (TypeError, ValueError):
            hint_value = None
        if hint_value is not None and hint_value > 0 and not math.isnan(hint_value):
            return hint_value
        try:
            from data_fetcher import connection_status, fetch_bars

            if not connection_status().get("connected"):
                return None
            return ema50_from_bars(fetch_bars(symbol, 1))
        except Exception:
            log.debug("1m 50-EMA fetch failed for %s", symbol, exc_info=True)
            return None

    @staticmethod
    def _valid_trend5(value) -> dict | None:
        """Normalize a trend-metrics mapping, or None when unusable."""
        if not isinstance(value, dict):
            return None
        try:
            metrics = {
                "ema20": float(value.get("ema20")),
                "slope": float(value.get("slope")),
                "atr14": float(value.get("atr14")),
            }
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in metrics.values()):
            return None
        if metrics["ema20"] <= 0 or metrics["atr14"] <= 0:
            return None
        return metrics

    def _dynamic_tp2_enabled(self) -> bool:
        """True when TP2 tracks the 1m 50-EMA (off holds the static target)."""
        return bool(getattr(self, "_enable_dynamic_tp2", ENABLE_DYNAMIC_TP2))

    def _tp2_label(self) -> str:
        return TP2_LABEL if self._dynamic_tp2_enabled() else "TP2 (FIXED)"

    def _trail_pct_for(self, state: dict | None = None) -> float:
        """Resolved runner trail percent; an explicit 0.0 means disabled."""
        if state is not None and state.get("trail_pct") is not None:
            try:
                return float(state["trail_pct"])
            except (TypeError, ValueError):
                pass
        value = getattr(self, "_trail_pct", None)
        if value is None:
            return float(DEFAULT_TRAIL_PCT)
        try:
            return float(value)
        except (TypeError, ValueError):
            return float(DEFAULT_TRAIL_PCT)

    def _live_adx15(self, symbol: str, alert: dict | None = None) -> float | None:
        """Last completed 15m ADX(14) for ``symbol``, or None.

        The alert-carried value wins, then the scanner-seeded hints;
        anything non-finite is unavailable (the chop gate fails closed).
        """
        candidates = []
        if isinstance(alert, dict):
            candidates.append(alert.get("adx15"))
        candidates.append((getattr(self, "_adx15_hints", None) or {}).get(symbol))
        for raw in candidates:
            if raw is None:
                continue
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                return value
        return None

    def _live_atr15_pct(self, symbol: str, alert: dict | None = None) -> float | None:
        """Last completed 15m ATR(14) percent for ``symbol``, or None.

        The alert-carried value wins, then the scanner-seeded hints;
        anything non-finite is unavailable (the volatility floor fails
        closed).
        """
        candidates = []
        if isinstance(alert, dict):
            candidates.append(alert.get("atr15_pct"))
        candidates.append((getattr(self, "_atr15_pct_hints", None) or {}).get(symbol))
        for raw in candidates:
            if raw is None:
                continue
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                return value
        return None

    def _live_bar_time(self, symbol: str, alert: dict | None = None, now: datetime | None = None):
        """Latest 1m bar open timestamp for ``symbol``, or None.

        Resolution order mirrors :meth:`_live_adx15`: explicit
        ``bar_time_provider`` (authoritative when set), then the
        alert-carried value, then scanner-seeded hints. None means the
        stale-data guard fails closed during active entry windows.
        """
        provider = getattr(self, "bar_time_provider", None)
        if provider is not None:
            try:
                if callable(provider):
                    return provider(symbol)
                if isinstance(provider, dict):
                    return provider.get(symbol)
            except Exception:
                log.debug("bar_time_provider failed for %s", symbol, exc_info=True)
                return None
            return None
        candidates = []
        if isinstance(alert, dict):
            candidates.append(alert.get("bar_time") or alert.get("latest_bar_time"))
        candidates.append((getattr(self, "_bar_time_hints", None) or {}).get(symbol))
        # The guard asks for the LATEST bar: take the freshest usable
        # timestamp among the alert's signal bar and the scanner hint
        # (main.py reseeds hints from the newest scan row each cycle).
        best = None
        best_age = None
        for raw in candidates:
            if raw is None:
                continue
            age = bar_age_seconds(raw, now or datetime.now(CT))
            if age is None:
                if best is None:
                    best = raw
                continue
            if best_age is None or age < best_age:
                best = raw
                best_age = age
        return best

    def _live_trend5(self, symbol: str) -> dict | None:
        """Completed-bar 5m EMA20/slope/ATR14 for ``symbol``, or None.

        Resolution order mirrors :meth:`_live_ema50`: explicit
        ``trend5_provider`` (authoritative when set), then scanner hints
        (``_trend5_hints``, fed each cycle by main.py / alert
        enrichment), then the shared data_fetcher 5-minute frame -- but
        only when that feed is already connected, so a trader-only/test
        process never opens a market-data socket here. None means no
        usable trend data: the SKIP_EMA_SLOPE guard fails open.
        """
        provider = getattr(self, "trend5_provider", None)
        if provider is not None:
            try:
                if callable(provider):
                    value = provider(symbol)
                elif isinstance(provider, dict):
                    value = provider.get(symbol)
                else:
                    value = None
            except Exception:
                log.debug("trend5_provider failed for %s", symbol, exc_info=True)
                return None
            return self._valid_trend5(value)
        hint = self._valid_trend5((getattr(self, "_trend5_hints", None) or {}).get(symbol))
        if hint is not None:
            return hint
        try:
            from data_fetcher import connection_status, five_minute_trend

            if not connection_status().get("connected"):
                return None
            return self._valid_trend5(five_minute_trend(symbol))
        except Exception:
            log.debug("5m trend fetch failed for %s", symbol, exc_info=True)
            return None

    def _live_price(self, contract) -> float | None:
        """Best available live price for ``contract`` via reqTickers, or None."""
        if self.ib is None or contract is None:
            return None
        request = getattr(self.ib, "reqTickers", None)
        if not callable(request):
            return None
        try:
            tickers = request(contract)
        except Exception:
            log.debug("reqTickers failed", exc_info=True)
            return None
        if not tickers:
            return None
        ticker = tickers[0]
        for attr in ("marketPrice", "last", "close"):
            value = getattr(ticker, attr, None)
            try:
                value = value() if callable(value) else value
                price = float(value)
            except (TypeError, ValueError):
                continue
            if price > 0 and not math.isnan(price):
                return price
        return None

    @staticmethod
    def _trade_working(trade) -> bool:
        return trade is not None and PaperTrader._order_is_working(trade)

    def _live_position_detail(self) -> dict:
        """{symbol: (qty, entry_quote, contract)} from live IBKR positions."""
        detail: dict[str, tuple[float, float, object]] = {}
        assert self.ib is not None
        for position in self.ib.positions():
            if self.account and position.account not in {"", self.account}:
                continue
            symbol = display_name(position.contract.symbol)
            if symbol in TRADE_SYMBOLS and position.position != 0:
                detail[symbol] = (
                    float(position.position),
                    quote_from_cost(position.avgCost, position.contract.multiplier),
                    position.contract,
                )
        return detail

    def _working_trades_by_symbol(self) -> dict[str, list]:
        grouped: dict[str, list] = {symbol: [] for symbol in TRADE_SYMBOLS}
        if self.ib is None:
            return grouped
        try:
            trades = list(self.ib.openTrades())
        except Exception:
            log.debug("openTrades failed during reconciliation", exc_info=True)
            return grouped
        for trade in trades:
            if not self._order_is_working(trade):
                continue
            if getattr(getattr(trade, "order", None), "orderRef", None) not in (None, "", ORDER_REF):
                continue
            try:
                symbol = display_name(trade.contract.symbol)
            except Exception:
                continue
            if symbol in grouped:
                grouped[symbol].append(trade)
        return grouped

    def _build_recovered_state(self, symbol, qty, entry_quote, contract, working, when) -> dict:
        """Rebuild a scaled-bracket state for a live position after a restart.

        Journal levels/legs win; fills the journal missed (process died
        between the IBKR fill and _manage_scaled_exits) are inferred from
        the live quantity deficit, in TP1-then-TP2 order, at the limit
        prices. Working IBKR orders are matched back onto their legs.
        """
        journal = self._open_journal_trade(symbol)
        exits = (journal or {}).get("exits") or []
        exit_types = {str(item.get("type") or "").upper() for item in exits}
        exited_qty = sum(int(item.get("qty") or 0) for item in exits)
        side = str((journal or {}).get("side") or ("BUY" if qty > 0 else "SELL")).upper()
        # Stale-journal guard: an OPEN journal trade from an older trade
        # whose side disagrees with the LIVE qty sign (e.g. Dec-15 QQQ
        # LONG journal vs today's live SHORT) must not supply levels —
        # rebuilding from it re-arms wrong-side exits. Synthesize from
        # the live quantity/average cost instead.
        if journal is not None and qty and side != ("BUY" if qty > 0 else "SELL"):
            log.warning(
                "Recovered %s: journal side %s disagrees with live qty %s; "
                "ignoring stale journal levels", symbol, side, qty,
            )
            journal = None
            exits = []
            exit_types = set()
            exited_qty = 0
            side = "BUY" if qty > 0 else "SELL"
        exit_side = "SELL" if side == "BUY" else "BUY"
        entry = float((journal or {}).get("entry_price") or entry_quote or 0)
        root = SYMBOLS.get(symbol, "")
        tick = float(FUTURE_TICK.get(root, 0.01))
        tp1 = (journal or {}).get("tp1")
        tp2 = (journal or {}).get("tp2")
        stop = (journal or {}).get("stop")
        if entry > 0 and (tp1 is None or tp2 is None or stop is None):
            prices = scaled_bracket_prices(
                side,
                entry,
                stop_dollars=dollars_from_percent(entry, self._stop_pct),
                target_dollars=dollars_from_percent(entry, self._target_pct),
                tick=tick,
            )
            if prices is not None:
                _limit, synth_tp1, synth_tp2, synth_stop = prices
                tp1 = synth_tp1 if tp1 is None else tp1
                tp2 = synth_tp2 if tp2 is None else tp2
                stop = synth_stop if stop is None else stop
        quantity = int((journal or {}).get("quantity") or 0) or max(3, int(abs(qty)))
        tp1_qty, tp2_qty, runner_qty = split_take_profit_quantities(quantity)
        tp1_done = "TP1" in exit_types
        tp2_done = "TP2" in exit_types
        # Infer journal-missed TP fills from the live quantity deficit.
        # No order trade survives the restart; _record_journal_exit
        # looks the exec ID up from account-wide executions.
        if journal is not None and entry > 0:
            deficit = quantity - exited_qty - int(abs(qty))
            if deficit >= tp1_qty and not tp1_done and tp1:
                tp1_done = True
                self._record_journal_exit(symbol, "TP1", float(tp1), tp1_qty, when)
                deficit -= tp1_qty
            if deficit >= tp2_qty and tp2_qty and not tp2_done and tp2:
                tp2_done = True
                self._record_journal_exit(symbol, "TP2", float(tp2), tp2_qty, when)
        state = {
            "symbol": symbol,
            "side": side,
            "exit_side": exit_side,
            "entry_price": entry,
            "entry_time": (journal or {}).get("entry_time"),
            "tp1_price": float(tp1 or 0),
            "tp2_price": float(tp2 or 0),
            "tp2_label": self._tp2_label(),
            "ema50": None,
            "tp2_ema50": None,
            "strategy": (
                TREND_DONCHIAN_STRATEGY
                if str((journal or {}).get("strategy") or "").strip().upper() == TREND_DONCHIAN_STRATEGY
                else MR_STRATEGY
            ),
            "stop_pct": (
                float(TREND_STOP_PCT)
                if str((journal or {}).get("strategy") or "").strip().upper() == TREND_DONCHIAN_STRATEGY
                else float(getattr(self, "_stop_pct", 0.12) or 0.12)
            ),
            "stop_price_initial": float(stop or 0),
            "reference_price": entry,
            "tick": tick,
            "quantity": quantity,
            "tp1_qty": tp1_qty,
            "tp2_qty": tp2_qty,
            "runner_qty": runner_qty,
            "contract": contract,
            "local_symbol": contract_label(contract) if contract is not None else None,
            "contract_label": contract_label(contract) if contract is not None else None,
            "parent_trade": None,
            "tp1_trade": None,
            "tp2_trade": None,
            "stop_trade": None,
            "stop_order": None,
            "trailing_trade": None,
            "trailing_order": None,
            "trailing_qty": 0,
            "trail_pct": (
                float(TREND_TRAIL_PCT)
                if str((journal or {}).get("strategy") or "").strip().upper() == TREND_DONCHIAN_STRATEGY
                else self._trail_pct_for()
            ),
            "trail_pct_effective": (
                float(TREND_TRAIL_PCT)
                if str((journal or {}).get("strategy") or "").strip().upper() == TREND_DONCHIAN_STRATEGY
                else self._trail_pct_for()
            ),
            "runner_trail_tightened": False,
            "last_price": None,
            "tp1_done": tp1_done,
            "tp2_done": tp2_done,
            "trailing_active": False,
            "stop_price": float(stop or 0),
            "best_price": entry,
            "recovered": True,
            # ENTRY FILLED already posted pre-restart (journal flag)?
            # Deferred/legacy entries still owe one at recovery
            # discovery; no-journal (manual/stale) positions never post.
            "entry_discord_notified": bool(
                journal is None or journal.get("entry_discord_notified")
            ),
        }
        for trade in working:
            order = trade.order
            otype = str(getattr(order, "orderType", "") or "").upper()
            if otype == "TRAIL":
                state["trailing_trade"] = trade
                state["trailing_order"] = order
                state["trailing_active"] = True
                state["trailing_qty"] = int(getattr(order, "totalQuantity", 0) or 0)
                # A TRAIL only ever arms after both TPs filled.
                state["tp1_done"] = True
                state["tp2_done"] = True
            elif otype in ("STP", "STOP"):
                state["stop_trade"] = trade
                state["stop_order"] = order
            elif otype == "LMT":
                try:
                    lmt = float(getattr(order, "lmtPrice", 0) or 0)
                except (TypeError, ValueError):
                    continue
                if state["tp1_price"] and abs(lmt - state["tp1_price"]) < 1e-9:
                    state["tp1_trade"] = trade
                elif state["tp2_price"] and abs(lmt - state["tp2_price"]) < 1e-9:
                    state["tp2_trade"] = trade
                elif (
                    state["tp2_trade"] is None
                    and not state["tp2_done"]
                    and state["tp1_price"]
                    and (
                        lmt > state["tp1_price"]
                        if state["side"] == "BUY"
                        else lmt < state["tp1_price"]
                    )
                ):
                    # TP2 tracks the 1m 50-EMA, so its resting price may
                    # have moved from the journal level before the restart.
                    state["tp2_trade"] = trade
                    state["tp2_price"] = lmt
        return state

    def _maybe_tighten_runner(self, symbol: str, state: dict, price: float | None) -> list[str]:
        """Step the runner trail down 0.12% -> 0.06% past +0.40% profit."""
        if not state.get("trailing_active") or state.get("runner_trail_tightened"):
            return []
        if price is None:
            return []
        entry = float(state.get("entry_price") or 0)
        base_pct = float(
            self._trail_pct_for(state)
        )
        effective = effective_runner_trail_pct(entry, float(price), str(state.get("side") or ""), base_pct)
        if effective >= base_pct:
            return []
        assert self.ib is not None
        tick = float(state.get("tick") or 0.01)
        trail = trailing_amount(entry, effective, tick)
        current_stop = float(
            state.get("current_trailing_stop") or breakeven_price(entry, tick)
        )
        best = float(state.get("best_price") or entry)
        new_stop = next_trailing_stop(str(state.get("side") or ""), current_stop, best, trail, tick)
        old = state.get("trailing_order")
        if old is not None:
            try:
                self.ib.cancelOrder(old)
            except Exception:
                log.warning("Cancel trail for tighten failed %s", symbol, exc_info=True)
        qty = int(state.get("trailing_qty") or 0) or max(1, int(state.get("runner_qty") or 1))
        order = Order(
            orderType="TRAIL",
            action=state["exit_side"],
            totalQuantity=qty,
            auxPrice=trail,
            trailStopPrice=new_stop,
        )
        order.outsideRth = True
        order.tif = "GTC"
        order.orderRef = ORDER_REF
        order.account = self.account or ""
        try:
            state["trailing_trade"] = self.ib.placeOrder(
                self._qualified_contract(state["contract"]), order
            )
        except Exception:
            log.warning("Runner trail tighten placement failed %s", symbol, exc_info=True)
            return []
        state["trailing_order"] = order
        state["trailing_qty"] = qty
        state["trail_pct_effective"] = effective
        state["runner_trail_tightened"] = True
        state["current_trailing_stop"] = new_stop
        state["stop_price"] = new_stop
        return [
            f"runner trail tightened {symbol}: profit >+{RUNNER_TRAIL_TIGHTEN_AT_PCT:g}% "
            f"from entry, trail {base_pct:g}% -> {effective:g}% (stop {new_stop})"
        ]

    def _cancel_working_orders_for_symbol(self, symbol: str) -> int:
        """Cancel every working IBKR order attributed to ``symbol``."""
        if self.ib is None:
            return 0
        cancelled = 0
        try:
            trades = list(self.ib.openTrades())
        except Exception:
            log.warning("Watchdog cancel: openTrades failed for %s", symbol, exc_info=True)
            return 0
        for trade in trades:
            if not self._order_is_working(trade):
                continue
            try:
                if display_name(trade.contract.symbol) != symbol:
                    continue
            except Exception:
                continue
            try:
                self.ib.cancelOrder(trade.order)
                cancelled += 1
            except Exception:
                log.warning("Watchdog cancel failed for %s order %s", symbol, getattr(trade.order, "orderId", ""), exc_info=True)
        return cancelled

    # --- Discord trade-lifecycle notifications ---------------------
    # Discord receives ONLY actual trade lifecycle events from this
    # class: filled entries, TP/SL/runner/flatten exits, and critical
    # safety halts (daily-loss trip, drawdown-shield latch, missing
    # protective stop). Scanner candidates and every SKIP_* denial stay
    # in the local log / dashboard and never reach the webhook. The EOD
    # summary is posted separately by eod_chart.py.

    def _discord_daily_pnl(self, when=None) -> float | None:
        """Running daily PnL for exit alerts: IBKR first, journal fallback.

        IBKR's today-only daily PnL is authoritative; when IBKR has not
        answered, fall back to today's journal exit PnL sum (gross, no
        commissions). None when neither source has a figure. Never raises.
        """
        try:
            value = self._daily_pnl(when)
        except Exception:
            value = None
        if value is not None:
            try:
                amount = float(value)
            except (TypeError, ValueError):
                amount = None
            if amount is not None and math.isfinite(amount):
                return amount
        try:
            day = self._ct_today(when).isoformat() if when is not None else self._ct_today().isoformat()
        except Exception:
            return None
        total = 0.0
        seen = False
        for trade in getattr(self, "_trades", []) or []:
            if str((trade.get("entry_time") or ""))[:10] != day:
                continue
            for item in trade.get("exits") or []:
                try:
                    total += float(item.get("pnl") or 0)
                    seen = True
                except (TypeError, ValueError):
                    continue
        return total if seen else None

    def _discord_mode_label(self) -> str:
        """Paper/Live label for entry embed footers (paper accounts are DU*)."""
        account = str(getattr(self, "account", "") or "")
        if account.startswith("D"):
            return "Paper"
        if account.startswith("U"):
            return "Live"
        return "Paper/Live"

    def _discord_thumbnail_url(self, side) -> str:
        """Optional entry thumbnail: instance override, then env, then config."""
        side_label = _discord_side_label(side)
        attr = (
            "discord_long_thumbnail_url" if side_label == "LONG" else "discord_short_thumbnail_url"
        )
        env_key = (
            "DISCORD_LONG_THUMBNAIL_URL" if side_label == "LONG" else "DISCORD_SHORT_THUMBNAIL_URL"
        )
        configured = str(getattr(self, attr, "") or "").strip()
        if configured:
            return configured
        from_env = str(os.getenv(env_key) or "").strip()
        if from_env:
            return from_env
        fallback = DISCORD_LONG_THUMBNAIL_URL if side_label == "LONG" else DISCORD_SHORT_THUMBNAIL_URL
        return str(fallback or "").strip()

    def _dispatch_discord(self, text: str, embed: dict | None = None) -> bool:
        """Send via _send_discord_text, tolerating one-arg test doubles."""
        try:
            return bool(self._send_discord_text(text, embed))
        except TypeError:
            return bool(self._send_discord_text(text))

    def _notify_entry_filled(self, symbol, side, strategy_tag, quantity, fill_price, stop_price, tp1_price, tp2_price, trail_pct=None) -> None:
        """One Discord entry embed for a filled entry bracket. Best-effort."""
        try:
            adx15 = self._live_adx15(symbol)
            atr15_pct = self._live_atr15_pct(symbol)
            try:
                from regime import display_regime

                regime_label = display_regime(
                    adx15, atr15_pct, float(getattr(self, "_trend_adx_min", 30.0))
                )
            except Exception:
                regime_label = None
            if trail_pct is None:
                state = (getattr(self, "_scaled_positions", None) or {}).get(symbol) or {}
                trail_pct = state.get("trail_pct_effective", state.get("trail_pct"))
            embed = build_entry_embed(
                symbol, side, strategy_tag, quantity,
                fill_price, stop_price, tp1_price, tp2_price,
                trail_pct=trail_pct,
                regime_label=regime_label,
                adx15=adx15,
                atr15_pct=atr15_pct,
                mode=self._discord_mode_label(),
                thumbnail_url=self._discord_thumbnail_url(side),
            )
            self._dispatch_discord(
                format_trade_entry_discord(
                    symbol, side, strategy_tag, quantity,
                    fill_price, stop_price, tp1_price, tp2_price,
                ),
                embed,
            )
        except Exception:
            log.debug("Entry Discord alert failed for %s", symbol, exc_info=True)

    def _notify_exit_filled(self, symbol, kind, quantity, price, pnl, when=None, remaining_qty=None) -> None:
        """One Discord exit embed for a recorded exit leg. Best-effort."""
        try:
            daily_pnl = self._discord_daily_pnl(when)
            embed = build_exit_embed(
                symbol, kind, quantity, price, pnl,
                daily_pnl=daily_pnl, remaining_qty=remaining_qty, timestamp=when,
            )
            self._dispatch_discord(
                format_trade_exit_discord(
                    symbol, kind, quantity, price, pnl,
                    daily_pnl=daily_pnl,
                ),
                embed,
            )
        except Exception:
            log.debug("Exit Discord alert failed for %s %s", symbol, kind, exc_info=True)

    def _notify_safety_halt(self, detail: str) -> None:
        """One Discord safety-halt embed for a critical halt. Best-effort."""
        try:
            self._dispatch_discord(
                format_safety_halt_discord(detail),
                build_safety_halt_embed(detail),
            )
        except Exception:
            log.debug("Safety-halt Discord alert failed", exc_info=True)

    def _send_discord_text(self, text: str, embed: dict | None = None) -> bool:
        """Best-effort Discord post for trade lifecycle events.

        Posts a rich embed when one is supplied, else plain content.
        Never raises: a notification failure must not disturb bracket
        management. The webhook resolves from ``discord_webhook_url``
        (tests/embedders), then the ``DISCORD_WEBHOOK_URL`` env/config
        value.
        """
        webhook = str(getattr(self, "discord_webhook_url", None) or DISCORD_WEBHOOK or "").strip()
        if not webhook:
            return False
        try:
            import requests

            payload = {"embeds": [embed]} if embed else {"content": str(text)}
            response = requests.post(webhook, json=payload, timeout=5)
            return int(response.status_code) < 400
        except Exception:
            log.debug("Discord notification failed", exc_info=True)
            return False

    def _check_bracket_integrity(self, symbol, state, qty, working_trades=None, when=None) -> list[str]:
        """Bracket-integrity watchdog: alert when protection is missing.

        Runs every reconcile cycle for each open position (before the
        missing-leg restore below). If the bracket has no working
        protective stop (fixed STP or active runner trail), log a
        warning, return a journal line, and send one Discord alert per
        episode per symbol; the restore in ``_reconcile_symbol`` then
        re-arms protection as usual. The alerted set clears as soon as
        protection is seen working (or the position closes), so a
        later episode alerts again.
        """
        try:
            held = int(round(abs(float(qty or 0))))
        except (TypeError, ValueError):
            held = 0
        alerted = getattr(self, "_missing_stop_alerted", None)
        if alerted is None:
            self._missing_stop_alerted = set()
            alerted = self._missing_stop_alerted
        if held <= 0:
            alerted.discard(symbol)
            return []
        if has_working_protective_stop(state, working_trades):
            alerted.discard(symbol)
            return []
        log.warning(
            "BRACKET_WATCHDOG %s x%s: open position missing protective "
            "stop-loss order; reconcile will restore it",
            symbol, held,
        )
        line = (
            f"BRACKET_WATCHDOG {symbol} x{held}: missing protective "
            "stop-loss order (restoring)"
        )
        if symbol not in alerted:
            alerted.add(symbol)
            side = str((state or {}).get("side") or "")
            self._notify_safety_halt(missing_stop_detail(symbol, side, held))
        return [line]

    def _watchdog_flatten_if_breached(self, symbol, state, qty, price, when, contract=None) -> list[str]:
        """Hard initial-stop watchdog for one open symbol.

        Every cycle: if the symbol holds any position (``qty != 0``) and
        live ``price`` has reached/breached the trade's
        ``initial_stop_price`` in the trade's favour direction (LONG
        ``price <= stop``, SHORT ``price >= stop``), cancel ALL working
        orders for the symbol and market-flatten the ENTIRE remaining
        live position. Backstop to the working STP: even if that STP
        was mis-sized (e.g. closed only 1 of 2 contracts after TP1) or
        orphaned, no contract can ride past the initial stop naked.
        """
        assert self.ib is not None
        try:
            live_qty = float(qty or 0)
        except (TypeError, ValueError):
            return []
        if live_qty == 0:
            return []
        side = str(state.get("side") or ("BUY" if live_qty > 0 else "SELL"))
        stop_price = float(state.get("stop_price_initial") or 0)
        if not initial_stop_breached(side, price, stop_price):
            return []
        held = int(round(abs(live_qty)))
        if held <= 0:
            return []
        contract = contract or state.get("contract")
        if contract is None:
            log.error("Hard initial-stop watchdog %s: no contract to flatten x%s", symbol, held)
            return [
                f"hard initial-stop watchdog {symbol}: price {float(price):g} breached "
                f"initial stop {stop_price:g} but no contract available to flatten x{held}"
            ]
        exit_side = "SELL" if live_qty > 0 else "BUY"
        log.error(
            "Hard initial-stop watchdog %s: price %s breached initial stop %s (side %s); "
            "cancelling all working orders and market-flattening x%s",
            symbol, price, stop_price, side, held,
        )
        cancelled = self._cancel_working_orders_for_symbol(symbol)
        flatten_trade = self._place(contract, MarketOrder(exit_side, held))
        self.ib.sleep(0.5)  # let the fill land so its exec ID journals
        # Journal: account every not-yet-exited contract as STOP at the
        # breach price so the trade closes (TP1 x1 + STOP x2 after TP1).
        journal = self._open_journal_trade(symbol)
        if journal is not None:
            recorded = sum(int(item.get("qty") or 0) for item in journal.get("exits") or [])
            total = int(journal.get("quantity") or state.get("quantity") or held)
            account_qty = max(held, total - recorded) if total else held
            closed = self._record_journal_exit(
                symbol, "STOP", float(price), account_qty, when,
                exec_id=self._trade_exec_id(flatten_trade))
            if closed is None and self._open_journal_trade(symbol) is not None:
                self._record_journal_exit(
                    symbol, "FLATTEN", float(price), account_qty, when,
                    exec_id=self._trade_exec_id(flatten_trade))
        self._scaled_positions.pop(symbol, None)
        self._finish_journal_trade(symbol, when)
        return [
            f"hard initial-stop watchdog {symbol}: price {float(price):g} breached "
            f"initial stop {stop_price:g}; cancelled {cancelled} working order(s), "
            f"market-flattened x{held} @ {float(price):g}"
        ]

    def _reconcile_symbol(self, symbol, qty, entry_quote, contract, working, when, price_hints) -> list[str]:
        """One-symbol restart/orphan reconciliation. Returns log lines."""
        assert self.ib is not None
        actions: list[str] = []
        state = self._scaled_positions.get(symbol)
        recovered_now = False
        if state is None:
            state = self._build_recovered_state(symbol, qty, entry_quote, contract, working, when)
            self._scaled_positions[symbol] = state
            recovered_now = True
            actions.append(
                f"recovered open position {symbol} x{qty:g} after restart; "
                "reconciling protective orders"
            )
        if state.get("contract") is None and contract is not None:
            state["contract"] = contract
        held = int(round(abs(float(qty))))
        if held <= 0:
            return actions
        # Deferred-fill discovery: the submit poll missed this entry's
        # fill, but a live position now proves it filled. Post the
        # ENTRY FILLED alert once (before the watchdog, so a same-cycle
        # stop flatten still sends entry-then-exit), then latch the
        # flag in memory + journal so later cycles/restarts never
        # re-post. Fill price: parent avgFill, else the live position's
        # average-cost quote, else the bracket entry level.
        if not state.get("entry_discord_notified"):
            state["entry_discord_notified"] = True
            fill_price = (
                self._fill_price(state.get("parent_trade"), 0)
                or float(entry_quote or 0)
                or float(state.get("entry_price") or 0)
            )
            self._notify_entry_filled(
                symbol,
                str(state.get("side") or ("BUY" if qty > 0 else "SELL")),
                str(state.get("strategy") or MR_STRATEGY),
                int(state.get("quantity") or held),
                float(fill_price),
                float(state.get("stop_price_initial") or state.get("stop_price") or 0),
                float(state.get("tp1_price") or 0),
                float(state.get("tp2_price") or 0),
                trail_pct=float(
                    state.get("trail_pct_effective") or state.get("trail_pct") or 0
                ),
            )
            try:
                open_trade = self._open_journal_trade(symbol)
                if open_trade is not None and not open_trade.get("entry_discord_notified"):
                    open_trade["entry_discord_notified"] = True
                    self._save_journal()
            except Exception:
                log.debug("Journal entry-notified flag persist failed %s", symbol, exc_info=True)
        hint = (price_hints or {}).get(symbol)
        if not hint:
            hint = (getattr(self, "_price_hints", None) or {}).get(symbol)
        price = float(hint) if hint else self._live_price(state.get("contract") or contract)
        if price:
            state["last_price"] = price
            entry = float(state.get("entry_price") or 0)
            if entry > 0:
                state["best_price"] = (
                    max(float(state.get("best_price") or entry), price)
                    if state.get("side") == "BUY"
                    else min(float(state.get("best_price") or entry), price)
                )
        # Hard initial-stop watchdog FIRST, every cycle: price at/past
        # the initial stop with any live quantity -> cancel everything
        # for the symbol and market-flatten the whole remainder, before
        # any TP/stop restore logic can re-arm partial protection.
        watchdog = self._watchdog_flatten_if_breached(
            symbol, state, qty, price, when, contract=contract
        )
        if watchdog:
            return watchdog
        # Bracket-integrity watchdog: warn + Discord-alert (once per
        # episode) when the open position has no working protective
        # stop, before the restore logic below re-arms it.
        actions.extend(
            self._check_bracket_integrity(symbol, state, qty, working, when)
        )
        exit_side = str(state.get("exit_side") or ("SELL" if state.get("side") == "BUY" else "BUY"))
        tp1_done = bool(state.get("tp1_done")) or self._trade_filled(state.get("tp1_trade"))
        tp2_done = bool(state.get("tp2_done")) or self._trade_filled(state.get("tp2_trade"))
        tp2_price = float(state.get("tp2_price") or 0)
        tp2_qty = int(state.get("tp2_qty") or 0)
        # Dynamic TP2: track the live 1m 50-EMA every cycle while TP2 is
        # still working. Recompute the tick-rounded, profit-floor-clamped
        # target; if live price already crossed the updated target,
        # market-close the TP2 leg at once (cancelling any resting TP2
        # limit first, then the usual TP1+TP2 runner-trail activation).
        # Otherwise modify the resting TP2 limit in place (same orderId)
        # when the target moved by at least one tick. With no EMA
        # available the static target stands and the legacy missed-TP2
        # handling below applies unchanged.
        if (
            not tp2_done
            and tp2_qty > 0
            and not state.get("trailing_active")
            and self._dynamic_tp2_enabled()
        ):
            entry_for_tp2 = float(state.get("entry_price") or 0)
            tick_for_tp2 = float(
                state.get("tick") or FUTURE_TICK.get(SYMBOLS.get(symbol, ""), 0.01)
            )
            ema50 = self._live_ema50(symbol)
            if ema50 and entry_for_tp2 > 0:
                state["ema50"] = float(ema50)
                state["tp2_ema50"] = float(ema50)
                new_tp2 = dynamic_tp2_price(
                    str(state.get("side") or "BUY"),
                    entry_for_tp2,
                    float(ema50),
                    float(state.get("stop_pct") or getattr(self, "_stop_pct", 0.12) or 0.12),
                    tick_for_tp2,
                    fallback=tp2_price or None,
                    tp1_price=float(state.get("tp1_price") or 0) or None,
                )
                if new_tp2 and held >= 2 and tp2_crossed(state.get("side"), price, new_tp2):
                    if self._trade_working(state.get("tp2_trade")):
                        try:
                            self.ib.cancelOrder(state["tp2_trade"].order)
                        except Exception:
                            log.warning("Cancel crossed TP2 failed %s", symbol, exc_info=True)
                    close_trade = self._place(
                        state["contract"], MarketOrder(exit_side, tp2_qty)
                    )
                    if tp1_done and not state.get("tp1_done"):
                        state["tp1_done"] = True
                        self._record_journal_exit(
                            symbol, "TP1", state.get("tp1_price"),
                            int(state.get("tp1_qty") or 0), when,
                            exec_id=self._trade_exec_id(state.get("tp1_trade")),
                        )
                    state["tp2_price"] = float(new_tp2)
                    state["tp2_done"] = True
                    tp2_done = True
                    tp2_price = float(new_tp2)
                    state["tp2_trade"] = close_trade
                    self._record_journal_exit(
                        symbol, "TP2", float(new_tp2), tp2_qty, when,
                        exec_id=self._trade_exec_id(close_trade))
                    remaining_after_tp2 = max(0, held - tp2_qty)
                    actions.append(
                        f"TP2 crossed {symbol}: live {price:g} past updated 1m 50-EMA "
                        f"{TP2_LABEL} {float(new_tp2):g} (EMA50 {float(ema50):g}); "
                        f"market-closed TP2 leg x{tp2_qty}"
                    )
                    if trailing_allowed(
                        int(state.get("quantity") or 0),
                        bool(state.get("tp1_done")),
                        True,
                    ):
                        actions.extend(
                            self._activate_trailing(symbol, state, max(1, remaining_after_tp2))
                        )
                        actions.extend(self._maybe_tighten_runner(symbol, state, price))
                    elif remaining_after_tp2 > 0:
                        self._resize_fixed_stop(symbol, state, remaining_after_tp2)
                        actions.append(
                            f"TP2 filled {symbol}: stop qty -> {remaining_after_tp2} "
                            "(fixed stop held, no trail until TP1+TP2 with a runner)"
                        )
                    return actions
                if new_tp2:
                    if (
                        tp2_price > 0
                        and abs(float(new_tp2) - tp2_price) >= tick_for_tp2 - 1e-9
                        and self._trade_working(state.get("tp2_trade"))
                    ):
                        tp2_order = state["tp2_trade"].order
                        old_tp2 = tp2_price
                        tp2_order.lmtPrice = float(new_tp2)
                        try:
                            state["tp2_trade"] = self.ib.placeOrder(
                                self._qualified_contract(state["contract"]), tp2_order
                            )
                        except Exception:
                            log.warning("TP2 modify failed %s", symbol, exc_info=True)
                            tp2_order.lmtPrice = old_tp2
                        else:
                            state["tp2_price"] = float(new_tp2)
                            tp2_price = float(new_tp2)
                            actions.append(
                                f"TP2 updated {symbol}: 1m 50-EMA target {old_tp2:g} -> "
                                f"{float(new_tp2):g} ({TP2_LABEL}, modified order "
                                f"{getattr(tp2_order, 'orderId', '')})"
                            )
                    else:
                        # Not working yet (deferred/restore below) or a
                        # sub-tick/no move: sync state so a restored TP2
                        # is placed at the dynamic target.
                        state["tp2_price"] = float(new_tp2)
                        tp2_price = float(new_tp2)
        crossed_tp2 = bool(
            price
            and tp2_price > 0
            and (
                price >= tp2_price
                if state.get("side") == "BUY"
                else price <= tp2_price
            )
        )
        # Missed TP2: qty >= 2, TP2 not done, price already past TP2 and
        # the TP2 limit is not working (orphaned/dead, or never restored).
        # Market-close the TP2 leg now and arm the runner trail at once.
        if not tp2_done and tp2_qty > 0 and held >= 2 and crossed_tp2:
            if self._trade_working(state.get("tp2_trade")):
                try:
                    self.ib.cancelOrder(state["tp2_trade"].order)
                except Exception:
                    log.warning("Cancel stuck TP2 failed %s", symbol, exc_info=True)
            close_order = LimitOrder(exit_side, tp2_qty, tp2_price)
            close_trade = self._place(state["contract"], close_order)
            if tp1_done and not state.get("tp1_done"):
                state["tp1_done"] = True
                self._record_journal_exit(
                    symbol, "TP1", state.get("tp1_price"), int(state.get("tp1_qty") or 0), when,
                    exec_id=self._trade_exec_id(state.get("tp1_trade")),
                )
            state["tp2_done"] = True
            state["tp2_trade"] = close_trade
            self._record_journal_exit(
                symbol, "TP2", tp2_price, tp2_qty, when,
                exec_id=self._trade_exec_id(close_trade))
            remaining = max(1, held - tp2_qty)
            actions.append(
                f"TP2 missed {symbol}: price {price:g} past TP2 {tp2_price:g} with x{held} open; "
                f"market-closed TP2 leg x{tp2_qty} and arming runner trail"
            )
            actions.extend(self._activate_trailing(symbol, state, remaining))
            actions.extend(self._maybe_tighten_runner(symbol, state, price))
            return actions
        # Restore any missing protective legs for the open position.
        tp1_price = float(state.get("tp1_price") or 0)
        if (
            not tp1_done
            and int(state.get("tp1_qty") or 0) > 0
            and tp1_price > 0
            and not self._trade_working(state.get("tp1_trade"))
        ):
            trade = self._place(state["contract"], LimitOrder(exit_side, int(state["tp1_qty"]), tp1_price))
            state["tp1_trade"] = trade
            actions.append(f"restored TP1 order {symbol} x{state['tp1_qty']} @ {tp1_price:g}")
        if (
            not tp2_done
            and tp2_qty > 0
            and tp2_price > 0
            and not self._trade_working(state.get("tp2_trade"))
        ):
            trade = self._place(state["contract"], LimitOrder(exit_side, tp2_qty, tp2_price))
            state["tp2_trade"] = trade
            actions.append(f"restored TP2 order {symbol} x{tp2_qty} @ {tp2_price:g}")
        if not state.get("trailing_active") and not self._trade_working(state.get("stop_trade")):
            stop_price = float(state.get("stop_price_initial") or state.get("stop_price") or 0)
            if stop_price > 0:
                stop_order = StopOrder(exit_side, held, stop_price)
                state["stop_trade"] = self._place(state["contract"], stop_order)
                state["stop_order"] = stop_order
                actions.append(f"restored STOP order {symbol} x{held} @ {stop_price:g}")
        elif not state.get("trailing_active") and self._trade_working(state.get("stop_trade")):
            # Working stop sized for a stale held quantity (entry still
            # filling 1 -> 3, or a TP just filled): resize it to what
            # IBKR actually holds right now.
            current = int(getattr(state.get("stop_order"), "totalQuantity", 0) or 0)
            if current != held:
                self._resize_fixed_stop(symbol, state, held)
                actions.append(f"stop qty -> {held} {symbol} (matched to live IBKR position)")
        elif state.get("trailing_active") and not self._trade_working(state.get("trailing_trade")):
            if tp1_done and tp2_done:
                state["tp1_done"] = True
                state["tp2_done"] = True
                state["trailing_active"] = False
                state["trailing_order"] = None
                actions.extend(self._activate_trailing(symbol, state, held))
            else:
                stop_price = float(state.get("stop_price_initial") or state.get("stop_price") or 0)
                if stop_price > 0:
                    stop_order = StopOrder(exit_side, held, stop_price)
                    state["stop_trade"] = self._place(state["contract"], stop_order)
                    state["stop_order"] = stop_order
                    actions.append(f"restored STOP order {symbol} x{held} @ {stop_price:g}")
        if state.get("trailing_active"):
            actions.extend(self._maybe_tighten_runner(symbol, state, price))
        if recovered_now and not actions:
            actions.append(f"recovered open position {symbol} x{qty:g}; protective orders intact")
        return actions

    def _cancel_stale_entry_limits(self, detail=None, working=None) -> list[str]:
        """Cancel leftover working entry LIMITs on flat symbols.

        Entries have been MARKET orders since this switch, but limits
        placed by the previous code (e.g. resting SELLs on MESH7/MNQH7)
        can still be working at IBKR after a restart, with no position
        behind them. Left alone they fill later at stale prices and
        (via the flat-before-entry lock) block every fresh entry.
        Runs during startup/per-cycle reconciliation (via
        _reconcile_open_positions, every process cycle): for each
        tradable symbol with NO live position, cancel working LMT
        orders carrying our ORDER_REF that are not legs of an active
        in-memory bracket. TP/stop exits on an OPEN position are never
        touched, and neither are orders without our ref (manual/TWS).
        Best-effort per order: one failed cancel never blocks the rest.
        """
        if not self._is_connected():
            return []
        assert self.ib is not None
        if detail is None:
            try:
                detail = self._live_position_detail()
            except Exception:
                log.warning("Stale entry-limit cleanup: positions unreadable", exc_info=True)
                return []
        if working is None:
            working = self._working_trades_by_symbol()
        actions: list[str] = []
        for symbol in TRADE_SYMBOLS:
            if symbol in detail:
                continue  # position open: working LMTs are TP exits, keep them
            state = self._scaled_positions.get(symbol) or {}
            protected: set = set()
            for key in ("parent_trade", "tp1_trade", "tp2_trade", "stop_trade", "trailing_trade"):
                leg = state.get(key)
                if leg is not None:
                    protected.add(id(getattr(leg, "order", None)))
                    order_id = getattr(getattr(leg, "order", None), "orderId", None)
                    if order_id:
                        protected.add(order_id)
            for trade in working.get(symbol) or []:
                order = getattr(trade, "order", None)
                if order is None:
                    continue
                if str(getattr(order, "orderType", "") or "").upper() != "LMT":
                    continue  # entries are MARKET now; STP/TRAIL are exits
                if getattr(order, "orderRef", None) != ORDER_REF:
                    continue  # not ours (manual/TWS): never cancel blindly
                if id(order) in protected or getattr(order, "orderId", None) in protected:
                    continue  # leg of an active in-memory bracket
                try:
                    self.ib.cancelOrder(order)
                except Exception:
                    log.warning("Cancel stale entry limit failed for %s", symbol, exc_info=True)
                    continue
                actions.append(
                    f"cancelled stale entry limit {symbol} {getattr(order, 'action', '')} "
                    f"x{getattr(order, 'totalQuantity', '')} @ {getattr(order, 'lmtPrice', '')} "
                    "(no open position)"
                )
        return actions

    def _reconcile_open_positions(self, now=None, price_hints=None) -> list[str]:
        """Reconcile live IBKR positions against openTrades() every cycle.

        Runs on startup/reconnect (first cycle after connect) and on
        every scan cycle via _manage_scaled_exits: cancels stale working
        entry LIMITs on flat symbols, rebuilds lost bracket
        state, restores missing TP1/TP2/STOP children, market-closes a
        TP2 leg price has already crossed, and steps the runner trail
        down past +0.40%. Best-effort per symbol: one bad symbol never
        blocks exit management for the others.
        """
        if not self._is_connected():
            return []
        when = self._as_wall(now)
        try:
            detail = self._live_position_detail()
        except Exception:
            log.warning("Open-position reconciliation failed", exc_info=True)
            return []
        working = self._working_trades_by_symbol()
        actions: list[str] = []
        # Startup/leftover cleanup first: stale working entry LIMITs on
        # flat symbols (pre-market-entry code) must not fill later or
        # block fresh entries via the flat-before-entry lock.
        try:
            actions.extend(self._cancel_stale_entry_limits(detail, working))
        except Exception:
            log.warning("Stale entry-limit cleanup failed", exc_info=True)
        for symbol, (qty, entry_quote, contract) in detail.items():
            try:
                actions.extend(
                    self._reconcile_symbol(symbol, qty, entry_quote, contract, working.get(symbol) or [], when, price_hints)
                )
            except Exception:
                log.warning("Reconcile failed for %s", symbol, exc_info=True)
        # Exits that filled while the scanner was down never reach a
        # live exit manager; journal them from IBKR executions so the
        # trade closes and cooldown/2-strike/review see the result.
        try:
            actions.extend(self._reconcile_journal_exits(when, detail=detail))
        except Exception:
            log.warning("Journal-exit reconciliation failed", exc_info=True)
        return actions

    def _manage_scaled_exits(self, now: datetime | None = None, price_hints: dict | None = None) -> list[str]:
        """Strict 3-leg exits: fixed stop until BOTH TP1 and TP2 fill, then trail.

        Legs (qty 3): TP1 x1, TP2 x1, runner x1. The initial fixed stop
        protects all remaining contracts and is only resized down as each
        TP fills. NO trailing (or breakeven) stop exists on entry or after
        TP1 alone. Only after both TP1 and TP2 have filled with a runner
        still open is the fixed stop cancelled and a TRAIL placed on the
        runner. With order_qty < 3 there is no runner, so no trail ever.

        Every call first reconciles live IBKR positions against
        openTrades() (restart recovery / orphaned TP2 / missing runner
        trail), then manages the in-memory brackets as before.
        """
        if not self._is_connected():
            return []
        when = self._as_wall(now)
        actions: list[str] = []
        actions.extend(self._reconcile_open_positions(when, price_hints=price_hints))
        for symbol, state in list(self._scaled_positions.items()):
            if self._scaled_positions.get(symbol) is not state:
                continue  # watchdog/reconcile already closed this bracket
            # Clean up finished brackets.
            try:
                held_qty = self._positions().get(symbol, 0.0)
            except Exception:
                held_qty = None
            # Hard initial-stop watchdog backstop (reconcile above is the
            # primary path): fresh hint/quote only, never a stale price.
            if held_qty:
                backstop_price = (price_hints or {}).get(symbol) or (
                    getattr(self, "_price_hints", None) or {}
                ).get(symbol)
                if not backstop_price:
                    backstop_price = self._live_price(state.get("contract"))
                watchdog = self._watchdog_flatten_if_breached(
                    symbol, state, held_qty, backstop_price, when
                )
                if watchdog:
                    actions.extend(watchdog)
                    continue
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
                    self._record_journal_exit(symbol, "RUNNER", runner_price, runner_qty, when,
                                          exec_id=self._trade_exec_id(state.get("trailing_trade")))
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
                    self._record_journal_exit(symbol, "STOP", stop_price, remaining, when,
                                          exec_id=self._trade_exec_id(state.get("stop_trade")))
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
                    symbol, "TP1", state.get("tp1_price"), int(state.get("tp1_qty") or 0), when,
                    exec_id=self._trade_exec_id(state.get("tp1_trade")),
                )
                actions.append(f"TP1 filled {symbol}")
            if tp2_new:
                state["tp2_done"] = True
                self._record_journal_exit(
                    symbol, "TP2", state.get("tp2_price"), int(state.get("tp2_qty") or 0), when,
                    exec_id=self._trade_exec_id(state.get("tp2_trade")),
                )
                actions.append(f"TP2 filled {symbol}")
            if tp1_new or tp2_new:
                total_qty = int(state.get("quantity") or 0)
                remaining = stop_quantity_after_fills(
                    total_qty, bool(state["tp1_done"]), bool(state["tp2_done"])
                )
                # The working STP must ALWAYS match abs(live IBKR qty)
                # (3 -> 2 after TP1), even if local done-flags lag.
                live_remaining = int(round(abs(float(held_qty)))) if held_qty else None
                if live_remaining is not None:
                    remaining = live_remaining
                # Trail only when flags AND live qty agree a runner is
                # left: a stale tp2_done flag with 2 live contracts must
                # resize the fixed stop to 2, never arm a trail.
                runner_qty_live = int(state.get("runner_qty") or 0)
                trailing_ok = trailing_allowed(
                    total_qty, bool(state["tp1_done"]), bool(state["tp2_done"])
                ) and (
                    live_remaining is None
                    or runner_qty_live <= 0
                    or live_remaining <= runner_qty_live
                )
                if trailing_ok:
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
                hint = (price_hints or {}).get(symbol) or state.get("last_price")
                if hint is not None:
                    state["last_price"] = float(hint)
                    state["best_price"] = (
                        max(state["best_price"], float(hint))
                        if state["side"] == "BUY"
                        else min(state["best_price"], float(hint))
                    )
                    # Past +0.40% unrealized profit the runner trail steps
                    # down 0.12% -> 0.06% (once); the ratchet then uses the
                    # tighter distance.
                    actions.extend(self._maybe_tighten_runner(symbol, state, float(hint)))
                    trail = trailing_amount(
                        state["entry_price"],
                        float(state.get("trail_pct_effective") or self._trail_pct_for(state)),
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
        base_trail_pct = float(
            self._trail_pct_for(state)
        )
        if base_trail_pct <= 0:
            # TRAIL_PCT=0 disables the runner trail: resize the fixed
            # stop to the runner and leave it there (never cancel it
            # for a zero-distance trail).
            self._resize_fixed_stop(symbol, state, remaining)
            return [
                f"TP1+TP2 filled {symbol}: trail disabled (TRAIL_PCT=0), "
                f"fixed stop held x{remaining}"
            ]
        # If the runner is already past +0.40% when the trail arms (e.g.
        # TP2 was market-closed after blowing through it), arm directly
        # at the tightened 0.06% distance.
        seen_price = state.get("last_price") or state.get("best_price")
        trail_pct = (
            effective_runner_trail_pct(entry, float(seen_price), str(state.get("side") or ""), base_trail_pct)
            if seen_price
            else base_trail_pct
        )
        if trail_pct < base_trail_pct:
            state["runner_trail_tightened"] = True
        state["trail_pct_effective"] = trail_pct
        trail = trailing_amount(entry, trail_pct, tick)
        if (
            state.get("trailing_active")
            and state.get("trailing_order") is not None
            and self._trade_working(state.get("trailing_trade"))
        ):
            state["trailing_order"].totalQuantity = remaining
            state["trailing_qty"] = remaining
            try:
                state["trailing_trade"] = self.ib.placeOrder(
                    self._qualified_contract(state["contract"]), state["trailing_order"]
                )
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
            trail_trade = self.ib.placeOrder(
                self._qualified_contract(state["contract"]), trail_order
            )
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
        try:
            held = list(self._positions())
        except Exception:
            held = []
        # Discord once per daily-loss episode. Per-alert
        # SKIP_DAILY_LOSS_LIMIT denials stay in the local log only;
        # _trip itself re-fires each cycle while breached, so the
        # notified flag (cleared on the next ET day) gates repeats.
        if not getattr(self, "_halt_discord_notified", False):
            self._halt_discord_notified = True
            detail = (
                f"Daily loss limit triggered: {reason}. "
                "Trading halted for the session; open positions flattened."
            )
            if held:
                detail += f" Flattened: {', '.join(str(s) for s in held)}."
            self._notify_safety_halt(detail)
        self._cancel_our_orders()
        self._flatten_positions(datetime.now(ET))
        if held:
            try:
                for line in self._post_flatten_sync(held):
                    log.error("%s", line)
            except Exception:
                log.warning("Post-flatten sync failed after kill switch", exc_info=True)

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
        flatten_trade = self.ib.placeOrder(contract, order)
        log.error(
            "Flatten %s %s %s localSymbol=%s @ %s",
            side, abs(int(quantity)), symbol, contract_label(contract), limit,
        )
        self.ib.sleep(0.5)  # let the fill land so its exec ID journals
        self._record_journal_exit(
            symbol, "FLATTEN", float(limit), abs(int(quantity)), now,
            exec_id=self._trade_exec_id(flatten_trade))
        self._finish_journal_trade(symbol, now)

    def _reference_price(self, symbol: str, quantity: float) -> float:
        assert self.ib is not None
        for position in self.ib.positions():
            if display_name(position.contract.symbol) == symbol and position.avgCost:
                return quote_from_cost(position.avgCost, position.contract.multiplier)
        return 0.0
