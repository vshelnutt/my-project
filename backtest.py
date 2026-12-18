"""Historical replay backtester and parameter optimizer.

Replays completed RTH bars through the live signal, guard, and bracket
functions (``signals.evaluate_frame``, ``master_entry``, ``trader``
guardrails / basket ranking / ``scaled_bracket_prices`` / ``futures_pnl``).
Nothing here submits an order or opens the paper-trading socket.

Zero lookahead: at decision time ``t`` every 1m/3m/5m frame contains only
bars whose close is ``<= t``. Higher-timeframe buckets are resampled with
``data_fetcher.resample_ohlc`` from those completed 1m bars, then any
still-forming 3m/5m bucket is dropped. A later bar is not visible to RSI,
EMA, ATR, MACD, or the trendline read.

Fill model (same for every ablation arm):
- A signal at a completed bar fills on the next 1m open, slipped against
  the trade by ``--slippage-ticks`` (default 1). Market-order exits (stop,
  runner trail, session flatten) take the same adverse slippage. Passive
  TP1/TP2 limits fill at the limit price.
- If that bar's range touches the stop and a target, the stop fills the
  whole remainder. The runner trail is not allowed to exit on the same bar
  it arms.
- Commission defaults to $0.62 per contract per side (IBKR micro all-in).
  Gross price P&L is always ``trader.futures_pnl``.
- Still-open positions flatten at the last replayed bar of each Chicago
  session (15:15 CT, or earlier when that day's bars end).

Both arms keep the live 9-EMA extension guard (``master_entry.extension_reason``)
and the asymmetric exit cooldown (``trader.cooldown_seconds_for_exit``).
``--compare-guards`` turns only the four new guards off in the baseline
(opening blackout, 2-strike lockout, 5m EMA slope, basket cap) and sets
``MAX_CONCURRENT_SAME_SIDE`` to 3 there. The protected arm enables all four
with the cap at 1.

Data stays on disk. ``auto`` reads ``backtest_bars_cache.json`` (real
24-hour Globex + RTH 1m bars, ``useRTH=False``) when present, else
``intraday_bars.json``, and never calls yfinance or the IBKR gateway.
When the loaded cache has fewer replay sessions than
``--synthetic-days`` (default: ``--days``), the gap is filled with
deterministic 1m bars. ``--source ibkr`` fetches fresh 24-hour bars on
the read-only clientId 99 and saves them to
``backtest_bars_cache.json``; ``--source yfinance`` and ``--source ibkr``
stay inert unless ``BACKTEST_ALLOW_NETWORK=1`` or ``--fetch-ibkr`` is
passed. The replay clock itself only decides in the RTH window, but
indicators warm up on the full overnight Globex history before the open,
exactly like the live bot.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from config import (
    CME_EXCHANGE,
    FUTURE_TICK,
    IB_EOD_CLIENT_ID,
    MAX_OPEN_POSITIONS_PER_SYMBOL,
    MAX_SIGNAL_AGE_SECONDS,
    ORDER_COOLDOWN_SECONDS,
    REQUIRED_ORDER_QTY,
    SYMBOLS,
    TIMEFRAMES,
    TRADE_SYMBOLS,
)
from data_fetcher import resample_ohlc
from macd_curl import alerts_from_directions, macd_snapshot
from master_entry import MasterBook, advance_book, entry_views
from settings_store import coerce_settings, load_settings
from signals import _alert, evaluate_frame, ttf_directions
from trader import (
    CT,
    breakeven_price,
    classify_exit,
    cooldown_until,
    directional_strike_state,
    dollars_from_percent,
    dynamic_tp2_price,
    effective_runner_trail_pct,
    futures_pnl,
    guardrail_decision,
    in_entry_window,
    initial_stop_breached,
    intent_from_alert,
    loss_limit_breached,
    next_trailing_stop,
    open_blackout_reason,
    order_qty_ok,
    round_tick,
    scaled_bracket_prices,
    select_basket_candidates,
    split_take_profit_quantities,
    stop_quantity_after_fills,
    strike_lockout_reason,
    trailing_allowed,
    trailing_amount,
    trend_slope_reason,
)
from trendline_bounce import evaluate_symbol

ROOT = Path(__file__).resolve().parent
ET = ZoneInfo("America/New_York")

# IBKR micro-futures all-in (commission + exchange + regulatory) per side.
# Dec 16 audit: FIFO gross +172.50 vs IBKR realized +161.52 on the day's
# contracts, about $0.62 per contract per side. Override with --commission.
DEFAULT_COMMISSION_PER_CONTRACT = 0.62
DEFAULT_SLIPPAGE_TICKS = 1

# Real 24-hour bar cache: one file holding every fetched Globex + RTH
# 1-minute session (useRTH=False), so offline replays warm Wilder RSI,
# 9-EMA, and the 5m 20-EMA/ATR exactly like the live scanner. Written
# only by an explicit IBKR fetch (--fetch-ibkr / BACKTEST_ALLOW_NETWORK=1);
# default --compare-guards / --optimize runs just read it.
BACKTEST_BARS_CACHE_PATH = ROOT / "backtest_bars_cache.json"
IBKR_BAR_SIZE = "1 min"
# IBKR serves "7 D" of 1-minute bars per request but times out on "30 D"
# (probed live 2026-12-18 on clientId 99: "7 D" returned 8,808 MES bars),
# so a long fetch tiles 7-day chunks anchored 7 calendar days apart and
# merges by bar time; overlaps deduplicate, gaps cannot form.
IBKR_CHUNK_DAYS = 7

# Replay clock: decisions from the blackout open through the last RTH minute
# we still manage exits on. Entries themselves still have to pass the live
# RTH window (08:45-14:55 CT by default).
REPLAY_START_MIN = 8 * 60 + 30
REPLAY_END_MIN = 15 * 60 + 15

# Trailing 1m warmup kept for indicator reads during replay. The live
# scanner subscribes to "2 D" of 1-minute bars (~2,760 bars); 1,500 bars
# (~25 hours) is shorter but far past every indicator's convergence
# horizon (EMA50, Wilder RSI/ATR, Heikin-Ashi all decay to zero seed
# influence well within it), and clock-aligned resampling keeps 3m/5m
# buckets unchanged. It keeps a 30-day replay tractable: the live
# indicator loops are O(window) per replayed minute.
REPLAY_WARMUP_1M_BARS = 1500

GUARD_TOKENS = (
    "SKIP_OPEN_BLACKOUT",
    "SKIP_EMA_SLOPE",
    "SKIP_2STRIKE_LOCKOUT",
    "SKIP_BASKET_RANK",
)

SLOPE_GRID = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40)
BLACKOUT_END_GRID = ("08:45", "08:50", "09:00", "09:15")
SAME_SIDE_GRID = (1, 2)


@dataclass(frozen=True)
class GuardMode:
    """Which of the four new guards are armed for one simulation pass."""

    name: str
    blackout: bool
    strike_lockout: bool
    ema_slope: bool
    max_same_side: int
    blackout_start: str = "08:30"
    blackout_end: str = "08:50"
    slope_multiplier: float = 0.20


@dataclass
class Bar:
    open: float
    high: float
    low: float
    close: float


@dataclass
class Step:
    """One completed minute, visible to every symbol that printed it."""

    time: datetime
    bars: dict[str, Bar]
    alerts: list[dict]
    rows: list[dict]
    trend5: dict[str, dict]
    ema50: dict[str, float]


@dataclass
class RunResult:
    label: str
    trades: list[dict]
    net_pnl: float
    win_rate: float
    max_drawdown: float
    profit_factor: float
    worst_day_loss: float
    blocks: dict[str, int]
    risk_adjusted: float
    mode: GuardMode | None = None


@dataclass
class _Position:
    symbol: str
    side: str
    direction: str
    entry_price: float
    entry_time: datetime
    qty: int
    tp1: float
    tp2: float
    stop: float
    initial_stop: float
    tick: float
    tp1_qty: int
    tp2_qty: int
    runner_qty: int
    stop_pct: float
    trail_pct: float
    tp1_done: bool = False
    tp2_done: bool = False
    trailing: bool = False
    trail_stop: float = 0.0
    best_price: float = 0.0
    tightened: bool = False
    realized: float = 0.0
    legs: list[dict] = field(default_factory=list)
    closed: bool = False

    def open_qty(self) -> int:
        if self.closed:
            return 0
        if self.trailing:
            return int(self.runner_qty)
        return int(stop_quantity_after_fills(self.qty, self.tp1_done, self.tp2_done))


@dataclass
class _Pending:
    symbol: str
    side: str
    direction: str
    reference: float
    signal_time: datetime
    ema50: float | None


class _ReplayBook(MasterBook):
    """Master-entry latch that never touches the live ``entry_state.json``."""

    def save(self) -> None:
        return None


def _as_utc(moment) -> pd.Timestamp:
    stamp = pd.Timestamp(moment)
    if stamp.tzinfo is None:
        return stamp.tz_localize("UTC")
    return stamp.tz_convert("UTC")


def _to_ct(moment) -> datetime:
    stamp = _as_utc(moment).tz_convert(CT)
    return stamp.to_pydatetime()


def _minute_of(moment: datetime) -> int:
    current = moment.astimezone(CT) if moment.tzinfo else moment.replace(tzinfo=CT)
    return current.hour * 60 + current.minute


def slip_price(order_side: str, price: float, tick: float, ticks: int) -> float:
    """Adverse slippage: a BUY pays up, a SELL receives less, in ticks."""
    bumped = float(ticks) * float(tick)
    if str(order_side).upper() in ("BUY", "LONG"):
        return round_tick(float(price) + bumped, tick)
    return round_tick(float(price) - bumped, tick)


def commission_cost(qty: float, per_contract: float) -> float:
    return abs(float(qty)) * float(per_contract)


def net_leg_pnl(
    symbol: str,
    entry_side: str,
    entry_price: float,
    exit_price: float,
    qty: float,
    per_contract: float,
) -> float:
    """Gross ``futures_pnl`` minus exit-side commission for this leg.

    Entry commission is booked once, when the position opens.
    """
    gross = futures_pnl(symbol, entry_side, entry_price, exit_price, qty)
    return gross - commission_cost(qty, per_contract)


def completed_frame(frame: pd.DataFrame | None, as_of, minutes: int) -> pd.DataFrame | None:
    """Rows whose bar close is ``<= as_of``. ``date`` is the bar open."""
    if frame is None or getattr(frame, "empty", True):
        return None
    if "date" not in frame.columns:
        return None
    as_of_utc = _as_utc(as_of)
    dates = pd.to_datetime(frame["date"], utc=True)
    keep = dates + pd.Timedelta(minutes=int(minutes)) <= as_of_utc
    sliced = frame.loc[keep].reset_index(drop=True)
    if sliced.empty:
        return None
    return sliced


def frames_as_of(frame_1m: pd.DataFrame | None, as_of) -> dict[int, pd.DataFrame | None]:
    """1m/3m/5m frames visible at ``as_of``, completed bars only.

    3m and 5m are ``resample_ohlc`` of the completed 1m slice, then any
    bucket that has not closed yet is removed so a partial higher-timeframe
    bar cannot reach RSI or the 5m EMA slope.
    """
    one = completed_frame(frame_1m, as_of, 1)
    frames: dict[int, pd.DataFrame | None] = {1: one, 3: None, 5: None}
    if one is None:
        return frames
    for minutes in (3, 5):
        frames[minutes] = completed_frame(resample_ohlc(one, minutes), as_of, minutes)
    return frames


def anchor_bracket(
    symbol: str,
    side: str,
    reference: float,
    fill: float,
    ema50: float | None,
    stop_pct: float,
    target_pct: float,
) -> dict | None:
    """Fill-anchored TP1/TP2/STOP using the live bracket helpers.

    Dollar distances are computed from the signal reference (as
    ``PaperTrader._consider`` does with ``entry_offset=0``), then shifted
    onto the actual fill the way ``_submit_bracket`` shifts them. TP2 is
    then replaced by ``dynamic_tp2_price`` when a 1m 50-EMA is available.
    """
    root = SYMBOLS.get(symbol, symbol)
    tick = float(FUTURE_TICK.get(root, 0.01))
    prices = scaled_bracket_prices(
        side,
        float(reference),
        stop_dollars=dollars_from_percent(float(reference), stop_pct),
        target_dollars=dollars_from_percent(float(reference), target_pct),
        entry_offset=0,
        tick=tick,
    )
    if prices is None:
        return None
    limit, tp1, tp2, stop = prices
    shift = float(fill) - float(limit)
    if abs(shift) > 1e-9:
        tp1 = round_tick(float(tp1) + shift, tick)
        tp2 = round_tick(float(tp2) + shift, tick)
        stop = round_tick(float(stop) + shift, tick)
    if ema50:
        dynamic = dynamic_tp2_price(
            side,
            float(fill),
            float(ema50),
            float(stop_pct),
            tick,
            fallback=float(tp2),
            tp1_price=float(tp1),
        )
        if dynamic:
            tp2 = float(dynamic)
    is_buy = side == "BUY"
    geometry_ok = stop > 0 and (
        stop < fill < tp1 <= tp2 if is_buy else tp2 <= tp1 < fill < stop
    )
    if not geometry_ok:
        return None
    tp1_qty, tp2_qty, runner_qty = split_take_profit_quantities(int(REQUIRED_ORDER_QTY))
    return {
        "tick": tick,
        "tp1": float(tp1),
        "tp2": float(tp2),
        "stop": float(stop),
        "tp1_qty": tp1_qty,
        "tp2_qty": tp2_qty,
        "runner_qty": runner_qty,
    }


def decide_entry(
    alert: dict,
    now: datetime,
    *,
    guards: GuardMode,
    settings: dict,
    position_qty: float,
    pending_entries: int,
    concurrent_positions: int,
    daily_pnl: float | None,
    halted: bool,
    last_order_at: float | None,
    now_epoch: float,
    exit_cooldown_active: bool,
    exit_cooldown_kind: str | None,
    closed_trades: list,
    trend_metrics: dict | None,
    flat_block_reason: str | None,
) -> tuple[bool, str]:
    """Live ``guardrail_decision`` with the four guards switched by ``guards``.

    Disabled guards pass ``None`` for their reason, so the baseline cannot
    emit ``SKIP_OPEN_BLACKOUT`` / ``SKIP_2STRIKE_LOCKOUT`` / ``SKIP_EMA_SLOPE``.
    The reason strings for armed guards are the live helpers' strings.
    """
    parsed = intent_from_alert(alert)
    if parsed is None:
        return False, "symbol is not tradable"
    symbol, side = parsed
    direction = "LONG" if side == "BUY" else "SHORT"
    reference = alert.get("reference_price")
    blackout = None
    if guards.blackout:
        blackout = open_blackout_reason(now, guards.blackout_start, guards.blackout_end)
    strike = None
    if guards.strike_lockout:
        strike = strike_lockout_reason(
            directional_strike_state(closed_trades, now=now), direction
        )
    slope = None
    if guards.ema_slope and reference is not None:
        slope = trend_slope_reason(
            direction, float(reference), trend_metrics, guards.slope_multiplier
        )
    return guardrail_decision(
        symbol=symbol,
        side=side,
        quantity=int(settings["MAX_SHARES_PER_TRADE"]),
        max_shares=int(settings["MAX_SHARES_PER_TRADE"]),
        position_qty=float(position_qty),
        pending_entries=int(pending_entries),
        max_positions=MAX_OPEN_POSITIONS_PER_SYMBOL,
        last_order_at=last_order_at,
        now=float(now_epoch),
        cooldown_seconds=ORDER_COOLDOWN_SECONDS,
        daily_pnl=daily_pnl,
        max_daily_loss=float(settings["MAX_DAILY_LOSS"]),
        halted=halted,
        fresh=True,
        score=alert.get("score"),
        max_concurrent_positions=int(settings["MAX_CONCURRENT_POSITIONS"]),
        concurrent_positions=int(concurrent_positions),
        rth_open=in_entry_window(now, settings.get("RTH_START_CT"), settings.get("RTH_END_CT")),
        exit_cooldown_active=exit_cooldown_active,
        exit_cooldown_kind=exit_cooldown_kind,
        flat_block_reason=flat_block_reason,
        open_blackout_reason=blackout,
        strike_lockout_reason=strike,
        ema_slope_reason=slope,
    )


def qualifying_alerts(scan_alerts: list[dict], views: dict) -> list[dict]:
    """TTF alerts the live ``main._trade_alerts`` path would hand to the trader.

    Score >= 2, direction still latched, and the 9-EMA extension guard not
    blocking. Divergence rows stay scoring flags; they are not orders.
    """
    ready: list[dict] = []
    for alert in scan_alerts:
        if "DIVERGENCE" in str(alert.get("type") or ""):
            continue
        view = (views or {}).get(alert.get("symbol") or "")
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
        ready.append(enriched)
    return ready


def scan_at(frames_by_symbol: dict, now, settings: dict) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """``signals.scan`` + MACD curl + trendline bounce on frames already sliced at ``now``."""
    oversold = float(settings["RSI_OVERSOLD"])
    overbought = float(settings["RSI_OVERBOUGHT"])
    data: dict[str, dict] = {symbol: {} for symbol in SYMBOLS}
    held = {symbol: (frames_by_symbol.get(symbol) or {}) for symbol in SYMBOLS}
    for symbol in SYMBOLS:
        for minutes in TIMEFRAMES:
            data[symbol][minutes] = evaluate_frame(held[symbol].get(minutes), minutes, now=now)

    alerts: list[dict] = []
    rows: list[dict] = []
    macd_alerts: list[dict] = []
    trend_alerts: list[dict] = []
    for symbol in SYMBOLS:
        readings = data[symbol]
        directions = ttf_directions(readings, oversold, overbought)
        labels: list[str] = []
        if symbol in TRADE_SYMBOLS and "LONG" in directions:
            labels.append("TTF OVERSOLD")
            alerts.append(
                _alert(symbol, "TTF OVERSOLD", "1/3/5", "HA-RSI oversold on 1m, 3m, and 5m", "LONG", data, 1)
            )
            for minutes in TIMEFRAMES:
                reading = readings[minutes]
                if reading and reading["divergence"] == "BULLISH":
                    labels.append(f"BULLISH {minutes}m")
                    alerts.append(
                        _alert(
                            symbol,
                            "BULLISH DIVERGENCE",
                            minutes,
                            "TTF oversold + bullish divergence on ha_close",
                            "LONG",
                            data,
                            minutes,
                        )
                    )
        if symbol in TRADE_SYMBOLS and "SHORT" in directions:
            labels.append("TTF OVERBOUGHT")
            alerts.append(
                _alert(
                    symbol, "TTF OVERBOUGHT", "1/3/5", "HA-RSI overbought on 1m, 3m, and 5m", "SHORT", data, 1
                )
            )
            for minutes in TIMEFRAMES:
                reading = readings[minutes]
                if reading and reading["divergence"] == "BEARISH":
                    labels.append(f"BEARISH {minutes}m")
                    alerts.append(
                        _alert(
                            symbol,
                            "BEARISH DIVERGENCE",
                            minutes,
                            "TTF overbought + bearish divergence on ha_close",
                            "SHORT",
                            data,
                            minutes,
                        )
                    )
        one = readings.get(1)
        five = readings.get(5)
        rows.append(
            {
                "symbol": symbol,
                "rsi": {minutes: None if readings[minutes] is None else readings[minutes]["rsi"] for minutes in TIMEFRAMES},
                "bar": {minutes: None if readings[minutes] is None else readings[minutes]["bar"] for minutes in TIMEFRAMES},
                "close": {minutes: None if readings[minutes] is None else readings[minutes]["close"] for minutes in TIMEFRAMES},
                "ema9": {minutes: None if readings[minutes] is None else readings[minutes].get("ema9") for minutes in TIMEFRAMES},
                "ema50": {minutes: None if readings[minutes] is None else readings[minutes].get("ema50") for minutes in TIMEFRAMES},
                "ema50_1m": None if one is None else one.get("ema50"),
                "ema20_5m": None if five is None else five.get("ema20_5m"),
                "ema20_slope_5m": None if five is None else five.get("ema20_slope_5m"),
                "atr14_5m": None if five is None else five.get("atr14_5m"),
                "avg_range": {minutes: None if readings[minutes] is None else readings[minutes].get("avg_range") for minutes in TIMEFRAMES},
                "trigger_range": {minutes: None if readings[minutes] is None else readings[minutes].get("trigger_range") for minutes in TIMEFRAMES},
                "trigger_move": {minutes: None if readings[minutes] is None else readings[minutes].get("trigger_move") for minutes in TIMEFRAMES},
                "bars": {minutes: 0 if readings[minutes] is None else readings[minutes]["bars"] for minutes in TIMEFRAMES},
                "signal": ", ".join(labels),
            }
        )
        if symbol in TRADE_SYMBOLS and directions:
            snapshots = {
                minutes: macd_snapshot(held[symbol].get(minutes), minutes, now=now) for minutes in TIMEFRAMES
            }
            macd_alerts.extend(alerts_from_directions(symbol, directions, snapshots))
            try:
                _view, found = evaluate_symbol(
                    symbol,
                    held[symbol].get(1),
                    held[symbol].get(3),
                    held[symbol].get(5),
                    oversold,
                    overbought,
                    pd.Timestamp(now),
                )
            except Exception:
                found = []
            trend_alerts.extend(found or [])
    return rows, alerts, macd_alerts, trend_alerts


def _frame_from_rows(rows: list[dict]) -> pd.DataFrame | None:
    if not rows:
        return None
    frame = pd.DataFrame(
        {
            "date": [row["time"] for row in rows],
            "open": [float(row["open"]) for row in rows],
            "high": [float(row["high"]) for row in rows],
            "low": [float(row["low"]) for row in rows],
            "close": [float(row["close"]) for row in rows],
        }
    )
    frame["date"] = pd.to_datetime(frame["date"], utc=True).dt.floor("min")
    frame = frame.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    if frame.empty:
        return None
    return frame


def _closing_bar(frame: pd.DataFrame | None, as_of) -> Bar | None:
    """The 1m bar that closes exactly at ``as_of``, if that minute printed."""
    if frame is None or frame.empty:
        return None
    last = frame.iloc[-1]
    close_at = _as_utc(last["date"]) + pd.Timedelta(minutes=1)
    if close_at != _as_utc(as_of):
        return None
    return Bar(float(last["open"]), float(last["high"]), float(last["low"]), float(last["close"]))


def _clock(frames: dict[str, pd.DataFrame]) -> list[pd.Timestamp]:
    stamps: set[int] = set()
    for frame in frames.values():
        if frame is None or frame.empty:
            continue
        dates = pd.to_datetime(frame["date"], utc=True)
        closes = dates + pd.Timedelta(minutes=1)
        for stamp in closes:
            ct = stamp.tz_convert(CT)
            minute = ct.hour * 60 + ct.minute
            if REPLAY_START_MIN <= minute <= REPLAY_END_MIN and ct.weekday() < 5:
                stamps.add(int(stamp.value))
    return [pd.Timestamp(value, tz="UTC") for value in sorted(stamps)]


def _frames_as_of_windowed(
    frame_1m: pd.DataFrame | None,
    as_of,
    warmup_bars: int = REPLAY_WARMUP_1M_BARS,
    dates=None,
) -> dict[int, pd.DataFrame | None]:
    """``frames_as_of`` over the trailing ``warmup_bars`` completed 1m bars.

    Frames are sorted and deduplicated upstream, so the completed prefix
    is found by searchsorted instead of masking the whole history at
    every minute. Only bars closing at or before ``as_of`` are visible,
    exactly as in ``frames_as_of``; the window merely caps how much
    converged history the indicators read. ``dates`` may carry the
    frame's pre-parsed UTC open stamps so the replay loop does not
    re-parse the full history every minute.
    """
    if frame_1m is None or getattr(frame_1m, "empty", True):
        return {1: None, 3: None, 5: None}
    if dates is None:
        dates = pd.to_datetime(frame_1m["date"], utc=True)
    cutoff = _as_utc(as_of) - pd.Timedelta(minutes=1)
    end = int(dates.searchsorted(cutoff, side="right"))
    start = max(0, end - int(warmup_bars))
    return frames_as_of(frame_1m.iloc[start:end], as_of)


def build_steps(frames: dict[str, pd.DataFrame], settings: dict) -> list[Step]:
    """Walk the RTH clock once and record qualifying alerts at each close.

    Indicator state does not depend on which guards later accept the trade,
    so one pass feeds every ablation and every optimizer cell. Indicator
    reads use the trailing ``REPLAY_WARMUP_1M_BARS`` window (see
    ``_frames_as_of_windowed``), mirroring the live 2-day subscription.
    """
    active = coerce_settings(settings)
    book = _ReplayBook(path=Path(f"/tmp/backtest-book-{os.getpid()}.json"))
    dates_by_symbol = {
        symbol: (pd.to_datetime(frame["date"], utc=True) if frame is not None and not frame.empty else None)
        for symbol, frame in frames.items()
    }
    steps: list[Step] = []
    clock = _clock(frames)
    last_day = None
    total = len(clock)
    for index, as_of in enumerate(clock):
        ct = _to_ct(as_of)
        if last_day != ct.date():
            last_day = ct.date()
            print(f"replaying {last_day.isoformat()} ({index + 1}/{total} minutes)", flush=True)
        sliced = {
            symbol: _frames_as_of_windowed(frame, as_of, dates=dates_by_symbol.get(symbol))
            for symbol, frame in frames.items()
        }
        rows, alerts, macd_alerts, trend_alerts = scan_at(sliced, as_of, active)
        advance_book(book, rows, alerts, macd_alerts, trend_alerts, active, ct)
        ready = qualifying_alerts(alerts, entry_views(book))
        trend5: dict[str, dict] = {}
        ema50: dict[str, float] = {}
        bars: dict[str, Bar] = {}
        for row in rows:
            symbol = row.get("symbol")
            if not symbol:
                continue
            if row.get("ema20_5m") is not None and row.get("ema20_slope_5m") is not None and row.get("atr14_5m") is not None:
                trend5[symbol] = {
                    "ema20": float(row["ema20_5m"]),
                    "slope": float(row["ema20_slope_5m"]),
                    "atr14": float(row["atr14_5m"]),
                }
            if row.get("ema50_1m") is not None:
                try:
                    ema_value = float(row["ema50_1m"])
                except (TypeError, ValueError):
                    ema_value = float("nan")
                if math.isfinite(ema_value) and ema_value > 0:
                    ema50[symbol] = ema_value
            bar = _closing_bar((sliced.get(symbol) or {}).get(1), as_of)
            if bar is not None:
                bars[symbol] = bar
        steps.append(Step(time=ct, bars=bars, alerts=ready, rows=rows, trend5=trend5, ema50=ema50))
    return steps


def _count_token(blocks: dict[str, int], text: str) -> None:
    for token in GUARD_TOKENS:
        if token in text:
            blocks[token] += 1
            return


def _exit_side(entry_side: str) -> str:
    return "SELL" if entry_side == "BUY" else "BUY"


def _stop_touched(side: str, bar: Bar, stop: float) -> bool:
    if side == "BUY":
        return bar.low <= stop or initial_stop_breached(side, bar.open, stop)
    return bar.high >= stop or initial_stop_breached(side, bar.open, stop)


def _target_touched(side: str, bar: Bar, target: float) -> bool:
    if side == "BUY":
        return bar.high >= target
    return bar.low <= target


def _stop_fill_price(side: str, bar: Bar, stop: float, tick: float, slippage_ticks: int) -> float:
    """Market stop fill: a gap through the stop fills at the open, else at the stop."""
    if side == "BUY":
        raw = bar.open if bar.open <= stop else stop
    else:
        raw = bar.open if bar.open >= stop else stop
    return slip_price(_exit_side(side), raw, tick, slippage_ticks)


def _book_leg(pos: _Position, kind: str, price: float, qty: int, when: datetime, per_contract: float) -> tuple[datetime, float]:
    pnl = net_leg_pnl(pos.symbol, pos.side, pos.entry_price, price, qty, per_contract)
    pos.realized += pnl
    pos.legs.append({"type": kind, "time": when, "price": float(price), "qty": int(qty), "pnl": pnl})
    return when, pnl


def _close_position(pos: _Position, when: datetime, closed: list[dict]) -> dict:
    pos.closed = True
    trade = {
        "symbol": pos.symbol,
        "side": pos.side,
        "direction": pos.direction,
        "status": "CLOSED",
        "entry_price": pos.entry_price,
        "entry_time": pos.entry_time.isoformat(),
        "closed_at": when.isoformat(),
        "quantity": pos.qty,
        "pnl": pos.realized,
        "legs": list(pos.legs),
    }
    closed.append(trade)
    return trade


def _manage_bar(pos: _Position, bar: Bar, when: datetime, per_contract: float, slippage_ticks: int) -> list[tuple[datetime, float]]:
    """Apply one completed bar to an open position. Returns cashflow events."""
    if pos.closed:
        return []
    events: list[tuple[datetime, float]] = []
    if not pos.trailing:
        stop_hit = _stop_touched(pos.side, bar, pos.stop)
        # Stop wins when the same bar also trades through a target: the path
        # inside the bar is unknown, so the adverse fill is taken.
        if stop_hit:
            qty = pos.open_qty()
            if qty > 0:
                price = _stop_fill_price(pos.side, bar, pos.stop, pos.tick, slippage_ticks)
                events.append(_book_leg(pos, "STOP", price, qty, when, per_contract))
            pos.closed = True
            return events
        if not pos.tp1_done and pos.tp1_qty and _target_touched(pos.side, bar, pos.tp1):
            events.append(_book_leg(pos, "TP1", pos.tp1, pos.tp1_qty, when, per_contract))
            pos.tp1_done = True
        if not pos.tp2_done and pos.tp2_qty and _target_touched(pos.side, bar, pos.tp2):
            events.append(_book_leg(pos, "TP2", pos.tp2, pos.tp2_qty, when, per_contract))
            pos.tp2_done = True
        if trailing_allowed(pos.qty, pos.tp1_done, pos.tp2_done) and pos.open_qty() > 0:
            pos.trailing = True
            pos.trail_stop = breakeven_price(pos.entry_price, pos.tick)
            pos.best_price = pos.entry_price
            # Trail exits start on the next bar. Arming on the TP bar only
            # records the breakeven stop the live TRAIL order is born with.
        return events

    if _stop_touched(pos.side, bar, pos.trail_stop):
        qty = pos.open_qty()
        if qty > 0:
            price = _stop_fill_price(pos.side, bar, pos.trail_stop, pos.tick, slippage_ticks)
            events.append(_book_leg(pos, "RUNNER", price, qty, when, per_contract))
        pos.closed = True
        return events

    favorable = bar.high if pos.side == "BUY" else bar.low
    if pos.side == "BUY":
        pos.best_price = max(pos.best_price, favorable)
    else:
        pos.best_price = min(pos.best_price, favorable)
    effective = effective_runner_trail_pct(pos.entry_price, pos.best_price, pos.side, pos.trail_pct)
    if effective < pos.trail_pct:
        pos.tightened = True
    trail = trailing_amount(pos.entry_price, effective, pos.tick)
    pos.trail_stop = next_trailing_stop(pos.side, pos.trail_stop, pos.best_price, trail, pos.tick)
    return events


def _flatten_position(
    pos: _Position, bar: Bar, when: datetime, per_contract: float, slippage_ticks: int
) -> list[tuple[datetime, float]]:
    qty = pos.open_qty()
    if qty <= 0 or pos.closed:
        pos.closed = True
        return []
    price = slip_price(_exit_side(pos.side), bar.close, pos.tick, slippage_ticks)
    event = _book_leg(pos, "FLATTEN", price, qty, when, per_contract)
    pos.closed = True
    return [event]


def _mark(pos: _Position, price: float) -> float:
    qty = pos.open_qty()
    if qty <= 0:
        return 0.0
    return futures_pnl(pos.symbol, pos.side, pos.entry_price, price, qty)


def simulate(
    steps: list[Step],
    settings: dict,
    guards: GuardMode,
    *,
    commission: float = DEFAULT_COMMISSION_PER_CONTRACT,
    slippage_ticks: int = DEFAULT_SLIPPAGE_TICKS,
) -> RunResult:
    """Execute ``steps`` under one guard mode. Pure: no sockets, no files."""
    active = coerce_settings(settings)
    blocks = {token: 0 for token in GUARD_TOKENS}
    positions: dict[str, _Position] = {}
    pending: dict[str, _Pending] = {}
    closed_trades: list[dict] = []
    cashflows: list[tuple[datetime, float]] = []
    last_order: dict[tuple[str, str], float] = {}
    cooldowns: dict[str, tuple[datetime, str]] = {}
    daily_realized = 0.0
    halted = False
    current_day = None

    def _remember(events: list[tuple[datetime, float]]) -> None:
        nonlocal daily_realized
        for moment, cash in events:
            cashflows.append((moment, cash))
            daily_realized += cash

    def _finish(pos: _Position, when: datetime) -> None:
        trade = _close_position(pos, when, closed_trades)
        kind = classify_exit(trade["pnl"])
        cooldowns[pos.symbol] = (
            cooldown_until(
                when,
                trade["pnl"],
                float(active["COOLDOWN_LOSS_MINUTES"]),
                float(active["COOLDOWN_WIN_MINUTES"]),
            ),
            kind,
        )

    for index, step in enumerate(steps):
        day = step.time.astimezone(CT).date()
        if current_day != day:
            current_day = day
            daily_realized = 0.0
            halted = False
            pending.clear()

        expired = [
            symbol
            for symbol, order in pending.items()
            if (step.time - order.signal_time).total_seconds() > MAX_SIGNAL_AGE_SECONDS
        ]
        for symbol in expired:
            pending.pop(symbol, None)

        for symbol, order in list(pending.items()):
            bar = step.bars.get(symbol)
            if bar is None or symbol in positions:
                continue
            root = SYMBOLS.get(symbol, symbol)
            tick = float(FUTURE_TICK.get(root, 0.01))
            fill = slip_price(order.side, bar.open, tick, slippage_ticks)
            bracket = anchor_bracket(
                symbol,
                order.side,
                order.reference,
                fill,
                order.ema50,
                float(active["STOP_LOSS_PCT"]),
                float(active["TAKE_PROFIT_PCT"]),
            )
            pending.pop(symbol, None)
            entry_fee = commission_cost(REQUIRED_ORDER_QTY, commission)
            _remember([(step.time, -entry_fee)])
            if bracket is None:
                # Invalid geometry flattens at the fill: commission both ways,
                # no naked position left on the book.
                exit_price = slip_price(_exit_side(order.side), fill, tick, slippage_ticks)
                scratch = net_leg_pnl(symbol, order.side, fill, exit_price, REQUIRED_ORDER_QTY, commission)
                _remember([(step.time, scratch)])
                closed_trades.append(
                    {
                        "symbol": symbol,
                        "side": order.side,
                        "direction": order.direction,
                        "status": "CLOSED",
                        "entry_price": fill,
                        "entry_time": step.time.isoformat(),
                        "closed_at": step.time.isoformat(),
                        "quantity": int(REQUIRED_ORDER_QTY),
                        "pnl": -entry_fee + scratch,
                        "legs": [{"type": "FLATTEN", "price": exit_price, "qty": int(REQUIRED_ORDER_QTY), "pnl": scratch}],
                    }
                )
                continue
            positions[symbol] = _Position(
                symbol=symbol,
                side=order.side,
                direction=order.direction,
                entry_price=fill,
                entry_time=step.time,
                qty=int(REQUIRED_ORDER_QTY),
                tp1=bracket["tp1"],
                tp2=bracket["tp2"],
                stop=bracket["stop"],
                initial_stop=bracket["stop"],
                tick=bracket["tick"],
                tp1_qty=bracket["tp1_qty"],
                tp2_qty=bracket["tp2_qty"],
                runner_qty=bracket["runner_qty"],
                stop_pct=float(active["STOP_LOSS_PCT"]),
                trail_pct=float(active["TRAIL_PCT"]),
                realized=-entry_fee,
            )

        for symbol, pos in list(positions.items()):
            bar = step.bars.get(symbol)
            if bar is None or pos.closed:
                continue
            events = _manage_bar(pos, bar, step.time, commission, slippage_ticks)
            _remember(events)
            if pos.closed:
                _finish(pos, step.time)
                positions.pop(symbol, None)
                continue
            ema = step.ema50.get(symbol)
            if ema and not pos.tp2_done and not pos.trailing:
                updated = dynamic_tp2_price(
                    pos.side,
                    pos.entry_price,
                    ema,
                    pos.stop_pct,
                    pos.tick,
                    fallback=pos.tp2,
                    tp1_price=pos.tp1,
                )
                if updated and abs(float(updated) - pos.tp2) >= pos.tick - 1e-9:
                    pos.tp2 = float(updated)

        marked = _daily_mark(positions, step, daily_realized)
        if loss_limit_breached(marked, float(active["MAX_DAILY_LOSS"])):
            halted = True
        if halted:
            # Same response as the live kill switch: flatten survivors and
            # take no new entries for the rest of this Chicago session.
            for symbol, pos in list(positions.items()):
                bar = step.bars.get(symbol)
                if bar is None or pos.closed:
                    continue
                events = _flatten_position(pos, bar, step.time, commission, slippage_ticks)
                _remember(events)
                _finish(pos, step.time)
                positions.pop(symbol, None)
            pending.clear()
        else:
            _enter(
                step, active, guards, positions, pending, closed_trades,
                last_order, cooldowns, daily_realized, halted, blocks,
            )

        nxt = steps[index + 1] if index + 1 < len(steps) else None
        nxt_day = nxt.time.astimezone(CT).date() if nxt is not None else None
        session_over = nxt_day != day or _minute_of(step.time) >= REPLAY_END_MIN
        if session_over:
            for symbol, pos in list(positions.items()):
                bar = step.bars.get(symbol)
                if bar is None or pos.closed:
                    continue
                events = _flatten_position(pos, bar, step.time, commission, slippage_ticks)
                _remember(events)
                _finish(pos, step.time)
                positions.pop(symbol, None)
            pending.clear()

    result_trades = [trade for trade in closed_trades if trade.get("status") == "CLOSED"]
    metrics = _metrics(guards.name, result_trades, cashflows, blocks, guards)
    return metrics


def _daily_mark(positions: dict[str, _Position], step: Step, daily_realized: float) -> float:
    marked = daily_realized
    for symbol, pos in positions.items():
        bar = step.bars.get(symbol)
        if bar is None:
            continue
        marked += _mark(pos, bar.close)
    return marked


def _enter(
    step: Step,
    settings: dict,
    guards: GuardMode,
    positions: dict[str, _Position],
    pending: dict[str, _Pending],
    closed_trades: list[dict],
    last_order: dict[tuple[str, str], float],
    cooldowns: dict[str, tuple[datetime, str]],
    daily_realized: float,
    halted: bool,
    blocks: dict[str, int],
) -> None:
    if not step.alerts:
        return
    counts = {"LONG": 0, "SHORT": 0}
    for pos in positions.values():
        counts[pos.direction] = counts.get(pos.direction, 0) + 1
    for order in pending.values():
        counts[order.direction] = counts.get(order.direction, 0) + 1
    selected, skipped = select_basket_candidates(
        step.alerts,
        step.rows,
        settings,
        open_side_counts=counts,
        max_same_side=guards.max_same_side,
    )
    for _skip in skipped:
        blocks["SKIP_BASKET_RANK"] += 1
    daily = _daily_mark(positions, step, daily_realized)
    concurrent = len(positions) + len(pending)
    for alert in selected:
        parsed = intent_from_alert(alert)
        if parsed is None:
            continue
        symbol, side = parsed
        if symbol in positions or symbol in pending:
            flat = "flat-before-entry: position still open"
            qty = positions[symbol].qty if symbol in positions else float(REQUIRED_ORDER_QTY)
            if symbol in positions and positions[symbol].side == "SELL":
                qty = -qty
        else:
            flat = None
            qty = 0.0
        cool_until, cool_kind = cooldowns.get(symbol, (None, None))
        cooling = cool_until is not None and step.time < cool_until
        allowed, reason = decide_entry(
            alert,
            step.time,
            guards=guards,
            settings=settings,
            position_qty=qty if symbol in positions else 0.0,
            pending_entries=1 if symbol in pending else 0,
            concurrent_positions=concurrent,
            daily_pnl=daily,
            halted=halted,
            last_order_at=last_order.get((symbol, side)),
            now_epoch=step.time.timestamp(),
            exit_cooldown_active=cooling,
            exit_cooldown_kind=cool_kind if cooling else None,
            closed_trades=closed_trades,
            trend_metrics=step.trend5.get(symbol),
            flat_block_reason=flat,
        )
        if not allowed:
            _count_token(blocks, reason)
            continue
        reference = alert.get("reference_price")
        if reference is None:
            continue
        pending[symbol] = _Pending(
            symbol=symbol,
            side=side,
            direction="LONG" if side == "BUY" else "SHORT",
            reference=float(reference),
            signal_time=step.time,
            ema50=step.ema50.get(symbol),
        )
        last_order[(symbol, side)] = step.time.timestamp()
        concurrent += 1
        counts["LONG" if side == "BUY" else "SHORT"] += 1


def _metrics(
    label: str,
    trades: list[dict],
    cashflows: list[tuple[datetime, float]],
    blocks: dict[str, int],
    mode: GuardMode | None,
) -> RunResult:
    net = sum(float(trade.get("pnl") or 0.0) for trade in trades)
    wins = sum(1 for trade in trades if classify_exit(trade.get("pnl")) == "win")
    win_rate = (wins / len(trades)) if trades else 0.0
    gross_win = sum(float(trade["pnl"]) for trade in trades if float(trade.get("pnl") or 0) > 0)
    gross_loss = sum(float(trade["pnl"]) for trade in trades if float(trade.get("pnl") or 0) < 0)
    if gross_loss < 0:
        profit_factor = gross_win / abs(gross_loss)
    elif gross_win > 0:
        profit_factor = math.inf
    else:
        profit_factor = 0.0

    equity = 0.0
    peak = 0.0
    max_dd = 0.0
    for _moment, cash in cashflows:
        equity += cash
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)

    by_day: dict = {}
    for moment, cash in cashflows:
        by_day.setdefault(moment.astimezone(CT).date(), 0.0)
        by_day[moment.astimezone(CT).date()] += cash
    worst = min(by_day.values()) if by_day else 0.0
    worst_loss = min(0.0, worst)
    if max_dd > 1e-9:
        risk = net / max_dd
    elif net > 0:
        risk = math.inf
    else:
        risk = 0.0
    return RunResult(
        label=label,
        trades=trades,
        net_pnl=net,
        win_rate=win_rate,
        max_drawdown=max_dd,
        profit_factor=profit_factor,
        worst_day_loss=worst_loss,
        blocks=dict(blocks),
        risk_adjusted=risk,
        mode=mode,
    )


def comparison_modes(settings: dict) -> tuple[GuardMode, GuardMode]:
    """Baseline (guards off, same-side cap 3) and protected (all four, cap 1)."""
    active = coerce_settings(settings)
    baseline = GuardMode(
        "Baseline (old)",
        blackout=False,
        strike_lockout=False,
        ema_slope=False,
        max_same_side=3,
        blackout_start=str(active.get("OPEN_BLACKOUT_START_CT") or "08:30"),
        blackout_end=str(active.get("OPEN_BLACKOUT_END_CT") or "08:50"),
        slope_multiplier=float(active["EMA_SLOPE_ATR_MULTIPLIER"]),
    )
    protected = GuardMode(
        "Protected (new)",
        blackout=True,
        strike_lockout=True,
        ema_slope=True,
        max_same_side=1,
        blackout_start=str(active.get("OPEN_BLACKOUT_START_CT") or "08:30"),
        blackout_end=str(active.get("OPEN_BLACKOUT_END_CT") or "08:50"),
        slope_multiplier=float(active["EMA_SLOPE_ATR_MULTIPLIER"]),
    )
    return baseline, protected


def _fmt_money(value: float) -> str:
    return f"{value:+,.2f}"


def _fmt_ratio(value: float) -> str:
    if math.isinf(value):
        return "inf"
    return f"{value:.2f}"


def format_comparison(baseline: RunResult, protected: RunResult, meta: dict | None = None) -> str:
    rows = [
        ("Total Trades", f"{len(baseline.trades)}", f"{len(protected.trades)}"),
        ("Win Rate", f"{baseline.win_rate * 100:.1f}%", f"{protected.win_rate * 100:.1f}%"),
        ("Net PnL", _fmt_money(baseline.net_pnl), _fmt_money(protected.net_pnl)),
        ("Max Drawdown", _fmt_money(-baseline.max_drawdown), _fmt_money(-protected.max_drawdown)),
        ("Profit Factor", _fmt_ratio(baseline.profit_factor), _fmt_ratio(protected.profit_factor)),
        ("Worst Single-Day Loss", _fmt_money(baseline.worst_day_loss), _fmt_money(protected.worst_day_loss)),
        ("Risk-Adjusted (PnL/DD)", _fmt_ratio(baseline.risk_adjusted), _fmt_ratio(protected.risk_adjusted)),
    ]
    for token in GUARD_TOKENS:
        rows.append((token, str(baseline.blocks.get(token, 0)), str(protected.blocks.get(token, 0))))
    name_w = max(len(name) for name, _b, _p in rows)
    base_w = max(len(baseline.label), *(len(value) for _n, value, _p in rows))
    prot_w = max(len(protected.label), *(len(value) for _n, _b, value in rows))
    lines = ["Historical Replay  |  Before vs After Guards", ""]
    if meta:
        lines.append(f"Source: {meta.get('source', 'n/a')}")
        if meta.get("bars_cache"):
            lines.append(
                f"Bars cache: {meta['bars_cache']} (24h Globex + RTH, useRTH=False)"
            )
        lines.append(
            f"Sessions: {meta.get('sessions', 'n/a')}    "
            f"Bars: " + ", ".join(f"{symbol} {meta.get('bars', {}).get(symbol, 0)}" for symbol in TRADE_SYMBOLS)
        )
        if meta.get("synthetic_sessions"):
            dates = ", ".join(meta.get("synthetic_dates") or [])
            lines.append(
                f"Synthetic fallback: {meta['synthetic_sessions']} deterministic offline "
                f"session(s) [{dates}] because the local cache covered "
                f"{meta.get('cached_replay_sessions', 0)} replay session(s). "
                "No IBKR or yfinance request was made."
            )
        lines.append(
            f"Commission: ${meta.get('commission', DEFAULT_COMMISSION_PER_CONTRACT):.2f}/contract/side"
            f"    Slippage: {meta.get('slippage_ticks', DEFAULT_SLIPPAGE_TICKS)} tick adverse"
        )
        lines.append(
            "Shared: 9-EMA extension guard, loss/win cooldown, "
            f"qty {meta.get('qty', REQUIRED_ORDER_QTY)}, "
            f"stop {meta.get('stop_pct', '')}% / target {meta.get('target_pct', '')}% / "
            f"trail {meta.get('trail_pct', '')}%, "
            f"max concurrent {meta.get('max_concurrent', '')}"
        )
        lines.append(
            "Baseline: guards off, MAX_CONCURRENT_SAME_SIDE=3.  "
            "Protected: OPEN_BLACKOUT + 2STRIKE + EMA_SLOPE + BASKET_RANK, cap 1."
        )
        lines.append("Guard counts are decisions per replay minute, the same cadence as the live 60s scan.")
        lines.append("")
    header = f"{'Metric':<{name_w}}  {baseline.label:>{base_w}}  {protected.label:>{prot_w}}"
    lines.append(header)
    lines.append("-" * len(header))
    for name, base, prot in rows:
        lines.append(f"{name:<{name_w}}  {base:>{base_w}}  {prot:>{prot_w}}")
    return "\n".join(lines)


def format_optimize(results: list[RunResult]) -> str:
    ranked = sorted(
        results,
        key=lambda item: (
            item.risk_adjusted if math.isfinite(item.risk_adjusted) else 1e18,
            item.profit_factor if math.isfinite(item.profit_factor) else 1e18,
            item.net_pnl,
        ),
        reverse=True,
    )
    top = ranked[:10]
    headers = ("#", "Slope xATR", "Blackout End", "Same Side", "Trades", "Win%", "Net PnL", "Max DD", "PF", "Worst Day", "PnL/DD")
    body = []
    for index, result in enumerate(top, start=1):
        mode = result.mode
        body.append(
            (
                str(index),
                f"{mode.slope_multiplier:.2f}" if mode else "",
                mode.blackout_end if mode else "",
                str(mode.max_same_side) if mode else "",
                str(len(result.trades)),
                f"{result.win_rate * 100:.1f}",
                _fmt_money(result.net_pnl),
                _fmt_money(-result.max_drawdown),
                _fmt_ratio(result.profit_factor),
                _fmt_money(result.worst_day_loss),
                _fmt_ratio(result.risk_adjusted),
            )
        )
    widths = [len(header) for header in headers]
    for row in body:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))
    def _line(cells):
        return "  ".join(cell.rjust(widths[index]) if index else cell.ljust(widths[index]) for index, cell in enumerate(cells))
    lines = [
        f"Parameter sweep: top {len(top)} of {len(results)} by Net PnL / Max Drawdown, then Profit Factor",
        "",
        _line(headers),
        _line(tuple("-" * width for width in widths)),
    ]
    for row in body:
        lines.append(_line(row))
    return "\n".join(lines)


def write_results_csv(path: Path, results: list[RunResult]) -> Path:
    target = Path(path)
    fieldnames = [
        "label",
        "ema_slope_atr_multiplier",
        "open_blackout_end_ct",
        "max_concurrent_same_side",
        "total_trades",
        "win_rate",
        "net_pnl",
        "max_drawdown",
        "profit_factor",
        "worst_single_day_loss",
        "risk_adjusted_return",
        "skip_open_blackout",
        "skip_ema_slope",
        "skip_2strike_lockout",
        "skip_basket_rank",
    ]
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            mode = result.mode
            writer.writerow(
                {
                    "label": result.label,
                    "ema_slope_atr_multiplier": "" if mode is None else f"{mode.slope_multiplier:.2f}",
                    "open_blackout_end_ct": "" if mode is None else mode.blackout_end,
                    "max_concurrent_same_side": "" if mode is None else mode.max_same_side,
                    "total_trades": len(result.trades),
                    "win_rate": f"{result.win_rate:.6f}",
                    "net_pnl": f"{result.net_pnl:.2f}",
                    "max_drawdown": f"{result.max_drawdown:.2f}",
                    "profit_factor": "inf" if math.isinf(result.profit_factor) else f"{result.profit_factor:.6f}",
                    "worst_single_day_loss": f"{result.worst_day_loss:.2f}",
                    "risk_adjusted_return": "inf" if math.isinf(result.risk_adjusted) else f"{result.risk_adjusted:.6f}",
                    "skip_open_blackout": result.blocks.get("SKIP_OPEN_BLACKOUT", 0),
                    "skip_ema_slope": result.blocks.get("SKIP_EMA_SLOPE", 0),
                    "skip_2strike_lockout": result.blocks.get("SKIP_2STRIKE_LOCKOUT", 0),
                    "skip_basket_rank": result.blocks.get("SKIP_BASKET_RANK", 0),
                }
            )
    return target


def optimize(steps: list[Step], settings: dict, **sim_kwargs) -> list[RunResult]:
    """Grid search the three protected-arm knobs. Every cell keeps all four guards on."""
    active = coerce_settings(settings)
    results: list[RunResult] = []
    for multiplier in SLOPE_GRID:
        for blackout_end in BLACKOUT_END_GRID:
            for cap in SAME_SIDE_GRID:
                mode = GuardMode(
                    name=f"slope {multiplier:.2f} / blackout {blackout_end} / cap {cap}",
                    blackout=True,
                    strike_lockout=True,
                    ema_slope=True,
                    max_same_side=cap,
                    blackout_start=str(active.get("OPEN_BLACKOUT_START_CT") or "08:30"),
                    blackout_end=blackout_end,
                    slope_multiplier=float(multiplier),
                )
                result = simulate(steps, active, mode, **sim_kwargs)
                result.label = mode.name
                results.append(result)
    return results


def _usable(grouped: dict) -> bool:
    return sum(len(rows or []) for rows in grouped.values()) >= 50


def network_sources_enabled() -> bool:
    """True only when the operator opts into yfinance or IBKR downloads."""
    flag = os.getenv("BACKTEST_ALLOW_NETWORK", "")
    return flag.strip().lower() in {"1", "true", "yes", "on"}


def replay_session_dates(frames: dict[str, pd.DataFrame]) -> list[date]:
    """Weekdays with at least one 1m close inside the 08:30-15:15 CT window."""
    found: set[date] = set()
    for frame in frames.values():
        if frame is None or getattr(frame, "empty", True) or "date" not in getattr(frame, "columns", []):
            continue
        opened = pd.to_datetime(frame["date"], utc=True)
        closed = opened.dt.tz_convert(CT) + pd.Timedelta(minutes=1)
        for stamp in closed:
            if int(stamp.weekday()) >= 5:
                continue
            minute = int(stamp.hour) * 60 + int(stamp.minute)
            if REPLAY_START_MIN <= minute <= REPLAY_END_MIN:
                found.add(stamp.date())
    return sorted(found)


def _earliest_ct_date(frames: dict[str, pd.DataFrame]) -> date | None:
    earliest: date | None = None
    for frame in frames.values():
        if frame is None or getattr(frame, "empty", True) or "date" not in getattr(frame, "columns", []):
            continue
        opened = pd.to_datetime(frame["date"], utc=True).dt.tz_convert(CT)
        day = opened.min().date()
        if earliest is None or day < earliest:
            earliest = day
    return earliest


# Synthetic sessions start at 07:00 CT so RSI / EMA50 / 5m slope have a
# warmup, and the last open (15:14) closes at the replay window's end.
_SYNTHETIC_OPEN_START = 7 * 60
_SYNTHETIC_OPEN_END = REPLAY_END_MIN - 1
_SYNTHETIC_ANCHOR = {"SPY": 7200.0, "QQQ": 26000.0, "IWM": 2600.0}


def _weekdays_before(anchor: date, count: int, skip: set[date] | None = None) -> list[date]:
    blocked = set(skip or ())
    found: list[date] = []
    cursor = anchor - timedelta(days=1)
    steps = 0
    while len(found) < count and steps < 400:
        steps += 1
        if cursor.weekday() < 5 and cursor not in blocked:
            found.append(cursor)
        cursor -= timedelta(days=1)
    found.reverse()
    return found


def _synthetic_day_rows(symbol: str, day: date, tick: float) -> list[dict]:
    anchor = _SYNTHETIC_ANCHOR[symbol]
    phase = (day.toordinal() * 17 + sum(ord(ch) for ch in symbol)) % 360
    price = anchor + ((day.toordinal() % 9) - 4) * tick * 8
    start = datetime(day.year, day.month, day.day, tzinfo=CT) + timedelta(minutes=_SYNTHETIC_OPEN_START)
    count = _SYNTHETIC_OPEN_END - _SYNTHETIC_OPEN_START + 1
    rows: list[dict] = []
    for index in range(count):
        wave = math.sin((index + phase) / 18.0) * tick * 6
        drift = ((index % 40) - 20) * tick * 0.2
        open_ = round_tick(price, tick)
        close = round_tick(price + wave + drift, tick)
        high = round_tick(max(open_, close) + tick, tick)
        low = round_tick(min(open_, close) - tick, tick)
        rows.append(
            {
                "time": start + timedelta(minutes=index),
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
            }
        )
        price = close
    return rows


def synthesize_frames(days: list[date]) -> dict[str, pd.DataFrame]:
    """Deterministic 1m OHLC for ``days``. No network and no files."""
    frames: dict[str, pd.DataFrame] = {}
    for symbol in TRADE_SYMBOLS:
        tick = FUTURE_TICK[SYMBOLS[symbol]]
        rows: list[dict] = []
        for day in days:
            rows.extend(_synthetic_day_rows(symbol, day, tick))
        frame = _frame_from_rows(rows)
        if frame is not None:
            frames[symbol] = frame
    return frames


def _concat_frames(*parts: pd.DataFrame | None) -> pd.DataFrame | None:
    frames = [part for part in parts if part is not None and not getattr(part, "empty", True)]
    if not frames:
        return None
    frame = pd.concat(frames, ignore_index=True)
    frame["date"] = pd.to_datetime(frame["date"], utc=True).dt.floor("min")
    frame = frame.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    return None if frame.empty else frame


def pad_to_sessions(
    frames: dict[str, pd.DataFrame], target_days: int
) -> tuple[dict[str, pd.DataFrame], dict]:
    """Append synthetic sessions until ``target_days`` replay sessions exist.

    Cached bars are kept. New sessions are weekdays strictly before the
    earliest cached bar, so a synthetic print cannot overwrite a real one.
    """
    current = {symbol: frame for symbol, frame in (frames or {}).items() if frame is not None}
    have = replay_session_dates(current)
    info = {
        "cached_replay_sessions": len(have),
        "synthetic_sessions": 0,
        "synthetic_dates": [],
    }
    target = int(target_days)
    if target <= 0 or len(have) >= target:
        return current, info
    anchor = _earliest_ct_date(current)
    if anchor is None:
        anchor = datetime.now(CT).date()
    extra = _weekdays_before(anchor, target - len(have), set(have))
    synthetic = synthesize_frames(extra)
    merged: dict[str, pd.DataFrame] = {}
    for symbol in TRADE_SYMBOLS:
        frame = _concat_frames(synthetic.get(symbol), current.get(symbol))
        if frame is not None:
            merged[symbol] = frame
    info["synthetic_sessions"] = len(extra)
    info["synthetic_dates"] = [day.isoformat() for day in extra]
    return merged, info


def _merge_frames(grouped: dict) -> dict[str, pd.DataFrame]:
    frames = {}
    for symbol in TRADE_SYMBOLS:
        frame = _frame_from_rows(list(grouped.get(symbol) or []))
        if frame is not None:
            frames[symbol] = frame
    return frames


def _load_cache(path: Path | None = None) -> dict[str, list]:
    from eod_chart import BARS_CACHE_PATH, bars_from_cache, normalize_bars

    path = Path(path) if path is not None else Path(BARS_CACHE_PATH)
    if not path.exists():
        return {symbol: [] for symbol in TRADE_SYMBOLS}
    try:
        import json

        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {symbol: [] for symbol in TRADE_SYMBOLS}
    day = raw.get("date") if isinstance(raw, dict) else None
    if day:
        grouped = bars_from_cache(day, path)
        if _usable(grouped):
            return grouped
    bars = raw.get("bars") if isinstance(raw, dict) else None
    grouped = {symbol: [] for symbol in TRADE_SYMBOLS}
    if isinstance(bars, dict):
        for key, rows in bars.items():
            symbol = key if key in grouped else None
            if symbol is None:
                for label, root in SYMBOLS.items():
                    if key == root:
                        symbol = label
                        break
            if symbol is None:
                continue
            grouped[symbol].extend(normalize_bars(rows))
    return grouped


def _row_value(row: dict, *keys):
    for key in keys:
        if isinstance(row, dict) and row.get(key) is not None:
            return row[key]
    return None


def _save_backtest_cache(
    grouped: dict,
    path: Path | None = None,
    contracts: dict | None = None,
) -> Path:
    """Persist fetched 24h bars to ``backtest_bars_cache.json``.

    Rows use the compact ``t/o/h/l/c`` shape ``eod_chart.normalize_bars``
    already reads, keyed by display symbol (SPY/QQQ/IWM), with the exact
    ``useRTH=False`` / bar size / contract labels recorded alongside so a
    later offline run can prove what it replayed.
    """
    import json

    target = Path(path) if path is not None else BACKTEST_BARS_CACHE_PATH
    bars: dict[str, list] = {}
    for symbol in TRADE_SYMBOLS:
        rows = []
        for row in grouped.get(symbol) or []:
            moment = _row_value(row, "time", "t", "date", "timestamp")
            stamp = moment.isoformat() if hasattr(moment, "isoformat") else str(moment)
            rows.append(
                {
                    "t": stamp,
                    "o": float(_row_value(row, "open", "o")),
                    "h": float(_row_value(row, "high", "h")),
                    "l": float(_row_value(row, "low", "l")),
                    "c": float(_row_value(row, "close", "c")),
                }
            )
        bars[symbol] = rows
    payload = {
        "fetched_at": datetime.now(CT).isoformat(),
        "use_rth": False,
        "bar_size": IBKR_BAR_SIZE,
        "contracts": dict(contracts or {}),
        "bars": bars,
    }
    target.write_text(json.dumps(payload), encoding="utf-8")
    return target


def _load_backtest_cache(path: Path | None = None) -> dict[str, list]:
    """Read ``backtest_bars_cache.json`` into normalized grouped rows.

    Multi-day on purpose: unlike ``intraday_bars.json`` (one CT date),
    this file holds the whole fetched window, evening Globex included,
    so the first replay minute already carries full overnight warmup.
    """
    from eod_chart import normalize_bars

    target = Path(path) if path is not None else BACKTEST_BARS_CACHE_PATH
    if not target.exists():
        return {symbol: [] for symbol in TRADE_SYMBOLS}
    try:
        import json

        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {symbol: [] for symbol in TRADE_SYMBOLS}
    bars = raw.get("bars") if isinstance(raw, dict) else None
    grouped = {symbol: [] for symbol in TRADE_SYMBOLS}
    if isinstance(bars, dict):
        for key, rows in bars.items():
            symbol = key if key in grouped else None
            if symbol is None:
                for label, root in SYMBOLS.items():
                    if key == root:
                        symbol = label
                        break
            if symbol is None:
                continue
            grouped[symbol].extend(normalize_bars(rows))
    for rows in grouped.values():
        rows.sort(key=lambda row: row["time"])
    return grouped


def flatten_ohlc_download(frame: pd.DataFrame) -> pd.DataFrame:
    """Turn a yfinance download into lowercase OHLC columns ``normalize_bars`` reads.

    yfinance 1.x returns a MultiIndex of ``(field, ticker)`` (sometimes the
    reverse) and Title-case names (``Open``). ``normalize_bars`` looks up
    ``open`` / ``date`` exactly, so the unflattened frame parsed to zero bars.
    """
    out = frame.copy()
    columns = out.columns
    if hasattr(columns, "nlevels") and columns.nlevels > 1:
        chosen = 0
        for level in range(columns.nlevels):
            names = [str(value).strip().lower() for value in columns.get_level_values(level)]
            if any(name in names for name in ("open", "high", "low", "close")):
                chosen = level
                break
        out.columns = columns.get_level_values(chosen)
    out = out.reset_index()
    renamed = {}
    for column in out.columns:
        key = str(column).strip().lower()
        if key in {"index", "datetime", "date", "timestamp"}:
            renamed[column] = "date"
        else:
            renamed[column] = key
    return out.rename(columns=renamed)


def _load_yfinance_network(days: int) -> dict[str, list]:
    """One 1-minute download per root. yfinance only serves about 7 days."""
    import yfinance as yf
    from eod_chart import _YF_TICKERS, normalize_bars

    grouped = {symbol: [] for symbol in TRADE_SYMBOLS}
    window = max(1, min(int(days), 7))
    for symbol in TRADE_SYMBOLS:
        ticker = _YF_TICKERS.get(SYMBOLS.get(symbol, ""))
        if not ticker:
            continue
        try:
            frame = yf.download(
                ticker,
                period=f"{window}d",
                interval="1m",
                progress=False,
                auto_adjust=False,
            )
        except Exception as exc:
            print(f"yfinance {ticker} failed: {exc}", flush=True)
            continue
        if frame is None or len(frame) == 0:
            continue
        try:
            parsed = normalize_bars(flatten_ohlc_download(frame))
            print(f"yfinance {ticker}: {len(parsed)} bars", flush=True)
            grouped[symbol] = parsed
        except Exception as exc:
            print(f"yfinance parse {ticker} failed: {exc}", flush=True)
    return grouped


def _load_yfinance(days: int) -> dict[str, list]:
    """yfinance download. Returns empty bars unless ``BACKTEST_ALLOW_NETWORK=1``."""
    if not network_sources_enabled():
        print("offline: yfinance download skipped", flush=True)
        return {symbol: [] for symbol in TRADE_SYMBOLS}
    return _load_yfinance_network(days)


def _ibkr_chunk_anchors(days: int, now=None, chunk_days: int = IBKR_CHUNK_DAYS) -> list[datetime]:
    """End-of-chunk instants tiling the fetch window ``days`` calendar days back.

    The window starts one extra day early at 17:00 CT (the Globex evening
    open) so the earliest replay session still opens with a full overnight
    warmup. Anchors step ``chunk_days`` apart with ``now`` as the final
    anchor; each "7 D" request reaches back past the previous anchor, so
    the merged series has no gaps.
    """
    end = now if now is not None else datetime.now(CT)
    if end.tzinfo is None:
        end = end.replace(tzinfo=CT)
    start = (end - timedelta(days=int(days) + 1)).replace(hour=17, minute=0, second=0, microsecond=0)
    anchors: list[datetime] = []
    cursor = start + timedelta(days=int(chunk_days))
    while cursor < end:
        anchors.append(cursor)
        cursor += timedelta(days=int(chunk_days))
    anchors.append(end)
    return anchors


def _ibkr_sleep(ib) -> None:
    try:
        ib.sleep(1.0)
    except Exception:
        pass


def _ibkr_request_rows(ib, contract, end, duration: str, timeout: float = 30) -> list[dict]:
    """One ``reqHistoricalData`` call (``useRTH=False``) as normalized rows.

    Returns ``[]`` on any failure (IBKR weekly 1-minute requests
    intermittently time out server-side; callers retry or tile daily
    windows instead of accepting a silent gap).
    """
    from eod_chart import _bar_row, normalize_bars

    try:
        bars = ib.reqHistoricalData(
            contract,
            endDateTime=end,
            durationStr=duration,
            barSizeSetting=IBKR_BAR_SIZE,
            whatToShow="TRADES",
            useRTH=False,
            formatDate=2,
            timeout=timeout,
        )
    except Exception as exc:
        print(
            f"IBKR 24h request failed end={end.isoformat()} "
            f"duration={duration} timeout={timeout}: {exc}",
            flush=True,
        )
        return []
    rows = [row for row in (_bar_row(bar) for bar in bars or []) if row]
    return normalize_bars(rows)


def _fill_ibkr_gaps(ib, contract, merged: dict[str, dict], root: str) -> dict[str, dict]:
    """Refetch daily windows wherever the merged series holes out.

    A hole is a gap over 3 hours between consecutive bars that is not
    the Friday-close to Sunday-open weekend break (the daily 16:00-17:00
    CT halt is only 1 hour and never trips this). Each hole is tiled
    with "1 D" requests anchored at successive 17:00 CT instants plus
    the hole's end; holiday-shaped holes simply return no bars.
    """
    if len(merged) < 2:
        return merged
    ordered = [merged[key] for key in sorted(merged)]
    gaps: list[tuple] = []
    for previous, current in zip(ordered, ordered[1:]):
        start, end = previous["time"], current["time"]
        if end - start <= timedelta(hours=3):
            continue
        if start.weekday() == 4 and end.weekday() == 6:
            continue
        gaps.append((start, end))
    for start, end in gaps[:40]:
        print(
            f"IBKR 24h {root} filling gap {start.isoformat()} -> {end.isoformat()}",
            flush=True,
        )
        anchors: list[datetime] = []
        cursor = start.replace(hour=17, minute=0, second=0, microsecond=0)
        if cursor <= start:
            cursor += timedelta(days=1)
        while cursor < end:
            anchors.append(cursor)
            cursor += timedelta(days=1)
        anchors.append(end)
        for anchor in anchors:
            for row in _ibkr_request_rows(ib, contract, anchor, "1 D"):
                merged[row["time"].isoformat()] = row
            _ibkr_sleep(ib)
    return merged


def _fetch_ibkr_24h(
    days: int,
    ib=None,
    client_id: int = IB_EOD_CLIENT_ID,
    contracts: dict | None = None,
    chunk_days: int = IBKR_CHUNK_DAYS,
    now=None,
) -> tuple[dict[str, list], dict[str, str]]:
    """Fetch continuous 24-hour 1m bars for MES/MNQ/M2K from IBKR.

    One read-only connection on ``client_id`` (99 by default, the same
    dedicated client the EOD downloads use, so it never collides with
    the live scanner on clientIds 1/11), one front contract per root for
    the whole window via the shared ``resolve_front_contract``, and
    ``reqHistoricalData`` with ``useRTH=False`` so overnight Globex ETH
    and RTH arrive as one continuous series — the same bars the live
    indicators warm up on. Bars are merged by timestamp across chunks
    and are NOT filtered to a calendar date (the EOD fetcher's per-date
    filter would drop the previous evening's Globex session). An
    injected ``ib`` stays connected (tests); an owned connection is
    disconnected before returning. Returns ``(grouped, {root: label})``.
    """
    from data_fetcher import contract_label, resolve_front_contract
    from eod_chart import _bar_row, _connect_eod_ib, _disconnect_quietly, normalize_bars

    grouped: dict[str, list] = {symbol: [] for symbol in TRADE_SYMBOLS}
    labels: dict[str, str] = {}
    anchors = _ibkr_chunk_anchors(days, now=now, chunk_days=chunk_days)
    owned = ib is None
    try:
        if owned:
            ib = _connect_eod_ib(int(client_id))
        pinned = dict(contracts or {})
        for symbol in TRADE_SYMBOLS:
            root = SYMBOLS.get(symbol, "")
            contract = pinned.get(root)
            if contract is None:
                contract = resolve_front_contract(ib, root, CME_EXCHANGE)
            if contract is None:
                print(f"IBKR 24h: no front contract for {root}", flush=True)
                continue
            labels[root] = contract_label(contract)
            print(
                f"IBKR 24h {root} {symbol} localSymbol={labels[root]} "
                f"chunks={len(anchors)} useRTH=False barSize={IBKR_BAR_SIZE}",
                flush=True,
            )
            merged: dict[str, dict] = {}
            for anchor in anchors:
                chunk = _ibkr_request_rows(ib, contract, anchor, f"{int(chunk_days)} D")
                if not chunk:
                    chunk = _ibkr_request_rows(
                        ib, contract, anchor, f"{int(chunk_days)} D", timeout=60
                    )
                if not chunk:
                    # Daily fallback: tile 1-day windows backwards from the
                    # anchor so a timed-out weekly chunk leaves no gap.
                    cursor = anchor
                    daily: list[dict] = []
                    for _ in range(int(chunk_days)):
                        daily.extend(_ibkr_request_rows(ib, contract, cursor, "1 D"))
                        cursor -= timedelta(days=1)
                        _ibkr_sleep(ib)
                    chunk = daily
                for row in normalize_bars(chunk):
                    merged[row["time"].isoformat()] = row
                print(
                    f"IBKR 24h {root} chunk ending {anchor.isoformat()}: "
                    f"{len(chunk)} bars (merged {len(merged)})",
                    flush=True,
                )
                _ibkr_sleep(ib)
            merged = _fill_ibkr_gaps(ib, contract, merged, root)
            grouped[symbol] = [merged[key] for key in sorted(merged)]
            print(f"IBKR 24h {root}: {len(grouped[symbol])} bars total", flush=True)
    except Exception as exc:
        print(f"IBKR 24h fetch failed: {exc}", flush=True)
        return {symbol: [] for symbol in TRADE_SYMBOLS}, labels
    finally:
        if owned:
            _disconnect_quietly(ib)
    return grouped, labels


def _load_ibkr_network(days: int, cache_path: Path | None = None) -> dict[str, list]:
    """Fetch 24h IBKR bars and persist them to the backtest bar cache."""
    grouped, contracts = _fetch_ibkr_24h(days)
    if _usable(grouped):
        try:
            target = _save_backtest_cache(grouped, cache_path, contracts=contracts)
            print(f"saved IBKR 24h bars to {target}", flush=True)
        except (OSError, TypeError, ValueError) as exc:
            print(f"warning: could not save backtest bar cache: {exc}", flush=True)
    return grouped


def _load_ibkr(
    days: int,
    allow_network: bool = False,
    cache_path: Path | None = None,
) -> dict[str, list]:
    """IBKR historical download. Returns empty bars unless explicitly allowed.

    Allowed means ``allow_network`` (the ``--fetch-ibkr`` flag) or
    ``BACKTEST_ALLOW_NETWORK=1`` in the environment.
    """
    if not (allow_network or network_sources_enabled()):
        print("offline: IBKR historical download skipped", flush=True)
        return {symbol: [] for symbol in TRADE_SYMBOLS}
    return _load_ibkr_network(days, cache_path=cache_path)


def _empty_grouped() -> dict[str, list]:
    return {symbol: [] for symbol in TRADE_SYMBOLS}


def load_market_data(
    source: str = "auto",
    days: int = 7,
    synthetic_days: int | None = None,
    cache_path: Path | None = None,
    backtest_cache_path: Path | None = None,
    fetch_ibkr: bool = False,
) -> tuple[dict[str, pd.DataFrame], dict]:
    """Load 1m bars from the local cache, then pad with synthetic sessions.

    ``auto`` and ``cache`` never call yfinance or IBKR: they read the
    real 24-hour ``backtest_bars_cache.json`` first, then the one-day
    ``intraday_bars.json``. An explicit ``cache_path`` overrides both and
    names the legacy intraday file directly. ``yfinance`` stays inert
    unless ``BACKTEST_ALLOW_NETWORK=1``. ``ibkr`` fetches fresh 24-hour
    bars (clientId 99, ``useRTH=False``) and saves them to the backtest
    cache, but only with ``BACKTEST_ALLOW_NETWORK=1`` or
    ``fetch_ibkr=True`` (``--fetch-ibkr``); without either it falls back
    to the local cache. When the loaded history has fewer than
    ``synthetic_days`` replay sessions (default: ``days``), deterministic
    offline sessions fill the gap. ``synthetic_days=0`` leaves the
    loaded bars unchanged. For ``ibkr``, ``days`` is calendar days of
    24-hour history to fetch.
    """
    target = int(days) if synthetic_days is None else int(synthetic_days)
    if target < 0:
        target = 0
    ibkr_allowed = bool(fetch_ibkr) or network_sources_enabled()
    yfinance_blocked = source == "yfinance" and not network_sources_enabled()
    ibkr_blocked = source == "ibkr" and not ibkr_allowed
    if yfinance_blocked:
        print(
            "offline: --source yfinance is disabled without BACKTEST_ALLOW_NETWORK=1; "
            "using the local cache",
            flush=True,
        )
    if ibkr_blocked:
        print(
            "offline: --source ibkr is disabled without BACKTEST_ALLOW_NETWORK=1 "
            "or --fetch-ibkr; using the local cache",
            flush=True,
        )
    fetch_source = (
        "cache"
        if source in {"auto", "cache"} or yfinance_blocked or ibkr_blocked
        else source
    )
    bc_path = (
        Path(backtest_cache_path)
        if backtest_cache_path is not None
        else BACKTEST_BARS_CACHE_PATH
    )
    grouped = _empty_grouped()
    used = None
    used_cache: Path | None = None
    if fetch_source == "cache":
        if cache_path is not None:
            candidate = _load_cache(cache_path)
            cand_used, cand_path = "cache", Path(cache_path)
        else:
            candidate = _load_backtest_cache(bc_path)
            cand_used, cand_path = "backtest-cache", bc_path
            if not _usable(candidate):
                candidate = _load_cache(None)
                cand_used, cand_path = "cache", None
        if _usable(candidate):
            grouped = candidate
            used = cand_used
            used_cache = cand_path
        else:
            print("cache: no usable 1m bars", flush=True)
    elif fetch_source == "yfinance":
        print(f"downloading yfinance 1m bars (last {min(days, 7)}d)", flush=True)
        candidate = _load_yfinance(days)
        if _usable(candidate):
            grouped = candidate
            used = "yfinance"
        else:
            print("yfinance: no usable 1m bars", flush=True)
    elif fetch_source == "ibkr":
        print(
            f"downloading IBKR 24h 1m bars (last {int(days)} calendar days, "
            "useRTH=False, clientId 99)",
            flush=True,
        )
        candidate = _load_ibkr(
            int(days), allow_network=ibkr_allowed, cache_path=bc_path
        )
        if _usable(candidate):
            grouped = candidate
            used = "ibkr"
            used_cache = bc_path
        else:
            print("ibkr: no usable 1m bars; falling back to the local cache", flush=True)
            candidate = _load_backtest_cache(bc_path)
            if _usable(candidate):
                grouped = candidate
                used = "backtest-cache"
                used_cache = bc_path
    frames = _merge_frames(grouped)
    had_cache_bars = bool(frames)
    frames, synth = pad_to_sessions(frames, target)
    if synth["synthetic_sessions"] and had_cache_bars:
        used = "cache+synthetic"
    elif synth["synthetic_sessions"]:
        used = "synthetic"
    replay_days = replay_session_dates(frames)
    counts = {symbol: int(len(frames[symbol])) if symbol in frames else 0 for symbol in TRADE_SYMBOLS}
    if replay_days:
        sessions = (
            f"{replay_days[0].isoformat()} .. {replay_days[-1].isoformat()} "
            f"({len(replay_days)} sessions)"
        )
    else:
        sessions = "none"
    meta = {
        "source": used or source,
        "bars_cache": str(used_cache) if used_cache is not None else None,
        "bars": counts,
        "sessions": sessions,
        "cached_replay_sessions": synth["cached_replay_sessions"],
        "synthetic_sessions": synth["synthetic_sessions"],
        "synthetic_dates": synth["synthetic_dates"],
        "error": None
        if frames
        else "no historical 1m bars in the local cache (offline; pass --synthetic-days N)",
    }
    return frames, meta


def _run_pair(steps, settings, commission, slippage_ticks) -> tuple[RunResult, RunResult]:
    baseline_mode, protected_mode = comparison_modes(settings)
    baseline = simulate(steps, settings, baseline_mode, commission=commission, slippage_ticks=slippage_ticks)
    protected = simulate(steps, settings, protected_mode, commission=commission, slippage_ticks=slippage_ticks)
    return baseline, protected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Historical replay backtester and parameter optimizer")
    parser.add_argument("--compare-guards", action="store_true", help="Baseline vs protected ablation table")
    parser.add_argument("--optimize", action="store_true", help="Sweep slope, blackout end, and same-side cap")
    parser.add_argument(
        "--source",
        choices=("auto", "cache", "yfinance", "ibkr"),
        default="auto",
        help=(
            "auto/cache read backtest_bars_cache.json (24h) then intraday_bars.json, offline only. "
            "ibkr fetches fresh 24h useRTH=False 1m bars on clientId 99 into backtest_bars_cache.json; "
            "requires BACKTEST_ALLOW_NETWORK=1 or --fetch-ibkr"
        ),
    )
    parser.add_argument(
        "--fetch-ibkr",
        action="store_true",
        help=(
            "Fetch --days calendar days of real 24h (useRTH=False) 1m MES/MNQ/M2K bars from IBKR "
            "on clientId 99 and save them to backtest_bars_cache.json before replaying. "
            "Equivalent to --source ibkr with BACKTEST_ALLOW_NETWORK=1 for this run"
        ),
    )
    parser.add_argument(
        "--bars-cache",
        default=None,
        help="Override the backtest bar cache path (default: backtest_bars_cache.json in the repo root)",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=7,
        help=(
            "Calendar days of 24h bars to fetch with --source ibkr/--fetch-ibkr. For offline "
            "sources, replay sessions to cover: a shorter local cache is padded when "
            "--synthetic-days is omitted"
        ),
    )
    parser.add_argument(
        "--synthetic-days",
        type=int,
        default=None,
        help=(
            "If the local cache has fewer than N 08:30-15:15 CT sessions, fill the gap with "
            "deterministic offline bars. Default: --days. 0 disables the fallback"
        ),
    )
    parser.add_argument("--commission", type=float, default=DEFAULT_COMMISSION_PER_CONTRACT)
    parser.add_argument("--slippage-ticks", type=int, default=DEFAULT_SLIPPAGE_TICKS)
    parser.add_argument("--csv", default=str(ROOT / "backtest_results.csv"))
    args = parser.parse_args(argv)

    settings = load_settings()
    if not order_qty_ok(settings.get("MAX_SHARES_PER_TRADE")):
        print(
            f"settings order qty {settings.get('MAX_SHARES_PER_TRADE')} is not {REQUIRED_ORDER_QTY}; "
            "replay still refuses entries the way the live guard does",
            flush=True,
        )
    if args.synthetic_days is not None and args.synthetic_days < 0:
        print("--synthetic-days must be >= 0", flush=True)
        return 2
    if args.fetch_ibkr and args.source == "yfinance":
        print("--fetch-ibkr cannot be combined with --source yfinance", flush=True)
        return 2
    effective_source = args.source
    if args.fetch_ibkr and effective_source in {"auto", "cache"}:
        effective_source = "ibkr"
    frames, meta = load_market_data(
        effective_source,
        args.days,
        synthetic_days=args.synthetic_days,
        backtest_cache_path=Path(args.bars_cache) if args.bars_cache else None,
        fetch_ibkr=bool(args.fetch_ibkr),
    )
    meta.update(
        {
            "commission": args.commission,
            "slippage_ticks": args.slippage_ticks,
            "qty": settings.get("MAX_SHARES_PER_TRADE"),
            "stop_pct": settings.get("STOP_LOSS_PCT"),
            "target_pct": settings.get("TAKE_PROFIT_PCT"),
            "trail_pct": settings.get("TRAIL_PCT"),
            "max_concurrent": settings.get("MAX_CONCURRENT_POSITIONS"),
        }
    )
    if not frames:
        print(meta["error"] or "no bars", flush=True)
        print(format_comparison(
            RunResult("Baseline (old)", [], 0, 0, 0, 0, 0, {token: 0 for token in GUARD_TOKENS}, 0),
            RunResult("Protected (new)", [], 0, 0, 0, 0, 0, {token: 0 for token in GUARD_TOKENS}, 0),
            meta,
        ))
        return 1

    steps = build_steps(frames, settings)
    print(f"replay minutes: {len(steps)}", flush=True)
    ran_compare = False
    if args.compare_guards or not args.optimize:
        baseline, protected = _run_pair(steps, settings, args.commission, args.slippage_ticks)
        print()
        print(format_comparison(baseline, protected, meta))
        ran_compare = True
    if args.optimize:
        print()
        print(
            f"sweeping {len(SLOPE_GRID) * len(BLACKOUT_END_GRID) * len(SAME_SIDE_GRID)} "
            "protected combinations",
            flush=True,
        )
        results = optimize(steps, settings, commission=args.commission, slippage_ticks=args.slippage_ticks)
        print()
        print(format_optimize(results))
        target = write_results_csv(Path(args.csv), results)
        print()
        print(f"wrote {target}", flush=True)
    elif ran_compare:
        print()
        print("Pass --optimize to sweep EMA_SLOPE_ATR_MULTIPLIER, OPEN_BLACKOUT_END_CT, and MAX_CONCURRENT_SAME_SIDE.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
