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
with the cap at 1. ``--sweep-core`` is the offline bracket/selectivity
diagnostic: the unguarded baseline over bracket geometry x stricter RSI
thresholds x minimum 9-EMA stretch (see ``SWEEP_*`` constants), ranked by
Profit Factor then Net PnL at >=40 trades, with protected re-runs on the
top cells; it builds steps from precomputed full-history readings, holds
TP2 at its static target, and never writes ``settings.json``.
``--validate-core`` re-runs the top sweep cells under isolated guard arms
(slope off / 0.45 / 0.60 / live, static vs dynamic TP2) and a chronological
first-half/second-half walk-forward split with worst-day and
consecutive-losing-day stats. ``--sweep-regime`` tests three independent
entry filters on the wide/symmetric candidate cells and reports each one
split across the IS/OOS walk-forward halves plus the full period: A) a
15-minute ADX(14) chop gate (entries only below the threshold), B) a
session-VWAP band requirement (LONG only at or beyond -k sigma, SHORT
mirrored), and C) restricted RTH entry windows. Regime inputs are
precomputed over the full bar history with no lookahead (last completed
15m bar; session VWAP from completed bars only) and the gate runs before
basket ranking, so a filtered setup never consumes the per-direction
slot. ``--sweep-regime-combo`` re-runs the standalone ADX<20 and
Morning+Afternoon winners plus their pairings at ADX<20/25/30, each with
and without the 2-strike lockout + same-side-cap-1 safety guards.
``--validate-promoted`` replays the pinned promoted live configuration
(Symmetric 30/70, 0.30% SL/TP, trail off, Morning+Afternoon windows,
ADX15 < 25, 2-strike + same-side cap 1, slope filter off, static TP2)
over the cached history with Full / IS / OOS, monthly, and quarterly
breakdowns; it never writes ``settings.json``.
``--diagnose-promoted`` slices the cached May-Dec 2026 trades to count
TP1-then-stop reversals by quarter and tests two offline fixes on the
same slice: a breakeven stop after TP1 and a 15m ATR% volatility floor.
``--test-confluence`` is a read-only MNQ-only MR diagnostic: MES/M2K
bars act only as cross-market confirmation (same-direction TTF RSI
extremity + 1m EMA9 leg on the signal bar), comparing flat-3 baselines
under 3-index / 2-of-3 filters against 4- and 6-contract size boosts
on 3-index alignment. It never writes ``settings.json``.
``--session-hours-check`` is a read-only MNQ combined (both legs,
Variant B strict 3-index MR gate on) entry-hour comparison: Check A
replays the live NY windows exactly, Check B widens S2 (NY + London
02:00-05:00 CT) and S3 (full Globex excl. the 16:00-17:00 CT halt)
via an overrideable replay clock/entry windows, reporting IS/OOS/
Full Net/PF/trades/Max DD combined and per MR/Donchian leg. It never
writes ``settings.json``.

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

import numpy as np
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
from indicators import adx_series, atr_series, calculate_heikin_ashi, calculate_rsi_on_ha, ema_series
from macd_curl import alerts_from_directions, calculate_macd, macd_snapshot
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
    drawdown_limit_breached,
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
from trendline_bounce import build_structure, evaluate_symbol, latest_alerts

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
# Quarterly splicing for long fetches: CME equity-index futures list
# Mar/Jun/Sep/Dec (H/M/U/Z) expiring on the third Friday. A long
# single-contract fetch would stitch stale calendar spreads into the
# series, so the spliced fetcher walks one explicit quarterly contract
# per front-month window and switches IBKR_ROLLOVER_DAYS_BEFORE_EXPIRY
# days before expiry (one week), at that day's 17:00 CT Globex open.
# Bars are the raw traded prices of whichever contract was front;
# no roll adjustment is applied.
IBKR_ROLLOVER_DAYS_BEFORE_EXPIRY = 7
IBKR_QUARTER_MONTHS = (3, 6, 9, 12)
IBKR_QUARTER_CODES = {3: "H", 6: "M", 9: "U", 12: "Z"}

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

# --- Core sweep (--sweep-core): bracket geometry x entry selectivity. ---
# Brackets are (label, stop %, target %, trail %) with TP1 at half the
# target and TP2 at the full target, exactly as scaled_bracket_prices
# builds them. trail 0.0% disables the runner trail: after TP1+TP2 the
# runner stays on the fixed hard stop until the session flatten.
SWEEP_BRACKETS = (
    ("Tight", 0.12, 0.24, 0.12),
    ("Medium+Trail", 0.25, 0.35, 0.20),
    ("Medium", 0.25, 0.35, 0.0),
    ("Wide", 0.40, 0.50, 0.0),
    ("Symmetric", 0.30, 0.30, 0.0),
)
# RSI selectivity: points deeper than the live thresholds on each side
# (live 30/70 -> delta 5 is 25/75, delta 8 is 22/78).
SWEEP_RSI_DELTAS = (0.0, 5.0, 8.0)
# Minimum 1m 9-EMA stretch in the mean-reversion direction, in percent
# of EMA9: LONG needs price at least this far BELOW EMA9, SHORT mirrors.
SWEEP_MIN_STRETCHES = (0.0, 0.05, 0.08)
SWEEP_MIN_TRADES = 40
SWEEP_TOP_N = 15
SWEEP_PROTECTED_TOP = 5

# --- Validation (--validate-core): guard isolation on the top sweep cells. ---
# (label, bracket name from SWEEP_BRACKETS, RSI delta, min EMA9 stretch %)
VALIDATE_CELLS = (
    ("#1 Wide 22/78", "Wide", 8.0, 0.0),
    ("#2 Symmetric 25/75 s0.08", "Symmetric", 5.0, 0.08),
    ("#4 Symmetric 25/75 s0.05", "Symmetric", 5.0, 0.05),
    ("Symmetric 30/70", "Symmetric", 0.0, 0.0),
)
VALIDATE_SLOPE_MULTIPLIERS = (0.45, 0.60)
VALIDATE_WF_ARM_KEYS = (
    "baseline_static",
    "guards_no_slope_static",
    "guards_no_slope_dynamic",
    "protected_static",
)

# --- Regime sweep (--sweep-regime): three independent entry filters. ---
# Candidate cells are (label, bracket name from SWEEP_BRACKETS, RSI delta,
# min EMA9 stretch %). Both are the symmetric 0.30/0.30/0% bracket at the
# live (30/70) and stricter (25/75) RSI levels, stretch 0.
REGIME_CELLS = (
    ("Symmetric 30/70", "Symmetric", 0.0, 0.0),
    ("Symmetric 25/75", "Symmetric", 5.0, 0.0),
)
REGIME_ADX_MINUTES = 15
REGIME_ADX_THRESHOLDS = (20.0, 25.0, 30.0)
REGIME_VWAP_BANDS = (1.5, 2.0, 2.5)
# Session VWAP anchors at the RTH open (08:30 CT). The bar cache carries
# no volume, so VWAP and its sigma are equal-weighted over typical prices.
REGIME_VWAP_SESSION_START_MIN = 8 * 60 + 30
# Walk-forward boundary: IS is every session before this date, OOS from
# this date on. On the 46-session cache (2026-10-15..12-17) that is
# exactly the chronological half split (23 + 23 sessions).
REGIME_WF_BOUNDARY = date(2026, 11, 17)
# Entry-window minutes are CT minutes-of-day, inclusive at both ends
# (the same convention as trader.in_entry_window). None = no extra
# restriction beyond the live RTH entry window in decide_entry.
REGIME_MORNING_WINDOW = ((8 * 60 + 50, 11 * 60 + 30),)
REGIME_MORNING_AFTERNOON_WINDOWS = (
    (8 * 60 + 50, 11 * 60 + 30),
    (13 * 60 + 30, 14 * 60 + 45),
)
REGIME_BLOCK_TOKENS = ("SKIP_ADX_CHOP", "SKIP_VWAP_BAND", "SKIP_RTH_WINDOW")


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
    # Regime inputs at this completed minute, per symbol, attached by
    # both step builders. Absent means unavailable (warmup / zero
    # session sigma); an armed regime gate fails closed on absent values.
    adx15: dict[str, float] = field(default_factory=dict)
    vwap_z: dict[str, float] = field(default_factory=dict)
    # Last completed 15m ATR(14) as percent of its close, per symbol
    # (diagnostic volatility floor; absent fails closed when armed).
    atr15_pct: dict[str, float] = field(default_factory=dict)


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
    # Strategy source for the shared-capacity portfolio replay
    # ("mr" mean reversion / "trend" trend following); informational.
    source: str = "mr"
    # Cross-index confluence tag (--test-confluence): how many of
    # MES/MNQ/M2K aligned on the signal bar (1-3); None off-diagnostic.
    confluence_indexes: int | None = None
    # Custom exit structures (--sweep-regime-exits); "scaled" is the live
    # TP1/TP2/runner bracket. Custom modes track filled contracts in
    # ``custom_filled`` instead of the split-based stop quantity.
    custom_mode: str = "scaled"
    off_px: float = 0.0
    off_qty: int = 0
    off_done: bool = False
    runner_px: float = 0.0
    custom_filled: int = 0

    def open_qty(self) -> int:
        if self.closed:
            return 0
        if self.custom_mode != "scaled":
            return max(0, int(self.qty) - int(self.custom_filled))
        if self.trailing:
            return int(self.runner_qty)
        # Subtract the position's own leg quantities (identical to
        # stop_quantity_after_fills for the standard 1/1/1 split, and
        # correct for explicit splits like 2/1/1 or 2/2/2).
        remaining = int(self.qty)
        if self.tp1_done:
            remaining -= int(self.tp1_qty)
        if self.tp2_done:
            remaining -= int(self.tp2_qty)
        return max(0, remaining)


@dataclass
class _Pending:
    symbol: str
    side: str
    direction: str
    reference: float
    signal_time: datetime
    ema50: float | None
    # Bracket source for the shared-capacity portfolio replay.
    source: str = "mr"
    # Entry size for the --test-confluence diagnostic: total contracts
    # and explicit (TP1, TP2, runner) splits. Defaults keep every
    # existing replay at the live 1/1/1 x3 bracket.
    qty: int = REQUIRED_ORDER_QTY
    splits: tuple[int, int, int] | None = None
    confluence_indexes: int | None = None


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
    dynamic_tp2: bool = True,
    splits: tuple[int, int, int] | None = None,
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
    if dynamic_tp2 and ema50:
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
    if splits is None:
        tp1_qty, tp2_qty, runner_qty = split_take_profit_quantities(int(REQUIRED_ORDER_QTY))
    else:
        # Explicit (TP1, TP2, runner) legs for the --test-confluence
        # size-boost diagnostic (e.g. 2/1/1 x4, 2/2/2 x6); prices are
        # unchanged, only leg quantities differ from the live 1/1/1.
        try:
            tp1_qty, tp2_qty, runner_qty = (int(part) for part in splits)
        except (TypeError, ValueError):
            return None
        if tp1_qty < 0 or tp2_qty < 0 or runner_qty < 0 or tp1_qty + tp2_qty + runner_qty <= 0:
            return None
    return {
        "tick": tick,
        "tp1": float(tp1),
        "tp2": float(tp2),
        "stop": float(stop),
        "tp1_qty": tp1_qty,
        "tp2_qty": tp2_qty,
        "runner_qty": runner_qty,
    }


# --- Exit structures (--sweep-regime-exits) on the regime winner. ---
# Keys are simulate(exit_structure=...) values. "scaled" (default) is the
# live TP1(0.5x target)/TP2(1.0x)/runner-trail bracket. The custom modes
# anchor every distance off the actual fill: the stop at stop_pct, the
# off leg at off_pct, and the runner either at a fixed runner_pct target
# or trailing at a fixed trail_pct (no tighten step, no upper cap).
EXIT_STRUCTURE_SPECS = {
    "all_out": {"mode": "all_out", "off_pct": 0.30, "off_qty": 3},
    "two_off_fixed_060": {
        "mode": "fixed",
        "off_pct": 0.30,
        "off_qty": 2,
        "runner_pct": 0.60,
    },
    "two_off_fixed_090": {
        "mode": "fixed",
        "off_pct": 0.30,
        "off_qty": 2,
        "runner_pct": 0.90,
    },
    "two_off_trail_025": {
        "mode": "trail",
        "off_pct": 0.30,
        "off_qty": 2,
        "trail_pct": 0.25,
    },
    "two_off_trail_035": {
        "mode": "trail",
        "off_pct": 0.30,
        "off_qty": 2,
        "trail_pct": 0.35,
    },
}
EXIT_STRUCTURE_LABELS = {
    "all_out": "All-Out 0.30% (3 @ TP)",
    "two_off_fixed_060": "2-Off 0.30% + Fixed Runner +0.60%",
    "two_off_fixed_090": "2-Off 0.30% + Fixed Runner +0.90%",
    "two_off_trail_025": "2-Off 0.30% + Runner Trail 0.25%",
    "two_off_trail_035": "2-Off 0.30% + Runner Trail 0.35%",
}


def custom_exit_bracket(symbol: str, side: str, fill: float, stop_pct: float, spec: dict) -> dict | None:
    """Fill-anchored custom bracket for one exit structure, or None.

    Distances are percents of the fill itself, tick-rounded. The dict
    carries the scaled-bracket keys (``tp1`` = off leg, ``tp2`` = fixed
    runner target or the off leg) plus the custom-mode fields
    ``_Position`` needs.
    """
    root = SYMBOLS.get(symbol, symbol)
    tick = float(FUTURE_TICK.get(root, 0.01))
    fill = float(fill)
    if fill <= 0 or tick <= 0:
        return None
    is_buy = side == "BUY"
    stop_dollars = dollars_from_percent(fill, float(stop_pct))
    off_dollars = dollars_from_percent(fill, float(spec["off_pct"]))
    if is_buy:
        stop = round_tick(fill - stop_dollars, tick)
        off_px = round_tick(fill + off_dollars, tick)
    else:
        stop = round_tick(fill + stop_dollars, tick)
        off_px = round_tick(fill - off_dollars, tick)
    runner_px = float(off_px)
    runner_pct = spec.get("runner_pct")
    if runner_pct is not None:
        runner_dollars = dollars_from_percent(fill, float(runner_pct))
        runner_px = round_tick(fill + runner_dollars if is_buy else fill - runner_dollars, tick)
    if stop <= 0:
        return None
    if is_buy:
        geometry_ok = stop < fill < off_px and (runner_px == off_px or off_px < runner_px)
    elif runner_pct is not None:
        geometry_ok = runner_px < off_px < fill < stop
    else:
        geometry_ok = off_px < fill < stop
    if not geometry_ok:
        return None
    mode = str(spec["mode"])
    off_qty = int(spec["off_qty"])
    return {
        "tick": tick,
        "tp1": float(off_px),
        "tp2": float(runner_px),
        "stop": float(stop),
        "tp1_qty": off_qty,
        "tp2_qty": 1 if mode == "fixed" else 0,
        "runner_qty": 1 if mode == "trail" else 0,
        "custom_mode": mode,
        "off_px": float(off_px),
        "off_qty": off_qty,
        "runner_px": float(runner_px),
        "custom_trail_pct": float(spec.get("trail_pct", 0.0)),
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


def _clock(
    frames: dict[str, pd.DataFrame],
    start_min: int = REPLAY_START_MIN,
    end_min: int = REPLAY_END_MIN,
    include_weekends: bool = False,
) -> list[pd.Timestamp]:
    """Replay-clock close stamps (CT minute bounds, inclusive).

    Defaults reproduce the legacy RTH clock exactly (08:30-15:15 CT,
    Monday-Friday). ``--session-hours-check`` widens the bounds (and,
    for full Globex, includes weekend-evening minutes) so overnight
    schedules replay from the same cached 24h bars; indicator/latch
    state then advances only on the minutes inside the wider clock.
    """
    stamps: set[int] = set()
    for frame in frames.values():
        if frame is None or frame.empty:
            continue
        dates = pd.to_datetime(frame["date"], utc=True)
        closes = dates + pd.Timedelta(minutes=1)
        for stamp in closes:
            ct = stamp.tz_convert(CT)
            minute = ct.hour * 60 + ct.minute
            if int(start_min) <= minute <= int(end_min) and (include_weekends or ct.weekday() < 5):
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


def build_steps(
    frames: dict[str, pd.DataFrame],
    settings: dict,
    *,
    clock_start_min: int = REPLAY_START_MIN,
    clock_end_min: int = REPLAY_END_MIN,
    include_weekends: bool = False,
) -> list[Step]:
    """Walk the replay clock once and record qualifying alerts at each close.

    Indicator state does not depend on which guards later accept the trade,
    so one pass feeds every ablation and every optimizer cell. Indicator
    reads use the trailing ``REPLAY_WARMUP_1M_BARS`` window (see
    ``_frames_as_of_windowed``), mirroring the live 2-day subscription.
    Clock bounds default to the legacy RTH clock; the session-hours
    diagnostic widens them for London/Globex schedules.
    """
    active = coerce_settings(settings)
    book = _ReplayBook(path=Path(f"/tmp/backtest-book-{os.getpid()}.json"))
    dates_by_symbol = {
        symbol: (pd.to_datetime(frame["date"], utc=True) if frame is not None and not frame.empty else None)
        for symbol, frame in frames.items()
    }
    steps: list[Step] = []
    clock = _clock(frames, clock_start_min, clock_end_min, include_weekends)
    clock_ns = np.array([int(stamp.value) for stamp in clock], dtype=np.int64)
    regime_by_symbol = {
        symbol: _regime_clock_series(frame, clock_ns) for symbol, frame in frames.items()
    }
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
        step_adx15: dict[str, float] = {}
        step_vwap_z: dict[str, float] = {}
        step_atr15_pct: dict[str, float] = {}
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
            adx_clock, z_clock, atr_clock = regime_by_symbol.get(symbol, (None, None, None))
            if adx_clock is not None:
                adx_value = float(adx_clock[index])
                if math.isfinite(adx_value):
                    step_adx15[symbol] = adx_value
                z_value = float(z_clock[index])
                if math.isfinite(z_value):
                    step_vwap_z[symbol] = z_value
                atr_value = float(atr_clock[index])
                if math.isfinite(atr_value):
                    step_atr15_pct[symbol] = atr_value
        steps.append(
            Step(
                time=ct,
                bars=bars,
                alerts=ready,
                rows=rows,
                trend5=trend5,
                ema50=ema50,
                adx15=step_adx15,
                vwap_z=step_vwap_z,
                atr15_pct=step_atr15_pct,
            )
        )
    return steps


def _divergence_array(ha_close: np.ndarray, rsi: np.ndarray, lookback: int = 20) -> list:
    """Per-bar divergence replicating ``detect_rsi_divergence`` on each prefix.

    The live helper compares the last ``lookback`` ha_close/RSI values: the
    final bar against the first half of the window, NaN anywhere -> None.
    Vectorized over every bar index once instead of per replay minute.
    """
    out: list = [None] * len(ha_close)
    if lookback < 4 or len(ha_close) < lookback or len(rsi) < lookback:
        return out
    windows_price = np.lib.stride_tricks.sliding_window_view(ha_close, lookback)
    windows_rsi = np.lib.stride_tricks.sliding_window_view(rsi, lookback)
    half = lookback // 2
    valid = ~(np.isnan(windows_price).any(axis=1) | np.isnan(windows_rsi).any(axis=1))
    bullish = (
        valid
        & (windows_price[:, -1] < windows_price[:, :half].min(axis=1))
        & (windows_rsi[:, -1] > windows_rsi[:, :half].min(axis=1))
    )
    bearish = (
        valid
        & (windows_price[:, -1] > windows_price[:, :half].max(axis=1))
        & (windows_rsi[:, -1] < windows_rsi[:, :half].max(axis=1))
    )
    for offset in range(len(windows_price)):
        if bullish[offset]:
            out[offset + lookback - 1] = "BULLISH"
        elif bearish[offset]:
            out[offset + lookback - 1] = "BEARISH"
    return out


def _avg_range_array(highs: np.ndarray, lows: np.ndarray, lookback: int = 20) -> np.ndarray:
    """Mean of the prior ``lookback`` ranges ending before each bar (bar 0: its own range)."""
    ranges = highs - lows
    count = len(ranges)
    if count == 0:
        return np.empty(0, dtype=float)
    cumulative = np.concatenate(([0.0], np.cumsum(ranges)))
    index = np.arange(count)
    start = np.maximum(0, index - int(lookback))
    window = np.maximum(index - start, 1)
    averaged = (cumulative[index] - cumulative[start]) / window
    averaged[0] = ranges[0]
    return averaged


def _session_vwap_z_series(frame_1m: pd.DataFrame) -> np.ndarray:
    """Per-bar session-VWAP z-scores from completed 1m bars.

    The session anchors at 08:30 CT each Chicago date; earlier bars and
    prior dates never enter the cumulative. The cache carries no volume,
    so VWAP is the equal-weighted mean of typical prices
    ``(high + low + close) / 3`` and sigma is the matching population
    standard deviation. ``z[i] = (close[i] - VWAP[i]) / sigma[i]`` over
    bars up to and including ``i``; NaN before the session open, on the
    first session bar, and whenever sigma is zero.
    """
    highs = frame_1m["high"].to_numpy(dtype=float)
    lows = frame_1m["low"].to_numpy(dtype=float)
    closes = frame_1m["close"].to_numpy(dtype=float)
    count = len(closes)
    zscores = np.full(count, np.nan)
    if count == 0:
        return zscores
    stamps = pd.to_datetime(frame_1m["date"], utc=True).dt.tz_convert(CT)
    minutes = (stamps.dt.hour * 60 + stamps.dt.minute).to_numpy(dtype=np.int64)
    days = np.array([day.toordinal() for day in stamps.dt.date], dtype=np.int64)
    typical = (highs + lows + closes) / 3.0
    current_day = None
    bar_count = 0
    total = 0.0
    total_sq = 0.0
    for index in range(count):
        day = int(days[index])
        if day != current_day:
            current_day = day
            bar_count = 0
            total = 0.0
            total_sq = 0.0
        if int(minutes[index]) < REGIME_VWAP_SESSION_START_MIN:
            continue
        price = float(typical[index])
        bar_count += 1
        total += price
        total_sq += price * price
        if bar_count < 2:
            continue
        vwap = total / bar_count
        variance = total_sq / bar_count - vwap * vwap
        if variance > 0:
            zscores[index] = (float(closes[index]) - vwap) / math.sqrt(variance)
    return zscores


def _regime_clock_series(
    frame_1m: pd.DataFrame | None, clock_ns: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ADX15, session-VWAP z, ATR15%) aligned to the replay clock, no lookahead.

    ADX and ATR% come from the last completed 15m bar at each clock
    minute (``resample_ohlc`` buckets + Wilder ADX(14)/ATR(14); ATR%
    is ATR as a percent of that bar's close); the z-score comes
    from the 1m bar closing exactly at the clock minute. Unavailable
    values stay NaN.
    """
    size = len(clock_ns)
    adx_clock = np.full(size, np.nan)
    z_clock = np.full(size, np.nan)
    atr_clock = np.full(size, np.nan)
    if frame_1m is None or getattr(frame_1m, "empty", True) or size == 0:
        return adx_clock, z_clock, atr_clock
    frame15 = resample_ohlc(frame_1m, REGIME_ADX_MINUTES)
    if frame15 is not None and not frame15.empty:
        adx = np.asarray(
            adx_series(frame15["high"], frame15["low"], frame15["close"], 14),
            dtype=float,
        )
        atr_values = np.asarray(
            atr_series(frame15["high"], frame15["low"], frame15["close"], 14),
            dtype=float,
        )
        closes15_values = frame15["close"].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            atr_pct = np.where(closes15_values > 0, atr_values / closes15_values * 100.0, np.nan)
        opens15 = (
            pd.to_datetime(frame15["date"], utc=True)
            .to_numpy(dtype="datetime64[ns]")
            .astype(np.int64)
        )
        closes15 = opens15 + int(REGIME_ADX_MINUTES) * 60 * 1_000_000_000
        idx15 = np.searchsorted(closes15, clock_ns, side="right") - 1
        ok = idx15 >= 0
        if ok.any():
            adx_clock[ok] = adx[idx15[ok]]
            atr_clock[ok] = atr_pct[idx15[ok]]
    zscores = _session_vwap_z_series(frame_1m)
    opens1 = (
        pd.to_datetime(frame_1m["date"], utc=True)
        .to_numpy(dtype="datetime64[ns]")
        .astype(np.int64)
    )
    targets = clock_ns - 60 * 1_000_000_000
    positions = np.searchsorted(opens1, targets)
    in_range = positions < len(opens1)
    exact = np.full(size, -1, dtype=np.int64)
    hits = np.zeros(size, dtype=bool)
    hits[in_range] = opens1[positions[in_range]] == targets[in_range]
    exact[hits] = positions[hits]
    found = exact >= 0
    if found.any():
        z_clock[found] = zscores[exact[found]]
    return adx_clock, z_clock, atr_clock


def regime_block_reason(
    *,
    direction: str | None,
    minute_of_day: int,
    adx15: float | None,
    vwap_z: float | None,
    adx_max: float | None = None,
    vwap_band: float | None = None,
    entry_windows: tuple[tuple[int, int], ...] | None = None,
    atr15_pct: float | None = None,
    atr15_min_pct: float | None = None,
) -> str | None:
    """Regime gate for one alert; None allows, else the SKIP token.

    Precedence is window, then ADX, then ATR floor, then VWAP (block
    counts only, the filters are tested independently). Windows are
    CT minutes-of-day inclusive at both ends. The ADX gate allows only
    strictly below ``adx_max``; the volatility floor allows only at or
    above ``atr15_min_pct`` (15m ATR% of close). The VWAP band is
    directional: LONG needs ``z <= -band``, SHORT mirrors. Unavailable
    ADX/z/ATR fails closed.
    """
    if entry_windows is not None:
        minute = int(minute_of_day)
        if not any(int(start) <= minute <= int(end) for start, end in entry_windows):
            return "SKIP_RTH_WINDOW"
    if adx_max is not None:
        if adx15 is None or not math.isfinite(float(adx15)) or not float(adx15) < float(adx_max):
            return "SKIP_ADX_CHOP"
    if atr15_min_pct is not None:
        if (
            atr15_pct is None
            or not math.isfinite(float(atr15_pct))
            or float(atr15_pct) < float(atr15_min_pct)
        ):
            return "SKIP_ATR_LOWVOL"
    if vwap_band is not None:
        if vwap_z is None or not math.isfinite(float(vwap_z)):
            return "SKIP_VWAP_BAND"
        band = float(vwap_band)
        z_value = float(vwap_z)
        if direction == "LONG" and z_value <= -band:
            return None
        if direction == "SHORT" and z_value >= band:
            return None
        return "SKIP_VWAP_BAND"
    return None


class _FastReadings:
    """Full-history indicator series per symbol/TF for fast sweep step building.

    ``build_steps`` re-runs ``signals.evaluate_frame`` on a trailing
    1,500-bar window every replay minute, which costs tens of minutes on
    the 46-session cache. These series are computed once over the whole
    loaded history with the same indicator functions; Wilder/EMA seeds
    decay over the warmup, so readings at a given completed bar match the
    windowed path to float dust after warmup. Only the master-entry
    latch depends on the RSI thresholds, so ``steps_for`` replays just
    the book per RSI level. Falls back/raises on non-finite bars (the
    Heikin-Ashi helper refuses those), where callers use ``build_steps``.
    """

    def __init__(
        self,
        frames: dict[str, pd.DataFrame],
        *,
        clock_start_min: int | None = None,
        clock_end_min: int | None = None,
        include_weekends: bool = False,
    ):
        self.frames = frames
        self.clock = _clock(
            frames,
            REPLAY_START_MIN if clock_start_min is None else int(clock_start_min),
            REPLAY_END_MIN if clock_end_min is None else int(clock_end_min),
            include_weekends,
        )
        if not self.clock:
            raise ValueError("no replay clock minutes")
        self.clock_ct = [_to_ct(stamp) for stamp in self.clock]
        self.clock_ns = np.array([int(stamp.value) for stamp in self.clock], dtype=np.int64)
        self.symbols: dict[str, dict | None] = {}
        for symbol in SYMBOLS:
            frame_1m = frames.get(symbol)
            if frame_1m is None or getattr(frame_1m, "empty", True):
                self.symbols[symbol] = None
                continue
            per_tf: dict[int, dict] = {}
            for minutes in TIMEFRAMES:
                tf_frame = frame_1m if minutes == 1 else resample_ohlc(frame_1m, minutes)
                if tf_frame is None or getattr(tf_frame, "empty", True):
                    raise ValueError(f"empty {minutes}m frame for {symbol}")
                per_tf[minutes] = self._precompute(tf_frame, minutes)
            idx = {
                minutes: np.searchsorted(per_tf[minutes]["close_ns"], self.clock_ns, side="right") - 1
                for minutes in TIMEFRAMES
            }
            opens_1m = per_tf[1]["opens_ns"]
            targets = self.clock_ns - 60 * 1_000_000_000
            positions = np.searchsorted(opens_1m, targets)
            exact = np.full(len(self.clock), -1, dtype=np.int64)
            in_range = positions < len(opens_1m)
            hit = np.zeros(len(self.clock), dtype=bool)
            hit[in_range] = opens_1m[positions[in_range]] == targets[in_range]
            exact[hit] = positions[hit]
            idx_at_1m = {
                minutes: np.searchsorted(
                    per_tf[minutes]["close_ns"], per_tf[1]["close_ns"], side="right"
                )
                - 1
                for minutes in (3, 5)
            }
            adx15_clock, vwap_z_clock, atr15_clock = _regime_clock_series(frame_1m, self.clock_ns)
            self.symbols[symbol] = {
                "tf": per_tf,
                "idx": idx,
                "exact1": exact,
                "idx_at_1m": idx_at_1m,
                "frame1": frame_1m,
                "adx15_clock": adx15_clock,
                "vwap_z_clock": vwap_z_clock,
                "atr15_clock": atr15_clock,
            }

    @staticmethod
    def _precompute(frame: pd.DataFrame, minutes: int) -> dict:
        opens_ns = (
            pd.to_datetime(frame["date"], utc=True).to_numpy(dtype="datetime64[ns]").astype(np.int64)
        )
        highs = frame["high"].to_numpy(dtype=float)
        lows = frame["low"].to_numpy(dtype=float)
        closes = frame["close"].to_numpy(dtype=float)
        opens = frame["open"].to_numpy(dtype=float)
        if not (
            np.isfinite(opens).all()
            and np.isfinite(highs).all()
            and np.isfinite(lows).all()
            and np.isfinite(closes).all()
        ):
            raise ValueError("non-finite OHLC bars")
        rsi_series = calculate_rsi_on_ha(frame)
        ha = calculate_heikin_ashi(frame)
        if rsi_series is None or ha is None:
            raise ValueError("indicator warmup unavailable")
        rsi = rsi_series.to_numpy(dtype=float)
        study = calculate_macd(frame)
        count = len(frame)
        if study is None:
            macd = signal = histogram = np.full(count, np.nan)
        else:
            macd = study["macd"].to_numpy(dtype=float)
            signal = study["signal"].to_numpy(dtype=float)
            histogram = study["histogram"].to_numpy(dtype=float)
        ema20 = slope = atr = None
        if minutes == 5:
            ema20 = np.asarray(ema_series(closes, 20), dtype=float)
            slope = np.full(count, np.nan)
            if count > 3:
                slope[3:] = (ema20[3:] - ema20[:-3]) / 3.0
            atr = np.asarray(atr_series(highs, lows, closes, 14), dtype=float)
        return {
            "frame": frame,
            "dates": list(frame["date"]),
            "opens_ns": opens_ns,
            "close_ns": opens_ns + int(minutes) * 60 * 1_000_000_000,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "rsi": rsi,
            "ema9": np.asarray(ema_series(closes, 9), dtype=float),
            "ema50": np.asarray(ema_series(closes, 50), dtype=float),
            "ema20": ema20,
            "slope": slope,
            "atr": atr,
            "avg_range": _avg_range_array(highs, lows),
            "divergence": _divergence_array(ha["ha_close"].to_numpy(dtype=float), rsi),
            "macd": macd,
            "signal": signal,
            "histogram": histogram,
        }

    @staticmethod
    def _reading(data: dict | None, minutes: int, index: int) -> dict | None:
        """``evaluate_frame``-shaped reading at a completed bar index, or None."""
        if data is None or index < 0:
            return None
        tf = data["tf"][minutes]
        if index >= len(tf["rsi"]):
            return None
        rsi_value = float(tf["rsi"][index])
        if not math.isfinite(rsi_value):
            return None

        def _opt(array) -> float | None:
            if array is None or index >= len(array):
                return None
            value = float(array[index])
            return value if math.isfinite(value) else None

        ema20_5m = slope_5m = atr_5m = None
        if minutes == 5:
            trio = (_opt(tf["ema20"]), _opt(tf["slope"]), _opt(tf["atr"]))
            if all(value is not None for value in trio):
                ema20_5m, slope_5m, atr_5m = trio
        close = float(tf["close"][index])
        open_price = float(tf["open"][index])
        return {
            "rsi": rsi_value,
            "bar": tf["dates"][index],
            "close": close,
            "forming": False,
            "ema20_5m": ema20_5m,
            "ema20_slope_5m": slope_5m,
            "atr14_5m": atr_5m,
            "divergence": tf["divergence"][index],
            "bars": index + 1,
            "ema9": _opt(tf["ema9"]),
            "ema50": _opt(tf["ema50"]),
            "open": open_price,
            "high": float(tf["high"][index]),
            "low": float(tf["low"][index]),
            "trigger_range": float(tf["high"][index]) - float(tf["low"][index]),
            "trigger_move": close - open_price,
            "avg_range": _opt(tf["avg_range"]),
        }

    @staticmethod
    def _macd_snapshot_fast(data: dict | None, minutes: int, index: int) -> dict | None:
        """``macd_snapshot`` at a completed bar (never forming in replay), or None."""
        if data is None or index < 2:
            return None
        tf = data["tf"][minutes]
        if index >= len(tf["macd"]):
            return None

        def _at(array, offset: int) -> float:
            return float(array[index - offset])

        row = {
            "bar": tf["dates"][index],
            "close": _at(tf["close"], 0),
            "macd": _at(tf["macd"], 0),
            "signal": _at(tf["signal"], 0),
            "histogram": _at(tf["histogram"], 0),
            "prev_macd": _at(tf["macd"], 1),
            "prev2_macd": _at(tf["macd"], 2),
            "prev_histogram": _at(tf["histogram"], 1),
            "prev2_histogram": _at(tf["histogram"], 2),
        }
        if not all(math.isfinite(value) for key, value in row.items() if key != "bar"):
            return None
        return row

    @staticmethod
    def _direction_runs(data: dict, oversold: float, overbought: float):
        """Per-1m-bar TTF codes (1 LONG, 2 SHORT, 0 none) and trailing run starts."""
        tf = data["tf"]
        rsi_1m = tf[1]["rsi"]

        def _at(minutes: int) -> np.ndarray:
            indices = data["idx_at_1m"][minutes]
            values = np.full(len(indices), np.nan)
            ok = indices >= 0
            values[ok] = tf[minutes]["rsi"][indices[ok]]
            return values

        rsi_3m = _at(3)
        rsi_5m = _at(5)
        finite = np.isfinite(rsi_1m) & np.isfinite(rsi_3m) & np.isfinite(rsi_5m)
        long = finite & (rsi_1m <= oversold) & (rsi_3m <= oversold) & (rsi_5m <= oversold)
        short = finite & (rsi_1m >= overbought) & (rsi_3m >= overbought) & (rsi_5m >= overbought)
        both = long & short
        codes = np.zeros(len(rsi_1m), dtype=np.int64)
        codes[long & ~both] = 1
        codes[short & ~both] = 2
        run_start = np.full(len(rsi_1m), -1, dtype=np.int64)
        current = 0
        start = -1
        for bar_index, code in enumerate(codes.tolist()):
            if code == 0:
                current = 0
                start = -1
                continue
            if code != current or start < 0:
                current = code
                start = bar_index
            run_start[bar_index] = start
        return codes, run_start

    @staticmethod
    def _trend_alerts_fast(symbol: str, data: dict | None, clock_index: int, directions: list, run) -> list:
        """Trendline bounce alerts via the live structure helpers on a recent slice.

        The episode start comes from the precomputed per-bar direction run;
        the slice keeps at least 400 bars of ATR warmup before the read bar
        (the windowed path seeds Wilder ATR over its trailing window).
        """
        if data is None or run is None:
            return []
        codes, run_start = run
        bar_index = int(data["idx"][1][clock_index])
        if bar_index < 0 or bar_index >= len(codes):
            return []
        code = int(codes[bar_index])
        if code == 0:
            return []
        direction = "LONG" if code == 1 else "SHORT"
        if direction not in directions:
            return []
        start_index = int(run_start[bar_index])
        if start_index < 0:
            return []
        episode_ns = int(data["tf"][1]["opens_ns"][start_index]) + 60 * 1_000_000_000
        slice_start = max(0, min(start_index - 15, bar_index - 400))
        frame_slice = data["frame1"].iloc[slice_start : bar_index + 1]
        try:
            structure = build_structure(frame_slice, direction, episode_ns)
            if not structure:
                return []
            return latest_alerts(symbol, structure, frame_slice) or []
        except Exception:
            return []

    def steps_for(self, settings: dict) -> list[Step]:
        """Replay the master-entry latch at ``settings`` thresholds over the clock."""
        active = coerce_settings(settings)
        oversold_level = float(active["RSI_OVERSOLD"])
        overbought_level = float(active["RSI_OVERBOUGHT"])
        runs = {
            symbol: (self._direction_runs(data, oversold_level, overbought_level) if data else None)
            for symbol, data in self.symbols.items()
        }
        book = _ReplayBook(path=Path(f"/tmp/backtest-book-{os.getpid()}.json"))
        steps: list[Step] = []
        last_day = None
        total = len(self.clock_ct)
        for clock_index, ct in enumerate(self.clock_ct):
            if last_day != ct.date():
                last_day = ct.date()
                print(
                    f"replaying {last_day.isoformat()} ({clock_index + 1}/{total} minutes, "
                    f"RSI {oversold_level:g}/{overbought_level:g})",
                    flush=True,
                )
            readings_by_symbol: dict[str, dict] = {}
            for symbol in SYMBOLS:
                data = self.symbols.get(symbol)
                readings_by_symbol[symbol] = {
                    minutes: (
                        self._reading(data, minutes, int(data["idx"][minutes][clock_index]))
                        if data
                        else None
                    )
                    for minutes in TIMEFRAMES
                }
            alerts: list[dict] = []
            rows: list[dict] = []
            macd_alerts: list[dict] = []
            trend_alerts: list[dict] = []
            for symbol in SYMBOLS:
                readings = readings_by_symbol[symbol]
                directions = ttf_directions(readings, oversold_level, overbought_level)
                labels: list[str] = []
                if symbol in TRADE_SYMBOLS and "LONG" in directions:
                    labels.append("TTF OVERSOLD")
                    alerts.append(
                        _alert(symbol, "TTF OVERSOLD", "1/3/5", "HA-RSI oversold on 1m, 3m, and 5m", "LONG", readings_by_symbol, 1)
                    )
                    for minutes in TIMEFRAMES:
                        reading = readings[minutes]
                        if reading and reading["divergence"] == "BULLISH":
                            labels.append(f"BULLISH {minutes}m")
                            alerts.append(
                                _alert(symbol, "BULLISH DIVERGENCE", minutes, "TTF oversold + bullish divergence on ha_close", "LONG", readings_by_symbol, minutes)
                            )
                if symbol in TRADE_SYMBOLS and "SHORT" in directions:
                    labels.append("TTF OVERBOUGHT")
                    alerts.append(
                        _alert(symbol, "TTF OVERBOUGHT", "1/3/5", "HA-RSI overbought on 1m, 3m, and 5m", "SHORT", readings_by_symbol, 1)
                    )
                    for minutes in TIMEFRAMES:
                        reading = readings[minutes]
                        if reading and reading["divergence"] == "BEARISH":
                            labels.append(f"BEARISH {minutes}m")
                            alerts.append(
                                _alert(symbol, "BEARISH DIVERGENCE", minutes, "TTF overbought + bearish divergence on ha_close", "SHORT", readings_by_symbol, minutes)
                            )
                one = readings.get(1)
                five = readings.get(5)
                rows.append(
                    {
                        "symbol": symbol,
                        "rsi": {m: None if readings[m] is None else readings[m]["rsi"] for m in TIMEFRAMES},
                        "bar": {m: None if readings[m] is None else readings[m]["bar"] for m in TIMEFRAMES},
                        "close": {m: None if readings[m] is None else readings[m]["close"] for m in TIMEFRAMES},
                        "ema9": {m: None if readings[m] is None else readings[m].get("ema9") for m in TIMEFRAMES},
                        "ema50": {m: None if readings[m] is None else readings[m].get("ema50") for m in TIMEFRAMES},
                        "ema50_1m": None if one is None else one.get("ema50"),
                        "ema20_5m": None if five is None else five.get("ema20_5m"),
                        "ema20_slope_5m": None if five is None else five.get("ema20_slope_5m"),
                        "atr14_5m": None if five is None else five.get("atr14_5m"),
                        "avg_range": {m: None if readings[m] is None else readings[m].get("avg_range") for m in TIMEFRAMES},
                        "trigger_range": {m: None if readings[m] is None else readings[m].get("trigger_range") for m in TIMEFRAMES},
                        "trigger_move": {m: None if readings[m] is None else readings[m].get("trigger_move") for m in TIMEFRAMES},
                        "bars": {m: 0 if readings[m] is None else readings[m]["bars"] for m in TIMEFRAMES},
                        "signal": ", ".join(labels),
                    }
                )
                if symbol in TRADE_SYMBOLS and directions:
                    data = self.symbols.get(symbol)
                    snapshots = {
                        m: (
                            self._macd_snapshot_fast(data, m, int(data["idx"][m][clock_index]))
                            if data
                            else None
                        )
                        for m in TIMEFRAMES
                    }
                    macd_alerts.extend(alerts_from_directions(symbol, directions, snapshots))
                    trend_alerts.extend(
                        self._trend_alerts_fast(symbol, data, clock_index, directions, runs.get(symbol))
                    )
            advance_book(book, rows, alerts, macd_alerts, trend_alerts, active, ct)
            ready = qualifying_alerts(alerts, entry_views(book))
            trend5: dict[str, dict] = {}
            ema50: dict[str, float] = {}
            bars: dict[str, Bar] = {}
            step_adx15: dict[str, float] = {}
            step_vwap_z: dict[str, float] = {}
            step_atr15_pct: dict[str, float] = {}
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
                data = self.symbols.get(symbol)
                if data:
                    exact_index = int(data["exact1"][clock_index])
                    if exact_index >= 0:
                        tf1 = data["tf"][1]
                        bars[symbol] = Bar(
                            float(tf1["open"][exact_index]),
                            float(tf1["high"][exact_index]),
                            float(tf1["low"][exact_index]),
                            float(tf1["close"][exact_index]),
                        )
                    adx_value = float(data["adx15_clock"][clock_index])
                    if math.isfinite(adx_value):
                        step_adx15[symbol] = adx_value
                    z_value = float(data["vwap_z_clock"][clock_index])
                    if math.isfinite(z_value):
                        step_vwap_z[symbol] = z_value
                    atr_value = float(data["atr15_clock"][clock_index])
                    if math.isfinite(atr_value):
                        step_atr15_pct[symbol] = atr_value
            steps.append(
                Step(
                    time=ct,
                    bars=bars,
                    alerts=ready,
                    rows=rows,
                    trend5=trend5,
                    ema50=ema50,
                    adx15=step_adx15,
                    vwap_z=step_vwap_z,
                    atr15_pct=step_atr15_pct,
                )
            )
        return steps


def build_steps_fast(
    frames: dict[str, pd.DataFrame],
    settings: dict,
    *,
    clock_start_min: int | None = None,
    clock_end_min: int | None = None,
    include_weekends: bool = False,
) -> list[Step]:
    """``build_steps`` equivalent over precomputed full-history readings (sweep path)."""
    return _FastReadings(
        frames,
        clock_start_min=clock_start_min,
        clock_end_min=clock_end_min,
        include_weekends=include_weekends,
    ).steps_for(settings)


def build_sweep_steps(
    frames: dict[str, pd.DataFrame],
    base_settings: dict,
    deltas=None,
    *,
    clock_start_min: int | None = None,
    clock_end_min: int | None = None,
    include_weekends: bool = False,
) -> dict[float, list[Step]]:
    """Steps per sweep RSI delta; fast readings once, slow replay only as fallback.

    Clock bounds default to the legacy RTH clock; the session-hours
    diagnostic widens them per schedule (both fast and fallback paths).
    """
    try:
        readings: _FastReadings | None = _FastReadings(
            frames,
            clock_start_min=clock_start_min,
            clock_end_min=clock_end_min,
            include_weekends=include_weekends,
        )
    except Exception as exc:
        print(f"fast sweep readings unavailable ({exc}); falling back to per-level replay", flush=True)
        readings = None
    levels = SWEEP_RSI_DELTAS if deltas is None else tuple(float(level) for level in deltas)
    steps_by_delta: dict[float, list[Step]] = {}
    for delta in levels:
        delta_settings = sweep_settings(base_settings, float(delta))
        steps_by_delta[float(delta)] = (
            readings.steps_for(delta_settings)
            if readings is not None
            else build_steps(
                frames,
                delta_settings,
                clock_start_min=REPLAY_START_MIN if clock_start_min is None else int(clock_start_min),
                clock_end_min=REPLAY_END_MIN if clock_end_min is None else int(clock_end_min),
                include_weekends=include_weekends,
            )
        )
    return steps_by_delta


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
        "source": getattr(pos, "source", "mr"),
        "status": "CLOSED",
        "entry_price": pos.entry_price,
        "entry_time": pos.entry_time.isoformat(),
        "closed_at": when.isoformat(),
        "quantity": pos.qty,
        "pnl": pos.realized,
        "legs": list(pos.legs),
    }
    if getattr(pos, "confluence_indexes", None) is not None:
        trade["confluence_indexes"] = int(pos.confluence_indexes)
    closed.append(trade)
    return trade


def _manage_bar_custom(pos: _Position, bar: Bar, when: datetime, per_contract: float, slippage_ticks: int) -> list[tuple[datetime, float]]:
    """One bar for a custom exit structure (see EXIT_STRUCTURE_SPECS).

    The stop wins same-bar ties (same convention as the scaled path):
    the initial stop before the off leg fills, the breakeven runner
    stop afterwards. Trail exits start the bar after the off leg arms
    them, at a fixed trail distance (no tighten step, no upper cap).
    """
    events: list[tuple[datetime, float]] = []
    if pos.trailing:
        if _stop_touched(pos.side, bar, pos.trail_stop):
            qty = pos.open_qty()
            if qty > 0:
                price = _stop_fill_price(pos.side, bar, pos.trail_stop, pos.tick, slippage_ticks)
                events.append(_book_leg(pos, "RUNNER", price, qty, when, per_contract))
                pos.custom_filled += qty
            pos.closed = True
            return events
        favorable = bar.high if pos.side == "BUY" else bar.low
        if pos.side == "BUY":
            pos.best_price = max(pos.best_price, favorable)
        else:
            pos.best_price = min(pos.best_price, favorable)
        amount = trailing_amount(pos.entry_price, pos.trail_pct, pos.tick)
        pos.trail_stop = next_trailing_stop(pos.side, pos.trail_stop, pos.best_price, amount, pos.tick)
        return events
    stop_px = pos.stop
    if pos.off_done and pos.custom_mode == "fixed":
        stop_px = breakeven_price(pos.entry_price, pos.tick)
    if _stop_touched(pos.side, bar, stop_px):
        qty = pos.open_qty()
        if qty > 0:
            price = _stop_fill_price(pos.side, bar, stop_px, pos.tick, slippage_ticks)
            events.append(_book_leg(pos, "STOP", price, qty, when, per_contract))
            pos.custom_filled += qty
        pos.closed = True
        return events
    if not pos.off_done and _target_touched(pos.side, bar, pos.off_px):
        kind = "TP" if pos.custom_mode == "all_out" else "TP1"
        events.append(_book_leg(pos, kind, pos.off_px, int(pos.off_qty), when, per_contract))
        pos.custom_filled += int(pos.off_qty)
        pos.off_done = True
        if pos.custom_mode == "all_out":
            pos.closed = True
            return events
        if pos.custom_mode == "trail":
            pos.trailing = True
            pos.trail_stop = breakeven_price(pos.entry_price, pos.tick)
            pos.best_price = pos.entry_price
            return events
    if pos.custom_mode == "fixed" and pos.off_done and _target_touched(pos.side, bar, pos.runner_px):
        qty = pos.open_qty()
        if qty > 0:
            events.append(_book_leg(pos, "TP2", pos.runner_px, qty, when, per_contract))
            pos.custom_filled += qty
        pos.closed = True
    return events


def _manage_bar(
    pos: _Position,
    bar: Bar,
    when: datetime,
    per_contract: float,
    slippage_ticks: int,
    breakeven_after_tp1: bool = False,
) -> list[tuple[datetime, float]]:
    """Apply one completed bar to an open position. Returns cashflow events.

    ``breakeven_after_tp1`` (diagnostic Fix A) tightens the fixed stop
    to entry breakeven once TP1 has filled, effective on the next bar
    (the stop check for the TP1 bar itself already ran). Only ever
    tightens; the initial stop is never loosened.
    """
    if pos.closed:
        return []
    if pos.custom_mode != "scaled":
        return _manage_bar_custom(pos, bar, when, per_contract, slippage_ticks)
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
        if breakeven_after_tp1 and pos.tp1_done:
            be_price = breakeven_price(pos.entry_price, pos.tick)
            if pos.side == "BUY":
                pos.stop = max(float(pos.stop), float(be_price))
            else:
                pos.stop = min(float(pos.stop), float(be_price))
        if pos.trail_pct > 0 and trailing_allowed(pos.qty, pos.tp1_done, pos.tp2_done) and pos.open_qty() > 0:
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


def ema9_stretch_pct(direction: str | None, reference, ema9_value) -> float | None:
    """1m EMA9 stretch in the mean-reversion direction, in percent of EMA9.

    LONG measures how far price sits below EMA9, SHORT mirrors above it.
    None when either input is unusable (callers fail open, like the live
    extension guard).
    """
    try:
        reference_price = float(reference)
        ema_value = float(ema9_value)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(reference_price) and math.isfinite(ema_value)) or ema_value <= 0:
        return None
    if direction == "LONG":
        return (ema_value - reference_price) / ema_value * 100.0
    if direction == "SHORT":
        return (reference_price - ema_value) / ema_value * 100.0
    return None


def simulate(
    steps: list[Step],
    settings: dict,
    guards: GuardMode,
    *,
    commission: float = DEFAULT_COMMISSION_PER_CONTRACT,
    slippage_ticks: int = DEFAULT_SLIPPAGE_TICKS,
    stop_pct: float | None = None,
    target_pct: float | None = None,
    trail_pct: float | None = None,
    dynamic_tp2: bool = True,
    min_ema9_stretch_pct: float = 0.0,
    adx_max: float | None = None,
    vwap_band: float | None = None,
    entry_windows: tuple[tuple[int, int], ...] | None = None,
    exit_structure: str = "scaled",
    breakeven_after_tp1: bool = False,
    atr15_min_pct: float | None = None,
) -> RunResult:
    """Execute ``steps`` under one guard mode. Pure: no sockets, no files.

    ``stop_pct`` / ``target_pct`` / ``trail_pct`` override the settings
    bracket for this run only (``trail_pct=0`` disables the runner trail
    instead of falling back to the settings default, which settings
    validation would otherwise restore). ``dynamic_tp2=False`` holds TP2
    at the static full target; ``min_ema9_stretch_pct`` requires the
    minimum 1m EMA9 stretch (see :func:`ema9_stretch_pct`) before entry.
    ``adx_max`` / ``vwap_band`` / ``entry_windows`` arm the regime gate
    (see :func:`regime_block_reason`); all default off.
    ``exit_structure`` selects a custom exit bracket
    (:data:`EXIT_STRUCTURE_SPECS`) instead of the scaled TP1/TP2/runner
    bracket; ``"scaled"`` (default) is unchanged live behaviour.
    ``breakeven_after_tp1`` tightens the fixed stop to entry breakeven
    once TP1 fills (scaled path only, diagnostic Fix A);
    ``atr15_min_pct`` arms the 15m ATR% volatility floor in the regime
    gate (diagnostic Fix B). Both default off.
    """
    active = coerce_settings(settings)
    eff_stop_pct = float(active["STOP_LOSS_PCT"]) if stop_pct is None else float(stop_pct)
    eff_target_pct = float(active["TAKE_PROFIT_PCT"]) if target_pct is None else float(target_pct)
    eff_trail_pct = float(active["TRAIL_PCT"]) if trail_pct is None else float(trail_pct)
    if exit_structure != "scaled" and exit_structure not in EXIT_STRUCTURE_SPECS:
        raise ValueError(f"unknown exit structure: {exit_structure}")
    exit_spec = EXIT_STRUCTURE_SPECS.get(exit_structure) if exit_structure != "scaled" else None
    blocks = {token: 0 for token in (*GUARD_TOKENS, *REGIME_BLOCK_TOKENS)}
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
            bracket = (
                anchor_bracket(
                    symbol,
                    order.side,
                    order.reference,
                    fill,
                    order.ema50,
                    eff_stop_pct,
                    eff_target_pct,
                    dynamic_tp2=dynamic_tp2,
                )
                if exit_spec is None
                else custom_exit_bracket(symbol, order.side, fill, eff_stop_pct, exit_spec)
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
                stop_pct=eff_stop_pct,
                trail_pct=float(bracket["custom_trail_pct"]) if "custom_trail_pct" in bracket else eff_trail_pct,
                realized=-entry_fee,
                custom_mode=str(bracket.get("custom_mode", "scaled")),
                off_px=float(bracket.get("off_px", 0.0)),
                off_qty=int(bracket.get("off_qty", 0)),
                runner_px=float(bracket.get("runner_px", 0.0)),
            )

        for symbol, pos in list(positions.items()):
            bar = step.bars.get(symbol)
            if bar is None or pos.closed:
                continue
            events = _manage_bar(
                pos,
                bar,
                step.time,
                commission,
                slippage_ticks,
                breakeven_after_tp1=breakeven_after_tp1,
            )
            _remember(events)
            if pos.closed:
                _finish(pos, step.time)
                positions.pop(symbol, None)
                continue
            ema = step.ema50.get(symbol)
            if pos.custom_mode == "scaled" and dynamic_tp2 and ema and not pos.tp2_done and not pos.trailing:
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
                min_ema9_stretch_pct=min_ema9_stretch_pct,
                adx_max=adx_max,
                vwap_band=vwap_band,
                entry_windows=entry_windows,
                atr15_min_pct=atr15_min_pct,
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
    min_ema9_stretch_pct: float = 0.0,
    adx_max: float | None = None,
    vwap_band: float | None = None,
    entry_windows: tuple[tuple[int, int], ...] | None = None,
    atr15_min_pct: float | None = None,
) -> None:
    if not step.alerts:
        return
    alerts_for_basket = step.alerts
    if (
        adx_max is not None
        or vwap_band is not None
        or entry_windows is not None
        or atr15_min_pct is not None
    ):
        # Regime gate runs before basket ranking, so a filtered setup
        # never consumes the per-direction slot it would have lost on.
        minute = _minute_of(step.time)
        adx15_by_symbol = getattr(step, "adx15", {}) or {}
        vwap_z_by_symbol = getattr(step, "vwap_z", {}) or {}
        atr15_by_symbol = getattr(step, "atr15_pct", {}) or {}
        eligible: list[dict] = []
        for alert in step.alerts:
            parsed = intent_from_alert(alert)
            if parsed is None:
                eligible.append(alert)
                continue
            symbol, side = parsed
            reason = regime_block_reason(
                direction="LONG" if side == "BUY" else "SHORT",
                minute_of_day=minute,
                adx15=adx15_by_symbol.get(symbol),
                vwap_z=vwap_z_by_symbol.get(symbol),
                adx_max=adx_max,
                vwap_band=vwap_band,
                entry_windows=entry_windows,
                atr15_pct=atr15_by_symbol.get(symbol),
                atr15_min_pct=atr15_min_pct,
            )
            if reason is not None:
                blocks[reason] = blocks.get(reason, 0) + 1
                continue
            eligible.append(alert)
        alerts_for_basket = eligible
        if not alerts_for_basket:
            return
    counts = {"LONG": 0, "SHORT": 0}
    for pos in positions.values():
        counts[pos.direction] = counts.get(pos.direction, 0) + 1
    for order in pending.values():
        counts[order.direction] = counts.get(order.direction, 0) + 1
    selected, skipped = select_basket_candidates(
        alerts_for_basket,
        step.rows,
        settings,
        open_side_counts=counts,
        max_same_side=guards.max_same_side,
    )
    for _skip in skipped:
        blocks["SKIP_BASKET_RANK"] += 1
    daily = _daily_mark(positions, step, daily_realized)
    concurrent = len(positions) + len(pending)
    rows_by_symbol = {
        str(row.get("symbol") or "").upper(): row
        for row in (step.rows or [])
        if isinstance(row, dict)
    }
    for alert in selected:
        parsed = intent_from_alert(alert)
        if parsed is None:
            continue
        symbol, side = parsed
        if min_ema9_stretch_pct and float(min_ema9_stretch_pct) > 0:
            row = rows_by_symbol.get(str(symbol).upper()) or {}
            ema9_value = None
            ema9_field = row.get("ema9") if isinstance(row, dict) else None
            if isinstance(ema9_field, dict):
                ema9_value = ema9_field.get(1, ema9_field.get("1"))
            elif ema9_field is not None:
                ema9_value = ema9_field
            if ema9_value is None:
                ema9_value = alert.get("ema9_1m", alert.get("ema9"))
            stretch = ema9_stretch_pct(
                "LONG" if side == "BUY" else "SHORT",
                alert.get("reference_price"),
                ema9_value,
            )
            if stretch is not None and stretch < float(min_ema9_stretch_pct) - 1e-9:
                continue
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


@dataclass
class SweepEntry:
    """One --sweep-core cell: bracket + RSI level + EMA stretch, baseline result."""

    bracket: str
    stop_pct: float
    target_pct: float
    trail_pct: float
    rsi_delta: float
    oversold: float
    overbought: float
    min_stretch_pct: float
    result: RunResult
    protected: RunResult | None = None


def sweep_settings(base_settings: dict, rsi_delta: float) -> dict:
    """In-memory settings copy with RSI thresholds shifted deeper by ``rsi_delta``.

    Live 30/70 with delta 5 reads 25/75. Never writes settings.json.
    """
    active = coerce_settings(base_settings)
    delta = float(rsi_delta)
    oversold = max(1.0, float(active["RSI_OVERSOLD"]) - delta)
    overbought = min(99.0, float(active["RSI_OVERBOUGHT"]) + delta)
    if oversold >= overbought:
        oversold, overbought = float(active["RSI_OVERSOLD"]), float(active["RSI_OVERBOUGHT"])
    shifted = dict(active)
    shifted["RSI_OVERSOLD"] = oversold
    shifted["RSI_OVERBOUGHT"] = overbought
    return coerce_settings(shifted)


def _sweep_rank_key(entry: SweepEntry):
    factor = entry.result.profit_factor
    factor_key = 1e18 if math.isinf(factor) else float(factor)
    return (factor_key, float(entry.result.net_pnl), len(entry.result.trades))


def _rank_sweep_entries(
    entries: list[SweepEntry],
    *,
    min_trades: int = SWEEP_MIN_TRADES,
    top_n: int = SWEEP_TOP_N,
) -> tuple[list[SweepEntry], int]:
    """Top ``top_n`` by Profit Factor then Net PnL among trades >= ``min_trades``.

    Returns (displayed, eligible_count). When nothing reaches the trade
    floor, the best few overall are returned instead so the diagnostic
    still shows something, flagged by the caller as small-sample.
    """
    eligible = [entry for entry in entries if len(entry.result.trades) >= int(min_trades)]
    ranked = sorted(eligible, key=_sweep_rank_key, reverse=True)
    if ranked:
        return ranked[: int(top_n)], len(eligible)
    overall = sorted(entries, key=_sweep_rank_key, reverse=True)
    return overall[: min(int(top_n), 5)], 0


def run_sweep_core(
    steps_by_delta: dict,
    settings: dict,
    *,
    commission: float = DEFAULT_COMMISSION_PER_CONTRACT,
    slippage_ticks: int = DEFAULT_SLIPPAGE_TICKS,
) -> tuple[list[SweepEntry], dict]:
    """Baseline grid over brackets x RSI deltas x EMA stretches, then protected top cells.

    ``steps_by_delta`` maps each RSI delta to the replay steps built with
    that delta's thresholds. Every cell runs unguarded first (baseline
    mode from :func:`comparison_modes`, static TP2 so the listed target
    is tested exactly); the top ``SWEEP_PROTECTED_TOP`` ranked cells are
    then re-run under the protected guards on the same steps/settings.
    Returns (displayed_top_entries, {"total": n, "eligible": n}).
    """
    entries: list[SweepEntry] = []
    for delta in SWEEP_RSI_DELTAS:
        steps = steps_by_delta.get(delta)
        if steps is None:
            steps = steps_by_delta.get(float(delta)) or []
        delta_settings = sweep_settings(settings, float(delta))
        baseline_mode, protected_mode = comparison_modes(delta_settings)
        for bracket_label, stop_pct, target_pct, trail_pct in SWEEP_BRACKETS:
            for min_stretch in SWEEP_MIN_STRETCHES:
                label = (
                    f"{bracket_label} | RSI +/-{float(delta):g} "
                    f"({float(delta_settings['RSI_OVERSOLD']):g}/"
                    f"{float(delta_settings['RSI_OVERBOUGHT']):g}) | "
                    f"stretch {float(min_stretch):.2f}%"
                )
                result = simulate(
                    steps,
                    delta_settings,
                    baseline_mode,
                    commission=commission,
                    slippage_ticks=slippage_ticks,
                    stop_pct=float(stop_pct),
                    target_pct=float(target_pct),
                    trail_pct=float(trail_pct),
                    dynamic_tp2=False,
                    min_ema9_stretch_pct=float(min_stretch),
                )
                result.label = label
                entries.append(
                    SweepEntry(
                        bracket=bracket_label,
                        stop_pct=float(stop_pct),
                        target_pct=float(target_pct),
                        trail_pct=float(trail_pct),
                        rsi_delta=float(delta),
                        oversold=float(delta_settings["RSI_OVERSOLD"]),
                        overbought=float(delta_settings["RSI_OVERBOUGHT"]),
                        min_stretch_pct=float(min_stretch),
                        result=result,
                    )
                )
    displayed, eligible_count = _rank_sweep_entries(entries)
    steps_lookup = {
        float(delta): (steps_by_delta.get(delta) or steps_by_delta.get(float(delta)) or [])
        for delta in SWEEP_RSI_DELTAS
    }
    for entry in displayed[:SWEEP_PROTECTED_TOP]:
        delta_settings = sweep_settings(settings, entry.rsi_delta)
        _baseline_mode, protected_mode = comparison_modes(delta_settings)
        protected = simulate(
            steps_lookup[entry.rsi_delta],
            delta_settings,
            protected_mode,
            commission=commission,
            slippage_ticks=slippage_ticks,
            stop_pct=entry.stop_pct,
            target_pct=entry.target_pct,
            trail_pct=entry.trail_pct,
            dynamic_tp2=False,
            min_ema9_stretch_pct=entry.min_stretch_pct,
        )
        protected.label = f"{entry.result.label} | Protected"
        entry.protected = protected
    return displayed, {"total": len(entries), "eligible": eligible_count}


def _sweep_row_cells(entry: SweepEntry, result: RunResult) -> tuple:
    return (
        entry.bracket,
        f"{entry.stop_pct:g}/{entry.target_pct:g}/{entry.trail_pct:g}",
        f"{entry.oversold:g}/{entry.overbought:g}",
        f"{entry.min_stretch_pct:.2f}",
        str(len(result.trades)),
        f"{result.win_rate * 100:.1f}",
        _fmt_money(result.net_pnl),
        _fmt_ratio(result.profit_factor),
        _fmt_money(-result.max_drawdown),
    )


def format_sweep_core(
    entries: list[SweepEntry],
    meta: dict | None = None,
    *,
    total_combos: int | None = None,
    eligible_combos: int | None = None,
) -> str:
    """Top-15 sweep table (baseline) plus the protected re-check of the top 5."""
    headers = ("#", "Bracket", "S/T/Trail%", "RSI OS/OB", "Stretch%", "Trades", "Win%", "Net PnL", "PF", "Max DD")
    body = []
    for index, entry in enumerate(entries, start=1):
        body.append((str(index),) + _sweep_row_cells(entry, entry.result))
    widths = [len(header) for header in headers]
    for row in body:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def _line(cells):
        return "  ".join(
            cell.ljust(widths[i]) if i < 2 else cell.rjust(widths[i])
            for i, cell in enumerate(cells)
        )

    lines = ["Core sweep (offline diagnostic)  |  live settings.json untouched", ""]
    if meta:
        lines.append(f"Source: {meta.get('source', 'n/a')}")
        if meta.get("bars_cache"):
            lines.append(f"Bars cache: {meta['bars_cache']} (24h Globex + RTH, useRTH=False)")
        lines.append(
            f"Sessions: {meta.get('sessions', 'n/a')}    "
            "Bars: " + ", ".join(f"{s} {meta.get('bars', {}).get(s, 0)}" for s in TRADE_SYMBOLS)
        )
        lines.append(
            f"Commission: ${meta.get('commission', DEFAULT_COMMISSION_PER_CONTRACT):.2f}/contract/side"
            f"    Slippage: {meta.get('slippage_ticks', DEFAULT_SLIPPAGE_TICKS)} tick adverse"
        )
    total_text = f" of {total_combos}" if total_combos is not None else ""
    lines.append(
        f"Grid: {len(SWEEP_BRACKETS)} brackets x {len(SWEEP_RSI_DELTAS)} RSI levels x "
        f"{len(SWEEP_MIN_STRETCHES)} EMA stretches = {total_combos if total_combos is not None else '?' } "
        "combinations (unguarded baseline: guards off, same-side cap 3)"
    )
    lines.append(
        "TP2 held static at the full target in this sweep (1m 50-EMA tracking off) so each "
        "listed target % is tested exactly; trail 0.00% = runner rides the fixed stop to the "
        "session flatten (no trailing stop)."
    )
    if eligible_combos:
        lines.append(
            f"Ranked by Profit Factor, then Net PnL, requiring at least {SWEEP_MIN_TRADES} trades "
            f"({eligible_combos} eligible{total_text})."
        )
    else:
        lines.append(
            f"WARNING: no combination reached {SWEEP_MIN_TRADES} trades — showing the best "
            "few overall (small sample, do not trust)."
        )
    lines.append("")
    lines.append(_line(headers))
    lines.append(_line(tuple("-" * width for width in widths)))
    for row in body:
        lines.append(_line(row))
    protected_rows = [
        (str(index),) + _sweep_row_cells(entry, entry.protected)
        for index, entry in enumerate(entries, start=1)
        if entry.protected is not None
    ]
    if protected_rows:
        lines.append("")
        lines.append(f"Protected guards re-check (top {len(protected_rows)} baseline cells, same steps/bracket/stretch):")
        lines.append(_line(headers))
        lines.append(_line(tuple("-" * width for width in widths)))
        for row in protected_rows:
            lines.append(_line(row))
    return "\n".join(lines)


@dataclass
class ValidateRow:
    """One validation cell: bracket/RSI/stretch x guard arm x period."""

    cell: str
    arm: str
    period: str
    result: RunResult
    worst_day: float
    consec_losing_days: int


def _validate_arm_specs(active: dict) -> list[tuple[str, str, GuardMode, bool]]:
    """Guard-isolation arms as (key, label, mode, dynamic_tp2) for one settings copy.

    Baseline is unguarded (cap 3). The candidate arms keep ONLY the opening
    blackout + 2-strike lockout + same-side cap 1, with the EMA-slope guard
    off, at 0.45/0.60, or at the live multiplier (protected). Static vs
    dynamic TP2 is crossed on the baseline and candidate arms.
    """
    baseline_mode, protected_mode = comparison_modes(active)
    blackout_start = str(active.get("OPEN_BLACKOUT_START_CT") or "08:30")
    blackout_end = str(active.get("OPEN_BLACKOUT_END_CT") or "08:50")
    live_slope = float(active["EMA_SLOPE_ATR_MULTIPLIER"])

    def _guards(name: str, slope_multiplier: float, slope_on: bool) -> GuardMode:
        return GuardMode(
            name,
            blackout=True,
            strike_lockout=True,
            ema_slope=slope_on,
            max_same_side=1,
            blackout_start=blackout_start,
            blackout_end=blackout_end,
            slope_multiplier=float(slope_multiplier),
        )

    return [
        ("baseline_static", "Baseline · static TP2", baseline_mode, False),
        ("baseline_dynamic", "Baseline · dynamic TP2", baseline_mode, True),
        (
            "guards_no_slope_static",
            "Guards−Slope · static TP2",
            _guards("Guards−Slope", live_slope, False),
            False,
        ),
        (
            "guards_no_slope_dynamic",
            "Guards−Slope · dynamic TP2",
            _guards("Guards−Slope", live_slope, False),
            True,
        ),
        (
            "slope_045_static",
            f"Guards+Slope {VALIDATE_SLOPE_MULTIPLIERS[0]:g} · static TP2",
            _guards("Guards+Slope 0.45", VALIDATE_SLOPE_MULTIPLIERS[0], True),
            False,
        ),
        (
            "slope_060_static",
            f"Guards+Slope {VALIDATE_SLOPE_MULTIPLIERS[1]:g} · static TP2",
            _guards("Guards+Slope 0.60", VALIDATE_SLOPE_MULTIPLIERS[1], True),
            False,
        ),
        (
            "protected_static",
            f"Protected · slope {live_slope:g} · static TP2",
            protected_mode,
            False,
        ),
    ]


def split_steps_half(steps: list[Step]) -> tuple[list[Step], list[Step], list, list]:
    """Chronological session split: first half of session dates vs the rest."""
    dates = sorted({step.time.astimezone(CT).date() for step in steps})
    half = len(dates) // 2
    first = set(dates[:half])
    is_steps = [step for step in steps if step.time.astimezone(CT).date() in first]
    oos_steps = [step for step in steps if step.time.astimezone(CT).date() not in first]
    return is_steps, oos_steps, dates[:half], dates[half:]


def _daily_pnl_by_day(trades: list) -> dict:
    """Net PnL summed by Chicago close date of each closed trade."""
    daily: dict = {}
    for trade in trades or []:
        if not isinstance(trade, dict):
            continue
        raw = trade.get("closed_at")
        if not raw:
            continue
        try:
            closed = datetime.fromisoformat(str(raw))
        except ValueError:
            continue
        day = closed.astimezone(CT).date() if closed.tzinfo else closed.date()
        try:
            pnl = float(trade.get("pnl") or 0.0)
        except (TypeError, ValueError):
            continue
        daily[day] = daily.get(day, 0.0) + pnl
    return daily


def _max_consecutive_losing_days(trades: list, sessions: list) -> int:
    """Longest run of consecutive sessions whose net PnL is negative."""
    daily = _daily_pnl_by_day(trades)
    best = 0
    run = 0
    for day in sessions or []:
        if daily.get(day, 0.0) < 0:
            run += 1
            best = max(best, run)
        else:
            run = 0
    return best


def _validate_row(cell: str, arm: str, period: str, result: RunResult, sessions: list) -> ValidateRow:
    daily = _daily_pnl_by_day(result.trades)
    worst = min(0.0, min(daily.values())) if daily else 0.0
    return ValidateRow(
        cell=cell,
        arm=arm,
        period=period,
        result=result,
        worst_day=float(worst),
        consec_losing_days=_max_consecutive_losing_days(result.trades, sessions),
    )


def run_validation(
    steps_by_delta: dict,
    settings: dict,
    *,
    commission: float = DEFAULT_COMMISSION_PER_CONTRACT,
    slippage_ticks: int = DEFAULT_SLIPPAGE_TICKS,
) -> tuple[list[ValidateRow], list[ValidateRow], dict]:
    """Guard isolation (full period) plus walk-forward halves for VALIDATE_CELLS.

    Full period runs every arm in :func:`_validate_arm_specs`; walk-forward
    re-runs the ``VALIDATE_WF_ARM_KEYS`` arms on each chronological half.
    Steps are sliced by session date; the master latch baked into the steps
    carries across the split, while simulation state (positions, cooldowns,
    strikes) resets at each slice start. Returns (full_rows, wf_rows, info).
    """
    bracket_map = {name: (stop, target, trail) for name, stop, target, trail in SWEEP_BRACKETS}
    full_rows: list[ValidateRow] = []
    wf_rows: list[ValidateRow] = []
    all_sessions: list = []
    for cell_label, bracket_name, delta, stretch in VALIDATE_CELLS:
        steps_all = steps_by_delta.get(float(delta)) or steps_by_delta.get(delta) or []
        delta_settings = sweep_settings(settings, float(delta))
        stop_pct, target_pct, trail_pct = bracket_map[bracket_name]
        is_steps, oos_steps, is_dates, oos_dates = split_steps_half(steps_all)
        all_sessions = is_dates + oos_dates
        periods = (
            (f"IS first {len(is_dates)}", is_steps, is_dates),
            (f"OOS last {len(oos_dates)}", oos_steps, oos_dates),
        )
        for key, arm_label, mode, dynamic_tp2 in _validate_arm_specs(delta_settings):
            sim_kwargs = dict(
                commission=commission,
                slippage_ticks=slippage_ticks,
                stop_pct=float(stop_pct),
                target_pct=float(target_pct),
                trail_pct=float(trail_pct),
                dynamic_tp2=bool(dynamic_tp2),
                min_ema9_stretch_pct=float(stretch),
            )
            full = simulate(steps_all, delta_settings, mode, **sim_kwargs)
            full_rows.append(_validate_row(cell_label, arm_label, "Full", full, all_sessions))
            if key in VALIDATE_WF_ARM_KEYS:
                for period_label, period_steps, period_dates in periods:
                    result = simulate(period_steps, delta_settings, mode, **sim_kwargs)
                    wf_rows.append(_validate_row(cell_label, arm_label, period_label, result, period_dates))
    info = {
        "sessions": all_sessions,
        "is_sessions": all_sessions[: len(all_sessions) // 2],
        "oos_sessions": all_sessions[len(all_sessions) // 2 :],
    }
    return full_rows, wf_rows, info


def _validation_table(headers: tuple, body: list) -> list[str]:
    widths = [len(header) for header in headers]
    for row in body:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def _line(cells) -> str:
        return "  ".join(
            cell.ljust(widths[i]) if i < 2 else cell.rjust(widths[i]) for i, cell in enumerate(cells)
        )

    return [_line(headers), _line(tuple("-" * width for width in widths))] + [_line(row) for row in body]


def _validation_cells(row: ValidateRow) -> tuple:
    result = row.result
    return (
        row.arm,
        str(len(result.trades)),
        f"{result.win_rate * 100:.1f}",
        _fmt_money(result.net_pnl),
        _fmt_ratio(result.profit_factor),
        _fmt_money(-result.max_drawdown),
        _fmt_money(row.worst_day),
        str(row.consec_losing_days),
    )


def format_validation(
    full_rows: list[ValidateRow],
    wf_rows: list[ValidateRow],
    meta: dict | None = None,
    info: dict | None = None,
) -> str:
    """Guard-isolation and walk-forward tables for the validation cells."""
    lines = ["Core validation (offline)  |  live settings.json untouched", ""]
    if meta:
        lines.append(f"Source: {meta.get('source', 'n/a')}")
        if meta.get("bars_cache"):
            lines.append(f"Bars cache: {meta['bars_cache']} (24h Globex + RTH, useRTH=False)")
        lines.append(
            f"Sessions: {meta.get('sessions', 'n/a')}    "
            "Bars: " + ", ".join(f"{s} {meta.get('bars', {}).get(s, 0)}" for s in TRADE_SYMBOLS)
        )
        lines.append(
            f"Commission: ${meta.get('commission', DEFAULT_COMMISSION_PER_CONTRACT):.2f}/contract/side"
            f"    Slippage: {meta.get('slippage_ticks', DEFAULT_SLIPPAGE_TICKS)} tick adverse"
        )
    lines.append(
        "Guard isolation: Baseline (unguarded, cap 3) vs Guards−Slope (OPEN_BLACKOUT + "
        "2STRIKE_LOCKOUT + MAX_CONCURRENT_SAME_SIDE=1 only) vs +Slope 0.45/0.60 vs Protected "
        "(live slope multiplier). TP2 static unless the arm says dynamic (1m 50-EMA tracking)."
    )
    if info and info.get("is_sessions"):
        is_dates = info["is_sessions"]
        oos_dates = info.get("oos_sessions") or []
        lines.append(
            f"Walk-forward split by session: IS {is_dates[0].isoformat()}..{is_dates[-1].isoformat()} "
            f"({len(is_dates)} sessions) vs OOS {oos_dates[0].isoformat()}..{oos_dates[-1].isoformat()} "
            f"({len(oos_dates)} sessions). Master latch carries across the split; sim state resets."
        )
    headers = ("Arm", "Trades", "Win%", "Net PnL", "PF", "Max DD", "Worst Day", "ConsLossD")
    cell_order: list[str] = []
    for row in list(full_rows) + list(wf_rows):
        if row.cell not in cell_order:
            cell_order.append(row.cell)
    for cell in cell_order:
        lines.append("")
        lines.append(f"{cell}  —  guard isolation (full period)")
        body = [(row.arm,) + _validation_cells(row)[1:] for row in full_rows if row.cell == cell]
        lines.extend(_validation_table(headers, body))
        lines.append("")
        lines.append(f"{cell}  —  walk-forward (IS vs OOS)")
        wf_headers = ("Arm", "Period", "Trades", "Win%", "Net PnL", "PF", "Worst Day", "ConsLossD")
        wf_body = []
        for row in wf_rows:
            if row.cell != cell:
                continue
            cells = _validation_cells(row)
            wf_body.append((cells[0], row.period) + cells[1:4] + (cells[4], cells[6], cells[7]))
        lines.extend(_validation_table(wf_headers, wf_body))
    return "\n".join(lines)


def split_steps_at(
    steps: list[Step], boundary: date
) -> tuple[list[Step], list[Step], list, list]:
    """Split steps at a Chicago-date boundary (IS before, OOS from it on)."""
    dates = sorted({step.time.astimezone(CT).date() for step in steps})
    is_dates = [day for day in dates if day < boundary]
    oos_dates = [day for day in dates if day >= boundary]
    is_set = set(is_dates)
    is_steps = [step for step in steps if step.time.astimezone(CT).date() in is_set]
    oos_steps = [step for step in steps if step.time.astimezone(CT).date() not in is_set]
    return is_steps, oos_steps, is_dates, oos_dates


@dataclass
class RegimeRow:
    """One regime-sweep cell: candidate x filter variant x period."""

    cell: str
    detail: str
    filter_name: str
    variant: str
    period_key: str
    result: RunResult
    worst_day: float


def _regime_variant_specs() -> list[tuple[str, str, dict]]:
    """Distinct simulations per candidate: baseline + A/B/C variants."""
    specs: list[tuple[str, str, dict]] = [("Baseline", "No regime filter", {})]
    for threshold in REGIME_ADX_THRESHOLDS:
        specs.append(
            (
                "A \u00b7 ADX15 chop gate",
                f"ADX15 < {float(threshold):g}",
                {"adx_max": float(threshold)},
            )
        )
    for band in REGIME_VWAP_BANDS:
        specs.append(
            (
                "B \u00b7 Session VWAP band",
                f"LONG z <= -{float(band):g}\u03c3 / SHORT z >= {float(band):g}\u03c3",
                {"vwap_band": float(band)},
            )
        )
    specs.append(
        (
            "C \u00b7 RTH windows",
            "Morning 08:50-11:30 CT",
            {"entry_windows": REGIME_MORNING_WINDOW},
        )
    )
    specs.append(
        (
            "C \u00b7 RTH windows",
            "Morning+Afternoon 08:50-11:30 & 13:30-14:45 CT",
            {"entry_windows": REGIME_MORNING_AFTERNOON_WINDOWS},
        )
    )
    return specs


def _regime_worst_day(result: RunResult) -> float:
    daily = _daily_pnl_by_day(result.trades)
    return float(min(0.0, min(daily.values()))) if daily else 0.0


def run_regime_sweep(
    steps_by_delta: dict,
    settings: dict,
    *,
    commission: float = DEFAULT_COMMISSION_PER_CONTRACT,
    slippage_ticks: int = DEFAULT_SLIPPAGE_TICKS,
) -> tuple[list[RegimeRow], dict]:
    """Independent regime filters on the candidate cells, IS/OOS split.

    Every variant runs on the unguarded baseline (guards off, same-side
    cap 3, static TP2) so the filter is the only difference from its
    baseline row. Each distinct variant is simulated three times: full
    period, IS slice, and OOS slice at :data:`REGIME_WF_BOUNDARY`.
    Filter C's "Full RTH" row reuses the baseline result (the live
    08:45-14:55 entry window is already enforced by ``decide_entry``).
    """
    bracket_map = {name: (stop, target, trail) for name, stop, target, trail in SWEEP_BRACKETS}
    rows: list[RegimeRow] = []
    info: dict = {
        "all_sessions": [],
        "is_sessions": [],
        "oos_sessions": [],
        "boundary": REGIME_WF_BOUNDARY,
    }
    for cell_label, bracket_name, delta, stretch in REGIME_CELLS:
        steps_all = steps_by_delta.get(float(delta)) or steps_by_delta.get(delta) or []
        delta_settings = sweep_settings(settings, float(delta))
        stop_pct, target_pct, trail_pct = bracket_map[bracket_name]
        baseline_mode, _protected_mode = comparison_modes(delta_settings)
        is_steps, oos_steps, is_dates, oos_dates = split_steps_at(
            steps_all, REGIME_WF_BOUNDARY
        )
        if not info["all_sessions"]:
            info["all_sessions"] = is_dates + oos_dates
            info["is_sessions"] = is_dates
            info["oos_sessions"] = oos_dates
        detail = (
            f"{bracket_name} {float(stop_pct):g}/{float(target_pct):g}/"
            f"{float(trail_pct):g}% \u00b7 RSI {float(delta_settings['RSI_OVERSOLD']):g}/"
            f"{float(delta_settings['RSI_OVERBOUGHT']):g} \u00b7 stretch {float(stretch):.2f}%"
        )
        period_steps = (("Full", steps_all), ("IS", is_steps), ("OOS", oos_steps))
        baseline_results: dict[str, RunResult] = {}
        for filter_name, variant, extra in _regime_variant_specs():
            sim_kwargs = dict(
                commission=commission,
                slippage_ticks=slippage_ticks,
                stop_pct=float(stop_pct),
                target_pct=float(target_pct),
                trail_pct=float(trail_pct),
                dynamic_tp2=False,
                min_ema9_stretch_pct=float(stretch),
                **extra,
            )
            made: dict[str, RunResult] = {}
            for period_key, period_steps_list in period_steps:
                result = simulate(period_steps_list, delta_settings, baseline_mode, **sim_kwargs)
                result.label = f"{cell_label} | {variant} | {period_key}"
                made[period_key] = result
                rows.append(
                    RegimeRow(
                        cell=cell_label,
                        detail=detail,
                        filter_name=filter_name,
                        variant=variant,
                        period_key=period_key,
                        result=result,
                        worst_day=_regime_worst_day(result),
                    )
                )
            if filter_name == "Baseline":
                baseline_results = made
        for period_key, _period_steps_list in period_steps:
            result = baseline_results[period_key]
            rows.append(
                RegimeRow(
                    cell=cell_label,
                    detail=detail,
                    filter_name="C \u00b7 RTH windows",
                    variant="Full RTH (live window)",
                    period_key=period_key,
                    result=result,
                    worst_day=_regime_worst_day(result),
                )
            )
    return rows, info


def _regime_period_label(period_key: str, info: dict | None) -> str:
    info = info or {}
    if period_key == "IS":
        dates = info.get("is_sessions") or []
        suffix = f"{dates[0].isoformat()}..{dates[-1].isoformat()} ({len(dates)})" if dates else "none"
        return f"IS {suffix}"
    if period_key == "OOS":
        dates = info.get("oos_sessions") or []
        suffix = f"{dates[0].isoformat()}..{dates[-1].isoformat()} ({len(dates)})" if dates else "none"
        return f"OOS {suffix}"
    dates = info.get("all_sessions") or []
    return f"Full ({len(dates)})" if dates else "Full"


def format_regime_sweep(
    rows: list[RegimeRow],
    meta: dict | None = None,
    info: dict | None = None,
) -> str:
    """Per-candidate regime tables (Full/IS/OOS) plus the both-halves check."""
    lines = ["Regime sweep (offline)  |  live settings.json untouched", ""]
    if meta:
        lines.append(f"Source: {meta.get('source', 'n/a')}")
        if meta.get("bars_cache"):
            lines.append(f"Bars cache: {meta['bars_cache']} (24h Globex + RTH, useRTH=False)")
        lines.append(
            f"Sessions: {meta.get('sessions', 'n/a')}    "
            "Bars: " + ", ".join(f"{s} {meta.get('bars', {}).get(s, 0)}" for s in TRADE_SYMBOLS)
        )
        lines.append(
            f"Commission: ${meta.get('commission', DEFAULT_COMMISSION_PER_CONTRACT):.2f}/contract/side"
            f"    Slippage: {meta.get('slippage_ticks', DEFAULT_SLIPPAGE_TICKS)} tick adverse"
        )
    lines.append(
        "Base arm: unguarded baseline (guards off, same-side cap 3), static TP2, "
        "stretch as listed. Each filter is armed alone against that baseline."
    )
    lines.append(
        "A: entries only when last completed 15m ADX(14) < threshold (Wilder, "
        "resample_ohlc 15m buckets). B: directional session-VWAP band from the "
        "08:30 CT anchor, typical-price equal-weighted (cache has no volume): "
        "LONG needs z <= -band, SHORT z >= +band. C: entry-signal windows in "
        "CT minutes, inclusive both ends; exits unaffected. Full RTH = baseline "
        "row (live 08:45-14:55 window). Gate runs before basket ranking; "
        "unavailable ADX/z blocks when armed."
    )
    if info:
        boundary = (info.get("boundary") or REGIME_WF_BOUNDARY).isoformat()
        lines.append(
            f"Walk-forward boundary {boundary}: {_regime_period_label('IS', info)} "
            f"vs {_regime_period_label('OOS', info)}. Latch carries across "
            "the split; sim state resets per slice."
        )
    headers = ("Variant", "Period", "Trades", "Win%", "Net PnL", "PF", "Worst Day")
    filter_order = (
        "Baseline",
        "A \u00b7 ADX15 chop gate",
        "B \u00b7 Session VWAP band",
        "C \u00b7 RTH windows",
    )
    cell_order: list[str] = []
    for row in rows:
        if row.cell not in cell_order:
            cell_order.append(row.cell)
    for cell in cell_order:
        cell_rows = [row for row in rows if row.cell == cell]
        lines.append("")
        lines.append(f"{cell}  \u2014  {cell_rows[0].detail}")
        for filter_name in filter_order:
            section = [row for row in cell_rows if row.filter_name == filter_name]
            if not section:
                continue
            lines.append("")
            lines.append(f"{filter_name}:")
            body = []
            for row in section:
                result = row.result
                pf = "n/a" if len(result.trades) == 0 else _fmt_ratio(result.profit_factor)
                body.append(
                    (
                        row.variant,
                        _regime_period_label(row.period_key, info),
                        str(len(result.trades)),
                        f"{result.win_rate * 100:.1f}",
                        _fmt_money(result.net_pnl),
                        pf,
                        _fmt_money(row.worst_day),
                    )
                )
            # Baseline first, then Full/IS/OOS within each variant (insertion order).
            lines.extend(_validation_table(headers, body))
    lines.append("")
    lines.append("Both halves profitable (IS Net PnL > 0 and OOS Net PnL > 0):")
    by_key: dict[tuple, dict[str, RegimeRow]] = {}
    for row in rows:
        by_key.setdefault((row.cell, row.filter_name, row.variant), {})[row.period_key] = row
    both: list[str] = []
    for (cell, filter_name, variant), periods in by_key.items():
        if variant.startswith("Full RTH"):
            continue  # alias of the baseline row, listed once above
        is_row = periods.get("IS")
        oos_row = periods.get("OOS")
        if is_row is None or oos_row is None:
            continue
        if is_row.result.net_pnl > 0 and oos_row.result.net_pnl > 0:
            both.append(
                f"  {cell} | {filter_name} | {variant}: "
                f"IS {_fmt_money(is_row.result.net_pnl)} ({len(is_row.result.trades)} trades), "
                f"OOS {_fmt_money(oos_row.result.net_pnl)} ({len(oos_row.result.trades)} trades)"
            )
    lines.extend(both if both else ["  none"])
    lines.append("PF is n/a at zero trades; treat cells under ~10 trades as noise.")
    return "\n".join(lines)


def _regime_combo_variant_specs() -> list[tuple[str, dict]]:
    """Combo variants: the two winning standalones and M+A paired with ADX."""
    specs: list[tuple[str, dict]] = [
        ("Standalone ADX15 < 20", {"adx_max": 20.0}),
        ("Standalone Morning+Afternoon", {"entry_windows": REGIME_MORNING_AFTERNOON_WINDOWS}),
    ]
    for threshold in REGIME_ADX_THRESHOLDS:
        specs.append(
            (
                f"Morning+Afternoon + ADX15 < {float(threshold):g}",
                {
                    "entry_windows": REGIME_MORNING_AFTERNOON_WINDOWS,
                    "adx_max": float(threshold),
                },
            )
        )
    return specs


def _regime_combo_guard_specs(active: dict) -> list[tuple[str, GuardMode]]:
    """WITHOUT = unguarded baseline (cap 3); WITH = 2-strike lockout + cap 1.

    The WITH arm enables exactly the two named safety guards; the
    opening blackout and EMA-slope guard stay off in both arms (the
    blackout cannot bind inside the 08:50-start windows, and the slope
    guard is known to veto these counter-trend cells).
    """
    baseline_mode, _protected_mode = comparison_modes(active)
    safety_mode = GuardMode(
        "Safety guards",
        blackout=False,
        strike_lockout=True,
        ema_slope=False,
        max_same_side=1,
        blackout_start=str(active.get("OPEN_BLACKOUT_START_CT") or "08:30"),
        blackout_end=str(active.get("OPEN_BLACKOUT_END_CT") or "08:50"),
        slope_multiplier=float(active["EMA_SLOPE_ATR_MULTIPLIER"]),
    )
    return [
        ("Without safety guards", baseline_mode),
        ("With safety guards (2STRIKE + cap 1)", safety_mode),
    ]


def run_regime_combo(
    steps_by_delta: dict,
    settings: dict,
    *,
    commission: float = DEFAULT_COMMISSION_PER_CONTRACT,
    slippage_ticks: int = DEFAULT_SLIPPAGE_TICKS,
) -> tuple[list[RegimeRow], dict]:
    """Standalone winners and M+A+ADX combos, with/without safety guards.

    Same candidate cells, baseline bracket handling (unguarded geometry,
    static TP2), and Full/IS/OOS slicing as :func:`run_regime_sweep`;
    ``filter_name`` carries the guard arm so the formatter can reuse
    :class:`RegimeRow`.
    """
    bracket_map = {name: (stop, target, trail) for name, stop, target, trail in SWEEP_BRACKETS}
    rows: list[RegimeRow] = []
    info: dict = {
        "all_sessions": [],
        "is_sessions": [],
        "oos_sessions": [],
        "boundary": REGIME_WF_BOUNDARY,
    }
    for cell_label, bracket_name, delta, stretch in REGIME_CELLS:
        steps_all = steps_by_delta.get(float(delta)) or steps_by_delta.get(delta) or []
        delta_settings = sweep_settings(settings, float(delta))
        stop_pct, target_pct, trail_pct = bracket_map[bracket_name]
        is_steps, oos_steps, is_dates, oos_dates = split_steps_at(
            steps_all, REGIME_WF_BOUNDARY
        )
        if not info["all_sessions"]:
            info["all_sessions"] = is_dates + oos_dates
            info["is_sessions"] = is_dates
            info["oos_sessions"] = oos_dates
        detail = (
            f"{bracket_name} {float(stop_pct):g}/{float(target_pct):g}/"
            f"{float(trail_pct):g}% \u00b7 RSI {float(delta_settings['RSI_OVERSOLD']):g}/"
            f"{float(delta_settings['RSI_OVERBOUGHT']):g} \u00b7 stretch {float(stretch):.2f}%"
        )
        period_steps = (("Full", steps_all), ("IS", is_steps), ("OOS", oos_steps))
        for guard_name, guard_mode in _regime_combo_guard_specs(delta_settings):
            for variant, extra in _regime_combo_variant_specs():
                sim_kwargs = dict(
                    commission=commission,
                    slippage_ticks=slippage_ticks,
                    stop_pct=float(stop_pct),
                    target_pct=float(target_pct),
                    trail_pct=float(trail_pct),
                    dynamic_tp2=False,
                    min_ema9_stretch_pct=float(stretch),
                    **extra,
                )
                for period_key, period_steps_list in period_steps:
                    result = simulate(period_steps_list, delta_settings, guard_mode, **sim_kwargs)
                    result.label = f"{cell_label} | {variant} | {guard_name} | {period_key}"
                    rows.append(
                        RegimeRow(
                            cell=cell_label,
                            detail=detail,
                            filter_name=guard_name,
                            variant=variant,
                            period_key=period_key,
                            result=result,
                            worst_day=_regime_worst_day(result),
                        )
                    )
    return rows, info


def format_regime_combo(
    rows: list[RegimeRow],
    meta: dict | None = None,
    info: dict | None = None,
) -> str:
    """Combo tables per candidate x guard arm (Full/IS/OOS) + both-halves check."""
    lines = ["Regime combo sweep (offline)  |  live settings.json untouched", ""]
    if meta:
        lines.append(f"Source: {meta.get('source', 'n/a')}")
        if meta.get("bars_cache"):
            lines.append(f"Bars cache: {meta['bars_cache']} (24h Globex + RTH, useRTH=False)")
        lines.append(
            f"Sessions: {meta.get('sessions', 'n/a')}    "
            "Bars: " + ", ".join(f"{s} {meta.get('bars', {}).get(s, 0)}" for s in TRADE_SYMBOLS)
        )
        lines.append(
            f"Commission: ${meta.get('commission', DEFAULT_COMMISSION_PER_CONTRACT):.2f}/contract/side"
            f"    Slippage: {meta.get('slippage_ticks', DEFAULT_SLIPPAGE_TICKS)} tick adverse"
        )
    lines.append(
        "Base arm: static TP2, stretch as listed. WITHOUT safety guards = unguarded "
        "baseline (cap 3). WITH safety guards = SKIP_2STRIKE_LOCKOUT + "
        "MAX_CONCURRENT_SAME_SIDE=1 only (blackout and EMA-slope off in both arms). "
        "Morning+Afternoon = 08:50-11:30 & 13:30-14:45 CT entry signals; ADX15 = last "
        "completed 15m ADX(14), entries only strictly below threshold."
    )
    if info:
        boundary = (info.get("boundary") or REGIME_WF_BOUNDARY).isoformat()
        lines.append(
            f"Walk-forward boundary {boundary}: {_regime_period_label('IS', info)} "
            f"vs {_regime_period_label('OOS', info)}. Latch carries across "
            "the split; sim state resets per slice."
        )
    headers = ("Variant", "Period", "Trades", "Win%", "Net PnL", "PF", "Worst Day")
    guard_order = (
        "Without safety guards",
        "With safety guards (2STRIKE + cap 1)",
    )
    cell_order: list[str] = []
    for row in rows:
        if row.cell not in cell_order:
            cell_order.append(row.cell)
    for cell in cell_order:
        cell_rows = [row for row in rows if row.cell == cell]
        lines.append("")
        lines.append(f"{cell}  \u2014  {cell_rows[0].detail}")
        for guard_name in guard_order:
            section = [row for row in cell_rows if row.filter_name == guard_name]
            if not section:
                continue
            lines.append("")
            lines.append(f"{guard_name}:")
            body = []
            for row in section:
                result = row.result
                pf = "n/a" if len(result.trades) == 0 else _fmt_ratio(result.profit_factor)
                body.append(
                    (
                        row.variant,
                        _regime_period_label(row.period_key, info),
                        str(len(result.trades)),
                        f"{result.win_rate * 100:.1f}",
                        _fmt_money(result.net_pnl),
                        pf,
                        _fmt_money(row.worst_day),
                    )
                )
            lines.extend(_validation_table(headers, body))
    lines.append("")
    lines.append("Both halves profitable (IS Net PnL > 0 and OOS Net PnL > 0):")
    by_key: dict[tuple, dict[str, RegimeRow]] = {}
    for row in rows:
        by_key.setdefault((row.cell, row.filter_name, row.variant), {})[row.period_key] = row
    both: list[str] = []
    for (cell, guard_name, variant), periods in by_key.items():
        is_row = periods.get("IS")
        oos_row = periods.get("OOS")
        if is_row is None or oos_row is None:
            continue
        if is_row.result.net_pnl > 0 and oos_row.result.net_pnl > 0:
            both.append(
                f"  {cell} | {guard_name} | {variant}: "
                f"IS {_fmt_money(is_row.result.net_pnl)} ({len(is_row.result.trades)} trades), "
                f"OOS {_fmt_money(oos_row.result.net_pnl)} ({len(oos_row.result.trades)} trades)"
            )
    lines.extend(both if both else ["  none"])
    lines.append("PF is n/a at zero trades; treat cells under ~10 trades as noise.")
    return "\n".join(lines)


@dataclass
class ExitRow:
    """One exit-structure cell: structure x period on the regime winner."""

    structure: str
    period_key: str
    result: RunResult
    worst_day: float


def run_exit_structures(
    steps: list[Step],
    settings: dict,
    *,
    commission: float = DEFAULT_COMMISSION_PER_CONTRACT,
    slippage_ticks: int = DEFAULT_SLIPPAGE_TICKS,
) -> tuple[list[ExitRow], dict]:
    """Five exit structures on the winning regime candidate.

    Candidate: Symmetric 30/70 (delta 0, stretch 0) with Morning+Afternoon
    entry windows, ADX15 < 25, and the safety guards on (2-strike lockout
    + same-side cap 1), 0.30% initial stop, static geometry. Each
    structure runs Full/IS/OOS at :data:`REGIME_WF_BOUNDARY`.
    """
    active = coerce_settings(settings)
    _without, safety_mode = _regime_combo_guard_specs(active)[1]
    is_steps, oos_steps, is_dates, oos_dates = split_steps_at(steps, REGIME_WF_BOUNDARY)
    info = {
        "all_sessions": is_dates + oos_dates,
        "is_sessions": is_dates,
        "oos_sessions": oos_dates,
        "boundary": REGIME_WF_BOUNDARY,
    }
    period_steps = (("Full", steps), ("IS", is_steps), ("OOS", oos_steps))
    rows: list[ExitRow] = []
    sim_kwargs = dict(
        commission=commission,
        slippage_ticks=slippage_ticks,
        stop_pct=0.30,
        target_pct=0.30,
        trail_pct=0.0,
        dynamic_tp2=False,
        min_ema9_stretch_pct=0.0,
        adx_max=25.0,
        entry_windows=REGIME_MORNING_AFTERNOON_WINDOWS,
    )
    for structure_key, label in EXIT_STRUCTURE_LABELS.items():
        for period_key, period_steps_list in period_steps:
            result = simulate(
                period_steps_list,
                active,
                safety_mode,
                exit_structure=structure_key,
                **sim_kwargs,
            )
            result.label = f"{label} | {period_key}"
            rows.append(
                ExitRow(
                    structure=label,
                    period_key=period_key,
                    result=result,
                    worst_day=_regime_worst_day(result),
                )
            )
    return rows, info


def format_exit_structures(
    rows: list[ExitRow],
    meta: dict | None = None,
    info: dict | None = None,
) -> str:
    """Exit-structure table (Full/IS/OOS) for the regime winner."""
    lines = ["Regime exit structures (offline)  |  live settings.json untouched", ""]
    if meta:
        lines.append(f"Source: {meta.get('source', 'n/a')}")
        if meta.get("bars_cache"):
            lines.append(f"Bars cache: {meta['bars_cache']} (24h Globex + RTH, useRTH=False)")
        lines.append(
            f"Sessions: {meta.get('sessions', 'n/a')}    "
            "Bars: " + ", ".join(f"{s} {meta.get('bars', {}).get(s, 0)}" for s in TRADE_SYMBOLS)
        )
        lines.append(
            f"Commission: ${meta.get('commission', DEFAULT_COMMISSION_PER_CONTRACT):.2f}/contract/side"
            f"    Slippage: {meta.get('slippage_ticks', DEFAULT_SLIPPAGE_TICKS)} tick adverse"
        )
    lines.append(
        "Candidate: Symmetric 30/70, 0.30% initial SL, Morning+Afternoon entry "
        "windows (08:50-11:30 & 13:30-14:45 CT), ADX15 < 25, safety guards ON "
        "(2STRIKE_LOCKOUT + MAX_CONCURRENT_SAME_SIDE=1), static TP2 geometry. "
        "All distances anchor off the actual fill. 2-off structures move the "
        "runner stop to breakeven after the off leg; trails are fixed-distance "
        "(no tighten step, no upper cap). The scaled sweep bracket this "
        "replaces was TP1 1 @ +0.15%, TP2 1 @ +0.30%, runner to the fixed stop."
    )
    if info:
        boundary = (info.get("boundary") or REGIME_WF_BOUNDARY).isoformat()
        lines.append(
            f"Walk-forward boundary {boundary}: {_regime_period_label('IS', info)} "
            f"vs {_regime_period_label('OOS', info)}. Latch carries across "
            "the split; sim state resets per slice."
        )
    headers = ("Structure", "Period", "Trades", "Win%", "Net PnL", "PF", "Max DD", "Worst Day")
    body = []
    for row in rows:
        result = row.result
        pf = "n/a" if len(result.trades) == 0 else _fmt_ratio(result.profit_factor)
        body.append(
            (
                row.structure,
                _regime_period_label(row.period_key, info),
                str(len(result.trades)),
                f"{result.win_rate * 100:.1f}",
                _fmt_money(result.net_pnl),
                pf,
                _fmt_money(-result.max_drawdown),
                _fmt_money(row.worst_day),
            )
        )
    lines.extend(_validation_table(headers, body))
    lines.append("")
    lines.append("Both halves profitable (IS Net PnL > 0 and OOS Net PnL > 0):")
    by_structure: dict[str, dict[str, ExitRow]] = {}
    for row in rows:
        by_structure.setdefault(row.structure, {})[row.period_key] = row
    both: list[str] = []
    for structure, periods in by_structure.items():
        is_row = periods.get("IS")
        oos_row = periods.get("OOS")
        if is_row is None or oos_row is None:
            continue
        if is_row.result.net_pnl > 0 and oos_row.result.net_pnl > 0:
            both.append(
                f"  {structure}: IS {_fmt_money(is_row.result.net_pnl)} "
                f"({len(is_row.result.trades)} trades), OOS {_fmt_money(oos_row.result.net_pnl)} "
                f"({len(oos_row.result.trades)} trades)"
            )
    lines.extend(both if both else ["  none"])
    lines.append("PF is n/a at zero trades; treat cells under ~10 trades as noise.")
    return "\n".join(lines)


# --- Promoted-configuration validation (--validate-promoted). ---
# The pinned live paper configuration promoted 2026-12-19. Validation
# always replays exactly these values (in-memory copy only) so a drifted
# settings.json cannot silently change what was measured; any drift is
# reported and the file itself is never written.
PROMOTED_OVERRIDES = {
    "RSI_OVERSOLD": 30.0,
    "RSI_OVERBOUGHT": 70.0,
    "STOP_LOSS_PCT": 0.30,
    "TAKE_PROFIT_PCT": 0.30,
    "TRAIL_PCT": 0.12,
    "MAX_CONCURRENT_POSITIONS": 2,
    "MAX_CONCURRENT_SAME_SIDE": 1,
    "MAX_SHARES_PER_TRADE": REQUIRED_ORDER_QTY,
    "ENABLE_AUTO_TRADE": True,
    "ADX15_MAX_THRESHOLD": 25.0,
    "SESSION_WINDOWS": [["08:50", "11:30"], ["13:30", "14:45"]],
    "ENABLE_EMA_SLOPE_FILTER": False,
    "ENABLE_DYNAMIC_TP2": False,
    "OPEN_BLACKOUT_START_CT": "08:30",
    "OPEN_BLACKOUT_END_CT": "08:50",
    "COOLDOWN_LOSS_MINUTES": 20,
    "COOLDOWN_WIN_MINUTES": 5,
    "MAX_DAILY_LOSS": 500.0,
    "RTH_START_CT": "08:45",
    "RTH_END_CT": "14:55",
}


def promoted_settings(settings: dict) -> dict:
    """In-memory copy of ``settings`` pinned to the promoted configuration."""
    active = coerce_settings(settings)
    pinned = dict(active)
    pinned.update(PROMOTED_OVERRIDES)
    return coerce_settings(pinned)


def promoted_guard_mode(settings: dict) -> GuardMode:
    """GuardMode mirroring the promoted live guards.

    Blackout and 2-strike lockout on, EMA-slope filter off (the live
    ``ENABLE_EMA_SLOPE_FILTER=false``), same-side cap 1. The ADX chop
    gate and Morning+Afternoon windows are regime arguments to
    ``simulate`` (pre-basket in the backtester), matching how the
    promoted candidate was selected in the regime sweeps.
    """
    active = coerce_settings(settings)
    return GuardMode(
        "Promoted (live)",
        blackout=True,
        strike_lockout=True,
        ema_slope=False,
        max_same_side=1,
        blackout_start=str(active.get("OPEN_BLACKOUT_START_CT") or "08:30"),
        blackout_end=str(active.get("OPEN_BLACKOUT_END_CT") or "08:50"),
        slope_multiplier=float(active["EMA_SLOPE_ATR_MULTIPLIER"]),
    )


def _trade_closed_day(trade: dict) -> date | None:
    raw = trade.get("closed_at") if isinstance(trade, dict) else None
    if not raw:
        return None
    try:
        closed = datetime.fromisoformat(str(raw))
    except ValueError:
        return None
    return closed.astimezone(CT).date() if closed.tzinfo else closed.date()


def _trade_bucket_stats(trades: list) -> dict:
    """Net/PF/win-rate plus closed-trade-equity drawdown and worst day."""
    rows = [trade for trade in (trades or []) if isinstance(trade, dict)]
    net = sum(float(trade.get("pnl") or 0.0) for trade in rows)
    wins = sum(1 for trade in rows if float(trade.get("pnl") or 0.0) > 0)
    gross_win = sum(float(trade["pnl"]) for trade in rows if float(trade.get("pnl") or 0) > 0)
    gross_loss = sum(float(trade["pnl"]) for trade in rows if float(trade.get("pnl") or 0) < 0)
    if gross_loss < 0:
        profit_factor = gross_win / abs(gross_loss)
    elif gross_win > 0:
        profit_factor = math.inf
    else:
        profit_factor = 0.0
    equity = peak = max_dd = 0.0
    ordered = sorted(rows, key=lambda trade: str(trade.get("closed_at") or ""))
    for trade in ordered:
        equity += float(trade.get("pnl") or 0.0)
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)
    daily = _daily_pnl_by_day(rows)
    return {
        "trades": len(rows),
        "win_rate": (wins / len(rows)) if rows else 0.0,
        "net_pnl": net,
        "profit_factor": profit_factor,
        "max_drawdown": max_dd,
        "worst_day": float(min(0.0, min(daily.values()))) if daily else 0.0,
    }


def _promoted_bucket_key(day: date, kind: str) -> str:
    if kind == "quarter":
        return f"{day.year:04d}-Q{(day.month - 1) // 3 + 1}"
    return f"{day.year:04d}-{day.month:02d}"


def run_promoted_validation(
    steps: list[Step],
    settings: dict,
    *,
    commission: float = DEFAULT_COMMISSION_PER_CONTRACT,
    slippage_ticks: int = DEFAULT_SLIPPAGE_TICKS,
) -> tuple[RunResult, dict]:
    """Replay the promoted configuration once; slice its trades for reporting.

    One continuous simulation (latch, cooldowns, and lockouts carry
    across the IS/OOS boundary exactly as live), then the closed
    trades are sliced by Chicago close date: chronological half-split
    IS/OOS plus monthly and quarterly buckets. Full-period Max DD and
    worst-day loss come from the simulation cashflows (entry fees
    included); bucket drawdowns use the closed-trade equity curve.
    """
    live = coerce_settings(settings)
    active = promoted_settings(settings)
    mode = promoted_guard_mode(active)
    result = simulate(
        steps,
        active,
        mode,
        commission=commission,
        slippage_ticks=slippage_ticks,
        stop_pct=0.30,
        target_pct=0.30,
        trail_pct=0.0,
        dynamic_tp2=False,
        min_ema9_stretch_pct=0.0,
        adx_max=25.0,
        entry_windows=REGIME_MORNING_AFTERNOON_WINDOWS,
    )
    result.label = "Promoted (live)"
    sessions = sorted({step.time.astimezone(CT).date() for step in steps or []})
    half = len(sessions) // 2
    is_sessions = sessions[:half]
    oos_sessions = sessions[half:]
    is_set = set(is_sessions)
    is_trades = [
        trade for trade in result.trades if (_trade_closed_day(trade) in is_set)
    ]
    oos_trades = [
        trade for trade in result.trades if (_trade_closed_day(trade) not in is_set)
    ]

    def _buckets(kind: str) -> list[tuple[str, dict]]:
        grouped: dict[str, list] = {}
        for trade in result.trades:
            day = _trade_closed_day(trade)
            if day is None:
                continue
            grouped.setdefault(_promoted_bucket_key(day, kind), []).append(trade)
        return [(key, _trade_bucket_stats(grouped[key])) for key in sorted(grouped)]

    differ = sorted(
        key
        for key, value in PROMOTED_OVERRIDES.items()
        if live.get(key) != coerce_settings(active).get(key)
    )
    info = {
        "sessions": sessions,
        "is_sessions": is_sessions,
        "oos_sessions": oos_sessions,
        "boundary": oos_sessions[0] if oos_sessions else None,
        "full": _trade_bucket_stats(result.trades),
        "is": _trade_bucket_stats(is_trades),
        "oos": _trade_bucket_stats(oos_trades),
        "monthly": _buckets("month"),
        "quarterly": _buckets("quarter"),
        "max_drawdown_cashflow": float(result.max_drawdown),
        "worst_day_loss_cashflow": float(result.worst_day_loss),
        "consec_losing_days": _max_consecutive_losing_days(result.trades, sessions),
        "blocks": dict(result.blocks),
        "live_settings_differ": differ,
    }
    return result, info


def _promoted_period_label(key: str, info: dict | None) -> str:
    info = info or {}
    if key == "IS":
        dates = info.get("is_sessions") or []
        suffix = f"{dates[0].isoformat()}..{dates[-1].isoformat()} ({len(dates)})" if dates else "none"
        return f"IS {suffix}"
    if key == "OOS":
        dates = info.get("oos_sessions") or []
        suffix = f"{dates[0].isoformat()}..{dates[-1].isoformat()} ({len(dates)})" if dates else "none"
        return f"OOS {suffix}"
    dates = info.get("sessions") or []
    return f"Full ({len(dates)})" if dates else "Full"


def format_promoted_validation(
    result: RunResult,
    info: dict | None = None,
    meta: dict | None = None,
) -> str:
    """Promoted-configuration validation report (Full/IS/OOS + monthly/quarterly)."""
    info = info or {}
    lines = [
        "Promoted configuration validation (offline)  |  live settings.json untouched",
        "",
    ]
    if meta:
        lines.append(f"Source: {meta.get('source', 'n/a')}")
        if meta.get("bars_cache"):
            lines.append(f"Bars cache: {meta['bars_cache']} (24h Globex + RTH, useRTH=False)")
        lines.append(
            f"Sessions: {meta.get('sessions', 'n/a')}    "
            "Bars: " + ", ".join(f"{s} {meta.get('bars', {}).get(s, 0)}" for s in TRADE_SYMBOLS)
        )
        lines.append(
            f"Commission: ${meta.get('commission', DEFAULT_COMMISSION_PER_CONTRACT):.2f}/contract/side"
            f"    Slippage: {meta.get('slippage_ticks', DEFAULT_SLIPPAGE_TICKS)} tick adverse"
        )
        spliced = meta.get("spliced_contracts") or {}
        if spliced:
            for root in ("MES", "MNQ", "M2K"):
                rows = spliced.get(root) or []
                if rows:
                    parts = []
                    for row in rows:
                        front = str(row.get("local_symbol") or "")
                        fetched = str(row.get("fetched_local_symbol") or front)
                        parts.append(
                            f"{fetched} (front {front})" if fetched != front else fetched
                        )
                    lines.append(f"Spliced {root}: " + ", ".join(parts))
        before = str(meta.get("settings_sha256_before") or "")
        after = str(meta.get("settings_sha256_after") or "")
        if before or after:
            lines.append(
                f"settings.json sha256 before={before[:12] or 'n/a'} "
                f"after={after[:12] or 'n/a'} identical={before == after and bool(before)}"
            )
    lines.append(
        "Pinned promoted config: Symmetric RSI 30/70, SL 0.30%, TP1 1 @ +0.15%, "
        "TP2 1 @ +0.30% (static), 1 runner, trail 0%, Morning+Afternoon entry windows "
        "08:50-11:30 & 13:30-14:45 CT, 15m ADX(14) < 25, 2-strike lockout on, "
        "MAX_CONCURRENT_SAME_SIDE=1, EMA-slope filter off, blackout 08:30-08:50 CT. "
        "All distances anchor off the actual fill."
    )
    differ = info.get("live_settings_differ") or []
    if differ:
        lines.append(
            "Live settings.json differed from the pinned promoted values on: "
            + ", ".join(differ)
            + " (validation used the pinned values; the file was not changed)."
        )
    boundary = info.get("boundary")
    if boundary:
        lines.append(
            f"Walk-forward boundary {boundary.isoformat()}: "
            f"{_promoted_period_label('IS', info)} vs {_promoted_period_label('OOS', info)}. "
            "One continuous simulation; IS/OOS and calendar buckets slice its closed trades."
        )

    def _cells(stats: dict, max_dd: float) -> tuple[str, str, str, str, str, str]:
        pf = "n/a" if stats["trades"] == 0 else _fmt_ratio(float(stats["profit_factor"]))
        return (
            str(stats["trades"]),
            f"{float(stats['win_rate']) * 100:.1f}",
            _fmt_money(float(stats["net_pnl"])),
            pf,
            _fmt_money(-float(max_dd)),
            _fmt_money(float(stats["worst_day"])),
        )

    headers = ("Period", "Trades", "Win%", "Net PnL", "PF", "Max DD", "Worst Day")
    body = []
    for key, label in (("full", "Full"), ("is", "IS"), ("oos", "OOS")):
        stats = info.get(key) or {}
        if not stats:
            continue
        max_dd = (
            float(info.get("max_drawdown_cashflow") or 0.0)
            if key == "full"
            else float(stats.get("max_drawdown") or 0.0)
        )
        body.append((_promoted_period_label(label, info),) + _cells(stats, max_dd))
    lines.extend(_validation_table(headers, body))
    lines.append(
        f"Full-period cashflow Max DD {_fmt_money(-float(info.get('max_drawdown_cashflow') or 0.0))}; "
        f"cashflow worst single-day loss {_fmt_money(float(info.get('worst_day_loss_cashflow') or 0.0))}; "
        f"longest consecutive losing-session run {int(info.get('consec_losing_days') or 0)}."
    )
    for title, bucket_key in (("Monthly breakdown", "monthly"), ("Quarterly breakdown", "quarterly")):
        buckets = info.get(bucket_key) or []
        lines.append("")
        lines.append(title + " (by Chicago close date):")
        if not buckets:
            lines.append("  no closed trades")
            continue
        bucket_headers = (title.split()[0], "Trades", "Win%", "Net PnL", "PF", "Max DD", "Worst Day")
        bucket_body = [
            (label,) + _cells(stats, float(stats.get("max_drawdown") or 0.0))
            for label, stats in buckets
        ]
        lines.extend(_validation_table(bucket_headers, bucket_body))
    blocks = info.get("blocks") or result.blocks or {}
    if blocks:
        lines.append("")
        lines.append(
            "Entry blocks: "
            + ", ".join(f"{token}={int(blocks.get(token) or 0)}" for token in blocks)
        )
    lines.append(
        "Notes: backtester regime tokens SKIP_ADX_CHOP / SKIP_RTH_WINDOW correspond to live "
        "SKIP_ADX_REGIME / SKIP_SESSION_WINDOW; the backtest gate runs pre-basket while the live "
        "gate runs after basket selection, so counts differ slightly from live logs. Spliced bars "
        "are raw per-contract traded prices with no roll adjustment. Treat buckets under ~10 "
        "trades as noise."
    )
    return "\n".join(lines)


# --- Promoted Q3 diagnostic (--diagnose-promoted). ---
# Why did Jul-Sep 2026 lose at PF 0.55 despite a near-coin-flip win rate?
# The baseline leg-pattern census counts TP1-first-then-full-stop
# reversals per quarter; Fix A (breakeven stop after TP1) and Fix B
# (15m ATR% volatility floor) are then replayed on the same May-Dec
# slice. Diagnostic only — neither fix is wired into live settings.
DIAG_START = date(2026, 5, 1)
DIAG_ATR_FLOORS = (0.10, 0.15, 0.20, 0.25, 0.30)
DIAG_QUARTERS = ("2026-Q2", "2026-Q3", "2026-Q4")
DIAG_PATTERN_ORDER = (
    "TP1 then STOP",
    "TP1+TP2 then exit",
    "TP1 then FLATTEN",
    "STOP (no TP1)",
    "FLATTEN (no TP1)",
)


def _trade_leg_pattern(trade: dict) -> str:
    """Coarse exit-shape label for one closed trade's leg sequence."""
    types = [
        str(leg.get("type") or "")
        for leg in (trade.get("legs") or [])
        if isinstance(leg, dict)
    ]
    has_tp1 = "TP1" in types
    has_tp2 = "TP2" in types
    has_stop = "STOP" in types
    if has_tp1 and has_tp2:
        return "TP1+TP2 then exit"
    if has_tp1 and has_stop:
        return "TP1 then STOP"
    if has_tp1:
        return "TP1 then FLATTEN"
    if has_stop:
        return "STOP (no TP1)"
    return "FLATTEN (no TP1)"


def _pattern_stats(trades: list) -> dict:
    """Trade count and net PnL per leg pattern (DIAG_PATTERN_ORDER first)."""
    grouped: dict[str, dict] = {}
    for trade in trades or []:
        if not isinstance(trade, dict):
            continue
        pattern = _trade_leg_pattern(trade)
        bucket = grouped.setdefault(pattern, {"trades": 0, "net_pnl": 0.0})
        bucket["trades"] += 1
        bucket["net_pnl"] += float(trade.get("pnl") or 0.0)
    ordered = {}
    for pattern in DIAG_PATTERN_ORDER:
        if pattern in grouped:
            ordered[pattern] = grouped[pattern]
    for pattern in sorted(grouped):
        ordered.setdefault(pattern, grouped[pattern])
    return ordered


def _quarter_bucket_stats(trades: list) -> dict:
    """Closed-trade stats per DIAG_QUARTERS bucket (empty buckets kept)."""
    buckets: dict[str, list] = {key: [] for key in DIAG_QUARTERS}
    for trade in trades or []:
        day = _trade_closed_day(trade)
        if day is None:
            continue
        key = _promoted_bucket_key(day, "quarter")
        if key in buckets:
            buckets[key].append(trade)
    return {key: _trade_bucket_stats(rows) for key, rows in buckets.items()}


def _diagnostic_variant_specs(atr_floors=DIAG_ATR_FLOORS) -> list[tuple[str, dict]]:
    """Baseline, Fix A, Fix B grid, and Fix A+B at the median floor."""
    specs: list[tuple[str, dict]] = [
        ("Baseline", {}),
        ("Fix A BE-stop", {"breakeven_after_tp1": True}),
    ]
    floors = [float(floor) for floor in atr_floors]
    for floor in floors:
        specs.append((f"Fix B ATR>={floor:g}%", {"atr15_min_pct": float(floor)}))
    if floors:
        median_floor = floors[len(floors) // 2]
        specs.append(
            (
                f"Fix A+B ATR>={median_floor:g}%",
                {"breakeven_after_tp1": True, "atr15_min_pct": float(median_floor)},
            )
        )
    return specs


def run_promoted_diagnostic(
    steps: list[Step],
    settings: dict,
    *,
    commission: float = DEFAULT_COMMISSION_PER_CONTRACT,
    slippage_ticks: int = DEFAULT_SLIPPAGE_TICKS,
    atr_floors=DIAG_ATR_FLOORS,
) -> tuple[list[dict], dict]:
    """Baseline leg-pattern census plus Fix A / Fix B replays (May-Dec slice).

    ``steps`` is the caller's already-sliced May-Dec step list. Every
    variant runs the pinned promoted configuration; buckets are
    Q2/Q3/Q4 by Chicago close date plus the slice Full.
    """
    active = promoted_settings(settings)
    mode = promoted_guard_mode(active)
    base_kwargs = dict(
        commission=commission,
        slippage_ticks=slippage_ticks,
        stop_pct=0.30,
        target_pct=0.30,
        trail_pct=0.0,
        dynamic_tp2=False,
        min_ema9_stretch_pct=0.0,
        adx_max=25.0,
        entry_windows=REGIME_MORNING_AFTERNOON_WINDOWS,
    )
    rows: list[dict] = []
    for label, extra in _diagnostic_variant_specs(atr_floors):
        result = simulate(steps, active, mode, **{**base_kwargs, **extra})
        result.label = label
        rows.append(
            {
                "label": label,
                "result": result,
                "buckets": _quarter_bucket_stats(result.trades),
                "full": _trade_bucket_stats(result.trades),
                "full_max_drawdown": float(result.max_drawdown),
            }
        )
    baseline = rows[0]["result"] if rows else None
    patterns: dict[str, dict] = {}
    for quarter in DIAG_QUARTERS:
        quarter_trades = [
            trade
            for trade in (baseline.trades if baseline else [])
            if (day := _trade_closed_day(trade)) is not None
            and _promoted_bucket_key(day, "quarter") == quarter
        ]
        patterns[quarter] = _pattern_stats(quarter_trades)
    sessions = sorted({step.time.astimezone(CT).date() for step in steps or []})
    info = {
        "patterns": patterns,
        "sessions": sessions,
        "blocks": dict(baseline.blocks) if baseline else {},
        "atr_floors": [float(floor) for floor in atr_floors],
    }
    return rows, info


def format_promoted_diagnostic(
    rows: list[dict],
    info: dict | None = None,
    meta: dict | None = None,
) -> str:
    """Q3 leg-pattern census + Fix A/Fix B variant table (May-Dec slice)."""
    info = info or {}
    lines = [
        "Promoted Q3 diagnostic (May-Dec slice, offline)  |  live settings.json untouched",
        "",
    ]
    if meta:
        lines.append(f"Source: {meta.get('source', 'n/a')}")
        if meta.get("bars_cache"):
            lines.append(f"Bars cache: {meta['bars_cache']} (24h Globex + RTH, useRTH=False)")
        lines.append(
            f"Sessions: {meta.get('sessions', 'n/a')}    "
            "Bars: " + ", ".join(f"{s} {meta.get('bars', {}).get(s, 0)}" for s in TRADE_SYMBOLS)
        )
        spliced = meta.get("spliced_contracts") or {}
        if spliced:
            for root in ("MES", "MNQ", "M2K"):
                parts = []
                for row in spliced.get(root) or []:
                    front = str(row.get("local_symbol") or "")
                    fetched = str(row.get("fetched_local_symbol") or front)
                    parts.append(f"{fetched} (front {front})" if fetched != front else fetched)
                if parts:
                    lines.append(f"Spliced {root}: " + ", ".join(parts))
        before = str(meta.get("settings_sha256_before") or "")
        after = str(meta.get("settings_sha256_after") or "")
        if before or after:
            lines.append(
                f"settings.json sha256 before={before[:12] or 'n/a'} "
                f"after={after[:12] or 'n/a'} identical={before == after and bool(before)}"
            )
    sessions = info.get("sessions") or []
    if sessions:
        lines.append(
            f"Diagnostic slice: {sessions[0].isoformat()}..{sessions[-1].isoformat()} "
            f"({len(sessions)} sessions, from {DIAG_START.isoformat()}); "
            "Q2 = May-Jun trades only (no Apr trades in the validation run)."
        )
    patterns = info.get("patterns") or {}
    lines.append("")
    lines.append("Baseline leg patterns by quarter (closed trades):")
    pattern_body = []
    for quarter in DIAG_QUARTERS:
        quarter_patterns = patterns.get(quarter) or {}
        if not quarter_patterns:
            pattern_body.append((quarter, "(no trades)", "0", _fmt_money(0.0)))
            continue
        for pattern, stats in quarter_patterns.items():
            pattern_body.append(
                (quarter, pattern, str(stats["trades"]), _fmt_money(float(stats["net_pnl"])))
            )
    lines.extend(
        _validation_table(("Quarter", "Pattern", "Trades", "Net PnL"), pattern_body)
    )
    q3_tp1_stop = (patterns.get("2026-Q3") or {}).get("TP1 then STOP") or {}
    if q3_tp1_stop:
        lines.append(
            f"Q3 TP1-then-STOP reversals: {int(q3_tp1_stop['trades'])} trades, "
            f"net {_fmt_money(float(q3_tp1_stop['net_pnl']))} — these are the "
            "trades Fix A (breakeven stop after TP1) is meant to rescue."
        )
    lines.append("")
    lines.append("Variant comparison (promoted config; Full = May-Dec slice):")
    headers = ("Variant", "Period", "Trades", "Net PnL", "PF", "Max DD")
    body = []
    for row in rows or []:
        for period in (*DIAG_QUARTERS, "Full"):
            if period == "Full":
                stats = row["full"]
                max_dd = float(row["full_max_drawdown"])
            else:
                stats = (row["buckets"] or {}).get(period) or {}
                max_dd = float(stats.get("max_drawdown") or 0.0)
            if not stats:
                continue
            pf = "n/a" if int(stats.get("trades") or 0) == 0 else _fmt_ratio(float(stats["profit_factor"]))
            body.append(
                (
                    str(row["label"]),
                    period.replace("2026-", ""),
                    str(int(stats.get("trades") or 0)),
                    _fmt_money(float(stats.get("net_pnl") or 0.0)),
                    pf,
                    _fmt_money(-max_dd),
                )
            )
    lines.extend(_validation_table(headers, body))
    blocks = info.get("blocks") or {}
    if blocks:
        lines.append("")
        lines.append(
            "Baseline entry blocks: "
            + ", ".join(f"{token}={int(blocks.get(token) or 0)}" for token in blocks)
        )
    lines.append(
        "Notes: Fix A tightens the stop to entry breakeven on the bar after TP1 fills "
        "(same-bar stop already checked first); Fix B blocks entries whose last completed "
        "15m ATR% is below the floor (missing ATR fails closed) inside the same pre-basket "
        "regime gate. Both are offline diagnostics on the in-sample May-Dec slice — not "
        "live evidence. Treat buckets under ~10 trades as noise."
    )
    return "\n".join(lines)


# --- Trend candidates (--sweep-trend) on the May-Dec 2026 slice. ---
# T1 ORB (15m/30m) + T2 EMA pullback + T3 Donchian + T4 VWAP, detected
# by strategies.trend_following on completed bars and replayed here
# through the same fill/exit engine as the mean-reversion simulate()
# (next-open fills, slippage, commission, scaled _manage_bar bracket,
# session flatten). Trend bracket: stop 0.40%, TP1 +0.30%, TP2 +0.60%
# static, runner trail 0.30% after TP2 (tightens per the shared
# trader.effective_runner_trail_pct rule past +0.40% profit).
# Arbitration mirrors live guards: opening blackout, RTH window,
# per-symbol flat lock, per-symbol exit cooldown, cross-basket
# 2-strike lockout, same-side cap 1. Walk-forward halves are calendar
# IS = May-Sep 2026, OOS = Oct-Dec 2026 by Chicago close date; the
# promotion gate (positive Net PnL and PF > 1.25 in BOTH halves) lives
# in strategies.trend_following.passes_walk_forward.
TREND_WF_IS_END = date(2026, 9, 30)
TREND_BLOCK_TOKENS = (
    "SKIP_OPEN_BLACKOUT",
    "SKIP_RTH_WINDOW",
    "SKIP_FLAT_LOCK",
    "SKIP_COOLDOWN",
    "SKIP_2STRIKE_LOCKOUT",
    "SKIP_BASKET_RANK",
)


def simulate_trend(
    frames: dict[str, pd.DataFrame],
    signals: list[dict],
    settings: dict,
    *,
    commission: float = DEFAULT_COMMISSION_PER_CONTRACT,
    slippage_ticks: int = DEFAULT_SLIPPAGE_TICKS,
    label: str = "Trend",
    entry_windows: tuple[tuple[int, int], ...] | None = None,
) -> RunResult:
    """Replay trend signals through the shared bracket/fill engine.

    ``signals`` are detector dicts (see strategies.trend_following)
    keyed by completed-bar close. Fills happen on the next replay
    minute's 1m open with adverse slippage, exactly like ``simulate``;
    exits use the scaled TP1/TP2/runner bracket from
    ``anchor_bracket`` (stop 0.40%, target 0.60%, static TP2) driven by
    ``_manage_bar`` with the trend trail. ``entry_windows`` (CT
    minutes-of-day, inclusive) replaces the settings RTH window for
    trend entries when given. Pure: no sockets, no files.
    """
    from strategies.trend_following import TREND_STOP_PCT, TREND_TARGET_PCT, TREND_TRAIL_PCT

    active = coerce_settings(settings)
    mode = GuardMode(
        label,
        blackout=True,
        strike_lockout=True,
        ema_slope=False,
        max_same_side=1,
        blackout_start=str(active.get("OPEN_BLACKOUT_START_CT") or "08:30"),
        blackout_end=str(active.get("OPEN_BLACKOUT_END_CT") or "08:50"),
        slope_multiplier=float(active["EMA_SLOPE_ATR_MULTIPLIER"]),
    )
    bars_by_symbol: dict[str, dict[int, Bar]] = {}
    for symbol, frame in (frames or {}).items():
        by_close: dict[int, Bar] = {}
        if frame is not None and not frame.empty:
            opens = pd.to_datetime(frame["date"], utc=True)
            for row, opened in zip(frame.itertuples(index=False), opens):
                by_close[int(opened.value) + 60 * 1_000_000_000] = Bar(
                    float(row.open), float(row.high), float(row.low), float(row.close)
                )
        bars_by_symbol[symbol] = by_close
    signals_by_ns: dict[int, list[dict]] = {}
    for signal in signals or []:
        signals_by_ns.setdefault(int(signal["close_ns"]), []).append(signal)
    symbol_order = {symbol: i for i, symbol in enumerate(TRADE_SYMBOLS)}

    blocks = {token: 0 for token in TREND_BLOCK_TOKENS}
    positions: dict[str, _Position] = {}
    pending: dict[str, _Pending] = {}
    closed_trades: list[dict] = []
    cashflows: list[tuple[datetime, float]] = []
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
        cooldowns[pos.symbol] = (
            cooldown_until(
                when,
                trade["pnl"],
                float(active["COOLDOWN_LOSS_MINUTES"]),
                float(active["COOLDOWN_WIN_MINUTES"]),
            ),
            classify_exit(trade["pnl"]),
        )

    clock = _clock(frames)
    for index, stamp in enumerate(clock):
        step_time = _to_ct(stamp)
        close_ns = int(stamp.value)
        day = step_time.date()
        if current_day != day:
            current_day = day
            daily_realized = 0.0
            halted = False
            pending.clear()

        expired = [
            symbol
            for symbol, order in pending.items()
            if (step_time - order.signal_time).total_seconds() > MAX_SIGNAL_AGE_SECONDS
        ]
        for symbol in expired:
            pending.pop(symbol, None)

        for symbol, order in list(pending.items()):
            bar = bars_by_symbol.get(symbol, {}).get(close_ns)
            if bar is None or symbol in positions:
                continue
            root = SYMBOLS.get(symbol, symbol)
            tick = float(FUTURE_TICK.get(root, 0.01))
            fill = slip_price(order.side, bar.open, tick, slippage_ticks)
            bracket = anchor_bracket(
                symbol, order.side, order.reference, fill, None,
                TREND_STOP_PCT, TREND_TARGET_PCT, dynamic_tp2=False,
            )
            pending.pop(symbol, None)
            entry_fee = commission_cost(REQUIRED_ORDER_QTY, commission)
            _remember([(step_time, -entry_fee)])
            if bracket is None:
                exit_price = slip_price(_exit_side(order.side), fill, tick, slippage_ticks)
                scratch = net_leg_pnl(symbol, order.side, fill, exit_price, REQUIRED_ORDER_QTY, commission)
                _remember([(step_time, scratch)])
                closed_trades.append(
                    {
                        "symbol": symbol, "side": order.side, "direction": order.direction,
                        "status": "CLOSED", "entry_price": fill,
                        "entry_time": step_time.isoformat(), "closed_at": step_time.isoformat(),
                        "quantity": int(REQUIRED_ORDER_QTY), "pnl": -entry_fee + scratch,
                        "legs": [{"type": "FLATTEN", "price": exit_price, "qty": int(REQUIRED_ORDER_QTY), "pnl": scratch}],
                    }
                )
                continue
            positions[symbol] = _Position(
                symbol=symbol, side=order.side, direction=order.direction,
                entry_price=fill, entry_time=step_time, qty=int(REQUIRED_ORDER_QTY),
                tp1=bracket["tp1"], tp2=bracket["tp2"], stop=bracket["stop"],
                initial_stop=bracket["stop"], tick=bracket["tick"],
                tp1_qty=bracket["tp1_qty"], tp2_qty=bracket["tp2_qty"],
                runner_qty=bracket["runner_qty"], stop_pct=float(TREND_STOP_PCT),
                trail_pct=float(TREND_TRAIL_PCT), realized=-entry_fee,
            )

        step_bars = {
            symbol: bars_by_symbol.get(symbol, {}).get(close_ns)
            for symbol in TRADE_SYMBOLS
        }
        for symbol, pos in list(positions.items()):
            bar = step_bars.get(symbol)
            if bar is None or pos.closed:
                continue
            _remember(_manage_bar(pos, bar, step_time, commission, slippage_ticks))
            if pos.closed:
                _finish(pos, step_time)
                positions.pop(symbol, None)

        marked = daily_realized + sum(
            _mark(pos, step_bars[pos.symbol].close)
            for pos in positions.values()
            if step_bars.get(pos.symbol) is not None
        )
        if loss_limit_breached(marked, float(active["MAX_DAILY_LOSS"])):
            halted = True
        if halted:
            for symbol, pos in list(positions.items()):
                bar = step_bars.get(symbol)
                if bar is None or pos.closed:
                    continue
                _remember(_flatten_position(pos, bar, step_time, commission, slippage_ticks))
                _finish(pos, step_time)
                positions.pop(symbol, None)
            pending.clear()
        else:
            minute_signals = signals_by_ns.get(close_ns) or []
            if minute_signals:
                counts = {"LONG": 0, "SHORT": 0}
                for pos in positions.values():
                    counts[pos.direction] = counts.get(pos.direction, 0) + 1
                for order in pending.values():
                    counts[order.direction] = counts.get(order.direction, 0) + 1
                strike_state = directional_strike_state(closed_trades, now=step_time)
                for signal in sorted(
                    minute_signals,
                    key=lambda row: symbol_order.get(str(row.get("symbol")), 99),
                ):
                    symbol = str(signal.get("symbol") or "")
                    direction = str(signal.get("direction") or "")
                    side = str(signal.get("side") or "")
                    if symbol not in TRADE_SYMBOLS or direction not in counts:
                        continue
                    if open_blackout_reason(
                        step_time, mode.blackout_start, mode.blackout_end
                    ):
                        blocks["SKIP_OPEN_BLACKOUT"] += 1
                        continue
                    if entry_windows is not None:
                        minute_now = _minute_of(step_time)
                        in_windows = any(
                            int(start) <= minute_now <= int(end)
                            for start, end in entry_windows
                        )
                    else:
                        in_windows = in_entry_window(
                            step_time,
                            str(active.get("RTH_START_CT") or "08:45") or None,
                            str(active.get("RTH_END_CT") or "14:55") or None,
                        )
                    if not in_windows:
                        blocks["SKIP_RTH_WINDOW"] += 1
                        continue
                    if symbol in positions or symbol in pending:
                        blocks["SKIP_FLAT_LOCK"] += 1
                        continue
                    cool_until, _kind = cooldowns.get(symbol, (None, None))
                    if cool_until is not None and step_time < cool_until:
                        blocks["SKIP_COOLDOWN"] += 1
                        continue
                    if strike_lockout_reason(strike_state, direction):
                        blocks["SKIP_2STRIKE_LOCKOUT"] += 1
                        continue
                    if counts[direction] >= mode.max_same_side:
                        blocks["SKIP_BASKET_RANK"] += 1
                        continue
                    pending[symbol] = _Pending(
                        symbol=symbol, side=side, direction=direction,
                        reference=float(signal["reference_price"]),
                        signal_time=step_time, ema50=None,
                    )
                    counts[direction] += 1

        nxt = clock[index + 1] if index + 1 < len(clock) else None
        nxt_day = _to_ct(nxt).date() if nxt is not None else None
        session_over = nxt_day != day or _minute_of(step_time) >= REPLAY_END_MIN
        if session_over:
            for symbol, pos in list(positions.items()):
                bar = step_bars.get(symbol)
                if bar is None or pos.closed:
                    continue
                _remember(_flatten_position(pos, bar, step_time, commission, slippage_ticks))
                _finish(pos, step_time)
                positions.pop(symbol, None)
            pending.clear()

    result_trades = [trade for trade in closed_trades if trade.get("status") == "CLOSED"]
    return _metrics(mode.name, result_trades, cashflows, blocks, mode)


# --- Shared-capacity portfolio (--sweep-portfolio). ---
# MR (promoted gates) and one trend candidate replay in ONE loop over
# the MR steps with shared account state: shared same-side cap 1,
# shared per-symbol flat lock + exit cooldowns, SHARED 2-strike
# lockout (combined closed trades, both strategies), shared daily-loss
# halt, and a shared 15% account drawdown shield on marked equity
# (equity_base + cumulative cashflows + unrealized marks; the latch
# blocks new entries only, exits keep working — same semantics as the
# live trader shield). MR candidates arbitrate before trend candidates
# each minute (incumbent priority; same-minute same-direction clashes
# across strategies are rare because the ADX gates are disjoint).
TREND_SESSION_FILTERS = {
    "Full RTH": None,
    "08:50-14:45": ((8 * 60 + 50, 14 * 60 + 45),),
    "Morning+Afternoon": REGIME_MORNING_AFTERNOON_WINDOWS,
}
TREND_ADX_GRID = (25.0, 28.0, 30.0, 32.0)
PORTFOLIO_EQUITY_BASE = 100_000.0
PORTFOLIO_BLOCK_TOKENS = (
    *GUARD_TOKENS,
    *REGIME_BLOCK_TOKENS,
    *TREND_BLOCK_TOKENS,
    "SKIP_ACCOUNT_DRAWDOWN",
)


def simulate_portfolio(
    steps: list[Step],
    trend_signals: list[dict],
    settings: dict,
    guards: GuardMode,
    *,
    commission: float = DEFAULT_COMMISSION_PER_CONTRACT,
    slippage_ticks: int = DEFAULT_SLIPPAGE_TICKS,
    stop_pct: float = 0.30,
    target_pct: float = 0.30,
    trail_pct: float = 0.0,
    dynamic_tp2: bool = False,
    adx_max: float | None = 25.0,
    atr15_min_pct: float | None = 0.15,
    mr_entry_windows: tuple[tuple[int, int], ...] | None = REGIME_MORNING_AFTERNOON_WINDOWS,
    trend_entry_windows: tuple[tuple[int, int], ...] | None = None,
    equity_base: float = PORTFOLIO_EQUITY_BASE,
    max_account_drawdown_pct: float = 15.0,
    label: str = "Portfolio",
    confluence_min_indexes: int | None = None,
    confluence_boost_splits: tuple[int, int, int] | None = None,
    confluence_tag: bool = False,
    globex_day: bool = False,
) -> tuple[RunResult, dict]:
    """One shared-account replay of MR steps + trend signals.

    MR legs use the promoted bracket/gates exactly as ``simulate``
    (pre-basket regime gate, basket ranking, ``decide_entry``); trend
    legs use the TREND_* bracket and the ``simulate_trend`` entry
    checks. Capacity (flat lock, same-side cap, cooldowns, 2-strike,
    daily halt) and the drawdown shield are shared across both.
    Returns (RunResult, shield info). Pure: no sockets, no files.

    ``--test-confluence`` hooks (MR legs only, trend legs untouched):
    ``confluence_min_indexes`` admits an MR candidate only when at
    least that many of MES/MNQ/M2K align on the signal bar (see
    :func:`confluence_alignment`); ``confluence_boost_splits`` enters
    3-index-aligned MR candidates at those (TP1, TP2, runner) legs
    instead of the live 1/1/1 x3; ``confluence_tag`` only records the
    alignment count on each closed MR trade. All default off, so
    existing replays are unchanged.

    ``globex_day`` (session-hours diagnostic only) anchors the
    trading day at the 17:00 CT Globex reopen instead of CT midnight:
    daily-loss resets and pending expiry roll at 17:00, and open
    positions flatten on the last step before the 16:00-17:00 CT
    maintenance halt (no step prints inside the halt in the cache)
    instead of the legacy 15:15/day-change flatten. Pending entries
    signalled just before the halt expire at the rollover rather
    than filling across it. The 2-strike counter inside
    ``decide_entry`` keeps its live CT-calendar buckets either way.
    """
    from strategies.trend_following import TREND_STOP_PCT, TREND_TARGET_PCT, TREND_TRAIL_PCT

    active = coerce_settings(settings)
    trend_by_ns: dict[int, list[dict]] = {}
    for signal in trend_signals or []:
        trend_by_ns.setdefault(int(signal["close_ns"]), []).append(signal)
    symbol_order = {symbol: i for i, symbol in enumerate(TRADE_SYMBOLS)}

    blocks = {token: 0 for token in PORTFOLIO_BLOCK_TOKENS}
    positions: dict[str, _Position] = {}
    pending: dict[str, _Pending] = {}
    closed_trades: list[dict] = []
    cashflows: list[tuple[datetime, float]] = []
    last_order: dict[tuple[str, str], float] = {}
    cooldowns: dict[str, tuple[datetime, str]] = {}
    daily_realized = 0.0
    cash_total = 0.0
    halted = False
    current_day = None
    equity_peak = float(equity_base)
    equity_min = float(equity_base)
    shield_latched = False
    shield_trips = 0

    def _replay_day(moment: datetime):
        ct_moment = moment.astimezone(CT) if moment.tzinfo else moment.replace(tzinfo=CT)
        if globex_day:
            return (ct_moment - timedelta(hours=17)).date()
        return ct_moment.date()

    def _remember(events: list[tuple[datetime, float]]) -> None:
        nonlocal daily_realized, cash_total
        for moment, cash in events:
            cashflows.append((moment, cash))
            daily_realized += cash
            cash_total += cash

    def _finish(pos: _Position, when: datetime) -> None:
        trade = _close_position(pos, when, closed_trades)
        cooldowns[pos.symbol] = (
            cooldown_until(
                when,
                trade["pnl"],
                float(active["COOLDOWN_LOSS_MINUTES"]),
                float(active["COOLDOWN_WIN_MINUTES"]),
            ),
            classify_exit(trade["pnl"]),
        )

    for index, step in enumerate(steps):
        day = _replay_day(step.time)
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
            if order.source == "trend":
                bracket = anchor_bracket(
                    symbol, order.side, order.reference, fill, None,
                    TREND_STOP_PCT, TREND_TARGET_PCT, dynamic_tp2=False,
                )
                pos_trail = float(TREND_TRAIL_PCT)
                pos_stop_pct = float(TREND_STOP_PCT)
            else:
                bracket = anchor_bracket(
                    symbol, order.side, order.reference, fill, order.ema50,
                    stop_pct, target_pct, dynamic_tp2=dynamic_tp2,
                    splits=order.splits,
                )
                pos_trail = float(trail_pct)
                pos_stop_pct = float(stop_pct)
            pending.pop(symbol, None)
            order_qty = int(getattr(order, "qty", REQUIRED_ORDER_QTY) or REQUIRED_ORDER_QTY)
            entry_fee = commission_cost(order_qty, commission)
            _remember([(step.time, -entry_fee)])
            if bracket is None:
                exit_price = slip_price(_exit_side(order.side), fill, tick, slippage_ticks)
                scratch = net_leg_pnl(symbol, order.side, fill, exit_price, order_qty, commission)
                _remember([(step.time, scratch)])
                invalid_trade = {
                    "symbol": symbol, "side": order.side, "direction": order.direction,
                    "source": order.source, "status": "CLOSED", "entry_price": fill,
                    "entry_time": step.time.isoformat(), "closed_at": step.time.isoformat(),
                    "quantity": int(order_qty), "pnl": -entry_fee + scratch,
                    "legs": [{"type": "FLATTEN", "price": exit_price, "qty": int(order_qty), "pnl": scratch}],
                }
                if getattr(order, "confluence_indexes", None) is not None:
                    invalid_trade["confluence_indexes"] = int(order.confluence_indexes)
                closed_trades.append(invalid_trade)
                continue
            positions[symbol] = _Position(
                symbol=symbol, side=order.side, direction=order.direction,
                entry_price=fill, entry_time=step.time, qty=int(order_qty),
                tp1=bracket["tp1"], tp2=bracket["tp2"], stop=bracket["stop"],
                initial_stop=bracket["stop"], tick=bracket["tick"],
                tp1_qty=bracket["tp1_qty"], tp2_qty=bracket["tp2_qty"],
                runner_qty=bracket["runner_qty"], stop_pct=pos_stop_pct,
                trail_pct=pos_trail, realized=-entry_fee, source=order.source,
                confluence_indexes=getattr(order, "confluence_indexes", None),
            )

        for symbol, pos in list(positions.items()):
            bar = step.bars.get(symbol)
            if bar is None or pos.closed:
                continue
            _remember(_manage_bar(pos, bar, step.time, commission, slippage_ticks))
            if pos.closed:
                _finish(pos, step.time)
                positions.pop(symbol, None)
                continue
            ema = step.ema50.get(symbol)
            if pos.source == "mr" and dynamic_tp2 and ema and not pos.tp2_done and not pos.trailing:
                updated = dynamic_tp2_price(
                    pos.side, pos.entry_price, ema, pos.stop_pct, pos.tick,
                    fallback=pos.tp2, tp1_price=pos.tp1,
                )
                if updated and abs(float(updated) - pos.tp2) >= pos.tick - 1e-9:
                    pos.tp2 = float(updated)

        marked_now = _daily_mark(positions, step, daily_realized)
        if loss_limit_breached(marked_now, float(active["MAX_DAILY_LOSS"])):
            halted = True

        # Shared account drawdown shield on marked equity (never resets
        # at the day boundary; latch blocks entries only).
        equity_now = float(equity_base) + cash_total + sum(
            _mark(pos, step.bars[pos.symbol].close)
            for pos in positions.values()
            if step.bars.get(pos.symbol) is not None
        )
        equity_peak = max(equity_peak, equity_now)
        equity_min = min(equity_min, equity_now)
        if not shield_latched and drawdown_limit_breached(
            equity_peak, equity_now, max_account_drawdown_pct
        ):
            shield_latched = True
            shield_trips += 1

        if halted:
            for symbol, pos in list(positions.items()):
                bar = step.bars.get(symbol)
                if bar is None or pos.closed:
                    continue
                _remember(_flatten_position(pos, bar, step.time, commission, slippage_ticks))
                _finish(pos, step.time)
                positions.pop(symbol, None)
            pending.clear()
        else:
            step_ns = int(pd.Timestamp(step.time).value)
            minute_trend = trend_by_ns.get(step_ns) or []
            if step.alerts or minute_trend:
                counts = {"LONG": 0, "SHORT": 0}
                for pos in positions.values():
                    counts[pos.direction] = counts.get(pos.direction, 0) + 1
                for order in pending.values():
                    counts[order.direction] = counts.get(order.direction, 0) + 1
                # MR candidates: pre-basket regime gate (as in _enter),
                # then shared-count basket ranking.
                mr_selected: list[dict] = []
                if step.alerts:
                    minute_now = _minute_of(step.time)
                    adx_by = getattr(step, "adx15", {}) or {}
                    atr_by = getattr(step, "atr15_pct", {}) or {}
                    eligible = []
                    for alert in step.alerts:
                        parsed = intent_from_alert(alert)
                        if parsed is None:
                            eligible.append(alert)
                            continue
                        sym, side = parsed
                        reason = regime_block_reason(
                            direction="LONG" if side == "BUY" else "SHORT",
                            minute_of_day=minute_now,
                            adx15=adx_by.get(sym),
                            vwap_z=None,
                            adx_max=adx_max,
                            vwap_band=None,
                            entry_windows=mr_entry_windows,
                            atr15_pct=atr_by.get(sym),
                            atr15_min_pct=atr15_min_pct,
                        )
                        if reason is not None:
                            blocks[reason] = blocks.get(reason, 0) + 1
                            continue
                        eligible.append(alert)
                    if eligible:
                        mr_selected, skipped = select_basket_candidates(
                            eligible, step.rows, active,
                            open_side_counts=dict(counts),
                            max_same_side=guards.max_same_side,
                        )
                        for _skip in skipped:
                            blocks["SKIP_BASKET_RANK"] += 1
                strike_state = directional_strike_state(closed_trades, now=step.time)
                candidates: list[tuple] = []
                for alert in mr_selected:
                    parsed = intent_from_alert(alert)
                    if parsed is None or alert.get("reference_price") is None:
                        continue
                    sym, side = parsed
                    candidates.append(
                        ("mr", sym, side, "LONG" if side == "BUY" else "SHORT", float(alert["reference_price"]), alert)  # type: ignore[arg-type]
                    )
                for signal in sorted(
                    minute_trend,
                    key=lambda row: symbol_order.get(str(row.get("symbol")), 99),
                ):
                    sym = str(signal.get("symbol") or "")
                    direction = str(signal.get("direction") or "")
                    if sym not in TRADE_SYMBOLS or direction not in counts:
                        continue
                    candidates.append(
                        ("trend", sym, str(signal.get("side") or ""), direction, float(signal["reference_price"]), signal)  # type: ignore[arg-type]
                    )
                for source, symbol, side, direction, reference, payload in candidates:
                    alignment = None
                    boost_splits = None
                    if source == "mr" and (
                        confluence_tag
                        or confluence_min_indexes is not None
                        or confluence_boost_splits is not None
                    ):
                        alignment = confluence_alignment(step, direction, active)
                        if (
                            confluence_min_indexes is not None
                            and alignment < int(confluence_min_indexes)
                        ):
                            blocks["SKIP_CONFLUENCE"] = blocks.get("SKIP_CONFLUENCE", 0) + 1
                            continue
                        if confluence_boost_splits is not None and alignment >= 3:
                            boost_splits = tuple(int(part) for part in confluence_boost_splits)
                    if shield_latched:
                        blocks["SKIP_ACCOUNT_DRAWDOWN"] += 1
                        continue
                    if symbol in positions or symbol in pending:
                        blocks["SKIP_FLAT_LOCK"] += 1
                        continue
                    cool_until, _kind = cooldowns.get(symbol, (None, None))
                    if cool_until is not None and step.time < cool_until:
                        blocks["SKIP_COOLDOWN"] += 1
                        continue
                    if counts[direction] >= guards.max_same_side:
                        blocks["SKIP_BASKET_RANK"] += 1
                        continue
                    if source == "trend":
                        if open_blackout_reason(step.time, guards.blackout_start, guards.blackout_end):
                            blocks["SKIP_OPEN_BLACKOUT"] += 1
                            continue
                        minute_now = _minute_of(step.time)
                        if trend_entry_windows is not None:
                            in_w = any(
                                int(s) <= minute_now <= int(e)
                                for s, e in trend_entry_windows
                            )
                        else:
                            in_w = in_entry_window(
                                step.time,
                                str(active.get("RTH_START_CT") or "08:45") or None,
                                str(active.get("RTH_END_CT") or "14:55") or None,
                            )
                        if not in_w:
                            blocks["SKIP_RTH_WINDOW"] += 1
                            continue
                        if strike_lockout_reason(strike_state, direction):
                            blocks["SKIP_2STRIKE_LOCKOUT"] += 1
                            continue
                    else:
                        allowed, reason = decide_entry(
                            payload, step.time, guards=guards, settings=active,
                            position_qty=0.0, pending_entries=0,
                            concurrent_positions=len(positions) + len(pending),
                            daily_pnl=marked_now, halted=False,
                            last_order_at=last_order.get((symbol, side)),
                            now_epoch=step.time.timestamp(),
                            exit_cooldown_active=False, exit_cooldown_kind=None,
                            closed_trades=closed_trades,
                            trend_metrics=step.trend5.get(symbol),
                            flat_block_reason=None,
                        )
                        if not allowed:
                            if any(token in reason for token in GUARD_TOKENS):
                                _count_token(blocks, reason)
                            elif "SKIP_" in reason:
                                token = reason.split(":")[0]
                                blocks[token] = blocks.get(token, 0) + 1
                            continue
                    pending[symbol] = _Pending(
                        symbol=symbol, side=side, direction=direction,
                        reference=float(reference), signal_time=step.time,
                        ema50=step.ema50.get(symbol) if source == "mr" else None,
                        source=source,
                        qty=int(sum(boost_splits)) if boost_splits else int(REQUIRED_ORDER_QTY),
                        splits=boost_splits,
                        confluence_indexes=alignment,
                    )
                    last_order[(symbol, side)] = step.time.timestamp()
                    counts[direction] += 1

        nxt = steps[index + 1] if index + 1 < len(steps) else None
        nxt_day = _replay_day(nxt.time) if nxt is not None else None
        if globex_day:
            session_over = nxt_day != day
        else:
            session_over = nxt_day != day or _minute_of(step.time) >= REPLAY_END_MIN
        if session_over:
            for symbol, pos in list(positions.items()):
                bar = step.bars.get(symbol)
                if bar is None or pos.closed:
                    continue
                _remember(_flatten_position(pos, bar, step.time, commission, slippage_ticks))
                _finish(pos, step.time)
                positions.pop(symbol, None)
            pending.clear()

    result_trades = [trade for trade in closed_trades if trade.get("status") == "CLOSED"]
    result = _metrics(label, result_trades, cashflows, blocks, guards)
    info = {
        "shield_tripped": shield_latched,
        "shield_trips": shield_trips,
        "equity_base": float(equity_base),
        "equity_peak": equity_peak,
        "equity_min": equity_min,
        "equity_final": float(equity_base) + cash_total,
        "max_account_drawdown_pct": float(max_account_drawdown_pct),
        "mr_trades": sum(1 for t in result_trades if t.get("source") == "mr"),
        "trend_trades": sum(1 for t in result_trades if t.get("source") == "trend"),
    }
    return result, info


def _mr_windows_from_settings(active: dict):
    """SESSION_WINDOWS as CT minute tuples for simulate_portfolio, or None."""
    from settings_store import hhmm_minutes
    from trader import session_windows_from

    windows = tuple(
        (hhmm_minutes(start), hhmm_minutes(end))
        for start, end in session_windows_from(active)
    )
    return windows or None


def symbol_breakdown(trades: list) -> dict:
    """Per-symbol x strategy stats over closed trades (pure).

    Keys are CME roots (MES/MNQ/M2K); each root carries ``MR`` (mean
    reversion, source ``"mr"``), ``Donchian`` (source ``"trend"``),
    and ``ALL`` buckets via :func:`_trade_bucket_stats` (trades, win
    rate, net PnL, profit factor, closed-equity max drawdown).
    """
    buckets: dict[str, dict[str, list]] = {
        SYMBOLS.get(symbol, symbol): {"MR": [], "Donchian": [], "ALL": []}
        for symbol in TRADE_SYMBOLS
    }
    overall: dict[str, list] = {"MR": [], "Donchian": [], "ALL": []}
    for trade in trades or []:
        if not isinstance(trade, dict) or trade.get("status", "CLOSED") != "CLOSED":
            continue
        root = SYMBOLS.get(str(trade.get("symbol") or ""), str(trade.get("symbol") or ""))
        strategy = "Donchian" if str(trade.get("source") or "mr") == "trend" else "MR"
        overall[strategy].append(trade)
        overall["ALL"].append(trade)
        if root in buckets:
            buckets[root][strategy].append(trade)
            buckets[root]["ALL"].append(trade)
    result = {
        root: {name: _trade_bucket_stats(rows) for name, rows in groups.items()}
        for root, groups in buckets.items()
    }
    result["TOTAL"] = {
        name: _trade_bucket_stats(rows) for name, rows in overall.items()
    }
    return result


def run_symbol_breakdown(
    frames: dict[str, pd.DataFrame],
    settings: dict,
    *,
    commission: float = DEFAULT_COMMISSION_PER_CONTRACT,
    slippage_ticks: int = DEFAULT_SLIPPAGE_TICKS,
) -> tuple[dict, RunResult, dict]:
    """Shared-capacity MR+Donchian replay under the CURRENT settings.

    Read-only diagnostic: bracket/gates/windows come from the live
    ``settings.json`` values (in-memory copy only), trend legs are the
    T3 Donchian detector at ``TREND_ADX_MIN``, and ``STRATEGY_MODE``
    selects which legs run (``both`` runs the shared portfolio).
    Returns (breakdown, portfolio result, shield info).
    """
    from dataclasses import replace as _dc_replace

    from settings_store import normalize_strategy_mode
    from strategies.trend_following import build_symbol_series, donchian_signals

    active = coerce_settings(settings)
    mode = normalize_strategy_mode(active.get("STRATEGY_MODE"))
    steps_by_delta = build_sweep_steps(frames, active, deltas=(0.0,))
    steps = steps_by_delta.get(0.0) or []
    if mode == "trend_only":
        steps = [_dc_replace(step, alerts=[]) for step in steps]
    signals: list[dict] = []
    if mode in ("both", "trend_only"):
        adx_min = float(active.get("TREND_ADX_MIN", 30.0) or 30.0)
        for symbol in TRADE_SYMBOLS:
            series = build_symbol_series(frames.get(symbol), symbol)
            signals.extend(donchian_signals(series, adx_min=adx_min))
        signals.sort(key=lambda row: (int(row["close_ns"]), str(row["symbol"])))
    guards = comparison_modes(active)[1]
    result, info = simulate_portfolio(
        steps,
        signals,
        active,
        guards,
        commission=commission,
        slippage_ticks=slippage_ticks,
        label="Symbol breakdown (current settings, shared MR+Donchian)",
        **_portfolio_kwargs_from_settings(active),
    )
    info = dict(info)
    info["strategy_mode"] = mode
    info["sessions"] = sorted({step.time.astimezone(CT).date() for step in steps})
    return symbol_breakdown(result.trades), result, info


def format_symbol_breakdown(breakdown: dict, meta: dict | None = None, info: dict | None = None) -> str:
    """MES/MNQ/M2K x MR/Donchian table for --symbol-breakdown."""
    meta = meta or {}
    info = info or {}
    lines = [
        "Per-symbol breakdown — current main settings, shared MR+Donchian replay (offline, read-only)",
        "",
    ]
    if meta:
        if meta.get("source"):
            lines.append(f"Source: {meta.get('source')}")
        if meta.get("bars_cache"):
            lines.append(f"Bars cache: {meta['bars_cache']}")
        sessions = info.get("sessions") or meta.get("sessions")
        if sessions:
            lines.append(f"Sessions: {len(sessions)} ({min(sessions)} .. {max(sessions)})")
        lines.append(
            f"Commission: ${float(meta.get('commission', DEFAULT_COMMISSION_PER_CONTRACT)):.2f}/contract/side"
            f"    Slippage: {meta.get('slippage_ticks', DEFAULT_SLIPPAGE_TICKS)} tick adverse"
        )
        lines.append(
            f"Strategy mode: {info.get('strategy_mode', 'n/a')}    "
            f"settings.json sha256: {str(meta.get('settings_sha256_before') or '')[:12]}"
            f" (after: {str(meta.get('settings_sha256_after') or '')[:12]})"
        )
    lines.append("")
    lines.append(
        f"{'Symbol':<8}{'Strategy':<11}{'Trades':>7}{'Win%':>8}{'Net PnL':>13}{'PF':>8}{'Max DD':>13}"
    )
    lines.append("-" * 70)
    for root in ("MES", "MNQ", "M2K", "TOTAL"):
        groups = breakdown.get(root) or {}
        for name in ("MR", "Donchian", "ALL"):
            stats = groups.get(name) or {}
            trades_n = int(stats.get("trades") or 0)
            pf = "n/a" if trades_n == 0 else _fmt_ratio(float(stats.get("profit_factor") or 0.0))
            lines.append(
                f"{root:<8}{name:<11}{trades_n:>7}"
                f"{float(stats.get('win_rate') or 0.0) * 100.0:>7.1f}%"
                f"{_fmt_money(float(stats.get('net_pnl') or 0.0)):>13}"
                f"{pf:>8}"
                f"{_fmt_money(float(stats.get('max_drawdown') or 0.0)):>13}"
            )
        lines.append("-" * 70)
    lines.append("Max DD is closed-trade equity drawdown within each bucket (see --validate-promoted for cashflow DD).")
    lines.append("Read-only: settings.json is never written by this report.")
    return "\n".join(lines)


def _portfolio_kwargs_from_settings(active: dict) -> dict:
    """simulate_portfolio bracket/gate kwargs derived from live settings."""
    adx_raw = float(active.get("ADX15_MAX_THRESHOLD", 0.0) or 0.0)
    atr_raw = float(active.get("MIN_ATR15_PCT", 0.0) or 0.0)
    return {
        "stop_pct": float(active.get("STOP_LOSS_PCT", 0.30)),
        "target_pct": float(active.get("TAKE_PROFIT_PCT", 0.30)),
        "trail_pct": float(active.get("TRAIL_PCT", 0.0)),
        "dynamic_tp2": bool(active.get("ENABLE_DYNAMIC_TP2", False)),
        "adx_max": adx_raw if adx_raw > 0 else None,
        "atr15_min_pct": atr_raw if atr_raw > 0 else None,
        "mr_entry_windows": _mr_windows_from_settings(active),
        "trend_entry_windows": None,
    }


# --- Cross-index confluence diagnostic (--test-confluence). ---
# Read-only MNQ-only MR comparison under the CURRENT settings values
# (in-memory copy pinned to ACTIVE_SYMBOLS=["MNQ"], STRATEGY_MODE=
# "both"; MES/M2K bars are confirmation inputs only and are never
# traded, and no Donchian/trend legs are passed, so every variant
# isolates MR entries). An index "aligns" on the MNQ signal bar when
# its completed 1m/3m/5m RSI values are all beyond the live oversold/
# overbought thresholds in the trade direction AND its 1m close is
# within the live 9-EMA extension tolerance (0.15%, master_entry
# EXTENSION_MAX_PCT) on the mean-reversion side of its 1m EMA9; the
# EMA leg fails open when EMA9/close are unavailable, like the live
# extension guard. Alignment is read from the step's completed-bar
# rows only (no lookahead). Variants replay independently, so a
# skipped setup frees flat-lock/cooldown/strike capacity for later
# setups and B/C counts need not equal the Variant A slices exactly.
CONFLUENCE_SYMBOLS = ("SPY", "QQQ", "IWM")  # MES, MNQ, M2K
CONFLUENCE_EMA9_TOLERANCE_PCT = 0.15
CONFLUENCE_WF_BOUNDARY = date(2026, 7, 3)
CONFLUENCE_BOOST4_SPLITS = (2, 1, 1)
CONFLUENCE_BOOST6_SPLITS = (2, 2, 2)
# (key, label, min aligned indexes or None, boost splits or None)
CONFLUENCE_VARIANTS = (
    ("A", "A Baseline flat 3 (1/1/1)", None, None),
    ("B", "B Strict 3-index flat 3 (1/1/1)", 3, None),
    ("C", "C Strict 2-of-3 flat 3 (1/1/1)", 2, None),
    ("D", "D Boost 4 on 3-index (2/1/1)", None, CONFLUENCE_BOOST4_SPLITS),
    ("E", "E Boost 6 on 3-index (2/2/2)", None, CONFLUENCE_BOOST6_SPLITS),
)


def _confluence_row_value(row, field: str, minutes: int) -> float | None:
    mapping = row.get(field) if isinstance(row, dict) else None
    if not isinstance(mapping, dict):
        return None
    raw = None
    for key in (minutes, str(minutes)):
        if key in mapping:
            raw = mapping.get(key)
            break
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _index_confluence_aligned(row, direction, oversold, overbought) -> bool:
    """One index aligned with an MR direction on this completed bar."""
    if direction not in ("LONG", "SHORT") or not isinstance(row, dict):
        return False
    rsi_values = [_confluence_row_value(row, "rsi", minutes) for minutes in TIMEFRAMES]
    if any(value is None for value in rsi_values):
        return False
    if direction == "LONG":
        if not all(value <= float(oversold) + 1e-9 for value in rsi_values):
            return False
    elif not all(value >= float(overbought) - 1e-9 for value in rsi_values):
        return False
    ema9_value = _confluence_row_value(row, "ema9", 1)
    close_value = _confluence_row_value(row, "close", 1)
    if ema9_value is not None and close_value is not None and ema9_value > 0 and close_value > 0:
        if direction == "LONG":
            if (close_value / ema9_value - 1.0) * 100.0 > CONFLUENCE_EMA9_TOLERANCE_PCT + 1e-9:
                return False
        elif (1.0 - close_value / ema9_value) * 100.0 > CONFLUENCE_EMA9_TOLERANCE_PCT + 1e-9:
            return False
    return True


def confluence_alignment(step: Step, direction, settings: dict) -> int:
    """Aligned MES/MNQ/M2K count (1-3) for an MNQ MR signal on ``step``.

    Counts the indexes whose completed-bar rows align with
    ``direction``. The floor of 1 reflects that an entered MNQ MR
    signal itself counts MNQ (its qualifying alert required current
    TTF direction); it only binds when rows are unavailable.
    """
    oversold = float(settings.get("RSI_OVERSOLD", 30.0))
    overbought = float(settings.get("RSI_OVERBOUGHT", 70.0))
    rows_by_symbol = {
        str(row.get("symbol") or "").upper(): row
        for row in (getattr(step, "rows", None) or [])
        if isinstance(row, dict)
    }
    count = sum(
        1
        for symbol in CONFLUENCE_SYMBOLS
        if _index_confluence_aligned(rows_by_symbol.get(symbol), direction, oversold, overbought)
    )
    return max(1, count)


def confluence_period_stats(trades: list, boundary=CONFLUENCE_WF_BOUNDARY) -> dict:
    """IS (close date < boundary) / OOS / Full buckets for --test-confluence."""
    is_trades, oos_trades = [], []
    for trade in trades or []:
        day = _trade_closed_day(trade)
        if day is None:
            continue
        (is_trades if day < boundary else oos_trades).append(trade)
    return {
        "is": _trade_bucket_stats(is_trades),
        "oos": _trade_bucket_stats(oos_trades),
        "full": _trade_bucket_stats(list(trades or [])),
    }


def confluence_breakdown(trades: list, boundary=CONFLUENCE_WF_BOUNDARY) -> dict:
    """Variant A trades bucketed by signal-bar alignment count (1/2/3)."""
    grouped: dict[int, list] = {1: [], 2: [], 3: []}
    for trade in trades or []:
        try:
            aligned = int(trade.get("confluence_indexes") or 1)
        except (TypeError, ValueError):
            aligned = 1
        grouped[min(3, max(1, aligned))].append(trade)
    result = {}
    for aligned, rows in grouped.items():
        periods = confluence_period_stats(rows, boundary=boundary)
        result[aligned] = {
            "trades": int(periods["full"]["trades"]),
            "is_trades": int(periods["is"]["trades"]),
            "oos_trades": int(periods["oos"]["trades"]),
            "net_pnl": float(periods["full"]["net_pnl"]),
            "profit_factor": float(periods["full"]["profit_factor"]),
        }
    return result


def _confluence_guard_mode(active: dict) -> GuardMode:
    """Live-settings guards for the MNQ MR diagnostic (slope per settings)."""
    return GuardMode(
        "Confluence (live settings)",
        blackout=True,
        strike_lockout=True,
        ema_slope=bool(active.get("ENABLE_EMA_SLOPE_FILTER", False)),
        max_same_side=int(active.get("MAX_CONCURRENT_SAME_SIDE") or 1),
        blackout_start=str(active.get("OPEN_BLACKOUT_START_CT") or "08:30"),
        blackout_end=str(active.get("OPEN_BLACKOUT_END_CT") or "08:50"),
        slope_multiplier=float(active.get("EMA_SLOPE_ATR_MULTIPLIER", 0.20)),
    )


def run_test_confluence(
    frames: dict[str, pd.DataFrame],
    settings: dict,
    *,
    commission: float = DEFAULT_COMMISSION_PER_CONTRACT,
    slippage_ticks: int = DEFAULT_SLIPPAGE_TICKS,
) -> tuple[list[dict], dict]:
    """Five-variant MNQ MR confluence comparison (read-only, offline).

    Steps are built once from the full history (all three symbols'
    rows retained for alignment reads); each variant replays MNQ MR
    alerts only through ``simulate_portfolio`` under the CURRENT
    settings values in an in-memory copy pinned to MNQ-only / mode
    both, with no trend signals. Returns (variant rows, info).
    ``settings.json`` is never written.
    """
    from dataclasses import replace as _dc_replace

    active = coerce_settings(settings)
    pinned = dict(active)
    pinned["ACTIVE_SYMBOLS"] = ["MNQ"]
    pinned["STRATEGY_MODE"] = "both"
    active = coerce_settings(pinned)
    steps_by_delta = build_sweep_steps(frames, active, deltas=(0.0,))
    steps = steps_by_delta.get(0.0) or []
    sessions = sorted({step.time.astimezone(CT).date() for step in steps})
    boundary = CONFLUENCE_WF_BOUNDARY
    is_sessions = [day for day in sessions if day < boundary]
    oos_sessions = [day for day in sessions if day >= boundary]
    # Alerts restricted to MNQ; rows/bars/regime dicts stay complete so
    # MES/M2K alignment reads and MNQ regime gates are unaffected.
    mnq_steps = [
        _dc_replace(
            step,
            alerts=[a for a in (step.alerts or []) if a.get("symbol") == "QQQ"],
        )
        for step in steps
    ]
    guards = _confluence_guard_mode(active)
    kwargs = _portfolio_kwargs_from_settings(active)
    rows: list[dict] = []
    for key, label, min_indexes, boost_splits in CONFLUENCE_VARIANTS:
        result, _shield = simulate_portfolio(
            mnq_steps,
            [],
            active,
            guards,
            commission=commission,
            slippage_ticks=slippage_ticks,
            label=label,
            confluence_min_indexes=min_indexes,
            confluence_boost_splits=boost_splits,
            confluence_tag=True,
            **kwargs,
        )
        rows.append(
            {
                "key": key,
                "label": label,
                "result": result,
                "periods": confluence_period_stats(result.trades, boundary=boundary),
                "full_max_drawdown": float(result.max_drawdown),
                "full_worst_day_loss": float(result.worst_day_loss),
                "blocks": dict(result.blocks),
            }
        )
        print(f"confluence variant {key}: {len(result.trades)} trades", flush=True)
    baseline_trades = rows[0]["result"].trades if rows else []
    info = {
        "sessions": sessions,
        "is_sessions": is_sessions,
        "oos_sessions": oos_sessions,
        "boundary": boundary,
        "breakdown": confluence_breakdown(baseline_trades, boundary=boundary),
        "stop_pct": float(active.get("STOP_LOSS_PCT", 0.30)),
        "target_pct": float(active.get("TAKE_PROFIT_PCT", 0.30)),
        "trail_pct": float(active.get("TRAIL_PCT", 0.0)),
        "adx_max": float(active.get("ADX15_MAX_THRESHOLD", 0.0) or 0.0),
        "atr15_min_pct": float(active.get("MIN_ATR15_PCT", 0.0) or 0.0),
        "ema_slope_filter": bool(active.get("ENABLE_EMA_SLOPE_FILTER", False)),
        "max_daily_loss": float(active.get("MAX_DAILY_LOSS", 0.0) or 0.0),
    }
    return rows, info


def format_test_confluence(rows: list[dict], info: dict | None = None, meta: dict | None = None) -> str:
    """Variant A-E confluence report with IS/OOS/Full diagnostics."""
    info = info or {}
    meta = meta or {}
    lines = [
        "MNQ cross-index confluence test — MES/M2K confirmation only, MR only (offline, read-only)",
        "",
    ]
    if meta:
        if meta.get("source"):
            lines.append(f"Source: {meta.get('source')}")
        if meta.get("bars_cache"):
            lines.append(f"Bars cache: {meta['bars_cache']}")
        lines.append(
            f"Commission: ${float(meta.get('commission', DEFAULT_COMMISSION_PER_CONTRACT)):.2f}/contract/side"
            f"    Slippage: {meta.get('slippage_ticks', DEFAULT_SLIPPAGE_TICKS)} tick adverse"
        )
        lines.append(
            f"settings.json sha256: {str(meta.get('settings_sha256_before') or '')[:12]}"
            f" (after: {str(meta.get('settings_sha256_after') or '')[:12]})"
        )
    is_sessions = info.get("is_sessions") or []
    oos_sessions = info.get("oos_sessions") or []
    boundary = info.get("boundary") or CONFLUENCE_WF_BOUNDARY
    if is_sessions or oos_sessions:
        is_text = (
            f"{len(is_sessions)} ({min(is_sessions)} .. {max(is_sessions)})" if is_sessions else "0"
        )
        oos_text = (
            f"{len(oos_sessions)} ({min(oos_sessions)} .. {max(oos_sessions)})" if oos_sessions else "0"
        )
        lines.append(
            f"Sessions by CT close date vs boundary {boundary.isoformat()}: "
            f"IS {is_text}    OOS {oos_text}    "
            f"Total {len(is_sessions) + len(oos_sessions)}"
        )
    lines.append(
        f"Live settings in-memory (never written): MNQ MR only, ACTIVE_SYMBOLS=[MNQ], mode both pinned, "
        f"no Donchian legs; bracket stop {float(info.get('stop_pct') or 0):g}% / "
        f"target {float(info.get('target_pct') or 0):g}% / trail {float(info.get('trail_pct') or 0):g}%, "
        f"ADX15 max {float(info.get('adx_max') or 0):g}, ATR15% min {float(info.get('atr15_min_pct') or 0):g}%, "
        f"EMA-slope filter {'on' if info.get('ema_slope_filter') else 'off'}, "
        f"daily-loss cap ${float(info.get('max_daily_loss') or 0):,.0f}. "
        "Session windows, blackout, 2-strike, cooldowns, flat lock, daily-loss halt, "
        "and the drawdown shield run as in the live-settings portfolio replay."
    )
    lines.append(
        "Alignment (signal bar, completed bars only): an index counts when its 1m/3m/5m RSI are "
        "all <= oversold (LONG) or >= overbought (SHORT) and its 1m close is within 0.15% of its "
        "1m EMA9 on the mean-reversion side (EMA leg fails open when unavailable). "
        "MES/M2K rows are confirmation only; only MNQ trades."
    )
    lines.append("")
    lines.append("Variant A alignment breakdown (closed MNQ MR trades, 3 contracts):")
    breakdown = info.get("breakdown") or {}
    total_a = sum(int((breakdown.get(n) or {}).get("trades") or 0) for n in (1, 2, 3))
    body = []
    for aligned in (1, 2, 3):
        stats = breakdown.get(aligned) or {}
        trades_n = int(stats.get("trades") or 0)
        share = f"{(trades_n / total_a * 100.0):.1f}%" if total_a else "n/a"
        pf = "n/a" if trades_n == 0 else _fmt_ratio(float(stats.get("profit_factor") or 0.0))
        body.append(
            (
                f"{aligned}-index",
                str(trades_n),
                str(int(stats.get("is_trades") or 0)),
                str(int(stats.get("oos_trades") or 0)),
                share,
                _fmt_money(float(stats.get("net_pnl") or 0.0)),
                pf,
            )
        )
    body.append(
        (
            "Total (A)",
            str(total_a),
            str(sum(int((breakdown.get(n) or {}).get("is_trades") or 0) for n in (1, 2, 3))),
            str(sum(int((breakdown.get(n) or {}).get("oos_trades") or 0) for n in (1, 2, 3))),
            "100.0%" if total_a else "n/a",
            _fmt_money(sum(float((breakdown.get(n) or {}).get("net_pnl") or 0.0) for n in (1, 2, 3))),
            "",
        )
    )
    lines.extend(
        _validation_table(
            ("Alignment", "Trades", "IS Trades", "OOS Trades", "Share", "Net PnL", "PF"),
            body,
        )
    )
    lines.append("")
    lines.append("Variants A-E (independent replays; Full DD/worst-day from cashflows, IS/OOS from closed trades):")
    headers = ("Variant", "Period", "Trades", "Net PnL", "PF", "Max DD", "Worst Day")
    vbody = []
    for row in rows or []:
        periods = row.get("periods") or {}
        for period_key, period_label in (("is", "IS"), ("oos", "OOS"), ("full", "Full")):
            stats = periods.get(period_key) or {}
            if period_key == "full":
                max_dd = float(row.get("full_max_drawdown") or 0.0)
                worst = float(row.get("full_worst_day_loss") or 0.0)
            else:
                max_dd = float(stats.get("max_drawdown") or 0.0)
                worst = float(stats.get("worst_day") or 0.0)
            pf = "n/a" if int(stats.get("trades") or 0) == 0 else _fmt_ratio(float(stats.get("profit_factor") or 0.0))
            vbody.append(
                (
                    str(row.get("label") or ""),
                    period_label,
                    str(int(stats.get("trades") or 0)),
                    _fmt_money(float(stats.get("net_pnl") or 0.0)),
                    pf,
                    _fmt_money(-max_dd),
                    _fmt_money(worst),
                )
            )
    lines.extend(_validation_table(headers, vbody))
    skip_counts = [
        f"{row.get('key')} SKIP_CONFLUENCE={int((row.get('blocks') or {}).get('SKIP_CONFLUENCE') or 0)}"
        for row in (rows or [])
        if int((row.get("blocks") or {}).get("SKIP_CONFLUENCE") or 0)
    ]
    if skip_counts:
        lines.append("Confluence-filtered candidates: " + ", ".join(skip_counts) + ".")
    lines.append(
        "Notes: variants replay independently, so skipped setups free flat-lock/cooldown/2-strike "
        "capacity and B/C (and boosted D/E via the daily halt) counts need not equal the Variant A "
        "slices exactly. D/E exceed the live qty lock (REQUIRED_ORDER_QTY=3; the live trader refuses "
        "qty!=3) — offline what-ifs only, prices/slippage/commission scale with contracts. "
        "In-sample diagnostic on the cached history; not live evidence and no live retune from it."
    )
    lines.append("Read-only: settings.json is never written by this report.")
    return "\n".join(lines)


# --- Session-hours diagnostic (--session-hours-check). ---
# Read-only MNQ combined (mode "both") comparison under the CURRENT
# settings values in an in-memory copy pinned to ACTIVE_SYMBOLS=["MNQ"],
# STRATEGY_MODE="both", MR_REQUIRE_3INDEX_CONFLUENCE=true. Check A is
# Schedule 1 replayed exactly as live (MR SESSION_WINDOWS from
# settings, trend legs on the RTH fallback, legacy RTH clock/flatten);
# Check B only widens the entry clock/windows: Schedule 2 adds the
# 02:00-05:00 CT London-open window, Schedule 3 admits every hour
# except the 16:00-17:00 CT CME halt on a 17:00-anchored Globex day.
# Bracket/gates/guards and the Variant B confluence gate (MR legs
# only, Donchian untouched) are held constant; settings.json is
# never written and its SESSION_WINDOWS stay untouched.
SESSION_SCHEDULES = (
    {
        "key": "S1",
        "label": "S1 Current NY Winner",
        "clock_start_min": REPLAY_START_MIN,
        "clock_end_min": REPLAY_END_MIN,
        "include_weekends": False,
        "session_windows": None,
        "rth_start": None,
        "rth_end": None,
        "mr_windows": None,
        "trend_windows": None,
        "globex_day": False,
    },
    {
        "key": "S2",
        "label": "S2 NY + London Open (02:00-05:00 CT)",
        "clock_start_min": 2 * 60,
        "clock_end_min": REPLAY_END_MIN,
        "include_weekends": False,
        "session_windows": [["02:00", "05:00"], ["08:50", "11:30"], ["13:30", "14:45"]],
        "rth_start": "00:00",
        "rth_end": "23:59",
        "mr_windows": ((2 * 60, 5 * 60), (8 * 60 + 50, 11 * 60 + 30), (13 * 60 + 30, 14 * 60 + 45)),
        "trend_windows": ((2 * 60, 5 * 60), (8 * 60 + 50, 11 * 60 + 30), (13 * 60 + 30, 14 * 60 + 45)),
        "globex_day": False,
    },
    {
        "key": "S3",
        "label": "S3 Full 24h Globex (excl. 16:00-17:00 CT halt)",
        "clock_start_min": 0,
        "clock_end_min": 23 * 60 + 59,
        "include_weekends": True,
        "session_windows": [["00:00", "15:59"], ["17:00", "23:59"]],
        "rth_start": "00:00",
        "rth_end": "23:59",
        "mr_windows": ((0, 15 * 60 + 59), (17 * 60, 23 * 60 + 59)),
        "trend_windows": ((0, 15 * 60 + 59), (17 * 60, 23 * 60 + 59)),
        "globex_day": True,
    },
)
_SESSION_WINDOW_ALIASES = ("session_windows", "entry_session_windows")
_RTH_START_ALIASES = ("rth_start_ct", "entry_window_start", "rth_entry_start")
_RTH_END_ALIASES = ("rth_end_ct", "entry_window_end", "rth_entry_end")


def _session_schedule_settings(pinned: dict, spec: dict) -> dict:
    """In-memory settings copy for one session schedule (input untouched)."""
    active = dict(pinned or {})
    if spec.get("session_windows") is not None:
        active["SESSION_WINDOWS"] = [list(pair) for pair in spec["session_windows"]]
        for alias in _SESSION_WINDOW_ALIASES:
            active.pop(alias, None)
    if spec.get("rth_start") is not None:
        active["RTH_START_CT"] = str(spec["rth_start"])
        for alias in _RTH_START_ALIASES:
            active.pop(alias, None)
    if spec.get("rth_end") is not None:
        active["RTH_END_CT"] = str(spec["rth_end"])
        for alias in _RTH_END_ALIASES:
            active.pop(alias, None)
    return coerce_settings(active)


def _session_leg_periods(trades: list, boundary) -> dict:
    """IS/OOS/Full bucket stats split by MR vs Donchian source."""
    mr = [t for t in (trades or []) if str(t.get("source") or "mr") != "trend"]
    donchian = [t for t in (trades or []) if str(t.get("source") or "mr") == "trend"]
    return {
        "mr": confluence_period_stats(mr, boundary=boundary),
        "donchian": confluence_period_stats(donchian, boundary=boundary),
    }


def run_session_hours_check(
    frames: dict[str, pd.DataFrame],
    settings: dict,
    *,
    commission: float = DEFAULT_COMMISSION_PER_CONTRACT,
    slippage_ticks: int = DEFAULT_SLIPPAGE_TICKS,
) -> tuple[list[dict], dict]:
    """Check A + Check B MNQ session-hours comparison (read-only, offline).

    One shared-capacity replay per schedule under the CURRENT settings
    values in an in-memory copy pinned to MNQ-only / mode both with
    ``MR_REQUIRE_3INDEX_CONFLUENCE=true`` (``confluence_min_indexes=3``,
    MR legs only). Steps are rebuilt per schedule clock (alerts
    restricted to MNQ; MES/M2K rows stay for alignment reads) and the
    QQQ T3 Donchian signals at ``TREND_ADX_MIN`` are generated once
    from the full frame, then window-filtered inside the replay.
    Returns (schedule rows, info); ``settings.json`` is never written.
    """
    from dataclasses import replace as _dc_replace

    from strategies.trend_following import build_symbol_series, donchian_signals

    active = coerce_settings(settings)
    pinned = dict(active)
    pinned["ACTIVE_SYMBOLS"] = ["MNQ"]
    pinned["STRATEGY_MODE"] = "both"
    pinned["MR_REQUIRE_3INDEX_CONFLUENCE"] = True
    pinned = coerce_settings(pinned)
    boundary = CONFLUENCE_WF_BOUNDARY
    adx_min = float(pinned.get("TREND_ADX_MIN", 30.0) or 30.0)
    series = build_symbol_series(frames.get("QQQ"), "QQQ")
    trend_signals = donchian_signals(series, adx_min=adx_min)
    trend_signals.sort(key=lambda row: (int(row["close_ns"]), str(row["symbol"])))
    guards = _confluence_guard_mode(pinned)
    rows: list[dict] = []
    for spec in SESSION_SCHEDULES:
        sched = _session_schedule_settings(pinned, spec)
        steps_by_delta = build_sweep_steps(
            frames,
            sched,
            deltas=(0.0,),
            clock_start_min=int(spec["clock_start_min"]),
            clock_end_min=int(spec["clock_end_min"]),
            include_weekends=bool(spec["include_weekends"]),
        )
        steps = steps_by_delta.get(0.0) or []
        mnq_steps = [
            _dc_replace(
                step,
                alerts=[a for a in (step.alerts or []) if a.get("symbol") == "QQQ"],
            )
            for step in steps
        ]
        kwargs = _portfolio_kwargs_from_settings(sched)
        if spec.get("mr_windows") is not None:
            kwargs["mr_entry_windows"] = tuple(
                (int(start), int(end)) for start, end in spec["mr_windows"]
            )
        kwargs["trend_entry_windows"] = (
            tuple((int(start), int(end)) for start, end in spec["trend_windows"])
            if spec.get("trend_windows") is not None
            else None
        )
        result, shield = simulate_portfolio(
            mnq_steps,
            trend_signals,
            sched,
            guards,
            commission=commission,
            slippage_ticks=slippage_ticks,
            label=str(spec["label"]),
            confluence_min_indexes=3,
            confluence_tag=True,
            globex_day=bool(spec["globex_day"]),
            **kwargs,
        )
        rows.append(
            {
                "key": str(spec["key"]),
                "label": str(spec["label"]),
                "spec": dict(spec),
                "result": result,
                "periods": confluence_period_stats(result.trades, boundary=boundary),
                "legs": _session_leg_periods(result.trades, boundary),
                "full_max_drawdown": float(result.max_drawdown),
                "full_worst_day_loss": float(result.worst_day_loss),
                "blocks": dict(result.blocks),
                "steps": len(steps),
                "sessions": sorted({step.time.astimezone(CT).date() for step in steps}),
                "shield": dict(shield),
            }
        )
        print(
            f"session schedule {spec['key']}: {len(steps)} steps, "
            f"{len(result.trades)} trades",
            flush=True,
        )
    info = {
        "boundary": boundary,
        "trend_signals": len(trend_signals),
        "trend_adx_min": adx_min,
        "stop_pct": float(pinned.get("STOP_LOSS_PCT", 0.30)),
        "target_pct": float(pinned.get("TAKE_PROFIT_PCT", 0.30)),
        "trail_pct": float(pinned.get("TRAIL_PCT", 0.0)),
        "adx_max": float(pinned.get("ADX15_MAX_THRESHOLD", 0.0) or 0.0),
        "atr15_min_pct": float(pinned.get("MIN_ATR15_PCT", 0.0) or 0.0),
        "ema_slope_filter": bool(pinned.get("ENABLE_EMA_SLOPE_FILTER", False)),
        "max_daily_loss": float(pinned.get("MAX_DAILY_LOSS", 0.0) or 0.0),
        "session_windows": [list(pair) for pair in (pinned.get("SESSION_WINDOWS") or [])],
    }
    return rows, info


def _session_stats_cells(row: dict, period_key: str) -> tuple[str, str, str, str]:
    """(trades, net, PF, maxDD) cells; Full DD is cashflow peak-to-valley."""
    stats = ((row.get("periods") or {}).get(period_key) or {})
    if period_key == "full":
        max_dd = float(row.get("full_max_drawdown") or 0.0)
    else:
        max_dd = float(stats.get("max_drawdown") or 0.0)
    trades_n = int(stats.get("trades") or 0)
    pf = "n/a" if trades_n == 0 else _fmt_ratio(float(stats.get("profit_factor") or 0.0))
    return (
        str(trades_n),
        _fmt_money(float(stats.get("net_pnl") or 0.0)),
        pf,
        _fmt_money(-max_dd),
    )


def format_session_hours_check(rows: list[dict], info: dict | None = None, meta: dict | None = None) -> str:
    """Check A (combined MNQ both, Variant B on) + Check B (3 schedules)."""
    info = info or {}
    meta = meta or {}
    lines = [
        "MNQ combined session-hours check — mode both, MR_REQUIRE_3INDEX_CONFLUENCE=true (offline, read-only)",
        "",
    ]
    if meta:
        if meta.get("source"):
            lines.append(f"Source: {meta.get('source')}")
        if meta.get("bars_cache"):
            lines.append(f"Bars cache: {meta['bars_cache']}")
        lines.append(
            f"Commission: ${float(meta.get('commission', DEFAULT_COMMISSION_PER_CONTRACT)):.2f}/contract/side"
            f"    Slippage: {meta.get('slippage_ticks', DEFAULT_SLIPPAGE_TICKS)} tick adverse"
        )
        lines.append(
            f"settings.json sha256: {str(meta.get('settings_sha256_before') or '')[:12]}"
            f" (after: {str(meta.get('settings_sha256_after') or '')[:12]})"
        )
    boundary = info.get("boundary") or CONFLUENCE_WF_BOUNDARY
    lines.append(f"IS/OOS boundary (CT close date): {boundary.isoformat()} (IS < boundary <= OOS)")
    lines.append(
        f"Live settings in-memory (never written): MNQ only, mode both, strict 3-index MR gate on "
        f"(Donchian untouched), flat 3 contracts; MR bracket stop {float(info.get('stop_pct') or 0):g}% / "
        f"target {float(info.get('target_pct') or 0):g}% / trail {float(info.get('trail_pct') or 0):g}%, "
        f"trend bracket validated TREND_* at TREND_ADX_MIN {float(info.get('trend_adx_min') or 0):g} "
        f"({int(info.get('trend_signals') or 0)} QQQ signals generated, window-filtered per schedule), "
        f"ADX15 max {float(info.get('adx_max') or 0):g}, ATR15% min {float(info.get('atr15_min_pct') or 0):g}%, "
        f"EMA-slope filter {'on' if info.get('ema_slope_filter') else 'off'}, "
        f"daily-loss cap ${float(info.get('max_daily_loss') or 0):,.0f}, "
        f"live NY SESSION_WINDOWS {info.get('session_windows') or 'n/a'}."
    )
    lines.append("")
    lines.append("Check A — exact combined MNQ (both legs, Variant B on) under Schedule 1 (current live hours):")
    headers = ("Schedule", "Period", "Trades", "Net PnL", "PF", "Max DD")
    body = []
    for row in rows or []:
        if str(row.get("key") or "") != "S1":
            continue
        for period_key, period_label in (("is", "IS"), ("oos", "OOS"), ("full", "Full")):
            trades_n, net, pf, max_dd = _session_stats_cells(row, period_key)
            body.append((str(row.get("label") or ""), period_label, trades_n, net, pf, max_dd))
    lines.extend(_validation_table(headers, body))
    lines.append(
        "Full Max DD = cashflow peak-to-valley; IS/OOS Max DD = closed-trade equity drawdown."
    )
    lines.append("")
    lines.append("Check B — MNQ entry-hour schedules (only clock/entry windows change; guards/brackets held constant):")
    body = []
    for row in rows or []:
        for period_key, period_label in (("is", "IS"), ("oos", "OOS"), ("full", "Full")):
            trades_n, net, pf, max_dd = _session_stats_cells(row, period_key)
            body.append((str(row.get("label") or ""), period_label, trades_n, net, pf, max_dd))
    lines.extend(_validation_table(headers, body))
    lines.append("")
    lines.append("Per-leg split (MR = strict 3-index gated; Donchian = T3 trend leg):")
    leg_headers = ("Schedule", "Leg", "Period", "Trades", "Net PnL", "PF", "Max DD")
    leg_body = []
    for row in rows or []:
        legs = row.get("legs") or {}
        for leg_key, leg_label in (("mr", "MR"), ("donchian", "Donchian")):
            periods = legs.get(leg_key) or {}
            for period_key, period_label in (("is", "IS"), ("oos", "OOS"), ("full", "Full")):
                stats = periods.get(period_key) or {}
                trades_n = int(stats.get("trades") or 0)
                pf = "n/a" if trades_n == 0 else _fmt_ratio(float(stats.get("profit_factor") or 0.0))
                leg_body.append(
                    (
                        str(row.get("label") or ""),
                        leg_label,
                        period_label,
                        str(trades_n),
                        _fmt_money(float(stats.get("net_pnl") or 0.0)),
                        pf,
                        _fmt_money(-float(stats.get("max_drawdown") or 0.0)),
                    )
                )
    lines.extend(_validation_table(leg_headers, leg_body))
    lines.append("Leg Max DD = closed-trade equity drawdown within the leg bucket.")
    lines.append("")
    lines.append("Schedule mechanics: S1 = live windows verbatim (MR SESSION_WINDOWS, trend RTH fallback "
                 "08:45-14:55, legacy 08:30-15:15 clock/flatten). S2 widens both legs to "
                 "02:00-05:00 + 08:50-11:30 + 13:30-14:45 CT on a 02:00-15:15 clock (legacy flatten). "
                 "S3 admits all hours except 16:00-17:00 CT on a full-day clock with the trading day "
                 "anchored at 17:00 CT (flatten on the last step before the halt; pending entries "
                 "expire at the rollover instead of filling across it).")
    lines.append(
        "Held constant across schedules: opening blackout 08:30-08:50 CT, CT-calendar 2-strike, "
        "cooldowns, same-side cap 1, $750 daily-loss kill, 15% drawdown shield, flat 3 contracts. "
        "Early-cache caveat: M2K bars start 2026-03-23 in the spliced cache, so strict 3-index MR "
        "alignment is near-impossible before then and IS MR counts stay thin. In-sample diagnostic "
        "on cached history; not live evidence and no live retune from it."
    )
    lines.append("Read-only: settings.json is never written by this report.")
    return "\n".join(lines)


def _filter_steps_to_symbols(steps: list[Step], symbols) -> list[Step]:
    """Copies of replay steps restricted to ``symbols`` (equity labels).

    Bars/alerts/rows and every per-symbol regime dict keep only the
    requested symbols, so a shared-capacity replay over the filtered
    steps is exactly a single-symbol (or subset) portfolio.
    """
    from dataclasses import replace as _dc_replace

    if not symbols:
        return list(steps or [])
    keep = set(symbols)

    def _only(mapping: dict) -> dict:
        return {key: value for key, value in (mapping or {}).items() if key in keep}

    filtered: list[Step] = []
    for step in steps or []:
        filtered.append(
            _dc_replace(
                step,
                bars=_only(step.bars),
                alerts=[a for a in (step.alerts or []) if a.get("symbol") in keep],
                rows=[r for r in (step.rows or []) if r.get("symbol") in keep],
                trend5=_only(step.trend5),
                ema50=_only(step.ema50),
                adx15=_only(step.adx15),
                vwap_z=_only(step.vwap_z),
                atr15_pct=_only(step.atr15_pct),
            )
        )
    return filtered


# (label, equity symbols or None for the full basket, legs both/mr/trend)
WALKFORWARD_VARIANTS = (
    ("Basket MES+MNQ+M2K (both)", None, "both"),
    ("MNQ only (both)", ("QQQ",), "both"),
    ("MNQ only (MR only)", ("QQQ",), "mr"),
    ("MNQ only (Donchian only)", ("QQQ",), "trend"),
    ("MES only (both)", ("SPY",), "both"),
    ("M2K only (both)", ("IWM",), "both"),
)


def walkforward_period_stats(trades: list, is_sessions) -> dict:
    """IS (first-half sessions) / OOS / Full bucket stats for trades.

    Slicing mirrors ``run_promoted_validation``: one continuous replay,
    trades sliced by Chicago close date against the first-half session
    set (``len(sessions) // 2`` sessions — 120 IS / 121 OOS on the
    241-session cache).
    """
    is_set = set(is_sessions or [])
    is_trades, oos_trades = [], []
    for trade in trades or []:
        day = _trade_closed_day(trade)
        if day is None:
            continue
        (is_trades if day in is_set else oos_trades).append(trade)
    return {
        "is": _trade_bucket_stats(is_trades),
        "oos": _trade_bucket_stats(oos_trades),
        "full": _trade_bucket_stats(list(trades or [])),
    }


def run_symbol_walkforward(
    frames: dict[str, pd.DataFrame],
    settings: dict,
    *,
    commission: float = DEFAULT_COMMISSION_PER_CONTRACT,
    slippage_ticks: int = DEFAULT_SLIPPAGE_TICKS,
) -> tuple[list[dict], dict]:
    """Chronological half-split walk-forward per symbol variant.

    Steps and Donchian (T3) signals are built ONCE from the full
    history (indicator warmup intact), then each variant replays via
    ``simulate_portfolio`` under the CURRENT settings values: the full
    basket (both legs), MNQ-only with both legs / MR-only /
    Donchian-only, and MES-only / M2K-only (both legs). Trades are
    sliced by close date at the chronological half-session boundary.
    Read-only: in-memory settings only, ``settings.json`` untouched.
    """
    from dataclasses import replace as _dc_replace

    from strategies.trend_following import build_symbol_series, donchian_signals

    active = coerce_settings(settings)
    steps_by_delta = build_sweep_steps(frames, active, deltas=(0.0,))
    steps = steps_by_delta.get(0.0) or []
    sessions = sorted({step.time.astimezone(CT).date() for step in steps})
    half = len(sessions) // 2
    is_sessions, oos_sessions = sessions[:half], sessions[half:]
    adx_min = float(active.get("TREND_ADX_MIN", 30.0) or 30.0)
    signals_by_symbol: dict[str, list[dict]] = {}
    for symbol in TRADE_SYMBOLS:
        series = build_symbol_series(frames.get(symbol), symbol)
        signals_by_symbol[symbol] = donchian_signals(series, adx_min=adx_min)
    guards = comparison_modes(active)[1]
    kwargs = _portfolio_kwargs_from_settings(active)
    rows: list[dict] = []
    for label, symbols, legs in WALKFORWARD_VARIANTS:
        variant_steps = _filter_steps_to_symbols(steps, symbols)
        if legs == "trend":
            variant_steps = [_dc_replace(step, alerts=[]) for step in variant_steps]
        if legs == "mr":
            variant_signals: list[dict] = []
        else:
            variant_signals = [
                signal
                for symbol in TRADE_SYMBOLS
                if symbols is None or symbol in symbols
                for signal in signals_by_symbol.get(symbol, [])
            ]
            variant_signals.sort(key=lambda row: (int(row["close_ns"]), str(row["symbol"])))
        result, _shield = simulate_portfolio(
            variant_steps,
            variant_signals,
            active,
            guards,
            commission=commission,
            slippage_ticks=slippage_ticks,
            label=label,
            **kwargs,
        )
        periods = walkforward_period_stats(result.trades, is_sessions)
        rows.append(
            {
                "label": label,
                "symbols": symbols,
                "legs": legs,
                "periods": periods,
                "full_max_drawdown": float(result.max_drawdown),
            }
        )
    info = {
        "sessions": sessions,
        "is_sessions": is_sessions,
        "oos_sessions": oos_sessions,
        "boundary": oos_sessions[0] if oos_sessions else None,
    }
    return rows, info


def _wf_pf(stats: dict) -> str:
    if int(stats.get("trades") or 0) == 0:
        return "n/a"
    return _fmt_ratio(float(stats.get("profit_factor") or 0.0))


def format_symbol_walkforward(rows: list[dict], meta: dict | None = None, info: dict | None = None) -> str:
    """IS/OOS/Full Net+PF table for --symbol-walkforward."""
    meta = meta or {}
    info = info or {}
    is_sessions = info.get("is_sessions") or []
    oos_sessions = info.get("oos_sessions") or []
    lines = [
        "Walk-forward by symbol — chronological half split, shared replays under current settings (offline, read-only)",
        "",
    ]
    if meta:
        if meta.get("source"):
            lines.append(f"Source: {meta.get('source')}")
        if meta.get("bars_cache"):
            lines.append(f"Bars cache: {meta['bars_cache']}")
        lines.append(
            f"Commission: ${float(meta.get('commission', DEFAULT_COMMISSION_PER_CONTRACT)):.2f}/contract/side"
            f"    Slippage: {meta.get('slippage_ticks', DEFAULT_SLIPPAGE_TICKS)} tick adverse"
        )
        lines.append(
            f"settings.json sha256: {str(meta.get('settings_sha256_before') or '')[:12]}"
            f" (after: {str(meta.get('settings_sha256_after') or '')[:12]})"
        )
    if is_sessions and oos_sessions:
        lines.append(
            f"Sessions: {len(is_sessions) + len(oos_sessions)} total — "
            f"IS {len(is_sessions)} ({min(is_sessions)} .. {max(is_sessions)}), "
            f"OOS {len(oos_sessions)} ({min(oos_sessions)} .. {max(oos_sessions)}); "
            f"boundary {info.get('boundary')}"
        )
    lines.append("")
    lines.append(
        f"{'Variant':<28}{'IS Net':>12}{'IS PF':>8}{'OOS Net':>12}{'OOS PF':>8}{'Full Net':>12}{'Full PF':>8}{'Max DD':>12}"
    )
    lines.append("-" * 108)
    for row in rows or []:
        periods = row.get("periods") or {}
        is_s = periods.get("is") or {}
        oos_s = periods.get("oos") or {}
        full_s = periods.get("full") or {}
        lines.append(
            f"{str(row.get('label') or ''):<28}"
            f"{_fmt_money(float(is_s.get('net_pnl') or 0.0)):>12}{_wf_pf(is_s):>8}"
            f"{_fmt_money(float(oos_s.get('net_pnl') or 0.0)):>12}{_wf_pf(oos_s):>8}"
            f"{_fmt_money(float(full_s.get('net_pnl') or 0.0)):>12}{_wf_pf(full_s):>8}"
            f"{_fmt_money(float(full_s.get('max_drawdown') or 0.0)):>12}"
        )
    lines.append("-" * 108)
    lines.append("Max DD = Full-period closed-trade equity drawdown. Trade counts (IS/OOS/Full):")
    for row in rows or []:
        periods = row.get("periods") or {}
        lines.append(
            f"• {row.get('label')}: "
            f"{int((periods.get('is') or {}).get('trades') or 0)}/"
            f"{int((periods.get('oos') or {}).get('trades') or 0)}/"
            f"{int((periods.get('full') or {}).get('trades') or 0)}"
        )
    lines.append("Read-only: settings.json is never written by this report.")
    return "\n".join(lines)


# --- Per-symbol parameter sweep (--sweep-symbol-params) ---
# MES/M2K run at roughly 40% lower percentage volatility than MNQ, so
# the MNQ-proven 0.30% bracket / 0.15% ATR floor may be too wide/strict
# for them. The sweep varies MR bracket (stop = TP2, TP1 at half, one
# runner, trail from settings) x ATR15% floor x Donchian ADX minimum
# per symbol independently (mode both; trend legs keep the validated
# TREND_* bracket inside simulate_portfolio). Promotion gates:
SYMBOL_PARAM_BRACKETS = (0.18, 0.22, 0.25, 0.30)
SYMBOL_PARAM_ATR_FLOORS = (0.08, 0.10, 0.12, 0.15)
SYMBOL_PARAM_TREND_ADX = (25.0, 28.0, 30.0)
SYMBOL_PARAM_MIN_IS_PF = 1.20
SYMBOL_PARAM_MIN_OOS_PF = 1.25
SYMBOL_PARAM_MIN_TRADES_PER_HALF = 15


def symbol_param_cell_passes(periods: dict) -> bool:
    """Strict both-halves promotion gate for one sweep cell's periods."""
    periods = periods or {}
    is_s = periods.get("is") or {}
    oos_s = periods.get("oos") or {}
    return (
        int(is_s.get("trades") or 0) >= SYMBOL_PARAM_MIN_TRADES_PER_HALF
        and int(oos_s.get("trades") or 0) >= SYMBOL_PARAM_MIN_TRADES_PER_HALF
        and float(is_s.get("profit_factor") or 0.0) > SYMBOL_PARAM_MIN_IS_PF
        and float(oos_s.get("profit_factor") or 0.0) > SYMBOL_PARAM_MIN_OOS_PF
    )


def rank_symbol_param_cells(cells: list[dict], top_n: int = 5) -> list[dict]:
    """Passing cells ranked by OOS PF (then Full Net), at most ``top_n``."""
    passing = [cell for cell in (cells or []) if symbol_param_cell_passes(cell.get("periods"))]
    return sorted(
        passing,
        key=lambda cell: (
            float(((cell.get("periods") or {}).get("oos") or {}).get("profit_factor") or 0.0),
            float(((cell.get("periods") or {}).get("full") or {}).get("net_pnl") or 0.0),
        ),
        reverse=True,
    )[:top_n]


def run_symbol_param_sweep(
    frames: dict[str, pd.DataFrame],
    settings: dict,
    *,
    commission: float = DEFAULT_COMMISSION_PER_CONTRACT,
    slippage_ticks: int = DEFAULT_SLIPPAGE_TICKS,
    symbols=("SPY", "IWM"),
) -> tuple[dict, dict]:
    """Per-symbol bracket/ATR/ADX grid under current settings (read-only).

    Steps are built once; each symbol (MES/SPY, M2K/IWM) replays
    independently in mode ``both`` (shared-capacity portfolio restricted
    to that symbol, protected guards = 2-strike + $750 daily cap from
    settings). Returns ({root: {"cells", "passing", "total"}}, info)
    with IS/OOS sliced at the chronological half-session boundary.
    ``settings.json`` is never written.
    """
    from strategies.trend_following import build_symbol_series, donchian_signals

    active = coerce_settings(settings)
    steps_by_delta = build_sweep_steps(frames, active, deltas=(0.0,))
    steps = steps_by_delta.get(0.0) or []
    sessions = sorted({step.time.astimezone(CT).date() for step in steps})
    half = len(sessions) // 2
    is_sessions, oos_sessions = sessions[:half], sessions[half:]
    guards = comparison_modes(active)[1]
    base_kwargs = _portfolio_kwargs_from_settings(active)
    results: dict[str, dict] = {}
    for symbol in symbols:
        root = SYMBOLS.get(symbol, symbol)
        symbol_steps = _filter_steps_to_symbols(steps, (symbol,))
        series = build_symbol_series(frames.get(symbol), symbol)
        signals_by_adx = {
            adx_min: donchian_signals(series, adx_min=float(adx_min))
            for adx_min in SYMBOL_PARAM_TREND_ADX
        }
        cells: list[dict] = []
        total = len(SYMBOL_PARAM_BRACKETS) * len(SYMBOL_PARAM_ATR_FLOORS) * len(SYMBOL_PARAM_TREND_ADX)
        done = 0
        for bracket in SYMBOL_PARAM_BRACKETS:
            for atr_floor in SYMBOL_PARAM_ATR_FLOORS:
                for adx_min in SYMBOL_PARAM_TREND_ADX:
                    kwargs = dict(base_kwargs)
                    kwargs.update(
                        stop_pct=float(bracket),
                        target_pct=float(bracket),
                        atr15_min_pct=float(atr_floor),
                    )
                    result, _shield = simulate_portfolio(
                        symbol_steps,
                        signals_by_adx[float(adx_min)],
                        active,
                        guards,
                        commission=commission,
                        slippage_ticks=slippage_ticks,
                        label=f"{root} stop/TP {bracket:g}% ATR>={atr_floor:g}% ADX>={adx_min:g}",
                        **kwargs,
                    )
                    periods = walkforward_period_stats(result.trades, is_sessions)
                    cells.append(
                        {
                            "root": root,
                            "symbol": symbol,
                            "bracket_pct": float(bracket),
                            "atr_floor_pct": float(atr_floor),
                            "trend_adx_min": float(adx_min),
                            "periods": periods,
                        }
                    )
                    done += 1
                    if done % 12 == 0 or done == total:
                        print(f"sweep {root}: {done}/{total} cells", flush=True)
        results[root] = {
            "cells": cells,
            "passing": rank_symbol_param_cells(cells),
            "total": total,
        }
    info = {
        "sessions": sessions,
        "is_sessions": is_sessions,
        "oos_sessions": oos_sessions,
        "boundary": oos_sessions[0] if oos_sessions else None,
    }
    return results, info


def _cell_line(cell: dict) -> str:
    periods = cell.get("periods") or {}
    is_s, oos_s, full_s = periods.get("is") or {}, periods.get("oos") or {}, periods.get("full") or {}
    return (
        f"bracket {float(cell.get('bracket_pct') or 0):.2f}%  "
        f"ATR>={float(cell.get('atr_floor_pct') or 0):.2f}%  "
        f"ADX>={float(cell.get('trend_adx_min') or 0):g}  |  "
        f"IS {_fmt_money(float(is_s.get('net_pnl') or 0.0))} PF {_wf_pf(is_s)} ({int(is_s.get('trades') or 0)}t)  "
        f"OOS {_fmt_money(float(oos_s.get('net_pnl') or 0.0))} PF {_wf_pf(oos_s)} ({int(oos_s.get('trades') or 0)}t)  "
        f"Full {_fmt_money(float(full_s.get('net_pnl') or 0.0))} PF {_wf_pf(full_s)}"
    )


def format_symbol_param_sweep(results: dict, meta: dict | None = None, info: dict | None = None) -> str:
    """Top-5 passing parameter sets per symbol for --sweep-symbol-params."""
    meta = meta or {}
    info = info or {}
    is_sessions = info.get("is_sessions") or []
    oos_sessions = info.get("oos_sessions") or []
    lines = [
        "Per-symbol parameter sweep — MES/M2K independently, mode both, current settings otherwise (offline, read-only)",
        "",
    ]
    if meta:
        if meta.get("source"):
            lines.append(f"Source: {meta.get('source')}")
        if meta.get("bars_cache"):
            lines.append(f"Bars cache: {meta['bars_cache']}")
        lines.append(
            f"Commission: ${float(meta.get('commission', DEFAULT_COMMISSION_PER_CONTRACT)):.2f}/contract/side"
            f"    Slippage: {meta.get('slippage_ticks', DEFAULT_SLIPPAGE_TICKS)} tick adverse"
        )
        lines.append(
            f"settings.json sha256: {str(meta.get('settings_sha256_before') or '')[:12]}"
            f" (after: {str(meta.get('settings_sha256_after') or '')[:12]})"
        )
    if is_sessions and oos_sessions:
        lines.append(
            f"Sessions: {len(is_sessions) + len(oos_sessions)} total — "
            f"IS {len(is_sessions)} ({min(is_sessions)} .. {max(is_sessions)}), "
            f"OOS {len(oos_sessions)} ({min(oos_sessions)} .. {max(oos_sessions)}); "
            f"boundary {info.get('boundary')}"
        )
    lines.append(
        f"Promotion gates: IS PF > {SYMBOL_PARAM_MIN_IS_PF:g}, OOS PF > {SYMBOL_PARAM_MIN_OOS_PF:g}, "
        f">= {SYMBOL_PARAM_MIN_TRADES_PER_HALF} trades per half. Ranked by OOS PF."
    )
    lines.append("Bracket = MR stop/TP2 (TP1 half, 1 runner); Donchian legs keep the validated trend bracket.")
    for root in ("MES", "M2K"):
        entry = (results or {}).get(root) or {}
        passing = entry.get("passing") or []
        lines.append("")
        lines.append(f"{root} — {len(passing)} passing cell(s) of {entry.get('total', 0)} (top {len(passing)} by OOS PF):")
        if passing:
            for rank, cell in enumerate(passing, start=1):
                lines.append(f"  {rank}. {_cell_line(cell)}")
        else:
            lines.append("  none — no parameter set clears both halves; symbol stays disabled under the strict rules.")
            cells = entry.get("cells") or []
            if cells:
                best = max(
                    cells,
                    key=lambda c: float(((c.get("periods") or {}).get("oos") or {}).get("profit_factor") or 0.0),
                )
                lines.append(f"  best OOS PF regardless of gates: {_cell_line(best)}")
    lines.append("")
    lines.append("Read-only: settings.json is never written by this sweep.")
    return "\n".join(lines)


def _trend_period_stats(trades: list) -> dict:
    """IS (May-Sep) / OOS (Oct-Dec) / Full bucket stats for trend rows."""
    is_trades, oos_trades = [], []
    for trade in trades or []:
        day = _trade_closed_day(trade)
        if day is None:
            continue
        if day <= TREND_WF_IS_END:
            is_trades.append(trade)
        else:
            oos_trades.append(trade)
    return {
        "is": _trade_bucket_stats(is_trades),
        "oos": _trade_bucket_stats(oos_trades),
        "full": _trade_bucket_stats(list(trades or [])),
    }


def run_trend_sweep(
    frames: dict[str, pd.DataFrame],
    settings: dict,
    *,
    commission: float = DEFAULT_COMMISSION_PER_CONTRACT,
    slippage_ticks: int = DEFAULT_SLIPPAGE_TICKS,
) -> tuple[list[dict], dict]:
    """MR baseline vs T1–T4 trend candidates vs combined (May-Dec slice).

    The MR baseline is the promoted config plus the 0.15% ATR15% floor
    (the Fix B diagnostic winner, +$6,043/PF 1.51 reference). Trend
    detectors run on the full history (indicator warmup) with signals
    filtered to the slice; each candidate replays standalone. The
    combined row merges the MR trades with the best trend candidate's
    trades (independent simulations — the cross-strategy basket caps
    are not shared, so read it as an overlay upper bound).
    """
    from strategies.trend_following import (
        TREND_CANDIDATES,
        all_candidate_signals,
        build_symbol_series,
        passes_walk_forward,
    )

    active = promoted_settings(settings)
    steps_by_delta = build_sweep_steps(frames, active, deltas=(0.0,))
    all_steps = steps_by_delta.get(0.0) or []
    slice_steps = [s for s in all_steps if s.time.astimezone(CT).date() >= DIAG_START]
    mr_mode = promoted_guard_mode(active)
    mr_result = simulate(
        slice_steps, active, mr_mode,
        commission=commission, slippage_ticks=slippage_ticks,
        stop_pct=0.30, target_pct=0.30, trail_pct=0.0, dynamic_tp2=False,
        min_ema9_stretch_pct=0.0, adx_max=25.0,
        entry_windows=REGIME_MORNING_AFTERNOON_WINDOWS, atr15_min_pct=0.15,
    )
    mr_result.label = "MR baseline (promoted + ATR>=0.15%)"

    series_by_symbol = {
        symbol: build_symbol_series(frames.get(symbol), symbol) for symbol in TRADE_SYMBOLS
    }
    signals_by_candidate = all_candidate_signals(series_by_symbol)
    cutoff = pd.Timestamp(DIAG_START.isoformat(), tz="UTC")
    sliced_frames: dict[str, pd.DataFrame] = {}
    for symbol in TRADE_SYMBOLS:
        frame = frames.get(symbol)
        if frame is None or frame.empty:
            sliced_frames[symbol] = frame
            continue
        sliced_frames[symbol] = frame.loc[pd.to_datetime(frame["date"], utc=True) >= cutoff].reset_index(drop=True)

    rows: list[dict] = []
    mr_periods = _trend_period_stats(mr_result.trades)
    rows.append(
        {
            "label": mr_result.label, "result": mr_result, "periods": mr_periods,
            "full_max_drawdown": float(mr_result.max_drawdown),
            "passes": passes_walk_forward(mr_periods["is"], mr_periods["oos"]),
        }
    )
    trend_rows: list[dict] = []
    for candidate in TREND_CANDIDATES:
        candidate_signals = [
            signal for signal in signals_by_candidate.get(candidate, [])
            if signal["time"].date() >= DIAG_START
        ]
        result = simulate_trend(
            sliced_frames, candidate_signals, active,
            commission=commission, slippage_ticks=slippage_ticks, label=candidate,
        )
        periods = _trend_period_stats(result.trades)
        row = {
            "label": candidate, "result": result, "periods": periods,
            "full_max_drawdown": float(result.max_drawdown),
            "passes": passes_walk_forward(periods["is"], periods["oos"]),
            "signals": len(candidate_signals),
        }
        trend_rows.append(row)
        rows.append(row)

    passing = [row for row in trend_rows if row["passes"]]
    pool = passing or trend_rows
    best = max(
        pool,
        key=lambda row: (
            float(row["periods"]["full"]["profit_factor"]),
            float(row["periods"]["full"]["net_pnl"]),
        ),
    ) if pool else None
    combined = None
    if best is not None:
        combined_trades = list(mr_result.trades) + list(best["result"].trades)
        combined_periods = _trend_period_stats(combined_trades)
        combined = {
            "label": f"Combined MR + {best['label']}",
            "periods": combined_periods,
            "full_max_drawdown": float(
                _trade_bucket_stats(combined_trades)["max_drawdown"]
            ),
            "passes": passes_walk_forward(combined_periods["is"], combined_periods["oos"]),
            "best": best["label"],
        }
    sessions = sorted({step.time.astimezone(CT).date() for step in slice_steps})
    info = {
        "sessions": sessions,
        "best_trend": best["label"] if best else None,
        "best_passes": bool(best and best["passes"]),
        "combined": combined,
        "any_pass": bool(passing),
        "mr_blocks": dict(mr_result.blocks),
    }
    return rows, info


def format_trend_sweep(rows: list[dict], info: dict | None = None, meta: dict | None = None) -> str:
    """Trend-sweep report: per-candidate IS/OOS/Full + promotion verdicts."""
    info = info or {}
    lines = [
        "Trend candidates walk-forward (May-Dec 2026 slice, offline)  |  live settings.json untouched",
        "",
    ]
    if meta:
        lines.append(f"Source: {meta.get('source', 'n/a')}")
        if meta.get("bars_cache"):
            lines.append(f"Bars cache: {meta['bars_cache']} (24h Globex + RTH, useRTH=False)")
        lines.append(
            f"Sessions: {meta.get('sessions', 'n/a')}    "
            "Bars: " + ", ".join(f"{s} {meta.get('bars', {}).get(s, 0)}" for s in TRADE_SYMBOLS)
        )
        lines.append(
            f"Commission: ${meta.get('commission', DEFAULT_COMMISSION_PER_CONTRACT):.2f}/contract/side"
            f"    Slippage: {meta.get('slippage_ticks', DEFAULT_SLIPPAGE_TICKS)} tick adverse"
        )
        before = str(meta.get("settings_sha256_before") or "")
        after = str(meta.get("settings_sha256_after") or "")
        if before or after:
            lines.append(
                f"settings.json sha256 before={before[:12] or 'n/a'} "
                f"after={after[:12] or 'n/a'} identical={before == after and bool(before)}"
            )
    sessions = info.get("sessions") or []
    if sessions:
        lines.append(
            f"Slice: {sessions[0].isoformat()}..{sessions[-1].isoformat()} ({len(sessions)} sessions). "
            "IS = May-Sep 2026, OOS = Oct-Dec 2026 (Chicago close date). "
            "Gate: Net PnL > 0 and PF > 1.25 in BOTH halves."
        )
    lines.append(
        "Trend bracket: stop 0.40%, TP1 1 @ +0.30%, TP2 1 @ +0.60% static, runner trail 0.30% "
        "(tightens to 0.06% past +0.40% profit, shared live rule). Guards: blackout 08:30-08:50, "
        "RTH 08:45-14:55, flat lock, 2-strike, same-side cap 1, 20/5-min cooldowns, session flatten."
    )

    def _cells(stats: dict, max_dd: float) -> tuple[str, str, str, str, str]:
        pf = "n/a" if int(stats.get("trades") or 0) == 0 else _fmt_ratio(float(stats["profit_factor"]))
        return (
            str(int(stats.get("trades") or 0)),
            _fmt_money(float(stats.get("net_pnl") or 0.0)),
            pf,
            _fmt_money(-float(max_dd)),
            _fmt_money(float(stats.get("worst_day") or 0.0)),
        )

    headers = ("Candidate", "Period", "Trades", "Net PnL", "PF", "Max DD", "Worst Day")
    body = []
    for row in rows or []:
        for period_key, period_label in (("is", "IS May-Sep"), ("oos", "OOS Oct-Dec"), ("full", "Full")):
            stats = (row.get("periods") or {}).get(period_key) or {}
            max_dd = (
                float(row.get("full_max_drawdown") or 0.0)
                if period_key == "full"
                else float(stats.get("max_drawdown") or 0.0)
            )
            body.append((str(row["label"]), period_label) + _cells(stats, max_dd))
    lines.extend(_validation_table(headers, body))

    lines.append("")
    lines.append("Promotion verdicts (Net > 0 and PF > 1.25 in BOTH IS and OOS):")
    for row in rows or []:
        verdict = "PASS" if row.get("passes") else "FAIL"
        lines.append(f"  {row['label']}: {verdict}")
    combined = info.get("combined")
    if combined:
        lines.append("")
        lines.append(
            f"Combined overlay ({combined['label']}): independent simulations merged — "
            "cross-strategy basket caps are NOT shared, so treat as an upper-bound overlay."
        )
        combined_body = []
        for period_key, period_label in (("is", "IS May-Sep"), ("oos", "OOS Oct-Dec"), ("full", "Full")):
            stats = (combined.get("periods") or {}).get(period_key) or {}
            max_dd = (
                float(combined.get("full_max_drawdown") or 0.0)
                if period_key == "full"
                else float(stats.get("max_drawdown") or 0.0)
            )
            combined_body.append((combined["label"], period_label) + _cells(stats, max_dd))
        lines.extend(_validation_table(headers, combined_body))
        lines.append(
            f"Combined gate: {'PASS' if combined.get('passes') else 'FAIL'} "
            f"(best trend = {info.get('best_trend')}, passes standalone = {info.get('best_passes')})."
        )
    trend_blocks: dict[str, int] = {}
    for row in (rows or [])[1:]:  # trend candidates only; row 0 is the MR baseline
        for token, count in (row.get("result").blocks if row.get("result") else {}).items():
            if token.startswith("SKIP_"):
                trend_blocks[str(token)] = trend_blocks.get(str(token), 0) + int(count or 0)
    if trend_blocks:
        lines.append("")
        lines.append(
            "Trend entry blocks (all candidates): "
            + ", ".join(f"{token}={trend_blocks[token]}" for token in sorted(trend_blocks))
        )
    lines.append(
        "Notes: MR baseline = promoted config + 15m ATR% >= 0.15% floor (Fix B reference). "
        "Trend signals use completed bars only; fills on the next 1m open. Buckets under ~10 "
        "trades are noise. Only a PASS in both halves earns a forward paper test — never "
        "retune live settings.json from this in-sample slice."
    )
    return "\n".join(lines)


def _trend_best_key(row: dict) -> tuple:
    """Best-cell ranking: gate pass first, then worst-half PF, then Full Net."""
    periods = row.get("periods") or {}
    is_pf = float((periods.get("is") or {}).get("profit_factor") or 0.0)
    oos_pf = float((periods.get("oos") or {}).get("profit_factor") or 0.0)
    return (
        bool(row.get("passes")),
        min(is_pf, oos_pf),
        float((periods.get("full") or {}).get("net_pnl") or 0.0),
    )


def run_trend_portfolio_sweep(
    frames: dict[str, pd.DataFrame],
    settings: dict,
    *,
    commission: float = DEFAULT_COMMISSION_PER_CONTRACT,
    slippage_ticks: int = DEFAULT_SLIPPAGE_TICKS,
) -> tuple[list[dict], dict]:
    """T2/T3 tightening grid + true shared-capacity MR+trend portfolios.

    Standalone grid: each of T2/T3 × ``TREND_ADX_GRID`` × session
    filters replayed via ``simulate_trend`` on the May-Dec slice. The
    best cell per candidate (gate pass, then worst-half PF, then Full
    Net) is labelled and replayed inside ``simulate_portfolio`` with
    the MR baseline in one shared loop. MR standalone is the same
    promoted+ATR-floor replay as ``--sweep-trend`` (the +$6,043/PF 1.51
    reference). In-memory settings only; ``settings.json`` untouched.
    """
    from strategies.trend_following import (
        T2_EMA_PULLBACK,
        T3_DONCHIAN,
        build_symbol_series,
        donchian_signals,
        ema_pullback_signals,
        passes_walk_forward,
    )

    active = promoted_settings(settings)
    steps_by_delta = build_sweep_steps(frames, active, deltas=(0.0,))
    all_steps = steps_by_delta.get(0.0) or []
    slice_steps = [s for s in all_steps if s.time.astimezone(CT).date() >= DIAG_START]
    mr_mode = promoted_guard_mode(active)
    mr_result = simulate(
        slice_steps, active, mr_mode,
        commission=commission, slippage_ticks=slippage_ticks,
        stop_pct=0.30, target_pct=0.30, trail_pct=0.0, dynamic_tp2=False,
        min_ema9_stretch_pct=0.0, adx_max=25.0,
        entry_windows=REGIME_MORNING_AFTERNOON_WINDOWS, atr15_min_pct=0.15,
    )
    mr_result.label = "MR baseline (promoted + ATR>=0.15%)"

    series_by_symbol = {
        symbol: build_symbol_series(frames.get(symbol), symbol) for symbol in TRADE_SYMBOLS
    }
    cutoff = pd.Timestamp(DIAG_START.isoformat(), tz="UTC")
    sliced_frames: dict[str, pd.DataFrame] = {}
    for symbol in TRADE_SYMBOLS:
        frame = frames.get(symbol)
        if frame is None or frame.empty:
            sliced_frames[symbol] = frame
            continue
        sliced_frames[symbol] = frame.loc[
            pd.to_datetime(frame["date"], utc=True) >= cutoff
        ].reset_index(drop=True)

    def _signals_for(candidate: str, adx_min: float) -> list[dict]:
        detector = ema_pullback_signals if candidate == T2_EMA_PULLBACK else donchian_signals
        merged: list[dict] = []
        for symbol in TRADE_SYMBOLS:
            merged.extend(detector(series_by_symbol[symbol], adx_min=adx_min))
        merged = [s for s in merged if s["time"].date() >= DIAG_START]
        merged.sort(key=lambda row: (int(row["close_ns"]), str(row["symbol"])))
        return merged

    grid: list[dict] = []
    best_by_candidate: dict[str, dict] = {}
    for candidate in (T2_EMA_PULLBACK, T3_DONCHIAN):
        cells: list[dict] = []
        for adx_min in TREND_ADX_GRID:
            signals = _signals_for(candidate, float(adx_min))
            for session_name, windows in TREND_SESSION_FILTERS.items():
                cell_label = f"{candidate} ADX>={adx_min:g} {session_name}"
                result = simulate_trend(
                    sliced_frames, signals, active,
                    commission=commission, slippage_ticks=slippage_ticks,
                    label=cell_label, entry_windows=windows,
                )
                periods = _trend_period_stats(result.trades)
                cell = {
                    "label": cell_label,
                    "candidate": candidate,
                    "adx_min": float(adx_min),
                    "session": session_name,
                    "windows": windows,
                    "signals": signals,
                    "result": result,
                    "periods": periods,
                    "full_max_drawdown": float(result.max_drawdown),
                    "passes": passes_walk_forward(periods["is"], periods["oos"]),
                }
                cells.append(cell)
                grid.append(cell)
        best_by_candidate[candidate] = max(cells, key=_trend_best_key)

    rows: list[dict] = []
    mr_periods = _trend_period_stats(mr_result.trades)
    rows.append(
        {
            "label": mr_result.label, "result": mr_result, "periods": mr_periods,
            "full_max_drawdown": float(mr_result.max_drawdown),
            "passes": passes_walk_forward(mr_periods["is"], mr_periods["oos"]),
            "detail": "standalone (promoted + ATR>=0.15%)",
        }
    )
    for candidate in (T2_EMA_PULLBACK, T3_DONCHIAN):
        best = best_by_candidate[candidate]
        rows.append(
            {
                "label": f"Best {candidate} standalone",
                "result": best["result"], "periods": best["periods"],
                "full_max_drawdown": best["full_max_drawdown"],
                "passes": best["passes"],
                "detail": f"ADX>={best['adx_min']:g}, {best['session']}, {best['result'].label}",
            }
        )
    portfolio_info: dict[str, dict] = {}
    for candidate in (T2_EMA_PULLBACK, T3_DONCHIAN):
        best = best_by_candidate[candidate]
        port_label = f"MR + Best {candidate} (shared)"
        result, shield = simulate_portfolio(
            slice_steps, best["signals"], active, mr_mode,
            commission=commission, slippage_ticks=slippage_ticks,
            stop_pct=0.30, target_pct=0.30, trail_pct=0.0, dynamic_tp2=False,
            adx_max=25.0, atr15_min_pct=0.15,
            mr_entry_windows=REGIME_MORNING_AFTERNOON_WINDOWS,
            trend_entry_windows=best["windows"],
            label=port_label,
        )
        periods = _trend_period_stats(result.trades)
        portfolio_info[candidate] = shield
        rows.append(
            {
                "label": port_label, "result": result, "periods": periods,
                "full_max_drawdown": float(result.max_drawdown),
                "passes": passes_walk_forward(periods["is"], periods["oos"]),
                "detail": (
                    f"ADX>={best['adx_min']:g}, {best['session']}; "
                    f"MR trades={shield.get('mr_trades')}, trend trades={shield.get('trend_trades')}"
                ),
            }
        )
    sessions = sorted({step.time.astimezone(CT).date() for step in slice_steps})
    info = {
        "sessions": sessions,
        "grid": grid,
        "best": {
            candidate: {
                "adx_min": best_by_candidate[candidate]["adx_min"],
                "session": best_by_candidate[candidate]["session"],
                "passes": best_by_candidate[candidate]["passes"],
                "label": best_by_candidate[candidate]["label"],
            }
            for candidate in best_by_candidate
        },
        "portfolio_shield": portfolio_info,
    }
    return rows, info


def format_trend_portfolio(
    rows: list[dict], info: dict | None = None, meta: dict | None = None
) -> str:
    """Portfolio report: tightening grid + standalone vs shared entities."""
    info = info or {}
    lines = [
        "Trend tightening + shared-capacity portfolio (May-Dec 2026 slice, offline)  |  live settings.json untouched",
        "",
    ]
    if meta:
        lines.append(f"Source: {meta.get('source', 'n/a')}")
        if meta.get("bars_cache"):
            lines.append(f"Bars cache: {meta['bars_cache']} (24h Globex + RTH, useRTH=False)")
        lines.append(
            f"Sessions: {meta.get('sessions', 'n/a')}    "
            "Bars: " + ", ".join(f"{s} {meta.get('bars', {}).get(s, 0)}" for s in TRADE_SYMBOLS)
        )
        lines.append(
            f"Commission: ${meta.get('commission', DEFAULT_COMMISSION_PER_CONTRACT):.2f}/contract/side"
            f"    Slippage: {meta.get('slippage_ticks', DEFAULT_SLIPPAGE_TICKS)} tick adverse"
        )
        before = str(meta.get("settings_sha256_before") or "")
        after = str(meta.get("settings_sha256_after") or "")
        if before or after:
            lines.append(
                f"settings.json sha256 before={before[:12] or 'n/a'} "
                f"after={after[:12] or 'n/a'} identical={before == after and bool(before)}"
            )
    sessions = info.get("sessions") or []
    if sessions:
        lines.append(
            f"Slice: {sessions[0].isoformat()}..{sessions[-1].isoformat()} ({len(sessions)} sessions). "
            "IS = May-Sep 2026, OOS = Oct-Dec 2026 (Chicago close date). "
            "Gate: Net PnL > 0 and PF > 1.25 in BOTH halves."
        )
    lines.append(
        "Shared loop: one account, same-side cap 1 across strategies, per-symbol flat lock + "
        "cooldowns shared, 2-strike lockout SHARED (combined closed trades), daily-loss halt "
        "shared, 15% drawdown shield on marked equity (entries only). MR arbitrates before "
        "trend each minute. Equity base $100,000 for the shield percent."
    )
    grid = info.get("grid") or []
    if grid:
        lines.append("")
        lines.append("Tightening grid (standalone; best cell per candidate marked with *):")
        best_labels = {
            (info.get("best") or {}).get(candidate, {}).get("label")
            for candidate in ((info.get("best") or {}).keys())
        }
        grid_headers = ("Candidate", "ADX>=", "Session", "IS Net", "IS PF", "OOS Net", "OOS PF", "Full Net", "Full PF", "Gate")
        grid_body = []
        for cell in grid:
            periods = cell.get("periods") or {}
            def _pf(stats) -> str:
                return "n/a" if int(stats.get("trades") or 0) == 0 else _fmt_ratio(float(stats["profit_factor"]))
            mark = "*" if cell.get("label") in best_labels else ""
            grid_body.append(
                (
                    str(cell.get("candidate")),
                    f"{float(cell.get('adx_min') or 0):g}{mark}",
                    str(cell.get("session")),
                    _fmt_money(float((periods.get("is") or {}).get("net_pnl") or 0.0)),
                    _pf(periods.get("is") or {}),
                    _fmt_money(float((periods.get("oos") or {}).get("net_pnl") or 0.0)),
                    _pf(periods.get("oos") or {}),
                    _fmt_money(float((periods.get("full") or {}).get("net_pnl") or 0.0)),
                    _pf(periods.get("full") or {}),
                    "PASS" if cell.get("passes") else "FAIL",
                )
            )
        lines.extend(_validation_table(grid_headers, grid_body))

    def _cells(stats: dict, max_dd: float) -> tuple[str, str, str, str, str]:
        pf = "n/a" if int(stats.get("trades") or 0) == 0 else _fmt_ratio(float(stats["profit_factor"]))
        return (
            str(int(stats.get("trades") or 0)),
            _fmt_money(float(stats.get("net_pnl") or 0.0)),
            pf,
            _fmt_money(-float(max_dd)),
            _fmt_money(float(stats.get("worst_day") or 0.0)),
        )

    headers = ("Portfolio", "Period", "Trades", "Net PnL", "PF", "Max DD", "Worst Day")
    body = []
    for row in rows or []:
        for period_key, period_label in (("is", "IS May-Sep"), ("oos", "OOS Oct-Dec"), ("full", "Full")):
            stats = (row.get("periods") or {}).get(period_key) or {}
            max_dd = (
                float(row.get("full_max_drawdown") or 0.0)
                if period_key == "full"
                else float(stats.get("max_drawdown") or 0.0)
            )
            body.append((str(row["label"]), period_label) + _cells(stats, max_dd))
    lines.append("")
    lines.append("Entities (Full Max DD is the true shared-cashflow drawdown for portfolios):")
    lines.extend(_validation_table(headers, body))
    lines.append("")
    lines.append("Verdicts (Net > 0 and PF > 1.25 in BOTH IS and OOS):")
    for row in rows or []:
        verdict = "PASS" if row.get("passes") else "FAIL"
        lines.append(f"  {row['label']}: {verdict} — {row.get('detail') or ''}")
    shields = info.get("portfolio_shield") or {}
    if shields:
        lines.append("")
        for candidate, shield in shields.items():
            lines.append(
                f"Shield {candidate}: base=${float(shield.get('equity_base') or 0):,.0f} "
                f"tripped={bool(shield.get('shield_tripped'))} (x{int(shield.get('shield_trips') or 0)}) "
                f"peak=${float(shield.get('equity_peak') or 0):,.2f} "
                f"min=${float(shield.get('equity_min') or 0):,.2f} "
                f"final=${float(shield.get('equity_final') or 0):,.2f} "
                f"(limit {float(shield.get('max_account_drawdown_pct') or 0):g}%)"
            )
    lines.append(
        "Notes: best cell = gate pass, then worst-half PF, then Full Net (declared before "
        "running). Portfolio Full Max DD comes from the single-loop cashflow curve; IS/OOS "
        "Max DD slices closed-trade equity. MR standalone uses the existing simulate() path "
        "(+$6,043/PF 1.51 reference); portfolio MR legs arbitrate inside the shared loop. "
        "Buckets under ~10 trades are noise; in-sample slice — PASS earns only a forward "
        "paper test, never a live retune."
    )
    return "\n".join(lines)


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
    extra_meta: dict | None = None,
) -> Path:
    """Persist fetched 24h bars to ``backtest_bars_cache.json``.

    Rows use the compact ``t/o/h/l/c`` shape ``eod_chart.normalize_bars``
    already reads, keyed by display symbol (SPY/QQQ/IWM), with the exact
    ``useRTH=False`` / bar size / contract labels recorded alongside so a
    later offline run can prove what it replayed. ``extra_meta`` merges
    at the top level (spliced contract detail, fetch progress) for the
    incremental long-fetch saves. The write is atomic (temp sibling +
    rename) so a kill mid-save can never corrupt the last good cache.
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
    if extra_meta:
        payload.update(extra_meta)
    tmp = target.parent / (target.name + ".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(target)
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


def _load_cache_meta(path: Path | None = None) -> dict:
    """Top-level metadata of ``backtest_bars_cache.json`` ({} if absent).

    Carries the spliced-contract detail and per-chunk fetch progress
    the incremental fetcher writes, so a resumed run can skip chunks
    that already landed on disk.
    """
    import json

    target = Path(path) if path is not None else BACKTEST_BARS_CACHE_PATH
    if not target.exists():
        return {}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _load_cache_progress(path: Path | None = None) -> set[str]:
    """Completed chunk keys recorded by an incremental fetch (may be empty)."""
    progress = _load_cache_meta(path).get("fetch_progress")
    if not isinstance(progress, list):
        return set()
    return {str(key) for key in progress}


def spliced_contract_mismatches(meta: dict | None) -> list[str]:
    """Segments where ``fetched_local_symbol`` != intended ``local_symbol``.

    Empty when the cache detail is absent or every recorded segment
    fetched its exact front month. A non-empty result means the cache
    was built by back-month substitution and its bars (mostly flat
    h == l in thin deferred contracts) must not be trusted.
    """
    out: list[str] = []
    spliced = (meta or {}).get("spliced_contracts")
    if not isinstance(spliced, dict):
        return out
    for root, rows in spliced.items():
        for row in rows or []:
            if not isinstance(row, dict):
                continue
            intended = str(row.get("local_symbol") or "")
            fetched = str(row.get("fetched_local_symbol") or "")
            if fetched and intended and fetched != intended:
                out.append(f"{root}:{intended}!={fetched}")
    return out


def cache_data_quality(grouped: dict | None, flat_flag_pct: float = 5.0) -> list[dict]:
    """Flat-bar (h == l) share per symbol per month.

    Accepts normalized rows (time/high/low) or raw cache rows
    (t/h/l). Returns rows ``{symbol, month, bars, flat, flat_pct,
    flagged}`` sorted by symbol/month; ``flagged`` above
    ``flat_flag_pct`` percent flat — the signature of a thin
    substituted back month.
    """
    counts: dict[tuple[str, str], list[int]] = {}
    for symbol, rows in (grouped or {}).items():
        for row in rows or []:
            if not isinstance(row, dict):
                continue
            stamp = row.get("time", row.get("t"))
            month = str(stamp)[:7]
            high = row.get("high", row.get("h"))
            low = row.get("low", row.get("l"))
            if high is None or low is None or len(month) < 7:
                continue
            bucket = counts.setdefault((str(symbol), month), [0, 0])
            bucket[0] += 1
            if float(high) == float(low):
                bucket[1] += 1
    out = []
    for (symbol, month), (bars, flat) in sorted(counts.items()):
        pct = 100.0 * flat / bars if bars else 0.0
        out.append(
            {
                "symbol": symbol,
                "month": month,
                "bars": bars,
                "flat": flat,
                "flat_pct": pct,
                "flagged": pct > float(flat_flag_pct),
            }
        )
    return out


def format_cache_data_quality(
    grouped: dict | None, meta: dict | None = None, flat_flag_pct: float = 5.0
) -> str:
    """Human-readable flat-bar report + spliced-contract mismatch flags."""
    lines = ["Backtest cache data quality (flat bars h == l, flag > "
             f"{float(flat_flag_pct):.0f}%)"]
    mismatches = spliced_contract_mismatches(meta)
    if mismatches:
        lines.append(
            "  !! SUBSTITUTED SEGMENTS (fetched != front month): "
            + ", ".join(mismatches)
        )
    rows = cache_data_quality(grouped, flat_flag_pct=flat_flag_pct)
    if not rows:
        lines.append("  (no bars)")
        return "\n".join(lines)
    for row in rows:
        mark = "  !! FLAG" if row["flagged"] else ""
        lines.append(
            f"  {row['symbol']} {row['month']}: {row['bars']} bars, "
            f"{row['flat']} flat ({row['flat_pct']:.1f}%){mark}"
        )
    return "\n".join(lines)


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


def _ibkr_fetch_window(days: int, now=None) -> tuple[datetime, datetime]:
    """Fetch (start, end) for a ``days``-back pull; start is 17:00 CT.

    The window starts one extra day early at 17:00 CT (the Globex evening
    open) so the earliest replay session still opens with a full overnight
    warmup.
    """
    end = now if now is not None else datetime.now(CT)
    if end.tzinfo is None:
        end = end.replace(tzinfo=CT)
    start = (end - timedelta(days=int(days) + 1)).replace(hour=17, minute=0, second=0, microsecond=0)
    return start, end


def _ibkr_chunk_anchors(days: int, now=None, chunk_days: int = IBKR_CHUNK_DAYS) -> list[datetime]:
    """End-of-chunk instants tiling the fetch window ``days`` calendar days back.

    Anchors step ``chunk_days`` apart with ``now`` as the final anchor;
    each "7 D" request reaches back past the previous anchor, so the
    merged series has no gaps.
    """
    start, end = _ibkr_fetch_window(days, now=now)
    anchors: list[datetime] = []
    cursor = start + timedelta(days=int(chunk_days))
    while cursor < end:
        anchors.append(cursor)
        cursor += timedelta(days=int(chunk_days))
    anchors.append(end)
    return anchors


def quarterly_third_friday(year: int, month: int) -> date:
    """Third Friday of the month: CME quarterly equity-index expiry day."""
    first = date(int(year), int(month), 1)
    offset = (4 - first.weekday()) % 7  # days until the first Friday
    return date(int(year), int(month), 1 + offset + 14)


def contract_roll_instant(
    year: int, month: int, rollover_days: int = IBKR_ROLLOVER_DAYS_BEFORE_EXPIRY
) -> datetime:
    """Splice instant for one quarterly contract: expiry minus the rollover
    buffer, at that day's 17:00 CT Globex open."""
    roll_date = quarterly_third_friday(year, month) - timedelta(days=int(rollover_days))
    return datetime(roll_date.year, roll_date.month, roll_date.day, 17, 0, tzinfo=CT)


def _quarter_local_symbol(root: str, year: int, month: int) -> str:
    """Local symbol for a quarterly contract, e.g. MES + Dec 2026 -> MESZ6."""
    return f"{root}{IBKR_QUARTER_CODES[int(month)]}{int(year) % 10}"


def quarterly_front_windows(
    start: datetime,
    end: datetime,
    rollover_days: int = IBKR_ROLLOVER_DAYS_BEFORE_EXPIRY,
) -> list[dict]:
    """Front-month windows tiling ``[start, end]`` by quarterly contract.

    Contract C is front from the previous quarter's roll instant until
    its own roll instant (expiry minus ``rollover_days`` at 17:00 CT),
    clipped to the fetch window. Quarters are Mar/Jun/Sep/Dec (H/M/U/Z).
    Each window records year/month, ``YYYYMM`` contract month, expiry
    date, roll instant, local-symbol suffix, and the clipped segment.
    """
    if start.tzinfo is None:
        start = start.replace(tzinfo=CT)
    if end.tzinfo is None:
        end = end.replace(tzinfo=CT)
    quarters: list[tuple[int, int]] = []
    for year in range(start.year - 1, end.year + 2):
        for month in IBKR_QUARTER_MONTHS:
            quarters.append((year, month))
    quarters.sort()
    windows: list[dict] = []
    for index, (year, month) in enumerate(quarters):
        seg_end = contract_roll_instant(year, month, rollover_days)
        if index == 0:
            seg_start = datetime(year, month, 1, tzinfo=CT) - timedelta(days=120)
        else:
            prev_year, prev_month = quarters[index - 1]
            seg_start = contract_roll_instant(prev_year, prev_month, rollover_days)
        clipped_start = max(start, seg_start)
        clipped_end = min(end, seg_end)
        if clipped_start >= clipped_end:
            continue
        windows.append(
            {
                "year": year,
                "month": month,
                "contract_month": f"{year:04d}{month:02d}",
                "month_code": IBKR_QUARTER_CODES[month],
                "expiry": quarterly_third_friday(year, month),
                "roll_instant": seg_end,
                "seg_start": clipped_start,
                "seg_end": clipped_end,
            }
        )
    windows.sort(key=lambda window: window["seg_start"])
    return windows


def ibkr_segment_chunks(
    seg_start: datetime, seg_end: datetime, chunk_days: int = IBKR_CHUNK_DAYS
) -> list[tuple[datetime, datetime]]:
    """Chronological (chunk_start, chunk_end) tiles covering one segment.

    Tiles backwards from ``seg_end`` in ``chunk_days`` steps so every
    chunk except possibly the first spans a full IBKR "7 D" request;
    the first chunk is clipped at ``seg_start``.
    """
    chunks: list[tuple[datetime, datetime]] = []
    cursor_end = seg_end
    while cursor_end > seg_start:
        cursor_start = max(seg_start, cursor_end - timedelta(days=int(chunk_days)))
        chunks.append((cursor_start, cursor_end))
        cursor_end = cursor_start
    chunks.reverse()
    return chunks


def _rows_in_window(rows: list[dict], start: datetime, end: datetime) -> list[dict]:
    """Rows whose bar time falls in ``[start, end)`` (splice clipping)."""
    lo, hi = _as_utc(start), _as_utc(end)
    kept: list[dict] = []
    for row in rows or []:
        moment = _row_value(row, "time", "t", "date", "timestamp")
        if moment is None:
            continue
        stamp = _as_utc(moment)
        if lo <= stamp < hi:
            kept.append(row)
    return kept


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


def _gap_overlaps_rth(start, end) -> bool:
    """True when ``[start, end]`` intersects a weekday 08:30-15:15 CT window."""
    first = _as_utc(start).tz_convert(CT).date()
    last = _as_utc(end).tz_convert(CT).date()
    cursor = first
    while cursor <= last:
        if cursor.weekday() < 5:
            win_start = datetime(cursor.year, cursor.month, cursor.day, 8, 30, tzinfo=CT)
            win_end = datetime(cursor.year, cursor.month, cursor.day, 15, 15, tzinfo=CT)
            if _as_utc(start) < _as_utc(win_end) and _as_utc(end) > _as_utc(win_start):
                return True
        cursor += timedelta(days=1)
    return False


def _fill_ibkr_gaps(
    ib,
    contract,
    merged: dict[str, dict],
    root: str,
    seg_start: datetime | None = None,
    seg_end: datetime | None = None,
) -> dict[str, dict]:
    """Refetch daily windows wherever the merged series holes out.

    A hole is a gap over 3 hours between consecutive bars that is not
    the Friday-close to Sunday-open weekend break (the daily 16:00-17:00
    CT halt is only 1 hour and never trips this). Each hole is tiled
    with "1 D" requests anchored at successive 17:00 CT instants plus
    the hole's end; holiday-shaped holes simply return no bars. With
    ``seg_start``/``seg_end`` (one spliced contract segment) only holes
    inside the segment are considered and refetched rows are clipped
    to it, so a neighbouring contract's bars are never overwritten with
    this contract's prices across a roll.
    """
    if len(merged) < 2:
        return merged
    ordered = [merged[key] for key in sorted(merged)]
    if seg_start is not None and seg_end is not None:
        lo, hi = _as_utc(seg_start), _as_utc(seg_end)
        ordered = [row for row in ordered if lo <= _as_utc(row["time"]) < hi]
    gaps: list[tuple] = []
    for previous, current in zip(ordered, ordered[1:]):
        start, end = previous["time"], current["time"]
        if end - start <= timedelta(hours=3):
            continue
        if start.weekday() == 4 and end.weekday() == 6:
            continue
        # Within one spliced segment, overnight-only holes are usually
        # structural (a deferred substitute contract simply did not
        # trade overnight; refetching returns the same "no data").
        # Only gaps touching the RTH window are refilled there.
        if seg_start is not None and not _gap_overlaps_rth(start, end):
            continue
        gaps.append((start, end))
    for start, end in gaps[:15 if seg_start is not None else 40]:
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
            rows = _ibkr_request_rows(ib, contract, anchor, "1 D", timeout=20)
            if seg_start is not None and seg_end is not None:
                rows = _rows_in_window(rows, seg_start, seg_end)
            for row in rows:
                merged[row["time"].isoformat()] = row
            _ibkr_sleep(ib)
    return merged


def _resolve_quarterly_contract(ib, root: str, year: int, month: int):
    """Qualify one explicit quarterly contract (e.g. MES Dec 2026).

    Returns the qualified contract, or None when IBKR will not qualify
    it. ``includeExpired=True`` is load-bearing: without it expired
    quarterly contracts fail qualify with Error 200 (probed live
    2026-12-19: M6/U6/H6/Z5), which previously made the splicer
    substitute a thin still-listed back month and produced mostly
    flat (h == l) bars for whole segments. IBKR serves expired
    futures for about two years after expiry when asked. A qualify
    *exception* also returns None: callers must abort loudly rather
    than fetch an unqualified or substitute contract.
    """
    from ib_insync import Future

    contract = Future(
        root,
        lastTradeDateOrContractMonth=f"{int(year):04d}{int(month):02d}",
        exchange=CME_EXCHANGE,
        currency="USD",
        includeExpired=True,
    )
    try:
        qualified = ib.qualifyContracts(contract)
    except Exception as exc:
        print(f"IBKR 24h qualify failed for {root} {year}-{month:02d}: {exc}", flush=True)
        return None
    if qualified:
        return qualified[0]
    print(
        f"IBKR 24h {root} {year}-{month:02d} not defined (expired listing purged)",
        flush=True,
    )
    return None


def _defined_contracts_by_expiry(ib, root: str) -> list:
    """Defined contracts for ``root`` incl. expired, earliest expiry first.

    ``includeExpired=True`` so expired quarterly listings are returned
    too (IBKR retains them about two years). Contract-details expiries
    are YYYYMMDD, so plain string order is chronological.
    """
    from ib_insync import Future

    try:
        details = ib.reqContractDetails(
            Future(root, exchange=CME_EXCHANGE, currency="USD", includeExpired=True)
        )
    except Exception as exc:
        print(f"IBKR 24h contract details failed for {root}: {exc}", flush=True)
        return []
    contracts = []
    for item in details or []:
        contract = getattr(item, "contract", item)
        if contract is not None:
            contracts.append(contract)
    contracts.sort(
        key=lambda contract: str(
            getattr(contract, "lastTradeDateOrContractMonth", "") or ""
        )
    )
    return contracts


class SplicedContractMismatch(RuntimeError):
    """A spliced segment resolved to a contract other than its front month.

    Raised instead of substituting a still-listed back month: the old
    substitution silently produced degenerate flat bars and invalid
    backtest results. Fetching must abort, never degrade.
    """


def _segment_contract(ib, root: str, window: dict, defined_cache: dict | None = None):
    """Exact front-month contract for one spliced segment, or abort.

    Qualifies the explicit quarterly contract with
    ``includeExpired=True`` and hard-checks the qualified
    ``localSymbol`` against the intended front month. Any mismatch or
    failed qualify raises :class:`SplicedContractMismatch` — there is
    deliberately no substitute-contract fallback. ``defined_cache`` is
    accepted for call-site compatibility and ignored.
    Returns ``(contract, fetched_label)``.
    """
    from data_fetcher import contract_label

    intended = _quarter_local_symbol(root, window["year"], window["month"])
    exact = _resolve_quarterly_contract(ib, root, window["year"], window["month"])
    if exact is None:
        raise SplicedContractMismatch(
            f"IBKR 24h {root} segment {window['contract_month']}: exact front "
            f"contract {intended} would not qualify (includeExpired=True); "
            "aborting fetch instead of substituting a back month"
        )
    label = contract_label(exact)
    local = str(getattr(exact, "localSymbol", "") or "")
    month = str(getattr(exact, "lastTradeDateOrContractMonth", "") or "")
    if local:
        fetched = local
    elif month.startswith(str(window["contract_month"])):
        # Unqualified-but-explicit contract (fake IB in tests): the
        # contract month itself pins the intended front month.
        fetched = intended
    else:
        fetched = label
    if fetched != intended:
        raise SplicedContractMismatch(
            f"IBKR 24h {root} segment {window['contract_month']}: fetched "
            f"{fetched!r} != intended front month {intended!r}; aborting fetch"
        )
    return exact, fetched


def _fetch_ibkr_24h(
    days: int,
    ib=None,
    client_id: int = IB_EOD_CLIENT_ID,
    contracts: dict | None = None,
    chunk_days: int = IBKR_CHUNK_DAYS,
    now=None,
    cache_path: Path | None = None,
    rollover_days: int = IBKR_ROLLOVER_DAYS_BEFORE_EXPIRY,
    resume: bool = True,
) -> tuple[dict[str, list], dict[str, str]]:
    """Fetch continuous 24-hour 1m bars for MES/MNQ/M2K from IBKR.

    One read-only connection on ``client_id`` (99 by default, the same
    dedicated client the EOD downloads use, so it never collides with
    the live scanner on clientIds 1/11), ``reqHistoricalData`` with
    ``useRTH=False`` so overnight Globex ETH and RTH arrive as one
    continuous series — the same bars the live indicators warm up on.
    Bars are merged by timestamp across chunks and are NOT filtered to
    a calendar date (the EOD fetcher's per-date filter would drop the
    previous evening's Globex session). An injected ``ib`` stays
    connected (tests); an owned connection is disconnected before
    returning. Returns ``(grouped, {root: label})``.

    Default is quarterly splicing: the window is tiled into front-month
    segments (:func:`quarterly_front_windows`, H/M/U/Z contracts rolling
    ``rollover_days`` before the third-Friday expiry) and each segment
    is fetched from its own explicit contract, clipped to the segment
    so no contract's prices bleed across a roll. Expired front months
    are qualified with ``includeExpired=True``; a segment that cannot
    resolve to its exact front month aborts the fetch
    (:class:`SplicedContractMismatch`) — no back-month substitution.
    The fetched contract per segment is recorded in the cache detail
    (``fetched_local_symbol``) alongside the intended front month and
    hard-checked equal. The returned label per root joins every
    spliced front ``localSymbol`` in window order. Passing
    ``contracts`` pins one contract per root for the whole window (the
    legacy single-contract path, kept for tests/callers that already
    resolved the exact contract).

    With ``cache_path`` set, progress is persisted incrementally: the
    cache is rewritten (atomically) after every chunk and every
    segment gap-fill, recording per-chunk keys in ``fetch_progress``
    plus the spliced-contract detail. Pacing pauses, gateway resets,
    or a killed process therefore never lose fetched bars, and a
    resumed run (``resume=True``, the default) seeds from the cache
    on disk and skips chunks already recorded. A spliced fetch that
    fails partway returns the bars fetched so far; the pinned path
    keeps its legacy empty-on-failure return.
    """
    from data_fetcher import contract_label, resolve_front_contract
    from eod_chart import _connect_eod_ib, _disconnect_quietly, normalize_bars

    target_path = Path(cache_path) if cache_path is not None else None
    pinned = dict(contracts or {})
    spliced = not pinned
    start, end = _ibkr_fetch_window(days, now=now)
    windows = quarterly_front_windows(start, end, rollover_days) if spliced else []
    grouped: dict[str, list] = {symbol: [] for symbol in TRADE_SYMBOLS}
    labels: dict[str, str] = {}
    progress: set[str] = set()
    spliced_detail: dict[str, list] = {}
    if target_path is not None and resume:
        mismatches = spliced_contract_mismatches(_load_cache_meta(target_path))
        if mismatches:
            raise SplicedContractMismatch(
                "refusing to resume from cache with substituted segments "
                f"(fetched != front month): {mismatches}; delete/move the "
                "cache and refetch with includeExpired=True"
            )
        progress = _load_cache_progress(target_path)
        seeded = _load_backtest_cache(target_path)
        for symbol in TRADE_SYMBOLS:
            grouped[symbol] = list(seeded.get(symbol) or [])
    if spliced:
        for symbol in TRADE_SYMBOLS:
            root = SYMBOLS.get(symbol, "")
            detail_rows: list[dict] = []
            for window in windows:
                detail_rows.append(
                    {
                        "local_symbol": _quarter_local_symbol(
                            root, window["year"], window["month"]
                        ),
                        "contract_month": window["contract_month"],
                        "expiry": window["expiry"].isoformat(),
                        "roll_instant": window["roll_instant"].isoformat(),
                        "seg_start": window["seg_start"].isoformat(),
                        "seg_end": window["seg_end"].isoformat(),
                    }
                )
            spliced_detail[root] = detail_rows
            labels[root] = ",".join(row["local_symbol"] for row in detail_rows)

    def _persist() -> None:
        if target_path is None:
            return
        try:
            _save_backtest_cache(
                grouped,
                target_path,
                contracts=labels,
                extra_meta={
                    "spliced_contracts": spliced_detail,
                    "fetch_progress": sorted(progress),
                    "fetch_window": {
                        "start": start.isoformat(),
                        "end": end.isoformat(),
                        "days": int(days),
                        "rollover_days": int(rollover_days),
                        "use_rth": False,
                        "bar_size": IBKR_BAR_SIZE,
                    },
                },
            )
        except (OSError, TypeError, ValueError) as exc:
            print(f"warning: incremental cache save failed: {exc}", flush=True)

    def _fetch_chunk(ib, contract, anchor, clip=None) -> list[dict]:
        # One weekly attempt, then straight to daily tiling: HMDS weekly
        # queries against older dates frequently hang past the client
        # timeout, so a 60s retry mostly waits twice for the same stall
        # (probed live 2026-12-19 during the 365-day pull). Daily "1 D"
        # requests answer or fail fast and tile the same window. For
        # anchors more than 30 days before the fetch end the weekly
        # attempt is skipped outright (probed 2026-12-24: every old
        # weekly request burned the full 30s timeout, then daily tiling
        # succeeded in about the same time).
        if anchor >= end - timedelta(days=30):
            chunk = _ibkr_request_rows(ib, contract, anchor, f"{int(chunk_days)} D")
        else:
            chunk = []
        if not chunk:
            cursor = anchor
            daily: list[dict] = []
            for _ in range(int(chunk_days)):
                daily.extend(_ibkr_request_rows(ib, contract, cursor, "1 D", timeout=20))
                cursor -= timedelta(days=1)
                _ibkr_sleep(ib)
            chunk = daily
        rows = normalize_bars(chunk)
        if clip is not None:
            rows = _rows_in_window(rows, clip[0], clip[1])
        return rows

    owned = ib is None
    try:
        if owned:
            ib = _connect_eod_ib(int(client_id))
        if not spliced:
            anchors = _ibkr_chunk_anchors(days, now=now, chunk_days=chunk_days)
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
                    rows = _fetch_chunk(ib, contract, anchor)
                    for row in rows:
                        merged[row["time"].isoformat()] = row
                    progress_key = f"{root}:pinned:{anchor.isoformat()}"
                    progress.add(progress_key)
                    print(
                        f"IBKR 24h {root} chunk ending {anchor.isoformat()}: "
                        f"{len(rows)} bars (merged {len(merged)})",
                        flush=True,
                    )
                    _ibkr_sleep(ib)
                merged = _fill_ibkr_gaps(ib, contract, merged, root)
                grouped[symbol] = [merged[key] for key in sorted(merged)]
                print(f"IBKR 24h {root}: {len(grouped[symbol])} bars total", flush=True)
                _persist()
        else:
            total_chunks = sum(
                len(ibkr_segment_chunks(window["seg_start"], window["seg_end"], chunk_days))
                for window in windows
            )
            resolved: dict[tuple[str, str], tuple] = {}
            defined_cache: dict[str, list] = {}
            for symbol in TRADE_SYMBOLS:
                root = SYMBOLS.get(symbol, "")
                merged = {
                    row["time"].isoformat(): row
                    for row in grouped[symbol]
                    if isinstance(row, dict) and "time" in row
                }
                print(
                    f"IBKR 24h spliced {root} {symbol} contracts={labels.get(root, '')} "
                    f"segments={len(windows)} chunks={total_chunks} "
                    f"useRTH=False barSize={IBKR_BAR_SIZE} rollover_days={int(rollover_days)}",
                    flush=True,
                )
                for window_index, window in enumerate(windows):
                    cache_key = (root, window["contract_month"])
                    if cache_key not in resolved:
                        resolved[cache_key] = _segment_contract(
                            ib, root, window, defined_cache
                        )
                    contract, fetched_label = resolved[cache_key]
                    local = _quarter_local_symbol(root, window["year"], window["month"])
                    if root in spliced_detail and window_index < len(
                        spliced_detail[root]
                    ):
                        spliced_detail[root][window_index]["fetched_local_symbol"] = (
                            fetched_label
                        )
                    if contract is None:
                        print(
                            f"IBKR 24h {root} {local}: no contract resolved; "
                            f"segment {window['seg_start'].isoformat()} -> "
                            f"{window['seg_end'].isoformat()} skipped",
                            flush=True,
                        )
                        continue
                    print(
                        f"IBKR 24h {root} {local} localSymbol={fetched_label} "
                        f"expiry={window['expiry'].isoformat()} "
                        f"segment {window['seg_start'].isoformat()} -> "
                        f"{window['seg_end'].isoformat()}",
                        flush=True,
                    )
                    for chunk_start, chunk_end in ibkr_segment_chunks(
                        window["seg_start"], window["seg_end"], chunk_days
                    ):
                        progress_key = (
                            f"{root}:{window['contract_month']}:"
                            f"{chunk_start.isoformat()}->{chunk_end.isoformat()}"
                        )
                        if progress_key in progress:
                            print(
                                f"IBKR 24h {root} {local} chunk "
                                f"{chunk_start.isoformat()} -> {chunk_end.isoformat()}: "
                                "already cached (resume skip)",
                                flush=True,
                            )
                            continue
                        rows = _fetch_chunk(
                            ib, contract, chunk_end, clip=(chunk_start, chunk_end)
                        )
                        for row in rows:
                            merged[row["time"].isoformat()] = row
                        if rows:
                            progress.add(progress_key)
                        else:
                            # Not recorded: a resumed run retries this chunk
                            # instead of skipping a hole forever.
                            print(
                                f"IBKR 24h {root} {local} chunk "
                                f"{chunk_start.isoformat()} -> {chunk_end.isoformat()}: "
                                "no bars after fallbacks (will retry on resume)",
                                flush=True,
                            )
                        grouped[symbol] = [merged[key] for key in sorted(merged)]
                        print(
                            f"IBKR 24h {root} {local} chunk "
                            f"{chunk_start.isoformat()} -> {chunk_end.isoformat()}: "
                            f"{len(rows)} bars (merged {len(merged)})",
                            flush=True,
                        )
                        _persist()
                        _ibkr_sleep(ib)
                    gap_key = (
                        f"{root}:{window['contract_month']}:gapfill:"
                        f"{window['seg_start'].isoformat()}->{window['seg_end'].isoformat()}"
                    )
                    if gap_key in progress:
                        print(
                            f"IBKR 24h {root} {local} gap-fill: already done (resume skip)",
                            flush=True,
                        )
                    else:
                        merged = _fill_ibkr_gaps(
                            ib,
                            contract,
                            merged,
                            root,
                            window["seg_start"],
                            window["seg_end"],
                        )
                        progress.add(gap_key)
                        grouped[symbol] = [merged[key] for key in sorted(merged)]
                        _persist()
                grouped[symbol] = [merged[key] for key in sorted(merged)]
                print(f"IBKR 24h {root}: {len(grouped[symbol])} bars total", flush=True)
                _persist()
    except SplicedContractMismatch:
        raise
    except Exception as exc:
        print(f"IBKR 24h fetch failed: {exc}", flush=True)
        if spliced:
            return grouped, labels
        return {symbol: [] for symbol in TRADE_SYMBOLS}, labels
    finally:
        if owned:
            _disconnect_quietly(ib)
    return grouped, labels


def _load_ibkr_network(days: int, cache_path: Path | None = None) -> dict[str, list]:
    """Fetch spliced 24h IBKR bars, persisting to the backtest bar cache.

    The fetcher saves after every chunk (see ``_fetch_ibkr_24h``); this
    final save refreshes ``fetched_at`` while preserving the recorded
    spliced-contract detail and fetch progress.
    """
    grouped, contracts = _fetch_ibkr_24h(days, cache_path=cache_path)
    if _usable(grouped):
        try:
            meta = _load_cache_meta(cache_path)
            extra = {
                key: meta[key]
                for key in ("spliced_contracts", "fetch_progress", "fetch_window")
                if key in meta
            }
            target = _save_backtest_cache(
                grouped, cache_path, contracts=contracts, extra_meta=extra or None
            )
            print(f"saved IBKR 24h bars to {target}", flush=True)
            print(format_cache_data_quality(grouped, meta), flush=True)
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
        "--sweep-core",
        action="store_true",
        help=(
            "Offline core diagnostic: unguarded baseline grid over bracket geometry "
            "(tight/medium/wide/symmetric, incl. trail 0) x stricter RSI thresholds "
            "(+0/+5/+8) x minimum 9-EMA stretch, top 15 by Profit Factor then Net PnL "
            "with at least 40 trades, protected guards re-run on the top 5. "
            "Uses in-memory settings copies only; settings.json is left untouched"
        ),
    )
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
            "Long fetches splice quarterly H/M/U/Z front-month contracts (rolling ~1 week "
            "before the third-Friday expiry) and save the cache after every chunk, resuming "
            "from recorded progress on a rerun. "
            "Equivalent to --source ibkr with BACKTEST_ALLOW_NETWORK=1 for this run"
        ),
    )
    parser.add_argument(
        "--validate-promoted",
        action="store_true",
        help=(
            "Validate the pinned promoted live configuration (Symmetric 30/70, 0.30%% SL/TP, "
            "trail off, Morning+Afternoon windows, ADX15<25, 2-strike + same-side cap 1, "
            "slope filter off, static TP2) over the loaded history: Full/IS/OOS plus monthly "
            "and quarterly breakdowns with PF, Max DD, and worst-day loss. "
            "In-memory settings copy only; settings.json is left untouched"
        ),
    )
    parser.add_argument(
        "--diagnose-promoted",
        action="store_true",
        help=(
            "Offline May-Dec 2026 diagnostic on the pinned promoted configuration: "
            "baseline TP1-then-stop leg-pattern census by quarter (Q2/Q3/Q4), Fix A "
            "(breakeven stop after TP1), Fix B grid (15m ATR%% volatility floor), and "
            "Fix A+B at the median floor. In-memory settings copies only"
        ),
    )
    parser.add_argument(
        "--validate-core",
        action="store_true",
        help=(
            "Offline validation of the top sweep cells: guard isolation (baseline vs "
            "blackout+2strike+cap1 with EMA slope off / 0.45 / 0.60 / live), static vs "
            "dynamic 50-EMA TP2, and first-half vs second-half walk-forward with worst-day "
            "and consecutive-losing-day stats. In-memory settings copies only"
        ),
    )
    parser.add_argument(
        "--sweep-regime",
        action="store_true",
        help=(
            "Offline regime diagnostic on the symmetric 30/70 and 25/75 candidate cells: "
            "15m ADX(14) chop gate (<20/25/30), session-VWAP band (1.5/2.0/2.5 sigma, "
            "directional), and RTH entry windows (full vs 08:50-11:30 vs "
            "08:50-11:30 & 13:30-14:45 CT), each armed alone on the unguarded baseline "
            "with Full/IS/OOS (2026-11-17 boundary) reporting. In-memory only"
        ),
    )
    parser.add_argument(
        "--sweep-regime-combo",
        action="store_true",
        help=(
            "Offline combo check on the symmetric 30/70 and 25/75 cells: standalone "
            "ADX15<20 and standalone Morning+Afternoon (08:50-11:30 & 13:30-14:45 CT), "
            "plus Morning+Afternoon paired with ADX15<20/25/30, each WITH and WITHOUT "
            "the safety guards (2-strike lockout + same-side cap 1), Full/IS/OOS"
        ),
    )
    parser.add_argument(
        "--sweep-regime-exits",
        action="store_true",
        help=(
            "Offline exit-structure comparison on the regime winner (Symmetric 30/70, "
            "0.30%% SL, Morning+Afternoon windows, ADX15<25, safety guards ON): "
            "all-out 0.30%%, 2-off + fixed runner +0.60%%/+0.90%%, 2-off + runner trail "
            "0.25%%/0.35%%; Full/IS/OOS Net PnL, PF, Max DD, worst day"
        ),
    )
    parser.add_argument(
        "--sweep-trend",
        action="store_true",
        help=(
            "Offline trend-candidate walk-forward on the May-Dec 2026 slice: MR baseline "
            "(promoted + ATR15%% >= 0.15%%) vs T1 ORB 15m/30m, T2 EMA pullback, T3 Donchian, "
            "T4 VWAP standalone, plus the combined MR + best-trend overlay. IS = May-Sep, "
            "OOS = Oct-Dec; gate is Net > 0 and PF > 1.25 in both halves. "
            "In-memory settings copies only; settings.json is left untouched"
        ),
    )
    parser.add_argument(
        "--sweep-portfolio",
        action="store_true",
        help=(
            "Offline T2/T3 tightening grid (trend ADX min 25/28/30/32 x Full RTH / "
            "08:50-14:45 / Morning+Afternoon) plus TRUE shared-capacity portfolios "
            "(MR + best T2, MR + best T3 in one loop: shared same-side cap 1, shared "
            "2-strike, shared 15%% drawdown shield) on the May-Dec 2026 slice. "
            "In-memory settings copies only; settings.json is left untouched"
        ),
    )
    parser.add_argument(
        "--symbol-breakdown",
        action="store_true",
        help=(
            "Read-only per-symbol report on the loaded cache under the CURRENT "
            "settings.json values: MES/MNQ/M2K trades, win rate, net PnL, profit "
            "factor, and max drawdown split across MR vs Donchian (T3 at "
            "TREND_ADX_MIN) from one shared-capacity replay. In-memory settings "
            "copy only; settings.json is left untouched (hash-verified in output)"
        ),
    )
    parser.add_argument(
        "--symbol-walkforward",
        action="store_true",
        help=(
            "Read-only chronological walk-forward by symbol under the CURRENT "
            "settings.json values: sessions split in half (first half IS, rest "
            "OOS), one shared replay per variant (full basket both legs, MNQ "
            "only both/MR-only/Donchian-only, MES only both, M2K only both) "
            "reporting IS/OOS/Full Net PnL, PF, and Full Max DD. In-memory "
            "settings copy only; settings.json is left untouched"
        ),
    )
    parser.add_argument(
        "--sweep-symbol-params",
        action="store_true",
        help=(
            "Read-only per-symbol parameter sweep for MES and M2K independently "
            "(mode both, protected guards incl. daily-loss cap and 2-strike): "
            "MR bracket stop/TP2 x MIN_ATR15_PCT floor x TREND_ADX_MIN grid, "
            "IS/OOS walk-forward halves, top 5 passing sets per symbol ranked "
            "by OOS PF (gates IS PF and OOS PF with a minimum trades per half). "
            "In-memory settings copies only; settings.json is left untouched"
        ),
    )
    parser.add_argument(
        "--test-confluence",
        action="store_true",
        help=(
            "Read-only MNQ cross-index confluence test under the CURRENT settings.json "
            "values (in-memory copy pinned to ACTIVE_SYMBOLS=[MNQ], mode both; MES/M2K "
            "alignment on the signal bar is confirmation only, MR legs only): "
            "A baseline flat 3, B strict 3-index flat 3, C strict 2-of-3 flat 3, "
            "D boost to 4 (2/1/1) on 3-index, E boost to 6 (2/2/2) on 3-index; "
            "Variant A 1/2/3-index breakdown plus IS/OOS/Full Net, PF, trades, "
            "Max DD, worst day. In-memory settings copy only; settings.json untouched"
        ),
    )
    parser.add_argument(
        "--session-hours-check",
        action="store_true",
        help=(
            "Read-only MNQ combined entry-hour check under the CURRENT settings.json values "
            "(in-memory copy pinned to ACTIVE_SYMBOLS=[MNQ], mode both, "
            "MR_REQUIRE_3INDEX_CONFLUENCE=true): Check A = exact combined both-legs replay on the "
            "live NY windows 08:50-11:30 & 13:30-14:45 CT; Check B = same replay on S2 "
            "(+02:00-05:00 CT London open) and S3 (full 24h Globex excl. 16:00-17:00 CT halt), "
            "IS/OOS/Full Net PnL, PF, trades, Max DD combined and split MR vs Donchian. "
            "Settings.json untouched (hash-verified in output)"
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
    parser.add_argument(
        "--data-quality",
        action="store_true",
        help=(
            "Offline: print flat-bar (h == l) share per symbol/month for the "
            "backtest bar cache (flag >5%%) plus any substituted-segment "
            "mismatches, then exit (1 when anything is flagged)"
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
    if args.data_quality:
        dq_path = Path(args.bars_cache) if args.bars_cache else BACKTEST_BARS_CACHE_PATH
        dq_grouped = _load_backtest_cache(dq_path)
        dq_meta = _load_cache_meta(dq_path)
        print(format_cache_data_quality(dq_grouped, dq_meta), flush=True)
        flagged = any(row["flagged"] for row in cache_data_quality(dq_grouped))
        return 1 if flagged or spliced_contract_mismatches(dq_meta) else 0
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
        if args.diagnose_promoted:
            return 1
        if args.validate_promoted:
            return 1
        if args.validate_core:
            return 1
        if args.sweep_regime:
            return 1
        if args.sweep_regime_combo:
            return 1
        if args.sweep_regime_exits:
            return 1
        if args.sweep_trend:
            return 1
        if args.sweep_portfolio:
            return 1
        if args.symbol_breakdown:
            return 1
        if args.symbol_walkforward:
            return 1
        if args.sweep_symbol_params:
            return 1
        if args.test_confluence:
            return 1
        if args.session_hours_check:
            return 1
        if args.sweep_core:
            print(format_sweep_core([], meta, total_combos=len(SWEEP_BRACKETS) * len(SWEEP_RSI_DELTAS) * len(SWEEP_MIN_STRETCHES), eligible_combos=0))
            return 1
        print(format_comparison(
            RunResult("Baseline (old)", [], 0, 0, 0, 0, 0, {token: 0 for token in GUARD_TOKENS}, 0),
            RunResult("Protected (new)", [], 0, 0, 0, 0, 0, {token: 0 for token in GUARD_TOKENS}, 0),
            meta,
        ))
        return 1

    if args.diagnose_promoted:
        import hashlib

        settings_path = ROOT / "settings.json"

        def _settings_hash() -> str:
            try:
                return hashlib.sha256(settings_path.read_bytes()).hexdigest()
            except OSError:
                return ""

        promoted = promoted_settings(settings)
        hash_before = _settings_hash()
        steps_by_delta = build_sweep_steps(frames, promoted, deltas=(0.0,))
        all_steps = steps_by_delta.get(0.0) or []
        diag_steps = [
            step
            for step in all_steps
            if step.time.astimezone(CT).date() >= DIAG_START
        ]
        print(
            f"replay minutes: {len(diag_steps)} (May-Dec slice of {len(all_steps)})",
            flush=True,
        )
        diag_rows, diag_info = run_promoted_diagnostic(
            diag_steps,
            settings,
            commission=args.commission,
            slippage_ticks=args.slippage_ticks,
        )
        meta["settings_sha256_before"] = hash_before
        meta["settings_sha256_after"] = _settings_hash()
        cache_meta = _load_cache_meta(
            Path(args.bars_cache) if args.bars_cache else BACKTEST_BARS_CACHE_PATH
        )
        if cache_meta.get("spliced_contracts"):
            meta["spliced_contracts"] = cache_meta["spliced_contracts"]
        elif cache_meta.get("contracts"):
            meta["spliced_contracts"] = {
                root: [{"local_symbol": label}]
                for root, label in (cache_meta.get("contracts") or {}).items()
            }
        print()
        print(format_promoted_diagnostic(diag_rows, diag_info, meta))
        return 0

    if args.validate_promoted:
        import hashlib

        settings_path = ROOT / "settings.json"

        def _settings_hash() -> str:
            try:
                return hashlib.sha256(settings_path.read_bytes()).hexdigest()
            except OSError:
                return ""

        promoted = promoted_settings(settings)
        hash_before = _settings_hash()
        steps_by_delta = build_sweep_steps(frames, promoted, deltas=(0.0,))
        promoted_steps = steps_by_delta.get(0.0) or []
        print(f"replay minutes: {len(promoted_steps)}", flush=True)
        promoted_result, promoted_info = run_promoted_validation(
            promoted_steps,
            settings,
            commission=args.commission,
            slippage_ticks=args.slippage_ticks,
        )
        meta["settings_sha256_before"] = hash_before
        meta["settings_sha256_after"] = _settings_hash()
        cache_meta = _load_cache_meta(
            Path(args.bars_cache) if args.bars_cache else BACKTEST_BARS_CACHE_PATH
        )
        if cache_meta.get("spliced_contracts"):
            meta["spliced_contracts"] = cache_meta["spliced_contracts"]
        elif cache_meta.get("contracts"):
            meta["spliced_contracts"] = {
                root: [{"local_symbol": label}]
                for root, label in (cache_meta.get("contracts") or {}).items()
            }
        print()
        print(format_promoted_validation(promoted_result, promoted_info, meta))
        return 0

    if args.symbol_breakdown:
        import hashlib

        settings_path = ROOT / "settings.json"

        def _settings_hash() -> str:
            try:
                return hashlib.sha256(settings_path.read_bytes()).hexdigest()
            except OSError:
                return ""

        hash_before = _settings_hash()
        breakdown, _result, bd_info = run_symbol_breakdown(
            frames,
            settings,
            commission=args.commission,
            slippage_ticks=args.slippage_ticks,
        )
        meta["settings_sha256_before"] = hash_before
        meta["settings_sha256_after"] = _settings_hash()
        cache_meta = _load_cache_meta(
            Path(args.bars_cache) if args.bars_cache else BACKTEST_BARS_CACHE_PATH
        )
        if cache_meta.get("spliced_contracts"):
            meta["spliced_contracts"] = cache_meta["spliced_contracts"]
        elif cache_meta.get("contracts"):
            meta["spliced_contracts"] = {
                root: [{"local_symbol": label}]
                for root, label in (cache_meta.get("contracts") or {}).items()
            }
        print()
        print(format_symbol_breakdown(breakdown, meta, bd_info))
        return 0

    if args.symbol_walkforward:
        import hashlib

        settings_path = ROOT / "settings.json"

        def _settings_hash() -> str:
            try:
                return hashlib.sha256(settings_path.read_bytes()).hexdigest()
            except OSError:
                return ""

        hash_before = _settings_hash()
        wf_rows, wf_info = run_symbol_walkforward(
            frames,
            settings,
            commission=args.commission,
            slippage_ticks=args.slippage_ticks,
        )
        meta["settings_sha256_before"] = hash_before
        meta["settings_sha256_after"] = _settings_hash()
        cache_meta = _load_cache_meta(
            Path(args.bars_cache) if args.bars_cache else BACKTEST_BARS_CACHE_PATH
        )
        if cache_meta.get("spliced_contracts"):
            meta["spliced_contracts"] = cache_meta["spliced_contracts"]
        elif cache_meta.get("contracts"):
            meta["spliced_contracts"] = {
                root: [{"local_symbol": label}]
                for root, label in (cache_meta.get("contracts") or {}).items()
            }
        print()
        print(format_symbol_walkforward(wf_rows, meta, wf_info))
        return 0

    if args.sweep_symbol_params:
        import hashlib

        settings_path = ROOT / "settings.json"

        def _settings_hash() -> str:
            try:
                return hashlib.sha256(settings_path.read_bytes()).hexdigest()
            except OSError:
                return ""

        hash_before = _settings_hash()
        sweep_results, sweep_info = run_symbol_param_sweep(
            frames,
            settings,
            commission=args.commission,
            slippage_ticks=args.slippage_ticks,
        )
        meta["settings_sha256_before"] = hash_before
        meta["settings_sha256_after"] = _settings_hash()
        cache_meta = _load_cache_meta(
            Path(args.bars_cache) if args.bars_cache else BACKTEST_BARS_CACHE_PATH
        )
        if cache_meta.get("spliced_contracts"):
            meta["spliced_contracts"] = cache_meta["spliced_contracts"]
        elif cache_meta.get("contracts"):
            meta["spliced_contracts"] = {
                root: [{"local_symbol": label}]
                for root, label in (cache_meta.get("contracts") or {}).items()
            }
        print()
        print(format_symbol_param_sweep(sweep_results, meta, sweep_info))
        return 0

    if args.test_confluence:
        import hashlib

        settings_path = ROOT / "settings.json"

        def _settings_hash() -> str:
            try:
                return hashlib.sha256(settings_path.read_bytes()).hexdigest()
            except OSError:
                return ""

        hash_before = _settings_hash()
        conf_rows, conf_info = run_test_confluence(
            frames,
            settings,
            commission=args.commission,
            slippage_ticks=args.slippage_ticks,
        )
        meta["settings_sha256_before"] = hash_before
        meta["settings_sha256_after"] = _settings_hash()
        cache_meta = _load_cache_meta(
            Path(args.bars_cache) if args.bars_cache else BACKTEST_BARS_CACHE_PATH
        )
        if cache_meta.get("spliced_contracts"):
            meta["spliced_contracts"] = cache_meta["spliced_contracts"]
        elif cache_meta.get("contracts"):
            meta["spliced_contracts"] = {
                root: [{"local_symbol": label}]
                for root, label in (cache_meta.get("contracts") or {}).items()
            }
        print()
        print(format_test_confluence(conf_rows, conf_info, meta))
        return 0

    if args.session_hours_check:
        import hashlib

        settings_path = ROOT / "settings.json"

        def _settings_hash() -> str:
            try:
                return hashlib.sha256(settings_path.read_bytes()).hexdigest()
            except OSError:
                return ""

        hash_before = _settings_hash()
        sess_rows, sess_info = run_session_hours_check(
            frames,
            settings,
            commission=args.commission,
            slippage_ticks=args.slippage_ticks,
        )
        meta["settings_sha256_before"] = hash_before
        meta["settings_sha256_after"] = _settings_hash()
        cache_meta = _load_cache_meta(
            Path(args.bars_cache) if args.bars_cache else BACKTEST_BARS_CACHE_PATH
        )
        if cache_meta.get("spliced_contracts"):
            meta["spliced_contracts"] = cache_meta["spliced_contracts"]
        elif cache_meta.get("contracts"):
            meta["spliced_contracts"] = {
                root: [{"local_symbol": label}]
                for root, label in (cache_meta.get("contracts") or {}).items()
            }
        print()
        print(format_session_hours_check(sess_rows, sess_info, meta))
        return 0

    if args.sweep_portfolio:
        import hashlib

        settings_path = ROOT / "settings.json"

        def _settings_hash() -> str:
            try:
                return hashlib.sha256(settings_path.read_bytes()).hexdigest()
            except OSError:
                return ""

        hash_before = _settings_hash()
        port_rows, port_info = run_trend_portfolio_sweep(
            frames,
            settings,
            commission=args.commission,
            slippage_ticks=args.slippage_ticks,
        )
        meta["settings_sha256_before"] = hash_before
        meta["settings_sha256_after"] = _settings_hash()
        cache_meta = _load_cache_meta(
            Path(args.bars_cache) if args.bars_cache else BACKTEST_BARS_CACHE_PATH
        )
        if cache_meta.get("spliced_contracts"):
            meta["spliced_contracts"] = cache_meta["spliced_contracts"]
        elif cache_meta.get("contracts"):
            meta["spliced_contracts"] = {
                root: [{"local_symbol": label}]
                for root, label in (cache_meta.get("contracts") or {}).items()
            }
        print()
        print(format_trend_portfolio(port_rows, port_info, meta))
        return 0

    if args.sweep_trend:
        import hashlib

        settings_path = ROOT / "settings.json"

        def _settings_hash() -> str:
            try:
                return hashlib.sha256(settings_path.read_bytes()).hexdigest()
            except OSError:
                return ""

        hash_before = _settings_hash()
        trend_rows, trend_info = run_trend_sweep(
            frames,
            settings,
            commission=args.commission,
            slippage_ticks=args.slippage_ticks,
        )
        meta["settings_sha256_before"] = hash_before
        meta["settings_sha256_after"] = _settings_hash()
        cache_meta = _load_cache_meta(
            Path(args.bars_cache) if args.bars_cache else BACKTEST_BARS_CACHE_PATH
        )
        if cache_meta.get("spliced_contracts"):
            meta["spliced_contracts"] = cache_meta["spliced_contracts"]
        elif cache_meta.get("contracts"):
            meta["spliced_contracts"] = {
                root: [{"local_symbol": label}]
                for root, label in (cache_meta.get("contracts") or {}).items()
            }
        print()
        print(format_trend_sweep(trend_rows, trend_info, meta))
        return 0

    if args.sweep_regime_exits:
        steps_by_delta = build_sweep_steps(frames, settings, deltas=(0.0,))
        exit_steps = steps_by_delta.get(0.0) or []
        print(f"replay minutes: {len(exit_steps)}", flush=True)
        exit_rows, exit_info = run_exit_structures(
            exit_steps,
            settings,
            commission=args.commission,
            slippage_ticks=args.slippage_ticks,
        )
        print()
        print(format_exit_structures(exit_rows, meta, exit_info))
        return 0

    if args.sweep_regime_combo:
        combo_deltas = sorted({float(cell[2]) for cell in REGIME_CELLS})
        steps_by_delta = build_sweep_steps(frames, settings, deltas=combo_deltas)
        first_steps = next(iter(steps_by_delta.values()), [])
        print(f"replay minutes: {len(first_steps)}", flush=True)
        combo_rows, combo_info = run_regime_combo(
            steps_by_delta,
            settings,
            commission=args.commission,
            slippage_ticks=args.slippage_ticks,
        )
        print()
        print(format_regime_combo(combo_rows, meta, combo_info))
        return 0

    if args.sweep_regime:
        regime_deltas = sorted({float(cell[2]) for cell in REGIME_CELLS})
        steps_by_delta = build_sweep_steps(frames, settings, deltas=regime_deltas)
        first_steps = next(iter(steps_by_delta.values()), [])
        print(f"replay minutes: {len(first_steps)}", flush=True)
        regime_rows, regime_info = run_regime_sweep(
            steps_by_delta,
            settings,
            commission=args.commission,
            slippage_ticks=args.slippage_ticks,
        )
        print()
        print(format_regime_sweep(regime_rows, meta, regime_info))
        return 0

    if args.validate_core:
        steps_by_delta = build_sweep_steps(frames, settings)
        first_steps = next(iter(steps_by_delta.values()), [])
        print(f"replay minutes: {len(first_steps)}", flush=True)
        full_rows, wf_rows, info = run_validation(
            steps_by_delta,
            settings,
            commission=args.commission,
            slippage_ticks=args.slippage_ticks,
        )
        print()
        print(format_validation(full_rows, wf_rows, meta, info))
        return 0

    if args.sweep_core:
        steps_by_delta = build_sweep_steps(frames, settings)
        first_steps = next(iter(steps_by_delta.values()), [])
        print(f"replay minutes: {len(first_steps)}", flush=True)
        entries, summary = run_sweep_core(
            steps_by_delta,
            settings,
            commission=args.commission,
            slippage_ticks=args.slippage_ticks,
        )
        print()
        print(
            format_sweep_core(
                entries,
                meta,
                total_combos=summary["total"],
                eligible_combos=summary["eligible"],
            )
        )
        return 0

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
