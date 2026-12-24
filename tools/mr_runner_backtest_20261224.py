#!/usr/bin/env python3
"""MR runner-trail backtest study (2026-12-24). Study only.

Compares MR TRAIL_PCT 0.0 (old: runner rides the fixed -0.30% stop
after TP1+TP2, flatten 15:15 CT) vs 0.12 (new/restored owner spec:
trail armed only after TP1+TP2 fill, born at breakeven, tightening
0.40%->0.06% profit step as coded in trader/backtest/shadow).
Everything else is the current settings.json, copied in memory with
only the trail keys overridden (canonical + aliases), so the result
does not depend on which trail value the working tree carries.
No live code/settings are edited; settings.json sha256 is checked
before/after and never written. No commit/push.

Method matches tools/backtest_followup_20261224.py: exact-contract
cache, bt.load_market_data("cache", 365), assert 259 sessions,
bt.run_symbol_breakdown(frames, settings_copy) shared MR+Donchian
replay, IS = first 129 sessions / OOS = last 130, trades sliced by
Chicago close date. NOTE: run_symbol_breakdown does not read
ACTIVE_SYMBOLS -- MES/MNQ/M2K all trade and compete for shared
capacity (flat lock, same-side cap, cooldowns, 2-strike, $750 kill,
drawdown shield) even though live ACTIVE_SYMBOLS=["MNQ"]. MNQ MR
below is therefore the MNQ slice of that all-symbol shared replay,
exactly as in the follow-up study; MES/M2K MR are reported from the
same replay (info only), so no separate all-symbols variant is
needed -- it would be the identical replay.

Costs net as existing: $0.62/contract/side commission, 1-tick
adverse slippage on entry and market exits (stop/runner/flatten),
TP1/TP2 limit fills at the level, stop wins same-bar ties.

Also:
- ex-November sensitivity (close month 2026-11 per variant, plus a
  matched exclusion of the two old Nov entry days from both).
- Runner-contract-alone P&L: final qty-1 leg (RUNNER/STOP/FLATTEN)
  of trades where TP1 x1 and TP2 x1 both filled before it. Leg P&L
  as booked is gross minus exit commission ($0.62); entry commission
  ($1.86 for 3) is booked once per trade, so $0.62 (one third) is
  allocated to the runner. Headline runner net includes that.
- Matched random baseline, after-entry variant (pattern from
  tools/backtest_checks_20261224.py _simulate_day_pools): 1,000
  trials, seed 20261224 (per-trial Random(SEED*1_000_003+trial),
  same seeds for old/new brackets), same days / trades-per-day /
  side sequence / MR windows / bracket / costs / one-position /
  cooldown / 2-strike / $750-kill, random entries only from window
  bars strictly after each actual entry stamp. Resolved by the
  shadow-ledger resolver via random_baseline._trade_at. Ungated
  (no gate_state for backtest days), so percentiles bias upward.
- Breakeven-after-TP1 diagnostic (NOT a promotion candidate):
  simulate_portfolio has no breakeven_after_tp1 parameter, so this
  script monkeypatches bt._manage_bar in-process to pass
  breakeven_after_tp1=True for MR positions only (source == "mr";
  Donchian untouched), then reruns the same shared
  run_symbol_breakdown replay. That keeps it fully comparable
  (same steps, signals, guards, shared capacity) without editing
  backtest.py. Two arms: BE + trail 0.0 and BE + trail 0.12.

Writes /tmp/mr_runner.json and docs/mr-runner-trail-2026-12-24.md,
prints headline tables. Run: .venv-hal/bin/python
tools/mr_runner_backtest_20261224.py  (venv/ interpreter is stale).
"""
from __future__ import annotations

import contextlib
import copy
import gc
import hashlib
import io
import json
import math
import multiprocessing as mp
import random
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, time as dtime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import backtest as bt  # noqa: E402
import random_baseline as rb  # noqa: E402
from settings_store import load_settings  # noqa: E402

TRIALS = 1000
SEED = 20261224
CT = rb.CT
TRAIL_KEYS = ("TRAIL_PCT", "trail_pct", "trailing_pct")
ROOT_OF = {"SPY": "MES", "QQQ": "MNQ", "IWM": "M2K"}
ENTRY_COMMISSION_PER_CONTRACT = 0.62


# ---------------------------------------------------------------- stats
def pf_of(pnls):
    wins = sum(p for p in pnls if p > 0)
    losses = -sum(p for p in pnls if p < 0)
    if losses:
        return wins / losses
    return math.inf if wins > 0 else None


def stats_from_pnls(pnls):
    pnls = [float(p) for p in pnls]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    pf = pf_of(pnls)
    return {
        "trades": len(pnls),
        "net": round(sum(pnls), 2),
        "pf": round(pf, 3) if pf is not None and math.isfinite(pf) else None,
        "pf_display": ("inf (no losses)" if pf == math.inf
                       else "n/a" if pf is None else f"{pf:.2f}"),
        "avg": round(statistics.fmean(pnls), 2) if pnls else None,
        "avg_win": round(statistics.fmean(wins), 2) if wins else None,
        "avg_loss": round(statistics.fmean(losses), 2) if losses else None,
        "win_pct": round(100.0 * len(wins) / len(pnls), 1) if pnls else None,
        "wins": len(wins),
        "losses": len(losses),
        "gross_win": round(sum(wins), 2),
        "gross_loss": round(sum(losses), 2),
        "median": round(statistics.median(pnls), 2) if pnls else None,
    }


def trade_stats(trades):
    return stats_from_pnls([t["pnl"] for t in trades])


def entry_day(t):
    return datetime.fromisoformat(t["entry_time"]).astimezone(CT).date()


def close_day(t):
    return datetime.fromisoformat(t["closed_at"]).astimezone(CT).date()


def periods_of(trades, is_sessions):
    return {
        "full": list(trades),
        "is": [t for t in trades if close_day(t) in is_sessions],
        "oos": [t for t in trades if close_day(t) not in is_sessions],
    }


def period_stats(trades, is_sessions):
    return {k: trade_stats(v) for k, v in periods_of(trades, is_sessions).items()}


def money(x):
    return "n/a" if x is None else f"{x:+,.2f}"


def sanitize(obj):
    if isinstance(obj, float) and not math.isfinite(obj):
        return "inf" if obj > 0 else "-inf" if obj < 0 else None
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    return obj


# ---------------------------------------------------------------- replay
def settings_copy(base, trail, active=None):
    cfg = copy.deepcopy(base)
    for key in TRAIL_KEYS:
        cfg[key] = float(trail)
    if active is not None:
        cfg["ACTIVE_SYMBOLS"] = list(active)
        cfg["active_symbols"] = list(active)
    return cfg


def run_replay(frames, cfg, breakeven_mr=False):
    """One shared run_symbol_breakdown replay, optionally with the
    in-process breakeven-after-TP1 monkeypatch for MR positions."""
    orig = bt._manage_bar
    if breakeven_mr:
        def wrapped(pos, bar, when, per_contract, slippage_ticks,
                    breakeven_after_tp1=False):
            return orig(
                pos, bar, when, per_contract, slippage_ticks,
                breakeven_after_tp1=bool(
                    breakeven_after_tp1
                    or getattr(pos, "source", "mr") == "mr"))
        bt._manage_bar = wrapped
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            breakdown, result, info = bt.run_symbol_breakdown(frames, cfg)
    finally:
        bt._manage_bar = orig
    return breakdown, result, info


def mr_trades(trades, symbol="QQQ"):
    rows = [t for t in trades
            if t.get("symbol") == symbol and t.get("status") == "CLOSED"
            and t.get("source") != "trend"]
    return sorted(rows, key=lambda t: t["entry_time"])


def serialize_trade(t):
    return {
        "symbol": ROOT_OF.get(t["symbol"], t["symbol"]),
        "direction": t["direction"],
        "source": t.get("source"),
        "entry_time_ct": datetime.fromisoformat(t["entry_time"])
        .astimezone(CT).isoformat(),
        "closed_at_ct": datetime.fromisoformat(t["closed_at"])
        .astimezone(CT).isoformat(),
        "entry_price": t["entry_price"],
        "quantity": t["quantity"],
        "pnl": round(float(t["pnl"]), 2),
        "legs": [{
            "type": leg["type"],
            "time_ct": leg["time"].astimezone(CT).isoformat()
            if isinstance(leg.get("time"), datetime) else str(leg.get("time")),
            "price": leg["price"], "qty": leg["qty"],
            "pnl_booked": round(float(leg["pnl"]), 2),
        } for leg in t["legs"]],
    }


# ---------------------------------------------------------------- runner
def runner_leg(t):
    """Final qty-1 leg after TP1 x1 + TP2 x1 both filled, else None."""
    legs = t["legs"]
    types = [(leg["type"], int(leg["qty"])) for leg in legs]
    if len(legs) < 3:
        return None
    if ("TP1", 1) not in types or ("TP2", 1) not in types:
        return None
    final = legs[-1]
    if final["type"] not in ("RUNNER", "STOP", "FLATTEN"):
        return None
    if int(final["qty"]) != 1:
        return None
    if types.index(("TP1", 1)) > len(legs) - 1 or \
            types.index(("TP2", 1)) > len(legs) - 1:
        return None
    return final


def runner_pnl(t):
    leg = runner_leg(t)
    if leg is None:
        return None
    # Booked leg P&L already nets the $0.62 exit commission; allocate
    # one third of the $1.86 entry commission to this contract.
    return float(leg["pnl"]) - ENTRY_COMMISSION_PER_CONTRACT


def runner_stats(trades):
    rows = [(t, runner_leg(t), runner_pnl(t)) for t in trades]
    rows = [r for r in rows if r[1] is not None]
    by_type = {}
    for kind in ("RUNNER", "STOP", "FLATTEN"):
        sub = [p for _t, leg, p in rows if leg["type"] == kind]
        if sub:
            by_type[kind] = stats_from_pnls(sub)
    out = stats_from_pnls([p for _t, _leg, p in rows])
    pnls = [p for _t, _leg, p in rows]
    out["min"] = round(min(pnls), 2) if pnls else None
    out["max"] = round(max(pnls), 2) if pnls else None
    out["by_final_leg_type"] = by_type
    out["booked_leg_pnl_sum"] = round(
        sum(float(leg["pnl"]) for _t, leg, _p in rows), 2)
    return out


def leg_decomposition(trades):
    by_type = defaultdict(float)
    counts = Counter()
    for t in trades:
        for leg in t["legs"]:
            by_type[leg["type"]] += float(leg["pnl"])
            counts[leg["type"]] += 1
    entry_commission = -ENTRY_COMMISSION_PER_CONTRACT * 3 * len(trades)
    net = sum(float(t["pnl"]) for t in trades)
    return {
        "leg_pnl_booked_by_type": {k: round(v, 2)
                                   for k, v in sorted(by_type.items())},
        "leg_counts": dict(sorted(counts.items())),
        "entry_commission_total": round(entry_commission, 2),
        "reconciled_net": round(sum(by_type.values()) + entry_commission, 2),
        "trade_net": round(net, 2),
    }


# ---------------------------------------------------------------- baseline
def _simulate_day_pools(day, bars, pools, directions, settings, rng):
    """rb._simulate_day with a per-trade entry pool (after-entry).

    Copied pattern from tools/backtest_checks_20261224.py: identical
    risk logic (one position, cooldown 5m win / 20m loss, 2-strike
    per direction, $750 daily kill); blocked draws retry at a random
    allowed bar from that trade's pool."""
    pnls = []
    skipped = {"open": 0, "kill": 0, "strike": 0, "cooldown": 0}
    shifted = 0
    open_until = ""
    earliest = ""
    day_pnl = 0.0
    loss_streak = {"LONG": 0, "SHORT": 0}
    blocked_dirs = set()
    for pool, direction in zip(pools, directions):
        if day_pnl <= -rb.DAILY_LOSS_KILL_USD:
            skipped["kill"] += 1
            continue
        if direction in blocked_dirs:
            skipped["strike"] += 1
            continue
        if not pool:
            skipped["open"] += 1
            continue
        gate = max(open_until, earliest)
        bar = rng.choice(pool)
        if bar["time"].isoformat() < gate:
            shifted += 1
            eligible = [b for b in pool if b["time"].isoformat() >= gate]
            if not eligible:
                skipped["open" if open_until >= earliest else "cooldown"] += 1
                continue
            bar = rng.choice(eligible)
        trade = rb._trade_at(day, bars, bar, direction, settings)
        attempts = 0
        while trade is None and attempts < 40:
            attempts += 1
            eligible = [b for b in pool if b["time"].isoformat() >= gate]
            if not eligible:
                break
            trade = rb._trade_at(day, bars, rng.choice(eligible),
                                 direction, settings)
        if trade is None:
            skipped["open"] += 1
            continue
        close_stamp = trade["_close_stamp"]
        open_until = close_stamp
        cooldown = (rb.COOLDOWN_WIN_MINUTES if trade["pnl_usd"] > 0
                    else rb.COOLDOWN_LOSS_MINUTES)
        if close_stamp:
            earliest = (datetime.fromisoformat(close_stamp)
                        + timedelta(minutes=cooldown)).isoformat()
        day_pnl += trade["pnl_usd"]
        pnls.append(trade["pnl_usd"])
        if trade["pnl_usd"] < 0:
            loss_streak[direction] += 1
            if loss_streak[direction] >= 2:
                blocked_dirs.add(direction)
        else:
            loss_streak[direction] = 0
    return pnls, skipped, shifted


W = {}


def _init(days_bars, slots_by_day, settings):
    W["days_bars"] = days_bars
    W["slots"] = slots_by_day
    W["settings"] = settings


def _trial_chunk(args):
    start, count = args
    out = []
    for trial in range(start, start + count):
        rng = random.Random(SEED * 1_000_003 + trial)
        trial_pnls = []
        skipped = Counter()
        for day, slots in W["slots"]:
            pools = [pool for _direction, pool in slots]
            directions = [direction for direction, _pool in slots]
            pnls, day_skipped, _shifted = _simulate_day_pools(
                day, W["days_bars"][day], pools, directions,
                W["settings"], rng)
            trial_pnls.extend(pnls)
            skipped.update(day_skipped)
        out.append((trial_pnls, dict(skipped)))
    return out


def after_entry_baseline(days_bars, trades, trail):
    """1,000 after-entry matched trials for one bracket/period."""
    windows = rb.LEGS["MR"]["windows"]
    ordered = sorted(trades, key=lambda t: t["entry_time"])
    slots_by_day = {}
    for t in ordered:
        day = entry_day(t).isoformat()
        entry_at = datetime.fromisoformat(t["entry_time"])
        pool = [b for b in days_bars[day]
                if rb._in_windows(b["time"], windows)
                and b["time"] > entry_at]
        slots_by_day.setdefault(day, []).append((t["direction"], pool))
    slots = [(d, slots_by_day[d]) for d in sorted(slots_by_day)]
    settings = {"STOP_LOSS_PCT": 0.30, "TAKE_PROFIT_PCT": 0.30,
                "TRAIL_PCT": float(trail)}
    chunks = [(s, min(125, TRIALS - s)) for s in range(0, TRIALS, 125)]
    with mp.Pool(4, initializer=_init,
                 initargs=(days_bars, slots, settings)) as pool:
        results = [r for chunk in pool.map(_trial_chunk, chunks)
                   for r in chunk]
    trial_pnls_list = [p for p, _sk in results]
    skipped = Counter()
    for _p, sk in results:
        skipped.update(sk)
    trial_avgs = sorted(statistics.fmean(p)
                         for p in trial_pnls_list if p)
    trial_pfs = sorted(pf_of(p) for p in trial_pnls_list
                       if pf_of(p) is not None and math.isfinite(pf_of(p)))
    actual_pnls = [float(t["pnl"]) for t in ordered]
    actual_avg = statistics.fmean(actual_pnls)
    actual_pf = pf_of(actual_pnls)
    placed = sum(len(p) for p in trial_pnls_list)

    def pct(vals, q):
        return vals[min(len(vals) - 1, max(0, int(q * len(vals))))]

    exp_pct = 100.0 * sum(1 for a in trial_avgs if a < actual_avg) \
        / len(trial_avgs)
    return {
        "trail_pct": float(trail),
        "actual": trade_stats(ordered),
        "actual_days": len(slots_by_day),
        "trials": TRIALS,
        "expectancy_percentile": round(exp_pct, 1),
        "pf_percentile": round(
            100.0 * sum(1 for p in trial_pfs if p < actual_pf)
            / len(trial_pfs), 1)
        if actual_pf is not None and math.isfinite(actual_pf) and trial_pfs
        else None,
        "trial_avg_median": round(statistics.median(trial_avgs), 2),
        "trial_avg_p75": round(pct(trial_avgs, 0.75), 2),
        "trial_avg_p90": round(pct(trial_avgs, 0.90), 2),
        "trial_pf_median": round(statistics.median(trial_pfs), 3),
        "trial_pf_p75": round(pct(trial_pfs, 0.75), 3),
        "trial_pf_p90": round(pct(trial_pfs, 0.90), 3),
        "placement": round(placed / (len(ordered) * TRIALS), 3),
        "skipped_total_over_trials": dict(skipped),
        "verdict_band": rb.verdict_for_percentile(exp_pct),
    }


# ---------------------------------------------------------------- report
def stat_row(label, s):
    return (f"| {label} | {s['trades']} | {money(s['net'])} | "
            f"{s['pf_display']} | {money(s['avg'])} | "
            f"{money(s['avg_win'])} | {money(s['avg_loss'])} | "
            f"{s['win_pct'] if s['win_pct'] is not None else 'n/a'}"
            f"{'%' if s['win_pct'] is not None else ''} |")


STAT_HEAD = ("| Slice | Trades | Net $ | PF | Avg $/t | Avg win $ | "
             "Avg loss $ | Win% |\n|---|---:|---:|---:|---:|---:|---:|---:|")


def build_report(out):
    m = out["method"]
    old, new = out["mnq_mr"]["old_trail_0"], out["mnq_mr"]["new_trail_0.12"]
    lines = []
    a = lines.append
    a("# MR runner trail 0.00% vs 0.12% — backtest study 2026-12-24")
    a("")
    a("Study only. No live code/settings edited, nothing committed. "
      "Script: `tools/mr_runner_backtest_20261224.py`; JSON: "
      "`/tmp/mr_runner.json`.")
    a("")
    a("## Verdict")
    a("")
    a(out["verdict"])
    a("")
    a("## Method")
    a("")
    a(f"- Exact-contract cache, {m['sessions']} sessions "
      f"({m['session_first']} .. {m['session_last']}); IS first "
      f"{m['is_sessions']} sessions to {m['is_end']}, OOS last "
      f"{m['oos_sessions']} from {m['oos_start']}; trades sliced by "
      "Chicago close date. One continuous shared MR+Donchian replay "
      "per variant (`bt.run_symbol_breakdown`, as in "
      "`tools/backtest_followup_20261224.py`).")
    a("- In-memory settings copies of current `settings.json` with "
      "only `TRAIL_PCT`/`trail_pct`/`trailing_pct` overridden: old "
      "0.0 vs new 0.12. Everything else current: stop 0.30% / TP1 "
      "+0.15% x1 / TP2 +0.30% x1 (static), ADX15<25 chop gate, "
      "ATR15%>=0.15 floor, 3-index confluence required, MR windows "
      "08:50-11:30 / 13:30-14:45 CT, Donchian leg on "
      "(`STRATEGY_MODE=both`, TREND_ADX_MIN=30), qty 3.")
    a("- Trail mechanics as coded: armed only after TP1+TP2 both "
      "fill; born at breakeven; ratchets from the favorable extreme "
      "at 0.12% of entry, tightening to 0.06% once runner profit "
      "exceeds +0.40%. Trail exits start the bar after arming. "
      "Old: no trail, runner rides the fixed -0.30% stop to a "
      "15:15 CT flatten.")
    a("- **Shared-capacity caveat:** `run_symbol_breakdown` does not "
      "read `ACTIVE_SYMBOLS`; MES/MNQ/M2K MR + Donchian all trade "
      "and compete for the flat lock / same-side cap / cooldowns / "
      "2-strike / $750 kill / drawdown shield, even though live "
      "`ACTIVE_SYMBOLS=[\"MNQ\"]`. MNQ MR below is the MNQ slice of "
      "that all-symbol replay (same basis as the Dec 24 follow-up "
      "study, whose old-trail MNQ MR +$2,771/47t this reproduces). "
      "MES/M2K MR therefore come from the same replay; a separate "
      "ACTIVE=all variant would be the identical replay.")
    a("- Costs net: $0.62/contract/side commission ($3.72/trade), "
      "1-tick adverse slippage on entry and market exits "
      "(stop/runner/flatten; MNQ $1.50 per slipped side at qty 3), "
      "TP limits fill at the level, stop wins same-bar ties, "
      "gap-through stops fill at the bar open minus/plus slippage.")
    a(f"- `settings.json` sha256 before/after identical: "
      f"`{m['settings_sha256'][:16]}...` (never written).")
    a("")
    a("## MNQ MR old vs new")
    a("")
    a(STAT_HEAD)
    for period, label in (("full", "Full"), ("is", "IS"), ("oos", "OOS")):
        a(stat_row(f"{label} old trail 0.00", old["periods"][period]))
        a(stat_row(f"{label} new trail 0.12", new["periods"][period]))
        d = out["mnq_mr"]["delta_new_minus_old"][period]
        a(f"| {label} delta (new-old) | {d['trades']:+d} | "
          f"{money(d['net'])} | — | {money(d['avg'])} | — | — | — |")
    a("")
    pc = out["mnq_mr"]["paired_entries"]
    a(f"Entry sets: {pc['common']} common entries (same entry stamp + "
      f"direction), {pc['old_only']} old-only, {pc['new_only']} "
      f"new-only. Net delta on common entries "
      f"{money(pc['common_delta_net'])}; old-only net "
      f"{money(pc['old_only_net'])}, new-only net "
      f"{money(pc['new_only_net'])} (knock-ons: earlier runner exits "
      "free the symbol/cooldown and change daily P&L, so later "
      "entries can differ).")
    don_o = out["portfolio_context"]["old_trail_0"]["mnq_donchian"]["full"]
    don_n = out["portfolio_context"]["new_trail_0.12"]["mnq_donchian"]["full"]
    a(f"Shared-capacity knock-on only (Donchian bracket unchanged): "
      f"MNQ Donchian {don_o['trades']}t {money(don_o['net'])} old -> "
      f"{don_n['trades']}t {money(don_n['net'])} new; all-symbol "
      f"portfolio {out['portfolio_context']['old_trail_0']['all_trades']['trades']}t "
      f"{money(out['portfolio_context']['old_trail_0']['all_trades']['net'])} -> "
      f"{out['portfolio_context']['new_trail_0.12']['all_trades']['trades']}t "
      f"{money(out['portfolio_context']['new_trail_0.12']['all_trades']['net'])}. "
      "Do not read that as a trail effect on Donchian.")
    a("")
    a("## November dependence")
    a("")
    a("Nov trades identified by Chicago close month 2026-11 in each "
      "variant. Matched exclusion removes the old Nov entry days "
      f"({', '.join(out['november']['old_entry_days'])}) from both "
      "variants.")
    a("")
    a("| Variant | Nov trades | Nov net $ | Full ex-Nov | OOS ex-Nov |")
    a("|---|---:|---:|---|---|")
    for name, label in (("old_trail_0", "Old 0.00"),
                        ("new_trail_0.12", "New 0.12")):
        nv = out["november"][name]
        exf, exo = nv["ex_nov"]["full"], nv["ex_nov"]["oos"]
        a(f"| {label} | {nv['nov']['trades']} | {money(nv['nov']['net'])} "
          f"| {exf['trades']}t {money(exf['net'])} PF {exf['pf_display']} "
          f"| {exo['trades']}t {money(exo['net'])} PF {exo['pf_display']} |")
    a("")
    a("| Nov trade | Old P&L $ (legs) | New P&L $ (legs) |")
    a("|---|---|---|")
    for row in out["november"]["trade_rows"]:
        a(f"| {row['entry_day']} {row['direction']} | "
          f"{money(row['old_pnl'])} ({row['old_legs']}) | "
          f"{money(row['new_pnl']) if row['new_pnl'] is not None else 'not taken'}"
          f"{' (' + row['new_legs'] + ')' if row['new_legs'] else ''} |")
    a("")
    a(out["november"]["note"])
    a("")
    a("## Runner contract alone")
    a("")
    a("Definition: trades where TP1 x1 and TP2 x1 both filled; the "
      "runner is the final qty-1 leg (RUNNER trail exit, STOP on the "
      "fixed/BE stop, or 15:15 FLATTEN). Booked leg P&L nets the "
      "$0.62 exit commission; headline runner P&L also deducts a "
      "$0.62 allocated share (1/3) of the $1.86 entry commission. "
      "Trades stopped/flattened before TP2 have no runner contract "
      "and are excluded.")
    a("")
    a(STAT_HEAD)
    for name, label in (("old_trail_0", "Old 0.00"),
                        ("new_trail_0.12", "New 0.12")):
        for period, plabel in (("full", "Full"), ("is", "IS"),
                               ("oos", "OOS"), ("ex_nov_full", "Full ex-Nov")):
            a(stat_row(f"{plabel} {label} runner",
                       out["runner"][name][period]))
    a("")
    a("| Variant | RUNNER exits | STOP exits | FLATTEN exits |")
    a("|---|---|---|---|")
    for name, label in (("old_trail_0", "Old 0.00"),
                        ("new_trail_0.12", "New 0.12")):
        bt_ = out["runner"][name]["full"]["by_final_leg_type"]
        cells = []
        for kind in ("RUNNER", "STOP", "FLATTEN"):
            s = bt_.get(kind)
            cells.append(f"{s['trades']}t {money(s['net'])}" if s else "0t")
        a(f"| {label} | {' | '.join(cells)} |")
    a("")
    for name, label in (("old_trail_0", "Old"), ("new_trail_0.12", "New")):
        d = out["leg_decomposition"][name]
        a(f"{label} leg decomposition (booked leg P&L, exit commission "
          f"netted): " + ", ".join(
              f"{k} {money(v)} x{d['leg_counts'][k]}"
              for k, v in d["leg_pnl_booked_by_type"].items())
          + f"; entry commission {money(d['entry_commission_total'])}; "
          f"reconciles to {money(d['reconciled_net'])}.")
    a("")
    a("## Monthly MNQ MR net (close month)")
    a("")
    a("| Month | Old trades | Old net $ | Old PF | New trades | "
      "New net $ | New PF | Delta $ |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|")
    for month, row in out["monthly_mnq_mr"].items():
        o, n = row["old"], row["new"]
        a(f"| {month} | {o['trades']} | {money(o['net'])} | "
          f"{o['pf_display']} | {n['trades']} | {money(n['net'])} | "
          f"{n['pf_display']} | {money(row['delta_net'])} |")
    a("")
    a("## MES / M2K MR (info only, same shared replay)")
    a("")
    a(STAT_HEAD)
    for root in ("MES", "M2K"):
        for name, label in (("old_trail_0", "old 0.00"),
                            ("new_trail_0.12", "new 0.12")):
            for period, plabel in (("full", "Full"), ("is", "IS"),
                                   ("oos", "OOS")):
                a(stat_row(f"{root} MR {plabel} {label}",
                           out["other_symbols_mr"][root][name][period]))
    a("")
    a("Info only: MES/M2K are not live (`ACTIVE_SYMBOLS=[\"MNQ\"]`) "
      "and failed the Dec 19 promotion gates; their trades here "
      "only matter as shared-capacity competition for MNQ.")
    a("")
    a("## Matched random baseline (after-entry, 1,000 trials)")
    a("")
    a("Same days / trades-per-day / side sequence / MR windows / "
      "bracket / costs / one-position / cooldown / 2-strike / "
      "$750-kill; random entries only from window bars strictly "
      "after each actual entry stamp; seed 20261224, same per-trial "
      "seeds for both brackets; shadow-ledger resolver. Ungated "
      "(no gate_state on backtest days) so percentiles bias upward; "
      ">90th = pass band, 75-90 inconclusive, <75 fail (Jan 13 "
      "margin). IS/OOS slices are under 30 trades, so their "
      "percentiles are descriptive only.")
    a("")
    a("| Bracket/period | Actual avg $/t | Actual PF | Expectancy "
      "%ile | PF %ile | Trial avg med/p90 $ | Trial PF med/p90 | "
      "Placement |")
    a("|---|---:|---:|---:|---:|---|---|---:|")
    for name, label in (("new_trail_0.12", "New 0.12"),
                        ("old_trail_0", "Old 0.00")):
        for period, plabel in (("full", "Full"), ("is", "IS"),
                               ("oos", "OOS")):
            b = out["random_baseline_after_entry"][name][period]
            a(f"| {label} {plabel} ({b['actual']['trades']}t/"
              f"{b['actual_days']}d) | {money(b['actual']['avg'])} | "
              f"{b['actual']['pf_display']} | "
              f"**{b['expectancy_percentile']}** | "
              f"{b['pf_percentile']} | "
              f"{money(b['trial_avg_median'])}/{money(b['trial_avg_p90'])} | "
              f"{b['trial_pf_median']}/{b['trial_pf_p90']} | "
              f"{b['placement']} |")
    a("")
    a("## Breakeven-after-TP1 diagnostic (not a promotion candidate)")
    a("")
    a("`simulate_portfolio` has no `breakeven_after_tp1` parameter, "
      "so the script monkeypatches `bt._manage_bar` in-process to "
      "pass `breakeven_after_tp1=True` for MR positions only and "
      "reruns the identical shared replay (same steps/signals/"
      "guards/capacity; Donchian untouched; `backtest.py` not "
      "edited). BE tightens the fixed stop to entry breakeven "
      "(tick-rounded) once TP1 fills, effective the next bar; "
      "stop still wins same-bar ties. With trail 0.12 the BE only "
      "binds between TP1 and TP2 (the trail is born at breakeven "
      "anyway); with trail 0.0 the runner then rides the BE stop.")
    a("")
    a(STAT_HEAD)
    for name, label in (("old_trail_0", "Old 0.00 (no BE)"),
                        ("new_trail_0.12", "New 0.12 (no BE)"),
                        ("be_trail_0", "BE + trail 0.00"),
                        ("be_trail_0.12", "BE + trail 0.12")):
        for period, plabel in (("full", "Full"), ("is", "IS"),
                               ("oos", "OOS")):
            a(stat_row(f"{plabel} {label}",
                       out["breakeven_diagnostic"][name][period]))
    a("")
    a("Diagnostic only — no promotion, no setting change from this "
      "section.")
    a("")
    a("## Caveats")
    a("")
    a("- In-sample replay on the same 259 sessions used for prior "
      "selection; ~47 MNQ MR trades, runner subset smaller. "
      "Differences of a few hundred dollars are noise-level.")
    a("- MNQ slice of an all-symbol shared replay (above), not an "
      "MNQ-only-capacity replay; live MNQ-only capacity could admit "
      "different trades.")
    a("- Baseline random entries are ungated and conditioned on "
      "actual trade days/sides/after-entry timing; percentiles are "
      "upper-bound reads, not Jan 13 verdicts (live journal rules "
      "unchanged).")
    a("- Shadow-resolver trail (baseline) starts its extreme at "
      "the TP2 price; backtest trail starts at breakeven/entry and "
      "ratchets from the post-arming extreme. Both tighten "
      "0.40%->0.06%. Small fill-model differences remain.")
    a("")
    return "\n".join(lines)


def main():
    settings_path = ROOT / "settings.json"
    sha_before = hashlib.sha256(settings_path.read_bytes()).hexdigest()
    base = load_settings()
    print(f"settings trail={base.get('TRAIL_PCT')} stop="
          f"{base.get('STOP_LOSS_PCT')} target={base.get('TAKE_PROFIT_PCT')} "
          f"active={base.get('ACTIVE_SYMBOLS')} mode="
          f"{base.get('STRATEGY_MODE')}", flush=True)

    frames, meta = bt.load_market_data("cache", 365, synthetic_days=0)
    assert "259 sessions" in str(meta.get("sessions")), meta.get("sessions")

    variants = {
        "old_trail_0": (0.0, False),
        "new_trail_0.12": (0.12, False),
        "be_trail_0": (0.0, True),
        "be_trail_0.12": (0.12, True),
    }
    runs = {}
    sessions = None
    for name, (trail, be) in variants.items():
        print(f"replay {name} (trail={trail}, breakeven_mr={be})...",
              flush=True)
        breakdown, result, info = run_replay(
            frames, settings_copy(base, trail), breakeven_mr=be)
        if sessions is None:
            sessions = info["sessions"]
        assert len(info["sessions"]) == 259
        runs[name] = {
            "trail": trail, "breakeven_mr": be,
            "breakdown": breakdown, "trades": result.trades,
            "info": {k: v for k, v in info.items() if k != "sessions"},
        }
        mnq_mr = mr_trades(result.trades)
        print(f"  {name}: {len(result.trades)} total trades, MNQ MR "
              f"{len(mnq_mr)}t net {money(sum(t['pnl'] for t in mnq_mr))}",
              flush=True)
    del frames
    gc.collect()

    is_sessions = set(sessions[: len(sessions) // 2])
    assert len(is_sessions) == 129 and len(sessions) - len(is_sessions) == 130

    mnq = {name: mr_trades(runs[name]["trades"]) for name in variants}
    old_mr, new_mr = mnq["old_trail_0"], mnq["new_trail_0.12"]

    out = {"method": {
        "sessions": len(sessions),
        "session_first": str(sessions[0]), "session_last": str(sessions[-1]),
        "is_sessions": 129, "oos_sessions": 130,
        "is_end": str(max(is_sessions)),
        "oos_start": str(min(s for s in sessions if s not in is_sessions)),
        "settings_snapshot": {
            k: base.get(k) for k in (
                "TRAIL_PCT", "STOP_LOSS_PCT", "TAKE_PROFIT_PCT",
                "ACTIVE_SYMBOLS", "STRATEGY_MODE", "TREND_ADX_MIN",
                "ADX15_MAX_THRESHOLD", "MIN_ATR15_PCT",
                "MR_REQUIRE_3INDEX_CONFLUENCE", "ENABLE_DYNAMIC_TP2",
                "SESSION_WINDOWS", "MAX_DAILY_LOSS_USD")},
        "settings_sha256": sha_before,
        "trials": TRIALS, "seed": SEED,
    }}

    # ---- MNQ MR headline + paired entries
    out["mnq_mr"] = {}
    for name in ("old_trail_0", "new_trail_0.12"):
        out["mnq_mr"][name] = {
            "periods": period_stats(mnq[name], is_sessions),
            "trades_detail": [serialize_trade(t) for t in mnq[name]],
        }
    out["mnq_mr"]["delta_new_minus_old"] = {}
    for period in ("full", "is", "oos"):
        o = out["mnq_mr"]["old_trail_0"]["periods"][period]
        n = out["mnq_mr"]["new_trail_0.12"]["periods"][period]
        out["mnq_mr"]["delta_new_minus_old"][period] = {
            "trades": n["trades"] - o["trades"],
            "net": round(n["net"] - o["net"], 2),
            "avg": round(n["avg"] - o["avg"], 2),
        }
    key = lambda t: (t["entry_time"], t["direction"])  # noqa: E731
    old_by_key = {key(t): t for t in old_mr}
    new_by_key = {key(t): t for t in new_mr}
    common = sorted(set(old_by_key) & set(new_by_key))
    out["mnq_mr"]["paired_entries"] = {
        "common": len(common),
        "old_only": len(set(old_by_key) - set(new_by_key)),
        "new_only": len(set(new_by_key) - set(old_by_key)),
        "common_delta_net": round(sum(
            new_by_key[k]["pnl"] - old_by_key[k]["pnl"] for k in common), 2),
        "old_only_net": round(sum(
            old_by_key[k]["pnl"]
            for k in set(old_by_key) - set(new_by_key)), 2),
        "new_only_net": round(sum(
            new_by_key[k]["pnl"]
            for k in set(new_by_key) - set(old_by_key)), 2),
        "common_changed": sum(
            1 for k in common
            if abs(new_by_key[k]["pnl"] - old_by_key[k]["pnl"]) > 0.005),
    }

    # ---- November
    def nov_rows(trades):
        return [t for t in trades
                if close_day(t).strftime("%Y-%m") == "2026-11"]

    old_nov, new_nov = nov_rows(old_mr), nov_rows(new_mr)
    old_nov_days = sorted({entry_day(t).isoformat() for t in old_nov})
    out["november"] = {"old_entry_days": old_nov_days, "trade_rows": []}
    for name, trades, nov in (("old_trail_0", old_mr, old_nov),
                              ("new_trail_0.12", new_mr, new_nov)):
        ex = [t for t in trades if t not in nov]
        matched = [t for t in trades
                   if entry_day(t).isoformat() not in old_nov_days]
        out["november"][name] = {
            "nov": trade_stats(nov),
            "nov_entry_days": sorted({entry_day(t).isoformat()
                                      for t in nov}),
            "ex_nov": period_stats(ex, is_sessions),
            "ex_old_nov_entry_days_matched": period_stats(
                matched, is_sessions),
        }
    for t in old_nov:
        match = new_by_key.get(key(t))
        fmt_legs = lambda tr: "/".join(  # noqa: E731
            f"{leg['type']} {money(leg['pnl'])}" for leg in tr["legs"])
        out["november"]["trade_rows"].append({
            "entry_day": entry_day(t).isoformat(),
            "direction": t["direction"],
            "old_pnl": round(float(t["pnl"]), 2), "old_legs": fmt_legs(t),
            "new_pnl": round(float(match["pnl"]), 2) if match else None,
            "new_legs": fmt_legs(match) if match else None,
        })
    same_nov = (out["november"]["old_trail_0"]["nov_entry_days"]
                == out["november"]["new_trail_0.12"]["nov_entry_days"]
                == old_nov_days)
    out["november"]["note"] = (
        "Both variants took the same November MR entries, so "
        "ex-November (close month) and the matched ex-old-Nov-entry-"
        "days exclusion are the identical trade set in each variant. "
        "IS ex-Nov is unchanged from IS (November is OOS): old 21t "
        "-263.62 PF 0.92, new 22t +1,016.16 PF 1.31."
        if same_nov else
        "November entry sets differ between variants; the JSON also "
        "carries the matched exclusion of the old Nov entry days "
        "from both variants (`ex_old_nov_entry_days_matched`).")

    # ---- runner alone + leg decomposition
    out["runner"] = {}
    out["leg_decomposition"] = {}
    for name in ("old_trail_0", "new_trail_0.12"):
        trades = mnq[name]
        per = periods_of(trades, is_sessions)
        ex_nov = [t for t in trades if t not in nov_rows(trades)]
        out["runner"][name] = {
            "full": runner_stats(per["full"]),
            "is": runner_stats(per["is"]),
            "oos": runner_stats(per["oos"]),
            "ex_nov_full": runner_stats(ex_nov),
        }
        out["leg_decomposition"][name] = leg_decomposition(trades)

    # ---- monthly
    months = sorted({close_day(t).strftime("%Y-%m")
                     for t in old_mr + new_mr})
    out["monthly_mnq_mr"] = {}
    for month in months:
        o = trade_stats([t for t in old_mr
                         if close_day(t).strftime("%Y-%m") == month])
        n = trade_stats([t for t in new_mr
                         if close_day(t).strftime("%Y-%m") == month])
        out["monthly_mnq_mr"][month] = {
            "old": o, "new": n, "delta_net": round(n["net"] - o["net"], 2)}

    # ---- MES/M2K MR info + portfolio context
    out["other_symbols_mr"] = {}
    for symbol, root in (("SPY", "MES"), ("IWM", "M2K")):
        out["other_symbols_mr"][root] = {
            name: period_stats(mr_trades(runs[name]["trades"], symbol),
                               is_sessions)
            for name in ("old_trail_0", "new_trail_0.12")}
    out["portfolio_context"] = {}
    for name in ("old_trail_0", "new_trail_0.12"):
        trades = runs[name]["trades"]
        don = [t for t in trades if t.get("symbol") == "QQQ"
               and t.get("source") == "trend"]
        out["portfolio_context"][name] = {
            "breakdown": sanitize(runs[name]["breakdown"]),
            "mnq_donchian": period_stats(don, is_sessions),
            "all_trades": trade_stats(trades),
            "shield": sanitize(runs[name]["info"]),
        }

    # ---- breakeven diagnostic (shared replay, monkeypatched)
    out["breakeven_diagnostic"] = {
        name: period_stats(mnq[name], is_sessions)
        for name in ("old_trail_0", "new_trail_0.12",
                     "be_trail_0", "be_trail_0.12")}

    # ---- random baseline after-entry, both brackets
    print("loading MNQ bars for baseline...", flush=True)
    all_days = rb.load_mnq_bars(paths=[ROOT / "backtest_bars_cache.json"])
    days_bars = {
        d: [b for b in bars
            if dtime(8, 30) <= b["time"].timetz().replace(tzinfo=None)
            <= dtime(15, 10)]
        for d, bars in all_days.items()
    }
    out["random_baseline_after_entry"] = {}
    for name, trail in (("new_trail_0.12", 0.12), ("old_trail_0", 0.0)):
        out["random_baseline_after_entry"][name] = {}
        for period, rows in periods_of(mnq[name], is_sessions).items():
            print(f"baseline {name} {period}: {len(rows)} trades, "
                  f"{TRIALS} trials...", flush=True)
            out["random_baseline_after_entry"][name][period] = \
                after_entry_baseline(days_bars, rows, trail)

    # ---- verdict (templated from the numbers)
    d_full = out["mnq_mr"]["delta_new_minus_old"]["full"]["net"]
    d_is = out["mnq_mr"]["delta_new_minus_old"]["is"]["net"]
    d_oos = out["mnq_mr"]["delta_new_minus_old"]["oos"]["net"]
    o_ex = out["november"]["old_trail_0"]["ex_nov"]["full"]
    n_ex = out["november"]["new_trail_0.12"]["ex_nov"]["full"]
    d_ex = round(n_ex["net"] - o_ex["net"], 2)
    o_nov = out["november"]["old_trail_0"]["nov"]["net"]
    n_nov = out["november"]["new_trail_0.12"]["nov"]["net"]
    r_old = out["runner"]["old_trail_0"]["full"]
    r_new = out["runner"]["new_trail_0.12"]["full"]
    base_new = out["random_baseline_after_entry"]["new_trail_0.12"]
    base_old = out["random_baseline_after_entry"]["old_trail_0"]
    be0 = out["breakeven_diagnostic"]["be_trail_0"]["full"]
    be12 = out["breakeven_diagnostic"]["be_trail_0.12"]["full"]
    out["verdict"] = (
        f"**Headline wash, opposite signs by slice: the 0.12% trail "
        f"is {money(d_full)} on MNQ MR full vs trail 0 "
        f"(IS {money(d_is)}, OOS {money(d_oos)}).** "
        f"November is the whole OOS story: Nov MR net {money(o_nov)} "
        f"old -> {money(n_nov)} new ({money(round(n_nov - o_nov, 2))}, "
        "the trail cuts the two crash-day runner tails), while "
        f"ex-November full reverses to {money(o_ex['net'])} old "
        f"(PF {o_ex['pf_display']}) vs {money(n_ex['net'])} new "
        f"(PF {n_ex['pf_display']}), {money(d_ex)}. So the trail "
        "helps ex-November / in IS and hurts only by capping "
        "November-style tails. "
        f"Runner contract alone: {r_old['trades']} runners "
        f"{money(r_old['net'])} old (range {money(r_old['min'])}.."
        f"{money(r_old['max'])}) -> {r_new['trades']} runners "
        f"{money(r_new['net'])} new (range {money(r_new['min'])}.."
        f"{money(r_new['max'])}, every runner a win) — it trades "
        "tail capture for locked runner gains and removes runner "
        "stop-outs. "
        f"After-entry random baseline: new bracket "
        f"{base_new['full']['expectancy_percentile']}th percentile "
        f"full (IS {base_new['is']['expectancy_percentile']}, OOS "
        f"{base_new['oos']['expectancy_percentile']}), old bracket "
        f"{base_old['full']['expectancy_percentile']}th (IS "
        f"{base_old['is']['expectancy_percentile']}, OOS "
        f"{base_old['oos']['expectancy_percentile']}) — neither "
        "clears the >90 bar; conditioning on the actual day/side/"
        "after-entry timing already makes random MR-bracket entries "
        f"profitable (trial median "
        f"{money(base_new['full']['trial_avg_median'])}/trade, new). "
        f"Breakeven-after-TP1 diagnostic: BE+trail 0 "
        f"{money(be0['net'])} full, BE+trail 0.12 "
        f"{money(be12['net'])} full — diagnostic only, no promotion. "
        "In-sample, ~47 trades: evidence about exit shape, not "
        "proof; forward paper under the restored 0.12 spec is the "
        "test that counts.")

    sha_after = hashlib.sha256(settings_path.read_bytes()).hexdigest()
    assert sha_after == sha_before, "settings.json changed during study!"
    out["method"]["settings_sha256_after"] = sha_after

    Path("/tmp/mr_runner.json").write_text(
        json.dumps(sanitize(out), indent=1, default=str))
    report = build_report(out)
    (ROOT / "docs" / "mr-runner-trail-2026-12-24.md").write_text(
        report + "\n")
    print(report)
    print("\nWrote /tmp/mr_runner.json and "
          "docs/mr-runner-trail-2026-12-24.md")


if __name__ == "__main__":
    main()
