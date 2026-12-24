#!/usr/bin/env python3
"""Grok follow-ups on the 259-session exact-contract cache (2026-12-24).

Read-only. No retuning, no rule changes. Actuals = MNQ trades from the
shared MR+Donchian replay under current settings (the old-vs-new table
in docs/backtest-cache-fix-2026-12-24.md), split per leg, sliced
full/IS/OOS by Chicago close date at the half-session boundary
(IS 129 sessions to 2026-06-25, OOS 130 from 2026-06-26).

1. Matched random-entry baseline per leg x period, 1000 trials, seed
   20261224, using random_baseline.py machinery (_simulate_day):
   same days, same trades/day, same long/short sequence (entry-time
   order), leg windows/bracket, costs (1-tick adverse slippage,
   $0.62/contract/side), one-position/cooldown/2-strike/$750-kill.
   Ungated (no gate_state exists for backtest days) — percentile
   biased upward, so >90th PASS margin applies. Reports expectancy
   percentile + trial PF p50/p75/p90 vs actual PF.
   Secondary sensitivity: literal hold-time-matched random entries
   (random entry same day/window/side, exit after the actual trade's
   hold minutes, same costs, no bracket/risk rules) — timing only.
3. MNQ Donchian longs vs shorts full/IS/OOS.
4. Monthly PF/net per leg (close month).

Writes JSON to /tmp/backtest_followup.json and prints markdown tables.
"""
from __future__ import annotations

import bisect
import json
import random
import statistics
import sys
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


def pf(pnls):
    wins = sum(p for p in pnls if p > 0)
    losses = -sum(p for p in pnls if p < 0)
    return wins / losses if losses else None


def stats(trades):
    pnls = [float(t["pnl"]) for t in trades]
    return {
        "trades": len(pnls),
        "net": round(sum(pnls), 2),
        "pf": round(pf(pnls), 3) if pf(pnls) else None,
        "avg": round(statistics.fmean(pnls), 2) if pnls else None,
        "win_rate": round(sum(1 for p in pnls if p > 0) / len(pnls), 3) if pnls else None,
    }


def entry_day(t):
    return datetime.fromisoformat(t["entry_time"]).astimezone(CT).date().isoformat()


def close_day(t):
    return datetime.fromisoformat(t["closed_at"]).astimezone(CT).date()


def hold_minutes(t):
    return (datetime.fromisoformat(t["closed_at"])
            - datetime.fromisoformat(t["entry_time"])).total_seconds() / 60.0


def baseline(days_bars, trades, leg):
    """Bracket-matched random baseline via rb._simulate_day."""
    spec = rb.LEGS[leg]
    ordered = sorted(trades, key=lambda t: t["entry_time"])
    actual_days: dict[str, list[str]] = {}
    for t in ordered:
        actual_days.setdefault(entry_day(t), []).append(t["direction"])
    rng = random.Random(SEED)
    trial_avgs, trial_pfs, pooled = [], [], []
    skipped = {"open": 0, "kill": 0, "strike": 0, "cooldown": 0}
    for _ in range(TRIALS):
        trial_pnls = []
        for day in sorted(actual_days):
            bars = days_bars[day]
            pool = [b for b in bars if rb._in_windows(b["time"], spec["windows"])]
            pnls, day_skipped, _shifted = rb._simulate_day(
                day, bars, pool, actual_days[day], spec["settings"], rng)
            for k in skipped:
                skipped[k] += day_skipped[k]
            trial_pnls.extend(pnls)
        pooled.extend(trial_pnls)
        if trial_pnls:
            trial_avgs.append(statistics.fmean(trial_pnls))
            p = pf(trial_pnls)
            if p is not None:
                trial_pfs.append(p)
    actual_pnls = [float(t["pnl"]) for t in ordered]
    actual_avg = statistics.fmean(actual_pnls)
    actual_pf = pf(actual_pnls)
    trial_avgs.sort()
    trial_pfs.sort()

    def pct(vals, q):
        return vals[min(len(vals) - 1, max(0, int(q * len(vals))))] if vals else None

    return {
        "actual": stats(ordered),
        "actual_days": len(actual_days),
        "expectancy_percentile": round(
            100.0 * sum(1 for a in trial_avgs if a < actual_avg) / len(trial_avgs), 1),
        "pf_percentile": round(
            100.0 * sum(1 for p in trial_pfs if p < actual_pf) / len(trial_pfs), 1)
        if actual_pf and trial_pfs else None,
        "trial_avg_median": round(statistics.median(trial_avgs), 2),
        "trial_avg_p90": round(pct(trial_avgs, 0.90), 2),
        "trial_pf_median": round(statistics.median(trial_pfs), 3),
        "trial_pf_p75": round(pct(trial_pfs, 0.75), 3),
        "trial_pf_p90": round(pct(trial_pfs, 0.90), 3),
        "placement": round(len(pooled) / (len(ordered) * TRIALS), 3),
        "skipped": skipped,
        "verdict": rb.verdict_for_percentile(
            100.0 * sum(1 for a in trial_avgs if a < actual_avg) / len(trial_avgs)),
    }


def hold_matched(days_bars, trades, leg):
    """Timing-only sensitivity: random entry, exit after actual hold."""
    spec = rb.LEGS[leg]
    ordered = sorted(trades, key=lambda t: t["entry_time"])
    rng = random.Random(SEED)
    tick, mult, qty = 0.25, 2.0, 3
    commission = 0.62 * qty * 2
    trial_avgs, trial_pfs = [], []
    for _ in range(TRIALS):
        pnls = []
        for t in ordered:
            day = entry_day(t)
            bars = days_bars[day]
            pool = [b for b in bars if rb._in_windows(b["time"], spec["windows"])]
            bar = rng.choice(pool)
            sign = 1.0 if t["direction"] == "LONG" else -1.0
            entry = bar["close"] + sign * tick
            exit_at = bar["time"] + timedelta(minutes=hold_minutes(t))
            cap = bar["time"].replace(hour=15, minute=5)
            exit_at = min(exit_at, cap)
            stamps = [b["time"] for b in bars]
            idx = bisect.bisect_left(stamps, exit_at)
            idx = min(idx, len(bars) - 1)
            exit_px = bars[idx]["close"] - sign * tick
            pnls.append(sign * (exit_px - entry) * mult * qty - commission)
        trial_avgs.append(statistics.fmean(pnls))
        p = pf(pnls)
        if p is not None:
            trial_pfs.append(p)
    actual_avg = statistics.fmean([float(t["pnl"]) for t in ordered])
    trial_pfs.sort()
    return {
        "expectancy_percentile": round(
            100.0 * sum(1 for a in trial_avgs if a < actual_avg) / len(trial_avgs), 1),
        "trial_avg_median": round(statistics.median(trial_avgs), 2),
        "trial_pf_p90": round(trial_pfs[int(0.90 * len(trial_pfs))], 3) if trial_pfs else None,
    }


def main():
    frames, meta = bt.load_market_data("cache", 365, synthetic_days=0)
    assert "259 sessions" in str(meta.get("sessions")), meta.get("sessions")
    _bd, result, info = bt.run_symbol_breakdown(frames, load_settings())
    sessions = info["sessions"]
    is_sessions = set(sessions[: len(sessions) // 2])
    mnq = [t for t in result.trades
           if t.get("symbol") == "QQQ" and t.get("status") == "CLOSED"]
    legs = {
        "MR": [t for t in mnq if t.get("source") != "trend"],
        "TREND_DONCHIAN": [t for t in mnq if t.get("source") == "trend"],
    }
    # MNQ bars by CT day, trimmed to session for resolver speed
    all_days = rb.load_mnq_bars(paths=[ROOT / "backtest_bars_cache.json"])
    days_bars = {
        d: [b for b in bars if dtime(8, 30) <= b["time"].timetz().replace(tzinfo=None) <= dtime(15, 10)]
        for d, bars in all_days.items()
    }
    out = {"sessions": len(sessions), "is_end": str(max(is_sessions)),
           "legs": {}, "monthly": {}, "donchian_side": {}}
    for leg, trades in legs.items():
        periods = {
            "full": trades,
            "is": [t for t in trades if close_day(t) in is_sessions],
            "oos": [t for t in trades if close_day(t) not in is_sessions],
        }
        out["legs"][leg] = {}
        for name, rows in periods.items():
            print(f"{leg} {name}: {len(rows)} trades, baseline...", flush=True)
            entry = baseline(days_bars, rows, leg)
            entry["hold_matched"] = hold_matched(days_bars, rows, leg)
            holds = [hold_minutes(t) for t in rows]
            entry["actual_hold_min_median"] = round(statistics.median(holds), 1)
            entry["actual_hold_min_mean"] = round(statistics.fmean(holds), 1)
            out["legs"][leg][name] = entry
        monthly: dict[str, list] = {}
        for t in trades:
            monthly.setdefault(close_day(t).strftime("%Y-%m"), []).append(t)
        out["monthly"][leg] = {m: stats(rows) for m, rows in sorted(monthly.items())}
    don = legs["TREND_DONCHIAN"]
    for side in ("LONG", "SHORT"):
        rows = [t for t in don if t["direction"] == side]
        out["donchian_side"][side] = {
            "full": stats(rows),
            "is": stats([t for t in rows if close_day(t) in is_sessions]),
            "oos": stats([t for t in rows if close_day(t) not in is_sessions]),
        }
    Path("/tmp/backtest_followup.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
