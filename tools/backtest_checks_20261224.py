#!/usr/bin/env python3
"""Grok two checks on the 259-session exact-contract cache (2026-12-24).

Read-only. No retuning, no rule changes. Actuals = MNQ trades from the
shared MR+Donchian replay under current settings, as in
tools/backtest_followup_20261224.py (IS first 129 sessions to
2026-06-25, OOS last 130 from 2026-06-26, sliced by Chicago close date).

Check 1 — Donchian baseline look-ahead. Original matched baseline
(7.2th percentile full) conditions on days a breakout happened and
lets random entries precede the breakout, capturing pre-breakout
drift. Two variants, 1,000 trials each, seed 20261224:
  (a) after-entry: same days/trades-per-day/side sequence/bracket/
      costs/risk rules, but each random entry is drawn only from
      window bars strictly after that trade's actual entry time.
  (b) gate-on days: day universe chosen with only information
      available at window open (08:50 CT): last completed 15m
      ADX15>=30, 0.15<=ATR15%<=0.75, EMA20/50 trend15 UP/DOWN
      (live Donchian gate, completed-bucket semantics). Each trial
      samples as many gate-on days as the actual traded, assigns
      the actual day-groups (trades/day + side sequence) to them,
      random entry times in the Donchian window, same bracket/
      costs/risk rules. No future info in day selection.
Check 2 — the two Nov MR trades (+$3,357): entry/exit audit against
1m bars (fill plausibility, gap-through, bad prints, contract
segment, flat/gap bars), MR full/OOS net+PF with and without them.

Writes JSON to /tmp/backtest_checks.json and prints it.
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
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
LEG = "TREND_DONCHIAN"
SPEC = rb.LEGS[LEG]

# Worker globals (set via initializer to avoid re-pickling bars).
W = {}


def pf(pnls):
    wins = sum(p for p in pnls if p > 0)
    losses = -sum(p for p in pnls if p < 0)
    return wins / losses if losses else None


def stats(pnls):
    return {
        "trades": len(pnls),
        "net": round(sum(pnls), 2),
        "pf": round(pf(pnls), 3) if pf(pnls) else None,
        "avg": round(statistics.fmean(pnls), 2) if pnls else None,
    }


def entry_day(t):
    return datetime.fromisoformat(t["entry_time"]).astimezone(CT).date().isoformat()


def close_day(t):
    return datetime.fromisoformat(t["closed_at"]).astimezone(CT).date()


def _simulate_day_pools(day, bars, pools, directions, settings, rng):
    """rb._simulate_day with a per-trade entry pool (variant a).

    Identical risk logic: one position, cooldown 5m win / 20m loss,
    2-strike per direction, $750 daily kill; blocked draws retry at
    a random allowed bar from that trade's pool."""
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


def _init(days_bars, variant_data):
    W["days_bars"] = days_bars
    W["data"] = variant_data


def _trial_chunk(args):
    """Run trials [start, start+count) of one variant/period."""
    variant, start, count = args
    days_bars = W["days_bars"]
    data = W["data"]
    out = []
    for trial in range(start, start + count):
        rng = random.Random(SEED * 1_000_003 + trial)
        trial_pnls = []
        if variant == "after_entry":
            for day, slots in data:  # slots: [(direction, entry_iso)]
                bars = days_bars[day]
                pools, directions = [], []
                for direction, entry_iso in slots:
                    entry_at = datetime.fromisoformat(entry_iso)
                    pools.append([b for b in bars
                                  if rb._in_windows(b["time"], SPEC["windows"])
                                  and b["time"] > entry_at])
                    directions.append(direction)
                pnls, _sk, _sh = _simulate_day_pools(
                    day, bars, pools, directions, SPEC["settings"], rng)
                trial_pnls.extend(pnls)
        elif variant == "gate_on":
            groups, gate_days = data
            if len(gate_days) >= len(groups):
                sampled = rng.sample(gate_days, len(groups))
            else:
                sampled = [rng.choice(gate_days) for _ in groups]
            for day, directions in zip(sorted(sampled), groups):
                bars = days_bars[day]
                pool = [b for b in bars
                        if rb._in_windows(b["time"], SPEC["windows"])]
                pnls, _sk, _sh = rb._simulate_day(
                    day, bars, pool, directions, SPEC["settings"], rng)
                trial_pnls.extend(pnls)
        out.append(trial_pnls)
    return out


def run_variant(days_bars, variant, variant_data, actual_pnls, intended):
    chunks = [(variant, s, min(125, TRIALS - s))
              for s in range(0, TRIALS, 125)]
    with mp.Pool(4, initializer=_init,
                 initargs=(days_bars, variant_data)) as pool:
        trial_pnls_list = [p for chunk in pool.map(_trial_chunk, chunks)
                           for p in chunk]
    trial_avgs = sorted(statistics.fmean(p) for p in trial_pnls_list if p)
    trial_pfs = sorted(pf(p) for p in trial_pnls_list if pf(p) is not None)
    actual_avg = statistics.fmean(actual_pnls)
    actual_pf = pf(actual_pnls)
    placed = sum(len(p) for p in trial_pnls_list)

    def pct(vals, q):
        return vals[min(len(vals) - 1, max(0, int(q * len(vals))))]

    return {
        "actual": stats(actual_pnls),
        "expectancy_percentile": round(
            100.0 * sum(1 for a in trial_avgs if a < actual_avg)
            / len(trial_avgs), 1),
        "pf_percentile": round(
            100.0 * sum(1 for p in trial_pfs if p < actual_pf)
            / len(trial_pfs), 1) if actual_pf and trial_pfs else None,
        "trial_avg_median": round(statistics.median(trial_avgs), 2),
        "trial_avg_p75": round(pct(trial_avgs, 0.75), 2),
        "trial_avg_p90": round(pct(trial_avgs, 0.90), 2),
        "trial_pf_median": round(statistics.median(trial_pfs), 3),
        "trial_pf_p90": round(pct(trial_pfs, 0.90), 3),
        "placement": round(placed / (intended * TRIALS), 3),
        "verdict": rb.verdict_for_percentile(
            100.0 * sum(1 for a in trial_avgs if a < actual_avg)
            / len(trial_avgs)),
    }


def gate_at_window_open(all_days, sessions):
    """Donchian gate state at 08:50 CT per session, completed 15m
    buckets only (live semantics). Returns {day_iso: {...}}."""
    import pandas as pd
    from strategies.trend_following import build_symbol_series

    rows = []
    for day in sorted(all_days):
        for b in all_days[day]:
            rows.append({"date": b["time"], "open": b["open"],
                         "high": b["high"], "low": b["low"],
                         "close": b["close"]})
    frame = pd.DataFrame(rows)
    series = build_symbol_series(frame, "QQQ")
    closes15_ns = series["closes15_ns"]
    out = {}
    for sess in sessions:
        day = sess.isoformat()
        cutoff = datetime.combine(sess, dtime(8, 50), tzinfo=CT)
        cutoff_ns = int(cutoff.timestamp() * 1e9)
        idx = int(closes15_ns.searchsorted(cutoff_ns, side="right")) - 1
        if idx < 0:
            out[day] = {"gate_on": False, "reason": "no completed 15m bucket"}
            continue
        adx = float(series["adx15"][idx])
        atr = float(series["atr15_pct"][idx])
        trend = series["trend15"][idx]
        gate_on = (math.isfinite(adx) and adx >= 30.0
                   and math.isfinite(atr) and 0.15 <= atr <= 0.75
                   and trend in ("UP", "DOWN"))
        out[day] = {
            "gate_on": bool(gate_on),
            "adx15": round(adx, 2) if math.isfinite(adx) else None,
            "atr15_pct": round(atr, 4) if math.isfinite(atr) else None,
            "trend15": trend,
        }
    return out


def bar_row(b):
    return {"time_ct": b["time"].strftime("%H:%M"),
            "o": b["open"], "h": b["high"], "l": b["low"], "c": b["close"]}


def audit_nov_trade(t, all_days, spliced):
    day = entry_day(t)
    bars = all_days[day]
    by_time = {b["time"].strftime("%H:%M"): b for b in bars}
    sign = 1.0 if t["direction"] == "LONG" else -1.0
    entry_at = datetime.fromisoformat(t["entry_time"]).astimezone(CT)
    # Backtest stamps are bar-close times (_closing_bar): the fill
    # bar opens one minute before the stamp.
    entry_bar = by_time.get((entry_at - timedelta(minutes=1)).strftime("%H:%M"))
    idx = bars.index(entry_bar) if entry_bar in bars else None
    stop = t["entry_price"] * (1 - sign * 0.0030)
    rth = [b for b in bars
           if dtime(8, 30) <= b["time"].timetz().replace(tzinfo=None)
           <= dtime(15, 14)]
    after = [b for b in rth
             if b["time"] >= entry_at - timedelta(minutes=1)]
    legs = []
    for leg in t["legs"]:
        leg_at = leg["time"].astimezone(CT)
        bar = by_time.get((leg_at - timedelta(minutes=1)).strftime("%H:%M"))
        prev = None
        if bar in bars and bars.index(bar) > 0:
            prev = bars[bars.index(bar) - 1]
        price = float(leg["price"])
        legs.append({
            "type": leg["type"], "time_ct": leg_at.strftime("%H:%M"),
            "price": price, "qty": leg["qty"], "pnl": round(leg["pnl"], 2),
            "points_vs_entry": round(sign * (price - t["entry_price"]), 2),
            "bar": bar_row(bar) if bar else None,
            "prev_bar": bar_row(prev) if prev else None,
            "fill_in_bar_range": bool(bar and bar["low"] <= price <= bar["high"]),
            "gap_through_open": bool(
                bar and ((sign > 0 and bar["open"] > price)
                         or (sign < 0 and bar["open"] < price))
                and leg["type"] in ("TP1", "TP2")),
        })
    flat = sum(1 for b in rth if b["high"] == b["low"])
    minutes = [b["time"] for b in rth]
    gaps = sum(1 for a, b in zip(minutes, minutes[1:])
               if (b - a) > timedelta(minutes=1))
    biggest = max(
        ((abs(b["close"] - a["close"]), b["time"].strftime("%H:%M"))
         for a, b in zip(rth, rth[1:])), default=(0, None))
    segment = None
    for seg in spliced or []:
        rows = seg if isinstance(seg, list) else [seg]
        for row in rows:
            if isinstance(row, dict) and str(row.get("seg_start", ""))[:10] <= day \
                    <= str(row.get("seg_end", "9999"))[:10]:
                segment = row
    return {
        "entry_time_ct": entry_at.strftime("%Y-%m-%d %H:%M"),
        "direction": t["direction"], "quantity": t["quantity"],
        "entry_price": t["entry_price"], "pnl": round(t["pnl"], 2),
        "stop_level": round(stop, 2),
        "entry_bar": bar_row(entry_bar) if entry_bar else None,
        "entry_prev_bar": bar_row(bars[idx - 1]) if idx else None,
        "entry_next_bar": bar_row(bars[idx + 1])
        if idx is not None and idx + 1 < len(bars) else None,
        "entry_in_bar_range": bool(
            entry_bar and entry_bar["low"] <= t["entry_price"] <= entry_bar["high"]),
        "legs": legs,
        "day_rth": {
            "bars": len(rth), "flat_bars": flat, "minute_gaps": gaps,
            "open_0830": rth[0]["open"] if rth else None,
            "high": max(b["high"] for b in rth),
            "low": min(b["low"] for b in rth),
            "close_1515": rth[-1]["close"] if rth else None,
            "range_pts": round(max(b["high"] for b in rth)
                               - min(b["low"] for b in rth), 2),
            "largest_1m_close_move_pts": round(biggest[0], 2),
            "largest_1m_close_move_at_ct": biggest[1],
        },
        "post_entry_extremes": {
            "max_adverse_pts": round(
                max(sign * (t["entry_price"] - b["low"]) if sign > 0
                    else sign * (t["entry_price"] - b["high"])
                    for b in after), 2),
            "max_favorable_pts": round(
                max(sign * (b["high"] - t["entry_price"]) if sign > 0
                    else sign * (b["low"] - t["entry_price"])
                    for b in after), 2),
            "stop_touched": any(
                (b["low"] <= stop if sign > 0 else b["high"] >= stop)
                for b in after),
        },
        "contract_segment": segment,
    }


def main():
    frames, meta = bt.load_market_data("cache", 365, synthetic_days=0)
    assert "259 sessions" in str(meta.get("sessions")), meta.get("sessions")
    _bd, result, info = bt.run_symbol_breakdown(frames, load_settings())
    sessions = info["sessions"]
    is_sessions = set(sessions[: len(sessions) // 2])
    mnq = [t for t in result.trades
           if t.get("symbol") == "QQQ" and t.get("status") == "CLOSED"]
    don = sorted([t for t in mnq if t.get("source") == "trend"],
                 key=lambda t: t["entry_time"])
    mr = sorted([t for t in mnq if t.get("source") != "trend"],
                key=lambda t: t["entry_time"])

    all_days = rb.load_mnq_bars(paths=[ROOT / "backtest_bars_cache.json"])
    days_bars = {
        d: [b for b in bars
            if dtime(8, 30) <= b["time"].timetz().replace(tzinfo=None)
            <= dtime(15, 10)]
        for d, bars in all_days.items()
    }
    gates = gate_at_window_open(all_days, sessions)

    out = {"sessions": len(sessions), "donchian": {}, "gate_universe": {},
           "nov_mr": {}}
    periods = {
        "full": don,
        "is": [t for t in don if close_day(t) in is_sessions],
        "oos": [t for t in don if close_day(t) not in is_sessions],
    }
    for name, rows in periods.items():
        sess = sessions if name == "full" else (
            sorted(is_sessions) if name == "is"
            else [s for s in sessions if s not in is_sessions])
        gate_days = [s.isoformat() for s in sess
                     if gates[s.isoformat()]["gate_on"]
                     and any(rb._in_windows(b["time"], SPEC["windows"])
                             for b in days_bars.get(s.isoformat(), []))]
        actual_day_set = {entry_day(t) for t in rows}
        out["gate_universe"][name] = {
            "sessions": len(sess), "gate_on_days": len(gate_days),
            "actual_trade_days": len(actual_day_set),
            "actual_days_gate_on_at_open": sum(
                1 for d in actual_day_set if gates[d]["gate_on"]),
            "gate_trend_mix": {
                tr: sum(1 for d in gate_days if gates[d]["trend15"] == tr)
                for tr in ("UP", "DOWN")},
        }
        # (a) after-entry
        slots_by_day: dict[str, list] = {}
        for t in rows:
            slots_by_day.setdefault(entry_day(t), []).append(
                (t["direction"], t["entry_time"]))
        after_data = [(d, slots_by_day[d]) for d in sorted(slots_by_day)]
        # (b) gate-on days, actual day-groups assigned to sampled days
        groups = [[d for d, _ in slots_by_day[day]]
                  for day in sorted(slots_by_day)]
        actual_pnls = [float(t["pnl"]) for t in rows]
        print(f"donchian {name}: {len(rows)} trades, gate-on "
              f"{len(gate_days)}/{len(sess)} days; variant a...",
              flush=True)
        a = run_variant(days_bars, "after_entry", after_data,
                        actual_pnls, len(rows))
        print(f"donchian {name}: variant b...", flush=True)
        b = run_variant(days_bars, "gate_on", (groups, gate_days),
                        actual_pnls, len(rows))
        out["donchian"][name] = {"after_entry": a, "gate_on": b}

    # Check 2: November MR trades
    cache = json.loads((ROOT / "backtest_bars_cache.json").read_text())
    spliced = (cache.get("spliced_contracts") or {}).get("MNQ")
    nov = [t for t in mr if close_day(t).strftime("%Y-%m") == "2026-11"]
    out["nov_mr"]["trades"] = [audit_nov_trade(t, all_days, spliced)
                               for t in nov]
    mr_periods = {
        "full": mr,
        "oos": [t for t in mr if close_day(t) not in is_sessions],
    }
    for name, rows in mr_periods.items():
        with_nov = [float(t["pnl"]) for t in rows]
        without = [float(t["pnl"]) for t in rows if t not in nov]
        out["nov_mr"][name] = {"with_nov": stats(with_nov),
                               "without_nov": stats(without)}
    Path("/tmp/backtest_checks.json").write_text(json.dumps(out, indent=1,
                                                             default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
