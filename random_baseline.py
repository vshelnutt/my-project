"""Random-entry baseline vs REAL paper journal trades, per leg.

2026-12-24 audits, rounds 3-4. An opposite-direction twin is not
random (the opposite of an MR entry is a momentum entry and mostly
mirrors it), and shadow-ledger trades are not the actual either:
they skip the ADX/ATR gates, cooldowns, 2-strike and position caps
the live bot enforces. So:

- ACTUAL = closed paper journal trades (``trade_journal.json``),
  split per leg (MR / TREND_DONCHIAN), net of commissions. Shadow
  ledger is reported separately, labeled, never scored here.
- Each trial replays the SAME days the actual trades happened, the
  SAME number of trades per day, the SAME long/short sequence, at
  random entry times inside that leg's own entry windows, with that
  leg's own bracket: MR windows 08:50-11:30 / 13:30-14:45 CT,
  stop 0.30% TP1 +0.15% TP2 +0.30% runner fixed stop; Donchian
  window 08:45-14:55 CT, stop 0.40% TP1 +0.30% TP2 +0.60% runner
  trail 0.30%. Same costs (1-tick adverse slippage entry/market
  exits, $0.62/contract/side), resolved by the shadow-ledger
  resolver on completed 1m bars.
- Risk rules simulated in trials, matching live: one position at a
  time (flat-before-entry), cooldown 5m after a win / 20m after a
  loss before the next entry, 2-strike directional lockout (two
  consecutive same-direction losses block that direction for the
  rest of the day), no entries after the day breaches the $750
  daily-loss kill. NOT simulated (signal-dependent, stated in every
  report): ADX/ATR/active-symbol gates and basket ranking — actual
  journal trades passed those gates, random entries are not
  gate-filtered, which can bias the baseline either way.
- Percentile/verdict refused under 30 actual closed trades per leg
  (pre-registered minimum, AGENTS.md): the report prints n and
  "insufficient sample" instead. $0 on zero trades is not the
  100th percentile of anything.

Bars: ``backtest_bars_cache.json`` + ``intraday_bars.json`` +
``bars_archive/`` (QQQ/MNQ 1m). If bars for an actual trade day are
missing, the baseline refuses rather than substituting other days.
Deterministic seed (20261224).

CLI::

    ./venv/bin/python random_baseline.py [--leg MR|TREND_DONCHIAN|both]
        [--trials 2000] [--seed 20261224] [--archive-today]
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from datetime import datetime, time as dtime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from config import FUTURE_MULTIPLIER, FUTURE_TICK
from shadow_ledger import (
    COMMISSION_PER_CONTRACT_SIDE,
    SLIPPAGE_TICKS,
    _bracket,
    load_ledger,
    resolve_entry,
)

CT = ZoneInfo("America/Chicago")
ROOT = Path(__file__).resolve().parent
DAILY_LOSS_KILL_USD = 750.0
DEFAULT_SEED = 20261224
MIN_ACTUAL_TRADES = 30
COOLDOWN_WIN_MINUTES = 5
COOLDOWN_LOSS_MINUTES = 20

LEGS = {
    "MR": {
        "label": "MR (TTF)",
        "windows": ((dtime(8, 50), dtime(11, 30)),
                    (dtime(13, 30), dtime(14, 45))),
        "settings": {"STOP_LOSS_PCT": 0.30, "TAKE_PROFIT_PCT": 0.30,
                     "TRAIL_PCT": 0.0},
        "bracket_text": "stop 0.30% TP1 +0.15% TP2 +0.30% runner fixed stop",
    },
    "TREND_DONCHIAN": {
        "label": "Donchian",
        "windows": ((dtime(8, 45), dtime(14, 55)),),
        "settings": {"STOP_LOSS_PCT": 0.40, "TAKE_PROFIT_PCT": 0.60,
                     "TRAIL_PCT": 0.30},
        "bracket_text": "stop 0.40% TP1 +0.30% TP2 +0.60% runner trail 0.30%",
    },
}


def _in_windows(moment: datetime, windows) -> bool:
    clock = moment.timetz().replace(tzinfo=None)
    return any(start <= clock <= end for start, end in windows)


ARCHIVE_DIR = ROOT / "bars_archive"


def archive_intraday_bars(source=None, archive_dir=None) -> Path | None:
    """Copy today's intraday_bars.json into bars_archive/<date>.json.

    intraday_bars.json is overwritten daily, so without this the
    baseline universe never grows past one day. Called best-effort
    from the EOD path; also ``random_baseline.py --archive-today``.
    """
    source = Path(source) if source else ROOT / "intraday_bars.json"
    try:
        raw = json.loads(source.read_text())
        day = str(raw.get("date") or "")[:10]
        datetime.fromisoformat(day)
    except (OSError, ValueError, AttributeError):
        return None
    target_dir = Path(archive_dir) if archive_dir else ARCHIVE_DIR
    try:
        target_dir.mkdir(exist_ok=True)
        target = target_dir / f"{day}.json"
        target.write_text(json.dumps(raw))
        return target
    except OSError:
        return None


def load_mnq_bars(paths=None) -> dict[str, list[dict]]:
    """QQQ 1m bars grouped by CT date from the on-disk caches."""
    if paths is None:
        paths = [ROOT / "backtest_bars_cache.json", ROOT / "intraday_bars.json"]
        if ARCHIVE_DIR.is_dir():
            paths += sorted(ARCHIVE_DIR.glob("*.json"))
    by_stamp: dict[str, dict] = {}
    for path in paths:
        try:
            raw = json.loads(Path(path).read_text())
        except (OSError, ValueError):
            continue
        rows = ((raw.get("bars") or {}).get("QQQ") or []) if isinstance(raw, dict) else []
        for row in rows:
            try:
                stamp = datetime.fromisoformat(str(row["t"]))
                bar = {
                    "time": stamp.astimezone(CT),
                    "open": float(row["o"]), "high": float(row["h"]),
                    "low": float(row["l"]), "close": float(row["c"]),
                }
            except (KeyError, TypeError, ValueError):
                continue
            if bar["close"] > 0:
                by_stamp[bar["time"].isoformat()] = bar
    days: dict[str, list[dict]] = {}
    for bar in sorted(by_stamp.values(), key=lambda b: b["time"]):
        days.setdefault(bar["time"].date().isoformat(), []).append(bar)
    return days


def _trade_net_usd(trade: dict) -> float:
    """Journal gross P&L minus commissions (actual field if present,
    else $0.62/contract/side on entry + exit quantity)."""
    gross = float(trade.get("pnl") or 0.0)
    for key in ("commission", "commissions", "commission_usd"):
        if trade.get(key) is not None:
            return round(gross - abs(float(trade[key])), 2)
    qty = int(trade.get("quantity") or trade.get("qty") or 0)
    exit_qty = sum(int(e.get("qty") or e.get("quantity") or 0)
                   for e in trade.get("exits") or [] if isinstance(e, dict))
    sides = (qty or exit_qty) + (exit_qty or qty)
    return round(gross - COMMISSION_PER_CONTRACT_SIDE * sides, 2)


def journal_actuals(journal=None) -> dict[str, dict]:
    """Closed paper journal trades per leg: count, net, day->directions.

    This is THE actual for the baseline. Untagged trades are counted
    under UNKNOWN and never scored (leg unknown = not evidence).
    """
    if journal is None:
        try:
            journal = json.loads((ROOT / "trade_journal.json").read_text())
        except (OSError, ValueError):
            journal = []
    rows = journal.get("trades", []) if isinstance(journal, dict) else journal
    actuals: dict[str, dict] = {}
    for trade in rows or []:
        if not isinstance(trade, dict):
            continue
        if str(trade.get("status") or "").upper() != "CLOSED":
            continue
        leg = str(trade.get("strategy") or "UNKNOWN").strip().upper()
        try:
            entered = datetime.fromisoformat(str(trade["entry_time"]))
        except (KeyError, TypeError, ValueError):
            continue
        day = entered.astimezone(CT).date().isoformat()
        side = str(trade.get("direction") or trade.get("side") or "").upper()
        direction = "SHORT" if side in ("SELL", "SHORT") else "LONG"
        bucket = actuals.setdefault(
            leg, {"leg": leg, "trades": 0, "net_usd": 0.0, "days": {}})
        bucket["trades"] += 1
        bucket["net_usd"] = round(bucket["net_usd"] + _trade_net_usd(trade), 2)
        bucket["days"].setdefault(day, []).append(direction)
    for leg in LEGS:
        actuals.setdefault(leg, {"leg": leg, "trades": 0,
                                 "net_usd": 0.0, "days": {}})
    return actuals


def shadow_actual(ledger=None) -> dict:
    """Forward closed shadow trades — reported separately, NOT scored
    against the baseline (shadow skips live gates/risk rules)."""
    if ledger is None:
        ledger = load_ledger()
    done = [e for e in ledger.get("entries", [])
            if e.get("forward") and e.get("status") in ("closed", "expired")]
    return {"trades": len(done),
            "net_usd": round(sum(e.get("pnl_usd") or 0 for e in done), 2)}


def _trade_at(day, bars, bar, direction, settings):
    sign = 1.0 if direction == "LONG" else -1.0
    tick = float(FUTURE_TICK.get("MNQ", 0.25))
    ref = bar["close"]
    entry_price = ref + sign * SLIPPAGE_TICKS * tick
    opened = bar["time"] + timedelta(seconds=30)
    entry = {
        "id": f"rand-{day}-{opened:%H%M%S}-{direction}",
        "forward": True, "date_ct": day,
        "opened_at_ct": opened.isoformat(),
        "symbol": "QQQ", "root": "MNQ", "direction": direction,
        "ref_price": ref, "entry_price": round(entry_price, 4),
        "tick": tick,
        "assumptions": {
            "completed_bars_only": True, "entry_minute_stop_only": True,
            "slippage_ticks": SLIPPAGE_TICKS,
            "commission_per_contract_side": COMMISSION_PER_CONTRACT_SIDE,
            "trail_pct": settings["TRAIL_PCT"],
            "risk_rules_modeled": "one-position+cooldown+2-strike+kill",
        },
        "multiplier": float(FUTURE_MULTIPLIER.get("MNQ", 2.0)),
        "bracket": _bracket(direction, entry_price, settings),
        "status": "open", "remaining": 3, "legs": [],
        "runner_extreme": None, "last_bar_ct": None, "last_close": None,
    }
    resolve_entry(entry, [b for b in bars if b["time"] >= bar["time"]],
                  datetime.fromisoformat(day).replace(
                      hour=15, minute=5, tzinfo=CT))
    if entry.get("status") not in ("closed", "expired"):
        return None
    entry["_close_stamp"] = max(
        (leg.get("time_ct") or "" for leg in entry["legs"]), default="")
    return entry


def run_baseline(days, actual, leg="MR", trials=2000,
                 seed=DEFAULT_SEED) -> dict:
    """Random-entry trials matched to one leg's journal actual.

    Same days, same trades/day, same long/short sequence as the
    actual; random entry times in the leg's windows; leg bracket;
    one position, cooldown, 2-strike, $750 kill simulated. Refuses
    percentile/verdict under MIN_ACTUAL_TRADES actual trades, and
    refuses outright if bars for an actual day are missing (no
    substituting other days).
    """
    spec = LEGS[leg]
    actual_days = actual.get("days") or {}
    missing = [d for d in sorted(actual_days)
               if not any(_in_windows(b["time"], spec["windows"])
                          for b in days.get(d, []))]
    if missing:
        return {"leg": leg, "error":
                f"no {spec['label']} window bars on disk for actual "
                f"trade day(s) {', '.join(missing)} — baseline refuses "
                "to substitute other days"}
    if not actual_days:
        return {"leg": leg, "error":
                f"no closed journal {spec['label']} trades yet — "
                "nothing to compare (n=0, insufficient sample)"}
    rng = random.Random(seed)
    candidates = {day: [b for b in days[day]
                        if _in_windows(b["time"], spec["windows"])]
                  for day in actual_days}
    trial_nets, pooled = [], []
    skipped = {"open": 0, "kill": 0, "strike": 0, "cooldown": 0}
    for _ in range(int(trials)):
        net = 0.0
        for day in sorted(actual_days):
            bars, pool = days[day], candidates[day]
            open_until = ""
            earliest = ""  # cooldown gate (ISO stamp)
            day_pnl = 0.0
            loss_streak = {"LONG": 0, "SHORT": 0}
            blocked = set()
            for direction in actual_days[day]:
                if day_pnl <= -DAILY_LOSS_KILL_USD:
                    skipped["kill"] += 1
                    continue
                if direction in blocked:
                    skipped["strike"] += 1
                    continue
                # Draw only from bars satisfying flat-before-entry and
                # cooldown; count how much of the window they exclude.
                gate = max(open_until, earliest)
                eligible = [b for b in pool
                            if b["time"].isoformat() >= gate]
                if gate:
                    skipped["open" if open_until >= earliest
                            else "cooldown"] += len(pool) - len(eligible)
                trade = None
                for _attempt in range(40):
                    if not eligible:
                        break
                    bar = rng.choice(eligible)
                    trade = _trade_at(day, bars, bar, direction,
                                      spec["settings"])
                    if trade is not None:
                        break
                if trade is None:
                    continue
                close_stamp = trade["_close_stamp"]
                open_until = close_stamp
                cooldown = (COOLDOWN_WIN_MINUTES if trade["pnl_usd"] > 0
                            else COOLDOWN_LOSS_MINUTES)
                if close_stamp:
                    earliest = (datetime.fromisoformat(close_stamp)
                                + timedelta(minutes=cooldown)).isoformat()
                day_pnl += trade["pnl_usd"]
                net += trade["pnl_usd"]
                pooled.append(trade["pnl_usd"])
                if trade["pnl_usd"] < 0:
                    loss_streak[direction] += 1
                    if loss_streak[direction] >= 2:
                        blocked.add(direction)
                else:
                    loss_streak[direction] = 0
        trial_nets.append(round(net, 2))
    trial_nets.sort()
    wins = [p for p in pooled if p > 0]
    losses = [p for p in pooled if p < 0]

    def pct(q):
        return trial_nets[min(len(trial_nets) - 1,
                              max(0, int(q * len(trial_nets))))]

    n_actual = int(actual.get("trades") or 0)
    result = {
        "leg": leg, "seed": seed, "trials": len(trial_nets),
        "actual_trades": n_actual,
        "actual_days": len(actual_days),
        "actual_net_usd": round(float(actual.get("net_usd") or 0), 2),
        "pooled_trades": len(pooled),
        "per_trade_mean_usd": round(statistics.fmean(pooled), 2) if pooled else None,
        "per_trade_median_usd": round(statistics.median(pooled), 2) if pooled else None,
        "per_trade_win_rate": round(len(wins) / len(pooled), 4) if pooled else None,
        "per_trade_profit_factor": (
            round(sum(wins) / -sum(losses), 4) if losses else None),
        "trial_net_mean_usd": round(statistics.fmean(trial_nets), 2),
        "trial_net_median_usd": round(statistics.median(trial_nets), 2),
        "trial_net_p5_usd": pct(0.05), "trial_net_p25_usd": pct(0.25),
        "trial_net_p75_usd": pct(0.75), "trial_net_p95_usd": pct(0.95),
        "skipped": skipped,
        "insufficient_sample": n_actual < MIN_ACTUAL_TRADES,
    }
    if not result["insufficient_sample"]:
        actual_net = result["actual_net_usd"]
        result["actual_percentile"] = round(
            100.0 * sum(1 for n in trial_nets if n < actual_net)
            / len(trial_nets), 1)
        result["trials_beating_actual_pct"] = round(
            100.0 * sum(1 for n in trial_nets if n > actual_net)
            / len(trial_nets), 1)
        result["verdict"] = ("PASS >75th percentile"
                             if result["actual_percentile"] > 75
                             else "FAIL <=75th percentile")
    return result


def format_report(result: dict, shadow: dict | None = None) -> str:
    spec = LEGS[result["leg"]]
    head = (f"Random-entry baseline [{spec['label']}] vs paper journal "
            f"actual (MNQ, leg windows, matched days/trades-per-day/"
            f"long-short sequence, {spec['bracket_text']}, 1-tick "
            f"slippage, $0.62/contract/side, seed {result.get('seed', DEFAULT_SEED)})")
    if result.get("error"):
        return f"{head}\n{result['error']}"
    lines = [
        head,
        f"Actual: {result['actual_trades']} closed journal trade(s) over "
        f"{result['actual_days']} day(s), net ${result['actual_net_usd']:+.2f} "
        "after commissions.",
        f"Trials: {result['trials']} matched replays "
        f"({result['pooled_trades']} pooled random trades; entries "
        f"blocked 2-strike {result['skipped']['strike']}, after $750 "
        f"kill {result['skipped']['kill']}; window bars excluded by "
        f"open/cooldown gates {result['skipped']['open'] + result['skipped']['cooldown']})",
        f"Per random trade: mean ${result['per_trade_mean_usd']:+.2f} "
        f"median ${result['per_trade_median_usd']:+.2f} "
        f"win {result['per_trade_win_rate'] * 100:.1f}% "
        f"PF {result['per_trade_profit_factor']}",
        f"Trial net: mean ${result['trial_net_mean_usd']:+.2f} "
        f"median ${result['trial_net_median_usd']:+.2f} "
        f"p5 ${result['trial_net_p5_usd']:+.2f} "
        f"p25 ${result['trial_net_p25_usd']:+.2f} "
        f"p75 ${result['trial_net_p75_usd']:+.2f} "
        f"p95 ${result['trial_net_p95_usd']:+.2f}",
    ]
    if result["insufficient_sample"]:
        lines.append(
            f"INSUFFICIENT SAMPLE: n={result['actual_trades']} actual "
            f"trades < {MIN_ACTUAL_TRADES} pre-registered minimum — "
            "no percentile, no verdict. Extend the forward test.")
    else:
        lines.append(
            f"Actual sits at the {result['actual_percentile']:.1f}th "
            f"percentile of random trials; "
            f"{result['trials_beating_actual_pct']:.1f}% of random "
            f"trials beat it. Verdict: {result['verdict']} "
            "(pre-registered bar, AGENTS.md).")
    if shadow is not None:
        lines.append(
            f"Shadow ledger (separate, not scored): {shadow['trades']} "
            f"forward closed, net ${shadow['net_usd']:+.2f} — confluence-"
            "slice evidence only.")
    lines.append(
        "Simulated both sides: one position, cooldown 5m win/20m loss, "
        "2-strike lockout, $750 daily kill. Not simulated: ADX/ATR/"
        "active-symbol gates, basket rank (actual passed them, random "
        "entries are not gate-filtered).")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--leg", choices=["MR", "TREND_DONCHIAN", "both"],
                        default="both")
    parser.add_argument("--trials", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--archive-today", action="store_true",
                        help="archive intraday_bars.json, then report")
    args = parser.parse_args(argv)
    if args.archive_today:
        archived = archive_intraday_bars()
        print(f"Archived: {archived}" if archived else "Archive failed")
    days = load_mnq_bars()
    actuals = journal_actuals()
    shadow = shadow_actual()
    legs = list(LEGS) if args.leg == "both" else [args.leg]
    exit_code = 0
    for leg in legs:
        result = run_baseline(days, actuals[leg], leg=leg,
                              trials=args.trials, seed=args.seed)
        print(format_report(result, shadow if leg == "MR" else None))
        print()
        if result.get("error"):
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
