"""Random-entry baseline for the MR shadow ledger (2026-12-24 audit).

An opposite-direction twin is not random: the opposite of a
mean-reversion entry is a momentum entry and mostly mirrors the
original. This baseline instead draws RANDOM entry times inside the
same MR session windows (08:50-11:30, 13:30-14:45 CT), random
direction, same MNQ 3-contract bracket (stop 0.30%, TP1 +0.15%,
TP2 +0.30%, runner on the fixed stop while TRAIL_PCT=0), same costs
(1-tick adverse slippage entry/market exits, $0.62/contract/side),
resolved by the exact shadow-ledger resolver on completed 1m bars —
like with like against shadow actuals.

Risk rules modeled as feasible in a trial: one position at a time
(a random entry drawn while a prior random trade is still open that
day is skipped), entries only inside the session windows, expiry
15:00 CT, and a trial stops taking entries for a day once its
realized day P&L breaches the $750 daily-loss kill. Cooldown /
2-strike / basket rank are signal-dependent and not modeled; the
shadow ledger does not model them either, so the comparison stays
matched. That limitation is printed with every report.

Bars: ``backtest_bars_cache.json`` (multi-day) merged with
``intraday_bars.json`` (today), QQQ/MNQ only. Whatever days are on
disk are the sampling universe — the report states the day count so
a thin cache cannot masquerade as a deep one. Deterministic seed.

CLI::

    ./venv/bin/python random_baseline.py [--trials 2000] [--seed 20261224]
        [--trades-per-trial N]   # default: shadow forward closed count

Each trial draws that many random trades; the distribution of trial
net P&L is compared with the shadow actual net (percentile, share of
trials beating it). Pooled per-trade stats (mean/median/win%/PF)
are reported too.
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
SESSION_WINDOWS = ((dtime(8, 50), dtime(11, 30)), (dtime(13, 30), dtime(14, 45)))
DAILY_LOSS_KILL_USD = 750.0
DEFAULT_SEED = 20261224
SETTINGS = {"STOP_LOSS_PCT": 0.30, "TAKE_PROFIT_PCT": 0.30, "TRAIL_PCT": 0.0}


def _in_window(moment: datetime) -> bool:
    clock = moment.timetz().replace(tzinfo=None)
    return any(start <= clock <= end for start, end in SESSION_WINDOWS)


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
    return {day: bars for day, bars in days.items()
            if any(_in_window(bar["time"]) for bar in bars)}


def _trade_at(day, bars, bar, direction):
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
            "trail_pct": 0.0, "risk_rules_modeled": "partial",
        },
        "multiplier": float(FUTURE_MULTIPLIER.get("MNQ", 2.0)),
        "bracket": _bracket(direction, entry_price, SETTINGS),
        "status": "open", "remaining": 3, "legs": [],
        "runner_extreme": None, "last_bar_ct": None, "last_close": None,
    }
    # Only bars from the entry minute onward can resolve it.
    resolve_entry(entry, [b for b in bars if b["time"] >= bar["time"]],
                  datetime.fromisoformat(day).replace(
                      hour=15, minute=5, tzinfo=CT))
    if entry.get("status") not in ("closed", "expired"):
        return None
    entry["_close_stamp"] = max(
        (leg.get("time_ct") or "" for leg in entry["legs"]), default="")
    return entry


def run_baseline(days, trials=2000, trades_per_trial=30, seed=DEFAULT_SEED,
                 actual_net_usd=None) -> dict:
    """Distribution of random-trial net P&L vs the shadow actual.

    A trial walks simulated days (bar days reshuffled, wrapping) and
    takes random-window entries in time order: one position at a
    time, no new entries after the day breaches the $750 kill.
    """
    if not days:
        return {"error": "no MNQ bars on disk (backtest_bars_cache.json / "
                         "intraday_bars.json / bars_archive empty for QQQ "
                         "session windows)"}
    rng = random.Random(seed)
    candidates = {day: [b for b in bars if _in_window(b["time"])]
                  for day, bars in days.items()}
    trial_nets, pooled = [], []
    skipped_open = skipped_kill = 0
    for _ in range(int(trials)):
        net, taken = 0.0, 0
        while taken < int(trades_per_trial):
            order = sorted(days)
            rng.shuffle(order)
            for day in order:
                if taken >= int(trades_per_trial):
                    break
                bars, pool = days[day], candidates[day]
                if not pool:
                    continue
                draws = sorted(rng.sample(pool, min(4, len(pool))),
                               key=lambda b: b["time"])
                open_until, day_pnl = "", 0.0
                for bar in draws:
                    if taken >= int(trades_per_trial):
                        break
                    if day_pnl <= -DAILY_LOSS_KILL_USD:
                        skipped_kill += 1
                        break
                    if bar["time"].isoformat() < open_until:
                        skipped_open += 1
                        continue
                    trade = _trade_at(day, bars, bar,
                                      rng.choice(("LONG", "SHORT")))
                    if trade is None:
                        continue
                    open_until = trade["_close_stamp"]
                    day_pnl += trade["pnl_usd"]
                    net += trade["pnl_usd"]
                    pooled.append(trade["pnl_usd"])
                    taken += 1
        trial_nets.append(round(net, 2))
    trial_nets.sort()
    wins = [p for p in pooled if p > 0]
    losses = [p for p in pooled if p < 0]

    def pct(q):
        return trial_nets[min(len(trial_nets) - 1,
                              max(0, int(q * len(trial_nets))))]

    result = {
        "seed": seed, "trials": len(trial_nets),
        "trades_per_trial": int(trades_per_trial),
        "bar_days": len(days), "bar_day_range": [min(days), max(days)],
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
        "skipped_while_open": skipped_open, "skipped_after_kill": skipped_kill,
    }
    if actual_net_usd is not None:
        result["actual_net_usd"] = round(float(actual_net_usd), 2)
        result["actual_percentile"] = round(
            100.0 * sum(1 for n in trial_nets if n < actual_net_usd)
            / len(trial_nets), 1)
        result["trials_beating_actual_pct"] = round(
            100.0 * sum(1 for n in trial_nets if n > actual_net_usd)
            / len(trial_nets), 1)
    return result


def shadow_actual(ledger=None) -> dict:
    """Forward closed shadow trades: count + net (the actual to beat)."""
    if ledger is None:
        ledger = load_ledger()
    done = [e for e in ledger.get("entries", [])
            if e.get("forward") and e.get("status") in ("closed", "expired")]
    return {"trades": len(done),
            "net_usd": round(sum(e.get("pnl_usd") or 0 for e in done), 2)}


def format_report(result: dict, actual: dict) -> str:
    if result.get("error"):
        return f"Random-entry baseline: {result['error']}"
    lines = [
        "Random-entry baseline (MNQ, MR session windows 08:50-11:30 / "
        "13:30-14:45 CT, random direction, 3-contract bracket "
        "stop 0.30% TP1 +0.15% TP2 +0.30% runner fixed stop, 1-tick "
        "slippage, $0.62/contract/side, seed "
        f"{result['seed']})",
        f"Bar universe: {result['bar_days']} day(s) "
        f"{result['bar_day_range'][0]}..{result['bar_day_range'][1]} "
        "on disk — thin cache = weak baseline, stated not hidden.",
        f"Trials: {result['trials']} x {result['trades_per_trial']} trades "
        f"({result['pooled_trades']} pooled; skipped while open "
        f"{result['skipped_while_open']}, after $750 day kill "
        f"{result['skipped_after_kill']})",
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
        f"Shadow actual: {actual['trades']} forward closed trade(s), "
        f"net ${actual['net_usd']:+.2f}",
    ]
    if "actual_percentile" in result:
        lines.append(
            f"Actual sits at the {result['actual_percentile']:.1f}th "
            f"percentile of random trials; "
            f"{result['trials_beating_actual_pct']:.1f}% of random trials "
            "beat it. Pre-registered bar (AGENTS.md): >75th percentile.")
    lines.append(
        "Not modeled (either side): cooldown, 2-strike, basket rank, "
        "ADX/ATR/active-symbol gates. One position at a time and the "
        "$750 daily kill ARE modeled in trials.")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--trades-per-trial", type=int, default=None,
                        help="default: shadow forward closed count (min 1)")
    parser.add_argument("--archive-today", action="store_true",
                        help="archive intraday_bars.json, then report")
    args = parser.parse_args(argv)
    if args.archive_today:
        archived = archive_intraday_bars()
        print(f"Archived: {archived}" if archived else "Archive failed")
    actual = shadow_actual()
    per_trial = args.trades_per_trial or max(1, actual["trades"])
    result = run_baseline(load_mnq_bars(), trials=args.trials,
                          trades_per_trial=per_trial, seed=args.seed,
                          actual_net_usd=actual["net_usd"])
    print(format_report(result, actual))
    return 0 if not result.get("error") else 1


if __name__ == "__main__":
    raise SystemExit(main())
