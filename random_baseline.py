"""Random-entry baseline vs REAL paper journal trades, per leg.

2026-12-24 audits, rounds 3-7. An opposite-direction twin is not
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
  stop 0.30% TP1 +0.15% TP2 +0.30% runner trail 0.12% after TP2; Donchian
  window 08:50-14:55 CT (08:30-08:50 opening blackout applies to
  both legs live), stop 0.40% TP1 +0.30% TP2 +0.60% runner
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
  gate-filtered. Gate effect (round 7): the archive stores only 1m
  OHLC (no ADX15/ATR15/basket fields), and recomputing ADX/ATR from
  a single archived day would not match live multi-day warmup, so
  gates are NOT faked. Expected bias direction: MR gates select
  ranging-but-moving tape (ADX15<25, ATR15%>=0.15) and Donchian
  gates select trending tape; ungated random entries include tape
  where each leg's bracket does worse, and basket ranking picks
  the best setup while random picks none — so the random side is
  expected to look worse than a gate-matched random side, biasing
  the actual's percentile UPWARD (flattering), size unknown.
  Round 8 pre-registers a margin for that bias instead of just
  labeling it: PASS only above the 90th percentile, 75th-90th =
  INCONCLUSIVE (extend), below 75th = FAIL. Round 9: live gate
  state (ADX15/ATR15%/basket, archived daily from round 8 as
  ``gate_state`` in bars_archive files + gate_state_today.json)
  is now READ: when gate_state covers every actual day, random
  entries are drawn only from gate-passing bars (MR: ADX15<25
  and ATR15%>=0.15; Donchian: TRENDING tape ADX15>=30,
  0.15<=ATR15%<=0.75, trend UP/DOWN — the live leg gates;
  basket-rank still cannot apply to a random entry). Missing
  coverage or an empty gate-passing pool falls back to ungated
  draws, labeled with the reason in every report. The round-8
  margin applies in BOTH modes until the Jan 13 rules say
  otherwise. Active-symbol has no effect (MNQ-only both sides).
- Consistency (round 7): verdict refused when the per-trade P&L
  list length != actual trade count (one +$500 entry claiming
  trades=30 must not score), when sum(per-trade) != net, or when
  matched day directions != trade count. Only days that actually
  had trades count toward the 10-day minimum — empty day entries
  do not pad it.
- Percentile/verdict refused under 30 actual closed trades OR
  under 10 distinct actual days per leg (pre-registered minimums,
  AGENTS.md, enforced in code round 6): the report prints n/days
  and "insufficient sample" instead. $0 on zero trades is not the
  100th percentile of anything.
- Verdict is per-trade expectancy (round 6), not trial totals:
  actual average net $/trade after costs (and actual profit
  factor) vs the random side, percentile built from each trial's
  OWN average net $/trade — a pooled set of every random trade is
  far too narrow. Trial totals shrink toward zero when risk rules
  block entries, which flatters the actual; per-trade averages do
  not. Risk rules still filter the random side exactly as live.
- Blocked random entries are retried, not dropped (round 5):
  dropping trades blocked by cooldown/open-position shrinks the
  random sample and flatters the actual. A drawn entry blocked by
  an open position or cooldown shifts to a random allowed bar
  same day (round 6: random, not the first open bar, so retried
  entries do not bunch up right when a cooldown ends). Kill and
  2-strike are day-terminal live (no allowed time remains that
  day), and a runner held to the 15:05 expiry blocks later
  entries under flat-before-reentry, so a day with several actual
  trades may truly not fit that many random trades; those count
  as unplaced. Placed/intended ratio is reported for information
  only — with an expectancy verdict the trade count no longer
  gates the comparison (round 5's 95% placement refusal would
  refuse almost any leg trading more than once a day).

Baseline method FROZEN 2026-12-24 (rounds 7-9) until the Jan 13
review, except re-pinning the seeded test on real archived MNQ
session bars + real journal trades at the default 2000 trials
once those exist. Pinned synthetic numbers prove only that the
arithmetic is deterministic — the pinned actual is invented and
the bars are sine waves; they are NOT evidence the baseline
discriminates (round 7: same actual on random-walk data fails
both legs).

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
import bisect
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
MIN_ACTUAL_DAYS = 10
# Round 8 gate-bias margin: gates not applied to random entries
# bias the actual percentile upward, size unknown, so PASS needs
# >90th percentile; 75th-90th is inconclusive (extend), <75 FAIL.
PASS_PERCENTILE = 90.0
INCONCLUSIVE_PERCENTILE = 75.0
COOLDOWN_WIN_MINUTES = 5
COOLDOWN_LOSS_MINUTES = 20

LEGS = {
    "MR": {
        "label": "MR (TTF)",
        "windows": ((dtime(8, 50), dtime(11, 30)),
                    (dtime(13, 30), dtime(14, 45))),
        "settings": {"STOP_LOSS_PCT": 0.30, "TAKE_PROFIT_PCT": 0.30,
                     "TRAIL_PCT": 0.12},
        "bracket_text": "stop 0.30% TP1 +0.15% TP2 +0.30% runner trail 0.12% after TP2",
        # Live MR gates (settings 2026-12-24): ADX chop gate +
        # ATR15% floor, both fail closed on missing values.
        "gate_text": "ADX15<25 and ATR15%>=0.15",
    },
    "TREND_DONCHIAN": {
        "label": "Donchian",
        # 08:50 start: live opening blackout 08:30-08:50 CT applies
        # to Donchian too (trader.py guardrail, both legs).
        "windows": ((dtime(8, 50), dtime(14, 55)),),
        "settings": {"STOP_LOSS_PCT": 0.40, "TAKE_PROFIT_PCT": 0.60,
                     "TRAIL_PCT": 0.30},
        "bracket_text": "stop 0.40% TP1 +0.30% TP2 +0.60% runner trail 0.30%",
        # Live Donchian proof: TRENDING regime (ATR15% 0.15-0.75,
        # ADX15>=25) tightened to TREND_ADX_MIN=30, trend aligned.
        "gate_text": "ADX15>=30, 0.15<=ATR15%<=0.75, trend UP/DOWN",
    },
}


def _in_windows(moment: datetime, windows) -> bool:
    clock = moment.timetz().replace(tzinfo=None)
    return any(start <= clock <= end for start, end in windows)


ARCHIVE_DIR = ROOT / "bars_archive"
GATE_STATE_PATH = ROOT / "gate_state_today.json"


def _finite_or_none(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return round(number, 4) if number == number and abs(number) != float("inf") else None


def build_gate_snapshot(rows, basket=None, now=None) -> dict:
    """One minute of live gate state (round 8): per-symbol ADX15 /
    ATR15% / trend15 plus basket candidates with rank/score, so a
    future baseline can draw random entries only from gate-passing
    bars instead of relying on the percentile margin alone."""
    moment = (now or datetime.now(CT)).astimezone(CT)
    symbols = {}
    for row in rows or []:
        if not isinstance(row, dict) or not row.get("symbol"):
            continue
        symbols[str(row["symbol"])] = {
            "adx15": _finite_or_none(row.get("adx15")),
            "atr15_pct": _finite_or_none(row.get("atr15_pct")),
            "trend15": row.get("trend15") if row.get("trend15") in ("UP", "DOWN") else None,
        }
    basket_rows = []
    for item in basket or []:
        if not isinstance(item, dict) or not item.get("symbol"):
            continue
        basket_rows.append({
            "rank": item.get("rank"),
            "symbol": str(item["symbol"]),
            "direction": item.get("direction"),
            "score": _finite_or_none(item.get("score")),
            "selected": bool(item.get("selected")),
        })
    return {"time_ct": moment.replace(second=0, microsecond=0).isoformat(),
            "symbols": symbols, "basket": basket_rows}


def record_gate_state(rows, basket=None, now=None, path=None) -> Path | None:
    """Upsert this minute's gate snapshot into gate_state_today.json
    (reset on date change). Log-only; caller wraps best-effort so a
    failure never breaks scanning/trading."""
    snapshot = build_gate_snapshot(rows, basket=basket, now=now)
    day = snapshot["time_ct"][:10]
    target = Path(path) if path else GATE_STATE_PATH
    try:
        raw = json.loads(target.read_text())
        if not isinstance(raw, dict) or raw.get("date") != day:
            raw = {"date": day, "gate_state": []}
    except (OSError, ValueError):
        raw = {"date": day, "gate_state": []}
    snapshots = [s for s in raw.get("gate_state") or []
                 if isinstance(s, dict) and s.get("time_ct") != snapshot["time_ct"]]
    snapshots.append(snapshot)
    snapshots.sort(key=lambda s: s["time_ct"])
    raw["gate_state"] = snapshots
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(raw))
    tmp.replace(target)
    return target


def archive_intraday_bars(source=None, archive_dir=None,
                          gate_state_source=None) -> Path | None:
    """Copy today's intraday_bars.json into bars_archive/<date>.json,
    merging the day's archived live gate state (round 8) as
    ``gate_state`` when gate_state_today.json matches the bar date.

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
    gate_path = Path(gate_state_source) if gate_state_source else GATE_STATE_PATH
    try:
        gate_raw = json.loads(gate_path.read_text())
        if isinstance(gate_raw, dict) and gate_raw.get("date") == day \
                and isinstance(gate_raw.get("gate_state"), list):
            raw["gate_state"] = gate_raw["gate_state"]
    except (OSError, ValueError):
        pass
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


def load_gate_state(paths=None) -> dict[str, list[dict]]:
    """Archived live gate snapshots grouped by CT date (round 9).

    Sources: ``gate_state`` merged into bars_archive/<date>.json
    plus today's gate_state_today.json. Returns {} when nothing
    usable is on disk — caller falls back to ungated, labeled.
    """
    if paths is None:
        paths = []
        if ARCHIVE_DIR.is_dir():
            paths += sorted(ARCHIVE_DIR.glob("*.json"))
        paths.append(GATE_STATE_PATH)
    by_day: dict[str, dict[str, dict]] = {}
    for path in paths:
        try:
            raw = json.loads(Path(path).read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(raw, dict):
            continue
        snapshots = raw.get("gate_state")
        if not isinstance(snapshots, list):
            continue
        for snap in snapshots:
            if not isinstance(snap, dict) or not snap.get("time_ct"):
                continue
            try:
                stamp = datetime.fromisoformat(str(snap["time_ct"]))
            except ValueError:
                continue
            day = stamp.astimezone(CT).date().isoformat()
            by_day.setdefault(day, {})[stamp.astimezone(CT).isoformat()] = snap
    return {day: [snaps[key] for key in sorted(snaps)]
            for day, snaps in by_day.items() if snaps}


def gate_passes(leg: str, row) -> bool:
    """Live leg gate on one archived QQQ/MNQ gate-state row.

    Missing values fail closed, exactly like live. Basket-rank is
    not a bar property and is never applied here.
    """
    if not isinstance(row, dict):
        return False
    adx = _finite_or_none(row.get("adx15"))
    atr = _finite_or_none(row.get("atr15_pct"))
    if adx is None or atr is None:
        return False
    if leg == "MR":
        return adx < 25.0 and atr >= 0.15
    return (adx >= 30.0 and 0.15 <= atr <= 0.75
            and row.get("trend15") in ("UP", "DOWN"))


# A gate snapshot older than this does not describe the bar:
# ADX15/ATR15% come from completed 15m buckets, so 15m is the
# natural staleness cap. Older = missing = bar excluded (live
# fails closed on missing gate values).
GATE_SNAPSHOT_MAX_AGE = timedelta(minutes=15)


def _gate_restricted_candidates(leg, actual_days, window_candidates,
                                gate_state):
    """Restrict candidate bars to gate-passing minutes.

    Returns (candidates, gate_effect). Gate-restricted only when
    gate_state covers EVERY actual day and every day keeps a
    non-empty pool; otherwise ungated window candidates with the
    fallback reason labeled (never mix modes across days).
    """
    spec = LEGS[leg]
    total_window = sum(len(v) for v in window_candidates.values())
    base = {
        "gate_text": spec["gate_text"],
        "not_applied": ["basket_rank"],
        "active_symbol_effect": "none (MNQ-only both sides)",
        "margin_applies": True,
        "window_candidate_bars": total_window,
        "actual_days": len(actual_days),
    }
    if not gate_state:
        return window_candidates, {**base,
            "mode": "ungated_fallback",
            "gates_applied_to_random": False,
            "gate_days_covered": 0,
            "gate_passing_bars": None,
            "fallback_reason": "no archived gate_state on disk",
            "expected_bias": "actual percentile biased upward "
                             "(flattering), size unknown; round-8 "
                             "margin: PASS only >90th percentile, "
                             "75th-90th inconclusive/extend"}
    covered = [d for d in actual_days if gate_state.get(d)]
    if len(covered) != len(actual_days):
        missing = sorted(set(actual_days) - set(covered))
        return window_candidates, {**base,
            "mode": "ungated_fallback",
            "gates_applied_to_random": False,
            "gate_days_covered": len(covered),
            "gate_passing_bars": None,
            "fallback_reason": "no gate_state for actual day(s) "
                               + ", ".join(missing),
            "expected_bias": "actual percentile biased upward "
                             "(flattering), size unknown; round-8 "
                             "margin: PASS only >90th percentile, "
                             "75th-90th inconclusive/extend"}
    restricted = {}
    for day in actual_days:
        snaps = []
        for snap in gate_state[day]:
            try:
                stamp = datetime.fromisoformat(
                    str(snap["time_ct"])).astimezone(CT)
            except (KeyError, TypeError, ValueError):
                continue
            symbols = snap.get("symbols") or {}
            snaps.append((stamp, symbols.get("QQQ")
                          or symbols.get("MNQ")))
        snaps.sort(key=lambda s: s[0])
        stamps = [s[0] for s in snaps]
        pool = []
        for bar in window_candidates[day]:
            idx = bisect.bisect_right(stamps, bar["time"]) - 1
            if idx < 0 or bar["time"] - stamps[idx] > GATE_SNAPSHOT_MAX_AGE:
                continue
            if gate_passes(leg, snaps[idx][1]):
                pool.append(bar)
        restricted[day] = pool
    empty = sorted(d for d, pool in restricted.items() if not pool)
    if empty:
        return window_candidates, {**base,
            "mode": "ungated_fallback",
            "gates_applied_to_random": False,
            "gate_days_covered": len(covered),
            "gate_passing_bars": sum(len(v) for v in restricted.values()),
            "fallback_reason": "no gate-passing bars in leg windows "
                               "on actual day(s) " + ", ".join(empty),
            "expected_bias": "actual percentile biased upward "
                             "(flattering), size unknown; round-8 "
                             "margin: PASS only >90th percentile, "
                             "75th-90th inconclusive/extend"}
    return restricted, {**base,
        "mode": "gate_restricted",
        "gates_applied_to_random": True,
        "gate_days_covered": len(covered),
        "gate_passing_bars": sum(len(v) for v in restricted.values()),
        "fallback_reason": None,
        "expected_bias": "ADX/ATR gates matched to live; basket-rank "
                         "still not applied (random entry has no "
                         "setup to rank), residual bias upward, size "
                         "unknown; round-8 margin still applies "
                         "until Jan 13: PASS only >90th percentile, "
                         "75th-90th inconclusive/extend"}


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
    """Closed paper journal trades per leg: count, net, per-trade
    net list (expectancy/PF), day->directions.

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
            leg, {"leg": leg, "source": "paper journal", "trades": 0,
                  "net_usd": 0.0, "pnls": [], "days": {}})
        bucket["trades"] += 1
        net = _trade_net_usd(trade)
        bucket["pnls"].append(net)
        bucket["net_usd"] = round(bucket["net_usd"] + net, 2)
        # Side sequence must follow entry-time order, not journal
        # file order (round 5); sorted below.
        bucket["days"].setdefault(day, []).append((entered, direction))
    for bucket in actuals.values():
        bucket["days"] = {
            day: [direction for _, direction in sorted(entries)]
            for day, entries in bucket["days"].items()}
    for leg in LEGS:
        actuals.setdefault(leg, {"leg": leg, "source": "paper journal",
                                 "trades": 0, "net_usd": 0.0,
                                 "pnls": [], "days": {}})
    return actuals


def shadow_actual(ledger=None, min_aligned=None,
                  gate_passing=False) -> dict:
    """Forward closed shadow trades as a baseline-ready actual.

    Reported separately, never pooled with live and never the
    headline actual (shadow skips live risk rules). Round 8: returns
    the full actual shape (per-trade P&L list, day -> side sequence
    in entry-time order) so the pre-registered 2/3-loosening
    baseline can actually run on the shadow slice — count+net alone
    was refused by the consistency checks. ``min_aligned=2`` selects
    the would-pass-2/3 slice; ``gate_passing=True`` keeps only
    entries whose ADX/ATR/active-symbol gates all passed.
    """
    if ledger is None:
        ledger = load_ledger()
    rows = []
    for entry in ledger.get("entries", []):
        if not entry.get("forward") \
                or entry.get("status") not in ("closed", "expired"):
            continue
        if min_aligned is not None \
                and int(entry.get("aligned_count") or 0) < min_aligned:
            continue
        if gate_passing and not all((entry.get("gates") or {}).values()):
            continue
        direction = str(entry.get("direction") or "").upper()
        if direction not in ("LONG", "SHORT") \
                or entry.get("pnl_usd") is None:
            continue
        try:
            opened = datetime.fromisoformat(str(entry["opened_at_ct"]))
        except (KeyError, TypeError, ValueError):
            continue
        day = str(entry.get("date_ct") or
                  opened.astimezone(CT).date().isoformat())[:10]
        rows.append((opened, day, direction, round(float(entry["pnl_usd"]), 2)))
    rows.sort(key=lambda r: r[0])
    days: dict[str, list[str]] = {}
    for _opened, day, direction, _pnl in rows:
        days.setdefault(day, []).append(direction)
    label = "shadow ledger"
    if min_aligned is not None:
        label += f" >={min_aligned}/3 slice"
    if gate_passing:
        label += " gate-passing"
    return {"leg": "MR", "source": label + " (labeled shadow evidence)",
            "trades": len(rows),
            "net_usd": round(sum(r[3] for r in rows), 2),
            "pnls": [r[3] for r in rows], "days": days}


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


def _simulate_day(day, bars, pool, directions, settings, rng):
    """One random schedule for one day. Returns (pnls, skipped,
    shifted): pnls of placed trades in sequence order; skipped
    counts intended trades that could not place, by reason (kill /
    strike are day-terminal live; open/cooldown means no allowed
    bar remained that day); shifted counts drawn entries retried
    at a random allowed bar (seeded rng, round 6 — first-open-bar
    retries bunch entries right when a cooldown ends)."""
    pnls = []
    skipped = {"open": 0, "kill": 0, "strike": 0, "cooldown": 0}
    shifted = 0
    open_until = ""
    earliest = ""  # cooldown gate (ISO stamp)
    day_pnl = 0.0
    loss_streak = {"LONG": 0, "SHORT": 0}
    blocked_dirs = set()
    for direction in directions:
        if day_pnl <= -DAILY_LOSS_KILL_USD:
            skipped["kill"] += 1
            continue
        if direction in blocked_dirs:
            skipped["strike"] += 1
            continue
        gate = max(open_until, earliest)
        bar = rng.choice(pool)
        if bar["time"].isoformat() < gate:
            # Retry at a random allowed bar same day instead of
            # dropping the trade (not eligible[0]: first-open-bar
            # retries bunch up right when a cooldown ends).
            shifted += 1
            eligible = [b for b in pool
                        if b["time"].isoformat() >= gate]
            if not eligible:
                skipped["open" if open_until >= earliest
                        else "cooldown"] += 1
                continue
            bar = rng.choice(eligible)
        trade = _trade_at(day, bars, bar, direction, settings)
        attempts = 0
        while trade is None and attempts < 40:
            attempts += 1
            eligible = [b for b in pool
                        if b["time"].isoformat() >= gate]
            if not eligible:
                break
            trade = _trade_at(day, bars, rng.choice(eligible),
                              direction, settings)
        if trade is None:
            skipped["open"] += 1
            continue
        close_stamp = trade["_close_stamp"]
        open_until = close_stamp
        cooldown = (COOLDOWN_WIN_MINUTES if trade["pnl_usd"] > 0
                    else COOLDOWN_LOSS_MINUTES)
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


def _profit_factor(pnls):
    """Gross wins / gross losses; None with no losses (undefined,
    never faked as a big number)."""
    wins = sum(p for p in pnls if p > 0)
    losses = -sum(p for p in pnls if p < 0)
    return round(wins / losses, 4) if losses else None


def run_baseline(days, actual, leg="MR", trials=2000,
                 seed=DEFAULT_SEED, gate_state=None) -> dict:
    """Random-entry trials matched to one leg's journal actual.

    Same days, same trades/day, same long/short sequence as the
    actual; random entry times in the leg's windows; leg bracket;
    one position, cooldown, 2-strike, $750 kill simulated. Blocked
    entries retry at a random allowed bar same day (see module
    docstring). Verdict is per-trade expectancy: actual average
    net $/trade vs each trial's own average (percentile), actual
    PF reported against the trial PF distribution; placement is
    information only. Refuses percentile/verdict under
    MIN_ACTUAL_TRADES actual trades or MIN_ACTUAL_DAYS distinct
    actual days, and refuses outright if bars for an actual day
    are missing (no substituting other days).
    """
    spec = LEGS[leg]
    # Only days that actually had trades count (round 7): empty
    # day entries must not pad the 10-day minimum.
    actual_days = {d: dirs for d, dirs in
                   (actual.get("days") or {}).items() if dirs}
    n_actual = int(actual.get("trades") or 0)
    actual_pnls = [float(p) for p in actual.get("pnls") or []]
    matched = sum(len(v) for v in actual_days.values())
    if n_actual and (len(actual_pnls) != n_actual
                     or matched != n_actual
                     or abs(sum(actual_pnls)
                            - float(actual.get("net_usd") or 0)) > 0.51):
        return {"leg": leg,
                "actual_source": actual.get("source") or "paper journal",
                "error":
                f"inconsistent actual for {spec['label']}: trades="
                f"{n_actual} but per-trade P&L entries="
                f"{len(actual_pnls)} (sum ${sum(actual_pnls):+.2f} vs "
                f"net ${float(actual.get('net_usd') or 0):+.2f}), "
                f"matched day directions={matched} — baseline "
                "refuses to score inconsistent input"}
    missing = [d for d in sorted(actual_days)
               if not any(_in_windows(b["time"], spec["windows"])
                          for b in days.get(d, []))]
    if missing:
        return {"leg": leg,
                "actual_source": actual.get("source") or "paper journal",
                "error":
                f"no {spec['label']} window bars on disk for actual "
                f"trade day(s) {', '.join(missing)} — baseline refuses "
                "to substitute other days"}
    if not actual_days:
        source = str(actual.get("source") or "paper journal")
        kind = "shadow" if "shadow" in source else "journal"
        return {"leg": leg,
                "actual_source": actual.get("source") or "paper journal",
                "error":
                f"no closed {kind} {spec['label']} trades yet — "
                "nothing to compare (n=0, insufficient sample)"}
    rng = random.Random(seed)
    window_candidates = {day: [b for b in days[day]
                               if _in_windows(b["time"], spec["windows"])]
                         for day in actual_days}
    candidates, gate_effect = _gate_restricted_candidates(
        leg, actual_days, window_candidates, gate_state)
    trial_nets, trial_avgs, trial_pfs, pooled = [], [], [], []
    skipped = {"open": 0, "kill": 0, "strike": 0, "cooldown": 0}
    intended_per_trial = sum(len(v) for v in actual_days.values())
    shifted_total = 0
    for _ in range(int(trials)):
        trial_pnls = []
        for day in sorted(actual_days):
            pnls, day_skipped, shifted = _simulate_day(
                day, days[day], candidates[day], actual_days[day],
                spec["settings"], rng)
            for key in skipped:
                skipped[key] += day_skipped[key]
            shifted_total += shifted
            trial_pnls.extend(pnls)
        pooled.extend(trial_pnls)
        trial_nets.append(round(sum(trial_pnls), 2))
        if trial_pnls:
            # Each trial's OWN average — the expectancy percentile
            # is built from these, never from the pooled set
            # (pooled is far too narrow).
            trial_avgs.append(statistics.fmean(trial_pnls))
            pf = _profit_factor(trial_pnls)
            if pf is not None:
                trial_pfs.append(pf)
    intended_trades = intended_per_trial * int(trials)
    placement_ratio = (len(pooled) / intended_trades
                       if intended_trades else 0.0)
    trial_nets.sort()
    trial_avgs.sort()
    trial_pfs.sort()
    wins = [p for p in pooled if p > 0]

    def pct(sorted_vals, q):
        if not sorted_vals:
            return None
        return sorted_vals[min(len(sorted_vals) - 1,
                               max(0, int(q * len(sorted_vals))))]

    n_days = len(actual_days)
    actual_net = round(float(actual.get("net_usd") or 0), 2)
    actual_avg = (round(statistics.fmean(actual_pnls), 2)
                  if actual_pnls else
                  round(actual_net / n_actual, 2) if n_actual else None)
    result = {
        "leg": leg, "seed": seed, "trials": len(trial_nets),
        "trials_with_trades": len(trial_avgs),
        "actual_trades": n_actual,
        "actual_days": n_days,
        "actual_net_usd": actual_net,
        "actual_per_trade_mean_usd": actual_avg,
        "actual_profit_factor": _profit_factor(actual_pnls),
        "actual_win_rate": (
            round(sum(1 for p in actual_pnls if p > 0)
                  / len(actual_pnls), 4) if actual_pnls else None),
        "pooled_trades": len(pooled),
        "intended_trades": intended_trades,
        "placement_ratio": round(placement_ratio, 4),
        "entries_shifted": shifted_total,
        "per_trade_mean_usd": round(statistics.fmean(pooled), 2) if pooled else None,
        "per_trade_median_usd": round(statistics.median(pooled), 2) if pooled else None,
        "per_trade_win_rate": round(len(wins) / len(pooled), 4) if pooled else None,
        "per_trade_profit_factor": _profit_factor(pooled),
        "trial_avg_mean_usd": (
            round(statistics.fmean(trial_avgs), 2) if trial_avgs else None),
        "trial_avg_median_usd": (
            round(statistics.median(trial_avgs), 2) if trial_avgs else None),
        "trial_avg_p5_usd": (
            round(pct(trial_avgs, 0.05), 2) if trial_avgs else None),
        "trial_avg_p25_usd": (
            round(pct(trial_avgs, 0.25), 2) if trial_avgs else None),
        "trial_avg_p75_usd": (
            round(pct(trial_avgs, 0.75), 2) if trial_avgs else None),
        "trial_avg_p95_usd": (
            round(pct(trial_avgs, 0.95), 2) if trial_avgs else None),
        "trial_pf_median": (
            round(statistics.median(trial_pfs), 4) if trial_pfs else None),
        "trial_pf_p75": (
            round(pct(trial_pfs, 0.75), 4) if trial_pfs else None),
        "trial_net_mean_usd": round(statistics.fmean(trial_nets), 2),
        "trial_net_median_usd": round(statistics.median(trial_nets), 2),
        "trial_net_p5_usd": pct(trial_nets, 0.05),
        "trial_net_p25_usd": pct(trial_nets, 0.25),
        "trial_net_p75_usd": pct(trial_nets, 0.75),
        "trial_net_p95_usd": pct(trial_nets, 0.95),
        "skipped": skipped,
        "actual_source": actual.get("source") or "paper journal",
        "insufficient_sample": (n_actual < MIN_ACTUAL_TRADES
                                or n_days < MIN_ACTUAL_DAYS),
        "gate_effect": gate_effect,
    }
    if not result["insufficient_sample"] and trial_avgs \
            and actual_avg is not None:
        result["actual_percentile"] = round(
            100.0 * sum(1 for a in trial_avgs if a < actual_avg)
            / len(trial_avgs), 1)
        result["trials_beating_actual_pct"] = round(
            100.0 * sum(1 for a in trial_avgs if a > actual_avg)
            / len(trial_avgs), 1)
        result["verdict"] = verdict_for_percentile(
            result["actual_percentile"])
    return result


def verdict_for_percentile(percentile: float) -> str:
    """Round-8 gate-bias margin (pre-registered, AGENTS.md): gates
    unapplied to random entries bias the percentile upward by an
    unknown amount, so PASS needs >90th; 75th-90th is inconclusive
    (extend the forward test), below 75th fails."""
    if percentile > PASS_PERCENTILE:
        return "PASS >90th percentile (expectancy, gate-bias margin)"
    if percentile >= INCONCLUSIVE_PERCENTILE:
        return ("INCONCLUSIVE 75th-90th percentile (expectancy) — "
                "extend, gate bias could explain the margin")
    return "FAIL <75th percentile (expectancy)"


def format_report(result: dict, shadow: dict | None = None) -> str:
    spec = LEGS[result["leg"]]
    head = (f"Random-entry baseline [{spec['label']}] vs "
            f"{result.get('actual_source') or 'paper journal'} "
            f"actual (MNQ, leg windows, matched days/trades-per-day/"
            f"long-short sequence, {spec['bracket_text']}, 1-tick "
            f"slippage, $0.62/contract/side, seed {result.get('seed', DEFAULT_SEED)})")
    if result.get("error"):
        return f"{head}\n{result['error']}"
    lines = [
        head,
        f"Actual: {result['actual_trades']} closed trade(s) over "
        f"{result['actual_days']} day(s), net ${result['actual_net_usd']:+.2f} "
        f"after commissions; expectancy "
        f"${result['actual_per_trade_mean_usd']:+.2f}/trade, "
        f"PF {result['actual_profit_factor']}.",
        f"Trials: {result['trials']} matched replays "
        f"(placed {result['pooled_trades']}/{result['intended_trades']} "
        f"intended random trades = {result['placement_ratio'] * 100:.1f}% "
        f"placement, information only; "
        f"{result['entries_shifted']} blocked entries retried at a "
        f"random allowed bar; unplaced: 2-strike "
        f"{result['skipped']['strike']}, after $750 kill "
        f"{result['skipped']['kill']}, no allowed bar left "
        f"{result['skipped']['open'] + result['skipped']['cooldown']})",
        f"Per random trade (pooled, info): mean "
        f"${result['per_trade_mean_usd']:+.2f} "
        f"median ${result['per_trade_median_usd']:+.2f} "
        f"win {result['per_trade_win_rate'] * 100:.1f}% "
        f"PF {result['per_trade_profit_factor']}",
        f"Trial expectancy (each trial's own avg $/trade): mean "
        f"${result['trial_avg_mean_usd']:+.2f} "
        f"median ${result['trial_avg_median_usd']:+.2f} "
        f"p5 ${result['trial_avg_p5_usd']:+.2f} "
        f"p25 ${result['trial_avg_p25_usd']:+.2f} "
        f"p75 ${result['trial_avg_p75_usd']:+.2f} "
        f"p95 ${result['trial_avg_p95_usd']:+.2f}; "
        f"trial PF median {result['trial_pf_median']} "
        f"p75 {result['trial_pf_p75']}",
    ]
    if result["insufficient_sample"]:
        lines.append(
            f"INSUFFICIENT SAMPLE: n={result['actual_trades']} actual "
            f"trades over {result['actual_days']} day(s); minimums "
            f"{MIN_ACTUAL_TRADES} trades and {MIN_ACTUAL_DAYS} days — "
            "no percentile, no verdict. Extend the forward test.")
    elif "actual_percentile" not in result:
        lines.append(
            "No random trial placed a trade — no percentile, "
            "no verdict.")
    else:
        lines.append(
            f"Actual expectancy "
            f"${result['actual_per_trade_mean_usd']:+.2f}/trade sits at "
            f"the {result['actual_percentile']:.1f}th percentile of "
            f"random-trial averages; "
            f"{result['trials_beating_actual_pct']:.1f}% of random "
            f"trials beat it. Verdict: {result['verdict']} "
            "(pre-registered bar, AGENTS.md).")
    if shadow is not None:
        lines.append(
            f"Shadow ledger (separate, not scored): {shadow['trades']} "
            f"forward closed, net ${shadow['net_usd']:+.2f} — confluence-"
            "slice evidence only.")
    gate = result.get("gate_effect") or {}
    if gate.get("mode") == "gate_restricted":
        gate_line = (
            f"Gate effect: random entries GATE-RESTRICTED to "
            f"gate-passing bars from archived gate_state "
            f"({gate['gate_text']}; {gate['gate_passing_bars']}/"
            f"{gate['window_candidate_bars']} window bars passed, "
            f"{gate['gate_days_covered']}/{gate['actual_days']} days "
            "covered). Basket-rank still not applied (random entry "
            "has no setup to rank) — residual bias upward, size "
            "unknown; round-8 margin still applies until Jan 13: "
            "PASS only >90th percentile, 75th-90th "
            "inconclusive/extend.")
    else:
        gate_line = (
            f"Gate effect: UNGATED fallback "
            f"({gate.get('fallback_reason') or 'no gate_state'}; "
            f"gate_state covered {gate.get('gate_days_covered', 0)}/"
            f"{gate.get('actual_days', result['actual_days'])} actual "
            "days) — ADX/ATR/basket-rank gates NOT applied to random "
            "entries (actual passed them), expected to bias the "
            "actual percentile upward, size unknown; round-8 "
            "margin applies: PASS only >90th percentile, 75th-90th "
            "inconclusive/extend.")
    lines.append(
        "Simulated both sides: one position, cooldown 5m win/20m loss, "
        "2-strike lockout, $750 daily kill. " + gate_line
        + " Active-symbol: no effect (MNQ-only).")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--leg", choices=["MR", "TREND_DONCHIAN", "both"],
                        default="both")
    parser.add_argument("--trials", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--shadow-min-aligned", type=int, default=None,
                        help="score the MR shadow slice at >=N/3 "
                             "alignment (gate-passing) instead of "
                             "the paper journal (2/3 loosening test)")
    parser.add_argument("--archive-today", action="store_true",
                        help="archive intraday_bars.json, then report")
    args = parser.parse_args(argv)
    if args.archive_today:
        archived = archive_intraday_bars()
        print(f"Archived: {archived}" if archived else "Archive failed")
    days = load_mnq_bars()
    gate_state = load_gate_state()
    actuals = journal_actuals()
    shadow = shadow_actual()
    if args.shadow_min_aligned is not None:
        actuals["MR"] = shadow_actual(
            min_aligned=args.shadow_min_aligned, gate_passing=True)
        shadow = None
    legs = list(LEGS) if args.leg == "both" else [args.leg]
    exit_code = 0
    for leg in legs:
        result = run_baseline(days, actuals[leg], leg=leg,
                              trials=args.trials, seed=args.seed,
                              gate_state=gate_state)
        print(format_report(result, shadow if leg == "MR" else None))
        print()
        if result.get("error"):
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
