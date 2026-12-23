"""Forward shadow ledger for MR 3-index confluence levels (2026-12-23).

User-approved forward test: log every MR (TTF) signal that clears the
pre-confluence gates (master-entry score, extension/trade-ready, MR
session window) at whatever 3-index alignment it fired with (0/3..3/3),
then resolve a hypothetical 3-contract bracket from subsequent 1m bars.
Live trading is untouched: ``MR_REQUIRE_3INDEX_CONFLUENCE`` still gates
real orders in ``main._trade_alerts``; this module never places orders.

Bracket mirrored from live MR settings: stop ``STOP_LOSS_PCT`` (0.30%),
TP1 1 contract at +0.5x target (+0.15%), TP2 1 at +1.0x target
(+0.30%), runner 1 trailing ``TRAIL_PCT`` after TP2 (live settings run
trail disabled at 0; the shadow uses 0.12% then, per the forward-test
spec, tightening to 0.06% past +0.40% runner profit like the live
runner rule). Documented simplifications vs live fills:

- Entry is the alert reference price (1m close), no slippage/fees.
- 1m bar high/low decides fills; a bar touching both stop and a TP
  fills the stop first (conservative).
- Runner trail checks the extreme from prior bars, then updates it.
- Unresolved shadows expire at 15:00 CT marked to the last bar close.

One shadow per symbol/direction signal episode: repeat cycles while
the signal stays active do not re-log; the episode re-arms only after
the signal clears. State persists in gitignored ``shadow_ledger.json``
so restarts neither duplicate nor lose open shadows. Entries flagged
``forward: false`` are pre-ledger examples, excluded from stats.

Read the results with::

    ./venv/bin/python shadow_ledger.py
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

from config import FUTURE_MULTIPLIER, SYMBOLS
from regime import display_regime

CT = ZoneInfo("America/Chicago")
LEDGER_PATH = Path(__file__).resolve().parent / "shadow_ledger.json"
EXPIRY_CT = dtime(15, 0)
DEFAULT_TRAIL_PCT = 0.12
RUNNER_TIGHTEN_PROFIT_PCT = 0.40
RUNNER_TIGHTEN_TRAIL_PCT = 0.06

log = logging.getLogger("scanner.shadow")


# ---------------------------------------------------------------- state

def _default_path() -> Path:
    # Env override keeps the test suite out of the live ledger.
    override = os.environ.get("HAL_SHADOW_LEDGER_PATH")
    return Path(override) if override else LEDGER_PATH


def load_ledger(path=None) -> dict:
    target = Path(path) if path is not None else _default_path()
    try:
        raw = json.loads(target.read_text())
    except (OSError, ValueError):
        raw = None
    if not isinstance(raw, dict) or not isinstance(raw.get("entries"), list):
        return {"version": 1, "started_ct": None, "entries": [], "episodes": {}}
    raw.setdefault("episodes", {})
    return raw


def save_ledger(ledger: dict, path=None) -> None:
    target = Path(path) if path is not None else _default_path()
    try:
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(ledger, indent=1, sort_keys=True))
        tmp.replace(target)
    except OSError:
        log.debug("Shadow ledger save failed", exc_info=True)


# ---------------------------------------------------------------- helpers

def _ct(now: datetime) -> datetime:
    if now.tzinfo is None:
        return now.replace(tzinfo=CT)
    return now.astimezone(CT)


def _session_window(settings: dict, now_ct: datetime) -> str | None:
    """MR session window label containing now_ct, else None."""
    windows = settings.get("SESSION_WINDOWS") if isinstance(settings, dict) else None
    pairs = []
    if isinstance(windows, list):
        for item in windows:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                pairs.append((str(item[0]), str(item[1])))
    if not pairs:
        pairs = [(str(settings.get("RTH_START_CT", "08:45")),
                  str(settings.get("RTH_END_CT", "14:55")))]
    current = now_ct.strftime("%H:%M")
    for start, end in pairs:
        if start <= current <= end:
            return f"{start}-{end}"
    return None


def _bracket(direction: str, ref: float, settings: dict) -> dict:
    def _pct(key, default):
        try:
            return float(settings.get(key, default))
        except (TypeError, ValueError):
            return default

    stop_pct = _pct("STOP_LOSS_PCT", 0.30)
    target_pct = _pct("TAKE_PROFIT_PCT", 0.30)
    trail_pct = _pct("TRAIL_PCT", 0.0)
    if trail_pct <= 0:
        trail_pct = DEFAULT_TRAIL_PCT
    sign = 1.0 if direction == "LONG" else -1.0
    return {
        "stop_pct": stop_pct,
        "target_pct": target_pct,
        "trail_pct": trail_pct,
        "stop": round(ref * (1 - sign * stop_pct / 100.0), 4),
        "tp1": round(ref * (1 + sign * target_pct * 0.5 / 100.0), 4),
        "tp2": round(ref * (1 + sign * target_pct / 100.0), 4),
    }


def _leg(entry: dict, kind: str, price: float, when: str) -> dict:
    sign = 1.0 if entry["direction"] == "LONG" else -1.0
    points = sign * (price - entry["ref_price"])
    return {
        "kind": kind,
        "price": round(price, 4),
        "time_ct": when,
        "points": round(points, 4),
        "usd": round(points * entry["multiplier"], 2),
    }


def _finalize(entry: dict, status: str) -> None:
    entry["status"] = status
    entry["pnl_contract_points"] = round(
        sum(leg["points"] for leg in entry["legs"]), 4)
    entry["pnl_usd"] = round(sum(leg["usd"] for leg in entry["legs"]), 2)
    risk = abs(entry["ref_price"] - entry["bracket"]["stop"]) \
        * entry["multiplier"] * 3
    entry["r_multiple"] = round(entry["pnl_usd"] / risk, 4) if risk else None


# ---------------------------------------------------------------- resolve

def resolve_entry(entry: dict, bars: list[dict], now_ct: datetime) -> bool:
    """Advance one open shadow over new 1m bars. True when it closes.

    ``bars`` are dicts with tz-aware ``time`` (any tz), high/low/close.
    Only bars after the entry bar and at/before the 15:00 CT expiry on
    the entry date are consumed; each bar is processed once via the
    persisted ``last_bar_ct`` watermark.
    """
    if entry.get("status") != "open":
        return False
    sign = 1.0 if entry["direction"] == "LONG" else -1.0
    bracket = entry["bracket"]
    entry_date = entry["date_ct"]
    last_seen = entry.get("last_bar_ct") or ""
    last_close = None
    for bar in sorted(bars or [], key=lambda b: b["time"]):
        bar_ct = _ct(bar["time"])
        stamp = bar_ct.isoformat()
        if stamp <= last_seen or stamp <= entry["opened_at_ct"]:
            continue
        if bar_ct.date().isoformat() != entry_date or bar_ct.time() > EXPIRY_CT:
            continue
        entry["last_bar_ct"] = stamp
        high, low, close = float(bar["high"]), float(bar["low"]), float(bar["close"])
        last_close = close
        favorable = high if sign > 0 else low
        adverse = low if sign > 0 else high

        def _hit(level: float, price: float) -> bool:
            return sign * (price - level) >= 0

        # Stop first when a bar touches both sides (conservative).
        if entry["remaining"] > 0 and sign * (adverse - bracket["stop"]) <= 0:
            while entry["remaining"] > 0:
                entry["legs"].append(_leg(entry, "STOP", bracket["stop"], stamp))
                entry["remaining"] -= 1
            _finalize(entry, "closed")
            return True
        if entry["remaining"] == 3 and _hit(bracket["tp1"], favorable):
            entry["legs"].append(_leg(entry, "TP1", bracket["tp1"], stamp))
            entry["remaining"] = 2
        if entry["remaining"] == 2 and _hit(bracket["tp2"], favorable):
            entry["legs"].append(_leg(entry, "TP2", bracket["tp2"], stamp))
            entry["remaining"] = 1
            entry["runner_extreme"] = bracket["tp2"]
        elif entry["remaining"] == 1 and entry.get("runner_extreme") is not None:
            extreme = float(entry["runner_extreme"])
            profit_pct = sign * (extreme / entry["ref_price"] - 1.0) * 100.0
            trail_pct = bracket["trail_pct"]
            if profit_pct > RUNNER_TIGHTEN_PROFIT_PCT:
                trail_pct = min(trail_pct, RUNNER_TIGHTEN_TRAIL_PCT)
            trail_stop = extreme * (1 - sign * trail_pct / 100.0)
            if sign * (adverse - trail_stop) <= 0:
                entry["legs"].append(_leg(entry, "RUNNER_TRAIL", trail_stop, stamp))
                entry["remaining"] = 0
                _finalize(entry, "closed")
                return True
            if sign * (favorable - extreme) > 0:
                entry["runner_extreme"] = favorable
    # Expiry: past 15:00 CT on/after the entry date, mark to last close.
    if now_ct.date().isoformat() > entry_date or (
            now_ct.date().isoformat() == entry_date and now_ct.time() >= EXPIRY_CT):
        mark = last_close if last_close is not None else entry.get("last_close")
        if mark is None:
            mark = entry["ref_price"]
        while entry["remaining"] > 0:
            entry["legs"].append(
                _leg(entry, "EXPIRED_MARK", float(mark), now_ct.isoformat()))
            entry["remaining"] -= 1
        _finalize(entry, "expired")
        return True
    if last_close is not None:
        entry["last_close"] = last_close
    return False


# ---------------------------------------------------------------- observe

def observe(alerts, entry_views, rows, settings, now, bars_by_symbol=None,
            path=None) -> list[str]:
    """One scanner cycle: resolve open shadows, log new signal episodes.

    Mirrors ``main._trade_alerts`` pre-confluence criteria (TTF alert,
    entry-view direction/score/extension/trade-ready) plus the MR
    session window, but records every alignment level instead of
    dropping <3/3. ADX/ATR/active-symbol gate outcomes are recorded,
    not applied, so the summary can slice on them. Never orders.
    """
    lines: list[str] = []
    ledger = load_ledger(path)
    now_ct = _ct(now)
    if ledger.get("started_ct") is None:
        ledger["started_ct"] = now_ct.isoformat()
    rows_by_symbol = {row.get("symbol"): row for row in rows or []
                      if isinstance(row, dict)}

    # Resolve first so a same-cycle re-fire after a close still needs
    # the episode to clear before it can log again.
    for entry in ledger["entries"]:
        if entry.get("status") != "open":
            continue
        bars = (bars_by_symbol or {}).get(entry["symbol"]) or []
        if resolve_entry(entry, bars, now_ct):
            lines.append(
                f"SHADOW_CLOSE {entry['root']} {entry['direction']} "
                f"aligned={entry['aligned_count']}/3 status={entry['status']} "
                f"pnl=${entry['pnl_usd']:+.2f} "
                f"({entry['pnl_contract_points']:+.2f} contract-pts, "
                f"R={entry['r_multiple']})")

    window = _session_window(settings or {}, now_ct)
    try:
        min_score = int((settings or {}).get("CONFLUENCE_MIN_SCORE", 2))
    except (TypeError, ValueError):
        min_score = 2
    active_symbols = {str(s).upper() for s in
                      ((settings or {}).get("ACTIVE_SYMBOLS") or [])}
    try:
        adx_max = float((settings or {}).get("ADX15_MAX_THRESHOLD", 25) or 0)
    except (TypeError, ValueError):
        adx_max = 25.0
    try:
        atr_min = float((settings or {}).get("MIN_ATR15_PCT", 0.15) or 0)
    except (TypeError, ValueError):
        atr_min = 0.15
    try:
        trend_adx_min = float((settings or {}).get("TREND_ADX_MIN", 30.0))
    except (TypeError, ValueError):
        trend_adx_min = 30.0

    seen_episodes: set[str] = set()
    if window is not None:
        for alert in alerts or []:
            if "DIVERGENCE" in str(alert.get("type") or ""):
                continue
            symbol = alert.get("symbol")
            direction = alert.get("direction")
            if symbol not in SYMBOLS or direction not in ("LONG", "SHORT"):
                continue
            view = (entry_views or {}).get(symbol)
            if not view or view.get("direction") != direction:
                continue
            if view.get("extension_blocked"):
                continue
            if "trade_ready" in view and not view.get("trade_ready"):
                continue
            score = view.get("score")
            if score is None or int(score) < min_score:
                continue
            key = f"{symbol}:{direction}"
            seen_episodes.add(key)
            if key in ledger["episodes"]:
                continue
            if any(e.get("status") == "open" and e.get("symbol") == symbol
                   and e.get("direction") == direction
                   for e in ledger["entries"]):
                continue
            try:
                ref = float(alert.get("reference_price"))
            except (TypeError, ValueError):
                continue
            if ref <= 0:
                continue
            alignment = alert.get("mr_alignment") \
                if isinstance(alert.get("mr_alignment"), dict) else {}
            try:
                aligned = int(alignment.get("count") or 0)
            except (TypeError, ValueError):
                aligned = 0
            row = rows_by_symbol.get(symbol) or {}
            adx15, atr15 = row.get("adx15"), row.get("atr15_pct")
            root = SYMBOLS[symbol]
            entry = {
                "id": f"{now_ct:%Y%m%d%H%M%S}-{root}-{direction}",
                "forward": True,
                "date_ct": now_ct.date().isoformat(),
                "opened_at_ct": now_ct.isoformat(),
                "symbol": symbol,
                "root": root,
                "direction": direction,
                "ref_price": ref,
                "aligned_count": aligned,
                "indexes": alignment.get("indexes"),
                "score": int(score),
                "adx15": adx15,
                "atr15_pct": atr15,
                "regime": display_regime(adx15, atr15, trend_adx_min),
                "session_window": window,
                "gates": {
                    "adx_pass": bool(adx_max <= 0 or
                                     (adx15 is not None and adx15 < adx_max)),
                    "atr_pass": bool(atr_min <= 0 or
                                     (atr15 is not None and atr15 >= atr_min)),
                    "active_symbol": bool(not active_symbols or
                                          root in active_symbols or
                                          symbol in active_symbols),
                },
                "multiplier": float(FUTURE_MULTIPLIER.get(root, 1.0)),
                "bracket": _bracket(direction, ref, settings or {}),
                "status": "open",
                "remaining": 3,
                "legs": [],
                "runner_extreme": None,
                "last_bar_ct": None,
                "last_close": None,
            }
            ledger["entries"].append(entry)
            ledger["episodes"][key] = now_ct.isoformat()
            lines.append(
                f"SHADOW_OPEN {root} {direction} ref={ref} "
                f"aligned={aligned}/3 score={int(score)}/4 "
                f"adx15={adx15} atr15%={atr15} window={window}")
    # Episodes re-arm only after the signal clears for a cycle. Outside
    # session windows episodes are left alone (no logging there anyway).
    if window is not None:
        for key in list(ledger["episodes"]):
            if key not in seen_episodes:
                del ledger["episodes"][key]
    save_ledger(ledger, path)
    return lines


def open_symbols(path=None) -> list[str]:
    """Equity labels with an open shadow (bars needed to resolve)."""
    ledger = load_ledger(path)
    return sorted({entry["symbol"] for entry in ledger["entries"]
                   if entry.get("status") == "open" and entry.get("symbol")})


# ---------------------------------------------------------------- summary

def _stats(entries: list[dict]) -> dict:
    done = [e for e in entries if e.get("status") in ("closed", "expired")]
    wins = [e for e in done if (e.get("pnl_usd") or 0) > 0]
    gross_win = sum(e["pnl_usd"] for e in wins)
    gross_loss = -sum(e["pnl_usd"] for e in done if (e.get("pnl_usd") or 0) < 0)
    return {
        "open": sum(1 for e in entries if e.get("status") == "open"),
        "trades": len(done),
        "wins": len(wins),
        "win_rate": round(len(wins) / len(done), 4) if done else None,
        "profit_factor": (round(gross_win / gross_loss, 4)
                          if gross_loss > 0 else None),
        "net_usd": round(sum(e.get("pnl_usd") or 0 for e in done), 2),
        "net_contract_points": round(
            sum(e.get("pnl_contract_points") or 0 for e in done), 2),
        "avg_r": (round(sum(e.get("r_multiple") or 0 for e in done) / len(done), 4)
                  if done else None),
    }


def summarize(ledger: dict | None = None, path=None) -> dict:
    """Forward-only stats by alignment level and by root."""
    if ledger is None:
        ledger = load_ledger(path)
    forward = [e for e in ledger.get("entries", []) if e.get("forward")]
    by_alignment = {
        f"{count}/3": _stats([e for e in forward
                              if e.get("aligned_count") == count])
        for count in (0, 1, 2, 3)
    }
    by_root = {
        root: _stats([e for e in forward if e.get("root") == root])
        for root in sorted({e.get("root") for e in forward if e.get("root")})
    }
    gate_passing = [e for e in forward
                    if all((e.get("gates") or {}).values())]
    return {
        "started_ct": ledger.get("started_ct"),
        "by_alignment": by_alignment,
        "by_alignment_gate_passing": {
            f"{count}/3": _stats([e for e in gate_passing
                                  if e.get("aligned_count") == count])
            for count in (0, 1, 2, 3)
        },
        "by_root": by_root,
        "pre_ledger_examples": sum(
            1 for e in ledger.get("entries", []) if not e.get("forward")),
    }


def _format_table(title: str, table: dict) -> list[str]:
    lines = [title,
             f"{'level':<8}{'open':>5}{'trades':>7}{'win%':>7}{'PF':>7}"
             f"{'net $':>10}{'net pts':>10}{'avg R':>8}"]
    for level, stats in table.items():
        win = "-" if stats["win_rate"] is None else f"{stats['win_rate'] * 100:.0f}%"
        pf = "-" if stats["profit_factor"] is None else f"{stats['profit_factor']:.2f}"
        avg_r = "-" if stats["avg_r"] is None else f"{stats['avg_r']:+.2f}"
        lines.append(
            f"{level:<8}{stats['open']:>5}{stats['trades']:>7}{win:>7}{pf:>7}"
            f"{stats['net_usd']:>+10.2f}{stats['net_contract_points']:>+10.2f}"
            f"{avg_r:>8}")
    return lines


def main() -> int:
    summary = summarize()
    print(f"MR confluence shadow ledger (forward only, started "
          f"{summary['started_ct']})")
    print()
    print("\n".join(_format_table("By alignment (all logged):",
                                  summary["by_alignment"])))
    print()
    print("\n".join(_format_table(
        "By alignment (ADX/ATR/active-symbol gates all passing):",
        summary["by_alignment_gate_passing"])))
    if summary["by_root"]:
        print()
        print("\n".join(_format_table("By root:", summary["by_root"])))
    print()
    print(f"Pre-ledger examples excluded: {summary['pre_ledger_examples']}")
    print("Meaningful sample: ~2-3 weeks of sessions; judge 1/3 vs 2/3 "
          "vs 3/3 on PF/net, not single mornings.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
