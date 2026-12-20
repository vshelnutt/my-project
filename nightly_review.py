"""Post-market attribution: blocked-signal counts and entry slippage.

Read-only observability layer shared by the live trader (which counts
blocked evaluations per Chicago day and records per-trade entry
slippage in the journal) and the local nightly-review CLI (which
renders the "Regime Gates & Slippage" section). Skip diagnostics are
local-only by policy: they never reach Discord (the EOD Discord recap
is trades-only). This module never writes ``settings.json`` — or
anything else; the loaders only read ``trade_journal.json`` and
``runtime_state.json``.

Run standalone for a text summary of a trading day::

    ./venv/bin/python nightly_review.py [--date YYYY-MM-DD]
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from settings_store import ROOT

CT = ZoneInfo("America/Chicago")
TRADE_JOURNAL_PATH = ROOT / "trade_journal.json"
RUNTIME_STATE_PATH = ROOT / "runtime_state.json"

# Blocked-signal reasons tallied per Chicago day. The trader increments
# these counters as guardrail denials are recorded (see trader._record);
# the counts ride ``runtime_state.json`` via the paper snapshot and are
# rendered here / in the EOD recap.
TRACKED_SKIP_TOKENS = (
    "SKIP_ADX_REGIME",
    "SKIP_LOW_ATR_REGIME",
    "SKIP_SESSION_WINDOW",
    "SKIP_2STRIKE_LOCKOUT",
    "SKIP_DAILY_LOSS_LIMIT",
    "SKIP_STALE_DATA",
)

# process() trips the daily-loss kill switch with this plain line
# instead of the guardrail token; it counts as SKIP_DAILY_LOSS_LIMIT.
_KILL_SWITCH_LINE = "kill switch: daily loss limit breached"


def skip_token_for_line(line) -> str | None:
    """Tracked SKIP_* token carried by one log/journal line, or None."""
    text = str(line or "")
    if _KILL_SWITCH_LINE in text:
        return "SKIP_DAILY_LOSS_LIMIT"
    for token in TRACKED_SKIP_TOKENS:
        if token in text:
            return token
    return None


def zero_skip_counts() -> dict[str, int]:
    return {token: 0 for token in TRACKED_SKIP_TOKENS}


def count_skip_lines(lines) -> dict[str, int]:
    """Per-token counts over log lines (one count per line)."""
    counts = zero_skip_counts()
    for line in lines or []:
        token = skip_token_for_line(line)
        if token is not None:
            counts[token] += 1
    return counts


def normalize_skip_counts(raw) -> dict[str, int]:
    """Zero-filled tracked counts from an arbitrary mapping."""
    counts = zero_skip_counts()
    if isinstance(raw, dict):
        for token in TRACKED_SKIP_TOKENS:
            try:
                counts[token] = max(0, int(raw.get(token) or 0))
            except (TypeError, ValueError):
                counts[token] = 0
    return counts


def _ct_day(value) -> date | None:
    """Chicago date of an ISO timestamp / date / datetime, or None."""
    if value is None:
        return None
    if isinstance(value, datetime):
        moment = value
    elif isinstance(value, date):
        return value
    else:
        try:
            moment = datetime.fromisoformat(str(value))
        except ValueError:
            return None
    if moment.tzinfo is None:
        return moment.replace(tzinfo=CT).date()
    return moment.astimezone(CT).date()


def _finite(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def summarize_slippage(trades, day=None) -> dict:
    """Entry-slippage summary over journal trades.

    Slippage is signed adverse from the signal trigger: positive ticks
    cost money (fill worse than the signal reference), negative ticks
    mean a favourable fill. ``total_usd`` sums
    ``entry_slippage_usd`` (already quantity- and multiplier-weighted
    at record time); trades predating slippage recording (or recovered
    after a restart without a signal price) are simply not counted.
    """
    wanted = _ct_day(day) if day is not None else None
    ticks: list[float] = []
    pcts: list[float] = []
    total_usd = 0.0
    for trade in trades or []:
        if not isinstance(trade, dict):
            continue
        if wanted is not None and _ct_day(trade.get("entry_time")) != wanted:
            continue
        tick_value = _finite(trade.get("entry_slippage_ticks"))
        if tick_value is None:
            continue
        ticks.append(tick_value)
        pct_value = _finite(trade.get("entry_slippage_pct"))
        if pct_value is not None:
            pcts.append(pct_value)
        usd_value = _finite(trade.get("entry_slippage_usd"))
        if usd_value is not None:
            total_usd += usd_value
    if not ticks:
        return {
            "trades": 0,
            "avg_ticks": 0.0,
            "avg_pct": 0.0,
            "total_usd": 0.0,
            "worst_ticks": 0.0,
        }
    return {
        "trades": len(ticks),
        "avg_ticks": round(sum(ticks) / len(ticks), 3),
        "avg_pct": round(sum(pcts) / len(pcts), 4) if pcts else 0.0,
        "total_usd": round(total_usd, 2),
        "worst_ticks": round(max(ticks), 3),
    }


def build_daily_review(day=None, trades=None, skip_counts=None, runtime_state=None) -> dict:
    """One day's regime-gate counts + slippage summary (pure).

    ``skip_counts`` wins when given; otherwise the counts are taken
    from ``runtime_state`` (``paper.daily_skip_counts``) when its
    ``skip_counts_date`` matches ``day`` (a stale day's counters never
    leak into another day's review).
    """
    wanted = _ct_day(day) if day is not None else _ct_day(datetime.now(CT))
    if skip_counts is None and isinstance(runtime_state, dict):
        paper = runtime_state.get("paper") if isinstance(runtime_state.get("paper"), dict) else {}
        if _ct_day(paper.get("skip_counts_date")) in (None, wanted):
            skip_counts = paper.get("daily_skip_counts")
    slippage = summarize_slippage(trades or [], day=wanted)
    return {
        "date": wanted.isoformat() if wanted is not None else None,
        "skip_counts": normalize_skip_counts(skip_counts),
        "slippage": slippage,
        "trades_with_slippage": int(slippage.get("trades") or 0),
    }


def format_regime_gates_section(review) -> str:
    """Concise "Regime Gates & Slippage" block for the local CLI only.

    Never posted to Discord: skip diagnostics stay in local logs, the
    dashboard, and this review output.
    """
    review = review or {}
    # Accept either a build_daily_review dict or loose summary keys.
    skip_counts = normalize_skip_counts(
        review.get("skip_counts") or review.get("daily_skip_counts")
    )
    slippage = review.get("slippage") or {}
    lines = ["**Regime Gates & Slippage**"]
    for token in TRACKED_SKIP_TOKENS:
        lines.append(f"• {token}: {skip_counts[token]}")
    n = int(slippage.get("trades") or 0)
    if n:
        lines.append(
            f"• Entry slippage (n={n}): avg {float(slippage.get('avg_ticks') or 0):+.2f} ticks "
            f"({float(slippage.get('avg_pct') or 0):+.4f}%), "
            f"worst {float(slippage.get('worst_ticks') or 0):+.2f} ticks, "
            f"est cost ${float(slippage.get('total_usd') or 0):+.2f}"
        )
    else:
        lines.append("• Entry slippage: no fill data recorded today")
    return "\n".join(lines)


def _read_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return None


def _journal_trades(raw) -> list[dict]:
    if isinstance(raw, list):
        return [row for row in raw if isinstance(row, dict)]
    if isinstance(raw, dict) and isinstance(raw.get("trades"), list):
        return [row for row in raw["trades"] if isinstance(row, dict)]
    return []


def load_daily_review(day=None, journal_path=None, runtime_path=None, trades=None, runtime_state=None) -> dict:
    """Read today's review from the journal + runtime state (read-only)."""
    wanted = _ct_day(day) if day is not None else _ct_day(datetime.now(CT))
    if trades is None:
        journal_target = Path(journal_path) if journal_path is not None else TRADE_JOURNAL_PATH
        trades = _journal_trades(_read_json(journal_target))
    if runtime_state is None:
        runtime_target = Path(runtime_path) if runtime_path is not None else RUNTIME_STATE_PATH
        raw_runtime = _read_json(runtime_target)
        runtime_state = raw_runtime if isinstance(raw_runtime, dict) else {}
    return build_daily_review(day=wanted, trades=trades, runtime_state=runtime_state)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only daily regime-gate counts and entry-slippage summary"
    )
    parser.add_argument("--date", default=None, help="Trading day YYYY-MM-DD (default: today CT)")
    parser.add_argument("--journal", default=None, help="Override trade_journal.json path")
    parser.add_argument("--runtime", default=None, help="Override runtime_state.json path")
    args = parser.parse_args(argv)
    review = load_daily_review(
        day=args.date,
        journal_path=args.journal,
        runtime_path=args.runtime,
    )
    print(f"Nightly review — {review.get('date') or 'today'} (read-only)")
    print(format_regime_gates_section(review))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
