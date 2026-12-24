#!/usr/bin/env python3
"""FIX2 read-only study: long-history Donchian (live T3) leg on ETF proxies.

Standalone research script. Places no orders, touches no settings, imports
only the pure indicator/regime helpers from the repo root. Paper-only
context; results are evidence for the Jan 13 review, not a retune.

Live T3 (strategies/trend_following.py + settings.json):
  5m close fresh-crosses the prior-20-bar 5m high/low, TRENDING regime on
  completed 15m bars (ATR15% in [0.15, 0.75], classifier ADX15 >= 25) plus
  the stricter live floor TREND_ADX_MIN = 30, 15m EMA20/50 trend aligned
  with the breakout. Trend bracket: stop 0.40%, TP1 1 @ +0.30%, TP2 1 @
  +0.60% static, runner (1) trail 0.30% after TP2, tightening to 0.06%
  past +0.40% profit (live runner rule). 3 contracts. Entry window
  08:50-14:55 CT (opening blackout + RTH end), flatten ~15:05 CT.

Adaptations forced by Yahoo ETF data (stated, not hidden):
  * Yahoo intraday history is capped: 15m ~60 days, 1h ~730 days. There is
    NO 2018+ intraday ETF history on Yahoo, so 2020/2022 intraday regimes
    cannot be tested this way. A daily-bar variant (2018+) is included for
    regime context and is a DIFFERENT timeframe/strategy shape.
  * Signal + regime + trend all computed on the study bar timeframe
    (15m or 1h or 1d) instead of live 5m-signal / 15m-regime. Channel is
    20 bars of that timeframe (live: 20 x 5m = 100 min; 15m study: 5 h;
    1h study: 20 h; daily: 20 d). ATR% band [0.15, 0.75] and ADX >= 30
    kept numerically identical on every timeframe (no rescaling), so on
    1h/daily bars the 0.75% ATR ceiling binds far more often than live.
  * ETF bars are RTH-only (no overnight Globex warmup like the live 24h
    futures feed); channel/EMA/ADX/ATR span session boundaries.
  * Raw (unadjusted) ETF prices; ex-dividend drops remain in the series.
  * One open position per symbol (live flat lock). No cross-symbol caps,
    cooldowns, 2-strike, or $750 kill: pooled = sum of independent
    per-symbol streams, overlaps across symbols allowed. Live portfolio
    rules would trim some trades.
  * Bar-OHLC bracket fills, pessimistic intrabar ordering: if one bar's
    range covers both the stop and an unfilled TP, the stop is assumed
    hit first. Runner trail anchors to extremes from bars after the TP2
    bar (extreme seeded at the TP2 price); tighten latches once the
    extreme is past +0.40% (live re-evaluates on current profit).
    Flatten at the last RTH bar close (15:00 CT) ~ the 15:05 rule.
  * Daily variant: entry next day open, bracket managed on daily bars,
    NO EOD flatten (impossible on daily bars), hard cap flatten at the
    close 20 trading days after entry. Gap-through-stop fills at the open.

Costs: $0.62/contract/side commission ($3.72 per 3-contract round trip)
plus 1 tick adverse slippage on entry and on market exits (stop / trail /
flatten); TP limit fills get no slippage.

Dollar conversion (approximation, by construction of the ETFs):
  futures_price ~= ratio * ETF price; $ per contract = pct_move *
  futures_price * multiplier.
    SPY->MES ratio ~10 (SPY = 1/10 S&P 500), mult $5/pt, tick 0.25
    QQQ->MNQ ratio ~40 (QQQ = 1/40 Nasdaq-100), mult $2/pt, tick 0.25
    IWM->M2K ratio ~10 (IWM = 1/10 Russell 2000), mult $5/pt, tick 0.10
  i.e. $ per 1% move per contract ~= 0.5*SPY (MES), 0.8*QQQ (MNQ),
  0.5*IWM (M2K). Basis/dividend drift makes this approximate to ~1%.

Random-entry baseline (mirrors random_baseline.py conventions): same
days, same trades/day per symbol, same long/short sequence, random entry
bar inside the same window, same bracket/costs/one-position rule,
seed 20261224. Percentile is on per-trial mean net $/trade (expectancy);
>90th = PASS line, 75-90 inconclusive, <75 fail (pre-registered margin).
Daily variant baseline uses random entry days (same count/side sequence)
because same-day matching is meaningless when entry is next-day.

Usage:
  .venv-hal/bin/python tools/donchian_etf_study.py [--refresh]
      [--trials 1000] [--json /tmp/donchian_etf_results.json]
Data cached as CSV under /tmp/donchian_etf_cache (not committed).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from indicators import adx_series, atr_series, ema_series  # noqa: E402
from regime import TRENDING, classify_regime  # noqa: E402

CT = ZoneInfo("America/Chicago")
CACHE_DIR = "/tmp/donchian_etf_cache"

# Live T3 parameters (settings.json / strategies/trend_following.py).
DONCHIAN_BARS = 20
TREND_ADX_MIN = 30.0
ATR_PCT_MIN, ATR_PCT_MAX = 0.15, 0.75  # via classify_regime
STOP_PCT, TP1_PCT, TP2_PCT = 0.40, 0.30, 0.60
TRAIL_PCT, TRAIL_TIGHT_PCT, TRAIL_TIGHTEN_AT_PCT = 0.30, 0.06, 0.40
CONTRACTS = 3
COMMISSION_PER_CONTRACT_SIDE = 0.62
ENTRY_WINDOW_CT = (8 * 60 + 50, 14 * 60 + 55)  # signal-bar close, inclusive
DAILY_MAX_HOLD_DAYS = 20
SEED = 20261224

SYMBOLS = {
    "SPY": {"future": "MES", "ratio": 10.0, "multiplier": 5.0, "tick": 0.25},
    "QQQ": {"future": "MNQ", "ratio": 40.0, "multiplier": 2.0, "tick": 0.25},
    "IWM": {"future": "M2K", "ratio": 10.0, "multiplier": 5.0, "tick": 0.10},
}

TIMEFRAMES = {
    "15m": {"interval": "15m", "period": "60d", "daily": False},
    "1h": {"interval": "60m", "period": "730d", "daily": False},
    "1d": {"interval": "1d", "period": "max", "daily": True,
           "start": "2018-01-01"},
}


# ---------------------------------------------------------------- data

def fetch(symbol: str, tf: str, refresh: bool) -> pd.DataFrame:
    cfg = TIMEFRAMES[tf]
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"{symbol}_{tf}.csv")
    if os.path.exists(path) and not refresh:
        df = pd.read_csv(path)
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        return df.set_index("ts")
    import yfinance as yf

    last_err = None
    for attempt in range(6):
        try:
            hist = yf.Ticker(symbol).history(
                period=cfg["period"], interval=cfg["interval"],
                auto_adjust=False, prepost=False, actions=False,
            )
            if hist is not None and len(hist) > 100:
                break
            last_err = f"empty/short frame ({0 if hist is None else len(hist)})"
        except Exception as exc:  # Yahoo timeouts are routine; retry.
            last_err = str(exc)
            hist = None
        time.sleep(5 * (attempt + 1))
    if hist is None or len(hist) <= 100:
        raise RuntimeError(f"{symbol} {tf}: Yahoo fetch failed: {last_err}")
    df = hist[["Open", "High", "Low", "Close"]].copy()
    df.columns = ["open", "high", "low", "close"]
    df.index.name = "ts"
    df.to_csv(path)
    return df


def prepare(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    """CT-align, keep RTH bars, drop today's incomplete session."""
    cfg = TIMEFRAMES[tf]
    out = df.copy()
    if out.index.tz is None:
        out.index = out.index.tz_localize("America/New_York")
    if cfg["daily"]:
        # Yahoo daily stamps are midnight ET; converting to CT would shift
        # the session date back a day. Keep the ET session date, stamped
        # at CT noon so date/year attribution is exact.
        et_dates = out.index.tz_convert("America/New_York").date
        out.index = pd.DatetimeIndex(
            [pd.Timestamp(d, tz=CT) + pd.Timedelta(hours=12) for d in et_dates])
    else:
        out.index = out.index.tz_convert(CT)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out.dropna(subset=["open", "high", "low", "close"])
    today_ct = datetime.now(CT).date()
    out = out[out.index.date < today_ct]  # complete sessions only
    if cfg["daily"]:
        out = out[out.index >= pd.Timestamp(cfg["start"], tz=CT)]
        out["date"] = out.index.date
        return out
    minutes = out.index.hour * 60 + out.index.minute
    bar_minutes = 15 if tf == "15m" else 60
    keep = (minutes >= 8 * 60 + 30) & (minutes + bar_minutes <= 15 * 60)
    out = out[keep]
    out["date"] = out.index.date
    out["close_min"] = minutes[keep] + bar_minutes  # CT minute of bar close
    return out


# ------------------------------------------------------------ indicators

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    highs, lows, closes = df["high"].tolist(), df["low"].tolist(), df["close"].tolist()
    df = df.copy()
    df["adx"] = adx_series(highs, lows, closes, 14)
    atr = np.array(atr_series(highs, lows, closes, 14), dtype=float)
    df["atr_pct"] = atr / df["close"].to_numpy() * 100.0
    df["ema20"] = ema_series(closes, 20)
    df["ema50"] = ema_series(closes, 50)
    df["prior_high"] = df["high"].shift(1).rolling(DONCHIAN_BARS).max()
    df["prior_low"] = df["low"].shift(1).rolling(DONCHIAN_BARS).min()
    df["regime"] = [classify_regime(a, p) for a, p in zip(df["adx"], df["atr_pct"])]
    df["trend"] = np.where(df["ema20"] > df["ema50"], "UP",
                           np.where(df["ema20"] < df["ema50"], "DOWN", None))
    return df


def find_signals(df: pd.DataFrame, tf: str) -> list[dict]:
    """Fresh-cross Donchian signals; entry is the NEXT bar's open."""
    daily = TIMEFRAMES[tf]["daily"]
    signals = []
    closes = df["close"].to_numpy()
    for i in range(1, len(df) - 1):  # need a next bar to enter on
        row = df.iloc[i]
        if row["regime"] != TRENDING or not np.isfinite(row["adx"]):
            continue
        if row["adx"] < TREND_ADX_MIN or row["trend"] not in ("UP", "DOWN"):
            continue
        if not daily:
            lo, hi = ENTRY_WINDOW_CT
            if not (lo <= row["close_min"] <= hi):
                continue
            if df.index[i + 1].date() != df.index[i].date():
                continue  # entry must be same session
        side = None
        if row["trend"] == "UP" and np.isfinite(row["prior_high"]):
            if closes[i] > row["prior_high"] and closes[i - 1] <= row["prior_high"]:
                side = "LONG"
        elif row["trend"] == "DOWN" and np.isfinite(row["prior_low"]):
            if closes[i] < row["prior_low"] and closes[i - 1] >= row["prior_low"]:
                side = "SHORT"
        if side:
            signals.append({"signal_idx": i, "entry_idx": i + 1, "side": side,
                            "adx": float(row["adx"]), "atr_pct": float(row["atr_pct"])})
    return signals


# ------------------------------------------------------------- bracket

def simulate_trade(df: pd.DataFrame, entry_idx: int, side: str,
                   symbol: str, tf: str) -> dict | None:
    """One 3-contract scaled bracket from entry bar open. See module doc."""
    spec = SYMBOLS[symbol]
    daily = TIMEFRAMES[tf]["daily"]
    sign = 1.0 if side == "LONG" else -1.0
    entry_date = df.index[entry_idx].date()
    if daily:
        last_idx = min(entry_idx + DAILY_MAX_HOLD_DAYS, len(df) - 1)
    else:
        same_day = np.where(df["date"].to_numpy() == entry_date)[0]
        last_idx = int(same_day.max())
    if entry_idx > last_idx:
        return None

    raw_open = float(df["open"].iloc[entry_idx])
    futures_px = spec["ratio"] * raw_open
    slip_pct = spec["tick"] / futures_px * 100.0  # 1 tick, in percent
    entry = raw_open * (1 + sign * slip_pct / 100.0)
    stop = entry * (1 - sign * STOP_PCT / 100.0)
    tp1 = entry * (1 + sign * TP1_PCT / 100.0)
    tp2 = entry * (1 + sign * TP2_PCT / 100.0)

    legs = []  # (contracts, exit_price, reason, bar_idx)
    remaining = CONTRACTS
    tp1_done = tp2_done = False
    extreme = None       # runner trail anchor (favorable extreme)
    tightened = False

    def trail_level():
        dist = TRAIL_TIGHT_PCT if tightened else TRAIL_PCT
        return extreme * (1 - sign * dist / 100.0)

    for j in range(entry_idx, last_idx + 1):
        o, h, l, c = (float(df[k].iloc[j]) for k in ("open", "high", "low", "close"))
        fav, adv = (h, l) if sign > 0 else (l, h)  # favorable/adverse extreme
        last_bar = j == last_idx

        # Gap through protective level at the open (not the entry bar).
        if j > entry_idx:
            if not tp2_done and sign * (o - stop) <= 0:
                legs.append((remaining, o * (1 - sign * slip_pct / 100), "STOP_GAP", j))
                remaining = 0
                break
            if tp2_done and extreme is not None and sign * (o - trail_level()) <= 0:
                legs.append((remaining, o * (1 - sign * slip_pct / 100), "TRAIL_GAP", j))
                remaining = 0
                break

        if not tp2_done:
            stop_hit = sign * (adv - stop) <= 0
            tp1_hit = (not tp1_done) and sign * (fav - tp1) >= 0
            tp2_hit = sign * (fav - tp2) >= 0
            if stop_hit:
                # Pessimistic: stop before any TP sharing this bar's range.
                legs.append((remaining, stop * (1 - sign * slip_pct / 100), "STOP", j))
                remaining = 0
                break
            if tp1_hit:
                legs.append((1, tp1, "TP1", j))
                remaining -= 1
                tp1_done = True
            if tp2_hit and remaining > 0:
                if not tp1_done:  # gap/range through both: TP1 fills first
                    legs.append((1, tp1, "TP1", j))
                    remaining -= 1
                    tp1_done = True
                legs.append((1, tp2, "TP2", j))
                remaining -= 1
                tp2_done = True
                extreme = tp2
                tightened = True  # TP2 +0.60% is already past +0.40%
        else:
            # Runner: trail from extremes through the prior bar.
            if sign * (adv - trail_level()) <= 0:
                legs.append((remaining, trail_level() * (1 - sign * slip_pct / 100),
                             "TRAIL", j))
                remaining = 0
                break
            if sign * (fav - extreme) > 0:
                extreme = fav
            if sign * (extreme / entry - 1) * 100 >= TRAIL_TIGHTEN_AT_PCT:
                tightened = True

        if last_bar and remaining > 0:
            reason = "MAXHOLD" if daily else "FLATTEN"
            legs.append((remaining, c * (1 - sign * slip_pct / 100), reason, j))
            remaining = 0
            break

    if remaining > 0 or not legs:
        return None
    dollars_per_pct = futures_px * spec["multiplier"] / 100.0  # per contract
    gross = sum(n * sign * (px / entry - 1) * 100.0 * dollars_per_pct
                for n, px, _, _ in legs)
    commission = COMMISSION_PER_CONTRACT_SIDE * CONTRACTS * 2
    exit_idx = legs[-1][3]
    return {
        "symbol": symbol, "future": spec["future"], "side": side,
        "entry_time": df.index[entry_idx].isoformat(),
        "exit_time": df.index[exit_idx].isoformat(),
        "entry_idx": entry_idx, "exit_idx": exit_idx,
        "date": str(entry_date), "year": entry_date.year,
        "gross": gross, "net": gross - commission, "commission": commission,
        "legs": [(n, round(px, 4), r) for n, px, r, _ in legs],
        "exit_reason": legs[-1][2],
        "tp1_hit": any(r == "TP1" for _, _, r, _ in legs),
        "tp2_hit": any(r == "TP2" for _, _, r, _ in legs),
    }


def run_leg(df: pd.DataFrame, signals: list[dict], symbol: str, tf: str) -> list[dict]:
    trades, busy_until = [], -1
    for sig in signals:  # chronological; one open position per symbol
        if sig["entry_idx"] <= busy_until:
            continue
        trade = simulate_trade(df, sig["entry_idx"], sig["side"], symbol, tf)
        if trade:
            trade["adx"] = sig["adx"]
            trades.append(trade)
            busy_until = trade["exit_idx"]
    return trades


# -------------------------------------------------------- random baseline

def random_baseline(frames: dict, actual: list[dict], tf: str,
                    trials: int, gate_restricted: bool = False) -> dict:
    """Matched random entries; expectancy percentile vs actual.

    ``gate_restricted`` (intraday only, secondary/labeled): random entry
    bars must follow a signal bar passing the live gates (TRENDING,
    ADX >= 30, EMA trend aligned with the intended side), mirroring the
    gate-restricted draws in random_baseline.py. The primary baseline is
    ungated, per the study spec (same days/windows/side mix).
    """
    rng = np.random.default_rng(SEED)
    daily = TIMEFRAMES[tf]["daily"]
    # Intended entries: per symbol, per day (intraday) the side sequence.
    intended = defaultdict(list)  # (symbol, date) -> [sides in order]
    for t in sorted(actual, key=lambda x: x["entry_time"]):
        intended[(t["symbol"], t["date"])].append(t["side"])
    # Eligible random entry bars.
    pools = {}
    for symbol, df in frames.items():
        if daily:
            pools[symbol] = list(range(60, len(df) - 1))
        else:
            lo, hi = ENTRY_WINDOW_CT
            by_day = defaultdict(list)
            for i in range(len(df)):
                # Entry bar open must be inside the window's entry span:
                # signal close in [08:50, 14:55] => entry open in same span
                # shifted one bar; approximate with open minute in window
                # and not the day's last bar.
                open_min = df.index[i].hour * 60 + df.index[i].minute
                if lo <= open_min <= hi:
                    by_day[str(df.index[i].date())].append(i)
            # Drop each day's last bar as an entry (needs room to manage).
            last_of_day = {}
            for i in range(len(df)):
                last_of_day[str(df.index[i].date())] = i
            pools[symbol] = {d: [i for i in idxs if i < last_of_day[d]]
                             for d, idxs in by_day.items()}
            if gate_restricted:
                gated = defaultdict(lambda: defaultdict(list))
                for i in range(1, len(df)):
                    prev = df.iloc[i - 1]
                    if prev["regime"] != TRENDING or not np.isfinite(prev["adx"]):
                        continue
                    if prev["adx"] < TREND_ADX_MIN:
                        continue
                    if not (lo <= prev["close_min"] <= hi):
                        continue
                    if df.index[i].date() != df.index[i - 1].date():
                        continue
                    if i >= last_of_day[str(df.index[i].date())]:
                        continue
                    side = {"UP": "LONG", "DOWN": "SHORT"}.get(prev["trend"])
                    if side:
                        gated[str(df.index[i].date())][side].append(i)
                pools[symbol] = gated

    trial_expectancy, trial_pf, placed_counts = [], [], []
    intended_total = sum(len(v) for v in intended.values())
    for _ in range(trials):
        nets = []
        for (symbol, date), sides in intended.items():
            df = frames[symbol]
            busy_until = -1
            for side in sides:
                placed = None
                for _try in range(50):
                    if daily:
                        entry_idx = int(rng.choice(pools[symbol]))
                    else:
                        day_pool = pools[symbol].get(date) or {}
                        pool = (day_pool.get(side) or []) if gate_restricted \
                            else day_pool
                        if not pool:
                            break
                        entry_idx = int(pool[rng.integers(len(pool))])
                    if entry_idx <= busy_until:
                        continue
                    placed = simulate_trade(df, entry_idx, side, symbol, tf)
                    if placed:
                        break
                if placed:
                    nets.append(placed["net"])
                    busy_until = placed["exit_idx"]
        if nets:
            trial_expectancy.append(float(np.mean(nets)))
            wins = sum(n for n in nets if n > 0)
            losses = -sum(n for n in nets if n < 0)
            trial_pf.append(wins / losses if losses > 0 else float("inf"))
            placed_counts.append(len(nets))

    actual_exp = float(np.mean([t["net"] for t in actual])) if actual else float("nan")
    arr = np.array(trial_expectancy)
    pct = float(np.mean(arr < actual_exp) * 100) if len(arr) else float("nan")
    return {
        "trials": int(len(arr)), "seed": SEED,
        "intended_per_trial": intended_total,
        "placed_mean": float(np.mean(placed_counts)) if placed_counts else 0,
        "actual_expectancy": actual_exp,
        "trial_expectancy_median": float(np.median(arr)) if len(arr) else None,
        "trial_expectancy_p75": float(np.percentile(arr, 75)) if len(arr) else None,
        "trial_expectancy_p90": float(np.percentile(arr, 90)) if len(arr) else None,
        "percentile": pct,
        "verdict": ("PASS (>90th)" if pct > 90 else
                    "INCONCLUSIVE (75-90th)" if pct >= 75 else "FAIL (<75th)"),
        "trial_pf_median": float(np.median([p for p in trial_pf if math.isfinite(p)]))
        if trial_pf else None,
    }


# ---------------------------------------------------------------- stats

def stats(trades: list[dict]) -> dict:
    if not trades:
        return {"n": 0}
    nets = np.array([t["net"] for t in trades])
    ordered = sorted(trades, key=lambda x: x["exit_time"])
    equity = np.cumsum([t["net"] for t in ordered])
    peak = np.maximum.accumulate(np.concatenate([[0.0], equity]))
    max_dd = float(np.min(np.concatenate([[0.0], equity]) - peak))
    by_day = defaultdict(float)
    for t in trades:
        by_day[t["date"]] += t["net"]
    wins, losses = nets[nets > 0].sum(), -nets[nets < 0].sum()
    return {
        "n": len(trades),
        "days": len(by_day),
        "win_rate": float(np.mean(nets > 0) * 100),
        "net": float(nets.sum()),
        "gross": float(sum(t["gross"] for t in trades)),
        "commission": float(sum(t["commission"] for t in trades)),
        "expectancy": float(nets.mean()),
        "pf": float(wins / losses) if losses > 0 else float("inf"),
        "max_dd_closed": max_dd,
        "worst_day": float(min(by_day.values())),
        "best_day": float(max(by_day.values())),
        "tp1_rate": float(np.mean([t["tp1_hit"] for t in trades]) * 100),
        "tp2_rate": float(np.mean([t["tp2_hit"] for t in trades]) * 100),
        "long_n": sum(1 for t in trades if t["side"] == "LONG"),
        "short_n": sum(1 for t in trades if t["side"] == "SHORT"),
        "long_net": float(sum(t["net"] for t in trades if t["side"] == "LONG")),
        "short_net": float(sum(t["net"] for t in trades if t["side"] == "SHORT")),
    }


def fmt(s: dict) -> str:
    if not s.get("n"):
        return "n=0"
    pf = "inf" if math.isinf(s["pf"]) else f"{s['pf']:.2f}"
    return (f"n={s['n']} ({s['days']}d) win {s['win_rate']:.0f}% "
            f"net ${s['net']:+,.0f} exp ${s['expectancy']:+,.0f}/t PF {pf} "
            f"MaxDD ${s['max_dd_closed']:,.0f} worstDay ${s['worst_day']:+,.0f} "
            f"TP1 {s['tp1_rate']:.0f}% TP2 {s['tp2_rate']:.0f}% "
            f"L {s['long_n']}/${s['long_net']:+,.0f} S {s['short_n']}/${s['short_net']:+,.0f}")


# ----------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--refresh", action="store_true", help="refetch Yahoo data")
    ap.add_argument("--trials", type=int, default=1000)
    ap.add_argument("--json", default="/tmp/donchian_etf_results.json")
    args = ap.parse_args()

    results = {"generated_ct": datetime.now(CT).isoformat(), "timeframes": {}}
    for tf in TIMEFRAMES:
        frames, all_trades, coverage = {}, [], {}
        for symbol in SYMBOLS:
            df = add_indicators(prepare(fetch(symbol, tf, args.refresh), tf))
            frames[symbol] = df
            signals = find_signals(df, tf)
            trades = run_leg(df, signals, symbol, tf)
            all_trades.extend(trades)
            finite = df[np.isfinite(df["adx"]) & np.isfinite(df["atr_pct"])]
            coverage[symbol] = {
                "bars": len(df),
                "first": df.index.min().isoformat(),
                "last": df.index.max().isoformat(),
                "signals": len(signals),
                "stats": stats(trades),
                "gate_bars_pct": {
                    "atr_in_band": float(np.mean(
                        finite["atr_pct"].between(ATR_PCT_MIN, ATR_PCT_MAX)) * 100),
                    "atr_above_band": float(np.mean(
                        finite["atr_pct"] > ATR_PCT_MAX) * 100),
                    "adx_ge_30": float(np.mean(finite["adx"] >= TREND_ADX_MIN) * 100),
                    "trending_and_adx30": float(np.mean(
                        (finite["regime"] == TRENDING)
                        & (finite["adx"] >= TREND_ADX_MIN)) * 100),
                },
            }
            print(f"[{tf}] {symbol} bars={len(df)} "
                  f"{df.index.min().date()}..{df.index.max().date()} "
                  f"signals={len(signals)}  {fmt(stats(trades))}")
        all_trades.sort(key=lambda x: x["entry_time"])
        pooled = stats(all_trades)
        print(f"[{tf}] POOLED  {fmt(pooled)}")

        # IS/OOS: chronological halves by calendar midpoint of coverage.
        starts = [pd.Timestamp(c["first"]) for c in coverage.values()]
        ends = [pd.Timestamp(c["last"]) for c in coverage.values()]
        mid = min(starts) + (max(ends) - min(starts)) / 2
        is_t = [t for t in all_trades if pd.Timestamp(t["entry_time"]) < mid]
        oos_t = [t for t in all_trades if pd.Timestamp(t["entry_time"]) >= mid]
        print(f"[{tf}] IS  (<{mid.date()})  {fmt(stats(is_t))}")
        print(f"[{tf}] OOS (>={mid.date()})  {fmt(stats(oos_t))}")

        by_year = {}
        for year in sorted({t["year"] for t in all_trades}):
            ys = stats([t for t in all_trades if t["year"] == year])
            by_year[str(year)] = ys
            print(f"[{tf}] {year}  {fmt(ys)}")

        baseline = random_baseline(frames, all_trades, tf, args.trials)
        print(f"[{tf}] RANDOM baseline (ungated): actual exp "
              f"${baseline['actual_expectancy']:+,.0f}/t vs trial median "
              f"${baseline['trial_expectancy_median']:+,.0f}, p75 "
              f"${baseline['trial_expectancy_p75']:+,.0f}, p90 "
              f"${baseline['trial_expectancy_p90']:+,.0f} -> "
              f"{baseline['percentile']:.1f}th pct, {baseline['verdict']} "
              f"({baseline['trials']} trials, placed "
              f"{baseline['placed_mean']:.1f}/{baseline['intended_per_trial']})")
        baseline_gated = None
        if not TIMEFRAMES[tf]["daily"]:
            baseline_gated = random_baseline(frames, all_trades, tf,
                                             args.trials, gate_restricted=True)
            print(f"[{tf}] RANDOM baseline (gate-restricted): actual exp "
                  f"${baseline_gated['actual_expectancy']:+,.0f}/t vs trial "
                  f"median ${baseline_gated['trial_expectancy_median']:+,.0f}, "
                  f"p75 ${baseline_gated['trial_expectancy_p75']:+,.0f}, p90 "
                  f"${baseline_gated['trial_expectancy_p90']:+,.0f} -> "
                  f"{baseline_gated['percentile']:.1f}th pct, "
                  f"{baseline_gated['verdict']} ({baseline_gated['trials']} "
                  f"trials, placed {baseline_gated['placed_mean']:.1f}/"
                  f"{baseline_gated['intended_per_trial']})")

        # Per-symbol baselines (live trades MNQ only; QQQ row is that leg).
        per_symbol_baseline = {}
        if not TIMEFRAMES[tf]["daily"]:
            for symbol in SYMBOLS:
                sym_trades = [t for t in all_trades if t["symbol"] == symbol]
                if len(sym_trades) < 10:
                    continue
                entry = {}
                for gated in (False, True):
                    b = random_baseline({symbol: frames[symbol]}, sym_trades,
                                        tf, args.trials, gate_restricted=gated)
                    entry["gate_restricted" if gated else "ungated"] = b
                    print(f"[{tf}] {symbol} RANDOM "
                          f"({'gate-restricted' if gated else 'ungated'}): "
                          f"actual ${b['actual_expectancy']:+,.0f}/t vs median "
                          f"${b['trial_expectancy_median']:+,.0f}, p90 "
                          f"${b['trial_expectancy_p90']:+,.0f} -> "
                          f"{b['percentile']:.1f}th pct, {b['verdict']}")
                per_symbol_baseline[symbol] = entry

        from collections import Counter
        results["timeframes"][tf] = {
            "coverage": coverage, "pooled": pooled,
            "is_oos_midpoint": mid.isoformat(),
            "is": stats(is_t), "oos": stats(oos_t),
            "by_year": by_year, "baseline": baseline,
            "baseline_gate_restricted": baseline_gated,
            "per_symbol_baseline": per_symbol_baseline,
            "exit_reasons": dict(Counter(t["exit_reason"] for t in all_trades)),
            "trades": all_trades,
        }
        print()

    with open(args.json, "w") as fh:
        json.dump(results, fh, indent=1, default=str)
    print(f"JSON written to {args.json}")


if __name__ == "__main__":
    main()
