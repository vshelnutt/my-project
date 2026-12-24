# Donchian (T3) long-history study on ETF proxies — FIX2, 2026-12-24

Read-only research. No settings changed, nothing committed by this study,
paper only. Script: `tools/donchian_etf_study.py`
(`.venv-hal/bin/python tools/donchian_etf_study.py --trials 1000`;
Yahoo data cached under `/tmp/donchian_etf_cache`, results JSON to
`/tmp/donchian_etf_results.json`). Seed 20261224, 1,000 random trials.

## Verdict up front

**The Donchian breakout timing does not beat matched random entries on
any timeframe or symbol tested, except one small cell.** Pooled
expectancy sits at the **2.4th percentile** (15m) and **0.0th
percentile** (1h) of the ungated random-entry baseline, and still fails
(23.9th / 6.3th) when random entries are restricted to gate-passing
bars. The pre-registered pass line is >90th percentile; 75–90 is
inconclusive; below 75 is fail. QQQ/MNQ — the only symbol live trades —
fails everywhere too (15m: 15.1th ungated / 31.0th gate-restricted;
1h: 1.0th / 25.7th). The lone pass is IWM 15m gate-restricted
(98.3th, n=30 over ~60 days); its ungated twin is 67.8th (fail), and
with 14 baseline cells run, one pass is what noise looks like.

The leg is net positive in dollars on both intraday windows (15m
+$5,000 PF 1.42; 1h +$4,141 PF 1.12), but random entries on the same
days, same side mix, same bracket make **more** (median +$143/trade
vs actual +$60 on 15m; +$66 vs +$16 on 1h). What carries the P&L is
day/side selection (trading only strong-trend days, in the trend
direction) plus the bracket shape — entering *after* the 20-bar
breakout cross gives back part of that versus entering at a random
time the same day. That is the same direction as the Dec 22 paper loss
pattern (late breakout entry, full stop), now measured over 267 trades.

This is ETF-proxy evidence with stated adaptations (below), not the
live 5m/15m futures leg itself. It does not override the Jan 13
forward-paper review; it is one more reason the forward sample, not
in-sample sweeps, has to carry the keep/kill call.

## Data limits — read this before the numbers

Yahoo intraday history is capped, and no amount of asking changes it:

| Timeframe | Yahoo cap | Actual coverage used |
|---|---|---|
| 15m | ~60 days | 2026-10-01 → 2026-12-23 (1,522 bars/symbol) |
| 1h | ~730 days | 2024-01-30 → 2026-12-23 (~4,344 bars/symbol) |
| 1d | decades | 2018-01-02 → 2026-12-23 (2,257 bars/symbol) |

**There is no 2018+ intraday ETF history on Yahoo.** The 2020 crash and
2022 bear cannot be tested intraday this way. The daily-bar variant
below covers 2018+ for regime context only and is a different
timeframe/strategy shape — and, as shown there, the live ATR% band
transplanted to daily bars almost never lets it trade at all.

## Method and adaptations

Live T3 as specified: 20-bar Donchian fresh cross (close crosses prior
20 bars' high/low, previous close not already beyond), TRENDING regime
(ATR% in [0.15, 0.75], classifier ADX ≥ 25) plus live floor
`TREND_ADX_MIN = 30`, EMA20/50 trend aligned with the breakout, entry
next bar open, signal-bar close inside 08:50–14:55 CT, bracket stop
0.40% / TP1 1 @ +0.30% / TP2 1 @ +0.60% / runner trail 0.30%
tightening to 0.06% past +0.40% (note: TP2 at +0.60% means the runner
is *always* already past the tighten threshold, so the effective
runner trail is 0.06% from activation), 3 contracts, flatten at last
RTH bar close (15:00 CT ≈ the 15:05 rule). Costs $0.62/contract/side
($3.72/trade) + 1 tick adverse slippage on entry and market exits
(stop/trail/flatten); TP limit fills unslipped. Indicator math is the
repo's own (`indicators.adx_series/atr_series/ema_series`,
`regime.classify_regime`).

Adaptations, stated plainly:

- **Signal + regime + trend all on the study timeframe** (live: 5m
  signal, 15m regime/trend). Channel = 20 bars of that timeframe
  (live 100 min; 15m study 5 h; 1h study 20 h; daily 20 d). ATR% band
  and ADX ≥ 30 kept numerically identical on every timeframe — no
  rescaling, no retuning — so the 0.75% ATR ceiling binds more as bars
  get longer (bars above band: 15m 0–4%, 1h 6–19%, daily 93–100%).
- **RTH-only ETF bars**: no overnight Globex warmup like the live 24h
  futures feed; channel/EMA/ADX/ATR span session boundaries. Raw
  unadjusted prices (ex-dividend drops remain).
- **One open position per symbol** (live flat lock). No cross-symbol
  caps, cooldowns, 2-strike, or $750 kill — pooled is the sum of
  independent per-symbol streams with cross-symbol overlaps allowed.
  Live portfolio rules would trim some trades (and some worst days).
- **Bar-OHLC fills, pessimistic ordering**: if one bar's range covers
  both stop and an unfilled TP, stop fills first. Runner trail anchors
  to extremes from bars after the TP2 bar; tighten latches on the
  extreme (live re-evaluates on current profit).
- **Dollar conversion** (approximation by ETF construction):
  $/contract = pct move × ratio × ETF price × multiplier, with
  SPY→MES ratio 10 × $5, QQQ→MNQ ratio 40 × $2, IWM→M2K ratio 10 × $5
  (i.e. $ per 1% per contract ≈ 0.5·SPY, 0.8·QQQ, 0.5·IWM). Verified
  against Yahoo futures closes 2026-12-24: ES/SPY 10.12, NQ/QQQ 41.51,
  RTY/IWM 10.15 — so MES/M2K dollars are ~1–2% light, MNQ ~3.6% light.
  Ticks: MES/MNQ 0.25, M2K 0.10.
- **Random baseline** mirrors `random_baseline.py` conventions: same
  days, same trades/day per symbol, same long/short sequence, random
  entry bar in the same window, same bracket/costs/one-position rule,
  percentile on per-trial mean net $/trade. Primary = ungated (per
  study spec); secondary gate-restricted draws (random bar must follow
  a TRENDING + ADX ≥ 30 + trend-aligned bar) labeled as such. Daily
  baseline uses random entry days (same-day matching is meaningless
  when entry is next-day).

## 15m — 2026-10-01 → 2026-12-23 (~60 days, the Yahoo cap)

| Slice | n (days) | Win | Net | $/trade | PF | MaxDD | Worst day | TP1/TP2 hit |
|---|---|---|---|---|---|---|---|---|
| SPY→MES | 25 (18) | 52% | +$342 | +$14 | 1.08 | −$2,629 | −$1,694 | 48%/24% |
| QQQ→MNQ | 28 (20) | 61% | +$3,617 | +$129 | 1.60 | −$1,935 | −$642 | 61%/39% |
| IWM→M2K | 30 (24) | 53% | +$1,041 | +$35 | 1.70 | −$310 | −$176 | 50%/40% |
| **Pooled** | **83 (32)** | **55%** | **+$5,000** | **+$60** | **1.42** | **−$3,913** | **−$1,516** | **53%/35%** |
| IS (<2026-11-12) | 31 (14) | 58% | +$3,378 | +$109 | 1.94 | −$827 | −$612 | 55%/39% |
| OOS (≥2026-11-12) | 52 (18) | 54% | +$1,622 | +$31 | 1.19 | −$3,913 | −$1,516 | 52%/33% |

Longs 30 / +$1,776; shorts 53 / +$3,224 (Oct–Dec tape leaned short;
IS shorts +$4,131 vs OOS shorts −$907 — the edge flipped sign between
halves). Gross +$5,309, commissions $309. Exits: flatten 31, stop 26,
trail 14, trail-gap 12. Worst pooled day −$1,516 is roughly double the
live $750 kill (no kill/caps simulated — see adaptations).

Random baseline (1,000 trials, placed ~71/83 per trial):

| Slice | Actual $/t | Trial median | p75 | p90 | Percentile | Verdict |
|---|---|---|---|---|---|---|
| Pooled ungated | +$60 | +$143 | +$167 | +$191 | **2.4th** | FAIL |
| Pooled gate-restricted | +$60 | +$84 | +$109 | +$132 | **23.9th** | FAIL |
| SPY ungated / gated | +$14 | +$208 / +$112 | — | +$294 / +$198 | 0.5th / 6.7th | FAIL |
| QQQ ungated / gated | +$129 | +$226 / +$172 | — | +$334 / +$284 | 15.1th / 31.0th | FAIL |
| IWM ungated / gated | +$35 | +$25 / −$6 | — | +$50 / +$18 | 67.8th / **98.3th** | FAIL / PASS |

## 1h — 2024-01-30 → 2026-12-23 (~730 days, the Yahoo cap)

| Slice | n (days) | Win | Net | $/trade | PF | MaxDD | Worst day | TP1/TP2 hit |
|---|---|---|---|---|---|---|---|---|
| SPY→MES | 91 (90) | 57% | +$263 | +$3 | 1.02 | −$3,393 | −$475 | 32%/8% |
| QQQ→MNQ | 97 (95) | 57% | +$4,554 | +$47 | 1.26 | −$3,493 | −$722 | 40%/19% |
| IWM→M2K | 79 (72) | 47% | −$677 | −$9 | 0.87 | −$1,580 | −$324 | 46%/22% |
| **Pooled** | **267 (179)** | **54%** | **+$4,141** | **+$16** | **1.12** | **−$6,722** | **−$1,125** | **39%/16%** |
| IS (<2025-07-12) | 124 (82) | 48% | −$3,259 | −$26 | 0.79 | −$5,036 | −$991 | 34%/10% |
| OOS (≥2025-07-12) | 143 (97) | 59% | +$7,400 | +$52 | 1.41 | −$2,864 | −$1,125 | 43%/21% |
| 2024 (from Jan 30) | 100 (64) | 51% | −$453 | −$5 | 0.96 | −$2,066 | −$779 | 36%/12% |
| 2025 | 68 (48) | 49% | −$2,440 | −$36 | 0.73 | −$3,603 | −$1,037 | 31%/9% |
| 2026 | 99 (67) | 61% | +$7,034 | +$71 | 1.53 | −$2,761 | −$1,125 | 47%/24% |

Longs 189 / +$6,894; shorts 78 / −$2,753 (shorts lose in every year
except 2026; 2024 shorts −$2,874 on 19 trades). All of the profit is
2026 — 2024–2025 pooled is −$2,893, PF < 1 both years, IS half PF
0.79. That is the same "all profit in the recent half" shape the repo
backtests kept producing. Gross +$5,134, commissions $993 (24% of
gross eaten by commissions alone at this expectancy). Exits: flatten
150 (56% — on 1h bars the bracket usually doesn't resolve intraday),
stop 87, trail 16, trail-gap 14.

Random baseline (1,000 trials, placed ~259/267 ungated):

| Slice | Actual $/t | Trial median | p75 | p90 | Percentile | Verdict |
|---|---|---|---|---|---|---|
| Pooled ungated | +$16 | +$66 | +$75 | +$83 | **0.0th** | FAIL |
| Pooled gate-restricted | +$16 | +$34 | +$43 | +$51 | **6.3th** | FAIL |
| SPY ungated / gated | +$3 | +$40 / +$20 | — | +$63 / +$44 | 2.6th / 14.6th | FAIL |
| QQQ ungated / gated | +$47 | +$127 / +$64 | — | +$167 / +$103 | 1.0th / 25.7th | FAIL |
| IWM ungated / gated | −$9 | +$22 / +$11 | — | +$37 / +$26 | 0.5th / 4.1th | FAIL |

Why random wins: the baseline inherits the leg's day and side
selection (strong-trend days, trade with the trend), so random entries
collect the same intraday drift — but they enter at an average price
instead of after a 20-bar breakout has already extended, with the same
0.40% stop. The breakout cross, as an entry trigger, subtracts value
versus that counterfactual on both timeframes. Gate-restricting the
random draws (fairer, mirrors the live baseline's preferred mode)
shrinks the gap but does not close it.

## Daily variant 2018+ — different timeframe, regime context only

Same rules on daily bars, entry next day open, **no EOD flatten**
(impossible on daily bars), hard flatten at close 20 trading days
after entry (never bound). Result: **9 trades in 9 years, −$1,196,
PF 0.26, all long, zero shorts** — SPY 8, QQQ 1, IWM 0. The live ATR%
band [0.15, 0.75] passes only 7% of SPY daily bars and ~0% of
QQQ/IWM daily bars (daily ATR% is almost always > 0.75), so the regime
gate is shut nearly permanently at this timeframe. There were **zero
trades in the 2020 crash and zero in the 2022 bear** — the three 2020
trades are all January, pre-crash (+$214 combined). Years with trades:
2019 (4, −$676), 2020 (3, +$214), 2024 (1, −$344), 2025 (1, −$390).
Random-day baseline: actual −$133/t vs trial median −$54, 24.4th
percentile, FAIL — on n=9, which decides nothing either way.

Takeaway is about the gate, not the leg: the ATR% band is calibrated
to 15m bars and does not transplant. Any longer-timeframe or
higher-vol-regime version of this leg needs its own band, which would
be a new strategy requiring its own forward test — not a retune to
make from this study.

## What this does and doesn't say

- It does **not** test the exact live leg (5m signal / 15m regime,
  24h futures bars, portfolio caps/cooldowns/kill, MNQ-only). The 15m
  study is the closest shape; the 1h study is the longest sample.
  Both fail the random baseline the same way, which is the robust
  part of the result.
- Dollar figures are approximations (±~1–4% by symbol, above) and
  pooled worst days exceed the live $750 kill because caps/kill are
  not simulated.
- No parameter was changed or swept. Nothing here justifies loosening
  or tightening anything before Jan 13; if anything it argues the
  Donchian leg's forward sample needs to clear the >90th-percentile
  bar on its own live journal, exactly as pre-registered, because the
  proxy history does not clear it.
