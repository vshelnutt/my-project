# Backtest follow-ups on exact-contract cache — 2026-12-24

Grok follow-ups 1–5 on the 259-session cache
(docs/backtest-cache-fix-2026-12-24.md). Script:
`tools/backtest_followup_20261224.py`, seed 20261224, 1,000 trials.
No retuning, no rule changes.

Actuals: MNQ trades from the shared MR+Donchian replay under current
settings (the old-vs-new table), split per leg. IS = first 129
sessions (to 2026-06-25), OOS = last 130 (from 2026-06-26); trades
sliced by Chicago close date, baseline matched on entry days.

## 1. Matched random-entry baseline on the backtest itself

Same days, same trades/day, same long/short sequence (entry-time
order), leg windows/bracket (MR 08:50–11:30/13:30–14:45 CT,
0.30/0.30; Donchian 08:50–14:55 CT, 0.40/0.60 trail 0.30), same
costs, one-position/cooldown/2-strike/$750-kill simulated
(`random_baseline.py` machinery). Ungated — no gate_state exists
for backtest days — so percentiles are biased upward by an unknown
amount and the >90th PASS margin applies. Verdict = per-trade
expectancy percentile; PF percentile and trial PF distribution
alongside. Placement 0.90–1.00 (information only).

### MNQ MR (median hold 97m full)

| Period | Trades/days | Net | PF | Avg $/t | Expectancy %ile | PF %ile | Trial PF p50/p75/p90 | Trial avg med/p90 |
|---|---|---|---|---|---|---|---|---|
| Full | 47/45 | +$2,771 | 1.38 | +$58.96 | **99.9** | 99.9 | 0.57/0.73/0.87 | −$91.73/−$22.66 |
| IS | 21/21 | −$264 | 0.92 | −$12.55 | **97.1** | 97.1 | 0.39/0.54/0.68 | −$134.26/−$52.84 |
| OOS | 26/24 | +$3,035 | 1.74 | +$116.72 | **98.7** | 97.7 | 0.76/1.02/1.27 | −$51.28/+$45.82 |

MR timing beats matched random decisively in every slice — random
entries with the MR bracket lose heavily (median trial −$92/trade
full), so even the net-negative IS slice sits at the 97th
percentile. Caveats: ungated random includes tape the ADX/ATR
gates would reject (bias upward, size unknown — but the margin
here is ~150 $/trade vs the trial median, far beyond a plausible
gate effect); OOS net is concentrated (Nov: 2 trades, +$3,357 of
the +$3,035 OOS total).

### MNQ Donchian (median hold 79m full)

| Period | Trades/days | Net | PF | Avg $/t | Expectancy %ile | PF %ile | Trial PF p50/p75/p90 | Trial avg med/p90 |
|---|---|---|---|---|---|---|---|---|
| Full | 83/68 | +$3,707 | 1.18 | +$44.66 | **7.2** | 6.3 | 1.67/1.92/2.21 | +$124.65/+$188.80 |
| IS | 37/32 | +$765 | 1.07 | +$20.67 | **15.7** | 14.1 | 1.46/1.80/2.20 | +$90.47/+$181.06 |
| OOS | 46/36 | +$2,942 | 1.28 | +$63.95 | **11.9** | 11.3 | 1.83/2.26/2.71 | +$149.47/+$243.95 |

Donchian fails the matched baseline in every slice, same as the
ETF-proxy study: random entries on the same days/sides with the
same bracket make ~3x the per-trade dollars. The leg inherits
day/side selection (trade with the trend on trending days) and
the breakout-cross entry gives much of it back. Dollar-positive,
timing-negative. Ungated bias runs in Donchian's favor here and
it still fails.

### Hold-time-matched sensitivity (timing only)

Random entry same day/window/side, exit after the actual trade's
hold minutes, same costs, no bracket/risk rules. Expectancy
percentile: MR full 98.1 / IS 98.4 / OOS 86.2; Donchian full
0.2 / IS 2.0 / OOS 2.3. Same conclusion both ways.

## 2. Costs in the old-vs-new table — confirmed net

Yes: both sides net of commission + slippage, same fill model
(`backtest.py` docstring, defaults unchanged across the refetch).
Per trade (3 contracts): commission $0.62/contract/side =
$1.86 entry + $1.86 exits = **$3.72/trade**; slippage 1 tick
adverse on entry and on market exits (stop/trail/flatten) =
0.25 pt × $2/pt × 3 = **$1.50 per slipped side** (MNQ; MES/M2K
$5/pt → $3.75). Passive TP1/TP2 limits fill at the limit, no
slippage. Typical all-in cost drag ≈ $5.22–$6.72/trade plus
stop gap-through beyond the tick when the bar opens past the stop.

## 3. MNQ Donchian longs vs shorts

| Side | Full | IS | OOS |
|---|---|---|---|
| Long | 35t +$2,847 PF 1.36 (+$81/t) | 15t +$710 PF 1.19 | 20t +$2,137 PF 1.51 |
| Short | 48t +$859 PF 1.07 (+$18/t) | 22t +$55 PF 1.01 | 26t +$805 PF 1.13 |

Longs carry the leg; shorts are ~breakeven IS and thin OOS.
Both sides still fail the random baseline above (matched side
sequence), so this is drift inheritance, not timing edge.
No setting change made from this split (would be retuning).

## 4. Monthly PF/net (close month)

MNQ MR: Jan 4t +$403 PF 1.86 · Feb 4t −$513 PF 0.44 · Mar 1t
+$70 · Apr 4t −$335 PF 0.27 · May 5t +$839 PF 2.53 · Jun 6t
−$758 PF 0.30 · Jul 7t −$1,393 PF 0.20 · Aug 5t +$1,282 PF 6.57 ·
Sep 4t +$127 PF 1.24 · Oct 3t −$159 PF 0.81 · Nov 2t +$3,357
(no losses) · Dec 2t −$148 PF 0.71.
IS losses were spread (Feb/Apr/Jun negative, Jan/May positive),
not one stretch; the OOS total is one month (Nov, 2 trades).

MNQ Donchian: Dec25 1t −$622 · Jan 6t −$792 PF 0.52 · Feb 6t
−$366 PF 0.81 · Mar 9t +$585 PF 1.30 · Apr 4t −$197 PF 0.84 ·
May 5t +$1,687 PF 2.83 · Jun 7t +$430 PF 1.19 · Jul 8t +$309
PF 1.19 · Aug 7t +$1,529 PF 4.57 · Sep 5t −$2,244 PF 0.07 ·
Oct 8t +$2,140 PF 2.38 · Nov 8t −$111 PF 0.96 · Dec 9t +$1,358
PF 1.73.
Lumpy both halves; Sep alone (−$2,244, 5t) erases most of OOS
gains around it. No clean regime story at this trade count.

## 5. Jan 13 pre-commitment

Written into AGENTS.md 2026-12-24, before more live trades:
Jan 13 will be "insufficient sample" (live journal MR 0,
Donchian 1 at writing; neither leg reaches ≥30 trades/≥10 days
by then), no verdict, no loosening. Next review when each leg
hits ≥30 closed live journal trades over ≥10 distinct days,
judged under the pre-registered rules unchanged.
