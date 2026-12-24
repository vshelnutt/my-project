# Grok two checks on the 259-session cache — 2026-12-24

Script: `tools/backtest_checks_20261224.py`, seed 20261224, 1,000
trials per variant/period. No retuning, no rule changes. Actuals and
IS/OOS slicing as in docs/backtest-followup-2026-12-24.md (MNQ,
shared replay, IS to 2026-06-25, OOS from 2026-06-26).

**Verdict: Grok's look-ahead point was right and material. The
original Donchian 7.2th percentile was contaminated — random entries
could precede the breakout and ride the drift that caused it. On
cleaner nulls Donchian is unproven, not timing-negative: 87.9th
percentile after-entry (inconclusive band), 70.3rd on gate-on days
(fail). Neither passes the >90 bar. The two Nov MR trades are clean
fills on continuous bars — but they are the entire MR profit: without
them MR full is −$586, PF 0.92.**

## 1. Donchian baseline look-ahead

Original matched baseline (same days/sides/windows/bracket/costs/
risk rules): full **7.2th** percentile, trial median +$124.65/trade
vs actual +$44.66. Conditioning on "a breakout happened today" and
allowing random entries before it hands the random side the
pre-breakout drift for free.

### (a) Random entries only after the actual entry time

Same days, trades/day, side sequence, bracket, costs, one-position/
cooldown/2-strike/$750-kill; each random entry drawn only from
Donchian-window bars strictly after that trade's actual entry stamp
(backtest stamps are bar-close times, so this is ≥1 minute after the
fill bar opens).

| Period | Actual avg $/t | PF | Expectancy %ile | PF %ile | Trial avg med/p75/p90 | Trial PF med/p90 | Placement |
|---|---|---|---|---|---|---|---|
| Full (83t) | +$44.66 | 1.18 | **87.9** | 82.8 | −$4.03/+$23.63/+$50.23 | 0.98/1.26 | 0.91 |
| IS (37t) | +$20.67 | 1.07 | **77.6** | 73.6 | −$23.58/+$16.40/+$55.43 | 0.90/1.30 | 0.93 |
| OOS (46t) | +$63.95 | 1.28 | **81.2** | 76.3 | +$9.03/+$50.37/+$87.22 | 1.04/1.50 | 0.89 |

Removing pre-breakout entries collapses the random median from
+$125/trade to −$4/trade. Actual entry timing beats random-later
entries on the same days — but this null still conditions on the
breakout day, direction, and approximate time, all favorable
information, so 87.9th is an upper-bound read: **inconclusive
(75–90 band), not a pass.**

### (b) Random entries on gate-on days, chosen at window open

Day universe from information available at 08:50 CT only: last
completed 15m bucket ADX15 ≥30, 0.15 ≤ ATR15% ≤ 0.75, EMA20/50
trend15 UP/DOWN (live Donchian gate, completed-bucket semantics).
Each trial samples as many gate-on days as the actual traded
(with replacement — the universe is smaller than the actual day
count), assigns the actual day-groups (trades/day + side sequence,
side mix matched; direction not forced trend-aligned), random
entry times in the 08:50–14:55 window, same bracket/costs/risk
rules.

Gate universe: **56/259 days gate-on at open** (IS 28/129, OOS
28/130; trend mix 22 UP / 34 DOWN). Only **21 of the 68 actual
Donchian trade days were gate-on at the open** — the gate mostly
turns on intraday, so this universe is a different, harsher day set
than the one the leg actually trades.

| Period | Actual avg $/t | PF | Expectancy %ile | PF %ile | Trial avg med/p75/p90 | Trial PF med/p90 | Placement |
|---|---|---|---|---|---|---|---|
| Full (83t) | +$44.66 | 1.18 | **70.3** | 67.4 | +$10.41/+$51.90/+$87.49 | 1.05/1.45 | 0.89 |
| IS (37t) | +$20.67 | 1.07 | **45.4** | 43.9 | +$32.84/+$97.48/+$157.39 | 1.15/1.89 | 0.91 |
| OOS (46t) | +$63.95 | 1.28 | **76.7** | 75.3 | +$3.20/+$58.05/+$111.89 | 1.01/1.60 | 0.87 |

**FAIL full/IS (<75), inconclusive OOS.** Random entries on
strong-trend-at-open days with the Donchian bracket do about as
well as the leg. Caveats: with-replacement day sampling,
direction not trend-aligned (random side can fight the 15m trend,
which biases this null *against* random, i.e. in the leg's favor),
and gate-at-open ≠ gate-at-entry.

### Read

The follow-up doc's "Donchian timing subtracts" was overstated —
that was mostly look-ahead in the null. Corrected: entry timing
adds something versus random-later on breakout days, day selection
adds nothing measurable versus random on gate-on days, and no
clean null clears >90. Donchian remains **unproven**; Jan 13 /
30-live-trade review rules unchanged.

## 2. The two Nov MR trades (+$3,357)

Both SHORT 3 MNQ, exact front month **MNQZ6** (fetched =
intended, segment 2026-09-11 → 2026-12-11), 405/405 RTH 1m bars,
0 flat bars, 0 minute gaps both days. Backtest stamps are bar-close
times; fills map to the bar opening one minute before the stamp.
Entry = next-bar open − 1 tick slippage; TP1/TP2 = limit fills
inside the bar range, no gap-through opens; runner (fixed initial
stop, no trail) flattened 15:15 CT at last bar close + 1 tick.
Stop-wins same-bar convention applied throughout. No bad prints:
both days are continuous tape (hourly closes below).

### 2026-11-06 — SHORT 3 @ 27,346.00, +$744.28

Entry stamp 08:56 CT, fill bar 08:55 (o 27,346.25, h 27,357.00,
l 27,317.50, c 27,318.25); prior bar 08:54 spiked to 27,423.25 and
closed 27,346.75. Stop 27,428.04 never touched (max adverse
36.25 pts vs 82.04-pt stop distance; day high 27,425.00 printed
before entry).

| Leg | Stamp CT | Price | Pts vs entry | Fill bar (open stamp) OHLC |
|---|---|---|---|---|
| TP1 ×1 | 08:57 | 27,305.00 | +41.00 | 08:56: 27,318.00/27,321.00/27,282.50/27,302.50 |
| TP2 ×1 | 09:04 | 27,264.00 | +82.00 | 09:03: 27,294.75/27,305.00/27,261.50/27,285.75 |
| FLATTEN ×1 | 15:15 | 27,095.00 | +251.00 | 15:14 close 27,094.75 + 1 tick |

Day: open 27,168.50, range 436.50 pts (27,425.00–26,988.50),
largest 1m close move 87.75 pts at 08:36. Hourly closes: 09:00
27,355.25 → 10:00 27,185.75 → 12:00 27,053.75 → 15:00 27,078.50.
Ordinary volatile day; runner captured a 251-pt fade. Plausible.

### 2026-11-20 — SHORT 3 @ 26,434.00, +$2,612.78

Entry stamp 09:01 CT, fill bar 09:00 (o 26,434.25, h 26,504.75,
l 26,433.50, c 26,461.75). **Close call:** entry-bar high
26,504.75 came 8.55 pts from the 26,513.30 stop; max adverse
70.75 pts vs 79.30-pt stop distance. Stop never touched.

| Leg | Stamp CT | Price | Pts vs entry | Fill bar (open stamp) OHLC |
|---|---|---|---|---|
| TP1 ×1 | 09:02 | 26,394.25 | +39.75 | 09:01: 26,463.00/26,468.75/26,372.75/26,382.75 |
| TP2 ×1 | 09:03 | 26,354.75 | +79.25 | 09:02: 26,383.50/26,403.00/26,345.50/26,352.00 |
| FLATTEN ×1 | 15:15 | 25,244.75 | +1,189.25 | 15:14 close 25,244.50 + 1 tick |

Day: open 26,322.00, high 26,504.75, low 24,976.00, range
1,528.75 pts (−4.1% close-to-open), largest 1m close move
157.50 pts at 14:45 (a bounce bar inside a continuous selloff:
14:44 c 25,117.25 → 14:45 c 25,274.75 → 14:50 c 25,216.50, no
isolated print). Hourly closes: 09:00 26,461.75 → 10:00
25,861.25 → 11:00 25,650.50 → 12:00 25,586.75 → 14:00 25,326.50
→ 15:00 25,231.75. A genuine crash day, traded continuously;
the runner rode 1,189 pts because the fixed stop sat above and
nothing trailed it out. Fill mechanics clean; the *size* is one
day's tail, not a data error.

### MR with / without the two Nov trades

| Period | With Nov | Without Nov |
|---|---|---|
| Full | 47t, **+$2,771, PF 1.38**, +$58.96/t | 45t, **−$586, PF 0.92**, −$13.02/t |
| OOS | 26t, **+$3,035, PF 1.74**, +$116.72/t | 24t, **−$322, PF 0.92**, −$13.43/t |

MR's dollar edge is two runner tails. Its 99.9th-percentile
baseline read survives because random MR-bracket entries lose
far worse (−$92/trade median) — timing is real, expectancy is
tail-dependent. No setting change from this (would be retuning).
