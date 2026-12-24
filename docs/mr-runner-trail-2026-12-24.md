# MR runner trail 0.00% vs 0.12% — backtest study 2026-12-24

Study only. No live code/settings edited, nothing committed. Script: `tools/mr_runner_backtest_20261224.py`; JSON: `/tmp/mr_runner.json`.

## Verdict

**Headline wash, opposite signs by slice: the 0.12% trail is -147.72 on MNQ MR full vs trail 0 (IS +1,279.78, OOS -1,427.50).** November is the whole OOS story: Nov MR net +3,357.06 old -> +825.06 new (-2,532.00, the trail cuts the two crash-day runner tails), while ex-November full reverses to -585.90 old (PF 0.92) vs +1,798.38 new (PF 1.24), +2,384.28. So the trail helps ex-November / in IS and hurts only by capping November-style tails. Runner contract alone: 22 runners +3,943.72 old (range -185.24..+2,377.26) -> 22 runners +3,892.72 new (range +89.26..+282.76, every runner a win) — it trades tail capture for locked runner gains and removes runner stop-outs. After-entry random baseline: new bracket 50.3th percentile full (IS 62.9, OOS 42.2), old bracket 62.4th (IS 27.4, OOS 75.8) — neither clears the >90 bar; conditioning on the actual day/side/after-entry timing already makes random MR-bracket entries profitable (trial median +54.50/trade, new). Breakeven-after-TP1 diagnostic: BE+trail 0 +3,011.44 full, BE+trail 0.12 +1,516.22 full — diagnostic only, no promotion. In-sample, ~47 trades: evidence about exit shape, not proof; forward paper under the restored 0.12 spec is the test that counts.

## Method

- Exact-contract cache, 259 sessions (2025-12-24 .. 2026-12-24); IS first 129 sessions to 2026-06-25, OOS last 130 from 2026-06-26; trades sliced by Chicago close date. One continuous shared MR+Donchian replay per variant (`bt.run_symbol_breakdown`, as in `tools/backtest_followup_20261224.py`).
- In-memory settings copies of current `settings.json` with only `TRAIL_PCT`/`trail_pct`/`trailing_pct` overridden: old 0.0 vs new 0.12. Everything else current: stop 0.30% / TP1 +0.15% x1 / TP2 +0.30% x1 (static), ADX15<25 chop gate, ATR15%>=0.15 floor, 3-index confluence required, MR windows 08:50-11:30 / 13:30-14:45 CT, Donchian leg on (`STRATEGY_MODE=both`, TREND_ADX_MIN=30), qty 3.
- Trail mechanics as coded: armed only after TP1+TP2 both fill; born at breakeven; ratchets from the favorable extreme at 0.12% of entry, tightening to 0.06% once runner profit exceeds +0.40%. Trail exits start the bar after arming. Old: no trail, runner rides the fixed -0.30% stop to a 15:15 CT flatten.
- **Shared-capacity caveat:** `run_symbol_breakdown` does not read `ACTIVE_SYMBOLS`; MES/MNQ/M2K MR + Donchian all trade and compete for the flat lock / same-side cap / cooldowns / 2-strike / $750 kill / drawdown shield, even though live `ACTIVE_SYMBOLS=["MNQ"]`. MNQ MR below is the MNQ slice of that all-symbol replay (same basis as the Dec 24 follow-up study, whose old-trail MNQ MR +$2,771/47t this reproduces). MES/M2K MR therefore come from the same replay; a separate ACTIVE=all variant would be the identical replay.
- Costs net: $0.62/contract/side commission ($3.72/trade), 1-tick adverse slippage on entry and market exits (stop/runner/flatten; MNQ $1.50 per slipped side at qty 3), TP limits fill at the level, stop wins same-bar ties, gap-through stops fill at the bar open minus/plus slippage.
- `settings.json` sha256 before/after identical: `46cf25d15a5e69ea...` (never written).

## MNQ MR old vs new

| Slice | Trades | Net $ | PF | Avg $/t | Avg win $ | Avg loss $ | Win% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full old trail 0.00 | 47 | +2,771.16 | 1.38 | +58.96 | +347.73 | -406.28 | 61.7% |
| Full new trail 0.12 | 48 | +2,623.44 | 1.35 | +54.65 | +345.97 | -389.98 | 60.4% |
| Full delta (new-old) | +1 | -147.72 | — | -4.31 | — | — | — |
| IS old trail 0.00 | 21 | -263.62 | 0.92 | -12.55 | +209.82 | -457.29 | 66.7% |
| IS new trail 0.12 | 22 | +1,016.16 | 1.31 | +46.19 | +308.14 | -412.22 | 63.6% |
| IS delta (new-old) | +1 | +1,279.78 | — | +58.74 | — | — | — |
| OOS old trail 0.00 | 26 | +3,034.78 | 1.74 | +116.72 | +476.45 | -373.81 | 57.7% |
| OOS new trail 0.12 | 26 | +1,607.28 | 1.39 | +61.82 | +381.28 | -373.81 | 57.7% |
| OOS delta (new-old) | +0 | -1,427.50 | — | -54.90 | — | — | — |

Entry sets: 47 common entries (same entry stamp + direction), 0 old-only, 1 new-only. Net delta on common entries -51.00; old-only net +0.00, new-only net -96.72 (knock-ons: earlier runner exits free the symbol/cooldown and change daily P&L, so later entries can differ).

Shared-capacity knock-on only (Donchian bracket unchanged): MNQ Donchian 83t +3,706.74 old -> 90t +2,344.20 new; all-symbol portfolio 348t +3,147.44 -> 360t +1,863.30. Do not read that as a trail effect on Donchian.

## November dependence

Nov trades identified by Chicago close month 2026-11 in each variant. Matched exclusion removes the old Nov entry days (2026-11-06, 2026-11-20) from both variants.

| Variant | Nov trades | Nov net $ | Full ex-Nov | OOS ex-Nov |
|---|---:|---:|---|---|
| Old 0.00 | 2 | +3,357.06 | 45t -585.90 PF 0.92 | 24t -322.28 PF 0.92 |
| New 0.12 | 2 | +825.06 | 46t +1,798.38 PF 1.24 | 24t +782.22 PF 1.19 |

| Nov trade | Old P&L $ (legs) | New P&L $ (legs) |
|---|---|---|
| 2026-11-06 SHORT | +744.28 (TP1 +81.38/TP2 +163.38/FLATTEN +501.38) | +477.28 (TP1 +81.38/TP2 +163.38/RUNNER +234.38) |
| 2026-11-20 SHORT | +2,612.78 (TP1 +78.88/TP2 +157.88/FLATTEN +2,377.88) | +347.78 (TP1 +78.88/TP2 +157.88/RUNNER +112.88) |

Both variants took the same November MR entries, so ex-November (close month) and the matched ex-old-Nov-entry-days exclusion are the identical trade set in each variant. IS ex-Nov is unchanged from IS (November is OOS): old 21t -263.62 PF 0.92, new 22t +1,016.16 PF 1.31.

## Runner contract alone

Definition: trades where TP1 x1 and TP2 x1 both filled; the runner is the final qty-1 leg (RUNNER trail exit, STOP on the fixed/BE stop, or 15:15 FLATTEN). Booked leg P&L nets the $0.62 exit commission; headline runner P&L also deducts a $0.62 allocated share (1/3) of the $1.86 entry commission. Trades stopped/flattened before TP2 have no runner contract and are excluded.

| Slice | Trades | Net $ | PF | Avg $/t | Avg win $ | Avg loss $ | Win% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full Old 0.00 runner | 22 | +3,943.72 | 4.33 | +179.26 | +341.79 | -169.03 | 68.2% |
| IS Old 0.00 runner | 10 | +279.10 | 1.43 | +27.91 | +154.76 | -162.37 | 60.0% |
| OOS Old 0.00 runner | 12 | +3,664.62 | 7.87 | +305.39 | +466.48 | -177.91 | 75.0% |
| Full ex-Nov Old 0.00 runner | 20 | +1,065.70 | 1.90 | +53.28 | +172.99 | -169.03 | 65.0% |
| Full New 0.12 runner | 22 | +3,892.72 | inf (no losses) | +176.94 | +176.94 | n/a | 100.0% |
| IS New 0.12 runner | 10 | +1,655.60 | inf (no losses) | +165.56 | +165.56 | n/a | 100.0% |
| OOS New 0.12 runner | 12 | +2,237.12 | inf (no losses) | +186.43 | +186.43 | n/a | 100.0% |
| Full ex-Nov New 0.12 runner | 20 | +3,546.70 | inf (no losses) | +177.33 | +177.33 | n/a | 100.0% |

| Variant | RUNNER exits | STOP exits | FLATTEN exits |
|---|---|---|---|
| Old 0.00 | 0t | 7t -1,183.18 | 15t +5,126.90 |
| New 0.12 | 22t +3,892.72 | 0t | 0t |

Old leg decomposition (booked leg P&L, exit commission netted): FLATTEN +4,618.32 x25, STOP -8,166.76 x22, TP1 +2,711.16 x32, TP2 +3,695.86 x22; entry commission -87.42; reconciles to +2,771.16.
New leg decomposition (booked leg P&L, exit commission netted): FLATTEN -612.74 x11, RUNNER +3,906.36 x22, STOP -6,987.92 x15, TP1 +2,711.16 x32, TP2 +3,695.86 x22; entry commission -89.28; reconciles to +2,623.44.

## Monthly MNQ MR net (close month)

| Month | Old trades | Old net $ | Old PF | New trades | New net $ | New PF | Delta $ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2026-01 | 4 | +402.62 | 1.86 | 4 | +518.62 | 2.11 | +116.00 |
| 2026-02 | 4 | -512.88 | 0.44 | 4 | -119.38 | 0.87 | +393.50 |
| 2026-03 | 1 | +69.78 | inf (no losses) | 1 | +311.78 | inf (no losses) | +242.00 |
| 2026-04 | 4 | -335.38 | 0.27 | 4 | -49.88 | 0.89 | +285.50 |
| 2026-05 | 5 | +838.90 | 2.53 | 6 | +785.68 | 2.22 | -53.22 |
| 2026-06 | 6 | -758.32 | 0.30 | 6 | -67.82 | 0.94 | +690.50 |
| 2026-07 | 7 | -1,393.04 | 0.20 | 7 | -901.04 | 0.48 | +492.00 |
| 2026-08 | 5 | +1,281.90 | 6.57 | 5 | +1,634.90 | 8.10 | +353.00 |
| 2026-09 | 4 | +127.12 | 1.24 | 4 | +117.12 | 1.22 | -10.00 |
| 2026-10 | 3 | -158.66 | 0.81 | 3 | -401.16 | 0.51 | -242.50 |
| 2026-11 | 2 | +3,357.06 | inf (no losses) | 2 | +825.06 | inf (no losses) | -2,532.00 |
| 2026-12 | 2 | -147.94 | 0.71 | 2 | -30.44 | 0.94 | +117.50 |

## MES / M2K MR (info only, same shared replay)

| Slice | Trades | Net $ | PF | Avg $/t | Avg win $ | Avg loss $ | Win% |
|---|---:|---:|---:|---:|---:|---:|---:|
| MES MR Full old 0.00 | 21 | -1,384.37 | 0.52 | -65.92 | +214.49 | -206.13 | 33.3% |
| MES MR IS old 0.00 | 11 | -965.92 | 0.40 | -87.81 | +211.28 | -199.97 | 27.3% |
| MES MR OOS old 0.00 | 10 | -418.45 | 0.67 | -41.85 | +216.90 | -214.35 | 40.0% |
| MES MR Full new 0.12 | 21 | -1,340.62 | 0.54 | -63.84 | +220.74 | -206.13 | 33.3% |
| MES MR IS new 0.12 | 11 | -924.67 | 0.42 | -84.06 | +225.03 | -199.97 | 27.3% |
| MES MR OOS new 0.12 | 10 | -415.95 | 0.68 | -41.60 | +217.53 | -214.35 | 40.0% |
| M2K MR Full old 0.00 | 43 | +54.54 | 1.03 | +1.27 | +82.22 | -100.98 | 55.8% |
| M2K MR IS old 0.00 | 19 | +285.82 | 1.36 | +15.04 | +99.14 | -100.60 | 57.9% |
| M2K MR OOS old 0.00 | 24 | -231.28 | 0.79 | -9.64 | +67.90 | -101.27 | 54.2% |
| M2K MR Full new 0.12 | 44 | +68.82 | 1.04 | +1.56 | +79.50 | -100.98 | 56.8% |
| M2K MR IS new 0.12 | 19 | +128.32 | 1.16 | +6.75 | +84.83 | -100.60 | 57.9% |
| M2K MR OOS new 0.12 | 25 | -59.50 | 0.95 | -2.38 | +75.32 | -101.27 | 56.0% |

Info only: MES/M2K are not live (`ACTIVE_SYMBOLS=["MNQ"]`) and failed the Dec 19 promotion gates; their trades here only matter as shared-capacity competition for MNQ.

## Matched random baseline (after-entry, 1,000 trials)

Same days / trades-per-day / side sequence / MR windows / bracket / costs / one-position / cooldown / 2-strike / $750-kill; random entries only from window bars strictly after each actual entry stamp; seed 20261224, same per-trial seeds for both brackets; shadow-ledger resolver. Ungated (no gate_state on backtest days) so percentiles bias upward; >90th = pass band, 75-90 inconclusive, <75 fail (Jan 13 margin). IS/OOS slices are under 30 trades, so their percentiles are descriptive only.

| Bracket/period | Actual avg $/t | Actual PF | Expectancy %ile | PF %ile | Trial avg med/p90 $ | Trial PF med/p90 | Placement |
|---|---:|---:|---:|---:|---|---|---:|
| New 0.12 Full (48t/45d) | +54.65 | 1.35 | **50.3** | 43.0 | +54.50/+102.89 | 1.428/1.997 | 0.97 |
| New 0.12 IS (22t/21d) | +46.19 | 1.31 | **62.9** | 55.8 | +28.82/+93.00 | 1.233/2.128 | 0.986 |
| New 0.12 OOS (26t/24d) | +61.82 | 1.39 | **42.2** | 39.5 | +72.22/+148.16 | 1.528/2.498 | 0.957 |
| Old 0.00 Full (47t/45d) | +58.96 | 1.38 | **62.4** | 52.6 | +45.55/+98.37 | 1.352/1.916 | 0.968 |
| Old 0.00 IS (21t/21d) | -12.55 | 0.92 | **27.4** | 28.0 | +15.44/+77.15 | 1.122/1.881 | 1.0 |
| Old 0.00 OOS (26t/24d) | +116.72 | 1.74 | **75.8** | 64.1 | +70.22/+155.79 | 1.515/2.499 | 0.943 |

## Breakeven-after-TP1 diagnostic (not a promotion candidate)

`simulate_portfolio` has no `breakeven_after_tp1` parameter, so the script monkeypatches `bt._manage_bar` in-process to pass `breakeven_after_tp1=True` for MR positions only and reruns the identical shared replay (same steps/signals/guards/capacity; Donchian untouched; `backtest.py` not edited). BE tightens the fixed stop to entry breakeven (tick-rounded) once TP1 fills, effective the next bar; stop still wins same-bar ties. With trail 0.12 the BE only binds between TP1 and TP2 (the trail is born at breakeven anyway); with trail 0.0 the runner then rides the BE stop.

| Slice | Trades | Net $ | PF | Avg $/t | Avg win $ | Avg loss $ | Win% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full Old 0.00 (no BE) | 47 | +2,771.16 | 1.38 | +58.96 | +347.73 | -406.28 | 61.7% |
| IS Old 0.00 (no BE) | 21 | -263.62 | 0.92 | -12.55 | +209.82 | -457.29 | 66.7% |
| OOS Old 0.00 (no BE) | 26 | +3,034.78 | 1.74 | +116.72 | +476.45 | -373.81 | 57.7% |
| Full New 0.12 (no BE) | 48 | +2,623.44 | 1.35 | +54.65 | +345.97 | -389.98 | 60.4% |
| IS New 0.12 (no BE) | 22 | +1,016.16 | 1.31 | +46.19 | +308.14 | -412.22 | 63.6% |
| OOS New 0.12 (no BE) | 26 | +1,607.28 | 1.39 | +61.82 | +381.28 | -373.81 | 57.7% |
| Full BE + trail 0.00 | 48 | +3,011.44 | 1.45 | +62.74 | +292.08 | -441.82 | 68.8% |
| IS BE + trail 0.00 | 22 | -490.34 | 0.84 | -22.29 | +176.05 | -447.29 | 68.2% |
| OOS BE + trail 0.00 | 26 | +3,501.78 | 2.00 | +134.68 | +388.78 | -437.03 | 69.2% |
| Full BE + trail 0.12 | 49 | +1,516.22 | 1.23 | +30.94 | +239.52 | -441.82 | 69.4% |
| IS BE + trail 0.12 | 22 | +144.66 | 1.05 | +6.58 | +218.38 | -447.29 | 68.2% |
| OOS BE + trail 0.12 | 27 | +1,371.56 | 1.39 | +50.80 | +256.20 | -437.03 | 70.4% |

Diagnostic only — no promotion, no setting change from this section.

## Caveats

- In-sample replay on the same 259 sessions used for prior selection; ~47 MNQ MR trades, runner subset smaller. Differences of a few hundred dollars are noise-level.
- MNQ slice of an all-symbol shared replay (above), not an MNQ-only-capacity replay; live MNQ-only capacity could admit different trades.
- Baseline random entries are ungated and conditioned on actual trade days/sides/after-entry timing; percentiles are upper-bound reads, not Jan 13 verdicts (live journal rules unchanged).
- Shadow-resolver trail (baseline) starts its extreme at the TP2 price; backtest trail starts at breakeven/entry and ratchets from the post-arming extreme. Both tighten 0.40%->0.06%. Small fill-model differences remain.

