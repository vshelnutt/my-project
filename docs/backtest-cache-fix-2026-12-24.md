# Backtest cache data fix — 2026-12-24

## Problem
Expired quarterly contracts (H6/M6/U6) failed IBKR qualify (Error 200)
because `Future(...)` was built without `includeExpired=True`. The splicer
substituted a thin still-listed back month (Z6, later H7), so whole
segments were mostly flat bars (h == l). Every IS-half result measured on
that cache — including Donchian IS PF 1.44 and the gate pins — was
measured largely on degenerate data and is invalid.

The cache on disk at the start of this fix was a partial degenerate
remnant: SPY only, 1,440 bars, 100% flat, segment MESH6 fetched as MESH7.

## Fix (commit 003c2ce)
- `includeExpired=True` on the quarterly `Future` in
  `_resolve_quarterly_contract` and on the `reqContractDetails` Future in
  `_defined_contracts_by_expiry`. Verified live: H6/M6/U6/Z6/H7 qualify
  for MES/MNQ/M2K; defined list now includes expired listings back to H5.
- No substitution: `_segment_contract` hard-checks fetched
  `localSymbol` == intended front month and raises
  `SplicedContractMismatch` otherwise; resuming from a cache with
  substituted segments is refused.
- `--data-quality`: flat-bar (h == l) share per symbol/month, flag >5%,
  plus substituted-segment list. Printed after every fetch.
- Fake-IB tests assert `includeExpired=True` on every Future call;
  mismatch/abort and data-quality regression tests added.
- Weekly HMDS attempt skipped for anchors >30 days old (every old weekly
  request burned the 30s timeout, then daily tiling succeeded).
- Cache stays gitignored (`backtest_bars_cache*.json`).

## Refetch (365 days, useRTH=False, same splicing)
355,880 bars per symbol (SPY/QQQ/IWM), 259 sessions
2025-12-24..2026-12-24. Every segment fetched its exact front month
(H6/M6/U6/Z6/H7 for all three roots).

Flat bars: QQQ ~0.0% every month; SPY 0.0–1.3%. IWM/M2K flags 5.2–24.7%
in most months, but by hour the flat bars are overnight Globex only
(RTH hours 0%) — genuine thin M2K overnight tape, not substitution.

## Old vs new (current settings, shared MR+Donchian replay)
Old = 241-session degenerate cache, 2026-12-19 AGENTS.md numbers.
New = 259-session exact-contract cache. Settings/session count differ
slightly; direction is the point. No retuning done.

| Bucket | Old net / PF | New net / PF |
|---|---|---|
| TOTAL MR | +$2,535 / 1.80 (29t) | +$1,441 / 1.12 (111t) |
| TOTAL Donchian | +$5,941 / 1.26 (132t) | +$1,706 / 1.05 (237t) |
| TOTAL ALL | +$8,476 / 1.33 (161t) | +$3,147 / 1.06 (348t) |
| MNQ MR | +$3,467 / 3.60 | +$2,771 / 1.38 (47t) |
| MNQ Donchian | +$7,275 / 1.56 | +$3,707 / 1.18 (83t) |
| MNQ ALL | +$10,741 / 1.75 (66t) | +$6,478 / 1.23 (130t) |
| MES ALL | −$1,293 / 0.82 (38t) | −$1,177 / 0.89 (75t) |
| M2K ALL | −$973 / 0.77 (57t) | −$2,154 / 0.78 (143t) |

Walk-forward (new, IS 129 sess to 2026-06-25 / OOS 130):
- Basket both: IS +$576 PF 1.02 / OOS +$2,571 PF 1.10 / Full PF 1.06
- MNQ only both: IS −$3,970 PF 0.85 / OOS +$9,414 PF 1.47 / Full PF 1.12
- MNQ MR only: IS −$371 PF 0.91 / OOS +$5,264 PF 2.10 / Full PF 1.55
- MNQ Donchian only: IS −$4,084 PF 0.82 / OOS +$4,642 PF 1.29 / Full PF 1.01
- MES only both: Full −$1,903 PF 0.90; M2K only both: Full −$1,019 PF 0.92

Read: the old PFs collapse toward 1.0 on real data. MNQ MR is the only
leg with a meaningful full-period PF, and even it is IS-negative /
OOS-strong (regime-dependent, not proven). Donchian full-period PF ≈ 1.0
— no demonstrated edge in this replay, consistent with the ETF-proxy
study (docs/donchian-etf-long-history.md) failing the random baseline.

Random baseline re-run: journal actuals still insufficient (MR n=0,
Donchian n=1) — no percentile, no verdict, per pre-registered minimums.
Jan 13 rules unchanged; forward paper decides. No retuning on new data.
