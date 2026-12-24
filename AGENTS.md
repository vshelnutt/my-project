# Project: HA-RSI Futures Scanner & Paper Trader (HAL RSI-3000)

Live IBKR scanner + paper trader for CME micro futures (SPY→MES, QQQ→MNQ,
IWM→M2K). Triple-timeframe RSI extremes with MACD-curl / divergence /
trendline-bounce confluence, scaled 3-contract brackets, trend-protection
filters, FastAPI dashboard on `http://127.0.0.1:8501`, EOD Discord recap, and
an offline IBKR-bar backtester. Paper account only (port 4002).

This file is **current-state only** and must stay well under the 65,536-byte
startup context cap (target <50 KB). Completed dated session history lives in
[docs/AGENTS_ARCHIVE.md](docs/AGENTS_ARCHIVE.md) — append new history there,
never here.

## Architecture & Key Files

- `main.py`: Live scanner loop (60s cycle). Builds signals, arbitrates the
  cross-index basket, seeds trader price/EMA50/trend5 hints, caches
  `intraday_bars.json`, writes `runtime_state.json`, auto-posts EOD at close.
- `trader.py`: Paper execution engine. Entries, standalone scaled exits,
  reconcile/watchdog every cycle, guardrails, journal (`trade_journal.json`),
  cooldowns, IBKR PnL subscriptions, emergency flatten.
- `data_fetcher.py`: Shared IBKR 1m feed (client 1) + the one front-month
  resolver (`resolve_front_contract`) used by data, orders, EOD, and backtest.
- `signals.py` / `indicators.py` / `master_entry.py` / `macd_curl.py` /
  `trendline_bounce.py`: Per-bar RSI/EMA/ATR/MACD/divergence/trendline
  readings, confluence latching + score, extension guard.
- `config.py` / `settings_store.py` / `settings.json`: Defaults vs live
  settings. Scanner reloads `settings.json` every cycle; dashboard saves go
  through `settings_store` (canonical keys + lowercase aliases).
- `web_dashboard.py` + `templates/index.html`: FastAPI/Uvicorn dashboard
  (port 8501, polls `/api/state` every 3s). Endpoints: `/api/state`,
  `/api/settings` (GET/POST), `/api/flatten`, `/api/eod/status`,
  `/api/eod/generate-send`, `/reports/eod_*.png`.
- `nightly_review.py`: Read-only daily regime-gate counts + entry
  slippage aggregation (journal + runtime_state) for the local CLI /
  dashboard only — skip diagnostics never reach Discord; never
  writes settings.
- `eod_chart.py`: End-of-day PNG + Discord recap (trades, IBKR fills merged,
  PnL). Auto-posts 15:05 CT weekdays once per day.
- `backtest.py`: Offline replay + diagnostics (`--compare-guards`,
  `--optimize`, `--sweep-core`, `--validate-core`, `--sweep-regime`,
  `--sweep-trend`, `--sweep-portfolio`). See Backtester below.
- `audit_today_fills.py`: Read-only IBKR fills/PnL audit (client 98).
  Execution queries are account-wide via `ExecutionFilter(clientId=0)`.
- `regime.py`: Pure 15m regime classifier (`DEAD_TAPE` / `RANGING` /
  `TRENDING` / `CRASH_STRESS`) from last-completed ADX15 + ATR15%;
  shared by the trend detectors and offline routing (see Strategy
  modules below). No sockets/files; missing inputs fail closed.
- `strategies/mean_reversion.py` / `strategies/trend_following.py`:
  Strategy definitions behind the regime switcher. Mean-reversion spec
  + routing; T1–T4 trend detectors (pure, completed-bar). Replay,
  basket arbitration, fills, and exits stay in `backtest.py`.

## Running Locally

- Dashboard: `./venv/bin/python web_dashboard.py`
- Scanner: `./venv/bin/python main.py`
- Tests: `./venv/bin/python -m pytest -q`
- Restart **both** processes to pick up code changes (`settings.json` values
  reload each cycle without a restart). After restart confirm scanner logs
  show `Subscribed ... localSymbol=...` on the front contract and
  `/api/state` shows advancing timestamps, flat `positions: []`.
- IBKR-hosted commands (scanner, dashboard probes, `--fetch-ibkr`, EOD IBKR
  fallback) cannot reach `127.0.0.1:4002` inside the shell sandbox network
  namespace — run them unsandboxed.

## Configuration Conventions

- Ports/clients (do not alter 4002 unless requested): data `4002`/client 1,
  paper orders `4002`/client 11, EOD history client 99, fills audit client 98.
  Orders are refused on port 4001 and non-paper accounts
  (`ALLOW_LIVE_ORDERS=False`).
- `config.py` holds code defaults; `settings.json` holds live values and wins
  each cycle. Lowercase aliases (e.g. `order_qty`, `stop_pct`, `trail_pct`,
  `max_concurrent_same_side`, `slope_atr_multiplier`) are accepted on load and
  emitted on save — dashboard saves preserve canonical keys.
- `order_qty` is strictly locked to exactly 3 (`REQUIRED_ORDER_QTY`): strict
  saves reject any other value, loads coerce to 3, and the trader refuses
  qty≠3 at entry. Toggling concurrency never changes qty.
- Secrets: the Discord webhook lives in gitignored `.env`
  (`DISCORD_WEBHOOK_URL`); `settings.json` webhook fields stay empty. Never
  print or commit webhook URLs/keys.
- Gitignored runtime/data files (never commit): `.env`, `trade_journal.json`,
  `intraday_bars.json`, `backtest_bars_cache.json`, `backtest_results.csv`,
  `eod_state.json`, `cooldown_state.json`, `runtime_state.json` churn,
  `__pycache__/`.

Live `settings.json` snapshot (2026-12-19, Monday paper-forward promotion):
`ENABLE_AUTO_TRADE=true`, `RSI_OVERSOLD=30`, `RSI_OVERBOUGHT=70`,
`STOP_LOSS_PCT=0.30`, `TAKE_PROFIT_PCT=0.30` (TP1 1 @ +0.15%, TP2 1 @
+0.30%), `TRAIL_PCT=0.12` (runner trail armed after TP1+TP2; owner spec restored 2026-12-24, commit `46189dd` — Dec 19–24 it was 0.0, unapproved),
`MAX_SHARES_PER_TRADE/order_qty=3`, `MAX_CONCURRENT_POSITIONS=2` (config
default 3; **1 = global lock**), `MAX_CONCURRENT_SAME_SIDE=1`,
`RTH_START_CT=08:45`, `RTH_END_CT=14:55` (legacy fallback),
`SESSION_WINDOWS=[08:50–11:30, 13:30–14:45]`, `ADX15_MAX_THRESHOLD=25`
(code default 0 = gate off; settings opts in), `MIN_ATR15_PCT=0.15`
(code default 0 = off; settings opts in for the paper forward test),
`ENABLE_EMA_SLOPE_FILTER=false`,
`ENABLE_DYNAMIC_TP2=false` (static TP2),
`MR_REQUIRE_3INDEX_CONFLUENCE=true` (Variant B gate, below),
blackout `08:30–08:50`,
`COOLDOWN_LOSS_MINUTES=20`, `COOLDOWN_WIN_MINUTES=5`,
`MAX_DAILY_LOSS_USD=750` ($750 daily-loss kill; legacy `MAX_DAILY_LOSS`
alias carries the same value), `STRATEGY_MODE=both` (code fallback
`mr_only`; dashboard header toggle saves live), `TREND_ADX_MIN=30`,
`ACTIVE_SYMBOLS=["MNQ"]` (2026-12-19 promotion: MES/M2K failed the
strict both-halves sweep gates — see Backtester — so Monday paper
trades MNQ only; `SYMBOL_OVERRIDES={}` ready in settings/code).

Symbols/ticks/multipliers: MES tick 0.25 × $5/pt, MNQ tick 0.25 × $2/pt,
M2K tick 0.10 × $5/pt. Front month rolls when expiry is within
`ROLLOVER_DAYS_BEFORE_EXPIRY=4` days (nearest live expiry, shared resolver;
`ContFuture` only as logged fallback). HMDS data reset ~20:30–21:30 ET.

## Entry Rules (Active)

- Signals come from 1m bars (`useRTH=False`, 2D history); 3m/5m candles are
  aggregated from the same prints. RSI(14) is computed on full history,
  never a short trim. A 1m bar older than 180s is not tradable.
- Confluence score (out of 4, `master_entry.py`): triple-TF RSI beyond the
  saved oversold/overbought thresholds, MACD curl, RSI divergence, 1m
  trendline bounce. Auto-trades require score ≥ `CONFLUENCE_MIN_SCORE=2`.
  Flags latch; alerts fire on the transition.
- 3-index MR gate (Variant B, `MR_REQUIRE_3INDEX_CONFLUENCE=true` in
  settings, code fallback false): a TTF alert also needs MES+MNQ+M2K
  aligned on the signal bar (`signals.mr_alignment_for` stamp: TTF RSI
  extremes + 1m EMA9 leg); otherwise the scanner logs
  `SKIP_3INDEX_CONFLUENCE` and no order reaches the trader. Donchian
  trend entries are untouched. The TTF checklist shows the live
  MES/MNQ/M2K status whenever the flag is on.
- Exhaustion guard: no LONG more than 0.15% above 1m EMA9 or with trigger
  range >2× average range (SHORT mirrored). Latched flags still show, but no
  alert and `trade_ready=false` while blocked.
- Basket ranking (`trader.setup_score`): `score = extremity + 2.0 × stretch`
  — LONG extremity `oversold − min(RSI 1m/3m/5m)`, SHORT mirrored; stretch is
  signed (reference vs 1m EMA9)/average-range. Missing RSI scores −inf;
  missing EMA leg counts 0. Each cycle submits only the top setup **per
  direction**; losers log `SKIP_BASKET_RANK`. One LONG + one SHORT may both
  enter in the same cycle.
- Entries are **market orders** (MKT) at qty exactly 3. TP1/TP2/STOP anchor
  off the actual average fill price (distances preserved, tick-rounded);
  unfilled/partial entries defer exits to per-cycle reconcile.

## Strategy Modules & Regime Routing (branch `feature/regime-strategies`)

Subagent boundaries — each file owns exactly one layer:

- `regime.py` owns the label only: `classify_regime(adx15, atr15_pct)`
  (ATR checked first: `>0.75%` CRASH_STRESS, `<0.15%` DEAD_TAPE, else
  ADX `>=25` TRENDING / `<25` RANGING; missing ATR → DEAD_TAPE, missing
  ADX in-band → RANGING, never TRENDING). Also 15m EMA20/50 trend +
  EMA20-slope series helpers. No other module redefines thresholds.
- `strategies/mean_reversion.py` owns the promoted MR definition:
  `PROMOTED_MR` pinned spec (mirror of `backtest.PROMOTED_OVERRIDES`,
  test-asserted equal on shared keys), `MR_BRACKET`, and the routing
  rule (MR trades `RANGING` only). It generates nothing — live
  detection stays in `signals.py`/`master_entry.py`, execution in
  `trader.py`. A subagent changing MR entries edits those live files
  and this spec together, never the trend module.
- `strategies/trend_following.py` owns trend *detection* only: pure
  detectors T1 ORB15/30, T2 EMA pullback, T3 Donchian, T4 VWAP over
  completed-bar bundles (`build_symbol_series`); emits signal dicts.
  It never sees positions, orders, or files. A subagent adding a
  candidate adds a detector + `TREND_CANDIDATES` entry; arbitration,
  bracket, and reporting stay in `backtest.py` (`simulate_trend`,
  `run_trend_sweep`, `--sweep-trend`; `simulate_portfolio` /
  `run_trend_portfolio_sweep` / `--sweep-portfolio` for the T2/T3
  `adx_min` + session-filter tightening grid and the true
  shared-capacity MR+trend replay with shared cap/cooldowns/2-strike/
  drawdown shield).
- `trader.py` owns the hard account shield helpers
  (`account_drawdown_pct` / `drawdown_limit_breached`) beside the
  daily-loss helpers; `config.py` owns `MAX_ACCOUNT_DRAWDOWN_PCT`.

Live strategy-mode routing (`STRATEGY_MODE`, dashboard header toggle
`POST /api/strategy-mode`, saved to `settings.json` immediately; scanner
reloads each cycle, no restart): `mr_only` (code fallback) runs TTF MR
only; `trend_only` runs T3 Donchian only; `both` (Monday `settings.json`)
runs the shared-capacity portfolio. `signals.donchian_alerts` shapes the
latest T3 signal per symbol from the shared 1m feed (deduped per 5m close
in `main.py`); `main.py`/`trader.filter_alerts_by_mode` gate the pool;
trend legs bypass the MR session/ADX/ATR/slope gates in `_consider` (the
detector's TRENDING + `TREND_ADX_MIN` gates are their proof) but share
blackout, flat lock, cooldowns, 2-strike, caps, shield, and daily-loss
kill. Trend bracket live = offline bracket (stop 0.40%, TP1 +0.30%, TP2
+0.60% static — dynamic TP2 never applies to trend — runner trail 0.30%
stored per position); logs/Discord/journal tag legs `[MR]` /
`[TREND_DONCHIAN]`. Trend alerts carry `score=3` by design (see
`signals.donchian_alerts`). $600-vs-$500 check on the cache: MR
+$5,956@600 vs +$6,043@500 (noise-scale), shared MR+T3 +$11,839@600 vs
+$13,506@500 — the later halt did not help in-sample; judge forward.

Trend bracket (all candidates, offline): stop 0.40%, TP1 1 @ +0.30%,
TP2 1 @ +0.60% static, runner trail 0.30% after TP2 via the shared
scaled `_manage_bar` (tightens to 0.06% past +0.40% profit per the
live rule); next-open fills + 1-tick slippage like every other arm.

## Protection Filters & Guardrail Order

`guardrail_decision` denies in this order (tokens appear in scanner/paper
logs): account drawdown shield → quote freshness → stale-data guard →
opening blackout → session window/RTH window → ADX chop gate → ATR15%
vol floor → exit cooldown → flat-before-entry → 2-strike lockout →
EMA slope → same-side cap → basket rank (selection, upstream).

- `SKIP_STALE_DATA` (`STALE_BAR_MAX_AGE_SECONDS=90` code constant in
  `config.py`, deliberately NOT a `settings.json` key): during active
  entry windows (MR session windows when configured, else the RTH
  window; trend legs follow RTH), a symbol whose latest 1m bar (alert
  bar vs scanner-seeded hint, freshest wins) opened >90s ago — or is
  unavailable/unparseable — blocks new entries. Stateless per cycle,
  so entries resume automatically when fresh bars arrive. Outside
  active windows the guard stays silent (session/RTH gates block).
  Exactly 90s is allowed; missing bars already fail the upstream
  freshness check (`quote is stale`).

- `SKIP_ACCOUNT_DRAWDOWN` (`MAX_ACCOUNT_DRAWDOWN_PCT=15.0` code default;
  `settings.json` gains the key on first dashboard save after merge,
  absent key defaults to 15.0 in both load modes so Monday's file keeps
  working, 0 disables): hard account shield checked before every entry
  (`_consider` guardrail + `_submit_bracket` defense). Peak-to-valley
  drawdown on IBKR NetLiquidation vs the highest equity seen since
  process start; once it reaches 15% the halt latches for the process
  (recovery/feed gaps never clear it; a restart re-seeds the peak).
  Unlike the daily kill switch it never flattens — exits keep working.
  Unknown equity never trips it. Snapshot exposes
  `account_drawdown_pct` / `equity_peak` / `account_drawdown_halted`.

- `SKIP_OPEN_BLACKOUT` (`OPEN_BLACKOUT_START_CT=08:30` to
  `OPEN_BLACKOUT_END_CT=08:50`, half-open CT): no new entries in the first
  20 minutes. Indicators/latches keep updating; only submission blocks.
  Empty window in `settings.json` disables it. Effective entries therefore
  start at 08:50 (RTH window itself is 08:45–14:55).
- `SKIP_2STRIKE_LOCKOUT`: after 2 consecutive losing **closed** trades in one
  direction (counted across MES+MNQ+M2K combined, derived from today's CT
  journal, restart-safe), that direction locks for the rest of the Chicago
  day. A win/scratch resets the counter but never unlocks. Opposite
  direction still trades. All strikes reset each CT day.
- `SKIP_EMA_SLOPE` (`EMA_SLOPE_ATR_MULTIPLIER=0.20`): 5m EMA20 slope over
  the last 3 completed bars vs 14-ATR (Wilder). Blocks SHORT when slope
  exceeds +0.20×ATR with price above EMA20 (LONG mirrored). Computed on
  completed bars only; fails **open** on missing data. Known tension: deep
  mean-reversion entries occur against steep 5m slopes by construction, so
  this guard vetoes most strict-RSI setups (see Backtester findings).
  `ENABLE_EMA_SLOPE_FILTER=false` in settings turns the guard off entirely
  (Monday paper config).
- `SKIP_SESSION_WINDOW`: when `SESSION_WINDOWS` is configured (list of
  `["HH:MM","HH:MM"]` CT pairs; dashboard text form `08:50-11:30,13:30-14:45`),
  entries only inside those windows, inclusive ends; empty list falls back
  to the legacy single RTH window. Exits unaffected.
- `SKIP_ADX_REGIME`: last completed 15m ADX(14) (`indicators.adx_series` on
  `resample_ohlc` 15m buckets from the 1m frame; scanner seeds trader hints
  and dashboard rows each cycle) must be strictly below
  `ADX15_MAX_THRESHOLD` (0 = gate off; code default 0, settings opts in).
  Missing ADX fails **closed**. The live gate sits in `_consider` after
  basket selection (unlike the pre-basket research gate), so a blocked top
  pick waits for the next cycle.
- `SKIP_LOW_ATR_REGIME`: last completed 15m ATR(14) as percent of its
  close (`signals._atr15_pct_value` on the same completed 15m buckets;
  scanner seeds trader hints and dashboard rows each cycle) must be at
  least `MIN_ATR15_PCT` (0 = gate off; code default 0, settings opts in
  at 0.15). Missing ATR% fails **closed**. Sits in `_consider`
  immediately after the ADX gate. Backtester twin: `SKIP_ATR_LOWVOL`
  (`--diagnose-promoted`, pre-basket).
- `SKIP_BASKET_RANK` + `MAX_CONCURRENT_SAME_SIDE=1`: at most 1 open position
  per direction across all indices (live IBKR qty sign, fail-closed).
  Higher-ranked candidates selected this cycle count against the cap.
- Flat-before-reentry (`_entry_flat_block`): a symbol may not re-enter while
  it has any live position (even a 1-contract runner), any internal trade,
  or any working order (entries and TP/stop/trail/flatten children). At
  `MAX_CONCURRENT_POSITIONS=1` the block is global; otherwise per-symbol
  up to the concurrency cap. Unverifiable live IBKR state fails **closed**
  (`flat-before-entry: live IBKR state unverified`).
- Cooldowns: 20 min after a loss, 5 min after a win — but the timer starts
  only when the journal trade is closed (final contract) **and** live IBKR
  qty is verified 0 (`cooldown_state.json`). TP1/TP2 partials never start it.
- Daily loss kill: `MAX_DAILY_LOSS_USD=750` (legacy `MAX_DAILY_LOSS`
  alias, same value) trips the kill switch (`SKIP_DAILY_LOSS_LIMIT` in
  `guardrail_decision`) on today's
  IBKR PnL. PnL is today-only (CT rollover resubscribes `reqPnL`; split
  realized/unrealized ride `reqPnL` because live `accountValues` carries no
  such tags). The journal never supplies PnL.

## Bracket, Exits & Runner (Strict 3-Contract System)

- Split: **TP1 (1) → TP2 (1) → Runner trail (1)**, qty locked at 3.
  TP1 at 0.5× target, TP2 nominally at 1.0× target, hard stop at
  `STOP_LOSS_PCT=0.12%` (defaults: target 0.24%, trail 0.12%).
- Exits are **standalone orders** (no `parentId`, no OCA group). IBKR
  rewrites bracket-attached children to the parent quantity — a TP1 x1 child
  filled x3 live on 2026-12-16. Never reintroduce parent-attached exits.
  All children share `ORDER_REF="ha-rsi-ttf"` so flatten/kill/disconnect
  cancels every leg.
- TP2 is dynamic: it tracks the live 1m 50-EMA, tick-rounded, clamped to a
  profit floor of `max(stop_pct×1.25, 0.15%)` and kept strictly beyond TP1
  by ≥1 tick (static fallback when no EMA is available).
  `ENABLE_DYNAMIC_TP2=false` holds TP2 static at the 1.0× target and labels
  it `TP2 (FIXED)` (Monday paper config; dashboard strip + bracket
  description mirror the toggle). Updates modify the
  same orderId in place; if live price crosses the target, the TP2 leg
  market-closes x1. TP1/STOP stay fill-anchored at entry.
- No trailing before TP2. The fixed stop protects all remaining contracts
  (resized 3→2 on TP1 using **live** qty). Only after **both** TP1 and TP2
  fill is the fixed stop cancelled and a `TRAIL` placed on the runner at
  `TRAIL_PCT=0.12%`, tightening to 0.06% once runner profit exceeds
  +0.40% (`RUNNER_TRAIL_TIGHTEN_*`).
- Hard initial-SL watchdog (runs first every reconcile cycle): if live qty
  ≠0 and price is at/past the **initial** stop, cancel all working orders
  for that symbol and market-flatten the entire live remainder. Equality
  breaches. This exists because done-flag stop sizing once left naked/flipped
  contracts.
- Reconcile runs every cycle (and at startup): restores missing TP1/TP2/
  STOP/TRAIL, market-closes a missed TP2 leg when qty ≥2 is past TP2,
  resizes the stop to live held qty, and cancels stale working entry LIMITs
  on flat symbols (non-bracket orders untouched).
- Bracket-integrity watchdog (`_check_bracket_integrity`, every reconcile
  cycle before restore): if an open position has no working protective
  stop (fixed STP working, an STP/TRAIL among the symbol's working
  orders, or a working runner trail while trailing), it logs a
  `BRACKET_WATCHDOG ... missing protective stop-loss order` warning +
  journal line and sends ONE Discord alert per symbol per episode
  (re-arms after protection is seen working or the position closes).
  The restore above still re-arms protection the same cycle; a working
  runner trail counts as protection, so TRAIL_PCT=0 fixed-stop runners
  alert only when the resized stop itself is gone.
- Contracts from `ib.positions()` carry an empty exchange and IBKR rejects
  orders on them (Error 321). Every order path must qualify the contract
  first (`_qualified_contract`, CME-exchange fallback for futures roots).
- Emergency flatten market-closes live positions, cancels all remaining
  children, then runs a two-pass post-flatten sync (`reqExecutions` all
  clients, fresh positions/PnL) so fills and PnL reconcile immediately.

## Market Data & PnL Notes

- One shared front-contract resolver pins data and orders to the same expiry
  (logs print `localSymbol=`, e.g. `MESH7`). Data caches the resolved
  explicit `Future` and re-resolves after expiry/rollover buffer.
- Dashboard `active_positions` trusts live IBKR `positions`: a symbol absent
  from a live reading is flat/omitted regardless of local journal state (no
  phantom cards). Unrealized PnL = (live price − avg cost) × live qty ×
  multiplier.
- `audit_today_fills.py` is the ground-truth check for fills/PnL disputes:
  per-fill `Execution.price` (never cumulative `avgPrice`), FIFO gross
  realized per contract vs `reqPnL`/account values; commissions explain the
  small gross-to-net gap.

## Backtester (`backtest.py`)

Offline-first replay over cached 24h 1m bars. `auto`/`cache` read
`backtest_bars_cache.json` (then legacy `intraday_bars.json`) with **no
network**; IBKR/yfinance loads return empty unless `BACKTEST_ALLOW_NETWORK=1`
or `--fetch-ibkr` is passed, so a down gateway can never hang a run.

```bash
./venv/bin/python backtest.py --compare-guards --synthetic-days 0
./venv/bin/python backtest.py --optimize --synthetic-days 0
./venv/bin/python backtest.py --sweep-core --synthetic-days 0
./venv/bin/python backtest.py --validate-core --synthetic-days 0
./venv/bin/python backtest.py --sweep-regime --source cache --synthetic-days 0
./venv/bin/python backtest.py --fetch-ibkr --days 60 --synthetic-days 0  # unsandboxed
./venv/bin/python backtest.py --symbol-breakdown --source cache --synthetic-days 0 --days 365
```

- `--symbol-breakdown`: read-only MES/MNQ/M2K × MR/Donchian table
  (trades, win rate, net PnL, PF, closed-equity Max DD) from ONE
  shared-capacity `simulate_portfolio` replay under the CURRENT
  `settings.json` values in-memory (bracket/gates/windows from live
  settings, T3 at `TREND_ADX_MIN`, mode selects legs; settings
  sha256 printed before/after, never written). First run
  (2026-12-19, full 241-session cache): TOTAL MR +$2,535/29 PF 1.80,
  Donchian +$5,941/132 PF 1.26, ALL +$8,476/161 PF 1.33 — MNQ carries
  it (ALL +$10,741/66 PF 1.75: MR +$3,467 PF 3.60, Donchian +$7,275
  PF 1.56) while MES ALL −$1,293/38 PF 0.82 and M2K ALL −$973/57
  PF 0.77 lose. In-sample diagnostic only; no live retune from it.
- `--symbol-walkforward`: same read-only setup, chronological
  half-session split (241 sessions → IS 120 to 2026-07-02, OOS 121
  from 2026-07-03; one continuous replay sliced by close date) over
  six variants (Basket both, MNQ-only both/MR-only/Donchian-only,
  MES-only both, M2K-only both). **Single-symbol numbers are NOT
  basket slices** (freed capacity admits different trades). First run
  (2026-12-19): Basket IS +$2,885 PF 1.59 / OOS +$5,591 PF 1.27
  (Full +$8,476, matches `--symbol-breakdown` exactly); MNQ-only
  (both) IS +$3,514 PF 1.62 (22t) / OOS +$12,080 PF 1.86 (68t), Full
  +$15,593 PF 1.79 MaxDD $2,250 — both halves pass PF>1.25, Donchian
  leg carrying (82t; MR-only IS is ONE trade, PF inf artifact — thin
  early-cache data, judge MR on OOS 9t PF 4.22 only with that caveat);
  MES-only/M2K-only weaker (see archive). Verdict input only:
  MNQ-only is the sole variant clearing PF>1.25 in both halves on a
  real IS sample, but IS counts are thin (sparse Dec–Apr data) —
  forward paper evidence still governs; no live change made.
- `--sweep-symbol-params`: per-symbol grid (MES, M2K independently,
  mode both, protected guards incl. $750 cap + 2-strike) over MR
  bracket stop/TP2 {0.18, 0.22, 0.25, 0.30}% × ATR floor {0.08, 0.10,
  0.12, 0.15}% × TREND_ADX_MIN {25, 28, 30} (48 cells/symbol; trend
  legs keep the validated TREND_* bracket). Promotion gates IS
  PF>1.20 + OOS PF>1.25 + ≥15 trades/half, ranked by OOS PF. First
  run (2026-12-19, same 241-session split): **zero passing cells for
  both symbols** — MES best-OOS cell (0.25%/0.15%/28) IS +$757 PF 1.55
  on 9t (fails count) / OOS +$1,487 PF 1.20 (fails PF); M2K best
  (0.18%/0.08%/30) IS −$49 PF 0.89 (8t) / OOS +$1,133 PF 1.26 (75t).
  MES/M2K stay disabled (`ACTIVE_SYMBOLS=["MNQ"]`); revisit only
  with fresh forward data, not a wider in-sample grid.
- `--test-confluence`: read-only MNQ MR cross-index test (MES/M2K
  confirmation only). First run (2026-12-20, 241 sessions): A 1-idx
  13t −$83 PF 0.97 / 2-idx 24t +$1,217 / 3-idx 11t +$5,975 PF 4.71
  (48t +$7,109); B strict-3 +$7,834/18 PF 4.65 MaxDD −$872;
  C +$6,762/40; D boost-4 +$7,434/48; E boost-6 +$11,334/47.
  Variant B promoted to live below (forward test); see archive.
- `--session-hours-check`: read-only MNQ combined (both legs,
  Variant B on) entry-hour comparison via overrideable replay clock
  (`_clock` bounds/weekends threaded through step builders, defaults
  unchanged; `simulate_portfolio(globex_day=...)` for S3). First run
  (2026-12-20, 365d cache, boundary 2026-07-03): Check A = S1 live
  hours combined IS +$4,217/22 PF 1.75 / OOS +$14,212/75 PF 1.97 /
  Full +$18,429/97 PF 1.91 MaxDD −$2,910 (MR Full +$7,834/18 PF 4.65
  reproduces Variant B exactly; Donchian +$10,595/79 PF 1.58).
  Check B: S2 (+02:00–05:00 CT) Full +$17,762/108 PF 1.81
  MaxDD −$3,421; S3 (full Globex excl. 16:00–17:00) Full
  +$9,601/211 PF 1.18 MaxDD −$6,945 (OOS PF 1.08, MR OOS ≈ flat).
  Live NY hours stay — wider hours dilute in-sample; see archive.

- `--fetch-ibkr` pulls `--days` calendar days of `useRTH=False` 1m bars on
  read-only client 99 (7-day chunks) into gitignored
  `backtest_bars_cache.json` (~17 MB for 60 days; 67 MB for the 365-day
  pull). Long fetches splice quarterly H/M/U/Z front-month windows
  (rolling 7 days before the third-Friday expiry, 17:00 CT) and save
  the cache atomically after every chunk with per-chunk
  `fetch_progress`, so a rerun resumes instead of losing bars. IBKR
  purges expired contract definitions (Error 200), so purged front
  months substitute the earliest still-defined contract (recorded as
  `fetched_local_symbol` per segment; pre-Sep-2026 segments fetched
  via Z6, Dec–Mar Z6 data is sparse/thin, M2KZ6 starts 2026-03-23).
  The full Globex session matters: indicators warm up overnight like
  the live bot. `--validate-promoted` runs the pinned promoted config
  with Full/IS/OOS + monthly/quarterly buckets (below).
- `--synthetic-days N` (default `--days`) pads a short cache with deterministic
  offline sessions on weekdays before the earliest cached bar; `--synthetic-days 0`
  replays real cached prints only. Synthetic PnL is **not** live evidence.
- Replay uses a trailing `REPLAY_WARMUP_1M_BARS=1500` window (no lookahead;
  clock-aligned resampling). Sweeps run on in-memory settings copies —
  `settings.json` is never written (hash-verified in tests).
- `--compare-guards`: baseline vs protected ablation. `--optimize`: sweep
  slope (0.10–0.40) × blackout end × same-side cap (48 cells →
  `backtest_results.csv`). `--sweep-core`: unguarded grid over bracket
  geometry (Tight 0.12/0.24/0.12, Medium, Wide 0.40/0.50/0, Symmetric
  0.30/0.30/0) × RSI deltas (+0/+5/+8) × min EMA9 stretch; ranks by profit
  factor at ≥40 trades, re-runs protected on top 5. `--validate-core`:
  guard isolation (baseline vs guards−slope vs slope 0.45/0.60/live), static
  vs dynamic TP2, and chronological half-vs-half walk-forward for the top
  sweep cells. `--sweep-regime` adds three independent filters on Symmetric
  30/70 and 25/75 (unguarded baseline, static TP2): 15m ADX(14) chop gate
  (<20/25/30), directional session-VWAP band 1.5/2.0/2.5σ (08:30 CT anchor,
  typical-price equal-weighted — the cache has no volume), and RTH windows
  (full vs 08:50–11:30 vs +13:30–14:45), reported Full/IS/OOS at the
  2026-11-17 boundary; the gate runs pre-basket and fails closed on
  missing ADX/z.

Current findings (46-session 60-day cache, 2026-10-15..12-17 — details in
the archive): the unguarded live-parameter baseline **loses** (220 trades,
PF 0.74, −$4,279). Guards roughly halve losses/drawdown but survivors' PF
stays worse; the only profitable `--optimize` cells are slope 0.15/cap 2 on
5 trades (noise). Wider brackets with stricter RSI (Wide 22/78, Symmetric
25/75) are profitable unguarded, but the EMA-slope guard blocks them almost
entirely (counter-trend by construction), and the edge fails walk-forward
robustness (all profit in the second half). Regime sweep (2026-12-19): the
15m ADX<20 chop gate makes both halves profitable on both symmetric cells
(30/70 IS +$1,339/11 PF3.76 worst −$139, OOS +$4,250/18 PF5.08; 25/75 IS
+$391/3 — noise-thin — OOS +$3,199/8) and the Morning+Afternoon window
(08:50–11:30 & 13:30–14:45) also clears both halves on both cells with the
largest samples (30/70 IS +$141/54 PF1.02; 25/75 IS +$616/36), while
session-VWAP bands never clear both halves (2.0–2.5σ flips IS+/OOS−).
**Do not retune live `settings.json` from these sweeps.** Next step:
paper-forward-validate the ADX<20 gate and/or Morning+Afternoon window as
candidates (separately; untested in combination) before touching live
values. Combo check (`--sweep-regime-combo`, same day): Morning+Afternoon
+ ADX<25 is both-halves positive on both symmetric cells with safety
guards on — cleanest guarded candidate is 30/70 (IS +$1,003/19 PF1.50,
Full +$5,268/43 PF2.33, worst −$534) — while guards break standalone
Morning+Afternoon (IS negative both cells) and M+A+ADX<30 fails 30/70 IS.
Exit check (`--sweep-regime-exits`, same day): all five all-out/2-off
structures lose to the scaled bracket on the winner — best is Fixed
Runner +0.90% (Full +$2,276 PF1.39 but IS-negative), All-Out is IS ≈ $0 —
because the +0.15% TP1 partial carries the edge; keep scaled exits.
Caveats: single H7 contract series (no Z6→H7 splice), 1,500-bar
warmup vs live ~2,760, in-sample window, ADX<20 IS samples of 11 and 3
trades.
Trend sweep (`--sweep-trend`, branch `feature/regime-strategies`,
2026-12-19): MR baseline (promoted + ATR≥0.15%) reproduces the Fix B
reference exactly (Full +$6,043/91 PF 1.51; IS May–Sep −$1,302/36 PF
0.81, OOS Oct–Dec +$7,345/55 PF 2.51). Trend bracket stop 0.40% / TP1
+0.30% / TP2 +0.60% / trail 0.30%: T1 ORB15 Full −$715 PF 0.93 (IS
−$1,674, OOS +$959 PF 1.17), T1 ORB30 Full −$1,720 PF 0.92, T4 VWAP
Full +$3,739 PF 1.14 (IS negative) — all FAIL. T2 EMA Pullback (Full
+$8,628/196 PF 1.26; IS +$3,120 PF 1.18, OOS +$5,508 PF 1.34) and T3
Donchian (Full +$8,952/172 PF 1.29; IS +$2,348 PF 1.14, OOS +$6,604
PF 1.48) are positive in both halves but **fail the strict gate**
(Net &gt; 0 and PF &gt; 1.25 in BOTH halves) on IS PF — no promotion.
Combined MR+T3 overlay: IS +$1,046 PF 1.04 / OOS +$13,949 PF 1.75 /
Full +$14,995 PF 1.35 (independent sims merged; caps not shared).
Verdict: keep trend candidates offline; T2/T3 are the only
both-halves-positive families if ever revisited with fresh data.
Portfolio sweep (`--sweep-portfolio`, same day): T2/T3 tightening grid
(ADX≥25/28/30/32 × Full RTH / 08:50–14:45 / Morning+Afternoon,
standalone). T2 never lifts IS PF above 1.18 (best cell stays the
original ADX≥25 Full RTH; higher ADX erodes IS). T3 at **ADX≥30 Full
RTH passes both halves** (IS +$4,248/57 PF 1.44, OOS +$3,333/73 PF
1.27, Full +$7,582/130 PF 1.35, MaxDD −$3,646) — in-sample-selected
over a 24-cell grid, so treat as a forward-paper candidate only,
never a live retune. True shared-capacity portfolios (one loop:
shared same-side cap 1, shared 2-strike, shared cooldowns/flat lock,
shared 15% shield on $100k-base marked equity, MR arbitrates first):
MR+Best T2 Full +$11,001 PF 1.27 MaxDD −$5,992 but IS PF 1.05 FAIL;
MR+Best T3 Full +$13,506 PF 1.45 MaxDD −$4,105 (true shared curve),
IS +$3,283 PF 1.22 / OOS +$10,224 PF 1.70 — **FAIL on IS PF &lt; 1.25**
despite beating the old merged-overlay Full (+$14,995 was pre-capacity;
shared contention cost is small here: 88 MR + 104 trend trades).
Shield never tripped on the $100k base (peak-to-valley stayed &lt;15%).
Verdict: no shared portfolio passes; standalone T3 ADX≥30 is the sole
gate-passer and earns only a forward paper test if ever scheduled.

## EOD Chart & Discord

`eod_chart.py` renders a dark PNG (`reports/eod_YYYY-MM-DD.png`): 2m candles
over the 08:30–15:15 CT window (expands for out-of-window trades), small
numbered entry badges `#N` dotted-linked to TP1/TP2/R/SL/FLT exit dots, a
trade ledger table, and a Total Trades/Win Rate/Net PnL header. Zero-trade
symbols compress to a slim sparkline. Bars pin to the traded contract;
journal trades and IBKR fills are always merged (never double-counted);
markers clamp into the nearest bar range. Auto-posts once per weekday at
15:05 CT (`eod_state.json` guard) with a text recap including IBKR Daily PnL.
Manual: dashboard button / `POST /api/eod/generate-send`, or
`./venv/bin/python eod_chart.py --date YYYY-MM-DD --post-discord`.
IBKR-dependent reruns must run unsandboxed (sandbox cannot reach port 4002).

**Discord is trades-only** (2026-12-20): the webhook receives solely
`trader.py` lifecycle events as rich embeds — entry (`🚨 MES Long @
<fill>`, emerald `0x22C55E` LONG / crimson `0xEF4444` SHORT; 🎯 TP1/TP2
pts, 🏃 runner trail/active-stop, 🛑 stop pts, 💡 setup summary,
📊 regime · ADX15 · ATR15% · qty; footer `🤖 HAL RSI-3000 · Paper
Mode · Not financial advice` + ISO timestamp; optional
`DISCORD_LONG/SHORT_THUMBNAIL_URL` env thumbnail, omitted when unset),
exit (`✅ TP1/TP2 Hit`, `🛑 Stop Loss`, `🏁 Runner Exit`/`Flatten`,
green/red by leg PnL; leg PnL, remaining open, daily PnL), and
`⚠️ Safety Halt` (amber `0xF59E0B`: daily-loss `_trip` once per
episode, drawdown-shield latch once, missing protective stop once
per episode) — plus this EOD recap (already embeds). A deferred
entry (submit poll missed the fill) posts its entry embed once
when reconcile discovers the live position, latched by the journal
`entry_discord_notified` flag (restart recovery re-posts only when
that flag is False/legacy, never for already-notified entries).
Scanner
alerts (`alerts.send_alert`, routers, Donchian candidates in
`main.py`) print to console only, and every `SKIP_*` denial (ADX/ATR/
session/2-strike/daily-loss/stale/basket/blackout/slope/flat-lock,
inactive-symbol filters) stays in the scanner log + dashboard +
`nightly_review` counters. The EOD recap carries no Regime Gates /
skip dump even when stats include the telemetry.

`nightly_review.py` is the read-only post-market attribution layer:
the trader counts blocked evaluations per CT day by token
(`TRACKED_SKIP_TOKENS`: SKIP_ADX_REGIME, SKIP_LOW_ATR_REGIME,
SKIP_SESSION_WINDOW, SKIP_2STRIKE_LOCKOUT, SKIP_DAILY_LOSS_LIMIT —
the kill-switch line counts too — and SKIP_STALE_DATA) in
`_record`, exposed via snapshot as `daily_skip_counts` /
`skip_counts_date` into `runtime_state.json`; each journal trade
records `signal_price` plus signed adverse `entry_slippage_*`
(ticks/points/pct/usd, fill vs signal trigger, qty-weighted) at
submit. `nightly_review.load_daily_review` aggregates both (journal
+ runtime, stale-day counters ignored) for the local CLI/dashboard;
`eod_chart` may attach it to EOD stats (API summary) but the Discord
recap excludes it — no skip dumps on Discord. Standalone:
`./venv/bin/python nightly_review.py [--date YYYY-MM-DD]`. Nothing
here writes `settings.json` (counters are in-memory per process and
reset on restart; the journal slippage fields persist).

## Dashboard Notes

HAL RSI-3000 dark terminal (`templates/index.html`): selector tiles with
1m/3m/5m RSI, per-symbol Active Position banners (side ×qty, entry, unrealized
$, stage INITIAL/TP1 HIT/RUNNER TRAIL, TP1/TP2/STOP), dynamic Confluence
Checklist (score/4 via `checklist.py` builders: `trend_only`/STRONG TREND
leads `DONCHIAN CONFLUENCE CHECKLIST` — ADX≥`TREND_ADX_MIN`, ATR%≥0.15%,
15m EMA trend, 5m 20-bar channel High/Low + breakout status;
`mr_only`/ACTIVE RANGING CHOP leads `TTF MEAN-REVERSION CHECKLIST`;
`both` + DEAD TAPE/TRANSITION ZONE/CRASH STRESS shows a dual
`TTF (MR)`/`Donchian (T3)` toggle; per-symbol `donchian_checklist`/
`ttf_checklist`/`checklist_primary` ride `runtime_state.json` +
`/api/state`, channel from completed 5m buckets in `signals.py`, display
only), active-card 4th cell header shortened to `TP2 / RUNNER`, and a
bracket strip that mirrors the trader tick-for-tick
(including the dynamic `TP2 (1M 50 EMA)` clamp). Header shows IBKR
connection, front-month contracts (`local_symbol`), today-only PnL badges
(realized/unrealized/net-liq bound directly to IBKR fields), kill switch,
Auto-Trade switch, Emergency Flatten (confirm-guarded), and the REGIME
badge (session windows · ADX15 gate · ATR15% floor; per-symbol regime line
shows ATR15% vs the floor with ✓/✕). Calibration
form saves via `/api/settings`; order qty is locked at 3 (save rejects ≠3),
concurrency toggle offers 1 Global / per-index caps.

## Tests & Restart Checklist

- Full suite: `./venv/bin/pytest -q` — 535 passed at the last full
  run (2026-12-20). Focused files: `tests/test_backtest.py` (offline loader,
  cache roundtrip, sweep/validate/regime grids, settings-hash checks),
  `tests/test_guardrails.py` (bracket/watchdog/flat-lock), `test_trend_protection.py`
  (blackout/2-strike/slope), `test_pnl_and_reconcile.py`, `test_tp2_ema_tracking.py`,
  `test_settings.py`, `test_eod_and_guards.py`, `test_sessions.py`,
  `test_master_entry.py`, `test_macd_curl.py`, `test_trendline.py`,
  `test_indicators.py` (incl. Wilder ADX), `test_regime.py`,
  `test_risk_shield.py`, `test_trend_strategies.py`,
  `test_strategy_mode.py` (mode filter, endpoint, USD limit, live
  Donchian alerts, `_consider` trend bypass),
  `test_operational_upgrades.py` (SKIP_STALE_DATA guard + ordering,
  bracket-integrity watchdog, skip/slippage telemetry, EOD recap
  trades-only exclusion, symbol-breakdown + symbol-walkforward aggregation,
  `backtest.py --help` render regression, SYMBOL_OVERRIDES /
  ACTIVE_SYMBOLS settings+trader+dashboard wiring, sweep gates),
  `test_discord_notifications.py` (scanner alerts + SKIP_* denials never
  post; filled + deferred-fill-discovered entries, TP/SL/runner/flatten
  exits, drawdown/daily-loss/missing-stop halts post exactly once as
  rich embeds — webhook payload title/color/description/footer asserted;
  EOD recap has no skip dumps),
  `test_web_dashboard.py` (Donchian/TTF checklist items + routing in
  `/api/state`, runtime_state channel exposure, served HTML titles +
  dual toggle, `TP2 / RUNNER` card header, settings-hash check).
- Known wrinkle resolved: `test_pnl_and_reconcile`'s CT-day test stamps from
  the real clock; the fix (`_subscribe_pnl(now)` stamping the resolved
  instant) is committed in `trader.py` (2026-12-19), so fresh checkouts pass
  on any date.
- Restart checklist: stop old dashboard+scanner → start dashboard (HTTP 200
  on 8501) → start scanner → confirm `localSymbol=MESH7/MNQH7/M2KH7`-style
  subscriptions, paper connected on 4002, `/api/state` advancing, positions
  match IBKR (client 98 probe / `audit_today_fills.py` if in doubt).

## Rules for AI Agents

- Keep edits minimal and focused; never alter the IBKR 4002 port settings
  unless requested. Paper only — never route orders to 4001/live.
- Keep **this file** current-state only and under 50 KB. Append completed
  session history (files changed, status, exact next step) to
  `docs/AGENTS_ARCHIVE.md`, and refresh "Current Status" below. Never paste
  session logs into this file again.
- Scan every staged diff for secrets before committing (webhook URLs, keys,
  `.env` contents). Commit only intended files by name; leave `__pycache__`,
  `runtime_state.json` churn, caches/journals, and untracked tool configs
  (`.claude/`, `.gemini/`, `.envrc`, `.mcp.json`) uncommitted.
- IBKR-dependent verification (live probes, `--fetch-ibkr`, EOD IBKR bars)
  must run unsandboxed; the sandbox network namespace cannot reach
  `127.0.0.1:4002` and silently degrades to stale/fallback data.

## Pre-Registered Review: 2027-01-13 (written 2026-12-24, before data)

Pass/fail rules fixed now so the decision cannot drift. Applies per
leg (MR and Donchian reported separately; kill-switch days flagged —
a Donchian loss tripping the $750 kill truncates that day's MR
sample). No retuning, no setting kept on <30 trades, before review.

- Sample: ≥30 closed forward **live journal** trades per leg (MR and
  Donchian separately) spanning **≥10 distinct trading days** per
  leg (30 trades on one or two days decides nothing). Shadow ledger
  is separate confluence-slice evidence only — never pooled with
  live, never the baseline actual (it skips live gates/risk rules).
  A leg under 30 trades or under 10 days on Jan 13 = extend the
  forward test for that leg, **no verdict, no loosening** based on
  it; the other leg is judged only if it independently reaches
  both minimums.
- Profit factor ≥1.25 **net of costs** (commissions subtracted;
  journal gross P&L alone never counts).
- Beats random entries, per leg, on **per-trade expectancy**
  (round 6; gate-bias margin round 8): actual average net $/trade
  after costs **>90th percentile** of `random_baseline.py` trials
  for that leg = PASS; **75th–90th = INCONCLUSIVE, extend** (gates
  unapplied to random bias the percentile upward, size unknown,
  so a marginal result cannot pass); **<75th = FAIL**. Percentile
  built from **each trial's own average** net $/trade
  (never pooled trades, never trial totals — totals shrink toward
  zero when risk rules block entries and flatter the actual);
  actual PF reported against the trial PF distribution. Random
  entry times on the **same days** the leg's actual trades occurred,
  same trades/day, same long/short sequence (entry-time order),
  leg's own windows and bracket (MR 08:50–11:30/13:30–14:45 CT
  0.30/0.30; Donchian 08:50–14:55 CT — opening blackout applies to
  both legs — 0.40/0.60 trail 0.30), same costs, one-position /
  cooldown / 2-strike / $750-kill simulated on the random side,
  seed 20261224. Blocked random entries retry at a **random**
  allowed bar same day; kill/2-strike/runner-to-expiry may make
  the matched count unplaceable, counted unplaced — placed/
  intended placement is reported for information only and does
  **not** gate the verdict (a 95% placement gate would refuse
  almost any leg trading >1/day). Percentile/verdict refused in
  code under 30 actual trades or under 10 distinct actual days
  (only days with trades count; empty days do not pad), and on
  inconsistent actual input (per-trade P&L count / day directions
  / net must match trade count). Gate effect (rounds 7–9): live
  gate state (ADX15/ATR15%/basket rank per minute) is archived
  daily from 2026-12-24 (`gate_state` in `bars_archive/` files +
  `gate_state_today.json`) and the baseline **reads it**: when it
  covers every actual day, random entries draw only from
  gate-passing bars (MR ADX15<25 + ATR15%≥0.15; Donchian ADX15≥30,
  ATR15% 0.15–0.75, trend UP/DOWN); missing coverage or an empty
  gate-passing pool = **ungated fallback**, labeled with reason in
  every report (never mixed across days). Basket-rank never
  applies to random entries. Either mode: residual bias **upward**,
  size unknown, and the >90th PASS margin above still applies
  until this review. Baseline
  method frozen 2026-12-24 until this review except re-pinning the seeded
  test on real archived MNQ bars + real journal at 2000 trials;
  pinned synthetic/invented-actual numbers are determinism checks,
  not discrimination evidence. Opposite-direction twins do not
  count as random.
- Worst realized day > −$750 **net of commissions**, checked **both
  per leg and combined** (either breaching fails; kill-switch days
  flagged in EOD on net, e.g. Dec 22 −$748.50 gross / −$752.16 net
  flags). Realized dollars incl. stop-market slippage — see
  `docs/dec22-donchian-stop-audit.md`.
- Decision options only: keep as-is / loosen MR confluence to 2/3
  (only if the 2/3 shadow slice itself has ≥30 closed trades over
  ≥10 distinct days, passes PF/net/worst-day rules above, **and
  beats the random-entry baseline** under the same matched
  expectancy method applied to the shadow slice — same
  days/trades-per-day/side sequence, MR windows/bracket/costs/
  risk rules, same round-8 margin: >90th percentile PASS,
  75th–90th inconclusive/extend, <75th FAIL, placement
  information-only; `shadow_actual(min_aligned=2, gate_passing=True)`
  supplies per-trade/days/side sequence, CLI
  `--shadow-min-aligned 2`; labeled shadow evidence) /
  kill the failing leg (`STRATEGY_MODE` mr_only or trend_only).
  Any other change restarts the forward clock.
- **2026-12-24 note (before more live trades): Jan 13 will be
  "insufficient sample."** Live journal at writing: MR 0 closed
  trades, Donchian 1 — neither leg can reach ≥30 trades over ≥10
  days by 2027-01-13 at observed firing rates, so Jan 13 produces
  **no verdict and no loosening** for either leg. Next review is
  when **each leg** hits ≥30 closed live journal trades over ≥10
  distinct days; judge each leg then under the rules above,
  unchanged. No rule changes in between.
- **2026-12-24 exit-spec restoration:** owner MR spec (TP1 1 @
  +0.15%, TP2 1 @ +0.30%, runner 1 with 0.12% trail armed only
  after both TPs fill; tighten to 0.06% past +0.40% as coded)
  restored in commit `46189dd` (spec correction, not a retune;
  Dec 19 `80c33d5` had set TRAIL_PCT=0 unapproved). The MR
  live-journal count for this pre-registered review **starts
  from commit `46189dd`**; earlier MR journal trades (none
  closed at writing) do not count. Review rules unchanged; no
  other retuning. Backtest/audit: `docs/mr-runner-trail-2026-12-24.md`,
  `docs/settings-audit-2026-12-24.md`.

## Current Status & Next Steps (2026-12-19)

- Regime winner PROMOTED to live paper config and merged to `main`
  (2026-12-19, tests 327 passed): Sym 30/70, SL/TP 0.30% (TP1 +0.15%),
  trail 0% (disabled), Morning+Afternoon session windows, ADX15<25 chop
  gate, 2-strike + same-side cap 1 on, EMA-slope filter off, static TP2.
  Backtester diagnostics (sweep/validate/regime/combo/exits) and the
  `trader.py` `_subscribe_pnl(now)` fix ride the same merge. See the
  2026-12-19 archive entries for sweep numbers and promotion details.
- 365-day spliced validation (2026-12-19, `--validate-promoted`, 241
  sessions 2025-12-19..2026-12-18, tests 336 passed): Full +$2,040/143
  PF 1.11 MaxDD −$6,186 worst day −$736; IS (120 sess) −$1,170/21 PF 0.71
  vs OOS (121) +$3,210/122 PF 1.23. Monthly: May −$852, Jun −$14, Jul
  −$431, Aug −$1,046, Sep −$2,881, Oct +$952, Nov +$4,256, Dec +$2,056 —
  all profit is Q4 (Q3 −$4,358/62 PF 0.55); no trades before May (sparse
  substitute-contract data Dec–Apr). Verdict: forward paper evidence
  remains the judge; do not retune live values from this either.
- Q3 diagnostic (2026-12-19, `--diagnose-promoted` on the May–Dec slice,
  tests 340 passed): Q3 bleed is no-TP1 trades (32/62, −$8,561; STOP-no-TP1
  18/−$6,820), not TP1 reversals (4/−$888). Fix A breakeven-after-TP1:
  Q3 −$2,549 PF 0.73 but Q4 +$3,384 PF 1.53 (Full +$465) — rescues Q3,
  kills Q4. Fix B 15m ATR% floor: ≥0.15% Full +$6,043/91 PF 1.51
  MaxDD −$2,433 (Q3 −$1,185 PF 0.76, Q4 +$7,345 PF 2.51); ≥0.20% Full
  +$6,947/59 PF 1.79. In-sample only — forward paper-validate any floor
  before touching live values.
- ATR15% floor WIRED into the live paper gate (2026-12-19, tests 344
  passed): `MIN_ATR15_PCT` (code default 0 = off; `settings.json` opts
  in at 0.15 for Monday's forward paper test), `SKIP_LOW_ATR_REGIME` in
  `_consider` right after the ADX gate (missing ATR% fails closed),
  `signals._atr15_pct_value` on completed 15m buckets, dashboard REGIME
  badge + calibration field. Judge it on forward paper evidence only.
- Regime switcher + trend sweep on branch `feature/regime-strategies`
  (2026-12-19, `main` untouched for Monday's open): `regime.py`
  classifier, hard 15% account drawdown shield in `trader.py`
  (latching, entries-only, never flattens), `strategies/` package with
  clean subagent boundaries, and `backtest.py --sweep-trend`. MR
  baseline reproduced +$6,043/PF 1.51 exactly; T1 ORB15/30 and T4 VWAP
  fail both halves, T2/T3 positive both halves but IS PF 1.18/1.14 <
  1.25 — **no trend candidate passes the strict walk-forward gate;
  nothing promoted**. Merge decision pending Monday forward evidence.
- Portfolio tightening + shared replay (`--sweep-portfolio`, same
  branch): T2 tightening fails (IS PF peaks 1.18 at ADX≥25); T3
  Donchian ADX≥30 Full RTH passes standalone (IS PF 1.44 / OOS PF
  1.27) but both true shared-capacity portfolios FAIL the gate
  (MR+T3 IS PF 1.22). Shield inert on $100k base in-sample. Branch
  committed/pushed, then switched back to `main` untouched for
  Monday's paper open; trend work stays offline.
- Strategy-mode selector landed on `main` (2026-12-19, branch merged
  fast-forward): `STRATEGY_MODE` dashboard toggle + endpoint, live T3
  Donchian wiring with MR-first shared basket, `$600` daily-loss kill
  (`SKIP_DAILY_LOSS_LIMIT`), shield/mode/daily-loss dashboard badges.
  Monday `settings.json`: `both`, `TREND_ADX_MIN=30`, USD 600. Restart
  dashboard + scanner to pick up code (mode/limit values reload live).
- Daily-loss cap raised to $750 and index status cards shipped
  (2026-12-19, tests 420 passed): `MAX_DAILY_LOSS_USD=750` in
  `settings.json` + code defaults (dashboard badge/legend read it
  dynamically); per-symbol `regime`/`trend15` exposed in
  `runtime_state.json` and `/api/state` (`regime.display_regime`:
  STRONG TREND / TRANSITION ZONE / ACTIVE RANGING CHOP / DEAD TAPE /
  CRASH STRESS); MES/MNQ/M2K cards rebuilt as status cards (accent
  border, regime pill, ADX/ATR/trend/RSI metrics line, position bracket
  grid or waiting banner, rules legend). Restart dashboard + scanner
  Monday to pick up the card code (cap value reloads live).
- Per-symbol overrides + MNQ-only Monday gate shipped (2026-12-19,
  tests 471 passed): `SYMBOL_OVERRIDES` (root-keyed STOP/TP2, ATR
  floor, TREND_ADX_MIN) + `ACTIVE_SYMBOLS` wired through config,
  settings_store (canonical keys + aliases, strict/coerce),
  signals (`donchian_alerts(adx_min_by_symbol)`), trader (MR bracket
  + ATR floor per symbol, trend bracket untouched, active filter in
  main + process, snapshot exposure), main (inactive symbols skip
  the Donchian detector), dashboard (card `active`/`symbol_override`
  annotation, per-symbol regime ADX floor, saves preserve keys).
  Sweep proof below: NO MES/M2K cell passed (IS PF>1.20 + OOS PF>1.25
  + ≥15 trades/half), so `settings.json` now carries
  `ACTIVE_SYMBOLS=["MNQ"]` only — every other Monday value identical
  (diff = new keys only). Restart dashboard + scanner Monday to pick
  up the code; the ACTIVE_SYMBOLS value itself reloads each cycle.
- Operational upgrades shipped with `settings.json` UNTOUCHED
  (2026-12-19, tests 454 passed; hash `11fd37c9…` before/after):
  SKIP_STALE_DATA 90s guard (code constant, auto-resume), bracket-
  integrity watchdog (warning + one Discord alert per missing-stop
  episode, restore unchanged), nightly skip/slippage telemetry
  (snapshot counters + journal `entry_slippage_*`, EOD "Regime Gates
  & Slippage" section, `nightly_review.py` CLI), and read-only
  `--symbol-breakdown` (MNQ-led in-sample; see Backtester). Restart
  dashboard + scanner Monday to pick up the code; watch for
  `SKIP_STALE_DATA` on feed stalls and `BRACKET_WATCHDOG` lines.
- Discord trades-only cleanup shipped (2026-12-20, tests 502 passed;
  `settings.json` UNTOUCHED, sha256 `d640626e…` before/after):
  `alerts.send_alert` is console-only (no webhook for master/MACD/
  trendline/RSI/Donchian candidates), the EOD Discord recap drops the
  Regime Gates skip dump, and `trader.py` now posts `ENTRY FILLED`,
  `EXIT — TP1/TP2/Stop Loss/Runner/Flatten` (leg + daily PnL), and
  once-per-episode `SAFETY HALT` alerts (daily-loss trip, drawdown
  latch, missing stop). Restart dashboard + scanner Monday to pick
  up the code (no settings values changed).
- Dynamic strategy checklist shipped (2026-12-20, tests 516 passed;
  `settings.json` UNTOUCHED, sha256 `d640626e…` before/after, no trading
  logic changed): new `checklist.py` builders + completed-5m Donchian
  channel in `signals.py` expose per-symbol `donchian_checklist` (ADX≥30 /
  ATR%≥0.15% / 15m EMA trend / 20-bar High-Low + breakout status, score/4),
  `ttf_checklist`, and `checklist_primary` in `runtime_state.json` and
  `/api/state`; the detail panel leads Donchian for `trend_only`/STRONG
  TREND, TTF for `mr_only`/ACTIVE RANGING CHOP, and a dual toggle for
  `both` + DEAD TAPE/TRANSITION ZONE/CRASH STRESS; active-card header
  shortened to `TP2 / RUNNER`. Restart dashboard + scanner to pick up
  (scanner restart needed for live channel levels; dashboard rebuilds
  items 1–3 from older state).
- Cross-index confluence diagnostic shipped read-only (2026-12-20,
  tests 523; `settings.json` UNTOUCHED): `--test-confluence` Variants
  A–E — strict-3 (B) lifts in-sample Full Net/PF but IS is 1–6 trades;
  see Backtester/archive. No qty-lock change from it.
- Variant B LIVE for Monday forward test (2026-12-20, tests 535):
  `MR_REQUIRE_3INDEX_CONFLUENCE=true` in `settings.json` (false code
  fallback) gates TTF MR in `main._trade_alerts` with a
  `SKIP_3INDEX_CONFLUENCE` scanner log; Donchian untouched; TTF
  checklist shows live MES/MNQ/M2K alignment. Restart both Monday.
  Session-hours check same day: S1 live hours beat S2/S3 in-sample
  (see Backtester) — `settings.json` NY windows unchanged, no retune.
- Full dated history (2026-12-14..20: front-month pin, scaled exits, EOD,
  flat-lock, standalone-exit root cause, watchdog, trend protection, basket
  ranking, backtester builds/runs): [docs/AGENTS_ARCHIVE.md](docs/AGENTS_ARCHIVE.md).
- Exact next steps: judge promoted config on forward paper only; Jan 13 pre-registered review above governs.
- Backtest cache data fix (2026-12-24, commit 003c2ce): expired
  quarterly contracts failed qualify without `includeExpired=True`, so
  the splicer substituted thin back months (Z6/H7) and IS results on
  that cache (incl. Donchian IS PF 1.44, gate pins) are INVALID.
  Fixed: includeExpired everywhere, hard abort on fetched!=front month
  (no substitution, substituted-cache resume refused), `--data-quality`
  flat-bar report. Refetched 365d exact contracts (355,880 bars/symbol,
  259 sessions; QQQ/SPY flat ~0%, M2K flat overnight-only genuine).
  New replay: TOTAL PF 1.06 (was 1.33), Donchian PF 1.05 (was 1.26),
  MNQ Donchian PF 1.18 (was 1.56), MNQ MR PF 1.38 IS-negative/OOS-strong.
  ETF-proxy Donchian study also fails random baseline. No retuning;
  Jan 13 forward-paper rules unchanged. Detail:
  docs/backtest-cache-fix-2026-12-24.md, docs/donchian-etf-long-history.md.
