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
- `eod_chart.py`: End-of-day PNG + Discord recap (trades, IBKR fills merged,
  PnL). Auto-posts 15:05 CT weekdays once per day.
- `backtest.py`: Offline replay + diagnostics (`--compare-guards`,
  `--optimize`, `--sweep-core`, `--validate-core`, `--sweep-regime`). See
  Backtester below.
- `audit_today_fills.py`: Read-only IBKR fills/PnL audit (client 98).
  Execution queries are account-wide via `ExecutionFilter(clientId=0)`.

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

Live `settings.json` snapshot (2026-12-19): `ENABLE_AUTO_TRADE=true`,
`RSI_OVERSOLD=30`, `RSI_OVERBOUGHT=70`, `STOP_LOSS_PCT=0.12`,
`TAKE_PROFIT_PCT=0.24`, `TRAIL_PCT=0.12`, `MAX_SHARES_PER_TRADE/order_qty=3`,
`MAX_CONCURRENT_POSITIONS=2` (config default 3; **1 = global lock**),
`MAX_CONCURRENT_SAME_SIDE=1`, `RTH_START_CT=08:45`, `RTH_END_CT=14:55`,
blackout `08:30–08:50`, `COOLDOWN_LOSS_MINUTES=20`,
`COOLDOWN_WIN_MINUTES=5`, `MAX_DAILY_LOSS=500`.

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

## Protection Filters & Guardrail Order

`guardrail_decision` denies in this order (tokens appear in scanner/paper
logs): opening blackout → RTH window → 2-strike lockout → EMA slope →
exit cooldown → flat-before-entry → basket rank (selection, upstream).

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
- Daily loss kill: `MAX_DAILY_LOSS=500` trips the kill switch on today's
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
  by ≥1 tick (static fallback when no EMA is available). Updates modify the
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
```

- `--fetch-ibkr` pulls `--days` calendar days of `useRTH=False` 1m bars on
  read-only client 99 (7-day chunks, one front contract per root) into
  gitignored `backtest_bars_cache.json` (~17 MB for 60 days). The full Globex
  session matters: indicators warm up overnight like the live bot.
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
values. Caveats: single H7 contract series (no Z6→H7 splice), 1,500-bar
warmup vs live ~2,760, in-sample window, ADX<20 IS samples of 11 and 3
trades.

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

## Dashboard Notes

HAL RSI-3000 dark terminal (`templates/index.html`): selector tiles with
1m/3m/5m RSI, per-symbol Active Position banners (side ×qty, entry, unrealized
$, stage INITIAL/TP1 HIT/RUNNER TRAIL, TP1/TP2/STOP), Confluence Checklist
(score/4), and a bracket strip that mirrors the trader tick-for-tick
(including the dynamic `TP2 (1M 50 EMA)` clamp). Header shows IBKR
connection, front-month contracts (`local_symbol`), today-only PnL badges
(realized/unrealized/net-liq bound directly to IBKR fields), kill switch,
Auto-Trade switch, and Emergency Flatten (confirm-guarded). Calibration
form saves via `/api/settings`; order qty is locked at 3 (save rejects ≠3),
concurrency toggle offers 1 Global / per-index caps.

## Tests & Restart Checklist

- Full suite: `./venv/bin/python -m pytest -q` — 307 passed at the last full
  run (2026-12-19). Focused files: `tests/test_backtest.py` (offline loader,
  cache roundtrip, sweep/validate/regime grids, settings-hash checks),
  `tests/test_guardrails.py` (bracket/watchdog/flat-lock), `test_trend_protection.py`
  (blackout/2-strike/slope), `test_pnl_and_reconcile.py`, `test_tp2_ema_tracking.py`,
  `test_settings.py`, `test_eod_and_guards.py`, `test_sessions.py`,
  `test_master_entry.py`, `test_macd_curl.py`, `test_trendline.py`,
  `test_indicators.py` (incl. Wilder ADX).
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

## Current Status & Next Steps (2026-12-19)

- Backtester diagnostics (`--sweep-core`/`--validate-core` from `9c858c3`,
  `--sweep-regime` added 2026-12-19) and the `trader.py` `_subscribe_pnl(now)`
  PnL-day fix are committed and pushed on `feature/backtester` (tests 307
  passed). Live `settings.json` untouched by all backtest work (sha256
  `23830de7…`). Regime findings: ADX<20 and Morning+Afternoon clear both
  walk-forward halves on both symmetric cells (thin IS samples); VWAP
  bands do not — see the 2026-12-19 archive entry.
- Full dated history (2026-12-14..19: front-month pin, scaled exits, EOD,
  flat-lock, standalone-exit root cause, watchdog, trend protection, basket
  ranking, backtester builds/runs): [docs/AGENTS_ARCHIVE.md](docs/AGENTS_ARCHIVE.md).
- Exact next steps: (1) restart scanner + dashboard and confirm live
  subscriptions/`/api/state` after the cleanup; (2) in the next RTH session
  confirm the still-unverified live trend-protection tokens —
  `SKIP_OPEN_BLACKOUT` 08:30–08:50, `SKIP_2STRIKE_LOCKOUT` after a second
  same-direction loss, `SKIP_EMA_SLOPE` on steep-slope counter-trend
  signals, `SKIP_BASKET_RANK` on simultaneous same-direction setups;
  (3) paper-forward-validate the regime candidates (ADX<20 chop gate
  and/or Morning+Afternoon window, separately) and decide the EMA-slope
  guard's fate for mean-reversion entries (exempt strict-RSI cells, raise
  multiplier toward 0.60, or drop slope) from forward evidence — no live
  `settings.json` change yet.
