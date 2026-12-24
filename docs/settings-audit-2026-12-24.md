# HAL RSI-3000 settings audit — 2026-12-24

Audit only. No setting or code was changed by this audit, and nothing was
committed or pushed. The only file written is this report.

## Scope, method, and how to read the verdicts

Compared, as instructed:

- live `settings.json` (working tree, including the parent agent's in-progress
  `TRAIL_PCT` 0.0 → 0.12 restoration — see §1);
- `config.py` constants/defaults and `settings_store.py` defaults;
- `strategies/mean_reversion.py` (`PROMOTED_MR`, `MR_BRACKET`);
- `strategies/trend_following.py` (`TREND_*`, Donchian detector);
- `backtest.py` `PROMOTED_OVERRIDES` and replay assumptions;
- trader/main/signals/master-entry/regime guardrails: cooldowns, caps, kill
  switch, blackout, windows, ADX/ATR gates, RSI, score, confluence, active
  symbols, strategy mode, dynamic TP2, EMA slope, runner tighten, flatten
  behaviour, and the other constants that can change whether/what the bot
  trades;
- owner instructions as recorded in `AGENTS.md`, `docs/AGENTS_ARCHIVE.md`, and
  commit history (`git log`/`git show`), plus the one owner statement supplied
  by the parent agent for this audit (2026-12-24 MR bracket spec).

Verdict labels used in every table:

- **OWNER-EXPLICIT** — the repo (or the parent-supplied 2026-12-24 statement)
  records an owner request/approval for that value/behaviour.
- **PROMOTION/SWEEP** — an agent/backtest promotion decision. The value came
  from a sweep, walk-forward, or "promote the winner" step. **No explicit
  owner approval was found in the repo for it.**
- **AGENT/UNKNOWN** — introduced/changed in code or settings with a stated
  engineering rationale (or none), but **no explicit owner approval found**.
- **INITIAL/UNKNOWN** — present in the initial Grok Build commit `4027ca8`
  (2026-12-13) or the first squashed checkpoints; who specified it is not
  recorded.
- **SAFETY/BUGFIX** — agent-added protection or bug fix; still **no explicit
  owner approval found** unless stated.

Important limits, stated plainly:

1. "No explicit approval found" means *not in `AGENTS.md`,
   `docs/AGENTS_ARCHIVE.md`, commit messages/bodies, or code comments*. It is
   not proof the owner never approved verbally/in chat — those records are not
   in the repo. Only three owner-approval records exist in the repo at all
   (§2), which is itself the central finding.
2. Commit author is `vshelnutt` on 73 of 79 commits (4 are
   `HAL RSI-3000 (Muse VM)`, 2 are the GitHub noreply identity). Agents commit
   under the owner's git identity, so **authorship is not evidence of owner
   approval** and is not used as such below.
3. History is rewritten/duplicated: e.g. the Dec 24 backtest-cache/report
   commits exist in 4–5 copies each (`003c2ce`/`30e30dd`/`4cba238`/`f6e4be8`/
   `e0b74ed`/`2e0ab90`, etc.), HEAD `a14a210` duplicates `origin/main`
   `3a6ae53`, and Dec 14–16 work is squashed into checkpoints (`d79e997`,
   `06a9276`, `b5fc718`, `40ff355`, `ded2d84`, `5cedc39`) that bundle many
   archive-dated changes. Where commit date and archive date disagree, both
   are noted; the archive date is usually the work date.
4. Lowercase alias keys in `settings.json` (`order_qty`, `trail_pct`, …) carry
   the same values as their canonical keys and are not listed separately.

## 1. The known case: MR runner trail (owner spec vs `80c33d5`)

Owner statement supplied for this audit (2026-12-24): MR spec is **always**
TP1 1 @ +0.15%, TP2 1 @ +0.30%, runner 1 with **0.12% trail after TP2**.

What the repo shows:

- 2026-12-14 (archive): scaled exits introduced, runner trailed by
  `STOP_LOSS_PCT`. 2026-12-14 later (archive "risk/reward"): `TRAIL_PCT=0.10`,
  TP1-gated trail, qty 2. **2026-12-15 (archive "strict 3-leg TP1+TP2-gated
  trail", squashed into `d79e997`): qty back to 3, `TRAIL_PCT=0.12`, trail
  armed only after BOTH TP1+TP2** — i.e. the owner's stated spec was the live
  configuration from Dec 15, with stop 0.12% / target 0.24% (TP1 +0.12%,
  TP2 +0.24%) at that time.
- **2026-12-19, commit `80c33d5` "Promote regime winner to live paper config
  (ADX15 gate, session windows, static TP2, trail off)"**: `settings.json`
  `STOP_LOSS_PCT` 0.12 → 0.30, `TAKE_PROFIT_PCT` 0.24 → 0.30 (so TP1 +0.15%,
  TP2 +0.30%), **`TRAIL_PCT` 0.12 → 0.0**. The runner stopped trailing and
  rode the resized fixed −0.30% stop. Same value pinned in
  `backtest.PROMOTED_OVERRIDES` (`50108c4`, Dec 19) and
  `strategies/mean_reversion.py` `PROMOTED_MR`/`MR_BRACKET` (`aa546c9`,
  Dec 19). No owner approval for trail-off is recorded anywhere; the archive
  entry (2026-12-19 "regime winner promoted live") describes it purely as a
  sweep promotion. **Verdict: PROMOTION/SWEEP, unapproved per owner
  2026-12-24.**
- Working tree at audit time (parent restoration, uncommitted, not touched by
  this audit): `TRAIL_PCT`/`trail_pct`/`trailing_pct` = 0.12 in
  `settings.json`, `PROMOTED_MR`/`MR_BRACKET` `trail_pct` = 0.12,
  `PROMOTED_OVERRIDES["TRAIL_PCT"]` = 0.12, plus `random_baseline.py` /
  `shadow_ledger.py` text and two test expectations. HEAD still has 0.0.
- Two residuals the restoration does **not** by itself settle (flagged, not
  changed):
  - **Runner tighten**: even at `TRAIL_PCT=0.12`, the trail is not a constant
    0.12% — past +0.40% unrealised profit it tightens to 0.06%
    (`RUNNER_TRAIL_TIGHTEN_AT_PCT=0.40`, `RUNNER_TRAIL_TIGHTENED_PCT=0.06`,
    `config.py`; `trader.effective_runner_trail_pct`). Added 2026-12-16
    (archive "runner step-down"; first in commit `b5fc718`). No explicit owner
    approval found. If the owner spec means a flat 0.12% trail, this still
    deviates; if the tighten was part of the Dec 15/16 design the owner saw,
    it does not. Repo evidence cannot decide.
  - **Breakeven birth**: the TRAIL order is born with `trailStopPrice` =
    entry (`trader._activate_trailing`), so once armed the runner stop never
    sits below entry (gap/slippage aside), rather than trailing 0.12% below
    the post-TP2 peak from wherever price is. Present since the Dec 14/15
    design (archive). No explicit owner approval found.
  - `AGENTS.md` still documents the Dec 19 snapshot (`TRAIL_PCT=0.0`,
    "runner trail disabled", lines 88–93 and 303–309) and the Jan 13
    pre-registration describes the MR bracket as "0.30/0.30" with no trail.
    Docs and the restored working tree now disagree until someone updates
    them (out of scope here).

## 2. Every explicit owner approval found in the repo

Exhaustive search for owner/user/request/approval language in `AGENTS.md`,
`docs/AGENTS_ARCHIVE.md`, other `docs/*.md`, `README.md`, and all commit
messages/bodies found exactly these:

| # | Date | Record | What it approves |
|---|---|---|---|
| O1 | 2026-12-20 | Archive L54: "Request: test strict 3-index / 2-of-3 MNQ MR filters and 4-/6-contract boosts…" | Read-only confluence diagnostic only; settings untouched. Not a live change. |
| O2 | 2026-12-20 | Archive L55: "Request: implement the strict 3-index filter (flat 3 contracts) for Monday paper forward-testing, Donchian untouched." Commit `1e05042`. | **`MR_REQUIRE_3INDEX_CONFLUENCE=true`** live, flat 3 contracts, Donchian untouched. The only live setting with explicit owner approval in the repo. |
| O3 | 2026-12-20 | Archive L56: "Request: confirm Variant B on `main`, then run read-only Check A/B…" Commit `7712cdc`. | Session-hours diagnostic; NY windows untouched. Supports *keeping* then-current windows, does not approve their original values. |
| O4 | 2026-12-23 | Archive L62: "User approved forward-testing 1/3, 2/3, 3/3 alignment…" Commits `5822b52`/`b470d1f` (duplicates). | Shadow ledger only (hypothetical, no orders). Explicitly not a live loosening. |
| O5 | 2026-12-24 | Parent-supplied owner statement (not in repo). | MR TP1 1 @ +0.15%, TP2 1 @ +0.30%, runner 1, 0.12% trail after TP2 — "always". |

Everything else live today is PROMOTION/SWEEP, AGENT/UNKNOWN,
INITIAL/UNKNOWN, or SAFETY/BUGFIX under the definitions above. That includes
several changes the repo's own prior entries argued **against** making yet
(§3).

## 3. Prominent list: changed without explicit owner approval found

Ordered by trading impact, not date. "When" is archive date / commit.

| # | Setting/behaviour (current) | Change | When / commit | Evidence of basis; approval |
|---|---|---|---|---|
| U1 | MR `TRAIL_PCT` 0.12 → **0.0** (runner on fixed stop), restored to 0.12 in working tree Dec 24 | Trail disabled | 2026-12-19, `80c33d5` | Sweep winner "Symmetric 0.30/0.30/0". No explicit approval; owner Dec 24 says spec was always 0.12 trail. See §1. |
| U2 | MR bracket stop/target 0.12/0.24% → **0.30/0.30%** (TP1 +0.15%, TP2 +0.30%) | Wider stop, TP1/TP2 moved | 2026-12-19, `80c33d5` | Same promotion. TP1/TP2 levels now match owner Dec 24 spec; the −0.30% stop is not mentioned in that spec. No explicit approval found. Prior day archive (Dec 18 validate-core): "do NOT change live `settings.json` yet". |
| U3 | `SESSION_WINDOWS` **08:50–11:30, 13:30–14:45 CT** (MR only) | New entry windows | 2026-12-19, `80c33d5` | Regime sweep. Dec 19 archive L43, same day before promotion: "paper-forward-validate… before any live change; **do not combine filters**". Promotion combined windows + ADX gate + slope-off + static TP2 + trail-off at once. No explicit approval found. |
| U4 | `ADX15_MAX_THRESHOLD` **25** (MR: last completed 15m ADX < 25, fail-closed) | New chop gate | 2026-12-19, `80c33d5` | Combo sweep chose ADX<25 over the stronger-but-thin ADX<20. Same "do not combine" caveat as U3. No explicit approval found. |
| U5 | `ENABLE_EMA_SLOPE_FILTER` **false** (5m EMA-slope guard off; multiplier still 0.20) | Guard disabled live | 2026-12-19, `80c33d5` | Sweep finding that slope guard vetoes counter-trend MR. Guard itself added Dec 17 (`5c5d59e`, Dec 18) also without recorded approval. No explicit approval found for either step. |
| U6 | `ENABLE_DYNAMIC_TP2` **false** (TP2 static at +0.30% MR) | Dynamic 1m-50EMA TP2 disabled | 2026-12-19, `80c33d5` | Promotion. Dynamic TP2 itself added Dec 16 (archive; squashed `5cedc39`) without recorded approval; Dec 18 validate-core called it "roughly neutral — no blocker either way". Owner Dec 24 spec (TP2 1 @ +0.30%) is consistent with static. No explicit approval found for the toggle change. |
| U7 | `MIN_ATR15_PCT` **0.15** (MR vol floor, fail-closed) | New gate wired live | 2026-12-19, `79973a3` | Q3 diagnostic "Fix B". `AGENTS.md` Q3 entry: "forward paper-validate any floor **before touching live values**" — wired live the same day. No explicit approval found. |
| U8 | `STRATEGY_MODE` **both** (MR + live T3 Donchian, shared caps) | Donchian went live | 2026-12-19, `1f133ea` | Portfolio sweep: shared MR+T3 **failed** the strict gate (IS PF 1.22 < 1.25); `AGENTS.md`: "standalone T3 ADX≥30 is the sole gate-passer and earns only a forward paper test **if ever scheduled**" and trend entry "nothing promoted". Live `both` followed the same day. No explicit approval found. (O2 later says "Donchian untouched", i.e. owner was aware of it by Dec 20, but that is not recorded approval of going live.) |
| U9 | Donchian bracket **stop 0.40%, TP1 +0.30%, TP2 +0.60%, trail 0.30%**; detector 5m 20-bar fresh cross + 15m EMA20/50 trend + TRENDING regime | Whole trend leg parameters | 2026-12-19, `aa546c9` (offline), live via `1f133ea` | Agent-chosen candidate design; T3 failed strict gate at ADX≥25 (IS PF 1.14), passed standalone only at ADX≥30. No explicit approval found. |
| U10 | `TREND_ADX_MIN` **30** | Donchian ADX floor | 2026-12-19, `1f133ea` | "Sole both-halves passer" in a 24-cell in-sample grid (`AGENTS.md` warns: in-sample-selected, forward-paper candidate only). No explicit approval found. Dec 24 cache-fix note says the IS data behind gate pins was invalid (substituted contracts); no retune since. |
| U11 | `ACTIVE_SYMBOLS` **["MNQ"]** (MES/M2K disabled), `SYMBOL_OVERRIDES` {} | Two of three symbols off | Archive 2026-12-19; commit `f12d8c4` dated 2026-12-20 | Per-symbol sweep: **zero passing cells** for MES/M2K; MNQ-only was sole both-halves passer (thin IS). Restriction applied via `save_settings`. No explicit approval found. |
| U12 | `MAX_DAILY_LOSS_USD` **500 → 600 → 750** | Kill switch loosened twice in one day | 2026-12-19, `1f133ea` then `2fd5387` | $600 bundled with Donchian wiring; $750 bundled with dashboard cards. Only recorded analysis (`AGENTS.md`): $600-vs-$500 in-sample was noise/worse for shared portfolio. No rationale or explicit approval found for either raise. Note `PROMOTED_OVERRIDES` still pins 500 (§6). |
| U13 | `MAX_ACCOUNT_DRAWDOWN_PCT` **15** latching shield (entries off, no flatten, peak since process start) | New account shield | 2026-12-19, `aa546c9`; materialised in settings by `f12d8c4` | Agent design ("hard 15% shield"). Inert in-sample on $100k base. No explicit approval found. |
| U14 | `MAX_CONCURRENT_POSITIONS` **1 → 3 → 2** (live 2; config default 3) | Concurrency cap | 1: Dec 14 archive; 3: Dec 16 archive (squashed `b5fc718`); **2: between `40ff355` and `ded2d84`, Dec 16, no archive entry explains it** — archive L33 only notes "concurrent 2" as inspected-unchanged | 1→3 documented as agent change. 3→2 is **unexplained in repo** (possibly a dashboard save by the owner — unknowable from repo). No explicit approval found. With MNQ-only + same-side cap 1, cap 2 mainly permits one LONG + one SHORT… but flat-before-reentry per symbol means a second MNQ position still cannot open; cap binds only across symbols. |
| U15 | `MAX_CONCURRENT_SAME_SIDE` **1** + basket ranking `score = extremity + 2.0 × stretch`, per-direction winner, no backfill | Cross-index arbitration | 2026-12-18, `54f4101` | Agent design. No explicit approval found. Side effect: Donchian alerts carry no RSI, so their basket score is −inf; same-direction MR always outranks Donchian, and a denied winner does not backfill. |
| U16 | Opening blackout **08:30–08:50 CT**, 2-strike directional lockout (2 losses → direction locked for CT day), EMA-slope multiplier **0.20** | Trend-protection filters | Archive 2026-12-17; commit `5c5d59e` 2026-12-18 | Agent design. No explicit approval found. Blackout + windows mean MR entries effectively start 08:50; Donchian 08:50–14:55. |
| U17 | Cooldowns **20 min loss / 5 min win**, starting only when final contract closed **and** IBKR qty verified 0; plus `ORDER_COOLDOWN_SECONDS` **300** per symbol+side | Anti-overtrading | Dec 14 archive (20/5, RTH window); flat-verified start Dec 15 archive (`06a9276`); 300s present in initial commit `4027ca8` | Agent/initial design. No explicit approval found. |
| U18 | `RTH_START_CT` **08:45** / `RTH_END_CT` **14:55** (Donchian window; MR fallback) | Entry window | Dec 14 archive | Agent design. No explicit approval found. O3 supports not widening hours on Dec 20. |
| U19 | Runner tighten **0.40% → trail 0.06%** (MR 0.12→0.06; Donchian 0.30→0.06) | Trail step-down | 2026-12-16 archive; `b5fc718` | Agent design. No explicit approval found. See §1 residual. |
| U20 | Qty locked to exactly **3** (`REQUIRED_ORDER_QTY`), strict save/load coercion, entry refusal | Sizing lock | Qty 3 Dec 14–15 archive; hard lock Dec 16 archive (`5cedc39`) after live partial-fill bugs | SAFETY/BUGFIX. O2 ("flat 3 contracts") explicitly endorses flat-3 for Variant B on Dec 20. Original lock: no explicit approval found. |
| U21 | `ENABLE_AUTO_TRADE` **true** in settings (code default false) | Auto-trading on | Between `0249b85` (Dec 14, false) and `d79e997` (Dec 15 checkpoint, true); no archive entry records flipping it | Unknown who/when exactly. No explicit approval found in repo. Paper-only routing (port 4002, `ALLOW_LIVE_ORDERS=False`) is documented in `AGENTS.md` as a standing rule. |
| U22 | MR score gate **≥2/4** with weights divergence 1 + MACD curl 1 + trendline bounce **2**; 15-min latch window; neutral reset RSI 40–60; extension guard **>0.15% beyond EMA9** or trigger range **>2×** avg range (20-bar) | Entry definition | Score/weights/window/neutral: initial commit `4027ca8`; trade threshold 2: Dec 14 archive; extension guard: Dec 14 archive (squashed `d79e997`) | INITIAL/AGENT. No explicit approval found. Note bounce alone = 2 = trade-ready score. |
| U23 | `STALE_BAR_MAX_AGE_SECONDS` **90** (code-only, deliberately not a settings key), `MAX_SIGNAL_AGE_SECONDS` **180**, scan interval **60s** | Freshness guards | 90s: 2026-12-19 `94c8b8b`; 180s: initial commit; 60s: config | SAFETY/INITIAL. No explicit approval found. |
| U24 | **No scheduled live flatten.** Entries stop 14:55 (Donchian) / 14:45 (MR window end), but open positions/runners are **not** flattened at a set time live; exits are GTC/outside-RTH. Backtest flattens at replay end **15:15 CT**; random baseline assumes runner expiry ~15:05. | Live/backtest mismatch | Live: by absence (only kill-switch/emergency/watchdog flatten); backtest `REPLAY_END_MIN=15:15` | Unknown whether owner expects an EOD flatten. No explicit approval found for either behaviour. Positions can ride past the close/overnight on working exits. |
| U25 | Regime classifier thresholds: ATR15% **<0.15 DEAD_TAPE, >0.75 CRASH_STRESS**, ADX15 **≥25 TRENDING**; Donchian therefore also needs ATR15% ∈ [0.15, 0.75] and 15m EMA20/50 alignment | Trend gate band | 2026-12-19, `aa546c9` | Agent design. The 0.75 ceiling and EMA20/50 requirement are not settings keys and are easy to miss. No explicit approval found. |

## 4. Full live-settings table (`settings.json` canonical keys)

Working-tree values (trail restoration included). "Code default" is
`config.py`/`settings_store.DEFAULTS` — what loads if the key/file is absent.

| Setting | Live | Code default | When set to live value | Verdict / evidence |
|---|---|---|---|---|
| `RSI_OVERSOLD` / `RSI_OVERBOUGHT` | 30 / 70 | 30 / 70 | Initial commit `4027ca8` Dec 13; kept through every sweep (25/75, 22/78 tested, not adopted) | INITIAL/UNKNOWN. No explicit approval found. |
| `ENABLE_AUTO_TRADE` | true | false | Dec 14–15, see U21 | AGENT/UNKNOWN. |
| `MAX_SHARES_PER_TRADE` | 3 | 3 | Dec 14 archive (10→3; briefly 2 Dec 14, back to 3 Dec 15) | AGENT/UNKNOWN; flat-3 endorsed in O2. |
| `STOP_LOSS_PCT` (MR) | 0.30 | **0.12** | Dec 19 `80c33d5` (0.12→0.30); earlier 0.10→0.05→0.12 Dec 14 | PROMOTION/SWEEP (U2). Default ≠ live: fallback risk §6. |
| `TAKE_PROFIT_PCT` (MR; TP1 = ½) | 0.30 (TP1 +0.15%) | **0.24** | Dec 19 `80c33d5` (0.24→0.30) | PROMOTION/SWEEP; TP levels match O5. |
| `TRAIL_PCT` (MR runner) | **0.12** working tree; 0.0 at HEAD | 0.12 | 0.12 Dec 15; 0.0 Dec 19 `80c33d5`; restoration uncommitted Dec 24 | OWNER-EXPLICIT per O5 for 0.12; the 0.0 period was PROMOTION/SWEEP unapproved (U1). |
| `MAX_DAILY_LOSS_USD` | 750 | 750 | 500 initial → 600 → 750 Dec 19 (`1f133ea`, `2fd5387`) | AGENT/UNKNOWN (U12). |
| `STRATEGY_MODE` | both | **mr_only** | Dec 19 `1f133ea` | PROMOTION/SWEEP, against strict-gate result (U8). |
| `TREND_ADX_MIN` | 30 | 30 | Dec 19 `1f133ea` | PROMOTION/SWEEP (U10). |
| `MAX_ACCOUNT_DRAWDOWN_PCT` | 15 | 15 | Dec 19 `aa546c9`/`f12d8c4` | AGENT/UNKNOWN (U13). |
| `MAX_CONCURRENT_POSITIONS` | 2 | **3** | 1 Dec 14 → 3 Dec 16 → 2 Dec 16 unexplained | AGENT/UNKNOWN (U14). |
| `MAX_CONCURRENT_SAME_SIDE` | 1 | 1 | Dec 18 `54f4101` | AGENT/UNKNOWN (U15). |
| `COOLDOWN_LOSS_MINUTES` / `COOLDOWN_WIN_MINUTES` | 20 / 5 | 20 / 5 | Dec 14 archive | AGENT/UNKNOWN (U17). |
| `RTH_START_CT` / `RTH_END_CT` | 08:45 / 14:55 | same | Dec 14 archive | AGENT/UNKNOWN (U18). |
| `OPEN_BLACKOUT_START_CT` / `END` | 08:30 / 08:50 | same | Dec 17 archive; `5c5d59e` | AGENT/UNKNOWN (U16). |
| `EMA_SLOPE_ATR_MULTIPLIER` | 0.20 (inert, filter off) | 0.20 | Dec 17 archive; `5c5d59e` | AGENT/UNKNOWN (U5/U16). |
| `ADX15_MAX_THRESHOLD` | 25 | **0 (off)** | Dec 19 `80c33d5` | PROMOTION/SWEEP (U4). |
| `MIN_ATR15_PCT` | 0.15 | **0 (off)** | Dec 19 `79973a3` | PROMOTION/SWEEP (U7). |
| `SESSION_WINDOWS` | 08:50–11:30, 13:30–14:45 | **[] (RTH fallback)** | Dec 19 `80c33d5` | PROMOTION/SWEEP (U3). |
| `ENABLE_EMA_SLOPE_FILTER` | false | **true** | Dec 19 `80c33d5` | PROMOTION/SWEEP (U5). |
| `ENABLE_DYNAMIC_TP2` | false | **true** | Dec 19 `80c33d5` | PROMOTION/SWEEP (U6). |
| `MR_REQUIRE_3INDEX_CONFLUENCE` | true | false | Dec 20 `1e05042` | **OWNER-EXPLICIT (O2).** Definition in §5. |
| `SYMBOL_OVERRIDES` | {} | {} | Dec 19 archive / `f12d8c4` | AGENT/UNKNOWN (mechanism; no values set). Override fields allowed: MR stop/target, ATR floor, `TREND_ADX_MIN`; never trend bracket. |
| `ACTIVE_SYMBOLS` | ["MNQ"] | **[] = all** | Dec 19 archive / `f12d8c4` | PROMOTION/SWEEP (U11). |
| `DISCORD_WEBHOOK_URL` | "" (env `.env` used) | "" | Dec 19–20 Discord cleanup (`92eb20f`, `47dae96`) | AGENT/UNKNOWN; not a trading parameter. Trades-only Discord, skip tokens console-only. |

## 5. Strategy definitions and code-only guardrails

### 5.1 MR (TTF) entry definition

| Item | Current value/behaviour | When | Verdict |
|---|---|---|---|
| Symbols mapping | SPY→MES, QQQ→MNQ, IWM→M2K; live trading MNQ only (U11), MES/M2K still scanned for confluence | Dec 14 archive | AGENT/UNKNOWN |
| Timeframes / RSI | 1m/3m/5m HA-RSI(14), full history; **1m reads forming bar**, 3m/5m read last closed bar while forming (`signals.select_bar_index`) | Initial commit; forming-bar semantics in initial `signals.py` docstring (Pine-matching) | INITIAL/UNKNOWN. Live MR can trigger intra-bar on 1m; backtest/shadow completed-bar semantics differ — see §6. |
| TTF trigger | All 3 TF RSI ≤30 (LONG) or ≥70 (SHORT), inclusive | Initial | INITIAL/UNKNOWN |
| Score | divergence 1 + MACD curl 1 + trendline bounce 2, max 4; trade needs ≥2 (`CONFLUENCE_MIN_SCORE=2`, `TRADE_THRESHOLD=2`) and active TTF direction | Weights initial; threshold Dec 14 | INITIAL/AGENT (U22) |
| Latch | Flags latch in 15-min window from arming; score-2 standard alert leaves window open, ≥3 locks until expiry or all RSI neutral 40–60; expired same-side latch blocks re-arm until side clears | Initial | INITIAL/UNKNOWN |
| Divergence | HA-close vs RSI, 20-bar lookback, half-window extremes (`DIVERGENCE_LOOKBACK=20`) | Initial | INITIAL/UNKNOWN |
| MACD curl | 12/26/9 on closes, last closed bar, line trough/peak + histogram tick rules | Initial | INITIAL/UNKNOWN |
| Trendline bounce | 1m closed bars; ATR14, proximity 0.40×ATR, break buffer 0.20, pivot side 1, anchor lookback 15, cooldown 3 bars | Initial | INITIAL/UNKNOWN |
| Extension guard | Block if >0.15% beyond 1m EMA9 in trade direction, or trigger range >2× 20-bar avg range moving in direction; missing inputs skip check (fail-open) | Dec 14 archive | AGENT/UNKNOWN |
| 3-index confluence (Variant B) | MES+MNQ+M2K each: 1m/3m/5m RSI beyond 30/70 in direction **and** 1m close within 0.15% EMA9 tolerance on MR side; EMA leg fail-open if missing; missing stamp fails closed in `main._trade_alerts` | Dec 20 `1e05042` | **OWNER-EXPLICIT (O2)** for the gate; exact EMA-leg definition was agent-implemented to mirror the diagnostic. |
| Basket ranking | `extremity + 2.0×stretch`; extremity from min/max RSI vs thresholds; stretch = signed (ref vs EMA9)/avg-range; missing RSI −inf; per-direction cap 1; no backfill | Dec 18 `54f4101` | AGENT/UNKNOWN (U15) |
| MR gates in trader | Blackout, session windows, ADX15<25, ATR15%≥0.15 (both fail-closed, completed 15m bars), cooldown, flat lock, 2-strike, slope (off), caps, shield, kill, stale/fresh, score | Dec 17–19 commits above | PROMOTION/AGENT per U3–U7, U13, U16 |
| MR bracket | Qty 3 market entry, exits anchored off avg fill, tick-rounded; TP1 1 @ +0.15%, TP2 1 @ +0.30% static, stop −0.30% resized 3→2 on TP1, runner 1 trail 0.12% after both TPs (working tree), breakeven birth, tighten to 0.06% past +0.40% | Dec 14–16 design; Dec 19 levels; Dec 24 trail restoration | TP/trail levels OWNER-EXPLICIT (O5); stop level, breakeven birth, tighten: no explicit approval found |
| Dynamic TP2 (off) | If enabled: TP2 tracks 1m EMA50, floor `max(stop×1.25, 0.15%)`, >TP1 by ≥1 tick, modify-in-place, market-close on cross. Code defaults would re-enable it if settings key lost | Dec 16 archive | AGENT/UNKNOWN (U6) |

### 5.2 Donchian (T3) entry definition

| Item | Current value/behaviour | When | Verdict |
|---|---|---|---|
| Detector | Completed 5m close fresh-crosses prior-20-bar 5m high/low (prev close inside channel); `DONCHIAN_BARS=20` | Dec 19 `aa546c9` | PROMOTION/SWEEP (U9) |
| Regime/trend proof | Last completed 15m: TRENDING (ATR15% 0.15–0.75, ADX≥25) **and** ADX ≥ `TREND_ADX_MIN` 30 **and** EMA20/50 trend aligned (UP for LONG, DOWN for SHORT) | Dec 19 `aa546c9`/`1f133ea` | PROMOTION/SWEEP (U9/U10/U25) |
| Score | Alert hard-codes `score=3` to pass shared ≥2 guardrail | Dec 19 `1f133ea` | AGENT/UNKNOWN (design shortcut, documented in code/`AGENTS.md`) |
| Gates applied | Blackout 08:30–08:50, RTH 08:45–14:55 (effective 08:50–14:55), cooldown, flat lock, 2-strike, caps/basket, shield, kill, stale/fresh | Dec 19 `1f133ea` | AGENT/PROMOTION |
| Gates bypassed | MR session windows, ADX chop gate, ATR floor (regime band substitutes), EMA slope, dynamic TP2, 3-index confluence, extension guard, master score latch | Dec 19 `1f133ea`; confluence bypass confirmed O2 | AGENT design; confluence bypass OWNER-EXPLICIT via O2 |
| Bracket | Stop 0.40%, TP1 1 @ +0.30%, TP2 1 @ +0.60% static, runner trail 0.30% after both TPs, breakeven birth, **tighten to 0.06% past +0.40%** | Dec 19 `aa546c9`, live `1f133ea`; tighten Dec 16 | PROMOTION/SWEEP (U9/U19) |
| Dedup/freshness | One alert per 5m cross close, persisted watermark; after restart only crosses completing after process start may order | Dec 19 wiring; persistence Dec 22 archive (`1389ff5`/`8b2796c` duplicates) | SAFETY/BUGFIX, no explicit approval found |
| Other trend candidates | T1 ORB15/30, T2 EMA pullback, T4 VWAP exist in `strategies/trend_following.py` but are **not live**; only T3 is wired | Dec 19 `aa546c9` | Offline only; T2 also both-halves positive but failed gate, not promoted |

### 5.3 Shared trader guardrails / execution constants

| Item | Current | When | Verdict |
|---|---|---|---|
| Paper-only | Port 4002 data+orders, clients 1/11 (EOD 99, audit 98), `ALLOW_LIVE_ORDERS=False`, DU/DF accounts only | Dec 13–14 | Standing rule in `AGENTS.md`; INITIAL/AGENT |
| Entry order | Market order qty 3; standalone TP1/TP2/STOP (no parentId/OCA — IBKR rewrites bracket children to parent qty, proven live Dec 16) | Market Dec 16 archive (`ded2d84`); standalone Dec 16 archive | SAFETY/BUGFIX |
| Flat-before-reentry | No re-entry with any live/internal position or working order on symbol; global only if cap=1; unverifiable IBKR state fails closed | Dec 15 archive (`06a9276`), per-symbol Dec 16 | SAFETY/AGENT |
| 2-strike lockout | 2 consecutive losing closes in a direction (all symbols, CT day, journal-derived) locks direction for day; win/scratch resets counter, never unlocks | Dec 17 archive / `5c5d59e` | AGENT/UNKNOWN (U16) |
| Kill switch | Daily PnL (IBKR today-only, CT) ≤ −$750: cancel orders, flatten, halt to next ET day (`_trip`; note ET halt day vs CT PnL day) | $500 initial; raises U12 | AGENT/UNKNOWN |
| Drawdown shield | ≥15% peak-to-valley NetLiquidation since process start: latch entries off, exits keep working, restart re-seeds peak; unknown equity never trips | Dec 19 `aa546c9` | AGENT/UNKNOWN (U13) |
| Freshness | Signal bar age ≤180s past bar end; stale guard: latest 1m bar opened >90s ago in active window blocks; exactly 90s allowed | 180 initial; 90 Dec 19 `94c8b8b` | INITIAL/SAFETY |
| Order cooldown | 300s per symbol+side after a submitted entry (`ORDER_COOLDOWN_SECONDS`), in addition to exit cooldowns | Initial commit | INITIAL/UNKNOWN |
| Hard initial-SL watchdog | Price at/past initial stop (equality breaches) → cancel symbol orders, market-flatten remainder | Dec 16 archive (`5cedc39`) | SAFETY/BUGFIX |
| Bracket-integrity watchdog | Missing protective stop → warning + one Discord alert/episode; restore re-arms same cycle | Dec 19 `94c8b8b` | SAFETY/AGENT |
| Reconcile | Every cycle: restore missing TP1/TP2/STOP/TRAIL, market-close crossed TP2, resize stop to live qty, cancel stale entry LIMITs on flat symbols | Dec 16 archive entries | SAFETY/BUGFIX |
| Flatten | Emergency (dashboard, confirm) and kill-switch flatten only; **no timed EOD flatten live** (U24). Flatten limit cushion `max($1.00, 0.5% of ref)` | Initial/Dec 14 | AGENT/UNKNOWN |
| Rollover | Front month rolls within 4 days of expiry, shared data/order resolver | Dec 15 archive | AGENT/UNKNOWN |
| Scan/data | 60s scan, 2D 1m bars `useRTH=False`, HMDS reset 20:30–21:30 ET handling | Initial/Dec 14 | INITIAL/AGENT |
| Legacy constants | `STOP_LOSS_DOLLARS=0.25`, `TAKE_PROFIT_DOLLARS=0.50`, `ENTRY_OFFSET_TICKS=2`, `ENTRY_OFFSET_DOLLARS=0.10`, `MAX_OPEN_POSITIONS_PER_SYMBOL=1` — mostly superseded by percent bracket/market entries; per-symbol cap 1 still in guardrail math | Dec 14 archive | AGENT/UNKNOWN; dead-ish but present |

## 6. Pinned specs, backtest assumptions, and mismatches

| Item | Current | Verdict / note |
|---|---|---|
| `PROMOTED_MR` (working tree) | RSI 30/70, stop/target 0.30, trail 0.12, concurrent 2, same-side 1, windows M+A, ADX25, ATR0.15, slope off, dynamic off, blackout 08:30–08:50 | Mirror of promotion (U1–U7); trail now O5. Omits mode/active/confluence/kill/shield/cooldowns — not a complete live spec. |
| `MR_BRACKET` | stop 0.30, target 0.30, trail 0.12, dynamic false | Same as above. |
| `TREND_*` | stop 0.40, target 0.60, trail 0.30 | U9. |
| `backtest.PROMOTED_OVERRIDES` | As `PROMOTED_MR` plus qty 3, auto-trade true, cooldowns 20/5, RTH 08:45–14:55, **`MAX_DAILY_LOSS=500`**; trail 0.12 in working tree (0.0 at HEAD) | Created Dec 19 `50108c4` when kill was still 500; **never updated for 600/750, ATR floor, mode both, MNQ-only, confluence, shield**. `--validate-promoted` therefore does not replay current live config. PROMOTION/SWEEP artefact. |
| Backtest costs | Commission $0.62/contract/side, 1-tick adverse slippage entry + market exits, TP limits at level, next-open fills | Dec 16 audit-derived commission; agent assumptions, no explicit approval found. |
| Backtest flatten/clock | Replay 08:30–15:15 CT, flatten at session end/15:15, kill-switch flatten; warmup 1500 1m bars vs live ~2760 | Agent assumptions; live has no 15:15 flatten (U24). |
| Backtest gate placement | Regime gates pre-basket in research sweeps; live ADX/ATR gates post-basket in `_consider` (blocked winner waits, no backfill) | Documented in archive Dec 19; promotion numbers not exactly live mechanics. |
| Config-default fallback | If `settings.json` keys are lost/coerced, defaults revert to stop 0.12/target 0.24, concurrent 3, slope **on**, dynamic TP2 **on**, ADX/ATR gates **off**, no session windows, mode mr_only, all symbols active, auto-trade off | Mixed-era defaults (Dec 15 bracket + Dec 19 toggles). No explicit approval found; a settings-file accident silently changes strategy. |
| `AGENTS.md` snapshot | Still Dec 19 values incl. `TRAIL_PCT=0.0`; Jan 13 pre-registration frozen Dec 24 describes MR bracket without trail and Donchian 08:50–14:55 0.40/0.60 trail 0.30, kill $750, ≥30 trades/≥10 days, PF≥1.25 net, random-baseline >90th pct | Docs lag working tree. Jan 13 rules: agent/Grok-audit pre-registration (`74a67ed`…`5952fc9`); no explicit owner approval found in repo for the review criteria themselves. |
| Dec 24 data invalidation | Cache fix (`003c2ce` + duplicates): expired-contract substitution invalidated IS results incl. Donchian IS PF and gate pins; refetch PFs collapse (total 1.06, Donchian 1.05); "no retuning" | The Dec 19 promotions (U2–U11) were selected on data later declared invalid. Settings were deliberately left unchanged Dec 24 pending forward paper/Jan 13 — also no explicit owner approval found for that hold decision in repo. |

## 7. Timeline of live-affecting changes (condensed)

- **2026-12-13** `4027ca8` Initial Grok Build: RSI 30/70, qty 10, stop/target
  0.10/0.20, kill $500, auto-trade off, score weights/latch, MACD/divergence/
  bounce definitions, 180s freshness, 300s order cooldown.
- **2026-12-14** (archive; squashed later): micro futures MES/MNQ/M2K, qty 3,
  scaled TP1/TP2/runner, score≥2 trade gate, TP/SL halved then widened
  (0.05/0.10 → 0.12/0.24, trail 0.10, qty 2, extension guard), cooldowns
  20/5, RTH 08:45–14:55, concurrent 1.
- **2026-12-15** (archive; `d79e997`, `06a9276`): strict 3-leg, qty 3,
  trail 0.12 after TP1+TP2, flat-before-reentry, cooldown after verified
  flat, rollover 4d. Auto-trade true by checkpoint.
- **2026-12-16** (archive; `b5fc718`, `40ff355`, `ded2d84`, `5cedc39`):
  concurrent 1→3→2 (2 unexplained), runner tighten 0.40→0.06, standalone
  exits, market entries fill-anchored, dynamic TP2 EMA50, hard SL watchdog,
  qty-3 lock.
- **2026-12-17/18** (archive; `5c5d59e`, `54f4101`): blackout, 2-strike,
  EMA-slope 0.20, basket ranking + same-side cap 1. Sweeps say do not retune
  live yet (Dec 18).
- **2026-12-19** promotion day: regime sweep/combo/exits (`24d4142`,
  `d474ad3`) → `80c33d5` MR promotion (0.30/0.30, trail 0, windows, ADX25,
  slope off, static TP2) → `50108c4` pinned overrides (kill 500) →
  `79973a3` ATR floor 0.15 → `aa546c9` regime/trend candidates + 15% shield →
  `1f133ea` mode both + Donchian live + ADX30 + kill 600 → `2fd5387` kill
  750 → `94c8b8b` stale guard 90s → `f12d8c4` (dated Dec 20) MNQ-only.
  No explicit owner approval recorded for any Dec 19 live change.
- **2026-12-20** `1e05042` Variant B 3-index gate — **owner-requested (O2)**.
  Session-hours diagnostic keeps NY hours (O3).
- **2026-12-22** Donchian dedup persistence, restart journaling (bug fixes).
- **2026-12-23** Shadow confluence ledger — **user-approved (O4)**, no live
  change.
- **2026-12-24** Grok audit rounds, Jan 13 pre-registration, backtest cache
  invalidation, no retuning. Owner states MR trail spec was always 0.12
  (O5); parent restoring trail in working tree.

## 8. Bottom line

1. Only one live setting has explicit owner approval in the repo:
   `MR_REQUIRE_3INDEX_CONFLUENCE=true` (O2, Dec 20), plus flat-3 contracts in
   the same request, and the Dec 24 owner MR bracket spec (O5) covering
   TP1 +0.15% / TP2 +0.30% / runner trail 0.12% after TP2.
2. The entire Dec 19 promotion stack — MR 0.30/0.30 bracket, trail-off
   (now being restored), session windows, ADX<25 gate, slope off, static
   TP2, ATR floor, Donchian live in `both` mode with its 0.40/0.60/0.30
   bracket and ADX≥30, MNQ-only, kill $500→$750, 15% shield — is
   sweep/agent decision-making with **no explicit owner approval found**,
   and several steps contradict the repo's own immediately-prior
   "do not retune / validate first / nothing promoted" entries. The data
   those sweeps used was declared invalid on Dec 24.
3. Earlier agent/initial design choices still live and unapproved on repo
   evidence: score weights/threshold, extension guard, cooldowns, RTH
   window, blackout, 2-strike, basket ranking/same-side cap, concurrent
   cap 2 (origin unexplained), runner tighten to 0.06%, breakeven trail
   birth, freshness/stale limits, auto-trade on, and no timed live flatten.
4. This audit changed nothing. Decisions for the owner/parent: confirm or
   revert each U-item, decide whether tighten/breakeven-birth are part of
   the MR spec, whether a timed flatten should exist, and update
   `AGENTS.md`/`PROMOTED_OVERRIDES` once the trail restoration lands.
