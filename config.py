"""Scanner and paper-trading settings.

Market data and order routing share the local IBKR paper gateway on
port 4002 over separate client IDs. Auto-trading stays off until
ENABLE_AUTO_TRADE is changed.
"""

import os

from dotenv import load_dotenv

load_dotenv()

IB_HOST = os.getenv("IB_HOST", "127.0.0.1")
IB_DATA_PORT = int(os.getenv("IB_DATA_PORT", "4002"))
IB_DATA_CLIENT_ID = int(os.getenv("IB_DATA_CLIENT_ID", "1"))

IB_PAPER_PORT = int(os.getenv("IB_PAPER_PORT", "4002"))
IB_PAPER_CLIENT_ID = int(os.getenv("IB_PAPER_CLIENT_ID", "11"))

# Dedicated read-only client for standalone EOD history/fill downloads.
# It never collides with the scanner data client (1) or the paper trader (11).
IB_EOD_CLIENT_ID = int(os.getenv("IB_EOD_CLIENT_ID", "99"))

# Dedicated read-only client for the fills audit (audit_today_fills.py).
# Execution/position queries are ACCOUNT-wide, not per-client: the audit
# and the trader's post-flatten sync both use ExecutionFilter(clientId=0),
# which asks IBKR for fills from ALL client IDs, so fills placed by the
# paper trader (11), TWS, or a manual flatten are never missed. (The
# Gateway "Master API Client Id" setting is the streaming equivalent:
# setting it to 11 would also route every client's execDetails to the
# paper trader. It is a Gateway-side option; ExecutionFilter(0) needs
# no Gateway change.)
IB_AUDIT_CLIENT_ID = int(os.getenv("IB_AUDIT_CLIENT_ID", "98"))

# Orders are refused on port 4001 and on any account that is not a paper DU* id.
ALLOW_LIVE_ORDERS = False

# Alerts and the dashboard show the equity name. The bars are the CME micro future.
# CME non-professional level 1 (top of book) is the market-data subscription.
SYMBOLS = {
    "SPY": "MES",
    "QQQ": "MNQ",
    "IWM": "M2K",
}
TRADE_SYMBOLS = ["SPY", "QQQ", "IWM"]
TIMEFRAMES = [1, 3, 5]
CME_EXCHANGE = "CME"
# Roll data and orders to the next quarterly contract once the front month
# is this many days from expiry (Dec Z6 expires Fri 2026-12-18, so the book
# rolls to Mar H7 on Dec 14). One shared resolver keeps both pinned together.
ROLLOVER_DAYS_BEFORE_EXPIRY = 4
FUTURE_TICK = {"MES": 0.25, "MNQ": 0.25, "M2K": 0.10}
# Dollars per point (tick value = multiplier * tick): MES $5/pt, MNQ $2/pt, M2K $5/pt.
FUTURE_MULTIPLIER = {"MES": 5.0, "MNQ": 2.0, "M2K": 5.0}
# Minimum confluence score (out of 4) required before an auto-trade may fire.
CONFLUENCE_MIN_SCORE = 2


def display_name(symbol: str) -> str | None:
    """Equity label for a display name or a CME root."""
    if symbol in SYMBOLS:
        return symbol
    for name, root in SYMBOLS.items():
        if root == symbol:
            return name
    return None

RSI_PERIOD = 14
# Defaults. The scanner reloads settings.json each cycle and uses those values.
RSI_OVERSOLD = 30
RSI_OVERBOUGHT = 70
DIVERGENCE_LOOKBACK = 20

# 1-minute trades are requested from IBKR. 3m and 5m candles are aggregated
# from that same series so every timeframe sees the same prints.
# RSI is always computed on the full returned history (never a 300-bar trim).
BAR_SIZE = {1: "1 min", 3: "3 mins", 5: "5 mins"}
BAR_DURATION_CANDIDATES = {
    # 2 D of 1-minute bars covers two CME sessions.
    1: ["2 D", "1 D"],
}
HISTORICAL_TIMEOUT = 30
REQUEST_GAP_SECONDS = 0.6
PACING_BACKOFF_SECONDS = 20
UNSUBSCRIBED_RETRY_SECONDS = 6 * 60 * 60

# IBKR takes the historical farm down around 8:30–9:30 PM ET.
HMDS_RESET_START = (20, 30)
HMDS_RESET_END = (21, 30)

SCAN_INTERVAL_SECONDS = 60
# A 1m bar older than this is not tradable (session closed or data stalled).
MAX_SIGNAL_AGE_SECONDS = 180
# Stale-data guard (SKIP_STALE_DATA in trader.py): during active entry
# windows, a symbol whose latest 1m bar opened more than this many
# seconds ago blocks new entries until fresh bars arrive (stateless
# per-cycle check, so trading resumes automatically). Code constant
# only — deliberately not a settings.json key, so the validated Monday
# configuration stays untouched.
STALE_BAR_MAX_AGE_SECONDS = 90

DISCORD_WEBHOOK = os.getenv("DISCORD_WEBHOOK_URL", "")
DISCORD_WEBHOOK_URL = DISCORD_WEBHOOK
# Optional rich-embed thumbnails for entry alerts (env only; empty =
# omitted cleanly). The trader re-reads the env at send time, so these
# import-time values are only the fallback.
DISCORD_LONG_THUMBNAIL_URL = os.getenv("DISCORD_LONG_THUMBNAIL_URL", "")
DISCORD_SHORT_THUMBNAIL_URL = os.getenv("DISCORD_SHORT_THUMBNAIL_URL", "")

# --- Smart anti-overtrading defaults (settings.json overrides these). ---
# 3 = 1 active trade per index (MES/MNQ/M2K independently); 1 = global lock.
MAX_CONCURRENT_POSITIONS = 3
# Same-direction basket cap: at most this many indices may hold an open
# position in the SAME direction (LONG or SHORT) at once, counting live
# open positions plus higher-ranked candidates selected this scan cycle.
# The default 1 guarantees correlated MES/MNQ/M2K losses can never stack
# up in the same direction at the same time.
MAX_CONCURRENT_SAME_SIDE = 1
COOLDOWN_LOSS_MINUTES = 20
COOLDOWN_WIN_MINUTES = 5
RTH_START_CT = "08:45"
RTH_END_CT = "14:55"

# --- Trend-protection filters (settings.json overrides these). ---
# Opening-session blackout: no new entries in the first 20 minutes of the
# RTH cash session, 08:30-08:50 CT. Indicators/buffers keep updating; only
# order submission is blocked. An empty window in settings.json disables it.
OPEN_BLACKOUT_START_CT = "08:30"
OPEN_BLACKOUT_END_CT = "08:50"
# Cross-symbol 2-strike directional lockout: after this many consecutive
# losing closed trades in one direction (LONG or SHORT, counted across
# MES+MNQ+M2K combined), that direction is locked for the rest of the
# Chicago trading day. A win in that direction resets its counter (but
# never unlocks a direction already locked); all strikes reset each day.
DIRECTION_LOSS_STRIKE_LIMIT = 2
# 5-minute EMA-slope filter: block SHORT when the 5m 20-EMA slope over the
# last 3 completed bars exceeds this multiple of the 5m 14-ATR and price is
# above the EMA20 (LONG mirrors below). Tunable for backtests.
EMA_SLOPE_ATR_MULTIPLIER = 0.20
# Regime gates promoted 2026-12-19 from the offline sweep winner
# (Symmetric 30/70 + Morning+Afternoon + ADX<25, guards on, scaled exits):
# entries only inside SESSION_WINDOWS (CT, inclusive ends; empty list
# falls back to the single RTH_START_CT/RTH_END_CT window) and only when
# the last completed 15m ADX(14) is strictly below ADX15_MAX_THRESHOLD
# (0 disables the chop gate). The code default is 0 (gate off) so
# behavior is unchanged until settings.json opts in (Monday paper test
# carries 25.0 there). ENABLE_EMA_SLOPE_FILTER=False turns the slope
# guard above off entirely; ENABLE_DYNAMIC_TP2=False holds TP2 at its
# static full target instead of tracking the 1m 50-EMA.
ADX15_MAX_THRESHOLD = 0.0
# Minimum-volatility floor: entries only when the last completed 15m
# ATR(14) is at least this percent of its close (SKIP_LOW_ATR_REGIME,
# mirroring the ADX chop gate; missing ATR fails closed). 0.0 disables
# the gate in code; settings.json opts in at 0.15 for the Monday paper
# forward test (365-day diagnostic: dead-tape Q3 trades that never
# reached TP1 were the bleed; the floor cut slice MaxDD by ~60%).
MIN_ATR15_PCT = 0.0
SESSION_WINDOWS = []
ENABLE_EMA_SLOPE_FILTER = True
ENABLE_DYNAMIC_TP2 = True
# 3-index MR confluence gate (backtest --test-confluence Variant B):
# when True, an MR (TTF) entry requires MES+MNQ+M2K all aligned on
# the signal bar; otherwise the setup logs SKIP_3INDEX_CONFLUENCE in
# the scanner and never reaches the trader. Donchian trend entries
# are untouched. Code fallback False; settings.json opts in (true)
# for the Monday paper forward test.
MR_REQUIRE_3INDEX_CONFLUENCE = False
# Strategy mode switch (settings.json overrides; dashboard toggles live):
# "mr_only" = TTF mean reversion only, "trend_only" = T3 Donchian only,
# "both" = shared-capacity MR + T3 portfolio (see strategies/ + trader
# filter_alerts_by_mode). The CODE fallback is mr_only (incumbent live
# behavior); settings.json opts into "both" for Monday's paper test.
STRATEGY_MODE = "mr_only"
# Minimum last-completed 15m ADX(14) for trend (Donchian) entries; the
# backtest tightening grid's sole both-halves passer sat at 30.
TREND_ADX_MIN = 30.0
# Per-symbol overrides (settings.json SYMBOL_OVERRIDES, keyed by CME root
# MES/MNQ/M2K) and the active-symbol gate (ACTIVE_SYMBOLS, roots; empty
# or absent = all three trade). Override fields: STOP_LOSS_PCT /
# TAKE_PROFIT_PCT (MR bracket; TP1 stays at half target), MIN_ATR15_PCT
# (MR vol floor), TREND_ADX_MIN (Donchian gate). Trend legs always keep
# the validated TREND_* bracket; overrides never change it. Code
# defaults here are empty/all so behavior is unchanged until
# settings.json opts in (see the 2026-12-19 promotion in AGENTS.md).
SYMBOL_OVERRIDES = {}
ACTIVE_SYMBOLS = []
SYMBOL_OVERRIDE_FIELDS = (
    "STOP_LOSS_PCT",
    "TAKE_PROFIT_PCT",
    "MIN_ATR15_PCT",
    "TREND_ADX_MIN",
)

# --- Paper trading. Disabled by default. ---
# settings.json is the live switch. This constant is only the default.
ENABLE_AUTO_TRADE = False

MAX_SHARES_PER_TRADE = 3
# Strict all-or-nothing entry size: the TP1 (1) -> TP2 (1) -> Runner (1)
# scaled system only ever runs at exactly 3 contracts. Any other
# order_qty is refused at entry (settings lock + trader guard), never
# silently traded at 1 or 2 contracts.
REQUIRED_ORDER_QTY = 3
MAX_OPEN_POSITIONS_PER_SYMBOL = 1
ORDER_COOLDOWN_SECONDS = 300
STOP_LOSS_DOLLARS = 0.25
TAKE_PROFIT_DOLLARS = 0.50
# Percent-of-price bracket defaults (settings.json overrides these): hard stop
# 0.12%, target 0.24% (TP1 at half target, TP2 at full), runner trailing
# distance 0.12% applied only after BOTH TP1 and TP2 have filled.
STOP_LOSS_PCT = 0.12
TAKE_PROFIT_PCT = 0.24
TRAIL_PCT = 0.12
# Runner step-down: once the runner's unrealized profit exceeds +0.40% from
# entry, its trailing distance tightens from TRAIL_PCT (0.12%) to 0.06%.
RUNNER_TRAIL_TIGHTEN_AT_PCT = 0.40
RUNNER_TRAIL_TIGHTENED_PCT = 0.06
# Entry limit offset is tick-based (2 ticks) so micro-futures orders are marketable.
ENTRY_OFFSET_TICKS = 2
ENTRY_OFFSET_DOLLARS = 0.10
FLATTEN_OFFSET_DOLLARS = 1.00
# Daily-loss kill switch (dollars): halt new entries for the rest of the
# CT day once realized+unrealized daily PnL breaches -$750
# (SKIP_DAILY_LOSS_LIMIT in trader.guardrail_decision). Canonical key is
# MAX_DAILY_LOSS_USD in settings; MAX_DAILY_LOSS is its legacy alias and
# always carries the same value after settings coercion.
MAX_DAILY_LOSS_USD = 750.00
MAX_DAILY_LOSS = 750.00
# Hard account-level risk shield: halt NEW entries once peak-to-valley
# drawdown on IBKR NetLiquidation reaches this percent of the equity
# peak seen since process start (SKIP_ACCOUNT_DRAWDOWN in trader.py).
# Unlike the daily-loss kill switch it never flattens open positions —
# exits keep working. 0 disables the shield (settings.json overrides).
MAX_ACCOUNT_DRAWDOWN_PCT = 15.0
ORDER_REF = "ha-rsi-ttf"
