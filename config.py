"""Scanner and paper-trading settings.

Market data comes from the local IBKR Gateway on port 4001.
Order routing is a separate, opt-in connection to the paper gateway on
port 4002. Auto-trading stays off until ENABLE_AUTO_TRADE is changed.
"""

import os

from dotenv import load_dotenv

load_dotenv()

IB_HOST = os.getenv("IB_HOST", "127.0.0.1")
IB_DATA_PORT = int(os.getenv("IB_DATA_PORT", "4001"))
IB_DATA_CLIENT_ID = int(os.getenv("IB_DATA_CLIENT_ID", "1"))

IB_PAPER_PORT = int(os.getenv("IB_PAPER_PORT", "4002"))
IB_PAPER_CLIENT_ID = int(os.getenv("IB_PAPER_CLIENT_ID", "11"))

# Orders are refused on port 4001 and on any account that is not a paper DU* id.
ALLOW_LIVE_ORDERS = False

# Alerts and the dashboard show the equity name. The bars are the CME future.
# CME non-professional level 1 (top of book) is the market-data subscription.
SYMBOLS = {
    "SPY": "ES",
    "QQQ": "NQ",
    "IWM": "M2K",
}
TRADE_SYMBOLS = ["SPY", "QQQ", "IWM"]
TIMEFRAMES = [1, 3, 5]
CME_EXCHANGE = "CME"
FUTURE_TICK = {"ES": 0.25, "NQ": 0.25, "M2K": 0.10}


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

DISCORD_WEBHOOK = os.getenv("DISCORD_WEBHOOK_URL", "")

# --- Paper trading. Disabled by default. ---
# settings.json is the live switch. This constant is only the default.
ENABLE_AUTO_TRADE = False

MAX_SHARES_PER_TRADE = 10
MAX_OPEN_POSITIONS_PER_SYMBOL = 1
ORDER_COOLDOWN_SECONDS = 300
STOP_LOSS_DOLLARS = 0.50
TAKE_PROFIT_DOLLARS = 1.00
ENTRY_OFFSET_DOLLARS = 0.10
FLATTEN_OFFSET_DOLLARS = 1.00
MAX_DAILY_LOSS = 500.00
ORDER_REF = "ha-rsi-ttf"
