# HAL RSI-3000 — Micro Index Futures Mean-Reversion Scanner & Trader

An automated Python scanner, execution engine, web dashboard, and zero-lookahead historical backtester for trading CME Micro E-mini Index Futures (**MES**, **MNQ**, and **M2K**) via Interactive Brokers (**IBKR TWS / IB Gateway**).

---

## Overview

HAL RSI-3000 monitors 24-hour Globex and Regular Trading Hours (RTH) market data to detect short-term statistical overextensions using Wilder's RSI and 1-minute 9-EMA stretch, executing tiered 3-contract mean-reversion brackets protected by multi-layer trend and regime filters.

### Key Features

* **Cross-Index Signal Ranking (`MES` / `MNQ` / `M2K`):** Evaluates all three correlated index futures on each scan cycle, scores candidate setups by normalized RSI extremity and 9-EMA ATR stretch, and executes only the highest-conviction signal (`MAX_CONCURRENT_SAME_SIDE = 1`).
* **Regime & Trend Protection Suite:**
  * **15-Minute ADX Chop Gate (`ADX15 < 25.0`):** Restricts entries to ranging/mean-reverting regimes and automatically sits flat during strong directional trends (`SKIP_ADX_REGIME`).
  * **Liquidity Session Windows (`08:50–11:30 CT` & `13:30–14:45 CT`):** Avoids the first 20 minutes of RTH opening-drive volatility and the low-liquidity midday dead-zone (`SKIP_SESSION_WINDOW`).
  * **Cross-Basket 2-Strike Directional Lockout:** Tracks consecutive closed losses by side (`LONG` vs. `SHORT`) across all three indexes combined (persisted via the trade journal) and disables that direction for the remainder of the session after two consecutive losses (`SKIP_2STRIKE_LOCKOUT`).
  * **Optional 5m EMA Slope Filter:** Configurable higher-timeframe slope guard (`ENABLE_EMA_SLOPE_FILTER`).
* **Tiered 3-Contract Bracket Management:**
  * **Initial Stop Loss:** `0.30%`
  * **TP1 (1 Contract):** `+0.15%`
  * **TP2 (1 Contract):** `+0.30%` (static or optional 1m 50-EMA dynamic tracking)
  * **Runner (1 Contract):** Held with stop moved to breakeven/resized fixed stop (`0.0%` trail default; configurable trailing stop supported)
* **Live Web Dashboard & Discord Reporting:** Real-time browser dashboard on port `8501` displaying front-month subscriptions, active regime badges, open positions, skip diagnostics, and daily PnL, paired with automated Discord trade and end-of-day alerts.
* **Offline Replay Backtester & Parameter Optimizer (`backtest.py`):** Reuses the exact live indicator, signal, and trader modules with zero lookahead bias to run guard ablations, regime sweeps, and exit-structure tests against cached 24-hour IBKR historical bars.

---

## Project Structure

```text
rsi-futures-scanner/
├── main.py                  # Live scanner loop and cross-index signal coordinator
├── web_dashboard.py         # Local web UI & JSON state API (port 8501)
├── config.py                # Default parameters, contract specs, and regime settings
├── settings_store.py        # Persistent runtime configuration loader/saver (settings.json)
├── indicators.py            # Wilder's RSI, 9-EMA stretch, 15m ADX(14), 5m EMA slope, ATR
├── signals.py               # Entry signal generation, scoring, and regime checks
├── trader.py                # IBKR order execution, tiered bracket sizing, and lockout state
├── backtest.py              # Offline 24h replay engine, guard ablation, and grid optimizer
├── tests/                   # Pytest unit & integration test suite (327+ tests)
└── docs/                    # Architecture notes and historical changelog archive
```

---

## Quickstart

### 1. Prerequisites
* Python 3.10+ with virtual environment (`./venv`)
* Interactive Brokers **IB Gateway** or **TWS** running locally (default paper port `4002`, live port `7496`)
* Active CME market data subscriptions for `MES`, `MNQ`, and `M2K`

### 2. Installation
```bash
git clone https://github.com<your-username>/rsi-futures-scanner.git
cd rsi-futures-scanner
python3 -m venv venv
./venv/bin/pip install -r requirements.txt
```

Create your local `settings.json` (git-ignored) or configure credentials/Discord webhook URLs via environment variables before launching.

### 3. Running the Dashboard & Scanner
Start the web dashboard and main scanner loop from the repository root:
```bash
setsid -f ./venv/bin/python web_dashboard.py </dev/null >>/tmp/rsi-dashboard.log 2>&1
setsid -f ./venv/bin/python main.py </dev/null >>/tmp/rsi-scanner.log 2>&1
```

Open **`http://localhost:8501/`** in your browser to monitor live subscriptions, active regime badges (`ADX15 < 25` & session windows), and paper/live positions.

---

## Backtesting & Research (`backtest.py`)

The backtester imports `config.py`, `indicators.py`, `signals.py`, and `trader.py` directly so simulated logic matches live execution without drift.

```bash
# Run full unit test suite (100% offline)
./venv/bin/pytest -q

# Compare Baseline vs. Protected guards on cached 24-hour bars
./venv/bin/python backtest.py --compare-guards --synthetic-days 0

# Run parameter grid-search optimization
./venv/bin/python backtest.py --optimize --synthetic-days 0

# Refresh local 24-hour historical cache from a running IB Gateway session
BACKTEST_ALLOW_NETWORK=1 ./venv/bin/python backtest.py --fetch-ibkr --days 60 --synthetic-days 0
```

---

## Disclaimer

*This software is for educational and personal research purposes only. Futures trading involves substantial risk of loss and is not suitable for all investors. Always validate strategy changes thoroughly in a paper trading environment before risking live capital.*
