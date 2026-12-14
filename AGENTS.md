# Project: HA-RSI Futures Scanner & Paper Trader

## Architecture & Key Files
- `main.py`: Live IBKR scanner loop (Triple-TF 1m/3m/5m RSI, MACD curl, RSI divergence, 1m trendline bounce). Writes state to `runtime_state.json`.
- `trader.py`: Paper-trading execution engine & bracket order/risk guardrails.
- `web_dashboard.py` + `templates/index.html`: FastAPI/Uvicorn dashboard on `http://127.0.0.1:8501` (polls `/api/state` every 3s).
- `config.py` / `settings.json`: Configuration (`IB_DATA_PORT=4002`, `IB_PAPER_PORT=4002`, `IB_DATA_CLIENT_ID=1`, `IB_PAPER_CLIENT_ID=11`).

## Running Locally
- Dashboard: `./venv/bin/python web_dashboard.py`
- Scanner: `./venv/bin/python main.py`

## Rules for AI Agents
- Keep edits minimal and focused; do not alter IBKR port `4002` settings unless requested.
- Before ending a session or after completing a task, update the **Handoff Log** below with: (1) files changed, (2) current status, and (3) exact next step.

## Handoff Log
- **2026-12-14:** Routed `IB_DATA_PORT` and `IB_PAPER_PORT` to `4002` in `config.py` so live data and paper orders share one Paper IB Gateway session. Both scanner and dashboard are live.
- **2026-12-14:** Restyled `templates/index.html` into a dark terminal theme (`#07090e` background, `#0f131c` cards, `#1e2636` borders, white primary text, muted gray labels, glowing green/red/amber badges). Each SPY/QQQ/IWM card now highlights the live CME futures price and bold 1m/3m/5m RSI tiles, and shows a Confluence Matrix with live ✓/○ for Triple-TF RSI (all of 1m/3m/5m at or beyond the saved RSI thresholds), MACD Curl (`entry.macd`), RSI Divergence (`entry.divergence`), and Trend Bounce (`entry.bounce`), plus `entry.score / entry.threshold`. All calibration inputs, Save, Emergency Flatten, SVG trendline charts, paper log, and alerts are unchanged and verified against `runtime_state.json` (dashboard served on port 8501; 81 unit tests pass).
- **Next Tasks:** (1) Review and tune paper-trade entry/exit rules in `trader.py`; (2) Optionally eyeball the dashboard in a browser at `http://127.0.0.1:8501`.
