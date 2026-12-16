"""Lightweight HAL RSI-3000 dashboard.

Serves templates/index.html and JSON files the scanner already writes.
This process does not import the broker client and does not open a socket
to IBKR Gateway.

    ./venv/bin/python web_dashboard.py
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from jinja2 import Environment, FileSystemLoader, select_autoescape

import eod_chart
from config import IB_PAPER_PORT, SYMBOLS
from settings_store import ET, empty_state, load_settings, read_state, request_flatten, save_settings

ROOT = Path(__file__).resolve().parent
TEMPLATES = ROOT / "templates"
REPORTS_DIR = ROOT / "reports"
_EOD_FILE_RE = re.compile(r"^eod_\d{4}-\d{2}-\d{2}\.png$")

_env = Environment(
    loader=FileSystemLoader(TEMPLATES),
    autoescape=select_autoescape(["html", "xml"]),
)

app = FastAPI(title="HAL RSI-3000", docs_url=None, redoc_url=None, openapi_url=None)


def tiered_bracket_description(order_qty) -> str:
    """Strict 3-leg exit label, mirroring trader.split_take_profit_quantities."""
    try:
        qty = int(order_qty)
    except (TypeError, ValueError):
        qty = 3
    if qty >= 3:
        return f"TP1 (1) -> TP2 (1) -> Runner Trail ({qty - 2})"
    if qty == 2:
        return "TP1 (1) -> TP2 (1) -> Runner Trail (0)"
    if qty == 1:
        return "TP1 (1) -> Runner Trail (0)"
    return "TP1 (1) -> TP2 (1) -> Runner Trail (1)"


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return _env.get_template("index.html").render()


def _visible_state(state: dict) -> dict:
    """Keep the dashboard on the three equity labels. Older state files are trimmed here."""
    symbols = state.get("symbols")
    if isinstance(symbols, dict):
        state["symbols"] = {name: row for name, row in symbols.items() if name in SYMBOLS}
    for key in ("recent_alerts", "active_alerts"):
        rows = state.get(key)
        if isinstance(rows, list):
            state[key] = [row for row in rows if isinstance(row, dict) and row.get("symbol") in SYMBOLS]
    paper = state.get("paper")
    if isinstance(paper, dict) and isinstance(paper.get("positions"), list):
        paper["positions"] = [
            row for row in paper["positions"] if isinstance(row, dict) and row.get("symbol") in SYMBOLS
        ]
    if isinstance(paper, dict) and isinstance(paper.get("fills"), list):
        # Defense in depth: collapse consecutive repeats (the per-cycle
        # "trading halted" notice) so fills stay visible in the log.
        collapsed: list[dict] = []
        for row in paper["fills"]:
            if collapsed and collapsed[-1].get("text") == row.get("text"):
                continue
            collapsed.append(row)
        paper["fills"] = collapsed
    return state


def _eod_status() -> dict:
    today = datetime.now(ET).date().isoformat()
    last_sent = eod_chart.get_last_sent_date()
    chart = REPORTS_DIR / f"eod_{today}.png"
    return {
        "date": today,
        "last_sent_date": last_sent,
        "due": eod_chart.eod_due(last_sent=last_sent),
        "chart_exists": chart.is_file(),
        "chart_url": f"/reports/eod_{today}.png" if chart.is_file() else None,
        "discord_configured": bool(eod_chart.resolve_discord_webhook(load_settings())),
        "post_time_et": "16:05",
        "post_time_ct": "15:05",
    }


@app.get("/api/state")
def api_state() -> dict:
    state = read_state()
    if not state:
        state = empty_state()
    settings = load_settings()
    # The webhook field stays blank when the .env value is in effect, so an
    # unrelated save never copies the .env secret into settings.json. Typing
    # a URL there overrides .env (settings win in resolve_discord_webhook).
    state["settings"] = settings
    state["bracket_description"] = tiered_bracket_description(
        settings.get("MAX_SHARES_PER_TRADE", settings.get("order_qty", 3))
    )
    state["eod"] = _eod_status()
    state["auto_trade"] = bool(settings["ENABLE_AUTO_TRADE"])
    state["paper_port"] = state.get("paper_port") or IB_PAPER_PORT
    return _visible_state(state)


@app.get("/api/settings")
def api_settings() -> dict:
    return load_settings()


@app.post("/api/settings")
def api_save_settings(payload: dict = Body(...)) -> dict:
    try:
        return save_settings(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/eod/status")
def api_eod_status() -> dict:
    return _eod_status()


@app.post("/api/eod/generate-send")
@app.post("/api/eod")
def api_eod_generate_send(payload: dict = Body(default=None)) -> dict:
    """Generate today's EOD chart now and post it to Discord (manual button).

    Bars come from the scanner-written cache (or yfinance) so this web
    process still never opens an IBKR socket. A successful manual post
    marks the date sent, so the 16:05 ET automatic post will not repeat it.
    """
    date_text = None
    if isinstance(payload, dict):
        date_text = payload.get("date") or None
    try:
        result = eod_chart.generate_and_post(
            date=date_text,
            settings=load_settings(),
            force=True,
            bars_source="dashboard",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # keep the dashboard message readable
        raise HTTPException(status_code=500, detail=f"EOD generation failed: {exc}") from exc
    result["ok"] = bool(result.get("generated"))
    result["chart_url"] = result.get("chart_url") or (
        f"/reports/eod_{result.get('date')}.png" if result.get("date") else None
    )
    return result


generate_todays_eod = api_eod_generate_send


@app.get("/reports/{filename}")
def api_report(filename: str):
    if not _EOD_FILE_RE.match(filename):
        raise HTTPException(status_code=404, detail="report not found")
    target = (REPORTS_DIR / filename).resolve()
    if target.parent != REPORTS_DIR.resolve() or not target.is_file():
        raise HTTPException(status_code=404, detail="report not found")
    return FileResponse(target, media_type="image/png")


@app.post("/api/flatten")
def api_flatten() -> dict:
    request_flatten()
    return {
        "ok": True,
        "message": f"Flatten queued. The scanner sends it on the paper gateway ({IB_PAPER_PORT}).",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8501, log_level="info", access_log=False)
