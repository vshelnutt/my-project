"""Lightweight HA-RSI dashboard.

Serves templates/index.html and JSON files the scanner already writes.
This process does not import the broker client and does not open a socket
to IBKR Gateway.

    ./venv/bin/python web_dashboard.py
"""

from __future__ import annotations

from pathlib import Path

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from jinja2 import Environment, FileSystemLoader, select_autoescape

from config import IB_PAPER_PORT, SYMBOLS
from settings_store import empty_state, load_settings, read_state, request_flatten, save_settings

ROOT = Path(__file__).resolve().parent
TEMPLATES = ROOT / "templates"

_env = Environment(
    loader=FileSystemLoader(TEMPLATES),
    autoescape=select_autoescape(["html", "xml"]),
)

app = FastAPI(title="HA-RSI", docs_url=None, redoc_url=None, openapi_url=None)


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
    return state


@app.get("/api/state")
def api_state() -> dict:
    state = read_state()
    if not state:
        state = empty_state()
    settings = load_settings()
    state["settings"] = settings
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
