"""Console notifications for unexecuted scanner alerts.

Scanner alerts (RSI extremes, MACD curls, trendline bounces, Donchian
candidates) are printed to the local log / dashboard only and are
deliberately NEVER posted to Discord: Discord receives only actual
trade lifecycle events from ``trader.py`` (filled entries, TP/SL/runner
exits, critical safety halts) plus the end-of-day summary from
``eod_chart.py``.

The same signal is sent once per episode. It is sent again only after it
clears and then returns, so a one-minute scan loop does not republish it.
"""

from config import SYMBOLS
from signals import format_bar_time


def _futures_tag(alert: dict) -> str:
    root = SYMBOLS.get(alert.get("symbol") or "")
    return f" CME {root}" if root else ""


def format_alert(alert: dict) -> str:
    parts = []
    for label, key in (("SPY", "spy_rsi"), ("QQQ", "qqq_rsi"), ("IWM", "iwm_rsi")):
        value = alert.get(key)
        if value is not None:
            parts.append(f"{label} RSI {value}")
    bar = format_bar_time(alert.get("bar_time")) if alert.get("bar_time") is not None else None
    lines = [f"**{alert['type']}** ({alert['timeframe']})"]
    if alert.get("note"):
        lines.append(alert["note"])
    if parts:
        lines.append(" | ".join(parts))
    if alert.get("reference_price") is not None:
        price = f"Ref {alert['reference_price']}{_futures_tag(alert)}"
        lines.append(price if bar is None else f"{price} @ {bar}")
    return "\n".join(lines)


def format_macd_alert(alert: dict) -> str:
    """Console body for a MACD curl. Separate from the RSI alert layout."""
    timeframe = alert.get("timeframe")
    label = f"{timeframe}m" if isinstance(timeframe, int) else str(timeframe)
    bar = format_bar_time(alert.get("bar_time")) if alert.get("bar_time") is not None else "—"
    lines = [
        f"**{alert['symbol']} MACD CURL** ({label})",
        f"TTF {alert.get('ttf_state')}",
        (
            f"MACD {alert['macd']:.4f} | Signal {alert['signal']:.4f} | "
            f"Histogram {alert['histogram']:.4f}"
        ),
        bar,
    ]
    if alert.get("reference_price") is not None:
        lines.append(f"Ref {alert['reference_price']}{_futures_tag(alert)}")
    elif _futures_tag(alert):
        lines.append(_futures_tag(alert).strip())
    return "\n".join(lines)


def format_trendline_alert(alert: dict) -> str:
    """Console body for a 1-minute trendline bounce."""
    timeframe = alert.get("timeframe")
    label = f"{timeframe}m" if isinstance(timeframe, int) else str(timeframe)
    bar = format_bar_time(alert.get("bar_time")) if alert.get("bar_time") is not None else "—"
    side = "Low" if alert.get("direction") == "LONG" else "High"
    lines = [
        f"**{alert['symbol']} TTF 1m TRENDLINE BOUNCE** ({label})",
        f"TTF {alert.get('ttf_state')}",
        f"Trendline {alert['trendline']:.2f} | {side} {alert['extreme']:.2f} | ATR {alert['atr']:.2f}",
    ]
    if alert.get("reference_price") is not None:
        lines.append(f"Ref {alert['reference_price']}{_futures_tag(alert)} @ {bar}")
    else:
        lines.append(bar)
    return "\n".join(lines)


def format_master_alert(alert: dict) -> str:
    """Console body for a standard or high-confluence master entry."""
    bar = format_bar_time(alert.get("bar_time")) if alert.get("bar_time") is not None else "—"
    title = alert.get("type") or f"{alert['symbol']} 0DTE READY: HIGH CONFLUENCE ENTRY (3+/4)"
    lines = [
        f"**{title}**",
        f"TTF {alert.get('ttf_state')}",
    ]
    if alert.get("note"):
        lines.append(alert["note"])
    if alert.get("reference_price") is not None:
        lines.append(f"Ref {alert['reference_price']}{_futures_tag(alert)} @ {bar}")
    else:
        lines.append(bar)
    return "\n".join(lines)


def send_alert(alert: dict):
    """Print one unexecuted scanner alert to the console/log only.

    No Discord webhook call: unexecuted candidates, filtered symbols,
    and blocked signals stay in the local log and web dashboard.
    Discord is reserved for filled trade lifecycle events (trader.py)
    and the EOD summary (eod_chart.py).
    """
    module = alert.get("module")
    if module == "master_entry":
        message = format_master_alert(alert)
    elif module == "macd_curl":
        message = format_macd_alert(alert)
    elif module == "trendline_bounce":
        message = format_trendline_alert(alert)
    else:
        message = format_alert(alert)
    print(message, flush=True)


def _alert_key(alert: dict) -> tuple:
    return (alert.get("type"), alert.get("timeframe"))


class AlertRouter:
    """Publish a signal on entry and stay quiet while it remains true."""

    def __init__(self):
        self._open: set[tuple] = set()

    def dispatch(self, alerts: list[dict]) -> list[dict]:
        current = {_alert_key(alert) for alert in alerts}
        fresh = [alert for alert in alerts if _alert_key(alert) not in self._open]
        self._open = current
        for alert in fresh:
            send_alert(alert)
        return fresh
