"""Two-tier master entry for a TTF extreme.

MACD curls, RSI divergences, and 1-minute trendline bounces stay internal.
Score 2 sends one standard alert. Score 3 or 4 sends one high-confluence
alert. This book does not place orders.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from config import SYMBOLS, TIMEFRAMES
from indicators import ema_last
from settings_store import ET, ROOT, read_json, write_json
from signals import ttf_directions

NEUTRAL_LOW = 40
NEUTRAL_HIGH = 60
TIER1 = 2
TIER2 = 3
THRESHOLD = TIER2
# Auto-trade gate: TTF direction must be active and score must reach TIER1.
TRADE_THRESHOLD = TIER1
WINDOW = timedelta(minutes=15)
ENTRY_STATE_PATH = ROOT / "entry_state.json"
STANDARD_LABEL = "0DTE ENTRY: STANDARD CONFLUENCE (2/4)"
HIGH_LABEL = "0DTE READY: HIGH CONFLUENCE ENTRY (3+/4)"
_STATES = ("IDLE", "ARMED", "PARTIAL_FIRED", "FIRED")
_LATCHED = ("ARMED", "PARTIAL_FIRED", "FIRED")
_DIRECTIONS = ("LONG", "SHORT")

# --- Exhausted-candle / extension guard ---
# Block chasing a vertical spike: price more than 0.15% beyond the 9-period
# EMA in the entry direction, or a trigger candle whose range exceeds 2x the
# average bar range while moving in the entry direction.
EMA_PERIOD = 9
EXTENSION_MAX_PCT = 0.15
EXHAUSTED_RANGE_MULTIPLE = 2.0
AVG_RANGE_LOOKBACK = 20


def _finite(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and number not in (float("inf"), float("-inf")) else None


def ema9(closes) -> float | None:
    """9-period EMA of ``closes`` (last value), or None if not enough data."""
    if closes is None:
        return None
    return ema_last(list(closes), EMA_PERIOD)


def extension_reason(
    direction: str | None,
    price,
    ema9_value=None,
    trigger_range=None,
    average_range=None,
    trigger_move=None,
    *,
    max_extension_pct: float = EXTENSION_MAX_PCT,
    range_multiple: float = EXHAUSTED_RANGE_MULTIPLE,
) -> str | None:
    """Why an entry in ``direction`` is exhausted/extended, or None to allow.

    LONG blocks when price is more than ``max_extension_pct`` percent above
    EMA9; SHORT mirrors below EMA9. Independently, a trigger candle ranging
    over ``range_multiple`` times the average bar range blocks only when it
    moved in the entry direction (``trigger_move`` sign; unchecked when
    ``trigger_move`` is None). Missing inputs simply skip that check.
    """
    if direction not in _DIRECTIONS:
        return None
    current = _finite(price)
    ema = _finite(ema9_value)
    if current is not None and ema is not None and ema > 0 and current > 0:
        if direction == "LONG":
            extension_pct = (current / ema - 1.0) * 100.0
            if extension_pct > float(max_extension_pct) + 1e-9:
                return (
                    f"extended {extension_pct:.2f}% above EMA9 "
                    f"(max {float(max_extension_pct):.2f}%)"
                )
        else:
            extension_pct = (1.0 - current / ema) * 100.0
            if extension_pct > float(max_extension_pct) + 1e-9:
                return (
                    f"extended {extension_pct:.2f}% below EMA9 "
                    f"(max {float(max_extension_pct):.2f}%)"
                )
    candle_range = _finite(trigger_range)
    avg_range = _finite(average_range)
    move = _finite(trigger_move)
    if candle_range is not None and avg_range is not None and avg_range > 0:
        if candle_range > float(range_multiple) * avg_range:
            in_entry_direction = (
                move is None
                or (direction == "LONG" and move > 0)
                or (direction == "SHORT" and move < 0)
            )
            if in_entry_direction:
                return (
                    f"exhausted candle range {candle_range:.2f} exceeds "
                    f"{float(range_multiple):.1f}x average range {avg_range:.2f}"
                )
    return None


def extension_blocked(direction=None, price=None, *args, **kwargs) -> bool:
    """Bool form of :func:`extension_reason` (same signature)."""
    return extension_reason(direction, price, *args, **kwargs) is not None


def is_exhausted_candle(direction=None, price=None, *args, **kwargs) -> bool:
    return extension_blocked(direction, price, *args, **kwargs)


exhaustion_reason = extension_reason


def _bar_field(bar, *names):
    if isinstance(bar, dict):
        for name in names:
            if name in bar:
                return bar[name]
        return None
    if isinstance(bar, (tuple, list)):
        # (open, high, low, close) order.
        index = {"open": 0, "high": 1, "low": 2, "close": 3}.get(names[0])
        if index is not None and len(bar) > index:
            return bar[index]
    return None


def guard_inputs_from_bars(bars, closes=None) -> dict:
    """Derive EMA9 / trigger range / average range / trigger move from bars."""
    bar_list = list(bars) if bars is not None else []
    close_list = list(closes) if closes is not None else [
        _bar_field(bar, "close") for bar in bar_list
    ]
    result = {
        "ema9": ema9(close_list) if close_list else None,
        "trigger_range": None,
        "average_range": None,
        "trigger_move": None,
    }
    if not bar_list:
        return result
    trigger = bar_list[-1]
    high = _finite(_bar_field(trigger, "high"))
    low = _finite(_bar_field(trigger, "low"))
    open_price = _finite(_bar_field(trigger, "open"))
    close_price = _finite(_bar_field(trigger, "close"))
    if high is not None and low is not None:
        result["trigger_range"] = high - low
    if close_price is not None and open_price is not None:
        result["trigger_move"] = close_price - open_price
    prior_ranges = []
    for bar in bar_list[:-1]:
        bar_high = _finite(_bar_field(bar, "high"))
        bar_low = _finite(_bar_field(bar, "low"))
        if bar_high is not None and bar_low is not None:
            prior_ranges.append(bar_high - bar_low)
    if not prior_ranges and high is not None and low is not None:
        prior_ranges = [high - low]
    if prior_ranges:
        tail = prior_ranges[-AVG_RANGE_LOOKBACK:]
        result["average_range"] = sum(tail) / len(tail)
    return result


def _blank() -> dict:
    return {
        "state": "IDLE",
        "direction": None,
        "armed_at": None,
        "divergence": False,
        "macd": False,
        "bounce": False,
        "rearm_block": False,
        "blocked_direction": None,
        "extension_blocked": False,
        "extension_reason": None,
    }


def _reset_idle(state: dict, rearm_block: bool = False) -> None:
    state["state"] = "IDLE"
    state["direction"] = None
    state["armed_at"] = None
    state["divergence"] = False
    state["macd"] = False
    state["bounce"] = False
    state["rearm_block"] = rearm_block
    state["blocked_direction"] = None
    state["extension_blocked"] = False
    state["extension_reason"] = None


def score_of(state: dict) -> int:
    return (1 if state.get("divergence") else 0) + (1 if state.get("macd") else 0) + (2 if state.get("bounce") else 0)


def trade_ready(state: dict) -> bool:
    """True only when a TTF direction is latched, score >= 2, and not extended."""
    return (
        state.get("direction") in _DIRECTIONS
        and score_of(state) >= TRADE_THRESHOLD
        and not state.get("extension_blocked")
    )


def _waiting(state: dict, armed: bool) -> str:
    if not state.get("bounce"):
        action = "Waiting for Bounce" if armed else "Watching for Bounce"
    else:
        action = "Waiting for MACD or divergence" if armed else "Watching for MACD or divergence"
    return action


def status_label(state: dict) -> str:
    """Compact card text. The denominator is the maximum score, 4."""
    name = state.get("state") or "IDLE"
    points = score_of(state)
    if name == "FIRED":
        return f"FIRED · Score: {points}/4"
    if name == "PARTIAL_FIRED":
        return f"PARTIAL_FIRED | Score: {points}/4 - {_waiting(state, False)}"
    if name == "ARMED":
        return f"ARMED · Score: {points}/4 - {_waiting(state, True)}"
    return "IDLE"


def _rsi_value(rsi: dict, minutes: int):
    if minutes in rsi:
        return rsi.get(minutes)
    return rsi.get(str(minutes))


def all_neutral(rsi: dict | None) -> bool:
    """True only when 1m, 3m, and 5m RSI are all inside 40 to 60 inclusive."""
    if not isinstance(rsi, dict):
        return False
    for minutes in TIMEFRAMES:
        raw = _rsi_value(rsi, minutes)
        if raw is None:
            return False
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return False
        if value < NEUTRAL_LOW or value > NEUTRAL_HIGH:
            return False
    return True


def ttf_direction(rsi: dict | None, oversold: float, overbought: float) -> str | None:
    """The single TTF side, or None when the three timeframes are not aligned."""
    if not isinstance(rsi, dict):
        return None
    readings = {}
    for minutes in TIMEFRAMES:
        raw = _rsi_value(rsi, minutes)
        if raw is None:
            readings[minutes] = None
            continue
        try:
            readings[minutes] = {"rsi": float(raw)}
        except (TypeError, ValueError):
            readings[minutes] = None
    directions = ttf_directions(readings, oversold, overbought)
    if len(directions) == 1:
        return directions[0]
    return None


def flags_for(
    symbol: str,
    direction: str | None,
    scan_alerts: list[dict],
    macd_alerts: list[dict],
    trend_alerts: list[dict],
) -> tuple[bool, bool, bool]:
    """Category booleans for this symbol and side. Each category is one point source."""
    if direction not in _DIRECTIONS:
        return False, False, False

    def same(alert: dict) -> bool:
        return alert.get("symbol") == symbol and alert.get("direction") == direction

    divergence = any(same(alert) and "DIVERGENCE" in str(alert.get("type") or "") for alert in scan_alerts)
    macd = any(same(alert) for alert in macd_alerts)
    bounce = any(same(alert) for alert in trend_alerts)
    return divergence, macd, bounce


def _as_et(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=ET)
    return moment.astimezone(ET)


def _parse_time(value) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return _as_et(parsed)


def _arm(state: dict, direction: str, now: datetime) -> None:
    state["state"] = "ARMED"
    state["direction"] = direction
    state["armed_at"] = _as_et(now).isoformat()
    state["divergence"] = False
    state["macd"] = False
    state["bounce"] = False
    state["rearm_block"] = False
    state["blocked_direction"] = None
    state["extension_blocked"] = False
    state["extension_reason"] = None


def _apply(state: dict, divergence: bool, macd: bool, bounce: bool) -> None:
    state["divergence"] = bool(state["divergence"] or divergence)
    state["macd"] = bool(state["macd"] or macd)
    state["bounce"] = bool(state["bounce"] or bounce)


def _expired(state: dict, now: datetime) -> bool:
    armed = _parse_time(state.get("armed_at"))
    if armed is None:
        return False
    return _as_et(now) >= armed + WINDOW


def _signal_note(state: dict) -> str:
    parts = []
    if state.get("divergence"):
        parts.append("Divergence")
    if state.get("macd"):
        parts.append("MACD")
    if state.get("bounce"):
        parts.append("Trendline bounce")
    return f"Score {score_of(state)}/4 · " + " · ".join(parts)


def _alert(symbol: str, state: dict, reference_price, bar_time, tier: str) -> dict:
    points = score_of(state)
    direction = state.get("direction")
    price = None
    if reference_price is not None:
        price = round(float(reference_price), 2)
    if tier == "standard":
        state["state"] = "PARTIAL_FIRED"
        label = STANDARD_LABEL
    else:
        state["state"] = "FIRED"
        label = HIGH_LABEL
    return {
        "module": "master_entry",
        "type": f"{symbol} {label}",
        "symbol": symbol,
        "direction": direction,
        "timeframe": "1/3/5",
        "ttf_state": "OVERSOLD" if direction == "LONG" else "OVERBOUGHT",
        "note": _signal_note(state),
        "reference_price": price,
        "bar_time": bar_time,
        "score": points,
        "tier": tier,
    }


def public_view(state: dict) -> dict:
    return {
        "state": state.get("state") or "IDLE",
        "score": score_of(state),
        "threshold": THRESHOLD,
        "trade_threshold": TRADE_THRESHOLD,
        "trade_ready": trade_ready(state),
        "direction": state.get("direction"),
        "label": status_label(state),
        "divergence": bool(state.get("divergence")),
        "macd": bool(state.get("macd")),
        "bounce": bool(state.get("bounce")),
        "extension_blocked": bool(state.get("extension_blocked")),
        "extension_reason": state.get("extension_reason"),
    }


class MasterBook:
    """IDLE, ARMED, PARTIAL_FIRED, and FIRED inside one 15-minute window.

    Score 2 sends the standard alert and leaves the window open. Score 3 or
    more sends the high alert and locks until the window ends or every RSI
    is back in 40–60. A window that ends while that same TTF side is still
    on latches IDLE until the side clears.
    """

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path is not None else ENTRY_STATE_PATH
        self._symbols = {symbol: _blank() for symbol in SYMBOLS}
        self.load()

    def load(self) -> None:
        raw = read_json(self.path) or {}
        saved = raw.get("symbols") if isinstance(raw, dict) else None
        if not isinstance(saved, dict):
            return
        for symbol in SYMBOLS:
            item = saved.get(symbol)
            if not isinstance(item, dict):
                continue
            state = _blank()
            if item.get("state") in _STATES:
                state["state"] = item["state"]
            if item.get("direction") in _DIRECTIONS:
                state["direction"] = item["direction"]
            armed = _parse_time(item.get("armed_at"))
            state["armed_at"] = armed.isoformat() if armed else None
            for key in ("divergence", "macd", "bounce", "rearm_block"):
                state[key] = bool(item.get(key))
            if item.get("blocked_direction") in _DIRECTIONS:
                state["blocked_direction"] = item["blocked_direction"]
            state["extension_blocked"] = bool(item.get("extension_blocked"))
            reason = item.get("extension_reason")
            state["extension_reason"] = reason if isinstance(reason, str) and reason else None
            if state["state"] in _LATCHED and state["direction"] not in _DIRECTIONS:
                _reset_idle(state, False)
            elif state["state"] == "IDLE":
                state["direction"] = None
                state["armed_at"] = None
                state["divergence"] = False
                state["macd"] = False
                state["bounce"] = False
            else:
                state["rearm_block"] = False
                state["blocked_direction"] = None
            self._symbols[symbol] = state

    def save(self) -> None:
        write_json(self.path, {"symbols": {symbol: dict(self._symbols[symbol]) for symbol in SYMBOLS}})

    def view(self, symbol: str) -> dict:
        return public_view(self._symbols.get(symbol) or _blank())

    def step(
        self,
        symbol: str,
        *,
        now: datetime,
        direction: str | None,
        rsi: dict | None,
        divergence: bool = False,
        macd: bool = False,
        bounce: bool = False,
        reference_price=None,
        bar_time=None,
        ema9_value=None,
        ema9: float | None = None,
        trigger_range=None,
        average_range=None,
        avg_range=None,
        trigger_move=None,
        closes=None,
        bars=None,
    ) -> dict | None:
        """Advance one symbol. Return the one tier alert for this step, if any.

        Extension guard: when price is more than 0.15% beyond EMA9 in the
        entry direction, or the trigger candle range exceeds 2x the average
        bar range in that direction, flags still latch but no alert fires
        and ``trade_ready`` stays false until a later step is not extended.
        Inputs may be given directly (``ema9_value``/``ema9``,
        ``trigger_range``, ``average_range``/``avg_range``, ``trigger_move``)
        or derived from ``closes`` (EMA9) and ``bars`` (range inputs).
        """
        if symbol not in SYMBOLS:
            return None
        state = self._symbols[symbol]
        neutral = all_neutral(rsi)

        # Resolve extension-guard inputs (dicts keyed by timeframe unwrap to 1m).
        def _unwrap(value):
            if isinstance(value, dict):
                for key in (1, "1"):
                    if key in value:
                        return value[key]
                return None
            return value

        guard_ema = _finite(_unwrap(ema9_value if ema9_value is not None else ema9))
        guard_trigger_range = _finite(_unwrap(trigger_range))
        guard_avg_range = _finite(_unwrap(average_range if average_range is not None else avg_range))
        guard_trigger_move = _finite(_unwrap(trigger_move))
        if closes is not None and guard_ema is None:
            guard_ema = ema_last([c for c in closes if _finite(c) is not None], EMA_PERIOD)
        if bars is not None:
            derived = guard_inputs_from_bars(bars, closes=closes)
            if guard_ema is None:
                guard_ema = derived["ema9"]
            if guard_trigger_range is None:
                guard_trigger_range = derived["trigger_range"]
            if guard_avg_range is None:
                guard_avg_range = derived["average_range"]
            if guard_trigger_move is None:
                guard_trigger_move = derived["trigger_move"]

        if state["state"] == "FIRED":
            if neutral or _expired(state, now):
                blocked = direction if (not neutral and direction in _DIRECTIONS) else None
                _reset_idle(state, rearm_block=blocked is not None)
                if blocked is not None:
                    state["blocked_direction"] = blocked
            return None

        if state["state"] == "IDLE":
            if state["rearm_block"]:
                blocked = state.get("blocked_direction")
                released = direction is None or (blocked in _DIRECTIONS and direction != blocked)
                if not released:
                    return None
                state["rearm_block"] = False
                state["blocked_direction"] = None
            if direction not in _DIRECTIONS:
                return None
            _arm(state, direction, now)

        if neutral:
            _reset_idle(state, False)
            return None

        if direction in _DIRECTIONS and direction != state.get("direction"):
            _arm(state, direction, now)

        aligned = direction in _DIRECTIONS and direction == state.get("direction")
        if aligned:
            _apply(state, divergence, macd, bounce)
            reason = extension_reason(
                direction,
                reference_price,
                guard_ema,
                guard_trigger_range,
                guard_avg_range,
                guard_trigger_move,
            )
            state["extension_blocked"] = reason is not None
            state["extension_reason"] = reason
            if reason is None:
                points = score_of(state)
                if points >= TIER2:
                    return _alert(symbol, state, reference_price, bar_time, "high")
                if points == TIER1 and state["state"] == "ARMED":
                    return _alert(symbol, state, reference_price, bar_time, "standard")
        else:
            state["extension_blocked"] = False
            state["extension_reason"] = None

        if _expired(state, now):
            blocked = direction if direction in _DIRECTIONS else None
            _reset_idle(state, rearm_block=blocked is not None)
            if blocked is not None:
                state["blocked_direction"] = blocked
        return None


def advance_book(
    book: MasterBook,
    rows: list[dict],
    scan_alerts: list[dict],
    macd_alerts: list[dict],
    trend_alerts: list[dict],
    settings: dict,
    now: datetime,
) -> list[dict]:
    """Step every published row and persist the latch."""
    oversold = float(settings["RSI_OVERSOLD"])
    overbought = float(settings["RSI_OVERBOUGHT"])
    fired: list[dict] = []
    seen: set[str] = set()
    for row in rows:
        symbol = row.get("symbol")
        if symbol not in SYMBOLS or symbol in seen:
            continue
        seen.add(symbol)
        rsi = row.get("rsi") or {}
        direction = ttf_direction(rsi, oversold, overbought)
        divergence, macd, bounce = flags_for(symbol, direction, scan_alerts, macd_alerts, trend_alerts)

        def _row_tf(key):
            value = row.get(key)
            if isinstance(value, dict):
                for tf_key in (1, "1"):
                    if tf_key in value:
                        return value[tf_key]
                return None
            return value

        alert = book.step(
            symbol,
            now=now,
            direction=direction,
            rsi=rsi,
            divergence=divergence,
            macd=macd,
            bounce=bounce,
            reference_price=(row.get("close") or {}).get(1) or (row.get("close") or {}).get("1"),
            bar_time=(row.get("bar") or {}).get(1) or (row.get("bar") or {}).get("1"),
            ema9_value=_row_tf("ema9"),
            trigger_range=_row_tf("trigger_range"),
            average_range=_row_tf("avg_range") if _row_tf("avg_range") is not None else _row_tf("average_range"),
            trigger_move=_row_tf("trigger_move"),
        )
        if alert:
            fired.append(alert)
    book.save()
    return fired


def entry_views(book: MasterBook) -> dict[str, dict]:
    return {symbol: book.view(symbol) for symbol in SYMBOLS}
