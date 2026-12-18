"""CME index-futures bars for the equity names shown in the scanner.

SPY, QQQ, and IWM are labels. Data and paper orders both pin the same
explicit front-month MES, MNQ, and M2K contract resolved by
``resolve_front_contract`` on CME, so bars and orders cannot drift onto
different expiries (for example Dec Z6 for data and Mar H7 for orders).
Subscriptions use keepUpToDate so the scan loop does not re-request
history on every tick. The historical farm reset around
8:30–9:30 PM ET is a pause, not a crash loop.
"""

from __future__ import annotations

import logging
import re
import time
from datetime import date as date_cls
from datetime import datetime, time as dt_time
from zoneinfo import ZoneInfo

import pandas as pd
from ib_insync import ContFuture, Future, IB, util

from config import (
    BAR_DURATION_CANDIDATES,
    BAR_SIZE,
    CME_EXCHANGE,
    HISTORICAL_TIMEOUT,
    HMDS_RESET_END,
    HMDS_RESET_START,
    IB_DATA_CLIENT_ID,
    IB_DATA_PORT,
    IB_HOST,
    PACING_BACKOFF_SECONDS,
    REQUEST_GAP_SECONDS,
    ROLLOVER_DAYS_BEFORE_EXPIRY,
    SYMBOLS,
    UNSUBSCRIBED_RETRY_SECONDS,
)
from ib_loop import ensure_event_loop

log = logging.getLogger("scanner.data")

ET = ZoneInfo("America/New_York")

# Farm and socket failures that invalidate keepUpToDate subscriptions.
# 1102 means connectivity is back and the data was kept, so it is not listed.
_DROP_SUB_CODES = {1100, 1101, 2103, 2105, 2107, 2110}
_TERMINAL_OK_CODES = {2104, 2106, 2158}

_ib: IB | None = None
_subscriptions: dict[tuple[str, int, str], object] = {}
# Newest bar timestamp (ns) and the monotonic time it was first seen.
# A feed is stale when this timestamp stops advancing, not when it lags the clock.
_sub_progress: dict[tuple[str, int, str], tuple[int, float]] = {}
# reqIds this process cancelled. The matching 162 is IBKR's confirmation.
_self_cancelled: dict[int, float] = {}
_contracts: dict[tuple[str, str], object] = {}
_block_until: dict[tuple[str, int, str], float] = {}
_merged_cache: dict[tuple[str, int], pd.DataFrame] = {}
_fetch_meta: dict[tuple[str, int], dict] = {}
_next_request_at = 0.0
_pacing_until = 0.0
_needs_reconnect = False
_handlers_installed = False
_closing = False


def in_hmds_reset_window(now: datetime | None = None) -> bool:
    """True during the nightly IBKR historical-data reset (default 20:30–21:30 ET)."""
    current = now or datetime.now(ET)
    if current.tzinfo is None:
        current = current.replace(tzinfo=ET)
    else:
        current = current.astimezone(ET)
    start = dt_time(*HMDS_RESET_START)
    end = dt_time(*HMDS_RESET_END)
    return start <= current.time() < end


def market_is_open(now: datetime | None = None) -> bool:
    """CME equity-index session: Sunday 18:00 ET through Friday 17:00 ET.

    The daily halt is 17:00–18:00 ET. Saturday, and Sunday before 18:00, are closed.
    """
    current = now or datetime.now(ET)
    if current.tzinfo is None:
        current = current.replace(tzinfo=ET)
    else:
        current = current.astimezone(ET)
    weekday = current.weekday()
    minutes = current.hour * 60 + current.minute
    if weekday == 5:
        return False
    if weekday == 6:
        return minutes >= 18 * 60
    if weekday == 4:
        return minutes < 17 * 60
    if 17 * 60 <= minutes < 18 * 60:
        return False
    return True


def drop_placeholder_bars(df: pd.DataFrame | None) -> pd.DataFrame | None:
    """Drop minutes IB synthesizes when nobody traded.

    Those rows have volume 0 and barCount 0, and they repeat the previous
    close. TradingView does not draw a candle for them. Leaving them in the
    series freezes Wilder RSI when a minute has no trades.
    """
    if df is None or df.empty:
        return df
    volume = df["volume"] if "volume" in df.columns else 0
    bar_count = df["barCount"] if "barCount" in df.columns else 0
    volume = pd.Series(volume, index=df.index).fillna(0)
    bar_count = pd.Series(bar_count, index=df.index).fillna(0)
    keep = (volume > 0) | (bar_count > 0)
    return df.loc[keep].reset_index(drop=True)


def resample_ohlc(df: pd.DataFrame, minutes: int) -> pd.DataFrame | None:
    """Clock-aligned OHLC buckets. A 3-minute bar opens when minute % 3 == 0."""
    if df is None or df.empty:
        return None
    if minutes == 1:
        return df.reset_index(drop=True)
    frame = df.copy()
    frame["date"] = pd.to_datetime(frame["date"], utc=True)
    frame = frame.set_index("date").sort_index()
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "volume" in frame.columns:
        agg["volume"] = "sum"
    if "barCount" in frame.columns:
        agg["barCount"] = "sum"
    grouped = (
        frame.resample(f"{minutes}min", label="left", closed="left")
        .agg(agg)
        .dropna(subset=["open"])
        .reset_index()
    )
    if grouped.empty:
        return None
    return grouped


def fetch_summary() -> dict[tuple[str, int], dict]:
    return dict(_fetch_meta)


def _today_key(today=None) -> str:
    if today is None:
        return datetime.now(ET).strftime("%Y%m%d")
    if isinstance(today, datetime):
        return today.strftime("%Y%m%d")
    text = str(today).replace("-", "")
    return text[:8]


def _expiry_key(value) -> str:
    """Sortable YYYYMMDD key for a YYYYMMDD, YYYYMM, or YYYY expiry."""
    text = "".join(ch for ch in str(value or "") if ch.isdigit())
    if len(text) >= 8:
        return text[:8]
    if len(text) == 6:
        return text + "01"
    if len(text) == 4:
        return text + "0101"
    return text


def _today_date(today=None) -> date_cls:
    key = _today_key(today)
    return date_cls(int(key[:4]), int(key[4:6]), int(key[6:8]))


def _third_friday(year: int, month: int) -> date_cls:
    """Third Friday of the month: CME quarterly equity-index expiry day."""
    first = date_cls(year, month, 1)
    offset = (4 - first.weekday()) % 7  # days until the first Friday
    return date_cls(year, month, 1 + offset + 14)


def _expiry_date(value) -> date_cls | None:
    """Last-trade date for a YYYYMMDD / YYYYMM / YYYY expiry, or None.

    Month-only expiries (``202612``) resolve to that month's third Friday,
    the CME quarterly expiry convention (Dec 2026 -> Fri 2026-12-18).
    """
    text = "".join(ch for ch in str(value or "") if ch.isdigit())
    try:
        if len(text) >= 8:
            return date_cls(int(text[:4]), int(text[4:6]), int(text[6:8]))
        if len(text) == 6:
            return _third_friday(int(text[:4]), int(text[4:6]))
        if len(text) == 4:
            return _third_friday(int(text[:4]), 1)
    except ValueError:
        return None
    return None


def _expiry_is_eligible(value, today=None, rollover_days: int | None = None) -> bool:
    """True when a contract may still be traded under the rollover buffer.

    With the default buffer (``ROLLOVER_DAYS_BEFORE_EXPIRY`` = 4) a contract
    is skipped once its expiry is 4 or fewer days away, so data and orders
    roll to the next quarter at least 4 days before expiration. A buffer of
    0 keeps the legacy rule (any expiry today or later is tradable).
    """
    expiry = _expiry_date(value)
    if expiry is None:
        return False
    buffer = ROLLOVER_DAYS_BEFORE_EXPIRY if rollover_days is None else int(rollover_days)
    days_left = (expiry - _today_date(today)).days
    return days_left > buffer if buffer > 0 else days_left >= 0


def _expiry_is_live(value, today=None, rollover_days: int | None = None) -> bool:
    return _expiry_is_eligible(value, today, rollover_days)


def contract_expiry(contract) -> str:
    if contract is None:
        return ""
    return str(getattr(contract, "lastTradeDateOrContractMonth", "") or "")


def contract_label(contract) -> str:
    """Exact tradable label, preferring ``localSymbol`` (e.g. MNQZ6)."""
    if contract is None:
        return "?"
    local = str(getattr(contract, "localSymbol", "") or "").strip()
    if local:
        return local
    symbol = str(getattr(contract, "symbol", "") or "").strip()
    expiry = contract_expiry(contract)
    if symbol and expiry:
        return f"{symbol}({expiry})"
    return symbol or "?"


local_symbol_label = contract_label


def _detail_contract(item):
    return getattr(item, "contract", item)


def pick_front_contract_from_details(details, today=None, rollover_days: int | None = None):
    """Nearest eligible expiry from contract details, or None.

    ``details`` items may be ContractDetails or bare contracts. Expiry may
    be YYYYMMDD or YYYYMM. Contracts inside the rollover buffer
    (``ROLLOVER_DAYS_BEFORE_EXPIRY`` days before expiry by default) are
    skipped, so Dec (Z6, expiring Fri 2026-12-18) yields to Mar (H7) from
    Dec 14 onward. Ties keep the earliest expiry, then label order.
    """
    live = []
    for item in details or []:
        contract = _detail_contract(item)
        if contract is None:
            continue
        expiry = contract_expiry(contract)
        if expiry and _expiry_is_eligible(expiry, today, rollover_days):
            live.append(contract)
    if not live:
        return None
    live.sort(
        key=lambda contract: (
            _expiry_date(contract_expiry(contract)) or date_cls.max,
            contract_label(contract),
        )
    )
    return live[0]


pick_front_contract = pick_front_contract_from_details


def _contract_is_expired(contract, today=None, rollover_days: int | None = None) -> bool:
    """True when a cached contract must be re-resolved: expired, or inside
    the rollover buffer (front month expiring within the buffer window)."""
    expiry = contract_expiry(contract)
    return bool(expiry) and not _expiry_is_eligible(expiry, today, rollover_days)


_contract_needs_rollover = _contract_is_expired


def resolve_front_contract(
    ib, root: str, exchange: str = CME_EXCHANGE, rollover_days: int | None = None
):
    """Pin the active liquid front month for ``root`` on ``exchange``.

    This is the single resolver used for both market data and order
    routing. It picks the nearest expiry outside the rollover buffer
    (``ROLLOVER_DAYS_BEFORE_EXPIRY`` days by default) from contract
    details, qualifies it (filling ``localSymbol`` such as MNQZ6), and
    logs the exact contract. A continuous future is only a fallback when
    details come back empty, so a failure stays visible instead of silent.
    """
    details = None
    try:
        details = ib.reqContractDetails(Future(root, exchange=exchange, currency="USD"))
    except Exception:
        log.warning("Contract details failed for %s on %s", root, exchange, exc_info=True)
    candidate = pick_front_contract_from_details(details, rollover_days=rollover_days)
    if candidate is not None:
        try:
            qualified = ib.qualifyContracts(candidate)
            if qualified:
                candidate = qualified[0]
        except Exception:
            log.warning(
                "Qualify failed for front contract %s; using unqualified %s",
                root,
                contract_label(candidate),
                exc_info=True,
            )
        buffer = ROLLOVER_DAYS_BEFORE_EXPIRY if rollover_days is None else int(rollover_days)
        log.info(
            "Resolved front contract %s %s localSymbol=%s expiry=%s rollover_days=%s",
            root,
            exchange,
            contract_label(candidate),
            contract_expiry(candidate),
            buffer,
        )
        return candidate
    try:
        contract = ContFuture(root, exchange, "USD")
        qualified = ib.qualifyContracts(contract)
        if qualified:
            log.warning(
                "Front contract details empty for %s; ContFuture fallback localSymbol=%s expiry=%s",
                root,
                contract_label(contract),
                contract_expiry(contract),
            )
            return contract
    except Exception:
        log.warning("ContFuture fallback failed for %s on %s", root, exchange, exc_info=True)
    log.warning("No front contract resolved for %s on %s", root, exchange)
    return None


front_contract_for_root = resolve_front_contract

# CME futures month codes: F Jan, G Feb, H Mar, J Apr, K May, M Jun,
# N Jul, Q Aug, U Sep, V Oct, X Nov, Z Dec.
_MONTH_CODES = {
    "F": 1, "G": 2, "H": 3, "J": 4, "K": 5, "M": 6,
    "N": 7, "Q": 8, "U": 9, "V": 10, "X": 11, "Z": 12,
}


def contract_for_local_symbol(ib, root: str, local_symbol: str, exchange: str = CME_EXCHANGE):
    """Resolve one exact contract (e.g. ``MESZ6``) for ``root``, or None.

    Used by the EOD report so historical bars are fetched for the exact
    contract the fills executed on (journal/``reqExecutions``
    ``localSymbol``), never for whatever the front-month resolver picks
    today (after a rollover that would be the next quarter, e.g. MESH7
    bars under MESZ6 markers). Matches contract details by
    ``localSymbol`` first, then falls back to building the future from
    the month code/year digit in the symbol (``Z6`` -> Dec 2026).
    """
    wanted = str(local_symbol or "").strip().upper()
    if not wanted or not root:
        return None
    try:
        details = ib.reqContractDetails(Future(root, exchange=exchange, currency="USD"))
    except Exception:
        log.warning("Contract details failed for %s (%s)", root, wanted, exc_info=True)
        details = None
    for item in details or []:
        contract = _detail_contract(item)
        if contract is not None and contract_label(contract).upper() == wanted:
            try:
                qualified = ib.qualifyContracts(contract)
                if qualified:
                    contract = qualified[0]
            except Exception:
                log.warning(
                    "Qualify failed for pinned contract %s; using unqualified %s",
                    wanted,
                    contract_label(contract),
                    exc_info=True,
                )
            log.info(
                "Pinned exact contract %s %s localSymbol=%s expiry=%s",
                root,
                exchange,
                contract_label(contract),
                contract_expiry(contract),
            )
            return contract
    suffix = wanted[len(root):] if wanted.startswith(root.upper()) else wanted[-2:]
    match = re.fullmatch(r"([FGHJKMNQUVXZ])(\d)", suffix)
    if match:
        month = _MONTH_CODES[match.group(1)]
        digit = int(match.group(2))
        today = _today_date()
        for year in range(today.year - 1, today.year + 3):
            if year % 10 != digit:
                continue
            candidate = Future(
                root,
                lastTradeDateOrContractMonth=f"{year}{month:02d}",
                exchange=exchange,
                currency="USD",
            )
            try:
                qualified = ib.qualifyContracts(candidate)
            except Exception:
                log.warning("Qualify failed for pinned contract %s", wanted, exc_info=True)
                continue
            if qualified and contract_label(candidate).upper() == wanted:
                log.info(
                    "Pinned exact contract %s %s localSymbol=%s expiry=%s",
                    root,
                    exchange,
                    contract_label(candidate),
                    contract_expiry(candidate),
                )
                return candidate
    log.warning("No exact contract %s resolved for %s on %s", wanted, root, exchange)
    return None


def get_ib() -> IB:
    global _ib, _handlers_installed
    ensure_event_loop()
    if _ib is None:
        _ib = IB()
        _ib.RequestTimeout = HISTORICAL_TIMEOUT
    if not _handlers_installed:
        _ib.errorEvent += _on_error
        _ib.disconnectedEvent += _on_disconnect
        _handlers_installed = True
    return _ib


def _mark_self_cancelled(req_id) -> None:
    try:
        key = int(req_id)
    except (TypeError, ValueError):
        return
    now = time.monotonic()
    expired = [rid for rid, seen_at in _self_cancelled.items() if now - seen_at > 30]
    for rid in expired:
        _self_cancelled.pop(rid, None)
    _self_cancelled[key] = now


def _was_self_cancelled(req_id) -> bool:
    try:
        key = int(req_id)
    except (TypeError, ValueError):
        return False
    seen_at = _self_cancelled.pop(key, None)
    return seen_at is not None and time.monotonic() - seen_at < 30


def _forget_req(req_id) -> None:
    """Drop a subscription IBKR already cancelled. Do not cancel it again."""
    try:
        wanted = int(req_id)
    except (TypeError, ValueError):
        return
    for key, bars in list(_subscriptions.items()):
        if getattr(bars, "reqId", None) == wanted:
            _subscriptions.pop(key, None)
            _sub_progress.pop(key, None)
            log.info(
                "Dropped %s %sm %s after IBKR cancelled the historical query",
                key[0],
                key[1],
                key[2],
            )
            return


def _on_error(req_id, error_code, error_string, contract):
    global _pacing_until, _needs_reconnect
    message = error_string or ""
    if error_code in _TERMINAL_OK_CODES:
        return
    if error_code == 1102:
        log.info("IBKR connectivity restored; historical subscriptions kept")
        _needs_reconnect = False
        return
    if error_code == 162 and "pacing" in message.lower():
        _pacing_until = time.monotonic() + PACING_BACKOFF_SECONDS
        log.warning("IBKR pacing violation (162); pausing %.0fs", PACING_BACKOFF_SECONDS)
        return
    if error_code == 162 and "cancel" in message.lower():
        # Cancelling a keepUpToDate subscription always produces this 162.
        # It is the acknowledgement of the cancel, not a failed query.
        if _was_self_cancelled(req_id):
            log.debug("IBKR confirmed cancel of historical query %s", req_id)
            return
        log.info("IBKR cancelled historical query %s: %s", req_id, message)
        _forget_req(req_id)
        return
    if error_code in _DROP_SUB_CODES:
        log.warning("IBKR data connection event %s: %s", error_code, message)
        _needs_reconnect = error_code in {1100, 2110}
        _clear_subscriptions(cancel=True)
        return
    if error_code == 162:
        log.info("IBKR historical notice 162: %s", message)


def _on_disconnect():
    global _needs_reconnect
    _clear_subscriptions(cancel=False)
    if _closing:
        return
    log.warning("IBKR market-data connection dropped")
    _needs_reconnect = True


def _pace():
    global _next_request_at
    ib = get_ib()
    now = time.monotonic()
    wait_for = max(_pacing_until, _next_request_at) - now
    if wait_for > 0:
        if ib.isConnected():
            ib.sleep(wait_for)
        else:
            time.sleep(wait_for)
    _next_request_at = time.monotonic() + REQUEST_GAP_SECONDS


def _ensure_connected() -> bool:
    global _needs_reconnect
    ib = get_ib()
    if ib.isConnected() and not _needs_reconnect:
        return True
    if ib.isConnected():
        _clear_subscriptions(cancel=True)
        try:
            ib.disconnect()
        except Exception:
            log.warning("Disconnect before reconnect failed", exc_info=True)
    _clear_subscriptions(cancel=False)
    _needs_reconnect = False

    candidate_ids = [IB_DATA_CLIENT_ID] + [
        client_id for client_id in range(1, 8) if client_id != IB_DATA_CLIENT_ID
    ]
    last_error: Exception | None = None
    for client_id in candidate_ids:
        try:
            ensure_event_loop()
            ib.connect(
                IB_HOST,
                IB_DATA_PORT,
                clientId=client_id,
                timeout=15,
                readonly=True,
            )
            ib.reqMarketDataType(1)
            log.info(
                "Market data connected %s:%s clientId=%s (read-only, CME live)",
                IB_HOST,
                IB_DATA_PORT,
                client_id,
            )
            return True
        except Exception as exc:
            last_error = exc
            log.warning("Market data connect failed clientId=%s: %s", client_id, exc)
            if ib.isConnected():
                try:
                    ib.disconnect()
                except Exception:
                    pass
    log.error("Market data gateway unavailable at %s:%s (%s)", IB_HOST, IB_DATA_PORT, last_error)
    return False


def _blocked(key: tuple[str, int, str]) -> bool:
    return time.monotonic() < _block_until.get(key, 0.0)


def _block(key: tuple[str, int, str], seconds: float, reason: str):
    _block_until[key] = time.monotonic() + seconds
    log.info("Skipping %s %sm %s for %.0fs (%s)", key[0], key[1], key[2], seconds, reason)


def _clear_subscriptions(*, cancel: bool):
    if cancel:
        for key in list(_subscriptions):
            _drop_subscription(key)
        return
    _subscriptions.clear()
    _sub_progress.clear()


def _drop_subscription(key: tuple[str, int, str]):
    bars = _subscriptions.pop(key, None)
    _sub_progress.pop(key, None)
    if bars is None:
        return
    _mark_self_cancelled(getattr(bars, "reqId", None))
    ib = get_ib()
    if ib.isConnected():
        try:
            ib.cancelHistoricalData(bars)
        except Exception:
            log.debug("cancelHistoricalData failed for %s", key, exc_info=True)


def _bars_to_frame(bars) -> pd.DataFrame | None:
    if not bars:
        return None
    frame = util.df(bars)
    if frame is None or frame.empty or "date" not in frame.columns:
        return None
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"], utc=True)
    return frame


def exchange_session_open(exchange: str, now: datetime | None = None) -> bool:
    """True while the CME equity-index session is open."""
    if exchange != CME_EXCHANGE:
        return False
    return market_is_open(now)


def subscription_frozen_seconds(
    last_bar,
    *,
    minutes: int,
    session_open: bool,
    in_reset: bool,
    progress: tuple[int, float] | None,
    now: float,
) -> tuple[float | None, tuple[int, float] | None]:
    """Return (seconds the newest bar has been frozen, updated progress).

    The seconds are None while the feed is healthy. Delayed IBKR bars sit
    many minutes behind the wall clock and still advance once a minute.
    Wall-clock age is the wrong test: it cancels that feed on every scan,
    and the cancel is the 162 "historical data query cancelled" message.
    A feed is stale only when its newest bar timestamp stops advancing
    while that exchange session is open.
    """
    if not session_open or in_reset:
        return None, progress
    if last_bar is None or pd.isna(last_bar):
        return 0.0, progress
    stamp_id = int(pd.Timestamp(last_bar).value)
    if progress is None or progress[0] != stamp_id:
        return None, (stamp_id, now)
    frozen = now - progress[1]
    limit = minutes * 3 * 60 + 90
    if frozen > limit:
        return frozen, progress
    return None, progress


def _note_feed(key: tuple[str, int, str], frame: pd.DataFrame | None, minutes: int, exchange: str):
    last = None
    if frame is not None and not frame.empty:
        last = frame["date"].iloc[-1]
    frozen, progress = subscription_frozen_seconds(
        last,
        minutes=minutes,
        session_open=exchange_session_open(exchange),
        in_reset=in_hmds_reset_window(),
        progress=_sub_progress.get(key),
        now=time.monotonic(),
    )
    if progress is None:
        _sub_progress.pop(key, None)
    else:
        _sub_progress[key] = progress
    return frozen


def _classify_162(messages: list[str]) -> str | None:
    if not messages:
        return None
    blob = " ".join(messages).lower()
    if "pacing" in blob:
        return "pacing"
    if "permission" in blob or "not subscribed" in blob or "no market data" in blob:
        return "unsubscribed"
    if "no data" in blob or "returned no data" in blob:
        return "nodata"
    return "other"


def _request_once(contract, minutes: int, duration: str):
    ib = get_ib()
    try:
        return ib.reqHistoricalData(
            contract,
            endDateTime="",
            durationStr=duration,
            barSizeSetting=BAR_SIZE[minutes],
            whatToShow="TRADES",
            useRTH=False,
            formatDate=2,
            keepUpToDate=True,
            timeout=HISTORICAL_TIMEOUT,
        )
    except Exception as exc:
        log.warning(
            "Historical request failed %s %s localSymbol=%s %s: %s",
            contract.symbol,
            contract.exchange,
            contract_label(contract),
            duration,
            exc,
        )
        return None


def _request_history(contract, minutes: int):
    """Subscribe once. Returns (bars, failure_class). failure_class is None on success."""
    ib = get_ib()
    seen: list[str] = []

    def _tap(req_id, error_code, error_string, contract_):
        if error_code == 162:
            seen.append(error_string or "")

    ib.errorEvent += _tap
    try:
        last_kind = "empty"
        for duration in BAR_DURATION_CANDIDATES[minutes]:
            for attempt in range(2):
                seen.clear()
                _pace()
                bars = _request_once(contract, minutes, duration)
                frame = _bars_to_frame(bars)
                if frame is None and bars is not None and not isinstance(bars, list):
                    _mark_self_cancelled(getattr(bars, "reqId", None))
                    try:
                        ib.cancelHistoricalData(bars)
                    except Exception:
                        log.debug("cancel of empty historical request failed", exc_info=True)
                if frame is not None:
                    log.info(
                        "Subscribed %s %s %sm %s localSymbol=%s expiry=%s (%s bars, keepUpToDate)",
                        contract.symbol,
                        contract.exchange,
                        minutes,
                        duration,
                        contract_label(contract),
                        contract_expiry(contract),
                        len(frame),
                    )
                    return bars, None
                last_kind = _classify_162(seen) or "empty"
                if last_kind == "pacing" and attempt == 0:
                    continue
                if last_kind in {"unsubscribed", "nodata"}:
                    return None, last_kind
                break
        return None, last_kind
    finally:
        ib.errorEvent -= _tap


def _exchange_frame(ticker: str, minutes: int, exchange: str) -> pd.DataFrame | None:
    key = (ticker, minutes, exchange)
    if key in _subscriptions:
        ib = get_ib()
        if ib.isConnected():
            ib.sleep(0)
        frame = _bars_to_frame(_subscriptions[key])
        frozen = _note_feed(key, frame, minutes, exchange)
        if frozen is None:
            return frame
        if frame is None:
            log.info("Refreshing stale subscription %s %sm %s (no bars)", ticker, minutes, exchange)
        else:
            log.info(
                "Refreshing stale subscription %s %sm %s (no new bar for %.0fs)",
                ticker,
                minutes,
                exchange,
                frozen,
            )
        _drop_subscription(key)

    if _blocked(key):
        return None
    if not _ensure_connected():
        return None

    ib = get_ib()
    contract_key = (ticker, exchange)
    contract = _contracts.get(contract_key)
    if contract is not None and _contract_is_expired(contract):
        log.info(
            "Front contract %s localSymbol=%s expiry=%s expired; re-resolving",
            ticker,
            contract_label(contract),
            contract_expiry(contract),
        )
        _contracts.pop(contract_key, None)
        contract = None
        for sub_key in list(_subscriptions):
            if sub_key[0] == ticker and sub_key[2] == exchange:
                _drop_subscription(sub_key)
    if contract is None:
        contract = resolve_front_contract(ib, ticker, exchange)
        if contract is None:
            _block(key, 60, "qualify failed")
            return None
        _contracts[contract_key] = contract

    log.info(
        "Requesting %s %sm %s localSymbol=%s expiry=%s",
        ticker,
        minutes,
        exchange,
        contract_label(contract),
        contract_expiry(contract),
    )
    bars, failure = _request_history(contract, minutes)
    if bars is None:
        seconds = UNSUBSCRIBED_RETRY_SECONDS if failure == "unsubscribed" else 60
        _block(key, seconds, failure or "no CME data")
        return None

    _subscriptions[key] = bars
    return _bars_to_frame(bars)


def _record(ticker: str, minutes: int, frame: pd.DataFrame, sources: list[str]):
    _fetch_meta[(ticker, minutes)] = {
        "bars": len(frame),
        "first": frame["date"].iloc[0],
        "last": frame["date"].iloc[-1],
        "sources": sources,
    }


def _load_1m(ticker: str) -> pd.DataFrame | None:
    """Continuous CME 1-minute trades. Higher timeframes are aggregated from this frame."""
    cache_key = (ticker, 1)
    if in_hmds_reset_window():
        cached = _merged_cache.get(cache_key)
        if cached is not None:
            log.info("HMDS reset window; serving cached %s 1m bars (%s)", ticker, len(cached))
            return cached.copy()
        log.warning("HMDS reset window (no cache yet) for %s; not opening a historical request", ticker)
        return None

    if not _ensure_connected():
        cached = _merged_cache.get(cache_key)
        return None if cached is None else cached.copy()

    frame = _exchange_frame(ticker, 1, CME_EXCHANGE)
    cleaned = drop_placeholder_bars(frame)
    if cleaned is None or cleaned.empty:
        return None

    _record(ticker, 1, cleaned, [CME_EXCHANGE])
    _merged_cache[cache_key] = cleaned
    return cleaned.copy()


def fetch_bars(symbol_key: str, interval_minutes: int) -> pd.DataFrame | None:
    """Trade-only history for one symbol and timeframe.

    3-minute and 5-minute frames are aggregated from the 1-minute trades so
    every timeframe uses the same prints TradingView would candle.
    """
    ticker = SYMBOLS.get(symbol_key)
    if not ticker or interval_minutes not in BAR_SIZE:
        return None

    base = _load_1m(ticker)
    if base is None:
        return None
    if interval_minutes == 1:
        return base.copy()

    frame = resample_ohlc(base, interval_minutes)
    if frame is None or frame.empty:
        return None
    sources = list(_fetch_meta.get((ticker, 1), {}).get("sources", []))
    _record(ticker, interval_minutes, frame, sources)
    return frame.copy()


def one_minute_ema50(symbol_key: str, frame: pd.DataFrame | None = None) -> float | None:
    """50-period EMA of the 1-minute closes for ``symbol_key``, or None.

    Drives the dynamic TP2 target (``TP2 (1M 50 EMA)``): computed off the
    same front-month 1m frame the scanner already subscribes to
    (``fetch_bars(symbol, 1)``), seeded exactly like the other EMAs in
    ``indicators`` (SMA seed at bar 50, then 2/(50+1) smoothing). Returns
    None with fewer than 50 finite closes or no frame.
    """
    if frame is None:
        frame = fetch_bars(symbol_key, 1)
    if frame is None or frame.empty or "close" not in frame.columns:
        return None
    import math

    from indicators import ema_last

    # Drop non-finite closes: a stray NaN inside the first 50 bars would
    # otherwise prevent the EMA seed entirely (the seed window refuses
    # any NaN), leaving the trader with no TP2 EMA target.
    closes = [
        float(v)
        for v in frame["close"].tolist()
        if v is not None and math.isfinite(float(v))
    ]
    return ema_last(closes, period=50)


def _bar_is_forming(timestamp, minutes: int) -> bool:
    """True when the wall clock is still inside the bar opening at ``timestamp``."""
    opened = pd.Timestamp(timestamp)
    if opened.tzinfo is None:
        opened = opened.tz_localize("UTC")
    else:
        opened = opened.tz_convert("UTC")
    return pd.Timestamp.now(tz="UTC") < opened + pd.Timedelta(minutes=minutes)


def five_minute_trend(symbol_key: str, frame: pd.DataFrame | None = None) -> dict | None:
    """5m EMA20/slope/ATR14 trend-filter inputs for ``symbol_key``, or None.

    The trader's SKIP_EMA_SLOPE fallback reads this off the same resampled
    5-minute frame the scanner uses (``fetch_bars(symbol, 5)`` aggregates
    the 1-minute trades into clock-aligned 5-minute buckets); a still
    forming final bar is dropped so the slope covers completed bars only.
    Returns None with insufficient history, so the filter fails open.
    """
    if frame is None:
        frame = fetch_bars(symbol_key, 5)
    if frame is None or frame.empty or not {"close", "high", "low"}.issubset(frame.columns):
        return None
    from indicators import trend5_metrics

    forming = "date" in frame.columns and _bar_is_forming(frame["date"].iloc[-1], 5)
    return trend5_metrics(
        frame["close"].tolist(),
        frame["high"].tolist(),
        frame["low"].tolist(),
        drop_last=bool(forming),
    )


def front_contract_labels() -> dict[str, str]:
    """Equity label -> resolved front-month ``localSymbol`` (e.g. SPY -> MESZ6).

    Reads the contract cache filled by ``_exchange_frame``; symbols whose
    contract has not resolved yet are omitted.
    """
    labels: dict[str, str] = {}
    for symbol, root in SYMBOLS.items():
        contract = _contracts.get((root, CME_EXCHANGE))
        if contract is not None:
            labels[symbol] = contract_label(contract)
    return labels


def connection_status() -> dict:
    """Data-gateway status. Does not open a socket if the scanner has not connected."""
    ib = _ib
    connected = bool(ib is not None and ib.isConnected() and not _needs_reconnect and not _closing)
    return {"connected": connected, "host": IB_HOST, "port": IB_DATA_PORT}


def wait(seconds: float):
    """Sleep while still pumping the IBKR socket, so keepUpToDate bars move."""
    if seconds <= 0:
        return
    ib = _ib
    if ib is not None and ib.isConnected():
        ib.sleep(seconds)
    else:
        time.sleep(seconds)


def shutdown():
    global _closing
    _closing = True
    ib = _ib
    if ib is None:
        return
    for key in list(_subscriptions):
        _drop_subscription(key)
    if ib.isConnected():
        ib.disconnect()
