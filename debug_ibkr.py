"""Print the latest CME ES bars behind the SPY label and exit."""

from data_fetcher import fetch_bars, shutdown
from ib_loop import ensure_event_loop

ensure_event_loop()
try:
    frame = fetch_bars("SPY", 1)
    if frame is None or frame.empty:
        print("No ES 1m bars returned for SPY")
    else:
        print(f"Total bars: {len(frame)}")
        print(f"Date range: {frame['date'].iloc[0]} -> {frame['date'].iloc[-1]}")
        print(frame.tail(10).to_string(index=False))
finally:
    shutdown()
