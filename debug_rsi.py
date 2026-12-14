"""Compare regular-close RSI with HA-close RSI on a Yahoo SPY download.

This does not use IBKR. The scanner itself reads bars from the gateway.
"""

import pandas as pd
import yfinance as yf

from indicators import calculate_heikin_ashi, calculate_rsi_on_ha, wilders_rsi

frame = yf.download("SPY", period="5d", interval="1m", progress=False, auto_adjust=True)
if isinstance(frame.columns, pd.MultiIndex):
    frame.columns = frame.columns.get_level_values(0)
frame.columns = [str(column).lower() for column in frame.columns]
frame = frame.rename_axis("date").reset_index()

print(f"Total bars: {len(frame)}")
print(f"Date range: {frame['date'].iloc[0]} -> {frame['date'].iloc[-1]}")

regular = wilders_rsi(frame["close"])
ha_rsi = calculate_rsi_on_ha(frame)
ha = calculate_heikin_ashi(frame)
print("\nRegular RSI (last 5):")
print(regular.tail())
print("\nHA close (last 5):")
print(None if ha is None else ha["ha_close"].tail())
print("\nHA-RSI (last 5):")
print(None if ha_rsi is None else ha_rsi.tail())
