"""Strategy signal modules behind the shared regime classifier.

Subagent boundaries (see AGENTS.md "Strategy modules"):

- ``strategies.mean_reversion`` — the promoted live triple-timeframe
  RSI fade. Owns the pinned bracket/session/gate spec and the regime
  routing rule. Live order flow stays in ``signals.py`` /
  ``master_entry.py`` / ``trader.py``; this module never submits orders.
- ``strategies.trend_following`` — offline trend candidates T1–T4.
  Pure detectors over precomputed completed-bar series: no sockets, no
  files, no order submission. ``backtest.py`` owns the replay clock,
  basket arbitration (1-per-symbol flat lock, same-side cap 1,
  2-strike lockout, cooldowns), fills, and exits.

Both consume ``regime.py`` labels; neither redefines the thresholds.
"""
