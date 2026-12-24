# Dec 22, 2026 Donchian stop audit

Question (external audit, 2026-12-24): explain the Dec 22 −$748.50
stop that filled ~14 points past its level while the scanner was
down. Was a stop order actually resting at IBKR? Stop-market or
stop-limit? What size?

## Answer

- **Yes, a stop was resting at IBKR.** Entry filled 09:55:48 ET
  (08:55 CT); exits were armed standalone in the same cycle
  (`exits=armed` in the scanner log): TP1 limit x1 @ 27,627.25,
  TP2 limit x1 @ 27,544.00, **stop x3 @ 27,821.00**.
- **Stop-market, not stop-limit.** `trader.py` places
  `StopOrder(exit_side, quantity, stop)` (ib_insync `STP`, GTC,
  outsideRth, standalone — no parentId/OCA). There is no limit
  price anywhere in the exit path. Once triggered it is a market
  order and fills at the next available prices, however far.
- **Size: 3 MNQ short @ 27,710.25** (MNQH7), $2/pt/contract.
  Stop distance 110.75 pts = $664.50 planned risk before slippage.
- **Scanner downtime did not cause the slippage.** The data farm
  dropped 8 seconds after entry (09:55:58 ET) and the scanner was
  down ~11 minutes, but it restarted 10:06:47 ET, recovered the
  position (`recovered open position QQQ x-3 after restart`), and
  was cycling normally when the stop triggered at 10:21:11 ET.
  The resting STP at IBKR was live the whole time regardless —
  that is the point of standalone GTC exits. No hard-stop watchdog
  flatten fired (no such log line); the fills are the resting
  stop-market's own executions, reconciled into the journal after
  the fact (`reconciled: true`, three exec IDs, same second).
- **Why ~14 points past:** the three contracts filled
  27,816.50 (4.5 pts *better* than the stop), 27,844.25 and
  27,844.25 (23.25 pts past). Average exit 27,835.00 = 14.00 pts
  past the 27,821 stop. That split — first contract near the
  trigger, rest materially worse in the same second — is a fast
  up-move through the level in a thin paper book: a stop-market
  sweeps whatever is offered. Total −124.75 pts/contract average,
  −$748.50 gross, −$752.16 with commissions, breaching the $750
  daily kill (kill switch logged 10:22 ET; entries blocked the
  rest of the day — see leg-separated EOD reporting).

## Implications

- Planned risk understates stop-market risk in fast moves:
  $664.50 planned vs $752.16 realized (13% over) on 3 contracts.
  The Jan 13 review's worst-day rule uses realized dollars for
  this reason.
- A stop-limit would cap slippage but can fail to fill entirely
  in a gap, leaving the position open past the stop — the current
  design deliberately prefers certain exit over price. Changing
  that is a strategy decision, not a bug fix; not changed here.
- The watchdog (cancel-all + market flatten when live price
  breaches the initial stop) is a backstop for a missing/mis-sized
  STP, not the primary exit, and did not fire here.
