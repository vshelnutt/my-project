"""Random-entry baseline + leg-separated EOD reporting (2026-12-24)."""
import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import random_baseline as rb
from eod_chart import format_discord_recap, summarize_trades

CT = ZoneInfo("America/Chicago")


def _flat_days(n=3, price=28000.0):
    days = {}
    for d in range(n):
        day = f"2026-12-{14 + d}"
        start = datetime(2026, 12, 14 + d, 8, 0, tzinfo=CT)
        days[day] = [{
            "time": start + timedelta(minutes=i),
            "open": price, "high": price + 1, "low": price - 1,
            "close": price,
        } for i in range(420)]
    return days


def test_flat_market_random_trades_lose_exactly_costs():
    result = rb.run_baseline(_flat_days(), trials=20, trades_per_trial=5,
                             actual_net_usd=0.0)
    # Per contract: 1-tick entry slip ($0.50) + 1-tick expiry slip
    # ($0.50) + $1.24 commission round trip = $2.24; x3 = $6.72.
    assert result["per_trade_mean_usd"] == -6.72
    assert result["trial_net_median_usd"] == -33.60
    assert result["actual_percentile"] == 100.0
    assert result["trials_beating_actual_pct"] == 0.0


def test_baseline_deterministic_seed():
    a = rb.run_baseline(_flat_days(), trials=10, trades_per_trial=5)
    b = rb.run_baseline(_flat_days(), trials=10, trades_per_trial=5)
    assert a == b


def test_baseline_no_bars_is_honest_error():
    assert "error" in rb.run_baseline({})
    assert "no MNQ bars" in rb.format_report(rb.run_baseline({}),
                                             {"trades": 0, "net_usd": 0})


def test_archive_and_load_roundtrip(tmp_path):
    source = tmp_path / "intraday_bars.json"
    bars = [{"t": f"2026-12-23T09:{m:02d}:00-06:00", "o": 28000,
             "h": 28001, "l": 27999, "c": 28000} for m in range(60)]
    source.write_text(json.dumps(
        {"date": "2026-12-23", "contracts": {}, "bars": {"QQQ": bars}}))
    archived = rb.archive_intraday_bars(source, tmp_path / "archive")
    assert archived is not None and archived.name == "2026-12-23.json"
    days = rb.load_mnq_bars([archived])
    assert list(days) == ["2026-12-23"] and len(days["2026-12-23"]) == 60


def _trade(strategy, pnl, when="2026-12-22T09:55:48-05:00"):
    return {
        "symbol": "QQQ", "root": "MNQ", "side": "SELL",
        "direction": "SHORT", "strategy": strategy,
        "entry_time": when, "entry_price": 27710.25, "quantity": 3,
        "status": "CLOSED",
        "exits": [{"type": "STOP", "time": "2026-12-22T10:21:11-05:00",
                   "price": 27835.0, "qty": 3, "pnl": pnl}],
        "pnl": pnl,
    }


def test_leg_separated_summary_and_kill_flag():
    trades = [_trade("TREND_DONCHIAN", -748.50), _trade("MR", -10.0)]
    summary = summarize_trades(trades, "2026-12-22")
    assert summary["per_leg"]["TREND_DONCHIAN"]["net_pnl"] == -748.50
    assert summary["per_leg"]["MR"]["net_pnl"] == -10.0
    assert summary["kill_switch_day"] is True
    text = format_discord_recap(summary, "2026-12-22")
    assert "Leg Donchian: $-748.50" in text
    assert "Leg MR (TTF): $-10.00" in text
    assert "Kill-switch day" in text
    assert "MR sample that day is truncated" in text


def test_no_kill_flag_on_normal_day_and_untagged_leg():
    trade = _trade("TREND_DONCHIAN", 120.0)
    del trade["strategy"]
    summary = summarize_trades([trade], "2026-12-22")
    assert summary["kill_switch_day"] is False
    assert summary["per_leg"]["UNKNOWN"]["net_pnl"] == 120.0
    assert "Kill-switch" not in format_discord_recap(summary, "2026-12-22")
