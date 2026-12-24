"""Random-entry baseline + leg-separated EOD reporting (2026-12-24).

Round 4: actual = paper journal per leg (not shadow), matched
days/trades-per-day/long-short sequence, Donchian baseline with own
windows/bracket, percentile refused under 30 actual trades, kill
flag on net-of-commission P&L, seeded pinned realistic dataset.
Round 5: blocked entries retry at next allowed time, placed/
intended ratio reported, verdict refused under 95% placement,
side sequence sorted by entry time, Donchian window 08:50
(opening blackout both legs).
Round 6: verdict is per-trade expectancy (actual avg net $/trade
+ PF vs each trial's own average; pooled set too narrow),
placement information-only (95% gate would refuse almost any leg
trading >1/day), retry picks a random allowed bar (not first
open), minimums enforced in code: >=30 trades AND >=10 days.

Round 7: discrimination claim dropped — pinned actual below is
INVENTED and bars are synthetic sine waves; pinned PASS/FAIL split
proves determinism only, NOT that the baseline discriminates
(same actual on random-walk data fails both legs). Consistency
refusals: per-trade list length / day directions / net must match
trade count; empty days do not pad the 10-day minimum. Gate
effect labeled in every report (gates not applied to random,
percentile biased upward, size unknown). Baseline method frozen
until Jan 13 except this re-pin.

TODO (round 7): re-pin on real archived MNQ session bars + real
journal trades at default 2000 trials once bars_archive/ holds
full sessions (2026-12-24 archive is premarket only).
"""
import json
import math
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import random_baseline as rb
from eod_chart import format_discord_recap, summarize_trades

CT = ZoneInfo("America/Chicago")


def _realistic_days(n=10):
    """Deterministic MNQ-like 1m bars: drifting sine + wicks."""
    days = {}
    for d in range(n):
        day = (date(2026, 12, 7) + timedelta(days=d)).isoformat()
        start = datetime(2026, 12, 7, 8, 0, tzinfo=CT) + timedelta(days=d)
        bars, price = [], 28000 + 37 * d
        for i in range(420):
            drift = 1.8 * math.sin(i / 47 + d) + 0.9 * math.sin(i / 13 + d * 2)
            o, c = price, price + drift
            bars.append({
                "time": start + timedelta(minutes=i), "open": o,
                "high": max(o, c) + 1.5 + abs(math.sin(i / 7)) * 1.5,
                "low": min(o, c) - 1.5 - abs(math.cos(i / 9)) * 1.5,
                "close": c})
            price = c
        days[day] = bars
    return days


def _actual(days, leg="MR", net=250.0):
    # INVENTED actual (round 7: not evidence of discrimination).
    # 30 trades: 10x +110, 20x -42.50 -> net +250, avg +8.33,
    # PF 1.2941, win rate 0.3333 (expectancy pins, round 6).
    assert net == 250.0
    pnls = [110.0] * 10 + [-42.50] * 20
    return {"leg": leg, "trades": 3 * len(days), "net_usd": net,
            "pnls": pnls,
            "days": {day: ["LONG", "SHORT", "LONG"] for day in days}}


def test_pinned_seeded_mr_baseline_realistic_dataset():
    days = _realistic_days()
    result = rb.run_baseline(days, _actual(days), leg="MR", trials=200)
    # 3 intended trades/day cannot fit under flat-before-reentry
    # (runner to 15:05 expiry) + $750 kill: placement 45.7%. Round
    # 6 expectancy verdict still answers (placement info-only);
    # percentile from each trial's own average, not pooled/totals.
    assert result["pooled_trades"] == 2741
    assert result["intended_trades"] == 6000
    assert result["placement_ratio"] == 0.4568
    assert result["entries_shifted"] == 3457
    assert result["actual_per_trade_mean_usd"] == 8.33
    assert result["actual_profit_factor"] == 1.2941
    assert result["actual_win_rate"] == 0.3333
    assert result["per_trade_mean_usd"] == -104.88
    assert result["per_trade_median_usd"] == -188.04
    assert result["per_trade_win_rate"] == 0.4177
    assert result["per_trade_profit_factor"] == 0.537
    assert result["trial_avg_mean_usd"] == -96.36
    assert result["trial_avg_median_usd"] == -115.46
    assert result["trial_avg_p5_usd"] == -260.06
    assert result["trial_avg_p75_usd"] == -34.3
    assert result["trial_avg_p95_usd"] == 94.5
    assert result["trial_pf_median"] == 0.5127
    assert result["trial_pf_p75"] == 0.8118
    assert result["trial_net_mean_usd"] == -1437.37
    assert result["trial_net_median_usd"] == -1579.81
    assert result["actual_percentile"] == 83.5
    assert result["trials_beating_actual_pct"] == 16.5
    assert result["verdict"] == "PASS >75th percentile (expectancy)"
    text = rb.format_report(result)
    assert "45.7% placement, information only" in text
    assert "83.5th percentile of random-trial averages" in text


def test_pinned_seeded_donchian_baseline_own_bracket():
    days = _realistic_days()
    result = rb.run_baseline(days, _actual(days, "TREND_DONCHIAN"),
                             leg="TREND_DONCHIAN", trials=200)
    assert result["pooled_trades"] == 2637
    assert result["intended_trades"] == 6000
    assert result["placement_ratio"] == 0.4395
    assert result["actual_per_trade_mean_usd"] == 8.33
    assert result["actual_profit_factor"] == 1.2941
    assert result["per_trade_mean_usd"] == -50.16
    assert result["per_trade_win_rate"] == 0.4839
    assert result["trial_avg_mean_usd"] == -42.12
    assert result["trial_avg_median_usd"] == -63.16
    assert result["trial_avg_p75_usd"] == 77.8
    assert result["trial_pf_median"] == 0.7744
    assert result["trial_net_median_usd"] == -822.01
    assert result["actual_percentile"] == 62.5
    assert result["verdict"] == "FAIL <=75th percentile (expectancy)"
    # Donchian spec: own window (08:50 start, opening blackout
    # applies to both legs) + wider bracket + trail.
    assert rb.LEGS["TREND_DONCHIAN"]["windows"][0][0].hour == 8
    assert rb.LEGS["TREND_DONCHIAN"]["windows"][0][0].minute == 50
    assert rb.LEGS["TREND_DONCHIAN"]["settings"] == {
        "STOP_LOSS_PCT": 0.40, "TAKE_PROFIT_PCT": 0.60, "TRAIL_PCT": 0.30}


def test_one_trade_per_day_places_fully_and_verdicts():
    days = _realistic_days(30)
    actual = {"leg": "MR", "trades": 30, "net_usd": 250.0,
              "pnls": [110.0] * 10 + [-42.50] * 20,
              "days": {day: ["LONG"] for day in days}}
    result = rb.run_baseline(days, actual, leg="MR", trials=200)
    assert result["placement_ratio"] == 1.0
    assert result["actual_days"] == 30
    assert "actual_percentile" in result  # invented actual: no claim


def test_side_sequence_sorted_by_entry_time_not_file_order():
    journal = [
        {"strategy": "MR", "status": "CLOSED", "pnl": 10.0,
         "quantity": 3, "direction": "LONG",
         "entry_time": "2026-12-22T13:00:00-06:00", "exits": []},
        {"strategy": "MR", "status": "CLOSED", "pnl": 10.0,
         "quantity": 3, "direction": "SHORT",
         "entry_time": "2026-12-22T09:00:00-06:00", "exits": []},
        {"strategy": "MR", "status": "CLOSED", "pnl": 10.0,
         "quantity": 3, "direction": "LONG",
         "entry_time": "2026-12-22T10:30:00-06:00", "exits": []},
    ]
    actuals = rb.journal_actuals(journal)
    assert actuals["MR"]["days"] == {
        "2026-12-22": ["SHORT", "LONG", "LONG"]}


def test_percentile_refused_under_30_actual_trades():
    days = _realistic_days(3)
    actual = {"leg": "MR", "trades": 9, "net_usd": 0.0,
              "pnls": [0.0] * 9,
              "days": {day: ["LONG"] * 3 for day in days}}
    result = rb.run_baseline(days, actual, leg="MR", trials=20)
    assert result["insufficient_sample"] is True
    assert "actual_percentile" not in result
    assert "verdict" not in result
    text = rb.format_report(result)
    assert "INSUFFICIENT SAMPLE: n=9" in text
    assert "minimums 30 trades and 10 days" in text
    assert "percentile of random-trial" not in text


def test_percentile_refused_under_10_actual_days():
    # 30 trades but only 5 days: round 6 enforces the 10-day
    # minimum in code, not just AGENTS.md.
    days = _realistic_days(5)
    actual = {"leg": "MR", "trades": 30, "net_usd": 250.0,
              "pnls": [110.0] * 10 + [-42.50] * 20,
              "days": {day: ["LONG", "SHORT", "LONG"] * 2
                       for day in days}}
    result = rb.run_baseline(days, actual, leg="MR", trials=20)
    assert result["actual_days"] == 5
    assert result["insufficient_sample"] is True
    assert "actual_percentile" not in result
    assert "verdict" not in result
    assert "INSUFFICIENT SAMPLE: n=30 actual trades over 5 day(s)" \
        in rb.format_report(result)


def test_zero_actual_trades_no_fake_percentile():
    result = rb.run_baseline(_realistic_days(2),
                             {"leg": "MR", "trades": 0, "net_usd": 0.0,
                              "days": {}}, leg="MR", trials=20)
    assert "error" in result and "n=0" in result["error"]


def test_missing_actual_day_bars_refused_not_substituted():
    days = _realistic_days(2)
    actual = {"leg": "MR", "trades": 30, "net_usd": 0.0,
              "pnls": [0.0] * 30,
              "days": {"2026-12-01": ["LONG"] * 30}}
    result = rb.run_baseline(days, actual, leg="MR", trials=20)
    assert "error" in result and "2026-12-01" in result["error"]


def test_journal_actuals_per_leg_net_of_commissions():
    journal = [
        {"strategy": "TREND_DONCHIAN", "status": "CLOSED", "pnl": -748.50,
         "quantity": 3, "direction": "SHORT",
         "entry_time": "2026-12-22T09:55:48-05:00",
         "exits": [{"qty": 3, "pnl": -748.50}]},
        {"strategy": "MR", "status": "CLOSED", "pnl": 100.0,
         "quantity": 3, "direction": "LONG", "commission": 3.66,
         "entry_time": "2026-12-22T10:00:00-06:00",
         "exits": [{"qty": 3, "pnl": 100.0}]},
        {"strategy": "MR", "status": "OPEN", "pnl": 50.0, "quantity": 3,
         "direction": "LONG", "entry_time": "2026-12-22T11:00:00-06:00",
         "exits": []},
    ]
    actuals = rb.journal_actuals(journal)
    # -748.50 - 0.62*6 = -752.22 net; day is CT date of entry.
    assert actuals["TREND_DONCHIAN"]["net_usd"] == -752.22
    assert actuals["TREND_DONCHIAN"]["days"] == {"2026-12-22": ["SHORT"]}
    assert actuals["MR"]["trades"] == 1
    assert actuals["MR"]["net_usd"] == 96.34
    assert actuals["MR"]["pnls"] == [96.34]
    assert actuals["TREND_DONCHIAN"]["pnls"] == [-752.22]


def test_flat_market_random_trade_loses_exactly_costs():
    day = "2026-12-14"
    start = datetime(2026, 12, 14, 8, 0, tzinfo=CT)
    days = {day: [{"time": start + timedelta(minutes=i), "open": 28000.0,
                   "high": 28001.0, "low": 27999.0, "close": 28000.0}
                  for i in range(420)]}
    actual = {"leg": "MR", "trades": 1, "net_usd": 0.0,
              "pnls": [0.0], "days": {day: ["LONG"]}}
    result = rb.run_baseline(days, actual, leg="MR", trials=20)
    # 1-tick entry slip + 1-tick expiry slip + $1.24 commission, x3.
    assert result["per_trade_mean_usd"] == -6.72


def test_inconsistent_per_trade_list_refused():
    # Grok round 7: one +$500 entry claiming trades=30 scored the
    # 100th percentile. Must refuse.
    days = _realistic_days()
    actual = {"leg": "MR", "trades": 30, "net_usd": 500.0,
              "pnls": [500.0],
              "days": {day: ["LONG", "SHORT", "LONG"] for day in days}}
    result = rb.run_baseline(days, actual, leg="MR", trials=20)
    assert "error" in result and "inconsistent actual" in result["error"]
    assert "actual_percentile" not in result


def test_empty_days_do_not_pad_10_day_minimum():
    # 30 trades on 5 real days + 5 empty day entries: still 5 days.
    days = _realistic_days(5)
    actual = {"leg": "MR", "trades": 30, "net_usd": 250.0,
              "pnls": [110.0] * 10 + [-42.50] * 20,
              "days": {**{day: ["LONG", "SHORT", "LONG"] * 2
                          for day in days},
                       **{f"2026-12-{20 + i}": [] for i in range(5)}}}
    result = rb.run_baseline(days, actual, leg="MR", trials=20)
    assert result["actual_days"] == 5
    assert result["insufficient_sample"] is True
    assert "actual_percentile" not in result
    assert "verdict" not in result


def test_gate_effect_labeled_in_result_and_report():
    days = _realistic_days()
    result = rb.run_baseline(days, _actual(days), leg="MR", trials=20)
    assert result["gate_effect"]["gates_applied_to_random"] is False
    assert "upward" in result["gate_effect"]["expected_bias"]
    text = rb.format_report(result)
    assert "Gate effect:" in text and "bias the actual percentile upward" in text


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


def test_kill_flag_on_net_not_gross_dec22():
    # Dec 22 shape: -$748.50 gross is inside the kill, net of
    # commissions (-$752.22 at $0.62/side) breaches it -> must flag.
    summary = summarize_trades([_trade("TREND_DONCHIAN", -748.50)],
                               "2026-12-22")
    assert summary["gross_pnl"] == -748.50
    assert summary["net_pnl"] == -752.22
    assert summary["kill_switch_day"] is True
    assert summary["per_leg"]["TREND_DONCHIAN"]["net_pnl"] == -752.22
    assert summary["per_leg"]["TREND_DONCHIAN"]["gross_pnl"] == -748.50
    text = format_discord_recap(summary, "2026-12-22")
    assert "Kill-switch day" in text
    assert "MR sample that day is truncated" in text


def test_leg_separated_summary_net():
    trades = [_trade("TREND_DONCHIAN", -748.50), _trade("MR", -10.0)]
    summary = summarize_trades(trades, "2026-12-22")
    assert summary["per_leg"]["MR"]["net_pnl"] == -13.72
    assert summary["kill_switch_day"] is True
    text = format_discord_recap(summary, "2026-12-22")
    assert "Leg Donchian: $-752.22" in text
    assert "Leg MR (TTF): $-13.72" in text


def test_no_kill_flag_on_normal_day_and_untagged_leg():
    trade = _trade("TREND_DONCHIAN", 120.0)
    del trade["strategy"]
    summary = summarize_trades([trade], "2026-12-22")
    assert summary["kill_switch_day"] is False
    assert summary["per_leg"]["UNKNOWN"]["net_pnl"] == 116.28
    assert "Kill-switch" not in format_discord_recap(summary, "2026-12-22")
