"""Dynamic confluence checklist: Donchian (T3) items in /api/state + HTML.

Offline: ``/api/state`` enrichment against synthetic state/settings for
every STRATEGY_MODE x regime routing cell, the pure checklist builders,
the scanner-side runtime_state exposure (``main._plain_rows`` +
``signals._donchian_channel_value``), and the served dashboard markup
(both panel titles, the dual toggle, the shortened TP2/RUNNER header).
``settings.json`` is read-only throughout (hash-checked).
"""

import hashlib
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

import web_dashboard
from checklist import build_donchian_checklist, build_ttf_checklist, select_primary_checklist
from main import _plain_rows
from settings_store import SETTINGS_PATH, assemble_state, coerce_settings
from signals import _donchian_channel_value

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = (ROOT / "templates" / "index.html").read_text(encoding="utf-8")

DONCHIAN_LABELS = [
    "Trend Strength: 15m ADX(14) >= 30.0",
    "Volatility Band: 15m ATR% 0.15%-0.75%",
    "15m EMA Trend Alignment",
    "5m 20-Bar Donchian Channel",
]


def _settings(mode):
    settings = coerce_settings({})
    settings.update(
        {
            "MAX_DAILY_LOSS_USD": 750.0,
            "MAX_DAILY_LOSS": 750.0,
            "STRATEGY_MODE": mode,
            "TREND_ADX_MIN": 30.0,
            "ENABLE_AUTO_TRADE": True,
            "RSI_OVERSOLD": 30.0,
            "RSI_OVERBOUGHT": 70.0,
        }
    )
    return settings


def _row(adx15, atr15_pct, trend15, *, high=None, low=None, close=None, entry=None, rsi1=54.2):
    row = {
        "rsi": {"1": rsi1, "3": 50.0, "5": 48.0},
        "price": {"1": 6123.25, "3": 6123.25, "5": 6123.25},
        "bar": {"1": "12-22 10:15 ET", "3": "—", "5": "—"},
        "adx15": adx15,
        "atr15_pct": atr15_pct,
        "trend15": trend15,
        "local_symbol": "MESH7",
        "signal": "",
    }
    if high is not None:
        row["donchian_channel"] = {
            "high_20": high,
            "low_20": low,
            "close_5m": close,
            "prev_close_5m": (high if close is not None and high is not None and close > high else close),
            "raw_breakout_direction": None,
            "fresh_cross": bool(close is not None and high is not None and close > high),
        }
        row["donchian_high_20"] = high
        row["donchian_low_20"] = low
        row["donchian_close_5m"] = close
    if entry is not None:
        row["entry"] = entry
    return row


def _api(mode, rows):
    synthetic = {
        "timestamp": "2026-12-22 10:15:00 ET",
        "symbols": rows,
        "paper": {
            "positions": [],
            "fills": [],
            "daily_pnl": -120.0,
            "daily_pnl_date": "2026-12-22",
        },
        "recent_alerts": [],
        "active_alerts": [],
    }
    with (
        mock.patch.object(web_dashboard, "read_state", return_value=synthetic),
        mock.patch.object(web_dashboard, "load_settings", return_value=_settings(mode)),
    ):
        return web_dashboard.api_state()


def _strong_row():
    return _row(31.4, 0.262, "UP", high=6123.25, low=6100.0, close=6130.0)


def _chop_row():
    return _row(18.0, 0.30, "DOWN", high=6150.0, low=6100.0, close=6123.25)


class DonchianChecklistApiTests(unittest.TestCase):
    def test_items_labels_details_and_score(self):
        state = _api(
            "both",
            {
                "SPY": _strong_row(),
                "QQQ": _chop_row(),
                "IWM": _row(27.0, 0.162, None),
            },
        )
        spy = state["symbols"]["SPY"]
        checklist = spy["donchian_checklist"]
        self.assertEqual([item["label"] for item in checklist["items"]], DONCHIAN_LABELS)
        self.assertEqual([item["key"] for item in checklist["items"]],
                         ["trend_strength", "volatility_floor", "ema_trend_alignment", "donchian_channel"])
        self.assertTrue(all(item["passed"] and item["done"] for item in checklist["items"]))
        self.assertEqual(checklist["score"], 4)
        self.assertEqual(checklist["max_score"], 4)
        self.assertIn("31.40", checklist["items"][0]["detail"])
        self.assertIn("ATR15%", checklist["items"][1]["detail"])
        self.assertEqual(checklist["items"][2]["detail"], "UP")
        self.assertIn("6123.25", checklist["items"][3]["detail"])
        self.assertIn("6100.00", checklist["items"][3]["detail"])
        self.assertIn("LONG BREAKOUT", checklist["items"][3]["detail"])
        # Top-level mirrors + the combined checklists map.
        self.assertEqual(spy["donchian_high_20"], 6123.25)
        self.assertEqual(spy["donchian_low_20"], 6100.0)
        self.assertEqual(spy["donchian_breakout_status"], "LONG BREAKOUT")
        self.assertTrue(spy["donchian_is_breakout"])
        self.assertEqual(state["symbols"]["SPY"]["checklists"]["donchian"]["score"], 4)

        qqq = state["symbols"]["QQQ"]["donchian_checklist"]
        passed = [item["passed"] for item in qqq["items"]]
        self.assertEqual(passed, [False, True, True, False])
        self.assertEqual(qqq["score"], 2)
        self.assertEqual(state["symbols"]["QQQ"]["checklist_primary"], "ttf")

        iwm = state["symbols"]["IWM"]["donchian_checklist"]
        self.assertEqual([item["label"] for item in iwm["items"]], DONCHIAN_LABELS)
        self.assertEqual(iwm["score"], 1)  # ATR floor only; no channel data
        self.assertEqual(iwm["items"][3]["value"]["breakout_status"], "INSUFFICIENT DATA")
        self.assertIsNone(iwm["donchian_high_20"])

    def test_primary_routing_by_mode_and_regime(self):
        cases = [
            # (mode, row, expected primary)
            ("both", _strong_row(), "donchian"),
            ("both", _chop_row(), "ttf"),
            ("both", _row(40.0, 0.10, "UP"), "dual"),       # DEAD TAPE
            ("both", _row(27.0, 0.50, "UP"), "dual"),       # TRANSITION ZONE
            ("both", _row(5.0, 0.80, "UP"), "dual"),        # CRASH STRESS
            ("trend_only", _chop_row(), "donchian"),
            ("trend_only", _strong_row(), "donchian"),
            ("mr_only", _strong_row(), "ttf"),
            ("mr_only", _chop_row(), "ttf"),
        ]
        for mode, row, expected in cases:
            with self.subTest(mode=mode, adx=row["adx15"], atr=row["atr15_pct"]):
                state = _api(mode, {"SPY": row})
                self.assertEqual(state["symbols"]["SPY"]["checklist_primary"], expected)
                self.assertEqual(state["strategy_mode"], mode)

    def test_ttf_checklist_alongside_donchian(self):
        entry = {
            "state": "ARMED",
            "score": 2,
            "divergence": True,
            "macd": True,
            "bounce": False,
            "extension_blocked": False,
            "trade_ready": True,
            "direction": "LONG",
            "label": "ARMED · Score: 2/4",
        }
        row = _row(18.0, 0.30, "DOWN", entry=entry, rsi1=25.0)
        row["rsi"] = {"1": 25.0, "3": 26.0, "5": 27.0}
        state = _api("mr_only", {"SPY": row})
        ttf = state["symbols"]["SPY"]["ttf_checklist"]
        self.assertEqual(ttf["title"], "TTF MEAN-REVERSION CHECKLIST")
        self.assertEqual(ttf["score"], 2)
        labels = [item["label"] for item in ttf["items"]]
        self.assertIn("Triple-TF RSI (1m / 3m / 5m HA RSI)", labels)
        self.assertIn("MACD Curl", labels)
        self.assertTrue(ttf["items"][0]["passed"])
        self.assertEqual(state["symbols"]["SPY"]["checklists"]["ttf"]["score"], 2)

    def test_api_state_never_writes_settings(self):
        before = hashlib.sha256(SETTINGS_PATH.read_bytes()).hexdigest()
        _api("both", {"SPY": _strong_row()})
        after = hashlib.sha256(SETTINGS_PATH.read_bytes()).hexdigest()
        self.assertEqual(before, after)


class DonchianBuilderTests(unittest.TestCase):
    def test_aligned_short_breakout_passes_channel(self):
        result = build_donchian_checklist(
            35.0, 0.20, "DOWN", donchian_high=6100.0, donchian_low=6050.0, close_5m=6040.0
        )
        self.assertEqual(result["breakout_status"], "SHORT BREAKOUT")
        self.assertTrue(result["items"][3]["passed"])
        self.assertEqual(result["score"], 4)

    def test_unaligned_breakout_fails_channel(self):
        result = build_donchian_checklist(
            35.0, 0.20, "DOWN", donchian_high=6100.0, donchian_low=6050.0, close_5m=6110.0
        )
        self.assertEqual(result["breakout_status"], "ABOVE CHANNEL")
        self.assertFalse(result["items"][3]["passed"])
        self.assertEqual(result["score"], 3)

    def test_missing_inputs_fail_closed(self):
        result = build_donchian_checklist(None, None, None)
        self.assertEqual(result["score"], 0)
        self.assertTrue(all(not item["passed"] for item in result["items"]))
        self.assertEqual(result["breakout_status"], "INSUFFICIENT DATA")

    def test_threshold_edges(self):
        result = build_donchian_checklist(30.0, 0.15, "UP")
        self.assertTrue(result["items"][0]["passed"])
        self.assertTrue(result["items"][1]["passed"])
        below = build_donchian_checklist(29.99, 0.149, "UP")
        self.assertFalse(below["items"][0]["passed"])
        self.assertFalse(below["items"][1]["passed"])

    def test_atr_ceiling_and_fresh_cross(self):
        # ATR% above the 0.75% crash-stress ceiling must not pass,
        # and a beyond-channel close without a fresh cross must not
        # read as a passed channel item (detector would not fire).
        hot = build_donchian_checklist(35.0, 0.80, "UP", donchian_high=6100.0, donchian_low=6050.0, close_5m=6110.0, prev_close_5m=6090.0)
        self.assertFalse(hot["items"][1]["passed"])
        self.assertTrue(hot["items"][3]["passed"])
        stale = build_donchian_checklist(35.0, 0.20, "UP", donchian_high=6100.0, donchian_low=6050.0, close_5m=6110.0, prev_close_5m=6105.0)
        self.assertFalse(stale["items"][3]["passed"])
        self.assertIn("no fresh cross", stale["items"][3]["detail"])
        self.assertEqual(stale["score"], 3)

    def test_assemble_state_keeps_regime_donchian_fields(self):
        # Regression (2026-12-22 audit): assemble_state whitelisted
        # row keys and dropped adx15/atr15_pct/trend15/donchian_*/
        # mr_alignment/regime, so the dashboard showed nulls, 0/4
        # INSUFFICIENT DATA and DEAD TAPE despite true values.
        row = _strong_row()
        row.update({
            "symbol": "SPY",
            "regime": "STRONG TREND",
            "donchian_breakout_status": "LONG BREAKOUT",
            "donchian_breakout_direction": "LONG",
            "donchian_is_breakout": True,
            "donchian_checklist": {"score": 4},
            "ttf_checklist": {"score": 1},
            "mr_alignment": {"count": 2, "aligned": False},
        })
        state = assemble_state(rows=[row], recent_alerts=[], paper={}, settings={}, ibkr={}, generated_at="t")
        out = state["symbols"]["SPY"]
        self.assertEqual(out["adx15"], 31.4)
        self.assertEqual(out["atr15_pct"], 0.262)
        self.assertEqual(out["trend15"], "UP")
        self.assertEqual(out["regime"], "STRONG TREND")
        self.assertEqual(out["donchian_high_20"], 6123.25)
        self.assertEqual(out["donchian_low_20"], 6100.0)
        self.assertEqual(out["donchian_close_5m"], 6130.0)
        self.assertEqual(out["donchian_breakout_status"], "LONG BREAKOUT")
        self.assertTrue(out["donchian_is_breakout"])
        self.assertEqual(out["donchian_checklist"], {"score": 4})
        self.assertEqual(out["mr_alignment"], {"count": 2, "aligned": False})
        self.assertIn("fresh_cross", out["donchian_channel"])

    def test_select_primary_table(self):
        self.assertEqual(select_primary_checklist("trend_only", "ACTIVE RANGING CHOP"), "donchian")
        self.assertEqual(select_primary_checklist("mr_only", "STRONG TREND"), "ttf")
        self.assertEqual(select_primary_checklist("both", "STRONG TREND"), "donchian")
        self.assertEqual(select_primary_checklist("both", "ACTIVE RANGING CHOP"), "ttf")
        self.assertEqual(select_primary_checklist("both", "DEAD TAPE"), "dual")
        self.assertEqual(select_primary_checklist("both", "TRANSITION ZONE"), "dual")
        self.assertEqual(select_primary_checklist("both", None, 35.0), "donchian")
        self.assertEqual(select_primary_checklist("both", None, 10.0), "ttf")
        self.assertEqual(select_primary_checklist("both", None), "dual")


class ThreeIndexConfluenceDisplayTests(unittest.TestCase):
    def test_builder_appends_item_only_when_required(self):
        alignment = {
            "direction": "LONG",
            "count": 2,
            "required": 3,
            "aligned": False,
            "indexes": {"MES": True, "MNQ": True, "M2K": False},
        }
        plain = build_ttf_checklist({"1": 25.0, "3": 26.0, "5": 27.0}, {}, mr_alignment=alignment)
        self.assertNotIn("three_index_confluence", [i["key"] for i in plain["items"]])
        required = build_ttf_checklist(
            {"1": 25.0, "3": 26.0, "5": 27.0},
            {},
            mr_alignment=alignment,
            require_3index_confluence=True,
        )
        item = [i for i in required["items"] if i["key"] == "three_index_confluence"][0]
        self.assertFalse(item["passed"])
        self.assertIn("MES ✓", item["detail"])
        self.assertIn("MNQ ✓", item["detail"])
        self.assertIn("M2K ✕", item["detail"])
        self.assertIn("2/3", item["detail"])
        self.assertEqual(required["score"], plain["score"])  # display item, score unchanged

    def _api_with_flag(self, rows):
        settings = _settings("both")
        settings["MR_REQUIRE_3INDEX_CONFLUENCE"] = True
        settings["mr_require_3index_confluence"] = True
        synthetic = {
            "timestamp": "2026-12-22 10:15:00 ET",
            "symbols": rows,
            "paper": {"positions": [], "fills": [], "daily_pnl": 0.0, "daily_pnl_date": "2026-12-22"},
            "recent_alerts": [],
            "active_alerts": [],
        }
        with (
            mock.patch.object(web_dashboard, "read_state", return_value=synthetic),
            mock.patch.object(web_dashboard, "load_settings", return_value=settings),
        ):
            return web_dashboard.api_state()

    def test_api_state_shows_live_alignment_when_enabled(self):
        def long_row():
            row = _row(18.0, 0.30, "DOWN")
            row["rsi"] = {"1": 25.0, "3": 26.0, "5": 27.0}
            return row

        neutral = long_row()
        neutral["rsi"] = {"1": 50.0, "3": 50.0, "5": 50.0}
        state = self._api_with_flag({"SPY": long_row(), "QQQ": long_row(), "IWM": neutral})
        ttf = state["symbols"]["QQQ"]["ttf_checklist"]
        item = [i for i in ttf["items"] if i["key"] == "three_index_confluence"][0]
        self.assertFalse(item["passed"])
        self.assertIn("2/3", item["detail"])
        self.assertIn("M2K ✕", item["detail"])
        # Flag off (default _api settings): no confluence item.
        state_off = _api("both", {"QQQ": long_row()})
        keys = [i["key"] for i in state_off["symbols"]["QQQ"]["ttf_checklist"]["items"]]
        self.assertNotIn("three_index_confluence", keys)

    def test_plain_rows_carry_alignment_and_item(self):
        alignment = {
            "direction": "LONG",
            "count": 2,
            "required": 3,
            "aligned": False,
            "indexes": {"MES": True, "MNQ": True, "M2K": False},
        }
        row = {
            "symbol": "QQQ",
            "rsi": {1: 25.0, 3: 26.0, 5: 27.0},
            "close": {1: 10000.0, 3: 10000.0, 5: 10000.0},
            "bar": {1: None, 3: None, 5: None},
            "ema9": {1: 10010.0, 3: None, 5: None},
            "mr_alignment": alignment,
            "signal": "TTF OVERSOLD",
        }
        plain = _plain_rows([row], require_3index_confluence=True)
        self.assertEqual(plain[0]["mr_alignment"]["count"], 2)
        keys = [i["key"] for i in plain[0]["ttf_checklist"]["items"]]
        self.assertIn("three_index_confluence", keys)
        plain_off = _plain_rows([row])
        self.assertNotIn(
            "three_index_confluence",
            [i["key"] for i in plain_off[0]["ttf_checklist"]["items"]],
        )


class RuntimeStateExposureTests(unittest.TestCase):
    def test_plain_rows_carry_donchian_checklist(self):
        row = {
            "symbol": "SPY",
            "rsi": {1: 25.0, 3: 26.0, 5: 27.0},
            "close": {1: 6130.0, 3: 6128.0, 5: 6125.0},
            "bar": {1: None, 3: None, 5: None},
            "ema9": {1: None, 3: None, 5: None},
            "ema50": {1: 6100.0, 3: None, 5: None},
            "ema50_1m": 6100.0,
            "ema20_5m": None,
            "ema20_slope_5m": None,
            "atr14_5m": None,
            "adx15": 31.4,
            "atr15_pct": 0.262,
            "trend15": "UP",
            "donchian_channel": {
                "high_20": 6123.25,
                "low_20": 6100.0,
                "close_5m": 6130.0,
                "prev_close_5m": 6120.0,
                "raw_breakout_direction": "LONG",
                "fresh_cross": True,
            },
            "avg_range": None,
            "trigger_range": None,
            "trigger_move": None,
            "local_symbol": "MESH7",
            "signal": "",
        }
        plain = _plain_rows([row], trend_adx_min=30.0)
        checklist = plain[0]["donchian_checklist"]
        self.assertEqual([item["label"] for item in checklist["items"]], DONCHIAN_LABELS)
        self.assertEqual(checklist["score"], 4)
        self.assertEqual(plain[0]["donchian_high_20"], 6123.25)
        self.assertEqual(plain[0]["donchian_breakout_status"], "LONG BREAKOUT")
        self.assertTrue(plain[0]["ttf_checklist"]["items"][0]["passed"])

    def test_donchian_channel_from_1m_frame(self):
        rows = []
        starts = pd.date_range("2026-12-21 14:00", periods=21, freq="5min", tz="UTC")
        for bucket, start in enumerate(starts):
            close = 100.0 + bucket
            if bucket == 20:
                close = 130.0
            for minute in range(5):
                rows.append(
                    {
                        "date": start + pd.Timedelta(minutes=minute),
                        "open": close,
                        "high": close + 1.0,
                        "low": close - 1.0,
                        "close": close,
                    }
                )
        frame = pd.DataFrame(rows)
        channel = _donchian_channel_value(frame)
        self.assertEqual(channel["high_20"], 120.0)
        self.assertEqual(channel["low_20"], 99.0)
        self.assertEqual(channel["close_5m"], 130.0)
        self.assertEqual(channel["raw_breakout_direction"], "LONG")
        self.assertTrue(channel["fresh_cross"])


class DashboardHtmlTests(unittest.TestCase):
    def test_panel_titles_toggle_and_item_labels(self):
        for fragment in (
            "DONCHIAN CONFLUENCE CHECKLIST",
            "TTF MEAN-REVERSION CHECKLIST",
            "Trend Strength: 15m ADX(14) >= 30.0",
            "Volatility Band: 15m ATR% 0.15%-0.75%",
            "15m EMA Trend Alignment",
            "5m 20-Bar Donchian Channel",
            "data-checklist-view='ttf'",
            "data-checklist-view='donchian'",
            "Donchian (T3)",
            "TTF (MR)",
            "STRONG TREND",
            "ACTIVE RANGING CHOP",
            "TRANSITION ZONE",
            "checklist_primary",
            "donchian_checklist",
        ):
            self.assertIn(fragment, TEMPLATE, fragment)

    def test_served_html_contains_panels(self):
        html = web_dashboard.index()
        self.assertIn("DONCHIAN CONFLUENCE CHECKLIST", html)
        self.assertIn("TTF MEAN-REVERSION CHECKLIST", html)
        self.assertIn("5m 20-Bar Donchian Channel", html)

    def test_card_tp2_header_shortened(self):
        self.assertIn("<span class='lab'>TP2 / RUNNER</span>", TEMPLATE)
        self.assertIn("TP2 / RUNNER", TEMPLATE)
        self.assertNotIn("TP2 (1M 50 EMA) / RUNNER", TEMPLATE)
        self.assertNotIn('esc(tp2Lab) + " / RUNNER"', TEMPLATE)


if __name__ == "__main__":
    unittest.main()
