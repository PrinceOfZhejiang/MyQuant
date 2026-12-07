"""Unit and causality tests for the Round-3 Full-Throttle Dynamic Relay & Off-Day Audit Lab."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from myquant.equities.config import SmallCapMLConfig
from myquant.equities.macro_shield import DOMESTIC_MACRO_ETFS
from myquant.equities.relay_research import (
    RELAY_VARIANT_SPECS,
    audit_off_day_regimes,
    build_relay_state_and_weights,
    simulate_pure_macro_shields,
)
from myquant.equities.research import run_strategy_research
from test_equities_alternative_strategies import _build_synthetic_archive


class TestRelayResearchLab(unittest.TestCase):
    def test_relay_state_machine_never_dilutes_smallcap_and_is_strictly_causal(self) -> None:
        n_t, n_s = 30, 10
        w_sc = np.zeros((n_t, n_s), dtype=np.float64)
        w_sc[:, :5] = 0.20
        w_ml = np.zeros((n_t, n_s), dtype=np.float64)
        w_ml[:, 5:] = 0.20

        sc_active = np.zeros(n_t, dtype=bool)
        sc_active[:5] = True
        sc_active[18:22] = True
        is_april = np.zeros(n_t, dtype=bool)
        is_april[5:10] = True
        is_bear = np.zeros(n_t, dtype=bool)
        is_bear[10:18] = True
        is_frozen = np.zeros(n_t, dtype=bool)
        is_frozen[22:] = True
        ml_60 = np.ones(n_t, dtype=bool)
        ml_60[14:18] = False
        ml_120 = np.ones(n_t, dtype=bool)

        w_c, sc_s, ml_s = build_relay_state_and_weights(
            w_sc,
            w_ml,
            sc_active,
            is_april,
            is_bear,
            is_frozen,
            ml_60,
            ml_120,
            relay_mode="full_adaptive_half_frozen",
            ml_dwell_days=3,
        )
        # Small-Cap active days must receive 100% SC and 0% ML
        np.testing.assert_array_equal(sc_s[sc_active], np.ones(int(np.sum(sc_active))))
        np.testing.assert_array_equal(ml_s[sc_active], np.zeros(int(np.sum(sc_active))))
        # April healthy days receive 100% ML
        np.testing.assert_array_equal(ml_s[5:10], np.ones(5))
        # Frozen-liquidity healthy days receive 50% ML
        np.testing.assert_array_equal(ml_s[22:], np.full(8, 0.5))
        # Weight matrix strictly matches scales
        np.testing.assert_allclose(w_c[0, :5], 0.20)
        np.testing.assert_allclose(w_c[0, 5:], 0.0)
        np.testing.assert_allclose(w_c[6, 5:], 0.20)

        # Future perturbation after cut=12 must not change outputs on days < 12
        ml_60_p = ml_60.copy()
        ml_60_p[12:] = False
        sc_active_p = sc_active.copy()
        sc_active_p[12:] = True
        _, sc_sp, ml_sp = build_relay_state_and_weights(
            w_sc,
            w_ml,
            sc_active_p,
            is_april,
            is_bear,
            is_frozen,
            ml_60_p,
            ml_120,
            relay_mode="full_adaptive",
            ml_dwell_days=3,
        )
        _, sc_s0, ml_s0 = build_relay_state_and_weights(
            w_sc,
            w_ml,
            sc_active,
            is_april,
            is_bear,
            is_frozen,
            ml_60,
            ml_120,
            relay_mode="full_adaptive",
            ml_dwell_days=3,
        )
        np.testing.assert_array_equal(sc_s0[:12], sc_sp[:12])
        np.testing.assert_array_equal(ml_s0[:12], ml_sp[:12])

    def test_pure_macro_shields_all_5_are_strictly_causal(self) -> None:
        rng = np.random.default_rng(13)
        n_t = 180
        cut = 120
        dates = pd.date_range("2022-01-03", periods=n_t, freq="B", tz="UTC")
        cols = list(DOMESTIC_MACRO_ETFS.keys())
        ret_tr = pd.DataFrame(rng.normal(0.0002, 0.005, size=(n_t, len(cols))), index=dates, columns=cols)
        elig = pd.DataFrame(True, index=dates, columns=cols)
        old_sh = rng.normal(0.0002, 0.004, size=n_t)

        ret_tr_p = ret_tr.copy()
        ret_tr_p.iloc[cut:] = -0.04
        old_sh_p = old_sh.copy()
        old_sh_p[cut:] = -0.05

        s1 = simulate_pure_macro_shields(dates, ret_tr, ret_tr, elig, old_sh, cost_bps=5.0)
        s2 = simulate_pure_macro_shields(dates, ret_tr_p, ret_tr_p, elig, old_sh_p, cost_bps=5.0)
        self.assertEqual(set(s1.keys()), {"old_shield", "pure_cash", "aw_3q_rp", "aw_3q_erc", "blend_aw3q_old"})
        for k in s1:
            np.testing.assert_allclose(s1[k][:cut], s2[k][:cut], atol=1e-12, err_msg=f"Lookahead in shield {k}")

    def test_off_day_forensic_audit_partitions_all_off_days_mutually_exclusively(self) -> None:
        n = 100
        sc_act = np.zeros(n, dtype=bool)
        sc_act[:40] = True
        is_apr = np.zeros(n, dtype=bool)
        is_apr[40:55] = True
        bear_eff = np.zeros(n, dtype=bool)
        bear_eff[55:85] = True
        frozen_eff = np.zeros(n, dtype=bool)
        frozen_eff[85:100] = True
        ml_60 = np.zeros(n, dtype=bool)
        ml_60[55:70] = True

        rows = audit_off_day_regimes(
            is_apr,
            bear_eff,
            frozen_eff,
            sc_act,
            ml_60,
            {"cash": np.full(n, 0.0001), "ml": np.full(n, 0.001)},
        )
        by_b = {r["bucket"]: r["days"] for r in rows}
        self.assertEqual(by_b["ALL_SC_OFF_DAYS"], 60)
        self.assertEqual(
            by_b["1_APRIL_SHIELD"]
            + by_b["2_FROZEN_LIQ_SHIELD"]
            + by_b["3_BEAR_STYLE_DIVERGENCE (ML>=MA60)"]
            + by_b["4_BEAR_SYSTEMIC_BOTH (ML<MA60)"],
            60,
        )
        self.assertEqual(by_b["REF_SC_ACTIVE_DAYS"], 40)

    def test_end_to_end_default_full_suite_runs_relay_lab_and_exports_handoff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eq_dir, etf_dir = _build_synthetic_archive(root, n_t=210, n_s=100, seed=88)
            out_dir = root / "out"
            cfg = SmallCapMLConfig(
                equity_data_dir=eq_dir,
                macro_etf_dir=etf_dir,
                eval_start="2022-01-03",
                is_end="2022-07-31",
                train_window=160,
                n_seeds=1,
                num_threads=2,
            )
            # Default Kaggle Run-All path: suite="full" -> Round-3 Full-Throttle Dynamic Relay Lab
            report = run_strategy_research(cfg, suite="full", output_dir=out_dir, verbose=False)
            self.assertTrue(report["meta"]["relay_lab"])
            rl = report["relay_lab"]
            self.assertEqual(len(rl["off_day_forensic_audit"]), 6)
            self.assertEqual(len(rl["relay_scorecard"]), len(RELAY_VARIANT_SPECS))
            self.assertEqual(len(rl["relay_friction_audit"]), len(RELAY_VARIANT_SPECS))
            self.assertEqual(len(rl["relay_yearly_returns"]), len(RELAY_VARIANT_SPECS))

            for fname in (
                "ai_handoff_report.md",
                "ai_handoff_report.json",
                "relay_off_day_audit.csv",
                "relay_scorecard.csv",
                "relay_friction_audit.csv",
                "relay_yearly_returns.csv",
            ):
                self.assertTrue((out_dir / fname).exists(), f"Missing output file: {fname}")

            md = (out_dir / "ai_handoff_report.md").read_text(encoding="utf-8")
            self.assertIn("[AI_HANDOFF_BEGIN]", md)
            self.assertIn("[AI_HANDOFF_END]", md)
            self.assertIn("Small-Cap Off-Day Forensic Audit", md)
            self.assertIn("Full-Throttle Dynamic Relay & Shield Upgrade Scorecard", md)
            self.assertIn("02_pure_cash_money_market", md)
            self.assertIn("10_relay_full_adaptive__aw3q", md)
            parsed = json.loads((out_dir / "ai_handoff_report.json").read_text(encoding="utf-8"))
            self.assertEqual(parsed["relay_lab"]["meta"]["n_variants"], 12)


if __name__ == "__main__":
    unittest.main()
