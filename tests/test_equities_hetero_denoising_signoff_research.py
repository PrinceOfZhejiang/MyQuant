"""Unit, mathematical, causality, and end-to-end tests for Round-11 Hetero Denoising Sign-Off Lab."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from myquant.equities.config import SmallCapMLConfig
from myquant.equities.denoising_research import run_walkforward_denoised_tree_model
from myquant.equities.hetero_denoising_signoff_research import (
    HETERO_SIGNOFF_SPECS,
    build_uncertainty_controlled_weights,
    compute_causal_5d_return,
    run_walkforward_seed_tracked_tree_family,
)
from myquant.equities.research import run_strategy_research
from test_equities_alternative_strategies import _build_synthetic_archive


class TestHeteroDenoisingSignOffLab(unittest.TestCase):
    def test_seed_tracked_tree_family_matches_round10_and_is_strictly_causal(self) -> None:
        rng = np.random.default_rng(41)
        n_t, n_s, n_f = 210, 70, 12
        dates = pd.date_range("2022-01-03", periods=n_t, freq="B", tz="UTC")
        X = rng.normal(0.0, 1.0, size=(n_t, n_s, n_f)).astype(np.float32)
        mask = np.ones((n_t, n_s), dtype=bool)
        tgts = {h: rng.normal(0.0, 0.08, size=(n_t, n_s)) for h in (10, 20, 40)}
        cfg = SmallCapMLConfig(train_window=160, n_seeds=2, num_threads=2, et_n_rounds=10, et_min_data_in_leaf=20)

        sc_r10, dis_r10 = run_walkforward_denoised_tree_model(
            X, mask, mask, tgts, dates, cfg,
            extra_trees=True, embargo_extra=2, n_seeds=2,
            min_train_end=100, min_daily_obs=30, min_groups=5,
            seed_offset=907, track_disagreement=True, verbose=False,
        )
        sc_r11, seed_list, dis_r11 = run_walkforward_seed_tracked_tree_family(
            X, mask, mask, tgts, dates, cfg,
            extra_trees=True, embargo_extra=2, n_seeds=2,
            min_train_end=100, min_daily_obs=30, min_groups=5,
            seed_offset=907, track_disagreement=True, verbose=False,
        )
        # Bit-exact match with Round-10 ensemble score & disagreement matrix
        np.testing.assert_allclose(sc_r11, sc_r10, equal_nan=True, atol=1e-10)
        assert dis_r10 is not None and dis_r11 is not None
        np.testing.assert_allclose(dis_r11, dis_r10, equal_nan=True, atol=1e-10)
        self.assertEqual(len(seed_list), 2)

        # Strict causality: perturbing future targets after cut must not change scores before cut
        cut = 160
        tgts_p = {h: v.copy() for h, v in tgts.items()}
        for h in tgts_p:
            tgts_p[h][cut:] = 0.60
        sc_p, seed_list_p, dis_p = run_walkforward_seed_tracked_tree_family(
            X, mask, mask, tgts_p, dates, cfg,
            extra_trees=True, embargo_extra=2, n_seeds=2,
            min_train_end=100, min_daily_obs=30, min_groups=5,
            seed_offset=907, track_disagreement=True, verbose=False,
        )
        np.testing.assert_allclose(sc_r11[:cut], sc_p[:cut], equal_nan=True, atol=1e-10)
        assert dis_p is not None
        np.testing.assert_allclose(dis_r11[:cut], dis_p[:cut], equal_nan=True, atol=1e-10)
        for s0, s1 in zip(seed_list, seed_list_p):
            np.testing.assert_allclose(s0[:cut], s1[:cut], equal_nan=True, atol=1e-6)

    def test_uncertainty_shrink_and_chase_guards_behave_as_designed(self) -> None:
        rng = np.random.default_rng(7)
        n_t, n_s = 25, 30
        ret = rng.normal(0.0, 0.015, size=(n_t, n_s))
        traded = np.ones((n_t, n_s), dtype=bool)
        entry_mask = np.ones((n_t, n_s), dtype=bool)
        hold_mask = np.ones((n_t, n_s), dtype=bool)
        sw_l1 = np.array([f"IND_{i % 6}" for i in range(n_s)])
        budget = np.ones(n_t, dtype=np.float64)

        # 22 competing high-score stocks (22 * 0.08 = 1.76 > 1.0 budget); stock 0 has huge disagreement vs stock 1 zero
        score = np.full((n_t, n_s), 0.2, dtype=np.float64)
        score[:, :22] = 1.8
        seed_d = np.full((n_t, n_s), 0.2, dtype=np.float64)
        seed_d[:, 0] = 2.5
        seed_d[:, 1] = 0.0

        w_unc = build_uncertainty_controlled_weights(
            score, ret, traded, entry_mask, hold_mask, sw_l1,
            risk_budget=budget, seed_disagree=seed_d, seed_disagree_coef=0.50,
            max_stock_weight=0.08, candidate_pool_k=30,
        )
        self.assertGreater(float(w_unc[-1, 1]), float(w_unc[-1, 0]))
        self.assertLessEqual(float(np.sum(w_unc[-1])), 1.0 + 1e-6)

        # Chase guard test: stock 0 already held at t=5 surges +25% at t=6; stock 2 (not held) also surges +25%
        score_c = np.full((n_t, n_s), 0.1, dtype=np.float64)
        score_c[:, 0] = 2.2
        score_c[:, 3:22] = 1.8
        score_c[6:, 2] = 2.2  # surges right when it becomes attractive
        ret5 = np.zeros((n_t, n_s), dtype=np.float64)
        ret5[6:, 0] = 0.25
        ret5[6:, 2] = 0.25

        w_hard = build_uncertainty_controlled_weights(
            score_c, ret, traded, entry_mask, hold_mask, sw_l1,
            risk_budget=budget, ret5=ret5, chase_mode="hard", chase_hard_thresh=0.15,
            max_stock_weight=0.08, candidate_pool_k=30,
        )
        # Existing held winner (stock 0) is NOT force-sold; non-held surging stock 2 is blocked from entry
        self.assertGreater(float(w_hard[6, 0]), 0.02)
        self.assertAlmostEqual(float(w_hard[6, 2]), 0.0, places=6)

        w_soft = build_uncertainty_controlled_weights(
            score_c, ret, traded, entry_mask, hold_mask, sw_l1,
            risk_budget=budget, ret5=ret5, chase_mode="soft", chase_soft_start=0.10, chase_soft_slope=4.0,
            max_stock_weight=0.08, candidate_pool_k=30,
        )
        # Smooth chase discount spares existing held winner (stock 0) while penalizing new-entry chaser (stock 2)
        self.assertGreater(float(w_soft[6, 0]), float(w_soft[6, 2]))

        # Causal 5-day return check
        close_p = np.ones((10, 1), dtype=np.float64)
        close_p[5:, 0] = 1.20
        r5_calc = compute_causal_5d_return(close_p, np.ones_like(close_p, dtype=bool))
        self.assertTrue(np.isnan(r5_calc[4, 0]))
        self.assertAlmostEqual(float(r5_calc[5, 0]), 0.20, places=6)

    def test_end_to_end_default_full_suite_runs_round11_hetero_signoff_lab(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eq_dir, etf_dir = _build_synthetic_archive(root, n_t=210, n_s=90, seed=157)
            out_dir = root / "out"
            cfg = SmallCapMLConfig(
                equity_data_dir=eq_dir,
                macro_etf_dir=etf_dir,
                eval_start="2022-01-03",
                is_end="2022-07-31",
                train_window=160,
                n_seeds=2,
                num_threads=2,
                et_n_rounds=10,
                et_min_data_in_leaf=20,
                lgbm_n_rounds=10,
                lgbm_min_data_in_leaf=20,
            )
            report = run_strategy_research(cfg, suite="hetero_signoff", output_dir=out_dir, verbose=False)
            self.assertTrue(report["meta"]["hetero_signoff_lab"])
            hs = report["hetero_signoff_lab"]
            self.assertEqual(hs["meta"]["round"], 11)
            self.assertEqual(len(hs["ablation_ladder"]), len(HETERO_SIGNOFF_SPECS))
            self.assertEqual(len(hs["structure_and_trade_audit"]), len(HETERO_SIGNOFF_SPECS))
            self.assertGreaterEqual(len(hs["losing_trade_forensics_comparison"]), 12)
            self.assertGreaterEqual(len(hs["shield_debubbling_audit"]), 12)
            self.assertGreaterEqual(len(hs["capacity_slippage_grid"]), 16)
            self.assertGreaterEqual(len(hs["parameter_plateau_audit"]), 9)
            self.assertGreaterEqual(len(hs["seed_and_monthly_stability"]), 6)

            for fname in (
                "ai_handoff_report.md",
                "ai_handoff_report.json",
                "hetero_signoff_ablation.csv",
                "hetero_signoff_structure_trade.csv",
                "hetero_signoff_forensics.csv",
                "hetero_signoff_shield_debubbling.csv",
                "hetero_signoff_capacity_slippage.csv",
                "hetero_signoff_plateau.csv",
                "hetero_signoff_seed_stability.csv",
                "hetero_signoff_crisis_windows.csv",
                "hetero_signoff_yearly_with_shield.csv",
                "hetero_signoff_yearly_zero_cash.csv",
            ):
                self.assertTrue((out_dir / fname).exists(), f"Missing output file: {fname}")

            md = (out_dir / "ai_handoff_report.md").read_text(encoding="utf-8")
            self.assertIn("[AI_HANDOFF_BEGIN]", md)
            self.assertIn("[AI_HANDOFF_END]", md)
            self.assertIn("Heterogeneous Denoising & Uncertainty Control Scorecard", md)
            self.assertIn("Losing-Trade Forensics Before vs After", md)
            self.assertIn("Macro ETF Shield De-Bubbling Audit", md)
            self.assertIn("hetero_et65_lgbm35", md)
            self.assertIn("hetero_joint_disagree_shrink", md)
            self.assertIn("hetero_chase_5d_soft_discount", md)
            parsed = json.loads((out_dir / "ai_handoff_report.json").read_text(encoding="utf-8"))
            self.assertEqual(parsed["hetero_signoff_lab"]["meta"]["round"], 11)


if __name__ == "__main__":
    unittest.main()
