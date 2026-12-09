"""Unit, mathematical optimality, and causality tests for Round-9 Sign-Off Audit Lab."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from myquant.equities.config import SmallCapMLConfig
from myquant.equities.continuous_portfolio_research import (
    ABLATION_LADDER_SPECS,
    build_continuous_optimized_weights,
    build_smooth_macro_etf_shield_full,
    compute_monthly_and_underwater_profile,
    compute_pure_ramp_and_market_stress,
    estimate_causal_shrunk_covariance,
    run_walkforward_seed_tracked_right_tail_extratrees,
    solve_l1_turnover_mv_qp,
)
from myquant.equities.models import train_smallcap_ml_ensemble
from myquant.equities.research import run_strategy_research
from test_equities_alternative_strategies import _build_synthetic_archive


class TestContinuousPortfolioResearchLab(unittest.TestCase):
    def test_convex_qp_constraints_anticrowding_and_vol_damping(self) -> None:
        # 1. Anti-crowding: A & B have corr=0.90, C is independent (corr=0.0)
        alpha = np.array([0.04, 0.04, 0.04], dtype=np.float64)
        vol = 0.12
        corr = np.array([[1.0, 0.90, 0.0], [0.90, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        cov = corr * (vol ** 2)
        w_opt = solve_l1_turnover_mv_qp(
            alpha,
            cov,
            np.zeros(3),
            np.full(3, 0.60),
            np.array([0, 1, 2]),
            risk_aversion=3.0,
            turnover_penalty=0.0,
            ind_cap=0.60,
            budget_cap=1.0,
        )
        self.assertGreater(w_opt[2], w_opt[0] + 0.05)

        # 2. Volatility damping monotonicity (beta=1.0 -> 0.5 -> 0.0)
        rng = np.random.default_rng(13)
        r_mat = np.column_stack([rng.normal(0.0, 0.015, size=60), rng.normal(0.0, 0.045, size=60)])
        cov_full, _ = estimate_causal_shrunk_covariance(r_mat, shrinkage=0.2, vol_beta=1.0, horizon_scale=20.0)
        cov_damp, _ = estimate_causal_shrunk_covariance(r_mat, shrinkage=0.2, vol_beta=0.5, horizon_scale=20.0)
        cov_pure, _ = estimate_causal_shrunk_covariance(r_mat, shrinkage=0.2, vol_beta=0.0, horizon_scale=20.0)
        self.assertGreater(cov_full[1, 1] / cov_full[0, 0], cov_damp[1, 1] / cov_damp[0, 0])
        self.assertGreater(cov_damp[1, 1] / cov_damp[0, 0], cov_pure[1, 1] / cov_pure[0, 0])

        # 3. Hard constraints (box, industry, budget)
        m = 30
        a_r = rng.normal(0.02, 0.015, size=m)
        cov_r, _ = estimate_causal_shrunk_covariance(rng.normal(0.0, 0.02, size=(60, m)), vol_beta=0.5)
        u_r = np.full(m, 0.08, dtype=np.float64)
        g_r = np.arange(m) % 5
        w_f = solve_l1_turnover_mv_qp(
            a_r, cov_r, np.zeros(m), u_r, g_r, risk_aversion=1.6, turnover_penalty=0.0105, ind_cap=0.22, budget_cap=0.75
        )
        self.assertTrue(np.all(w_f >= -1e-9))
        self.assertTrue(np.all(w_f <= u_r + 1e-6))
        self.assertLessEqual(float(np.sum(w_f)), 0.75 + 1e-5)
        for g in range(5):
            self.assertLessEqual(float(np.sum(w_f[g_r == g])), 0.22 + 1e-5)

    def test_pure_ramp_and_market_stress_are_causal_and_exact(self) -> None:
        rng = np.random.default_rng(19)
        n_t, n_s = 120, 40
        dates = pd.date_range("2022-01-03", periods=n_t, freq="B", tz="UTC")
        ret = rng.normal(0.0005, 0.018, size=(n_t, n_s))
        close_p = 10.0 * np.cumprod(1.0 + ret, axis=0)
        traded = np.ones((n_t, n_s), dtype=bool)
        base_mask = np.ones((n_t, n_s), dtype=bool)
        mv_rank = np.broadcast_to(np.linspace(0.02, 0.98, n_s)[None, :], (n_t, n_s)).copy()
        limit_down = np.zeros((n_t, n_s), dtype=bool)

        binary_scale = np.ones(n_t, dtype=np.float64)
        binary_scale[50:60] = 0.0
        fast_exit = np.zeros(n_t, dtype=bool)

        st1 = compute_pure_ramp_and_market_stress(
            close_p, ret, traded, base_mask, mv_rank, limit_down, dates, binary_scale=binary_scale, bear_fast_exit=fast_exit
        )
        # Normal transition 1.0 -> 0.0 ramps cleanly: day 50 = 0.40, day 51 = 0.0
        self.assertAlmostEqual(float(st1["pure_ramp_budget"][49]), 1.0, places=6)
        self.assertAlmostEqual(float(st1["pure_ramp_budget"][50]), 0.40, places=6)
        self.assertAlmostEqual(float(st1["pure_ramp_budget"][51]), 0.0, places=6)
        # Re-entry 0.0 -> 1.0 without fast ignition ramps cleanly: day 60 = 0.60, day 61 = 1.0
        self.assertAlmostEqual(float(st1["pure_ramp_budget"][60]), 0.60, places=6)
        self.assertAlmostEqual(float(st1["pure_ramp_budget"][61]), 1.0, places=6)

        # Strict causality: perturbing future after cut=80 must not alter [0:80]
        cut = 80
        ret_p = ret.copy()
        ret_p[cut:] = -0.09
        close_p2 = 10.0 * np.cumprod(1.0 + ret_p, axis=0)
        st2 = compute_pure_ramp_and_market_stress(
            close_p2, ret_p, traded, base_mask, mv_rank, ret_p <= -0.095, dates, binary_scale=binary_scale, bear_fast_exit=fast_exit
        )
        np.testing.assert_allclose(st1["market_stress"][:cut], st2["market_stress"][:cut], atol=1e-12)
        self.assertGreater(float(np.mean(st2["market_stress"][cut + 5 :])), float(np.mean(st1["market_stress"][cut + 5 :])))

        # Optimizer causality check with dynamic gamma
        score = rng.normal(0.0, 1.0, size=(n_t, n_s))
        sw_l1 = np.array([f"IND_{i % 6}" for i in range(n_s)])
        w1 = build_continuous_optimized_weights(
            score,
            ret,
            traded,
            base_mask,
            base_mask,
            sw_l1,
            risk_budget=st1["pure_ramp_budget"],
            risk_aversion_series=1.15 + 1.30 * st1["market_stress"],
            candidate_pool_k=25,
        )
        score_p = score.copy()
        score_p[cut:] = -score_p[cut:]
        w2 = build_continuous_optimized_weights(
            score_p,
            ret_p,
            traded,
            base_mask,
            base_mask,
            sw_l1,
            risk_budget=st2["pure_ramp_budget"],
            risk_aversion_series=1.15 + 1.30 * st2["market_stress"],
            candidate_pool_k=25,
        )
        np.testing.assert_allclose(w1[:cut], w2[:cut], atol=1e-12)

    def test_seed_tracked_extratrees_matches_production_bit_for_bit(self) -> None:
        rng = np.random.default_rng(31)
        n_t, n_s, n_f = 200, 70, 8
        dates = pd.date_range("2022-01-03", periods=n_t, freq="B", tz="UTC")
        X = rng.normal(0.0, 1.0, size=(n_t, n_s, n_f)).astype(np.float32)
        mask = np.ones((n_t, n_s), dtype=bool)
        vol20 = np.full((n_t, n_s), 0.025, dtype=np.float64)
        tgts = {h: rng.normal(0.0, 0.08, size=(n_t, n_s)) for h in (10, 20, 40)}
        cfg = SmallCapMLConfig(
            train_window=160,
            n_seeds=2,
            num_threads=2,
            et_n_rounds=12,
            et_min_data_in_leaf=20,
        )
        prod_scores = train_smallcap_ml_ensemble(X, mask, tgts, vol20, dates, cfg, verbose=False)
        trk_out = run_walkforward_seed_tracked_right_tail_extratrees(
            X, mask, mask, tgts, vol20, dates, cfg, min_train_end=160, min_daily_obs=60, min_groups=12, verbose=False
        )
        np.testing.assert_allclose(trk_out["prod_probit"], prod_scores["probit_ensemble"], equal_nan=True, atol=1e-10)
        self.assertEqual(len(trk_out["seed_probits"]), 2)

    def test_monthly_underwater_profile_and_smooth_shield(self) -> None:
        dates = pd.date_range("2023-01-02", periods=50, freq="B", tz="UTC")
        r = pd.Series(np.full(50, 0.01, dtype=np.float64), index=dates)
        r.iloc[10] = -0.10
        prof = compute_monthly_and_underwater_profile(r, ref_rets=r)
        self.assertGreaterEqual(prof["max_underwater_days"], 10)
        self.assertAlmostEqual(prof["daily_corr_vs_prod"], 1.0, places=3)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eq_dir, etf_dir = _build_synthetic_archive(root, n_t=140, n_s=50, seed=41)
            d_etf = pd.date_range("2022-01-03", periods=140, freq="B", tz="UTC")
            cfg = SmallCapMLConfig(equity_data_dir=eq_dir, macro_etf_dir=etf_dir)
            sh_ret, sh_w, ann_to = build_smooth_macro_etf_shield_full(d_etf, cfg)
            self.assertEqual(len(sh_ret), 140)
            self.assertTrue(np.all(sh_w.to_numpy() >= -1e-12))
            np.testing.assert_allclose(sh_w.sum(axis=1).to_numpy(), np.ones(140), atol=1e-6)
            self.assertGreaterEqual(ann_to, 0.0)

    def test_end_to_end_default_full_suite_runs_round9_signoff_and_exports_handoff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eq_dir, etf_dir = _build_synthetic_archive(root, n_t=210, n_s=90, seed=137)
            out_dir = root / "out"
            cfg = SmallCapMLConfig(
                equity_data_dir=eq_dir,
                macro_etf_dir=etf_dir,
                eval_start="2022-01-03",
                is_end="2022-07-31",
                train_window=160,
                n_seeds=1,
                num_threads=2,
                et_n_rounds=15,
                et_min_data_in_leaf=20,
            )
            report = run_strategy_research(cfg, suite="continuous_portfolio", output_dir=out_dir, verbose=False)
            self.assertTrue(report["meta"]["continuous_portfolio_lab"])
            cont = report["continuous_portfolio_lab"]
            self.assertEqual(cont["meta"]["round"], 9)
            self.assertEqual(len(cont["ablation_ladder"]), len(ABLATION_LADDER_SPECS))
            self.assertEqual(len(cont["shield_debubble_audit"]), 6 * len(set(["prod_baseline", "champ_b050_k105", cont["meta"]["is_selected_champion"]])))
            self.assertEqual(len(cont["capacity_friction_grid"]), 16)
            self.assertGreaterEqual(len(cont["seed_monthly_underwater_audit"]), 6)

            md = (out_dir / "ai_handoff_report.md").read_text(encoding="utf-8")
            self.assertIn("[AI_HANDOFF_BEGIN]", md)
            self.assertIn("[AI_HANDOFF_END]", md)
            self.assertIn("Macro ETF Shield De-Bubbling Audit", md)
            self.assertIn("Institutional Capital Capacity", md)
            self.assertIn("Per-Seed Stability", md)
            self.assertIn("champ_b050_k105", md)
            self.assertIn("refine_dyn_gamma", md)
            parsed = json.loads((out_dir / "ai_handoff_report.json").read_text(encoding="utf-8"))
            self.assertEqual(parsed["continuous_portfolio_lab"]["meta"]["round"], 9)


if __name__ == "__main__":
    unittest.main()
