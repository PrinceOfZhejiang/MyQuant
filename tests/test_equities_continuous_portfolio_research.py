"""Unit, mathematical optimality, and causality tests for Round-7 Continuous Portfolio Control Lab."""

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
    build_asset_specific_april_safety,
    build_continuous_optimized_weights,
    build_smooth_macro_etf_shield,
    compute_continuous_macro_state,
    estimate_causal_shrunk_covariance,
    run_walkforward_uncertainty_right_tail_extratrees,
    solve_l1_turnover_mv_qp,
)
from myquant.equities.models import train_smallcap_ml_ensemble
from myquant.equities.research import run_strategy_research
from test_equities_alternative_strategies import _build_synthetic_archive


class TestContinuousPortfolioResearchLab(unittest.TestCase):
    def test_convex_qp_constraints_anticrowding_and_l1_deadband(self) -> None:
        # 1. Anti-crowding: 3 assets with identical alpha & vol; A & B have corr=0.90, C is independent (corr=0.0)
        alpha = np.array([0.04, 0.04, 0.04], dtype=np.float64)
        vol = 0.12
        corr = np.array(
            [
                [1.0, 0.90, 0.0],
                [0.90, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        cov = corr * (vol ** 2)
        prev_w = np.zeros(3, dtype=np.float64)
        upper = np.array([0.60, 0.60, 0.60], dtype=np.float64)
        groups = np.array([0, 1, 2], dtype=np.int64)

        w_opt = solve_l1_turnover_mv_qp(
            alpha,
            cov,
            prev_w,
            upper,
            groups,
            risk_aversion=3.0,
            turnover_penalty=0.0,
            ind_cap=0.60,
            budget_cap=1.0,
        )
        # Independent stock C must receive strictly more weight than crowded pair A & B
        self.assertGreater(w_opt[2], w_opt[0] + 0.05)
        self.assertAlmostEqual(float(w_opt[0]), float(w_opt[1]), places=3)

        # 2. Hard constraints: box, disjoint industry caps, and total risk budget
        rng = np.random.default_rng(7)
        m = 30
        a_r = rng.normal(0.02, 0.015, size=m)
        z_mat = rng.normal(0.0, 0.02, size=(60, m))
        cov_r, _ = estimate_causal_shrunk_covariance(z_mat, shrinkage=0.35, horizon_scale=20.0)
        u_r = np.full(m, 0.08, dtype=np.float64)
        g_r = np.arange(m) % 5
        w_f = solve_l1_turnover_mv_qp(
            a_r,
            cov_r,
            np.zeros(m),
            u_r,
            g_r,
            risk_aversion=2.5,
            turnover_penalty=0.004,
            ind_cap=0.22,
            budget_cap=0.75,
        )
        self.assertTrue(np.all(w_f >= -1e-9))
        self.assertTrue(np.all(w_f <= u_r + 1e-6))
        self.assertLessEqual(float(np.sum(w_f)), 0.75 + 1e-5)
        for g in range(5):
            self.assertLessEqual(float(np.sum(w_f[g_r == g])), 0.22 + 1e-5)

        # 3. L1 turnover deadband: tiny alpha jitter around previous optimum should suppress turnover
        a_jitter = a_r + rng.normal(0.0, 0.002, size=m)
        w_no_pen = solve_l1_turnover_mv_qp(
            a_jitter, cov_r, w_f, u_r, g_r, risk_aversion=2.5, turnover_penalty=0.0, ind_cap=0.22, budget_cap=0.75
        )
        w_l1_pen = solve_l1_turnover_mv_qp(
            a_jitter, cov_r, w_f, u_r, g_r, risk_aversion=2.5, turnover_penalty=0.010, ind_cap=0.22, budget_cap=0.75
        )
        to_no_pen = float(np.sum(np.abs(w_no_pen - w_f)))
        to_l1_pen = float(np.sum(np.abs(w_l1_pen - w_f)))
        self.assertLess(to_l1_pen, to_no_pen * 0.50)

    def test_continuous_macro_state_and_optimizer_are_strictly_causal(self) -> None:
        rng = np.random.default_rng(19)
        n_t, n_s = 140, 40
        dates = pd.date_range("2022-01-03", periods=n_t, freq="B", tz="UTC")
        ret = rng.normal(0.0005, 0.02, size=(n_t, n_s))
        close_p = 10.0 * np.cumprod(1.0 + ret, axis=0)
        traded = np.ones((n_t, n_s), dtype=bool)
        base_mask = np.ones((n_t, n_s), dtype=bool)
        mv_rank = np.broadcast_to(np.linspace(0.02, 0.98, n_s)[None, :], (n_t, n_s)).copy()
        limit_down = ret <= -0.095
        m_bal = np.linspace(1.5e12, 1.7e12, n_t)
        m_buy = m_bal * (0.04 + rng.normal(0.0, 0.003, size=n_t))

        st1 = compute_continuous_macro_state(
            close_p, ret, traded, base_mask, mv_rank, limit_down, dates, margin_balance=m_bal, margin_buy=m_buy
        )
        cut = 90
        ret_p = ret.copy()
        ret_p[cut:] = -0.09
        close_p2 = 10.0 * np.cumprod(1.0 + ret_p, axis=0)
        ld_p = ret_p <= -0.095
        m_buy_p = m_buy.copy()
        m_buy_p[cut:] *= 0.2

        st2 = compute_continuous_macro_state(
            close_p2, ret_p, traded, base_mask, mv_rank, ld_p, dates, margin_balance=m_bal, margin_buy=m_buy_p
        )
        for k in ("health_smooth", "risk_budget", "offense_weight"):
            np.testing.assert_allclose(st1[k][:cut], st2[k][:cut], atol=1e-12)
        # Crash after cut must smoothly contract risk budget below pre-crash normal level
        self.assertLess(float(np.mean(st2["risk_budget"][cut + 10 :])), float(np.mean(st1["risk_budget"][cut + 10 :])))

        # Optimizer causality check
        score = rng.normal(0.0, 1.0, size=(n_t, n_s))
        sw_l1 = np.array([f"IND_{i % 6}" for i in range(n_s)])
        w1 = build_continuous_optimized_weights(
            score,
            ret,
            traded,
            base_mask,
            base_mask,
            sw_l1,
            risk_budget=st1["risk_budget"],
            risk_aversion_series=np.full(n_t, 2.5),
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
            risk_budget=st2["risk_budget"],
            risk_aversion_series=np.full(n_t, 2.5),
            candidate_pool_k=25,
        )
        np.testing.assert_allclose(w1[:cut], w2[:cut], atol=1e-12)

    def test_uncertainty_extratrees_matches_production_probit_bit_for_bit(self) -> None:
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
        unc_out = run_walkforward_uncertainty_right_tail_extratrees(
            X, mask, mask, tgts, vol20, dates, cfg, min_train_end=160, min_daily_obs=60, min_groups=12, verbose=False
        )
        np.testing.assert_allclose(unc_out["prod_probit"], prod_scores["probit_ensemble"], equal_nan=True, atol=1e-10)
        valid_u = np.isfinite(unc_out["uncertainty"])
        self.assertTrue(np.any(valid_u))
        self.assertTrue(np.all(unc_out["uncertainty"][valid_u] >= 0.0))

    def test_april_safety_and_smooth_etf_shield(self) -> None:
        dates = pd.date_range("2023-03-20", periods=40, freq="B", tz="UTC")
        n_t, n_s = len(dates), 20
        pool = np.ones((n_t, n_s), dtype=bool)
        # Stock 0 has top quality; stock 1 is a landmine; stock 2 has bottom quality
        prof = np.broadcast_to(np.linspace(1.0, 10.0, n_s)[None, :], (n_t, n_s)).copy()
        prof[:, 0] = 20.0
        prof[:, 2] = -5.0
        lm = np.zeros((n_t, n_s), dtype=bool)
        lm[:, 1] = True
        distress = np.zeros((n_t, n_s), dtype=bool)

        ap_int, safety = build_asset_specific_april_safety(
            dates, pool, {"pit_roe_chg_yoy": prof}, {"pit_prof_streak": prof}, lm, distress
        )
        self.assertEqual(float(ap_int[0]), 0.0)
        self.assertTrue(np.any((ap_int > 0.0) & (ap_int < 1.0)))  # Smooth ramp in late March / early May
        self.assertTrue(np.any(ap_int == 1.0))  # Full intensity in April
        np.testing.assert_allclose(safety[:, 1], 0.0, atol=1e-12)
        self.assertGreater(float(safety[10, 0]), 0.8)
        self.assertEqual(float(safety[10, 2]), 0.0)

        # Smooth ETF shield weights always sum to 1.0 and stay non-negative
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eq_dir, etf_dir = _build_synthetic_archive(root, n_t=140, n_s=50, seed=41)
            d_etf = pd.date_range("2022-01-03", periods=140, freq="B", tz="UTC")
            cfg = SmallCapMLConfig(equity_data_dir=eq_dir, macro_etf_dir=etf_dir)
            sh_ret, sh_w, ann_to = build_smooth_macro_etf_shield(d_etf, cfg)
            self.assertEqual(len(sh_ret), 140)
            self.assertTrue(np.all(sh_w.to_numpy() >= -1e-12))
            np.testing.assert_allclose(sh_w.sum(axis=1).to_numpy(), np.ones(140), atol=1e-6)
            self.assertGreaterEqual(ann_to, 0.0)

    def test_end_to_end_default_full_suite_runs_continuous_lab_and_exports_handoff(self) -> None:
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
            report = run_strategy_research(cfg, suite="full", output_dir=out_dir, verbose=False)
            self.assertTrue(report["meta"]["continuous_portfolio_lab"])
            cont = report["continuous_portfolio_lab"]
            self.assertEqual(len(cont["ablation_ladder"]), len(ABLATION_LADDER_SPECS))
            self.assertEqual(len(cont["portfolio_structure_audit"]), len(ABLATION_LADDER_SPECS))
            self.assertEqual(len(cont["trade_profit_profiles"]), len(ABLATION_LADDER_SPECS))
            self.assertEqual(len(cont["shield_comparison"]), 2)
            self.assertGreaterEqual(len(cont["plateau_audit"]), 1)

            for fname in (
                "ai_handoff_report.md",
                "ai_handoff_report.json",
                "continuous_ablation_ladder.csv",
                "continuous_portfolio_structure.csv",
                "continuous_trade_profiles.csv",
                "continuous_shield_comparison.csv",
                "continuous_stress_showdown.csv",
                "continuous_plateau_audit.csv",
                "continuous_crisis_windows.csv",
                "continuous_yearly_with_shield.csv",
                "continuous_yearly_zero_cash.csv",
            ):
                self.assertTrue((out_dir / fname).exists(), f"Missing output file: {fname}")

            md = (out_dir / "ai_handoff_report.md").read_text(encoding="utf-8")
            self.assertIn("[AI_HANDOFF_BEGIN]", md)
            self.assertIn("[AI_HANDOFF_END]", md)
            self.assertIn("Continuous Portfolio Control Ablation Ladder", md)
            self.assertIn("Rigidity & Factor-Crowding Forensic Audit", md)
            self.assertIn("Parameter Neighborhood Plateau Audit", md)
            self.assertIn("step6b_full_continuous_dual_cap8", md)
            parsed = json.loads((out_dir / "ai_handoff_report.json").read_text(encoding="utf-8"))
            self.assertEqual(
                parsed["continuous_portfolio_lab"]["meta"]["n_ablation_variants"],
                len(ABLATION_LADDER_SPECS),
            )


if __name__ == "__main__":
    unittest.main()
