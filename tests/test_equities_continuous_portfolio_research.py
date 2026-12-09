"""Unit, mathematical optimality, and causality tests for Round-8 Continuous Portfolio Control Lab."""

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
    compute_smooth_macro_regimes,
    estimate_causal_shrunk_covariance,
    run_walkforward_decomposed_right_tail_extratrees,
    solve_l1_turnover_mv_qp,
)
from myquant.equities.macro_shield import compute_bear_regime, compute_liquidity_regime_signals
from myquant.equities.models import train_smallcap_ml_ensemble
from myquant.equities.research import run_strategy_research
from test_equities_alternative_strategies import _build_synthetic_archive


class TestContinuousPortfolioResearchLab(unittest.TestCase):
    def test_convex_qp_constraints_anticrowding_and_vectorized_l1_deadband(self) -> None:
        # 1. Anti-crowding: A & B have corr=0.90, C is independent (corr=0.0)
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
            alpha, cov, prev_w, upper, groups, risk_aversion=3.0, turnover_penalty=0.0, ind_cap=0.60, budget_cap=1.0
        )
        self.assertGreater(w_opt[2], w_opt[0] + 0.05)
        self.assertAlmostEqual(float(w_opt[0]), float(w_opt[1]), places=3)

        # 2. Volatility damping (vol_beta=0.5 vs 1.0) preserves correlation while trimming less of high-vol stock
        rng = np.random.default_rng(13)
        r_low = rng.normal(0.0, 0.015, size=60)
        r_high = rng.normal(0.0, 0.045, size=60)
        r_mat = np.column_stack([r_low, r_high])
        cov_full, _ = estimate_causal_shrunk_covariance(r_mat, shrinkage=0.2, vol_beta=1.0, horizon_scale=20.0)
        cov_damp, _ = estimate_causal_shrunk_covariance(r_mat, shrinkage=0.2, vol_beta=0.5, horizon_scale=20.0)
        cov_pure, _ = estimate_causal_shrunk_covariance(r_mat, shrinkage=0.2, vol_beta=0.0, horizon_scale=20.0)
        # Variance ratio (high/low) shrinks monotonically as vol_beta decreases from 1.0 -> 0.5 -> 0.0
        ratio_full = cov_full[1, 1] / cov_full[0, 0]
        ratio_damp = cov_damp[1, 1] / cov_damp[0, 0]
        ratio_pure = cov_pure[1, 1] / cov_pure[0, 0]
        self.assertGreater(ratio_full, ratio_damp)
        self.assertGreater(ratio_damp, ratio_pure)
        self.assertAlmostEqual(ratio_pure, 1.0, places=3)

        # 3. Vectorized asymmetric L1 deadband: stock 0 gets huge hold inertia, stock 1 gets zero penalty
        cov2 = np.diag([0.015, 0.015])
        prev2 = np.array([0.40, 0.40], dtype=np.float64)
        alpha_drop = np.array([0.01, 0.01], dtype=np.float64)
        w_asym = solve_l1_turnover_mv_qp(
            alpha_drop,
            cov2,
            prev2,
            np.array([0.50, 0.50]),
            np.array([0, 1]),
            risk_aversion=2.5,
            turnover_penalty=np.array([0.050, 0.000]),
            ind_cap=0.50,
            budget_cap=0.80,
        )
        # Stock 0 stays anchored near 0.40; stock 1 trims noticeably more
        self.assertGreater(w_asym[0], w_asym[1] + 0.05)

        # 4. Hard constraints check on random realistic 30-asset problem
        m = 30
        a_r = rng.normal(0.02, 0.015, size=m)
        z_mat = rng.normal(0.0, 0.02, size=(60, m))
        cov_r, _ = estimate_causal_shrunk_covariance(z_mat, shrinkage=0.35, vol_beta=0.5, horizon_scale=20.0)
        u_r = np.full(m, 0.08, dtype=np.float64)
        g_r = np.arange(m) % 5
        w_f = solve_l1_turnover_mv_qp(
            a_r, cov_r, np.zeros(m), u_r, g_r, risk_aversion=1.6, turnover_penalty=0.010, ind_cap=0.22, budget_cap=0.75
        )
        self.assertTrue(np.all(w_f >= -1e-9))
        self.assertTrue(np.all(w_f <= u_r + 1e-6))
        self.assertLessEqual(float(np.sum(w_f)), 0.75 + 1e-5)
        for g in range(5):
            self.assertLessEqual(float(np.sum(w_f[g_r == g])), 0.22 + 1e-5)

    def test_smooth_regimes_and_optimizer_are_strictly_causal(self) -> None:
        rng = np.random.default_rng(19)
        n_t, n_s = 140, 40
        dates = pd.date_range("2022-01-03", periods=n_t, freq="B", tz="UTC")
        ret = rng.normal(0.0008, 0.018, size=(n_t, n_s))
        close_p = 10.0 * np.cumprod(1.0 + ret, axis=0)
        traded = np.ones((n_t, n_s), dtype=bool)
        base_mask = np.ones((n_t, n_s), dtype=bool)
        mv_rank = np.broadcast_to(np.linspace(0.02, 0.98, n_s)[None, :], (n_t, n_s)).copy()
        limit_down = ret <= -0.095
        m_bal = np.linspace(1.5e12, 1.7e12, n_t)
        m_buy = m_bal * (0.04 + rng.normal(0.0, 0.003, size=n_t))

        in_b1 = compute_bear_regime(close_p, ret, traded, base_mask, mv_rank, limit_down)
        fe1, fl1 = compute_liquidity_regime_signals(n_t, mode="margin_open", margin_balance=m_bal, margin_buy=m_buy)
        reg1 = compute_smooth_macro_regimes(
            close_p,
            ret,
            traded,
            base_mask,
            mv_rank,
            limit_down,
            dates,
            in_bear=in_b1,
            bear_fast_exit=fe1,
            frozen_liq=fl1,
            margin_balance=m_bal,
            margin_buy=m_buy,
        )

        cut = 90
        ret_p = ret.copy()
        ret_p[cut:] = -0.09
        close_p2 = 10.0 * np.cumprod(1.0 + ret_p, axis=0)
        ld_p = ret_p <= -0.095
        m_buy_p = m_buy.copy()
        m_buy_p[cut:] *= 0.2

        in_b2 = compute_bear_regime(close_p2, ret_p, traded, base_mask, mv_rank, ld_p)
        fe2, fl2 = compute_liquidity_regime_signals(n_t, mode="margin_open", margin_balance=m_bal, margin_buy=m_buy_p)
        reg2 = compute_smooth_macro_regimes(
            close_p2,
            ret_p,
            traded,
            base_mask,
            mv_rank,
            ld_p,
            dates,
            in_bear=in_b2,
            bear_fast_exit=fe2,
            frozen_liq=fl2,
            margin_balance=m_bal,
            margin_buy=m_buy_p,
        )

        for k in ("health_smooth", "flat_top_budget", "soft_ramp_budget", "offense_tilt"):
            np.testing.assert_allclose(reg1[k][:cut], reg2[k][:cut], atol=1e-12)
        self.assertLess(float(np.mean(reg2["flat_top_budget"][cut + 5 :])), float(np.mean(reg1["flat_top_budget"][cut + 5 :])))
        self.assertLess(float(np.mean(reg2["soft_ramp_budget"][cut + 5 :])), float(np.mean(reg1["soft_ramp_budget"][cut + 5 :])))

        score = rng.normal(0.0, 1.0, size=(n_t, n_s))
        sw_l1 = np.array([f"IND_{i % 6}" for i in range(n_s)])
        w1 = build_continuous_optimized_weights(
            score,
            ret,
            close_p,
            traded,
            base_mask,
            base_mask,
            sw_l1,
            risk_budget=reg1["soft_ramp_budget"],
            risk_aversion_series=np.full(n_t, 1.6),
            trend_hold_mult=1.6,
            trend_alpha_bonus=0.004,
            candidate_pool_k=25,
        )
        score_p = score.copy()
        score_p[cut:] = -score_p[cut:]
        w2 = build_continuous_optimized_weights(
            score_p,
            ret_p,
            close_p2,
            traded,
            base_mask,
            base_mask,
            sw_l1,
            risk_budget=reg2["soft_ramp_budget"],
            risk_aversion_series=np.full(n_t, 1.6),
            trend_hold_mult=1.6,
            trend_alpha_bonus=0.004,
            candidate_pool_k=25,
        )
        np.testing.assert_allclose(w1[:cut], w2[:cut], atol=1e-12)

    def test_decomposed_extratrees_matches_production_probit_bit_for_bit(self) -> None:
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
        dec_out = run_walkforward_decomposed_right_tail_extratrees(
            X, mask, mask, tgts, vol20, dates, cfg, min_train_end=160, min_daily_obs=60, min_groups=12, verbose=False
        )
        np.testing.assert_allclose(dec_out["prod_probit"], prod_scores["probit_ensemble"], equal_nan=True, atol=1e-10)
        self.assertTrue(np.any(np.isfinite(dec_out["offense_probit"])))
        self.assertTrue(np.any(np.isfinite(dec_out["defense_probit"])))

    def test_smooth_full_sat_macro_etf_shield(self) -> None:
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

    def test_end_to_end_default_full_suite_runs_round8_lab_and_exports_handoff(self) -> None:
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

            md = (out_dir / "ai_handoff_report.md").read_text(encoding="utf-8")
            self.assertIn("[AI_HANDOFF_BEGIN]", md)
            self.assertIn("[AI_HANDOFF_END]", md)
            self.assertIn("opt_damped_asym_trend_hold", md)
            self.assertIn("full_damped_soft_ramp_smooth_sh", md)
            self.assertIn("full_damped_flat_top_smooth_sh", md)
            parsed = json.loads((out_dir / "ai_handoff_report.json").read_text(encoding="utf-8"))
            self.assertEqual(
                parsed["continuous_portfolio_lab"]["meta"]["n_ablation_variants"],
                len(ABLATION_LADDER_SPECS),
            )


if __name__ == "__main__":
    unittest.main()
