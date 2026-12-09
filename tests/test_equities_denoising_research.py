"""Unit, mathematical, and strict causality tests for Round-10 Zero-Lag Denoising Lab."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from myquant.equities.config import SmallCapMLConfig
from myquant.equities.denoising_research import (
    DENOISING_ABLATION_SPECS,
    build_smoothed_exit_open_target,
    estimate_rmt_denoised_covariance,
    run_walkforward_denoised_tree_model,
    run_walkforward_same_target_ridge,
    select_causal_top_features_from_samples,
)
from myquant.equities.research import run_strategy_research
from test_equities_alternative_strategies import _build_synthetic_archive


class TestDenoisingResearchLab(unittest.TestCase):
    def test_rmt_marchenko_pastur_covariance_is_spd_and_cleans_noise_bulk(self) -> None:
        rng = np.random.default_rng(17)
        n_obs, m = 60, 40
        # 1 true strong common factor + idiosyncratic Gaussian noise
        f_mkt = rng.normal(0.0, 0.018, size=(n_obs, 1))
        eps = rng.normal(0.0, 0.015, size=(n_obs, m))
        ret_win = f_mkt + eps

        cov_rmt, daily_vol = estimate_rmt_denoised_covariance(
            ret_win, half_life=30.0, vol_beta=0.50, extra_shrinkage=0.0, horizon_scale=20.0
        )
        self.assertEqual(cov_rmt.shape, (m, m))
        np.testing.assert_allclose(cov_rmt, cov_rmt.T, atol=1e-12)
        eigvals = np.linalg.eigvalsh(cov_rmt)
        self.assertGreater(float(np.min(eigvals)), 0.0)
        self.assertEqual(len(daily_vol), m)

        # Compare eigenvalue condition number against raw sample covariance: RMT must dramatically improve conditioning
        raw_cov = np.cov(ret_win, rowvar=False) * 20.0
        raw_eigs = np.linalg.eigvalsh(raw_cov)
        cond_raw = float(np.max(raw_eigs) / max(float(np.min(raw_eigs)), 1e-12))
        cond_rmt = float(np.max(eigvals) / float(np.min(eigvals)))
        self.assertLess(cond_rmt, cond_raw * 0.5)

    def test_smoothed_exit_target_exact_math_and_causal_feature_pruning(self) -> None:
        open_p = np.array([[10.0], [10.0], [11.0], [12.0], [13.0], [14.0], [15.0]], dtype=np.float64)
        traded = np.ones_like(open_p, dtype=bool)
        luo = np.zeros_like(open_p, dtype=bool)
        # For t=0, horizon=3: entry=open[1]=10.0, exits=open[3..5]=[12, 13, 14] -> mean=13.0 -> ret=+0.30
        tgt = build_smoothed_exit_open_target(open_p, traded, luo, horizon=3)
        self.assertAlmostEqual(float(tgt[0, 0]), 0.30, places=6)
        self.assertTrue(np.isnan(tgt[-1, 0]))

        # Causal feature pruning: 2 true signal features (cols 3 and 11) + 18 pure noise features
        rng = np.random.default_rng(23)
        n_g, g_sz, n_f = 25, 60, 20
        X = rng.normal(0.0, 1.0, size=(n_g * g_sz, n_f)).astype(np.float32)
        y = 0.35 * X[:, 3] - 0.30 * X[:, 11] + rng.normal(0.0, 0.5, size=n_g * g_sz)
        grp = np.full(n_g, g_sz, dtype=np.int32)
        chosen = select_causal_top_features_from_samples(X, y, grp, keep_k=5)
        self.assertEqual(len(chosen), 5)
        self.assertIn(3, chosen)
        self.assertIn(11, chosen)

    def test_denoised_tree_and_ridge_models_are_strictly_causal(self) -> None:
        rng = np.random.default_rng(29)
        n_t, n_s, n_f = 210, 70, 12
        dates = pd.date_range("2022-01-03", periods=n_t, freq="B", tz="UTC")
        X = rng.normal(0.0, 1.0, size=(n_t, n_s, n_f)).astype(np.float32)
        mask = np.ones((n_t, n_s), dtype=bool)
        tgts = {h: rng.normal(0.0, 0.08, size=(n_t, n_s)) for h in (10, 20, 40)}
        cfg = SmallCapMLConfig(train_window=160, n_seeds=1, num_threads=2, et_n_rounds=10, et_min_data_in_leaf=20)

        sc1, _ = run_walkforward_denoised_tree_model(
            X, mask, mask, tgts, dates, cfg, embargo_extra=3, causal_top_k_features=6,
            min_train_end=100, min_daily_obs=30, min_groups=5, verbose=False,
        )
        r1 = run_walkforward_same_target_ridge(
            X, mask, mask, tgts, dates, cfg, embargo_extra=3,
            min_train_end=100, min_daily_obs=30, min_groups=5, verbose=False,
        )

        cut = 160
        tgts_p = {h: v.copy() for h, v in tgts.items()}
        for h in tgts_p:
            tgts_p[h][cut:] = 0.55
        sc2, _ = run_walkforward_denoised_tree_model(
            X, mask, mask, tgts_p, dates, cfg, embargo_extra=3, causal_top_k_features=6,
            min_train_end=100, min_daily_obs=30, min_groups=5, verbose=False,
        )
        r2 = run_walkforward_same_target_ridge(
            X, mask, mask, tgts_p, dates, cfg, embargo_extra=3,
            min_train_end=100, min_daily_obs=30, min_groups=5, verbose=False,
        )
        np.testing.assert_allclose(sc1[:cut], sc2[:cut], equal_nan=True, atol=1e-10)
        np.testing.assert_allclose(r1[:cut], r2[:cut], equal_nan=True, atol=1e-10)

    def test_end_to_end_default_full_suite_runs_round10_denoising_lab_and_exports_handoff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eq_dir, etf_dir = _build_synthetic_archive(root, n_t=210, n_s=90, seed=149)
            out_dir = root / "out"
            cfg = SmallCapMLConfig(
                equity_data_dir=eq_dir,
                macro_etf_dir=etf_dir,
                eval_start="2022-01-03",
                is_end="2022-07-31",
                train_window=160,
                n_seeds=1,
                num_threads=2,
                et_n_rounds=12,
                et_min_data_in_leaf=20,
                lgbm_n_rounds=12,
                lgbm_min_data_in_leaf=20,
            )
            report = run_strategy_research(cfg, suite="denoising", output_dir=out_dir, verbose=False)
            self.assertTrue(report["meta"]["denoising_lab"])
            den = report["denoising_lab"]
            self.assertEqual(den["meta"]["round"], 10)
            self.assertEqual(len(den["ablation_ladder"]), len(DENOISING_ABLATION_SPECS))
            self.assertEqual(len(den["losing_trade_forensics"]), 7)
            self.assertEqual(len(den["feature_snr_audit"]), 24)

            for fname in (
                "ai_handoff_report.md",
                "ai_handoff_report.json",
                "denoising_ablation_ladder.csv",
                "denoising_losing_forensics.csv",
                "denoising_feature_snr.csv",
                "denoising_portfolio_structure.csv",
                "denoising_trade_profiles.csv",
                "denoising_stress_showdown.csv",
                "denoising_crisis_windows.csv",
                "denoising_yearly_with_shield.csv",
                "denoising_yearly_zero_cash.csv",
            ):
                self.assertTrue((out_dir / fname).exists(), f"Missing output file: {fname}")

            md = (out_dir / "ai_handoff_report.md").read_text(encoding="utf-8")
            self.assertIn("[AI_HANDOFF_BEGIN]", md)
            self.assertIn("[AI_HANDOFF_END]", md)
            self.assertIn("Zero-Lag Structural Denoising Ablation Scorecard", md)
            self.assertIn("Losing-Trade Microstructure Forensics", md)
            self.assertIn("85-Feature Signal-to-Noise Audit", md)
            self.assertIn("denoise_rmt_mp_clip", md)
            self.assertIn("denoise_label_smooth3d", md)
            self.assertIn("denoise_hetero_et_lgbm_ridge", md)
            parsed = json.loads((out_dir / "ai_handoff_report.json").read_text(encoding="utf-8"))
            self.assertEqual(parsed["denoising_lab"]["meta"]["round"], 10)


if __name__ == "__main__":
    unittest.main()
