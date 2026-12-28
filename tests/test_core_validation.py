"""Unit tests for institutional statistical validation and anti-overfitting tools."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from myquant.core.validation import (
    compute_cusum_decay_monitor,
    deflated_sharpe_ratio,
    effective_trial_count,
    evaluate_market_timing,
    expected_max_sharpe,
    factor_attribution_ols,
    haircut_sharpe_ratio,
    minimum_backtest_length,
    newey_west_mean_tstat,
    probabilistic_sharpe_ratio,
    stationary_block_bootstrap_ci,
)


class TestCoreValidation(unittest.TestCase):
    def test_newey_west_penalizes_positive_autocorrelation(self) -> None:
        rng = np.random.default_rng(11)
        n = 600
        eps = rng.normal(0.0, 0.01, size=n)
        # Positive AR(1) autocorrelation should yield larger NW SE -> smaller NW t-stat than naive
        ar = np.empty(n, dtype=np.float64)
        ar[0] = eps[0]
        for i in range(1, n):
            ar[i] = 0.65 * ar[i - 1] + eps[i]
        series = ar + 0.0025
        res = newey_west_mean_tstat(series, max_lags=8)
        tstat_naive = float(np.mean(series) / (np.std(series, ddof=1) / np.sqrt(n)))
        self.assertGreater(tstat_naive, res["tstat_nw"])
        self.assertGreater(res["tstat_nw"], 1.5)
        self.assertLess(res["pvalue_nw"], 0.15)

    def test_effective_trial_count_bounds(self) -> None:
        rng = np.random.default_rng(22)
        base = rng.normal(0.0, 0.01, size=(400, 1))
        identical = np.hstack([base] * 5)
        self.assertAlmostEqual(effective_trial_count(identical), 1.0, places=3)

        ortho = rng.normal(0.0, 0.01, size=(1200, 5))
        n_eff = effective_trial_count(ortho)
        self.assertGreater(n_eff, 4.3)
        self.assertLessEqual(n_eff, 5.01)

    def test_psr_dsr_minbtl_and_haircut_sharpe_monotonicity(self) -> None:
        rng = np.random.default_rng(33)
        # Moderate positive Sharpe (~1.4 annualized) over 4 years
        r = rng.normal(0.0009, 0.010, size=242 * 4)

        psr0 = probabilistic_sharpe_ratio(r, benchmark_sr=0.0)
        psr_hi = probabilistic_sharpe_ratio(r, benchmark_sr=1.5)
        self.assertGreater(psr0["psr"], psr_hi["psr"])

        dsr1 = deflated_sharpe_ratio(r, n_trials=1)
        dsr50 = deflated_sharpe_ratio(r, n_trials=50)
        dsr500 = deflated_sharpe_ratio(r, n_trials=500)
        self.assertGreaterEqual(dsr1["dsr"], dsr50["dsr"])
        self.assertGreaterEqual(dsr50["dsr"], dsr500["dsr"])
        self.assertGreater(expected_max_sharpe(500, 0.5), expected_max_sharpe(50, 0.5))

        btl10 = minimum_backtest_length(10, target_sr=1.5)
        btl500 = minimum_backtest_length(500, target_sr=1.5)
        self.assertGreater(btl500["min_btl_exact_years"], btl10["min_btl_exact_years"])
        self.assertGreaterEqual(btl500["min_btl_bound_years"], btl500["min_btl_exact_years"] * 0.9)

        hc1 = haircut_sharpe_ratio(r, n_trials=1)
        hc100 = haircut_sharpe_ratio(r, n_trials=100)
        self.assertGreaterEqual(hc1["sr_bonferroni"], hc100["sr_bonferroni"])
        self.assertGreaterEqual(hc100["sr_bhy"], hc100["sr_bonferroni"])
        self.assertLessEqual(hc100["sr_bhy"], hc100["raw_sharpe"] + 1e-6)

    def test_stationary_block_bootstrap_ci(self) -> None:
        rng = np.random.default_rng(44)
        r = rng.normal(0.0015, 0.010, size=600)
        ci = stationary_block_bootstrap_ci(r, n_boot=300, avg_block_len=15.0, seed=7)
        self.assertLessEqual(ci["sharpe_p05"], ci["sharpe_p50"])
        self.assertLessEqual(ci["sharpe_p50"], ci["sharpe_p95"])
        self.assertLess(ci["prob_sharpe_le_0"], 0.05)

    def test_factor_attribution_ols_recovers_true_alpha_and_betas(self) -> None:
        rng = np.random.default_rng(55)
        n = 800
        dates = pd.date_range("2020-01-02", periods=n, freq="B", tz="UTC")
        f_mkt = rng.normal(0.0003, 0.012, size=n)
        f_smb = rng.normal(0.0002, 0.008, size=n)
        true_alpha_daily = 0.0006
        y = true_alpha_daily + 0.90 * f_mkt + 0.50 * f_smb + rng.normal(0.0, 0.002, size=n)
        factors = pd.DataFrame({"MKT": f_mkt, "SMB": f_smb}, index=dates)
        res = factor_attribution_ols(pd.Series(y, index=dates), factors, trading_days_per_year=242)
        self.assertAlmostEqual(res["ann_alpha_pct"], true_alpha_daily * 242 * 100.0, delta=3.0)
        self.assertGreater(res["alpha_tstat_nw"], 5.0)
        self.assertAlmostEqual(res["factors"]["MKT"]["beta"], 0.90, delta=0.05)
        self.assertAlmostEqual(res["factors"]["SMB"]["beta"], 0.50, delta=0.06)
        self.assertGreater(res["r_squared"], 0.90)

    def test_evaluate_market_timing_separates_oracle_from_noise(self) -> None:
        rng = np.random.default_rng(66)
        n = 500
        eq = rng.normal(0.0003, 0.015, size=n)
        idle = np.full(n, 0.00008, dtype=np.float64)
        # Oracle exposure knows sign of eq (persistent regimes)
        regime = np.repeat(rng.choice([-1.0, 1.0], size=n // 10), 10)
        eq_reg = 0.002 * regime + rng.normal(0.0, 0.010, size=n)
        oracle_exp = (regime > 0).astype(np.float64)
        res_oracle = evaluate_market_timing(oracle_exp, eq_reg, idle, switch_cost_bps=5.0, n_perm=200, seed=9)
        self.assertLess(res_oracle["timing_sharpe_pvalue"], 0.05)
        self.assertGreater(res_oracle["hm_gamma"], 0.2)

        # Uninformative periodic exposure on pure noise should fail significance
        dummy_exp = np.tile(np.concatenate([np.ones(20), np.zeros(20)]), n // 40 + 1)[:n]
        res_noise = evaluate_market_timing(dummy_exp, eq, idle, switch_cost_bps=15.0, n_perm=200, seed=10)
        self.assertGreater(res_noise["timing_sharpe_pvalue"], 0.10)

    def test_cusum_decay_monitor_transitions(self) -> None:
        healthy = np.full(60, 0.001, dtype=np.float64)
        h_res = compute_cusum_decay_monitor(healthy, expected_daily_edge=0.0003, expected_daily_vol=0.01)
        self.assertEqual(h_res["status"], "HEALTHY")
        self.assertEqual(h_res["recommended_scale"], 1.0)

        decaying = np.full(40, -0.005, dtype=np.float64)
        d_res = compute_cusum_decay_monitor(decaying, expected_daily_edge=0.0003, expected_daily_vol=0.01)
        self.assertEqual(d_res["status"], "ALARM_CUT_RISK")
        self.assertEqual(d_res["recommended_scale"], 0.25)


if __name__ == "__main__":
    unittest.main()
