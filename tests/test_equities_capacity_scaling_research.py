"""Unit, market-impact physics, liquidity-cap, and end-to-end tests for Round-12 Capacity Scaling Lab."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from myquant.equities.capacity_scaling_research import (
    CAPACITY_TIER_SPECS,
    CONSTANT_AUM_GRID_M,
    build_liquidity_aware_covariance_l1_weights,
    simulate_capacity_impact,
)
from myquant.equities.config import SmallCapMLConfig
from myquant.equities.research import run_strategy_research

try:
    from tests.test_equities_alternative_strategies import _build_synthetic_archive
except ImportError:
    from test_equities_alternative_strategies import _build_synthetic_archive


class TestCapacityScalingResearchLab(unittest.TestCase):
    def test_almgren_chriss_impact_is_monotone_in_aum_and_enforces_adv_cap(self) -> None:
        rng = np.random.default_rng(73)
        n_t, n_s = 30, 15
        # Smooth upward drift prices with realistic daily range
        rets = rng.normal(0.001, 0.02, size=(n_t, n_s))
        close_p = 10.0 * np.cumprod(1.0 + rets, axis=0)
        open_p = close_p * (1.0 + rng.normal(0.0, 0.004, size=(n_t, n_s)))
        high_p = np.maximum(open_p, close_p) * 1.015
        low_p = np.minimum(open_p, close_p) * 0.985
        # Moderate small-cap ADV ~ 30M CNY/day
        amt_p = np.full((n_t, n_s), 30_000_000.0, dtype=np.float64)
        adv20_p = np.full((n_t, n_s), 30_000_000.0, dtype=np.float64)
        vol20_p = np.full((n_t, n_s), 0.032, dtype=np.float64)
        traded = np.ones((n_t, n_s), dtype=bool)
        luo = np.zeros((n_t, n_s), dtype=bool)
        ldo = np.zeros((n_t, n_s), dtype=bool)

        # Rotate between two disjoint 10-stock baskets every 5 days to generate realistic turnover
        w_tgt = np.zeros((n_t, n_s), dtype=np.float64)
        for t in range(n_t):
            if (t // 5) % 2 == 0:
                w_tgt[t, :10] = 0.10
            else:
                w_tgt[t, 5:15] = 0.10

        sim_1m = simulate_capacity_impact(
            open_p, high_p, low_p, close_p, amt_p, adv20_p, vol20_p, traded, luo, ldo, w_tgt,
            aum_cny=1e6, constant_aum=True, base_slippage_bps=8.0, impact_y=0.40, max_adv_pct=0.05,
        )
        sim_20m = simulate_capacity_impact(
            open_p, high_p, low_p, close_p, amt_p, adv20_p, vol20_p, traded, luo, ldo, w_tgt,
            aum_cny=20e6, constant_aum=True, base_slippage_bps=8.0, impact_y=0.40, max_adv_pct=0.05,
        )
        sim_200m = simulate_capacity_impact(
            open_p, high_p, low_p, close_p, amt_p, adv20_p, vol20_p, traded, luo, ldo, w_tgt,
            aum_cny=200e6, constant_aum=True, base_slippage_bps=8.0, impact_y=0.40, max_adv_pct=0.05,
        )
        sim_20m_harsh = simulate_capacity_impact(
            open_p, high_p, low_p, close_p, amt_p, adv20_p, vol20_p, traded, luo, ldo, w_tgt,
            aum_cny=20e6, constant_aum=True, base_slippage_bps=12.0, impact_y=0.70, max_adv_pct=0.05,
        )
        sim_vwap = simulate_capacity_impact(
            open_p, high_p, low_p, close_p, amt_p, adv20_p, vol20_p, traded, luo, ldo, w_tgt,
            aum_cny=20e6, constant_aum=True, exec_timing="intraday_vwap", base_slippage_bps=8.0, impact_y=0.40,
        )

        # Monotone realized slippage & participation with AUM
        self.assertLess(sim_1m.realized_slippage_bps, sim_20m.realized_slippage_bps)
        self.assertLess(sim_20m.realized_slippage_bps, sim_200m.realized_slippage_bps)
        self.assertLess(sim_1m.avg_adv_part_pct, sim_20m.avg_adv_part_pct)
        # 5% ADV cap strictly caps max participation & lowers fill rate at 200M (10% of 200M = 20M >> 5% of 30M = 1.5M)
        self.assertLessEqual(sim_200m.p95_adv_part_pct, 5.05)
        self.assertLess(sim_200m.fill_rate_pct, sim_1m.fill_rate_pct)
        # Harsh impact model charges strictly higher slippage and yields lower net cumulative return
        self.assertGreater(sim_20m_harsh.realized_slippage_bps, sim_20m.realized_slippage_bps)
        self.assertLess(float(np.prod(1.0 + sim_20m_harsh.equity_returns)), float(np.prod(1.0 + sim_20m.equity_returns)))
        # VWAP execution runs cleanly with all finite returns
        self.assertTrue(np.all(np.isfinite(sim_vwap.equity_returns)))

    def test_liquidity_aware_qp_enforces_per_stock_adv_position_cap(self) -> None:
        rng = np.random.default_rng(11)
        n_t, n_s = 20, 35
        ret = rng.normal(0.0, 0.015, size=(n_t, n_s))
        traded = np.ones((n_t, n_s), dtype=bool)
        entry_mask = np.ones((n_t, n_s), dtype=bool)
        hold_mask = np.ones((n_t, n_s), dtype=bool)
        sw_l1 = np.array([f"IND_{i % 7}" for i in range(n_s)])
        score = np.full((n_t, n_s), 0.2, dtype=np.float64)
        score[:, :25] = 2.0

        # Stock 0 is illiquid (20M ADV), while Stocks 1..34 are very liquid (300M ADV)
        adv20 = np.full((n_t, n_s), 300_000_000.0, dtype=np.float64)
        adv20[:, 0] = 20_000_000.0
        aum_cny = 100_000_000.0
        # 4% of 20M / 100M = 0.008 (0.8% cap for stock 0), vs 5% cap for liquid stocks
        w = build_liquidity_aware_covariance_l1_weights(
            score, ret, traded, adv20, entry_mask, hold_mask, sw_l1,
            risk_budget=np.ones(n_t, dtype=np.float64),
            aum_cny=aum_cny,
            max_pos_adv_frac=0.04,
            max_stock_weight=0.05,
            candidate_pool_k=35,
        )
        self.assertLessEqual(float(w[-1, 0]), 0.008 + 1e-6)
        self.assertGreater(float(w[-1, 1]), 0.025)
        self.assertLessEqual(float(np.sum(w[-1])), 1.0 + 1e-6)

    def test_end_to_end_default_full_suite_runs_round12_capacity_scaling_lab(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eq_dir, etf_dir = _build_synthetic_archive(root, n_t=210, n_s=90, seed=191)
            out_dir = root / "out"
            cfg = SmallCapMLConfig(
                equity_data_dir=eq_dir,
                macro_etf_dir=etf_dir,
                eval_start="2022-01-03",
                is_end="2022-07-31",
                train_window=160,
                n_seeds=1,
                hetero_lgbm_n_seeds=1,
                num_threads=2,
                et_n_rounds=10,
                lgbm_n_rounds=10,
                et_min_data_in_leaf=20,
                lgbm_min_data_in_leaf=20,
            )
            report = run_strategy_research(cfg, suite="full", output_dir=out_dir, verbose=False)
            self.assertTrue(report["meta"]["capacity_scaling_lab"])
            cap = report["capacity_scaling_lab"]
            self.assertEqual(cap["meta"]["round"], 12)
            self.assertEqual(len(cap["tier_overview"]), len(CAPACITY_TIER_SPECS))
            self.assertEqual(len(cap["best_tier_roadmap"]), len(CONSTANT_AUM_GRID_M))
            self.assertEqual(
                len(cap["constant_aum_normal_curves"]),
                len(CAPACITY_TIER_SPECS) * len(CONSTANT_AUM_GRID_M),
            )
            self.assertEqual(len(cap["execution_timing_open_vs_vwap"]), 5)
            self.assertEqual(len(cap["compounding_trajectories"]), 6)

            for fname in (
                "ai_handoff_report.md",
                "ai_handoff_report.json",
                "capacity_tier_overview.csv",
                "capacity_best_tier_roadmap.csv",
                "capacity_normal_curves.csv",
                "capacity_harsh_stress.csv",
                "capacity_open_vs_vwap.csv",
                "capacity_compounding_trajectories.csv",
                "capacity_crisis_windows.csv",
                "capacity_yearly_with_shield.csv",
                "capacity_yearly_zero_cash.csv",
            ):
                self.assertTrue((out_dir / fname).exists(), f"Missing output file: {fname}")

            md = (out_dir / "ai_handoff_report.md").read_text(encoding="utf-8")
            self.assertIn("[AI_HANDOFF_BEGIN]", md)
            self.assertIn("[AI_HANDOFF_END]", md)
            self.assertIn("Best-Tier Capacity Roadmap by Fixed AUM", md)
            self.assertIn("Execution Timing Reality Check", md)
            self.assertIn("broad_100m_allmv_w3_k220", md)
            self.assertIn("broad_200m_allmv_w25_k250", md)
            parsed = json.loads((out_dir / "ai_handoff_report.json").read_text(encoding="utf-8"))
            self.assertEqual(parsed["capacity_scaling_lab"]["meta"]["round"], 12)


if __name__ == "__main__":
    unittest.main()
