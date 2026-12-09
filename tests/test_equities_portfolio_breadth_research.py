"""Unit and end-to-end tests for the 20-60 stock (step 5) portfolio breadth research lab."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from myquant.equities.config import SmallCapMLConfig
from myquant.equities.portfolio_breadth_research import (
    CAPACITY_CAPITAL_GRID,
    CAPACITY_SLIPPAGE_GRID_BPS,
    REPRESENTATIVE_CAPACITY_VARIANTS,
    REPRESENTATIVE_SEED_VARIANTS,
    TARGET_BREADTH_GRID,
    build_default_breadth_variants,
    count_real_weekly_orders,
)
from myquant.equities.research import run_strategy_research
from test_equities_alternative_strategies import _build_synthetic_archive


class TestPortfolioBreadthResearchLab(unittest.TestCase):
    def test_default_breadth_variants_monotonic_scaling(self) -> None:
        cfg = SmallCapMLConfig()
        variants = build_default_breadth_variants(cfg)
        self.assertEqual(len(variants), 21)

        cov_sweep = [v for v in variants if v.family == "cov_sweep"]
        topk_sweep = [v for v in variants if v.family == "topk_sweep"]
        ablations = [v for v in variants if v.family == "ablation"]

        self.assertEqual([v.target_n for v in cov_sweep], list(TARGET_BREADTH_GRID))
        self.assertEqual([v.target_n for v in topk_sweep], list(TARGET_BREADTH_GRID))
        self.assertEqual(len(ablations), 3)

        # Production 20-stock baseline must preserve exact SmallCapMLConfig parameters
        prod = cov_sweep[0]
        self.assertEqual(prod.name, "cov_n20_prod_baseline")
        self.assertAlmostEqual(prod.max_stock_weight, cfg.max_stock_weight, places=8)
        self.assertEqual(prod.candidate_pool_k, cfg.cov_candidate_pool_k)
        self.assertAlmostEqual(prod.rebalance_buffer, cfg.rebalance_buffer, places=8)

        # Across 20 -> 60, single-stock cap and buffer decrease while candidate pool expands
        for prev, curr in zip(cov_sweep[:-1], cov_sweep[1:]):
            self.assertGreater(prev.max_stock_weight, curr.max_stock_weight)
            self.assertLess(prev.candidate_pool_k, curr.candidate_pool_k)
            self.assertGreater(prev.rebalance_buffer, curr.rebalance_buffer)

        for prev, curr in zip(topk_sweep[:-1], topk_sweep[1:]):
            self.assertLess(prev.target_n, curr.target_n)
            self.assertEqual(curr.sell_buffer_k, 6 * curr.target_n)
            self.assertGreater(prev.rebalance_buffer, curr.rebalance_buffer)

    def test_count_real_weekly_orders(self) -> None:
        units = np.zeros((10, 4), dtype=np.float64)
        units[0, :2] = 100.0  # 2 orders on day 0
        units[1:, :2] = 100.0
        units[5, 0] = 0.0  # 1 sell on day 5
        units[5, 2] = 200.0  # 1 buy on day 5
        units[6:, 0] = 0.0
        units[6:, 2] = 200.0
        # Total 4 fills over 10 days -> 2.0 orders per 5-day week
        self.assertAlmostEqual(count_real_weekly_orders(units), 2.0, places=6)

    def test_end_to_end_default_full_suite_runs_portfolio_breadth_lab(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eq_dir, etf_dir = _build_synthetic_archive(root, n_t=210, n_s=170, seed=211)
            out_dir = root / "out"
            cfg = SmallCapMLConfig(
                equity_data_dir=eq_dir,
                macro_etf_dir=etf_dir,
                eval_start="2022-01-03",
                is_end="2022-07-31",
                train_window=160,
                n_seeds=2,
                num_threads=2,
                et_n_rounds=12,
                et_min_data_in_leaf=20,
            )
            report = run_strategy_research(cfg, suite="portfolio_breadth", output_dir=out_dir, verbose=False)
            self.assertTrue(report["meta"]["portfolio_breadth_lab"])
            lab = report["portfolio_breadth_lab"]
            self.assertEqual(lab["meta"]["target_breadth_grid"], list(TARGET_BREADTH_GRID))
            self.assertEqual(len(lab["breadth_scorecard"]), 21)
            self.assertEqual(len(lab["portfolio_structure_audit"]), 21)
            self.assertEqual(
                len(lab["capacity_friction_grid"]),
                len(REPRESENTATIVE_CAPACITY_VARIANTS) * len(CAPACITY_CAPITAL_GRID) * len(CAPACITY_SLIPPAGE_GRID_BPS),
            )
            self.assertEqual(len(lab["seed_stability_audit"]), len(REPRESENTATIVE_SEED_VARIANTS))

            # Verify holdings actually expand from 20-stock tier to 60-stock tier
            sc_map = {r["Variant"]: r for r in lab["breadth_scorecard"]}
            self.assertGreater(sc_map["cov_n60"]["AvgHold"], sc_map["cov_n20_prod_baseline"]["AvgHold"])
            self.assertGreater(sc_map["cov_n60"]["EffN"], sc_map["cov_n20_prod_baseline"]["EffN"])
            self.assertGreater(sc_map["topk_n60"]["AvgHold"], sc_map["topk_n20"]["AvgHold"])

            # Verify exported AI handoff artifacts and CSV tables
            md = (out_dir / "ai_handoff_report.md").read_text(encoding="utf-8")
            self.assertIn("[AI_HANDOFF_BEGIN]", md)
            self.assertIn("[AI_HANDOFF_END]", md)
            self.assertIn("Portfolio Breadth Sweep Scorecard (20-60 Stocks, Step 5", md)
            self.assertIn("Institutional Capital Capacity (1M-100M CNY)", md)
            self.assertIn("cov_n20_prod_baseline", md)
            self.assertIn("cov_n60", md)
            self.assertIn("topk_n60", md)

            parsed = json.loads((out_dir / "ai_handoff_report.json").read_text(encoding="utf-8"))
            self.assertEqual(parsed["portfolio_breadth_lab"]["meta"]["n_variants"], 21)

            for csv_name in (
                "portfolio_breadth_scorecard.csv",
                "portfolio_breadth_structure.csv",
                "portfolio_breadth_capacity_grid.csv",
                "portfolio_breadth_seed_stability.csv",
                "portfolio_breadth_crisis_windows.csv",
                "portfolio_breadth_yearly_with_shield.csv",
                "portfolio_breadth_yearly_zero_cash.csv",
            ):
                self.assertTrue((out_dir / csv_name).exists(), f"Missing exported CSV: {csv_name}")


if __name__ == "__main__":
    unittest.main()
