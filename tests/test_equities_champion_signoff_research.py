"""Unit and causality tests for Round-6 Champion Sign-Off & Shield De-Bubbling Audit Lab."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from myquant.equities.champion_signoff_research import (
    build_shield_stress_series,
    compute_annual_equity_vs_shield_attribution,
    compute_window_metrics,
)
from myquant.equities.config import SmallCapMLConfig
from myquant.equities.research import run_strategy_research
from test_equities_alternative_strategies import _build_synthetic_archive


class TestChampionSignOffResearchLab(unittest.TestCase):
    def test_shield_stress_series_and_annual_attribution_exact_math(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eq_dir, etf_dir = _build_synthetic_archive(root, n_t=150, n_s=60, seed=11)
            dates = pd.date_range("2022-01-03", periods=150, freq="B", tz="UTC")
            cfg = SmallCapMLConfig(equity_data_dir=eq_dir, macro_etf_dir=etf_dir)
            shields, ref_assets = build_shield_stress_series(dates, cfg)

            self.assertEqual(
                set(shields["normal"].keys()),
                {
                    "actual_macro_shield",
                    "zero_return_cash",
                    "money_market_only",
                    "bond_only_no_gold_comm",
                    "bear_shield_neg5pct_yr",
                },
            )
            np.testing.assert_allclose(shields["normal"]["zero_return_cash"], 0.0, atol=1e-15)
            # Bear shield compounds to exactly -5.0% over 242 trading days
            bear_r = shields["normal"]["bear_shield_neg5pct_yr"]
            ann_bear = (1.0 + bear_r[0]) ** cfg.trading_days_per_year - 1.0
            self.assertAlmostEqual(ann_bear, -0.05, places=6)

            # Annual geometric attribution: (1 + tot) = (1 + eq) * (1 + shield_uplift)
            eq_r = np.full(150, 0.001, dtype=np.float64)
            tot_r = np.full(150, 0.0015, dtype=np.float64)
            lev = np.full(150, 0.5, dtype=np.float64)
            rows = compute_annual_equity_vs_shield_attribution(dates, eq_r, tot_r, lev, ref_assets)
            self.assertEqual(len(rows), 1)
            r0 = rows[0]
            recomposed = (1.0 + r0["pure_equity_leg_pct"] / 100.0) * (1.0 + r0["shield_uplift_pct"] / 100.0) - 1.0
            self.assertAlmostEqual(recomposed * 100.0, r0["total_ret_pct"], places=1)

    def test_crisis_window_metrics_exact_return_and_drawdown(self) -> None:
        dates = pd.date_range("2024-01-02", periods=10, freq="B", tz="UTC")
        r = np.array([0.05, -0.10, -0.10, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        rows = compute_window_metrics(
            dates,
            {"demo": r},
            windows=(("jan_test", "2024-01-02", "2024-01-10"),),
        )
        self.assertEqual(len(rows), 1)
        # Peak after day 0 is 1.05; trough after day 2 is 1.05 * 0.9 * 0.9 = 0.8505 -> mdd = -19.0%
        self.assertAlmostEqual(rows[0]["demo_mdd"], -19.0, places=2)

    def test_end_to_end_default_full_suite_runs_signoff_lab_and_exports_handoff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eq_dir, etf_dir = _build_synthetic_archive(root, n_t=210, n_s=100, seed=123)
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
            report = run_strategy_research(cfg, suite="signoff", output_dir=out_dir, verbose=False)
            self.assertTrue(report["meta"]["champion_signoff_lab"])
            so = report["champion_signoff_lab"]
            self.assertEqual(len(so["champion_scorecard"]), 7)
            self.assertEqual(len(so["shield_dependency_audit"]), 4 * 6)
            self.assertEqual(len(so["capacity_friction_audit"]), 4 * 6)
            self.assertGreaterEqual(len(so["annual_equity_vs_shield"]), 1)

            for fname in (
                "ai_handoff_report.md",
                "ai_handoff_report.json",
                "signoff_champion_scorecard.csv",
                "signoff_shield_dependency.csv",
                "signoff_annual_attribution.csv",
                "signoff_robustness_audit.csv",
                "signoff_capacity_friction.csv",
                "signoff_crisis_windows.csv",
                "signoff_yearly_with_shield.csv",
                "signoff_yearly_zero_cash.csv",
            ):
                self.assertTrue((out_dir / fname).exists(), f"Missing output file: {fname}")

            md = (out_dir / "ai_handoff_report.md").read_text(encoding="utf-8")
            self.assertIn("[AI_HANDOFF_BEGIN]", md)
            self.assertIn("[AI_HANDOFF_END]", md)
            self.assertIn("Macro ETF Shield De-Bubbling Audit", md)
            self.assertIn("Annual Equity-vs-Shield Return Attribution", md)
            self.assertIn("upside_et2_top20_2seed", md)
            self.assertIn("zero_return_cash", md)
            self.assertIn("bear_shield_neg5pct_yr", md)
            parsed = json.loads((out_dir / "ai_handoff_report.json").read_text(encoding="utf-8"))
            self.assertEqual(parsed["champion_signoff_lab"]["meta"]["n_candidates"], 7)


if __name__ == "__main__":
    unittest.main()
