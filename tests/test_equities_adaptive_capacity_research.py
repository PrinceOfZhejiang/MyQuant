"""Unit and end-to-end tests for the lifecycle liquidity-adaptive equal-weight research lab."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from myquant.equities.adaptive_capacity_research import (
    AdaptiveAllocatorSpec,
    AdaptiveAllocatorState,
    CONSTANT_AUM_GRID,
    COV_REFERENCE_AUMS,
    LIFECYCLE_INITIAL_CAPITALS,
    apply_a_share_board_execution_constraints,
    build_default_adaptive_specs,
    step_adaptive_portfolio_weights,
)
from myquant.equities.config import SmallCapMLConfig
from myquant.equities.research import run_strategy_research
from test_equities_alternative_strategies import _build_synthetic_archive


class TestAdaptiveCapacityResearchLab(unittest.TestCase):
    def test_star_board_200_share_and_main_board_100_share_execution_rules(self) -> None:
        # 5 stocks: idx 0=main, 1=star(buy<200), 2=star(buy=237), 3=star(partial sell<200), 4=star(full exit<200)
        prev_units = np.array([0.0, 0.0, 0.0, 300.0, 150.0], dtype=np.float64)
        raw_target = np.array([150.0, 180.0, 237.6, 150.0, 0.0], dtype=np.float64)
        exec_px = np.array([10.0, 20.0, 20.0, 20.0, 20.0], dtype=np.float64)
        traded = np.ones(5, dtype=bool)
        lu = np.zeros(5, dtype=bool)
        ld = np.zeros(5, dtype=bool)
        amount = np.full(5, 50_000_000.0, dtype=np.float64)
        is_star = np.array([False, True, True, True, True], dtype=bool)

        out, _, n_clip = apply_a_share_board_execution_constraints(
            prev_units,
            raw_target,
            exec_px,
            capital_ref=1_000_000.0,
            traded_t=traded,
            limit_up_t=lu,
            limit_down_t=ld,
            amount_t=amount,
            is_star=is_star,
            rebalance_buffer=0.0,
            max_adv_pct=0.05,
            enforce_star_200_lot=True,
        )
        self.assertEqual(n_clip, 0)
        # Main board rounds down to 100
        self.assertEqual(out[0], 100.0)
        # STAR buy < 200 rejected -> 0
        self.assertEqual(out[1], 0.0)
        # STAR buy >= 200 allowed in 1-share increments -> 237
        self.assertEqual(out[2], 237.0)
        # STAR partial sell of 150 (< 200) rejected -> keeps 300
        self.assertEqual(out[3], 300.0)
        # STAR full exit of odd lot (< 200) permitted -> 0
        self.assertEqual(out[4], 0.0)

    def test_small_capital_degrades_to_top20_and_large_capital_expands_smoothly(self) -> None:
        n_s = 120
        score = np.linspace(3.0, -1.0, n_s)
        entry = np.ones(n_s, dtype=bool)
        close = np.full(n_s, 15.0, dtype=np.float64)
        # Heterogeneous ADV20: 25M .. 80M CNY
        adv20 = np.linspace(25_000_000.0, 80_000_000.0, n_s)
        ind_codes = np.arange(n_s) % 15
        is_star = np.zeros(n_s, dtype=bool)
        # Make stock #0 a very expensive STAR stock (300 CNY * 200 shares = 60,000 CNY > 5% of 1M)
        is_star[0] = True
        close[0] = 300.0

        specs = {s.name: s for s in build_default_adaptive_specs()}

        # At 1M CNY: adaptive modes should stay at 20 stocks (~5% each) and skip unaffordable 60k STAR stock
        for name in ("adaptive_ew_adv25", "waterfill_adv25", "hybrid_smooth_adv25"):
            spec = specs[name]
            st = AdaptiveAllocatorState.create(n_s, min_k=spec.min_k)
            w_small, _ = step_adaptive_portfolio_weights(
                spec,
                st,
                score,
                entry,
                close,
                adv20,
                ind_codes,
                is_star,
                capital_cny=1_000_000.0,
                regime_scale=1.0,
            )
            self.assertEqual(int(np.sum(w_small > 1e-4)), 20, f"{name} should hold 20 stocks at 1M")
            self.assertEqual(w_small[0], 0.0, f"{name} should skip 60k STAR minimum lot at 1M")
            self.assertGreaterEqual(st.star_lot_skip_count, 1)
            self.assertAlmostEqual(float(np.sum(w_small)), 1.0, places=4)

        # At 100M CNY: adaptive modes should smoothly expand well beyond 20 and respect per-stock ADV caps
        for name in ("adaptive_ew_adv25", "waterfill_adv25", "hybrid_smooth_adv25"):
            spec = specs[name]
            st = AdaptiveAllocatorState.create(n_s, min_k=spec.min_k)
            w_large, _ = step_adaptive_portfolio_weights(
                spec,
                st,
                score,
                entry,
                close,
                adv20,
                ind_codes,
                is_star,
                capital_cny=100_000_000.0,
                regime_scale=1.0,
            )
            n_held = int(np.sum(w_large > 1e-4))
            self.assertGreaterEqual(n_held, 40, f"{name} should expand to >= 40 stocks at 100M (got {n_held})")
            if spec.mode in ("waterfill", "hybrid_smooth"):
                # Every held stock must satisfy physical ADV cap (with tiny tolerance for residual fill)
                max_phys = (spec.adv_cap_pct * spec.hold_adv_hysteresis * adv20) / 100_000_000.0 + 1e-6
                self.assertTrue(bool(np.all(w_large <= max_phys)))

        # Verify smooth +/-1 daily step guard on adaptive_ew when capital jumps sharply
        spec_ew = AdaptiveAllocatorSpec(
            name="test_ew", family="adaptive_ew", mode="adaptive_ew", min_k=20, max_k=120, adv_cap_pct=0.025
        )
        st_ew = AdaptiveAllocatorState.create(n_s, min_k=20)
        w_day1, _ = step_adaptive_portfolio_weights(
            spec_ew, st_ew, score, entry, close, adv20, ind_codes, is_star, capital_cny=1_000_000.0, regime_scale=1.0
        )
        k_day1 = int(np.sum(w_day1 > 1e-4))
        w_day2, _ = step_adaptive_portfolio_weights(
            spec_ew, st_ew, score, entry, close, adv20, ind_codes, is_star, capital_cny=100_000_000.0, regime_scale=1.0
        )
        k_day2 = int(np.sum(w_day2 > 1e-4))
        self.assertLessEqual(abs(k_day2 - k_day1), 1)

    def test_end_to_end_default_full_suite_runs_adaptive_capacity_lab(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eq_dir, etf_dir = _build_synthetic_archive(root, n_t=210, n_s=170, seed=313)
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
            report = run_strategy_research(cfg, suite="full", output_dir=out_dir, verbose=False)
            self.assertTrue(report["meta"]["adaptive_capacity_lab"])
            lab = report["adaptive_capacity_lab"]

            n_specs = len(build_default_adaptive_specs())
            self.assertEqual(lab["meta"]["n_variants"], n_specs)
            self.assertTrue(lab["meta"]["enforce_star_200_lot"])
            self.assertEqual(
                len(lab["lifecycle_compounding_audit"]),
                len(LIFECYCLE_INITIAL_CAPITALS) * n_specs + 3,
            )
            self.assertEqual(
                len(lab["constant_aum_frontier"]),
                len(CONSTANT_AUM_GRID) * n_specs + len(COV_REFERENCE_AUMS),
            )

            # Verify adaptive algorithms expand holdings from 1M to 100M constant AUM
            const_map = {(r["ConstAUM_M"], r["Variant"]): r for r in lab["constant_aum_frontier"]}
            self.assertGreater(
                const_map[(100.0, "hybrid_smooth_adv25")]["AvgHold"],
                const_map[(1.0, "hybrid_smooth_adv25")]["AvgHold"],
            )
            self.assertGreater(
                const_map[(100.0, "adaptive_ew_adv25")]["AvgHold"],
                const_map[(1.0, "adaptive_ew_adv25")]["AvgHold"],
            )
            # Square-root impact should raise effective slippage above fixed 8 bps at large capital
            self.assertGreater(const_map[(100.0, "static_topk_20")]["EffSlip_bps"], 8.0)

            # Verify Monthly_Win% is properly populated
            seed_1m = [r for r in lab["seed_stability_audit"] if r["Regime"] == "1M_Lifecycle"]
            self.assertTrue(any(r["Monthly_Win%"] > 0.0 for r in seed_1m))

            md = (out_dir / "ai_handoff_report.md").read_text(encoding="utf-8")
            self.assertIn("[AI_HANDOFF_BEGIN]", md)
            self.assertIn("[AI_HANDOFF_END]", md)
            self.assertIn("Closed-Loop Compounding Lifecycle Evolution", md)
            self.assertIn("Stationary Constant-AUM Capacity Frontier", md)
            self.assertIn("STAR 200-Share Lot", md)
            self.assertIn("hybrid_smooth_adv25", md)

            parsed = json.loads((out_dir / "ai_handoff_report.json").read_text(encoding="utf-8"))
            self.assertEqual(parsed["adaptive_capacity_lab"]["meta"]["n_variants"], n_specs)

            for csv_name in (
                "adaptive_lifecycle_compounding.csv",
                "adaptive_constant_aum_frontier.csv",
                "adaptive_impact_sensitivity.csv",
                "adaptive_smoothness_and_lot.csv",
                "adaptive_seed_stability.csv",
                "adaptive_crisis_windows.csv",
                "adaptive_yearly_1m_lifecycle.csv",
                "adaptive_yearly_50m_constant_aum.csv",
            ):
                self.assertTrue((out_dir / csv_name).exists(), f"Missing exported CSV: {csv_name}")


if __name__ == "__main__":
    unittest.main()
