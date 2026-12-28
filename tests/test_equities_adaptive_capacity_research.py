"""Unit and end-to-end tests for the lifecycle liquidity-adaptive equal-weight research lab."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from myquant.equities.adaptive_capacity_research import (
    ADV_CAP_CONSTANT_AUMS,
    ADV_CAP_KEY_VARIANTS,
    ADV_CAP_LIFECYCLE_CAPITALS,
    AdaptiveAllocatorSpec,
    AdaptiveAllocatorState,
    CONSTANT_AUM_GRID,
    COV_REFERENCE_AUMS,
    DECOUPLED_GATE_CONSTANT_AUMS,
    DECOUPLED_GATE_IMPACT_COEFFS,
    DECOUPLED_GATE_KEY_VARIANTS,
    DECOUPLED_GATE_LIFECYCLE_CAPITALS,
    LIFECYCLE_INITIAL_CAPITALS,
    POOL_CROSS_CAPITALS,
    POOL_CROSS_VARIANT_NAMES,
    POOL_MV_PCT_GRID,
    apply_a_share_board_execution_constraints,
    build_adv_cap_sensitivity_specs,
    build_asymmetric_entry_ramp_scale,
    build_decoupled_adv_gate_specs,
    build_default_adaptive_specs,
    build_pool_expansion_specs,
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
            report = run_strategy_research(cfg, suite="adaptive_capacity", output_dir=out_dir, verbose=False)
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

    def test_per_stock_adv_gate_blocks_illiquid_names_while_keeping_equal_weight(self) -> None:
        n_s = 120
        score = np.linspace(3.0, -1.0, n_s)
        entry = np.ones(n_s, dtype=bool)
        close = np.full(n_s, 15.0, dtype=np.float64)
        # Most stocks have 60M ADV20, but top-3 highest-scoring stocks are illiquid (20M ADV20)
        adv20 = np.full(n_s, 60_000_000.0, dtype=np.float64)
        adv20[:3] = 20_000_000.0
        ind_codes = np.arange(n_s) % 15
        is_star = np.zeros(n_s, dtype=bool)

        # At 50M capital with min_k=30 (target_k ~ 33, slot ~ 1.5M), 3% ADV gate requires >= 50M ADV20
        spec = AdaptiveAllocatorSpec(
            name="test_gate",
            family="dispersed_gate",
            mode="adaptive_ew",
            min_k=30,
            max_k=180,
            adv_cap_pct=0.025,
            per_stock_adv_gate_pct=0.030,
            hold_adv_gate_relax=0.70,
        )
        st = AdaptiveAllocatorState.create(n_s, min_k=30)
        w1, _ = step_adaptive_portfolio_weights(
            spec,
            st,
            score,
            entry,
            close,
            adv20,
            ind_codes,
            is_star,
            capital_cny=50_000_000.0,
            regime_scale=1.0,
        )
        # Top-3 illiquid 20M stocks must be blocked by per-stock gate
        self.assertTrue(np.all(w1[:3] == 0.0))
        self.assertGreaterEqual(st.adv_gate_skip_count, 3)
        # Selected stocks must be strictly pure equal-weight
        pos_w = w1[w1 > 0.0]
        self.assertGreaterEqual(len(pos_w), 30)
        np.testing.assert_allclose(pos_w, np.full(len(pos_w), 1.0 / len(pos_w)), atol=1e-8)

        # Verify hold hysteresis: if held stock #3 drops from 60M to 40M (> 0.70 * 50M = 35M), keep it
        held_idx = int(np.flatnonzero(w1 > 0.0)[0])
        adv20_day2 = adv20.copy()
        adv20_day2[held_idx] = 40_000_000.0
        w2, _ = step_adaptive_portfolio_weights(
            spec,
            st,
            score,
            entry,
            close,
            adv20_day2,
            ind_codes,
            is_star,
            capital_cny=50_000_000.0,
            regime_scale=1.0,
        )
        self.assertGreater(w2[held_idx], 0.0)

    def test_asymmetric_entry_ramp_stages_buys_and_exits_instantly(self) -> None:
        raw = np.array([0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0], dtype=np.float64)
        r1 = build_asymmetric_entry_ramp_scale(raw, entry_ramp_days=1)
        np.testing.assert_allclose(r1, raw, atol=1e-8)

        r2 = build_asymmetric_entry_ramp_scale(raw, entry_ramp_days=2)
        np.testing.assert_allclose(r2, [0.0, 0.5, 1.0, 1.0, 1.0, 0.0, 0.0, 0.5, 1.0], atol=1e-6)

        r3 = build_asymmetric_entry_ramp_scale(raw, entry_ramp_days=3)
        np.testing.assert_allclose(
            r3, [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0, 1.0, 0.0, 0.0, 1.0 / 3.0, 2.0 / 3.0], atol=1e-4
        )

    def test_end_to_end_default_full_suite_runs_pool_liquidity_expansion_lab(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eq_dir, etf_dir = _build_synthetic_archive(root, n_t=210, n_s=170, seed=419)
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
            )
            report = run_strategy_research(cfg, suite="pool_liquidity_expansion", output_dir=out_dir, verbose=False)
            self.assertTrue(report["meta"]["pool_liquidity_expansion_lab"])
            lab = report["pool_liquidity_expansion_lab"]

            self.assertEqual(lab["meta"]["pool_mv_pct_grid"], [40.0, 50.0, 60.0])
            self.assertEqual(lab["meta"]["n_variants"], len(build_pool_expansion_specs()))
            self.assertEqual(
                len(lab["cross_pool_showdown"]),
                len(POOL_MV_PCT_GRID) * len(POOL_CROSS_CAPITALS) * len(POOL_CROSS_VARIANT_NAMES),
            )
            # Wider 60% pool must contain strictly more tradable stocks than 40% pool
            pstats = lab["meta"]["pool_stats"]
            self.assertGreater(pstats["mv60"]["avg_tradable_stocks"], pstats["mv40"]["avg_tradable_stocks"])

            md = (out_dir / "ai_handoff_report.md").read_text(encoding="utf-8")
            self.assertIn("[AI_HANDOFF_BEGIN]", md)
            self.assertIn("[AI_HANDOFF_END]", md)
            self.assertIn("Multi-Pool Showdown: Bottom 40% vs 50% vs 60%", md)
            self.assertIn("Staged Entry Ramp Impact Audit", md)
            self.assertIn("aew_k30_gate30_r2d", md)

            parsed = json.loads((out_dir / "ai_handoff_report.json").read_text(encoding="utf-8"))
            self.assertEqual(parsed["pool_liquidity_expansion_lab"]["meta"]["pool_mv_pct_grid"], [40.0, 50.0, 60.0])

            for csv_name in (
                "pool_exp_core_mv40.csv",
                "pool_exp_cross_pool.csv",
                "pool_exp_entry_ramp.csv",
                "pool_exp_seed_stability.csv",
                "pool_exp_crisis_windows.csv",
                "pool_exp_yearly_1m_lifecycle.csv",
                "pool_exp_yearly_100m_aum.csv",
            ):
                self.assertTrue((out_dir / csv_name).exists(), f"Missing exported CSV: {csv_name}")

    def test_adv_cap_sensitivity_specs_and_tighter_cap_expands_earlier(self) -> None:
        specs = build_adv_cap_sensitivity_specs()
        self.assertEqual(len(specs), 10)
        by_name = {s.name: s for s in specs}
        self.assertAlmostEqual(by_name["aew_k30_cap05"].adv_cap_pct, 0.005, places=6)
        self.assertAlmostEqual(by_name["aew_k30_cap25_prod"].adv_cap_pct, 0.025, places=6)
        self.assertEqual(by_name["aew_k20_cap05"].min_k, 20)
        for s in specs:
            self.assertAlmostEqual(
                float(s.per_stock_adv_gate_pct or 0.0),
                round(1.20 * s.adv_cap_pct, 6),
                places=6,
            )

        n_s = 160
        score = np.linspace(4.0, -1.0, n_s)
        entry = np.ones(n_s, dtype=bool)
        close = np.full(n_s, 15.0, dtype=np.float64)
        adv20 = np.full(n_s, 35_000_000.0, dtype=np.float64)
        ind_codes = np.arange(n_s) % 20
        is_star = np.zeros(n_s, dtype=bool)

        held_counts: dict[str, int] = {}
        for name in ("aew_k30_cap05", "aew_k30_cap10", "aew_k30_cap25_prod"):
            sp = by_name[name]
            st = AdaptiveAllocatorState.create(n_s, min_k=sp.min_k)
            w, _ = step_adaptive_portfolio_weights(
                sp,
                st,
                score,
                entry,
                close,
                adv20,
                ind_codes,
                is_star,
                capital_cny=25_000_000.0,
                regime_scale=1.0,
            )
            held_counts[name] = int(np.sum(w > 1e-4))
        self.assertGreater(held_counts["aew_k30_cap05"], held_counts["aew_k30_cap10"])
        self.assertGreater(held_counts["aew_k30_cap10"], held_counts["aew_k30_cap25_prod"])

    def test_end_to_end_adv_cap_sensitivity_suite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eq_dir, etf_dir = _build_synthetic_archive(root, n_t=210, n_s=170, seed=523)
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
            )
            report = run_strategy_research(cfg, suite="adv_cap_sensitivity", output_dir=out_dir, verbose=False)
            self.assertTrue(report["meta"]["adv_cap_sensitivity_lab"])
            lab = report["adv_cap_sensitivity_lab"]

            n_specs = len(build_adv_cap_sensitivity_specs())
            self.assertEqual(lab["meta"]["n_variants"], n_specs)
            self.assertEqual(len(lab["lifecycle_compounding_audit"]), len(ADV_CAP_LIFECYCLE_CAPITALS) * n_specs)
            self.assertEqual(len(lab["constant_aum_frontier"]), len(ADV_CAP_CONSTANT_AUMS) * n_specs)
            self.assertEqual(len(lab["seed_stability_audit"]), 2 * len(ADV_CAP_KEY_VARIANTS))
            self.assertTrue(lab["yearly_holdings_1m_lifecycle"])
            self.assertIn("MaxHold", lab["lifecycle_compounding_audit"][0])
            self.assertIn("EndNAV_M_prod25", lab["yearly_holdings_1m_lifecycle"][0])

            md = (out_dir / "ai_handoff_report.md").read_text(encoding="utf-8")
            self.assertIn("[AI_HANDOFF_BEGIN]", md)
            self.assertIn("[AI_HANDOFF_END]", md)
            self.assertIn("Year-by-Year Average Active Holdings Trajectory", md)
            self.assertIn("aew_k30_cap05", md)
            self.assertIn("aew_k30_cap25_prod", md)

            parsed = json.loads((out_dir / "ai_handoff_report.json").read_text(encoding="utf-8"))
            self.assertEqual(parsed["adv_cap_sensitivity_lab"]["meta"]["n_variants"], n_specs)

            for csv_name in (
                "adv_cap_lifecycle_compounding.csv",
                "adv_cap_yearly_holdings_1m.csv",
                "adv_cap_constant_aum_frontier.csv",
                "adv_cap_seed_stability.csv",
                "adv_cap_crisis_windows.csv",
                "adv_cap_yearly_1m_lifecycle.csv",
                "adv_cap_yearly_25m_aum.csv",
            ):
                self.assertTrue((out_dir / csv_name).exists(), f"Missing exported CSV: {csv_name}")

    def test_decoupled_adv_gate_specs_eliminate_high_aum_gate_choke(self) -> None:
        specs = build_decoupled_adv_gate_specs()
        self.assertEqual(len(specs), 12)
        by_name = {s.name: s for s in specs}
        self.assertAlmostEqual(by_name["aew_cap08_gate20"].adv_cap_pct, 0.008, places=6)
        self.assertAlmostEqual(float(by_name["aew_cap08_gate20"].per_stock_adv_gate_pct or 0.0), 0.020, places=6)
        self.assertIsNone(by_name["aew_cap08_nogate"].per_stock_adv_gate_pct)
        self.assertAlmostEqual(by_name["aew_cap10_gate12_ref"].adv_cap_pct, 0.010, places=6)
        self.assertAlmostEqual(float(by_name["aew_cap10_gate12_ref"].per_stock_adv_gate_pct or 0.0), 0.012, places=6)
        self.assertAlmostEqual(by_name["aew_cap25_gate30_prod"].adv_cap_pct, 0.025, places=6)

        # Typical small-cap universe (30M-42M ADV20) at 100M capital (180 stocks -> 556k/slot):
        # Coupled 1.2% gate demands >= 46.3M ADV20 (choking small caps), whereas decoupled 2.0% gate needs only 27.8M.
        n_s = 220
        score = np.linspace(4.0, -1.0, n_s)
        entry = np.ones(n_s, dtype=bool)
        close = np.full(n_s, 15.0, dtype=np.float64)
        adv20 = np.linspace(42_000_000.0, 30_000_000.0, n_s, dtype=np.float64)
        ind_codes = np.arange(n_s) % 25
        is_star = np.zeros(n_s, dtype=bool)

        st_decoupled = AdaptiveAllocatorState.create(n_s, min_k=30)
        w_dec, _ = step_adaptive_portfolio_weights(
            by_name["aew_cap08_gate20"],
            st_decoupled,
            score,
            entry,
            close,
            adv20,
            ind_codes,
            is_star,
            capital_cny=100_000_000.0,
            regime_scale=1.0,
        )
        self.assertEqual(st_decoupled.adv_gate_skip_count, 0)
        self.assertEqual(int(np.sum(w_dec > 1e-4)), 180)

        st_coupled = AdaptiveAllocatorState.create(n_s, min_k=30)
        step_adaptive_portfolio_weights(
            by_name["aew_cap10_gate12_ref"],
            st_coupled,
            score,
            entry,
            close,
            adv20,
            ind_codes,
            is_star,
            capital_cny=100_000_000.0,
            regime_scale=1.0,
        )
        self.assertGreater(st_coupled.adv_gate_skip_count, 0)

    def test_end_to_end_default_full_suite_runs_decoupled_adv_gate_lab(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eq_dir, etf_dir = _build_synthetic_archive(root, n_t=210, n_s=170, seed=617)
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
            )
            report = run_strategy_research(cfg, suite="decoupled_adv_gate", output_dir=out_dir, verbose=False)
            self.assertTrue(report["meta"]["decoupled_adv_gate_lab"])
            lab = report["decoupled_adv_gate_lab"]

            n_specs = len(build_decoupled_adv_gate_specs())
            self.assertEqual(lab["meta"]["n_variants"], n_specs)
            self.assertEqual(
                len(lab["lifecycle_compounding_audit"]),
                len(DECOUPLED_GATE_LIFECYCLE_CAPITALS) * n_specs,
            )
            self.assertEqual(
                len(lab["constant_aum_frontier"]),
                len(DECOUPLED_GATE_CONSTANT_AUMS) * n_specs,
            )
            self.assertEqual(
                len(lab["execution_impact_stress"]),
                3 * len(DECOUPLED_GATE_KEY_VARIANTS) * len(DECOUPLED_GATE_IMPACT_COEFFS),
            )
            self.assertEqual(len(lab["seed_stability_audit"]), 2 * len(DECOUPLED_GATE_KEY_VARIANTS))

            md = (out_dir / "ai_handoff_report.md").read_text(encoding="utf-8")
            self.assertIn("[AI_HANDOFF_BEGIN]", md)
            self.assertIn("[AI_HANDOFF_END]", md)
            self.assertIn("Execution Impact Stress Audit", md)
            self.assertIn("aew_cap08_gate20", md)
            self.assertIn("open5m_075", md)

            parsed = json.loads((out_dir / "ai_handoff_report.json").read_text(encoding="utf-8"))
            self.assertEqual(parsed["decoupled_adv_gate_lab"]["meta"]["n_variants"], n_specs)

            for csv_name in (
                "decoupled_lifecycle_compounding.csv",
                "decoupled_yearly_holdings_1m.csv",
                "decoupled_constant_aum_frontier.csv",
                "decoupled_impact_stress.csv",
                "decoupled_seed_stability.csv",
                "decoupled_crisis_windows.csv",
                "decoupled_yearly_1m_lifecycle.csv",
                "decoupled_yearly_100m_aum.csv",
            ):
                self.assertTrue((out_dir / csv_name).exists(), f"Missing exported CSV: {csv_name}")


if __name__ == "__main__":
    unittest.main()
