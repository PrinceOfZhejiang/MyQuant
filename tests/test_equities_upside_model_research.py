"""Unit and causality tests for the Round-5 Right-Tail Upside & Dual-Engine Sleeve Lab."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from myquant.equities.config import SmallCapMLConfig
from myquant.equities.research import run_strategy_research
from myquant.equities.universe import CausalUniverseMasks
from myquant.equities.upside_model_research import (
    FlexibleObjectiveConfig,
    build_dual_sleeve_equity_weights,
    build_mv_relaxed_limitup_exit_hold_mask,
    run_walkforward_flexible_horizons,
)
from test_equities_alternative_strategies import _build_synthetic_archive


class TestUpsideModelResearchLab(unittest.TestCase):
    def test_mv_relaxed_hold_mask_keeps_limitup_exit_while_relaxing_mv_cap(self) -> None:
        n_t, n_s = 10, 4
        base_liq = np.ones((n_t, n_s), dtype=bool)
        mv_rank = np.tile(np.array([0.20, 0.50, 0.70, 0.50]), (n_t, 1))
        lu = np.zeros((n_t, n_s), dtype=bool)
        lu[5, 3] = True  # Stock 3 has MV 0.50 and hits limit-up on day 5
        smallcap = base_liq & (mv_rank <= 0.40)
        tradable = smallcap & (~lu)
        univ = CausalUniverseMasks(
            base_liquid=base_liq,
            smallcap_pool=smallcap,
            tradable_universe=tradable,
            st_causal=np.zeros((n_t, n_s), dtype=bool),
            distress_causal=np.zeros((n_t, n_s), dtype=bool),
            yjyg_landmine=np.zeros((n_t, n_s), dtype=bool),
            limit_up=lu,
            limit_down=np.zeros((n_t, n_s), dtype=bool),
            limit_up_open=lu,
            limit_down_open=np.zeros((n_t, n_s), dtype=bool),
            mv_rank=mv_rank,
            pv_mv=np.full((n_t, n_s), 1e9),
            amt_20=np.full((n_t, n_s), 1e8),
            vol_20=np.full((n_t, n_s), 0.02),
        )
        hold_m = build_mv_relaxed_limitup_exit_hold_mask(univ, SmallCapMLConfig(), hold_mv_pct=0.60)
        # Stock 0 (mv 0.20): kept
        self.assertTrue(bool(hold_m[5, 0]))
        # Stock 1 (mv 0.50, no limit-up): kept due to relaxed 60% graduation cap
        self.assertTrue(bool(hold_m[5, 1]))
        # Stock 2 (mv 0.70): excluded above 60%
        self.assertFalse(bool(hold_m[5, 2]))
        # Stock 3 (mv 0.50, hits limit-up): excluded so limit-up profit-taking is preserved
        self.assertFalse(bool(hold_m[5, 3]))

    def test_dual_sleeve_equity_weights_combines_overlap_and_sums_to_one(self) -> None:
        w_up = np.array(
            [
                [0.5, 0.5, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.5, 0.0, 0.5, 0.0],
            ],
            dtype=np.float64,
        )
        w_pr = np.array(
            [
                [0.5, 0.0, 0.5, 0.0],
                [0.5, 0.5, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        w_comb = build_dual_sleeve_equity_weights(w_up, w_pr, upside_share=0.60)
        # Row 0: stock 0 selected by both sleeves -> 0.6*0.5 + 0.4*0.5 = 0.50
        np.testing.assert_allclose(w_comb[0], [0.50, 0.30, 0.20, 0.0], atol=1e-12)
        # Row 1: only prod sleeve active -> falls back cleanly to 100% prod sleeve
        np.testing.assert_allclose(w_comb[1], [0.50, 0.50, 0.0, 0.0], atol=1e-12)
        # Row 2: only upside sleeve active -> falls back cleanly to 100% upside sleeve
        np.testing.assert_allclose(w_comb[2], [0.50, 0.0, 0.50, 0.0], atol=1e-12)
        np.testing.assert_allclose(np.sum(w_comb, axis=1), np.ones(3), atol=1e-12)

    def test_flexible_walkforward_horizons_is_strictly_causal(self) -> None:
        rng = np.random.default_rng(29)
        n_t, n_s, n_f = 220, 80, 6
        dates = pd.date_range("2022-01-03", periods=n_t, freq="B", tz="UTC")
        X = rng.normal(0.0, 1.0, size=(n_t, n_s, n_f)).astype(np.float32)
        mask = np.ones((n_t, n_s), dtype=bool)
        vol20 = np.full((n_t, n_s), 0.025, dtype=np.float64)
        tgts = {h: rng.normal(0.0, 0.08, size=(n_t, n_s)) for h in (5, 10, 20)}
        cfg = SmallCapMLConfig(train_window=160, n_seeds=1, num_threads=2, et_n_rounds=10, et_min_data_in_leaf=20)
        obj = FlexibleObjectiveConfig(
            use_vol_scaling=False, clip_low=-0.25, clip_high=0.60, w_bot=0.35,
            extra_trees=True, train_classifier=True, n_seeds=1, tag="test_causal",
        )

        reg1, cls1 = run_walkforward_flexible_horizons(
            X, mask, mask, tgts, vol20, dates, cfg, obj,
            min_train_end=100, min_daily_obs=30, min_groups=5, verbose=False,
        )
        cut = 160
        tgts_p = {h: v.copy() for h, v in tgts.items()}
        for h in tgts_p:
            tgts_p[h][cut:] = 0.55
        reg2, cls2 = run_walkforward_flexible_horizons(
            X, mask, mask, tgts_p, vol20, dates, cfg, obj,
            min_train_end=100, min_daily_obs=30, min_groups=5, verbose=False,
        )
        for k in reg1:
            np.testing.assert_allclose(reg1[k][:cut], reg2[k][:cut], equal_nan=True, atol=1e-10)
        for k in cls1:
            np.testing.assert_allclose(cls1[k][:cut], cls2[k][:cut], equal_nan=True, atol=1e-10)

    def test_end_to_end_default_full_suite_runs_upside_lab_and_exports_handoff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eq_dir, etf_dir = _build_synthetic_archive(root, n_t=210, n_s=100, seed=105)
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
            report = run_strategy_research(cfg, suite="upside_model", output_dir=out_dir, verbose=False)
            self.assertTrue(report["meta"]["upside_model_lab"])
            up = report["upside_model_lab"]
            self.assertEqual(len(up["model_ic_diagnostics"]), 10)
            self.assertGreaterEqual(len(up["upside_scorecard"]), 21)
            self.assertEqual(len(up["trade_profit_profiles"]), len(up["upside_scorecard"]))

            for fname in (
                "ai_handoff_report.md",
                "ai_handoff_report.json",
                "upside_model_ic_diagnostics.csv",
                "upside_scorecard.csv",
                "upside_trade_profiles.csv",
                "upside_yearly_returns.csv",
            ):
                self.assertTrue((out_dir / fname).exists(), f"Missing output file: {fname}")

            md = (out_dir / "ai_handoff_report.md").read_text(encoding="utf-8")
            self.assertIn("[AI_HANDOFF_BEGIN]", md)
            self.assertIn("[AI_HANDOFF_END]", md)
            self.assertIn("Model Rank IC / IR & OOS Top-20 Right-Tail Winner Hit-Rate Audit", md)
            self.assertIn("prod_baseline_3model", md)
            self.assertIn("upside_full3_10_20_40", md)
            self.assertIn("sleeve_50_upside10_50_prod10", md)
            self.assertIn("exec_upside_relax_mv60_only", md)
            parsed = json.loads((out_dir / "ai_handoff_report.json").read_text(encoding="utf-8"))
            self.assertEqual(parsed["upside_model_lab"]["meta"]["n_variants"], len(up["upside_scorecard"]))


if __name__ == "__main__":
    unittest.main()
