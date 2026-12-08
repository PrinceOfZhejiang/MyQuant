"""Unit, parity, and causality tests for the Round-4 Profit Capture & Exit Forensic Lab."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from myquant.equities.config import SmallCapMLConfig
from myquant.equities.profit_exit_research import (
    CORE_ABLATION_SPECS,
    MODEL_UPGRADE_SPECS,
    audit_baseline_exits,
    build_enhanced_exit_weights,
    build_regime_scaled_weights,
    compute_causal_price_indicators,
    compute_trade_profit_profile,
    run_walkforward_right_tail_upside_ml,
)
from myquant.equities.research import run_strategy_research
from myquant.equities.strategy import build_buffered_topk_weights
from myquant.equities.universe import CausalUniverseMasks
from test_equities_alternative_strategies import _build_synthetic_archive


class TestProfitExitResearchLab(unittest.TestCase):
    def test_prod_coupled_rank_only_matches_production_allocator_bit_for_bit(self) -> None:
        rng = np.random.default_rng(42)
        n_t, n_s = 60, 45
        score = rng.normal(0.0, 1.0, size=(n_t, n_s))
        univ = rng.random((n_t, n_s)) > 0.15
        sw_l1 = np.array([f"IND_{i % 6}" for i in range(n_s)])
        close_p = 10.0 * np.cumprod(1.0 + rng.normal(0.001, 0.02, size=(n_t, n_s)), axis=0)
        open_p = close_p * (1.0 + rng.normal(0.0, 0.005, size=(n_t, n_s)))
        high_p = np.maximum(open_p, close_p) * 1.02
        low_p = np.minimum(open_p, close_p) * 0.98
        traded = np.ones((n_t, n_s), dtype=bool)
        lu = np.zeros((n_t, n_s), dtype=bool)
        ind = compute_causal_price_indicators(high_p, low_p, close_p, traded)

        w_prod = build_buffered_topk_weights(
            score, univ, sw_l1, top_k=8, sell_buffer_k=20, max_ind_weight=0.30, min_hold_days=5
        )
        w_enh = build_enhanced_exit_weights(
            score,
            univ,
            univ,
            univ,
            sw_l1,
            open_p,
            close_p,
            lu,
            ind,
            top_k=8,
            sell_buffer_k=20,
            max_ind_weight=0.30,
            min_hold_days=5,
            hold_pool_mode="prod_coupled",
            exit_mode="rank_only",
            weight_mode="equal",
        )
        np.testing.assert_allclose(w_enh, w_prod, atol=1e-12)

    def test_decouple_limitup_keeps_limitup_holding_without_buying_new_limitup(self) -> None:
        n_t, n_s = 12, 15
        score = np.tile(np.linspace(15.0, 1.0, n_s), (n_t, 1))
        smallcap = np.ones((n_t, n_s), dtype=bool)
        lu = np.zeros((n_t, n_s), dtype=bool)
        # Stock 0 is already held on day 0, then hits limit-up on day 3
        lu[3, 0] = True
        # Stock 10 is not held and hits limit-up on day 3 with top score
        lu[3, 10] = True
        score[3, 10] = 99.0
        entry_mask = smallcap & (~lu)
        hold_mask = smallcap.copy()
        sw_l1 = np.array([f"I{i % 5}" for i in range(n_s)])
        close_p = np.full((n_t, n_s), 10.0)
        open_p = np.full((n_t, n_s), 10.0)
        ind = compute_causal_price_indicators(close_p, close_p, close_p, np.ones((n_t, n_s), dtype=bool))

        w_coupled = build_enhanced_exit_weights(
            score,
            entry_mask,
            entry_mask,
            smallcap,
            sw_l1,
            open_p,
            close_p,
            lu,
            ind,
            top_k=5,
            sell_buffer_k=10,
            min_hold_days=10,
            hold_pool_mode="prod_coupled",
            exit_mode="rank_only",
        )
        w_decoupled = build_enhanced_exit_weights(
            score,
            entry_mask,
            hold_mask,
            smallcap,
            sw_l1,
            open_p,
            close_p,
            lu,
            ind,
            top_k=5,
            sell_buffer_k=10,
            min_hold_days=10,
            hold_pool_mode="decouple_limitup",
            exit_mode="rank_only",
        )
        # Coupled mode force-sells stock 0 on day 3 despite top rank & min_hold_days=10
        self.assertEqual(w_coupled[3, 0], 0.0)
        # Decoupled mode keeps stock 0 through limit-up, while still refusing to buy limit-up stock 10
        self.assertGreater(w_decoupled[3, 0], 0.0)
        self.assertEqual(w_decoupled[3, 10], 0.0)

    def test_all_exit_and_regime_modes_are_strictly_causal(self) -> None:
        rng = np.random.default_rng(7)
        n_t, n_s = 70, 35
        cut = 40
        dates = pd.date_range("2022-01-03", periods=n_t, freq="B", tz="UTC")
        score = rng.normal(0.0, 1.0, size=(n_t, n_s))
        close_p = 10.0 * np.cumprod(1.0 + rng.normal(0.002, 0.03, size=(n_t, n_s)), axis=0)
        open_p = close_p * (1.0 + rng.normal(0.0, 0.008, size=(n_t, n_s)))
        high_p = np.maximum(open_p, close_p) * 1.03
        low_p = np.minimum(open_p, close_p) * 0.97
        ret = np.vstack([np.zeros((1, n_s)), close_p[1:] / close_p[:-1] - 1.0])
        traded = np.ones((n_t, n_s), dtype=bool)
        lu = ret >= 0.095
        ld = ret <= -0.095
        smallcap = np.ones((n_t, n_s), dtype=bool)
        entry_m = smallcap & (~lu)
        sw_l1 = np.array([f"G{i % 6}" for i in range(n_s)])
        mv_rank = np.tile(np.linspace(0.05, 0.95, n_s), (n_t, 1))

        # Perturb all future inputs strictly at t >= cut
        score_p = score.copy()
        score_p[cut:] = -score_p[cut:] * 3.0
        close_p2 = close_p.copy()
        close_p2[cut:] *= 0.65
        open_p2 = open_p.copy()
        open_p2[cut:] *= 0.65
        high_p2 = high_p.copy()
        high_p2[cut:] *= 0.65
        low_p2 = low_p.copy()
        low_p2[cut:] *= 0.65
        ret2 = ret.copy()
        ret2[cut:] = -0.04

        ind1 = compute_causal_price_indicators(high_p, low_p, close_p, traded)
        ind2 = compute_causal_price_indicators(high_p2, low_p2, close_p2, traded)

        for mode in (
            "rank_only",
            "trend_exempt_ma10",
            "trend_exempt_ma20",
            "chandelier_atr30",
            "chandelier_atr25",
            "trailing_pct12",
            "trend_ma10_plus_weak_stop",
        ):
            w1 = build_enhanced_exit_weights(
                score, entry_m, smallcap, smallcap, sw_l1, open_p, close_p, lu, ind1,
                top_k=6, sell_buffer_k=15, min_hold_days=5, hold_pool_mode="decouple_limitup", exit_mode=mode,
                weight_mode="score_tilted" if mode == "rank_only" else "equal",
            )
            w2 = build_enhanced_exit_weights(
                score_p, entry_m, smallcap, smallcap, sw_l1, open_p2, close_p2, lu, ind2,
                top_k=6, sell_buffer_k=15, min_hold_days=5, hold_pool_mode="decouple_limitup", exit_mode=mode,
                weight_mode="score_tilted" if mode == "rank_only" else "equal",
            )
            np.testing.assert_allclose(w1[:cut], w2[:cut], atol=1e-12, err_msg=f"Lookahead in exit_mode={mode}")

        in_bear = np.zeros(n_t, dtype=bool)
        in_bear[20:26] = True
        bear_fe = np.zeros(n_t, dtype=bool)
        frozen = np.zeros(n_t, dtype=bool)
        frozen[15:20] = True
        cfg = SmallCapMLConfig()
        w_base = np.full((n_t, n_s), 1.0 / n_s)
        for rmode in (
            "prod_default",
            "frozen_trend_gated",
            "frozen_half_uptrend",
            "frozen_off",
            "faster_bear_reentry",
            "no_fast_crash_fuse",
            "april_half_uptrend",
        ):
            _, s1 = build_regime_scaled_weights(
                w_base, close_p=close_p, ret=ret, traded=traded, base_liquid=smallcap, mv_rank=mv_rank,
                limit_down=ld, dates=dates, in_bear_prod=in_bear, bear_fast_exit=bear_fe, frozen_liq=frozen,
                cfg=cfg, regime_mode=rmode,
            )
            _, s2 = build_regime_scaled_weights(
                w_base, close_p=close_p2, ret=ret2, traded=traded, base_liquid=smallcap, mv_rank=mv_rank,
                limit_down=ld, dates=dates, in_bear_prod=in_bear, bear_fast_exit=bear_fe, frozen_liq=frozen,
                cfg=cfg, regime_mode=rmode,
            )
            np.testing.assert_allclose(s1[:cut], s2[:cut], atol=1e-12, err_msg=f"Lookahead in regime_mode={rmode}")

    def test_baseline_exit_forensic_audit_and_trade_profit_profile(self) -> None:
        n_t, n_s = 40, 6
        w_final = np.zeros((n_t, n_s), dtype=np.float64)
        # Stock 0 held days 0..4, exits on day 5 due to limit-up forced exit
        w_final[0:5, 0] = 0.5
        # Stock 1 held days 0..7, exits on day 8 due to rank exit while in uptrend
        w_final[0:8, 1] = 0.5
        # Stock 2 held days 0..10, exits on day 11 due to bear regime
        w_final[0:11, 2] = 0.5

        close_p = np.full((n_t, n_s), 10.0)
        close_p[4:, 0] = 15.0
        close_p[5:, 1] = 13.0
        open_p = close_p.copy()
        traded = np.ones((n_t, n_s), dtype=bool)
        lu = np.zeros((n_t, n_s), dtype=bool)
        lu[5, 0] = True
        smallcap = np.ones((n_t, n_s), dtype=bool)
        tradable = smallcap & (~lu)
        univ = CausalUniverseMasks(
            base_liquid=smallcap,
            smallcap_pool=smallcap,
            tradable_universe=tradable,
            st_causal=np.zeros((n_t, n_s), dtype=bool),
            distress_causal=np.zeros((n_t, n_s), dtype=bool),
            yjyg_landmine=np.zeros((n_t, n_s), dtype=bool),
            limit_up=lu,
            limit_down=np.zeros((n_t, n_s), dtype=bool),
            limit_up_open=lu,
            limit_down_open=np.zeros((n_t, n_s), dtype=bool),
            mv_rank=np.full((n_t, n_s), 0.2),
            pv_mv=np.full((n_t, n_s), 1e9),
            amt_20=np.full((n_t, n_s), 1e8),
            vol_20=np.full((n_t, n_s), 0.02),
        )
        ind = compute_causal_price_indicators(close_p, close_p, close_p, traded)
        bear = np.zeros(n_t, dtype=bool)
        bear[11] = True
        frozen = np.zeros(n_t, dtype=bool)
        april = np.zeros(n_t, dtype=bool)
        eval_mask = np.ones(n_t, dtype=bool)
        is_slice = np.arange(n_t) < 20
        oos_slice = ~is_slice

        rows = audit_baseline_exits(
            w_final, open_p, close_p, traded, univ, ind, bear, frozen, april, eval_mask, is_slice, oos_slice, SmallCapMLConfig()
        )
        by_reason = {r["exit_reason"]: r["exits"] for r in rows}
        self.assertEqual(by_reason.get("limit_up_forced_exit"), 1)
        self.assertEqual(by_reason.get("rank_exit_in_uptrend"), 1)
        self.assertEqual(by_reason.get("regime_bear_or_crash"), 1)
        self.assertEqual(by_reason.get("all_baseline_exits"), 3)

        # Trade profit profile check: 1 big winner (+50%), 1 winner (+30%), 1 loser (-10%)
        units = np.zeros((10, 3), dtype=np.float64)
        px = np.full((10, 3), 10.0)
        units[1:4, 0] = 100.0
        px[4, 0] = 15.0
        units[1:5, 1] = 100.0
        px[5, 1] = 13.0
        units[1:3, 2] = 100.0
        px[3, 2] = 9.0
        prof = compute_trade_profit_profile(units, px)
        self.assertEqual(prof["closed_trades"], 3)
        self.assertEqual(prof["big_win_20pct_cnt"], 2)
        self.assertEqual(prof["big_win_50pct_cnt"], 1)
        self.assertAlmostEqual(float(prof["payoff_ratio"]), 4.0, places=2)

    def test_right_tail_upside_ml_is_strictly_causal(self) -> None:
        rng = np.random.default_rng(19)
        n_t, n_s, n_f = 220, 80, 6
        dates = pd.date_range("2022-01-03", periods=n_t, freq="B", tz="UTC")
        X = rng.normal(0.0, 1.0, size=(n_t, n_s, n_f)).astype(np.float32)
        mask = np.ones((n_t, n_s), dtype=bool)
        tgts = {h: rng.normal(0.0, 0.08, size=(n_t, n_s)) for h in (10, 20)}
        cfg = SmallCapMLConfig(train_window=160, n_seeds=1, num_threads=2, et_n_rounds=10, et_min_data_in_leaf=20)

        sc1 = run_walkforward_right_tail_upside_ml(
            X, mask, mask, tgts, dates, cfg,
            horizons=(10, 20), horizon_weights=(0.5, 0.5),
            min_train_end=100, min_daily_obs=30, min_groups=5, verbose=False,
        )
        # Perturb targets strictly after refit boundary cut=160
        cut = 160
        tgts_p = {h: v.copy() for h, v in tgts.items()}
        for h in tgts_p:
            tgts_p[h][cut:] = 0.50
        sc2 = run_walkforward_right_tail_upside_ml(
            X, mask, mask, tgts_p, dates, cfg,
            horizons=(10, 20), horizon_weights=(0.5, 0.5),
            min_train_end=100, min_daily_obs=30, min_groups=5, verbose=False,
        )
        np.testing.assert_allclose(sc1[:cut], sc2[:cut], equal_nan=True, atol=1e-10)

    def test_end_to_end_default_full_suite_runs_profit_exit_lab_and_exports_handoff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eq_dir, etf_dir = _build_synthetic_archive(root, n_t=210, n_s=100, seed=99)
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
            report = run_strategy_research(cfg, suite="profit_exit", output_dir=out_dir, verbose=False)
            self.assertTrue(report["meta"]["profit_exit_lab"])
            pe = report["profit_exit_lab"]
            expected_n = len(CORE_ABLATION_SPECS) + len(MODEL_UPGRADE_SPECS) + 5
            self.assertEqual(len(pe["ablation_scorecard"]), expected_n)
            self.assertEqual(len(pe["trade_profit_profiles"]), expected_n)
            self.assertEqual(len(pe["regime_whipsaw_audit"]), 3)

            for fname in (
                "ai_handoff_report.md",
                "ai_handoff_report.json",
                "profit_exit_forensic_audit.csv",
                "profit_exit_regime_whipsaw.csv",
                "profit_exit_scorecard.csv",
                "profit_exit_trade_profiles.csv",
                "profit_exit_yearly_returns.csv",
            ):
                self.assertTrue((out_dir / fname).exists(), f"Missing output file: {fname}")

            md = (out_dir / "ai_handoff_report.md").read_text(encoding="utf-8")
            self.assertIn("[AI_HANDOFF_BEGIN]", md)
            self.assertIn("[AI_HANDOFF_END]", md)
            self.assertIn("Baseline Exit Forensic Audit", md)
            self.assertIn("Profit Capture & Exit Upgrade Scorecard", md)
            self.assertIn("prod_baseline", md)
            self.assertIn("decouple_hold_limitup", md)
            self.assertIn("exit_trend_exempt_ma10", md)
            self.assertIn("combo_parsimonious_clean_bundle", md)
            parsed = json.loads((out_dir / "ai_handoff_report.json").read_text(encoding="utf-8"))
            self.assertEqual(parsed["profit_exit_lab"]["meta"]["n_variants"], expected_n)


if __name__ == "__main__":
    unittest.main()
