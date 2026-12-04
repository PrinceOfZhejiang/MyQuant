"""Unit tests for the modular strategy research, diagnostics, and optimization engine."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

from myquant.equities.features import PackedFeatureMatrix
from myquant.equities.research import (
    ABLATION_EXPERIMENT_MAP,
    DEFAULT_ABLATION_EXPERIMENTS,
    DEFAULT_MODEL_EXPERIMENTS,
    MODEL_EXPERIMENT_MAP,
    apply_gradual_reentry_scale,
    confirm_consecutive_true,
    fit_weighted_ridge,
    inspect_paper_ledgers,
    render_ai_handoff_markdown,
    run_walkforward_ridge,
)

SCRIPTS_EQUITIES_DIR = Path(__file__).resolve().parents[1] / "scripts" / "equities"
if str(SCRIPTS_EQUITIES_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_EQUITIES_DIR))

import run_strategy_research as research_cli  # noqa: E402


class TestStrategyResearchComponents(unittest.TestCase):
    def test_confirm_consecutive_true_filters_single_day_spikes(self) -> None:
        raw = np.array([False, True, False, True, True, True, False, True, True])
        c1 = confirm_consecutive_true(raw, days=1)
        np.testing.assert_array_equal(c1, raw)

        c2 = confirm_consecutive_true(raw, days=2)
        expected_c2 = np.array([False, False, False, False, True, True, False, False, True])
        np.testing.assert_array_equal(c2, expected_c2)

        c3 = confirm_consecutive_true(raw, days=3)
        expected_c3 = np.array([False, False, False, False, False, True, False, False, False])
        np.testing.assert_array_equal(c3, expected_c3)

    def test_apply_gradual_reentry_scale_ramps_up_but_exits_instantly(self) -> None:
        raw = np.array([0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.5, 1.0, 1.0])
        ramped = apply_gradual_reentry_scale(raw, ramp_days=3)
        expected = np.array([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0, 1.0, 0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
        np.testing.assert_allclose(ramped, expected, atol=1e-9)

        # Downward drop from 1.0 -> 0.5 must also apply immediately
        raw_half = np.array([1.0, 1.0, 1.0, 0.5, 1.0])
        ramped_half = apply_gradual_reentry_scale(raw_half, ramp_days=2)
        np.testing.assert_allclose(ramped_half, np.array([0.5, 1.0, 1.0, 0.5, 1.0]), atol=1e-9)

    def test_fit_weighted_ridge_recovers_linear_signal_with_nans(self) -> None:
        rng = np.random.default_rng(42)
        n = 400
        X = rng.uniform(0.0, 1.0, size=(n, 4))
        true_w = np.array([2.0, -1.5, 0.0, 0.8])
        y = 0.3 + X @ true_w + rng.normal(0.0, 0.05, size=n)
        X_with_nan = X.copy()
        X_with_nan[0, 2] = np.nan
        weights = np.linspace(0.5, 1.5, n)

        coef, intercept = fit_weighted_ridge(X_with_nan, y, weights, alpha=1.0)
        self.assertGreater(coef[0], 1.5)
        self.assertLess(coef[1], -1.0)
        self.assertGreater(coef[3], 0.5)
        pred = np.nan_to_num(X_with_nan, nan=0.5) @ coef + intercept
        corr = float(np.corrcoef(pred, y)[0, 1])
        self.assertGreater(corr, 0.99)
        self.assertTrue(np.isfinite(intercept))

    def test_run_walkforward_ridge_is_causal_and_finite_post_warmup(self) -> None:
        rng = np.random.default_rng(123)
        n_t, n_s, n_f = 180, 40, 6
        dates = pd.date_range("2022-01-03", periods=n_t, freq="B", tz="UTC")
        mask = np.ones((n_t, n_s), dtype=bool)
        row_t, col_s = np.nonzero(mask)
        offsets = np.arange(0, (n_t + 1) * n_s, n_s, dtype=np.int64)
        vals = rng.uniform(0.0, 1.0, size=(n_t * n_s, n_f)).astype(np.float32)
        X_packed = PackedFeatureMatrix(
            values=vals,
            offsets=offsets,
            row_t=row_t.astype(np.int32),
            col_s=col_s.astype(np.int32),
            shape_ts=(n_t, n_s),
            feature_names=tuple(f"f{i}" for i in range(n_f)),
        )
        # Construct causal targets driven strongly by feature 0
        f0 = vals[:, 0].reshape(n_t, n_s).astype(np.float64)
        tgt = 0.05 * (f0 - 0.5) + rng.normal(0.0, 0.01, size=(n_t, n_s))
        vol20 = np.full((n_t, n_s), 0.025, dtype=np.float64)

        score = run_walkforward_ridge(
            X_packed,
            mask,
            mask,
            {5: tgt, 10: tgt},
            vol20,
            dates,
            horizons=(5, 10),
            horizon_weights=(0.5, 0.5),
            refit_months=2,
            train_window=120,
            half_life=60.0,
            alpha=50.0,
            min_train_end=40,
            min_daily_obs=20,
            min_groups=4,
        )
        self.assertEqual(score.shape, (n_t, n_s))
        # Early refit blocks before sufficient causal history must remain NaN
        self.assertTrue(np.all(np.isnan(score[:35])))
        # Late blocks should be finite and positively correlated with feature 0
        late_ok = np.isfinite(score[-1])
        self.assertTrue(np.all(late_ok))
        corr_last = float(np.corrcoef(score[-1], f0[-1])[0, 1])
        self.assertGreater(corr_last, 0.85)

    def test_registries_and_cli_parsing(self) -> None:
        self.assertGreaterEqual(len(DEFAULT_MODEL_EXPERIMENTS), 5)
        self.assertGreaterEqual(len(DEFAULT_ABLATION_EXPERIMENTS), 5)
        self.assertIn("baseline_prod_85f", MODEL_EXPERIMENT_MAP)
        self.assertIn("four_model_tree_plus_ridge", MODEL_EXPERIMENT_MAP)
        self.assertIn("prod_binary_switch", ABLATION_EXPERIMENT_MAP)
        self.assertIn("confirm_2d_plus_gradual_3d", ABLATION_EXPERIMENT_MAP)

        args = research_cli.parse_args(
            [
                "--suite",
                "diagnostics",
                "--models",
                "baseline_prod_85f, core_64f_ensemble",
                "--ablations",
                "prod_binary_switch",
                "--n-seeds",
                "2",
                "--print-handoff",
            ]
        )
        self.assertEqual(args.suite, "diagnostics")
        self.assertEqual(args.n_seeds, 2)
        self.assertTrue(args.print_handoff)
        self.assertEqual(
            research_cli._split_csv_arg(args.models),
            ["baseline_prod_85f", "core_64f_ensemble"],
        )

    def test_paper_ledger_inspection_and_handoff_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pd.DataFrame(
                [
                    {"date": "2026-05-05", "nav": 1000000.0, "daily_ret_pct": 0.0, "cum_ret_pct": 0.0, "cash": 5000.0, "n_positions": 2},
                    {"date": "2026-05-06", "nav": 975000.0, "daily_ret_pct": -2.5, "cum_ret_pct": -2.5, "cash": 3200.0, "n_positions": 15},
                ]
            ).to_csv(root / "gmtrade_daily_equity.csv", index=False)

            ledgers = inspect_paper_ledgers(root)
            self.assertEqual(ledgers["equity_rows"], 2)
            self.assertEqual(len(ledgers["recent_equity"]), 2)

            mock_report = {
                "meta": {
                    "generated_utc": "2026-05-06T12:00:00Z",
                    "suite": "full",
                    "data_start": "2018-01-02",
                    "data_end": "2026-05-06",
                    "n_days": 2000,
                    "n_symbols": 5000,
                    "eval_start": "2018-01-02",
                    "eval_end": "2026-05-06",
                    "is_end": "2022-12-31",
                    "n_seeds": 1,
                    "num_threads": 4,
                    "elapsed_sec": 12.3,
                },
                "paper_ledgers": ledgers,
                "regime_audit": {
                    "summary": {
                        "total_switches": 24,
                        "switches_per_year": 3.0,
                        "median_spell_days": 22.0,
                        "whipsaw_spells_le3d": 4,
                        "whipsaw_share_pct": 16.0,
                        "regime_time_share_pct": {"NORMAL_EQUITY": 65.0, "BEAR_SHIELD": 35.0},
                        "tail760_refit_drift_days": 12,
                        "tail760_refit_checked_days": 60,
                        "etf_rebal_lastday_drift_days": 8,
                        "etf_rebal_checked_days": 30,
                        "etf_rebal_max_l1_pct": 14.5,
                    },
                    "recent_regime_rows": [
                        {
                            "date": "2026-05-06",
                            "regime": "BEAR_LIQ_FAST_EXIT",
                            "eq_scale": 1.0,
                            "in_bear": True,
                            "fast_exit": True,
                            "frozen_liq": False,
                            "sc_vs_ma20_pct": -1.2,
                            "sc_vs_ma60_pct": -3.1,
                            "breadth_pct": 38.0,
                            "mbuy_z": 1.92,
                            "margin_chg20_pct": -2.1,
                            "sc_ret1d_pct": -2.3,
                        }
                    ],
                    "reentry_by_trigger": [],
                    "recent_whipsaws": [],
                },
                "feature_audit": None,
                "model_comparison": [],
                "baseline_detail": {},
                "ablation_comparison": [],
            }
            md = render_ai_handoff_markdown(mock_report)
            self.assertIn("[AI_HANDOFF_BEGIN]", md)
            self.assertIn("[AI_HANDOFF_END]", md)
            self.assertIn("BEAR_LIQ_FAST_EXIT", md)
            self.assertIn("tail760_refit_drift=`12/60`", md)

    def test_end_to_end_run_strategy_research_synthetic_archive(self) -> None:
        import json
        from myquant.equities.config import SmallCapMLConfig
        from myquant.equities.macro_shield import DOMESTIC_MACRO_ETFS
        from myquant.equities.research import run_strategy_research

        rng = np.random.default_rng(99)
        n_t, n_s = 260, 180
        dates = pd.date_range("2022-01-03", periods=n_t, freq="B", tz="UTC")
        rets = rng.normal(0.0002, 0.02, size=(n_t, n_s))
        close_p = 15.0 * np.cumprod(1.0 + rets, axis=0)
        open_p = np.vstack([close_p[:1], close_p[:-1] * (1.0 + rng.normal(0.0, 0.004, size=(n_t - 1, n_s)))])
        high_p = np.maximum(open_p, close_p) * 1.015
        low_p = np.minimum(open_p, close_p) * 0.985
        vol = rng.uniform(3e6, 9e6, size=(n_t, n_s))
        amt = close_p * vol
        turn = rng.uniform(0.01, 0.05, size=(n_t, n_s))
        circ_mv = rng.uniform(2e9, 2e10, size=(n_t, n_s))
        traded = np.ones((n_t, n_s), dtype=bool)
        eligible = np.ones((n_t, n_s), dtype=bool)
        sw_l1 = np.array([f"SW_{i % 6}" for i in range(n_s)])
        board = np.array(["main" if i % 4 != 0 else "chinext" for i in range(n_s)])

        margin_bal = np.linspace(1.4e12, 1.6e12, n_t)
        margin_buy = margin_bal * (0.05 + rng.normal(0.0, 0.006, size=n_t))
        margin_buy[-5] *= 1.35

        panel_d = {
            "dates_ns": dates.as_unit("ns").asi8,
            "symbols": np.array([f"{600000 + i:06d}.SH" for i in range(n_s)]),
            "sw_l1": sw_l1,
            "board": board,
            "days_since_ipo": np.full((n_t, n_s), 600.0),
            "open": open_p,
            "high": high_p,
            "low": low_p,
            "close": close_p,
            "volume": vol,
            "amount": amt,
            "returns": rets,
            "volatility": np.full((n_t, n_s), 0.02),
            "traded": traded,
            "eligible": eligible,
            "turnover_rate": turn,
            "outstanding_share": circ_mv / close_p,
            "val_total_mv": circ_mv * 1.2,
            "val_circ_mv": circ_mv,
            "val_pe_ttm": rng.uniform(10.0, 40.0, size=(n_t, n_s)),
            "val_pb": rng.uniform(1.0, 5.0, size=(n_t, n_s)),
            "val_ps": rng.uniform(1.0, 6.0, size=(n_t, n_s)),
            "val_pcf": rng.uniform(5.0, 30.0, size=(n_t, n_s)),
            "val_peg": rng.uniform(0.5, 3.0, size=(n_t, n_s)),
            "margin_balance": margin_bal,
            "margin_buy": margin_buy,
        }
        h_keys = [
            "pit_roe_chg_yoy", "pit_np_accel", "pit_fresh_earn_drift", "pit_gm_chg_yoy",
            "pit_rev_yoy", "pit_cfo_to_bv", "pit_accrual_qual", "gdhs_neg_chg_2p",
            "gdhs_fresh_drop", "gdhs_stealth_accum", "yjyg_surp_vs_prev", "yjyg_chg_pct",
            "yjyg_fresh_surprise", "yjyg_neg_landmine", "pit_roe_ann", "pit_np_yoy",
            "pit_np_qoq", "pit_rev_qoq", "lhb_inst_net_20d", "lhb_neg_hotmoney_20d",
        ]
        hetero_d = {k: rng.normal(0.0, 1.0, size=(n_t, n_s)).astype(np.float32) for k in h_keys}
        hetero_d["yjyg_neg_landmine"] = np.zeros((n_t, n_s), dtype=np.float32)
        he_keys = [
            "pit_rev_accel", "pit_ann_rev", "pit_ann_np", "gdhs_chip_accel",
            "pit_bvps", "pit_cash_conv", "pit_npm_chg_yoy", "pit_prof_streak",
        ]
        extra_d = {k: rng.uniform(1.0, 10.0, size=(n_t, n_s)).astype(np.float32) for k in he_keys}
        extra_d["pit_distress_flag"] = np.zeros((n_t, n_s), dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eq_dir = root / "equities"
            etf_dir = root / "etfs"
            out_dir = root / "out"
            eq_dir.mkdir()
            etf_dir.mkdir()

            np.savez(eq_dir / "research_panel_2018_2026.npz", **panel_d)
            np.savez(eq_dir / "hetero_pit_factors_2018_2026.npz", **hetero_d)
            np.savez(eq_dir / "hetero_pit_extra_2018_2026.npz", **extra_d)

            for code in DOMESTIC_MACRO_ETFS:
                r_etf = rng.normal(0.0003, 0.004, size=n_t)
                nav = np.cumprod(1.0 + r_etf)
                pd.DataFrame(
                    {
                        "unit_nav": nav,
                        "tr_ret": r_etf,
                        "tr_nav": nav,
                        "mkt_open": nav,
                        "mkt_close": nav,
                        "premium_pct": np.zeros(n_t),
                    },
                    index=pd.DatetimeIndex(dates, name="datetime"),
                ).to_parquet(etf_dir / f"{code}.parquet", engine="pyarrow")

            cfg = SmallCapMLConfig(
                equity_data_dir=eq_dir,
                macro_etf_dir=etf_dir,
                eval_start="2022-01-03",
                is_end="2022-09-30",
                train_window=160,
                n_seeds=1,
                num_threads=2,
            )
            report = run_strategy_research(
                cfg,
                suite="full",
                model_names=["baseline_prod_85f", "ridge_linear_only", "four_model_tree_plus_ridge"],
                ablation_names=["prod_binary_switch", "confirm_2d_plus_gradual_3d"],
                output_dir=out_dir,
                verbose=False,
            )
            self.assertEqual(len(report["model_comparison"]), 3)
            self.assertGreaterEqual(len(report["ablation_comparison"]), 2)
            self.assertTrue((out_dir / "ai_handoff_report.md").exists())
            self.assertTrue((out_dir / "ai_handoff_report.json").exists())
            parsed = json.loads((out_dir / "ai_handoff_report.json").read_text(encoding="utf-8"))
            self.assertEqual(parsed["meta"]["suite"], "full")
            md_txt = (out_dir / "ai_handoff_report.md").read_text(encoding="utf-8")
            self.assertIn("[AI_HANDOFF_BEGIN]", md_txt)
            self.assertIn("four_model_tree_plus_ridge", md_txt)
            self.assertIn("confirm_2d_plus_gradual_3d", md_txt)


if __name__ == "__main__":
    unittest.main()
