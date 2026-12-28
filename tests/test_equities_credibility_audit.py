"""Unit tests for the 7-pillar credibility audit lab and live strategy health monitor."""

from __future__ import annotations

from pathlib import Path
import json
import tempfile
import unittest

import numpy as np
import pandas as pd

from myquant.equities.config import SmallCapMLConfig
from myquant.equities.credibility_audit import (
    build_causal_style_factors,
    classify_feature_cluster,
    permute_targets_cross_sectionally,
)
from myquant.equities.live_monitor import (
    LiveMonitorThresholds,
    compute_execution_slippage_audit,
    compute_weight_drift_audit,
    evaluate_live_strategy_health,
    format_live_monitor_markdown,
)
from myquant.equities.macro_shield import DOMESTIC_MACRO_ETFS
from myquant.equities.research import run_strategy_research
from myquant.equities.universe import build_causal_liquid_universe
from tests.test_equities_smallcap_ml import _make_synthetic_research_cubes


def _write_synthetic_dataset(root: Path, *, n_t: int = 230, n_s: int = 55, seed: int = 17) -> tuple[Path, Path]:
    eq_dir = root / "equities"
    etf_dir = root / "etfs"
    eq_dir.mkdir(parents=True, exist_ok=True)
    etf_dir.mkdir(parents=True, exist_ok=True)

    panel, hetero, extra, dates = _make_synthetic_research_cubes(n_t=n_t, n_s=n_s, seed=seed)
    rng = np.random.default_rng(seed + 101)
    # Add realistic optional columns used by extended features & liquidity signals
    panel["val_peg"] = rng.uniform(0.3, 4.0, size=(n_t, n_s)).astype(np.float32)
    panel["margin_balance"] = (1.5e12 * np.cumprod(1.0 + rng.normal(0.0, 0.003, size=n_t))).astype(np.float64)
    panel["margin_buy"] = (panel["margin_balance"] * rng.uniform(0.03, 0.07, size=n_t)).astype(np.float64)
    panel["bench_000852_SH"] = (6000.0 * np.cumprod(1.0 + rng.normal(0.0002, 0.012, size=n_t))).astype(np.float64)
    hetero["pit_roe_ann"] = rng.normal(8.0, 5.0, size=(n_t, n_s)).astype(np.float32)
    hetero["pit_np_yoy"] = rng.normal(10.0, 20.0, size=(n_t, n_s)).astype(np.float32)
    hetero["pit_np_qoq"] = rng.normal(5.0, 15.0, size=(n_t, n_s)).astype(np.float32)
    hetero["pit_rev_qoq"] = rng.normal(4.0, 12.0, size=(n_t, n_s)).astype(np.float32)
    extra["pit_bvps"] = rng.uniform(2.0, 10.0, size=(n_t, n_s)).astype(np.float32)
    extra["pit_cash_conv"] = rng.normal(0.8, 0.4, size=(n_t, n_s)).astype(np.float32)
    extra["pit_npm_chg_yoy"] = rng.normal(0.0, 0.05, size=(n_t, n_s)).astype(np.float32)
    extra["pit_prof_streak"] = rng.integers(0, 5, size=(n_t, n_s)).astype(np.float32)

    panel["dates_ns"] = dates.as_unit("ns").asi8.astype(np.int64)
    np.savez(eq_dir / "research_panel_2018_2026.npz", **panel)
    np.savez(eq_dir / "hetero_pit_factors_2018_2026.npz", **hetero)
    np.savez(eq_dir / "hetero_pit_extra_2018_2026.npz", **extra)

    idx_naive = dates.tz_localize(None)
    for k_i, code in enumerate(DOMESTIC_MACRO_ETFS):
        r_etf = rng.normal(0.00015 if code != "511880.SH" else 0.00008, 0.003 if code != "511880.SH" else 0.0001, size=n_t)
        nav = 1.0 * np.cumprod(1.0 + r_etf)
        mc = 100.0 * nav
        mo = np.concatenate([[mc[0]], mc[:-1] * (1.0 + rng.normal(0.0, 0.0005, size=n_t - 1))])
        df_e = pd.DataFrame(
            {
                "date": idx_naive,
                "tr_ret": r_etf,
                "tr_nav": nav,
                "unit_nav": nav,
                "mkt_open": mo,
                "mkt_close": mc,
                "premium_pct": rng.normal(0.0, 0.001, size=n_t),
            }
        )
        df_e.to_parquet(etf_dir / f"{code}.parquet", index=False)

    return eq_dir, etf_dir


class TestCredibilityAuditAndLiveMonitor(unittest.TestCase):
    def test_causal_style_factors_strictly_lagged(self) -> None:
        panel, hetero, extra, dates = _make_synthetic_research_cubes(n_t=140, n_s=45, seed=19)
        cfg = SmallCapMLConfig()
        univ = build_causal_liquid_universe(panel, hetero, extra, dates, cfg)
        eval_mask = np.ones(len(dates), dtype=bool)
        f1 = build_causal_style_factors(panel, univ.smallcap_pool, univ.pv_mv, univ.amt_20, univ.vol_20, dates, eval_mask)

        # Corrupt returns & prices after cut=100; factor returns strictly before cut must be identical
        cut = 100
        panel2 = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in panel.items()}
        panel2["returns"][cut:] = 0.08
        panel2["close"][cut:] *= 3.0
        univ2 = build_causal_liquid_universe(panel2, hetero, extra, dates, cfg)
        f2 = build_causal_style_factors(panel2, univ2.smallcap_pool, univ2.pv_mv, univ2.amt_20, univ2.vol_20, dates, eval_mask)
        np.testing.assert_allclose(f1.iloc[:cut].to_numpy(), f2.iloc[:cut].to_numpy(), atol=1e-12)

    def test_permute_targets_preserves_daily_distribution(self) -> None:
        rng = np.random.default_rng(7)
        t_arr = rng.normal(0.0, 0.05, size=(40, 30))
        mask = np.ones((40, 30), dtype=bool)
        shuf = permute_targets_cross_sectionally({10: t_arr}, mask, seed=123)[10]
        # Each row must have the exact same sorted multiset of values, yet different order
        for t in range(40):
            np.testing.assert_allclose(np.sort(t_arr[t]), np.sort(shuf[t]), atol=1e-12)
        self.assertFalse(np.allclose(t_arr, shuf))

    def test_feature_cluster_classifier_covers_all_clusters(self) -> None:
        self.assertEqual(classify_feature_cluster("val_bp"), "valuation_yields")
        self.assertEqual(classify_feature_cluster("pit_roe_chg_yoy"), "pit_fundamentals_quality")
        self.assertEqual(classify_feature_cluster("gdhs_chip_accel"), "chips_events_structure")
        self.assertEqual(classify_feature_cluster("log_amihud_20d"), "liquidity_turnover")
        self.assertEqual(classify_feature_cluster("neg_parkinson_10d"), "volatility_skew")
        self.assertEqual(classify_feature_cluster("ideal_rev_20d"), "reversal_microstructure")

    def test_end_to_end_default_full_suite_runs_credibility_audit_lab(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eq_dir, etf_dir = _write_synthetic_dataset(root, n_t=360, n_s=135, seed=29)
            out_dir = root / "out"
            cfg = SmallCapMLConfig(
                equity_data_dir=eq_dir,
                macro_etf_dir=etf_dir,
                eval_start="2021-09-15",
                is_end="2022-01-31",
                horizons=(10, 20),
                horizon_weights=(0.45, 0.55),
                n_seeds=1,
                num_threads=2,
                adaptive_min_k=10,
                adaptive_max_k=30,
            )
            report = run_strategy_research(cfg, suite="full", output_dir=out_dir, verbose=False)
            self.assertTrue(report["meta"]["credibility_audit_lab"])
            lab = report["credibility_audit_lab"]
            self.assertEqual(lab["meta"]["n_features_clean"], 84)
            self.assertEqual(lab["null_permutation_check"]["status"], "PASS_ZERO_LEAK_DETECTED")
            self.assertGreaterEqual(len(lab["hygiene_delta_audit"]), 7)
            pure_row = next(r for r in lab["hygiene_delta_audit"] if r["variant"] == "3_clean_84f_pure_eq_8bps")
            self.assertGreater(float(pure_row["active_eq_pct"]), 20.0)
            self.assertEqual(len(lab["timing_falsification"]), 3)
            self.assertGreaterEqual(len(lab["factor_attribution"]), 4)
            self.assertEqual(len(lab["multiple_testing_ledger"]), 5)
            self.assertGreaterEqual(len(lab["execution_stress_matrix"]), 8)
            self.assertGreaterEqual(len(lab["feature_cluster_stability"]), 5)
            self.assertGreater(sum(float(r["full_gain_pct"]) for r in lab["feature_cluster_stability"]), 95.0)

            md_path = out_dir / "ai_handoff_report.md"
            json_path = out_dir / "ai_handoff_report.json"
            self.assertTrue(md_path.exists())
            self.assertTrue(json_path.exists())
            md_txt = md_path.read_text(encoding="utf-8")
            self.assertIn("Institutional Credibility Audit Verdict", md_txt)
            self.assertIn("Pillar 5: Null-Hypothesis Target-Permutation Sanity Check", md_txt)
            parsed = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertIn("credibility_audit_lab", parsed)

    def test_live_monitor_slippage_drift_and_cusum_alerts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ldir = Path(tmp)
            dates = pd.date_range("2026-01-05", periods=45, freq="B")
            # Simulate persistent negative returns triggering CUSUM alarm + drawdown alarm
            rets = np.full(len(dates), -0.006, dtype=np.float64)
            nav = 1_000_000.0 * np.cumprod(1.0 + rets)
            peak = np.maximum.accumulate(nav)
            dd = nav / peak - 1.0
            pd.DataFrame(
                {
                    "date": [d.strftime("%Y-%m-%d") for d in dates],
                    "nav": nav,
                    "daily_ret": rets,
                    "drawdown": dd,
                }
            ).to_csv(ldir / "gmtrade_daily_equity.csv", index=False)

            pd.DataFrame(
                [
                    {"date": "2026-03-02", "symbol": "000001.SZ", "side": "BUY", "volume": 1000, "price": 10.04, "amount": 10040.0, "commission": 5.0, "status": "FILLED"},
                    {"date": "2026-03-02", "symbol": "600519.SH", "side": "SELL", "volume": 100, "price": 99.60, "amount": 9960.0, "commission": 5.0, "status": "FILLED"},
                ]
            ).to_csv(ldir / "gmtrade_daily_trades.csv", index=False)

            ref_px = pd.DataFrame(
                [
                    {"date": "2026-03-02", "symbol": "000001.SZ", "ref_open_price": 10.00},
                    {"date": "2026-03-02", "symbol": "600519.SH", "ref_open_price": 100.00},
                ]
            )

            pd.DataFrame(
                [
                    {"date": "2026-03-06", "symbol": "000001.SZ", "weight": 0.50},
                    {"date": "2026-03-06", "symbol": "000002.SZ", "weight": 0.50},
                ]
            ).to_csv(ldir / "gmtrade_daily_positions.csv", index=False)

            pd.DataFrame(
                [
                    {"symbol": "000001.SZ", "target_weight": 0.50},
                    {"symbol": "000003.SZ", "target_weight": 0.50},
                ]
            ).to_csv(ldir / "latest_target_weights.csv", index=False)

            slp = compute_execution_slippage_audit(pd.read_csv(ldir / "gmtrade_daily_trades.csv"), reference_prices=ref_px)
            self.assertAlmostEqual(slp["weighted_slippage_bps"], 40.0, delta=0.5)
            self.assertEqual(slp["n_slippage_matched"], 2)

            dr = compute_weight_drift_audit(
                pd.read_csv(ldir / "gmtrade_daily_positions.csv"),
                pd.read_csv(ldir / "latest_target_weights.csv"),
            )
            self.assertAlmostEqual(dr["one_way_weight_drift_pct"], 50.0, places=2)
            self.assertEqual(dr["overlap_count"], 1)

            rep = evaluate_live_strategy_health(
                ldir,
                reference_prices=ref_px,
                thresholds=LiveMonitorThresholds(),
            )
            self.assertEqual(rep["status"], "ALARM_CUT_RISK")
            self.assertEqual(rep["recommended_risk_scale"], 0.25)
            self.assertGreaterEqual(len(rep["alerts"]), 3)
            md = format_live_monitor_markdown(rep)
            self.assertIn("ALARM_CUT_RISK", md)


if __name__ == "__main__":
    unittest.main()
