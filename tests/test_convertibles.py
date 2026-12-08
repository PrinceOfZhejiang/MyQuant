"""Unit, microstructure, causality, and integration tests for China A-share CB lab."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from myquant.convertibles.data import build_cb_panel_arrays, normalize_cb_bond_series
from myquant.convertibles.research import (
    CB_STRATEGY_CATALOG,
    build_causal_cb_universe,
    build_cb_buffered_topk_weights,
    build_cb_feature_matrix,
    build_cb_macro_panic_filter,
)
from myquant.equities.config import SmallCapMLConfig
from myquant.equities.research import run_strategy_research
from test_equities_alternative_strategies import _build_synthetic_archive


def _build_synthetic_cb_panel(
    root: Path,
    *,
    n_t: int = 210,
    n_cb: int = 45,
    start_date: str = "2022-01-03",
    stock_symbols: list[str] | None = None,
    seed: int = 77,
) -> Path:
    """Create a realistic synthetic CB `.npz` archive matching live schema."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start_date, periods=n_t)
    date_strs = [d.strftime("%Y-%m-%d") for d in dates]

    catalog_rows: list[dict[str, object]] = []
    bond_dfs: dict[str, pd.DataFrame] = {}

    for j in range(n_cb):
        is_sh = j % 2 == 0
        code = f"{113000 + j}" if is_sh else f"{128000 + j}"
        secucode = f"{code}.SH" if is_sh else f"{code}.SZ"
        st_sym = stock_symbols[j % len(stock_symbols)] if stock_symbols else f"{600000 + j:06d}.SH"
        issue_yi = float(rng.uniform(3.0, 25.0))
        rating = ["AAA", "AA+", "AA", "AA-", "A+"][j % 5]
        rating_score = [7.0, 6.0, 5.0, 4.0, 3.0][j % 5]

        # Simulate realistic historical delisting/redemption for ~20% of bonds
        delist_idx = n_t - 1
        notice_str = ""
        delist_str = ""
        if j < n_cb // 5 and n_t > 120:
            notice_idx = n_t - 45 + (j % 10)
            delist_idx = min(n_t - 1, notice_idx + 15)
            notice_str = date_strs[notice_idx]
            delist_str = date_strs[delist_idx]

        active_len = delist_idx + 1
        r = rng.normal(0.0003, 0.011, size=active_len)
        close = 112.0 * np.exp(np.cumsum(r))
        close = np.clip(close, 86.0, 210.0)
        open_p = close * (1.0 + rng.normal(0.0, 0.002, size=active_len))
        high = np.maximum(open_p, close) * (1.0 + rng.uniform(0.001, 0.012, size=active_len))
        low = np.minimum(open_p, close) * (1.0 - rng.uniform(0.001, 0.012, size=active_len))
        amount = rng.uniform(1.5e7, 1.2e8, size=active_len)
        rem_face = issue_yi * 1e8 * np.linspace(1.0, 0.78, active_len)
        rem_mv = rem_face * (close / 100.0)
        turnover = amount / rem_mv
        conv_val = close / (1.0 + rng.uniform(0.05, 0.45, size=active_len))
        pure_val = np.full(active_len, 94.0) + np.linspace(0.0, 4.0, active_len)

        ohlcv = pd.DataFrame(
            {
                "date": date_strs[:active_len],
                "open": open_p,
                "high": high,
                "low": low,
                "close": close,
                "volume_raw": (amount / close) * 10.0,
                "amount": amount,
                "turnover": turnover,
            }
        )
        val_df = pd.DataFrame(
            {
                "date": date_strs[:active_len],
                "val_close": close,
                "conv_value": conv_val,
                "pure_bond_value": pure_val,
                "swap_premium_pct_raw": (close / conv_val - 1.0) * 100.0,
                "pure_bond_premium_pct_raw": (close / pure_val - 1.0) * 100.0,
                "syfe_rmb": np.nan if is_sh else rem_face,
                "conv_price": np.full(active_len, 10.0),
                "unconverted_pct": np.nan,
            }
        )
        bond_dfs[secucode] = normalize_cb_bond_series(ohlcv, val_df, issue_scale_yi=issue_yi)
        catalog_rows.append(
            {
                "bond_code": code,
                "secucode": secucode,
                "tx_symbol": ("sh" if is_sh else "sz") + code,
                "bond_name": f"TESTCB{j}",
                "stock_code": st_sym.split(".")[0],
                "stock_secucode": st_sym,
                "issue_scale_yi": issue_yi,
                "listing_date": "2020-01-02",
                "delist_date": delist_str,
                "expire_date": "2028-12-31",
                "transfer_start_date": "2020-07-02",
                "notice_redeem_date": notice_str,
                "execute_redeem_date": delist_str,
                "is_redeem": "是" if notice_str else "否",
                "rating": rating,
                "rating_score": rating_score,
            }
        )

    cat_df = pd.DataFrame(catalog_rows)
    arrays = build_cb_panel_arrays(cat_df, bond_dfs, start_date=start_date)
    cb_path = root / "cb_research_panel_2018_2026.npz"
    np.savez_compressed(cb_path, **arrays)
    return cb_path


class TestConvertibleBondPipelineAndLab(unittest.TestCase):
    def test_unit_normalization_and_sh_remaining_scale_recovery(self) -> None:
        # Simulate SSE bond where EastMoney SYFE is missing (NaN), verifying Tencent amount/turnover recovery
        dates = [f"2024-06-{d:02d}" for d in range(3, 10)]
        close = np.array([110.0, 111.0, 109.0, 112.0, 110.0, 108.0, 109.0])
        true_face = np.array([10e8, 10e8, 9.5e8, 9.5e8, 9.0e8, 9.0e8, 9.0e8])
        true_mv = true_face * (close / 100.0)
        turnover = np.array([0.05, 0.04, 0.06, 0.05, 0.04, 0.05, 0.05])
        amount = true_mv * turnover

        ohlcv = pd.DataFrame(
            {
                "date": dates,
                "open": close,
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
                "volume_raw": (amount / close) * 10.0,
                "amount": amount,
                "turnover": turnover,
            }
        )
        val_df = pd.DataFrame(
            {
                "date": dates,
                "val_close": close,
                "conv_value": np.full(len(dates), 100.0),
                "pure_bond_value": np.full(len(dates), 95.0),
                "swap_premium_pct_raw": np.nan,
                "pure_bond_premium_pct_raw": np.nan,
                "syfe_rmb": np.nan,
                "conv_price": np.full(len(dates), 10.0),
                "unconverted_pct": np.nan,
            }
        )
        norm = normalize_cb_bond_series(ohlcv, val_df, issue_scale_yi=10.0)
        # Bond volume = amount / close (exact bond units, NOT 10x Tencent raw volume)
        np.testing.assert_allclose(norm["volume"].to_numpy(), amount / close, rtol=1e-6)
        # Conversion premium = (close / conv_value - 1) * 100
        np.testing.assert_allclose(norm["conv_premium_pct"].to_numpy(), (close / 100.0 - 1.0) * 100.0, atol=1e-6)
        # Remaining face value is monotonic non-increasing and tracks true_face closely
        rf = norm["rem_face_rmb"].to_numpy()
        self.assertTrue(np.all(np.diff(rf) <= 1e-6))
        self.assertAlmostEqual(rf[0] / 1e8, 10.0, places=2)
        self.assertLessEqual(rf[-1] / 1e8, 9.55)

    def test_causal_forced_redemption_exclusion_and_20pct_price_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cb_path = _build_synthetic_cb_panel(Path(tmp), n_t=140, n_cb=12, start_date="2022-07-01", seed=9)
            with np.load(cb_path, allow_pickle=False) as zp:
                cb_data = {k: zp[k] for k in zp.files}

            # Bond 0 has a forced redemption notice inside the window
            notice_mask = cb_data["notice_redeem_announced"][:, 0]
            self.assertTrue(np.any(notice_mask))
            first_notice = int(np.flatnonzero(notice_mask)[0])
            self.assertGreater(first_notice, 10)
            self.assertFalse(bool(notice_mask[first_notice - 1]))

            univ = build_causal_cb_universe(cb_data)
            self.assertFalse(bool(univ["base_pool"][first_notice, 0]))
            self.assertFalse(bool(univ["hard_safe_mask"][first_notice, 0]))

            # Force bond 0 to have the highest score everywhere and confirm buffered weights exit on exact notice day
            score = np.zeros_like(cb_data["close"], dtype=np.float64)
            score[:, 0] = 999.0
            w = build_cb_buffered_topk_weights(
                score,
                univ["base_pool"],
                univ["hard_safe_mask"],
                top_k=5,
                sell_buffer_k=8,
                min_hold_days=10,
                check_every=10,
            )
            self.assertGreater(w[first_notice - 1, 0], 0.0)
            # Even if first_notice is not a scheduled rebalance day and under min_hold_days, must exit immediately
            self.assertEqual(w[first_notice, 0], 0.0)

    def test_zero_lookahead_future_perturbation_causality(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cb_path = _build_synthetic_cb_panel(Path(tmp), n_t=120, n_cb=25, start_date="2022-01-03", seed=31)
            with np.load(cb_path, allow_pickle=False) as zp:
                base_data = {k: zp[k].copy() for k in zp.files}
            pert_data = {k: v.copy() for k, v in base_data.items()}

            t_cut = 80
            # Severely corrupt all future prices, amounts, premiums, and redemption flags after t_cut
            pert_data["close"][t_cut + 1 :] *= 1.85
            pert_data["open"][t_cut + 1 :] *= 1.85
            pert_data["amount"][t_cut + 1 :] *= 0.1
            pert_data["conv_premium_pct"][t_cut + 1 :] += 60.0
            pert_data["notice_redeem_announced"][t_cut + 1 :] = True

            dummy_ctx = {
                "stock_safe_mask": np.ones_like(base_data["traded"], dtype=bool),
                "stock_ret5": np.full(base_data["close"].shape, np.nan, dtype=np.float32),
                "stock_ret20": np.full(base_data["close"].shape, np.nan, dtype=np.float32),
                "stock_vol20": np.full(base_data["close"].shape, np.nan, dtype=np.float32),
                "matched_count": np.array([0], dtype=np.int64),
            }

            u_base = build_causal_cb_universe(base_data)
            u_pert = build_causal_cb_universe(pert_data)
            np.testing.assert_array_equal(u_base["base_pool"][: t_cut + 1], u_pert["base_pool"][: t_cut + 1])

            X_base, _ = build_cb_feature_matrix(base_data, u_base, dummy_ctx)
            X_pert, _ = build_cb_feature_matrix(pert_data, u_pert, dummy_ctx)
            np.testing.assert_array_equal(X_base[: t_cut + 1], X_pert[: t_cut + 1])

            # Static latest rating_score must have zero influence on causal pool or ML features
            pert_data["rating_score"][:] = 0.01
            u_pert_r = build_causal_cb_universe(pert_data)
            np.testing.assert_array_equal(u_base["stock_guarded_pool"][: t_cut + 1], u_pert_r["stock_guarded_pool"][: t_cut + 1])
            X_pert_r, feat_names = build_cb_feature_matrix(pert_data, u_pert_r, dummy_ctx)
            self.assertNotIn("rating_score", feat_names)
            self.assertEqual(len(feat_names), 31)
            np.testing.assert_array_equal(X_base[: t_cut + 1], X_pert_r[: t_cut + 1])

            mkt_b, pan_b = build_cb_macro_panic_filter(base_data, u_base["base_pool"])
            mkt_p, pan_p = build_cb_macro_panic_filter(pert_data, u_pert["base_pool"])
            np.testing.assert_allclose(mkt_b[: t_cut + 1], mkt_p[: t_cut + 1], atol=0.0)
            np.testing.assert_array_equal(pan_b[: t_cut + 1], pan_p[: t_cut + 1])

            dl_b = -(base_data["close"].astype(np.float64) + base_data["conv_premium_pct"].astype(np.float64))
            dl_p = -(pert_data["close"].astype(np.float64) + pert_data["conv_premium_pct"].astype(np.float64))
            w_b = build_cb_buffered_topk_weights(dl_b, u_base["base_pool"], u_base["hard_safe_mask"], top_k=10, sell_buffer_k=15)
            w_p = build_cb_buffered_topk_weights(dl_p, u_pert["base_pool"], u_pert["hard_safe_mask"], top_k=10, sell_buffer_k=15)
            np.testing.assert_allclose(w_b[: t_cut + 1], w_p[: t_cut + 1], atol=0.0)

    def test_end_to_end_default_full_suite_runs_cb_lab_and_exports_handoff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eq_dir, etf_dir = _build_synthetic_archive(root, n_t=210, n_s=100, seed=123)
            with np.load(eq_dir / "research_panel_2018_2026.npz", allow_pickle=False) as zp:
                eq_syms = [str(s) for s in zp["symbols"]]
            cb_path = _build_synthetic_cb_panel(root, n_t=210, n_cb=40, start_date="2022-01-03", stock_symbols=eq_syms, seed=42)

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
            report = run_strategy_research(
                cfg,
                suite="full",
                cb_panel_path=cb_path,
                output_dir=out_dir,
                verbose=False,
            )
            self.assertTrue(report["meta"]["cb_research_lab"])
            cb_lab = report["cb_research_lab"]
            self.assertTrue(cb_lab["meta"]["champ_benchmarked"])
            self.assertEqual(cb_lab["meta"]["n_strategies"], len(CB_STRATEGY_CATALOG))
            # Scorecard = 1 upgraded small-cap champ + 1 CB EW benchmark + all CB strategies
            self.assertEqual(len(cb_lab["standalone_scorecard"]), len(CB_STRATEGY_CATALOG) + 2)
            self.assertEqual(len(cb_lab["complementarity_audit"]), len(CB_STRATEGY_CATALOG))
            self.assertGreaterEqual(len(cb_lab["relay_and_blend_audit"]), 6)

            # Guard against metric-key typos: real strategies must emit non-zero CAGR/Sharpe/MDD
            non_zero_mdd = sum(1 for r in cb_lab["standalone_scorecard"] if r["full_mdd_pct"] < -0.1)
            non_zero_cagr = sum(1 for r in cb_lab["standalone_scorecard"] if abs(r["full_cagr_pct"]) > 0.01)
            self.assertGreaterEqual(non_zero_mdd, len(CB_STRATEGY_CATALOG))
            self.assertGreaterEqual(non_zero_cagr, len(CB_STRATEGY_CATALOG))
            non_zero_b50 = sum(1 for r in cb_lab["complementarity_audit"] if abs(r["b50_full_cagr"]) > 0.01)
            self.assertGreaterEqual(non_zero_b50, len(CB_STRATEGY_CATALOG) - 1)

            for fname in (
                "ai_handoff_report.md",
                "ai_handoff_report.json",
                "cb_standalone_scorecard.csv",
                "cb_complementarity_audit.csv",
                "cb_relay_and_blend_audit.csv",
                "cb_yearly_returns.csv",
            ):
                self.assertTrue((out_dir / fname).exists(), f"Missing output file: {fname}")

            md = (out_dir / "ai_handoff_report.md").read_text(encoding="utf-8")
            self.assertIn("[AI_HANDOFF_BEGIN]", md)
            self.assertIn("[AI_HANDOFF_END]", md)
            self.assertIn("China A-Share Convertible Bond Standalone Scorecard", md)
            self.assertIn("smallcap_ml_champion_upgraded", md)
            self.assertIn("cb_double_low_classic", md)
            self.assertIn("cb_multifactor_stock_guard", md)
            self.assertIn("cb_walkforward_ml_et", md)
            self.assertIn("cb_ml_clean_cap150", md)
            self.assertIn("cb_ml_with_macro_shield", md)
            parsed = json.loads((out_dir / "ai_handoff_report.json").read_text(encoding="utf-8"))
            self.assertEqual(parsed["cb_research_lab"]["meta"]["n_strategies"], len(CB_STRATEGY_CATALOG))


if __name__ == "__main__":
    unittest.main()
