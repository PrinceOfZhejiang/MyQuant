"""Unit and causality tests for the Round-2 Trinity Multi-Engine Research Lab."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from myquant.equities.config import SmallCapMLConfig
from myquant.equities.macro_shield import DOMESTIC_MACRO_ETFS
from myquant.equities.research import run_strategy_research
from myquant.equities.trinity_research import (
    MIDLARGE_65_FEATURE_NAMES,
    build_midlarge_65f_packed_features,
    compute_midlarge_bear_regime,
    simulate_domestic_allweather_variants,
    solve_equal_risk_contribution,
)
from test_equities_alternative_strategies import _build_synthetic_archive


class TestTrinityResearchLab(unittest.TestCase):
    def test_midlarge_65_feature_catalog_and_strict_causality(self) -> None:
        self.assertEqual(len(MIDLARGE_65_FEATURE_NAMES), 65)
        self.assertEqual(len(set(MIDLARGE_65_FEATURE_NAMES)), 65)

        cut = 120
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eq_a, _ = _build_synthetic_archive(root / "a", n_t=170, n_s=80, seed=21, perturb_after=None)
            eq_b, _ = _build_synthetic_archive(root / "b", n_t=170, n_s=80, seed=21, perturb_after=cut)

            def _build(eq_dir: Path):
                with (
                    np.load(eq_dir / "research_panel_2018_2026.npz", allow_pickle=False) as zp,
                    np.load(eq_dir / "hetero_pit_factors_2018_2026.npz", allow_pickle=True) as zh1,
                    np.load(eq_dir / "hetero_pit_extra_2018_2026.npz", allow_pickle=True) as zh2,
                ):
                    pd_map = {k: zp[k] for k in zp.files}
                    h1 = {k: zh1[k] for k in zh1.files}
                    h2 = {k: zh2[k] for k in zh2.files}
                n_t, n_s = pd_map["close"].shape
                base_m = np.ones((n_t, n_s), dtype=bool)
                ml_m = np.zeros((n_t, n_s), dtype=bool)
                ml_m[:, n_s // 2 :] = True
                _, ind_codes = np.unique(pd_map["sw_l1"], return_inverse=True)
                return build_midlarge_65f_packed_features(
                    pd_map,
                    h1,
                    h2,
                    base_m,
                    ml_m,
                    pd_map["val_circ_mv"].astype(np.float64),
                    ind_codes,
                    int(ind_codes.max()) + 1,
                )

            xa = _build(eq_a)
            xb = _build(eq_b)
            self.assertEqual(xa.shape[2], 65)
            end_off = int(xa.offsets[cut])
            np.testing.assert_allclose(xa.values[:end_off], xb.values[:end_off], atol=1e-6, equal_nan=True)

    def test_solve_equal_risk_contribution_equalizes_risk_shares(self) -> None:
        vols = np.array([0.20, 0.05, 0.14, 0.18])
        corr = np.array(
            [
                [1.0, -0.25, 0.05, 0.35],
                [-0.25, 1.0, 0.15, -0.10],
                [0.05, 0.15, 1.0, 0.25],
                [0.35, -0.10, 0.25, 1.0],
            ]
        )
        cov = np.outer(vols, vols) * corr
        w = solve_equal_risk_contribution(cov)
        self.assertAlmostEqual(float(np.sum(w)), 1.0, places=6)
        self.assertTrue(np.all(w > 0.0))
        # Low-vol, negatively-correlated bond (index 1) must receive largest weight
        self.assertEqual(int(np.argmax(w)), 1)
        rc = (w * (cov @ w)) / float(w @ cov @ w)
        np.testing.assert_allclose(rc, np.full(4, 0.25), atol=1e-3)

    def test_allweather_6_variants_strict_causality(self) -> None:
        rng = np.random.default_rng(31)
        n_t = 180
        cut = 130
        dates = pd.date_range("2022-01-03", periods=n_t, freq="B", tz="UTC")
        cols = list(DOMESTIC_MACRO_ETFS.keys())
        ret_tr = pd.DataFrame(rng.normal(0.0002, 0.005, size=(n_t, len(cols))), index=dates, columns=cols)
        elig = pd.DataFrame(True, index=dates, columns=cols)
        bench = {k: rng.normal(0.0003, 0.012, size=n_t) for k in ("CSI300", "CSI500", "CSI1000", "ChiNext")}
        sh_ret = rng.normal(0.0002, 0.004, size=n_t)

        ret_tr_p = ret_tr.copy()
        ret_tr_p.iloc[cut:] = -0.04
        bench_p = {k: v.copy() for k, v in bench.items()}
        for k in bench_p:
            bench_p[k][cut:] = -0.05
        sh_ret_p = sh_ret.copy()
        sh_ret_p[cut:] = -0.03

        ev_mask = np.arange(n_t) < cut
        r1 = simulate_domestic_allweather_variants(dates, bench, ret_tr, ret_tr, elig, sh_ret, eval_mask=ev_mask)
        r2 = simulate_domestic_allweather_variants(dates, bench_p, ret_tr_p, ret_tr_p, elig, sh_ret_p, eval_mask=ev_mask)

        self.assertEqual(len(r1), 6)
        for nm in r1:
            np.testing.assert_allclose(r1[nm][0][:cut], r2[nm][0][:cut], atol=1e-12, err_msg=f"Leak in {nm}")
            self.assertAlmostEqual(r1[nm][1], r2[nm][1], places=9, msg=f"Turnover leak in {nm}")

    def test_midlarge_bear_regime_is_causal(self) -> None:
        rng = np.random.default_rng(19)
        n_t, n_s = 160, 40
        cut = 110
        rets = rng.normal(0.0005, 0.015, size=(n_t, n_s))
        rets_p = rets.copy()
        rets_p[cut:] = -0.03
        close_a = 10.0 * np.cumprod(1.0 + rets, axis=0)
        close_b = 10.0 * np.cumprod(1.0 + rets_p, axis=0)
        traded = np.ones((n_t, n_s), dtype=bool)
        ld = np.zeros((n_t, n_s), dtype=bool)

        m_a = compute_midlarge_bear_regime(close_a, rets, traded, traded, ld)
        m_b = compute_midlarge_bear_regime(close_b, rets_p, traded, traded, ld)
        np.testing.assert_array_equal(m_a[:cut], m_b[:cut])
        self.assertTrue(bool(m_b[-1]))

    def test_end_to_end_default_full_suite_runs_trinity_lab_and_exports_handoff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eq_dir, etf_dir = _build_synthetic_archive(root, n_t=210, n_s=100, seed=77)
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
            # Default Kaggle Run-All path: suite="full" -> Round-2 Trinity Lab
            report = run_strategy_research(cfg, suite="full", output_dir=out_dir, verbose=False)
            self.assertTrue(report["meta"]["trinity_lab"])
            tr = report["trinity_lab"]
            self.assertEqual(len(tr["midlarge_model_showdown"]), 5)
            self.assertEqual(len(tr["midlarge_portfolio_ablations"]), 5)
            self.assertEqual(len(tr["allweather_variants"]), 6)
            self.assertEqual(len(tr["trinity_allocations"]), 11)
            self.assertEqual(len(tr["trinity_yearly_returns"]), 11)
            self.assertEqual(len(tr["pillar_oos_correlation"]), 4)

            for fname in (
                "ai_handoff_report.md",
                "ai_handoff_report.json",
                "trinity_midlarge_models.csv",
                "trinity_midlarge_ablations.csv",
                "trinity_allweather_variants.csv",
                "trinity_allocations.csv",
                "trinity_yearly_returns.csv",
                "trinity_pillar_correlation.csv",
            ):
                self.assertTrue((out_dir / fname).exists(), f"Missing output file: {fname}")

            md = (out_dir / "ai_handoff_report.md").read_text(encoding="utf-8")
            self.assertIn("[AI_HANDOFF_BEGIN]", md)
            self.assertIn("[AI_HANDOFF_END]", md)
            self.assertIn("Mid-Large Cap 65-Feature ML Architecture Showdown", md)
            self.assertIn("Domestic All-Weather Spot-ETF Engine Variants", md)
            self.assertIn("Trinity Multi-Engine Live Allocation Matrix", md)
            self.assertIn("trinity_50sc_25ml_25aw", md)
            parsed = json.loads((out_dir / "ai_handoff_report.json").read_text(encoding="utf-8"))
            self.assertIn("trinity_lab", parsed)


if __name__ == "__main__":
    unittest.main()
