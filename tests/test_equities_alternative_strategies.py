"""Unit tests for the 7-family (14-strategy) orthogonal alternative strategy exploration lab."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from myquant.equities.alternative_strategies import (
    ALTERNATIVE_STRATEGY_CATALOG,
    ALTERNATIVE_STRATEGY_MAP,
    _build_event_slot_weights,
    _build_fixed_slot_trend_weights,
    _build_sw_industry_rotation_weights,
    _simulate_blended_portfolio,
    _simulate_index_style_macro_rotation,
    _simulate_macro_allweather_risk_parity,
    _simulate_multi_sleeve_vol_parity,
    run_alternative_strategies_lab,
)
from myquant.equities.config import SmallCapMLConfig
from myquant.equities.macro_shield import DOMESTIC_MACRO_ETFS
from myquant.equities.research import run_strategy_research


def _build_synthetic_archive(
    root: Path,
    *,
    n_t: int = 240,
    n_s: int = 120,
    seed: int = 42,
    perturb_after: int | None = None,
) -> tuple[Path, Path]:
    """Create a complete synthetic 3-npz + 7-ETF archive for end-to-end and causality tests."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-03", periods=n_t, freq="B", tz="UTC")
    rets = rng.normal(0.0003, 0.018, size=(n_t, n_s))
    if perturb_after is not None:
        rng_p = np.random.default_rng(seed + 999)
        rets[perturb_after:] = rng_p.normal(-0.004, 0.035, size=(n_t - perturb_after, n_s))

    close_p = 15.0 * np.cumprod(1.0 + rets, axis=0)
    open_p = np.vstack([close_p[:1], close_p[:-1] * (1.0 + rng.normal(0.0, 0.003, size=(n_t - 1, n_s)))])
    high_p = np.maximum(open_p, close_p) * 1.015
    low_p = np.minimum(open_p, close_p) * 0.985
    vol = rng.uniform(4e6, 1.2e7, size=(n_t, n_s))
    amt = close_p * vol
    turn = rng.uniform(0.01, 0.05, size=(n_t, n_s))
    circ_mv = rng.uniform(2e9, 4e10, size=(n_t, n_s))
    traded = np.ones((n_t, n_s), dtype=bool)
    eligible = np.ones((n_t, n_s), dtype=bool)
    sw_l1 = np.array([f"SW_{i % 8}" for i in range(n_s)])
    board = np.array(["main" if i % 4 != 0 else "chinext" for i in range(n_s)])

    margin_bal = np.linspace(1.4e12, 1.6e12, n_t)
    margin_buy = margin_bal * (0.05 + rng.normal(0.0, 0.005, size=n_t))

    def _bench(mean_r: float, std_r: float) -> np.ndarray:
        br = rng.normal(mean_r, std_r, size=n_t)
        if perturb_after is not None:
            br[perturb_after:] = -0.02
        return 3000.0 * np.cumprod(1.0 + br)

    panel_d = {
        "dates_ns": dates.as_unit("ns").asi8,
        "symbols": np.array([f"{600000 + i:06d}.SH" for i in range(n_s)]),
        "sw_l1": sw_l1,
        "board": board,
        "days_since_ipo": np.full((n_t, n_s), 700.0),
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
        "val_pe_ttm": rng.uniform(8.0, 45.0, size=(n_t, n_s)),
        "val_pb": rng.uniform(0.8, 5.0, size=(n_t, n_s)),
        "val_ps": rng.uniform(0.8, 6.0, size=(n_t, n_s)),
        "val_pcf": rng.uniform(5.0, 30.0, size=(n_t, n_s)),
        "val_peg": rng.uniform(0.5, 3.0, size=(n_t, n_s)),
        "margin_balance": margin_bal,
        "margin_buy": margin_buy,
        "bench_000300_SH": _bench(0.0002, 0.011),
        "bench_000905_SH": _bench(0.0003, 0.013),
        "bench_000852_SH": _bench(0.0004, 0.015),
        "bench_932000_CSI": _bench(0.0004, 0.016),
        "bench_000001_SH": _bench(0.0002, 0.010),
        "bench_399006_SZ": _bench(0.0003, 0.017),
    }

    h_keys = [
        "pit_roe_chg_yoy",
        "pit_np_accel",
        "pit_fresh_earn_drift",
        "pit_gm_chg_yoy",
        "pit_rev_yoy",
        "pit_cfo_to_bv",
        "pit_accrual_qual",
        "gdhs_neg_chg_2p",
        "gdhs_fresh_drop",
        "gdhs_stealth_accum",
        "yjyg_surp_vs_prev",
        "yjyg_chg_pct",
        "yjyg_fresh_surprise",
        "yjyg_neg_landmine",
        "pit_roe_ann",
        "pit_np_yoy",
        "pit_np_qoq",
        "pit_rev_qoq",
        "lhb_inst_net_20d",
        "lhb_inst_net_60d",
        "lhb_inst_cnt_diff_20d",
        "lhb_neg_hotmoney_20d",
    ]
    hetero_d = {k: rng.normal(0.5, 1.5, size=(n_t, n_s)).astype(np.float32) for k in h_keys}
    hetero_d["yjyg_neg_landmine"] = np.zeros((n_t, n_s), dtype=np.float32)
    hetero_d["pit_fresh_earn_drift"] = rng.uniform(-0.2, 0.6, size=(n_t, n_s)).astype(np.float32)
    hetero_d["yjyg_fresh_surprise"] = rng.uniform(-0.2, 0.5, size=(n_t, n_s)).astype(np.float32)
    hetero_d["gdhs_fresh_drop"] = rng.uniform(-1.0, 4.0, size=(n_t, n_s)).astype(np.float32)
    hetero_d["lhb_inst_net_20d"] = rng.uniform(-2.0, 5.0, size=(n_t, n_s)).astype(np.float32)
    hetero_d["lhb_inst_net_60d"] = rng.uniform(-2.0, 8.0, size=(n_t, n_s)).astype(np.float32)

    he_keys = [
        "pit_rev_accel",
        "pit_ann_rev",
        "pit_ann_np",
        "gdhs_chip_accel",
        "pit_bvps",
        "pit_cash_conv",
        "pit_npm_chg_yoy",
        "pit_prof_streak",
        "yjyg_turnaround",
    ]
    extra_d = {k: rng.uniform(0.5, 8.0, size=(n_t, n_s)).astype(np.float32) for k in he_keys}
    extra_d["pit_distress_flag"] = np.zeros((n_t, n_s), dtype=np.float32)
    extra_d["yjyg_turnaround"] = (rng.uniform(0.0, 1.0, size=(n_t, n_s)) > 0.85).astype(np.float32)

    if perturb_after is not None:
        for k in hetero_d:
            if k != "yjyg_neg_landmine":
                hetero_d[k][perturb_after:] = np.float32(-9.0)
        for k in extra_d:
            if k != "pit_distress_flag":
                extra_d[k][perturb_after:] = np.float32(-9.0)

    eq_dir = root / "equities"
    etf_dir = root / "etfs"
    eq_dir.mkdir(parents=True, exist_ok=True)
    etf_dir.mkdir(parents=True, exist_ok=True)
    np.savez(eq_dir / "research_panel_2018_2026.npz", **panel_d)
    np.savez(eq_dir / "hetero_pit_factors_2018_2026.npz", **hetero_d)
    np.savez(eq_dir / "hetero_pit_extra_2018_2026.npz", **extra_d)

    for code in DOMESTIC_MACRO_ETFS:
        r_etf = rng.normal(0.0003, 0.005, size=n_t)
        if perturb_after is not None:
            r_etf[perturb_after:] = -0.01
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

    return eq_dir, etf_dir


class TestAlternativeStrategiesLab(unittest.TestCase):
    def test_catalog_contains_all_14_orthogonal_strategies(self) -> None:
        self.assertEqual(len(ALTERNATIVE_STRATEGY_CATALOG), 14)
        self.assertEqual(len(ALTERNATIVE_STRATEGY_MAP), 14)
        families = {m.family for m in ALTERNATIVE_STRATEGY_CATALOG}
        self.assertEqual(len(families), 7)

    def test_event_slot_allocator_respects_cash_slots_hold_days_and_stoploss(self) -> None:
        n_t, n_s = 40, 10
        score = np.tile(np.arange(n_s, dtype=np.float64), (n_t, 1))
        event_gate = np.zeros((n_t, n_s), dtype=bool)
        # Only 2 stocks trigger fresh events on day 2
        event_gate[2, 8] = True
        event_gate[2, 9] = True
        tradable = np.ones((n_t, n_s), dtype=bool)
        landmine = np.zeros((n_t, n_s), dtype=bool)
        close_p = np.full((n_t, n_s), 10.0, dtype=np.float64)
        # Trigger stop-loss (-15%) on stock 9 at day 6
        close_p[6:, 9] = 8.5
        sw_l1 = np.array([f"IND_{i}" for i in range(n_s)])

        w = _build_event_slot_weights(
            score,
            event_gate,
            tradable,
            tradable,
            landmine,
            close_p,
            sw_l1,
            max_slots=10,
            hold_days=10,
            max_ind_weight=0.50,
            stop_loss=-0.10,
        )
        # Before day 2: 0% equity (100% idle cash for shield)
        self.assertAlmostEqual(float(w[1].sum()), 0.0, places=9)
        # Day 2: 2 slots filled -> 20% total weight, 10% each
        self.assertAlmostEqual(float(w[2].sum()), 0.20, places=9)
        self.assertAlmostEqual(float(w[2, 8]), 0.10, places=9)
        self.assertAlmostEqual(float(w[2, 9]), 0.10, places=9)
        # Day 6: stock 9 stopped out, stock 8 still held
        self.assertAlmostEqual(float(w[6, 9]), 0.0, places=9)
        self.assertAlmostEqual(float(w[6, 8]), 0.10, places=9)
        # Day 12 (age=10): stock 8 expired
        self.assertAlmostEqual(float(w[12, 8]), 0.0, places=9)

    def test_sw_industry_rotation_gates_falling_industries_into_cash(self) -> None:
        n_t, n_s = 120, 30
        sw_l1 = np.array([f"IND_{i // 10}" for i in range(n_s)])
        ret_a = np.zeros((n_t, n_s), dtype=np.float64)
        # IND_0 trends up strongly; IND_1 and IND_2 trend down strongly
        ret_a[:, :10] = 0.004
        ret_a[:, 10:] = -0.004
        amt_a = np.full((n_t, n_s), 5e7, dtype=np.float64)
        pv_mv = np.full((n_t, n_s), 5e9, dtype=np.float64)
        mask = np.ones((n_t, n_s), dtype=bool)
        leader_sc = np.tile(np.arange(n_s, dtype=np.float64), (n_t, 1))

        w = _build_sw_industry_rotation_weights(
            ret_a,
            amt_a,
            pv_mv,
            mask,
            mask,
            sw_l1,
            leader_sc,
            top_n_ind=2,
            leaders_per_ind=3,
            rebal_every=5,
            min_hold_days=5,
        )
        # By day 100: IND_0 passes MA60 (50% budget), second industry fails MA60 (50% idle cash -> shield)
        self.assertAlmostEqual(float(w[100, :10].sum()), 0.50, places=6)
        self.assertAlmostEqual(float(w[100, 10:].sum()), 0.0, places=6)

    def test_blended_and_multi_sleeve_portfolios_are_strictly_causal(self) -> None:
        rng = np.random.default_rng(7)
        n = 160
        ra = rng.normal(0.0005, 0.015, size=n)
        rb = rng.normal(0.0003, 0.005, size=n)
        rc = rng.normal(0.0004, 0.010, size=n)

        ra_p, rb_p, rc_p = ra.copy(), rb.copy(), rc.copy()
        cut = 100
        ra_p[cut:] = -0.05
        rb_p[cut:] = 0.05
        rc_p[cut:] = -0.04

        b1 = _simulate_blended_portfolio(ra, rb, mode="vol_parity", cost_bps=5.0)
        b2 = _simulate_blended_portfolio(ra_p, rb_p, mode="vol_parity", cost_bps=5.0)
        np.testing.assert_allclose(b1[:cut], b2[:cut], atol=1e-12)

        m1 = _simulate_multi_sleeve_vol_parity({"a": ra, "b": rb, "c": rc}, ["a", "b", "c"], cost_bps=5.0)
        m2 = _simulate_multi_sleeve_vol_parity({"a": ra_p, "b": rb_p, "c": rc_p}, ["a", "b", "c"], cost_bps=5.0)
        assert m1 is not None and m2 is not None
        np.testing.assert_allclose(m1[:cut], m2[:cut], atol=1e-12)

    def test_macro_cta_and_allweather_strict_causality(self) -> None:
        rng = np.random.default_rng(11)
        n_t = 180
        dates = pd.date_range("2022-01-03", periods=n_t, freq="B", tz="UTC")
        cols = list(DOMESTIC_MACRO_ETFS.keys())
        ret_tr = pd.DataFrame(rng.normal(0.0002, 0.005, size=(n_t, len(cols))), index=dates, columns=cols)
        prem = pd.DataFrame(0.0, index=dates, columns=cols)
        elig = pd.DataFrame(True, index=dates, columns=cols)
        bench = {k: rng.normal(0.0003, 0.012, size=n_t) for k in ("CSI300", "CSI500", "CSI1000", "ChiNext")}

        cut = 120
        ret_tr_p = ret_tr.copy()
        ret_tr_p.iloc[cut:] = -0.03
        bench_p = {k: v.copy() for k, v in bench.items()}
        for k in bench_p:
            bench_p[k][cut:] = -0.04

        aw1, _ = _simulate_macro_allweather_risk_parity(dates, bench, ret_tr, ret_tr, elig)
        aw2, _ = _simulate_macro_allweather_risk_parity(dates, bench_p, ret_tr_p, ret_tr_p, elig)
        np.testing.assert_allclose(aw1[:cut], aw2[:cut], atol=1e-12)

        cta1, _ = _simulate_index_style_macro_rotation(dates, bench, ret_tr, ret_tr, prem, elig)
        cta2, _ = _simulate_index_style_macro_rotation(dates, bench_p, ret_tr_p, ret_tr_p, prem, elig)
        np.testing.assert_allclose(cta1[:cut], cta2[:cut], atol=1e-12)

    def test_end_to_end_default_full_suite_runs_all_14_strategies_and_exports_handoff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eq_dir, etf_dir = _build_synthetic_archive(root, n_t=220, n_s=110, seed=101)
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
            # Default Kaggle Run-All path: suite="full" with no model/ablation overrides -> Multi-Strategy Lab
            report = run_strategy_research(cfg, suite="full", output_dir=out_dir, verbose=False)
            self.assertTrue(report["meta"]["multi_strategy_lab"])
            alt = report["alternative_strategies"]
            self.assertEqual(alt["meta"]["n_strategies"], 14)
            # 1 champion + 14 alternatives
            self.assertEqual(len(alt["standalone_scorecard"]), 15)
            self.assertEqual(len(alt["complementarity_table"]), 14)
            self.assertEqual(len(alt["multi_sleeve_portfolios"]), 4)
            # 15 strategies + 4 multi-sleeve portfolios
            self.assertEqual(len(alt["yearly_returns"]), 19)
            self.assertEqual(len(alt["oos_correlation_matrix"]), 15)

            for fname in (
                "ai_handoff_report.md",
                "ai_handoff_report.json",
                "alt_standalone_scorecard.csv",
                "alt_complementarity_audit.csv",
                "alt_multi_sleeve_portfolios.csv",
                "alt_yearly_returns.csv",
                "alt_oos_correlation_matrix.csv",
            ):
                self.assertTrue((out_dir / fname).exists(), f"Missing output file: {fname}")

            md = (out_dir / "ai_handoff_report.md").read_text(encoding="utf-8")
            self.assertIn("[AI_HANDOFF_BEGIN]", md)
            self.assertIn("[AI_HANDOFF_END]", md)
            self.assertIn("Orthogonal Multi-Strategy Standalone Scorecard", md)
            self.assertIn("Complementarity, Gap-Filling & Portfolio Blend Audit", md)
            self.assertIn("Canonical Multi-Sleeve Portfolios", md)
            self.assertIn("Pairwise OOS Daily Return Correlation Matrix", md)
            self.assertIn("largecap_quality_lowvol_value", md)
            self.assertIn("index_style_macro_rotation", md)
            parsed = json.loads((out_dir / "ai_handoff_report.json").read_text(encoding="utf-8"))
            self.assertEqual(parsed["alternative_strategies"]["meta"]["n_strategies"], 14)

    def test_deterministic_equity_strategies_zero_future_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cut = 140
            eq_a, etf_a = _build_synthetic_archive(root / "clean", n_t=190, n_s=90, seed=55, perturb_after=None)
            eq_b, etf_b = _build_synthetic_archive(root / "perturbed", n_t=190, n_s=90, seed=55, perturb_after=cut)

            subset = [
                "largecap_quality_lowvol_value",
                "largecap_garp_quality_growth",
                "allcap_earnings_pead_drift",
                "midlarge_earnings_turnaround_accel",
                "sw_industry_momentum_leaders",
                "sw_industry_fundamental_trend",
                "high_breakout_chip_concentration",
                "inst_smart_money_momentum",
                "macro_allweather_risk_parity",
                "index_style_macro_rotation",
            ]
            dummy_champ = np.zeros(cut, dtype=np.float64)
            cfg_a = SmallCapMLConfig(
                equity_data_dir=eq_a,
                macro_etf_dir=etf_a,
                eval_start="2022-01-03",
                eval_end="2022-07-08",
                is_end="2022-05-01",
                n_seeds=1,
            )
            cfg_b = SmallCapMLConfig(
                equity_data_dir=eq_b,
                macro_etf_dir=etf_b,
                eval_start="2022-01-03",
                eval_end="2022-07-08",
                is_end="2022-05-01",
                n_seeds=1,
            )
            # Determine exact eval length strictly before cut
            with np.load(cfg_a.panel_path) as zp:
                dts = pd.DatetimeIndex(pd.to_datetime(zp["dates_ns"], unit="ns", utc=True))
            ev_n = int(np.sum((dts >= pd.Timestamp("2022-01-03", tz="UTC")) & (dts <= pd.Timestamp("2022-07-08", tz="UTC"))))
            self.assertLess(ev_n, cut)
            dummy_champ = np.zeros(ev_n, dtype=np.float64)

            res_a = run_alternative_strategies_lab(
                cfg_a, strategy_names=subset, champion_returns=dummy_champ, verbose=False
            )
            res_b = run_alternative_strategies_lab(
                cfg_b, strategy_names=subset, champion_returns=dummy_champ, verbose=False
            )
            map_a = {r["strategy"]: r for r in res_a["standalone_scorecard"]}
            map_b = {r["strategy"]: r for r in res_b["standalone_scorecard"]}
            for nm in subset:
                self.assertEqual(map_a[nm]["full_cagr_pct"], map_b[nm]["full_cagr_pct"], f"Lookahead in {nm}!")
                self.assertEqual(map_a[nm]["full_sharpe"], map_b[nm]["full_sharpe"], f"Lookahead in {nm}!")
                self.assertEqual(map_a[nm]["ann_turnover"], map_b[nm]["ann_turnover"], f"Lookahead in {nm}!")


if __name__ == "__main__":
    unittest.main()
