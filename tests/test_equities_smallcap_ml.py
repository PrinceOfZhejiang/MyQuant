"""Unit tests for China A-share small-cap ML causality, features, models, portfolio, and macro shield."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from myquant.equities import (
    DOMESTIC_MACRO_ETFS,
    FUNDAMENTAL_BASE_FEATURES,
    SMALLCAP_FEATURE_NAMES,
    SmallCapMLConfig,
    apply_regime_state_machine,
    build_bear_regime_mask,
    build_beta_ind_residual_target,
    build_buffered_topk_weights,
    build_causal_limit_masks,
    build_causal_st_band_mask,
    build_macro_etf_shield_weights,
    build_open_to_open_target,
    build_smallcap_feature_tensor,
    combine_asymmetric_classifier_horizons,
    combine_gbdt_horizons,
    overlay_idle_cash_with_etf,
    probit_rank_score,
    run_walkforward_asym_binary_gbdt,
    run_walkforward_gbdt,
    simulate_etf_shield,
)


def _make_synthetic_research_cubes(
    n_t: int = 160,
    n_s: int = 45,
    seed: int = 7,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], pd.DatetimeIndex]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-04", periods=n_t, freq="B", tz="UTC")
    rets = rng.normal(0.0003, 0.022, size=(n_t, n_s))
    close_p = 12.0 * np.cumprod(1.0 + rets, axis=0)
    open_p = np.vstack([close_p[:1], close_p[:-1] * (1.0 + rng.normal(0.0, 0.005, size=(n_t - 1, n_s)))])
    high_p = np.maximum(open_p, close_p) * (1.0 + rng.uniform(0.002, 0.025, size=(n_t, n_s)))
    low_p = np.minimum(open_p, close_p) * (1.0 - rng.uniform(0.002, 0.025, size=(n_t, n_s)))
    vol = rng.uniform(2e6, 8e6, size=(n_t, n_s))
    amt = close_p * vol
    turn = rng.uniform(0.005, 0.06, size=(n_t, n_s))
    circ_mv = rng.uniform(2e9, 2e10, size=(n_t, n_s))
    total_mv = circ_mv * 1.2
    traded = np.ones((n_t, n_s), dtype=bool)
    eligible = np.ones((n_t, n_s), dtype=bool)
    inds = np.array([f"SW_{i % 5}" for i in range(n_s)])
    boards = np.array(["main" if i % 4 != 0 else "chinext" for i in range(n_s)])

    panel_data: dict[str, np.ndarray] = {
        "dates_ns": dates.asi8,
        "symbols": np.array([f"{600000 + i:06d}.SH" for i in range(n_s)]),
        "open": open_p,
        "high": high_p,
        "low": low_p,
        "close": close_p,
        "volume": vol,
        "amount": amt,
        "returns": rets,
        "turnover_rate": turn,
        "traded": traded,
        "eligible": eligible,
        "board": boards,
        "sw_l1": inds,
        "days_since_ipo": np.full((n_t, n_s), 800.0),
        "val_circ_mv": circ_mv,
        "val_total_mv": total_mv,
        "outstanding_share": circ_mv / close_p,
        "val_pe_ttm": rng.uniform(8.0, 50.0, size=(n_t, n_s)),
        "val_pb": rng.uniform(0.8, 5.0, size=(n_t, n_s)),
        "val_ps": rng.uniform(0.5, 8.0, size=(n_t, n_s)),
        "val_pcf": rng.uniform(5.0, 40.0, size=(n_t, n_s)),
    }

    hetero_data: dict[str, np.ndarray] = {}
    for fn in FUNDAMENTAL_BASE_FEATURES:
        if not fn.startswith("val_"):
            hetero_data[fn] = rng.normal(0.0, 1.0, size=(n_t, n_s)).astype(np.float32)
    hetero_data["yjyg_neg_landmine"] = np.zeros((n_t, n_s), dtype=np.float32)

    hetero_extra_data: dict[str, np.ndarray] = {
        "pit_rev_accel": rng.normal(0.0, 0.2, size=(n_t, n_s)).astype(np.float32),
        "pit_ann_rev": rng.uniform(5e8, 5e9, size=(n_t, n_s)).astype(np.float32),
        "pit_ann_np": rng.uniform(2e7, 5e8, size=(n_t, n_s)).astype(np.float32),
        "gdhs_chip_accel": rng.normal(0.0, 0.1, size=(n_t, n_s)).astype(np.float32),
        "pit_distress_flag": np.zeros((n_t, n_s), dtype=np.float32),
    }
    return panel_data, hetero_data, hetero_extra_data, dates


class TestCausalUniverseAndFeatures(unittest.TestCase):
    def test_config_validation_and_cost_defaults(self) -> None:
        cfg_core = SmallCapMLConfig(shield_pool="domestic_core", shield_exec="market_open")
        self.assertEqual(cfg_core.effective_shield_cost_bps, 5.0)
        cfg_nav = SmallCapMLConfig(shield_pool="domestic_plus_energy", shield_exec="tr_nav")
        self.assertEqual(cfg_nav.effective_shield_cost_bps, 3.0)
        cfg_bg = SmallCapMLConfig(shield_pool="bond_gold_trend")
        self.assertEqual(cfg_bg.effective_shield_cost_bps, 2.0)
        with self.assertRaises(ValueError):
            SmallCapMLConfig(model_weights=(0.5, 0.5, 0.5))

    def test_causal_st_band_detector_zero_lookahead(self) -> None:
        n_t = 90
        ret = np.zeros((n_t, 3), dtype=np.float64)
        traded = np.ones((n_t, 3), dtype=bool)
        board = np.array(["main", "main", "chinext"])

        # Stock 0 (main): hits +/-5% twice at t=25 and t=30 -> flagged from t=30; breaks +8% at t=50 -> unflagged
        ret[25, 0] = 0.050
        ret[30, 0] = -0.049
        ret[50, 0] = 0.080
        # Stock 1 (main): normal +/-1.5% returns
        ret[:, 1] = 0.015
        # Stock 2 (chinext): hits +5% multiple times, must never be flagged as Main-Board ST
        ret[25, 2] = 0.050
        ret[30, 2] = 0.050

        st_mask = build_causal_st_band_mask(ret, traded, board, window=60)
        self.assertFalse(bool(st_mask[29, 0]))
        self.assertTrue(bool(st_mask[30, 0]))
        self.assertTrue(bool(st_mask[49, 0]))
        self.assertFalse(bool(st_mask[50, 0]))
        self.assertFalse(bool(np.any(st_mask[:, 1])))
        self.assertFalse(bool(np.any(st_mask[:, 2])))

    def test_causal_limit_masks_board_and_date_rules(self) -> None:
        dates = pd.DatetimeIndex(["2020-08-21", "2020-08-24", "2020-08-25"], tz="UTC")
        board = np.array(["main", "main", "chinext", "star"])
        st_causal = np.array(
            [
                [False, True, False, False],
                [False, True, False, False],
                [False, True, False, False],
            ]
        )
        close_p = np.array(
            [
                [10.0, 10.0, 10.0, 10.0],
                [11.0, 10.5, 11.2, 11.2],
                [11.0, 10.5, 13.44, 13.44],
            ]
        )
        open_p = close_p.copy()
        lu, ld, luo, ldo = build_causal_limit_masks(open_p, close_p, board, st_causal, dates)
        self.assertTrue(bool(lu[1, 0]))
        self.assertTrue(bool(lu[1, 1]))
        self.assertFalse(bool(lu[1, 2]))
        self.assertFalse(bool(lu[1, 3]))
        self.assertTrue(bool(lu[2, 2]))
        self.assertTrue(bool(luo[2, 3]))
        self.assertFalse(bool(np.any(ld)))
        self.assertFalse(bool(np.any(ldo)))

    def test_feature_tensor_shape_and_strict_causality(self) -> None:
        p1, h1, h2, _ = _make_synthetic_research_cubes(n_t=150, n_s=40, seed=11)
        base = np.ones((150, 40), dtype=bool)
        sc40 = np.ones((150, 40), dtype=bool)
        X_base = build_smallcap_feature_tensor(p1, h1, h2, base, sc40, p1["val_circ_mv"])
        self.assertEqual(X_base.shape, (150, 40, 64))
        self.assertEqual(X_base.dtype, np.float32)
        self.assertEqual(len(SMALLCAP_FEATURE_NAMES), 64)

        # Mutate all data strictly after t_check = 135 -> row 135 must remain identical
        t_check = 135
        p_mut = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in p1.items()}
        h1_mut = {k: v.copy() for k, v in h1.items()}
        h2_mut = {k: v.copy() for k, v in h2.items()}
        for k in (
            "open",
            "high",
            "low",
            "close",
            "volume",
            "amount",
            "returns",
            "turnover_rate",
            "val_pe_ttm",
            "val_pb",
        ):
            p_mut[k][t_check + 1 :] *= 3.5
        h1_mut["pit_roe_chg_yoy"][t_check + 1 :] = 99.0
        h2_mut["pit_rev_accel"][t_check + 1 :] = -99.0

        X_mut = build_smallcap_feature_tensor(p_mut, h1_mut, h2_mut, base, sc40, p_mut["val_circ_mv"])
        np.testing.assert_allclose(X_base[t_check], X_mut[t_check], rtol=0.0, atol=1e-6, equal_nan=True)


class TestPortfolioShieldAndModels(unittest.TestCase):
    def test_buffered_topk_min_hold_and_industry_cap(self) -> None:
        n_t, n_s = 12, 20
        sw_l1 = np.array(["IND_A"] * 10 + ["IND_B"] * 10)
        univ = np.ones((n_t, n_s), dtype=bool)
        scores = np.tile(np.arange(n_s, 0, -1, dtype=np.float64), (n_t, 1))
        scores[2:, 0] = -10.0

        w = build_buffered_topk_weights(
            scores, univ, sw_l1, top_k=6, sell_buffer_k=10, max_ind_weight=0.50, min_hold_days=5
        )
        self.assertLessEqual(int(np.sum(w[0, :10] > 0)), 3)
        self.assertLessEqual(int(np.sum(w[0, 10:] > 0)), 3)
        self.assertAlmostEqual(float(np.sum(w[0])), 1.0)
        self.assertGreater(w[2, 0], 0.0)
        self.assertGreater(w[4, 0], 0.0)
        self.assertEqual(w[5, 0], 0.0)

    def test_bear_regime_crash_fuse_and_april_override(self) -> None:
        n_t = 40
        sc_nav = np.ones(n_t)
        sc_ma20 = np.ones(n_t)
        sc_ma60 = np.ones(n_t)
        mkt_nav = np.ones(n_t)
        mkt_ma60 = np.ones(n_t)
        breadth = np.full(n_t, 0.60)
        sc_ret5 = np.zeros(n_t)
        ld_rat = np.zeros(n_t)

        sc_ret5[15] = -0.08
        sc_nav[15:18] = 0.92
        ld_rat[15] = 0.025
        sc_nav[19:] = 1.03

        bear = build_bear_regime_mask(sc_nav, sc_ma20, sc_ma60, mkt_nav, mkt_ma60, breadth, sc_ret5, ld_rat, min_dwell=3)
        self.assertFalse(bool(bear[14]))
        self.assertTrue(bool(bear[15]))
        self.assertTrue(bool(bear[17]))
        self.assertFalse(bool(bear[20]))

        eq_w = np.full((n_t, 4), 0.25)
        april = np.zeros(n_t, dtype=bool)
        april[5:8] = True
        w_out = apply_regime_state_machine(eq_w, bear, april_mask=april, april_scale=0.0)
        self.assertEqual(float(w_out[15].sum()), 0.0)
        self.assertEqual(float(w_out[6].sum()), 0.0)
        self.assertAlmostEqual(float(w_out[2].sum()), 1.0)

    def test_macro_shield_premium_cap_and_causal_overlay(self) -> None:
        dates = pd.date_range("2022-01-03", periods=90, freq="B", tz="UTC")
        cols = list(DOMESTIC_MACRO_ETFS.keys())
        rng = np.random.default_rng(123)
        rets = pd.DataFrame(rng.normal(0.0005, 0.005, size=(90, len(cols))), index=dates, columns=cols)
        rets["518880.SH"] = 0.004
        rets["159985.SZ"] = 0.006
        nav = (1.0 + rets).cumprod()
        prem = pd.DataFrame(0.0, index=dates, columns=cols)
        prem["159985.SZ"] = 0.04
        elig = pd.DataFrame(True, index=dates, columns=cols)

        w_df = build_macro_etf_shield_weights(
            nav,
            rets,
            prem,
            elig,
            pool=["511260.SH", "511090.SH", "518880.SH", "159985.SZ", "159980.SZ"],
            top_k=2,
            hold_buf=3,
            rebal_weeks=2,
            entry_prem_cap=0.015,
            hold_prem_cap=0.030,
        )
        np.testing.assert_allclose(w_df.sum(axis=1).to_numpy(), 1.0, atol=1e-10)
        self.assertEqual(float(w_df["159985.SZ"].max()), 0.0)
        self.assertGreater(float(w_df["518880.SH"].iloc[-1]), 0.0)

        sh_ret, ann_to = simulate_etf_shield(w_df, rets, cost_bps=5.0)
        self.assertEqual(len(sh_ret), 90)
        self.assertGreaterEqual(ann_to, 0.0)
        tot = overlay_idle_cash_with_etf(np.zeros(90), np.zeros(90), sh_ret, etf_switch_bps=5.0)
        np.testing.assert_allclose(tot, sh_ret, atol=1e-12)

    def test_synthetic_walkforward_models_and_strict_embargo(self) -> None:
        rng = np.random.default_rng(99)
        n_t, n_s, n_f = 220, 45, 10
        dates = pd.date_range("2022-01-03", periods=n_t, freq="B", tz="UTC")
        X = rng.uniform(0.0, 1.0, size=(n_t, n_s, n_f)).astype(np.float32)
        mask = np.ones((n_t, n_s), dtype=bool)
        vol20 = np.full((n_t, n_s), 0.02, dtype=np.float64)
        open_p = 10.0 * np.cumprod(1.0 + rng.normal(0.0, 0.015, size=(n_t, n_s)), axis=0)
        ret = rng.normal(0.0, 0.015, size=(n_t, n_s))
        luo = np.zeros((n_t, n_s), dtype=bool)
        luo[10, 0] = True
        tgt5 = build_open_to_open_target(open_p, mask, luo, horizon=5)
        self.assertTrue(np.isnan(tgt5[9, 0]))

        ind_codes = np.array([i % 3 for i in range(n_s)])
        bind5 = build_beta_ind_residual_target(tgt5, ret, mask, mask, ind_codes, 3, min_pool_obs=20)
        self.assertTrue(np.any(np.isfinite(bind5[70:150])))

        kw = dict(
            refit_months=2,
            train_window=120,
            max_depth=2,
            num_leaves=4,
            min_data_in_leaf=20,
            n_rounds=8,
            n_seeds=1,
            num_threads=2,
            min_train_end=80,
            min_daily_obs=20,
            min_groups=5,
            verbose=False,
        )
        p_gbdt = run_walkforward_gbdt(X, mask, mask, {5: bind5}, vol20, dates, **kw)
        p_asym = run_walkforward_asym_binary_gbdt(X, mask, mask, {5: bind5}, vol20, dates, **kw)

        sc_a = combine_gbdt_horizons(p_gbdt, mask, horizons=(5,), horizon_weights=(1.0,))
        sc_f = combine_asymmetric_classifier_horizons(p_asym, mask, horizons=(5,), horizon_weights=(1.0,))
        blend = 0.5 * probit_rank_score(sc_a, mask) + 0.5 * probit_rank_score(sc_f, mask)
        self.assertTrue(np.any(np.isfinite(blend[-20:])))

        # Strict embargo check: mutating target inside embargo must not alter last refit predictions
        months = dates.year * 100 + dates.month
        m_starts = [0] + [t for t in range(1, n_t) if months[t] != months[t - 1]]
        t0_last = m_starts[::2][-1]

        bind5_mut = bind5.copy()
        bind5_mut[t0_last - 7 :] = 10.0
        p_gbdt_mut = run_walkforward_gbdt(X, mask, mask, {5: bind5_mut}, vol20, dates, **kw)
        np.testing.assert_allclose(
            p_gbdt["huber_raw_h5"][t0_last:],
            p_gbdt_mut["huber_raw_h5"][t0_last:],
            rtol=0.0,
            atol=1e-6,
            equal_nan=True,
        )

    def test_causal_limit_masks_excludes_suspended_and_supports_bse(self) -> None:
        dates = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"], tz="UTC")
        board = np.array(["main", "bse"])
        st_causal = np.zeros((3, 2), dtype=bool)
        close_p = np.array([[10.0, 10.0], [10.0, 12.0], [10.0, 15.6]])
        open_p = np.array([[10.0, 10.0], [11.0, 12.0], [10.0, 15.6]])
        traded = np.array([[True, True], [False, True], [True, True]])

        lu, ld, luo, ldo = build_causal_limit_masks(open_p, close_p, board, st_causal, dates, traded=traded)
        # Day 1 stock 0 is suspended with stale open=11.0 -> must NOT be flagged as limit_up_open.
        self.assertFalse(bool(luo[1, 0]))
        self.assertFalse(bool(lu[1, 0]))
        # Day 1 stock 1 (BSE) rose +20% (< 30% limit) -> False; day 2 rose +30% -> True.
        self.assertFalse(bool(lu[1, 1]))
        self.assertTrue(bool(lu[2, 1]))

    def test_load_macro_etf_panel_datetime_index_and_unit_nav_adjustment(self) -> None:
        import tempfile
        from pathlib import Path
        from myquant.equities import load_macro_etf_panel

        dates = pd.date_range("2024-01-02", periods=10, freq="B", tz="UTC")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for code in DOMESTIC_MACRO_ETFS:
                # Save with UTC DatetimeIndex (get_etf_dfs schema, no "date" or "净值日期" column)
                unit_nav = np.full(10, 2.0, dtype=np.float64)
                tr_nav = np.ones(10, dtype=np.float64)
                # Constant market open=2.0 -> 2.02 -> ... while mkt_close has noisy +5%/-5% closing premium
                mkt_open = 2.0 * (1.01 ** np.arange(10))
                mkt_close = unit_nav * np.where(np.arange(10) % 2 == 0, 1.05, 0.95)
                df = pd.DataFrame(
                    {
                        "unit_nav": unit_nav,
                        "tr_ret": np.zeros(10, dtype=np.float64),
                        "tr_nav": tr_nav,
                        "mkt_open": mkt_open,
                        "mkt_close": mkt_close,
                        "premium_pct": mkt_close / unit_nav - 1.0,
                    },
                    index=pd.DatetimeIndex(dates, name="datetime"),
                )
                df.to_parquet(tmp_dir / f"{code}.parquet", engine="pyarrow")

            _, ret_oo, _, _, _ = load_macro_etf_panel(dates, etf_dir=tmp_dir)
            # True open-to-open return is exactly +1% every interior day, unaffected by +/-5% closing premium.
            np.testing.assert_allclose(ret_oo["518880.SH"].iloc[:-1].to_numpy(), 0.01, atol=1e-10)

    def test_overlay_idle_cash_open_aligned_no_double_counting_and_empty_guards(self) -> None:
        from myquant.equities import build_bond_gold_trend_shield, count_weekly_orders
        from myquant.equities.features import compute_rolling_argmax_recency

        # Day 0: cash; Day 1: buy 100% equities at open; Day 2: sell 100% equities at open; Day 3: cash
        eq_ret = np.array([0.0, 0.02, -0.01, 0.0])
        open_lev = np.array([0.0, 1.0, 0.0, 0.0])
        etf_ret = np.array([0.0, 0.05, 0.03, 0.01])

        tot = overlay_idle_cash_with_etf(eq_ret, open_lev, etf_ret, etf_switch_bps=0.0, aligned_at_open=True)
        # Day 1 must earn equity ONLY (0.02), not equity + ETF (0.07).
        # Day 2 must earn overnight equity (-0.01) + open-to-open ETF (0.03) = 0.02.
        np.testing.assert_allclose(tot, np.array([0.0, 0.02, 0.02, 0.01]), atol=1e-12)

        # Empty input guards
        self.assertEqual(len(overlay_idle_cash_with_etf(np.zeros(0), np.zeros(0), np.zeros(0))), 0)
        self.assertEqual(len(build_bond_gold_trend_shield(np.zeros(0), np.zeros(0))), 0)
        self.assertEqual(count_weekly_orders(np.zeros((0, 3)), np.zeros(0, dtype=bool)), 0.0)
        with self.assertRaises(ValueError):
            compute_rolling_argmax_recency(np.ones((5, 2)), window=1)


if __name__ == "__main__":
    unittest.main()
