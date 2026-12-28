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

    def test_fast_cs_industry_rank_and_extended_features_causality(self) -> None:
        from myquant.equities import (
            EXTENDED_SMALLCAP_FEATURE_NAMES,
            build_smallcap_feature_tensor,
            fast_cs_industry_rank,
        )

        # Within-industry ranking must separate industries cleanly and return NaN if group < min_obs
        arr = np.array([[10.0, 20.0, 30.0, 40.0, 50.0, 1.0, 2.0]], dtype=np.float64)
        mask = np.ones_like(arr, dtype=bool)
        ind_codes = np.array([0, 0, 0, 0, 0, 1, 1], dtype=np.int64)
        rk = fast_cs_industry_rank(arr, mask, ind_codes, n_ind=2, min_obs=5)
        np.testing.assert_allclose(rk[0, :5], np.array([0.2, 0.4, 0.6, 0.8, 1.0]), atol=1e-12)
        self.assertTrue(np.all(np.isnan(rk[0, 5:])))

        # Extended 85-feature tensor must have exact width and strict causality (zero lookahead)
        rng = np.random.default_rng(7)
        n_t, n_s = 90, 16
        close_p = 10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=(n_t, n_s)), axis=0))
        open_p = close_p * (1.0 + rng.normal(0.0, 0.005, size=(n_t, n_s)))
        high_p = np.maximum(open_p, close_p) * (1.0 + rng.uniform(0.001, 0.02, size=(n_t, n_s)))
        low_p = np.minimum(open_p, close_p) * (1.0 - rng.uniform(0.001, 0.02, size=(n_t, n_s)))
        ret = np.vstack([np.zeros((1, n_s)), close_p[1:] / close_p[:-1] - 1.0])
        amt = rng.uniform(3e7, 2e8, size=(n_t, n_s))
        vol = amt / close_p
        turn = rng.uniform(0.5, 5.0, size=(n_t, n_s))
        traded = np.ones((n_t, n_s), dtype=bool)
        sw_l1 = np.array(["IndA"] * 8 + ["IndB"] * 8)
        board = np.array(["main"] * 12 + ["chinext"] * 4)
        pv_mv = rng.uniform(2e9, 8e9, size=(n_t, n_s))
        val_pe_ttm = rng.uniform(10.0, 40.0, size=(n_t, n_s))
        val_pb = rng.uniform(1.0, 5.0, size=(n_t, n_s))
        val_ps = rng.uniform(1.0, 6.0, size=(n_t, n_s))
        val_pcf = rng.uniform(5.0, 30.0, size=(n_t, n_s))
        val_peg = rng.uniform(0.5, 3.0, size=(n_t, n_s))

        def _make_inputs(shock_tail: bool) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
            c = close_p.copy()
            a = amt.copy()
            if shock_tail:
                c[75:] *= 2.5
                a[75:] *= 5.0
            r = np.vstack([np.zeros((1, n_s)), c[1:] / c[:-1] - 1.0])
            p_d = {
                "open": open_p, "high": high_p, "low": low_p, "close": c,
                "volume": vol, "amount": a, "returns": r, "turnover_rate": turn,
                "traded": traded, "sw_l1": sw_l1, "board": board,
                "days_since_ipo": np.full((n_t, n_s), 500.0),
                "val_total_mv": pv_mv * 1.2, "val_circ_mv": pv_mv,
                "val_pe_ttm": val_pe_ttm,
                "val_pb": val_pb,
                "val_ps": val_ps,
                "val_pcf": val_pcf,
                "val_peg": val_peg,
            }
            h_keys = [
                "pit_roe_chg_yoy", "pit_np_accel", "pit_fresh_earn_drift", "pit_gm_chg_yoy",
                "pit_rev_yoy", "pit_cfo_to_bv", "pit_accrual_qual", "gdhs_neg_chg_2p",
                "gdhs_fresh_drop", "gdhs_stealth_accum", "yjyg_surp_vs_prev", "yjyg_chg_pct",
                "yjyg_fresh_surprise", "yjyg_neg_landmine", "pit_roe_ann", "pit_np_yoy",
                "pit_np_qoq", "pit_rev_qoq", "lhb_inst_net_20d", "lhb_neg_hotmoney_20d",
            ]
            h_d = {k: np.full((n_t, n_s), 0.1 * (idx + 1), dtype=np.float32) for idx, k in enumerate(h_keys)}
            he_keys = [
                "pit_rev_accel", "pit_ann_rev", "pit_ann_np", "gdhs_chip_accel",
                "pit_bvps", "pit_cash_conv", "pit_npm_chg_yoy", "pit_prof_streak",
            ]
            he_d = {k: np.full((n_t, n_s), 5.0 + idx, dtype=np.float32) for idx, k in enumerate(he_keys)}
            return p_d, h_d, he_d

        from myquant.equities import build_packed_smallcap_features

        base_m = np.ones((n_t, n_s), dtype=bool)
        p1, h1, he1 = _make_inputs(shock_tail=False)
        p2, h2, he2 = _make_inputs(shock_tail=True)
        X1 = build_smallcap_feature_tensor(p1, h1, he1, base_m, base_m, pv_mv, feature_set="extended")
        X2 = build_smallcap_feature_tensor(p2, h2, he2, base_m, base_m, pv_mv, feature_set="extended")
        Xp = build_packed_smallcap_features(p1, h1, he1, base_m, base_m, pv_mv, feature_set="extended")
        self.assertEqual(X1.shape, (n_t, n_s, len(EXTENDED_SMALLCAP_FEATURE_NAMES)))
        self.assertEqual(Xp.shape, X1.shape)
        self.assertEqual(len(EXTENDED_SMALLCAP_FEATURE_NAMES), 84)
        self.assertNotIn("pit_bp_calc", EXTENDED_SMALLCAP_FEATURE_NAMES)
        X_leg = build_smallcap_feature_tensor(
            p1, h1, he1, base_m, base_m, pv_mv, feature_set="extended", include_legacy_pit_bp_calc=True
        )
        self.assertEqual(X_leg.shape[2], 85)
        np.testing.assert_allclose(X1[:75], X2[:75], equal_nan=True)
        np.testing.assert_allclose(Xp.values, X1[Xp.row_t, Xp.col_s, :], equal_nan=True)

    def test_liquidity_regime_signals_modes_and_strict_lag1(self) -> None:
        from myquant.equities import compute_liquidity_regime_signals

        n_t = 100
        rng = np.random.default_rng(123)
        m_bal = np.full(n_t, 1.5e12, dtype=np.float64)
        m_buy = m_bal * (0.08 + rng.normal(0.0, 0.002, size=n_t))
        # Day 80: huge ignition spike; Day 85: frozen liquidity slump
        m_buy[80] = m_bal[80] * 0.14
        m_buy[85] = m_bal[85] * 0.05

        fe0, fr0 = compute_liquidity_regime_signals(
            n_t, mode="margin_open", margin_balance=m_bal, margin_buy=m_buy, z_window=60, min_periods=20
        )
        fe1, fr1 = compute_liquidity_regime_signals(
            n_t, mode="margin_lag1", margin_balance=m_bal, margin_buy=m_buy, z_window=60, min_periods=20
        )
        self.assertTrue(bool(fe0[80]))
        self.assertTrue(bool(fr0[85]))
        # Strict 1-day shift invariance between margin_open and margin_lag1
        self.assertFalse(bool(fe1[0]))
        np.testing.assert_array_equal(fe1[1:], fe0[:-1])
        np.testing.assert_array_equal(fr1[1:], fr0[:-1])

        # Pure market_amount mode ignores margin and detects turnover surge strictly causally
        amt = np.full((n_t, 5), 1e8, dtype=np.float64) * (1.0 + rng.normal(0.0, 0.02, size=(n_t, 5)))
        amt[82] *= 3.0
        fe_amt, fr_amt = compute_liquidity_regime_signals(
            n_t, mode="market_amount", amount=amt, z_window=60, min_periods=20, market_amount_ignite_z=1.5
        )
        self.assertTrue(bool(fe_amt[82]))
        self.assertFalse(np.any(fr_amt))

        # Off mode & missing-data fallback must return all-False cleanly
        fe_off, fr_off = compute_liquidity_regime_signals(n_t, mode="off", margin_balance=m_bal, margin_buy=m_buy)
        self.assertFalse(np.any(fe_off) or np.any(fr_off))
        fe_none, fr_none = compute_liquidity_regime_signals(n_t, mode="margin_open")
        self.assertFalse(np.any(fe_none) or np.any(fr_none))

    def test_regime_state_machine_liquidity_fast_exit_and_frozen_scaling(self) -> None:
        w = np.full((5, 2), 0.5, dtype=np.float64)
        bear = np.array([False, True, True, True, False])
        april = np.array([False, False, False, True, False])
        fast_exit = np.array([False, False, True, True, False])
        frozen = np.array([False, False, False, False, True])

        out = apply_regime_state_machine(
            w,
            bear,
            april_mask=april,
            april_scale=0.0,
            bear_fast_exit=fast_exit,
            frozen_liquidity=frozen,
            frozen_scale=0.5,
        )
        # Day 0: normal (1.0); Day 1: bear (0.0); Day 2: bear fast-exit (1.0);
        # Day 3: April still overrides to 0.0; Day 4: frozen liquidity (0.5)
        np.testing.assert_allclose(out.sum(axis=1), np.array([1.0, 0.0, 1.0, 0.0, 0.5]), atol=1e-12)

    def test_build_macro_shield_honors_inv_vol_weighting(self) -> None:
        import tempfile
        from pathlib import Path
        from myquant.equities import SmallCapMLConfig, build_macro_shield

        dates = pd.date_range("2024-01-02", periods=90, freq="B", tz="UTC")
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for code in DOMESTIC_MACRO_ETFS:
                # Make 511260.SH low-vol steady uptrend and 159981.SZ high-vol strong uptrend
                if code == "511260.SH":
                    r = np.full(len(dates), 0.0008) + rng.normal(0.0, 0.001, size=len(dates))
                elif code == "159981.SZ":
                    r = np.full(len(dates), 0.0040) + rng.normal(0.0, 0.020, size=len(dates))
                else:
                    r = np.full(len(dates), -0.0010)
                nav = np.cumprod(1.0 + r)
                df = pd.DataFrame(
                    {
                        "unit_nav": nav,
                        "tr_ret": r,
                        "tr_nav": nav,
                        "mkt_open": nav,
                        "mkt_close": nav,
                        "premium_pct": np.zeros(len(dates)),
                    },
                    index=pd.DatetimeIndex(dates, name="datetime"),
                )
                df.to_parquet(tmp_dir / f"{code}.parquet", engine="pyarrow")

            cfg_ew = SmallCapMLConfig(
                macro_etf_dir=tmp_dir, shield_pool="domestic_plus_energy", shield_weighting="ew"
            )
            cfg_iv = SmallCapMLConfig(
                macro_etf_dir=tmp_dir, shield_pool="domestic_plus_energy", shield_weighting="inv_vol"
            )
            _, w_ew, _ = build_macro_shield(dates, cfg_ew)
            _, w_iv, _ = build_macro_shield(dates, cfg_iv)
            # In inv_vol mode, low-vol Treasury receives strictly higher weight than high-vol Energy Chemical
            self.assertAlmostEqual(float(w_ew["511260.SH"].iloc[-1]), 0.5, places=6)
            self.assertGreater(float(w_iv["511260.SH"].iloc[-1]), float(w_iv["159981.SZ"].iloc[-1]))

    def test_export_latest_rebalance_signals_combines_equity_and_shield(self) -> None:
        import tempfile
        from pathlib import Path
        from myquant.equities import SmallCapMLConfig, SmallCapMLResult, export_latest_rebalance_signals

        dates = pd.date_range("2025-01-02", periods=2, freq="B", tz="UTC")
        eq_w = np.array([[0.0, 0.0], [0.25, 0.25]], dtype=np.float64)
        sh_w = pd.DataFrame({"511260.SH": [1.0, 0.6], "518880.SH": [0.0, 0.4]}, index=dates)
        res = SmallCapMLResult(
            config=SmallCapMLConfig(),
            dates=dates,
            symbols=["000001.SZ", "000002.SZ"],
            daily=pd.DataFrame(index=dates),
            equity_weights=eq_w,
            shield_weights=sh_w,
            metrics_full={},
            metrics_is={},
            metrics_oos={},
            metrics_equity_only={},
            yearly_returns=pd.Series(dtype=float),
            annual_turnover=0.0,
            orders_per_week=0.0,
            model_ic_summary=pd.DataFrame(),
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_csv = Path(tmp) / "latest_target_weights.csv"
            df = export_latest_rebalance_signals(res, out_csv)
            self.assertTrue(out_csv.exists())
            self.assertEqual(len(df), 4)
            self.assertAlmostEqual(float(df["target_weight"].sum()), 1.0, places=6)
            etf_map = dict(zip(df.loc[df["asset_type"] == "macro_etf", "symbol"], df.loc[df["asset_type"] == "macro_etf", "target_weight"]))
            self.assertAlmostEqual(etf_map["511260.SH"], 0.30, places=6)
            self.assertAlmostEqual(etf_map["518880.SH"], 0.20, places=6)

    def test_append_panel_rows_multiday_gap_backfill(self) -> None:
        import importlib.util
        from pathlib import Path

        spec = importlib.util.spec_from_file_location(
            "update_a_share_panel",
            Path(__file__).resolve().parents[1] / "scripts" / "equities" / "update_a_share_panel.py",
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(mod)

        old_dates = pd.date_range("2026-11-02", periods=15, freq="B", tz="UTC")
        new_dates = list(pd.date_range("2026-11-23", periods=3, freq="B", tz="UTC"))
        n_old, n_s = len(old_dates), 2
        close0 = np.full((n_old, n_s), 10.0, dtype=np.float32)
        panel = {
            "dates_ns": old_dates.asi8.astype(np.int64),
            "symbols": np.array(["000001.SZ", "600000.SH"]),
            "sw_l1": np.array(["Bank", "Bank"]),
            "board": np.array(["main", "main"]),
            "tier": np.array(["core", "core"]),
            "is_st": np.array([False, False]),
            "days_since_ipo": np.full((n_old, n_s), 500.0, dtype=np.float32),
            "open": close0.copy(),
            "high": close0.copy(),
            "low": close0.copy(),
            "close": close0.copy(),
            "volume": np.full((n_old, n_s), 1e6, dtype=np.float32),
            "amount": np.full((n_old, n_s), 1e7, dtype=np.float32),
            "returns": np.zeros((n_old, n_s), dtype=np.float32),
            "volatility": np.full((n_old, n_s), 0.01, dtype=np.float32),
            "traded": np.ones((n_old, n_s), dtype=bool),
            "eligible": np.ones((n_old, n_s), dtype=bool),
            "limit_up": np.zeros((n_old, n_s), dtype=bool),
            "limit_down": np.zeros((n_old, n_s), dtype=bool),
            "limit_up_open": np.zeros((n_old, n_s), dtype=bool),
            "limit_down_open": np.zeros((n_old, n_s), dtype=bool),
            "turnover_rate": np.full((n_old, n_s), 1.0, dtype=np.float32),
            "outstanding_share": np.full((n_old, n_s), 1e8, dtype=np.float32),
            "margin_balance": np.full(n_old, 1.5e12, dtype=np.float64),
            "margin_buy": np.full(n_old, 1.0e11, dtype=np.float64),
            "avg_collateral_ratio": np.full(n_old, 260.0, dtype=np.float64),
            "val_total_mv": np.full((n_old, n_s), 1e9, dtype=np.float32),
            "val_circ_mv": np.full((n_old, n_s), 1e9, dtype=np.float32),
            "val_pe_ttm": np.full((n_old, n_s), 20.0, dtype=np.float32),
            "val_pb": np.full((n_old, n_s), 2.0, dtype=np.float32),
            "bench_000300_SH": np.full(n_old, 4000.0, dtype=np.float64),
        }
        hetero = {
            "dates_ns": old_dates.asi8.astype(np.int64),
            "symbols": panel["symbols"].copy(),
            "pit_np_yoy": np.full((n_old, n_s), 0.2, dtype=np.float32),
            "lhb_inst_net_5d": np.full((n_old, n_s), 1.0, dtype=np.float32),
        }
        extra = {"pit_npm": np.full((n_old, n_s), 0.1, dtype=np.float32)}

        new_c = np.array([[10.5, 11.0], [10.5, 11.0], [11.0, 12.1]], dtype=np.float32)
        new_ohlcv = {
            "open": new_c,
            "high": new_c,
            "low": new_c,
            "close": new_c,
            "volume": np.full((3, n_s), 2e6, dtype=np.float32),
            "amount": new_c * 2e6,
            "turnover_rate": np.full((3, n_s), 2.0, dtype=np.float32),
        }
        out_p, out_h, out_e = mod.append_panel_rows(
            panel,
            hetero,
            extra,
            new_dates,
            new_ohlcv,
            new_margin={"margin_balance": np.array([1.6e12, 1.61e12, np.nan])},
        )
        self.assertEqual(out_p["close"].shape, (n_old + 3, n_s))
        self.assertAlmostEqual(float(out_p["returns"][n_old, 0]), 0.05, places=5)
        self.assertTrue(bool(out_p["limit_up"][n_old, 1]))  # +10% main board hit limit_up
        self.assertAlmostEqual(float(out_p["val_pe_ttm"][n_old, 0]), 21.0, places=4)  # scaled by 10.5/10.0
        self.assertGreater(float(out_p["days_since_ipo"][-1, 0]), 500.0)
        self.assertAlmostEqual(float(out_h["pit_np_yoy"][-1, 0]), 0.2, places=5)
        self.assertAlmostEqual(float(out_h["lhb_inst_net_5d"][-1, 0]), 0.85, places=5)
        self.assertEqual(out_e["pit_npm"].shape, (n_old + 3, n_s))

    def test_supermind_signal_receiver_reloads_late_csv_at_open_auction(self) -> None:
        import importlib.util
        import tempfile
        from pathlib import Path

        spec = importlib.util.spec_from_file_location(
            "supermind_signal_receiver",
            Path(__file__).resolve().parents[1] / "scripts" / "equities" / "supermind_signal_receiver.py",
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(mod)

        orders: list[tuple[str, float]] = []
        mod.enable_open_bar = lambda: None
        mod.set_benchmark = lambda x: None
        mod.PerShare = lambda **kw: kw
        mod.set_commission = lambda x: None
        mod.PriceSlippage = lambda x: x
        mod.set_slippage = lambda x: None
        mod.set_volume_limit = lambda **kw: None
        mod.order_target_percent = lambda s, w: orders.append((s, round(float(w), 4)))

        class _Pos:
            def __init__(self, amt: float, mv: float) -> None:
                self.amount = amt
                self.market_value = mv

        class _Port:
            portfolio_value = 100000.0
            positions = {"000001.SZ": _Pos(1000.0, 50000.0)}

        class _Ctx:
            portfolio = _Port()

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "latest_target_weights.csv"
            mod.SIGNAL_CSV_PATH = str(csv_path)
            ctx = _Ctx()
            mod.init(ctx)
            # At 09:00 before_trading, CSV has not been uploaded yet
            mod.before_trading(ctx)
            self.assertEqual(ctx.target_weights, {})
            # User uploads CSV at 09:15 (before 09:24 deadline)
            pd.DataFrame(
                [
                    {"signal_date": "2026-11-30", "symbol": "511260.SH", "target_weight": 0.60},
                    {"signal_date": "2026-11-30", "symbol": "518880.SH", "target_weight": 0.40},
                ]
            ).to_csv(csv_path, index=False)
            # At 09:26 open_auction: reloads CSV and sells 000001.SZ first
            mod.open_auction(ctx, {})
            self.assertEqual(orders, [("000001.SZ", 0.0)])
            # At 09:30 handle_bar: buys 511260.SH and 518880.SH
            mod.handle_bar(ctx, {})
            self.assertEqual(orders, [("000001.SZ", 0.0), ("511260.SH", 0.6), ("518880.SH", 0.4)])

            # At 15:30 after_trading: exports real settled positions + hold_days
            acct_csv = Path(tmp) / "current_account_state.csv"
            mod.ACCOUNT_STATE_CSV_PATH = str(acct_csv)
            ctx.portfolio.available_cash = 50000.0
            mod.after_trading(ctx)
            self.assertTrue(acct_csv.exists())
            self.assertEqual(ctx.hold_days, {"000001.SZ": 1})
            df_state = pd.read_csv(acct_csv)
            self.assertEqual(
                list(df_state.columns),
                [
                    "as_of_date",
                    "portfolio_value",
                    "available_cash",
                    "symbol",
                    "amount",
                    "market_value",
                    "current_weight",
                    "hold_days",
                ],
            )
            self.assertEqual(df_state.loc[0, "symbol"], "000001.SZ")
            self.assertEqual(int(df_state.loc[0, "hold_days"]), 1)
            self.assertAlmostEqual(float(df_state.loc[0, "portfolio_value"]), 100000.0, places=2)
            # Second session increments hold_days to 2
            mod.after_trading(ctx)
            self.assertEqual(ctx.hold_days, {"000001.SZ": 2})

    def test_select_single_step_from_real_holdings_honors_hold_days_and_buffer(self) -> None:
        import importlib.util
        import tempfile
        from pathlib import Path

        spec = importlib.util.spec_from_file_location(
            "generate_daily_signals",
            Path(__file__).resolve().parents[1] / "scripts" / "equities" / "generate_daily_signals.py",
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(mod)

        # 12 stocks across 6 industries; top_k=5, sell_buffer_k=8, min_hold_days=10, max_ind_weight=0.40 (max 2/ind)
        symbols = [f"0000{i:02d}.SZ" for i in range(1, 13)]
        sw_l1 = np.array([f"IND_{i // 2}" for i in range(12)], dtype="U8")
        # Scores descending from index 0 (rank 1) to index 11 (rank 12)
        scores = np.linspace(12.0, 1.0, 12)
        tradable = np.ones(12, dtype=bool)

        with tempfile.TemporaryDirectory() as tmp:
            acct_path = Path(tmp) / "current_account_state.csv"
            pd.DataFrame(
                [
                    # Rank 11 (> buffer 8), hold_days=4 (< 10) -> MUST STAY (locked)
                    {
                        "as_of_date": "2026-11-30",
                        "portfolio_value": 250000.0,
                        "available_cash": 10000.0,
                        "symbol": symbols[10],
                        "amount": 1000,
                        "market_value": 50000.0,
                        "current_weight": 0.2,
                        "hold_days": 4,
                    },
                    # Rank 12 (> buffer 8), hold_days=12 (>= 10) -> MUST SELL
                    {
                        "as_of_date": "2026-11-30",
                        "portfolio_value": 250000.0,
                        "available_cash": 10000.0,
                        "symbol": symbols[11],
                        "amount": 1000,
                        "market_value": 50000.0,
                        "current_weight": 0.2,
                        "hold_days": 12,
                    },
                    # Rank 7 (<= buffer 8), hold_days=15 (>= 10) -> MUST STAY (inside buffer)
                    {
                        "as_of_date": "2026-11-30",
                        "portfolio_value": 250000.0,
                        "available_cash": 10000.0,
                        "symbol": symbols[6],
                        "amount": 1000,
                        "market_value": 50000.0,
                        "current_weight": 0.2,
                        "hold_days": 15,
                    },
                    # Held macro ETF -> safely ignored in equity selection
                    {
                        "as_of_date": "2026-11-30",
                        "portfolio_value": 250000.0,
                        "available_cash": 10000.0,
                        "symbol": "511260.SH",
                        "amount": 500,
                        "market_value": 50000.0,
                        "current_weight": 0.2,
                        "hold_days": 2,
                    },
                ]
            ).to_csv(acct_path, index=False)

            state = mod.load_account_state_csv(acct_path)
            self.assertAlmostEqual(state["portfolio_value"], 250000.0, places=2)
            self.assertEqual(state["hold_days"][symbols[10]], 4)
            self.assertEqual(state["hold_days"][symbols[11]], 12)

            w = mod.select_single_step_from_holdings(
                scores,
                tradable,
                symbols,
                sw_l1,
                state["hold_days"],
                top_k=5,
                sell_buffer_k=8,
                max_ind_weight=0.40,
                min_hold_days=10,
            )
            chosen = {symbols[i] for i in np.flatnonzero(w > 0)}
            # Expect kept: symbols[6], symbols[10]; dropped: symbols[11]; filled top 3: symbols[0], [1], [2]
            self.assertEqual(chosen, {symbols[0], symbols[1], symbols[2], symbols[6], symbols[10]})
            self.assertAlmostEqual(float(w.sum()), 1.0, places=6)

    def test_to_1e8_rmb_normalizes_exchange_margin_units(self) -> None:
        import importlib.util
        from pathlib import Path

        spec = importlib.util.spec_from_file_location(
            "update_a_share_panel_units",
            Path(__file__).resolve().parents[1] / "scripts" / "equities" / "update_a_share_panel.py",
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(mod)

        self.assertAlmostEqual(mod._to_1e8_rmb(1.05e12), 10500.0, places=4)  # SSE Yuan -> 1e8 RMB
        self.assertAlmostEqual(mod._to_1e8_rmb(10200.5), 10200.5, places=4)  # SZSE already 1e8 RMB
        self.assertTrue(np.isnan(mod._to_1e8_rmb(np.nan)))
        # BSE returns Wan Yuan (1e4 RMB): 25323.39 Wan -> 2.5323 Yi; 698663.83 Wan -> 69.8664 Yi
        self.assertAlmostEqual(mod._bse_to_1e8_rmb(25323.39), 2.532339, places=4)
        self.assertAlmostEqual(mod._bse_to_1e8_rmb(698663.83), 69.866383, places=4)
        self.assertAlmostEqual(mod._bse_to_1e8_rmb(77125.15), 7.712515, places=4)
        self.assertAlmostEqual(mod._bse_to_1e8_rmb(7.4e9), 74.0, places=4)  # Yuan fallback

        # Margin quality gate MUST block corrupted margin_buy >= 50% of margin_balance
        n_t, n_s = 3, 120
        bad_m = {
            "open": np.full((n_t, n_s), 10.0, dtype=np.float32),
            "high": np.full((n_t, n_s), 10.5, dtype=np.float32),
            "low": np.full((n_t, n_s), 9.5, dtype=np.float32),
            "close": np.full((n_t, n_s), 10.0, dtype=np.float32),
            "volume": np.full((n_t, n_s), 1_000_000.0, dtype=np.float32),
            "amount": np.full((n_t, n_s), 10_000_000.0, dtype=np.float32),
            "returns": np.zeros((n_t, n_s), dtype=np.float32),
            "traded": np.ones((n_t, n_s), dtype=np.bool_),
            "turnover_rate": np.full((n_t, n_s), 0.02, dtype=np.float32),
            "days_since_ipo": np.full((n_t, n_s), 200.0, dtype=np.float32),
            "val_circ_mv": np.full((n_t, n_s), 5.0e9, dtype=np.float32),
            "margin_balance": np.array([21000.0, 21100.0, 21800.0], dtype=np.float64),
            "margin_buy": np.array([1200.0, 1400.0, 79094.25], dtype=np.float64),
        }
        rep = mod.validate_panel_quality(bad_m, old_t=2)
        self.assertFalse(rep["passed"])
        self.assertTrue(any("abnormal margin ratio" in e for e in rep["errors"]))

    def test_parse_tencent_quote_text_units_and_date(self) -> None:
        import importlib.util
        from pathlib import Path

        spec = importlib.util.spec_from_file_location(
            "update_a_share_panel_tx",
            Path(__file__).resolve().parents[1] / "scripts" / "equities" / "update_a_share_panel.py",
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(mod)

        self.assertEqual(mod._canonical_to_tx_code("600519.SH"), "sh600519")
        self.assertEqual(mod._canonical_to_tx_code("000001.SZ"), "sz000001")
        self.assertEqual(mod._canonical_to_tx_code("430047.BJ"), "bj430047")

        fields = [""] * 50
        fields[0], fields[1], fields[2] = "1", "贵州茅台", "600519"
        fields[3], fields[4], fields[5] = "1500.00", "1480.00", "1490.00"
        fields[6] = "40000"
        fields[30] = "20261201150000"
        fields[33], fields[34] = "1510.00", "1485.00"
        fields[36], fields[37], fields[38], fields[39] = "40000", "600000", "0.37", "22.5"
        fields[44], fields[45], fields[46] = "18500.0", "18500.0", "6.8"
        raw = f'v_sh600519="{"~".join(fields)}";'

        parsed = mod._parse_tencent_quote_text(raw, {"sh600519": "600519.SH"})
        self.assertIn("600519.SH", parsed)
        row = parsed["600519.SH"]
        self.assertAlmostEqual(row["close"], 1500.0, places=4)
        self.assertAlmostEqual(row["open"], 1490.0, places=4)
        self.assertAlmostEqual(row["volume"], 4_000_000.0, places=2)
        self.assertAlmostEqual(row["amount"], 6_000_000_000.0, places=2)
        self.assertAlmostEqual(row["turnover_rate"], 0.0037, places=6)
        self.assertAlmostEqual(row["val_total_mv"], 1.85e12, places=2)
        self.assertAlmostEqual(row["val_pe_ttm"], 22.5, places=4)
        self.assertAlmostEqual(row["val_pb"], 6.8, places=4)
        self.assertEqual(row["quote_date"], "20261201")

    def test_gmtrade_executor_planning_and_hold_days(self) -> None:
        import importlib.util
        from pathlib import Path

        spec = importlib.util.spec_from_file_location(
            "gmtrade_executor_test",
            Path(__file__).resolve().parents[1] / "scripts" / "equities" / "gmtrade_executor.py",
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(mod)

        # Symbol conversions and tick rounding
        self.assertEqual(mod.canonical_to_gm_symbol("600519.SH"), "SHSE.600519")
        self.assertEqual(mod.canonical_to_gm_symbol("000001.SZ"), "SZSE.000001")
        self.assertEqual(mod.gm_to_canonical_symbol("SHSE.511260"), "511260.SH")
        self.assertEqual(mod.gm_to_canonical_symbol("SZSE.159985"), "159985.SZ")
        self.assertTrue(mod.is_etf_symbol("511260.SH"))
        self.assertFalse(mod.is_etf_symbol("600519.SH"))
        self.assertAlmostEqual(mod.round_to_tick(136.3346, "511260.SH"), 136.335, places=4)
        self.assertAlmostEqual(mod.round_to_tick(10.126, "000001.SZ"), 10.13, places=4)

        # Idempotent trading-day hold_days tracker
        t1 = mod.update_hold_days_tracker(None, ["511260.SH", "511090.SH"], "2026-12-02")
        self.assertEqual(t1["hold_days"], {"511090.SH": 1, "511260.SH": 1})
        t1_again = mod.update_hold_days_tracker(t1, ["511260.SH", "511090.SH"], "2026-12-02")
        self.assertEqual(t1_again["hold_days"], {"511090.SH": 1, "511260.SH": 1})
        t2 = mod.update_hold_days_tracker(t1, ["511260.SH", "000001.SZ"], "2026-12-03")
        self.assertEqual(t2["hold_days"], {"000001.SZ": 1, "511260.SH": 2})

        # Rebalance planning: sell exited stock, respect limit-up buy skip, respect T+1 & lot sizing
        target_w = {"511260.SH": 0.50, "000001.SZ": 0.25, "000002.SZ": 0.25}
        curr_pos = {
            "511090.SH": {"volume": 4000, "sellable": 4000, "price": 120.0, "market_value": 480000.0},
            "511260.SH": {"volume": 3600, "sellable": 3600, "price": 136.0, "market_value": 489600.0},
        }
        quotes = {
            "511090.SH": {"last": 120.0, "bid1": 120.0, "ask1": 120.01, "high_limit": 132.0, "low_limit": 108.0},
            "511260.SH": {"last": 136.0, "bid1": 136.0, "ask1": 136.01, "high_limit": 149.6, "low_limit": 122.4},
            "000001.SZ": {"last": 10.0, "bid1": 9.99, "ask1": 10.0, "high_limit": 11.0, "low_limit": 9.0},
            # 000002.SZ is locked at limit-up -> must be skipped!
            "000002.SZ": {"last": 11.0, "bid1": 11.0, "ask1": 11.0, "high_limit": 11.0, "low_limit": 9.0},
        }
        sells, buys, skipped = mod.plan_rebalance_orders(
            target_w, curr_pos, nav=1_000_000.0, available_cash=30_400.0, live_quotes=quotes
        )
        self.assertEqual([o["gm_symbol"] for o in sells], ["SHSE.511090"])
        self.assertEqual(sells[0]["volume"], 4000)
        # 511260.SH is at 48.96% vs 50% (within 2.5% drift buffer -> no buy); 000002.SZ limit-up skipped
        self.assertEqual([o["gm_symbol"] for o in buys], ["SZSE.000001"])
        self.assertEqual(buys[0]["volume"] % 100, 0)
        self.assertGreater(buys[0]["volume"], 20000)
        self.assertTrue(any("000002.SZ" in s for s in skipped))

    def test_feishu_notifier_card_and_signature(self) -> None:
        import importlib.util
        from pathlib import Path

        spec = importlib.util.spec_from_file_location(
            "feishu_notifier_test",
            Path(__file__).resolve().parents[1] / "scripts" / "equities" / "feishu_notifier.py",
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(mod)

        sig = mod.compute_feishu_signature(1700000000, "test_secret")
        self.assertTrue(isinstance(sig, str) and len(sig) > 20)
        self.assertEqual(sig, mod.compute_feishu_signature(1700000000, "test_secret"))

        summary = {
            "signal_date": "2026-12-02",
            "regime": "BEAR_SHIELD",
            "effective_liquidity_mode": "margin_open",
            "latest_margin_fresh": True,
            "selection_mode": "real_account_state",
            "effective_capital": 1_000_000.0,
            "equity_weight_sum": 0.0,
            "shield_weight_sum": 1.0,
        }
        tgt_df = pd.DataFrame(
            [{"symbol": "511260.SH", "asset_class": "macro_etf", "target_weight": 0.5, "est_shares": 3600}]
        )
        card = mod.build_daily_signal_card(summary, tgt_df)
        self.assertEqual(card["msg_type"], "interactive")
        self.assertEqual(card["card"]["header"]["template"], "orange")

        card_err = mod.build_daily_signal_card(
            summary,
            tgt_df,
            execution_report={"dry_run": False, "errors": ["BUY 000001.SZ rejected"]},
        )
        self.assertEqual(card_err["card"]["header"]["template"], "red")

    def test_corporate_action_reconciliation_prevents_fake_ex_dividend_crash(self) -> None:
        import importlib.util
        from pathlib import Path

        spec = importlib.util.spec_from_file_location(
            "update_a_share_panel_ca",
            Path(__file__).resolve().parents[1] / "scripts" / "equities" / "update_a_share_panel.py",
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(mod)

        old_dates = pd.date_range("2026-11-02", periods=10, freq="B", tz="UTC")
        new_dates = [pd.Timestamp("2026-11-16", tz="UTC")]
        n_old, n_s = len(old_dates), 2
        close0 = np.column_stack([np.full(n_old, 20.0), np.full(n_old, 10.0)]).astype(np.float32)
        panel = {
            "dates_ns": old_dates.asi8.astype(np.int64),
            "symbols": np.array(["600001.SH", "000001.SZ"]),
            "sw_l1": np.array(["IndA", "IndB"]),
            "board": np.array(["main", "main"]),
            "tier": np.array(["core", "core"]),
            "is_st": np.array([False, False]),
            "days_since_ipo": np.full((n_old, n_s), 500.0, dtype=np.float32),
            "open": close0.copy(),
            "high": close0.copy(),
            "low": close0.copy(),
            "close": close0.copy(),
            "volume": np.full((n_old, n_s), 1e6, dtype=np.float32),
            "amount": close0 * 1e6,
            "returns": np.zeros((n_old, n_s), dtype=np.float32),
            "volatility": np.full((n_old, n_s), 0.01, dtype=np.float32),
            "traded": np.ones((n_old, n_s), dtype=bool),
            "eligible": np.ones((n_old, n_s), dtype=bool),
            "limit_up": np.zeros((n_old, n_s), dtype=bool),
            "limit_down": np.zeros((n_old, n_s), dtype=bool),
            "limit_up_open": np.zeros((n_old, n_s), dtype=bool),
            "limit_down_open": np.zeros((n_old, n_s), dtype=bool),
            "turnover_rate": np.full((n_old, n_s), 0.02, dtype=np.float32),
            "outstanding_share": np.full((n_old, n_s), 1e8, dtype=np.float32),
            "margin_balance": np.full(n_old, 1.5e12, dtype=np.float64),
            "margin_buy": np.full(n_old, 1.0e11, dtype=np.float64),
            "avg_collateral_ratio": np.full(n_old, 260.0, dtype=np.float64),
            "val_total_mv": np.full((n_old, n_s), 2e9, dtype=np.float32),
            "val_circ_mv": np.full((n_old, n_s), 2e9, dtype=np.float32),
            "val_pe_ttm": np.full((n_old, n_s), 20.0, dtype=np.float32),
            "val_pb": np.full((n_old, n_s), 2.0, dtype=np.float32),
            "bench_000300_SH": np.full(n_old, 4000.0, dtype=np.float64),
        }
        hetero = {"dates_ns": old_dates.asi8.astype(np.int64), "symbols": panel["symbols"].copy()}
        extra = {"dates_ns": old_dates.asi8.astype(np.int64)}

        # Stock 0 undergoes a 10-for-10 split: exchange prev_close drops from 20.0 -> 10.0, new close = 10.2 (+2%)
        # Stock 1 has no split: prev_close = 10.0, new close = 10.1 (+1%)
        new_c = np.array([[10.2, 10.1]], dtype=np.float32)
        new_ohlcv = {
            "open": new_c.copy(),
            "high": new_c.copy(),
            "low": new_c.copy(),
            "close": new_c.copy(),
            "volume": np.full((1, n_s), 2e6, dtype=np.float32),
            "amount": new_c * 2e6,
            "turnover_rate": np.full((1, n_s), 0.02, dtype=np.float32),
        }
        ca_log: list[dict] = []
        out_p, _, _ = mod.append_panel_rows(
            panel,
            hetero,
            extra,
            new_dates,
            new_ohlcv,
            prev_close_first_day=np.array([10.0, 10.0], dtype=np.float64),
            live_is_st={1: True},
            corporate_action_log=ca_log,
        )
        self.assertEqual(len(ca_log), 1)
        self.assertEqual(ca_log[0]["symbol"], "600001.SH")
        self.assertAlmostEqual(ca_log[0]["adj_ratio"], 0.5, places=4)
        # Historical close rescaled from 20.0 -> 10.0, so return is +2.0% instead of fake -49.0%
        self.assertAlmostEqual(float(out_p["close"][n_old - 1, 0]), 10.0, places=4)
        self.assertAlmostEqual(float(out_p["returns"][n_old, 0]), 0.02, places=4)
        self.assertAlmostEqual(float(out_p["returns"][n_old, 1]), 0.01, places=4)
        self.assertTrue(bool(out_p["is_st"][1]))

    def test_validate_panel_quality_gate_blocks_corrupt_data(self) -> None:
        import importlib.util
        from pathlib import Path

        spec = importlib.util.spec_from_file_location(
            "update_a_share_panel_qg",
            Path(__file__).resolve().parents[1] / "scripts" / "equities" / "update_a_share_panel.py",
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(mod)

        n_t, n_s = 3, 120
        base = {
            "open": np.full((n_t, n_s), 10.0, dtype=np.float32),
            "high": np.full((n_t, n_s), 10.5, dtype=np.float32),
            "low": np.full((n_t, n_s), 9.8, dtype=np.float32),
            "close": np.full((n_t, n_s), 10.2, dtype=np.float32),
            "returns": np.full((n_t, n_s), 0.02, dtype=np.float32),
            "traded": np.ones((n_t, n_s), dtype=bool),
            "turnover_rate": np.full((n_t, n_s), 0.025, dtype=np.float32),
            "days_since_ipo": np.full((n_t, n_s), 400.0, dtype=np.float32),
            "val_circ_mv": np.full((n_t, n_s), 3e9, dtype=np.float32),
            "margin_balance": np.full(n_t, 1.5e12, dtype=np.float64),
        }
        rep_ok = mod.validate_panel_quality(base, old_t=2)
        self.assertTrue(rep_ok["passed"])

        # Corrupt 1: 100x turnover unit drift (2.5 instead of 0.025)
        bad_turn = dict(base)
        bad_turn["turnover_rate"] = np.full((n_t, n_s), 2.5, dtype=np.float32)
        rep_turn = mod.validate_panel_quality(bad_turn, old_t=2)
        self.assertFalse(rep_turn["passed"])
        self.assertTrue(any("Turnover rate" in e for e in rep_turn["errors"]))

        # Corrupt 2: Non-positive price on a traded bar
        bad_px = {k: v.copy() for k, v in base.items()}
        bad_px["close"][2, 5] = -1.0
        rep_px = mod.validate_panel_quality(bad_px, old_t=2)
        self.assertFalse(rep_px["passed"])
        self.assertTrue(any("non-positive" in e for e in rep_px["errors"]))

    def test_gmtrade_executor_blocks_live_st_delisting_and_5pct_band_on_buy(self) -> None:
        import importlib.util
        from pathlib import Path

        spec = importlib.util.spec_from_file_location(
            "gmtrade_executor_st_guard",
            Path(__file__).resolve().parents[1] / "scripts" / "equities" / "gmtrade_executor.py",
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(mod)

        target_w = {
            "000001.SZ": 0.25,  # Clean normal stock -> BUY allowed
            "000002.SZ": 0.25,  # Live *ST name -> BUY blocked
            "600003.SH": 0.25,  # Live delisting name (退) -> BUY blocked
            "600004.SH": 0.25,  # Normal name but 5% ST limit band -> BUY blocked
        }
        # Currently holding 000005.SZ which JUST got capped *ST -> SELL must STILL be allowed!
        curr_pos = {
            "000005.SZ": {"volume": 5000, "sellable": 5000, "price": 5.0, "market_value": 25000.0},
        }
        quotes = {
            "000001.SZ": {"name": "平安银行", "last": 10.0, "prev_close": 10.0, "bid1": 9.99, "ask1": 10.0, "high_limit": 11.0, "low_limit": 9.0},
            "000002.SZ": {"name": "*ST测试", "last": 3.0, "prev_close": 3.0, "bid1": 2.99, "ask1": 3.0, "high_limit": 3.15, "low_limit": 2.85},
            "600003.SH": {"name": "退市样例", "last": 2.0, "prev_close": 2.0, "bid1": 1.99, "ask1": 2.0, "high_limit": 2.20, "low_limit": 1.80},
            "600004.SH": {"name": "隐藏帽子", "last": 10.0, "prev_close": 10.0, "bid1": 9.99, "ask1": 10.0, "high_limit": 10.50, "low_limit": 9.50},
            "000005.SZ": {"name": "*ST持仓", "last": 5.0, "prev_close": 5.0, "bid1": 4.99, "ask1": 5.0, "high_limit": 5.25, "low_limit": 4.75},
        }
        sells, buys, skipped = mod.plan_rebalance_orders(
            target_w, curr_pos, nav=100_000.0, available_cash=75_000.0, live_quotes=quotes
        )
        self.assertEqual([o["symbol"] for o in sells], ["000005.SZ"])
        self.assertEqual([o["symbol"] for o in buys], ["000001.SZ"])
        self.assertTrue(any("000002.SZ" in s and "ST/delisting" in s for s in skipped))
        self.assertTrue(any("600003.SH" in s and "ST/delisting" in s for s in skipped))
        self.assertTrue(any("600004.SH" in s and "5% ST limit band" in s for s in skipped))

    def test_apply_yjbb_pit_overlay_exact_units_and_valuation_recalibration(self) -> None:
        import importlib.util
        from pathlib import Path

        spec = importlib.util.spec_from_file_location(
            "update_a_share_panel_yjbb",
            Path(__file__).resolve().parents[1] / "scripts" / "equities" / "update_a_share_panel.py",
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(mod)

        # 5 historical rows + 2 newly appended days (2026-08-25, 2026-08-26)
        n_t, n_s = 7, 2
        out_panel = {
            "close": np.full((n_t, n_s), 20.0, dtype=np.float32),
            "val_total_mv": np.full((n_t, n_s), 2.0e10, dtype=np.float32),
            "val_pe_ttm": np.full((n_t, n_s), 20.0, dtype=np.float32),
            "val_ps": np.full((n_t, n_s), 9.9, dtype=np.float32),
            "val_pcf": np.full((n_t, n_s), 9.9, dtype=np.float32),
            "val_peg": np.full((n_t, n_s), 9.9, dtype=np.float32),
        }
        h_keys = (
            "pit_np_yoy", "pit_rev_yoy", "pit_np_qoq", "pit_rev_qoq",
            "pit_roe_ann", "pit_roe_chg_yoy", "pit_gm", "pit_gm_chg_yoy",
            "pit_cfo_to_bv", "pit_accrual_qual", "pit_np_accel", "pit_fresh_earn_drift",
        )
        out_hetero = {k: np.full((n_t, n_s), 10.0, dtype=np.float32) for k in h_keys}
        e_keys = (
            "pit_npm", "pit_npm_chg_yoy", "pit_cash_conv", "pit_prof_streak",
            "pit_rev_accel", "pit_ann_rev", "pit_ann_np", "pit_bvps", "pit_distress_flag",
        )
        out_extra = {k: np.full((n_t, n_s), 1.0, dtype=np.float32) for k in e_keys}
        out_extra["pit_npm"][:] = np.float32(0.15)
        out_extra["pit_ann_np"][:] = np.float32(-1.0e8)
        out_extra["pit_distress_flag"][:] = np.float32(0.0)

        # H1 report (20260630 -> ann_factor = 2.0):
        # Stock 0 announced on 2026-08-25 (strict next-day PIT -> MUST NOT activate same-day on 2026-08-25!)
        # Stock 1 announced on 2026-08-24 with negative equity (bvps = -0.5) -> active on 2026-08-25
        yjbb = pd.DataFrame(
            [
                {
                    "股票代码": "600519",
                    "最新公告日期": "2026-08-25",
                    "净利润-净利润": 5.0e8,
                    "净利润-同比增长": 25.0,
                    "净利润-季度环比增长": 12.0,
                    "营业总收入-营业总收入": 2.5e9,
                    "营业总收入-同比增长": 18.0,
                    "营业总收入-季度环比增长": 8.0,
                    "净资产收益率": 15.0,
                    "销售毛利率": 42.5,
                    "每股收益": 1.0,
                    "每股净资产": 10.0,
                    "每股经营现金流量": 1.25,
                },
                {
                    "股票代码": "000001",
                    "最新公告日期": "2026-08-24",
                    "净利润-净利润": -2.0e8,
                    "净利润-同比增长": -80.0,
                    "净利润-季度环比增长": -30.0,
                    "营业总收入-营业总收入": 1.0e9,
                    "营业总收入-同比增长": -20.0,
                    "营业总收入-季度环比增长": -10.0,
                    "净资产收益率": -5.0,
                    "销售毛利率": 15.0,
                    "每股收益": -0.5,
                    "每股净资产": -0.5,
                    "每股经营现金流量": -0.2,
                },
            ]
        )
        new_dates = [pd.Timestamp("2026-08-25", tz="UTC"), pd.Timestamp("2026-08-26", tz="UTC")]
        code_to_sym = {"600519": "600519.SH", "000001": "000001.SZ"}
        sym_to_idx = {"600519.SH": 0, "000001.SZ": 1}

        n_upd = mod.apply_yjbb_pit_overlay(
            out_panel, out_hetero, out_extra, yjbb, "20260630", code_to_sym, sym_to_idx, new_dates
        )
        self.assertEqual(n_upd, 2)
        # Strict next-day PIT causality: 600519.SH announced on Aug 25 must NOT appear same-day on Aug 25 (row 5)
        self.assertAlmostEqual(float(out_hetero["pit_np_yoy"][5, 0]), 10.0, places=4)
        self.assertAlmostEqual(float(out_panel["val_ps"][5, 0]), 9.9, places=4)
        # On Aug 26 (row 6): exact percentage-point & annualized units
        self.assertAlmostEqual(float(out_hetero["pit_np_yoy"][6, 0]), 25.0, places=4)
        self.assertAlmostEqual(float(out_hetero["pit_roe_ann"][6, 0]), 30.0, places=4)  # 15% * 2 (H1)
        self.assertAlmostEqual(float(out_hetero["pit_roe_chg_yoy"][6, 0]), 20.0, places=4)  # 30 - 10
        self.assertAlmostEqual(float(out_hetero["pit_gm"][6, 0]), 42.5, places=4)
        self.assertAlmostEqual(float(out_hetero["pit_cfo_to_bv"][6, 0]), 0.25, places=4)  # (1.25*2)/10
        self.assertAlmostEqual(float(out_hetero["pit_accrual_qual"][6, 0]), 0.05, places=4)  # (1.25-1.0)*2/10
        self.assertAlmostEqual(float(out_extra["pit_npm"][6, 0]), 0.20, places=4)  # 5e8 / 2.5e9
        self.assertAlmostEqual(float(out_extra["pit_cash_conv"][6, 0]), 1.25, places=4)
        self.assertAlmostEqual(float(out_extra["pit_bvps"][6, 0]), 10.0, places=4)
        self.assertAlmostEqual(float(out_extra["pit_ann_rev"][6, 0]), 5.0e9, places=1)
        self.assertAlmostEqual(float(out_extra["pit_prof_streak"][6, 0]), 2.0, places=4)
        # Exact valuation recalibration on out_panel
        self.assertAlmostEqual(float(out_panel["val_ps"][6, 0]), 4.0, places=4)   # 2e10 / 5e9
        self.assertAlmostEqual(float(out_panel["val_pcf"][6, 0]), 8.0, places=4)  # 20 / (1.25*2)
        self.assertAlmostEqual(float(out_panel["val_peg"][6, 0]), 0.8, places=4)  # 20 / 25
        # Distress flag triggered on 000001.SZ (bvps <= 0 & consecutive loss)
        self.assertEqual(float(out_extra["pit_distress_flag"][5, 1]), 1.0)
        self.assertEqual(float(out_extra["pit_prof_streak"][5, 1]), 0.0)

        # Positive net profit RMB with negative YoY growth MUST reset pit_prof_streak to 0.0
        yjbb_neg_yoy = pd.DataFrame(
            [
                {
                    "股票代码": "600519",
                    "最新公告日期": "2026-08-25",
                    "净利润-净利润": 5.0e8,
                    "净利润-同比增长": -0.25,
                }
            ]
        )
        out_extra["pit_prof_streak"][4, 0] = np.float32(3.0)
        mod.apply_yjbb_pit_overlay(
            out_panel, out_hetero, out_extra, yjbb_neg_yoy, "20260630", code_to_sym, sym_to_idx, new_dates
        )
        self.assertEqual(float(out_extra["pit_prof_streak"][6, 0]), 0.0)

    def test_validate_panel_quality_blocks_volume_amount_unit_mismatch(self) -> None:
        import importlib.util
        from pathlib import Path

        spec = importlib.util.spec_from_file_location(
            "update_a_share_panel_pva",
            Path(__file__).resolve().parents[1] / "scripts" / "equities" / "update_a_share_panel.py",
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(mod)

        n_t, n_s = 3, 120
        base = {
            "open": np.full((n_t, n_s), 10.0, dtype=np.float32),
            "high": np.full((n_t, n_s), 10.5, dtype=np.float32),
            "low": np.full((n_t, n_s), 9.5, dtype=np.float32),
            "close": np.full((n_t, n_s), 10.0, dtype=np.float32),
            "volume": np.full((n_t, n_s), 1_000_000.0, dtype=np.float32),
            "amount": np.full((n_t, n_s), 10_000_000.0, dtype=np.float32),
            "returns": np.zeros((n_t, n_s), dtype=np.float32),
            "traded": np.ones((n_t, n_s), dtype=np.bool_),
            "turnover_rate": np.full((n_t, n_s), 0.02, dtype=np.float32),
            "days_since_ipo": np.full((n_t, n_s), 200.0, dtype=np.float32),
            "val_circ_mv": np.full((n_t, n_s), 5.0e9, dtype=np.float32),
        }
        ok_rep = mod.validate_panel_quality(base, old_t=2)
        self.assertTrue(ok_rep["passed"], ok_rep["errors"])
        self.assertAlmostEqual(ok_rep["metrics"]["median_amt_over_vc"], 1.0, places=3)

        # Simulate a 100x lots-vs-shares bug on the appended row (volume 100x too small -> amt/(v*c) = 100.0)
        bad_vol = {k: v.copy() for k, v in base.items()}
        bad_vol["volume"][2] = np.float32(10_000.0)
        bad_rep = mod.validate_panel_quality(bad_vol, old_t=2)
        self.assertFalse(bad_rep["passed"])
        self.assertTrue(any("amount/(volume*close)" in e for e in bad_rep["errors"]))

    def test_append_panel_rows_refreshes_outstanding_share_from_circ_mv(self) -> None:
        import importlib.util
        from pathlib import Path

        spec = importlib.util.spec_from_file_location(
            "update_a_share_panel_os",
            Path(__file__).resolve().parents[1] / "scripts" / "equities" / "update_a_share_panel.py",
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(mod)

        dates = pd.date_range("2026-11-24", periods=2, freq="B", tz="UTC")
        old_panel = {
            "dates_ns": dates.asi8.astype(np.int64),
            "symbols": np.array(["000001.SZ"], dtype="U10"),
            "board": np.array(["main"], dtype="U8"),
            "is_st": np.array([False], dtype=np.bool_),
            "open": np.array([[20.0], [20.0]], dtype=np.float32),
            "high": np.array([[20.5], [20.5]], dtype=np.float32),
            "low": np.array([[19.5], [19.5]], dtype=np.float32),
            "close": np.array([[20.0], [20.0]], dtype=np.float32),
            "volume": np.array([[1e6], [1e6]], dtype=np.float32),
            "amount": np.array([[2e7], [2e7]], dtype=np.float32),
            "returns": np.array([[0.0], [0.0]], dtype=np.float32),
            "volatility": np.array([[np.nan], [np.nan]], dtype=np.float32),
            "traded": np.array([[True], [True]], dtype=np.bool_),
            "eligible": np.array([[True], [True]], dtype=np.bool_),
            "limit_up": np.array([[False], [False]], dtype=np.bool_),
            "limit_down": np.array([[False], [False]], dtype=np.bool_),
            "limit_up_open": np.array([[False], [False]], dtype=np.bool_),
            "limit_down_open": np.array([[False], [False]], dtype=np.bool_),
            "turnover_rate": np.array([[0.01], [0.01]], dtype=np.float32),
            "outstanding_share": np.array([[1e8], [1e8]], dtype=np.float32),
            "days_since_ipo": np.array([[500.0], [501.0]], dtype=np.float32),
            "val_circ_mv": np.array([[2e9], [2e9]], dtype=np.float32),
            "val_total_mv": np.array([[2e9], [2e9]], dtype=np.float32),
        }
        empty_h = {"dates_ns": dates.asi8.astype(np.int64)}
        # 2-for-1 split: close halves to 10.0, circ_mv stays 2e9 -> outstanding_share MUST refresh to 2e8!
        new_ohlcv = {
            "open": np.array([[10.0]], dtype=np.float32),
            "high": np.array([[10.2]], dtype=np.float32),
            "low": np.array([[9.8]], dtype=np.float32),
            "close": np.array([[10.0]], dtype=np.float32),
            "volume": np.array([[2e6]], dtype=np.float32),
            "amount": np.array([[2e7]], dtype=np.float32),
            "turnover_rate": np.array([[0.01]], dtype=np.float32),
        }
        new_val = {
            "val_circ_mv": np.array([[2e9]], dtype=np.float32),
            "val_total_mv": np.array([[2e9]], dtype=np.float32),
        }
        out_p, _, _ = mod.append_panel_rows(
            old_panel,
            empty_h,
            empty_h,
            [pd.Timestamp("2026-11-26", tz="UTC")],
            new_ohlcv,
            new_valuation=new_val,
            prev_close_first_day=np.array([10.0], dtype=np.float64),
        )
        self.assertAlmostEqual(float(out_p["outstanding_share"][2, 0]), 2e8, delta=1e3)

    def test_annual_panel_maintenance_ipo_expansion_pit_and_health_audit(self) -> None:
        import importlib.util
        import json
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location(
            "annual_panel_maintenance_test",
            root / "scripts" / "equities" / "annual_panel_maintenance.py",
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(mod)

        # Verify annual maintenance notebook is valid JSON with expected shared-dataset workflow
        nb_path = root / "notebooks" / "kaggle_annual_maintenance.ipynb"
        nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(len(nb_data["cells"]), 5)

        dates = pd.date_range("2026-08-17", periods=10, freq="B", tz="UTC")
        dates_ns = dates.as_unit("ns").asi8.astype(np.int64)
        n_t, old_n = len(dates), 2
        panel = {
            "dates_ns": dates_ns,
            "symbols": np.array(["600519.SH", "000001.SZ"], dtype="<U16"),
            "sw_l1": np.array(["食品饮料", "银行"], dtype="<U16"),
            "board": np.array(["main", "main"], dtype="<U16"),
            "tier": np.array(["csi300", "csi300"], dtype="<U16"),
            "is_st": np.array([False, False], dtype=np.bool_),
            "days_since_ipo": np.full((n_t, old_n), 1000.0, dtype=np.float32),
            "open": np.full((n_t, old_n), 20.0, dtype=np.float32),
            "high": np.full((n_t, old_n), 20.5, dtype=np.float32),
            "low": np.full((n_t, old_n), 19.5, dtype=np.float32),
            "close": np.full((n_t, old_n), 20.0, dtype=np.float32),
            "volume": np.full((n_t, old_n), 1_000_000.0, dtype=np.float32),
            "amount": np.full((n_t, old_n), 20_000_000.0, dtype=np.float32),
            "returns": np.zeros((n_t, old_n), dtype=np.float32),
            "volatility": np.full((n_t, old_n), 0.02, dtype=np.float32),
            "traded": np.ones((n_t, old_n), dtype=np.bool_),
            "eligible": np.ones((n_t, old_n), dtype=np.bool_),
            "limit_up": np.zeros((n_t, old_n), dtype=np.bool_),
            "limit_down": np.zeros((n_t, old_n), dtype=np.bool_),
            "limit_up_open": np.zeros((n_t, old_n), dtype=np.bool_),
            "limit_down_open": np.zeros((n_t, old_n), dtype=np.bool_),
            "turnover_rate": np.full((n_t, old_n), 0.01, dtype=np.float32),
            "outstanding_share": np.full((n_t, old_n), 1.0e8, dtype=np.float32),
            "val_total_mv": np.full((n_t, old_n), 2.0e9, dtype=np.float32),
            "val_circ_mv": np.full((n_t, old_n), 2.0e9, dtype=np.float32),
            "val_pe_ttm": np.full((n_t, old_n), 15.0, dtype=np.float32),
            "val_pb": np.full((n_t, old_n), 2.0, dtype=np.float32),
            "val_ps": np.full((n_t, old_n), 3.0, dtype=np.float32),
            "val_pcf": np.full((n_t, old_n), 10.0, dtype=np.float32),
            "val_peg": np.full((n_t, old_n), 1.0, dtype=np.float32),
        }
        hetero = {
            "dates_ns": dates_ns,
            "symbols": np.array(["600519.SH", "000001.SZ"], dtype="<U16"),
            "pit_np_yoy": np.full((n_t, old_n), 10.0, dtype=np.float32),
            "pit_rev_yoy": np.full((n_t, old_n), 10.0, dtype=np.float32),
            "pit_roe_ann": np.full((n_t, old_n), 12.0, dtype=np.float32),
            "pit_gm": np.full((n_t, old_n), 30.0, dtype=np.float32),
            "pit_cfo_to_bv": np.full((n_t, old_n), 0.10, dtype=np.float32),
            "pit_accrual_qual": np.full((n_t, old_n), 0.01, dtype=np.float32),
            "pit_fresh_earn_drift": np.zeros((n_t, old_n), dtype=np.float32),
            "lhb_inst_net_20d": np.zeros((n_t, old_n), dtype=np.float32),
        }
        extra = {
            "pit_npm": np.full((n_t, old_n), 0.10, dtype=np.float32),
            "pit_cash_conv": np.full((n_t, old_n), 1.0, dtype=np.float32),
            "pit_prof_streak": np.full((n_t, old_n), 1.0, dtype=np.float32),
            "pit_ann_rev": np.full((n_t, old_n), 1.0e9, dtype=np.float32),
            "pit_ann_np": np.full((n_t, old_n), 1.0e8, dtype=np.float32),
            "pit_bvps": np.full((n_t, old_n), 5.0, dtype=np.float32),
            "pit_distress_flag": np.zeros((n_t, old_n), dtype=np.float32),
        }

        # Newly listed ChiNext IPO (301999.SZ) starts trading on day index 4 (2026-08-21)
        ipo_dates = dates[4:]
        hist_new = {
            "301999.SZ": pd.DataFrame(
                {
                    "open": [10.0, 11.0, 11.5, 12.0, 12.5, 13.0],
                    "high": [11.2, 11.6, 12.1, 12.6, 13.1, 13.5],
                    "low": [9.8, 10.8, 11.2, 11.8, 12.2, 12.8],
                    "close": [11.0, 11.5, 12.0, 12.5, 13.0, 13.0],
                    "volume": [2_000_000.0] * 6,
                    "amount": [22e6, 23e6, 24e6, 25e6, 26e6, 26e6],
                    "turnover": [0.05] * 6,
                },
                index=ipo_dates,
            )
        }
        spot_df = pd.DataFrame.from_dict(
            {
                "301999.SZ": {
                    "name": "测试新股",
                    "is_st": False,
                    "close": 13.0,
                    "val_total_mv": 1.3e9,
                    "val_circ_mv": 5.2e8,
                    "val_pe_ttm": 26.0,
                    "val_pb": 3.25,
                }
            },
            orient="index",
        )

        p2, h2, e2, added = mod.expand_archives_with_new_symbols(
            panel, hetero, extra, ["301999.SZ"], hist_new, spot_df
        )
        self.assertEqual(added, ["301999.SZ"])
        self.assertEqual(p2["close"].shape, (n_t, 3))
        self.assertEqual(h2["pit_np_yoy"].shape, (n_t, 3))
        self.assertEqual(e2["pit_bvps"].shape, (n_t, 3))
        self.assertEqual(str(p2["board"][2]), "chinext")
        self.assertTrue(np.isnan(p2["days_since_ipo"][3, 2]))
        self.assertAlmostEqual(float(p2["days_since_ipo"][4, 2]), 0.0, places=4)
        self.assertFalse(bool(p2["eligible"][9, 2]))  # < 60 days since IPO -> NOT eligible yet
        self.assertAlmostEqual(float(p2["outstanding_share"][9, 2]), 4.0e7, delta=1e3)  # 5.2e8 / 13.0
        self.assertEqual(float(h2["lhb_inst_net_20d"][0, 2]), 0.0)

        # Multi-quarter PIT reconciliation: 301999.SZ H1 report announced on day index 6 (2026-08-25)
        yjbb_q = {
            "20260630": pd.DataFrame(
                [
                    {
                        "股票代码": "301999",
                        "最新公告日期": str(dates[6].date()),
                        "净利润-净利润": 5.0e7,
                        "净利润-同比增长": 40.0,
                        "营业总收入-营业总收入": 2.6e8,
                        "营业总收入-同比增长": 25.0,
                        "净资产收益率": 10.0,
                        "销售毛利率": 38.0,
                        "每股收益": 0.5,
                        "每股净资产": 4.0,
                        "每股经营现金流量": 0.6,
                    }
                ]
            )
        }
        q_counts = mod.reconcile_recent_quarters_pit(p2, h2, e2, yjbb_q, lookback_days=10)
        self.assertEqual(q_counts["20260630"], 1)
        # Strict causality: day index 5 MUST still be NaN; day index 6+ populated with exact H1 annualized units
        self.assertTrue(np.isnan(h2["pit_np_yoy"][5, 2]))
        self.assertAlmostEqual(float(h2["pit_np_yoy"][6, 2]), 40.0, places=4)
        self.assertAlmostEqual(float(h2["pit_roe_ann"][6, 2]), 20.0, places=4)  # 10 * 2
        self.assertAlmostEqual(float(h2["pit_accrual_qual"][6, 2]), 0.05, places=4)  # (0.6-0.5)*2/4
        self.assertAlmostEqual(float(p2["val_ps"][9, 2]), 2.5, places=4)  # 1.3e9 / (2.6e8*2)

        # Full archive health check MUST pass on clean archives and FAIL on shape corruption
        health_ok = mod.audit_archive_health(p2, h2, e2)
        self.assertTrue(health_ok["passed"], health_ok["errors"])
        self.assertEqual(health_ok["summary"]["n_symbols"], 3)

        bad_e = dict(e2)
        bad_e["pit_bvps"] = e2["pit_bvps"][:, :2]
        health_bad = mod.audit_archive_health(p2, h2, bad_e)
        self.assertFalse(health_bad["passed"])

    def test_star_board_volume_unit_per_board_gate_bse_margin_and_etf_nav_healing(self) -> None:
        import importlib.util
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        root = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location(
            "update_a_share_panel_fixes_test",
            root / "scripts" / "equities" / "update_a_share_panel.py",
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(mod)

        # 1. Tencent qt.gtimg.cn: STAR (688/689) reports shares (x1), Main/ChiNext/BSE report lots (x100)
        def _make_qt_payload(name: str, code: str, close: float, vol_raw: float, amt_wan: float) -> str:
            f = ["0"] * 50
            f[1] = name
            f[2] = code
            f[3] = str(close)
            f[4] = str(close)
            f[5] = str(close)
            f[6] = str(vol_raw)
            f[30] = "20261202150000"
            f[33] = str(close * 1.01)
            f[34] = str(close * 0.99)
            f[36] = str(vol_raw)
            f[37] = str(amt_wan)
            f[38] = "1.50"
            f[39] = "25.0"
            f[44] = "500.0"
            f[45] = "600.0"
            f[46] = "3.0"
            return "~".join(f)

        raw_txt = (
            f'v_sh600519="{_make_qt_payload("贵州茅台", "600519", 1500.0, 40000.0, 600000.0)}";\n'
            f'v_sh688981="{_make_qt_payload("中芯国际", "688981", 100.0, 47000000.0, 470000.0)}";\n'
        )
        parsed = mod._parse_tencent_quote_text(
            raw_txt, {"sh600519": "600519.SH", "sh688981": "688981.SH"}
        )
        self.assertAlmostEqual(parsed["600519.SH"]["volume"], 4_000_000.0, places=2)
        self.assertAlmostEqual(parsed["688981.SH"]["volume"], 47_000_000.0, places=2)
        for sym in ("600519.SH", "688981.SH"):
            pva = parsed[sym]["amount"] / (parsed[sym]["volume"] * parsed[sym]["close"])
            self.assertAlmostEqual(pva, 1.0, places=3)

        # 2. Per-board Quality Gate MUST block a STAR-only 100x volume bug even if full-market median is ~1.0
        n_main, n_star = 200, 30
        n_s = n_main + n_star
        boards = np.array(["main"] * n_main + ["star"] * n_star, dtype="<U16")
        syms = np.array(
            [f"{600000 + i:06d}.SH" for i in range(n_main)]
            + [f"{688001 + i:06d}.SH" for i in range(n_star)],
            dtype="<U16",
        )
        close = np.full((3, n_s), 20.0, dtype=np.float32)
        vol = np.full((3, n_s), 500_000.0, dtype=np.float32)
        amt = (vol * close).astype(np.float32)
        panel_ok = {
            "symbols": syms,
            "board": boards,
            "open": close.copy(),
            "high": (close * 1.01).astype(np.float32),
            "low": (close * 0.99).astype(np.float32),
            "close": close,
            "volume": vol,
            "amount": amt,
            "returns": np.zeros((3, n_s), dtype=np.float32),
            "traded": np.ones((3, n_s), dtype=np.bool_),
            "turnover_rate": np.full((3, n_s), 0.02, dtype=np.float32),
            "days_since_ipo": np.full((3, n_s), 500.0, dtype=np.float32),
            "val_circ_mv": np.full((3, n_s), 5e9, dtype=np.float32),
        }
        rep_ok = mod.validate_panel_quality(panel_ok, old_t=2)
        self.assertTrue(rep_ok["passed"], rep_ok["errors"])
        self.assertAlmostEqual(rep_ok["metrics"]["board_median_amt_over_vc"]["star"], 1.0, places=3)

        panel_bad_star = {k: v.copy() for k, v in panel_ok.items()}
        panel_bad_star["volume"][2, n_main:] *= 100.0
        rep_bad = mod.validate_panel_quality(panel_bad_star, old_t=2)
        self.assertFalse(rep_bad["passed"])
        self.assertTrue(any("Board 'star'" in err for err in rep_bad["errors"]), rep_bad["errors"])

        # 3. BSE margin unit conversion MUST stay accurate even when daily margin_buy < 2000 Wan Yuan
        self.assertAlmostEqual(mod._bse_to_1e8_rmb(400.0), 0.04, places=6)
        self.assertAlmostEqual(mod._bse_to_1e8_rmb(1500.0), 0.15, places=6)
        self.assertAlmostEqual(mod._bse_to_1e8_rmb(77125.15), 7.712515, places=6)
        self.assertAlmostEqual(mod._bse_to_1e8_rmb(7.4e9), 74.0, places=6)

        # 4. Macro ETF updater MUST self-heal an early-crawl zero-premium fallback row once official NAV publishes
        with tempfile.TemporaryDirectory() as td:
            etf_dir = Path(td)
            d_idx = pd.to_datetime(["2026-11-30", "2026-12-01"], utc=True)
            stale_df = pd.DataFrame(
                {
                    "净值日期": ["2026-11-30", "2026-12-01"],
                    "单位净值": [136.00, 136.50],
                    "累计净值": [136.00, 136.50],
                    "日增长率": [0.10, 0.3676],
                    "unit_nav": [136.00, 136.50],  # 12-01 polluted with mkt_close
                    "acc_nav": [136.00, 136.50],
                    "daily_ret_pct": [0.10, 0.3676],
                    "tr_ret": [0.0010, 0.003676],
                    "tr_nav": [1.5000, 1.5000 * 1.003676],
                    "mkt_open": [135.95, 136.20],
                    "mkt_close": [136.05, 136.50],
                    "mkt_volume": [1e6, 1e6],
                    "premium_pct": [136.05 / 136.00 - 1.0, 0.0],
                },
                index=d_idx,
            )
            stale_df.index.name = "datetime"
            stale_df.to_parquet(etf_dir / "511260.SH.parquet", engine="pyarrow")

            px_mock = pd.DataFrame(
                {
                    "dt": ["2026-11-30", "2026-12-01"],
                    "mkt_open": [135.95, 136.20],
                    "mkt_close": [136.05, 136.50],
                    "mkt_volume": [1e6, 1e6],
                }
            )
            nav_mock = pd.DataFrame(
                {
                    "净值日期": ["2026-11-30", "2026-12-01"],
                    "单位净值": [136.00, 136.261],
                    "日增长率": [0.10, 0.19],
                }
            )
            acc_mock = pd.DataFrame(
                {
                    "净值日期": ["2026-11-30", "2026-12-01"],
                    "累计净值": [136.00, 136.261],
                }
            )

            def _fake_fund_info(symbol: str, indicator: str) -> pd.DataFrame:
                return nav_mock if indicator == "单位净值走势" else acc_mock

            with patch.object(mod, "DOMESTIC_MACRO_ETFS", {"511260.SH": "10Y_Treasury"}), patch.object(
                mod, "_fetch_macro_etf_price_history", return_value=px_mock
            ), patch.object(mod.ak, "fund_open_fund_info_em", side_effect=_fake_fund_info):
                mod.update_macro_etf_parquets(etf_dir, pd.Timestamp("2026-12-01", tz="UTC"))

            healed = pd.read_parquet(etf_dir / "511260.SH.parquet")
            self.assertAlmostEqual(float(healed["unit_nav"].iloc[-1]), 136.261, places=4)
            self.assertAlmostEqual(float(healed["tr_ret"].iloc[-1]), 0.0019, places=6)
            self.assertAlmostEqual(float(healed["tr_nav"].iloc[-1]), 1.5000 * 1.0019, places=6)
            self.assertAlmostEqual(float(healed["premium_pct"].iloc[-1]), 136.50 / 136.261 - 1.0, places=6)

    def test_gmtrade_daily_ledger_and_chinese_feishu_card(self) -> None:
        import importlib.util
        import json
        import tempfile
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location(
            "gmtrade_daily_ledger_test",
            root / "scripts" / "equities" / "gmtrade_daily_ledger.py",
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(mod)

        # Verify all 3 shared-dataset Kaggle notebooks are valid JSON and preserve the 3 ledger CSVs
        nb_ledger = json.loads((root / "notebooks" / "kaggle_after_close_ledger.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(len(nb_ledger["cells"]), 4)
        for nb_name in (
            "kaggle_after_close_ledger.ipynb",
            "kaggle_daily_full_pipeline.ipynb",
            "kaggle_annual_maintenance.ipynb",
        ):
            txt = (root / "notebooks" / nb_name).read_text(encoding="utf-8")
            for csv_name in (
                "gmtrade_daily_equity.csv",
                "gmtrade_daily_positions.csv",
                "gmtrade_daily_trades.csv",
            ):
                self.assertIn(csv_name, txt)

        # Verify standalone paper-trading reset notebook is valid JSON, compiles cleanly, and guards market archives
        nb_reset_path = root / "notebooks" / "kaggle_reset_paper_trading.ipynb"
        nb_reset = json.loads(nb_reset_path.read_text(encoding="utf-8"))
        self.assertEqual(len(nb_reset["cells"]), 3)
        reset_code_cells = [c for c in nb_reset["cells"] if c.get("cell_type") == "code"]
        self.assertEqual(len(reset_code_cells), 2)
        for idx_c, cell in enumerate(reset_code_cells):
            compile("".join(cell["source"]), f"kaggle_reset_paper_trading_cell_{idx_c + 1}.py", "exec")
        reset_txt = nb_reset_path.read_text(encoding="utf-8")
        for expected_tok in (
            "CONFIRM_RESET = False",
            "research_panel_2018_2026.npz",
            "hetero_pit_factors_2018_2026.npz",
            "hetero_pit_extra_2018_2026.npz",
            "511260.SH.parquet",
            "gmtrade_hold_days.json",
            "gmtrade_daily_equity.csv",
            "gmtrade_daily_positions.csv",
            "gmtrade_daily_trades.csv",
        ):
            self.assertIn(expected_tok, reset_txt)

        with tempfile.TemporaryDirectory() as td:
            ldir = Path(td)
            pos_d1 = {
                "511260.SH": {
                    "volume": 3600.0,
                    "sellable": 3600.0,
                    "price": 136.5,
                    "vwap": 136.0,
                    "market_value": 491_400.0,
                    "fpnl": 1800.0,
                }
            }
            trades_d1 = [
                {
                    "trade_time": "09:30:05",
                    "order_id": "O1",
                    "exec_id": "E1",
                    "symbol": "511260.SH",
                    "side": "BUY",
                    "volume": 2000,
                    "price": 136.0,
                    "amount": 272_000.0,
                    "commission": 68.0,
                    "status": "FILLED",
                },
                {
                    "trade_time": "09:30:05",
                    "order_id": "O1",
                    "exec_id": "E2",
                    "symbol": "511260.SH",
                    "side": "BUY",
                    "volume": 1600,
                    "price": 136.0,
                    "amount": 217_600.0,
                    "commission": 54.4,
                    "status": "FILLED",
                },
            ]
            names = {"511260.SH": "十年国债ETF国泰"}

            # Day 1: gain +2,000 (+0.20%)
            s1, eq1, p1, t1 = mod.update_daily_ledgers(
                ldir,
                "2026-12-02",
                {"nav": 1_002_000.0, "available": 510_600.0, "fpnl": 1800.0, "cum_commission": 122.4},
                pos_d1,
                trades_d1,
                symbol_names=names,
                hold_days_map={"511260.SH": 1},
                initial_capital=1_000_000.0,
            )
            self.assertAlmostEqual(s1["daily_pnl"], 2000.0, places=2)
            self.assertAlmostEqual(s1["peak_nav"], 1_002_000.0, places=2)
            self.assertAlmostEqual(s1["drawdown"], 0.0, places=6)
            # Raw CSV keeps both partial fills, while Feishu card merges them into one 3,600-share line
            self.assertEqual(len(t1), 2)
            card1 = mod.build_chinese_after_close_card(s1, p1, t1)
            self.assertEqual(card1["card"]["header"]["template"], "red")
            card1_txt = json.dumps(card1, ensure_ascii=False)
            self.assertIn("511260.SH", card1_txt)
            self.assertIn("十年国债ETF国泰", card1_txt)
            self.assertIn("买入 1 只 / 卖出 0 只", card1_txt)
            self.assertIn("3,600 股", card1_txt)
            self.assertIn("今日盈亏", card1_txt)
            self.assertIn("最高点回撤", card1_txt)

            # Day 2: new peak 1,010,000
            s2, _, _, _ = mod.update_daily_ledgers(
                ldir,
                "2026-12-03",
                {"nav": 1_010_000.0, "available": 510_600.0, "fpnl": 9800.0, "cum_commission": 122.4},
                pos_d1,
                [],
                symbol_names=names,
                hold_days_map={"511260.SH": 2},
                initial_capital=1_000_000.0,
            )
            self.assertAlmostEqual(s2["daily_pnl"], 8000.0, places=2)
            self.assertAlmostEqual(s2["peak_nav"], 1_010_000.0, places=2)
            self.assertAlmostEqual(s2["daily_commission"], 0.0, places=2)

            # Day 3: drawdown to 999,900 (-1.00% from 1,010,000 peak), then re-run same day idempotently
            for _ in range(2):
                s3, eq3, p3, t3 = mod.update_daily_ledgers(
                    ldir,
                    "2026-12-04",
                    {"nav": 999_900.0, "available": 510_600.0, "fpnl": -300.0, "cum_commission": 150.0},
                    pos_d1,
                    [],
                    symbol_names=names,
                    hold_days_map={"511260.SH": 3},
                    initial_capital=1_000_000.0,
                )
            self.assertEqual(len(eq3), 3)
            self.assertAlmostEqual(s3["daily_pnl"], -10_100.0, places=2)
            self.assertAlmostEqual(s3["daily_ret"], -0.01, places=6)
            self.assertAlmostEqual(s3["peak_nav"], 1_010_000.0, places=2)
            self.assertAlmostEqual(s3["drawdown"], -0.01, places=6)
            self.assertAlmostEqual(s3["max_drawdown"], -0.01, places=6)
            self.assertAlmostEqual(s3["daily_commission"], 27.6, places=2)
            # Positions CSV must have 3 rows total (1 per day, no duplicate on Day 3 rerun)
            all_pos = pd.read_csv(ldir / mod.POSITIONS_LEDGER_FILENAME)
            self.assertEqual(len(all_pos), 3)
            card3 = mod.build_chinese_after_close_card(s3, p3, t3)
            self.assertEqual(card3["card"]["header"]["template"], "green")
            self.assertIn("今日无买卖成交", json.dumps(card3, ensure_ascii=False))

            # Auto-pruning stale future-dated rows (e.g. accidental post-midnight 2026-12-04 run)
            s_pruned, eq_pruned, _, _ = mod.update_daily_ledgers(
                ldir,
                "2026-12-03",
                {"nav": 1_010_000.0, "available": 510_600.0, "fpnl": 9800.0, "cum_commission": 122.4},
                pos_d1,
                [],
                symbol_names=names,
                hold_days_map={"511260.SH": 2},
                initial_capital=1_000_000.0,
                prune_future_dates=True,
            )
            self.assertEqual(list(eq_pruned["date"]), ["2026-12-02", "2026-12-03"])
            self.assertEqual(s_pruned["total_days_recorded"], 2)
            self.assertEqual(
                sorted(pd.read_csv(ldir / mod.POSITIONS_LEDGER_FILENAME)["date"].astype(str).unique().tolist()),
                ["2026-12-02", "2026-12-03"],
            )
            self.assertEqual(
                sorted(pd.read_csv(ldir / mod.TRADES_LEDGER_FILENAME)["date"].astype(str).unique().tolist()),
                ["2026-12-02"],
            )

        # Verify BJT session date attribution boundaries (15:00 -> next day 09:14 = previous session; weekend -> Friday)
        from datetime import datetime as _dt

        bjt = mod.BJT
        self.assertEqual(mod.resolve_ledger_date_bjt(_dt(2026, 12, 3, 15, 5, tzinfo=bjt)), ("2026-12-03", False))
        self.assertEqual(mod.resolve_ledger_date_bjt(_dt(2026, 12, 3, 23, 54, tzinfo=bjt)), ("2026-12-03", False))
        self.assertEqual(mod.resolve_ledger_date_bjt(_dt(2026, 12, 4, 0, 7, tzinfo=bjt)), ("2026-12-03", False))
        self.assertEqual(mod.resolve_ledger_date_bjt(_dt(2026, 12, 4, 9, 14, tzinfo=bjt)), ("2026-12-03", False))
        self.assertEqual(mod.resolve_ledger_date_bjt(_dt(2026, 12, 4, 9, 30, tzinfo=bjt)), ("2026-12-04", True))
        self.assertEqual(mod.resolve_ledger_date_bjt(_dt(2026, 12, 5, 16, 0, tzinfo=bjt)), ("2026-12-04", False))
        self.assertEqual(mod.resolve_ledger_date_bjt(_dt(2026, 12, 7, 8, 30, tzinfo=bjt)), ("2026-12-04", False))

    def test_upgraded_production_defaults_and_top20_live_safeguards(self) -> None:
        import importlib.util
        import json
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]

        # 1. Verify upgraded SmallCapMLConfig champion defaults and validation
        cfg = SmallCapMLConfig()
        self.assertEqual(cfg.top_k, 20)
        self.assertEqual(cfg.sell_buffer_k, 120)
        self.assertEqual(cfg.min_hold_days, 10)
        self.assertAlmostEqual(cfg.max_ind_weight, 0.25)
        self.assertEqual(cfg.bear_exit_confirm_days, 2)
        self.assertAlmostEqual(cfg.bear_exit_ma20_mult, 1.010)
        self.assertAlmostEqual(cfg.bear_exit_breadth_min, 0.50)
        self.assertEqual(cfg.shield_pool, "domestic_plus_energy")
        self.assertEqual(cfg.shield_rebal_weeks, 1)
        self.assertAlmostEqual(cfg.rebalance_buffer, 0.020)
        self.assertAlmostEqual(cfg.liquidity_frozen_scale, 0.0)
        self.assertEqual(cfg.liquidity_frozen_confirm_days, 2)
        self.assertEqual((cfg.lgbm_max_depth, cfg.lgbm_num_leaves, cfg.lgbm_min_data_in_leaf, cfg.lgbm_n_rounds), (3, 8, 300, 90))
        self.assertAlmostEqual(cfg.lgbm_lambda_l2, 250.0)
        self.assertEqual((cfg.et_max_depth, cfg.et_num_leaves, cfg.et_min_data_in_leaf, cfg.et_n_rounds), (3, 10, 350, 110))
        self.assertAlmostEqual(cfg.et_lambda_l2, 300.0)
        with self.assertRaises(ValueError):
            SmallCapMLConfig(bear_exit_confirm_days=0)
        with self.assertRaises(ValueError):
            SmallCapMLConfig(shield_rebal_weeks=0)
        with self.assertRaises(ValueError):
            SmallCapMLConfig(liquidity_frozen_confirm_days=0)

        # 1b. 2-day frozen liquidity confirmation rejects 1-day dips and preserves margin_lag1 shift
        from myquant.equities import compute_liquidity_regime_signals

        n_m = 90
        rng_m = np.random.default_rng(7)
        m_bal = np.full(n_m, 1.5e12, dtype=np.float64)
        m_buy = m_bal * (0.08 + rng_m.normal(0.0, 0.002, size=n_m))
        m_buy[70] = m_bal[70] * 0.04  # 1-day dip -> must be filtered out when confirm_days=2
        m_buy[78:80] = m_bal[78:80] * 0.04  # 2-day freeze -> triggers on day 79 only
        _, fr_open = compute_liquidity_regime_signals(
            n_m, mode="margin_open", margin_balance=m_bal, margin_buy=m_buy, z_window=60, min_periods=20, frozen_confirm_days=2
        )
        _, fr_lag1 = compute_liquidity_regime_signals(
            n_m, mode="margin_lag1", margin_balance=m_bal, margin_buy=m_buy, z_window=60, min_periods=20, frozen_confirm_days=2
        )
        self.assertFalse(bool(fr_open[70]))
        self.assertFalse(bool(fr_open[78]))
        self.assertTrue(bool(fr_open[79]))
        np.testing.assert_array_equal(fr_lag1[1:], fr_open[:-1])

        # 2. Production build_bear_regime_mask must reject 1-day MA20 dead-cat bounce and exit on day 2
        n = 15
        sc_ma60 = np.full(n, 1.0)
        mkt_ma60 = np.full(n, 1.0)
        sc_ma20 = np.full(n, 0.92)
        sc_nav = np.full(n, 0.88)
        mkt_nav = np.full(n, 0.90)
        breadth = np.full(n, 0.30)
        ret5 = np.full(n, -0.02)
        ld_rat = np.zeros(n)
        sc_nav[7] = 0.94
        breadth[7] = 0.55
        sc_nav[11:13] = 0.94
        breadth[11:13] = 0.55

        bear = build_bear_regime_mask(sc_nav, sc_ma20, sc_ma60, mkt_nav, mkt_ma60, breadth, ret5, ld_rat)
        self.assertTrue(bool(bear[3]))
        self.assertTrue(bool(bear[7]))
        self.assertTrue(bool(bear[11]))
        self.assertFalse(bool(bear[12]))

        # 3. gmtrade_executor must open fresh 2.5% Top-20 half-size positions AND trim 5.0% -> 2.5%
        spec_gm = importlib.util.spec_from_file_location(
            "gmtrade_executor_top20", root / "scripts" / "equities" / "gmtrade_executor.py"
        )
        gm = importlib.util.module_from_spec(spec_gm)
        assert spec_gm is not None and spec_gm.loader is not None
        spec_gm.loader.exec_module(gm)

        syms_20 = [f"0000{i:02d}.SZ" for i in range(1, 21)]
        target_half = {s: 0.025 for s in syms_20}
        target_half["511260.SH"] = 0.50
        quotes_20 = {
            s: {"name": f"标的{i}", "last": 10.0, "prev_close": 10.0, "bid1": 9.99, "ask1": 10.0, "high_limit": 11.0, "low_limit": 9.0}
            for i, s in enumerate(syms_20)
        }
        quotes_20["511260.SH"] = {"name": "十年国债ETF", "last": 100.0, "prev_close": 100.0, "bid1": 99.99, "ask1": 100.0, "high_limit": 110.0, "low_limit": 90.0}

        # Case A: Cash -> 20 half-size stocks (2.5% each) + 50% ETF
        sells_a, buys_a, _ = gm.plan_rebalance_orders(
            target_half, {}, nav=1_000_000.0, available_cash=1_000_000.0, live_quotes=quotes_20
        )
        self.assertEqual(len(sells_a), 0)
        self.assertEqual(len(buys_a), 21)

        # Case B: Full 20 stocks (5.0% each) -> Half 20 stocks (2.5% each) + 50% ETF
        curr_full = {
            s: {"volume": 5000, "sellable": 5000, "price": 10.0, "market_value": 50_000.0} for s in syms_20
        }
        sells_b, buys_b, _ = gm.plan_rebalance_orders(
            target_half, curr_full, nav=1_000_000.0, available_cash=0.0, live_quotes=quotes_20
        )
        self.assertEqual(len(sells_b), 20)
        self.assertEqual([o["symbol"] for o in buys_b], ["511260.SH"])

        # 4. Feishu daily signal card must support FROZEN_LIQ_SHIELD orange header and 22+ rows
        spec_fs = importlib.util.spec_from_file_location(
            "feishu_notifier_top20", root / "scripts" / "equities" / "feishu_notifier.py"
        )
        fs = importlib.util.module_from_spec(spec_fs)
        assert spec_fs is not None and spec_fs.loader is not None
        spec_fs.loader.exec_module(fs)

        rows_22 = [
            {"symbol": s, "asset_class": "equity", "target_weight": 0.025, "est_shares": 2500} for s in syms_20
        ] + [
            {"symbol": "511260.SH", "asset_class": "macro_etf", "target_weight": 0.30, "est_shares": 3000},
            {"symbol": "518880.SH", "asset_class": "macro_etf", "target_weight": 0.20, "est_shares": 2000},
        ]
        card = fs.build_daily_signal_card(
            {"signal_date": "2026-12-05", "regime": "FROZEN_LIQ_SHIELD", "equity_weight_sum": 0.0, "shield_weight_sum": 1.0},
            pd.DataFrame(rows_22),
        )
        self.assertEqual(card["card"]["header"]["template"], "orange")
        card_txt = json.dumps(card, ensure_ascii=False)
        self.assertIn("511260.SH", card_txt)
        self.assertIn("518880.SH", card_txt)

    def test_gmtrade_executor_market_hours_safety_lock(self) -> None:
        import importlib.util
        from datetime import datetime, timedelta, timezone
        from pathlib import Path
        import tempfile

        spec = importlib.util.spec_from_file_location(
            "gmtrade_executor_hours_lock",
            Path(__file__).resolve().parents[1] / "scripts" / "equities" / "gmtrade_executor.py",
        )
        gm = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(gm)

        bjt = timezone(timedelta(hours=8))
        # 2026-12-07 is Monday; 2026-12-12 is Saturday
        allowed_times = [
            datetime(2026, 12, 7, 9, 15, 0, tzinfo=bjt),
            datetime(2026, 12, 7, 9, 30, 5, tzinfo=bjt),
            datetime(2026, 12, 7, 11, 29, 59, tzinfo=bjt),
            datetime(2026, 12, 7, 13, 0, 0, tzinfo=bjt),
            datetime(2026, 12, 7, 14, 56, 59, tzinfo=bjt),
        ]
        blocked_times = [
            datetime(2026, 12, 7, 8, 55, 0, tzinfo=bjt),
            datetime(2026, 12, 7, 9, 14, 59, tzinfo=bjt),
            datetime(2026, 12, 7, 11, 30, 0, tzinfo=bjt),
            datetime(2026, 12, 7, 12, 30, 0, tzinfo=bjt),
            datetime(2026, 12, 7, 14, 57, 0, tzinfo=bjt),
            datetime(2026, 12, 7, 16, 1, 0, tzinfo=bjt),
            datetime(2026, 12, 12, 9, 30, 0, tzinfo=bjt),  # Saturday
            datetime(2026, 12, 13, 10, 0, 0, tzinfo=bjt),  # Sunday
        ]
        for dt in allowed_times:
            ok, _ = gm.is_a_share_order_session(dt)
            self.assertTrue(ok, f"Expected allowed at {dt}")
        for dt in blocked_times:
            ok, _ = gm.is_a_share_order_session(dt)
            self.assertFalse(ok, f"Expected blocked at {dt}")

        connect_calls: list[str] = []

        def _fake_connect(token: str, account_id: str, endpoint: str) -> object:
            connect_calls.append(endpoint)
            raise RuntimeError("SENTINEL_REACHED_CONNECT")

        gm._connect_gmtrade = _fake_connect

        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "latest_target_weights.csv"
            rep_path = Path(td) / "report.json"
            pd.DataFrame([{"symbol": "511090.SH", "target_weight": 0.50}]).to_csv(csv_path, index=False)

            # 1. Monday 16:01 BJT with wait_until="09:30" MUST block without connecting
            rep = gm.execute_target_weights(
                "tok",
                "acc",
                csv_path,
                endpoint="api.myquant.cn:9000",
                wait_until="09:30",
                dry_run=False,
                now_bjt=datetime(2026, 12, 7, 16, 1, 0, tzinfo=bjt),
                report_out=rep_path,
            )
            self.assertTrue(rep.get("blocked_by_market_hours"))
            self.assertEqual(rep["sell_orders"], [])
            self.assertEqual(rep["buy_orders"], [])
            self.assertEqual(connect_calls, [])
            self.assertTrue(rep_path.exists())

            # 2. Saturday 09:20 BJT even with wait_until="09:30" MUST block immediately
            rep_wknd = gm.execute_target_weights(
                "tok",
                "acc",
                csv_path,
                endpoint="api.myquant.cn:9000",
                wait_until="09:30",
                dry_run=False,
                now_bjt=datetime(2026, 12, 12, 9, 20, 0, tzinfo=bjt),
            )
            self.assertTrue(rep_wknd.get("blocked_by_market_hours"))
            self.assertEqual(connect_calls, [])

            # 3. Monday 08:55 BJT without wait_until MUST block immediately
            rep_pre = gm.execute_target_weights(
                "tok",
                "acc",
                csv_path,
                endpoint="api.myquant.cn:9000",
                wait_until="",
                dry_run=False,
                now_bjt=datetime(2026, 12, 7, 8, 55, 0, tzinfo=bjt),
            )
            self.assertTrue(rep_pre.get("blocked_by_market_hours"))
            self.assertEqual(connect_calls, [])

            # 4. Monday 08:55 BJT WITH wait_until="09:30" passes safety lock (waits to 09:30:05)
            with self.assertRaisesRegex(RuntimeError, "SENTINEL_REACHED_CONNECT"):
                gm.execute_target_weights(
                    "tok",
                    "acc",
                    csv_path,
                    endpoint="api.myquant.cn:9000",
                    wait_until="09:30",
                    dry_run=False,
                    now_bjt=datetime(2026, 12, 7, 8, 55, 0, tzinfo=bjt),
                )
            self.assertEqual(len(connect_calls), 1)

            # 5. dry_run=True still works after hours for safe preview
            with self.assertRaisesRegex(RuntimeError, "SENTINEL_REACHED_CONNECT"):
                gm.execute_target_weights(
                    "tok",
                    "acc",
                    csv_path,
                    endpoint="api.myquant.cn:9000",
                    dry_run=True,
                    now_bjt=datetime(2026, 12, 7, 16, 1, 0, tzinfo=bjt),
                )
            self.assertEqual(len(connect_calls), 2)

    def test_gmtrade_export_state_weekend_hold_days_and_empty_account(self) -> None:
        import importlib.util
        from datetime import datetime, timedelta, timezone
        from pathlib import Path
        import tempfile

        spec = importlib.util.spec_from_file_location(
            "gmtrade_executor_export_state",
            Path(__file__).resolve().parents[1] / "scripts" / "equities" / "gmtrade_executor.py",
        )
        gm = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(gm)

        bjt = timezone(timedelta(hours=8))
        # 2026-12-11 is Friday, 12-12 Saturday, 12-13 Sunday, 12-14 Monday
        self.assertEqual(gm.resolve_hold_days_date_bjt(datetime(2026, 12, 11, 16, 0, tzinfo=bjt)), "2026-12-11")
        self.assertEqual(gm.resolve_hold_days_date_bjt(datetime(2026, 12, 12, 10, 0, tzinfo=bjt)), "2026-12-11")
        self.assertEqual(gm.resolve_hold_days_date_bjt(datetime(2026, 12, 13, 21, 0, tzinfo=bjt)), "2026-12-11")
        self.assertEqual(gm.resolve_hold_days_date_bjt(datetime(2026, 12, 14, 8, 50, tzinfo=bjt)), "2026-12-14")

        mock_state: dict[str, object] = {
            "cash": {"nav": 1_000_000.0, "available": 1_000_000.0, "pnl": 0.0},
            "positions": {},
        }
        gm._connect_gmtrade = lambda token, account_id, endpoint: object()
        gm._snapshot_gmtrade_account = lambda gmt, account_id: (mock_state["cash"], mock_state["positions"])

        with tempfile.TemporaryDirectory() as td:
            csv_out = Path(td) / "current_account_state.csv"
            hd_path = Path(td) / "gmtrade_hold_days.json"

            # 1. Empty account with no prior tracker: must NOT create gmtrade_hold_days.json
            gm.export_account_state(
                "tok",
                "acc",
                endpoint="api.myquant.cn:9000",
                state_csv_out=csv_out,
                hold_days_path=hd_path,
                now_bjt=datetime(2026, 12, 11, 16, 0, tzinfo=bjt),
            )
            self.assertTrue(csv_out.exists())
            self.assertFalse(hd_path.exists())

            # 2. Hold position on Friday -> hold_days=1; Sat & Sun runs must NOT increment it
            mock_state["positions"] = {
                "511260.SH": {"volume": 3600.0, "sellable": 3600.0, "price": 137.0, "market_value": 493_200.0},
            }
            res_fri = gm.export_account_state(
                "tok",
                "acc",
                endpoint="api.myquant.cn:9000",
                state_csv_out=csv_out,
                hold_days_path=hd_path,
                now_bjt=datetime(2026, 12, 11, 16, 0, tzinfo=bjt),
            )
            self.assertEqual(res_fri["hold_days"]["511260.SH"], 1)
            self.assertTrue(hd_path.exists())

            res_sat = gm.export_account_state(
                "tok",
                "acc",
                endpoint="api.myquant.cn:9000",
                state_csv_out=csv_out,
                hold_days_path=hd_path,
                now_bjt=datetime(2026, 12, 12, 11, 0, tzinfo=bjt),
            )
            res_sun = gm.export_account_state(
                "tok",
                "acc",
                endpoint="api.myquant.cn:9000",
                state_csv_out=csv_out,
                hold_days_path=hd_path,
                now_bjt=datetime(2026, 12, 13, 20, 0, tzinfo=bjt),
            )
            self.assertEqual(res_sat["hold_days"]["511260.SH"], 1)
            self.assertEqual(res_sun["hold_days"]["511260.SH"], 1)

            # 3. Next weekday morning (Monday 08:50 BJT) increments hold_days cleanly to 2
            res_mon = gm.export_account_state(
                "tok",
                "acc",
                endpoint="api.myquant.cn:9000",
                state_csv_out=csv_out,
                hold_days_path=hd_path,
                now_bjt=datetime(2026, 12, 14, 8, 50, tzinfo=bjt),
            )
            self.assertEqual(res_mon["hold_days"]["511260.SH"], 2)

    def test_goldminer_daily_weight_export_and_replay_logic(self) -> None:
        import importlib.util
        import json
        from pathlib import Path
        import tempfile

        from myquant.equities import canonical_to_goldminer_symbol, export_daily_target_weights

        self.assertEqual(canonical_to_goldminer_symbol("600519.SH"), "SHSE.600519")
        self.assertEqual(canonical_to_goldminer_symbol("000001.SZ"), "SZSE.000001")
        self.assertEqual(canonical_to_goldminer_symbol("SHSE.511260"), "SHSE.511260")
        self.assertEqual(canonical_to_goldminer_symbol("830799.BJ"), "")

        dates = pd.DatetimeIndex(["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"], tz="UTC")
        symbols = ["600519.SH", "000001.SZ"]
        eq_w = np.array(
            [
                [0.50, 0.50],  # Day 0: 100% equity
                [0.40, 0.00],  # Day 1: 40% equity + 60% shield
                [0.00, 0.00],  # Day 2: 0% equity + 0% shield -> explicit CASH liquidation row
                [0.50, 0.50],  # Day 3: last day omitted (no t+1 execute_date in history)
            ],
            dtype=np.float64,
        )
        sh_w = pd.DataFrame(
            [
                [0.50, 0.50],
                [0.50, 0.50],
                [0.00, 0.00],
                [0.50, 0.50],
            ],
            index=dates,
            columns=["511260.SH", "511090.SH"],
        )

        root = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location(
            "goldminer_replay_test",
            root / "scripts" / "equities" / "goldminer_weight_replay_strategy.py",
        )
        replay = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(replay)

        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "smallcap_ml_goldminer_weights.csv"
            df = export_daily_target_weights(dates, symbols, eq_w, sh_w, output_path=csv_path)
            self.assertTrue(csv_path.exists())
            self.assertTrue((df["signal_date"] < df["execute_date"]).all())
            self.assertEqual(sorted(df["signal_date"].unique().tolist()), ["2026-12-01", "2026-12-02", "2026-12-03"])
            self.assertEqual(sorted(df["execute_date"].unique().tolist()), ["2026-12-02", "2026-12-03", "2026-12-04"])

            # Day 1 combined weights must sum to 1.0 (0.40 equity + 0.30 + 0.30 ETFs)
            d1 = df[df["signal_date"] == "2026-12-02"]
            self.assertAlmostEqual(float(d1["target_weight"].sum()), 1.0, places=5)
            self.assertEqual(set(d1["gm_symbol"]), {"SHSE.600519", "SHSE.511260", "SHSE.511090"})

            # Replay loader (default DATE_COLUMN="execute_date") preserves empty dict on CASH day
            sched = replay.load_weight_schedule(csv_path)
            self.assertEqual(sched["2026-12-04"], {})
            self.assertAlmostEqual(sched["2026-12-03"]["SHSE.511260"], 0.30, places=5)

            # Sells: exit SZSE.000001, skip suspended SHSE.600000 and limit-down SHSE.600001
            sells = replay.plan_replay_sells(
                target_weights={"SHSE.600519": 0.50, "SHSE.511260": 0.50},
                current_volumes={"SZSE.000001": 4000, "SHSE.600519": 4900, "SHSE.600000": 1000, "SHSE.600001": 1000},
                open_prices={"SZSE.000001": 10.0, "SHSE.600519": 10.0, "SHSE.600000": 10.0, "SHSE.600001": 9.0},
                nav=100_000.0,
                suspended_symbols={"SHSE.600000"},
                lower_limits={"SHSE.600001": 9.0},
                drift_buffer=0.020,
            )
            self.assertEqual(sells, [("SZSE.000001", 4000, 10.0)])

            # Buys: strictly bounded by available_cash in 100-share lots, skips limit-up SHSE.600002
            buys = replay.plan_replay_buys(
                target_weights={"SHSE.511260": 0.50, "SHSE.600002": 0.50},
                current_volumes={},
                open_prices={"SHSE.511260": 100.0, "SHSE.600002": 11.0},
                nav=100_000.0,
                available_cash=40_000.0,
                upper_limits={"SHSE.600002": 11.0},
                drift_buffer=0.020,
                cash_reserve_pct=0.003,
                cost_buffer=0.0018,
            )
            self.assertEqual(len(buys), 1)
            self.assertEqual(buys[0][0], "SHSE.511260")
            self.assertEqual(buys[0][1] % 100, 0)
            self.assertLessEqual(buys[0][1] * buys[0][2], 40_000.0)

            # Full liquidation on CASH day sells all non-suspended holdings
            sells_cash = replay.plan_replay_sells(
                target_weights=sched["2026-12-04"],
                current_volumes={"SHSE.600519": 5000, "SHSE.511260": 500},
                open_prices={"SHSE.600519": 10.0, "SHSE.511260": 100.0},
                nav=100_000.0,
            )
            self.assertEqual(sells_cash, [("SHSE.511260", 500, 100.0), ("SHSE.600519", 5000, 10.0)])
            self.assertFalse(
                replay._needs_rebalance_check(
                    {"SHSE.600519": 0.50, "SHSE.511260": 0.50},
                    {"SHSE.600519": 0.505, "SHSE.511260": 0.495},
                    drift_buffer=0.020,
                )
            )

        # Validate notebook JSON integrity
        nb_path = root / "notebooks" / "kaggle_goldminer_backtest_export.ipynb"
        nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(nb_data.get("cells", [])), 3)


class TestRightTailExtraTreesProductionUpgrade(unittest.TestCase):
    def test_default_config_matches_round6_4seed_champion_and_legacy_factory(self) -> None:
        cfg = SmallCapMLConfig()
        self.assertEqual(cfg.model_architecture, "right_tail_extratrees")
        self.assertEqual(cfg.target_mode, "industry_residual")
        self.assertEqual(cfg.horizons, (10, 20, 40))
        self.assertEqual(cfg.horizon_weights, (0.25, 0.45, 0.30))
        self.assertAlmostEqual(cfg.target_clip_low, -0.25)
        self.assertAlmostEqual(cfg.target_clip_high, 0.60)
        self.assertFalse(cfg.use_vol_scaled_target)
        self.assertAlmostEqual(cfg.asym_bot_weight, 0.35)
        self.assertEqual(cfg.n_seeds, 4)

        leg = SmallCapMLConfig.legacy_lowvol_baseline()
        self.assertEqual(leg.model_architecture, "legacy_lowvol_three_tree")
        self.assertEqual(leg.target_mode, "beta_ind_residual")
        self.assertEqual(leg.horizons, (5, 10, 20))
        self.assertEqual(leg.horizon_weights, (0.30, 0.45, 0.25))
        self.assertTrue(leg.use_vol_scaled_target)
        self.assertAlmostEqual(leg.asym_bot_weight, 0.50)
        self.assertEqual(leg.n_seeds, 2)

    def test_right_tail_extratrees_matches_round6_flexible_trainer_bit_for_bit_and_is_causal(self) -> None:
        from myquant.equities.models import run_walkforward_right_tail_extratrees, train_smallcap_ml_ensemble
        from myquant.equities.upside_model_research import FlexibleObjectiveConfig, run_walkforward_flexible_horizons

        rng = np.random.default_rng(77)
        n_t, n_s, n_f = 220, 80, 6
        dates = pd.date_range("2022-01-03", periods=n_t, freq="B", tz="UTC")
        X = rng.normal(0.0, 1.0, size=(n_t, n_s, n_f)).astype(np.float32)
        mask = np.ones((n_t, n_s), dtype=bool)
        vol20 = np.full((n_t, n_s), 0.025, dtype=np.float64)
        tgts = {h: rng.normal(0.0, 0.09, size=(n_t, n_s)) for h in (10, 20)}
        cfg = SmallCapMLConfig(
            horizons=(10, 20),
            horizon_weights=(0.45, 0.55),
            train_window=160,
            n_seeds=2,
            num_threads=2,
            et_n_rounds=12,
            et_min_data_in_leaf=20,
        )

        # Bit-for-bit parity against Round-6 validated run_walkforward_flexible_horizons
        p_reg_prod, p_cls_prod = run_walkforward_right_tail_extratrees(
            X, mask, mask, tgts, vol20, dates,
            train_window=cfg.train_window, n_seeds=2, num_threads=2,
            n_rounds=cfg.et_n_rounds, min_data_in_leaf=cfg.et_min_data_in_leaf,
            min_train_end=100, min_daily_obs=30, min_groups=5, verbose=False,
        )
        p_reg_ref, p_cls_ref = run_walkforward_flexible_horizons(
            X, mask, mask, tgts, vol20, dates, cfg,
            FlexibleObjectiveConfig(
                use_vol_scaling=False, clip_low=-0.25, clip_high=0.60, use_huber_blend=False,
                w_bot=0.35, extra_trees=True, train_classifier=True, n_seeds=2, tag="ref",
            ),
            min_train_end=100, min_daily_obs=30, min_groups=5, seed_offset=907, verbose=False,
        )
        for k in p_reg_prod:
            np.testing.assert_allclose(p_reg_prod[k], p_reg_ref[k], equal_nan=True, atol=1e-10)
        for k in p_cls_prod:
            np.testing.assert_allclose(p_cls_prod[k], p_cls_ref[k], equal_nan=True, atol=1e-10)

        # Strict causality: perturbing targets after cut=160 must leave predictions before cut untouched
        cut = 160
        tgts_p = {h: v.copy() for h, v in tgts.items()}
        for h in tgts_p:
            tgts_p[h][cut:] = 0.55
        p_reg_p, p_cls_p = run_walkforward_right_tail_extratrees(
            X, mask, mask, tgts_p, vol20, dates,
            train_window=cfg.train_window, n_seeds=2, num_threads=2,
            n_rounds=cfg.et_n_rounds, min_data_in_leaf=cfg.et_min_data_in_leaf,
            min_train_end=100, min_daily_obs=30, min_groups=5, verbose=False,
        )
        for k in p_reg_prod:
            np.testing.assert_allclose(p_reg_prod[k][:cut], p_reg_p[k][:cut], equal_nan=True, atol=1e-10)
        for k in p_cls_prod:
            np.testing.assert_allclose(p_cls_prod[k][:cut], p_cls_p[k][:cut], equal_nan=True, atol=1e-10)

        # Both production and legacy architectures execute cleanly via train_smallcap_ml_ensemble
        ens_new = train_smallcap_ml_ensemble(X, mask, tgts, vol20, dates, cfg, verbose=False)
        self.assertEqual(
            set(ens_new.keys()),
            {"extratrees_regression", "extratrees_asymmetric_classifier", "probit_ensemble"},
        )
        cfg_leg = SmallCapMLConfig.legacy_lowvol_baseline(
            horizons=(10, 20), horizon_weights=(0.45, 0.55), train_window=160, n_seeds=1, num_threads=2,
            lgbm_n_rounds=10, et_n_rounds=10, lgbm_min_data_in_leaf=20, et_min_data_in_leaf=20,
        )
        ens_leg = train_smallcap_ml_ensemble(X, mask, tgts, vol20, dates, cfg_leg, verbose=False)
        self.assertEqual(
            set(ens_leg.keys()),
            {"lgbm_regression", "extratrees_regression", "extratrees_asymmetric_classifier", "probit_ensemble"},
        )

    def test_goldminer_exporter_defaults_to_4_seeds_and_registers_legacy(self) -> None:
        import importlib.util
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        exp_path = root / "scripts" / "equities" / "export_goldminer_backtest.py"
        spec = importlib.util.spec_from_file_location("export_goldminer_backtest_mod", exp_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        args = mod.parse_args([])
        self.assertEqual(args.strategy, "smallcap_ml")
        self.assertEqual(args.n_seeds, 4)
        self.assertIn("smallcap_ml", mod.STRATEGY_REGISTRY)
        self.assertIn("smallcap_ml_legacy", mod.STRATEGY_REGISTRY)


class TestOfficialValuationAndTencentIndexUpgrade(unittest.TestCase):
    """Verify official EastMoney daily valuation parity, self-healing, and Tencent-primary index fetching."""

    @staticmethod
    def _load_updater_module() -> Any:
        import importlib.util
        from pathlib import Path

        path = Path(__file__).resolve().parents[1] / "scripts" / "equities" / "update_a_share_panel.py"
        spec = importlib.util.spec_from_file_location("update_a_share_panel_official_val", path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_parse_eastmoney_valuation_rows_exact_unit_parity(self) -> None:
        mod = self._load_updater_module()
        code_to_sym = {"600519": "600519.SH", "000001": "000001.SZ"}
        rows = [
            {
                "SECURITY_CODE": "600519",
                "TOTAL_MARKET_CAP": 1.85e12,
                "NOTLIMITED_MARKETCAP_A": 1.85e12,
                "FREE_SHARES_A": 1.256e9,
                "PE_TTM": 21.45,
                "PB_MRQ": 7.82,
                "PS_TTM": 10.61,
                "PCF_OCF_TTM": 19.33,
                "PEG_CAR": 1.42,
            },
            {
                "SECURITY_CODE": "000001",
                "TOTAL_MARKET_CAP": 2.1e11,
                "NOTLIMITED_MARKETCAP_A": 2.0e11,
                "FREE_SHARES_A": -5.0,  # invalid non-positive -> NaN
                "PE_TTM": -12.5,       # negative PE is valid
                "PB_MRQ": 0.52,
                "PS_TTM": 1.45,
                "PCF_OCF_TTM": None,
                "PEG_CAR": -0.8,
            },
        ]
        parsed = mod.parse_eastmoney_valuation_rows(rows, code_to_sym)
        self.assertEqual(set(parsed.keys()), {"600519.SH", "000001.SZ"})
        self.assertAlmostEqual(parsed["600519.SH"]["val_total_mv"], 1.85e12, places=1)
        self.assertAlmostEqual(parsed["600519.SH"]["outstanding_share"], 1.256e9, places=1)
        self.assertAlmostEqual(parsed["600519.SH"]["val_pe_ttm"], 21.45, places=4)
        self.assertAlmostEqual(parsed["600519.SH"]["val_ps"], 10.61, places=4)
        self.assertAlmostEqual(parsed["600519.SH"]["val_peg"], 1.42, places=4)
        self.assertTrue(np.isnan(parsed["000001.SZ"]["outstanding_share"]))
        self.assertAlmostEqual(parsed["000001.SZ"]["val_pe_ttm"], -12.5, places=4)
        self.assertTrue(np.isnan(parsed["000001.SZ"]["val_pcf"]))

    def test_detect_and_heal_recent_valuation_tail_is_exact_and_idempotent(self) -> None:
        mod = self._load_updater_module()
        rng = np.random.default_rng(123)
        n_t, n_s = 10, 120
        dates = pd.date_range("2026-11-20", periods=n_t, freq="B", tz="UTC")
        syms = np.array([f"{i + 1:06d}.SZ" for i in range(n_s)])
        sym_to_idx, code_to_sym = mod._build_symbol_lookup(syms)

        close = 10.0 * np.cumprod(1.0 + rng.normal(0.0, 0.02, size=(n_t, n_s)), axis=0).astype(np.float32)
        panel: dict[str, np.ndarray] = {
            "dates_ns": dates.asi8,
            "symbols": syms,
            "close": close,
            "traded": np.ones((n_t, n_s), dtype=np.bool_),
            "val_total_mv": np.full((n_t, n_s), np.nan, dtype=np.float32),
            "val_circ_mv": np.full((n_t, n_s), np.nan, dtype=np.float32),
            "outstanding_share": np.full((n_t, n_s), 5.0e8, dtype=np.float64),
            "val_pe_ttm": np.full((n_t, n_s), np.nan, dtype=np.float32),
            "val_pb": np.full((n_t, n_s), np.nan, dtype=np.float32),
            "val_ps": np.full((n_t, n_s), np.nan, dtype=np.float32),
            "val_pcf": np.full((n_t, n_s), np.nan, dtype=np.float32),
            "val_peg": np.full((n_t, n_s), np.nan, dtype=np.float32),
        }

        # Populate realistic official days (slight real-world jitter on ~5% of stocks each day)
        base_pe = rng.uniform(12.0, 40.0, size=n_s)
        base_pb = rng.uniform(1.0, 5.0, size=n_s)
        base_ps = rng.uniform(1.0, 8.0, size=n_s)
        base_pcf = rng.uniform(5.0, 25.0, size=n_s)
        base_peg = rng.uniform(0.5, 2.0, size=n_s)
        base_sh = rng.uniform(2.0e8, 8.0e8, size=n_s)

        for t in range(n_t):
            # Realistic official noise on 10% of stocks
            j_chg = rng.choice(n_s, size=12, replace=False)
            base_sh[j_chg] *= rng.uniform(1.005, 1.02, size=12)
            base_pe[j_chg] *= rng.uniform(0.95, 1.05, size=12)
            base_ps[j_chg] *= rng.uniform(0.95, 1.05, size=12)
            base_pcf[j_chg] *= rng.uniform(0.95, 1.05, size=12)
            scale = (close[t] / close[0]).astype(np.float64)
            panel["outstanding_share"][t] = base_sh
            panel["val_circ_mv"][t] = (close[t].astype(np.float64) * base_sh).astype(np.float32)
            panel["val_total_mv"][t] = (panel["val_circ_mv"][t].astype(np.float64) * 1.15).astype(np.float32)
            panel["val_pe_ttm"][t] = (base_pe * scale).astype(np.float32)
            panel["val_pb"][t] = (base_pb * scale).astype(np.float32)
            panel["val_ps"][t] = (base_ps * scale).astype(np.float32)
            panel["val_pcf"][t] = (base_pcf * scale).astype(np.float32)
            panel["val_peg"][t] = (base_peg * scale).astype(np.float32)

        # Clean panel must produce zero false positives
        self.assertEqual(mod.detect_valuation_repair_indices(panel, lookback_days=30, min_stocks=50), [])

        # Corrupt t=6 (full close-ratio scaled), t=7 (Tencent spot only: PE/MV real, PS/PCF scaled), t=8..9 (full scaled)
        truth_snapshot: dict[pd.Timestamp, dict[str, dict[str, float]]] = {}
        for t in range(6, n_t):
            truth_snapshot[dates[t]] = {
                str(syms[j]): {k: float(panel[k][t, j]) for k in mod.OFFICIAL_VALUATION_KEYS}
                for j in range(n_s)
            }
        for t in (6, 8, 9):
            ratio = close[t].astype(np.float64) / close[t - 1].astype(np.float64)
            for k in ("val_total_mv", "val_circ_mv", "val_pe_ttm", "val_pb", "val_ps", "val_pcf", "val_peg"):
                panel[k][t] = (panel[k][t - 1].astype(np.float64) * ratio).astype(np.float32)
        # t=7: Tencent spot PE/MV real, but PS/PCF close-ratio scaled
        ratio7 = close[7].astype(np.float64) / close[6].astype(np.float64)
        for k in ("val_ps", "val_pcf", "val_peg"):
            panel[k][7] = (panel[k][6].astype(np.float64) * ratio7).astype(np.float32)

        detected = mod.detect_valuation_repair_indices(panel, lookback_days=30, min_stocks=50)
        self.assertEqual(detected, [6, 7, 8, 9])

        healed = mod.heal_recent_valuation_tail(
            panel,
            dates,
            code_to_sym,
            sym_to_idx,
            lookback_days=30,
            min_stocks=50,
            fetcher=lambda d, _c2s: truth_snapshot.get(d, {}),
        )
        self.assertEqual(healed, [str(dates[t].date()) for t in (6, 7, 8, 9)])
        # Idempotent after healing: zero rows left to repair
        self.assertEqual(mod.detect_valuation_repair_indices(panel, lookback_days=30, min_stocks=50), [])

    def test_apply_yjbb_pit_overlay_preserves_official_valuation_when_skipped(self) -> None:
        mod = self._load_updater_module()
        n_t, n_s = 6, 1
        out_panel = {
            "close": np.full((n_t, n_s), 20.0, dtype=np.float32),
            "val_total_mv": np.full((n_t, n_s), 2.0e10, dtype=np.float32),
            "val_pe_ttm": np.full((n_t, n_s), 20.0, dtype=np.float32),
            "val_ps": np.full((n_t, n_s), 7.77, dtype=np.float32),
            "val_pcf": np.full((n_t, n_s), 8.88, dtype=np.float32),
            "val_peg": np.full((n_t, n_s), 1.23, dtype=np.float32),
        }
        out_hetero = {"pit_np_yoy": np.full((n_t, n_s), 10.0, dtype=np.float32)}
        out_extra = {"pit_bvps": np.full((n_t, n_s), 5.0, dtype=np.float32)}
        yjbb = pd.DataFrame(
            [
                {
                    "股票代码": "600519",
                    "最新公告日期": "2026-10-27",
                    "净利润-净利润": 5.0e8,
                    "净利润-同比增长": 25.0,
                    "营业总收入-营业总收入": 2.5e9,
                    "每股净资产": 12.0,
                    "每股经营现金流量": 1.25,
                }
            ]
        )
        new_dates = [pd.Timestamp("2026-10-28", tz="UTC")]
        mod.apply_yjbb_pit_overlay(
            out_panel,
            out_hetero,
            out_extra,
            yjbb,
            "20260930",
            {"600519": "600519.SH"},
            {"600519.SH": 0},
            new_dates,
            skip_valuation_positions={0},
        )
        # PIT financials updated while official valuation multiples stayed untouched
        self.assertAlmostEqual(float(out_hetero["pit_np_yoy"][5, 0]), 25.0, places=4)
        self.assertAlmostEqual(float(out_extra["pit_bvps"][5, 0]), 12.0, places=4)
        self.assertAlmostEqual(float(out_panel["val_ps"][5, 0]), 7.77, places=4)
        self.assertAlmostEqual(float(out_panel["val_pcf"][5, 0]), 8.88, places=4)
        self.assertAlmostEqual(float(out_panel["val_peg"][5, 0]), 1.23, places=4)

    def test_fetch_a_share_index_history_prefers_tencent_and_falls_back_to_sina(self) -> None:
        from datetime import datetime, timezone
        from unittest.mock import patch

        from myquant.equities import data as eq_data

        tx_df = pd.DataFrame(
            {
                "date": [pd.Timestamp("2026-12-07").date(), pd.Timestamp("2026-12-08").date()],
                "open": [3600.0, 3620.0],
                "close": [3618.69, 3640.12],
                "high": [3630.0, 3650.0],
                "low": [3595.0, 3610.0],
                "volume": [1.0e9, 1.1e9],
                "amount": [5.0e11, 5.5e11],
            }
        )
        sina_df = pd.DataFrame(
            {
                "date": ["2026-12-07"],
                "open": [3600.0],
                "close": [3618.69],
                "high": [3630.0],
                "low": [3595.0],
                "volume": [1.0e9],
            }
        )
        start = datetime(2026, 12, 1, tzinfo=timezone.utc)
        end = datetime(2026, 12, 9, tzinfo=timezone.utc)

        with (
            patch.object(eq_data.ak, "index_zh_daily_tx", return_value=tx_df) as mock_tx,
            patch.object(eq_data, "_call_with_sina_init_guard", return_value=sina_df) as mock_sina,
        ):
            out = eq_data.fetch_a_share_index_history("000001.SH", start, end)
            self.assertEqual(len(out), 2)
            self.assertEqual(out.index[-1], pd.Timestamp("2026-12-08", tz="UTC"))
            mock_tx.assert_called_once()
            mock_sina.assert_not_called()

        with (
            patch.object(eq_data.ak, "index_zh_daily_tx", side_effect=RuntimeError("tx down")),
            patch.object(eq_data, "_call_with_sina_init_guard", return_value=sina_df) as mock_sina_fb,
        ):
            out_fb = eq_data.fetch_a_share_index_history("000001.SH", start, end)
            self.assertEqual(len(out_fb), 1)
            self.assertEqual(out_fb.index[-1], pd.Timestamp("2026-12-07", tz="UTC"))
            mock_sina_fb.assert_called_once()

    def test_reconcile_recent_benchmarks_heals_nan_tail_without_overwriting_valid(self) -> None:
        mod = self._load_updater_module()
        dates = pd.date_range("2026-11-10", periods=15, freq="B", tz="UTC")
        arr_csi2000 = np.linspace(2100.0, 2240.0, 15, dtype=np.float64)
        arr_csi2000[-1] = np.nan   # delayed latest day
        arr_csi2000[-8] = np.nan   # older missing day > 5d ago, inside 30d window
        panel_dict = {"bench_932000_CSI": arr_csi2000}

        bdf = pd.DataFrame(
            {"close": np.linspace(9999.0, 9999.0, 15, dtype=np.float64)},
            index=dates,
        )
        bdf.iloc[-1, 0] = 2255.5
        bdf.iloc[-8, 0] = 2170.25

        patched = mod.reconcile_recent_benchmarks(panel_dict, dates, {"932000.CSI": bdf}, lookback_days=30)
        self.assertEqual(patched, {"bench_932000_CSI": 2})
        self.assertAlmostEqual(float(panel_dict["bench_932000_CSI"][-1]), 2255.5, places=4)
        self.assertAlmostEqual(float(panel_dict["bench_932000_CSI"][-8]), 2170.25, places=4)
        # Valid historical value must NOT be overwritten
        self.assertAlmostEqual(float(panel_dict["bench_932000_CSI"][0]), 2100.0, places=4)

    def test_apply_lhb_institutional_window_exact_ratio_and_idempotency(self) -> None:
        mod = self._load_updater_module()
        dates = pd.date_range("2026-09-01", periods=70, freq="B", tz="UTC")
        n_t, n_s = len(dates), 2
        out_hetero = {
            "lhb_inst_net_5d": np.full((n_t, n_s), 99.0, dtype=np.float32),   # dirty stale values
            "lhb_inst_net_20d": np.full((n_t, n_s), 99.0, dtype=np.float32),
            "lhb_inst_net_60d": np.full((n_t, n_s), 99.0, dtype=np.float32),
            "lhb_inst_cnt_diff_20d": np.full((n_t, n_s), 9.0, dtype=np.float32),
            "lhb_neg_hotmoney_20d": np.full((n_t, n_s), 1.5, dtype=np.float32),
        }
        # Events at t=69 (within 5d), t=55 (within 20d, outside 5d), t=20 (within 60d, outside 20d)
        lhb_df = pd.DataFrame(
            [
                {"SECURITY_CODE": "000011", "TRADE_DATE": str(dates[69].date()), "BUY_TIMES": 3, "SELL_TIMES": 1, "RATIO": 2.2450},
                {"SECURITY_CODE": "000011", "TRADE_DATE": str(dates[55].date()), "BUY_TIMES": 1, "SELL_TIMES": 2, "RATIO": -1.1000},
                {"SECURITY_CODE": "000011", "TRADE_DATE": str(dates[20].date()), "BUY_TIMES": 0, "SELL_TIMES": 4, "RATIO": -8.0000},
            ]
        )
        code_to_sym = {"000011": "000011.SZ", "000001": "000001.SZ"}
        sym_to_idx = {"000011.SZ": 0, "000001.SZ": 1}

        chg1 = mod.apply_lhb_institutional_window(out_hetero, dates, lhb_df, code_to_sym, sym_to_idx, [69])
        self.assertGreater(chg1, 0)
        self.assertAlmostEqual(float(out_hetero["lhb_inst_net_5d"][69, 0]), 2.2450, places=4)
        self.assertAlmostEqual(float(out_hetero["lhb_inst_net_20d"][69, 0]), 1.1450, places=4)
        self.assertAlmostEqual(float(out_hetero["lhb_inst_net_60d"][69, 0]), -6.8550, places=4)
        self.assertAlmostEqual(float(out_hetero["lhb_inst_cnt_diff_20d"][69, 0]), 1.0, places=4)  # (3-1)+(1-2)=1
        # Stock 1 with no LHB events must be cleanly reset to 0.0, and retired hotmoney column reset to 0.0
        self.assertEqual(float(out_hetero["lhb_inst_net_20d"][69, 1]), 0.0)
        self.assertEqual(float(out_hetero["lhb_neg_hotmoney_20d"][69, 0]), 0.0)
        # Idempotent on repeat call
        chg2 = mod.apply_lhb_institutional_window(out_hetero, dates, lhb_df, code_to_sym, sym_to_idx, [69])
        self.assertEqual(chg2, 0)

    def test_apply_gdhs_overlay_exact_stealth_accum_causality_and_idempotency(self) -> None:
        mod = self._load_updater_module()
        dates = pd.date_range("2026-10-20", periods=10, freq="B", tz="UTC")
        n_t, n_s = len(dates), 3
        out_hetero = {
            "gdhs_neg_chg_pct": np.full((n_t, n_s), 2.0, dtype=np.float32),
            "gdhs_neg_chg_2p": np.full((n_t, n_s), 3.0, dtype=np.float32),
            "gdhs_fresh_drop": np.full((n_t, n_s), 1.0, dtype=np.float32),
            "gdhs_stealth_accum": np.full((n_t, n_s), 0.5, dtype=np.float32),
        }
        out_extra = {
            "gdhs_chip_accel": np.full((n_t, n_s), 0.0, dtype=np.float32),
        }
        # Exact verified real-world examples (000001.SZ -> 2.7471, 000002.SZ -> -24.3730, clip floor -> -98.0)
        gdhs = pd.DataFrame(
            [
                {"代码": "000001", "公告日期": str(dates[5].date()), "股东户数-增减比例": -9.8111, "区间涨跌幅": 17.6601},
                {"代码": "000002", "公告日期": str(dates[6].date()), "股东户数-增减比例": 13.3550, "区间涨跌幅": 27.5449},
                {"代码": "000003", "公告日期": str(dates[5].date()), "股东户数-增减比例": 80.0, "区间涨跌幅": 200.0},
            ]
        )
        code_to_sym = {"000001": "000001.SZ", "000002": "000002.SZ", "000003": "000003.SZ"}
        sym_to_idx = {"000001.SZ": 0, "000002.SZ": 1, "000003.SZ": 2}
        target_pos = list(range(3, n_t))

        chg1 = mod.apply_gdhs_overlay(out_hetero, out_extra, dates, gdhs, code_to_sym, sym_to_idx, target_pos)
        self.assertGreater(chg1, 0)
        # Strict causality: dates[4] is BEFORE announcement dates[5] -> MUST remain untouched
        self.assertAlmostEqual(float(out_hetero["gdhs_stealth_accum"][4, 0]), 0.5, places=4)
        self.assertAlmostEqual(float(out_hetero["gdhs_neg_chg_pct"][4, 0]), 2.0, places=4)
        # Exact verified stealth formula on announcement day & subsequent days
        self.assertAlmostEqual(float(out_hetero["gdhs_stealth_accum"][5, 0]), 2.7471, places=3)
        self.assertAlmostEqual(float(out_hetero["gdhs_stealth_accum"][6, 1]), -24.3730, places=3)
        # Clip floor: clip(-80, -50, 50) - 0.4 * clip(200, -120, 120) = -50 - 48 = -98.0
        self.assertAlmostEqual(float(out_hetero["gdhs_stealth_accum"][5, 2]), -98.0, places=3)
        # 2p & chip_accel use strictly prior day (prev_neg = 2.0)
        self.assertAlmostEqual(float(out_hetero["gdhs_neg_chg_2p"][5, 0]), 9.8111 + 2.0, places=3)
        self.assertAlmostEqual(float(out_extra["gdhs_chip_accel"][5, 0]), 9.8111 - 2.0, places=3)
        # Idempotent on repeated execution (never double-adds neg_chg_2p!)
        chg2 = mod.apply_gdhs_overlay(out_hetero, out_extra, dates, gdhs, code_to_sym, sym_to_idx, target_pos)
        self.assertEqual(chg2, 0)
        self.assertAlmostEqual(float(out_hetero["gdhs_neg_chg_2p"][5, 0]), 9.8111 + 2.0, places=3)


class TestCovarianceL1ProductionUpgrade(unittest.TestCase):
    def test_default_config_uses_adaptive_ew_and_keeps_baseline_factories(self) -> None:
        cfg_default = SmallCapMLConfig()
        self.assertEqual(cfg_default.portfolio_allocator, "adaptive_equal_weight")

        cfg = SmallCapMLConfig.cov_l1_convex_baseline()
        self.assertEqual(cfg.portfolio_allocator, "cov_l1_convex")
        self.assertAlmostEqual(cfg.max_stock_weight, 0.08, places=6)
        self.assertAlmostEqual(cfg.cov_vol_damping_beta, 0.50, places=6)
        self.assertAlmostEqual(cfg.cov_risk_aversion, 1.60, places=6)
        self.assertAlmostEqual(cfg.cov_turnover_penalty, 0.0105, places=6)
        self.assertAlmostEqual(cfg.cov_shrinkage, 0.35, places=6)
        self.assertEqual(cfg.cov_window, 60)
        self.assertEqual(cfg.cov_candidate_pool_k, 65)
        self.assertAlmostEqual(cfg.hold_mv_pct, 0.60, places=6)

        cfg_tk = SmallCapMLConfig.buffered_topk_baseline()
        self.assertEqual(cfg_tk.portfolio_allocator, "buffered_topk")
        self.assertEqual(cfg_tk.model_architecture, "right_tail_extratrees")

        cfg_leg = SmallCapMLConfig.legacy_lowvol_baseline()
        self.assertEqual(cfg_leg.portfolio_allocator, "buffered_topk")
        self.assertEqual(cfg_leg.model_architecture, "legacy_lowvol_three_tree")

    def test_backtest_vs_live_single_step_covariance_l1_bit_for_bit_parity(self) -> None:
        from myquant.equities.portfolio_optimizer import (
            build_covariance_l1_weights,
            solve_covariance_l1_from_real_holdings,
        )

        rng = np.random.default_rng(77)
        n_t, n_s = 80, 45
        symbols = [f"{600000 + i:06d}.SH" for i in range(n_s)]
        sw_l1 = np.array([f"IND_{i % 7}" for i in range(n_s)])
        ret = rng.normal(0.0005, 0.022, size=(n_t, n_s))
        traded = np.ones((n_t, n_s), dtype=bool)
        entry_mask = np.ones((n_t, n_s), dtype=bool)
        entry_mask[-1, 0] = False  # Stock 0 is hold-only on last day (e.g. limit-up)
        hold_mask = np.ones((n_t, n_s), dtype=bool)
        score = rng.normal(0.0, 1.0, size=(n_t, n_s))
        budget = np.ones(n_t, dtype=np.float64)
        budget[25:30] = 0.0

        w_hist = build_covariance_l1_weights(
            score,
            ret,
            traded,
            entry_mask,
            hold_mask,
            sw_l1,
            risk_budget=budget,
            max_stock_weight=0.08,
            max_ind_weight=0.25,
            risk_aversion=1.60,
            turnover_penalty=0.0105,
            vol_damping_beta=0.50,
            cov_window=60,
            cov_shrinkage=0.35,
            candidate_pool_k=30,
        )
        prev_dict = {symbols[i]: float(w_hist[-2, i]) for i in np.flatnonzero(w_hist[-2] > 1e-6)}
        w_live = solve_covariance_l1_from_real_holdings(
            score[-1],
            ret,
            traded,
            entry_mask[-1],
            hold_mask[-1],
            symbols,
            sw_l1,
            prev_dict,
            budget_cap=float(budget[-1]),
            max_stock_weight=0.08,
            max_ind_weight=0.25,
            risk_aversion=1.60,
            turnover_penalty=0.0105,
            vol_damping_beta=0.50,
            cov_window=60,
            cov_shrinkage=0.35,
            candidate_pool_k=30,
        )
        np.testing.assert_allclose(w_live, w_hist[-1], atol=1e-12)
        self.assertLessEqual(float(w_live[0]), float(w_hist[-2, 0]) + 1e-12)
        self.assertLessEqual(float(np.max(w_live)), 0.08 + 1e-6)
        self.assertLessEqual(float(np.sum(w_live)), 1.0 + 1e-6)

    def test_account_state_csv_parses_current_weights_and_goldminer_registry(self) -> None:
        import importlib.util
        import tempfile
        from pathlib import Path

        sig_spec = importlib.util.spec_from_file_location(
            "gen_sig_prod_test",
            Path(__file__).resolve().parents[1] / "scripts" / "equities" / "generate_daily_signals.py",
        )
        sig_mod = importlib.util.module_from_spec(sig_spec)
        assert sig_spec is not None and sig_spec.loader is not None
        sig_spec.loader.exec_module(sig_mod)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "current_account_state.csv"
            p.write_text(
                "as_of_date,portfolio_value,available_cash,symbol,amount,market_value,current_weight,hold_days\n"
                "2026-12-08,1000000,200000,000001.SZ,5000,75000,0.075,4\n"
                "2026-12-08,1000000,200000,600000.SH,4000,50000,,2\n",
                encoding="utf-8",
            )
            st = sig_mod.load_account_state_csv(p)
            self.assertAlmostEqual(st["current_weights"]["000001.SZ"], 0.075, places=6)
            self.assertAlmostEqual(st["current_weights"]["600000.SH"], 0.050, places=6)

        gm_spec = importlib.util.spec_from_file_location(
            "gm_exp_prod_test",
            Path(__file__).resolve().parents[1] / "scripts" / "equities" / "export_goldminer_backtest.py",
        )
        gm_mod = importlib.util.module_from_spec(gm_spec)
        assert gm_spec is not None and gm_spec.loader is not None
        gm_spec.loader.exec_module(gm_mod)
        args = gm_mod.parse_args([])
        self.assertEqual(args.strategy, "smallcap_ml")
        self.assertEqual(args.allocator, "adaptive_equal_weight")
        self.assertIn("smallcap_ml_cov", gm_mod.STRATEGY_REGISTRY)
        self.assertIn("smallcap_ml_topk", gm_mod.STRATEGY_REGISTRY)
        self.assertIn("smallcap_ml_legacy", gm_mod.STRATEGY_REGISTRY)

    def test_kaggle_notebooks_have_no_hardcoded_strategy_overrides(self) -> None:
        import importlib.util
        import json
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        res_spec = importlib.util.spec_from_file_location(
            "run_strategy_research_cli_test",
            root / "scripts" / "equities" / "run_strategy_research.py",
        )
        res_mod = importlib.util.module_from_spec(res_spec)
        assert res_spec is not None and res_spec.loader is not None
        res_spec.loader.exec_module(res_mod)
        res_args = res_mod.parse_args([])
        cfg_default = SmallCapMLConfig()
        self.assertEqual(res_args.n_seeds, cfg_default.n_seeds)
        self.assertEqual(res_args.eval_start, cfg_default.eval_start)
        self.assertEqual(res_args.is_end, cfg_default.is_end)

        forbidden_assignments = (
            "N_SEEDS =",
            "RUN_SUITE =",
            "MODELS =",
            "ABLATIONS =",
            "EVAL_START =",
            "IS_END =",
            "SHIELD =",
            "LIQUIDITY_MODE =",
            "SLIPPAGE_BPS =",
        )
        for nb_name in (
            "kaggle_strategy_research.ipynb",
            "kaggle_goldminer_backtest_export.ipynb",
            "kaggle_daily_full_pipeline.ipynb",
        ):
            nb_data = json.loads((root / "notebooks" / nb_name).read_text(encoding="utf-8"))
            code_src = "\n".join(
                "".join(c.get("source", []))
                for c in nb_data.get("cells", [])
                if c.get("cell_type") == "code"
            )
            for forbidden in forbidden_assignments:
                self.assertNotIn(forbidden, code_src, f"{nb_name} must not hardcode `{forbidden}`")


class TestAdaptiveEqualWeightProductionUpgrade(unittest.TestCase):
    def test_default_config_adaptive_fields_and_validation_guards(self) -> None:
        cfg = SmallCapMLConfig()
        self.assertEqual(cfg.portfolio_allocator, "adaptive_equal_weight")
        self.assertEqual(cfg.adaptive_min_k, 30)
        self.assertEqual(cfg.adaptive_max_k, 180)
        self.assertAlmostEqual(cfg.adaptive_adv_cap_pct, 0.008, places=6)
        self.assertAlmostEqual(cfg.adaptive_stock_adv_gate_pct, 0.0, places=6)
        self.assertAlmostEqual(cfg.adaptive_hold_adv_relax, 0.70, places=6)
        self.assertEqual(cfg.adaptive_sell_buffer_mult, 6)
        self.assertEqual(cfg.adaptive_ema_span, 20)
        self.assertEqual(cfg.adaptive_max_daily_k_step, 1)
        self.assertAlmostEqual(cfg.adaptive_rebalance_buffer_mult, 0.40, places=6)
        self.assertTrue(cfg.enforce_star_200_lot)
        self.assertAlmostEqual(cfg.effective_rebalance_buffer, round(0.40 / 30.0, 6), places=8)

        self.assertAlmostEqual(
            SmallCapMLConfig.cov_l1_convex_baseline().effective_rebalance_buffer,
            0.020,
            places=8,
        )
        self.assertAlmostEqual(
            SmallCapMLConfig.buffered_topk_baseline().effective_rebalance_buffer,
            0.020,
            places=8,
        )

        invalid_kwargs = [
            {"adaptive_min_k": 0},
            {"adaptive_min_k": 40, "adaptive_max_k": 30},
            {"adaptive_adv_cap_pct": 0.0},
            {"adaptive_adv_cap_pct": 0.60},
            {"adaptive_stock_adv_gate_pct": -0.01},
            {"adaptive_stock_adv_gate_pct": 0.60},
            {"adaptive_hold_adv_relax": 0.0},
            {"adaptive_hold_adv_relax": 1.2},
            {"adaptive_sell_buffer_mult": 0},
            {"adaptive_ema_span": 1},
            {"adaptive_max_daily_k_step": 0},
            {"adaptive_rebalance_buffer_mult": -0.01},
        ]
        for bad in invalid_kwargs:
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad}"):
                SmallCapMLConfig(**bad)

    def test_backtest_vs_live_adaptive_equal_weight_parity_and_gates(self) -> None:
        from myquant.equities.adaptive_allocator import (
            AdaptiveEqualWeightState,
            build_adaptive_equal_weight_weights,
            select_single_step_adaptive_equal_weight,
            step_adaptive_equal_weight,
        )

        rng = np.random.default_rng(2026)
        n_t, n_s = 35, 110
        symbols = [f"{688000 + i:06d}.SH" if i < 6 else f"{600000 + i:06d}.SH" for i in range(n_s)]
        is_star = np.array([i < 6 for i in range(n_s)], dtype=bool)
        sw_l1 = np.array([f"IND_{i % 12}" for i in range(n_s)])
        ind_codes = np.array([i % 12 for i in range(n_s)], dtype=np.int64)

        score = rng.normal(0.0, 1.0, size=(n_t, n_s))
        # Make STAR symbol 0 prohibitively expensive at 1M-10M (500 RMB * 200 = 100k > slot notional)
        close = rng.uniform(8.0, 22.0, size=(n_t, n_s))
        close[:, 0] = 500.0
        score[:, 0] = 9.0

        # Make symbol 6 (non-STAR top candidate) fail 3% ADV entry gate on large capital (10M ADV)
        adv20 = rng.uniform(60_000_000.0, 140_000_000.0, size=(n_t, n_s))
        adv20[:, 6] = 10_000_000.0
        score[:, 6] = 8.0

        entry = np.ones((n_t, n_s), dtype=bool)
        entry[-1, 7] = False
        budget = np.ones(n_t, dtype=np.float64)
        budget[12:15] = 0.0

        capital = 60_000_000.0
        w_hist, k_hist, buf_hist = build_adaptive_equal_weight_weights(
            score,
            entry,
            close,
            adv20,
            sw_l1,
            is_star=is_star,
            capital_cny=capital,
            risk_budget=budget,
            min_k=30,
            max_k=180,
            adv_cap_pct=0.025,
            stock_adv_gate_pct=0.030,
            hold_adv_relax=0.70,
            sell_buffer_mult=6,
            min_hold_days=10,
            max_ind_weight=0.25,
            ema_span=20,
            max_daily_k_step=1,
            rebalance_buffer_mult=0.40,
            enforce_star_200_lot=True,
        )

        # Replay first n_t - 1 days to extract exact prior-day state for day n_t - 1 parity test
        st = AdaptiveEqualWeightState.create(min_k=30)
        for t in range(n_t - 1):
            step_adaptive_equal_weight(
                st,
                score[t],
                entry[t],
                close[t],
                adv20[t],
                ind_codes,
                is_star,
                capital_cny=capital,
                regime_scale=float(budget[t]),
                adv_cap_pct=0.025,
                stock_adv_gate_pct=0.030,
            )
        held_days_live = {symbols[i]: age + 1 for i, age in st.held_age.items()}
        w_live, buf_live, k_live = select_single_step_adaptive_equal_weight(
            score[-1],
            entry[-1],
            close[-1],
            adv20[-1],
            symbols,
            sw_l1,
            held_days_live,
            capital_cny=capital,
            regime_scale=float(budget[-1]),
            is_star=is_star,
            prev_k=st.current_k,
            smoothed_adv_p25=st.smoothed_adv_p25,
            smoothed_k=st.smoothed_k,
            adv_cap_pct=0.025,
            stock_adv_gate_pct=0.030,
        )
        np.testing.assert_allclose(w_live, w_hist[-1], atol=1e-12)
        self.assertEqual(k_live, int(k_hist[-1]))
        self.assertAlmostEqual(buf_live, float(buf_hist[-1]), places=12)

        # Symbol 6 must be blocked by 3% ADV20 gate at 60M CNY; check pure equal-weight among active names
        self.assertEqual(float(w_live[6]), 0.0)
        nz = w_live[w_live > 0.0]
        self.assertGreaterEqual(len(nz), 30)
        np.testing.assert_allclose(nz, np.full(len(nz), 1.0 / len(nz)), atol=1e-12)

        # Under production defaults (adv_cap_pct=0.008, stock_adv_gate_pct=0.0 / nogate),
        # symbol 6 is not blocked by a redundant per-stock gate and 60M CNY expands earlier than 0.025
        w_default, _, k_default = select_single_step_adaptive_equal_weight(
            score[-1],
            entry[-1],
            close[-1],
            adv20[-1],
            symbols,
            sw_l1,
            {},
            capital_cny=capital,
            regime_scale=1.0,
            is_star=is_star,
        )
        self.assertGreater(float(w_default[6]), 0.0)
        self.assertGreater(k_default, k_live)

        # At 1M CNY, STAR stock 0 min 200-share notional (100k) far exceeds 1M/30 -> blocked
        w_small, _, _ = select_single_step_adaptive_equal_weight(
            score[-1],
            entry[-1],
            close[-1],
            adv20[-1],
            symbols,
            sw_l1,
            {},
            capital_cny=1_000_000.0,
            is_star=is_star,
        )
        self.assertEqual(float(w_small[0]), 0.0)

        # Stateless live stepping mode (smoothed_k=None) respects +/-max_daily_k_step around prev_k
        _, _, k_stepped = select_single_step_adaptive_equal_weight(
            score[-1],
            entry[-1],
            close[-1],
            adv20[-1],
            symbols,
            sw_l1,
            held_days_live,
            capital_cny=100_000_000.0,
            is_star=is_star,
            prev_k=35,
            smoothed_adv_p25=st.smoothed_adv_p25,
            smoothed_k=None,
            max_daily_k_step=1,
        )
        self.assertLessEqual(abs(k_stepped - 35), 1)

        # Verify 70% hold hysteresis preserves a held stock whose ADV drops slightly below entry floor
        held_idx = int(np.flatnonzero(w_live > 0.0)[0])
        adv_drop = adv20[-1].copy()
        entry_floor = (capital / float(k_live)) / 0.030
        adv_drop[held_idx] = entry_floor * 0.80  # Below 1.0x entry floor, above 0.70x hold floor
        w_hyst, _, _ = select_single_step_adaptive_equal_weight(
            score[-1],
            entry[-1],
            close[-1],
            adv_drop,
            symbols,
            sw_l1,
            {symbols[held_idx]: 1},
            capital_cny=capital,
            is_star=is_star,
            prev_k=k_live,
            smoothed_adv_p25=st.smoothed_adv_p25,
            adv_cap_pct=0.025,
            stock_adv_gate_pct=0.030,
        )
        self.assertGreater(float(w_hyst[held_idx]), 0.0)

    def test_production_simulator_matches_research_lab_bit_for_bit_across_star_and_capitals(self) -> None:
        from myquant.equities.adaptive_allocator import simulate_adaptive_equal_weight_backtest
        from myquant.equities.adaptive_capacity_research import (
            AdaptiveAllocatorSpec,
            simulate_closed_loop_adaptive_portfolio,
        )

        rng = np.random.default_rng(1337)
        n_t, n_s = 65, 130
        dates = pd.date_range("2024-01-02", periods=n_t, freq="B", tz="UTC")
        rets = rng.normal(0.0005, 0.018, size=(n_t, n_s))
        close_p = rng.uniform(8.0, 28.0, size=(1, n_s)) * np.cumprod(1.0 + rets, axis=0)
        open_p = np.vstack([close_p[:1], close_p[:-1] * (1.0 + rng.normal(0.0, 0.004, size=(n_t - 1, n_s)))])
        traded = np.ones((n_t, n_s), dtype=bool)
        traded[18:20, 12] = False
        amount = rng.uniform(22_000_000.0, 95_000_000.0, size=(n_t, n_s))
        adv20 = np.clip(amount * rng.uniform(0.85, 1.15, size=(n_t, n_s)), 15_000_000.0, None)
        vol20 = np.full((n_t, n_s), 0.025, dtype=np.float64)
        lu_open = np.zeros((n_t, n_s), dtype=bool)
        ld_open = np.zeros((n_t, n_s), dtype=bool)
        lu_open[10, 4] = True
        ld_open[28, 7] = True
        score = rng.normal(0.0, 1.0, size=(n_t, n_s))
        entry = traded.copy()
        regime_scale = np.ones(n_t, dtype=np.float64)
        regime_scale[25:30] = 0.0
        sh_ret = rng.normal(0.0002, 0.002, size=n_t)
        sw_l1 = np.array([f"IND_{i % 14}" for i in range(n_s)])
        ind_codes = np.array([i % 14 for i in range(n_s)], dtype=np.int64)
        is_star = np.array([i < 25 for i in range(n_s)], dtype=bool)

        cfg = SmallCapMLConfig()
        spec = AdaptiveAllocatorSpec(
            name="aew_cap08_nogate",
            family="decoupled_nogate",
            mode="adaptive_ew",
            min_k=30,
            max_k=180,
            adv_cap_pct=0.008,
            per_stock_adv_gate_pct=None,
            hold_adv_gate_relax=0.70,
            sell_buffer_mult=6,
            min_hold_days=10,
            max_ind_weight=0.25,
            ema_span=20,
            max_daily_k_step=1,
            rebalance_buffer_mult=0.40,
            entry_ramp_days=1,
        )

        mean_k_by_cap: dict[float, float] = {}
        for cap in (1_000_000.0, 80_000_000.0):
            prod_out = simulate_adaptive_equal_weight_backtest(
                open_eval=open_p,
                close_eval=close_p,
                traded_eval=traded,
                amount_eval=amount,
                vol20_eval=vol20,
                limit_up_open_eval=lu_open,
                limit_down_open_eval=ld_open,
                score_eval=score,
                entry_eval=entry,
                adv20_eval=adv20,
                regime_scale_eval=regime_scale,
                sh_ret_eval=sh_ret,
                sw_l1=sw_l1,
                is_star=is_star,
                initial_capital=cap,
                impact_coeff=0.0,
                enforce_star_200_lot=True,
                commission_bps=cfg.commission_bps,
                slippage_bps=cfg.slippage_bps,
                stamp_duty_bps=cfg.stamp_duty_bps,
                shield_cost_bps=cfg.effective_shield_cost_bps,
                max_adv_pct=cfg.max_adv_pct,
                sync_held_age_to_executed=False,
                trading_days_per_year=cfg.trading_days_per_year,
            )
            lab_out = simulate_closed_loop_adaptive_portfolio(
                dates_eval=dates,
                open_eval=open_p,
                close_eval=close_p,
                traded_eval=traded,
                amount_eval=amount,
                vol20_eval=vol20,
                limit_up_open_eval=lu_open,
                limit_down_open_eval=ld_open,
                score_eval=score,
                entry_eval=entry,
                adv20_eval=adv20,
                regime_scale_eval=regime_scale,
                sh_ret_eval=sh_ret,
                ind_codes=ind_codes,
                is_star=is_star,
                cfg=cfg,
                spec=spec,
                initial_capital=cap,
                aum_mode="compounding",
                base_slippage_bps=cfg.slippage_bps,
                impact_coeff=0.0,
                enforce_star_200_lot=True,
            )
            np.testing.assert_allclose(prod_out["eq_ret"], lab_out["eq_ret"].to_numpy(), atol=1e-12)
            np.testing.assert_allclose(prod_out["tot_ret"], lab_out["tot_ret"].to_numpy(), atol=1e-12)
            self.assertAlmostEqual(round(float(prod_out["ann_to"]), 2), float(lab_out["ann_to"]), places=2)
            self.assertAlmostEqual(round(float(prod_out["orders_per_week"]), 1), float(lab_out["orders_wk"]), places=1)
            mean_k_by_cap[cap] = float(np.mean(prod_out["target_k"]))

        self.assertGreater(mean_k_by_cap[80_000_000.0], mean_k_by_cap[1_000_000.0] + 15.0)

    def test_standalone_executors_enforce_star_200_lot_and_dynamic_drift_buffer(self) -> None:
        import ast
        import importlib.util
        import json
        import tempfile
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        gm_exec_path = root / "scripts" / "equities" / "gmtrade_executor.py"
        gm_replay_path = root / "scripts" / "equities" / "goldminer_weight_replay_strategy.py"

        # Ensure standalone execution scripts remain completely free of myquant / numpy imports
        for script_path in (gm_exec_path, gm_replay_path):
            tree = ast.parse(script_path.read_text(encoding="utf-8"))
            imported_roots: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported_roots.update(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported_roots.add(node.module.split(".")[0])
            self.assertFalse(imported_roots & {"myquant", "numpy"}, f"{script_path.name} leaked {imported_roots}")

        spec_exec = importlib.util.spec_from_file_location("gmtrade_exec_star_test", gm_exec_path)
        gm_exec = importlib.util.module_from_spec(spec_exec)
        assert spec_exec is not None and spec_exec.loader is not None
        spec_exec.loader.exec_module(gm_exec)

        self.assertIsNone(gm_exec.parse_args([]).drift_buffer)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            csv_p = tmp_dir / "latest_target_weights.csv"
            csv_p.write_text("symbol,target_weight\n600000.SH,0.1\n", encoding="utf-8")
            self.assertAlmostEqual(gm_exec.resolve_drift_buffer(csv_p), 0.020, places=8)
            (tmp_dir / "latest_signal_summary.json").write_text(
                json.dumps({"recommended_drift_buffer": 0.008}), encoding="utf-8"
            )
            self.assertAlmostEqual(gm_exec.resolve_drift_buffer(csv_p), 0.008, places=8)
            self.assertAlmostEqual(gm_exec.resolve_drift_buffer(csv_p, explicit_buffer=0.015), 0.015, places=8)

        # STAR buys (<200 rejected, 234 allowed at 1-share increment), Main 100x, STAR odd-lot full exit allowed
        nav = 100_000.0
        target_w = {
            "688001.SH": 0.030,  # ~150 sh -> rejected (<200)
            "688002.SH": 0.050,  # ~246 sh (with limit collar + fee) -> >= 200 1-share increment
            "600001.SH": 0.030,  # ~147 sh -> rounds to 100
            "688004.SH": 0.200,  # held 250sh (50k) -> trim excess 30k = 150sh -> rejected partial STAR trim (<200)
        }
        cur_pos = {
            "688004.SH": {"volume": 250, "sellable": 250, "market_value": 50_000.0, "price": 200.0},
            "688005.SH": {"volume": 150, "sellable": 150, "market_value": 30_000.0, "price": 200.0},  # full exit odd lot!
        }
        quotes = {
            "688001.SH": {"last": 20.0, "prev_close": 20.0, "high_limit": 24.0, "low_limit": 16.0, "name": "S1"},
            "688002.SH": {"last": 20.0, "prev_close": 20.0, "high_limit": 24.0, "low_limit": 16.0, "name": "S2"},
            "600001.SH": {"last": 20.0, "prev_close": 20.0, "high_limit": 22.0, "low_limit": 18.0, "name": "M1"},
            "688004.SH": {"last": 200.0, "prev_close": 200.0, "high_limit": 240.0, "low_limit": 160.0, "name": "S4"},
            "688005.SH": {"last": 200.0, "prev_close": 200.0, "high_limit": 240.0, "low_limit": 160.0, "name": "S5"},
        }
        sells, buys, _ = gm_exec.plan_rebalance_orders(
            target_w, cur_pos, nav, available_cash=50_000.0, live_quotes=quotes, drift_buffer=0.01
        )
        sell_map = {o["symbol"]: o["volume"] for o in sells}
        buy_map = {o["symbol"]: o["volume"] for o in buys}
        self.assertEqual(sell_map.get("688005.SH"), 150)  # Odd-lot STAR full exit allowed
        self.assertNotIn("688004.SH", sell_map)          # Partial STAR trim < 200 blocked
        self.assertNotIn("688001.SH", buy_map)           # STAR buy < 200 blocked
        self.assertGreaterEqual(buy_map.get("688002.SH", 0), 200)
        self.assertEqual(buy_map.get("600001.SH"), 100)  # Main board 100-share lot

        spec_rep = importlib.util.spec_from_file_location("gm_replay_star_test", gm_replay_path)
        gm_rep = importlib.util.module_from_spec(spec_rep)
        assert spec_rep is not None and spec_rep.loader is not None
        spec_rep.loader.exec_module(gm_rep)

        # Dynamic drift buffer uses equity breadth when >= 30 and skips macro ETFs
        mixed_tgt = {f"SHSE.{600000 + i:06d}": 0.02 for i in range(40)}
        mixed_tgt["SHSE.511260"] = 0.10
        mixed_tgt["SZSE.159981"] = 0.10
        self.assertAlmostEqual(gm_rep.resolve_day_drift_buffer(mixed_tgt), 0.40 / 40.0, places=8)
        self.assertAlmostEqual(
            gm_rep.resolve_day_drift_buffer({f"SHSE.{600000 + i:06d}": 0.05 for i in range(20)}),
            gm_rep.DRIFT_BUFFER,
            places=8,
        )

        rep_tgt = {
            "SHSE.688001": 0.030,  # ~150sh -> rejected
            "SHSE.688002": 0.050,  # ~249sh -> accepted (>=200, 1sh step)
            "SHSE.600001": 0.030,  # ~149sh -> 100sh
            "SHSE.688004": 0.200,  # held 250sh -> partial trim 150sh rejected
        }
        rep_vols = {"SHSE.688004": 250, "SHSE.688005": 150}
        rep_px = {
            "SHSE.688001": 20.0,
            "SHSE.688002": 20.0,
            "SHSE.600001": 20.0,
            "SHSE.688004": 200.0,
            "SHSE.688005": 200.0,
        }
        rep_sells = dict((s, q) for s, q, _ in gm_rep.plan_replay_sells(rep_tgt, rep_vols, rep_px, nav, drift_buffer=0.01))
        rep_buys = dict((s, q) for s, q, _ in gm_rep.plan_replay_buys(rep_tgt, {}, rep_px, nav, 50_000.0, drift_buffer=0.01))
        self.assertEqual(rep_sells.get("SHSE.688005"), 150)
        self.assertNotIn("SHSE.688004", rep_sells)
        self.assertNotIn("SHSE.688001", rep_buys)
        self.assertGreaterEqual(rep_buys.get("SHSE.688002", 0), 200)
        self.assertLess(rep_buys.get("SHSE.688002", 0), 255)
        self.assertNotEqual(rep_buys["SHSE.688002"] % 100, 0)
        self.assertEqual(rep_buys.get("SHSE.600001"), 100)

    def test_end_to_end_synthetic_archive_backtest_live_signal_and_clis(self) -> None:
        import importlib.util
        import json
        import tempfile
        from pathlib import Path
        from myquant.equities import run_smallcap_ml_backtest
        from test_equities_alternative_strategies import _build_synthetic_archive

        root = Path(__file__).resolve().parents[1]
        for script_rel in (
            "scripts/equities/generate_daily_signals.py",
            "scripts/equities/run_smallcap_ml_backtest.py",
            "scripts/equities/export_goldminer_backtest.py",
        ):
            sp = importlib.util.spec_from_file_location(f"cli_chk_{Path(script_rel).stem}", root / script_rel)
            mod = importlib.util.module_from_spec(sp)
            assert sp is not None and sp.loader is not None
            sp.loader.exec_module(mod)
            self.assertEqual(mod.parse_args([]).allocator, "adaptive_equal_weight", script_rel)

        sig_spec = importlib.util.spec_from_file_location(
            "gen_sig_e2e_test",
            root / "scripts" / "equities" / "generate_daily_signals.py",
        )
        sig_mod = importlib.util.module_from_spec(sig_spec)
        assert sig_spec is not None and sig_spec.loader is not None
        sig_spec.loader.exec_module(sig_mod)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            eq_dir, etf_dir = _build_synthetic_archive(tmp_path, n_t=215, n_s=120, seed=519)
            cfg = SmallCapMLConfig(
                equity_data_dir=eq_dir,
                macro_etf_dir=etf_dir,
                eval_start="2022-09-01",
                is_end="2022-10-01",
                train_window=160,
                n_seeds=1,
                num_threads=2,
                et_n_rounds=10,
                et_min_data_in_leaf=15,
            )
            self.assertEqual(cfg.portfolio_allocator, "adaptive_equal_weight")

            bt_res = run_smallcap_ml_backtest(cfg, verbose=False)
            self.assertIn("target_k", bt_res.daily.columns)
            self.assertEqual(bt_res.equity_weights.shape, (len(bt_res.dates), 120))
            self.assertTrue(np.all(np.isfinite(bt_res.daily["total_return"].to_numpy())))
            self.assertTrue(bool((bt_res.daily["target_k"] >= cfg.adaptive_min_k).all()))

            replay_dir = tmp_path / "live_replay"
            out_df, summary_replay = sig_mod.generate_live_signals(
                cfg,
                output_dir=replay_dir,
                tail_days=215,
                score_days=50,
                verbose=False,
            )
            self.assertFalse(out_df.empty)
            self.assertEqual(summary_replay["portfolio_allocator"], "adaptive_equal_weight")
            self.assertEqual(summary_replay["selection_mode"], "replay_tail")
            self.assertGreaterEqual(summary_replay["target_k"], cfg.adaptive_min_k)
            self.assertGreater(summary_replay["recommended_drift_buffer"], 0.0)
            self.assertTrue((replay_dir / "latest_target_weights.csv").exists())
            summary_disk = json.loads((replay_dir / "latest_signal_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary_disk["target_k"], summary_replay["target_k"])

            acct_csv = tmp_path / "account_state.csv"
            lines = ["as_of_date,portfolio_value,available_cash,symbol,amount,market_value,current_weight,hold_days"]
            for s in bt_res.symbols[:35]:
                lines.append(f"2022-10-20,50000000,5000000,{s},50000,1000000,0.02,4")
            acct_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

            live_dir = tmp_path / "live_acct"
            _, summary_acct = sig_mod.generate_live_signals(
                cfg,
                output_dir=live_dir,
                account_state_csv=acct_csv,
                tail_days=215,
                score_days=50,
                verbose=False,
            )
            self.assertEqual(summary_acct["portfolio_allocator"], "adaptive_equal_weight")
            self.assertEqual(summary_acct["selection_mode"], "real_account_state")
            self.assertGreaterEqual(summary_acct["target_k"], cfg.adaptive_min_k)
            self.assertAlmostEqual(
                summary_acct["recommended_drift_buffer"],
                0.40 / max(summary_acct["target_k"], cfg.adaptive_min_k),
                places=6,
            )


class TestInstitutionalCredibilityFixes(unittest.TestCase):
    def test_qfq_rescaling_invariance_universe_features_and_execution(self) -> None:
        from myquant.equities.adaptive_allocator import simulate_adaptive_equal_weight_backtest
        from myquant.equities.universe import build_causal_liquid_universe

        panel_orig, hetero, extra, dates = _make_synthetic_research_cubes(n_t=120, n_s=45, seed=31)
        rng = np.random.default_rng(310)
        # Add realistic intraday VWAP-to-close spread so neg_vwap_drift_5d is non-degenerate (no 1e-16 zero-tie rank flips)
        panel_orig["amount"] = panel_orig["amount"] * rng.uniform(0.985, 1.015, size=(120, 45)).astype(np.float64)
        panel_orig["val_peg"] = rng.uniform(0.4, 3.0, size=(120, 45)).astype(np.float32)
        extra["pit_bvps"] = rng.uniform(2.0, 9.0, size=(120, 45)).astype(np.float32)
        extra["pit_cash_conv"] = rng.normal(0.9, 0.3, size=(120, 45)).astype(np.float32)
        extra["pit_npm_chg_yoy"] = rng.normal(0.0, 0.04, size=(120, 45)).astype(np.float32)
        extra["pit_prof_streak"] = rng.integers(0, 4, size=(120, 45)).astype(np.float32)

        # Simulate backward qfq adjustment after cumulative splits/dividends (OHLC * 0.37; amount/volume/mv unchanged)
        panel_qfq = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in panel_orig.items()}
        for k in ("open", "high", "low", "close"):
            panel_qfq[k] = panel_qfq[k] * 0.37

        cfg = SmallCapMLConfig(min_close=4.0, use_raw_price_proxy=True)
        u_orig = build_causal_liquid_universe(panel_orig, hetero, extra, dates, cfg)
        u_qfq = build_causal_liquid_universe(panel_qfq, hetero, extra, dates, cfg)

        # 1. Universe masks and estimated raw price MUST be identical under qfq rescaling
        np.testing.assert_array_equal(u_orig.base_liquid, u_qfq.base_liquid)
        np.testing.assert_array_equal(u_orig.smallcap_pool, u_qfq.smallcap_pool)
        np.testing.assert_array_equal(u_orig.tradable_universe, u_qfq.tradable_universe)
        np.testing.assert_allclose(u_orig.raw_price_est, u_qfq.raw_price_est, rtol=1e-6, atol=1e-6)

        # 2. All 84 clean extended features MUST be strictly invariant to qfq rescaling
        X_orig = build_smallcap_feature_tensor(
            panel_orig, hetero, extra, u_orig.base_liquid, u_orig.smallcap_pool, u_orig.pv_mv, feature_set="extended"
        )
        X_qfq = build_smallcap_feature_tensor(
            panel_qfq, hetero, extra, u_qfq.base_liquid, u_qfq.smallcap_pool, u_qfq.pv_mv, feature_set="extended"
        )
        self.assertEqual(X_orig.shape[2], 84)
        np.testing.assert_allclose(X_orig, X_qfq, rtol=1e-5, atol=1e-5, equal_nan=True)

        # 3. Closed-loop execution with raw_price_eval MUST produce identical returns and weights
        score = rng.normal(0.0, 1.0, size=(120, 45))
        adv20 = np.full((120, 45), 40_000_000.0, dtype=np.float64)
        reg_scale = np.ones(120, dtype=np.float64)
        zero_sh = np.zeros(120, dtype=np.float64)
        is_star = np.array([i < 8 for i in range(45)], dtype=bool)
        sim_common = dict(
            traded_eval=panel_orig["traded"],
            amount_eval=panel_orig["amount"],
            vol20_eval=u_orig.vol_20,
            limit_up_open_eval=u_orig.limit_up_open,
            limit_down_open_eval=u_orig.limit_down_open,
            score_eval=score,
            entry_eval=u_orig.tradable_universe,
            adv20_eval=adv20,
            regime_scale_eval=reg_scale,
            sh_ret_eval=zero_sh,
            sw_l1=panel_orig["sw_l1"],
            is_star=is_star,
            min_k=10,
            max_k=25,
            exec_adv_eval=adv20,
            sh_on_eval=zero_sh,
            sh_intra_eval=zero_sh,
            sync_held_age_to_executed=True,
        )
        res_orig = simulate_adaptive_equal_weight_backtest(
            open_eval=panel_orig["open"],
            close_eval=panel_orig["close"],
            raw_price_eval=u_orig.raw_price_est,
            **sim_common,
        )
        res_qfq = simulate_adaptive_equal_weight_backtest(
            open_eval=panel_qfq["open"],
            close_eval=panel_qfq["close"],
            raw_price_eval=u_qfq.raw_price_est,
            **sim_common,
        )
        np.testing.assert_allclose(res_orig["eq_ret"], res_qfq["eq_ret"], atol=1e-10)
        np.testing.assert_allclose(res_orig["equity_weights"], res_qfq["equity_weights"], atol=1e-10)

    def test_target_censoring_delisted_penalty_and_resumption_causality(self) -> None:
        n_t, n_s = 60, 4
        open_p = np.full((n_t, n_s), 10.0, dtype=np.float64)
        traded = np.ones((n_t, n_s), dtype=bool)
        luo = np.zeros((n_t, n_s), dtype=bool)
        ldo = np.zeros((n_t, n_s), dtype=bool)

        # Stock 0: permanently halted/delisted from day 18 onward -> exit at t=10+1+10=21 is permanently untradable
        traded[18:, 0] = False
        # Stock 1: halted on days 20..22, resumes on day 23 at price 7.0 (-30% loss)
        traded[20:23, 1] = False
        open_p[23:, 1] = 7.0
        # Stock 2: locked limit-down on day 21, opens tradable on day 22 at price 8.5 (-15% loss)
        ldo[21, 2] = True
        open_p[22:, 2] = 8.5

        tgt_legacy = build_open_to_open_target(open_p, traded, luo, horizon=10, handle_censoring=False)
        tgt_cens = build_open_to_open_target(
            open_p, traded, luo, horizon=10, limit_down_open=ldo, handle_censoring=True, max_exit_delay=10, censor_loss=-0.35
        )
        # Legacy silently dropped permanently halted stock 0 and halted stock 1 to NaN
        self.assertTrue(np.isnan(tgt_legacy[10, 0]))
        self.assertTrue(np.isnan(tgt_legacy[10, 1]))
        # Censored target assigns -0.35 penalty to delisted stock 0, -0.30 resumption return to stock 1, -0.15 to stock 2
        self.assertAlmostEqual(float(tgt_cens[10, 0]), -0.35, places=6)
        self.assertAlmostEqual(float(tgt_cens[10, 1]), -0.30, places=6)
        self.assertAlmostEqual(float(tgt_cens[10, 2]), -0.15, places=6)
        # Right-edge stock halted within final `max_exit_delay` days remains NaN (sample-end censoring, not delisting)
        self.assertTrue(np.isnan(tgt_cens[48, 0]))

    def test_sample_uniqueness_weights_downweight_overlapping_horizons(self) -> None:
        from myquant.equities.models import gather_causal_training_samples

        rng = np.random.default_rng(88)
        n_t, n_s, n_f = 240, 40, 5
        X = rng.normal(0.0, 1.0, size=(n_t, n_s, n_f)).astype(np.float32)
        mask = np.ones((n_t, n_s), dtype=bool)
        tgt = rng.normal(0.0, 0.08, size=(n_t, n_s))
        vol20 = np.full((n_t, n_s), 0.02, dtype=np.float64)

        p_plain = gather_causal_training_samples(
            X, mask, tgt, vol20, t0=220, embargo=42, train_window=160, stride=15,
            min_train_end=80, min_daily_obs=20, min_groups=5, label_horizon=40, use_uniqueness_weights=False
        )
        p_uniq = gather_causal_training_samples(
            X, mask, tgt, vol20, t0=220, embargo=42, train_window=160, stride=15,
            min_train_end=80, min_daily_obs=20, min_groups=5, label_horizon=40, use_uniqueness_weights=True
        )
        self.assertIsNotNone(p_plain)
        self.assertIsNotNone(p_uniq)
        assert p_plain is not None and p_uniq is not None
        # Overlapping h=40 / stride=15 must have strictly smaller average sample weight than plain decay
        self.assertLess(float(np.mean(p_uniq[3])), float(np.mean(p_plain[3])) * 0.65)

        # Non-overlapping h=10 / stride=15 must have identical weights (uniqueness == 1.0)
        p_nonov_plain = gather_causal_training_samples(
            X, mask, tgt, vol20, t0=220, embargo=12, train_window=160, stride=15,
            min_train_end=80, min_daily_obs=20, min_groups=5, label_horizon=10, use_uniqueness_weights=False
        )
        p_nonov_uniq = gather_causal_training_samples(
            X, mask, tgt, vol20, t0=220, embargo=12, train_window=160, stride=15,
            min_train_end=80, min_daily_obs=20, min_groups=5, label_horizon=10, use_uniqueness_weights=True
        )
        assert p_nonov_plain is not None and p_nonov_uniq is not None
        np.testing.assert_allclose(p_nonov_plain[3], p_nonov_uniq[3], atol=1e-12)

    def test_etf_close_aligned_zero_open_t1_lookahead(self) -> None:
        from pathlib import Path
        import tempfile
        from myquant.equities.macro_shield import (
            DOMESTIC_MACRO_ETFS,
            build_macro_shield,
            build_macro_shield_aligned,
        )

        with tempfile.TemporaryDirectory() as tmp:
            etf_dir_1 = Path(tmp) / "etf1"
            etf_dir_2 = Path(tmp) / "etf2"
            etf_dir_1.mkdir()
            etf_dir_2.mkdir()
            n_t = 90
            dates = pd.date_range("2024-01-02", periods=n_t, freq="B", tz="UTC")
            idx_naive = dates.tz_localize(None)
            rng = np.random.default_rng(77)

            for code in DOMESTIC_MACRO_ETFS:
                r = rng.normal(0.0002, 0.004, size=n_t)
                nav = np.cumprod(1.0 + r)
                mc = 100.0 * nav
                mo = np.concatenate([[mc[0]], mc[:-1] * (1.0 + rng.normal(0.0, 0.001, size=n_t - 1))])
                df1 = pd.DataFrame(
                    {"date": idx_naive, "tr_ret": r, "tr_nav": nav, "unit_nav": nav, "mkt_open": mo, "mkt_close": mc, "premium_pct": 0.0}
                )
                df2 = df1.copy()
                # Shock ONLY day 75 open (t+1 relative to day 74)
                df2.loc[75, "mkt_open"] = float(df2.loc[75, "mkt_open"]) * 1.12
                df1.to_parquet(etf_dir_1 / f"{code}.parquet", index=False)
                df2.to_parquet(etf_dir_2 / f"{code}.parquet", index=False)

            cfg1 = SmallCapMLConfig(macro_etf_dir=etf_dir_1, shield_pool="money_market_only", shield_exec="market_open")
            cfg2 = SmallCapMLConfig(macro_etf_dir=etf_dir_2, shield_pool="money_market_only", shield_exec="market_open")

            # Legacy open-to-open shield leaked day-75 open back onto day 74
            leg1, _, _ = build_macro_shield(dates, cfg1)
            leg2, _, _ = build_macro_shield(dates, cfg2)
            self.assertNotAlmostEqual(float(leg1[74]), float(leg2[74]), places=4)

            # Close-aligned shield MUST NOT change day <= 74 when day 75 open is shocked
            cc1, on1, in1, _, _ = build_macro_shield_aligned(dates, cfg1)
            cc2, on2, in2, _, _ = build_macro_shield_aligned(dates, cfg2)
            np.testing.assert_allclose(cc1[:75], cc2[:75], atol=1e-12)
            np.testing.assert_allclose(on1[:75], on2[:75], atol=1e-12)
            np.testing.assert_allclose(in1[:75], in2[:75], atol=1e-12)

    def test_parsimonious_preset_and_held_age_execution_sync(self) -> None:
        from myquant.equities.adaptive_allocator import simulate_adaptive_equal_weight_backtest

        p_cfg = SmallCapMLConfig.parsimonious_production()
        self.assertEqual(p_cfg.bear_regime_mode, "off")
        self.assertEqual(p_cfg.liquidity_regime_mode, "off")
        self.assertEqual(p_cfg.april_scale, 1.0)
        self.assertEqual(p_cfg.shield_pool, "money_market_only")
        self.assertAlmostEqual(p_cfg.slippage_bps, 15.0)
        self.assertAlmostEqual(p_cfg.impact_coeff, 0.25)
        self.assertAlmostEqual(p_cfg.max_adv_pct, 0.02)
        self.assertTrue(p_cfg.use_sample_uniqueness)
        self.assertTrue(p_cfg.handle_target_censoring)
        self.assertTrue(p_cfg.use_lagged_exec_adv)
        self.assertTrue(p_cfg.use_aligned_etf_timeline)

        # Verify sync_held_age_to_executed=True keeps simulation clean when limit-up blocks entry and bear flattens
        rng = np.random.default_rng(91)
        n_t, n_s = 35, 30
        close_p = 10.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.015, size=(n_t, n_s)), axis=0)
        open_p = np.vstack([close_p[:1], close_p[:-1]])
        traded = np.ones((n_t, n_s), dtype=bool)
        amt = np.full((n_t, n_s), 50_000_000.0, dtype=np.float64)
        vol20 = np.full((n_t, n_s), 0.025, dtype=np.float64)
        lu_open = np.zeros((n_t, n_s), dtype=bool)
        ld_open = np.zeros((n_t, n_s), dtype=bool)
        lu_open[1:5, 0] = True  # Top-scored stock 0 cannot be bought on days 1..4
        score = np.tile(np.linspace(2.0, -2.0, n_s), (n_t, 1))
        # On day 6 stock 0 drops to the very bottom of scores: since it was NEVER filled on days 1..4
        # (and suppose day 5 was bear flat), synced held_age must NOT force-hold it via min_hold_days!
        regime_scale = np.ones(n_t, dtype=np.float64)
        regime_scale[4:6] = 0.0
        score[6:, 0] = -9.0

        out = simulate_adaptive_equal_weight_backtest(
            open_eval=open_p,
            close_eval=close_p,
            traded_eval=traded,
            amount_eval=amt,
            vol20_eval=vol20,
            limit_up_open_eval=lu_open,
            limit_down_open_eval=ld_open,
            score_eval=score,
            entry_eval=traded,
            adv20_eval=amt,
            regime_scale_eval=regime_scale,
            sh_ret_eval=np.zeros(n_t),
            sw_l1=np.array([f"I_{i % 6}" for i in range(n_s)]),
            is_star=np.zeros(n_s, dtype=bool),
            min_k=10,
            max_k=20,
            min_hold_days=10,
            sync_held_age_to_executed=True,
        )
        # Because stock 0 was never filled before day 6, weight on day 6 must be 0.0 (no phantom min_hold lock!)
        self.assertAlmostEqual(float(out["equity_weights"][6, 0]), 0.0, places=8)


if __name__ == "__main__":
    unittest.main()

