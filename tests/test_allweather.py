"""Unit tests for the pure-domestic A-share All-Weather strategy and ETF connectors."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from myquant.a_share_data import fetch_etf_nav_history
from myquant.alphas.a_share_allweather import (
    AllWeatherConfig,
    build_allweather_asset_weights,
    build_hysteresis_equity_weights,
    compute_rolling_mvo_weights,
    extract_latest_portfolio_plan,
    neutralize_industry_size,
    simulate_allweather_portfolio,
)


class TestAllWeatherStrategy(unittest.TestCase):
    def test_fwl_industry_size_neutralization_removes_sector_and_size_exposure(self) -> None:
        rng = np.random.default_rng(42)
        n_t, n_s = 10, 60
        sw_l1 = np.array([f"IND_{i % 3}" for i in range(n_s)])
        log_mv = rng.normal(22.0, 1.2, size=(n_t, n_s))
        sector_bias = np.array([0.0 if g == "IND_0" else 2.5 if g == "IND_1" else -2.0 for g in sw_l1])
        raw = sector_bias[None, :] + 1.8 * log_mv + rng.normal(0.0, 0.5, size=(n_t, n_s))
        mask = np.ones((n_t, n_s), dtype=bool)

        neu = neutralize_industry_size(raw, sw_l1, log_mv, mask)
        for t in range(n_t):
            # Industry means and log-MV correlation must collapse to near-zero (allowing tiny clip=3.5 residual).
            for g in ("IND_0", "IND_1", "IND_2"):
                self.assertLess(abs(float(np.mean(neu[t, sw_l1 == g]))), 0.03)
            corr = float(np.corrcoef(neu[t], log_mv[t])[0, 1])
            self.assertLess(abs(corr), 0.03)

    def test_rolling_mvo_weights_are_strictly_causal_with_lag(self) -> None:
        rng = np.random.default_rng(7)
        ic_base = rng.normal(0.04, 0.03, size=(160, 5))
        ic_mut = ic_base.copy()
        # Mutate rows inside the lag window and future relative to t = 120 (lag = 12 -> uses <= 108).
        ic_mut[109:] = -0.99

        w_base = compute_rolling_mvo_weights(ic_base, window=100, halflife=50, lag_days=12)
        w_mut = compute_rolling_mvo_weights(ic_mut, window=100, halflife=50, lag_days=12)

        np.testing.assert_allclose(w_base[:121], w_mut[:121], atol=1e-12)
        self.assertTrue(np.allclose(np.sum(w_base, axis=1), 1.0, atol=1e-10))
        self.assertTrue(np.all(w_base >= 0.08 - 1e-10))

    def test_hysteresis_buffer_reduces_churn_and_respects_industry_cap(self) -> None:
        dates = pd.date_range("2024-01-01", periods=15, freq="B", tz="UTC")
        n_t, n_s = len(dates), 20
        sw_l1 = np.array(["TECH"] * 10 + ["FIN"] * 5 + ["CONS"] * 5)
        univ = np.ones((n_t, n_s), dtype=bool)
        scores = np.tile(np.arange(n_s, 0, -1, dtype=np.float64), (n_t, 1))
        # Swap rank 5 and rank 6 slightly on week 2 (inside buffer=10 -> should NOT churn).
        scores[5:, 4] = 14.5
        scores[5:, 5] = 15.5

        cfg_no_buf = AllWeatherConfig(top_k=6, hold_buffer_k=6, max_ind_weight=0.50, max_stock_weight=0.30)
        cfg_buf = AllWeatherConfig(top_k=6, hold_buffer_k=12, max_ind_weight=0.50, max_stock_weight=0.30)

        w_no_buf = build_hysteresis_equity_weights(scores, univ, dates, sw_l1, cfg_no_buf)
        w_buf = build_hysteresis_equity_weights(scores, univ, dates, sw_l1, cfg_buf)

        # Industry cap <= 0.50 must hold on every rebalance day.
        tech_weight = np.sum(w_buf[:, sw_l1 == "TECH"], axis=1)
        self.assertTrue(np.all(tech_weight <= 0.50 + 1e-9))
        # Buffered portfolio must not churn unnecessarily when ranks stay inside buffer.
        self.assertLessEqual(
            float(np.sum(np.abs(np.diff(w_buf, axis=0)))),
            float(np.sum(np.abs(np.diff(w_no_buf, axis=0)))) + 1e-12,
        )

    def test_allweather_simulator_is_long_only_unlevered_and_causal(self) -> None:
        dates = pd.date_range("2023-01-02", periods=120, freq="B", tz="UTC")
        rng = np.random.default_rng(123)
        ret_base = pd.DataFrame(
            {
                "A_Equity": rng.normal(0.0005, 0.012, size=len(dates)),
                "511260.SH": rng.normal(0.00015, 0.0015, size=len(dates)),
                "518880.SH": rng.normal(0.0003, 0.008, size=len(dates)),
            },
            index=dates,
        )
        db_base = pd.Series(1.0, index=dates)
        db_base.iloc[60:80] = 0.5

        cfg = AllWeatherConfig.preset("T2")
        tw_base, freq = build_allweather_asset_weights(ret_base, db_base, cfg)
        perf_base, rw_base = simulate_allweather_portfolio(ret_base, tw_base, rebal_freq=freq, cfg=cfg)

        # Strictly long-only and unlevered.
        self.assertTrue(np.all(rw_base.to_numpy() >= -1e-12))
        self.assertTrue(np.all(perf_df_ge := perf_base["gross_exposure"].to_numpy() <= 1.0 + 1e-9))
        self.assertTrue(np.all(perf_df_ge >= 0.99 - 1e-9))

        # Mutate returns after t = 80 -> prefix [0..80] must be bit-for-bit identical (causal!).
        ret_mut = ret_base.copy()
        ret_mut.iloc[81:] = -0.20
        tw_mut, _ = build_allweather_asset_weights(ret_mut, db_base, cfg)
        perf_mut, _ = simulate_allweather_portfolio(ret_mut, tw_mut, rebal_freq=freq, cfg=cfg)
        np.testing.assert_allclose(
            perf_base["capital_return"].iloc[:81].to_numpy(),
            perf_mut["capital_return"].iloc[:81].to_numpy(),
            atol=1e-12,
        )

    def test_extract_latest_portfolio_plan_outputs_actionable_lots(self) -> None:
        asset_plan, stock_plan = extract_latest_portfolio_plan(
            signal_date=pd.Timestamp("2026-11-25", tz="UTC"),
            symbols=["600519.SH", "000001.SZ"],
            names=["贵州茅台", "平安银行"],
            sw_l1=np.array(["食品饮料", "银行"]),
            latest_scores=np.array([1.2, 2.1]),
            latest_equity_weights=np.array([0.5, 0.5]),
            latest_close=np.array([1400.0, 12.0]),
            latest_asset_weights=pd.Series({"A_Equity": 0.25, "511260.SH": 0.60, "518880.SH": 0.15}),
            etf_latest_prices={"511260.SH": 115.0, "518880.SH": 6.0},
            total_capital=1_000_000.0,
        )
        self.assertEqual(len(asset_plan), 3)
        self.assertEqual(len(stock_plan), 2)
        self.assertEqual(stock_plan.iloc[0]["symbol"], "000001.SZ")
        self.assertTrue((stock_plan["suggested_shares"] % 100 == 0).all())

    @patch("myquant.a_share_data.ak.fund_etf_hist_sina")
    @patch("myquant.a_share_data.ak.fund_exchange_nav_hist_em")
    def test_fetch_etf_nav_history_normalizes_total_return(
        self,
        mock_nav: MagicMock,
        mock_mkt: MagicMock,
    ) -> None:
        mock_nav.return_value = pd.DataFrame(
            {
                "净值日期": ["2024-01-02", "2024-01-03"],
                "单位净值": [100.0, 101.0],
                "累计净值": [110.0, 111.0],
                "日增长率": [0.0, 1.0],
            }
        )
        mock_mkt.return_value = pd.DataFrame(
            {
                "date": ["2024-01-02", "2024-01-03"],
                "open": [100.1, 101.0],
                "close": [100.2, 101.2],
                "volume": [100000.0, 120000.0],
            }
        )
        df = fetch_etf_nav_history("511260.SH")
        self.assertEqual(str(df.index.tz), "UTC")
        self.assertAlmostEqual(float(df["tr_nav"].iloc[-1]), 1.01, places=6)
        self.assertAlmostEqual(float(df["premium_pct"].iloc[0]), 0.002, places=6)


if __name__ == "__main__":
    unittest.main()
