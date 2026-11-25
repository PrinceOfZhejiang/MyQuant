"""Unit tests for MarketPanel, signal operators, execution engine, portfolio, and factor eval."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from myquant.alphas import (
    MultiMATrendAlpha,
    OpenCloseMeanRevAlpha,
    VolumeCLVReversalAlpha,
)
from myquant.engine import BaseAlpha, SimConfig, build_rebalance_mask
from myquant.factor_eval import evaluate_factor
from myquant.metrics import compare_results, equal_weight_benchmark
from myquant.panel import MarketPanel
from myquant.portfolio import MultiAlphaPortfolio
from myquant.signals import cs_neutralize, cs_quantile_basket, cs_zscore, safe_div, ts_rolling_mean


def _make_synthetic_market(
    n_days: int = 260,
    n_symbols: int = 12,
    *,
    tz_offset_hours: int = 0,
    suffix: str = "",
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-03", periods=n_days, freq="B", tz="UTC") + pd.Timedelta(hours=tz_offset_hours)
    dfs: dict[str, pd.DataFrame] = {}
    for j in range(n_symbols):
        sigma = 0.01 + 0.004 * (j % 4)
        rets = rng.normal(0.0005, sigma, size=n_days)
        close = 50.0 * np.cumprod(1.0 + rets)
        open_px = close * (1.0 + rng.normal(0.0, 0.003, size=n_days))
        high = np.maximum(open_px, close) * (1.0 + np.abs(rng.normal(0.0, 0.005, size=n_days)))
        low = np.minimum(open_px, close) * (1.0 - np.abs(rng.normal(0.0, 0.005, size=n_days)))
        vol = rng.uniform(1e5, 5e6, size=n_days)

        start_idx = 60 if j == n_symbols - 1 else 0
        df = pd.DataFrame(
            {
                "open": open_px[start_idx:],
                "high": high[start_idx:],
                "low": low[start_idx:],
                "close": close[start_idx:],
                "volume": vol[start_idx:],
            },
            index=dates[start_idx:],
        )
        df.index.name = "datetime"
        sym = f"{600000 + j:06d}{suffix}" if suffix else f"SYM{j:02d}"
        dfs[sym] = df
    return dfs


class _ConstantAlpha(BaseAlpha):
    def __init__(self, values: np.ndarray, name: str = "ConstantAlpha") -> None:
        self._values = values
        self.name = name

    def compute_forecasts(self, panel: MarketPanel) -> np.ndarray:
        return self._values


class TestQuantFramework(unittest.TestCase):
    def test_panel_normalizes_yfinance_offset_and_blocks_backfill(self) -> None:
        dfs = _make_synthetic_market(n_days=120, n_symbols=4, tz_offset_hours=5)
        panel = MarketPanel.from_ticker_dfs(dfs)

        self.assertEqual(panel.dates[0].hour, 0)
        self.assertEqual(str(panel.dates.tz), "UTC")
        self.assertTrue(np.isnan(panel.close[0, 3]))
        self.assertFalse(panel.eligible[0, 3])
        self.assertTrue(panel.eligible[80, 3])

    def test_panel_marks_zero_price_bars_ineligible(self) -> None:
        dfs = _make_synthetic_market(n_days=80, n_symbols=2)
        dfs["SYM00"].iloc[40, dfs["SYM00"].columns.get_loc("close")] = 0.0
        dfs["SYM00"].iloc[40, dfs["SYM00"].columns.get_loc("volume")] = 0.0

        panel = MarketPanel.from_ticker_dfs(dfs, require_positive_volume=True)
        self.assertFalse(panel.traded[40, 0])
        self.assertFalse(panel.eligible[40, 0])
        self.assertGreater(panel.close[40, 0], 0.0)
        self.assertAlmostEqual(panel.returns[40, 0], 0.0)

    def test_signal_operators_handle_nan_and_zero_division(self) -> None:
        a = np.array([[1.0, 2.0, 3.0, np.nan], [10.0, 20.0, 30.0, 40.0]])
        b = np.array([[1.0, 0.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0]])
        div = safe_div(a, b)
        self.assertTrue(np.isnan(div[0, 1]))
        self.assertTrue(np.isnan(div[0, 3]))

        z = cs_zscore(a)
        self.assertAlmostEqual(float(np.nanmean(z[0])), 0.0, places=6)
        self.assertTrue(np.isnan(z[0, 3]))

        basket = cs_quantile_basket(a, long_q=0.25, short_q=0.25)
        self.assertEqual(basket[1, 3], 1.0)
        self.assertEqual(basket[1, 0], -1.0)
        self.assertEqual(basket[1, 1], 0.0)

        rm = ts_rolling_mean(np.array([[1.0], [2.0], [3.0]]), window=2)
        self.assertTrue(np.isnan(rm[0, 0]))
        self.assertAlmostEqual(rm[2, 0], 2.5)

        neut = cs_neutralize(
            np.array([[10.0, 20.0, 100.0, 200.0]]),
            groups=["Bank", "Bank", "Tech", "Tech"],
        )
        self.assertAlmostEqual(float(neut[0, 0]), -5.0)
        self.assertAlmostEqual(float(neut[0, 1]), 5.0)
        self.assertAlmostEqual(float(neut[0, 2]), -50.0)
        self.assertAlmostEqual(float(neut[0, 3]), 50.0)

    def test_causal_pnl_and_transaction_cost_deduction(self) -> None:
        dates = pd.date_range("2024-01-02", periods=25, freq="B", tz="UTC")
        prices = np.linspace(100.0, 124.0, 25)
        df = pd.DataFrame(
            {"open": prices, "high": prices + 1, "low": prices - 1, "close": prices, "volume": 1e6},
            index=dates,
        )
        panel = MarketPanel.from_ticker_dfs({"AAA": df}, vol_window=5)
        signal = np.ones((panel.n_dates, 1), dtype=np.float64)

        cfg_free = SimConfig(
            initial_capital=10_000.0,
            use_instrument_vol_target=False,
            use_strategy_vol_target=False,
            commission_bps=0.0,
        )
        cfg_cost = SimConfig(
            initial_capital=10_000.0,
            use_instrument_vol_target=False,
            use_strategy_vol_target=False,
            commission_bps=10.0,
            slippage_bps=5.0,
        )
        res_free = _ConstantAlpha(signal).run(panel, cfg_free)
        res_cost = _ConstantAlpha(signal).run(panel, cfg_cost)

        self.assertGreater(res_free.metrics["ending_capital"], res_cost.metrics["ending_capital"])
        self.assertGreater(res_cost.metrics["total_cost_pct"], 0.0)
        first_active = int(np.argmax(panel.eligible[:, 0]))
        self.assertAlmostEqual(res_free.portfolio["gross_pnl"].iloc[first_active], 0.0)

    def test_next_open_execution_excludes_overnight_gap_on_entry(self) -> None:
        dates = pd.date_range("2024-01-02", periods=12, freq="B", tz="UTC")
        # Flat at 10.0 until day 8, then overnight gap to 12.0 at open[8] and close[8]=12.6.
        open_px = np.full(12, 10.0)
        close_px = np.full(12, 10.0)
        close_px[:7] = [10.0, 10.1, 9.9, 10.2, 9.8, 10.0, 10.0]
        open_px[:7] = close_px[:7]
        open_px[8] = 12.0
        close_px[8] = 12.6
        open_px[9:] = 12.6
        close_px[9:] = 12.6

        df = pd.DataFrame(
            {
                "open": open_px,
                "high": np.maximum(open_px, close_px),
                "low": np.minimum(open_px, close_px),
                "close": close_px,
                "volume": 1e6,
            },
            index=dates,
        )
        panel = MarketPanel.from_ticker_dfs({"600000.SH": df}, vol_window=5, detect_price_limits=False)
        sig = np.zeros((12, 1), dtype=np.float64)
        sig[7:, 0] = 1.0  # Signal first fires at close[7]; must enter at open[8]=12.0.

        cfg = SimConfig(
            initial_capital=12_000.0,
            use_instrument_vol_target=False,
            use_strategy_vol_target=False,
            allow_short=False,
            execution_price="next_open",
        )
        res = _ConstantAlpha(sig).run(panel, cfg)
        # Enters 1000 shares at open[8]=12.0 and earns only intraday +0.6/share = +600 (NOT overnight gap).
        self.assertAlmostEqual(res.units[8, 0], 1000.0, places=5)
        self.assertAlmostEqual(res.portfolio["gross_pnl"].iloc[8], 600.0, places=5)
        self.assertAlmostEqual(res.portfolio["capital"].iloc[8], 12_600.0, places=5)

    def test_suspension_and_limit_locks_preserve_positions(self) -> None:
        dates = pd.date_range("2024-01-02", periods=15, freq="B", tz="UTC")
        px = np.array([10.0, 10.1, 9.9, 10.2, 9.8, 10.0, 10.0, 10.0, 10.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0])
        vol = np.full(15, 1e6)
        # Day 8: suspended (volume=0). Day 9: opens at -10% limit-down (9.0 vs prev close 10.0).
        vol[8] = 0.0

        df = pd.DataFrame({"open": px, "high": px, "low": px, "close": px, "volume": vol}, index=dates)
        panel = MarketPanel.from_ticker_dfs(
            {"600000.SH": df},
            vol_window=5,
            require_positive_volume=True,
            detect_price_limits=True,
        )
        sig = np.zeros((15, 1), dtype=np.float64)
        sig[6, 0] = 1.0  # Enter at open[7]=10.0, then request exit at close[7] and close[8].

        cfg = SimConfig(
            initial_capital=10_000.0,
            use_instrument_vol_target=False,
            use_strategy_vol_target=False,
            allow_short=False,
            execution_price="next_open",
            lock_suspended=True,
            enforce_price_limits=True,
            lot_size=100,
        )
        res = _ConstantAlpha(sig).run(panel, cfg)
        self.assertEqual(res.units[7, 0], 1000.0)
        # Day 8 suspended: cannot sell.
        self.assertEqual(res.units[8, 0], 1000.0)
        # Day 9 opened at -10% limit-down: still cannot sell.
        self.assertTrue(panel.limit_down_open[9, 0])
        self.assertEqual(res.units[9, 0], 1000.0)
        # Day 10 normal trading: exits completely.
        self.assertEqual(res.units[10, 0], 0.0)

    def test_weekly_rebalance_and_buffer_reduce_turnover(self) -> None:
        dfs = _make_synthetic_market(n_days=220, n_symbols=10, suffix=".SH")
        panel = MarketPanel.from_ticker_dfs(dfs, require_positive_volume=True)

        cfg_daily = SimConfig(allow_short=False, max_leverage=1.0, rebalance_freq="daily")
        cfg_weekly = SimConfig(
            allow_short=False,
            max_leverage=1.0,
            rebalance_freq="weekly",
            rebalance_buffer=0.01,
        )
        res_daily = OpenCloseMeanRevAlpha().run(panel, cfg_daily)
        res_weekly = OpenCloseMeanRevAlpha().run(panel, cfg_weekly)

        self.assertLess(res_weekly.metrics["avg_daily_turnover"], res_daily.metrics["avg_daily_turnover"])
        rebal_mask = build_rebalance_mask(panel.dates, "weekly")
        self.assertLess(int(rebal_mask.sum()), panel.n_dates // 3)

    def test_lot_size_and_adv_cap(self) -> None:
        dates = pd.date_range("2024-01-02", periods=15, freq="B", tz="UTC")
        px = np.array([10.0, 10.1, 9.9, 10.2, 9.8, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
        vol = np.full(15, 2000.0)  # Daily amount = 20,000; 5% ADV cap = 1,000 notional = 100 shares max.
        df = pd.DataFrame({"open": px, "high": px, "low": px, "close": px, "volume": vol}, index=dates)
        panel = MarketPanel.from_ticker_dfs({"600001.SH": df}, vol_window=5, detect_price_limits=False)
        sig = np.ones((15, 1), dtype=np.float64)

        cfg = SimConfig(
            initial_capital=100_000.0,
            use_instrument_vol_target=False,
            use_strategy_vol_target=False,
            allow_short=False,
            lot_size=100,
            max_adv_pct=0.05,
        )
        res = _ConstantAlpha(sig).run(panel, cfg)
        first_active = int(np.argmax(panel.eligible[:, 0]))
        self.assertEqual(res.units[first_active, 0], 100.0)

    def test_multi_alpha_portfolio_and_benchmark_metrics(self) -> None:
        dfs = _make_synthetic_market(n_days=260, n_symbols=12, suffix=".SH")
        panel = MarketPanel.from_ticker_dfs(dfs, require_positive_volume=True)

        alphas = [
            VolumeCLVReversalAlpha(short_q=0.0),
            OpenCloseMeanRevAlpha(),
            MultiMATrendAlpha(),
        ]
        cfg = SimConfig.a_share_realistic(initial_capital=1_000_000.0)
        portfolio = MultiAlphaPortfolio(alphas, strategy_weights=[0.4, 0.3, 0.3])
        port_res, sub_results = portfolio.run(panel, cfg)

        bench = equal_weight_benchmark(panel)
        table = compare_results([*sub_results, port_res], benchmark_returns=bench, trading_days_per_year=242)
        self.assertEqual(len(table), 4)
        self.assertIn("info_ratio", table.columns)
        self.assertIn("excess_cagr", table.columns)
        self.assertGreaterEqual(float(np.min(port_res.units)), -1e-12)
        self.assertLessEqual(float(port_res.portfolio["leverage"].max()), 1.0 + 1e-4)

    def test_factor_evaluation_detects_predictive_signal(self) -> None:
        dfs = _make_synthetic_market(n_days=160, n_symbols=25, seed=7)
        panel = MarketPanel.from_ticker_dfs(dfs, vol_window=10)

        # Construct a noisy forward-looking oracle purely to validate IC & quantile ranking math.
        rng = np.random.default_rng(123)
        oracle = np.zeros_like(panel.close)
        oracle[:-5] = (panel.close[5:] / panel.close[:-5] - 1.0) + rng.normal(0.0, 0.01, size=panel.close[:-5].shape)

        report = evaluate_factor(panel, oracle, name="OracleFactor", horizons=(1, 5), n_quantiles=5, execution_price="close")
        self.assertGreater(report.ic_summary.loc[5, "ic_mean"], 0.4)
        self.assertGreater(
            report.quantile_summary.loc["Q5", "mean_ret"],
            report.quantile_summary.loc["Q1", "mean_ret"],
        )


if __name__ == "__main__":
    unittest.main()
