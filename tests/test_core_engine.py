"""Unit tests for myquant.core backtest engine and data normalization."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import myquant
from myquant.core import (
    PROJECT_ROOT,
    MarketPanel,
    SimConfig,
    compute_metrics,
    cs_rank,
    evaluate_factor,
    normalize_ohlcv,
    simulate_exposures,
    ts_shift,
)


def _make_synthetic_panel(n_days: int = 80, n_assets: int = 12, seed: int = 42) -> MarketPanel:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-03", periods=n_days, freq="B", tz="UTC")
    dfs: dict[str, pd.DataFrame] = {}
    for i in range(n_assets):
        rets = rng.normal(0.0005, 0.018, size=n_days)
        close = 10.0 * np.cumprod(1.0 + rets)
        open_p = np.concatenate([[close[0]], close[:-1] * (1.0 + rng.normal(0.0, 0.004, size=n_days - 1))])
        high = np.maximum(open_p, close) * 1.01
        low = np.minimum(open_p, close) * 0.99
        vol = rng.uniform(1e6, 5e6, size=n_days)
        amt = close * vol
        dfs[f"{600000 + i:06d}.SH"] = pd.DataFrame(
            {"open": open_p, "high": high, "low": low, "close": close, "volume": vol, "amount": amt},
            index=dates,
        )
    return MarketPanel.from_ticker_dfs(dfs)


class TestCoreAndPackageLayout(unittest.TestCase):
    def test_project_root_and_clean_namespaces(self) -> None:
        self.assertTrue((PROJECT_ROOT / "pyproject.toml").exists())
        self.assertTrue(hasattr(myquant, "core"))
        self.assertTrue(hasattr(myquant, "equities"))
        # Legacy and removed modules must not linger
        self.assertIsNone(importlib.util.find_spec("myquant.futures"))
        self.assertIsNone(importlib.util.find_spec("myquant.alphas"))
        self.assertIsNone(importlib.util.find_spec("myquant.portfolio"))

    def test_normalize_ohlcv_deduplicates_and_utc(self) -> None:
        idx = pd.to_datetime(["2024-01-03", "2024-01-02", "2024-01-03"])
        raw = pd.DataFrame(
            {
                "Open": [10.0, 9.5, 10.2],
                "High": [10.5, 10.0, 10.8],
                "Low": [9.8, 9.2, 10.0],
                "Close": [10.1, 9.9, 10.6],
                "Volume": [1000.0, 900.0, 1100.0],
            },
            index=idx,
        )
        out = normalize_ohlcv(raw)
        self.assertEqual(len(out), 2)
        self.assertTrue(out.index.is_monotonic_increasing)
        self.assertEqual(str(out.index.tz), "UTC")
        self.assertAlmostEqual(float(out.iloc[-1]["close"]), 10.6)

    def test_simulate_exposures_next_open_realistic(self) -> None:
        panel = _make_synthetic_panel(n_days=60, n_assets=10)
        weights = np.full((panel.n_dates, panel.n_symbols), 1.0 / panel.n_symbols, dtype=np.float64)
        cfg = SimConfig(
            initial_capital=1_000_000.0,
            use_instrument_vol_target=False,
            use_strategy_vol_target=False,
            max_leverage=1.0,
            allow_short=False,
            execution_price="next_open",
            rebalance_freq="daily",
            rebalance_buffer=0.025,
            lock_suspended=True,
            enforce_price_limits=True,
            lot_size=100,
            max_adv_pct=0.05,
            commission_bps=2.5,
            slippage_bps=8.0,
            stamp_duty_bps=5.0,
            trading_days_per_year=242,
        )
        res = simulate_exposures(panel, weights, cfg, name="eq_test")
        self.assertEqual(len(res.portfolio), panel.n_dates)
        self.assertTrue(np.all(np.isfinite(res.portfolio["capital"].to_numpy())))
        self.assertTrue(np.all(res.portfolio["leverage"].to_numpy() <= 1.01))
        metrics = compute_metrics(res.portfolio, trading_days_per_year=242)
        self.assertIn("sharpe", metrics)
        self.assertIn("max_drawdown", metrics)

    def test_factor_eval_and_signals(self) -> None:
        panel = _make_synthetic_panel(n_days=70, n_assets=15)
        rev_signal = -(panel.close / np.where(ts_shift(panel.close, 5) > 0, ts_shift(panel.close, 5), np.nan) - 1.0)
        rk = cs_rank(rev_signal, pct=True)
        self.assertEqual(rk.shape, panel.close.shape)
        report = evaluate_factor(panel, rev_signal, horizons=(1, 5), n_quantiles=3, name="rev5")
        self.assertEqual(list(report.ic_summary.index), [1, 5])

    def test_suspended_bar_no_fake_overnight_gap(self) -> None:
        dates = pd.date_range("2024-01-02", periods=4, freq="B", tz="UTC")
        df_a = pd.DataFrame(
            {
                "open": [10.0, 11.0, 11.2],
                "high": [11.2, 11.5, 11.5],
                "low": [9.8, 10.8, 11.0],
                "close": [11.0, 11.2, 11.4],
                "volume": [1e6, 1e6, 1e6],
            },
            index=dates[[0, 2, 3]],  # Suspended on day 1
        )
        df_b = pd.DataFrame(
            {
                "open": [20.0, 20.0, 20.0, 20.0],
                "high": [20.5, 20.5, 20.5, 20.5],
                "low": [19.5, 19.5, 19.5, 19.5],
                "close": [20.0, 20.0, 20.0, 20.0],
                "volume": [1e6, 1e6, 1e6, 1e6],
            },
            index=dates,
        )
        panel = MarketPanel.from_ticker_dfs({"600001.SH": df_a, "600002.SH": df_b})
        # On suspended day 1, stock A open/high/low must be flat at previous close (11.0), not stale open (10.0).
        self.assertFalse(bool(panel.traded[1, 0]))
        self.assertAlmostEqual(float(panel.open[1, 0]), 11.0)
        self.assertAlmostEqual(float(panel.high[1, 0]), 11.0)
        self.assertAlmostEqual(float(panel.low[1, 0]), 11.0)
        self.assertAlmostEqual(float(panel.close[1, 0]), 11.0)

        # Even if a pre-saved panel has stale open != close on a suspended bar, engine must produce zero gap PnL.
        corrupted_open = panel.open.copy()
        corrupted_open[2, 0] = 5.0  # Fake stale open on day 2
        corrupted_traded = panel.traded.copy()
        corrupted_traded[2, 0] = False
        corrupted_close = panel.close.copy()
        corrupted_close[2, 0] = corrupted_close[1, 0]
        corrupted_elig = np.ones_like(panel.eligible, dtype=bool)
        bad_panel = MarketPanel(
            dates=panel.dates,
            symbols=panel.symbols,
            open=corrupted_open,
            high=panel.high,
            low=panel.low,
            close=corrupted_close,
            volume=panel.volume,
            amount=panel.amount,
            returns=panel.returns,
            volatility=np.full_like(panel.close, 0.02),
            traded=corrupted_traded,
            eligible=corrupted_elig,
            limit_up=np.zeros_like(panel.limit_up),
            limit_down=np.zeros_like(panel.limit_down),
            limit_up_open=np.zeros_like(panel.limit_up_open),
            limit_down_open=np.zeros_like(panel.limit_down_open),
        )
        # Hold stock A from day 1 onward, then suspend on day 2.
        bad_panel_traded = bad_panel.traded.copy()
        bad_panel_traded[1, 0] = True
        bad_panel = MarketPanel(**{**bad_panel.__dict__, "traded": bad_panel_traded})
        w = np.zeros((4, 2), dtype=np.float64)
        w[:, 0] = 1.0
        cfg = SimConfig(
            initial_capital=100_000.0,
            use_instrument_vol_target=False,
            use_strategy_vol_target=False,
            max_leverage=1.0,
            allow_short=False,
            execution_price="next_open",
            rebalance_freq="daily",
            lock_suspended=True,
        )
        res = simulate_exposures(bad_panel, w, cfg, name="susp_test")
        self.assertAlmostEqual(float(res.portfolio["gross_pnl"].iloc[2]), 0.0, places=6)

    def test_close_mode_day0_cost_accounting_and_metrics(self) -> None:
        dates = pd.date_range("2024-01-02", periods=5, freq="B", tz="UTC")
        df = pd.DataFrame(
            {"open": [10.0] * 5, "high": [10.0] * 5, "low": [10.0] * 5, "close": [10.0] * 5, "volume": [1e6] * 5},
            index=dates,
        )
        panel = MarketPanel.from_ticker_dfs({"600001.SH": df})
        panel = MarketPanel(**{**panel.__dict__, "eligible": np.ones_like(panel.eligible, dtype=bool)})
        w = np.ones((5, 1), dtype=np.float64)
        cfg = SimConfig(
            initial_capital=100_000.0,
            use_instrument_vol_target=False,
            use_strategy_vol_target=False,
            allow_short=False,
            execution_price="close",
            commission_bps=10.0,
        )
        res = simulate_exposures(panel, w, cfg, name="close_cost")
        self.assertAlmostEqual(float(res.portfolio["capital_return"].iloc[0]), -0.001, places=8)
        comp = float(np.prod(1.0 + res.portfolio["capital_return"].to_numpy()))
        self.assertAlmostEqual(comp, float(res.portfolio["capital"].iloc[-1]) / 100_000.0, places=8)
        metrics = compute_metrics(res.portfolio)
        expected_tot = float(res.portfolio["capital"].iloc[-1]) / 100_000.0 - 1.0
        self.assertAlmostEqual(metrics["total_return"], expected_tot, places=6)

    def test_lot_size_buy_rounds_incremental_delta(self) -> None:
        from myquant.core.engine import _apply_execution_constraints

        cfg = SimConfig(allow_short=False, lot_size=100)
        prev_units = np.array([150.0])
        raw_target = np.array([380.0])
        out = _apply_execution_constraints(
            prev_units=prev_units,
            raw_target_units=raw_target,
            exec_px=np.array([10.0]),
            capital_ref=100_000.0,
            traded_t=np.array([True]),
            limit_up_t=np.array([False]),
            limit_down_t=np.array([False]),
            amount_t=np.array([1e8]),
            config=cfg,
        )
        self.assertAlmostEqual(float(out[0] - prev_units[0]), 200.0)


class TestDataArchiveSync(unittest.TestCase):
    def test_pack_and_unpack_roundtrip(self) -> None:
        scripts_dir = str(PROJECT_ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from sync_data_archive import pack_data_subdir, unpack_data_archive

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            src_data = tmp_root / "src_data"
            (src_data / "raw" / "ohlcv").mkdir(parents=True)
            (src_data / "raw" / "ohlcv" / "sample.txt").write_text("hello_quant", encoding="utf-8")

            archive_path = tmp_root / "out" / "raw.zip"
            n_files, raw_b, zip_b = pack_data_subdir(src_data, "raw", archive_path)
            self.assertEqual(n_files, 1)
            self.assertGreater(raw_b, 0)
            self.assertGreater(zip_b, 0)

            dst_data = tmp_root / "dst_data"
            n_ext = unpack_data_archive(archive_path, dst_data)
            self.assertEqual(n_ext, 1)
            self.assertEqual((dst_data / "raw" / "ohlcv" / "sample.txt").read_text(encoding="utf-8"), "hello_quant")

    def test_cross_host_redirect_strips_authorization(self) -> None:
        import urllib.request

        scripts_dir = str(PROJECT_ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from sync_data_archive import _StripAuthOnCrossHostRedirect

        handler = _StripAuthOnCrossHostRedirect()
        req = urllib.request.Request(
            "https://api.github.com/repos/owner/repo/releases/assets/1",
            headers={"Authorization": "Bearer secret", "Accept": "application/octet-stream"},
        )
        redirected = handler.redirect_request(
            req, None, 302, "Found", {}, "https://objects.githubusercontent.com/signed-blob"
        )
        self.assertIsNotNone(redirected)
        assert redirected is not None
        self.assertFalse(redirected.has_header("Authorization"))
        self.assertTrue(redirected.has_header("Accept"))

    def test_rebalance_buffer_allows_fresh_entries_and_half_trims(self) -> None:
        from myquant.core.engine import _apply_execution_constraints

        cfg = SimConfig(
            initial_capital=1_000_000.0,
            max_leverage=1.0,
            allow_short=False,
            rebalance_buffer=0.020,
            lot_size=100,
            max_adv_pct=None,
            enforce_price_limits=False,
            lock_suspended=False,
        )
        px = np.array([10.0, 10.0, 10.0], dtype=np.float64)
        traded = np.ones(3, dtype=bool)
        limits = np.zeros(3, dtype=bool)
        amt = np.full(3, 1e9, dtype=np.float64)

        # Asset 0: fresh entry 0% -> 1.5% (< 2.0% buffer) MUST still buy 1500 shares!
        # Asset 1: existing 5.0% -> 4.0% (drift 1.0% < 2.0% buffer) MUST hold 5000 shares!
        # Asset 2: existing 5.0% -> 2.5% (trim 2.5% >= 2.0% buffer) MUST trim to 2500 shares!
        prev_u = np.array([0.0, 5000.0, 5000.0], dtype=np.float64)
        raw_tgt = np.array([1500.0, 4000.0, 2500.0], dtype=np.float64)
        out_u = _apply_execution_constraints(prev_u, raw_tgt, px, 1_000_000.0, traded, limits, limits, amt, cfg)
        np.testing.assert_allclose(out_u, np.array([1500.0, 5000.0, 2500.0]), atol=1e-9)


if __name__ == "__main__":
    unittest.main()
