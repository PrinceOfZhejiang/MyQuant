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


if __name__ == "__main__":
    unittest.main()
