"""Unit tests for OHLCV ingestion, normalization, universe catalog, and caching."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pyarrow.parquet as pq

from myquant.data_loader import (
    STANDARD_COLUMNS,
    fetch_akshare_history,
    fetch_yfinance_history,
    get_histories,
    get_history,
    get_ticker_dfs,
    normalize_ohlcv,
)
from myquant.universe import (
    build_a_share_catalog,
    classify_a_share_board,
    format_a_share_symbol,
    get_csi300_tickers,
    get_sp500_tickers,
)
from myquant.utils import ensure_utc


def _make_raw_df(
    dates: list[str],
    tz: str | None = "America/New_York",
    price_base: float = 100.0,
) -> pd.DataFrame:
    idx = pd.DatetimeIndex(pd.to_datetime(dates), name="Date")
    if tz is not None:
        idx = idx.tz_localize(tz)
    n = len(dates)
    return pd.DataFrame(
        {
            "Open": [price_base + i for i in range(n)],
            "High": [price_base + i + 1.0 for i in range(n)],
            "Low": [price_base + i - 1.0 for i in range(n)],
            "Close": [price_base + i + 0.5 for i in range(n)],
            "Volume": [1000 * (i + 1) for i in range(n)],
            "Dividends": [0.0] * n,
        },
        index=idx,
    )


class TestMarketDataPipeline(unittest.TestCase):
    def test_ensure_utc(self) -> None:
        dt_str = ensure_utc("2024-01-02")
        self.assertEqual(dt_str.tzinfo, timezone.utc)
        self.assertEqual(ensure_utc(datetime(2024, 1, 2)), dt_str)

    def test_normalize_ohlcv_dedups_sorts_and_converts_tz(self) -> None:
        raw = _make_raw_df(["2024-01-04", "2024-01-02", "2024-01-04"])
        df = normalize_ohlcv(raw)
        self.assertEqual(list(df.columns), STANDARD_COLUMNS)
        self.assertEqual(df.index.name, "datetime")
        self.assertEqual(str(df.index.tz), "UTC")
        self.assertEqual(len(df), 2)
        self.assertTrue(df.index.is_monotonic_increasing)

    def test_normalize_ohlcv_supports_date_column(self) -> None:
        raw = pd.DataFrame(
            {
                "date": [datetime(2024, 1, 2).date(), datetime(2024, 1, 3).date()],
                "open": [10.0, 11.0],
                "high": [10.5, 11.5],
                "low": [9.5, 10.5],
                "close": [10.2, 11.2],
                "volume": [1000.0, 2000.0],
            }
        )
        df = normalize_ohlcv(raw)
        self.assertEqual(df.index.name, "datetime")
        self.assertEqual(str(df.index.tz), "UTC")
        self.assertEqual(len(df), 2)

    @patch("myquant.data_loader.yf.Ticker")
    def test_fetch_yfinance_history_adapts_symbol(self, mock_ticker_cls: MagicMock) -> None:
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = _make_raw_df(["2024-01-02"])
        mock_ticker_cls.return_value = mock_ticker

        start = ensure_utc("2024-01-01")
        end = ensure_utc("2024-01-05")
        fetch_yfinance_history("BRK.B", start, end, "1d")
        mock_ticker_cls.assert_called_once_with("BRK-B")

    @patch("myquant.data_loader.ak.stock_zh_a_hist_sina")
    def test_fetch_akshare_history_adapts_symbol_and_dates(self, mock_sina: MagicMock) -> None:
        mock_sina.return_value = pd.DataFrame()
        fetch_akshare_history(
            "600519.SH",
            ensure_utc("2010-01-01"),
            ensure_utc("2024-01-10"),
            "1d",
        )
        fetch_akshare_history(
            "920001",
            ensure_utc("2010-01-01"),
            ensure_utc("2024-01-10"),
            "1d",
        )
        mock_sina.assert_any_call(
            symbol="sh600519",
            period="daily",
            start_date="20100101",
            end_date="20240109",
            adjust="qfq",
        )
        mock_sina.assert_any_call(
            symbol="bj920001",
            period="daily",
            start_date="20100101",
            end_date="20240109",
            adjust="qfq",
        )

    def test_get_history_with_custom_fetcher_and_retry(self) -> None:
        calls = 0

        def flaky_fetcher(symbol: str, start: datetime, end: datetime, granularity: str) -> pd.DataFrame:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("transient error")
            return _make_raw_df(["2024-01-02", "2024-01-03"])

        df = get_history(
            "AAPL",
            "2024-01-01",
            "2024-01-05",
            fetcher=flaky_fetcher,
            max_retries=2,
            retry_backoff=0.0,
        )
        self.assertEqual(calls, 2)
        self.assertEqual(len(df), 2)

    def test_get_histories_filters_empty(self) -> None:
        def stub_fetcher(symbol: str, start: datetime, end: datetime, granularity: str) -> pd.DataFrame:
            if symbol == "BAD":
                return pd.DataFrame()
            return _make_raw_df(["2024-01-02"], tz="UTC")

        symbols, dfs = get_histories(
            ["AAPL", "BAD"],
            ["2024-01-01", "2024-01-01"],
            ["2024-01-05", "2024-01-05"],
            fetcher=stub_fetcher,
        )
        self.assertEqual(symbols, ["AAPL"])
        self.assertEqual(len(dfs), 1)

    def test_cache_hit_and_checkpoint_batching(self) -> None:
        fetch_calls: list[tuple[str, datetime, datetime]] = []

        def stub_fetcher(symbol: str, start: datetime, end: datetime, granularity: str) -> pd.DataFrame:
            fetch_calls.append((symbol, start, end))
            if end <= ensure_utc("2024-01-11"):
                return _make_raw_df(["2024-01-02", "2024-01-05", "2024-01-08"], tz="UTC")
            return _make_raw_df(["2024-01-02", "2024-01-05", "2024-01-08", "2024-01-12"], tz="UTC")

        progress_events: list[tuple[int, int, int]] = []
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir)

            res1 = get_ticker_dfs(
                ["AAPL", "MSFT", "NVDA"],
                "2024-01-01",
                "2024-01-10",
                source="custom",
                fetcher=stub_fetcher,
                data_dir=data_dir,
                batch_size=2,
                progress_callback=lambda d, t, b: progress_events.append((d, t, b)),
            )
            self.assertEqual(len(res1), 3)
            self.assertEqual(progress_events, [(2, 3, 2), (3, 3, 1)])

            parquet_path = data_dir / "custom" / "1d" / "AAPL.parquet"
            self.assertTrue(parquet_path.exists())
            meta = pq.read_metadata(parquet_path)
            self.assertEqual(meta.row_group(0).column(0).compression, "UNCOMPRESSED")

            # Covered sub-range should hit local cache without calling fetcher.
            res2 = get_ticker_dfs(
                ["AAPL"],
                "2024-01-03",
                "2024-01-09",
                source="custom",
                fetcher=stub_fetcher,
                data_dir=data_dir,
            )
            self.assertEqual(len(fetch_calls), 3)
            self.assertEqual(len(res2["AAPL"]), 2)

            # Uncovered end date should trigger re-fetch over the merged range.
            res3 = get_ticker_dfs(
                ["AAPL"],
                "2024-01-01",
                "2024-01-15",
                source="custom",
                fetcher=stub_fetcher,
                data_dir=data_dir,
            )
            self.assertEqual(len(fetch_calls), 4)
            self.assertEqual(len(res3["AAPL"]), 4)

    @patch("myquant.universe.requests.get")
    def test_get_sp500_tickers_preserves_canonical_symbol(self, mock_get: MagicMock) -> None:
        html = """
        <html><body>
        <table id="constituents">
            <tr><th>Symbol</th><th>Security</th></tr>
            <tr><td>AAPL</td><td>Apple</td></tr>
            <tr><td>BRK.B</td><td>Berkshire</td></tr>
        </table>
        </body></html>
        """
        mock_resp = MagicMock()
        mock_resp.text = html
        mock_get.return_value = mock_resp

        self.assertEqual(get_sp500_tickers(), ["AAPL", "BRK.B"])

    @patch("myquant.universe.ak.index_stock_cons_sina")
    def test_get_csi300_tickers_formats_canonical_symbol(self, mock_sina: MagicMock) -> None:
        mock_sina.return_value = pd.DataFrame({"symbol": ["sh600519", "sz000001"]})
        self.assertEqual(get_csi300_tickers(), ["600519.SH", "000001.SZ"])

    def test_a_share_symbol_and_board_classification(self) -> None:
        self.assertEqual(format_a_share_symbol("920001"), "920001.BJ")
        self.assertEqual(format_a_share_symbol("688981"), "688981.SH")
        self.assertEqual(classify_a_share_board("600519"), "main")
        self.assertEqual(classify_a_share_board("300750"), "chinext")
        self.assertEqual(classify_a_share_board("688981"), "star")
        self.assertEqual(classify_a_share_board("920001"), "bse")

    @patch("myquant.universe.get_csi2000_tickers", return_value=["002001.SZ"])
    @patch("myquant.universe.get_csi1000_tickers", return_value=["300750.SZ"])
    @patch("myquant.universe.get_csi500_tickers", return_value=["000001.SZ"])
    @patch("myquant.universe.get_csi300_tickers", return_value=["600519.SH"])
    @patch("myquant.universe.ak.stock_info_a_code_name")
    def test_build_a_share_catalog(
        self,
        mock_all: MagicMock,
        _m300: MagicMock,
        _m500: MagicMock,
        _m1000: MagicMock,
        _m2000: MagicMock,
    ) -> None:
        mock_all.return_value = pd.DataFrame(
            {
                "code": ["600519", "300750", "920001"],
                "name": ["贵州茅台", "宁德时代", "*ST测试"],
            }
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            df = build_a_share_catalog(output_dir=tmpdir)
            self.assertEqual(list(df["tier"]), ["csi300", "csi1000", "micro_other"])
            self.assertEqual(list(df["board"]), ["main", "chinext", "bse"])
            self.assertEqual(list(df["is_st"]), [False, False, True])
            self.assertTrue((Path(tmpdir) / "a_share_catalog.parquet").exists())
            self.assertTrue((Path(tmpdir) / "a_share_catalog.csv").exists())


if __name__ == "__main__":
    unittest.main()
