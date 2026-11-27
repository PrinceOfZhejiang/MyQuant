"""Generic OHLCV market data ingestion, normalization, and caching pipeline."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import akshare as ak
import pandas as pd
import yfinance as yf

from myquant.core.utils import (
    DEFAULT_DATA_DIR,
    compute_merged_range,
    ensure_utc,
    get_cache_dir,
    get_symbol_path,
    is_range_covered,
    load_metadata,
    load_parquet,
    save_metadata,
    save_parquet,
    slice_by_range,
)

_SINA_INIT_LOCK = threading.Lock()
_SINA_V8_READY = False


def _call_with_sina_init_guard(
    fn: Callable[..., pd.DataFrame],
    *args: object,
    **kwargs: object,
) -> pd.DataFrame:
    """Serialize the first Sina JS-backed call so V8 initializes safely on one thread."""
    global _SINA_V8_READY
    if not _SINA_V8_READY:
        with _SINA_INIT_LOCK:
            if not _SINA_V8_READY:
                res = fn(*args, **kwargs)
                _SINA_V8_READY = True
                return res
    return fn(*args, **kwargs)

STANDARD_COLUMNS = ["open", "high", "low", "close", "volume"]
OPTIONAL_COLUMNS = ["amount", "outstanding_share", "turnover"]
HistoryFetcher = Callable[[str, datetime, datetime, str], pd.DataFrame]
ProgressCallback = Callable[[int, int, int], None]


def _empty_ohlcv_df() -> pd.DataFrame:
    """Return an empty OHLCV DataFrame with standard columns and UTC index."""
    index = pd.DatetimeIndex([], tz="UTC", name="datetime")
    return pd.DataFrame(columns=STANDARD_COLUMNS, index=index, dtype="float64")


def normalize_ohlcv(raw_df: pd.DataFrame | None) -> pd.DataFrame:
    """Normalize raw market data into a deduplicated, UTC-indexed OHLCV DataFrame."""
    if raw_df is None or raw_df.empty:
        return _empty_ohlcv_df()

    df = raw_df.copy()
    df.columns = [str(col).strip().lower() for col in df.columns]

    if not isinstance(df.index, pd.DatetimeIndex):
        if "datetime" in df.columns:
            df = df.set_index("datetime")
        elif "date" in df.columns:
            df = df.set_index("date")
        df.index = pd.to_datetime(df.index)

    missing_cols = [col for col in STANDARD_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required OHLCV columns: {missing_cols}")

    df.index = (
        df.index.tz_localize("UTC")
        if df.index.tz is None
        else df.index.tz_convert("UTC")
    )
    df.index.name = "datetime"

    keep_cols = STANDARD_COLUMNS + [col for col in OPTIONAL_COLUMNS if col in df.columns]
    df = df[keep_cols]
    # Keep the latest bar on duplicate timestamps and enforce ascending order.
    df = df[~df.index.duplicated(keep="last")].sort_index()
    for col in keep_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    return df


def fetch_yfinance_history(
    symbol: str,
    start: datetime,
    end: datetime,
    granularity: str = "1d",
) -> pd.DataFrame:
    """Fetch split/dividend-adjusted OHLCV bars from Yahoo Finance."""
    # Yahoo Finance uses '-' instead of '.' for US share classes (e.g., BRK.B -> BRK-B).
    yf_symbol = symbol.replace(".", "-")
    return yf.Ticker(yf_symbol).history(
        start=start,
        end=end,
        interval=granularity,
        auto_adjust=True,
    )


def _to_akshare_tx_symbol(symbol: str) -> str:
    """Convert canonical symbol (e.g., 600519.SH, 920001.BJ) to prefix format (sh600519)."""
    s = symbol.strip()
    if "." in s:
        code, exch = s.split(".", 1)
        return f"{exch.lower()}{code}"
    if len(s) > 2 and s[:2].lower() in {"sh", "sz", "bj"}:
        return s.lower()
    if s.startswith(("4", "8", "92")):
        return f"bj{s}"
    if s.startswith(("6", "90")):
        return f"sh{s}"
    return f"sz{s}"


_AKSHARE_PERIOD_MAP = {
    "1d": "daily",
    "1wk": "weekly",
    "1mo": "monthly",
}


def fetch_akshare_history(
    symbol: str,
    start: datetime,
    end: datetime,
    granularity: str = "1d",
) -> pd.DataFrame:
    """Fetch proportional forward-adjusted A-share OHLCV bars via AkShare (Sina endpoint)."""
    period = _AKSHARE_PERIOD_MAP.get(granularity)
    if period is None:
        raise ValueError(
            f"AkShare adapter supports {sorted(_AKSHARE_PERIOD_MAP)}, got {granularity!r}"
        )

    sina_symbol = _to_akshare_tx_symbol(symbol)
    start_str = start.strftime("%Y%m%d")
    # Subtract 1 day because Sina's end_date is inclusive while pipeline uses [start, end).
    inclusive_end = max(start, end - timedelta(days=1))
    end_str = inclusive_end.strftime("%Y%m%d")

    return _call_with_sina_init_guard(
        ak.stock_zh_a_hist_sina,
        symbol=sina_symbol,
        period=period,
        start_date=start_str,
        end_date=end_str,
        adjust="qfq",
    )


SOURCE_FETCHERS: dict[str, HistoryFetcher] = {
    "yfinance": fetch_yfinance_history,
    "akshare": fetch_akshare_history,
}


def get_history(
    symbol: str,
    period_start: datetime | str,
    period_end: datetime | str,
    granularity: str = "1d",
    *,
    fetcher: HistoryFetcher = fetch_yfinance_history,
    max_retries: int = 3,
    retry_backoff: float = 1.0,
) -> pd.DataFrame:
    """Fetch and normalize historical OHLCV data for a single symbol with retries."""
    start_utc = ensure_utc(period_start)
    end_utc = ensure_utc(period_end)
    if start_utc >= end_utc:
        raise ValueError(f"period_start ({start_utc}) must precede period_end ({end_utc})")

    for attempt in range(max_retries):
        try:
            raw_df = fetcher(symbol, start_utc, end_utc, granularity)
            return normalize_ohlcv(raw_df)
        except Exception:
            if attempt == max_retries - 1:
                return _empty_ohlcv_df()
            time.sleep(retry_backoff * (2**attempt))

    return _empty_ohlcv_df()


def get_histories(
    symbols: Sequence[str],
    period_starts: Sequence[datetime | str],
    period_ends: Sequence[datetime | str],
    granularity: str = "1d",
    *,
    fetcher: HistoryFetcher = fetch_yfinance_history,
    max_workers: int = 8,
) -> tuple[list[str], list[pd.DataFrame]]:
    """Concurrently fetch OHLCV data for multiple symbols, dropping empty results."""
    if not (len(symbols) == len(period_starts) == len(period_ends)):
        raise ValueError("symbols, period_starts, and period_ends must have the same length")
    if not symbols:
        return [], []

    results: list[pd.DataFrame | None] = [None] * len(symbols)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_idx = {
            executor.submit(
                get_history,
                symbol,
                start,
                end,
                granularity,
                fetcher=fetcher,
            ): idx
            for idx, (symbol, start, end) in enumerate(zip(symbols, period_starts, period_ends))
        }
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                results[idx] = future.result()
            except Exception:
                results[idx] = _empty_ohlcv_df()

    valid_symbols: list[str] = []
    valid_dfs: list[pd.DataFrame] = []
    for symbol, df in zip(symbols, results):
        if df is not None and not df.empty:
            valid_symbols.append(symbol)
            valid_dfs.append(df)
    return valid_symbols, valid_dfs


def get_ticker_dfs(
    symbols: Sequence[str],
    start: datetime | str,
    end: datetime | str,
    granularity: str = "1d",
    *,
    source: str = "yfinance",
    fetcher: HistoryFetcher | None = None,
    data_dir: Path | str = DEFAULT_DATA_DIR,
    force_refresh: bool = False,
    max_workers: int = 8,
    batch_size: int = 50,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, pd.DataFrame]:
    """Load OHLCV data for symbols over [start, end), using local cache when covered.

    Uncovered symbols are fetched in batches and persisted incrementally for crash recovery.
    """
    start_utc = ensure_utc(start)
    end_utc = ensure_utc(end)
    if start_utc >= end_utc:
        raise ValueError(f"start ({start_utc}) must precede end ({end_utc})")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    resolved_fetcher = fetcher or SOURCE_FETCHERS.get(source)
    if resolved_fetcher is None:
        raise ValueError(f"Unknown source {source!r}; provide a custom fetcher")

    target_symbols = list(dict.fromkeys(symbols))
    if not target_symbols:
        return {}

    cache_dir = get_cache_dir(data_dir, granularity, source=source)
    metadata = load_metadata(cache_dir)

    result_dfs: dict[str, pd.DataFrame] = {}
    missing_symbols: list[str] = []
    fetch_starts: list[datetime] = []
    fetch_ends: list[datetime] = []

    for symbol in target_symbols:
        symbol_path = get_symbol_path(cache_dir, symbol)
        meta_entry = metadata.get(symbol)

        if not force_refresh and is_range_covered(meta_entry, symbol_path, start_utc, end_utc):
            cached_df = load_parquet(symbol_path)
            sliced_df = slice_by_range(cached_df, start_utc, end_utc)
            if not sliced_df.empty:
                result_dfs[symbol] = sliced_df
            continue

        merged_start, merged_end = (
            (start_utc, end_utc)
            if force_refresh
            else compute_merged_range(meta_entry, start_utc, end_utc)
        )
        missing_symbols.append(symbol)
        fetch_starts.append(merged_start)
        fetch_ends.append(merged_end)

    total_missing = len(missing_symbols)
    for offset in range(0, total_missing, batch_size):
        batch_syms = missing_symbols[offset : offset + batch_size]
        batch_starts = fetch_starts[offset : offset + batch_size]
        batch_ends = fetch_ends[offset : offset + batch_size]

        fetched_symbols, fetched_dfs = get_histories(
            batch_syms,
            batch_starts,
            batch_ends,
            granularity=granularity,
            fetcher=resolved_fetcher,
            max_workers=max_workers,
        )
        range_lookup = dict(zip(batch_syms, zip(batch_starts, batch_ends)))
        now_iso = datetime.now(timezone.utc).isoformat()

        for symbol, full_df in zip(fetched_symbols, fetched_dfs):
            symbol_path = get_symbol_path(cache_dir, symbol)
            save_parquet(full_df, symbol_path)

            req_start, req_end = range_lookup[symbol]
            metadata[symbol] = {
                "requested_start": req_start.isoformat(),
                "requested_end": req_end.isoformat(),
                "rows": len(full_df),
                "updated_at": now_iso,
            }

            sliced_df = slice_by_range(full_df, start_utc, end_utc)
            if not sliced_df.empty:
                result_dfs[symbol] = sliced_df

        save_metadata(cache_dir, metadata)
        if progress_callback is not None:
            done_count = min(offset + len(batch_syms), total_missing)
            progress_callback(done_count, total_missing, len(fetched_symbols))

    return {s: result_dfs[s] for s in target_symbols if s in result_dfs}
