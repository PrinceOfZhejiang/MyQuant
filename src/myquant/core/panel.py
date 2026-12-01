"""Aligned 2D (T x N) market data panel with microstructure masks."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from myquant.core.utils import ensure_utc

CHINEXT_REGIME_DATE = pd.Timestamp("2020-08-24", tz="UTC")


def _build_limit_threshold_matrix(
    dates: pd.DatetimeIndex,
    symbols: list[str],
    st_symbols: set[str] | None = None,
) -> np.ndarray:
    """Return per-(date, symbol) daily price-limit thresholds for A-share markets."""
    n_dates, n_symbols = len(dates), len(symbols)
    thresholds = np.full((n_dates, n_symbols), np.inf, dtype=np.float64)
    st_set = st_symbols or set()
    post_chinext = dates >= CHINEXT_REGIME_DATE

    for j, sym in enumerate(symbols):
        if not sym.endswith((".SH", ".SZ", ".BJ")):
            continue
        code = sym.split(".", 1)[0]
        if code.startswith(("4", "8", "92")):
            thresholds[:, j] = 0.295
        elif code.startswith(("688", "689")):
            thresholds[:, j] = 0.195
        elif code.startswith(("300", "301", "302")):
            # ChiNext expanded its daily price limit from 10% to 20% on 2020-08-24.
            thresholds[:, j] = np.where(post_chinext, 0.195, 0.095)
        elif sym in st_set:
            thresholds[:, j] = 0.047
        else:
            thresholds[:, j] = 0.095
    return thresholds


@dataclass(frozen=True)
class MarketPanel:
    """Contiguous (T, N) market arrays aligned on a shared UTC trading calendar."""

    dates: pd.DatetimeIndex
    symbols: list[str]
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    amount: np.ndarray
    returns: np.ndarray
    volatility: np.ndarray
    traded: np.ndarray
    eligible: np.ndarray
    limit_up: np.ndarray
    limit_down: np.ndarray
    limit_up_open: np.ndarray
    limit_down_open: np.ndarray
    turnover_rate: np.ndarray | None = None
    outstanding_share: np.ndarray | None = None

    @property
    def n_dates(self) -> int:
        return len(self.dates)

    @property
    def n_symbols(self) -> int:
        return len(self.symbols)

    def df(self, field: str) -> pd.DataFrame:
        """Return a DataFrame view for a named panel array."""
        arr = getattr(self, field)
        if arr is None:
            raise ValueError(f"Optional field {field!r} is not populated in this panel")
        return pd.DataFrame(arr, index=self.dates, columns=self.symbols)

    @classmethod
    def from_ticker_dfs(
        cls,
        ticker_dfs: Mapping[str, pd.DataFrame],
        *,
        start: datetime | str | None = None,
        end: datetime | str | None = None,
        vol_window: int = 30,
        vol_floor: float = 1e-4,
        active_window: int = 1,
        require_positive_volume: bool = False,
        normalize_daily_dates: bool = True,
        detect_price_limits: bool = True,
        st_symbols: set[str] | None = None,
    ) -> MarketPanel:
        """Align heterogeneous symbol DataFrames onto a unified trading calendar.

        Volatility is computed on each symbol's active trading bars prior to alignment
        to avoid holiday/halt bias and look-ahead backfilling.
        """
        if not ticker_dfs:
            raise ValueError("ticker_dfs must not be empty")
        if vol_window < 2:
            raise ValueError("vol_window must be at least 2")
        if active_window < 1:
            raise ValueError("active_window must be at least 1")

        start_utc = pd.Timestamp(ensure_utc(start)) if start is not None else None
        end_utc = pd.Timestamp(ensure_utc(end)) if end is not None else None

        cleaned: dict[str, pd.DataFrame] = {}
        pre_vols: dict[str, pd.Series] = {}
        traded_flags: dict[str, pd.Series] = {}
        date_sets: list[pd.DatetimeIndex] = []
        has_turnover = False
        has_shares = False

        min_vol_periods = max(5, vol_window // 3)
        for symbol, raw_df in ticker_dfs.items():
            if raw_df is None or raw_df.empty:
                continue

            df = raw_df.copy()
            if not isinstance(df.index, pd.DatetimeIndex):
                df.index = pd.to_datetime(df.index)
            df.index = (
                df.index.tz_localize("UTC")
                if df.index.tz is None
                else df.index.tz_convert("UTC")
            )
            if normalize_daily_dates:
                # Normalize daily timestamps (e.g. yfinance 05:00 UTC) to 00:00 UTC.
                df.index = df.index.normalize()

            df = df[~df.index.duplicated(keep="last")].sort_index()
            if start_utc is not None:
                df = df.loc[df.index >= start_utc]
            if end_utc is not None:
                df = df.loc[df.index < end_utc]
            if df.empty:
                continue

            if "turnover" in df.columns:
                has_turnover = True
            if "outstanding_share" in df.columns:
                has_shares = True

            valid_ohlc = (
                (df["open"] > 0)
                & (df["high"] > 0)
                & (df["low"] > 0)
                & (df["close"] > 0)
            )
            traded = valid_ohlc & (df["volume"] > 0) if require_positive_volume else valid_ohlc

            # Compute volatility strictly on valid positive-close bars before reindexing.
            valid_close = df["close"].where(df["close"] > 0)
            raw_ret = valid_close.pct_change(fill_method=None)
            raw_vol = raw_ret.rolling(vol_window, min_periods=min_vol_periods).std()
            raw_vol = raw_vol.clip(lower=vol_floor)

            cleaned[symbol] = df
            pre_vols[symbol] = raw_vol
            traded_flags[symbol] = traded.astype(np.float64)
            date_sets.append(df.index)

        if not cleaned:
            raise ValueError("No valid non-empty symbol data available in the requested range")

        union_dates = pd.DatetimeIndex(sorted(set().union(*date_sets)), tz="UTC", name="datetime")
        symbols = list(cleaned.keys())
        n_dates = len(union_dates)
        n_symbols = len(symbols)

        open_arr = np.full((n_dates, n_symbols), np.nan, dtype=np.float64)
        high_arr = np.full((n_dates, n_symbols), np.nan, dtype=np.float64)
        low_arr = np.full((n_dates, n_symbols), np.nan, dtype=np.float64)
        close_arr = np.full((n_dates, n_symbols), np.nan, dtype=np.float64)
        vol_arr = np.zeros((n_dates, n_symbols), dtype=np.float64)
        amount_arr = np.zeros((n_dates, n_symbols), dtype=np.float64)
        inst_vol_arr = np.full((n_dates, n_symbols), np.nan, dtype=np.float64)
        traded_arr = np.zeros((n_dates, n_symbols), dtype=np.float64)
        turnover_arr = np.full((n_dates, n_symbols), np.nan, dtype=np.float64) if has_turnover else None
        shares_arr = np.full((n_dates, n_symbols), np.nan, dtype=np.float64) if has_shares else None

        for j, symbol in enumerate(symbols):
            df = cleaned[symbol]
            idx_pos = union_dates.get_indexer(df.index)

            o = df["open"].to_numpy(dtype=np.float64)
            h = df["high"].to_numpy(dtype=np.float64)
            l = df["low"].to_numpy(dtype=np.float64)
            c = df["close"].to_numpy(dtype=np.float64)
            v = np.nan_to_num(df["volume"].to_numpy(dtype=np.float64), nan=0.0)

            bad_px = ~(
                np.isfinite(o)
                & np.isfinite(h)
                & np.isfinite(l)
                & np.isfinite(c)
                & (o > 0.0)
                & (h > 0.0)
                & (l > 0.0)
                & (c > 0.0)
            )
            if bad_px.any():
                o = np.where(bad_px, np.nan, o)
                h = np.where(bad_px, np.nan, h)
                l = np.where(bad_px, np.nan, l)
                c = np.where(bad_px, np.nan, c)

            if "amount" in df.columns:
                amt = np.nan_to_num(df["amount"].to_numpy(dtype=np.float64), nan=0.0)
            else:
                amt = np.where(np.isfinite(c) & (c > 0.0), c * v, 0.0)

            open_arr[idx_pos, j] = o
            high_arr[idx_pos, j] = h
            low_arr[idx_pos, j] = l
            close_arr[idx_pos, j] = c
            vol_arr[idx_pos, j] = v
            amount_arr[idx_pos, j] = amt
            inst_vol_arr[idx_pos, j] = pre_vols[symbol].to_numpy(dtype=np.float64)
            traded_arr[idx_pos, j] = traded_flags[symbol].to_numpy(dtype=np.float64)

            if turnover_arr is not None and "turnover" in df.columns:
                turnover_arr[idx_pos, j] = df["turnover"].to_numpy(dtype=np.float64)
            if shares_arr is not None and "outstanding_share" in df.columns:
                shares_arr[idx_pos, j] = df["outstanding_share"].to_numpy(dtype=np.float64)

        # Forward-fill prices and volatility only (never backfill to prevent look-ahead bias).
        # Anchor non-traded/suspended bars' open/high/low to close_ffill to avoid fake overnight gaps.
        traded_bool = traded_arr > 0.0
        close_ffill = pd.DataFrame(close_arr).ffill().to_numpy(dtype=np.float64)
        open_ffill = np.where(traded_bool & np.isfinite(open_arr) & (open_arr > 0.0), open_arr, close_ffill)
        high_ffill = np.where(traded_bool & np.isfinite(high_arr) & (high_arr > 0.0), high_arr, close_ffill)
        low_ffill = np.where(traded_bool & np.isfinite(low_arr) & (low_arr > 0.0), low_arr, close_ffill)
        inst_vol_ffill = pd.DataFrame(inst_vol_arr).ffill().to_numpy(dtype=np.float64)
        shares_ffill = (
            np.ascontiguousarray(pd.DataFrame(shares_arr).ffill().to_numpy(dtype=np.float64))
            if shares_arr is not None
            else None
        )

        returns = np.zeros((n_dates, n_symbols), dtype=np.float64)
        open_rets = np.zeros((n_dates, n_symbols), dtype=np.float64)
        if n_dates > 1:
            prev_c = close_ffill[:-1]
            curr_c = close_ffill[1:]
            curr_o = open_ffill[1:]
            valid_c = np.isfinite(prev_c) & np.isfinite(curr_c) & (prev_c > 0.0)
            valid_o = np.isfinite(prev_c) & np.isfinite(curr_o) & (prev_c > 0.0)
            returns[1:] = np.where(valid_c, (curr_c - prev_c) / np.where(valid_c, prev_c, 1.0), 0.0)
            open_rets[1:] = np.where(valid_o, (curr_o - prev_c) / np.where(valid_o, prev_c, 1.0), 0.0)

        if active_window == 1:
            active_mask = traded_bool
        else:
            active_mask = (
                pd.DataFrame(traded_arr).rolling(active_window, min_periods=1).max().to_numpy()
                > 0.0
            )

        eligible = active_mask & np.isfinite(close_ffill) & (close_ffill > 0.0) & np.isfinite(inst_vol_ffill)

        if detect_price_limits:
            thresh = _build_limit_threshold_matrix(union_dates, symbols, st_symbols=st_symbols)
            limit_up = traded_bool & (returns >= thresh)
            limit_down = traded_bool & (returns <= -thresh)
            limit_up_open = traded_bool & (open_rets >= thresh)
            limit_down_open = traded_bool & (open_rets <= -thresh)
        else:
            empty_mask = np.zeros((n_dates, n_symbols), dtype=bool)
            limit_up = empty_mask
            limit_down = empty_mask.copy()
            limit_up_open = empty_mask.copy()
            limit_down_open = empty_mask.copy()

        return cls(
            dates=union_dates,
            symbols=symbols,
            open=np.ascontiguousarray(open_ffill, dtype=np.float64),
            high=np.ascontiguousarray(high_ffill, dtype=np.float64),
            low=np.ascontiguousarray(low_ffill, dtype=np.float64),
            close=np.ascontiguousarray(close_ffill, dtype=np.float64),
            volume=np.ascontiguousarray(vol_arr, dtype=np.float64),
            amount=np.ascontiguousarray(amount_arr, dtype=np.float64),
            returns=np.ascontiguousarray(returns, dtype=np.float64),
            volatility=np.ascontiguousarray(inst_vol_ffill, dtype=np.float64),
            traded=np.ascontiguousarray(traded_bool, dtype=bool),
            eligible=np.ascontiguousarray(eligible, dtype=bool),
            limit_up=np.ascontiguousarray(limit_up, dtype=bool),
            limit_down=np.ascontiguousarray(limit_down, dtype=bool),
            limit_up_open=np.ascontiguousarray(limit_up_open, dtype=bool),
            limit_down_open=np.ascontiguousarray(limit_down_open, dtype=bool),
            turnover_rate=(
                np.ascontiguousarray(turnover_arr, dtype=np.float64)
                if turnover_arr is not None
                else None
            ),
            outstanding_share=shares_ffill,
        )
