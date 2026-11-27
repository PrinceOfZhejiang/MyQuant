"""Vectorized, NaN-aware cross-sectional and time-series alpha operators."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

ArrayLike2D = np.ndarray | pd.DataFrame


def to_array(data: ArrayLike2D) -> np.ndarray:
    """Convert a 2D DataFrame or array-like to a C-contiguous float64 ndarray."""
    if isinstance(data, pd.DataFrame):
        return np.ascontiguousarray(data.to_numpy(dtype=np.float64))
    return np.ascontiguousarray(np.asarray(data, dtype=np.float64))


def safe_div(num: ArrayLike2D, den: ArrayLike2D) -> np.ndarray:
    """Element-wise division that maps zero/non-finite denominators to NaN."""
    a = to_array(num)
    b = to_array(den)
    valid = np.isfinite(a) & np.isfinite(b) & (b != 0.0)
    out = np.full(np.broadcast_shapes(a.shape, b.shape), np.nan, dtype=np.float64)
    np.divide(a, b, out=out, where=valid)
    return out


def _apply_mask(arr: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    if mask is None:
        return arr
    return np.where(mask, arr, np.nan)


def cs_winsorize(
    data: ArrayLike2D,
    *,
    lower_q: float = 0.01,
    upper_q: float = 0.99,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Cross-sectionally clip extreme values per row using NaN-aware quantiles."""
    arr = _apply_mask(to_array(data), mask)
    out = np.full_like(arr, np.nan, dtype=np.float64)
    active = np.any(np.isfinite(arr), axis=1)
    if np.any(active):
        sub = arr[active]
        lo = np.nanquantile(sub, lower_q, axis=1, keepdims=True)
        hi = np.nanquantile(sub, upper_q, axis=1, keepdims=True)
        out[active] = np.clip(sub, lo, hi)
    return out


def cs_zscore(
    data: ArrayLike2D,
    *,
    mask: np.ndarray | None = None,
    clip: float | None = None,
    ddof: int = 1,
) -> np.ndarray:
    """Row-wise cross-sectional z-score using NaN-aware mean and standard deviation."""
    arr = _apply_mask(to_array(data), mask)
    valid_counts = np.sum(np.isfinite(arr), axis=1)
    active = valid_counts > ddof

    z = np.full_like(arr, np.nan, dtype=np.float64)
    if np.any(active):
        sub = arr[active]
        mean = np.nanmean(sub, axis=1, keepdims=True)
        std = np.nanstd(sub, axis=1, ddof=ddof, keepdims=True)
        valid_std = np.isfinite(std) & (std > 0.0)
        z_sub = np.full_like(sub, np.nan, dtype=np.float64)
        np.divide(sub - mean, std, out=z_sub, where=valid_std & np.isfinite(sub))
        if clip is not None:
            z_sub = np.clip(z_sub, -abs(clip), abs(clip))
        z[active] = z_sub
    return z


def cs_neutralize(
    data: ArrayLike2D,
    groups: Sequence[str] | np.ndarray,
    *,
    mask: np.ndarray | None = None,
    standardize: bool = False,
) -> np.ndarray:
    """Cross-sectionally demean (or z-score) within each group (e.g. industry) per date."""
    arr = _apply_mask(to_array(data), mask)
    group_arr = np.asarray(groups)
    if group_arr.shape != (arr.shape[1],):
        raise ValueError(f"groups length {group_arr.shape} must match number of columns {arr.shape[1]}")

    out = np.full_like(arr, np.nan, dtype=np.float64)
    for g in pd.unique(group_arr):
        if pd.isna(g) or g == "":
            continue
        cols = group_arr == g
        sub = arr[:, cols]
        valid_counts = np.sum(np.isfinite(sub), axis=1)
        active = valid_counts > (1 if standardize else 0)
        if not np.any(active):
            continue
        sub_active = sub[active]
        mean = np.nanmean(sub_active, axis=1, keepdims=True)
        centered = sub_active - mean
        if standardize:
            std = np.nanstd(sub_active, axis=1, ddof=1, keepdims=True)
            valid_std = np.isfinite(std) & (std > 0.0)
            normed = np.full_like(sub_active, np.nan)
            np.divide(centered, std, out=normed, where=valid_std & np.isfinite(sub_active))
            out[np.ix_(active, cols)] = normed
        else:
            out[np.ix_(active, cols)] = centered
    return out


def cs_rank(
    data: ArrayLike2D,
    *,
    mask: np.ndarray | None = None,
    pct: bool = True,
) -> np.ndarray:
    """Row-wise cross-sectional rank (NaNs preserved as NaN)."""
    arr = _apply_mask(to_array(data), mask)
    ranked = pd.DataFrame(arr).rank(axis=1, method="average", na_option="keep", pct=pct)
    return np.ascontiguousarray(ranked.to_numpy(dtype=np.float64))


def cs_quantile_basket(
    data: ArrayLike2D,
    *,
    mask: np.ndarray | None = None,
    long_q: float = 0.25,
    short_q: float = 0.25,
) -> np.ndarray:
    """Convert cross-sectional scores into discrete long (+1) / short (-1) baskets."""
    if not (0.0 <= long_q <= 1.0 and 0.0 <= short_q <= 1.0):
        raise ValueError("long_q and short_q must be within [0, 1]")

    arr = _apply_mask(to_array(data), mask)
    ranks = pd.DataFrame(arr).rank(axis=1, method="average", na_option="keep", ascending=True).to_numpy()
    counts = np.sum(np.isfinite(ranks), axis=1, keepdims=True)

    out = np.zeros_like(arr, dtype=np.float64)
    if long_q > 0.0:
        long_thresh = np.ceil(counts * (1.0 - long_q))
        out = np.where((counts > 0) & (ranks > long_thresh), 1.0, out)
    if short_q > 0.0:
        short_thresh = np.floor(counts * short_q)
        out = np.where((counts > 0) & (ranks <= short_thresh), -1.0, out)
    return out


def ts_shift(data: ArrayLike2D, periods: int = 1) -> np.ndarray:
    """Shift a 2D array along the time axis (axis=0), padding with NaN."""
    arr = to_array(data)
    out = np.full_like(arr, np.nan, dtype=np.float64)
    if periods == 0:
        return arr.copy()
    if periods > 0:
        if periods < arr.shape[0]:
            out[periods:] = arr[:-periods]
    else:
        shift = -periods
        if shift < arr.shape[0]:
            out[:-shift] = arr[shift:]
    return out


def ts_rolling_mean(
    data: ArrayLike2D,
    window: int,
    *,
    min_periods: int | None = None,
) -> np.ndarray:
    """Column-wise rolling mean over the time axis."""
    mp = window if min_periods is None else min_periods
    res = pd.DataFrame(to_array(data)).rolling(window, min_periods=mp).mean()
    return np.ascontiguousarray(res.to_numpy(dtype=np.float64))


def ts_rolling_std(
    data: ArrayLike2D,
    window: int,
    *,
    min_periods: int | None = None,
    ddof: int = 1,
) -> np.ndarray:
    """Column-wise rolling standard deviation over the time axis."""
    mp = window if min_periods is None else min_periods
    res = pd.DataFrame(to_array(data)).rolling(window, min_periods=mp).std(ddof=ddof)
    return np.ascontiguousarray(res.to_numpy(dtype=np.float64))
