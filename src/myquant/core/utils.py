"""Local time-series storage and date-range cache utilities."""

from __future__ import annotations

import functools
import json
import os
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, ParamSpec, TypeVar

import pandas as pd

P = ParamSpec("P")
R = TypeVar("R")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "ohlcv"
METADATA_FILENAME = "_metadata.json"


def timer(func: Callable[P, R]) -> Callable[P, R]:
    """Decorator that prints elapsed wall-clock time for a function call."""

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        t0 = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - t0
        print(f"[timer] {func.__qualname__}: {elapsed:.3f}s")
        return result

    return wrapper


def ensure_utc(dt: datetime | str | pd.Timestamp) -> datetime:
    """Normalize a datetime string or object to a UTC-aware datetime."""
    if isinstance(dt, str):
        ts = pd.Timestamp(dt)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        return ts.to_pydatetime()

    if isinstance(dt, pd.Timestamp):
        return (dt.tz_localize("UTC") if dt.tzinfo is None else dt.tz_convert("UTC")).to_pydatetime()

    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def get_cache_dir(
    data_dir: Path | str,
    granularity: str,
    source: str = "default",
) -> Path:
    """Return the cache directory isolated by source and granularity."""
    cache_dir = Path(data_dir) / source / granularity
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def get_symbol_path(cache_dir: Path, symbol: str) -> Path:
    """Return a filesystem-safe Parquet path for a symbol."""
    safe_name = symbol.replace("/", "_").replace("\\", "_").replace(":", "_")
    return cache_dir / f"{safe_name}.parquet"


def save_parquet(df: pd.DataFrame, path: Path) -> None:
    """Atomically write an uncompressed Parquet file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp_path, engine="pyarrow", compression=None)
    os.replace(tmp_path, path)


def load_parquet(path: Path) -> pd.DataFrame:
    """Load a Parquet file and ensure its DatetimeIndex is UTC-aware."""
    df = pd.read_parquet(path, engine="pyarrow")
    if not df.empty and isinstance(df.index, pd.DatetimeIndex):
        df.index = (
            df.index.tz_localize("UTC")
            if df.index.tz is None
            else df.index.tz_convert("UTC")
        )
    return df


def load_metadata(cache_dir: Path) -> dict[str, dict[str, Any]]:
    """Load range-coverage metadata for a cache directory."""
    meta_path = cache_dir / METADATA_FILENAME
    if not meta_path.exists():
        return {}
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_metadata(cache_dir: Path, metadata: dict[str, dict[str, Any]]) -> None:
    """Atomically write cache metadata to prevent corruption on interruption."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / METADATA_FILENAME
    tmp_path = cache_dir / f"{METADATA_FILENAME}.tmp"
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, meta_path)


def is_range_covered(
    meta_entry: dict[str, Any] | None,
    symbol_path: Path,
    start: datetime,
    end: datetime,
) -> bool:
    """Check whether cached data fully covers [start, end]."""
    if not meta_entry or not symbol_path.exists():
        return False

    cached_start = ensure_utc(meta_entry["requested_start"])
    cached_end = ensure_utc(meta_entry["requested_end"])
    return cached_start <= start and cached_end >= end


def compute_merged_range(
    meta_entry: dict[str, Any] | None,
    start: datetime,
    end: datetime,
) -> tuple[datetime, datetime]:
    """Return the union of [start, end] and any previously cached range."""
    if not meta_entry:
        return start, end

    cached_start = ensure_utc(meta_entry["requested_start"])
    cached_end = ensure_utc(meta_entry["requested_end"])
    return min(cached_start, start), max(cached_end, end)


def slice_by_range(df: pd.DataFrame, start: datetime, end: datetime) -> pd.DataFrame:
    """Slice a DataFrame to the half-open interval [start, end)."""
    if df.empty:
        return df
    mask = (df.index >= pd.Timestamp(start)) & (df.index < pd.Timestamp(end))
    return df.loc[mask].copy()
