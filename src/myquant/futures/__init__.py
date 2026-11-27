"""Futures quantitative research package (China domestic futures & US equity index futures)."""

from myquant.futures.config import (
    DEFAULT_FUTURES_OUTPUT_DIR,
    DEFAULT_FUTURES_PROCESSED_DIR,
    DEFAULT_FUTURES_RAW_DIR,
    FUTURES_SPECS,
    FuturesAssetClass,
    FuturesContractSpec,
    FuturesMarket,
    get_futures_spec,
    list_futures_specs,
)

__all__ = [
    "DEFAULT_FUTURES_OUTPUT_DIR",
    "DEFAULT_FUTURES_PROCESSED_DIR",
    "DEFAULT_FUTURES_RAW_DIR",
    "FUTURES_SPECS",
    "FuturesAssetClass",
    "FuturesContractSpec",
    "FuturesMarket",
    "get_futures_spec",
    "list_futures_specs",
]
