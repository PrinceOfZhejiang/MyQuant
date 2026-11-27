"""Contract specifications and directory layout for China domestic and US index futures research."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from myquant.core.utils import PROJECT_ROOT

FuturesMarket = Literal["cn_domestic", "us_cme"]
FuturesAssetClass = Literal["equity_index", "rates", "precious_metal", "commodity", "energy"]

DEFAULT_FUTURES_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "futures"
DEFAULT_FUTURES_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "futures"
DEFAULT_FUTURES_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "futures"


@dataclass(frozen=True)
class FuturesContractSpec:
    """Static contract specification for margin, multiplier, and cost modeling."""

    symbol: str
    name: str
    market: FuturesMarket
    exchange: str
    asset_class: FuturesAssetClass
    currency: Literal["CNY", "USD"]
    multiplier: float
    tick_size: float
    margin_rate: float
    commission_bps: float = 0.25
    slippage_ticks: float = 1.0
    trading_days_per_year: int = 242

    def __post_init__(self) -> None:
        if self.multiplier <= 0.0:
            raise ValueError("multiplier must be positive")
        if self.tick_size <= 0.0:
            raise ValueError("tick_size must be positive")
        if not (0.0 < self.margin_rate <= 1.0):
            raise ValueError("margin_rate must lie in (0, 1]")


FUTURES_SPECS: dict[str, FuturesContractSpec] = {
    # China domestic financial & commodity futures
    "IF": FuturesContractSpec("IF", "CSI 300 Index Futures", "cn_domestic", "CFFEX", "equity_index", "CNY", 300.0, 0.2, 0.12, 0.23, 1.0, 242),
    "IC": FuturesContractSpec("IC", "CSI 500 Index Futures", "cn_domestic", "CFFEX", "equity_index", "CNY", 200.0, 0.2, 0.14, 0.23, 1.0, 242),
    "IM": FuturesContractSpec("IM", "CSI 1000 Index Futures", "cn_domestic", "CFFEX", "equity_index", "CNY", 200.0, 0.2, 0.14, 0.23, 1.0, 242),
    "IH": FuturesContractSpec("IH", "SSE 50 Index Futures", "cn_domestic", "CFFEX", "equity_index", "CNY", 300.0, 0.2, 0.12, 0.23, 1.0, 242),
    "T": FuturesContractSpec("T", "10Y China Treasury Futures", "cn_domestic", "CFFEX", "rates", "CNY", 10_000.0, 0.005, 0.03, 0.03, 1.0, 242),
    "TL": FuturesContractSpec("TL", "30Y China Treasury Futures", "cn_domestic", "CFFEX", "rates", "CNY", 10_000.0, 0.01, 0.04, 0.03, 1.0, 242),
    "AU": FuturesContractSpec("AU", "SHFE Gold Futures", "cn_domestic", "SHFE", "precious_metal", "CNY", 1_000.0, 0.02, 0.10, 0.20, 1.0, 242),
    "AG": FuturesContractSpec("AG", "SHFE Silver Futures", "cn_domestic", "SHFE", "precious_metal", "CNY", 15.0, 1.0, 0.12, 0.50, 1.0, 242),
    "CU": FuturesContractSpec("CU", "SHFE Copper Futures", "cn_domestic", "SHFE", "commodity", "CNY", 5.0, 10.0, 0.10, 0.50, 1.0, 242),
    "M": FuturesContractSpec("M", "DCE Soybean Meal Futures", "cn_domestic", "DCE", "commodity", "CNY", 10.0, 1.0, 0.09, 0.30, 1.0, 242),
    "SC": FuturesContractSpec("SC", "INE Crude Oil Futures", "cn_domestic", "INE", "energy", "CNY", 1_000.0, 0.1, 0.12, 0.35, 1.0, 242),
    # US equity index futures (CME)
    "ES": FuturesContractSpec("ES", "E-mini S&P 500 Futures", "us_cme", "CME", "equity_index", "USD", 50.0, 0.25, 0.06, 0.10, 1.0, 252),
    "MES": FuturesContractSpec("MES", "Micro E-mini S&P 500 Futures", "us_cme", "CME", "equity_index", "USD", 5.0, 0.25, 0.06, 0.20, 1.0, 252),
    "NQ": FuturesContractSpec("NQ", "E-mini Nasdaq-100 Futures", "us_cme", "CME", "equity_index", "USD", 20.0, 0.25, 0.08, 0.10, 1.0, 252),
    "MNQ": FuturesContractSpec("MNQ", "Micro E-mini Nasdaq-100 Futures", "us_cme", "CME", "equity_index", "USD", 2.0, 0.25, 0.08, 0.20, 1.0, 252),
}


def get_futures_spec(symbol: str) -> FuturesContractSpec:
    """Look up a futures contract specification by canonical root symbol."""
    key = symbol.strip().upper()
    if key not in FUTURES_SPECS:
        raise KeyError(f"Unknown futures contract root '{symbol}'. Available: {sorted(FUTURES_SPECS)}")
    return FUTURES_SPECS[key]


def list_futures_specs(market: FuturesMarket | None = None) -> list[FuturesContractSpec]:
    """Return registered futures contract specs, optionally filtered by market."""
    specs = list(FUTURES_SPECS.values())
    if market is not None:
        specs = [s for s in specs if s.market == market]
    return specs
