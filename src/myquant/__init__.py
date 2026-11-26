"""MyQuant quantitative research and vectorized backtesting framework."""

from myquant.a_share_data import (
    BENCHMARK_INDICES,
    CORE_DOMESTIC_ETFS,
    fetch_a_share_index_history,
    fetch_adj_factors,
    fetch_akshare_minute,
    fetch_etf_nav_history,
    fetch_financial_indicators,
    fetch_financial_report,
    fetch_market_margin,
    fetch_valuation_daily,
    get_etf_dfs,
    get_index_dfs,
    get_valuation_dfs,
)
from myquant.alphas import (
    AllWeatherConfig,
    MultiMATrendAlpha,
    OpenCloseMeanRevAlpha,
    VolumeCLVReversalAlpha,
)
from myquant.data_loader import get_histories, get_history, get_ticker_dfs
from myquant.engine import (
    BacktestResult,
    BaseAlpha,
    SimConfig,
    build_rebalance_mask,
    simulate_exposures,
)
from myquant.factor_eval import (
    FactorReport,
    compute_forward_returns,
    compute_ic_series,
    evaluate_factor,
    evaluate_factor_quantiles,
    summarize_ic,
)
from myquant.metrics import (
    compare_results,
    compute_benchmark_metrics,
    compute_metrics,
    equal_weight_benchmark,
)
from myquant.panel import MarketPanel
from myquant.portfolio import MultiAlphaPortfolio
from myquant.signals import (
    cs_neutralize,
    cs_quantile_basket,
    cs_rank,
    cs_winsorize,
    cs_zscore,
    safe_div,
    ts_rolling_mean,
    ts_rolling_std,
    ts_shift,
)
from myquant.universe import (
    build_a_share_catalog,
    build_a_share_delisted,
    get_a_share_listing_dates,
    get_all_a_tickers,
    get_csi1000_tickers,
    get_csi2000_tickers,
    get_csi300_tickers,
    get_csi500_tickers,
    get_sp500_tickers,
    get_sw_industry_map,
    load_a_share_catalog,
)
from myquant.utils import timer


def main() -> None:
    print("MyQuant research framework ready. Use scripts/run_backtest.py or import myquant.")


__all__ = [
    "AllWeatherConfig",
    "BENCHMARK_INDICES",
    "BacktestResult",
    "BaseAlpha",
    "CORE_DOMESTIC_ETFS",
    "FactorReport",
    "MarketPanel",
    "MultiAlphaPortfolio",
    "MultiMATrendAlpha",
    "OpenCloseMeanRevAlpha",
    "SimConfig",
    "VolumeCLVReversalAlpha",
    "build_a_share_catalog",
    "build_a_share_delisted",
    "build_rebalance_mask",
    "compare_results",
    "compute_benchmark_metrics",
    "compute_forward_returns",
    "compute_ic_series",
    "compute_metrics",
    "cs_neutralize",
    "cs_quantile_basket",
    "cs_rank",
    "cs_winsorize",
    "cs_zscore",
    "equal_weight_benchmark",
    "evaluate_factor",
    "evaluate_factor_quantiles",
    "fetch_a_share_index_history",
    "fetch_adj_factors",
    "fetch_akshare_minute",
    "fetch_etf_nav_history",
    "fetch_financial_indicators",
    "fetch_financial_report",
    "fetch_market_margin",
    "fetch_valuation_daily",
    "get_a_share_listing_dates",
    "get_all_a_tickers",
    "get_csi1000_tickers",
    "get_csi2000_tickers",
    "get_csi300_tickers",
    "get_csi500_tickers",
    "get_etf_dfs",
    "get_histories",
    "get_history",
    "get_index_dfs",
    "get_sp500_tickers",
    "get_sw_industry_map",
    "get_ticker_dfs",
    "get_valuation_dfs",
    "load_a_share_catalog",
    "main",
    "safe_div",
    "simulate_exposures",
    "summarize_ic",
    "timer",
    "ts_rolling_mean",
    "ts_rolling_std",
    "ts_shift",
]
