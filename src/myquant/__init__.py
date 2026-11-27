"""MyQuant multi-asset quantitative research and vectorized backtesting framework."""

from myquant import core, equities, futures
from myquant.core import (
    PROJECT_ROOT,
    BacktestResult,
    BaseAlpha,
    FactorReport,
    MarketPanel,
    SimConfig,
    build_rebalance_mask,
    compare_results,
    compute_benchmark_metrics,
    compute_forward_returns,
    compute_ic_series,
    compute_metrics,
    cs_neutralize,
    cs_quantile_basket,
    cs_rank,
    cs_winsorize,
    cs_zscore,
    equal_weight_benchmark,
    evaluate_factor,
    evaluate_factor_quantiles,
    get_histories,
    get_history,
    get_ticker_dfs,
    safe_div,
    simulate_exposures,
    summarize_ic,
    timer,
    ts_rolling_mean,
    ts_rolling_std,
    ts_shift,
)
from myquant.equities import (
    SmallCapMLConfig,
    SmallCapMLResult,
    run_smallcap_ml_backtest,
)
from myquant.futures import (
    FUTURES_SPECS,
    FuturesContractSpec,
    get_futures_spec,
    list_futures_specs,
)


def main() -> None:
    print(
        "MyQuant framework ready. Run `uv run python scripts/equities/run_smallcap_ml_backtest.py` "
        "or import myquant.core / myquant.equities / myquant.futures."
    )


__all__ = [
    "BacktestResult",
    "BaseAlpha",
    "FUTURES_SPECS",
    "FactorReport",
    "FuturesContractSpec",
    "MarketPanel",
    "PROJECT_ROOT",
    "SimConfig",
    "SmallCapMLConfig",
    "SmallCapMLResult",
    "build_rebalance_mask",
    "compare_results",
    "compute_benchmark_metrics",
    "compute_forward_returns",
    "compute_ic_series",
    "compute_metrics",
    "core",
    "cs_neutralize",
    "cs_quantile_basket",
    "cs_rank",
    "cs_winsorize",
    "cs_zscore",
    "equal_weight_benchmark",
    "equities",
    "evaluate_factor",
    "evaluate_factor_quantiles",
    "futures",
    "get_futures_spec",
    "get_histories",
    "get_history",
    "get_ticker_dfs",
    "list_futures_specs",
    "main",
    "run_smallcap_ml_backtest",
    "safe_div",
    "simulate_exposures",
    "summarize_ic",
    "timer",
    "ts_rolling_mean",
    "ts_rolling_std",
    "ts_shift",
]
