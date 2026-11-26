"""Alpha strategy library."""

from myquant.alphas.a_share_allweather import (
    AllWeatherConfig,
    build_a_share_investable_mask,
    build_allweather_asset_weights,
    build_hysteresis_equity_weights,
    compute_deep_bear_scalar,
    compute_five_pillar_signals,
    compute_rolling_mvo_weights,
    extract_latest_portfolio_plan,
    neutralize_industry_size,
    run_equity_sleeve_backtest,
    simulate_allweather_portfolio,
    synthesize_composite_score,
)
from myquant.alphas.examples import (
    MultiMATrendAlpha,
    OpenCloseMeanRevAlpha,
    VolumeCLVReversalAlpha,
)

__all__ = [
    "AllWeatherConfig",
    "MultiMATrendAlpha",
    "OpenCloseMeanRevAlpha",
    "VolumeCLVReversalAlpha",
    "build_a_share_investable_mask",
    "build_allweather_asset_weights",
    "build_hysteresis_equity_weights",
    "compute_deep_bear_scalar",
    "compute_five_pillar_signals",
    "compute_rolling_mvo_weights",
    "extract_latest_portfolio_plan",
    "neutralize_industry_size",
    "run_equity_sleeve_backtest",
    "simulate_allweather_portfolio",
    "synthesize_composite_score",
]
