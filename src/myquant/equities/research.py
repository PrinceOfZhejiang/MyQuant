"""Modular strategy research, anomaly diagnostics, and model optimization engine.

Designed to run strictly read-only against the shared A-share research archive
(locally or on Kaggle via a thin, unchanging notebook wrapper) and emit compact,
high-signal Markdown + JSON handoff reports with zero plotting dependencies.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import time
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
import pandas as pd

from myquant.core.engine import SimConfig, simulate_exposures
from myquant.core.panel import MarketPanel
from myquant.core.utils import ensure_utc
from myquant.equities.config import (
    DEFAULT_EQUITY_DATA_DIR,
    DEFAULT_EQUITY_OUTPUT_DIR,
    DEFAULT_MACRO_ETF_DIR,
    FeatureSet,
    ShieldPool,
    SmallCapMLConfig,
)
from myquant.equities.features import (
    PackedFeatureMatrix,
    build_packed_smallcap_features,
    fast_cs_rank,
    fast_rowwise_corr,
    rolling_mean,
    safe_row_mean,
)
from myquant.equities.macro_shield import (
    MACRO_SHIELD_POOLS,
    build_bear_regime_mask,
    build_macro_etf_shield_weights,
    build_macro_shield,
    compute_liquidity_regime_signals,
    load_macro_etf_panel,
    overlay_idle_cash_with_etf,
)
from myquant.equities.models import (
    _compute_refit_boundaries,
    build_beta_ind_residual_target,
    build_industry_residual_target,
    build_open_to_open_target,
    combine_asymmetric_classifier_horizons,
    combine_gbdt_horizons,
    gather_causal_training_samples,
    probit_rank_score,
    run_walkforward_asym_binary_gbdt,
    run_walkforward_gbdt,
    train_smallcap_ml_ensemble,
)
from myquant.equities.strategy import (
    _summarize_model_ics,
    apply_regime_state_machine,
    build_buffered_topk_weights,
    cache_to_market_panel,
    compute_perf_summary,
    compute_yearly_returns,
    count_weekly_orders,
)
from myquant.equities.adaptive_capacity_research import (
    run_adaptive_capacity_research_lab,
    run_adv_cap_sensitivity_lab,
    run_decoupled_adv_gate_lab,
    run_pool_liquidity_expansion_lab,
)
from myquant.equities.alternative_strategies import (
    ALTERNATIVE_STRATEGY_CATALOG,
    ALTERNATIVE_STRATEGY_MAP,
    run_alternative_strategies_lab,
)
from myquant.equities.champion_signoff_research import run_champion_signoff_research_lab
from myquant.equities.continuous_portfolio_research import run_continuous_portfolio_research_lab
from myquant.equities.credibility_audit import run_credibility_audit_lab
from myquant.equities.portfolio_breadth_research import run_portfolio_breadth_research_lab
from myquant.equities.profit_exit_research import run_profit_exit_research_lab
from myquant.equities.relay_research import run_relay_research_lab
from myquant.equities.trinity_research import run_trinity_research_lab
from myquant.equities.universe import CausalUniverseMasks, build_causal_liquid_universe
from myquant.equities.upside_model_research import run_upside_model_research_lab

ResearchSuite = Literal[
    "diagnostics",
    "models",
    "ablations",
    "strategies",
    "trinity",
    "relay",
    "profit_exit",
    "upside_model",
    "signoff",
    "continuous_portfolio",
    "portfolio_breadth",
    "adaptive_capacity",
    "pool_liquidity_expansion",
    "adv_cap_sensitivity",
    "decoupled_adv_gate",
    "credibility_audit",
    "full",
]
ModelKind = Literal["three_tree", "ridge", "hybrid_tree_ridge", "reweight_submodels"]

RESEARCH_PANEL_KEYS: frozenset[str] = frozenset(
    {
        "dates_ns",
        "symbols",
        "sw_l1",
        "board",
        "days_since_ipo",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "returns",
        "volatility",
        "traded",
        "eligible",
        "turnover_rate",
        "outstanding_share",
        "val_total_mv",
        "val_circ_mv",
        "val_pe_ttm",
        "val_pb",
        "val_ps",
        "val_pcf",
        "val_peg",
        "margin_balance",
        "margin_buy",
        "bench_000300_SH",
        "bench_000905_SH",
        "bench_000852_SH",
        "bench_932000_CSI",
        "bench_000001_SH",
        "bench_399006_SZ",
        "is_st",
    }
)

STRONG_REG_LGBM_PARAMS: dict[str, Any] = {
    "max_depth": 3,
    "num_leaves": 8,
    "min_data_in_leaf": 300,
    "lambda_l2": 250.0,
    "n_rounds": 90,
}

STRONG_REG_ET_PARAMS: dict[str, Any] = {
    "max_depth": 3,
    "num_leaves": 10,
    "min_data_in_leaf": 350,
    "lambda_l2": 300.0,
    "n_rounds": 110,
}


@dataclass(frozen=True)
class ModelExperimentSpec:
    """Declarative specification for a walk-forward model experiment."""

    name: str
    description: str
    kind: ModelKind = "three_tree"
    feature_set: FeatureSet = "extended"
    refit_months: int = 2
    train_window: int = 480
    half_life: float = 240.0
    model_weights: tuple[float, float, float] = (0.35, 0.35, 0.30)
    lgbm_params: dict[str, Any] = field(default_factory=dict)
    et_params: dict[str, Any] = field(default_factory=dict)
    cls_params: dict[str, Any] = field(default_factory=dict)
    ridge_alpha: float = 5000.0
    ridge_weight: float = 0.15
    source_model_name: str = "baseline_prod_85f"
    n_seeds_override: int | None = None


@dataclass(frozen=True)
class AblationExperimentSpec:
    """Declarative specification for a regime-switch, ETF shield, or execution ablation."""

    name: str
    description: str
    top_k: int | None = None
    sell_buffer_k: int | None = None
    min_hold_days: int | None = None
    max_ind_weight: float | None = None
    score_smooth_days: int | None = None
    slippage_bps: float | None = None
    use_fast_exit: bool = True
    fast_exit_confirm_days: int = 1
    reentry_ramp_days: int = 1
    selective_reentry_ramp_days: int = 1
    half_below_ma60: bool = False
    below_ma60_cap: float = 0.50
    strict_bear_exit: bool = False
    strict_exit_ma20_mult: float = 1.010
    strict_exit_breadth_min: float = 0.50
    strict_exit_confirm_days: int = 2
    frozen_scale: float | None = None
    frozen_confirm_days: int | None = None
    rebalance_buffer: float | None = None
    equity_weighting: Literal["ew", "inv_vol"] = "ew"
    shield_pool: ShieldPool | None = None
    shield_rebal_weeks: int | None = None
    shield_week_phase: int = 0
    is_stress_test: bool = False


# Fast Final Sign-Off Audit: train ONLY the winning model (stronger_regularization, n_seeds=2)
DEFAULT_MODEL_EXPERIMENTS: tuple[ModelExperimentSpec, ...] = (
    ModelExperimentSpec(
        name="stronger_regularization",
        description="Bi-monthly strong regularization shallow trees (480d window, 2m refit, n_seeds=2).",
        kind="three_tree",
        feature_set="extended",
        refit_months=2,
        lgbm_params=STRONG_REG_LGBM_PARAMS,
        et_params=STRONG_REG_ET_PARAMS,
        n_seeds_override=2,
    ),
)

# All prior round-1 / round-2 / round-3 model specs retained so --models stays 100% backward-compatible
EXTRA_MODEL_EXPERIMENTS: tuple[ModelExperimentSpec, ...] = (
    ModelExperimentSpec(
        name="baseline_prod_85f",
        description="Production 85-feature 3-tree Probit ensemble (480d window, 2m refit, n_seeds=2).",
        kind="three_tree",
        feature_set="extended",
        n_seeds_override=2,
    ),
    ModelExperimentSpec(
        name="monthly_strong_reg_85f",
        description="Monthly refit + strong regularization shallow trees (480d window, 1m refit, n_seeds=2).",
        kind="three_tree",
        feature_set="extended",
        refit_months=1,
        lgbm_params=STRONG_REG_LGBM_PARAMS,
        et_params=STRONG_REG_ET_PARAMS,
        n_seeds_override=2,
    ),
    ModelExperimentSpec(
        name="monthly_strong_reg_low_cls_85f",
        description="Reuse monthly strong-reg trees with reduced classifier weight (0.45/0.45/0.10).",
        kind="reweight_submodels",
        feature_set="extended",
        source_model_name="monthly_strong_reg_85f",
        model_weights=(0.45, 0.45, 0.10),
    ),
    ModelExperimentSpec(
        name="monthly_strong_reg_reg_only_85f",
        description="Reuse monthly strong-reg trees dropping classifier (0.50/0.50/0.00).",
        kind="reweight_submodels",
        feature_set="extended",
        source_model_name="monthly_strong_reg_85f",
        model_weights=(0.50, 0.50, 0.00),
    ),
    ModelExperimentSpec(
        name="monthly_strong_reg_plus_ridge",
        description="85% monthly_strong_reg_low_cls_85f + 15% monthly weighted Ridge linear blend.",
        kind="hybrid_tree_ridge",
        feature_set="extended",
        refit_months=1,
        source_model_name="monthly_strong_reg_low_cls_85f",
        ridge_alpha=5000.0,
        ridge_weight=0.15,
    ),
    ModelExperimentSpec(
        name="monthly_strong_reg_core64_low_cls",
        description="Monthly refit + strong regularization on 64 core features (0.45/0.45/0.10).",
        kind="three_tree",
        feature_set="core",
        refit_months=1,
        model_weights=(0.45, 0.45, 0.10),
        lgbm_params=STRONG_REG_LGBM_PARAMS,
        et_params=STRONG_REG_ET_PARAMS,
    ),
    ModelExperimentSpec(
        name="strong_reg_win720_low_cls_85f",
        description="720d window (360d half-life) + strong reg + bi-monthly refit (0.45/0.45/0.10).",
        kind="three_tree",
        feature_set="extended",
        refit_months=2,
        train_window=720,
        half_life=360.0,
        model_weights=(0.45, 0.45, 0.10),
        lgbm_params=STRONG_REG_LGBM_PARAMS,
        et_params=STRONG_REG_ET_PARAMS,
    ),
    ModelExperimentSpec(
        name="strong_reg_win720_plus_ridge",
        description="80% strong_reg_win720_low_cls_85f + 20% 720d weighted Ridge linear blend.",
        kind="hybrid_tree_ridge",
        feature_set="extended",
        refit_months=2,
        train_window=720,
        half_life=360.0,
        source_model_name="strong_reg_win720_low_cls_85f",
        ridge_alpha=5000.0,
        ridge_weight=0.20,
    ),
    ModelExperimentSpec(
        name="core_64f_ensemble",
        description="Core 64-feature 3-tree ensemble (480d window, 2m refit).",
        kind="three_tree",
        feature_set="core",
    ),
    ModelExperimentSpec(
        name="longer_window_720d",
        description="Longer 720d training window with 360d exponential decay.",
        kind="three_tree",
        feature_set="extended",
        train_window=720,
        half_life=360.0,
    ),
    ModelExperimentSpec(
        name="monthly_refit_1m",
        description="Monthly refit with production tree hyperparameters.",
        kind="three_tree",
        feature_set="extended",
        refit_months=1,
    ),
    ModelExperimentSpec(
        name="ridge_linear_only",
        description="Pure NumPy weighted walk-forward Ridge regression on 85 features.",
        kind="ridge",
        feature_set="extended",
        ridge_alpha=5000.0,
    ),
    ModelExperimentSpec(
        name="four_model_tree_plus_ridge",
        description="85% baseline_prod_85f + 15% bi-monthly Ridge linear blend.",
        kind="hybrid_tree_ridge",
        feature_set="extended",
        source_model_name="baseline_prod_85f",
        ridge_alpha=5000.0,
        ridge_weight=0.15,
    ),
)

# Unified benchmark execution framework used for fair head-to-head model ranking
FINALS_BENCHMARK_ABLATION = AblationExperimentSpec(
    name="strict_exit_top20_hold10d__energy_wk1",
    description="Prior half-cut baseline: strict 2d MA20 bear exit + Top-20 / 10d + 50% frozen half + weekly shield.",
    top_k=20,
    sell_buffer_k=120,
    min_hold_days=10,
    max_ind_weight=0.25,
    strict_bear_exit=True,
    strict_exit_ma20_mult=1.010,
    strict_exit_breadth_min=0.50,
    strict_exit_confirm_days=2,
    frozen_scale=0.50,
    frozen_confirm_days=1,
    shield_pool="domestic_plus_energy",
    shield_rebal_weeks=1,
    shield_week_phase=0,
)

# Final stability & friction sign-off showdown: 5 clean hold=10d candidates x [8 bps, 20 bps]
# (all strictly binary or prior half-cut, reusing 1 stronger_regularization n_seeds=2 model train).
DEFAULT_ABLATION_EXPERIMENTS: tuple[AblationExperimentSpec, ...] = (
    FINALS_BENCHMARK_ABLATION,
    AblationExperimentSpec(
        name="strict_exit_top20_hold10d__energy_wk1__slip20bps",
        description="Prior half-cut baseline (50% frozen half + EW) under 20 bps slippage stress.",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=10,
        max_ind_weight=0.25,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        frozen_scale=0.50,
        frozen_confirm_days=1,
        shield_pool="domestic_plus_energy",
        shield_rebal_weeks=1,
        shield_week_phase=0,
        slippage_bps=20.0,
        is_stress_test=True,
    ),
    AblationExperimentSpec(
        name="frozen_full_shield",
        description="Binary 0%/100% frozen-liquidity ETF shield (1d instant) + equal-weight Top-20.",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=10,
        max_ind_weight=0.25,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        frozen_scale=0.0,
        frozen_confirm_days=1,
        shield_pool="domestic_plus_energy",
        shield_rebal_weeks=1,
        shield_week_phase=0,
    ),
    AblationExperimentSpec(
        name="frozen_full_shield__slip20bps",
        description="Binary 0%/100% frozen-liquidity ETF shield (1d instant) + EW under 20 bps slippage.",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=10,
        max_ind_weight=0.25,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        frozen_scale=0.0,
        frozen_confirm_days=1,
        shield_pool="domestic_plus_energy",
        shield_rebal_weeks=1,
        shield_week_phase=0,
        slippage_bps=20.0,
        is_stress_test=True,
    ),
    AblationExperimentSpec(
        name="frozen_full_shield__inv_vol",
        description="Binary 0%/100% frozen-liquidity ETF shield (1d instant) + causal inverse-vol Top-20.",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=10,
        max_ind_weight=0.25,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        frozen_scale=0.0,
        frozen_confirm_days=1,
        equity_weighting="inv_vol",
        shield_pool="domestic_plus_energy",
        shield_rebal_weeks=1,
        shield_week_phase=0,
    ),
    AblationExperimentSpec(
        name="frozen_full_shield__inv_vol__slip20bps",
        description="Binary 0%/100% frozen shield (1d) + inverse-vol Top-20 under 20 bps slippage.",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=10,
        max_ind_weight=0.25,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        frozen_scale=0.0,
        frozen_confirm_days=1,
        equity_weighting="inv_vol",
        shield_pool="domestic_plus_energy",
        shield_rebal_weeks=1,
        shield_week_phase=0,
        slippage_bps=20.0,
        is_stress_test=True,
    ),
    AblationExperimentSpec(
        name="frozen_full_shield_confirm2d",
        description="Binary 0%/100% frozen-liquidity ETF shield (2d confirm) + equal-weight Top-20.",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=10,
        max_ind_weight=0.25,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        frozen_scale=0.0,
        frozen_confirm_days=2,
        shield_pool="domestic_plus_energy",
        shield_rebal_weeks=1,
        shield_week_phase=0,
    ),
    AblationExperimentSpec(
        name="frozen_full_shield_confirm2d__slip20bps",
        description="Binary 0%/100% frozen shield (2d confirm) + EW under 20 bps slippage.",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=10,
        max_ind_weight=0.25,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        frozen_scale=0.0,
        frozen_confirm_days=2,
        shield_pool="domestic_plus_energy",
        shield_rebal_weeks=1,
        shield_week_phase=0,
        slippage_bps=20.0,
        is_stress_test=True,
    ),
    AblationExperimentSpec(
        name="frozen_full_shield_confirm2d__inv_vol",
        description="Binary 0%/100% frozen-liquidity ETF shield (2d confirm) + causal inverse-vol Top-20.",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=10,
        max_ind_weight=0.25,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        frozen_scale=0.0,
        frozen_confirm_days=2,
        equity_weighting="inv_vol",
        shield_pool="domestic_plus_energy",
        shield_rebal_weeks=1,
        shield_week_phase=0,
    ),
    AblationExperimentSpec(
        name="frozen_full_shield_confirm2d__inv_vol__slip20bps",
        description="Binary 0%/100% frozen shield (2d confirm) + inverse-vol Top-20 under 20 bps slippage.",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=10,
        max_ind_weight=0.25,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        frozen_scale=0.0,
        frozen_confirm_days=2,
        equity_weighting="inv_vol",
        shield_pool="domestic_plus_energy",
        shield_rebal_weeks=1,
        shield_week_phase=0,
        slippage_bps=20.0,
        is_stress_test=True,
    ),
)

EXTRA_ABLATION_EXPERIMENTS: tuple[AblationExperimentSpec, ...] = (
    AblationExperimentSpec(
        name="smooth3_hold15d",
        description="Keep FROZEN_LIQ_HALF (50%) + 3d score smoothing + 15d min-hold matching 10d-20d horizons.",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=15,
        max_ind_weight=0.25,
        score_smooth_days=3,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        shield_pool="domestic_plus_energy",
        shield_rebal_weeks=1,
        shield_week_phase=0,
    ),
    AblationExperimentSpec(
        name="smooth3_hold15d__inv_vol",
        description="Keep FROZEN_LIQ_HALF (50%) + 3d smoothing + 15d min-hold + causal inverse-vol Top-20.",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=15,
        max_ind_weight=0.25,
        score_smooth_days=3,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        equity_weighting="inv_vol",
        shield_pool="domestic_plus_energy",
        shield_rebal_weeks=1,
        shield_week_phase=0,
    ),
    AblationExperimentSpec(
        name="frozen_full_shield__smooth3_hold15d__inv_vol",
        description="Combine full frozen shield (0%) + 3d smoothing + 15d min-hold + inverse-vol Top-20.",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=15,
        max_ind_weight=0.25,
        score_smooth_days=3,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        frozen_scale=0.0,
        equity_weighting="inv_vol",
        shield_pool="domestic_plus_energy",
        shield_rebal_weeks=1,
        shield_week_phase=0,
    ),
    AblationExperimentSpec(
        name="frozen_full_shield__smooth3_hold12d__inv_vol",
        description="Neighborhood plateau check: min_hold_days=12 (vs 15) with full frozen shield + inv_vol.",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=12,
        max_ind_weight=0.25,
        score_smooth_days=3,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        frozen_scale=0.0,
        equity_weighting="inv_vol",
        shield_pool="domestic_plus_energy",
        shield_rebal_weeks=1,
        shield_week_phase=0,
    ),
    AblationExperimentSpec(
        name="frozen_full_shield__smooth3_hold18d__inv_vol",
        description="Neighborhood plateau check: min_hold_days=18 (vs 15) with full frozen shield + inv_vol.",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=18,
        max_ind_weight=0.25,
        score_smooth_days=3,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        frozen_scale=0.0,
        equity_weighting="inv_vol",
        shield_pool="domestic_plus_energy",
        shield_rebal_weeks=1,
        shield_week_phase=0,
    ),
    AblationExperimentSpec(
        name="smooth3_hold15d__inv_vol__slip20bps",
        description="20 bps one-way equity slippage stress test on smooth3_hold15d__inv_vol.",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=15,
        max_ind_weight=0.25,
        score_smooth_days=3,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        equity_weighting="inv_vol",
        shield_pool="domestic_plus_energy",
        shield_rebal_weeks=1,
        shield_week_phase=0,
        slippage_bps=20.0,
        is_stress_test=True,
    ),
    AblationExperimentSpec(
        name="frozen_full_shield__smooth3_hold15d__inv_vol__slip20bps",
        description="20 bps slippage stress test on frozen_full_shield__smooth3_hold15d__inv_vol.",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=15,
        max_ind_weight=0.25,
        score_smooth_days=3,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        frozen_scale=0.0,
        equity_weighting="inv_vol",
        shield_pool="domestic_plus_energy",
        shield_rebal_weeks=1,
        shield_week_phase=0,
        slippage_bps=20.0,
        is_stress_test=True,
    ),
    AblationExperimentSpec(
        name="no_frozen_half",
        description="Disable FROZEN_LIQ_HALF (frozen_scale=1.0); keep bear shield, fast exit, and April shield.",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=10,
        max_ind_weight=0.25,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        frozen_scale=1.0,
        shield_pool="domestic_plus_energy",
        shield_rebal_weeks=1,
        shield_week_phase=0,
    ),
    AblationExperimentSpec(
        name="frozen_half_confirm2d",
        description="Require 2 consecutive days of frozen liquidity before cutting equity exposure to 50%.",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=10,
        max_ind_weight=0.25,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        frozen_scale=0.50,
        frozen_confirm_days=2,
        shield_pool="domestic_plus_energy",
        shield_rebal_weeks=1,
        shield_week_phase=0,
    ),
    AblationExperimentSpec(
        name="no_frozen_half__buf30",
        description="Disable FROZEN_LIQ_HALF + widen existing-holding drift buffer to 3.0% (fresh entries exempt).",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=10,
        max_ind_weight=0.25,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        frozen_scale=1.0,
        rebalance_buffer=0.030,
        shield_pool="domestic_plus_energy",
        shield_rebal_weeks=1,
        shield_week_phase=0,
    ),
    AblationExperimentSpec(
        name="top20_inv_vol",
        description="Causal inverse-volatility weighting (20d vol clipped 20%-60% ann.) on Top-20 equity leg.",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=10,
        max_ind_weight=0.25,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        equity_weighting="inv_vol",
        shield_pool="domestic_plus_energy",
        shield_rebal_weeks=1,
        shield_week_phase=0,
    ),
    AblationExperimentSpec(
        name="no_frozen_half__inv_vol",
        description="Disable FROZEN_LIQ_HALF + causal inverse-volatility weighting on Top-20 equity leg.",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=10,
        max_ind_weight=0.25,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        frozen_scale=1.0,
        equity_weighting="inv_vol",
        shield_pool="domestic_plus_energy",
        shield_rebal_weeks=1,
        shield_week_phase=0,
    ),
    AblationExperimentSpec(
        name="no_frozen_half__smooth3_hold15d",
        description="Disable FROZEN_LIQ_HALF + 3d score smoothing + 15d min-hold aligned to 10d-20d horizons.",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=15,
        max_ind_weight=0.25,
        score_smooth_days=3,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        frozen_scale=1.0,
        shield_pool="domestic_plus_energy",
        shield_rebal_weeks=1,
        shield_week_phase=0,
    ),
    AblationExperimentSpec(
        name="no_frozen_half__inv_vol__buf30",
        description="Combine no_frozen_half + inverse-vol Top-20 + 3.0% existing-holding drift buffer.",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=10,
        max_ind_weight=0.25,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        frozen_scale=1.0,
        rebalance_buffer=0.030,
        equity_weighting="inv_vol",
        shield_pool="domestic_plus_energy",
        shield_rebal_weeks=1,
        shield_week_phase=0,
    ),
    AblationExperimentSpec(
        name="no_frozen_half__slip20bps",
        description="20 bps one-way equity slippage stress test on no_frozen_half.",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=10,
        max_ind_weight=0.25,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        frozen_scale=1.0,
        shield_pool="domestic_plus_energy",
        shield_rebal_weeks=1,
        shield_week_phase=0,
        slippage_bps=20.0,
        is_stress_test=True,
    ),
    AblationExperimentSpec(
        name="no_frozen_half__inv_vol__slip20bps",
        description="20 bps one-way equity slippage stress test on no_frozen_half__inv_vol.",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=10,
        max_ind_weight=0.25,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        frozen_scale=1.0,
        equity_weighting="inv_vol",
        shield_pool="domestic_plus_energy",
        shield_rebal_weeks=1,
        shield_week_phase=0,
        slippage_bps=20.0,
        is_stress_test=True,
    ),
    AblationExperimentSpec(
        name="strict_exit_top20_hold10d__core_wk1",
        description="Drop Energy Chemical ETF (domestic_core) + weekly macro ETF rebalance.",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=10,
        max_ind_weight=0.25,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        shield_pool="domestic_core",
        shield_rebal_weeks=1,
        shield_week_phase=0,
    ),
    AblationExperimentSpec(
        name="strict_exit_top20_hold10d__bond_gold",
        description="Ultra-defensive bond_gold_trend shield (70% 10Y Treasury + 30% trend Gold).",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=10,
        max_ind_weight=0.25,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        shield_pool="bond_gold_trend",
    ),
    AblationExperimentSpec(
        name="prod_binary_switch",
        description="Old live baseline: 1d MA20 bear exit, top_k=15, min_hold=5d, energy wk2 phase 0.",
        top_k=15,
        sell_buffer_k=100,
        min_hold_days=5,
        max_ind_weight=0.30,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.005,
        strict_exit_breadth_min=0.42,
        strict_exit_confirm_days=1,
        shield_pool="domestic_plus_energy",
        shield_rebal_weeks=2,
        shield_week_phase=0,
    ),
    AblationExperimentSpec(
        name="strict_exit_top20_hold10d__energy_wk2_p0",
        description="Strict 2d MA20 bear exit + Top-20 / 10d min-hold + domestic_plus_energy bi-weekly phase 0.",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=10,
        max_ind_weight=0.25,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        shield_pool="domestic_plus_energy",
        shield_rebal_weeks=2,
        shield_week_phase=0,
    ),
    AblationExperimentSpec(
        name="strict_exit_top20_hold10d__energy_wk2_p1",
        description="Same as benchmark but bi-weekly phase 1 (measures odd/even week luck variance).",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=10,
        max_ind_weight=0.25,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        shield_pool="domestic_plus_energy",
        shield_rebal_weeks=2,
        shield_week_phase=1,
    ),
    AblationExperimentSpec(
        name="strict_exit_top20_hold10d__core_wk2_p0",
        description="Drop Energy Chemical ETF (domestic_core) + bi-weekly rebalance phase 0.",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=10,
        max_ind_weight=0.25,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        shield_pool="domestic_core",
        shield_rebal_weeks=2,
        shield_week_phase=0,
    ),
    AblationExperimentSpec(
        name="strict_exit_top20_hold8d__energy_wk1",
        description="Neighborhood robustness check: min_hold_days=8 (vs 10) + energy weekly shield.",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=8,
        max_ind_weight=0.25,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        shield_pool="domestic_plus_energy",
        shield_rebal_weeks=1,
    ),
    AblationExperimentSpec(
        name="strict_exit_top25_hold10d__energy_wk1",
        description="Neighborhood robustness check: top_k=25, sell_buffer_k=140 + energy weekly shield.",
        top_k=25,
        sell_buffer_k=140,
        min_hold_days=10,
        max_ind_weight=0.25,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
        shield_pool="domestic_plus_energy",
        shield_rebal_weeks=1,
    ),
    AblationExperimentSpec(
        name="strict_exit_confirm3d_top20__energy_wk1",
        description="Neighborhood robustness check: 3-day MA20 bear-exit confirmation (vs 2d).",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=10,
        max_ind_weight=0.25,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=3,
        shield_pool="domestic_plus_energy",
        shield_rebal_weeks=1,
    ),
    AblationExperimentSpec(
        name="strict_exit_plus_top20_hold10d",
        description="Alias for strict 2d MA20 bear exit + Top-20 / 10d min-hold.",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=10,
        max_ind_weight=0.25,
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
    ),
    AblationExperimentSpec(
        name="half_below_ma60",
        description="Cap NORMAL_EQUITY at 50% when small-cap < MA60; keep BEAR_LIQ_FAST_EXIT at 100%.",
        half_below_ma60=True,
        below_ma60_cap=0.50,
    ),
    AblationExperimentSpec(
        name="strict_ma20_exit_2d",
        description="Tighten BEAR->NORMAL exit (2 consecutive days >1.01*MA20 & breadth>=50%).",
        strict_bear_exit=True,
        strict_exit_ma20_mult=1.010,
        strict_exit_breadth_min=0.50,
        strict_exit_confirm_days=2,
    ),
    AblationExperimentSpec(
        name="selective_gradual_2d",
        description="Ramp NORMAL_EQUITY re-entry over 2 days while keeping fast_exit instant 100%.",
        selective_reentry_ramp_days=2,
    ),
    AblationExperimentSpec(
        name="diversified_top20_hold10d",
        description="Lower-turnover leg: top_k=20, sell_buffer_k=120, min_hold_days=10, max_ind_weight=0.25.",
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=10,
        max_ind_weight=0.25,
    ),
    AblationExperimentSpec(
        name="half_ma60_plus_top20_hold10d",
        description="Combine MA60 50% trend cap + diversified Top-20 / 10d min-hold.",
        half_below_ma60=True,
        below_ma60_cap=0.50,
        top_k=20,
        sell_buffer_k=120,
        min_hold_days=10,
        max_ind_weight=0.25,
    ),
    AblationExperimentSpec(
        name="fast_exit_confirm_2d",
        description="Require 2 consecutive days of margin fast-exit signal before overriding bear shield.",
        fast_exit_confirm_days=2,
    ),
    AblationExperimentSpec(
        name="no_fast_exit",
        description="Disable margin bear_fast_exit override completely.",
        use_fast_exit=False,
    ),
    AblationExperimentSpec(
        name="gradual_reentry_3d",
        description="Ramp all equity re-entries over 3 days; keep defense instant.",
        reentry_ramp_days=3,
    ),
    AblationExperimentSpec(
        name="confirm_2d_plus_gradual_3d",
        description="Combine 2-day fast-exit confirmation with 3-day gradual equity re-entry.",
        fast_exit_confirm_days=2,
        reentry_ramp_days=3,
    ),
    AblationExperimentSpec(
        name="stress_slippage_20bps",
        description="Execution cost stress test with 20 bps one-way equity slippage.",
        slippage_bps=20.0,
        is_stress_test=True,
    ),
)

MODEL_EXPERIMENT_MAP: dict[str, ModelExperimentSpec] = {
    spec.name: spec for spec in (*DEFAULT_MODEL_EXPERIMENTS, *EXTRA_MODEL_EXPERIMENTS)
}
ABLATION_EXPERIMENT_MAP: dict[str, AblationExperimentSpec] = {
    spec.name: spec for spec in (*DEFAULT_ABLATION_EXPERIMENTS, *EXTRA_ABLATION_EXPERIMENTS)
}


def confirm_consecutive_true(mask: np.ndarray, days: int = 2) -> np.ndarray:
    """Return True only when `mask` has remained True for at least `days` consecutive steps."""
    m = np.asarray(mask, dtype=bool)
    if days <= 1 or m.size == 0:
        return m.copy()
    out = np.zeros_like(m, dtype=bool)
    streak = 0
    for t in range(len(m)):
        streak = (streak + 1) if m[t] else 0
        out[t] = streak >= days
    return out


def apply_gradual_reentry_scale(raw_scale: np.ndarray, ramp_days: int = 3) -> np.ndarray:
    """Ramp equity exposure upward over `ramp_days` while keeping downward defense instantaneous."""
    arr = np.asarray(raw_scale, dtype=np.float64)
    if ramp_days <= 1 or arr.size == 0:
        return arr.copy()
    out = np.zeros_like(arr, dtype=np.float64)
    step = 1.0 / float(ramp_days)
    cur = 0.0
    for t in range(len(arr)):
        tgt = float(arr[t])
        if tgt <= cur + 1e-12:
            cur = tgt
        else:
            cur = min(tgt, cur + step)
        out[t] = cur
    return out


def apply_selective_gradual_reentry_scale(
    raw_scale: np.ndarray,
    fast_exit_mask: np.ndarray,
    ramp_days: int = 2,
) -> np.ndarray:
    """Ramp ordinary re-entries over `ramp_days`, but allow instant full entry on `fast_exit_mask`."""
    arr = np.asarray(raw_scale, dtype=np.float64)
    fe = np.asarray(fast_exit_mask, dtype=bool)
    if ramp_days <= 1 or arr.size == 0:
        return arr.copy()
    out = np.zeros_like(arr, dtype=np.float64)
    step = 1.0 / float(ramp_days)
    cur = 0.0
    for t in range(len(arr)):
        tgt = float(arr[t])
        if tgt <= cur + 1e-12 or bool(fe[t]):
            cur = tgt
        else:
            cur = min(tgt, cur + step)
        out[t] = cur
    return out


def build_strict_bear_regime_mask(
    sc_ew_nav: np.ndarray,
    sc_ew_ma20: np.ndarray,
    sc_ew_ma60: np.ndarray,
    mkt_ew_nav: np.ndarray,
    mkt_ew_ma60: np.ndarray,
    breadth_ma20: np.ndarray,
    sc_ew_ret5: np.ndarray,
    ld_ratio: np.ndarray,
    *,
    min_dwell: int = 3,
    exit_ma20_mult: float = 1.010,
    exit_breadth_min: float = 0.50,
    exit_confirm_days: int = 2,
) -> np.ndarray:
    """Thin alias delegating to production `build_bear_regime_mask` with configurable exit confirmation."""
    return build_bear_regime_mask(
        sc_ew_nav,
        sc_ew_ma20,
        sc_ew_ma60,
        mkt_ew_nav,
        mkt_ew_ma60,
        breadth_ma20,
        sc_ew_ret5,
        ld_ratio,
        min_dwell=min_dwell,
        exit_ma20_mult=exit_ma20_mult,
        exit_breadth_min=exit_breadth_min,
        exit_confirm_days=exit_confirm_days,
    )


def apply_equity_inv_vol_weighting(
    w_ew: np.ndarray,
    vol_20: np.ndarray,
    *,
    vol_floor_ann: float = 0.20,
    vol_cap_ann: float = 0.60,
    ann_days: int = 242,
) -> np.ndarray:
    """Reweight active equal-weight equity holdings by clipped inverse 20d volatility (strictly causal)."""
    w = np.asarray(w_ew, dtype=np.float64)
    active = w > 0.0
    if not np.any(active):
        return w.copy()
    ann_vol = np.asarray(vol_20, dtype=np.float64) * np.sqrt(float(ann_days))
    ann_vol_safe = np.where(np.isfinite(ann_vol) & (ann_vol > 0.0), ann_vol, 0.35)
    clipped_vol = np.clip(ann_vol_safe, float(vol_floor_ann), float(vol_cap_ann))
    raw = np.where(active, 1.0 / clipped_vol, 0.0)
    row_sum = np.sum(raw, axis=1, keepdims=True)
    orig_sum = np.sum(w, axis=1, keepdims=True)
    return np.where(row_sum > 1e-12, (raw / np.where(row_sum > 1e-12, row_sum, 1.0)) * orig_sum, w)


def fit_weighted_ridge(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray,
    *,
    alpha: float = 5000.0,
    fill_value: float = 0.5,
) -> tuple[np.ndarray, float]:
    """Closed-form weighted Ridge regression in pure NumPy (zero sklearn dependency)."""
    X_clean = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=fill_value, posinf=1.0, neginf=0.0)
    y_clean = np.asarray(y, dtype=np.float64)
    w = np.maximum(np.asarray(sample_weight, dtype=np.float64), 0.0)
    w_sum = float(np.sum(w))
    if w_sum <= 1e-12 or X_clean.shape[0] == 0:
        return np.zeros(X_clean.shape[1], dtype=np.float64), 0.0

    w_norm = w / w_sum
    x_mean = w_norm @ X_clean
    y_mean = float(w_norm @ y_clean)
    Xc = X_clean - x_mean[None, :]
    yc = y_clean - y_mean

    Xw = Xc * w[:, None]
    gram = Xc.T @ Xw
    n_f = gram.shape[0]
    gram[np.diag_indices(n_f)] += float(alpha)
    rhs = Xw.T @ yc
    try:
        coef = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        coef = np.linalg.lstsq(gram, rhs, rcond=None)[0]
    intercept = float(y_mean - x_mean @ coef)
    return coef.astype(np.float64), intercept


def run_walkforward_ridge(
    X_stack: PackedFeatureMatrix,
    train_mask: np.ndarray,
    pred_mask: np.ndarray,
    targets: dict[int, np.ndarray],
    vol20: np.ndarray,
    dates: pd.DatetimeIndex,
    *,
    horizons: tuple[int, ...] = (5, 10, 20),
    horizon_weights: tuple[float, ...] = (0.30, 0.45, 0.25),
    refit_months: int = 2,
    train_window: int = 480,
    half_life: float = 240.0,
    alpha: float = 5000.0,
    predict_start_idx: int = 0,
    min_train_end: int = 160,
    min_daily_obs: int = 60,
    min_groups: int = 12,
) -> np.ndarray:
    """Strictly causal walk-forward weighted Ridge regression aligned with tree embargo boundaries."""
    n_t, n_s, _ = X_stack.shape
    preds = {h: np.full((n_t, n_s), np.nan, dtype=np.float32) for h in horizons}
    refit_starts = _compute_refit_boundaries(dates, refit_months)

    for k in range(len(refit_starts) - 1):
        t0, t1 = refit_starts[k], refit_starts[k + 1]
        if t1 <= predict_start_idx:
            continue
        p_lo = max(t0, predict_start_idx)
        a0, a1 = int(X_stack.offsets[p_lo]), int(X_stack.offsets[t1])
        if a1 <= a0:
            continue
        Xt_blk = np.nan_to_num(X_stack.values[a0:a1].astype(np.float64), nan=0.5, posinf=1.0, neginf=0.0)

        for h in horizons:
            tgt = targets[h]
            st_stride = 5 if h <= 5 else (10 if h <= 20 else 15)
            packed = gather_causal_training_samples(
                X_stack,
                train_mask,
                tgt,
                vol20,
                t0,
                embargo=h + 2,
                train_window=train_window,
                stride=st_stride,
                half_life=half_life,
                min_train_end=min_train_end,
                min_daily_obs=min_daily_obs,
                min_groups=min_groups,
            )
            if packed is None:
                continue
            X_tr, _y_raw, y_shp, w_row, _ = packed
            coef, intercept = fit_weighted_ridge(X_tr, y_shp, w_row, alpha=alpha)
            p_blk = (Xt_blk @ coef + intercept).astype(np.float32)
            for t in range(p_lo, t1):
                ta, tb = int(X_stack.offsets[t]), int(X_stack.offsets[t + 1])
                if tb <= ta:
                    continue
                cols = X_stack.col_s[ta:tb]
                ok = pred_mask[t, cols]
                if np.any(ok):
                    preds[h][t, cols[ok]] = p_blk[ta - a0 : tb - a0][ok]

    total: np.ndarray | None = None
    for h, hw in zip(horizons, horizon_weights):
        rk = fast_cs_rank(preds[h].astype(np.float64), mask=pred_mask, pct=True)
        total = hw * rk if total is None else (total + hw * rk)
    assert total is not None
    return total


@dataclass
class ResearchContext:
    """Shared read-only data bundle constructed once and reused across diagnostics and experiments."""

    cfg: SmallCapMLConfig
    all_dates: pd.DatetimeIndex
    eval_dates: pd.DatetimeIndex
    eval_mask: np.ndarray
    is_slice: np.ndarray
    oos_slice: np.ndarray
    recent_1y_slice: np.ndarray
    recent_2y_slice: np.ndarray
    symbols: list[str]
    sw_l1: np.ndarray
    ind_codes: np.ndarray
    n_ind: int
    univ: CausalUniverseMasks
    panel_eval: MarketPanel
    sh_ret_eval: np.ndarray
    in_bear: np.ndarray
    bear_fast_exit: np.ndarray
    frozen_liq: np.ndarray
    is_april: np.ndarray
    regime_df: pd.DataFrame
    sc_ew_nav: np.ndarray
    sc_ew_ma20: np.ndarray
    sc_ew_ma60: np.ndarray
    mkt_ew_nav: np.ndarray
    mkt_ew_ma60: np.ndarray
    breadth_ma20: np.ndarray
    sc_ew_ret5: np.ndarray
    ld_ratio: np.ndarray
    shield_cache: dict[tuple[str, int, int], tuple[np.ndarray, float]] = field(default_factory=dict)
    X_ext: PackedFeatureMatrix | None = None
    X_core: PackedFeatureMatrix | None = None
    bind_tgts: dict[int, np.ndarray] = field(default_factory=dict)
    tgt_o10: np.ndarray | None = None
    ind_o10: np.ndarray | None = None


def get_cached_shield_return(
    ctx: ResearchContext,
    *,
    shield_pool: ShieldPool | None = None,
    rebal_weeks: int | None = None,
    week_phase: int = 0,
) -> tuple[np.ndarray, float]:
    """Return `(sh_ret_eval, switch_cost_bps)` for any macro ETF shield variant (cached)."""
    pool = shield_pool or ctx.cfg.shield_pool
    rw = rebal_weeks if rebal_weeks is not None else ctx.cfg.shield_rebal_weeks
    phase = 0 if pool == "bond_gold_trend" else (int(week_phase) % max(1, int(rw)))
    key = (str(pool), int(rw), int(phase))
    if key not in ctx.shield_cache:
        sh_cfg = replace(ctx.cfg, shield_pool=pool, shield_rebal_weeks=rw)
        sh_ret_all, _, _ = build_macro_shield(ctx.all_dates, sh_cfg, week_phase=phase)
        ctx.shield_cache[key] = (sh_ret_all[ctx.eval_mask], sh_cfg.effective_shield_cost_bps)
    return ctx.shield_cache[key]


def audit_macro_etf_shields(ctx: ResearchContext) -> list[dict[str, Any]]:
    """Standalone comparison of macro ETF shield pools, rebalance frequencies, and week phases."""
    specs: list[tuple[str, ShieldPool, int, int]] = [
        ("domestic_plus_energy__wk2_p0", "domestic_plus_energy", 2, 0),
        ("domestic_plus_energy__wk2_p1", "domestic_plus_energy", 2, 1),
        ("domestic_plus_energy__wk1", "domestic_plus_energy", 1, 0),
        ("domestic_core__wk2_p0", "domestic_core", 2, 0),
        ("domestic_core__wk1", "domestic_core", 1, 0),
        ("bond_gold_trend", "bond_gold_trend", 2, 0),
    ]
    rows: list[dict[str, Any]] = []
    for label, pool, rw, phase in specs:
        sh_cfg = replace(ctx.cfg, shield_pool=pool, shield_rebal_weeks=rw)
        sh_ret_all, _, ann_to = build_macro_shield(ctx.all_dates, sh_cfg, week_phase=phase)
        sh_eval = sh_ret_all[ctx.eval_mask]
        ctx.shield_cache[(str(pool), int(rw), 0 if pool == "bond_gold_trend" else phase)] = (
            sh_eval,
            sh_cfg.effective_shield_cost_bps,
        )
        s = pd.Series(sh_eval, index=ctx.eval_dates)
        m_full = compute_perf_summary(s, ctx.cfg.trading_days_per_year)
        m_oos = compute_perf_summary(s.iloc[ctx.oos_slice], ctx.cfg.trading_days_per_year) if np.any(ctx.oos_slice) else {}
        m_1y = compute_perf_summary(s.iloc[ctx.recent_1y_slice], ctx.cfg.trading_days_per_year)
        yr = compute_yearly_returns(s)
        y_latest = float(yr.iloc[-1]) if not yr.empty else float("nan")
        rows.append(
            {
                "shield_variant": label,
                "full_cagr_pct": m_full.get("CAGR%"),
                "full_sharpe": m_full.get("Sharpe"),
                "full_mdd_pct": m_full.get("MDD%"),
                "oos_cagr_pct": m_oos.get("CAGR%"),
                "oos_sharpe": m_oos.get("Sharpe"),
                "oos_mdd_pct": m_oos.get("MDD%"),
                "rec1y_ret_pct": m_1y.get("Total%"),
                "latest_yr_pct": round(y_latest, 2) if np.isfinite(y_latest) else None,
                "ann_turnover": round(float(ann_to), 2),
            }
        )
    return rows


def audit_frozen_liquidity_regime(ctx: ResearchContext) -> list[dict[str, Any]]:
    """Quantify FROZEN_LIQ_HALF frequency, spell durations, and next-day small-cap vs ETF returns."""
    n = int(np.sum(ctx.eval_mask))
    if n < 2:
        return []

    sc_nav = ctx.sc_ew_nav[ctx.eval_mask]
    sc_next1d = np.full(n, np.nan, dtype=np.float64)
    sc_next1d[:-1] = sc_nav[1:] / np.where(sc_nav[:-1] > 0.0, sc_nav[:-1], np.nan) - 1.0

    etf_next1d = np.full(n, np.nan, dtype=np.float64)
    etf_next1d[:-1] = ctx.sh_ret_eval[1:]

    eff_bear = (ctx.in_bear & (~ctx.bear_fast_exit))[ctx.eval_mask]
    is_apr = ctx.is_april[ctx.eval_mask]
    frozen_raw = ctx.frozen_liq[ctx.eval_mask]
    frozen_act = (~is_apr) & (~eff_bear) & frozen_raw
    normal_act = (~is_apr) & (~eff_bear) & (~frozen_raw)

    windows = [
        ("Full", np.ones(n, dtype=bool)),
        ("IS (<=2022)", ctx.is_slice),
        ("Blind OOS (>2022)", ctx.oos_slice),
        ("Recent 1Y", ctx.recent_1y_slice),
    ]
    rows: list[dict[str, Any]] = []
    for label, sl in windows:
        n_win = int(np.sum(sl))
        if n_win == 0:
            continue
        fa = frozen_act[sl]
        na = normal_act[sl]
        sc_w = sc_next1d[sl]
        etf_w = etf_next1d[sl]

        f_days = int(np.sum(fa))
        # Spell counts & median duration of contiguous FROZEN_LIQ_HALF runs
        padded = np.concatenate([[False], fa, [False]])
        starts = np.flatnonzero((~padded[:-1]) & padded[1:])
        ends = np.flatnonzero(padded[:-1] & (~padded[1:]))
        durs = ends - starts
        n_spells = int(len(durs))
        med_dur = round(float(np.median(durs)), 1) if n_spells > 0 else 0.0

        sc_f = sc_w[fa & np.isfinite(sc_w)]
        etf_f = etf_w[fa & np.isfinite(etf_w)]
        sc_n = sc_w[na & np.isfinite(sc_w)]
        sc_f_bps = round(float(np.mean(sc_f) * 1e4), 2) if len(sc_f) > 0 else None
        etf_f_bps = round(float(np.mean(etf_f) * 1e4), 2) if len(etf_f) > 0 else None
        sc_n_bps = round(float(np.mean(sc_n) * 1e4), 2) if len(sc_n) > 0 else None
        spread_bps = (
            round(float(sc_f_bps - etf_f_bps), 2)
            if (sc_f_bps is not None and etf_f_bps is not None)
            else None
        )
        rows.append(
            {
                "window": label,
                "frozen_days": f_days,
                "frozen_share_pct": round(f_days / float(n_win) * 100.0, 2),
                "frozen_spells": n_spells,
                "median_spell_days": med_dur,
                "frozen_sc_next1d_bps": sc_f_bps,
                "frozen_etf_next1d_bps": etf_f_bps,
                "frozen_sc_minus_etf_bps": spread_bps,
                "normal_sc_next1d_bps": sc_n_bps,
            }
        )
    return rows


def build_research_context(
    cfg: SmallCapMLConfig,
    *,
    build_features: bool = True,
    verbose: bool = True,
) -> ResearchContext:
    """Load read-only archives, compute regime internals, and optionally build packed features."""
    t0 = time.time()
    for p in (cfg.panel_path, cfg.hetero_path, cfg.hetero_extra_path):
        if not p.exists():
            raise FileNotFoundError(f"Required equity research file not found: {p}")

    with np.load(cfg.panel_path, allow_pickle=False) as zp:
        panel_data = {k: zp[k] for k in zp.files if k in RESEARCH_PANEL_KEYS}

    all_dates = pd.DatetimeIndex(pd.to_datetime(panel_data["dates_ns"], unit="ns", utc=True), name="datetime")
    symbols = [str(s) for s in panel_data["symbols"]]
    sw_l1 = panel_data["sw_l1"]
    uniq_ind, ind_codes = np.unique(np.where(sw_l1 == "", "_OTHER", sw_l1), return_inverse=True)
    n_ind = len(uniq_ind)

    start_ts = pd.Timestamp(ensure_utc(cfg.eval_start))
    eval_mask = np.asarray(all_dates >= start_ts, dtype=bool)
    if cfg.eval_end is not None:
        eval_mask = eval_mask & np.asarray(all_dates <= pd.Timestamp(ensure_utc(cfg.eval_end)), dtype=bool)
    if not np.any(eval_mask):
        raise ValueError(f"No trading dates match eval window [{cfg.eval_start}, {cfg.eval_end}]")

    eval_dates = all_dates[eval_mask]
    is_cutoff = pd.Timestamp(ensure_utc(cfg.is_end))
    is_slice = np.asarray(eval_dates <= is_cutoff, dtype=bool)
    oos_slice = np.asarray(eval_dates > is_cutoff, dtype=bool)
    recent_1y_slice = np.zeros(len(eval_dates), dtype=bool)
    recent_1y_slice[-min(242, len(eval_dates)) :] = True
    recent_2y_slice = np.zeros(len(eval_dates), dtype=bool)
    recent_2y_slice[-min(484, len(eval_dates)) :] = True

    with np.load(cfg.hetero_path, allow_pickle=True) as zh1, np.load(
        cfg.hetero_extra_path, allow_pickle=True
    ) as zh2:
        univ = build_causal_liquid_universe(panel_data, zh1, zh2, all_dates, cfg)
        X_ext: PackedFeatureMatrix | None = None
        X_core: PackedFeatureMatrix | None = None
        if build_features:
            if verbose:
                print(f"[Research] Building 85-feature packed matrix ({len(all_dates)} x {len(symbols)})...", flush=True)
            X_ext = build_packed_smallcap_features(
                panel_data,
                zh1,
                zh2,
                univ.base_liquid,
                univ.smallcap_pool,
                univ.pv_mv,
                feature_set="extended",
            )
            X_core = PackedFeatureMatrix(
                values=X_ext.values[:, :64],
                offsets=X_ext.offsets,
                row_t=X_ext.row_t,
                col_s=X_ext.col_s,
                shape_ts=X_ext.shape_ts,
                feature_names=X_ext.feature_names[:64],
            )
            if verbose:
                print(
                    f"[Research] Feature matrix ready: shape={X_ext.shape}, "
                    f"RAM={X_ext.nbytes / 1e9:.2f} GB ({time.time() - t0:.1f}s)",
                    flush=True,
                )

    open_p = panel_data["open"].astype(np.float64)
    close_p = panel_data["close"].astype(np.float64)
    ret = panel_data["returns"].astype(np.float64)
    traded = panel_data["traded"].astype(bool)
    amount_p = panel_data["amount"].astype(np.float64)
    margin_bal = panel_data.get("margin_balance")
    margin_buy = panel_data.get("margin_buy")

    ret_a = np.where(traded, ret, np.nan)
    ma20 = rolling_mean(close_p, 20, min_p=15)
    mkt_ew_ret = safe_row_mean(ret_a, univ.base_liquid)
    mkt_ew_nav = np.cumprod(1.0 + mkt_ew_ret)
    mkt_ew_ma60 = pd.Series(mkt_ew_nav).rolling(60, min_periods=40).mean().to_numpy()

    sc_ew_ret = safe_row_mean(ret_a, univ.base_liquid & (univ.mv_rank <= 0.30))
    sc_ew_nav = np.cumprod(1.0 + sc_ew_ret)
    sc_ew_ma20 = pd.Series(sc_ew_nav).rolling(20, min_periods=15).mean().to_numpy()
    sc_ew_ma60 = pd.Series(sc_ew_nav).rolling(60, min_periods=40).mean().to_numpy()
    prev_sc5 = pd.Series(sc_ew_nav).shift(5).to_numpy()
    sc_ew_ret5 = sc_ew_nav / np.where(prev_sc5 > 0.0, prev_sc5, np.nan) - 1.0

    tot_b = np.maximum(np.sum(univ.base_liquid, axis=1), 1)
    breadth = np.sum(univ.base_liquid & np.isfinite(ma20) & (close_p > ma20), axis=1) / tot_b
    ld_rat = np.sum(univ.base_liquid & univ.limit_down, axis=1).astype(np.float64) / tot_b

    in_bear = build_bear_regime_mask(
        sc_ew_nav,
        sc_ew_ma20,
        sc_ew_ma60,
        mkt_ew_nav,
        mkt_ew_ma60,
        breadth,
        sc_ew_ret5,
        ld_rat,
        min_dwell=cfg.bear_min_dwell,
        exit_ma20_mult=cfg.bear_exit_ma20_mult,
        exit_breadth_min=cfg.bear_exit_breadth_min,
        exit_confirm_days=cfg.bear_exit_confirm_days,
    )
    bear_fast_exit, frozen_liq = compute_liquidity_regime_signals(
        len(all_dates),
        mode=cfg.liquidity_regime_mode,
        margin_balance=margin_bal,
        margin_buy=margin_buy,
        amount=amount_p,
        traded=traded,
        z_window=cfg.liquidity_z_window,
        ignite_z=cfg.liquidity_ignite_z,
        market_amount_ignite_z=cfg.market_amount_ignite_z,
        capitulation_margin_chg20=cfg.liquidity_capitulation_margin_chg20,
        capitulation_rebound_z=cfg.liquidity_capitulation_rebound_z,
        frozen_z=cfg.liquidity_frozen_z,
    )
    is_april = np.asarray(all_dates.month == 4, dtype=bool)

    if margin_bal is not None and margin_buy is not None:
        m_bal_s = pd.Series(np.asarray(margin_bal, dtype=np.float64)).replace(0.0, np.nan)
        m_buy_s = pd.Series(np.asarray(margin_buy, dtype=np.float64))
        m_ratio = m_buy_s / m_bal_s
        mu_r = m_ratio.rolling(cfg.liquidity_z_window, min_periods=40).mean()
        sd_r = m_ratio.rolling(cfg.liquidity_z_window, min_periods=40).std().replace(0.0, np.nan)
        mbuy_z = ((m_ratio - mu_r) / sd_r).to_numpy(dtype=np.float64)
        margin_chg20 = (m_bal_s / m_bal_s.shift(20) - 1.0).to_numpy(dtype=np.float64)
    else:
        mbuy_z = np.full(len(all_dates), np.nan, dtype=np.float64)
        margin_chg20 = np.full(len(all_dates), np.nan, dtype=np.float64)

    frozen_liq_eff = confirm_consecutive_true(frozen_liq, cfg.liquidity_frozen_confirm_days)
    regime_labels: list[str] = []
    eq_scale = np.ones(len(all_dates), dtype=np.float64)
    for t in range(len(all_dates)):
        if is_april[t] and cfg.april_scale <= 0.0:
            regime_labels.append("APRIL_SHIELD")
            eq_scale[t] = 0.0
        elif in_bear[t] and not bear_fast_exit[t]:
            regime_labels.append("BEAR_SHIELD")
            eq_scale[t] = 0.0
        elif in_bear[t] and bear_fast_exit[t]:
            regime_labels.append("BEAR_LIQ_FAST_EXIT")
            eq_scale[t] = cfg.liquidity_frozen_scale if frozen_liq_eff[t] else 1.0
        elif frozen_liq_eff[t]:
            regime_labels.append("FROZEN_LIQ_SHIELD" if cfg.liquidity_frozen_scale <= 0.0 else "FROZEN_LIQ_HALF")
            eq_scale[t] = cfg.liquidity_frozen_scale
        else:
            regime_labels.append("NORMAL_EQUITY")
            eq_scale[t] = 1.0

    regime_df = pd.DataFrame(
        {
            "date": all_dates.strftime("%Y-%m-%d"),
            "regime": regime_labels,
            "eq_scale": eq_scale,
            "in_bear": in_bear,
            "fast_exit": bear_fast_exit,
            "frozen_liq": frozen_liq_eff,
            "is_april": is_april,
            "sc_vs_ma20_pct": np.round((sc_ew_nav / sc_ew_ma20 - 1.0) * 100.0, 2),
            "sc_vs_ma60_pct": np.round((sc_ew_nav / sc_ew_ma60 - 1.0) * 100.0, 2),
            "mkt_vs_ma60_pct": np.round((mkt_ew_nav / mkt_ew_ma60 - 1.0) * 100.0, 2),
            "breadth_pct": np.round(breadth * 100.0, 1),
            "ld_ratio_pct": np.round(ld_rat * 100.0, 2),
            "mbuy_z": np.round(mbuy_z, 2),
            "margin_chg20_pct": np.round(margin_chg20 * 100.0, 2),
            "sc_ret1d_pct": np.round(sc_ew_ret * 100.0, 2),
            "sc_ret5d_pct": np.round(sc_ew_ret5 * 100.0, 2),
        },
        index=all_dates,
    )

    bind_tgts: dict[int, np.ndarray] = {}
    tgt_o10: np.ndarray | None = None
    ind_o10: np.ndarray | None = None
    if build_features:
        raw_tgts = {h: build_open_to_open_target(open_p, traded, univ.limit_up_open, h) for h in cfg.horizons}
        bind_tgts = {
            h: build_beta_ind_residual_target(raw_tgts[h], ret, traded, univ.smallcap_pool, ind_codes, n_ind)
            for h in cfg.horizons
        }
        tgt_o10 = raw_tgts[10] if 10 in raw_tgts else build_open_to_open_target(open_p, traded, univ.limit_up_open, 10)
        ind_o10 = build_industry_residual_target(tgt_o10, univ.smallcap_pool, ind_codes, n_ind)
        del raw_tgts

    panel_eval = cache_to_market_panel(
        panel_data,
        idx_slice=eval_mask,
        causal_limits=(univ.limit_up, univ.limit_down, univ.limit_up_open, univ.limit_down_open),
    )
    sh_ret_all, _, _ = build_macro_shield(all_dates, cfg)
    sh_ret_eval = sh_ret_all[eval_mask]
    default_sh_key = (str(cfg.shield_pool), int(cfg.shield_rebal_weeks), 0)

    del panel_data
    gc.collect()

    return ResearchContext(
        cfg=cfg,
        all_dates=all_dates,
        eval_dates=eval_dates,
        eval_mask=eval_mask,
        is_slice=is_slice,
        oos_slice=oos_slice,
        recent_1y_slice=recent_1y_slice,
        recent_2y_slice=recent_2y_slice,
        symbols=symbols,
        sw_l1=sw_l1,
        ind_codes=ind_codes,
        n_ind=n_ind,
        univ=univ,
        panel_eval=panel_eval,
        sh_ret_eval=sh_ret_eval,
        in_bear=in_bear,
        bear_fast_exit=bear_fast_exit,
        frozen_liq=frozen_liq,
        is_april=is_april,
        regime_df=regime_df,
        sc_ew_nav=sc_ew_nav,
        sc_ew_ma20=sc_ew_ma20,
        sc_ew_ma60=sc_ew_ma60,
        mkt_ew_nav=mkt_ew_nav,
        mkt_ew_ma60=mkt_ew_ma60,
        breadth_ma20=breadth,
        sc_ew_ret5=sc_ew_ret5,
        ld_ratio=ld_rat,
        shield_cache={default_sh_key: (sh_ret_eval, cfg.effective_shield_cost_bps)},
        X_ext=X_ext,
        X_core=X_core,
        bind_tgts=bind_tgts,
        tgt_o10=tgt_o10,
        ind_o10=ind_o10,
    )


def audit_regime_and_switches(
    ctx: ResearchContext,
    *,
    recent_days: int = 30,
) -> dict[str, Any]:
    """Audit recent regime triggers, full-history ETF<->Equity switches, whipsaws, and live drift."""
    reg_eval = ctx.regime_df.loc[ctx.eval_mask].copy().reset_index(drop=True)
    nav_eval = ctx.sc_ew_nav[ctx.eval_mask]

    is_eq_active = reg_eval["eq_scale"].to_numpy() > 0.0
    prev_active = np.concatenate([[is_eq_active[0]], is_eq_active[:-1]])
    switch_idx = np.flatnonzero(is_eq_active != prev_active)

    spells: list[dict[str, Any]] = []
    starts = np.concatenate([[0], switch_idx])
    ends = np.concatenate([switch_idx, [len(reg_eval)]])
    for s_i, e_i in zip(starts, ends):
        spells.append(
            {
                "start_date": str(reg_eval.loc[s_i, "date"]),
                "end_date": str(reg_eval.loc[e_i - 1, "date"]),
                "state": "EQUITY" if bool(is_eq_active[s_i]) else "FULL_ETF",
                "entry_regime": str(reg_eval.loc[s_i, "regime"]),
                "duration_days": int(e_i - s_i),
            }
        )
    spells_df = pd.DataFrame(spells)
    whipsaws_df = spells_df[spells_df["duration_days"] <= 3].copy() if not spells_df.empty else pd.DataFrame()

    reentry_rows: list[dict[str, Any]] = []
    for idx in switch_idx:
        if not is_eq_active[idx]:
            continue
        prev_reg = str(reg_eval.loc[idx - 1, "regime"]) if idx > 0 else "START"
        cur_reg = str(reg_eval.loc[idx, "regime"])
        row: dict[str, Any] = {
            "signal_date": str(reg_eval.loc[idx, "date"]),
            "trigger_type": f"{prev_reg} -> {cur_reg}",
            "mbuy_z": float(reg_eval.loc[idx, "mbuy_z"]) if pd.notna(reg_eval.loc[idx, "mbuy_z"]) else None,
        }
        for h in (1, 3, 5, 10, 20):
            if idx + 1 + h < len(nav_eval) and nav_eval[idx + 1] > 0.0:
                row[f"fwd_{h}d_pct"] = round(float((nav_eval[idx + 1 + h] / nav_eval[idx + 1] - 1.0) * 100.0), 2)
            else:
                row[f"fwd_{h}d_pct"] = None
        reentry_rows.append(row)
    reentry_df = pd.DataFrame(reentry_rows)

    reentry_by_trigger: list[dict[str, Any]] = []
    if not reentry_df.empty:
        for trig, grp in reentry_df.groupby("trigger_type"):
            def _mean(col: str) -> float | None:
                s = pd.to_numeric(grp[col], errors="coerce").dropna()
                return round(float(s.mean()), 2) if not s.empty else None

            def _win(col: str) -> float | None:
                s = pd.to_numeric(grp[col], errors="coerce").dropna()
                return round(float((s > 0.0).mean() * 100.0), 1) if not s.empty else None

            s5 = pd.to_numeric(grp["fwd_5d_pct"], errors="coerce").dropna()
            reentry_by_trigger.append(
                {
                    "trigger_type": str(trig),
                    "count": int(len(grp)),
                    "avg_1d_pct": _mean("fwd_1d_pct"),
                    "win_1d_pct": _win("fwd_1d_pct"),
                    "avg_5d_pct": _mean("fwd_5d_pct"),
                    "win_5d_pct": _win("fwd_5d_pct"),
                    "worst_5d_pct": round(float(s5.min()), 2) if not s5.empty else None,
                    "avg_10d_pct": _mean("fwd_10d_pct"),
                    "avg_20d_pct": _mean("fwd_20d_pct"),
                }
            )

    tail_refit_mismatch = 0
    tail_refit_checked = min(60, max(0, len(ctx.all_dates) - 760))
    for offset in range(tail_refit_checked):
        end_i = len(ctx.all_dates) - tail_refit_checked + offset + 1
        d_full = ctx.all_dates[:end_i]
        d_tail = ctx.all_dates[max(0, end_i - 760) : end_i]
        rf_full = _compute_refit_boundaries(d_full, ctx.cfg.refit_months)
        rf_tail = _compute_refit_boundaries(d_tail, ctx.cfg.refit_months)
        if str(d_full[rf_full[-2]].date()) != str(d_tail[rf_tail[-2]].date()):
            tail_refit_mismatch += 1

    etf_drift_days = 0
    etf_max_l1 = 0.0
    etf_checked = 0
    if ctx.cfg.shield_pool in MACRO_SHIELD_POOLS:
        ret_tr, _, nav_etf, prem_etf, elig_etf = load_macro_etf_panel(ctx.all_dates, etf_dir=ctx.cfg.macro_etf_dir)
        pool = MACRO_SHIELD_POOLS[ctx.cfg.shield_pool]
        w_full = build_macro_etf_shield_weights(
            nav_etf,
            ret_tr,
            prem_etf,
            elig_etf,
            pool=pool,
            top_k=ctx.cfg.shield_top_k,
            hold_buf=ctx.cfg.shield_hold_buf,
            rebal_weeks=ctx.cfg.shield_rebal_weeks,
            ma_w=ctx.cfg.shield_ma_window,
            entry_prem_cap=ctx.cfg.shield_entry_prem_cap,
            hold_prem_cap=ctx.cfg.shield_hold_prem_cap,
            weighting=ctx.cfg.shield_weighting,
        )
        etf_checked = min(30, max(0, len(ctx.all_dates) - 100))
        for offset in range(etf_checked):
            end_i = len(ctx.all_dates) - etf_checked + offset + 1
            w_live = build_macro_etf_shield_weights(
                nav_etf.iloc[:end_i],
                ret_tr.iloc[:end_i],
                prem_etf.iloc[:end_i],
                elig_etf.iloc[:end_i],
                pool=pool,
                top_k=ctx.cfg.shield_top_k,
                hold_buf=ctx.cfg.shield_hold_buf,
                rebal_weeks=ctx.cfg.shield_rebal_weeks,
                ma_w=ctx.cfg.shield_ma_window,
                entry_prem_cap=ctx.cfg.shield_entry_prem_cap,
                hold_prem_cap=ctx.cfg.shield_hold_prem_cap,
                weighting=ctx.cfg.shield_weighting,
            ).iloc[-1]
            l1 = float(np.abs(w_live - w_full.iloc[end_i - 1]).sum())
            if l1 > 1e-4:
                etf_drift_days += 1
                etf_max_l1 = max(etf_max_l1, l1)

    n_years = max(len(reg_eval) / float(ctx.cfg.trading_days_per_year), 1e-6)
    regime_dist = (reg_eval["regime"].value_counts(normalize=True) * 100.0).round(2).to_dict()

    return {
        "summary": {
            "eval_days": int(len(reg_eval)),
            "total_switches": int(len(switch_idx)),
            "switches_per_year": round(float(len(switch_idx) / n_years), 2),
            "median_spell_days": round(float(spells_df["duration_days"].median()), 1) if not spells_df.empty else 0.0,
            "whipsaw_spells_le3d": int(len(whipsaws_df)),
            "whipsaw_share_pct": round(float(len(whipsaws_df) / max(len(spells_df), 1) * 100.0), 1),
            "regime_time_share_pct": regime_dist,
            "tail760_refit_drift_days": int(tail_refit_mismatch),
            "tail760_refit_checked_days": int(tail_refit_checked),
            "etf_rebal_lastday_drift_days": int(etf_drift_days),
            "etf_rebal_checked_days": int(etf_checked),
            "etf_rebal_max_l1_pct": round(etf_max_l1 * 100.0, 2),
        },
        "recent_regime_rows": ctx.regime_df.tail(recent_days).reset_index(drop=True).to_dict(orient="records"),
        "reentry_by_trigger": reentry_by_trigger,
        "recent_reentry_events": reentry_df.tail(12).to_dict(orient="records") if not reentry_df.empty else [],
        "recent_whipsaws": whipsaws_df.tail(15).to_dict(orient="records") if not whipsaws_df.empty else [],
        "spells_df": spells_df,
        "reentry_df": reentry_df,
    }


def audit_features_and_health(ctx: ResearchContext) -> dict[str, Any]:
    """Audit feature missingness spikes, recent 2Y single-factor O10 RankIC, and gain importance."""
    if ctx.X_ext is None or ctx.tgt_o10 is None or 10 not in ctx.bind_tgts:
        raise ValueError("ResearchContext was built with build_features=False; cannot audit features.")

    X_ext = ctx.X_ext
    feat_names = list(X_ext.feature_names)
    n_t_all = len(ctx.all_dates)
    rec60_start = max(0, n_t_all - 60)
    a_rec = int(X_ext.offsets[rec60_start])
    a_end = int(X_ext.offsets[n_t_all])

    vals_all = X_ext.values
    vals_rec60 = X_ext.values[a_rec:a_end]

    nan_all = np.mean(~np.isfinite(vals_all), axis=0) * 100.0
    nan_rec60 = (
        np.mean(~np.isfinite(vals_rec60), axis=0) * 100.0
        if len(vals_rec60) > 0
        else np.full(len(feat_names), np.nan)
    )
    std_rec60 = np.nanstd(vals_rec60, axis=0) if len(vals_rec60) > 0 else np.full(len(feat_names), np.nan)

    rec_ic_start = max(0, n_t_all - 484)
    r_o10_full = fast_cs_rank(ctx.tgt_o10, mask=ctx.univ.smallcap_pool, pct=True)
    ic_mean = np.full(len(feat_names), np.nan)
    ic_ir = np.full(len(feat_names), np.nan)
    for f_idx in range(len(feat_names)):
        corrs: list[float] = []
        for t in range(rec_ic_start, max(rec_ic_start, n_t_all - 12)):
            ta, tb = int(X_ext.offsets[t]), int(X_ext.offsets[t + 1])
            if tb - ta < 30:
                continue
            cols = X_ext.col_s[ta:tb]
            fx = vals_all[ta:tb, f_idx].astype(np.float64)
            fy = r_o10_full[t, cols]
            ok = np.isfinite(fx) & np.isfinite(fy)
            if int(np.sum(ok)) < 30:
                continue
            xc = fx[ok] - np.mean(fx[ok])
            yc = fy[ok] - np.mean(fy[ok])
            den = float(np.sqrt(np.sum(xc * xc) * np.sum(yc * yc)))
            if den > 1e-12:
                corrs.append(float(np.sum(xc * yc) / den))
        if len(corrs) >= 20:
            arr_c = np.asarray(corrs, dtype=np.float64)
            ic_mean[f_idx] = float(np.mean(arr_c) * 100.0)
            ic_ir[f_idx] = float(np.mean(arr_c) / max(float(np.std(arr_c, ddof=1)), 1e-8))

    gain_lgbm = np.zeros(len(feat_names), dtype=np.float64)
    gain_et = np.zeros(len(feat_names), dtype=np.float64)
    packed_latest = gather_causal_training_samples(
        X_ext,
        ctx.univ.smallcap_pool,
        ctx.bind_tgts[10],
        ctx.univ.vol_20,
        n_t_all - 1,
        embargo=12,
        train_window=ctx.cfg.train_window,
        stride=10,
        half_life=ctx.cfg.half_life,
    )
    if packed_latest is not None:
        Xl, yl_raw, _yl_shp, wl, _ = packed_latest
        ds_diag = lgb.Dataset(Xl, label=yl_raw, weight=wl, params={"max_bin": 63, "verbose": -1}).construct()
        m_lgb = lgb.train(
            {
                "boosting_type": "gbdt",
                "objective": "regression",
                "learning_rate": 0.04,
                "num_leaves": 12,
                "max_depth": 3,
                "min_data_in_leaf": 200,
                "feature_fraction": 0.45,
                "bagging_fraction": 0.70,
                "bagging_freq": 1,
                "lambda_l1": 2.0,
                "lambda_l2": 120.0,
                "max_bin": 63,
                "extra_trees": False,
                "num_threads": ctx.cfg.num_threads,
                "verbose": -1,
                "deterministic": True,
                "force_col_wise": True,
                "seed": 42,
            },
            ds_diag,
            num_boost_round=105,
        )
        m_et = lgb.train(
            {
                "boosting_type": "gbdt",
                "objective": "regression",
                "learning_rate": 0.04,
                "num_leaves": 16,
                "max_depth": 4,
                "min_data_in_leaf": 250,
                "feature_fraction": 0.35,
                "bagging_fraction": 0.70,
                "bagging_freq": 1,
                "lambda_l1": 2.0,
                "lambda_l2": 150.0,
                "max_bin": 63,
                "extra_trees": True,
                "num_threads": ctx.cfg.num_threads,
                "verbose": -1,
                "deterministic": True,
                "force_col_wise": True,
                "seed": 42,
            },
            ds_diag,
            num_boost_round=130,
        )
        gain_lgbm = m_lgb.feature_importance(importance_type="gain")
        gain_et = m_et.feature_importance(importance_type="gain")
        gain_lgbm = gain_lgbm / max(float(gain_lgbm.sum()), 1e-12) * 100.0
        gain_et = gain_et / max(float(gain_et.sum()), 1e-12) * 100.0
        del ds_diag, m_lgb, m_et, Xl, yl_raw, wl
        gc.collect()

    feat_df = pd.DataFrame(
        {
            "feature": feat_names,
            "group": ["core_64" if i < 64 else "extended_21" for i in range(len(feat_names))],
            "avg_gain_pct": np.round(0.5 * (gain_lgbm + gain_et), 3),
            "rec2y_o10_ic_pct": np.round(ic_mean, 3),
            "rec2y_o10_ir": np.round(ic_ir, 3),
            "nan_full_pct": np.round(nan_all, 2),
            "nan_rec60_pct": np.round(nan_rec60, 2),
            "nan_spike_pct": np.round(nan_rec60 - nan_all, 2),
            "std_rec60": np.round(std_rec60, 4),
        }
    ).sort_values("avg_gain_pct", ascending=False).reset_index(drop=True)

    anomalies = feat_df[
        (feat_df["nan_spike_pct"] > 15.0)
        | (feat_df["nan_rec60_pct"] > 90.0)
        | (feat_df["std_rec60"] < 1e-6)
    ].copy()

    return {
        "n_features": len(feat_names),
        "n_anomalies": int(len(anomalies)),
        "anomalies": anomalies.to_dict(orient="records"),
        "top_gain_features": feat_df.head(15).to_dict(orient="records"),
        "bottom_ic_features": feat_df.dropna(subset=["rec2y_o10_ic_pct"])
        .sort_values("rec2y_o10_ic_pct", ascending=True)
        .head(10)
        .to_dict(orient="records"),
        "feature_df": feat_df,
    }


def inspect_paper_ledgers(equity_data_dir: Path | str) -> dict[str, Any]:
    """Read optional paper-trading ledgers co-located inside the shared dataset (read-only)."""
    root = Path(equity_data_dir)
    out: dict[str, Any] = {}
    eq_p = root / "gmtrade_daily_equity.csv"
    if eq_p.exists():
        try:
            df = pd.read_csv(eq_p)
            out["equity_rows"] = int(len(df))
            out["recent_equity"] = df.tail(10).to_dict(orient="records")
        except Exception as exc:
            out["equity_error"] = str(exc)

    tr_p = root / "gmtrade_daily_trades.csv"
    if tr_p.exists():
        try:
            df = pd.read_csv(tr_p)
            out["trade_rows"] = int(len(df))
            out["recent_trades"] = df.tail(15).to_dict(orient="records")
        except Exception as exc:
            out["trade_error"] = str(exc)

    pos_p = root / "gmtrade_daily_positions.csv"
    if pos_p.exists():
        try:
            df = pd.read_csv(pos_p)
            if not df.empty and "date" in df.columns:
                latest_d = df["date"].max()
                out["latest_position_date"] = str(latest_d)
                out["latest_positions"] = df[df["date"] == latest_d].to_dict(orient="records")
        except Exception as exc:
            out["position_error"] = str(exc)

    return out


def evaluate_score_strategy(
    ctx: ResearchContext,
    score_mat: np.ndarray,
    *,
    name: str,
    ablation: AblationExperimentSpec | None = None,
) -> dict[str, Any]:
    """Simulate a strategy variant from a cross-sectional score matrix and compute full diagnostics."""
    ab = ablation or AblationExperimentSpec(name=name, description="")
    cfg = ctx.cfg

    top_k = ab.top_k if ab.top_k is not None else cfg.top_k
    sell_buffer_k = ab.sell_buffer_k if ab.sell_buffer_k is not None else cfg.sell_buffer_k
    min_hold_days = ab.min_hold_days if ab.min_hold_days is not None else cfg.min_hold_days
    max_ind_weight = ab.max_ind_weight if ab.max_ind_weight is not None else cfg.max_ind_weight
    smooth_days = ab.score_smooth_days if ab.score_smooth_days is not None else cfg.score_smooth_days
    slippage_bps = ab.slippage_bps if ab.slippage_bps is not None else cfg.slippage_bps
    rebalance_buffer = ab.rebalance_buffer if ab.rebalance_buffer is not None else cfg.rebalance_buffer
    frozen_scale = ab.frozen_scale if ab.frozen_scale is not None else cfg.liquidity_frozen_scale

    sc_s = rolling_mean(score_mat, smooth_days, min_p=1) if smooth_days > 1 else score_mat
    w_topk = build_buffered_topk_weights(
        sc_s,
        ctx.univ.tradable_universe,
        ctx.sw_l1,
        top_k=top_k,
        sell_buffer_k=sell_buffer_k,
        max_ind_weight=max_ind_weight,
        min_hold_days=min_hold_days,
        check_every=cfg.check_every,
    )
    if ab.equity_weighting == "inv_vol":
        w_topk = apply_equity_inv_vol_weighting(
            w_topk,
            ctx.univ.vol_20,
            ann_days=cfg.trading_days_per_year,
        )

    if ab.strict_bear_exit:
        bear_mask_eff = build_strict_bear_regime_mask(
            ctx.sc_ew_nav,
            ctx.sc_ew_ma20,
            ctx.sc_ew_ma60,
            ctx.mkt_ew_nav,
            ctx.mkt_ew_ma60,
            ctx.breadth_ma20,
            ctx.sc_ew_ret5,
            ctx.ld_ratio,
            min_dwell=cfg.bear_min_dwell,
            exit_ma20_mult=ab.strict_exit_ma20_mult,
            exit_breadth_min=ab.strict_exit_breadth_min,
            exit_confirm_days=ab.strict_exit_confirm_days,
        )
    else:
        bear_mask_eff = ctx.in_bear

    fe_mask = (
        confirm_consecutive_true(ctx.bear_fast_exit, ab.fast_exit_confirm_days)
        if ab.use_fast_exit
        else np.zeros_like(ctx.bear_fast_exit, dtype=bool)
    )
    frozen_confirm = (
        ab.frozen_confirm_days
        if ab.frozen_confirm_days is not None
        else cfg.liquidity_frozen_confirm_days
    )
    frozen_mask = (
        confirm_consecutive_true(ctx.frozen_liq, frozen_confirm)
        if frozen_confirm > 1
        else ctx.frozen_liq
    )
    w_scaled = apply_regime_state_machine(
        w_topk,
        bear_mask_eff,
        april_mask=ctx.is_april,
        april_scale=cfg.april_scale,
        bear_fast_exit=fe_mask,
        frozen_liquidity=frozen_mask,
        frozen_scale=frozen_scale,
    )

    if ab.half_below_ma60:
        below_ma60 = np.isfinite(ctx.sc_ew_ma60) & (ctx.sc_ew_nav < ctx.sc_ew_ma60)
        is_fast_exit_active = bear_mask_eff & fe_mask
        cap_mask = below_ma60 & (~is_fast_exit_active)
        raw_sc = np.sum(w_scaled, axis=1)
        capped_sc = np.where(cap_mask, np.minimum(raw_sc, float(ab.below_ma60_cap)), raw_sc)
        ratio = np.where(raw_sc > 1e-9, capped_sc / np.where(raw_sc > 1e-9, raw_sc, 1.0), 0.0)
        w_scaled = w_scaled * ratio[:, None]

    if ab.selective_reentry_ramp_days > 1:
        raw_sc = np.sum(w_scaled, axis=1)
        ramped_sc = apply_selective_gradual_reentry_scale(
            raw_sc, bear_mask_eff & fe_mask, ramp_days=ab.selective_reentry_ramp_days
        )
        ratio = np.where(raw_sc > 1e-9, ramped_sc / np.where(raw_sc > 1e-9, raw_sc, 1.0), 0.0)
        w_scaled = w_scaled * ratio[:, None]
    elif ab.reentry_ramp_days > 1:
        raw_sc = np.sum(w_scaled, axis=1)
        ramped_sc = apply_gradual_reentry_scale(raw_sc, ramp_days=ab.reentry_ramp_days)
        ratio = np.where(raw_sc > 1e-9, ramped_sc / np.where(raw_sc > 1e-9, raw_sc, 1.0), 0.0)
        w_scaled = w_scaled * ratio[:, None]

    sim_cfg = SimConfig(
        initial_capital=cfg.initial_capital,
        target_vol=0.25,
        use_instrument_vol_target=False,
        use_strategy_vol_target=False,
        max_leverage=1.0,
        allow_short=False,
        execution_price="next_open",
        rebalance_freq="daily",
        rebalance_buffer=rebalance_buffer,
        lock_suspended=True,
        enforce_price_limits=True,
        lot_size=cfg.lot_size,
        max_adv_pct=cfg.max_adv_pct,
        commission_bps=cfg.commission_bps,
        slippage_bps=slippage_bps,
        stamp_duty_bps=cfg.stamp_duty_bps,
        trading_days_per_year=cfg.trading_days_per_year,
    )
    eq_res = simulate_exposures(ctx.panel_eval, w_scaled[ctx.eval_mask], sim_cfg, name=name)
    eq_ret = eq_res.portfolio["capital_return"].to_numpy(dtype=np.float64)
    eq_open_lev = eq_res.portfolio["open_leverage"].to_numpy(dtype=np.float64)
    sh_ret_eval, sh_cost_bps = get_cached_shield_return(
        ctx,
        shield_pool=ab.shield_pool,
        rebal_weeks=ab.shield_rebal_weeks,
        week_phase=ab.shield_week_phase,
    )
    tot_ret = overlay_idle_cash_with_etf(
        eq_ret,
        eq_open_lev,
        sh_ret_eval,
        sh_cost_bps,
        aligned_at_open=True,
    )
    tot_s = pd.Series(tot_ret, index=ctx.eval_dates)
    eq_s = pd.Series(eq_ret, index=ctx.eval_dates)

    eq_on = np.sum(w_scaled[ctx.eval_mask], axis=1) > 0.05
    sw_idx = np.flatnonzero(eq_on[1:] != eq_on[:-1]) + 1
    sp_starts = np.concatenate([[0], sw_idx])
    sp_ends = np.concatenate([sw_idx, [len(eq_on)]])
    whipsaws = int(np.sum((sp_ends - sp_starts) <= 3))

    oos_ic = float("nan")
    oos_ir = float("nan")
    rec_1y_ic = float("nan")
    rec_1y_ir = float("nan")
    quarterly_ic: dict[str, float] = {}
    if ctx.tgt_o10 is not None and ctx.ind_o10 is not None:
        ic_df = _summarize_model_ics(
            {"score": score_mat},
            ctx.univ.smallcap_pool,
            ctx.tgt_o10,
            ctx.ind_o10,
            ctx.eval_mask,
            ctx.is_slice,
            ctx.oos_slice,
        )
        oos_ic = float(ic_df.loc[0, "OOS_O10_IC%"])
        oos_ir = float(ic_df.loc[0, "OOS_O10_IR"])
        fr_sc = fast_cs_rank(score_mat, mask=ctx.univ.smallcap_pool, pct=True)[ctx.eval_mask]
        fr_o10 = fast_cs_rank(ctx.tgt_o10, mask=ctx.univ.smallcap_pool, pct=True)[ctx.eval_mask]
        daily_ic = pd.Series(fast_rowwise_corr(fr_sc, fr_o10), index=ctx.eval_dates)
        ic_1y = daily_ic.iloc[ctx.recent_1y_slice].dropna()
        if len(ic_1y) > 10:
            rec_1y_ic = round(float(ic_1y.mean() * 100.0), 2)
            rec_1y_ir = round(float(ic_1y.mean() / max(float(ic_1y.std(ddof=1)), 1e-8)), 2)
        idx_naive = daily_ic.index.tz_localize(None)
        q_ser = daily_ic.groupby([idx_naive.year, idx_naive.quarter]).mean() * 100.0
        quarterly_ic = {f"{yr}-Q{qt}": round(float(val), 2) for (yr, qt), val in q_ser.dropna().items()}

    m_full = compute_perf_summary(tot_s, cfg.trading_days_per_year)
    m_is = compute_perf_summary(tot_s.iloc[ctx.is_slice], cfg.trading_days_per_year) if np.any(ctx.is_slice) else {}
    m_oos = compute_perf_summary(tot_s.iloc[ctx.oos_slice], cfg.trading_days_per_year) if np.any(ctx.oos_slice) else {}
    m_1y = compute_perf_summary(tot_s.iloc[ctx.recent_1y_slice], cfg.trading_days_per_year)
    m_2y = compute_perf_summary(tot_s.iloc[ctx.recent_2y_slice], cfg.trading_days_per_year)
    m_eq = compute_perf_summary(eq_s, cfg.trading_days_per_year)
    m_eq_is = compute_perf_summary(eq_s.iloc[ctx.is_slice], cfg.trading_days_per_year) if np.any(ctx.is_slice) else {}
    m_eq_oos = compute_perf_summary(eq_s.iloc[ctx.oos_slice], cfg.trading_days_per_year) if np.any(ctx.oos_slice) else {}
    m_eq_1y = compute_perf_summary(eq_s.iloc[ctx.recent_1y_slice], cfg.trading_days_per_year)
    yr_ret = {str(k): float(v) for k, v in compute_yearly_returns(tot_s).items()}
    eq_yr_ret = {str(k): float(v) for k, v in compute_yearly_returns(eq_s).items()}

    ann_to = round(float(eq_res.portfolio["turnover"].mean() * cfg.trading_days_per_year), 2)
    ord_wk = round(float(count_weekly_orders(w_scaled[ctx.eval_mask], eq_on)), 1)

    summary = {
        "variant": name,
        "full_cagr_pct": m_full.get("CAGR%"),
        "full_sharpe": m_full.get("Sharpe"),
        "full_mdd_pct": m_full.get("MDD%"),
        "is_cagr_pct": m_is.get("CAGR%"),
        "is_sharpe": m_is.get("Sharpe"),
        "is_mdd_pct": m_is.get("MDD%"),
        "oos_cagr_pct": m_oos.get("CAGR%"),
        "oos_sharpe": m_oos.get("Sharpe"),
        "oos_mdd_pct": m_oos.get("MDD%"),
        "rec2y_cagr_pct": m_2y.get("CAGR%"),
        "rec2y_sharpe": m_2y.get("Sharpe"),
        "rec1y_ret_pct": m_1y.get("Total%"),
        "rec1y_sharpe": m_1y.get("Sharpe"),
        "rec1y_mdd_pct": m_1y.get("MDD%"),
        "oos_ic_pct": oos_ic,
        "oos_ir": oos_ir,
        "rec1y_ic_pct": rec_1y_ic,
        "rec1y_ir": rec_1y_ir,
        "ann_turnover": ann_to,
        "orders_wk": ord_wk,
        "switches": int(len(sw_idx)),
        "whipsaw_3d": whipsaws,
    }
    equity_only_summary = {
        "variant": f"{name}__equity_only",
        "full_cagr_pct": m_eq.get("CAGR%"),
        "full_sharpe": m_eq.get("Sharpe"),
        "full_mdd_pct": m_eq.get("MDD%"),
        "is_cagr_pct": m_eq_is.get("CAGR%"),
        "is_sharpe": m_eq_is.get("Sharpe"),
        "is_mdd_pct": m_eq_is.get("MDD%"),
        "oos_cagr_pct": m_eq_oos.get("CAGR%"),
        "oos_sharpe": m_eq_oos.get("Sharpe"),
        "oos_mdd_pct": m_eq_oos.get("MDD%"),
        "rec1y_ret_pct": m_eq_1y.get("Total%"),
        "rec1y_sharpe": m_eq_1y.get("Sharpe"),
        "rec1y_mdd_pct": m_eq_1y.get("MDD%"),
        "ann_turnover": ann_to,
        "switches": int(len(sw_idx)),
        "whipsaw_3d": whipsaws,
    }
    return {
        "summary": summary,
        "equity_only_summary": equity_only_summary,
        "metrics_full": m_full,
        "metrics_is": m_is,
        "metrics_oos": m_oos,
        "metrics_1y": m_1y,
        "metrics_2y": m_2y,
        "metrics_eq": m_eq,
        "yearly_returns": yr_ret,
        "eq_yearly_returns": eq_yr_ret,
        "quarterly_ic": quarterly_ic,
    }


def _blend_probit_submodels(
    submodels: dict[str, np.ndarray],
    mask: np.ndarray,
    weights: tuple[float, float, float],
) -> np.ndarray:
    """Probit-blend cached (lgbm, et, cls) scores with arbitrary non-negative weights."""
    w1, w2, w3 = weights
    out: np.ndarray | None = None
    for key, w in (("lgbm", w1), ("et", w2), ("cls", w3)):
        if w <= 0.0:
            continue
        term = float(w) * probit_rank_score(submodels[key], mask)
        out = term if out is None else (out + term)
    assert out is not None
    return out


def train_model_experiment(
    ctx: ResearchContext,
    spec: ModelExperimentSpec,
    *,
    cached_scores: dict[str, np.ndarray] | None = None,
    submodel_cache: dict[str, dict[str, np.ndarray]] | None = None,
    verbose: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train a single registered model experiment strictly causally and serially."""
    if ctx.X_ext is None or ctx.X_core is None:
        raise ValueError("ResearchContext has no feature matrices built.")

    X_mat = ctx.X_ext if spec.feature_set == "extended" else ctx.X_core
    cache = cached_scores if cached_scores is not None else {}
    sub_cache = submodel_cache if submodel_cache is not None else {}
    eff_seeds = int(spec.n_seeds_override) if spec.n_seeds_override is not None else int(ctx.cfg.n_seeds)
    t0 = time.time()
    extra_meta: dict[str, Any] = {"n_seeds": eff_seeds}

    if spec.kind == "ridge":
        sc = run_walkforward_ridge(
            X_mat,
            ctx.univ.smallcap_pool,
            ctx.univ.smallcap_pool,
            ctx.bind_tgts,
            ctx.univ.vol_20,
            ctx.all_dates,
            horizons=ctx.cfg.horizons,
            horizon_weights=ctx.cfg.horizon_weights,
            refit_months=spec.refit_months,
            train_window=spec.train_window,
            half_life=spec.half_life,
            alpha=spec.ridge_alpha,
        )
    elif spec.kind == "reweight_submodels":
        src = spec.source_model_name
        if src not in sub_cache:
            src_sc, _ = train_model_experiment(
                ctx,
                MODEL_EXPERIMENT_MAP[src],
                cached_scores=cache,
                submodel_cache=sub_cache,
                verbose=verbose,
            )
            cache[src] = src_sc
        sc = _blend_probit_submodels(sub_cache[src], ctx.univ.smallcap_pool, spec.model_weights)
    elif spec.kind == "hybrid_tree_ridge":
        src = spec.source_model_name
        if src not in cache:
            src_sc, _ = train_model_experiment(
                ctx,
                MODEL_EXPERIMENT_MAP[src],
                cached_scores=cache,
                submodel_cache=sub_cache,
                verbose=verbose,
            )
            cache[src] = src_sc
        ridge_cache_key = (
            f"__ridge_{spec.feature_set}_m{spec.refit_months}_w{spec.train_window}_"
            f"hl{int(spec.half_life)}_a{int(spec.ridge_alpha)}"
        )
        if ridge_cache_key not in cache:
            cache[ridge_cache_key] = run_walkforward_ridge(
                X_mat,
                ctx.univ.smallcap_pool,
                ctx.univ.smallcap_pool,
                ctx.bind_tgts,
                ctx.univ.vol_20,
                ctx.all_dates,
                horizons=ctx.cfg.horizons,
                horizon_weights=ctx.cfg.horizon_weights,
                refit_months=spec.refit_months,
                train_window=spec.train_window,
                half_life=spec.half_life,
                alpha=spec.ridge_alpha,
            )
        rw = float(spec.ridge_weight)
        sc = (1.0 - rw) * probit_rank_score(cache[src], ctx.univ.smallcap_pool) + rw * probit_rank_score(
            cache[ridge_cache_key], ctx.univ.smallcap_pool
        )
    elif spec.name == "baseline_prod_85f" and not (spec.lgbm_params or spec.et_params or spec.cls_params):
        cfg_eff = replace(ctx.cfg, model_architecture="legacy_lowvol_three_tree", n_seeds=eff_seeds)
        ens = train_smallcap_ml_ensemble(
            X_mat,
            ctx.univ.smallcap_pool,
            ctx.bind_tgts,
            ctx.univ.vol_20,
            ctx.all_dates,
            cfg_eff,
            predict_start_idx=0,
            verbose=verbose,
        )
        sc = ens["probit_ensemble"]
        sub_cache[spec.name] = {
            "lgbm": ens["lgbm_regression"],
            "et": ens["extratrees_regression"],
            "cls": ens["extratrees_asymmetric_classifier"],
        }
        if ctx.tgt_o10 is not None and ctx.ind_o10 is not None:
            ic_tbl = _summarize_model_ics(
                ens, ctx.univ.smallcap_pool, ctx.tgt_o10, ctx.ind_o10, ctx.eval_mask, ctx.is_slice, ctx.oos_slice
            )
            extra_meta["submodel_ic"] = ic_tbl.to_dict(orient="records")
    else:
        lgbm_kw: dict[str, Any] = {
            "max_depth": 3,
            "num_leaves": 12,
            "min_data_in_leaf": 200,
            "feature_fraction": 0.45 if X_mat.shape[2] > 64 else 0.50,
            "lambda_l2": 120.0,
            "n_rounds": 105,
        }
        lgbm_kw.update(spec.lgbm_params)

        et_kw: dict[str, Any] = {
            "max_depth": 4,
            "num_leaves": 16,
            "min_data_in_leaf": 250,
            "feature_fraction": 0.35 if X_mat.shape[2] > 64 else 0.40,
            "lambda_l2": 150.0,
            "n_rounds": 130,
        }
        et_kw.update(spec.et_params)

        cls_kw = dict(et_kw)
        cls_kw.update(spec.cls_params)

        p1 = run_walkforward_gbdt(
            X_mat,
            ctx.univ.smallcap_pool,
            ctx.univ.smallcap_pool,
            ctx.bind_tgts,
            ctx.univ.vol_20,
            ctx.all_dates,
            refit_months=spec.refit_months,
            train_window=spec.train_window,
            half_life=spec.half_life,
            n_seeds=eff_seeds,
            extra_trees=False,
            num_threads=ctx.cfg.num_threads,
            tag=f"{spec.name}_lgbm",
            verbose=False,
            **lgbm_kw,
        )
        sc1 = combine_gbdt_horizons(
            p1, ctx.univ.smallcap_pool, horizons=ctx.cfg.horizons, horizon_weights=ctx.cfg.horizon_weights
        )
        del p1
        gc.collect()

        p2 = run_walkforward_gbdt(
            X_mat,
            ctx.univ.smallcap_pool,
            ctx.univ.smallcap_pool,
            ctx.bind_tgts,
            ctx.univ.vol_20,
            ctx.all_dates,
            refit_months=spec.refit_months,
            train_window=spec.train_window,
            half_life=spec.half_life,
            n_seeds=eff_seeds,
            extra_trees=True,
            num_threads=ctx.cfg.num_threads,
            tag=f"{spec.name}_et",
            verbose=False,
            **et_kw,
        )
        sc2 = combine_gbdt_horizons(
            p2, ctx.univ.smallcap_pool, horizons=ctx.cfg.horizons, horizon_weights=ctx.cfg.horizon_weights
        )
        del p2
        gc.collect()

        p3 = run_walkforward_asym_binary_gbdt(
            X_mat,
            ctx.univ.smallcap_pool,
            ctx.univ.smallcap_pool,
            ctx.bind_tgts,
            ctx.univ.vol_20,
            ctx.all_dates,
            refit_months=spec.refit_months,
            train_window=spec.train_window,
            half_life=spec.half_life,
            n_seeds=eff_seeds,
            extra_trees=True,
            num_threads=ctx.cfg.num_threads,
            tag=f"{spec.name}_cls",
            verbose=False,
            **cls_kw,
        )
        sc3 = combine_asymmetric_classifier_horizons(
            p3,
            ctx.univ.smallcap_pool,
            w_bot=ctx.cfg.asym_bot_weight,
            horizons=ctx.cfg.horizons,
            horizon_weights=ctx.cfg.horizon_weights,
        )
        del p3
        gc.collect()

        sub_cache[spec.name] = {"lgbm": sc1, "et": sc2, "cls": sc3}
        sc = _blend_probit_submodels(sub_cache[spec.name], ctx.univ.smallcap_pool, spec.model_weights)

    elapsed = round(time.time() - t0, 1)
    extra_meta["elapsed_sec"] = elapsed
    if verbose:
        print(f"  [Model] {spec.name} (seeds={eff_seeds}) finished in {elapsed:.1f}s", flush=True)
    return sc, extra_meta


def _df_to_markdown_table(rows: list[dict[str, Any]], columns: list[str] | None = None) -> str:
    """Render a list of dicts as a compact GitHub-flavored Markdown table without extra deps."""
    if not rows:
        return "_(empty)_"
    cols = columns or list(rows[0].keys())
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for r in rows:
        vals = []
        for c in cols:
            v = r.get(c, "")
            if v is None or (isinstance(v, float) and np.isnan(v)):
                vals.append("")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def render_ai_handoff_markdown(report: dict[str, Any]) -> str:
    """Render a compact, high-density Markdown report built for direct paste/upload to AI."""
    meta = report["meta"]
    is_focused_signoff = bool(meta.get("focused_signoff", False))
    lines: list[str] = [
        "[AI_HANDOFF_BEGIN]",
        "# MyQuant Strategy Research & Diagnostics Handoff",
        (
            f"- generated_utc: `{meta['generated_utc']}` | suite: `{meta['suite']}` | "
            f"data_range: `{meta['data_start']} .. {meta['data_end']}` ({meta['n_days']}d x {meta['n_symbols']} syms)"
        ),
        (
            f"- eval_window: `{meta['eval_start']} .. {meta['eval_end']}` | is_end: `{meta['is_end']}` | "
            f"elapsed_sec: `{meta['elapsed_sec']}`"
        ),
        "",
    ]

    if not is_focused_signoff:
        ledgers = report.get("paper_ledgers") or {}
        if ledgers.get("recent_equity"):
            lines.append("## 0. Paper-Trading Ledger Snapshot (Recent Equity & Trades)")
            eq_cols = [
                c
                for c in ("date", "nav", "daily_ret_pct", "cum_ret_pct", "cash", "n_positions")
                if c in ledgers["recent_equity"][0]
            ]
            lines.append(_df_to_markdown_table(ledgers["recent_equity"][-7:], eq_cols or None))
            if ledgers.get("recent_trades"):
                lines.append("")
                lines.append("Recent trades (tail 10):")
                tr_cols = [
                    c
                    for c in ("date", "symbol", "name", "side", "volume", "price", "amount")
                    if c in ledgers["recent_trades"][0]
                ]
                lines.append(_df_to_markdown_table(ledgers["recent_trades"][-10:], tr_cols or None))
            lines.append("")

        reg = report.get("regime_audit")
        if reg:
            rs = reg["summary"]
            lines.append("## 1. Regime Switch, Consistency & Standalone ETF Shield Audit")
            lines.append(
                f"- switches: `{rs['total_switches']}` (`{rs['switches_per_year']}/yr`) | "
                f"median_spell: `{rs['median_spell_days']}d` | "
                f"whipsaw_le3d: `{rs['whipsaw_spells_le3d']}` (`{rs['whipsaw_share_pct']}%`)"
            )
            lines.append(
                f"- consistency_checks: tail760_refit_drift=`{rs['tail760_refit_drift_days']}/{rs['tail760_refit_checked_days']}` days | "
                f"etf_rebal_lastday_drift=`{rs['etf_rebal_lastday_drift_days']}/{rs['etf_rebal_checked_days']}` days "
                f"(max_L1=`{rs['etf_rebal_max_l1_pct']}%`)"
            )
            lines.append("")
            lines.append("### Recent 10 Trading Days Regime Triggers")
            lines.append(
                _df_to_markdown_table(
                    reg["recent_regime_rows"][-10:],
                    [
                        "date",
                        "regime",
                        "eq_scale",
                        "in_bear",
                        "fast_exit",
                        "sc_vs_ma20_pct",
                        "sc_vs_ma60_pct",
                        "breadth_pct",
                        "mbuy_z",
                        "sc_ret1d_pct",
                    ],
                )
            )
            lines.append("")

        shields = report.get("shield_audit")
        if shields:
            lines.append("### Standalone Macro ETF Shield Comparison (Pure Defensive Leg)")
            lines.append(_df_to_markdown_table(shields))
            lines.append("")

        feat = report.get("feature_audit")
        if feat:
            lines.append("## 2. Feature Health Summary")
            lines.append(f"- total_features: `{feat['n_features']}` | recent_60d_anomalies: `{feat['n_anomalies']}`")
            if feat.get("anomalies"):
                lines.append(
                    _df_to_markdown_table(
                        feat["anomalies"],
                        ["feature", "group", "nan_full_pct", "nan_rec60_pct", "nan_spike_pct", "std_rec60"],
                    )
                )
            lines.append("")

        models = report.get("model_comparison")
        if models:
            lines.append("## 3. Finals Model Comparison (Evaluated Under Unified Strict-Exit Top-20 Framework)")
            lines.append(
                _df_to_markdown_table(
                    models,
                    [
                        "variant",
                        "n_seeds",
                        "full_cagr_pct",
                        "full_sharpe",
                        "full_mdd_pct",
                        "is_cagr_pct",
                        "is_sharpe",
                        "is_mdd_pct",
                        "oos_cagr_pct",
                        "oos_sharpe",
                        "oos_mdd_pct",
                        "rec1y_ret_pct",
                        "rec1y_sharpe",
                        "ann_turnover",
                    ],
                )
            )
            lines.append("")

    frozen_audit = report.get("frozen_liquidity_audit")
    if frozen_audit and not is_focused_signoff:
        lines.append("## 3b. FROZEN_LIQ_HALF Causal Evidence Audit")
        lines.append(
            _df_to_markdown_table(
                frozen_audit,
                [
                    "window",
                    "frozen_days",
                    "frozen_share_pct",
                    "frozen_spells",
                    "median_spell_days",
                    "frozen_sc_next1d_bps",
                    "frozen_etf_next1d_bps",
                    "frozen_sc_minus_etf_bps",
                    "normal_sc_next1d_bps",
                ],
            )
        )
        lines.append("")

    abls = report.get("ablation_comparison")
    if abls:
        heading = (
            "## 1. Full-Period, In-Sample (IS), Blind OOS & Recent-1Y Ablation Scorecard"
            if is_focused_signoff
            else "## 4. Macro ETF Shield, Bear Exit & Execution Ablations (Full / IS / OOS / Recent-1Y)"
        )
        lines.append(heading)
        if meta.get("primary_model"):
            lines.append(f"- model: `{meta['primary_model']}` (n_seeds=`{meta.get('primary_model_n_seeds', 2)}`)")
        table_rows = list(abls)
        eq_ref = report.get("equity_leg_summary")
        if eq_ref:
            table_rows.append(eq_ref)
        lines.append(
            _df_to_markdown_table(
                table_rows,
                [
                    "variant",
                    "full_cagr_pct",
                    "full_sharpe",
                    "full_mdd_pct",
                    "is_cagr_pct",
                    "is_sharpe",
                    "is_mdd_pct",
                    "oos_cagr_pct",
                    "oos_sharpe",
                    "oos_mdd_pct",
                    "rec1y_ret_pct",
                    "rec1y_sharpe",
                    "ann_turnover",
                ],
            )
        )
        lines.append("")

    yearly_table = report.get("ablation_yearly_table")
    if yearly_table:
        heading_yr = (
            "## 2. Calendar-Year Returns Comparison (IS: <= 2022 | Blind OOS: >= 2023)"
            if is_focused_signoff
            else "## 4b. Calendar-Year Returns Breakdown (%)"
        )
        lines.append(heading_yr)
        lines.append(_df_to_markdown_table(yearly_table))
        lines.append("")

    cand = report.get("candidate_summary")
    if cand and not is_focused_signoff:
        lines.append("## 5. Final Go-Live Championship Scorecard (All Finalist Models x Best Execution + 20 bps Stress)")
        lines.append(f"- champion_model: `{cand['best_model']}` | best_ablation: `{cand['best_ablation']}`")
        lines.append(
            _df_to_markdown_table(
                cand["rows"],
                [
                    "variant",
                    "full_cagr_pct",
                    "full_sharpe",
                    "full_mdd_pct",
                    "is_cagr_pct",
                    "is_sharpe",
                    "is_mdd_pct",
                    "oos_cagr_pct",
                    "oos_sharpe",
                    "oos_mdd_pct",
                    "rec1y_ret_pct",
                    "rec1y_sharpe",
                    "ann_turnover",
                ],
            )
        )
        lines.append("")

    alt = report.get("alternative_strategies")
    if alt:
        am = alt.get("meta", {})
        lines.append("## 1. Orthogonal Multi-Strategy Standalone Scorecard (8 bps Realistic + 20 bps OOS Stress)")
        lines.append(
            f"- evaluated_alternatives: `{am.get('n_strategies')}` | "
            f"champion_april_ann: `{am.get('champ_april_ann_pct')}%` | "
            f"champion_shield_days: `{am.get('champ_off_days_pct')}%` (ret=`{am.get('champ_off_ann_pct')}%`)"
        )
        lines.append(
            _df_to_markdown_table(
                alt.get("standalone_scorecard", []),
                [
                    "strategy",
                    "family",
                    "full_cagr_pct",
                    "full_sharpe",
                    "full_mdd_pct",
                    "full_calmar",
                    "is_sharpe",
                    "oos_cagr_pct",
                    "oos_sharpe",
                    "oos_mdd_pct",
                    "rec1y_ret_pct",
                    "ann_turnover",
                    "slip20_oos_sharpe",
                ],
            )
        )
        lines.append("")

        comp = alt.get("complementarity_table", [])
        if comp:
            lines.append("## 2. Complementarity, Gap-Filling & Portfolio Blend Audit vs Small-Cap Champion")
            lines.append(
                _df_to_markdown_table(
                    comp,
                    [
                        "strategy",
                        "corr_full",
                        "corr_oos",
                        "corr_champ_dd",
                        "april_ann_pct",
                        "champ_off_ann_pct",
                        "b50_oos_sh",
                        "b50_oos_mdd_pct",
                        "vp_oos_sh",
                        "vp_oos_mdd_pct",
                        "vp_oos_calmar",
                        "delta_full_sh",
                        "delta_oos_sh",
                    ],
                )
            )
            lines.append("")

        ms = alt.get("multi_sleeve_portfolios", [])
        if ms:
            lines.append("## 3. Canonical Multi-Sleeve Portfolios (3-to-5 Orthogonal Pillars, Zero OOS Peeking)")
            lines.append(
                _df_to_markdown_table(
                    ms,
                    [
                        "strategy",
                        "full_cagr_pct",
                        "full_sharpe",
                        "full_mdd_pct",
                        "full_calmar",
                        "is_sharpe",
                        "oos_cagr_pct",
                        "oos_sharpe",
                        "oos_mdd_pct",
                        "rec1y_ret_pct",
                    ],
                )
            )
            lines.append("")

        yr_alt = alt.get("yearly_returns", [])
        if yr_alt:
            lines.append("## 4. Calendar-Year Returns Comparison (IS: <= 2022 | Blind OOS: >= 2023)")
            lines.append(_df_to_markdown_table(yr_alt))
            lines.append("")

        corr_mat = alt.get("oos_correlation_matrix", [])
        if corr_mat:
            lines.append("## 5. Pairwise OOS Daily Return Correlation Matrix")
            names_c = [str(r["strategy"]) for r in corr_mat]
            codes_c = [f"S{i}" for i in range(len(names_c))]
            legend = " | ".join(f"`{c}`={nm}" for c, nm in zip(codes_c, names_c))
            lines.append(f"- Legend: {legend}")
            compact_rows: list[dict[str, Any]] = []
            for code_i, row_c in zip(codes_c, corr_mat):
                cr_out: dict[str, Any] = {"id": code_i}
                for code_j, nm_j in zip(codes_c, names_c):
                    v = row_c.get(nm_j)
                    cr_out[code_j] = f"{v:.2f}" if isinstance(v, (int, float)) else ""
                compact_rows.append(cr_out)
            lines.append(_df_to_markdown_table(compact_rows, ["id", *codes_c]))
            lines.append("")

    trinity = report.get("trinity_lab")
    if trinity:
        tm = trinity.get("meta", {})
        lines.append("## 1. Mid-Large Cap 65-Feature ML Architecture Showdown (Top-50% / Top-35%, 0% Small-Cap Overlap)")
        lines.append(
            f"- is_selected_model: `{tm.get('is_selected_midlarge_model')}` | "
            f"is_selected_ablation: `{tm.get('is_selected_midlarge_ablation')}` | "
            f"is_selected_allweather: `{tm.get('is_selected_allweather')}`"
        )
        ml_cols = [
            "variant",
            "full_cagr_pct",
            "full_sharpe",
            "full_mdd_pct",
            "is_sharpe",
            "oos_cagr_pct",
            "oos_sharpe",
            "oos_mdd_pct",
            "rec1y_ret_pct",
            "ann_turnover",
            "slip20_oos_sharpe",
            "corr_champ_oos",
            "april_ann_pct",
        ]
        lines.append(_df_to_markdown_table(trinity.get("midlarge_model_showdown", []), ml_cols))
        lines.append("")

        lines.append("## 2. Mid-Large Cap Dedicated Bear Shield & Weighting Ablations (IS-Selected Winner)")
        lines.append(_df_to_markdown_table(trinity.get("midlarge_portfolio_ablations", []), ml_cols))
        lines.append("")

        lines.append("## 3. Domestic All-Weather Spot-ETF Engine Variants (5 bps Normal + 20 bps Stress)")
        lines.append(
            _df_to_markdown_table(
                trinity.get("allweather_variants", []),
                [
                    "variant",
                    "full_cagr_pct",
                    "full_sharpe",
                    "full_mdd_pct",
                    "full_calmar",
                    "is_sharpe",
                    "oos_cagr_pct",
                    "oos_sharpe",
                    "oos_mdd_pct",
                    "rec1y_ret_pct",
                    "ann_turnover",
                    "slip20_oos_sharpe",
                    "corr_sc_oos",
                    "corr_ml_oos",
                ],
            )
        )
        lines.append("")

        lines.append("## 4. Trinity Multi-Engine Live Allocation Matrix (Small-Cap + Mid-Large ML + All-Weather)")
        lines.append(
            _df_to_markdown_table(
                trinity.get("trinity_allocations", []),
                [
                    "variant",
                    "full_cagr_pct",
                    "full_sharpe",
                    "full_mdd_pct",
                    "full_calmar",
                    "is_sharpe",
                    "oos_cagr_pct",
                    "oos_sharpe",
                    "oos_mdd_pct",
                    "oos_calmar",
                    "rec1y_ret_pct",
                    "slip20_oos_sharpe",
                ],
            )
        )
        lines.append("")

        yr_tr = trinity.get("trinity_yearly_returns", [])
        if yr_tr:
            lines.append("## 5. Trinity Portfolio Calendar-Year Returns (IS: <= 2022 | Blind OOS: >= 2023)")
            lines.append(_df_to_markdown_table(yr_tr))
            lines.append("")

        p_corr = trinity.get("pillar_oos_correlation", [])
        if p_corr:
            lines.append("## 6. Three-Pillar Blind OOS Daily Return Correlation Matrix")
            lines.append(_df_to_markdown_table(p_corr))
            lines.append("")

    relay = report.get("relay_lab")
    if relay:
        rm = relay.get("meta", {})
        lines.append("## 1. Small-Cap Off-Day Forensic Audit (Annualized Return % by Exact Regime Bucket)")
        lines.append(
            f"- sc_active_days: `{rm.get('sc_active_days_pct')}%` | "
            f"sc_off_days: `{rm.get('sc_off_days_pct')}%` | "
            f"variants_tested: `{rm.get('n_variants')}`"
        )
        lines.append(_df_to_markdown_table(relay.get("off_day_forensic_audit", [])))
        lines.append("")

        lines.append("## 2. Full-Throttle Dynamic Relay & Shield Upgrade Scorecard (Unified 8 bps + 20 bps Execution)")
        lines.append(
            _df_to_markdown_table(
                relay.get("relay_scorecard", []),
                [
                    "variant",
                    "group",
                    "full_cagr_pct",
                    "full_sharpe",
                    "full_mdd_pct",
                    "full_calmar",
                    "is_cagr_pct",
                    "is_sharpe",
                    "oos_cagr_pct",
                    "oos_sharpe",
                    "oos_mdd_pct",
                    "rec1y_ret_pct",
                    "slip20_full_cagr",
                    "slip20_oos_sh",
                ],
            )
        )
        lines.append("")

        lines.append("## 3. Switching Friction, Exposure Share & Off-Day Realized Return Audit")
        lines.append(
            _df_to_markdown_table(
                relay.get("relay_friction_audit", []),
                [
                    "variant",
                    "sc_days_pct",
                    "ml_relay_days_pct",
                    "shield_days_pct",
                    "state_switches",
                    "ann_turnover",
                    "orders_wk",
                    "off_day_ann_pct",
                    "slip20_cagr_drag",
                ],
            )
        )
        lines.append("")

        yr_rl = relay.get("relay_yearly_returns", [])
        if yr_rl:
            lines.append("## 4. Calendar-Year Returns Comparison (IS: <= 2022 | Blind OOS: >= 2023)")
            lines.append(_df_to_markdown_table(yr_rl))
            lines.append("")

    profit_exit = report.get("profit_exit_lab")
    if profit_exit:
        pm = profit_exit.get("meta", {})
        lines.append("## 1. Baseline Exit Forensic Audit (Every Production Sell Event & Post-Exit T+5/10/20 Drift)")
        lines.append(
            f"- variants_tested: `{pm.get('n_variants')}` | "
            f"is_selected_exit: `{pm.get('is_selected_exit')}` | "
            f"is_selected_sizing: `{pm.get('is_selected_sizing')}` | "
            f"is_selected_regime: `{pm.get('is_selected_regime')}` | "
            f"is_selected_model: `{pm.get('is_selected_model')}`"
        )
        lines.append(
            _df_to_markdown_table(
                profit_exit.get("exit_forensic_audit", []),
                [
                    "exit_reason",
                    "exits",
                    "share_pct",
                    "avg_hold_d",
                    "realized_ret_pct",
                    "fwd5_pct",
                    "fwd10_pct",
                    "fwd20_pct",
                    "fwd20_excess_pct",
                    "missed_20pct_winner_rate",
                    "oos_fwd20_pct",
                ],
            )
        )
        lines.append("")

        lines.append("## 2. Macro Off-Regime Whipsaw Audit (Avoided Loss vs Missed Rally per Spell)")
        lines.append(_df_to_markdown_table(profit_exit.get("regime_whipsaw_audit", [])))
        lines.append("")

        lines.append("## 3. Profit Capture & Exit Upgrade Scorecard (8 bps Realistic + 20 bps Stress)")
        lines.append(
            _df_to_markdown_table(
                profit_exit.get("ablation_scorecard", []),
                [
                    "variant",
                    "group",
                    "full_cagr_pct",
                    "full_sharpe",
                    "full_mdd_pct",
                    "full_calmar",
                    "is_cagr_pct",
                    "is_sharpe",
                    "oos_cagr_pct",
                    "oos_sharpe",
                    "oos_mdd_pct",
                    "rec1y_ret_pct",
                    "slip20_full_cagr",
                    "slip20_oos_sh",
                ],
            )
        )
        lines.append("")

        lines.append("## 4. Realized Round-Trip Trade Payoff, Win Rate & Big-Winner Capture (>=20% / >=50%)")
        lines.append(
            _df_to_markdown_table(
                profit_exit.get("trade_profit_profiles", []),
                [
                    "variant",
                    "closed_trades",
                    "avg_hold_d",
                    "win_trade_pct",
                    "avg_win_pct",
                    "avg_loss_pct",
                    "payoff_ratio",
                    "big_win_20pct_cnt",
                    "big_win_50pct_cnt",
                    "max_trade_pct",
                    "ann_turnover",
                    "eq_exposure_pct",
                ],
            )
        )
        lines.append("")

        yr_pe = profit_exit.get("key_yearly_returns", [])
        if yr_pe:
            lines.append("## 5. Key Candidates Calendar-Year Returns (IS: <= 2022 | Blind OOS: >= 2023)")
            lines.append(_df_to_markdown_table(yr_pe))
            lines.append("")

    upside = report.get("upside_model_lab")
    if upside:
        um = upside.get("meta", {})
        lines.append("## 1. Model Rank IC / IR & OOS Top-20 Right-Tail Winner Hit-Rate Audit")
        lines.append(
            f"- variants_tested: `{um.get('n_variants')}` | "
            f"eff_seeds: `{um.get('eff_seeds')}` | "
            f"is_selected_upside_model: `{um.get('is_selected_upside_model')}` | "
            f"oos_corr_prod_vs_upside: `{um.get('oos_corr_prod_vs_upside')}`"
        )
        lines.append(
            _df_to_markdown_table(
                upside.get("model_ic_diagnostics", []),
                [
                    "model",
                    "is_o10_ic_pct",
                    "oos_o10_ic_pct",
                    "oos_o10_ir",
                    "is_o20_ic_pct",
                    "oos_o20_ic_pct",
                    "oos_o20_ir",
                    "oos_top20_hit_top15_pct",
                    "oos_top20_mean_20d_pct",
                ],
            )
        )
        lines.append("")

        lines.append("## 2. Target-Lock Decomposition, Full-3 Upside & Dual-Engine Sleeve Scorecard (8 bps + 20 bps)")
        lines.append(
            _df_to_markdown_table(
                upside.get("upside_scorecard", []),
                [
                    "variant",
                    "group",
                    "full_cagr_pct",
                    "full_sharpe",
                    "full_mdd_pct",
                    "full_calmar",
                    "is_cagr_pct",
                    "is_sharpe",
                    "oos_cagr_pct",
                    "oos_sharpe",
                    "oos_mdd_pct",
                    "rec1y_ret_pct",
                    "slip20_full_cagr",
                    "slip20_oos_sh",
                    "ann_turnover",
                ],
            )
        )
        lines.append("")

        lines.append("## 3. Realized Round-Trip Trade Payoff, Win Rate & Big-Winner Capture (>=20% / >=50%)")
        lines.append(
            _df_to_markdown_table(
                upside.get("trade_profit_profiles", []),
                [
                    "variant",
                    "closed_trades",
                    "avg_hold_d",
                    "win_trade_pct",
                    "avg_win_pct",
                    "avg_loss_pct",
                    "payoff_ratio",
                    "big_win_20pct_cnt",
                    "big_win_50pct_cnt",
                    "max_trade_pct",
                    "ann_turnover",
                ],
            )
        )
        lines.append("")

        yr_up = upside.get("key_yearly_returns", [])
        if yr_up:
            lines.append("## 4. Key Candidates Calendar-Year Returns (IS: <= 2022 | Blind OOS: >= 2023)")
            lines.append(_df_to_markdown_table(yr_up))
            lines.append("")

    signoff = report.get("champion_signoff_lab")
    if signoff:
        sm = signoff.get("meta", {})
        lines.append("## 1. Champion Finalists Scorecard (With Macro Shield vs 0% Zero-Return Cash, 8 bps + 20 bps)")
        lines.append(
            f"- candidates: `{sm.get('n_candidates')}` | "
            f"indep_seeds: `{sm.get('n_indep_seeds')}` | "
            f"robustness_checks: `{sm.get('n_robustness_checks')}`"
        )
        lines.append(_df_to_markdown_table(signoff.get("champion_scorecard", [])))
        lines.append("")

        lines.append("## 2. Macro ETF Shield De-Bubbling Audit (Actual Shield vs Money Market vs 0% Cash vs -5%/yr Bear Shield vs Always-On)")
        lines.append(_df_to_markdown_table(signoff.get("shield_dependency_audit", [])))
        lines.append("")

        lines.append("## 3. Annual Equity-vs-Shield Return Attribution for Champion (upside_et2_top20_2seed vs Benchmarks)")
        lines.append(_df_to_markdown_table(signoff.get("annual_equity_vs_shield", [])))
        lines.append("")

        lines.append("## 4. Seed Variance & Parameter Neighborhood Plateau Audit (upside_et2_10_20_40)")
        lines.append(_df_to_markdown_table(signoff.get("robustness_audit", [])))
        lines.append("")

        lines.append("## 5. Slippage (8/15/20/30 bps) & Capital Capacity (1M / 5M / 20M CNY) Stress Grid")
        lines.append(_df_to_markdown_table(signoff.get("capacity_friction_audit", [])))
        lines.append("")

        lines.append("## 6. Historical Crisis & Policy Surge Window Stress Audit (Cum Return% & Max Drawdown%)")
        lines.append(_df_to_markdown_table(signoff.get("crisis_window_audit", [])))
        lines.append("")

        lines.append("## 7. Calendar-Year Returns Comparison (With Macro Shield)")
        lines.append(_df_to_markdown_table(signoff.get("yearly_returns_with_shield", [])))
        lines.append("")

        lines.append("## 8. Calendar-Year Returns Comparison (Pure Equity Leg Only, 0% Idle Cash)")
        lines.append(_df_to_markdown_table(signoff.get("yearly_returns_zero_cash", [])))
        lines.append("")

    cont = report.get("continuous_portfolio_lab")
    if cont:
        cm = cont.get("meta", {})
        is_r9 = int(cm.get("round") or 0) >= 9
        lines.append("## 1. Continuous Portfolio Control Refinement & Sign-Off Scorecard (IS <= 2022 | Blind OOS >= 2023)")
        lines.append(
            f"- is_selected_champion: `{cm.get('is_selected_champion')}` | "
            f"variants: `{cm.get('n_ablation_variants')}` | "
            f"rt_seeds: `{cm.get('rt_seeds')}`"
        )
        lines.append(_df_to_markdown_table(cont.get("ablation_ladder", [])))
        lines.append("")

        lines.append("## 2. Rigidity & Factor-Crowding Forensic Audit (Pairwise Corr, PC1 Share, Cliff Switches)")
        lines.append(_df_to_markdown_table(cont.get("portfolio_structure_audit", [])))
        lines.append("")

        lines.append("## 3. Trade-Level Payoff Profile (Holding Days, Payoff Ratio, Big-Winner Capture)")
        lines.append(_df_to_markdown_table(cont.get("trade_profit_profiles", [])))
        lines.append("")

        if is_r9:
            lines.append("## 4. Macro ETF Shield De-Bubbling Audit (6 Idle-Cash Regimes: Actual / Smooth / Bond / MM / 0% Cash / -5% Bear)")
            lines.append(_df_to_markdown_table(cont.get("shield_debubble_audit", [])))
            lines.append("")

            lines.append("## 5. Institutional Capital Capacity (0.5M-20M CNY) x Slippage (8-30 bps) Stress Grid")
            lines.append(_df_to_markdown_table(cont.get("capacity_friction_grid", [])))
            lines.append("")

            lines.append("## 6. Per-Seed Stability (4 Disjoint Seeds), Monthly Win-Rate & Max Underwater Recovery Audit")
            lines.append(_df_to_markdown_table(cont.get("seed_monthly_underwater_audit", [])))
            lines.append("")
        else:
            lines.append("## 4. Standalone Macro ETF Shield Comparison (Prod Top-2 vs Smooth Continuous)")
            lines.append(_df_to_markdown_table(cont.get("shield_comparison", [])))
            lines.append("")

            lines.append("## 5. IS-Selected Champion Blind OOS Stress Showdown (8 bps vs 20 bps, Shield & 0% Cash)")
            lines.append(_df_to_markdown_table(cont.get("stress_showdown", [])))
            lines.append("")

            lines.append("## 6. Parameter Neighborhood Plateau Audit (Around IS-Selected Champion)")
            lines.append(_df_to_markdown_table(cont.get("plateau_audit", [])))
            lines.append("")

        lines.append("## 7. Historical Crisis & Policy Surge Window Stress Audit (Cum Return% & Max Drawdown%)")
        lines.append(_df_to_markdown_table(cont.get("crisis_window_audit", [])))
        lines.append("")

        lines.append("## 8. Calendar-Year Returns Comparison (With Macro Shield)")
        lines.append(_df_to_markdown_table(cont.get("yearly_returns_with_shield", [])))
        lines.append("")

        lines.append("## 9. Calendar-Year Returns Comparison (Pure Equity Leg Only, 0% Idle Cash)")
        lines.append(_df_to_markdown_table(cont.get("yearly_returns_zero_cash", [])))
        lines.append("")

    breadth = report.get("portfolio_breadth_lab")
    if breadth:
        bm = breadth.get("meta", {})
        lines.append("## 1. Portfolio Breadth Sweep Scorecard (20-60 Stocks, Step 5 | IS <= 2022 | OOS >= 2023)")
        lines.append(
            f"- breadth_grid: `{bm.get('target_breadth_grid')}` | "
            f"variants: `{bm.get('n_variants')}` | "
            f"n_seeds: `{bm.get('n_seeds')}` | "
            f"base_capital_cny: `{bm.get('base_capital_cny')}`"
        )
        lines.append(_df_to_markdown_table(breadth.get("breadth_scorecard", [])))
        lines.append("")

        lines.append("## 2. Portfolio Structure, Diversification & Liquidity Footprint Audit")
        lines.append(_df_to_markdown_table(breadth.get("portfolio_structure_audit", [])))
        lines.append("")

        lines.append("## 3. Institutional Capital Capacity (1M-100M CNY) x Slippage (8/15/25 bps) Frontier")
        lines.append(_df_to_markdown_table(breadth.get("capacity_friction_grid", [])))
        lines.append("")

        lines.append("## 4. Per-Seed Stability, Monthly Win-Rate & Max Underwater Recovery Audit")
        lines.append(_df_to_markdown_table(breadth.get("seed_stability_audit", [])))
        lines.append("")

        lines.append("## 5. Historical Crisis & Policy Surge Window Stress Audit (Cum Return% / Max Drawdown%)")
        lines.append(_df_to_markdown_table(breadth.get("crisis_window_audit", [])))
        lines.append("")

        lines.append("## 6. Calendar-Year Returns Comparison (With Macro Shield)")
        lines.append(_df_to_markdown_table(breadth.get("yearly_returns_with_shield", [])))
        lines.append("")

        lines.append("## 7. Calendar-Year Returns Comparison (Pure Equity Leg Only, 0% Idle Cash)")
        lines.append(_df_to_markdown_table(breadth.get("yearly_returns_zero_cash", [])))
        lines.append("")

    adapt = report.get("adaptive_capacity_lab")
    if adapt:
        am = adapt.get("meta", {})
        lines.append("## 1. Closed-Loop Compounding Lifecycle Evolution (1M -> 100M CNY Start | Sqrt Impact + STAR 200-Share Lot)")
        lines.append(
            f"- variants: `{am.get('n_variants')}` | "
            f"n_seeds: `{am.get('n_seeds')}` | "
            f"impact_coeff: `{am.get('impact_coeff')}` | "
            f"star_200_lot: `{am.get('enforce_star_200_lot')}` (STAR symbols: `{am.get('star_symbol_count')}`)"
        )
        lines.append(_df_to_markdown_table(adapt.get("lifecycle_compounding_audit", [])))
        lines.append("")

        lines.append("## 2. Stationary Constant-AUM Capacity Frontier (1M -> 200M CNY | Sqrt Impact + STAR 200-Share Lot)")
        lines.append(_df_to_markdown_table(adapt.get("constant_aum_frontier", [])))
        lines.append("")

        lines.append("## 3. Slippage & Square-Root Market-Impact Sensitivity (Fixed 8bps vs Fixed 15bps vs Sqrt Impact)")
        lines.append(_df_to_markdown_table(adapt.get("impact_sensitivity_audit", [])))
        lines.append("")

        lines.append("## 4. Lifecycle Breadth Smoothness, Diversification & STAR 200-Share Lot Audit")
        lines.append(_df_to_markdown_table(adapt.get("smoothness_and_lot_audit", [])))
        lines.append("")

        lines.append("## 5. Per-Seed Stability, Monthly Win-Rate & Max Underwater Recovery (1M Lifecycle & 50M Constant AUM)")
        lines.append(_df_to_markdown_table(adapt.get("seed_stability_audit", [])))
        lines.append("")

        lines.append("## 6. Historical Crisis & Policy Surge Window Stress Audit (Cum Return% / Max Drawdown%)")
        lines.append(_df_to_markdown_table(adapt.get("crisis_window_audit", [])))
        lines.append("")

        lines.append("## 7. Calendar-Year Returns Comparison (1M CNY Compounding Lifecycle, With Macro Shield)")
        lines.append(_df_to_markdown_table(adapt.get("yearly_returns_1m_lifecycle", [])))
        lines.append("")

        lines.append("## 8. Calendar-Year Returns Comparison (50M CNY Constant AUM, With Macro Shield)")
        lines.append(_df_to_markdown_table(adapt.get("yearly_returns_50m_constant_aum", [])))
        lines.append("")

    pool_lab = report.get("pool_liquidity_expansion_lab")
    if pool_lab:
        pm = pool_lab.get("meta", {})
        lines.append(
            "## 1. Baseline 40% Pool: Per-Stock ADV Gate x MinK (20/30/35/40) x Staged Entry Ramp (1d/2d/3d)"
        )
        lines.append(
            f"- pools_mv_pct: `{pm.get('pool_mv_pct_grid')}` | "
            f"variants: `{pm.get('n_variants')}` | "
            f"n_seeds: `{pm.get('n_seeds')}` | "
            f"impact_coeff: `{pm.get('impact_coeff')}` | "
            f"star_200_lot: `{pm.get('enforce_star_200_lot')}`"
        )
        lines.append(_df_to_markdown_table(pool_lab.get("core_mv40_variants", [])))
        lines.append("")

        lines.append("## 2. Multi-Pool Showdown: Bottom 40% vs 50% vs 60% Market-Cap Pools (1M / 20M / 100M / 200M CNY)")
        lines.append(_df_to_markdown_table(pool_lab.get("cross_pool_showdown", [])))
        lines.append("")

        lines.append("## 3. Staged Entry Ramp Impact Audit (1d vs 2d vs 3d Entry | Instant 1d Risk-Off Exit)")
        lines.append(_df_to_markdown_table(pool_lab.get("entry_ramp_audit", [])))
        lines.append("")

        lines.append("## 4. Per-Seed Stability, Monthly Win-Rate & Max Underwater Recovery Across Pools (1M Life & 100M AUM)")
        lines.append(_df_to_markdown_table(pool_lab.get("seed_stability_audit", [])))
        lines.append("")

        lines.append("## 5. Historical Crisis & Policy Surge Window Stress Audit (Cum Return% / Max Drawdown%)")
        lines.append(_df_to_markdown_table(pool_lab.get("crisis_window_audit", [])))
        lines.append("")

        lines.append("## 6. Calendar-Year Returns Comparison (1M CNY Compounding Lifecycle, With Macro Shield)")
        lines.append(_df_to_markdown_table(pool_lab.get("yearly_returns_1m_lifecycle", [])))
        lines.append("")

        lines.append("## 7. Calendar-Year Returns Comparison (100M CNY Constant AUM, With Macro Shield)")
        lines.append(_df_to_markdown_table(pool_lab.get("yearly_returns_100m_constant_aum", [])))
        lines.append("")

    adv_lab = report.get("adv_cap_sensitivity_lab")
    if adv_lab:
        am = adv_lab.get("meta", {})
        lines.append(
            "## 1. Closed-Loop Compounding Lifecycle (1M -> 30M Start | ADV Cap 0.5% -> 2.5%, MinK 30 vs 20)"
        )
        lines.append(
            f"- adv_cap_pct_grid: `{am.get('adv_cap_pct_grid')}` | "
            f"variants: `{am.get('n_variants')}` | "
            f"n_seeds: `{am.get('n_seeds')}` | "
            f"impact_coeff: `{am.get('impact_coeff')}` | "
            f"star_200_lot: `{am.get('enforce_star_200_lot')}`"
        )
        lines.append(_df_to_markdown_table(adv_lab.get("lifecycle_compounding_audit", [])))
        lines.append("")

        lines.append("## 2. Year-by-Year Average Active Holdings Trajectory (1M CNY Compounding Lifecycle)")
        lines.append(_df_to_markdown_table(adv_lab.get("yearly_holdings_1m_lifecycle", [])))
        lines.append("")

        lines.append("## 3. Stationary Constant-AUM Capacity Frontier (1M -> 100M CNY | Sqrt Impact + STAR 200-Share Lot)")
        lines.append(_df_to_markdown_table(adv_lab.get("constant_aum_frontier", [])))
        lines.append("")

        lines.append("## 4. Per-Seed Stability, Monthly Win-Rate & Max Underwater Recovery (1M Life & 25M ConstAUM)")
        lines.append(_df_to_markdown_table(adv_lab.get("seed_stability_audit", [])))
        lines.append("")

        lines.append("## 5. Historical Crisis & Policy Surge Window Stress Audit (Cum Return% / Max Drawdown%)")
        lines.append(_df_to_markdown_table(adv_lab.get("crisis_window_audit", [])))
        lines.append("")

        lines.append("## 6. Calendar-Year Returns Comparison (1M CNY Compounding Lifecycle, With Macro Shield)")
        lines.append(_df_to_markdown_table(adv_lab.get("yearly_returns_1m_lifecycle", [])))
        lines.append("")

        lines.append("## 7. Calendar-Year Returns Comparison (25M CNY Constant AUM, With Macro Shield)")
        lines.append(_df_to_markdown_table(adv_lab.get("yearly_returns_25m_constant_aum", [])))
        lines.append("")

    dec_lab = report.get("decoupled_adv_gate_lab")
    if dec_lab:
        dm = dec_lab.get("meta", {})
        lines.append(
            "## 1. Closed-Loop Compounding Lifecycle (1M -> 30M Start | Decoupled ADV Cap x Fixed Per-Stock Gate)"
        )
        lines.append(
            f"- variants: `{dm.get('n_variants')}` | "
            f"n_seeds: `{dm.get('n_seeds')}` | "
            f"impact_coeffs: `{dm.get('impact_coeffs')}` | "
            f"star_200_lot: `{dm.get('enforce_star_200_lot')}`"
        )
        lines.append(_df_to_markdown_table(dec_lab.get("lifecycle_compounding_audit", [])))
        lines.append("")

        lines.append("## 2. Year-by-Year Average Active Holdings Trajectory (1M CNY Compounding Lifecycle)")
        lines.append(_df_to_markdown_table(dec_lab.get("yearly_holdings_1m_lifecycle", [])))
        lines.append("")

        lines.append("## 3. Stationary Constant-AUM Capacity Frontier (10M -> 200M CNY | Sqrt Impact + STAR 200-Share Lot)")
        lines.append(_df_to_markdown_table(dec_lab.get("constant_aum_frontier", [])))
        lines.append("")

        lines.append("## 4. Execution Impact Stress Audit (Full-Day TWAP 0.25 vs 30m Open 0.50 vs 5m Open 0.75)")
        lines.append(_df_to_markdown_table(dec_lab.get("execution_impact_stress", [])))
        lines.append("")

        lines.append("## 5. Per-Seed Stability, Monthly Win-Rate & Max Underwater Recovery (1M Life & 100M ConstAUM)")
        lines.append(_df_to_markdown_table(dec_lab.get("seed_stability_audit", [])))
        lines.append("")

        lines.append("## 6. Historical Crisis & Policy Surge Window Stress Audit (Cum Return% / Max Drawdown%)")
        lines.append(_df_to_markdown_table(dec_lab.get("crisis_window_audit", [])))
        lines.append("")

        lines.append("## 7. Calendar-Year Returns Comparison (1M CNY Compounding Lifecycle, With Macro Shield)")
        lines.append(_df_to_markdown_table(dec_lab.get("yearly_returns_1m_lifecycle", [])))
        lines.append("")

        lines.append("## 8. Calendar-Year Returns Comparison (100M CNY Constant AUM, With Macro Shield)")
        lines.append(_df_to_markdown_table(dec_lab.get("yearly_returns_100m_constant_aum", [])))
        lines.append("")

    cred = report.get("credibility_audit_lab")
    if cred:
        cm = cred.get("meta", {})
        vd = cred.get("verdict_summary", {})
        gates = vd.get("gates", {})
        lines.append("## 0. Institutional Credibility Audit Verdict & Pre-Registered Gates")
        lines.append(
            f"- **Recommendation**: `{vd.get('recommendation')}` | "
            f"clean_features: `{cm.get('n_features_clean')}` | "
            f"seeds: `{cm.get('primary_n_seeds')}` (aux `{cm.get('aux_n_seeds')}`) | "
            f"censor_extra_embargo: `{cm.get('extra_censor_embargo_days')}d`"
        )
        lines.append(
            f"- **First-Principles Pure-Equity Core**: Idio Alpha = `{vd.get('neutral_pure_alpha_ann_pct')}%` "
            f"(NW t=`{vd.get('neutral_pure_alpha_tstat_nw')}`) | "
            f"Post-2022 Idio Alpha = `{vd.get('neutral_pure_post2022_alpha_pct')}%` "
            f"(NW t=`{vd.get('neutral_pure_post2022_alpha_tstat_nw')}`) | "
            f"Pure-Eq DSR(N=50) = `{vd.get('neutral_pure_dsr_N50')}` | "
            f"Ann Turnover = `{vd.get('neutral_pure_ann_to')}x`"
        )
        lines.append(
            f"- **First-Principles All-Weather (Vol-Target + Bond/Gold ERC)**: "
            f"1M Realistic CAGR = `{vd.get('all_weather_1m_realistic_cagr_pct')}%` | "
            f"Sharpe = `{vd.get('all_weather_1m_realistic_sharpe')}` | "
            f"MDD = `{vd.get('all_weather_1m_realistic_mdd_pct')}%` | "
            f"DSR(N=50) = `{vd.get('all_weather_dsr_N50')}` | "
            f"Plateau SR = `{vd.get('plateau_sharpe_range')}` | "
            f"Lag-1 Vol-Target Perm p = `{vd.get('vol_target_vs_erc_perm_pvalue')}`"
        )
        lines.append(
            f"- **Gates**: "
            + " | ".join(f"`{k}`=`{'PASS' if v else 'FAIL'}`" for k, v in gates.items())
        )
        lines.append(f"- **Disclosure**: {vd.get('post2022_disclosure', '')}")
        lines.append("")

        lines.append("## 1. Pillar 1: Legacy vs First-Principles Architecture & Hygiene Delta (IS <= 2022 | Post-2022 Observed)")
        lines.append(_df_to_markdown_table(cred.get("hygiene_delta_audit", [])))
        lines.append("")

        lines.append("## 2. Pillar 2: Three-Layer Decoupled Attribution & Strictly Lagged (T-1) Timing Falsification")
        lines.append(_df_to_markdown_table(cred.get("decoupled_attribution", [])))
        lines.append("")
        lines.append("### Formal Timing Significance (Strict T-1 Lagged Exposure, Henriksson-Merton & Block Permutation)")
        lines.append(_df_to_markdown_table(cred.get("timing_falsification", [])))
        lines.append("")

        lines.append("## 3. Pillar 3: Multi-Factor Idiosyncratic Alpha Attribution (Newey-West HAC)")
        lines.append(_df_to_markdown_table(cred.get("factor_attribution", [])))
        lines.append("")

        lines.append("## 4. Pillar 4: Multiple-Testing Penalty Ledger (DSR, Haircut SR, MinBTL) & Block Bootstrap CIs")
        lines.append(_df_to_markdown_table(cred.get("multiple_testing_ledger", [])))
        lines.append("")
        lines.append("### Politis-Romano Stationary Block Bootstrap 90% Confidence Intervals (avg_block_len=21d)")
        lines.append(_df_to_markdown_table(cred.get("bootstrap_ci_audit", [])))
        lines.append("")

        lines.append("## 5. Pillar 5: Null-Hypothesis Target-Permutation Sanity Check (Dual-Seed O1 & O20 Leakage Detector)")
        null_chk = cred.get("null_permutation_check", {})
        lines.append(_df_to_markdown_table([null_chk] if null_chk else []))
        lines.append("")

        lines.append("## 6. Pillar 6: Realistic Opening Depth (Lagged ADV) & Square-Root Impact Stress Matrix")
        lines.append(_df_to_markdown_table(cred.get("execution_stress_matrix", [])))
        lines.append("")

        lines.append("## 7. Pillar 7: Cross-Year Signal/Alpha Stability & Economic Feature-Cluster Drift")
        lines.append(_df_to_markdown_table(cred.get("yearly_alpha_stability", [])))
        lines.append("")
        lines.append(
            f"### Feature-Cluster Gain Stability (Early vs Late Spearman = `{vd.get('feature_importance_early_late_spearman')}`)"
        )
        lines.append(_df_to_markdown_table(cred.get("feature_cluster_stability", [])))
        lines.append("")
        lines.append("### Top-15 Clean Features by Average Walk-Forward Gain Share (%)")
        lines.append(_df_to_markdown_table(cred.get("top_features_gain", [])))
        lines.append("")

        lines.append("## 8. Pillar 8: Portfolio Construction Parameter Plateau Stability (Zero-Retraining Perturbation)")
        lines.append(_df_to_markdown_table(cred.get("parameter_plateau_audit", [])))
        lines.append("")

    lines.append("[AI_HANDOFF_END]")
    return "\n".join(lines) + "\n"


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def run_strategy_research(
    cfg: SmallCapMLConfig | None = None,
    *,
    suite: ResearchSuite = "full",
    model_names: list[str] | None = None,
    ablation_names: list[str] | None = None,
    strategy_names: list[str] | None = None,
    output_dir: Path | str = DEFAULT_EQUITY_OUTPUT_DIR / "research",
    verbose: bool = True,
) -> dict[str, Any]:
    """Run modular strategy exploration, diagnostics, and optimization; emit AI handoff bundle."""
    if suite not in (
        "diagnostics",
        "models",
        "ablations",
        "strategies",
        "trinity",
        "relay",
        "profit_exit",
        "upside_model",
        "signoff",
        "continuous_portfolio",
        "portfolio_breadth",
        "adaptive_capacity",
        "pool_liquidity_expansion",
        "adv_cap_sensitivity",
        "decoupled_adv_gate",
        "credibility_audit",
        "full",
    ):
        raise ValueError(f"Unsupported research suite: {suite}")

    cfg = cfg or SmallCapMLConfig(
        equity_data_dir=DEFAULT_EQUITY_DATA_DIR,
        macro_etf_dir=DEFAULT_MACRO_ETF_DIR,
    )
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    run_credibility = (suite == "credibility_audit") or (
        suite == "full" and model_names is None and ablation_names is None and strategy_names is None
    )
    if run_credibility:
        with np.load(cfg.panel_path, allow_pickle=False) as zp:
            all_dates_raw = pd.DatetimeIndex(pd.to_datetime(zp["dates_ns"], unit="ns", utc=True), name="datetime")
            n_syms_raw = int(len(zp["symbols"]))
        start_ts = pd.Timestamp(ensure_utc(cfg.eval_start))
        eval_mask_raw = np.asarray(all_dates_raw >= start_ts, dtype=bool)
        if cfg.eval_end is not None:
            eval_mask_raw = eval_mask_raw & np.asarray(
                all_dates_raw <= pd.Timestamp(ensure_utc(cfg.eval_end)), dtype=bool
            )
        eval_dates_raw = all_dates_raw[eval_mask_raw]

        if verbose:
            print(
                f"[Research] Running 7-Pillar Institutional Credibility & Anti-Overfitting Audit "
                f"(suite={suite}) on {all_dates_raw[0].date()}..{all_dates_raw[-1].date()}",
                flush=True,
            )
        cred_res = run_credibility_audit_lab(cfg, verbose=verbose)
        elapsed_total = round(time.time() - t_start, 1)
        report_cred: dict[str, Any] = {
            "meta": {
                "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "suite": suite,
                "credibility_audit_lab": True,
                "primary_model": cfg.model_architecture,
                "primary_model_n_seeds": int(cfg.n_seeds),
                "data_start": str(all_dates_raw[0].date()),
                "data_end": str(all_dates_raw[-1].date()),
                "n_days": int(len(all_dates_raw)),
                "n_symbols": n_syms_raw,
                "eval_start": str(eval_dates_raw[0].date()),
                "eval_end": str(eval_dates_raw[-1].date()),
                "is_end": cfg.is_end,
                "n_seeds": int(cfg.n_seeds),
                "num_threads": int(cfg.num_threads),
                "elapsed_sec": elapsed_total,
                "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
            },
            "credibility_audit_lab": cred_res,
        }
        for key, fname in (
            ("hygiene_delta_audit", "credibility_hygiene_delta.csv"),
            ("decoupled_attribution", "credibility_decoupled_attribution.csv"),
            ("timing_falsification", "credibility_timing_falsification.csv"),
            ("factor_attribution", "credibility_factor_attribution.csv"),
            ("multiple_testing_ledger", "credibility_multiple_testing.csv"),
            ("bootstrap_ci_audit", "credibility_bootstrap_ci.csv"),
            ("execution_stress_matrix", "credibility_execution_stress.csv"),
            ("yearly_alpha_stability", "credibility_yearly_stability.csv"),
            ("feature_cluster_stability", "credibility_feature_clusters.csv"),
            ("top_features_gain", "credibility_top_features.csv"),
            ("parameter_plateau_audit", "credibility_parameter_plateau.csv"),
        ):
            rows = cred_res.get(key) or []
            if rows:
                pd.DataFrame(rows).to_csv(out_dir / fname, index=False)

        json_path = out_dir / "ai_handoff_report.json"
        json_path.write_text(
            json.dumps(report_cred, indent=2, ensure_ascii=False, default=_json_default),
            encoding="utf-8",
        )
        md_text = render_ai_handoff_markdown(report_cred)
        md_path = out_dir / "ai_handoff_report.md"
        md_path.write_text(md_text, encoding="utf-8")
        if verbose:
            print(f"[Research] Credibility Audit completed in {elapsed_total:.1f}s -> {md_path}", flush=True)
        return report_cred

    run_decoupled_gate = suite == "decoupled_adv_gate"
    if run_decoupled_gate:
        with np.load(cfg.panel_path, allow_pickle=False) as zp:
            all_dates_raw = pd.DatetimeIndex(pd.to_datetime(zp["dates_ns"], unit="ns", utc=True), name="datetime")
            n_syms_raw = int(len(zp["symbols"]))
        start_ts = pd.Timestamp(ensure_utc(cfg.eval_start))
        eval_mask_raw = np.asarray(all_dates_raw >= start_ts, dtype=bool)
        if cfg.eval_end is not None:
            eval_mask_raw = eval_mask_raw & np.asarray(
                all_dates_raw <= pd.Timestamp(ensure_utc(cfg.eval_end)), dtype=bool
            )
        eval_dates_raw = all_dates_raw[eval_mask_raw]

        if verbose:
            print(
                f"[Research] Running Single-Pass Decoupled ADV Cap x Per-Stock Gate Lab "
                f"(suite={suite}) on {all_dates_raw[0].date()}..{all_dates_raw[-1].date()}",
                flush=True,
            )
        dec_res = run_decoupled_adv_gate_lab(cfg, verbose=verbose)
        elapsed_total = round(time.time() - t_start, 1)
        report_dec: dict[str, Any] = {
            "meta": {
                "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "suite": suite,
                "decoupled_adv_gate_lab": True,
                "primary_model": cfg.model_architecture,
                "primary_model_n_seeds": int(cfg.n_seeds),
                "data_start": str(all_dates_raw[0].date()),
                "data_end": str(all_dates_raw[-1].date()),
                "n_days": int(len(all_dates_raw)),
                "n_symbols": n_syms_raw,
                "eval_start": str(eval_dates_raw[0].date()),
                "eval_end": str(eval_dates_raw[-1].date()),
                "is_end": cfg.is_end,
                "n_seeds": int(cfg.n_seeds),
                "num_threads": int(cfg.num_threads),
                "elapsed_sec": elapsed_total,
                "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
            },
            "decoupled_adv_gate_lab": dec_res,
        }
        pd.DataFrame(dec_res["lifecycle_compounding_audit"]).to_csv(
            out_dir / "decoupled_lifecycle_compounding.csv", index=False
        )
        pd.DataFrame(dec_res["yearly_holdings_1m_lifecycle"]).to_csv(
            out_dir / "decoupled_yearly_holdings_1m.csv", index=False
        )
        pd.DataFrame(dec_res["constant_aum_frontier"]).to_csv(
            out_dir / "decoupled_constant_aum_frontier.csv", index=False
        )
        pd.DataFrame(dec_res["execution_impact_stress"]).to_csv(
            out_dir / "decoupled_impact_stress.csv", index=False
        )
        pd.DataFrame(dec_res["seed_stability_audit"]).to_csv(
            out_dir / "decoupled_seed_stability.csv", index=False
        )
        pd.DataFrame(dec_res["crisis_window_audit"]).to_csv(
            out_dir / "decoupled_crisis_windows.csv", index=False
        )
        pd.DataFrame(dec_res["yearly_returns_1m_lifecycle"]).to_csv(
            out_dir / "decoupled_yearly_1m_lifecycle.csv", index=False
        )
        pd.DataFrame(dec_res["yearly_returns_100m_constant_aum"]).to_csv(
            out_dir / "decoupled_yearly_100m_aum.csv", index=False
        )

        json_path = out_dir / "ai_handoff_report.json"
        json_path.write_text(
            json.dumps(report_dec, indent=2, ensure_ascii=False, default=_json_default),
            encoding="utf-8",
        )
        md_text = render_ai_handoff_markdown(report_dec)
        md_path = out_dir / "ai_handoff_report.md"
        md_path.write_text(md_text, encoding="utf-8")
        if verbose:
            print(
                f"[Research] Decoupled ADV Cap x Gate Lab completed in {elapsed_total:.1f}s -> {md_path}",
                flush=True,
            )
        return report_dec

    run_adv_cap = suite == "adv_cap_sensitivity"
    if run_adv_cap:
        with np.load(cfg.panel_path, allow_pickle=False) as zp:
            all_dates_raw = pd.DatetimeIndex(pd.to_datetime(zp["dates_ns"], unit="ns", utc=True), name="datetime")
            n_syms_raw = int(len(zp["symbols"]))
        start_ts = pd.Timestamp(ensure_utc(cfg.eval_start))
        eval_mask_raw = np.asarray(all_dates_raw >= start_ts, dtype=bool)
        if cfg.eval_end is not None:
            eval_mask_raw = eval_mask_raw & np.asarray(
                all_dates_raw <= pd.Timestamp(ensure_utc(cfg.eval_end)), dtype=bool
            )
        eval_dates_raw = all_dates_raw[eval_mask_raw]

        if verbose:
            print(
                f"[Research] Running Single-Pass ADV Cap Sensitivity Lab (0.5%-2.5%, min_k 30 vs 20) "
                f"(suite={suite}) on {all_dates_raw[0].date()}..{all_dates_raw[-1].date()}",
                flush=True,
            )
        adv_res = run_adv_cap_sensitivity_lab(cfg, verbose=verbose)
        elapsed_total = round(time.time() - t_start, 1)
        report_adv: dict[str, Any] = {
            "meta": {
                "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "suite": suite,
                "adv_cap_sensitivity_lab": True,
                "primary_model": cfg.model_architecture,
                "primary_model_n_seeds": int(cfg.n_seeds),
                "data_start": str(all_dates_raw[0].date()),
                "data_end": str(all_dates_raw[-1].date()),
                "n_days": int(len(all_dates_raw)),
                "n_symbols": n_syms_raw,
                "eval_start": str(eval_dates_raw[0].date()),
                "eval_end": str(eval_dates_raw[-1].date()),
                "is_end": cfg.is_end,
                "n_seeds": int(cfg.n_seeds),
                "num_threads": int(cfg.num_threads),
                "elapsed_sec": elapsed_total,
                "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
            },
            "adv_cap_sensitivity_lab": adv_res,
        }
        pd.DataFrame(adv_res["lifecycle_compounding_audit"]).to_csv(
            out_dir / "adv_cap_lifecycle_compounding.csv", index=False
        )
        pd.DataFrame(adv_res["yearly_holdings_1m_lifecycle"]).to_csv(
            out_dir / "adv_cap_yearly_holdings_1m.csv", index=False
        )
        pd.DataFrame(adv_res["constant_aum_frontier"]).to_csv(
            out_dir / "adv_cap_constant_aum_frontier.csv", index=False
        )
        pd.DataFrame(adv_res["seed_stability_audit"]).to_csv(
            out_dir / "adv_cap_seed_stability.csv", index=False
        )
        pd.DataFrame(adv_res["crisis_window_audit"]).to_csv(
            out_dir / "adv_cap_crisis_windows.csv", index=False
        )
        pd.DataFrame(adv_res["yearly_returns_1m_lifecycle"]).to_csv(
            out_dir / "adv_cap_yearly_1m_lifecycle.csv", index=False
        )
        pd.DataFrame(adv_res["yearly_returns_25m_constant_aum"]).to_csv(
            out_dir / "adv_cap_yearly_25m_aum.csv", index=False
        )

        json_path = out_dir / "ai_handoff_report.json"
        json_path.write_text(
            json.dumps(report_adv, indent=2, ensure_ascii=False, default=_json_default),
            encoding="utf-8",
        )
        md_text = render_ai_handoff_markdown(report_adv)
        md_path = out_dir / "ai_handoff_report.md"
        md_path.write_text(md_text, encoding="utf-8")
        if verbose:
            print(
                f"[Research] ADV Cap Sensitivity Lab completed in {elapsed_total:.1f}s -> {md_path}",
                flush=True,
            )
        return report_adv

    run_pool_exp = suite == "pool_liquidity_expansion"
    if run_pool_exp:
        with np.load(cfg.panel_path, allow_pickle=False) as zp:
            all_dates_raw = pd.DatetimeIndex(pd.to_datetime(zp["dates_ns"], unit="ns", utc=True), name="datetime")
            n_syms_raw = int(len(zp["symbols"]))
        start_ts = pd.Timestamp(ensure_utc(cfg.eval_start))
        eval_mask_raw = np.asarray(all_dates_raw >= start_ts, dtype=bool)
        if cfg.eval_end is not None:
            eval_mask_raw = eval_mask_raw & np.asarray(
                all_dates_raw <= pd.Timestamp(ensure_utc(cfg.eval_end)), dtype=bool
            )
        eval_dates_raw = all_dates_raw[eval_mask_raw]

        if verbose:
            print(
                f"[Research] Running Multi-Pool (40%/50%/60%), Per-Stock ADV Gate & Staged Entry Ramp Lab "
                f"(suite={suite}) on {all_dates_raw[0].date()}..{all_dates_raw[-1].date()}",
                flush=True,
            )
        pool_res = run_pool_liquidity_expansion_lab(cfg, verbose=verbose)
        elapsed_total = round(time.time() - t_start, 1)
        report_pool: dict[str, Any] = {
            "meta": {
                "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "suite": suite,
                "pool_liquidity_expansion_lab": True,
                "primary_model": cfg.model_architecture,
                "primary_model_n_seeds": int(cfg.n_seeds),
                "data_start": str(all_dates_raw[0].date()),
                "data_end": str(all_dates_raw[-1].date()),
                "n_days": int(len(all_dates_raw)),
                "n_symbols": n_syms_raw,
                "eval_start": str(eval_dates_raw[0].date()),
                "eval_end": str(eval_dates_raw[-1].date()),
                "is_end": cfg.is_end,
                "n_seeds": int(cfg.n_seeds),
                "num_threads": int(cfg.num_threads),
                "elapsed_sec": elapsed_total,
                "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
            },
            "pool_liquidity_expansion_lab": pool_res,
        }
        pd.DataFrame(pool_res["core_mv40_variants"]).to_csv(out_dir / "pool_exp_core_mv40.csv", index=False)
        pd.DataFrame(pool_res["cross_pool_showdown"]).to_csv(out_dir / "pool_exp_cross_pool.csv", index=False)
        pd.DataFrame(pool_res["entry_ramp_audit"]).to_csv(out_dir / "pool_exp_entry_ramp.csv", index=False)
        pd.DataFrame(pool_res["seed_stability_audit"]).to_csv(out_dir / "pool_exp_seed_stability.csv", index=False)
        pd.DataFrame(pool_res["crisis_window_audit"]).to_csv(out_dir / "pool_exp_crisis_windows.csv", index=False)
        pd.DataFrame(pool_res["yearly_returns_1m_lifecycle"]).to_csv(
            out_dir / "pool_exp_yearly_1m_lifecycle.csv", index=False
        )
        pd.DataFrame(pool_res["yearly_returns_100m_constant_aum"]).to_csv(
            out_dir / "pool_exp_yearly_100m_aum.csv", index=False
        )

        json_path = out_dir / "ai_handoff_report.json"
        json_path.write_text(
            json.dumps(report_pool, indent=2, ensure_ascii=False, default=_json_default),
            encoding="utf-8",
        )
        md_text = render_ai_handoff_markdown(report_pool)
        md_path = out_dir / "ai_handoff_report.md"
        md_path.write_text(md_text, encoding="utf-8")
        if verbose:
            print(
                f"[Research] Pool & Liquidity Expansion Lab completed in {elapsed_total:.1f}s -> {md_path}",
                flush=True,
            )
        return report_pool

    run_adaptive = suite == "adaptive_capacity"
    if run_adaptive:
        with np.load(cfg.panel_path, allow_pickle=False) as zp:
            all_dates_raw = pd.DatetimeIndex(pd.to_datetime(zp["dates_ns"], unit="ns", utc=True), name="datetime")
            n_syms_raw = int(len(zp["symbols"]))
        start_ts = pd.Timestamp(ensure_utc(cfg.eval_start))
        eval_mask_raw = np.asarray(all_dates_raw >= start_ts, dtype=bool)
        if cfg.eval_end is not None:
            eval_mask_raw = eval_mask_raw & np.asarray(
                all_dates_raw <= pd.Timestamp(ensure_utc(cfg.eval_end)), dtype=bool
            )
        eval_dates_raw = all_dates_raw[eval_mask_raw]

        if verbose:
            print(
                f"[Research] Running Lifecycle Liquidity-Adaptive Equal-Weight & Capacity Lab (suite={suite}) "
                f"on {all_dates_raw[0].date()}..{all_dates_raw[-1].date()}",
                flush=True,
            )
        adapt_res = run_adaptive_capacity_research_lab(cfg, verbose=verbose)
        elapsed_total = round(time.time() - t_start, 1)
        report_adapt: dict[str, Any] = {
            "meta": {
                "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "suite": suite,
                "adaptive_capacity_lab": True,
                "primary_model": cfg.model_architecture,
                "primary_model_n_seeds": int(cfg.n_seeds),
                "data_start": str(all_dates_raw[0].date()),
                "data_end": str(all_dates_raw[-1].date()),
                "n_days": int(len(all_dates_raw)),
                "n_symbols": n_syms_raw,
                "eval_start": str(eval_dates_raw[0].date()),
                "eval_end": str(eval_dates_raw[-1].date()),
                "is_end": cfg.is_end,
                "n_seeds": int(cfg.n_seeds),
                "num_threads": int(cfg.num_threads),
                "elapsed_sec": elapsed_total,
                "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
            },
            "adaptive_capacity_lab": adapt_res,
        }
        pd.DataFrame(adapt_res["lifecycle_compounding_audit"]).to_csv(
            out_dir / "adaptive_lifecycle_compounding.csv", index=False
        )
        pd.DataFrame(adapt_res["constant_aum_frontier"]).to_csv(
            out_dir / "adaptive_constant_aum_frontier.csv", index=False
        )
        pd.DataFrame(adapt_res["impact_sensitivity_audit"]).to_csv(
            out_dir / "adaptive_impact_sensitivity.csv", index=False
        )
        pd.DataFrame(adapt_res["smoothness_and_lot_audit"]).to_csv(
            out_dir / "adaptive_smoothness_and_lot.csv", index=False
        )
        pd.DataFrame(adapt_res["seed_stability_audit"]).to_csv(
            out_dir / "adaptive_seed_stability.csv", index=False
        )
        pd.DataFrame(adapt_res["crisis_window_audit"]).to_csv(
            out_dir / "adaptive_crisis_windows.csv", index=False
        )
        pd.DataFrame(adapt_res["yearly_returns_1m_lifecycle"]).to_csv(
            out_dir / "adaptive_yearly_1m_lifecycle.csv", index=False
        )
        pd.DataFrame(adapt_res["yearly_returns_50m_constant_aum"]).to_csv(
            out_dir / "adaptive_yearly_50m_constant_aum.csv", index=False
        )

        json_path = out_dir / "ai_handoff_report.json"
        json_path.write_text(
            json.dumps(report_adapt, indent=2, ensure_ascii=False, default=_json_default),
            encoding="utf-8",
        )
        md_text = render_ai_handoff_markdown(report_adapt)
        md_path = out_dir / "ai_handoff_report.md"
        md_path.write_text(md_text, encoding="utf-8")
        if verbose:
            print(
                f"[Research] Lifecycle Liquidity-Adaptive Lab completed in {elapsed_total:.1f}s -> {md_path}",
                flush=True,
            )
        return report_adapt

    run_breadth = suite == "portfolio_breadth"
    if run_breadth:
        with np.load(cfg.panel_path, allow_pickle=False) as zp:
            all_dates_raw = pd.DatetimeIndex(pd.to_datetime(zp["dates_ns"], unit="ns", utc=True), name="datetime")
            n_syms_raw = int(len(zp["symbols"]))
        start_ts = pd.Timestamp(ensure_utc(cfg.eval_start))
        eval_mask_raw = np.asarray(all_dates_raw >= start_ts, dtype=bool)
        if cfg.eval_end is not None:
            eval_mask_raw = eval_mask_raw & np.asarray(
                all_dates_raw <= pd.Timestamp(ensure_utc(cfg.eval_end)), dtype=bool
            )
        eval_dates_raw = all_dates_raw[eval_mask_raw]

        if verbose:
            print(
                f"[Research] Running Portfolio Breadth (20-60 Stocks, Step 5) & Capacity Lab (suite={suite}) "
                f"on {all_dates_raw[0].date()}..{all_dates_raw[-1].date()}",
                flush=True,
            )
        breadth_res = run_portfolio_breadth_research_lab(cfg, verbose=verbose)
        elapsed_total = round(time.time() - t_start, 1)
        report_breadth: dict[str, Any] = {
            "meta": {
                "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "suite": suite,
                "portfolio_breadth_lab": True,
                "primary_model": cfg.model_architecture,
                "primary_model_n_seeds": int(cfg.n_seeds),
                "data_start": str(all_dates_raw[0].date()),
                "data_end": str(all_dates_raw[-1].date()),
                "n_days": int(len(all_dates_raw)),
                "n_symbols": n_syms_raw,
                "eval_start": str(eval_dates_raw[0].date()),
                "eval_end": str(eval_dates_raw[-1].date()),
                "is_end": cfg.is_end,
                "n_seeds": int(cfg.n_seeds),
                "num_threads": int(cfg.num_threads),
                "elapsed_sec": elapsed_total,
                "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
            },
            "portfolio_breadth_lab": breadth_res,
        }
        pd.DataFrame(breadth_res["breadth_scorecard"]).to_csv(
            out_dir / "portfolio_breadth_scorecard.csv", index=False
        )
        pd.DataFrame(breadth_res["portfolio_structure_audit"]).to_csv(
            out_dir / "portfolio_breadth_structure.csv", index=False
        )
        pd.DataFrame(breadth_res["capacity_friction_grid"]).to_csv(
            out_dir / "portfolio_breadth_capacity_grid.csv", index=False
        )
        pd.DataFrame(breadth_res["seed_stability_audit"]).to_csv(
            out_dir / "portfolio_breadth_seed_stability.csv", index=False
        )
        pd.DataFrame(breadth_res["crisis_window_audit"]).to_csv(
            out_dir / "portfolio_breadth_crisis_windows.csv", index=False
        )
        pd.DataFrame(breadth_res["yearly_returns_with_shield"]).to_csv(
            out_dir / "portfolio_breadth_yearly_with_shield.csv", index=False
        )
        pd.DataFrame(breadth_res["yearly_returns_zero_cash"]).to_csv(
            out_dir / "portfolio_breadth_yearly_zero_cash.csv", index=False
        )

        json_path = out_dir / "ai_handoff_report.json"
        json_path.write_text(
            json.dumps(report_breadth, indent=2, ensure_ascii=False, default=_json_default),
            encoding="utf-8",
        )
        md_text = render_ai_handoff_markdown(report_breadth)
        md_path = out_dir / "ai_handoff_report.md"
        md_path.write_text(md_text, encoding="utf-8")
        if verbose:
            print(
                f"[Research] Portfolio Breadth & Capacity Lab completed in {elapsed_total:.1f}s -> {md_path}",
                flush=True,
            )
        return report_breadth

    run_continuous = suite == "continuous_portfolio"
    if run_continuous:
        with np.load(cfg.panel_path, allow_pickle=False) as zp:
            all_dates_raw = pd.DatetimeIndex(pd.to_datetime(zp["dates_ns"], unit="ns", utc=True), name="datetime")
            n_syms_raw = int(len(zp["symbols"]))
        start_ts = pd.Timestamp(ensure_utc(cfg.eval_start))
        eval_mask_raw = np.asarray(all_dates_raw >= start_ts, dtype=bool)
        if cfg.eval_end is not None:
            eval_mask_raw = eval_mask_raw & np.asarray(
                all_dates_raw <= pd.Timestamp(ensure_utc(cfg.eval_end)), dtype=bool
            )
        eval_dates_raw = all_dates_raw[eval_mask_raw]

        if verbose:
            print(
                f"[Research] Running Round-7 Continuous Portfolio Control Lab (suite={suite}) "
                f"on {all_dates_raw[0].date()}..{all_dates_raw[-1].date()}",
                flush=True,
            )
        cont_res = run_continuous_portfolio_research_lab(cfg, verbose=verbose)
        elapsed_total = round(time.time() - t_start, 1)
        report_cont: dict[str, Any] = {
            "meta": {
                "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "suite": suite,
                "focused_signoff": True,
                "continuous_portfolio_lab": True,
                "primary_model": "right_tail_extratrees_plus_lowvol_defense",
                "primary_model_n_seeds": int(cont_res["meta"]["rt_seeds"]),
                "data_start": str(all_dates_raw[0].date()),
                "data_end": str(all_dates_raw[-1].date()),
                "n_days": int(len(all_dates_raw)),
                "n_symbols": n_syms_raw,
                "eval_start": str(eval_dates_raw[0].date()),
                "eval_end": str(eval_dates_raw[-1].date()),
                "is_end": cfg.is_end,
                "n_seeds": int(cfg.n_seeds),
                "num_threads": int(cfg.num_threads),
                "elapsed_sec": elapsed_total,
                "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
            },
            "continuous_portfolio_lab": cont_res,
        }
        pd.DataFrame(cont_res["ablation_ladder"]).to_csv(out_dir / "continuous_ablation_ladder.csv", index=False)
        pd.DataFrame(cont_res["portfolio_structure_audit"]).to_csv(
            out_dir / "continuous_portfolio_structure.csv", index=False
        )
        pd.DataFrame(cont_res["trade_profit_profiles"]).to_csv(out_dir / "continuous_trade_profiles.csv", index=False)
        pd.DataFrame(cont_res["shield_comparison"]).to_csv(out_dir / "continuous_shield_comparison.csv", index=False)
        pd.DataFrame(cont_res["stress_showdown"]).to_csv(out_dir / "continuous_stress_showdown.csv", index=False)
        pd.DataFrame(cont_res["plateau_audit"]).to_csv(out_dir / "continuous_plateau_audit.csv", index=False)
        pd.DataFrame(cont_res["crisis_window_audit"]).to_csv(out_dir / "continuous_crisis_windows.csv", index=False)
        pd.DataFrame(cont_res["yearly_returns_with_shield"]).to_csv(
            out_dir / "continuous_yearly_with_shield.csv", index=False
        )
        pd.DataFrame(cont_res["yearly_returns_zero_cash"]).to_csv(
            out_dir / "continuous_yearly_zero_cash.csv", index=False
        )

        json_path = out_dir / "ai_handoff_report.json"
        json_path.write_text(
            json.dumps(report_cont, indent=2, ensure_ascii=False, default=_json_default),
            encoding="utf-8",
        )
        md_text = render_ai_handoff_markdown(report_cont)
        md_path = out_dir / "ai_handoff_report.md"
        md_path.write_text(md_text, encoding="utf-8")
        if verbose:
            print(f"[Research] Continuous Portfolio Control Lab completed in {elapsed_total:.1f}s -> {md_path}", flush=True)
        return report_cont

    run_signoff = suite == "signoff"
    if run_signoff:
        with np.load(cfg.panel_path, allow_pickle=False) as zp:
            all_dates_raw = pd.DatetimeIndex(pd.to_datetime(zp["dates_ns"], unit="ns", utc=True), name="datetime")
            n_syms_raw = int(len(zp["symbols"]))
        start_ts = pd.Timestamp(ensure_utc(cfg.eval_start))
        eval_mask_raw = np.asarray(all_dates_raw >= start_ts, dtype=bool)
        if cfg.eval_end is not None:
            eval_mask_raw = eval_mask_raw & np.asarray(
                all_dates_raw <= pd.Timestamp(ensure_utc(cfg.eval_end)), dtype=bool
            )
        eval_dates_raw = all_dates_raw[eval_mask_raw]

        if verbose:
            print(
                f"[Research] Running Round-6 Champion Sign-Off & Shield De-Bubbling Audit (suite={suite}) "
                f"on {all_dates_raw[0].date()}..{all_dates_raw[-1].date()}",
                flush=True,
            )
        so_res = run_champion_signoff_research_lab(cfg, verbose=verbose)
        elapsed_total = round(time.time() - t_start, 1)
        report_so: dict[str, Any] = {
            "meta": {
                "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "suite": suite,
                "focused_signoff": True,
                "champion_signoff_lab": True,
                "primary_model": "upside_et2_10_20_40",
                "primary_model_n_seeds": 2 if len(all_dates_raw) >= 400 else int(cfg.n_seeds),
                "data_start": str(all_dates_raw[0].date()),
                "data_end": str(all_dates_raw[-1].date()),
                "n_days": int(len(all_dates_raw)),
                "n_symbols": n_syms_raw,
                "eval_start": str(eval_dates_raw[0].date()),
                "eval_end": str(eval_dates_raw[-1].date()),
                "is_end": cfg.is_end,
                "n_seeds": int(cfg.n_seeds),
                "num_threads": int(cfg.num_threads),
                "elapsed_sec": elapsed_total,
                "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
            },
            "champion_signoff_lab": so_res,
        }
        pd.DataFrame(so_res["champion_scorecard"]).to_csv(out_dir / "signoff_champion_scorecard.csv", index=False)
        pd.DataFrame(so_res["shield_dependency_audit"]).to_csv(out_dir / "signoff_shield_dependency.csv", index=False)
        pd.DataFrame(so_res["annual_equity_vs_shield"]).to_csv(out_dir / "signoff_annual_attribution.csv", index=False)
        pd.DataFrame(so_res["robustness_audit"]).to_csv(out_dir / "signoff_robustness_audit.csv", index=False)
        pd.DataFrame(so_res["capacity_friction_audit"]).to_csv(out_dir / "signoff_capacity_friction.csv", index=False)
        pd.DataFrame(so_res["crisis_window_audit"]).to_csv(out_dir / "signoff_crisis_windows.csv", index=False)
        pd.DataFrame(so_res["yearly_returns_with_shield"]).to_csv(out_dir / "signoff_yearly_with_shield.csv", index=False)
        pd.DataFrame(so_res["yearly_returns_zero_cash"]).to_csv(out_dir / "signoff_yearly_zero_cash.csv", index=False)

        json_path = out_dir / "ai_handoff_report.json"
        json_path.write_text(
            json.dumps(report_so, indent=2, ensure_ascii=False, default=_json_default),
            encoding="utf-8",
        )
        md_text = render_ai_handoff_markdown(report_so)
        md_path = out_dir / "ai_handoff_report.md"
        md_path.write_text(md_text, encoding="utf-8")
        if verbose:
            print(f"[Research] Champion Sign-Off Lab completed in {elapsed_total:.1f}s -> {md_path}", flush=True)
        return report_so

    run_upside = suite == "upside_model"
    if run_upside:
        with np.load(cfg.panel_path, allow_pickle=False) as zp:
            all_dates_raw = pd.DatetimeIndex(pd.to_datetime(zp["dates_ns"], unit="ns", utc=True), name="datetime")
            n_syms_raw = int(len(zp["symbols"]))
        start_ts = pd.Timestamp(ensure_utc(cfg.eval_start))
        eval_mask_raw = np.asarray(all_dates_raw >= start_ts, dtype=bool)
        if cfg.eval_end is not None:
            eval_mask_raw = eval_mask_raw & np.asarray(
                all_dates_raw <= pd.Timestamp(ensure_utc(cfg.eval_end)), dtype=bool
            )
        eval_dates_raw = all_dates_raw[eval_mask_raw]

        if verbose:
            print(
                f"[Research] Running Round-5 Right-Tail Upside & Dual-Engine Sleeve Lab (suite={suite}) "
                f"on {all_dates_raw[0].date()}..{all_dates_raw[-1].date()}",
                flush=True,
            )
        up_res = run_upside_model_research_lab(cfg, verbose=verbose)
        elapsed_total = round(time.time() - t_start, 1)
        report_up: dict[str, Any] = {
            "meta": {
                "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "suite": suite,
                "focused_signoff": True,
                "upside_model_lab": True,
                "primary_model": "smallcap_ml_champion",
                "primary_model_n_seeds": 2 if len(all_dates_raw) >= 400 else int(cfg.n_seeds),
                "data_start": str(all_dates_raw[0].date()),
                "data_end": str(all_dates_raw[-1].date()),
                "n_days": int(len(all_dates_raw)),
                "n_symbols": n_syms_raw,
                "eval_start": str(eval_dates_raw[0].date()),
                "eval_end": str(eval_dates_raw[-1].date()),
                "is_end": cfg.is_end,
                "n_seeds": int(cfg.n_seeds),
                "num_threads": int(cfg.num_threads),
                "elapsed_sec": elapsed_total,
                "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
            },
            "upside_model_lab": up_res,
        }
        pd.DataFrame(up_res["model_ic_diagnostics"]).to_csv(out_dir / "upside_model_ic_diagnostics.csv", index=False)
        pd.DataFrame(up_res["upside_scorecard"]).to_csv(out_dir / "upside_scorecard.csv", index=False)
        pd.DataFrame(up_res["trade_profit_profiles"]).to_csv(out_dir / "upside_trade_profiles.csv", index=False)
        pd.DataFrame(up_res["key_yearly_returns"]).to_csv(out_dir / "upside_yearly_returns.csv", index=False)

        json_path = out_dir / "ai_handoff_report.json"
        json_path.write_text(
            json.dumps(report_up, indent=2, ensure_ascii=False, default=_json_default),
            encoding="utf-8",
        )
        md_text = render_ai_handoff_markdown(report_up)
        md_path = out_dir / "ai_handoff_report.md"
        md_path.write_text(md_text, encoding="utf-8")
        if verbose:
            print(f"[Research] Upside Model Lab completed in {elapsed_total:.1f}s -> {md_path}", flush=True)
        return report_up

    run_profit_exit = suite == "profit_exit"
    if run_profit_exit:
        with np.load(cfg.panel_path, allow_pickle=False) as zp:
            all_dates_raw = pd.DatetimeIndex(pd.to_datetime(zp["dates_ns"], unit="ns", utc=True), name="datetime")
            n_syms_raw = int(len(zp["symbols"]))
        start_ts = pd.Timestamp(ensure_utc(cfg.eval_start))
        eval_mask_raw = np.asarray(all_dates_raw >= start_ts, dtype=bool)
        if cfg.eval_end is not None:
            eval_mask_raw = eval_mask_raw & np.asarray(
                all_dates_raw <= pd.Timestamp(ensure_utc(cfg.eval_end)), dtype=bool
            )
        eval_dates_raw = all_dates_raw[eval_mask_raw]

        if verbose:
            print(
                f"[Research] Running Round-4 Profit Capture & Exit Forensic Lab (suite={suite}) "
                f"on {all_dates_raw[0].date()}..{all_dates_raw[-1].date()}",
                flush=True,
            )
        pe_res = run_profit_exit_research_lab(cfg, verbose=verbose)
        elapsed_total = round(time.time() - t_start, 1)
        report_pe: dict[str, Any] = {
            "meta": {
                "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "suite": suite,
                "focused_signoff": True,
                "profit_exit_lab": True,
                "primary_model": "smallcap_ml_champion",
                "primary_model_n_seeds": 2 if len(all_dates_raw) >= 400 else int(cfg.n_seeds),
                "data_start": str(all_dates_raw[0].date()),
                "data_end": str(all_dates_raw[-1].date()),
                "n_days": int(len(all_dates_raw)),
                "n_symbols": n_syms_raw,
                "eval_start": str(eval_dates_raw[0].date()),
                "eval_end": str(eval_dates_raw[-1].date()),
                "is_end": cfg.is_end,
                "n_seeds": int(cfg.n_seeds),
                "num_threads": int(cfg.num_threads),
                "elapsed_sec": elapsed_total,
                "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
            },
            "profit_exit_lab": pe_res,
        }
        pd.DataFrame(pe_res["exit_forensic_audit"]).to_csv(out_dir / "profit_exit_forensic_audit.csv", index=False)
        pd.DataFrame(pe_res["regime_whipsaw_audit"]).to_csv(out_dir / "profit_exit_regime_whipsaw.csv", index=False)
        pd.DataFrame(pe_res["ablation_scorecard"]).to_csv(out_dir / "profit_exit_scorecard.csv", index=False)
        pd.DataFrame(pe_res["trade_profit_profiles"]).to_csv(out_dir / "profit_exit_trade_profiles.csv", index=False)
        pd.DataFrame(pe_res["key_yearly_returns"]).to_csv(out_dir / "profit_exit_yearly_returns.csv", index=False)

        json_path = out_dir / "ai_handoff_report.json"
        json_path.write_text(
            json.dumps(report_pe, indent=2, ensure_ascii=False, default=_json_default),
            encoding="utf-8",
        )
        md_text = render_ai_handoff_markdown(report_pe)
        md_path = out_dir / "ai_handoff_report.md"
        md_path.write_text(md_text, encoding="utf-8")
        if verbose:
            print(f"[Research] Profit & Exit Lab completed in {elapsed_total:.1f}s -> {md_path}", flush=True)
        return report_pe

    run_relay = suite == "relay"
    if run_relay:
        with np.load(cfg.panel_path, allow_pickle=False) as zp:
            all_dates_raw = pd.DatetimeIndex(pd.to_datetime(zp["dates_ns"], unit="ns", utc=True), name="datetime")
            n_syms_raw = int(len(zp["symbols"]))
        start_ts = pd.Timestamp(ensure_utc(cfg.eval_start))
        eval_mask_raw = np.asarray(all_dates_raw >= start_ts, dtype=bool)
        if cfg.eval_end is not None:
            eval_mask_raw = eval_mask_raw & np.asarray(
                all_dates_raw <= pd.Timestamp(ensure_utc(cfg.eval_end)), dtype=bool
            )
        eval_dates_raw = all_dates_raw[eval_mask_raw]

        if verbose:
            print(
                f"[Research] Running Round-3 Full-Throttle Dynamic Relay Lab (suite={suite}) "
                f"on {all_dates_raw[0].date()}..{all_dates_raw[-1].date()}",
                flush=True,
            )
        relay_res = run_relay_research_lab(cfg, verbose=verbose)
        elapsed_total = round(time.time() - t_start, 1)
        report_relay: dict[str, Any] = {
            "meta": {
                "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "suite": suite,
                "focused_signoff": True,
                "relay_lab": True,
                "primary_model": "smallcap_ml_champion",
                "primary_model_n_seeds": 2 if len(all_dates_raw) >= 400 else int(cfg.n_seeds),
                "data_start": str(all_dates_raw[0].date()),
                "data_end": str(all_dates_raw[-1].date()),
                "n_days": int(len(all_dates_raw)),
                "n_symbols": n_syms_raw,
                "eval_start": str(eval_dates_raw[0].date()),
                "eval_end": str(eval_dates_raw[-1].date()),
                "is_end": cfg.is_end,
                "n_seeds": int(cfg.n_seeds),
                "num_threads": int(cfg.num_threads),
                "elapsed_sec": elapsed_total,
                "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
            },
            "relay_lab": relay_res,
        }
        pd.DataFrame(relay_res["off_day_forensic_audit"]).to_csv(out_dir / "relay_off_day_audit.csv", index=False)
        pd.DataFrame(relay_res["relay_scorecard"]).to_csv(out_dir / "relay_scorecard.csv", index=False)
        pd.DataFrame(relay_res["relay_friction_audit"]).to_csv(out_dir / "relay_friction_audit.csv", index=False)
        pd.DataFrame(relay_res["relay_yearly_returns"]).to_csv(out_dir / "relay_yearly_returns.csv", index=False)

        json_path = out_dir / "ai_handoff_report.json"
        json_path.write_text(
            json.dumps(report_relay, indent=2, ensure_ascii=False, default=_json_default),
            encoding="utf-8",
        )
        md_text = render_ai_handoff_markdown(report_relay)
        md_path = out_dir / "ai_handoff_report.md"
        md_path.write_text(md_text, encoding="utf-8")
        if verbose:
            print(f"[Research] Relay Lab completed in {elapsed_total:.1f}s -> {md_path}", flush=True)
        return report_relay

    run_trinity = suite == "trinity"
    if run_trinity:
        with np.load(cfg.panel_path, allow_pickle=False) as zp:
            all_dates_raw = pd.DatetimeIndex(pd.to_datetime(zp["dates_ns"], unit="ns", utc=True), name="datetime")
            n_syms_raw = int(len(zp["symbols"]))
        start_ts = pd.Timestamp(ensure_utc(cfg.eval_start))
        eval_mask_raw = np.asarray(all_dates_raw >= start_ts, dtype=bool)
        if cfg.eval_end is not None:
            eval_mask_raw = eval_mask_raw & np.asarray(
                all_dates_raw <= pd.Timestamp(ensure_utc(cfg.eval_end)), dtype=bool
            )
        eval_dates_raw = all_dates_raw[eval_mask_raw]

        if verbose:
            print(
                f"[Research] Running Round-2 Trinity Multi-Engine Lab (suite={suite}) "
                f"on {all_dates_raw[0].date()}..{all_dates_raw[-1].date()}",
                flush=True,
            )
        trinity_res = run_trinity_research_lab(cfg, verbose=verbose)
        elapsed_total = round(time.time() - t_start, 1)
        report_trinity: dict[str, Any] = {
            "meta": {
                "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "suite": suite,
                "focused_signoff": True,
                "trinity_lab": True,
                "primary_model": "smallcap_ml_champion",
                "primary_model_n_seeds": 2 if len(all_dates_raw) >= 400 else int(cfg.n_seeds),
                "data_start": str(all_dates_raw[0].date()),
                "data_end": str(all_dates_raw[-1].date()),
                "n_days": int(len(all_dates_raw)),
                "n_symbols": n_syms_raw,
                "eval_start": str(eval_dates_raw[0].date()),
                "eval_end": str(eval_dates_raw[-1].date()),
                "is_end": cfg.is_end,
                "n_seeds": int(cfg.n_seeds),
                "num_threads": int(cfg.num_threads),
                "elapsed_sec": elapsed_total,
                "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
            },
            "trinity_lab": trinity_res,
        }
        pd.DataFrame(trinity_res["midlarge_model_showdown"]).to_csv(
            out_dir / "trinity_midlarge_models.csv", index=False
        )
        pd.DataFrame(trinity_res["midlarge_portfolio_ablations"]).to_csv(
            out_dir / "trinity_midlarge_ablations.csv", index=False
        )
        pd.DataFrame(trinity_res["allweather_variants"]).to_csv(
            out_dir / "trinity_allweather_variants.csv", index=False
        )
        pd.DataFrame(trinity_res["trinity_allocations"]).to_csv(
            out_dir / "trinity_allocations.csv", index=False
        )
        pd.DataFrame(trinity_res["trinity_yearly_returns"]).to_csv(
            out_dir / "trinity_yearly_returns.csv", index=False
        )
        pd.DataFrame(trinity_res["pillar_oos_correlation"]).to_csv(
            out_dir / "trinity_pillar_correlation.csv", index=False
        )

        json_path = out_dir / "ai_handoff_report.json"
        json_path.write_text(
            json.dumps(report_trinity, indent=2, ensure_ascii=False, default=_json_default),
            encoding="utf-8",
        )
        md_text = render_ai_handoff_markdown(report_trinity)
        md_path = out_dir / "ai_handoff_report.md"
        md_path.write_text(md_text, encoding="utf-8")
        if verbose:
            print(f"[Research] Trinity Multi-Engine Lab completed in {elapsed_total:.1f}s -> {md_path}", flush=True)
        return report_trinity

    run_alt_lab = (suite == "strategies") or (strategy_names is not None)
    if run_alt_lab:
        with np.load(cfg.panel_path, allow_pickle=False) as zp:
            all_dates_raw = pd.DatetimeIndex(pd.to_datetime(zp["dates_ns"], unit="ns", utc=True), name="datetime")
            n_syms_raw = int(len(zp["symbols"]))
        start_ts = pd.Timestamp(ensure_utc(cfg.eval_start))
        eval_mask_raw = np.asarray(all_dates_raw >= start_ts, dtype=bool)
        if cfg.eval_end is not None:
            eval_mask_raw = eval_mask_raw & np.asarray(
                all_dates_raw <= pd.Timestamp(ensure_utc(cfg.eval_end)), dtype=bool
            )
        eval_dates_raw = all_dates_raw[eval_mask_raw]

        if verbose:
            print(
                f"[Research] Running Multi-Strategy Exploration Lab (suite={suite}) "
                f"on {all_dates_raw[0].date()}..{all_dates_raw[-1].date()}",
                flush=True,
            )
        alt_res = run_alternative_strategies_lab(
            cfg,
            strategy_names=strategy_names,
            verbose=verbose,
        )
        elapsed_total = round(time.time() - t_start, 1)
        report_alt: dict[str, Any] = {
            "meta": {
                "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "suite": suite,
                "focused_signoff": True,
                "multi_strategy_lab": True,
                "primary_model": "smallcap_ml_champion",
                "primary_model_n_seeds": 2 if len(all_dates_raw) >= 400 else int(cfg.n_seeds),
                "data_start": str(all_dates_raw[0].date()),
                "data_end": str(all_dates_raw[-1].date()),
                "n_days": int(len(all_dates_raw)),
                "n_symbols": n_syms_raw,
                "eval_start": str(eval_dates_raw[0].date()),
                "eval_end": str(eval_dates_raw[-1].date()),
                "is_end": cfg.is_end,
                "n_seeds": int(cfg.n_seeds),
                "num_threads": int(cfg.num_threads),
                "elapsed_sec": elapsed_total,
                "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
            },
            "alternative_strategies": alt_res,
        }
        pd.DataFrame(alt_res["standalone_scorecard"]).to_csv(out_dir / "alt_standalone_scorecard.csv", index=False)
        pd.DataFrame(alt_res["complementarity_table"]).to_csv(out_dir / "alt_complementarity_audit.csv", index=False)
        if alt_res["multi_sleeve_portfolios"]:
            pd.DataFrame(alt_res["multi_sleeve_portfolios"]).to_csv(
                out_dir / "alt_multi_sleeve_portfolios.csv", index=False
            )
        pd.DataFrame(alt_res["yearly_returns"]).to_csv(out_dir / "alt_yearly_returns.csv", index=False)
        pd.DataFrame(alt_res["oos_correlation_matrix"]).to_csv(
            out_dir / "alt_oos_correlation_matrix.csv", index=False
        )

        json_path = out_dir / "ai_handoff_report.json"
        json_path.write_text(
            json.dumps(report_alt, indent=2, ensure_ascii=False, default=_json_default),
            encoding="utf-8",
        )
        md_text = render_ai_handoff_markdown(report_alt)
        md_path = out_dir / "ai_handoff_report.md"
        md_path.write_text(md_text, encoding="utf-8")
        if verbose:
            print(f"[Research] Multi-Strategy Lab completed in {elapsed_total:.1f}s -> {md_path}", flush=True)
        return report_alt

    if suite == "ablations":
        selected_models = ["stronger_regularization"]
    elif model_names:
        unknown = [m for m in model_names if m not in MODEL_EXPERIMENT_MAP]
        if unknown:
            raise ValueError(f"Unknown model experiment(s): {unknown}. Available: {sorted(MODEL_EXPERIMENT_MAP)}")
        selected_models = list(dict.fromkeys(model_names))
    else:
        selected_models = [spec.name for spec in DEFAULT_MODEL_EXPERIMENTS]

    # Single-model default ablation run acts as fast sign-off mode (skips already-verified redundant audits)
    focused_signoff = (suite in ("ablations", "full")) and (model_names is None) and (len(selected_models) == 1)

    need_features = suite in ("models", "ablations", "full")
    ctx = build_research_context(cfg, build_features=need_features, verbose=verbose)

    if verbose:
        print(
            f"[Research] Running suite={suite} (focused_signoff={focused_signoff}) "
            f"on {ctx.all_dates[0].date()}..{ctx.all_dates[-1].date()}",
            flush=True,
        )

    paper_ledgers = {} if focused_signoff else inspect_paper_ledgers(cfg.equity_data_dir)
    regime_audit = None if focused_signoff else audit_regime_and_switches(ctx)
    shield_audit = [] if focused_signoff else audit_macro_etf_shields(ctx)
    frozen_liquidity_audit = audit_frozen_liquidity_regime(ctx)
    feature_audit = audit_features_and_health(ctx) if (need_features and not focused_signoff) else None

    model_scores: dict[str, np.ndarray] = {}
    submodel_cache: dict[str, dict[str, np.ndarray]] = {}
    model_evals: dict[str, dict[str, Any]] = {}
    baseline_detail: dict[str, Any] = {}

    if suite in ("models", "ablations", "full"):
        for m_name in selected_models:
            spec = MODEL_EXPERIMENT_MAP[m_name]
            if verbose:
                print(f"[Research] Training model experiment: {m_name} ({spec.description})", flush=True)
            sc, extra_meta = train_model_experiment(
                ctx,
                spec,
                cached_scores=model_scores,
                submodel_cache=submodel_cache,
                verbose=verbose,
            )
            model_scores[m_name] = sc
            ev = evaluate_score_strategy(ctx, sc, name=m_name, ablation=FINALS_BENCHMARK_ABLATION)
            ev["summary"]["n_seeds"] = extra_meta.get("n_seeds")
            ev["summary"]["elapsed_sec"] = extra_meta.get("elapsed_sec")
            model_evals[m_name] = ev
            if m_name == "baseline_prod_85f":
                baseline_detail = {
                    "submodel_ic": extra_meta.get("submodel_ic", []),
                    "yearly_returns": ev["yearly_returns"],
                    "quarterly_ic": ev["quarterly_ic"],
                }
            gc.collect()

    model_comp_rows = sorted(
        [ev["summary"] for ev in model_evals.values()],
        key=lambda r: float(r["oos_sharpe"]) if r.get("oos_sharpe") is not None else -1e9,
        reverse=True,
    )

    if (not focused_signoff) and ("baseline_prod_85f" in model_scores):
        ev_old = evaluate_score_strategy(
            ctx,
            model_scores["baseline_prod_85f"],
            name="old_live_baseline_ref",
            ablation=ABLATION_EXPERIMENT_MAP["prod_binary_switch"],
        )
        ev_old["summary"]["n_seeds"] = model_evals["baseline_prod_85f"]["summary"].get("n_seeds")
        model_comp_rows.append(ev_old["summary"])

    ablation_rows: list[dict[str, Any]] = []
    ablation_yearly_table: list[dict[str, Any]] = []
    equity_leg_summary: dict[str, Any] | None = None
    candidate_summary: dict[str, Any] | None = None
    primary_model_name = ""
    primary_model_seeds = int(cfg.n_seeds)

    if suite in ("ablations", "full"):
        if ablation_names:
            unknown_a = [a for a in ablation_names if a not in ABLATION_EXPERIMENT_MAP]
            if unknown_a:
                raise ValueError(
                    f"Unknown ablation experiment(s): {unknown_a}. Available: {sorted(ABLATION_EXPERIMENT_MAP)}"
                )
            selected_abls = list(dict.fromkeys(ablation_names))
        else:
            selected_abls = [spec.name for spec in DEFAULT_ABLATION_EXPERIMENTS]

        ranked_models = [r["variant"] for r in model_comp_rows if r["variant"] in model_scores]
        primary_model_name = ranked_models[0] if ranked_models else next(iter(model_scores))
        primary_model_seeds = int(model_evals[primary_model_name]["summary"].get("n_seeds") or cfg.n_seeds)
        primary_sc = model_scores[primary_model_name]

        ablation_evals: dict[str, dict[str, Any]] = {}
        for a_name in selected_abls:
            a_spec = ABLATION_EXPERIMENT_MAP[a_name]
            ev = evaluate_score_strategy(ctx, primary_sc, name=a_name, ablation=a_spec)
            ablation_evals[a_name] = ev
            ablation_rows.append(ev["summary"])
            ablation_yearly_table.append({"variant": a_name, **ev["yearly_returns"]})

        # Add pure equity-only reference (from the first ablation, e.g. 8 bps non-stress)
        first_non_stress = next(
            (a for a in selected_abls if not ABLATION_EXPERIMENT_MAP[a].is_stress_test),
            selected_abls[0],
        )
        ev_ref = ablation_evals[first_non_stress]
        equity_leg_summary = ev_ref["equity_only_summary"]
        ablation_yearly_table.append({"variant": equity_leg_summary["variant"], **ev_ref["eq_yearly_returns"]})

        if not focused_signoff:
            eligible_abls = [
                a_name
                for a_name in selected_abls
                if (not ABLATION_EXPERIMENT_MAP[a_name].is_stress_test) and (a_name != "prod_binary_switch")
            ]
            if not eligible_abls:
                eligible_abls = [a_name for a_name in selected_abls if not ABLATION_EXPERIMENT_MAP[a_name].is_stress_test]

            if ranked_models and eligible_abls:
                best_a = max(
                    eligible_abls,
                    key=lambda k: float(ablation_evals[k]["summary"]["oos_sharpe"])
                    if ablation_evals[k]["summary"].get("oos_sharpe") is not None
                    else -1e9,
                )
                best_a_spec = ABLATION_EXPERIMENT_MAP[best_a]

                scorecard_rows: list[dict[str, Any]] = []
                yearly_by_model: dict[str, dict[str, float]] = {}
                champ_eval: dict[str, Any] | None = None
                champ_name = ranked_models[0]
                best_oos_sh = -1e9

                for m_nm in ranked_models:
                    ev_m = evaluate_score_strategy(
                        ctx, model_scores[m_nm], name=f"{m_nm}__8bps", ablation=best_a_spec
                    )
                    stress_spec = AblationExperimentSpec(
                        **{
                            **asdict(best_a_spec),
                            "name": f"{m_nm}__20bps",
                            "slippage_bps": 20.0,
                            "is_stress_test": True,
                        }
                    )
                    ev_s = evaluate_score_strategy(ctx, model_scores[m_nm], name=stress_spec.name, ablation=stress_spec)
                    scorecard_rows.append(ev_m["summary"])
                    scorecard_rows.append(ev_s["summary"])
                    yearly_by_model[m_nm] = ev_m["yearly_returns"]
                    sh_val = float(ev_m["summary"].get("oos_sharpe") or -1e9)
                    if sh_val > best_oos_sh:
                        best_oos_sh = sh_val
                        champ_name = m_nm
                        champ_eval = ev_m

                candidate_summary = {
                    "best_model": champ_name,
                    "best_ablation": best_a,
                    "rows": scorecard_rows,
                    "yearly_returns_by_model": yearly_by_model,
                    "quarterly_ic": champ_eval["quarterly_ic"] if champ_eval else {},
                }

    elapsed_total = round(time.time() - t_start, 1)

    reg_json = {k: v for k, v in regime_audit.items() if k not in ("spells_df", "reentry_df")} if regime_audit else None
    feat_json = {k: v for k, v in feature_audit.items() if k != "feature_df"} if feature_audit else None

    report: dict[str, Any] = {
        "meta": {
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "suite": suite,
            "focused_signoff": focused_signoff,
            "primary_model": primary_model_name,
            "primary_model_n_seeds": primary_model_seeds,
            "data_start": str(ctx.all_dates[0].date()),
            "data_end": str(ctx.all_dates[-1].date()),
            "n_days": int(len(ctx.all_dates)),
            "n_symbols": int(len(ctx.symbols)),
            "eval_start": str(ctx.eval_dates[0].date()),
            "eval_end": str(ctx.eval_dates[-1].date()),
            "is_end": cfg.is_end,
            "n_seeds": int(cfg.n_seeds),
            "num_threads": int(cfg.num_threads),
            "elapsed_sec": elapsed_total,
            "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
        },
        "paper_ledgers": paper_ledgers,
        "regime_audit": reg_json,
        "shield_audit": shield_audit,
        "frozen_liquidity_audit": frozen_liquidity_audit,
        "feature_audit": feat_json,
        "model_comparison": model_comp_rows,
        "baseline_detail": baseline_detail,
        "ablation_comparison": ablation_rows,
        "equity_leg_summary": equity_leg_summary,
        "ablation_yearly_table": ablation_yearly_table,
        "candidate_summary": candidate_summary,
    }

    ctx.regime_df.tail(120).to_csv(out_dir / "recent_120d_regime_audit.csv", index=False)
    if regime_audit is not None:
        if not regime_audit["reentry_df"].empty:
            regime_audit["reentry_df"].to_csv(out_dir / "etf_to_equity_reentry_events.csv", index=False)
        if not regime_audit["spells_df"].empty:
            regime_audit["spells_df"].to_csv(out_dir / "regime_spell_durations.csv", index=False)
    if shield_audit:
        pd.DataFrame(shield_audit).to_csv(out_dir / "shield_comparison.csv", index=False)
    if feature_audit is not None:
        feature_audit["feature_df"].to_csv(out_dir / "feature_diagnostics.csv", index=False)
    if model_comp_rows:
        pd.DataFrame(model_comp_rows).to_csv(out_dir / "model_comparison.csv", index=False)
    if ablation_rows:
        pd.DataFrame(ablation_rows).to_csv(out_dir / "ablation_comparison.csv", index=False)
    if ablation_yearly_table:
        pd.DataFrame(ablation_yearly_table).to_csv(out_dir / "ablation_yearly_returns.csv", index=False)

    json_path = out_dir / "ai_handoff_report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")

    md_text = render_ai_handoff_markdown(report)
    md_path = out_dir / "ai_handoff_report.md"
    md_path.write_text(md_text, encoding="utf-8")

    if verbose:
        print(f"[Research] Completed in {elapsed_total:.1f}s. Saved handoff report -> {md_path}", flush=True)

    return report
