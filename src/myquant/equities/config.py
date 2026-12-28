"""Centralized configuration for the China A-share small-cap ML equity strategy."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from myquant.core.utils import PROJECT_ROOT

FeatureSet = Literal["core", "extended"]
ModelArchitecture = Literal["right_tail_extratrees", "legacy_lowvol_three_tree"]
TargetMode = Literal["industry_residual", "beta_ind_residual", "style_ind_residual"]
PortfolioAllocator = Literal["adaptive_equal_weight", "cov_l1_convex", "buffered_topk"]
BearRegimeMode = Literal["state_machine", "simple_ma60", "vol_target", "off"]
LiquidityRegimeMode = Literal["margin_open", "margin_lag1", "market_amount", "off"]
ShieldPool = Literal[
    "domestic_core", "domestic_plus_energy", "bond_gold_trend", "money_market_only", "all_weather_erc"
]
ShieldExecution = Literal["market_open", "tr_nav"]
ShieldWeighting = Literal["ew", "inv_vol"]

DEFAULT_EQUITY_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "equities"
DEFAULT_MACRO_ETF_DIR = PROJECT_ROOT / "data" / "raw" / "etfs" / "macro"
DEFAULT_EQUITY_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "equities"


@dataclass(frozen=True)
class SmallCapMLConfig:
    """Immutable parameter specification for the small-cap ML equity strategy and macro shield."""

    # Data locations
    equity_data_dir: Path = DEFAULT_EQUITY_DATA_DIR
    macro_etf_dir: Path = DEFAULT_MACRO_ETF_DIR
    panel_filename: str = "research_panel_2018_2026.npz"
    hetero_filename: str = "hetero_pit_factors_2018_2026.npz"
    hetero_extra_filename: str = "hetero_pit_extra_2018_2026.npz"

    # Evaluation dates (history prior to eval_start is used strictly causally for warmup)
    eval_start: str = "2018-01-01"
    eval_end: str | None = None
    is_end: str = "2022-12-31"

    # Causal liquid small-cap universe constraints
    min_amt_20d: float = 20_000_000.0
    min_close: float = 2.5
    min_ipo_days: int = 365
    smallcap_mv_pct: float = 0.40
    st_band_window: int = 60
    max_recent_limit_ups_5d: int = 2
    exclude_yjyg_landmine: bool = True
    use_raw_price_proxy: bool = True

    # Feature specification: "extended" (84 qfq-invariant features) or "core" (64 baseline features)
    feature_set: FeatureSet = "extended"

    # Walk-forward ML architecture & right-tail target configuration
    # Default: 4-seed right-tail ExtraTrees dual-head (L2 regression + raw-return asymmetric classifier)
    # on industry-residual 10/20/40d targets (preserving market beta and right-tail upside).
    model_architecture: ModelArchitecture = "right_tail_extratrees"
    target_mode: TargetMode = "industry_residual"
    neutralize_score_styles: bool = False
    target_clip_low: float = -0.25
    target_clip_high: float = 0.60
    handle_target_censoring: bool = True
    target_censor_delay_days: int = 10
    target_censor_loss: float = -0.35
    use_sample_uniqueness: bool = False
    use_vol_scaled_target: bool = False
    right_tail_reg_weight: float = 0.55
    right_tail_cls_weight: float = 0.45
    # Legacy 3-model ensemble weights (lgbm_regression, extratrees_regression, extratrees_asymmetric_classifier)
    model_weights: tuple[float, float, float] = (0.35, 0.35, 0.30)
    horizons: tuple[int, ...] = (10, 20, 40)
    horizon_weights: tuple[float, ...] = (0.25, 0.45, 0.30)
    asym_bot_weight: float = 0.35
    refit_months: int = 2
    train_window: int = 480
    half_life: float = 240.0
    n_seeds: int = 4
    num_threads: int = 4
    score_smooth_days: int = 2
    lgbm_max_depth: int = 3
    lgbm_num_leaves: int = 8
    lgbm_min_data_in_leaf: int = 300
    lgbm_lambda_l2: float = 250.0
    lgbm_n_rounds: int = 90
    et_max_depth: int = 3
    et_num_leaves: int = 10
    et_min_data_in_leaf: int = 350
    et_lambda_l2: float = 300.0
    et_n_rounds: int = 110

    # Portfolio construction: default lifecycle liquidity-adaptive equal-weight (or cov_l1_convex / buffered_topk)
    portfolio_allocator: PortfolioAllocator = "adaptive_equal_weight"
    adaptive_min_k: int = 30
    adaptive_max_k: int = 180
    adaptive_adv_cap_pct: float = 0.008
    adaptive_stock_adv_gate_pct: float = 0.0
    adaptive_hold_adv_relax: float = 0.70
    adaptive_sell_buffer_mult: int = 6
    adaptive_ema_span: int = 20
    adaptive_max_daily_k_step: int = 1
    adaptive_rebalance_buffer_mult: float = 0.40
    rebalance_every_days: int = 1
    enforce_star_200_lot: bool = True

    # Alternative covariance-aware L1 convex QP parameters (used when portfolio_allocator == "cov_l1_convex")
    max_stock_weight: float = 0.08
    cov_vol_damping_beta: float = 0.50
    cov_risk_aversion: float = 1.60
    cov_turnover_penalty: float = 0.0105
    cov_shrinkage: float = 0.35
    cov_window: int = 60
    cov_candidate_pool_k: int = 65
    hold_mv_pct: float = 0.60

    # Legacy daily buffered top-K portfolio parameters (used when portfolio_allocator == "buffered_topk")
    top_k: int = 20
    sell_buffer_k: int = 120
    min_hold_days: int = 10
    max_ind_weight: float = 0.25
    check_every: int = 1

    # Market bear-regime filter, continuous volatility targeting, April shield, and liquidity signals
    bear_regime_mode: BearRegimeMode = "state_machine"
    equity_vol_target: float = 0.14
    min_equity_weight: float = 0.25
    max_equity_weight: float = 0.80
    vol_target_ema_span: int = 5
    bear_min_dwell: int = 3
    bear_exit_ma20_mult: float = 1.010
    bear_exit_breadth_min: float = 0.50
    bear_exit_confirm_days: int = 2
    april_scale: float = 0.0
    liquidity_regime_mode: LiquidityRegimeMode = "margin_open"
    liquidity_z_window: int = 120
    liquidity_ignite_z: float = 1.8
    market_amount_ignite_z: float = 1.5
    liquidity_capitulation_margin_chg20: float = -0.05
    liquidity_capitulation_rebound_z: float = 0.5
    liquidity_frozen_z: float = -1.0
    liquidity_frozen_scale: float = 0.0
    liquidity_frozen_confirm_days: int = 2

    # Pure-domestic macro ETF defensive shield
    shield_pool: ShieldPool = "domestic_plus_energy"
    shield_exec: ShieldExecution = "market_open"
    shield_weighting: ShieldWeighting = "inv_vol"
    shield_top_k: int = 2
    shield_hold_buf: int = 3
    shield_rebal_weeks: int = 1
    shield_ma_window: int = 60
    shield_entry_prem_cap: float = 0.015
    shield_hold_prem_cap: float = 0.030
    shield_cost_bps: float | None = None
    use_aligned_etf_timeline: bool = True

    # A-share realistic equity backtest execution parameters
    initial_capital: float = 1_000_000.0
    commission_bps: float = 2.5
    slippage_bps: float = 8.0
    stamp_duty_bps: float = 5.0
    impact_coeff: float = 0.0
    open_window_adv_frac: float = 0.15
    use_lagged_exec_adv: bool = True
    rebalance_buffer: float = 0.020
    lot_size: int = 100
    max_adv_pct: float = 0.05
    trading_days_per_year: int = 242

    def __post_init__(self) -> None:
        if self.min_amt_20d < 0.0:
            raise ValueError("min_amt_20d must be non-negative")
        if self.min_close <= 0.0:
            raise ValueError("min_close must be positive")
        if not (0.0 < self.smallcap_mv_pct <= 1.0):
            raise ValueError("smallcap_mv_pct must lie in (0, 1]")
        if self.feature_set not in ("core", "extended"):
            raise ValueError(f"Unsupported feature_set: {self.feature_set}")
        if self.model_architecture not in ("right_tail_extratrees", "legacy_lowvol_three_tree"):
            raise ValueError(f"Unsupported model_architecture: {self.model_architecture}")
        if self.target_mode not in ("industry_residual", "beta_ind_residual", "style_ind_residual"):
            raise ValueError(f"Unsupported target_mode: {self.target_mode}")
        if self.target_censor_delay_days < 0:
            raise ValueError("target_censor_delay_days must be non-negative")
        if not (-1.0 < self.target_censor_loss <= 0.0):
            raise ValueError("target_censor_loss must lie in (-1, 0]")
        if self.portfolio_allocator not in ("adaptive_equal_weight", "cov_l1_convex", "buffered_topk"):
            raise ValueError(f"Unsupported portfolio_allocator: {self.portfolio_allocator}")
        if self.adaptive_min_k < 1 or self.adaptive_max_k < self.adaptive_min_k:
            raise ValueError("adaptive_max_k must be >= adaptive_min_k >= 1")
        if not (0.0 < self.adaptive_adv_cap_pct <= 0.50):
            raise ValueError("adaptive_adv_cap_pct must lie in (0, 0.5]")
        if not (0.0 <= self.adaptive_stock_adv_gate_pct <= 0.50):
            raise ValueError("adaptive_stock_adv_gate_pct must lie in [0, 0.5]")
        if not (0.0 < self.adaptive_hold_adv_relax <= 1.0):
            raise ValueError("adaptive_hold_adv_relax must lie in (0, 1]")
        if self.adaptive_sell_buffer_mult < 1 or self.adaptive_ema_span < 2 or self.adaptive_max_daily_k_step < 1:
            raise ValueError("adaptive_sell_buffer_mult >= 1, adaptive_ema_span >= 2, adaptive_max_daily_k_step >= 1")
        if self.adaptive_rebalance_buffer_mult < 0.0 or self.rebalance_every_days < 1:
            raise ValueError("adaptive_rebalance_buffer_mult must be >= 0 and rebalance_every_days >= 1")
        if not (0.0 < self.max_stock_weight <= 1.0):
            raise ValueError("max_stock_weight must lie in (0, 1]")
        if not (0.0 <= self.cov_vol_damping_beta <= 1.0):
            raise ValueError("cov_vol_damping_beta must lie in [0, 1]")
        if self.cov_risk_aversion <= 0.0 or self.cov_turnover_penalty < 0.0:
            raise ValueError("cov_risk_aversion must be > 0 and cov_turnover_penalty >= 0")
        if not (0.0 <= self.cov_shrinkage <= 1.0):
            raise ValueError("cov_shrinkage must lie in [0, 1]")
        if self.cov_window < 10 or self.cov_candidate_pool_k < 5:
            raise ValueError("cov_window must be >= 10 and cov_candidate_pool_k >= 5")
        if not (self.smallcap_mv_pct <= self.hold_mv_pct <= 1.0):
            raise ValueError("hold_mv_pct must lie in [smallcap_mv_pct, 1]")
        if self.target_clip_low >= self.target_clip_high:
            raise ValueError("target_clip_low must be strictly less than target_clip_high")
        if abs((self.right_tail_reg_weight + self.right_tail_cls_weight) - 1.0) > 1e-6:
            raise ValueError("right_tail_reg_weight + right_tail_cls_weight must sum to 1.0")
        if len(self.model_weights) != 3 or abs(sum(self.model_weights) - 1.0) > 1e-6:
            raise ValueError("model_weights must be a 3-tuple summing to 1.0")
        if len(self.horizons) != len(self.horizon_weights) or abs(sum(self.horizon_weights) - 1.0) > 1e-6:
            raise ValueError("horizon_weights must match horizons and sum to 1.0")
        if self.lgbm_max_depth < 1 or self.lgbm_num_leaves < 2 or self.lgbm_min_data_in_leaf < 1:
            raise ValueError("lgbm tree shape parameters must be valid positive integers")
        if self.lgbm_lambda_l2 < 0.0 or self.lgbm_n_rounds < 1:
            raise ValueError("lgbm_lambda_l2 must be >= 0 and lgbm_n_rounds >= 1")
        if self.et_max_depth < 1 or self.et_num_leaves < 2 or self.et_min_data_in_leaf < 1:
            raise ValueError("et tree shape parameters must be valid positive integers")
        if self.et_lambda_l2 < 0.0 or self.et_n_rounds < 1:
            raise ValueError("et_lambda_l2 must be >= 0 and et_n_rounds >= 1")
        if self.top_k < 1 or self.sell_buffer_k < self.top_k:
            raise ValueError("sell_buffer_k must be >= top_k >= 1")
        if self.min_hold_days < 0:
            raise ValueError("min_hold_days must be non-negative")
        if not (0.0 < self.max_ind_weight <= 1.0):
            raise ValueError("max_ind_weight must lie in (0, 1]")
        if self.refit_months < 1 or self.train_window < 160:
            raise ValueError("refit_months must be >= 1 and train_window >= 160")
        if self.n_seeds < 1 or self.num_threads < 1:
            raise ValueError("n_seeds and num_threads must be >= 1")
        if self.bear_regime_mode not in ("state_machine", "simple_ma60", "vol_target", "off"):
            raise ValueError(f"Unsupported bear_regime_mode: {self.bear_regime_mode}")
        if self.equity_vol_target <= 0.0 or not (0.0 <= self.min_equity_weight <= self.max_equity_weight <= 1.0):
            raise ValueError("equity_vol_target > 0 and 0 <= min_equity_weight <= max_equity_weight <= 1 required")
        if self.vol_target_ema_span < 1:
            raise ValueError("vol_target_ema_span must be >= 1")
        if self.bear_min_dwell < 1 or self.bear_exit_confirm_days < 1:
            raise ValueError("bear_min_dwell and bear_exit_confirm_days must be >= 1")
        if self.bear_exit_ma20_mult <= 0.0 or not (0.0 <= self.bear_exit_breadth_min <= 1.0):
            raise ValueError("bear_exit_ma20_mult must be > 0 and bear_exit_breadth_min in [0, 1]")
        if self.liquidity_regime_mode not in ("margin_open", "margin_lag1", "market_amount", "off"):
            raise ValueError(f"Unsupported liquidity_regime_mode: {self.liquidity_regime_mode}")
        if self.liquidity_z_window < 20:
            raise ValueError("liquidity_z_window must be >= 20")
        if not (0.0 <= self.liquidity_frozen_scale <= 1.0):
            raise ValueError("liquidity_frozen_scale must lie in [0, 1]")
        if self.liquidity_frozen_confirm_days < 1:
            raise ValueError("liquidity_frozen_confirm_days must be >= 1")
        if self.shield_pool not in (
            "domestic_core",
            "domestic_plus_energy",
            "bond_gold_trend",
            "money_market_only",
            "all_weather_erc",
        ):
            raise ValueError(f"Unsupported shield_pool: {self.shield_pool}")
        if self.shield_exec not in ("market_open", "tr_nav"):
            raise ValueError(f"Unsupported shield_exec: {self.shield_exec}")
        if self.shield_weighting not in ("ew", "inv_vol"):
            raise ValueError(f"Unsupported shield_weighting: {self.shield_weighting}")
        if self.shield_rebal_weeks < 1:
            raise ValueError("shield_rebal_weeks must be >= 1")
        if self.impact_coeff < 0.0 or not (0.01 <= self.open_window_adv_frac <= 1.0):
            raise ValueError("impact_coeff must be >= 0 and open_window_adv_frac in [0.01, 1.0]")

    @classmethod
    def parsimonious_production(cls, **overrides: object) -> SmallCapMLConfig:
        """First-principles pure-equity preset: style-neutralized, low-turnover, zero hindsight timing.

        Neutralizes both training targets and inference scores against Shenwan L1 industries plus
        Size/Liquidity/Volatility risk factors, removes noisy 10d churn in favor of 20d/40d horizons
        with weekly rebalancing, 20d min-hold, 50-stock minimum breadth, sample uniqueness weighting,
        and realistic opening-impact friction.
        """
        defaults: dict[str, object] = {
            "target_mode": "style_ind_residual",
            "neutralize_score_styles": True,
            "horizons": (20, 40),
            "horizon_weights": (0.50, 0.50),
            "score_smooth_days": 5,
            "rebalance_every_days": 5,
            "min_hold_days": 20,
            "adaptive_min_k": 50,
            "adaptive_sell_buffer_mult": 10,
            "adaptive_rebalance_buffer_mult": 0.60,
            "bear_regime_mode": "off",
            "april_scale": 1.0,
            "liquidity_regime_mode": "off",
            "shield_pool": "money_market_only",
            "use_sample_uniqueness": True,
            "handle_target_censoring": True,
            "use_raw_price_proxy": True,
            "use_lagged_exec_adv": True,
            "use_aligned_etf_timeline": True,
            "slippage_bps": 15.0,
            "impact_coeff": 0.25,
            "open_window_adv_frac": 0.15,
            "max_adv_pct": 0.02,
        }
        defaults.update(overrides)
        return cls(**defaults)  # type: ignore[arg-type]

    @classmethod
    def all_weather_production(cls, **overrides: object) -> SmallCapMLConfig:
        """Institutional All-Weather preset: style-neutral low-turnover equities + continuous vol-target + ERC bonds/gold.

        Replaces all binary market-timing and April/margin rules with Moreira-Muir continuous
        volatility-targeted equity allocation (`[25%, 80%]`, target 14% equity vol) paired with
        a permanent, trend-free, monthly inverse-volatility defensive sleeve (`511260.SH` + `518880.SH`).
        """
        defaults: dict[str, object] = {
            "bear_regime_mode": "vol_target",
            "equity_vol_target": 0.14,
            "min_equity_weight": 0.25,
            "max_equity_weight": 0.80,
            "vol_target_ema_span": 5,
            "shield_pool": "all_weather_erc",
            "shield_rebal_weeks": 4,
        }
        defaults.update(overrides)
        return cls.parsimonious_production(**defaults)

    @classmethod
    def static_all_weather_production(cls, **overrides: object) -> SmallCapMLConfig:
        """Zero-timing institutional preset: constant 60% style-neutral equities + 40% bond/gold ERC sleeve."""
        defaults: dict[str, object] = {
            "bear_regime_mode": "vol_target",
            "equity_vol_target": 0.14,
            "min_equity_weight": 0.60,
            "max_equity_weight": 0.60,
            "vol_target_ema_span": 1,
            "shield_pool": "all_weather_erc",
            "shield_rebal_weeks": 4,
        }
        defaults.update(overrides)
        return cls.parsimonious_production(**defaults)

    @classmethod
    def cov_l1_convex_baseline(cls, **overrides: object) -> SmallCapMLConfig:
        """Construct the previous 4-seed right-tail ExtraTrees + covariance-aware L1 convex baseline."""
        defaults: dict[str, object] = {"portfolio_allocator": "cov_l1_convex"}
        defaults.update(overrides)
        return cls(**defaults)  # type: ignore[arg-type]

    @classmethod
    def buffered_topk_baseline(cls, **overrides: object) -> SmallCapMLConfig:
        """Construct the previous 4-seed right-tail ExtraTrees + buffered equal-weight Top-20 baseline."""
        defaults: dict[str, object] = {"portfolio_allocator": "buffered_topk"}
        defaults.update(overrides)
        return cls(**defaults)  # type: ignore[arg-type]

    @classmethod
    def legacy_lowvol_baseline(cls, **overrides: object) -> SmallCapMLConfig:
        """Construct the earlier 2-seed beta+industry-neutral 3-tree low-vol Top-20 baseline config."""
        defaults: dict[str, object] = {
            "model_architecture": "legacy_lowvol_three_tree",
            "target_mode": "beta_ind_residual",
            "portfolio_allocator": "buffered_topk",
            "target_clip_low": -0.20,
            "target_clip_high": 0.30,
            "use_vol_scaled_target": True,
            "horizons": (5, 10, 20),
            "horizon_weights": (0.30, 0.45, 0.25),
            "asym_bot_weight": 0.50,
            "n_seeds": 2,
        }
        defaults.update(overrides)
        return cls(**defaults)  # type: ignore[arg-type]

    @property
    def effective_rebalance_buffer(self) -> float:
        """Return baseline no-trade drift deadband matching the selected portfolio allocator."""
        if self.portfolio_allocator == "adaptive_equal_weight":
            return round(float(self.adaptive_rebalance_buffer_mult) / float(self.adaptive_min_k), 6)
        return float(self.rebalance_buffer)

    @property
    def effective_shield_cost_bps(self) -> float:
        """Return one-way ETF switching cost in bps matching the selected shield execution mode."""
        if self.shield_cost_bps is not None:
            return float(self.shield_cost_bps)
        if self.shield_pool == "money_market_only":
            return 1.0
        if self.shield_pool in ("bond_gold_trend", "all_weather_erc"):
            return 2.0
        return 5.0 if self.shield_exec == "market_open" else 3.0

    @property
    def panel_path(self) -> Path:
        return Path(self.equity_data_dir) / self.panel_filename

    @property
    def hetero_path(self) -> Path:
        return Path(self.equity_data_dir) / self.hetero_filename

    @property
    def hetero_extra_path(self) -> Path:
        return Path(self.equity_data_dir) / self.hetero_extra_filename
