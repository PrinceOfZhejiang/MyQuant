"""Portfolio Breadth (20-60 Stocks, Step 5) & Capital Capacity Research Lab (Read-Only).

Evaluates how the current production China A-share small-cap ML strategy
(`right_tail_extratrees` 4-seed dual-head + `cov_l1_convex` damped-volatility
covariance L1 convex QP + pure-domestic macro ETF shield) behaves when portfolio
breadth scales from 20 to 60 stocks in steps of 5:

1. Breadth Sweep Scorecard (21 read-only variants, 1M CNY base capital):
   - Covariance L1 Convex Sweep (`cov_n20_prod_baseline`, `cov_n25` .. `cov_n60`):
     `cov_n20_prod_baseline` uses exact production defaults (`max_w=8.0%`,
     `pool_k=65`, `rebalance_buffer=2.0%`). Wider tiers scale single-stock cap
     (`max_w = 1.25 / target_n`), candidate pool (`pool_k = 3 * target_n + 15`),
     and execution deadband (`rebalance_buffer = 0.40 / target_n`) proportionally.
   - Equal-Weight Buffered Top-K Reference Sweep (`topk_n20` .. `topk_n60`):
     Exact holding count reference (`sell_buffer_k = 6 * target_n`) isolating pure
     alpha dilution across breadth from covariance weighting effects.
   - Engineering Ablations: fixed 2.0% buffer (`cov_n30_fixed_buf20`,
     `cov_n50_fixed_buf20`) and higher liquidity floor (`cov_n50_liq30m`,
     `amt_20d >= 30M CNY`).
2. Portfolio Structure, Diversification & Liquidity Footprint Audit:
   Active holdings distribution (mean/P10/median/P90), effective N (`1 / sum(w^2)`),
   Top-10 concentration, Shenwan L1 industry breadth, median holding 20d ADV,
   pairwise correlation, PC1 variance share, and diversification ratio.
3. Institutional Capital Capacity (`1M / 5M / 20M / 50M / 100M CNY`) x Slippage
   (`8 / 15 / 25 bps`) Frontier across representative tiers (`20 / 30 / 40 / 50 / 60`
   cov tiers + exact `topk_n50`), including real ADV clip rate and capital fill ratio.
4. Per-Seed Stability (4 disjoint seeds captured in single-pass training), monthly
   win rate, and maximum underwater drawdown recovery across representative tiers.
5. Historical Crisis/Surge Windows and Calendar-Year Returns (With Shield & 0% Cash).
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import time
from typing import Any, Literal

import numpy as np
import pandas as pd

from myquant.core.engine import BacktestResult, SimConfig, simulate_exposures
from myquant.core.panel import MarketPanel
from myquant.core.utils import ensure_utc
from myquant.equities.alternative_strategies import ALT_PANEL_KEYS
from myquant.equities.champion_signoff_research import (
    CRISIS_WINDOWS,
    compute_window_metrics,
)
from myquant.equities.config import SmallCapMLConfig
from myquant.equities.continuous_portfolio_research import (
    audit_portfolio_structure,
    compute_monthly_and_underwater_profile,
    run_walkforward_seed_tracked_right_tail_extratrees,
)
from myquant.equities.features import (
    build_packed_smallcap_features,
    rolling_mean,
)
from myquant.equities.macro_shield import (
    build_macro_shield,
    compute_bear_regime,
    compute_liquidity_regime_signals,
    overlay_idle_cash_with_etf,
)
from myquant.equities.models import build_training_targets
from myquant.equities.portfolio_optimizer import build_covariance_l1_weights
from myquant.equities.strategy import (
    apply_regime_state_machine,
    build_buffered_topk_weights,
    cache_to_market_panel,
    compute_perf_summary,
    compute_yearly_returns,
)
from myquant.equities.universe import CausalUniverseMasks, build_causal_liquid_universe

BreadthAllocatorMode = Literal["cov_l1_convex", "buffered_topk"]

TARGET_BREADTH_GRID: tuple[int, ...] = (20, 25, 30, 35, 40, 45, 50, 55, 60)
REPRESENTATIVE_CAPACITY_VARIANTS: tuple[str, ...] = (
    "cov_n20_prod_baseline",
    "cov_n30",
    "cov_n40",
    "cov_n50",
    "cov_n60",
    "topk_n50",
)
REPRESENTATIVE_SEED_VARIANTS: tuple[str, ...] = (
    "cov_n20_prod_baseline",
    "cov_n30",
    "cov_n40",
    "cov_n50",
    "cov_n60",
    "topk_n20",
    "topk_n40",
    "topk_n60",
)
CAPACITY_CAPITAL_GRID: tuple[float, ...] = (
    1_000_000.0,
    5_000_000.0,
    20_000_000.0,
    50_000_000.0,
    100_000_000.0,
)
CAPACITY_SLIPPAGE_GRID_BPS: tuple[float, ...] = (8.0, 15.0, 25.0)


@dataclass(frozen=True)
class BreadthVariantSpec:
    """Declarative configuration for one portfolio breadth experiment variant."""

    name: str
    family: str
    target_n: int
    allocator_mode: BreadthAllocatorMode
    max_stock_weight: float
    candidate_pool_k: int
    rebalance_buffer: float
    sell_buffer_k: int = 120
    min_entry_amt_20d: float | None = None
    description: str = ""


def build_default_breadth_variants(cfg: SmallCapMLConfig) -> list[BreadthVariantSpec]:
    """Build the 21-variant portfolio breadth grid (20 to 60 stocks, step 5)."""
    variants: list[BreadthVariantSpec] = []

    # 1. Production covariance-aware L1 convex QP breadth sweep (9 tiers: 20..60 step 5)
    for n in TARGET_BREADTH_GRID:
        if n == 20:
            variants.append(
                BreadthVariantSpec(
                    name="cov_n20_prod_baseline",
                    family="cov_sweep",
                    target_n=20,
                    allocator_mode="cov_l1_convex",
                    max_stock_weight=float(cfg.max_stock_weight),
                    candidate_pool_k=int(cfg.cov_candidate_pool_k),
                    rebalance_buffer=float(cfg.rebalance_buffer),
                    description="Exact live production cov_l1_convex baseline (max_w=8.0%, pool=65, buf=2.0%)",
                )
            )
        else:
            max_w = round(1.25 / float(n), 4)
            pool_k = max(int(cfg.cov_candidate_pool_k), 3 * n + 15)
            buf = round(0.40 / float(n), 4)
            variants.append(
                BreadthVariantSpec(
                    name=f"cov_n{n}",
                    family="cov_sweep",
                    target_n=n,
                    allocator_mode="cov_l1_convex",
                    max_stock_weight=max_w,
                    candidate_pool_k=pool_k,
                    rebalance_buffer=buf,
                    description=(
                        f"Covariance L1 convex targeting ~{n} stocks "
                        f"(max_w={max_w * 100.0:.2f}%, pool={pool_k}, buf={buf * 100.0:.2f}%)"
                    ),
                )
            )

    # 2. Equal-weight buffered Top-K exact-count reference sweep (9 tiers: 20..60 step 5)
    for n in TARGET_BREADTH_GRID:
        buf = round(0.40 / float(n), 4) if n > 20 else float(cfg.rebalance_buffer)
        variants.append(
            BreadthVariantSpec(
                name=f"topk_n{n}",
                family="topk_sweep",
                target_n=n,
                allocator_mode="buffered_topk",
                max_stock_weight=round(1.0 / float(n), 4),
                candidate_pool_k=6 * n,
                rebalance_buffer=buf,
                sell_buffer_k=6 * n,
                description=f"Equal-weight buffered Top-{n} exact count (sell_buf={6 * n}, buf={buf * 100.0:.2f}%)",
            )
        )

    # 3. Targeted engineering ablations (fixed 2.0% buffer & 30M CNY liquidity floor)
    variants.extend(
        [
            BreadthVariantSpec(
                name="cov_n30_fixed_buf20",
                family="ablation",
                target_n=30,
                allocator_mode="cov_l1_convex",
                max_stock_weight=round(1.25 / 30.0, 4),
                candidate_pool_k=105,
                rebalance_buffer=float(cfg.rebalance_buffer),
                description="Covariance ~30 stocks keeping unscaled 2.0% execution deadband",
            ),
            BreadthVariantSpec(
                name="cov_n50_fixed_buf20",
                family="ablation",
                target_n=50,
                allocator_mode="cov_l1_convex",
                max_stock_weight=round(1.25 / 50.0, 4),
                candidate_pool_k=165,
                rebalance_buffer=float(cfg.rebalance_buffer),
                description="Covariance ~50 stocks keeping unscaled 2.0% execution deadband",
            ),
            BreadthVariantSpec(
                name="cov_n50_liq30m",
                family="ablation",
                target_n=50,
                allocator_mode="cov_l1_convex",
                max_stock_weight=round(1.25 / 50.0, 4),
                candidate_pool_k=165,
                rebalance_buffer=round(0.40 / 50.0, 4),
                min_entry_amt_20d=30_000_000.0,
                description="Covariance ~50 stocks with tighter 30M CNY 20d ADV entry filter",
            ),
        ]
    )
    return variants


def build_variant_target_weights(
    spec: BreadthVariantSpec,
    score_smooth: np.ndarray,
    ret: np.ndarray,
    traded: np.ndarray,
    entry_mask: np.ndarray,
    hold_mask: np.ndarray,
    sw_l1: np.ndarray,
    amt_20d: np.ndarray,
    regime_budget: np.ndarray,
    in_bear: np.ndarray,
    is_april: np.ndarray,
    bear_fast_exit: np.ndarray,
    frozen_liq: np.ndarray,
    cfg: SmallCapMLConfig,
) -> np.ndarray:
    """Build strictly causal daily target weights for a breadth variant."""
    eff_entry = entry_mask
    if spec.min_entry_amt_20d is not None:
        eff_entry = entry_mask & np.isfinite(amt_20d) & (amt_20d >= float(spec.min_entry_amt_20d))

    if spec.allocator_mode == "cov_l1_convex":
        return build_covariance_l1_weights(
            score_smooth,
            ret,
            traded,
            eff_entry,
            hold_mask,
            sw_l1,
            risk_budget=regime_budget,
            max_stock_weight=spec.max_stock_weight,
            max_ind_weight=cfg.max_ind_weight,
            risk_aversion=cfg.cov_risk_aversion,
            turnover_penalty=cfg.cov_turnover_penalty,
            vol_damping_beta=cfg.cov_vol_damping_beta,
            cov_window=cfg.cov_window,
            cov_shrinkage=cfg.cov_shrinkage,
            candidate_pool_k=spec.candidate_pool_k,
        )

    w_topk = build_buffered_topk_weights(
        score_smooth,
        eff_entry,
        sw_l1,
        top_k=spec.target_n,
        sell_buffer_k=spec.sell_buffer_k,
        max_ind_weight=cfg.max_ind_weight,
        min_hold_days=cfg.min_hold_days,
        check_every=cfg.check_every,
    )
    return apply_regime_state_machine(
        w_topk,
        in_bear,
        april_mask=is_april,
        april_scale=cfg.april_scale,
        bear_fast_exit=bear_fast_exit,
        frozen_liquidity=frozen_liq,
        frozen_scale=cfg.liquidity_frozen_scale,
    )


def count_real_weekly_orders(units: np.ndarray) -> float:
    """Count exact weekly executed orders (buy or sell fills) from simulated share units."""
    if units.shape[0] == 0:
        return 0.0
    prev = np.vstack([np.zeros((1, units.shape[1]), dtype=np.float64), units[:-1]])
    changed = np.abs(units - prev) > 1e-6
    return float(np.mean(np.sum(changed, axis=1)) * 5.0)


def compute_adv_clip_and_fill_stats(
    eq_res: BacktestResult,
    target_weights_eval: np.ndarray,
    panel_eval: MarketPanel,
    max_adv_pct: float,
) -> dict[str, float]:
    """Measure real ADV capacity clipping frequency, capital fill ratio, and realized holdings."""
    units = eq_res.units
    n_t, n_s = units.shape
    if n_t == 0:
        return {
            "real_avg_holdings": 0.0,
            "fill_ratio_pct": 0.0,
            "adv_clip_order_rate_pct": 0.0,
            "max_daily_adv_util_pct": 0.0,
        }

    real_w = np.where(np.isfinite(eq_res.weights), eq_res.weights, 0.0)
    tgt_w = np.where(np.isfinite(target_weights_eval), target_weights_eval, 0.0)
    tgt_lev = np.sum(tgt_w, axis=1)
    real_lev = eq_res.portfolio["leverage"].to_numpy(dtype=np.float64)
    active = tgt_lev > 0.05

    real_holdings = np.sum(real_w > 1e-4, axis=1)
    fill_ratios = real_lev[active] / np.maximum(tgt_lev[active], 1e-6) if np.any(active) else np.zeros(0)

    # Approximate executed order notional vs daily amount to measure ADV constraint binding
    prev_units = np.vstack([np.zeros((1, n_s), dtype=np.float64), units[:-1]])
    delta_units = np.abs(units - prev_units)
    exec_px = np.where(np.isfinite(panel_eval.open) & (panel_eval.open > 0.0), panel_eval.open, panel_eval.close)
    trade_notional = delta_units * np.where(np.isfinite(exec_px), exec_px, 0.0)
    amt = np.where(np.isfinite(panel_eval.amount) & (panel_eval.amount > 0.0), panel_eval.amount, np.nan)

    # Compare desired trade notional (from target weight shift) against ADV cap
    cap_series = eq_res.portfolio["capital"].to_numpy(dtype=np.float64)
    prev_cap = np.concatenate([[eq_res.config.initial_capital], cap_series[:-1]])
    prev_w = np.vstack([np.zeros((1, n_s), dtype=np.float64), real_w[:-1]])
    # Next-open execution uses signal from t-1 on day t
    sig_w = np.vstack([np.zeros((1, n_s), dtype=np.float64), tgt_w[:-1]])
    desired_notional = np.abs(sig_w - prev_w) * prev_cap[:, None]
    adv_cap_notional = float(max_adv_pct) * np.where(np.isfinite(amt), amt, 0.0)

    sig_orders = (desired_notional > 1000.0) & np.isfinite(amt) & (amt > 0.0)
    clipped_orders = sig_orders & (desired_notional > adv_cap_notional + 1e-6)
    n_sig_orders = int(np.sum(sig_orders))
    clip_rate = (100.0 * float(np.sum(clipped_orders)) / float(n_sig_orders)) if n_sig_orders > 0 else 0.0

    executed_mask = (trade_notional > 1000.0) & np.isfinite(amt) & (amt > 0.0)
    if np.any(executed_mask):
        adv_util = trade_notional[executed_mask] / amt[executed_mask]
        p95_adv_util = float(np.percentile(adv_util, 95) * 100.0)
    else:
        p95_adv_util = 0.0

    return {
        "real_avg_holdings": round(float(np.mean(real_holdings[active])), 1) if np.any(active) else 0.0,
        "fill_ratio_pct": round(float(np.mean(np.clip(fill_ratios, 0.0, 1.2)) * 100.0), 1)
        if len(fill_ratios) > 0
        else 0.0,
        "adv_clip_order_rate_pct": round(clip_rate, 2),
        "p95_order_adv_pct": round(p95_adv_util, 2),
    }


def audit_breadth_structure(
    weights: np.ndarray,
    ret: np.ndarray,
    traded: np.ndarray,
    sw_l1: np.ndarray,
    amt_20d: np.ndarray,
    eval_mask: np.ndarray,
    *,
    cov_window: int = 60,
    sample_stride: int = 5,
) -> dict[str, float]:
    """Extend portfolio structure audit with breadth quantiles, Top-10 weight, industry count, and ADV."""
    base = audit_portfolio_structure(
        weights, ret, traded, eval_mask, cov_window=cov_window, sample_stride=sample_stride
    )
    w_eval = np.where(np.isfinite(weights[eval_mask]), weights[eval_mask], 0.0)
    amt_eval = amt_20d[eval_mask]
    tot_lev = np.sum(w_eval, axis=1)
    active = tot_lev > 0.05
    if not np.any(active):
        base.update(
            {
                "p10_holdings": 0.0,
                "med_holdings": 0.0,
                "p90_holdings": 0.0,
                "top10_weight_pct": 0.0,
                "avg_ind_count": 0.0,
                "med_holding_adv20_m": 0.0,
            }
        )
        return base

    w_act = w_eval[active]
    amt_act = amt_eval[active]
    n_hold = np.sum(w_act > 1e-4, axis=1)

    groups = np.where(sw_l1 == "", "_OTHER", sw_l1)
    _, ind_codes = np.unique(groups, return_inverse=True)

    top10_list: list[float] = []
    ind_cnt_list: list[int] = []
    med_adv_list: list[float] = []
    for row_i in range(w_act.shape[0]):
        wt = w_act[row_i]
        idx = np.flatnonzero(wt > 1e-4)
        if len(idx) == 0:
            continue
        w_pos = wt[idx]
        w_sum = float(np.sum(w_pos))
        if w_sum > 1e-8:
            top10_w = float(np.sum(np.sort(w_pos)[-10:])) / w_sum
            top10_list.append(top10_w * 100.0)
        ind_cnt_list.append(int(len(np.unique(ind_codes[idx]))))
        a_pos = amt_act[row_i, idx]
        a_pos = a_pos[np.isfinite(a_pos) & (a_pos > 0.0)]
        if len(a_pos) > 0:
            med_adv_list.append(float(np.median(a_pos)) / 1e6)

    base.update(
        {
            "p10_holdings": round(float(np.percentile(n_hold, 10)), 1),
            "med_holdings": round(float(np.median(n_hold)), 1),
            "p90_holdings": round(float(np.percentile(n_hold, 90)), 1),
            "top10_weight_pct": round(float(np.mean(top10_list)), 1) if top10_list else 0.0,
            "avg_ind_count": round(float(np.mean(ind_cnt_list)), 1) if ind_cnt_list else 0.0,
            "med_holding_adv20_m": round(float(np.mean(med_adv_list)), 1) if med_adv_list else 0.0,
        }
    )
    return base


def _simulate_variant_once(
    panel_eval: MarketPanel,
    weights_eval: np.ndarray,
    sh_ret_eval: np.ndarray,
    cfg: SmallCapMLConfig,
    *,
    name: str,
    rebalance_buffer: float,
    initial_capital: float | None = None,
    slippage_bps: float | None = None,
) -> dict[str, Any]:
    """Run one realistic A-share simulation and attach both macro-shield and 0%-cash return series."""
    sim_cfg = SimConfig(
        initial_capital=float(cfg.initial_capital if initial_capital is None else initial_capital),
        target_vol=0.25,
        use_instrument_vol_target=False,
        use_strategy_vol_target=False,
        max_leverage=1.0,
        allow_short=False,
        execution_price="next_open",
        rebalance_freq="daily",
        rebalance_buffer=float(rebalance_buffer),
        lock_suspended=True,
        enforce_price_limits=True,
        lot_size=cfg.lot_size,
        max_adv_pct=cfg.max_adv_pct,
        commission_bps=cfg.commission_bps,
        slippage_bps=float(cfg.slippage_bps if slippage_bps is None else slippage_bps),
        stamp_duty_bps=cfg.stamp_duty_bps,
        trading_days_per_year=cfg.trading_days_per_year,
    )
    eq_res = simulate_exposures(panel_eval, weights_eval, sim_cfg, name=name)
    eq_ret = eq_res.portfolio["capital_return"].to_numpy(dtype=np.float64)
    eq_open_lev = eq_res.portfolio["open_leverage"].to_numpy(dtype=np.float64)
    tot_ret = overlay_idle_cash_with_etf(
        eq_ret,
        eq_open_lev,
        sh_ret_eval,
        cfg.effective_shield_cost_bps,
        aligned_at_open=True,
    )
    ann_to = float(eq_res.portfolio["turnover"].mean() * float(cfg.trading_days_per_year))
    real_orders_wk = count_real_weekly_orders(eq_res.units)
    cap_stats = compute_adv_clip_and_fill_stats(eq_res, weights_eval, panel_eval, cfg.max_adv_pct)
    return {
        "eq_res": eq_res,
        "eq_ret": eq_ret,
        "tot_ret": tot_ret,
        "ann_to": ann_to,
        "real_orders_wk": real_orders_wk,
        "cap_stats": cap_stats,
    }


def run_portfolio_breadth_research_lab(
    cfg: SmallCapMLConfig,
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run read-only 20-60 stock (step 5) portfolio breadth and capital capacity research lab."""
    t_start = time.time()
    for p in (cfg.panel_path, cfg.hetero_path, cfg.hetero_extra_path):
        if not p.exists():
            raise FileNotFoundError(f"Required equity research file not found: {p}")

    needed_keys = set(ALT_PANEL_KEYS) | {
        "val_total_mv",
        "val_circ_mv",
        "val_pe_ttm",
        "val_pb",
        "val_ps",
        "val_pcf",
        "val_peg",
        "board",
        "days_since_ipo",
        "margin_balance",
        "margin_buy",
        "bench_000852_SH",
        "bench_932000_CSI",
    }
    with np.load(cfg.panel_path, allow_pickle=False) as zp:
        panel_data = {k: zp[k] for k in zp.files if k in needed_keys}

    all_dates = pd.DatetimeIndex(pd.to_datetime(panel_data["dates_ns"], unit="ns", utc=True), name="datetime")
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
    first_eval_idx = int(np.flatnonzero(eval_mask)[0])
    predict_start_idx = 0 if start_ts <= pd.Timestamp("2018-01-01", tz="UTC") else max(0, first_eval_idx - 35)

    is_cutoff = pd.Timestamp(ensure_utc(cfg.is_end))
    is_slice = np.asarray(eval_dates <= is_cutoff, dtype=bool)
    oos_slice = np.asarray(eval_dates > is_cutoff, dtype=bool)

    if verbose:
        print(
            f"[BreadthLab] Loading causal universe & 85 features ({all_dates[0].date()}..{all_dates[-1].date()})...",
            flush=True,
        )

    with np.load(cfg.hetero_path, allow_pickle=True) as zh1, np.load(
        cfg.hetero_extra_path, allow_pickle=True
    ) as zh2:
        univ: CausalUniverseMasks = build_causal_liquid_universe(panel_data, zh1, zh2, all_dates, cfg)
        X_features = build_packed_smallcap_features(
            panel_data,
            zh1,
            zh2,
            univ.base_liquid,
            univ.smallcap_pool,
            univ.pv_mv,
            feature_set=cfg.feature_set,
        )

    for unused_key in (
        "val_total_mv",
        "val_circ_mv",
        "val_pe_ttm",
        "val_pb",
        "val_ps",
        "val_pcf",
        "val_peg",
        "board",
        "days_since_ipo",
    ):
        panel_data.pop(unused_key, None)
    gc.collect()

    open_p = panel_data["open"].astype(np.float64)
    close_p = panel_data["close"].astype(np.float64)
    ret = panel_data["returns"].astype(np.float64)
    traded = panel_data["traded"].astype(bool)
    amt = np.where(traded & np.isfinite(panel_data["amount"]), panel_data["amount"].astype(np.float64), np.nan)
    amt_20d = rolling_mean(amt, 20, min_p=5)

    _, train_tgts = build_training_targets(
        open_p, ret, traded, univ.limit_up_open, univ.smallcap_pool, ind_codes, n_ind, cfg
    )

    is_full_history = len(all_dates) >= 600
    min_tr_end = 160 if is_full_history else 100
    min_obs = 60 if is_full_history else 20
    min_grps = 12 if is_full_history else 5

    if verbose:
        print(
            f"[BreadthLab] Single-pass training {cfg.n_seeds}-seed right-tail ExtraTrees ensemble...",
            flush=True,
        )
    train_out = run_walkforward_seed_tracked_right_tail_extratrees(
        X_features,
        univ.smallcap_pool,
        univ.smallcap_pool,
        train_tgts,
        univ.vol_20,
        all_dates,
        cfg,
        predict_start_idx=predict_start_idx,
        min_train_end=min_tr_end,
        min_daily_obs=min_obs,
        min_groups=min_grps,
        verbose=verbose,
    )
    del X_features, train_tgts
    gc.collect()

    prod_probit = train_out["prod_probit"]
    seed_probits: list[np.ndarray] = train_out["seed_probits"]
    sc_smooth = rolling_mean(prod_probit, cfg.score_smooth_days, min_p=1) if cfg.score_smooth_days > 1 else prod_probit
    seed_smooths = [
        rolling_mean(sp, cfg.score_smooth_days, min_p=1) if cfg.score_smooth_days > 1 else sp for sp in seed_probits
    ]

    # Exact production regime state machine & macro ETF shield
    in_bear = compute_bear_regime(
        close_p,
        ret,
        traded,
        univ.base_liquid,
        univ.mv_rank,
        univ.limit_down,
        min_dwell=cfg.bear_min_dwell,
        exit_ma20_mult=cfg.bear_exit_ma20_mult,
        exit_breadth_min=cfg.bear_exit_breadth_min,
        exit_confirm_days=cfg.bear_exit_confirm_days,
    )
    bear_fast_exit, frozen_liq = compute_liquidity_regime_signals(
        len(all_dates),
        mode=cfg.liquidity_regime_mode,
        margin_balance=panel_data.get("margin_balance"),
        margin_buy=panel_data.get("margin_buy"),
        amount=panel_data.get("amount"),
        traded=traded,
        z_window=cfg.liquidity_z_window,
        ignite_z=cfg.liquidity_ignite_z,
        market_amount_ignite_z=cfg.market_amount_ignite_z,
        capitulation_margin_chg20=cfg.liquidity_capitulation_margin_chg20,
        capitulation_rebound_z=cfg.liquidity_capitulation_rebound_z,
        frozen_z=cfg.liquidity_frozen_z,
        frozen_confirm_days=cfg.liquidity_frozen_confirm_days,
    )
    is_april = np.asarray(all_dates.month == 4, dtype=bool)
    effective_bear = in_bear & (~bear_fast_exit)
    regime_budget = np.ones(len(all_dates), dtype=np.float64)
    regime_budget = np.where(frozen_liq, float(cfg.liquidity_frozen_scale), regime_budget)
    regime_budget = np.where(is_april, float(cfg.april_scale), regime_budget)
    regime_budget = np.where(effective_bear, 0.0, regime_budget)

    hold_mask = univ.base_liquid & (univ.mv_rank <= cfg.hold_mv_pct)
    if cfg.exclude_yjyg_landmine:
        hold_mask = hold_mask & (~univ.yjyg_landmine)

    sh_ret_all, _, _ = build_macro_shield(all_dates, cfg)
    sh_ret_eval = sh_ret_all[eval_mask]

    panel_eval = cache_to_market_panel(
        panel_data,
        idx_slice=eval_mask,
        causal_limits=(univ.limit_up, univ.limit_down, univ.limit_up_open, univ.limit_down_open),
    )
    del panel_data
    gc.collect()

    variants = build_default_breadth_variants(cfg)
    variant_by_name = {v.name: v for v in variants}

    # 1. Full 21-variant breadth sweep at base capital (1M CNY, 8 bps slippage)
    scorecard_rows: list[dict[str, Any]] = []
    structure_rows: list[dict[str, Any]] = []
    weights_cache: dict[str, np.ndarray] = {}
    tot_series_map: dict[str, pd.Series] = {}
    eq_series_map: dict[str, pd.Series] = {}

    if verbose:
        print(f"[BreadthLab] Running {len(variants)} portfolio breadth variants (20..60 step 5)...", flush=True)

    for idx_v, spec in enumerate(variants, start=1):
        t_v = time.time()
        w_all = build_variant_target_weights(
            spec,
            sc_smooth,
            ret,
            traded,
            univ.tradable_universe,
            hold_mask,
            sw_l1,
            amt_20d,
            regime_budget,
            in_bear,
            is_april,
            bear_fast_exit,
            frozen_liq,
            cfg,
        )
        w_eval = w_all[eval_mask]
        if spec.name in REPRESENTATIVE_CAPACITY_VARIANTS:
            weights_cache[spec.name] = w_eval

        sim = _simulate_variant_once(
            panel_eval,
            w_eval,
            sh_ret_eval,
            cfg,
            name=spec.name,
            rebalance_buffer=spec.rebalance_buffer,
        )
        s_tot = pd.Series(sim["tot_ret"], index=eval_dates)
        s_eq = pd.Series(sim["eq_ret"], index=eval_dates)
        tot_series_map[spec.name] = s_tot
        eq_series_map[spec.name] = s_eq

        m_full = compute_perf_summary(s_tot, cfg.trading_days_per_year)
        m_is = compute_perf_summary(s_tot.iloc[is_slice], cfg.trading_days_per_year) if np.any(is_slice) else {}
        m_oos = compute_perf_summary(s_tot.iloc[oos_slice], cfg.trading_days_per_year) if np.any(oos_slice) else {}
        m_eq_full = compute_perf_summary(s_eq, cfg.trading_days_per_year)
        m_eq_oos = compute_perf_summary(s_eq.iloc[oos_slice], cfg.trading_days_per_year) if np.any(oos_slice) else {}

        struct = audit_breadth_structure(
            w_all,
            ret,
            traded,
            sw_l1,
            amt_20d,
            eval_mask,
            cov_window=cfg.cov_window,
            sample_stride=5,
        )

        scorecard_rows.append(
            {
                "Variant": spec.name,
                "Family": spec.family,
                "Target_N": spec.target_n,
                "MaxW%": round(spec.max_stock_weight * 100.0, 2),
                "PoolK": spec.candidate_pool_k,
                "Buf%": round(spec.rebalance_buffer * 100.0, 2),
                "AvgHold": struct.get("avg_holdings", 0.0),
                "EffN": struct.get("eff_n_stocks", 0.0),
                "Full_CAGR%": m_full.get("CAGR%", 0.0),
                "Full_Sharpe": m_full.get("Sharpe", 0.0),
                "Full_MDD%": m_full.get("MDD%", 0.0),
                "Full_Calmar": m_full.get("Calmar", 0.0),
                "IS_CAGR%": m_is.get("CAGR%", 0.0),
                "IS_Sharpe": m_is.get("Sharpe", 0.0),
                "OOS_CAGR%": m_oos.get("CAGR%", 0.0),
                "OOS_Sharpe": m_oos.get("Sharpe", 0.0),
                "OOS_MDD%": m_oos.get("MDD%", 0.0),
                "EqOnly_CAGR%": m_eq_full.get("CAGR%", 0.0),
                "EqOnly_Sharpe": m_eq_full.get("Sharpe", 0.0),
                "EqOnly_OOS_CAGR%": m_eq_oos.get("CAGR%", 0.0),
                "AnnTO": round(sim["ann_to"], 2),
                "OrdersWk": round(sim["real_orders_wk"], 1),
            }
        )

        structure_rows.append(
            {
                "Variant": spec.name,
                "Family": spec.family,
                "Target_N": spec.target_n,
                "AvgHold": struct.get("avg_holdings", 0.0),
                "P10_Hold": struct.get("p10_holdings", 0.0),
                "Med_Hold": struct.get("med_holdings", 0.0),
                "P90_Hold": struct.get("p90_holdings", 0.0),
                "EffN": struct.get("eff_n_stocks", 0.0),
                "AvgMaxW%": struct.get("avg_max_weight_pct", 0.0),
                "Top10W%": struct.get("top10_weight_pct", 0.0),
                "AvgIndCnt": struct.get("avg_ind_count", 0.0),
                "MedADV20_M": struct.get("med_holding_adv20_m", 0.0),
                "PairCorr": struct.get("avg_pairwise_corr", 0.0),
                "PC1_Share%": struct.get("pc1_var_share_pct", 0.0),
                "DivRatio": struct.get("diversification_ratio", 0.0),
                "RealAvgHold": sim["cap_stats"]["real_avg_holdings"],
            }
        )

        if verbose:
            print(
                f"  [{idx_v:2d}/{len(variants)}] {spec.name:22s} | AvgHold={struct.get('avg_holdings', 0.0):4.1f} "
                f"(EffN={struct.get('eff_n_stocks', 0.0):4.1f}) | Full={m_full.get('CAGR%', 0.0):6.2f}% "
                f"(Sh={m_full.get('Sharpe', 0.0):.2f}, MDD={m_full.get('MDD%', 0.0):6.2f}%) | "
                f"OOS={m_oos.get('CAGR%', 0.0):6.2f}% (Sh={m_oos.get('Sharpe', 0.0):.2f}) | "
                f"TO={sim['ann_to']:.2f}x ({time.time() - t_v:.1f}s)",
                flush=True,
            )

    # 2. Institutional Capital Capacity x Slippage Frontier (6 representative tiers)
    if verbose:
        print(
            "[BreadthLab] Running Capital Capacity (1M-100M CNY) x Slippage (8/15/25 bps) frontier...",
            flush=True,
        )
    capacity_rows: list[dict[str, Any]] = []
    for v_name in REPRESENTATIVE_CAPACITY_VARIANTS:
        spec = variant_by_name[v_name]
        w_eval = weights_cache[v_name]
        for cap_cny in CAPACITY_CAPITAL_GRID:
            for slip_bps in CAPACITY_SLIPPAGE_GRID_BPS:
                sim = _simulate_variant_once(
                    panel_eval,
                    w_eval,
                    sh_ret_eval,
                    cfg,
                    name=f"{v_name}_{int(cap_cny // 1_000_000)}m_{int(slip_bps)}bps",
                    rebalance_buffer=spec.rebalance_buffer,
                    initial_capital=cap_cny,
                    slippage_bps=slip_bps,
                )
                s_tot = pd.Series(sim["tot_ret"], index=eval_dates)
                m_full = compute_perf_summary(s_tot, cfg.trading_days_per_year)
                m_oos = (
                    compute_perf_summary(s_tot.iloc[oos_slice], cfg.trading_days_per_year)
                    if np.any(oos_slice)
                    else {}
                )
                capacity_rows.append(
                    {
                        "Variant": v_name,
                        "Target_N": spec.target_n,
                        "Capital_M": round(cap_cny / 1_000_000.0, 1),
                        "Slip_bps": round(slip_bps, 1),
                        "Full_CAGR%": m_full.get("CAGR%", 0.0),
                        "Full_Sharpe": m_full.get("Sharpe", 0.0),
                        "Full_MDD%": m_full.get("MDD%", 0.0),
                        "OOS_CAGR%": m_oos.get("CAGR%", 0.0),
                        "OOS_Sharpe": m_oos.get("Sharpe", 0.0),
                        "AnnTO": round(sim["ann_to"], 2),
                        "FillRatio%": sim["cap_stats"]["fill_ratio_pct"],
                        "ADV_Clip%": sim["cap_stats"]["adv_clip_order_rate_pct"],
                        "P95_ADV%": sim["cap_stats"]["p95_order_adv_pct"],
                        "RealHold": sim["cap_stats"]["real_avg_holdings"],
                    }
                )

    # 3. Per-Seed Stability, Monthly Win-Rate & Max Underwater Recovery Audit
    if verbose:
        print(
            f"[BreadthLab] Auditing {len(seed_smooths)}-seed stability & underwater recovery across breadth tiers...",
            flush=True,
        )
    base_tot_ref = tot_series_map["cov_n20_prod_baseline"]
    seed_audit_rows: list[dict[str, Any]] = []
    for v_name in REPRESENTATIVE_SEED_VARIANTS:
        spec = variant_by_name[v_name]
        s_tot_ens = tot_series_map[v_name]
        uw_prof = compute_monthly_and_underwater_profile(s_tot_ens, ref_rets=base_tot_ref)

        seed_full_cagrs: list[float] = []
        seed_oos_cagrs: list[float] = []
        seed_oos_sharpes: list[float] = []
        for s_idx, s_sc in enumerate(seed_smooths):
            w_s = build_variant_target_weights(
                spec,
                s_sc,
                ret,
                traded,
                univ.tradable_universe,
                hold_mask,
                sw_l1,
                amt_20d,
                regime_budget,
                in_bear,
                is_april,
                bear_fast_exit,
                frozen_liq,
                cfg,
            )
            sim_s = _simulate_variant_once(
                panel_eval,
                w_s[eval_mask],
                sh_ret_eval,
                cfg,
                name=f"{v_name}_seed{s_idx}",
                rebalance_buffer=spec.rebalance_buffer,
            )
            s_ret = pd.Series(sim_s["tot_ret"], index=eval_dates)
            mf_s = compute_perf_summary(s_ret, cfg.trading_days_per_year)
            mo_s = (
                compute_perf_summary(s_ret.iloc[oos_slice], cfg.trading_days_per_year)
                if np.any(oos_slice)
                else {}
            )
            seed_full_cagrs.append(float(mf_s.get("CAGR%", 0.0)))
            seed_oos_cagrs.append(float(mo_s.get("CAGR%", 0.0)))
            seed_oos_sharpes.append(float(mo_s.get("Sharpe", 0.0)))

        seed_audit_rows.append(
            {
                "Variant": v_name,
                "Target_N": spec.target_n,
                "Seed_Full_Mean%": round(float(np.mean(seed_full_cagrs)), 2) if seed_full_cagrs else 0.0,
                "Seed_Full_Std%": round(float(np.std(seed_full_cagrs, ddof=1)), 2)
                if len(seed_full_cagrs) > 1
                else 0.0,
                "Seed_OOS_Min%": round(float(np.min(seed_oos_cagrs)), 2) if seed_oos_cagrs else 0.0,
                "Seed_OOS_Max%": round(float(np.max(seed_oos_cagrs)), 2) if seed_oos_cagrs else 0.0,
                "Seed_OOS_Std%": round(float(np.std(seed_oos_cagrs, ddof=1)), 2)
                if len(seed_oos_cagrs) > 1
                else 0.0,
                "Seed_OOS_Sh_Min": round(float(np.min(seed_oos_sharpes)), 2) if seed_oos_sharpes else 0.0,
                "Monthly_Win%": uw_prof.get("monthly_win_rate_pct", 0.0),
                "Worst_Month%": uw_prof.get("worst_month_pct", 0.0),
                "Max_UW_Days": uw_prof.get("max_underwater_days", 0),
                "Corr_vs_Base": uw_prof.get("corr_vs_baseline", 1.0),
            }
        )

    # 4. Historical Crisis & Surge Windows (all 9 cov_sweep tiers + topk_n20/topk_n50)
    crisis_variants = [v.name for v in variants if v.family == "cov_sweep"] + ["topk_n20", "topk_n50"]
    short_names = {
        vn: vn.replace("cov_n20_prod_baseline", "cov_20").replace("cov_n", "cov_").replace("topk_n", "topk_")
        for vn in crisis_variants
    }
    crisis_rets_map = {
        short_names[vn]: tot_series_map[vn].to_numpy(dtype=np.float64) for vn in crisis_variants
    }
    raw_crisis_rows = compute_window_metrics(eval_dates, crisis_rets_map, windows=CRISIS_WINDOWS)
    crisis_rows: list[dict[str, Any]] = []
    for raw_r in raw_crisis_rows:
        row: dict[str, Any] = {"Window": raw_r["window"], "Days": raw_r["days"]}
        for vn in crisis_variants:
            col = short_names[vn]
            row[f"{col}_Ret/MDD"] = f"{raw_r[f'{col}_ret']:+.1f}% / {raw_r[f'{col}_mdd']:.1f}%"
        crisis_rows.append(row)

    # 5. Calendar-Year Returns Comparison (With Shield & Pure Equity 0% Cash)
    yearly_cols = [v.name for v in variants if v.family == "cov_sweep"] + ["topk_n20", "topk_n40", "topk_n60"]
    all_years = sorted({int(y) for y in eval_dates.year})
    yearly_shield_rows: list[dict[str, Any]] = []
    yearly_eq_rows: list[dict[str, Any]] = []

    yr_shield_by_v = {vn: compute_yearly_returns(tot_series_map[vn]) for vn in yearly_cols}
    yr_eq_by_v = {vn: compute_yearly_returns(eq_series_map[vn]) for vn in yearly_cols}
    for yr in all_years:
        r_sh: dict[str, Any] = {"Year": yr}
        r_eq: dict[str, Any] = {"Year": yr}
        for vn in yearly_cols:
            col = vn.replace("cov_n20_prod_baseline", "cov_20").replace("cov_n", "cov_").replace("topk_n", "topk_")
            r_sh[col] = float(yr_shield_by_v[vn].get(yr, np.nan))
            r_eq[col] = float(yr_eq_by_v[vn].get(yr, np.nan))
        yearly_shield_rows.append(r_sh)
        yearly_eq_rows.append(r_eq)

    elapsed = round(time.time() - t_start, 1)
    if verbose:
        print(f"[BreadthLab] Completed 20-60 stock breadth & capacity sweep in {elapsed:.1f}s.", flush=True)

    return {
        "meta": {
            "lab_name": "portfolio_breadth_20_to_60_step5",
            "target_breadth_grid": list(TARGET_BREADTH_GRID),
            "n_variants": len(variants),
            "n_seeds": int(cfg.n_seeds),
            "base_capital_cny": float(cfg.initial_capital),
            "capital_grid_m_cny": [round(c / 1_000_000.0, 1) for c in CAPACITY_CAPITAL_GRID],
            "slippage_grid_bps": list(CAPACITY_SLIPPAGE_GRID_BPS),
            "elapsed_sec": elapsed,
        },
        "breadth_scorecard": scorecard_rows,
        "portfolio_structure_audit": structure_rows,
        "capacity_friction_grid": capacity_rows,
        "seed_stability_audit": seed_audit_rows,
        "crisis_window_audit": crisis_rows,
        "yearly_returns_with_shield": yearly_shield_rows,
        "yearly_returns_zero_cash": yearly_eq_rows,
    }
