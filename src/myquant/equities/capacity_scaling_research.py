"""Round-12 Institutional Large-Capital Capacity & Nonlinear Market-Impact Scaling Lab (Read-Only).

Provides an honest, institutional-grade capacity audit from 1M to 500M CNY without mutating
any live production strategy code:

1. Realistic Almgren-Chriss Square-Root Market-Impact Simulator (`simulate_capacity_impact`):
   - Evaluates both **Constant-AUM** (renormalizing account notional to exact `aum_cny` at each
     session open while preserving physical weights, suspended/limit locks, 100-share lots,
     and multi-day 5% ADV partial fills—eliminating 9-year compounding distortion) and
     **Compounding-AUM** trajectories.
   - Charges per-stock nonlinear slippage on every order:
       `slip_bps = base_bps + impact_y * vol_20d * sqrt(trade_notional / eff_adv)`
     under both Normal Institutional TWAP (`base=8 bps, Y=0.40`) and Harsh Crowded Stress
     (`base=12 bps, Y=0.70`), strictly enforcing `max_adv_pct = 5%` daily participation caps.
   - Reports realized average one-way slippage (bps), mean/P95 ADV participation (%),
     execution fill rate (%), average equity leverage, and estimated annual profit (M CNY).
2. Intraday Execution Timing Audit (`next_open` vs Intraday VWAP proxy `(O+H+L+C)/4`):
   - Tests how much alpha survives when large institutional tickets must spread fills across
     the trading session rather than executing at the 9:25 opening auction.
3. 5 Clean Institutional Scaling Tiers (trained strictly serially with 2 matched walk-forward
   models: `smallcap_20m` and `broad_50m_allmv`, both using `65% ET + 35% LGBM` on identical
   10/20/40d industry-residual right-tail targets + 5d chase guard + `cov_l1_convex`):
   - Tier 1 (`prod_smallcap_20m_w8`): Unmodified production small-cap champion (`mv<=40%`,
     `adv>=20M`, `max_w=8%`, `kappa=105 bps`).
   - Tier 2 (`liq_aware_smallcap_w5_k160`): Same small-cap model + dynamic 4%-ADV single-name
     position cap + `max_w=5%` + `kappa=160 bps` + `adv>=25M`.
   - Tier 3 (`broad_50m_mv65_w4_k180`): Broad mid/small-cap (`mv<=65%`, `adv>=50M`, `max_w=4%`,
     `kappa=180 bps`, dynamic 4%-ADV position cap).
   - Tier 4 (`broad_100m_allmv_w3_k220`): Full-market institutional (`all MV`, `adv>=100M`,
     `max_w=3%`, `kappa=220 bps`, dynamic 4%-ADV position cap).
   - Tier 5 (`broad_200m_allmv_w25_k250`): Mega-capacity full-market (`all MV`, `adv>=200M`,
     `max_w=2.5%`, `kappa=250 bps`, dynamic 4%-ADV position cap).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import gc
import time
from typing import Any, Literal

import numpy as np
import pandas as pd

from myquant.core.utils import ensure_utc
from myquant.equities.alternative_strategies import ALT_PANEL_KEYS
from myquant.equities.champion_signoff_research import (
    CRISIS_WINDOWS,
    build_shield_stress_series,
    compute_window_metrics,
)
from myquant.equities.config import SmallCapMLConfig
from myquant.equities.features import (
    build_packed_smallcap_features,
    fast_cs_rank,
    fast_rowwise_corr,
    rolling_mean,
)
from myquant.equities.macro_shield import (
    compute_bear_regime,
    compute_liquidity_regime_signals,
    overlay_idle_cash_with_etf,
)
from myquant.equities.models import (
    build_industry_residual_target,
    build_open_to_open_target,
    train_smallcap_ml_ensemble,
)
from myquant.equities.portfolio_optimizer import (
    build_covariance_l1_weights,
    estimate_causal_shrunk_covariance,
    solve_l1_turnover_mv_qp,
)
from myquant.equities.strategy import (
    apply_entry_chase_guard,
    compute_perf_summary,
    compute_yearly_returns,
)
from myquant.equities.universe import CausalUniverseMasks, build_causal_liquid_universe

ExecTiming = Literal["next_open", "intraday_vwap"]


@dataclass(frozen=True)
class CapacityTierSpec:
    """Declarative specification for an institutional capacity scaling tier."""

    name: str
    model_pool: Literal["smallcap_20m", "broad_50m_allmv"]
    description: str
    min_adv20_cny: float
    max_mv_pct: float
    hold_mv_pct: float
    max_stock_weight: float
    turnover_penalty: float
    candidate_pool_k: int
    max_pos_adv_frac: float | None = 0.04  # None = unmodified prod (no AUM-aware position cap)
    risk_aversion: float = 1.60


CAPACITY_TIER_SPECS: tuple[CapacityTierSpec, ...] = (
    CapacityTierSpec(
        name="prod_smallcap_20m_w8",
        model_pool="smallcap_20m",
        description="Unmodified production champion (mv<=40%, adv>=20M, max_w=8%, kappa=105bps).",
        min_adv20_cny=20_000_000.0,
        max_mv_pct=0.40,
        hold_mv_pct=0.60,
        max_stock_weight=0.08,
        turnover_penalty=0.0105,
        candidate_pool_k=65,
        max_pos_adv_frac=None,
    ),
    CapacityTierSpec(
        name="liq_aware_smallcap_w5_k160",
        model_pool="smallcap_20m",
        description="Production small-cap model + dynamic 4%-ADV pos cap + max_w=5% + kappa=160bps (adv>=25M).",
        min_adv20_cny=25_000_000.0,
        max_mv_pct=0.40,
        hold_mv_pct=0.60,
        max_stock_weight=0.05,
        turnover_penalty=0.0160,
        candidate_pool_k=90,
        max_pos_adv_frac=0.04,
    ),
    CapacityTierSpec(
        name="broad_50m_mv65_w4_k180",
        model_pool="broad_50m_allmv",
        description="Mid/small-cap scaling tier (mv<=65%, adv>=50M, max_w=4%, kappa=180bps, 4%-ADV cap).",
        min_adv20_cny=50_000_000.0,
        max_mv_pct=0.65,
        hold_mv_pct=0.80,
        max_stock_weight=0.04,
        turnover_penalty=0.0180,
        candidate_pool_k=110,
        max_pos_adv_frac=0.04,
    ),
    CapacityTierSpec(
        name="broad_100m_allmv_w3_k220",
        model_pool="broad_50m_allmv",
        description="Institutional 100M+ tier (all MV, adv>=100M, max_w=3%, kappa=220bps, 4%-ADV cap).",
        min_adv20_cny=100_000_000.0,
        max_mv_pct=1.00,
        hold_mv_pct=1.00,
        max_stock_weight=0.03,
        turnover_penalty=0.0220,
        candidate_pool_k=135,
        max_pos_adv_frac=0.04,
    ),
    CapacityTierSpec(
        name="broad_200m_allmv_w25_k250",
        model_pool="broad_50m_allmv",
        description="Mega-fund 200M+ tier (all MV, adv>=200M, max_w=2.5%, kappa=250bps, 4%-ADV cap).",
        min_adv20_cny=200_000_000.0,
        max_mv_pct=1.00,
        hold_mv_pct=1.00,
        max_stock_weight=0.025,
        turnover_penalty=0.0250,
        candidate_pool_k=150,
        max_pos_adv_frac=0.04,
    ),
)

CONSTANT_AUM_GRID_M: tuple[float, ...] = (1.0, 5.0, 10.0, 20.0, 50.0, 100.0, 300.0, 500.0)


@dataclass(frozen=True)
class ImpactSimResult:
    """Daily returns and execution-quality diagnostics from nonlinear market-impact simulation."""

    equity_returns: np.ndarray
    open_leverage: np.ndarray
    daily_turnover: np.ndarray
    avg_holdings: float
    realized_slippage_bps: float
    avg_adv_part_pct: float
    p95_adv_part_pct: float
    fill_rate_pct: float
    ending_aum_m: float
    early_slip_bps: float
    late_slip_bps: float


def build_liquidity_aware_covariance_l1_weights(
    score: np.ndarray,
    ret: np.ndarray,
    traded: np.ndarray,
    adv20: np.ndarray,
    entry_mask: np.ndarray,
    hold_mask: np.ndarray,
    sw_l1: np.ndarray,
    *,
    risk_budget: np.ndarray,
    aum_cny: float,
    max_pos_adv_frac: float | None = 0.04,
    max_stock_weight: float = 0.05,
    max_ind_weight: float = 0.25,
    risk_aversion: float = 1.60,
    turnover_penalty: float = 0.0160,
    vol_damping_beta: float = 0.50,
    cov_window: int = 60,
    cov_shrinkage: float = 0.35,
    candidate_pool_k: int = 90,
    alpha_scale: float = 0.025,
) -> np.ndarray:
    """Build daily covariance-L1 QP weights with optional AUM-aware per-stock ADV upper bounds.

    When `max_pos_adv_frac` is set, each candidate stock `i` has its single-name weight upper bound
    capped at `min(max_stock_weight, max_pos_adv_frac * adv20[t, i] / aum_cny)` strictly causally,
    preventing large institutional capital from crowding illiquid small-caps.
    """
    if max_pos_adv_frac is None or aum_cny <= 0.0:
        return build_covariance_l1_weights(
            score,
            ret,
            traded,
            entry_mask,
            hold_mask,
            sw_l1,
            risk_budget=risk_budget,
            max_stock_weight=max_stock_weight,
            max_ind_weight=max_ind_weight,
            risk_aversion=risk_aversion,
            turnover_penalty=turnover_penalty,
            vol_damping_beta=vol_damping_beta,
            cov_window=cov_window,
            cov_shrinkage=cov_shrinkage,
            candidate_pool_k=candidate_pool_k,
            alpha_scale=alpha_scale,
        )

    n_t, n_s = score.shape
    w_out = np.zeros((n_t, n_s), dtype=np.float64)
    groups = np.where(sw_l1 == "", "_OTHER", sw_l1)
    _, ind_codes_all = np.unique(groups, return_inverse=True)

    ret_clean = np.where(traded & np.isfinite(ret), ret, np.nan)
    prev_w = np.zeros(n_s, dtype=np.float64)
    inv_aum = float(max_pos_adv_frac) / float(aum_cny)

    for t in range(n_t):
        budget_t = float(np.clip(risk_budget[t], 0.0, 1.0))
        if budget_t <= 1e-4:
            prev_w = np.zeros(n_s, dtype=np.float64)
            w_out[t] = prev_w
            continue

        sc = score[t]
        valid_entry = entry_mask[t] & np.isfinite(sc)
        held_idx = np.flatnonzero(prev_w > 1e-4)
        valid_held = held_idx[hold_mask[t, held_idx]] if len(held_idx) > 0 else np.zeros(0, dtype=np.int64)
        entry_cands = np.flatnonzero(valid_entry)
        if len(entry_cands) < 5 and len(valid_held) == 0:
            prev_w = np.zeros(n_s, dtype=np.float64)
            w_out[t] = prev_w
            continue

        order_e = (
            entry_cands[np.argsort(-sc[entry_cands])[:candidate_pool_k]]
            if len(entry_cands) > candidate_pool_k
            else entry_cands
        )
        cands = np.unique(np.concatenate([order_e, valid_held])) if len(valid_held) > 0 else order_e
        if len(cands) == 0:
            prev_w = np.zeros(n_s, dtype=np.float64)
            w_out[t] = prev_w
            continue

        sc_c = sc[cands].astype(np.float64)
        finite_sc = np.isfinite(sc_c)
        if not np.any(finite_sc):
            prev_w = np.zeros(n_s, dtype=np.float64)
            w_out[t] = prev_w
            continue

        sc_c = np.where(finite_sc, sc_c, -0.5)
        alpha_c = float(alpha_scale) * sc_c
        wp_c = prev_w[cands]

        adv_c = adv20[t, cands]
        adv_cap_c = np.where(np.isfinite(adv_c) & (adv_c > 0.0), adv_c * inv_aum, 0.0)
        entry_cap_c = np.minimum(float(max_stock_weight), adv_cap_c)
        # Existing held names never get forced below current weight if ADV dips slightly,
        # but cannot add above their liquidity-aware cap; non-entry holds stay capped at wp_c.
        upper_c = np.where(valid_entry[cands], entry_cap_c, np.minimum(wp_c, np.maximum(entry_cap_c, wp_c)))
        upper_c = np.maximum(upper_c, 0.0)

        w_start = max(0, t - cov_window + 1)
        r_win = ret_clean[w_start : t + 1, cands]
        cov_c, _ = estimate_causal_shrunk_covariance(
            r_win, half_life=30.0, shrinkage=cov_shrinkage, vol_beta=vol_damping_beta, horizon_scale=20.0
        )

        w_sub = solve_l1_turnover_mv_qp(
            alpha_c,
            cov_c,
            wp_c,
            upper_c,
            ind_codes_all[cands],
            risk_aversion=risk_aversion,
            turnover_penalty=turnover_penalty,
            ind_cap=max_ind_weight,
            budget_cap=budget_t,
        )
        new_w = np.zeros(n_s, dtype=np.float64)
        new_w[cands] = w_sub
        prev_w = new_w
        w_out[t] = new_w

    return w_out


def simulate_capacity_impact(
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    amount_p: np.ndarray,
    adv20_p: np.ndarray,
    vol20_p: np.ndarray,
    traded: np.ndarray,
    limit_up_open: np.ndarray,
    limit_down_open: np.ndarray,
    target_weights: np.ndarray,
    *,
    aum_cny: float,
    constant_aum: bool = True,
    exec_timing: ExecTiming = "next_open",
    base_slippage_bps: float = 8.0,
    impact_y: float = 0.40,
    commission_bps: float = 2.5,
    stamp_duty_bps: float = 5.0,
    max_adv_pct: float = 0.05,
    rebalance_buffer: float = 0.020,
    lot_size: int = 100,
) -> ImpactSimResult:
    """Simulate realistic A-share execution with nonlinear Almgren-Chriss square-root market impact.

    Signal `target_weights[t - 1]` executes on day `t` at `exec_px[t]` (`open[t]` or intraday VWAP
    proxy `(open + high + low + close) / 4`), strictly enforcing:
    - 100-share A-share board lots, 2% no-trade buffer, suspension locks, and open price limits.
    - `max_adv_pct` daily volume participation cap on `amount[t]` (actual session turnover).
    - Nonlinear square-root impact per stock per trade:
        `slip_i = base_slippage_bps / 1e4 + impact_y * sigma_20[t - 1, i] * sqrt(trade_notional / eff_adv)`
      where `eff_adv = min(adv20[t - 1, i], amount[t, i])` to penalize sudden liquidity droughts.
    - When `constant_aum=True`, shares and cash are rescaled cleanly at each day's open so total
      equity equals `aum_cny` (preserving exact physical weights, partial fills, and returns while
      eliminating multi-year compounding distortion).
    """
    n_t, n_s = open_p.shape
    if exec_timing == "intraday_vwap":
        exec_px_all = 0.25 * (open_p + high_p + low_p + close_p)
        exec_px_all = np.where(np.isfinite(exec_px_all) & (exec_px_all > 0.0), exec_px_all, open_p)
    else:
        exec_px_all = open_p

    # Forward-fill mark-to-market close for suspended sessions so NAV stays continuous
    mtm_close = pd.DataFrame(np.where(traded & np.isfinite(close_p) & (close_p > 0.0), close_p, np.nan)).ffill().to_numpy(dtype=np.float64)
    mtm_close = np.where(np.isfinite(mtm_close) & (mtm_close > 0.0), mtm_close, np.where(np.isfinite(open_p) & (open_p > 0.0), open_p, 1.0))

    eq_rets = np.zeros(n_t, dtype=np.float64)
    open_lev = np.zeros(n_t, dtype=np.float64)
    daily_to = np.zeros(n_t, dtype=np.float64)
    holdings_cnt: list[int] = []

    total_trade_notional = 0.0
    total_desired_notional = 0.0
    total_slip_cost = 0.0
    early_trade_notional = 0.0
    early_slip_cost = 0.0
    late_trade_notional = 0.0
    late_slip_cost = 0.0
    part_samples: list[float] = []

    units = np.zeros(n_s, dtype=np.float64)
    cash = float(aum_cny)
    prev_nav_close = float(aum_cny)
    mid_t = n_t // 2

    base_slip = float(base_slippage_bps) / 1e4
    comm_rate = float(commission_bps) / 1e4
    stamp_rate = float(stamp_duty_bps) / 1e4
    lot = float(max(lot_size, 1))

    for t in range(n_t):
        px_exec = exec_px_all[t]
        px_close = mtm_close[t]
        tr_t = traded[t] & np.isfinite(px_exec) & (px_exec > 0.0)
        mtm_open_px = np.where(tr_t, px_exec, px_close)

        # Value portfolio at session open BEFORE rebalancing
        nav_open = cash + float(np.sum(units * mtm_open_px))
        if nav_open <= 1e-6:
            eq_rets[t] = 0.0
            continue

        # In constant-AUM mode, re-anchor portfolio scale to exact `aum_cny` at open (zero impact on weights/returns)
        if constant_aum and abs(nav_open - aum_cny) > 1e-6:
            scale = float(aum_cny) / nav_open
            units = units * scale
            cash = cash * scale
            prev_nav_close = prev_nav_close * scale
            nav_open = float(aum_cny)

        # Signal from t-1 executes at day t open/vwap
        w_sig = target_weights[t - 1] if t > 0 else np.zeros(n_s, dtype=np.float64)
        w_sig = np.where(np.isfinite(w_sig) & (w_sig > 0.0), w_sig, 0.0)

        # Compute desired target shares before liquidity & limit constraints
        raw_tgt = np.where(tr_t & (w_sig > 0.0), (w_sig * nav_open) / np.where(tr_t, px_exec, 1.0), 0.0)
        # Keep suspended shares locked at current units
        raw_tgt = np.where(tr_t, raw_tgt, units)

        # 2% rebalance no-trade buffer
        if rebalance_buffer > 0.0:
            curr_w = (units * mtm_open_px) / nav_open
            tgt_w = (raw_tgt * mtm_open_px) / nav_open
            keep = (units > 0.0) & (raw_tgt > 0.0) & (np.abs(tgt_w - curr_w) < rebalance_buffer)
            raw_tgt = np.where(keep, units, raw_tgt)

        # 100-share A-share board-lot rounding (allow full exit of odd lots when target == 0)
        if lot > 1.0:
            is_buy = (raw_tgt > units) & (raw_tgt > 0.0)
            is_part_sell = (raw_tgt < units) & (raw_tgt > 0.0)
            if np.any(is_buy):
                raw_tgt = np.where(is_buy, units + np.floor((raw_tgt - units) / lot) * lot, raw_tgt)
            if np.any(is_part_sell):
                raw_tgt = np.where(is_part_sell, units - np.floor((units - raw_tgt) / lot) * lot, raw_tgt)

        # Price limits at open (block buying limit-up-open, block selling limit-down-open)
        blocked_buy = limit_up_open[t] & (raw_tgt > units)
        blocked_sell = limit_down_open[t] & (raw_tgt < units)
        tgt_after_lim = np.where(blocked_buy | blocked_sell, units, raw_tgt)

        desired_delta = tgt_after_lim - units
        desired_notional_t = float(np.sum(np.abs(desired_delta) * mtm_open_px))

        # Apply strict daily participation cap: max_adv_pct * actual day-t session amount
        amt_t = np.where(tr_t & np.isfinite(amount_p[t]) & (amount_p[t] > 0.0), amount_p[t], 0.0)
        if max_adv_pct is not None and max_adv_pct > 0.0:
            max_notional = float(max_adv_pct) * amt_t
            max_delta = np.where(tr_t, max_notional / np.where(tr_t, px_exec, 1.0), 0.0)
            if lot > 1.0:
                max_delta = np.floor(max_delta / lot) * lot
            delta = np.clip(desired_delta, -max_delta, max_delta)
        else:
            delta = desired_delta

        # Enforce no-margin / cash constraint on buys
        tgt_u = units + delta
        # Ensure sells happen before buys; cap total buys by available post-sell cash
        sell_u = np.maximum(units - tgt_u, 0.0)
        buy_u = np.maximum(tgt_u - units, 0.0)

        # Compute conservative effective ADV and trailing 20d volatility from t-1 (strictly causal)
        t_prev = max(0, t - 1)
        adv_prev = adv20_p[t_prev]
        eff_adv = np.where(
            np.isfinite(adv_prev) & (adv_prev > 0.0) & (amt_t > 0.0),
            np.minimum(adv_prev, amt_t),
            np.where(amt_t > 0.0, amt_t, np.where(np.isfinite(adv_prev) & (adv_prev > 0.0), adv_prev, 1e7)),
        )
        sig_prev = vol20_p[t_prev]
        sig_eff = np.where(np.isfinite(sig_prev) & (sig_prev > 0.005), np.clip(sig_prev, 0.008, 0.12), 0.028)

        # Estimate sell proceeds after costs to know available cash for buys
        sell_notional = sell_u * mtm_open_px
        sell_part = np.where(sell_notional > 0.0, sell_notional / np.maximum(eff_adv, 1.0), 0.0)
        sell_slip_rate = base_slip + float(impact_y) * sig_eff * np.sqrt(sell_part)
        sell_cost = float(np.sum(sell_notional * (comm_rate + stamp_rate + sell_slip_rate)))
        avail_cash = cash + float(np.sum(sell_notional)) - sell_cost

        buy_notional_raw = float(np.sum(buy_u * mtm_open_px))
        if buy_notional_raw > 0.0:
            # Conservative headroom for buy fees + impact (~1.5% worst-case reserve if tight)
            est_buy_part = (buy_u * mtm_open_px) / np.maximum(eff_adv, 1.0)
            est_buy_slip = base_slip + float(impact_y) * sig_eff * np.sqrt(est_buy_part)
            buy_cash_needed = float(np.sum(buy_u * mtm_open_px * (1.0 + comm_rate + est_buy_slip)))
            if buy_cash_needed > max(avail_cash, 0.0):
                ratio = max(avail_cash, 0.0) / max(buy_cash_needed, 1e-8)
                buy_u = np.floor((buy_u * ratio) / lot) * lot if lot > 1.0 else (buy_u * ratio)

        buy_notional = buy_u * mtm_open_px
        buy_part = np.where(buy_notional > 0.0, buy_notional / np.maximum(eff_adv, 1.0), 0.0)
        buy_slip_rate = base_slip + float(impact_y) * sig_eff * np.sqrt(buy_part)
        buy_cost = float(np.sum(buy_notional * (comm_rate + buy_slip_rate)))

        # Final executed positions and cash
        units = units - sell_u + buy_u
        cash = cash + float(np.sum(sell_notional)) - float(np.sum(buy_notional)) - sell_cost - buy_cost

        # Diagnostics
        exec_notional_arr = sell_notional + buy_notional
        exec_notional_t = float(np.sum(exec_notional_arr))
        slip_cost_t = float(np.sum(sell_notional * sell_slip_rate) + np.sum(buy_notional * buy_slip_rate))
        total_trade_notional += exec_notional_t
        total_desired_notional += desired_notional_t
        total_slip_cost += slip_cost_t
        if t < mid_t:
            early_trade_notional += exec_notional_t
            early_slip_cost += slip_cost_t
        else:
            late_trade_notional += exec_notional_t
            late_slip_cost += slip_cost_t

        traded_idx = np.flatnonzero(exec_notional_arr > 1e-3)
        if len(traded_idx) > 0:
            p_arr = exec_notional_arr[traded_idx] / np.maximum(eff_adv[traded_idx], 1.0)
            part_samples.extend((p_arr * 100.0).tolist())

        eq_val_open_post = float(np.sum(units * mtm_open_px))
        open_lev[t] = float(np.clip(eq_val_open_post / max(nav_open, 1e-8), 0.0, 1.0))
        daily_to[t] = exec_notional_t / max(nav_open, 1e-8)
        n_pos = int(np.sum(units > 1e-6))
        if n_pos > 0:
            holdings_cnt.append(n_pos)

        # Mark to market at day t close
        nav_close = cash + float(np.sum(units * px_close))
        eq_rets[t] = nav_close / max(prev_nav_close, 1e-8) - 1.0
        prev_nav_close = nav_close

    realized_slip = (total_slip_cost / total_trade_notional * 1e4) if total_trade_notional > 1e-6 else float(base_slippage_bps)
    early_slip = (early_slip_cost / early_trade_notional * 1e4) if early_trade_notional > 1e-6 else realized_slip
    late_slip = (late_slip_cost / late_trade_notional * 1e4) if late_trade_notional > 1e-6 else realized_slip
    fill_rate = (total_trade_notional / total_desired_notional * 100.0) if total_desired_notional > 1e-6 else 100.0
    p_np = np.asarray(part_samples, dtype=np.float64)
    avg_part = float(np.mean(p_np)) if len(p_np) > 0 else 0.0
    p95_part = float(np.quantile(p_np, 0.95)) if len(p_np) > 0 else 0.0

    return ImpactSimResult(
        equity_returns=eq_rets,
        open_leverage=open_lev,
        daily_turnover=daily_to,
        avg_holdings=round(float(np.mean(holdings_cnt)), 1) if holdings_cnt else 0.0,
        realized_slippage_bps=round(realized_slip, 1),
        avg_adv_part_pct=round(avg_part, 3),
        p95_adv_part_pct=round(p95_part, 3),
        fill_rate_pct=round(min(fill_rate, 100.0), 1),
        ending_aum_m=round(prev_nav_close / 1e6, 2),
        early_slip_bps=round(early_slip, 1),
        late_slip_bps=round(late_slip, 1),
    )


def run_capacity_scaling_research_lab(
    cfg: SmallCapMLConfig,
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute Round-12 Institutional Large-Capital Capacity & Nonlinear Impact Scaling Lab."""
    t0 = time.time()
    for p in (cfg.panel_path, cfg.hetero_path, cfg.hetero_extra_path):
        if not p.exists():
            raise FileNotFoundError(f"Required equity research file not found: {p}")

    with np.load(cfg.panel_path, allow_pickle=False) as zp:
        panel_data = {k: zp[k] for k in zp.files if k in ALT_PANEL_KEYS}
    all_dates = pd.DatetimeIndex(pd.to_datetime(panel_data["dates_ns"], unit="ns", utc=True), name="datetime")
    sw_l1 = panel_data["sw_l1"]
    uniq_ind, ind_codes = np.unique(np.where(sw_l1 == "", "_OTHER", sw_l1), return_inverse=True)
    n_ind = len(uniq_ind)

    start_ts = pd.Timestamp(ensure_utc(cfg.eval_start))
    eval_mask = np.asarray(all_dates >= start_ts, dtype=bool)
    if cfg.eval_end is not None:
        eval_mask = eval_mask & np.asarray(all_dates <= pd.Timestamp(ensure_utc(cfg.eval_end)), dtype=bool)
    eval_dates = all_dates[eval_mask]
    is_cutoff = pd.Timestamp(ensure_utc(cfg.is_end))
    is_slice = np.asarray(eval_dates <= is_cutoff, dtype=bool)
    oos_slice = np.asarray(eval_dates > is_cutoff, dtype=bool)

    first_eval_idx = int(np.flatnonzero(eval_mask)[0])
    predict_start_idx = 0 if start_ts <= pd.Timestamp("2018-01-01", tz="UTC") else max(0, first_eval_idx - 35)
    is_full_history = len(all_dates) >= 400
    # Matched 2-seed ET + 2-seed LGBM for both pools -> fair apples-to-apples (~40 min on Kaggle)
    eff_seeds = 2 if is_full_history else int(cfg.n_seeds)

    if verbose:
        print(
            f"[CapacityLab] Starting Round-12 Institutional Large-Capital Capacity & Scaling Lab "
            f"({all_dates[0].date()}..{all_dates[-1].date()}, et_seeds={eff_seeds}, lgbm_seeds={eff_seeds})...",
            flush=True,
        )

    open_p = panel_data["open"].astype(np.float64)
    high_p = panel_data["high"].astype(np.float64)
    low_p = panel_data["low"].astype(np.float64)
    close_p = panel_data["close"].astype(np.float64)
    amount_p = panel_data["amount"].astype(np.float64)
    ret = panel_data["returns"].astype(np.float64)
    traded = panel_data["traded"].astype(bool)
    amt_clean = np.where(traded & np.isfinite(amount_p) & (amount_p > 0.0), amount_p, np.nan)
    adv20 = rolling_mean(amt_clean, 20, min_p=5)

    # Build two strictly causal universes:
    # (A) Production small-cap pool (mv<=40%, adv>=20M)
    # (B) Broad high-liquidity pool (all MV, adv>=50M) covering CSI 500 + CSI 1000 + active small/large-caps
    cfg_sc = replace(
        cfg,
        model_architecture="right_tail_hetero_tree",
        n_seeds=eff_seeds,
        hetero_lgbm_n_seeds=eff_seeds,
        smallcap_mv_pct=0.40,
        min_amt_20d=20_000_000.0,
    )
    cfg_broad = replace(
        cfg,
        model_architecture="right_tail_hetero_tree",
        n_seeds=eff_seeds,
        hetero_lgbm_n_seeds=eff_seeds,
        smallcap_mv_pct=1.00,
        hold_mv_pct=1.00,
        min_amt_20d=50_000_000.0,
    )

    with np.load(cfg.hetero_path, allow_pickle=True) as zh1, np.load(
        cfg.hetero_extra_path, allow_pickle=True
    ) as zh2:
        univ_sc: CausalUniverseMasks = build_causal_liquid_universe(panel_data, zh1, zh2, all_dates, cfg_sc)
        univ_broad: CausalUniverseMasks = build_causal_liquid_universe(panel_data, zh1, zh2, all_dates, cfg_broad)

        if verbose:
            print(
                f"  Pool A (smallcap_20m): {univ_sc.tradable_universe[eval_mask].sum(axis=1).mean():.0f} stocks/day | "
                f"Pool B (broad_50m_allmv): {univ_broad.tradable_universe[eval_mask].sum(axis=1).mean():.0f} stocks/day",
                flush=True,
            )

        # Train Model 1 (smallcap_20m) serially, then immediately free its feature matrix to keep RAM bounded
        if verbose:
            print("  [1/2] Building features & training hetero model on Pool A (smallcap_20m)...", flush=True)
        X_sc = build_packed_smallcap_features(
            panel_data, zh1, zh2, univ_sc.base_liquid, univ_sc.smallcap_pool, univ_sc.pv_mv, feature_set=cfg.feature_set
        )
        raw_tgts_sc = {h: build_open_to_open_target(open_p, traded, univ_sc.limit_up_open, h) for h in cfg.horizons}
        ind_tgts_sc = {
            h: build_industry_residual_target(raw_tgts_sc[h], univ_sc.smallcap_pool, ind_codes, n_ind) for h in cfg.horizons
        }
        ens_sc = train_smallcap_ml_ensemble(
            X_sc, univ_sc.smallcap_pool, ind_tgts_sc, univ_sc.vol_20, all_dates, cfg_sc,
            predict_start_idx=predict_start_idx, verbose=verbose,
        )
        sc_smallcap_raw = ens_sc["probit_ensemble"]
        tgt_o10_sc = raw_tgts_sc[10] if 10 in raw_tgts_sc else build_open_to_open_target(open_p, traded, univ_sc.limit_up_open, 10)
        del X_sc, raw_tgts_sc, ind_tgts_sc, ens_sc
        gc.collect()

        # Train Model 2 (broad_50m_allmv) serially
        if verbose:
            print("  [2/2] Building features & training hetero model on Pool B (broad_50m_allmv)...", flush=True)
        X_br = build_packed_smallcap_features(
            panel_data, zh1, zh2, univ_broad.base_liquid, univ_broad.smallcap_pool, univ_broad.pv_mv, feature_set=cfg.feature_set
        )
        raw_tgts_br = {h: build_open_to_open_target(open_p, traded, univ_broad.limit_up_open, h) for h in cfg.horizons}
        ind_tgts_br = {
            h: build_industry_residual_target(raw_tgts_br[h], univ_broad.smallcap_pool, ind_codes, n_ind)
            for h in cfg.horizons
        }
        ens_br = train_smallcap_ml_ensemble(
            X_br, univ_broad.smallcap_pool, ind_tgts_br, univ_broad.vol_20, all_dates, cfg_broad,
            predict_start_idx=predict_start_idx, verbose=verbose,
        )
        sc_broad_raw = ens_br["probit_ensemble"]
        tgt_o10_br = raw_tgts_br[10] if 10 in raw_tgts_br else build_open_to_open_target(open_p, traded, univ_broad.limit_up_open, 10)
        del X_br, raw_tgts_br, ind_tgts_br, ens_br
        gc.collect()

    sc_smallcap = rolling_mean(sc_smallcap_raw, cfg.score_smooth_days, min_p=1) if cfg.score_smooth_days > 1 else sc_smallcap_raw
    sc_broad = rolling_mean(sc_broad_raw, cfg.score_smooth_days, min_p=1) if cfg.score_smooth_days > 1 else sc_broad_raw

    # Compute Rank IC10 / IR10 per model pool
    def _pool_ic(raw_sc: np.ndarray, tgt10: np.ndarray, pool_m: np.ndarray) -> dict[str, float | None]:
        r_t = fast_cs_rank(tgt10, mask=pool_m, pct=True)[eval_mask]
        r_s = fast_cs_rank(raw_sc, mask=pool_m, pct=True)[eval_mask]
        v = fast_rowwise_corr(r_s, r_t)
        vis = v[is_slice]
        vis = vis[np.isfinite(vis)]
        voos = v[oos_slice]
        voos = voos[np.isfinite(voos)]
        return {
            "is_ic10_pct": round(float(np.mean(vis) * 100.0), 2) if len(vis) >= 5 else None,
            "oos_ic10_pct": round(float(np.mean(voos) * 100.0), 2) if len(voos) >= 5 else None,
            "oos_ir10": round(float(np.mean(voos) / max(float(np.std(voos, ddof=1)), 1e-6)), 2) if len(voos) >= 5 else None,
        }

    pool_ic_map = {
        "smallcap_20m": _pool_ic(sc_smallcap_raw, tgt_o10_sc, univ_sc.smallcap_pool),
        "broad_50m_allmv": _pool_ic(sc_broad_raw, tgt_o10_br, univ_broad.smallcap_pool),
    }

    # Identical production macro regime state machine & macro ETF shield across all tiers
    in_bear = compute_bear_regime(
        close_p, ret, traded, univ_sc.base_liquid, univ_sc.mv_rank, univ_sc.limit_down,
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
        amount=amount_p,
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

    shields_dict, _ = build_shield_stress_series(all_dates, cfg)
    sh_normal = shields_dict["normal"]["actual_macro_shield"][eval_mask]
    sh_stress = shields_dict["stress"]["actual_macro_shield"][eval_mask]
    zero_sh = np.zeros(int(np.sum(eval_mask)), dtype=np.float64)

    # Slice evaluation arrays once for fast repeated nonlinear impact simulation
    open_ev = open_p[eval_mask]
    high_ev = high_p[eval_mask]
    low_ev = low_p[eval_mask]
    close_ev = close_p[eval_mask]
    amt_ev = amount_p[eval_mask]
    adv20_ev = adv20[eval_mask]
    vol20_ev = univ_sc.vol_20[eval_mask]
    traded_ev = traded[eval_mask]
    luo_ev = univ_sc.limit_up_open[eval_mask]
    ldo_ev = univ_sc.limit_down_open[eval_mask]
    del panel_data
    gc.collect()

    # Prebuild tier entry & hold masks (all with production 5d chase guard)
    tier_masks: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
    for spec in CAPACITY_TIER_SPECS:
        univ = univ_sc if spec.model_pool == "smallcap_20m" else univ_broad
        sc_use = sc_smallcap if spec.model_pool == "smallcap_20m" else sc_broad
        entry_raw = (
            univ.tradable_universe
            & np.isfinite(adv20)
            & (adv20 >= spec.min_adv20_cny)
            & (univ.mv_rank <= spec.max_mv_pct)
        )
        entry_m = apply_entry_chase_guard(entry_raw, close_p, traded, max_entry_ret5=cfg.max_entry_ret5)
        hold_m = univ.base_liquid & (univ.mv_rank <= spec.hold_mv_pct)
        if cfg.exclude_yjyg_landmine:
            hold_m = hold_m & (~univ.yjyg_landmine)
        avg_cands = float(entry_m[eval_mask].sum(axis=1).mean())
        tier_masks[spec.name] = (sc_use, entry_m, hold_m, avg_cands)

    # Cache QP weights per (tier_name, effective_aum_key) so unconstrained AUMs reuse identical weights
    weights_cache: dict[tuple[str, str], np.ndarray] = {}

    def _get_tier_weights(spec: CapacityTierSpec, aum_m: float) -> np.ndarray:
        aum_cny = aum_m * 1e6
        if spec.max_pos_adv_frac is None:
            key = (spec.name, "unconstrained")
        elif spec.min_adv20_cny * spec.max_pos_adv_frac / aum_cny >= spec.max_stock_weight:
            # Dynamic ADV cap >= max_stock_weight for every entry candidate -> identical to unconstrained
            key = (spec.name, "unconstrained")
        else:
            key = (spec.name, f"{aum_m:.1f}M")

        if key not in weights_cache:
            sc_use, entry_m, hold_m, _ = tier_masks[spec.name]
            eff_adv_frac = None if key[1] == "unconstrained" else spec.max_pos_adv_frac
            weights_cache[key] = build_liquidity_aware_covariance_l1_weights(
                sc_use,
                ret,
                traded,
                adv20,
                entry_m,
                hold_m,
                sw_l1,
                risk_budget=regime_budget,
                aum_cny=aum_cny,
                max_pos_adv_frac=eff_adv_frac,
                max_stock_weight=spec.max_stock_weight,
                max_ind_weight=cfg.max_ind_weight,
                risk_aversion=spec.risk_aversion,
                turnover_penalty=spec.turnover_penalty,
                vol_damping_beta=cfg.cov_vol_damping_beta,
                cov_window=cfg.cov_window,
                cov_shrinkage=cfg.cov_shrinkage,
                candidate_pool_k=spec.candidate_pool_k,
            )
        return weights_cache[key]

    def _eval_sim(
        spec: CapacityTierSpec,
        aum_m: float,
        *,
        constant_aum: bool = True,
        exec_timing: ExecTiming = "next_open",
        base_slip_bps: float = 8.0,
        impact_y: float = 0.40,
        stress_shield: bool = False,
    ) -> tuple[dict[str, Any], np.ndarray, pd.Series, pd.Series]:
        w_full = _get_tier_weights(spec, aum_m)
        sim = simulate_capacity_impact(
            open_ev,
            high_ev,
            low_ev,
            close_ev,
            amt_ev,
            adv20_ev,
            vol20_ev,
            traded_ev,
            luo_ev,
            ldo_ev,
            w_full[eval_mask],
            aum_cny=aum_m * 1e6,
            constant_aum=constant_aum,
            exec_timing=exec_timing,
            base_slippage_bps=base_slip_bps,
            impact_y=impact_y,
            commission_bps=cfg.commission_bps,
            stamp_duty_bps=cfg.stamp_duty_bps,
            max_adv_pct=cfg.max_adv_pct,
            rebalance_buffer=cfg.rebalance_buffer,
            lot_size=cfg.lot_size,
        )
        sh_r = sh_stress if stress_shield else sh_normal
        sh_cost = 15.0 if stress_shield else cfg.effective_shield_cost_bps
        tot_r = overlay_idle_cash_with_etf(sim.equity_returns, sim.open_leverage, sh_r, sh_cost, aligned_at_open=True)
        cash_r = overlay_idle_cash_with_etf(sim.equity_returns, sim.open_leverage, zero_sh, 0.0, aligned_at_open=True)

        tot_s = pd.Series(tot_r, index=eval_dates)
        eq_s = pd.Series(cash_r, index=eval_dates)
        mf = compute_perf_summary(tot_s, cfg.trading_days_per_year)
        mi = compute_perf_summary(tot_s.iloc[is_slice], cfg.trading_days_per_year) if np.any(is_slice) else {}
        mo = compute_perf_summary(tot_s.iloc[oos_slice], cfg.trading_days_per_year) if np.any(oos_slice) else {}
        me_f = compute_perf_summary(eq_s, cfg.trading_days_per_year)
        me_o = compute_perf_summary(eq_s.iloc[oos_slice], cfg.trading_days_per_year) if np.any(oos_slice) else {}

        ann_to = round(float(np.mean(sim.daily_turnover) * float(cfg.trading_days_per_year)), 2)
        avg_lev = round(float(np.mean(sim.open_leverage) * 100.0), 1)
        full_cagr = float(mf.get("CAGR%", 0.0))
        oos_cagr = float(mo.get("CAGR%", 0.0))
        shielded_end_m = round(float(aum_m * np.prod(1.0 + tot_r)), 2)
        row = {
            "tier": spec.name,
            "aum_m_cny": aum_m,
            "full_cagr_pct": mf.get("CAGR%"),
            "full_sharpe": mf.get("Sharpe"),
            "full_mdd_pct": mf.get("MDD%"),
            "full_calmar": mf.get("Calmar"),
            "is_cagr_pct": mi.get("CAGR%"),
            "oos_cagr_pct": mo.get("CAGR%"),
            "oos_sharpe": mo.get("Sharpe"),
            "oos_mdd_pct": mo.get("MDD%"),
            "oos_calmar": mo.get("Calmar"),
            "eq_full_cagr_pct": me_f.get("CAGR%"),
            "oos_eq_cagr_pct": me_o.get("CAGR%"),
            "oos_eq_sharpe": me_o.get("Sharpe"),
            "realized_slip_bps": sim.realized_slippage_bps,
            "avg_adv_part_pct": sim.avg_adv_part_pct,
            "p95_adv_part_pct": sim.p95_adv_part_pct,
            "fill_rate_pct": sim.fill_rate_pct,
            "avg_holdings": sim.avg_holdings,
            "avg_lev_pct": avg_lev,
            "ann_turnover": ann_to,
            "est_ann_profit_m": round(aum_m * (full_cagr / 100.0), 2),
            "oos_ann_profit_m": round(aum_m * (oos_cagr / 100.0), 2),
            "_ending_aum_m": shielded_end_m,
            "_early_slip_bps": sim.early_slip_bps,
            "_late_slip_bps": sim.late_slip_bps,
        }
        return row, tot_r, tot_s, eq_s

    # Section 1 & 2: Tier Baseline (1M) + Full Constant-AUM Capacity Curves (Normal TWAP: base=8bps, Y=0.40)
    tier_overview_rows: list[dict[str, Any]] = []
    normal_curve_rows: list[dict[str, Any]] = []
    normal_lookup: dict[tuple[str, float], dict[str, Any]] = {}
    saved_series: dict[str, tuple[np.ndarray, pd.Series, pd.Series]] = {}
    spec_map = {s.name: s for s in CAPACITY_TIER_SPECS}

    representative_pairs = {
        ("prod_smallcap_20m_w8", 1.0): "prod_20m_at_1M",
        ("liq_aware_smallcap_w5_k160", 20.0): "liq_aware_at_20M",
        ("broad_50m_mv65_w4_k180", 50.0): "broad_50m_at_50M",
        ("broad_100m_allmv_w3_k220", 100.0): "broad_100m_at_100M",
        ("broad_200m_allmv_w25_k250", 300.0): "broad_200m_at_300M",
        ("broad_200m_allmv_w25_k250", 500.0): "broad_200m_at_500M",
    }

    for spec in CAPACITY_TIER_SPECS:
        t_tier = time.time()
        _, _, _, avg_cands = tier_masks[spec.name]
        for aum_m in CONSTANT_AUM_GRID_M:
            row, tot_r, tot_s, eq_s = _eval_sim(
                spec, aum_m, constant_aum=True, exec_timing="next_open", base_slip_bps=8.0, impact_y=0.40
            )
            clean_row = {k: v for k, v in row.items() if not k.startswith("_")}
            normal_curve_rows.append(clean_row)
            normal_lookup[(spec.name, aum_m)] = clean_row
            if aum_m == 1.0:
                tier_overview_rows.append(
                    {
                        "tier": spec.name,
                        "model_pool": spec.model_pool,
                        "avg_cands_day": round(avg_cands, 0),
                        "min_adv20_m": round(spec.min_adv20_cny / 1e6, 0),
                        "max_mv_pct": int(spec.max_mv_pct * 100),
                        "max_w_pct": round(spec.max_stock_weight * 100.0, 1),
                        "kappa_bps": int(round(spec.turnover_penalty * 1e4)),
                        **pool_ic_map[spec.model_pool],
                        "cagr_1m_pct": clean_row["full_cagr_pct"],
                        "sharpe_1m": clean_row["full_sharpe"],
                        "mdd_1m_pct": clean_row["full_mdd_pct"],
                        "oos_cagr_1m_pct": clean_row["oos_cagr_pct"],
                        "oos_eq_cagr_1m_pct": clean_row["oos_eq_cagr_pct"],
                        "avg_holdings": clean_row["avg_holdings"],
                        "ann_turnover": clean_row["ann_turnover"],
                    }
                )
            if (spec.name, aum_m) in representative_pairs:
                saved_series[representative_pairs[(spec.name, aum_m)]] = (tot_r, tot_s, eq_s)
        if verbose:
            r1 = normal_lookup[(spec.name, 1.0)]
            r50 = normal_lookup[(spec.name, 50.0)]
            r100 = normal_lookup[(spec.name, 100.0)]
            r300 = normal_lookup[(spec.name, 300.0)]
            print(
                f"  [Tier] {spec.name:28s} | 1M={r1['full_cagr_pct']}% | 50M={r50['full_cagr_pct']}% "
                f"(slip={r50['realized_slip_bps']}bp) | 100M={r100['full_cagr_pct']}% "
                f"(slip={r100['realized_slip_bps']}bp) | 300M={r300['full_cagr_pct']}% "
                f"({time.time() - t_tier:.1f}s)",
                flush=True,
            )

    # Section 4: Harsh Crowded Stress Grid (base=12bps, Y=0.70, stress shield)
    harsh_aums = (5.0, 20.0, 50.0, 100.0, 300.0, 500.0)
    harsh_rows: list[dict[str, Any]] = []
    harsh_lookup: dict[tuple[str, float], dict[str, Any]] = {}
    for spec in CAPACITY_TIER_SPECS:
        for aum_m in harsh_aums:
            row, _, _, _ = _eval_sim(
                spec, aum_m, constant_aum=True, exec_timing="next_open",
                base_slip_bps=12.0, impact_y=0.70, stress_shield=True,
            )
            clean_row = {k: v for k, v in row.items() if not k.startswith("_")}
            harsh_rows.append(clean_row)
            harsh_lookup[(spec.name, aum_m)] = clean_row

    # Section 3: Automatic Best-Tier Capacity Roadmap per AUM (1M -> 500M CNY)
    roadmap_rows: list[dict[str, Any]] = []
    for aum_m in CONSTANT_AUM_GRID_M:
        cands_at_aum = [normal_lookup[(s.name, aum_m)] for s in CAPACITY_TIER_SPECS]
        # Prefer tiers with fill_rate >= 85% if any exist; pick best realistic full Sharpe / CAGR composite
        feasible = [r for r in cands_at_aum if float(r.get("fill_rate_pct") or 0.0) >= 85.0] or cands_at_aum
        best = max(
            feasible,
            key=lambda r: 0.60 * float(r.get("full_sharpe") or 0.0) + 0.02 * float(r.get("full_cagr_pct") or 0.0),
        )
        harsh_match = harsh_lookup.get((best["tier"], aum_m))
        if harsh_match is None:
            h_row, _, _, _ = _eval_sim(
                spec_map[best["tier"]], aum_m, constant_aum=True, exec_timing="next_open",
                base_slip_bps=12.0, impact_y=0.70, stress_shield=True,
            )
            harsh_match = {k: v for k, v in h_row.items() if not k.startswith("_")}
        roadmap_rows.append(
            {
                "aum_m_cny": aum_m,
                "best_tier": best["tier"],
                "normal_full_cagr_pct": best["full_cagr_pct"],
                "normal_full_sharpe": best["full_sharpe"],
                "normal_oos_cagr_pct": best["oos_cagr_pct"],
                "normal_oos_eq_cagr_pct": best["oos_eq_cagr_pct"],
                "normal_mdd_pct": best["full_mdd_pct"],
                "normal_slip_bps": best["realized_slip_bps"],
                "fill_rate_pct": best["fill_rate_pct"],
                "normal_ann_profit_m": best["est_ann_profit_m"],
                "harsh_full_cagr_pct": harsh_match["full_cagr_pct"],
                "harsh_oos_cagr_pct": harsh_match["oos_cagr_pct"],
                "harsh_slip_bps": harsh_match["realized_slip_bps"],
            }
        )

    # Section 5: Execution Timing Reality Check (next_open vs Intraday VWAP proxy)
    timing_checks: tuple[tuple[str, float], ...] = (
        ("prod_smallcap_20m_w8", 1.0),
        ("liq_aware_smallcap_w5_k160", 20.0),
        ("broad_50m_mv65_w4_k180", 50.0),
        ("broad_100m_allmv_w3_k220", 100.0),
        ("broad_200m_allmv_w25_k250", 300.0),
    )
    timing_rows: list[dict[str, Any]] = []
    for t_name, aum_m in timing_checks:
        sp = spec_map[t_name]
        r_open = normal_lookup[(t_name, aum_m)]
        r_vwap_raw, _, _, _ = _eval_sim(
            sp, aum_m, constant_aum=True, exec_timing="intraday_vwap", base_slip_bps=8.0, impact_y=0.40
        )
        timing_rows.append(
            {
                "tier": t_name,
                "aum_m_cny": aum_m,
                "open_full_cagr_pct": r_open["full_cagr_pct"],
                "open_oos_cagr_pct": r_open["oos_cagr_pct"],
                "open_sharpe": r_open["full_sharpe"],
                "vwap_full_cagr_pct": r_vwap_raw["full_cagr_pct"],
                "vwap_oos_cagr_pct": r_vwap_raw["oos_cagr_pct"],
                "vwap_sharpe": r_vwap_raw["full_sharpe"],
                "vwap_mdd_pct": r_vwap_raw["full_mdd_pct"],
                "vwap_oos_eq_cagr_pct": r_vwap_raw["oos_eq_cagr_pct"],
                "vwap_slip_bps": r_vwap_raw["realized_slip_bps"],
            }
        )

    # Section 6: 9-Year Compounding Account Trajectory (2018 -> 2026) under Almgren-Chriss Impact
    compounding_checks: tuple[tuple[str, float], ...] = (
        ("prod_smallcap_20m_w8", 1.0),
        ("prod_smallcap_20m_w8", 5.0),
        ("liq_aware_smallcap_w5_k160", 10.0),
        ("broad_50m_mv65_w4_k180", 20.0),
        ("broad_100m_allmv_w3_k220", 50.0),
        ("broad_200m_allmv_w25_k250", 100.0),
    )
    compounding_rows: list[dict[str, Any]] = []
    for t_name, start_m in compounding_checks:
        sp = spec_map[t_name]
        r_cmp, _, _, _ = _eval_sim(
            sp, start_m, constant_aum=False, exec_timing="next_open", base_slip_bps=8.0, impact_y=0.40
        )
        compounding_rows.append(
            {
                "tier": t_name,
                "start_aum_m": start_m,
                "end_aum_m": r_cmp["_ending_aum_m"],
                "full_cagr_pct": r_cmp["full_cagr_pct"],
                "full_sharpe": r_cmp["full_sharpe"],
                "full_mdd_pct": r_cmp["full_mdd_pct"],
                "oos_cagr_pct": r_cmp["oos_cagr_pct"],
                "oos_eq_cagr_pct": r_cmp["oos_eq_cagr_pct"],
                "early_slip_bps": r_cmp["_early_slip_bps"],
                "late_slip_bps": r_cmp["_late_slip_bps"],
                "fill_rate_pct": r_cmp["fill_rate_pct"],
            }
        )

    # Section 7 & 8: Crisis Windows & Calendar-Year Returns for Representative Pairings
    crisis_rows = compute_window_metrics(
        eval_dates, {lbl: vals[0] for lbl, vals in saved_series.items()}, windows=CRISIS_WINDOWS
    )
    yearly_shield = [
        {"tier_at_aum": lbl, **{int(k): float(v) for k, v in compute_yearly_returns(vals[1]).items()}}
        for lbl, vals in saved_series.items()
    ]
    yearly_cash = [
        {"tier_at_aum": lbl, **{int(k): float(v) for k, v in compute_yearly_returns(vals[2]).items()}}
        for lbl, vals in saved_series.items()
    ]

    elapsed = round(time.time() - t0, 1)
    if verbose:
        print(f"[CapacityLab] Round-12 completed in {elapsed:.1f}s.", flush=True)

    return {
        "meta": {
            "round": 12,
            "n_tiers": len(CAPACITY_TIER_SPECS),
            "aum_grid_m": list(CONSTANT_AUM_GRID_M),
            "seeds_per_family": eff_seeds,
            "normal_impact_model": "base=8bps + 0.40*vol20*sqrt(part), max_adv=5%",
            "harsh_impact_model": "base=12bps + 0.70*vol20*sqrt(part), max_adv=5%",
            "elapsed_sec": elapsed,
        },
        "tier_overview": tier_overview_rows,
        "best_tier_roadmap": roadmap_rows,
        "constant_aum_normal_curves": normal_curve_rows,
        "constant_aum_harsh_stress": harsh_rows,
        "execution_timing_open_vs_vwap": timing_rows,
        "compounding_trajectories": compounding_rows,
        "crisis_window_audit": crisis_rows,
        "yearly_returns_with_shield": yearly_shield,
        "yearly_returns_zero_cash": yearly_cash,
    }
