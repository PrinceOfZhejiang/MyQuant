"""Lifecycle Liquidity-Adaptive Equal-Weight Portfolio & Capacity Research Lab (Read-Only).

Designs and audits smooth, zero-overfit, equal-weight-anchored portfolio allocators
that automatically adapt portfolio breadth and per-stock liquidity caps to live account
capital (`V_t`) and causal 20-day stock turnover (`ADV20_{i,t}`) from 1M to 200M+ CNY:

1. Equal-Weight-Anchored Adaptive Allocator Family (3 clean mechanisms x 2 ADV tiers):
   - `adaptive_ew_adv25` / `adaptive_ew_adv35`:
     Pure equal weight (`1 / K_t`) whose target holding count `K_t in [20, 120]` evolves
     smoothly via 20-day EMA of `V_t / (theta_adv * P25(ADV20))` with at most +/-1 stock
     change per day, synchronized `sell_buffer_k = 6 * K_t`, and dynamic deadband `0.40 / K_t`.
   - `waterfill_adv25` / `waterfill_adv35`:
     Equal-weight base (`5.0%`) capped per stock at `theta_adv * ADV20_{i,t} / V_t` with
     10-day min-hold retention and buffered rank-ordered water-filling into next-ranked names.
     Degrades bit-for-bit to pure equal-weight Top-20 at small capital while eliminating ADV
     clipping at large capital.
   - `hybrid_smooth_adv25` / `hybrid_smooth_adv35`:
     Dual-smoothed flagship combining a gentle capital-scaled equal-weight base cap
     (`w_base_t = 1 / K_base_t` preventing weight polarization at 100M+ CNY) with strict
     per-stock `theta_adv * ADV20_{i,t} / V_t` water-filling.
2. Static Reference Baselines:
   - `static_topk_20`, `static_topk_40`, `static_topk_60`, plus 3-point reference from
     `prod_cov_baseline`.
3. Realistic A-Share Board Lot Rules & Closed-Loop Capital-Aware Simulator:
   - Main / ChiNext boards: 100-share buy/partial-sell lots.
   - STAR board (`688xxx` / `689xxx`, `board == "star"`): >= 200-share minimum buy order
     (1-share increments above 200), >= 200-share partial sell (full liquidation always allowed),
     plus pre-trade minimum-lot affordability guard inside the allocator.
   - Closed-loop daily feedback of live compounded total account NAV (including idle-cash
     macro ETF shield compounding) vs constant-AUM cross-sectional capacity testing.
   - Fixed slippage (8 / 15 bps) AND Almgren-Chriss square-root market impact model.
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
    compute_window_metrics,
)
from myquant.equities.config import SmallCapMLConfig
from myquant.equities.continuous_portfolio_research import (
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
)
from myquant.equities.models import build_training_targets
from myquant.equities.portfolio_optimizer import build_covariance_l1_weights
from myquant.equities.strategy import (
    compute_perf_summary,
    compute_yearly_returns,
)
from myquant.equities.universe import CausalUniverseMasks, build_causal_liquid_universe

AdaptiveMode = Literal["static_topk", "adaptive_ew", "waterfill", "hybrid_smooth"]
AumMode = Literal["compounding", "constant_aum"]

LIFECYCLE_INITIAL_CAPITALS: tuple[float, ...] = (
    1_000_000.0,
    5_000_000.0,
    10_000_000.0,
    30_000_000.0,
    100_000_000.0,
)
CONSTANT_AUM_GRID: tuple[float, ...] = (
    1_000_000.0,
    5_000_000.0,
    10_000_000.0,
    20_000_000.0,
    50_000_000.0,
    100_000_000.0,
    200_000_000.0,
)
COV_REFERENCE_AUMS: tuple[float, ...] = (
    1_000_000.0,
    20_000_000.0,
    100_000_000.0,
)
IMPACT_COEFF_DEFAULT: float = 0.25


@dataclass(frozen=True)
class AdaptiveAllocatorSpec:
    """Declarative specification for a static or liquidity-adaptive equal-weight allocator."""

    name: str
    family: str
    mode: AdaptiveMode
    min_k: int = 20
    max_k: int = 120
    adv_cap_pct: float = 0.025
    sell_buffer_mult: int = 6
    min_hold_days: int = 10
    max_ind_weight: float = 0.25
    min_pos_weight: float = 0.004
    ema_span: int = 20
    max_daily_k_step: int = 1
    rebalance_buffer_mult: float = 0.40
    hold_adv_hysteresis: float = 1.15
    enforce_star_200_lot: bool = True
    per_stock_adv_gate_pct: float | None = None
    hold_adv_gate_relax: float = 0.70
    entry_ramp_days: int = 1
    description: str = ""


@dataclass
class AdaptiveAllocatorState:
    """Mutable causal state propagated day-by-day inside closed-loop backtests or live trading."""

    held_age: dict[int, int]
    prev_target_w: np.ndarray
    smoothed_adv_p25: float = 0.0
    smoothed_adv_med: float = 0.0
    smoothed_k: float = 20.0
    smoothed_base_k: float = 20.0
    current_k: int = 20
    initialized: bool = False
    star_lot_skip_count: int = 0
    adv_gate_skip_count: int = 0

    @classmethod
    def create(cls, n_symbols: int, min_k: int = 20) -> AdaptiveAllocatorState:
        return cls(
            held_age={},
            prev_target_w=np.zeros(n_symbols, dtype=np.float64),
            smoothed_adv_p25=0.0,
            smoothed_adv_med=0.0,
            smoothed_k=float(min_k),
            smoothed_base_k=float(min_k),
            current_k=int(min_k),
            initialized=False,
            star_lot_skip_count=0,
            adv_gate_skip_count=0,
        )


def build_default_adaptive_specs() -> list[AdaptiveAllocatorSpec]:
    """Build the 9-variant comparison suite (3 static equal-weight + 6 smooth adaptive)."""
    return [
        AdaptiveAllocatorSpec(
            name="static_topk_20",
            family="static_ref",
            mode="static_topk",
            min_k=20,
            max_k=20,
            description="Static buffered equal-weight Top-20 (sell_buf=120, min_hold=10)",
        ),
        AdaptiveAllocatorSpec(
            name="static_topk_40",
            family="static_ref",
            mode="static_topk",
            min_k=40,
            max_k=40,
            description="Static buffered equal-weight Top-40 (sell_buf=240, min_hold=10)",
        ),
        AdaptiveAllocatorSpec(
            name="static_topk_60",
            family="static_ref",
            mode="static_topk",
            min_k=60,
            max_k=60,
            description="Static buffered equal-weight Top-60 (sell_buf=360, min_hold=10)",
        ),
        AdaptiveAllocatorSpec(
            name="adaptive_ew_adv25",
            family="adaptive_ew",
            mode="adaptive_ew",
            min_k=20,
            max_k=120,
            adv_cap_pct=0.025,
            description="Pure equal-weight smooth dynamic K_t driven by V_t / (2.5% * P25(ADV20))",
        ),
        AdaptiveAllocatorSpec(
            name="adaptive_ew_adv35",
            family="adaptive_ew",
            mode="adaptive_ew",
            min_k=20,
            max_k=120,
            adv_cap_pct=0.035,
            description="Pure equal-weight smooth dynamic K_t driven by V_t / (3.5% * P25(ADV20))",
        ),
        AdaptiveAllocatorSpec(
            name="waterfill_adv25",
            family="waterfill",
            mode="waterfill",
            min_k=20,
            max_k=120,
            adv_cap_pct=0.025,
            description="Equal-weight 5% base + per-stock 2.5% ADV20 cap smooth buffered water-filling",
        ),
        AdaptiveAllocatorSpec(
            name="waterfill_adv35",
            family="waterfill",
            mode="waterfill",
            min_k=20,
            max_k=120,
            adv_cap_pct=0.035,
            description="Equal-weight 5% base + per-stock 3.5% ADV20 cap smooth buffered water-filling",
        ),
        AdaptiveAllocatorSpec(
            name="hybrid_smooth_adv25",
            family="hybrid_smooth",
            mode="hybrid_smooth",
            min_k=20,
            max_k=120,
            adv_cap_pct=0.025,
            description="Dual-smoothed flagship: capital-scaled base cap + per-stock 2.5% ADV20 water-filling",
        ),
        AdaptiveAllocatorSpec(
            name="hybrid_smooth_adv35",
            family="hybrid_smooth",
            mode="hybrid_smooth",
            min_k=20,
            max_k=120,
            adv_cap_pct=0.035,
            description="Dual-smoothed growth: capital-scaled base cap + per-stock 3.5% ADV20 water-filling",
        ),
    ]


def _min_entry_shares_for_board(is_star: np.ndarray, enforce_star_200_lot: bool) -> np.ndarray:
    """Return minimum legal initial buy share count per stock (200 for STAR, 100 for Main/ChiNext)."""
    if not enforce_star_200_lot:
        return np.full(len(is_star), 100.0, dtype=np.float64)
    return np.where(is_star, 200.0, 100.0)


def step_adaptive_portfolio_weights(
    spec: AdaptiveAllocatorSpec,
    state: AdaptiveAllocatorState,
    score_row: np.ndarray,
    entry_row: np.ndarray,
    close_row: np.ndarray,
    adv20_row: np.ndarray,
    ind_codes: np.ndarray,
    is_star: np.ndarray,
    *,
    capital_cny: float,
    regime_scale: float,
) -> tuple[np.ndarray, float]:
    """Compute one day's strictly causal target weights and recommended execution deadband.

    Returns:
        `(target_weights, dynamic_rebalance_buffer)` where `target_weights` already incorporates
        `regime_scale` (bear / April / frozen liquidity).
    """
    n_s = len(score_row)
    for i in list(state.held_age.keys()):
        state.held_age[i] += 1

    valid = entry_row & np.isfinite(score_row)
    cands = np.flatnonzero(valid)
    min_needed = max(5, min(spec.min_k, 10))
    if len(cands) < min_needed:
        state.held_age = {}
        state.prev_target_w = np.zeros(n_s, dtype=np.float64)
        return state.prev_target_w.copy(), float(spec.rebalance_buffer_mult / max(spec.min_k, 1))

    order = cands[np.argsort(-score_row[cands])]
    rank_of = {int(idx): r + 1 for r, idx in enumerate(order)}

    # Update smooth causal liquidity references on the top candidate slice
    cap_safe = max(float(capital_cny), 100_000.0)
    top_ref_n = min(len(order), max(60, spec.min_k * 2))
    adv_top = adv20_row[order[:top_ref_n]]
    adv_top_valid = adv_top[np.isfinite(adv_top) & (adv_top > 0.0)]
    if len(adv_top_valid) > 0:
        adv_p25_now = float(np.percentile(adv_top_valid, 25))
        adv_med_now = float(np.median(adv_top_valid))
    else:
        adv_p25_now = 25_000_000.0
        adv_med_now = 40_000_000.0

    alpha_ema = 2.0 / float(max(spec.ema_span, 2) + 1)
    if state.smoothed_adv_p25 <= 0.0:
        state.smoothed_adv_p25 = adv_p25_now
        state.smoothed_adv_med = adv_med_now
    else:
        state.smoothed_adv_p25 = (1.0 - alpha_ema) * state.smoothed_adv_p25 + alpha_ema * adv_p25_now
        state.smoothed_adv_med = (1.0 - alpha_ema) * state.smoothed_adv_med + alpha_ema * adv_med_now

    min_shares = _min_entry_shares_for_board(is_star, spec.enforce_star_200_lot)
    safe_px = np.where(np.isfinite(close_row) & (close_row > 0.0), close_row, 10.0)
    min_lot_weight = (min_shares * safe_px) / cap_safe

    # --- Mode 1 & 2: Static Top-K or Pure Equal-Weight Dynamic K_t ---
    if spec.mode in ("static_topk", "adaptive_ew"):
        if spec.mode == "static_topk":
            target_k = int(spec.min_k)
        else:
            raw_k = cap_safe / max(spec.adv_cap_pct * state.smoothed_adv_p25, 1.0)
            raw_k_clipped = float(np.clip(raw_k, float(spec.min_k), float(spec.max_k)))
            if not state.initialized:
                state.smoothed_k = raw_k_clipped
                target_k = int(np.clip(round(raw_k_clipped), spec.min_k, spec.max_k))
                state.initialized = True
            else:
                state.smoothed_k = (1.0 - alpha_ema) * state.smoothed_k + alpha_ema * raw_k_clipped
                desired_k = int(np.clip(round(state.smoothed_k), spec.min_k, spec.max_k))
                step = max(1, int(spec.max_daily_k_step))
                if desired_k > state.current_k + step:
                    target_k = state.current_k + step
                elif desired_k < state.current_k - step:
                    target_k = state.current_k - step
                else:
                    target_k = desired_k
            state.current_k = target_k

        target_k = min(target_k, len(order))
        sell_buf_k = max(target_k, int(spec.sell_buffer_mult * target_k))
        max_per_ind = max(1, int(np.floor(target_k * spec.max_ind_weight + 1e-9)))
        est_slot_w = 1.0 / float(max(target_k, 1))
        slot_notional = cap_safe * est_slot_w

        # Optional per-stock individual liquidity gate: ADV20_i >= (V_t / K_t) / phi_stock
        use_adv_gate = spec.per_stock_adv_gate_pct is not None and float(spec.per_stock_adv_gate_pct) > 0.0
        entry_adv_floor = (slot_notional / float(spec.per_stock_adv_gate_pct)) if use_adv_gate else 0.0
        hold_adv_floor = entry_adv_floor * float(spec.hold_adv_gate_relax) if use_adv_gate else 0.0

        selected: list[int] = []
        ind_cnt: dict[int, int] = {}

        kept = [
            i
            for i, age in state.held_age.items()
            if i in rank_of
            and (rank_of[i] <= sell_buf_k or age < spec.min_hold_days)
            and (
                (not use_adv_gate)
                or (np.isfinite(adv20_row[i]) and float(adv20_row[i]) >= hold_adv_floor)
            )
        ]
        kept.sort(key=lambda i: rank_of[i])
        for i in kept:
            g = int(ind_codes[i])
            if ind_cnt.get(g, 0) < max_per_ind and len(selected) < target_k:
                selected.append(i)
                ind_cnt[g] = ind_cnt.get(g, 0) + 1

        sel_set = set(selected)
        for idx in order:
            if len(selected) >= target_k:
                break
            i = int(idx)
            if i in sel_set:
                continue
            # Per-stock individual liquidity gate (keeps pure equal weight while avoiding illiquid names)
            if use_adv_gate:
                adv_i = float(adv20_row[i]) if np.isfinite(adv20_row[i]) else 0.0
                if adv_i < entry_adv_floor:
                    state.adv_gate_skip_count += 1
                    continue
            # Pre-trade minimum legal lot affordability guard (including STAR 200-share rule)
            if min_lot_weight[i] > est_slot_w * 1.05:
                if bool(is_star[i]):
                    state.star_lot_skip_count += 1
                continue
            g = int(ind_codes[i])
            if ind_cnt.get(g, 0) >= max_per_ind:
                continue
            selected.append(i)
            sel_set.add(i)
            ind_cnt[g] = ind_cnt.get(g, 0) + 1

        # Fallback if strict lot/liquidity gate left portfolio under-filled below min_k
        if len(selected) < target_k:
            min_fill = target_k if not use_adv_gate else min(target_k, max(spec.min_k, int(round(0.75 * target_k))))
            if len(selected) < min_fill:
                for idx in order:
                    if len(selected) >= min_fill:
                        break
                    i = int(idx)
                    if i in sel_set:
                        continue
                    g = int(ind_codes[i])
                    if ind_cnt.get(g, 0) >= max_per_ind:
                        continue
                    selected.append(i)
                    sel_set.add(i)
                    ind_cnt[g] = ind_cnt.get(g, 0) + 1

        state.held_age = {i: state.held_age.get(i, 0) for i in selected}
        w_unscaled = np.zeros(n_s, dtype=np.float64)
        if selected:
            w_unscaled[selected] = 1.0 / float(len(selected))
        state.prev_target_w = w_unscaled
        dyn_buf = float(spec.rebalance_buffer_mult / float(max(len(selected), spec.min_k)))
        return w_unscaled * float(regime_scale), dyn_buf

    # --- Mode 3 & 4: Per-Stock ADV-Capped Smooth Buffered Water-Filling & Dual-Smoothed Hybrid ---
    if spec.mode == "waterfill":
        w_base = 1.0 / float(spec.min_k)
        base_k = float(spec.min_k)
    else:
        # Hybrid dual-smoothing: gently lower base weight cap as capital scales vs median candidate ADV
        raw_base_k = cap_safe / max(1.5 * spec.adv_cap_pct * state.smoothed_adv_med, 1.0)
        raw_base_k = float(np.clip(raw_base_k, float(spec.min_k), 80.0))
        if not state.initialized:
            state.smoothed_base_k = raw_base_k
        else:
            state.smoothed_base_k = (1.0 - alpha_ema) * state.smoothed_base_k + alpha_ema * raw_base_k
        base_k = float(np.clip(state.smoothed_base_k, float(spec.min_k), 80.0))
        w_base = 1.0 / base_k

    # Compute strictly causal per-stock physical liquidity cap: theta_adv * ADV20 / V_t
    adv_safe = np.where(np.isfinite(adv20_row) & (adv20_row > 0.0), adv20_row, state.smoothed_adv_p25)
    cap_entry_all = np.minimum(w_base, (spec.adv_cap_pct * adv_safe) / cap_safe)
    cap_hold_all = np.minimum(w_base, (spec.adv_cap_pct * spec.hold_adv_hysteresis * adv_safe) / cap_safe)

    # Estimate effective target breadth to scale the sell buffer smoothly
    top_caps = cap_entry_all[order[: min(len(order), 60)]]
    mean_top_cap = float(np.mean(top_caps)) if len(top_caps) > 0 else w_base
    est_n_raw = float(np.clip(1.0 / max(mean_top_cap, 1.0 / float(spec.max_k)), float(spec.min_k), float(spec.max_k)))
    if not state.initialized:
        state.smoothed_k = est_n_raw
        state.initialized = True
    else:
        state.smoothed_k = (1.0 - alpha_ema) * state.smoothed_k + alpha_ema * est_n_raw
    est_k = int(np.clip(round(state.smoothed_k), spec.min_k, spec.max_k))
    sell_buf_k = max(est_k, int(spec.sell_buffer_mult * est_k))
    eff_min_pos_w = max(0.001, min(float(spec.min_pos_weight), 0.25 * mean_top_cap))

    w_unscaled = np.zeros(n_s, dtype=np.float64)
    ind_w: dict[int, float] = {}
    rem_budget = 1.0
    selected_wf: list[int] = []
    sel_set_wf: set[int] = set()

    # Pass 1: Retain existing holdings inside sell buffer or within min_hold_days
    kept_wf = [
        i
        for i, age in state.held_age.items()
        if i in rank_of and (rank_of[i] <= sell_buf_k or age < spec.min_hold_days)
    ]
    kept_wf.sort(key=lambda i: rank_of[i])
    for i in kept_wf:
        if rem_budget <= 1e-6 or len(selected_wf) >= spec.max_k:
            break
        g = int(ind_codes[i])
        ind_rem = max(0.0, spec.max_ind_weight - ind_w.get(g, 0.0))
        if ind_rem <= 1e-6:
            continue
        prev_wi = float(state.prev_target_w[i])
        u_i = float(cap_hold_all[i])
        # Keep existing weight smoothly inside [cap_entry, cap_hold] hysteresis band to prevent micro-churn
        u_entry_i = float(cap_entry_all[i])
        desired_i = prev_wi if (u_entry_i <= prev_wi <= u_i) else u_entry_i
        alloc = min(desired_i, ind_rem, rem_budget)
        if alloc < eff_min_pos_w:
            continue
        w_unscaled[i] = alloc
        ind_w[g] = ind_w.get(g, 0.0) + alloc
        rem_budget -= alloc
        selected_wf.append(i)
        sel_set_wf.add(i)

    # Pass 2: Water-fill remaining budget along ranked candidates
    for idx in order:
        if rem_budget <= 1e-6 or len(selected_wf) >= spec.max_k:
            break
        i = int(idx)
        if i in sel_set_wf:
            continue
        g = int(ind_codes[i])
        ind_rem = max(0.0, spec.max_ind_weight - ind_w.get(g, 0.0))
        if ind_rem <= 1e-6:
            continue
        alloc = min(float(cap_entry_all[i]), ind_rem, rem_budget)
        if alloc < eff_min_pos_w:
            continue
        if alloc < min_lot_weight[i] * 0.98:
            if bool(is_star[i]):
                state.star_lot_skip_count += 1
            continue
        w_unscaled[i] = alloc
        ind_w[g] = ind_w.get(g, 0.0) + alloc
        rem_budget -= alloc
        selected_wf.append(i)
        sel_set_wf.add(i)

    # Tiny residual (< min_pos_weight) normalization across headroom-eligible selected names
    if 1e-6 < rem_budget <= 0.05 and selected_wf:
        for i in selected_wf:
            if rem_budget <= 1e-6:
                break
            g = int(ind_codes[i])
            ind_rem = max(0.0, spec.max_ind_weight - ind_w.get(g, 0.0))
            headroom = max(0.0, float(cap_hold_all[i]) - float(w_unscaled[i]))
            add_w = min(headroom, ind_rem, rem_budget)
            if add_w > 1e-8:
                w_unscaled[i] += add_w
                ind_w[g] = ind_w.get(g, 0.0) + add_w
                rem_budget -= add_w

    state.held_age = {i: state.held_age.get(i, 0) for i in selected_wf}
    state.prev_target_w = w_unscaled
    state.current_k = len(selected_wf) if selected_wf else int(spec.min_k)
    dyn_buf = float(spec.rebalance_buffer_mult / float(max(len(selected_wf), int(round(base_k)), spec.min_k)))
    return w_unscaled * float(regime_scale), dyn_buf


def apply_a_share_board_execution_constraints(
    prev_units: np.ndarray,
    raw_target_units: np.ndarray,
    exec_px: np.ndarray,
    capital_ref: float,
    traded_t: np.ndarray,
    limit_up_t: np.ndarray,
    limit_down_t: np.ndarray,
    amount_t: np.ndarray,
    is_star: np.ndarray,
    *,
    rebalance_buffer: float,
    max_adv_pct: float = 0.05,
    enforce_star_200_lot: bool = True,
) -> tuple[np.ndarray, int, int]:
    """Apply realistic A-share execution constraints including STAR 200-share minimum lot rules.

    Board rules:
    - Main / ChiNext: buys and partial sells rounded down to multiples of 100 shares.
    - STAR (`688xxx`/`689xxx`): buys must be >= 200 shares (1-share increments above 200);
      partial sells must be >= 200 shares (full exit to 0 shares is always permitted).
    """
    target = raw_target_units.copy()

    # 1. Dynamic no-trade rebalance buffer
    if rebalance_buffer > 0.0 and capital_ref > 0.0:
        curr_exp = (prev_units * exec_px) / capital_ref
        tgt_exp = (target * exec_px) / capital_ref
        keep = (prev_units > 0.0) & (target > 0.0) & (np.abs(tgt_exp - curr_exp) < rebalance_buffer)
        target = np.where(keep, prev_units, target)

    # 2. Board-aware legal lot rounding
    if enforce_star_200_lot:
        is_buy = (target > prev_units) & (target > 0.0)
        is_partial_sell = (target < prev_units) & (target > 0.0)

        # Main & ChiNext: 100-share lot steps
        non_star = ~is_star
        buy_ns = is_buy & non_star
        if np.any(buy_ns):
            target = np.where(buy_ns, prev_units + np.floor((target - prev_units) / 100.0) * 100.0, target)
        psell_ns = is_partial_sell & non_star
        if np.any(psell_ns):
            target = np.where(psell_ns, prev_units - np.floor((prev_units - target) / 100.0) * 100.0, target)

        # STAR board: minimum 200 shares per buy or partial-sell order; 1-share increments above 200
        buy_st = is_buy & is_star
        if np.any(buy_st):
            buy_delta = np.floor(target - prev_units)
            legal_buy = np.where(buy_delta >= 200.0, buy_delta, 0.0)
            target = np.where(buy_st, prev_units + legal_buy, target)
        psell_st = is_partial_sell & is_star
        if np.any(psell_st):
            sell_delta = np.floor(prev_units - target)
            legal_sell = np.where(sell_delta >= 200.0, sell_delta, 0.0)
            target = np.where(psell_st, prev_units - legal_sell, target)
    else:
        is_buy = (target > prev_units) & (target > 0.0)
        is_partial_sell = (target < prev_units) & (target > 0.0)
        if np.any(is_buy):
            target = np.where(is_buy, prev_units + np.floor((target - prev_units) / 100.0) * 100.0, target)
        if np.any(is_partial_sell):
            target = np.where(is_partial_sell, prev_units - np.floor((prev_units - target) / 100.0) * 100.0, target)

    # 3. ADV capacity cap (5% daily turnover) + track exact clipping count
    desired_delta_notional = np.abs(target - prev_units) * exec_px
    sig_mask = (desired_delta_notional > 1000.0) & np.isfinite(amount_t) & (amount_t > 0.0)
    n_sig_orders = int(np.sum(sig_mask))

    max_notional = max_adv_pct * np.where(np.isfinite(amount_t) & (amount_t > 0.0), amount_t, 0.0)
    n_clipped = int(np.sum(sig_mask & (desired_delta_notional > max_notional + 1e-6)))

    valid_px = exec_px > 0.0
    max_delta_raw = np.where(valid_px, max_notional / np.where(valid_px, exec_px, 1.0), 0.0)
    if enforce_star_200_lot:
        max_delta_ns = np.floor(max_delta_raw / 100.0) * 100.0
        max_delta_st = np.where(max_delta_raw >= 200.0, np.floor(max_delta_raw), 0.0)
        max_delta = np.where(is_star, max_delta_st, max_delta_ns)
    else:
        max_delta = np.floor(max_delta_raw / 100.0) * 100.0

    # Allow full liquidation of remaining STAR odd lot (< 200 shares) if notional fits ADV cap
    delta = target - prev_units
    clipped_delta = np.clip(delta, -max_delta, max_delta)
    if enforce_star_200_lot:
        full_exit_odd_star = (
            is_star & (target == 0.0) & (prev_units > 0.0) & (prev_units < 200.0) & (prev_units <= max_delta_raw)
        )
        clipped_delta = np.where(full_exit_odd_star, -prev_units, clipped_delta)
    target = prev_units + clipped_delta

    # 4. Price limits & trading halts
    blocked_buy = limit_up_t & (target > prev_units)
    blocked_sell = limit_down_t & (target < prev_units)
    target = np.where(blocked_buy | blocked_sell, prev_units, target)
    target = np.where(traded_t, target, prev_units)

    # 5. Cash-only leverage cap (<= 1.0x)
    if capital_ref > 0.0:
        total_notional = float(np.sum(np.abs(target * exec_px)))
        if total_notional > capital_ref:
            buy_delta = np.maximum(target - prev_units, 0.0)
            buy_notional = float(np.sum(buy_delta * exec_px))
            base_notional = total_notional - buy_notional
            avail_buy = max(capital_ref - base_notional, 0.0)
            if buy_notional > 0.0:
                scale = avail_buy / buy_notional
                scaled_raw = buy_delta * scale
                if enforce_star_200_lot:
                    scaled_ns = np.floor(scaled_raw / 100.0) * 100.0
                    scaled_st = np.where(scaled_raw >= 200.0, np.floor(scaled_raw), 0.0)
                    scaled_buy = np.where(is_star, scaled_st, scaled_ns)
                else:
                    scaled_buy = np.floor(scaled_raw / 100.0) * 100.0
                target = np.where(buy_delta > 0.0, prev_units + scaled_buy, target)

    return target, n_sig_orders, n_clipped


def build_asymmetric_entry_ramp_scale(
    regime_scale: np.ndarray,
    *,
    entry_ramp_days: int = 1,
) -> np.ndarray:
    """Apply smooth multi-day entry ramp while preserving instant 1-day risk-off exits.

    When `entry_ramp_days == 1`, returns `regime_scale` unchanged.
    When `entry_ramp_days >= 2`:
    - Any downward risk cut (`tgt < prev`) executes immediately in 1 day (fast crash exit).
    - Any upward entry (`tgt > prev`) scales up smoothly by `1 / entry_ramp_days` per day
      (e.g., 2d: `0 -> 0.50 -> 1.00`, 3d: `0 -> 0.333 -> 0.667 -> 1.00`).
    """
    raw = np.asarray(regime_scale, dtype=np.float64)
    days = max(1, int(entry_ramp_days))
    if days <= 1 or len(raw) == 0:
        return raw.copy()

    step = 1.0 / float(days)
    out = np.zeros_like(raw, dtype=np.float64)
    curr = 0.0
    for t in range(len(raw)):
        tgt = float(np.clip(raw[t], 0.0, 1.0))
        if tgt < curr - 1e-9:
            curr = tgt
        elif tgt > curr + 1e-9:
            curr = min(tgt, curr + step)
            if tgt - curr < 1e-4:
                curr = tgt
        else:
            curr = tgt
        out[t] = curr
    return out


def simulate_closed_loop_adaptive_portfolio(
    *,
    dates_eval: pd.DatetimeIndex,
    open_eval: np.ndarray,
    close_eval: np.ndarray,
    traded_eval: np.ndarray,
    amount_eval: np.ndarray,
    vol20_eval: np.ndarray,
    limit_up_open_eval: np.ndarray,
    limit_down_open_eval: np.ndarray,
    score_eval: np.ndarray,
    entry_eval: np.ndarray,
    adv20_eval: np.ndarray,
    regime_scale_eval: np.ndarray,
    sh_ret_eval: np.ndarray,
    ind_codes: np.ndarray,
    is_star: np.ndarray,
    cfg: SmallCapMLConfig,
    spec: AdaptiveAllocatorSpec | None = None,
    precomputed_weights_eval: np.ndarray | None = None,
    precomputed_rebalance_buffer: float | None = None,
    initial_capital: float = 1_000_000.0,
    aum_mode: AumMode = "compounding",
    base_slippage_bps: float = 8.0,
    impact_coeff: float = 0.0,
    enforce_star_200_lot: bool = True,
) -> dict[str, Any]:
    """Closed-loop daily next-open A-share simulator with board lot rules & square-root impact.

    In `compounding` mode, each day's adaptive allocator receives the true compounded total
    account NAV (including idle-cash macro ETF shield compounding), capturing realistic
    multi-year capital growth from 1M to 40M+ or 100M to 1B+ CNY.
    In `constant_aum` mode, daily execution and allocation stay pinned to `initial_capital`
    so cross-sectional capacity curves are not confounded by historical compounding.
    """
    n_t, n_s = close_eval.shape
    eff_regime_eval = (
        build_asymmetric_entry_ramp_scale(regime_scale_eval, entry_ramp_days=spec.entry_ramp_days)
        if (spec is not None and spec.entry_ramp_days > 1)
        else np.asarray(regime_scale_eval, dtype=np.float64)
    )
    eq_ret = np.zeros(n_t, dtype=np.float64)
    tot_ret = np.zeros(n_t, dtype=np.float64)
    turnover_arr = np.zeros(n_t, dtype=np.float64)
    fill_ratios: list[float] = []
    target_holdings_active: list[int] = []
    real_holdings_active: list[int] = []
    eff_n_active: list[float] = []
    top10_w_active: list[float] = []
    ind_cnt_active: list[int] = []
    nav_track = np.full(n_t, float(initial_capital), dtype=np.float64)
    target_k_series = np.full(n_t, np.nan, dtype=np.float64)

    prev_units = np.zeros(n_s, dtype=np.float64)
    prev_close = np.zeros(n_s, dtype=np.float64)
    prev_eq_capital = float(initial_capital)
    total_nav = float(initial_capital)
    prev_sh_w = 1.0  # matches overlay_idle_cash_with_etf initial idle cash weight

    one_way_fixed = (float(cfg.commission_bps) + float(base_slippage_bps)) * 1e-4
    stamp_rate = float(cfg.stamp_duty_bps) * 1e-4
    sh_cost_rate = float(cfg.effective_shield_cost_bps) * 1e-4

    state = AdaptiveAllocatorState.create(n_s, min_k=spec.min_k if spec is not None else 20)
    pending_w = np.zeros(n_s, dtype=np.float64)
    pending_buf = float(cfg.rebalance_buffer if precomputed_rebalance_buffer is None else precomputed_rebalance_buffer)
    prev_pending_lev = 0.0

    total_sig_orders = 0
    total_clipped_orders = 0
    total_executed_orders = 0
    total_traded_notional = 0.0
    total_slip_cost_notional = 0.0
    p95_adv_samples: list[float] = []

    for t in range(n_t):
        close_t = close_eval[t]
        open_t = open_eval[t]
        traded_t = traded_eval[t]
        safe_close_t = np.where(np.isfinite(close_t) & (close_t > 0.0), close_t, prev_close if t > 0 else 0.0)
        fallback_open = prev_close if t > 0 else safe_close_t
        fallback_open = np.where(fallback_open > 0.0, fallback_open, safe_close_t)
        safe_open_t = np.where(traded_t & np.isfinite(open_t) & (open_t > 0.0), open_t, fallback_open)

        if t == 0:
            new_units = np.zeros(n_s, dtype=np.float64)
            net_eq_cap = prev_eq_capital
            open_lev_t = 0.0
            traded_notional = 0.0
            eq_ret_t = 0.0
        else:
            overnight_pnl = float(np.dot(prev_units, safe_open_t - prev_close))
            cap_at_open = prev_eq_capital + overnight_pnl
            if cap_at_open > 0.0:
                valid_px = safe_open_t > 0.0
                raw_tgt_units = np.where(
                    valid_px,
                    (pending_w * cap_at_open) / np.where(valid_px, safe_open_t, 1.0),
                    0.0,
                )
                new_units, n_sig, n_clip = apply_a_share_board_execution_constraints(
                    prev_units,
                    raw_tgt_units,
                    safe_open_t,
                    cap_at_open,
                    traded_t,
                    limit_up_open_eval[t],
                    limit_down_open_eval[t],
                    amount_eval[t],
                    is_star,
                    rebalance_buffer=pending_buf,
                    max_adv_pct=cfg.max_adv_pct,
                    enforce_star_200_lot=enforce_star_200_lot,
                )
                total_sig_orders += n_sig
                total_clipped_orders += n_clip
            else:
                new_units = np.zeros(n_s, dtype=np.float64)

            delta_units = new_units - prev_units
            nz_mask = np.abs(delta_units) > 1e-6
            total_executed_orders += int(np.sum(nz_mask))

            abs_delta_notional = np.abs(delta_units) * safe_open_t
            buy_notional = float(np.sum(np.maximum(delta_units, 0.0) * safe_open_t))
            sell_notional = float(np.sum(np.maximum(-delta_units, 0.0) * safe_open_t))
            traded_notional = buy_notional + sell_notional

            # Fixed commission + fixed base slippage + optional Almgren-Chriss square-root impact
            impact_cost = 0.0
            if impact_coeff > 0.0 and np.any(nz_mask):
                nz_idx = np.flatnonzero(nz_mask)
                tr_n = abs_delta_notional[nz_idx]
                amt_n = np.where(
                    np.isfinite(amount_eval[t, nz_idx]) & (amount_eval[t, nz_idx] > 0.0),
                    amount_eval[t, nz_idx],
                    20_000_000.0,
                )
                vol_n = np.where(
                    np.isfinite(vol20_eval[t, nz_idx]) & (vol20_eval[t, nz_idx] > 0.0),
                    np.clip(vol20_eval[t, nz_idx], 0.01, 0.09),
                    0.03,
                )
                part = np.clip(tr_n / amt_n, 0.0, 0.20)
                impact_bps_vec = float(impact_coeff) * vol_n * np.sqrt(part)
                impact_cost = float(np.sum(tr_n * impact_bps_vec))
                if len(p95_adv_samples) < 50_000:
                    p95_adv_samples.extend((part * 100.0).tolist())
            elif np.any(nz_mask) and len(p95_adv_samples) < 50_000:
                nz_idx = np.flatnonzero(nz_mask)
                tr_n = abs_delta_notional[nz_idx]
                amt_n = amount_eval[t, nz_idx]
                ok_a = np.isfinite(amt_n) & (amt_n > 0.0) & (tr_n > 1000.0)
                if np.any(ok_a):
                    p95_adv_samples.extend((tr_n[ok_a] / amt_n[ok_a] * 100.0).tolist())

            fixed_slip_cost = traded_notional * (float(base_slippage_bps) * 1e-4)
            total_traded_notional += traded_notional
            total_slip_cost_notional += fixed_slip_cost + impact_cost

            cost = traded_notional * one_way_fixed + sell_notional * stamp_rate + impact_cost
            intraday_pnl = float(np.dot(new_units, safe_close_t - safe_open_t))
            gross_pnl = overnight_pnl + intraday_pnl
            net_eq_cap = max(prev_eq_capital + gross_pnl - cost, 0.0)
            eq_ret_t = ((net_eq_cap - prev_eq_capital) / prev_eq_capital) if prev_eq_capital > 0.0 else 0.0

            open_notional = float(np.sum(np.abs(new_units * safe_open_t)))
            open_lev_t = (open_notional / cap_at_open) if cap_at_open > 0.0 else 0.0

            # Track realized fill ratio & holdings on active days
            tgt_lev_prev = float(np.sum(pending_w))
            if tgt_lev_prev > 0.05 and net_eq_cap > 0.0:
                pos_notional = new_units * safe_close_t
                real_lev_t = float(np.sum(pos_notional)) / net_eq_cap
                fill_ratios.append(float(np.clip(real_lev_t / max(tgt_lev_prev, 1e-6), 0.0, 1.2)))
                real_w = pos_notional / max(net_eq_cap, 1.0)
                nz_r = np.flatnonzero(real_w > 1e-4)
                real_holdings_active.append(len(nz_r))
                if len(nz_r) > 0:
                    wp = real_w[nz_r]
                    wsum = float(np.sum(wp))
                    s2 = float(np.sum(wp * wp))
                    if s2 > 1e-12:
                        eff_n_active.append((wsum * wsum) / s2)
                    if wsum > 1e-8:
                        top10_w_active.append(float(np.sum(np.sort(wp)[-10:])) / wsum * 100.0)
                    ind_cnt_active.append(int(len(np.unique(ind_codes[nz_r]))))

        # Idle-cash macro ETF shield overlay (exact match to overlay_idle_cash_with_etf aligned_at_open=True)
        sh_w_t = float(np.clip(1.0 - open_lev_t, 0.0, 1.0))
        sh_turn_cost = abs(sh_w_t - prev_sh_w) * sh_cost_rate
        tot_ret_t = eq_ret_t + sh_w_t * float(sh_ret_eval[t]) - sh_turn_cost
        prev_sh_w = sh_w_t

        eq_ret[t] = eq_ret_t
        tot_ret[t] = tot_ret_t
        turnover_arr[t] = (traded_notional / prev_eq_capital) if prev_eq_capital > 0.0 else 0.0
        total_nav = max(total_nav * (1.0 + tot_ret_t), 0.0)
        nav_track[t] = total_nav

        # Update equity capital pool for next trading day
        if aum_mode == "compounding":
            # Re-sync equity execution pool to true total compounded account NAV (incl. ETF shield)
            # while preserving actual share holdings carried overnight when equity is invested.
            if float(np.sum(new_units)) <= 1e-6:
                prev_eq_capital = total_nav
            else:
                # Idle cash earned ETF shield return; add net shield PnL directly into available cash
                shield_cash_pnl = prev_eq_capital * (sh_w_t * float(sh_ret_eval[t]) - sh_turn_cost)
                prev_eq_capital = max(net_eq_cap + shield_cash_pnl, 0.0)
            live_aum_for_signal = prev_eq_capital
            prev_units = new_units
        else:
            # Constant-AUM mode: rescale shares daily back to fixed initial_capital so capacity
            # measurement is strictly stationary across 2018-2026.
            scale_back = (float(initial_capital) / net_eq_cap) if net_eq_cap > 0.0 else 0.0
            prev_units = new_units * scale_back
            prev_eq_capital = float(initial_capital)
            live_aum_for_signal = float(initial_capital)

        prev_close = safe_close_t

        # Generate signal at close of day t for next-open execution on day t+1
        if precomputed_weights_eval is not None:
            pending_w = precomputed_weights_eval[t]
            pending_buf = float(
                cfg.rebalance_buffer if precomputed_rebalance_buffer is None else precomputed_rebalance_buffer
            )
            cur_pending_lev = float(np.sum(pending_w))
            if cur_pending_lev > 0.05:
                k_now = int(np.sum(pending_w > 1e-4))
                target_holdings_active.append(k_now)
                target_k_series[t] = float(k_now)
            prev_pending_lev = cur_pending_lev
        else:
            assert spec is not None
            pending_w, dyn_buf = step_adaptive_portfolio_weights(
                spec,
                state,
                score_eval[t],
                entry_eval[t],
                safe_close_t,
                adv20_eval[t],
                ind_codes,
                is_star,
                capital_cny=live_aum_for_signal,
                regime_scale=float(eff_regime_eval[t]),
            )
            cur_pending_lev = float(np.sum(pending_w))
            # Release deadband on multi-day ramp transition days so staged buys are not blocked
            pending_buf = 0.0 if abs(cur_pending_lev - prev_pending_lev) > 0.05 else dyn_buf
            if cur_pending_lev > 0.05:
                k_now = int(np.sum(pending_w > 1e-4))
                target_holdings_active.append(k_now)
                target_k_series[t] = float(k_now)
            prev_pending_lev = cur_pending_lev

    # Smoothness & lifecycle trajectory statistics
    th_arr = np.asarray(target_holdings_active, dtype=np.float64)
    if len(th_arr) >= 6:
        n_q = max(1, len(th_arr) // 5)
        start_hold = float(np.mean(th_arr[:n_q]))
        mid_hold = float(np.mean(th_arr[len(th_arr) // 2 - n_q // 2 : len(th_arr) // 2 + n_q // 2 + 1]))
        end_hold = float(np.mean(th_arr[-n_q:]))
        daily_k_diff = float(np.mean(np.abs(np.diff(th_arr))))
    elif len(th_arr) > 0:
        start_hold = mid_hold = end_hold = float(np.mean(th_arr))
        daily_k_diff = 0.0
    else:
        start_hold = mid_hold = end_hold = daily_k_diff = 0.0

    ann_to = float(np.mean(turnover_arr) * float(cfg.trading_days_per_year))
    orders_wk = float((total_executed_orders / max(n_t, 1)) * 5.0)
    adv_clip_rate = (100.0 * float(total_clipped_orders) / float(total_sig_orders)) if total_sig_orders > 0 else 0.0
    eff_slip_bps = (
        (total_slip_cost_notional / total_traded_notional) * 1e4 if total_traded_notional > 1e-6 else base_slippage_bps
    )
    p95_adv = float(np.percentile(p95_adv_samples, 95)) if p95_adv_samples else 0.0

    return {
        "tot_ret": pd.Series(tot_ret, index=dates_eval),
        "eq_ret": pd.Series(eq_ret, index=dates_eval),
        "target_k_series": pd.Series(target_k_series, index=dates_eval),
        "nav_series": pd.Series(nav_track, index=dates_eval),
        "final_nav_m": round(float(nav_track[-1]) / 1_000_000.0, 2) if n_t > 0 else 0.0,
        "ann_to": round(ann_to, 2),
        "orders_wk": round(orders_wk, 1),
        "avg_tgt_hold": round(float(np.mean(th_arr)), 1) if len(th_arr) > 0 else 0.0,
        "max_tgt_hold": int(np.max(th_arr)) if len(th_arr) > 0 else 0,
        "avg_real_hold": round(float(np.mean(real_holdings_active)), 1) if real_holdings_active else 0.0,
        "start_hold": round(start_hold, 1),
        "mid_hold": round(mid_hold, 1),
        "end_hold": round(end_hold, 1),
        "daily_k_churn": round(daily_k_diff, 3),
        "eff_n": round(float(np.mean(eff_n_active)), 1) if eff_n_active else 0.0,
        "top10_w_pct": round(float(np.mean(top10_w_active)), 1) if top10_w_active else 0.0,
        "avg_ind_cnt": round(float(np.mean(ind_cnt_active)), 1) if ind_cnt_active else 0.0,
        "fill_ratio_pct": round(float(np.mean(fill_ratios) * 100.0), 1) if fill_ratios else 0.0,
        "adv_clip_pct": round(adv_clip_rate, 2),
        "eff_slip_bps": round(eff_slip_bps, 1),
        "p95_adv_pct": round(p95_adv, 2),
        "star_lot_skips": int(state.star_lot_skip_count),
        "adv_gate_skips": int(state.adv_gate_skip_count),
    }


def run_adaptive_capacity_research_lab(
    cfg: SmallCapMLConfig,
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run read-only lifecycle liquidity-adaptive equal-weight & capacity research lab."""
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
    board_arr = np.asarray(panel_data["board"], dtype=str)
    is_star = board_arr == "star"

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
            f"[AdaptiveLab] Loading causal universe & 85 features ({all_dates[0].date()}..{all_dates[-1].date()}, "
            f"STAR names={int(np.sum(is_star))})...",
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
    amount = np.where(traded & np.isfinite(panel_data["amount"]), panel_data["amount"].astype(np.float64), np.nan)
    adv_20d = rolling_mean(amount, 20, min_p=5)

    _, train_tgts = build_training_targets(
        open_p, ret, traded, univ.limit_up_open, univ.smallcap_pool, ind_codes, n_ind, cfg
    )

    is_full_history = len(all_dates) >= 600
    min_tr_end = 160 if is_full_history else 100
    min_obs = 60 if is_full_history else 20
    min_grps = 12 if is_full_history else 5

    if verbose:
        print(
            f"[AdaptiveLab] Single-pass training {cfg.n_seeds}-seed right-tail ExtraTrees ensemble...",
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

    # Production regime state machine & macro ETF shield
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
    regime_scale = np.ones(len(all_dates), dtype=np.float64)
    regime_scale = np.where(frozen_liq, float(cfg.liquidity_frozen_scale), regime_scale)
    regime_scale = np.where(is_april, float(cfg.april_scale), regime_scale)
    regime_scale = np.where(effective_bear, 0.0, regime_scale)

    sh_ret_all, _, _ = build_macro_shield(all_dates, cfg)
    sh_ret_eval = sh_ret_all[eval_mask]

    # Slice evaluation matrices once for fast closed-loop simulation
    open_eval = np.ascontiguousarray(open_p[eval_mask], dtype=np.float64)
    close_eval = np.ascontiguousarray(close_p[eval_mask], dtype=np.float64)
    traded_eval = np.ascontiguousarray(traded[eval_mask], dtype=bool)
    amount_eval = np.ascontiguousarray(panel_data["amount"][eval_mask], dtype=np.float64)
    vol20_eval = np.ascontiguousarray(univ.vol_20[eval_mask], dtype=np.float64)
    luo_eval = np.ascontiguousarray(univ.limit_up_open[eval_mask], dtype=bool)
    ldo_eval = np.ascontiguousarray(univ.limit_down_open[eval_mask], dtype=bool)
    score_eval = np.ascontiguousarray(sc_smooth[eval_mask], dtype=np.float64)
    entry_eval = np.ascontiguousarray(univ.tradable_universe[eval_mask], dtype=bool)
    adv20_eval = np.ascontiguousarray(adv_20d[eval_mask], dtype=np.float64)
    regime_eval = np.ascontiguousarray(regime_scale[eval_mask], dtype=np.float64)

    # One-time reference weights for old production cov_l1_convex baseline
    hold_mask = univ.base_liquid & (univ.mv_rank <= cfg.hold_mv_pct)
    if cfg.exclude_yjyg_landmine:
        hold_mask = hold_mask & (~univ.yjyg_landmine)
    if verbose:
        print("[AdaptiveLab] Computing single-pass reference weights for prod_cov_baseline...", flush=True)
    w_cov_ref_eval = build_covariance_l1_weights(
        sc_smooth,
        ret,
        traded,
        univ.tradable_universe,
        hold_mask,
        sw_l1,
        risk_budget=regime_scale,
        max_stock_weight=cfg.max_stock_weight,
        max_ind_weight=cfg.max_ind_weight,
        risk_aversion=cfg.cov_risk_aversion,
        turnover_penalty=cfg.cov_turnover_penalty,
        vol_damping_beta=cfg.cov_vol_damping_beta,
        cov_window=cfg.cov_window,
        cov_shrinkage=cfg.cov_shrinkage,
        candidate_pool_k=cfg.cov_candidate_pool_k,
    )[eval_mask]

    del panel_data
    gc.collect()

    specs = build_default_adaptive_specs()
    spec_by_name = {s.name: s for s in specs}

    def _run_sim(
        spec: AdaptiveAllocatorSpec | None,
        *,
        score_mat: np.ndarray = score_eval,
        pre_w: np.ndarray | None = None,
        pre_buf: float | None = None,
        capital_cny: float = 1_000_000.0,
        aum_mode: AumMode = "compounding",
        base_slip_bps: float = 8.0,
        impact_coeff: float = IMPACT_COEFF_DEFAULT,
    ) -> dict[str, Any]:
        return simulate_closed_loop_adaptive_portfolio(
            dates_eval=eval_dates,
            open_eval=open_eval,
            close_eval=close_eval,
            traded_eval=traded_eval,
            amount_eval=amount_eval,
            vol20_eval=vol20_eval,
            limit_up_open_eval=luo_eval,
            limit_down_open_eval=ldo_eval,
            score_eval=score_mat,
            entry_eval=entry_eval,
            adv20_eval=adv20_eval,
            regime_scale_eval=regime_eval,
            sh_ret_eval=sh_ret_eval,
            ind_codes=ind_codes,
            is_star=is_star,
            cfg=cfg,
            spec=spec,
            precomputed_weights_eval=pre_w,
            precomputed_rebalance_buffer=pre_buf,
            initial_capital=capital_cny,
            aum_mode=aum_mode,
            base_slippage_bps=base_slip_bps,
            impact_coeff=impact_coeff,
            enforce_star_200_lot=True,
        )

    # 1. True Compounding Lifecycle Evolution (1M / 5M / 10M / 30M / 100M start, Sqrt Impact + STAR 200-share rule)
    if verbose:
        print(
            "[AdaptiveLab] [1/5] Running Closed-Loop Compounding Lifecycle Evolution (1M -> 100M start)...",
            flush=True,
        )
    lifecycle_rows: list[dict[str, Any]] = []
    smoothness_rows: list[dict[str, Any]] = []
    lifecycle_tot_1m: dict[str, pd.Series] = {}
    lifecycle_eq_1m: dict[str, pd.Series] = {}

    for cap_cny in LIFECYCLE_INITIAL_CAPITALS:
        cap_m = round(cap_cny / 1_000_000.0, 1)
        for spec in specs:
            sim = _run_sim(spec, capital_cny=cap_cny, aum_mode="compounding", impact_coeff=IMPACT_COEFF_DEFAULT)
            s_tot = sim["tot_ret"]
            s_eq = sim["eq_ret"]
            if cap_cny == 1_000_000.0:
                lifecycle_tot_1m[spec.name] = s_tot
                lifecycle_eq_1m[spec.name] = s_eq

            mf = compute_perf_summary(s_tot, cfg.trading_days_per_year)
            mi = compute_perf_summary(s_tot.iloc[is_slice], cfg.trading_days_per_year) if np.any(is_slice) else {}
            mo = compute_perf_summary(s_tot.iloc[oos_slice], cfg.trading_days_per_year) if np.any(oos_slice) else {}
            lifecycle_rows.append(
                {
                    "InitCap_M": cap_m,
                    "Variant": spec.name,
                    "Family": spec.family,
                    "EndNAV_M": sim["final_nav_m"],
                    "Full_CAGR%": mf.get("CAGR%", 0.0),
                    "Full_Sharpe": mf.get("Sharpe", 0.0),
                    "Full_MDD%": mf.get("MDD%", 0.0),
                    "IS_CAGR%": mi.get("CAGR%", 0.0),
                    "OOS_CAGR%": mo.get("CAGR%", 0.0),
                    "OOS_Sharpe": mo.get("Sharpe", 0.0),
                    "OOS_MDD%": mo.get("MDD%", 0.0),
                    "Hold_Start->End": f"{sim['start_hold']:.0f}->{sim['mid_hold']:.0f}->{sim['end_hold']:.0f}",
                    "AnnTO": sim["ann_to"],
                    "Fill%": sim["fill_ratio_pct"],
                    "ADV_Clip%": sim["adv_clip_pct"],
                    "EffSlip_bps": sim["eff_slip_bps"],
                }
            )
            if cap_cny in (1_000_000.0, 10_000_000.0, 100_000_000.0):
                smoothness_rows.append(
                    {
                        "InitCap_M": cap_m,
                        "Variant": spec.name,
                        "StartHold": sim["start_hold"],
                        "MidHold": sim["mid_hold"],
                        "EndHold": sim["end_hold"],
                        "AvgRealHold": sim["avg_real_hold"],
                        "EffN": sim["eff_n"],
                        "Top10W%": sim["top10_w_pct"],
                        "AvgIndCnt": sim["avg_ind_cnt"],
                        "DailyK_Diff": sim["daily_k_churn"],
                        "OrdersWk": sim["orders_wk"],
                        "Star200Skip": sim["star_lot_skips"],
                        "P95_ADV%": sim["p95_adv_pct"],
                    }
                )

        # Include old prod_cov_baseline on key capitals for direct comparison
        if cap_cny in (1_000_000.0, 10_000_000.0, 100_000_000.0):
            sim_cov = _run_sim(
                None,
                pre_w=w_cov_ref_eval,
                pre_buf=cfg.rebalance_buffer,
                capital_cny=cap_cny,
                aum_mode="compounding",
                impact_coeff=IMPACT_COEFF_DEFAULT,
            )
            if cap_cny == 1_000_000.0:
                lifecycle_tot_1m["prod_cov_baseline"] = sim_cov["tot_ret"]
                lifecycle_eq_1m["prod_cov_baseline"] = sim_cov["eq_ret"]
            mf = compute_perf_summary(sim_cov["tot_ret"], cfg.trading_days_per_year)
            mi = (
                compute_perf_summary(sim_cov["tot_ret"].iloc[is_slice], cfg.trading_days_per_year)
                if np.any(is_slice)
                else {}
            )
            mo = (
                compute_perf_summary(sim_cov["tot_ret"].iloc[oos_slice], cfg.trading_days_per_year)
                if np.any(oos_slice)
                else {}
            )
            lifecycle_rows.append(
                {
                    "InitCap_M": cap_m,
                    "Variant": "prod_cov_baseline",
                    "Family": "cov_ref",
                    "EndNAV_M": sim_cov["final_nav_m"],
                    "Full_CAGR%": mf.get("CAGR%", 0.0),
                    "Full_Sharpe": mf.get("Sharpe", 0.0),
                    "Full_MDD%": mf.get("MDD%", 0.0),
                    "IS_CAGR%": mi.get("CAGR%", 0.0),
                    "OOS_CAGR%": mo.get("CAGR%", 0.0),
                    "OOS_Sharpe": mo.get("Sharpe", 0.0),
                    "OOS_MDD%": mo.get("MDD%", 0.0),
                    "Hold_Start->End": f"{sim_cov['start_hold']:.0f}->{sim_cov['mid_hold']:.0f}->{sim_cov['end_hold']:.0f}",
                    "AnnTO": sim_cov["ann_to"],
                    "Fill%": sim_cov["fill_ratio_pct"],
                    "ADV_Clip%": sim_cov["adv_clip_pct"],
                    "EffSlip_bps": sim_cov["eff_slip_bps"],
                }
            )

    # 2. Stationary Constant-AUM Capacity Frontier (1M .. 200M CNY, Sqrt Impact)
    if verbose:
        print(
            "[AdaptiveLab] [2/5] Running Constant-AUM Capacity Frontier (1M -> 200M CNY, Sqrt Impact)...",
            flush=True,
        )
    const_aum_rows: list[dict[str, Any]] = []
    const_tot_50m: dict[str, pd.Series] = {}
    const_eq_50m: dict[str, pd.Series] = {}

    for cap_cny in CONSTANT_AUM_GRID:
        cap_m = round(cap_cny / 1_000_000.0, 1)
        for spec in specs:
            sim = _run_sim(spec, capital_cny=cap_cny, aum_mode="constant_aum", impact_coeff=IMPACT_COEFF_DEFAULT)
            s_tot = sim["tot_ret"]
            s_eq = sim["eq_ret"]
            if cap_cny == 50_000_000.0:
                const_tot_50m[spec.name] = s_tot
                const_eq_50m[spec.name] = s_eq
            mf = compute_perf_summary(s_tot, cfg.trading_days_per_year)
            mo = compute_perf_summary(s_tot.iloc[oos_slice], cfg.trading_days_per_year) if np.any(oos_slice) else {}
            const_aum_rows.append(
                {
                    "ConstAUM_M": cap_m,
                    "Variant": spec.name,
                    "AvgHold": sim["avg_real_hold"],
                    "EffN": sim["eff_n"],
                    "Full_CAGR%": mf.get("CAGR%", 0.0),
                    "Full_Sharpe": mf.get("Sharpe", 0.0),
                    "Full_MDD%": mf.get("MDD%", 0.0),
                    "OOS_CAGR%": mo.get("CAGR%", 0.0),
                    "OOS_Sharpe": mo.get("Sharpe", 0.0),
                    "OOS_MDD%": mo.get("MDD%", 0.0),
                    "AnnTO": sim["ann_to"],
                    "OrdersWk": sim["orders_wk"],
                    "Fill%": sim["fill_ratio_pct"],
                    "ADV_Clip%": sim["adv_clip_pct"],
                    "EffSlip_bps": sim["eff_slip_bps"],
                }
            )
        if cap_cny in COV_REFERENCE_AUMS:
            sim_cov = _run_sim(
                None,
                pre_w=w_cov_ref_eval,
                pre_buf=cfg.rebalance_buffer,
                capital_cny=cap_cny,
                aum_mode="constant_aum",
                impact_coeff=IMPACT_COEFF_DEFAULT,
            )
            mf = compute_perf_summary(sim_cov["tot_ret"], cfg.trading_days_per_year)
            mo = (
                compute_perf_summary(sim_cov["tot_ret"].iloc[oos_slice], cfg.trading_days_per_year)
                if np.any(oos_slice)
                else {}
            )
            const_aum_rows.append(
                {
                    "ConstAUM_M": cap_m,
                    "Variant": "prod_cov_baseline",
                    "AvgHold": sim_cov["avg_real_hold"],
                    "EffN": sim_cov["eff_n"],
                    "Full_CAGR%": mf.get("CAGR%", 0.0),
                    "Full_Sharpe": mf.get("Sharpe", 0.0),
                    "Full_MDD%": mf.get("MDD%", 0.0),
                    "OOS_CAGR%": mo.get("CAGR%", 0.0),
                    "OOS_Sharpe": mo.get("Sharpe", 0.0),
                    "OOS_MDD%": mo.get("MDD%", 0.0),
                    "AnnTO": sim_cov["ann_to"],
                    "OrdersWk": sim_cov["orders_wk"],
                    "Fill%": sim_cov["fill_ratio_pct"],
                    "ADV_Clip%": sim_cov["adv_clip_pct"],
                    "EffSlip_bps": sim_cov["eff_slip_bps"],
                }
            )

    # Also capture prod_cov_baseline at 50M constant AUM for yearly/crisis comparison
    sim_cov_50m = _run_sim(
        None,
        pre_w=w_cov_ref_eval,
        pre_buf=cfg.rebalance_buffer,
        capital_cny=50_000_000.0,
        aum_mode="constant_aum",
        impact_coeff=IMPACT_COEFF_DEFAULT,
    )
    const_tot_50m["prod_cov_baseline"] = sim_cov_50m["tot_ret"]
    const_eq_50m["prod_cov_baseline"] = sim_cov_50m["eq_ret"]

    # 3. Slippage & Market-Impact Regime Sensitivity (Fixed 8 bps vs Fixed 15 bps vs Sqrt Impact)
    if verbose:
        print("[AdaptiveLab] [3/5] Running Slippage & Square-Root Impact Sensitivity Grid...", flush=True)
    impact_variants = [
        "static_topk_20",
        "static_topk_60",
        "adaptive_ew_adv25",
        "waterfill_adv25",
        "hybrid_smooth_adv25",
        "hybrid_smooth_adv35",
    ]
    impact_rows: list[dict[str, Any]] = []
    for cap_cny in (1_000_000.0, 20_000_000.0, 100_000_000.0):
        cap_m = round(cap_cny / 1_000_000.0, 1)
        for v_name in impact_variants:
            spec = spec_by_name[v_name]
            for slip_label, base_s, imp_c in (
                ("fixed_8bps", 8.0, 0.0),
                ("fixed_15bps", 15.0, 0.0),
                ("sqrt_impact", 8.0, IMPACT_COEFF_DEFAULT),
            ):
                sim = _run_sim(
                    spec,
                    capital_cny=cap_cny,
                    aum_mode="constant_aum",
                    base_slip_bps=base_s,
                    impact_coeff=imp_c,
                )
                mf = compute_perf_summary(sim["tot_ret"], cfg.trading_days_per_year)
                mo = (
                    compute_perf_summary(sim["tot_ret"].iloc[oos_slice], cfg.trading_days_per_year)
                    if np.any(oos_slice)
                    else {}
                )
                impact_rows.append(
                    {
                        "ConstAUM_M": cap_m,
                        "Variant": v_name,
                        "CostModel": slip_label,
                        "Full_CAGR%": mf.get("CAGR%", 0.0),
                        "Full_Sharpe": mf.get("Sharpe", 0.0),
                        "OOS_CAGR%": mo.get("CAGR%", 0.0),
                        "OOS_Sharpe": mo.get("Sharpe", 0.0),
                        "EffSlip_bps": sim["eff_slip_bps"],
                        "ADV_Clip%": sim["adv_clip_pct"],
                    }
                )

    # 4. Per-Seed Stability, Monthly Win-Rate & Max Underwater Recovery (1M Lifecycle & 50M Const AUM)
    if verbose:
        print(f"[AdaptiveLab] [4/5] Auditing {len(seed_smooths)}-seed stability & monthly win-rate...", flush=True)
    seed_variants = [
        "static_topk_20",
        "static_topk_60",
        "adaptive_ew_adv25",
        "waterfill_adv25",
        "hybrid_smooth_adv25",
        "hybrid_smooth_adv35",
    ]
    seed_rows: list[dict[str, Any]] = []
    ref_1m = lifecycle_tot_1m["static_topk_20"]
    ref_50m = const_tot_50m["static_topk_20"]

    for regime_tag, cap_cny, a_mode, ref_s, ens_map in (
        ("1M_Lifecycle", 1_000_000.0, "compounding", ref_1m, lifecycle_tot_1m),
        ("50M_ConstAUM", 50_000_000.0, "constant_aum", ref_50m, const_tot_50m),
    ):
        for v_name in seed_variants:
            spec = spec_by_name[v_name]
            uw = compute_monthly_and_underwater_profile(ens_map[v_name], ref_rets=ref_s)
            sf_cagr: list[float] = []
            so_cagr: list[float] = []
            so_sh: list[float] = []
            for s_sc in seed_smooths:
                sim_s = _run_sim(
                    spec,
                    score_mat=np.ascontiguousarray(s_sc[eval_mask], dtype=np.float64),
                    capital_cny=cap_cny,
                    aum_mode=a_mode,  # type: ignore[arg-type]
                    impact_coeff=IMPACT_COEFF_DEFAULT,
                )
                mf_s = compute_perf_summary(sim_s["tot_ret"], cfg.trading_days_per_year)
                mo_s = (
                    compute_perf_summary(sim_s["tot_ret"].iloc[oos_slice], cfg.trading_days_per_year)
                    if np.any(oos_slice)
                    else {}
                )
                sf_cagr.append(float(mf_s.get("CAGR%", 0.0)))
                so_cagr.append(float(mo_s.get("CAGR%", 0.0)))
                so_sh.append(float(mo_s.get("Sharpe", 0.0)))

            seed_rows.append(
                {
                    "Regime": regime_tag,
                    "Variant": v_name,
                    "Seed_Full_Mean%": round(float(np.mean(sf_cagr)), 2) if sf_cagr else 0.0,
                    "Seed_Full_Std%": round(float(np.std(sf_cagr, ddof=1)), 2) if len(sf_cagr) > 1 else 0.0,
                    "Seed_OOS_Min%": round(float(np.min(so_cagr)), 2) if so_cagr else 0.0,
                    "Seed_OOS_Max%": round(float(np.max(so_cagr)), 2) if so_cagr else 0.0,
                    "Seed_OOS_Std%": round(float(np.std(so_cagr, ddof=1)), 2) if len(so_cagr) > 1 else 0.0,
                    "Seed_OOS_Sh_Min": round(float(np.min(so_sh)), 2) if so_sh else 0.0,
                    "Monthly_Win%": uw.get("win_month_pct", 0.0),
                    "Worst_Month%": uw.get("worst_month_pct", 0.0),
                    "Max_UW_Days": uw.get("max_underwater_days", 0),
                    "Corr_vs_Top20": uw.get("daily_corr_vs_prod", 1.0),
                }
            )

    # 5. Historical Crisis Windows & Calendar-Year Returns (1M Lifecycle + 50M Constant AUM)
    if verbose:
        print("[AdaptiveLab] [5/5] Compiling Crisis Windows & Calendar-Year Returns...", flush=True)
    report_cols = [
        "static_topk_20",
        "static_topk_60",
        "adaptive_ew_adv25",
        "waterfill_adv25",
        "hybrid_smooth_adv25",
        "hybrid_smooth_adv35",
        "prod_cov_baseline",
    ]
    short_labels = {
        "static_topk_20": "topk20",
        "static_topk_60": "topk60",
        "adaptive_ew_adv25": "aew25",
        "waterfill_adv25": "wf25",
        "hybrid_smooth_adv25": "hyb25",
        "hybrid_smooth_adv35": "hyb35",
        "prod_cov_baseline": "cov20",
    }

    crisis_rows: list[dict[str, Any]] = []
    for tag, series_map in (("1M_Life", lifecycle_tot_1m), ("50M_AUM", const_tot_50m)):
        rets_map = {short_labels[vn]: series_map[vn].to_numpy(dtype=np.float64) for vn in report_cols}
        raw_c = compute_window_metrics(eval_dates, rets_map, windows=CRISIS_WINDOWS)
        for rr in raw_c:
            row: dict[str, Any] = {"Regime": tag, "Window": rr["window"], "Days": rr["days"]}
            for vn in report_cols:
                lb = short_labels[vn]
                row[f"{lb}_Ret/MDD"] = f"{rr[f'{lb}_ret']:+.1f}% / {rr[f'{lb}_mdd']:.1f}%"
            crisis_rows.append(row)

    all_years = sorted({int(y) for y in eval_dates.year})
    yearly_1m_rows: list[dict[str, Any]] = []
    yearly_50m_rows: list[dict[str, Any]] = []
    yr_1m = {vn: compute_yearly_returns(lifecycle_tot_1m[vn]) for vn in report_cols}
    yr_50m = {vn: compute_yearly_returns(const_tot_50m[vn]) for vn in report_cols}
    for yr in all_years:
        r1: dict[str, Any] = {"Year": yr}
        r50: dict[str, Any] = {"Year": yr}
        for vn in report_cols:
            lb = short_labels[vn]
            r1[lb] = float(yr_1m[vn].get(yr, np.nan))
            r50[lb] = float(yr_50m[vn].get(yr, np.nan))
        yearly_1m_rows.append(r1)
        yearly_50m_rows.append(r50)

    elapsed = round(time.time() - t_start, 1)
    if verbose:
        print(f"[AdaptiveLab] Completed Lifecycle Liquidity-Adaptive Research Lab in {elapsed:.1f}s.", flush=True)

    return {
        "meta": {
            "lab_name": "lifecycle_liquidity_adaptive_equal_weight",
            "n_variants": len(specs),
            "n_seeds": int(cfg.n_seeds),
            "impact_coeff": IMPACT_COEFF_DEFAULT,
            "enforce_star_200_lot": True,
            "star_symbol_count": int(np.sum(is_star)),
            "lifecycle_capitals_m_cny": [round(c / 1_000_000.0, 1) for c in LIFECYCLE_INITIAL_CAPITALS],
            "constant_aum_grid_m_cny": [round(c / 1_000_000.0, 1) for c in CONSTANT_AUM_GRID],
            "elapsed_sec": elapsed,
        },
        "lifecycle_compounding_audit": lifecycle_rows,
        "constant_aum_frontier": const_aum_rows,
        "impact_sensitivity_audit": impact_rows,
        "smoothness_and_lot_audit": smoothness_rows,
        "seed_stability_audit": seed_rows,
        "crisis_window_audit": crisis_rows,
        "yearly_returns_1m_lifecycle": yearly_1m_rows,
        "yearly_returns_50m_constant_aum": yearly_50m_rows,
    }


POOL_MV_PCT_GRID: tuple[float, ...] = (0.40, 0.50, 0.60)
POOL_EXPANSION_CAPITALS_CORE: tuple[tuple[str, float, AumMode], ...] = (
    ("1M_Life", 1_000_000.0, "compounding"),
    ("10M_Life", 10_000_000.0, "compounding"),
    ("50M_AUM", 50_000_000.0, "constant_aum"),
    ("100M_AUM", 100_000_000.0, "constant_aum"),
    ("200M_AUM", 200_000_000.0, "constant_aum"),
)
POOL_CROSS_CAPITALS: tuple[tuple[str, float, AumMode], ...] = (
    ("1M_Life", 1_000_000.0, "compounding"),
    ("20M_AUM", 20_000_000.0, "constant_aum"),
    ("100M_AUM", 100_000_000.0, "constant_aum"),
    ("200M_AUM", 200_000_000.0, "constant_aum"),
)
POOL_CROSS_VARIANT_NAMES: tuple[str, ...] = (
    "aew_k20_nogate_r1d",
    "aew_k30_gate30_r1d",
    "aew_k30_gate30_r2d",
    "aew_k40_gate30_r1d",
    "aew_k40_gate30_r2d",
)


def build_pool_expansion_specs() -> list[AdaptiveAllocatorSpec]:
    """Build 9 focused equal-weight variants crossing min_k (20..40), per-stock ADV gate, and entry ramp (1..3d)."""
    return [
        AdaptiveAllocatorSpec(
            name="aew_k20_nogate_r1d",
            family="baseline_aew",
            mode="adaptive_ew",
            min_k=20,
            max_k=180,
            adv_cap_pct=0.025,
            per_stock_adv_gate_pct=None,
            entry_ramp_days=1,
            description="Prior champion adaptive_ew (min_k=20, max_k=180, no per-stock ADV gate, 1d entry)",
        ),
        AdaptiveAllocatorSpec(
            name="aew_k20_gate30_r1d",
            family="per_stock_gate",
            mode="adaptive_ew",
            min_k=20,
            max_k=180,
            adv_cap_pct=0.025,
            per_stock_adv_gate_pct=0.030,
            entry_ramp_days=1,
            description="Adaptive equal-weight min_k=20 + per-stock 3.0% ADV20 entry gate, 1d entry",
        ),
        AdaptiveAllocatorSpec(
            name="aew_k30_gate30_r1d",
            family="dispersed_gate",
            mode="adaptive_ew",
            min_k=30,
            max_k=180,
            adv_cap_pct=0.025,
            per_stock_adv_gate_pct=0.030,
            entry_ramp_days=1,
            description="Adaptive equal-weight min_k=30 + per-stock 3.0% ADV20 entry gate, 1d entry",
        ),
        AdaptiveAllocatorSpec(
            name="aew_k30_gate25_r1d",
            family="dispersed_gate",
            mode="adaptive_ew",
            min_k=30,
            max_k=180,
            adv_cap_pct=0.025,
            per_stock_adv_gate_pct=0.025,
            entry_ramp_days=1,
            description="Adaptive equal-weight min_k=30 + stricter per-stock 2.5% ADV20 entry gate, 1d entry",
        ),
        AdaptiveAllocatorSpec(
            name="aew_k35_gate30_r1d",
            family="dispersed_gate",
            mode="adaptive_ew",
            min_k=35,
            max_k=180,
            adv_cap_pct=0.025,
            per_stock_adv_gate_pct=0.030,
            entry_ramp_days=1,
            description="Adaptive equal-weight min_k=35 + per-stock 3.0% ADV20 entry gate, 1d entry",
        ),
        AdaptiveAllocatorSpec(
            name="aew_k40_gate30_r1d",
            family="dispersed_gate",
            mode="adaptive_ew",
            min_k=40,
            max_k=180,
            adv_cap_pct=0.025,
            per_stock_adv_gate_pct=0.030,
            entry_ramp_days=1,
            description="Adaptive equal-weight min_k=40 + per-stock 3.0% ADV20 entry gate, 1d entry",
        ),
        AdaptiveAllocatorSpec(
            name="aew_k30_gate30_r2d",
            family="entry_ramp",
            mode="adaptive_ew",
            min_k=30,
            max_k=180,
            adv_cap_pct=0.025,
            per_stock_adv_gate_pct=0.030,
            entry_ramp_days=2,
            description="Adaptive equal-weight min_k=30 + per-stock 3.0% ADV20 gate + 2-day staged entry (1d exit)",
        ),
        AdaptiveAllocatorSpec(
            name="aew_k30_gate30_r3d",
            family="entry_ramp",
            mode="adaptive_ew",
            min_k=30,
            max_k=180,
            adv_cap_pct=0.025,
            per_stock_adv_gate_pct=0.030,
            entry_ramp_days=3,
            description="Adaptive equal-weight min_k=30 + per-stock 3.0% ADV20 gate + 3-day staged entry (1d exit)",
        ),
        AdaptiveAllocatorSpec(
            name="aew_k40_gate30_r2d",
            family="entry_ramp",
            mode="adaptive_ew",
            min_k=40,
            max_k=180,
            adv_cap_pct=0.025,
            per_stock_adv_gate_pct=0.030,
            entry_ramp_days=2,
            description="Adaptive equal-weight min_k=40 + per-stock 3.0% ADV20 gate + 2-day staged entry (1d exit)",
        ),
    ]


def run_pool_liquidity_expansion_lab(
    cfg: SmallCapMLConfig,
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run read-only multi-pool (40%/50%/60%), per-stock ADV gate, higher min_k & staged entry ramp lab."""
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
    board_arr = np.asarray(panel_data["board"], dtype=str)
    is_star = board_arr == "star"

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

    open_p = panel_data["open"].astype(np.float64)
    close_p = panel_data["close"].astype(np.float64)
    ret = panel_data["returns"].astype(np.float64)
    traded = panel_data["traded"].astype(bool)
    amount = np.where(traded & np.isfinite(panel_data["amount"]), panel_data["amount"].astype(np.float64), np.nan)
    adv_20d = rolling_mean(amount, 20, min_p=5)

    sh_ret_all, _, _ = build_macro_shield(all_dates, cfg)
    sh_ret_eval = sh_ret_all[eval_mask]

    open_eval = np.ascontiguousarray(open_p[eval_mask], dtype=np.float64)
    close_eval = np.ascontiguousarray(close_p[eval_mask], dtype=np.float64)
    traded_eval = np.ascontiguousarray(traded[eval_mask], dtype=bool)
    amount_eval = np.ascontiguousarray(panel_data["amount"][eval_mask], dtype=np.float64)
    adv20_eval = np.ascontiguousarray(adv_20d[eval_mask], dtype=np.float64)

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

    is_full_history = len(all_dates) >= 600
    min_tr_end = 160 if is_full_history else 100
    min_obs = 60 if is_full_history else 20
    min_grps = 12 if is_full_history else 5

    specs = build_pool_expansion_specs()
    spec_by_name = {s.name: s for s in specs}

    core_40_rows: list[dict[str, Any]] = []
    pool_compare_rows: list[dict[str, Any]] = []
    ramp_audit_rows: list[dict[str, Any]] = []
    seed_audit_rows: list[dict[str, Any]] = []
    pool_stats_summary: dict[str, dict[str, float]] = {}

    crisis_series_1m: dict[str, pd.Series] = {}
    crisis_series_100m: dict[str, pd.Series] = {}
    yearly_series_1m: dict[str, pd.Series] = {}
    yearly_series_100m: dict[str, pd.Series] = {}

    for pool_idx, mv_pct in enumerate(POOL_MV_PCT_GRID, start=1):
        pool_tag = f"mv{int(round(mv_pct * 100))}"
        cfg_pool = replace(
            cfg,
            smallcap_mv_pct=float(mv_pct),
            hold_mv_pct=max(float(cfg.hold_mv_pct), float(mv_pct)),
        )
        if verbose:
            print(
                f"[PoolLab] [{pool_idx}/{len(POOL_MV_PCT_GRID)}] Building universe, 85 features & "
                f"{cfg.n_seeds}-seed ExtraTrees for smallcap_mv_pct={mv_pct:.0%}...",
                flush=True,
            )

        with np.load(cfg.hetero_path, allow_pickle=True) as zh1, np.load(
            cfg.hetero_extra_path, allow_pickle=True
        ) as zh2:
            univ: CausalUniverseMasks = build_causal_liquid_universe(panel_data, zh1, zh2, all_dates, cfg_pool)
            X_features = build_packed_smallcap_features(
                panel_data,
                zh1,
                zh2,
                univ.base_liquid,
                univ.smallcap_pool,
                univ.pv_mv,
                feature_set=cfg.feature_set,
            )

        # Track pool size & median candidate liquidity strictly inside evaluation window
        trad_eval = np.ascontiguousarray(univ.tradable_universe[eval_mask], dtype=bool)
        avg_univ_cnt = round(float(np.mean(np.sum(trad_eval, axis=1))), 0)
        pool_adv_vals = adv20_eval[trad_eval]
        pool_adv_vals = pool_adv_vals[np.isfinite(pool_adv_vals) & (pool_adv_vals > 0.0)]
        pool_med_adv_m = round(float(np.median(pool_adv_vals)) / 1e6, 1) if len(pool_adv_vals) > 0 else 0.0
        pool_stats_summary[pool_tag] = {
            "mv_pct": round(mv_pct * 100.0, 0),
            "avg_tradable_stocks": avg_univ_cnt,
            "pool_med_adv20_m": pool_med_adv_m,
        }

        _, train_tgts = build_training_targets(
            open_p, ret, traded, univ.limit_up_open, univ.smallcap_pool, ind_codes, n_ind, cfg_pool
        )
        train_out = run_walkforward_seed_tracked_right_tail_extratrees(
            X_features,
            univ.smallcap_pool,
            univ.smallcap_pool,
            train_tgts,
            univ.vol_20,
            all_dates,
            cfg_pool,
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
        sc_smooth = (
            rolling_mean(prod_probit, cfg.score_smooth_days, min_p=1) if cfg.score_smooth_days > 1 else prod_probit
        )
        seed_smooths = [
            rolling_mean(sp, cfg.score_smooth_days, min_p=1) if cfg.score_smooth_days > 1 else sp
            for sp in seed_probits
        ]

        # Same production bear state machine (computed on base_liquid & mv_rank)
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
        effective_bear = in_bear & (~bear_fast_exit)
        regime_scale = np.ones(len(all_dates), dtype=np.float64)
        regime_scale = np.where(frozen_liq, float(cfg.liquidity_frozen_scale), regime_scale)
        regime_scale = np.where(is_april, float(cfg.april_scale), regime_scale)
        regime_scale = np.where(effective_bear, 0.0, regime_scale)

        score_eval = np.ascontiguousarray(sc_smooth[eval_mask], dtype=np.float64)
        vol20_eval = np.ascontiguousarray(univ.vol_20[eval_mask], dtype=np.float64)
        luo_eval = np.ascontiguousarray(univ.limit_up_open[eval_mask], dtype=bool)
        ldo_eval = np.ascontiguousarray(univ.limit_down_open[eval_mask], dtype=bool)
        regime_eval = np.ascontiguousarray(regime_scale[eval_mask], dtype=np.float64)

        def _sim_pool(
            spec: AdaptiveAllocatorSpec,
            *,
            sc_mat: np.ndarray = score_eval,
            cap_cny: float = 1_000_000.0,
            aum_mode: AumMode = "compounding",
        ) -> dict[str, Any]:
            return simulate_closed_loop_adaptive_portfolio(
                dates_eval=eval_dates,
                open_eval=open_eval,
                close_eval=close_eval,
                traded_eval=traded_eval,
                amount_eval=amount_eval,
                vol20_eval=vol20_eval,
                limit_up_open_eval=luo_eval,
                limit_down_open_eval=ldo_eval,
                score_eval=sc_mat,
                entry_eval=trad_eval,
                adv20_eval=adv20_eval,
                regime_scale_eval=regime_eval,
                sh_ret_eval=sh_ret_eval,
                ind_codes=ind_codes,
                is_star=is_star,
                cfg=cfg_pool,
                spec=spec,
                initial_capital=cap_cny,
                aum_mode=aum_mode,
                base_slippage_bps=8.0,
                impact_coeff=IMPACT_COEFF_DEFAULT,
                enforce_star_200_lot=True,
            )

        # Table 1: Detailed 9-variant comparison on baseline 40% small-cap pool
        if abs(mv_pct - 0.40) < 1e-6:
            for reg_label, cap_cny, a_mode in POOL_EXPANSION_CAPITALS_CORE:
                for spec in specs:
                    sim = _sim_pool(spec, cap_cny=cap_cny, aum_mode=a_mode)
                    s_tot = sim["tot_ret"]
                    mf = compute_perf_summary(s_tot, cfg.trading_days_per_year)
                    mi = (
                        compute_perf_summary(s_tot.iloc[is_slice], cfg.trading_days_per_year)
                        if np.any(is_slice)
                        else {}
                    )
                    mo = (
                        compute_perf_summary(s_tot.iloc[oos_slice], cfg.trading_days_per_year)
                        if np.any(oos_slice)
                        else {}
                    )
                    core_40_rows.append(
                        {
                            "Regime": reg_label,
                            "Variant": spec.name,
                            "MinK": spec.min_k,
                            "Gate%": round(spec.per_stock_adv_gate_pct * 100.0, 1)
                            if spec.per_stock_adv_gate_pct is not None
                            else 0.0,
                            "RampD": spec.entry_ramp_days,
                            "AvgHold": sim["avg_real_hold"],
                            "EndNAV_M": sim["final_nav_m"] if a_mode == "compounding" else round(cap_cny / 1e6, 1),
                            "Full_CAGR%": mf.get("CAGR%", 0.0),
                            "Full_Sharpe": mf.get("Sharpe", 0.0),
                            "Full_MDD%": mf.get("MDD%", 0.0),
                            "IS_CAGR%": mi.get("CAGR%", 0.0),
                            "OOS_CAGR%": mo.get("CAGR%", 0.0),
                            "OOS_Sharpe": mo.get("Sharpe", 0.0),
                            "OOS_MDD%": mo.get("MDD%", 0.0),
                            "AnnTO": sim["ann_to"],
                            "Fill%": sim["fill_ratio_pct"],
                            "ADV_Clip%": sim["adv_clip_pct"],
                            "EffSlip_bps": sim["eff_slip_bps"],
                            "GateSkips": sim["adv_gate_skips"],
                        }
                    )

            # Table 3: Staged entry ramp audit (1d vs 2d vs 3d on min_k=30 + per-stock 3.0% gate)
            for cap_label, cap_cny, a_mode in (
                ("1M_Life", 1_000_000.0, "compounding"),
                ("20M_AUM", 20_000_000.0, "constant_aum"),
                ("50M_AUM", 50_000_000.0, "constant_aum"),
                ("100M_AUM", 100_000_000.0, "constant_aum"),
                ("200M_AUM", 200_000_000.0, "constant_aum"),
            ):
                for r_name in ("aew_k30_gate30_r1d", "aew_k30_gate30_r2d", "aew_k30_gate30_r3d"):
                    sp = spec_by_name[r_name]
                    sim = _sim_pool(sp, cap_cny=cap_cny, aum_mode=a_mode)
                    mf = compute_perf_summary(sim["tot_ret"], cfg.trading_days_per_year)
                    mo = (
                        compute_perf_summary(sim["tot_ret"].iloc[oos_slice], cfg.trading_days_per_year)
                        if np.any(oos_slice)
                        else {}
                    )
                    ramp_audit_rows.append(
                        {
                            "Regime": cap_label,
                            "Variant": r_name,
                            "RampDays": sp.entry_ramp_days,
                            "Full_CAGR%": mf.get("CAGR%", 0.0),
                            "Full_Sharpe": mf.get("Sharpe", 0.0),
                            "Full_MDD%": mf.get("MDD%", 0.0),
                            "OOS_CAGR%": mo.get("CAGR%", 0.0),
                            "OOS_Sharpe": mo.get("Sharpe", 0.0),
                            "OOS_MDD%": mo.get("MDD%", 0.0),
                            "AnnTO": sim["ann_to"],
                            "Fill%": sim["fill_ratio_pct"],
                            "ADV_Clip%": sim["adv_clip_pct"],
                            "EffSlip_bps": sim["eff_slip_bps"],
                        }
                    )

        # Table 2: Cross-pool showdown (40% vs 50% vs 60%) on 5 key variants x 4 capitals
        pool_ens_1m: dict[str, pd.Series] = {}
        pool_ens_100m: dict[str, pd.Series] = {}
        for reg_label, cap_cny, a_mode in POOL_CROSS_CAPITALS:
            for v_name in POOL_CROSS_VARIANT_NAMES:
                sp = spec_by_name[v_name]
                sim = _sim_pool(sp, cap_cny=cap_cny, aum_mode=a_mode)
                s_tot = sim["tot_ret"]
                if reg_label == "1M_Life":
                    pool_ens_1m[v_name] = s_tot
                elif reg_label == "100M_AUM":
                    pool_ens_100m[v_name] = s_tot

                mf = compute_perf_summary(s_tot, cfg.trading_days_per_year)
                mo = (
                    compute_perf_summary(s_tot.iloc[oos_slice], cfg.trading_days_per_year)
                    if np.any(oos_slice)
                    else {}
                )
                pool_compare_rows.append(
                    {
                        "Pool": pool_tag,
                        "AvgUniv": int(avg_univ_cnt),
                        "PoolMedADV_M": pool_med_adv_m,
                        "Regime": reg_label,
                        "Variant": v_name,
                        "AvgHold": sim["avg_real_hold"],
                        "EffN": sim["eff_n"],
                        "Full_CAGR%": mf.get("CAGR%", 0.0),
                        "Full_Sharpe": mf.get("Sharpe", 0.0),
                        "Full_MDD%": mf.get("MDD%", 0.0),
                        "OOS_CAGR%": mo.get("CAGR%", 0.0),
                        "OOS_Sharpe": mo.get("Sharpe", 0.0),
                        "OOS_MDD%": mo.get("MDD%", 0.0),
                        "AnnTO": sim["ann_to"],
                        "Fill%": sim["fill_ratio_pct"],
                        "ADV_Clip%": sim["adv_clip_pct"],
                        "EffSlip_bps": sim["eff_slip_bps"],
                        "GateSkips": sim["adv_gate_skips"],
                    }
                )

        # Save key series for Crisis Windows & Yearly Returns comparisons
        if pool_tag == "mv40":
            crisis_series_1m["p40_k20_r1"] = pool_ens_1m["aew_k20_nogate_r1d"]
            crisis_series_1m["p40_k30_r1"] = pool_ens_1m["aew_k30_gate30_r1d"]
            crisis_series_1m["p40_k30_r2"] = pool_ens_1m["aew_k30_gate30_r2d"]
            crisis_series_1m["p40_k40_r1"] = pool_ens_1m["aew_k40_gate30_r1d"]
            crisis_series_100m["p40_k20_r1"] = pool_ens_100m["aew_k20_nogate_r1d"]
            crisis_series_100m["p40_k30_r1"] = pool_ens_100m["aew_k30_gate30_r1d"]
            crisis_series_100m["p40_k30_r2"] = pool_ens_100m["aew_k30_gate30_r2d"]
            crisis_series_100m["p40_k40_r1"] = pool_ens_100m["aew_k40_gate30_r1d"]
        elif pool_tag == "mv50":
            crisis_series_1m["p50_k30_r1"] = pool_ens_1m["aew_k30_gate30_r1d"]
            crisis_series_1m["p50_k40_r1"] = pool_ens_1m["aew_k40_gate30_r1d"]
            crisis_series_100m["p50_k30_r1"] = pool_ens_100m["aew_k30_gate30_r1d"]
            crisis_series_100m["p50_k40_r1"] = pool_ens_100m["aew_k40_gate30_r1d"]
        elif pool_tag == "mv60":
            crisis_series_1m["p60_k30_r1"] = pool_ens_1m["aew_k30_gate30_r1d"]
            crisis_series_1m["p60_k40_r1"] = pool_ens_1m["aew_k40_gate30_r1d"]
            crisis_series_100m["p60_k30_r1"] = pool_ens_100m["aew_k30_gate30_r1d"]
            crisis_series_100m["p60_k40_r1"] = pool_ens_100m["aew_k40_gate30_r1d"]

        yearly_series_1m = crisis_series_1m
        yearly_series_100m = crisis_series_100m

        # Table 4: Per-seed stability & monthly win-rate for core candidates in each pool
        seed_check_names = (
            ("aew_k20_nogate_r1d", "aew_k30_gate30_r1d", "aew_k30_gate30_r2d", "aew_k40_gate30_r1d")
            if pool_tag == "mv40"
            else ("aew_k30_gate30_r1d", "aew_k40_gate30_r1d")
        )
        ref_1m_pool = crisis_series_1m["p40_k20_r1"]
        ref_100m_pool = crisis_series_100m["p40_k20_r1"]
        for reg_tag, cap_cny, a_mode, ens_d, ref_s in (
            ("1M_Life", 1_000_000.0, "compounding", pool_ens_1m, ref_1m_pool),
            ("100M_AUM", 100_000_000.0, "constant_aum", pool_ens_100m, ref_100m_pool),
        ):
            for v_name in seed_check_names:
                sp = spec_by_name[v_name]
                uw = compute_monthly_and_underwater_profile(ens_d[v_name], ref_rets=ref_s)
                sf_c: list[float] = []
                so_c: list[float] = []
                so_s: list[float] = []
                for s_sc in seed_smooths:
                    sim_s = _sim_pool(
                        sp,
                        sc_mat=np.ascontiguousarray(s_sc[eval_mask], dtype=np.float64),
                        cap_cny=cap_cny,
                        aum_mode=a_mode,  # type: ignore[arg-type]
                    )
                    mfs = compute_perf_summary(sim_s["tot_ret"], cfg.trading_days_per_year)
                    mos = (
                        compute_perf_summary(sim_s["tot_ret"].iloc[oos_slice], cfg.trading_days_per_year)
                        if np.any(oos_slice)
                        else {}
                    )
                    sf_c.append(float(mfs.get("CAGR%", 0.0)))
                    so_c.append(float(mos.get("CAGR%", 0.0)))
                    so_s.append(float(mos.get("Sharpe", 0.0)))
                seed_audit_rows.append(
                    {
                        "Pool": pool_tag,
                        "Regime": reg_tag,
                        "Variant": v_name,
                        "Seed_Full_Mean%": round(float(np.mean(sf_c)), 2) if sf_c else 0.0,
                        "Seed_Full_Std%": round(float(np.std(sf_c, ddof=1)), 2) if len(sf_c) > 1 else 0.0,
                        "Seed_OOS_Min%": round(float(np.min(so_c)), 2) if so_c else 0.0,
                        "Seed_OOS_Max%": round(float(np.max(so_c)), 2) if so_c else 0.0,
                        "Seed_OOS_Std%": round(float(np.std(so_c, ddof=1)), 2) if len(so_c) > 1 else 0.0,
                        "Seed_OOS_Sh_Min": round(float(np.min(so_s)), 2) if so_s else 0.0,
                        "Monthly_Win%": uw.get("win_month_pct", 0.0),
                        "Worst_Month%": uw.get("worst_month_pct", 0.0),
                        "Max_UW_Days": uw.get("max_underwater_days", 0),
                        "Corr_vs_40k20": uw.get("daily_corr_vs_prod", 1.0),
                    }
                )

        del univ, prod_probit, seed_probits, sc_smooth, seed_smooths, score_eval, trad_eval
        gc.collect()

    # Table 5: Crisis & Surge Windows across pools & ramps
    col_order = list(crisis_series_1m.keys())
    crisis_rows: list[dict[str, Any]] = []
    for tag, smap in (("1M_Life", crisis_series_1m), ("100M_AUM", crisis_series_100m)):
        rmap = {k: smap[k].to_numpy(dtype=np.float64) for k in col_order}
        raw_c = compute_window_metrics(eval_dates, rmap, windows=CRISIS_WINDOWS)
        for rr in raw_c:
            row: dict[str, Any] = {"Regime": tag, "Window": rr["window"], "Days": rr["days"]}
            for k in col_order:
                row[f"{k}_Ret/MDD"] = f"{rr[f'{k}_ret']:+.1f}% / {rr[f'{k}_mdd']:.1f}%"
            crisis_rows.append(row)

    # Table 6 & 7: Calendar-Year Returns (1M Lifecycle & 100M Constant AUM)
    all_years = sorted({int(y) for y in eval_dates.year})
    yr_1m_map = {k: compute_yearly_returns(yearly_series_1m[k]) for k in col_order}
    yr_100m_map = {k: compute_yearly_returns(yearly_series_100m[k]) for k in col_order}
    yearly_1m_rows: list[dict[str, Any]] = []
    yearly_100m_rows: list[dict[str, Any]] = []
    for yr in all_years:
        r1: dict[str, Any] = {"Year": yr}
        r100: dict[str, Any] = {"Year": yr}
        for k in col_order:
            r1[k] = float(yr_1m_map[k].get(yr, np.nan))
            r100[k] = float(yr_100m_map[k].get(yr, np.nan))
        yearly_1m_rows.append(r1)
        yearly_100m_rows.append(r100)

    elapsed = round(time.time() - t_start, 1)
    if verbose:
        print(f"[PoolLab] Completed Multi-Pool, Per-Stock Gate & Entry Ramp Lab in {elapsed:.1f}s.", flush=True)

    return {
        "meta": {
            "lab_name": "pool_liquidity_gate_and_staged_ramp",
            "pool_mv_pct_grid": [round(p * 100.0, 0) for p in POOL_MV_PCT_GRID],
            "pool_stats": pool_stats_summary,
            "n_variants": len(specs),
            "n_seeds": int(cfg.n_seeds),
            "impact_coeff": IMPACT_COEFF_DEFAULT,
            "enforce_star_200_lot": True,
            "elapsed_sec": elapsed,
        },
        "core_mv40_variants": core_40_rows,
        "cross_pool_showdown": pool_compare_rows,
        "entry_ramp_audit": ramp_audit_rows,
        "seed_stability_audit": seed_audit_rows,
        "crisis_window_audit": crisis_rows,
        "yearly_returns_1m_lifecycle": yearly_1m_rows,
        "yearly_returns_100m_constant_aum": yearly_100m_rows,
    }


ADV_CAP_LIFECYCLE_CAPITALS: tuple[float, ...] = (
    1_000_000.0,
    5_000_000.0,
    10_000_000.0,
    30_000_000.0,
)
ADV_CAP_CONSTANT_AUMS: tuple[float, ...] = (
    1_000_000.0,
    10_000_000.0,
    25_000_000.0,
    50_000_000.0,
    100_000_000.0,
)
ADV_CAP_KEY_VARIANTS: tuple[str, ...] = (
    "aew_k30_cap05",
    "aew_k30_cap08",
    "aew_k30_cap10",
    "aew_k30_cap15",
    "aew_k30_cap25_prod",
    "aew_k20_cap05",
    "aew_k20_cap10",
)


def build_adv_cap_sensitivity_specs() -> list[AdaptiveAllocatorSpec]:
    """Build 10 adaptive equal-weight specs sweeping adv_cap_pct from 0.5% to 2.5% (min_k 30 vs 20)."""
    specs: list[AdaptiveAllocatorSpec] = []
    for cap_pct, tag in (
        (0.005, "05"),
        (0.008, "08"),
        (0.010, "10"),
        (0.012, "12"),
        (0.015, "15"),
        (0.020, "20"),
        (0.025, "25_prod"),
    ):
        gate_pct = round(1.20 * cap_pct, 6)
        specs.append(
            AdaptiveAllocatorSpec(
                name=f"aew_k30_cap{tag}",
                family="prod_baseline" if cap_pct == 0.025 else "k30_adv_cap_sweep",
                mode="adaptive_ew",
                min_k=30,
                max_k=180,
                adv_cap_pct=cap_pct,
                sell_buffer_mult=6,
                min_hold_days=10,
                max_ind_weight=0.25,
                ema_span=20,
                max_daily_k_step=1,
                rebalance_buffer_mult=0.40,
                hold_adv_gate_relax=0.70,
                enforce_star_200_lot=True,
                per_stock_adv_gate_pct=gate_pct,
                entry_ramp_days=1,
                description=f"Adaptive EW (min_k=30, max_k=180, adv_cap={cap_pct*100:.1f}%, gate={gate_pct*100:.2f}%)",
            )
        )
    for cap_pct, tag in ((0.005, "05"), (0.008, "08"), (0.010, "10")):
        gate_pct = round(1.20 * cap_pct, 6)
        specs.append(
            AdaptiveAllocatorSpec(
                name=f"aew_k20_cap{tag}",
                family="k20_adv_cap_compare",
                mode="adaptive_ew",
                min_k=20,
                max_k=180,
                adv_cap_pct=cap_pct,
                sell_buffer_mult=6,
                min_hold_days=10,
                max_ind_weight=0.25,
                ema_span=20,
                max_daily_k_step=1,
                rebalance_buffer_mult=0.40,
                hold_adv_gate_relax=0.70,
                enforce_star_200_lot=True,
                per_stock_adv_gate_pct=gate_pct,
                entry_ramp_days=1,
                description=f"Adaptive EW (min_k=20, max_k=180, adv_cap={cap_pct*100:.1f}%, gate={gate_pct*100:.2f}%)",
            )
        )
    return specs


def run_adv_cap_sensitivity_lab(
    cfg: SmallCapMLConfig,
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run read-only single-pass ADV cap sensitivity lab (0.5%-2.5%, min_k 30 vs 20) on bottom-40% pool."""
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
    board_arr = np.asarray(panel_data["board"], dtype=str)
    is_star = np.char.lower(board_arr) == "star"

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
            f"[AdvCapLab] Loading causal universe & 85 features ({all_dates[0].date()}..{all_dates[-1].date()}, "
            f"mv_pct={cfg.smallcap_mv_pct:.2f}, STAR={int(np.sum(is_star))})...",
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
    amount = np.where(traded & np.isfinite(panel_data["amount"]), panel_data["amount"].astype(np.float64), np.nan)
    adv_20d = rolling_mean(amount, 20, min_p=5)

    _, train_tgts = build_training_targets(
        open_p, ret, traded, univ.limit_up_open, univ.smallcap_pool, ind_codes, n_ind, cfg
    )

    is_full_history = len(all_dates) >= 600
    min_tr_end = 160 if is_full_history else 100
    min_obs = 60 if is_full_history else 20
    min_grps = 12 if is_full_history else 5

    if verbose:
        print(
            f"[AdvCapLab] Single-pass training {cfg.n_seeds}-seed right-tail ExtraTrees ensemble...",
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
    regime_scale = np.ones(len(all_dates), dtype=np.float64)
    regime_scale = np.where(frozen_liq, float(cfg.liquidity_frozen_scale), regime_scale)
    regime_scale = np.where(is_april, float(cfg.april_scale), regime_scale)
    regime_scale = np.where(effective_bear, 0.0, regime_scale)

    sh_ret_all, _, _ = build_macro_shield(all_dates, cfg)
    sh_ret_eval = sh_ret_all[eval_mask]

    open_eval = np.ascontiguousarray(open_p[eval_mask], dtype=np.float64)
    close_eval = np.ascontiguousarray(close_p[eval_mask], dtype=np.float64)
    traded_eval = np.ascontiguousarray(traded[eval_mask], dtype=bool)
    amount_eval = np.ascontiguousarray(panel_data["amount"][eval_mask], dtype=np.float64)
    vol20_eval = np.ascontiguousarray(univ.vol_20[eval_mask], dtype=np.float64)
    luo_eval = np.ascontiguousarray(univ.limit_up_open[eval_mask], dtype=bool)
    ldo_eval = np.ascontiguousarray(univ.limit_down_open[eval_mask], dtype=bool)
    score_eval = np.ascontiguousarray(sc_smooth[eval_mask], dtype=np.float64)
    entry_eval = np.ascontiguousarray(univ.tradable_universe[eval_mask], dtype=bool)
    adv20_eval = np.ascontiguousarray(adv_20d[eval_mask], dtype=np.float64)
    regime_eval = np.ascontiguousarray(regime_scale[eval_mask], dtype=np.float64)

    del panel_data
    gc.collect()

    specs = build_adv_cap_sensitivity_specs()
    spec_by_name = {s.name: s for s in specs}

    def _run_sim(
        spec: AdaptiveAllocatorSpec,
        *,
        score_mat: np.ndarray = score_eval,
        capital_cny: float = 1_000_000.0,
        aum_mode: AumMode = "compounding",
    ) -> dict[str, Any]:
        return simulate_closed_loop_adaptive_portfolio(
            dates_eval=eval_dates,
            open_eval=open_eval,
            close_eval=close_eval,
            traded_eval=traded_eval,
            amount_eval=amount_eval,
            vol20_eval=vol20_eval,
            limit_up_open_eval=luo_eval,
            limit_down_open_eval=ldo_eval,
            score_eval=score_mat,
            entry_eval=entry_eval,
            adv20_eval=adv20_eval,
            regime_scale_eval=regime_eval,
            sh_ret_eval=sh_ret_eval,
            ind_codes=ind_codes,
            is_star=is_star,
            cfg=cfg,
            spec=spec,
            initial_capital=capital_cny,
            aum_mode=aum_mode,
            base_slippage_bps=8.0,
            impact_coeff=IMPACT_COEFF_DEFAULT,
            enforce_star_200_lot=True,
        )

    # 1. Closed-Loop Compounding Lifecycle Evolution (1M / 5M / 10M / 30M Start)
    if verbose:
        print(
            "[AdvCapLab] [1/5] Running Closed-Loop Compounding Lifecycle Evolution (1M -> 30M start x 10 tiers)...",
            flush=True,
        )
    lifecycle_rows: list[dict[str, Any]] = []
    lifecycle_tot_1m: dict[str, pd.Series] = {}
    lifecycle_k_1m: dict[str, pd.Series] = {}
    lifecycle_nav_1m_prod: pd.Series | None = None

    for cap_cny in ADV_CAP_LIFECYCLE_CAPITALS:
        cap_m = round(cap_cny / 1_000_000.0, 1)
        for spec in specs:
            sim = _run_sim(spec, capital_cny=cap_cny, aum_mode="compounding")
            s_tot = sim["tot_ret"]
            if cap_cny == 1_000_000.0:
                lifecycle_tot_1m[spec.name] = s_tot
                lifecycle_k_1m[spec.name] = sim["target_k_series"]
                if spec.name == "aew_k30_cap25_prod":
                    lifecycle_nav_1m_prod = sim["nav_series"]

            mf = compute_perf_summary(s_tot, cfg.trading_days_per_year)
            mi = compute_perf_summary(s_tot.iloc[is_slice], cfg.trading_days_per_year) if np.any(is_slice) else {}
            mo = compute_perf_summary(s_tot.iloc[oos_slice], cfg.trading_days_per_year) if np.any(oos_slice) else {}
            lifecycle_rows.append(
                {
                    "InitCap_M": cap_m,
                    "Variant": spec.name,
                    "MinK": int(spec.min_k),
                    "Cap%": round(spec.adv_cap_pct * 100.0, 2),
                    "Gate%": round(float(spec.per_stock_adv_gate_pct or 0.0) * 100.0, 2),
                    "EndNAV_M": sim["final_nav_m"],
                    "Full_CAGR%": mf.get("CAGR%", 0.0),
                    "Full_Sharpe": mf.get("Sharpe", 0.0),
                    "Full_MDD%": mf.get("MDD%", 0.0),
                    "IS_CAGR%": mi.get("CAGR%", 0.0),
                    "OOS_CAGR%": mo.get("CAGR%", 0.0),
                    "OOS_Sharpe": mo.get("Sharpe", 0.0),
                    "OOS_MDD%": mo.get("MDD%", 0.0),
                    "Hold_Start->End": f"{sim['start_hold']:.0f}->{sim['mid_hold']:.0f}->{sim['end_hold']:.0f}",
                    "MaxHold": int(sim["max_tgt_hold"]),
                    "AnnTO": sim["ann_to"],
                    "Fill%": sim["fill_ratio_pct"],
                    "ADV_Clip%": sim["adv_clip_pct"],
                    "EffSlip_bps": sim["eff_slip_bps"],
                    "P95_ADV%": sim["p95_adv_pct"],
                    "OrdersWk": sim["orders_wk"],
                }
            )

    # 2. Year-by-Year Holding Breadth Trajectory (1M CNY Compounding Lifecycle)
    if verbose:
        print("[AdvCapLab] [2/5] Summarizing Year-by-Year Holding Expansion Trajectory (1M Lifecycle)...", flush=True)
    all_years = sorted({int(y) for y in eval_dates.year})
    yearly_holdings_rows: list[dict[str, Any]] = []
    for yr in all_years:
        yr_mask = np.asarray(eval_dates.year == yr, dtype=bool)
        nav_end_m = (
            round(float(lifecycle_nav_1m_prod.to_numpy()[yr_mask][-1]) / 1_000_000.0, 2)
            if (lifecycle_nav_1m_prod is not None and np.any(yr_mask))
            else 0.0
        )
        row_h: dict[str, Any] = {"Year": yr, "EndNAV_M_prod25": nav_end_m}
        for spec in specs:
            k_vals = lifecycle_k_1m[spec.name].to_numpy()[yr_mask]
            fin_k = k_vals[np.isfinite(k_vals)]
            row_h[spec.name] = round(float(np.mean(fin_k)), 1) if len(fin_k) > 0 else 0.0
        yearly_holdings_rows.append(row_h)

    # 3. Stationary Constant-AUM Frontier (1M / 10M / 25M / 50M / 100M CNY)
    if verbose:
        print("[AdvCapLab] [3/5] Running Constant-AUM Capacity Frontier (1M -> 100M CNY)...", flush=True)
    constant_rows: list[dict[str, Any]] = []
    const_tot_25m: dict[str, pd.Series] = {}

    for cap_cny in ADV_CAP_CONSTANT_AUMS:
        cap_m = round(cap_cny / 1_000_000.0, 1)
        for spec in specs:
            sim = _run_sim(spec, capital_cny=cap_cny, aum_mode="constant_aum")
            s_tot = sim["tot_ret"]
            if cap_cny == 25_000_000.0:
                const_tot_25m[spec.name] = s_tot
            mf = compute_perf_summary(s_tot, cfg.trading_days_per_year)
            mo = compute_perf_summary(s_tot.iloc[oos_slice], cfg.trading_days_per_year) if np.any(oos_slice) else {}
            constant_rows.append(
                {
                    "ConstAUM_M": cap_m,
                    "Variant": spec.name,
                    "MinK": int(spec.min_k),
                    "Cap%": round(spec.adv_cap_pct * 100.0, 2),
                    "AvgHold": sim["avg_tgt_hold"],
                    "EffN": sim["eff_n"],
                    "Full_CAGR%": mf.get("CAGR%", 0.0),
                    "Full_Sharpe": mf.get("Sharpe", 0.0),
                    "Full_MDD%": mf.get("MDD%", 0.0),
                    "OOS_CAGR%": mo.get("CAGR%", 0.0),
                    "OOS_Sharpe": mo.get("Sharpe", 0.0),
                    "OOS_MDD%": mo.get("MDD%", 0.0),
                    "AnnTO": sim["ann_to"],
                    "OrdersWk": sim["orders_wk"],
                    "Fill%": sim["fill_ratio_pct"],
                    "ADV_Clip%": sim["adv_clip_pct"],
                    "EffSlip_bps": sim["eff_slip_bps"],
                    "P95_ADV%": sim["p95_adv_pct"],
                }
            )

    # 4. Per-Seed Stability, Monthly Win-Rate & Max Underwater Recovery (1M Life & 25M ConstAUM)
    if verbose:
        print(f"[AdvCapLab] [4/5] Auditing {len(seed_smooths)}-seed stability on 1M Lifecycle & 25M AUM...", flush=True)
    seed_rows: list[dict[str, Any]] = []
    ref_1m = lifecycle_tot_1m["aew_k30_cap25_prod"]
    ref_25m = const_tot_25m["aew_k30_cap25_prod"]

    for reg_tag, cap_cny, a_mode, ref_s, ens_map in (
        ("1M_Lifecycle", 1_000_000.0, "compounding", ref_1m, lifecycle_tot_1m),
        ("25M_ConstAUM", 25_000_000.0, "constant_aum", ref_25m, const_tot_25m),
    ):
        for v_name in ADV_CAP_KEY_VARIANTS:
            spec = spec_by_name[v_name]
            uw = compute_monthly_and_underwater_profile(ens_map[v_name], ref_rets=ref_s)
            sf_cagr: list[float] = []
            so_cagr: list[float] = []
            so_sh: list[float] = []
            for s_sc in seed_smooths:
                sim_s = _run_sim(
                    spec,
                    score_mat=np.ascontiguousarray(s_sc[eval_mask], dtype=np.float64),
                    capital_cny=cap_cny,
                    aum_mode=a_mode,  # type: ignore[arg-type]
                )
                mf_s = compute_perf_summary(sim_s["tot_ret"], cfg.trading_days_per_year)
                mo_s = (
                    compute_perf_summary(sim_s["tot_ret"].iloc[oos_slice], cfg.trading_days_per_year)
                    if np.any(oos_slice)
                    else {}
                )
                sf_cagr.append(float(mf_s.get("CAGR%", 0.0)))
                so_cagr.append(float(mo_s.get("CAGR%", 0.0)))
                so_sh.append(float(mo_s.get("Sharpe", 0.0)))

            seed_rows.append(
                {
                    "Regime": reg_tag,
                    "Variant": v_name,
                    "Seed_Full_Mean%": round(float(np.mean(sf_cagr)), 2) if sf_cagr else 0.0,
                    "Seed_Full_Std%": round(float(np.std(sf_cagr, ddof=1)), 2) if len(sf_cagr) > 1 else 0.0,
                    "Seed_OOS_Min%": round(float(np.min(so_cagr)), 2) if so_cagr else 0.0,
                    "Seed_OOS_Max%": round(float(np.max(so_cagr)), 2) if so_cagr else 0.0,
                    "Seed_OOS_Std%": round(float(np.std(so_cagr, ddof=1)), 2) if len(so_cagr) > 1 else 0.0,
                    "Seed_OOS_Sh_Min": round(float(np.min(so_sh)), 2) if so_sh else 0.0,
                    "Monthly_Win%": uw.get("win_month_pct", 0.0),
                    "Worst_Month%": uw.get("worst_month_pct", 0.0),
                    "Max_UW_Days": uw.get("max_underwater_days", 0),
                    "Corr_vs_Prod25": uw.get("daily_corr_vs_prod", 1.0),
                }
            )

    # 5. Historical Crisis Windows & Calendar-Year Returns (1M Lifecycle + 25M Constant AUM)
    if verbose:
        print("[AdvCapLab] [5/5] Compiling Crisis Windows & Calendar-Year Returns...", flush=True)
    short_labels = {
        "aew_k30_cap05": "k30_c05",
        "aew_k30_cap08": "k30_c08",
        "aew_k30_cap10": "k30_c10",
        "aew_k30_cap15": "k30_c15",
        "aew_k30_cap25_prod": "k30_c25",
        "aew_k20_cap05": "k20_c05",
        "aew_k20_cap10": "k20_c10",
    }

    crisis_rows: list[dict[str, Any]] = []
    for tag, smap in (("1M_Life", lifecycle_tot_1m), ("25M_AUM", const_tot_25m)):
        rets_map = {short_labels[vn]: smap[vn].to_numpy(dtype=np.float64) for vn in ADV_CAP_KEY_VARIANTS}
        raw_c = compute_window_metrics(eval_dates, rets_map, windows=CRISIS_WINDOWS)
        for rr in raw_c:
            row_c: dict[str, Any] = {"Regime": tag, "Window": rr["window"], "Days": rr["days"]}
            for vn in ADV_CAP_KEY_VARIANTS:
                lb = short_labels[vn]
                row_c[f"{lb}_Ret/MDD"] = f"{rr[f'{lb}_ret']:+.1f}% / {rr[f'{lb}_mdd']:.1f}%"
            crisis_rows.append(row_c)

    yr_1m = {vn: compute_yearly_returns(lifecycle_tot_1m[vn]) for vn in ADV_CAP_KEY_VARIANTS}
    yr_25m = {vn: compute_yearly_returns(const_tot_25m[vn]) for vn in ADV_CAP_KEY_VARIANTS}
    yearly_1m_rows: list[dict[str, Any]] = []
    yearly_25m_rows: list[dict[str, Any]] = []
    for yr in all_years:
        r1: dict[str, Any] = {"Year": yr}
        r25: dict[str, Any] = {"Year": yr}
        for vn in ADV_CAP_KEY_VARIANTS:
            lb = short_labels[vn]
            r1[lb] = float(yr_1m[vn].get(yr, np.nan))
            r25[lb] = float(yr_25m[vn].get(yr, np.nan))
        yearly_1m_rows.append(r1)
        yearly_25m_rows.append(r25)

    elapsed = round(time.time() - t_start, 1)
    if verbose:
        print(f"[AdvCapLab] Completed ADV Cap Sensitivity Lab (0.5%-2.5%) in {elapsed:.1f}s.", flush=True)

    return {
        "meta": {
            "lab_name": "adv_cap_sensitivity",
            "adv_cap_pct_grid": [round(s.adv_cap_pct * 100.0, 2) for s in specs],
            "lifecycle_capitals_m": [round(c / 1_000_000.0, 1) for c in ADV_CAP_LIFECYCLE_CAPITALS],
            "constant_aums_m": [round(c / 1_000_000.0, 1) for c in ADV_CAP_CONSTANT_AUMS],
            "n_variants": len(specs),
            "n_seeds": int(cfg.n_seeds),
            "impact_coeff": IMPACT_COEFF_DEFAULT,
            "enforce_star_200_lot": True,
            "elapsed_sec": elapsed,
        },
        "lifecycle_compounding_audit": lifecycle_rows,
        "yearly_holdings_1m_lifecycle": yearly_holdings_rows,
        "constant_aum_frontier": constant_rows,
        "seed_stability_audit": seed_rows,
        "crisis_window_audit": crisis_rows,
        "yearly_returns_1m_lifecycle": yearly_1m_rows,
        "yearly_returns_25m_constant_aum": yearly_25m_rows,
    }


DECOUPLED_GATE_LIFECYCLE_CAPITALS: tuple[float, ...] = (
    1_000_000.0,
    5_000_000.0,
    10_000_000.0,
    30_000_000.0,
)
DECOUPLED_GATE_CONSTANT_AUMS: tuple[float, ...] = (
    10_000_000.0,
    25_000_000.0,
    50_000_000.0,
    100_000_000.0,
    200_000_000.0,
)
DECOUPLED_GATE_KEY_VARIANTS: tuple[str, ...] = (
    "aew_cap05_gate20",
    "aew_cap08_gate20",
    "aew_cap10_gate20",
    "aew_cap12_gate20",
    "aew_cap15_gate18_ref",
    "aew_cap25_gate30_prod",
)
DECOUPLED_GATE_IMPACT_COEFFS: tuple[tuple[str, float], ...] = (
    ("twap_025", 0.25),
    ("open30m_050", 0.50),
    ("open5m_075", 0.75),
)


def build_decoupled_adv_gate_specs() -> list[AdaptiveAllocatorSpec]:
    """Build 12 decoupled ADV-cap x per-stock liquidity-gate adaptive equal-weight specs."""
    spec_defs: tuple[tuple[str, str, float, float | None], ...] = (
        ("aew_cap05_gate20", "decoupled_gate20", 0.005, 0.020),
        ("aew_cap08_gate20", "decoupled_gate20", 0.008, 0.020),
        ("aew_cap10_gate20", "decoupled_gate20", 0.010, 0.020),
        ("aew_cap12_gate20", "decoupled_gate20", 0.012, 0.020),
        ("aew_cap08_gate18", "decoupled_gate_grid", 0.008, 0.018),
        ("aew_cap10_gate18", "decoupled_gate_grid", 0.010, 0.018),
        ("aew_cap08_gate25", "decoupled_gate_grid", 0.008, 0.025),
        ("aew_cap08_nogate", "decoupled_nogate", 0.008, None),
        ("aew_cap10_nogate", "decoupled_nogate", 0.010, None),
        ("aew_cap10_gate12_ref", "coupled_ref", 0.010, 0.012),
        ("aew_cap15_gate18_ref", "coupled_ref", 0.015, 0.018),
        ("aew_cap25_gate30_prod", "prod_baseline", 0.025, 0.030),
    )
    specs: list[AdaptiveAllocatorSpec] = []
    for name, family, cap_pct, gate_pct in spec_defs:
        gate_desc = "off" if gate_pct is None else f"{gate_pct * 100:.2f}%"
        specs.append(
            AdaptiveAllocatorSpec(
                name=name,
                family=family,
                mode="adaptive_ew",
                min_k=30,
                max_k=180,
                adv_cap_pct=cap_pct,
                sell_buffer_mult=6,
                min_hold_days=10,
                max_ind_weight=0.25,
                ema_span=20,
                max_daily_k_step=1,
                rebalance_buffer_mult=0.40,
                hold_adv_gate_relax=0.70,
                enforce_star_200_lot=True,
                per_stock_adv_gate_pct=gate_pct,
                entry_ramp_days=1,
                description=f"Adaptive EW (min_k=30, max_k=180, adv_cap={cap_pct * 100:.1f}%, gate={gate_desc})",
            )
        )
    return specs


def run_decoupled_adv_gate_lab(
    cfg: SmallCapMLConfig,
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run read-only single-pass decoupled ADV cap x per-stock liquidity gate lab."""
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
    board_arr = np.asarray(panel_data["board"], dtype=str)
    is_star = np.char.lower(board_arr) == "star"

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
            f"[DecoupledGateLab] Loading causal universe & 85 features ({all_dates[0].date()}..{all_dates[-1].date()}, "
            f"mv_pct={cfg.smallcap_mv_pct:.2f}, STAR={int(np.sum(is_star))})...",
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
    amount = np.where(traded & np.isfinite(panel_data["amount"]), panel_data["amount"].astype(np.float64), np.nan)
    adv_20d = rolling_mean(amount, 20, min_p=5)

    _, train_tgts = build_training_targets(
        open_p, ret, traded, univ.limit_up_open, univ.smallcap_pool, ind_codes, n_ind, cfg
    )

    is_full_history = len(all_dates) >= 600
    min_tr_end = 160 if is_full_history else 100
    min_obs = 60 if is_full_history else 20
    min_grps = 12 if is_full_history else 5

    if verbose:
        print(
            f"[DecoupledGateLab] Single-pass training {cfg.n_seeds}-seed right-tail ExtraTrees ensemble...",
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
    regime_scale = np.ones(len(all_dates), dtype=np.float64)
    regime_scale = np.where(frozen_liq, float(cfg.liquidity_frozen_scale), regime_scale)
    regime_scale = np.where(is_april, float(cfg.april_scale), regime_scale)
    regime_scale = np.where(effective_bear, 0.0, regime_scale)

    sh_ret_all, _, _ = build_macro_shield(all_dates, cfg)
    sh_ret_eval = sh_ret_all[eval_mask]

    open_eval = np.ascontiguousarray(open_p[eval_mask], dtype=np.float64)
    close_eval = np.ascontiguousarray(close_p[eval_mask], dtype=np.float64)
    traded_eval = np.ascontiguousarray(traded[eval_mask], dtype=bool)
    amount_eval = np.ascontiguousarray(panel_data["amount"][eval_mask], dtype=np.float64)
    vol20_eval = np.ascontiguousarray(univ.vol_20[eval_mask], dtype=np.float64)
    luo_eval = np.ascontiguousarray(univ.limit_up_open[eval_mask], dtype=bool)
    ldo_eval = np.ascontiguousarray(univ.limit_down_open[eval_mask], dtype=bool)
    score_eval = np.ascontiguousarray(sc_smooth[eval_mask], dtype=np.float64)
    entry_eval = np.ascontiguousarray(univ.tradable_universe[eval_mask], dtype=bool)
    adv20_eval = np.ascontiguousarray(adv_20d[eval_mask], dtype=np.float64)
    regime_eval = np.ascontiguousarray(regime_scale[eval_mask], dtype=np.float64)

    del panel_data
    gc.collect()

    specs = build_decoupled_adv_gate_specs()
    spec_by_name = {s.name: s for s in specs}

    def _run_sim(
        spec: AdaptiveAllocatorSpec,
        *,
        score_mat: np.ndarray = score_eval,
        capital_cny: float = 1_000_000.0,
        aum_mode: AumMode = "compounding",
        impact_coeff: float = IMPACT_COEFF_DEFAULT,
    ) -> dict[str, Any]:
        return simulate_closed_loop_adaptive_portfolio(
            dates_eval=eval_dates,
            open_eval=open_eval,
            close_eval=close_eval,
            traded_eval=traded_eval,
            amount_eval=amount_eval,
            vol20_eval=vol20_eval,
            limit_up_open_eval=luo_eval,
            limit_down_open_eval=ldo_eval,
            score_eval=score_mat,
            entry_eval=entry_eval,
            adv20_eval=adv20_eval,
            regime_scale_eval=regime_eval,
            sh_ret_eval=sh_ret_eval,
            ind_codes=ind_codes,
            is_star=is_star,
            cfg=cfg,
            spec=spec,
            initial_capital=capital_cny,
            aum_mode=aum_mode,
            base_slippage_bps=8.0,
            impact_coeff=impact_coeff,
            enforce_star_200_lot=True,
        )

    # 1. Closed-Loop Compounding Lifecycle Evolution (1M / 5M / 10M / 30M Start)
    if verbose:
        print(
            "[DecoupledGateLab] [1/5] Running Closed-Loop Compounding Lifecycle (1M -> 30M start x 12 variants)...",
            flush=True,
        )
    lifecycle_rows: list[dict[str, Any]] = []
    sim_1m_by_name: dict[str, dict[str, Any]] = {}

    for cap_cny in DECOUPLED_GATE_LIFECYCLE_CAPITALS:
        cap_m = round(cap_cny / 1_000_000.0, 1)
        for spec in specs:
            sim = _run_sim(spec, capital_cny=cap_cny, aum_mode="compounding")
            s_tot = sim["tot_ret"]
            if cap_cny == 1_000_000.0:
                sim_1m_by_name[spec.name] = sim

            mf = compute_perf_summary(s_tot, cfg.trading_days_per_year)
            mi = compute_perf_summary(s_tot.iloc[is_slice], cfg.trading_days_per_year) if np.any(is_slice) else {}
            mo = compute_perf_summary(s_tot.iloc[oos_slice], cfg.trading_days_per_year) if np.any(oos_slice) else {}
            lifecycle_rows.append(
                {
                    "InitCap_M": cap_m,
                    "Variant": spec.name,
                    "Family": spec.family,
                    "Cap%": round(spec.adv_cap_pct * 100.0, 2),
                    "Gate%": round(float(spec.per_stock_adv_gate_pct or 0.0) * 100.0, 2),
                    "EndNAV_M": sim["final_nav_m"],
                    "Full_CAGR%": mf.get("CAGR%", 0.0),
                    "Full_Sharpe": mf.get("Sharpe", 0.0),
                    "Full_MDD%": mf.get("MDD%", 0.0),
                    "IS_CAGR%": mi.get("CAGR%", 0.0),
                    "OOS_CAGR%": mo.get("CAGR%", 0.0),
                    "OOS_Sharpe": mo.get("Sharpe", 0.0),
                    "OOS_MDD%": mo.get("MDD%", 0.0),
                    "Hold_Start->End": f"{sim['start_hold']:.0f}->{sim['mid_hold']:.0f}->{sim['end_hold']:.0f}",
                    "MaxHold": int(sim["max_tgt_hold"]),
                    "AnnTO": sim["ann_to"],
                    "Fill%": sim["fill_ratio_pct"],
                    "ADV_Clip%": sim["adv_clip_pct"],
                    "EffSlip_bps": sim["eff_slip_bps"],
                    "P95_ADV%": sim["p95_adv_pct"],
                    "GateSkips": int(sim["adv_gate_skips"]),
                    "OrdersWk": sim["orders_wk"],
                }
            )

    # 2. Year-by-Year Holding Breadth Trajectory (1M CNY Compounding Lifecycle)
    if verbose:
        print(
            "[DecoupledGateLab] [2/5] Summarizing Year-by-Year Holdings Trajectory (1M Lifecycle)...",
            flush=True,
        )
    all_years = sorted({int(y) for y in eval_dates.year})
    nav_1m_prod = sim_1m_by_name["aew_cap25_gate30_prod"]["nav_series"]
    yearly_holdings_rows: list[dict[str, Any]] = []
    for yr in all_years:
        yr_mask = np.asarray(eval_dates.year == yr, dtype=bool)
        nav_end_m = (
            round(float(nav_1m_prod.to_numpy()[yr_mask][-1]) / 1_000_000.0, 2)
            if np.any(yr_mask)
            else 0.0
        )
        row_h: dict[str, Any] = {"Year": yr, "EndNAV_M_prod25": nav_end_m}
        for spec in specs:
            k_vals = sim_1m_by_name[spec.name]["target_k_series"].to_numpy()[yr_mask]
            fin_k = k_vals[np.isfinite(k_vals)]
            row_h[spec.name] = round(float(np.mean(fin_k)), 1) if len(fin_k) > 0 else 0.0
        yearly_holdings_rows.append(row_h)

    # 3. Stationary Constant-AUM Frontier (10M / 25M / 50M / 100M / 200M CNY)
    if verbose:
        print("[DecoupledGateLab] [3/5] Running Constant-AUM Capacity Frontier (10M -> 200M CNY)...", flush=True)
    constant_rows: list[dict[str, Any]] = []
    sim_25m_by_name: dict[str, dict[str, Any]] = {}
    sim_100m_by_name: dict[str, dict[str, Any]] = {}

    for cap_cny in DECOUPLED_GATE_CONSTANT_AUMS:
        cap_m = round(cap_cny / 1_000_000.0, 1)
        for spec in specs:
            sim = _run_sim(spec, capital_cny=cap_cny, aum_mode="constant_aum")
            s_tot = sim["tot_ret"]
            if cap_cny == 25_000_000.0:
                sim_25m_by_name[spec.name] = sim
            elif cap_cny == 100_000_000.0:
                sim_100m_by_name[spec.name] = sim
            mf = compute_perf_summary(s_tot, cfg.trading_days_per_year)
            mo = compute_perf_summary(s_tot.iloc[oos_slice], cfg.trading_days_per_year) if np.any(oos_slice) else {}
            constant_rows.append(
                {
                    "ConstAUM_M": cap_m,
                    "Variant": spec.name,
                    "Family": spec.family,
                    "Cap%": round(spec.adv_cap_pct * 100.0, 2),
                    "Gate%": round(float(spec.per_stock_adv_gate_pct or 0.0) * 100.0, 2),
                    "AvgHold": sim["avg_tgt_hold"],
                    "EffN": sim["eff_n"],
                    "Full_CAGR%": mf.get("CAGR%", 0.0),
                    "Full_Sharpe": mf.get("Sharpe", 0.0),
                    "Full_MDD%": mf.get("MDD%", 0.0),
                    "OOS_CAGR%": mo.get("CAGR%", 0.0),
                    "OOS_Sharpe": mo.get("Sharpe", 0.0),
                    "OOS_MDD%": mo.get("MDD%", 0.0),
                    "AnnTO": sim["ann_to"],
                    "OrdersWk": sim["orders_wk"],
                    "Fill%": sim["fill_ratio_pct"],
                    "ADV_Clip%": sim["adv_clip_pct"],
                    "EffSlip_bps": sim["eff_slip_bps"],
                    "P95_ADV%": sim["p95_adv_pct"],
                    "GateSkips": int(sim["adv_gate_skips"]),
                }
            )

    # 4. Execution Impact Stress Audit (Full-Day TWAP 0.25 vs Open-30m 0.50 vs Open-5m 0.75)
    if verbose:
        print(
            "[DecoupledGateLab] [4/5] Running Execution Impact Stress (0.25 / 0.50 / 0.75 on 1M / 25M / 100M)...",
            flush=True,
        )
    impact_stress_rows: list[dict[str, Any]] = []
    for reg_tag, cap_cny, a_mode, cache_map in (
        ("1M_Life", 1_000_000.0, "compounding", sim_1m_by_name),
        ("25M_AUM", 25_000_000.0, "constant_aum", sim_25m_by_name),
        ("100M_AUM", 100_000_000.0, "constant_aum", sim_100m_by_name),
    ):
        for v_name in DECOUPLED_GATE_KEY_VARIANTS:
            spec = spec_by_name[v_name]
            for imp_mode, imp_coeff in DECOUPLED_GATE_IMPACT_COEFFS:
                if abs(imp_coeff - IMPACT_COEFF_DEFAULT) < 1e-12 and v_name in cache_map:
                    sim = cache_map[v_name]
                else:
                    sim = _run_sim(
                        spec,
                        capital_cny=cap_cny,
                        aum_mode=a_mode,  # type: ignore[arg-type]
                        impact_coeff=imp_coeff,
                    )
                s_tot = sim["tot_ret"]
                mf = compute_perf_summary(s_tot, cfg.trading_days_per_year)
                mo = compute_perf_summary(s_tot.iloc[oos_slice], cfg.trading_days_per_year) if np.any(oos_slice) else {}
                impact_stress_rows.append(
                    {
                        "Regime": reg_tag,
                        "Variant": v_name,
                        "Cap%": round(spec.adv_cap_pct * 100.0, 2),
                        "Gate%": round(float(spec.per_stock_adv_gate_pct or 0.0) * 100.0, 2),
                        "ImpactMode": imp_mode,
                        "ImpactCoeff": imp_coeff,
                        "AvgHold": sim["avg_tgt_hold"],
                        "Full_CAGR%": mf.get("CAGR%", 0.0),
                        "Full_Sharpe": mf.get("Sharpe", 0.0),
                        "Full_MDD%": mf.get("MDD%", 0.0),
                        "OOS_CAGR%": mo.get("CAGR%", 0.0),
                        "OOS_Sharpe": mo.get("Sharpe", 0.0),
                        "OOS_MDD%": mo.get("MDD%", 0.0),
                        "EffSlip_bps": sim["eff_slip_bps"],
                        "P95_ADV%": sim["p95_adv_pct"],
                        "AnnTO": sim["ann_to"],
                    }
                )

    # 5. Per-Seed Stability, Monthly Win-Rate, Crisis Windows & Calendar-Year Returns (1M Life & 100M ConstAUM)
    if verbose:
        print(
            f"[DecoupledGateLab] [5/5] Auditing {len(seed_smooths)}-seed stability & crisis windows (1M Life & 100M AUM)...",
            flush=True,
        )
    seed_rows: list[dict[str, Any]] = []
    ref_1m = sim_1m_by_name["aew_cap25_gate30_prod"]["tot_ret"]
    ref_100m = sim_100m_by_name["aew_cap25_gate30_prod"]["tot_ret"]

    for reg_tag, cap_cny, a_mode, ref_s, cache_map in (
        ("1M_Lifecycle", 1_000_000.0, "compounding", ref_1m, sim_1m_by_name),
        ("100M_ConstAUM", 100_000_000.0, "constant_aum", ref_100m, sim_100m_by_name),
    ):
        for v_name in DECOUPLED_GATE_KEY_VARIANTS:
            spec = spec_by_name[v_name]
            uw = compute_monthly_and_underwater_profile(cache_map[v_name]["tot_ret"], ref_rets=ref_s)
            sf_cagr: list[float] = []
            so_cagr: list[float] = []
            so_sh: list[float] = []
            for s_sc in seed_smooths:
                sim_s = _run_sim(
                    spec,
                    score_mat=np.ascontiguousarray(s_sc[eval_mask], dtype=np.float64),
                    capital_cny=cap_cny,
                    aum_mode=a_mode,  # type: ignore[arg-type]
                )
                mf_s = compute_perf_summary(sim_s["tot_ret"], cfg.trading_days_per_year)
                mo_s = (
                    compute_perf_summary(sim_s["tot_ret"].iloc[oos_slice], cfg.trading_days_per_year)
                    if np.any(oos_slice)
                    else {}
                )
                sf_cagr.append(float(mf_s.get("CAGR%", 0.0)))
                so_cagr.append(float(mo_s.get("CAGR%", 0.0)))
                so_sh.append(float(mo_s.get("Sharpe", 0.0)))

            seed_rows.append(
                {
                    "Regime": reg_tag,
                    "Variant": v_name,
                    "Seed_Full_Mean%": round(float(np.mean(sf_cagr)), 2) if sf_cagr else 0.0,
                    "Seed_Full_Std%": round(float(np.std(sf_cagr, ddof=1)), 2) if len(sf_cagr) > 1 else 0.0,
                    "Seed_OOS_Min%": round(float(np.min(so_cagr)), 2) if so_cagr else 0.0,
                    "Seed_OOS_Max%": round(float(np.max(so_cagr)), 2) if so_cagr else 0.0,
                    "Seed_OOS_Std%": round(float(np.std(so_cagr, ddof=1)), 2) if len(so_cagr) > 1 else 0.0,
                    "Seed_OOS_Sh_Min": round(float(np.min(so_sh)), 2) if so_sh else 0.0,
                    "Monthly_Win%": uw.get("win_month_pct", 0.0),
                    "Worst_Month%": uw.get("worst_month_pct", 0.0),
                    "Max_UW_Days": uw.get("max_underwater_days", 0),
                    "Corr_vs_Prod25": uw.get("daily_corr_vs_prod", 1.0),
                }
            )

    short_labels = {
        "aew_cap05_gate20": "c05_g20",
        "aew_cap08_gate20": "c08_g20",
        "aew_cap10_gate20": "c10_g20",
        "aew_cap12_gate20": "c12_g20",
        "aew_cap15_gate18_ref": "c15_g18",
        "aew_cap25_gate30_prod": "c25_g30",
    }

    crisis_rows: list[dict[str, Any]] = []
    for tag, cmap in (("1M_Life", sim_1m_by_name), ("100M_AUM", sim_100m_by_name)):
        rets_map = {short_labels[vn]: cmap[vn]["tot_ret"].to_numpy(dtype=np.float64) for vn in DECOUPLED_GATE_KEY_VARIANTS}
        raw_c = compute_window_metrics(eval_dates, rets_map, windows=CRISIS_WINDOWS)
        for rr in raw_c:
            row_c: dict[str, Any] = {"Regime": tag, "Window": rr["window"], "Days": rr["days"]}
            for vn in DECOUPLED_GATE_KEY_VARIANTS:
                lb = short_labels[vn]
                row_c[f"{lb}_Ret/MDD"] = f"{rr[f'{lb}_ret']:+.1f}% / {rr[f'{lb}_mdd']:.1f}%"
            crisis_rows.append(row_c)

    yr_1m = {vn: compute_yearly_returns(sim_1m_by_name[vn]["tot_ret"]) for vn in DECOUPLED_GATE_KEY_VARIANTS}
    yr_100m = {vn: compute_yearly_returns(sim_100m_by_name[vn]["tot_ret"]) for vn in DECOUPLED_GATE_KEY_VARIANTS}
    yearly_1m_rows: list[dict[str, Any]] = []
    yearly_100m_rows: list[dict[str, Any]] = []
    for yr in all_years:
        r1: dict[str, Any] = {"Year": yr}
        r100: dict[str, Any] = {"Year": yr}
        for vn in DECOUPLED_GATE_KEY_VARIANTS:
            lb = short_labels[vn]
            r1[lb] = float(yr_1m[vn].get(yr, np.nan))
            r100[lb] = float(yr_100m[vn].get(yr, np.nan))
        yearly_1m_rows.append(r1)
        yearly_100m_rows.append(r100)

    elapsed = round(time.time() - t_start, 1)
    if verbose:
        print(f"[DecoupledGateLab] Completed Decoupled ADV Cap x Gate Lab in {elapsed:.1f}s.", flush=True)

    return {
        "meta": {
            "lab_name": "decoupled_adv_gate",
            "n_variants": len(specs),
            "n_seeds": int(cfg.n_seeds),
            "impact_coeffs": [c for _, c in DECOUPLED_GATE_IMPACT_COEFFS],
            "enforce_star_200_lot": True,
            "elapsed_sec": elapsed,
        },
        "lifecycle_compounding_audit": lifecycle_rows,
        "yearly_holdings_1m_lifecycle": yearly_holdings_rows,
        "constant_aum_frontier": constant_rows,
        "execution_impact_stress": impact_stress_rows,
        "seed_stability_audit": seed_rows,
        "crisis_window_audit": crisis_rows,
        "yearly_returns_1m_lifecycle": yearly_1m_rows,
        "yearly_returns_100m_constant_aum": yearly_100m_rows,
    }


