"""Production lifecycle liquidity-adaptive pure equal-weight portfolio allocator.

Implements the validated `adaptive_equal_weight` production engine (`min_k=30`,
`max_k=180`, `adv_cap_pct=0.8%`, `stock_adv_gate_pct=0.0` / nogate relying on the 20M CNY
base pool liquidity floor and 5% execution ADV cap, while still supporting optional per-stock
gates with `70%` hold hysteresis, `sell_buffer_k = 6 * K_t`, `min_hold_days=10`,
`max_ind_weight=25%`, dynamic `rebalance_buffer = 0.40 / K_t`, and A-share STAR board
`688/689` >= 200-share lot rules).

All core helpers are shared between full-history closed-loop backtests and live daily
signal generation (`generate_daily_signals.py`) so simulation and production align bit-for-bit.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from myquant.equities.macro_shield import overlay_idle_cash_with_etf


def _extract_six_digit_code(symbol: str) -> str:
    s = str(symbol).strip().upper()
    if "." in s:
        left, right = s.split(".", 1)
        return right if left in {"SHSE", "SZSE", "BSE"} else left
    if len(s) > 2 and s[:2] in {"SH", "SZ", "BJ"}:
        return s[2:]
    return s


def is_star_board_symbol(symbol: str) -> bool:
    """Return True if `symbol` belongs to the SSE STAR Market (`688xxx` / `689xxx`)."""
    return _extract_six_digit_code(symbol).startswith(("688", "689"))


def min_order_shares_for_symbol(symbol: str, *, enforce_star_200_lot: bool = True) -> int:
    """Return minimum legal initial order shares (200 for STAR, 100 for Main/ChiNext/ETF)."""
    if enforce_star_200_lot and is_star_board_symbol(symbol):
        return 200
    return 100


def round_a_share_order_shares(
    raw_shares: float,
    *,
    is_star: bool = False,
    is_full_exit: bool = False,
    enforce_star_200_lot: bool = True,
) -> int:
    """Round desired share count according to A-share board lot rules.

    - Full exit (`is_full_exit=True`): sells all shares cleanly, permitting odd-lot closeouts.
    - STAR (`688/689` when `enforce_star_200_lot=True`): minimum 200 shares per buy or partial
      sell order, with 1-share increments above 200.
    - Main / ChiNext / ETF: multiples of 100 shares.
    """
    if not math.isfinite(raw_shares) or raw_shares <= 0.0:
        return 0
    if is_full_exit:
        return max(0, int(round(raw_shares)))
    if enforce_star_200_lot and is_star:
        qty = int(math.floor(raw_shares + 1e-9))
        return qty if qty >= 200 else 0
    qty = int(math.floor((raw_shares + 1e-9) / 100.0)) * 100
    return qty if qty >= 100 else 0


def compute_dynamic_rebalance_buffer(
    target_k: int,
    *,
    buffer_mult: float = 0.40,
    min_k: int = 30,
) -> float:
    """Compute breadth-scaled no-trade weight drift deadband (`buffer_mult / max(target_k, min_k)`)."""
    denom = max(int(target_k), int(min_k), 1)
    return float(buffer_mult) / float(denom)


@dataclass
class AdaptiveEqualWeightState:
    """Causal rolling state carried across trading days by the adaptive equal-weight allocator."""

    held_age: dict[int, int]
    smoothed_adv_p25: float = 0.0
    smoothed_k: float = 30.0
    current_k: int = 30
    initialized: bool = False

    @classmethod
    def create(cls, min_k: int = 30) -> AdaptiveEqualWeightState:
        return cls(
            held_age={},
            smoothed_adv_p25=0.0,
            smoothed_k=float(min_k),
            current_k=int(min_k),
            initialized=False,
        )


def compute_causal_adv_p25_ema(
    score_mat: np.ndarray,
    entry_mask: np.ndarray,
    adv20_mat: np.ndarray,
    *,
    min_k: int = 30,
    ema_span: int = 20,
) -> float:
    """Warm up the causal 20-day EMA of top-candidate 25th-percentile 20d turnover (`ADV20`).

    Pass rows strictly prior to the current signal day (`[:-1]`) when seeding a single-step
    live call so `step_adaptive_equal_weight` applies the current day's EMA update once.
    """
    n_t = min(score_mat.shape[0], entry_mask.shape[0], adv20_mat.shape[0])
    if n_t <= 0:
        return 0.0
    alpha_ema = 2.0 / float(max(ema_span, 2) + 1)
    top_cap_n = max(60, int(min_k) * 2)
    smoothed = 0.0

    for t in range(n_t):
        sc = score_mat[t]
        valid = entry_mask[t] & np.isfinite(sc)
        cands = np.flatnonzero(valid)
        if len(cands) < max(5, min(int(min_k), 10)):
            continue
        order = cands[np.argsort(-sc[cands])]
        top_ref_n = min(len(order), top_cap_n)
        adv_top = adv20_mat[t, order[:top_ref_n]]
        adv_valid = adv_top[np.isfinite(adv_top) & (adv_top > 0.0)]
        adv_p25_now = float(np.percentile(adv_valid, 25)) if len(adv_valid) > 0 else 25_000_000.0
        if smoothed <= 0.0:
            smoothed = adv_p25_now
        else:
            smoothed = (1.0 - alpha_ema) * smoothed + alpha_ema * adv_p25_now
    return smoothed


def step_adaptive_equal_weight(
    state: AdaptiveEqualWeightState,
    score_row: np.ndarray,
    entry_row: np.ndarray,
    close_row: np.ndarray,
    adv20_row: np.ndarray,
    ind_codes: np.ndarray,
    is_star: np.ndarray,
    *,
    capital_cny: float,
    regime_scale: float = 1.0,
    min_k: int = 30,
    max_k: int = 180,
    adv_cap_pct: float = 0.008,
    stock_adv_gate_pct: float | None = 0.0,
    hold_adv_relax: float = 0.70,
    sell_buffer_mult: int = 6,
    min_hold_days: int = 10,
    max_ind_weight: float = 0.25,
    ema_span: int = 20,
    max_daily_k_step: int = 1,
    rebalance_buffer_mult: float = 0.40,
    enforce_star_200_lot: bool = True,
    increment_hold_age: bool = True,
    use_ema_k: bool = True,
) -> tuple[np.ndarray, float, int]:
    """Compute one day's strictly causal target weights, dynamic buffer, and target breadth `K_t`.

    Returns:
        `(target_weights, dynamic_rebalance_buffer, effective_target_k)` where `target_weights`
        is already scaled by `regime_scale`.
    """
    n_s = len(score_row)
    if increment_hold_age:
        for i in list(state.held_age.keys()):
            state.held_age[i] += 1

    valid = np.asarray(entry_row, dtype=bool) & np.isfinite(score_row)
    cands = np.flatnonzero(valid)
    min_needed = max(5, min(int(min_k), 10))
    if len(cands) < min_needed:
        state.held_age = {}
        return (
            np.zeros(n_s, dtype=np.float64),
            compute_dynamic_rebalance_buffer(min_k, buffer_mult=rebalance_buffer_mult, min_k=min_k),
            int(min_k),
        )

    order = cands[np.argsort(-score_row[cands])]
    rank_of = {int(idx): r + 1 for r, idx in enumerate(order)}

    # Update smooth causal liquidity reference on the top candidate slice
    cap_safe = max(float(capital_cny), 100_000.0)
    top_ref_n = min(len(order), max(60, int(min_k) * 2))
    adv_top = adv20_row[order[:top_ref_n]]
    adv_top_valid = adv_top[np.isfinite(adv_top) & (adv_top > 0.0)]
    adv_p25_now = float(np.percentile(adv_top_valid, 25)) if len(adv_top_valid) > 0 else 25_000_000.0

    alpha_ema = 2.0 / float(max(int(ema_span), 2) + 1)
    if state.smoothed_adv_p25 <= 0.0:
        state.smoothed_adv_p25 = adv_p25_now
    else:
        state.smoothed_adv_p25 = (1.0 - alpha_ema) * state.smoothed_adv_p25 + alpha_ema * adv_p25_now

    raw_k = cap_safe / max(float(adv_cap_pct) * state.smoothed_adv_p25, 1.0)
    raw_k_clipped = float(np.clip(raw_k, float(min_k), float(max_k)))
    if not state.initialized:
        state.smoothed_k = raw_k_clipped
        target_k = int(np.clip(round(raw_k_clipped), int(min_k), int(max_k)))
        state.initialized = True
    else:
        if use_ema_k:
            state.smoothed_k = (1.0 - alpha_ema) * state.smoothed_k + alpha_ema * raw_k_clipped
            desired_k = int(np.clip(round(state.smoothed_k), int(min_k), int(max_k)))
        else:
            state.smoothed_k = raw_k_clipped
            desired_k = int(np.clip(round(raw_k_clipped), int(min_k), int(max_k)))
        step = max(1, int(max_daily_k_step))
        if desired_k > state.current_k + step:
            target_k = state.current_k + step
        elif desired_k < state.current_k - step:
            target_k = state.current_k - step
        else:
            target_k = desired_k
    state.current_k = target_k

    target_k = min(target_k, len(order))
    sell_buf_k = max(target_k, int(sell_buffer_mult * target_k))
    max_per_ind = max(1, int(np.floor(target_k * float(max_ind_weight) + 1e-9)))
    est_slot_w = 1.0 / float(max(target_k, 1))
    slot_notional = cap_safe * est_slot_w

    min_shares = np.where(is_star, 200.0, 100.0) if enforce_star_200_lot else np.full(n_s, 100.0, dtype=np.float64)
    safe_px = np.where(np.isfinite(close_row) & (close_row > 0.0), close_row, 10.0)
    min_lot_weight = (min_shares * safe_px) / cap_safe

    use_adv_gate = stock_adv_gate_pct is not None and float(stock_adv_gate_pct) > 0.0
    entry_adv_floor = (slot_notional / float(stock_adv_gate_pct)) if use_adv_gate else 0.0
    hold_adv_floor = entry_adv_floor * float(hold_adv_relax) if use_adv_gate else 0.0

    selected: list[int] = []
    ind_cnt: dict[int, int] = {}

    kept = [
        i
        for i, age in state.held_age.items()
        if i in rank_of
        and (rank_of[i] <= sell_buf_k or age < int(min_hold_days))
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
        if use_adv_gate:
            adv_i = float(adv20_row[i]) if np.isfinite(adv20_row[i]) else 0.0
            if adv_i < entry_adv_floor:
                continue
        if min_lot_weight[i] > est_slot_w * 1.05:
            continue
        g = int(ind_codes[i])
        if ind_cnt.get(g, 0) >= max_per_ind:
            continue
        selected.append(i)
        sel_set.add(i)
        ind_cnt[g] = ind_cnt.get(g, 0) + 1

    if len(selected) < target_k:
        min_fill = target_k if not use_adv_gate else min(target_k, max(int(min_k), int(round(0.75 * target_k))))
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
    dyn_buf = compute_dynamic_rebalance_buffer(
        len(selected) if selected else target_k,
        buffer_mult=rebalance_buffer_mult,
        min_k=min_k,
    )
    eff_k = int(len(selected) if selected else target_k)
    return w_unscaled * float(regime_scale), dyn_buf, eff_k


def build_adaptive_equal_weight_weights(
    score: np.ndarray,
    entry_mask: np.ndarray,
    close: np.ndarray,
    adv20: np.ndarray,
    sw_l1: np.ndarray,
    *,
    is_star: np.ndarray | None = None,
    capital_cny: float | np.ndarray = 1_000_000.0,
    risk_budget: np.ndarray | None = None,
    min_k: int = 30,
    max_k: int = 180,
    adv_cap_pct: float = 0.008,
    stock_adv_gate_pct: float | None = 0.0,
    hold_adv_relax: float = 0.70,
    sell_buffer_mult: int = 6,
    min_hold_days: int = 10,
    max_ind_weight: float = 0.25,
    ema_span: int = 20,
    max_daily_k_step: int = 1,
    rebalance_buffer_mult: float = 0.40,
    enforce_star_200_lot: bool = True,
    rebalance_every_days: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal daily adaptive equal-weight targets over a history matrix."""
    n_t, n_s = score.shape
    w_out = np.zeros((n_t, n_s), dtype=np.float64)
    k_out = np.full(n_t, int(min_k), dtype=np.int64)
    buf_out = np.full(n_t, compute_dynamic_rebalance_buffer(min_k, buffer_mult=rebalance_buffer_mult, min_k=min_k))

    groups = np.where(sw_l1 == "", "_OTHER", sw_l1)
    _, ind_codes = np.unique(groups, return_inverse=True)
    star_arr = np.zeros(n_s, dtype=bool) if is_star is None else np.asarray(is_star, dtype=bool)
    budgets = np.ones(n_t, dtype=np.float64) if risk_budget is None else np.asarray(risk_budget, dtype=np.float64)

    if np.ndim(capital_cny) == 0:
        cap_series = np.full(n_t, float(capital_cny), dtype=np.float64)
    else:
        cap_series = np.asarray(capital_cny, dtype=np.float64)

    rebal_every = max(1, int(rebalance_every_days))
    state = AdaptiveEqualWeightState.create(min_k=min_k)
    last_w = np.zeros(n_s, dtype=np.float64)
    last_k = int(min_k)
    last_rebal_budget = -1.0
    for t in range(n_t):
        b_t = float(budgets[t])
        is_rebal = (
            (rebal_every <= 1)
            or (t == 0)
            or ((t % rebal_every) == 0)
            or (abs(b_t - last_rebal_budget) > 0.08)
            or (float(np.sum(last_w)) <= 1e-6 and b_t > 1e-6)
        )
        if is_rebal:
            w_t, buf_t, k_t = step_adaptive_equal_weight(
                state,
                score[t],
                entry_mask[t],
                close[t],
                adv20[t],
                ind_codes,
                star_arr,
                capital_cny=float(cap_series[t]),
                regime_scale=b_t,
                min_k=min_k,
                max_k=max_k,
                adv_cap_pct=adv_cap_pct,
                stock_adv_gate_pct=stock_adv_gate_pct,
                hold_adv_relax=hold_adv_relax,
                sell_buffer_mult=sell_buffer_mult,
                min_hold_days=min_hold_days,
                max_ind_weight=max_ind_weight,
                ema_span=ema_span,
                max_daily_k_step=max_daily_k_step,
                rebalance_buffer_mult=rebalance_buffer_mult,
                enforce_star_200_lot=enforce_star_200_lot,
            )
            last_w = w_t
            last_k = k_t
            last_rebal_budget = b_t
            w_out[t] = w_t
            k_out[t] = k_t
            buf_out[t] = buf_t
        else:
            state.held_age = {i: age + 1 for i, age in state.held_age.items()}
            w_out[t] = last_w
            k_out[t] = last_k
            buf_out[t] = 1.0

    return w_out, k_out, buf_out


def select_single_step_adaptive_equal_weight(
    score_row: np.ndarray,
    tradable_row: np.ndarray,
    close_row: np.ndarray,
    adv20_row: np.ndarray,
    symbols: list[str],
    sw_l1: np.ndarray,
    current_hold_days: dict[str, int],
    *,
    capital_cny: float,
    regime_scale: float = 1.0,
    is_star: np.ndarray | None = None,
    prev_k: int | None = None,
    smoothed_adv_p25: float | None = None,
    smoothed_k: float | None = None,
    min_k: int = 30,
    max_k: int = 180,
    adv_cap_pct: float = 0.008,
    stock_adv_gate_pct: float | None = 0.0,
    hold_adv_relax: float = 0.70,
    sell_buffer_mult: int = 6,
    min_hold_days: int = 10,
    max_ind_weight: float = 0.25,
    ema_span: int = 20,
    max_daily_k_step: int = 1,
    rebalance_buffer_mult: float = 0.40,
    enforce_star_200_lot: bool = True,
) -> tuple[np.ndarray, float, int]:
    """Single-step live adaptive equal-weight selector seeded from real account holdings and NAV.

    When seeded with exact prior-day state (`prev_k`, `smoothed_adv_p25`, `smoothed_k`) and
    `current_hold_days` already incremented for day `t` (live account `hold_days >= 1`),
    reproduces `build_adaptive_equal_weight_weights` bit-for-bit. When `smoothed_k` is None
    (stateless live account execution), computes `desired_k` from the EMA-smoothed `adv_p25`
    and steps smoothly by at most `±max_daily_k_step` around `prev_k`.
    """
    n_s = len(symbols)
    groups = np.where(sw_l1 == "", "_OTHER", sw_l1)
    _, ind_codes = np.unique(groups, return_inverse=True)
    star_arr = (
        np.array([is_star_board_symbol(s) for s in symbols], dtype=bool)
        if is_star is None
        else np.asarray(is_star, dtype=bool)
    )

    sym_to_idx = {s: idx for idx, s in enumerate(symbols)}
    state = AdaptiveEqualWeightState.create(min_k=min_k)
    for sym, age in current_hold_days.items():
        idx = sym_to_idx.get(str(sym).strip())
        if idx is not None:
            state.held_age[idx] = max(1, int(age))

    if smoothed_adv_p25 is not None and math.isfinite(smoothed_adv_p25) and float(smoothed_adv_p25) > 0.0:
        state.smoothed_adv_p25 = float(smoothed_adv_p25)

    use_ema_k = False
    if prev_k is not None and int(prev_k) > 0:
        state.current_k = int(np.clip(int(prev_k), int(min_k), int(max_k)))
        state.initialized = True
        if smoothed_k is not None and math.isfinite(smoothed_k) and float(smoothed_k) > 0.0:
            state.smoothed_k = float(smoothed_k)
            use_ema_k = True

    return step_adaptive_equal_weight(
        state,
        np.asarray(score_row, dtype=np.float64),
        np.asarray(tradable_row, dtype=bool),
        np.asarray(close_row, dtype=np.float64),
        np.asarray(adv20_row, dtype=np.float64),
        ind_codes,
        star_arr,
        capital_cny=float(capital_cny),
        regime_scale=float(regime_scale),
        min_k=min_k,
        max_k=max_k,
        adv_cap_pct=adv_cap_pct,
        stock_adv_gate_pct=stock_adv_gate_pct,
        hold_adv_relax=hold_adv_relax,
        sell_buffer_mult=sell_buffer_mult,
        min_hold_days=min_hold_days,
        max_ind_weight=max_ind_weight,
        ema_span=ema_span,
        max_daily_k_step=max_daily_k_step,
        rebalance_buffer_mult=rebalance_buffer_mult,
        enforce_star_200_lot=enforce_star_200_lot,
        increment_hold_age=False,
        use_ema_k=use_ema_k,
    )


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
    raw_px: np.ndarray | None = None,
) -> tuple[np.ndarray, int, int]:
    """Apply realistic A-share execution constraints including STAR 200-share minimum lot rules.

    When `raw_px` (unadjusted CNY/share) is provided, board-lot quantization (100 shares Main/ChiNext,
    200 shares STAR) is performed in real-share space while returning continuous split-adjusted units,
    making execution 100% invariant to backward `qfq` price rescaling.
    """
    target = raw_target_units.copy()

    # Scale factor converting continuous qfq units to real-CNY shares: real_shares = qfq_units / lot_scale
    if raw_px is not None:
        valid_scale = np.isfinite(raw_px) & (raw_px > 0.0) & np.isfinite(exec_px) & (exec_px > 0.0)
        lot_scale = np.where(
            valid_scale,
            np.clip(
                np.where(valid_scale, raw_px, 1.0) / np.where(valid_scale, exec_px, 1.0),
                0.01,
                1000.0,
            ),
            1.0,
        )
    else:
        lot_scale = np.ones_like(exec_px, dtype=np.float64)

    def _round_non_star(qfq_delta: np.ndarray) -> np.ndarray:
        real_d = qfq_delta / lot_scale
        return np.floor(real_d / 100.0) * 100.0 * lot_scale

    def _round_star(qfq_delta: np.ndarray) -> np.ndarray:
        real_d = np.floor(qfq_delta / lot_scale)
        return np.where(real_d >= 200.0, real_d, 0.0) * lot_scale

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

        non_star = ~is_star
        buy_ns = is_buy & non_star
        if np.any(buy_ns):
            target = np.where(buy_ns, prev_units + _round_non_star(target - prev_units), target)
        psell_ns = is_partial_sell & non_star
        if np.any(psell_ns):
            target = np.where(psell_ns, prev_units - _round_non_star(prev_units - target), target)

        buy_st = is_buy & is_star
        if np.any(buy_st):
            target = np.where(buy_st, prev_units + _round_star(target - prev_units), target)
        psell_st = is_partial_sell & is_star
        if np.any(psell_st):
            target = np.where(psell_st, prev_units - _round_star(prev_units - target), target)
    else:
        is_buy = (target > prev_units) & (target > 0.0)
        is_partial_sell = (target < prev_units) & (target > 0.0)
        if np.any(is_buy):
            target = np.where(is_buy, prev_units + _round_non_star(target - prev_units), target)
        if np.any(is_partial_sell):
            target = np.where(is_partial_sell, prev_units - _round_non_star(prev_units - target), target)

    # 3. ADV capacity cap + track exact clipping count
    desired_delta_notional = np.abs(target - prev_units) * exec_px
    sig_mask = (desired_delta_notional > 1000.0) & np.isfinite(amount_t) & (amount_t > 0.0)
    n_sig_orders = int(np.sum(sig_mask))

    max_notional = max_adv_pct * np.where(np.isfinite(amount_t) & (amount_t > 0.0), amount_t, 0.0)
    n_clipped = int(np.sum(sig_mask & (desired_delta_notional > max_notional + 1e-6)))

    valid_px = exec_px > 0.0
    max_delta_raw = np.where(valid_px, max_notional / np.where(valid_px, exec_px, 1.0), 0.0)
    if enforce_star_200_lot:
        max_delta = np.where(is_star, _round_star(max_delta_raw), _round_non_star(max_delta_raw))
    else:
        max_delta = _round_non_star(max_delta_raw)

    delta = target - prev_units
    clipped_delta = np.clip(delta, -max_delta, max_delta)
    if enforce_star_200_lot:
        prev_real_shares = prev_units / lot_scale
        full_exit_odd_star = (
            is_star
            & (target == 0.0)
            & (prev_units > 0.0)
            & (prev_real_shares < 200.0)
            & (prev_units <= max_delta_raw)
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
                    scaled_buy = np.where(is_star, _round_star(scaled_raw), _round_non_star(scaled_raw))
                else:
                    scaled_buy = _round_non_star(scaled_raw)
                target = np.where(buy_delta > 0.0, prev_units + scaled_buy, target)

    return target, n_sig_orders, n_clipped


def simulate_adaptive_equal_weight_backtest(
    *,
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
    sw_l1: np.ndarray,
    is_star: np.ndarray,
    initial_capital: float = 1_000_000.0,
    min_k: int = 30,
    max_k: int = 180,
    adv_cap_pct: float = 0.008,
    stock_adv_gate_pct: float | None = 0.0,
    hold_adv_relax: float = 0.70,
    sell_buffer_mult: int = 6,
    min_hold_days: int = 10,
    max_ind_weight: float = 0.25,
    ema_span: int = 20,
    max_daily_k_step: int = 1,
    rebalance_buffer_mult: float = 0.40,
    enforce_star_200_lot: bool = True,
    max_adv_pct: float = 0.05,
    commission_bps: float = 2.5,
    slippage_bps: float = 8.0,
    stamp_duty_bps: float = 5.0,
    shield_cost_bps: float = 5.0,
    impact_coeff: float = 0.0,
    open_window_adv_frac: float = 1.0,
    exec_adv_eval: np.ndarray | None = None,
    raw_price_eval: np.ndarray | None = None,
    sh_on_eval: np.ndarray | None = None,
    sh_intra_eval: np.ndarray | None = None,
    sync_held_age_to_executed: bool = True,
    rebalance_every_days: int = 1,
    trading_days_per_year: int = 242,
) -> dict[str, Any]:
    """Run closed-loop daily next-open A-share simulation with live compounded NAV feedback."""
    n_t, n_s = close_eval.shape
    groups = np.where(sw_l1 == "", "_OTHER", sw_l1)
    _, ind_codes = np.unique(groups, return_inverse=True)
    star_arr = np.asarray(is_star, dtype=bool)
    use_aligned_shield = (sh_on_eval is not None) and (sh_intra_eval is not None)
    adv_for_exec = exec_adv_eval if exec_adv_eval is not None else amount_eval
    adv_win_frac = max(float(open_window_adv_frac), 0.01)

    equity_weights = np.zeros((n_t, n_s), dtype=np.float64)
    eq_ret = np.zeros(n_t, dtype=np.float64)
    eq_lev = np.zeros(n_t, dtype=np.float64)
    eq_open_lev = np.zeros(n_t, dtype=np.float64)
    tot_ret_aligned = np.zeros(n_t, dtype=np.float64)
    target_k_arr = np.full(n_t, int(min_k), dtype=np.int64)
    rebalance_buffer_arr = np.full(
        n_t,
        compute_dynamic_rebalance_buffer(min_k, buffer_mult=rebalance_buffer_mult, min_k=min_k),
        dtype=np.float64,
    )
    turnover_arr = np.zeros(n_t, dtype=np.float64)

    prev_units = np.zeros(n_s, dtype=np.float64)
    prev_close = np.zeros(n_s, dtype=np.float64)
    prev_eq_capital = float(initial_capital)
    total_nav = float(initial_capital)
    prev_sh_w = 1.0

    one_way_fixed = (float(commission_bps) + float(slippage_bps)) * 1e-4
    stamp_rate = float(stamp_duty_bps) * 1e-4
    sh_cost_rate = float(shield_cost_bps) * 1e-4

    rebal_every = max(1, int(rebalance_every_days))
    state = AdaptiveEqualWeightState.create(min_k=min_k)
    actual_held_age: dict[int, int] = {}
    pending_w = np.zeros(n_s, dtype=np.float64)
    pending_buf = compute_dynamic_rebalance_buffer(min_k, buffer_mult=rebalance_buffer_mult, min_k=min_k)
    prev_pending_lev = 0.0
    last_rebal_scale = -1.0
    last_k = int(min_k)
    total_executed_orders = 0
    total_sig_orders = 0
    total_clipped_orders = 0

    for t in range(n_t):
        close_t = close_eval[t]
        open_t = open_eval[t]
        traded_t = traded_eval[t]
        safe_close_t = np.where(np.isfinite(close_t) & (close_t > 0.0), close_t, prev_close if t > 0 else 0.0)
        fallback_open = prev_close if t > 0 else safe_close_t
        fallback_open = np.where(fallback_open > 0.0, fallback_open, safe_close_t)
        safe_open_t = np.where(traded_t & np.isfinite(open_t) & (open_t > 0.0), open_t, fallback_open)
        raw_px_t = raw_price_eval[t] if raw_price_eval is not None else None

        if t == 0:
            new_units = np.zeros(n_s, dtype=np.float64)
            net_eq_cap = prev_eq_capital
            open_lev_t = 0.0
            traded_notional = 0.0
            eq_ret_t = 0.0
            eq_lev_t = 0.0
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
                    adv_for_exec[t],
                    star_arr,
                    rebalance_buffer=pending_buf,
                    max_adv_pct=max_adv_pct,
                    enforce_star_200_lot=enforce_star_200_lot,
                    raw_px=raw_px_t,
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

            impact_cost = 0.0
            if impact_coeff > 0.0 and np.any(nz_mask):
                nz_idx = np.flatnonzero(nz_mask)
                tr_n = abs_delta_notional[nz_idx]
                amt_n = np.where(
                    np.isfinite(adv_for_exec[t, nz_idx]) & (adv_for_exec[t, nz_idx] > 0.0),
                    adv_for_exec[t, nz_idx],
                    20_000_000.0,
                )
                vol_n = np.where(
                    np.isfinite(vol20_eval[t, nz_idx]) & (vol20_eval[t, nz_idx] > 0.0),
                    np.clip(vol20_eval[t, nz_idx], 0.01, 0.09),
                    0.03,
                )
                part = np.clip(tr_n / np.maximum(amt_n * adv_win_frac, 1.0), 0.0, 0.50)
                impact_cost = float(np.sum(tr_n * (float(impact_coeff) * vol_n * np.sqrt(part))))

            cost = traded_notional * one_way_fixed + sell_notional * stamp_rate + impact_cost
            intraday_pnl = float(np.dot(new_units, safe_close_t - safe_open_t))
            gross_pnl = overnight_pnl + intraday_pnl
            net_eq_cap = max(prev_eq_capital + gross_pnl - cost, 0.0)
            eq_ret_t = ((net_eq_cap - prev_eq_capital) / prev_eq_capital) if prev_eq_capital > 0.0 else 0.0

            open_notional = float(np.sum(np.abs(new_units * safe_open_t)))
            open_lev_t = (open_notional / cap_at_open) if cap_at_open > 0.0 else 0.0
            nominal_t = float(np.sum(np.abs(new_units * safe_close_t)))
            eq_lev_t = (nominal_t / net_eq_cap) if net_eq_cap > 0.0 else 0.0

        sh_w_t = float(np.clip(1.0 - open_lev_t, 0.0, 1.0))
        sh_turn_cost = abs(sh_w_t - prev_sh_w) * sh_cost_rate
        if use_aligned_shield:
            assert sh_on_eval is not None and sh_intra_eval is not None
            sh_contrib_t = prev_sh_w * float(sh_on_eval[t]) + sh_w_t * float(sh_intra_eval[t]) - sh_turn_cost
        else:
            sh_contrib_t = sh_w_t * float(sh_ret_eval[t]) - sh_turn_cost
        tot_ret_t = eq_ret_t + sh_contrib_t
        prev_sh_w = sh_w_t

        eq_ret[t] = eq_ret_t
        eq_lev[t] = eq_lev_t
        eq_open_lev[t] = open_lev_t
        tot_ret_aligned[t] = tot_ret_t
        turnover_arr[t] = (traded_notional / prev_eq_capital) if prev_eq_capital > 0.0 else 0.0
        total_nav = max(total_nav * (1.0 + tot_ret_t), 0.0)

        if float(np.sum(new_units)) <= 1e-6:
            prev_eq_capital = total_nav
        else:
            shield_cash_pnl = prev_eq_capital * sh_contrib_t
            prev_eq_capital = max(net_eq_cap + shield_cash_pnl, 0.0)

        live_aum_for_signal = prev_eq_capital

        if sync_held_age_to_executed:
            held_now = np.flatnonzero(new_units > 1e-6)
            actual_held_age = {
                int(i): (actual_held_age[int(i)] + 1 if int(i) in actual_held_age else 1)
                for i in held_now
            }
            state.held_age = dict(actual_held_age)

        prev_units = new_units
        prev_close = safe_close_t
        price_for_lots = raw_px_t if raw_px_t is not None else safe_close_t

        cur_scale_t = float(regime_scale_eval[t])
        is_rebal_day = (
            (rebal_every <= 1)
            or (t == 0)
            or ((t % rebal_every) == 0)
            or (abs(cur_scale_t - last_rebal_scale) > 0.08)
            or (prev_pending_lev <= 1e-6 and cur_scale_t > 1e-6)
        )
        if is_rebal_day:
            pending_w, dyn_buf, cur_k = step_adaptive_equal_weight(
                state,
                score_eval[t],
                entry_eval[t],
                price_for_lots,
                adv20_eval[t],
                ind_codes,
                star_arr,
                capital_cny=live_aum_for_signal,
                regime_scale=cur_scale_t,
                min_k=min_k,
                max_k=max_k,
                adv_cap_pct=adv_cap_pct,
                stock_adv_gate_pct=stock_adv_gate_pct,
                hold_adv_relax=hold_adv_relax,
                sell_buffer_mult=sell_buffer_mult,
                min_hold_days=min_hold_days,
                max_ind_weight=max_ind_weight,
                ema_span=ema_span,
                max_daily_k_step=max_daily_k_step,
                rebalance_buffer_mult=rebalance_buffer_mult,
                enforce_star_200_lot=enforce_star_200_lot,
                increment_hold_age=(not sync_held_age_to_executed),
            )
            last_rebal_scale = cur_scale_t
            last_k = cur_k
            equity_weights[t] = pending_w
            target_k_arr[t] = cur_k
            rebalance_buffer_arr[t] = dyn_buf
            cur_pending_lev = float(np.sum(pending_w))
            pending_buf = 0.0 if abs(cur_pending_lev - prev_pending_lev) > 0.05 else dyn_buf
            prev_pending_lev = cur_pending_lev
        else:
            if not sync_held_age_to_executed:
                state.held_age = {i: age + 1 for i, age in state.held_age.items()}
            equity_weights[t] = pending_w
            target_k_arr[t] = last_k
            rebalance_buffer_arr[t] = 1.0
            pending_buf = 1.0

    if use_aligned_shield:
        tot_ret = tot_ret_aligned
    else:
        tot_ret = overlay_idle_cash_with_etf(
            eq_ret,
            eq_open_lev,
            sh_ret_eval,
            shield_cost_bps,
            aligned_at_open=True,
        )
    ann_to = float(np.mean(turnover_arr) * float(trading_days_per_year))
    orders_wk = float((total_executed_orders / max(n_t, 1)) * 5.0)
    clip_rate = float(total_clipped_orders / max(total_sig_orders, 1))
    return {
        "equity_weights": equity_weights,
        "eq_ret": eq_ret,
        "eq_lev": eq_lev,
        "eq_open_lev": eq_open_lev,
        "tot_ret": tot_ret,
        "target_k": target_k_arr,
        "rebalance_buffer": rebalance_buffer_arr,
        "ann_to": ann_to,
        "orders_per_week": orders_wk,
        "adv_clip_rate": clip_rate,
    }
