"""Round-8 Refined Continuous Portfolio Control & Asset-Specific Optimization Lab (Read-Only).

Builds directly on Round-7 empirical findings with four targeted mathematical upgrades
designed to beat the live production baseline on both return and risk-adjusted metrics
under realistic (8 bps) and stress (20 bps) slippage, with and without the macro shield:

1. Volatility-Damped Correlation Covariance (`vol_beta` in [0, 1]):
   Preserves full pairwise correlation anti-crowding while damping quadratic variance
   penalties (`sigma_i^beta * sigma_j^beta * rho_ij`) so right-tail breakout winners
   are not prematurely trimmed during high-volatility rallies.
2. Vectorized Asymmetric L1 Turnover Penalty + Trend Hold Bonus:
   Supports per-stock L1 deadbands (`kappa_i`) inside the exact 3-way ADMM convex QP,
   raising deadband width (`0.0085 - 0.014`) to cut turnover below production while
   giving rising winners (`close > MA10` & positive 5d momentum) extra hold inertia.
3. Flat-Top Saturation Smooth Regime & Soft-Ramp Regime Control:
   Eliminates the Round-7 half-invested bull-market drag by saturating at 100% in
   healthy markets, applying smooth exposure ramps only across genuine danger zones,
   preserving fast liquidity-ignition re-entry, and coupling regime stress to dynamic
   risk aversion `gamma_t`.
4. Zero-Interference Internal Regime-Adaptive Signal Routing + Full-Saturation Smooth
   Macro ETF Shield:
   Smoothly shifts weights across the production 4-seed right-tail model's own internal
   horizons (10/20/40d) and asymmetric heads (`l2_raw` / `top15` / `bot20`) with zero
   extra model training, paired with a full-saturation Softmax x inv-vol macro ETF shield.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import gc
import time
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logit

from myquant.core.engine import SimConfig, simulate_exposures
from myquant.core.utils import ensure_utc
from myquant.equities.alternative_strategies import ALT_PANEL_KEYS
from myquant.equities.champion_signoff_research import (
    CRISIS_WINDOWS,
    build_shield_stress_series,
    compute_window_metrics,
)
from myquant.equities.config import SmallCapMLConfig
from myquant.equities.features import (
    PackedFeatureMatrix,
    build_packed_smallcap_features,
    fast_cs_rank,
    rolling_mean,
    safe_row_mean,
)
from myquant.equities.macro_shield import (
    DOMESTIC_MACRO_ETFS,
    MACRO_SHIELD_POOLS,
    build_macro_shield,
    compute_bear_regime,
    compute_liquidity_regime_signals,
    load_macro_etf_panel,
    overlay_idle_cash_with_etf,
    simulate_etf_shield,
)
from myquant.equities.models import (
    _compute_refit_boundaries,
    build_industry_residual_target,
    build_open_to_open_target,
    combine_asymmetric_classifier_horizons,
    combine_gbdt_horizons,
    gather_causal_training_samples,
    probit_rank_score,
)
from myquant.equities.profit_exit_research import compute_trade_profit_profile
from myquant.equities.strategy import (
    apply_regime_state_machine,
    build_buffered_topk_weights,
    cache_to_market_panel,
    compute_perf_summary,
    compute_yearly_returns,
    count_weekly_orders,
)
from myquant.equities.universe import CausalUniverseMasks, build_causal_liquid_universe

RegimeControlMode = Literal["binary_prod", "soft_ramp_prod", "flat_top_continuous"]
SignalSourceMode = Literal["prod_probit", "internal_regime_adaptive"]
AllocatorMode = Literal["buffered_topk", "cov_l1_convex"]
ShieldMode = Literal["prod_shield", "smooth_shield_full"]


@dataclass(frozen=True)
class ContinuousPortfolioSpec:
    """Declarative specification for a controlled Round-8 ablation variant."""

    name: str
    stage: str
    description: str
    signal_mode: SignalSourceMode = "prod_probit"
    allocator_mode: AllocatorMode = "buffered_topk"
    regime_mode: RegimeControlMode = "binary_prod"
    shield_mode: ShieldMode = "prod_shield"
    max_stock_weight: float = 0.08
    max_ind_weight: float = 0.25
    risk_aversion_base: float = 1.6
    risk_aversion_stress_mult: float = 1.0
    turnover_penalty: float = 0.0105
    trend_hold_mult: float = 1.0
    trend_alpha_bonus: float = 0.0
    vol_damping_beta: float = 0.50
    cov_shrinkage: float = 0.35
    april_ramp_days: int = 0
    candidate_pool_k: int = 65


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _project_capped_simplex_le(
    v: np.ndarray,
    upper: np.ndarray,
    cap: float,
    *,
    n_bisect: int = 20,
) -> np.ndarray:
    """Exact Euclidean projection onto {0 <= y_i <= upper_i, sum(y) <= cap}."""
    if cap <= 1e-12 or len(v) == 0:
        return np.zeros_like(v, dtype=np.float64)
    u = np.maximum(upper, 0.0)
    y0 = np.clip(v, 0.0, u)
    if float(np.sum(y0)) <= cap + 1e-12:
        return y0

    hi = float(np.max(v))
    if hi <= 0.0:
        return np.zeros_like(v, dtype=np.float64)
    lo = 0.0
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        s = float(np.sum(np.clip(v - mid, 0.0, u)))
        if s > cap:
            lo = mid
        else:
            hi = mid
    return np.clip(v - hi, 0.0, u)


def project_feasible_portfolio_weights(
    v: np.ndarray,
    upper: np.ndarray,
    inv_groups: np.ndarray,
    n_groups: int,
    group_slices: list[np.ndarray],
    ind_cap: float,
    budget_cap: float,
    *,
    n_bisect: int = 18,
) -> np.ndarray:
    """Exact Euclidean projection onto {0 <= w <= u, sum_{g} w <= ind_cap, sum(w) <= budget_cap}.

    Uses the exact identity that for disjoint industry groups, the projected sum of group g
    at global multiplier `lam` equals `min(ind_cap, sum(clip(v_g - lam, 0, u_g)))`. This finds
    the exact global `lam` via vectorized bisection with zero inner industry loops, then
    projects only those industries whose unconstrained box sum exceeds `ind_cap`.
    """
    n = len(v)
    if n == 0 or budget_cap <= 1e-12:
        return np.zeros(n, dtype=np.float64)
    u = np.maximum(upper, 0.0)

    y0 = np.clip(v, 0.0, u)
    g_sums0 = np.bincount(inv_groups, weights=y0, minlength=n_groups)
    tot0 = float(np.sum(np.minimum(g_sums0, ind_cap)))

    if tot0 <= budget_cap + 1e-10:
        lam = 0.0
        y_base = y0
        g_sums = g_sums0
    else:
        lo = 0.0
        hi = max(float(np.max(v)), 1e-6)
        while True:
            yc = np.clip(v - hi, 0.0, u)
            gs = np.bincount(inv_groups, weights=yc, minlength=n_groups)
            if float(np.sum(np.minimum(gs, ind_cap))) <= budget_cap or hi >= 1e6:
                break
            hi *= 2.0
        for _ in range(n_bisect):
            mid = 0.5 * (lo + hi)
            yc = np.clip(v - mid, 0.0, u)
            gs = np.bincount(inv_groups, weights=yc, minlength=n_groups)
            if float(np.sum(np.minimum(gs, ind_cap))) > budget_cap:
                lo = mid
            else:
                hi = mid
        lam = hi
        y_base = np.clip(v - lam, 0.0, u)
        g_sums = np.bincount(inv_groups, weights=y_base, minlength=n_groups)

    over = np.flatnonzero(g_sums > ind_cap + 1e-10)
    if len(over) == 0:
        return y_base

    shifted = v - lam
    for g in over:
        g_idx = group_slices[int(g)]
        y_base[g_idx] = _project_capped_simplex_le(shifted[g_idx], u[g_idx], ind_cap, n_bisect=18)
    return y_base


def solve_l1_turnover_mv_qp(
    alpha: np.ndarray,
    cov: np.ndarray,
    prev_w: np.ndarray,
    upper: np.ndarray,
    group_codes: np.ndarray,
    *,
    risk_aversion: float = 1.6,
    turnover_penalty: float | np.ndarray = 0.0105,
    ind_cap: float = 0.25,
    budget_cap: float = 1.0,
    max_iter: int = 50,
    tol: float = 2.5e-5,
) -> np.ndarray:
    """Solve min_{w in F} 0.5*gamma*w'Sigma*w - alpha'w + sum_i kappa_i |w_i - prev_w_i| via 3-way ADMM.

    Supports both scalar and per-asset `turnover_penalty` vectors (strictly convex in both cases)
    so rising trend winners can enjoy wider hold deadbands without heuristic override rules.
    """
    n = len(alpha)
    if n == 0 or budget_cap <= 1e-10:
        return np.zeros(n, dtype=np.float64)

    u = np.where(np.isfinite(upper) & (upper > 0.0), upper, 0.0).astype(np.float64)
    if float(np.sum(u)) <= 1e-10:
        return np.zeros(n, dtype=np.float64)

    a = np.where(np.isfinite(alpha), alpha, 0.0).astype(np.float64)
    wp = np.where(np.isfinite(prev_w) & (prev_w > 0.0), prev_w, 0.0).astype(np.float64)
    gamma = max(float(risk_aversion), 1e-4)
    if np.ndim(turnover_penalty) == 0:
        kappa_vec = np.full(n, max(float(turnover_penalty), 0.0), dtype=np.float64)
    else:
        kappa_vec = np.maximum(np.asarray(turnover_penalty, dtype=np.float64), 0.0)

    sig = 0.5 * (cov + cov.T)
    diag_med = float(np.median(np.maximum(np.diag(sig), 1e-6)))
    rho = max(gamma * diag_med * 1.5, 0.04)

    mat = gamma * sig + (2.0 * rho) * np.eye(n, dtype=np.float64)
    c_fac = cho_factor(mat, lower=True, check_finite=False)

    _, inv_g = np.unique(group_codes, return_inverse=True)
    n_g = int(np.max(inv_g)) + 1 if n > 0 else 0
    group_slices = [np.flatnonzero(inv_g == g) for g in range(n_g)]

    y = project_feasible_portfolio_weights(wp, u, inv_g, n_g, group_slices, ind_cap, budget_cap)
    z = y.copy()
    uz = np.zeros(n, dtype=np.float64)
    uy = np.zeros(n, dtype=np.float64)
    tau_vec = kappa_vec / rho

    for it in range(max_iter):
        rhs = a + rho * (z - uz) + rho * (y - uy)
        x = cho_solve(c_fac, rhs, check_finite=False)

        # Exact vectorized L1 soft-thresholding centered at prev_w
        v_z = x + uz - wp
        z_new = wp + np.sign(v_z) * np.maximum(np.abs(v_z) - tau_vec, 0.0)

        # Exact Euclidean projection onto box + disjoint industry caps + total budget cap
        y_new = project_feasible_portfolio_weights(x + uy, u, inv_g, n_g, group_slices, ind_cap, budget_cap)

        uz += x - z_new
        uy += x - y_new

        if it >= 10 and (it % 5 == 0):
            p_res = max(float(np.max(np.abs(x - z_new))), float(np.max(np.abs(x - y_new))))
            d_res = rho * max(float(np.max(np.abs(z_new - z))), float(np.max(np.abs(y_new - y))))
            if p_res < tol and d_res < tol:
                y = y_new
                z = z_new
                break
        y = y_new
        z = z_new

    w_out = y.copy()
    if bool(np.any(kappa_vec > 0.0)):
        snapped = np.where((wp > 0.0) & (np.abs(w_out - wp) < 0.0025) & (wp <= u + 1e-12), wp, w_out)
        if float(np.sum(snapped)) <= budget_cap + 1e-6:
            g_chk = np.bincount(inv_g, weights=snapped, minlength=n_g)
            if bool(np.all(g_chk <= ind_cap + 1e-6)):
                w_out = snapped
    w_out = np.where((wp == 0.0) & (w_out < 0.0040), 0.0, w_out)
    w_out = np.where(w_out < 1e-4, 0.0, w_out)
    return w_out


def estimate_causal_shrunk_covariance(
    ret_window: np.ndarray,
    *,
    half_life: float = 30.0,
    shrinkage: float = 0.35,
    vol_beta: float = 1.0,
    horizon_scale: float = 20.0,
    min_daily_vol: float = 0.012,
    max_daily_vol: float = 0.085,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate causal EWMA shrunk covariance with optional volatility-damping exponent `vol_beta`.

    When `vol_beta = 1.0`, returns standard Ledoit-Wolf constant-correlation shrunk covariance.
    When `vol_beta = 0.5`, preserves 100% of cross-stock correlation anti-crowding while damping
    single-stock quadratic variance penalties (`sigma_eff = sigma^beta * med_sigma^(1 - beta)`),
    preventing premature trimming of volatile right-tail winners.
    When `vol_beta = 0.0`, becomes a pure correlation-based anti-crowding risk matrix.
    """
    n_obs, m = ret_window.shape
    if m == 0:
        return np.zeros((0, 0), dtype=np.float64), np.zeros(0, dtype=np.float64)
    if n_obs < 10:
        base_v = np.full(m, 0.025, dtype=np.float64)
        return np.diag((base_v ** 2) * horizon_scale), base_v

    ages = np.arange(n_obs - 1, -1, -1, dtype=np.float64)
    w_t = np.exp(-np.log(2.0) * ages / max(half_life, 1.0))
    w_t /= float(np.sum(w_t))

    valid = np.isfinite(ret_window)
    r_clip = np.where(valid, np.clip(ret_window, -0.22, 0.22), 0.0)
    row_cnt = np.sum(valid, axis=1, keepdims=True)
    row_mean = np.where(row_cnt > 0, np.sum(r_clip, axis=1, keepdims=True) / np.maximum(row_cnt, 1), 0.0)
    r_filled = np.where(valid, r_clip, row_mean)

    mu = np.sum(w_t[:, None] * r_filled, axis=0, keepdims=True)
    xc = r_filled - mu
    xw = xc * np.sqrt(w_t)[:, None]
    sample_cov = xw.T @ xw

    raw_var = np.maximum(np.diag(sample_cov), 1e-8)
    raw_vol = np.sqrt(raw_var)
    obs_frac = np.mean(valid, axis=0)
    med_vol = float(np.median(raw_vol[obs_frac >= 0.4])) if np.any(obs_frac >= 0.4) else 0.025
    daily_vol = np.where(obs_frac >= 0.4, raw_vol, med_vol)
    daily_vol = np.clip(daily_vol, min_daily_vol, max_daily_vol)

    inv_raw = 1.0 / np.maximum(raw_vol, 1e-6)
    corr = sample_cov * np.outer(inv_raw, inv_raw)
    corr = np.clip(0.5 * (corr + corr.T), -0.98, 0.98)
    np.fill_diagonal(corr, 1.0)

    if m > 1:
        off_sum = float(np.sum(corr) - m)
        avg_rho = float(np.clip(off_sum / float(m * (m - 1)), 0.0, 0.85))
    else:
        avg_rho = 0.0
    target_corr = np.full((m, m), avg_rho, dtype=np.float64)
    np.fill_diagonal(target_corr, 1.0)

    shrunk_corr = (1.0 - shrinkage) * corr + shrinkage * target_corr
    np.fill_diagonal(shrunk_corr, 1.0)

    beta = float(np.clip(vol_beta, 0.0, 1.0))
    ref_vol = float(np.median(daily_vol))
    eff_vol = (daily_vol ** beta) * (ref_vol ** (1.0 - beta))

    cov_daily = shrunk_corr * np.outer(eff_vol, eff_vol)
    cov_daily = 0.5 * (cov_daily + cov_daily.T) + (1e-6 * np.eye(m, dtype=np.float64))
    return cov_daily * float(horizon_scale), daily_vol


def compute_smooth_macro_regimes(
    close_p: np.ndarray,
    ret: np.ndarray,
    traded: np.ndarray,
    base_mask: np.ndarray,
    mv_rank: np.ndarray,
    limit_down: np.ndarray,
    dates: pd.DatetimeIndex,
    *,
    in_bear: np.ndarray,
    bear_fast_exit: np.ndarray,
    frozen_liq: np.ndarray,
    margin_balance: np.ndarray | None = None,
    margin_buy: np.ndarray | None = None,
    liquidity_mode: str = "margin_open",
    z_window: int = 120,
) -> dict[str, np.ndarray]:
    """Build strictly causal Flat-Top continuous risk budget and Soft-Ramp production regime.

    Both designs avoid the Round-7 half-invested bull-market drag:
    - `flat_top_budget`: Saturates cleanly at 1.0 in healthy/normal regimes (`health >= 0.48`),
      transitions smoothly across genuine danger zones (`0.18 < health < 0.48`), and bypasses
      slow upward damping on strong margin-ignition / capitulation rebound days.
    - `soft_ramp_budget`: Retains the battle-tested bear/liquidity spine while replacing 100%<->0%
      single-day cliffs with smooth 2-3 day ramps plus mild yellow-zone trimming (75%) when
      small-caps slip below MA20 or liquidity cools moderately.
    """
    n_t = len(dates)
    ret_a = np.where(traded & np.isfinite(ret), ret, np.nan)
    ma20 = rolling_mean(close_p, 20, min_p=15)

    mkt_r = safe_row_mean(ret_a, base_mask)
    mkt_nav = np.cumprod(1.0 + mkt_r)
    mkt_ma60 = pd.Series(mkt_nav).rolling(60, min_periods=30).mean().to_numpy(dtype=np.float64)
    mkt_vol60 = pd.Series(mkt_r).rolling(60, min_periods=20).std().to_numpy(dtype=np.float64)

    sc_r = safe_row_mean(ret_a, base_mask & (mv_rank <= 0.30))
    sc_nav = np.cumprod(1.0 + sc_r)
    sc_ma20 = pd.Series(sc_nav).rolling(20, min_periods=15).mean().to_numpy(dtype=np.float64)
    sc_ma60 = pd.Series(sc_nav).rolling(60, min_periods=30).mean().to_numpy(dtype=np.float64)
    sc_vol20 = pd.Series(sc_r).rolling(20, min_periods=12).std().to_numpy(dtype=np.float64)
    sc_vol60 = pd.Series(sc_r).rolling(60, min_periods=25).std().to_numpy(dtype=np.float64)
    prev_sc5 = pd.Series(sc_nav).shift(5).to_numpy(dtype=np.float64)
    sc_ret5 = np.where(
        np.isfinite(prev_sc5) & (prev_sc5 > 0.0),
        sc_nav / np.where(prev_sc5 > 0.0, prev_sc5, 1.0) - 1.0,
        0.0,
    )

    v_sc20 = np.maximum(np.where(np.isfinite(sc_vol20), sc_vol20, 0.015), 0.008) * np.sqrt(20.0)
    v_sc60 = np.maximum(np.where(np.isfinite(sc_vol60), sc_vol60, 0.015), 0.008) * np.sqrt(60.0)
    v_mk60 = np.maximum(np.where(np.isfinite(mkt_vol60), mkt_vol60, 0.012), 0.006) * np.sqrt(60.0)

    t_sc20 = np.where(np.isfinite(sc_ma20) & (sc_ma20 > 0.0), (sc_nav / np.where(sc_ma20 > 0.0, sc_ma20, 1.0) - 1.0) / v_sc20, 0.0)
    t_sc60 = np.where(np.isfinite(sc_ma60) & (sc_ma60 > 0.0), (sc_nav / np.where(sc_ma60 > 0.0, sc_ma60, 1.0) - 1.0) / v_sc60, 0.0)
    t_mk60 = np.where(np.isfinite(mkt_ma60) & (mkt_ma60 > 0.0), (mkt_nav / np.where(mkt_ma60 > 0.0, mkt_ma60, 1.0) - 1.0) / v_mk60, 0.0)
    trend_z = 0.45 * t_sc20 + 0.35 * t_sc60 + 0.20 * t_mk60
    s_trend = np.asarray(_sigmoid(2.2 * (trend_z + 0.20)), dtype=np.float64)

    tot_b = np.maximum(np.sum(base_mask, axis=1), 1)
    breadth = np.sum(base_mask & np.isfinite(ma20) & (close_p > ma20), axis=1) / tot_b
    s_breadth = np.asarray(_sigmoid(6.0 * (breadth - 0.38)), dtype=np.float64)

    s_liq = np.full(n_t, 0.75, dtype=np.float64)
    mbuy_z = np.zeros(n_t, dtype=np.float64)
    cap_rebound = np.zeros(n_t, dtype=bool)
    if liquidity_mode in ("margin_open", "margin_lag1") and margin_balance is not None and margin_buy is not None:
        m_bal = pd.Series(np.asarray(margin_balance, dtype=np.float64)).replace(0.0, np.nan)
        m_buy = pd.Series(np.asarray(margin_buy, dtype=np.float64))
        ratio = m_buy / m_bal
        mp = min(z_window, 40)
        mu = ratio.rolling(z_window, min_periods=mp).mean()
        sd = ratio.rolling(z_window, min_periods=mp).std()
        z_ser = (ratio - mu) / sd.replace(0.0, np.nan)
        chg20 = m_bal / m_bal.shift(20) - 1.0
        if liquidity_mode == "margin_lag1":
            z_ser = z_ser.shift(1)
            chg20 = chg20.shift(1)
        z_arr = z_ser.to_numpy(dtype=np.float64)
        chg_arr = chg20.to_numpy(dtype=np.float64)
        mbuy_z = np.where(np.isfinite(z_arr), z_arr, 0.0)
        cap_rebound = np.isfinite(chg_arr) & (chg_arr < -0.05) & (mbuy_z > 0.35)
        s_liq = np.where(
            np.isfinite(z_arr),
            np.asarray(_sigmoid(2.0 * (mbuy_z + 0.70)), dtype=np.float64),
            0.75,
        )

    ld_ratio = np.sum(base_mask & limit_down, axis=1).astype(np.float64) / tot_b
    ld_stress = np.asarray(_sigmoid(160.0 * (ld_ratio - 0.013)), dtype=np.float64)
    crash_stress = np.asarray(_sigmoid(50.0 * (-sc_ret5 - 0.052)), dtype=np.float64)
    panic_factor = np.clip(1.0 - 0.75 * (ld_stress * crash_stress) - 0.20 * ld_stress, 0.0, 1.0)

    raw_health = np.clip((0.50 * s_trend + 0.15 * s_breadth + 0.35 * s_liq) * panic_factor, 0.0, 1.0)
    ignite_now = (mbuy_z > 1.65) | cap_rebound | bear_fast_exit

    # 1. Flat-Top Saturation Continuous Risk Budget
    #    Healthy regime (health >= 0.48) stays fully invested (1.0); danger band (0.18..0.48) transitions smoothly.
    health_smooth = np.zeros(n_t, dtype=np.float64)
    if n_t > 0:
        health_smooth[0] = raw_health[0]
        for t in range(1, n_t):
            if ignite_now[t]:
                # Fast ignition bypass prevents missing V-shaped rebounds (e.g. Feb/Sep 2024)
                health_smooth[t] = max(raw_health[t], 0.55)
            elif panic_factor[t] < 0.45:
                health_smooth[t] = 0.20 * health_smooth[t - 1] + 0.80 * raw_health[t]
            else:
                a = 0.55 if raw_health[t] < health_smooth[t - 1] else 0.40
                health_smooth[t] = (1.0 - a) * health_smooth[t - 1] + a * raw_health[t]

    raw_flat_budget = np.clip((health_smooth - 0.18) / (0.48 - 0.18), 0.0, 1.0)
    flat_top_budget = np.zeros(n_t, dtype=np.float64)
    if n_t > 0:
        flat_top_budget[0] = raw_flat_budget[0]
        for t in range(1, n_t):
            if (
                raw_flat_budget[t] <= 0.03
                or raw_flat_budget[t] >= 0.97
                or ignite_now[t]
                or abs(raw_flat_budget[t] - flat_top_budget[t - 1]) >= 0.08
            ):
                flat_top_budget[t] = raw_flat_budget[t]
            else:
                flat_top_budget[t] = flat_top_budget[t - 1]

    # 2. Soft-Ramp Enhanced Production Regime
    #    Uses proven bear/liquidity spine + yellow-zone warning (75%) + smooth 2-day ramp transitions.
    effective_bear = np.asarray(in_bear, dtype=bool) & (~np.asarray(bear_fast_exit, dtype=bool))
    yellow_warn = (
        (~effective_bear)
        & (~frozen_liq)
        & (~ignite_now)
        & (
            (np.isfinite(sc_ma20) & (sc_nav < 0.985 * sc_ma20) & (breadth < 0.40))
            | (mbuy_z < -0.75)
        )
    )
    target_soft = np.ones(n_t, dtype=np.float64)
    target_soft = np.where(yellow_warn, 0.72, target_soft)
    target_soft = np.where(frozen_liq, 0.0, target_soft)
    target_soft = np.where(effective_bear, 0.0, target_soft)

    soft_ramp_budget = np.zeros(n_t, dtype=np.float64)
    if n_t > 0:
        soft_ramp_budget[0] = target_soft[0]
        for t in range(1, n_t):
            tgt = target_soft[t]
            prev = soft_ramp_budget[t - 1]
            if panic_factor[t] < 0.45 and tgt < prev:
                # Emergency crash fuse exits immediately
                soft_ramp_budget[t] = tgt
            elif ignite_now[t] and tgt > prev:
                # Liquidity ignition enters swiftly (75% day 1, 100% day 2)
                soft_ramp_budget[t] = min(tgt, max(prev + 0.75, tgt))
            elif tgt < prev:
                # Smooth 2-step risk reduction (max 60% drop per day)
                soft_ramp_budget[t] = max(tgt, prev - 0.60)
            elif tgt > prev:
                # Smooth 2-step re-entry (max 60% add per day)
                soft_ramp_budget[t] = min(tgt, prev + 0.60)
            else:
                soft_ramp_budget[t] = tgt

    # Continuous April calendar multiplier (optional smooth 2-day ramp on late March / early May)
    dates_naive = dates.tz_localize(None) if dates.tz is not None else dates
    is_april = np.asarray(dates_naive.month == 4, dtype=bool)
    april_mult_hard = np.where(is_april, 0.0, 1.0)
    april_mult_ramp = april_mult_hard.copy()
    for t in range(n_t):
        if is_april[t]:
            april_mult_ramp[t] = 0.0
        else:
            # 1 trading day before April -> 50% ramp down; 1 trading day after April -> 65% ramp up
            if t + 1 < n_t and is_april[t + 1]:
                april_mult_ramp[t] = 0.50
            elif t - 1 >= 0 and is_april[t - 1]:
                april_mult_ramp[t] = 0.65

    # Continuous offense tilt in [0, 1] for internal horizon/head routing (zero extra model)
    offense_tilt = np.clip(0.50 + 0.50 * np.tanh(1.2 * trend_z + 0.4 * mbuy_z), 0.15, 0.90)

    return {
        "health_smooth": health_smooth,
        "flat_top_budget": flat_top_budget,
        "soft_ramp_budget": soft_ramp_budget,
        "april_mult_hard": april_mult_hard,
        "april_mult_ramp": april_mult_ramp,
        "offense_tilt": offense_tilt,
    }


def run_walkforward_decomposed_right_tail_extratrees(
    X_stack: np.ndarray | PackedFeatureMatrix,
    train_mask: np.ndarray,
    pred_mask: np.ndarray,
    targets: dict[int, np.ndarray],
    vol20: np.ndarray,
    dates: pd.DatetimeIndex,
    cfg: SmallCapMLConfig,
    *,
    predict_start_idx: int = 0,
    min_train_end: int = 160,
    min_daily_obs: int = 60,
    min_groups: int = 12,
    seed_offset: int = 907,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train exact production 4-seed right-tail ExtraTrees and expose per-horizon & per-head predictions.

    Enables zero-extra-training internal regime-adaptive routing across horizons (10/20/40d)
    and asymmetric heads (`l2_raw`, `top15`, `bot20`), while guaranteeing bit-for-bit identity
    with production `train_smallcap_ml_ensemble` on `prod_probit`.
    """
    n_t, n_s, _ = X_stack.shape
    horizons = tuple(cfg.horizons)
    n_seeds = int(cfg.n_seeds)
    et_ff = 0.35 if cfg.feature_set == "extended" else 0.40

    out_reg = {f"l2_raw_h{h}": np.full((n_t, n_s), np.nan, dtype=np.float32) for h in horizons}
    out_cls = {f"{hd}_h{h}": np.full((n_t, n_s), np.nan, dtype=np.float32) for h in horizons for hd in ("top15", "bot20")}
    refit_starts = _compute_refit_boundaries(dates, cfg.refit_months)

    base_p = {
        "boosting_type": "gbdt",
        "learning_rate": 0.04,
        "num_leaves": cfg.et_num_leaves,
        "max_depth": cfg.et_max_depth,
        "min_data_in_leaf": cfg.et_min_data_in_leaf,
        "feature_fraction": et_ff,
        "bagging_fraction": 0.70,
        "bagging_freq": 1,
        "lambda_l1": 2.0,
        "lambda_l2": cfg.et_lambda_l2,
        "max_bin": 63,
        "extra_trees": True,
        "num_threads": cfg.num_threads,
        "verbose": -1,
        "deterministic": True,
        "force_col_wise": True,
    }
    p_reg = {**base_p, "objective": "regression"}
    p_cls = {**base_p, "objective": "binary"}

    is_packed = isinstance(X_stack, PackedFeatureMatrix)
    n_steps = len(refit_starts) - 1
    t_s = time.time()

    for k in range(n_steps):
        t0, t1 = refit_starts[k], refit_starts[k + 1]
        if t1 <= predict_start_idx:
            continue
        step_reg: dict[str, list[lgb.Booster]] = {}
        step_cls: dict[str, list[lgb.Booster]] = {}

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
                train_window=cfg.train_window,
                stride=st_stride,
                half_life=cfg.half_life,
                clip_low=cfg.target_clip_low,
                clip_high=cfg.target_clip_high,
                min_train_end=min_train_end,
                min_daily_obs=min_daily_obs,
                min_groups=min_groups,
            )
            if packed is None:
                continue
            X, y_raw, y_shp, w_row, grp = packed

            y_top15 = np.zeros(len(y_raw), dtype=np.float32)
            y_bot20 = np.zeros(len(y_raw), dtype=np.float32)
            y_top_src = y_shp if cfg.use_vol_scaled_target else y_raw
            pos = 0
            for g in grp:
                yt = y_top_src[pos : pos + g]
                yr = y_raw[pos : pos + g]
                y_top15[pos : pos + g] = (yt >= np.quantile(yt, 0.85)).astype(np.float32)
                y_bot20[pos : pos + g] = (yr <= np.quantile(yr, 0.20)).astype(np.float32)
                pos += g

            seeds = tuple(seed_offset + k * 7 + h + 402 * s for s in range(n_seeds))
            ds = lgb.Dataset(
                X,
                label=y_raw,
                weight=w_row,
                params={"max_bin": 63, "verbose": -1, "num_threads": cfg.num_threads},
                free_raw_data=False,
            ).construct()
            step_reg[f"l2_raw_h{h}"] = [
                lgb.train(
                    {**p_reg, "seed": sd, "feature_fraction_seed": sd, "bagging_seed": sd},
                    ds,
                    num_boost_round=cfg.et_n_rounds,
                )
                for sd in seeds
            ]
            for hd, y_bin in (("top15", y_top15), ("bot20", y_bot20)):
                ds.set_label(y_bin)
                step_cls[f"{hd}_h{h}"] = [
                    lgb.train(
                        {**p_cls, "seed": sd, "feature_fraction_seed": sd, "bagging_seed": sd},
                        ds,
                        num_boost_round=cfg.et_n_rounds,
                    )
                    for sd in seeds
                ]
            del ds

        p_start = max(t0, predict_start_idx)
        if step_reg or step_cls:
            if is_packed:
                a0, a1 = int(X_stack.offsets[p_start]), int(X_stack.offsets[t1])
                if a1 > a0:
                    Xt_blk = X_stack.values[a0:a1]
                    for out_d, step_d in ((out_reg, step_reg), (out_cls, step_cls)):
                        for key, bs in step_d.items():
                            pred = np.zeros(a1 - a0, dtype=np.float64)
                            for b in bs:
                                pred += b.predict(Xt_blk, num_threads=cfg.num_threads)
                            pred32 = (pred / float(len(bs))).astype(np.float32)
                            for t in range(p_start, t1):
                                ta, tb = int(X_stack.offsets[t]), int(X_stack.offsets[t + 1])
                                if tb <= ta:
                                    continue
                                cols = X_stack.col_s[ta:tb]
                                ok = pred_mask[t, cols]
                                if np.any(ok):
                                    out_d[key][t, cols[ok]] = pred32[ta - a0 : tb - a0][ok]
            else:
                for t in range(p_start, t1):
                    idx = np.flatnonzero(pred_mask[t])
                    if len(idx) == 0:
                        continue
                    Xt = X_stack[t, idx, :]
                    for out_d, step_d in ((out_reg, step_reg), (out_cls, step_cls)):
                        for key, bs in step_d.items():
                            pred = np.zeros(len(idx), dtype=np.float64)
                            for b in bs:
                                pred += b.predict(Xt, num_threads=cfg.num_threads)
                            out_d[key][t, idx] = (pred / float(len(bs))).astype(np.float32)

        if verbose and ((k + 1) % 9 == 0 or k == n_steps - 1):
            print(
                f"    [right_tail_decomposed] refit {k + 1}/{n_steps} ({dates[t0].strftime('%Y-%m-%d')}) "
                f"elapsed={time.time() - t_s:.1f}s",
                flush=True,
            )

    # Exact production Probit ensemble
    sc_et = combine_gbdt_horizons(
        out_reg, pred_mask, horizons=horizons, horizon_weights=cfg.horizon_weights, objs=("l2_raw",)
    )
    sc_cls = combine_asymmetric_classifier_horizons(
        out_cls, pred_mask, w_bot=cfg.asym_bot_weight, horizons=horizons, horizon_weights=cfg.horizon_weights
    )
    prod_probit = (
        cfg.right_tail_reg_weight * probit_rank_score(sc_et, pred_mask)
        + cfg.right_tail_cls_weight * probit_rank_score(sc_cls, pred_mask)
    )

    # Build pure-offense (20/40d + top15 heavy, low bot20 penalty) and pure-defense (10/20d + strong bot20 guard)
    # profiles strictly from the same 4-seed right-tail model (zero extra training, zero destructive interference).
    reg_rk = {h: fast_cs_rank(out_reg[f"l2_raw_h{h}"].astype(np.float64), mask=pred_mask, pct=True) for h in horizons}
    cls_off_rk: dict[int, np.ndarray] = {}
    cls_def_rk: dict[int, np.ndarray] = {}
    for h in horizons:
        pt = np.clip(out_cls[f"top15_h{h}"].astype(np.float64), 1e-4, 1.0 - 1e-4)
        pb = np.clip(out_cls[f"bot20_h{h}"].astype(np.float64), 1e-4, 1.0 - 1e-4)
        cls_off_rk[h] = fast_cs_rank(logit(pt) - 0.20 * logit(pb), mask=pred_mask, pct=True)
        cls_def_rk[h] = fast_cs_rank(logit(pt) - 0.65 * logit(pb), mask=pred_mask, pct=True)

    if horizons == (10, 20, 40):
        off_hw = (0.15, 0.45, 0.40)
        def_hw = (0.45, 0.40, 0.15)
    else:
        off_hw = cfg.horizon_weights
        def_hw = cfg.horizon_weights

    def _nan_weighted_blend(rk_map: dict[int, np.ndarray], weights: tuple[float, ...]) -> np.ndarray:
        num = np.zeros((n_t, n_s), dtype=np.float64)
        den = np.zeros((n_t, n_s), dtype=np.float64)
        for h, w in zip(horizons, weights):
            arr = rk_map[h]
            ok = np.isfinite(arr)
            num += np.where(ok, w * arr, 0.0)
            den += np.where(ok, w, 0.0)
        return np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), np.nan)

    sc_reg_off = _nan_weighted_blend(reg_rk, off_hw)
    sc_cls_off = _nan_weighted_blend(cls_off_rk, off_hw)
    offense_probit = 0.50 * probit_rank_score(sc_reg_off, pred_mask) + 0.50 * probit_rank_score(sc_cls_off, pred_mask)

    sc_reg_def = _nan_weighted_blend(reg_rk, def_hw)
    sc_cls_def = _nan_weighted_blend(cls_def_rk, def_hw)
    defense_probit = 0.55 * probit_rank_score(sc_reg_def, pred_mask) + 0.45 * probit_rank_score(sc_cls_def, pred_mask)

    return {
        "prod_probit": prod_probit,
        "offense_probit": offense_probit,
        "defense_probit": defense_probit,
    }


def build_smooth_macro_etf_shield_full(
    dates: pd.DatetimeIndex,
    cfg: SmallCapMLConfig,
    *,
    cost_bps: float | None = None,
) -> tuple[np.ndarray, pd.DataFrame, float]:
    """Full-saturation smooth Softmax x inv-vol macro ETF shield (fixes Round-7 under-allocation).

    Allocates 100% into trending satellites whenever at least one ETF clears trend+momentum
    conviction, weighting smoothly via Softmax(score / T) * inv_vol instead of a hard Top-2
    cliff, while smoothly falling back to 10Y Treasury / Money Market when trends break down.
    """
    ret_tr, ret_oo, nav_df, prem_df, elig_df = load_macro_etf_panel(dates, etf_dir=cfg.macro_etf_dir)
    cols = list(DOMESTIC_MACRO_ETFS.keys())
    col_idx = {c: i for i, c in enumerate(cols)}
    pool = MACRO_SHIELD_POOLS.get(cfg.shield_pool, MACRO_SHIELD_POOLS["domestic_plus_energy"])
    n_t = len(dates)

    ma = nav_df.rolling(cfg.shield_ma_window, min_periods=min(cfg.shield_ma_window, 25)).mean()
    ret20 = nav_df / nav_df.shift(20) - 1.0
    ret60 = nav_df / nav_df.shift(60) - 1.0
    vol20 = ret_tr.rolling(20, min_periods=12).std() * np.sqrt(242.0)
    vol60 = ret_tr.rolling(60, min_periods=30).std() * np.sqrt(242.0)
    v20_eff = np.maximum(vol20.fillna(0.15), 0.035)
    v60_eff = np.maximum(vol60.fillna(0.15), 0.035)
    mom_score = (0.50 * (ret20 / v20_eff) + 0.50 * (ret60 / v60_eff)).rolling(3, min_periods=1).mean()
    trend_dist = (nav_df / ma.replace(0.0, np.nan) - 1.0) / np.maximum(v60_eff / np.sqrt(4.0), 0.015)

    anchor_bond = "511260.SH"
    cash_etf = "511880.SH"
    w_out = np.zeros((n_t, len(cols)), dtype=np.float64)
    curr_w = np.zeros(len(cols), dtype=np.float64)
    curr_w[col_idx[anchor_bond]] = 1.0

    dates_naive = dates.tz_localize(None) if dates.tz is not None else dates
    anchor_monday = pd.Timestamp("2018-01-01")
    abs_wk = ((dates_naive.normalize() - anchor_monday).days // 7).to_numpy(dtype=np.int64)
    wk_ends = np.flatnonzero(abs_wk[:-1] != abs_wk[1:])
    rebal_days = np.zeros(n_t, dtype=bool)
    if len(wk_ends) > 0:
        rebal_days[wk_ends] = True
    if n_t > 0 and int(dates_naive[-1].weekday()) == 4:
        rebal_days[-1] = True

    for t in range(n_t):
        if t == 0 or rebal_days[t]:
            b10_ok = bool(elig_df[anchor_bond].iloc[t])
            td_b10 = float(trend_dist[anchor_bond].iloc[t]) if np.isfinite(trend_dist[anchor_bond].iloc[t]) else 0.5
            b10_share = float(_sigmoid(2.5 * td_b10)) if b10_ok else 0.0

            cands: list[tuple[int, float, float, float]] = []
            for c in pool:
                if not bool(elig_df[c].iloc[t]):
                    continue
                ms = float(mom_score[c].iloc[t]) if np.isfinite(mom_score[c].iloc[t]) else -1.0
                td = float(trend_dist[c].iloc[t]) if np.isfinite(trend_dist[c].iloc[t]) else -1.0
                pr = abs(float(prem_df[c].iloc[t]))
                v20 = float(vol20[c].iloc[t]) if np.isfinite(vol20[c].iloc[t]) else 0.15

                tr_gate = float(_sigmoid(3.0 * td))
                prem_mult = float(np.clip(1.0 - max(0.0, pr - 0.012) / 0.025, 0.0, 1.0))
                if ms > 0.0 and tr_gate > 0.35 and prem_mult > 0.10:
                    conv = ms * tr_gate * prem_mult
                    cands.append((col_idx[c], conv, 1.0 / max(v20, 0.08), tr_gate))

            target_w = np.zeros(len(cols), dtype=np.float64)
            if cands:
                # Smooth Softmax weighting over all qualified trending ETFs (concentrates cleanly on top 2-3)
                convs = np.array([x[1] for x in cands], dtype=np.float64)
                invs = np.array([x[2] for x in cands], dtype=np.float64)
                logits = (convs - float(np.max(convs))) / 0.35
                sm = np.exp(np.clip(logits, -20.0, 0.0)) * invs
                sm /= float(np.sum(sm))

                # Full saturation once total conviction >= 0.30 (fixes Round-7 IS drag)
                sat_fill = float(np.clip(float(np.sum(convs)) / 0.30, 0.25, 1.0))
                w_sat = np.minimum(sat_fill * sm, 0.65)
                for (ci, _, _, _), wv in zip(cands, w_sat):
                    target_w[ci] += float(wv)
                rem = max(0.0, 1.0 - float(np.sum(target_w)))
            else:
                rem = 1.0

            target_w[col_idx[anchor_bond]] += rem * b10_share
            target_w[col_idx[cash_etf]] += rem * (1.0 - b10_share)

            if t == 0 or float(np.sum(np.abs(target_w - curr_w))) >= 0.06:
                curr_w = target_w if t == 0 else (0.20 * curr_w + 0.80 * target_w)
                s_w = float(np.sum(curr_w))
                if s_w > 0.0:
                    curr_w /= s_w
        w_out[t] = curr_w

    w_df = pd.DataFrame(w_out, index=dates, columns=cols)
    ret_exec = ret_oo if cfg.shield_exec == "market_open" else ret_tr
    eff_cost = cfg.effective_shield_cost_bps if cost_bps is None else float(cost_bps)
    sh_ret, ann_to = simulate_etf_shield(w_df, ret_exec, cost_bps=eff_cost)
    return sh_ret, w_df, ann_to


def build_continuous_optimized_weights(
    score_mat: np.ndarray,
    ret: np.ndarray,
    close_p: np.ndarray,
    traded: np.ndarray,
    entry_mask: np.ndarray,
    hold_mask: np.ndarray,
    sw_l1: np.ndarray,
    *,
    risk_budget: np.ndarray,
    risk_aversion_series: np.ndarray,
    max_stock_weight: float = 0.08,
    max_ind_weight: float = 0.25,
    turnover_penalty: float = 0.0105,
    trend_hold_mult: float = 1.0,
    trend_alpha_bonus: float = 0.0,
    vol_damping_beta: float = 0.50,
    cov_window: int = 60,
    cov_shrinkage: float = 0.35,
    candidate_pool_k: int = 65,
    alpha_scale: float = 0.025,
) -> np.ndarray:
    """Build daily asset-specific weights via damped-vol covariance + asymmetric L1 convex QP."""
    n_t, n_s = score_mat.shape
    w_out = np.zeros((n_t, n_s), dtype=np.float64)
    groups = np.where(sw_l1 == "", "_OTHER", sw_l1)
    _, ind_codes_all = np.unique(groups, return_inverse=True)

    ret_clean = np.where(traded & np.isfinite(ret), ret, np.nan)
    c_clean = np.where(traded & np.isfinite(close_p) & (close_p > 0.0), close_p, np.nan)
    ma10 = rolling_mean(c_clean, 10, min_p=5)
    c_prev5 = pd.DataFrame(c_clean).ffill(limit=5).shift(5).to_numpy(dtype=np.float64)
    ret5 = np.where(
        np.isfinite(c_clean) & np.isfinite(c_prev5) & (c_prev5 > 0.0),
        c_clean / np.where(np.isfinite(c_prev5) & (c_prev5 > 0.0), c_prev5, 1.0) - 1.0,
        0.0,
    )
    # Smooth stock-level trend health in [0, 1] (strictly causal up to close(t))
    above_ma10 = np.where(
        np.isfinite(c_clean) & np.isfinite(ma10) & (ma10 > 0.0),
        c_clean / np.where(np.isfinite(ma10) & (ma10 > 0.0), ma10, 1.0) - 1.0,
        0.0,
    )
    stock_trend_strength = np.asarray(_sigmoid(35.0 * above_ma10) * _sigmoid(25.0 * ret5), dtype=np.float64)

    prev_w = np.zeros(n_s, dtype=np.float64)

    for t in range(n_t):
        budget_t = float(np.clip(risk_budget[t], 0.0, 1.0))
        if budget_t <= 1e-4:
            prev_w = np.zeros(n_s, dtype=np.float64)
            w_out[t] = prev_w
            continue

        sc = score_mat[t]
        valid_entry = entry_mask[t] & np.isfinite(sc)
        held_idx = np.flatnonzero(prev_w > 1e-4)
        valid_held = held_idx[hold_mask[t, held_idx]] if len(held_idx) > 0 else np.zeros(0, dtype=np.int64)

        entry_cands = np.flatnonzero(valid_entry)
        if len(entry_cands) < 5 and len(valid_held) == 0:
            prev_w = np.zeros(n_s, dtype=np.float64)
            w_out[t] = prev_w
            continue

        if len(entry_cands) > candidate_pool_k:
            order_e = entry_cands[np.argsort(-sc[entry_cands])[:candidate_pool_k]]
        else:
            order_e = entry_cands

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
        wp_c = prev_w[cands]
        tr_c = stock_trend_strength[t, cands]
        alpha_c = alpha_scale * sc_c

        # Optional smooth trend hold bonus ONLY for currently held winners (lets right-tail runners compound)
        if trend_alpha_bonus > 0.0:
            alpha_c = alpha_c + np.where(wp_c > 1e-4, trend_alpha_bonus * tr_c, 0.0)

        # Per-stock L1 turnover deadband: wider hold inertia for rising holdings, standard for weak/new
        if trend_hold_mult > 1.0:
            kappa_c = float(turnover_penalty) * np.where(
                wp_c > 1e-4, 1.0 + (trend_hold_mult - 1.0) * tr_c, 1.0
            )
        else:
            kappa_c = float(turnover_penalty)

        # Entry-eligible stocks can size up to max_stock_weight; hold-only stocks (limit-up / MV 40-60%)
        # can hold or trim smoothly without being force-liquidated.
        is_entry_c = valid_entry[cands]
        upper_c = np.where(is_entry_c, float(max_stock_weight), wp_c)

        w_start = max(0, t - cov_window + 1)
        r_win = ret_clean[w_start : t + 1, cands]
        cov_c, _ = estimate_causal_shrunk_covariance(
            r_win,
            half_life=30.0,
            shrinkage=cov_shrinkage,
            vol_beta=vol_damping_beta,
            horizon_scale=20.0,
        )

        w_sub = solve_l1_turnover_mv_qp(
            alpha_c,
            cov_c,
            wp_c,
            upper_c,
            ind_codes_all[cands],
            risk_aversion=float(risk_aversion_series[t]),
            turnover_penalty=kappa_c,
            ind_cap=max_ind_weight,
            budget_cap=budget_t,
        )

        new_w = np.zeros(n_s, dtype=np.float64)
        new_w[cands] = w_sub
        prev_w = new_w
        w_out[t] = new_w

    return w_out


def audit_portfolio_structure(
    weights: np.ndarray,
    ret: np.ndarray,
    traded: np.ndarray,
    eval_mask: np.ndarray,
    *,
    cov_window: int = 60,
    sample_stride: int = 5,
) -> dict[str, float]:
    """Quantify portfolio diversification, factor crowding (PC1 share), and switch rigidity."""
    ret_clean = np.where(traded & np.isfinite(ret), ret, np.nan)
    eval_idx = np.flatnonzero(eval_mask)
    if len(eval_idx) == 0:
        return {}

    w_eval = np.where(np.isfinite(weights[eval_mask]), weights[eval_mask], 0.0)
    tot_lev = np.sum(w_eval, axis=1)
    active = tot_lev > 0.05

    n_holdings = np.sum(w_eval > 1e-4, axis=1)
    max_single_w = np.max(w_eval, axis=1)
    sum_w2 = np.sum(w_eval * w_eval, axis=1)
    eff_n = np.where(sum_w2 > 1e-12, (tot_lev * tot_lev) / np.where(sum_w2 > 1e-12, sum_w2, 1.0), 0.0)

    lev_diff = np.abs(np.diff(np.concatenate([[0.0], tot_lev])))
    cliff_jumps = int(np.sum(lev_diff >= 0.65))
    mod_jumps = int(np.sum((lev_diff >= 0.15) & (lev_diff < 0.65)))

    pair_corrs: list[float] = []
    pc1_shares: list[float] = []
    div_ratios: list[float] = []

    for pos in range(0, len(eval_idx), max(1, sample_stride)):
        t = int(eval_idx[pos])
        wt = weights[t]
        idx = np.flatnonzero(np.isfinite(wt) & (wt > 1e-4))
        if len(idx) < 3 or t < 25:
            continue
        w_sub = wt[idx]
        w_norm = w_sub / float(np.sum(w_sub))
        w_start = max(0, t - cov_window + 1)
        r_win = ret_clean[w_start : t + 1, idx]
        cov_c, vol_c = estimate_causal_shrunk_covariance(r_win, shrinkage=0.10, vol_beta=1.0, horizon_scale=1.0)
        inv_v = 1.0 / np.maximum(vol_c, 1e-6)
        corr_c = np.clip(cov_c * np.outer(inv_v, inv_v), -1.0, 1.0)
        np.fill_diagonal(corr_c, 1.0)

        w_outer = np.outer(w_norm, w_norm)
        np.fill_diagonal(w_outer, 0.0)
        denom = float(np.sum(w_outer))
        if denom > 1e-12:
            pair_corrs.append(float(np.sum(w_outer * corr_c) / denom))

        port_var = float(w_norm @ cov_c @ w_norm)
        if port_var > 1e-12:
            div_ratios.append(float(np.dot(w_norm, vol_c) / np.sqrt(port_var)))

        eigvals = np.linalg.eigvalsh(corr_c)
        if len(eigvals) > 0 and float(np.sum(eigvals)) > 1e-12:
            pc1_shares.append(float(np.max(eigvals) / np.sum(eigvals)))

    active_h = n_holdings[active]
    active_maxw = max_single_w[active]
    active_effn = eff_n[active]

    return {
        "avg_eq_exposure_pct": round(float(np.mean(tot_lev) * 100.0), 1),
        "avg_holdings": round(float(np.mean(active_h)), 1) if len(active_h) > 0 else 0.0,
        "min_holdings": int(np.min(active_h)) if len(active_h) > 0 else 0,
        "max_holdings": int(np.max(active_h)) if len(active_h) > 0 else 0,
        "eff_n_stocks": round(float(np.mean(active_effn)), 1) if len(active_effn) > 0 else 0.0,
        "avg_max_weight_pct": round(float(np.mean(active_maxw) * 100.0), 2) if len(active_maxw) > 0 else 0.0,
        "avg_pairwise_corr": round(float(np.mean(pair_corrs)), 3) if pair_corrs else 0.0,
        "pc1_var_share_pct": round(float(np.mean(pc1_shares) * 100.0), 1) if pc1_shares else 0.0,
        "diversification_ratio": round(float(np.mean(div_ratios)), 3) if div_ratios else 0.0,
        "cliff_switches_65pct": cliff_jumps,
        "smooth_shifts_15_65pct": mod_jumps,
    }


ABLATION_LADDER_SPECS: tuple[ContinuousPortfolioSpec, ...] = (
    # Stage 0: Exact Production Baseline
    ContinuousPortfolioSpec(
        name="prod_baseline",
        stage="0_baseline",
        description="Production 4-seed right-tail ExtraTrees + equal-weight Top-20 + 0/1 bear/liquidity/April cliffs.",
        signal_mode="prod_probit",
        allocator_mode="buffered_topk",
        regime_mode="binary_prod",
        shield_mode="prod_shield",
    ),
    # Stage 1: Volatility-Damped Covariance + Wide L1 Deadband (fixing Round-7 turnover & high-vol runner trimming)
    ContinuousPortfolioSpec(
        name="opt_std_cov_g16_k105",
        stage="1_cov_deadband",
        description="Standard covariance (beta=1.0) + gamma=1.6 + wide L1 deadband kappa=105bps (8% cap).",
        signal_mode="prod_probit",
        allocator_mode="cov_l1_convex",
        regime_mode="binary_prod",
        shield_mode="prod_shield",
        max_stock_weight=0.08,
        risk_aversion_base=1.6,
        turnover_penalty=0.0105,
        vol_damping_beta=1.0,
    ),
    ContinuousPortfolioSpec(
        name="opt_damped_vol_b05_k105",
        stage="1_cov_deadband",
        description="Volatility-damped correlation covariance (beta=0.5) + gamma=1.6 + kappa=105bps (8% cap).",
        signal_mode="prod_probit",
        allocator_mode="cov_l1_convex",
        regime_mode="binary_prod",
        shield_mode="prod_shield",
        max_stock_weight=0.08,
        risk_aversion_base=1.6,
        turnover_penalty=0.0105,
        vol_damping_beta=0.50,
    ),
    ContinuousPortfolioSpec(
        name="opt_pure_corr_b00_k105",
        stage="1_cov_deadband",
        description="Pure correlation anti-crowding matrix (beta=0.0) + gamma=1.6 + kappa=105bps (8% cap).",
        signal_mode="prod_probit",
        allocator_mode="cov_l1_convex",
        regime_mode="binary_prod",
        shield_mode="prod_shield",
        max_stock_weight=0.08,
        risk_aversion_base=1.6,
        turnover_penalty=0.0105,
        vol_damping_beta=0.0,
    ),
    ContinuousPortfolioSpec(
        name="opt_damped_b05_wide_k140",
        stage="1_cov_deadband",
        description="Volatility-damped covariance (beta=0.5) + wider L1 deadband kappa=140bps to cut churn below prod.",
        signal_mode="prod_probit",
        allocator_mode="cov_l1_convex",
        regime_mode="binary_prod",
        shield_mode="prod_shield",
        max_stock_weight=0.08,
        risk_aversion_base=1.6,
        turnover_penalty=0.0140,
        vol_damping_beta=0.50,
    ),
    # Stage 2: Asymmetric L1 Hold Inertia & Trend Runner Bonus (let right-tail winners compound)
    ContinuousPortfolioSpec(
        name="opt_damped_asym_trend_hold",
        stage="2_trend_hold",
        description="Damped cov (beta=0.5, k=105bps) + 1.6x wider L1 deadband & +40bps hold inertia for rising winners.",
        signal_mode="prod_probit",
        allocator_mode="cov_l1_convex",
        regime_mode="binary_prod",
        shield_mode="prod_shield",
        max_stock_weight=0.08,
        risk_aversion_base=1.6,
        turnover_penalty=0.0105,
        trend_hold_mult=1.60,
        trend_alpha_bonus=0.0040,
        vol_damping_beta=0.50,
    ),
    ContinuousPortfolioSpec(
        name="opt_damped_asym_cap10",
        stage="2_trend_hold",
        description="Same asymmetric trend-hold damped optimizer with 10% single-stock cap for higher conviction punch.",
        signal_mode="prod_probit",
        allocator_mode="cov_l1_convex",
        regime_mode="binary_prod",
        shield_mode="prod_shield",
        max_stock_weight=0.10,
        risk_aversion_base=1.6,
        turnover_penalty=0.0110,
        trend_hold_mult=1.60,
        trend_alpha_bonus=0.0040,
        vol_damping_beta=0.50,
    ),
    # Stage 3: Internal Regime-Adaptive Horizon/Head Routing (zero extra model, zero interference)
    ContinuousPortfolioSpec(
        name="opt_damped_internal_adaptive",
        stage="3_adaptive_signal",
        description="Damped asym optimizer + smooth internal routing across 10/20/40d horizons & top15/bot20 heads.",
        signal_mode="internal_regime_adaptive",
        allocator_mode="cov_l1_convex",
        regime_mode="binary_prod",
        shield_mode="prod_shield",
        max_stock_weight=0.08,
        risk_aversion_base=1.6,
        turnover_penalty=0.0105,
        trend_hold_mult=1.60,
        trend_alpha_bonus=0.0040,
        vol_damping_beta=0.50,
    ),
    # Stage 4: Smooth Regime Control (Soft-Ramp vs Flat-Top Continuous)
    ContinuousPortfolioSpec(
        name="regime_soft_ramp_topk",
        stage="4_smooth_regime",
        description="Equal-weight Top-20 + Soft-Ramp regime (2-day transitions + 72% yellow warning + fast ignition).",
        signal_mode="prod_probit",
        allocator_mode="buffered_topk",
        regime_mode="soft_ramp_prod",
        shield_mode="prod_shield",
        april_ramp_days=1,
    ),
    ContinuousPortfolioSpec(
        name="regime_flat_top_topk",
        stage="4_smooth_regime",
        description="Equal-weight Top-20 + Flat-Top saturation continuous risk budget (100% bull + fast ignition).",
        signal_mode="prod_probit",
        allocator_mode="buffered_topk",
        regime_mode="flat_top_continuous",
        shield_mode="prod_shield",
        april_ramp_days=1,
    ),
    # Stage 5: Full-Saturation Smooth Macro ETF Shield
    ContinuousPortfolioSpec(
        name="shield_smooth_full_only",
        stage="5_smooth_shield",
        description="Production equity leg paired with full-saturation Softmax x inv-vol macro ETF shield.",
        signal_mode="prod_probit",
        allocator_mode="buffered_topk",
        regime_mode="binary_prod",
        shield_mode="smooth_shield_full",
    ),
    # Stage 6: Unified Full-Stack Continuous Control Finalists
    ContinuousPortfolioSpec(
        name="full_damped_soft_ramp_prod_sh",
        stage="6_full_stack",
        description="Damped asym cov QP (8%) + internal adaptive signal + Soft-Ramp regime + prod shield.",
        signal_mode="internal_regime_adaptive",
        allocator_mode="cov_l1_convex",
        regime_mode="soft_ramp_prod",
        shield_mode="prod_shield",
        max_stock_weight=0.08,
        risk_aversion_base=1.6,
        risk_aversion_stress_mult=1.0,
        turnover_penalty=0.0105,
        trend_hold_mult=1.60,
        trend_alpha_bonus=0.0040,
        vol_damping_beta=0.50,
        april_ramp_days=1,
    ),
    ContinuousPortfolioSpec(
        name="full_damped_soft_ramp_smooth_sh",
        stage="6_full_stack",
        description="Damped asym cov QP (8%) + internal adaptive signal + Soft-Ramp regime + full-sat smooth shield.",
        signal_mode="internal_regime_adaptive",
        allocator_mode="cov_l1_convex",
        regime_mode="soft_ramp_prod",
        shield_mode="smooth_shield_full",
        max_stock_weight=0.08,
        risk_aversion_base=1.6,
        risk_aversion_stress_mult=1.0,
        turnover_penalty=0.0105,
        trend_hold_mult=1.60,
        trend_alpha_bonus=0.0040,
        vol_damping_beta=0.50,
        april_ramp_days=1,
    ),
    ContinuousPortfolioSpec(
        name="full_damped_flat_top_smooth_sh",
        stage="6_full_stack",
        description="Damped asym cov QP (8%) + internal adaptive signal + Flat-Top continuous budget + smooth shield.",
        signal_mode="internal_regime_adaptive",
        allocator_mode="cov_l1_convex",
        regime_mode="flat_top_continuous",
        shield_mode="smooth_shield_full",
        max_stock_weight=0.08,
        risk_aversion_base=1.6,
        risk_aversion_stress_mult=1.0,
        turnover_penalty=0.0105,
        trend_hold_mult=1.60,
        trend_alpha_bonus=0.0040,
        vol_damping_beta=0.50,
        april_ramp_days=1,
    ),
)


def _select_is_champion(rows: list[dict[str, Any]], *, exclude_names: set[str] | None = None) -> str:
    """Select best continuous variant strictly by in-sample risk-adjusted composite (zero OOS peeking)."""
    excl = exclude_names or set()
    cands = [r for r in rows if r["variant"] not in excl]
    if not cands:
        return rows[0]["variant"]

    def _is_obj(r: dict[str, Any]) -> float:
        is_sh = float(r.get("is_sharpe") or 0.0)
        is_eq_sh = float(r.get("is_eq_sharpe") or 0.0)
        is_cal = float(r.get("is_calmar") or 0.0)
        to_pen = max(0.0, float(r.get("ann_turnover") or 0.0) - 30.0) * 0.015
        return 0.45 * is_sh + 0.40 * is_eq_sh + 0.15 * min(is_cal, 4.0) - to_pen

    return max(cands, key=_is_obj)["variant"]


def run_continuous_portfolio_research_lab(
    cfg: SmallCapMLConfig,
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute Round-8 Refined Continuous Portfolio Control Lab (Read-Only, Zero Live Mutation)."""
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
    rt_seeds = max(int(cfg.n_seeds), 4) if is_full_history else int(cfg.n_seeds)

    if verbose:
        print(
            f"[ContinuousLab] Starting Round-8 Refined Continuous Portfolio Control Lab "
            f"({all_dates[0].date()}..{all_dates[-1].date()}, rt_seeds={rt_seeds})...",
            flush=True,
        )

    # 1. Causal universe and packed feature matrix
    with np.load(cfg.hetero_path, allow_pickle=True) as zh1, np.load(
        cfg.hetero_extra_path, allow_pickle=True
    ) as zh2:
        univ: CausalUniverseMasks = build_causal_liquid_universe(panel_data, zh1, zh2, all_dates, cfg)
        X_features = build_packed_smallcap_features(
            panel_data, zh1, zh2, univ.base_liquid, univ.smallcap_pool, univ.pv_mv, feature_set=cfg.feature_set
        )

    open_p = panel_data["open"].astype(np.float64)
    close_p = panel_data["close"].astype(np.float64)
    ret = panel_data["returns"].astype(np.float64)
    traded = panel_data["traded"].astype(bool)

    hold_mask_relaxed = univ.base_liquid & (univ.mv_rank <= 0.60) & (~univ.yjyg_landmine)

    # 2. Single-pass 4-seed right-tail ExtraTrees with decomposed horizon/head outputs (zero extra model)
    raw_tgts = {h: build_open_to_open_target(open_p, traded, univ.limit_up_open, h) for h in cfg.horizons}
    ind_tgts = {
        h: build_industry_residual_target(raw_tgts[h], univ.smallcap_pool, ind_codes, n_ind) for h in cfg.horizons
    }
    del raw_tgts

    min_tr_end = 160 if is_full_history else 100
    min_obs = 60 if is_full_history else 20
    min_grps = 12 if is_full_history else 5

    cfg_rt = replace(cfg, n_seeds=rt_seeds)
    if verbose:
        print(f"  [1/1] Training {rt_seeds}-seed decomposed right-tail ExtraTrees ({cfg.horizons}d)...", flush=True)
    rt_out = run_walkforward_decomposed_right_tail_extratrees(
        X_features,
        univ.smallcap_pool,
        univ.smallcap_pool,
        ind_tgts,
        univ.vol_20,
        all_dates,
        cfg_rt,
        predict_start_idx=predict_start_idx,
        min_train_end=min_tr_end,
        min_daily_obs=min_obs,
        min_groups=min_grps,
        verbose=verbose,
    )
    del X_features, ind_tgts
    gc.collect()

    # 3. Binary production regime vs Soft-Ramp & Flat-Top continuous regimes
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
    binary_scale = np.ones(len(all_dates), dtype=np.float64)
    binary_scale = np.where(frozen_liq, float(cfg.liquidity_frozen_scale), binary_scale)
    binary_scale = np.where(is_april, float(cfg.april_scale), binary_scale)
    binary_scale = np.where(effective_bear, 0.0, binary_scale)

    regimes = compute_smooth_macro_regimes(
        close_p,
        ret,
        traded,
        univ.base_liquid,
        univ.mv_rank,
        univ.limit_down,
        all_dates,
        in_bear=in_bear,
        bear_fast_exit=bear_fast_exit,
        frozen_liq=frozen_liq,
        margin_balance=panel_data.get("margin_balance"),
        margin_buy=panel_data.get("margin_buy"),
        liquidity_mode=cfg.liquidity_regime_mode,
        z_window=cfg.liquidity_z_window,
    )

    # 4. Macro ETF shields (production Top-2 vs full-saturation smooth shield)
    shields_dict, _ = build_shield_stress_series(all_dates, cfg)
    prod_sh_5 = shields_dict["normal"]["actual_macro_shield"][eval_mask]
    prod_sh_20 = shields_dict["stress"]["actual_macro_shield"][eval_mask]
    zero_sh = np.zeros(int(np.sum(eval_mask)), dtype=np.float64)

    smooth_sh_5_all, _, smooth_sh_to = build_smooth_macro_etf_shield_full(
        all_dates, cfg, cost_bps=cfg.effective_shield_cost_bps
    )
    smooth_sh_20_all, _, _ = build_smooth_macro_etf_shield_full(all_dates, cfg, cost_bps=20.0)
    _, _, prod_sh_to = build_macro_shield(all_dates, cfg)
    smooth_sh_5 = smooth_sh_5_all[eval_mask]
    smooth_sh_20 = smooth_sh_20_all[eval_mask]

    panel_eval = cache_to_market_panel(
        panel_data,
        idx_slice=eval_mask,
        causal_limits=(univ.limit_up, univ.limit_down, univ.limit_up_open, univ.limit_down_open),
    )
    del panel_data
    gc.collect()

    # Smooth score series: static production vs internal regime-adaptive routing
    rt_smooth = (
        rolling_mean(rt_out["prod_probit"], cfg.score_smooth_days, min_p=1)
        if cfg.score_smooth_days > 1
        else rt_out["prod_probit"]
    )
    off_smooth = (
        rolling_mean(rt_out["offense_probit"], cfg.score_smooth_days, min_p=1)
        if cfg.score_smooth_days > 1
        else rt_out["offense_probit"]
    )
    def_smooth = (
        rolling_mean(rt_out["defense_probit"], cfg.score_smooth_days, min_p=1)
        if cfg.score_smooth_days > 1
        else rt_out["defense_probit"]
    )
    tilt = regimes["offense_tilt"][:, None]
    internal_adaptive_smooth = np.where(
        np.isfinite(off_smooth) & np.isfinite(def_smooth),
        tilt * off_smooth + (1.0 - tilt) * def_smooth,
        rt_smooth,
    )

    w_topk_base = build_buffered_topk_weights(
        rt_smooth,
        univ.tradable_universe,
        sw_l1,
        top_k=cfg.top_k,
        sell_buffer_k=cfg.sell_buffer_k,
        max_ind_weight=cfg.max_ind_weight,
        min_hold_days=cfg.min_hold_days,
        check_every=cfg.check_every,
    )

    def _build_weights_for_spec(spec: ContinuousPortfolioSpec) -> np.ndarray:
        ap_mult = regimes["april_mult_ramp"] if spec.april_ramp_days > 0 else regimes["april_mult_hard"]
        if spec.regime_mode == "binary_prod":
            budget = binary_scale.copy()
            health_ref = np.where(binary_scale > 0.5, 0.85, 0.15)
        elif spec.regime_mode == "soft_ramp_prod":
            budget = regimes["soft_ramp_budget"] * ap_mult
            health_ref = np.clip(budget, 0.15, 0.90)
        else:
            budget = regimes["flat_top_budget"] * ap_mult
            health_ref = regimes["health_smooth"]

        if spec.allocator_mode == "buffered_topk":
            if spec.regime_mode == "binary_prod":
                return apply_regime_state_machine(
                    w_topk_base,
                    in_bear,
                    april_mask=is_april,
                    april_scale=cfg.april_scale,
                    bear_fast_exit=bear_fast_exit,
                    frozen_liquidity=frozen_liq,
                    frozen_scale=cfg.liquidity_frozen_scale,
                )
            return w_topk_base * budget[:, None]

        sc_use = internal_adaptive_smooth if spec.signal_mode == "internal_regime_adaptive" else rt_smooth
        gamma_series = spec.risk_aversion_base * (1.0 + spec.risk_aversion_stress_mult * np.maximum(0.0, 0.85 - health_ref))
        return build_continuous_optimized_weights(
            sc_use,
            ret,
            close_p,
            traded,
            univ.tradable_universe,
            hold_mask_relaxed,
            sw_l1,
            risk_budget=budget,
            risk_aversion_series=gamma_series,
            max_stock_weight=spec.max_stock_weight,
            max_ind_weight=spec.max_ind_weight,
            turnover_penalty=spec.turnover_penalty,
            trend_hold_mult=spec.trend_hold_mult,
            trend_alpha_bonus=spec.trend_alpha_bonus,
            vol_damping_beta=spec.vol_damping_beta,
            cov_shrinkage=spec.cov_shrinkage,
            candidate_pool_k=spec.candidate_pool_k,
        )

    def _simulate_variant(
        name: str,
        w_full: np.ndarray,
        *,
        shield_mode: ShieldMode,
        slippage_bps: float = 8.0,
        compute_structure: bool = True,
    ) -> dict[str, Any]:
        sim_cfg = SimConfig(
            initial_capital=cfg.initial_capital,
            target_vol=0.25,
            use_instrument_vol_target=False,
            use_strategy_vol_target=False,
            max_leverage=1.0,
            allow_short=False,
            execution_price="next_open",
            rebalance_freq="daily",
            rebalance_buffer=cfg.rebalance_buffer,
            lock_suspended=True,
            enforce_price_limits=True,
            lot_size=cfg.lot_size,
            max_adv_pct=cfg.max_adv_pct,
            commission_bps=cfg.commission_bps,
            slippage_bps=slippage_bps,
            stamp_duty_bps=cfg.stamp_duty_bps,
            trading_days_per_year=cfg.trading_days_per_year,
        )
        w_ev = w_full[eval_mask]
        eq_res = simulate_exposures(panel_eval, w_ev, sim_cfg, name=name)
        eq_r = eq_res.portfolio["capital_return"].to_numpy(dtype=np.float64)
        eq_open_lev = eq_res.portfolio["open_leverage"].to_numpy(dtype=np.float64)
        ann_to = float(eq_res.portfolio["turnover"].mean() * float(cfg.trading_days_per_year))
        active_eq = np.sum(w_ev, axis=1) > 1e-4
        orders_wk = count_weekly_orders(w_ev, active_eq)

        sh_r = (
            (smooth_sh_5 if slippage_bps <= 12.0 else smooth_sh_20)
            if shield_mode == "smooth_shield_full"
            else (prod_sh_5 if slippage_bps <= 12.0 else prod_sh_20)
        )
        sh_cost = cfg.effective_shield_cost_bps if slippage_bps <= 12.0 else 20.0
        tot_r = overlay_idle_cash_with_etf(eq_r, eq_open_lev, sh_r, sh_cost, aligned_at_open=True)
        cash_r = overlay_idle_cash_with_etf(eq_r, eq_open_lev, zero_sh, 0.0, aligned_at_open=True)

        tot_s = pd.Series(tot_r, index=eval_dates)
        eq_s = pd.Series(cash_r, index=eval_dates)
        m_full = compute_perf_summary(tot_s, cfg.trading_days_per_year)
        m_is = compute_perf_summary(tot_s.iloc[is_slice], cfg.trading_days_per_year) if np.any(is_slice) else {}
        m_oos = compute_perf_summary(tot_s.iloc[oos_slice], cfg.trading_days_per_year) if np.any(oos_slice) else {}
        m_eq_full = compute_perf_summary(eq_s, cfg.trading_days_per_year)
        m_eq_is = compute_perf_summary(eq_s.iloc[is_slice], cfg.trading_days_per_year) if np.any(is_slice) else {}
        m_eq_oos = compute_perf_summary(eq_s.iloc[oos_slice], cfg.trading_days_per_year) if np.any(oos_slice) else {}

        summary = {
            "variant": name,
            "full_cagr_pct": m_full.get("CAGR%"),
            "full_sharpe": m_full.get("Sharpe"),
            "full_mdd_pct": m_full.get("MDD%"),
            "full_calmar": m_full.get("Calmar"),
            "is_cagr_pct": m_is.get("CAGR%"),
            "is_sharpe": m_is.get("Sharpe"),
            "is_calmar": m_is.get("Calmar"),
            "oos_cagr_pct": m_oos.get("CAGR%"),
            "oos_sharpe": m_oos.get("Sharpe"),
            "oos_mdd_pct": m_oos.get("MDD%"),
            "oos_calmar": m_oos.get("Calmar"),
            "eq_full_cagr_pct": m_eq_full.get("CAGR%"),
            "is_eq_sharpe": m_eq_is.get("Sharpe"),
            "oos_eq_cagr_pct": m_eq_oos.get("CAGR%"),
            "oos_eq_sharpe": m_eq_oos.get("Sharpe"),
            "oos_eq_mdd_pct": m_eq_oos.get("MDD%"),
            "ann_turnover": round(ann_to, 2),
            "orders_wk": round(orders_wk, 2),
            "avg_lev_pct": round(float(np.mean(eq_open_lev) * 100.0), 1),
        }

        struct: dict[str, Any] = {}
        trade_prof: dict[str, Any] = {}
        if compute_structure:
            struct = {"variant": name, **audit_portfolio_structure(w_full, ret, traded, eval_mask)}
            tp = compute_trade_profit_profile(eq_res.units, panel_eval.open)
            trade_prof = {"variant": name, **tp}

        return {
            "summary": summary,
            "structure": struct,
            "trade_profile": trade_prof,
            "tot_r": tot_r,
            "eq_r": cash_r,
            "yearly_shield": {int(k): float(v) for k, v in compute_yearly_returns(tot_s).items()},
            "yearly_cash": {int(k): float(v) for k, v in compute_yearly_returns(eq_s).items()},
        }

    # 5. Controlled Ablation Ladder
    ablation_rows: list[dict[str, Any]] = []
    structure_rows: list[dict[str, Any]] = []
    trade_rows: list[dict[str, Any]] = []
    variant_evals: dict[str, dict[str, Any]] = {}
    variant_weights: dict[str, np.ndarray] = {}
    spec_map = {s.name: s for s in ABLATION_LADDER_SPECS}

    for spec in ABLATION_LADDER_SPECS:
        t_v = time.time()
        w_v = _build_weights_for_spec(spec)
        ev = _simulate_variant(spec.name, w_v, shield_mode=spec.shield_mode, slippage_bps=8.0, compute_structure=True)
        row = {"stage": spec.stage, **ev["summary"]}
        ablation_rows.append(row)
        structure_rows.append(ev["structure"])
        trade_rows.append(ev["trade_profile"])
        variant_evals[spec.name] = ev
        variant_weights[spec.name] = w_v
        if verbose:
            print(
                f"  [Ablation] {spec.name:34s} | OOS Sh={row['oos_sharpe']} CAGR={row['oos_cagr_pct']}% "
                f"MDD={row['oos_mdd_pct']}% | EqOOS Sh={row['oos_eq_sharpe']} | TO={row['ann_turnover']} "
                f"({time.time() - t_v:.1f}s)",
                flush=True,
            )

    # 6. Standalone Macro ETF Shield Comparison
    sh_prod_s = pd.Series(prod_sh_5, index=eval_dates)
    sh_smooth_s = pd.Series(smooth_sh_5, index=eval_dates)
    shield_comparison = [
        {
            "shield": "prod_top2_macro_shield",
            **compute_perf_summary(sh_prod_s, cfg.trading_days_per_year),
            "OOS_Sharpe": compute_perf_summary(sh_prod_s.iloc[oos_slice], cfg.trading_days_per_year).get("Sharpe")
            if np.any(oos_slice)
            else None,
            "OOS_CAGR%": compute_perf_summary(sh_prod_s.iloc[oos_slice], cfg.trading_days_per_year).get("CAGR%")
            if np.any(oos_slice)
            else None,
            "Ann_TO": round(prod_sh_to, 2),
        },
        {
            "shield": "smooth_full_sat_macro_shield",
            **compute_perf_summary(sh_smooth_s, cfg.trading_days_per_year),
            "OOS_Sharpe": compute_perf_summary(sh_smooth_s.iloc[oos_slice], cfg.trading_days_per_year).get("Sharpe")
            if np.any(oos_slice)
            else None,
            "OOS_CAGR%": compute_perf_summary(sh_smooth_s.iloc[oos_slice], cfg.trading_days_per_year).get("CAGR%")
            if np.any(oos_slice)
            else None,
            "Ann_TO": round(smooth_sh_to, 2),
        },
    ]

    # 7. Strict IS-Selected Champion Blind OOS Stress Showdown (8 bps vs 20 bps)
    is_champ_name = _select_is_champion(ablation_rows, exclude_names={"prod_baseline", "shield_smooth_full_only"})
    key_finalists = list(
        dict.fromkeys(
            [
                "prod_baseline",
                "opt_damped_asym_trend_hold",
                "full_damped_soft_ramp_prod_sh",
                "full_damped_soft_ramp_smooth_sh",
                "full_damped_flat_top_smooth_sh",
                is_champ_name,
            ]
        )
    )
    stress_rows: list[dict[str, Any]] = []
    for nm in key_finalists:
        sp = spec_map[nm]
        for slip in (8.0, 20.0):
            ev_s = (
                variant_evals[nm]
                if slip == 8.0
                else _simulate_variant(nm, variant_weights[nm], shield_mode=sp.shield_mode, slippage_bps=slip, compute_structure=False)
            )
            stress_rows.append(
                {
                    "variant": nm,
                    "is_selected": nm == is_champ_name,
                    "slippage_bps": int(slip),
                    **{k: v for k, v in ev_s["summary"].items() if k != "variant"},
                }
            )

    # 8. Parameter Neighborhood Plateau Audit around IS-Selected Champion
    champ_spec = spec_map[is_champ_name]
    plateau_specs: list[tuple[str, ContinuousPortfolioSpec]] = [("is_champion_center", champ_spec)]
    if champ_spec.allocator_mode == "cov_l1_convex":
        plateau_specs.extend(
            [
                ("gamma_1.2", replace(champ_spec, risk_aversion_base=1.2)),
                ("gamma_2.2", replace(champ_spec, risk_aversion_base=2.2)),
                ("kappa_80bps", replace(champ_spec, turnover_penalty=0.0080)),
                ("kappa_150bps", replace(champ_spec, turnover_penalty=0.0150)),
                ("vol_beta_0.25", replace(champ_spec, vol_damping_beta=0.25)),
                ("vol_beta_0.75", replace(champ_spec, vol_damping_beta=0.75)),
                ("max_w_6pct", replace(champ_spec, max_stock_weight=0.06)),
                ("max_w_10pct", replace(champ_spec, max_stock_weight=0.10)),
            ]
        )

    plateau_rows: list[dict[str, Any]] = []
    for p_label, p_spec in plateau_specs:
        w_p = variant_weights[is_champ_name] if p_label == "is_champion_center" else _build_weights_for_spec(p_spec)
        ev_p = (
            variant_evals[is_champ_name]
            if p_label == "is_champion_center"
            else _simulate_variant(p_label, w_p, shield_mode=p_spec.shield_mode, slippage_bps=8.0, compute_structure=False)
        )
        plateau_rows.append({"perturbation": p_label, **{k: v for k, v in ev_p["summary"].items() if k != "variant"}})

    # 9. Crisis Windows & Calendar-Year Returns
    crisis_map = {nm: variant_evals[nm]["tot_r"] for nm in key_finalists}
    crisis_rows = compute_window_metrics(eval_dates, crisis_map, windows=CRISIS_WINDOWS)
    yearly_shield = [{"variant": nm, **variant_evals[nm]["yearly_shield"]} for nm in key_finalists]
    yearly_cash = [{"variant": nm, **variant_evals[nm]["yearly_cash"]} for nm in key_finalists]

    elapsed = round(time.time() - t0, 1)
    if verbose:
        print(
            f"[ContinuousLab] Round-8 completed in {elapsed:.1f}s. IS-selected champion: {is_champ_name}",
            flush=True,
        )

    return {
        "meta": {
            "is_selected_champion": is_champ_name,
            "n_ablation_variants": len(ablation_rows),
            "n_plateau_checks": len(plateau_rows),
            "rt_seeds": rt_seeds,
            "def_seeds": 0,
            "elapsed_sec": elapsed,
        },
        "ablation_ladder": ablation_rows,
        "portfolio_structure_audit": structure_rows,
        "trade_profit_profiles": trade_rows,
        "shield_comparison": shield_comparison,
        "stress_showdown": stress_rows,
        "plateau_audit": plateau_rows,
        "crisis_window_audit": crisis_rows,
        "yearly_returns_with_shield": yearly_shield,
        "yearly_returns_zero_cash": yearly_cash,
    }
