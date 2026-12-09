"""Round-7 Continuous Portfolio Control & Asset-Specific Optimization Lab (Read-Only).

Replaces rigid binary regime switches, static Probit ranking, and equal-weight Top-K
buckets with a unified, strictly causal continuous portfolio control architecture
(zero mutation to live production strategy files):

1. Rigidity & Crowding Forensic Audit on the current production baseline (pairwise
   holding correlation, PC1 variance share, diversification ratio, effective stock count,
   and 0%/100% cliff switch diagnostics).
2. Dual-Engine Walk-Forward Signal Extraction:
   - Production 4-seed Right-Tail ExtraTrees (10/20/40d industry residual) with exact
     prediction mean PLUS epistemic uncertainty (cross-seed & cross-horizon disagreement)
     and cross-sectional opportunity dispersion.
   - 2-seed Low-Volatility Defense ExtraTrees (5/10/20d beta+industry residual, vol-scaled)
     for smooth regime-adaptive offense/defense signal blending.
3. Causal Shrunk Covariance Estimation (EWMA + Ledoit-Wolf constant-correlation target)
   and a pure-NumPy deterministic 3-way ADMM convex optimizer with L1 turnover penalty,
   per-stock dynamic upper bounds, Shenwan L1 industry caps, and total risk budget.
4. Continuous Macro Risk Budget & Dynamic Risk Aversion (asymmetric fast-defense /
   steady-recovery damping, replacing 0/1 bear & frozen-liquidity cliffs), plus
   asset-specific April fundamental safety filtering and smooth macro ETF shield.
5. Controlled Ablation Ladder, Diversification & Trade Payoff Comparison, IS-Selected
   Blind OOS Stress Showdown (8 bps / 20 bps slippage x Actual Shield / 0% Cash),
   Parameter Plateau Audit, Crisis Windows, and Calendar-Year Attribution.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import gc
import time
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
import pandas as pd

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
    build_beta_ind_residual_target,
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

RegimeControlMode = Literal["binary_prod", "continuous_risk_budget"]
AprilPolicyMode = Literal["zero_all", "asset_safety_cap40", "asset_safety_full"]
SignalSourceMode = Literal["prod_probit", "conviction_calibrated", "regime_adaptive_dual"]
AllocatorMode = Literal["buffered_topk", "cov_l1_convex"]
ShieldMode = Literal["prod_shield", "smooth_shield"]


@dataclass(frozen=True)
class ContinuousPortfolioSpec:
    """Declarative specification for a controlled continuous-control ablation variant."""

    name: str
    stage: str
    description: str
    signal_mode: SignalSourceMode = "prod_probit"
    allocator_mode: AllocatorMode = "buffered_topk"
    regime_mode: RegimeControlMode = "binary_prod"
    april_mode: AprilPolicyMode = "zero_all"
    shield_mode: ShieldMode = "prod_shield"
    max_stock_weight: float = 0.08
    max_ind_weight: float = 0.25
    risk_aversion_base: float = 2.5
    risk_aversion_stress_mult: float = 1.5
    turnover_penalty: float = 0.0055
    cov_shrinkage: float = 0.35
    uncertainty_aversion: float = 0.35
    damping_down: float = 0.45
    damping_up: float = 0.22
    budget_deadband: float = 0.04
    relax_hold_mv_pct: float = 0.60


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _project_capped_simplex_le(
    v: np.ndarray,
    upper: np.ndarray,
    cap: float,
    *,
    n_bisect: int = 24,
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
    n_bisect: int = 20,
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
        y_base[g_idx] = _project_capped_simplex_le(shifted[g_idx], u[g_idx], ind_cap, n_bisect=20)
    return y_base


def solve_l1_turnover_mv_qp(
    alpha: np.ndarray,
    cov: np.ndarray,
    prev_w: np.ndarray,
    upper: np.ndarray,
    group_codes: np.ndarray,
    *,
    risk_aversion: float = 2.5,
    turnover_penalty: float = 0.0055,
    ind_cap: float = 0.25,
    budget_cap: float = 1.0,
    max_iter: int = 60,
    tol: float = 2e-5,
) -> np.ndarray:
    """Solve min_{w in F} 0.5*gamma*w'Sigma*w - alpha'w + kappa*||w - prev_w||_1 via 3-way ADMM.

    Pure-NumPy/SciPy deterministic solver requiring zero third-party QP packages. Every iterate
    projects onto the exact feasible set F (box + industry caps + total budget cap),
    while the L1 block yields an exact no-trade deadband around `prev_w`.
    """
    from scipy.linalg import cho_factor, cho_solve

    n = len(alpha)
    if n == 0 or budget_cap <= 1e-10:
        return np.zeros(n, dtype=np.float64)

    u = np.where(np.isfinite(upper) & (upper > 0.0), upper, 0.0).astype(np.float64)
    if float(np.sum(u)) <= 1e-10:
        return np.zeros(n, dtype=np.float64)

    a = np.where(np.isfinite(alpha), alpha, 0.0).astype(np.float64)
    wp = np.where(np.isfinite(prev_w) & (prev_w > 0.0), prev_w, 0.0).astype(np.float64)
    gamma = max(float(risk_aversion), 1e-4)
    kappa = max(float(turnover_penalty), 0.0)

    # Symmetrize covariance and add tiny diagonal ridge for guaranteed SPD factorization
    sig = 0.5 * (cov + cov.T)
    diag_med = float(np.median(np.maximum(np.diag(sig), 1e-6)))
    rho = max(gamma * diag_med * 1.5, 0.04)

    mat = gamma * sig + (2.0 * rho) * np.eye(n, dtype=np.float64)
    c_fac = cho_factor(mat, lower=True, check_finite=False)

    _, inv_g = np.unique(group_codes, return_inverse=True)
    n_g = int(np.max(inv_g)) + 1 if n > 0 else 0
    group_slices = [np.flatnonzero(inv_g == g) for g in range(n_g)]

    # Warm-start from feasible projection of previous holdings
    y = project_feasible_portfolio_weights(wp, u, inv_g, n_g, group_slices, ind_cap, budget_cap)
    z = y.copy()
    uz = np.zeros(n, dtype=np.float64)
    uy = np.zeros(n, dtype=np.float64)
    tau = kappa / rho

    for it in range(max_iter):
        rhs = a + rho * (z - uz) + rho * (y - uy)
        x = cho_solve(c_fac, rhs, check_finite=False)

        # L1 proximal step (exact soft-thresholding centered at prev_w)
        v_z = x + uz - wp
        z_new = wp + np.sign(v_z) * np.maximum(np.abs(v_z) - tau, 0.0)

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

    # Snap tiny numerical noise inside L1 deadband back to exact prev_w if still feasible
    w_out = y.copy()
    if kappa > 0.0:
        snapped = np.where((wp > 0.0) & (np.abs(w_out - wp) < 0.0020) & (wp <= u + 1e-12), wp, w_out)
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
    horizon_scale: float = 20.0,
    min_daily_vol: float = 0.012,
    max_daily_vol: float = 0.085,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate causal EWMA Ledoit-Wolf constant-correlation shrunk covariance matrix.

    Args:
        ret_window: `(L, m)` matrix of historical daily returns strictly up to day `t`.
        half_life: Exponential decay half-life in trading days.
        shrinkage: Convex weight on the constant-correlation shrinkage target.
        horizon_scale: Multiplier converting daily covariance to holding-horizon scale.

    Returns:
        `(cov_scaled, daily_vol)` where `cov_scaled` is `(m, m)` SPD and `daily_vol` is `(m,)`.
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
    # Cross-sectional mean imputation for isolated missing/halted cells avoids zero-vol artifacts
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

    # Extract correlation matrix cleanly and shrink off-diagonals toward constant correlation target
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

    cov_daily = shrunk_corr * np.outer(daily_vol, daily_vol)
    # Guarantee positive definiteness even in extreme degenerate inputs
    cov_daily = 0.5 * (cov_daily + cov_daily.T) + (1e-6 * np.eye(m, dtype=np.float64))
    return cov_daily * float(horizon_scale), daily_vol


def compute_continuous_macro_state(
    close_p: np.ndarray,
    ret: np.ndarray,
    traded: np.ndarray,
    base_mask: np.ndarray,
    mv_rank: np.ndarray,
    limit_down: np.ndarray,
    dates: pd.DatetimeIndex,
    *,
    margin_balance: np.ndarray | None = None,
    margin_buy: np.ndarray | None = None,
    liquidity_mode: str = "margin_open",
    z_window: int = 120,
    damping_down: float = 0.45,
    damping_up: float = 0.22,
    budget_deadband: float = 0.04,
) -> dict[str, np.ndarray]:
    """Compute strictly causal continuous macro health, risk budget, and offense-vs-defense tilt.

    Every sub-indicator is a smooth monotone transform of trailing market internals with zero
    cliff thresholds. Asymmetric EMA damping reduces whipsaw on recoveries while cutting
    exposure swiftly during systemic crashes.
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
    sc_ret5 = np.where(np.isfinite(prev_sc5) & (prev_sc5 > 0.0), sc_nav / np.where(prev_sc5 > 0.0, prev_sc5, 1.0) - 1.0, 0.0)

    # 1. Volatility-normalized trend t-stats (smooth, scale-invariant)
    v_sc20 = np.maximum(np.where(np.isfinite(sc_vol20), sc_vol20, 0.015), 0.008) * np.sqrt(20.0)
    v_sc60 = np.maximum(np.where(np.isfinite(sc_vol60), sc_vol60, 0.015), 0.008) * np.sqrt(60.0)
    v_mk60 = np.maximum(np.where(np.isfinite(mkt_vol60), mkt_vol60, 0.012), 0.006) * np.sqrt(60.0)

    t_sc20 = np.where(np.isfinite(sc_ma20) & (sc_ma20 > 0.0), (sc_nav / np.where(sc_ma20 > 0.0, sc_ma20, 1.0) - 1.0) / v_sc20, 0.0)
    t_sc60 = np.where(np.isfinite(sc_ma60) & (sc_ma60 > 0.0), (sc_nav / np.where(sc_ma60 > 0.0, sc_ma60, 1.0) - 1.0) / v_sc60, 0.0)
    t_mk60 = np.where(np.isfinite(mkt_ma60) & (mkt_ma60 > 0.0), (mkt_nav / np.where(mkt_ma60 > 0.0, mkt_ma60, 1.0) - 1.0) / v_mk60, 0.0)
    trend_z = 0.45 * t_sc20 + 0.35 * t_sc60 + 0.20 * t_mk60
    s_trend = np.asarray(_sigmoid(1.8 * trend_z), dtype=np.float64)

    # 2. Smooth market breadth
    tot_b = np.maximum(np.sum(base_mask, axis=1), 1)
    breadth = np.sum(base_mask & np.isfinite(ma20) & (close_p > ma20), axis=1) / tot_b
    s_breadth = np.asarray(_sigmoid(5.5 * (breadth - 0.45)), dtype=np.float64)

    # 3. Continuous liquidity score (aligned identically to margin_open / margin_lag1)
    s_liq = np.full(n_t, 0.65, dtype=np.float64)
    mbuy_z = np.zeros(n_t, dtype=np.float64)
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
        # Centered around z = -0.35 so normal liquidity is supportive, deep freeze smoothly contracts,
        # and capitulation rebound boosts recovery.
        cap_boost = np.where(np.isfinite(chg_arr) & (chg_arr < -0.05) & (mbuy_z > 0.3), 0.35, 0.0)
        s_liq = np.where(
            np.isfinite(z_arr),
            np.clip(np.asarray(_sigmoid(1.35 * (mbuy_z + 0.35)), dtype=np.float64) + cap_boost, 0.0, 1.0),
            0.65,
        )

    # 4. Smooth tail-panic / crash damping (replaces binary fast-crash fuse)
    ld_ratio = np.sum(base_mask & limit_down, axis=1).astype(np.float64) / tot_b
    ld_stress = np.asarray(_sigmoid(140.0 * (ld_ratio - 0.015)), dtype=np.float64)
    crash_stress = np.asarray(_sigmoid(45.0 * (-sc_ret5 - 0.050)), dtype=np.float64)
    vol_ratio = np.where(
        np.isfinite(sc_vol20) & np.isfinite(sc_vol60) & (sc_vol60 > 1e-6),
        sc_vol20 / np.where(sc_vol60 > 1e-6, sc_vol60, 1.0),
        1.0,
    )
    vol_stress = np.asarray(_sigmoid(3.5 * (vol_ratio - 1.45)), dtype=np.float64)
    panic_factor = np.clip(1.0 - 0.60 * (ld_stress * crash_stress) - 0.25 * ld_stress - 0.15 * vol_stress, 0.05, 1.0)

    # Composite raw macro health in [0, 1]
    raw_health = np.clip((0.45 * s_trend + 0.20 * s_breadth + 0.35 * s_liq) * panic_factor, 0.0, 1.0)

    # Ignition override lift when strong liquidity surge breaks out of bear trough
    ignite_lift = np.asarray(_sigmoid(2.2 * (mbuy_z - 1.5)), dtype=np.float64) * 0.45
    raw_health = np.clip(np.maximum(raw_health, raw_health + ignite_lift * (1.0 - raw_health)), 0.0, 1.0)

    # Asymmetric EMA damping: fast defense on deterioration, measured re-risking on recovery
    health_smooth = np.zeros(n_t, dtype=np.float64)
    if n_t > 0:
        health_smooth[0] = raw_health[0]
        for t in range(1, n_t):
            a = damping_down if raw_health[t] < health_smooth[t - 1] else damping_up
            # Allow extra emergency deceleration during acute limit-down panics
            if panic_factor[t] < 0.45 and raw_health[t] < health_smooth[t - 1]:
                a = min(0.85, max(a, 0.70))
            health_smooth[t] = (1.0 - a) * health_smooth[t - 1] + a * raw_health[t]

    # Map smoothed health onto continuous risk budget [0, 1] with clean extremes
    # health <= 0.22 -> 0% (deep bear/freeze); health >= 0.68 -> 100% (healthy bull/normal)
    raw_budget = np.clip((health_smooth - 0.22) / (0.68 - 0.22), 0.0, 1.0)
    # Apply deadband hysteresis to prevent meaningless tiny daily ETF cash flips
    risk_budget = np.zeros(n_t, dtype=np.float64)
    if n_t > 0:
        risk_budget[0] = raw_budget[0]
        for t in range(1, n_t):
            if (
                raw_budget[t] <= 0.02
                or raw_budget[t] >= 0.98
                or abs(raw_budget[t] - risk_budget[t - 1]) >= budget_deadband
            ):
                risk_budget[t] = raw_budget[t]
            else:
                risk_budget[t] = risk_budget[t - 1]

    # Smooth offense-vs-defense blend weight in [0.35, 0.90]
    offense_weight = 0.35 + 0.55 * health_smooth

    return {
        "s_trend": s_trend,
        "s_breadth": s_breadth,
        "s_liq": s_liq,
        "panic_factor": panic_factor,
        "raw_health": raw_health,
        "health_smooth": health_smooth,
        "risk_budget": risk_budget,
        "offense_weight": offense_weight,
        "sc_vol20": np.where(np.isfinite(sc_vol20), sc_vol20, 0.015),
    }


def build_asset_specific_april_safety(
    dates: pd.DatetimeIndex,
    smallcap_pool: np.ndarray,
    hetero_data: dict[str, np.ndarray],
    hetero_extra_data: dict[str, np.ndarray],
    yjyg_landmine: np.ndarray,
    distress_causal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build smooth April calendar intensity (T,) and causal per-stock earnings safety (T, N).

    Calendar intensity ramps smoothly across late March (day >= 25) -> full April -> early May
    instead of jumping 100% -> 0% overnight on April 1. Per-stock safety blends 5 strictly
    point-in-time fundamental quality factors so high-quality earnings stocks can retain
    bounded exposure while distressed/loss-prone small-caps are driven to zero.
    """
    n_t, n_s = smallcap_pool.shape
    dates_naive = dates.tz_localize(None) if dates.tz is not None else dates

    # Smooth calendar intensity in [0, 1] peaking in April
    april_intensity = np.zeros(n_t, dtype=np.float64)
    for t, dt in enumerate(dates_naive):
        m, d = int(dt.month), int(dt.day)
        if m == 4:
            april_intensity[t] = 1.0
        elif m == 3 and d >= 25:
            april_intensity[t] = float(d - 24) / 7.0
        elif m == 5 and d <= 5:
            april_intensity[t] = max(0.0, 1.0 - float(d) / 6.0)

    # Strictly causal PIT earnings quality composite in [0, 1]
    parts: list[np.ndarray] = []
    for src, key in (
        (hetero_extra_data, "pit_prof_streak"),
        (hetero_extra_data, "pit_np_yoy"),
        (hetero_extra_data, "pit_cash_conv"),
        (hetero_data, "pit_roe_chg_yoy"),
        (hetero_data, "yjyg_surp_vs_prev"),
    ):
        if key in src:
            arr = np.asarray(src[key], dtype=np.float64)
            if arr.shape == (n_t, n_s):
                rk = fast_cs_rank(arr, mask=smallcap_pool, pct=True)
                parts.append(np.where(np.isfinite(rk), rk, 0.5))

    if parts:
        safety_raw = np.mean(np.stack(parts, axis=0), axis=0)
    else:
        safety_raw = np.full((n_t, n_s), 0.5, dtype=np.float64)

    # Hard zero on earnings landmines and financial distress
    bad = yjyg_landmine | distress_causal
    safety_score = np.where(bad, 0.0, np.clip((safety_raw - 0.45) / 0.50, 0.0, 1.0))
    return april_intensity, safety_score


def run_walkforward_uncertainty_right_tail_extratrees(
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
) -> dict[str, np.ndarray]:
    """Train exact production 4-seed right-tail ExtraTrees while capturing epistemic uncertainty.

    Produces:
    - `prod_probit`: Bit-for-bit identical score to `train_smallcap_ml_ensemble` (right_tail_extratrees).
    - `raw_alpha_z`: Cross-sectional raw expected return strength preserving daily dispersion.
    - `uncertainty`: Cross-seed + cross-horizon + reg/cls disagreement (higher = less certain).
    """
    n_t, n_s, _ = X_stack.shape
    horizons = tuple(cfg.horizons)
    n_seeds = int(cfg.n_seeds)
    et_ff = 0.35 if cfg.feature_set == "extended" else 0.40

    out_reg = {f"l2_raw_h{h}": np.full((n_t, n_s), np.nan, dtype=np.float32) for h in horizons}
    out_reg_std = {f"l2_raw_h{h}": np.full((n_t, n_s), np.nan, dtype=np.float32) for h in horizons}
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
                    for key, bs in step_reg.items():
                        preds_s = np.stack([b.predict(Xt_blk, num_threads=cfg.num_threads) for b in bs], axis=0)
                        mean32 = np.mean(preds_s, axis=0).astype(np.float32)
                        std32 = (np.std(preds_s, axis=0, ddof=1) if len(bs) > 1 else np.zeros(a1 - a0)).astype(np.float32)
                        for t in range(p_start, t1):
                            ta, tb = int(X_stack.offsets[t]), int(X_stack.offsets[t + 1])
                            if tb <= ta:
                                continue
                            cols = X_stack.col_s[ta:tb]
                            ok = pred_mask[t, cols]
                            if np.any(ok):
                                out_reg[key][t, cols[ok]] = mean32[ta - a0 : tb - a0][ok]
                                out_reg_std[key][t, cols[ok]] = std32[ta - a0 : tb - a0][ok]
                    for key, bs in step_cls.items():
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
                                out_cls[key][t, cols[ok]] = pred32[ta - a0 : tb - a0][ok]
            else:
                for t in range(p_start, t1):
                    idx = np.flatnonzero(pred_mask[t])
                    if len(idx) == 0:
                        continue
                    Xt = X_stack[t, idx, :]
                    for key, bs in step_reg.items():
                        preds_s = np.stack([b.predict(Xt, num_threads=cfg.num_threads) for b in bs], axis=0)
                        out_reg[key][t, idx] = np.mean(preds_s, axis=0).astype(np.float32)
                        out_reg_std[key][t, idx] = (
                            np.std(preds_s, axis=0, ddof=1) if len(bs) > 1 else np.zeros(len(idx))
                        ).astype(np.float32)
                    for key, bs in step_cls.items():
                        pred = np.zeros(len(idx), dtype=np.float64)
                        for b in bs:
                            pred += b.predict(Xt, num_threads=cfg.num_threads)
                        out_cls[key][t, idx] = (pred / float(len(bs))).astype(np.float32)

        if verbose and ((k + 1) % 9 == 0 or k == n_steps - 1):
            print(
                f"    [right_tail_uncertainty] refit {k + 1}/{n_steps} ({dates[t0].strftime('%Y-%m-%d')}) "
                f"elapsed={time.time() - t_s:.1f}s",
                flush=True,
            )

    # Exact production Probit ensemble score
    sc_et = combine_gbdt_horizons(
        out_reg, pred_mask, horizons=horizons, horizon_weights=cfg.horizon_weights, objs=("l2_raw",)
    )
    sc_cls = combine_asymmetric_classifier_horizons(
        out_cls, pred_mask, w_bot=cfg.asym_bot_weight, horizons=horizons, horizon_weights=cfg.horizon_weights
    )
    probit_reg = probit_rank_score(sc_et, pred_mask)
    probit_cls = probit_rank_score(sc_cls, pred_mask)
    prod_probit = cfg.right_tail_reg_weight * probit_reg + cfg.right_tail_cls_weight * probit_cls

    # Cross-horizon rank agreement + cross-seed normalized dispersion -> epistemic uncertainty
    h_ranks = [fast_cs_rank(out_reg[f"l2_raw_h{h}"].astype(np.float64), mask=pred_mask, pct=True) for h in horizons]
    h_stack = np.stack(h_ranks, axis=0)
    h_fin = np.isfinite(h_stack)
    h_cnt = np.sum(h_fin, axis=0)
    h_mean = np.where(h_cnt > 0, np.sum(np.where(h_fin, h_stack, 0.0), axis=0) / np.maximum(h_cnt, 1), np.nan)
    h_var = np.where(
        h_cnt > 1,
        np.sum(np.where(h_fin, (h_stack - np.where(h_fin, h_mean[None, :, :], 0.0)) ** 2, 0.0), axis=0)
        / np.maximum(h_cnt, 1),
        np.nan,
    )
    h_disagree = np.sqrt(np.maximum(h_var, 0.0))

    head_disagree = np.abs(
        fast_cs_rank(sc_et, mask=pred_mask, pct=True) - fast_cs_rank(sc_cls, mask=pred_mask, pct=True)
    )

    def _safe_row_std(arr2d: np.ndarray, m2d: np.ndarray) -> np.ndarray:
        ok = m2d & np.isfinite(arr2d)
        cnt = np.sum(ok, axis=1, keepdims=True)
        mu = np.where(cnt > 0, np.sum(np.where(ok, arr2d, 0.0), axis=1, keepdims=True) / np.maximum(cnt, 1), 0.0)
        var = np.where(
            cnt > 1,
            np.sum(np.where(ok, (arr2d - mu) ** 2, 0.0), axis=1, keepdims=True) / np.maximum(cnt, 1),
            np.nan,
        )
        return np.sqrt(np.maximum(var, 0.0))

    seed_std_acc = np.zeros((n_t, n_s), dtype=np.float64)
    raw_pred_acc = np.zeros((n_t, n_s), dtype=np.float64)
    for h, hw in zip(horizons, cfg.horizon_weights):
        rp = out_reg[f"l2_raw_h{h}"].astype(np.float64)
        rs = out_reg_std[f"l2_raw_h{h}"].astype(np.float64)
        # Normalize seed std by cross-sectional prediction std on day t (strictly causal)
        row_sd = _safe_row_std(rp, pred_mask)
        row_sd = np.where(np.isfinite(row_sd) & (row_sd > 1e-6), row_sd, 1.0)
        seed_std_acc += hw * np.where(np.isfinite(rs), rs / row_sd, 0.0)
        raw_pred_acc += hw * np.where(np.isfinite(rp), rp, np.nan)

    # Cross-sectional opportunity dispersion factor: compares today's raw spread vs trailing 120d median
    day_spread = _safe_row_std(raw_pred_acc, pred_mask)[:, 0]
    med_spread = pd.Series(day_spread).rolling(120, min_periods=20).median().to_numpy(dtype=np.float64)
    disp_factor = np.where(
        np.isfinite(day_spread) & np.isfinite(med_spread) & (med_spread > 1e-6),
        np.clip(day_spread / np.where(med_spread > 1e-6, med_spread, 1.0), 0.70, 1.30),
        1.0,
    )

    # Standardized disagreement centered around cross-sectional median (~0.0 = high consensus, ~1.0+ = noisy)
    raw_unc = 0.45 * np.where(np.isfinite(h_disagree), h_disagree / 0.15, 0.0) + 0.35 * np.where(
        np.isfinite(head_disagree), head_disagree / 0.20, 0.0
    ) + 0.20 * np.clip(seed_std_acc, 0.0, 2.0)

    return {
        "prod_probit": prod_probit,
        "uncertainty": np.where(pred_mask, raw_unc, np.nan),
        "dispersion_factor": disp_factor,
        "sc_reg": sc_et,
        "sc_cls": sc_cls,
    }


def run_walkforward_defense_lowvol_extratrees(
    X_stack: np.ndarray | PackedFeatureMatrix,
    train_mask: np.ndarray,
    pred_mask: np.ndarray,
    targets: dict[int, np.ndarray],
    vol20: np.ndarray,
    dates: pd.DatetimeIndex,
    cfg: SmallCapMLConfig,
    *,
    n_seeds: int = 2,
    predict_start_idx: int = 0,
    min_train_end: int = 160,
    min_daily_obs: int = 60,
    min_groups: int = 12,
    seed_offset: int = 1409,
    verbose: bool = True,
) -> np.ndarray:
    """Train 2-seed beta+industry-neutral vol-scaled defense ExtraTrees on (5, 10, 20)d horizons."""
    n_t, n_s, _ = X_stack.shape
    horizons = (5, 10, 20)
    h_weights = (0.30, 0.45, 0.25)
    et_ff = 0.35 if cfg.feature_set == "extended" else 0.40

    out_reg = {f"l2_shp_h{h}": np.full((n_t, n_s), np.nan, dtype=np.float32) for h in horizons}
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
            st_stride = 5 if h <= 5 else 10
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
                clip_low=-0.20,
                clip_high=0.30,
                min_train_end=min_train_end,
                min_daily_obs=min_daily_obs,
                min_groups=min_groups,
            )
            if packed is None:
                continue
            X, y_raw, y_shp, w_row, grp = packed

            y_top15 = np.zeros(len(y_raw), dtype=np.float32)
            y_bot20 = np.zeros(len(y_raw), dtype=np.float32)
            pos = 0
            for g in grp:
                ys = y_shp[pos : pos + g]
                yr = y_raw[pos : pos + g]
                y_top15[pos : pos + g] = (ys >= np.quantile(ys, 0.85)).astype(np.float32)
                y_bot20[pos : pos + g] = (yr <= np.quantile(yr, 0.20)).astype(np.float32)
                pos += g

            seeds = tuple(seed_offset + k * 7 + h + 402 * s for s in range(n_seeds))
            ds = lgb.Dataset(
                X,
                label=y_shp,
                weight=w_row,
                params={"max_bin": 63, "verbose": -1, "num_threads": cfg.num_threads},
                free_raw_data=False,
            ).construct()
            step_reg[f"l2_shp_h{h}"] = [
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
                    for target_dict, step_dict in ((out_reg, step_reg), (out_cls, step_cls)):
                        for key, bs in step_dict.items():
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
                                    target_dict[key][t, cols[ok]] = pred32[ta - a0 : tb - a0][ok]
            else:
                for t in range(p_start, t1):
                    idx = np.flatnonzero(pred_mask[t])
                    if len(idx) == 0:
                        continue
                    Xt = X_stack[t, idx, :]
                    for target_dict, step_dict in ((out_reg, step_reg), (out_cls, step_cls)):
                        for key, bs in step_dict.items():
                            pred = np.zeros(len(idx), dtype=np.float64)
                            for b in bs:
                                pred += b.predict(Xt, num_threads=cfg.num_threads)
                            target_dict[key][t, idx] = (pred / float(len(bs))).astype(np.float32)

        if verbose and ((k + 1) % 9 == 0 or k == n_steps - 1):
            print(
                f"    [lowvol_defense] refit {k + 1}/{n_steps} ({dates[t0].strftime('%Y-%m-%d')}) "
                f"elapsed={time.time() - t_s:.1f}s",
                flush=True,
            )

    sc_reg = combine_gbdt_horizons(out_reg, pred_mask, horizons=horizons, horizon_weights=h_weights, objs=("l2_shp",))
    sc_cls = combine_asymmetric_classifier_horizons(
        out_cls, pred_mask, w_bot=0.50, horizons=horizons, horizon_weights=h_weights
    )
    return 0.55 * probit_rank_score(sc_reg, pred_mask) + 0.45 * probit_rank_score(sc_cls, pred_mask)


def build_smooth_macro_etf_shield(
    dates: pd.DatetimeIndex,
    cfg: SmallCapMLConfig,
    *,
    cost_bps: float | None = None,
) -> tuple[np.ndarray, pd.DataFrame, float]:
    """Build smooth continuous trend x inverse-volatility macro ETF shield (no Top-2 cliff)."""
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

    # Smooth trend strength relative to MA60 normalized by 60d volatility
    trend_dist = (nav_df / ma.replace(0.0, np.nan) - 1.0) / np.maximum(v60_eff / np.sqrt(4.0), 0.015)

    anchor_bond = "511260.SH"
    cash_etf = "511880.SH"
    w_out = np.zeros((n_t, len(cols)), dtype=np.float64)
    curr_w = np.zeros(len(cols), dtype=np.float64)
    curr_w[col_idx[anchor_bond]] = 1.0

    # Weekly smooth rebalance with EMA blending to avoid daily micro-churn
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
            # Safe harbor blends smoothly between 10Y Treasury and Money Market
            b10_ok = bool(elig_df[anchor_bond].iloc[t])
            td_b10 = float(trend_dist[anchor_bond].iloc[t]) if np.isfinite(trend_dist[anchor_bond].iloc[t]) else 0.5
            b10_share = float(_sigmoid(2.0 * td_b10)) if b10_ok else 0.0

            raw_sat = np.zeros(len(cols), dtype=np.float64)
            strengths: list[float] = []
            for c in pool:
                if not bool(elig_df[c].iloc[t]):
                    continue
                ms = float(mom_score[c].iloc[t]) if np.isfinite(mom_score[c].iloc[t]) else -1.0
                td = float(trend_dist[c].iloc[t]) if np.isfinite(trend_dist[c].iloc[t]) else -1.0
                pr = abs(float(prem_df[c].iloc[t]))
                v20 = float(vol20[c].iloc[t]) if np.isfinite(vol20[c].iloc[t]) else 0.15

                # Smooth ReLU trend-momentum conviction + smooth premium penalty
                tr_gate = float(_sigmoid(2.2 * td))
                mom_pos = max(0.0, ms)
                prem_mult = float(np.clip(1.0 - max(0.0, pr - 0.010) / 0.025, 0.0, 1.0))
                conv = (mom_pos ** 1.15) * tr_gate * prem_mult
                if conv > 0.02:
                    inv_v = 1.0 / max(v20, 0.07)
                    raw_sat[col_idx[c]] = conv * inv_v
                    strengths.append(conv)

            target_w = np.zeros(len(cols), dtype=np.float64)
            sat_sum = float(np.sum(raw_sat))
            if sat_sum > 1e-8:
                # Smoothly allocate up to 100% into trending satellites when conviction is strong;
                # park residual smoothly in safe harbor when few assets trend strongly.
                total_conv = float(np.sum(strengths))
                sat_fill = float(np.clip(total_conv / 0.85, 0.0, 1.0))
                w_sat = sat_fill * (raw_sat / sat_sum)
                # Cap single volatile ETF at 55% to prevent single-commodity concentration
                w_sat = np.minimum(w_sat, 0.55)
                used = float(np.sum(w_sat))
                target_w += w_sat
                rem = max(0.0, 1.0 - used)
            else:
                rem = 1.0

            target_w[col_idx[anchor_bond]] += rem * b10_share
            target_w[col_idx[cash_etf]] += rem * (1.0 - b10_share)

            # Smooth weekly transition (70% toward target if total shift >= 5%)
            if t == 0 or float(np.sum(np.abs(target_w - curr_w))) >= 0.05:
                curr_w = target_w if t == 0 else (0.30 * curr_w + 0.70 * target_w)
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
    traded: np.ndarray,
    entry_mask: np.ndarray,
    hold_mask: np.ndarray,
    sw_l1: np.ndarray,
    *,
    risk_budget: np.ndarray,
    risk_aversion_series: np.ndarray,
    uncertainty: np.ndarray | None = None,
    dispersion_factor: np.ndarray | None = None,
    april_intensity: np.ndarray | None = None,
    april_safety: np.ndarray | None = None,
    april_mode: AprilPolicyMode = "zero_all",
    max_stock_weight: float = 0.08,
    max_ind_weight: float = 0.25,
    turnover_penalty: float = 0.0055,
    cov_window: int = 60,
    cov_shrinkage: float = 0.35,
    uncertainty_aversion: float = 0.35,
    candidate_pool_k: int = 75,
    alpha_scale: float = 0.025,
) -> np.ndarray:
    """Build daily asset-specific portfolio weights via causal covariance-aware L1 convex QP."""
    n_t, n_s = score_mat.shape
    w_out = np.zeros((n_t, n_s), dtype=np.float64)
    groups = np.where(sw_l1 == "", "_OTHER", sw_l1)
    _, ind_codes_all = np.unique(groups, return_inverse=True)

    ret_clean = np.where(traded & np.isfinite(ret), ret, np.nan)
    prev_w = np.zeros(n_s, dtype=np.float64)

    for t in range(n_t):
        budget_t = float(np.clip(risk_budget[t], 0.0, 1.0))
        ap_int = float(april_intensity[t]) if april_intensity is not None else 0.0

        if april_mode == "zero_all" and ap_int >= 0.999:
            budget_t = 0.0
        elif april_mode == "asset_safety_cap40" and ap_int > 0.0:
            cap_ap = 1.0 - 0.60 * ap_int
            budget_t = min(budget_t, cap_ap)

        if budget_t <= 1e-4:
            prev_w = np.zeros(n_s, dtype=np.float64)
            w_out[t] = prev_w
            continue

        sc = score_mat[t]
        valid_entry = entry_mask[t] & np.isfinite(sc)
        held_idx = np.flatnonzero(prev_w > 1e-4)
        # Keep currently held stocks in the candidate set if still in hold_mask and traded
        valid_held = held_idx[hold_mask[t, held_idx]] if len(held_idx) > 0 else np.zeros(0, dtype=np.int64)

        entry_cands = np.flatnonzero(valid_entry)
        if len(entry_cands) < 5 and len(valid_held) == 0:
            prev_w = np.zeros(n_s, dtype=np.float64)
            w_out[t] = prev_w
            continue

        # Build effective conviction-adjusted score for candidate screening
        disp_t = float(dispersion_factor[t]) if dispersion_factor is not None else 1.0
        if len(entry_cands) > candidate_pool_k:
            order_e = entry_cands[np.argsort(-sc[entry_cands])[:candidate_pool_k]]
        else:
            order_e = entry_cands

        cands = np.unique(np.concatenate([order_e, valid_held])) if len(valid_held) > 0 else order_e
        if len(cands) == 0:
            prev_w = np.zeros(n_s, dtype=np.float64)
            w_out[t] = prev_w
            continue

        # Construct calibrated 20d expected alpha vector for candidates
        sc_c = sc[cands].astype(np.float64)
        finite_sc = np.isfinite(sc_c)
        if not np.any(finite_sc):
            prev_w = np.zeros(n_s, dtype=np.float64)
            w_out[t] = prev_w
            continue

        # If a held stock has NaN score (e.g. temporarily outside smallcap_pool), give it mild negative alpha
        sc_c = np.where(finite_sc, sc_c, -0.5)
        alpha_c = alpha_scale * disp_t * sc_c

        if uncertainty is not None and uncertainty_aversion > 0.0:
            u_c = uncertainty[t, cands]
            u_c = np.where(np.isfinite(u_c), np.clip(u_c, 0.0, 2.5), 0.5)
            # Positive alpha gets shrunk under disagreement; negative alpha is NOT shrunk toward zero
            shrink = 1.0 / (1.0 + uncertainty_aversion * u_c)
            alpha_c = np.where(alpha_c > 0.0, alpha_c * shrink, alpha_c)

        # Dynamic per-stock upper bounds:
        # - Entry-eligible stocks: up to max_stock_weight
        # - Hold-only stocks (e.g. limit-up or graduated MV 40-60%): up to prev_w (hold/trim, no add)
        is_entry_c = valid_entry[cands]
        wp_c = prev_w[cands]
        upper_c = np.where(is_entry_c, float(max_stock_weight), wp_c)

        # Asset-specific April earnings safety overlay
        if april_mode in ("asset_safety_cap40", "asset_safety_full") and april_safety is not None and ap_int > 0.0:
            saf_c = np.clip(april_safety[t, cands], 0.0, 1.0)
            mult_c = (1.0 - ap_int) + ap_int * saf_c
            upper_c = upper_c * mult_c
            alpha_c = alpha_c - 0.020 * ap_int * (1.0 - saf_c)

        # Strictly causal trailing return window [max(0, t - cov_window + 1) .. t]
        w_start = max(0, t - cov_window + 1)
        r_win = ret_clean[w_start : t + 1, cands]
        cov_c, _ = estimate_causal_shrunk_covariance(
            r_win,
            half_life=30.0,
            shrinkage=cov_shrinkage,
            horizon_scale=20.0,
        )

        w_sub = solve_l1_turnover_mv_qp(
            alpha_c,
            cov_c,
            wp_c,
            upper_c,
            ind_codes_all[cands],
            risk_aversion=float(risk_aversion_series[t]),
            turnover_penalty=turnover_penalty,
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
    """Quantify portfolio diversification, factor crowding (PC1 share), and switch rigidity.

    Evaluated strictly causally on active equity days within `eval_mask`.
    """
    n_t = weights.shape[0]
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

    # Cliff regime switch diagnostics: single-day total exposure jumps >= 50%
    lev_diff = np.abs(np.diff(np.concatenate([[0.0], tot_lev])))
    cliff_jumps = int(np.sum(lev_diff >= 0.50))
    mod_jumps = int(np.sum((lev_diff >= 0.15) & (lev_diff < 0.50)))

    # Causal correlation & PC1 variance share sampled every `sample_stride` active days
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
        cov_c, vol_c = estimate_causal_shrunk_covariance(r_win, shrinkage=0.10, horizon_scale=1.0)
        inv_v = 1.0 / np.maximum(vol_c, 1e-6)
        corr_c = np.clip(cov_c * np.outer(inv_v, inv_v), -1.0, 1.0)
        np.fill_diagonal(corr_c, 1.0)

        # Weight-adjusted average off-diagonal pairwise correlation
        w_outer = np.outer(w_norm, w_norm)
        np.fill_diagonal(w_outer, 0.0)
        denom = float(np.sum(w_outer))
        if denom > 1e-12:
            pair_corrs.append(float(np.sum(w_outer * corr_c) / denom))

        # Diversification ratio = (w' sigma) / sqrt(w' Sigma w)
        port_var = float(w_norm @ cov_c @ w_norm)
        if port_var > 1e-12:
            dr = float(np.dot(w_norm, vol_c) / np.sqrt(port_var))
            div_ratios.append(dr)

        # First principal component variance share of held correlation matrix (crowding gauge)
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
        "cliff_switches_50pct": cliff_jumps,
        "smooth_shifts_15_50pct": mod_jumps,
    }


ABLATION_LADDER_SPECS: tuple[ContinuousPortfolioSpec, ...] = (
    ContinuousPortfolioSpec(
        name="prod_baseline",
        stage="0_baseline",
        description="Production 4-seed right-tail ExtraTrees + equal-weight Top-20 + 0/1 bear/liquidity/April cliffs.",
        signal_mode="prod_probit",
        allocator_mode="buffered_topk",
        regime_mode="binary_prod",
        april_mode="zero_all",
        shield_mode="prod_shield",
    ),
    ContinuousPortfolioSpec(
        name="step1a_cov_opt_cap8",
        stage="1_covariance_opt",
        description="Replace equal-weight Top-20 with covariance-aware L1 convex QP (8% stock cap, prod regime).",
        signal_mode="prod_probit",
        allocator_mode="cov_l1_convex",
        regime_mode="binary_prod",
        april_mode="zero_all",
        shield_mode="prod_shield",
        max_stock_weight=0.08,
    ),
    ContinuousPortfolioSpec(
        name="step1b_cov_opt_cap12",
        stage="1_covariance_opt",
        description="Covariance-aware L1 convex QP allowing higher conviction concentration (12% stock cap).",
        signal_mode="prod_probit",
        allocator_mode="cov_l1_convex",
        regime_mode="binary_prod",
        april_mode="zero_all",
        shield_mode="prod_shield",
        max_stock_weight=0.12,
    ),
    ContinuousPortfolioSpec(
        name="step1c_cov_opt_conviction",
        stage="1_covariance_opt",
        description="Add cross-seed/cross-horizon uncertainty discount + daily dispersion scaling to convex QP.",
        signal_mode="conviction_calibrated",
        allocator_mode="cov_l1_convex",
        regime_mode="binary_prod",
        april_mode="zero_all",
        shield_mode="prod_shield",
        max_stock_weight=0.08,
    ),
    ContinuousPortfolioSpec(
        name="step2_continuous_regime_only",
        stage="2_continuous_regime",
        description="Keep equal-weight Top-20; replace 0/1 bear & liquidity switches with continuous risk budget.",
        signal_mode="prod_probit",
        allocator_mode="buffered_topk",
        regime_mode="continuous_risk_budget",
        april_mode="zero_all",
        shield_mode="prod_shield",
    ),
    ContinuousPortfolioSpec(
        name="step3_adaptive_dual_signal",
        stage="3_adaptive_signal",
        description="Convex QP + continuous regime-adaptive blend of right-tail offense and low-vol defense engines.",
        signal_mode="regime_adaptive_dual",
        allocator_mode="cov_l1_convex",
        regime_mode="binary_prod",
        april_mode="zero_all",
        shield_mode="prod_shield",
        max_stock_weight=0.08,
    ),
    ContinuousPortfolioSpec(
        name="step4a_april_asset_safety_cap40",
        stage="4_asset_april",
        description="Continuous risk budget + convex QP + asset-specific April earnings safety (40% April budget cap).",
        signal_mode="conviction_calibrated",
        allocator_mode="cov_l1_convex",
        regime_mode="continuous_risk_budget",
        april_mode="asset_safety_cap40",
        shield_mode="prod_shield",
        max_stock_weight=0.08,
    ),
    ContinuousPortfolioSpec(
        name="step4b_april_asset_safety_full",
        stage="4_asset_april",
        description="Continuous risk budget + convex QP + full asset-specific April filtering (no hard calendar cap).",
        signal_mode="conviction_calibrated",
        allocator_mode="cov_l1_convex",
        regime_mode="continuous_risk_budget",
        april_mode="asset_safety_full",
        shield_mode="prod_shield",
        max_stock_weight=0.08,
    ),
    ContinuousPortfolioSpec(
        name="step5_smooth_shield_only",
        stage="5_smooth_shield",
        description="Production equity leg paired with smooth trend x inv-vol macro ETF shield (no Top-2 cliff).",
        signal_mode="prod_probit",
        allocator_mode="buffered_topk",
        regime_mode="binary_prod",
        april_mode="zero_all",
        shield_mode="smooth_shield",
    ),
    ContinuousPortfolioSpec(
        name="step6a_full_continuous_single_cap8",
        stage="6_full_stack",
        description="Full continuous control (single right-tail + conviction + cov QP 8% + continuous budget + smooth shield).",
        signal_mode="conviction_calibrated",
        allocator_mode="cov_l1_convex",
        regime_mode="continuous_risk_budget",
        april_mode="zero_all",
        shield_mode="smooth_shield",
        max_stock_weight=0.08,
    ),
    ContinuousPortfolioSpec(
        name="step6b_full_continuous_dual_cap8",
        stage="6_full_stack",
        description="Full continuous control (dual adaptive signal + cov QP 8% + continuous budget + smooth shield).",
        signal_mode="regime_adaptive_dual",
        allocator_mode="cov_l1_convex",
        regime_mode="continuous_risk_budget",
        april_mode="zero_all",
        shield_mode="smooth_shield",
        max_stock_weight=0.08,
    ),
    ContinuousPortfolioSpec(
        name="step6c_full_continuous_dual_cap12",
        stage="6_full_stack",
        description="Full continuous control (dual adaptive signal + cov QP 12% + continuous budget + smooth shield).",
        signal_mode="regime_adaptive_dual",
        allocator_mode="cov_l1_convex",
        regime_mode="continuous_risk_budget",
        april_mode="zero_all",
        shield_mode="smooth_shield",
        max_stock_weight=0.12,
    ),
    ContinuousPortfolioSpec(
        name="step6d_full_continuous_dual_april40",
        stage="6_full_stack",
        description="Full continuous control + dual adaptive signal + asset-specific April safety (40% cap) + smooth shield.",
        signal_mode="regime_adaptive_dual",
        allocator_mode="cov_l1_convex",
        regime_mode="continuous_risk_budget",
        april_mode="asset_safety_cap40",
        shield_mode="smooth_shield",
        max_stock_weight=0.08,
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
        return 0.50 * is_sh + 0.35 * is_eq_sh + 0.15 * min(is_cal, 4.0)

    return max(cands, key=_is_obj)["variant"]


def run_continuous_portfolio_research_lab(
    cfg: SmallCapMLConfig,
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute Round-7 Continuous Portfolio Control & Asset-Specific Optimization Lab (Read-Only)."""
    t0 = time.time()
    for p in (cfg.panel_path, cfg.hetero_path, cfg.hetero_extra_path):
        if not p.exists():
            raise FileNotFoundError(f"Required equity research file not found: {p}")

    with np.load(cfg.panel_path, allow_pickle=False) as zp:
        panel_data = {k: zp[k] for k in zp.files if k in ALT_PANEL_KEYS}
    all_dates = pd.DatetimeIndex(pd.to_datetime(panel_data["dates_ns"], unit="ns", utc=True), name="datetime")
    symbols = [str(s) for s in panel_data["symbols"]]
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
    def_seeds = 2 if is_full_history else int(cfg.n_seeds)

    if verbose:
        print(
            f"[ContinuousLab] Starting Round-7 Continuous Portfolio Control Lab "
            f"({all_dates[0].date()}..{all_dates[-1].date()}, rt_seeds={rt_seeds}, def_seeds={def_seeds})...",
            flush=True,
        )

    # 1. Causal universe, features, and asset-specific April fundamental safety
    with np.load(cfg.hetero_path, allow_pickle=True) as zh1, np.load(
        cfg.hetero_extra_path, allow_pickle=True
    ) as zh2:
        univ: CausalUniverseMasks = build_causal_liquid_universe(panel_data, zh1, zh2, all_dates, cfg)
        X_features = build_packed_smallcap_features(
            panel_data, zh1, zh2, univ.base_liquid, univ.smallcap_pool, univ.pv_mv, feature_set=cfg.feature_set
        )
        april_intensity, april_safety = build_asset_specific_april_safety(
            all_dates, univ.smallcap_pool, zh1, zh2, univ.yjyg_landmine, univ.distress_causal
        )

    open_p = panel_data["open"].astype(np.float64)
    close_p = panel_data["close"].astype(np.float64)
    ret = panel_data["returns"].astype(np.float64)
    traded = panel_data["traded"].astype(bool)

    # Hold pool decouples limit-up & MV graduation up to 60% so winners are not force-sold
    hold_mask_relaxed = (
        univ.base_liquid & (univ.mv_rank <= 0.60) & (~univ.yjyg_landmine)
    )

    # 2. Strictly serial training of dual engines (right-tail 4-seed + low-vol defense 2-seed)
    all_horizons = (5, 10, 20, 40)
    raw_tgts = {h: build_open_to_open_target(open_p, traded, univ.limit_up_open, h) for h in all_horizons}
    ind_tgts = {
        h: build_industry_residual_target(raw_tgts[h], univ.smallcap_pool, ind_codes, n_ind) for h in (10, 20, 40)
    }
    beta_ind_tgts = {
        h: build_beta_ind_residual_target(raw_tgts[h], ret, traded, univ.smallcap_pool, ind_codes, n_ind)
        for h in (5, 10, 20)
    }
    del raw_tgts

    min_tr_end = 160 if is_full_history else 100
    min_obs = 60 if is_full_history else 20
    min_grps = 12 if is_full_history else 5

    cfg_rt = replace(cfg, n_seeds=rt_seeds)
    if verbose:
        print(f"  [1/2] Training 4-seed right-tail ExtraTrees with epistemic uncertainty...", flush=True)
    rt_out = run_walkforward_uncertainty_right_tail_extratrees(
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
    del ind_tgts
    gc.collect()

    if verbose:
        print(f"  [2/2] Training {def_seeds}-seed low-vol defense ExtraTrees (5/10/20d)...", flush=True)
    def_probit = run_walkforward_defense_lowvol_extratrees(
        X_features,
        univ.smallcap_pool,
        univ.smallcap_pool,
        beta_ind_tgts,
        univ.vol_20,
        all_dates,
        cfg,
        n_seeds=def_seeds,
        predict_start_idx=predict_start_idx,
        min_train_end=min_tr_end,
        min_daily_obs=min_obs,
        min_groups=min_grps,
        verbose=verbose,
    )
    del X_features, beta_ind_tgts
    gc.collect()

    # 3. Macro regimes (binary production vs continuous risk budget) & macro ETF shields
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

    macro_state = compute_continuous_macro_state(
        close_p,
        ret,
        traded,
        univ.base_liquid,
        univ.mv_rank,
        univ.limit_down,
        all_dates,
        margin_balance=panel_data.get("margin_balance"),
        margin_buy=panel_data.get("margin_buy"),
        liquidity_mode=cfg.liquidity_regime_mode,
        z_window=cfg.liquidity_z_window,
    )

    # Pre-build shields (normal 5 bps & stress 20 bps) and 0% cash
    shields_dict, _ = build_shield_stress_series(all_dates, cfg)
    prod_sh_5 = shields_dict["normal"]["actual_macro_shield"][eval_mask]
    prod_sh_20 = shields_dict["stress"]["actual_macro_shield"][eval_mask]
    zero_sh = np.zeros(int(np.sum(eval_mask)), dtype=np.float64)

    smooth_sh_5_all, _, smooth_sh_to = build_smooth_macro_etf_shield(all_dates, cfg, cost_bps=cfg.effective_shield_cost_bps)
    smooth_sh_20_all, _, _ = build_smooth_macro_etf_shield(all_dates, cfg, cost_bps=20.0)
    _, _, prod_sh_to = build_macro_shield(all_dates, cfg)
    smooth_sh_5 = smooth_sh_5_all[eval_mask]
    smooth_sh_20 = smooth_sh_20_all[eval_mask]

    # Build MarketPanel for realistic A-share simulation
    panel_eval = cache_to_market_panel(
        panel_data,
        idx_slice=eval_mask,
        causal_limits=(univ.limit_up, univ.limit_down, univ.limit_up_open, univ.limit_down_open),
    )
    del panel_data
    gc.collect()

    # Smooth score series
    rt_smooth = (
        rolling_mean(rt_out["prod_probit"], cfg.score_smooth_days, min_p=1)
        if cfg.score_smooth_days > 1
        else rt_out["prod_probit"]
    )
    def_smooth = (
        rolling_mean(def_probit, cfg.score_smooth_days, min_p=1) if cfg.score_smooth_days > 1 else def_probit
    )
    off_w = macro_state["offense_weight"][:, None]
    dual_adaptive_smooth = np.where(
        np.isfinite(rt_smooth) & np.isfinite(def_smooth),
        off_w * rt_smooth + (1.0 - off_w) * def_smooth,
        rt_smooth,
    )
    unc_smooth = rolling_mean(rt_out["uncertainty"], cfg.score_smooth_days, min_p=1)

    # Pre-compute equal-weight Top-20 base (reused by baseline, continuous_regime_only, smooth_shield_only)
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
        if spec.regime_mode == "binary_prod":
            budget = binary_scale.copy()
            health_ref = np.where(binary_scale > 0.5, 0.80, 0.10)
        else:
            if abs(spec.damping_down - 0.45) < 1e-9 and abs(spec.damping_up - 0.22) < 1e-9 and abs(spec.budget_deadband - 0.04) < 1e-9:
                budget = macro_state["risk_budget"].copy()
                health_ref = macro_state["health_smooth"]
            else:
                # Re-damp raw health for parameter plateau sweeps without recomputing internals
                rh = macro_state["raw_health"]
                pf = macro_state["panic_factor"]
                hs = np.zeros_like(rh)
                hs[0] = rh[0]
                for t in range(1, len(rh)):
                    a = spec.damping_down if rh[t] < hs[t - 1] else spec.damping_up
                    if pf[t] < 0.45 and rh[t] < hs[t - 1]:
                        a = min(0.85, max(a, 0.70))
                    hs[t] = (1.0 - a) * hs[t - 1] + a * rh[t]
                rb = np.clip((hs - 0.22) / (0.68 - 0.22), 0.0, 1.0)
                budget = np.zeros_like(rb)
                budget[0] = rb[0]
                for t in range(1, len(rb)):
                    if rb[t] <= 0.02 or rb[t] >= 0.98 or abs(rb[t] - budget[t - 1]) >= spec.budget_deadband:
                        budget[t] = rb[t]
                    else:
                        budget[t] = budget[t - 1]
                health_ref = hs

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
            eff_b = np.where(is_april, 0.0, budget) if spec.april_mode == "zero_all" else budget
            return w_topk_base * eff_b[:, None]

        # Select signal matrix
        if spec.signal_mode == "prod_probit":
            sc_use = rt_smooth
            unc_use = None
            disp_use = None
        elif spec.signal_mode == "conviction_calibrated":
            sc_use = rt_smooth
            unc_use = unc_smooth
            disp_use = rt_out["dispersion_factor"]
        else:
            sc_use = dual_adaptive_smooth
            unc_use = unc_smooth
            disp_use = rt_out["dispersion_factor"]

        gamma_series = spec.risk_aversion_base * (1.0 + spec.risk_aversion_stress_mult * (1.0 - health_ref))
        return build_continuous_optimized_weights(
            sc_use,
            ret,
            traded,
            univ.tradable_universe,
            hold_mask_relaxed,
            sw_l1,
            risk_budget=budget,
            risk_aversion_series=gamma_series,
            uncertainty=unc_use,
            dispersion_factor=disp_use,
            april_intensity=april_intensity,
            april_safety=april_safety,
            april_mode=spec.april_mode,
            max_stock_weight=spec.max_stock_weight,
            max_ind_weight=spec.max_ind_weight,
            turnover_penalty=spec.turnover_penalty,
            cov_shrinkage=spec.cov_shrinkage,
            uncertainty_aversion=spec.uncertainty_aversion,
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

        sh_r = (smooth_sh_5 if slippage_bps <= 12.0 else smooth_sh_20) if shield_mode == "smooth_shield" else (
            prod_sh_5 if slippage_bps <= 12.0 else prod_sh_20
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

    # 4. Run full controlled ablation ladder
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
                f"  [Ablation] {spec.name:36s} | OOS Sh={row['oos_sharpe']} CAGR={row['oos_cagr_pct']}% "
                f"MDD={row['oos_mdd_pct']}% | EqOOS Sh={row['oos_eq_sharpe']} | TO={row['ann_turnover']} "
                f"({time.time() - t_v:.1f}s)",
                flush=True,
            )

    # 5. Standalone Macro Shield comparison (prod vs smooth)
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
            "shield": "smooth_continuous_macro_shield",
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

    # 6. Strict IS-Selected Champion Blind OOS Stress Showdown (8 bps vs 20 bps, Shield vs 0% Cash)
    is_champ_name = _select_is_champion(ablation_rows, exclude_names={"prod_baseline", "step5_smooth_shield_only"})
    key_finalists = list(
        dict.fromkeys(
            [
                "prod_baseline",
                "step1a_cov_opt_cap8",
                "step6a_full_continuous_single_cap8",
                "step6b_full_continuous_dual_cap8",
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

    # 7. Parameter Neighborhood Plateau Audit around the IS-selected champion
    champ_spec = spec_map[is_champ_name]
    plateau_specs: list[tuple[str, ContinuousPortfolioSpec]] = [("is_champion_center", champ_spec)]
    if champ_spec.allocator_mode == "cov_l1_convex":
        plateau_specs.extend(
            [
                ("gamma_low_1.5", replace(champ_spec, risk_aversion_base=1.5)),
                ("gamma_high_4.0", replace(champ_spec, risk_aversion_base=4.0)),
                ("kappa_low_35bps", replace(champ_spec, turnover_penalty=0.0035)),
                ("kappa_high_85bps", replace(champ_spec, turnover_penalty=0.0085)),
                ("shrinkage_0.20", replace(champ_spec, cov_shrinkage=0.20)),
                ("shrinkage_0.55", replace(champ_spec, cov_shrinkage=0.55)),
                ("max_w_6pct", replace(champ_spec, max_stock_weight=0.06)),
                ("max_w_10pct", replace(champ_spec, max_stock_weight=0.10)),
            ]
        )
    if champ_spec.regime_mode == "continuous_risk_budget":
        plateau_specs.extend(
            [
                ("damp_faster_60_30", replace(champ_spec, damping_down=0.60, damping_up=0.30)),
                ("damp_slower_30_15", replace(champ_spec, damping_down=0.30, damping_up=0.15)),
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

    # 8. Crisis windows & calendar-year returns
    crisis_map = {nm: variant_evals[nm]["tot_r"] for nm in key_finalists}
    crisis_rows = compute_window_metrics(eval_dates, crisis_map, windows=CRISIS_WINDOWS)

    yearly_shield = [{"variant": nm, **variant_evals[nm]["yearly_shield"]} for nm in key_finalists]
    yearly_cash = [{"variant": nm, **variant_evals[nm]["yearly_cash"]} for nm in key_finalists]

    elapsed = round(time.time() - t0, 1)
    if verbose:
        print(
            f"[ContinuousLab] Completed in {elapsed:.1f}s. IS-selected champion: {is_champ_name}",
            flush=True,
        )

    return {
        "meta": {
            "is_selected_champion": is_champ_name,
            "n_ablation_variants": len(ablation_rows),
            "n_plateau_checks": len(plateau_rows),
            "rt_seeds": rt_seeds,
            "def_seeds": def_seeds,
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
