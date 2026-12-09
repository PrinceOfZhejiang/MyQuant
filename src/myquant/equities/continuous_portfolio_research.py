"""Round-9 Continuous Optimizer Refinement & Institutional Sign-Off Audit Lab (Read-Only).

Performs final pre-production refinement and institutional due diligence on the Round-8
breakthrough (`opt_damped_vol_b05_k105`: Volatility-Damped Shrunk Covariance + L1 Turnover
Convex QP) vs the live production baseline (`prod_baseline`), with zero live code mutation:

1. Targeted Refinement Scorecard (8 clean, low-DOF candidates):
   - `prod_baseline`: Live 4-seed right-tail ExtraTrees + equal-weight Top-20.
   - `champ_b050_k105` & `champ_b065_k105`: Damped-vol covariance (`vol_beta=0.50 / 0.65`,
     `gamma=1.6`, `kappa=105bps`, `max_w=8%`).
   - `refine_pure_ramp2d`: Noise-free 2-day entry/exit ramp (no `yellow_warn` drag, keeps
     instant emergency crash exit & fast liquidity ignition).
   - `refine_dyn_gamma`: Full-budget continuous dynamic risk aversion (`gamma_t in [1.15, 2.45]`
     driven by trailing trend & breadth) that shifts stock selection smoothly from high-beta
     leaders to low-vol independent names under mild stress without cutting bull-market exposure.
   - Combined refinements (`refine_pure_ramp_plus_dyn_gamma`, `refine_b065_dyn_gamma`,
     `refine_b050_dyn_gamma_k120`).
2. Rigidity, Crowding & Trade Payoff Forensic Audit.
3. Macro ETF Shield De-Bubbling Audit (6 idle-cash regimes: Actual Shield, Full-Sat Smooth
   Shield, Bond-Only, Money Market 511880, 0% Cash, and -5%/yr Bear-Shield Stress).
4. Capital Capacity (`0.5M / 1M / 5M / 20M CNY`) x Slippage (`8 / 15 / 20 / 30 bps`) Grid.
5. Per-Seed Stability (4 disjoint seeds captured in single-pass training), Monthly Win-Rate,
   and Maximum Underwater Drawdown Recovery Audit.
6. Historical Crisis/Surge Windows + Calendar-Year Returns (With Shield & 0% Pure Equity).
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

AllocatorMode = Literal["buffered_topk", "cov_l1_convex"]
RegimeRampMode = Literal["binary_prod", "pure_ramp_2d"]
GammaScheduleMode = Literal["constant", "dynamic_stress"]


@dataclass(frozen=True)
class SignOffVariantSpec:
    """Declarative specification for a Round-9 refinement & sign-off candidate."""

    name: str
    stage: str
    description: str
    allocator_mode: AllocatorMode = "cov_l1_convex"
    regime_ramp_mode: RegimeRampMode = "binary_prod"
    gamma_mode: GammaScheduleMode = "constant"
    max_stock_weight: float = 0.08
    max_ind_weight: float = 0.25
    risk_aversion_base: float = 1.60
    gamma_low: float = 1.15
    gamma_high: float = 2.45
    turnover_penalty: float = 0.0105
    vol_damping_beta: float = 0.50
    cov_shrinkage: float = 0.35
    candidate_pool_k: int = 65


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _project_capped_simplex_le(
    v: np.ndarray,
    upper: np.ndarray,
    cap: float,
    *,
    n_bisect: int = 18,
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
        if float(np.sum(np.clip(v - mid, 0.0, u))) > cap:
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
    """Exact Euclidean projection onto {0 <= w <= u, sum_{g} w <= ind_cap, sum(w) <= budget_cap}."""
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
    risk_aversion: float = 1.60,
    turnover_penalty: float | np.ndarray = 0.0105,
    ind_cap: float = 0.25,
    budget_cap: float = 1.0,
    max_iter: int = 50,
    tol: float = 2.5e-5,
) -> np.ndarray:
    """Solve min_{w in F} 0.5*gamma*w'Sigma*w - alpha'w + sum_i kappa_i |w_i - prev_w_i| via 3-way ADMM."""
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

        v_z = x + uz - wp
        z_new = wp + np.sign(v_z) * np.maximum(np.abs(v_z) - tau_vec, 0.0)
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
    vol_beta: float = 0.50,
    horizon_scale: float = 20.0,
    min_daily_vol: float = 0.012,
    max_daily_vol: float = 0.085,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate causal EWMA shrunk covariance with volatility-damping exponent `vol_beta`."""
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


def compute_pure_ramp_and_market_stress(
    close_p: np.ndarray,
    ret: np.ndarray,
    traded: np.ndarray,
    base_mask: np.ndarray,
    mv_rank: np.ndarray,
    limit_down: np.ndarray,
    dates: pd.DatetimeIndex,
    *,
    binary_scale: np.ndarray,
    bear_fast_exit: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute strictly causal (1) noise-free 2-day ramp budget and (2) smooth market stress in [0, 1].

    `pure_ramp_budget` never adds extra yellow-zone cuts during bull markets: it follows
    `binary_scale` identically in steady states while turning normal 100%<->0% jumps into
    2-day ramps (`1.0 -> 0.40 -> 0.0`, `0.0 -> 0.60 -> 1.0`), preserving 1-day fast exits
    on crash panics and 1-day fast entries on liquidity ignition.
    """
    n_t = len(dates)
    ret_a = np.where(traded & np.isfinite(ret), ret, np.nan)
    ma20 = rolling_mean(close_p, 20, min_p=15)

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

    tot_b = np.maximum(np.sum(base_mask, axis=1), 1)
    breadth = np.sum(base_mask & np.isfinite(ma20) & (close_p > ma20), axis=1) / tot_b
    ld_ratio = np.sum(base_mask & limit_down, axis=1).astype(np.float64) / tot_b

    # Emergency crash flag matching production fast-crash fuse
    emergency_crash = (sc_ret5 < -0.055) & (ld_ratio >= 0.012)

    # Pure 2-day ramp on binary_scale (zero extra yellow-zone cuts)
    pure_ramp_budget = np.zeros(n_t, dtype=np.float64)
    if n_t > 0:
        pure_ramp_budget[0] = float(binary_scale[0])
        for t in range(1, n_t):
            tgt = float(binary_scale[t])
            prev = pure_ramp_budget[t - 1]
            if tgt < prev:
                if emergency_crash[t]:
                    pure_ramp_budget[t] = tgt
                else:
                    pure_ramp_budget[t] = max(tgt, prev - 0.60)
            elif tgt > prev:
                if bool(bear_fast_exit[t]):
                    pure_ramp_budget[t] = tgt
                else:
                    pure_ramp_budget[t] = min(tgt, prev + 0.60)
            else:
                pure_ramp_budget[t] = tgt

    # Smooth market stress in [0, 1] for continuous dynamic risk aversion gamma_t
    # High stress (~0.8-1.0) when small-caps lag MA20/MA60, breadth < 45%, or realized vol spikes
    v_sc20 = np.maximum(np.where(np.isfinite(sc_vol20), sc_vol20, 0.015), 0.008) * np.sqrt(20.0)
    v_sc60 = np.maximum(np.where(np.isfinite(sc_vol60), sc_vol60, 0.015), 0.008) * np.sqrt(60.0)
    t_sc20 = np.where(np.isfinite(sc_ma20) & (sc_ma20 > 0.0), (sc_nav / np.where(sc_ma20 > 0.0, sc_ma20, 1.0) - 1.0) / v_sc20, 0.0)
    t_sc60 = np.where(np.isfinite(sc_ma60) & (sc_ma60 > 0.0), (sc_nav / np.where(sc_ma60 > 0.0, sc_ma60, 1.0) - 1.0) / v_sc60, 0.0)
    vol_ratio = np.where(
        np.isfinite(sc_vol20) & np.isfinite(sc_vol60) & (sc_vol60 > 1e-6),
        sc_vol20 / np.where(sc_vol60 > 1e-6, sc_vol60, 1.0),
        1.0,
    )

    raw_stress = (
        0.45 * np.asarray(_sigmoid(-1.8 * (0.55 * t_sc20 + 0.45 * t_sc60)), dtype=np.float64)
        + 0.30 * np.asarray(_sigmoid(-5.0 * (breadth - 0.48)), dtype=np.float64)
        + 0.25 * np.asarray(_sigmoid(3.0 * (vol_ratio - 1.15)), dtype=np.float64)
    )
    # Mild 3-day EMA smoothing so gamma_t moves smoothly without inducing churn
    market_stress = pd.Series(raw_stress).ewm(span=3, adjust=False).mean().to_numpy(dtype=np.float64)
    market_stress = np.clip(market_stress, 0.0, 1.0)

    return {
        "pure_ramp_budget": pure_ramp_budget,
        "market_stress": market_stress,
    }


def run_walkforward_seed_tracked_right_tail_extratrees(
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
    """Train exact production 4-seed right-tail ExtraTrees and retain per-seed Probit scores.

    Single-pass training yields:
    - `prod_probit`: Bit-for-bit identical to production `train_smallcap_ml_ensemble`.
    - `seed_probits`: List of `n_seeds` independent single-seed Probit score arrays for zero-cost
      seed-variance auditing.
    """
    n_t, n_s, _ = X_stack.shape
    horizons = tuple(cfg.horizons)
    n_seeds = int(cfg.n_seeds)
    et_ff = 0.35 if cfg.feature_set == "extended" else 0.40

    out_reg = {f"l2_raw_h{h}": np.full((n_t, n_s), np.nan, dtype=np.float32) for h in horizons}
    out_cls = {f"{hd}_h{h}": np.full((n_t, n_s), np.nan, dtype=np.float32) for h in horizons for hd in ("top15", "bot20")}
    seed_reg = [{f"l2_raw_h{h}": np.full((n_t, n_s), np.nan, dtype=np.float32) for h in horizons} for _ in range(n_seeds)]
    seed_cls = [
        {f"{hd}_h{h}": np.full((n_t, n_s), np.nan, dtype=np.float32) for h in horizons for hd in ("top15", "bot20")}
        for _ in range(n_seeds)
    ]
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
                    for out_d, s_list, step_d in ((out_reg, seed_reg, step_reg), (out_cls, seed_cls, step_cls)):
                        for key, bs in step_d.items():
                            p_each = [b.predict(Xt_blk, num_threads=cfg.num_threads) for b in bs]
                            p_mean32 = (sum(p_each) / float(len(bs))).astype(np.float32)
                            p_each32 = [p.astype(np.float32) for p in p_each]
                            for t in range(p_start, t1):
                                ta, tb = int(X_stack.offsets[t]), int(X_stack.offsets[t + 1])
                                if tb <= ta:
                                    continue
                                cols = X_stack.col_s[ta:tb]
                                ok = pred_mask[t, cols]
                                if np.any(ok):
                                    sl_blk = slice(ta - a0, tb - a0)
                                    out_d[key][t, cols[ok]] = p_mean32[sl_blk][ok]
                                    for s_idx, ps in enumerate(p_each32):
                                        s_list[s_idx][key][t, cols[ok]] = ps[sl_blk][ok]
            else:
                for t in range(p_start, t1):
                    idx = np.flatnonzero(pred_mask[t])
                    if len(idx) == 0:
                        continue
                    Xt = X_stack[t, idx, :]
                    for out_d, s_list, step_d in ((out_reg, seed_reg, step_reg), (out_cls, seed_cls, step_cls)):
                        for key, bs in step_d.items():
                            p_each = [b.predict(Xt, num_threads=cfg.num_threads) for b in bs]
                            out_d[key][t, idx] = (sum(p_each) / float(len(bs))).astype(np.float32)
                            for s_idx, ps in enumerate(p_each):
                                s_list[s_idx][key][t, idx] = ps.astype(np.float32)

        if verbose and ((k + 1) % 9 == 0 or k == n_steps - 1):
            print(
                f"    [right_tail_seed_tracked] refit {k + 1}/{n_steps} ({dates[t0].strftime('%Y-%m-%d')}) "
                f"elapsed={time.time() - t_s:.1f}s",
                flush=True,
            )

    def _blend_probit(r_dict: dict[str, np.ndarray], c_dict: dict[str, np.ndarray]) -> np.ndarray:
        sc_et = combine_gbdt_horizons(
            r_dict, pred_mask, horizons=horizons, horizon_weights=cfg.horizon_weights, objs=("l2_raw",)
        )
        sc_cls = combine_asymmetric_classifier_horizons(
            c_dict, pred_mask, w_bot=cfg.asym_bot_weight, horizons=horizons, horizon_weights=cfg.horizon_weights
        )
        return (
            cfg.right_tail_reg_weight * probit_rank_score(sc_et, pred_mask)
            + cfg.right_tail_cls_weight * probit_rank_score(sc_cls, pred_mask)
        )

    prod_probit = _blend_probit(out_reg, out_cls)
    seed_probits = [_blend_probit(seed_reg[s], seed_cls[s]) for s in range(n_seeds)]
    del out_reg, out_cls, seed_reg, seed_cls
    gc.collect()

    return {
        "prod_probit": prod_probit,
        "seed_probits": seed_probits,
    }


def build_smooth_macro_etf_shield_full(
    dates: pd.DatetimeIndex,
    cfg: SmallCapMLConfig,
    *,
    cost_bps: float | None = None,
) -> tuple[np.ndarray, pd.DataFrame, float]:
    """Full-saturation smooth Softmax x inv-vol macro ETF shield."""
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

            cands: list[tuple[int, float, float]] = []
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
                    cands.append((col_idx[c], ms * tr_gate * prem_mult, 1.0 / max(v20, 0.08)))

            target_w = np.zeros(len(cols), dtype=np.float64)
            if cands:
                convs = np.array([x[1] for x in cands], dtype=np.float64)
                invs = np.array([x[2] for x in cands], dtype=np.float64)
                logits = (convs - float(np.max(convs))) / 0.35
                sm = np.exp(np.clip(logits, -20.0, 0.0)) * invs
                sm /= float(np.sum(sm))
                sat_fill = float(np.clip(float(np.sum(convs)) / 0.30, 0.25, 1.0))
                w_sat = np.minimum(sat_fill * sm, 0.65)
                for (ci, _, _), wv in zip(cands, w_sat):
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
    vol_damping_beta: float = 0.50,
    cov_window: int = 60,
    cov_shrinkage: float = 0.35,
    candidate_pool_k: int = 65,
    alpha_scale: float = 0.025,
) -> np.ndarray:
    """Build daily asset-specific weights via damped-vol covariance + L1 turnover convex QP."""
    n_t, n_s = score_mat.shape
    w_out = np.zeros((n_t, n_s), dtype=np.float64)
    groups = np.where(sw_l1 == "", "_OTHER", sw_l1)
    _, ind_codes_all = np.unique(groups, return_inverse=True)

    ret_clean = np.where(traded & np.isfinite(ret), ret, np.nan)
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
        alpha_c = alpha_scale * sc_c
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
    """Quantify diversification, factor crowding (PC1 share), and cliff switching."""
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


def compute_monthly_and_underwater_profile(
    rets: pd.Series,
    ref_rets: pd.Series | None = None,
) -> dict[str, float]:
    """Compute monthly win rate, worst/best month, max underwater recovery days, and corr vs baseline."""
    r = rets.dropna()
    if len(r) < 5:
        return {}
    nav = (1.0 + r).cumprod().to_numpy(dtype=np.float64)
    peak = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    underwater = nav < peak - 1e-12
    max_uw = 0
    curr_uw = 0
    for is_uw in underwater:
        if is_uw:
            curr_uw += 1
            if curr_uw > max_uw:
                max_uw = curr_uw
        else:
            curr_uw = 0

    # Monthly compounded returns (timezone-safe)
    r_naive = r.copy()
    if getattr(r_naive.index, "tz", None) is not None:
        r_naive.index = r_naive.index.tz_localize(None)
    monthly = r_naive.groupby(r_naive.index.to_period("M")).apply(lambda s: float(np.prod(1.0 + s.to_numpy()) - 1.0))
    m_arr = monthly.to_numpy(dtype=np.float64)
    win_m = float(np.mean(m_arr > 0.0) * 100.0) if len(m_arr) > 0 else 0.0
    worst_m = float(np.min(m_arr) * 100.0) if len(m_arr) > 0 else 0.0
    best_m = float(np.max(m_arr) * 100.0) if len(m_arr) > 0 else 0.0

    corr_val = 1.0
    if ref_rets is not None:
        aligned = pd.concat([r, ref_rets], axis=1).dropna()
        if len(aligned) >= 10:
            c = float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))
            corr_val = c if np.isfinite(c) else 0.0

    return {
        "n_months": int(len(m_arr)),
        "win_month_pct": round(win_m, 1),
        "worst_month_pct": round(worst_m, 2),
        "best_month_pct": round(best_m, 2),
        "max_underwater_days": int(max_uw),
        "daily_corr_vs_prod": round(corr_val, 3),
    }


ABLATION_LADDER_SPECS: tuple[SignOffVariantSpec, ...] = (
    SignOffVariantSpec(
        name="prod_baseline",
        stage="0_baseline",
        description="Live 4-seed right-tail ExtraTrees + equal-weight Top-20 + binary bear/liquidity/April.",
        allocator_mode="buffered_topk",
        regime_ramp_mode="binary_prod",
        gamma_mode="constant",
    ),
    SignOffVariantSpec(
        name="champ_b050_k105",
        stage="1_core_champ",
        description="Round-8 winner: damped-vol covariance (beta=0.50, gamma=1.60, kappa=105bps, max_w=8%).",
        allocator_mode="cov_l1_convex",
        regime_ramp_mode="binary_prod",
        gamma_mode="constant",
        vol_damping_beta=0.50,
        risk_aversion_base=1.60,
        turnover_penalty=0.0105,
    ),
    SignOffVariantSpec(
        name="champ_b065_k105",
        stage="1_core_champ",
        description="Sweet-spot midpoint damped-vol covariance (beta=0.65, gamma=1.60, kappa=105bps, max_w=8%).",
        allocator_mode="cov_l1_convex",
        regime_ramp_mode="binary_prod",
        gamma_mode="constant",
        vol_damping_beta=0.65,
        risk_aversion_base=1.60,
        turnover_penalty=0.0105,
    ),
    SignOffVariantSpec(
        name="refine_pure_ramp2d",
        stage="2_clean_refinements",
        description="Champion (beta=0.50) + noise-free 2-day entry/exit ramp (zero yellow_warn bull drag).",
        allocator_mode="cov_l1_convex",
        regime_ramp_mode="pure_ramp_2d",
        gamma_mode="constant",
        vol_damping_beta=0.50,
        risk_aversion_base=1.60,
        turnover_penalty=0.0105,
    ),
    SignOffVariantSpec(
        name="refine_dyn_gamma",
        stage="2_clean_refinements",
        description="Champion (beta=0.50) + continuous dynamic risk aversion gamma_t in [1.15, 2.45] (full budget).",
        allocator_mode="cov_l1_convex",
        regime_ramp_mode="binary_prod",
        gamma_mode="dynamic_stress",
        vol_damping_beta=0.50,
        gamma_low=1.15,
        gamma_high=2.45,
        turnover_penalty=0.0105,
    ),
    SignOffVariantSpec(
        name="refine_pure_ramp_plus_dyn_gamma",
        stage="2_clean_refinements",
        description="Champion (beta=0.50) + noise-free 2-day ramp + dynamic risk aversion gamma_t in [1.15, 2.45].",
        allocator_mode="cov_l1_convex",
        regime_ramp_mode="pure_ramp_2d",
        gamma_mode="dynamic_stress",
        vol_damping_beta=0.50,
        gamma_low=1.15,
        gamma_high=2.45,
        turnover_penalty=0.0105,
    ),
    SignOffVariantSpec(
        name="refine_b065_dyn_gamma",
        stage="2_clean_refinements",
        description="Midpoint damped covariance (beta=0.65) + continuous dynamic risk aversion gamma_t in [1.15, 2.45].",
        allocator_mode="cov_l1_convex",
        regime_ramp_mode="binary_prod",
        gamma_mode="dynamic_stress",
        vol_damping_beta=0.65,
        gamma_low=1.15,
        gamma_high=2.45,
        turnover_penalty=0.0105,
    ),
    SignOffVariantSpec(
        name="refine_b050_dyn_gamma_k120",
        stage="2_clean_refinements",
        description="Champion (beta=0.50) + dynamic gamma_t + wider L1 deadband kappa=120bps for lower friction.",
        allocator_mode="cov_l1_convex",
        regime_ramp_mode="binary_prod",
        gamma_mode="dynamic_stress",
        vol_damping_beta=0.50,
        gamma_low=1.15,
        gamma_high=2.45,
        turnover_penalty=0.0120,
    ),
)


def _select_is_champion(rows: list[dict[str, Any]], *, exclude_names: set[str] | None = None) -> str:
    """Select final champion strictly by in-sample risk-adjusted composite (zero OOS peeking)."""
    excl = exclude_names or set()
    cands = [r for r in rows if r["variant"] not in excl]
    if not cands:
        return rows[0]["variant"]

    def _is_obj(r: dict[str, Any]) -> float:
        is_sh = float(r.get("is_sharpe") or 0.0)
        is_eq_sh = float(r.get("is_eq_sharpe") or 0.0)
        is_cal = float(r.get("is_calmar") or 0.0)
        to_pen = max(0.0, float(r.get("ann_turnover") or 0.0) - 32.0) * 0.015
        return 0.45 * is_sh + 0.40 * is_eq_sh + 0.15 * min(is_cal, 4.0) - to_pen

    return max(cands, key=_is_obj)["variant"]


def run_continuous_portfolio_research_lab(
    cfg: SmallCapMLConfig,
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute Round-9 Champion Refinement & Institutional Sign-Off Audit Lab (Read-Only)."""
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
            f"[ContinuousSignOff] Starting Round-9 Refinement & Institutional Sign-Off Audit "
            f"({all_dates[0].date()}..{all_dates[-1].date()}, rt_seeds={rt_seeds})...",
            flush=True,
        )

    # 1. Causal universe & features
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

    # 2. Single-pass 4-seed right-tail ExtraTrees capturing ensemble + 4 independent single seeds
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
        print(f"  [1/1] Training {rt_seeds}-seed tracked right-tail ExtraTrees ({cfg.horizons}d)...", flush=True)
    rt_out = run_walkforward_seed_tracked_right_tail_extratrees(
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

    # 3. Regimes, pure 2-day ramp, market stress, and 6-regime shield stress suite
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

    ramp_state = compute_pure_ramp_and_market_stress(
        close_p,
        ret,
        traded,
        univ.base_liquid,
        univ.mv_rank,
        univ.limit_down,
        all_dates,
        binary_scale=binary_scale,
        bear_fast_exit=bear_fast_exit,
    )

    shields_dict, _ = build_shield_stress_series(all_dates, cfg)
    smooth_sh_5_all, _, _ = build_smooth_macro_etf_shield_full(all_dates, cfg, cost_bps=cfg.effective_shield_cost_bps)
    smooth_sh_20_all, _, _ = build_smooth_macro_etf_shield_full(all_dates, cfg, cost_bps=20.0)
    shields_dict["normal"]["smooth_full_sat_shield"] = smooth_sh_5_all
    shields_dict["stress"]["smooth_full_sat_shield"] = smooth_sh_20_all

    prod_sh_5 = shields_dict["normal"]["actual_macro_shield"][eval_mask]
    prod_sh_20 = shields_dict["stress"]["actual_macro_shield"][eval_mask]
    zero_sh = np.zeros(int(np.sum(eval_mask)), dtype=np.float64)

    panel_eval = cache_to_market_panel(
        panel_data,
        idx_slice=eval_mask,
        causal_limits=(univ.limit_up, univ.limit_down, univ.limit_up_open, univ.limit_down_open),
    )
    del panel_data
    gc.collect()

    rt_smooth = (
        rolling_mean(rt_out["prod_probit"], cfg.score_smooth_days, min_p=1)
        if cfg.score_smooth_days > 1
        else rt_out["prod_probit"]
    )
    seed_smooths = [
        rolling_mean(sp, cfg.score_smooth_days, min_p=1) if cfg.score_smooth_days > 1 else sp
        for sp in rt_out["seed_probits"]
    ]

    def _build_weights_for_spec(spec: SignOffVariantSpec, score_in: np.ndarray | None = None) -> np.ndarray:
        sc_use = rt_smooth if score_in is None else score_in
        if spec.allocator_mode == "buffered_topk":
            w_tk = build_buffered_topk_weights(
                sc_use,
                univ.tradable_universe,
                sw_l1,
                top_k=cfg.top_k,
                sell_buffer_k=cfg.sell_buffer_k,
                max_ind_weight=cfg.max_ind_weight,
                min_hold_days=cfg.min_hold_days,
                check_every=cfg.check_every,
            )
            return apply_regime_state_machine(
                w_tk,
                in_bear,
                april_mask=is_april,
                april_scale=cfg.april_scale,
                bear_fast_exit=bear_fast_exit,
                frozen_liquidity=frozen_liq,
                frozen_scale=cfg.liquidity_frozen_scale,
            )

        budget = ramp_state["pure_ramp_budget"] if spec.regime_ramp_mode == "pure_ramp_2d" else binary_scale
        if spec.gamma_mode == "dynamic_stress":
            gamma_series = spec.gamma_low + (spec.gamma_high - spec.gamma_low) * ramp_state["market_stress"]
        else:
            gamma_series = np.full(len(all_dates), spec.risk_aversion_base, dtype=np.float64)

        return build_continuous_optimized_weights(
            sc_use,
            ret,
            traded,
            univ.tradable_universe,
            hold_mask_relaxed,
            sw_l1,
            risk_budget=budget,
            risk_aversion_series=gamma_series,
            max_stock_weight=spec.max_stock_weight,
            max_ind_weight=spec.max_ind_weight,
            turnover_penalty=spec.turnover_penalty,
            vol_damping_beta=spec.vol_damping_beta,
            cov_shrinkage=spec.cov_shrinkage,
            candidate_pool_k=spec.candidate_pool_k,
        )

    def _simulate_weights(
        name: str,
        w_full: np.ndarray,
        *,
        slippage_bps: float = 8.0,
        initial_capital: float | None = None,
        compute_structure: bool = True,
    ) -> dict[str, Any]:
        cap = cfg.initial_capital if initial_capital is None else float(initial_capital)
        sim_cfg = SimConfig(
            initial_capital=cap,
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

        sh_r = prod_sh_5 if slippage_bps <= 12.0 else prod_sh_20
        sh_cost = cfg.effective_shield_cost_bps if slippage_bps <= 12.0 else max(cfg.effective_shield_cost_bps, slippage_bps)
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
            "eq_raw_r": eq_r,
            "eq_open_lev": eq_open_lev,
            "yearly_shield": {int(k): float(v) for k, v in compute_yearly_returns(tot_s).items()},
            "yearly_cash": {int(k): float(v) for k, v in compute_yearly_returns(eq_s).items()},
        }

    # 4. Run 8-candidate refinement scorecard
    ablation_rows: list[dict[str, Any]] = []
    structure_rows: list[dict[str, Any]] = []
    trade_rows: list[dict[str, Any]] = []
    variant_evals: dict[str, dict[str, Any]] = {}
    variant_weights: dict[str, np.ndarray] = {}
    spec_map = {s.name: s for s in ABLATION_LADDER_SPECS}

    for spec in ABLATION_LADDER_SPECS:
        t_v = time.time()
        w_v = _build_weights_for_spec(spec)
        ev = _simulate_weights(spec.name, w_v, slippage_bps=8.0, compute_structure=True)
        row = {"stage": spec.stage, **ev["summary"]}
        ablation_rows.append(row)
        structure_rows.append(ev["structure"])
        trade_rows.append(ev["trade_profile"])
        variant_evals[spec.name] = ev
        variant_weights[spec.name] = w_v
        if verbose:
            print(
                f"  [Refinement] {spec.name:32s} | Full={row['full_cagr_pct']}% Sh={row['full_sharpe']} "
                f"| OOS={row['oos_cagr_pct']}% Sh={row['oos_sharpe']} MDD={row['oos_mdd_pct']}% "
                f"| EqOOS Sh={row['oos_eq_sharpe']} | TO={row['ann_turnover']} ({time.time() - t_v:.1f}s)",
                flush=True,
            )

    # Strict IS-only champion selection
    is_champ_name = _select_is_champion(ablation_rows, exclude_names={"prod_baseline"})
    champ_spec = spec_map[is_champ_name]
    key_finalists = list(
        dict.fromkeys(
            [
                "prod_baseline",
                "champ_b050_k105",
                "champ_b065_k105",
                "refine_pure_ramp2d",
                "refine_dyn_gamma",
                is_champ_name,
            ]
        )
    )

    # 5. Macro ETF Shield De-Bubbling Audit (6 idle-cash regimes across prod, champ_b050, and IS champion)
    debubble_targets = list(dict.fromkeys(["prod_baseline", "champ_b050_k105", is_champ_name]))
    shield_order = (
        ("actual_macro_shield", cfg.effective_shield_cost_bps),
        ("smooth_full_sat_shield", cfg.effective_shield_cost_bps),
        ("bond_only_no_gold_comm", 5.0),
        ("money_market_only", 2.0),
        ("zero_return_cash", 0.0),
        ("bear_shield_neg5pct_yr", 0.0),
    )
    shield_debubble_rows: list[dict[str, Any]] = []
    for nm in debubble_targets:
        ev = variant_evals[nm]
        for sh_key, sh_cost in shield_order:
            sh_series = shields_dict["normal"][sh_key][eval_mask]
            r_comb = overlay_idle_cash_with_etf(ev["eq_raw_r"], ev["eq_open_lev"], sh_series, sh_cost, aligned_at_open=True)
            s_comb = pd.Series(r_comb, index=eval_dates)
            mf = compute_perf_summary(s_comb, cfg.trading_days_per_year)
            mi = compute_perf_summary(s_comb.iloc[is_slice], cfg.trading_days_per_year) if np.any(is_slice) else {}
            mo = compute_perf_summary(s_comb.iloc[oos_slice], cfg.trading_days_per_year) if np.any(oos_slice) else {}
            shield_debubble_rows.append(
                {
                    "variant": nm,
                    "idle_cash_regime": sh_key,
                    "full_cagr_pct": mf.get("CAGR%"),
                    "full_sharpe": mf.get("Sharpe"),
                    "full_mdd_pct": mf.get("MDD%"),
                    "full_calmar": mf.get("Calmar"),
                    "is_sharpe": mi.get("Sharpe"),
                    "oos_cagr_pct": mo.get("CAGR%"),
                    "oos_sharpe": mo.get("Sharpe"),
                    "oos_mdd_pct": mo.get("MDD%"),
                    "oos_calmar": mo.get("Calmar"),
                }
            )

    # 6. Institutional Capital Capacity (0.5M / 1M / 5M / 20M) x Slippage (8 / 15 / 20 / 30 bps) Stress Grid
    cap_slip_rows: list[dict[str, Any]] = []
    stress_grid = (
        (1_000_000.0, 8.0),
        (1_000_000.0, 15.0),
        (1_000_000.0, 20.0),
        (1_000_000.0, 30.0),
        (500_000.0, 8.0),
        (5_000_000.0, 8.0),
        (20_000_000.0, 8.0),
        (5_000_000.0, 20.0),
    )
    for nm in list(dict.fromkeys(["prod_baseline", is_champ_name])):
        w_nm = variant_weights[nm]
        for cap_val, slip_val in stress_grid:
            ev_cs = (
                variant_evals[nm]
                if (cap_val == cfg.initial_capital and slip_val == 8.0)
                else _simulate_weights(nm, w_nm, slippage_bps=slip_val, initial_capital=cap_val, compute_structure=False)
            )
            cap_slip_rows.append(
                {
                    "variant": nm,
                    "capital_m_cny": round(cap_val / 1e6, 1),
                    "slippage_bps": int(slip_val),
                    **{k: v for k, v in ev_cs["summary"].items() if k != "variant"},
                }
            )

    # 7. Per-Seed Stability (4 disjoint seeds) + Monthly Win-Rate & Max Underwater Recovery Audit
    seed_stability_rows: list[dict[str, Any]] = []
    prod_ref_s = pd.Series(variant_evals["prod_baseline"]["tot_r"], index=eval_dates)

    # First append ensemble rows with monthly/underwater stats
    for nm in key_finalists:
        ev = variant_evals[nm]
        m_prof = compute_monthly_and_underwater_profile(pd.Series(ev["tot_r"], index=eval_dates), ref_rets=prod_ref_s)
        seed_stability_rows.append(
            {
                "group": "ensemble_4seed",
                "label": nm,
                "full_cagr_pct": ev["summary"]["full_cagr_pct"],
                "full_sharpe": ev["summary"]["full_sharpe"],
                "full_mdd_pct": ev["summary"]["full_mdd_pct"],
                "oos_cagr_pct": ev["summary"]["oos_cagr_pct"],
                "oos_sharpe": ev["summary"]["oos_sharpe"],
                "oos_eq_sharpe": ev["summary"]["oos_eq_sharpe"],
                **m_prof,
            }
        )

    # Compare 4 disjoint single seeds for prod_baseline vs IS-selected champion
    for s_idx, s_sc in enumerate(seed_smooths):
        for tag, sp in (("prod_baseline", spec_map["prod_baseline"]), (is_champ_name, champ_spec)):
            w_sd = _build_weights_for_spec(sp, score_in=s_sc)
            ev_sd = _simulate_weights(f"{tag}_s{s_idx}", w_sd, slippage_bps=8.0, compute_structure=False)
            m_prof = compute_monthly_and_underwater_profile(pd.Series(ev_sd["tot_r"], index=eval_dates), ref_rets=prod_ref_s)
            seed_stability_rows.append(
                {
                    "group": f"single_seed_{tag}",
                    "label": f"{tag}__seed{s_idx}",
                    "full_cagr_pct": ev_sd["summary"]["full_cagr_pct"],
                    "full_sharpe": ev_sd["summary"]["full_sharpe"],
                    "full_mdd_pct": ev_sd["summary"]["full_mdd_pct"],
                    "oos_cagr_pct": ev_sd["summary"]["oos_cagr_pct"],
                    "oos_sharpe": ev_sd["summary"]["oos_sharpe"],
                    "oos_eq_sharpe": ev_sd["summary"]["oos_eq_sharpe"],
                    **m_prof,
                }
            )

    # 8. Crisis windows & calendar-year returns
    crisis_map = {nm: variant_evals[nm]["tot_r"] for nm in key_finalists}
    crisis_rows = compute_window_metrics(eval_dates, crisis_map, windows=CRISIS_WINDOWS)
    yearly_shield = [{"variant": nm, **variant_evals[nm]["yearly_shield"]} for nm in key_finalists]
    yearly_cash = [{"variant": nm, **variant_evals[nm]["yearly_cash"]} for nm in key_finalists]

    elapsed = round(time.time() - t0, 1)
    if verbose:
        print(
            f"[ContinuousSignOff] Round-9 completed in {elapsed:.1f}s. IS-selected champion: {is_champ_name}",
            flush=True,
        )

    return {
        "meta": {
            "round": 9,
            "is_selected_champion": is_champ_name,
            "n_ablation_variants": len(ablation_rows),
            "n_plateau_checks": len(seed_stability_rows),
            "rt_seeds": rt_seeds,
            "def_seeds": 0,
            "elapsed_sec": elapsed,
        },
        "ablation_ladder": ablation_rows,
        "portfolio_structure_audit": structure_rows,
        "trade_profit_profiles": trade_rows,
        "shield_debubble_audit": shield_debubble_rows,
        "capacity_friction_grid": cap_slip_rows,
        "seed_monthly_underwater_audit": seed_stability_rows,
        "crisis_window_audit": crisis_rows,
        "yearly_returns_with_shield": yearly_shield,
        "yearly_returns_zero_cash": yearly_cash,
        # Keep backward-compatible keys populated for downstream CSV/JSON consumers
        "shield_comparison": shield_debubble_rows,
        "stress_showdown": cap_slip_rows,
        "plateau_audit": seed_stability_rows,
    }
