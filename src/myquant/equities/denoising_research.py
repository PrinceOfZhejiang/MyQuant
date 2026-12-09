"""Round-10 Zero-Lag Structural Denoising & Losing-Trade Forensics Lab (Read-Only).

Systematically tests strictly causal, zero-lag denoising upgrades on top of the
newly promoted production champion (`4-seed Right-Tail ExtraTrees + cov_l1_convex`)
without mutating any live strategy code:

1. Losing-Trade Microstructure Forensics on the production champion (categorizing
   every closed trade into clean vs blowoff-volume upper-shadow, 5d chase surge,
   high-volatility tail, falling-knife, and high cross-seed disagreement).
2. 85-Feature Signal-to-Noise Audit (IS vs OOS Rank IC / IR ranking top true
   alpha features and bottom noisy/decayed features).
3. Random Matrix Theory (RMT / Marchenko-Pastur) Eigenvalue-Cleaned Covariance
   replacing ad-hoc linear shrinkage with zero new hyperparameters.
4. Target-Label Denoising: 3-day averaged exit open price (`open[t+h..t+h+2]`,
   strict `embargo=h+3`), panic-cross-section sample down-weighting, and wide-tail
   Huber regression loss (`alpha=0.12`).
5. Strictly Causal Rolling Feature Pruning (selecting Top-60 / Top-45 features
   strictly inside each walk-forward training window before `t0 - embargo`).
6. Same-Target Heterogeneous Model Denoising (`ExtraTrees + Regularized LGBM +
   Cross-Sectional Ridge` all trained on the exact same right-tail industry-residual
   targets to cut single-family estimation variance without destructive interference).
7. Microstructure Blowoff Entry Guard & Full-Stack Denoised Ablation vs Production
   Champion across 8 bps / 20 bps slippage and Actual Shield / 0% Cash.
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
from myquant.equities.continuous_portfolio_research import audit_portfolio_structure
from myquant.equities.features import (
    EXTENDED_SMALLCAP_FEATURE_NAMES,
    SMALLCAP_FEATURE_NAMES,
    PackedFeatureMatrix,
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
    _compute_refit_boundaries,
    build_industry_residual_target,
    build_open_to_open_target,
    combine_asymmetric_classifier_horizons,
    combine_gbdt_horizons,
    probit_rank_score,
)
from myquant.equities.portfolio_optimizer import (
    build_covariance_l1_weights,
    estimate_causal_shrunk_covariance,
    solve_l1_turnover_mv_qp,
)
from myquant.equities.profit_exit_research import compute_trade_profit_profile
from myquant.equities.strategy import (
    cache_to_market_panel,
    compute_perf_summary,
    compute_yearly_returns,
    count_weekly_orders,
)
from myquant.equities.universe import CausalUniverseMasks, build_causal_liquid_universe

CovMethod = Literal["lw_const_corr", "rmt_mp_clip", "rmt_mp_plus_shrink10"]


@dataclass(frozen=True)
class DenoisingVariantSpec:
    """Declarative specification for a Round-10 zero-lag denoising experiment."""

    name: str
    stage: str
    description: str
    score_key: str = "prod_4seed_et"
    cov_method: CovMethod = "lw_const_corr"
    use_blowoff_guard: bool = False
    use_disagree_shrink: bool = False


def build_smoothed_exit_open_target(
    open_p: np.ndarray,
    traded: np.ndarray,
    limit_up_open: np.ndarray,
    horizon: int,
) -> np.ndarray:
    """Build strictly causal 3-day averaged exit open return: mean(open[t+h..t+h+2]) / open[t+1] - 1.

    Reduces single-day exit open-auction gap noise variance by ~2-3x while preserving the exact
    expected holding horizon `h`. Must be paired with `embargo >= h + 3` during walk-forward training.
    """
    if horizon < 2:
        raise ValueError("horizon must be >= 2 for 3-day exit averaging")
    n_t, n_s = open_p.shape
    tgt = np.full((n_t, n_s), np.nan, dtype=np.float64)
    max_t = n_t - horizon - 2
    if max_t <= 0:
        return tgt

    o_in = open_p[1 : max_t + 1]
    in_ok = (o_in > 0.0) & traded[1 : max_t + 1] & (~limit_up_open[1 : max_t + 1])

    exit_sum = np.zeros((max_t, n_s), dtype=np.float64)
    exit_cnt = np.zeros((max_t, n_s), dtype=np.float64)
    for offset in (horizon, horizon + 1, horizon + 2):
        o_ex = open_p[offset : max_t + offset]
        ex_ok = (o_ex > 0.0) & traded[offset : max_t + offset]
        exit_sum += np.where(ex_ok, o_ex, 0.0)
        exit_cnt += ex_ok.astype(np.float64)

    ok = in_ok & (exit_cnt >= 2.0)
    mean_ex = np.where(ok, exit_sum / np.where(ok, exit_cnt, 1.0), 1.0)
    tgt[:max_t] = np.where(ok, mean_ex / np.where(ok, o_in, 1.0) - 1.0, np.nan)
    return tgt


def estimate_rmt_denoised_covariance(
    ret_window: np.ndarray,
    *,
    half_life: float = 30.0,
    vol_beta: float = 0.50,
    extra_shrinkage: float = 0.0,
    horizon_scale: float = 20.0,
    min_daily_vol: float = 0.012,
    max_daily_vol: float = 0.085,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate causal covariance cleaned via Random Matrix Theory (Marchenko-Pastur clipping).

    Retains all eigenvalues strictly above the self-consistent Marchenko-Pastur bulk upper
    edge `lambda_+ = sigma_noise^2 * (1 + sqrt(m / L_eff))^2` (true sector/factor crowding
    modes) and replaces all random bulk eigenvalues with their mean, preserving trace=m
    with zero tuned shrinkage hyperparameters.
    """
    n_obs, m = ret_window.shape
    if m == 0:
        return np.zeros((0, 0), dtype=np.float64), np.zeros(0, dtype=np.float64)
    if n_obs < 12 or m <= 2:
        return estimate_causal_shrunk_covariance(
            ret_window, half_life=half_life, shrinkage=0.35, vol_beta=vol_beta, horizon_scale=horizon_scale
        )

    ages = np.arange(n_obs - 1, -1, -1, dtype=np.float64)
    w_t = np.exp(-np.log(2.0) * ages / max(half_life, 1.0))
    w_t /= float(np.sum(w_t))
    l_eff = 1.0 / float(np.sum(w_t * w_t))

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

    # Symmetric eigendecomposition (ascending eigenvalues)
    eigvals, eigvecs = np.linalg.eigh(corr)
    eigvals = np.maximum(eigvals, 0.0)
    q = float(m) / max(l_eff, 10.0)
    mp_mult = (1.0 + np.sqrt(q)) ** 2

    # 2-step self-consistent noise variance sigma_noise^2 estimation
    sig2 = 1.0
    for _ in range(2):
        lam_plus = sig2 * mp_mult
        signal_mask = eigvals > lam_plus
        if np.any(signal_mask) and int(np.sum(signal_mask)) < m:
            sig2 = max(0.05, float(1.0 - np.sum(eigvals[signal_mask]) / float(m)))
        else:
            break

    lam_plus = sig2 * mp_mult
    bulk_mask = eigvals <= lam_plus
    # Always preserve at least the top-1 market mode and clean at least the bottom bulk
    if np.all(bulk_mask):
        bulk_mask[-1] = False
    cleaned_vals = eigvals.copy()
    if np.any(bulk_mask):
        bulk_mean = max(float(np.mean(eigvals[bulk_mask])), 0.05)
        cleaned_vals[bulk_mask] = bulk_mean

    corr_rmt = (eigvecs * cleaned_vals[None, :]) @ eigvecs.T
    corr_rmt = 0.5 * (corr_rmt + corr_rmt.T)
    d_rmt = np.sqrt(np.maximum(np.diag(corr_rmt), 1e-8))
    corr_rmt = corr_rmt / np.outer(d_rmt, d_rmt)
    corr_rmt = np.clip(corr_rmt, -0.98, 0.98)
    np.fill_diagonal(corr_rmt, 1.0)

    if extra_shrinkage > 0.0:
        off_sum = float(np.sum(corr_rmt) - m)
        avg_rho = float(np.clip(off_sum / float(m * (m - 1)), 0.0, 0.85))
        tgt_c = np.full((m, m), avg_rho, dtype=np.float64)
        np.fill_diagonal(tgt_c, 1.0)
        corr_rmt = (1.0 - extra_shrinkage) * corr_rmt + extra_shrinkage * tgt_c
        np.fill_diagonal(corr_rmt, 1.0)

    beta = float(np.clip(vol_beta, 0.0, 1.0))
    ref_vol = float(np.median(daily_vol))
    eff_vol = (daily_vol ** beta) * (ref_vol ** (1.0 - beta))

    cov_daily = corr_rmt * np.outer(eff_vol, eff_vol)
    cov_daily = 0.5 * (cov_daily + cov_daily.T) + (1e-6 * np.eye(m, dtype=np.float64))
    return cov_daily * float(horizon_scale), daily_vol


def build_rmt_or_shrunk_covariance_l1_weights(
    score: np.ndarray,
    ret: np.ndarray,
    traded: np.ndarray,
    entry_mask: np.ndarray,
    hold_mask: np.ndarray,
    sw_l1: np.ndarray,
    *,
    risk_budget: np.ndarray,
    cov_method: CovMethod = "lw_const_corr",
    disagree_mat: np.ndarray | None = None,
    max_stock_weight: float = 0.08,
    max_ind_weight: float = 0.25,
    risk_aversion: float = 1.60,
    turnover_penalty: float = 0.0105,
    vol_damping_beta: float = 0.50,
    cov_window: int = 60,
    cov_shrinkage: float = 0.35,
    candidate_pool_k: int = 65,
    alpha_scale: float = 0.025,
) -> np.ndarray:
    """Build daily weights using either production LW shrinkage or RMT Marchenko-Pastur covariance."""
    if cov_method == "lw_const_corr" and disagree_mat is None:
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

        order_e = entry_cands[np.argsort(-sc[entry_cands])[:candidate_pool_k]] if len(entry_cands) > candidate_pool_k else entry_cands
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
        if disagree_mat is not None:
            d_c = disagree_mat[t, cands]
            d_c = np.where(np.isfinite(d_c), np.clip(d_c, 0.0, 2.5), 0.4)
            alpha_c = np.where(alpha_c > 0.0, alpha_c / (1.0 + 0.25 * d_c), alpha_c)

        wp_c = prev_w[cands]
        upper_c = np.where(valid_entry[cands], float(max_stock_weight), wp_c)

        w_start = max(0, t - cov_window + 1)
        r_win = ret_clean[w_start : t + 1, cands]
        if cov_method == "rmt_mp_clip":
            cov_c, _ = estimate_rmt_denoised_covariance(
                r_win, half_life=30.0, vol_beta=vol_damping_beta, extra_shrinkage=0.0, horizon_scale=20.0
            )
        elif cov_method == "rmt_mp_plus_shrink10":
            cov_c, _ = estimate_rmt_denoised_covariance(
                r_win, half_life=30.0, vol_beta=vol_damping_beta, extra_shrinkage=0.10, horizon_scale=20.0
            )
        else:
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


def select_causal_top_features_from_samples(
    X: np.ndarray,
    y: np.ndarray,
    grp: np.ndarray,
    *,
    keep_k: int,
) -> np.ndarray:
    """Select top-`keep_k` feature column indices strictly causally by historical daily IC-IR.

    Computed exclusively inside the training matrix `(X, y, grp)` gathered strictly before `t0 - embargo`.
    """
    n_f = X.shape[1]
    if keep_k >= n_f or len(grp) < 3:
        return np.arange(n_f, dtype=np.int64)

    ic_mat = np.full((len(grp), n_f), np.nan, dtype=np.float64)
    pos = 0
    for gi, g in enumerate(grp):
        g_int = int(g)
        if g_int < 15:
            pos += g_int
            continue
        xg = X[pos : pos + g_int].astype(np.float64)
        yg = y[pos : pos + g_int].astype(np.float64)
        pos += g_int

        ym = yg - float(np.mean(yg))
        yn = float(np.sqrt(np.sum(ym * ym)))
        if yn <= 1e-10:
            continue

        fin = np.isfinite(xg)
        cnt = np.sum(fin, axis=0)
        ok_f = cnt >= max(10, g_int // 3)
        if not np.any(ok_f):
            continue
        x_sub = xg[:, ok_f]
        f_sub = fin[:, ok_f]
        c_sub = cnt[ok_f].astype(np.float64)
        mu_x = np.sum(np.where(f_sub, x_sub, 0.0), axis=0) / c_sub
        xc = np.where(f_sub, x_sub - mu_x[None, :], 0.0)
        xn = np.sqrt(np.sum(xc * xc, axis=0))
        num = ym @ xc
        ic_vals = np.where(xn > 1e-10, num / (yn * np.where(xn > 1e-10, xn, 1.0)), np.nan)
        ic_mat[gi, ok_f] = ic_vals

    # Score each feature by |mean_IC| / (std_IC + 0.02) to reward both strength and stability
    ok = np.isfinite(ic_mat)
    cnt_f = np.sum(ok, axis=0)
    mu_ic = np.where(cnt_f >= 3, np.sum(np.where(ok, ic_mat, 0.0), axis=0) / np.maximum(cnt_f, 1), 0.0)
    var_ic = np.where(
        cnt_f >= 3,
        np.sum(np.where(ok, (ic_mat - mu_ic[None, :]) ** 2, 0.0), axis=0) / np.maximum(cnt_f, 1),
        1.0,
    )
    sd_ic = np.sqrt(np.maximum(var_ic, 0.0))
    snr = np.abs(mu_ic) / (sd_ic + 0.025)
    top_idx = np.sort(np.argsort(-snr)[:keep_k]).astype(np.int64)
    return top_idx


def _gather_weighted_samples(
    feat_stack: np.ndarray | PackedFeatureMatrix,
    train_mask: np.ndarray,
    tgt: np.ndarray,
    t0: int,
    *,
    embargo: int,
    train_window: int = 480,
    stride: int = 10,
    half_life: float = 240.0,
    clip_low: float = -0.25,
    clip_high: float = 0.60,
    day_quality_weight: np.ndarray | None = None,
    min_train_end: int = 160,
    min_daily_obs: int = 60,
    min_groups: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Gather causal cross-sections strictly prior to `t0 - embargo` with optional day-quality weights."""
    tr_end = t0 - embargo
    if tr_end < min_train_end:
        return None
    tr_start = max(0, tr_end - train_window)
    tr_days = np.arange(tr_start, tr_end, stride)

    is_packed = isinstance(feat_stack, PackedFeatureMatrix)
    x_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    grp_list: list[int] = []

    for td in tr_days:
        if is_packed:
            a, b = int(feat_stack.offsets[td]), int(feat_stack.offsets[td + 1])
            if b - a < min_daily_obs:
                continue
            cols = feat_stack.col_s[a:b]
            ok = train_mask[td, cols] & np.isfinite(tgt[td, cols])
            n = int(np.sum(ok))
            if n < min_daily_obs:
                continue
            idx = cols[ok]
            x_day = feat_stack.values[a:b][ok]
        else:
            idx = np.flatnonzero(train_mask[td] & np.isfinite(tgt[td]))
            n = len(idx)
            if n < min_daily_obs:
                continue
            x_day = feat_stack[td, idx, :]

        yd = tgt[td, idx]
        y_exc = np.clip(yd - np.mean(yd), clip_low, clip_high)
        decay = float(np.exp(-np.log(2.0) * float(tr_end - td) / half_life))
        if day_quality_weight is not None:
            decay *= float(day_quality_weight[td])
        x_list.append(x_day)
        y_list.append(y_exc)
        w_list.append(np.full(n, decay, dtype=np.float64))
        grp_list.append(n)

    if len(grp_list) < min_groups:
        return None
    return np.vstack(x_list), np.concatenate(y_list), np.concatenate(w_list), np.asarray(grp_list, dtype=np.int32)


def run_walkforward_denoised_tree_model(
    X_stack: np.ndarray | PackedFeatureMatrix,
    train_mask: np.ndarray,
    pred_mask: np.ndarray,
    targets: dict[int, np.ndarray],
    dates: pd.DatetimeIndex,
    cfg: SmallCapMLConfig,
    *,
    extra_trees: bool = True,
    reg_objective: Literal["regression", "huber"] = "regression",
    huber_alpha: float = 0.12,
    embargo_extra: int = 2,
    day_quality_weight: np.ndarray | None = None,
    causal_top_k_features: int | None = None,
    n_seeds: int | None = None,
    predict_start_idx: int = 0,
    min_train_end: int = 160,
    min_daily_obs: int = 60,
    min_groups: int = 12,
    seed_offset: int = 907,
    track_disagreement: bool = False,
    tag: str = "denoised_et",
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Train walk-forward dual-head right-tail tree model with configurable zero-lag denoising."""
    n_t, n_s, _ = X_stack.shape
    horizons = tuple(cfg.horizons)
    eff_seeds = int(cfg.n_seeds if n_seeds is None else n_seeds)
    ff = (0.35 if cfg.feature_set == "extended" else 0.40) if extra_trees else 0.45

    out_reg = {f"l2_raw_h{h}": np.full((n_t, n_s), np.nan, dtype=np.float32) for h in horizons}
    out_reg_std = (
        {f"l2_raw_h{h}": np.full((n_t, n_s), np.nan, dtype=np.float32) for h in horizons}
        if track_disagreement
        else None
    )
    out_cls = {f"{hd}_h{h}": np.full((n_t, n_s), np.nan, dtype=np.float32) for h in horizons for hd in ("top15", "bot20")}
    refit_starts = _compute_refit_boundaries(dates, cfg.refit_months)

    base_p = {
        "boosting_type": "gbdt",
        "learning_rate": 0.04,
        "num_leaves": cfg.et_num_leaves if extra_trees else cfg.lgbm_num_leaves,
        "max_depth": cfg.et_max_depth if extra_trees else cfg.lgbm_max_depth,
        "min_data_in_leaf": cfg.et_min_data_in_leaf if extra_trees else cfg.lgbm_min_data_in_leaf,
        "feature_fraction": ff,
        "bagging_fraction": 0.70,
        "bagging_freq": 1,
        "lambda_l1": 2.0,
        "lambda_l2": cfg.et_lambda_l2 if extra_trees else cfg.lgbm_lambda_l2,
        "max_bin": 63,
        "extra_trees": extra_trees,
        "num_threads": cfg.num_threads,
        "verbose": -1,
        "deterministic": True,
        "force_col_wise": True,
    }
    p_reg = {**base_p, "objective": reg_objective}
    if reg_objective == "huber":
        p_reg["alpha"] = float(huber_alpha)
    p_cls = {**base_p, "objective": "binary"}
    n_rounds = cfg.et_n_rounds if extra_trees else cfg.lgbm_n_rounds

    is_packed = isinstance(X_stack, PackedFeatureMatrix)
    n_steps = len(refit_starts) - 1
    t_s = time.time()

    for k in range(n_steps):
        t0, t1 = refit_starts[k], refit_starts[k + 1]
        if t1 <= predict_start_idx:
            continue
        step_reg: dict[str, tuple[list[lgb.Booster], np.ndarray | None]] = {}
        step_cls: dict[str, tuple[list[lgb.Booster], np.ndarray | None]] = {}

        # Optional strictly causal feature pruning anchored on the middle horizon (20d)
        selected_cols: np.ndarray | None = None
        if causal_top_k_features is not None:
            ref_h = 20 if 20 in targets else horizons[0]
            ref_packed = _gather_weighted_samples(
                X_stack,
                train_mask,
                targets[ref_h],
                t0,
                embargo=ref_h + embargo_extra,
                train_window=cfg.train_window,
                stride=10,
                half_life=cfg.half_life,
                clip_low=cfg.target_clip_low,
                clip_high=cfg.target_clip_high,
                day_quality_weight=day_quality_weight,
                min_train_end=min_train_end,
                min_daily_obs=min_daily_obs,
                min_groups=min_groups,
            )
            if ref_packed is not None:
                selected_cols = select_causal_top_features_from_samples(
                    ref_packed[0], ref_packed[1], ref_packed[3], keep_k=causal_top_k_features
                )

        for h in horizons:
            tgt = targets[h]
            st_stride = 5 if h <= 5 else (10 if h <= 20 else 15)
            packed = _gather_weighted_samples(
                X_stack,
                train_mask,
                tgt,
                t0,
                embargo=h + embargo_extra,
                train_window=cfg.train_window,
                stride=st_stride,
                half_life=cfg.half_life,
                clip_low=cfg.target_clip_low,
                clip_high=cfg.target_clip_high,
                day_quality_weight=day_quality_weight,
                min_train_end=min_train_end,
                min_daily_obs=min_daily_obs,
                min_groups=min_groups,
            )
            if packed is None:
                continue
            X_raw, y_raw, w_row, grp = packed
            X_use = X_raw[:, selected_cols] if selected_cols is not None else X_raw

            y_top15 = np.zeros(len(y_raw), dtype=np.float32)
            y_bot20 = np.zeros(len(y_raw), dtype=np.float32)
            pos = 0
            for g in grp:
                yr = y_raw[pos : pos + g]
                y_top15[pos : pos + g] = (yr >= np.quantile(yr, 0.85)).astype(np.float32)
                y_bot20[pos : pos + g] = (yr <= np.quantile(yr, 0.20)).astype(np.float32)
                pos += g

            seeds = tuple(seed_offset + k * 7 + h + 402 * s for s in range(eff_seeds))
            ds = lgb.Dataset(
                X_use,
                label=y_raw,
                weight=w_row,
                params={"max_bin": 63, "verbose": -1, "num_threads": cfg.num_threads},
                free_raw_data=False,
            ).construct()
            step_reg[f"l2_raw_h{h}"] = (
                [
                    lgb.train(
                        {**p_reg, "seed": sd, "feature_fraction_seed": sd, "bagging_seed": sd},
                        ds,
                        num_boost_round=n_rounds,
                    )
                    for sd in seeds
                ],
                selected_cols,
            )
            for hd, y_bin in (("top15", y_top15), ("bot20", y_bot20)):
                ds.set_label(y_bin)
                step_cls[f"{hd}_h{h}"] = (
                    [
                        lgb.train(
                            {**p_cls, "seed": sd, "feature_fraction_seed": sd, "bagging_seed": sd},
                            ds,
                            num_boost_round=n_rounds,
                        )
                        for sd in seeds
                    ],
                    selected_cols,
                )
            del ds

        p_start = max(t0, predict_start_idx)
        if step_reg or step_cls:
            if is_packed:
                a0, a1 = int(X_stack.offsets[p_start]), int(X_stack.offsets[t1])
                if a1 > a0:
                    Xt_full = X_stack.values[a0:a1]
                    for key, (bs, sel_c) in step_reg.items():
                        Xt_use = Xt_full[:, sel_c] if sel_c is not None else Xt_full
                        p_each = [b.predict(Xt_use, num_threads=cfg.num_threads) for b in bs]
                        p_mean32 = (sum(p_each) / float(len(bs))).astype(np.float32)
                        p_std32 = (
                            np.std(np.stack(p_each, axis=0), axis=0, ddof=1).astype(np.float32)
                            if (out_reg_std is not None and len(bs) > 1)
                            else None
                        )
                        for t in range(p_start, t1):
                            ta, tb = int(X_stack.offsets[t]), int(X_stack.offsets[t + 1])
                            if tb <= ta:
                                continue
                            cols = X_stack.col_s[ta:tb]
                            ok = pred_mask[t, cols]
                            if np.any(ok):
                                sl = slice(ta - a0, tb - a0)
                                out_reg[key][t, cols[ok]] = p_mean32[sl][ok]
                                if out_reg_std is not None and p_std32 is not None:
                                    out_reg_std[key][t, cols[ok]] = p_std32[sl][ok]
                    for key, (bs, sel_c) in step_cls.items():
                        Xt_use = Xt_full[:, sel_c] if sel_c is not None else Xt_full
                        pred = sum(b.predict(Xt_use, num_threads=cfg.num_threads) for b in bs) / float(len(bs))
                        p32 = pred.astype(np.float32)
                        for t in range(p_start, t1):
                            ta, tb = int(X_stack.offsets[t]), int(X_stack.offsets[t + 1])
                            if tb <= ta:
                                continue
                            cols = X_stack.col_s[ta:tb]
                            ok = pred_mask[t, cols]
                            if np.any(ok):
                                out_cls[key][t, cols[ok]] = p32[ta - a0 : tb - a0][ok]
            else:
                for t in range(p_start, t1):
                    idx = np.flatnonzero(pred_mask[t])
                    if len(idx) == 0:
                        continue
                    Xt_full = X_stack[t, idx, :]
                    for key, (bs, sel_c) in step_reg.items():
                        Xt_use = Xt_full[:, sel_c] if sel_c is not None else Xt_full
                        p_each = [b.predict(Xt_use, num_threads=cfg.num_threads) for b in bs]
                        out_reg[key][t, idx] = (sum(p_each) / float(len(bs))).astype(np.float32)
                        if out_reg_std is not None and len(bs) > 1:
                            out_reg_std[key][t, idx] = np.std(np.stack(p_each, axis=0), axis=0, ddof=1).astype(np.float32)
                    for key, (bs, sel_c) in step_cls.items():
                        Xt_use = Xt_full[:, sel_c] if sel_c is not None else Xt_full
                        out_cls[key][t, idx] = (sum(b.predict(Xt_use, num_threads=cfg.num_threads) for b in bs) / float(len(bs))).astype(
                            np.float32
                        )

        if verbose and ((k + 1) % 9 == 0 or k == n_steps - 1):
            print(
                f"    [{tag}] refit {k + 1}/{n_steps} ({dates[t0].strftime('%Y-%m-%d')}) "
                f"elapsed={time.time() - t_s:.1f}s",
                flush=True,
            )

    sc_et = combine_gbdt_horizons(
        out_reg, pred_mask, horizons=horizons, horizon_weights=cfg.horizon_weights, objs=("l2_raw",)
    )
    sc_cls = combine_asymmetric_classifier_horizons(
        out_cls, pred_mask, w_bot=cfg.asym_bot_weight, horizons=horizons, horizon_weights=cfg.horizon_weights
    )
    probit_score = (
        cfg.right_tail_reg_weight * probit_rank_score(sc_et, pred_mask)
        + cfg.right_tail_cls_weight * probit_rank_score(sc_cls, pred_mask)
    )

    disagree_mat: np.ndarray | None = None
    if out_reg_std is not None:
        acc = np.zeros((n_t, n_s), dtype=np.float64)
        for h, hw in zip(horizons, cfg.horizon_weights):
            rp = out_reg[f"l2_raw_h{h}"].astype(np.float64)
            rs = out_reg_std[f"l2_raw_h{h}"].astype(np.float64)
            ok = pred_mask & np.isfinite(rp)
            cnt = np.sum(ok, axis=1, keepdims=True)
            mu = np.where(cnt > 0, np.sum(np.where(ok, rp, 0.0), axis=1, keepdims=True) / np.maximum(cnt, 1), 0.0)
            var = np.where(cnt > 1, np.sum(np.where(ok, (rp - mu) ** 2, 0.0), axis=1, keepdims=True) / np.maximum(cnt, 1), np.nan)
            sd = np.sqrt(np.maximum(var, 0.0))
            sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)
            acc += hw * np.where(np.isfinite(rs), rs / sd, 0.0)
        disagree_mat = np.where(pred_mask, acc, np.nan)

    del out_reg, out_cls, out_reg_std
    gc.collect()
    return probit_score, disagree_mat


def run_walkforward_same_target_ridge(
    X_stack: np.ndarray | PackedFeatureMatrix,
    train_mask: np.ndarray,
    pred_mask: np.ndarray,
    targets: dict[int, np.ndarray],
    dates: pd.DatetimeIndex,
    cfg: SmallCapMLConfig,
    *,
    ridge_alpha: float = 5000.0,
    embargo_extra: int = 2,
    day_quality_weight: np.ndarray | None = None,
    predict_start_idx: int = 0,
    min_train_end: int = 160,
    min_daily_obs: int = 60,
    min_groups: int = 12,
    verbose: bool = True,
) -> np.ndarray:
    """Train walk-forward weighted Ridge linear model on the exact same 10/20/40d right-tail targets."""
    n_t, n_s, n_f = X_stack.shape
    horizons = tuple(cfg.horizons)
    out = {h: np.full((n_t, n_s), np.nan, dtype=np.float32) for h in horizons}
    refit_starts = _compute_refit_boundaries(dates, cfg.refit_months)
    is_packed = isinstance(X_stack, PackedFeatureMatrix)
    n_steps = len(refit_starts) - 1
    t_s = time.time()

    for k in range(n_steps):
        t0, t1 = refit_starts[k], refit_starts[k + 1]
        if t1 <= predict_start_idx:
            continue
        step_coefs: dict[int, tuple[np.ndarray, float]] = {}
        for h in horizons:
            st_stride = 5 if h <= 5 else (10 if h <= 20 else 15)
            packed = _gather_weighted_samples(
                X_stack,
                train_mask,
                targets[h],
                t0,
                embargo=h + embargo_extra,
                train_window=cfg.train_window,
                stride=st_stride,
                half_life=cfg.half_life,
                clip_low=cfg.target_clip_low,
                clip_high=cfg.target_clip_high,
                day_quality_weight=day_quality_weight,
                min_train_end=min_train_end,
                min_daily_obs=min_daily_obs,
                min_groups=min_groups,
            )
            if packed is None:
                continue
            X_raw, y_raw, w_row, _ = packed
            # Cross-sectional rank-centered features are naturally in [-0.5, 0.5]; impute NaNs with 0.0
            Xc = np.where(np.isfinite(X_raw), np.clip(X_raw.astype(np.float64), -3.0, 3.0), 0.0)
            sw = np.sqrt(np.maximum(w_row, 1e-8))
            Xw = Xc * sw[:, None]
            yw = y_raw.astype(np.float64) * sw
            xtx = Xw.T @ Xw + float(ridge_alpha) * np.eye(n_f, dtype=np.float64)
            xty = Xw.T @ yw
            coef = np.linalg.solve(xtx, xty)
            step_coefs[h] = (coef, float(np.mean(y_raw)))

        p_start = max(t0, predict_start_idx)
        if step_coefs:
            if is_packed:
                a0, a1 = int(X_stack.offsets[p_start]), int(X_stack.offsets[t1])
                if a1 > a0:
                    Xt_blk = np.where(np.isfinite(X_stack.values[a0:a1]), np.clip(X_stack.values[a0:a1].astype(np.float64), -3.0, 3.0), 0.0)
                    for h, (coef, bias) in step_coefs.items():
                        pred32 = (Xt_blk @ coef + bias).astype(np.float32)
                        for t in range(p_start, t1):
                            ta, tb = int(X_stack.offsets[t]), int(X_stack.offsets[t + 1])
                            if tb <= ta:
                                continue
                            cols = X_stack.col_s[ta:tb]
                            ok = pred_mask[t, cols]
                            if np.any(ok):
                                out[h][t, cols[ok]] = pred32[ta - a0 : tb - a0][ok]
            else:
                for t in range(p_start, t1):
                    idx = np.flatnonzero(pred_mask[t])
                    if len(idx) == 0:
                        continue
                    Xt = np.where(np.isfinite(X_stack[t, idx, :]), np.clip(X_stack[t, idx, :].astype(np.float64), -3.0, 3.0), 0.0)
                    for h, (coef, bias) in step_coefs.items():
                        out[h][t, idx] = (Xt @ coef + bias).astype(np.float32)

        if verbose and ((k + 1) % 9 == 0 or k == n_steps - 1):
            print(
                f"    [same_target_ridge] refit {k + 1}/{n_steps} ({dates[t0].strftime('%Y-%m-%d')}) "
                f"elapsed={time.time() - t_s:.1f}s",
                flush=True,
            )

    total: np.ndarray | None = None
    for h, hw in zip(horizons, cfg.horizon_weights):
        rk = fast_cs_rank(out[h].astype(np.float64), mask=pred_mask, pct=True)
        total = hw * rk if total is None else (total + hw * rk)
    assert total is not None
    return probit_rank_score(total, pred_mask)


def compute_microstructure_flags(
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    turnover_rate: np.ndarray,
    vol_20: np.ndarray,
    traded: np.ndarray,
    smallcap_pool: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute strictly causal microstructure trap flags on signal day t."""
    c = np.where(traded & np.isfinite(close_p) & (close_p > 0.0), close_p, np.nan)
    h = np.where(traded & np.isfinite(high_p) & (high_p > 0.0), high_p, c)
    lo = np.where(traded & np.isfinite(low_p) & (low_p > 0.0), low_p, c)
    tr = np.where(traded & np.isfinite(turnover_rate) & (turnover_rate > 0.0), turnover_rate, np.nan)

    ma20 = rolling_mean(c, 20, min_p=10)
    prev_c5 = pd.DataFrame(c).ffill(limit=5).shift(5).to_numpy(dtype=np.float64)
    ret5 = np.where(
        np.isfinite(c) & np.isfinite(prev_c5) & (prev_c5 > 0.0),
        c / np.where(np.isfinite(prev_c5) & (prev_c5 > 0.0), prev_c5, 1.0) - 1.0,
        np.nan,
    )
    t5 = rolling_mean(tr, 5, min_p=3)
    t20 = rolling_mean(tr, 20, min_p=10)
    turn_spike = np.where(np.isfinite(t5) & np.isfinite(t20) & (t20 > 1e-8), t5 / np.where(t20 > 1e-8, t20, 1.0), 1.0)

    hl_rng = np.maximum(h - lo, 0.0)
    upper_shadow = np.where(hl_rng > 1e-8, (h - c) / np.where(hl_rng > 1e-8, hl_rng, 1.0), 0.0)

    vol_rk = fast_cs_rank(vol_20, mask=smallcap_pool, pct=True)
    blowoff = (turn_spike > 1.8) & (upper_shadow > 0.65)
    chase_5d = np.isfinite(ret5) & (ret5 > 0.15)
    falling_knife = np.isfinite(ma20) & (ma20 > 0.0) & (c < 0.90 * ma20) & np.isfinite(ret5) & (ret5 < -0.05)
    high_vol_top20 = np.isfinite(vol_rk) & (vol_rk >= 0.80)

    return {
        "blowoff_upper_shadow": blowoff,
        "chase_surge_5d": chase_5d,
        "falling_knife": falling_knife,
        "high_vol_top20": high_vol_top20,
    }


def audit_losing_trades_forensics(
    units: np.ndarray,
    open_p: np.ndarray,
    micro_flags: dict[str, np.ndarray],
    disagree_eval: np.ndarray | None,
) -> list[dict[str, Any]]:
    """Attribute every closed trade to its entry-day microstructure bucket to identify true loss traps."""
    n_t, n_s = units.shape
    dis_high = np.zeros((n_t, n_s), dtype=bool)
    if disagree_eval is not None:
        d_rk = fast_cs_rank(disagree_eval, pct=True)
        dis_high = np.isfinite(d_rk) & (d_rk >= 0.75)

    buckets: dict[str, list[float]] = {
        "all_closed_trades": [],
        "blowoff_upper_shadow": [],
        "chase_surge_5d": [],
        "falling_knife": [],
        "high_vol_top20": [],
        "high_seed_disagree": [],
        "clean_no_warning": [],
    }
    entry_t: dict[int, int] = {}
    entry_px: dict[int, float] = {}

    for t in range(n_t):
        u_t = units[t]
        for s in list(entry_t.keys()):
            if u_t[s] <= 1e-8:
                t_in = entry_t.pop(s)
                px_in = entry_px.pop(s)
                px_out = float(open_p[t, s])
                if px_in > 0.0 and px_out > 0.0 and np.isfinite(px_out):
                    r = px_out / px_in - 1.0
                    t_sig = max(0, t_in - 1)
                    buckets["all_closed_trades"].append(r)
                    hit_any = False
                    for k in ("blowoff_upper_shadow", "chase_surge_5d", "falling_knife", "high_vol_top20"):
                        if bool(micro_flags[k][t_sig, s]):
                            buckets[k].append(r)
                            hit_any = True
                    if bool(dis_high[t_sig, s]):
                        buckets["high_seed_disagree"].append(r)
                        hit_any = True
                    if not hit_any:
                        buckets["clean_no_warning"].append(r)

        for s in np.flatnonzero(u_t > 1e-8):
            si = int(s)
            if si not in entry_t:
                px = float(open_p[t, si])
                if px > 0.0 and np.isfinite(px):
                    entry_t[si] = t
                    entry_px[si] = px

    total_n = max(len(buckets["all_closed_trades"]), 1)
    rows: list[dict[str, Any]] = []
    for nm, vals in buckets.items():
        arr = np.asarray(vals, dtype=np.float64)
        n = len(arr)
        if n == 0:
            rows.append({"entry_bucket": nm, "n_trades": 0, "share_pct": 0.0})
            continue
        rows.append(
            {
                "entry_bucket": nm,
                "n_trades": n,
                "share_pct": round(float(n / total_n * 100.0), 1),
                "win_rate_pct": round(float(np.mean(arr > 0.0) * 100.0), 1),
                "mean_ret_pct": round(float(np.mean(arr) * 100.0), 2),
                "big_loss_neg8pct_rate": round(float(np.mean(arr <= -0.08) * 100.0), 1),
                "big_win_20pct_rate": round(float(np.mean(arr >= 0.20) * 100.0), 1),
            }
        )
    return rows


def audit_feature_signal_to_noise(
    X_packed: PackedFeatureMatrix,
    feature_names: list[str],
    ind_tgt20: np.ndarray,
    smallcap_pool: np.ndarray,
    eval_mask: np.ndarray,
    is_slice: np.ndarray,
    oos_slice: np.ndarray,
) -> list[dict[str, Any]]:
    """Audit IS vs OOS cross-sectional Rank IC / IR for every feature and return Top-12 & Bottom-12."""
    n_t, n_s, n_f = X_packed.shape
    eval_idx = np.flatnonzero(eval_mask)
    if len(eval_idx) == 0:
        return []

    r_tgt = fast_cs_rank(ind_tgt20, mask=smallcap_pool, pct=True)
    ic_all = np.full((len(eval_idx), n_f), np.nan, dtype=np.float64)
    # Sample every 5 trading days for fast, unbiased feature SNR estimation
    for pos in range(0, len(eval_idx), 5):
        t = int(eval_idx[pos])
        a, b = int(X_packed.offsets[t]), int(X_packed.offsets[t + 1])
        if b - a < 30:
            continue
        cols = X_packed.col_s[a:b]
        yt = r_tgt[t, cols]
        ok_y = smallcap_pool[t, cols] & np.isfinite(yt)
        if int(np.sum(ok_y)) < 30:
            continue
        xv = X_packed.values[a:b][ok_y].astype(np.float64)
        yv = yt[ok_y]
        ym = yv - float(np.mean(yv))
        yn = float(np.sqrt(np.sum(ym * ym)))
        if yn <= 1e-10:
            continue
        fin = np.isfinite(xv)
        cnt = np.sum(fin, axis=0)
        ok_f = cnt >= 25
        if not np.any(ok_f):
            continue
        xs = xv[:, ok_f]
        fs = fin[:, ok_f]
        cs = cnt[ok_f].astype(np.float64)
        mu = np.sum(np.where(fs, xs, 0.0), axis=0) / cs
        xc = np.where(fs, xs - mu[None, :], 0.0)
        xn = np.sqrt(np.sum(xc * xc, axis=0))
        ic_all[pos, ok_f] = np.where(xn > 1e-10, (ym @ xc) / (yn * np.where(xn > 1e-10, xn, 1.0)), np.nan)

    all_rows: list[dict[str, Any]] = []
    for f_idx, fname in enumerate(feature_names[:n_f]):
        v_is = ic_all[is_slice, f_idx]
        v_is = v_is[np.isfinite(v_is)]
        v_oos = ic_all[oos_slice, f_idx]
        v_oos = v_oos[np.isfinite(v_oos)]
        is_ic = float(np.mean(v_is) * 100.0) if len(v_is) >= 3 else np.nan
        is_ir = float(np.mean(v_is) / max(float(np.std(v_is, ddof=1)), 1e-6)) if len(v_is) >= 3 else np.nan
        oos_ic = float(np.mean(v_oos) * 100.0) if len(v_oos) >= 3 else np.nan
        oos_ir = float(np.mean(v_oos) / max(float(np.std(v_oos, ddof=1)), 1e-6)) if len(v_oos) >= 3 else np.nan
        all_rows.append(
            {
                "feature": fname,
                "is_ic20_pct": round(is_ic, 2) if np.isfinite(is_ic) else None,
                "is_ir20": round(is_ir, 2) if np.isfinite(is_ir) else None,
                "oos_ic20_pct": round(oos_ic, 2) if np.isfinite(oos_ic) else None,
                "oos_ir20": round(oos_ir, 2) if np.isfinite(oos_ir) else None,
                "_abs_is_ir": abs(is_ir) if np.isfinite(is_ir) else 0.0,
            }
        )

    all_rows.sort(key=lambda r: r["_abs_is_ir"], reverse=True)
    top12 = [{**{k: v for k, v in r.items() if k != "_abs_is_ir"}, "tier": "top_12_is_snr"} for r in all_rows[:12]]
    bot12 = [{**{k: v for k, v in r.items() if k != "_abs_is_ir"}, "tier": "bottom_12_is_noise"} for r in all_rows[-12:]]
    return top12 + bot12


DENOISING_ABLATION_SPECS: tuple[DenoisingVariantSpec, ...] = (
    DenoisingVariantSpec(
        name="prod_cov_champion",
        stage="0_champion_base",
        description="Production champion: 4-seed right-tail ExtraTrees + LW shrunk damped-vol cov + L1 QP.",
        score_key="prod_4seed_et",
        cov_method="lw_const_corr",
    ),
    DenoisingVariantSpec(
        name="denoise_rmt_mp_clip",
        stage="1_cov_rmt",
        description="Replace LW linear shrinkage with zero-hyperparameter Marchenko-Pastur RMT eigenvalue cleaning.",
        score_key="prod_4seed_et",
        cov_method="rmt_mp_clip",
    ),
    DenoisingVariantSpec(
        name="denoise_rmt_plus_shrink10",
        stage="1_cov_rmt",
        description="Marchenko-Pastur RMT eigenvalue cleaning + light 10% constant-correlation guard.",
        score_key="prod_4seed_et",
        cov_method="rmt_mp_plus_shrink10",
    ),
    DenoisingVariantSpec(
        name="denoise_label_smooth3d",
        stage="2_target_denoise",
        description="Train 4-seed right-tail ET on 3-day averaged exit open target (strict embargo=h+3).",
        score_key="et_smooth3d",
        cov_method="lw_const_corr",
    ),
    DenoisingVariantSpec(
        name="denoise_label_smooth3d_calm_w",
        stage="2_target_denoise",
        description="3-day averaged exit target + panic cross-section training down-weighting.",
        score_key="et_smooth3d_calm",
        cov_method="lw_const_corr",
    ),
    DenoisingVariantSpec(
        name="denoise_label_huber12",
        stage="2_target_denoise",
        description="Replace L2 regression head with wide-tail Huber loss (alpha=0.12) against extreme outlier gradients.",
        score_key="et_huber12",
        cov_method="lw_const_corr",
    ),
    DenoisingVariantSpec(
        name="denoise_feat_causal_top60",
        stage="3_feature_denoise",
        description="Strictly causal rolling IC-IR feature pruning keeping Top-60 of 85 features per refit.",
        score_key="et_causal_top60",
        cov_method="lw_const_corr",
    ),
    DenoisingVariantSpec(
        name="denoise_feat_causal_top45",
        stage="3_feature_denoise",
        description="Stricter strictly causal feature pruning keeping Top-45 of 85 features per refit.",
        score_key="et_causal_top45",
        cov_method="lw_const_corr",
    ),
    DenoisingVariantSpec(
        name="denoise_hetero_et_lgbm",
        stage="4_hetero_denoise",
        description="Same-target heterogeneous blend: 65% 4-seed ExtraTrees + 35% 2-seed Regularized LGBM.",
        score_key="hetero_et_lgbm",
        cov_method="lw_const_corr",
    ),
    DenoisingVariantSpec(
        name="denoise_hetero_et_lgbm_ridge",
        stage="4_hetero_denoise",
        description="Same-target 3-family blend: 60% ExtraTrees + 25% LGBM + 15% Weighted Ridge.",
        score_key="hetero_et_lgbm_ridge",
        cov_method="lw_const_corr",
    ),
    DenoisingVariantSpec(
        name="denoise_micro_blowoff_guard",
        stage="5_micro_guard",
        description="Production champion + causal blowoff-volume upper-shadow entry exclusion.",
        score_key="prod_4seed_et",
        cov_method="lw_const_corr",
        use_blowoff_guard=True,
    ),
    DenoisingVariantSpec(
        name="denoise_full_stack_clean",
        stage="6_full_stack",
        description="Full zero-lag denoising stack: 3d-smooth ET + LGBM + Ridge blend + RMT MP covariance.",
        score_key="full_stack_blend",
        cov_method="rmt_mp_plus_shrink10",
    ),
)


def _select_is_champion(rows: list[dict[str, Any]], *, exclude_names: set[str] | None = None) -> str:
    """Select best denoised variant strictly by in-sample risk-adjusted composite (zero OOS peeking)."""
    excl = exclude_names or set()
    cands = [r for r in rows if r["variant"] not in excl]
    if not cands:
        return rows[0]["variant"]

    def _is_obj(r: dict[str, Any]) -> float:
        is_sh = float(r.get("is_sharpe") or 0.0)
        is_eq_sh = float(r.get("is_eq_sharpe") or 0.0)
        is_cal = float(r.get("is_calmar") or 0.0)
        return 0.45 * is_sh + 0.40 * is_eq_sh + 0.15 * min(is_cal, 4.0)

    return max(cands, key=_is_obj)["variant"]


def run_denoising_research_lab(
    cfg: SmallCapMLConfig,
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute Round-10 Zero-Lag Structural Denoising & Losing-Trade Forensics Lab (Read-Only)."""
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
    aux_seeds = 2 if is_full_history else int(cfg.n_seeds)

    if verbose:
        print(
            f"[DenoisingLab] Starting Round-10 Zero-Lag Structural Denoising & Forensics Lab "
            f"({all_dates[0].date()}..{all_dates[-1].date()}, rt_seeds={rt_seeds}, aux_seeds={aux_seeds})...",
            flush=True,
        )

    # 1. Causal universe & packed features
    with np.load(cfg.hetero_path, allow_pickle=True) as zh1, np.load(
        cfg.hetero_extra_path, allow_pickle=True
    ) as zh2:
        univ: CausalUniverseMasks = build_causal_liquid_universe(panel_data, zh1, zh2, all_dates, cfg)
        X_features = build_packed_smallcap_features(
            panel_data, zh1, zh2, univ.base_liquid, univ.smallcap_pool, univ.pv_mv, feature_set=cfg.feature_set
        )

    open_p = panel_data["open"].astype(np.float64)
    high_p = panel_data["high"].astype(np.float64)
    low_p = panel_data["low"].astype(np.float64)
    close_p = panel_data["close"].astype(np.float64)
    ret = panel_data["returns"].astype(np.float64)
    turn = panel_data["turnover_rate"].astype(np.float64)
    traded = panel_data["traded"].astype(bool)

    hold_mask = univ.base_liquid & (univ.mv_rank <= cfg.hold_mv_pct) & (~univ.yjyg_landmine)
    micro_flags = compute_microstructure_flags(high_p, low_p, close_p, turn, univ.vol_20, traded, univ.smallcap_pool)

    # 2. Targets: standard open-to-open vs 3-day averaged exit open
    raw_std = {h: build_open_to_open_target(open_p, traded, univ.limit_up_open, h) for h in cfg.horizons}
    ind_std = {
        h: build_industry_residual_target(raw_std[h], univ.smallcap_pool, ind_codes, n_ind) for h in cfg.horizons
    }
    raw_sm3 = {h: build_smoothed_exit_open_target(open_p, traded, univ.limit_up_open, h) for h in cfg.horizons}
    ind_sm3 = {
        h: build_industry_residual_target(raw_sm3[h], univ.smallcap_pool, ind_codes, n_ind) for h in cfg.horizons
    }
    tgt_eval_o10 = raw_std[10] if 10 in raw_std else build_open_to_open_target(open_p, traded, univ.limit_up_open, 10)
    ind_eval_20 = ind_std[20] if 20 in ind_std else ind_std[cfg.horizons[0]]
    del raw_std, raw_sm3

    # 85-feature IS vs OOS Signal-to-Noise audit (strictly read-only diagnostics)
    feat_names = EXTENDED_SMALLCAP_FEATURE_NAMES if cfg.feature_set == "extended" else SMALLCAP_FEATURE_NAMES
    feature_snr_rows = audit_feature_signal_to_noise(
        X_features, feat_names, ind_eval_20, univ.smallcap_pool, eval_mask, is_slice, oos_slice
    )

    # Panic-day quality weight (strictly causal: uses day-td limit-down ratio)
    tot_b = np.maximum(np.sum(univ.base_liquid, axis=1), 1)
    ld_ratio = np.sum(univ.base_liquid & univ.limit_down, axis=1).astype(np.float64) / tot_b
    calm_day_w = np.where(ld_ratio > 0.04, 0.25, np.where(ld_ratio > 0.02, 0.55, 1.0))

    min_tr_end = 160 if is_full_history else 100
    min_obs = 60 if is_full_history else 20
    min_grps = 12 if is_full_history else 5
    cfg_rt = replace(cfg, n_seeds=rt_seeds)

    # 3. Strictly serial walk-forward training of denoising model variants
    if verbose:
        print("  [1/7] Training production 4-seed right-tail ExtraTrees...", flush=True)
    sc_prod, disagree_prod = run_walkforward_denoised_tree_model(
        X_features,
        univ.smallcap_pool,
        univ.smallcap_pool,
        ind_std,
        all_dates,
        cfg_rt,
        extra_trees=True,
        reg_objective="regression",
        embargo_extra=2,
        n_seeds=rt_seeds,
        predict_start_idx=predict_start_idx,
        min_train_end=min_tr_end,
        min_daily_obs=min_obs,
        min_groups=min_grps,
        seed_offset=907,
        track_disagreement=True,
        tag="prod_4seed_et",
        verbose=verbose,
    )

    if verbose:
        print("  [2/7] Training 4-seed ExtraTrees on 3-day averaged exit target...", flush=True)
    sc_sm3, _ = run_walkforward_denoised_tree_model(
        X_features,
        univ.smallcap_pool,
        univ.smallcap_pool,
        ind_sm3,
        all_dates,
        cfg_rt,
        extra_trees=True,
        reg_objective="regression",
        embargo_extra=3,
        n_seeds=rt_seeds,
        predict_start_idx=predict_start_idx,
        min_train_end=min_tr_end,
        min_daily_obs=min_obs,
        min_groups=min_grps,
        seed_offset=907,
        tag="et_smooth3d",
        verbose=verbose,
    )

    if verbose:
        print("  [3/7] Training 4-seed ExtraTrees on 3-day exit target + panic down-weighting...", flush=True)
    sc_sm3_calm, _ = run_walkforward_denoised_tree_model(
        X_features,
        univ.smallcap_pool,
        univ.smallcap_pool,
        ind_sm3,
        all_dates,
        cfg_rt,
        extra_trees=True,
        reg_objective="regression",
        embargo_extra=3,
        day_quality_weight=calm_day_w,
        n_seeds=rt_seeds,
        predict_start_idx=predict_start_idx,
        min_train_end=min_tr_end,
        min_daily_obs=min_obs,
        min_groups=min_grps,
        seed_offset=907,
        tag="et_smooth3d_calm",
        verbose=verbose,
    )

    if verbose:
        print("  [4/7] Training 4-seed ExtraTrees with wide-tail Huber(0.12) regression...", flush=True)
    sc_huber, _ = run_walkforward_denoised_tree_model(
        X_features,
        univ.smallcap_pool,
        univ.smallcap_pool,
        ind_std,
        all_dates,
        cfg_rt,
        extra_trees=True,
        reg_objective="huber",
        huber_alpha=0.12,
        embargo_extra=2,
        n_seeds=rt_seeds,
        predict_start_idx=predict_start_idx,
        min_train_end=min_tr_end,
        min_daily_obs=min_obs,
        min_groups=min_grps,
        seed_offset=907,
        tag="et_huber12",
        verbose=verbose,
    )

    if verbose:
        print("  [5/7] Training causal feature-pruned ExtraTrees (Top-60 & Top-45)...", flush=True)
    sc_top60, _ = run_walkforward_denoised_tree_model(
        X_features,
        univ.smallcap_pool,
        univ.smallcap_pool,
        ind_std,
        all_dates,
        cfg_rt,
        extra_trees=True,
        reg_objective="regression",
        embargo_extra=2,
        causal_top_k_features=min(60, X_features.shape[2]),
        n_seeds=rt_seeds,
        predict_start_idx=predict_start_idx,
        min_train_end=min_tr_end,
        min_daily_obs=min_obs,
        min_groups=min_grps,
        seed_offset=907,
        tag="et_causal_top60",
        verbose=verbose,
    )
    sc_top45, _ = run_walkforward_denoised_tree_model(
        X_features,
        univ.smallcap_pool,
        univ.smallcap_pool,
        ind_std,
        all_dates,
        cfg_rt,
        extra_trees=True,
        reg_objective="regression",
        embargo_extra=2,
        causal_top_k_features=min(45, X_features.shape[2]),
        n_seeds=rt_seeds,
        predict_start_idx=predict_start_idx,
        min_train_end=min_tr_end,
        min_daily_obs=min_obs,
        min_groups=min_grps,
        seed_offset=907,
        tag="et_causal_top45",
        verbose=verbose,
    )

    if verbose:
        print("  [6/7] Training same-target regularized LGBM (2 seeds)...", flush=True)
    sc_lgbm, _ = run_walkforward_denoised_tree_model(
        X_features,
        univ.smallcap_pool,
        univ.smallcap_pool,
        ind_std,
        all_dates,
        cfg_rt,
        extra_trees=False,
        reg_objective="regression",
        embargo_extra=2,
        n_seeds=aux_seeds,
        predict_start_idx=predict_start_idx,
        min_train_end=min_tr_end,
        min_daily_obs=min_obs,
        min_groups=min_grps,
        seed_offset=1301,
        tag="same_target_lgbm",
        verbose=verbose,
    )

    if verbose:
        print("  [7/7] Training same-target weighted Ridge linear model...", flush=True)
    sc_ridge = run_walkforward_same_target_ridge(
        X_features,
        univ.smallcap_pool,
        univ.smallcap_pool,
        ind_std,
        all_dates,
        cfg_rt,
        ridge_alpha=5000.0,
        embargo_extra=2,
        predict_start_idx=predict_start_idx,
        min_train_end=min_tr_end,
        min_daily_obs=min_obs,
        min_groups=min_grps,
        verbose=verbose,
    )
    del X_features, ind_std, ind_sm3
    gc.collect()

    # Construct blended Probit scores
    sc_hetero_2 = 0.65 * sc_prod + 0.35 * sc_lgbm
    sc_hetero_3 = 0.60 * sc_prod + 0.25 * sc_lgbm + 0.15 * sc_ridge
    sc_full_stack = 0.60 * sc_sm3 + 0.25 * sc_lgbm + 0.15 * sc_ridge

    raw_score_map = {
        "prod_4seed_et": sc_prod,
        "et_smooth3d": sc_sm3,
        "et_smooth3d_calm": sc_sm3_calm,
        "et_huber12": sc_huber,
        "et_causal_top60": sc_top60,
        "et_causal_top45": sc_top45,
        "hetero_et_lgbm": sc_hetero_2,
        "hetero_et_lgbm_ridge": sc_hetero_3,
        "full_stack_blend": sc_full_stack,
    }
    smooth_score_map = {
        k: (rolling_mean(v, cfg.score_smooth_days, min_p=1) if cfg.score_smooth_days > 1 else v)
        for k, v in raw_score_map.items()
    }

    # Compute O10 Rank IC / IR per model score
    r_o10 = fast_cs_rank(tgt_eval_o10, mask=univ.smallcap_pool, pct=True)[eval_mask]
    ic_summary: dict[str, dict[str, float | None]] = {}
    for k, sc in raw_score_map.items():
        fr = fast_cs_rank(sc, mask=univ.smallcap_pool, pct=True)[eval_mask]
        v = fast_rowwise_corr(fr, r_o10)
        vis = v[is_slice]
        vis = vis[np.isfinite(vis)]
        voos = v[oos_slice]
        voos = voos[np.isfinite(voos)]
        ic_summary[k] = {
            "is_ic10_pct": round(float(np.mean(vis) * 100.0), 2) if len(vis) >= 5 else None,
            "oos_ic10_pct": round(float(np.mean(voos) * 100.0), 2) if len(voos) >= 5 else None,
            "oos_ir10": round(float(np.mean(voos) / max(float(np.std(voos, ddof=1)), 1e-6)), 2) if len(voos) >= 5 else None,
        }

    # 4. Macro regime budget & shield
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

    shields_dict, _ = build_shield_stress_series(all_dates, cfg)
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

    def _simulate_variant(
        name: str,
        w_full: np.ndarray,
        score_key: str,
        *,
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

        sh_r = prod_sh_5 if slippage_bps <= 12.0 else prod_sh_20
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
            **ic_summary[score_key],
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
            "units": eq_res.units,
            "tot_r": tot_r,
            "eq_r": cash_r,
            "yearly_shield": {int(k): float(v) for k, v in compute_yearly_returns(tot_s).items()},
            "yearly_cash": {int(k): float(v) for k, v in compute_yearly_returns(eq_s).items()},
        }

    # 5. Run controlled 12-stage denoising ablation ladder
    ablation_rows: list[dict[str, Any]] = []
    structure_rows: list[dict[str, Any]] = []
    trade_rows: list[dict[str, Any]] = []
    variant_evals: dict[str, dict[str, Any]] = {}
    variant_weights: dict[str, np.ndarray] = {}
    spec_map = {s.name: s for s in DENOISING_ABLATION_SPECS}

    for spec in DENOISING_ABLATION_SPECS:
        t_v = time.time()
        entry_m = (
            univ.tradable_universe & (~micro_flags["blowoff_upper_shadow"])
            if spec.use_blowoff_guard
            else univ.tradable_universe
        )
        w_v = build_rmt_or_shrunk_covariance_l1_weights(
            smooth_score_map[spec.score_key],
            ret,
            traded,
            entry_m,
            hold_mask,
            sw_l1,
            risk_budget=regime_budget,
            cov_method=spec.cov_method,
            disagree_mat=disagree_prod if spec.use_disagree_shrink else None,
            max_stock_weight=cfg.max_stock_weight,
            max_ind_weight=cfg.max_ind_weight,
            risk_aversion=cfg.cov_risk_aversion,
            turnover_penalty=cfg.cov_turnover_penalty,
            vol_damping_beta=cfg.cov_vol_damping_beta,
            cov_window=cfg.cov_window,
            cov_shrinkage=cfg.cov_shrinkage,
            candidate_pool_k=cfg.cov_candidate_pool_k,
        )
        ev = _simulate_variant(spec.name, w_v, spec.score_key, slippage_bps=8.0, compute_structure=True)
        row = {"stage": spec.stage, **ev["summary"]}
        ablation_rows.append(row)
        structure_rows.append(ev["structure"])
        trade_rows.append(ev["trade_profile"])
        variant_evals[spec.name] = ev
        variant_weights[spec.name] = w_v
        if verbose:
            print(
                f"  [Denoise] {spec.name:32s} | Full={row['full_cagr_pct']}% Sh={row['full_sharpe']} "
                f"| OOS={row['oos_cagr_pct']}% Sh={row['oos_sharpe']} MDD={row['oos_mdd_pct']}% "
                f"| EqOOS Sh={row['oos_eq_sharpe']} | TO={row['ann_turnover']} ({time.time() - t_v:.1f}s)",
                flush=True,
            )

    # 6. Losing-trade microstructure forensics on current production champion
    micro_eval = {k: v[eval_mask] for k, v in micro_flags.items()}
    dis_eval = disagree_prod[eval_mask] if disagree_prod is not None else None
    losing_forensics_rows = audit_losing_trades_forensics(
        variant_evals["prod_cov_champion"]["units"], panel_eval.open, micro_eval, dis_eval
    )

    # 7. Strict IS-Selected Champion Blind OOS 8bps / 20bps Stress Showdown
    is_champ_name = _select_is_champion(ablation_rows, exclude_names={"prod_cov_champion"})
    key_finalists = list(
        dict.fromkeys(
            [
                "prod_cov_champion",
                "denoise_rmt_mp_clip",
                "denoise_label_smooth3d",
                "denoise_hetero_et_lgbm_ridge",
                "denoise_full_stack_clean",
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
                else _simulate_variant(nm, variant_weights[nm], sp.score_key, slippage_bps=slip, compute_structure=False)
            )
            stress_rows.append(
                {
                    "variant": nm,
                    "is_selected": nm == is_champ_name,
                    "slippage_bps": int(slip),
                    **{k: v for k, v in ev_s["summary"].items() if k != "variant"},
                }
            )

    crisis_map = {nm: variant_evals[nm]["tot_r"] for nm in key_finalists}
    crisis_rows = compute_window_metrics(eval_dates, crisis_map, windows=CRISIS_WINDOWS)
    yearly_shield = [{"variant": nm, **variant_evals[nm]["yearly_shield"]} for nm in key_finalists]
    yearly_cash = [{"variant": nm, **variant_evals[nm]["yearly_cash"]} for nm in key_finalists]

    elapsed = round(time.time() - t0, 1)
    if verbose:
        print(
            f"[DenoisingLab] Round-10 completed in {elapsed:.1f}s. IS-selected champion: {is_champ_name}",
            flush=True,
        )

    return {
        "meta": {
            "round": 10,
            "is_selected_champion": is_champ_name,
            "n_variants": len(ablation_rows),
            "rt_seeds": rt_seeds,
            "aux_seeds": aux_seeds,
            "elapsed_sec": elapsed,
        },
        "ablation_ladder": ablation_rows,
        "losing_trade_forensics": losing_forensics_rows,
        "feature_snr_audit": feature_snr_rows,
        "portfolio_structure_audit": structure_rows,
        "trade_profit_profiles": trade_rows,
        "stress_showdown": stress_rows,
        "crisis_window_audit": crisis_rows,
        "yearly_returns_with_shield": yearly_shield,
        "yearly_returns_zero_cash": yearly_cash,
    }
