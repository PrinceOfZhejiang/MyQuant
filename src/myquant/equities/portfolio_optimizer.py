"""Production causal covariance-aware L1-turnover convex portfolio optimizer for A-share equities.

Replaces rigid equal-weight Top-K selection with a deterministic, pure-NumPy/SciPy
3-way ADMM solver minimizing:
    0.5 * gamma * w' Sigma_t w - alpha_t' w + kappa * ||w - w_{t-1}||_1
subject to:
    0 <= w_i <= u_i(t),   sum_{i in g} w_i <= max_ind_weight,   sum_i w_i <= budget_t.

Key institutional properties:
- Volatility-damped shrunk covariance (`vol_beta=0.50`) retains 100% of pairwise
  correlation anti-crowding while preventing premature trimming of right-tail winners.
- L1 turnover penalty (`kappa=0.0105`) induces an exact KKT no-trade deadband around
  current holdings, cutting churn below equal-weight Top-K while letting runners compound.
- Entry-vs-hold upper-bound decoupling (`u_i = max_stock_weight` for entry-eligible names,
  `u_i = prev_w_i` for hold-only limit-up / MV-graduated holdings up to `hold_mv_pct=0.60`).
- Shared single-step core (`solve_single_step_covariance_l1`) guarantees bit-for-bit parity
  between full-history backtests and live daily signal generation seeded from real holdings.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve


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
    """Exact Euclidean projection onto {0 <= w <= u, sum_{g} w <= ind_cap, sum(w) <= budget_cap}.

    Exploits disjointness of Shenwan L1 industry groups via the exact identity that
    the projected sum of group g at global multiplier `lam` equals
    `min(ind_cap, sum(clip(v_g - lam, 0, u_g)))`.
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
    """Estimate causal EWMA Ledoit-Wolf constant-correlation shrunk covariance.

    Args:
        ret_window: `(L, m)` matrix of historical daily returns strictly up to signal day `t`.
        half_life: Exponential decay half-life in trading days.
        shrinkage: Convex weight on the constant-correlation shrinkage target.
        vol_beta: Volatility damping exponent in `[0, 1]` (`0.50` = geometric-mean damping).
        horizon_scale: Holding-horizon variance scaling factor (default 20 trading days).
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


def solve_single_step_covariance_l1(
    score_row: np.ndarray,
    ret_window_all: np.ndarray,
    entry_row: np.ndarray,
    hold_row: np.ndarray,
    ind_codes_all: np.ndarray,
    prev_w: np.ndarray,
    *,
    budget_cap: float = 1.0,
    max_stock_weight: float = 0.08,
    max_ind_weight: float = 0.25,
    risk_aversion: float = 1.60,
    turnover_penalty: float = 0.0105,
    vol_damping_beta: float = 0.50,
    cov_shrinkage: float = 0.35,
    candidate_pool_k: int = 65,
    alpha_scale: float = 0.025,
) -> np.ndarray:
    """Solve one trading day's asset-specific target weights from previous weights `prev_w`."""
    n_s = len(score_row)
    budget_t = float(np.clip(budget_cap, 0.0, 1.0))
    if budget_t <= 1e-4 or n_s == 0:
        return np.zeros(n_s, dtype=np.float64)

    sc = np.asarray(score_row, dtype=np.float64)
    valid_entry = np.asarray(entry_row, dtype=bool) & np.isfinite(sc)
    hold_ok = np.asarray(hold_row, dtype=bool)
    wp_all = np.where(np.isfinite(prev_w) & (prev_w > 0.0), prev_w, 0.0).astype(np.float64)

    held_idx = np.flatnonzero(wp_all > 1e-4)
    valid_held = held_idx[hold_ok[held_idx]] if len(held_idx) > 0 else np.zeros(0, dtype=np.int64)
    entry_cands = np.flatnonzero(valid_entry)
    if len(entry_cands) < 5 and len(valid_held) == 0:
        return np.zeros(n_s, dtype=np.float64)

    if len(entry_cands) > candidate_pool_k:
        order_e = entry_cands[np.argsort(-sc[entry_cands])[:candidate_pool_k]]
    else:
        order_e = entry_cands

    cands = np.unique(np.concatenate([order_e, valid_held])) if len(valid_held) > 0 else order_e
    if len(cands) == 0:
        return np.zeros(n_s, dtype=np.float64)

    sc_c = sc[cands]
    finite_sc = np.isfinite(sc_c)
    if not np.any(finite_sc):
        return np.zeros(n_s, dtype=np.float64)

    sc_c = np.where(finite_sc, sc_c, -0.5)
    wp_c = wp_all[cands]
    alpha_c = float(alpha_scale) * sc_c
    is_entry_c = valid_entry[cands]
    upper_c = np.where(is_entry_c, float(max_stock_weight), wp_c)

    r_win = ret_window_all[:, cands]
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
        risk_aversion=risk_aversion,
        turnover_penalty=turnover_penalty,
        ind_cap=max_ind_weight,
        budget_cap=budget_t,
    )

    new_w = np.zeros(n_s, dtype=np.float64)
    new_w[cands] = w_sub
    return new_w


def build_covariance_l1_weights(
    score: np.ndarray,
    ret: np.ndarray,
    traded: np.ndarray,
    entry_mask: np.ndarray,
    hold_mask: np.ndarray,
    sw_l1: np.ndarray,
    *,
    risk_budget: np.ndarray | None = None,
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
    """Build strictly causal daily asset-specific target weights via covariance-aware L1 convex QP."""
    n_t, n_s = score.shape
    w_out = np.zeros((n_t, n_s), dtype=np.float64)
    groups = np.where(sw_l1 == "", "_OTHER", sw_l1)
    _, ind_codes_all = np.unique(groups, return_inverse=True)

    ret_clean = np.where(traded & np.isfinite(ret), ret, np.nan)
    budgets = np.ones(n_t, dtype=np.float64) if risk_budget is None else np.asarray(risk_budget, dtype=np.float64)
    prev_w = np.zeros(n_s, dtype=np.float64)

    for t in range(n_t):
        w_start = max(0, t - cov_window + 1)
        new_w = solve_single_step_covariance_l1(
            score[t],
            ret_clean[w_start : t + 1],
            entry_mask[t],
            hold_mask[t],
            ind_codes_all,
            prev_w,
            budget_cap=float(budgets[t]),
            max_stock_weight=max_stock_weight,
            max_ind_weight=max_ind_weight,
            risk_aversion=risk_aversion,
            turnover_penalty=turnover_penalty,
            vol_damping_beta=vol_damping_beta,
            cov_shrinkage=cov_shrinkage,
            candidate_pool_k=candidate_pool_k,
            alpha_scale=alpha_scale,
        )
        prev_w = new_w
        w_out[t] = new_w

    return w_out


def solve_covariance_l1_from_real_holdings(
    score_row: np.ndarray,
    ret_tail: np.ndarray,
    traded_tail: np.ndarray,
    entry_row: np.ndarray,
    hold_row: np.ndarray,
    symbols: list[str],
    sw_l1: np.ndarray,
    current_weights: dict[str, float],
    *,
    budget_cap: float = 1.0,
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
    """Single-step live covariance-aware L1 convex QP seeded directly from real account weights.

    Eliminates simulation-vs-live drift by centering the L1 no-trade deadband on the exact
    previous-day portfolio weights reported in `current_account_state.csv`.
    """
    n_s = len(symbols)
    groups = np.where(sw_l1 == "", "_OTHER", sw_l1)
    _, ind_codes_all = np.unique(groups, return_inverse=True)

    sym_to_idx = {s: i for i, s in enumerate(symbols)}
    prev_w = np.zeros(n_s, dtype=np.float64)
    for sym, w_val in current_weights.items():
        idx = sym_to_idx.get(str(sym).strip())
        if idx is not None and np.isfinite(w_val) and float(w_val) > 0.0:
            prev_w[idx] = float(w_val)

    r_clean = np.where(np.asarray(traded_tail, dtype=bool) & np.isfinite(ret_tail), ret_tail, np.nan)
    r_win = r_clean[-cov_window:] if r_clean.shape[0] > cov_window else r_clean

    return solve_single_step_covariance_l1(
        score_row,
        r_win,
        entry_row,
        hold_row,
        ind_codes_all,
        prev_w,
        budget_cap=budget_cap,
        max_stock_weight=max_stock_weight,
        max_ind_weight=max_ind_weight,
        risk_aversion=risk_aversion,
        turnover_penalty=turnover_penalty,
        vol_damping_beta=vol_damping_beta,
        cov_shrinkage=cov_shrinkage,
        candidate_pool_k=candidate_pool_k,
        alpha_scale=alpha_scale,
    )
