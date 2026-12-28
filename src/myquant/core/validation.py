"""Institutional statistical validation, multiple-testing corrections, and factor attribution.

Implements research-grade anti-overfitting diagnostics grounded in:
  - Bailey & Lopez de Prado (2012, 2014): Probabilistic & Deflated Sharpe Ratio (PSR / DSR), MinTRL.
  - Bailey, Borwein, Lopez de Prado & Zhu (2014): Minimum Backtest Length (MinBTL).
  - Harvey & Liu (2015, 2016): Multiple-testing Haircut Sharpe Ratio (Bonferroni / Holm / BHY).
  - Newey & West (1987): Heteroskedasticity- and autocorrelation-consistent (HAC) inference.
  - Politis & Romano (1994): Stationary block bootstrap confidence intervals.
  - Henriksson & Merton (1981) + block permutation tests for market-timing significance.
  - Page (1954): One-sided downside CUSUM monitor for live alpha-decay detection.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kurtosis as scipy_kurtosis
from scipy.stats import norm
from scipy.stats import skew as scipy_skew

EULER_MASCHERONI = 0.5772156649015329


def _clean_1d(arr: np.ndarray | pd.Series) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64).ravel()
    return x[np.isfinite(x)]


def _annualized_sharpe(r: np.ndarray, ann_days: int) -> float:
    if len(r) < 2:
        return 0.0
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-12:
        return 0.0
    return float(np.mean(r) / sd * math.sqrt(float(ann_days)))


def _max_drawdown_from_returns(r: np.ndarray) -> float:
    if len(r) == 0:
        return 0.0
    nav = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    return float(np.min(nav / np.maximum(peak, 1e-12) - 1.0))


def _cagr_from_returns(r: np.ndarray, ann_days: int) -> float:
    if len(r) < 2:
        return 0.0
    nav_end = float(np.prod(1.0 + r))
    if nav_end <= 0.0:
        return -1.0
    yrs = len(r) / float(ann_days)
    return float(nav_end ** (1.0 / yrs) - 1.0)


def newey_west_mean_tstat(
    series: np.ndarray | pd.Series,
    *,
    max_lags: int | None = None,
) -> dict[str, float]:
    """Compute Newey-West HAC standard error and two-sided t-stat for a time-series mean."""
    x = _clean_1d(series)
    n = len(x)
    if n < 5:
        return {
            "n_obs": float(n),
            "mean": float(np.mean(x)) if n > 0 else 0.0,
            "se_nw": float("nan"),
            "tstat_nw": 0.0,
            "pvalue_nw": 1.0,
            "lags": 0.0,
        }

    mu = float(np.mean(x))
    xc = x - mu
    lags = int(math.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0)))) if max_lags is None else max(0, int(max_lags))
    lags = min(lags, n - 2)

    gamma0 = float(np.dot(xc, xc) / n)
    long_run_var = gamma0
    for lag in range(1, lags + 1):
        w = 1.0 - float(lag) / float(lags + 1)
        gamma_l = float(np.dot(xc[lag:], xc[:-lag]) / n)
        long_run_var += 2.0 * w * gamma_l

    long_run_var = max(long_run_var, 1e-18)
    se = math.sqrt(long_run_var / float(n))
    tstat = mu / se if se > 1e-15 else 0.0
    pval = float(2.0 * (1.0 - norm.cdf(abs(tstat))))
    return {
        "n_obs": float(n),
        "mean": mu,
        "se_nw": se,
        "tstat_nw": tstat,
        "pvalue_nw": pval,
        "lags": float(lags),
    }


def effective_trial_count(return_matrix: np.ndarray | pd.DataFrame) -> float:
    """Estimate effective number of independent trials via correlation eigenvalue participation ratio."""
    mat = np.asarray(return_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] <= 1:
        return float(max(mat.shape[1], 1)) if mat.ndim == 2 else 1.0
    valid_rows = np.all(np.isfinite(mat), axis=1)
    clean = mat[valid_rows]
    if clean.shape[0] < 5:
        return float(mat.shape[1])
    sd = np.std(clean, axis=0, ddof=1)
    active = sd > 1e-12
    if int(np.sum(active)) <= 1:
        return 1.0
    corr = np.corrcoef(clean[:, active], rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    eigvals = np.linalg.eigvalsh(corr)
    eigvals = np.maximum(eigvals, 0.0)
    denom = float(np.sum(eigvals * eigvals))
    if denom <= 1e-12:
        return 1.0
    return float((float(np.sum(eigvals)) ** 2) / denom)


def expected_max_sharpe(
    n_trials: float,
    sr_std_across_trials: float,
) -> float:
    """Expected maximum Sharpe ratio from `n_trials` zero-skill independent trials (EVT approximation)."""
    n_eff = float(n_trials)
    if n_eff <= 1.0 or sr_std_across_trials <= 0.0:
        return 0.0
    z1 = float(norm.ppf(1.0 - 1.0 / n_eff))
    z2 = float(norm.ppf(1.0 - 1.0 / (n_eff * math.e)))
    return float(sr_std_across_trials * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2))


def probabilistic_sharpe_ratio(
    returns: np.ndarray | pd.Series,
    *,
    benchmark_sr: float = 0.0,
    trading_days_per_year: int = 242,
) -> dict[str, float]:
    """Compute Probabilistic Sharpe Ratio (PSR) and Minimum Track Record Length (MinTRL)."""
    r = _clean_1d(returns)
    n = len(r)
    if n < 10:
        return {
            "n_obs": float(n),
            "years": round(n / float(trading_days_per_year), 3),
            "sharpe_ann": 0.0,
            "benchmark_sr_ann": float(benchmark_sr),
            "skew": 0.0,
            "kurtosis": 3.0,
            "psr": 0.5,
            "psr_z": 0.0,
            "min_trl_years_95": float("inf"),
        }

    sqrt_ann = math.sqrt(float(trading_days_per_year))
    sr_period = float(np.mean(r) / max(float(np.std(r, ddof=1)), 1e-12))
    sr_ann = sr_period * sqrt_ann
    sr0_period = float(benchmark_sr) / sqrt_ann

    skew = float(scipy_skew(r, bias=False))
    kurt = float(scipy_kurtosis(r, fisher=False, bias=False))
    var_factor = max(1.0 - skew * sr_period + ((kurt - 1.0) / 4.0) * (sr_period**2), 1e-8)
    sr_se_period = math.sqrt(var_factor / float(n - 1))
    z = (sr_period - sr0_period) / max(sr_se_period, 1e-12)
    psr = float(norm.cdf(z))

    if sr_period > sr0_period:
        z95 = float(norm.ppf(0.95))
        min_trl_days = 1.0 + var_factor * ((z95 / (sr_period - sr0_period)) ** 2)
        min_trl_years = min_trl_days / float(trading_days_per_year)
    else:
        min_trl_years = float("inf")

    return {
        "n_obs": float(n),
        "years": round(n / float(trading_days_per_year), 3),
        "sharpe_ann": round(sr_ann, 4),
        "benchmark_sr_ann": round(float(benchmark_sr), 4),
        "skew": round(skew, 4),
        "kurtosis": round(kurt, 4),
        "psr": round(psr, 4),
        "psr_z": round(z, 4),
        "min_trl_years_95": round(min_trl_years, 2) if math.isfinite(min_trl_years) else float("inf"),
    }


def minimum_backtest_length(
    n_trials: float,
    *,
    target_sr: float = 1.0,
) -> dict[str, float]:
    """Compute Minimum Backtest Length (MinBTL, years) to avoid false Sharpe >= target_sr."""
    n_eff = max(float(n_trials), 1.0)
    sr_t = max(abs(float(target_sr)), 1e-6)
    if n_eff <= 1.0:
        return {"n_trials": n_eff, "target_sr": sr_t, "min_btl_exact_years": 0.0, "min_btl_bound_years": 0.0}
    z_max = expected_max_sharpe(n_eff, 1.0)
    exact_years = (z_max / sr_t) ** 2
    bound_years = (2.0 * math.log(n_eff)) / (sr_t**2)
    return {
        "n_trials": round(n_eff, 2),
        "target_sr": round(sr_t, 4),
        "min_btl_exact_years": round(exact_years, 2),
        "min_btl_bound_years": round(bound_years, 2),
    }


def deflated_sharpe_ratio(
    returns: np.ndarray | pd.Series,
    *,
    n_trials: float,
    sr_std_across_trials: float | None = None,
    trading_days_per_year: int = 242,
) -> dict[str, float]:
    """Compute Deflated Sharpe Ratio (DSR) correcting for multiple testing and non-normality.

    When `sr_std_across_trials` is None, uses the null-hypothesis annual Sharpe standard error
    `1 / sqrt(years)` (conservative baseline when individual discarded trial curves are unavailable).
    """
    r = _clean_1d(returns)
    n = len(r)
    years = max(n / float(trading_days_per_year), 1e-6)
    sr_std = (1.0 / math.sqrt(years)) if sr_std_across_trials is None else float(sr_std_across_trials)
    sr0_ann = expected_max_sharpe(n_trials, sr_std)
    psr_res = probabilistic_sharpe_ratio(r, benchmark_sr=sr0_ann, trading_days_per_year=trading_days_per_year)
    btl = minimum_backtest_length(n_trials, target_sr=max(abs(psr_res["sharpe_ann"]), 0.25))
    return {
        "n_trials": round(float(n_trials), 2),
        "years": psr_res["years"],
        "sharpe_ann": psr_res["sharpe_ann"],
        "expected_max_null_sr_ann": round(sr0_ann, 4),
        "skew": psr_res["skew"],
        "kurtosis": psr_res["kurtosis"],
        "dsr": psr_res["psr"],
        "dsr_z": psr_res["psr_z"],
        "min_btl_exact_years": btl["min_btl_exact_years"],
        "min_btl_bound_years": btl["min_btl_bound_years"],
    }


def haircut_sharpe_ratio(
    returns: np.ndarray | pd.Series,
    *,
    n_trials: float,
    use_newey_west: bool = True,
    trading_days_per_year: int = 242,
) -> dict[str, float]:
    """Compute Harvey & Liu (2015) multiple-testing Haircut Sharpe Ratio (Bonferroni & BHY)."""
    r = _clean_1d(returns)
    n = len(r)
    n_eff = max(int(round(float(n_trials))), 1)
    if n < 10:
        return {
            "n_trials": float(n_eff),
            "raw_sharpe": 0.0,
            "tstat": 0.0,
            "p_single": 1.0,
            "sr_bonferroni": 0.0,
            "haircut_bonferroni_pct": 100.0,
            "sr_bhy": 0.0,
            "haircut_bhy_pct": 100.0,
        }

    years = n / float(trading_days_per_year)
    raw_sr = _annualized_sharpe(r, trading_days_per_year)
    if use_newey_west:
        nw = newey_west_mean_tstat(r)
        tstat = float(nw["tstat_nw"])
    else:
        tstat = raw_sr * math.sqrt(years)

    if raw_sr <= 0.0 or tstat <= 0.0:
        return {
            "n_trials": float(n_eff),
            "raw_sharpe": round(raw_sr, 4),
            "tstat": round(tstat, 4),
            "p_single": round(float(2.0 * (1.0 - norm.cdf(abs(tstat)))), 6),
            "sr_bonferroni": 0.0,
            "haircut_bonferroni_pct": 100.0,
            "sr_bhy": 0.0,
            "haircut_bhy_pct": 100.0,
        }

    p_single = float(2.0 * (1.0 - norm.cdf(abs(tstat))))
    p_bonf = min(1.0, float(n_eff) * p_single)

    # Smooth FDR/BHY-style intermediate bound when discarded trial p-values are unobserved
    c_m = sum(1.0 / float(j) for j in range(1, n_eff + 1))
    p_bhy = min(1.0, max(p_single, min(p_bonf, math.sqrt(float(n_eff)) * c_m * p_single)))

    def _p_to_sr(p_val: float) -> float:
        if p_val >= 1.0:
            return 0.0
        z_adj = float(norm.ppf(1.0 - p_val / 2.0))
        return max(0.0, z_adj / math.sqrt(years))

    sr_bonf = _p_to_sr(p_bonf)
    sr_bhy = _p_to_sr(p_bhy)
    hc_bonf = (1.0 - sr_bonf / raw_sr) * 100.0 if raw_sr > 1e-8 else 100.0
    hc_bhy = (1.0 - sr_bhy / raw_sr) * 100.0 if raw_sr > 1e-8 else 100.0
    return {
        "n_trials": float(n_eff),
        "raw_sharpe": round(raw_sr, 4),
        "tstat": round(tstat, 4),
        "p_single": round(p_single, 6),
        "sr_bonferroni": round(sr_bonf, 4),
        "haircut_bonferroni_pct": round(float(np.clip(hc_bonf, 0.0, 100.0)), 2),
        "sr_bhy": round(sr_bhy, 4),
        "haircut_bhy_pct": round(float(np.clip(hc_bhy, 0.0, 100.0)), 2),
    }


def stationary_block_bootstrap_ci(
    returns: np.ndarray | pd.Series,
    *,
    n_boot: int = 800,
    avg_block_len: float = 21.0,
    seed: int = 42,
    trading_days_per_year: int = 242,
) -> dict[str, float]:
    """Politis-Romano (1994) stationary block bootstrap CIs for Sharpe, CAGR, and MaxDD."""
    r = _clean_1d(returns)
    n = len(r)
    if n < 20 or n_boot < 10:
        return {
            "n_boot": float(n_boot),
            "avg_block_len": float(avg_block_len),
            "sharpe_p05": 0.0,
            "sharpe_p50": 0.0,
            "sharpe_p95": 0.0,
            "prob_sharpe_le_0": 1.0,
            "cagr_p05_pct": 0.0,
            "cagr_p50_pct": 0.0,
            "cagr_p95_pct": 0.0,
            "mdd_p05_pct": 0.0,
            "mdd_p50_pct": 0.0,
        }

    rng = np.random.default_rng(int(seed))
    p_jump = 1.0 / max(float(avg_block_len), 1.0)
    sharpes = np.empty(n_boot, dtype=np.float64)
    cagrs = np.empty(n_boot, dtype=np.float64)
    mdds = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = np.empty(n, dtype=np.int64)
        idx[0] = int(rng.integers(0, n))
        jumps = rng.random(n - 1) < p_jump
        rand_starts = rng.integers(0, n, size=n - 1)
        cur = idx[0]
        for i in range(1, n):
            if jumps[i - 1]:
                cur = int(rand_starts[i - 1])
            else:
                cur = (cur + 1) % n
            idx[i] = cur
        rb = r[idx]
        sharpes[b] = _annualized_sharpe(rb, trading_days_per_year)
        cagrs[b] = _cagr_from_returns(rb, trading_days_per_year) * 100.0
        mdds[b] = _max_drawdown_from_returns(rb) * 100.0

    return {
        "n_boot": float(n_boot),
        "avg_block_len": float(avg_block_len),
        "sharpe_p05": round(float(np.quantile(sharpes, 0.05)), 3),
        "sharpe_p50": round(float(np.quantile(sharpes, 0.50)), 3),
        "sharpe_p95": round(float(np.quantile(sharpes, 0.95)), 3),
        "prob_sharpe_le_0": round(float(np.mean(sharpes <= 0.0)), 4),
        "cagr_p05_pct": round(float(np.quantile(cagrs, 0.05)), 2),
        "cagr_p50_pct": round(float(np.quantile(cagrs, 0.50)), 2),
        "cagr_p95_pct": round(float(np.quantile(cagrs, 0.95)), 2),
        "mdd_p05_pct": round(float(np.quantile(mdds, 0.05)), 2),
        "mdd_p50_pct": round(float(np.quantile(mdds, 0.50)), 2),
    }


def factor_attribution_ols(
    strategy_returns: np.ndarray | pd.Series,
    factors: pd.DataFrame,
    *,
    max_lags: int | None = None,
    trading_days_per_year: int = 242,
) -> dict[str, Any]:
    """Multi-factor OLS attribution with Newey-West HAC standard errors on idiosyncratic alpha."""
    y_ser = pd.Series(strategy_returns)
    if isinstance(strategy_returns, pd.Series) and isinstance(factors.index, pd.Index):
        joined = pd.concat([y_ser.rename("_y"), factors], axis=1).dropna()
    else:
        joined = pd.concat([pd.Series(np.asarray(strategy_returns, dtype=np.float64), name="_y"), factors.reset_index(drop=True)], axis=1).dropna()

    n = len(joined)
    factor_cols = list(factors.columns)
    k = len(factor_cols)
    if n < max(30, k + 10):
        return {
            "n_obs": n,
            "ann_alpha_pct": 0.0,
            "alpha_tstat_nw": 0.0,
            "alpha_pvalue_nw": 1.0,
            "residual_ir": 0.0,
            "r_squared": 0.0,
            "adj_r_squared": 0.0,
            "factors": {},
        }

    y = joined["_y"].to_numpy(dtype=np.float64)
    X_f = joined[factor_cols].to_numpy(dtype=np.float64)
    X = np.column_stack([np.ones(n, dtype=np.float64), X_f])

    # Ridge-tiny floor for numerical stability when factors are nearly collinear
    xtx = X.T @ X
    xtx_inv = np.linalg.pinv(xtx)
    beta = xtx_inv @ (X.T @ y)
    y_hat = X @ beta
    resid = y - y_hat

    sst = float(np.sum((y - np.mean(y)) ** 2))
    sse = float(np.sum(resid**2))
    r2 = 1.0 - (sse / sst) if sst > 1e-15 else 0.0
    adj_r2 = 1.0 - (1.0 - r2) * float(n - 1) / float(max(n - k - 1, 1))

    # Newey-West HAC covariance matrix: (X'X)^-1 S (X'X)^-1
    lags = int(math.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0)))) if max_lags is None else max(0, int(max_lags))
    lags = min(lags, n - 2)
    xu = X * resid[:, None]
    S = xu.T @ xu
    for lag in range(1, lags + 1):
        w = 1.0 - float(lag) / float(lags + 1)
        gamma_l = xu[lag:].T @ xu[:-lag]
        S += w * (gamma_l + gamma_l.T)
    cov_nw = xtx_inv @ S @ xtx_inv
    se_nw = np.sqrt(np.maximum(np.diag(cov_nw), 1e-18))
    tstats = beta / se_nw
    pvals = 2.0 * (1.0 - norm.cdf(np.abs(tstats)))

    alpha_daily = float(beta[0])
    ann_alpha = alpha_daily * float(trading_days_per_year)
    resid_vol = float(np.std(resid, ddof=max(1, k + 1)) * math.sqrt(float(trading_days_per_year)))
    resid_ir = ann_alpha / resid_vol if resid_vol > 1e-12 else 0.0

    factor_details: dict[str, dict[str, float]] = {}
    for j, col in enumerate(factor_cols):
        f_mean_ann = float(np.mean(X_f[:, j]) * float(trading_days_per_year))
        b_j = float(beta[j + 1])
        factor_details[col] = {
            "beta": round(b_j, 4),
            "tstat_nw": round(float(tstats[j + 1]), 3),
            "pvalue_nw": round(float(pvals[j + 1]), 4),
            "ann_factor_ret_pct": round(f_mean_ann * 100.0, 2),
            "ann_contrib_pct": round(b_j * f_mean_ann * 100.0, 2),
        }

    return {
        "n_obs": n,
        "ann_alpha_pct": round(ann_alpha * 100.0, 2),
        "alpha_tstat_nw": round(float(tstats[0]), 3),
        "alpha_pvalue_nw": round(float(pvals[0]), 5),
        "residual_ir": round(resid_ir, 3),
        "residual_vol_pct": round(resid_vol * 100.0, 2),
        "r_squared": round(float(r2), 4),
        "adj_r_squared": round(float(adj_r2), 4),
        "factors": factor_details,
    }


def evaluate_market_timing(
    exposure_series: np.ndarray | pd.Series,
    always_on_equity_returns: np.ndarray | pd.Series,
    idle_returns: np.ndarray | pd.Series | None = None,
    *,
    switch_cost_bps: float = 15.0,
    n_perm: int = 500,
    avg_block_len: float = 21.0,
    seed: int = 42,
    trading_days_per_year: int = 242,
) -> dict[str, float]:
    """Test whether dynamic exposure timing beats stationary-block-permuted timing of identical exposure."""
    exp = np.clip(np.asarray(exposure_series, dtype=np.float64).ravel(), 0.0, 1.0)
    eq = np.asarray(always_on_equity_returns, dtype=np.float64).ravel()
    idle = np.zeros_like(eq) if idle_returns is None else np.asarray(idle_returns, dtype=np.float64).ravel()
    n = min(len(exp), len(eq), len(idle))
    if n < 30:
        return {
            "n_obs": float(n),
            "avg_exposure_pct": 0.0,
            "timed_sharpe": 0.0,
            "always_on_sharpe": 0.0,
            "perm_sharpe_mean": 0.0,
            "perm_sharpe_p95": 0.0,
            "timing_sharpe_pvalue": 1.0,
            "hm_gamma": 0.0,
            "hm_tstat_nw": 0.0,
        }

    exp = np.where(np.isfinite(exp[:n]), exp[:n], 0.0)
    eq = np.where(np.isfinite(eq[:n]), eq[:n], 0.0)
    idle = np.where(np.isfinite(idle[:n]), idle[:n], 0.0)
    cost_rate = float(switch_cost_bps) * 1e-4

    def _sim_timed(w_vec: np.ndarray) -> np.ndarray:
        dw = np.abs(np.diff(np.concatenate([[0.0], w_vec])))
        return w_vec * eq + (1.0 - w_vec) * idle - dw * cost_rate

    timed_r = _sim_timed(exp)
    obs_sr = _annualized_sharpe(timed_r, trading_days_per_year)
    always_sr = _annualized_sharpe(eq, trading_days_per_year)

    # Stationary block permutation of the exposure series (preserves average exposure and regime dwell)
    rng = np.random.default_rng(int(seed))
    p_jump = 1.0 / max(float(avg_block_len), 1.0)
    perm_srs = np.empty(n_perm, dtype=np.float64)
    for b in range(n_perm):
        idx = np.empty(n, dtype=np.int64)
        idx[0] = int(rng.integers(0, n))
        jumps = rng.random(n - 1) < p_jump
        starts = rng.integers(0, n, size=n - 1)
        cur = idx[0]
        for i in range(1, n):
            cur = int(starts[i - 1]) if jumps[i - 1] else ((cur + 1) % n)
            idx[i] = cur
        perm_srs[b] = _annualized_sharpe(_sim_timed(exp[idx]), trading_days_per_year)

    pval_perm = float((1 + np.sum(perm_srs >= obs_sr)) / (n_perm + 1))

    # Henriksson-Merton (1981) timing test: r_timed - r_idle = alpha + beta1 * (r_eq - r_idle) + gamma * max(r_eq - r_idle, 0)
    ex_eq = eq - idle
    ex_timed = timed_r - idle
    hm_df = pd.DataFrame({"mkt_excess": ex_eq, "hm_put_timing": np.maximum(ex_eq, 0.0)})
    hm_ols = factor_attribution_ols(ex_timed, hm_df, trading_days_per_year=trading_days_per_year)
    hm_info = hm_ols["factors"].get("hm_put_timing", {"beta": 0.0, "tstat_nw": 0.0})

    return {
        "n_obs": float(n),
        "avg_exposure_pct": round(float(np.mean(exp) * 100.0), 2),
        "timed_sharpe": round(obs_sr, 4),
        "always_on_sharpe": round(always_sr, 4),
        "perm_sharpe_mean": round(float(np.mean(perm_srs)), 4),
        "perm_sharpe_p95": round(float(np.quantile(perm_srs, 0.95)), 4),
        "timing_sharpe_pvalue": round(pval_perm, 4),
        "hm_gamma": round(float(hm_info["beta"]), 4),
        "hm_tstat_nw": round(float(hm_info["tstat_nw"]), 3),
    }


def compute_cusum_decay_monitor(
    excess_returns: np.ndarray | pd.Series,
    *,
    expected_daily_edge: float = 0.0,
    expected_daily_vol: float | None = None,
    drift_allowance_sigma: float = 0.25,
    warn_threshold_sigma: float = 3.0,
    alarm_threshold_sigma: float = 4.5,
) -> dict[str, Any]:
    """One-sided downside Page CUSUM statistic for detecting live alpha decay."""
    r = _clean_1d(excess_returns)
    n = len(r)
    if n < 5:
        return {
            "n_obs": n,
            "current_cusum_sigma": 0.0,
            "max_cusum_sigma": 0.0,
            "status": "INSUFFICIENT_DATA",
            "daily_sigma_used": 0.0,
            "recommended_scale": 1.0,
        }

    sigma = float(np.std(r, ddof=1)) if expected_daily_vol is None else float(expected_daily_vol)
    sigma = max(sigma, 1e-4)
    z = (r - float(expected_daily_edge)) / sigma

    # Downside CUSUM accumulates persistent shortfalls below expected edge
    s_neg = np.zeros(n, dtype=np.float64)
    cur = 0.0
    for i in range(n):
        cur = max(0.0, cur + (-z[i] - float(drift_allowance_sigma)))
        s_neg[i] = cur

    cur_stat = float(s_neg[-1])
    max_stat = float(np.max(s_neg))
    if cur_stat >= alarm_threshold_sigma:
        status = "ALARM_CUT_RISK"
        rec_scale = 0.25
    elif cur_stat >= warn_threshold_sigma:
        status = "WARN_HALF_RISK"
        rec_scale = 0.50
    else:
        status = "HEALTHY"
        rec_scale = 1.0

    return {
        "n_obs": n,
        "current_cusum_sigma": round(cur_stat, 3),
        "max_cusum_sigma": round(max_stat, 3),
        "status": status,
        "daily_sigma_used": round(sigma, 5),
        "recommended_scale": rec_scale,
    }
