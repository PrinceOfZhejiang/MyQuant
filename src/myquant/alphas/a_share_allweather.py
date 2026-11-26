"""Pure-domestic A-share Five-Pillar Multi-Horizon Equity + Treasury/Gold All-Weather Strategy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from myquant.engine import BacktestResult, SimConfig, build_rebalance_mask, simulate_exposures
from myquant.panel import MarketPanel
from myquant.signals import cs_winsorize, cs_zscore, ts_shift

RiskTier = Literal["T1", "T2", "T3"]
EquityWeightingMode = Literal["equal", "rolling_mvo"]


@dataclass(frozen=True)
class AllWeatherConfig:
    """Configuration for the pure-domestic long-only unlevered All-Weather strategy."""

    tier: RiskTier = "T2"
    equity_mode: EquityWeightingMode = "equal"
    top_k: int = 60
    hold_buffer_k: int = 240
    equity_rebalance_freq: Literal["weekly", "biweekly", "monthly"] = "weekly"
    max_ind_weight: float = 0.15
    max_stock_weight: float = 0.05
    min_ipo_days: float = 180.0
    min_mv_pct: float = 0.20
    min_amt_pct: float = 0.20
    min_amt_abs: float = 1.5e7
    exclude_bse: bool = True
    rolling_window: int = 250
    rolling_halflife: int = 125
    rolling_shrink_to_eq: float = 0.30
    rolling_ic_lag: int = 12
    bond_symbol: str = "511260.SH"
    gold_symbol: str = "518880.SH"
    asset_vol_window: int = 60
    max_asset_weight: float = 0.65
    initial_capital: float = 1_000_000.0
    commission_bps: float = 2.5
    slippage_bps: float = 5.0
    stamp_duty_bps: float = 5.0
    etf_oneway_bps: float = 3.5

    @classmethod
    def preset(cls, tier: RiskTier = "T2", *, equity_mode: EquityWeightingMode | None = None) -> AllWeatherConfig:
        """Build a validated risk-tier preset (T1 conservative, T2 balanced default, T3 growth)."""
        if tier == "T1":
            return cls(tier="T1", equity_mode=equity_mode or "equal", max_asset_weight=0.75)
        if tier == "T2":
            return cls(tier="T2", equity_mode=equity_mode or "equal", max_asset_weight=0.65)
        if tier == "T3":
            return cls(tier="T3", equity_mode=equity_mode or "rolling_mvo", max_asset_weight=0.65)
        raise ValueError(f"Unsupported tier {tier!r}; expected one of 'T1', 'T2', 'T3'")


def fast_cs_rank(arr: np.ndarray, mask: np.ndarray | None = None, *, pct: bool = True) -> np.ndarray:
    """Pure-NumPy vectorized cross-sectional row rank (NaN-aware)."""
    valid = np.isfinite(arr) if mask is None else (mask & np.isfinite(arr))
    n_t, n_s = arr.shape
    safe = np.where(valid, arr, np.inf)
    order = np.argsort(safe, axis=1, kind="mergesort")
    ranks = np.empty((n_t, n_s), dtype=np.float64)
    ranks[np.arange(n_t)[:, None], order] = np.arange(1, n_s + 1, dtype=np.float64)
    ranks = np.where(valid, ranks, np.nan)
    if pct:
        counts = np.sum(valid, axis=1, keepdims=True)
        ranks = np.where(valid & (counts > 0), ranks / np.where(counts > 0, counts, 1.0), np.nan)
    return ranks


def fast_rowwise_corr(x: np.ndarray, y: np.ndarray, *, min_obs: int = 20) -> np.ndarray:
    """Fast vectorized row-wise Pearson correlation ignoring pairwise NaNs."""
    valid = np.isfinite(x) & np.isfinite(y)
    cnt = np.sum(valid, axis=1)
    active = cnt >= min_obs
    out = np.full(x.shape[0], np.nan, dtype=np.float64)
    if not np.any(active):
        return out
    va = valid[active]
    xv = np.where(va, x[active], 0.0)
    yv = np.where(va, y[active], 0.0)
    n = cnt[active].astype(np.float64)[:, None]
    mx = np.sum(xv, axis=1, keepdims=True) / n
    my = np.sum(yv, axis=1, keepdims=True) / n
    xc = np.where(va, xv - mx, 0.0)
    yc = np.where(va, yv - my, 0.0)
    num = np.sum(xc * yc, axis=1)
    den = np.sqrt(np.sum(xc * xc, axis=1) * np.sum(yc * yc, axis=1))
    out[active] = np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), np.nan)
    return out


def neutralize_industry_size(
    factor: np.ndarray,
    sw_l1: np.ndarray,
    log_circ_mv: np.ndarray,
    mask: np.ndarray,
    *,
    winsorize: bool = True,
) -> np.ndarray:
    """Exact Frisch-Waugh-Lovell OLS orthogonalization on Shenwan L1 industry + log(circ_mv)."""
    valid = mask & np.isfinite(factor) & np.isfinite(log_circ_mv)
    y = cs_winsorize(factor, lower_q=0.01, upper_q=0.99, mask=valid) if winsorize else np.where(valid, factor, np.nan)
    x = np.where(valid, log_circ_mv, np.nan)

    groups = np.where(sw_l1 == "", "_OTHER", sw_l1)
    y_ind = np.full_like(y, np.nan, dtype=np.float64)
    x_ind = np.full_like(x, np.nan, dtype=np.float64)
    for g in pd.unique(groups):
        cols = groups == g
        sub_y = y[:, cols]
        sub_x = x[:, cols]
        ok = np.isfinite(sub_y) & np.isfinite(sub_x)
        cnt = np.sum(ok, axis=1)
        act = cnt >= 2
        if not np.any(act):
            continue
        ok_a = ok[act]
        sy = np.where(ok_a, sub_y[act], 0.0)
        sx = np.where(ok_a, sub_x[act], 0.0)
        n = cnt[act].astype(np.float64)[:, None]
        y_ind[np.ix_(act, cols)] = np.where(ok_a, sy - np.sum(sy, axis=1, keepdims=True) / n, np.nan)
        x_ind[np.ix_(act, cols)] = np.where(ok_a, sx - np.sum(sx, axis=1, keepdims=True) / n, np.nan)

    ok_all = np.isfinite(y_ind) & np.isfinite(x_ind)
    num = np.sum(np.where(ok_all, y_ind * x_ind, 0.0), axis=1, keepdims=True)
    den = np.sum(np.where(ok_all, x_ind * x_ind, 0.0), axis=1, keepdims=True)
    beta = np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0)
    resid = np.where(ok_all, y_ind - beta * x_ind, np.nan)
    return cs_zscore(resid, mask=ok_all, clip=3.5)


def _rolling_mean(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    mp = max(w // 2, 1) if min_p is None else min_p
    return pd.DataFrame(arr).rolling(w, min_periods=mp).mean().to_numpy(dtype=np.float64)


def _rolling_std(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    mp = max(w // 2, 2) if min_p is None else min_p
    return pd.DataFrame(arr).rolling(w, min_periods=mp).std().to_numpy(dtype=np.float64)


def _rolling_sum(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    mp = max(w // 2, 1) if min_p is None else min_p
    return pd.DataFrame(arr).rolling(w, min_periods=mp).sum().to_numpy(dtype=np.float64)


def _rolling_corr(a: np.ndarray, b: np.ndarray, w: int, min_p: int = 12) -> np.ndarray:
    valid = np.isfinite(a) & np.isfinite(b)
    aa = np.where(valid, a, np.nan)
    bb = np.where(valid, b, np.nan)
    df_a = pd.DataFrame(aa)
    df_b = pd.DataFrame(bb)
    cnt = df_a.rolling(w, min_periods=min_p).count().to_numpy()
    ma = df_a.rolling(w, min_periods=min_p).mean().to_numpy()
    mb = df_b.rolling(w, min_periods=min_p).mean().to_numpy()
    mab = pd.DataFrame(aa * bb).rolling(w, min_periods=min_p).mean().to_numpy()
    va = pd.DataFrame(aa * aa).rolling(w, min_periods=min_p).mean().to_numpy() - ma * ma
    vb = pd.DataFrame(bb * bb).rolling(w, min_periods=min_p).mean().to_numpy() - mb * mb
    cov = mab - ma * mb
    den = np.sqrt(np.maximum(va, 0.0) * np.maximum(vb, 0.0))
    ok = (cnt >= min_p) & (den > 1e-12)
    return np.where(ok, cov / np.where(ok, den, 1.0), np.nan)


def _blend_z(factors: list[np.ndarray], weights: list[float], mask: np.ndarray) -> np.ndarray:
    num = np.zeros_like(factors[0], dtype=np.float64)
    den = np.zeros_like(factors[0], dtype=np.float64)
    for f, w in zip(factors, weights):
        if w == 0.0:
            continue
        ok = mask & np.isfinite(f)
        num += np.where(ok, w * np.clip(f, -3.5, 3.5), 0.0)
        den += np.where(ok, abs(w), 0.0)
    return np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), np.nan)


def build_a_share_investable_mask(
    eligible: np.ndarray,
    traded: np.ndarray,
    amount: np.ndarray,
    circ_mv: np.ndarray,
    days_since_ipo: np.ndarray,
    is_st: np.ndarray,
    board: np.ndarray,
    cfg: AllWeatherConfig,
) -> np.ndarray:
    """Build causal daily investable A-share mask excluding ST, BSE, fresh IPOs, and illiquid tails."""
    base = (
        eligible.astype(bool)
        & traded.astype(bool)
        & (~is_st.astype(bool)[None, :])
        & (days_since_ipo >= cfg.min_ipo_days)
        & np.isfinite(circ_mv)
        & (circ_mv > 0.0)
    )
    if cfg.exclude_bse:
        base &= (board != "bse")[None, :]

    amt_20 = pd.DataFrame(np.where(traded, amount, np.nan)).rolling(20, min_periods=10).mean().to_numpy()
    mv_rank = fast_cs_rank(circ_mv, mask=base, pct=True)
    amt_rank = fast_cs_rank(amt_20, mask=base, pct=True)
    return (
        base
        & np.isfinite(mv_rank)
        & (mv_rank > cfg.min_mv_pct)
        & np.isfinite(amt_rank)
        & (amt_rank > cfg.min_amt_pct)
        & (amt_20 >= cfg.min_amt_abs)
    )


def compute_five_pillar_signals(
    *,
    open_px: np.ndarray,
    close_px: np.ndarray,
    returns: np.ndarray,
    amount: np.ndarray,
    turnover_rate: np.ndarray,
    traded: np.ndarray,
    circ_mv: np.ndarray,
    pe_ttm: np.ndarray,
    pb: np.ndarray,
    pcf: np.ndarray,
    sw_l1: np.ndarray,
    univ_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute the 5 industry+size-neutralized multi-horizon A-share alpha pillars."""
    ret_a = np.where(traded, returns, np.nan)
    turn_a = np.where(traded & np.isfinite(turnover_rate) & (turnover_rate > 0.0), turnover_rate, np.nan)
    amt_a = np.where(traded & np.isfinite(amount) & (amount > 0.0), amount, np.nan)
    prev_c = ts_shift(close_px, 1)

    valid_oc = traded & (open_px > 0.0) & (close_px > 0.0)
    intraday = np.where(
        valid_oc,
        np.log(np.where(valid_oc, close_px, 1.0) / np.where(valid_oc, open_px, 1.0)),
        np.nan,
    )
    valid_on = traded & (open_px > 0.0) & np.isfinite(prev_c) & (prev_c > 0.0)
    overnight = np.where(
        valid_on,
        np.log(np.where(valid_on, open_px, 1.0) / np.where(valid_on, prev_c, 1.0)),
        np.nan,
    )

    log_mv = np.log(np.where(circ_mv > 0.0, circ_mv, np.nan))

    # Raw sub-factors across 5 orthogonal economic pillars
    turn_m20 = _rolling_mean(turn_a, 20)
    rel_turn = np.where(turn_m20 > 0.0, turn_a / np.where(turn_m20 > 0.0, turn_m20, 1.0), np.nan)
    raw = {
        "on_in_10": _rolling_sum(overnight, 10) - _rolling_sum(intraday, 10),
        "on_in_20": _rolling_sum(overnight, 20) - _rolling_sum(intraday, 20),
        "vol_w_rev_20": -_rolling_mean(ret_a * rel_turn, 20),
        "pv_10": -_rolling_corr(close_px, turn_a, 10, min_p=7),
        "pv_20": -_rolling_corr(close_px, turn_a, 20, min_p=12),
        "pv_40": -_rolling_corr(close_px, turn_a, 40, min_p=24),
    }

    mkt_ret = np.nanmean(ret_a, axis=1, keepdims=True)
    mkt_b = np.broadcast_to(mkt_ret, ret_a.shape)
    for w, mp in ((20, 12), (60, 30)):
        vw = _rolling_std(ret_a, w, min_p=mp)
        cw = _rolling_corr(ret_a, mkt_b, w, min_p=mp)
        mw = _rolling_std(mkt_b, w, min_p=mp)
        bw = np.where(mw > 1e-8, cw * vw / np.where(mw > 1e-8, mw, 1.0), 1.0)
        raw[f"ivol_{w}"] = -_rolling_std(ret_a - bw * mkt_b, w, min_p=mp)

    # Fast central-moment 60d skewness
    df_r = pd.DataFrame(ret_a)
    m1 = df_r.rolling(60, min_periods=30).mean().to_numpy(dtype=np.float64)
    m2 = pd.DataFrame(ret_a * ret_a).rolling(60, min_periods=30).mean().to_numpy(dtype=np.float64)
    m3 = pd.DataFrame(ret_a * ret_a * ret_a).rolling(60, min_periods=30).mean().to_numpy(dtype=np.float64)
    var = np.maximum(m2 - m1 * m1, 0.0)
    mu3 = m3 - 3.0 * m1 * m2 + 2.0 * (m1**3)
    den_s = var**1.5
    raw["skew_60"] = -np.where(np.isfinite(mu3) & (den_s > 1e-12), mu3 / np.where(den_s > 1e-12, den_s, 1.0), np.nan)

    turn_m60 = _rolling_mean(turn_a, 60)
    turn_s20 = _rolling_std(turn_a, 20)
    amt_m20 = _rolling_mean(amt_a, 20)
    amt_s20 = _rolling_std(amt_a, 20)
    raw["turn_60"] = -np.log(np.where(turn_m60 > 0.0, turn_m60, np.nan))
    raw["turn_cv_20"] = -np.where(turn_m20 > 1e-8, turn_s20 / np.where(turn_m20 > 1e-8, turn_m20, 1.0), np.nan)
    raw["amt_cv_20"] = -np.where(amt_m20 > 1e-6, amt_s20 / np.where(amt_m20 > 1e-6, amt_m20, 1.0), np.nan)

    raw["ep_ttm"] = np.where(np.isfinite(pe_ttm) & (np.abs(pe_ttm) > 1e-4), 1.0 / np.where(np.abs(pe_ttm) > 1e-4, pe_ttm, 1.0), np.nan)
    raw["cfp"] = np.where(np.isfinite(pcf) & (np.abs(pcf) > 1e-4), 1.0 / np.where(np.abs(pcf) > 1e-4, pcf, 1.0), np.nan)
    raw["bp"] = np.where(np.isfinite(pb) & (pb > 1e-4), 1.0 / np.where(pb > 1e-4, pb, 1.0), np.nan)

    neu = {k: neutralize_industry_size(v, sw_l1, log_mv, univ_mask) for k, v in raw.items()}

    return {
        "P1_Rev": neutralize_industry_size(_blend_z([neu["on_in_10"], neu["on_in_20"], neu["vol_w_rev_20"]], [0.25, 0.35, 0.40], univ_mask), sw_l1, log_mv, univ_mask, winsorize=False),
        "P2_PV": neutralize_industry_size(_blend_z([neu["pv_10"], neu["pv_20"], neu["pv_40"]], [0.25, 0.50, 0.25], univ_mask), sw_l1, log_mv, univ_mask, winsorize=False),
        "P3_LV": neutralize_industry_size(_blend_z([neu["ivol_20"], neu["ivol_60"], neu["skew_60"]], [0.45, 0.35, 0.20], univ_mask), sw_l1, log_mv, univ_mask, winsorize=False),
        "P4_Turn": neutralize_industry_size(_blend_z([neu["turn_60"], neu["turn_cv_20"], neu["amt_cv_20"]], [0.50, 0.25, 0.25], univ_mask), sw_l1, log_mv, univ_mask, winsorize=False),
        "P5_Val": neutralize_industry_size(_blend_z([neu["ep_ttm"], neu["cfp"], neu["bp"]], [1.0, 1.0, 1.0], univ_mask), sw_l1, log_mv, univ_mask, winsorize=False),
    }


def compute_rolling_mvo_weights(
    ic_mat: np.ndarray,
    *,
    window: int = 250,
    halflife: int = 125,
    shrink_to_eq: float = 0.30,
    min_w: float = 0.08,
    max_w: float = 0.38,
    lag_days: int = 12,
    ridge_alpha: float = 0.002,
) -> np.ndarray:
    """Compute strictly causal shrunk IC-covariance Ridge MVO pillar weights.

    At signal date t, uses only IC rows indexed <= t - lag_days so forward returns are fully realized.
    """
    n_t, k = ic_mat.shape
    eq = np.full(k, 1.0 / k, dtype=np.float64)
    out = np.tile(eq, (n_t, 1))
    ages = np.arange(window - 1, -1, -1, dtype=np.float64)
    decay = 0.5 ** (ages / float(halflife)) if halflife > 0 else np.ones(window, dtype=np.float64)

    for t in range(n_t):
        end_idx = t - lag_days
        if end_idx < 60:
            continue
        start_idx = max(0, end_idx - window + 1)
        hist = ic_mat[start_idx : end_idx + 1]
        dw = decay[-hist.shape[0] :]
        valid_rows = np.all(np.isfinite(hist), axis=1)
        if np.sum(valid_rows) < 40:
            continue

        h_ok = hist[valid_rows]
        w_ok = dw[valid_rows]
        w_ok = w_ok / np.sum(w_ok)
        mu = np.sum(w_ok[:, None] * h_ok, axis=0)
        xc = h_ok - mu[None, :]
        cov = (xc * w_ok[:, None]).T @ xc
        diag_avg = float(np.trace(cov)) / k
        cov_reg = 0.7 * cov + 0.3 * diag_avg * np.eye(k) + ridge_alpha * np.eye(k)

        raw = np.maximum(np.linalg.solve(cov_reg, mu), 0.0)
        norm = float(np.sum(raw))
        w_est = (raw / norm) if norm > 1e-12 else eq.copy()
        w_blend = np.clip(shrink_to_eq * eq + (1.0 - shrink_to_eq) * w_est, min_w, max_w)
        out[t] = w_blend / np.sum(w_blend)
    return out


def synthesize_composite_score(
    pillars: dict[str, np.ndarray],
    open_px: np.ndarray,
    sw_l1: np.ndarray,
    circ_mv: np.ndarray,
    univ_mask: np.ndarray,
    cfg: AllWeatherConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine the 5 orthogonal pillars into a single neutralized composite score and return pillar weight history."""
    keys = ["P1_Rev", "P2_PV", "P3_LV", "P4_Turn", "P5_Val"]
    parrs = [pillars[k] for k in keys]
    n_t = parrs[0].shape[0]

    if cfg.equity_mode == "equal":
        w_mat = np.full((n_t, len(keys)), 1.0 / len(keys), dtype=np.float64)
    elif cfg.equity_mode == "rolling_mvo":
        horizon = 10
        fwd = np.full_like(open_px, np.nan, dtype=np.float64)
        if n_t > horizon + 1:
            valid = (
                np.isfinite(open_px[1:-horizon])
                & np.isfinite(open_px[1 + horizon :])
                & (open_px[1:-horizon] > 0.0)
            )
            fwd[: -(horizon + 1)] = np.where(
                valid,
                open_px[1 + horizon :] / np.where(valid, open_px[1:-horizon], 1.0) - 1.0,
                np.nan,
            )
        fwd_r = fast_cs_rank(fwd, mask=univ_mask, pct=False)
        ic_cols = [fast_rowwise_corr(fast_cs_rank(p, mask=univ_mask, pct=False), fwd_r, min_obs=30) for p in parrs]
        ic_mat = np.column_stack(ic_cols)
        w_mat = compute_rolling_mvo_weights(
            ic_mat,
            window=cfg.rolling_window,
            halflife=cfg.rolling_halflife,
            shrink_to_eq=cfg.rolling_shrink_to_eq,
            lag_days=cfg.rolling_ic_lag,
        )
    else:
        raise ValueError(f"Unsupported equity_mode: {cfg.equity_mode!r}")

    num = np.zeros_like(parrs[0], dtype=np.float64)
    den = np.zeros_like(parrs[0], dtype=np.float64)
    for j, p in enumerate(parrs):
        ok = univ_mask & np.isfinite(p)
        wj = w_mat[:, j : j + 1]
        num += np.where(ok, wj * np.clip(p, -3.5, 3.5), 0.0)
        den += np.where(ok, np.abs(wj), 0.0)
    raw = np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), np.nan)
    log_mv = np.log(np.where(circ_mv > 0.0, circ_mv, np.nan))
    score = neutralize_industry_size(raw, sw_l1, log_mv, univ_mask, winsorize=False)
    return score, w_mat


def compute_deep_bear_scalar(returns: np.ndarray, univ_mask: np.ndarray, bear_mult: float = 0.50) -> np.ndarray:
    """Compute strictly causal broad A-share structural deep-bear exposure multiplier."""
    prev_u = np.zeros_like(univ_mask, dtype=bool)
    if len(univ_mask) > 1:
        prev_u[1:] = univ_mask[:-1]
    cnt = np.sum(prev_u, axis=1)
    u_ret = np.where(cnt > 0, np.sum(np.where(prev_u, returns, 0.0), axis=1) / np.where(cnt > 0, cnt, 1), 0.0)
    u_idx = pd.Series(np.cumprod(1.0 + u_ret))
    ma20 = u_idx.rolling(20, min_periods=10).mean().to_numpy()
    ma60 = u_idx.rolling(60, min_periods=30).mean().to_numpy()
    ma200 = u_idx.rolling(200, min_periods=100).mean().to_numpy()
    deep_bear = (u_idx.to_numpy() < ma200) & (ma60 < ma200) & (u_idx.to_numpy() < ma20)
    return np.where(deep_bear, bear_mult, 1.0)


def build_hysteresis_equity_weights(
    score: np.ndarray,
    univ_mask: np.ndarray,
    dates: pd.DatetimeIndex,
    sw_l1: np.ndarray,
    cfg: AllWeatherConfig,
) -> np.ndarray:
    """Causal equal-weight Top-K portfolio with hysteresis hold buffer and Shenwan L1 industry cap."""
    n_t, n_s = score.shape
    rebal_mask = build_rebalance_mask(dates, cfg.equity_rebalance_freq)
    weights = np.zeros((n_t, n_s), dtype=np.float64)
    groups = np.where(sw_l1 == "", "_OTHER", sw_l1)
    max_per_ind = max(1, int(np.floor(cfg.top_k * cfg.max_ind_weight + 1e-9)))
    max_stock = max(cfg.max_stock_weight, 2.0 / max(cfg.top_k, 1))

    prev_held: set[int] = set()
    curr_w = np.zeros(n_s, dtype=np.float64)

    for t in range(n_t):
        if not rebal_mask[t]:
            weights[t] = curr_w
            continue

        sc = score[t]
        valid = univ_mask[t] & np.isfinite(sc)
        cand_idx = np.flatnonzero(valid)
        if len(cand_idx) < 5:
            curr_w = np.zeros(n_s, dtype=np.float64)
            prev_held = set()
            weights[t] = curr_w
            continue

        order = cand_idx[np.argsort(-sc[cand_idx])]
        rank_of = {int(idx): r + 1 for r, idx in enumerate(order)}

        selected: list[int] = []
        ind_counts: dict[str, int] = {}

        kept_prev = [i for i in prev_held if i in rank_of and rank_of[i] <= cfg.hold_buffer_k]
        kept_prev.sort(key=lambda i: rank_of[i])
        for i in kept_prev:
            g = str(groups[i])
            if ind_counts.get(g, 0) < max_per_ind and len(selected) < cfg.top_k:
                selected.append(i)
                ind_counts[g] = ind_counts.get(g, 0) + 1

        sel_set = set(selected)
        for idx in order:
            if len(selected) >= cfg.top_k:
                break
            i = int(idx)
            if i in sel_set:
                continue
            g = str(groups[i])
            if ind_counts.get(g, 0) >= max_per_ind:
                continue
            selected.append(i)
            sel_set.add(i)
            ind_counts[g] = ind_counts.get(g, 0) + 1

        sel_arr = np.asarray(selected, dtype=np.int64)
        raw_w = np.full(len(sel_arr), 1.0 / len(sel_arr), dtype=np.float64)
        for _ in range(5):
            raw_w = np.minimum(raw_w, max_stock)
            for g in set(groups[sel_arr]):
                gm = groups[sel_arr] == g
                gsum = float(np.sum(raw_w[gm]))
                if gsum > cfg.max_ind_weight:
                    raw_w[gm] *= cfg.max_ind_weight / gsum
            total_w = float(np.sum(raw_w))
            if total_w > 0.0:
                raw_w /= total_w

        w_vec = np.zeros(n_s, dtype=np.float64)
        w_vec[sel_arr] = raw_w
        curr_w = w_vec
        prev_held = set(selected)
        weights[t] = curr_w

    return weights


def run_equity_sleeve_backtest(
    panel: MarketPanel,
    target_weights: np.ndarray,
    cfg: AllWeatherConfig,
    *,
    name: str = "A_Share_FivePillar_Equity",
) -> BacktestResult:
    """Simulate the A-share equity sleeve under strict T+1 next_open, limits, halts, lots, and fees."""
    sim_cfg = SimConfig(
        initial_capital=cfg.initial_capital,
        use_instrument_vol_target=False,
        use_strategy_vol_target=False,
        max_leverage=1.0,
        allow_short=False,
        execution_price="next_open",
        rebalance_freq=cfg.equity_rebalance_freq,
        rebalance_buffer=0.002,
        lock_suspended=True,
        enforce_price_limits=True,
        lot_size=100,
        max_adv_pct=0.05,
        commission_bps=cfg.commission_bps,
        slippage_bps=cfg.slippage_bps,
        stamp_duty_bps=cfg.stamp_duty_bps,
        trading_days_per_year=242,
    )
    return simulate_exposures(panel, target_weights, sim_cfg, name=name)


def build_allweather_asset_weights(
    asset_returns: pd.DataFrame,
    deep_bear_scalar: pd.Series,
    cfg: AllWeatherConfig,
) -> tuple[pd.DataFrame, Literal["weekly", "monthly"]]:
    """Compute strictly causal target weights across {A_Equity, Bond10Y, Gold} for tier T1/T2/T3."""
    assets = ["A_Equity", cfg.bond_symbol, cfg.gold_symbol]
    missing = [a for a in assets if a not in asset_returns.columns]
    if missing:
        raise ValueError(f"asset_returns missing required columns: {missing}")

    if cfg.tier == "T3":
        in_bear = (deep_bear_scalar.reindex(asset_returns.index).fillna(1.0) < 0.99).to_numpy()
        w_eq = np.where(in_bear, 0.40 * 0.40, 0.40)
        freed = 0.40 - w_eq
        w_bond = 0.40 + freed * 0.70
        w_gold = 0.20 + freed * 0.30
        return pd.DataFrame({"A_Equity": w_eq, cfg.bond_symbol: w_bond, cfg.gold_symbol: w_gold}, index=asset_returns.index), "weekly"

    vols = asset_returns[assets].rolling(cfg.asset_vol_window, min_periods=20).std() * np.sqrt(242.0)
    vols = vols.bfill().clip(lower=0.025).to_numpy()

    if cfg.tier == "T1":
        rb_mat = np.broadcast_to(np.array([[1.0, 1.0, 1.0]]), vols.shape).copy()
        rebal_freq: Literal["weekly", "monthly"] = "monthly"
    else:
        in_bear = (deep_bear_scalar.reindex(asset_returns.index).fillna(1.0) < 0.99).to_numpy()
        eff_eq = np.where(in_bear, 0.60 * 0.50, 0.60)
        freed = 0.60 - eff_eq
        eff_bond = 0.20 + freed * 0.60
        eff_gold = 0.20 + freed * 0.40
        rb_mat = np.column_stack([eff_eq, eff_bond, eff_gold])
        rebal_freq = "weekly"

    raw_w = rb_mat / vols
    w = raw_w / np.sum(raw_w, axis=1, keepdims=True)
    for _ in range(5):
        w = np.minimum(w, cfg.max_asset_weight)
        w = w / np.sum(w, axis=1, keepdims=True)
    return pd.DataFrame(w, index=asset_returns.index, columns=assets), rebal_freq


def simulate_allweather_portfolio(
    asset_returns: pd.DataFrame,
    target_weights: pd.DataFrame,
    *,
    rebal_freq: Literal["weekly", "monthly"] = "weekly",
    cfg: AllWeatherConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run a strictly causal, long-only, unlevered multi-asset backtest with drift & switching costs."""
    c = cfg or AllWeatherConfig()
    dates = asset_returns.index
    cols = list(target_weights.columns)
    R = asset_returns[cols].to_numpy(dtype=np.float64)
    TW = target_weights[cols].to_numpy(dtype=np.float64)
    n_t, n_a = R.shape

    rebal = np.zeros(n_t, dtype=bool)
    rebal[0] = True
    if rebal_freq == "monthly":
        months = dates.month.to_numpy()
        years = dates.year.to_numpy()
        for t in range(1, n_t):
            if months[t] != months[t - 1] or years[t] != years[t - 1]:
                rebal[t] = True
    elif rebal_freq == "weekly":
        iso = dates.isocalendar()
        keys = list(zip(iso.year.to_numpy(), iso.week.to_numpy()))
        for t in range(1, n_t):
            if keys[t] != keys[t - 1]:
                rebal[t] = True
    else:
        raise ValueError(f"Unsupported rebal_freq: {rebal_freq!r}")

    eq_buy = (c.commission_bps + c.slippage_bps) / 1e4
    eq_sell = (c.commission_bps + c.slippage_bps + c.stamp_duty_bps) / 1e4
    etf_fee = c.etf_oneway_bps / 1e4
    buy_fee = np.array([eq_buy if col == "A_Equity" else etf_fee for col in cols], dtype=np.float64)
    sell_fee = np.array([eq_sell if col == "A_Equity" else etf_fee for col in cols], dtype=np.float64)

    curr_w = np.zeros(n_a, dtype=np.float64)
    port_ret = np.zeros(n_t, dtype=np.float64)
    cost_arr = np.zeros(n_t, dtype=np.float64)
    turn_arr = np.zeros(n_t, dtype=np.float64)
    realized_w = np.zeros((n_t, n_a), dtype=np.float64)

    for t in range(n_t):
        cost = 0.0
        if rebal[t]:
            # Signal decided at close t - 1 executes on trading day t (causal next-day execution).
            sig_idx = max(t - 1, 0)
            tgt = np.clip(TW[sig_idx], 0.0, 1.0)
            total_tgt = float(np.sum(tgt))
            if total_tgt > 1.0:
                tgt = tgt / total_tgt
            delta = tgt - curr_w
            cost = float(np.sum(np.maximum(delta, 0.0) * buy_fee + np.maximum(-delta, 0.0) * sell_fee))
            turn_arr[t] = float(np.sum(np.abs(delta)))
            curr_w = tgt

        gross_r = float(np.dot(curr_w, R[t]))
        port_ret[t] = gross_r - cost
        cost_arr[t] = cost

        grown = curr_w * (1.0 + R[t])
        tot = float(np.sum(grown)) + max(0.0, 1.0 - float(np.sum(curr_w)))
        if tot > 1e-12:
            curr_w = grown / tot
        realized_w[t] = curr_w

    nav = np.cumprod(1.0 + port_ret)
    perf_df = pd.DataFrame(
        {
            "capital": c.initial_capital * nav,
            "capital_return": port_ret,
            "nav": nav,
            "cost_rate": cost_arr,
            "turnover": turn_arr,
            "gross_exposure": np.sum(realized_w, axis=1),
        },
        index=dates,
    )
    weights_df = pd.DataFrame(realized_w, index=dates, columns=cols)
    return perf_df, weights_df


def extract_latest_portfolio_plan(
    *,
    signal_date: pd.Timestamp,
    symbols: list[str],
    names: list[str],
    sw_l1: np.ndarray,
    latest_scores: np.ndarray,
    latest_equity_weights: np.ndarray,
    latest_close: np.ndarray,
    latest_asset_weights: pd.Series,
    etf_latest_prices: dict[str, float],
    total_capital: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate actionable target allocation and A-share stock order sheet for the latest signal date."""
    eq_alloc = float(latest_asset_weights["A_Equity"])
    asset_rows = []
    for asset, w in latest_asset_weights.items():
        rmb = total_capital * float(w)
        px = etf_latest_prices.get(asset, np.nan)
        lots = int(np.floor(rmb / (px * 100.0)) * 100) if np.isfinite(px) and px > 0.0 else 0
        asset_rows.append(
            {
                "signal_date": signal_date.strftime("%Y-%m-%d"),
                "asset": asset,
                "target_weight": round(float(w), 4),
                "target_rmb": round(rmb, 2),
                "latest_price": round(px, 4) if np.isfinite(px) else np.nan,
                "suggested_shares": lots if asset != "A_Equity" else np.nan,
            }
        )
    asset_plan = pd.DataFrame(asset_rows)

    held = np.flatnonzero(latest_equity_weights > 0.0)
    held = held[np.argsort(-latest_scores[held])]
    stock_rows = []
    for rank_i, j in enumerate(held, start=1):
        w_in_eq = float(latest_equity_weights[j])
        w_total = w_in_eq * eq_alloc
        rmb = total_capital * w_total
        px = float(latest_close[j])
        shares = int(np.floor(rmb / (px * 100.0)) * 100) if np.isfinite(px) and px > 0.0 else 0
        stock_rows.append(
            {
                "signal_date": signal_date.strftime("%Y-%m-%d"),
                "rank": rank_i,
                "symbol": symbols[j],
                "name": names[j],
                "sw_l1": str(sw_l1[j]),
                "alpha_score": round(float(latest_scores[j]), 4),
                "weight_in_equity": round(w_in_eq, 5),
                "weight_in_total": round(w_total, 5),
                "target_rmb": round(rmb, 2),
                "latest_close": round(px, 2),
                "suggested_shares": shares,
            }
        )
    stock_plan = pd.DataFrame(stock_rows)
    return asset_plan, stock_plan
