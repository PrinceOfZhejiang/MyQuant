"""Vectorized causal A-share feature engineering for the small-cap ML equity strategy."""

from __future__ import annotations

from dataclasses import dataclass
import gc

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from myquant.core.signals import ts_shift

PRICE_VOLUME_BASE_FEATURES: list[str] = [
    "neg_intra_5d",
    "neg_intra_20d",
    "over_minus_intra_5d",
    "over_minus_intra_20d",
    "neg_close_loc_5d",
    "neg_vwap_drift_5d",
    "neg_dist_hi20",
    "neg_dist_lo20",
    "ideal_rev_20d",
    "vol_w_rev_20d",
    "neg_pv_corr_10d",
    "neg_pv_corr_20d",
    "neg_ret_dvol_corr_20d",
    "neg_abn_turn_5_20",
    "neg_turn_cv_20d",
    "neg_log_turn_20d",
    "dn_minus_up_turn_20d",
    "neg_parkinson_10d",
    "neg_vol_of_vol_20d",
    "neg_ivol_20d",
    "neg_skew_60d",
    "dn_minus_up_vol_20d",
    "neg_ind_rel_5d",
    "neg_ind_rel_10d",
    "log_amihud_20d",
    "c_div_ma20",
    "c_div_ma60",
    "ma5_div_ma20",
    "neg_max_ret_20d",
    "win_rate_20d",
    "neg_turn_5_60",
    "pv_ind_mom_gated",
    "neg_log_circ_mv",
]

FUNDAMENTAL_DENSE_FEATURES: list[str] = [
    "val_bp",
    "val_sp",
    "val_ep_ttm",
    "val_cfp",
    "val_pit_rev_g120",
    "pit_roe_chg_yoy",
    "pit_np_accel",
    "pit_fresh_earn_drift",
    "pit_gm_chg_yoy",
    "pit_rev_yoy",
    "pit_cfo_to_bv",
    "pit_accrual_qual",
    "gdhs_neg_chg_2p",
    "gdhs_fresh_drop",
    "gdhs_stealth_accum",
]

EARNINGS_FORECAST_SPARSE_FEATURES: list[str] = [
    "yjyg_surp_vs_prev",
    "yjyg_chg_pct",
    "yjyg_fresh_surprise",
    "yjyg_neg_landmine",
]

FUNDAMENTAL_BASE_FEATURES: list[str] = (
    FUNDAMENTAL_DENSE_FEATURES + EARNINGS_FORECAST_SPARSE_FEATURES
)

PRICE_VOLUME_MICROSTRUCTURE_FEATURES: list[str] = [
    "days_since_maxturn20",
    "days_since_hi20",
    "neg_ind_rel_60d",
    "neg_intraday_eff_10d",
    "vol_adj_rev_20d",
    "neg_pos_in_60d_range",
    "down_amt_share_20d",
    "neg_downside_vol_20d",
]

FUNDAMENTAL_ACCEL_FEATURES: list[str] = [
    "pit_rev_accel",
    "pit_sp_calc",
    "pit_ep_calc",
    "gdhs_chip_accel",
]

SMALLCAP_FEATURE_NAMES: list[str] = (
    PRICE_VOLUME_BASE_FEATURES
    + FUNDAMENTAL_BASE_FEATURES
    + PRICE_VOLUME_MICROSTRUCTURE_FEATURES
    + FUNDAMENTAL_ACCEL_FEATURES
)

# Excluded from production because dividing unadjusted `pit_bvps` by backward-adjusted
# `qfq` close leaks future split/dividend factors into historical training features.
LEGACY_LEAKY_PIT_BP_FEATURE: str = "pit_bp_calc"

EXTENDED_REALWORLD_FEATURES: list[str] = [
    "ind_rel_val_bp",
    "ind_rel_val_sp",
    "ind_rel_val_ep",
    "ind_rel_pit_cash_conv",
    "ind_rel_pit_roe_ann",
    "inv_peg",
    "pit_npm_chg_yoy",
    "pit_np_yoy",
    "pit_np_qoq",
    "pit_rev_qoq",
    "pit_prof_streak",
    "pit_cash_conv",
    "log_days_since_ipo",
    "neg_lhb_inst_20d",
    "neg_lhb_total_heat_20d",
    "is_main_board",
    "neg_turn_spike_20_60",
    "ind_rel_neg_vol_20d",
    "ind_rel_neg_turn_20d",
    "amt_stability_20d",
]

EXTENDED_SMALLCAP_FEATURE_NAMES: list[str] = SMALLCAP_FEATURE_NAMES + EXTENDED_REALWORLD_FEATURES


def safe_row_mean(arr2d: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compute row-wise mean over valid entries within `mask`, returning 0.0 on empty rows."""
    ok = mask & np.isfinite(arr2d)
    cnt = np.sum(ok, axis=1)
    total = np.sum(np.where(ok, arr2d, 0.0), axis=1)
    return np.where(cnt > 0, total / np.where(cnt > 0, cnt, 1.0), 0.0)


def fast_cs_rank(
    arr: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    pct: bool = True,
) -> np.ndarray:
    """Pure-NumPy cross-sectional row ranking (ascending, NaN-safe)."""
    valid = np.isfinite(arr) if mask is None else (mask & np.isfinite(arr))
    n_t, n_s = arr.shape
    safe = np.where(valid, arr, np.inf)
    order = np.argsort(safe, axis=1, kind="mergesort")
    ranks = np.empty((n_t, n_s), dtype=np.float64)
    row_idx = np.arange(n_t)[:, None]
    ranks[row_idx, order] = np.arange(1, n_s + 1, dtype=np.float64)
    ranks = np.where(valid, ranks, np.nan)
    if pct:
        counts = np.sum(valid, axis=1, keepdims=True)
        ranks = np.where(valid & (counts > 0), ranks / np.where(counts > 0, counts, 1.0), np.nan)
    return ranks


def fast_cs_industry_rank(
    arr: np.ndarray,
    mask: np.ndarray,
    ind_codes: np.ndarray,
    n_ind: int,
    *,
    min_obs: int = 5,
) -> np.ndarray:
    """Cross-sectional percentile rank computed strictly within each industry per date."""
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    for g in range(n_ind):
        cols = np.flatnonzero(ind_codes == g)
        if len(cols) < min_obs:
            continue
        sub = arr[:, cols]
        sub_m = mask[:, cols] & np.isfinite(sub)
        rk = fast_cs_rank(sub, mask=sub_m, pct=True)
        cnt = np.sum(sub_m, axis=1, keepdims=True)
        out[:, cols] = np.where(cnt >= min_obs, rk, np.nan)
    return out


def fast_rowwise_corr(x: np.ndarray, y: np.ndarray, *, min_obs: int = 20) -> np.ndarray:
    """Vectorized row-wise Pearson correlation ignoring pairwise NaNs."""
    valid = np.isfinite(x) & np.isfinite(y)
    cnt = np.sum(valid, axis=1)
    active = cnt >= min_obs
    out = np.full(x.shape[0], np.nan, dtype=np.float64)
    if not np.any(active):
        return out
    xv = np.where(valid[active], x[active], 0.0)
    yv = np.where(valid[active], y[active], 0.0)
    n = cnt[active].astype(np.float64)
    mx = np.sum(xv, axis=1, keepdims=True) / n[:, None]
    my = np.sum(yv, axis=1, keepdims=True) / n[:, None]
    xc = np.where(valid[active], xv - mx, 0.0)
    yc = np.where(valid[active], yv - my, 0.0)
    num = np.sum(xc * yc, axis=1)
    den = np.sqrt(np.sum(xc * xc, axis=1) * np.sum(yc * yc, axis=1))
    out[active] = np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), np.nan)
    return out


def rolling_mean(arr: np.ndarray, window: int, min_p: int | None = None) -> np.ndarray:
    mp = max(window // 2, 1) if min_p is None else min_p
    return pd.DataFrame(arr).rolling(window, min_periods=mp).mean().to_numpy(dtype=np.float64)


def rolling_std(arr: np.ndarray, window: int, min_p: int | None = None) -> np.ndarray:
    mp = max(window // 2, 2) if min_p is None else min_p
    return pd.DataFrame(arr).rolling(window, min_periods=mp).std().to_numpy(dtype=np.float64)


def rolling_sum(arr: np.ndarray, window: int, min_p: int | None = None) -> np.ndarray:
    mp = max(window // 2, 1) if min_p is None else min_p
    return pd.DataFrame(arr).rolling(window, min_periods=mp).sum().to_numpy(dtype=np.float64)


def rolling_max(arr: np.ndarray, window: int, min_p: int | None = None) -> np.ndarray:
    mp = max(window // 2, 1) if min_p is None else min_p
    return pd.DataFrame(arr).rolling(window, min_periods=mp).max().to_numpy(dtype=np.float64)


def rolling_min(arr: np.ndarray, window: int, min_p: int | None = None) -> np.ndarray:
    mp = max(window // 2, 1) if min_p is None else min_p
    return pd.DataFrame(arr).rolling(window, min_periods=mp).min().to_numpy(dtype=np.float64)


def rolling_corr(a: np.ndarray, b: np.ndarray, window: int, min_p: int = 12) -> np.ndarray:
    valid = np.isfinite(a) & np.isfinite(b)
    aa = np.where(valid, a, np.nan)
    bb = np.where(valid, b, np.nan)
    df_a = pd.DataFrame(aa)
    df_b = pd.DataFrame(bb)
    cnt = df_a.rolling(window, min_periods=min_p).count().to_numpy()
    ma = df_a.rolling(window, min_periods=min_p).mean().to_numpy()
    mb = df_b.rolling(window, min_periods=min_p).mean().to_numpy()
    del df_a, df_b
    mab = pd.DataFrame(aa * bb).rolling(window, min_periods=min_p).mean().to_numpy()
    va = pd.DataFrame(aa * aa).rolling(window, min_periods=min_p).mean().to_numpy() - ma * ma
    del aa
    vb = pd.DataFrame(bb * bb).rolling(window, min_periods=min_p).mean().to_numpy() - mb * mb
    del bb
    cov = mab - ma * mb
    del mab, ma, mb
    den = np.sqrt(np.maximum(va, 0.0) * np.maximum(vb, 0.0))
    del va, vb
    ok = (cnt >= min_p) & (den > 1e-12)
    return np.where(ok, cov / np.where(ok, den, 1.0), np.nan)


def rolling_skew_fast(arr: np.ndarray, window: int, min_p: int | None = None) -> np.ndarray:
    mp = max(window // 2, 5) if min_p is None else min_p
    m1 = pd.DataFrame(arr).rolling(window, min_periods=mp).mean().to_numpy(dtype=np.float64)
    a2 = arr * arr
    m2 = pd.DataFrame(a2).rolling(window, min_periods=mp).mean().to_numpy(dtype=np.float64)
    m3 = pd.DataFrame(a2 * arr).rolling(window, min_periods=mp).mean().to_numpy(dtype=np.float64)
    del a2
    var = np.maximum(m2 - m1 * m1, 0.0)
    mu3 = m3 - 3.0 * m1 * m2 + 2.0 * (m1**3)
    del m1, m2, m3
    den = var**1.5
    del var
    return np.where(np.isfinite(mu3) & (den > 1e-12), mu3 / np.where(den > 1e-12, den, 1.0), np.nan)


def rolling_ideal_reversal(ret_a: np.ndarray, turn_a: np.ndarray, window: int = 20) -> np.ndarray:
    """Ideal reversal: return sum on low-turnover half minus return sum on high-turnover half."""
    n_t, n_s = ret_a.shape
    out = np.full((n_t, n_s), np.nan, dtype=np.float64)
    if n_t < window:
        return out
    r32 = ret_a.astype(np.float32)
    t32 = turn_a.astype(np.float32)
    chunk = 500
    half = window // 2
    for c0 in range(0, n_s, chunk):
        c1 = min(c0 + chunk, n_s)
        rw = sliding_window_view(r32[:, c0:c1], window_shape=window, axis=0)
        tw = sliding_window_view(t32[:, c0:c1], window_shape=window, axis=0)
        ok = np.isfinite(rw) & np.isfinite(tw)
        cnt = np.sum(ok, axis=2)
        tw_safe = np.where(ok, tw, np.float32(1e12))
        order = np.argsort(tw_safe, axis=2)
        rw_sorted = np.take_along_axis(np.where(ok, rw, np.float32(0.0)), order, axis=2)
        low_sum = np.sum(rw_sorted[:, :, :half], axis=2)
        high_sum = np.sum(rw_sorted[:, :, half:], axis=2)
        out[window - 1 :, c0:c1] = np.where(cnt >= int(window * 0.7), low_sum - high_sum, np.nan)
    return out


def compute_rolling_argmax_recency(arr: np.ndarray, window: int = 20) -> np.ndarray:
    """Normalized days elapsed since rolling window maximum (0 = today, 1 = window - 1 days ago)."""
    if window < 2:
        raise ValueError("window must be at least 2")
    n_t, n_s = arr.shape
    out = np.full((n_t, n_s), np.nan, dtype=np.float32)
    for t in range(window - 1, n_t):
        w_arr = arr[t - window + 1 : t + 1]
        valid = np.isfinite(w_arr)
        ok = np.sum(valid, axis=0) >= 10
        if not np.any(ok):
            continue
        sub = np.where(valid[:, ok], w_arr[:, ok], -1e30)
        idx_max = np.argmax(sub, axis=0)
        out[t, ok] = ((window - 1 - idx_max) / float(window - 1)).astype(np.float32)
    return out


def compute_core_valuation_factors(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Compute point-in-time valuation yields and implied 120d revenue growth."""
    total_mv = d["val_total_mv"].astype(np.float64)
    pe_ttm = d["val_pe_ttm"].astype(np.float64)
    pb = d["val_pb"].astype(np.float64)
    ps = d["val_ps"].astype(np.float64)
    pcf = d["val_pcf"].astype(np.float64)

    ep_ttm = np.where(
        np.isfinite(pe_ttm) & (np.abs(pe_ttm) > 1e-4),
        1.0 / np.where(np.abs(pe_ttm) > 1e-4, pe_ttm, 1.0),
        np.nan,
    )
    bp = np.where(np.isfinite(pb) & (pb > 1e-4), 1.0 / np.where(pb > 1e-4, pb, 1.0), np.nan)
    cfp = np.where(
        np.isfinite(pcf) & (np.abs(pcf) > 1e-4),
        1.0 / np.where(np.abs(pcf) > 1e-4, pcf, 1.0),
        np.nan,
    )
    sp = np.where(np.isfinite(ps) & (ps > 1e-4), 1.0 / np.where(ps > 1e-4, ps, 1.0), np.nan)

    imp_rev = np.where(np.isfinite(total_mv) & (total_mv > 0.0) & np.isfinite(sp), total_mv * sp, np.nan)
    imp_rev_120 = ts_shift(imp_rev, 120)
    pit_rev_g120 = np.where(
        np.isfinite(imp_rev) & (imp_rev > 0.0) & np.isfinite(imp_rev_120) & (imp_rev_120 > 0.0),
        np.log(imp_rev / np.where(imp_rev_120 > 0.0, imp_rev_120, 1.0)),
        np.nan,
    )
    return {
        "val_ep_ttm": ep_ttm,
        "val_bp": bp,
        "val_sp": sp,
        "val_cfp": cfp,
        "val_pit_rev_g120": pit_rev_g120,
    }


def compute_price_volume_base_factors(d: dict[str, np.ndarray], base_mask: np.ndarray) -> dict[str, np.ndarray]:
    """Compute core causal OHLCV and turnover microstructure factors."""
    open_p = d["open"].astype(np.float64)
    high_p = d["high"].astype(np.float64)
    low_p = d["low"].astype(np.float64)
    close_p = d["close"].astype(np.float64)
    vol_p = d["volume"].astype(np.float64)
    amt_p = d["amount"].astype(np.float64)
    ret = d["returns"].astype(np.float64)
    turn = d["turnover_rate"].astype(np.float64)
    traded = d["traded"].astype(bool)
    sw_l1 = d["sw_l1"]

    ret_a = np.where(traded, ret, np.nan)
    turn_a = np.where(traded & np.isfinite(turn) & (turn > 0.0), turn, np.nan)
    amt_a = np.where(traded & np.isfinite(amt_p) & (amt_p > 0.0), amt_p, np.nan)
    vol_a = np.where(traded & np.isfinite(vol_p) & (vol_p > 0.0), vol_p, np.nan)

    prev_c = ts_shift(close_p, 1)
    valid_oc = traded & (open_p > 0.0) & (close_p > 0.0)
    intraday = np.where(
        valid_oc,
        np.log(np.where(valid_oc, close_p, 1.0) / np.where(valid_oc, open_p, 1.0)),
        np.nan,
    )
    valid_on = traded & (open_p > 0.0) & np.isfinite(prev_c) & (prev_c > 0.0)
    overnight = np.where(
        valid_on,
        np.log(np.where(valid_on, open_p, 1.0) / np.where(valid_on, prev_c, 1.0)),
        np.nan,
    )

    hl = np.where(traded & (high_p > low_p) & (low_p > 0.0), high_p - low_p, np.nan)
    close_loc = np.where(np.isfinite(hl), (close_p - low_p) / np.where(np.isfinite(hl), hl, 1.0), np.nan)
    log_hl = np.where(
        traded & (high_p > 0.0) & (low_p > 0.0) & (high_p >= low_p),
        np.log(np.where(high_p > 0, high_p, 1.0) / np.where(low_p > 0, low_p, 1.0)),
        np.nan,
    )
    hl_pct = np.where(
        traded & (low_p > 0.0) & (high_p >= low_p),
        high_p / np.where(low_p > 0, low_p, 1.0) - 1.0,
        np.nan,
    )

    # Adjustment-invariant daily VWAP-vs-Close drift (drops ex-div/split jumps)
    raw_vwap = np.where((amt_a > 0.0) & (vol_a > 0.0), amt_a / np.where(vol_a > 0.0, vol_a, 1.0), np.nan)
    prev_vwap = ts_shift(raw_vwap, 1)
    vwap_ret = np.where(
        (raw_vwap > 0.0) & (prev_vwap > 0.0),
        np.log(np.where(raw_vwap > 0, raw_vwap, 1.0) / np.where(prev_vwap > 0, prev_vwap, 1.0)),
        np.nan,
    )
    close_log_ret = np.where(
        (close_p > 0.0) & (prev_c > 0.0),
        np.log(np.where(close_p > 0, close_p, 1.0) / np.where(prev_c > 0, prev_c, 1.0)),
        np.nan,
    )
    vwap_drift = close_log_ret - vwap_ret
    vwap_drift = np.where(np.isfinite(vwap_drift) & (np.abs(vwap_drift) < 0.12), vwap_drift, np.nan)

    ret_5d = close_p / np.where(ts_shift(close_p, 5) > 0, ts_shift(close_p, 5), np.nan) - 1.0
    ret_10d = close_p / np.where(ts_shift(close_p, 10) > 0, ts_shift(close_p, 10), np.nan) - 1.0

    # Industry-demeaned short-horizon returns (Shenwan L1)
    ind_rel_5 = np.full_like(ret_5d, np.nan)
    ind_rel_10 = np.full_like(ret_10d, np.nan)
    groups = np.where(sw_l1 == "", "_OTHER", sw_l1)
    for g in pd.unique(groups):
        cols = groups == g
        mg = base_mask[:, cols]
        for r_src, r_dst in [(ret_5d, ind_rel_5), (ret_10d, ind_rel_10)]:
            sub = r_src[:, cols]
            ok = mg & np.isfinite(sub)
            cnt = np.sum(ok, axis=1, keepdims=True)
            mu = np.sum(np.where(ok, sub, 0.0), axis=1, keepdims=True) / np.where(cnt > 0, cnt, 1.0)
            r_dst[:, cols] = np.where(ok, sub - mu, np.nan)

    turn_m5 = rolling_mean(turn_a, 5, min_p=3)
    turn_m20 = rolling_mean(turn_a, 20, min_p=10)
    turn_s20 = rolling_std(turn_a, 20, min_p=10)
    rel_turn = np.where(turn_m20 > 0, turn_a / np.where(turn_m20 > 0, turn_m20, 1.0), np.nan)
    log_vol = np.where(vol_a > 0, np.log(np.where(vol_a > 0, vol_a, 1.0)), np.nan)
    d_log_vol = log_vol - ts_shift(log_vol, 1)

    f: dict[str, np.ndarray] = {}

    intra_5 = rolling_sum(intraday, 5, min_p=3)
    intra_20 = rolling_sum(intraday, 20, min_p=10)
    over_5 = rolling_sum(overnight, 5, min_p=3)
    over_20 = rolling_sum(overnight, 20, min_p=10)
    f["neg_intra_5d"] = -intra_5
    f["neg_intra_20d"] = -intra_20
    f["over_minus_intra_5d"] = over_5 - intra_5
    f["over_minus_intra_20d"] = over_20 - intra_20

    f["neg_close_loc_5d"] = -rolling_mean(close_loc, 5, min_p=3)
    f["neg_vwap_drift_5d"] = -rolling_sum(vwap_drift, 5, min_p=3)
    hi_20 = rolling_max(high_p, 20, min_p=10)
    lo_20 = rolling_min(low_p, 20, min_p=10)
    f["neg_dist_hi20"] = -(close_p / np.where(hi_20 > 0, hi_20, np.nan) - 1.0)
    f["neg_dist_lo20"] = -(close_p / np.where(lo_20 > 0, lo_20, np.nan) - 1.0)

    f["ideal_rev_20d"] = rolling_ideal_reversal(ret_a, turn_a, window=20)
    f["vol_w_rev_20d"] = -rolling_mean(ret_a * rel_turn, 20, min_p=10)
    f["neg_pv_corr_10d"] = -rolling_corr(close_p, turn_a, 10, min_p=6)
    f["neg_pv_corr_20d"] = -rolling_corr(close_p, turn_a, 20, min_p=12)
    f["neg_ret_dvol_corr_20d"] = -rolling_corr(ret_a, d_log_vol, 20, min_p=12)
    f["neg_abn_turn_5_20"] = -np.log(
        np.where((turn_m5 > 0) & (turn_m20 > 0), turn_m5 / np.where(turn_m20 > 0, turn_m20, 1.0), np.nan)
    )
    f["neg_turn_cv_20d"] = -np.where(turn_m20 > 1e-8, turn_s20 / np.where(turn_m20 > 1e-8, turn_m20, 1.0), np.nan)
    f["neg_log_turn_20d"] = -np.log(np.where(turn_m20 > 0, turn_m20, np.nan))

    up_turn = np.where(ret_a > 0, turn_a, 0.0)
    dn_turn = np.where(ret_a < 0, turn_a, 0.0)
    up_cnt = rolling_sum((ret_a > 0).astype(np.float64), 20, min_p=10)
    dn_cnt = rolling_sum((ret_a < 0).astype(np.float64), 20, min_p=10)
    up_avg = rolling_sum(up_turn, 20, min_p=10) / np.maximum(up_cnt, 1.0)
    dn_avg = rolling_sum(dn_turn, 20, min_p=10) / np.maximum(dn_cnt, 1.0)
    f["dn_minus_up_turn_20d"] = np.where(
        (up_avg > 0) & (dn_avg > 0),
        np.log(np.where(dn_avg > 0, dn_avg, 1.0) / np.where(up_avg > 0, up_avg, 1.0)),
        np.nan,
    )

    f["neg_parkinson_10d"] = -rolling_mean(log_hl, 10, min_p=5)
    f["neg_vol_of_vol_20d"] = -rolling_std(hl_pct, 20, min_p=10)

    vol20 = rolling_std(ret_a, 20, min_p=12)
    mkt_ret = safe_row_mean(ret_a, base_mask)[:, None]
    mkt_b = np.broadcast_to(mkt_ret, ret_a.shape)
    corr_m = rolling_corr(ret_a, mkt_b, 20, min_p=12)
    m_std = rolling_std(mkt_b, 20, min_p=12)
    beta_m = np.where(m_std > 1e-8, corr_m * vol20 / np.where(m_std > 1e-8, m_std, 1.0), 1.0)
    f["neg_ivol_20d"] = -rolling_std(ret_a - beta_m * mkt_b, 20, min_p=12)
    f["neg_skew_60d"] = -rolling_skew_fast(ret_a, 60, min_p=30)

    up_sq = rolling_mean(np.where(ret_a > 0, ret_a * ret_a, 0.0), 20, min_p=10)
    dn_sq = rolling_mean(np.where(ret_a < 0, ret_a * ret_a, 0.0), 20, min_p=10)
    f["dn_minus_up_vol_20d"] = np.sqrt(np.maximum(dn_sq, 0.0)) - np.sqrt(np.maximum(up_sq, 0.0))

    f["neg_ind_rel_5d"] = -ind_rel_5
    f["neg_ind_rel_10d"] = -ind_rel_10
    amihud = np.where(amt_a > 0, np.abs(ret_a) / (amt_a / 1e8), np.nan)
    ami_m20 = rolling_mean(amihud, 20, min_p=10)
    f["log_amihud_20d"] = np.log(np.where(ami_m20 > 0, ami_m20, np.nan))

    circ_mv = d["val_circ_mv"].astype(np.float64)
    f["neg_log_circ_mv"] = -np.log(np.where(circ_mv > 0, circ_mv, np.nan))
    return f


def compute_price_volume_trend_factors(d: dict[str, np.ndarray], base_mask: np.ndarray) -> dict[str, np.ndarray]:
    """Compute moving-average trend structure, lottery MAX, win-rate, and industry momentum features."""
    close_p = d["close"].astype(np.float64)
    ret = d["returns"].astype(np.float64)
    turn = d["turnover_rate"].astype(np.float64)
    amt = d["amount"].astype(np.float64)
    traded = d["traded"].astype(bool)
    sw_l1 = d["sw_l1"]

    n_t, n_s = close_p.shape
    ret_a = np.where(traded, ret, np.nan)
    turn_a = np.where(traded & (turn > 0), turn, np.nan)
    amt_a = np.where(traded & (amt > 0), amt, np.nan)

    ma5 = rolling_mean(close_p, 5, min_p=3)
    ma20 = rolling_mean(close_p, 20, min_p=10)
    ma60 = rolling_mean(close_p, 60, min_p=30)

    extra: dict[str, np.ndarray] = {}
    extra["c_div_ma20"] = close_p / np.where(ma20 > 0, ma20, np.nan) - 1.0
    extra["c_div_ma60"] = close_p / np.where(ma60 > 0, ma60, np.nan) - 1.0
    extra["ma5_div_ma20"] = ma5 / np.where(ma20 > 0, ma20, np.nan) - 1.0

    extra["neg_max_ret_20d"] = -rolling_max(ret_a, 20, min_p=10)
    extra["win_rate_20d"] = rolling_mean((ret_a > 0).astype(np.float64), 20, min_p=10)

    t5 = rolling_mean(turn_a, 5, min_p=3)
    t60 = rolling_mean(turn_a, 60, min_p=30)
    extra["neg_turn_5_60"] = -np.log(np.where((t5 > 0) & (t60 > 0), t5 / np.where(t60 > 0, t60, 1.0), np.nan))

    # Shenwan L1 industry momentum gated by MA20 with anti-crowding penalty
    valid_inds = [g for g in pd.unique(sw_l1) if g != ""]
    ind_to_idx = {g: i for i, g in enumerate(valid_inds)}
    stock_ind_idx = np.array([ind_to_idx.get(str(g), -1) for g in sw_l1], dtype=np.int64)
    n_ind = len(valid_inds)
    ind_ret = np.zeros((n_t, n_ind), dtype=np.float64)
    ind_amt = np.zeros((n_t, n_ind), dtype=np.float64)
    for j in range(n_ind):
        cols = stock_ind_idx == j
        ind_ret[:, j] = safe_row_mean(ret_a[:, cols], base_mask[:, cols])
        ind_amt[:, j] = np.nansum(np.where(base_mask[:, cols], amt_a[:, cols], 0.0), axis=1)

    ind_nav = np.cumprod(1.0 + ind_ret, axis=0)
    ind_ma20 = rolling_mean(ind_nav, 20, min_p=15)
    ind_m20 = ind_nav / np.where(ts_shift(ind_nav, 20) > 0, ts_shift(ind_nav, 20), np.nan) - 1.0
    ind_m60 = ind_nav / np.where(ts_shift(ind_nav, 60) > 0, ts_shift(ind_nav, 60), np.nan) - 1.0
    ind_v20 = rolling_std(ind_ret, 20, min_p=10)
    ind_amt_share = ind_amt / np.maximum(np.sum(ind_amt, axis=1, keepdims=True), 1.0)
    crowd_z = (
        rolling_mean(ind_amt_share, 5, min_p=3) - rolling_mean(ind_amt_share, 120, min_p=40)
    ) / np.maximum(rolling_std(ind_amt_share, 120, min_p=40), 1e-4)
    ind_mom = fast_cs_rank((ind_m20 + 0.5 * ind_m60) / np.maximum(ind_v20, 0.008), pct=True) - np.where(
        np.isfinite(crowd_z) & (crowd_z > 2.2), 0.30, 0.0
    )
    ind_gated = np.where(ind_nav > ind_ma20, ind_mom, 0.5 * np.minimum(ind_mom, 0.5))

    s_ind_mom = np.full((n_t, n_s), 0.5, dtype=np.float64)
    for j in range(n_ind):
        cols = stock_ind_idx == j
        s_ind_mom[:, cols] = np.where(np.isfinite(ind_gated[:, j : j + 1]), ind_gated[:, j : j + 1], 0.5)
    extra["pv_ind_mom_gated"] = s_ind_mom
    return extra


def compute_price_volume_microstructure_factors(
    d: dict[str, np.ndarray],
    base_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute attention-cooling, downside-risk, range-position, and intraday-efficiency factors."""
    open_p = d["open"].astype(np.float64)
    high_p = d["high"].astype(np.float64)
    low_p = d["low"].astype(np.float64)
    close_p = d["close"].astype(np.float64)
    amt_p = d["amount"].astype(np.float64)
    ret = d["returns"].astype(np.float64)
    turn = d["turnover_rate"].astype(np.float64)
    traded = d["traded"].astype(bool)
    sw_l1 = d["sw_l1"]

    ret_a = np.where(traded & np.isfinite(ret), ret, np.nan)
    turn_a = np.where(traded & np.isfinite(turn) & (turn > 0.0), turn, np.nan)
    amt_a = np.where(traded & np.isfinite(amt_p) & (amt_p > 0.0), amt_p, np.nan)

    f: dict[str, np.ndarray] = {}

    # Downside dollar-volume share
    down_amt = np.where(
        np.isfinite(amt_a) & np.isfinite(ret_a) & (ret_a < 0.0),
        amt_a,
        np.where(np.isfinite(amt_a), 0.0, np.nan),
    )
    sum_amt_20 = rolling_sum(amt_a, 20, min_p=10)
    sum_down_20 = rolling_sum(down_amt, 20, min_p=10)
    f["down_amt_share_20d"] = np.where(
        sum_amt_20 > 0, sum_down_20 / np.where(sum_amt_20 > 0, sum_amt_20, 1.0), np.nan
    )

    # Downside semi-volatility
    dn_ret_sq = np.where(np.isfinite(ret_a), np.minimum(ret_a, 0.0) ** 2, np.nan)
    f["neg_downside_vol_20d"] = -np.sqrt(np.maximum(rolling_mean(dn_ret_sq, 20, min_p=10), 0.0))

    # Volatility-normalized 20d reversal
    vol_20 = rolling_std(ret_a, 20, min_p=10)
    ret_20 = close_p / np.where(ts_shift(close_p, 20) > 0, ts_shift(close_p, 20), np.nan) - 1.0
    ret_60 = close_p / np.where(ts_shift(close_p, 60) > 0, ts_shift(close_p, 60), np.nan) - 1.0
    vol_safe = np.where(np.isfinite(vol_20) & (vol_20 > 0.005), vol_20, np.nan)
    f["vol_adj_rev_20d"] = np.clip(-ret_20 / (vol_safe * np.sqrt(20.0)), -6.0, 6.0)

    # 60d industry-relative reversal
    ind_rel_60 = np.full_like(ret_60, np.nan)
    groups = np.where(sw_l1 == "", "_OTHER", sw_l1)
    for g in pd.unique(groups):
        cols = groups == g
        mg = base_mask[:, cols]
        sub = ret_60[:, cols]
        ok = mg & np.isfinite(sub)
        cnt = np.sum(ok, axis=1, keepdims=True)
        mu = np.sum(np.where(ok, sub, 0.0), axis=1, keepdims=True) / np.where(cnt > 0, cnt, 1.0)
        ind_rel_60[:, cols] = np.where(ok, sub - mu, np.nan)
    f["neg_ind_rel_60d"] = -ind_rel_60

    # Attention cooling / mania decay recency
    f["days_since_hi20"] = compute_rolling_argmax_recency(np.where(traded & (high_p > 0), high_p, np.nan), window=20)
    f["days_since_maxturn20"] = compute_rolling_argmax_recency(turn_a, window=20)

    # 60d range position
    hi_60 = rolling_max(np.where(traded & (high_p > 0), high_p, np.nan), 60, min_p=30)
    lo_60 = rolling_min(np.where(traded & (low_p > 0), low_p, np.nan), 60, min_p=30)
    rng_60 = hi_60 - lo_60
    f["neg_pos_in_60d_range"] = -np.where(
        rng_60 > 0, (close_p - lo_60) / np.where(rng_60 > 0, rng_60, 1.0), np.nan
    )

    # Intraday open-close vs high-low efficiency
    valid_hl = traded & (high_p > low_p) & (low_p > 0) & (open_p > 0) & (close_p > 0)
    eff_day = np.where(valid_hl, (close_p - open_p) / np.where(valid_hl, high_p - low_p, 1.0), np.nan)
    f["neg_intraday_eff_10d"] = -rolling_mean(eff_day, 10, min_p=5)
    return f


@dataclass(frozen=True)
class PackedFeatureMatrix:
    """Low-RAM CSR-packed feature matrix storing only active mask cells (4x smaller than dense 3D)."""

    values: np.ndarray
    offsets: np.ndarray
    row_t: np.ndarray
    col_s: np.ndarray
    shape_ts: tuple[int, int]
    feature_names: tuple[str, ...]

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.shape_ts[0], self.shape_ts[1], int(self.values.shape[1]))

    @property
    def nbytes(self) -> int:
        return int(self.values.nbytes + self.offsets.nbytes + self.row_t.nbytes + self.col_s.nbytes)


def _populate_smallcap_features(
    write_col,
    panel_data: dict[str, np.ndarray],
    hetero_data: dict[str, np.ndarray],
    hetero_extra_data: dict[str, np.ndarray],
    base_mask: np.ndarray,
    sc40_mask: np.ndarray,
    pv_mv: np.ndarray,
    *,
    feature_set: str = "core",
    include_legacy_pit_bp_calc: bool = False,
) -> None:
    """Compute staged causal features and invoke `write_col(col_idx, arr2d, rank_cs=...)`."""
    n_t, n_s = base_mask.shape
    pv_idx = {fn: j for j, fn in enumerate(PRICE_VOLUME_BASE_FEATURES)}

    # Stage 1a: core price-volume factors (26), written and freed before trend factors
    d_pv = dict(panel_data)
    d_pv["val_circ_mv"] = pv_mv
    f_base = compute_price_volume_base_factors(d_pv, base_mask)
    for fn in list(f_base):
        write_col(pv_idx[fn], f_base.pop(fn), rank_cs=True)
    del f_base
    gc.collect()

    # Stage 1b: trend and industry-momentum factors (7)
    f_trend = compute_price_volume_trend_factors(d_pv, base_mask)
    for fn in list(f_trend):
        write_col(pv_idx[fn], f_trend.pop(fn), rank_cs=True)
    del f_trend
    gc.collect()

    # Stage 2: microstructure cooling and downside-risk features (8)
    f_micro = compute_price_volume_microstructure_factors(d_pv, base_mask)
    for j, fn in enumerate(PRICE_VOLUME_MICROSTRUCTURE_FEATURES):
        arr = f_micro.pop(fn).astype(np.float64)
        write_col(52 + j, arr, rank_cs=True)
        del arr
    del f_micro, d_pv
    gc.collect()

    # Stage 3: point-in-time valuation, financials, shareholder concentration, and forecasts (19)
    val_map = compute_core_valuation_factors(panel_data)
    sparse_set = set(EARNINGS_FORECAST_SPARSE_FEATURES)
    for j, fn in enumerate(FUNDAMENTAL_BASE_FEATURES):
        arr = val_map.pop(fn) if fn in val_map else hetero_data[fn].astype(np.float64)
        write_col(33 + j, arr, rank_cs=(fn not in sparse_set))
        del arr
    del val_map
    gc.collect()

    # Stage 4: point-in-time revenue acceleration, computed yields, and chip acceleration (4)
    total_mv = panel_data["val_total_mv"].astype(np.float64)
    mv_safe = np.where(
        np.isfinite(total_mv) & (total_mv > 1e8),
        total_mv,
        np.where(np.isfinite(pv_mv) & (pv_mv > 1e8), pv_mv, np.nan),
    )
    del total_mv
    pit_extra_map = {
        "pit_rev_accel": hetero_extra_data["pit_rev_accel"].astype(np.float64),
        "pit_sp_calc": np.clip(hetero_extra_data["pit_ann_rev"].astype(np.float64) / mv_safe, 0.0, 5.0),
        "pit_ep_calc": np.clip(hetero_extra_data["pit_ann_np"].astype(np.float64) / mv_safe, -0.5, 0.5),
        "gdhs_chip_accel": hetero_extra_data["gdhs_chip_accel"].astype(np.float64),
    }
    del mv_safe
    for j, fn in enumerate(FUNDAMENTAL_ACCEL_FEATURES):
        arr = pit_extra_map.pop(fn)
        write_col(60 + j, arr, rank_cs=True)
        del arr
    del pit_extra_map
    gc.collect()

    if feature_set == "core":
        return

    # Stage 5: 20 validated qfq-invariant real-world features (within-industry ranks, QoQ growth,
    # contrarian Dragon-Tiger mania, IPO age, turnover spikes, and amount stability)
    ext_list = list(EXTENDED_REALWORLD_FEATURES)
    if include_legacy_pit_bp_calc:
        ext_list.append(LEGACY_LEAKY_PIT_BP_FEATURE)
    ext_idx = {fn: 64 + j for j, fn in enumerate(ext_list)}
    sw_l1 = panel_data["sw_l1"]
    uniq_ind, ind_codes = np.unique(np.where(sw_l1 == "", "_OTHER", sw_l1), return_inverse=True)
    n_ind = len(uniq_ind)

    def _put_ext(fn: str, arr: np.ndarray, *, rank_cs: bool = True) -> None:
        write_col(ext_idx[fn], arr if rank_cs else np.where(sc40_mask, arr, np.nan), rank_cs=rank_cs)

    # 5a. Within-industry valuation yields, inv_peg, listing age, and board indicator
    val_map2 = compute_core_valuation_factors(panel_data)
    _put_ext("ind_rel_val_bp", fast_cs_industry_rank(val_map2["val_bp"], sc40_mask, ind_codes, n_ind), rank_cs=False)
    _put_ext("ind_rel_val_sp", fast_cs_industry_rank(val_map2["val_sp"], sc40_mask, ind_codes, n_ind), rank_cs=False)
    _put_ext("ind_rel_val_ep", fast_cs_industry_rank(val_map2["val_ep_ttm"], sc40_mask, ind_codes, n_ind), rank_cs=False)
    del val_map2

    if "val_peg" in panel_data:
        peg = panel_data["val_peg"].astype(np.float64)
        inv_peg = np.where(
            np.isfinite(peg) & (peg > 0.05) & (peg < 20.0),
            1.0 / np.where(peg > 0.05, peg, 1.0),
            np.nan,
        )
        del peg
    else:
        inv_peg = np.full((n_t, n_s), np.nan, dtype=np.float64)
    _put_ext("inv_peg", inv_peg, rank_cs=True)
    del inv_peg

    if "days_since_ipo" in panel_data:
        ipo = panel_data["days_since_ipo"].astype(np.float64)
        _put_ext("log_days_since_ipo", np.log(np.maximum(ipo, 1.0)), rank_cs=True)
        del ipo
    else:
        _put_ext("log_days_since_ipo", np.full((n_t, n_s), np.nan, dtype=np.float64), rank_cs=False)

    if "board" in panel_data:
        is_main = np.broadcast_to((panel_data["board"] == "main").astype(np.float64)[None, :], (n_t, n_s))
    else:
        is_main = np.ones((n_t, n_s), dtype=np.float64)
    _put_ext("is_main_board", is_main, rank_cs=False)
    del is_main
    gc.collect()

    # 5b. Within-industry volatility/turnover, turnover spike penalty, and amount stability
    traded = panel_data["traded"].astype(bool)
    ret_a = np.where(traded & np.isfinite(panel_data["returns"]), panel_data["returns"].astype(np.float64), np.nan)
    vol20 = rolling_std(ret_a, 20, min_p=10)
    _put_ext("ind_rel_neg_vol_20d", fast_cs_industry_rank(-vol20, sc40_mask, ind_codes, n_ind), rank_cs=False)
    del ret_a, vol20

    turn_raw = panel_data["turnover_rate"].astype(np.float64)
    turn_a = np.where(traded & np.isfinite(turn_raw) & (turn_raw > 0.0), turn_raw, np.nan)
    del turn_raw
    turn_m20 = rolling_mean(turn_a, 20, min_p=10)
    _put_ext("ind_rel_neg_turn_20d", fast_cs_industry_rank(-turn_m20, sc40_mask, ind_codes, n_ind), rank_cs=False)
    turn_m60 = rolling_mean(turn_a, 60, min_p=30)
    turn_max20 = rolling_max(turn_a, 20, min_p=10)
    neg_turn_spike = -np.log(
        np.where((turn_max20 > 0.0) & (turn_m60 > 0.0), turn_max20 / np.where(turn_m60 > 0.0, turn_m60, 1.0), np.nan)
    )
    _put_ext("neg_turn_spike_20_60", neg_turn_spike, rank_cs=True)
    del turn_a, turn_m20, turn_m60, turn_max20, neg_turn_spike

    amt_raw = panel_data["amount"].astype(np.float64)
    log_amt = np.where(
        traded & np.isfinite(amt_raw) & (amt_raw > 0.0),
        np.log(np.where(amt_raw > 0.0, amt_raw, 1.0)),
        np.nan,
    )
    del amt_raw
    _put_ext("amt_stability_20d", -rolling_std(log_amt, 20, min_p=10), rank_cs=True)
    del log_amt
    gc.collect()

    # 5c. Unused PIT fundamental growth, profitability streak, cash conversion, and contrarian LHB mania
    def _opt_arr(store: dict[str, np.ndarray], key: str) -> np.ndarray:
        return store[key].astype(np.float64) if key in store else np.full((n_t, n_s), np.nan, dtype=np.float64)

    _put_ext(
        "ind_rel_pit_roe_ann",
        fast_cs_industry_rank(_opt_arr(hetero_data, "pit_roe_ann"), sc40_mask, ind_codes, n_ind),
        rank_cs=False,
    )
    _put_ext("pit_np_yoy", _opt_arr(hetero_data, "pit_np_yoy"), rank_cs=True)
    _put_ext("pit_np_qoq", _opt_arr(hetero_data, "pit_np_qoq"), rank_cs=True)
    _put_ext("pit_rev_qoq", _opt_arr(hetero_data, "pit_rev_qoq"), rank_cs=True)

    lhb_i20 = _opt_arr(hetero_data, "lhb_inst_net_20d")
    lhb_hm20 = _opt_arr(hetero_data, "lhb_neg_hotmoney_20d")
    _put_ext("neg_lhb_inst_20d", -lhb_i20, rank_cs=True)
    if "lhb_inst_net_20d" in hetero_data or "lhb_neg_hotmoney_20d" in hetero_data:
        neg_lhb_heat = -(np.abs(np.nan_to_num(lhb_i20, nan=0.0)) + np.abs(np.nan_to_num(lhb_hm20, nan=0.0)))
        _put_ext("neg_lhb_total_heat_20d", neg_lhb_heat, rank_cs=True)
        del neg_lhb_heat
    else:
        _put_ext("neg_lhb_total_heat_20d", np.full((n_t, n_s), np.nan, dtype=np.float64), rank_cs=False)
    del lhb_i20, lhb_hm20

    if include_legacy_pit_bp_calc:
        close_p = panel_data["close"].astype(np.float64)
        bvps = _opt_arr(hetero_extra_data, "pit_bvps")
        pit_bp = np.where((bvps > 0.0) & (close_p > 0.0), bvps / np.where(close_p > 0.0, close_p, 1.0), np.nan)
        _put_ext(LEGACY_LEAKY_PIT_BP_FEATURE, pit_bp, rank_cs=True)
        del close_p, bvps, pit_bp

    cash_conv = _opt_arr(hetero_extra_data, "pit_cash_conv")
    _put_ext("pit_cash_conv", cash_conv, rank_cs=True)
    _put_ext("ind_rel_pit_cash_conv", fast_cs_industry_rank(cash_conv, sc40_mask, ind_codes, n_ind), rank_cs=False)
    del cash_conv

    _put_ext("pit_npm_chg_yoy", _opt_arr(hetero_extra_data, "pit_npm_chg_yoy"), rank_cs=True)
    _put_ext("pit_prof_streak", _opt_arr(hetero_extra_data, "pit_prof_streak"), rank_cs=True)
    gc.collect()


def build_smallcap_feature_tensor(
    panel_data: dict[str, np.ndarray],
    hetero_data: dict[str, np.ndarray],
    hetero_extra_data: dict[str, np.ndarray],
    base_mask: np.ndarray,
    sc40_mask: np.ndarray,
    pv_mv: np.ndarray,
    *,
    feature_set: str = "core",
    include_legacy_pit_bp_calc: bool = False,
) -> np.ndarray:
    """Build dense float32 `(T, N, F)` causal feature tensor ranked inside `sc40_mask`.

    Supports `feature_set="core"` (64 features) and `feature_set="extended"` (84 qfq-invariant
    features by default, or 85 only when `include_legacy_pit_bp_calc=True` for leakage audits).
    """
    if feature_set not in ("core", "extended"):
        raise ValueError(f"Unsupported feature_set: {feature_set}")
    n_t, n_s = base_mask.shape
    names = list(EXTENDED_SMALLCAP_FEATURE_NAMES if feature_set == "extended" else SMALLCAP_FEATURE_NAMES)
    if feature_set == "extended" and include_legacy_pit_bp_calc:
        names.append(LEGACY_LEAKY_PIT_BP_FEATURE)
    X = np.empty((n_t, n_s, len(names)), dtype=np.float32)

    def _write_dense(col_idx: int, arr2d: np.ndarray, *, rank_cs: bool = True) -> None:
        if rank_cs:
            X[:, :, col_idx] = fast_cs_rank(arr2d, mask=sc40_mask & np.isfinite(arr2d), pct=True).astype(np.float32)
        else:
            X[:, :, col_idx] = arr2d.astype(np.float32)

    _populate_smallcap_features(
        _write_dense,
        panel_data,
        hetero_data,
        hetero_extra_data,
        base_mask,
        sc40_mask,
        pv_mv,
        feature_set=feature_set,
        include_legacy_pit_bp_calc=include_legacy_pit_bp_calc,
    )
    return X


def build_packed_smallcap_features(
    panel_data: dict[str, np.ndarray],
    hetero_data: dict[str, np.ndarray],
    hetero_extra_data: dict[str, np.ndarray],
    base_mask: np.ndarray,
    sc40_mask: np.ndarray,
    pv_mv: np.ndarray,
    *,
    feature_set: str = "extended",
    include_legacy_pit_bp_calc: bool = False,
) -> PackedFeatureMatrix:
    """Build low-RAM packed float32 feature matrix storing only active `sc40_mask` rows."""
    if feature_set not in ("core", "extended"):
        raise ValueError(f"Unsupported feature_set: {feature_set}")
    name_list = list(EXTENDED_SMALLCAP_FEATURE_NAMES if feature_set == "extended" else SMALLCAP_FEATURE_NAMES)
    if feature_set == "extended" and include_legacy_pit_bp_calc:
        name_list.append(LEGACY_LEAKY_PIT_BP_FEATURE)
    names = tuple(name_list)
    n_t = sc40_mask.shape[0]
    row_t, col_s = np.nonzero(sc40_mask)
    counts = np.sum(sc40_mask, axis=1, dtype=np.int64)
    offsets = np.zeros(n_t + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    n_valid = len(row_t)
    values = np.empty((n_valid, len(names)), dtype=np.float32)

    def _write_packed(col_idx: int, arr2d: np.ndarray, *, rank_cs: bool = True) -> None:
        vals = arr2d[row_t, col_s].astype(np.float64)
        if not rank_cs:
            values[:, col_idx] = vals.astype(np.float32)
            return
        out_col = np.full(n_valid, np.nan, dtype=np.float32)
        for t in range(n_t):
            a, b = int(offsets[t]), int(offsets[t + 1])
            if b <= a:
                continue
            v = vals[a:b]
            ok = np.isfinite(v)
            cnt = int(np.sum(ok))
            if cnt == 0:
                continue
            safe = np.where(ok, v, np.inf)
            order = np.argsort(safe, kind="mergesort")
            ranks = np.empty(b - a, dtype=np.float64)
            ranks[order] = np.arange(1, b - a + 1, dtype=np.float64) / float(cnt)
            out_col[a:b] = np.where(ok, ranks, np.nan).astype(np.float32)
        values[:, col_idx] = out_col

    _populate_smallcap_features(
        _write_packed,
        panel_data,
        hetero_data,
        hetero_extra_data,
        base_mask,
        sc40_mask,
        pv_mv,
        feature_set=feature_set,
        include_legacy_pit_bp_calc=include_legacy_pit_bp_calc,
    )
    return PackedFeatureMatrix(
        values=values,
        offsets=offsets,
        row_t=row_t.astype(np.int32),
        col_s=col_s.astype(np.int32),
        shape_ts=sc40_mask.shape,
        feature_names=names,
    )
