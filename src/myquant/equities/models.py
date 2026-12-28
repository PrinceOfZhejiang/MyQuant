"""Walk-forward ML training, residual target construction, and Probit ensembling."""

from __future__ import annotations

import gc
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import logit, ndtri

from myquant.equities.config import SmallCapMLConfig
from myquant.equities.features import PackedFeatureMatrix, fast_cs_rank, safe_row_mean


def build_open_to_open_target(
    open_p: np.ndarray,
    traded: np.ndarray,
    limit_up_open: np.ndarray,
    horizon: int,
    *,
    limit_down_open: np.ndarray | None = None,
    handle_censoring: bool = False,
    max_exit_delay: int = 10,
    censor_loss: float = -0.35,
) -> np.ndarray:
    """Build strictly tradable forward open(t+1) -> open(t+1+h) return excluding limit-up opens.

    When `handle_censoring=True`, halted or limit-down exits at `t+1+h` roll forward up to
    `max_exit_delay` trading days to the first genuinely tradable exit open; stocks that remain
    untradable through the entire delay window (permanent delisting or prolonged suspension)
    receive `censor_loss` instead of being silently dropped as NaN.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    n_t, n_s = open_p.shape
    tgt = np.full((n_t, n_s), np.nan, dtype=np.float64)
    if horizon + 1 >= n_t:
        return tgt

    tr_b = np.asarray(traded, dtype=bool)
    luo_b = np.asarray(limit_up_open, dtype=bool)
    n_rows = n_t - 1 - horizon
    o_in = open_p[1 : n_t - horizon]
    entry_ok = (o_in > 0.0) & tr_b[1 : n_t - horizon] & (~luo_b[1 : n_t - horizon])

    if not handle_censoring:
        o_out = open_p[1 + horizon :]
        ok = entry_ok & (o_out > 0.0) & tr_b[1 + horizon :]
        tgt[:n_rows] = np.where(ok, o_out / np.where(ok, o_in, 1.0) - 1.0, np.nan)
        return tgt

    exit_tradable = (open_p > 0.0) & tr_b
    if limit_down_open is not None:
        exit_tradable = exit_tradable & (~np.asarray(limit_down_open, dtype=bool))

    # Backward O(T*N) pass: next_u[u, s] = earliest tradable exit index v >= u, or -1
    next_u = np.full((n_t, n_s), -1, dtype=np.int32)
    cur = np.full(n_s, -1, dtype=np.int32)
    for u in range(n_t - 1, -1, -1):
        cur = np.where(exit_tradable[u], u, cur)
        next_u[u] = cur

    delay = max(0, int(max_exit_delay))
    t_out_idx = np.arange(1 + horizon, n_t, dtype=np.int32)[:, None]
    u_exit = next_u[1 + horizon :]
    resolved_in_window = entry_ok & (u_exit >= 0) & (u_exit <= t_out_idx + delay)
    censored_in_window = entry_ok & (~resolved_in_window) & (t_out_idx + delay < n_t)

    safe_u = np.where(resolved_in_window, u_exit, 0)
    col_idx = np.broadcast_to(np.arange(n_s, dtype=np.int32)[None, :], (n_rows, n_s))
    o_resolved = open_p[safe_u, col_idx]
    ret_resolved = o_resolved / np.where(resolved_in_window, o_in, 1.0) - 1.0

    out_block = np.full((n_rows, n_s), np.nan, dtype=np.float64)
    out_block = np.where(resolved_in_window, ret_resolved, out_block)
    out_block = np.where(censored_in_window, float(censor_loss), out_block)
    tgt[:n_rows] = out_block
    return tgt


def build_industry_residual_target(
    tgt: np.ndarray,
    mask: np.ndarray,
    ind_codes: np.ndarray,
    n_ind: int,
    *,
    min_pool_obs: int = 40,
    min_ind_obs: int = 5,
) -> np.ndarray:
    """Demean target strictly within Shenwan L1 industry per date (falling back to pool mean)."""
    n_t, n_s = tgt.shape
    out = np.full((n_t, n_s), np.nan, dtype=np.float64)
    ind_cols = [np.flatnonzero(ind_codes == g) for g in range(n_ind)]
    for t in range(n_t):
        m_t = mask[t] & np.isfinite(tgt[t])
        if int(np.sum(m_t)) < min_pool_obs:
            continue
        row = tgt[t]
        pool_mean = float(np.mean(row[m_t]))
        out_t = out[t]
        for cols in ind_cols:
            sub_m = m_t[cols]
            cnt = int(np.sum(sub_m))
            if cnt == 0:
                continue
            active = cols[sub_m]
            grp_mean = float(np.mean(row[active])) if cnt >= min_ind_obs else pool_mean
            out_t[active] = row[active] - grp_mean
    return out


def build_beta_ind_residual_target(
    tgt: np.ndarray,
    ret: np.ndarray,
    traded: np.ndarray,
    pool_mask: np.ndarray,
    ind_codes: np.ndarray,
    n_ind: int,
    *,
    min_pool_obs: int = 40,
) -> np.ndarray:
    """Strip causal rolling 60d market beta * forward pool return, then demean within SW L1 industry."""
    n_t, n_s = tgt.shape
    ret_a = np.where(traded & np.isfinite(ret), ret, np.nan)
    mkt_r = safe_row_mean(ret_a, pool_mask)

    mkt_mat = np.broadcast_to(mkt_r[:, None], (n_t, n_s))
    valid_r = np.isfinite(ret_a)
    mkt_valid = np.where(valid_r, mkt_mat, np.nan)
    r_mean = pd.DataFrame(ret_a).rolling(60, min_periods=30).mean().to_numpy(dtype=np.float64)
    m_mean = pd.DataFrame(mkt_valid).rolling(60, min_periods=30).mean().to_numpy(dtype=np.float64)
    rm_mean = pd.DataFrame(ret_a * mkt_valid).rolling(60, min_periods=30).mean().to_numpy(dtype=np.float64)
    m2_mean = pd.DataFrame(mkt_valid * mkt_valid).rolling(60, min_periods=30).mean().to_numpy(dtype=np.float64)
    cov_rm = rm_mean - r_mean * m_mean
    m_var = np.maximum(m2_mean - m_mean * m_mean, 0.0)
    del mkt_valid, r_mean, m_mean, rm_mean, m2_mean
    beta = np.where(np.isfinite(cov_rm) & (m_var > 1e-8), cov_rm / np.where(m_var > 1e-8, m_var, 1.0), 1.0)
    beta = np.clip(beta, 0.2, 2.2)
    del cov_rm, m_var

    fwd_mkt = np.full(n_t, np.nan, dtype=np.float64)
    for t in range(n_t):
        m = pool_mask[t] & np.isfinite(tgt[t])
        if int(np.sum(m)) >= min_pool_obs:
            fwd_mkt[t] = float(np.mean(tgt[t, m]))

    tgt_beta_adj = np.where(
        np.isfinite(tgt) & np.isfinite(fwd_mkt[:, None]),
        tgt - (beta - 1.0) * fwd_mkt[:, None],
        np.nan,
    )
    return build_industry_residual_target(tgt_beta_adj, pool_mask, ind_codes, n_ind, min_pool_obs=min_pool_obs)


def neutralize_cross_section_styles(
    arr: np.ndarray,
    mask: np.ndarray,
    ind_codes: np.ndarray,
    n_ind: int,
    pv_mv: np.ndarray,
    amt_20: np.ndarray,
    vol_20: np.ndarray,
    *,
    min_pool_obs: int = 40,
    min_ind_obs: int = 5,
    ridge: float = 1e-4,
) -> np.ndarray:
    """Orthogonalize cross-sectional array against Shenwan L1 industries plus Size/Liquidity/Volatility.

    Uses exact per-date Frisch-Waugh-Lovell projection: demean target and winsorized
    `[log(pv_mv), log(amt_20), vol_20]` within Shenwan L1 industries, then subtract ridge-stabilized
    OLS projection onto the 3 continuous risk covariates. Strictly causal and `qfq`-scale-invariant.
    """
    n_t, n_s = arr.shape
    out = np.full((n_t, n_s), np.nan, dtype=np.float64)
    ind_cols = [np.flatnonzero(ind_codes == g) for g in range(n_ind)]

    log_mv = np.where(np.isfinite(pv_mv) & (pv_mv > 0.0), np.log(np.maximum(pv_mv, 1.0)), np.nan)
    log_amt = np.where(np.isfinite(amt_20) & (amt_20 > 0.0), np.log(np.maximum(amt_20, 1.0)), np.nan)
    vol_c = np.where(np.isfinite(vol_20) & (vol_20 > 0.0), np.clip(vol_20, 0.005, 0.15), np.nan)

    eye3 = np.eye(3, dtype=np.float64)
    for t in range(n_t):
        m_t = mask[t] & np.isfinite(arr[t])
        n_obs = int(np.sum(m_t))
        if n_obs < min_pool_obs:
            continue

        row = arr[t]
        pool_mean = float(np.mean(row[m_t]))

        # Standardize the 3 causal continuous risk covariates within active pool (winsorized 1%-99%)
        z_full = np.zeros((n_s, 3), dtype=np.float64)
        for c_i, cov_mat in enumerate((log_mv, log_amt, vol_c)):
            cv = cov_mat[t]
            ok_c = m_t & np.isfinite(cv)
            if int(np.sum(ok_c)) < 10:
                continue
            vals = cv[ok_c]
            lo, hi = np.quantile(vals, (0.01, 0.99))
            clipped = np.clip(vals, lo, hi)
            mu = float(np.mean(clipped))
            sd = float(np.std(clipped))
            if sd > 1e-8:
                z_full[ok_c, c_i] = (clipped - mu) / sd

        # Frisch-Waugh-Lovell Step 1: demean y and Z strictly within Shenwan L1 industries
        y_ind = np.zeros(n_s, dtype=np.float64)
        z_ind = np.zeros((n_s, 3), dtype=np.float64)
        z_pool_mean = np.mean(z_full[m_t], axis=0)
        for cols in ind_cols:
            sub_m = m_t[cols]
            cnt = int(np.sum(sub_m))
            if cnt == 0:
                continue
            active = cols[sub_m]
            if cnt >= min_ind_obs:
                y_ind[active] = row[active] - float(np.mean(row[active]))
                z_ind[active] = z_full[active] - np.mean(z_full[active], axis=0, keepdims=True)
            else:
                y_ind[active] = row[active] - pool_mean
                z_ind[active] = z_full[active] - z_pool_mean[None, :]

        # Frisch-Waugh-Lovell Step 2: 3x3 ridge-stabilized OLS residualization
        act_idx = np.flatnonzero(m_t)
        Z = z_ind[act_idx]
        y = y_ind[act_idx]
        gram = Z.T @ Z + (float(ridge) * float(n_obs)) * eye3
        rhs = Z.T @ y
        try:
            beta = np.linalg.solve(gram, rhs)
            resid = y - Z @ beta
        except np.linalg.LinAlgError:
            resid = y
        out[t, act_idx] = resid
    return out


def build_style_industry_residual_target(
    tgt: np.ndarray,
    pool_mask: np.ndarray,
    ind_codes: np.ndarray,
    n_ind: int,
    pv_mv: np.ndarray,
    amt_20: np.ndarray,
    vol_20: np.ndarray,
    *,
    min_pool_obs: int = 40,
    min_ind_obs: int = 5,
) -> np.ndarray:
    """Strip Shenwan L1 industry + causal Size/Liquidity/Volatility style returns from forward targets."""
    return neutralize_cross_section_styles(
        tgt,
        pool_mask,
        ind_codes,
        n_ind,
        pv_mv,
        amt_20,
        vol_20,
        min_pool_obs=min_pool_obs,
        min_ind_obs=min_ind_obs,
    )


def build_training_targets(
    open_p: np.ndarray,
    ret: np.ndarray,
    traded: np.ndarray,
    limit_up_open: np.ndarray,
    pool_mask: np.ndarray,
    ind_codes: np.ndarray,
    n_ind: int,
    cfg: SmallCapMLConfig,
    *,
    limit_down_open: np.ndarray | None = None,
    pv_mv: np.ndarray | None = None,
    amt_20: np.ndarray | None = None,
    vol_20: np.ndarray | None = None,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Build causal open-to-open raw targets and neutralized training targets per `cfg.target_mode`."""
    handle_censor = bool(getattr(cfg, "handle_target_censoring", True))
    delay_days = int(getattr(cfg, "target_censor_delay_days", 10))
    censor_loss = float(getattr(cfg, "target_censor_loss", -0.35))
    raw_tgts = {
        h: build_open_to_open_target(
            open_p,
            traded,
            limit_up_open,
            h,
            limit_down_open=limit_down_open,
            handle_censoring=handle_censor,
            max_exit_delay=delay_days,
            censor_loss=censor_loss,
        )
        for h in cfg.horizons
    }
    if cfg.target_mode == "industry_residual":
        train_tgts = {
            h: build_industry_residual_target(raw_tgts[h], pool_mask, ind_codes, n_ind) for h in cfg.horizons
        }
    elif cfg.target_mode == "beta_ind_residual":
        train_tgts = {
            h: build_beta_ind_residual_target(raw_tgts[h], ret, traded, pool_mask, ind_codes, n_ind)
            for h in cfg.horizons
        }
    elif cfg.target_mode == "style_ind_residual":
        if pv_mv is None or amt_20 is None or vol_20 is None:
            raise ValueError("target_mode='style_ind_residual' requires pv_mv, amt_20, and vol_20")
        train_tgts = {
            h: build_style_industry_residual_target(
                raw_tgts[h], pool_mask, ind_codes, n_ind, pv_mv, amt_20, vol_20
            )
            for h in cfg.horizons
        }
    else:
        raise ValueError(f"Unsupported target_mode: {cfg.target_mode}")
    return raw_tgts, train_tgts


def _compute_date_uniqueness_weights(tr_days: np.ndarray, label_horizon: int) -> np.ndarray:
    """Compute Lopez de Prado (AFML Ch. 4) average label uniqueness per sampled date."""
    n_dates = len(tr_days)
    if n_dates == 0 or label_horizon <= 1:
        return np.ones(n_dates, dtype=np.float64)
    min_tau = int(tr_days[0]) + 1
    max_tau = int(tr_days[-1]) + 1 + int(label_horizon)
    concurrency = np.zeros(max_tau - min_tau, dtype=np.float64)
    for td in tr_days:
        lo = int(td) + 1 - min_tau
        hi = lo + int(label_horizon)
        concurrency[lo:hi] += 1.0
    inv_c = np.where(concurrency > 0.0, 1.0 / np.maximum(concurrency, 1.0), 0.0)
    uniq = np.empty(n_dates, dtype=np.float64)
    for idx, td in enumerate(tr_days):
        lo = int(td) + 1 - min_tau
        hi = lo + int(label_horizon)
        uniq[idx] = float(np.mean(inv_c[lo:hi]))
    return uniq


def gather_causal_training_samples(
    feat_stack: np.ndarray | PackedFeatureMatrix,
    train_mask: np.ndarray,
    tgt: np.ndarray,
    vol20: np.ndarray,
    t0: int,
    *,
    embargo: int,
    train_window: int = 480,
    stride: int = 10,
    half_life: float = 240.0,
    clip_low: float = -0.20,
    clip_high: float = 0.30,
    min_train_end: int = 160,
    min_daily_obs: int = 60,
    min_groups: int = 12,
    label_horizon: int | None = None,
    use_uniqueness_weights: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Gather causal cross-sections strictly prior to `t0 - embargo` with raw and Sharpe labels."""
    tr_end = t0 - embargo
    if tr_end < min_train_end:
        return None
    tr_start = max(0, tr_end - train_window)
    tr_days = np.arange(tr_start, tr_end, stride)

    if use_uniqueness_weights and label_horizon is not None and int(label_horizon) > 1:
        uniq_by_day = _compute_date_uniqueness_weights(tr_days, int(label_horizon))
    else:
        uniq_by_day = np.ones(len(tr_days), dtype=np.float64)

    is_packed = isinstance(feat_stack, PackedFeatureMatrix)
    x_list: list[np.ndarray] = []
    y_raw_list: list[np.ndarray] = []
    y_shp_list: list[np.ndarray] = []
    w_row_list: list[np.ndarray] = []
    grp_list: list[int] = []

    for d_pos, td in enumerate(tr_days):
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

        v = vol20[td, idx]
        v_safe = np.where(np.isfinite(v) & (v > 0.015), v, 0.025)
        y_shp_raw = y_exc / v_safe
        y_shp = np.clip(y_shp_raw - np.mean(y_shp_raw), -4.5, 5.5)

        decay = float(np.exp(-np.log(2.0) * float(tr_end - td) / half_life)) * float(uniq_by_day[d_pos])
        x_list.append(x_day)
        y_raw_list.append(y_exc)
        y_shp_list.append(y_shp)
        w_row_list.append(np.full(n, decay, dtype=np.float64))
        grp_list.append(n)

    if len(grp_list) < min_groups:
        return None
    return (
        np.vstack(x_list),
        np.concatenate(y_raw_list),
        np.concatenate(y_shp_list),
        np.concatenate(w_row_list),
        np.asarray(grp_list, dtype=np.int32),
    )


def _compute_refit_boundaries(dates: pd.DatetimeIndex, refit_months: int) -> list[int]:
    """Compute slice-invariant walk-forward refit indices anchored to absolute calendar months."""
    n_t = len(dates)
    if n_t == 0:
        return [0]
    abs_month = (dates.year * 12 + (dates.month - 1)).to_numpy(dtype=np.int64)
    m_starts = [0] + [t for t in range(1, n_t) if abs_month[t] != abs_month[t - 1]]
    refit_starts = [t for t in m_starts if int(abs_month[t]) % refit_months == 0]
    if not refit_starts or refit_starts[0] != 0:
        refit_starts.insert(0, 0)
    if refit_starts[-1] != n_t:
        refit_starts.append(n_t)
    return refit_starts


def _predict_step_models(
    X_stack: np.ndarray | PackedFeatureMatrix,
    pred_mask: np.ndarray,
    step_models: dict[str, list[lgb.Booster]],
    out: dict[str, np.ndarray],
    t_start: int,
    t_end: int,
    num_threads: int,
) -> None:
    """Predict walk-forward block `[t_start, t_end)` on dense or packed feature storage."""
    if isinstance(X_stack, PackedFeatureMatrix):
        a0, a1 = int(X_stack.offsets[t_start]), int(X_stack.offsets[t_end])
        if a1 <= a0:
            return
        Xt_blk = X_stack.values[a0:a1]
        for key, bs in step_models.items():
            pred = np.zeros(a1 - a0, dtype=np.float64)
            for b in bs:
                pred += b.predict(Xt_blk, num_threads=num_threads)
            pred32 = (pred / float(len(bs))).astype(np.float32)
            for t in range(t_start, t_end):
                ta, tb = int(X_stack.offsets[t]), int(X_stack.offsets[t + 1])
                if tb <= ta:
                    continue
                cols = X_stack.col_s[ta:tb]
                ok = pred_mask[t, cols]
                if np.any(ok):
                    out[key][t, cols[ok]] = pred32[ta - a0 : tb - a0][ok]
        return

    for t in range(t_start, t_end):
        idx = np.flatnonzero(pred_mask[t])
        if len(idx) == 0:
            continue
        Xt = X_stack[t, idx, :]
        for key, bs in step_models.items():
            pred = np.zeros(len(idx), dtype=np.float64)
            for b in bs:
                pred += b.predict(Xt, num_threads=num_threads)
            out[key][t, idx] = (pred / float(len(bs))).astype(np.float32)


def run_walkforward_gbdt(
    X_stack: np.ndarray | PackedFeatureMatrix,
    train_mask: np.ndarray,
    pred_mask: np.ndarray,
    targets: dict[int, np.ndarray],
    vol20: np.ndarray,
    dates: pd.DatetimeIndex,
    *,
    objs: tuple[str, ...] = ("huber_raw", "l2_raw", "l2_shp"),
    refit_months: int = 2,
    train_window: int = 480,
    half_life: float = 240.0,
    max_depth: int = 3,
    num_leaves: int = 8,
    min_data_in_leaf: int = 300,
    feature_fraction: float = 0.50,
    lambda_l2: float = 250.0,
    n_rounds: int = 90,
    n_seeds: int = 2,
    extra_trees: bool = False,
    num_threads: int = 4,
    predict_start_idx: int = 0,
    min_train_end: int = 160,
    min_daily_obs: int = 60,
    min_groups: int = 12,
    use_uniqueness_weights: bool = False,
    extra_embargo: int = 0,
    tag: str = "lgbm_regression",
    verbose: bool = True,
) -> dict[str, np.ndarray]:
    """Causal walk-forward LightGBM trainer supporting standard GBDT and randomized ExtraTrees."""
    n_t, n_s, _ = X_stack.shape
    out = {f"{o}_h{h}": np.full((n_t, n_s), np.nan, dtype=np.float32) for h in targets for o in objs}
    refit_starts = _compute_refit_boundaries(dates, refit_months)

    base_p = {
        "boosting_type": "gbdt",
        "learning_rate": 0.04,
        "num_leaves": num_leaves,
        "max_depth": max_depth,
        "min_data_in_leaf": min_data_in_leaf,
        "feature_fraction": feature_fraction,
        "bagging_fraction": 0.70,
        "bagging_freq": 1,
        "lambda_l1": 2.0,
        "lambda_l2": lambda_l2,
        "max_bin": 63,
        "extra_trees": extra_trees,
        "num_threads": num_threads,
        "verbose": -1,
        "deterministic": True,
        "force_col_wise": True,
    }
    n_steps = len(refit_starts) - 1
    t_s = time.time()

    for k in range(n_steps):
        t0, t1 = refit_starts[k], refit_starts[k + 1]
        if t1 <= predict_start_idx:
            continue
        step_models: dict[str, list[lgb.Booster]] = {}

        for h, tgt in targets.items():
            st_stride = 5 if h <= 5 else (10 if h <= 20 else 15)
            packed = gather_causal_training_samples(
                X_stack,
                train_mask,
                tgt,
                vol20,
                t0,
                embargo=h + 2 + max(0, int(extra_embargo)),
                train_window=train_window,
                stride=st_stride,
                half_life=half_life,
                min_train_end=min_train_end,
                min_daily_obs=min_daily_obs,
                min_groups=min_groups,
                label_horizon=h,
                use_uniqueness_weights=use_uniqueness_weights,
            )
            if packed is None:
                continue
            X, y_raw, y_shp, w_row, _ = packed
            seeds = tuple(101 + k * 7 + h + 402 * s for s in range(n_seeds))

            ds = lgb.Dataset(
                X,
                label=y_raw,
                weight=w_row,
                params={"max_bin": 63, "verbose": -1, "num_threads": num_threads},
                free_raw_data=False,
            ).construct()
            for obj_nm in objs:
                if obj_nm == "huber_raw":
                    ds.set_label(y_raw)
                    p_obj = {**base_p, "objective": "huber", "alpha": 0.06}
                elif obj_nm == "l2_raw":
                    ds.set_label(y_raw)
                    p_obj = {**base_p, "objective": "regression"}
                elif obj_nm == "l2_shp":
                    ds.set_label(y_shp)
                    p_obj = {**base_p, "objective": "regression"}
                else:
                    raise ValueError(f"Unknown GBDT objective: {obj_nm}")
                bs = [
                    lgb.train(
                        {**p_obj, "seed": sd, "feature_fraction_seed": sd, "bagging_seed": sd},
                        ds,
                        num_boost_round=n_rounds,
                    )
                    for sd in seeds
                ]
                step_models[f"{obj_nm}_h{h}"] = bs
            del ds

        if step_models:
            _predict_step_models(X_stack, pred_mask, step_models, out, max(t0, predict_start_idx), t1, num_threads)

        if verbose and ((k + 1) % 9 == 0 or k == n_steps - 1):
            print(
                f"    [{tag}] refit {k + 1}/{n_steps} ({dates[t0].strftime('%Y-%m-%d')}) "
                f"elapsed={time.time() - t_s:.1f}s",
                flush=True,
            )

    return out


def run_walkforward_asym_binary_gbdt(
    X_stack: np.ndarray | PackedFeatureMatrix,
    train_mask: np.ndarray,
    pred_mask: np.ndarray,
    targets: dict[int, np.ndarray],
    vol20: np.ndarray,
    dates: pd.DatetimeIndex,
    *,
    refit_months: int = 2,
    train_window: int = 480,
    half_life: float = 240.0,
    extra_trees: bool = True,
    max_depth: int = 3,
    num_leaves: int = 10,
    min_data_in_leaf: int = 350,
    feature_fraction: float = 0.40,
    lambda_l2: float = 300.0,
    n_rounds: int = 110,
    n_seeds: int = 2,
    num_threads: int = 4,
    predict_start_idx: int = 0,
    min_train_end: int = 160,
    min_daily_obs: int = 60,
    min_groups: int = 12,
    use_uniqueness_weights: bool = False,
    extra_embargo: int = 0,
    tag: str = "extratrees_asymmetric_classifier",
    verbose: bool = True,
) -> dict[str, np.ndarray]:
    """Two-head asymmetric binary classifier predicting Top-15% Sharpe winners and Bottom-20% crashers."""
    n_t, n_s, _ = X_stack.shape
    out = {f"{hd}_h{h}": np.full((n_t, n_s), np.nan, dtype=np.float32) for h in targets for hd in ("top15", "bot20")}
    refit_starts = _compute_refit_boundaries(dates, refit_months)

    base_p = {
        "boosting_type": "gbdt",
        "objective": "binary",
        "learning_rate": 0.04,
        "num_leaves": num_leaves,
        "max_depth": max_depth,
        "min_data_in_leaf": min_data_in_leaf,
        "feature_fraction": feature_fraction,
        "bagging_fraction": 0.70,
        "bagging_freq": 1,
        "lambda_l1": 2.0,
        "lambda_l2": lambda_l2,
        "max_bin": 63,
        "extra_trees": extra_trees,
        "num_threads": num_threads,
        "verbose": -1,
        "deterministic": True,
        "force_col_wise": True,
    }
    n_steps = len(refit_starts) - 1
    t_s = time.time()

    for k in range(n_steps):
        t0, t1 = refit_starts[k], refit_starts[k + 1]
        if t1 <= predict_start_idx:
            continue
        step_models: dict[str, list[lgb.Booster]] = {}

        for h, tgt in targets.items():
            st_stride = 5 if h <= 5 else 10
            packed = gather_causal_training_samples(
                X_stack,
                train_mask,
                tgt,
                vol20,
                t0,
                embargo=h + 2 + max(0, int(extra_embargo)),
                train_window=train_window,
                stride=st_stride,
                half_life=half_life,
                min_train_end=min_train_end,
                min_daily_obs=min_daily_obs,
                min_groups=min_groups,
                label_horizon=h,
                use_uniqueness_weights=use_uniqueness_weights,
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
                q85 = np.quantile(ys, 0.85)
                q20 = np.quantile(yr, 0.20)
                y_top15[pos : pos + g] = (ys >= q85).astype(np.float32)
                y_bot20[pos : pos + g] = (yr <= q20).astype(np.float32)
                pos += g

            seeds = tuple(307 + k * 7 + h + 402 * s for s in range(n_seeds))
            ds = lgb.Dataset(
                X,
                label=y_top15,
                weight=w_row,
                params={"max_bin": 63, "verbose": -1, "num_threads": num_threads},
                free_raw_data=False,
            ).construct()
            for hd, y_bin in (("top15", y_top15), ("bot20", y_bot20)):
                ds.set_label(y_bin)
                bs = [
                    lgb.train(
                        {**base_p, "seed": sd, "feature_fraction_seed": sd, "bagging_seed": sd},
                        ds,
                        num_boost_round=n_rounds,
                    )
                    for sd in seeds
                ]
                step_models[f"{hd}_h{h}"] = bs
            del ds

        if step_models:
            _predict_step_models(X_stack, pred_mask, step_models, out, max(t0, predict_start_idx), t1, num_threads)

        if verbose and ((k + 1) % 9 == 0 or k == n_steps - 1):
            print(
                f"    [{tag}] refit {k + 1}/{n_steps} ({dates[t0].strftime('%Y-%m-%d')}) "
                f"elapsed={time.time() - t_s:.1f}s",
                flush=True,
            )

    return out


def combine_gbdt_horizons(
    preds: dict[str, np.ndarray],
    mask: np.ndarray,
    *,
    horizons: tuple[int, ...] = (5, 10, 20),
    horizon_weights: tuple[float, ...] = (0.30, 0.45, 0.25),
    objs: tuple[str, ...] = ("huber_raw", "l2_raw", "l2_shp"),
) -> np.ndarray:
    """Rank-blend multi-objective, multi-horizon GBDT predictions strictly within `mask`."""
    if not horizons or len(horizons) != len(horizon_weights):
        raise ValueError("horizons and horizon_weights must be non-empty and have the same length")
    if not objs:
        raise ValueError("objs must not be empty")
    total: np.ndarray | None = None
    for h, hw in zip(horizons, horizon_weights):
        h_part: np.ndarray | None = None
        for obj in objs:
            rk = fast_cs_rank(preds[f"{obj}_h{h}"].astype(np.float64), mask=mask, pct=True)
            h_part = rk if h_part is None else (h_part + rk)
        assert h_part is not None
        h_avg = h_part / float(len(objs))
        total = hw * h_avg if total is None else (total + hw * h_avg)
    assert total is not None
    return total


def combine_asymmetric_classifier_horizons(
    preds: dict[str, np.ndarray],
    mask: np.ndarray,
    *,
    w_bot: float = 0.50,
    horizons: tuple[int, ...] = (5, 10, 20),
    horizon_weights: tuple[float, ...] = (0.30, 0.45, 0.25),
) -> np.ndarray:
    """Combine asymmetric Top-15% winner and Bottom-20% crasher logits across horizons."""
    if not horizons or len(horizons) != len(horizon_weights):
        raise ValueError("horizons and horizon_weights must be non-empty and have the same length")
    total: np.ndarray | None = None
    for h, hw in zip(horizons, horizon_weights):
        pt = np.clip(preds[f"top15_h{h}"].astype(np.float64), 1e-4, 1.0 - 1e-4)
        pb = np.clip(preds[f"bot20_h{h}"].astype(np.float64), 1e-4, 1.0 - 1e-4)
        h_sc = fast_cs_rank(logit(pt) - w_bot * logit(pb), mask=mask, pct=True)
        total = hw * h_sc if total is None else (total + hw * h_sc)
    assert total is not None
    return total


def probit_rank_score(score: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Map cross-sectional percentile ranks through inverse-normal (Probit) to preserve right-tail conviction."""
    r = fast_cs_rank(score, mask=mask, pct=True)
    return np.where(np.isfinite(r), ndtri(np.clip(r, 0.002, 0.998)), np.nan)


def run_walkforward_right_tail_extratrees(
    X_stack: np.ndarray | PackedFeatureMatrix,
    train_mask: np.ndarray,
    pred_mask: np.ndarray,
    targets: dict[int, np.ndarray],
    vol20: np.ndarray,
    dates: pd.DatetimeIndex,
    *,
    refit_months: int = 2,
    train_window: int = 480,
    half_life: float = 240.0,
    clip_low: float = -0.25,
    clip_high: float = 0.60,
    use_vol_scaled_top: bool = False,
    max_depth: int = 3,
    num_leaves: int = 10,
    min_data_in_leaf: int = 350,
    feature_fraction: float = 0.35,
    lambda_l2: float = 300.0,
    n_rounds: int = 110,
    n_seeds: int = 4,
    num_threads: int = 4,
    predict_start_idx: int = 0,
    min_train_end: int = 160,
    min_daily_obs: int = 60,
    min_groups: int = 12,
    use_uniqueness_weights: bool = False,
    extra_embargo: int = 0,
    feature_importance_log: list[dict[str, object]] | None = None,
    seed_offset: int = 907,
    tag: str = "right_tail_extratrees",
    verbose: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Train walk-forward dual-head right-tail ExtraTrees (L2 regression + raw-return Top-15%/Bottom-20%).

    Shares a single constructed LightGBM Dataset per refit/horizon across regression and binary
    heads, cutting memory overhead while matching Round-6 sign-off predictions bit-for-bit.
    """
    n_t, n_s, n_f = X_stack.shape
    horizons = tuple(targets.keys())
    out_reg = {f"l2_raw_h{h}": np.full((n_t, n_s), np.nan, dtype=np.float32) for h in horizons}
    out_cls = {f"{hd}_h{h}": np.full((n_t, n_s), np.nan, dtype=np.float32) for h in horizons for hd in ("top15", "bot20")}
    refit_starts = _compute_refit_boundaries(dates, refit_months)

    base_p = {
        "boosting_type": "gbdt",
        "learning_rate": 0.04,
        "num_leaves": num_leaves,
        "max_depth": max_depth,
        "min_data_in_leaf": min_data_in_leaf,
        "feature_fraction": feature_fraction,
        "bagging_fraction": 0.70,
        "bagging_freq": 1,
        "lambda_l1": 2.0,
        "lambda_l2": lambda_l2,
        "max_bin": 63,
        "extra_trees": True,
        "num_threads": num_threads,
        "verbose": -1,
        "deterministic": True,
        "force_col_wise": True,
    }
    p_reg = {**base_p, "objective": "regression"}
    p_cls = {**base_p, "objective": "binary"}

    n_steps = len(refit_starts) - 1
    t_s = time.time()

    for k in range(n_steps):
        t0, t1 = refit_starts[k], refit_starts[k + 1]
        if t1 <= predict_start_idx:
            continue
        step_reg: dict[str, list[lgb.Booster]] = {}
        step_cls: dict[str, list[lgb.Booster]] = {}
        refit_gain = np.zeros(n_f, dtype=np.float64) if feature_importance_log is not None else None
        refit_models_cnt = 0

        for h in horizons:
            tgt = targets[h]
            st_stride = 5 if h <= 5 else (10 if h <= 20 else 15)
            packed = gather_causal_training_samples(
                X_stack,
                train_mask,
                tgt,
                vol20,
                t0,
                embargo=h + 2 + max(0, int(extra_embargo)),
                train_window=train_window,
                stride=st_stride,
                half_life=half_life,
                clip_low=clip_low,
                clip_high=clip_high,
                min_train_end=min_train_end,
                min_daily_obs=min_daily_obs,
                min_groups=min_groups,
                label_horizon=h,
                use_uniqueness_weights=use_uniqueness_weights,
            )
            if packed is None:
                continue
            X, y_raw, y_shp, w_row, grp = packed

            y_top15 = np.zeros(len(y_raw), dtype=np.float32)
            y_bot20 = np.zeros(len(y_raw), dtype=np.float32)
            y_top_src = y_shp if use_vol_scaled_top else y_raw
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
                params={"max_bin": 63, "verbose": -1, "num_threads": num_threads},
                free_raw_data=False,
            ).construct()
            reg_boosters = [
                lgb.train(
                    {**p_reg, "seed": sd, "feature_fraction_seed": sd, "bagging_seed": sd},
                    ds,
                    num_boost_round=n_rounds,
                )
                for sd in seeds
            ]
            step_reg[f"l2_raw_h{h}"] = reg_boosters
            if refit_gain is not None:
                for b in reg_boosters:
                    g_imp = np.asarray(b.feature_importance(importance_type="gain"), dtype=np.float64)
                    if len(g_imp) == n_f:
                        g_sum = float(np.sum(g_imp))
                        if g_sum > 0.0:
                            refit_gain += g_imp / g_sum
                            refit_models_cnt += 1
            for hd, y_bin in (("top15", y_top15), ("bot20", y_bot20)):
                ds.set_label(y_bin)
                step_cls[f"{hd}_h{h}"] = [
                    lgb.train(
                        {**p_cls, "seed": sd, "feature_fraction_seed": sd, "bagging_seed": sd},
                        ds,
                        num_boost_round=n_rounds,
                    )
                    for sd in seeds
                ]
            del ds

        if refit_gain is not None and refit_models_cnt > 0 and feature_importance_log is not None:
            feature_importance_log.append(
                {
                    "refit_date": dates[t0].strftime("%Y-%m-%d"),
                    "gain_share": (refit_gain / float(refit_models_cnt)).astype(np.float64),
                }
            )

        if step_reg:
            _predict_step_models(X_stack, pred_mask, step_reg, out_reg, max(t0, predict_start_idx), t1, num_threads)
        if step_cls:
            _predict_step_models(X_stack, pred_mask, step_cls, out_cls, max(t0, predict_start_idx), t1, num_threads)

        if verbose and ((k + 1) % 9 == 0 or k == n_steps - 1):
            print(
                f"    [{tag}] refit {k + 1}/{n_steps} ({dates[t0].strftime('%Y-%m-%d')}) "
                f"elapsed={time.time() - t_s:.1f}s",
                flush=True,
            )

    return out_reg, out_cls


def train_smallcap_ml_ensemble(
    X_features: np.ndarray | PackedFeatureMatrix,
    sc40_mask: np.ndarray,
    targets: dict[int, np.ndarray],
    vol20: np.ndarray,
    dates: pd.DatetimeIndex,
    cfg: SmallCapMLConfig,
    *,
    predict_start_idx: int = 0,
    feature_importance_log: list[dict[str, object]] | None = None,
    verbose: bool = True,
) -> dict[str, np.ndarray]:
    """Train the configured walk-forward ML ensemble serially and return Probit ensemble scores."""
    lgbm_ff = 0.45 if cfg.feature_set == "extended" else 0.50
    et_ff = 0.35 if cfg.feature_set == "extended" else 0.40
    use_uniq = bool(getattr(cfg, "use_sample_uniqueness", False))
    extra_emb = int(getattr(cfg, "target_censor_delay_days", 10)) if bool(getattr(cfg, "handle_target_censoring", True)) else 0

    if cfg.model_architecture == "right_tail_extratrees":
        if verbose:
            print(
                f"[1/1] Training right_tail_extratrees ({cfg.n_seeds} seeds, horizons={cfg.horizons}, "
                f"target={cfg.target_mode}, clip=[{cfg.target_clip_low:.2f}, {cfg.target_clip_high:.2f}], "
                f"w_bot={cfg.asym_bot_weight:.2f}, uniq={use_uniq}, extra_emb={extra_emb})...",
                flush=True,
            )
        p_reg, p_cls = run_walkforward_right_tail_extratrees(
            X_features,
            sc40_mask,
            sc40_mask,
            targets,
            vol20,
            dates,
            refit_months=cfg.refit_months,
            train_window=cfg.train_window,
            half_life=cfg.half_life,
            clip_low=cfg.target_clip_low,
            clip_high=cfg.target_clip_high,
            use_vol_scaled_top=cfg.use_vol_scaled_target,
            max_depth=cfg.et_max_depth,
            num_leaves=cfg.et_num_leaves,
            min_data_in_leaf=cfg.et_min_data_in_leaf,
            feature_fraction=et_ff,
            lambda_l2=cfg.et_lambda_l2,
            n_rounds=cfg.et_n_rounds,
            n_seeds=cfg.n_seeds,
            num_threads=cfg.num_threads,
            predict_start_idx=predict_start_idx,
            use_uniqueness_weights=use_uniq,
            extra_embargo=extra_emb,
            feature_importance_log=feature_importance_log,
            tag="right_tail_extratrees",
            verbose=verbose,
        )
        sc_et = combine_gbdt_horizons(
            p_reg, sc40_mask, horizons=cfg.horizons, horizon_weights=cfg.horizon_weights, objs=("l2_raw",)
        )
        sc_cls = combine_asymmetric_classifier_horizons(
            p_cls,
            sc40_mask,
            w_bot=cfg.asym_bot_weight,
            horizons=cfg.horizons,
            horizon_weights=cfg.horizon_weights,
        )
        del p_reg, p_cls
        gc.collect()

        sc_ensemble = (
            cfg.right_tail_reg_weight * probit_rank_score(sc_et, sc40_mask)
            + cfg.right_tail_cls_weight * probit_rank_score(sc_cls, sc40_mask)
        )
        return {
            "extratrees_regression": sc_et,
            "extratrees_asymmetric_classifier": sc_cls,
            "probit_ensemble": sc_ensemble,
        }

    if verbose:
        print("[1/3] Training lgbm_regression (shallow regularized GBDT, beta+industry residual)...", flush=True)
    p_lgbm = run_walkforward_gbdt(
        X_features,
        sc40_mask,
        sc40_mask,
        targets,
        vol20,
        dates,
        refit_months=cfg.refit_months,
        train_window=cfg.train_window,
        half_life=cfg.half_life,
        max_depth=cfg.lgbm_max_depth,
        num_leaves=cfg.lgbm_num_leaves,
        min_data_in_leaf=cfg.lgbm_min_data_in_leaf,
        feature_fraction=lgbm_ff,
        lambda_l2=cfg.lgbm_lambda_l2,
        n_rounds=cfg.lgbm_n_rounds,
        n_seeds=cfg.n_seeds,
        extra_trees=False,
        num_threads=cfg.num_threads,
        predict_start_idx=predict_start_idx,
        use_uniqueness_weights=use_uniq,
        extra_embargo=extra_emb,
        tag="lgbm_regression",
        verbose=verbose,
    )
    sc_lgbm = combine_gbdt_horizons(p_lgbm, sc40_mask, horizons=cfg.horizons, horizon_weights=cfg.horizon_weights)
    del p_lgbm
    gc.collect()

    if verbose:
        print("[2/3] Training extratrees_regression (randomized split ExtraTrees, beta+industry residual)...", flush=True)
    p_et = run_walkforward_gbdt(
        X_features,
        sc40_mask,
        sc40_mask,
        targets,
        vol20,
        dates,
        refit_months=cfg.refit_months,
        train_window=cfg.train_window,
        half_life=cfg.half_life,
        max_depth=cfg.et_max_depth,
        num_leaves=cfg.et_num_leaves,
        min_data_in_leaf=cfg.et_min_data_in_leaf,
        feature_fraction=et_ff,
        lambda_l2=cfg.et_lambda_l2,
        n_rounds=cfg.et_n_rounds,
        n_seeds=cfg.n_seeds,
        extra_trees=True,
        num_threads=cfg.num_threads,
        predict_start_idx=predict_start_idx,
        use_uniqueness_weights=use_uniq,
        extra_embargo=extra_emb,
        tag="extratrees_regression",
        verbose=verbose,
    )
    sc_et = combine_gbdt_horizons(p_et, sc40_mask, horizons=cfg.horizons, horizon_weights=cfg.horizon_weights)
    del p_et
    gc.collect()

    if verbose:
        print(
            "[3/3] Training extratrees_asymmetric_classifier (Top-15% Sharpe winner vs Bottom-20% crasher)...",
            flush=True,
        )
    p_cls = run_walkforward_asym_binary_gbdt(
        X_features,
        sc40_mask,
        sc40_mask,
        targets,
        vol20,
        dates,
        refit_months=cfg.refit_months,
        train_window=cfg.train_window,
        half_life=cfg.half_life,
        extra_trees=True,
        max_depth=cfg.et_max_depth,
        num_leaves=cfg.et_num_leaves,
        min_data_in_leaf=cfg.et_min_data_in_leaf,
        feature_fraction=et_ff,
        lambda_l2=cfg.et_lambda_l2,
        n_rounds=cfg.et_n_rounds,
        n_seeds=cfg.n_seeds,
        num_threads=cfg.num_threads,
        predict_start_idx=predict_start_idx,
        use_uniqueness_weights=use_uniq,
        extra_embargo=extra_emb,
        tag="extratrees_asymmetric_classifier",
        verbose=verbose,
    )
    sc_cls = combine_asymmetric_classifier_horizons(
        p_cls,
        sc40_mask,
        w_bot=cfg.asym_bot_weight,
        horizons=cfg.horizons,
        horizon_weights=cfg.horizon_weights,
    )
    del p_cls
    gc.collect()

    w_lgbm, w_et, w_cls = cfg.model_weights
    sc_ensemble = (
        w_lgbm * probit_rank_score(sc_lgbm, sc40_mask)
        + w_et * probit_rank_score(sc_et, sc40_mask)
        + w_cls * probit_rank_score(sc_cls, sc40_mask)
    )
    return {
        "lgbm_regression": sc_lgbm,
        "extratrees_regression": sc_et,
        "extratrees_asymmetric_classifier": sc_cls,
        "probit_ensemble": sc_ensemble,
    }
