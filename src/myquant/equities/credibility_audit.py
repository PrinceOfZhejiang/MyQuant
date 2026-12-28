"""Seven-pillar institutional credibility and anti-overfitting audit lab for small-cap ML.

Designed to falsify backtest illusions rather than maximize headline CAGR/MDD:
  1. Look-Ahead, Target-Censoring & Timeline Hygiene Delta (Legacy 85f vs Clean 84f vs Parsimonious)
  2. Three-Layer Decoupled Return Attribution & Block-Permutation Market-Timing Falsification
  3. Causal Multi-Factor Idiosyncratic Alpha Attribution (Newey-West HAC t-stat)
  4. Multiple-Testing Penalty Ledger (PSR, DSR across N_eff, Harvey-Liu Haircut SR, MinBTL, Block Bootstrap)
  5. Null-Hypothesis Target-Permutation Sanity Check (verifies zero hidden pipeline leakage)
  6. Realistic Opening Liquidity Depth & Square-Root Market-Impact Stress Matrix
  7. Cross-Year Alpha Decay & Economic Feature-Cluster Importance Stability
"""

from __future__ import annotations

from dataclasses import replace
import gc
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from myquant.core.signals import ts_shift
from myquant.core.utils import ensure_utc
from myquant.core.validation import (
    deflated_sharpe_ratio,
    effective_trial_count,
    evaluate_market_timing,
    factor_attribution_ols,
    haircut_sharpe_ratio,
    newey_west_mean_tstat,
    stationary_block_bootstrap_ci,
)
from myquant.equities.adaptive_allocator import (
    is_star_board_symbol,
    simulate_adaptive_equal_weight_backtest,
)
from myquant.equities.config import SmallCapMLConfig
from myquant.equities.features import (
    build_packed_smallcap_features,
    fast_cs_rank,
    fast_rowwise_corr,
    rolling_mean,
    safe_row_mean,
)
from myquant.equities.macro_shield import (
    build_macro_shield,
    build_macro_shield_aligned,
    compute_bear_regime_for_config,
    compute_liquidity_regime_signals,
    compute_vol_target_equity_budget,
)
from myquant.equities.models import (
    build_industry_residual_target,
    build_open_to_open_target,
    build_style_industry_residual_target,
    build_training_targets,
    combine_asymmetric_classifier_horizons,
    combine_gbdt_horizons,
    neutralize_cross_section_styles,
    probit_rank_score,
    run_walkforward_right_tail_extratrees,
)
from myquant.equities.strategy import (
    compute_perf_summary,
    compute_yearly_returns,
    load_equity_research_data,
)
from myquant.equities.universe import build_causal_liquid_universe


def classify_feature_cluster(feature_name: str) -> str:
    """Assign a feature name to one of six transparent economic clusters."""
    fn = str(feature_name)
    if any(k in fn for k in ("val_", "inv_peg", "pit_sp_calc", "pit_ep_calc", "pit_bp_calc")):
        return "valuation_yields"
    if any(k in fn for k in ("pit_", "yjyg_")):
        return "pit_fundamentals_quality"
    if any(k in fn for k in ("gdhs_", "lhb_", "days_since_ipo", "is_main_board", "circ_mv")):
        return "chips_events_structure"
    if any(k in fn for k in ("turn", "amihud", "amt_", "pv_corr", "ret_dvol")):
        return "liquidity_turnover"
    if any(k in fn for k in ("vol", "parkinson", "skew")):
        return "volatility_skew"
    return "reversal_microstructure"


def _compute_rank_ic_stats(
    score: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    *,
    max_lags: int | None = None,
) -> dict[str, float]:
    """Compute mean daily cross-sectional Spearman RankIC, ICIR, and NW t-stat."""
    ic = fast_rowwise_corr(
        fast_cs_rank(score, mask=mask, pct=True),
        fast_cs_rank(target, mask=mask, pct=True),
        min_obs=10,
    )
    ok = ic[np.isfinite(ic)]
    if len(ok) < 5:
        return {"mean_ic": 0.0, "icir": 0.0, "ic_tstat_nw": 0.0, "n_days": 0}
    mean_ic = float(np.mean(ok))
    std_ic = float(np.std(ok, ddof=1))
    icir = (mean_ic / std_ic) if std_ic > 1e-12 else 0.0
    nw = newey_west_mean_tstat(ok, max_lags=max_lags)
    return {
        "mean_ic": round(mean_ic, 5),
        "icir": round(icir, 3),
        "ic_tstat_nw": round(float(nw["tstat_nw"]), 2),
        "n_days": int(len(ok)),
    }


def _compute_multi_seed_rank_ic_stats(
    scores: list[np.ndarray],
    target: np.ndarray,
    mask: np.ndarray,
    *,
    max_lags: int | None = None,
) -> dict[str, float]:
    """Average daily cross-sectional RankIC across independent null permutation seeds before HAC inference."""
    tgt_rk = fast_cs_rank(target, mask=mask, pct=True)
    ic_cols = [
        fast_rowwise_corr(fast_cs_rank(sc, mask=mask, pct=True), tgt_rk, min_obs=10)
        for sc in scores
    ]
    mat = np.column_stack(ic_cols)
    fin = np.isfinite(mat)
    cnt = np.sum(fin, axis=1)
    ic_bar = np.where(cnt > 0, np.sum(np.where(fin, mat, 0.0), axis=1) / np.maximum(cnt, 1), np.nan)
    ok = ic_bar[np.isfinite(ic_bar)]
    if len(ok) < 5:
        return {"mean_ic": 0.0, "icir": 0.0, "ic_tstat_nw": 0.0, "n_days": 0}
    mean_ic = float(np.mean(ok))
    std_ic = float(np.std(ok, ddof=1))
    icir = (mean_ic / std_ic) if std_ic > 1e-12 else 0.0
    nw = newey_west_mean_tstat(ok, max_lags=max_lags)
    return {
        "mean_ic": round(mean_ic, 5),
        "icir": round(icir, 3),
        "ic_tstat_nw": round(float(nw["tstat_nw"]), 2),
        "n_days": int(len(ok)),
    }


def build_causal_style_factors(
    panel_data: dict[str, np.ndarray],
    smallcap_pool: np.ndarray,
    pv_mv: np.ndarray,
    amt_20: np.ndarray,
    vol_20: np.ndarray,
    dates: pd.DatetimeIndex,
    eval_mask: np.ndarray,
) -> pd.DataFrame:
    """Construct strictly causal daily small-cap style factor returns (signal at t-1 -> return at t).

    Factors built inside `smallcap_pool` (zero external data required):
      - `MKT_SC_EW`: equal-weight small-cap pool daily return.
      - `SMB_MICRO`: smallest 20% cap minus largest 20% cap within the small-cap pool.
      - `ILLIQ`: lowest 20% 20d turnover amount minus highest 20% within the small-cap pool.
      - `REV20`: bottom 20% trailing 20d return minus top 20% trailing 20d return.
      - `LOWVOL20`: lowest 20% 20d realized volatility minus highest 20%.
      - `VAL_BP`: highest 20% book-to-price (`1 / val_pb`) minus lowest 20%.
    """
    ret = np.where(
        panel_data["traded"].astype(bool) & np.isfinite(panel_data["returns"]),
        panel_data["returns"].astype(np.float64),
        np.nan,
    )
    close_p = panel_data["close"].astype(np.float64)
    prev_c20 = ts_shift(close_p, 20)
    ret_20d = np.where((close_p > 0.0) & (prev_c20 > 0.0), close_p / np.where(prev_c20 > 0.0, prev_c20, 1.0) - 1.0, np.nan)
    pb = panel_data["val_pb"].astype(np.float64) if "val_pb" in panel_data else np.full_like(close_p, np.nan)
    val_bp = np.where(np.isfinite(pb) & (pb > 1e-4), 1.0 / np.where(pb > 1e-4, pb, 1.0), np.nan)

    # Strictly lag all factor sorts and pool membership by 1 trading day so t-1 sorts earn day-t return
    pool_lag = np.vstack([np.zeros((1, smallcap_pool.shape[1]), dtype=bool), smallcap_pool[:-1]])
    mkt_ew = safe_row_mean(ret, pool_lag)

    def _long_short_factor(signal_arr: np.ndarray, *, high_minus_low: bool = True) -> np.ndarray:
        sig_lag = ts_shift(signal_arr, 1)
        rk = fast_cs_rank(sig_lag, mask=pool_lag & np.isfinite(sig_lag), pct=True)
        hi_mask = pool_lag & np.isfinite(rk) & (rk >= 0.80)
        lo_mask = pool_lag & np.isfinite(rk) & (rk <= 0.20)
        r_hi = safe_row_mean(ret, hi_mask)
        r_lo = safe_row_mean(ret, lo_mask)
        return (r_hi - r_lo) if high_minus_low else (r_lo - r_hi)

    df_all = pd.DataFrame(
        {
            "MKT_SC_EW": mkt_ew,
            "SMB_MICRO": _long_short_factor(pv_mv, high_minus_low=False),
            "ILLIQ": _long_short_factor(amt_20, high_minus_low=False),
            "REV20": _long_short_factor(ret_20d, high_minus_low=False),
            "LOWVOL20": _long_short_factor(vol_20, high_minus_low=False),
            "VAL_BP": _long_short_factor(val_bp, high_minus_low=True),
        },
        index=dates,
    )
    return df_all.loc[eval_mask].copy()


def permute_targets_cross_sectionally(
    targets: dict[int, np.ndarray],
    pool_mask: np.ndarray,
    *,
    seed: int = 202604,
) -> dict[int, np.ndarray]:
    """Independently shuffle valid target entries within `pool_mask` on every date (null arm)."""
    rng = np.random.default_rng(int(seed))
    out: dict[int, np.ndarray] = {}
    n_t = pool_mask.shape[0]
    for h, arr in targets.items():
        shuf = np.full_like(arr, np.nan, dtype=np.float64)
        for t in range(n_t):
            idx = np.flatnonzero(pool_mask[t] & np.isfinite(arr[t]))
            if len(idx) == 0:
                continue
            vals = arr[t, idx].copy()
            rng.shuffle(vals)
            shuf[t, idx] = vals
        out[h] = shuf
    return out


def _train_right_tail_arm(
    X_packed: Any,
    sc40_mask: np.ndarray,
    train_tgts: dict[int, np.ndarray],
    vol_20: np.ndarray,
    all_dates: pd.DatetimeIndex,
    cfg: SmallCapMLConfig,
    *,
    n_seeds: int,
    use_uniqueness_weights: bool,
    extra_embargo: int,
    predict_start_idx: int,
    small_sample_mode: bool,
    feature_importance_log: list[dict[str, object]] | None = None,
    neutralize_styles: bool = False,
    ind_codes: np.ndarray | None = None,
    n_ind: int = 0,
    pv_mv: np.ndarray | None = None,
    amt_20: np.ndarray | None = None,
    tag: str,
    verbose: bool,
) -> np.ndarray:
    """Train a single right_tail_extratrees arm and return smoothed Probit ensemble score."""
    min_train_end = 80 if small_sample_mode else 160
    min_daily_obs = 15 if small_sample_mode else 60
    min_groups = 4 if small_sample_mode else 12
    min_leaf = min(cfg.et_min_data_in_leaf, 20) if small_sample_mode else cfg.et_min_data_in_leaf
    n_rounds = min(cfg.et_n_rounds, 24) if small_sample_mode else cfg.et_n_rounds
    train_window = min(cfg.train_window, 140) if small_sample_mode else cfg.train_window

    p_reg, p_cls = run_walkforward_right_tail_extratrees(
        X_packed,
        sc40_mask,
        sc40_mask,
        train_tgts,
        vol_20,
        all_dates,
        refit_months=cfg.refit_months,
        train_window=train_window,
        half_life=cfg.half_life,
        clip_low=cfg.target_clip_low,
        clip_high=cfg.target_clip_high,
        use_vol_scaled_top=cfg.use_vol_scaled_target,
        max_depth=cfg.et_max_depth,
        num_leaves=cfg.et_num_leaves,
        min_data_in_leaf=min_leaf,
        feature_fraction=0.35 if cfg.feature_set == "extended" else 0.40,
        lambda_l2=cfg.et_lambda_l2,
        n_rounds=n_rounds,
        n_seeds=max(1, int(n_seeds)),
        num_threads=cfg.num_threads,
        predict_start_idx=predict_start_idx,
        min_train_end=min_train_end,
        min_daily_obs=min_daily_obs,
        min_groups=min_groups,
        use_uniqueness_weights=use_uniqueness_weights,
        extra_embargo=extra_embargo,
        feature_importance_log=feature_importance_log,
        tag=tag,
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
    ens = cfg.right_tail_reg_weight * probit_rank_score(sc_et, sc40_mask) + cfg.right_tail_cls_weight * probit_rank_score(
        sc_cls, sc40_mask
    )
    if neutralize_styles:
        assert ind_codes is not None and pv_mv is not None and amt_20 is not None
        ens = neutralize_cross_section_styles(
            ens,
            sc40_mask,
            ind_codes,
            n_ind,
            pv_mv,
            amt_20,
            vol_20,
            min_pool_obs=20,
        )
    return rolling_mean(ens, cfg.score_smooth_days, min_p=1) if cfg.score_smooth_days > 1 else ens


def _summarize_curve_row(
    variant: str,
    tot_ret: np.ndarray,
    eval_dates: pd.DatetimeIndex,
    is_slice: np.ndarray,
    post_slice: np.ndarray,
    *,
    ic_full: float | None = None,
    ic_post: float | None = None,
    ann_to: float | None = None,
    active_eq_pct: float | None = None,
    adv_clip_pct: float | None = None,
    avg_k: float | None = None,
    trading_days_per_year: int = 242,
) -> dict[str, Any]:
    s_full = pd.Series(tot_ret, index=eval_dates)
    m_full = compute_perf_summary(s_full, trading_days_per_year)
    m_is = compute_perf_summary(s_full.iloc[is_slice], trading_days_per_year) if np.any(is_slice) else {}
    m_post = compute_perf_summary(s_full.iloc[post_slice], trading_days_per_year) if np.any(post_slice) else {}
    nw = newey_west_mean_tstat(tot_ret)
    return {
        "variant": variant,
        "o10_ic_full": round(ic_full, 5) if ic_full is not None else None,
        "o10_ic_post2022": round(ic_post, 5) if ic_post is not None else None,
        "full_cagr_pct": m_full.get("CAGR%"),
        "full_sharpe": m_full.get("Sharpe"),
        "full_mdd_pct": m_full.get("MDD%"),
        "full_nw_tstat": round(float(nw["tstat_nw"]), 2),
        "is_sharpe": m_is.get("Sharpe"),
        "post2022_cagr_pct": m_post.get("CAGR%"),
        "post2022_sharpe": m_post.get("Sharpe"),
        "post2022_mdd_pct": m_post.get("MDD%"),
        "ann_to": round(ann_to, 2) if ann_to is not None else None,
        "active_eq_pct": round(active_eq_pct, 1) if active_eq_pct is not None else None,
        "adv_clip_pct": round(adv_clip_pct, 2) if adv_clip_pct is not None else None,
        "avg_k": round(avg_k, 1) if avg_k is not None else None,
    }


def _summarize_feature_clusters(
    importance_log: list[dict[str, object]],
    feature_names: tuple[str, ...],
    is_end: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
    """Aggregate LightGBM gain share by economic cluster across early vs late refit periods."""
    if not importance_log or not feature_names:
        return [], [], 0.0
    n_f = len(feature_names)
    early_vecs: list[np.ndarray] = []
    late_vecs: list[np.ndarray] = []
    all_vecs: list[np.ndarray] = []

    for rec in importance_log:
        v = np.asarray(rec["gain_share"], dtype=np.float64)
        if len(v) != n_f:
            continue
        all_vecs.append(v)
        if str(rec["refit_date"]) <= str(is_end):
            early_vecs.append(v)
        else:
            late_vecs.append(v)

    if not all_vecs:
        return [], [], 0.0
    if not early_vecs or not late_vecs:
        mid = max(1, len(all_vecs) // 2)
        early_vecs = all_vecs[:mid]
        late_vecs = all_vecs[mid:] if mid < len(all_vecs) else all_vecs

    mean_all = np.mean(all_vecs, axis=0)
    mean_early = np.mean(early_vecs, axis=0)
    mean_late = np.mean(late_vecs, axis=0)

    corr_val = float(spearmanr(mean_early, mean_late).statistic) if n_f >= 3 else 0.0
    if not np.isfinite(corr_val):
        corr_val = 0.0

    cluster_buckets: dict[str, list[int]] = {}
    for j, fn in enumerate(feature_names):
        cl = classify_feature_cluster(fn)
        cluster_buckets.setdefault(cl, []).append(j)

    cluster_rows: list[dict[str, Any]] = []
    for cl, idxs in sorted(cluster_buckets.items()):
        e_sh = float(np.sum(mean_early[idxs]) * 100.0)
        l_sh = float(np.sum(mean_late[idxs]) * 100.0)
        a_sh = float(np.sum(mean_all[idxs]) * 100.0)
        cluster_rows.append(
            {
                "cluster": cl,
                "n_features": len(idxs),
                "full_gain_pct": round(a_sh, 2),
                "early_gain_pct": round(e_sh, 2),
                "late_gain_pct": round(l_sh, 2),
                "shift_pct_pts": round(l_sh - e_sh, 2),
            }
        )
    cluster_rows.sort(key=lambda r: float(r["full_gain_pct"]), reverse=True)

    order_top = np.argsort(-mean_all)[:15]
    top_feat_rows = [
        {
            "feature": feature_names[int(j)],
            "cluster": classify_feature_cluster(feature_names[int(j)]),
            "full_gain_pct": round(float(mean_all[int(j)] * 100.0), 2),
            "early_gain_pct": round(float(mean_early[int(j)] * 100.0), 2),
            "late_gain_pct": round(float(mean_late[int(j)] * 100.0), 2),
        }
        for j in order_top
    ]
    return cluster_rows, top_feat_rows, round(corr_val, 3)


def run_credibility_audit_lab(
    cfg: SmallCapMLConfig,
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute the complete 7-pillar institutional credibility and anti-overfitting audit."""
    t_start = time.time()
    panel_data, hetero_data, hetero_extra_data, all_dates = load_equity_research_data(cfg)
    n_t, n_s = panel_data["close"].shape
    small_sample_mode = (n_t < 420) or (n_s < 160)

    eval_start_ts = pd.Timestamp(ensure_utc(cfg.eval_start))
    eval_mask = np.asarray(all_dates >= eval_start_ts, dtype=bool)
    if cfg.eval_end is not None:
        eval_mask = eval_mask & np.asarray(all_dates <= pd.Timestamp(ensure_utc(cfg.eval_end)), dtype=bool)
    eval_dates = all_dates[eval_mask]
    predict_start_idx = int(np.flatnonzero(eval_mask)[0]) if np.any(eval_mask) else 0

    is_cutoff = pd.Timestamp(ensure_utc(cfg.is_end))
    is_slice = np.asarray(eval_dates <= is_cutoff, dtype=bool)
    post_slice = np.asarray(eval_dates > is_cutoff, dtype=bool)

    symbols = [str(s) for s in panel_data["symbols"]]
    sw_l1 = panel_data["sw_l1"]
    uniq_ind, ind_codes = np.unique(np.where(sw_l1 == "", "_OTHER", sw_l1), return_inverse=True)
    n_ind = len(uniq_ind)
    if "board" in panel_data:
        is_star = (panel_data["board"] == "star") | np.asarray([is_star_board_symbol(s) for s in symbols], dtype=bool)
    else:
        is_star = np.asarray([is_star_board_symbol(s) for s in symbols], dtype=bool)

    open_p = panel_data["open"].astype(np.float64)
    close_p = panel_data["close"].astype(np.float64)
    ret = panel_data["returns"].astype(np.float64)
    traded = panel_data["traded"].astype(bool)
    amount_full = panel_data["amount"].astype(np.float64)
    amount_clean = np.where(traded & np.isfinite(amount_full), amount_full, np.nan)
    adv_20d = rolling_mean(amount_clean, 20, min_p=5)
    exec_adv_lag = ts_shift(adv_20d, 1)
    if exec_adv_lag.shape[0] > 0:
        exec_adv_lag[0] = adv_20d[0]

    # Clean universe (raw price proxy invariant to qfq) vs Legacy universe (qfq close filter)
    cfg_clean = replace(
        cfg,
        use_raw_price_proxy=True,
        handle_target_censoring=True,
        use_lagged_exec_adv=True,
        use_aligned_etf_timeline=True,
    )
    cfg_legacy = replace(
        cfg,
        use_raw_price_proxy=False,
        handle_target_censoring=False,
        use_sample_uniqueness=False,
        use_lagged_exec_adv=False,
        use_aligned_etf_timeline=False,
    )
    univ_clean = build_causal_liquid_universe(panel_data, hetero_data, hetero_extra_data, all_dates, cfg_clean)
    univ_legacy = build_causal_liquid_universe(panel_data, hetero_data, hetero_extra_data, all_dates, cfg_legacy)

    if verbose:
        print(
            f"[CredibilityAudit] Universe ready: clean={univ_clean.tradable_universe[eval_mask].sum(axis=1).mean():.0f} "
            f"vs legacy_qfq={univ_legacy.tradable_universe[eval_mask].sum(axis=1).mean():.0f} stocks/day",
            flush=True,
        )

    # Build causal style factors before freeing valuation arrays
    style_factors_eval = build_causal_style_factors(
        panel_data,
        univ_clean.smallcap_pool,
        univ_clean.pv_mv,
        univ_clean.amt_20,
        univ_clean.vol_20,
        all_dates,
        eval_mask,
    )
    bench_sc_ew_ret = style_factors_eval["MKT_SC_EW"].to_numpy(dtype=np.float64)

    bench_extra_rets: dict[str, np.ndarray] = {}
    for b_key, b_label in (("bench_000852_SH", "benchmark_csi1000"), ("bench_932000_CSI", "benchmark_csi2000")):
        if b_key in panel_data:
            b_arr = panel_data[b_key][eval_mask].astype(np.float64)
            if len(b_arr) > 1 and np.isfinite(b_arr[0]) and b_arr[0] > 0.0:
                b_ret = np.zeros_like(b_arr)
                prev_b = b_arr[:-1]
                ok_b = np.isfinite(b_arr[1:]) & np.isfinite(prev_b) & (prev_b > 0.0)
                b_ret[1:] = np.where(ok_b, b_arr[1:] / np.where(ok_b, prev_b, 1.0) - 1.0, 0.0)
                bench_extra_rets[b_label] = b_ret

    # Build first-principles configs (pure-equity neutral low-turnover & All-Weather vol-target ERC)
    neutral_horizons = cfg.horizons if small_sample_mode else (20, 40)
    neutral_h_weights = cfg.horizon_weights if small_sample_mode else (0.50, 0.50)
    cfg_neutral = SmallCapMLConfig.parsimonious_production(
        equity_data_dir=cfg.equity_data_dir,
        macro_etf_dir=cfg.macro_etf_dir,
        panel_filename=cfg.panel_filename,
        hetero_filename=cfg.hetero_filename,
        hetero_extra_filename=cfg.hetero_extra_filename,
        eval_start=cfg.eval_start,
        eval_end=cfg.eval_end,
        is_end=cfg.is_end,
        feature_set=cfg.feature_set,
        horizons=neutral_horizons,
        horizon_weights=neutral_h_weights,
        n_seeds=cfg.n_seeds,
        num_threads=cfg.num_threads,
        trading_days_per_year=cfg.trading_days_per_year,
    )
    cfg_allweather = SmallCapMLConfig.all_weather_production(
        equity_data_dir=cfg.equity_data_dir,
        macro_etf_dir=cfg.macro_etf_dir,
        panel_filename=cfg.panel_filename,
        hetero_filename=cfg.hetero_filename,
        hetero_extra_filename=cfg.hetero_extra_filename,
        eval_start=cfg.eval_start,
        eval_end=cfg.eval_end,
        is_end=cfg.is_end,
        feature_set=cfg.feature_set,
        horizons=neutral_horizons,
        horizon_weights=neutral_h_weights,
        n_seeds=cfg.n_seeds,
        num_threads=cfg.num_threads,
        trading_days_per_year=cfg.trading_days_per_year,
    )

    # Build targets: new style-neutralized censored vs old industry-residual clean vs legacy uncensored
    raw_tgts_neutral, train_tgts_neutral = build_training_targets(
        open_p,
        ret,
        traded,
        univ_clean.limit_up_open,
        univ_clean.smallcap_pool,
        ind_codes,
        n_ind,
        cfg_neutral,
        limit_down_open=univ_clean.limit_down_open,
        pv_mv=univ_clean.pv_mv,
        amt_20=univ_clean.amt_20,
        vol_20=univ_clean.vol_20,
    )
    raw_tgts_clean, train_tgts_clean = build_training_targets(
        open_p,
        ret,
        traded,
        univ_clean.limit_up_open,
        univ_clean.smallcap_pool,
        ind_codes,
        n_ind,
        cfg_clean,
        limit_down_open=univ_clean.limit_down_open,
    )
    raw_tgts_legacy, train_tgts_legacy = build_training_targets(
        open_p,
        ret,
        traded,
        univ_legacy.limit_up_open,
        univ_legacy.smallcap_pool,
        ind_codes,
        n_ind,
        cfg_legacy,
        limit_down_open=None,
    )
    tgt_o1_clean = build_open_to_open_target(
        open_p,
        traded,
        univ_clean.limit_up_open,
        1,
        limit_down_open=univ_clean.limit_down_open,
        handle_censoring=True,
        max_exit_delay=cfg_neutral.target_censor_delay_days,
        censor_loss=cfg_neutral.target_censor_loss,
    )
    tgt_o20_clean = (
        raw_tgts_neutral[20]
        if 20 in raw_tgts_neutral
        else build_open_to_open_target(
            open_p,
            traded,
            univ_clean.limit_up_open,
            20,
            limit_down_open=univ_clean.limit_down_open,
            handle_censoring=True,
            max_exit_delay=cfg_neutral.target_censor_delay_days,
            censor_loss=cfg_neutral.target_censor_loss,
        )
    )
    tgt_o20_legacy = (
        raw_tgts_legacy[20]
        if 20 in raw_tgts_legacy
        else build_open_to_open_target(open_p, traded, univ_legacy.limit_up_open, 20, handle_censoring=False)
    )
    style_o20_clean = (
        train_tgts_neutral[20]
        if 20 in train_tgts_neutral
        else build_style_industry_residual_target(
            tgt_o20_clean,
            univ_clean.smallcap_pool,
            ind_codes,
            n_ind,
            univ_clean.pv_mv,
            univ_clean.amt_20,
            univ_clean.vol_20,
        )
    )
    del raw_tgts_neutral, raw_tgts_clean, raw_tgts_legacy
    gc.collect()

    # Build clean 84-feature matrix and train Arms 1, 2, 3 serially
    if verbose:
        print("[CredibilityAudit] Building clean 84-feature qfq-invariant packed matrix...", flush=True)
    X_clean = build_packed_smallcap_features(
        panel_data,
        hetero_data,
        hetero_extra_data,
        univ_clean.base_liquid,
        univ_clean.smallcap_pool,
        univ_clean.pv_mv,
        feature_set=cfg.feature_set,
        include_legacy_pit_bp_calc=False,
    )
    clean_feature_names = X_clean.feature_names

    primary_seeds = int(cfg.n_seeds)
    aux_seeds = min(primary_seeds, 2)
    extra_emb = int(cfg_neutral.target_censor_delay_days)
    gain_log_neutral: list[dict[str, object]] = []

    if verbose:
        print(
            f"[CredibilityAudit] [Arm 1/4] NEW First-Principles Style-Neutral 84f "
            f"(horizons={cfg_neutral.horizons}, seeds={primary_seeds}, uniq=True, extra_emb={extra_emb})...",
            flush=True,
        )
    sc_neutral = _train_right_tail_arm(
        X_clean,
        univ_clean.smallcap_pool,
        train_tgts_neutral,
        univ_clean.vol_20,
        all_dates,
        cfg_neutral,
        n_seeds=primary_seeds,
        use_uniqueness_weights=True,
        extra_embargo=extra_emb,
        predict_start_idx=predict_start_idx,
        small_sample_mode=small_sample_mode,
        feature_importance_log=gain_log_neutral,
        neutralize_styles=True,
        ind_codes=ind_codes,
        n_ind=n_ind,
        pv_mv=univ_clean.pv_mv,
        amt_20=univ_clean.amt_20,
        tag="style_neutral_lowto_84f",
        verbose=verbose,
    )

    if verbose:
        print(
            f"[CredibilityAudit] [Arm 2/4] OLD Clean 84f Industry-Residual baseline (seeds={aux_seeds})...",
            flush=True,
        )
    sc_old_clean = _train_right_tail_arm(
        X_clean,
        univ_clean.smallcap_pool,
        train_tgts_clean,
        univ_clean.vol_20,
        all_dates,
        cfg_clean,
        n_seeds=aux_seeds,
        use_uniqueness_weights=False,
        extra_embargo=extra_emb,
        predict_start_idx=predict_start_idx,
        small_sample_mode=small_sample_mode,
        tag="old_clean_84f",
        verbose=verbose,
    )

    null_perm_seeds = (202604,) if small_sample_mode else (202604, 202609)
    if verbose:
        print(
            f"[CredibilityAudit] [Arm 3/4] Null-hypothesis target-permutation check on NEW style-neutral pipeline "
            f"(perm_seeds={null_perm_seeds})...",
            flush=True,
        )
    sc_null_list: list[np.ndarray] = []
    for p_seed in null_perm_seeds:
        null_tgts = permute_targets_cross_sectionally(train_tgts_neutral, univ_clean.smallcap_pool, seed=p_seed)
        sc_null_s = _train_right_tail_arm(
            X_clean,
            univ_clean.smallcap_pool,
            null_tgts,
            univ_clean.vol_20,
            all_dates,
            cfg_neutral,
            n_seeds=1,
            use_uniqueness_weights=True,
            extra_embargo=extra_emb,
            predict_start_idx=predict_start_idx,
            small_sample_mode=small_sample_mode,
            neutralize_styles=True,
            ind_codes=ind_codes,
            n_ind=n_ind,
            pv_mv=univ_clean.pv_mv,
            amt_20=univ_clean.amt_20,
            tag=f"null_permuted_{p_seed}",
            verbose=verbose,
        )
        sc_null_list.append(sc_null_s)
        del null_tgts
        gc.collect()
    del X_clean, train_tgts_neutral, train_tgts_clean
    gc.collect()

    # Build legacy 85-feature matrix ONLY for Arm 4 (historical baseline continuity) and free immediately
    if verbose:
        print(f"[CredibilityAudit] [Arm 4/4] Legacy leaky 85f reference (seeds={aux_seeds})...", flush=True)
    X_legacy = build_packed_smallcap_features(
        panel_data,
        hetero_data,
        hetero_extra_data,
        univ_legacy.base_liquid,
        univ_legacy.smallcap_pool,
        univ_legacy.pv_mv,
        feature_set=cfg.feature_set,
        include_legacy_pit_bp_calc=(cfg.feature_set == "extended"),
    )
    sc_legacy = _train_right_tail_arm(
        X_legacy,
        univ_legacy.smallcap_pool,
        train_tgts_legacy,
        univ_legacy.vol_20,
        all_dates,
        cfg_legacy,
        n_seeds=aux_seeds,
        use_uniqueness_weights=False,
        extra_embargo=0,
        predict_start_idx=predict_start_idx,
        small_sample_mode=small_sample_mode,
        tag="legacy_leaky_85f",
        verbose=verbose,
    )
    del X_legacy, train_tgts_legacy, hetero_data, hetero_extra_data
    gc.collect()

    # Build equity risk budgets: always-on, static 60/40, Moreira-Muir vol-target, simple MA60, old state machine
    in_bear_full = compute_bear_regime_for_config(
        close_p, ret, traded, univ_clean.base_liquid, univ_clean.mv_rank, univ_clean.limit_down, replace(cfg_clean, bear_regime_mode="state_machine")
    )
    in_bear_ma60 = compute_bear_regime_for_config(
        close_p, ret, traded, univ_clean.base_liquid, univ_clean.mv_rank, univ_clean.limit_down, replace(cfg_clean, bear_regime_mode="simple_ma60")
    )
    bear_fast_exit, frozen_liq = compute_liquidity_regime_signals(
        n_t,
        mode=cfg.liquidity_regime_mode,
        margin_balance=panel_data.get("margin_balance"),
        margin_buy=panel_data.get("margin_buy"),
        amount=amount_full,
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
    eff_bear_full = in_bear_full & (~bear_fast_exit)

    budget_always_on = np.ones(n_t, dtype=np.float64)
    budget_static_60 = np.full(n_t, 0.60, dtype=np.float64)
    budget_vol_target = compute_vol_target_equity_budget(
        ret,
        traded,
        univ_clean.base_liquid,
        univ_clean.mv_rank,
        smallcap_mv_pct=cfg_allweather.smallcap_mv_pct,
        vol_target=cfg_allweather.equity_vol_target,
        min_weight=cfg_allweather.min_equity_weight,
        max_weight=cfg_allweather.max_equity_weight,
        ema_span=cfg_allweather.vol_target_ema_span,
        ann_days=cfg_allweather.trading_days_per_year,
    )
    budget_ma60 = np.where(in_bear_ma60, 0.0, 1.0)
    budget_full = np.ones(n_t, dtype=np.float64)
    budget_full = np.where(frozen_liq, float(cfg.liquidity_frozen_scale), budget_full)
    budget_full = np.where(is_april, float(cfg.april_scale), budget_full)
    budget_full = np.where(eff_bear_full, 0.0, budget_full)

    # Load ETF shields: permanent trend-free All-Weather ERC (10Y Bond + Gold), money-market, and legacy macro pool
    sh_full_legacy_all, _, _ = build_macro_shield(all_dates, cfg_legacy)
    sh_full_cc_all, sh_full_on_all, sh_full_intra_all, _, _ = build_macro_shield_aligned(all_dates, cfg_clean)
    cfg_mm = replace(cfg_clean, shield_pool="money_market_only")
    sh_mm_cc_all, sh_mm_on_all, sh_mm_intra_all, _, _ = build_macro_shield_aligned(all_dates, cfg_mm)
    sh_erc_cc_all, sh_erc_on_all, sh_erc_intra_all, _, _ = build_macro_shield_aligned(all_dates, cfg_allweather)
    zero_vec = np.zeros(len(eval_dates), dtype=np.float64)

    # Extract eval slices
    open_ev = open_p[eval_mask]
    close_ev = close_p[eval_mask]
    traded_ev = traded[eval_mask]
    amt_ev = amount_full[eval_mask]
    adv20_ev = adv_20d[eval_mask]
    exec_adv_ev = exec_adv_lag[eval_mask]
    vol20_clean_ev = univ_clean.vol_20[eval_mask]
    vol20_legacy_ev = univ_legacy.vol_20[eval_mask]
    luo_clean_ev = univ_clean.limit_up_open[eval_mask]
    ldo_clean_ev = univ_clean.limit_down_open[eval_mask]
    luo_legacy_ev = univ_legacy.limit_up_open[eval_mask]
    ldo_legacy_ev = univ_legacy.limit_down_open[eval_mask]
    entry_clean_ev = univ_clean.tradable_universe[eval_mask]
    entry_legacy_ev = univ_legacy.tradable_universe[eval_mask]
    raw_px_ev = univ_clean.raw_price_est[eval_mask] if univ_clean.raw_price_est is not None else close_ev

    min_k_old = min(cfg.adaptive_min_k, max(5, n_s // 4)) if small_sample_mode else cfg.adaptive_min_k
    min_k_new = min(cfg_neutral.adaptive_min_k, max(8, n_s // 3)) if small_sample_mode else cfg_neutral.adaptive_min_k

    def _run_sim(
        score_all: np.ndarray,
        *,
        budget_all: np.ndarray,
        legacy_sim: bool = False,
        low_turnover_mode: bool = False,
        shield_mode: str = "zero",
        capital: float = 1_000_000.0,
        slippage_bps: float = 8.0,
        impact_coeff: float = 0.0,
        open_win_frac: float = 0.15,
        max_adv_pct: float = 0.05,
        min_k_override: int | None = None,
        min_hold_override: int | None = None,
        rebal_every_override: int | None = None,
    ) -> dict[str, Any]:
        if shield_mode == "full_aligned":
            sh_ret_e = sh_full_cc_all[eval_mask]
            sh_on_e: np.ndarray | None = sh_full_on_all[eval_mask]
            sh_intra_e: np.ndarray | None = sh_full_intra_all[eval_mask]
            sh_bps = cfg_clean.effective_shield_cost_bps
        elif shield_mode == "full_legacy":
            sh_ret_e = sh_full_legacy_all[eval_mask]
            sh_on_e = None
            sh_intra_e = None
            sh_bps = cfg_legacy.effective_shield_cost_bps
        elif shield_mode == "all_weather_erc":
            sh_ret_e = sh_erc_cc_all[eval_mask]
            sh_on_e = sh_erc_on_all[eval_mask]
            sh_intra_e = sh_erc_intra_all[eval_mask]
            sh_bps = cfg_allweather.effective_shield_cost_bps
        elif shield_mode == "money_market":
            sh_ret_e = sh_mm_cc_all[eval_mask]
            sh_on_e = sh_mm_on_all[eval_mask]
            sh_intra_e = sh_mm_intra_all[eval_mask]
            sh_bps = cfg_mm.effective_shield_cost_bps
        else:
            sh_ret_e = zero_vec
            sh_on_e = zero_vec
            sh_intra_e = zero_vec
            sh_bps = 0.0

        cfg_p = cfg_neutral if low_turnover_mode else cfg
        mk = (
            int(min_k_override)
            if min_k_override is not None
            else (min_k_new if low_turnover_mode else min_k_old)
        )
        if small_sample_mode:
            mk = min(mk, max(5, n_s // 2))
        mh = int(min_hold_override) if min_hold_override is not None else int(cfg_p.min_hold_days)
        rebal_every = (
            int(rebal_every_override)
            if rebal_every_override is not None
            else (int(cfg_p.rebalance_every_days) if low_turnover_mode else 1)
        )

        return simulate_adaptive_equal_weight_backtest(
            open_eval=open_ev,
            close_eval=close_ev,
            traded_eval=traded_ev,
            amount_eval=amt_ev,
            vol20_eval=vol20_legacy_ev if legacy_sim else vol20_clean_ev,
            limit_up_open_eval=luo_legacy_ev if legacy_sim else luo_clean_ev,
            limit_down_open_eval=ldo_legacy_ev if legacy_sim else ldo_clean_ev,
            score_eval=score_all[eval_mask],
            entry_eval=entry_legacy_ev if legacy_sim else entry_clean_ev,
            adv20_eval=adv20_ev,
            regime_scale_eval=budget_all[eval_mask],
            sh_ret_eval=sh_ret_e,
            sw_l1=sw_l1,
            is_star=is_star,
            initial_capital=capital,
            min_k=mk,
            max_k=cfg_p.adaptive_max_k,
            adv_cap_pct=cfg_p.adaptive_adv_cap_pct,
            stock_adv_gate_pct=cfg_p.adaptive_stock_adv_gate_pct,
            hold_adv_relax=cfg_p.adaptive_hold_adv_relax,
            sell_buffer_mult=cfg_p.adaptive_sell_buffer_mult,
            min_hold_days=mh,
            max_ind_weight=cfg_p.max_ind_weight,
            ema_span=cfg_p.adaptive_ema_span,
            max_daily_k_step=cfg_p.adaptive_max_daily_k_step,
            rebalance_buffer_mult=cfg_p.adaptive_rebalance_buffer_mult,
            enforce_star_200_lot=cfg_p.enforce_star_200_lot,
            max_adv_pct=max_adv_pct,
            commission_bps=cfg_p.commission_bps,
            slippage_bps=slippage_bps,
            stamp_duty_bps=cfg_p.stamp_duty_bps,
            shield_cost_bps=sh_bps,
            impact_coeff=impact_coeff,
            open_window_adv_frac=open_win_frac,
            exec_adv_eval=None if legacy_sim else exec_adv_ev,
            raw_price_eval=None if legacy_sim else raw_px_ev,
            sh_on_eval=sh_on_e,
            sh_intra_eval=sh_intra_e,
            sync_held_age_to_executed=(not legacy_sim),
            rebalance_every_days=rebal_every,
            trading_days_per_year=cfg_p.trading_days_per_year,
        )

    # Compute O20 (and non-overlapping O1 for null check) RankIC diagnostics with properly matched NW lag bandwidth
    pool_c_ev = univ_clean.smallcap_pool[eval_mask]
    pool_l_ev = univ_legacy.smallcap_pool[eval_mask]
    o20_nw_lags = 15 if small_sample_mode else 42
    o1_nw_lags = max(1, int(cfg_neutral.score_smooth_days))
    ic_neutral_full = _compute_rank_ic_stats(sc_neutral[eval_mask], tgt_o20_clean[eval_mask], pool_c_ev, max_lags=o20_nw_lags)
    ic_neutral_post = (
        _compute_rank_ic_stats(
            sc_neutral[eval_mask][post_slice],
            tgt_o20_clean[eval_mask][post_slice],
            pool_c_ev[post_slice],
            max_lags=o20_nw_lags,
        )
        if np.any(post_slice)
        else {"mean_ic": 0.0, "icir": 0.0, "ic_tstat_nw": 0.0, "n_days": 0}
    )
    ic_old_full = _compute_rank_ic_stats(sc_old_clean[eval_mask], tgt_o20_clean[eval_mask], pool_c_ev, max_lags=o20_nw_lags)
    ic_old_post = (
        _compute_rank_ic_stats(
            sc_old_clean[eval_mask][post_slice],
            tgt_o20_clean[eval_mask][post_slice],
            pool_c_ev[post_slice],
            max_lags=o20_nw_lags,
        )
        if np.any(post_slice)
        else {"mean_ic": 0.0, "icir": 0.0, "ic_tstat_nw": 0.0, "n_days": 0}
    )
    ic_legacy_full = _compute_rank_ic_stats(sc_legacy[eval_mask], tgt_o20_legacy[eval_mask], pool_l_ev, max_lags=o20_nw_lags)
    ic_legacy_post = (
        _compute_rank_ic_stats(
            sc_legacy[eval_mask][post_slice],
            tgt_o20_legacy[eval_mask][post_slice],
            pool_l_ev[post_slice],
            max_lags=o20_nw_lags,
        )
        if np.any(post_slice)
        else {"mean_ic": 0.0, "icir": 0.0, "ic_tstat_nw": 0.0, "n_days": 0}
    )
    sc_null_ev_list = [s[eval_mask] for s in sc_null_list]
    ic_null_o1_full = _compute_multi_seed_rank_ic_stats(
        sc_null_ev_list, tgt_o1_clean[eval_mask], pool_c_ev, max_lags=o1_nw_lags
    )
    ic_null_full = _compute_multi_seed_rank_ic_stats(
        sc_null_ev_list, tgt_o20_clean[eval_mask], pool_c_ev, max_lags=o20_nw_lags
    )
    ic_null_post = (
        _compute_multi_seed_rank_ic_stats(
            [s[post_slice] for s in sc_null_ev_list],
            tgt_o20_clean[eval_mask][post_slice],
            pool_c_ev[post_slice],
            max_lags=o20_nw_lags,
        )
        if np.any(post_slice)
        else {"mean_ic": 0.0, "icir": 0.0, "ic_tstat_nw": 0.0, "n_days": 0}
    )

    # Pillar 1 & 2 simulations (Old vs New First-Principles Architecture)
    if verbose:
        print("[CredibilityAudit] Running Pillar 1 & 2 simulations (Old vs First-Principles All-Weather)...", flush=True)
    sim_legacy_full = _run_sim(
        sc_legacy, budget_all=budget_full, legacy_sim=True, low_turnover_mode=False, shield_mode="full_legacy",
        slippage_bps=8.0, impact_coeff=0.0, max_adv_pct=0.05,
    )
    sim_old_full = _run_sim(
        sc_old_clean, budget_all=budget_full, legacy_sim=False, low_turnover_mode=False, shield_mode="full_aligned",
        slippage_bps=8.0, impact_coeff=0.0, max_adv_pct=0.05,
    )
    sim_old_pure_8 = _run_sim(
        sc_old_clean, budget_all=budget_always_on, legacy_sim=False, low_turnover_mode=False, shield_mode="zero",
        slippage_bps=8.0, impact_coeff=0.0, max_adv_pct=0.05,
    )
    sim_old_pure_real = _run_sim(
        sc_old_clean, budget_all=budget_always_on, legacy_sim=False, low_turnover_mode=False, shield_mode="zero",
        slippage_bps=15.0, impact_coeff=0.25, open_win_frac=0.15, max_adv_pct=0.02,
    )
    sim_neutral_pure_8 = _run_sim(
        sc_neutral, budget_all=budget_always_on, legacy_sim=False, low_turnover_mode=True, shield_mode="zero",
        slippage_bps=8.0, impact_coeff=0.0, max_adv_pct=0.05,
    )
    sim_neutral_pure_real = _run_sim(
        sc_neutral, budget_all=budget_always_on, legacy_sim=False, low_turnover_mode=True, shield_mode="money_market",
        slippage_bps=15.0, impact_coeff=0.25, open_win_frac=0.15, max_adv_pct=0.02,
    )
    sim_neutral_static60 = _run_sim(
        sc_neutral, budget_all=budget_static_60, legacy_sim=False, low_turnover_mode=True, shield_mode="all_weather_erc",
        slippage_bps=15.0, impact_coeff=0.25, open_win_frac=0.15, max_adv_pct=0.02,
    )
    sim_neutral_vt_mm = _run_sim(
        sc_neutral, budget_all=budget_vol_target, legacy_sim=False, low_turnover_mode=True, shield_mode="money_market",
        slippage_bps=15.0, impact_coeff=0.25, open_win_frac=0.15, max_adv_pct=0.02,
    )
    sim_neutral_allweather = _run_sim(
        sc_neutral, budget_all=budget_vol_target, legacy_sim=False, low_turnover_mode=True, shield_mode="all_weather_erc",
        slippage_bps=15.0, impact_coeff=0.25, open_win_frac=0.15, max_adv_pct=0.02,
    )
    sim_null_pure_list = [
        _run_sim(
            s_null, budget_all=budget_always_on, legacy_sim=False, low_turnover_mode=True, shield_mode="zero",
            slippage_bps=8.0, impact_coeff=0.0, max_adv_pct=0.05,
        )
        for s_null in sc_null_list
    ]

    def _row_from_sim(name: str, sim: dict[str, Any], ic_f: float | None, ic_p: float | None, use_eq: bool = False) -> dict[str, Any]:
        r = sim["eq_ret"] if use_eq else sim["tot_ret"]
        lev = sim["eq_open_lev"]
        act_pct = float(np.mean(np.clip(lev, 0.0, 1.0)) * 100.0)
        avg_k = float(np.mean(sim["target_k"][lev > 0.05])) if np.any(lev > 0.05) else 0.0
        return _summarize_curve_row(
            name,
            r,
            eval_dates,
            is_slice,
            post_slice,
            ic_full=ic_f,
            ic_post=ic_p,
            ann_to=float(sim["ann_to"]),
            active_eq_pct=act_pct,
            adv_clip_pct=float(sim.get("adv_clip_rate", 0.0) * 100.0),
            avg_k=avg_k,
            trading_days_per_year=cfg.trading_days_per_year,
        )

    hygiene_delta_audit: list[dict[str, Any]] = [
        _row_from_sim("1_legacy_85f_full_leaks", sim_legacy_full, ic_legacy_full["mean_ic"], ic_legacy_post["mean_ic"]),
        _row_from_sim("2_old_clean_84f_pure_eq_realistic", sim_old_pure_real, ic_old_full["mean_ic"], ic_old_post["mean_ic"], use_eq=True),
        _row_from_sim("3_new_neutral_lowto_pure_eq_8bps", sim_neutral_pure_8, ic_neutral_full["mean_ic"], ic_neutral_post["mean_ic"], use_eq=True),
        _row_from_sim("4_new_neutral_lowto_pure_eq_realistic", sim_neutral_pure_real, ic_neutral_full["mean_ic"], ic_neutral_post["mean_ic"]),
        _row_from_sim("5_new_neutral_static_60_40_erc", sim_neutral_static60, ic_neutral_full["mean_ic"], ic_neutral_post["mean_ic"]),
        _row_from_sim("6_new_neutral_all_weather_voltarget", sim_neutral_allweather, ic_neutral_full["mean_ic"], ic_neutral_post["mean_ic"]),
        _summarize_curve_row("7_benchmark_smallcap_ew", bench_sc_ew_ret, eval_dates, is_slice, post_slice, active_eq_pct=100.0, trading_days_per_year=cfg.trading_days_per_year),
    ]
    for b_nm, b_r in bench_extra_rets.items():
        hygiene_delta_audit.append(
            _summarize_curve_row(b_nm, b_r, eval_dates, is_slice, post_slice, active_eq_pct=100.0, trading_days_per_year=cfg.trading_days_per_year)
        )

    # Pillar 2: 3-Layer Decoupled Attribution & STRICTLY LAGGED (T-1) Market-Timing Falsification
    neutral_excess_real = sim_neutral_pure_real["eq_ret"] - bench_sc_ew_ret
    old_excess_real = sim_old_pure_real["eq_ret"] - bench_sc_ew_ret

    decoupled_attribution: list[dict[str, Any]] = [
        _row_from_sim("layerA_new_pure_eq_realistic", sim_neutral_pure_real, ic_neutral_full["mean_ic"], ic_neutral_post["mean_ic"]),
        _summarize_curve_row("layerA_new_excess_vs_smallcap_ew_realistic", neutral_excess_real, eval_dates, is_slice, post_slice, active_eq_pct=100.0, trading_days_per_year=cfg.trading_days_per_year),
        _summarize_curve_row("layerA_old_excess_vs_smallcap_ew_realistic", old_excess_real, eval_dates, is_slice, post_slice, active_eq_pct=100.0, trading_days_per_year=cfg.trading_days_per_year),
        _row_from_sim("layerB_new_static_60_40_erc_realistic", sim_neutral_static60, ic_neutral_full["mean_ic"], ic_neutral_post["mean_ic"]),
        _row_from_sim("layerC1_new_voltarget_plus_mm_realistic", sim_neutral_vt_mm, ic_neutral_full["mean_ic"], ic_neutral_post["mean_ic"]),
        _row_from_sim("layerC2_new_voltarget_plus_erc_realistic", sim_neutral_allweather, ic_neutral_full["mean_ic"], ic_neutral_post["mean_ic"]),
        _row_from_sim("layerD_old_hindsight_timing_plus_etf_8bps", sim_old_full, ic_old_full["mean_ic"], ic_old_post["mean_ic"]),
    ]

    def _lag1_eval(b_all: np.ndarray) -> np.ndarray:
        """Strictly lag close(t) signal by 1 trading day so budget[t-1] governs day-t return."""
        lagged = np.concatenate([[b_all[0]], b_all[:-1]]) if len(b_all) > 0 else b_all
        return lagged[eval_mask]

    timing_n_perm = 200 if small_sample_mode else 500
    timing_falsification: list[dict[str, Any]] = [
        {
            "timing_rule": "simple_ma60_vs_money_market__lag1",
            **evaluate_market_timing(
                _lag1_eval(budget_ma60),
                sim_old_pure_8["eq_ret"],
                sh_mm_cc_all[eval_mask],
                switch_cost_bps=15.0,
                n_perm=timing_n_perm,
                seed=42,
                trading_days_per_year=cfg.trading_days_per_year,
            ),
        },
        {
            "timing_rule": "vol_target_vs_money_market__lag1",
            **evaluate_market_timing(
                _lag1_eval(budget_vol_target),
                sim_neutral_pure_real["eq_ret"],
                sh_mm_cc_all[eval_mask],
                switch_cost_bps=15.0,
                n_perm=timing_n_perm,
                seed=43,
                trading_days_per_year=cfg.trading_days_per_year,
            ),
        },
        {
            "timing_rule": "vol_target_vs_allweather_erc__lag1",
            **evaluate_market_timing(
                _lag1_eval(budget_vol_target),
                sim_neutral_pure_real["eq_ret"],
                sh_erc_cc_all[eval_mask],
                switch_cost_bps=15.0,
                n_perm=timing_n_perm,
                seed=44,
                trading_days_per_year=cfg.trading_days_per_year,
            ),
        },
        {
            "timing_rule": "full_state_machine_vs_money_market__lag1",
            **evaluate_market_timing(
                _lag1_eval(budget_full),
                sim_old_pure_8["eq_ret"],
                sh_mm_cc_all[eval_mask],
                switch_cost_bps=15.0,
                n_perm=timing_n_perm,
                seed=45,
                trading_days_per_year=cfg.trading_days_per_year,
            ),
        },
    ]

    # Pillar 3: Multi-Factor Idiosyncratic Alpha Attribution (Full & Post-2022)
    if verbose:
        print("[CredibilityAudit] Running Pillar 3 multi-factor OLS attribution (Newey-West HAC)...", flush=True)
    factor_attribution_rows: list[dict[str, Any]] = []
    factor_exposure_details: dict[str, Any] = {}
    attr_targets = [
        ("old_clean_84f_pure_eq_realistic__full", sim_old_pure_real["eq_ret"], np.ones(len(eval_dates), dtype=bool)),
        ("new_neutral_lowto_pure_eq_realistic__full", sim_neutral_pure_real["tot_ret"], np.ones(len(eval_dates), dtype=bool)),
        ("new_neutral_static_60_40_erc__full", sim_neutral_static60["tot_ret"], np.ones(len(eval_dates), dtype=bool)),
        ("new_neutral_all_weather_voltarget__full", sim_neutral_allweather["tot_ret"], np.ones(len(eval_dates), dtype=bool)),
    ]
    if int(np.sum(post_slice)) >= 60:
        attr_targets.extend(
            [
                ("old_clean_84f_pure_eq_realistic__post2022", sim_old_pure_real["eq_ret"], post_slice),
                ("new_neutral_lowto_pure_eq_realistic__post2022", sim_neutral_pure_real["tot_ret"], post_slice),
                ("new_neutral_static_60_40_erc__post2022", sim_neutral_static60["tot_ret"], post_slice),
                ("new_neutral_all_weather_voltarget__post2022", sim_neutral_allweather["tot_ret"], post_slice),
            ]
        )
    for label, r_vec, sl in attr_targets:
        res_ols = factor_attribution_ols(
            pd.Series(r_vec[sl], index=eval_dates[sl]),
            style_factors_eval.iloc[sl],
            trading_days_per_year=cfg.trading_days_per_year,
        )
        factor_exposure_details[label] = res_ols
        f_map = res_ols["factors"]
        factor_attribution_rows.append(
            {
                "strategy_window": label,
                "n_obs": res_ols["n_obs"],
                "ann_alpha_pct": res_ols["ann_alpha_pct"],
                "alpha_tstat_nw": res_ols["alpha_tstat_nw"],
                "alpha_pvalue_nw": res_ols["alpha_pvalue_nw"],
                "residual_ir": res_ols["residual_ir"],
                "r_squared": res_ols["r_squared"],
                "beta_mkt_sc": f_map.get("MKT_SC_EW", {}).get("beta"),
                "beta_smb_micro": f_map.get("SMB_MICRO", {}).get("beta"),
                "beta_illiq": f_map.get("ILLIQ", {}).get("beta"),
                "beta_rev20": f_map.get("REV20", {}).get("beta"),
                "beta_lowvol": f_map.get("LOWVOL20", {}).get("beta"),
                "beta_val_bp": f_map.get("VAL_BP", {}).get("beta"),
            }
        )

    # Pillar 4: Multiple-Testing Penalty Ledger & Stationary Block Bootstrap CIs
    if verbose:
        print("[CredibilityAudit] Running Pillar 4 DSR/Haircut SR & stationary block bootstrap...", flush=True)
    trial_grid = (1, 15, 50, 150, 500)
    curves_for_mt = [
        ("old_clean_84f_pure_eq_realistic", sim_old_pure_real["eq_ret"]),
        ("new_neutral_lowto_pure_eq_realistic", sim_neutral_pure_real["tot_ret"]),
        ("new_neutral_pure_eq_excess_realistic", neutral_excess_real),
        ("new_neutral_static_60_40_erc", sim_neutral_static60["tot_ret"]),
        ("new_neutral_all_weather_voltarget", sim_neutral_allweather["tot_ret"]),
    ]
    mat_mt = np.column_stack([r for _, r in curves_for_mt])
    emp_n_eff = effective_trial_count(mat_mt)

    multiple_testing_ledger: list[dict[str, Any]] = []
    bootstrap_ci_audit: list[dict[str, Any]] = []
    n_boot = 200 if small_sample_mode else 600
    for cname, r_vec in curves_for_mt:
        row_mt: dict[str, Any] = {"curve": cname}
        nw = newey_west_mean_tstat(r_vec)
        dsr_1 = deflated_sharpe_ratio(r_vec, n_trials=1, trading_days_per_year=cfg.trading_days_per_year)
        row_mt["raw_sharpe"] = dsr_1["sharpe_ann"]
        row_mt["nw_tstat"] = round(float(nw["tstat_nw"]), 2)
        row_mt["skew"] = dsr_1["skew"]
        row_mt["kurt"] = dsr_1["kurtosis"]
        for m in trial_grid:
            d_m = deflated_sharpe_ratio(r_vec, n_trials=m, trading_days_per_year=cfg.trading_days_per_year)
            row_mt[f"dsr_N{m}"] = round(float(d_m["dsr"]), 3)
        hc50 = haircut_sharpe_ratio(r_vec, n_trials=50, trading_days_per_year=cfg.trading_days_per_year)
        hc150 = haircut_sharpe_ratio(r_vec, n_trials=150, trading_days_per_year=cfg.trading_days_per_year)
        row_mt["hc_bhy_N50"] = hc50["sr_bhy"]
        row_mt["hc_bonf_N50"] = hc50["sr_bonferroni"]
        row_mt["hc_bonf_N150"] = hc150["sr_bonferroni"]
        row_mt["min_btl_N50_yr"] = deflated_sharpe_ratio(
            r_vec, n_trials=50, trading_days_per_year=cfg.trading_days_per_year
        )["min_btl_exact_years"]
        multiple_testing_ledger.append(row_mt)

        ci = stationary_block_bootstrap_ci(
            r_vec, n_boot=n_boot, avg_block_len=21.0, seed=101, trading_days_per_year=cfg.trading_days_per_year
        )
        bootstrap_ci_audit.append({"curve": cname, **ci})

    # Pillar 5: Null-Hypothesis Target-Permutation Sanity Check (dual-seed, O1 non-overlapping + O20 lag-42 HAC)
    null_eq_ret = np.mean([s["eq_ret"] for s in sim_null_pure_list], axis=0)
    null_eq_perf = compute_perf_summary(pd.Series(null_eq_ret, index=eval_dates), cfg.trading_days_per_year)
    null_excess = null_eq_ret - bench_sc_ew_ret
    null_ex_perf = compute_perf_summary(pd.Series(null_excess, index=eval_dates), cfg.trading_days_per_year)
    null_o1_tol = 0.025 if small_sample_mode else 0.008
    null_o20_tol = 0.035 if small_sample_mode else 0.015
    null_ex_sh = float(null_ex_perf.get("Sharpe", 0.0))
    null_sh_cap = 1.5 if small_sample_mode else 1.0
    # Strict zero-leak check across both non-overlapping O1 (lag=5) and overlapping O20 (lag=42) returns;
    # averaging across independent permutation seeds shrinks single-seed 480d-window noise while preserving any leak.
    null_pass = (
        (abs(float(ic_null_o1_full["mean_ic"])) < null_o1_tol)
        and (abs(float(ic_null_o1_full["ic_tstat_nw"])) < 2.5)
        and (abs(float(ic_null_full["mean_ic"])) < null_o20_tol)
        and (abs(float(ic_null_full["ic_tstat_nw"])) < 2.5)
        and (null_ex_sh < null_sh_cap)
    )
    null_permutation_check: dict[str, Any] = {
        "n_perm_seeds": len(null_perm_seeds),
        "null_o1_rank_ic_full": ic_null_o1_full["mean_ic"],
        "null_o1_tstat_nw_lag5": ic_null_o1_full["ic_tstat_nw"],
        "null_o20_rank_ic_full": ic_null_full["mean_ic"],
        "null_o20_rank_ic_post2022": ic_null_post["mean_ic"],
        "null_o20_tstat_nw_lag42": ic_null_full["ic_tstat_nw"],
        "null_pure_eq_cagr_pct": null_eq_perf.get("CAGR%"),
        "null_pure_eq_sharpe": null_eq_perf.get("Sharpe"),
        "null_excess_vs_ew_cagr_pct": null_ex_perf.get("CAGR%"),
        "null_excess_vs_ew_sharpe": null_ex_perf.get("Sharpe"),
        "status": "PASS_ZERO_LEAK_DETECTED" if null_pass else "FAIL_INVESTIGATE_PIPELINE_LEAK",
    }

    # Pillar 6: Realistic Opening Depth & Square-Root Market-Impact Stress Matrix (All-Weather, Static 60/40 & Pure-Eq)
    if verbose:
        print("[CredibilityAudit] Running Pillar 6 opening depth & market-impact stress matrix...", flush=True)
    cap_grid = (1_000_000.0, 20_000_000.0) if small_sample_mode else (1_000_000.0, 5_000_000.0, 20_000_000.0, 50_000_000.0)
    friction_grid = (
        ("opt_8bps_5adv_noimp", 8.0, 0.05, 0.0, 0.15),
        ("real_15bps_2adv_imp025", 15.0, 0.02, 0.25, 0.15),
        ("harsh_25bps_1adv_imp050", 25.0, 0.01, 0.50, 0.15),
        ("extreme_40bps_1adv_imp050", 40.0, 0.01, 0.50, 0.10),
    )
    execution_stress_matrix: list[dict[str, Any]] = []
    for cap in cap_grid:
        cap_lbl = f"{int(cap / 1_000_000)}M"
        for f_name, slp, adv_lim, imp_c, win_f in friction_grid:
            sim_st = _run_sim(
                sc_neutral,
                budget_all=budget_vol_target,
                legacy_sim=False,
                low_turnover_mode=True,
                shield_mode="all_weather_erc",
                capital=cap,
                slippage_bps=slp,
                impact_coeff=imp_c,
                open_win_frac=win_f,
                max_adv_pct=adv_lim,
            )
            row_st = _row_from_sim(f"allweather_{cap_lbl}__{f_name}", sim_st, None, None)
            row_st["capital_cny"] = int(cap)
            row_st["friction_profile"] = f_name
            execution_stress_matrix.append(row_st)

        sim_s60_st = _run_sim(
            sc_neutral,
            budget_all=budget_static_60,
            legacy_sim=False,
            low_turnover_mode=True,
            shield_mode="all_weather_erc",
            capital=cap,
            slippage_bps=15.0,
            impact_coeff=0.25,
            open_win_frac=0.15,
            max_adv_pct=0.02,
        )
        row_s60 = _row_from_sim(f"static60_erc_{cap_lbl}__real_15bps_2adv_imp025", sim_s60_st, None, None)
        row_s60["capital_cny"] = int(cap)
        row_s60["friction_profile"] = "real_15bps_2adv_imp025"
        execution_stress_matrix.append(row_s60)

        sim_pe_st = _run_sim(
            sc_neutral,
            budget_all=budget_always_on,
            legacy_sim=False,
            low_turnover_mode=True,
            shield_mode="money_market",
            capital=cap,
            slippage_bps=15.0,
            impact_coeff=0.25,
            open_win_frac=0.15,
            max_adv_pct=0.02,
        )
        row_pe = _row_from_sim(f"neutral_pure_{cap_lbl}__real_15bps_2adv_imp025", sim_pe_st, None, None)
        row_pe["capital_cny"] = int(cap)
        row_pe["friction_profile"] = "real_15bps_2adv_imp025"
        execution_stress_matrix.append(row_pe)

    # Pillar 7: Cross-Year Signal & Alpha Decay + Economic Feature-Cluster Stability (NEW Style-Neutral Model)
    if verbose:
        print("[CredibilityAudit] Running Pillar 7 yearly stability & feature-cluster drift...", flush=True)
    ic_daily_raw = fast_rowwise_corr(
        fast_cs_rank(sc_neutral[eval_mask], mask=pool_c_ev, pct=True),
        fast_cs_rank(tgt_o20_clean[eval_mask], mask=pool_c_ev, pct=True),
        min_obs=10,
    )
    ic_daily_style = fast_rowwise_corr(
        fast_cs_rank(sc_neutral[eval_mask], mask=pool_c_ev, pct=True),
        fast_cs_rank(style_o20_clean[eval_mask], mask=pool_c_ev, pct=True),
        min_obs=10,
    )
    yr_old_pure = compute_yearly_returns(pd.Series(sim_old_pure_real["eq_ret"], index=eval_dates))
    yr_new_pure = compute_yearly_returns(pd.Series(sim_neutral_pure_real["tot_ret"], index=eval_dates))
    yr_static60 = compute_yearly_returns(pd.Series(sim_neutral_static60["tot_ret"], index=eval_dates))
    yr_allweather = compute_yearly_returns(pd.Series(sim_neutral_allweather["tot_ret"], index=eval_dates))
    yr_ew = compute_yearly_returns(pd.Series(bench_sc_ew_ret, index=eval_dates))
    ic_ser = pd.Series(ic_daily_raw, index=eval_dates)
    ics_ser = pd.Series(ic_daily_style, index=eval_dates)

    yearly_alpha_stability: list[dict[str, Any]] = []
    for yr in sorted(yr_ew.index):
        m_yr = eval_dates.year == int(yr)
        ic_y = ic_ser.iloc[m_yr].dropna()
        ics_y = ics_ser.iloc[m_yr].dropna()
        r_new = float(yr_new_pure.get(yr, 0.0))
        r_ew = float(yr_ew.get(yr, 0.0))
        yearly_alpha_stability.append(
            {
                "year": int(yr),
                "o20_raw_ic": round(float(ic_y.mean()), 5) if len(ic_y) > 0 else None,
                "o20_style_resid_ic": round(float(ics_y.mean()), 5) if len(ics_y) > 0 else None,
                "old_pure_eq_real_pct": round(float(yr_old_pure.get(yr, 0.0)), 2),
                "new_neutral_pure_pct": round(r_new, 2),
                "smallcap_ew_pct": round(r_ew, 2),
                "new_excess_vs_ew_pct": round(r_new - r_ew, 2),
                "new_static_60_40_pct": round(float(yr_static60.get(yr, 0.0)), 2),
                "new_all_weather_pct": round(float(yr_allweather.get(yr, 0.0)), 2),
            }
        )

    cluster_stability, top_features_gain, imp_spearman = _summarize_feature_clusters(
        gain_log_neutral, clean_feature_names, cfg.is_end
    )

    # Pillar 8: Portfolio Construction Parameter Plateau Stability (Zero-Retraining Perturbation Audit)
    if verbose:
        print("[CredibilityAudit] Running Pillar 8 portfolio-construction parameter plateau audit...", flush=True)
    budget_vt_12 = compute_vol_target_equity_budget(
        ret, traded, univ_clean.base_liquid, univ_clean.mv_rank,
        smallcap_mv_pct=cfg_allweather.smallcap_mv_pct,
        vol_target=0.12,
        min_weight=cfg_allweather.min_equity_weight,
        max_weight=cfg_allweather.max_equity_weight,
        ema_span=cfg_allweather.vol_target_ema_span,
        ann_days=cfg.trading_days_per_year,
    )
    budget_vt_16 = compute_vol_target_equity_budget(
        ret, traded, univ_clean.base_liquid, univ_clean.mv_rank,
        smallcap_mv_pct=cfg_allweather.smallcap_mv_pct,
        vol_target=0.16,
        min_weight=cfg_allweather.min_equity_weight,
        max_weight=cfg_allweather.max_equity_weight,
        ema_span=cfg_allweather.vol_target_ema_span,
        ann_days=cfg.trading_days_per_year,
    )
    plateau_specs: list[tuple[str, np.ndarray, int | None, int | None, int | None]] = [
        ("baseline_aw_k50_w5_h20_vt14", budget_vol_target, 50, 20, 5),
        ("perturb_min_k_35", budget_vol_target, 35, 20, 5),
        ("perturb_min_k_70", budget_vol_target, 70, 20, 5),
        ("perturb_rebal_daily_1d", budget_vol_target, 50, 20, 1),
        ("perturb_rebal_biweekly_10d", budget_vol_target, 50, 20, 10),
        ("perturb_min_hold_10d", budget_vol_target, 50, 10, 5),
        ("perturb_min_hold_30d", budget_vol_target, 50, 30, 5),
        ("perturb_vol_target_12pct", budget_vt_12, 50, 20, 5),
        ("perturb_vol_target_16pct", budget_vt_16, 50, 20, 5),
        ("perturb_static_50_50_erc", np.full(n_t, 0.50, dtype=np.float64), 50, 20, 5),
        ("perturb_static_60_40_erc", budget_static_60, 50, 20, 5),
        ("perturb_static_70_30_erc", np.full(n_t, 0.70, dtype=np.float64), 50, 20, 5),
    ]
    if small_sample_mode:
        plateau_specs = [plateau_specs[0], plateau_specs[4], plateau_specs[7], plateau_specs[10]]

    parameter_plateau_audit: list[dict[str, Any]] = []
    for p_name, p_budget, p_mk, p_mh, p_rb in plateau_specs:
        sim_pl = _run_sim(
            sc_neutral,
            budget_all=p_budget,
            legacy_sim=False,
            low_turnover_mode=True,
            shield_mode="all_weather_erc",
            capital=1_000_000.0,
            slippage_bps=15.0,
            impact_coeff=0.25,
            open_win_frac=0.15,
            max_adv_pct=0.02,
            min_k_override=p_mk,
            min_hold_override=p_mh,
            rebal_every_override=p_rb,
        )
        parameter_plateau_audit.append(_row_from_sim(p_name, sim_pl, None, None))

    plateau_srs = [float(r["full_sharpe"]) for r in parameter_plateau_audit if r.get("full_sharpe") is not None]
    plateau_mdds = [float(r["full_mdd_pct"]) for r in parameter_plateau_audit if r.get("full_mdd_pct") is not None]
    plateau_min_sr = round(min(plateau_srs), 2) if plateau_srs else 0.0
    plateau_med_sr = round(float(np.median(plateau_srs)), 2) if plateau_srs else 0.0
    plateau_max_sr = round(max(plateau_srs), 2) if plateau_srs else 0.0
    plateau_worst_mdd = round(min(plateau_mdds), 2) if plateau_mdds else -100.0

    # Synthesize Pre-Registered 5-Gate Executive Decision
    pure_ols = factor_exposure_details.get("new_neutral_lowto_pure_eq_realistic__full", {})
    pure_ols_post = factor_exposure_details.get("new_neutral_lowto_pure_eq_realistic__post2022", {})
    pure_mt = next((r for r in multiple_testing_ledger if r["curve"] == "new_neutral_lowto_pure_eq_realistic"), {})
    aw_mt = next((r for r in multiple_testing_ledger if r["curve"] == "new_neutral_all_weather_voltarget"), {})
    vt_erc_timing = next((r for r in timing_falsification if r["timing_rule"] == "vol_target_vs_allweather_erc__lag1"), {})
    full_timing = next((r for r in timing_falsification if r["timing_rule"] == "full_state_machine_vs_money_market__lag1"), {})
    stress_aw_1m = next((r for r in execution_stress_matrix if r["variant"] == "allweather_1M__real_15bps_2adv_imp025"), {})

    alpha_t = float(pure_ols.get("alpha_tstat_nw", 0.0))
    post_alpha_ann = float(pure_ols_post.get("ann_alpha_pct", pure_ols.get("ann_alpha_pct", 0.0)))
    post_alpha_t = float(pure_ols_post.get("alpha_tstat_nw", alpha_t))
    dsr50_pure = float(pure_mt.get("dsr_N50", 0.0))
    dsr50_aw = float(aw_mt.get("dsr_N50", 0.0))
    aw_1m_cagr = float(stress_aw_1m.get("full_cagr_pct") or 0.0)
    aw_1m_sr = float(stress_aw_1m.get("full_sharpe") or 0.0)
    aw_1m_mdd = float(stress_aw_1m.get("full_mdd_pct") or -100.0)
    vt_perm_p = float(vt_erc_timing.get("timing_sharpe_pvalue", 1.0))
    full_timing_p = float(full_timing.get("timing_sharpe_pvalue", 1.0))

    gates = {
        "gate1_null_permutation_zero_leak": bool(null_pass),
        "gate2_neutral_alpha_tstat_gt_2": bool(alpha_t > 2.0),
        "gate3_all_weather_dsr50_gt_080": bool(dsr50_aw >= 0.80),
        "gate4_all_weather_1m_sharpe_and_mdd": bool(aw_1m_sr >= 1.0 and aw_1m_mdd >= -25.0),
        "gate5_post2022_alpha_non_negative": bool(post_alpha_ann >= 0.0),
    }
    core_passed = all(
        gates[k]
        for k in (
            "gate1_null_permutation_zero_leak",
            "gate2_neutral_alpha_tstat_gt_2",
            "gate3_all_weather_dsr50_gt_080",
            "gate4_all_weather_1m_sharpe_and_mdd",
        )
    )
    if not gates["gate1_null_permutation_zero_leak"]:
        recommendation = "NO_GO_INVESTIGATE_LEAK"
    elif core_passed and gates["gate5_post2022_alpha_non_negative"]:
        recommendation = "GO_ALL_WEATHER_SMALL_LIVE_PILOT"
    elif core_passed:
        recommendation = "CONDITIONAL_PAPER_TRADING_MONITOR_POST2022"
    elif gates["gate2_neutral_alpha_tstat_gt_2"] and aw_1m_sr >= 0.75:
        recommendation = "CONDITIONAL_PAPER_TRADING_ONLY"
    else:
        recommendation = "NO_GO_EDGE_NOT_ESTABLISHED"

    verdict_summary: dict[str, Any] = {
        "recommendation": recommendation,
        "gates": gates,
        "neutral_pure_alpha_ann_pct": pure_ols.get("ann_alpha_pct", 0.0),
        "neutral_pure_alpha_tstat_nw": alpha_t,
        "neutral_pure_post2022_alpha_pct": round(post_alpha_ann, 2),
        "neutral_pure_post2022_alpha_tstat_nw": round(post_alpha_t, 3),
        "neutral_pure_dsr_N50": dsr50_pure,
        "neutral_pure_ann_to": round(float(sim_neutral_pure_real["ann_to"]), 2),
        "all_weather_1m_realistic_cagr_pct": aw_1m_cagr,
        "all_weather_1m_realistic_sharpe": aw_1m_sr,
        "all_weather_1m_realistic_mdd_pct": aw_1m_mdd,
        "all_weather_dsr_N50": dsr50_aw,
        "all_weather_ann_to": round(float(sim_neutral_allweather["ann_to"]), 2),
        "plateau_sharpe_range": f"{plateau_min_sr}..{plateau_max_sr} (med {plateau_med_sr})",
        "plateau_worst_mdd_pct": plateau_worst_mdd,
        "vol_target_vs_erc_perm_pvalue": vt_perm_p,
        "full_timing_vs_mm_perm_pvalue": full_timing_p,
        "feature_importance_early_late_spearman": imp_spearman,
        "empirical_effective_trials_5curves": round(emp_n_eff, 2),
        "post2022_disclosure": "Post-2022 window (> 2022-12-31) has been previously observed across iterative research; treat as validation, not true blind OOS.",
    }

    elapsed_sec = round(time.time() - t_start, 1)
    if verbose:
        print(
            f"[CredibilityAudit] Completed 8-pillar audit in {elapsed_sec:.1f}s -> "
            f"verdict={recommendation} (neutral_alpha_t={alpha_t:.2f}, post2022_alpha={post_alpha_ann:+.2f}%, "
            f"AW_SR={aw_1m_sr:.2f}, AW_DSR50={dsr50_aw:.3f}, plateau={plateau_min_sr}..{plateau_max_sr}, "
            f"null={null_permutation_check['status']})",
            flush=True,
        )

    return {
        "meta": {
            "n_features_clean": len(clean_feature_names),
            "primary_n_seeds": primary_seeds,
            "aux_n_seeds": aux_seeds,
            "extra_censor_embargo_days": extra_emb,
            "eval_days": int(len(eval_dates)),
            "is_days": int(np.sum(is_slice)),
            "post2022_days": int(np.sum(post_slice)),
            "elapsed_sec": elapsed_sec,
        },
        "verdict_summary": verdict_summary,
        "hygiene_delta_audit": hygiene_delta_audit,
        "decoupled_attribution": decoupled_attribution,
        "timing_falsification": timing_falsification,
        "factor_attribution": factor_attribution_rows,
        "factor_exposure_details": factor_exposure_details,
        "multiple_testing_ledger": multiple_testing_ledger,
        "bootstrap_ci_audit": bootstrap_ci_audit,
        "null_permutation_check": null_permutation_check,
        "execution_stress_matrix": execution_stress_matrix,
        "yearly_alpha_stability": yearly_alpha_stability,
        "feature_cluster_stability": cluster_stability,
        "top_features_gain": top_features_gain,
        "parameter_plateau_audit": parameter_plateau_audit,
    }
