"""Round-5 Right-Tail Upside Model Refinement & Dual-Engine Sleeve Lab (Read-Only).

Deep-dives into the Round-4 breakthrough (`model_right_tail_upside`) with zero mutation to
production strategy code:
1. Controlled 3-lock decomposition ladder on `(10, 20, 40)` isolating:
   (a) removing volatility division (`vol20`), (b) widening right-tail clip to `[-25%, +60%]`
   & softening crasher penalty (`w_bot=0.35`), and (c) removing beta neutralization (keeping
   Shenwan L1 industry residual).
2. Full 3-model right-tail ensemble (`lgbm_regression` + `extratrees_regression` +
   `extratrees_raw_asym_classifier`, 2 seeds) across `(5, 10, 20)`, `(10, 20, 40)`, and
   `(5, 10, 20, 40)` horizons via single-pass multi-horizon prediction reuse, evaluated on
   the strongest production `prod_coupled` execution base + rank IC & Top-20 hit-rate audit.
3. Unified-account Dual-Engine Sleeve Blending (`prod_lowvol` + `upside_right_tail` held as
   separate top-K sleeves inside a single A-share realistic simulation, avoiding signal-level
   destructive interference), tested across allocation ratios and 8 bps / 20 bps slippage.
4. Targeted execution refinements: isolate `mv_graduation_only` (keep limit-up profit-taking
   while relaxing hold MV cap to 60%), score-tilted weights, top-15 concentration, and 3.5%
   rebalance drift buffer.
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
from myquant.equities.config import SmallCapMLConfig
from myquant.equities.features import (
    PackedFeatureMatrix,
    build_packed_smallcap_features,
    fast_cs_rank,
    fast_rowwise_corr,
    rolling_mean,
    rolling_sum,
)
from myquant.equities.macro_shield import (
    build_macro_shield,
    compute_bear_regime,
    compute_liquidity_regime_signals,
    overlay_idle_cash_with_etf,
)
from myquant.equities.models import (
    _compute_refit_boundaries,
    _predict_step_models,
    build_beta_ind_residual_target,
    build_industry_residual_target,
    build_open_to_open_target,
    combine_asymmetric_classifier_horizons,
    combine_gbdt_horizons,
    probit_rank_score,
    train_smallcap_ml_ensemble,
)
from myquant.equities.profit_exit_research import (
    HoldPoolMode,
    WeightMode,
    _select_is_winner,
    build_enhanced_exit_weights,
    compute_causal_price_indicators,
    compute_trade_profit_profile,
)
from myquant.equities.strategy import (
    apply_regime_state_machine,
    build_buffered_topk_weights,
    cache_to_market_panel,
    compute_perf_summary,
    compute_yearly_returns,
    count_weekly_orders,
)
from myquant.equities.universe import CausalUniverseMasks, build_causal_liquid_universe

RefinedHoldMode = Literal["prod_coupled", "keep_limitup_exit_relax_mv60"]


@dataclass(frozen=True)
class FlexibleObjectiveConfig:
    """Parameterized objective specification for controlled target-lock ablations."""

    use_vol_scaling: bool = False
    clip_low: float = -0.25
    clip_high: float = 0.60
    use_huber_blend: bool = False
    w_bot: float = 0.35
    extra_trees: bool = True
    train_classifier: bool = True
    n_seeds: int = 1
    tag: str = "flexible_gbdt"


def _gather_flexible_samples(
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
    clip_low: float = -0.25,
    clip_high: float = 0.60,
    min_train_end: int = 160,
    min_daily_obs: int = 60,
    min_groups: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Gather causal cross-sections with configurable raw return clipping and optional Sharpe labels."""
    tr_end = t0 - embargo
    if tr_end < min_train_end:
        return None
    tr_start = max(0, tr_end - train_window)
    tr_days = np.arange(tr_start, tr_end, stride)

    is_packed = isinstance(feat_stack, PackedFeatureMatrix)
    x_list: list[np.ndarray] = []
    y_raw_list: list[np.ndarray] = []
    y_shp_list: list[np.ndarray] = []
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
        v = vol20[td, idx]
        v_safe = np.where(np.isfinite(v) & (v > 0.015), v, 0.025)
        y_shp_raw = y_exc / v_safe
        y_shp = np.clip(y_shp_raw - np.mean(y_shp_raw), -4.5, 5.5)

        decay = float(np.exp(-np.log(2.0) * float(tr_end - td) / half_life))
        x_list.append(x_day)
        y_raw_list.append(y_exc)
        y_shp_list.append(y_shp)
        w_list.append(np.full(n, decay, dtype=np.float64))
        grp_list.append(n)

    if len(grp_list) < min_groups:
        return None
    return (
        np.vstack(x_list),
        np.concatenate(y_raw_list),
        np.concatenate(y_shp_list),
        np.concatenate(w_list),
        np.asarray(grp_list, dtype=np.int32),
    )


def run_walkforward_flexible_horizons(
    X_features: np.ndarray | PackedFeatureMatrix,
    train_mask: np.ndarray,
    pred_mask: np.ndarray,
    targets: dict[int, np.ndarray],
    vol20: np.ndarray,
    dates: pd.DatetimeIndex,
    cfg: SmallCapMLConfig,
    obj_cfg: FlexibleObjectiveConfig,
    *,
    predict_start_idx: int = 0,
    min_train_end: int = 160,
    min_daily_obs: int = 60,
    min_groups: int = 12,
    seed_offset: int = 503,
    verbose: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Train walk-forward per-horizon regression & optional asymmetric classifier predictions.

    Returns `(reg_preds, cls_preds)` keyed by `<obj>_h<h>` so multiple horizon blends
    can be evaluated without retraining.
    """
    n_t, n_s, _ = X_features.shape
    horizons = tuple(targets.keys())
    reg_objs: tuple[str, ...] = (
        ("huber_raw", "l2_raw", "l2_shp")
        if (obj_cfg.use_huber_blend and obj_cfg.use_vol_scaling)
        else (("l2_raw", "l2_shp") if obj_cfg.use_vol_scaling else ("l2_raw",))
    )
    out_reg = {f"{o}_h{h}": np.full((n_t, n_s), np.nan, dtype=np.float32) for h in horizons for o in reg_objs}
    out_cls = (
        {f"{hd}_h{h}": np.full((n_t, n_s), np.nan, dtype=np.float32) for h in horizons for hd in ("top15", "bot20")}
        if obj_cfg.train_classifier
        else {}
    )

    is_et = obj_cfg.extra_trees
    base_params = {
        "boosting_type": "gbdt",
        "learning_rate": 0.04,
        "num_leaves": cfg.et_num_leaves if is_et else cfg.lgbm_num_leaves,
        "max_depth": cfg.et_max_depth if is_et else cfg.lgbm_max_depth,
        "min_data_in_leaf": cfg.et_min_data_in_leaf if is_et else cfg.lgbm_min_data_in_leaf,
        "feature_fraction": 0.35 if is_et else 0.45,
        "bagging_fraction": 0.70,
        "bagging_freq": 1,
        "lambda_l1": 2.0,
        "lambda_l2": cfg.et_lambda_l2 if is_et else cfg.lgbm_lambda_l2,
        "max_bin": 63,
        "extra_trees": is_et,
        "num_threads": cfg.num_threads,
        "verbose": -1,
        "deterministic": True,
        "force_col_wise": True,
    }
    n_rounds = cfg.et_n_rounds if is_et else cfg.lgbm_n_rounds
    refit_starts = _compute_refit_boundaries(dates, cfg.refit_months)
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
            packed = _gather_flexible_samples(
                X_features,
                train_mask,
                tgt,
                vol20,
                t0,
                embargo=h + 2,
                train_window=cfg.train_window,
                stride=st_stride,
                half_life=cfg.half_life,
                clip_low=obj_cfg.clip_low,
                clip_high=obj_cfg.clip_high,
                min_train_end=min_train_end,
                min_daily_obs=min_daily_obs,
                min_groups=min_groups,
            )
            if packed is None:
                continue
            X, y_raw, y_shp, w_row, grp = packed
            seeds = tuple(seed_offset + k * 7 + h + 402 * s for s in range(obj_cfg.n_seeds))

            ds = lgb.Dataset(
                X,
                label=y_raw,
                weight=w_row,
                params={"max_bin": 63, "verbose": -1, "num_threads": cfg.num_threads},
                free_raw_data=False,
            ).construct()

            for o_nm in reg_objs:
                if o_nm == "huber_raw":
                    ds.set_label(y_raw)
                    p_obj = {**base_params, "objective": "huber", "alpha": 0.06}
                elif o_nm == "l2_raw":
                    ds.set_label(y_raw)
                    p_obj = {**base_params, "objective": "regression"}
                elif o_nm == "l2_shp":
                    ds.set_label(y_shp)
                    p_obj = {**base_params, "objective": "regression"}
                else:
                    raise ValueError(f"Unsupported objective: {o_nm}")
                step_reg[f"{o_nm}_h{h}"] = [
                    lgb.train(
                        {**p_obj, "seed": sd, "feature_fraction_seed": sd, "bagging_seed": sd},
                        ds,
                        num_boost_round=n_rounds,
                    )
                    for sd in seeds
                ]

            if obj_cfg.train_classifier:
                y_top15 = np.zeros(len(y_raw), dtype=np.float32)
                y_bot20 = np.zeros(len(y_raw), dtype=np.float32)
                y_top_src = y_shp if obj_cfg.use_vol_scaling else y_raw
                pos = 0
                for g in grp:
                    yt = y_top_src[pos : pos + g]
                    yr = y_raw[pos : pos + g]
                    y_top15[pos : pos + g] = (yt >= np.quantile(yt, 0.85)).astype(np.float32)
                    y_bot20[pos : pos + g] = (yr <= np.quantile(yr, 0.20)).astype(np.float32)
                    pos += g
                p_bin = {**base_params, "objective": "binary"}
                for hd, y_bin in (("top15", y_top15), ("bot20", y_bot20)):
                    ds.set_label(y_bin)
                    step_cls[f"{hd}_h{h}"] = [
                        lgb.train(
                            {**p_bin, "seed": sd, "feature_fraction_seed": sd, "bagging_seed": sd},
                            ds,
                            num_boost_round=n_rounds,
                        )
                        for sd in seeds
                    ]
            del ds

        if step_reg:
            _predict_step_models(X_features, pred_mask, step_reg, out_reg, max(t0, predict_start_idx), t1, cfg.num_threads)
        if step_cls:
            _predict_step_models(X_features, pred_mask, step_cls, out_cls, max(t0, predict_start_idx), t1, cfg.num_threads)

        if verbose and ((k + 1) % 9 == 0 or k == n_steps - 1):
            print(
                f"    [{obj_cfg.tag}] refit {k + 1}/{n_steps} ({dates[t0].strftime('%Y-%m-%d')}) "
                f"elapsed={time.time() - t_s:.1f}s",
                flush=True,
            )

    return out_reg, out_cls


def build_mv_relaxed_limitup_exit_hold_mask(
    univ: CausalUniverseMasks,
    cfg: SmallCapMLConfig,
    *,
    hold_mv_pct: float = 0.60,
) -> np.ndarray:
    """Keep production limit-up profit-taking while relaxing existing holdings' MV cap to `hold_mv_pct`."""
    lu_sum_5 = rolling_sum((univ.base_liquid & univ.limit_up).astype(np.float64), 5, min_p=1)
    hold_m = (
        univ.base_liquid
        & (univ.mv_rank <= hold_mv_pct)
        & (lu_sum_5 < float(cfg.max_recent_limit_ups_5d))
        & (~univ.limit_up)
    )
    if cfg.exclude_yjyg_landmine:
        hold_m = hold_m & (~univ.yjyg_landmine)
    return hold_m


def build_sleeve_equity_weights(
    score: np.ndarray,
    univ: CausalUniverseMasks,
    sw_l1: np.ndarray,
    open_p: np.ndarray,
    close_p: np.ndarray,
    indicators: dict[str, np.ndarray],
    cfg: SmallCapMLConfig,
    *,
    top_k: int = 20,
    sell_buffer_k: int = 120,
    min_hold_days: int = 10,
    max_ind_weight: float = 0.25,
    hold_mode: RefinedHoldMode = "prod_coupled",
    weight_mode: WeightMode = "equal",
    score_smooth_days: int = 2,
) -> np.ndarray:
    """Build causal daily top-K equity sleeve weights before macro regime scaling."""
    sc_sm = rolling_mean(score, score_smooth_days, min_p=1) if score_smooth_days > 1 else score
    if hold_mode == "prod_coupled" and weight_mode == "equal":
        return build_buffered_topk_weights(
            sc_sm,
            univ.tradable_universe,
            sw_l1,
            top_k=top_k,
            sell_buffer_k=sell_buffer_k,
            max_ind_weight=max_ind_weight,
            min_hold_days=min_hold_days,
            check_every=cfg.check_every,
        )

    if hold_mode == "prod_coupled":
        hp_mode: HoldPoolMode = "prod_coupled"
        hold_m = univ.tradable_universe
    else:
        hp_mode = "decouple_limitup_mv60"
        hold_m = build_mv_relaxed_limitup_exit_hold_mask(univ, cfg, hold_mv_pct=0.60)

    return build_enhanced_exit_weights(
        sc_sm,
        univ.tradable_universe,
        hold_m,
        univ.smallcap_pool,
        sw_l1,
        open_p,
        close_p,
        univ.limit_up,
        indicators,
        top_k=top_k,
        sell_buffer_k=sell_buffer_k,
        max_ind_weight=max_ind_weight,
        min_hold_days=min_hold_days,
        check_every=cfg.check_every,
        hold_pool_mode=hp_mode,
        exit_mode="rank_only",
        weight_mode=weight_mode,
    )


def build_dual_sleeve_equity_weights(
    w_upside: np.ndarray,
    w_prod: np.ndarray,
    *,
    upside_share: float,
) -> np.ndarray:
    """Combine two independently managed equity sleeves into one unified target-weight matrix."""
    if not (0.0 <= upside_share <= 1.0):
        raise ValueError("upside_share must lie in [0, 1]")
    w_u = np.where(np.isfinite(w_upside), w_upside, 0.0)
    w_p = np.where(np.isfinite(w_prod), w_prod, 0.0)
    sum_u = np.sum(w_u, axis=1)
    sum_p = np.sum(w_p, axis=1)
    prod_share = 1.0 - upside_share

    out = np.zeros_like(w_u, dtype=np.float64)
    both = (sum_u > 1e-6) & (sum_p > 1e-6)
    only_u = (sum_u > 1e-6) & (~both)
    only_p = (sum_p > 1e-6) & (~both)
    out[both] = upside_share * w_u[both] + prod_share * w_p[both]
    if upside_share > 0.0:
        out[only_u] = w_u[only_u]
    if prod_share > 0.0:
        out[only_p] = w_p[only_p]
    return out


def compute_model_ic_and_hit_diagnostics(
    model_scores: dict[str, np.ndarray],
    pool_mask: np.ndarray,
    tradable_mask: np.ndarray,
    tgt_o10: np.ndarray,
    tgt_o20: np.ndarray,
    eval_mask: np.ndarray,
    is_slice: np.ndarray,
    oos_slice: np.ndarray,
) -> list[dict[str, Any]]:
    """Evaluate Rank IC/IR on raw 10d/20d returns and Top-20 right-tail winner hit rate."""
    r_o10 = fast_cs_rank(tgt_o10, mask=pool_mask, pct=True)[eval_mask]
    r_o20 = fast_cs_rank(tgt_o20, mask=pool_mask, pct=True)[eval_mask]
    t20_eval = tgt_o20[eval_mask]
    tr_eval = tradable_mask[eval_mask]

    # Right-tail Top-15% raw 20d winner indicator within small-cap pool
    is_top15_20d = np.isfinite(r_o20) & (r_o20 >= 0.85)

    def _mean_ir(v: np.ndarray, sl: np.ndarray) -> tuple[float | None, float | None]:
        x = v[sl]
        x = x[np.isfinite(x)]
        if len(x) < 5:
            return None, None
        sd = float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
        return round(float(np.mean(x) * 100.0), 2), round(float(np.mean(x) / max(sd, 1e-8)), 2)

    rows: list[dict[str, Any]] = []
    for name, sc in model_scores.items():
        fr = fast_cs_rank(sc, mask=pool_mask, pct=True)[eval_mask]
        ic10 = fast_rowwise_corr(fr, r_o10)
        ic20 = fast_rowwise_corr(fr, r_o20)
        is_ic10, _ = _mean_ir(ic10, is_slice)
        oos_ic10, oos_ir10 = _mean_ir(ic10, oos_slice)
        is_ic20, _ = _mean_ir(ic20, is_slice)
        oos_ic20, oos_ir20 = _mean_ir(ic20, oos_slice)

        # Daily Top-20 tradable right-tail winner hit rate & mean 20d raw return (blind OOS)
        sc_eval = sc[eval_mask]
        oos_hits: list[float] = []
        oos_top20_r20: list[float] = []
        for idx_t in np.flatnonzero(oos_slice):
            ok = tr_eval[idx_t] & np.isfinite(sc_eval[idx_t]) & np.isfinite(t20_eval[idx_t])
            cands = np.flatnonzero(ok)
            if len(cands) < 20:
                continue
            top20 = cands[np.argsort(-sc_eval[idx_t, cands])[:20]]
            oos_hits.append(float(np.mean(is_top15_20d[idx_t, top20]) * 100.0))
            oos_top20_r20.append(float(np.mean(t20_eval[idx_t, top20]) * 100.0))

        rows.append(
            {
                "model": name,
                "is_o10_ic_pct": is_ic10,
                "oos_o10_ic_pct": oos_ic10,
                "oos_o10_ir": oos_ir10,
                "is_o20_ic_pct": is_ic20,
                "oos_o20_ic_pct": oos_ic20,
                "oos_o20_ir": oos_ir20,
                "oos_top20_hit_top15_pct": round(float(np.mean(oos_hits)), 2) if oos_hits else None,
                "oos_top20_mean_20d_pct": round(float(np.mean(oos_top20_r20)), 2) if oos_top20_r20 else None,
            }
        )
    return rows


def run_upside_model_research_lab(
    cfg: SmallCapMLConfig,
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run Round-5 Right-Tail Upside Refinement & Dual-Engine Sleeve Lab (strictly read-only)."""
    t0 = time.time()
    if verbose:
        print("[UpsideLab] Step 1/5: Loading panel, universe & 85-feature matrix...", flush=True)

    with np.load(cfg.panel_path, allow_pickle=False) as zp:
        panel_data = {k: zp[k] for k in zp.files if k in ALT_PANEL_KEYS}
    all_dates = pd.DatetimeIndex(pd.to_datetime(panel_data["dates_ns"], unit="ns", utc=True), name="datetime")
    n_t = len(all_dates)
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
    recent_1y_slice = np.zeros(len(eval_dates), dtype=bool)
    recent_1y_slice[max(0, len(eval_dates) - cfg.trading_days_per_year) :] = True
    first_eval_idx = int(np.flatnonzero(eval_mask)[0])
    predict_start_idx = 0 if start_ts <= pd.Timestamp("2018-01-01", tz="UTC") else max(0, first_eval_idx - 35)

    with np.load(cfg.hetero_path, allow_pickle=True) as zh1, np.load(cfg.hetero_extra_path, allow_pickle=True) as zh2:
        univ = build_causal_liquid_universe(panel_data, zh1, zh2, all_dates, cfg)
        X_sc = build_packed_smallcap_features(
            panel_data,
            zh1,
            zh2,
            univ.base_liquid,
            univ.smallcap_pool,
            univ.pv_mv,
            feature_set=cfg.feature_set,
        )

    open_p = panel_data["open"].astype(np.float64)
    high_p = panel_data["high"].astype(np.float64)
    low_p = panel_data["low"].astype(np.float64)
    close_p = panel_data["close"].astype(np.float64)
    ret = panel_data["returns"].astype(np.float64)
    traded = panel_data["traded"].astype(bool)
    amt = panel_data["amount"].astype(np.float64)
    indicators = compute_causal_price_indicators(high_p, low_p, close_p, traded)

    # Targets for horizons (5, 10, 20, 40)
    all_h = (5, 10, 20, 40)
    raw_tgts = {h: build_open_to_open_target(open_p, traded, univ.limit_up_open, h) for h in all_h}
    bind_tgts = {
        h: build_beta_ind_residual_target(raw_tgts[h], ret, traded, univ.smallcap_pool, ind_codes, n_ind)
        for h in all_h
    }
    ind_tgts = {
        h: build_industry_residual_target(raw_tgts[h], univ.smallcap_pool, ind_codes, n_ind)
        for h in all_h
    }
    tgt_o10 = raw_tgts[10]
    tgt_o20 = raw_tgts[20]
    del raw_tgts
    gc.collect()

    eff_seeds = 2 if n_t >= 400 else int(cfg.n_seeds)
    ladder_seeds = 1

    # Step 2: Train legacy baseline (2 seeds) + 3-lock decomposition ladder + full 3-model upside family (2 seeds)
    if verbose:
        print("[UpsideLab] Step 2/5: Training legacy baseline (2 seeds) & 3-lock decomposition ladder...", flush=True)
    legacy_horizons = (5, 10, 20)
    prod_cfg = replace(
        cfg,
        model_architecture="legacy_lowvol_three_tree",
        target_mode="beta_ind_residual",
        target_clip_low=-0.20,
        target_clip_high=0.30,
        use_vol_scaled_target=True,
        horizons=legacy_horizons,
        horizon_weights=(0.30, 0.45, 0.25),
        asym_bot_weight=0.50,
        n_seeds=eff_seeds,
    )
    sc_prod = train_smallcap_ml_ensemble(
        X_sc,
        univ.smallcap_pool,
        {h: bind_tgts[h] for h in legacy_horizons},
        univ.vol_20,
        all_dates,
        prod_cfg,
        predict_start_idx=predict_start_idx,
        verbose=verbose,
    )["probit_ensemble"]
    gc.collect()

    def _blend_et2(
        reg_p: dict[str, np.ndarray],
        cls_p: dict[str, np.ndarray],
        *,
        horizons: tuple[int, ...],
        horizon_weights: tuple[float, ...],
        reg_objs: tuple[str, ...],
        w_bot: float,
    ) -> np.ndarray:
        sc_r = combine_gbdt_horizons(
            reg_p, univ.smallcap_pool, horizons=horizons, horizon_weights=horizon_weights, objs=reg_objs
        )
        sc_c = combine_asymmetric_classifier_horizons(
            cls_p, univ.smallcap_pool, w_bot=w_bot, horizons=horizons, horizon_weights=horizon_weights
        )
        return 0.55 * probit_rank_score(sc_r, univ.smallcap_pool) + 0.45 * probit_rank_score(sc_c, univ.smallcap_pool)

    # Controlled 3-lock decomposition ladder on (10, 20, 40)
    h10_40 = (10, 20, 40)
    hw10_40 = (0.25, 0.45, 0.30)

    l0_reg, l0_cls = run_walkforward_flexible_horizons(
        X_sc, univ.smallcap_pool, univ.smallcap_pool, {h: bind_tgts[h] for h in h10_40}, univ.vol_20, all_dates, cfg,
        FlexibleObjectiveConfig(
            use_vol_scaling=True, clip_low=-0.20, clip_high=0.30, use_huber_blend=True, w_bot=0.50,
            extra_trees=True, train_classifier=True, n_seeds=ladder_seeds, tag="decomp_locked_10_40",
        ),
        predict_start_idx=predict_start_idx, seed_offset=601, verbose=verbose,
    )
    sc_ladder_0 = _blend_et2(
        l0_reg, l0_cls, horizons=h10_40, horizon_weights=hw10_40, reg_objs=("huber_raw", "l2_raw", "l2_shp"), w_bot=0.50
    )
    del l0_reg, l0_cls
    gc.collect()

    l1_reg, l1_cls = run_walkforward_flexible_horizons(
        X_sc, univ.smallcap_pool, univ.smallcap_pool, {h: bind_tgts[h] for h in h10_40}, univ.vol_20, all_dates, cfg,
        FlexibleObjectiveConfig(
            use_vol_scaling=False, clip_low=-0.20, clip_high=0.30, use_huber_blend=False, w_bot=0.50,
            extra_trees=True, train_classifier=True, n_seeds=ladder_seeds, tag="decomp_drop_vol_10_40",
        ),
        predict_start_idx=predict_start_idx, seed_offset=701, verbose=verbose,
    )
    sc_ladder_1 = _blend_et2(
        l1_reg, l1_cls, horizons=h10_40, horizon_weights=hw10_40, reg_objs=("l2_raw",), w_bot=0.50
    )
    del l1_reg, l1_cls
    gc.collect()

    l2_reg, l2_cls = run_walkforward_flexible_horizons(
        X_sc, univ.smallcap_pool, univ.smallcap_pool, {h: bind_tgts[h] for h in h10_40}, univ.vol_20, all_dates, cfg,
        FlexibleObjectiveConfig(
            use_vol_scaling=False, clip_low=-0.25, clip_high=0.60, use_huber_blend=False, w_bot=0.35,
            extra_trees=True, train_classifier=True, n_seeds=ladder_seeds, tag="decomp_wide_clip_10_40",
        ),
        predict_start_idx=predict_start_idx, seed_offset=801, verbose=verbose,
    )
    sc_ladder_2 = _blend_et2(
        l2_reg, l2_cls, horizons=h10_40, horizon_weights=hw10_40, reg_objs=("l2_raw",), w_bot=0.35
    )
    del l2_reg, l2_cls, bind_tgts
    gc.collect()

    # Step 3: Full 2-seed right-tail upside family (single pass across horizons 5, 10, 20, 40)
    if verbose:
        print("[UpsideLab] Step 3/5: Training full 2-seed right-tail ExtraTrees + LightGBM across (5,10,20,40)d...", flush=True)
    up_et_reg, up_et_cls = run_walkforward_flexible_horizons(
        X_sc, univ.smallcap_pool, univ.smallcap_pool, ind_tgts, univ.vol_20, all_dates, cfg,
        FlexibleObjectiveConfig(
            use_vol_scaling=False, clip_low=-0.25, clip_high=0.60, use_huber_blend=False, w_bot=0.35,
            extra_trees=True, train_classifier=True, n_seeds=eff_seeds, tag="upside_et_full4h",
        ),
        predict_start_idx=predict_start_idx, seed_offset=907, verbose=verbose,
    )
    gc.collect()

    up_lgb_reg, _ = run_walkforward_flexible_horizons(
        X_sc, univ.smallcap_pool, univ.smallcap_pool, ind_tgts, univ.vol_20, all_dates, cfg,
        FlexibleObjectiveConfig(
            use_vol_scaling=False, clip_low=-0.25, clip_high=0.60, use_huber_blend=False, w_bot=0.35,
            extra_trees=False, train_classifier=False, n_seeds=eff_seeds, tag="upside_lgbm_full4h",
        ),
        predict_start_idx=predict_start_idx, seed_offset=1009, verbose=verbose,
    )
    del X_sc, ind_tgts
    gc.collect()

    def _assemble_full3(horizons: tuple[int, ...], horizon_weights: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
        sc_et_reg = combine_gbdt_horizons(
            up_et_reg, univ.smallcap_pool, horizons=horizons, horizon_weights=horizon_weights, objs=("l2_raw",)
        )
        sc_lgb_reg = combine_gbdt_horizons(
            up_lgb_reg, univ.smallcap_pool, horizons=horizons, horizon_weights=horizon_weights, objs=("l2_raw",)
        )
        sc_et_cls = combine_asymmetric_classifier_horizons(
            up_et_cls, univ.smallcap_pool, w_bot=0.35, horizons=horizons, horizon_weights=horizon_weights
        )
        sc_et2 = 0.55 * probit_rank_score(sc_et_reg, univ.smallcap_pool) + 0.45 * probit_rank_score(
            sc_et_cls, univ.smallcap_pool
        )
        w_lgb, w_et, w_cls = cfg.model_weights
        sc_full3 = (
            w_lgb * probit_rank_score(sc_lgb_reg, univ.smallcap_pool)
            + w_et * probit_rank_score(sc_et_reg, univ.smallcap_pool)
            + w_cls * probit_rank_score(sc_et_cls, univ.smallcap_pool)
        )
        return sc_et2, sc_full3

    sc_up_et2_5_20, sc_up_full3_5_20 = _assemble_full3((5, 10, 20), (0.30, 0.45, 0.25))
    sc_up_et2_10_40, sc_up_full3_10_40 = _assemble_full3((10, 20, 40), (0.25, 0.45, 0.30))
    sc_up_et2_4h, sc_up_full3_4h = _assemble_full3((5, 10, 20, 40), (0.15, 0.30, 0.35, 0.20))
    del up_et_reg, up_et_cls, up_lgb_reg
    gc.collect()

    score_bank: dict[str, np.ndarray] = {
        "prod_baseline_3model": sc_prod,
        "decomp_locked_10_40": sc_ladder_0,
        "decomp_drop_vol_10_40": sc_ladder_1,
        "decomp_wide_clip_10_40": sc_ladder_2,
        "upside_et2_10_20_40": sc_up_et2_10_40,
        "upside_et2_5_10_20": sc_up_et2_5_20,
        "upside_et2_5_10_20_40": sc_up_et2_4h,
        "upside_full3_5_10_20": sc_up_full3_5_20,
        "upside_full3_10_20_40": sc_up_full3_10_40,
        "upside_full3_5_10_20_40": sc_up_full3_4h,
    }

    ic_rows = compute_model_ic_and_hit_diagnostics(
        score_bank,
        univ.smallcap_pool,
        univ.tradable_universe,
        tgt_o10,
        tgt_o20,
        eval_mask,
        is_slice,
        oos_slice,
    )
    del tgt_o10, tgt_o20
    gc.collect()

    # Macro regime masks & ETF shields (exact production regime, 5 bps normal and 20 bps stress)
    in_bear_prod = compute_bear_regime(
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
    bear_fe, frozen_liq = compute_liquidity_regime_signals(
        n_t,
        mode=cfg.liquidity_regime_mode,
        margin_balance=panel_data.get("margin_balance"),
        margin_buy=panel_data.get("margin_buy"),
        amount=amt,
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
    sh_ret_normal, _, _ = build_macro_shield(all_dates, cfg)
    sh_ret_stress, _, _ = build_macro_shield(all_dates, replace(cfg, shield_cost_bps=20.0))
    sh_eval_normal = sh_ret_normal[eval_mask]
    sh_eval_stress = sh_ret_stress[eval_mask]

    panel_eval = cache_to_market_panel(
        panel_data,
        idx_slice=eval_mask,
        causal_limits=(univ.limit_up, univ.limit_down, univ.limit_up_open, univ.limit_down_open),
    )
    del panel_data
    gc.collect()

    def _simulate_weights(
        w_topk_all: np.ndarray,
        *,
        name: str,
        group: str,
        rebalance_buffer: float = cfg.rebalance_buffer,
    ) -> dict[str, Any]:
        w_fin = apply_regime_state_machine(
            w_topk_all,
            in_bear_prod,
            april_mask=is_april,
            april_scale=cfg.april_scale,
            bear_fast_exit=bear_fe,
            frozen_liquidity=frozen_liq,
            frozen_scale=cfg.liquidity_frozen_scale,
        )
        scale_arr = np.sum(w_fin, axis=1)

        def _one_run(slip_bps: float, sh_eval: np.ndarray, tag_nm: str):
            sim_cfg = SimConfig(
                initial_capital=cfg.initial_capital,
                target_vol=0.25,
                use_instrument_vol_target=False,
                use_strategy_vol_target=False,
                max_leverage=1.0,
                allow_short=False,
                execution_price="next_open",
                rebalance_freq="daily",
                rebalance_buffer=rebalance_buffer,
                lock_suspended=True,
                enforce_price_limits=True,
                lot_size=cfg.lot_size,
                max_adv_pct=cfg.max_adv_pct,
                commission_bps=cfg.commission_bps,
                slippage_bps=slip_bps,
                stamp_duty_bps=cfg.stamp_duty_bps,
                trading_days_per_year=cfg.trading_days_per_year,
            )
            res = simulate_exposures(panel_eval, w_fin[eval_mask], sim_cfg, name=tag_nm)
            eq_r = res.portfolio["capital_return"].to_numpy(dtype=np.float64)
            eq_ol = res.portfolio["open_leverage"].to_numpy(dtype=np.float64)
            sh_cost = 20.0 if slip_bps >= 15.0 else cfg.effective_shield_cost_bps
            tot_r = overlay_idle_cash_with_etf(eq_r, eq_ol, sh_eval, sh_cost, aligned_at_open=True)
            ann_to = float(res.portfolio["turnover"].mean() * float(cfg.trading_days_per_year))
            return tot_r, res.units, ann_to

        r8, units8, ann_to = _one_run(cfg.slippage_bps, sh_eval_normal, name)
        r20, _, _ = _one_run(20.0, sh_eval_stress, f"{name}__20bps")

        s8 = pd.Series(r8, index=eval_dates)
        s20 = pd.Series(r20, index=eval_dates)
        m_f = compute_perf_summary(s8, cfg.trading_days_per_year)
        m_i = compute_perf_summary(s8.iloc[is_slice], cfg.trading_days_per_year) if np.any(is_slice) else {}
        m_o = compute_perf_summary(s8.iloc[oos_slice], cfg.trading_days_per_year) if np.any(oos_slice) else {}
        m_1 = compute_perf_summary(s8.iloc[recent_1y_slice], cfg.trading_days_per_year)
        m20_f = compute_perf_summary(s20, cfg.trading_days_per_year)
        m20_o = compute_perf_summary(s20.iloc[oos_slice], cfg.trading_days_per_year) if np.any(oos_slice) else {}
        yr = {str(k): float(v) for k, v in compute_yearly_returns(s8).items()}
        prof = compute_trade_profit_profile(units8, panel_eval.open)
        ord_wk = round(float(count_weekly_orders(w_fin[eval_mask], scale_arr[eval_mask] > 0.05)), 1)

        summary = {
            "variant": name,
            "group": group,
            "full_cagr_pct": m_f.get("CAGR%"),
            "full_sharpe": m_f.get("Sharpe"),
            "full_mdd_pct": m_f.get("MDD%"),
            "full_calmar": m_f.get("Calmar"),
            "is_cagr_pct": m_i.get("CAGR%"),
            "is_sharpe": m_i.get("Sharpe"),
            "is_mdd_pct": m_i.get("MDD%"),
            "oos_cagr_pct": m_o.get("CAGR%"),
            "oos_sharpe": m_o.get("Sharpe"),
            "oos_mdd_pct": m_o.get("MDD%"),
            "rec1y_ret_pct": m_1.get("Total%"),
            "slip20_full_cagr": m20_f.get("CAGR%"),
            "slip20_oos_sh": m20_o.get("Sharpe"),
            "ann_turnover": round(ann_to, 2),
            "orders_wk": ord_wk,
        }
        if verbose:
            print(
                f"  [{group:<20s}] {name:<34s} | Full={summary['full_cagr_pct']}% (Sh={summary['full_sharpe']}, "
                f"MDD={summary['full_mdd_pct']}%, Cal={summary['full_calmar']}) | "
                f"OOS={summary['oos_cagr_pct']}% (Sh={summary['oos_sharpe']}, 20bps={summary['slip20_oos_sh']}) | "
                f"Payoff={prof['payoff_ratio']} | >=20%={prof['big_win_20pct_cnt']}",
                flush=True,
            )
        return {
            "summary": summary,
            "profit_profile": {"variant": name, "group": group, **prof, "ann_turnover": round(ann_to, 2)},
            "yearly": {"variant": name, **yr},
            "oos_ret": r8[oos_slice] if np.any(oos_slice) else r8,
        }

    # Step 4: Evaluate 3-lock decomposition ladder & full 2-seed upside model architectures on prod_coupled base
    if verbose:
        print("[UpsideLab] Step 4/5: Evaluating decomposition ladder & full 3-model upside family...", flush=True)

    eval_map: dict[str, dict[str, Any]] = {}
    ladder_and_models: list[tuple[str, str, str]] = [
        ("prod_baseline_3model", "lock_decomposition", "prod_baseline_3model"),
        ("decomp_locked_10_40", "lock_decomposition", "decomp_locked_10_40"),
        ("decomp_drop_vol_10_40", "lock_decomposition", "decomp_drop_vol_10_40"),
        ("decomp_wide_clip_10_40", "lock_decomposition", "decomp_wide_clip_10_40"),
        ("decomp_keep_beta_et2_10_40", "lock_decomposition", "upside_et2_10_20_40"),
        ("upside_et2_5_10_20", "upside_architectures", "upside_et2_5_10_20"),
        ("upside_et2_5_10_20_40", "upside_architectures", "upside_et2_5_10_20_40"),
        ("upside_full3_5_10_20", "upside_architectures", "upside_full3_5_10_20"),
        ("upside_full3_10_20_40", "upside_architectures", "upside_full3_10_20_40"),
        ("upside_full3_5_10_20_40", "upside_architectures", "upside_full3_5_10_20_40"),
    ]
    w_base_cache: dict[str, np.ndarray] = {}
    for var_name, grp_name, sc_key in ladder_and_models:
        w_s = build_sleeve_equity_weights(
            score_bank[sc_key],
            univ,
            sw_l1,
            open_p,
            close_p,
            indicators,
            cfg,
            top_k=cfg.top_k,
            sell_buffer_k=cfg.sell_buffer_k,
            min_hold_days=cfg.min_hold_days,
            max_ind_weight=cfg.max_ind_weight,
            hold_mode="prod_coupled",
            weight_mode="equal",
            score_smooth_days=cfg.score_smooth_days,
        )
        w_base_cache[var_name] = w_s
        eval_map[var_name] = _simulate_weights(w_s, name=var_name, group=grp_name)

    # Strictly in-sample selection of the best right-tail upside architecture (zero OOS peeking)
    base_is_mdd = float(eval_map["prod_baseline_3model"]["summary"]["is_mdd_pct"] or -25.0)
    arch_candidates = [
        eval_map[nm]["summary"]
        for nm in (
            "decomp_keep_beta_et2_10_40",
            "upside_et2_5_10_20",
            "upside_et2_5_10_20_40",
            "upside_full3_5_10_20",
            "upside_full3_10_20_40",
            "upside_full3_5_10_20_40",
        )
    ]
    is_best_upside_var = str(_select_is_winner(arch_candidates, base_is_mdd)["variant"])
    var_to_score_key = {v: k for v, _, k in ladder_and_models}
    is_best_upside_score_key = var_to_score_key[is_best_upside_var]
    sc_champ = score_bank[is_best_upside_score_key]

    # Step 5: Unified Dual-Engine Sleeve Blending + Targeted Execution Refinements
    if verbose:
        print(
            f"[UpsideLab] Step 5/5: Running dual-engine sleeve blends & execution refinements "
            f"(IS-selected upside champion = {is_best_upside_var})...",
            flush=True,
        )

    w_prod_10 = build_sleeve_equity_weights(
        sc_prod, univ, sw_l1, open_p, close_p, indicators, cfg,
        top_k=10, sell_buffer_k=70, min_hold_days=cfg.min_hold_days,
    )
    w_prod_12 = build_sleeve_equity_weights(
        sc_prod, univ, sw_l1, open_p, close_p, indicators, cfg,
        top_k=12, sell_buffer_k=80, min_hold_days=cfg.min_hold_days,
    )
    w_prod_15 = build_sleeve_equity_weights(
        sc_prod, univ, sw_l1, open_p, close_p, indicators, cfg,
        top_k=15, sell_buffer_k=95, min_hold_days=cfg.min_hold_days,
    )

    w_up_10 = build_sleeve_equity_weights(
        sc_champ, univ, sw_l1, open_p, close_p, indicators, cfg,
        top_k=10, sell_buffer_k=70, min_hold_days=cfg.min_hold_days,
    )
    w_up_12 = build_sleeve_equity_weights(
        sc_champ, univ, sw_l1, open_p, close_p, indicators, cfg,
        top_k=12, sell_buffer_k=80, min_hold_days=cfg.min_hold_days,
    )
    w_up_15 = build_sleeve_equity_weights(
        sc_champ, univ, sw_l1, open_p, close_p, indicators, cfg,
        top_k=15, sell_buffer_k=95, min_hold_days=cfg.min_hold_days,
    )

    # Also test dual-engine sleeves with explicit upside_full3_10_20_40 (if different from IS winner)
    sleeve_specs: list[tuple[str, np.ndarray, float]] = [
        ("sleeve_70_upside15_30_prod10", build_dual_sleeve_equity_weights(w_up_15, w_prod_10, upside_share=0.70), cfg.rebalance_buffer),
        ("sleeve_50_upside12_50_prod12", build_dual_sleeve_equity_weights(w_up_12, w_prod_12, upside_share=0.50), cfg.rebalance_buffer),
        ("sleeve_50_upside10_50_prod10", build_dual_sleeve_equity_weights(w_up_10, w_prod_10, upside_share=0.50), cfg.rebalance_buffer),
        ("sleeve_30_upside10_70_prod15", build_dual_sleeve_equity_weights(w_up_10, w_prod_15, upside_share=0.30), cfg.rebalance_buffer),
    ]
    # Signal-level 50/50 blend control to verify sleeve-blending beats signal-level blending
    sc_sig_blend_50_50 = 0.50 * probit_rank_score(sc_prod, univ.smallcap_pool) + 0.50 * probit_rank_score(
        sc_champ, univ.smallcap_pool
    )
    w_sig_blend_50_50 = build_sleeve_equity_weights(
        sc_sig_blend_50_50, univ, sw_l1, open_p, close_p, indicators, cfg,
        top_k=cfg.top_k, sell_buffer_k=cfg.sell_buffer_k, min_hold_days=cfg.min_hold_days,
    )
    sleeve_specs.append(("control_signal_blend_50_50", w_sig_blend_50_50, cfg.rebalance_buffer))

    # Also add a dedicated sleeve with 10/20/40d full3 if IS picked a shorter horizon, for full transparency
    if is_best_upside_var != "upside_full3_10_20_40":
        w_up1040_10 = build_sleeve_equity_weights(
            sc_up_full3_10_40, univ, sw_l1, open_p, close_p, indicators, cfg,
            top_k=10, sell_buffer_k=70, min_hold_days=cfg.min_hold_days,
        )
        sleeve_specs.append(
            (
                "sleeve_50_full3_1040_50_prod10",
                build_dual_sleeve_equity_weights(w_up1040_10, w_prod_10, upside_share=0.50),
                cfg.rebalance_buffer,
            )
        )

    for nm, w_mat, rbuf in sleeve_specs:
        eval_map[nm] = _simulate_weights(w_mat, name=nm, group="dual_engine_sleeves", rebalance_buffer=rbuf)

    # Targeted execution refinements on IS-selected upside champion + dual 50/50 bundle
    w_up_mv60 = build_sleeve_equity_weights(
        sc_champ, univ, sw_l1, open_p, close_p, indicators, cfg,
        top_k=cfg.top_k, sell_buffer_k=cfg.sell_buffer_k, min_hold_days=cfg.min_hold_days,
        hold_mode="keep_limitup_exit_relax_mv60", weight_mode="equal",
    )
    w_up_tilted_20 = build_sleeve_equity_weights(
        sc_champ, univ, sw_l1, open_p, close_p, indicators, cfg,
        top_k=cfg.top_k, sell_buffer_k=cfg.sell_buffer_k, min_hold_days=cfg.min_hold_days,
        hold_mode="prod_coupled", weight_mode="score_tilted",
    )
    w_up_tilted_15 = build_sleeve_equity_weights(
        sc_champ, univ, sw_l1, open_p, close_p, indicators, cfg,
        top_k=15, sell_buffer_k=95, min_hold_days=cfg.min_hold_days,
        hold_mode="prod_coupled", weight_mode="score_tilted",
    )
    w_up_10_mv60_tilt = build_sleeve_equity_weights(
        sc_champ, univ, sw_l1, open_p, close_p, indicators, cfg,
        top_k=10, sell_buffer_k=70, min_hold_days=cfg.min_hold_days,
        hold_mode="keep_limitup_exit_relax_mv60", weight_mode="score_tilted",
    )
    w_prod_10_mv60_tilt = build_sleeve_equity_weights(
        sc_prod, univ, sw_l1, open_p, close_p, indicators, cfg,
        top_k=10, sell_buffer_k=70, min_hold_days=cfg.min_hold_days,
        hold_mode="keep_limitup_exit_relax_mv60", weight_mode="score_tilted",
    )
    w_dual50_mv60_tilt = build_dual_sleeve_equity_weights(w_up_10_mv60_tilt, w_prod_10_mv60_tilt, upside_share=0.50)

    exec_specs: list[tuple[str, np.ndarray, float]] = [
        ("exec_upside_relax_mv60_only", w_up_mv60, cfg.rebalance_buffer),
        ("exec_upside_score_tilted_20", w_up_tilted_20, cfg.rebalance_buffer),
        ("exec_upside_top15_equal", w_up_15, cfg.rebalance_buffer),
        ("exec_upside_top15_tilted", w_up_tilted_15, cfg.rebalance_buffer),
        ("exec_upside_drift_buffer_3p5pct", w_base_cache[is_best_upside_var], 0.035),
        ("exec_dual50_50_mv60_tilted", w_dual50_mv60_tilt, cfg.rebalance_buffer),
    ]
    for nm, w_mat, rbuf in exec_specs:
        eval_map[nm] = _simulate_weights(w_mat, name=nm, group="execution_refinements", rebalance_buffer=rbuf)

    # Compute OOS daily return correlation between production baseline and IS-selected upside champion
    r_prod_oos = eval_map["prod_baseline_3model"]["oos_ret"]
    r_up_oos = eval_map[is_best_upside_var]["oos_ret"]
    oos_corr = (
        round(float(np.corrcoef(r_prod_oos, r_up_oos)[0, 1]), 3)
        if len(r_prod_oos) > 5 and np.std(r_prod_oos) > 1e-12 and np.std(r_up_oos) > 1e-12
        else None
    )

    ordered_names = (
        [v for v, _, _ in ladder_and_models]
        + [nm for nm, _, _ in sleeve_specs]
        + [nm for nm, _, _ in exec_specs]
    )
    scorecard_rows = [eval_map[nm]["summary"] for nm in ordered_names]
    profit_rows = [eval_map[nm]["profit_profile"] for nm in ordered_names]

    yearly_keys = list(
        dict.fromkeys(
            [
                "prod_baseline_3model",
                "upside_full3_5_10_20",
                "upside_full3_10_20_40",
                "upside_full3_5_10_20_40",
                is_best_upside_var,
                "sleeve_70_upside15_30_prod10",
                "sleeve_50_upside10_50_prod10",
                "sleeve_50_upside12_50_prod12",
                "control_signal_blend_50_50",
                "exec_upside_relax_mv60_only",
                "exec_upside_score_tilted_20",
                "exec_dual50_50_mv60_tilted",
            ]
        )
    )
    yearly_rows = [eval_map[k]["yearly"] for k in yearly_keys if k in eval_map]

    elapsed = round(time.time() - t0, 1)
    if verbose:
        print(f"[UpsideLab] Completed {len(scorecard_rows)} variants in {elapsed:.1f}s.", flush=True)

    return {
        "meta": {
            "n_variants": len(scorecard_rows),
            "elapsed_sec": elapsed,
            "is_selected_upside_model": is_best_upside_var,
            "oos_corr_prod_vs_upside": oos_corr,
            "eff_seeds": eff_seeds,
        },
        "model_ic_diagnostics": ic_rows,
        "upside_scorecard": scorecard_rows,
        "trade_profit_profiles": profit_rows,
        "key_yearly_returns": yearly_rows,
    }
