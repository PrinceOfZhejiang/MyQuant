"""Round-11 Heterogeneous Denoising & Uncertainty-Control Sign-Off Lab (Read-Only).

Focused, fast (~25 min on Kaggle 4-core CPU, only 2 walk-forward models trained)
institutional sign-off laboratory built strictly on top of Round-10 findings:

1. Trains ONLY 2 walk-forward models on identical 10/20/40d industry-residual
   right-tail targets:
   - 4-seed Right-Tail ExtraTrees (tracking per-seed scores + cross-seed std).
   - 2-seed Regularized LGBM (tracking per-seed scores).
2. Runs an 11-variant controlled ablation ladder with explicit Occam's Razor
   complexity tiers:
   - Tier 0: Current production champion (`100% 4-seed ET + cov_l1_convex`).
   - Tier 1: Pure heterogeneous blend (`65/35`, `75/25`, `50/50` ET/LGBM).
   - Tier 2: Single zero-lag denoising levers directly motivated by Round-10
     losing-trade forensics:
       * Within-family cross-seed disagreement continuous alpha shrinkage.
       * Cross-family epistemic `|ET - LGBM|` disagreement alpha shrinkage.
       * Joint within-seed + cross-family uncertainty alpha shrinkage.
       * 5-day chase-surge new-entry guard (hard `ret5 > 15%` vs smooth
         continuous attenuation starting at `ret5 > 10%`, never forcing sells
         of existing winners).
       * RMT Marchenko-Pastur eigenvalue-cleaned covariance (`+10%` shrinkage).
   - Tier 3: Combined joint uncertainty shrinkage + smooth new-entry chase guard.
3. Executes full institutional production sign-off audits comparing Tier-0
   (`prod_cov_champion`), Tier-1 (`hetero_et65_lgbm35`), and the strict
   in-sample-selected champion (`<= 2022`, zero OOS peeking):
   - Before-vs-after losing-trade microstructure & disagreement forensics.
   - 6-regime Macro ETF shield de-bubbling audit (actual -> -5%/yr bear shield).
   - 0.5M-20M CNY capital capacity x 8-30 bps slippage stress grid.
   - Parameter neighborhood plateau audit around the IS-selected champion.
   - Per-seed stability, monthly win-rate, worst month & max underwater recovery.
   - Historical crisis windows & calendar-year returns (shield & 0% cash).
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
from myquant.equities.continuous_portfolio_research import (
    audit_portfolio_structure,
    build_smooth_macro_etf_shield_full,
    compute_monthly_and_underwater_profile,
)
from myquant.equities.denoising_research import (
    CovMethod,
    _gather_weighted_samples,
    compute_microstructure_flags,
    estimate_rmt_denoised_covariance,
)
from myquant.equities.features import (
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

ChaseGuardMode = Literal["none", "hard", "soft"]


@dataclass(frozen=True)
class HeteroSignOffVariantSpec:
    """Declarative specification for a Round-11 heterogeneous denoising & sign-off variant."""

    name: str
    complexity_tier: str
    description: str
    lgbm_weight: float = 0.0
    seed_disagree_coef: float = 0.0
    family_disagree_coef: float = 0.0
    chase_mode: ChaseGuardMode = "none"
    chase_hard_thresh: float = 0.15
    chase_soft_start: float = 0.10
    chase_soft_slope: float = 4.0
    cov_method: CovMethod = "lw_const_corr"


HETERO_SIGNOFF_SPECS: tuple[HeteroSignOffVariantSpec, ...] = (
    HeteroSignOffVariantSpec(
        name="prod_cov_champion",
        complexity_tier="0_prod_single_et",
        description="Live production champion: 100% 4-seed ExtraTrees + cov_l1_convex.",
        lgbm_weight=0.0,
    ),
    HeteroSignOffVariantSpec(
        name="hetero_et65_lgbm35",
        complexity_tier="1_hetero_blend_only",
        description="Round-10 IS winner: 65% 4-seed ET + 35% 2-seed Regularized LGBM, zero extra knobs.",
        lgbm_weight=0.35,
    ),
    HeteroSignOffVariantSpec(
        name="hetero_et75_lgbm25",
        complexity_tier="1_hetero_blend_only",
        description="Blend plateau check: 75% 4-seed ET + 25% 2-seed Regularized LGBM.",
        lgbm_weight=0.25,
    ),
    HeteroSignOffVariantSpec(
        name="hetero_et50_lgbm50",
        complexity_tier="1_hetero_blend_only",
        description="Blend plateau check: 50% 4-seed ET + 50% 2-seed Regularized LGBM.",
        lgbm_weight=0.50,
    ),
    HeteroSignOffVariantSpec(
        name="hetero_seed_disagree_shrink",
        complexity_tier="2_single_denoise_knob",
        description="65/35 ET+LGBM + within-family cross-seed disagreement continuous alpha shrink (0.35).",
        lgbm_weight=0.35,
        seed_disagree_coef=0.35,
    ),
    HeteroSignOffVariantSpec(
        name="hetero_family_disagree_shrink",
        complexity_tier="2_single_denoise_knob",
        description="65/35 ET+LGBM + cross-family epistemic |ET - LGBM| continuous alpha shrink (0.25).",
        lgbm_weight=0.35,
        family_disagree_coef=0.25,
    ),
    HeteroSignOffVariantSpec(
        name="hetero_joint_disagree_shrink",
        complexity_tier="2_single_denoise_knob",
        description="65/35 ET+LGBM + joint within-seed (0.25) + cross-family (0.20) alpha shrink.",
        lgbm_weight=0.35,
        seed_disagree_coef=0.25,
        family_disagree_coef=0.20,
    ),
    HeteroSignOffVariantSpec(
        name="hetero_chase_5d_hard_guard",
        complexity_tier="2_single_denoise_knob",
        description="65/35 ET+LGBM + causal 5d chase-surge hard new-entry block (ret5 > 15%, holds kept).",
        lgbm_weight=0.35,
        chase_mode="hard",
        chase_hard_thresh=0.15,
    ),
    HeteroSignOffVariantSpec(
        name="hetero_chase_5d_soft_discount",
        complexity_tier="2_single_denoise_knob",
        description="65/35 ET+LGBM + smooth new-entry chase-surge alpha attenuation (ret5 > 10%, slope=4).",
        lgbm_weight=0.35,
        chase_mode="soft",
        chase_soft_start=0.10,
        chase_soft_slope=4.0,
    ),
    HeteroSignOffVariantSpec(
        name="hetero_uncertainty_plus_chase",
        complexity_tier="3_multi_denoise_knobs",
        description="65/35 ET+LGBM + joint uncertainty shrink + smooth new-entry chase attenuation.",
        lgbm_weight=0.35,
        seed_disagree_coef=0.25,
        family_disagree_coef=0.20,
        chase_mode="soft",
        chase_soft_start=0.10,
        chase_soft_slope=4.0,
    ),
    HeteroSignOffVariantSpec(
        name="hetero_et_lgbm_rmt_cov",
        complexity_tier="2_single_denoise_knob",
        description="65/35 ET+LGBM + RMT Marchenko-Pastur eigenvalue-cleaned covariance (+10% shrinkage).",
        lgbm_weight=0.35,
        cov_method="rmt_mp_plus_shrink10",
    ),
)


def compute_causal_5d_return(close_p: np.ndarray, traded: np.ndarray) -> np.ndarray:
    """Compute strictly causal 5-trading-day close return on signal day t."""
    c = np.where(traded & np.isfinite(close_p) & (close_p > 0.0), close_p, np.nan)
    prev_c5 = pd.DataFrame(c).ffill(limit=5).shift(5).to_numpy(dtype=np.float64)
    ok = np.isfinite(c) & np.isfinite(prev_c5) & (prev_c5 > 0.0)
    return np.where(ok, c / np.where(ok, prev_c5, 1.0) - 1.0, np.nan)


def _compute_slice_probit_score(
    reg_by_h: dict[int, np.ndarray],
    cls_top_by_h: dict[int, np.ndarray],
    cls_bot_by_h: dict[int, np.ndarray],
    mask_slice: np.ndarray,
    *,
    horizons: tuple[int, ...],
    horizon_weights: tuple[float, ...],
    asym_bot_weight: float,
    reg_weight: float,
    cls_weight: float,
) -> np.ndarray:
    """Compute row-wise combined right-tail Probit score on a contiguous [p_start:t1] slice."""
    n_rows, n_s = mask_slice.shape
    reg_total = np.zeros((n_rows, n_s), dtype=np.float64)
    reg_wsum = np.zeros((n_rows, n_s), dtype=np.float64)
    cls_total = np.zeros((n_rows, n_s), dtype=np.float64)
    cls_wsum = np.zeros((n_rows, n_s), dtype=np.float64)

    for h, hw in zip(horizons, horizon_weights):
        if h in reg_by_h:
            rk = fast_cs_rank(reg_by_h[h], mask=mask_slice, pct=True)
            ok = np.isfinite(rk)
            reg_total += np.where(ok, hw * rk, 0.0)
            reg_wsum += np.where(ok, hw, 0.0)
        if h in cls_top_by_h and h in cls_bot_by_h:
            r_top = fast_cs_rank(cls_top_by_h[h], mask=mask_slice, pct=True)
            r_bot = fast_cs_rank(cls_bot_by_h[h], mask=mask_slice, pct=True)
            ok = np.isfinite(r_top) & np.isfinite(r_bot)
            comb = r_top - float(asym_bot_weight) * r_bot
            cls_total += np.where(ok, hw * comb, 0.0)
            cls_wsum += np.where(ok, hw, 0.0)

    sc_reg = np.where(reg_wsum > 0.0, reg_total / np.where(reg_wsum > 0.0, reg_wsum, 1.0), np.nan)
    sc_cls = np.where(cls_wsum > 0.0, cls_total / np.where(cls_wsum > 0.0, cls_wsum, 1.0), np.nan)
    return (
        float(reg_weight) * probit_rank_score(sc_reg, mask_slice)
        + float(cls_weight) * probit_rank_score(sc_cls, mask_slice)
    )


def run_walkforward_seed_tracked_tree_family(
    X_stack: np.ndarray | PackedFeatureMatrix,
    train_mask: np.ndarray,
    pred_mask: np.ndarray,
    targets: dict[int, np.ndarray],
    dates: pd.DatetimeIndex,
    cfg: SmallCapMLConfig,
    *,
    extra_trees: bool = True,
    embargo_extra: int = 2,
    n_seeds: int = 4,
    predict_start_idx: int = 0,
    min_train_end: int = 160,
    min_daily_obs: int = 60,
    min_groups: int = 12,
    seed_offset: int = 907,
    track_disagreement: bool = True,
    tag: str = "prod_4seed_et",
    verbose: bool = True,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray | None]:
    """Train walk-forward dual-head right-tail tree family returning ensemble, per-seed scores & disagreement.

    The ensemble Probit score is numerically identical to Round-10 (`run_walkforward_denoised_tree_model`)
    while computing per-seed Probit scores per refit slice to keep peak memory bounded.
    """
    n_t, n_s, _ = X_stack.shape
    horizons = tuple(cfg.horizons)
    eff_seeds = max(int(n_seeds), 1)
    ff = (0.35 if cfg.feature_set == "extended" else 0.40) if extra_trees else 0.45

    out_reg = {f"l2_raw_h{h}": np.full((n_t, n_s), np.nan, dtype=np.float32) for h in horizons}
    out_reg_std = (
        {f"l2_raw_h{h}": np.full((n_t, n_s), np.nan, dtype=np.float32) for h in horizons}
        if (track_disagreement and eff_seeds > 1)
        else None
    )
    out_cls = {f"{hd}_h{h}": np.full((n_t, n_s), np.nan, dtype=np.float32) for h in horizons for hd in ("top15", "bot20")}
    per_seed_scores = [np.full((n_t, n_s), np.nan, dtype=np.float32) for _ in range(eff_seeds)]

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
    p_reg = {**base_p, "objective": "regression"}
    p_cls = {**base_p, "objective": "binary"}
    n_rounds = cfg.et_n_rounds if extra_trees else cfg.lgbm_n_rounds

    is_packed = isinstance(X_stack, PackedFeatureMatrix)
    n_steps = len(refit_starts) - 1
    t_s = time.time()

    for k in range(n_steps):
        t0, t1 = refit_starts[k], refit_starts[k + 1]
        if t1 <= predict_start_idx:
            continue
        step_reg: dict[int, list[lgb.Booster]] = {}
        step_top: dict[int, list[lgb.Booster]] = {}
        step_bot: dict[int, list[lgb.Booster]] = {}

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
                min_train_end=min_train_end,
                min_daily_obs=min_daily_obs,
                min_groups=min_groups,
            )
            if packed is None:
                continue
            X_raw, y_raw, w_row, grp = packed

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
                X_raw,
                label=y_raw,
                weight=w_row,
                params={"max_bin": 63, "verbose": -1, "num_threads": cfg.num_threads},
                free_raw_data=False,
            ).construct()
            step_reg[h] = [
                lgb.train({**p_reg, "seed": sd, "feature_fraction_seed": sd, "bagging_seed": sd}, ds, num_boost_round=n_rounds)
                for sd in seeds
            ]
            ds.set_label(y_top15)
            step_top[h] = [
                lgb.train({**p_cls, "seed": sd, "feature_fraction_seed": sd, "bagging_seed": sd}, ds, num_boost_round=n_rounds)
                for sd in seeds
            ]
            ds.set_label(y_bot20)
            step_bot[h] = [
                lgb.train({**p_cls, "seed": sd, "feature_fraction_seed": sd, "bagging_seed": sd}, ds, num_boost_round=n_rounds)
                for sd in seeds
            ]
            del ds, X_raw, y_raw, w_row, y_top15, y_bot20

        p_start = max(t0, predict_start_idx)
        n_sl = t1 - p_start
        if (step_reg or step_top) and n_sl > 0:
            # Per-seed slice buffers (tiny: n_sl ~ 42 rows -> ~1 MB per horizon/seed)
            seed_reg_sl = [{h: np.full((n_sl, n_s), np.nan, dtype=np.float64) for h in step_reg} for _ in range(eff_seeds)]
            seed_top_sl = [{h: np.full((n_sl, n_s), np.nan, dtype=np.float64) for h in step_top} for _ in range(eff_seeds)]
            seed_bot_sl = [{h: np.full((n_sl, n_s), np.nan, dtype=np.float64) for h in step_bot} for _ in range(eff_seeds)]

            if is_packed:
                a0, a1 = int(X_stack.offsets[p_start]), int(X_stack.offsets[t1])
                if a1 > a0:
                    Xt_full = X_stack.values[a0:a1]
                    for h, bs in step_reg.items():
                        p_each = [b.predict(Xt_full, num_threads=cfg.num_threads) for b in bs]
                        p_mean32 = (sum(p_each) / float(len(bs))).astype(np.float32)
                        p_std32 = (
                            np.std(np.stack(p_each, axis=0), axis=0, ddof=1).astype(np.float32)
                            if (out_reg_std is not None and len(bs) > 1)
                            else None
                        )
                        key = f"l2_raw_h{h}"
                        for t in range(p_start, t1):
                            ta, tb = int(X_stack.offsets[t]), int(X_stack.offsets[t + 1])
                            if tb <= ta:
                                continue
                            cols = X_stack.col_s[ta:tb]
                            ok = pred_mask[t, cols]
                            if np.any(ok):
                                sl = slice(ta - a0, tb - a0)
                                c_ok = cols[ok]
                                out_reg[key][t, c_ok] = p_mean32[sl][ok]
                                if out_reg_std is not None and p_std32 is not None:
                                    out_reg_std[key][t, c_ok] = p_std32[sl][ok]
                                for si, pe in enumerate(p_each):
                                    seed_reg_sl[si][h][t - p_start, c_ok] = pe[sl][ok]

                    for hd_name, step_map, seed_sl in (
                        ("top15", step_top, seed_top_sl),
                        ("bot20", step_bot, seed_bot_sl),
                    ):
                        for h, bs in step_map.items():
                            p_each = [b.predict(Xt_full, num_threads=cfg.num_threads) for b in bs]
                            p_mean32 = (sum(p_each) / float(len(bs))).astype(np.float32)
                            key = f"{hd_name}_h{h}"
                            for t in range(p_start, t1):
                                ta, tb = int(X_stack.offsets[t]), int(X_stack.offsets[t + 1])
                                if tb <= ta:
                                    continue
                                cols = X_stack.col_s[ta:tb]
                                ok = pred_mask[t, cols]
                                if np.any(ok):
                                    sl = slice(ta - a0, tb - a0)
                                    c_ok = cols[ok]
                                    out_cls[key][t, c_ok] = p_mean32[sl][ok]
                                    for si, pe in enumerate(p_each):
                                        seed_sl[si][h][t - p_start, c_ok] = pe[sl][ok]
            else:
                for t in range(p_start, t1):
                    idx = np.flatnonzero(pred_mask[t])
                    if len(idx) == 0:
                        continue
                    Xt_full = X_stack[t, idx, :]
                    for h, bs in step_reg.items():
                        p_each = [b.predict(Xt_full, num_threads=cfg.num_threads) for b in bs]
                        key = f"l2_raw_h{h}"
                        out_reg[key][t, idx] = (sum(p_each) / float(len(bs))).astype(np.float32)
                        if out_reg_std is not None and len(bs) > 1:
                            out_reg_std[key][t, idx] = np.std(np.stack(p_each, axis=0), axis=0, ddof=1).astype(np.float32)
                        for si, pe in enumerate(p_each):
                            seed_reg_sl[si][h][t - p_start, idx] = pe
                    for hd_name, step_map, seed_sl in (
                        ("top15", step_top, seed_top_sl),
                        ("bot20", step_bot, seed_bot_sl),
                    ):
                        for h, bs in step_map.items():
                            p_each = [b.predict(Xt_full, num_threads=cfg.num_threads) for b in bs]
                            out_cls[f"{hd_name}_h{h}"][t, idx] = (sum(p_each) / float(len(bs))).astype(np.float32)
                            for si, pe in enumerate(p_each):
                                seed_sl[si][h][t - p_start, idx] = pe

            mask_sl = pred_mask[p_start:t1]
            for si in range(eff_seeds):
                per_seed_scores[si][p_start:t1] = _compute_slice_probit_score(
                    seed_reg_sl[si],
                    seed_top_sl[si],
                    seed_bot_sl[si],
                    mask_sl,
                    horizons=horizons,
                    horizon_weights=cfg.horizon_weights,
                    asym_bot_weight=cfg.asym_bot_weight,
                    reg_weight=cfg.right_tail_reg_weight,
                    cls_weight=cfg.right_tail_cls_weight,
                ).astype(np.float32)
            del seed_reg_sl, seed_top_sl, seed_bot_sl

        if verbose and ((k + 1) % 9 == 0 or k == n_steps - 1):
            print(
                f"    [{tag}] refit {k + 1}/{n_steps} ({dates[t0].strftime('%Y-%m-%d')}) "
                f"elapsed={time.time() - t_s:.1f}s",
                flush=True,
            )

    sc_reg = combine_gbdt_horizons(
        out_reg, pred_mask, horizons=horizons, horizon_weights=cfg.horizon_weights, objs=("l2_raw",)
    )
    sc_cls = combine_asymmetric_classifier_horizons(
        out_cls, pred_mask, w_bot=cfg.asym_bot_weight, horizons=horizons, horizon_weights=cfg.horizon_weights
    )
    probit_score = (
        cfg.right_tail_reg_weight * probit_rank_score(sc_reg, pred_mask)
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
    return probit_score, per_seed_scores, disagree_mat


def build_uncertainty_controlled_weights(
    score: np.ndarray,
    ret: np.ndarray,
    traded: np.ndarray,
    entry_mask: np.ndarray,
    hold_mask: np.ndarray,
    sw_l1: np.ndarray,
    *,
    risk_budget: np.ndarray,
    seed_disagree: np.ndarray | None = None,
    family_disagree: np.ndarray | None = None,
    ret5: np.ndarray | None = None,
    seed_disagree_coef: float = 0.0,
    family_disagree_coef: float = 0.0,
    chase_mode: ChaseGuardMode = "none",
    chase_hard_thresh: float = 0.15,
    chase_soft_start: float = 0.10,
    chase_soft_slope: float = 4.0,
    cov_method: CovMethod = "lw_const_corr",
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
    """Build daily covariance-L1 QP weights with optional continuous uncertainty & chase controls."""
    use_seed_d = (seed_disagree is not None) and (seed_disagree_coef > 0.0)
    use_fam_d = (family_disagree is not None) and (family_disagree_coef > 0.0)
    use_soft_chase = (chase_mode == "soft") and (ret5 is not None)

    eff_entry = entry_mask
    if chase_mode == "hard" and ret5 is not None:
        eff_entry = entry_mask & (~(np.isfinite(ret5) & (ret5 > float(chase_hard_thresh))))

    if cov_method == "lw_const_corr" and (not use_seed_d) and (not use_fam_d) and (not use_soft_chase):
        return build_covariance_l1_weights(
            score,
            ret,
            traded,
            eff_entry,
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
        valid_entry = eff_entry[t] & np.isfinite(sc)
        held_idx = np.flatnonzero(prev_w > 1e-4)
        valid_held = held_idx[hold_mask[t, held_idx]] if len(held_idx) > 0 else np.zeros(0, dtype=np.int64)
        entry_cands = np.flatnonzero(valid_entry)
        if len(entry_cands) < 5 and len(valid_held) == 0:
            prev_w = np.zeros(n_s, dtype=np.float64)
            w_out[t] = prev_w
            continue

        order_e = (
            entry_cands[np.argsort(-sc[entry_cands])[:candidate_pool_k]]
            if len(entry_cands) > candidate_pool_k
            else entry_cands
        )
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
        wp_c = prev_w[cands]

        # Continuous Bayesian certainty-equivalent alpha shrinkage (never flips sign)
        denom = np.ones(len(cands), dtype=np.float64)
        if use_seed_d and seed_disagree is not None:
            ds = seed_disagree[t, cands]
            ds = np.where(np.isfinite(ds), np.clip(ds, 0.0, 2.5), 0.35)
            denom = denom + float(seed_disagree_coef) * ds
        if use_fam_d and family_disagree is not None:
            df = family_disagree[t, cands]
            df = np.where(np.isfinite(df), np.clip(df, 0.0, 3.0), 0.50)
            denom = denom + float(family_disagree_coef) * df
        if use_soft_chase and ret5 is not None:
            # Apply smooth chase-surge attenuation ONLY to non-held new entries (never force-sell winners)
            r5 = ret5[t, cands]
            excess_r5 = np.where(np.isfinite(r5), np.maximum(r5 - float(chase_soft_start), 0.0), 0.0)
            is_new = wp_c <= 1e-4
            denom = denom + np.where(is_new, float(chase_soft_slope) * excess_r5, 0.0)

        alpha_c = np.where(alpha_c > 0.0, alpha_c / denom, alpha_c)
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


def audit_extended_trade_forensics(
    variant_name: str,
    units: np.ndarray,
    open_p: np.ndarray,
    micro_flags: dict[str, np.ndarray],
    seed_disagree_eval: np.ndarray | None,
    family_disagree_eval: np.ndarray | None,
) -> list[dict[str, Any]]:
    """Attribute every closed trade to entry-day microstructure & model-disagreement buckets."""
    n_t, n_s = units.shape
    sd_high = np.zeros((n_t, n_s), dtype=bool)
    if seed_disagree_eval is not None:
        rk = fast_cs_rank(seed_disagree_eval, pct=True)
        sd_high = np.isfinite(rk) & (rk >= 0.75)

    fd_high = np.zeros((n_t, n_s), dtype=bool)
    if family_disagree_eval is not None:
        rk = fast_cs_rank(family_disagree_eval, pct=True)
        fd_high = np.isfinite(rk) & (rk >= 0.75)

    buckets: dict[str, list[float]] = {
        "all_closed_trades": [],
        "chase_surge_5d": [],
        "high_seed_disagree": [],
        "high_family_disagree": [],
        "falling_knife": [],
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
                    for k in ("chase_surge_5d", "falling_knife"):
                        if bool(micro_flags[k][t_sig, s]):
                            buckets[k].append(r)
                            hit_any = True
                    if bool(sd_high[t_sig, s]):
                        buckets["high_seed_disagree"].append(r)
                        hit_any = True
                    if bool(fd_high[t_sig, s]):
                        buckets["high_family_disagree"].append(r)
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
            rows.append({"variant": variant_name, "entry_bucket": nm, "n_trades": 0, "share_pct": 0.0})
            continue
        rows.append(
            {
                "variant": variant_name,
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


def _select_is_champion(rows: list[dict[str, Any]], *, exclude_names: set[str] | None = None) -> str:
    """Select best candidate strictly by in-sample risk-adjusted composite (zero OOS peeking)."""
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


def run_hetero_denoising_signoff_lab(
    cfg: SmallCapMLConfig,
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute Round-11 Heterogeneous Denoising & Uncertainty-Control Institutional Sign-Off Lab."""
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
    lgbm_seeds = 2 if is_full_history else int(cfg.n_seeds)

    if verbose:
        print(
            f"[HeteroSignOff] Starting Round-11 Heterogeneous Denoising & Sign-Off Lab "
            f"({all_dates[0].date()}..{all_dates[-1].date()}, et_seeds={rt_seeds}, lgbm_seeds={lgbm_seeds})...",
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
    ret5 = compute_causal_5d_return(close_p, traded)

    # 2. Same 10/20/40d industry-residual targets for both families
    raw_std = {h: build_open_to_open_target(open_p, traded, univ.limit_up_open, h) for h in cfg.horizons}
    ind_std = {
        h: build_industry_residual_target(raw_std[h], univ.smallcap_pool, ind_codes, n_ind) for h in cfg.horizons
    }
    tgt_eval_o10 = raw_std[10] if 10 in raw_std else build_open_to_open_target(open_p, traded, univ.limit_up_open, 10)
    del raw_std

    min_tr_end = 160 if is_full_history else 100
    min_obs = 60 if is_full_history else 20
    min_grps = 12 if is_full_history else 5
    cfg_rt = replace(cfg, n_seeds=rt_seeds)

    # 3. Strictly serial training of ONLY 2 walk-forward model families
    if verbose:
        print("  [1/2] Training 4-seed right-tail ExtraTrees (with per-seed tracking)...", flush=True)
    sc_et, et_seed_scores, seed_disagree = run_walkforward_seed_tracked_tree_family(
        X_features,
        univ.smallcap_pool,
        univ.smallcap_pool,
        ind_std,
        all_dates,
        cfg_rt,
        extra_trees=True,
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
        print("  [2/2] Training 2-seed same-target Regularized LGBM (with per-seed tracking)...", flush=True)
    sc_lgbm, lgbm_seed_scores, _ = run_walkforward_seed_tracked_tree_family(
        X_features,
        univ.smallcap_pool,
        univ.smallcap_pool,
        ind_std,
        all_dates,
        cfg_rt,
        extra_trees=False,
        embargo_extra=2,
        n_seeds=lgbm_seeds,
        predict_start_idx=predict_start_idx,
        min_train_end=min_tr_end,
        min_daily_obs=min_obs,
        min_groups=min_grps,
        seed_offset=1301,
        track_disagreement=False,
        tag="same_target_lgbm",
        verbose=verbose,
    )
    del X_features, ind_std
    gc.collect()

    def _smooth(arr: np.ndarray) -> np.ndarray:
        return rolling_mean(arr.astype(np.float64), cfg.score_smooth_days, min_p=1) if cfg.score_smooth_days > 1 else arr.astype(np.float64)

    sc_et_sm = _smooth(sc_et)
    sc_lgbm_sm = _smooth(sc_lgbm)
    family_disagree = np.where(
        univ.smallcap_pool & np.isfinite(sc_et_sm) & np.isfinite(sc_lgbm_sm),
        np.abs(sc_et_sm - sc_lgbm_sm),
        np.nan,
    )

    # Precompute Rank IC10 / IR10 per lgbm_weight used
    r_o10 = fast_cs_rank(tgt_eval_o10, mask=univ.smallcap_pool, pct=True)[eval_mask]
    ic_cache: dict[float, dict[str, float | None]] = {}

    def _get_blended_raw_and_smooth(lgbm_w: float) -> tuple[np.ndarray, np.ndarray]:
        w = float(lgbm_w)
        if w <= 0.0:
            raw_b, sm_b = sc_et, sc_et_sm
        elif w >= 1.0:
            raw_b, sm_b = sc_lgbm, sc_lgbm_sm
        else:
            raw_b = (1.0 - w) * sc_et + w * sc_lgbm
            sm_b = (1.0 - w) * sc_et_sm + w * sc_lgbm_sm
        if w not in ic_cache:
            fr = fast_cs_rank(raw_b, mask=univ.smallcap_pool, pct=True)[eval_mask]
            v = fast_rowwise_corr(fr, r_o10)
            vis = v[is_slice]
            vis = vis[np.isfinite(vis)]
            voos = v[oos_slice]
            voos = voos[np.isfinite(voos)]
            ic_cache[w] = {
                "is_ic10_pct": round(float(np.mean(vis) * 100.0), 2) if len(vis) >= 5 else None,
                "oos_ic10_pct": round(float(np.mean(voos) * 100.0), 2) if len(voos) >= 5 else None,
                "oos_ir10": round(float(np.mean(voos) / max(float(np.std(voos, ddof=1)), 1e-6)), 2) if len(voos) >= 5 else None,
            }
        return raw_b, sm_b

    # 4. Macro regime budget & 6-regime shield stress series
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
    smooth_sh_5_full, _, _ = build_smooth_macro_etf_shield_full(
        all_dates, cfg, cost_bps=cfg.effective_shield_cost_bps
    )
    shield_regimes_normal: dict[str, tuple[np.ndarray, float]] = {
        "actual_macro_shield": (shields_dict["normal"]["actual_macro_shield"][eval_mask], cfg.effective_shield_cost_bps),
        "smooth_full_sat_shield": (smooth_sh_5_full[eval_mask], cfg.effective_shield_cost_bps),
        "bond_only_no_gold_comm": (shields_dict["normal"]["bond_only_no_gold_comm"][eval_mask], cfg.effective_shield_cost_bps),
        "money_market_only": (shields_dict["normal"]["money_market_only"][eval_mask], 0.0),
        "zero_return_cash": (np.zeros(int(np.sum(eval_mask)), dtype=np.float64), 0.0),
        "bear_shield_neg5pct_yr": (shields_dict["normal"]["bear_shield_neg5pct_yr"][eval_mask], 0.0),
    }
    prod_sh_5 = shield_regimes_normal["actual_macro_shield"][0]
    prod_sh_20 = shields_dict["stress"]["actual_macro_shield"][eval_mask]
    zero_sh = shield_regimes_normal["zero_return_cash"][0]

    panel_eval = cache_to_market_panel(
        panel_data,
        idx_slice=eval_mask,
        causal_limits=(univ.limit_up, univ.limit_down, univ.limit_up_open, univ.limit_down_open),
    )
    del panel_data
    gc.collect()

    def _build_weights_for_spec(
        spec: HeteroSignOffVariantSpec,
        *,
        score_override: np.ndarray | None = None,
        lgbm_weight_override: float | None = None,
        risk_aversion_override: float | None = None,
        turnover_penalty_override: float | None = None,
        vol_beta_override: float | None = None,
        seed_d_coef_override: float | None = None,
        fam_d_coef_override: float | None = None,
        chase_slope_override: float | None = None,
    ) -> np.ndarray:
        lw = spec.lgbm_weight if lgbm_weight_override is None else float(lgbm_weight_override)
        if score_override is not None:
            sc_use = score_override
        else:
            _, sc_use = _get_blended_raw_and_smooth(lw)
        return build_uncertainty_controlled_weights(
            sc_use,
            ret,
            traded,
            univ.tradable_universe,
            hold_mask,
            sw_l1,
            risk_budget=regime_budget,
            seed_disagree=seed_disagree,
            family_disagree=family_disagree,
            ret5=ret5,
            seed_disagree_coef=spec.seed_disagree_coef if seed_d_coef_override is None else float(seed_d_coef_override),
            family_disagree_coef=spec.family_disagree_coef if fam_d_coef_override is None else float(fam_d_coef_override),
            chase_mode=spec.chase_mode,
            chase_hard_thresh=spec.chase_hard_thresh,
            chase_soft_start=spec.chase_soft_start,
            chase_soft_slope=spec.chase_soft_slope if chase_slope_override is None else float(chase_slope_override),
            cov_method=spec.cov_method,
            max_stock_weight=cfg.max_stock_weight,
            max_ind_weight=cfg.max_ind_weight,
            risk_aversion=cfg.cov_risk_aversion if risk_aversion_override is None else float(risk_aversion_override),
            turnover_penalty=cfg.cov_turnover_penalty if turnover_penalty_override is None else float(turnover_penalty_override),
            vol_damping_beta=cfg.cov_vol_damping_beta if vol_beta_override is None else float(vol_beta_override),
            cov_window=cfg.cov_window,
            cov_shrinkage=cfg.cov_shrinkage,
            candidate_pool_k=cfg.cov_candidate_pool_k,
        )

    def _simulate_weights(
        name: str,
        w_full: np.ndarray,
        *,
        lgbm_weight: float | None = None,
        initial_capital: float | None = None,
        slippage_bps: float = 8.0,
        compute_structure: bool = True,
    ) -> dict[str, Any]:
        cap = float(cfg.initial_capital if initial_capital is None else initial_capital)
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
        avg_lev = float(np.mean(eq_open_lev) * 100.0)
        active_eq = np.sum(w_ev, axis=1) > 1e-4
        orders_wk = count_weekly_orders(w_ev, active_eq)

        sh_r = prod_sh_5 if slippage_bps <= 12.0 else prod_sh_20
        sh_cost = cfg.effective_shield_cost_bps if slippage_bps <= 12.0 else float(slippage_bps)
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

        ic_cols = ic_cache.get(float(lgbm_weight), {}) if lgbm_weight is not None else {}
        summary = {
            "variant": name,
            **ic_cols,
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
            "avg_lev_pct": round(avg_lev, 1),
        }

        struct_trade: dict[str, Any] = {}
        if compute_structure:
            st = audit_portfolio_structure(w_full, ret, traded, eval_mask)
            tp = compute_trade_profit_profile(eq_res.units, panel_eval.open)
            struct_trade = {
                "variant": name,
                "avg_holdings": st.get("avg_holdings"),
                "eff_n_stocks": st.get("eff_n_stocks"),
                "avg_pairwise_corr": st.get("avg_pairwise_corr"),
                "pc1_var_share_pct": st.get("pc1_var_share_pct"),
                "diversification_ratio": st.get("diversification_ratio"),
                "closed_trades": tp.get("closed_trades"),
                "avg_hold_d": tp.get("avg_hold_d"),
                "win_trade_pct": tp.get("win_trade_pct"),
                "payoff_ratio": tp.get("payoff_ratio"),
                "big_win_20pct_cnt": tp.get("big_win_20pct_cnt"),
                "big_win_50pct_cnt": tp.get("big_win_50pct_cnt"),
                "max_trade_pct": tp.get("max_trade_pct"),
            }

        return {
            "summary": summary,
            "structure_and_trade": struct_trade,
            "units": eq_res.units,
            "eq_r": eq_r,
            "eq_open_lev": eq_open_lev,
            "tot_r": tot_r,
            "tot_s": tot_s,
            "cash_r": cash_r,
            "yearly_shield": {int(k): float(v) for k, v in compute_yearly_returns(tot_s).items()},
            "yearly_cash": {int(k): float(v) for k, v in compute_yearly_returns(eq_s).items()},
        }

    # 5. Controlled 11-variant ablation ladder
    ablation_rows: list[dict[str, Any]] = []
    struct_trade_rows: list[dict[str, Any]] = []
    variant_evals: dict[str, dict[str, Any]] = {}
    variant_weights: dict[str, np.ndarray] = {}
    spec_map = {s.name: s for s in HETERO_SIGNOFF_SPECS}

    for spec in HETERO_SIGNOFF_SPECS:
        t_v = time.time()
        _get_blended_raw_and_smooth(spec.lgbm_weight)
        w_v = _build_weights_for_spec(spec)
        ev = _simulate_weights(spec.name, w_v, lgbm_weight=spec.lgbm_weight, slippage_bps=8.0, compute_structure=True)
        row = {"complexity_tier": spec.complexity_tier, **ev["summary"]}
        ablation_rows.append(row)
        struct_trade_rows.append(ev["structure_and_trade"])
        variant_evals[spec.name] = ev
        variant_weights[spec.name] = w_v
        if verbose:
            print(
                f"  [Ablation] {spec.name:30s} [{spec.complexity_tier:21s}] | "
                f"Full={row['full_cagr_pct']}% Sh={row['full_sharpe']} MDD={row['full_mdd_pct']}% | "
                f"OOS={row['oos_cagr_pct']}% Sh={row['oos_sharpe']} MDD={row['oos_mdd_pct']}% | "
                f"TO={row['ann_turnover']} ({time.time() - t_v:.1f}s)",
                flush=True,
            )

    # Strict IS selection (zero OOS peeking)
    is_champ_name = _select_is_champion(ablation_rows, exclude_names={"prod_cov_champion"})
    is_champ_spec = spec_map[is_champ_name]
    signoff_finalists = list(dict.fromkeys(["prod_cov_champion", "hetero_et65_lgbm35", is_champ_name]))

    # 6. Before-vs-after losing-trade forensics on finalists
    micro_eval = {k: v[eval_mask] for k, v in micro_flags.items()}
    sd_eval = seed_disagree[eval_mask] if seed_disagree is not None else None
    fd_eval = family_disagree[eval_mask]
    forensics_rows: list[dict[str, Any]] = []
    for nm in signoff_finalists:
        forensics_rows.extend(
            audit_extended_trade_forensics(nm, variant_evals[nm]["units"], panel_eval.open, micro_eval, sd_eval, fd_eval)
        )

    # 7. Macro ETF shield de-bubbling audit (6 idle-cash regimes)
    shield_debubble_rows: list[dict[str, Any]] = []
    for nm in signoff_finalists:
        ev = variant_evals[nm]
        for reg_nm, (sh_series, sh_cost) in shield_regimes_normal.items():
            r_reg = overlay_idle_cash_with_etf(ev["eq_r"], ev["eq_open_lev"], sh_series, sh_cost, aligned_at_open=True)
            s_reg = pd.Series(r_reg, index=eval_dates)
            mf = compute_perf_summary(s_reg, cfg.trading_days_per_year)
            mi = compute_perf_summary(s_reg.iloc[is_slice], cfg.trading_days_per_year) if np.any(is_slice) else {}
            mo = compute_perf_summary(s_reg.iloc[oos_slice], cfg.trading_days_per_year) if np.any(oos_slice) else {}
            shield_debubble_rows.append(
                {
                    "variant": nm,
                    "idle_cash_regime": reg_nm,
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

    # 8. Institutional capital capacity (0.5M-20M CNY) x slippage (8-30 bps) stress grid
    cap_slip_grid: tuple[tuple[float, float], ...] = (
        (1.0, 8.0),
        (1.0, 15.0),
        (1.0, 20.0),
        (1.0, 30.0),
        (0.5, 8.0),
        (5.0, 8.0),
        (20.0, 8.0),
        (5.0, 20.0),
    )
    capacity_stress_rows: list[dict[str, Any]] = []
    for nm in signoff_finalists:
        sp = spec_map[nm]
        w_nm = variant_weights[nm]
        for cap_m, slip in cap_slip_grid:
            if cap_m == 1.0 and slip == 8.0:
                ev_c = variant_evals[nm]
            else:
                ev_c = _simulate_weights(
                    nm,
                    w_nm,
                    lgbm_weight=sp.lgbm_weight,
                    initial_capital=cap_m * 1e6,
                    slippage_bps=slip,
                    compute_structure=False,
                )
            capacity_stress_rows.append(
                {
                    "variant": nm,
                    "is_selected": nm == is_champ_name,
                    "capital_m_cny": cap_m,
                    "slippage_bps": int(slip),
                    **{k: v for k, v in ev_c["summary"].items() if k not in ("variant", "is_ic10_pct", "oos_ic10_pct", "oos_ir10")},
                }
            )

    # 9. Parameter neighborhood plateau audit around IS-selected champion
    plateau_defs: list[tuple[str, dict[str, Any]]] = [
        ("is_champion_center", {}),
        ("lgbm_w_0.20", {"lgbm_weight_override": 0.20}),
        ("lgbm_w_0.50", {"lgbm_weight_override": 0.50}),
        ("gamma_1.30", {"risk_aversion_override": 1.30}),
        ("gamma_2.00", {"risk_aversion_override": 2.00}),
        ("kappa_85bps", {"turnover_penalty_override": 0.0085}),
        ("kappa_135bps", {"turnover_penalty_override": 0.0135}),
        ("vol_beta_0.35", {"vol_beta_override": 0.35}),
        ("vol_beta_0.65", {"vol_beta_override": 0.65}),
    ]
    if is_champ_spec.seed_disagree_coef > 0.0 or is_champ_spec.family_disagree_coef > 0.0:
        plateau_defs.append(
            (
                "disagree_coef_half",
                {
                    "seed_d_coef_override": 0.5 * is_champ_spec.seed_disagree_coef,
                    "fam_d_coef_override": 0.5 * is_champ_spec.family_disagree_coef,
                },
            )
        )
        plateau_defs.append(
            (
                "disagree_coef_1.5x",
                {
                    "seed_d_coef_override": 1.5 * is_champ_spec.seed_disagree_coef,
                    "fam_d_coef_override": 1.5 * is_champ_spec.family_disagree_coef,
                },
            )
        )
    if is_champ_spec.chase_mode == "soft":
        plateau_defs.append(("chase_slope_2.5", {"chase_slope_override": 2.5}))
        plateau_defs.append(("chase_slope_6.0", {"chase_slope_override": 6.0}))

    plateau_rows: list[dict[str, Any]] = []
    for p_label, overrides in plateau_defs:
        if not overrides:
            ev_p = variant_evals[is_champ_name]
        else:
            w_p = _build_weights_for_spec(is_champ_spec, **overrides)
            lw_p = overrides.get("lgbm_weight_override", is_champ_spec.lgbm_weight)
            ev_p = _simulate_weights(p_label, w_p, lgbm_weight=lw_p, slippage_bps=8.0, compute_structure=False)
        plateau_rows.append(
            {
                "perturbation": p_label,
                **{k: v for k, v in ev_p["summary"].items() if k not in ("variant", "is_ic10_pct", "oos_ic10_pct", "oos_ir10")},
            }
        )

    # 10. Per-seed stability, monthly win-rate & max underwater recovery audit
    prod_ref_s = variant_evals["prod_cov_champion"]["tot_s"]
    stability_rows: list[dict[str, Any]] = []
    for nm in signoff_finalists:
        ev = variant_evals[nm]
        muw = compute_monthly_and_underwater_profile(ev["tot_s"], ref_rets=prod_ref_s)
        stability_rows.append(
            {
                "group": "ensemble",
                "label": nm,
                "full_cagr_pct": ev["summary"]["full_cagr_pct"],
                "full_sharpe": ev["summary"]["full_sharpe"],
                "full_mdd_pct": ev["summary"]["full_mdd_pct"],
                "oos_cagr_pct": ev["summary"]["oos_cagr_pct"],
                "oos_sharpe": ev["summary"]["oos_sharpe"],
                "oos_eq_sharpe": ev["summary"]["oos_eq_sharpe"],
                **muw,
            }
        )

    # Single-seed stability for prod_cov_champion (ET seeds) and paired single-seed IS champion
    et_seed_sm = [_smooth(s) for s in et_seed_scores]
    lgbm_seed_sm = [_smooth(s) for s in lgbm_seed_scores]
    for si, s_et_m in enumerate(et_seed_sm):
        w_s = _build_weights_for_spec(spec_map["prod_cov_champion"], score_override=s_et_m)
        ev_s = _simulate_weights(f"prod_et_seed{si}", w_s, slippage_bps=8.0, compute_structure=False)
        muw = compute_monthly_and_underwater_profile(ev_s["tot_s"], ref_rets=prod_ref_s)
        stability_rows.append(
            {
                "group": "single_seed_prod_et",
                "label": f"prod_et__seed{si}",
                "full_cagr_pct": ev_s["summary"]["full_cagr_pct"],
                "full_sharpe": ev_s["summary"]["full_sharpe"],
                "full_mdd_pct": ev_s["summary"]["full_mdd_pct"],
                "oos_cagr_pct": ev_s["summary"]["oos_cagr_pct"],
                "oos_sharpe": ev_s["summary"]["oos_sharpe"],
                "oos_eq_sharpe": ev_s["summary"]["oos_eq_sharpe"],
                **muw,
            }
        )

        # Pair ET seed i with LGBM seed (i % len(lgbm)) under IS-champion settings
        s_lg_m = lgbm_seed_sm[si % len(lgbm_seed_sm)]
        lw = is_champ_spec.lgbm_weight
        pair_sc = (1.0 - lw) * s_et_m + lw * s_lg_m
        w_pair = _build_weights_for_spec(is_champ_spec, score_override=pair_sc)
        ev_pair = _simulate_weights(f"{is_champ_name}__seed{si}", w_pair, slippage_bps=8.0, compute_structure=False)
        muw_p = compute_monthly_and_underwater_profile(ev_pair["tot_s"], ref_rets=prod_ref_s)
        stability_rows.append(
            {
                "group": f"single_seed_{is_champ_name}",
                "label": f"{is_champ_name}__et{si}_lgbm{si % len(lgbm_seed_sm)}",
                "full_cagr_pct": ev_pair["summary"]["full_cagr_pct"],
                "full_sharpe": ev_pair["summary"]["full_sharpe"],
                "full_mdd_pct": ev_pair["summary"]["full_mdd_pct"],
                "oos_cagr_pct": ev_pair["summary"]["oos_cagr_pct"],
                "oos_sharpe": ev_pair["summary"]["oos_sharpe"],
                "oos_eq_sharpe": ev_pair["summary"]["oos_eq_sharpe"],
                **muw_p,
            }
        )

    # 11. Historical crisis windows & calendar-year returns
    key_compare = list(
        dict.fromkeys(
            [
                "prod_cov_champion",
                "hetero_et65_lgbm35",
                "hetero_joint_disagree_shrink",
                "hetero_chase_5d_soft_discount",
                "hetero_uncertainty_plus_chase",
                "hetero_et_lgbm_rmt_cov",
                is_champ_name,
            ]
        )
    )
    crisis_rows = compute_window_metrics(
        eval_dates, {nm: variant_evals[nm]["tot_r"] for nm in key_compare}, windows=CRISIS_WINDOWS
    )
    yearly_shield = [{"variant": nm, **variant_evals[nm]["yearly_shield"]} for nm in key_compare]
    yearly_cash = [{"variant": nm, **variant_evals[nm]["yearly_cash"]} for nm in key_compare]

    elapsed = round(time.time() - t0, 1)
    if verbose:
        print(
            f"[HeteroSignOff] Round-11 completed in {elapsed:.1f}s. IS-selected champion: {is_champ_name}",
            flush=True,
        )

    return {
        "meta": {
            "round": 11,
            "is_selected_champion": is_champ_name,
            "is_selected_tier": is_champ_spec.complexity_tier,
            "n_variants": len(ablation_rows),
            "et_seeds": rt_seeds,
            "lgbm_seeds": lgbm_seeds,
            "plateau_checks": len(plateau_rows),
            "elapsed_sec": elapsed,
        },
        "ablation_ladder": ablation_rows,
        "structure_and_trade_audit": struct_trade_rows,
        "losing_trade_forensics_comparison": forensics_rows,
        "shield_debubbling_audit": shield_debubble_rows,
        "capacity_slippage_grid": capacity_stress_rows,
        "parameter_plateau_audit": plateau_rows,
        "seed_and_monthly_stability": stability_rows,
        "crisis_window_audit": crisis_rows,
        "yearly_returns_with_shield": yearly_shield,
        "yearly_returns_zero_cash": yearly_cash,
    }
