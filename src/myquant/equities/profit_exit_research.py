"""Round-4 Profit Capture & Exit Forensic Research Lab (Read-Only, Zero Live Mutation).

Systematically diagnoses why the production small-cap ML strategy exits early or misses
right-tail winners, and evaluates strictly causal, orthogonal upgrades across 6 pillars:
1. Baseline Exit Forensic Audit (mutually exclusive attribution of every sell event and
   post-exit T+5/T+10/T+20 drift + missed >=20% winners, plus macro regime whipsaw audit).
2. Entry-vs-Hold Universe Decoupling (stop force-selling limit-up/graduated holdings).
3. Buy-Sell Separation (ML reversal entry + trend-riding exemptions, ATR chandelier
   trailing stops, percentage profit locks, and asymmetric weak-stock stop-loss unlock).
4. Position Sizing & Drift Buffer (asymmetric/wide drift buffer, score-tilted weights,
   concentration top-10/top-12, and relaxed industry cap).
5. Macro Regime Switch Refinements (trend-gated frozen liquidity, faster bear re-entry,
   fast-crash fuse ablation, and trend-conditional April sizing).
6. Right-Tail Upside & Longer-Horizon ML Models + Strict In-Sample-Selected Blind OOS
   Full-Stack Showdown (8 bps realistic + 20 bps slippage stress + trade payoff metrics).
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
    rolling_max,
    rolling_mean,
    safe_row_mean,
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
from myquant.equities.strategy import (
    apply_regime_state_machine,
    cache_to_market_panel,
    compute_perf_summary,
    compute_yearly_returns,
    count_weekly_orders,
)
from myquant.equities.universe import CausalUniverseMasks, build_causal_liquid_universe

HoldPoolMode = Literal["prod_coupled", "decouple_limitup", "decouple_limitup_mv60"]
ExitMode = Literal[
    "rank_only",
    "trend_exempt_ma10",
    "trend_exempt_ma20",
    "chandelier_atr30",
    "chandelier_atr25",
    "trailing_pct12",
    "trend_ma10_plus_weak_stop",
]
WeightMode = Literal["equal", "score_tilted"]
RegimeMode = Literal[
    "prod_default",
    "frozen_trend_gated",
    "frozen_half_uptrend",
    "frozen_off",
    "faster_bear_reentry",
    "no_fast_crash_fuse",
    "april_half_uptrend",
]


@dataclass(frozen=True)
class ProfitExitVariantSpec:
    """Declarative specification for a causal exit, sizing, regime, or model variant."""

    name: str
    group: str
    description: str
    model_key: str = "prod_baseline"
    hold_pool_mode: HoldPoolMode = "prod_coupled"
    exit_mode: ExitMode = "rank_only"
    weight_mode: WeightMode = "equal"
    regime_mode: RegimeMode = "prod_default"
    top_k: int = 20
    sell_buffer_k: int = 120
    min_hold_days: int = 10
    max_ind_weight: float = 0.25
    rebalance_buffer: float = 0.020
    score_smooth_days: int = 2


CORE_ABLATION_SPECS: tuple[ProfitExitVariantSpec, ...] = (
    # Group: Baseline & Entry-vs-Hold Universe Decoupling
    ProfitExitVariantSpec(
        name="prod_baseline",
        group="universe_decouple",
        description="Exact production baseline (coupled tradable_universe forces exit on limit-up/mv>40%).",
        hold_pool_mode="prod_coupled",
        exit_mode="rank_only",
    ),
    ProfitExitVariantSpec(
        name="decouple_hold_limitup",
        group="universe_decouple",
        description="Decouple entry vs hold pool: keep limit-up & multi-board holdings instead of force-selling.",
        hold_pool_mode="decouple_limitup",
        exit_mode="rank_only",
    ),
    ProfitExitVariantSpec(
        name="decouple_hold_limitup_mv60",
        group="universe_decouple",
        description="Keep limit-up holdings and relax hold graduation cap to mv_rank<=60% (entry stays <=40%).",
        hold_pool_mode="decouple_limitup_mv60",
        exit_mode="rank_only",
    ),
    # Group: Buy-Sell Separation (ML Reversal Entry + Trend/Trailing Exit) on clean hold pool
    ProfitExitVariantSpec(
        name="exit_trend_exempt_ma10",
        group="exit_management",
        description="Exempt holdings from ML rank sell when limit-up or (close > MA10 and ret5 > 0).",
        hold_pool_mode="decouple_limitup_mv60",
        exit_mode="trend_exempt_ma10",
    ),
    ProfitExitVariantSpec(
        name="exit_trend_exempt_ma20",
        group="exit_management",
        description="Medium-term trend exemption: hold while limit-up or (close > MA20 and MA5 >= MA20).",
        hold_pool_mode="decouple_limitup_mv60",
        exit_mode="trend_exempt_ma20",
    ),
    ProfitExitVariantSpec(
        name="exit_chandelier_atr30",
        group="exit_management",
        description="Activate profit-run at +8% gain; hold until close drops >= 3.0*ATR20 (min 6%) from peak.",
        hold_pool_mode="decouple_limitup_mv60",
        exit_mode="chandelier_atr30",
    ),
    ProfitExitVariantSpec(
        name="exit_chandelier_atr25",
        group="exit_management",
        description="Tighter chandelier trailing stop: activate at +8%, exit on 2.5*ATR20 drop from peak.",
        hold_pool_mode="decouple_limitup_mv60",
        exit_mode="chandelier_atr25",
    ),
    ProfitExitVariantSpec(
        name="exit_trailing_profit_lock_12pct",
        group="exit_management",
        description="Simple percentage trailing stop: activate at +10% gain, exit on 12% pullback from peak.",
        hold_pool_mode="decouple_limitup_mv60",
        exit_mode="trailing_pct12",
    ),
    ProfitExitVariantSpec(
        name="exit_trend_ma10_plus_weak_stop",
        group="exit_management",
        description="MA10 trend exemption for winners + unlock 10d min-hold stop-loss for broken weak losers.",
        hold_pool_mode="decouple_limitup_mv60",
        exit_mode="trend_ma10_plus_weak_stop",
    ),
    ProfitExitVariantSpec(
        name="exit_wide_rank_buffer_200_15d",
        group="exit_management",
        description="Parsimonious control: widen rank buffer to 200 and min_hold_days to 15 (no price rules).",
        hold_pool_mode="decouple_limitup_mv60",
        exit_mode="rank_only",
        sell_buffer_k=200,
        min_hold_days=15,
    ),
    # Group: Sizing, Drift Buffer & Concentration (on clean hold pool)
    ProfitExitVariantSpec(
        name="sizing_wide_drift_buffer_5pct",
        group="sizing_concentration",
        description="Widen rebalance drift buffer from 2% to 5% so winners compound without frequent trimming.",
        hold_pool_mode="decouple_limitup_mv60",
        exit_mode="rank_only",
        rebalance_buffer=0.050,
    ),
    ProfitExitVariantSpec(
        name="sizing_score_tilted_weights",
        group="sizing_concentration",
        description="Tilt top-20 weights smoothly toward highest-conviction Probit scores (~1.45x top vs 0.55x tail).",
        hold_pool_mode="decouple_limitup_mv60",
        exit_mode="rank_only",
        weight_mode="score_tilted",
    ),
    ProfitExitVariantSpec(
        name="sizing_concentrated_top12",
        group="sizing_concentration",
        description="Concentrate into top-12 holdings (sell_buffer_k=80) to increase alpha punch.",
        hold_pool_mode="decouple_limitup_mv60",
        exit_mode="rank_only",
        top_k=12,
        sell_buffer_k=80,
    ),
    ProfitExitVariantSpec(
        name="sizing_concentrated_top10_drift5",
        group="sizing_concentration",
        description="High-conviction top-10 portfolio (sell_buffer_k=70) with 5% drift buffer.",
        hold_pool_mode="decouple_limitup_mv60",
        exit_mode="rank_only",
        top_k=10,
        sell_buffer_k=70,
        rebalance_buffer=0.050,
    ),
    ProfitExitVariantSpec(
        name="sizing_relax_industry_cap_35pct",
        group="sizing_concentration",
        description="Relax single-industry cap from 25% to 35% to allow stronger participation in leading themes.",
        hold_pool_mode="decouple_limitup_mv60",
        exit_mode="rank_only",
        max_ind_weight=0.35,
    ),
    # Group: Macro Regime Switch Refinements (on clean hold pool)
    ProfitExitVariantSpec(
        name="regime_frozen_liq_trend_gated",
        group="regime_switches",
        description="Trigger frozen-liquidity shield only when small-cap index is also below MA20.",
        hold_pool_mode="decouple_limitup_mv60",
        exit_mode="rank_only",
        regime_mode="frozen_trend_gated",
    ),
    ProfitExitVariantSpec(
        name="regime_frozen_liq_half_uptrend",
        group="regime_switches",
        description="Scale to 50% on frozen liquidity when small-cap >= MA20; 0% when small-cap < MA20.",
        hold_pool_mode="decouple_limitup_mv60",
        exit_mode="rank_only",
        regime_mode="frozen_half_uptrend",
    ),
    ProfitExitVariantSpec(
        name="regime_frozen_liq_off",
        group="regime_switches",
        description="Disable frozen-liquidity switch completely (keep bear state machine + April shield).",
        hold_pool_mode="decouple_limitup_mv60",
        exit_mode="rank_only",
        regime_mode="frozen_off",
    ),
    ProfitExitVariantSpec(
        name="regime_faster_bear_reentry",
        group="regime_switches",
        description="Faster bear exit confirmation (MA20 mult=1.00, breadth>=45%, 1-day confirm) to cut whipsaw.",
        hold_pool_mode="decouple_limitup_mv60",
        exit_mode="rank_only",
        regime_mode="faster_bear_reentry",
    ),
    ProfitExitVariantSpec(
        name="regime_no_fast_crash_fuse",
        group="regime_switches",
        description="Remove 5d fast-crash fuse (keep structural MA20/MA60 bear filter) to test panic-bottom selling.",
        hold_pool_mode="decouple_limitup_mv60",
        exit_mode="rank_only",
        regime_mode="no_fast_crash_fuse",
    ),
    ProfitExitVariantSpec(
        name="regime_april_half_uptrend",
        group="regime_switches",
        description="Allow 50% equity allocation in April when small-cap index > MA60 and breadth >= 50%.",
        hold_pool_mode="decouple_limitup_mv60",
        exit_mode="rank_only",
        regime_mode="april_half_uptrend",
    ),
)

MODEL_UPGRADE_SPECS: tuple[ProfitExitVariantSpec, ...] = (
    ProfitExitVariantSpec(
        name="model_right_tail_upside",
        group="model_objectives",
        description="Industry-residual raw-return + Top-15% raw-winner model (horizons 10/20/40d, no vol penalty).",
        model_key="right_tail_upside",
        hold_pool_mode="decouple_limitup_mv60",
        exit_mode="rank_only",
    ),
    ProfitExitVariantSpec(
        name="model_longer_horizon_10_20_40d",
        group="model_objectives",
        description="Production 3-model ensemble trained on longer horizons (10/20/40d) for lower exit churn.",
        model_key="longer_horizon",
        hold_pool_mode="decouple_limitup_mv60",
        exit_mode="rank_only",
    ),
    ProfitExitVariantSpec(
        name="model_blend_prod70_upside30",
        group="model_objectives",
        description="70% production ensemble + 30% right-tail upside model via Probit rank blending.",
        model_key="blend_prod70_upside30",
        hold_pool_mode="decouple_limitup_mv60",
        exit_mode="rank_only",
    ),
    ProfitExitVariantSpec(
        name="model_blend_prod50_long50",
        group="model_objectives",
        description="50% production ensemble + 50% longer-horizon (10/20/40d) ensemble via Probit blending.",
        model_key="blend_prod50_long50",
        hold_pool_mode="decouple_limitup_mv60",
        exit_mode="rank_only",
    ),
)


def compute_causal_price_indicators(
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    traded: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute strictly causal daily technical arrays (MA5, MA10, MA20, ret5, ATR20)."""
    c = np.where(traded & np.isfinite(close_p) & (close_p > 0.0), close_p, np.nan)
    h = np.where(traded & np.isfinite(high_p) & (high_p > 0.0), high_p, c)
    lo = np.where(traded & np.isfinite(low_p) & (low_p > 0.0), low_p, c)

    ma5 = rolling_mean(c, 5, min_p=3)
    ma10 = rolling_mean(c, 10, min_p=5)
    ma20 = rolling_mean(c, 20, min_p=10)

    c_df = pd.DataFrame(c).ffill(limit=5)
    prev_c1 = c_df.shift(1).to_numpy(dtype=np.float64)
    prev_c5 = c_df.shift(5).to_numpy(dtype=np.float64)
    ret5 = np.where(
        np.isfinite(c) & np.isfinite(prev_c5) & (prev_c5 > 0.0),
        c / np.where(np.isfinite(prev_c5) & (prev_c5 > 0.0), prev_c5, 1.0) - 1.0,
        np.nan,
    )

    hl = np.where(np.isfinite(h) & np.isfinite(lo), np.maximum(h - lo, 0.0), np.nan)
    hc = np.where(np.isfinite(h) & np.isfinite(prev_c1), np.abs(h - prev_c1), np.nan)
    lc = np.where(np.isfinite(lo) & np.isfinite(prev_c1), np.abs(lo - prev_c1), np.nan)
    tr = np.fmax(hl, np.fmax(hc, lc))
    atr20 = rolling_mean(tr, 20, min_p=10)
    high20 = rolling_max(c, 20, min_p=10)

    return {
        "ma5": ma5,
        "ma10": ma10,
        "ma20": ma20,
        "ret5": ret5,
        "atr20": atr20,
        "high20": high20,
    }


def build_enhanced_exit_weights(
    score: np.ndarray,
    entry_mask: np.ndarray,
    hold_mask: np.ndarray,
    rank_pool_mask: np.ndarray,
    sw_l1: np.ndarray,
    open_p: np.ndarray,
    close_p: np.ndarray,
    limit_up: np.ndarray,
    indicators: dict[str, np.ndarray],
    *,
    top_k: int = 20,
    sell_buffer_k: int = 120,
    max_ind_weight: float = 0.25,
    min_hold_days: int = 10,
    check_every: int = 1,
    hold_pool_mode: HoldPoolMode = "prod_coupled",
    exit_mode: ExitMode = "rank_only",
    weight_mode: WeightMode = "equal",
) -> np.ndarray:
    """Strictly causal buffered top-K allocator with entry/hold decoupling and trend/trailing exits.

    When `hold_pool_mode == "prod_coupled"`, `exit_mode == "rank_only"`, and `weight_mode == "equal"`,
    this reproduces `build_buffered_topk_weights` bit-for-bit.
    """
    n_t, n_s = score.shape
    w = np.zeros((n_t, n_s), dtype=np.float64)
    groups = np.where(sw_l1 == "", "_OTHER", sw_l1)
    max_per_ind = max(1, int(np.floor(top_k * max_ind_weight + 1e-9)))

    ma5 = indicators["ma5"]
    ma10 = indicators["ma10"]
    ma20 = indicators["ma20"]
    ret5 = indicators["ret5"]
    atr20 = indicators["atr20"]

    held_age: dict[int, int] = {}
    entry_px: dict[int, float] = {}
    peak_px: dict[int, float] = {}
    trailing_armed: dict[int, bool] = {}
    curr_w = np.zeros(n_s, dtype=np.float64)

    use_coupled = hold_pool_mode == "prod_coupled"

    for t in range(n_t):
        for i in list(held_age.keys()):
            held_age[i] += 1
            # Strictly causal entry fill reference: signal emitted on t-1 fills at open(t)
            if held_age[i] == 1:
                op_t = float(open_p[t, i])
                cl_t = float(close_p[t, i])
                px_in = op_t if (np.isfinite(op_t) and op_t > 0.0) else (cl_t if np.isfinite(cl_t) else np.nan)
                entry_px[i] = px_in
                peak_px[i] = cl_t if (np.isfinite(cl_t) and cl_t > 0.0) else px_in
            else:
                cl_t = float(close_p[t, i])
                if np.isfinite(cl_t) and cl_t > 0.0:
                    prev_pk = peak_px.get(i, cl_t)
                    peak_px[i] = max(prev_pk, cl_t) if np.isfinite(prev_pk) else cl_t

        if t % check_every != 0 and len(held_age) > 0:
            w[t] = curr_w
            continue

        sc = score[t]
        valid_entry = entry_mask[t] & np.isfinite(sc)
        entry_cands = np.flatnonzero(valid_entry)
        if len(entry_cands) < max(5, top_k):
            curr_w = np.zeros(n_s, dtype=np.float64)
            held_age = {}
            entry_px = {}
            peak_px = {}
            trailing_armed = {}
            w[t] = curr_w
            continue

        entry_order = entry_cands[np.argsort(-sc[entry_cands])]
        if use_coupled:
            rank_of = {int(idx): r + 1 for r, idx in enumerate(entry_order)}
            n_rank_pool = len(entry_order)
        else:
            valid_rank = (rank_pool_mask[t] | hold_mask[t]) & np.isfinite(sc)
            rank_cands = np.flatnonzero(valid_rank)
            rank_order = rank_cands[np.argsort(-sc[rank_cands])]
            rank_of = {int(idx): r + 1 for r, idx in enumerate(rank_order)}
            n_rank_pool = max(1, len(rank_order))

        kept: list[tuple[int, int]] = []
        for i, age in held_age.items():
            if use_coupled:
                eligible_hold = i in rank_of
            else:
                eligible_hold = bool(hold_mask[t, i])
            if not eligible_hold:
                continue

            rk = rank_of.get(i, n_rank_pool + 1)
            cl_t = float(close_p[t, i])
            en_p = entry_px.get(i, np.nan)
            pk_p = peak_px.get(i, cl_t)
            has_px = np.isfinite(cl_t) and cl_t > 0.0 and np.isfinite(en_p) and en_p > 0.0
            gain = (cl_t / en_p - 1.0) if has_px else 0.0
            dd_peak = (1.0 - cl_t / pk_p) if (np.isfinite(cl_t) and np.isfinite(pk_p) and pk_p > 0.0) else 0.0
            is_lu = bool(limit_up[t, i])

            base_keep = (rk <= sell_buffer_k) or (age < min_hold_days)
            keep_this = base_keep

            if exit_mode == "rank_only":
                keep_this = base_keep
            elif exit_mode == "trend_exempt_ma10":
                m10 = float(ma10[t, i])
                r5 = float(ret5[t, i])
                in_up = is_lu or (np.isfinite(cl_t) and np.isfinite(m10) and cl_t > m10 and np.isfinite(r5) and r5 > 0.0)
                keep_this = base_keep or in_up
            elif exit_mode == "trend_exempt_ma20":
                m5 = float(ma5[t, i])
                m20 = float(ma20[t, i])
                in_up = is_lu or (
                    np.isfinite(cl_t) and np.isfinite(m20) and np.isfinite(m5) and cl_t > m20 and m5 >= m20
                )
                keep_this = base_keep or in_up
            elif exit_mode in ("chandelier_atr30", "chandelier_atr25"):
                atr_mult = 3.0 if exit_mode == "chandelier_atr30" else 2.5
                if is_lu or gain >= 0.08:
                    trailing_armed[i] = True
                if trailing_armed.get(i, False):
                    atr_v = float(atr20[t, i])
                    drop_abs = (pk_p - cl_t) if (np.isfinite(pk_p) and np.isfinite(cl_t)) else 0.0
                    atr_hit = np.isfinite(atr_v) and atr_v > 0.0 and drop_abs >= atr_mult * atr_v and dd_peak >= 0.06
                    hard_hit = dd_peak >= 0.22
                    if is_lu or (not (atr_hit or hard_hit)):
                        keep_this = True
                    else:
                        trailing_armed[i] = False
                        keep_this = rk <= sell_buffer_k
                else:
                    keep_this = base_keep
            elif exit_mode == "trailing_pct12":
                if is_lu or gain >= 0.10:
                    trailing_armed[i] = True
                if trailing_armed.get(i, False):
                    if is_lu or dd_peak < 0.12:
                        keep_this = True
                    else:
                        trailing_armed[i] = False
                        keep_this = rk <= sell_buffer_k
                else:
                    keep_this = base_keep
            elif exit_mode == "trend_ma10_plus_weak_stop":
                m10 = float(ma10[t, i])
                m20 = float(ma20[t, i])
                r5 = float(ret5[t, i])
                in_up = is_lu or (np.isfinite(cl_t) and np.isfinite(m10) and cl_t > m10 and np.isfinite(r5) and r5 > 0.0)
                weak_broken = (
                    has_px
                    and (gain <= -0.10)
                    and np.isfinite(m20)
                    and (cl_t < m20)
                    and (rk > int(0.50 * n_rank_pool))
                    and (not is_lu)
                )
                if weak_broken:
                    keep_this = False
                else:
                    keep_this = base_keep or in_up

            if keep_this:
                kept.append((rk, i))

        kept.sort(key=lambda pair: (pair[0], pair[1]))
        selected: list[int] = []
        ind_cnt: dict[str, int] = {}
        for _rk, i in kept:
            g = str(groups[i])
            if ind_cnt.get(g, 0) < max_per_ind and len(selected) < top_k:
                selected.append(i)
                ind_cnt[g] = ind_cnt.get(g, 0) + 1

        sel_set = set(selected)
        for idx in entry_order:
            if len(selected) >= top_k:
                break
            i = int(idx)
            if i in sel_set:
                continue
            g = str(groups[i])
            if ind_cnt.get(g, 0) >= max_per_ind:
                continue
            selected.append(i)
            sel_set.add(i)
            ind_cnt[g] = ind_cnt.get(g, 0) + 1

        new_age: dict[int, int] = {}
        new_en: dict[int, float] = {}
        new_pk: dict[int, float] = {}
        new_arm: dict[int, bool] = {}
        for i in selected:
            new_age[i] = held_age.get(i, 0)
            if i in entry_px:
                new_en[i] = entry_px[i]
            if i in peak_px:
                new_pk[i] = peak_px[i]
            if i in trailing_armed:
                new_arm[i] = trailing_armed[i]
        held_age = new_age
        entry_px = new_en
        peak_px = new_pk
        trailing_armed = new_arm

        curr_w = np.zeros(n_s, dtype=np.float64)
        n_sel = len(selected)
        if n_sel > 0:
            if weight_mode == "equal":
                curr_w[selected] = 1.0 / float(n_sel)
            else:
                sel_sc = np.array([sc[i] if np.isfinite(sc[i]) else 0.0 for i in selected], dtype=np.float64)
                ord_sel = np.argsort(-sel_sc)
                # Smooth rank-based tilt (~1.45x top vs ~0.55x bottom), capped to avoid concentration blowout
                lin_w = np.linspace(1.45, 0.55, n_sel, dtype=np.float64)
                w_sel = np.empty(n_sel, dtype=np.float64)
                w_sel[ord_sel] = lin_w
                w_sel /= float(np.sum(w_sel))
                curr_w[selected] = w_sel
        w[t] = curr_w
    return w


def build_regime_scaled_weights(
    w_topk: np.ndarray,
    *,
    close_p: np.ndarray,
    ret: np.ndarray,
    traded: np.ndarray,
    base_liquid: np.ndarray,
    mv_rank: np.ndarray,
    limit_down: np.ndarray,
    dates: pd.DatetimeIndex,
    in_bear_prod: np.ndarray,
    bear_fast_exit: np.ndarray,
    frozen_liq: np.ndarray,
    cfg: SmallCapMLConfig,
    regime_mode: RegimeMode = "prod_default",
) -> tuple[np.ndarray, np.ndarray]:
    """Apply causal macro regime scaling for the requested regime variant."""
    is_april = np.asarray(dates.month == 4, dtype=bool)
    ret_a = np.where(traded, ret, np.nan)
    sc_ew_nav = np.cumprod(1.0 + safe_row_mean(ret_a, base_liquid & (mv_rank <= 0.30)))
    sc_ew_ma20 = pd.Series(sc_ew_nav).rolling(20, min_periods=15).mean().to_numpy(dtype=np.float64)
    sc_ew_ma60 = pd.Series(sc_ew_nav).rolling(60, min_periods=40).mean().to_numpy(dtype=np.float64)
    sc_above_ma20 = (~np.isfinite(sc_ew_ma20)) | (sc_ew_nav >= sc_ew_ma20)
    sc_above_ma60 = (~np.isfinite(sc_ew_ma60)) | (sc_ew_nav >= sc_ew_ma60)

    ma20_ind = rolling_mean(close_p, 20, min_p=15)
    tot_b = np.maximum(np.sum(base_liquid, axis=1), 1)
    breadth = np.sum(base_liquid & np.isfinite(ma20_ind) & (close_p > ma20_ind), axis=1) / tot_b

    if regime_mode == "prod_default":
        w_out = apply_regime_state_machine(
            w_topk,
            in_bear_prod,
            april_mask=is_april,
            april_scale=cfg.april_scale,
            bear_fast_exit=bear_fast_exit,
            frozen_liquidity=frozen_liq,
            frozen_scale=cfg.liquidity_frozen_scale,
        )
        scale = np.sum(w_out, axis=1)
        return w_out, scale

    if regime_mode == "frozen_trend_gated":
        frozen_gated = frozen_liq & (~sc_above_ma20)
        w_out = apply_regime_state_machine(
            w_topk,
            in_bear_prod,
            april_mask=is_april,
            april_scale=cfg.april_scale,
            bear_fast_exit=bear_fast_exit,
            frozen_liquidity=frozen_gated,
            frozen_scale=0.0,
        )
        return w_out, np.sum(w_out, axis=1)

    if regime_mode == "frozen_half_uptrend":
        effective_bear = in_bear_prod & (~bear_fast_exit)
        scale = np.ones(len(dates), dtype=np.float64)
        scale = np.where(frozen_liq & sc_above_ma20, 0.50, scale)
        scale = np.where(frozen_liq & (~sc_above_ma20), 0.0, scale)
        scale = np.where(is_april, float(cfg.april_scale), scale)
        scale = np.where(effective_bear, 0.0, scale)
        return w_topk * scale[:, None], scale

    if regime_mode == "frozen_off":
        w_out = apply_regime_state_machine(
            w_topk,
            in_bear_prod,
            april_mask=is_april,
            april_scale=cfg.april_scale,
            bear_fast_exit=bear_fast_exit,
            frozen_liquidity=None,
            frozen_scale=1.0,
        )
        return w_out, np.sum(w_out, axis=1)

    if regime_mode == "faster_bear_reentry":
        in_bear_fast = compute_bear_regime(
            close_p,
            ret,
            traded,
            base_liquid,
            mv_rank,
            limit_down,
            min_dwell=2,
            exit_ma20_mult=1.000,
            exit_breadth_min=0.45,
            exit_confirm_days=1,
        )
        w_out = apply_regime_state_machine(
            w_topk,
            in_bear_fast,
            april_mask=is_april,
            april_scale=cfg.april_scale,
            bear_fast_exit=bear_fast_exit,
            frozen_liquidity=frozen_liq,
            frozen_scale=cfg.liquidity_frozen_scale,
        )
        return w_out, np.sum(w_out, axis=1)

    if regime_mode == "no_fast_crash_fuse":
        # Structural bear only: disable fast_sc_crash by passing all-False limit_down
        no_ld = np.zeros_like(limit_down, dtype=bool)
        in_bear_struct = compute_bear_regime(
            close_p,
            ret,
            traded,
            base_liquid,
            mv_rank,
            no_ld,
            min_dwell=cfg.bear_min_dwell,
            exit_ma20_mult=cfg.bear_exit_ma20_mult,
            exit_breadth_min=cfg.bear_exit_breadth_min,
            exit_confirm_days=cfg.bear_exit_confirm_days,
        )
        w_out = apply_regime_state_machine(
            w_topk,
            in_bear_struct,
            april_mask=is_april,
            april_scale=cfg.april_scale,
            bear_fast_exit=bear_fast_exit,
            frozen_liquidity=frozen_liq,
            frozen_scale=cfg.liquidity_frozen_scale,
        )
        return w_out, np.sum(w_out, axis=1)

    if regime_mode == "april_half_uptrend":
        effective_bear = in_bear_prod & (~bear_fast_exit)
        scale = np.ones(len(dates), dtype=np.float64)
        scale = np.where(frozen_liq, float(cfg.liquidity_frozen_scale), scale)
        april_ok = is_april & sc_above_ma60 & (breadth >= 0.50)
        scale = np.where(is_april, np.where(april_ok, 0.50, 0.0), scale)
        scale = np.where(effective_bear, 0.0, scale)
        return w_topk * scale[:, None], scale

    raise ValueError(f"Unsupported regime_mode: {regime_mode}")


def _gather_wide_right_tail_samples(
    feat_stack: np.ndarray | PackedFeatureMatrix,
    train_mask: np.ndarray,
    tgt: np.ndarray,
    t0: int,
    *,
    embargo: int,
    train_window: int = 480,
    stride: int = 10,
    half_life: float = 240.0,
    min_train_end: int = 160,
    min_daily_obs: int = 60,
    min_groups: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Gather causal cross-sections with wider right-tail return clip [-0.25, +0.60]."""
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
            yd = tgt[td, cols[ok]]
            x_day = feat_stack.values[a:b][ok]
        else:
            idx = np.flatnonzero(train_mask[td] & np.isfinite(tgt[td]))
            n = len(idx)
            if n < min_daily_obs:
                continue
            yd = tgt[td, idx]
            x_day = feat_stack[td, idx, :]

        y_wide = np.clip(yd - np.mean(yd), -0.25, 0.60)
        decay = float(np.exp(-np.log(2.0) * float(tr_end - td) / half_life))
        x_list.append(x_day)
        y_list.append(y_wide)
        w_list.append(np.full(n, decay, dtype=np.float64))
        grp_list.append(n)

    if len(grp_list) < min_groups:
        return None
    return (
        np.vstack(x_list),
        np.concatenate(y_list),
        np.concatenate(w_list),
        np.asarray(grp_list, dtype=np.int32),
    )


def run_walkforward_right_tail_upside_ml(
    X_features: np.ndarray | PackedFeatureMatrix,
    train_mask: np.ndarray,
    pred_mask: np.ndarray,
    ind_targets: dict[int, np.ndarray],
    dates: pd.DatetimeIndex,
    cfg: SmallCapMLConfig,
    *,
    horizons: tuple[int, ...] = (10, 20, 40),
    horizon_weights: tuple[float, ...] = (0.25, 0.45, 0.30),
    predict_start_idx: int = 0,
    min_train_end: int = 160,
    min_daily_obs: int = 60,
    min_groups: int = 12,
    verbose: bool = True,
) -> np.ndarray:
    """Train a strictly causal right-tail upside ML score (no volatility division, wider right clip)."""
    n_t, n_s, _ = X_features.shape
    out_reg = {f"upside_l2_h{h}": np.full((n_t, n_s), np.nan, dtype=np.float32) for h in horizons}
    out_cls = {f"{hd}_h{h}": np.full((n_t, n_s), np.nan, dtype=np.float32) for h in horizons for hd in ("top15", "bot20")}
    refit_starts = _compute_refit_boundaries(dates, cfg.refit_months)

    reg_params = {
        "boosting_type": "gbdt",
        "objective": "regression",
        "learning_rate": 0.04,
        "num_leaves": cfg.et_num_leaves,
        "max_depth": cfg.et_max_depth,
        "min_data_in_leaf": cfg.et_min_data_in_leaf,
        "feature_fraction": 0.40,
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
    cls_params = {**reg_params, "objective": "binary"}

    n_steps = len(refit_starts) - 1
    t_s = time.time()
    for k in range(n_steps):
        t0, t1 = refit_starts[k], refit_starts[k + 1]
        if t1 <= predict_start_idx:
            continue
        step_reg: dict[str, list[lgb.Booster]] = {}
        step_cls: dict[str, list[lgb.Booster]] = {}

        for h in horizons:
            tgt = ind_targets[h]
            st_stride = 10 if h <= 20 else 15
            packed = _gather_wide_right_tail_samples(
                X_features,
                train_mask,
                tgt,
                t0,
                embargo=h + 2,
                train_window=cfg.train_window,
                stride=st_stride,
                half_life=cfg.half_life,
                min_train_end=min_train_end,
                min_daily_obs=min_daily_obs,
                min_groups=min_groups,
            )
            if packed is None:
                continue
            X, y_wide, w_row, grp = packed

            y_top15_raw = np.zeros(len(y_wide), dtype=np.float32)
            y_bot20_raw = np.zeros(len(y_wide), dtype=np.float32)
            pos = 0
            for g in grp:
                yr = y_wide[pos : pos + g]
                q85 = np.quantile(yr, 0.85)
                q20 = np.quantile(yr, 0.20)
                y_top15_raw[pos : pos + g] = (yr >= q85).astype(np.float32)
                y_bot20_raw[pos : pos + g] = (yr <= q20).astype(np.float32)
                pos += g

            seeds = tuple(503 + k * 7 + h + 402 * s for s in range(cfg.n_seeds))
            ds = lgb.Dataset(
                X,
                label=y_wide,
                weight=w_row,
                params={"max_bin": 63, "verbose": -1, "num_threads": cfg.num_threads},
                free_raw_data=False,
            ).construct()
            step_reg[f"upside_l2_h{h}"] = [
                lgb.train(
                    {**reg_params, "seed": sd, "feature_fraction_seed": sd, "bagging_seed": sd},
                    ds,
                    num_boost_round=cfg.et_n_rounds,
                )
                for sd in seeds
            ]
            for hd, y_bin in (("top15", y_top15_raw), ("bot20", y_bot20_raw)):
                ds.set_label(y_bin)
                step_cls[f"{hd}_h{h}"] = [
                    lgb.train(
                        {**cls_params, "seed": sd, "feature_fraction_seed": sd, "bagging_seed": sd},
                        ds,
                        num_boost_round=cfg.et_n_rounds,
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
                f"    [right_tail_upside_ml] refit {k + 1}/{n_steps} ({dates[t0].strftime('%Y-%m-%d')}) "
                f"elapsed={time.time() - t_s:.1f}s",
                flush=True,
            )

    sc_reg = combine_gbdt_horizons(
        out_reg, pred_mask, horizons=horizons, horizon_weights=horizon_weights, objs=("upside_l2",)
    )
    sc_cls = combine_asymmetric_classifier_horizons(
        out_cls, pred_mask, w_bot=0.35, horizons=horizons, horizon_weights=horizon_weights
    )
    return 0.55 * probit_rank_score(sc_reg, pred_mask) + 0.45 * probit_rank_score(sc_cls, pred_mask)


def audit_baseline_exits(
    w_final: np.ndarray,
    open_p: np.ndarray,
    close_p: np.ndarray,
    traded: np.ndarray,
    univ: CausalUniverseMasks,
    indicators: dict[str, np.ndarray],
    effective_bear: np.ndarray,
    frozen_liq: np.ndarray,
    is_april: np.ndarray,
    eval_mask: np.ndarray,
    is_slice: np.ndarray,
    oos_slice: np.ndarray,
    cfg: SmallCapMLConfig,
) -> list[dict[str, Any]]:
    """Forensic attribution of every baseline exit event and post-exit T+5/T+10/T+20 drift."""
    n_t, n_s = w_final.shape
    ma10 = indicators["ma10"]
    ret5 = indicators["ret5"]

    # Precompute open-to-open forward returns from execution day (t+1) -> (t+1+h)
    fwd_ret: dict[int, np.ndarray] = {}
    for h in (5, 10, 20):
        arr = np.full((n_t, n_s), np.nan, dtype=np.float64)
        if h + 1 < n_t:
            o_in = open_p[1 : n_t - h]
            o_out = open_p[1 + h :]
            ok = (o_in > 0.0) & (o_out > 0.0) & np.isfinite(o_in) & np.isfinite(o_out)
            arr[: n_t - 1 - h] = np.where(ok, o_out / np.where(ok, o_in, 1.0) - 1.0, np.nan)
        fwd_ret[h] = arr

    pool_fwd20 = safe_row_mean(fwd_ret[20], univ.smallcap_pool)
    lu_sum_5 = pd.DataFrame((univ.base_liquid & univ.limit_up).astype(np.float64)).rolling(5, min_periods=1).sum().to_numpy()

    eval_indices = np.flatnonzero(eval_mask)
    if len(eval_indices) < 3:
        return []
    eval_start_i = int(eval_indices[0])
    eval_end_i = int(eval_indices[-1])
    is_cutoff_abs = int(eval_indices[np.flatnonzero(is_slice)[-1]]) if np.any(is_slice) else eval_start_i

    # Track active entries across the full timeline so holding age & entry price are exact
    active_entry_t: dict[int, int] = {}
    active_entry_px: dict[int, float] = {}
    events: list[dict[str, Any]] = []

    if n_t > 1:
        for i in np.flatnonzero(w_final[0] > 1e-4):
            idx = int(i)
            op_next = float(open_p[1, idx])
            active_entry_t[idx] = 0
            active_entry_px[idx] = op_next if (np.isfinite(op_next) and op_next > 0.0) else float(close_p[0, idx])

    for t in range(1, n_t - 1):
        prev_held = w_final[t - 1] > 1e-4
        curr_held = w_final[t] > 1e-4

        entered = np.flatnonzero((~prev_held) & curr_held)
        for i in entered:
            idx = int(i)
            op_next = float(open_p[t + 1, idx])
            active_entry_t[idx] = t
            active_entry_px[idx] = op_next if (np.isfinite(op_next) and op_next > 0.0) else float(close_p[t, idx])

        exited = np.flatnonzero(prev_held & (~curr_held))
        if t < eval_start_i or t > eval_end_i:
            for i in exited:
                active_entry_t.pop(int(i), None)
                active_entry_px.pop(int(i), None)
            continue

        is_oos_ev = t > is_cutoff_abs
        for i in exited:
            idx = int(i)
            en_t = active_entry_t.pop(idx, max(0, t - 1))
            en_px = active_entry_px.pop(idx, np.nan)
            ex_px = float(open_p[t + 1, idx])
            real_ret = (
                (ex_px / en_px - 1.0)
                if (np.isfinite(ex_px) and ex_px > 0.0 and np.isfinite(en_px) and en_px > 0.0)
                else np.nan
            )
            hold_days = max(1, t - en_t)

            if effective_bear[t]:
                reason = "regime_bear_or_crash"
            elif is_april[t] and cfg.april_scale <= 1e-6:
                reason = "regime_april_shield"
            elif frozen_liq[t] and cfg.liquidity_frozen_scale <= 1e-6:
                reason = "regime_frozen_liq"
            elif (
                univ.smallcap_pool[t, idx]
                and (not (cfg.exclude_yjyg_landmine and univ.yjyg_landmine[t, idx]))
                and (univ.limit_up[t, idx] or lu_sum_5[t, idx] >= float(cfg.max_recent_limit_ups_5d))
            ):
                reason = "limit_up_forced_exit"
            elif (
                univ.base_liquid[t, idx]
                and (not (cfg.exclude_yjyg_landmine and univ.yjyg_landmine[t, idx]))
                and (not univ.smallcap_pool[t, idx])
                and np.isfinite(univ.mv_rank[t, idx])
                and (univ.mv_rank[t, idx] > cfg.smallcap_mv_pct)
            ):
                reason = "mv_graduation_exit"
            elif not univ.tradable_universe[t, idx]:
                reason = "risk_or_liq_filter_exit"
            else:
                cl_t = float(close_p[t, idx])
                m10 = float(ma10[t, idx])
                r5 = float(ret5[t, idx])
                in_up = (
                    np.isfinite(cl_t)
                    and np.isfinite(m10)
                    and (cl_t > m10)
                    and ((np.isfinite(r5) and r5 > 0.0) or (np.isfinite(real_ret) and real_ret > 0.05))
                )
                reason = "rank_exit_in_uptrend" if in_up else "rank_exit_weak_or_flat"

            f5 = float(fwd_ret[5][t, idx])
            f10 = float(fwd_ret[10][t, idx])
            f20 = float(fwd_ret[20][t, idx])
            ex20 = (f20 - float(pool_fwd20[t])) if (np.isfinite(f20) and np.isfinite(pool_fwd20[t])) else np.nan
            events.append(
                {
                    "reason": reason,
                    "is_oos": is_oos_ev,
                    "hold_days": hold_days,
                    "realized_ret": real_ret,
                    "fwd5": f5,
                    "fwd10": f10,
                    "fwd20": f20,
                    "excess20": ex20,
                }
            )

    if not events:
        return []

    ev_df = pd.DataFrame(events)
    total_cnt = len(ev_df)
    reason_order = [
        "limit_up_forced_exit",
        "mv_graduation_exit",
        "risk_or_liq_filter_exit",
        "rank_exit_in_uptrend",
        "rank_exit_weak_or_flat",
        "regime_bear_or_crash",
        "regime_frozen_liq",
        "regime_april_shield",
    ]

    def _agg(sub: pd.DataFrame, label: str) -> dict[str, Any]:
        n_ev = len(sub)
        f20_v = sub["fwd20"].dropna()
        oos_f20_v = sub.loc[sub["is_oos"], "fwd20"].dropna()
        return {
            "exit_reason": label,
            "exits": int(n_ev),
            "share_pct": round(100.0 * n_ev / max(total_cnt, 1), 1),
            "avg_hold_d": round(float(sub["hold_days"].mean()), 1) if n_ev > 0 else None,
            "realized_ret_pct": round(float(sub["realized_ret"].mean() * 100.0), 2) if sub["realized_ret"].notna().any() else None,
            "fwd5_pct": round(float(sub["fwd5"].mean() * 100.0), 2) if sub["fwd5"].notna().any() else None,
            "fwd10_pct": round(float(sub["fwd10"].mean() * 100.0), 2) if sub["fwd10"].notna().any() else None,
            "fwd20_pct": round(float(f20_v.mean() * 100.0), 2) if len(f20_v) > 0 else None,
            "fwd20_excess_pct": round(float(sub["excess20"].mean() * 100.0), 2) if sub["excess20"].notna().any() else None,
            "missed_20pct_winner_rate": round(float((f20_v >= 0.20).mean() * 100.0), 1) if len(f20_v) > 0 else None,
            "oos_fwd20_pct": round(float(oos_f20_v.mean() * 100.0), 2) if len(oos_f20_v) > 0 else None,
        }

    rows: list[dict[str, Any]] = []
    for rsn in reason_order:
        sub = ev_df[ev_df["reason"] == rsn]
        if len(sub) > 0:
            rows.append(_agg(sub, rsn))
    rows.append(_agg(ev_df, "all_baseline_exits"))
    return rows


def audit_regime_whipsaw_spells(
    effective_bear: np.ndarray,
    frozen_liq: np.ndarray,
    is_april: np.ndarray,
    sc_always_ret: np.ndarray,
    shield_ret: np.ndarray,
) -> list[dict[str, Any]]:
    """Measure avoided loss vs missed upside across every off-regime spell (bear, frozen, April)."""
    n = len(sc_always_ret)
    if n < 2:
        return []

    # Shift signal masks by +1 day to align with next_open realized return on day t
    def _lag1(m: np.ndarray) -> np.ndarray:
        return np.concatenate([[False], np.asarray(m[:-1], dtype=bool)])

    bear_r = _lag1(effective_bear)
    apr_r = _lag1(is_april) & (~bear_r)
    frz_r = _lag1(frozen_liq) & (~bear_r) & (~apr_r)

    rows: list[dict[str, Any]] = []
    for label, mask in (
        ("BEAR_OR_CRASH_SPELLS", bear_r),
        ("FROZEN_LIQUIDITY_SPELLS", frz_r),
        ("APRIL_SHIELD_SPELLS", apr_r),
    ):
        starts = np.flatnonzero(mask & (~np.concatenate([[False], mask[:-1]])))
        ends = np.flatnonzero(mask & (~np.concatenate([mask[1:], [False]])))
        n_spells = len(starts)
        spell_lens: list[int] = []
        sc_spell_rets: list[float] = []
        sh_spell_rets: list[float] = []
        whipsaw_losses = 0
        for s_i, e_i in zip(starts, ends):
            sl = slice(int(s_i), int(e_i) + 1)
            sc_cum = float(np.prod(1.0 + sc_always_ret[sl]) - 1.0)
            sh_cum = float(np.prod(1.0 + shield_ret[sl]) - 1.0)
            spell_lens.append(int(e_i - s_i + 1))
            sc_spell_rets.append(sc_cum)
            sh_spell_rets.append(sh_cum)
            if sc_cum > sh_cum:
                whipsaw_losses += 1

        rows.append(
            {
                "regime_bucket": label,
                "spells": int(n_spells),
                "total_days": int(np.sum(mask)),
                "avg_spell_d": round(float(np.mean(spell_lens)), 1) if spell_lens else 0.0,
                "sc_mean_spell_pct": round(float(np.mean(sc_spell_rets) * 100.0), 2) if sc_spell_rets else 0.0,
                "shield_mean_spell_pct": round(float(np.mean(sh_spell_rets) * 100.0), 2) if sh_spell_rets else 0.0,
                "net_edge_vs_staying_pct": round(
                    float((np.mean(sh_spell_rets) - np.mean(sc_spell_rets)) * 100.0), 2
                )
                if sc_spell_rets
                else 0.0,
                "missed_rally_spell_pct": round(100.0 * whipsaw_losses / max(n_spells, 1), 1) if n_spells > 0 else 0.0,
            }
        )
    return rows


def compute_trade_profit_profile(
    units: np.ndarray,
    open_p: np.ndarray,
) -> dict[str, Any]:
    """Compute realized round-trip trade win rate, payoff ratio, and >=20%/50% big-winner counts."""
    n_t, n_s = units.shape
    entry_t: dict[int, int] = {}
    entry_px: dict[int, float] = {}
    rets: list[float] = []
    holds: list[int] = []

    for t in range(n_t):
        u_t = units[t]
        u_prev = units[t - 1] if t > 0 else np.zeros(n_s, dtype=np.float64)
        opened = np.flatnonzero((u_prev <= 1e-6) & (u_t > 1e-6))
        for i in opened:
            idx = int(i)
            px = float(open_p[t, idx])
            if np.isfinite(px) and px > 0.0:
                entry_t[idx] = t
                entry_px[idx] = px
        closed = np.flatnonzero((u_prev > 1e-6) & (u_t <= 1e-6))
        for i in closed:
            idx = int(i)
            en_px = entry_px.pop(idx, np.nan)
            en_t = entry_t.pop(idx, t)
            ex_px = float(open_p[t, idx])
            if np.isfinite(en_px) and en_px > 0.0 and np.isfinite(ex_px) and ex_px > 0.0:
                rets.append(ex_px / en_px - 1.0)
                holds.append(max(1, t - en_t))

    if not rets:
        return {
            "closed_trades": 0,
            "avg_hold_d": None,
            "win_trade_pct": None,
            "avg_win_pct": None,
            "avg_loss_pct": None,
            "payoff_ratio": None,
            "big_win_20pct_cnt": 0,
            "big_win_50pct_cnt": 0,
            "max_trade_pct": None,
        }

    arr = np.asarray(rets, dtype=np.float64)
    wins = arr[arr > 0.0]
    losses = arr[arr <= 0.0]
    avg_w = float(np.mean(wins)) if len(wins) > 0 else 0.0
    avg_l = float(np.mean(losses)) if len(losses) > 0 else 0.0
    payoff = float(avg_w / abs(avg_l)) if abs(avg_l) > 1e-9 else None
    return {
        "closed_trades": int(len(arr)),
        "avg_hold_d": round(float(np.mean(holds)), 1),
        "win_trade_pct": round(float(np.mean(arr > 0.0) * 100.0), 1),
        "avg_win_pct": round(avg_w * 100.0, 2),
        "avg_loss_pct": round(avg_l * 100.0, 2),
        "payoff_ratio": round(payoff, 2) if payoff is not None else None,
        "big_win_20pct_cnt": int(np.sum(arr >= 0.20)),
        "big_win_50pct_cnt": int(np.sum(arr >= 0.50)),
        "max_trade_pct": round(float(np.max(arr) * 100.0), 1),
    }


def _select_is_winner(
    rows: list[dict[str, Any]],
    baseline_is_mdd: float,
    *,
    max_mdd_worsen_pct: float = 3.5,
) -> dict[str, Any]:
    """Strictly in-sample selection (zero OOS peeking) balancing IS CAGR and IS Sharpe."""
    eligible = [
        r
        for r in rows
        if r.get("is_cagr_pct") is not None
        and r.get("is_sharpe") is not None
        and r.get("is_mdd_pct") is not None
        and float(r["is_mdd_pct"]) >= (baseline_is_mdd - max_mdd_worsen_pct)
    ]
    pool = eligible if eligible else [r for r in rows if r.get("is_sharpe") is not None]
    if not pool:
        return rows[0]

    cagrs = np.array([float(r["is_cagr_pct"] or 0.0) for r in pool], dtype=np.float64)
    sharpes = np.array([float(r["is_sharpe"] or 0.0) for r in pool], dtype=np.float64)
    c_sd = float(np.std(cagrs)) if len(cagrs) > 1 else 1.0
    s_sd = float(np.std(sharpes)) if len(sharpes) > 1 else 1.0
    c_z = (cagrs - float(np.mean(cagrs))) / max(c_sd, 1e-6)
    s_z = (sharpes - float(np.mean(sharpes))) / max(s_sd, 1e-6)
    best_i = int(np.argmax(0.55 * c_z + 0.45 * s_z))
    return pool[best_i]


def run_profit_exit_research_lab(
    cfg: SmallCapMLConfig,
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the complete Round-4 Profit Capture & Exit Forensic Lab (strictly read-only)."""
    t0 = time.time()
    if verbose:
        print("[ProfitExitLab] Step 1/5: Loading panel, universe & 85-feature matrix...", flush=True)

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

    # Step 2: Train 3 strictly causal ML score engines serially on the shared feature matrix
    if verbose:
        print("[ProfitExitLab] Step 2/5: Training production, right-tail upside & longer-horizon ML models...", flush=True)
    eff_seeds = 2 if n_t >= 400 else cfg.n_seeds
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

    all_horizons = (5, 10, 20, 40)
    raw_tgts = {h: build_open_to_open_target(open_p, traded, univ.limit_up_open, h) for h in all_horizons}
    bind_tgts = {
        h: build_beta_ind_residual_target(raw_tgts[h], ret, traded, univ.smallcap_pool, ind_codes, n_ind)
        for h in all_horizons
    }
    ind_tgts = {
        h: build_industry_residual_target(raw_tgts[h], univ.smallcap_pool, ind_codes, n_ind)
        for h in (10, 20, 40)
    }

    # 2a. Legacy production 3-model ensemble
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

    # 2b. Right-tail upside model (no vol penalty, wider right clip, 10/20/40d)
    upside_cfg = replace(cfg, n_seeds=int(cfg.n_seeds))
    sc_upside = run_walkforward_right_tail_upside_ml(
        X_sc,
        univ.smallcap_pool,
        univ.smallcap_pool,
        ind_tgts,
        all_dates,
        upside_cfg,
        horizons=(10, 20, 40),
        horizon_weights=(0.25, 0.45, 0.30),
        predict_start_idx=predict_start_idx,
        verbose=verbose,
    )
    gc.collect()

    # 2c. Longer-horizon (10/20/40d) 3-model ensemble
    long_cfg = replace(
        cfg,
        horizons=(10, 20, 40),
        horizon_weights=(0.25, 0.40, 0.35),
        n_seeds=int(cfg.n_seeds),
    )
    sc_long = train_smallcap_ml_ensemble(
        X_sc,
        univ.smallcap_pool,
        {h: bind_tgts[h] for h in (10, 20, 40)},
        univ.vol_20,
        all_dates,
        long_cfg,
        predict_start_idx=predict_start_idx,
        verbose=verbose,
    )["probit_ensemble"]

    del X_sc, raw_tgts, bind_tgts, ind_tgts
    gc.collect()

    # Smooth & blend model score bank (all strictly causal)
    model_score_bank: dict[str, np.ndarray] = {
        "prod_baseline": sc_prod,
        "right_tail_upside": sc_upside,
        "longer_horizon": sc_long,
        "blend_prod70_upside30": 0.70 * probit_rank_score(sc_prod, univ.smallcap_pool)
        + 0.30 * probit_rank_score(sc_upside, univ.smallcap_pool),
        "blend_prod50_long50": 0.50 * probit_rank_score(sc_prod, univ.smallcap_pool)
        + 0.50 * probit_rank_score(sc_long, univ.smallcap_pool),
    }

    # Build hold-universe masks
    hold_masks: dict[HoldPoolMode, np.ndarray] = {
        "prod_coupled": univ.tradable_universe,
        "decouple_limitup": univ.smallcap_pool & (~univ.yjyg_landmine if cfg.exclude_yjyg_landmine else True),
        "decouple_limitup_mv60": univ.base_liquid
        & (univ.mv_rank <= 0.60)
        & (~univ.yjyg_landmine if cfg.exclude_yjyg_landmine else True),
    }

    # Macro regime baseline signals & ETF shields (normal 5 bps and stress 20 bps)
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
    effective_bear_prod = in_bear_prod & (~bear_fe)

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

    def _run_sim(w_all: np.ndarray, *, rebalance_buffer: float, slippage_bps: float, shield_eval: np.ndarray, name: str):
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
            slippage_bps=slippage_bps,
            stamp_duty_bps=cfg.stamp_duty_bps,
            trading_days_per_year=cfg.trading_days_per_year,
        )
        res = simulate_exposures(panel_eval, w_all[eval_mask], sim_cfg, name=name)
        eq_ret = res.portfolio["capital_return"].to_numpy(dtype=np.float64)
        eq_open_lev = res.portfolio["open_leverage"].to_numpy(dtype=np.float64)
        sh_cost = 20.0 if slippage_bps >= 15.0 else cfg.effective_shield_cost_bps
        tot_ret = overlay_idle_cash_with_etf(
            eq_ret, eq_open_lev, shield_eval, sh_cost, aligned_at_open=True
        )
        ann_to = float(res.portfolio["turnover"].mean() * float(cfg.trading_days_per_year))
        return tot_ret, eq_ret, res.units, ann_to

    def _eval_spec(spec: ProfitExitVariantSpec) -> dict[str, Any]:
        sc_raw = model_score_bank[spec.model_key]
        sc_sm = rolling_mean(sc_raw, spec.score_smooth_days, min_p=1) if spec.score_smooth_days > 1 else sc_raw
        w_topk = build_enhanced_exit_weights(
            sc_sm,
            univ.tradable_universe,
            hold_masks[spec.hold_pool_mode],
            univ.smallcap_pool,
            sw_l1,
            open_p,
            close_p,
            univ.limit_up,
            indicators,
            top_k=spec.top_k,
            sell_buffer_k=spec.sell_buffer_k,
            max_ind_weight=spec.max_ind_weight,
            min_hold_days=spec.min_hold_days,
            check_every=cfg.check_every,
            hold_pool_mode=spec.hold_pool_mode,
            exit_mode=spec.exit_mode,
            weight_mode=spec.weight_mode,
        )
        w_fin, scale_arr = build_regime_scaled_weights(
            w_topk,
            close_p=close_p,
            ret=ret,
            traded=traded,
            base_liquid=univ.base_liquid,
            mv_rank=univ.mv_rank,
            limit_down=univ.limit_down,
            dates=all_dates,
            in_bear_prod=in_bear_prod,
            bear_fast_exit=bear_fe,
            frozen_liq=frozen_liq,
            cfg=cfg,
            regime_mode=spec.regime_mode,
        )
        tot_r8, eq_r8, units8, ann_to = _run_sim(
            w_fin,
            rebalance_buffer=spec.rebalance_buffer,
            slippage_bps=cfg.slippage_bps,
            shield_eval=sh_eval_normal,
            name=spec.name,
        )
        tot_r20, _, _, _ = _run_sim(
            w_fin,
            rebalance_buffer=spec.rebalance_buffer,
            slippage_bps=20.0,
            shield_eval=sh_eval_stress,
            name=f"{spec.name}__20bps",
        )
        s8 = pd.Series(tot_r8, index=eval_dates)
        s20 = pd.Series(tot_r20, index=eval_dates)
        m_f = compute_perf_summary(s8, cfg.trading_days_per_year)
        m_i = compute_perf_summary(s8.iloc[is_slice], cfg.trading_days_per_year) if np.any(is_slice) else {}
        m_o = compute_perf_summary(s8.iloc[oos_slice], cfg.trading_days_per_year) if np.any(oos_slice) else {}
        m_1 = compute_perf_summary(s8.iloc[recent_1y_slice], cfg.trading_days_per_year)
        m20_f = compute_perf_summary(s20, cfg.trading_days_per_year)
        m20_o = compute_perf_summary(s20.iloc[oos_slice], cfg.trading_days_per_year) if np.any(oos_slice) else {}
        yr = {str(k): float(v) for k, v in compute_yearly_returns(s8).items()}
        prof = compute_trade_profit_profile(units8, panel_eval.open)
        ord_wk = round(float(count_weekly_orders(w_fin[eval_mask], scale_arr[eval_mask] > 0.05)), 1)
        active_pct = round(float(np.mean(scale_arr[eval_mask]) * 100.0), 1)

        summary = {
            "variant": spec.name,
            "group": spec.group,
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
            "eq_exposure_pct": active_pct,
        }
        profit_row = {
            "variant": spec.name,
            "group": spec.group,
            **prof,
            "ann_turnover": round(ann_to, 2),
            "eq_exposure_pct": active_pct,
        }
        if verbose:
            print(
                f"  [{spec.group:<22s}] {spec.name:<32s} | Full={summary['full_cagr_pct']}% (Sh={summary['full_sharpe']}, "
                f"MDD={summary['full_mdd_pct']}%) | OOS={summary['oos_cagr_pct']}% (Sh={summary['oos_sharpe']}, "
                f"20bps={summary['slip20_oos_sh']}) | Payoff={prof['payoff_ratio']} | >=20%Wins={prof['big_win_20pct_cnt']}",
                flush=True,
            )
        return {
            "spec": spec,
            "summary": summary,
            "profit_profile": profit_row,
            "yearly": {"variant": spec.name, **yr},
            "w_final": w_fin,
            "w_topk": w_topk,
            "eq_ret": eq_r8,
        }

    # Step 3: Run Baseline + Forensic Exit Audit + Regime Whipsaw Audit
    if verbose:
        print("[ProfitExitLab] Step 3/5: Running baseline exit forensic audit & regime whipsaw audit...", flush=True)
    eval_results: dict[str, dict[str, Any]] = {}
    base_res = _eval_spec(CORE_ABLATION_SPECS[0])
    eval_results[CORE_ABLATION_SPECS[0].name] = base_res

    exit_forensic_rows = audit_baseline_exits(
        base_res["w_final"],
        open_p,
        close_p,
        traded,
        univ,
        indicators,
        effective_bear_prod,
        frozen_liq,
        is_april,
        eval_mask,
        is_slice,
        oos_slice,
        cfg,
    )
    _, sc_always_r, _, _ = _run_sim(
        base_res["w_topk"],
        rebalance_buffer=cfg.rebalance_buffer,
        slippage_bps=cfg.slippage_bps,
        shield_eval=sh_eval_normal,
        name="baseline_always_on_ref",
    )
    whipsaw_rows = audit_regime_whipsaw_spells(
        effective_bear_prod[eval_mask],
        frozen_liq[eval_mask],
        is_april[eval_mask],
        sc_always_r,
        sh_eval_normal,
    )

    # Step 4: Run all orthogonal single-axis ablations (Groups A, B, C, D, E)
    if verbose:
        print("[ProfitExitLab] Step 4/5: Running 24 orthogonal exit, sizing, regime & model ablations...", flush=True)
    for spec in CORE_ABLATION_SPECS[1:] + MODEL_UPGRADE_SPECS:
        eval_results[spec.name] = _eval_spec(spec)

    # Step 5: Strictly In-Sample Selection -> Blind OOS Full-Stack Showdown
    if verbose:
        print("[ProfitExitLab] Step 5/5: Running strictly IS-selected blind-OOS combination showdown...", flush=True)
    base_is_mdd = float(base_res["summary"]["is_mdd_pct"] or -25.0)
    b_rows = [
        eval_results[s.name]["summary"]
        for s in CORE_ABLATION_SPECS
        if s.group in ("universe_decouple", "exit_management") and s.name != "prod_baseline"
    ]
    c_rows = [eval_results[s.name]["summary"] for s in CORE_ABLATION_SPECS if s.group == "sizing_concentration"]
    d_rows = [eval_results[s.name]["summary"] for s in CORE_ABLATION_SPECS if s.group == "regime_switches"]
    e_rows = [eval_results["decouple_hold_limitup_mv60"]["summary"]] + [
        eval_results[s.name]["summary"] for s in MODEL_UPGRADE_SPECS
    ]

    best_exit_spec = eval_results[_select_is_winner(b_rows, base_is_mdd)["variant"]]["spec"]
    best_size_spec = eval_results[_select_is_winner(c_rows, base_is_mdd)["variant"]]["spec"]
    best_reg_spec = eval_results[_select_is_winner(d_rows, base_is_mdd)["variant"]]["spec"]
    best_mod_spec = eval_results[_select_is_winner(e_rows, base_is_mdd)["variant"]]["spec"]

    combo_specs: tuple[ProfitExitVariantSpec, ...] = (
        ProfitExitVariantSpec(
            name="combo_is_best_exit_only",
            group="blind_oos_combos",
            description=f"IS-selected exit winner ({best_exit_spec.name}) with prod sizing, regime & model.",
            model_key="prod_baseline",
            hold_pool_mode=best_exit_spec.hold_pool_mode,
            exit_mode=best_exit_spec.exit_mode,
            sell_buffer_k=best_exit_spec.sell_buffer_k,
            min_hold_days=best_exit_spec.min_hold_days,
        ),
        ProfitExitVariantSpec(
            name="combo_is_best_exit_plus_sizing",
            group="blind_oos_combos",
            description=f"IS-selected exit ({best_exit_spec.name}) + sizing ({best_size_spec.name}).",
            model_key="prod_baseline",
            hold_pool_mode=best_exit_spec.hold_pool_mode,
            exit_mode=best_exit_spec.exit_mode,
            weight_mode=best_size_spec.weight_mode,
            top_k=best_size_spec.top_k,
            sell_buffer_k=best_size_spec.sell_buffer_k if best_size_spec.top_k != 20 else best_exit_spec.sell_buffer_k,
            min_hold_days=best_exit_spec.min_hold_days,
            max_ind_weight=best_size_spec.max_ind_weight,
            rebalance_buffer=best_size_spec.rebalance_buffer,
        ),
        ProfitExitVariantSpec(
            name="combo_is_best_exit_plus_regime",
            group="blind_oos_combos",
            description=f"IS-selected exit ({best_exit_spec.name}) + regime ({best_reg_spec.name}).",
            model_key="prod_baseline",
            hold_pool_mode=best_exit_spec.hold_pool_mode,
            exit_mode=best_exit_spec.exit_mode,
            regime_mode=best_reg_spec.regime_mode,
            sell_buffer_k=best_exit_spec.sell_buffer_k,
            min_hold_days=best_exit_spec.min_hold_days,
        ),
        ProfitExitVariantSpec(
            name="combo_is_best_full_stack",
            group="blind_oos_combos",
            description=(
                f"Full IS-selected stack: exit={best_exit_spec.name}, sizing={best_size_spec.name}, "
                f"regime={best_reg_spec.name}, model={best_mod_spec.model_key}."
            ),
            model_key=best_mod_spec.model_key,
            hold_pool_mode=best_exit_spec.hold_pool_mode,
            exit_mode=best_exit_spec.exit_mode,
            weight_mode=best_size_spec.weight_mode,
            regime_mode=best_reg_spec.regime_mode,
            top_k=best_size_spec.top_k,
            sell_buffer_k=best_size_spec.sell_buffer_k if best_size_spec.top_k != 20 else best_exit_spec.sell_buffer_k,
            min_hold_days=best_exit_spec.min_hold_days,
            max_ind_weight=best_size_spec.max_ind_weight,
            rebalance_buffer=best_size_spec.rebalance_buffer,
        ),
        ProfitExitVariantSpec(
            name="combo_parsimonious_clean_bundle",
            group="blind_oos_combos",
            description="Zero-tuning parsimonious bundle: decouple limit-up/mv60 + MA10 trend exempt + 5% drift + trend-gated frozen.",
            model_key="prod_baseline",
            hold_pool_mode="decouple_limitup_mv60",
            exit_mode="trend_exempt_ma10",
            regime_mode="frozen_trend_gated",
            rebalance_buffer=0.050,
        ),
    )

    for spec in combo_specs:
        eval_results[spec.name] = _eval_spec(spec)

    all_ordered = list(CORE_ABLATION_SPECS) + list(MODEL_UPGRADE_SPECS) + list(combo_specs)
    scorecard_rows = [eval_results[s.name]["summary"] for s in all_ordered]
    profit_profile_rows = [eval_results[s.name]["profit_profile"] for s in all_ordered]

    # Compact yearly table: baseline + key group winners + all blind OOS combo bundles
    yearly_keys = list(
        dict.fromkeys(
            [
                "prod_baseline",
                "decouple_hold_limitup",
                "decouple_hold_limitup_mv60",
                best_exit_spec.name,
                best_size_spec.name,
                best_reg_spec.name,
                best_mod_spec.name,
                *[s.name for s in combo_specs],
            ]
        )
    )
    yearly_rows = [eval_results[k]["yearly"] for k in yearly_keys]

    elapsed = round(time.time() - t0, 1)
    if verbose:
        print(f"[ProfitExitLab] Completed {len(scorecard_rows)} variants in {elapsed:.1f}s.", flush=True)

    return {
        "meta": {
            "n_variants": len(scorecard_rows),
            "elapsed_sec": elapsed,
            "is_selected_exit": best_exit_spec.name,
            "is_selected_sizing": best_size_spec.name,
            "is_selected_regime": best_reg_spec.name,
            "is_selected_model": best_mod_spec.name,
        },
        "exit_forensic_audit": exit_forensic_rows,
        "regime_whipsaw_audit": whipsaw_rows,
        "ablation_scorecard": scorecard_rows,
        "trade_profit_profiles": profit_profile_rows,
        "key_yearly_returns": yearly_rows,
    }
