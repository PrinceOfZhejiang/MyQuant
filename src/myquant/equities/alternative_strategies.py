"""Orthogonal multi-strategy exploration lab for China A-share equities and domestic macro ETFs.

Explores 7 structurally distinct strategy families (14 strategies) strictly causally against the
shared read-only A-share research archive and evaluates each candidate both standalone and as a
complementary sleeve paired with the production small-cap ML champion.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import gc
import time
from typing import Any

import numpy as np
import pandas as pd

from myquant.core.engine import SimConfig, simulate_exposures
from myquant.core.panel import MarketPanel
from myquant.core.signals import ts_shift
from myquant.core.utils import ensure_utc
from myquant.equities.config import SmallCapMLConfig
from myquant.equities.features import (
    PackedFeatureMatrix,
    compute_core_valuation_factors,
    fast_cs_industry_rank,
    fast_cs_rank,
    rolling_max,
    rolling_mean,
    rolling_std,
    safe_row_mean,
)
from myquant.equities.macro_shield import (
    build_macro_shield,
    compute_bear_regime,
    compute_liquidity_regime_signals,
    load_macro_etf_panel,
    overlay_idle_cash_with_etf,
)
from myquant.equities.models import (
    build_beta_ind_residual_target,
    build_open_to_open_target,
    combine_gbdt_horizons,
    run_walkforward_gbdt,
    train_smallcap_ml_ensemble,
)
from myquant.equities.strategy import (
    apply_regime_state_machine,
    build_buffered_topk_weights,
    cache_to_market_panel,
    compute_perf_summary,
    compute_yearly_returns,
)
from myquant.equities.universe import CausalUniverseMasks, build_causal_liquid_universe

ALT_PANEL_KEYS: frozenset[str] = frozenset(
    {
        "dates_ns",
        "symbols",
        "sw_l1",
        "board",
        "days_since_ipo",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "returns",
        "volatility",
        "traded",
        "eligible",
        "turnover_rate",
        "outstanding_share",
        "val_total_mv",
        "val_circ_mv",
        "val_pe_ttm",
        "val_pb",
        "val_ps",
        "val_pcf",
        "val_peg",
        "margin_balance",
        "margin_buy",
        "bench_000300_SH",
        "bench_000905_SH",
        "bench_000852_SH",
        "bench_932000_CSI",
        "bench_000001_SH",
        "bench_399006_SZ",
    }
)


@dataclass(frozen=True)
class AlternativeStrategyMeta:
    """Metadata describing an orthogonal candidate strategy."""

    name: str
    family: str
    description: str


ALTERNATIVE_STRATEGY_CATALOG: tuple[AlternativeStrategyMeta, ...] = (
    AlternativeStrategyMeta(
        name="largecap_quality_lowvol_value",
        family="1_largecap_defensive",
        description="Top-35% cap quality-cashflow-value + low-vol defensive core (zero ML, active in April).",
    ),
    AlternativeStrategyMeta(
        name="largecap_garp_quality_growth",
        family="1_largecap_defensive",
        description="Top-50% cap GARP quality-growth + medium-term trend (zero ML, active in April).",
    ),
    AlternativeStrategyMeta(
        name="allcap_earnings_pead_drift",
        family="2_earnings_event",
        description="Fresh PIT earnings & forecast surprise drift (event slots; idle cash in macro shield).",
    ),
    AlternativeStrategyMeta(
        name="midlarge_earnings_turnaround_accel",
        family="2_earnings_event",
        description="Top-50% cap fundamental inflection (NP/Rev acceleration, ROE & margin expansion).",
    ),
    AlternativeStrategyMeta(
        name="sw_industry_momentum_leaders",
        family="3_industry_rotation",
        description="Shenwan L1 risk-adjusted momentum + anti-crowding rotation into sector leaders (MA60 gated).",
    ),
    AlternativeStrategyMeta(
        name="sw_industry_fundamental_trend",
        family="3_industry_rotation",
        description="Shenwan L1 earnings-breadth + trend rotation into high-ROE trend leaders (MA60 gated).",
    ),
    AlternativeStrategyMeta(
        name="high_breakout_chip_concentration",
        family="4_breakout_smartmoney",
        description="120d high-proximity breakout + shareholder chip concentration (opposite of dip reversal).",
    ),
    AlternativeStrategyMeta(
        name="inst_smart_money_momentum",
        family="4_breakout_smartmoney",
        description="Positive Dragon-Tiger institutional net-buy + chip drop + uptrend confirmation.",
    ),
    AlternativeStrategyMeta(
        name="midlarge_long_horizon_ridge",
        family="5_midlarge_ml",
        description="Top-50% cap 20/40/60d walk-forward Ridge on 36 institutional features (quarterly refit).",
    ),
    AlternativeStrategyMeta(
        name="midlarge_long_horizon_lgbm",
        family="5_midlarge_ml",
        description="Top-50% cap 20/40/60d regularized shallow LightGBM on 36 institutional features.",
    ),
    AlternativeStrategyMeta(
        name="macro_allweather_risk_parity",
        family="6_macro_cta",
        description="4-quadrant domestic All-Weather Risk Parity (Equities/Rates/Gold/Commodities + MA60 filter).",
    ),
    AlternativeStrategyMeta(
        name="index_style_macro_rotation",
        family="6_macro_cta",
        description="Broad index style (CSI300/500/1000/ChiNext) + domestic bond/gold/commodity CTA rotation.",
    ),
    AlternativeStrategyMeta(
        name="smallcap_alpha_csi1000_hedged",
        family="7_market_neutral",
        description="Always-on small-cap ML alpha hedged 100% with CSI 1000 (net of 6%/yr basis drag).",
    ),
    AlternativeStrategyMeta(
        name="midlarge_alpha_csi500_hedged",
        family="7_market_neutral",
        description="Always-on mid-large ML alpha hedged 100% with CSI 500 (net of 4%/yr basis drag).",
    ),
)

ALTERNATIVE_STRATEGY_MAP: dict[str, AlternativeStrategyMeta] = {
    meta.name: meta for meta in ALTERNATIVE_STRATEGY_CATALOG
}


def _opt_arr(store: dict[str, np.ndarray], key: str, shape: tuple[int, int]) -> np.ndarray:
    """Safely load an optional 2D array as float64 or return all-NaN if absent."""
    if key in store:
        return np.asarray(store[key], dtype=np.float64)
    return np.full(shape, np.nan, dtype=np.float64)


def _weighted_rank_blend(
    components: list[tuple[np.ndarray, float, bool]],
    mask: np.ndarray,
    *,
    min_weight_frac: float = 0.50,
) -> np.ndarray:
    """Blend cross-sectional percentile ranks with available-weight renormalization.

    Each tuple is `(raw_array, weight, neutral_if_nan)`. When `neutral_if_nan=True`, missing entries
    inside `mask` contribute a neutral 0.5 rank instead of reducing effective weight.
    """
    n_t, n_s = mask.shape
    num = np.zeros((n_t, n_s), dtype=np.float64)
    den = np.zeros((n_t, n_s), dtype=np.float64)
    total_w = float(sum(w for _, w, _ in components))

    for arr, w, neutral_nan in components:
        rk = fast_cs_rank(arr, mask=mask & np.isfinite(arr), pct=True)
        if neutral_nan:
            rk_use = np.where(mask, np.where(np.isfinite(rk), rk, 0.5), np.nan)
            ok = mask
        else:
            rk_use = rk
            ok = mask & np.isfinite(rk)
        num += np.where(ok, w * np.nan_to_num(rk_use, nan=0.0), 0.0)
        den += np.where(ok, w, 0.0)

    min_w = max(1e-9, total_w * float(min_weight_frac))
    return np.where(mask & (den >= min_w), num / np.where(den >= min_w, den, 1.0), np.nan)


def _apply_inv_vol_weights(
    w_ew: np.ndarray,
    vol_20: np.ndarray,
    *,
    vol_floor_ann: float = 0.18,
    vol_cap_ann: float = 0.55,
    ann_days: int = 242,
) -> np.ndarray:
    """Reweight active positions inversely by clipped causal 20-day annualized volatility."""
    w = np.asarray(w_ew, dtype=np.float64)
    active = w > 0.0
    if not np.any(active):
        return w.copy()
    ann_v = np.asarray(vol_20, dtype=np.float64) * np.sqrt(float(ann_days))
    ann_v = np.where(np.isfinite(ann_v) & (ann_v > 0.0), ann_v, 0.30)
    clipped = np.clip(ann_v, float(vol_floor_ann), float(vol_cap_ann))
    raw = np.where(active, 1.0 / clipped, 0.0)
    row_sum = np.sum(raw, axis=1, keepdims=True)
    orig_sum = np.sum(w, axis=1, keepdims=True)
    return np.where(row_sum > 1e-12, (raw / np.where(row_sum > 1e-12, row_sum, 1.0)) * orig_sum, w)


def _compute_mild_trend_scale(
    ret_a: np.ndarray,
    pool_mask: np.ndarray,
    *,
    fast_ma: int = 60,
    slow_ma: int = 120,
    bear_scale: float = 0.50,
) -> np.ndarray:
    """Causal soft defensive throttle: cut equity scale to `bear_scale` only below both MA60 & MA120."""
    ew_ret = safe_row_mean(ret_a, pool_mask)
    nav = np.cumprod(1.0 + ew_ret)
    s_nav = pd.Series(nav)
    ma_f = s_nav.rolling(fast_ma, min_periods=min(fast_ma, 25)).mean().to_numpy(dtype=np.float64)
    ma_s = s_nav.rolling(slow_ma, min_periods=min(slow_ma, 45)).mean().to_numpy(dtype=np.float64)
    below = np.isfinite(ma_f) & np.isfinite(ma_s) & (nav < ma_f) & (nav < ma_s)
    return np.where(below, float(bear_scale), 1.0)


def _build_event_slot_weights(
    score: np.ndarray,
    event_gate: np.ndarray,
    tradable_mask: np.ndarray,
    base_liquid: np.ndarray,
    yjyg_landmine: np.ndarray,
    close_p: np.ndarray,
    sw_l1: np.ndarray,
    *,
    max_slots: int = 20,
    hold_days: int = 25,
    max_ind_weight: float = 0.25,
    stop_loss: float = -0.10,
) -> np.ndarray:
    """Strictly causal fixed-slot event allocator; unfilled slots stay in cash for macro shield."""
    n_t, n_s = score.shape
    w = np.zeros((n_t, n_s), dtype=np.float64)
    groups = np.where(sw_l1 == "", "_OTHER", sw_l1)
    max_per_ind = max(1, int(np.floor(max_slots * max_ind_weight + 1e-9)))
    slot_w = 1.0 / float(max_slots)

    # Active holdings: idx -> (age_days, entry_close)
    held: dict[int, tuple[int, float]] = {}

    for t in range(n_t):
        next_held: dict[int, tuple[int, float]] = {}
        ind_cnt: dict[str, int] = {}

        # 1. Maintain existing event positions unless expired, landmine, untradable, or stopped out
        for idx, (age, entry_c) in held.items():
            new_age = age + 1
            c_now = float(close_p[t, idx])
            if (not bool(base_liquid[t, idx])) or bool(yjyg_landmine[t, idx]):
                continue
            if not (np.isfinite(c_now) and c_now > 0.0 and entry_c > 0.0):
                continue
            if (c_now / entry_c - 1.0) <= stop_loss:
                continue
            # Refresh hold clock if stock receives a fresh positive event
            if bool(event_gate[t, idx]) and bool(tradable_mask[t, idx]):
                new_age = 0
                entry_c = c_now
            if new_age >= hold_days:
                continue
            g = str(groups[idx])
            if ind_cnt.get(g, 0) >= max_per_ind:
                continue
            next_held[idx] = (new_age, entry_c)
            ind_cnt[g] = ind_cnt.get(g, 0) + 1

        # 2. Fill empty slots strictly from fresh event candidates
        if len(next_held) < max_slots:
            valid = event_gate[t] & tradable_mask[t] & np.isfinite(score[t])
            cands = np.flatnonzero(valid)
            if len(cands) > 0:
                order = cands[np.argsort(-score[t, cands])]
                for raw_i in order:
                    if len(next_held) >= max_slots:
                        break
                    i = int(raw_i)
                    if i in next_held:
                        continue
                    g = str(groups[i])
                    if ind_cnt.get(g, 0) >= max_per_ind:
                        continue
                    c_now = float(close_p[t, i])
                    if not (np.isfinite(c_now) and c_now > 0.0):
                        continue
                    next_held[i] = (0, c_now)
                    ind_cnt[g] = ind_cnt.get(g, 0) + 1

        held = next_held
        if held:
            for i in held:
                w[t, i] = slot_w
    return w


def _build_fixed_slot_trend_weights(
    score: np.ndarray,
    entry_mask: np.ndarray,
    hold_mask: np.ndarray,
    sw_l1: np.ndarray,
    *,
    max_slots: int = 20,
    sell_buffer_k: int = 80,
    min_hold_days: int = 15,
    max_ind_weight: float = 0.25,
    check_every: int = 5,
) -> np.ndarray:
    """Causal fixed-slot top-K allocator allowing partial cash when few stocks pass entry_mask."""
    n_t, n_s = score.shape
    w = np.zeros((n_t, n_s), dtype=np.float64)
    groups = np.where(sw_l1 == "", "_OTHER", sw_l1)
    max_per_ind = max(1, int(np.floor(max_slots * max_ind_weight + 1e-9)))
    slot_w = 1.0 / float(max_slots)

    held_age: dict[int, int] = {}
    curr_w = np.zeros(n_s, dtype=np.float64)

    for t in range(n_t):
        for i in list(held_age.keys()):
            held_age[i] += 1

        if t % check_every != 0 and len(held_age) > 0:
            # Drop any position that violates hard hold_mask even between rebalance dates
            if all(bool(hold_mask[t, i]) for i in held_age):
                w[t] = curr_w
                continue

        sc = score[t]
        hold_valid = hold_mask[t] & np.isfinite(sc)
        cands_all = np.flatnonzero(hold_valid)
        rank_of: dict[int, int] = {}
        if len(cands_all) > 0:
            order_all = cands_all[np.argsort(-sc[cands_all])]
            rank_of = {int(idx): r + 1 for r, idx in enumerate(order_all)}

        selected: list[int] = []
        ind_cnt: dict[str, int] = {}

        kept = [
            i
            for i, age in held_age.items()
            if i in rank_of and (rank_of[i] <= sell_buffer_k or age < min_hold_days)
        ]
        kept.sort(key=lambda i: rank_of[i])
        for i in kept:
            g = str(groups[i])
            if ind_cnt.get(g, 0) < max_per_ind and len(selected) < max_slots:
                selected.append(i)
                ind_cnt[g] = ind_cnt.get(g, 0) + 1

        entry_cands = np.flatnonzero(entry_mask[t] & np.isfinite(sc))
        if len(entry_cands) > 0 and len(selected) < max_slots:
            order_ent = entry_cands[np.argsort(-sc[entry_cands])]
            sel_set = set(selected)
            for idx in order_ent:
                if len(selected) >= max_slots:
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

        held_age = {i: held_age.get(i, 0) for i in selected}
        curr_w = np.zeros(n_s, dtype=np.float64)
        if selected:
            curr_w[selected] = slot_w
        w[t] = curr_w
    return w


def _build_sw_industry_rotation_weights(
    ret_a: np.ndarray,
    amt_a: np.ndarray,
    pv_mv: np.ndarray,
    base_mask: np.ndarray,
    tradable_mask: np.ndarray,
    sw_l1: np.ndarray,
    leader_score: np.ndarray,
    *,
    fundamental_breadth: np.ndarray | None = None,
    top_n_ind: int = 4,
    leaders_per_ind: int = 5,
    rebal_every: int = 5,
    min_hold_days: int = 10,
) -> np.ndarray:
    """Two-layer top-down Shenwan L1 industry rotation into intra-industry leaders (MA60 gated)."""
    n_t, n_s = ret_a.shape
    w = np.zeros((n_t, n_s), dtype=np.float64)

    valid_inds = [str(g) for g in pd.unique(sw_l1) if str(g) not in ("", "_OTHER")]
    ind_cols_map: list[tuple[str, np.ndarray]] = []
    for g in valid_inds:
        cols = np.flatnonzero(sw_l1 == g)
        if len(cols) >= 5:
            ind_cols_map.append((g, cols))
    n_ind = len(ind_cols_map)
    if n_ind < 2:
        return w

    k_ind = min(int(top_n_ind), max(2, n_ind // 2))
    ind_buf = min(n_ind, k_ind + 2)

    lag_mv = ts_shift(pv_mv, 1)
    ind_ret = np.zeros((n_t, n_ind), dtype=np.float64)
    ind_amt = np.zeros((n_t, n_ind), dtype=np.float64)
    ind_fund = np.full((n_t, n_ind), np.nan, dtype=np.float64)

    for j, (_g, cols) in enumerate(ind_cols_map):
        m_sub = base_mask[:, cols]
        r_sub = ret_a[:, cols]
        mv_sub = lag_mv[:, cols]
        ok = m_sub & np.isfinite(r_sub)
        # Mildly capped cap-weight (sqrt(mv)) balances leaders without single-stock monopoly
        w_mv = np.where(ok & np.isfinite(mv_sub) & (mv_sub > 0.0), np.sqrt(np.maximum(mv_sub, 0.0)), 0.0)
        w_sum = np.sum(w_mv, axis=1)
        eq_r = safe_row_mean(r_sub, m_sub)
        cap_r = np.sum(w_mv * np.nan_to_num(r_sub, nan=0.0), axis=1) / np.where(w_sum > 0.0, w_sum, 1.0)
        ind_ret[:, j] = np.where(w_sum > 0.0, cap_r, eq_r)
        ind_amt[:, j] = np.nansum(np.where(m_sub, np.nan_to_num(amt_a[:, cols], nan=0.0), 0.0), axis=1)
        if fundamental_breadth is not None:
            ind_fund[:, j] = safe_row_mean(fundamental_breadth[:, cols], m_sub)

    ind_nav = np.cumprod(1.0 + ind_ret, axis=0)
    ind_ma60 = rolling_mean(ind_nav, 60, min_p=30)
    ind_r20 = ind_nav / np.where(ts_shift(ind_nav, 20) > 0.0, ts_shift(ind_nav, 20), np.nan) - 1.0
    ind_r60 = ind_nav / np.where(ts_shift(ind_nav, 60) > 0.0, ts_shift(ind_nav, 60), np.nan) - 1.0
    ind_r120 = ind_nav / np.where(ts_shift(ind_nav, 120) > 0.0, ts_shift(ind_nav, 120), np.nan) - 1.0
    ind_v20 = np.maximum(rolling_std(ind_ret, 20, min_p=10), 0.008)
    ind_v60 = np.maximum(rolling_std(ind_ret, 60, min_p=25), 0.008)

    tot_amt = np.maximum(np.sum(ind_amt, axis=1, keepdims=True), 1.0)
    amt_share = ind_amt / tot_amt
    crowd_z = (
        rolling_mean(amt_share, 5, min_p=3) - rolling_mean(amt_share, 120, min_p=40)
    ) / np.maximum(rolling_std(amt_share, 120, min_p=40), 1e-4)

    rk_m20 = fast_cs_rank(ind_r20 / ind_v20, pct=True)
    rk_m60 = fast_cs_rank(ind_r60 / ind_v60, pct=True)
    rk_m120 = fast_cs_rank(ind_r120 / ind_v60, pct=True)
    w_m = (
        np.where(np.isfinite(rk_m20), 0.40, 0.0)
        + np.where(np.isfinite(rk_m60), 0.40, 0.0)
        + np.where(np.isfinite(rk_m120), 0.20, 0.0)
    )
    mom_num = (
        0.40 * np.nan_to_num(rk_m20, nan=0.0)
        + 0.40 * np.nan_to_num(rk_m60, nan=0.0)
        + 0.20 * np.nan_to_num(rk_m120, nan=0.0)
    )
    mom_score = np.where(w_m >= 0.40, mom_num / np.where(w_m >= 0.40, w_m, 1.0), np.nan)
    crowd_pen = np.where(np.isfinite(crowd_z) & (crowd_z > 2.2), 0.25, 0.0)
    if fundamental_breadth is not None:
        fund_rk = fast_cs_rank(ind_fund, pct=True)
        ind_score = 0.55 * np.nan_to_num(fund_rk, nan=0.5) + 0.45 * np.nan_to_num(mom_score, nan=0.5) - 0.5 * crowd_pen
    else:
        ind_score = mom_score - crowd_pen

    ind_slot_w = 1.0 / float(k_ind)
    held_inds: list[int] = []
    held_stock_age: dict[int, int] = {}
    curr_w = np.zeros(n_s, dtype=np.float64)

    for t in range(n_t):
        for i in list(held_stock_age.keys()):
            held_stock_age[i] += 1

        if t < 60:
            continue
        if t % rebal_every != 0 and t > 60:
            w[t] = curr_w
            continue

        sc_i = ind_score[t]
        ok_i = np.isfinite(sc_i) & np.isfinite(ind_ma60[t])
        if not np.any(ok_i):
            curr_w = np.zeros(n_s, dtype=np.float64)
            held_inds = []
            held_stock_age = {}
            w[t] = curr_w
            continue

        valid_j = np.flatnonzero(ok_i)
        order_j = valid_j[np.argsort(-sc_i[valid_j])]
        rank_j = {int(j): r + 1 for r, j in enumerate(order_j)}

        chosen_inds: list[int] = []
        for j in held_inds:
            if j in rank_j and rank_j[j] <= ind_buf and len(chosen_inds) < k_ind:
                chosen_inds.append(j)
        for j in order_j:
            if len(chosen_inds) >= k_ind:
                break
            ji = int(j)
            if ji not in chosen_inds:
                chosen_inds.append(ji)
        held_inds = chosen_inds

        w_t = np.zeros(n_s, dtype=np.float64)
        next_stock_age: dict[int, int] = {}

        for j in chosen_inds:
            # Per-industry MA60 trend gate: failing industries park in macro ETF shield
            if not (ind_nav[t, j] > ind_ma60[t, j]):
                continue
            cols = ind_cols_map[j][1]
            c_ok = tradable_mask[t, cols] & np.isfinite(leader_score[t, cols])
            cands = cols[c_ok]
            if len(cands) == 0:
                continue
            ord_c = cands[np.argsort(-leader_score[t, cands])]
            rk_c = {int(idx): r + 1 for r, idx in enumerate(ord_c)}
            keep_buf = max(leaders_per_ind * 2, 10)

            picks: list[int] = []
            prev_in_ind = [i for i in held_stock_age if i in rk_c and (rk_c[i] <= keep_buf or held_stock_age[i] < min_hold_days)]
            prev_in_ind.sort(key=lambda i: rk_c[i])
            for i in prev_in_ind:
                if len(picks) < leaders_per_ind:
                    picks.append(i)
            for raw_i in ord_c:
                if len(picks) >= leaders_per_ind:
                    break
                i = int(raw_i)
                if i not in picks:
                    picks.append(i)

            if picks:
                per_stock_w = ind_slot_w / float(len(picks))
                for i in picks:
                    w_t[i] = per_stock_w
                    next_stock_age[i] = held_stock_age.get(i, 0)

        held_stock_age = next_stock_age
        curr_w = w_t
        w[t] = curr_w
    return w


def _build_midlarge_packed_features(
    panel_data: dict[str, np.ndarray],
    hetero_data: dict[str, np.ndarray],
    hetero_extra_data: dict[str, np.ndarray],
    base_mask: np.ndarray,
    midlarge_mask: np.ndarray,
    pv_mv: np.ndarray,
    ind_codes: np.ndarray,
    n_ind: int,
) -> PackedFeatureMatrix:
    """Build compact 36-feature causal matrix ranked strictly inside mid-large cap universe."""
    n_t, n_s = midlarge_mask.shape
    row_t, col_s = np.nonzero(midlarge_mask)
    counts = np.sum(midlarge_mask, axis=1, dtype=np.int64)
    offsets = np.zeros(n_t + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    n_valid = len(row_t)

    feature_names: tuple[str, ...] = (
        "val_ep_ttm",
        "val_bp",
        "val_sp",
        "val_cfp",
        "inv_peg",
        "ind_rel_val_ep",
        "ind_rel_val_bp",
        "pit_roe_ann",
        "ind_rel_pit_roe_ann",
        "pit_roe_chg_yoy",
        "pit_np_yoy",
        "pit_rev_yoy",
        "pit_np_qoq",
        "pit_rev_qoq",
        "pit_np_accel",
        "pit_rev_accel",
        "pit_gm_chg_yoy",
        "pit_npm_chg_yoy",
        "pit_cash_conv",
        "pit_cfo_to_bv",
        "pit_accrual_qual",
        "pit_prof_streak",
        "pit_fresh_earn_drift",
        "yjyg_surp_vs_prev",
        "ret_20d",
        "ret_60d",
        "ret_120d",
        "dist_hi_120d",
        "close_div_ma60",
        "neg_vol_20d",
        "neg_downside_vol_20d",
        "neg_log_turn_20d",
        "amt_stability_20d",
        "gdhs_neg_chg_2p",
        "gdhs_chip_accel",
        "lhb_inst_net_60d",
    )
    values = np.empty((n_valid, len(feature_names)), dtype=np.float32)

    def _write_col(col_idx: int, arr2d: np.ndarray, *, rank_cs: bool = True) -> None:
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

    f_idx = {fn: j for j, fn in enumerate(feature_names)}
    val_map = compute_core_valuation_factors(panel_data)
    _write_col(f_idx["val_ep_ttm"], val_map["val_ep_ttm"])
    _write_col(f_idx["val_bp"], val_map["val_bp"])
    _write_col(f_idx["val_sp"], val_map["val_sp"])
    _write_col(f_idx["val_cfp"], val_map["val_cfp"])
    _write_col(
        f_idx["ind_rel_val_ep"],
        fast_cs_industry_rank(val_map["val_ep_ttm"], midlarge_mask, ind_codes, n_ind),
        rank_cs=False,
    )
    _write_col(
        f_idx["ind_rel_val_bp"],
        fast_cs_industry_rank(val_map["val_bp"], midlarge_mask, ind_codes, n_ind),
        rank_cs=False,
    )
    del val_map

    peg = _opt_arr(panel_data, "val_peg", (n_t, n_s))
    inv_peg = np.where(np.isfinite(peg) & (peg > 0.05) & (peg < 20.0), 1.0 / np.where(peg > 0.05, peg, 1.0), np.nan)
    _write_col(f_idx["inv_peg"], inv_peg)
    del peg, inv_peg

    roe = _opt_arr(hetero_data, "pit_roe_ann", (n_t, n_s))
    _write_col(f_idx["pit_roe_ann"], roe)
    _write_col(
        f_idx["ind_rel_pit_roe_ann"],
        fast_cs_industry_rank(roe, midlarge_mask, ind_codes, n_ind),
        rank_cs=False,
    )
    del roe

    for key in (
        "pit_roe_chg_yoy",
        "pit_np_yoy",
        "pit_rev_yoy",
        "pit_np_qoq",
        "pit_rev_qoq",
        "pit_np_accel",
        "pit_gm_chg_yoy",
        "pit_cfo_to_bv",
        "pit_accrual_qual",
        "pit_fresh_earn_drift",
        "yjyg_surp_vs_prev",
        "gdhs_neg_chg_2p",
        "lhb_inst_net_60d",
    ):
        _write_col(f_idx[key], _opt_arr(hetero_data, key, (n_t, n_s)), rank_cs=(key != "yjyg_surp_vs_prev"))

    for key in ("pit_rev_accel", "pit_npm_chg_yoy", "pit_cash_conv", "pit_prof_streak", "gdhs_chip_accel"):
        _write_col(f_idx[key], _opt_arr(hetero_extra_data, key, (n_t, n_s)))

    close_p = panel_data["close"].astype(np.float64)
    high_p = panel_data["high"].astype(np.float64)
    ret = panel_data["returns"].astype(np.float64)
    traded = panel_data["traded"].astype(bool)
    turn = panel_data["turnover_rate"].astype(np.float64)
    amt = panel_data["amount"].astype(np.float64)

    ret_a = np.where(traded & np.isfinite(ret), ret, np.nan)
    c_20 = ts_shift(close_p, 20)
    c_60 = ts_shift(close_p, 60)
    c_120 = ts_shift(close_p, 120)
    _write_col(f_idx["ret_20d"], close_p / np.where(c_20 > 0.0, c_20, np.nan) - 1.0)
    _write_col(f_idx["ret_60d"], close_p / np.where(c_60 > 0.0, c_60, np.nan) - 1.0)
    _write_col(f_idx["ret_120d"], close_p / np.where(c_120 > 0.0, c_120, np.nan) - 1.0)

    hi_120 = rolling_max(np.where(traded & (high_p > 0.0), high_p, np.nan), 120, min_p=40)
    _write_col(f_idx["dist_hi_120d"], close_p / np.where(hi_120 > 0.0, hi_120, np.nan))
    ma60 = rolling_mean(close_p, 60, min_p=30)
    _write_col(f_idx["close_div_ma60"], close_p / np.where(ma60 > 0.0, ma60, np.nan) - 1.0)
    del c_20, c_60, c_120, hi_120, ma60

    vol20 = rolling_std(ret_a, 20, min_p=10)
    _write_col(f_idx["neg_vol_20d"], -vol20)
    dn_sq = np.where(np.isfinite(ret_a), np.minimum(ret_a, 0.0) ** 2, np.nan)
    _write_col(f_idx["neg_downside_vol_20d"], -np.sqrt(np.maximum(rolling_mean(dn_sq, 20, min_p=10), 0.0)))
    del vol20, dn_sq

    turn_a = np.where(traded & np.isfinite(turn) & (turn > 0.0), turn, np.nan)
    t_m20 = rolling_mean(turn_a, 20, min_p=10)
    _write_col(f_idx["neg_log_turn_20d"], -np.log(np.where(t_m20 > 0.0, t_m20, np.nan)))
    del turn_a, t_m20

    log_amt = np.where(traded & np.isfinite(amt) & (amt > 0.0), np.log(np.where(amt > 0.0, amt, 1.0)), np.nan)
    _write_col(f_idx["amt_stability_20d"], -rolling_std(log_amt, 20, min_p=10))
    del log_amt
    gc.collect()

    return PackedFeatureMatrix(
        values=values,
        offsets=offsets,
        row_t=row_t.astype(np.int32),
        col_s=col_s.astype(np.int32),
        shape_ts=(n_t, n_s),
        feature_names=feature_names,
    )


def _extract_benchmark_returns(
    panel_data: dict[str, np.ndarray],
    ret_a: np.ndarray,
    base_mask: np.ndarray,
    mv_rank: np.ndarray,
    board: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return causal daily return series for CSI300, CSI500, CSI1000, and ChiNext with synthetic fallbacks."""
    n_t = ret_a.shape[0]
    proxies = {
        "CSI300": safe_row_mean(ret_a, base_mask & (mv_rank >= 0.80)),
        "CSI500": safe_row_mean(ret_a, base_mask & (mv_rank >= 0.50) & (mv_rank < 0.80)),
        "CSI1000": safe_row_mean(ret_a, base_mask & (mv_rank >= 0.20) & (mv_rank < 0.50)),
        "ChiNext": safe_row_mean(ret_a, base_mask & (board == "chinext")[None, :]),
    }
    key_map = {
        "CSI300": "bench_000300_SH",
        "CSI500": "bench_000905_SH",
        "CSI1000": "bench_000852_SH",
        "ChiNext": "bench_399006_SZ",
    }
    out: dict[str, np.ndarray] = {}
    for label, pkey in key_map.items():
        proxy = proxies[label]
        if pkey in panel_data:
            px = np.asarray(panel_data[pkey], dtype=np.float64)
            r = np.zeros(n_t, dtype=np.float64)
            if n_t > 1:
                prev = px[:-1]
                cur = px[1:]
                ok = np.isfinite(prev) & (prev > 0.0) & np.isfinite(cur) & (cur > 0.0)
                r[1:] = np.where(ok, cur / np.where(ok, prev, 1.0) - 1.0, proxy[1:])
            out[label] = np.clip(np.nan_to_num(r, nan=0.0), -0.15, 0.15)
        else:
            out[label] = np.clip(np.nan_to_num(proxy, nan=0.0), -0.15, 0.15)
    return out


def _friday_rebal_mask(dates: pd.DatetimeIndex) -> np.ndarray:
    """Monday-anchored causal weekly Friday rebalance mask (invariant to slice start)."""
    n_t = len(dates)
    rebal = np.zeros(n_t, dtype=bool)
    if n_t == 0:
        return rebal
    dn = dates.tz_localize(None) if dates.tz is not None else dates
    anchor = pd.Timestamp("2018-01-01")
    abs_wk = ((dn.normalize() - anchor).days // 7).to_numpy(dtype=np.int64)
    wk_ends = np.flatnonzero(abs_wk[:-1] != abs_wk[1:])
    if len(wk_ends) > 0:
        rebal[wk_ends] = True
    if int(dn[-1].weekday()) == 4:
        rebal[-1] = True
    return rebal


def _simulate_macro_allweather_risk_parity(
    dates: pd.DatetimeIndex,
    bench_rets: dict[str, np.ndarray],
    ret_tr: pd.DataFrame,
    ret_exec: pd.DataFrame,
    elig_df: pd.DataFrame,
    *,
    cost_bps: float = 5.0,
    eval_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """4-quadrant domestic All-Weather Risk Parity + MA60 trend filter on Equities & Commodities."""
    n_t = len(dates)
    rebal = _friday_rebal_mask(dates)

    # Quadrant return streams (strictly causal)
    q_eq_sig = 0.5 * bench_rets["CSI300"] + 0.5 * bench_rets["CSI500"]
    q_gold_sig = ret_tr["518880.SH"].to_numpy(dtype=np.float64)
    q_gold_ex = ret_exec["518880.SH"].to_numpy(dtype=np.float64)
    b10_sig = ret_tr["511260.SH"].to_numpy(dtype=np.float64)
    b10_ex = ret_exec["511260.SH"].to_numpy(dtype=np.float64)
    b30_sig = ret_tr["511090.SH"].to_numpy(dtype=np.float64)
    b30_ex = ret_exec["511090.SH"].to_numpy(dtype=np.float64)
    b30_ok = elig_df["511090.SH"].to_numpy(dtype=bool)
    cash_ex = ret_exec["511880.SH"].to_numpy(dtype=np.float64)

    q_rate_sig = np.where(b30_ok, 0.5 * b10_sig + 0.5 * b30_sig, b10_sig)
    q_rate_ex = np.where(b30_ok, 0.5 * b10_ex + 0.5 * b30_ex, b10_ex)

    comm_codes = ["159985.SZ", "159980.SZ", "159981.SZ"]
    c_sig_mat = np.column_stack([ret_tr[c].to_numpy(dtype=np.float64) for c in comm_codes])
    c_ex_mat = np.column_stack([ret_exec[c].to_numpy(dtype=np.float64) for c in comm_codes])
    c_ok_mat = np.column_stack([elig_df[c].to_numpy(dtype=bool) for c in comm_codes])
    c_cnt = np.sum(c_ok_mat, axis=1)
    q_comm_sig = np.where(c_cnt > 0, np.sum(np.where(c_ok_mat, c_sig_mat, 0.0), axis=1) / np.maximum(c_cnt, 1), 0.0)
    q_comm_ex = np.where(c_cnt > 0, np.sum(np.where(c_ok_mat, c_ex_mat, 0.0), axis=1) / np.maximum(c_cnt, 1), cash_ex)
    comm_elig = c_cnt > 0

    sig_mat = np.column_stack([q_eq_sig, q_rate_sig, q_gold_sig, q_comm_sig, cash_ex])
    ex_mat = np.column_stack([q_eq_sig, q_rate_ex, q_gold_ex, q_comm_ex, cash_ex])

    nav_mat = np.cumprod(1.0 + sig_mat[:, :4], axis=0)
    ma60_mat = rolling_mean(nav_mat, 60, min_p=25)
    vol60_mat = rolling_std(sig_mat[:, :4], 60, min_p=20) * np.sqrt(242.0)

    w_sig = np.zeros((n_t, 5), dtype=np.float64)
    curr_w = np.array([0.20, 0.50, 0.15, 0.15, 0.0], dtype=np.float64)

    for t in range(n_t):
        if t == 0 or rebal[t]:
            vols = np.clip(np.where(np.isfinite(vol60_mat[t]) & (vol60_mat[t] > 0.0), vol60_mat[t], 0.12), 0.04, 0.35)
            inv_v = 1.0 / vols
            if not bool(comm_elig[t]):
                inv_v[3] = 0.0
            base_w = inv_v / np.maximum(np.sum(inv_v), 1e-12)
            w_t = np.zeros(5, dtype=np.float64)
            w_t[:4] = base_w

            # Trend defense on risky quadrants (Equities=0, Commodities=3) -> redirect to Rates or Cash
            rate_up = (not np.isfinite(ma60_mat[t, 1])) or (nav_mat[t, 1] >= ma60_mat[t, 1])
            safe_idx = 1 if rate_up else 4
            for q_idx in (0, 3):
                if np.isfinite(ma60_mat[t, q_idx]) and nav_mat[t, q_idx] < ma60_mat[t, q_idx]:
                    freed = 0.75 * w_t[q_idx]
                    w_t[q_idx] -= freed
                    w_t[safe_idx] += freed
            if np.isfinite(ma60_mat[t, 2]) and nav_mat[t, 2] < ma60_mat[t, 2]:
                freed = 0.50 * w_t[2]
                w_t[2] -= freed
                w_t[safe_idx] += freed
            curr_w = w_t
        w_sig[t] = curr_w

    w_exec = np.vstack([np.zeros((1, 5)), w_sig[:-1]])
    w_prev = np.vstack([np.zeros((1, 5)), w_exec[:-1]])
    traded_notional = np.sum(np.abs(w_exec - w_prev), axis=1)
    net_ret = np.sum(w_exec * ex_mat, axis=1) - traded_notional * (cost_bps / 1e4)
    to_slice = traded_notional[eval_mask] if eval_mask is not None else traded_notional
    ann_to = float(np.mean(to_slice) * 242.0) if len(to_slice) > 0 else 0.0
    return net_ret, ann_to


def _simulate_index_style_macro_rotation(
    dates: pd.DatetimeIndex,
    bench_rets: dict[str, np.ndarray],
    ret_tr: pd.DataFrame,
    ret_exec: pd.DataFrame,
    prem_df: pd.DataFrame,
    elig_df: pd.DataFrame,
    *,
    top_k: int = 3,
    hold_buf: int = 5,
    cost_bps: float = 5.0,
    eval_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Weekly cross-asset style & domestic macro momentum CTA across 4 equity indices + 6 macro ETFs."""
    n_t = len(dates)
    rebal = _friday_rebal_mask(dates)

    etf_pool = ["511260.SH", "511090.SH", "518880.SH", "159985.SZ", "159980.SZ", "159981.SZ"]
    idx_names = ["CSI300", "CSI500", "CSI1000", "ChiNext"]
    cash_code = "511880.SH"
    all_assets = idx_names + etf_pool + [cash_code]
    n_a = len(all_assets)
    idx_of = {nm: i for i, nm in enumerate(all_assets)}

    sig_r = np.zeros((n_t, n_a), dtype=np.float64)
    ex_r = np.zeros((n_t, n_a), dtype=np.float64)
    elig_m = np.ones((n_t, n_a), dtype=bool)
    prem_m = np.zeros((n_t, n_a), dtype=np.float64)

    for nm in idx_names:
        j = idx_of[nm]
        sig_r[:, j] = bench_rets[nm]
        ex_r[:, j] = bench_rets[nm]
    for code in etf_pool + [cash_code]:
        j = idx_of[code]
        sig_r[:, j] = ret_tr[code].to_numpy(dtype=np.float64)
        ex_r[:, j] = ret_exec[code].to_numpy(dtype=np.float64)
        elig_m[:, j] = elig_df[code].to_numpy(dtype=bool)
        prem_m[:, j] = np.abs(prem_df[code].to_numpy(dtype=np.float64))

    nav_m = np.cumprod(1.0 + sig_r, axis=0)
    ma60_m = rolling_mean(nav_m, 60, min_p=25)
    r20 = nav_m / np.where(ts_shift(nav_m, 20) > 0.0, ts_shift(nav_m, 20), np.nan) - 1.0
    r60 = nav_m / np.where(ts_shift(nav_m, 60) > 0.0, ts_shift(nav_m, 60), np.nan) - 1.0
    v20 = np.maximum(rolling_std(sig_r, 20, min_p=12) * np.sqrt(242.0), 0.04)
    v60 = np.maximum(rolling_std(sig_r, 60, min_p=25) * np.sqrt(242.0), 0.04)
    score_m = rolling_mean(0.50 * (r20 / v20) + 0.50 * (r60 / v60), 3, min_p=1)

    b10_j = idx_of["511260.SH"]
    cash_j = idx_of[cash_code]
    active_pool = list(range(n_a - 1))  # Exclude money market from momentum ranking

    w_sig = np.zeros((n_t, n_a), dtype=np.float64)
    curr_w = np.zeros(n_a, dtype=np.float64)
    curr_w[b10_j] = 1.0
    held_sats: list[int] = []

    for t in range(n_t):
        if t == 0 or rebal[t]:
            w_t = np.zeros(n_a, dtype=np.float64)
            b10_up = (not np.isfinite(ma60_m[t, b10_j])) or (nav_m[t, b10_j] >= ma60_m[t, b10_j])
            safe_j = b10_j if (bool(elig_m[t, b10_j]) and b10_up) else cash_j

            ranked: list[tuple[float, int, float, float]] = []
            for j in active_pool:
                if not bool(elig_m[t, j]):
                    continue
                nv = nav_m[t, j]
                mv = ma60_m[t, j]
                sc = score_m[t, j]
                if np.isfinite(nv) and np.isfinite(mv) and np.isfinite(sc) and nv > mv and sc > 0.0:
                    vol_j = float(v20[t, j]) if np.isfinite(v20[t, j]) else 0.15
                    ranked.append((float(sc), j, max(vol_j, 0.06), float(prem_m[t, j])))

            ranked.sort(key=lambda x: x[0], reverse=True)
            rank_pos = {j: r + 1 for r, (_sc, j, _v, _p) in enumerate(ranked)}
            info_map = {j: (sc, v, pr) for sc, j, v, pr in ranked}

            chosen: list[int] = []
            for j in held_sats:
                if j in rank_pos and rank_pos[j] <= hold_buf and info_map[j][2] <= 0.030:
                    chosen.append(j)
                    if len(chosen) >= top_k:
                        break
            for _sc, j, _v, pr in ranked:
                if len(chosen) >= top_k:
                    break
                if j not in chosen and pr <= 0.015:
                    chosen.append(j)
            held_sats = list(chosen)

            if not chosen:
                w_t[safe_j] = 1.0
            else:
                invs = np.array([1.0 / max(info_map[j][1], 0.08) for j in chosen], dtype=np.float64)
                invs /= np.sum(invs)
                fill_r = min(1.0, len(chosen) / float(top_k))
                for wr, j in zip(invs, chosen):
                    w_t[j] += fill_r * float(wr)
                if fill_r < 1.0:
                    w_t[safe_j] += 1.0 - fill_r
            curr_w = w_t
        w_sig[t] = curr_w

    w_exec = np.vstack([np.zeros((1, n_a)), w_sig[:-1]])
    w_prev = np.vstack([np.zeros((1, n_a)), w_exec[:-1]])
    traded_notional = np.sum(np.abs(w_exec - w_prev), axis=1)
    net_ret = np.sum(w_exec * ex_r, axis=1) - traded_notional * (cost_bps / 1e4)
    to_slice = traded_notional[eval_mask] if eval_mask is not None else traded_notional
    ann_to = float(np.mean(to_slice) * 242.0) if len(to_slice) > 0 else 0.0
    return net_ret, ann_to


def _simulate_equity_sleeve(
    panel_eval: MarketPanel,
    w_eval: np.ndarray,
    sh_ret_eval: np.ndarray,
    cfg: SmallCapMLConfig,
    *,
    name: str,
    slippage_bps: float,
    overlay_shield: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run realistic A-share equity simulation with optional causal macro ETF cash overlay."""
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
    res = simulate_exposures(panel_eval, w_eval, sim_cfg, name=name)
    eq_ret = res.portfolio["capital_return"].to_numpy(dtype=np.float64)
    eq_open_lev = res.portfolio["open_leverage"].to_numpy(dtype=np.float64)
    ann_to = float(res.portfolio["turnover"].mean() * float(cfg.trading_days_per_year))
    if overlay_shield:
        tot_ret = overlay_idle_cash_with_etf(
            eq_ret,
            eq_open_lev,
            sh_ret_eval,
            cfg.effective_shield_cost_bps,
            aligned_at_open=True,
        )
    else:
        tot_ret = eq_ret.copy()
    return tot_ret, eq_ret, eq_open_lev, ann_to


def _simulate_blended_portfolio(
    r_a: np.ndarray,
    r_b: np.ndarray,
    *,
    mode: str = "ew50",
    cost_bps: float = 5.0,
    vol_window: int = 60,
) -> np.ndarray:
    """Causally blend two daily return streams using 50/50 or rolling 60d inverse-vol parity."""
    n = len(r_a)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if mode == "ew50":
        w_a = np.full(n, 0.50, dtype=np.float64)
    else:
        va = pd.Series(r_a).rolling(vol_window, min_periods=20).std().shift(1).to_numpy(dtype=np.float64)
        vb = pd.Series(r_b).rolling(vol_window, min_periods=20).std().shift(1).to_numpy(dtype=np.float64)
        va = np.clip(np.where(np.isfinite(va) & (va > 1e-6), va, 0.012), 0.002, 0.040)
        vb = np.clip(np.where(np.isfinite(vb) & (vb > 1e-6), vb, 0.012), 0.002, 0.040)
        raw_wa = (1.0 / va) / (1.0 / va + 1.0 / vb)
        raw_wa = np.clip(raw_wa, 0.20, 0.80)
        # Rebalance weekly (every 5 days) to avoid noisy daily churn
        w_a = np.empty(n, dtype=np.float64)
        cur = 0.50
        for t in range(n):
            if t % 5 == 0:
                cur = float(raw_wa[t])
            w_a[t] = cur
    w_b = 1.0 - w_a
    dw = np.abs(np.diff(np.concatenate([[w_a[0]], w_a])))
    return w_a * r_a + w_b * r_b - 2.0 * dw * (cost_bps / 1e4)


def _simulate_multi_sleeve_vol_parity(
    ret_map: dict[str, np.ndarray],
    sleeves: list[str],
    *,
    fixed_weights: list[float] | None = None,
    cost_bps: float = 5.0,
    vol_window: int = 60,
) -> np.ndarray | None:
    """Causally combine 3+ sleeves via fixed weights or weekly 60d inverse-volatility parity."""
    present = [s for s in sleeves if s in ret_map]
    if len(present) < 2:
        return None
    mat = np.column_stack([ret_map[s] for s in present])
    n_t, n_k = mat.shape
    w_mat = np.zeros((n_t, n_k), dtype=np.float64)

    if fixed_weights is not None and len(fixed_weights) == len(sleeves):
        fw = np.array([w for s, w in zip(sleeves, fixed_weights) if s in ret_map], dtype=np.float64)
        fw /= np.sum(fw)
        w_mat[:] = fw[None, :]
    else:
        vols = np.column_stack(
            [
                pd.Series(mat[:, j]).rolling(vol_window, min_periods=20).std().shift(1).to_numpy(dtype=np.float64)
                for j in range(n_k)
            ]
        )
        vols = np.clip(np.where(np.isfinite(vols) & (vols > 1e-6), vols, 0.012), 0.002, 0.040)
        cur = np.full(n_k, 1.0 / float(n_k), dtype=np.float64)
        for t in range(n_t):
            if t % 5 == 0:
                inv_v = 1.0 / vols[t]
                cur = np.clip(inv_v / np.sum(inv_v), 0.10, 0.60)
                cur /= np.sum(cur)
            w_mat[t] = cur

    prev_w = np.vstack([w_mat[:1], w_mat[:-1]])
    to = np.sum(np.abs(w_mat - prev_w), axis=1)
    return np.sum(w_mat * mat, axis=1) - to * (cost_bps / 1e4)


def _safe_corr(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float | None:
    x = a[mask] if mask is not None else a
    y = b[mask] if mask is not None else b
    ok = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(ok)) < 15:
        return None
    xv = x[ok] - np.mean(x[ok])
    yv = y[ok] - np.mean(y[ok])
    den = float(np.sqrt(np.sum(xv * xv) * np.sum(yv * yv)))
    if den <= 1e-12:
        return None
    return round(float(np.sum(xv * yv) / den), 3)


def _subset_ann_return_pct(r: np.ndarray, mask: np.ndarray, ann_days: int = 242) -> float | None:
    sub = r[mask & np.isfinite(r)]
    if len(sub) < 5:
        return None
    nav = float(np.prod(1.0 + sub))
    if nav <= 0.0:
        return -100.0
    cagr = nav ** (float(ann_days) / float(len(sub))) - 1.0
    return round(float(cagr * 100.0), 2)


def _summarize_return_series(
    rets: np.ndarray,
    eval_dates: pd.DatetimeIndex,
    is_slice: np.ndarray,
    oos_slice: np.ndarray,
    recent_1y_slice: np.ndarray,
    *,
    name: str,
    family: str,
    ann_turnover: float,
    slip20_oos_sharpe: float | None = None,
    ann_days: int = 242,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Compute standardized standalone performance row and yearly return dict."""
    s = pd.Series(rets, index=eval_dates)
    m_full = compute_perf_summary(s, ann_days)
    m_is = compute_perf_summary(s.iloc[is_slice], ann_days) if np.any(is_slice) else {}
    m_oos = compute_perf_summary(s.iloc[oos_slice], ann_days) if np.any(oos_slice) else {}
    m_1y = compute_perf_summary(s.iloc[recent_1y_slice], ann_days)
    yr = {str(k): float(v) for k, v in compute_yearly_returns(s).items()}
    row = {
        "strategy": name,
        "family": family,
        "full_cagr_pct": m_full.get("CAGR%"),
        "full_sharpe": m_full.get("Sharpe"),
        "full_mdd_pct": m_full.get("MDD%"),
        "full_calmar": m_full.get("Calmar"),
        "is_sharpe": m_is.get("Sharpe"),
        "oos_cagr_pct": m_oos.get("CAGR%"),
        "oos_sharpe": m_oos.get("Sharpe"),
        "oos_mdd_pct": m_oos.get("MDD%"),
        "oos_calmar": m_oos.get("Calmar"),
        "rec1y_ret_pct": m_1y.get("Total%"),
        "rec1y_sharpe": m_1y.get("Sharpe"),
        "ann_turnover": round(float(ann_turnover), 2),
        "slip20_oos_sharpe": slip20_oos_sharpe,
    }
    return row, yr


def run_alternative_strategies_lab(
    cfg: SmallCapMLConfig,
    *,
    strategy_names: list[str] | None = None,
    champion_score: np.ndarray | None = None,
    champion_returns: np.ndarray | None = None,
    champion_active_eq: np.ndarray | None = None,
    champion_ann_turnover: float | None = None,
    champion_slip20_oos_sharpe: float | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the 7-family (14-strategy) orthogonal strategy exploration lab & complementarity audit."""
    from myquant.equities.features import build_packed_smallcap_features
    from myquant.equities.research import confirm_consecutive_true, run_walkforward_ridge

    t0 = time.time()
    if strategy_names:
        unknown = [s for s in strategy_names if s not in ALTERNATIVE_STRATEGY_MAP]
        if unknown:
            raise ValueError(f"Unknown strategy name(s): {unknown}. Available: {sorted(ALTERNATIVE_STRATEGY_MAP)}")
        selected = list(dict.fromkeys(strategy_names))
    else:
        selected = [m.name for m in ALTERNATIVE_STRATEGY_CATALOG]
    sel_set = set(selected)

    for p in (cfg.panel_path, cfg.hetero_path, cfg.hetero_extra_path):
        if not p.exists():
            raise FileNotFoundError(f"Required equity research file not found: {p}")

    with np.load(cfg.panel_path, allow_pickle=False) as zp:
        panel_data = {k: zp[k] for k in zp.files if k in ALT_PANEL_KEYS}

    all_dates = pd.DatetimeIndex(pd.to_datetime(panel_data["dates_ns"], unit="ns", utc=True), name="datetime")
    n_t, n_s = panel_data["close"].shape
    sw_l1 = panel_data["sw_l1"]
    uniq_ind, ind_codes = np.unique(np.where(sw_l1 == "", "_OTHER", sw_l1), return_inverse=True)
    n_ind = len(uniq_ind)

    start_ts = pd.Timestamp(ensure_utc(cfg.eval_start))
    eval_mask = np.asarray(all_dates >= start_ts, dtype=bool)
    if cfg.eval_end is not None:
        eval_mask = eval_mask & np.asarray(all_dates <= pd.Timestamp(ensure_utc(cfg.eval_end)), dtype=bool)
    if not np.any(eval_mask):
        raise ValueError(f"No trading dates match eval window [{cfg.eval_start}, {cfg.eval_end}]")

    eval_dates = all_dates[eval_mask]
    is_cutoff = pd.Timestamp(ensure_utc(cfg.is_end))
    is_slice = np.asarray(eval_dates <= is_cutoff, dtype=bool)
    oos_slice = np.asarray(eval_dates > is_cutoff, dtype=bool)
    recent_1y_slice = np.zeros(len(eval_dates), dtype=bool)
    recent_1y_slice[-min(242, len(eval_dates)) :] = True
    is_april_all = np.asarray(all_dates.month == 4, dtype=bool)
    is_april_eval = is_april_all[eval_mask]

    with np.load(cfg.hetero_path, allow_pickle=True) as zh1, np.load(
        cfg.hetero_extra_path, allow_pickle=True
    ) as zh2:
        univ: CausalUniverseMasks = build_causal_liquid_universe(panel_data, zh1, zh2, all_dates, cfg)

        # Build small-cap production champion benchmark if not supplied by caller
        sc_champ_score = champion_score
        if sc_champ_score is None and (champion_returns is None or "smallcap_alpha_csi1000_hedged" in sel_set):
            if verbose:
                print("[AltLab] Training production small-cap ML champion benchmark...", flush=True)
            X_sc = build_packed_smallcap_features(
                panel_data,
                zh1,
                zh2,
                univ.base_liquid,
                univ.smallcap_pool,
                univ.pv_mv,
                feature_set=cfg.feature_set,
            )
            open_p_tmp = panel_data["open"].astype(np.float64)
            ret_tmp = panel_data["returns"].astype(np.float64)
            traded_tmp = panel_data["traded"].astype(bool)
            raw_t = {h: build_open_to_open_target(open_p_tmp, traded_tmp, univ.limit_up_open, h) for h in cfg.horizons}
            bind_t = {
                h: build_beta_ind_residual_target(raw_t[h], ret_tmp, traded_tmp, univ.smallcap_pool, ind_codes, n_ind)
                for h in cfg.horizons
            }
            del raw_t, open_p_tmp, ret_tmp, traded_tmp
            # Use exact production seed count (2) unless synthetic short test
            champ_cfg = replace(cfg, n_seeds=2 if n_t >= 400 else cfg.n_seeds)
            ens = train_smallcap_ml_ensemble(
                X_sc,
                univ.smallcap_pool,
                bind_t,
                univ.vol_20,
                all_dates,
                champ_cfg,
                predict_start_idx=0,
                verbose=False,
            )
            sc_champ_score = ens["probit_ensemble"]
            del X_sc, bind_t, ens
            gc.collect()
            if verbose:
                print(f"[AltLab] Champion benchmark score ready ({time.time() - t0:.1f}s)", flush=True)

        # Load needed hetero arrays once while archives are open (stored as float32 to control RAM)
        h_needed = (
            "pit_roe_ann",
            "pit_roe_chg_yoy",
            "pit_np_yoy",
            "pit_rev_yoy",
            "pit_np_qoq",
            "pit_rev_qoq",
            "pit_np_accel",
            "pit_gm_chg_yoy",
            "pit_cfo_to_bv",
            "pit_accrual_qual",
            "pit_fresh_earn_drift",
            "yjyg_surp_vs_prev",
            "yjyg_fresh_surprise",
            "gdhs_neg_chg_2p",
            "gdhs_fresh_drop",
            "gdhs_stealth_accum",
            "lhb_inst_net_20d",
            "lhb_inst_net_60d",
            "lhb_inst_cnt_diff_20d",
            "lhb_neg_hotmoney_20d",
        )
        he_needed = (
            "pit_rev_accel",
            "pit_npm_chg_yoy",
            "pit_cash_conv",
            "pit_prof_streak",
            "gdhs_chip_accel",
            "yjyg_turnaround",
        )
        hetero_mem = {k: zh1[k].astype(np.float32) for k in h_needed if k in zh1.files}
        extra_mem = {k: zh2[k].astype(np.float32) for k in he_needed if k in zh2.files}

        # Build mid-large packed feature matrix while archives are open (if needed)
        need_ml_midlarge = bool(
            {"midlarge_long_horizon_ridge", "midlarge_long_horizon_lgbm", "midlarge_alpha_csi500_hedged"} & sel_set
        )
        midlarge_pool = univ.base_liquid & (univ.mv_rank >= 0.50)
        X_midlarge: PackedFeatureMatrix | None = None
        if need_ml_midlarge:
            if verbose:
                print("[AltLab] Building 36-feature mid-large cap packed matrix...", flush=True)
            X_midlarge = _build_midlarge_packed_features(
                panel_data,
                hetero_mem,
                extra_mem,
                univ.base_liquid,
                midlarge_pool,
                univ.pv_mv,
                ind_codes,
                n_ind,
            )

    # Core price/volume arrays and clean non-overlapping universes
    open_p = panel_data["open"].astype(np.float64)
    high_p = panel_data["high"].astype(np.float64)
    close_p = panel_data["close"].astype(np.float64)
    ret = panel_data["returns"].astype(np.float64)
    traded = panel_data["traded"].astype(bool)
    amt = panel_data["amount"].astype(np.float64)
    turn = panel_data["turnover_rate"].astype(np.float64)
    board = panel_data["board"]

    ret_a = np.where(traded & np.isfinite(ret), ret, np.nan)
    amt_a = np.where(traded & np.isfinite(amt) & (amt > 0.0), amt, np.nan)
    turn_a = np.where(traded & np.isfinite(turn) & (turn > 0.0), turn, np.nan)

    clean_entry = univ.base_liquid & (~univ.limit_up) & (~univ.yjyg_landmine)
    largecap_pool = univ.base_liquid & (univ.mv_rank >= 0.65)
    largecap_tradable = largecap_pool & clean_entry
    midlarge_tradable = midlarge_pool & clean_entry
    allcap_mid_tradable = clean_entry & (univ.mv_rank >= 0.30) & (univ.amt_20 >= 30_000_000.0)
    allcap_liq_tradable = clean_entry & (univ.amt_20 >= 30_000_000.0)

    # Precompute shared panel_eval, macro ETF panel, shield returns, and benchmark returns
    panel_eval = cache_to_market_panel(
        panel_data,
        idx_slice=eval_mask,
        causal_limits=(univ.limit_up, univ.limit_down, univ.limit_up_open, univ.limit_down_open),
    )
    sh_ret_all, _, _ = build_macro_shield(all_dates, cfg)
    sh_ret_eval = sh_ret_all[eval_mask]
    ret_tr_etf, ret_oo_etf, _nav_etf, prem_etf, elig_etf = load_macro_etf_panel(
        all_dates, etf_dir=cfg.macro_etf_dir
    )
    ret_exec_etf = ret_oo_etf if cfg.shield_exec == "market_open" else ret_tr_etf
    bench_rets = _extract_benchmark_returns(panel_data, ret_a, univ.base_liquid, univ.mv_rank, board)

    # Shared technical indicators
    ma20 = rolling_mean(close_p, 20, min_p=10)
    ma60 = rolling_mean(close_p, 60, min_p=25)
    c_5 = ts_shift(close_p, 5)
    c_20 = ts_shift(close_p, 20)
    c_60 = ts_shift(close_p, 60)
    ret_5d = close_p / np.where(c_5 > 0.0, c_5, np.nan) - 1.0
    ret_20d = close_p / np.where(c_20 > 0.0, c_20, np.nan) - 1.0
    ret_60d = close_p / np.where(c_60 > 0.0, c_60, np.nan) - 1.0
    vol_60 = rolling_std(ret_a, 60, min_p=25)
    dn_sq = np.where(np.isfinite(ret_a), np.minimum(ret_a, 0.0) ** 2, np.nan)
    downside_vol_20 = np.sqrt(np.maximum(rolling_mean(dn_sq, 20, min_p=10), 0.0))
    log_turn_20 = np.log(np.where(rolling_mean(turn_a, 20, min_p=10) > 0.0, rolling_mean(turn_a, 20, min_p=10), np.nan))
    hi_120 = rolling_max(np.where(traded & (high_p > 0.0), high_p, np.nan), 120, min_p=40)
    dist_hi_120 = close_p / np.where(hi_120 > 0.0, hi_120, np.nan)
    del c_5, c_20, c_60, dn_sq, hi_120

    val_map = compute_core_valuation_factors(panel_data)
    peg = _opt_arr(panel_data, "val_peg", (n_t, n_s))
    inv_peg = np.where(np.isfinite(peg) & (peg > 0.05) & (peg < 20.0), 1.0 / np.where(peg > 0.05, peg, 1.0), np.nan)
    del peg

    # Evaluate production Small-Cap ML Champion if not supplied
    if champion_returns is None:
        assert sc_champ_score is not None
        sc_sm = rolling_mean(sc_champ_score, cfg.score_smooth_days, min_p=1) if cfg.score_smooth_days > 1 else sc_champ_score
        w_champ_raw = build_buffered_topk_weights(
            sc_sm,
            univ.tradable_universe,
            sw_l1,
            top_k=cfg.top_k,
            sell_buffer_k=cfg.sell_buffer_k,
            max_ind_weight=cfg.max_ind_weight,
            min_hold_days=cfg.min_hold_days,
            check_every=cfg.check_every,
        )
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
        bear_fe, frozen_raw = compute_liquidity_regime_signals(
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
        w_champ = apply_regime_state_machine(
            w_champ_raw,
            in_bear,
            april_mask=is_april_all,
            april_scale=cfg.april_scale,
            bear_fast_exit=bear_fe,
            frozen_liquidity=frozen_raw,
            frozen_scale=cfg.liquidity_frozen_scale,
        )
        champ_ret, _, _, champ_to = _simulate_equity_sleeve(
            panel_eval, w_champ[eval_mask], sh_ret_eval, cfg, name="smallcap_ml_champion", slippage_bps=cfg.slippage_bps
        )
        champ_ret_20, _, _, _ = _simulate_equity_sleeve(
            panel_eval, w_champ[eval_mask], sh_ret_eval, cfg, name="smallcap_ml_champion_20", slippage_bps=20.0
        )
        m20_c = compute_perf_summary(pd.Series(champ_ret_20, index=eval_dates).iloc[oos_slice], cfg.trading_days_per_year) if np.any(oos_slice) else {}
        champ_slip20_sh = m20_c.get("Sharpe")
        champ_active_eval = np.sum(w_champ[eval_mask], axis=1) > 0.05
    else:
        champ_ret = np.asarray(champion_returns, dtype=np.float64)
        champ_active_eval = (
            np.asarray(champion_active_eq, dtype=bool)
            if champion_active_eq is not None
            else np.ones(len(eval_dates), dtype=bool)
        )
        champ_to = float(champion_ann_turnover or 0.0)
        champ_slip20_sh = champion_slip20_oos_sharpe
        w_champ_raw = None

    # Mild trend scales for large/mid-cap strategies (NO April blackout, NO frozen-liquidity exit)
    lc_trend_scale = _compute_mild_trend_scale(ret_a, largecap_pool, fast_ma=60, slow_ma=120, bear_scale=0.50)
    ml_trend_scale = _compute_mild_trend_scale(ret_a, midlarge_pool, fast_ma=60, slow_ma=120, bear_scale=0.50)

    strategy_returns: dict[str, np.ndarray] = {"smallcap_ml_champion": champ_ret}
    standalone_rows: list[dict[str, Any]] = []
    yearly_rows: list[dict[str, Any]] = []

    champ_row, champ_yr = _summarize_return_series(
        champ_ret,
        eval_dates,
        is_slice,
        oos_slice,
        recent_1y_slice,
        name="smallcap_ml_champion",
        family="0_champion_baseline",
        ann_turnover=champ_to,
        slip20_oos_sharpe=champ_slip20_sh,
        ann_days=cfg.trading_days_per_year,
    )
    standalone_rows.append(champ_row)
    yearly_rows.append({"strategy": "smallcap_ml_champion", **champ_yr})

    def _record_equity_candidate(
        name: str,
        w_all: np.ndarray,
        *,
        overlay_shield: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tot_r, eq_r, eq_lev, ann_to = _simulate_equity_sleeve(
            panel_eval,
            w_all[eval_mask],
            sh_ret_eval,
            cfg,
            name=name,
            slippage_bps=cfg.slippage_bps,
            overlay_shield=overlay_shield,
        )
        tot_r20, _, _, _ = _simulate_equity_sleeve(
            panel_eval,
            w_all[eval_mask],
            sh_ret_eval,
            cfg,
            name=f"{name}__20bps",
            slippage_bps=20.0,
            overlay_shield=overlay_shield,
        )
        m20 = (
            compute_perf_summary(pd.Series(tot_r20, index=eval_dates).iloc[oos_slice], cfg.trading_days_per_year)
            if np.any(oos_slice)
            else {}
        )
        row, yr = _summarize_return_series(
            tot_r,
            eval_dates,
            is_slice,
            oos_slice,
            recent_1y_slice,
            name=name,
            family=ALTERNATIVE_STRATEGY_MAP[name].family,
            ann_turnover=ann_to,
            slip20_oos_sharpe=m20.get("Sharpe"),
            ann_days=cfg.trading_days_per_year,
        )
        standalone_rows.append(row)
        yearly_rows.append({"strategy": name, **yr})
        strategy_returns[name] = tot_r
        if verbose:
            print(
                f"  [AltLab] {name:<36s} | Full Sh={row['full_sharpe']} | "
                f"OOS Sh={row['oos_sharpe']} | OOS MDD={row['oos_mdd_pct']}% | TO={row['ann_turnover']}x",
                flush=True,
            )
        return tot_r, eq_r, eq_lev

    # --- Family 1: Large-Mid Cap Defensive Value & GARP ---
    if "largecap_quality_lowvol_value" in sel_set:
        sc_lc_val = _weighted_rank_blend(
            [
                (val_map["val_ep_ttm"], 0.15, False),
                (val_map["val_cfp"], 0.10, True),
                (val_map["val_bp"], 0.10, False),
                (_opt_arr(hetero_mem, "pit_roe_ann", (n_t, n_s)), 0.12, True),
                (_opt_arr(extra_mem, "pit_cash_conv", (n_t, n_s)), 0.10, True),
                (_opt_arr(hetero_mem, "pit_cfo_to_bv", (n_t, n_s)), 0.08, True),
                (_opt_arr(extra_mem, "pit_prof_streak", (n_t, n_s)), 0.05, True),
                (-univ.vol_20, 0.10, False),
                (-downside_vol_20, 0.10, False),
                (-log_turn_20, 0.10, True),
            ],
            largecap_pool,
        )
        w_lc_val = build_buffered_topk_weights(
            sc_lc_val,
            largecap_tradable,
            sw_l1,
            top_k=25,
            sell_buffer_k=80,
            max_ind_weight=0.25,
            min_hold_days=20,
            check_every=10,
        )
        w_lc_val = _apply_inv_vol_weights(w_lc_val, univ.vol_20, ann_days=cfg.trading_days_per_year)
        w_lc_val = w_lc_val * lc_trend_scale[:, None]
        _record_equity_candidate("largecap_quality_lowvol_value", w_lc_val)
        del sc_lc_val, w_lc_val

    if "largecap_garp_quality_growth" in sel_set:
        risk_adj_m60 = ret_60d / np.maximum(vol_60, 0.008)
        sc_garp = _weighted_rank_blend(
            [
                (_opt_arr(hetero_mem, "pit_roe_ann", (n_t, n_s)), 0.15, True),
                (_opt_arr(hetero_mem, "pit_roe_chg_yoy", (n_t, n_s)), 0.12, True),
                (inv_peg, 0.13, True),
                (_opt_arr(hetero_mem, "pit_np_yoy", (n_t, n_s)), 0.10, True),
                (_opt_arr(hetero_mem, "pit_rev_yoy", (n_t, n_s)), 0.10, True),
                (_opt_arr(hetero_mem, "pit_gm_chg_yoy", (n_t, n_s)), 0.10, True),
                (_opt_arr(extra_mem, "pit_cash_conv", (n_t, n_s)), 0.10, True),
                (risk_adj_m60, 0.12, False),
                (-downside_vol_20, 0.08, False),
            ],
            midlarge_pool,
        )
        w_garp = build_buffered_topk_weights(
            sc_garp,
            midlarge_tradable,
            sw_l1,
            top_k=25,
            sell_buffer_k=90,
            max_ind_weight=0.25,
            min_hold_days=20,
            check_every=10,
        )
        w_garp = w_garp * ml_trend_scale[:, None]
        _record_equity_candidate("largecap_garp_quality_growth", w_garp)
        del risk_adj_m60, sc_garp, w_garp

    # --- Family 2: Event-Driven PEAD & Earnings Inflection ---
    if "allcap_earnings_pead_drift" in sel_set:
        fresh_earn = _opt_arr(hetero_mem, "pit_fresh_earn_drift", (n_t, n_s))
        fresh_yjyg = _opt_arr(hetero_mem, "yjyg_fresh_surprise", (n_t, n_s))
        turnaround = _opt_arr(extra_mem, "yjyg_turnaround", (n_t, n_s))
        np_yoy = _opt_arr(hetero_mem, "pit_np_yoy", (n_t, n_s))
        not_parabolic = (~np.isfinite(ret_5d)) | (ret_5d < 0.22)
        # pit_fresh_earn_drift & yjyg_fresh_surprise are tanh(yoy/100)*exp(-age/20); >0.25 isolates genuine fresh beats
        event_gate = (
            (
                (np.isfinite(fresh_earn) & (fresh_earn > 0.25))
                | (np.isfinite(fresh_yjyg) & (fresh_yjyg > 0.25))
                | (np.isfinite(turnaround) & (turnaround > 0.5) & np.isfinite(np_yoy) & (np_yoy > 20.0))
            )
            & not_parabolic
        )
        sc_pead = _weighted_rank_blend(
            [
                (fresh_earn, 0.25, True),
                (fresh_yjyg, 0.20, True),
                (_opt_arr(hetero_mem, "pit_np_accel", (n_t, n_s)), 0.20, True),
                (_opt_arr(extra_mem, "pit_rev_accel", (n_t, n_s)), 0.15, True),
                (_opt_arr(hetero_mem, "pit_roe_chg_yoy", (n_t, n_s)), 0.10, True),
                (ret_20d, 0.10, True),
            ],
            allcap_mid_tradable,
        )
        w_pead = _build_event_slot_weights(
            sc_pead,
            event_gate,
            allcap_mid_tradable,
            univ.base_liquid,
            univ.yjyg_landmine,
            close_p,
            sw_l1,
            max_slots=20,
            hold_days=25,
            max_ind_weight=0.25,
            stop_loss=-0.10,
        )
        _record_equity_candidate("allcap_earnings_pead_drift", w_pead)
        del fresh_earn, fresh_yjyg, turnaround, np_yoy, event_gate, sc_pead, w_pead

    if "midlarge_earnings_turnaround_accel" in sel_set:
        sc_turn = _weighted_rank_blend(
            [
                (_opt_arr(hetero_mem, "pit_np_accel", (n_t, n_s)), 0.20, True),
                (_opt_arr(extra_mem, "pit_rev_accel", (n_t, n_s)), 0.15, True),
                (_opt_arr(hetero_mem, "pit_roe_chg_yoy", (n_t, n_s)), 0.20, True),
                (_opt_arr(hetero_mem, "pit_gm_chg_yoy", (n_t, n_s)), 0.15, True),
                (_opt_arr(extra_mem, "pit_npm_chg_yoy", (n_t, n_s)), 0.15, True),
                (_opt_arr(hetero_mem, "yjyg_surp_vs_prev", (n_t, n_s)), 0.15, True),
            ],
            midlarge_pool,
        )
        w_turn = build_buffered_topk_weights(
            sc_turn,
            midlarge_tradable,
            sw_l1,
            top_k=20,
            sell_buffer_k=80,
            max_ind_weight=0.25,
            min_hold_days=20,
            check_every=10,
        )
        w_turn = w_turn * ml_trend_scale[:, None]
        _record_equity_candidate("midlarge_earnings_turnaround_accel", w_turn)
        del sc_turn, w_turn

    # --- Family 3: Shenwan L1 Industry Rotation + Leaders ---
    if "sw_industry_momentum_leaders" in sel_set:
        leader_mom = _weighted_rank_blend(
            [
                (univ.pv_mv, 0.35, False),
                (ret_60d / np.maximum(univ.vol_20, 0.008), 0.35, False),
                (_opt_arr(hetero_mem, "pit_roe_ann", (n_t, n_s)), 0.30, True),
            ],
            univ.base_liquid,
        )
        w_ind_mom = _build_sw_industry_rotation_weights(
            ret_a,
            amt_a,
            univ.pv_mv,
            univ.base_liquid,
            allcap_liq_tradable,
            sw_l1,
            leader_mom,
            fundamental_breadth=None,
            top_n_ind=4,
            leaders_per_ind=5,
            rebal_every=5,
            min_hold_days=10,
        )
        _record_equity_candidate("sw_industry_momentum_leaders", w_ind_mom)
        del leader_mom, w_ind_mom

    if "sw_industry_fundamental_trend" in sel_set:
        fund_breadth = _weighted_rank_blend(
            [
                (_opt_arr(hetero_mem, "pit_np_accel", (n_t, n_s)), 0.35, True),
                (_opt_arr(hetero_mem, "pit_roe_chg_yoy", (n_t, n_s)), 0.35, True),
                (_opt_arr(hetero_mem, "pit_gm_chg_yoy", (n_t, n_s)), 0.30, True),
            ],
            univ.base_liquid,
        )
        leader_fund = _weighted_rank_blend(
            [
                (univ.pv_mv, 0.30, False),
                (_opt_arr(hetero_mem, "pit_roe_chg_yoy", (n_t, n_s)), 0.35, True),
                (close_p / np.where(ma60 > 0.0, ma60, np.nan), 0.35, False),
            ],
            univ.base_liquid,
        )
        w_ind_fund = _build_sw_industry_rotation_weights(
            ret_a,
            amt_a,
            univ.pv_mv,
            univ.base_liquid,
            allcap_liq_tradable,
            sw_l1,
            leader_fund,
            fundamental_breadth=fund_breadth,
            top_n_ind=4,
            leaders_per_ind=5,
            rebal_every=5,
            min_hold_days=10,
        )
        _record_equity_candidate("sw_industry_fundamental_trend", w_ind_fund)
        del fund_breadth, leader_fund, w_ind_fund

    # --- Family 4: Chip Concentration + Institutional Smart Money + Breakout ---
    uptrend_ok = np.isfinite(ma20) & np.isfinite(ma60) & (close_p > ma60) & (ma20 > ma60)

    if "high_breakout_chip_concentration" in sel_set:
        sc_brk = _weighted_rank_blend(
            [
                (dist_hi_120, 0.30, False),
                (ret_60d / np.maximum(univ.vol_20, 0.008), 0.20, False),
                (_opt_arr(hetero_mem, "gdhs_neg_chg_2p", (n_t, n_s)), 0.20, True),
                (_opt_arr(hetero_mem, "gdhs_stealth_accum", (n_t, n_s)), 0.15, True),
                (_opt_arr(extra_mem, "gdhs_chip_accel", (n_t, n_s)), 0.15, True),
            ],
            allcap_mid_tradable,
        )
        entry_brk = allcap_mid_tradable & uptrend_ok
        hold_brk = univ.base_liquid & (~univ.yjyg_landmine) & (close_p > 0.96 * ma60)
        w_brk = _build_fixed_slot_trend_weights(
            sc_brk,
            entry_brk,
            hold_brk,
            sw_l1,
            max_slots=20,
            sell_buffer_k=80,
            min_hold_days=15,
            max_ind_weight=0.25,
            check_every=5,
        )
        _record_equity_candidate("high_breakout_chip_concentration", w_brk)
        del sc_brk, entry_brk, hold_brk, w_brk

    if "inst_smart_money_momentum" in sel_set:
        lhb20 = _opt_arr(hetero_mem, "lhb_inst_net_20d", (n_t, n_s))
        lhb60 = _opt_arr(hetero_mem, "lhb_inst_net_60d", (n_t, n_s))
        lhb_cnt = _opt_arr(hetero_mem, "lhb_inst_cnt_diff_20d", (n_t, n_s))
        gdhs_drop = _opt_arr(hetero_mem, "gdhs_fresh_drop", (n_t, n_s))
        # LHB net buy is scaled in 1e7 RMB (>1.0 = >10M RMB); gdhs_fresh_drop is pct-pts decayed by exp(-age/15)
        smart_gate = (
            (np.isfinite(lhb60) & (lhb60 > 1.0))
            | (np.isfinite(lhb20) & (lhb20 > 1.0))
            | (np.isfinite(gdhs_drop) & (gdhs_drop > 1.5))
        )
        sc_smart = _weighted_rank_blend(
            [
                (lhb60, 0.25, True),
                (lhb20, 0.15, True),
                (lhb_cnt, 0.10, True),
                (_opt_arr(hetero_mem, "lhb_neg_hotmoney_20d", (n_t, n_s)), 0.10, True),
                (_opt_arr(hetero_mem, "gdhs_neg_chg_2p", (n_t, n_s)), 0.15, True),
                (_opt_arr(hetero_mem, "pit_np_accel", (n_t, n_s)), 0.10, True),
                (close_p / np.where(ma60 > 0.0, ma60, np.nan), 0.15, False),
            ],
            allcap_liq_tradable,
        )
        entry_smart = allcap_liq_tradable & smart_gate & np.isfinite(ma60) & (close_p > ma60)
        hold_smart = univ.base_liquid & (~univ.yjyg_landmine) & (close_p > 0.96 * ma60)
        w_smart = _build_fixed_slot_trend_weights(
            sc_smart,
            entry_smart,
            hold_smart,
            sw_l1,
            max_slots=20,
            sell_buffer_k=80,
            min_hold_days=15,
            max_ind_weight=0.25,
            check_every=5,
        )
        _record_equity_candidate("inst_smart_money_momentum", w_smart)
        del lhb20, lhb60, lhb_cnt, gdhs_drop, smart_gate, sc_smart, entry_smart, hold_smart, w_smart

    del uptrend_ok, hetero_mem, extra_mem, val_map, inv_peg
    gc.collect()

    # --- Family 5: Mid-Large Cap Long-Horizon Independent ML (20 / 40 / 60d) ---
    ml_ridge_score: np.ndarray | None = None
    ml_lgbm_score: np.ndarray | None = None
    if X_midlarge is not None:
        ml_horizons = (20, 40, 60) if n_t >= 350 else (10, 20)
        ml_h_weights = (0.30, 0.40, 0.30) if len(ml_horizons) == 3 else (0.50, 0.50)
        min_tr_end = 160 if n_t >= 350 else max(45, n_t // 4)
        min_d_obs = 60 if n_s >= 300 else 15
        min_grps = 10 if n_t >= 350 else 4
        tr_win = 480 if n_t >= 600 else min(240, max(120, n_t // 2))

        ml_tgts = {
            h: build_beta_ind_residual_target(
                build_open_to_open_target(open_p, traded, univ.limit_up_open, h),
                ret,
                traded,
                midlarge_pool,
                ind_codes,
                n_ind,
                min_pool_obs=min_d_obs,
            )
            for h in ml_horizons
        }

        if "midlarge_long_horizon_ridge" in sel_set or "midlarge_alpha_csi500_hedged" in sel_set:
            if verbose:
                print("[AltLab] Training midlarge_long_horizon_ridge (quarterly refit)...", flush=True)
            ml_ridge_score = run_walkforward_ridge(
                X_midlarge,
                midlarge_pool,
                midlarge_pool,
                ml_tgts,
                univ.vol_20,
                all_dates,
                horizons=ml_horizons,
                horizon_weights=ml_h_weights,
                refit_months=3,
                train_window=tr_win,
                half_life=240.0,
                alpha=8000.0,
                min_train_end=min_tr_end,
                min_daily_obs=min_d_obs,
                min_groups=min_grps,
            )
            if "midlarge_long_horizon_ridge" in sel_set:
                w_ml_r = build_buffered_topk_weights(
                    rolling_mean(ml_ridge_score, 3, min_p=1),
                    midlarge_tradable,
                    sw_l1,
                    top_k=25,
                    sell_buffer_k=90,
                    max_ind_weight=0.25,
                    min_hold_days=20,
                    check_every=5,
                )
                w_ml_r = w_ml_r * ml_trend_scale[:, None]
                _record_equity_candidate("midlarge_long_horizon_ridge", w_ml_r)
                del w_ml_r

        if "midlarge_long_horizon_lgbm" in sel_set:
            if verbose:
                print("[AltLab] Training midlarge_long_horizon_lgbm (quarterly refit)...", flush=True)
            p_ml = run_walkforward_gbdt(
                X_midlarge,
                midlarge_pool,
                midlarge_pool,
                ml_tgts,
                univ.vol_20,
                all_dates,
                objs=("huber_raw", "l2_shp"),
                refit_months=3,
                train_window=tr_win,
                half_life=240.0,
                max_depth=3,
                num_leaves=8,
                min_data_in_leaf=300 if n_s >= 300 else 25,
                feature_fraction=0.50,
                lambda_l2=300.0,
                n_rounds=80,
                n_seeds=1,
                extra_trees=True,
                num_threads=cfg.num_threads,
                min_train_end=min_tr_end,
                min_daily_obs=min_d_obs,
                min_groups=min_grps,
                tag="midlarge_long_horizon_lgbm",
                verbose=False,
            )
            ml_lgbm_score = combine_gbdt_horizons(
                p_ml,
                midlarge_pool,
                horizons=ml_horizons,
                horizon_weights=ml_h_weights,
                objs=("huber_raw", "l2_shp"),
            )
            del p_ml
            w_ml_g = build_buffered_topk_weights(
                rolling_mean(ml_lgbm_score, 3, min_p=1),
                midlarge_tradable,
                sw_l1,
                top_k=25,
                sell_buffer_k=90,
                max_ind_weight=0.25,
                min_hold_days=20,
                check_every=5,
            )
            w_ml_g = w_ml_g * ml_trend_scale[:, None]
            _record_equity_candidate("midlarge_long_horizon_lgbm", w_ml_g)
            del w_ml_g

        del X_midlarge, ml_tgts
        gc.collect()

    # --- Family 6: Pure Domestic Macro All-Weather & Style CTA ---
    if "macro_allweather_risk_parity" in sel_set:
        aw_all, aw_to = _simulate_macro_allweather_risk_parity(
            all_dates, bench_rets, ret_tr_etf, ret_exec_etf, elig_etf, cost_bps=5.0, eval_mask=eval_mask
        )
        aw_all_20, _ = _simulate_macro_allweather_risk_parity(
            all_dates, bench_rets, ret_tr_etf, ret_exec_etf, elig_etf, cost_bps=20.0, eval_mask=eval_mask
        )
        aw_eval = aw_all[eval_mask]
        m20_aw = (
            compute_perf_summary(pd.Series(aw_all_20[eval_mask], index=eval_dates).iloc[oos_slice], cfg.trading_days_per_year)
            if np.any(oos_slice)
            else {}
        )
        row, yr = _summarize_return_series(
            aw_eval,
            eval_dates,
            is_slice,
            oos_slice,
            recent_1y_slice,
            name="macro_allweather_risk_parity",
            family=ALTERNATIVE_STRATEGY_MAP["macro_allweather_risk_parity"].family,
            ann_turnover=aw_to,
            slip20_oos_sharpe=m20_aw.get("Sharpe"),
            ann_days=cfg.trading_days_per_year,
        )
        standalone_rows.append(row)
        yearly_rows.append({"strategy": "macro_allweather_risk_parity", **yr})
        strategy_returns["macro_allweather_risk_parity"] = aw_eval
        if verbose:
            print(
                f"  [AltLab] {'macro_allweather_risk_parity':<36s} | Full Sh={row['full_sharpe']} | "
                f"OOS Sh={row['oos_sharpe']} | OOS MDD={row['oos_mdd_pct']}% | TO={row['ann_turnover']}x",
                flush=True,
            )

    if "index_style_macro_rotation" in sel_set:
        cta_all, cta_to = _simulate_index_style_macro_rotation(
            all_dates,
            bench_rets,
            ret_tr_etf,
            ret_exec_etf,
            prem_etf,
            elig_etf,
            top_k=3,
            hold_buf=5,
            cost_bps=5.0,
            eval_mask=eval_mask,
        )
        cta_all_20, _ = _simulate_index_style_macro_rotation(
            all_dates,
            bench_rets,
            ret_tr_etf,
            ret_exec_etf,
            prem_etf,
            elig_etf,
            top_k=3,
            hold_buf=5,
            cost_bps=20.0,
            eval_mask=eval_mask,
        )
        cta_eval = cta_all[eval_mask]
        m20_cta = (
            compute_perf_summary(pd.Series(cta_all_20[eval_mask], index=eval_dates).iloc[oos_slice], cfg.trading_days_per_year)
            if np.any(oos_slice)
            else {}
        )
        row, yr = _summarize_return_series(
            cta_eval,
            eval_dates,
            is_slice,
            oos_slice,
            recent_1y_slice,
            name="index_style_macro_rotation",
            family=ALTERNATIVE_STRATEGY_MAP["index_style_macro_rotation"].family,
            ann_turnover=cta_to,
            slip20_oos_sharpe=m20_cta.get("Sharpe"),
            ann_days=cfg.trading_days_per_year,
        )
        standalone_rows.append(row)
        yearly_rows.append({"strategy": "index_style_macro_rotation", **yr})
        strategy_returns["index_style_macro_rotation"] = cta_eval
        if verbose:
            print(
                f"  [AltLab] {'index_style_macro_rotation':<36s} | Full Sh={row['full_sharpe']} | "
                f"OOS Sh={row['oos_sharpe']} | OOS MDD={row['oos_mdd_pct']}% | TO={row['ann_turnover']}x",
                flush=True,
            )

    # --- Family 7: Market-Neutral Index-Hedged Pure Alpha ---
    if "smallcap_alpha_csi1000_hedged" in sel_set and sc_champ_score is not None:
        if w_champ_raw is None:
            sc_sm = rolling_mean(sc_champ_score, cfg.score_smooth_days, min_p=1) if cfg.score_smooth_days > 1 else sc_champ_score
            w_champ_raw = build_buffered_topk_weights(
                sc_sm,
                univ.tradable_universe,
                sw_l1,
                top_k=cfg.top_k,
                sell_buffer_k=cfg.sell_buffer_k,
                max_ind_weight=cfg.max_ind_weight,
                min_hold_days=cfg.min_hold_days,
                check_every=cfg.check_every,
            )
        _, eq_r8, lev8, to8 = _simulate_equity_sleeve(
            panel_eval,
            w_champ_raw[eval_mask],
            sh_ret_eval,
            cfg,
            name="smallcap_alpha_always_on",
            slippage_bps=cfg.slippage_bps,
            overlay_shield=False,
        )
        _, eq_r20, lev20, _ = _simulate_equity_sleeve(
            panel_eval,
            w_champ_raw[eval_mask],
            sh_ret_eval,
            cfg,
            name="smallcap_alpha_always_on_20",
            slippage_bps=20.0,
            overlay_shield=False,
        )
        b1000 = bench_rets["CSI1000"][eval_mask]
        ann_d = float(cfg.trading_days_per_year)
        mn_sc_ret = eq_r8 - lev8 * b1000 - lev8 * (0.06 / ann_d)
        mn_sc_ret20 = eq_r20 - lev20 * b1000 - lev20 * (0.08 / ann_d)
        m20_mn = (
            compute_perf_summary(pd.Series(mn_sc_ret20, index=eval_dates).iloc[oos_slice], cfg.trading_days_per_year)
            if np.any(oos_slice)
            else {}
        )
        row, yr = _summarize_return_series(
            mn_sc_ret,
            eval_dates,
            is_slice,
            oos_slice,
            recent_1y_slice,
            name="smallcap_alpha_csi1000_hedged",
            family=ALTERNATIVE_STRATEGY_MAP["smallcap_alpha_csi1000_hedged"].family,
            ann_turnover=to8,
            slip20_oos_sharpe=m20_mn.get("Sharpe"),
            ann_days=cfg.trading_days_per_year,
        )
        standalone_rows.append(row)
        yearly_rows.append({"strategy": "smallcap_alpha_csi1000_hedged", **yr})
        strategy_returns["smallcap_alpha_csi1000_hedged"] = mn_sc_ret
        if verbose:
            print(
                f"  [AltLab] {'smallcap_alpha_csi1000_hedged':<36s} | Full Sh={row['full_sharpe']} | "
                f"OOS Sh={row['oos_sharpe']} | OOS MDD={row['oos_mdd_pct']}% | TO={row['ann_turnover']}x",
                flush=True,
            )

    if "midlarge_alpha_csi500_hedged" in sel_set and ml_ridge_score is not None:
        blend_ml_sc = (
            0.5 * fast_cs_rank(ml_ridge_score, mask=midlarge_pool, pct=True)
            + 0.5 * fast_cs_rank(ml_lgbm_score, mask=midlarge_pool, pct=True)
            if ml_lgbm_score is not None
            else ml_ridge_score
        )
        w_ml_on = build_buffered_topk_weights(
            rolling_mean(blend_ml_sc, 3, min_p=1),
            midlarge_tradable,
            sw_l1,
            top_k=25,
            sell_buffer_k=90,
            max_ind_weight=0.25,
            min_hold_days=20,
            check_every=5,
        )
        _, eq_r8, lev8, to8 = _simulate_equity_sleeve(
            panel_eval,
            w_ml_on[eval_mask],
            sh_ret_eval,
            cfg,
            name="midlarge_alpha_always_on",
            slippage_bps=cfg.slippage_bps,
            overlay_shield=False,
        )
        _, eq_r20, lev20, _ = _simulate_equity_sleeve(
            panel_eval,
            w_ml_on[eval_mask],
            sh_ret_eval,
            cfg,
            name="midlarge_alpha_always_on_20",
            slippage_bps=20.0,
            overlay_shield=False,
        )
        b500 = bench_rets["CSI500"][eval_mask]
        ann_d = float(cfg.trading_days_per_year)
        mn_ml_ret = eq_r8 - lev8 * b500 - lev8 * (0.04 / ann_d)
        mn_ml_ret20 = eq_r20 - lev20 * b500 - lev20 * (0.06 / ann_d)
        m20_mn = (
            compute_perf_summary(pd.Series(mn_ml_ret20, index=eval_dates).iloc[oos_slice], cfg.trading_days_per_year)
            if np.any(oos_slice)
            else {}
        )
        row, yr = _summarize_return_series(
            mn_ml_ret,
            eval_dates,
            is_slice,
            oos_slice,
            recent_1y_slice,
            name="midlarge_alpha_csi500_hedged",
            family=ALTERNATIVE_STRATEGY_MAP["midlarge_alpha_csi500_hedged"].family,
            ann_turnover=to8,
            slip20_oos_sharpe=m20_mn.get("Sharpe"),
            ann_days=cfg.trading_days_per_year,
        )
        standalone_rows.append(row)
        yearly_rows.append({"strategy": "midlarge_alpha_csi500_hedged", **yr})
        strategy_returns["midlarge_alpha_csi500_hedged"] = mn_ml_ret
        if verbose:
            print(
                f"  [AltLab] {'midlarge_alpha_csi500_hedged':<36s} | Full Sh={row['full_sharpe']} | "
                f"OOS Sh={row['oos_sharpe']} | OOS MDD={row['oos_mdd_pct']}% | TO={row['ann_turnover']}x",
                flush=True,
            )

    # --- Complementarity, Gap-Filling & Portfolio Blend Audit vs Champion ---
    champ_nav = np.cumprod(1.0 + champ_ret)
    champ_peak = np.maximum.accumulate(np.concatenate([[1.0], champ_nav]))[1:]
    champ_dd = champ_nav / champ_peak - 1.0
    dd_mask = champ_dd < -0.03
    if int(np.sum(dd_mask)) < 20 and len(champ_dd) >= 20:
        dd_mask = champ_dd <= float(np.quantile(champ_dd, 0.25))
    champ_off_mask = ~champ_active_eval
    champ_oos_sh = float(champ_row.get("oos_sharpe") or 0.0)
    champ_full_sh = float(champ_row.get("full_sharpe") or 0.0)

    complementarity_rows: list[dict[str, Any]] = []
    for nm in selected:
        if nm not in strategy_returns:
            continue
        cr = strategy_returns[nm]
        b50 = _simulate_blended_portfolio(champ_ret, cr, mode="ew50", cost_bps=5.0)
        bvp = _simulate_blended_portfolio(champ_ret, cr, mode="vol_parity", cost_bps=5.0)
        s50 = pd.Series(b50, index=eval_dates)
        svp = pd.Series(bvp, index=eval_dates)
        m50_f = compute_perf_summary(s50, cfg.trading_days_per_year)
        m50_o = compute_perf_summary(s50.iloc[oos_slice], cfg.trading_days_per_year) if np.any(oos_slice) else {}
        mvp_f = compute_perf_summary(svp, cfg.trading_days_per_year)
        mvp_o = compute_perf_summary(svp.iloc[oos_slice], cfg.trading_days_per_year) if np.any(oos_slice) else {}

        best_oos_blend_sh = max(
            float(m50_o.get("Sharpe") if m50_o.get("Sharpe") is not None else -1e9),
            float(mvp_o.get("Sharpe") if mvp_o.get("Sharpe") is not None else -1e9),
        )
        delta_oos_sh = round(best_oos_blend_sh - champ_oos_sh, 2) if best_oos_blend_sh > -1e8 else None
        best_full_blend_sh = max(
            float(m50_f.get("Sharpe") if m50_f.get("Sharpe") is not None else -1e9),
            float(mvp_f.get("Sharpe") if mvp_f.get("Sharpe") is not None else -1e9),
        )
        delta_full_sh = round(best_full_blend_sh - champ_full_sh, 2) if best_full_blend_sh > -1e8 else None

        complementarity_rows.append(
            {
                "strategy": nm,
                "corr_full": _safe_corr(champ_ret, cr),
                "corr_oos": _safe_corr(champ_ret, cr, oos_slice),
                "corr_champ_dd": _safe_corr(champ_ret, cr, dd_mask),
                "april_ann_pct": _subset_ann_return_pct(cr, is_april_eval, cfg.trading_days_per_year),
                "champ_off_ann_pct": _subset_ann_return_pct(cr, champ_off_mask, cfg.trading_days_per_year),
                "b50_full_sh": m50_f.get("Sharpe"),
                "b50_oos_sh": m50_o.get("Sharpe"),
                "b50_oos_mdd_pct": m50_o.get("MDD%"),
                "vp_full_sh": mvp_f.get("Sharpe"),
                "vp_oos_sh": mvp_o.get("Sharpe"),
                "vp_oos_mdd_pct": mvp_o.get("MDD%"),
                "vp_oos_calmar": mvp_o.get("Calmar"),
                "delta_full_sh": delta_full_sh,
                "delta_oos_sh": delta_oos_sh,
            }
        )

    complementarity_rows.sort(
        key=lambda r: float(r["delta_oos_sh"]) if r.get("delta_oos_sh") is not None else -1e9,
        reverse=True,
    )

    # Canonical multi-sleeve portfolios (fixed structural combinations, zero OOS peeking)
    multi_sleeve_defs: list[tuple[str, list[str], list[float] | None]] = [
        (
            "combo_champ50_lcval25_macrocta25",
            ["smallcap_ml_champion", "largecap_quality_lowvol_value", "index_style_macro_rotation"],
            [0.50, 0.25, 0.25],
        ),
        (
            "combo_champ50_pead25_indmom25",
            ["smallcap_ml_champion", "allcap_earnings_pead_drift", "sw_industry_momentum_leaders"],
            [0.50, 0.25, 0.25],
        ),
        (
            "combo_4pillar_vol_parity",
            [
                "smallcap_ml_champion",
                "largecap_quality_lowvol_value",
                "sw_industry_momentum_leaders",
                "macro_allweather_risk_parity",
            ],
            None,
        ),
        (
            "combo_5pillar_all_terrain_vp",
            [
                "smallcap_ml_champion",
                "largecap_quality_lowvol_value",
                "allcap_earnings_pead_drift",
                "high_breakout_chip_concentration",
                "index_style_macro_rotation",
            ],
            None,
        ),
    ]
    multi_sleeve_rows: list[dict[str, Any]] = []
    for c_name, c_sleeves, c_fw in multi_sleeve_defs:
        c_ret = _simulate_multi_sleeve_vol_parity(strategy_returns, c_sleeves, fixed_weights=c_fw, cost_bps=5.0)
        if c_ret is None:
            continue
        c_row, c_yr = _summarize_return_series(
            c_ret,
            eval_dates,
            is_slice,
            oos_slice,
            recent_1y_slice,
            name=c_name,
            family="multi_sleeve_portfolio",
            ann_turnover=0.0,
            ann_days=cfg.trading_days_per_year,
        )
        c_row["sleeves"] = "+".join(s for s in c_sleeves if s in strategy_returns)
        multi_sleeve_rows.append(c_row)
        yearly_rows.append({"strategy": c_name, **c_yr})

    # Pairwise OOS correlation matrix across all evaluated strategies
    corr_names = list(strategy_returns.keys())
    corr_matrix_rows: list[dict[str, Any]] = []
    for nm_i in corr_names:
        row_c: dict[str, Any] = {"strategy": nm_i}
        for nm_j in corr_names:
            val = _safe_corr(strategy_returns[nm_i], strategy_returns[nm_j], oos_slice if np.any(oos_slice) else None)
            row_c[nm_j] = val
        corr_matrix_rows.append(row_c)

    # Sort standalone rows keeping champion first, then descending by OOS Sharpe
    champ_only = [r for r in standalone_rows if r["strategy"] == "smallcap_ml_champion"]
    others_sorted = sorted(
        [r for r in standalone_rows if r["strategy"] != "smallcap_ml_champion"],
        key=lambda r: float(r["oos_sharpe"]) if r.get("oos_sharpe") is not None else -1e9,
        reverse=True,
    )
    standalone_sorted = champ_only + others_sorted

    elapsed = round(time.time() - t0, 1)
    if verbose:
        print(f"[AltLab] Completed {len(selected)} alternative strategies in {elapsed:.1f}s.", flush=True)

    return {
        "meta": {
            "n_strategies": len(selected),
            "elapsed_sec": elapsed,
            "champ_april_ann_pct": _subset_ann_return_pct(champ_ret, is_april_eval, cfg.trading_days_per_year),
            "champ_off_ann_pct": _subset_ann_return_pct(champ_ret, champ_off_mask, cfg.trading_days_per_year),
            "champ_off_days_pct": round(float(np.mean(champ_off_mask) * 100.0), 1) if len(champ_off_mask) > 0 else 0.0,
        },
        "standalone_scorecard": standalone_sorted,
        "complementarity_table": complementarity_rows,
        "multi_sleeve_portfolios": multi_sleeve_rows,
        "yearly_returns": yearly_rows,
        "oos_correlation_matrix": corr_matrix_rows,
    }
