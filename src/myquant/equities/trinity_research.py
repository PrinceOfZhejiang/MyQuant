"""Round-2 Trinity Multi-Engine Research Lab (Small-Cap ML + Mid-Large ML + Domestic All-Weather ETF).

Deeply refines the two highest-potential complementary engines discovered in Round 1:
1. Mid-Large Cap Long-Horizon ML Engine (Top-50% / Top-35% cap, 65 institutional causal features,
   3-model Probit & 4-model Ridge blends, dedicated April-active mid-large bear shield).
2. Domestic All-Weather ETF Engine (6 pure-spot domestic ETF variants including 3-quadrant ex-equity
   macro, covariance Equal-Risk-Contribution, trend-tilted risk parity, and risk-budgeted growth).
3. Trinity Portfolio Allocation Matrix combining the production Small-Cap ML Champion with the
   IS-selected Mid-Large ML and All-Weather engines (zero OOS peeking, 8 bps + 20 bps stress).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import gc
import time
from typing import Any, Literal

import numpy as np
import pandas as pd

from myquant.core.signals import ts_shift
from myquant.core.utils import ensure_utc
from myquant.equities.alternative_strategies import (
    ALT_PANEL_KEYS,
    _apply_inv_vol_weights,
    _compute_mild_trend_scale,
    _extract_benchmark_returns,
    _friday_rebal_mask,
    _opt_arr,
    _safe_corr,
    _simulate_blended_portfolio,
    _simulate_equity_sleeve,
    _simulate_macro_allweather_risk_parity,
    _simulate_multi_sleeve_vol_parity,
    _subset_ann_return_pct,
)
from myquant.equities.config import SmallCapMLConfig
from myquant.equities.features import (
    PackedFeatureMatrix,
    build_packed_smallcap_features,
    compute_core_valuation_factors,
    fast_cs_industry_rank,
    fast_cs_rank,
    rolling_corr,
    rolling_ideal_reversal,
    rolling_max,
    rolling_mean,
    rolling_skew_fast,
    rolling_std,
    rolling_sum,
    safe_row_mean,
)
from myquant.equities.macro_shield import (
    build_bear_regime_mask,
    build_macro_shield,
    compute_bear_regime,
    compute_liquidity_regime_signals,
    load_macro_etf_panel,
)
from myquant.equities.models import (
    build_beta_ind_residual_target,
    build_open_to_open_target,
    combine_asymmetric_classifier_horizons,
    combine_gbdt_horizons,
    probit_rank_score,
    run_walkforward_asym_binary_gbdt,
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

MIDLARGE_65_FEATURE_NAMES: tuple[str, ...] = (
    # 1. Valuation & within-industry relative valuation (11)
    "val_ep_ttm",
    "val_bp",
    "val_sp",
    "val_cfp",
    "inv_peg",
    "pit_bp_calc",
    "pit_ep_calc",
    "pit_sp_calc",
    "ind_rel_val_ep",
    "ind_rel_val_bp",
    "ind_rel_val_sp",
    # 2. PIT profitability, cash quality & growth inflection (17)
    "pit_roe_ann",
    "ind_rel_pit_roe_ann",
    "pit_roe_chg_yoy",
    "pit_np_yoy",
    "pit_rev_yoy",
    "pit_np_qoq",
    "pit_rev_qoq",
    "pit_np_accel",
    "pit_rev_accel",
    "val_pit_rev_g120",
    "pit_gm",
    "pit_gm_chg_yoy",
    "pit_npm",
    "pit_npm_chg_yoy",
    "pit_cash_conv",
    "ind_rel_pit_cash_conv",
    "pit_cfo_to_bv",
    # 3. Accrual quality, persistence, forecasts & smart-money chips (10)
    "pit_accrual_qual",
    "pit_prof_streak",
    "pit_fresh_earn_drift",
    "yjyg_chg_pct",
    "yjyg_surp_vs_prev",
    "yjyg_fresh_surprise",
    "gdhs_neg_chg_2p",
    "gdhs_fresh_drop",
    "gdhs_stealth_accum",
    "gdhs_chip_accel",
    # 4. Institutional LHB & medium/long trend structure (11)
    "lhb_inst_net_60d",
    "neg_lhb_total_heat_20d",
    "ret_20d",
    "ret_60d",
    "ret_120d",
    "ret_60_minus_20",
    "dist_hi_120d",
    "c_div_ma20",
    "c_div_ma60",
    "ma20_div_ma60",
    "pv_ind_mom_gated",
    # 5. Defensive volatility, microstructure & liquidity stability (16)
    "neg_vol_20d",
    "neg_vol_60d",
    "neg_ivol_20d",
    "neg_downside_vol_20d",
    "neg_parkinson_10d",
    "neg_vol_of_vol_20d",
    "neg_skew_60d",
    "neg_max_ret_20d",
    "win_rate_20d",
    "neg_intra_20d",
    "over_minus_intra_20d",
    "ideal_rev_20d",
    "neg_pv_corr_20d",
    "neg_log_turn_20d",
    "ind_rel_neg_vol_20d",
    "amt_stability_20d",
)

_SPARSE_UNRANKED_FEATURES: frozenset[str] = frozenset(
    {"yjyg_chg_pct", "yjyg_surp_vs_prev", "yjyg_fresh_surprise"}
)


@dataclass(frozen=True)
class MidLargePortfolioSpec:
    """Portfolio construction and regime specification for mid-large cap ML ablations."""

    name: str
    description: str
    top_k: int = 25
    sell_buffer_k: int = 90
    min_hold_days: int = 20
    max_ind_weight: float = 0.25
    check_every: int = 5
    score_smooth_days: int = 3
    weighting: Literal["ew", "inv_vol"] = "ew"
    regime_mode: Literal["always_on", "soft_ma_half", "ml_bear_shield"] = "soft_ma_half"
    universe_mv_floor: float = 0.50


MIDLARGE_PORTFOLIO_ABLATIONS: tuple[MidLargePortfolioSpec, ...] = (
    MidLargePortfolioSpec(
        name="ml_always_on_top25_ew",
        description="100% always-on equity Top-25 / 20d hold (pure alpha baseline, no timing).",
        regime_mode="always_on",
    ),
    MidLargePortfolioSpec(
        name="ml_soft_ma_half_top25_ew",
        description="Round-1 baseline timing: cut to 50% (+50% shield) below both MA60 & MA120.",
        regime_mode="soft_ma_half",
    ),
    MidLargePortfolioSpec(
        name="ml_bear_shield_top25_ew",
        description="Dedicated mid-large bear state machine (0%/100% shield, April & low-vol active).",
        regime_mode="ml_bear_shield",
    ),
    MidLargePortfolioSpec(
        name="ml_bear_shield_top25_inv_vol",
        description="Dedicated mid-large bear shield + causal inverse-volatility Top-25 weighting.",
        weighting="inv_vol",
        regime_mode="ml_bear_shield",
    ),
    MidLargePortfolioSpec(
        name="ml_bear_shield_top20_hold15d",
        description="Concentrated Top-20 / 15d hold + dedicated mid-large bear shield + inverse-vol.",
        top_k=20,
        sell_buffer_k=80,
        min_hold_days=15,
        weighting="inv_vol",
        regime_mode="ml_bear_shield",
    ),
)


def build_midlarge_65f_packed_features(
    panel_data: dict[str, np.ndarray],
    hetero_data: dict[str, np.ndarray],
    hetero_extra_data: dict[str, np.ndarray],
    base_mask: np.ndarray,
    midlarge_mask: np.ndarray,
    pv_mv: np.ndarray,
    ind_codes: np.ndarray,
    n_ind: int,
) -> PackedFeatureMatrix:
    """Build low-RAM 65-feature institutional causal feature matrix strictly inside `midlarge_mask`."""
    n_t, n_s = midlarge_mask.shape
    row_t, col_s = np.nonzero(midlarge_mask)
    counts = np.sum(midlarge_mask, axis=1, dtype=np.int64)
    offsets = np.zeros(n_t + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    n_valid = len(row_t)

    f_names = MIDLARGE_65_FEATURE_NAMES
    f_idx = {fn: j for j, fn in enumerate(f_names)}
    values = np.empty((n_valid, len(f_names)), dtype=np.float32)

    def _write(fn: str, arr2d: np.ndarray, *, rank_cs: bool = True) -> None:
        col_i = f_idx[fn]
        vals = arr2d[row_t, col_s].astype(np.float64)
        if not rank_cs:
            values[:, col_i] = vals.astype(np.float32)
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
        values[:, col_i] = out_col

    # Stage 1: Valuation & within-industry relative valuation
    val_map = compute_core_valuation_factors(panel_data)
    _write("val_ep_ttm", val_map["val_ep_ttm"])
    _write("val_bp", val_map["val_bp"])
    _write("val_sp", val_map["val_sp"])
    _write("val_cfp", val_map["val_cfp"])
    _write("val_pit_rev_g120", val_map["val_pit_rev_g120"])
    _write(
        "ind_rel_val_ep",
        fast_cs_industry_rank(val_map["val_ep_ttm"], midlarge_mask, ind_codes, n_ind),
        rank_cs=False,
    )
    _write(
        "ind_rel_val_bp",
        fast_cs_industry_rank(val_map["val_bp"], midlarge_mask, ind_codes, n_ind),
        rank_cs=False,
    )
    _write(
        "ind_rel_val_sp",
        fast_cs_industry_rank(val_map["val_sp"], midlarge_mask, ind_codes, n_ind),
        rank_cs=False,
    )
    del val_map

    peg = _opt_arr(panel_data, "val_peg", (n_t, n_s))
    inv_peg = np.where(np.isfinite(peg) & (peg > 0.05) & (peg < 20.0), 1.0 / np.where(peg > 0.05, peg, 1.0), np.nan)
    _write("inv_peg", inv_peg)
    del peg, inv_peg

    close_p = panel_data["close"].astype(np.float64)
    total_mv = _opt_arr(panel_data, "val_total_mv", (n_t, n_s))
    mv_safe = np.where(
        np.isfinite(total_mv) & (total_mv > 1e8),
        total_mv,
        np.where(np.isfinite(pv_mv) & (pv_mv > 1e8), pv_mv, np.nan),
    )
    del total_mv
    bvps = _opt_arr(hetero_extra_data, "pit_bvps", (n_t, n_s))
    _write("pit_bp_calc", np.where((bvps > 0.0) & (close_p > 0.0), bvps / np.where(close_p > 0.0, close_p, 1.0), np.nan))
    del bvps
    _write("pit_sp_calc", np.clip(_opt_arr(hetero_extra_data, "pit_ann_rev", (n_t, n_s)) / mv_safe, 0.0, 5.0))
    _write("pit_ep_calc", np.clip(_opt_arr(hetero_extra_data, "pit_ann_np", (n_t, n_s)) / mv_safe, -0.5, 0.5))
    del mv_safe
    gc.collect()

    # Stage 2: PIT profitability, cash flow, margins, forecasts & smart-money chips
    roe = _opt_arr(hetero_data, "pit_roe_ann", (n_t, n_s))
    _write("pit_roe_ann", roe)
    _write("ind_rel_pit_roe_ann", fast_cs_industry_rank(roe, midlarge_mask, ind_codes, n_ind), rank_cs=False)
    del roe

    cash_conv = _opt_arr(hetero_extra_data, "pit_cash_conv", (n_t, n_s))
    _write("pit_cash_conv", cash_conv)
    _write("ind_rel_pit_cash_conv", fast_cs_industry_rank(cash_conv, midlarge_mask, ind_codes, n_ind), rank_cs=False)
    del cash_conv

    for key in (
        "pit_roe_chg_yoy",
        "pit_np_yoy",
        "pit_rev_yoy",
        "pit_np_qoq",
        "pit_rev_qoq",
        "pit_np_accel",
        "pit_gm",
        "pit_gm_chg_yoy",
        "pit_cfo_to_bv",
        "pit_accrual_qual",
        "pit_fresh_earn_drift",
        "yjyg_chg_pct",
        "yjyg_surp_vs_prev",
        "yjyg_fresh_surprise",
        "gdhs_neg_chg_2p",
        "gdhs_fresh_drop",
        "gdhs_stealth_accum",
        "lhb_inst_net_60d",
    ):
        _write(key, _opt_arr(hetero_data, key, (n_t, n_s)), rank_cs=(key not in _SPARSE_UNRANKED_FEATURES))

    for key in ("pit_rev_accel", "pit_npm", "pit_npm_chg_yoy", "pit_prof_streak", "gdhs_chip_accel"):
        _write(key, _opt_arr(hetero_extra_data, key, (n_t, n_s)))

    lhb_i20 = _opt_arr(hetero_data, "lhb_inst_net_20d", (n_t, n_s))
    lhb_hm20 = _opt_arr(hetero_data, "lhb_neg_hotmoney_20d", (n_t, n_s))
    if "lhb_inst_net_20d" in hetero_data or "lhb_neg_hotmoney_20d" in hetero_data:
        neg_heat = -(np.abs(np.nan_to_num(lhb_i20, nan=0.0)) + np.abs(np.nan_to_num(lhb_hm20, nan=0.0)))
        _write("neg_lhb_total_heat_20d", neg_heat)
        del neg_heat
    else:
        _write("neg_lhb_total_heat_20d", np.full((n_t, n_s), np.nan, dtype=np.float64), rank_cs=False)
    del lhb_i20, lhb_hm20
    gc.collect()

    # Stage 3: Medium/long-horizon trend, industry momentum & defensive microstructure
    open_p = panel_data["open"].astype(np.float64)
    high_p = panel_data["high"].astype(np.float64)
    low_p = panel_data["low"].astype(np.float64)
    ret = panel_data["returns"].astype(np.float64)
    traded = panel_data["traded"].astype(bool)
    turn = panel_data["turnover_rate"].astype(np.float64)
    amt = panel_data["amount"].astype(np.float64)

    ret_a = np.where(traded & np.isfinite(ret), ret, np.nan)
    turn_a = np.where(traded & np.isfinite(turn) & (turn > 0.0), turn, np.nan)
    amt_a = np.where(traded & np.isfinite(amt) & (amt > 0.0), amt, np.nan)

    c_20 = ts_shift(close_p, 20)
    c_60 = ts_shift(close_p, 60)
    c_120 = ts_shift(close_p, 120)
    r20 = close_p / np.where(c_20 > 0.0, c_20, np.nan) - 1.0
    r60 = close_p / np.where(c_60 > 0.0, c_60, np.nan) - 1.0
    r120 = close_p / np.where(c_120 > 0.0, c_120, np.nan) - 1.0
    _write("ret_20d", r20)
    _write("ret_60d", r60)
    _write("ret_120d", r120)
    _write("ret_60_minus_20", r60 - r20)
    del c_20, c_60, c_120, r20, r60, r120

    hi_120 = rolling_max(np.where(traded & (high_p > 0.0), high_p, np.nan), 120, min_p=40)
    _write("dist_hi_120d", close_p / np.where(hi_120 > 0.0, hi_120, np.nan))
    del hi_120

    ma20 = rolling_mean(close_p, 20, min_p=10)
    ma60 = rolling_mean(close_p, 60, min_p=25)
    _write("c_div_ma20", close_p / np.where(ma20 > 0.0, ma20, np.nan) - 1.0)
    _write("c_div_ma60", close_p / np.where(ma60 > 0.0, ma60, np.nan) - 1.0)
    _write("ma20_div_ma60", ma20 / np.where(ma60 > 0.0, ma60, np.nan) - 1.0)
    del ma20, ma60

    # Shenwan L1 industry momentum gated by MA20 with anti-crowding penalty
    sw_l1 = panel_data["sw_l1"]
    valid_inds = [g for g in pd.unique(sw_l1) if g != ""]
    ind_to_idx = {g: i for i, g in enumerate(valid_inds)}
    stock_ind = np.array([ind_to_idx.get(str(g), -1) for g in sw_l1], dtype=np.int64)
    n_vi = len(valid_inds)
    ind_ret = np.zeros((n_t, n_vi), dtype=np.float64)
    ind_amt = np.zeros((n_t, n_vi), dtype=np.float64)
    for j in range(n_vi):
        cols = stock_ind == j
        ind_ret[:, j] = safe_row_mean(ret_a[:, cols], base_mask[:, cols])
        ind_amt[:, j] = np.nansum(np.where(base_mask[:, cols], np.nan_to_num(amt_a[:, cols], nan=0.0), 0.0), axis=1)
    ind_nav = np.cumprod(1.0 + ind_ret, axis=0)
    ind_ma20 = rolling_mean(ind_nav, 20, min_p=15)
    ind_m20 = ind_nav / np.where(ts_shift(ind_nav, 20) > 0.0, ts_shift(ind_nav, 20), np.nan) - 1.0
    ind_m60 = ind_nav / np.where(ts_shift(ind_nav, 60) > 0.0, ts_shift(ind_nav, 60), np.nan) - 1.0
    ind_v20 = rolling_std(ind_ret, 20, min_p=10)
    ind_share = ind_amt / np.maximum(np.sum(ind_amt, axis=1, keepdims=True), 1.0)
    crowd_z = (
        rolling_mean(ind_share, 5, min_p=3) - rolling_mean(ind_share, 120, min_p=40)
    ) / np.maximum(rolling_std(ind_share, 120, min_p=40), 1e-4)
    ind_mom = fast_cs_rank((ind_m20 + 0.5 * ind_m60) / np.maximum(ind_v20, 0.008), pct=True) - np.where(
        np.isfinite(crowd_z) & (crowd_z > 2.2), 0.30, 0.0
    )
    ind_gated = np.where(ind_nav > ind_ma20, ind_mom, 0.5 * np.minimum(ind_mom, 0.5))
    s_ind_mom = np.full((n_t, n_s), 0.5, dtype=np.float64)
    for j in range(n_vi):
        cols = stock_ind == j
        s_ind_mom[:, cols] = np.where(np.isfinite(ind_gated[:, j : j + 1]), ind_gated[:, j : j + 1], 0.5)
    _write("pv_ind_mom_gated", s_ind_mom)
    del ind_ret, ind_amt, ind_nav, ind_ma20, ind_m20, ind_m60, ind_v20, ind_share, crowd_z, ind_mom, ind_gated, s_ind_mom
    gc.collect()

    # Volatility, idiosyncratic vol, downside vol, Parkinson, skew, lottery MAX & microstructure
    vol20 = rolling_std(ret_a, 20, min_p=12)
    vol60 = rolling_std(ret_a, 60, min_p=30)
    _write("neg_vol_20d", -vol20)
    _write("neg_vol_60d", -vol60)
    _write("ind_rel_neg_vol_20d", fast_cs_industry_rank(-vol20, midlarge_mask, ind_codes, n_ind), rank_cs=False)
    del vol60

    mkt_ret = safe_row_mean(ret_a, midlarge_mask)[:, None]
    mkt_b = np.broadcast_to(mkt_ret, ret_a.shape)
    corr_m = rolling_corr(ret_a, mkt_b, 20, min_p=12)
    m_std = rolling_std(mkt_b, 20, min_p=12)
    beta_m = np.where(m_std > 1e-8, corr_m * vol20 / np.where(m_std > 1e-8, m_std, 1.0), 1.0)
    _write("neg_ivol_20d", -rolling_std(ret_a - beta_m * mkt_b, 20, min_p=12))
    del vol20, corr_m, m_std, beta_m

    dn_sq = np.where(np.isfinite(ret_a), np.minimum(ret_a, 0.0) ** 2, np.nan)
    _write("neg_downside_vol_20d", -np.sqrt(np.maximum(rolling_mean(dn_sq, 20, min_p=10), 0.0)))
    del dn_sq

    log_hl = np.where(
        traded & (high_p > 0.0) & (low_p > 0.0) & (high_p >= low_p),
        np.log(np.where(high_p > 0.0, high_p, 1.0) / np.where(low_p > 0.0, low_p, 1.0)),
        np.nan,
    )
    hl_pct = np.where(
        traded & (low_p > 0.0) & (high_p >= low_p),
        high_p / np.where(low_p > 0.0, low_p, 1.0) - 1.0,
        np.nan,
    )
    _write("neg_parkinson_10d", -rolling_mean(log_hl, 10, min_p=5))
    _write("neg_vol_of_vol_20d", -rolling_std(hl_pct, 20, min_p=10))
    del log_hl, hl_pct

    _write("neg_skew_60d", -rolling_skew_fast(ret_a, 60, min_p=30))
    _write("neg_max_ret_20d", -rolling_max(ret_a, 20, min_p=10))
    _write("win_rate_20d", rolling_mean((ret_a > 0.0).astype(np.float64), 20, min_p=10))

    prev_c = ts_shift(close_p, 1)
    valid_oc = traded & (open_p > 0.0) & (close_p > 0.0)
    intraday = np.where(valid_oc, np.log(np.where(valid_oc, close_p, 1.0) / np.where(valid_oc, open_p, 1.0)), np.nan)
    valid_on = traded & (open_p > 0.0) & np.isfinite(prev_c) & (prev_c > 0.0)
    overnight = np.where(valid_on, np.log(np.where(valid_on, open_p, 1.0) / np.where(valid_on, prev_c, 1.0)), np.nan)
    intra_20 = rolling_sum(intraday, 20, min_p=10)
    over_20 = rolling_sum(overnight, 20, min_p=10)
    _write("neg_intra_20d", -intra_20)
    _write("over_minus_intra_20d", over_20 - intra_20)
    del prev_c, intraday, overnight, intra_20, over_20

    _write("ideal_rev_20d", rolling_ideal_reversal(ret_a, turn_a, window=20))
    _write("neg_pv_corr_20d", -rolling_corr(close_p, turn_a, 20, min_p=12))

    turn_m20 = rolling_mean(turn_a, 20, min_p=10)
    _write("neg_log_turn_20d", -np.log(np.where(turn_m20 > 0.0, turn_m20, np.nan)))
    del turn_m20, turn_a

    log_amt = np.where(np.isfinite(amt_a) & (amt_a > 0.0), np.log(np.where(amt_a > 0.0, amt_a, 1.0)), np.nan)
    _write("amt_stability_20d", -rolling_std(log_amt, 20, min_p=10))
    del log_amt, amt_a, ret_a
    gc.collect()

    return PackedFeatureMatrix(
        values=values,
        offsets=offsets,
        row_t=row_t.astype(np.int32),
        col_s=col_s.astype(np.int32),
        shape_ts=(n_t, n_s),
        feature_names=f_names,
    )


def compute_midlarge_bear_regime(
    close_p: np.ndarray,
    ret: np.ndarray,
    traded: np.ndarray,
    midlarge_mask: np.ndarray,
    limit_down: np.ndarray,
    *,
    min_dwell: int = 3,
    exit_ma20_mult: float = 1.010,
    exit_breadth_min: float = 0.50,
    exit_confirm_days: int = 2,
) -> np.ndarray:
    """Strictly causal bear-regime state machine dedicated to the mid-large cap universe."""
    ret_a = np.where(traded & np.isfinite(ret), ret, np.nan)
    ma20 = rolling_mean(close_p, 20, min_p=15)
    ml_ew_nav = np.cumprod(1.0 + safe_row_mean(ret_a, midlarge_mask))
    ml_ew_ma20 = pd.Series(ml_ew_nav).rolling(20, min_periods=15).mean().to_numpy(dtype=np.float64)
    ml_ew_ma60 = pd.Series(ml_ew_nav).rolling(60, min_periods=40).mean().to_numpy(dtype=np.float64)
    prev5 = pd.Series(ml_ew_nav).shift(5).to_numpy(dtype=np.float64)
    ml_ew_ret5 = ml_ew_nav / np.where(prev5 > 0.0, prev5, np.nan) - 1.0

    tot = np.maximum(np.sum(midlarge_mask, axis=1), 1)
    breadth = np.sum(midlarge_mask & np.isfinite(ma20) & (close_p > ma20), axis=1) / tot
    ld_rat = np.sum(midlarge_mask & limit_down, axis=1).astype(np.float64) / tot

    # Dedicated mid-large bear filter: uses mid-large EW NAV as both primary and market trend
    return build_bear_regime_mask(
        ml_ew_nav,
        ml_ew_ma20,
        ml_ew_ma60,
        ml_ew_nav,
        ml_ew_ma60,
        breadth,
        ml_ew_ret5,
        ld_rat,
        min_dwell=min_dwell,
        exit_ma20_mult=exit_ma20_mult,
        exit_breadth_min=exit_breadth_min,
        exit_confirm_days=exit_confirm_days,
    )


def solve_equal_risk_contribution(cov: np.ndarray, *, max_iter: int = 40, tol: float = 1e-7) -> np.ndarray:
    """Solve long-only Equal Risk Contribution (ERC) weights via Spinu fixed-point iteration."""
    n = cov.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n == 1:
        return np.ones(1, dtype=np.float64)
    # Regularize covariance matrix for numerical stability
    diag = np.maximum(np.diag(cov), 1e-8)
    c_reg = 0.5 * (cov + cov.T) + np.diag(diag * 1e-3 + 1e-9)
    inv_vol = 1.0 / np.sqrt(diag)
    w = inv_vol / np.sum(inv_vol)
    target = 1.0 / float(n)
    for _ in range(max_iter):
        rc_grad = c_reg @ w
        port_var = float(w @ rc_grad)
        if port_var <= 1e-14:
            break
        rc = (w * rc_grad) / port_var
        if float(np.max(np.abs(rc - target))) < tol:
            break
        # Multiplicative damping update keeps weights strictly positive and fast-converging
        ratio = np.clip(target / np.maximum(rc, 1e-8), 0.5, 2.0)
        w = w * np.sqrt(ratio)
        w = np.maximum(w, 1e-6)
        w /= np.sum(w)
    return w


def simulate_domestic_allweather_variants(
    dates: pd.DatetimeIndex,
    bench_rets: dict[str, np.ndarray],
    ret_tr: pd.DataFrame,
    ret_exec: pd.DataFrame,
    elig_df: pd.DataFrame,
    sh_ret_all: np.ndarray,
    *,
    cost_bps: float = 5.0,
    eval_mask: np.ndarray | None = None,
) -> dict[str, tuple[np.ndarray, float]]:
    """Simulate 6 pure-domestic spot-ETF All-Weather variants strictly causally."""
    n_t = len(dates)
    rebal = _friday_rebal_mask(dates)

    # 4 quadrant streams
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
    c_sig_m = np.column_stack([ret_tr[c].to_numpy(dtype=np.float64) for c in comm_codes])
    c_ex_m = np.column_stack([ret_exec[c].to_numpy(dtype=np.float64) for c in comm_codes])
    c_ok_m = np.column_stack([elig_df[c].to_numpy(dtype=bool) for c in comm_codes])
    c_cnt = np.sum(c_ok_m, axis=1)
    q_comm_sig = np.where(c_cnt > 0, np.sum(np.where(c_ok_m, c_sig_m, 0.0), axis=1) / np.maximum(c_cnt, 1), 0.0)
    q_comm_ex = np.where(c_cnt > 0, np.sum(np.where(c_ok_m, c_ex_m, 0.0), axis=1) / np.maximum(c_cnt, 1), cash_ex)
    comm_elig = c_cnt > 0

    sig_mat = np.column_stack([q_eq_sig, q_rate_sig, q_gold_sig, q_comm_sig, cash_ex])
    ex_mat = np.column_stack([q_eq_sig, q_rate_ex, q_gold_ex, q_comm_ex, cash_ex])
    nav_mat = np.cumprod(1.0 + sig_mat[:, :4], axis=0)
    ma60_mat = rolling_mean(nav_mat, 60, min_p=25)
    vol60_mat = rolling_std(sig_mat[:, :4], 60, min_p=20) * np.sqrt(242.0)
    r20_mat = nav_mat / np.where(ts_shift(nav_mat, 20) > 0.0, ts_shift(nav_mat, 20), np.nan) - 1.0
    r60_mat = nav_mat / np.where(ts_shift(nav_mat, 60) > 0.0, ts_shift(nav_mat, 60), np.nan) - 1.0
    trend_sc = 0.5 * (r20_mat / np.maximum(vol60_mat, 0.04)) + 0.5 * (r60_mat / np.maximum(vol60_mat, 0.04))

    def _run_weights(w_sig: np.ndarray) -> tuple[np.ndarray, float]:
        w_exec = np.vstack([np.zeros((1, 5)), w_sig[:-1]])
        w_prev = np.vstack([np.zeros((1, 5)), w_exec[:-1]])
        tn = np.sum(np.abs(w_exec - w_prev), axis=1)
        nr = np.sum(w_exec * ex_mat, axis=1) - tn * (cost_bps / 1e4)
        sl = tn[eval_mask] if eval_mask is not None else tn
        return nr, float(np.mean(sl) * 242.0) if len(sl) > 0 else 0.0

    results: dict[str, tuple[np.ndarray, float]] = {}

    # 1. Exact Round-1 baseline
    results["aw_4q_baseline"] = _simulate_macro_allweather_risk_parity(
        dates, bench_rets, ret_tr, ret_exec, elig_df, cost_bps=cost_bps, eval_mask=eval_mask
    )

    # 2. Pure 3-quadrant ex-equity macro (Rates + Gold + Commodities, 0% equity beta)
    w_3q = np.zeros((n_t, 5), dtype=np.float64)
    cur = np.array([0.0, 0.60, 0.25, 0.15, 0.0], dtype=np.float64)
    for t in range(n_t):
        if t == 0 or rebal[t]:
            vols = np.clip(np.where(np.isfinite(vol60_mat[t]) & (vol60_mat[t] > 0.0), vol60_mat[t], 0.12), 0.04, 0.35)
            inv_v = np.array([0.0, 1.0 / vols[1], 1.0 / vols[2], (1.0 / vols[3]) if bool(comm_elig[t]) else 0.0])
            w_t = np.zeros(5, dtype=np.float64)
            w_t[:4] = inv_v / np.maximum(np.sum(inv_v), 1e-12)
            rate_up = (not np.isfinite(ma60_mat[t, 1])) or (nav_mat[t, 1] >= ma60_mat[t, 1])
            safe_i = 1 if rate_up else 4
            if np.isfinite(ma60_mat[t, 3]) and nav_mat[t, 3] < ma60_mat[t, 3]:
                freed = 0.75 * w_t[3]
                w_t[3] -= freed
                w_t[safe_i] += freed
            if np.isfinite(ma60_mat[t, 2]) and nav_mat[t, 2] < ma60_mat[t, 2]:
                freed = 0.50 * w_t[2]
                w_t[2] -= freed
                w_t[safe_i] += freed
            cur = w_t
        w_3q[t] = cur
    results["aw_3q_ex_equity_pure_macro"] = _run_weights(w_3q)

    # 3. True 4x4 Covariance Equal-Risk-Contribution (ERC) + MA60 defense
    w_erc = np.zeros((n_t, 5), dtype=np.float64)
    cur = np.array([0.20, 0.50, 0.15, 0.15, 0.0], dtype=np.float64)
    for t in range(n_t):
        if t == 0 or rebal[t]:
            w_t = np.zeros(5, dtype=np.float64)
            if t >= 30:
                win = sig_mat[max(0, t - 60) : t + 1, :4]
                active_idx = [0, 1, 2, 3] if bool(comm_elig[t]) else [0, 1, 2]
                sub_cov = np.cov(win[:, active_idx], rowvar=False) * 242.0
                # Floor annualized diagonal variance at 0.04^2 so ultra-quiet bonds don't take 95%
                d_orig = np.sqrt(np.maximum(np.diag(sub_cov), 1e-8))
                d_floor = np.maximum(d_orig, 0.045)
                scale_d = d_floor / d_orig
                sub_cov = sub_cov * np.outer(scale_d, scale_d)
                w_sub = solve_equal_risk_contribution(sub_cov)
                for pos, qi in enumerate(active_idx):
                    w_t[qi] = float(w_sub[pos])
            else:
                w_t[:4] = np.array([0.20, 0.50, 0.15, 0.15])
            rate_up = (not np.isfinite(ma60_mat[t, 1])) or (nav_mat[t, 1] >= ma60_mat[t, 1])
            safe_i = 1 if rate_up else 4
            for qi in (0, 3):
                if np.isfinite(ma60_mat[t, qi]) and nav_mat[t, qi] < ma60_mat[t, qi]:
                    freed = 0.75 * w_t[qi]
                    w_t[qi] -= freed
                    w_t[safe_i] += freed
            if np.isfinite(ma60_mat[t, 2]) and nav_mat[t, 2] < ma60_mat[t, 2]:
                freed = 0.50 * w_t[2]
                w_t[2] -= freed
                w_t[safe_i] += freed
            cur = w_t
        w_erc[t] = cur
    results["aw_4q_erc_cov_parity"] = _run_weights(w_erc)

    # 4. Trend-Tilted Risk Parity (tilts uptrending quadrants higher while keeping MA60 protection)
    w_tilt = np.zeros((n_t, 5), dtype=np.float64)
    cur = np.array([0.20, 0.50, 0.15, 0.15, 0.0], dtype=np.float64)
    for t in range(n_t):
        if t == 0 or rebal[t]:
            vols = np.clip(np.where(np.isfinite(vol60_mat[t]) & (vol60_mat[t] > 0.0), vol60_mat[t], 0.12), 0.055, 0.35)
            inv_v = 1.0 / vols
            if not bool(comm_elig[t]):
                inv_v[3] = 0.0
            base_w = inv_v / np.maximum(np.sum(inv_v), 1e-12)
            rate_up = (not np.isfinite(ma60_mat[t, 1])) or (nav_mat[t, 1] >= ma60_mat[t, 1])
            safe_i = 1 if rate_up else 4

            w_t = np.zeros(5, dtype=np.float64)
            for qi in range(4):
                sc_q = float(trend_sc[t, qi]) if np.isfinite(trend_sc[t, qi]) else 0.0
                above = (not np.isfinite(ma60_mat[t, qi])) or (nav_mat[t, qi] >= ma60_mat[t, qi])
                if qi == 1:
                    mult = 1.0 if above else 0.40
                elif above and sc_q > 0.0:
                    mult = 1.0 + 0.70 * min(1.5, sc_q)
                elif above:
                    mult = 0.90
                else:
                    mult = 0.15 if qi in (0, 3) else 0.35
                w_t[qi] = base_w[qi] * mult
            total_active = float(np.sum(w_t[:4]))
            if total_active > 1.0:
                w_t[:4] /= total_active
            else:
                w_t[safe_i] += 1.0 - total_active
            cur = w_t
        w_tilt[t] = cur
    results["aw_4q_trend_tilted_rp"] = _run_weights(w_tilt)

    # 5. Risk-Budgeted Growth All-Weather (higher bond vol floor = 8.5% to unlock 10-14% CAGR at ~6-8% vol)
    w_rb = np.zeros((n_t, 5), dtype=np.float64)
    cur = np.array([0.25, 0.35, 0.20, 0.20, 0.0], dtype=np.float64)
    for t in range(n_t):
        if t == 0 or rebal[t]:
            v_raw = np.where(np.isfinite(vol60_mat[t]) & (vol60_mat[t] > 0.0), vol60_mat[t], 0.12)
            v_eff = np.array(
                [
                    np.clip(v_raw[0], 0.10, 0.35),
                    np.clip(v_raw[1], 0.085, 0.20),
                    np.clip(v_raw[2], 0.085, 0.30),
                    np.clip(v_raw[3], 0.10, 0.35),
                ]
            )
            inv_v = 1.0 / v_eff
            if not bool(comm_elig[t]):
                inv_v[3] = 0.0
            w_t = np.zeros(5, dtype=np.float64)
            w_t[:4] = inv_v / np.maximum(np.sum(inv_v), 1e-12)
            rate_up = (not np.isfinite(ma60_mat[t, 1])) or (nav_mat[t, 1] >= ma60_mat[t, 1])
            safe_i = 1 if rate_up else 4
            for qi in (0, 3):
                if np.isfinite(ma60_mat[t, qi]) and nav_mat[t, qi] < ma60_mat[t, qi]:
                    freed = 0.80 * w_t[qi]
                    w_t[qi] -= freed
                    w_t[safe_i] += freed
            if np.isfinite(ma60_mat[t, 2]) and nav_mat[t, 2] < ma60_mat[t, 2]:
                freed = 0.50 * w_t[2]
                w_t[2] -= freed
                w_t[safe_i] += freed
            cur = w_t
        w_rb[t] = cur
    results["aw_4q_vol_budget_growth"] = _run_weights(w_rb)

    # 6. Dual Non-Equity Macro (50% 3-quadrant ex-equity RP + 50% domestic_plus_energy momentum shield)
    r_3q, to_3q = results["aw_3q_ex_equity_pure_macro"]
    r_dual = _simulate_blended_portfolio(r_3q, sh_ret_all, mode="ew50", cost_bps=cost_bps)
    results["aw_dual_ex_equity_macro"] = (r_dual, round(0.5 * to_3q + 3.0, 2))

    return results


def _summarize_row(
    rets: np.ndarray,
    eval_dates: pd.DatetimeIndex,
    is_slice: np.ndarray,
    oos_slice: np.ndarray,
    recent_1y_slice: np.ndarray,
    *,
    name: str,
    ann_turnover: float,
    slip20_oos_sharpe: float | None = None,
    ann_days: int = 242,
    extra: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, float]]:
    s = pd.Series(rets, index=eval_dates)
    m_f = compute_perf_summary(s, ann_days)
    m_i = compute_perf_summary(s.iloc[is_slice], ann_days) if np.any(is_slice) else {}
    m_o = compute_perf_summary(s.iloc[oos_slice], ann_days) if np.any(oos_slice) else {}
    m_1 = compute_perf_summary(s.iloc[recent_1y_slice], ann_days)
    yr = {str(k): float(v) for k, v in compute_yearly_returns(s).items()}
    row: dict[str, Any] = {
        "variant": name,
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
        "oos_calmar": m_o.get("Calmar"),
        "rec1y_ret_pct": m_1.get("Total%"),
        "ann_turnover": round(float(ann_turnover), 2),
        "slip20_oos_sharpe": slip20_oos_sharpe,
    }
    if extra:
        row.update(extra)
    return row, yr


def run_trinity_research_lab(
    cfg: SmallCapMLConfig,
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute the Round-2 Trinity Research Lab: Mid-Large ML + All-Weather ETF + Trinity Blends."""
    from myquant.equities.research import run_walkforward_ridge

    t0 = time.time()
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

    open_p = panel_data["open"].astype(np.float64)
    close_p = panel_data["close"].astype(np.float64)
    ret = panel_data["returns"].astype(np.float64)
    traded = panel_data["traded"].astype(bool)
    amt = panel_data["amount"].astype(np.float64)
    board = panel_data["board"]
    ret_a = np.where(traded & np.isfinite(ret), ret, np.nan)

    # 1. Stream hetero archives: train Small-Cap Champion FIRST, free its features, then build Mid-Large 65f
    with np.load(cfg.hetero_path, allow_pickle=True) as zh1, np.load(
        cfg.hetero_extra_path, allow_pickle=True
    ) as zh2:
        univ: CausalUniverseMasks = build_causal_liquid_universe(panel_data, zh1, zh2, all_dates, cfg)

        if verbose:
            print("[Trinity] Step 1/4: Training production Small-Cap ML Champion benchmark...", flush=True)
        X_sc = build_packed_smallcap_features(
            panel_data,
            zh1,
            zh2,
            univ.base_liquid,
            univ.smallcap_pool,
            univ.pv_mv,
            feature_set=cfg.feature_set,
        )
        raw_sc = {h: build_open_to_open_target(open_p, traded, univ.limit_up_open, h) for h in cfg.horizons}
        bind_sc = {
            h: build_beta_ind_residual_target(raw_sc[h], ret, traded, univ.smallcap_pool, ind_codes, n_ind)
            for h in cfg.horizons
        }
        del raw_sc
        champ_cfg = replace(cfg, n_seeds=2 if n_t >= 400 else cfg.n_seeds)
        ens_sc = train_smallcap_ml_ensemble(
            X_sc,
            univ.smallcap_pool,
            bind_sc,
            univ.vol_20,
            all_dates,
            champ_cfg,
            predict_start_idx=0,
            verbose=False,
        )
        sc_champ_score = ens_sc["probit_ensemble"]
        del X_sc, bind_sc, ens_sc
        gc.collect()
        if verbose:
            print(f"[Trinity] Small-Cap Champion score ready ({time.time() - t0:.1f}s)", flush=True)

        # Build 65-feature Mid-Large Cap packed feature matrix (strictly mv_rank >= 0.50 -> 0% overlap with small-cap)
        midlarge_pool = univ.base_liquid & (univ.mv_rank >= 0.50)
        top35_pool = univ.base_liquid & (univ.mv_rank >= 0.65)
        if verbose:
            print("[Trinity] Step 2/4: Building 65-feature institutional Mid-Large Cap matrix...", flush=True)
        X_ml65 = build_midlarge_65f_packed_features(
            panel_data,
            zh1,
            zh2,
            univ.base_liquid,
            midlarge_pool,
            univ.pv_mv,
            ind_codes,
            n_ind,
        )
        if verbose:
            print(
                f"[Trinity] Mid-Large 65f matrix ready: shape={X_ml65.shape}, "
                f"RAM={X_ml65.nbytes / 1e9:.2f} GB ({time.time() - t0:.1f}s)",
                flush=True,
            )

    clean_entry = univ.base_liquid & (~univ.limit_up) & (~univ.yjyg_landmine)
    midlarge_tradable = midlarge_pool & clean_entry
    top35_tradable = top35_pool & clean_entry

    panel_eval = cache_to_market_panel(
        panel_data,
        idx_slice=eval_mask,
        causal_limits=(univ.limit_up, univ.limit_down, univ.limit_up_open, univ.limit_down_open),
    )
    sh_ret_all, _, _ = build_macro_shield(all_dates, cfg)
    sh_ret_eval = sh_ret_all[eval_mask]
    ret_tr_etf, ret_oo_etf, _nav_etf, _prem_etf, elig_etf = load_macro_etf_panel(all_dates, etf_dir=cfg.macro_etf_dir)
    ret_exec_etf = ret_oo_etf if cfg.shield_exec == "market_open" else ret_tr_etf
    bench_rets = _extract_benchmark_returns(panel_data, ret_a, univ.base_liquid, univ.mv_rank, board)

    # Simulate production Small-Cap ML Champion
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
    in_bear_sc = compute_bear_regime(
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
        in_bear_sc,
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
    m20_c = (
        compute_perf_summary(pd.Series(champ_ret_20, index=eval_dates).iloc[oos_slice], cfg.trading_days_per_year)
        if np.any(oos_slice)
        else {}
    )
    champ_active_eval = np.sum(w_champ[eval_mask], axis=1) > 0.05
    del w_champ_raw, w_champ, sc_champ_score, sc_sm
    gc.collect()

    # Mid-large regime signals (NO April blackout, NO frozen-liquidity exit!)
    ml_soft_scale = _compute_mild_trend_scale(ret_a, midlarge_pool, fast_ma=60, slow_ma=120, bear_scale=0.50)
    ml_bear_mask = compute_midlarge_bear_regime(close_p, ret, traded, midlarge_pool, univ.limit_down)
    ml_effective_bear = ml_bear_mask & (~bear_fe)

    def _eval_midlarge_score(
        score_mat: np.ndarray,
        spec: MidLargePortfolioSpec,
        *,
        run_20bps: bool = True,
    ) -> tuple[dict[str, Any], dict[str, float], np.ndarray, np.ndarray]:
        t_mask = top35_tradable if spec.universe_mv_floor >= 0.60 else midlarge_tradable
        sc_s = rolling_mean(score_mat, spec.score_smooth_days, min_p=1) if spec.score_smooth_days > 1 else score_mat
        w_raw = build_buffered_topk_weights(
            sc_s,
            t_mask,
            sw_l1,
            top_k=spec.top_k,
            sell_buffer_k=spec.sell_buffer_k,
            max_ind_weight=spec.max_ind_weight,
            min_hold_days=spec.min_hold_days,
            check_every=spec.check_every,
        )
        if spec.weighting == "inv_vol":
            w_raw = _apply_inv_vol_weights(w_raw, univ.vol_20, ann_days=cfg.trading_days_per_year)
        if spec.regime_mode == "soft_ma_half":
            w_eff = w_raw * ml_soft_scale[:, None]
        elif spec.regime_mode == "ml_bear_shield":
            w_eff = np.where(ml_effective_bear[:, None], 0.0, w_raw)
        else:
            w_eff = w_raw

        tot_r, _, _, ann_to = _simulate_equity_sleeve(
            panel_eval, w_eff[eval_mask], sh_ret_eval, cfg, name=spec.name, slippage_bps=cfg.slippage_bps
        )
        slip20_sh: float | None = None
        tot_r20 = tot_r
        if run_20bps:
            tot_r20, _, _, _ = _simulate_equity_sleeve(
                panel_eval, w_eff[eval_mask], sh_ret_eval, cfg, name=f"{spec.name}__20bps", slippage_bps=20.0
            )
            m20 = (
                compute_perf_summary(pd.Series(tot_r20, index=eval_dates).iloc[oos_slice], cfg.trading_days_per_year)
                if np.any(oos_slice)
                else {}
            )
            slip20_sh = m20.get("Sharpe")
        row, yr = _summarize_row(
            tot_r,
            eval_dates,
            is_slice,
            oos_slice,
            recent_1y_slice,
            name=spec.name,
            ann_turnover=ann_to,
            slip20_oos_sharpe=slip20_sh,
            ann_days=cfg.trading_days_per_year,
            extra={
                "corr_champ_oos": _safe_corr(champ_ret, tot_r, oos_slice),
                "april_ann_pct": _subset_ann_return_pct(tot_r, is_april_eval, cfg.trading_days_per_year),
            },
        )
        return row, yr, tot_r, tot_r20

    # 2. Train Mid-Large Cap ML Model Showdown (5 candidates reusing X_ml65)
    if verbose:
        print("[Trinity] Step 3/4: Training 5 Mid-Large Cap ML architectures...", flush=True)

    long_h = (20, 40, 60) if n_t >= 350 else (10, 20)
    long_hw = (0.30, 0.40, 0.30) if len(long_h) == 3 else (0.50, 0.50)
    fast_h = (10, 20, 40) if n_t >= 350 else (5, 10)
    fast_hw = (0.30, 0.40, 0.30) if len(fast_h) == 3 else (0.50, 0.50)
    min_tr_end = 160 if n_t >= 350 else max(45, n_t // 4)
    min_d_obs = 60 if n_s >= 300 else 15
    min_grps = 10 if n_t >= 350 else 4
    tr_win = 480 if n_t >= 600 else min(240, max(120, n_t // 2))
    min_leaf = 300 if n_s >= 300 else 25
    n_seeds_ml = 2 if n_t >= 400 else 1

    all_h_needed = sorted(set(long_h) | set(fast_h))
    raw_ml_t = {h: build_open_to_open_target(open_p, traded, univ.limit_up_open, h) for h in all_h_needed}
    bind_ml_long = {
        h: build_beta_ind_residual_target(
            raw_ml_t[h], ret, traded, midlarge_pool, ind_codes, n_ind, min_pool_obs=min_d_obs
        )
        for h in long_h
    }
    bind_ml_fast = {
        h: (
            bind_ml_long[h]
            if h in bind_ml_long
            else build_beta_ind_residual_target(
                raw_ml_t[h], ret, traded, midlarge_pool, ind_codes, n_ind, min_pool_obs=min_d_obs
            )
        )
        for h in fast_h
    }
    bind_top35_long = {
        h: build_beta_ind_residual_target(
            raw_ml_t[h], ret, traded, top35_pool, ind_codes, n_ind, min_pool_obs=max(10, min_d_obs // 2)
        )
        for h in long_h
    }
    del raw_ml_t

    def _train_three_tree(
        pool_m: np.ndarray,
        tgts: dict[int, np.ndarray],
        horizons: tuple[int, ...],
        h_weights: tuple[float, ...],
        *,
        refit_months: int,
        tag: str,
        seeds: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        p_lgb = run_walkforward_gbdt(
            X_ml65,
            pool_m,
            pool_m,
            tgts,
            univ.vol_20,
            all_dates,
            objs=("huber_raw", "l2_raw", "l2_shp"),
            refit_months=refit_months,
            train_window=tr_win,
            half_life=240.0,
            max_depth=3,
            num_leaves=8,
            min_data_in_leaf=min_leaf,
            feature_fraction=0.45,
            lambda_l2=250.0,
            n_rounds=90,
            n_seeds=seeds,
            extra_trees=False,
            num_threads=cfg.num_threads,
            min_train_end=min_tr_end,
            min_daily_obs=min_d_obs if pool_m is midlarge_pool else max(10, min_d_obs // 2),
            min_groups=min_grps,
            tag=f"{tag}_lgbm",
            verbose=False,
        )
        sc_lgb = combine_gbdt_horizons(p_lgb, pool_m, horizons=horizons, horizon_weights=h_weights)
        del p_lgb

        p_et = run_walkforward_gbdt(
            X_ml65,
            pool_m,
            pool_m,
            tgts,
            univ.vol_20,
            all_dates,
            objs=("huber_raw", "l2_raw", "l2_shp"),
            refit_months=refit_months,
            train_window=tr_win,
            half_life=240.0,
            max_depth=3,
            num_leaves=10,
            min_data_in_leaf=min_leaf,
            feature_fraction=0.35,
            lambda_l2=300.0,
            n_rounds=100,
            n_seeds=seeds,
            extra_trees=True,
            num_threads=cfg.num_threads,
            min_train_end=min_tr_end,
            min_daily_obs=min_d_obs if pool_m is midlarge_pool else max(10, min_d_obs // 2),
            min_groups=min_grps,
            tag=f"{tag}_et",
            verbose=False,
        )
        sc_et = combine_gbdt_horizons(p_et, pool_m, horizons=horizons, horizon_weights=h_weights)
        del p_et

        p_cls = run_walkforward_asym_binary_gbdt(
            X_ml65,
            pool_m,
            pool_m,
            tgts,
            univ.vol_20,
            all_dates,
            refit_months=refit_months,
            train_window=tr_win,
            half_life=240.0,
            max_depth=3,
            num_leaves=10,
            min_data_in_leaf=min_leaf,
            feature_fraction=0.35,
            lambda_l2=300.0,
            n_rounds=100,
            n_seeds=seeds,
            extra_trees=True,
            num_threads=cfg.num_threads,
            min_train_end=min_tr_end,
            min_daily_obs=min_d_obs if pool_m is midlarge_pool else max(10, min_d_obs // 2),
            min_groups=min_grps,
            tag=f"{tag}_cls",
            verbose=False,
        )
        sc_cls = combine_asymmetric_classifier_horizons(
            p_cls, pool_m, w_bot=0.50, horizons=horizons, horizon_weights=h_weights
        )
        del p_cls
        gc.collect()

        probit_ens = (
            0.35 * probit_rank_score(sc_lgb, pool_m)
            + 0.35 * probit_rank_score(sc_et, pool_m)
            + 0.30 * probit_rank_score(sc_cls, pool_m)
        )
        return probit_ens, sc_et

    model_scores: dict[str, tuple[np.ndarray, float]] = {}

    # Candidate M1 & M2: 65f 3-tree Probit (20/40/60d, quarterly) + single ExtraTrees anchor
    sc_3tree_long, sc_et_only_long = _train_three_tree(
        midlarge_pool, bind_ml_long, long_h, long_hw, refit_months=3, tag="ml65_long", seeds=n_seeds_ml
    )
    model_scores["ml65_single_et_20_40_60"] = (sc_et_only_long, 0.50)
    model_scores["ml65_3tree_probit_20_40_60"] = (sc_3tree_long, 0.50)

    # Candidate M3: 80% 65f 3-tree Probit + 20% 65f weighted Ridge linear anchor
    sc_ridge_long = run_walkforward_ridge(
        X_ml65,
        midlarge_pool,
        midlarge_pool,
        bind_ml_long,
        univ.vol_20,
        all_dates,
        horizons=long_h,
        horizon_weights=long_hw,
        refit_months=3,
        train_window=tr_win,
        half_life=240.0,
        alpha=8000.0,
        min_train_end=min_tr_end,
        min_daily_obs=min_d_obs,
        min_groups=min_grps,
    )
    model_scores["ml65_4model_plus_ridge_20_40_60"] = (
        0.80 * probit_rank_score(sc_3tree_long, midlarge_pool)
        + 0.20 * probit_rank_score(sc_ridge_long, midlarge_pool),
        0.50,
    )
    del sc_ridge_long

    # Candidate M4: 65f 3-tree Probit on faster (10/20/40d) horizons (bi-monthly refit)
    sc_3tree_fast, _ = _train_three_tree(
        midlarge_pool, bind_ml_fast, fast_h, fast_hw, refit_months=2, tag="ml65_fast", seeds=1
    )
    model_scores["ml65_3tree_probit_10_20_40"] = (sc_3tree_fast, 0.50)

    # Candidate M5: Pure Blue-Chip Top-35% (mv_rank >= 0.65) 65f 3-tree Probit (20/40/60d)
    sc_top35, _ = _train_three_tree(
        top35_pool, bind_top35_long, long_h, long_hw, refit_months=3, tag="top35_long", seeds=1
    )
    model_scores["top35_bluechip_3tree_20_40_60"] = (sc_top35, 0.65)

    del X_ml65, bind_ml_long, bind_ml_fast, bind_top35_long
    gc.collect()

    # Evaluate all 5 Mid-Large ML model candidates under unified soft_ma_half Top-25 benchmark
    ml_model_rows: list[dict[str, Any]] = []
    ml_model_rets: dict[str, np.ndarray] = {}
    for m_name, (sc_mat, mv_fl) in model_scores.items():
        bench_spec = MidLargePortfolioSpec(
            name=m_name,
            description="",
            regime_mode="soft_ma_half",
            universe_mv_floor=mv_fl,
        )
        row, _yr, r_8, _r_20 = _eval_midlarge_score(sc_mat, bench_spec, run_20bps=True)
        ml_model_rows.append(row)
        ml_model_rets[m_name] = r_8
        if verbose:
            print(
                f"  [MidLarge Model] {m_name:<34s} | IS Sh={row['is_sharpe']} | "
                f"OOS Sh={row['oos_sharpe']} | OOS MDD={row['oos_mdd_pct']}% | TO={row['ann_turnover']}x",
                flush=True,
            )

    # Strict zero-OOS-peeking selection: pick Mid-Large model winner strictly by In-Sample Sharpe
    best_ml_model = max(
        ml_model_rows,
        key=lambda r: float(r["is_sharpe"]) if r.get("is_sharpe") is not None else -1e9,
    )["variant"]
    best_ml_score, best_ml_mv_floor = model_scores[best_ml_model]

    # Run 5 Mid-Large Portfolio & Regime Ablations on the IS-selected Mid-Large winner
    ml_ablation_rows: list[dict[str, Any]] = []
    ml_ablation_rets: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    ml_ablation_yearly: dict[str, dict[str, float]] = {}
    for ab_spec in MIDLARGE_PORTFOLIO_ABLATIONS:
        eff_spec = replace(ab_spec, universe_mv_floor=best_ml_mv_floor)
        row, yr, r_8, r_20 = _eval_midlarge_score(best_ml_score, eff_spec, run_20bps=True)
        ml_ablation_rows.append(row)
        ml_ablation_rets[ab_spec.name] = (r_8, r_20)
        ml_ablation_yearly[ab_spec.name] = yr
        if verbose:
            print(
                f"  [MidLarge Abl]   {ab_spec.name:<34s} | IS Sh={row['is_sharpe']} | "
                f"OOS Sh={row['oos_sharpe']} | OOS MDD={row['oos_mdd_pct']}% | TO={row['ann_turnover']}x",
                flush=True,
            )

    best_ml_ablation = max(
        ml_ablation_rows,
        key=lambda r: float(r["is_sharpe"]) if r.get("is_sharpe") is not None else -1e9,
    )["variant"]
    best_ml_ret, best_ml_ret20 = ml_ablation_rets[best_ml_ablation]

    # 3. Run 6 Domestic All-Weather ETF Variants (5 bps normal + 20 bps stress)
    if verbose:
        print("[Trinity] Step 4/4: Running 6 Domestic All-Weather ETF variants & Trinity blends...", flush=True)
    aw_5 = simulate_domestic_allweather_variants(
        all_dates, bench_rets, ret_tr_etf, ret_exec_etf, elig_etf, sh_ret_all, cost_bps=5.0, eval_mask=eval_mask
    )
    aw_20 = simulate_domestic_allweather_variants(
        all_dates, bench_rets, ret_tr_etf, ret_exec_etf, elig_etf, sh_ret_all, cost_bps=20.0, eval_mask=eval_mask
    )
    aw_rows: list[dict[str, Any]] = []
    aw_eval_rets: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    aw_yearly: dict[str, dict[str, float]] = {}
    for aw_name, (r_all5, to5) in aw_5.items():
        r_e5 = r_all5[eval_mask]
        r_e20 = aw_20[aw_name][0][eval_mask]
        m20_a = (
            compute_perf_summary(pd.Series(r_e20, index=eval_dates).iloc[oos_slice], cfg.trading_days_per_year)
            if np.any(oos_slice)
            else {}
        )
        row, yr = _summarize_row(
            r_e5,
            eval_dates,
            is_slice,
            oos_slice,
            recent_1y_slice,
            name=aw_name,
            ann_turnover=to5,
            slip20_oos_sharpe=m20_a.get("Sharpe"),
            ann_days=cfg.trading_days_per_year,
            extra={
                "corr_sc_oos": _safe_corr(champ_ret, r_e5, oos_slice),
                "corr_ml_oos": _safe_corr(best_ml_ret, r_e5, oos_slice),
            },
        )
        aw_rows.append(row)
        aw_eval_rets[aw_name] = (r_e5, r_e20)
        aw_yearly[aw_name] = yr
        if verbose:
            print(
                f"  [AllWeather]     {aw_name:<34s} | IS Sh={row['is_sharpe']} | "
                f"OOS Sh={row['oos_sharpe']} | OOS MDD={row['oos_mdd_pct']}% | CorrSC={row['corr_sc_oos']}",
                flush=True,
            )

    # Strict zero-OOS-peeking selection: pick All-Weather winner strictly by In-Sample Sharpe
    best_aw_name = max(
        aw_rows,
        key=lambda r: float(r["is_sharpe"]) if r.get("is_sharpe") is not None else -1e9,
    )["variant"]
    best_aw_ret, best_aw_ret20 = aw_eval_rets[best_aw_name]
    ex_eq_ret, ex_eq_ret20 = aw_eval_rets["aw_3q_ex_equity_pure_macro"]

    # 4. Trinity Multi-Sleeve Portfolio Allocation Matrix (10 practical allocations)
    sleeve_map_8 = {
        "sc": champ_ret,
        "ml": best_ml_ret,
        "aw": best_aw_ret,
        "ex_eq": ex_eq_ret,
    }
    sleeve_map_20 = {
        "sc": champ_ret_20,
        "ml": best_ml_ret20,
        "aw": best_aw_ret20,
        "ex_eq": ex_eq_ret20,
    }

    trinity_defs: list[tuple[str, list[str], list[float] | None]] = [
        ("100%_smallcap_champion", ["sc"], [1.0]),
        (f"100%_midlarge ({best_ml_ablation})", ["ml"], [1.0]),
        (f"100%_allweather ({best_aw_name})", ["aw"], [1.0]),
        ("dual_eq_70sc_30ml", ["sc", "ml"], [0.70, 0.30]),
        ("dual_eq_50sc_50ml", ["sc", "ml"], [0.50, 0.50]),
        ("sc60_aw40_ballast", ["sc", "aw"], [0.60, 0.40]),
        ("trinity_50sc_25ml_25aw", ["sc", "ml", "aw"], [0.50, 0.25, 0.25]),
        ("trinity_40sc_30ml_30aw", ["sc", "ml", "aw"], [0.40, 0.30, 0.30]),
        ("trinity_34sc_33ml_33aw", ["sc", "ml", "aw"], [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]),
        ("trinity_50sc_25ml_25exeq_macro", ["sc", "ml", "ex_eq"], [0.50, 0.25, 0.25]),
        ("trinity_vol_parity_60d", ["sc", "ml", "aw"], None),
    ]

    trinity_rows: list[dict[str, Any]] = []
    trinity_yearly: list[dict[str, Any]] = []
    for t_name, sl_keys, fw in trinity_defs:
        if len(sl_keys) == 1:
            r8 = sleeve_map_8[sl_keys[0]]
            r20 = sleeve_map_20[sl_keys[0]]
        else:
            r8_opt = _simulate_multi_sleeve_vol_parity(sleeve_map_8, sl_keys, fixed_weights=fw, cost_bps=5.0)
            r20_opt = _simulate_multi_sleeve_vol_parity(sleeve_map_20, sl_keys, fixed_weights=fw, cost_bps=5.0)
            assert r8_opt is not None and r20_opt is not None
            r8, r20 = r8_opt, r20_opt

        m20_t = (
            compute_perf_summary(pd.Series(r20, index=eval_dates).iloc[oos_slice], cfg.trading_days_per_year)
            if np.any(oos_slice)
            else {}
        )
        row, yr = _summarize_row(
            r8,
            eval_dates,
            is_slice,
            oos_slice,
            recent_1y_slice,
            name=t_name,
            ann_turnover=0.0,
            slip20_oos_sharpe=m20_t.get("Sharpe"),
            ann_days=cfg.trading_days_per_year,
        )
        trinity_rows.append(row)
        trinity_yearly.append({"portfolio": t_name, **yr})

    # Pillar OOS & Full correlation diagnostics
    pillar_names = [
        ("SmallCap_Champ", champ_ret),
        ("MidLarge_Best", best_ml_ret),
        ("AllWeather_Best", best_aw_ret),
        ("ExEq_PureMacro", ex_eq_ret),
    ]
    pillar_corr_rows: list[dict[str, Any]] = []
    for p_i, r_i in pillar_names:
        c_row: dict[str, Any] = {"pillar": p_i}
        for p_j, r_j in pillar_names:
            c_row[p_j] = _safe_corr(r_i, r_j, oos_slice if np.any(oos_slice) else None)
        pillar_corr_rows.append(c_row)

    elapsed = round(time.time() - t0, 1)
    if verbose:
        print(f"[Trinity] Lab completed in {elapsed:.1f}s.", flush=True)

    return {
        "meta": {
            "elapsed_sec": elapsed,
            "is_selected_midlarge_model": best_ml_model,
            "is_selected_midlarge_ablation": best_ml_ablation,
            "is_selected_allweather": best_aw_name,
            "champ_ann_turnover": round(float(champ_to), 2),
            "champ_slip20_oos_sharpe": m20_c.get("Sharpe"),
            "champ_shield_days_pct": round(float(np.mean(~champ_active_eval) * 100.0), 1),
        },
        "midlarge_model_showdown": ml_model_rows,
        "midlarge_portfolio_ablations": ml_ablation_rows,
        "allweather_variants": aw_rows,
        "trinity_allocations": trinity_rows,
        "trinity_yearly_returns": trinity_yearly,
        "pillar_oos_correlation": pillar_corr_rows,
    }
