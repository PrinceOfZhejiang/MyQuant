"""Round-3 Full-Throttle Dynamic Relay & Off-Day Forensic Audit Lab.

Preserves 100% allocation to the production Small-Cap ML Champion whenever small-cap is active,
and systematically upgrades the ~50% idle/shield days through:
1. Forensic regime breakdown of all small-cap off-days (`APRIL_SHIELD`, `FROZEN_LIQ_SHIELD`,
   `BEAR_STYLE_DIVERGENCE`, `BEAR_SYSTEMIC_BOTH`) comparing pure cash (511880), old shield,
   3-quadrant pure macro All-Weather, and Mid-Large Cap ExtraTrees.
2. Unified single-portfolio A-share execution (`simulate_exposures` at 8 bps and 20 bps slippage)
   for 12 shield-upgrade and full-throttle dynamic equity-relay architectures, accounting for
   100% of real SC<->ML switching stamp duty, slippage, and price-limit locks.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import gc
import time
from typing import Any, Literal

import numpy as np
import pandas as pd

from myquant.core.utils import ensure_utc
from myquant.equities.alternative_strategies import (
    ALT_PANEL_KEYS,
    _friday_rebal_mask,
    _simulate_blended_portfolio,
    _simulate_equity_sleeve,
    _subset_ann_return_pct,
)
from myquant.equities.config import SmallCapMLConfig
from myquant.equities.features import build_packed_smallcap_features, rolling_mean, rolling_std, safe_row_mean
from myquant.equities.macro_shield import (
    build_macro_shield,
    compute_bear_regime,
    compute_liquidity_regime_signals,
    load_macro_etf_panel,
)
from myquant.equities.models import (
    build_beta_ind_residual_target,
    build_open_to_open_target,
    combine_gbdt_horizons,
    run_walkforward_gbdt,
    train_smallcap_ml_ensemble,
)
from myquant.equities.strategy import (
    build_buffered_topk_weights,
    cache_to_market_panel,
    compute_perf_summary,
    compute_yearly_returns,
    count_weekly_orders,
)
from myquant.equities.trinity_research import (
    build_midlarge_65f_packed_features,
    solve_equal_risk_contribution,
)
from myquant.equities.universe import CausalUniverseMasks, build_causal_liquid_universe

RelayMode = Literal[
    "none",
    "april_only",
    "april_plus_frozen",
    "april_plus_style_div",
    "full_adaptive",
    "full_adaptive_half_frozen",
]
ShieldChoice = Literal["old_shield", "pure_cash", "aw_3q_rp", "aw_3q_erc", "blend_aw3q_old"]


@dataclass(frozen=True)
class RelayVariantSpec:
    """Declarative specification for a unified full-throttle relay or shield-upgrade variant."""

    name: str
    group: str
    description: str
    relay_mode: RelayMode = "none"
    shield_choice: ShieldChoice = "old_shield"
    use_top35_relay: bool = False
    ml_dwell_days: int = 5


RELAY_VARIANT_SPECS: tuple[RelayVariantSpec, ...] = (
    # Group A: Shield-Only Upgrades (zero extra equity switching)
    RelayVariantSpec(
        name="01_prod_baseline_old_shield",
        group="A_shield_upgrade",
        description="Production Scheme B: 100% Small-Cap when ON, domestic_plus_energy weekly shield when OFF.",
        relay_mode="none",
        shield_choice="old_shield",
    ),
    RelayVariantSpec(
        name="02_pure_cash_money_market",
        group="A_shield_upgrade",
        description="100% Small-Cap when ON, pure money-market ETF (511880.SH) when OFF.",
        relay_mode="none",
        shield_choice="pure_cash",
    ),
    RelayVariantSpec(
        name="03_shield_aw_3q_pure_macro",
        group="A_shield_upgrade",
        description="100% Small-Cap when ON, 3-quadrant pure macro (Rates/Gold/Comm) RP when OFF.",
        relay_mode="none",
        shield_choice="aw_3q_rp",
    ),
    RelayVariantSpec(
        name="04_shield_aw_3q_erc",
        group="A_shield_upgrade",
        description="100% Small-Cap when ON, 3-quadrant covariance ERC pure macro when OFF.",
        relay_mode="none",
        shield_choice="aw_3q_erc",
    ),
    RelayVariantSpec(
        name="05_shield_blend_aw3q_old",
        group="A_shield_upgrade",
        description="100% Small-Cap when ON, 50% aw_3q_pure_macro + 50% old shield when OFF.",
        relay_mode="none",
        shield_choice="blend_aw3q_old",
    ),
    # Group B: Full-Throttle Dynamic Equity Relay (100% Small-Cap when ON, Mid-Large ET65 relay when OFF)
    RelayVariantSpec(
        name="06_relay_april_only__old_shield",
        group="B_dynamic_relay",
        description="Relay to 100% Mid-Large ET65 strictly in April (if ML>MA120); old shield otherwise.",
        relay_mode="april_only",
        shield_choice="old_shield",
    ),
    RelayVariantSpec(
        name="07_relay_april_only__aw3q",
        group="B_dynamic_relay",
        description="Relay to 100% Mid-Large ET65 strictly in April (if ML>MA120); aw_3q_pure_macro otherwise.",
        relay_mode="april_only",
        shield_choice="aw_3q_rp",
    ),
    RelayVariantSpec(
        name="08_relay_april_frozen__aw3q",
        group="B_dynamic_relay",
        description="Relay to 100% Mid-Large ET65 in April & Frozen-Liquidity (ML>MA60, 5d dwell); aw_3q in bear.",
        relay_mode="april_plus_frozen",
        shield_choice="aw_3q_rp",
        ml_dwell_days=5,
    ),
    RelayVariantSpec(
        name="09_relay_april_stylediv__aw3q",
        group="B_dynamic_relay",
        description="Relay to 100% Mid-Large ET65 in April & SmallCap-only bear (ML>MA60, 5d dwell); aw_3q else.",
        relay_mode="april_plus_style_div",
        shield_choice="aw_3q_rp",
        ml_dwell_days=5,
    ),
    RelayVariantSpec(
        name="10_relay_full_adaptive__aw3q",
        group="B_dynamic_relay",
        description="Full 3-state relay: SC ON->100% SC; SC OFF & ML>MA60->100% ML ET65 (5d dwell); Both OFF->aw_3q.",
        relay_mode="full_adaptive",
        shield_choice="aw_3q_rp",
        ml_dwell_days=5,
    ),
    RelayVariantSpec(
        name="11_relay_full_adaptive_top35__aw3q",
        group="B_dynamic_relay",
        description="Full 3-state relay using pure Blue-Chip Top-35% ET65 as relay engine; Both OFF->aw_3q.",
        relay_mode="full_adaptive",
        shield_choice="aw_3q_rp",
        use_top35_relay=True,
        ml_dwell_days=5,
    ),
    RelayVariantSpec(
        name="12_relay_adaptive_half_frozen__aw3q",
        group="B_dynamic_relay",
        description="3-state relay: April/StyleDiv->100% ML; Frozen-Liq->50% ML+50% aw_3q; Systemic Bear->100% aw_3q.",
        relay_mode="full_adaptive_half_frozen",
        shield_choice="aw_3q_rp",
        ml_dwell_days=5,
    ),
)


def simulate_pure_macro_shields(
    dates: pd.DatetimeIndex,
    ret_tr: pd.DataFrame,
    ret_exec: pd.DataFrame,
    elig_df: pd.DataFrame,
    old_shield_ret: np.ndarray,
    *,
    cost_bps: float = 5.0,
) -> dict[str, np.ndarray]:
    """Build strictly causal daily return series for all 5 zero-equity defensive shields."""
    n_t = len(dates)
    rebal = _friday_rebal_mask(dates)

    cash_ex = ret_exec["511880.SH"].to_numpy(dtype=np.float64)
    b10_sig = ret_tr["511260.SH"].to_numpy(dtype=np.float64)
    b10_ex = ret_exec["511260.SH"].to_numpy(dtype=np.float64)
    b30_sig = ret_tr["511090.SH"].to_numpy(dtype=np.float64)
    b30_ex = ret_exec["511090.SH"].to_numpy(dtype=np.float64)
    b30_ok = elig_df["511090.SH"].to_numpy(dtype=bool)
    q_rate_sig = np.where(b30_ok, 0.5 * b10_sig + 0.5 * b30_sig, b10_sig)
    q_rate_ex = np.where(b30_ok, 0.5 * b10_ex + 0.5 * b30_ex, b10_ex)

    q_gold_sig = ret_tr["518880.SH"].to_numpy(dtype=np.float64)
    q_gold_ex = ret_exec["518880.SH"].to_numpy(dtype=np.float64)

    comm_codes = ["159985.SZ", "159980.SZ", "159981.SZ"]
    c_sig_m = np.column_stack([ret_tr[c].to_numpy(dtype=np.float64) for c in comm_codes])
    c_ex_m = np.column_stack([ret_exec[c].to_numpy(dtype=np.float64) for c in comm_codes])
    c_ok_m = np.column_stack([elig_df[c].to_numpy(dtype=bool) for c in comm_codes])
    c_cnt = np.sum(c_ok_m, axis=1)
    q_comm_sig = np.where(c_cnt > 0, np.sum(np.where(c_ok_m, c_sig_m, 0.0), axis=1) / np.maximum(c_cnt, 1), 0.0)
    q_comm_ex = np.where(c_cnt > 0, np.sum(np.where(c_ok_m, c_ex_m, 0.0), axis=1) / np.maximum(c_cnt, 1), cash_ex)
    comm_elig = c_cnt > 0

    sig_3q = np.column_stack([q_rate_sig, q_gold_sig, q_comm_sig])
    ex_4 = np.column_stack([q_rate_ex, q_gold_ex, q_comm_ex, cash_ex])
    nav_3q = np.cumprod(1.0 + sig_3q, axis=0)
    ma60_3q = rolling_mean(nav_3q, 60, min_p=25)
    vol60_3q = rolling_std(sig_3q, 60, min_p=20) * np.sqrt(242.0)

    def _run_4(w_sig: np.ndarray) -> np.ndarray:
        w_exec = np.vstack([np.zeros((1, 4)), w_sig[:-1]])
        w_prev = np.vstack([np.zeros((1, 4)), w_exec[:-1]])
        tn = np.sum(np.abs(w_exec - w_prev), axis=1)
        return np.sum(w_exec * ex_4, axis=1) - tn * (cost_bps / 1e4)

    # 3-quadrant Inverse-Vol Risk Parity (0% equities)
    w_rp = np.zeros((n_t, 4), dtype=np.float64)
    cur = np.array([0.60, 0.25, 0.15, 0.0], dtype=np.float64)
    for t in range(n_t):
        if t == 0 or rebal[t]:
            vols = np.clip(np.where(np.isfinite(vol60_3q[t]) & (vol60_3q[t] > 0.0), vol60_3q[t], 0.12), 0.04, 0.35)
            inv_v = np.array([1.0 / vols[0], 1.0 / vols[1], (1.0 / vols[2]) if bool(comm_elig[t]) else 0.0])
            w_t = np.zeros(4, dtype=np.float64)
            w_t[:3] = inv_v / np.maximum(np.sum(inv_v), 1e-12)
            rate_up = (not np.isfinite(ma60_3q[t, 0])) or (nav_3q[t, 0] >= ma60_3q[t, 0])
            safe_i = 0 if rate_up else 3
            if np.isfinite(ma60_3q[t, 2]) and nav_3q[t, 2] < ma60_3q[t, 2]:
                freed = 0.75 * w_t[2]
                w_t[2] -= freed
                w_t[safe_i] += freed
            if np.isfinite(ma60_3q[t, 1]) and nav_3q[t, 1] < ma60_3q[t, 1]:
                freed = 0.50 * w_t[1]
                w_t[1] -= freed
                w_t[safe_i] += freed
            cur = w_t
        w_rp[t] = cur
    r_aw_rp = _run_4(w_rp)

    # 3-quadrant Covariance Equal-Risk-Contribution (0% equities)
    w_erc = np.zeros((n_t, 4), dtype=np.float64)
    cur = np.array([0.60, 0.25, 0.15, 0.0], dtype=np.float64)
    for t in range(n_t):
        if t == 0 or rebal[t]:
            w_t = np.zeros(4, dtype=np.float64)
            if t >= 30:
                win = sig_3q[max(0, t - 60) : t + 1]
                act = [0, 1, 2] if bool(comm_elig[t]) else [0, 1]
                sub_cov = np.cov(win[:, act], rowvar=False) * 242.0
                d_orig = np.sqrt(np.maximum(np.diag(sub_cov), 1e-8))
                d_fl = np.maximum(d_orig, 0.045)
                sc_d = d_fl / d_orig
                sub_cov = sub_cov * np.outer(sc_d, sc_d)
                w_sub = solve_equal_risk_contribution(sub_cov)
                for pos, qi in enumerate(act):
                    w_t[qi] = float(w_sub[pos])
            else:
                w_t[:3] = np.array([0.60, 0.25, 0.15])
            rate_up = (not np.isfinite(ma60_3q[t, 0])) or (nav_3q[t, 0] >= ma60_3q[t, 0])
            safe_i = 0 if rate_up else 3
            if np.isfinite(ma60_3q[t, 2]) and nav_3q[t, 2] < ma60_3q[t, 2]:
                freed = 0.75 * w_t[2]
                w_t[2] -= freed
                w_t[safe_i] += freed
            if np.isfinite(ma60_3q[t, 1]) and nav_3q[t, 1] < ma60_3q[t, 1]:
                freed = 0.50 * w_t[1]
                w_t[1] -= freed
                w_t[safe_i] += freed
            cur = w_t
        w_erc[t] = cur
    r_aw_erc = _run_4(w_erc)

    r_blend = _simulate_blended_portfolio(r_aw_rp, old_shield_ret, mode="ew50", cost_bps=cost_bps)
    return {
        "old_shield": old_shield_ret.copy(),
        "pure_cash": cash_ex.copy(),
        "aw_3q_rp": r_aw_rp,
        "aw_3q_erc": r_aw_erc,
        "blend_aw3q_old": r_blend,
    }


def build_relay_state_and_weights(
    w_sc: np.ndarray,
    w_ml: np.ndarray,
    sc_active: np.ndarray,
    is_april: np.ndarray,
    is_bear_eff: np.ndarray,
    is_frozen_eff: np.ndarray,
    ml_above_ma60: np.ndarray,
    ml_above_ma120: np.ndarray,
    *,
    relay_mode: RelayMode,
    ml_dwell_days: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal unified `(T, N)` equity weights and `(sc_scale, ml_scale)` series.

    Whenever `sc_active[t]` is True, 100% weight goes immediately to `w_sc[t]` (zero dilution).
    When `sc_active[t]` is False, routes capital causally to `w_ml[t]` (with dwell hysteresis on
    non-April transitions) or 0.0 (idle cash -> macro shield) according to `relay_mode`.
    """
    n_t, n_s = w_sc.shape
    sc_scale = np.zeros(n_t, dtype=np.float64)
    ml_scale = np.zeros(n_t, dtype=np.float64)

    in_ml_relay = False
    ml_dwell = 0

    for t in range(n_t):
        if bool(sc_active[t]):
            sc_scale[t] = 1.0
            ml_scale[t] = 0.0
            in_ml_relay = False
            ml_dwell = 0
            continue

        if relay_mode == "none":
            in_ml_relay = False
            ml_dwell = 0
            continue

        apr = bool(is_april[t])
        bear = bool(is_bear_eff[t])
        frz = bool(is_frozen_eff[t]) and (not apr) and (not bear)
        bear_non_apr = bear and (not apr)
        ml_60 = bool(ml_above_ma60[t])
        ml_120 = bool(ml_above_ma120[t])

        if relay_mode == "april_only":
            want_ml = apr and ml_120
            ml_scale[t] = 1.0 if want_ml else 0.0
            in_ml_relay = want_ml
            continue

        if relay_mode == "april_plus_frozen":
            if apr:
                in_ml_relay = ml_120
                ml_dwell = ml_dwell_days
            else:
                want_ml = frz and ml_60
                if want_ml and (not in_ml_relay):
                    in_ml_relay = True
                    ml_dwell = 1
                elif in_ml_relay:
                    if (not want_ml) and (ml_dwell >= ml_dwell_days or bear):
                        in_ml_relay = False
                        ml_dwell = 0
                    else:
                        ml_dwell += 1
            ml_scale[t] = 1.0 if in_ml_relay else 0.0
            continue

        if relay_mode == "april_plus_style_div":
            if apr:
                in_ml_relay = ml_120
                ml_dwell = ml_dwell_days
            else:
                want_ml = bear_non_apr and ml_60
                if want_ml and (not in_ml_relay):
                    in_ml_relay = True
                    ml_dwell = 1
                elif in_ml_relay:
                    if (not want_ml) and (ml_dwell >= ml_dwell_days):
                        in_ml_relay = False
                        ml_dwell = 0
                    else:
                        ml_dwell += 1
            ml_scale[t] = 1.0 if in_ml_relay else 0.0
            continue

        # full_adaptive or full_adaptive_half_frozen
        if apr:
            in_ml_relay = ml_120
            ml_dwell = ml_dwell_days
            ml_scale[t] = 1.0 if in_ml_relay else 0.0
            continue

        want_ml = ml_60
        if want_ml and (not in_ml_relay):
            in_ml_relay = True
            ml_dwell = 1
        elif in_ml_relay:
            if (not want_ml) and (ml_dwell >= ml_dwell_days):
                in_ml_relay = False
                ml_dwell = 0
            else:
                ml_dwell += 1

        if in_ml_relay:
            if relay_mode == "full_adaptive_half_frozen" and frz:
                ml_scale[t] = 0.50
            else:
                ml_scale[t] = 1.0
        else:
            ml_scale[t] = 0.0

    w_combined = w_sc * sc_scale[:, None] + w_ml * ml_scale[:, None]
    return w_combined, sc_scale, ml_scale


def audit_off_day_regimes(
    is_april_eval: np.ndarray,
    bear_eff_eval: np.ndarray,
    frozen_eff_eval: np.ndarray,
    sc_active_eval: np.ndarray,
    ml_above_ma60_eval: np.ndarray,
    series_map: dict[str, np.ndarray],
    ann_days: int = 242,
) -> list[dict[str, Any]]:
    """Forensic return audit of each mutually-exclusive small-cap off-day bucket."""
    n = len(sc_active_eval)
    off = ~sc_active_eval
    apr_b = off & is_april_eval
    bear_b = off & (~is_april_eval) & bear_eff_eval
    frz_b = off & (~is_april_eval) & (~bear_eff_eval) & frozen_eff_eval
    bear_div = bear_b & ml_above_ma60_eval
    bear_sys = bear_b & (~ml_above_ma60_eval)

    buckets = [
        ("ALL_SC_OFF_DAYS", off),
        ("1_APRIL_SHIELD", apr_b),
        ("2_FROZEN_LIQ_SHIELD", frz_b),
        ("3_BEAR_STYLE_DIVERGENCE (ML>=MA60)", bear_div),
        ("4_BEAR_SYSTEMIC_BOTH (ML<MA60)", bear_sys),
        ("REF_SC_ACTIVE_DAYS", sc_active_eval),
    ]
    rows: list[dict[str, Any]] = []
    for label, mask in buckets:
        days = int(np.sum(mask))
        padded = np.concatenate([[False], mask, [False]])
        starts = np.flatnonzero((~padded[:-1]) & padded[1:])
        ends = np.flatnonzero(padded[:-1] & (~padded[1:]))
        durs = ends - starts
        row: dict[str, Any] = {
            "bucket": label,
            "days": days,
            "share_pct": round(days / float(max(n, 1)) * 100.0, 1),
            "spells": int(len(durs)),
            "med_days": round(float(np.median(durs)), 1) if len(durs) > 0 else 0.0,
        }
        for col_name, r_arr in series_map.items():
            row[col_name] = _subset_ann_return_pct(r_arr, mask, ann_days=ann_days)
        rows.append(row)
    return rows


def run_relay_research_lab(
    cfg: SmallCapMLConfig,
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run Round-3 Full-Throttle Dynamic Relay & Off-Day Audit Lab (unified realistic simulation)."""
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

    open_p = panel_data["open"].astype(np.float64)
    close_p = panel_data["close"].astype(np.float64)
    ret = panel_data["returns"].astype(np.float64)
    traded = panel_data["traded"].astype(bool)
    amt = panel_data["amount"].astype(np.float64)
    ret_a = np.where(traded & np.isfinite(ret), ret, np.nan)

    # 1. Train Production Small-Cap ML Champion FIRST, free its feature matrix, then build Mid-Large 65f
    with np.load(cfg.hetero_path, allow_pickle=True) as zh1, np.load(
        cfg.hetero_extra_path, allow_pickle=True
    ) as zh2:
        univ: CausalUniverseMasks = build_causal_liquid_universe(panel_data, zh1, zh2, all_dates, cfg)

        if verbose:
            print("[RelayLab] Step 1/4: Training production Small-Cap ML Champion...", flush=True)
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
        sc_score = ens_sc["probit_ensemble"]
        del X_sc, bind_sc, ens_sc
        gc.collect()
        if verbose:
            print(f"[RelayLab] Small-Cap score ready ({time.time() - t0:.1f}s)", flush=True)

        midlarge_pool = univ.base_liquid & (univ.mv_rank >= 0.50)
        top35_pool = univ.base_liquid & (univ.mv_rank >= 0.65)
        if verbose:
            print("[RelayLab] Step 2/4: Building 65-feature Mid-Large Cap matrix...", flush=True)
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

    # 2. Train Round-2 winning Mid-Large ExtraTrees engines (20/40/60d quarterly, fast & clean!)
    if verbose:
        print("[RelayLab] Step 3/4: Training Mid-Large ET65 (Top-50% & Top-35%) relay engines...", flush=True)
    long_h = (20, 40, 60) if n_t >= 350 else (10, 20)
    long_hw = (0.30, 0.40, 0.30) if len(long_h) == 3 else (0.50, 0.50)
    min_tr_end = 160 if n_t >= 350 else max(45, n_t // 4)
    min_d_obs = 60 if n_s >= 300 else 15
    min_grps = 10 if n_t >= 350 else 4
    tr_win = 480 if n_t >= 600 else min(240, max(120, n_t // 2))
    min_leaf = 300 if n_s >= 300 else 25
    n_seeds_ml = 2 if n_t >= 400 else 1

    raw_ml = {h: build_open_to_open_target(open_p, traded, univ.limit_up_open, h) for h in long_h}
    bind_ml50 = {
        h: build_beta_ind_residual_target(raw_ml[h], ret, traded, midlarge_pool, ind_codes, n_ind, min_pool_obs=min_d_obs)
        for h in long_h
    }
    bind_ml35 = {
        h: build_beta_ind_residual_target(
            raw_ml[h], ret, traded, top35_pool, ind_codes, n_ind, min_pool_obs=max(10, min_d_obs // 2)
        )
        for h in long_h
    }
    del raw_ml

    p_et50 = run_walkforward_gbdt(
        X_ml65,
        midlarge_pool,
        midlarge_pool,
        bind_ml50,
        univ.vol_20,
        all_dates,
        objs=("huber_raw", "l2_raw", "l2_shp"),
        refit_months=3,
        train_window=tr_win,
        half_life=240.0,
        max_depth=3,
        num_leaves=10,
        min_data_in_leaf=min_leaf,
        feature_fraction=0.35,
        lambda_l2=300.0,
        n_rounds=100,
        n_seeds=n_seeds_ml,
        extra_trees=True,
        num_threads=cfg.num_threads,
        min_train_end=min_tr_end,
        min_daily_obs=min_d_obs,
        min_groups=min_grps,
        tag="relay_ml50_et",
        verbose=False,
    )
    sc_ml50 = combine_gbdt_horizons(p_et50, midlarge_pool, horizons=long_h, horizon_weights=long_hw)
    del p_et50, bind_ml50

    p_et35 = run_walkforward_gbdt(
        X_ml65,
        top35_pool,
        top35_pool,
        bind_ml35,
        univ.vol_20,
        all_dates,
        objs=("huber_raw", "l2_raw", "l2_shp"),
        refit_months=3,
        train_window=tr_win,
        half_life=240.0,
        max_depth=3,
        num_leaves=10,
        min_data_in_leaf=min_leaf,
        feature_fraction=0.35,
        lambda_l2=300.0,
        n_rounds=100,
        n_seeds=n_seeds_ml,
        extra_trees=True,
        num_threads=cfg.num_threads,
        min_train_end=min_tr_end,
        min_daily_obs=max(10, min_d_obs // 2),
        min_groups=min_grps,
        tag="relay_ml35_et",
        verbose=False,
    )
    sc_ml35 = combine_gbdt_horizons(p_et35, top35_pool, horizons=long_h, horizon_weights=long_hw)
    del p_et35, bind_ml35, X_ml65
    gc.collect()
    if verbose:
        print(f"[RelayLab] Mid-Large ET65 relay engines ready ({time.time() - t0:.1f}s)", flush=True)

    # 3. Build base daily target weight matrices for SC, ML50, and ML35 (100% disjoint stock pools!)
    clean_entry = univ.base_liquid & (~univ.limit_up) & (~univ.yjyg_landmine)
    midlarge_tradable = midlarge_pool & clean_entry
    top35_tradable = top35_pool & clean_entry

    sc_sm = rolling_mean(sc_score, cfg.score_smooth_days, min_p=1) if cfg.score_smooth_days > 1 else sc_score
    w_sc_base = build_buffered_topk_weights(
        sc_sm,
        univ.tradable_universe,
        sw_l1,
        top_k=cfg.top_k,
        sell_buffer_k=cfg.sell_buffer_k,
        max_ind_weight=cfg.max_ind_weight,
        min_hold_days=cfg.min_hold_days,
        check_every=cfg.check_every,
    )
    w_ml50_base = build_buffered_topk_weights(
        rolling_mean(sc_ml50, 3, min_p=1),
        midlarge_tradable,
        sw_l1,
        top_k=25,
        sell_buffer_k=90,
        max_ind_weight=0.25,
        min_hold_days=20,
        check_every=5,
    )
    w_ml35_base = build_buffered_topk_weights(
        rolling_mean(sc_ml35, 3, min_p=1),
        top35_tradable,
        sw_l1,
        top_k=25,
        sell_buffer_k=80,
        max_ind_weight=0.25,
        min_hold_days=20,
        check_every=5,
    )
    del sc_score, sc_sm, sc_ml50, sc_ml35

    # Small-Cap production regime signals + Mid-Large trend health signals (all 100% causal)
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
    bear_fe, frozen_eff = compute_liquidity_regime_signals(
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
    bear_eff = in_bear_sc & (~bear_fe)
    sc_active = (~bear_eff) & (~is_april) & (~frozen_eff)

    ml_ew_nav = np.cumprod(1.0 + safe_row_mean(ret_a, midlarge_pool))
    ml_ma60 = pd.Series(ml_ew_nav).rolling(60, min_periods=30).mean().to_numpy(dtype=np.float64)
    ml_ma120 = pd.Series(ml_ew_nav).rolling(120, min_periods=50).mean().to_numpy(dtype=np.float64)
    ml_above_ma60 = (~np.isfinite(ml_ma60)) | (ml_ew_nav >= ml_ma60)
    ml_above_ma120 = (~np.isfinite(ml_ma120)) | (ml_ew_nav >= ml_ma120)

    # Load Macro ETFs & build all 5 defensive shields (at 5 bps normal and 20 bps stress)
    panel_eval = cache_to_market_panel(
        panel_data,
        idx_slice=eval_mask,
        causal_limits=(univ.limit_up, univ.limit_down, univ.limit_up_open, univ.limit_down_open),
    )
    old_sh_all, _, _ = build_macro_shield(all_dates, cfg)
    ret_tr_etf, ret_oo_etf, _nav_etf, _prem_etf, elig_etf = load_macro_etf_panel(all_dates, etf_dir=cfg.macro_etf_dir)
    ret_exec_etf = ret_oo_etf if cfg.shield_exec == "market_open" else ret_tr_etf
    shields_5 = simulate_pure_macro_shields(all_dates, ret_tr_etf, ret_exec_etf, elig_etf, old_sh_all, cost_bps=5.0)
    shields_20 = simulate_pure_macro_shields(all_dates, ret_tr_etf, ret_exec_etf, elig_etf, old_sh_all, cost_bps=20.0)

    # 4. Forensic Off-Day Audit (simulate always-on SC and always-on ML50 for exact comparison on each bucket)
    if verbose:
        print("[RelayLab] Step 4/4: Running off-day forensic audit & 12 unified relay simulations...", flush=True)
    _, sc_always_r, _, _ = _simulate_equity_sleeve(
        panel_eval, w_sc_base[eval_mask], shields_5["old_shield"][eval_mask], cfg, name="sc_always_on", slippage_bps=cfg.slippage_bps, overlay_shield=False
    )
    _, ml50_always_r, _, _ = _simulate_equity_sleeve(
        panel_eval, w_ml50_base[eval_mask], shields_5["old_shield"][eval_mask], cfg, name="ml50_always_on", slippage_bps=cfg.slippage_bps, overlay_shield=False
    )
    # Shift regime masks by +1 day so signal(t-1) aligns exactly with realized next_open return(t)
    def _lag1(mask_1d: np.ndarray) -> np.ndarray:
        return np.concatenate([[False], np.asarray(mask_1d[:-1], dtype=bool)]) if len(mask_1d) > 0 else mask_1d

    off_day_audit = audit_off_day_regimes(
        _lag1(is_april)[eval_mask],
        _lag1(bear_eff)[eval_mask],
        _lag1(frozen_eff)[eval_mask],
        _lag1(sc_active)[eval_mask],
        _lag1(ml_above_ma60)[eval_mask],
        {
            "cash_511880_pct": shields_5["pure_cash"][eval_mask],
            "old_shield_pct": shields_5["old_shield"][eval_mask],
            "aw_3q_rp_pct": shields_5["aw_3q_rp"][eval_mask],
            "aw_3q_erc_pct": shields_5["aw_3q_erc"][eval_mask],
            "ml50_et65_pct": ml50_always_r,
            "sc_always_pct": sc_always_r,
        },
        ann_days=cfg.trading_days_per_year,
    )
    sc_off_realized_eval = ~_lag1(sc_active)[eval_mask]

    # 5. Simulate all 12 unified relay/shield variants (8 bps realistic + 20 bps slippage stress)
    scorecard_rows: list[dict[str, Any]] = []
    yearly_rows: list[dict[str, Any]] = []
    friction_rows: list[dict[str, Any]] = []

    for spec in RELAY_VARIANT_SPECS:
        w_ml_use = w_ml35_base if spec.use_top35_relay else w_ml50_base
        w_comb, sc_sc, ml_sc = build_relay_state_and_weights(
            w_sc_base,
            w_ml_use,
            sc_active,
            is_april,
            bear_eff,
            frozen_eff,
            ml_above_ma60,
            ml_above_ma120,
            relay_mode=spec.relay_mode,
            ml_dwell_days=spec.ml_dwell_days,
        )
        sh_eval_5 = shields_5[spec.shield_choice][eval_mask]
        sh_eval_20 = shields_20[spec.shield_choice][eval_mask]

        tot_r8, _, _, ann_to = _simulate_equity_sleeve(
            panel_eval,
            w_comb[eval_mask],
            sh_eval_5,
            cfg,
            name=spec.name,
            slippage_bps=cfg.slippage_bps,
            overlay_shield=True,
        )
        tot_r20, _, _, _ = _simulate_equity_sleeve(
            panel_eval,
            w_comb[eval_mask],
            sh_eval_20,
            cfg,
            name=f"{spec.name}__20bps",
            slippage_bps=20.0,
            overlay_shield=True,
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

        sc_ev = sc_sc[eval_mask]
        ml_ev = ml_sc[eval_mask]
        state_code = np.where(sc_ev > 0.5, 2, np.where(ml_ev > 0.1, 1, 0))
        n_sw = int(np.sum(state_code[1:] != state_code[:-1])) if len(state_code) > 1 else 0
        ord_wk = round(float(count_weekly_orders(w_comb[eval_mask], (sc_ev + ml_ev) > 0.05)), 1)

        row = {
            "variant": spec.name,
            "group": spec.group,
            "full_cagr_pct": m_f.get("CAGR%"),
            "full_sharpe": m_f.get("Sharpe"),
            "full_mdd_pct": m_f.get("MDD%"),
            "full_calmar": m_f.get("Calmar"),
            "is_cagr_pct": m_i.get("CAGR%"),
            "is_sharpe": m_i.get("Sharpe"),
            "oos_cagr_pct": m_o.get("CAGR%"),
            "oos_sharpe": m_o.get("Sharpe"),
            "oos_mdd_pct": m_o.get("MDD%"),
            "rec1y_ret_pct": m_1.get("Total%"),
            "slip20_full_cagr": m20_f.get("CAGR%"),
            "slip20_oos_sh": m20_o.get("Sharpe"),
        }
        scorecard_rows.append(row)
        yearly_rows.append({"variant": spec.name, **yr})
        friction_rows.append(
            {
                "variant": spec.name,
                "sc_days_pct": round(float(np.mean(sc_ev > 0.5) * 100.0), 1),
                "ml_relay_days_pct": round(float(np.mean(ml_ev > 0.1) * 100.0), 1),
                "shield_days_pct": round(float(np.mean((sc_ev <= 0.5) & (ml_ev <= 0.1)) * 100.0), 1),
                "state_switches": n_sw,
                "ann_turnover": round(float(ann_to), 2),
                "orders_wk": ord_wk,
                "off_day_ann_pct": _subset_ann_return_pct(tot_r8, sc_off_realized_eval, cfg.trading_days_per_year),
                "slip20_cagr_drag": (
                    round(float(m20_f["CAGR%"] - m_f["CAGR%"]), 2)
                    if ("CAGR%" in m20_f and "CAGR%" in m_f)
                    else None
                ),
            }
        )
        if verbose:
            print(
                f"  [Relay] {spec.name:<36s} | Full={row['full_cagr_pct']}% (Sh={row['full_sharpe']}) | "
                f"OOS={row['oos_cagr_pct']}% (Sh={row['oos_sharpe']}, 20bps={row['slip20_oos_sh']}) | "
                f"MDD={row['full_mdd_pct']}% | TO={ann_to:.1f}x",
                flush=True,
            )

    elapsed = round(time.time() - t0, 1)
    if verbose:
        print(f"[RelayLab] Completed 12 unified relay variants in {elapsed:.1f}s.", flush=True)

    return {
        "meta": {
            "n_variants": len(scorecard_rows),
            "elapsed_sec": elapsed,
            "sc_active_days_pct": round(float(np.mean(sc_active[eval_mask]) * 100.0), 1),
            "sc_off_days_pct": round(float(np.mean(~sc_active[eval_mask]) * 100.0), 1),
        },
        "off_day_forensic_audit": off_day_audit,
        "relay_scorecard": scorecard_rows,
        "relay_yearly_returns": yearly_rows,
        "relay_friction_audit": friction_rows,
    }
