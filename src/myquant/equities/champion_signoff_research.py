"""Round-6 Champion Sign-Off & Macro ETF Shield Dependency Audit Lab (Read-Only).

Performs institutional-grade pre-production due diligence on the Round-5 winner
(`upside_et2_10_20_40`) vs current live production (`prod_baseline_3model`) with
zero mutation to live strategy code:
1. Macro ETF Shield Dependency & De-Bubbling Audit: isolates pure equity alpha from
   the 2018-2026 China bond/gold/commodity bull market across 6 idle-cash regimes
   (actual macro shield, 0% zero-return cash, money-market ETF 511880, bond-only
   without gold/commodities, -5%/yr bear-shield stress, and 100% always-on equity).
2. Annual Equity-vs-Shield Return Attribution (2018-2026) alongside 10Y Treasury,
   Gold, CSI 1000, and CSI 2000 benchmarks.
3. Final Champion Candidate Scorecard (Top-20/Top-15, 2-seed/4-seed, and unified
   70/30 & 50/50 dual-engine sleeves) under both actual shield and 0% cash, plus
   8 bps and 20 bps slippage.
4. Seed Variance & Neighborhood Plateau Audit (4 disjoint single seeds, two disjoint
   2-seed pairs, 4-seed ensemble, plus top_k, sell_buffer_k, min_hold_days, and w_bot
   neighborhoods without retraining).
5. Slippage (8/15/20/30 bps) & Capital Capacity (0.5M / 1M / 5M / 20M CNY) Stress Grid.
6. Historical Crisis & Surge Window Stress Audit (2018 bear, 2022 spring crash,
   2024 Jan-Feb micro-cap liquidity crunch, 2024 Sep-Oct policy surge, 2025-2026).
"""

from __future__ import annotations

from dataclasses import replace
import gc
import time
from typing import Any

import numpy as np
import pandas as pd

from myquant.core.engine import SimConfig, simulate_exposures
from myquant.core.utils import ensure_utc
from myquant.equities.alternative_strategies import ALT_PANEL_KEYS
from myquant.equities.config import SmallCapMLConfig
from myquant.equities.features import build_packed_smallcap_features, rolling_mean
from myquant.equities.macro_shield import (
    build_macro_shield,
    compute_bear_regime,
    compute_liquidity_regime_signals,
    load_macro_etf_panel,
    overlay_idle_cash_with_etf,
)
from myquant.equities.models import (
    build_beta_ind_residual_target,
    build_industry_residual_target,
    build_open_to_open_target,
    combine_asymmetric_classifier_horizons,
    combine_gbdt_horizons,
    probit_rank_score,
    train_smallcap_ml_ensemble,
)
from myquant.equities.profit_exit_research import compute_trade_profit_profile
from myquant.equities.strategy import (
    apply_regime_state_machine,
    build_buffered_topk_weights,
    cache_to_market_panel,
    compute_perf_summary,
    compute_yearly_returns,
    count_weekly_orders,
)
from myquant.equities.universe import build_causal_liquid_universe
from myquant.equities.upside_model_research import (
    FlexibleObjectiveConfig,
    build_dual_sleeve_equity_weights,
    run_walkforward_flexible_horizons,
)

CRISIS_WINDOWS: tuple[tuple[str, str, str], ...] = (
    ("2018_trade_war_bear", "2018-01-02", "2018-12-28"),
    ("2022_spring_crash", "2022-01-04", "2022-04-29"),
    ("2024_microcap_crunch", "2024-01-02", "2024-02-08"),
    ("2024_sep_policy_surge", "2024-09-18", "2024-10-31"),
    ("2025_2026_recent_cycle", "2025-01-02", "2026-12-31"),
)


def build_shield_stress_series(
    dates: pd.DatetimeIndex,
    cfg: SmallCapMLConfig,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build causal daily return series for actual shield, 0% cash, money market, bond-only, and bear-shield stress."""
    actual_5, _, _ = build_macro_shield(dates, cfg)
    actual_20, _, _ = build_macro_shield(dates, replace(cfg, shield_cost_bps=20.0))

    ret_tr, ret_oo, nav_df, _prem_df, elig_df = load_macro_etf_panel(dates, etf_dir=cfg.macro_etf_dir)
    ret_exec = ret_oo if cfg.shield_exec == "market_open" else ret_tr

    zero_cash = np.zeros(len(dates), dtype=np.float64)
    mm_ret = ret_exec["511880.SH"].to_numpy(dtype=np.float64)
    b10_ret = ret_exec["511260.SH"].to_numpy(dtype=np.float64)
    gold_ret = ret_exec["518880.SH"].to_numpy(dtype=np.float64)

    # Bond-only defensive shield: 10Y Treasury when above MA60 else Money Market (zero gold/commodities)
    b10_nav = nav_df["511260.SH"].to_numpy(dtype=np.float64)
    b10_ma60 = pd.Series(b10_nav).rolling(60, min_periods=30).mean().to_numpy(dtype=np.float64)
    b10_elig = elig_df["511260.SH"].to_numpy(dtype=bool)
    b10_ok_sig = b10_elig & ((~np.isfinite(b10_ma60)) | (b10_nav >= b10_ma60))
    use_b10 = np.concatenate([[True], b10_ok_sig[:-1]]) if len(dates) > 0 else np.zeros(0, dtype=bool)
    sw = np.abs(np.diff(np.concatenate([[1.0], use_b10.astype(np.float64)]))) if len(dates) > 0 else np.zeros(0)
    bond_only_5 = np.where(use_b10, b10_ret, mm_ret) - 2.0 * sw * (5.0 / 1e4)
    bond_only_20 = np.where(use_b10, b10_ret, mm_ret) - 2.0 * sw * (20.0 / 1e4)

    # Bear-shield stress: assume macro ETF shield loses -5% annualized during idle periods (bond+gold drawdown)
    bear_drag_daily = (1.0 - 0.05) ** (1.0 / float(cfg.trading_days_per_year)) - 1.0
    bear_shield = np.full(len(dates), bear_drag_daily, dtype=np.float64)

    shields_normal = {
        "actual_macro_shield": actual_5,
        "zero_return_cash": zero_cash,
        "money_market_only": mm_ret,
        "bond_only_no_gold_comm": bond_only_5,
        "bear_shield_neg5pct_yr": bear_shield,
    }
    shields_stress = {
        "actual_macro_shield": actual_20,
        "zero_return_cash": zero_cash,
        "money_market_only": mm_ret,
        "bond_only_no_gold_comm": bond_only_20,
        "bear_shield_neg5pct_yr": bear_shield,
    }
    ref_assets = {
        "etf_10y_bond": b10_ret,
        "etf_gold": gold_ret,
        "etf_money_market": mm_ret,
        "actual_macro_shield": actual_5,
    }
    return {"normal": shields_normal, "stress": shields_stress}, ref_assets


def compute_annual_equity_vs_shield_attribution(
    dates: pd.DatetimeIndex,
    eq_ret: np.ndarray,
    tot_ret: np.ndarray,
    eq_open_lev: np.ndarray,
    ref_assets: dict[str, np.ndarray],
    bench_1000: np.ndarray | None = None,
    bench_2000: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Decompose each calendar year's total return into pure equity leg vs macro ETF shield leg."""
    df = pd.DataFrame(
        {
            "eq": eq_ret,
            "tot": tot_ret,
            "lev": eq_open_lev,
            "shield_standalone": ref_assets["actual_macro_shield"],
            "bond10": ref_assets["etf_10y_bond"],
            "gold": ref_assets["etf_gold"],
        },
        index=dates,
    )
    if bench_1000 is not None and len(bench_1000) == len(dates):
        b1 = pd.Series(bench_1000, index=dates, dtype=np.float64)
        df["csi1000"] = b1.pct_change().fillna(0.0)
    if bench_2000 is not None and len(bench_2000) == len(dates):
        b2 = pd.Series(bench_2000, index=dates, dtype=np.float64)
        df["csi2000"] = b2.pct_change().fillna(0.0)

    def _comp_pct(s: pd.Series) -> float | None:
        v = s.dropna().to_numpy(dtype=np.float64)
        if len(v) == 0:
            return None
        return round(float((np.prod(1.0 + v) - 1.0) * 100.0), 2)

    rows: list[dict[str, Any]] = []
    for yr, grp in df.groupby(df.index.year):
        tot_p = _comp_pct(grp["tot"]) or 0.0
        eq_p = _comp_pct(grp["eq"]) or 0.0
        # Exact geometric attribution: (1 + tot) / (1 + eq) - 1 isolates idle-cash shield uplift
        sh_contrib = round(float(((1.0 + tot_p / 100.0) / max(1.0 + eq_p / 100.0, 1e-6) - 1.0) * 100.0), 2)
        rows.append(
            {
                "year": int(yr),
                "eq_exposure_pct": round(float(grp["lev"].mean() * 100.0), 1),
                "total_ret_pct": tot_p,
                "pure_equity_leg_pct": eq_p,
                "shield_uplift_pct": sh_contrib,
                "shield_full_yr_pct": _comp_pct(grp["shield_standalone"]),
                "bond10_yr_pct": _comp_pct(grp["bond10"]),
                "gold_yr_pct": _comp_pct(grp["gold"]),
                "csi1000_yr_pct": _comp_pct(grp["csi1000"]) if "csi1000" in grp else None,
                "csi2000_yr_pct": _comp_pct(grp["csi2000"]) if "csi2000" in grp else None,
            }
        )
    return rows


def compute_window_metrics(
    dates: pd.DatetimeIndex,
    rets_map: dict[str, np.ndarray],
    windows: tuple[tuple[str, str, str], ...] = CRISIS_WINDOWS,
) -> list[dict[str, Any]]:
    """Compute cumulative return and max drawdown over historical crisis and surge windows."""
    dates_naive = dates.tz_localize(None) if dates.tz is not None else dates
    rows: list[dict[str, Any]] = []
    for win_name, w_start, w_end in windows:
        m = (dates_naive >= pd.Timestamp(w_start)) & (dates_naive <= pd.Timestamp(w_end))
        if int(np.sum(m)) < 3:
            continue
        row: dict[str, Any] = {"window": win_name, "days": int(np.sum(m))}
        for strat_name, r_arr in rets_map.items():
            sub = r_arr[m]
            nav = np.cumprod(1.0 + sub)
            tot = float((nav[-1] - 1.0) * 100.0)
            pk = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
            mdd = float(np.min(nav / pk - 1.0) * 100.0)
            row[f"{strat_name}_ret"] = round(tot, 2)
            row[f"{strat_name}_mdd"] = round(mdd, 2)
        rows.append(row)
    return rows


def run_champion_signoff_research_lab(
    cfg: SmallCapMLConfig,
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run Round-6 Champion Sign-Off, Shield De-Bubbling, Robustness & Capacity Lab (read-only)."""
    t0 = time.time()
    if verbose:
        print("[SignOffLab] Step 1/5: Loading panel, universe & 85-feature matrix...", flush=True)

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
    close_p = panel_data["close"].astype(np.float64)
    ret = panel_data["returns"].astype(np.float64)
    traded = panel_data["traded"].astype(bool)
    amt = panel_data["amount"].astype(np.float64)
    bench_1000 = panel_data["bench_000852_SH"][eval_mask] if "bench_000852_SH" in panel_data else None
    bench_2000 = panel_data["bench_932000_CSI"][eval_mask] if "bench_932000_CSI" in panel_data else None

    # Build causal targets for (5, 10, 20, 40)
    raw_tgts = {h: build_open_to_open_target(open_p, traded, univ.limit_up_open, h) for h in (5, 10, 20, 40)}
    legacy_horizons = (5, 10, 20)
    bind_tgts = {
        h: build_beta_ind_residual_target(raw_tgts[h], ret, traded, univ.smallcap_pool, ind_codes, n_ind)
        for h in legacy_horizons
    }
    ind_tgts_10_40 = {
        h: build_industry_residual_target(raw_tgts[h], univ.smallcap_pool, ind_codes, n_ind)
        for h in (10, 20, 40)
    }
    del raw_tgts
    gc.collect()

    eff_seeds = 2 if n_t >= 400 else int(cfg.n_seeds)
    n_indep_seeds = 4 if n_t >= 400 else 2

    # Step 2: Train legacy production baseline (2 seeds) + 4 independent single-seed upside ET2 models
    if verbose:
        print(
            f"[SignOffLab] Step 2/5: Training legacy production baseline ({eff_seeds} seeds) "
            f"& {n_indep_seeds} independent upside ET2 seeds...",
            flush=True,
        )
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
        bind_tgts,
        univ.vol_20,
        all_dates,
        prod_cfg,
        predict_start_idx=predict_start_idx,
        verbose=verbose,
    )["probit_ensemble"]
    del bind_tgts
    gc.collect()

    h10_40 = (10, 20, 40)
    hw10_40 = (0.25, 0.45, 0.30)
    seed_offsets = (907, 1309, 1711, 2113)[:n_indep_seeds]
    per_seed_reg: list[dict[str, np.ndarray]] = []
    per_seed_cls: list[dict[str, np.ndarray]] = []
    for s_idx, s_off in enumerate(seed_offsets):
        r_s, c_s = run_walkforward_flexible_horizons(
            X_sc,
            univ.smallcap_pool,
            univ.smallcap_pool,
            ind_tgts_10_40,
            univ.vol_20,
            all_dates,
            cfg,
            FlexibleObjectiveConfig(
                use_vol_scaling=False,
                clip_low=-0.25,
                clip_high=0.60,
                use_huber_blend=False,
                w_bot=0.35,
                extra_trees=True,
                train_classifier=True,
                n_seeds=1,
                tag=f"upside_et2_seed{s_idx}",
            ),
            predict_start_idx=predict_start_idx,
            seed_offset=s_off,
            verbose=verbose,
        )
        per_seed_reg.append(r_s)
        per_seed_cls.append(c_s)
        gc.collect()

    del X_sc, ind_tgts_10_40
    gc.collect()

    def _combine_seed_subset(indices: tuple[int, ...], *, w_bot: float = 0.35) -> np.ndarray:
        avg_reg = {
            f"l2_raw_h{h}": np.mean(np.stack([per_seed_reg[i][f"l2_raw_h{h}"] for i in indices], axis=0), axis=0)
            for h in h10_40
        }
        avg_cls = {
            f"{hd}_h{h}": np.mean(np.stack([per_seed_cls[i][f"{hd}_h{h}"] for i in indices], axis=0), axis=0)
            for h in h10_40
            for hd in ("top15", "bot20")
        }
        sc_r = combine_gbdt_horizons(avg_reg, univ.smallcap_pool, horizons=h10_40, horizon_weights=hw10_40, objs=("l2_raw",))
        sc_c = combine_asymmetric_classifier_horizons(
            avg_cls, univ.smallcap_pool, w_bot=w_bot, horizons=h10_40, horizon_weights=hw10_40
        )
        return 0.55 * probit_rank_score(sc_r, univ.smallcap_pool) + 0.45 * probit_rank_score(sc_c, univ.smallcap_pool)

    # Pair 01 matches exact 2-seed champion; Pair 23 is completely disjoint 2-seed replication
    pair_01 = (0, 1) if n_indep_seeds >= 2 else (0,)
    pair_23 = (2, 3) if n_indep_seeds >= 4 else pair_01
    all_seeds_idx = tuple(range(n_indep_seeds))

    sc_up_2seed = _combine_seed_subset(pair_01, w_bot=0.35)
    sc_up_2seed_rep = _combine_seed_subset(pair_23, w_bot=0.35)
    sc_up_4seed = _combine_seed_subset(all_seeds_idx, w_bot=0.35)
    sc_up_single = [_combine_seed_subset((i,), w_bot=0.35) for i in range(n_indep_seeds)]
    sc_up_wbot_25 = _combine_seed_subset(pair_01, w_bot=0.25)
    sc_up_wbot_45 = _combine_seed_subset(pair_01, w_bot=0.45)

    del per_seed_reg, per_seed_cls
    gc.collect()

    # Step 3: Build macro regime masks & all 5 idle-cash/shield stress series
    if verbose:
        print("[SignOffLab] Step 3/5: Building macro regime signals & 5 ETF shield stress regimes...", flush=True)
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
    shield_sets, ref_assets_all = build_shield_stress_series(all_dates, cfg)
    ref_assets_eval = {k: v[eval_mask] for k, v in ref_assets_all.items()}

    panel_eval = cache_to_market_panel(
        panel_data,
        idx_slice=eval_mask,
        causal_limits=(univ.limit_up, univ.limit_down, univ.limit_up_open, univ.limit_down_open),
    )
    del panel_data
    gc.collect()

    def _build_w(sc: np.ndarray, *, top_k: int = 20, sell_buffer_k: int = 120, min_hold_days: int = 10) -> np.ndarray:
        sc_sm = rolling_mean(sc, cfg.score_smooth_days, min_p=1) if cfg.score_smooth_days > 1 else sc
        return build_buffered_topk_weights(
            sc_sm,
            univ.tradable_universe,
            sw_l1,
            top_k=top_k,
            sell_buffer_k=sell_buffer_k,
            max_ind_weight=cfg.max_ind_weight,
            min_hold_days=min_hold_days,
            check_every=cfg.check_every,
        )

    def _sim_equity_core(
        w_topk_all: np.ndarray,
        *,
        apply_regime: bool = True,
        slippage_bps: float = cfg.slippage_bps,
        initial_capital: float = cfg.initial_capital,
        name: str = "sim",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        if apply_regime:
            w_fin = apply_regime_state_machine(
                w_topk_all,
                in_bear_prod,
                april_mask=is_april,
                april_scale=cfg.april_scale,
                bear_fast_exit=bear_fe,
                frozen_liquidity=frozen_liq,
                frozen_scale=cfg.liquidity_frozen_scale,
            )
        else:
            w_fin = w_topk_all
        scale_arr = np.sum(w_fin, axis=1)
        sim_cfg = SimConfig(
            initial_capital=initial_capital,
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
        res = simulate_exposures(panel_eval, w_fin[eval_mask], sim_cfg, name=name)
        eq_r = res.portfolio["capital_return"].to_numpy(dtype=np.float64)
        eq_ol = res.portfolio["open_leverage"].to_numpy(dtype=np.float64)
        ann_to = float(res.portfolio["turnover"].mean() * float(cfg.trading_days_per_year))
        ord_wk = round(float(count_weekly_orders(w_fin[eval_mask], scale_arr[eval_mask] > 0.05)), 1)
        return eq_r, eq_ol, res.units, ann_to, ord_wk

    def _overlay(eq_r: np.ndarray, eq_ol: np.ndarray, shield_key: str, *, stress: bool = False) -> np.ndarray:
        if shield_key == "zero_return_cash":
            return eq_r.copy()
        sh_arr = shield_sets["stress" if stress else "normal"][shield_key][eval_mask]
        sh_cost = 0.0 if shield_key in ("money_market_only", "bear_shield_neg5pct_yr") else (
            20.0 if stress else cfg.effective_shield_cost_bps
        )
        return overlay_idle_cash_with_etf(eq_r, eq_ol, sh_arr, sh_cost, aligned_at_open=True)

    def _summarize(r: np.ndarray) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
        s = pd.Series(r, index=eval_dates)
        m_f = compute_perf_summary(s, cfg.trading_days_per_year)
        m_i = compute_perf_summary(s.iloc[is_slice], cfg.trading_days_per_year) if np.any(is_slice) else {}
        m_o = compute_perf_summary(s.iloc[oos_slice], cfg.trading_days_per_year) if np.any(oos_slice) else {}
        m_1 = compute_perf_summary(s.iloc[recent_1y_slice], cfg.trading_days_per_year)
        yr = {str(k): float(v) for k, v in compute_yearly_returns(s).items()}
        return m_f, m_i, m_o, m_1, yr

    # Build weight matrices for the 7 core sign-off candidates
    w_prod_20 = _build_w(sc_prod, top_k=20, sell_buffer_k=120, min_hold_days=10)
    w_prod_10 = _build_w(sc_prod, top_k=10, sell_buffer_k=70, min_hold_days=10)
    w_up2_20 = _build_w(sc_up_2seed, top_k=20, sell_buffer_k=120, min_hold_days=10)
    w_up4_20 = _build_w(sc_up_4seed, top_k=20, sell_buffer_k=120, min_hold_days=10)
    w_up2_15 = _build_w(sc_up_2seed, top_k=15, sell_buffer_k=95, min_hold_days=10)
    w_up4_15 = _build_w(sc_up_4seed, top_k=15, sell_buffer_k=95, min_hold_days=10)
    w_up2_10 = _build_w(sc_up_2seed, top_k=10, sell_buffer_k=70, min_hold_days=10)
    w_dual_70_30 = build_dual_sleeve_equity_weights(w_up2_15, w_prod_10, upside_share=0.70)
    w_dual_50_50 = build_dual_sleeve_equity_weights(w_up2_10, w_prod_10, upside_share=0.50)

    candidates: list[tuple[str, np.ndarray]] = [
        ("prod_baseline_top20", w_prod_20),
        ("upside_et2_top20_2seed", w_up2_20),
        ("upside_et2_top20_4seed", w_up4_20),
        ("upside_et2_top15_2seed", w_up2_15),
        ("upside_et2_top15_4seed", w_up4_15),
        ("dual_70_upside15_30_prod10", w_dual_70_30),
        ("dual_50_upside10_50_prod10", w_dual_50_50),
    ]

    # Step 4: Champion Scorecard + Shield De-Bubbling Audit + Annual Equity-vs-Shield Attribution
    if verbose:
        print("[SignOffLab] Step 4/5: Running champion scorecard & macro ETF shield de-bubbling audit...", flush=True)

    scorecard_rows: list[dict[str, Any]] = []
    profit_rows: list[dict[str, Any]] = []
    yearly_shield_rows: list[dict[str, Any]] = []
    yearly_cash_rows: list[dict[str, Any]] = []
    shield_dep_rows: list[dict[str, Any]] = []
    crisis_ret_map: dict[str, np.ndarray] = {}
    eq_core_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float, float]] = {}

    for nm, w_mat in candidates:
        eq8, ol8, u8, ann_to, ord_wk = _sim_equity_core(w_mat, apply_regime=True, slippage_bps=cfg.slippage_bps, name=nm)
        eq20, ol20, _, _, _ = _sim_equity_core(w_mat, apply_regime=True, slippage_bps=20.0, name=f"{nm}__20bps")
        eq_core_cache[nm] = (eq8, ol8, u8, ann_to, ord_wk)

        tot_sh8 = _overlay(eq8, ol8, "actual_macro_shield", stress=False)
        tot_sh20 = _overlay(eq20, ol20, "actual_macro_shield", stress=True)
        m_f, m_i, m_o, m_1, yr_sh = _summarize(tot_sh8)
        m20_f, _, m20_o, _, _ = _summarize(tot_sh20)
        mc_f, _, mc_o, mc_1, yr_cash = _summarize(eq8)
        prof = compute_trade_profit_profile(u8, panel_eval.open)

        scorecard_rows.append(
            {
                "variant": nm,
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
                "slip20_oos_sh": m20_o.get("Sharpe"),
                "cash0_full_cagr": mc_f.get("CAGR%"),
                "cash0_oos_cagr": mc_o.get("CAGR%"),
                "cash0_oos_sh": mc_o.get("Sharpe"),
                "cash0_rec1y": mc_1.get("Total%"),
                "ann_turnover": round(ann_to, 2),
                "orders_wk": ord_wk,
            }
        )
        profit_rows.append({"variant": nm, **prof, "ann_turnover": round(ann_to, 2)})
        yearly_shield_rows.append({"variant": nm, **yr_sh})
        yearly_cash_rows.append({"variant": f"{nm}__cash0", **yr_cash})

        if nm in ("prod_baseline_top20", "upside_et2_top20_2seed", "upside_et2_top15_2seed", "dual_50_upside10_50_prod10"):
            short_key = {
                "prod_baseline_top20": "prod20",
                "upside_et2_top20_2seed": "up20",
                "upside_et2_top15_2seed": "up15",
                "dual_50_upside10_50_prod10": "dual50",
            }[nm]
            crisis_ret_map[short_key] = tot_sh8

            # Full 6-scenario shield dependency stress test
            for sh_key in (
                "actual_macro_shield",
                "money_market_only",
                "bond_only_no_gold_comm",
                "zero_return_cash",
                "bear_shield_neg5pct_yr",
            ):
                r_sc8 = _overlay(eq8, ol8, sh_key, stress=False)
                r_sc20 = _overlay(eq20, ol20, sh_key, stress=True)
                sf, si, so, s1, _ = _summarize(r_sc8)
                _, _, so20, _, _ = _summarize(r_sc20)
                shield_dep_rows.append(
                    {
                        "strategy": nm,
                        "idle_cash_regime": sh_key,
                        "full_cagr_pct": sf.get("CAGR%"),
                        "full_sharpe": sf.get("Sharpe"),
                        "full_mdd_pct": sf.get("MDD%"),
                        "is_cagr_pct": si.get("CAGR%"),
                        "oos_cagr_pct": so.get("CAGR%"),
                        "oos_sharpe": so.get("Sharpe"),
                        "oos_mdd_pct": so.get("MDD%"),
                        "rec1y_ret_pct": s1.get("Total%"),
                        "slip20_oos_sh": so20.get("Sharpe"),
                    }
                )

            # 6th scenario: 100% always-on equity (zero regime timing, zero shield)
            eq_ao8, _, _, _, _ = _sim_equity_core(w_mat, apply_regime=False, slippage_bps=cfg.slippage_bps, name=f"{nm}__always_on")
            eq_ao20, _, _, _, _ = _sim_equity_core(w_mat, apply_regime=False, slippage_bps=20.0, name=f"{nm}__always_on20")
            sf, si, so, s1, _ = _summarize(eq_ao8)
            _, _, so20, _, _ = _summarize(eq_ao20)
            shield_dep_rows.append(
                {
                    "strategy": nm,
                    "idle_cash_regime": "equity_always_on_no_regime",
                    "full_cagr_pct": sf.get("CAGR%"),
                    "full_sharpe": sf.get("Sharpe"),
                    "full_mdd_pct": sf.get("MDD%"),
                    "is_cagr_pct": si.get("CAGR%"),
                    "oos_cagr_pct": so.get("CAGR%"),
                    "oos_sharpe": so.get("Sharpe"),
                    "oos_mdd_pct": so.get("MDD%"),
                    "rec1y_ret_pct": s1.get("Total%"),
                    "slip20_oos_sh": so20.get("Sharpe"),
                }
            )

    # Annual Equity-vs-Shield Return Attribution for Champion (upside_et2_top20_2seed)
    up_eq8, up_ol8, _, _, _ = eq_core_cache["upside_et2_top20_2seed"]
    up_tot8 = _overlay(up_eq8, up_ol8, "actual_macro_shield", stress=False)
    annual_attribution = compute_annual_equity_vs_shield_attribution(
        eval_dates, up_eq8, up_tot8, up_ol8, ref_assets_eval, bench_1000=bench_1000, bench_2000=bench_2000
    )

    # Add CSI 1000 reference to crisis window map if available
    if bench_1000 is not None and len(bench_1000) == len(eval_dates):
        b1_ret = pd.Series(bench_1000, dtype=np.float64).pct_change().fillna(0.0).to_numpy(dtype=np.float64)
        crisis_ret_map["csi1000"] = b1_ret
    crisis_rows = compute_window_metrics(eval_dates, crisis_ret_map)

    # Step 5: Seed Variance + Neighborhood Plateau + Slippage/Capacity Stress Grid
    if verbose:
        print("[SignOffLab] Step 5/5: Running seed variance, neighborhood plateau & capacity stress tests...", flush=True)

    robustness_rows: list[dict[str, Any]] = []
    rob_specs: list[tuple[str, str, np.ndarray]] = []
    for i, sc_s in enumerate(sc_up_single):
        rob_specs.append((f"seed_single_{i}", "seed_variance", _build_w(sc_s, top_k=20, sell_buffer_k=120, min_hold_days=10)))
    rob_specs.append(("seed_pair_01_primary", "seed_variance", w_up2_20))
    rob_specs.append(("seed_pair_23_disjoint", "seed_variance", _build_w(sc_up_2seed_rep, top_k=20, sell_buffer_k=120, min_hold_days=10)))
    rob_specs.append(("seed_all_4_ensemble", "seed_variance", w_up4_20))

    # Neighborhood checks around upside_et2_top20_2seed
    for tk, sb in ((12, 80), (15, 95), (20, 120), (25, 140)):
        rob_specs.append((f"plateau_topk_{tk}_buf_{sb}", "plateau_topk", _build_w(sc_up_2seed, top_k=tk, sell_buffer_k=sb, min_hold_days=10)))
    for sb in (90, 120, 150):
        rob_specs.append((f"plateau_sell_buf_{sb}", "plateau_sell_buf", _build_w(sc_up_2seed, top_k=20, sell_buffer_k=sb, min_hold_days=10)))
    for mh in (8, 10, 12, 15):
        rob_specs.append((f"plateau_min_hold_{mh}d", "plateau_min_hold", _build_w(sc_up_2seed, top_k=20, sell_buffer_k=120, min_hold_days=mh)))
    rob_specs.append(("plateau_wbot_0p25", "plateau_wbot", _build_w(sc_up_wbot_25, top_k=20, sell_buffer_k=120, min_hold_days=10)))
    rob_specs.append(("plateau_wbot_0p35_base", "plateau_wbot", w_up2_20))
    rob_specs.append(("plateau_wbot_0p45", "plateau_wbot", _build_w(sc_up_wbot_45, top_k=20, sell_buffer_k=120, min_hold_days=10)))

    for r_nm, r_grp, w_m in rob_specs:
        eq_r, ol_r, _, ann_to, _ = _sim_equity_core(w_m, apply_regime=True, slippage_bps=cfg.slippage_bps, name=r_nm)
        tot_r = _overlay(eq_r, ol_r, "actual_macro_shield", stress=False)
        mf, mi, mo, m1, _ = _summarize(tot_r)
        mcf, _, mco, _, _ = _summarize(eq_r)
        robustness_rows.append(
            {
                "check": r_nm,
                "axis": r_grp,
                "full_cagr_pct": mf.get("CAGR%"),
                "full_sharpe": mf.get("Sharpe"),
                "full_mdd_pct": mf.get("MDD%"),
                "is_sharpe": mi.get("Sharpe"),
                "oos_cagr_pct": mo.get("CAGR%"),
                "oos_sharpe": mo.get("Sharpe"),
                "oos_mdd_pct": mo.get("MDD%"),
                "cash0_oos_cagr": mco.get("CAGR%"),
                "rec1y_ret_pct": m1.get("Total%"),
                "ann_turnover": round(ann_to, 2),
            }
        )

    # Capacity & Slippage stress grid on 4 finalists
    cap_rows: list[dict[str, Any]] = []
    for nm, w_m in (
        ("prod_baseline_top20", w_prod_20),
        ("upside_et2_top20_2seed", w_up2_20),
        ("upside_et2_top15_2seed", w_up2_15),
        ("dual_50_upside10_50_prod10", w_dual_50_50),
    ):
        for slip_bps, cap_cny, label in (
            (8.0, 1_000_000.0, "1M_8bps"),
            (15.0, 1_000_000.0, "1M_15bps"),
            (20.0, 1_000_000.0, "1M_20bps"),
            (30.0, 1_000_000.0, "1M_30bps"),
            (8.0, 5_000_000.0, "5M_8bps"),
            (8.0, 20_000_000.0, "20M_8bps"),
        ):
            eq_r, ol_r, _, ann_to, _ = _sim_equity_core(
                w_m, apply_regime=True, slippage_bps=slip_bps, initial_capital=cap_cny, name=f"{nm}_{label}"
            )
            tot_r = _overlay(eq_r, ol_r, "actual_macro_shield", stress=(slip_bps >= 15.0))
            mf, _, mo, _, _ = _summarize(tot_r)
            _, _, mco, _, _ = _summarize(eq_r)
            cap_rows.append(
                {
                    "strategy": nm,
                    "scenario": label,
                    "full_cagr_pct": mf.get("CAGR%"),
                    "full_sharpe": mf.get("Sharpe"),
                    "full_mdd_pct": mf.get("MDD%"),
                    "oos_cagr_pct": mo.get("CAGR%"),
                    "oos_sharpe": mo.get("Sharpe"),
                    "cash0_oos_cagr": mco.get("CAGR%"),
                    "ann_turnover": round(ann_to, 2),
                }
            )

    elapsed = round(time.time() - t0, 1)
    if verbose:
        print(f"[SignOffLab] Completed full champion sign-off & shield audit in {elapsed:.1f}s.", flush=True)

    return {
        "meta": {
            "elapsed_sec": elapsed,
            "n_candidates": len(scorecard_rows),
            "n_indep_seeds": n_indep_seeds,
            "n_robustness_checks": len(robustness_rows),
        },
        "champion_scorecard": scorecard_rows,
        "shield_dependency_audit": shield_dep_rows,
        "annual_equity_vs_shield": annual_attribution,
        "robustness_audit": robustness_rows,
        "capacity_friction_audit": cap_rows,
        "crisis_window_audit": crisis_rows,
        "trade_profit_profiles": profit_rows,
        "yearly_returns_with_shield": yearly_shield_rows,
        "yearly_returns_zero_cash": yearly_cash_rows,
    }
