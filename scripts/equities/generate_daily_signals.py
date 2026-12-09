"""Fast live daily signal generator for the China A-share small-cap ML strategy.

Uses the exact production feature pipeline, right-tail heterogeneous tree ensemble
(65% 4-seed ExtraTrees + 35% 2-seed Regularized LGBM), causal 5d chase-surge new-entry guard,
covariance-aware L1 convex QP allocator, liquidity & 2-day bear-exit state machine, and weekly
pure-domestic Inverse-Vol macro ETF shield on the recent ~3-year tail (`tail_days = 760`).

Outputs `latest_target_weights.csv` for automated `gmtrade` execution or SuperMind upload.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

from myquant.equities.config import (
    DEFAULT_EQUITY_DATA_DIR,
    DEFAULT_EQUITY_OUTPUT_DIR,
    DEFAULT_MACRO_ETF_DIR,
    SmallCapMLConfig,
)
from myquant.equities.features import build_packed_smallcap_features, rolling_mean
from myquant.equities.macro_shield import (
    build_macro_shield,
    compute_bear_regime,
    compute_liquidity_regime_signals,
)
from myquant.equities.models import (
    build_training_targets,
    train_smallcap_ml_ensemble,
)
from myquant.equities.portfolio_optimizer import (
    build_covariance_l1_weights,
    solve_covariance_l1_from_real_holdings,
)
from myquant.equities.strategy import (
    apply_entry_chase_guard,
    apply_regime_state_machine,
    build_buffered_topk_weights,
)
from myquant.equities.universe import build_causal_liquid_universe

DEFAULT_PANEL_PATH = DEFAULT_EQUITY_DATA_DIR / "research_panel_2018_2026.npz"
DEFAULT_HETERO_PATH = DEFAULT_EQUITY_DATA_DIR / "hetero_pit_factors_2018_2026.npz"
DEFAULT_HETERO_EXTRA_PATH = DEFAULT_EQUITY_DATA_DIR / "hetero_pit_extra_2018_2026.npz"


def _load_tail_npz(path: Path, *, tail_days: int, old_n_days: int) -> dict[str, np.ndarray]:
    """Load only the last `tail_days` rows of 1D/2D time-indexed arrays from an .npz archive."""
    lo = max(0, old_n_days - tail_days)
    out: dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as z:
        for k in z.files:
            arr = z[k]
            if arr.ndim >= 1 and arr.shape[0] == old_n_days:
                out[k] = arr[lo:]
            else:
                out[k] = arr
    return out


def load_account_state_csv(path: Path) -> dict[str, Any]:
    """Load real account state CSV exported by `supermind_signal_receiver.py` `after_trading`.

    Tolerates raw copy-paste directly from SuperMind logs (leading spaces and BEGIN/END markers).
    """
    import io

    raw_lines = path.read_text(encoding="utf-8").splitlines()
    cleaned: list[str] = []
    for line in raw_lines:
        s = line.strip()
        if not s or "[ACCOUNT_STATE_CSV_BEGIN]" in s or "[ACCOUNT_STATE_CSV_END]" in s:
            continue
        cleaned.append(s)
    if not cleaned:
        raise ValueError(f"Account state CSV {path} contains no data rows.")
    df = pd.read_csv(io.StringIO("\n".join(cleaned)))
    df.columns = [str(c).strip() for c in df.columns]
    required = {"symbol"}
    if df.empty or not required.issubset(df.columns):
        raise ValueError(f"Account state CSV {path} is empty or missing required column `symbol`.")

    as_of_date = ""
    if "as_of_date" in df.columns and df["as_of_date"].notna().any():
        as_of_date = str(df["as_of_date"].dropna().iloc[0]).strip()

    portfolio_value = np.nan
    if "portfolio_value" in df.columns:
        pv_vals = pd.to_numeric(df["portfolio_value"], errors="coerce").dropna()
        if not pv_vals.empty and float(pv_vals.iloc[0]) > 0.0:
            portfolio_value = float(pv_vals.iloc[0])

    available_cash = np.nan
    if "available_cash" in df.columns:
        cash_vals = pd.to_numeric(df["available_cash"], errors="coerce").dropna()
        if not cash_vals.empty:
            available_cash = float(cash_vals.iloc[0])

    hold_days: dict[str, int] = {}
    current_weights: dict[str, float] = {}
    held_symbols: set[str] = set()
    for _, row in df.iterrows():
        sym = str(row["symbol"]).strip()
        if not sym or sym.upper() == "CASH":
            continue
        amt = float(pd.to_numeric(row.get("amount", 1.0), errors="coerce"))
        mv = float(pd.to_numeric(row.get("market_value", 1.0), errors="coerce"))
        w = float(pd.to_numeric(row.get("current_weight", np.nan), errors="coerce"))
        if (np.isfinite(amt) and amt <= 0.0) and (np.isfinite(mv) and mv <= 0.0) and (np.isfinite(w) and w <= 1e-6):
            continue
        hd_raw = pd.to_numeric(row.get("hold_days", 1), errors="coerce")
        hd = max(1, int(round(float(hd_raw)))) if pd.notna(hd_raw) else 1
        hold_days[sym] = hd
        held_symbols.add(sym)
        if np.isfinite(w) and w > 0.0:
            current_weights[sym] = float(w)
        elif np.isfinite(mv) and mv > 0.0 and np.isfinite(portfolio_value) and portfolio_value > 0.0:
            current_weights[sym] = float(mv / portfolio_value)

    return {
        "path": str(path),
        "as_of_date": as_of_date,
        "portfolio_value": portfolio_value,
        "available_cash": available_cash,
        "hold_days": hold_days,
        "current_weights": current_weights,
        "held_symbols": held_symbols,
        "is_cash_only": len(held_symbols) == 0,
    }


def select_single_step_from_holdings(
    score_row: np.ndarray,
    tradable_row: np.ndarray,
    symbols: list[str],
    sw_l1: np.ndarray,
    current_hold_days: dict[str, int],
    *,
    top_k: int = 20,
    sell_buffer_k: int = 120,
    max_ind_weight: float = 0.25,
    min_hold_days: int = 10,
) -> np.ndarray:
    """Single-step buffered Top-K allocator seeded from real account holdings and hold_days.

    Matches `build_buffered_topk_weights` exactly on tie-breaking, industry caps, sell buffer,
    and min-hold lock (`age < min_hold_days`), while eliminating simulation-vs-live drift.
    """
    n_s = len(symbols)
    w = np.zeros(n_s, dtype=np.float64)
    sc = np.asarray(score_row, dtype=np.float64)
    valid = np.asarray(tradable_row, dtype=bool) & np.isfinite(sc)
    cands = np.flatnonzero(valid)
    if len(cands) < max(5, top_k):
        return w

    groups = np.where(sw_l1 == "", "_OTHER", sw_l1)
    max_per_ind = max(1, int(np.floor(top_k * max_ind_weight + 1e-9)))
    sym_to_idx = {s: idx for idx, s in enumerate(symbols)}

    order = cands[np.argsort(-sc[cands])]
    rank_of = {int(idx): r + 1 for r, idx in enumerate(order)}

    held_age: dict[int, int] = {}
    for sym, age in current_hold_days.items():
        idx = sym_to_idx.get(str(sym).strip())
        if idx is not None:
            held_age[idx] = max(1, int(age))

    selected: list[int] = []
    ind_cnt: dict[str, int] = {}

    kept = [
        i for i, age in held_age.items() if i in rank_of and (rank_of[i] <= sell_buffer_k or age < min_hold_days)
    ]
    kept.sort(key=lambda i: rank_of[i])
    for i in kept:
        g = str(groups[i])
        if ind_cnt.get(g, 0) < max_per_ind and len(selected) < top_k:
            selected.append(i)
            ind_cnt[g] = ind_cnt.get(g, 0) + 1

    sel_set = set(selected)
    for idx in order:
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

    if selected:
        w[selected] = 1.0 / float(len(selected))
    return w


def _latest_etf_prices(etf_dir: Path, etf_symbols: list[str]) -> dict[str, float]:
    """Read latest ETF market close (or unit NAV) from local macro ETF parquets for lot sizing."""
    out: dict[str, float] = {}
    for sym in etf_symbols:
        p = etf_dir / f"{sym}.parquet"
        if not p.exists():
            continue
        try:
            df = pd.read_parquet(p)
            if df.empty:
                continue
            for col in ("mkt_close", "unit_nav", "close"):
                if col in df.columns:
                    s = pd.to_numeric(df[col], errors="coerce").dropna()
                    if not s.empty and float(s.iloc[-1]) > 0.0:
                        out[sym] = float(s.iloc[-1])
                        break
        except Exception:
            continue
    return out


def generate_live_signals(
    cfg: SmallCapMLConfig,
    *,
    output_dir: Path = DEFAULT_EQUITY_OUTPUT_DIR,
    account_state_csv: Path | None = None,
    tail_days: int = 760,
    score_days: int = 65,
    auto_margin_fallback: bool = True,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run fast tail-only 3-tree ensemble inference and export `latest_target_weights.csv`."""
    t0 = time.perf_counter()
    acct_state: dict[str, Any] | None = None
    if account_state_csv is not None:
        if account_state_csv.exists():
            acct_state = load_account_state_csv(account_state_csv)
            if verbose:
                pv_txt = (
                    f"{acct_state['portfolio_value']:,.2f}"
                    if np.isfinite(acct_state["portfolio_value"])
                    else f"default({cfg.initial_capital:,.0f})"
                )
                print(
                    f"[ACCOUNT STATE] Loaded {len(acct_state['held_symbols'])} real positions from "
                    f"{account_state_csv} (as_of={acct_state['as_of_date'] or 'N/A'}, equity={pv_txt}).",
                    flush=True,
                )
        elif verbose:
            print(
                f"[WARN] Account state CSV not found at {account_state_csv}; falling back to 65-day replay.",
                flush=True,
            )

    with np.load(cfg.panel_path, allow_pickle=False) as zp:
        full_n_days = int(zp["dates_ns"].shape[0])

    if verbose:
        print(
            f"Loading recent {min(tail_days, full_n_days)}/{full_n_days} trading days "
            f"(feature_set={cfg.feature_set}, shield={cfg.shield_pool}/{cfg.shield_weighting})...",
            flush=True,
        )

    panel_data = _load_tail_npz(cfg.panel_path, tail_days=tail_days, old_n_days=full_n_days)
    dates = pd.DatetimeIndex(pd.to_datetime(panel_data["dates_ns"], unit="ns", utc=True))
    symbols = [str(s) for s in panel_data["symbols"]]
    n_t = len(dates)

    # Auto-detect margin freshness on the newest session
    effective_liq_mode = cfg.liquidity_regime_mode
    margin_bal = panel_data.get("margin_balance")
    margin_buy = panel_data.get("margin_buy")
    latest_margin_fresh = bool(
        margin_bal is not None
        and margin_buy is not None
        and np.isfinite(margin_bal[-1])
        and np.isfinite(margin_buy[-1])
    )
    if effective_liq_mode == "margin_open" and (not latest_margin_fresh):
        if auto_margin_fallback:
            effective_liq_mode = "margin_lag1"
            print(
                f"[MARGIN FALLBACK] Official margin for {dates[-1].date()} is not yet published; "
                "falling back cleanly to `margin_lag1` for this run.",
                flush=True,
            )
        else:
            print(
                f"[WARN] Official margin for {dates[-1].date()} is NaN under strict `margin_open`.",
                flush=True,
            )

    hetero_data = _load_tail_npz(cfg.hetero_path, tail_days=tail_days, old_n_days=full_n_days)
    extra_data = _load_tail_npz(cfg.hetero_extra_path, tail_days=tail_days, old_n_days=full_n_days)

    univ = build_causal_liquid_universe(panel_data, hetero_data, extra_data, dates, cfg)
    if verbose:
        print(f"Building packed {cfg.feature_set} features on {n_t} x {len(symbols)} tail...", flush=True)
    X_packed = build_packed_smallcap_features(
        panel_data,
        hetero_data,
        extra_data,
        univ.base_liquid,
        univ.smallcap_pool,
        univ.pv_mv,
        feature_set=cfg.feature_set,
    )
    del hetero_data, extra_data
    gc.collect()

    open_p = panel_data["open"].astype(np.float64)
    close_p = panel_data["close"].astype(np.float64)
    amount_p = panel_data["amount"].astype(np.float64)
    ret = panel_data["returns"].astype(np.float64)
    traded = panel_data["traded"].astype(bool)
    sw_l1 = panel_data["sw_l1"]
    uniq_ind, ind_codes = np.unique(np.where(sw_l1 == "", "_OTHER", sw_l1), return_inverse=True)
    n_ind = len(uniq_ind)

    _, train_tgts = build_training_targets(
        open_p, ret, traded, univ.limit_up_open, univ.smallcap_pool, ind_codes, n_ind, cfg
    )

    # With real account state we only need score smoothing window (~10d), else 65d replay window
    min_score_window = max(cfg.score_smooth_days + 5, 15) if acct_state is not None else max(score_days, 40)
    pred_start = max(0, n_t - min_score_window)
    if verbose:
        print(
            f"Training/scoring {cfg.model_architecture} ({cfg.n_seeds} seeds) for tail window "
            f"[{dates[pred_start].date()} .. {dates[-1].date()}]...",
            flush=True,
        )
    ens_out = train_smallcap_ml_ensemble(
        X_packed,
        univ.smallcap_pool,
        train_tgts,
        univ.vol_20,
        dates,
        cfg,
        predict_start_idx=pred_start,
        verbose=verbose,
    )
    score_ens = ens_out["probit_ensemble"]
    del X_packed, train_tgts, ens_out
    gc.collect()

    score_smooth = rolling_mean(score_ens, cfg.score_smooth_days, min_p=1) if cfg.score_smooth_days > 1 else score_ens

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
        n_t,
        mode=effective_liq_mode,
        margin_balance=margin_bal,
        margin_buy=margin_buy,
        amount=amount_p,
        traded=traded,
        z_window=cfg.liquidity_z_window,
        ignite_z=cfg.liquidity_ignite_z,
        market_amount_ignite_z=cfg.market_amount_ignite_z,
        capitulation_margin_chg20=cfg.liquidity_capitulation_margin_chg20,
        capitulation_rebound_z=cfg.liquidity_capitulation_rebound_z,
        frozen_z=cfg.liquidity_frozen_z,
        frozen_confirm_days=cfg.liquidity_frozen_confirm_days,
    )
    is_april = np.asarray(dates.month == 4, dtype=bool)

    # Apply live ST/delisting exclusion strictly on the latest signal day (zero historical look-ahead)
    live_st_excluded = 0
    live_st_arr = panel_data.get("is_st")
    tradable_last = univ.tradable_universe[-1].copy()
    entry_mask_all = (
        apply_entry_chase_guard(univ.tradable_universe, close_p, traded, max_entry_ret5=cfg.max_entry_ret5)
        if cfg.portfolio_allocator == "cov_l1_convex"
        else univ.tradable_universe
    )
    chase_guard_excluded = int(np.sum(univ.tradable_universe[-1] & (~entry_mask_all[-1])))
    entry_last = entry_mask_all[-1].copy()
    hold_mask_all = univ.base_liquid & (univ.mv_rank <= cfg.hold_mv_pct)
    if cfg.exclude_yjyg_landmine:
        hold_mask_all = hold_mask_all & (~univ.yjyg_landmine)
    hold_last = hold_mask_all[-1].copy()
    if live_st_arr is not None and len(live_st_arr) == len(symbols):
        live_st_mask = np.asarray(live_st_arr, dtype=bool)
        live_st_excluded = int(np.sum(tradable_last & live_st_mask))
        tradable_last = tradable_last & (~live_st_mask)
        entry_last = entry_last & (~live_st_mask)
        hold_last = hold_last & (~live_st_mask)
        if verbose and live_st_excluded > 0:
            print(
                f"[LIVE ST GUARD] Excluded {live_st_excluded} live ST/delisting symbol(s) from {dates[-1].date()} candidates.",
                flush=True,
            )
    if verbose and chase_guard_excluded > 0:
        print(
            f"[CHASE GUARD] Blocked {chase_guard_excluded} new-entry candidate(s) with 5d return > "
            f"{cfg.max_entry_ret5:.0%} on {dates[-1].date()} (existing holdings unaffected).",
            flush=True,
        )

    effective_bear = in_bear & (~bear_fast_exit)
    regime_budget = np.ones(n_t, dtype=np.float64)
    regime_budget = np.where(frozen_liq, float(cfg.liquidity_frozen_scale), regime_budget)
    regime_budget = np.where(is_april, float(cfg.april_scale), regime_budget)
    regime_budget = np.where(effective_bear, 0.0, regime_budget)

    if acct_state is not None:
        selection_mode = "real_account_state"
        if cfg.portfolio_allocator == "cov_l1_convex":
            last_eq = solve_covariance_l1_from_real_holdings(
                score_smooth[-1],
                ret,
                traded,
                entry_last,
                hold_last,
                symbols,
                sw_l1,
                acct_state.get("current_weights", {}),
                budget_cap=float(regime_budget[-1]),
                max_stock_weight=cfg.max_stock_weight,
                max_ind_weight=cfg.max_ind_weight,
                risk_aversion=cfg.cov_risk_aversion,
                turnover_penalty=cfg.cov_turnover_penalty,
                vol_damping_beta=cfg.cov_vol_damping_beta,
                cov_window=cfg.cov_window,
                cov_shrinkage=cfg.cov_shrinkage,
                candidate_pool_k=cfg.cov_candidate_pool_k,
            )
        else:
            w_last_raw = select_single_step_from_holdings(
                score_smooth[-1],
                tradable_last,
                symbols,
                sw_l1,
                acct_state["hold_days"],
                top_k=cfg.top_k,
                sell_buffer_k=cfg.sell_buffer_k,
                max_ind_weight=cfg.max_ind_weight,
                min_hold_days=cfg.min_hold_days,
            )
            w_last_scaled = apply_regime_state_machine(
                w_last_raw[np.newaxis, :],
                in_bear[-1:],
                april_mask=is_april[-1:],
                april_scale=cfg.april_scale,
                bear_fast_exit=bear_fast_exit[-1:],
                frozen_liquidity=frozen_liq[-1:],
                frozen_scale=cfg.liquidity_frozen_scale,
            )
            last_eq = w_last_scaled[0]
    else:
        selection_mode = "replay_tail"
        tradable_tail = univ.tradable_universe[pred_start:].copy()
        tradable_tail[-1] = tradable_last
        if cfg.portfolio_allocator == "cov_l1_convex":
            entry_tail = entry_mask_all[pred_start:].copy()
            entry_tail[-1] = entry_last
            hold_tail = hold_mask_all[pred_start:].copy()
            hold_tail[-1] = hold_last
            # Pass full tail returns prefix so day pred_start has full trailing cov_window history
            cov_pad = max(0, pred_start - cfg.cov_window)
            score_pad = np.full((n_t - cov_pad, len(symbols)), np.nan, dtype=np.float64)
            score_pad[pred_start - cov_pad :] = score_smooth[pred_start:]
            entry_pad = np.zeros((n_t - cov_pad, len(symbols)), dtype=bool)
            entry_pad[pred_start - cov_pad :] = entry_tail
            hold_pad = np.zeros((n_t - cov_pad, len(symbols)), dtype=bool)
            hold_pad[pred_start - cov_pad :] = hold_tail
            budget_pad = np.zeros(n_t - cov_pad, dtype=np.float64)
            budget_pad[pred_start - cov_pad :] = regime_budget[pred_start:]
            w_pad = build_covariance_l1_weights(
                score_pad,
                ret[cov_pad:],
                traded[cov_pad:],
                entry_pad,
                hold_pad,
                sw_l1,
                risk_budget=budget_pad,
                max_stock_weight=cfg.max_stock_weight,
                max_ind_weight=cfg.max_ind_weight,
                risk_aversion=cfg.cov_risk_aversion,
                turnover_penalty=cfg.cov_turnover_penalty,
                vol_damping_beta=cfg.cov_vol_damping_beta,
                cov_window=cfg.cov_window,
                cov_shrinkage=cfg.cov_shrinkage,
                candidate_pool_k=cfg.cov_candidate_pool_k,
            )
            last_eq = w_pad[-1]
        else:
            w_topk = build_buffered_topk_weights(
                score_smooth[pred_start:],
                tradable_tail,
                sw_l1,
                top_k=cfg.top_k,
                sell_buffer_k=cfg.sell_buffer_k,
                max_ind_weight=cfg.max_ind_weight,
                min_hold_days=cfg.min_hold_days,
                check_every=cfg.check_every,
            )
            w_tail = apply_regime_state_machine(
                w_topk,
                in_bear[pred_start:],
                april_mask=is_april[pred_start:],
                april_scale=cfg.april_scale,
                bear_fast_exit=bear_fast_exit[pred_start:],
                frozen_liquidity=frozen_liq[pred_start:],
                frozen_scale=cfg.liquidity_frozen_scale,
            )
            last_eq = w_tail[-1]

    _, sh_weights_all, _ = build_macro_shield(dates, cfg)
    last_sh = sh_weights_all.iloc[-1]
    sig_date_str = str(dates[-1].date())

    if bool(is_april[-1]) and cfg.april_scale <= 0.0:
        regime_label = "APRIL_SHIELD"
    elif bool(in_bear[-1]) and not bool(bear_fast_exit[-1]):
        regime_label = "BEAR_SHIELD"
    elif bool(in_bear[-1]) and bool(bear_fast_exit[-1]):
        regime_label = "BEAR_LIQ_FAST_EXIT"
    elif bool(frozen_liq[-1]):
        regime_label = "FROZEN_LIQ_SHIELD" if cfg.liquidity_frozen_scale <= 0.0 else "FROZEN_LIQ_HALF"
    else:
        regime_label = "NORMAL_EQUITY"

    effective_capital = (
        float(acct_state["portfolio_value"])
        if (acct_state is not None and np.isfinite(acct_state["portfolio_value"]) and acct_state["portfolio_value"] > 0.0)
        else float(cfg.initial_capital)
    )
    amt_tail = np.where(amount_p[-20:] > 0.0, amount_p[-20:], np.nan)
    amt_cnt = np.sum(np.isfinite(amt_tail), axis=0)
    adv_20d = np.where(amt_cnt > 0, np.nansum(amt_tail, axis=0) / np.maximum(amt_cnt, 1), np.nan)

    etf_px = _latest_etf_prices(cfg.macro_etf_dir, [str(s) for s in last_sh.index])

    rows: list[dict[str, Any]] = []
    eq_sum = 0.0
    liq_warnings: list[str] = []
    for idx in np.flatnonzero(last_eq > 1e-4):
        w_val = float(last_eq[idx])
        eq_sum += w_val
        sym = symbols[int(idx)]
        px = float(close_p[-1, idx])
        target_notional = w_val * effective_capital
        est_shares = int(np.floor(target_notional / px / 100.0) * 100) if (np.isfinite(px) and px > 0.0) else 0
        adv = float(adv_20d[idx])
        adv_pct = round(target_notional / adv * 100.0, 3) if (np.isfinite(adv) and adv > 0.0) else np.nan
        if np.isfinite(adv_pct) and adv_pct > 5.0:
            liq_warnings.append(f"{sym} ({adv_pct:.2f}% of 20d ADV)")
        rows.append(
            {
                "signal_date": sig_date_str,
                "symbol": sym,
                "asset_class": "equity",
                "target_weight": round(w_val, 6),
                "regime": regime_label,
                "est_shares": est_shares,
                "adv_pct": adv_pct,
            }
        )

    idle_cash = max(0.0, 1.0 - eq_sum)
    if idle_cash > 1e-4:
        for etf_sym, w_etf in last_sh.items():
            eff_w = idle_cash * float(w_etf)
            if eff_w > 1e-4:
                sym = str(etf_sym)
                px = etf_px.get(sym, np.nan)
                target_notional = eff_w * effective_capital
                est_shares = int(np.floor(target_notional / px / 100.0) * 100) if (np.isfinite(px) and px > 0.0) else 0
                rows.append(
                    {
                        "signal_date": sig_date_str,
                        "symbol": sym,
                        "asset_class": "macro_etf",
                        "target_weight": round(eff_w, 6),
                        "regime": regime_label,
                        "est_shares": est_shares,
                        "adv_pct": np.nan,
                    }
                )

    out_df = pd.DataFrame(rows).sort_values(["asset_class", "target_weight"], ascending=[True, False]).reset_index(drop=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "latest_target_weights.csv"

    new_syms = set(out_df["symbol"].astype(str))
    diff_vs_account: dict[str, list[str]] | None = None
    if acct_state is not None:
        held_syms = set(acct_state["held_symbols"])
        diff_vs_account = {
            "buy": sorted(new_syms - held_syms),
            "sell": sorted(held_syms - new_syms),
            "hold": sorted(new_syms & held_syms),
        }

    diff_info: dict[str, list[str]] = {"buy": [], "sell": [], "hold": []}
    if csv_path.exists():
        try:
            prev_df = pd.read_csv(csv_path)
            prev_syms = set(prev_df.loc[prev_df["target_weight"] > 1e-4, "symbol"].astype(str))
            diff_info["buy"] = sorted(new_syms - prev_syms)
            diff_info["sell"] = sorted(prev_syms - new_syms)
            diff_info["hold"] = sorted(new_syms & prev_syms)
        except Exception:
            pass

    out_df.to_csv(csv_path, index=False)
    summary = {
        "signal_date": sig_date_str,
        "regime": regime_label,
        "model_architecture": cfg.model_architecture,
        "hetero_lgbm_weight": cfg.hetero_lgbm_weight if cfg.model_architecture == "right_tail_hetero_tree" else 0.0,
        "max_entry_ret5": cfg.max_entry_ret5,
        "portfolio_allocator": cfg.portfolio_allocator,
        "selection_mode": selection_mode,
        "effective_capital": round(effective_capital, 2),
        "requested_liquidity_mode": cfg.liquidity_regime_mode,
        "effective_liquidity_mode": effective_liq_mode,
        "latest_margin_fresh": latest_margin_fresh,
        "equity_weight_sum": round(eq_sum, 4),
        "shield_weight_sum": round(idle_cash, 4),
        "n_positions": int(len(out_df)),
        "live_st_excluded": live_st_excluded,
        "chase_guard_excluded": chase_guard_excluded,
        "liquidity_warnings": liq_warnings,
        "diff_vs_account": diff_vs_account,
        "diff_vs_prev_csv": diff_info,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "csv_path": str(csv_path),
    }
    (output_dir / "latest_signal_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if verbose:
        print("\n" + "=" * 96)
        print(
            f"LIVE TARGET WEIGHTS | signal_date={sig_date_str} | regime={regime_label} | "
            f"arch={cfg.model_architecture} | allocator={cfg.portfolio_allocator} | mode={selection_mode} | "
            f"capital={effective_capital:,.0f} | liq={effective_liq_mode} (margin_fresh={latest_margin_fresh}) | "
            f"{summary['elapsed_sec']}s"
        )
        print("=" * 96)
        print(out_df.to_string(index=False))
        if liq_warnings:
            print(f"\n[LIQUIDITY WARN] Exceeds 5% of 20d ADV: {', '.join(liq_warnings)}")
        if diff_vs_account is not None:
            print(
                f"\nOrders vs REAL SuperMind Account -> SELL: {diff_vs_account['sell']} | "
                f"BUY: {diff_vs_account['buy']} | HOLD: {len(diff_vs_account['hold'])}"
            )
        elif diff_info["buy"] or diff_info["sell"]:
            print(f"\nChanges vs prior CSV -> SELL: {diff_info['sell']} | BUY: {diff_info['buy']}")
        else:
            print("\nNo position changes vs prior CSV (or first run).")
        print(f"Saved CSV -> {csv_path}")

    return out_df, summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fast daily live signal generator for the 85f right-tail heterogeneous small-cap ML strategy."
    )
    p.add_argument("--panel-path", type=Path, default=DEFAULT_PANEL_PATH)
    p.add_argument("--hetero-path", type=Path, default=DEFAULT_HETERO_PATH)
    p.add_argument("--extra-path", type=Path, default=DEFAULT_HETERO_EXTRA_PATH)
    p.add_argument("--etf-dir", type=Path, default=DEFAULT_MACRO_ETF_DIR)
    p.add_argument(
        "--account-state-csv",
        type=Path,
        default=None,
        help="Optional `current_account_state.csv` exported by SuperMind `after_trading` for zero-drift sizing.",
    )
    p.add_argument(
        "--arch",
        choices=("right_tail_hetero_tree", "right_tail_extratrees", "legacy_lowvol_three_tree"),
        default="right_tail_hetero_tree",
        help="Model architecture (default: right_tail_hetero_tree 65% ET + 35% LGBM).",
    )
    p.add_argument(
        "--allocator",
        choices=("cov_l1_convex", "buffered_topk"),
        default="cov_l1_convex",
        help="Portfolio allocator: cov_l1_convex (default champion) or buffered_topk (legacy equal-weight).",
    )
    p.add_argument("--features", choices=("extended", "core"), default="extended")
    p.add_argument("--liquidity-mode", choices=("margin_open", "margin_lag1", "market_amount", "off"), default="margin_open")
    p.add_argument("--shield", choices=("domestic_plus_energy", "domestic_core", "bond_gold_trend"), default="domestic_plus_energy")
    p.add_argument("--shield-weighting", choices=("inv_vol", "ew"), default="inv_vol")
    p.add_argument("--tail-days", type=int, default=760, help="Recent trading days to load (default 760 ~ 3 yrs).")
    p.add_argument("--score-days", type=int, default=65, help="Tail days to score for replay continuity.")
    p.add_argument("--n-seeds", type=int, default=4)
    p.add_argument("--num-threads", type=int, default=4)
    p.add_argument("--no-margin-fallback", action="store_true", help="Disable automatic fallback from margin_open to margin_lag1.")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_EQUITY_OUTPUT_DIR)
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    base_kwargs = dict(
        equity_data_dir=args.panel_path.parent,
        panel_filename=args.panel_path.name,
        hetero_filename=args.hetero_path.name,
        hetero_extra_filename=args.extra_path.name,
        macro_etf_dir=args.etf_dir,
        feature_set=args.features,
        liquidity_regime_mode=args.liquidity_mode,
        shield_pool=args.shield,
        shield_weighting=args.shield_weighting,
        n_seeds=args.n_seeds,
        num_threads=args.num_threads,
    )
    if args.arch == "legacy_lowvol_three_tree":
        cfg = SmallCapMLConfig.legacy_lowvol_baseline(**base_kwargs)
    elif args.arch == "right_tail_extratrees":
        cfg = SmallCapMLConfig.single_extratrees_baseline(portfolio_allocator=args.allocator, **base_kwargs)
    else:
        cfg = SmallCapMLConfig(portfolio_allocator=args.allocator, **base_kwargs)
    generate_live_signals(
        cfg,
        output_dir=args.output_dir,
        account_state_csv=args.account_state_csv,
        tail_days=args.tail_days,
        score_days=args.score_days,
        auto_margin_fallback=not args.no_margin_fallback,
        verbose=True,
    )


if __name__ == "__main__":
    main()
