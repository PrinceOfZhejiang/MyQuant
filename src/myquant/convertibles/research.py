"""China A-share Convertible Bond (CB) 10-strategy research & complementarity lab.

Strictly causal, survivorship-bias-free research framework designed to run either:
- Standalone against a CB `.npz` panel, or
- Jointly against the production A-share equity archive (`research_panel_2018_2026.npz`)
  and macro ETF archive, benchmarking all 10 CB strategies against the latest upgraded
  Right-Tail ExtraTrees Small-Cap Champion (`SmallCapMLConfig`).

Key realism guarantees:
- Zero survivorship bias: includes all historical redeemed, matured, and delisted CBs.
- Strict causal forced-redemption exclusion: exits at T+1 open once `date >= NOTICE_DATE_SH`.
- Authentic CB execution physics: `next_open`, `lot_size=10` (1 hand = 10 bonds), `0 bps`
  stamp duty, `1.0 bps` commission, `8 bps` realistic + `20 bps` stress slippage, `5%` ADV cap,
  and authentic post-2022-08-01 +/-20% daily price limits.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import gc
from pathlib import Path
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from myquant.convertibles.data import (
    DEFAULT_CB_DATA_DIR,
    DEFAULT_CB_PANEL_FILENAME,
    build_cb_research_panel,
)
from myquant.core.engine import SimConfig, simulate_exposures
from myquant.core.panel import MarketPanel
from myquant.core.utils import ensure_utc
from myquant.equities.config import SmallCapMLConfig
from myquant.equities.features import fast_cs_rank, rolling_mean, rolling_std
from myquant.equities.macro_shield import build_macro_shield, overlay_idle_cash_with_etf
from myquant.equities.models import _compute_refit_boundaries, build_open_to_open_target, probit_rank_score
from myquant.equities.strategy import (
    compute_perf_summary,
    compute_yearly_returns,
    run_smallcap_ml_backtest,
)

CB_CRISIS_WINDOWS: tuple[tuple[str, str, str], ...] = (
    ("2018_trade_war_bear", "2018-01-02", "2018-12-28"),
    ("2022_spring_crash", "2022-01-04", "2022-04-29"),
    ("2024_microcap_crunch", "2024-01-02", "2024-02-08"),
    ("2024_cb_credit_panic", "2024-05-06", "2024-08-30"),
    ("2024_sep_policy_surge", "2024-09-18", "2024-10-31"),
    ("2025_2026_recent_cycle", "2025-01-02", "2026-12-31"),
)


@dataclass(frozen=True)
class CBStrategyMeta:
    name: str
    family: str
    description: str


CB_STRATEGY_CATALOG: tuple[CBStrategyMeta, ...] = (
    CBStrategyMeta("cb_double_low_classic", "1_classic_double_low", "Classic double-low (close + conv_premium_pct), Top-20, 5d rebal"),
    CBStrategyMeta("cb_triple_low_small_scale", "1_classic_double_low", "Triple-low (low price + low premium + low remaining scale), Top-20, 5d"),
    CBStrategyMeta("cb_low_price_bond_floor", "2_defensive_bond_floor", "Bond-floor value (close 88..122 + low pure-bond premium + small scale)"),
    CBStrategyMeta("cb_low_premium_elastic", "3_offensive_convexity", "Low-premium convex call (premium <= 30%, close <= 145, small scale + 5d rev)"),
    CBStrategyMeta("cb_small_scale_reversal", "4_mean_reversion", "Bottom-50% remaining scale + double-low + 5d/10d short-term reversal"),
    CBStrategyMeta("cb_high_freq_t2_reversal", "4_mean_reversion", "Fast T+2 zero-stamp-duty double-low + small scale + 3d reversal"),
    CBStrategyMeta("cb_multifactor_balanced", "5_multifactor", "6-factor balanced rank blend (double-low, scale, bond-floor, rev, low-vol, low-turn)"),
    CBStrategyMeta("cb_multifactor_stock_guard", "5_multifactor", "6-factor balanced + underlying A-share causal ST / PIT distress / price>=2.5 guard"),
    CBStrategyMeta("cb_walkforward_ml_et", "6_cb_ml", "31-feature strictly PIT walk-forward ExtraTrees (5/10/20d open-to-open CB excess return)"),
    CBStrategyMeta("cb_ml_clean_cap150", "6_cb_ml", "31-feature strictly PIT CB ML restricted to close<=150 & amt20>=10M (zero >150 bubble CBs)"),
    CBStrategyMeta("cb_ml_with_macro_shield", "6_cb_ml", "CB walk-forward ML + causal CB trend/credit-panic filter -> macro ETF shield"),
)


def resolve_cb_panel_path(
    cb_panel_path: Path | str | None,
    *,
    cfg: SmallCapMLConfig | None = None,
    output_dir: Path | None = None,
) -> Path | None:
    """Locate an existing CB `.npz` research panel across local and Kaggle mount paths."""
    candidates: list[Path] = []
    if cb_panel_path is not None:
        candidates.append(Path(cb_panel_path))
    if cfg is not None:
        candidates.append(cfg.equity_data_dir / DEFAULT_CB_PANEL_FILENAME)
        candidates.append(cfg.equity_data_dir.parent / "convertibles" / DEFAULT_CB_PANEL_FILENAME)
    if output_dir is not None:
        candidates.append(Path(output_dir) / DEFAULT_CB_PANEL_FILENAME)
    candidates.append(DEFAULT_CB_DATA_DIR / DEFAULT_CB_PANEL_FILENAME)

    for cand in candidates:
        if cand.exists():
            return cand

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        hits = list(kaggle_input.rglob(DEFAULT_CB_PANEL_FILENAME))
        if hits:
            return hits[0]
    return None


def cb_arrays_to_market_panel(
    cb_data: dict[str, np.ndarray],
    idx_slice: np.ndarray | None = None,
) -> MarketPanel:
    """Build a `MarketPanel` from CB `.npz` arrays with authentic CB microstructure masks."""
    dates = pd.DatetimeIndex(pd.to_datetime(cb_data["dates_ns"], unit="ns", utc=True), name="datetime")
    symbols = [str(s) for s in cb_data["symbols"]]
    sl = slice(None) if idx_slice is None else idx_slice
    return MarketPanel(
        dates=dates[sl],
        symbols=symbols,
        open=np.asarray(cb_data["open"][sl], dtype=np.float64),
        high=np.asarray(cb_data["high"][sl], dtype=np.float64),
        low=np.asarray(cb_data["low"][sl], dtype=np.float64),
        close=np.asarray(cb_data["close"][sl], dtype=np.float64),
        volume=np.asarray(cb_data["volume"][sl], dtype=np.float64),
        amount=np.asarray(cb_data["amount"][sl], dtype=np.float64),
        returns=np.asarray(cb_data["returns"][sl], dtype=np.float64),
        volatility=np.asarray(cb_data["volatility"][sl], dtype=np.float64),
        traded=np.asarray(cb_data["traded"][sl], dtype=bool),
        eligible=np.asarray(cb_data["eligible"][sl], dtype=bool),
        limit_up=np.asarray(cb_data["limit_up"][sl], dtype=bool),
        limit_down=np.asarray(cb_data["limit_down"][sl], dtype=bool),
        limit_up_open=np.asarray(cb_data["limit_up_open"][sl], dtype=bool),
        limit_down_open=np.asarray(cb_data["limit_down_open"][sl], dtype=bool),
        turnover_rate=np.asarray(cb_data["turnover_rate"][sl], dtype=np.float64),
    )


def build_underlying_stock_context(
    cb_dates: pd.DatetimeIndex,
    cb_stock_symbols: list[str],
    cfg: SmallCapMLConfig | None,
) -> dict[str, np.ndarray]:
    """Align strictly causal underlying A-share stock risk guard & momentum onto CB dates.

    Computes causal ST detection (60-day +/-4.7% daily band), low-price (< 2.5 RMB) guard,
    and PIT earnings-warning landmine exclusion when `cfg.panel_path` exists.
    """
    n_t = len(cb_dates)
    n_cb = len(cb_stock_symbols)
    safe_mask = np.ones((n_t, n_cb), dtype=bool)
    stock_ret5 = np.full((n_t, n_cb), np.nan, dtype=np.float32)
    stock_ret20 = np.full((n_t, n_cb), np.nan, dtype=np.float32)
    stock_vol20 = np.full((n_t, n_cb), np.nan, dtype=np.float32)
    matched_count = 0

    if cfg is None or not cfg.panel_path.exists():
        return {
            "stock_safe_mask": safe_mask,
            "stock_ret5": stock_ret5,
            "stock_ret20": stock_ret20,
            "stock_vol20": stock_vol20,
            "matched_count": np.array([0], dtype=np.int64),
        }

    with np.load(cfg.panel_path, allow_pickle=False) as zp:
        eq_dates = pd.DatetimeIndex(pd.to_datetime(zp["dates_ns"], unit="ns", utc=True), name="datetime")
        eq_syms = [str(s) for s in zp["symbols"]]
        sym_to_eq = {s: idx for idx, s in enumerate(eq_syms)}
        cb_to_eq_pairs = [(j, sym_to_eq[s]) for j, s in enumerate(cb_stock_symbols) if s in sym_to_eq]
        if not cb_to_eq_pairs:
            return {
                "stock_safe_mask": safe_mask,
                "stock_ret5": stock_ret5,
                "stock_ret20": stock_ret20,
                "stock_vol20": stock_vol20,
                "matched_count": np.array([0], dtype=np.int64),
            }

        unique_eq_cols = sorted({eq_idx for _, eq_idx in cb_to_eq_pairs})
        eq_col_remap = {eq_idx: k for k, eq_idx in enumerate(unique_eq_cols)}
        eq_close = zp["close"][:, unique_eq_cols].astype(np.float64)
        eq_high = zp["high"][:, unique_eq_cols].astype(np.float64)
        eq_low = zp["low"][:, unique_eq_cols].astype(np.float64)
        eq_ret = zp["returns"][:, unique_eq_cols].astype(np.float64)
        eq_traded = zp["traded"][:, unique_eq_cols].astype(bool)

    # Optional PIT earnings warning landmine mask aligned to equity dates
    eq_landmine = np.zeros_like(eq_traded, dtype=bool)
    if cfg.hetero_extra_path.exists():
        try:
            with np.load(cfg.hetero_extra_path, allow_pickle=True) as zh2:
                if "yjyg_landmine" in zh2.files:
                    lm = zh2["yjyg_landmine"][:, unique_eq_cols]
                    eq_landmine = np.isfinite(lm) & (lm > 0.5)
        except Exception:
            pass

    # Strictly causal ST detection: 60-day rolling evidence of ~5% daily cap without >5.6% moves
    prev_c = np.vstack([np.full((1, eq_close.shape[1]), np.nan), eq_close[:-1]])
    abs_r = np.abs(eq_ret)
    near_5pct = eq_traded & (abs_r >= 0.046) & (abs_r <= 0.055)
    above_56 = eq_traded & (
        (abs_r > 0.056)
        | (np.isfinite(prev_c) & (prev_c > 0.0) & ((eq_high / np.maximum(prev_c, 1e-8) - 1.0) > 0.056))
        | (np.isfinite(prev_c) & (prev_c > 0.0) & ((eq_low / np.maximum(prev_c, 1e-8) - 1.0) < -0.056))
    )
    cnt_5 = pd.DataFrame(near_5pct.astype(np.float32)).rolling(60, min_periods=1).sum().to_numpy()
    cnt_hi = pd.DataFrame(above_56.astype(np.float32)).rolling(60, min_periods=1).sum().to_numpy()
    causal_st = (cnt_5 >= 2.0) & (cnt_hi == 0.0)

    eq_safe = (~causal_st) & (~eq_landmine) & ((~eq_traded) | (eq_close >= float(cfg.min_close)))

    # Strictly causal underlying stock returns & volatility
    eq_c_df = pd.DataFrame(eq_close)
    eq_r5 = eq_c_df.pct_change(5, fill_method=None).to_numpy(dtype=np.float32)
    eq_r20 = eq_c_df.pct_change(20, fill_method=None).to_numpy(dtype=np.float32)
    eq_v20 = pd.DataFrame(eq_ret).rolling(20, min_periods=5).std().to_numpy(dtype=np.float32)

    # Strictly causal date alignment: each CB date t sees the latest equity date <= t
    eq_ns = eq_dates.as_unit("ns").asi8
    cb_ns = cb_dates.as_unit("ns").asi8
    pos = np.searchsorted(eq_ns, cb_ns, side="right") - 1
    valid_pos = pos >= 0
    pos_clamped = np.clip(pos, 0, len(eq_dates) - 1)

    for cb_j, eq_idx in cb_to_eq_pairs:
        k = eq_col_remap[eq_idx]
        matched_count += 1
        safe_mask[valid_pos, cb_j] = eq_safe[pos_clamped[valid_pos], k]
        stock_ret5[valid_pos, cb_j] = eq_r5[pos_clamped[valid_pos], k]
        stock_ret20[valid_pos, cb_j] = eq_r20[pos_clamped[valid_pos], k]
        stock_vol20[valid_pos, cb_j] = eq_v20[pos_clamped[valid_pos], k]

    del eq_close, eq_high, eq_low, eq_ret, eq_traded, eq_safe, eq_r5, eq_r20, eq_v20
    gc.collect()

    return {
        "stock_safe_mask": safe_mask,
        "stock_ret5": stock_ret5,
        "stock_ret20": stock_ret20,
        "stock_vol20": stock_vol20,
        "matched_count": np.array([matched_count], dtype=np.int64),
    }


def build_causal_cb_universe(
    cb_data: dict[str, np.ndarray],
    stock_safe_mask: np.ndarray | None = None,
    *,
    min_amt_20d: float = 5_000_000.0,
    min_days_listed: float = 5.0,
    min_ytm_days: float = 30.0,
    min_close: float = 80.0,
    max_close: float = 300.0,
) -> dict[str, np.ndarray]:
    """Construct strictly causal CB liquid/tradable pools and hard risk-exit masks."""
    close = np.asarray(cb_data["close"], dtype=np.float64)
    amount = np.asarray(cb_data["amount"], dtype=np.float64)
    traded = np.asarray(cb_data["traded"], dtype=bool)
    days_listed = np.asarray(cb_data["days_listed"], dtype=np.float64)
    ytm = np.asarray(cb_data["years_to_maturity"], dtype=np.float64)
    notice_redeem = np.asarray(cb_data["notice_redeem_announced"], dtype=bool)
    conv_prem = np.asarray(cb_data["conv_premium_pct"], dtype=np.float64)
    rem_mv = np.asarray(cb_data["rem_mv_rmb"], dtype=np.float64)

    amt_20 = rolling_mean(np.where(traded, amount, 0.0), 20, min_p=3)
    ytm_ok = (~np.isfinite(ytm)) | (ytm >= (min_ytm_days / 365.25))
    price_ok = np.isfinite(close) & (close >= min_close) & (close <= max_close)
    val_ok = np.isfinite(conv_prem) & np.isfinite(rem_mv) & (rem_mv > 0.0)
    listed_ok = (~np.isfinite(days_listed)) | (days_listed >= min_days_listed)

    base_pool = traded & listed_ok & (amt_20 >= min_amt_20d) & (~notice_redeem) & ytm_ok & price_ok & val_ok
    # Hard safety exit gate enforced every single trading day (even between rebalance days)
    hard_safe_mask = (~notice_redeem) & ytm_ok & np.isfinite(close) & (close >= 75.0)

    if stock_safe_mask is not None:
        st_ok = np.asarray(stock_safe_mask, dtype=bool)
    else:
        st_ok = np.ones_like(base_pool, dtype=bool)

    # Strictly Point-in-Time underlying stock risk guard only (never use static latest rating_score!)
    stock_guarded_pool = base_pool & st_ok
    hard_safe_stock_guarded = hard_safe_mask & st_ok

    return {
        "amt_20": amt_20,
        "base_pool": base_pool,
        "stock_guarded_pool": stock_guarded_pool,
        "hard_safe_mask": hard_safe_mask,
        "hard_safe_stock_guarded": hard_safe_stock_guarded,
    }


def build_cb_buffered_topk_weights(
    score: np.ndarray,
    eligible_pool: np.ndarray,
    hard_safe_mask: np.ndarray,
    *,
    top_k: int = 20,
    sell_buffer_k: int = 30,
    min_hold_days: int = 5,
    check_every: int = 5,
    inv_vol_arr: np.ndarray | None = None,
) -> np.ndarray:
    """Build strictly causal buffered top-K CB portfolio weights with daily hard-risk exit.

    Between scheduled rebalance days (`check_every`), existing positions are kept intact
    EXCEPT any bond that triggers `~hard_safe_mask` (forced-redemption announcement,
    approaching maturity < 30d, or distressed price < 75), which is exited immediately
    at the next open.
    """
    n_t, n_s = score.shape
    weights = np.zeros((n_t, n_s), dtype=np.float64)
    held: set[int] = set()
    hold_age: dict[int, int] = {}

    for t in range(n_t):
        elig_t = eligible_pool[t]
        safe_t = hard_safe_mask[t]
        sc_t = score[t]

        # 1. Mandatory daily risk exit (forced redemption / near maturity / credit floor breach)
        forced_out = [j for j in held if not safe_t[j]]
        for j in forced_out:
            held.discard(j)
            hold_age.pop(j, None)

        for j in list(held):
            hold_age[j] = hold_age.get(j, 0) + 1

        # 2. Scheduled rebalance (or fill if portfolio is empty / shrunk below half of top_k)
        do_rebal = (t % check_every == 0) or (len(held) < max(1, top_k // 2))
        if do_rebal:
            cand_idx = np.flatnonzero(elig_t & np.isfinite(sc_t))
            if len(cand_idx) > 0:
                order = cand_idx[np.argsort(-sc_t[cand_idx], kind="mergesort")]
                rank_map = {int(j): r for r, j in enumerate(order)}
                eff_k = min(top_k, len(order))
                eff_buf = max(eff_k, sell_buffer_k)

                kept: list[int] = []
                for j in sorted(held):
                    if not elig_t[j]:
                        # Exit ineligible bond unless still safe & under min_hold_days
                        if safe_t[j] and hold_age.get(j, 0) < min_hold_days:
                            kept.append(j)
                        continue
                    r = rank_map.get(j, 10**9)
                    if r < eff_buf or hold_age.get(j, 0) < min_hold_days:
                        kept.append(j)

                # If too many held bonds survived (e.g. eff_k shrank), keep highest-ranked
                if len(kept) > eff_k:
                    kept.sort(key=lambda j: rank_map.get(j, 10**9))
                    kept = kept[:eff_k]

                new_held = set(kept)
                for j in order:
                    if len(new_held) >= eff_k:
                        break
                    ji = int(j)
                    if ji not in new_held:
                        new_held.add(ji)

                for j in list(hold_age.keys()):
                    if j not in new_held:
                        hold_age.pop(j, None)
                for j in new_held:
                    if j not in hold_age:
                        hold_age[j] = 1
                held = new_held
            else:
                held.clear()
                hold_age.clear()

        if held:
            idx_list = sorted(held)
            if inv_vol_arr is not None:
                v = np.asarray([inv_vol_arr[t, j] for j in idx_list], dtype=np.float64)
                v = np.where(np.isfinite(v) & (v > 1e-4), v, 0.015)
                raw_w = 1.0 / v
                raw_w = raw_w / np.sum(raw_w)
                for j, wv in zip(idx_list, raw_w):
                    weights[t, j] = float(wv)
            else:
                w_eq = 1.0 / float(len(idx_list))
                for j in idx_list:
                    weights[t, j] = w_eq

    return weights


def build_cb_feature_matrix(
    cb_data: dict[str, np.ndarray],
    univ: dict[str, np.ndarray],
    stock_ctx: dict[str, np.ndarray],
) -> tuple[np.ndarray, list[str]]:
    """Build 31 strictly Point-in-Time causal cross-sectional rank-normalized CB features `(T, N, F)`."""
    close = np.asarray(cb_data["close"], dtype=np.float64)
    open_p = np.asarray(cb_data["open"], dtype=np.float64)
    high = np.asarray(cb_data["high"], dtype=np.float64)
    low = np.asarray(cb_data["low"], dtype=np.float64)
    amount = np.asarray(cb_data["amount"], dtype=np.float64)
    ret = np.asarray(cb_data["returns"], dtype=np.float64)
    traded = np.asarray(cb_data["traded"], dtype=bool)
    conv_val = np.asarray(cb_data["conv_value"], dtype=np.float64)
    pure_val = np.asarray(cb_data["pure_bond_value"], dtype=np.float64)
    conv_prem = np.asarray(cb_data["conv_premium_pct"], dtype=np.float64)
    pure_prem = np.asarray(cb_data["pure_bond_premium_pct"], dtype=np.float64)
    rem_mv = np.asarray(cb_data["rem_mv_rmb"], dtype=np.float64)
    rem_face = np.asarray(cb_data["rem_face_rmb"], dtype=np.float64)
    turnover = np.asarray(cb_data["turnover_rate"], dtype=np.float64)
    ytm = np.asarray(cb_data["years_to_maturity"], dtype=np.float64)
    days_listed = np.asarray(cb_data["days_listed"], dtype=np.float64)
    issue_yi = np.asarray(cb_data["issue_scale_yi"], dtype=np.float64)

    pool = univ["base_pool"]
    n_t, n_s = close.shape

    def _pct_chg(arr: np.ndarray, k: int) -> np.ndarray:
        out = np.full_like(arr, np.nan)
        if k < n_t:
            prev = arr[:-k]
            cur = arr[k:]
            ok = np.isfinite(prev) & (prev > 1e-6) & np.isfinite(cur)
            out[k:] = np.where(ok, cur / np.where(ok, prev, 1.0) - 1.0, np.nan)
        return out

    double_low = close + conv_prem
    log_rem_mv = np.where(np.isfinite(rem_mv) & (rem_mv > 0.0), np.log(rem_mv), np.nan)
    unconv_ratio = np.where(
        np.isfinite(rem_face) & np.isfinite(issue_yi)[None, :] & (issue_yi[None, :] > 0.0),
        rem_face / (issue_yi[None, :] * 1e8),
        np.nan,
    )
    bond_floor_ratio = np.where(np.isfinite(pure_val) & (pure_val > 1.0), close / pure_val, np.nan)
    parity_ratio = np.where(np.isfinite(conv_val) & (conv_val > 1.0), conv_val / 100.0, np.nan)
    # Convexity proxy: sweet spot where conversion value is near pure bond floor (balanced zone)
    balance_dist = np.where(
        np.isfinite(conv_val) & np.isfinite(pure_val) & (pure_val > 1.0),
        -np.abs(np.log(np.maximum(conv_val, 1.0) / pure_val)),
        np.nan,
    )
    # Implied YTM-like rough coupon/floor discount: (100 - close) / max(ytm, 0.5)
    floor_pull_pa = np.where(
        np.isfinite(ytm) & (ytm > 0.1),
        (100.0 - close) / np.maximum(ytm, 0.5),
        np.nan,
    )

    ret_1 = np.where(traded, ret, np.nan)
    ret_3 = _pct_chg(close, 3)
    ret_5 = _pct_chg(close, 5)
    ret_10 = _pct_chg(close, 10)
    ret_20 = _pct_chg(close, 20)
    ret_60 = _pct_chg(close, 60)

    conv_ret_5 = _pct_chg(conv_val, 5)
    conv_ret_20 = _pct_chg(conv_val, 20)
    # CB lag vs underlying conversion value (positive => CB lagged behind rallying stock)
    cb_lag_5 = conv_ret_5 - ret_5
    cb_lag_20 = conv_ret_20 - ret_20

    prem_chg_5 = np.full_like(conv_prem, np.nan)
    if n_t > 5:
        prem_chg_5[5:] = conv_prem[5:] - conv_prem[:-5]
    prem_chg_20 = np.full_like(conv_prem, np.nan)
    if n_t > 20:
        prem_chg_20[20:] = conv_prem[20:] - conv_prem[:-20]

    vol_10 = rolling_std(ret_1, 10, min_p=4)
    vol_20 = rolling_std(ret_1, 20, min_p=6)
    intraday_amp = np.where(traded & (close > 0.0), (high - low) / close, np.nan)
    amp_10 = rolling_mean(intraday_amp, 10, min_p=3)
    overnight_gap = np.where(
        traded & (close > 0.0) & (open_p > 0.0),
        (close - open_p) / open_p,
        np.nan,
    )
    intraday_rev_5 = rolling_mean(overnight_gap, 5, min_p=2)

    amt_5 = rolling_mean(np.where(traded, amount, 0.0), 5, min_p=2)
    amt_20 = univ["amt_20"]
    log_amt_20 = np.where(amt_20 > 0.0, np.log(np.maximum(amt_20, 1.0)), np.nan)
    amt_ratio_5_20 = np.where(amt_20 > 1e4, amt_5 / np.maximum(amt_20, 1.0), np.nan)
    turn_20 = rolling_mean(np.where(traded, turnover, np.nan), 20, min_p=4)

    # Underlying stock momentum & volatility (NaN safely rank-centered to 0.0 when equity archive absent)
    st_r5 = np.asarray(stock_ctx["stock_ret5"], dtype=np.float64)
    st_r20 = np.asarray(stock_ctx["stock_ret20"], dtype=np.float64)
    st_v20 = np.asarray(stock_ctx["stock_vol20"], dtype=np.float64)

    raw_feats: list[tuple[str, np.ndarray]] = [
        ("neg_close", -close),
        ("neg_conv_prem", -conv_prem),
        ("neg_double_low", -double_low),
        ("neg_pure_prem", -pure_prem),
        ("neg_bond_floor_ratio", -bond_floor_ratio),
        ("parity_ratio", parity_ratio),
        ("balance_dist", balance_dist),
        ("floor_pull_pa", floor_pull_pa),
        ("neg_log_rem_mv", -log_rem_mv),
        ("unconv_ratio", unconv_ratio),
        ("ytm", ytm),
        ("log_days_listed", np.where(days_listed >= 0.0, np.log1p(np.maximum(days_listed, 0.0)), np.nan)),
        ("neg_ret_3", -ret_3),
        ("neg_ret_5", -ret_5),
        ("neg_ret_10", -ret_10),
        ("neg_ret_20", -ret_20),
        ("ret_60", ret_60),
        ("cb_lag_5", cb_lag_5),
        ("cb_lag_20", cb_lag_20),
        ("neg_prem_chg_5", -prem_chg_5),
        ("neg_prem_chg_20", -prem_chg_20),
        ("neg_vol_10", -vol_10),
        ("neg_vol_20", -vol_20),
        ("neg_amp_10", -amp_10),
        ("neg_intraday_rev_5", -intraday_rev_5),
        ("neg_turn_20", -turn_20),
        ("amt_ratio_5_20", amt_ratio_5_20),
        ("log_amt_20", log_amt_20),
        ("neg_st_r5", -st_r5),
        ("st_r20", st_r20),
        ("neg_st_v20", -st_v20),
    ]

    n_f = len(raw_feats)
    X = np.zeros((n_t, n_s, n_f), dtype=np.float32)
    names: list[str] = []
    for k, (fname, arr) in enumerate(raw_feats):
        names.append(fname)
        r = fast_cs_rank(arr, pool)
        X[:, :, k] = np.where(np.isfinite(r), r - 0.5, 0.0).astype(np.float32)
    return X, names


def run_cb_walkforward_extratrees(
    X: np.ndarray,
    train_pool: np.ndarray,
    open_p: np.ndarray,
    traded: np.ndarray,
    limit_up_open: np.ndarray,
    dates: pd.DatetimeIndex,
    *,
    horizons: tuple[int, ...] = (5, 10, 20),
    horizon_weights: tuple[float, ...] = (0.30, 0.45, 0.25),
    refit_months: int = 2,
    train_window: int = 480,
    half_life: float = 240.0,
    n_seeds: int = 2,
    num_threads: int = 4,
    predict_start_idx: int = 0,
) -> np.ndarray:
    """Train strictly causal walk-forward ExtraTrees ensemble on multi-horizon CB excess returns."""
    n_t, n_s, n_f = X.shape
    boundaries = _compute_refit_boundaries(dates, refit_months)

    # Precompute strictly causal open-to-open cross-sectionally demeaned targets
    targets: dict[int, np.ndarray] = {}
    for h in horizons:
        raw_t = build_open_to_open_target(open_p, traded, limit_up_open, h)
        # Cross-sectional demean within train_pool (strictly date-t only)
        valid_t = train_pool & np.isfinite(raw_t)
        cnt_t = valid_t.sum(axis=1, keepdims=True)
        sum_t = np.where(valid_t, raw_t, 0.0).sum(axis=1, keepdims=True)
        cs_mean = np.where(cnt_t > 0, sum_t / np.maximum(cnt_t, 1), 0.0)
        targets[h] = np.clip(raw_t - cs_mean, -0.25, 0.45)

    combined = np.full((n_t, n_s), np.nan, dtype=np.float64)
    horiz_preds: dict[int, np.ndarray] = {h: np.full((n_t, n_s), np.nan, dtype=np.float64) for h in horizons}

    for h in horizons:
        tgt_h = targets[h]
        # Strict embargo: target at train day u resolves at open of u + h + 1 -> need u + h + 1 < t0
        embargo = h + 2
        pred_h = horiz_preds[h]

        for b_idx in range(len(boundaries)):
            t0 = int(boundaries[b_idx])
            t1 = int(boundaries[b_idx + 1]) if (b_idx + 1 < len(boundaries)) else n_t
            if t1 <= predict_start_idx:
                continue
            tr_end = t0 - embargo
            if tr_end < 30:
                continue
            tr_start = max(0, tr_end - train_window)

            # Gather causal training samples
            valid_tr = train_pool[tr_start : tr_end + 1] & np.isfinite(tgt_h[tr_start : tr_end + 1])
            n_samp = int(valid_tr.sum())
            if n_samp < 80:
                continue

            ti_rel, si = np.nonzero(valid_tr)
            X_tr = X[tr_start + ti_rel, si, :]
            y_tr = tgt_h[tr_start + ti_rel, si].astype(np.float32)
            age = (tr_end - (tr_start + ti_rel)).astype(np.float64)
            w_tr = np.exp(-np.log(2.0) * age / max(half_life, 1.0)).astype(np.float32)

            # Prediction slice
            p_start = max(t0, predict_start_idx)
            pred_mask = train_pool[p_start:t1]
            if not np.any(pred_mask):
                continue
            pi_rel, psi = np.nonzero(pred_mask)
            X_te = X[p_start + pi_rel, psi, :]

            min_leaf = min(80, max(15, n_samp // 25))
            seed_preds = np.zeros(len(pi_rel), dtype=np.float64)
            for s_i in range(n_seeds):
                params = {
                    "objective": "regression",
                    "boosting_type": "gbdt",
                    "extra_trees": True,
                    "learning_rate": 0.04,
                    "max_depth": 3,
                    "num_leaves": 8,
                    "min_data_in_leaf": int(min_leaf),
                    "lambda_l2": 150.0,
                    "feature_fraction": 0.75,
                    "bagging_fraction": 0.80,
                    "bagging_freq": 1,
                    "seed": 1007 + 97 * s_i + 13 * h,
                    "num_threads": int(num_threads),
                    "verbosity": -1,
                }
                dtrain = lgb.Dataset(X_tr, label=y_tr, weight=w_tr, free_raw_data=True)
                booster = lgb.train(params, dtrain, num_boost_round=85)
                seed_preds += booster.predict(X_te)
            seed_preds /= float(n_seeds)
            pred_h[p_start + pi_rel, psi] = seed_preds

    # Probit rank blend across horizons
    for h, hw in zip(horizons, horizon_weights):
        pr = probit_rank_score(horiz_preds[h], train_pool)
        combined = np.where(
            np.isfinite(combined),
            combined + hw * np.where(np.isfinite(pr), pr, 0.0),
            np.where(np.isfinite(pr), hw * pr, np.nan),
        )
    return combined


def build_cb_macro_panic_filter(
    cb_data: dict[str, np.ndarray],
    base_pool: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly causal CB market equal-weight index & credit-panic regime mask.

    Returns `(cb_market_ret, cb_in_panic)` where `cb_in_panic[t]` is True when the CB
    market is in a systemic credit/trend drawdown (EW CB index < MA60 AND either 20d
    drawdown < -6% or cross-sectional median CB price < 110).
    """
    close = np.asarray(cb_data["close"], dtype=np.float64)
    ret = np.asarray(cb_data["returns"], dtype=np.float64)
    n_t = close.shape[0]

    # Causal equal-weight CB market return (using previous day's pool membership)
    prev_pool = np.vstack([np.zeros((1, base_pool.shape[1]), dtype=bool), base_pool[:-1]])
    valid_r = prev_pool & np.isfinite(ret)
    cnt_r = valid_r.sum(axis=1)
    sum_r = np.where(valid_r, ret, 0.0).sum(axis=1)
    mkt_ret = np.where(cnt_r > 0, sum_r / np.maximum(cnt_r, 1), 0.0)
    mkt_ret = np.where(np.isfinite(mkt_ret), np.clip(mkt_ret, -0.25, 0.25), 0.0)
    mkt_nav = np.cumprod(1.0 + mkt_ret)

    ma60 = pd.Series(mkt_nav).rolling(60, min_periods=20).mean().to_numpy(dtype=np.float64)
    roll_pk = pd.Series(mkt_nav).rolling(60, min_periods=10).max().to_numpy(dtype=np.float64)
    dd60 = mkt_nav / np.maximum(roll_pk, 1e-8) - 1.0

    med_price = np.full(n_t, 115.0, dtype=np.float64)
    has_pool = base_pool.any(axis=1)
    if np.any(has_pool):
        masked_c = np.where(base_pool[has_pool], close[has_pool], np.nan)
        med_price[has_pool] = np.nanmedian(masked_c, axis=1)
    med_price = np.where(np.isfinite(med_price), med_price, 115.0)

    below_ma60 = np.isfinite(ma60) & (mkt_nav < ma60)
    raw_panic = below_ma60 & ((dd60 <= -0.05) | (med_price < 110.0))

    # 3-day minimum dwell state machine (reduces whipsaw)
    in_panic = np.zeros(n_t, dtype=bool)
    state = False
    dwell = 0
    for t in range(n_t):
        if not state:
            if raw_panic[t]:
                state = True
                dwell = 1
        else:
            dwell += 1
            if dwell >= 3 and (not below_ma60[t]):
                state = False
                dwell = 0
        in_panic[t] = state

    return mkt_ret, in_panic


def simulate_cb_strategy(
    panel_eval: MarketPanel,
    weights_eval: np.ndarray,
    *,
    name: str,
    slippage_bps: float = 8.0,
    commission_bps: float = 1.0,
    initial_capital: float = 1_000_000.0,
    trading_days_per_year: int = 242,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Simulate a convertible bond strategy with authentic China CB execution rules.

    Returns `(capital_return, open_leverage, annual_turnover)`.
    """
    sim_cfg = SimConfig(
        initial_capital=initial_capital,
        target_vol=0.25,
        use_instrument_vol_target=False,
        use_strategy_vol_target=False,
        max_leverage=1.0,
        allow_short=False,
        execution_price="next_open",
        rebalance_freq="daily",
        rebalance_buffer=0.015,
        lock_suspended=True,
        enforce_price_limits=True,
        lot_size=10,
        max_adv_pct=0.05,
        commission_bps=commission_bps,
        slippage_bps=slippage_bps,
        stamp_duty_bps=0.0,
        trading_days_per_year=trading_days_per_year,
    )
    res = simulate_exposures(panel_eval, weights_eval, sim_cfg, name=name)
    ret = res.portfolio["capital_return"].to_numpy(dtype=np.float64)
    open_lev = res.portfolio["open_leverage"].to_numpy(dtype=np.float64)
    ann_to = float(res.portfolio["turnover"].mean() * float(trading_days_per_year))
    return ret, open_lev, ann_to


def _perf_row(
    name: str,
    family: str,
    ret: np.ndarray,
    dates: pd.DatetimeIndex,
    is_slice: np.ndarray,
    oos_slice: np.ndarray,
    rec1y_slice: np.ndarray,
    ann_turnover: float,
    slip20_oos_sharpe: float | None,
    tdpy: int = 242,
) -> dict[str, Any]:
    s_all = pd.Series(ret, index=dates)
    m_all = compute_perf_summary(s_all, tdpy)
    m_is = compute_perf_summary(s_all.iloc[is_slice], tdpy) if np.any(is_slice) else {}
    m_oos = compute_perf_summary(s_all.iloc[oos_slice], tdpy) if np.any(oos_slice) else {}
    rec1y = float((np.prod(1.0 + ret[rec1y_slice]) - 1.0) * 100.0) if np.any(rec1y_slice) else 0.0
    return {
        "strategy": name,
        "family": family,
        "full_cagr_pct": round(float(m_all.get("CAGR%", 0.0)), 2),
        "full_sharpe": round(float(m_all.get("Sharpe", 0.0)), 2),
        "full_mdd_pct": round(float(m_all.get("MDD%", 0.0)), 2),
        "full_calmar": round(float(m_all.get("Calmar", 0.0)), 2),
        "is_sharpe": round(float(m_is.get("Sharpe", 0.0)), 2),
        "oos_cagr_pct": round(float(m_oos.get("CAGR%", 0.0)), 2),
        "oos_sharpe": round(float(m_oos.get("Sharpe", 0.0)), 2),
        "oos_mdd_pct": round(float(m_oos.get("MDD%", 0.0)), 2),
        "rec1y_ret_pct": round(rec1y, 2),
        "ann_turnover": round(float(ann_turnover), 2),
        "slip20_oos_sharpe": round(float(slip20_oos_sharpe), 2) if slip20_oos_sharpe is not None else None,
    }


def _compute_window_table(
    dates: pd.DatetimeIndex,
    rets_map: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    dates_naive = dates.tz_localize(None) if dates.tz is not None else dates
    rows: list[dict[str, Any]] = []
    for win_name, w_start, w_end in CB_CRISIS_WINDOWS:
        m = (dates_naive >= pd.Timestamp(w_start)) & (dates_naive <= pd.Timestamp(w_end))
        if int(np.sum(m)) < 3:
            continue
        row: dict[str, Any] = {"window": win_name, "days": int(np.sum(m))}
        for s_name, arr in rets_map.items():
            sub = arr[m]
            nav = np.cumprod(1.0 + sub)
            tot = float((nav[-1] - 1.0) * 100.0)
            pk = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
            mdd = float(np.min(nav / pk - 1.0) * 100.0)
            row[f"{s_name}_ret"] = round(tot, 2)
            row[f"{s_name}_mdd"] = round(mdd, 2)
        rows.append(row)
    return rows


def _compute_yearly_comparison(
    dates: pd.DatetimeIndex,
    rets_map: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    yr_dict: dict[str, pd.Series] = {}
    all_years: set[int] = set()
    for name, arr in rets_map.items():
        yr_s = compute_yearly_returns(pd.Series(arr, index=dates))
        yr_dict[name] = yr_s
        all_years.update(int(y) for y in yr_s.index)
    rows: list[dict[str, Any]] = []
    for y in sorted(all_years):
        row: dict[str, Any] = {"year": int(y)}
        for name, yr_s in yr_dict.items():
            row[name] = round(float(yr_s.loc[y]), 2) if y in yr_s.index else None
        rows.append(row)
    return rows


def run_cb_research_lab(
    cfg: SmallCapMLConfig | None = None,
    *,
    cb_panel_path: Path | str | None = None,
    output_dir: Path | str | None = None,
    strategy_names: list[str] | None = None,
    auto_fetch_cb: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the 10-strategy China A-share Convertible Bond research & Small-Cap synergy lab."""
    t0 = time.time()
    out_dir = Path(output_dir) if output_dir is not None else None
    tdpy = int(cfg.trading_days_per_year) if cfg is not None else 242
    eval_start = cfg.eval_start if cfg is not None else "2018-01-01"
    eval_end = cfg.eval_end if cfg is not None else None
    is_end = cfg.is_end if cfg is not None else "2022-12-31"
    num_threads = int(cfg.num_threads) if cfg is not None else 4
    initial_capital = float(cfg.initial_capital) if cfg is not None else 1_000_000.0

    # 1. Resolve or automatically fetch/cache the survivorship-bias-free CB panel
    resolved_cb = resolve_cb_panel_path(cb_panel_path, cfg=cfg, output_dir=out_dir)
    if resolved_cb is None:
        if not auto_fetch_cb:
            raise FileNotFoundError(
                f"Convertible bond panel not found ({cb_panel_path or DEFAULT_CB_PANEL_FILENAME}) "
                "and auto_fetch_cb=False."
            )
        target_cb = (
            Path(cb_panel_path)
            if cb_panel_path is not None
            else ((out_dir / DEFAULT_CB_PANEL_FILENAME) if out_dir is not None else (DEFAULT_CB_DATA_DIR / DEFAULT_CB_PANEL_FILENAME))
        )
        cache_dir = (out_dir / "_cb_daily_cache") if out_dir is not None else None
        if verbose:
            print(f"[CBLab] CB panel not found locally; auto-fetching survivorship-bias-free CB archive -> {target_cb}", flush=True)
        resolved_cb, _fetch_summary = build_cb_research_panel(
            output_path=target_cb,
            cache_dir=cache_dir,
            start_date="2017-01-01",
            end_date=eval_end,
            max_workers=8,
            verbose=verbose,
        )

    if verbose:
        print(f"[CBLab] Step 1/5: Loading CB panel from {resolved_cb}...", flush=True)
    with np.load(resolved_cb, allow_pickle=False) as zp:
        cb_data = {k: zp[k] for k in zp.files}

    cb_dates = pd.DatetimeIndex(pd.to_datetime(cb_data["dates_ns"], unit="ns", utc=True), name="datetime")
    cb_symbols = [str(s) for s in cb_data["symbols"]]
    cb_stock_symbols = [str(s) for s in cb_data["stock_symbols"]]
    n_t_cb, n_cb = len(cb_dates), len(cb_symbols)

    start_ts = pd.Timestamp(ensure_utc(eval_start))
    cb_eval_mask = np.asarray(cb_dates >= start_ts, dtype=bool)
    if eval_end is not None:
        cb_eval_mask &= np.asarray(cb_dates <= pd.Timestamp(ensure_utc(eval_end)), dtype=bool)
    if not np.any(cb_eval_mask):
        raise ValueError(f"No CB dates fall within eval window {eval_start}..{eval_end}")

    cb_eval_dates = cb_dates[cb_eval_mask]
    is_cutoff = pd.Timestamp(ensure_utc(is_end))
    is_slice_cb = np.asarray(cb_eval_dates <= is_cutoff, dtype=bool)
    oos_slice_cb = np.asarray(cb_eval_dates > is_cutoff, dtype=bool)
    rec1y_slice_cb = np.zeros(len(cb_eval_dates), dtype=bool)
    rec1y_slice_cb[max(0, len(cb_eval_dates) - tdpy) :] = True
    first_eval_idx = int(np.flatnonzero(cb_eval_mask)[0])
    predict_start_idx = 0 if start_ts <= pd.Timestamp("2018-01-01", tz="UTC") else max(0, first_eval_idx - 35)

    # 2. Align causal underlying A-share stock risk guard + momentum (if equity archive available)
    if verbose:
        print("[CBLab] Step 2/5: Building causal CB universe, stock risk guard & 32-feature matrix...", flush=True)
    stock_ctx = build_underlying_stock_context(cb_dates, cb_stock_symbols, cfg)
    univ = build_causal_cb_universe(cb_data, stock_safe_mask=stock_ctx["stock_safe_mask"])
    base_pool = univ["base_pool"]
    guarded_pool = univ["stock_guarded_pool"]
    hard_safe = univ["hard_safe_mask"]
    hard_safe_guarded = univ["hard_safe_stock_guarded"]

    close = np.asarray(cb_data["close"], dtype=np.float64)
    open_p = np.asarray(cb_data["open"], dtype=np.float64)
    ret = np.asarray(cb_data["returns"], dtype=np.float64)
    traded = np.asarray(cb_data["traded"], dtype=bool)
    conv_prem = np.asarray(cb_data["conv_premium_pct"], dtype=np.float64)
    pure_prem = np.asarray(cb_data["pure_bond_premium_pct"], dtype=np.float64)
    rem_mv = np.asarray(cb_data["rem_mv_rmb"], dtype=np.float64)
    turnover = np.asarray(cb_data["turnover_rate"], dtype=np.float64)
    limit_up_open = np.asarray(cb_data["limit_up_open"], dtype=bool)

    double_low = close + conv_prem
    log_rem_mv = np.where(np.isfinite(rem_mv) & (rem_mv > 0.0), np.log(rem_mv), np.nan)

    def _pct_chg(arr: np.ndarray, k: int) -> np.ndarray:
        out = np.full_like(arr, np.nan)
        if k < n_t_cb:
            prev = arr[:-k]
            cur = arr[k:]
            ok = np.isfinite(prev) & (prev > 1e-6) & np.isfinite(cur)
            out[k:] = np.where(ok, cur / np.where(ok, prev, 1.0) - 1.0, np.nan)
        return out

    ret_3 = _pct_chg(close, 3)
    ret_5 = _pct_chg(close, 5)
    ret_10 = _pct_chg(close, 10)
    vol_20 = rolling_std(np.where(traded, ret, np.nan), 20, min_p=5)
    turn_20 = rolling_mean(np.where(traded, turnover, np.nan), 20, min_p=4)

    def _rk(arr: np.ndarray, pool_m: np.ndarray) -> np.ndarray:
        r = fast_cs_rank(arr, pool_m)
        return np.where(np.isfinite(r), r, 0.5)

    # 3. Construct target weights for all 10 CB strategies
    selected_set = set(strategy_names) if strategy_names else {m.name for m in CB_STRATEGY_CATALOG}
    weights_map: dict[str, np.ndarray] = {}

    if "cb_double_low_classic" in selected_set:
        sc = -double_low
        weights_map["cb_double_low_classic"] = build_cb_buffered_topk_weights(
            sc, base_pool, hard_safe, top_k=20, sell_buffer_k=30, min_hold_days=5, check_every=5
        )

    if "cb_triple_low_small_scale" in selected_set:
        sc = 0.40 * _rk(-close, base_pool) + 0.35 * _rk(-conv_prem, base_pool) + 0.25 * _rk(-log_rem_mv, base_pool)
        weights_map["cb_triple_low_small_scale"] = build_cb_buffered_topk_weights(
            sc, base_pool, hard_safe, top_k=20, sell_buffer_k=30, min_hold_days=5, check_every=5
        )

    if "cb_low_price_bond_floor" in selected_set:
        bf_pool = base_pool & (close >= 88.0) & (close <= 122.0)
        # Fallback to base_pool on days when very few CBs trade below 122
        few_bf = bf_pool.sum(axis=1) < 10
        eff_bf_pool = np.where(few_bf[:, None], base_pool, bf_pool)
        sc = 0.40 * _rk(-close, eff_bf_pool) + 0.35 * _rk(-pure_prem, eff_bf_pool) + 0.25 * _rk(-log_rem_mv, eff_bf_pool)
        weights_map["cb_low_price_bond_floor"] = build_cb_buffered_topk_weights(
            sc, eff_bf_pool, hard_safe, top_k=20, sell_buffer_k=35, min_hold_days=5, check_every=5
        )

    if "cb_low_premium_elastic" in selected_set:
        el_pool = base_pool & (conv_prem <= 30.0) & (close <= 145.0)
        few_el = el_pool.sum(axis=1) < 10
        eff_el_pool = np.where(few_el[:, None], base_pool, el_pool)
        sc = (
            0.40 * _rk(-conv_prem, eff_el_pool)
            + 0.30 * _rk(-log_rem_mv, eff_el_pool)
            + 0.30 * _rk(-ret_5, eff_el_pool)
        )
        weights_map["cb_low_premium_elastic"] = build_cb_buffered_topk_weights(
            sc, eff_el_pool, hard_safe, top_k=20, sell_buffer_k=30, min_hold_days=5, check_every=5
        )

    if "cb_small_scale_reversal" in selected_set:
        scale_rk = fast_cs_rank(log_rem_mv, base_pool)
        sm_pool = base_pool & np.isfinite(scale_rk) & (scale_rk <= 0.55)
        few_sm = sm_pool.sum(axis=1) < 10
        eff_sm_pool = np.where(few_sm[:, None], base_pool, sm_pool)
        sc = (
            0.35 * _rk(-double_low, eff_sm_pool)
            + 0.35 * _rk(-ret_5, eff_sm_pool)
            + 0.30 * _rk(-ret_10, eff_sm_pool)
        )
        weights_map["cb_small_scale_reversal"] = build_cb_buffered_topk_weights(
            sc, eff_sm_pool, hard_safe, top_k=20, sell_buffer_k=30, min_hold_days=5, check_every=5
        )

    if "cb_high_freq_t2_reversal" in selected_set:
        sc = (
            0.45 * _rk(-double_low, base_pool)
            + 0.25 * _rk(-log_rem_mv, base_pool)
            + 0.30 * _rk(-ret_3, base_pool)
        )
        weights_map["cb_high_freq_t2_reversal"] = build_cb_buffered_topk_weights(
            sc, base_pool, hard_safe, top_k=20, sell_buffer_k=28, min_hold_days=2, check_every=2
        )

    if "cb_multifactor_balanced" in selected_set or "cb_multifactor_stock_guard" in selected_set:
        sc_mf_base = (
            0.22 * _rk(-double_low, base_pool)
            + 0.20 * _rk(-log_rem_mv, base_pool)
            + 0.16 * _rk(-pure_prem, base_pool)
            + 0.16 * _rk(-ret_5, base_pool)
            + 0.14 * _rk(-vol_20, base_pool)
            + 0.12 * _rk(-turn_20, base_pool)
        )
        if "cb_multifactor_balanced" in selected_set:
            weights_map["cb_multifactor_balanced"] = build_cb_buffered_topk_weights(
                sc_mf_base, base_pool, hard_safe, top_k=20, sell_buffer_k=30, min_hold_days=5, check_every=5
            )
        if "cb_multifactor_stock_guard" in selected_set:
            sc_mf_guard = (
                0.22 * _rk(-double_low, guarded_pool)
                + 0.20 * _rk(-log_rem_mv, guarded_pool)
                + 0.16 * _rk(-pure_prem, guarded_pool)
                + 0.16 * _rk(-ret_5, guarded_pool)
                + 0.14 * _rk(-vol_20, guarded_pool)
                + 0.12 * _rk(-turn_20, guarded_pool)
            )
            weights_map["cb_multifactor_stock_guard"] = build_cb_buffered_topk_weights(
                sc_mf_guard, guarded_pool, hard_safe_guarded, top_k=20, sell_buffer_k=30, min_hold_days=5, check_every=5
            )

    cb_mkt_ret, cb_in_panic = build_cb_macro_panic_filter(cb_data, base_pool)
    need_ml = bool(
        {"cb_walkforward_ml_et", "cb_ml_clean_cap150", "cb_ml_with_macro_shield"} & selected_set
    )
    ml_weights_raw: np.ndarray | None = None
    if need_ml:
        if verbose:
            print("[CBLab] Step 3/5: Training 31-feature strictly PIT walk-forward CB ExtraTrees ensemble...", flush=True)
        X_cb, _feat_names = build_cb_feature_matrix(cb_data, univ, stock_ctx)
        cb_ml_seeds = 2 if n_t_cb >= 400 else 1
        ml_train_window = min(480, max(120, n_t_cb // 3))
        ml_score = run_cb_walkforward_extratrees(
            X_cb,
            guarded_pool,
            open_p,
            traded,
            limit_up_open,
            cb_dates,
            horizons=(5, 10, 20),
            horizon_weights=(0.30, 0.45, 0.25),
            refit_months=2,
            train_window=ml_train_window,
            half_life=240.0,
            n_seeds=cb_ml_seeds,
            num_threads=num_threads,
            predict_start_idx=predict_start_idx,
        )
        del X_cb
        gc.collect()
        ml_smooth = rolling_mean(ml_score, 2, min_p=1)
        ml_weights_raw = build_cb_buffered_topk_weights(
            ml_smooth, guarded_pool, hard_safe_guarded, top_k=20, sell_buffer_k=35, min_hold_days=5, check_every=5
        )
        if "cb_walkforward_ml_et" in selected_set:
            weights_map["cb_walkforward_ml_et"] = ml_weights_raw
        if "cb_ml_clean_cap150" in selected_set:
            clean_pool = guarded_pool & (close <= 150.0) & (univ["amt_20"] >= 10_000_000.0)
            few_clean = clean_pool.sum(axis=1) < 10
            eff_clean_pool = np.where(few_clean[:, None], guarded_pool & (close <= 150.0), clean_pool)
            still_few = eff_clean_pool.sum(axis=1) < 5
            eff_clean_pool = np.where(still_few[:, None], guarded_pool, eff_clean_pool)
            weights_map["cb_ml_clean_cap150"] = build_cb_buffered_topk_weights(
                ml_smooth, eff_clean_pool, hard_safe_guarded, top_k=20, sell_buffer_k=35, min_hold_days=5, check_every=5
            )
        if "cb_ml_with_macro_shield" in selected_set:
            weights_map["cb_ml_with_macro_shield"] = np.where(cb_in_panic[:, None], 0.0, ml_weights_raw)

    # 4. Simulate all CB strategies under 8 bps realistic + 20 bps high-slippage stress
    if verbose:
        print(f"[CBLab] Step 4/5: Simulating {len(weights_map)} CB strategies (next_open, lot=10, 0 stamp duty)...", flush=True)
    panel_eval = cb_arrays_to_market_panel(cb_data, idx_slice=cb_eval_mask)

    # Load macro ETF shield aligned to CB dates (for cb_ml_with_macro_shield if ETFs exist)
    cb_shield_ret_5 = np.zeros(len(cb_eval_dates), dtype=np.float64)
    cb_shield_ret_20 = np.zeros(len(cb_eval_dates), dtype=np.float64)
    has_macro_shield = False
    if cfg is not None and cfg.macro_etf_dir.exists() and (cfg.macro_etf_dir / "511260.SH.parquet").exists():
        try:
            sh5_all, _, _ = build_macro_shield(cb_dates, cfg)
            sh20_all, _, _ = build_macro_shield(cb_dates, replace(cfg, shield_cost_bps=20.0))
            cb_shield_ret_5 = sh5_all[cb_eval_mask]
            cb_shield_ret_20 = sh20_all[cb_eval_mask]
            has_macro_shield = True
        except Exception:
            pass

    cb_rets_8: dict[str, np.ndarray] = {}
    cb_rets_20: dict[str, np.ndarray] = {}
    scorecard_rows: list[dict[str, Any]] = []

    # Equal-weight CB market benchmark (realistic reference)
    cb_mkt_eval = cb_mkt_ret[cb_eval_mask]
    scorecard_rows.append(
        _perf_row(
            "cb_market_ew_benchmark",
            "0_cb_benchmark",
            cb_mkt_eval,
            cb_eval_dates,
            is_slice_cb,
            oos_slice_cb,
            rec1y_slice_cb,
            0.0,
            None,
            tdpy,
        )
    )

    meta_map = {m.name: m for m in CB_STRATEGY_CATALOG}
    for meta in CB_STRATEGY_CATALOG:
        if meta.name not in weights_map:
            continue
        w_eval = weights_map[meta.name][cb_eval_mask]
        r8, lev8, ann_to = simulate_cb_strategy(
            panel_eval,
            w_eval,
            name=meta.name,
            slippage_bps=8.0,
            commission_bps=1.0,
            initial_capital=initial_capital,
            trading_days_per_year=tdpy,
        )
        r20, lev20, _ = simulate_cb_strategy(
            panel_eval,
            w_eval,
            name=f"{meta.name}_slip20",
            slippage_bps=20.0,
            commission_bps=1.0,
            initial_capital=initial_capital,
            trading_days_per_year=tdpy,
        )
        if meta.name == "cb_ml_with_macro_shield" and has_macro_shield:
            r8 = overlay_idle_cash_with_etf(r8, lev8, cb_shield_ret_5, 5.0, aligned_at_open=True)
            r20 = overlay_idle_cash_with_etf(r20, lev20, cb_shield_ret_20, 20.0, aligned_at_open=True)

        cb_rets_8[meta.name] = r8
        cb_rets_20[meta.name] = r20
        s20_oos = (
            float(compute_perf_summary(pd.Series(r20[oos_slice_cb], index=cb_eval_dates[oos_slice_cb]), tdpy).get("Sharpe", 0.0))
            if np.any(oos_slice_cb)
            else None
        )
        scorecard_rows.append(
            _perf_row(
                meta.name,
                meta.family,
                r8,
                cb_eval_dates,
                is_slice_cb,
                oos_slice_cb,
                rec1y_slice_cb,
                ann_to,
                s20_oos,
                tdpy,
            )
        )

    del panel_eval, weights_map
    gc.collect()

    # 5. Benchmark & Complementarity vs Upgraded Production Small-Cap Champion (if equity archive available)
    complementarity_rows: list[dict[str, Any]] = []
    relay_rows: list[dict[str, Any]] = []
    champ_daily: pd.DataFrame | None = None
    champ_available = (
        cfg is not None
        and cfg.panel_path.exists()
        and cfg.hetero_path.exists()
        and cfg.hetero_extra_path.exists()
        and cfg.macro_etf_dir.exists()
        and (cfg.macro_etf_dir / "511260.SH.parquet").exists()
    )

    sc_champ_ret_common: np.ndarray | None = None
    common_dates = cb_eval_dates

    if champ_available and cfg is not None:
        if verbose:
            print("[CBLab] Step 5/5: Running upgraded Right-Tail ExtraTrees Small-Cap Champion & synergy audit...", flush=True)
        with np.load(cfg.panel_path, allow_pickle=False) as zp:
            n_t_eq = int(len(zp["dates_ns"]))
        # Use 2 seeds on full history (or cfg.n_seeds if higher) so Kaggle stays fast and low-variance
        champ_seeds = max(int(cfg.n_seeds), 2) if n_t_eq >= 400 else int(cfg.n_seeds)
        cfg_champ = replace(cfg, n_seeds=champ_seeds)
        sc_res = run_smallcap_ml_backtest(cfg_champ, verbose=False)
        champ_daily = sc_res.daily

        common_dates = cb_eval_dates.intersection(champ_daily.index)
        if len(common_dates) >= 20:
            cb_pos = cb_eval_dates.get_indexer(common_dates)
            sc_df_c = champ_daily.loc[common_dates]
            sc_tot = sc_df_c["total_return"].to_numpy(dtype=np.float64)
            sc_eq = sc_df_c["equity_return"].to_numpy(dtype=np.float64)
            sc_sh = sc_df_c["shield_return"].to_numpy(dtype=np.float64)
            sc_lev = sc_df_c["equity_leverage"].to_numpy(dtype=np.float64)
            sc_active = sc_df_c["active_equity"].to_numpy(dtype=bool)
            sc_april = sc_df_c["is_april"].to_numpy(dtype=bool)
            # Causal 1-day lag of active_equity / is_april to align signal date with T+1 realized return
            sc_off_realized = np.concatenate([[False], ~sc_active[:-1]])
            sc_april_realized = np.concatenate([[False], sc_april[:-1]])
            sc_open_lev_approx = np.concatenate([[0.0], sc_lev[:-1]])
            sc_champ_ret_common = sc_tot

            is_c = np.asarray(common_dates <= is_cutoff, dtype=bool)
            oos_c = np.asarray(common_dates > is_cutoff, dtype=bool)
            rec1y_c = np.zeros(len(common_dates), dtype=bool)
            rec1y_c[max(0, len(common_dates) - tdpy) :] = True

            # Add Small-Cap Champion reference row to Table 1 scorecard
            scorecard_rows.insert(
                0,
                _perf_row(
                    "smallcap_ml_champion_upgraded",
                    "0_champion_baseline",
                    sc_tot,
                    common_dates,
                    is_c,
                    oos_c,
                    rec1y_c,
                    sc_res.annual_turnover,
                    None,
                    tdpy,
                ),
            )

            sc_full_sh = float(compute_perf_summary(pd.Series(sc_tot, index=common_dates), tdpy).get("Sharpe", 0.0))
            sc_oos_sh = (
                float(compute_perf_summary(pd.Series(sc_tot[oos_c], index=common_dates[oos_c]), tdpy).get("Sharpe", 0.0))
                if np.any(oos_c)
                else 0.0
            )
            sc_nav = np.cumprod(1.0 + sc_tot)
            sc_dd = sc_nav / np.maximum.accumulate(np.concatenate([[1.0], sc_nav]))[1:] - 1.0
            champ_dd_mask = sc_dd < -0.05

            def _ann_on_mask(arr: np.ndarray, m: np.ndarray) -> float:
                n_m = int(np.sum(m))
                if n_m < 5:
                    return 0.0
                return round(float((np.prod(1.0 + arr[m]) ** (tdpy / n_m) - 1.0) * 100.0), 2)

            # Table 2: Complementarity & Portfolio Blends
            for s_name, cb_r_full in cb_rets_8.items():
                r_cb = cb_r_full[cb_pos]
                corr_full = float(np.corrcoef(r_cb, sc_tot)[0, 1]) if np.std(r_cb) > 1e-12 else 0.0
                corr_oos = (
                    float(np.corrcoef(r_cb[oos_c], sc_tot[oos_c])[0, 1])
                    if (np.sum(oos_c) > 5 and np.std(r_cb[oos_c]) > 1e-12)
                    else 0.0
                )
                corr_dd = (
                    float(np.corrcoef(r_cb[champ_dd_mask], sc_tot[champ_dd_mask])[0, 1])
                    if (np.sum(champ_dd_mask) > 5 and np.std(r_cb[champ_dd_mask]) > 1e-12)
                    else 0.0
                )

                # Static 50/50 blend (daily rebalanced approximation)
                b50 = 0.5 * sc_tot + 0.5 * r_cb
                m_b50_full = compute_perf_summary(pd.Series(b50, index=common_dates), tdpy)
                m_b50_oos = compute_perf_summary(pd.Series(b50[oos_c], index=common_dates[oos_c]), tdpy) if np.any(oos_c) else {}

                # Causal expanding inverse-vol parity blend (60d lagged vol)
                v_sc = pd.Series(sc_tot).rolling(60, min_periods=20).std().shift(1).fillna(0.015).clip(lower=0.003).to_numpy()
                v_cb = pd.Series(r_cb).rolling(60, min_periods=20).std().shift(1).fillna(0.010).clip(lower=0.003).to_numpy()
                w_sc = (1.0 / v_sc) / ((1.0 / v_sc) + (1.0 / v_cb))
                b_vp = w_sc * sc_tot + (1.0 - w_sc) * r_cb
                m_vp_full = compute_perf_summary(pd.Series(b_vp, index=common_dates), tdpy)
                m_vp_oos = compute_perf_summary(pd.Series(b_vp[oos_c], index=common_dates[oos_c]), tdpy) if np.any(oos_c) else {}

                complementarity_rows.append(
                    {
                        "strategy": s_name,
                        "corr_full": round(corr_full, 3),
                        "corr_oos": round(corr_oos, 3),
                        "corr_champ_dd": round(corr_dd, 3),
                        "april_ann_pct": _ann_on_mask(r_cb, sc_april_realized),
                        "champ_off_ann_pct": _ann_on_mask(r_cb, sc_off_realized),
                        "b50_full_cagr": round(float(m_b50_full.get("CAGR%", 0.0)), 2),
                        "b50_oos_sh": round(float(m_b50_oos.get("Sharpe", 0.0)), 2),
                        "b50_oos_mdd": round(float(m_b50_oos.get("MDD%", 0.0)), 2),
                        "vp_oos_sh": round(float(m_vp_oos.get("Sharpe", 0.0)), 2),
                        "vp_oos_mdd": round(float(m_vp_oos.get("MDD%", 0.0)), 2),
                        "vp_oos_calmar": round(float(m_vp_oos.get("Calmar", 0.0)), 2),
                        "delta_full_sh": round(float(m_vp_full.get("Sharpe", 0.0)) - sc_full_sh, 2),
                        "delta_oos_sh": round(float(m_vp_oos.get("Sharpe", 0.0)) - sc_oos_sh, 2),
                    }
                )

            # Table 3: Dynamic Relay on Small-Cap Off-Days (Replacing Macro Shield with CB!)
            # Pick IS-best CB strategy strictly from in-sample Sharpe (zero OOS peeking!)
            is_ranked_cb = sorted(
                [r for r in scorecard_rows if r["family"] not in {"0_champion_baseline", "0_cb_benchmark"}],
                key=lambda x: (x["is_sharpe"], x["full_sharpe"]),
                reverse=True,
            )
            is_best_cb = is_ranked_cb[0]["strategy"] if is_ranked_cb else next(iter(cb_rets_8.keys()))

            relay_candidates: list[tuple[str, str, np.ndarray]] = [
                ("01_sc_champ_old_macro_shield", "baseline", sc_tot),
                ("02_sc_champ_zero_cash", "baseline", sc_eq),
            ]
            # Test top rule-based, stock-guarded, ML, and IS-best CB as Small-Cap off-day parking engine
            relay_cb_list = list(
                dict.fromkeys(
                    [
                        s
                        for s in (
                            is_best_cb,
                            "cb_walkforward_ml_et",
                            "cb_ml_clean_cap150",
                            "cb_ml_with_macro_shield",
                            "cb_multifactor_stock_guard",
                            "cb_double_low_classic",
                        )
                        if s in cb_rets_8
                    ]
                )
            )
            for s_name in relay_cb_list:
                r_cb = cb_rets_8[s_name][cb_pos]
                # Realistic 15 bps one-way switching friction when rotating between SC equities and CB basket
                r_relay = overlay_idle_cash_with_etf(sc_eq, sc_open_lev_approx, r_cb, 15.0, aligned_at_open=True)
                relay_candidates.append((f"relay_sc_off_to_{s_name}", "cb_relay_100pct", r_relay))

                # 50/50 CB + Old Macro Shield on SC off-days
                r_half = 0.5 * r_cb + 0.5 * sc_sh
                r_relay_half = overlay_idle_cash_with_etf(sc_eq, sc_open_lev_approx, r_half, 10.0, aligned_at_open=True)
                relay_candidates.append((f"relay_sc_off_50cb_50sh_{s_name}", "cb_shield_50_50", r_relay_half))

            # Also add static 70% SC + 30% IS-best CB and 50% SC + 50% IS-best CB
            r_best_cb = cb_rets_8[is_best_cb][cb_pos]
            relay_candidates.append((f"static_70sc_30_{is_best_cb}", "static_blend", 0.70 * sc_tot + 0.30 * r_best_cb))
            relay_candidates.append((f"static_50sc_50_{is_best_cb}", "static_blend", 0.50 * sc_tot + 0.50 * r_best_cb))

            for r_name, r_grp, r_arr in relay_candidates:
                relay_rows.append(
                    _perf_row(
                        r_name,
                        r_grp,
                        r_arr,
                        common_dates,
                        is_c,
                        oos_c,
                        rec1y_c,
                        sc_res.annual_turnover,
                        None,
                        tdpy,
                    )
                )

    # Sort standalone CB rows by OOS Sharpe descending (keeping benchmarks on top)
    bench_rows = [r for r in scorecard_rows if r["family"].startswith("0_")]
    strat_rows = sorted(
        [r for r in scorecard_rows if not r["family"].startswith("0_")],
        key=lambda x: (x["oos_sharpe"], x["full_sharpe"]),
        reverse=True,
    )
    scorecard_rows = bench_rows + strat_rows
    complementarity_rows.sort(key=lambda x: (x["vp_oos_sh"], x["delta_oos_sh"]), reverse=True)

    # 6. Crisis Windows & Calendar-Year Returns Comparison
    key_series: dict[str, np.ndarray] = {}
    if sc_champ_ret_common is not None and len(common_dates) >= 20:
        cb_pos = cb_eval_dates.get_indexer(common_dates)
        key_series["sc_champ"] = sc_champ_ret_common
        key_series["cb_mkt"] = cb_mkt_eval[cb_pos]
        for k in (
            "cb_double_low_classic",
            "cb_multifactor_stock_guard",
            "cb_walkforward_ml_et",
            "cb_ml_clean_cap150",
            "cb_ml_with_macro_shield",
        ):
            if k in cb_rets_8:
                short_k = k.replace("cb_", "")
                key_series[short_k] = cb_rets_8[k][cb_pos]
        window_dates = common_dates
    else:
        key_series["cb_mkt"] = cb_mkt_eval
        for k in (
            "cb_double_low_classic",
            "cb_multifactor_stock_guard",
            "cb_walkforward_ml_et",
            "cb_ml_clean_cap150",
            "cb_ml_with_macro_shield",
        ):
            if k in cb_rets_8:
                key_series[k.replace("cb_", "")] = cb_rets_8[k]
        window_dates = cb_eval_dates

    crisis_rows = _compute_window_table(window_dates, key_series)
    yearly_rows = _compute_yearly_comparison(window_dates, key_series)

    active_per_day = base_pool[cb_eval_mask].sum(axis=1)
    guarded_per_day = guarded_pool[cb_eval_mask].sum(axis=1)
    panic_share = float(cb_in_panic[cb_eval_mask].mean() * 100.0)
    elapsed_sec = round(time.time() - t0, 1)

    if verbose:
        print(f"[CBLab] Completed in {elapsed_sec:.1f}s.", flush=True)

    return {
        "meta": {
            "cb_panel_path": str(resolved_cb),
            "n_cb_total": int(n_cb),
            "n_cb_days": int(n_t_cb),
            "cb_date_start": str(cb_dates[0].date()),
            "cb_date_end": str(cb_dates[-1].date()),
            "eval_start": str(cb_eval_dates[0].date()),
            "eval_end": str(cb_eval_dates[-1].date()),
            "median_eligible_cbs": round(float(np.median(active_per_day)), 1),
            "median_stock_guarded_cbs": round(float(np.median(guarded_per_day)), 1),
            "matched_underlying_stocks": int(stock_ctx["matched_count"][0]),
            "cb_panic_days_pct": round(panic_share, 1),
            "champ_benchmarked": bool(sc_champ_ret_common is not None),
            "n_strategies": len(cb_rets_8),
            "elapsed_sec": elapsed_sec,
        },
        "standalone_scorecard": scorecard_rows,
        "complementarity_audit": complementarity_rows,
        "relay_and_blend_audit": relay_rows,
        "crisis_window_audit": crisis_rows,
        "yearly_returns": yearly_rows,
    }
