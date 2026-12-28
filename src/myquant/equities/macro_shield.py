"""Causal bear-market regime filter and pure-domestic macro ETF defensive shield."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from myquant.equities.config import DEFAULT_MACRO_ETF_DIR, SmallCapMLConfig
from myquant.equities.features import rolling_mean, safe_row_mean

DOMESTIC_MACRO_ETFS: dict[str, str] = {
    "511260.SH": "10Y_Treasury",
    "511090.SH": "30Y_Treasury",
    "511880.SH": "Money_Market",
    "518880.SH": "Gold",
    "159985.SZ": "Soybean_Meal",
    "159980.SZ": "Non_Ferrous",
    "159981.SZ": "Energy_Chemical",
}

MACRO_SHIELD_POOLS: dict[str, list[str]] = {
    "domestic_core": ["511260.SH", "511090.SH", "518880.SH", "159985.SZ", "159980.SZ"],
    "domestic_plus_energy": [
        "511260.SH",
        "511090.SH",
        "518880.SH",
        "159985.SZ",
        "159980.SZ",
        "159981.SZ",
    ],
    "money_market_only": ["511880.SH"],
    "all_weather_erc": ["511260.SH", "518880.SH"],
}


def _read_aligned_etf_frame(path: Path, idx_naive: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Read and normalize a single macro ETF parquet indexed by UTC-naive normalized date."""
    if not path.exists():
        raise FileNotFoundError(f"Macro ETF parquet missing: {path}")
    df = pd.read_parquet(path, engine="pyarrow")
    if "净值日期" in df.columns:
        dt = pd.to_datetime(df["净值日期"])
    elif "date" in df.columns:
        dt = pd.to_datetime(df["date"])
    elif "datetime" in df.columns:
        dt = pd.to_datetime(df["datetime"])
    elif isinstance(df.index, pd.DatetimeIndex):
        dt = pd.Series(df.index, index=df.index)
    else:
        raise KeyError(f"Macro ETF parquet missing date column or DatetimeIndex: {path}")
    if getattr(dt.dt, "tz", None) is not None:
        dt = dt.dt.tz_convert("UTC").dt.tz_localize(None)
    df = df.copy()
    df["dt"] = dt.dt.normalize()
    df = df.dropna(subset=["dt"]).sort_values("dt").drop_duplicates("dt", keep="last").set_index("dt")
    first_dt = df.index[0]
    return df, first_dt


def load_macro_etf_panel(
    dates: pd.DatetimeIndex,
    *,
    etf_dir: Path | str = DEFAULT_MACRO_ETF_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load aligned (ret_tr, ret_oo, nav, prem, elig) frames for all 7 domestic macro ETFs."""
    etf_root = Path(etf_dir)
    idx_naive = dates.tz_localize(None) if dates.tz is not None else dates
    ret_d: dict[str, np.ndarray] = {}
    oo_d: dict[str, np.ndarray] = {}
    nav_d: dict[str, np.ndarray] = {}
    prem_d: dict[str, np.ndarray] = {}
    elig_d: dict[str, np.ndarray] = {}

    for code in DOMESTIC_MACRO_ETFS:
        df, first_dt = _read_aligned_etf_frame(etf_root / f"{code}.parquet", idx_naive)

        r_s = pd.to_numeric(df["tr_ret"], errors="coerce").reindex(idx_naive)
        valid = (idx_naive >= first_dt) & r_s.notna()
        r_clean = r_s.where(valid, 0.0)
        nav_s = (1.0 + r_clean).cumprod().where(idx_naive >= first_dt, np.nan)

        # Dividend-adjusted secondary-market open-to-open return (legacy helper)
        mo = pd.to_numeric(df["mkt_open"], errors="coerce").reindex(idx_naive)
        mo = mo.where(mo > 0.0)
        mc = pd.to_numeric(df["mkt_close"], errors="coerce").reindex(idx_naive)
        mc = mc.where(mc > 0.0)
        tr_nav = pd.to_numeric(df["tr_nav"], errors="coerce").reindex(idx_naive)
        tr_nav = tr_nav.where(tr_nav > 0.0)
        if "unit_nav" in df.columns:
            adj_denom = pd.to_numeric(df["unit_nav"], errors="coerce").reindex(idx_naive)
            adj_denom = adj_denom.where(adj_denom > 0.0)
        else:
            adj_denom = mc
        adj_f = (tr_nav / adj_denom).ffill()
        adj_open = mo * adj_f
        next_adj_open = adj_open.shift(-1)
        valid_oo = (idx_naive >= first_dt) & (adj_open > 0.0) & (next_adj_open > 0.0)
        r_oo = (next_adj_open / adj_open - 1.0).where(valid_oo, r_clean)
        r_oo = np.clip(r_oo.fillna(0.0), -0.15, 0.15)

        p_s = pd.to_numeric(df["premium_pct"], errors="coerce").reindex(idx_naive).fillna(0.0)
        age = valid.astype(int).cumsum()
        el_s = (idx_naive >= first_dt) & (age >= 60)

        ret_d[code] = r_clean.to_numpy(dtype=np.float64)
        oo_d[code] = r_oo.to_numpy(dtype=np.float64)
        nav_d[code] = nav_s.to_numpy(dtype=np.float64)
        prem_d[code] = p_s.to_numpy(dtype=np.float64)
        elig_d[code] = el_s.to_numpy(dtype=bool)

    return (
        pd.DataFrame(ret_d, index=dates),
        pd.DataFrame(oo_d, index=dates),
        pd.DataFrame(nav_d, index=dates),
        pd.DataFrame(prem_d, index=dates),
        pd.DataFrame(elig_d, index=dates),
    )


def load_macro_etf_intraday_panel(
    dates: pd.DatetimeIndex,
    *,
    etf_dir: Path | str = DEFAULT_MACRO_ETF_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load strictly causal same-day `(ret_overnight, ret_intraday)` ETF return frames.

    On day t, `ret_overnight[t]` covers `[close(t-1), open(t)]` and `ret_intraday[t]` covers
    `[open(t), close(t)]` using dividend-adjusted secondary-market prices. Neither uses `open(t+1)`,
    eliminating 1-day look-ahead when combined with `[close(t-1), close(t)]` equity returns.
    """
    etf_root = Path(etf_dir)
    idx_naive = dates.tz_localize(None) if dates.tz is not None else dates
    on_d: dict[str, np.ndarray] = {}
    intra_d: dict[str, np.ndarray] = {}

    for code in DOMESTIC_MACRO_ETFS:
        df, first_dt = _read_aligned_etf_frame(etf_root / f"{code}.parquet", idx_naive)

        r_s = pd.to_numeric(df["tr_ret"], errors="coerce").reindex(idx_naive)
        valid = (idx_naive >= first_dt) & r_s.notna()
        r_clean = r_s.where(valid, 0.0)

        mo = pd.to_numeric(df["mkt_open"], errors="coerce").reindex(idx_naive)
        mo = mo.where(mo > 0.0)
        mc = pd.to_numeric(df["mkt_close"], errors="coerce").reindex(idx_naive)
        mc = mc.where(mc > 0.0)
        tr_nav = pd.to_numeric(df["tr_nav"], errors="coerce").reindex(idx_naive)
        tr_nav = tr_nav.where(tr_nav > 0.0)
        if "unit_nav" in df.columns:
            adj_denom = pd.to_numeric(df["unit_nav"], errors="coerce").reindex(idx_naive)
            adj_denom = adj_denom.where(adj_denom > 0.0)
        else:
            adj_denom = mc
        adj_f = (tr_nav / adj_denom).ffill()
        adj_open = mo * adj_f
        adj_close = mc * adj_f
        prev_adj_close = adj_close.shift(1)

        valid_split = (
            (idx_naive >= first_dt)
            & (adj_open > 0.0)
            & (adj_close > 0.0)
            & (prev_adj_close > 0.0)
        )
        r_on = (adj_open / prev_adj_close - 1.0).where(valid_split, 0.0)
        r_intra = (adj_close / adj_open - 1.0).where(valid_split, r_clean)
        on_d[code] = np.clip(r_on.fillna(0.0).to_numpy(dtype=np.float64), -0.15, 0.15)
        intra_d[code] = np.clip(r_intra.fillna(0.0).to_numpy(dtype=np.float64), -0.15, 0.15)

    return pd.DataFrame(on_d, index=dates), pd.DataFrame(intra_d, index=dates)


def build_bear_regime_mask(
    sc_ew_nav: np.ndarray,
    sc_ew_ma20: np.ndarray,
    sc_ew_ma60: np.ndarray,
    mkt_ew_nav: np.ndarray,
    mkt_ew_ma60: np.ndarray,
    breadth_ma20: np.ndarray,
    sc_ew_ret5: np.ndarray,
    ld_ratio: np.ndarray,
    *,
    min_dwell: int = 3,
    exit_ma20_mult: float = 1.010,
    exit_breadth_min: float = 0.50,
    exit_confirm_days: int = 2,
) -> np.ndarray:
    """Bear-defense state machine with hysteresis dwell, crash fuse, and MA20 exit confirmation."""
    n = len(sc_ew_nav)
    out = np.zeros(n, dtype=bool)
    in_bear = False
    dwell = 0
    ma20_exit_streak = 0

    for t in range(n):
        if not (np.isfinite(sc_ew_ma60[t]) and np.isfinite(mkt_ew_ma60[t]) and np.isfinite(sc_ew_ma20[t])):
            out[t] = False
            continue
        dwell += 1
        struct_enter = (
            (sc_ew_nav[t] < sc_ew_ma60[t])
            and (mkt_ew_nav[t] < mkt_ew_ma60[t])
            and (sc_ew_nav[t] < sc_ew_ma20[t])
        )
        fast_sc_crash = (
            np.isfinite(sc_ew_ret5[t])
            and (sc_ew_ret5[t] < -0.055)
            and (sc_ew_nav[t] < 0.97 * sc_ew_ma20[t])
            and (ld_ratio[t] >= 0.012)
        )
        ma20_reclaim_ok = (sc_ew_nav[t] > exit_ma20_mult * sc_ew_ma20[t]) and (breadth_ma20[t] >= exit_breadth_min)
        ma20_exit_streak = (ma20_exit_streak + 1) if ma20_reclaim_ok else 0
        ma60_reclaim_ok = (sc_ew_nav[t] > 1.005 * sc_ew_ma60[t]) and (sc_ew_nav[t] > sc_ew_ma20[t])
        clear_exit = (ma20_exit_streak >= exit_confirm_days) or ma60_reclaim_ok

        if not in_bear:
            if (struct_enter and dwell >= min_dwell) or fast_sc_crash:
                in_bear = True
                dwell = 0
                ma20_exit_streak = 0
        else:
            if clear_exit and dwell >= min_dwell:
                in_bear = False
                dwell = 0
        out[t] = in_bear
    return out


def compute_bear_regime(
    close_p: np.ndarray,
    ret: np.ndarray,
    traded: np.ndarray,
    base_mask: np.ndarray,
    mv_rank: np.ndarray,
    limit_down: np.ndarray,
    *,
    min_dwell: int = 3,
    exit_ma20_mult: float = 1.010,
    exit_breadth_min: float = 0.50,
    exit_confirm_days: int = 2,
) -> np.ndarray:
    """Compute strictly causal defensive bear-regime boolean mask from market internals."""
    ret_a = np.where(traded, ret, np.nan)
    ma20 = rolling_mean(close_p, 20, min_p=15)
    mkt_ew_nav = np.cumprod(1.0 + safe_row_mean(ret_a, base_mask))
    mkt_ew_ma60 = pd.Series(mkt_ew_nav).rolling(60, min_periods=40).mean().to_numpy()

    sc_ew_nav = np.cumprod(1.0 + safe_row_mean(ret_a, base_mask & (mv_rank <= 0.30)))
    sc_ew_ma20 = pd.Series(sc_ew_nav).rolling(20, min_periods=15).mean().to_numpy()
    sc_ew_ma60 = pd.Series(sc_ew_nav).rolling(60, min_periods=40).mean().to_numpy()
    prev_sc5 = pd.Series(sc_ew_nav).shift(5).to_numpy()
    sc_ew_ret5 = sc_ew_nav / np.where(prev_sc5 > 0.0, prev_sc5, np.nan) - 1.0

    tot_b = np.maximum(np.sum(base_mask, axis=1), 1)
    breadth = np.sum(base_mask & np.isfinite(ma20) & (close_p > ma20), axis=1) / tot_b
    ld_rat = np.sum(base_mask & limit_down, axis=1).astype(np.float64) / tot_b

    return build_bear_regime_mask(
        sc_ew_nav,
        sc_ew_ma20,
        sc_ew_ma60,
        mkt_ew_nav,
        mkt_ew_ma60,
        breadth,
        sc_ew_ret5,
        ld_rat,
        min_dwell=min_dwell,
        exit_ma20_mult=exit_ma20_mult,
        exit_breadth_min=exit_breadth_min,
        exit_confirm_days=exit_confirm_days,
    )


def compute_simple_ma60_bear_regime(
    ret: np.ndarray,
    traded: np.ndarray,
    base_mask: np.ndarray,
    mv_rank: np.ndarray,
    *,
    ma_window: int = 60,
) -> np.ndarray:
    """Single-parameter low-DOF causal bear filter: small-cap equal-weight NAV below its MA60."""
    ret_a = np.where(traded, ret, np.nan)
    sc_ew_nav = np.cumprod(1.0 + safe_row_mean(ret_a, base_mask & (mv_rank <= 0.30)))
    sc_ew_ma = pd.Series(sc_ew_nav).rolling(ma_window, min_periods=min(ma_window, 40)).mean().to_numpy()
    return np.isfinite(sc_ew_ma) & (sc_ew_nav < sc_ew_ma)


def compute_vol_target_equity_budget(
    ret: np.ndarray,
    traded: np.ndarray,
    base_mask: np.ndarray,
    mv_rank: np.ndarray,
    *,
    smallcap_mv_pct: float = 0.40,
    vol_target: float = 0.14,
    min_weight: float = 0.25,
    max_weight: float = 0.80,
    ema_span: int = 5,
    ann_days: int = 242,
) -> np.ndarray:
    """Moreira-Muir (2017) continuous causal volatility-managed equity weight with zero binary cliff.

    Scales equity allocation inversely to `max(vol20, vol60)` of the liquid small-cap equal-weight
    market return, clipped to `[min_weight, max_weight]` and smoothed with a short causal EMA.
    """
    n_t = ret.shape[0]
    if n_t == 0:
        return np.zeros(0, dtype=np.float64)
    lo_w = float(np.clip(min_weight, 0.0, 1.0))
    hi_w = float(np.clip(max_weight, lo_w, 1.0))
    mid_w = 0.5 * (lo_w + hi_w)

    ret_a = np.where(traded, ret, np.nan)
    sc_r = safe_row_mean(ret_a, base_mask & (mv_rank <= float(smallcap_mv_pct)))
    s_r = pd.Series(sc_r)
    sqrt_ann = float(np.sqrt(ann_days))
    vol20 = (s_r.rolling(20, min_periods=10).std() * sqrt_ann).to_numpy(dtype=np.float64)
    vol60 = (s_r.rolling(60, min_periods=20).std() * sqrt_ann).to_numpy(dtype=np.float64)

    sigma_eff = np.where(
        np.isfinite(vol20) & np.isfinite(vol60),
        np.maximum(vol20, vol60),
        np.where(np.isfinite(vol20), vol20, np.where(np.isfinite(vol60), vol60, np.nan)),
    )
    raw_w = np.where(
        np.isfinite(sigma_eff) & (sigma_eff > 1e-4),
        np.clip(float(vol_target) / np.where(sigma_eff > 1e-4, sigma_eff, 1.0), lo_w, hi_w),
        mid_w,
    )
    if ema_span > 1:
        smoothed = pd.Series(raw_w).ewm(span=int(ema_span), adjust=False).mean().to_numpy(dtype=np.float64)
        return np.clip(smoothed, lo_w, hi_w)
    return raw_w


def compute_bear_regime_for_config(
    close_p: np.ndarray,
    ret: np.ndarray,
    traded: np.ndarray,
    base_mask: np.ndarray,
    mv_rank: np.ndarray,
    limit_down: np.ndarray,
    cfg: SmallCapMLConfig,
) -> np.ndarray:
    """Dispatch binary bear-regime detection according to `cfg.bear_regime_mode`."""
    mode = getattr(cfg, "bear_regime_mode", "state_machine")
    if mode in ("off", "vol_target"):
        return np.zeros(close_p.shape[0], dtype=bool)
    if mode == "simple_ma60":
        return compute_simple_ma60_bear_regime(ret, traded, base_mask, mv_rank, ma_window=60)
    return compute_bear_regime(
        close_p,
        ret,
        traded,
        base_mask,
        mv_rank,
        limit_down,
        min_dwell=cfg.bear_min_dwell,
        exit_ma20_mult=cfg.bear_exit_ma20_mult,
        exit_breadth_min=cfg.bear_exit_breadth_min,
        exit_confirm_days=cfg.bear_exit_confirm_days,
    )


def compute_liquidity_regime_signals(
    n_days: int,
    *,
    mode: str = "margin_open",
    margin_balance: np.ndarray | None = None,
    margin_buy: np.ndarray | None = None,
    amount: np.ndarray | None = None,
    traded: np.ndarray | None = None,
    z_window: int = 120,
    min_periods: int = 40,
    ignite_z: float = 1.8,
    market_amount_ignite_z: float = 1.5,
    capitulation_margin_chg20: float = -0.05,
    capitulation_rebound_z: float = 0.5,
    frozen_z: float = -1.0,
    frozen_confirm_days: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal `(bear_fast_exit, frozen_liquidity)` A-share liquidity signals.

    Modes:
    - `"margin_open"`: Uses day-t exchange margin_buy / margin_balance (published ~08:30 AM BJT
      on day t+1, strictly prior to 09:30 next_open execution).
    - `"margin_lag1"`: Applies an extra 1-day publication lag for ultra-conservative alignment.
    - `"market_amount"`: Pure 15:00 close total market turnover ignition (zero margin dependency).
    - `"off"`: Disabled (returns all-False masks).
    """
    bear_fast_exit = np.zeros(n_days, dtype=bool)
    frozen_liquidity = np.zeros(n_days, dtype=bool)
    if mode == "off" or n_days == 0:
        return bear_fast_exit, frozen_liquidity
    if mode not in ("margin_open", "margin_lag1", "market_amount"):
        raise ValueError(f"Unsupported liquidity_regime_mode: {mode}")

    mp = min(z_window, max(10, min_periods))

    if mode == "market_amount":
        if amount is None:
            return bear_fast_exit, frozen_liquidity
        amt_arr = np.asarray(amount, dtype=np.float64)
        if traded is not None:
            tot_amt = np.nansum(np.where(np.asarray(traded, dtype=bool), amt_arr, 0.0), axis=1)
        else:
            tot_amt = np.nansum(np.where(np.isfinite(amt_arr) & (amt_arr > 0.0), amt_arr, 0.0), axis=1)
        log_amt = pd.Series(tot_amt).where(tot_amt > 0.0, np.nan).apply(np.log)
        mu = log_amt.rolling(z_window, min_periods=mp).mean()
        sd = log_amt.rolling(z_window, min_periods=mp).std()
        amt_z = ((log_amt - mu) / sd.replace(0.0, np.nan)).to_numpy(dtype=np.float64)
        bear_fast_exit = np.isfinite(amt_z) & (amt_z > market_amount_ignite_z)
        return bear_fast_exit, frozen_liquidity

    if margin_balance is None or margin_buy is None:
        return bear_fast_exit, frozen_liquidity

    m_bal = pd.Series(np.asarray(margin_balance, dtype=np.float64)).replace(0.0, np.nan)
    m_buy = pd.Series(np.asarray(margin_buy, dtype=np.float64))
    ratio = m_buy / m_bal
    mu = ratio.rolling(z_window, min_periods=mp).mean()
    sd = ratio.rolling(z_window, min_periods=mp).std()
    mbuy_z = (ratio - mu) / sd.replace(0.0, np.nan)
    margin_chg20 = m_bal / m_bal.shift(20) - 1.0

    if mode == "margin_lag1":
        mbuy_z = mbuy_z.shift(1)
        margin_chg20 = margin_chg20.shift(1)

    z_arr = mbuy_z.to_numpy(dtype=np.float64)
    chg_arr = margin_chg20.to_numpy(dtype=np.float64)
    ignite = np.isfinite(z_arr) & (z_arr > ignite_z)
    cap_rebound = (
        np.isfinite(chg_arr)
        & (chg_arr < capitulation_margin_chg20)
        & np.isfinite(z_arr)
        & (z_arr > capitulation_rebound_z)
    )
    bear_fast_exit = ignite | cap_rebound
    frozen_raw = np.isfinite(z_arr) & (z_arr < frozen_z)
    if frozen_confirm_days > 1:
        frozen_liquidity = np.zeros(n_days, dtype=bool)
        streak = 0
        for t in range(n_days):
            streak = (streak + 1) if frozen_raw[t] else 0
            frozen_liquidity[t] = streak >= frozen_confirm_days
    else:
        frozen_liquidity = frozen_raw
    return bear_fast_exit, frozen_liquidity


def compute_equity_risk_budget_for_config(
    close_p: np.ndarray,
    ret: np.ndarray,
    traded: np.ndarray,
    base_mask: np.ndarray,
    mv_rank: np.ndarray,
    limit_down: np.ndarray,
    all_dates: pd.DatetimeIndex,
    cfg: SmallCapMLConfig,
    *,
    margin_balance: np.ndarray | None = None,
    margin_buy: np.ndarray | None = None,
    amount: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute causal `(regime_budget, active_eq, in_bear, bear_fast_exit, frozen_liq)` for any mode."""
    n_t = len(all_dates)
    mode = getattr(cfg, "bear_regime_mode", "state_machine")
    in_bear = compute_bear_regime_for_config(close_p, ret, traded, base_mask, mv_rank, limit_down, cfg)
    bear_fast_exit, frozen_liq = compute_liquidity_regime_signals(
        n_t,
        mode=cfg.liquidity_regime_mode,
        margin_balance=margin_balance,
        margin_buy=margin_buy,
        amount=amount,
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
    if mode == "vol_target":
        regime_budget = compute_vol_target_equity_budget(
            ret,
            traded,
            base_mask,
            mv_rank,
            smallcap_mv_pct=cfg.smallcap_mv_pct,
            vol_target=float(getattr(cfg, "equity_vol_target", 0.14)),
            min_weight=float(getattr(cfg, "min_equity_weight", 0.25)),
            max_weight=float(getattr(cfg, "max_equity_weight", 0.80)),
            ema_span=int(getattr(cfg, "vol_target_ema_span", 5)),
            ann_days=int(cfg.trading_days_per_year),
        )
        if cfg.april_scale < 1.0:
            regime_budget = np.where(is_april, regime_budget * float(cfg.april_scale), regime_budget)
        if cfg.liquidity_regime_mode != "off":
            regime_budget = np.where(frozen_liq, regime_budget * float(cfg.liquidity_frozen_scale), regime_budget)
        active_eq = regime_budget > 1e-6
        return regime_budget, active_eq, in_bear, bear_fast_exit, frozen_liq

    effective_bear = in_bear & (~bear_fast_exit)
    active_eq = (
        (~effective_bear)
        & ((~is_april) | (cfg.april_scale > 0.0))
        & ((~frozen_liq) | (cfg.liquidity_frozen_scale > 0.0))
    )
    regime_budget = np.ones(n_t, dtype=np.float64)
    regime_budget = np.where(frozen_liq, float(cfg.liquidity_frozen_scale), regime_budget)
    regime_budget = np.where(is_april, float(cfg.april_scale), regime_budget)
    regime_budget = np.where(effective_bear, 0.0, regime_budget)
    return regime_budget, active_eq, in_bear, bear_fast_exit, frozen_liq


def build_bond_gold_trend_shield(
    bond_r: np.ndarray,
    gold_r: np.ndarray,
    *,
    ma_w: int = 60,
    switch_bps: float = 2.0,
) -> np.ndarray:
    """Baseline 2-ETF shield: 70% 10Y Treasury + 30% Gold when Gold > MA(ma_w), else 100% 10Y Treasury."""
    if len(bond_r) == 0:
        return np.zeros(0, dtype=np.float64)
    gold_nav = np.cumprod(1.0 + gold_r)
    min_p = min(ma_w, max(20, ma_w // 2))
    gold_ma = pd.Series(gold_nav).rolling(ma_w, min_periods=min_p).mean().to_numpy()
    gold_up = np.where(np.isfinite(gold_ma), gold_nav > gold_ma, True)
    w_gold = np.concatenate([[0.30], np.where(gold_up[:-1], 0.30, 0.0)])
    w_bond = 1.0 - w_gold
    delta = np.abs(np.diff(np.concatenate([[0.30], w_gold])))
    return w_bond * bond_r + w_gold * gold_r - 2.0 * delta * (switch_bps / 1e4)


def build_macro_etf_shield_weights(
    nav_df: pd.DataFrame,
    ret_df: pd.DataFrame,
    prem_df: pd.DataFrame,
    elig_df: pd.DataFrame,
    *,
    pool: list[str],
    top_k: int = 2,
    hold_buf: int = 3,
    core_bond_w: float = 0.0,
    weighting: str = "ew",
    ma_w: int = 60,
    rebal_weeks: int = 1,
    week_phase: int = 0,
    entry_prem_cap: float = 0.015,
    hold_prem_cap: float = 0.030,
) -> pd.DataFrame:
    """Pure-domestic macro ETF allocator with rank-hysteresis buffer and entry/hold premium caps."""
    cols = list(DOMESTIC_MACRO_ETFS.keys())
    col_idx = {c: i for i, c in enumerate(cols)}
    n_t = len(nav_df)
    w_out = np.zeros((n_t, len(cols)), dtype=np.float64)

    ma = nav_df.rolling(ma_w, min_periods=min(ma_w, max(ma_w // 2, 20))).mean()
    ret20 = nav_df / nav_df.shift(20) - 1.0
    ret60 = nav_df / nav_df.shift(60) - 1.0
    vol20 = ret_df.rolling(20, min_periods=12).std() * np.sqrt(242.0)
    vol60 = ret_df.rolling(60, min_periods=30).std() * np.sqrt(242.0)
    v20_eff = np.maximum(vol20.fillna(0.15), 0.035)
    v60_eff = np.maximum(vol60.fillna(0.15), 0.035)
    score_df = (0.50 * (ret20 / v20_eff) + 0.50 * (ret60 / v60_eff)).rolling(3, min_periods=1).mean()

    dates = nav_df.index
    dates_naive = dates.tz_localize(None) if dates.tz is not None else dates
    # Monday-anchored absolute week index (invariant to slice start and year boundaries)
    anchor_monday = pd.Timestamp("2018-01-01")
    abs_wk = ((dates_naive.normalize() - anchor_monday).days // 7).to_numpy(dtype=np.int64)
    phase = int(week_phase) % max(1, int(rebal_weeks))
    wk_ends = np.flatnonzero(abs_wk[:-1] != abs_wk[1:])
    rebal_days = np.zeros(n_t, dtype=bool)
    if len(wk_ends) > 0:
        rebal_days[wk_ends[abs_wk[wk_ends] % rebal_weeks == phase]] = True
    # Trigger on the final session only if it is a scheduled Friday close (zero daily live drift)
    if n_t > 0 and int(dates_naive[-1].weekday()) == 4 and (int(abs_wk[-1]) % rebal_weeks == phase):
        rebal_days[-1] = True

    anchor_bond = "511260.SH"
    cash_etf = "511880.SH"
    held_sats: list[str] = []
    curr_w = np.zeros(len(cols), dtype=np.float64)
    curr_w[col_idx[anchor_bond]] = 1.0

    for t in range(n_t):
        if t == 0 or rebal_days[t]:
            w_t = np.zeros(len(cols), dtype=np.float64)
            b10_ok = bool(elig_df[anchor_bond].iloc[t])
            b10_up = (not b10_ok) or (nav_df[anchor_bond].iloc[t] >= ma[anchor_bond].iloc[t])
            safe_asset = anchor_bond if (b10_ok and b10_up) else cash_etf

            sat_budget = 1.0 - core_bond_w
            if core_bond_w > 0.0:
                if (
                    bool(elig_df["511090.SH"].iloc[t])
                    and nav_df["511090.SH"].iloc[t] > ma["511090.SH"].iloc[t]
                    and np.isfinite(score_df["511090.SH"].iloc[t])
                    and score_df["511090.SH"].iloc[t] > 0.0
                    and abs(prem_df["511090.SH"].iloc[t]) <= entry_prem_cap
                ):
                    w_t[col_idx["511090.SH"]] += 0.50 * core_bond_w
                    w_t[col_idx[safe_asset]] += 0.50 * core_bond_w
                else:
                    w_t[col_idx[safe_asset]] += core_bond_w

            ranked: list[tuple[float, str, float, float]] = []
            for c in pool:
                if not bool(elig_df[c].iloc[t]):
                    continue
                nv = nav_df[c].iloc[t]
                mv = ma[c].iloc[t]
                sc = score_df[c].iloc[t]
                pr = float(prem_df[c].iloc[t])
                if not (np.isfinite(nv) and np.isfinite(mv) and np.isfinite(sc)):
                    continue
                if nv > mv and sc > 0.0:
                    v20 = float(vol20[c].iloc[t]) if np.isfinite(vol20[c].iloc[t]) else 0.15
                    ranked.append((float(sc), c, max(v20, 0.03), abs(pr)))

            ranked.sort(key=lambda x: x[0], reverse=True)
            rank_pos = {c: idx + 1 for idx, (_sc, c, _v, _p) in enumerate(ranked)}
            info_map = {c: (sc, v, pr) for sc, c, v, pr in ranked}

            chosen: list[str] = []
            if hold_buf > top_k:
                for c in held_sats:
                    if c in rank_pos and rank_pos[c] <= hold_buf and info_map[c][2] <= hold_prem_cap:
                        chosen.append(c)
                        if len(chosen) >= top_k:
                            break
            for _sc, c, _v, pr in ranked:
                if len(chosen) >= top_k:
                    break
                if c not in chosen and pr <= entry_prem_cap:
                    chosen.append(c)

            held_sats = list(chosen)

            if not chosen:
                w_t[col_idx[safe_asset]] += sat_budget
            elif weighting == "ew":
                slot_w = sat_budget / float(top_k)
                for c in chosen:
                    w_t[col_idx[c]] += slot_w
                if len(chosen) < top_k:
                    w_t[col_idx[safe_asset]] += sat_budget * (1.0 - len(chosen) / float(top_k))
            else:
                invs = np.array([1.0 / max(info_map[c][1], 0.08) for c in chosen], dtype=np.float64)
                invs /= np.sum(invs)
                fill_r = min(1.0, len(chosen) / float(top_k))
                for wr, c in zip(invs, chosen):
                    w_t[col_idx[c]] += sat_budget * fill_r * float(wr)
                if fill_r < 1.0:
                    w_t[col_idx[safe_asset]] += sat_budget * (1.0 - fill_r)
            curr_w = w_t
        w_out[t] = curr_w

    return pd.DataFrame(w_out, index=dates, columns=cols)


def simulate_etf_shield(
    weights_sig: pd.DataFrame,
    ret_df: pd.DataFrame,
    *,
    cost_bps: float = 5.0,
) -> tuple[np.ndarray, float]:
    """Causal ETF shield simulation: signal weights at close(t) earn day(t+1) return minus cost."""
    w_sig = weights_sig.to_numpy(dtype=np.float64)
    r_mat = ret_df[weights_sig.columns].to_numpy(dtype=np.float64)
    w_exec = np.vstack([np.zeros((1, w_sig.shape[1])), w_sig[:-1]])
    w_prev = np.vstack([np.zeros((1, w_sig.shape[1])), w_exec[:-1]])
    traded_notional = np.sum(np.abs(w_exec - w_prev), axis=1)
    net_ret = np.sum(w_exec * r_mat, axis=1) - traded_notional * (cost_bps / 1e4)
    ann_to = float(np.mean(traded_notional) * 242.0)
    return net_ret, ann_to


def simulate_etf_shield_aligned(
    weights_sig: pd.DataFrame,
    ret_on_df: pd.DataFrame,
    ret_intra_df: pd.DataFrame,
    *,
    cost_bps: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Strictly causal close-to-close aligned ETF shield split into overnight and intraday legs.

    On day t:
    - `w_prev[t]` (held from open(t-1) across close(t-1)) earns `ret_on[t]` (`close(t-1)->open(t)`).
    - `w_exec[t] = w_sig[t-1]` (rebalanced at open(t)) earns `ret_intra[t]` (`open(t)->close(t)`),
      minus internal ETF rebalance cost.
    Uses zero `open(t+1)` information and matches the exact `[close(t-1), close(t)]` equity timeline.
    """
    w_sig = weights_sig.to_numpy(dtype=np.float64)
    r_on = ret_on_df[weights_sig.columns].to_numpy(dtype=np.float64)
    r_intra = ret_intra_df[weights_sig.columns].to_numpy(dtype=np.float64)
    w_exec = np.vstack([np.zeros((1, w_sig.shape[1])), w_sig[:-1]])
    w_prev = np.vstack([np.zeros((1, w_sig.shape[1])), w_exec[:-1]])
    traded_notional = np.sum(np.abs(w_exec - w_prev), axis=1)
    sh_on = np.sum(w_prev * r_on, axis=1)
    sh_intra = np.sum(w_exec * r_intra, axis=1) - traded_notional * (cost_bps / 1e4)
    sh_cc = sh_on + sh_intra
    ann_to = float(np.mean(traded_notional) * 242.0)
    return sh_cc, sh_on, sh_intra, ann_to


def overlay_idle_cash_with_etf(
    eq_ret: np.ndarray,
    eq_lev: np.ndarray,
    etf_ret: np.ndarray,
    etf_switch_bps: float = 5.0,
    *,
    aligned_at_open: bool = False,
) -> np.ndarray:
    """Park uninvested equity cash (`1 - eq_lev`) causally into the macro ETF shield.

    When `aligned_at_open=True`, `eq_lev` represents causal post-open leverage on day t
    (known at open(t)) matching open-to-open `etf_ret`, preventing 200% double-counting
    on equity re-entry days.
    """
    if len(eq_ret) == 0:
        return np.zeros(0, dtype=np.float64)
    cash_w = np.clip(1.0 - eq_lev, 0.0, 1.0)
    prev_cash_w = np.concatenate([[1.0], cash_w[:-1]])
    cost = np.abs(cash_w - prev_cash_w) * (etf_switch_bps / 1e4)
    active_cash_w = cash_w if aligned_at_open else prev_cash_w
    return eq_ret + active_cash_w * etf_ret - cost


def overlay_idle_cash_with_etf_aligned(
    eq_ret: np.ndarray,
    eq_open_lev: np.ndarray,
    sh_on: np.ndarray,
    sh_intra: np.ndarray,
    etf_switch_bps: float = 5.0,
) -> np.ndarray:
    """Strictly causal `[close(t-1), close(t)]` idle-cash ETF overlay with zero `open(t+1)` leakage.

    On day t, yesterday's post-open idle cash weight `1 - eq_open_lev[t-1]` earns overnight ETF
    return `sh_on[t]` (`close(t-1)->open(t)`), and today's post-open idle cash weight
    `1 - eq_open_lev[t]` earns intraday ETF return `sh_intra[t]` (`open(t)->close(t)`).
    """
    if len(eq_ret) == 0:
        return np.zeros(0, dtype=np.float64)
    cash_w = np.clip(1.0 - eq_open_lev, 0.0, 1.0)
    prev_cash_w = np.concatenate([[1.0], cash_w[:-1]])
    cost = np.abs(cash_w - prev_cash_w) * (etf_switch_bps / 1e4)
    return eq_ret + prev_cash_w * sh_on + cash_w * sh_intra - cost


def build_all_weather_erc_weights(
    ret_df: pd.DataFrame,
    elig_df: pd.DataFrame,
    *,
    vol_window: int = 60,
    rebal_weeks: int = 4,
    week_phase: int = 0,
    min_vol: float = 0.025,
) -> pd.DataFrame:
    """Trend-free permanent inverse-volatility defensive core (10Y Treasury + Gold, monthly rebalanced).

    Zero momentum, zero moving-average timing, zero top-K winner chasing: allocates purely by
    trailing causal inverse volatility across eligible sovereign bond (`511260.SH`) and gold
    (`518880.SH`) ETFs, falling back to money market (`511880.SH`) if neither is eligible.
    """
    cols = list(DOMESTIC_MACRO_ETFS.keys())
    col_idx = {c: i for i, c in enumerate(cols)}
    dates = ret_df.index
    n_t = len(dates)
    w_out = np.zeros((n_t, len(cols)), dtype=np.float64)
    if n_t == 0:
        return pd.DataFrame(w_out, index=dates, columns=cols)

    vol = ret_df.rolling(vol_window, min_periods=min(vol_window, max(20, vol_window // 2))).std() * np.sqrt(242.0)

    dates_naive = dates.tz_localize(None) if dates.tz is not None else dates
    anchor_monday = pd.Timestamp("2018-01-01")
    abs_wk = ((dates_naive.normalize() - anchor_monday).days // 7).to_numpy(dtype=np.int64)
    rw = max(1, int(rebal_weeks))
    phase = int(week_phase) % rw
    wk_ends = np.flatnonzero(abs_wk[:-1] != abs_wk[1:])
    rebal_days = np.zeros(n_t, dtype=bool)
    if len(wk_ends) > 0:
        rebal_days[wk_ends[abs_wk[wk_ends] % rw == phase]] = True
    if n_t > 0 and int(dates_naive[-1].weekday()) == 4 and (int(abs_wk[-1]) % rw == phase):
        rebal_days[-1] = True

    core_assets = ("511260.SH", "518880.SH")
    cash_etf = "511880.SH"
    curr_w = np.zeros(len(cols), dtype=np.float64)
    curr_w[col_idx[cash_etf]] = 1.0

    for t in range(n_t):
        if t == 0 or rebal_days[t]:
            w_t = np.zeros(len(cols), dtype=np.float64)
            avail = [c for c in core_assets if c in elig_df.columns and bool(elig_df[c].iloc[t])]
            if not avail:
                w_t[col_idx[cash_etf]] = 1.0
            else:
                inv_v = []
                for c in avail:
                    v_c = float(vol[c].iloc[t]) if (c in vol.columns and np.isfinite(vol[c].iloc[t])) else 0.08
                    inv_v.append(1.0 / max(v_c, float(min_vol)))
                inv_arr = np.asarray(inv_v, dtype=np.float64)
                inv_arr /= float(np.sum(inv_arr))
                for wr, c in zip(inv_arr, avail):
                    w_t[col_idx[c]] = float(wr)
            curr_w = w_t
        w_out[t] = curr_w

    return pd.DataFrame(w_out, index=dates, columns=cols)


def _build_shield_signal_weights(
    dates: pd.DatetimeIndex,
    cfg: SmallCapMLConfig,
    ret_tr: pd.DataFrame,
    nav_df: pd.DataFrame,
    prem_df: pd.DataFrame,
    elig_df: pd.DataFrame,
    *,
    week_phase: int = 0,
) -> pd.DataFrame:
    """Construct daily close(t) signal weights for any configured shield pool."""
    cols = list(DOMESTIC_MACRO_ETFS.keys())
    if cfg.shield_pool == "money_market_only":
        w_df = pd.DataFrame(0.0, index=dates, columns=cols)
        w_df["511880.SH"] = 1.0
        return w_df

    if cfg.shield_pool == "all_weather_erc":
        return build_all_weather_erc_weights(
            ret_tr,
            elig_df,
            vol_window=60,
            rebal_weeks=max(4, int(cfg.shield_rebal_weeks)),
            week_phase=week_phase,
        )

    if cfg.shield_pool == "bond_gold_trend":
        gold_nav = np.cumprod(1.0 + ret_tr["518880.SH"].to_numpy())
        min_p = min(cfg.shield_ma_window, max(20, cfg.shield_ma_window // 2))
        gold_ma = pd.Series(gold_nav).rolling(cfg.shield_ma_window, min_periods=min_p).mean().to_numpy()
        w_gold = np.where(np.isfinite(gold_ma), np.where(gold_nav > gold_ma, 0.30, 0.0), 0.30)
        w_df = pd.DataFrame(0.0, index=dates, columns=cols)
        w_df["511260.SH"] = 1.0 - w_gold
        w_df["518880.SH"] = w_gold
        return w_df

    pool = MACRO_SHIELD_POOLS[cfg.shield_pool]
    return build_macro_etf_shield_weights(
        nav_df,
        ret_tr,
        prem_df,
        elig_df,
        pool=pool,
        top_k=cfg.shield_top_k,
        hold_buf=cfg.shield_hold_buf,
        rebal_weeks=cfg.shield_rebal_weeks,
        week_phase=week_phase,
        ma_w=cfg.shield_ma_window,
        entry_prem_cap=cfg.shield_entry_prem_cap,
        hold_prem_cap=cfg.shield_hold_prem_cap,
        weighting=cfg.shield_weighting,
    )


def build_macro_shield(
    dates: pd.DatetimeIndex,
    cfg: SmallCapMLConfig,
    *,
    week_phase: int = 0,
) -> tuple[np.ndarray, pd.DataFrame, float]:
    """Build macro ETF shield return series and daily weight table per `cfg`."""
    ret_tr, ret_oo, nav_df, prem_df, elig_df = load_macro_etf_panel(dates, etf_dir=cfg.macro_etf_dir)
    cost_bps = cfg.effective_shield_cost_bps

    if cfg.shield_pool == "bond_gold_trend":
        sh_ret = build_bond_gold_trend_shield(
            ret_tr["511260.SH"].to_numpy(),
            ret_tr["518880.SH"].to_numpy(),
            ma_w=cfg.shield_ma_window,
            switch_bps=cost_bps,
        )
        w_df = _build_shield_signal_weights(dates, cfg, ret_tr, nav_df, prem_df, elig_df, week_phase=week_phase)
        w_gold = w_df["518880.SH"].to_numpy()
        delta = np.abs(np.diff(np.concatenate([[0.30], w_gold]))) if len(w_gold) > 0 else np.zeros(0)
        ann_to = float(np.mean(2.0 * delta) * 242.0) if len(delta) > 0 else 0.0
        return sh_ret, w_df, ann_to

    w_df = _build_shield_signal_weights(dates, cfg, ret_tr, nav_df, prem_df, elig_df, week_phase=week_phase)
    ret_exec = ret_oo if cfg.shield_exec == "market_open" else ret_tr
    sh_ret, ann_to = simulate_etf_shield(w_df, ret_exec, cost_bps=cost_bps)
    return sh_ret, w_df, ann_to


def build_macro_shield_aligned(
    dates: pd.DatetimeIndex,
    cfg: SmallCapMLConfig,
    *,
    week_phase: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, float]:
    """Build strictly causal close-aligned `(sh_cc, sh_on, sh_intra, weights, ann_to)` ETF shield."""
    ret_tr, _ret_oo, nav_df, prem_df, elig_df = load_macro_etf_panel(dates, etf_dir=cfg.macro_etf_dir)
    w_df = _build_shield_signal_weights(dates, cfg, ret_tr, nav_df, prem_df, elig_df, week_phase=week_phase)
    cost_bps = cfg.effective_shield_cost_bps

    if cfg.shield_exec == "market_open":
        ret_on, ret_intra = load_macro_etf_intraday_panel(dates, etf_dir=cfg.macro_etf_dir)
    else:
        ret_on = pd.DataFrame(0.0, index=dates, columns=ret_tr.columns)
        ret_intra = ret_tr

    sh_cc, sh_on, sh_intra, ann_to = simulate_etf_shield_aligned(w_df, ret_on, ret_intra, cost_bps=cost_bps)
    return sh_cc, sh_on, sh_intra, w_df, ann_to
