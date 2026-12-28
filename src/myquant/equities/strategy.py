"""End-to-end backtest orchestration for the China A-share small-cap ML equity strategy."""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from myquant.core.engine import SimConfig, simulate_exposures
from myquant.core.panel import MarketPanel
from myquant.core.signals import ts_shift
from myquant.core.utils import ensure_utc
from myquant.equities.adaptive_allocator import (
    is_star_board_symbol,
    simulate_adaptive_equal_weight_backtest,
)
from myquant.equities.config import SmallCapMLConfig
from myquant.equities.features import (
    build_packed_smallcap_features,
    fast_cs_rank,
    fast_rowwise_corr,
    rolling_mean,
)
from myquant.equities.macro_shield import (
    build_macro_shield,
    build_macro_shield_aligned,
    compute_bear_regime,
    compute_bear_regime_for_config,
    compute_liquidity_regime_signals,
    overlay_idle_cash_with_etf,
    overlay_idle_cash_with_etf_aligned,
)
from myquant.equities.models import (
    build_industry_residual_target,
    build_open_to_open_target,
    build_training_targets,
    train_smallcap_ml_ensemble,
)
from myquant.equities.portfolio_optimizer import build_covariance_l1_weights
from myquant.equities.universe import CausalUniverseMasks, build_causal_liquid_universe


@dataclass
class SmallCapMLResult:
    """Structured output returned by `run_smallcap_ml_backtest`."""

    config: SmallCapMLConfig
    dates: pd.DatetimeIndex
    symbols: list[str]
    daily: pd.DataFrame
    equity_weights: np.ndarray
    shield_weights: pd.DataFrame
    metrics_full: dict[str, float]
    metrics_is: dict[str, float]
    metrics_oos: dict[str, float]
    metrics_equity_only: dict[str, float]
    yearly_returns: pd.Series
    annual_turnover: float
    orders_per_week: float
    model_ic_summary: pd.DataFrame


def load_equity_research_data(
    cfg: SmallCapMLConfig,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], pd.DatetimeIndex]:
    """Load the 3 aligned equity research archives from `cfg.equity_data_dir`."""
    for p in (cfg.panel_path, cfg.hetero_path, cfg.hetero_extra_path):
        if not p.exists():
            raise FileNotFoundError(f"Required equity research file not found: {p}")

    with np.load(cfg.panel_path, allow_pickle=False) as zp:
        panel_data = {k: zp[k] for k in zp.files}
    with np.load(cfg.hetero_path, allow_pickle=True) as zh1:
        hetero_data = {k: zh1[k] for k in zh1.files}
    with np.load(cfg.hetero_extra_path, allow_pickle=True) as zh2:
        hetero_extra_data = {k: zh2[k] for k in zh2.files}

    dates = pd.DatetimeIndex(pd.to_datetime(panel_data["dates_ns"], unit="ns", utc=True), name="datetime")
    return panel_data, hetero_data, hetero_extra_data, dates


def cache_to_market_panel(
    panel_data: dict[str, np.ndarray],
    *,
    idx_slice: np.ndarray | None = None,
    causal_limits: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> MarketPanel:
    """Reconstruct a `MarketPanel` from cached numpy arrays with optional causal price limits."""
    sl = slice(None) if idx_slice is None else idx_slice
    dates = pd.DatetimeIndex(pd.to_datetime(panel_data["dates_ns"][sl], unit="ns", utc=True), name="datetime")
    if causal_limits is not None:
        lu, ld, luo, ldo = causal_limits
    else:
        lu = panel_data["limit_up"]
        ld = panel_data["limit_down"]
        luo = panel_data["limit_up_open"]
        ldo = panel_data["limit_down_open"]

    return MarketPanel(
        dates=dates,
        symbols=[str(s) for s in panel_data["symbols"]],
        open=np.ascontiguousarray(panel_data["open"][sl], dtype=np.float64),
        high=np.ascontiguousarray(panel_data["high"][sl], dtype=np.float64),
        low=np.ascontiguousarray(panel_data["low"][sl], dtype=np.float64),
        close=np.ascontiguousarray(panel_data["close"][sl], dtype=np.float64),
        volume=np.ascontiguousarray(panel_data["volume"][sl], dtype=np.float64),
        amount=np.ascontiguousarray(panel_data["amount"][sl], dtype=np.float64),
        returns=np.ascontiguousarray(panel_data["returns"][sl], dtype=np.float64),
        volatility=np.ascontiguousarray(panel_data["volatility"][sl], dtype=np.float64),
        traded=np.ascontiguousarray(panel_data["traded"][sl], dtype=bool),
        eligible=np.ascontiguousarray(panel_data["eligible"][sl], dtype=bool),
        limit_up=np.ascontiguousarray(lu[sl], dtype=bool),
        limit_down=np.ascontiguousarray(ld[sl], dtype=bool),
        limit_up_open=np.ascontiguousarray(luo[sl], dtype=bool),
        limit_down_open=np.ascontiguousarray(ldo[sl], dtype=bool),
        turnover_rate=np.ascontiguousarray(panel_data["turnover_rate"][sl], dtype=np.float64),
        outstanding_share=np.ascontiguousarray(panel_data["outstanding_share"][sl], dtype=np.float64),
    )


def build_buffered_topk_weights(
    score: np.ndarray,
    univ_mask: np.ndarray,
    sw_l1: np.ndarray,
    *,
    top_k: int = 20,
    sell_buffer_k: int = 120,
    max_ind_weight: float = 0.25,
    min_hold_days: int = 10,
    check_every: int = 1,
) -> np.ndarray:
    """Causal daily buffered equal-weight top-K allocator with min-hold and industry cap."""
    n_t, n_s = score.shape
    w = np.zeros((n_t, n_s), dtype=np.float64)
    groups = np.where(sw_l1 == "", "_OTHER", sw_l1)
    max_per_ind = max(1, int(np.floor(top_k * max_ind_weight + 1e-9)))

    held_age: dict[int, int] = {}
    curr_w = np.zeros(n_s, dtype=np.float64)

    for t in range(n_t):
        for i in list(held_age.keys()):
            held_age[i] += 1

        if t % check_every != 0 and len(held_age) > 0:
            w[t] = curr_w
            continue

        sc = score[t]
        valid = univ_mask[t] & np.isfinite(sc)
        cands = np.flatnonzero(valid)
        if len(cands) < max(5, top_k):
            curr_w = np.zeros(n_s, dtype=np.float64)
            held_age = {}
            w[t] = curr_w
            continue

        order = cands[np.argsort(-sc[cands])]
        rank_of = {int(idx): r + 1 for r, idx in enumerate(order)}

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

        held_age = {i: held_age.get(i, 0) for i in selected}
        curr_w = np.zeros(n_s, dtype=np.float64)
        curr_w[selected] = 1.0 / float(len(selected))
        w[t] = curr_w
    return w


def apply_regime_state_machine(
    equity_weights: np.ndarray,
    bear_mask: np.ndarray,
    *,
    april_mask: np.ndarray | None = None,
    april_scale: float = 0.0,
    bear_fast_exit: np.ndarray | None = None,
    frozen_liquidity: np.ndarray | None = None,
    frozen_scale: float = 0.5,
) -> np.ndarray:
    """Scale equity exposure by bear regime, April filter, and causal liquidity signals."""
    effective_bear = (
        np.asarray(bear_mask, dtype=bool) & (~np.asarray(bear_fast_exit, dtype=bool))
        if bear_fast_exit is not None
        else np.asarray(bear_mask, dtype=bool)
    )
    scale = np.ones(equity_weights.shape[0], dtype=np.float64)
    if frozen_liquidity is not None:
        scale = np.where(np.asarray(frozen_liquidity, dtype=bool), float(frozen_scale), scale)
    if april_mask is not None:
        scale = np.where(np.asarray(april_mask, dtype=bool), float(april_scale), scale)
    scale = np.where(effective_bear, 0.0, scale)
    return equity_weights * scale[:, None]


def count_weekly_orders(weights: np.ndarray, active_mask: np.ndarray) -> float:
    """Approximate average weekly buy/sell order count (per 5 trading days)."""
    w = np.where(np.isfinite(weights), weights, 0.0)
    if w.shape[0] == 0:
        return 0.0
    prev = np.vstack([np.zeros((1, w.shape[1])), w[:-1]])
    changed = (np.abs(w - prev) > 0.015) & (active_mask[:, None] | (prev > 0.015))
    return float(np.mean(np.sum(changed, axis=1)) * 5.0)


def compute_perf_summary(rets: pd.Series, ann_days: int = 242) -> dict[str, float]:
    """Compute concise annualized performance metrics from a daily return Series."""
    r = rets.dropna().to_numpy(dtype=np.float64)
    if len(r) < 5:
        return {}
    nav = np.cumprod(1.0 + r)
    tot = float(nav[-1] - 1.0)
    yrs = len(r) / float(ann_days)
    cagr = float(nav[-1] ** (1.0 / yrs) - 1.0) if nav[-1] > 0.0 else -1.0
    vol = float(np.std(r, ddof=1) * np.sqrt(ann_days)) if len(r) > 1 else 0.0
    sharpe = float((np.mean(r) * ann_days) / vol) if vol > 1e-12 else 0.0
    down = r[r < 0.0]
    dvol = float(np.sqrt(np.mean(down * down)) * np.sqrt(ann_days)) if len(down) > 0 else 1e-12
    sortino = float((np.mean(r) * ann_days) / dvol) if dvol > 1e-12 else 0.0
    peak = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    mdd = float(np.min(nav / peak - 1.0))
    calmar = float(cagr / abs(mdd)) if abs(mdd) > 1e-12 else 0.0
    return {
        "Total%": round(tot * 100.0, 2),
        "CAGR%": round(cagr * 100.0, 2),
        "Vol%": round(vol * 100.0, 2),
        "Sharpe": round(sharpe, 2),
        "Sortino": round(sortino, 2),
        "MDD%": round(mdd * 100.0, 2),
        "Calmar": round(calmar, 2),
    }


def compute_yearly_returns(rets: pd.Series) -> pd.Series:
    """Compute calendar-year compounded percentage returns."""
    vals = {
        int(yr): round(float((np.prod(1.0 + grp.to_numpy()) - 1.0) * 100.0), 2)
        for yr, grp in rets.groupby(rets.index.year)
    }
    return pd.Series(vals, name="Return%")


def _summarize_model_ics(
    scores: dict[str, np.ndarray],
    sc40_mask: np.ndarray,
    tgt_o10: np.ndarray,
    ind_o10: np.ndarray,
    eval_mask: np.ndarray,
    is_slice: np.ndarray,
    oos_slice: np.ndarray,
) -> pd.DataFrame:
    r_o10 = fast_cs_rank(tgt_o10, mask=sc40_mask, pct=True)[eval_mask]
    r_i10 = fast_cs_rank(ind_o10, mask=sc40_mask, pct=True)[eval_mask]

    def _mean_ir(v: np.ndarray, sl: np.ndarray) -> tuple[float, float]:
        x = v[sl]
        x = x[np.isfinite(x)]
        if len(x) < 5:
            return float("nan"), float("nan")
        sd = float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
        return float(np.mean(x) * 100.0), float(np.mean(x) / max(sd, 1e-8))

    rows: list[dict[str, float | str]] = []
    for nm, sc in scores.items():
        fr = fast_cs_rank(sc, mask=sc40_mask, pct=True)[eval_mask]
        v10 = fast_rowwise_corr(fr, r_o10)
        vi10 = fast_rowwise_corr(fr, r_i10)
        is_ic, is_ir = _mean_ir(v10, is_slice)
        oos_ic, oos_ir = _mean_ir(v10, oos_slice)
        oos_i_ic, oos_i_ir = _mean_ir(vi10, oos_slice)
        full_ic, full_ir = _mean_ir(v10, np.ones(len(v10), dtype=bool))
        rows.append(
            {
                "Model": nm,
                "Full_O10_IC%": round(full_ic, 2),
                "Full_O10_IR": round(full_ir, 2),
                "IS_O10_IC%": round(is_ic, 2),
                "IS_O10_IR": round(is_ir, 2),
                "OOS_O10_IC%": round(oos_ic, 2),
                "OOS_O10_IR": round(oos_ir, 2),
                "OOS_Ind10_IC%": round(oos_i_ic, 2),
                "OOS_Ind10_IR": round(oos_i_ir, 2),
            }
        )
    return pd.DataFrame(rows)


def run_smallcap_ml_backtest(
    cfg: SmallCapMLConfig | None = None,
    *,
    save_dir: Path | str | None = None,
    verbose: bool = True,
) -> SmallCapMLResult:
    """Execute the causal China A-share small-cap ML equity backtest with macro ETF shield."""
    cfg = cfg or SmallCapMLConfig()
    t0 = time.time()

    if verbose:
        print(
            f"Starting small-cap ML backtest (arch={cfg.model_architecture}, allocator={cfg.portfolio_allocator}, "
            f"target={cfg.target_mode}, horizons={cfg.horizons}, features={cfg.feature_set}, "
            f"liquidity={cfg.liquidity_regime_mode}, shield={cfg.shield_pool}/{cfg.shield_weighting}, "
            f"exec={cfg.shield_exec}, eval={cfg.eval_start}..{cfg.eval_end or 'latest'}, "
            f"n_seeds={cfg.n_seeds})...",
            flush=True,
        )

    for p in (cfg.panel_path, cfg.hetero_path, cfg.hetero_extra_path):
        if not p.exists():
            raise FileNotFoundError(f"Required equity research file not found: {p}")

    needed_panel_keys = {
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
        "bench_000852_SH",
        "bench_932000_CSI",
    }
    with np.load(cfg.panel_path, allow_pickle=False) as zp:
        panel_data = {k: zp[k] for k in zp.files if k in needed_panel_keys}
    all_dates = pd.DatetimeIndex(pd.to_datetime(panel_data["dates_ns"], unit="ns", utc=True), name="datetime")
    symbols = [str(s) for s in panel_data["symbols"]]
    if "board" in panel_data:
        board_arr = np.asarray(panel_data["board"], dtype=str)
        is_star = (np.char.lower(board_arr) == "star") | np.asarray(
            [is_star_board_symbol(s) for s in symbols], dtype=bool
        )
    else:
        is_star = np.asarray([is_star_board_symbol(s) for s in symbols], dtype=bool)
    sw_l1 = panel_data["sw_l1"]
    uniq_ind, ind_codes = np.unique(np.where(sw_l1 == "", "_OTHER", sw_l1), return_inverse=True)
    n_ind = len(uniq_ind)

    start_ts = pd.Timestamp(ensure_utc(cfg.eval_start))
    eval_mask = np.asarray(all_dates >= start_ts, dtype=bool)
    if cfg.eval_end is not None:
        end_ts = pd.Timestamp(ensure_utc(cfg.eval_end))
        eval_mask = eval_mask & np.asarray(all_dates <= end_ts, dtype=bool)
    if not np.any(eval_mask):
        raise ValueError(f"No trading dates match eval window [{cfg.eval_start}, {cfg.eval_end}]")

    eval_dates = all_dates[eval_mask]
    first_eval_idx = int(np.flatnonzero(eval_mask)[0])
    # Preserve full warmup when starting at or before 2018-01-01; skip obsolete earlier refits on later slices
    predict_start_idx = (
        0 if start_ts <= pd.Timestamp("2018-01-01", tz="UTC") else max(0, first_eval_idx - 35)
    )

    # 1-2. Stream hetero archives lazily (zero full-archive decompression into RAM)
    with np.load(cfg.hetero_path, allow_pickle=True) as zh1, np.load(
        cfg.hetero_extra_path, allow_pickle=True
    ) as zh2:
        univ: CausalUniverseMasks = build_causal_liquid_universe(
            panel_data, zh1, zh2, all_dates, cfg
        )
        if verbose:
            print(
                f"  Causal tradable small-cap universe avg size: "
                f"{univ.tradable_universe[eval_mask].sum(axis=1).mean():.0f} stocks/day "
                f"({time.time() - t0:.1f}s)",
                flush=True,
            )

        X_features = build_packed_smallcap_features(
            panel_data,
            zh1,
            zh2,
            univ.base_liquid,
            univ.smallcap_pool,
            univ.pv_mv,
            feature_set=cfg.feature_set,
        )

    for unused_key in (
        "val_total_mv",
        "val_circ_mv",
        "val_pe_ttm",
        "val_pb",
        "val_ps",
        "val_pcf",
        "val_peg",
        "board",
        "days_since_ipo",
    ):
        panel_data.pop(unused_key, None)
    gc.collect()
    if verbose:
        print(
            f"  Feature matrix ready: shape={X_features.shape}, size={X_features.nbytes / 1e9:.2f} GB "
            f"({time.time() - t0:.1f}s)",
            flush=True,
        )

    # 3. Strictly causal open-to-open targets per configured target_mode
    open_p = panel_data["open"].astype(np.float64)
    close_p = panel_data["close"].astype(np.float64)
    ret = panel_data["returns"].astype(np.float64)
    traded = panel_data["traded"].astype(bool)

    raw_tgts, train_tgts = build_training_targets(
        open_p,
        ret,
        traded,
        univ.limit_up_open,
        univ.smallcap_pool,
        ind_codes,
        n_ind,
        cfg,
        limit_down_open=univ.limit_down_open,
    )
    tgt_o10 = raw_tgts[10] if 10 in raw_tgts else build_open_to_open_target(open_p, traded, univ.limit_up_open, 10)
    ind_o10 = build_industry_residual_target(tgt_o10, univ.smallcap_pool, ind_codes, n_ind)

    # 4. Walk-forward ML ensemble
    scores = train_smallcap_ml_ensemble(
        X_features,
        univ.smallcap_pool,
        train_tgts,
        univ.vol_20,
        all_dates,
        cfg,
        predict_start_idx=predict_start_idx,
        verbose=verbose,
    )
    del X_features, train_tgts
    gc.collect()

    is_cutoff = pd.Timestamp(ensure_utc(cfg.is_end))
    is_slice = np.asarray(eval_dates <= is_cutoff, dtype=bool)
    oos_slice = np.asarray(eval_dates > is_cutoff, dtype=bool)
    model_ic_df = _summarize_model_ics(scores, univ.smallcap_pool, tgt_o10, ind_o10, eval_mask, is_slice, oos_slice)

    # 5. Bear regime + April shield + causal liquidity state machine + portfolio construction
    sc_ensemble = scores["probit_ensemble"]
    sc_smooth = rolling_mean(sc_ensemble, cfg.score_smooth_days, min_p=1) if cfg.score_smooth_days > 1 else sc_ensemble

    in_bear = compute_bear_regime_for_config(
        close_p,
        ret,
        traded,
        univ.base_liquid,
        univ.mv_rank,
        univ.limit_down,
        cfg,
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
    active_eq = (
        (~effective_bear)
        & ((~is_april) | (cfg.april_scale > 0.0))
        & ((~frozen_liq) | (cfg.liquidity_frozen_scale > 0.0))
    )

    regime_budget = np.ones(len(all_dates), dtype=np.float64)
    regime_budget = np.where(frozen_liq, float(cfg.liquidity_frozen_scale), regime_budget)
    regime_budget = np.where(is_april, float(cfg.april_scale), regime_budget)
    regime_budget = np.where(effective_bear, 0.0, regime_budget)

    # 6. Realistic A-share equity simulation + pure-domestic macro ETF shield overlay
    bench_1000 = panel_data["bench_000852_SH"][eval_mask] if "bench_000852_SH" in panel_data else None
    bench_2000 = panel_data["bench_932000_CSI"][eval_mask] if "bench_932000_CSI" in panel_data else None
    use_aligned_etf = bool(getattr(cfg, "use_aligned_etf_timeline", True))
    if use_aligned_etf:
        sh_ret_all, sh_on_all, sh_intra_all, sh_weights_all, _ = build_macro_shield_aligned(all_dates, cfg)
        sh_on_eval: np.ndarray | None = sh_on_all[eval_mask]
        sh_intra_eval: np.ndarray | None = sh_intra_all[eval_mask]
    else:
        sh_ret_all, sh_weights_all, _ = build_macro_shield(all_dates, cfg)
        sh_on_eval = None
        sh_intra_eval = None
    sh_ret_eval = sh_ret_all[eval_mask]

    target_k_eval: np.ndarray | None = None
    if cfg.portfolio_allocator == "adaptive_equal_weight":
        amount_all = np.where(
            traded & np.isfinite(panel_data["amount"]),
            panel_data["amount"].astype(np.float64),
            np.nan,
        )
        adv_20d = rolling_mean(amount_all, 20, min_p=5)
        exec_adv_all = ts_shift(adv_20d, 1)
        if exec_adv_all.shape[0] > 0:
            exec_adv_all[0] = adv_20d[0]
        amount_eval = panel_data["amount"][eval_mask].astype(np.float64)
        exec_adv_eval = exec_adv_all[eval_mask] if bool(getattr(cfg, "use_lagged_exec_adv", True)) else None
        raw_px_eval = (
            univ.raw_price_est[eval_mask]
            if (bool(getattr(cfg, "use_raw_price_proxy", True)) and univ.raw_price_est is not None)
            else None
        )
        del panel_data
        gc.collect()

        sim_out = simulate_adaptive_equal_weight_backtest(
            open_eval=open_p[eval_mask],
            close_eval=close_p[eval_mask],
            traded_eval=traded[eval_mask],
            amount_eval=amount_eval,
            vol20_eval=univ.vol_20[eval_mask],
            limit_up_open_eval=univ.limit_up_open[eval_mask],
            limit_down_open_eval=univ.limit_down_open[eval_mask],
            score_eval=sc_smooth[eval_mask],
            entry_eval=univ.tradable_universe[eval_mask],
            adv20_eval=adv_20d[eval_mask],
            regime_scale_eval=regime_budget[eval_mask],
            sh_ret_eval=sh_ret_eval,
            sw_l1=sw_l1,
            is_star=is_star,
            initial_capital=cfg.initial_capital,
            min_k=cfg.adaptive_min_k,
            max_k=cfg.adaptive_max_k,
            adv_cap_pct=cfg.adaptive_adv_cap_pct,
            stock_adv_gate_pct=cfg.adaptive_stock_adv_gate_pct,
            hold_adv_relax=cfg.adaptive_hold_adv_relax,
            sell_buffer_mult=cfg.adaptive_sell_buffer_mult,
            min_hold_days=cfg.min_hold_days,
            max_ind_weight=cfg.max_ind_weight,
            ema_span=cfg.adaptive_ema_span,
            max_daily_k_step=cfg.adaptive_max_daily_k_step,
            rebalance_buffer_mult=cfg.adaptive_rebalance_buffer_mult,
            enforce_star_200_lot=cfg.enforce_star_200_lot,
            max_adv_pct=cfg.max_adv_pct,
            commission_bps=cfg.commission_bps,
            slippage_bps=cfg.slippage_bps,
            stamp_duty_bps=cfg.stamp_duty_bps,
            shield_cost_bps=cfg.effective_shield_cost_bps,
            impact_coeff=float(getattr(cfg, "impact_coeff", 0.0)),
            open_window_adv_frac=float(getattr(cfg, "open_window_adv_frac", 0.15)),
            exec_adv_eval=exec_adv_eval,
            raw_price_eval=raw_px_eval,
            sh_on_eval=sh_on_eval,
            sh_intra_eval=sh_intra_eval,
            sync_held_age_to_executed=True,
            trading_days_per_year=cfg.trading_days_per_year,
        )
        w_eval = sim_out["equity_weights"]
        eq_ret = sim_out["eq_ret"]
        eq_lev = sim_out["eq_lev"]
        tot_ret = sim_out["tot_ret"]
        ann_to = float(sim_out["ann_to"])
        orders_wk = float(sim_out["orders_per_week"])
        target_k_eval = sim_out["target_k"]
    else:
        if cfg.portfolio_allocator == "cov_l1_convex":
            hold_mask = univ.base_liquid & (univ.mv_rank <= cfg.hold_mv_pct)
            if cfg.exclude_yjyg_landmine:
                hold_mask = hold_mask & (~univ.yjyg_landmine)
            w_final = build_covariance_l1_weights(
                sc_smooth,
                ret,
                traded,
                univ.tradable_universe,
                hold_mask,
                sw_l1,
                risk_budget=regime_budget,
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
            w_topk = build_buffered_topk_weights(
                sc_smooth,
                univ.tradable_universe,
                sw_l1,
                top_k=cfg.top_k,
                sell_buffer_k=cfg.sell_buffer_k,
                max_ind_weight=cfg.max_ind_weight,
                min_hold_days=cfg.min_hold_days,
                check_every=cfg.check_every,
            )
            w_final = apply_regime_state_machine(
                w_topk,
                in_bear,
                april_mask=is_april,
                april_scale=cfg.april_scale,
                bear_fast_exit=bear_fast_exit,
                frozen_liquidity=frozen_liq,
                frozen_scale=cfg.liquidity_frozen_scale,
            )

        w_eval = w_final[eval_mask]
        panel_eval = cache_to_market_panel(
            panel_data,
            idx_slice=eval_mask,
            causal_limits=(univ.limit_up, univ.limit_down, univ.limit_up_open, univ.limit_down_open),
        )
        del panel_data
        gc.collect()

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
            slippage_bps=cfg.slippage_bps,
            stamp_duty_bps=cfg.stamp_duty_bps,
            trading_days_per_year=cfg.trading_days_per_year,
        )
        eq_res = simulate_exposures(
            panel_eval, w_eval, sim_cfg, name=f"smallcap_ml_{cfg.portfolio_allocator}"
        )
        eq_ret = eq_res.portfolio["capital_return"].to_numpy(dtype=np.float64)
        eq_lev = eq_res.portfolio["leverage"].to_numpy(dtype=np.float64)
        eq_open_lev = eq_res.portfolio["open_leverage"].to_numpy(dtype=np.float64)
        ann_to = float(eq_res.portfolio["turnover"].mean() * float(cfg.trading_days_per_year))
        orders_wk = count_weekly_orders(w_eval, active_eq[eval_mask])

        if use_aligned_etf and sh_on_eval is not None and sh_intra_eval is not None:
            tot_ret = overlay_idle_cash_with_etf_aligned(
                eq_ret,
                eq_open_lev,
                sh_on_eval,
                sh_intra_eval,
                cfg.effective_shield_cost_bps,
            )
        else:
            tot_ret = overlay_idle_cash_with_etf(
                eq_ret,
                eq_open_lev,
                sh_ret_eval,
                cfg.effective_shield_cost_bps,
                aligned_at_open=True,
            )

    daily = pd.DataFrame(
        {
            "equity_return": eq_ret,
            "equity_leverage": eq_lev,
            "shield_return": sh_ret_eval,
            "total_return": tot_ret,
            "equity_nav": np.cumprod(1.0 + eq_ret),
            "total_nav": np.cumprod(1.0 + tot_ret),
            "in_bear": in_bear[eval_mask],
            "bear_fast_exit": bear_fast_exit[eval_mask],
            "effective_bear": effective_bear[eval_mask],
            "frozen_liquidity": frozen_liq[eval_mask],
            "is_april": is_april[eval_mask],
            "active_equity": active_eq[eval_mask],
        },
        index=eval_dates,
    )
    if target_k_eval is not None:
        daily["target_k"] = target_k_eval
    if bench_1000 is not None and len(bench_1000) > 0 and np.isfinite(bench_1000[0]) and bench_1000[0] > 0:
        daily["bench_csi1000_nav"] = bench_1000 / bench_1000[0]
    if bench_2000 is not None and len(bench_2000) > 0 and np.isfinite(bench_2000[0]) and bench_2000[0] > 0:
        daily["bench_csi2000_nav"] = bench_2000 / bench_2000[0]

    tot_ser = daily["total_return"]
    metrics_full = compute_perf_summary(tot_ser, cfg.trading_days_per_year)
    metrics_is = compute_perf_summary(tot_ser.iloc[is_slice], cfg.trading_days_per_year) if np.any(is_slice) else {}
    metrics_oos = compute_perf_summary(tot_ser.iloc[oos_slice], cfg.trading_days_per_year) if np.any(oos_slice) else {}
    metrics_eq = compute_perf_summary(daily["equity_return"], cfg.trading_days_per_year)
    yr_ret = compute_yearly_returns(tot_ser)

    sh_weights_eval = sh_weights_all.loc[eval_dates].copy()

    result = SmallCapMLResult(
        config=cfg,
        dates=eval_dates,
        symbols=symbols,
        daily=daily,
        equity_weights=w_eval,
        shield_weights=sh_weights_eval,
        metrics_full=metrics_full,
        metrics_is=metrics_is,
        metrics_oos=metrics_oos,
        metrics_equity_only=metrics_eq,
        yearly_returns=yr_ret,
        annual_turnover=ann_to,
        orders_per_week=orders_wk,
        model_ic_summary=model_ic_df,
    )

    if save_dir is not None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        daily.to_csv(out_dir / "smallcap_ml_daily_nav.csv")
        yr_ret.to_frame().to_csv(out_dir / "smallcap_ml_yearly_returns.csv")
        sh_weights_eval.to_csv(out_dir / "smallcap_ml_shield_weights.csv")
        model_ic_df.to_csv(out_dir / "smallcap_ml_model_ic.csv", index=False)
        export_latest_rebalance_signals(result, out_dir / "latest_target_weights.csv")

    if verbose:
        print(f"Small-cap ML backtest completed in {time.time() - t0:.1f}s.", flush=True)

    return result


def export_latest_rebalance_signals(
    result: SmallCapMLResult,
    output_path: Path | str | None = None,
    *,
    min_weight: float = 1e-4,
) -> pd.DataFrame:
    """Export latest trading day combined equity + macro ETF target weights for execution or paper trading."""
    if len(result.dates) == 0:
        df = pd.DataFrame(columns=["signal_date", "symbol", "asset_type", "target_weight"])
        if output_path is not None:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(output_path, index=False)
        return df

    last_date = result.dates[-1].strftime("%Y-%m-%d")
    eq_w = np.asarray(result.equity_weights[-1], dtype=np.float64)
    eq_w = np.where(np.isfinite(eq_w) & (eq_w > min_weight), eq_w, 0.0)
    eq_sum = float(np.sum(eq_w))
    idle_cash = max(0.0, 1.0 - eq_sum)

    rows: list[dict[str, object]] = []
    for idx in np.flatnonzero(eq_w > min_weight):
        rows.append(
            {
                "signal_date": last_date,
                "symbol": result.symbols[int(idx)],
                "asset_type": "equity",
                "target_weight": round(float(eq_w[int(idx)]), 6),
            }
        )

    if idle_cash > min_weight and not result.shield_weights.empty:
        sh_row = result.shield_weights.iloc[-1]
        for sym, w_val in sh_row.items():
            eff_w = idle_cash * float(w_val)
            if np.isfinite(eff_w) and eff_w > min_weight:
                rows.append(
                    {
                        "signal_date": last_date,
                        "symbol": str(sym),
                        "asset_type": "macro_etf",
                        "target_weight": round(eff_w, 6),
                    }
                )

    df = pd.DataFrame(rows, columns=["signal_date", "symbol", "asset_type", "target_weight"])
    if not df.empty:
        df = df.sort_values(["asset_type", "target_weight"], ascending=[True, False]).reset_index(drop=True)
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_p, index=False)
    return df


def canonical_to_goldminer_symbol(symbol: str) -> str:
    """Convert canonical symbol (`600519.SH`, `000001.SZ`) to GoldMiner format (`SHSE.600519`)."""
    s = str(symbol).strip().upper()
    if s.startswith(("SHSE.", "SZSE.")):
        return s
    if "." not in s:
        return ""
    code, mkt = s.split(".", 1)
    prefix = {"SH": "SHSE", "SZ": "SZSE"}.get(mkt)
    return f"{prefix}.{code}" if prefix else ""


def export_daily_target_weights(
    dates: pd.DatetimeIndex,
    symbols: list[str],
    equity_weights: np.ndarray,
    shield_weights: pd.DataFrame | None = None,
    output_path: Path | str | None = None,
    *,
    min_weight: float = 1e-4,
) -> pd.DataFrame:
    """Export causal daily combined target weights (`signal_date` -> next trading day `execute_date`).

    Each row maps a post-close signal on `dates[t]` to execution at open of `dates[t + 1]`
    (`signal_date < execute_date`), preventing lookahead bias in third-party event-driven engines
    such as GoldMiner 3 (`gm.api`). Days with zero equity and zero shield exposure emit an explicit
    `CASH` marker row so replay engines liquidate existing holdings cleanly.
    """
    columns = ["signal_date", "execute_date", "symbol", "gm_symbol", "asset_type", "target_weight"]
    n_t = len(dates)
    if n_t < 2:
        df_empty = pd.DataFrame(columns=columns)
        if output_path is not None:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            df_empty.to_csv(out_p, index=False)
        return df_empty

    w_eq_all = np.asarray(equity_weights, dtype=np.float64)
    if w_eq_all.shape[0] != n_t or w_eq_all.shape[1] != len(symbols):
        raise ValueError(
            f"equity_weights shape {w_eq_all.shape} does not match ({n_t}, {len(symbols)})."
        )

    sh_aligned: np.ndarray | None = None
    sh_syms: list[str] = []
    sh_gm_syms: list[str] = []
    if shield_weights is not None and not shield_weights.empty:
        sh_df = shield_weights.reindex(dates).fillna(0.0)
        sh_syms = [str(c) for c in sh_df.columns]
        sh_gm_syms = [canonical_to_goldminer_symbol(c) for c in sh_syms]
        sh_aligned = sh_df.to_numpy(dtype=np.float64)

    eq_gm_syms = [canonical_to_goldminer_symbol(s) for s in symbols]
    date_strs = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in dates]

    rows: list[tuple[str, str, str, str, str, float]] = []
    for t in range(n_t - 1):
        sig_d = date_strs[t]
        exec_d = date_strs[t + 1]
        eq_row = w_eq_all[t]
        valid_eq = np.isfinite(eq_row) & (eq_row > min_weight)
        eq_sum = float(np.sum(eq_row[valid_eq])) if np.any(valid_eq) else 0.0
        idle_cash = max(0.0, 1.0 - eq_sum)

        day_rows_start = len(rows)
        for idx in np.flatnonzero(valid_eq):
            gm_sym = eq_gm_syms[int(idx)]
            if not gm_sym:
                continue
            rows.append((sig_d, exec_d, symbols[int(idx)], gm_sym, "equity", round(float(eq_row[int(idx)]), 6)))

        if idle_cash > min_weight and sh_aligned is not None:
            sh_row = sh_aligned[t]
            for j, w_val in enumerate(sh_row):
                eff_w = idle_cash * float(w_val)
                if np.isfinite(eff_w) and eff_w > min_weight and sh_gm_syms[j]:
                    rows.append((sig_d, exec_d, sh_syms[j], sh_gm_syms[j], "macro_etf", round(eff_w, 6)))

        if len(rows) == day_rows_start:
            rows.append((sig_d, exec_d, "CASH", "", "cash", 0.0))

    df = pd.DataFrame(rows, columns=columns)
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_p, index=False)
    return df
