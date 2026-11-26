"""CLI entrypoint to backtest the pure-domestic A-share All-Weather strategy and export latest holdings."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from myquant.a_share_data import (
    CORE_DOMESTIC_ETFS,
    DEFAULT_ETF_DIR,
    DEFAULT_INDEX_DIR,
    DEFAULT_VALUATION_DIR,
    get_etf_dfs,
)
from myquant.alphas.a_share_allweather import (
    AllWeatherConfig,
    build_a_share_investable_mask,
    build_allweather_asset_weights,
    build_hysteresis_equity_weights,
    compute_deep_bear_scalar,
    compute_five_pillar_signals,
    extract_latest_portfolio_plan,
    run_equity_sleeve_backtest,
    simulate_allweather_portfolio,
    synthesize_composite_score,
)
from myquant.panel import MarketPanel
from myquant.universe import load_a_share_catalog
from myquant.utils import DEFAULT_DATA_DIR, PROJECT_ROOT

PROCESSED_PANEL_PATH = PROJECT_ROOT / "data" / "processed" / "a_share_allweather_panel.npz"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
WARMUP_START = "2017-01-01"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run pure-domestic A-share All-Weather backtest and export latest rebalance orders"
    )
    parser.add_argument(
        "--tier",
        choices=["T1", "T2", "T3"],
        default="T2",
        help="Risk tier preset: T1 conservative pure RP, T2 balanced default, T3 growth-balanced",
    )
    parser.add_argument(
        "--equity-mode",
        choices=["equal", "rolling_mvo"],
        default=None,
        help="Override equity pillar weighting mode (defaults to equal for T1/T2, rolling_mvo for T3)",
    )
    parser.add_argument("--capital", type=float, default=1_000_000.0, help="Portfolio capital in RMB")
    parser.add_argument("--start", default="2018-01-02", help="Backtest evaluation start date")
    parser.add_argument("--rebuild-panel", action="store_true", help="Rebuild processed A-share panel cache")
    parser.add_argument("--refresh-etfs", action="store_true", help="Re-fetch domestic ETF NAV data via AkShare")
    parser.add_argument("--no-save", action="store_true", help="Skip exporting CSV reports to outputs/")
    return parser.parse_args()


def build_or_load_processed_panel(*, rebuild: bool = False) -> dict[str, np.ndarray]:
    """Load or build an aligned binary A-share panel cache in data/processed/ for fast reruns."""
    if not rebuild and PROCESSED_PANEL_PATH.exists():
        data = np.load(PROCESSED_PANEL_PATH, allow_pickle=False)
        return {k: data[k] for k in data.files}

    t0 = time.perf_counter()
    ohlcv_dir = DEFAULT_DATA_DIR / "akshare" / "1d"
    val_dir = Path(DEFAULT_VALUATION_DIR)
    catalog = load_a_share_catalog()

    valid_rows = []
    ticker_dfs: dict[str, pd.DataFrame] = {}
    for _, row in catalog.iterrows():
        sym = str(row["symbol"])
        op = ohlcv_dir / f"{sym}.parquet"
        vp = val_dir / f"{sym}.parquet"
        if not (op.exists() and vp.exists()):
            continue
        df = pd.read_parquet(op)
        if df.empty:
            continue
        ticker_dfs[sym] = df
        valid_rows.append(row)

    meta_df = pd.DataFrame(valid_rows).reset_index(drop=True)
    st_symbols = set(meta_df.loc[meta_df["is_st"].astype(bool), "symbol"].tolist())
    panel = MarketPanel.from_ticker_dfs(
        ticker_dfs,
        start=WARMUP_START,
        vol_window=30,
        require_positive_volume=True,
        detect_price_limits=True,
        st_symbols=st_symbols,
    )
    del ticker_dfs

    val_fields = ["circ_mv", "pe_ttm", "pb", "pcf"]
    val_arrays = {
        k: np.full((panel.n_dates, panel.n_symbols), np.nan, dtype=np.float32)
        for k in val_fields
    }
    date_index = panel.dates
    for j, sym in enumerate(panel.symbols):
        vdf = pd.read_parquet(val_dir / f"{sym}.parquet")
        if vdf.empty:
            continue
        vdf = vdf.copy()
        vdf.index = vdf.index.normalize()
        vdf = vdf[~vdf.index.duplicated(keep="last")].sort_index()
        pos = date_index.get_indexer(vdf.index)
        good = pos >= 0
        if not np.any(good):
            continue
        p_good = pos[good]
        for k in val_fields:
            if k in vdf.columns:
                val_arrays[k][p_good, j] = vdf[k].to_numpy(dtype=np.float32)[good]

    meta_indexed = meta_df.set_index("symbol").loc[panel.symbols]
    date_index_ns = date_index.as_unit("ns")
    list_dates = pd.DatetimeIndex(pd.to_datetime(meta_indexed["list_date"], errors="coerce", utc=True)).as_unit("ns")
    days_since_ipo = np.where(
        (~pd.isna(list_dates))[None, :],
        (date_index_ns.asi8[:, None] - list_dates.asi8[None, :]) / (86400.0 * 1e9),
        np.nan,
    ).astype(np.float32)

    save_dict: dict[str, np.ndarray] = {
        "dates_ns": date_index_ns.asi8,
        "symbols": np.asarray(panel.symbols, dtype="<U16"),
        "names": np.asarray(meta_indexed["name"].fillna("").astype(str).tolist(), dtype="<U32"),
        "sw_l1": np.asarray(meta_indexed["sw_l1_name"].fillna("").astype(str).tolist(), dtype="<U16"),
        "board": np.asarray(meta_indexed["board"].fillna("").astype(str).tolist(), dtype="<U16"),
        "is_st": meta_indexed["is_st"].astype(bool).to_numpy(),
        "days_since_ipo": days_since_ipo,
        "open": panel.open.astype(np.float32),
        "high": panel.high.astype(np.float32),
        "low": panel.low.astype(np.float32),
        "close": panel.close.astype(np.float32),
        "volume": panel.volume.astype(np.float32),
        "amount": panel.amount.astype(np.float32),
        "returns": panel.returns.astype(np.float32),
        "volatility": panel.volatility.astype(np.float32),
        "traded": panel.traded,
        "eligible": panel.eligible,
        "limit_up": panel.limit_up,
        "limit_down": panel.limit_down,
        "limit_up_open": panel.limit_up_open,
        "limit_down_open": panel.limit_down_open,
        "turnover_rate": panel.turnover_rate.astype(np.float32),
    }
    for k, arr in val_arrays.items():
        save_dict[f"val_{k}"] = arr

    PROCESSED_PANEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = PROCESSED_PANEL_PATH.with_name(PROCESSED_PANEL_PATH.stem + ".tmp.npz")
    np.savez(tmp_path, **save_dict)
    os.replace(tmp_path, PROCESSED_PANEL_PATH)
    print(
        f"Built processed A-share panel ({panel.n_dates} days x {panel.n_symbols} symbols) "
        f"in {time.perf_counter() - t0:.1f}s.",
        flush=True,
    )
    return save_dict


def _slice_panel(d: dict[str, np.ndarray], idx: np.ndarray) -> MarketPanel:
    dates = pd.DatetimeIndex(pd.to_datetime(d["dates_ns"][idx], unit="ns", utc=True), name="datetime")
    return MarketPanel(
        dates=dates,
        symbols=[str(s) for s in d["symbols"]],
        open=np.ascontiguousarray(d["open"][idx], dtype=np.float64),
        high=np.ascontiguousarray(d["high"][idx], dtype=np.float64),
        low=np.ascontiguousarray(d["low"][idx], dtype=np.float64),
        close=np.ascontiguousarray(d["close"][idx], dtype=np.float64),
        volume=np.ascontiguousarray(d["volume"][idx], dtype=np.float64),
        amount=np.ascontiguousarray(d["amount"][idx], dtype=np.float64),
        returns=np.ascontiguousarray(d["returns"][idx], dtype=np.float64),
        volatility=np.ascontiguousarray(d["volatility"][idx], dtype=np.float64),
        traded=np.ascontiguousarray(d["traded"][idx], dtype=bool),
        eligible=np.ascontiguousarray(d["eligible"][idx], dtype=bool),
        limit_up=np.ascontiguousarray(d["limit_up"][idx], dtype=bool),
        limit_down=np.ascontiguousarray(d["limit_down"][idx], dtype=bool),
        limit_up_open=np.ascontiguousarray(d["limit_up_open"][idx], dtype=bool),
        limit_down_open=np.ascontiguousarray(d["limit_down_open"][idx], dtype=bool),
        turnover_rate=np.ascontiguousarray(d["turnover_rate"][idx], dtype=np.float64),
    )


def _summarize_period(r: pd.Series) -> dict[str, float]:
    arr = r.to_numpy(dtype=np.float64)
    eq = np.cumprod(1.0 + arr)
    n = len(arr)
    cagr = float(eq[-1] ** (242.0 / n) - 1.0) if n > 1 else 0.0
    vol = float(np.std(arr, ddof=1) * np.sqrt(242.0)) if n > 1 else 0.0
    sharpe = float(np.mean(arr) / np.std(arr, ddof=1) * np.sqrt(242.0)) if vol > 0.0 else 0.0
    mdd = float(np.min(eq / np.maximum.accumulate(eq) - 1.0))
    calmar = cagr / abs(mdd) if mdd < 0.0 else 0.0
    return {
        "total": round(float(eq[-1] - 1.0), 4),
        "cagr": round(cagr, 4),
        "vol": round(vol, 4),
        "sharpe": round(sharpe, 3),
        "mdd": round(mdd, 4),
        "calmar": round(calmar, 3),
    }


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()

    base_cfg = AllWeatherConfig.preset(args.tier, equity_mode=args.equity_mode)
    cfg = AllWeatherConfig(**{**base_cfg.__dict__, "initial_capital": args.capital})
    print(
        f"Running A-Share Pure-Domestic All-Weather [tier={cfg.tier}, equity_mode={cfg.equity_mode}, "
        f"capital={cfg.initial_capital:,.0f} RMB]...",
        flush=True,
    )

    d = build_or_load_processed_panel(rebuild=args.rebuild_panel)
    dates_all = pd.DatetimeIndex(pd.to_datetime(d["dates_ns"], unit="ns", utc=True))
    univ_all = build_a_share_investable_mask(
        d["eligible"],
        d["traded"],
        d["amount"].astype(np.float64),
        d["val_circ_mv"].astype(np.float64),
        d["days_since_ipo"].astype(np.float64),
        d["is_st"],
        d["board"],
        cfg,
    )

    pillars_all = compute_five_pillar_signals(
        open_px=d["open"].astype(np.float64),
        close_px=d["close"].astype(np.float64),
        returns=d["returns"].astype(np.float64),
        amount=d["amount"].astype(np.float64),
        turnover_rate=d["turnover_rate"].astype(np.float64),
        traded=d["traded"].astype(bool),
        circ_mv=d["val_circ_mv"].astype(np.float64),
        pe_ttm=d["val_pe_ttm"].astype(np.float64),
        pb=d["val_pb"].astype(np.float64),
        pcf=d["val_pcf"].astype(np.float64),
        sw_l1=d["sw_l1"],
        univ_mask=univ_all,
    )
    score_all, _ = synthesize_composite_score(
        pillars_all,
        d["open"].astype(np.float64),
        d["sw_l1"],
        d["val_circ_mv"].astype(np.float64),
        univ_all,
        cfg,
    )
    db_scalar_all = compute_deep_bear_scalar(d["returns"].astype(np.float64), univ_all, bear_mult=0.50)

    eval_idx = np.where(dates_all >= pd.Timestamp(args.start, tz="UTC"))[0]
    panel_eval = _slice_panel(d, eval_idx)
    score_eval = score_all[eval_idx]
    univ_eval = univ_all[eval_idx]
    db_scalar_eval = pd.Series(db_scalar_all[eval_idx], index=panel_eval.dates)

    eq_target_w = build_hysteresis_equity_weights(score_eval, univ_eval, panel_eval.dates, d["sw_l1"], cfg)
    eq_res = run_equity_sleeve_backtest(panel_eval, eq_target_w, cfg)

    # Load domestic ETFs (10Y Treasury + Spot Gold) from data/raw/etfs/akshare/.
    etf_dfs = get_etf_dfs(
        CORE_DOMESTIC_ETFS,
        start=WARMUP_START,
        data_dir=DEFAULT_ETF_DIR,
        force_refresh=args.refresh_etfs,
    )
    asset_cols = {"A_Equity": eq_res.portfolio["capital_return"]}
    etf_latest_prices: dict[str, float] = {}
    for sym in (cfg.bond_symbol, cfg.gold_symbol):
        edf = etf_dfs.get(sym)
        if edf is None or edf.empty:
            raise FileNotFoundError(f"Missing ETF data for {sym}; run with --refresh-etfs")
        edf = edf.copy()
        edf.index = edf.index.normalize()
        nav_aligned = edf["tr_nav"].reindex(panel_eval.dates).ffill().bfill()
        asset_cols[sym] = nav_aligned.pct_change().fillna(0.0)
        px_col = "mkt_close" if "mkt_close" in edf.columns and edf["mkt_close"].notna().any() else "unit_nav"
        etf_latest_prices[sym] = float(edf[px_col].dropna().iloc[-1])

    asset_returns = pd.DataFrame(asset_cols, index=panel_eval.dates).fillna(0.0)
    target_asset_w, rebal_freq = build_allweather_asset_weights(asset_returns, db_scalar_eval, cfg)
    perf_df, realized_w = simulate_allweather_portfolio(asset_returns, target_asset_w, rebal_freq=rebal_freq, cfg=cfg)

    # Load CSI 500 benchmark if cached for side-by-side comparison.
    csi500_path = Path(DEFAULT_INDEX_DIR) / "akshare_index" / "1d" / "000905.SH.parquet"
    csi500_ret = None
    if csi500_path.exists():
        b5 = pd.read_parquet(csi500_path)
        b5.index = b5.index.normalize()
        csi500_ret = b5["close"].reindex(panel_eval.dates).ffill().pct_change().fillna(0.0)

    print(f"\n=== Performance Summary ({panel_eval.dates[0].date()}..{panel_eval.dates[-1].date()}) ===")
    for label, s_dt, e_dt in [
        ("IS  (2018-2022)", "2018-01-01", "2022-12-31"),
        ("OOS (2023-Now)", "2023-01-01", None),
        ("FULL PERIOD   ", "2018-01-01", None),
    ]:
        mask = perf_df.index >= pd.Timestamp(s_dt, tz="UTC")
        if e_dt is not None:
            mask &= perf_df.index <= pd.Timestamp(e_dt, tz="UTC")
        if mask.sum() < 2:
            continue
        st = _summarize_period(perf_df.loc[mask, "capital_return"])
        print(
            f"  {label}: Total={st['total']:+.2%}, CAGR={st['cagr']:+.2%}, Vol={st['vol']:.2%}, "
            f"Sharpe={st['sharpe']:.3f}, MDD={st['mdd']:.2%}, Calmar={st['calmar']:.3f}"
        )

    print("\n=== Calendar Year Returns ===")
    for yr in sorted(perf_df.index.year.unique()):
        r_p = float(np.prod(1.0 + perf_df.loc[perf_df.index.year == yr, "capital_return"]) - 1.0)
        r_eq = float(np.prod(1.0 + asset_returns.loc[asset_returns.index.year == yr, "A_Equity"]) - 1.0)
        b_str = ""
        if csi500_ret is not None:
            r_b = float(np.prod(1.0 + csi500_ret.loc[csi500_ret.index.year == yr]) - 1.0)
            b_str = f" | CSI500={r_b:+.2%}"
        print(f"  {yr}: AllWeather={r_p:+.2%} | A_Equity_Sleeve={r_eq:+.2%}{b_str}")

    asset_plan, stock_plan = extract_latest_portfolio_plan(
        signal_date=panel_eval.dates[-1],
        symbols=panel_eval.symbols,
        names=[str(x) for x in d["names"]],
        sw_l1=d["sw_l1"],
        latest_scores=score_eval[-1],
        latest_equity_weights=eq_target_w[-1],
        latest_close=panel_eval.close[-1],
        latest_asset_weights=target_asset_w.iloc[-1],
        etf_latest_prices=etf_latest_prices,
        total_capital=cfg.initial_capital,
    )

    print(f"\n=== Latest Target Macro Allocation (Signal Date: {panel_eval.dates[-1].date()}) ===")
    print(asset_plan.to_string(index=False))
    print(f"\n=== Latest Target A-Share Holdings Preview (Top 15 of {len(stock_plan)}) ===")
    print(stock_plan.head(15).to_string(index=False))

    if not args.no_save:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        alloc_path = OUTPUTS_DIR / "allweather_target_allocation.csv"
        stock_path = OUTPUTS_DIR / "allweather_target_stocks.csv"
        nav_path = OUTPUTS_DIR / "allweather_nav_history.csv"

        asset_plan.to_csv(alloc_path, index=False, encoding="utf-8-sig")
        stock_plan.to_csv(stock_path, index=False, encoding="utf-8-sig")
        nav_export = pd.DataFrame(
            {
                "allweather_nav": perf_df["nav"],
                "allweather_ret": perf_df["capital_return"],
                "equity_sleeve_nav": (1.0 + asset_returns["A_Equity"]).cumprod(),
                "w_equity": realized_w["A_Equity"],
                "w_bond10y": realized_w[cfg.bond_symbol],
                "w_gold": realized_w[cfg.gold_symbol],
            },
            index=panel_eval.dates,
        )
        if csi500_ret is not None:
            nav_export["csi500_nav"] = (1.0 + csi500_ret).cumprod()
        nav_export.to_csv(nav_path, encoding="utf-8-sig")
        print(f"\nExported CSV reports to {OUTPUTS_DIR} in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
