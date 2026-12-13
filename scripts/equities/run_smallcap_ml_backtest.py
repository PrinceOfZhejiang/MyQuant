"""CLI backtest runner for the China A-share small-cap ML equity strategy."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from myquant.equities import (
    DEFAULT_EQUITY_OUTPUT_DIR,
    SmallCapMLConfig,
    run_smallcap_ml_backtest,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run causal China A-share small-cap ML equity backtest with domestic macro ETF shield."
    )
    parser.add_argument(
        "--features",
        choices=("extended", "core"),
        default="extended",
        help="Feature set: extended (85 real-world features) or core (64 baseline features).",
    )
    parser.add_argument(
        "--liquidity-mode",
        choices=("margin_open", "margin_lag1", "market_amount", "off"),
        default="margin_open",
        help="Causal A-share liquidity regime mode (default: margin_open).",
    )
    parser.add_argument(
        "--shield",
        choices=("domestic_plus_energy", "domestic_core", "bond_gold_trend"),
        default="domestic_plus_energy",
        help="Macro ETF defensive shield pool (default: domestic_plus_energy).",
    )
    parser.add_argument(
        "--shield-weighting",
        choices=("inv_vol", "ew"),
        default="inv_vol",
        help="Macro ETF shield allocation weighting (default: inv_vol).",
    )
    parser.add_argument(
        "--exec",
        dest="shield_exec",
        choices=("market_open", "tr_nav"),
        default="market_open",
        help="ETF shield execution mode: real secondary-market open or total-return NAV (default: market_open).",
    )
    parser.add_argument(
        "--arch",
        choices=("right_tail_extratrees", "legacy_lowvol_three_tree"),
        default="right_tail_extratrees",
        help="Model architecture (default: right_tail_extratrees 4-seed champion).",
    )
    parser.add_argument(
        "--allocator",
        choices=("adaptive_equal_weight", "cov_l1_convex", "buffered_topk"),
        default="adaptive_equal_weight",
        help=(
            "Portfolio allocator (default: adaptive_equal_weight lifecycle liquidity-adaptive "
            "pure equal-weight)."
        ),
    )
    parser.add_argument("--start", default="2018-01-01", help="Evaluation start date YYYY-MM-DD.")
    parser.add_argument("--end", default=None, help="Optional evaluation end date YYYY-MM-DD.")
    parser.add_argument("--capital", type=float, default=1_000_000.0, help="Initial capital in RMB.")
    parser.add_argument("--min-amt", type=float, default=20_000_000.0, help="Min 20d avg turnover in RMB.")
    parser.add_argument("--min-close", type=float, default=2.5, help="Min stock close price in RMB.")
    parser.add_argument("--slippage-bps", type=float, default=8.0, help="One-way equity slippage in bps.")
    parser.add_argument("--n-seeds", type=int, default=4, help="Random seeds per walk-forward refit (default: 4).")
    parser.add_argument("--num-threads", type=int, default=4, help="LightGBM worker threads.")
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=DEFAULT_EQUITY_OUTPUT_DIR,
        help="Output directory for daily NAV, latest signals, and summary CSVs.",
    )
    parser.add_argument("--no-save", action="store_true", help="Do not write output CSV files.")
    return parser.parse_args(argv)


def _fmt_metrics(label: str, stats: dict[str, float]) -> dict[str, float | str]:
    return {"Window": label, **stats}


def main() -> None:
    args = parse_args()
    base_kwargs = dict(
        eval_start=args.start,
        eval_end=args.end,
        min_amt_20d=args.min_amt,
        min_close=args.min_close,
        feature_set=args.features,
        liquidity_regime_mode=args.liquidity_mode,
        n_seeds=args.n_seeds,
        num_threads=args.num_threads,
        shield_pool=args.shield,
        shield_weighting=args.shield_weighting,
        shield_exec=args.shield_exec,
        initial_capital=args.capital,
        slippage_bps=args.slippage_bps,
    )
    cfg = (
        SmallCapMLConfig.legacy_lowvol_baseline(**base_kwargs)
        if args.arch == "legacy_lowvol_three_tree"
        else SmallCapMLConfig(portfolio_allocator=args.allocator, **base_kwargs)
    )
    save_dir = None if args.no_save else args.save_dir
    res = run_smallcap_ml_backtest(cfg, save_dir=save_dir, verbose=True)

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 180)

    print("\n" + "=" * 110)
    print(
        f"SMALL-CAP ML ({cfg.feature_set} | {cfg.liquidity_regime_mode} | "
        f"{cfg.shield_pool}/{cfg.shield_weighting} [{cfg.shield_exec}]) - MODEL O10 RANKIC"
    )
    print("=" * 110)
    print(res.model_ic_summary.to_string(index=False))

    perf_rows = [_fmt_metrics("Full Period (Shielded)", res.metrics_full)]
    if res.metrics_is:
        perf_rows.append(_fmt_metrics(f"In-Sample (<= {cfg.is_end})", res.metrics_is))
    if res.metrics_oos:
        perf_rows.append(_fmt_metrics(f"Blind OOS (> {cfg.is_end})", res.metrics_oos))
    perf_rows.append(_fmt_metrics("Equity Leg Only (No Shield)", res.metrics_equity_only))

    print("\n" + "=" * 110)
    print("PORTFOLIO PERFORMANCE SUMMARY")
    print("=" * 110)
    print(pd.DataFrame(perf_rows).to_string(index=False))
    target_k_note = ""
    if "target_k" in res.daily.columns and bool(res.daily["active_equity"].any()):
        avg_k = float(res.daily.loc[res.daily["active_equity"], "target_k"].mean())
        target_k_note = f" | Avg Target K = {avg_k:.1f}"
    print(
        f"\nExecution profile: Annual Turnover = {res.annual_turnover:.2f}x | "
        f"Avg Weekly Orders = {res.orders_per_week:.1f}/wk | "
        f"Active Equity Days = {res.daily['active_equity'].mean() * 100.0:.1f}%{target_k_note}"
    )

    print("\n" + "=" * 110)
    print("CALENDAR YEAR RETURNS (%)")
    print("=" * 110)
    yr_df = pd.DataFrame([res.yearly_returns.to_dict()])
    yr_df.insert(0, "Strategy", f"smallcap_ml_{cfg.feature_set}_{cfg.shield_pool}")
    print(yr_df.to_string(index=False))

    if save_dir is not None:
        print(f"\nSaved backtest CSVs and latest_target_weights.csv to: {save_dir}")


if __name__ == "__main__":
    main()
