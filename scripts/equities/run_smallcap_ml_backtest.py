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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run causal China A-share small-cap ML equity backtest with domestic macro ETF shield."
    )
    parser.add_argument(
        "--shield",
        choices=("domestic_core", "domestic_plus_energy", "bond_gold_trend"),
        default="domestic_core",
        help="Macro ETF defensive shield pool (default: domestic_core).",
    )
    parser.add_argument(
        "--exec",
        dest="shield_exec",
        choices=("market_open", "tr_nav"),
        default="market_open",
        help="ETF shield execution mode: real secondary-market open or total-return NAV (default: market_open).",
    )
    parser.add_argument("--start", default="2018-01-01", help="Evaluation start date YYYY-MM-DD.")
    parser.add_argument("--end", default=None, help="Optional evaluation end date YYYY-MM-DD.")
    parser.add_argument("--capital", type=float, default=1_000_000.0, help="Initial capital in RMB.")
    parser.add_argument("--min-amt", type=float, default=20_000_000.0, help="Min 20d avg turnover in RMB.")
    parser.add_argument("--min-close", type=float, default=2.5, help="Min stock close price in RMB.")
    parser.add_argument("--slippage-bps", type=float, default=8.0, help="One-way equity slippage in bps.")
    parser.add_argument("--n-seeds", type=int, default=2, help="Random seeds per LightGBM refit.")
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=DEFAULT_EQUITY_OUTPUT_DIR,
        help="Output directory for daily NAV and summary CSVs.",
    )
    parser.add_argument("--no-save", action="store_true", help="Do not write output CSV files.")
    return parser.parse_args()


def _fmt_metrics(label: str, stats: dict[str, float]) -> dict[str, float | str]:
    return {"Window": label, **stats}


def main() -> None:
    args = parse_args()
    cfg = SmallCapMLConfig(
        eval_start=args.start,
        eval_end=args.end,
        min_amt_20d=args.min_amt,
        min_close=args.min_close,
        n_seeds=args.n_seeds,
        shield_pool=args.shield,
        shield_exec=args.shield_exec,
        initial_capital=args.capital,
        slippage_bps=args.slippage_bps,
    )
    save_dir = None if args.no_save else args.save_dir
    res = run_smallcap_ml_backtest(cfg, save_dir=save_dir, verbose=True)

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 180)

    print("\n" + "=" * 110)
    print(f"SMALL-CAP ML (BUFFERED TOP-{cfg.top_k} + {cfg.shield_pool} [{cfg.shield_exec}]) - MODEL O10 RANKIC")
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
    print(
        f"\nExecution profile: Annual Turnover = {res.annual_turnover:.2f}x | "
        f"Avg Weekly Orders = {res.orders_per_week:.1f}/wk | "
        f"Active Equity Days = {res.daily['active_equity'].mean() * 100.0:.1f}%"
    )

    print("\n" + "=" * 110)
    print("CALENDAR YEAR RETURNS (%)")
    print("=" * 110)
    yr_df = pd.DataFrame([res.yearly_returns.to_dict()])
    yr_df.insert(0, "Strategy", f"smallcap_ml_{cfg.shield_pool}")
    print(yr_df.to_string(index=False))

    if save_dir is not None:
        print(f"\nSaved backtest CSV artifacts to: {save_dir}")


if __name__ == "__main__":
    main()
