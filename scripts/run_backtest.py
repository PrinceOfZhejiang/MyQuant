"""CLI runner for single-alpha, multi-strategy portfolio, and factor diagnostics."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from myquant.alphas import (
    MultiMATrendAlpha,
    OpenCloseMeanRevAlpha,
    VolumeCLVReversalAlpha,
)
from myquant.data_loader import get_ticker_dfs
from myquant.engine import SimConfig
from myquant.factor_eval import evaluate_factor
from myquant.metrics import compare_results, equal_weight_benchmark
from myquant.panel import MarketPanel
from myquant.portfolio import MultiAlphaPortfolio
from myquant.universe import load_a_share_catalog
from myquant.utils import DEFAULT_DATA_DIR, PROJECT_ROOT

A_SHARE_UNIVERSES = {"csi300", "csi500", "csi1000", "csi2000", "micro_a", "all_a"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run vectorized alpha and portfolio backtests")
    parser.add_argument(
        "--universe",
        choices=["sp500", "csi300", "csi500", "csi1000", "csi2000", "micro_a", "all_a"],
        default="csi300",
        help="Target universe (reads directly from local cache)",
    )
    parser.add_argument("--preset", choices=["default", "a_share"], default="default", help="Execution preset")
    parser.add_argument("--start", default="2015-01-01", help="Backtest start date (inclusive)")
    parser.add_argument("--end", default="2026-11-26", help="Backtest end date (exclusive)")
    parser.add_argument("--initial-capital", type=float, default=None, help="Initial portfolio capital")
    parser.add_argument("--target-vol", type=float, default=0.20, help="Annualized volatility target")
    parser.add_argument("--max-leverage", type=float, default=None, help="Optional gross leverage cap")
    parser.add_argument("--long-only", action="store_true", help="Disable short selling")
    parser.add_argument("--exec-price", choices=["close", "next_open"], default=None, help="Execution price model")
    parser.add_argument(
        "--rebalance",
        choices=["daily", "weekly", "biweekly", "monthly"],
        default=None,
        help="Rebalance schedule",
    )
    parser.add_argument("--buffer", type=float, default=None, help="No-trade exposure change threshold")
    parser.add_argument("--lot-size", type=int, default=None, help="Minimum share lot size")
    parser.add_argument("--max-adv-pct", type=float, default=None, help="Max participation of daily traded amount")
    parser.add_argument("--commission-bps", type=float, default=None, help="One-way commission in bps")
    parser.add_argument("--slippage-bps", type=float, default=None, help="One-way slippage in bps")
    parser.add_argument("--stamp-duty-bps", type=float, default=None, help="Sell-only stamp duty in bps")
    parser.add_argument("--eval-factors", action="store_true", help="Print RankIC and quantile diagnostics")
    parser.add_argument("--save-report", action="store_true", help="Save tearsheet CSV and config JSON to outputs/")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on symbol count")
    return parser.parse_args()


def resolve_local_symbols(universe: str) -> tuple[str, list[str], set[str]]:
    if universe == "sp500":
        cache_dir = Path(DEFAULT_DATA_DIR) / "yfinance" / "1d"
        symbols = sorted(p.stem for p in cache_dir.glob("*.parquet"))
        return "yfinance", symbols, set()

    catalog = load_a_share_catalog()
    st_set = set(catalog.loc[catalog["is_st"], "symbol"].tolist())
    if universe == "csi300":
        mask = catalog["in_csi300"]
    elif universe == "csi500":
        mask = catalog["in_csi500"]
    elif universe == "csi1000":
        mask = catalog["in_csi1000"]
    elif universe == "csi2000":
        mask = catalog["in_csi2000"]
    elif universe == "micro_a":
        mask = catalog["tier"].isin(["csi2000", "micro_other"]) & (~catalog["is_st"]) & (catalog["board"] != "bse")
    else:
        mask = ~catalog["is_st"]

    return "akshare", catalog.loc[mask, "symbol"].tolist(), st_set


def build_config(args: argparse.Namespace, *, is_a_share: bool) -> SimConfig:
    if args.preset == "a_share":
        base = SimConfig.a_share_realistic(
            initial_capital=args.initial_capital or 1_000_000.0,
            target_vol=args.target_vol,
        )
        overrides = {
            "max_leverage": args.max_leverage if args.max_leverage is not None else base.max_leverage,
            "allow_short": False if args.long_only else base.allow_short,
            "execution_price": args.exec_price or base.execution_price,
            "rebalance_freq": args.rebalance or base.rebalance_freq,
            "rebalance_buffer": args.buffer if args.buffer is not None else base.rebalance_buffer,
            "lot_size": args.lot_size if args.lot_size is not None else base.lot_size,
            "max_adv_pct": args.max_adv_pct if args.max_adv_pct is not None else base.max_adv_pct,
            "commission_bps": args.commission_bps if args.commission_bps is not None else base.commission_bps,
            "slippage_bps": args.slippage_bps if args.slippage_bps is not None else base.slippage_bps,
            "stamp_duty_bps": args.stamp_duty_bps if args.stamp_duty_bps is not None else base.stamp_duty_bps,
        }
        return SimConfig(**{**asdict(base), **overrides})

    return SimConfig(
        initial_capital=args.initial_capital or 100_000.0,
        target_vol=args.target_vol,
        max_leverage=args.max_leverage,
        allow_short=not args.long_only,
        execution_price=args.exec_price or "close",
        rebalance_freq=args.rebalance or "daily",
        rebalance_buffer=args.buffer or 0.0,
        lot_size=args.lot_size or 1,
        max_adv_pct=args.max_adv_pct,
        commission_bps=args.commission_bps or 0.0,
        slippage_bps=args.slippage_bps or 0.0,
        stamp_duty_bps=args.stamp_duty_bps or 0.0,
        trading_days_per_year=242 if is_a_share else 252,
    )


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()

    source, symbols, st_set = resolve_local_symbols(args.universe)
    if args.limit is not None:
        symbols = symbols[: args.limit]

    cache_dir = Path(DEFAULT_DATA_DIR) / source / "1d"
    cached_set = {p.stem for p in cache_dir.glob("*.parquet")}
    symbols = [s for s in symbols if s in cached_set]
    if not symbols:
        raise FileNotFoundError(f"No locally cached Parquet files found for {args.universe} in {cache_dir}")

    dfs = get_ticker_dfs(symbols, args.start, args.end, source=source)
    t_load = time.perf_counter()

    is_a_share = args.universe in A_SHARE_UNIVERSES
    panel = MarketPanel.from_ticker_dfs(
        dfs,
        start=args.start,
        end=args.end,
        require_positive_volume=is_a_share,
        detect_price_limits=is_a_share,
        st_symbols=st_set,
    )
    t_panel = time.perf_counter()

    config = build_config(args, is_a_share=is_a_share)
    alphas = [
        VolumeCLVReversalAlpha(short_q=0.0 if not config.allow_short else 0.25),
        OpenCloseMeanRevAlpha(),
        MultiMATrendAlpha(),
    ]
    portfolio = MultiAlphaPortfolio(alphas, name="Portfolio_EqualWeight")
    port_res, sub_results = portfolio.run(panel, config)
    t_sim = time.perf_counter()

    bench = equal_weight_benchmark(panel)
    table = compare_results(
        [*sub_results, port_res],
        benchmark_returns=bench,
        trading_days_per_year=config.trading_days_per_year,
    )

    print(
        f"Universe: {args.universe} ({panel.n_symbols} symbols x {panel.n_dates} trading days) | "
        f"exec={config.execution_price}, rebal={config.rebalance_freq}, "
        f"short={config.allow_short}, lot={config.lot_size} | "
        f"load={t_load - t0:.2f}s, align={t_panel - t_load:.2f}s, sim={t_sim - t_panel:.2f}s\n"
    )
    print(table.to_string())

    if args.eval_factors:
        for alpha in alphas:
            report = evaluate_factor(
                panel,
                alpha.compute_forecasts(panel),
                name=alpha.name,
                execution_price=config.execution_price,
                trading_days_per_year=config.trading_days_per_year,
            )
            print(f"\n--- Factor Diagnostics: {report.name} (rank_autocorr={report.rank_autocorr}) ---")
            print(report.ic_summary.to_string())
            print(report.quantile_summary.to_string())

    if args.save_report:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_dir = PROJECT_ROOT / "outputs" / f"backtest_{args.universe}_{ts}"
        out_dir.mkdir(parents=True, exist_ok=True)
        table.to_csv(out_dir / "summary.csv")
        with (out_dir / "config.json").open("w", encoding="utf-8") as f:
            json.dump(
                {"universe": args.universe, "start": args.start, "end": args.end, **asdict(config)},
                f,
                indent=2,
            )
        print(f"\nSaved report to {out_dir}")


if __name__ == "__main__":
    main()
