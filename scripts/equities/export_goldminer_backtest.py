"""Universal MyQuant-to-GoldMiner 3 historical daily target-weight exporter.

Runs a registered MyQuant strategy on local or read-only Kaggle datasets and exports:
  1. `<strategy>_goldminer_weights.csv`: Strictly causal daily target weights
     (`signal_date` -> next trading day `execute_date`) formatted for `gm.api`.
  2. `<strategy>_myquant_daily_nav.csv`: MyQuant vectorized reference NAV series.
  3. `<strategy>_goldminer_summary.json`: Strategy metadata, date bounds, and reference metrics.

Future strategies can be added to `STRATEGY_REGISTRY` without changing the Kaggle notebook
or the GoldMiner 3 replay template (`scripts/equities/goldminer_weight_replay_strategy.py`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from myquant.equities import (
    DEFAULT_EQUITY_DATA_DIR,
    DEFAULT_EQUITY_OUTPUT_DIR,
    DEFAULT_MACRO_ETF_DIR,
    SmallCapMLConfig,
    export_daily_target_weights,
    run_smallcap_ml_backtest,
)


def _run_smallcap_ml_export(args: argparse.Namespace) -> dict[str, Any]:
    """Run the production small-cap ML strategy (or legacy baseline) and build GoldMiner export payload."""
    base_kwargs = dict(
        equity_data_dir=args.equity_data_dir,
        macro_etf_dir=args.macro_etf_dir,
        eval_start=args.start,
        eval_end=args.end,
        feature_set=args.features,
        liquidity_regime_mode=args.liquidity_mode,
        shield_pool=args.shield,
        shield_weighting=args.shield_weighting,
        shield_exec=args.shield_exec,
        initial_capital=args.capital,
        slippage_bps=args.slippage_bps,
        n_seeds=args.n_seeds,
        num_threads=args.num_threads,
    )
    if args.strategy == "smallcap_ml_legacy":
        cfg = SmallCapMLConfig.legacy_lowvol_baseline(**base_kwargs)
    elif args.strategy == "smallcap_ml_topk":
        cfg = SmallCapMLConfig.buffered_topk_baseline(**base_kwargs)
    elif args.strategy == "smallcap_ml_cov":
        cfg = SmallCapMLConfig.cov_l1_convex_baseline(**base_kwargs)
    else:
        cfg = SmallCapMLConfig(portfolio_allocator=args.allocator, **base_kwargs)
    res = run_smallcap_ml_backtest(cfg, save_dir=None, verbose=True)

    weights_path = args.output_dir / f"{args.strategy}_goldminer_weights.csv"
    nav_path = args.output_dir / f"{args.strategy}_myquant_daily_nav.csv"
    summary_path = args.output_dir / f"{args.strategy}_goldminer_summary.json"

    weights_df = export_daily_target_weights(
        res.dates,
        res.symbols,
        res.equity_weights,
        res.shield_weights,
        output_path=weights_path,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    res.daily.to_csv(nav_path)

    sig_dates = sorted(weights_df["signal_date"].unique().tolist()) if not weights_df.empty else []
    exec_dates = sorted(weights_df["execute_date"].unique().tolist()) if not weights_df.empty else []
    non_cash = weights_df[weights_df["asset_type"] != "cash"] if not weights_df.empty else weights_df
    summary = {
        "strategy": args.strategy,
        "config": {
            "model_architecture": cfg.model_architecture,
            "portfolio_allocator": cfg.portfolio_allocator,
            "adaptive_min_k": cfg.adaptive_min_k,
            "adaptive_max_k": cfg.adaptive_max_k,
            "adaptive_adv_cap_pct": cfg.adaptive_adv_cap_pct,
            "adaptive_stock_adv_gate_pct": cfg.adaptive_stock_adv_gate_pct,
            "adaptive_rebalance_buffer_mult": cfg.adaptive_rebalance_buffer_mult,
            "enforce_star_200_lot": cfg.enforce_star_200_lot,
            "max_stock_weight": cfg.max_stock_weight,
            "cov_vol_damping_beta": cfg.cov_vol_damping_beta,
            "cov_risk_aversion": cfg.cov_risk_aversion,
            "cov_turnover_penalty": cfg.cov_turnover_penalty,
            "target_mode": cfg.target_mode,
            "horizons": list(cfg.horizons),
            "eval_start": cfg.eval_start,
            "eval_end": cfg.eval_end,
            "feature_set": cfg.feature_set,
            "liquidity_regime_mode": cfg.liquidity_regime_mode,
            "shield_pool": cfg.shield_pool,
            "shield_weighting": cfg.shield_weighting,
            "shield_exec": cfg.shield_exec,
            "initial_capital": cfg.initial_capital,
            "commission_bps": cfg.commission_bps,
            "stamp_duty_bps": cfg.stamp_duty_bps,
            "slippage_bps": cfg.slippage_bps,
            "rebalance_buffer": cfg.rebalance_buffer,
            "effective_rebalance_buffer": round(cfg.effective_rebalance_buffer, 6),
            "n_seeds": cfg.n_seeds,
        },
        "goldminer_replay": {
            "weights_csv": weights_path.name,
            "first_signal_date": sig_dates[0] if sig_dates else None,
            "first_execute_date": exec_dates[0] if exec_dates else None,
            "last_execute_date": exec_dates[-1] if exec_dates else None,
            "n_execute_days": len(exec_dates),
            "n_weight_rows": int(len(weights_df)),
            "n_unique_gm_symbols": int(non_cash["gm_symbol"].nunique()) if not non_cash.empty else 0,
            "recommended_backtest_start_time": f"{exec_dates[0]} 09:00:00" if exec_dates else None,
            "recommended_backtest_end_time": f"{exec_dates[-1]} 16:00:00" if exec_dates else None,
        },
        "myquant_reference_metrics": {
            "full": {k: round(float(v), 6) for k, v in res.metrics_full.items()},
            "in_sample": {k: round(float(v), 6) for k, v in res.metrics_is.items()},
            "out_of_sample": {k: round(float(v), 6) for k, v in res.metrics_oos.items()},
            "equity_only": {k: round(float(v), 6) for k, v in res.metrics_equity_only.items()},
            "yearly_returns_pct": {str(k): round(float(v), 4) for k, v in res.yearly_returns.items()},
            "annual_turnover": round(float(res.annual_turnover), 4),
            "orders_per_week": round(float(res.orders_per_week), 2),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 95)
    print(
        f"GOLDMINER BACKTEST EXPORT COMPLETE | strategy={args.strategy} "
        f"({cfg.model_architecture} / {cfg.portfolio_allocator})"
    )
    print("=" * 95)
    print(f"Weights CSV  : {weights_path} ({len(weights_df):,} rows, {len(exec_dates)} trading days)")
    print(f"Nav CSV      : {nav_path}")
    print(f"Summary JSON : {summary_path}")
    if exec_dates:
        print(
            f"Replay Window: {exec_dates[0]} -> {exec_dates[-1]} "
            f"(unique GoldMiner symbols: {summary['goldminer_replay']['n_unique_gm_symbols']})"
        )
    print("MyQuant Reference (Full):", json.dumps(summary["myquant_reference_metrics"]["full"], ensure_ascii=False))
    return summary


STRATEGY_REGISTRY: dict[str, Callable[[argparse.Namespace], dict[str, Any]]] = {
    "smallcap_ml": _run_smallcap_ml_export,
    "smallcap_ml_cov": _run_smallcap_ml_export,
    "smallcap_ml_topk": _run_smallcap_ml_export,
    "smallcap_ml_legacy": _run_smallcap_ml_export,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export causal daily target weights for independent GoldMiner 3 backtest verification."
    )
    parser.add_argument(
        "--strategy",
        choices=tuple(sorted(STRATEGY_REGISTRY.keys())),
        default="smallcap_ml",
        help="Registered strategy name to backtest and export.",
    )
    parser.add_argument(
        "--allocator",
        choices=("adaptive_equal_weight", "cov_l1_convex", "buffered_topk"),
        default="adaptive_equal_weight",
        help="Portfolio allocator for smallcap_ml (default: adaptive_equal_weight).",
    )
    parser.add_argument("--equity-data-dir", type=Path, default=DEFAULT_EQUITY_DATA_DIR)
    parser.add_argument("--macro-etf-dir", type=Path, default=DEFAULT_MACRO_ETF_DIR)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_EQUITY_OUTPUT_DIR / "goldminer_backtest",
        help="Directory for exported GoldMiner weights CSV and summary files.",
    )
    parser.add_argument("--start", default="2018-01-01", help="Backtest start date YYYY-MM-DD.")
    parser.add_argument("--end", default=None, help="Optional backtest end date YYYY-MM-DD.")
    parser.add_argument("--features", choices=("extended", "core"), default="extended")
    parser.add_argument("--liquidity-mode", choices=("margin_open", "margin_lag1", "market_amount", "off"), default="margin_open")
    parser.add_argument("--shield", choices=("domestic_plus_energy", "domestic_core", "bond_gold_trend"), default="domestic_plus_energy")
    parser.add_argument("--shield-weighting", choices=("inv_vol", "ew"), default="inv_vol")
    parser.add_argument("--shield-exec", choices=("market_open", "tr_nav"), default="market_open")
    parser.add_argument("--capital", type=float, default=1_000_000.0)
    parser.add_argument("--slippage-bps", type=float, default=8.0)
    parser.add_argument("--n-seeds", type=int, default=4)
    parser.add_argument("--num-threads", type=int, default=4)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    runner = STRATEGY_REGISTRY[args.strategy]
    runner(args)


if __name__ == "__main__":
    main()
