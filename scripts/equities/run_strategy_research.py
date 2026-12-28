"""CLI runner for modular strategy research, anomaly diagnostics, and optimization.

Designed to be invoked either locally or from the thin, unchanging Kaggle notebook
(`notebooks/kaggle_strategy_research.ipynb`) against a read-only shared dataset.
All experiment definitions live in `myquant.equities.research`, so future research
iterations only require updating GitHub code without touching the Kaggle notebook.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from myquant.equities.config import (
    DEFAULT_EQUITY_DATA_DIR,
    DEFAULT_EQUITY_OUTPUT_DIR,
    DEFAULT_MACRO_ETF_DIR,
    SmallCapMLConfig,
)
from myquant.equities.alternative_strategies import ALTERNATIVE_STRATEGY_CATALOG
from myquant.equities.research import (
    DEFAULT_ABLATION_EXPERIMENTS,
    DEFAULT_MODEL_EXPERIMENTS,
    run_strategy_research,
)


def _split_csv_arg(raw: str | None) -> list[str] | None:
    if not raw or not raw.strip():
        return None
    items = [x.strip() for x in raw.split(",") if x.strip()]
    return items or None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run read-only A-share strategy exploration, diagnostics, and model/regime optimization."
    )
    parser.add_argument(
        "--suite",
        choices=(
            "diagnostics",
            "models",
            "ablations",
            "strategies",
            "trinity",
            "relay",
            "profit_exit",
            "upside_model",
            "signoff",
            "continuous_portfolio",
            "portfolio_breadth",
            "adaptive_capacity",
            "pool_liquidity_expansion",
            "adv_cap_sensitivity",
            "decoupled_adv_gate",
            "credibility_audit",
            "full",
        ),
        default="full",
        help="Research suite to execute (default: full -> 7-Pillar Institutional Credibility & Anti-Overfitting Audit Lab).",
    )
    parser.add_argument(
        "--models",
        default="",
        help="Optional comma-separated model experiment names (overrides default model list).",
    )
    parser.add_argument(
        "--ablations",
        default="",
        help="Optional comma-separated ablation experiment names (overrides default ablation list).",
    )
    parser.add_argument(
        "--strategies",
        default="",
        help="Optional comma-separated orthogonal strategy names for the multi-strategy lab.",
    )
    parser.add_argument(
        "--list-experiments",
        action="store_true",
        help="Print all registered alternative strategies, models, and ablations and exit.",
    )
    parser.add_argument(
        "--panel-path",
        type=Path,
        default=DEFAULT_EQUITY_DATA_DIR / "research_panel_2018_2026.npz",
    )
    parser.add_argument(
        "--hetero-path",
        type=Path,
        default=DEFAULT_EQUITY_DATA_DIR / "hetero_pit_factors_2018_2026.npz",
    )
    parser.add_argument(
        "--extra-path",
        type=Path,
        default=DEFAULT_EQUITY_DATA_DIR / "hetero_pit_extra_2018_2026.npz",
    )
    parser.add_argument(
        "--etf-dir",
        type=Path,
        default=DEFAULT_MACRO_ETF_DIR,
    )
    defaults = SmallCapMLConfig()
    parser.add_argument(
        "--eval-start",
        default=defaults.eval_start,
        help=f"Evaluation start date YYYY-MM-DD (default: {defaults.eval_start}).",
    )
    parser.add_argument("--eval-end", default=defaults.eval_end, help="Optional evaluation end date YYYY-MM-DD.")
    parser.add_argument(
        "--is-end",
        default=defaults.is_end,
        help=f"In-sample cutoff date YYYY-MM-DD (default: {defaults.is_end}).",
    )
    parser.add_argument(
        "--n-seeds",
        type=int,
        default=defaults.n_seeds,
        help=f"Random seeds per LightGBM refit (default: {defaults.n_seeds}, synced with SmallCapMLConfig).",
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=defaults.num_threads,
        help=f"LightGBM CPU worker threads (default: {defaults.num_threads}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_EQUITY_OUTPUT_DIR / "research",
        help="Output directory for ai_handoff_report.md, ai_handoff_report.json, and CSV tables.",
    )
    parser.add_argument(
        "--print-handoff",
        action="store_true",
        help="Print ai_handoff_report.md to stdout after completion.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if args.list_experiments:
        print("=== Registered Orthogonal Alternative Strategies ===")
        for meta in ALTERNATIVE_STRATEGY_CATALOG:
            print(f"  - {meta.name:36s} [{meta.family}]: {meta.description}")
        print("\n=== Registered Model Experiments ===")
        for spec in DEFAULT_MODEL_EXPERIMENTS:
            print(f"  - {spec.name:30s}: {spec.description}")
        print("\n=== Registered Regime & Execution Ablations ===")
        for spec in DEFAULT_ABLATION_EXPERIMENTS:
            print(f"  - {spec.name:30s}: {spec.description}")
        return

    cfg = SmallCapMLConfig(
        equity_data_dir=args.panel_path.parent,
        macro_etf_dir=args.etf_dir,
        panel_filename=args.panel_path.name,
        hetero_filename=args.hetero_path.name,
        hetero_extra_filename=args.extra_path.name,
        eval_start=args.eval_start,
        eval_end=args.eval_end,
        is_end=args.is_end,
        n_seeds=args.n_seeds,
        num_threads=args.num_threads,
    )
    run_strategy_research(
        cfg,
        suite=args.suite,
        model_names=_split_csv_arg(args.models),
        ablation_names=_split_csv_arg(args.ablations),
        strategy_names=_split_csv_arg(args.strategies),
        output_dir=args.output_dir,
        verbose=True,
    )

    if args.print_handoff:
        md_path = Path(args.output_dir) / "ai_handoff_report.md"
        if md_path.exists():
            print("\n" + md_path.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
