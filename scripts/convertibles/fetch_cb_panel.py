"""Standalone CLI to fetch or update the survivorship-bias-free China A-share CB research panel.

Fetches all active and historical delisted/redeemed convertible bonds from overseas/Kaggle-safe
endpoints (EastMoney datacenter + Tencent daily OHLCV) with per-bond parquet caching for
resumable runs, then writes a compressed `.npz` research panel.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from myquant.convertibles.data import (
    DEFAULT_CB_CACHE_DIR,
    DEFAULT_CB_DATA_DIR,
    DEFAULT_CB_PANEL_FILENAME,
    build_cb_research_panel,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch survivorship-bias-free China A-share convertible bond panel (2017-present)."
    )
    parser.add_argument("--start", default="2017-01-01", help="Start date YYYY-MM-DD (default: 2017-01-01).")
    parser.add_argument("--end", default=None, help="Optional end date YYYY-MM-DD (default: latest).")
    parser.add_argument(
        "--output-path",
        type=Path,
        default=DEFAULT_CB_DATA_DIR / DEFAULT_CB_PANEL_FILENAME,
        help="Destination compressed `.npz` panel path.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CB_CACHE_DIR,
        help="Directory for per-bond parquet resume cache (pass empty string to disable).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=6,
        help="Concurrent HTTP fetch workers (default: 6; set 1 for strict sequential fetch).",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Ignore per-bond parquet cache and re-fetch from remote endpoints.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cache_dir = args.cache_dir if str(args.cache_dir).strip() else None
    _, summary = build_cb_research_panel(
        output_path=args.output_path,
        cache_dir=cache_dir,
        start_date=args.start,
        end_date=args.end,
        max_workers=args.max_workers,
        force_refresh=args.force_refresh,
        verbose=True,
    )
    print("\n=== Convertible Bond Panel Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
