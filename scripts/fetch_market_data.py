"""CLI entrypoint for fetching and caching OHLCV market data."""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timedelta, timezone

from myquant.data_loader import SOURCE_FETCHERS, get_ticker_dfs
from myquant.universe import get_csi300_tickers, get_sp500_tickers

UNIVERSE_BUILDERS = {
    "sp500": get_sp500_tickers,
    "csi300": get_csi300_tickers,
}

UNIVERSE_DEFAULT_SOURCES = {
    "sp500": "yfinance",
    "csi300": "akshare",
}


def parse_args() -> argparse.Namespace:
    default_end = (datetime.now(timezone.utc) + timedelta(days=1)).strftime("%Y-%m-%d")
    parser = argparse.ArgumentParser(description="Fetch and cache OHLCV data as uncompressed Parquet")
    parser.add_argument("--symbols", nargs="+", default=None, help="Explicit symbol list")
    parser.add_argument(
        "--universe",
        choices=sorted(UNIVERSE_BUILDERS),
        default=None,
        help="Preset universe builder (used when --symbols is omitted)",
    )
    parser.add_argument("--start", default="2010-01-01", help="Start date (inclusive), e.g. 2010-01-01")
    parser.add_argument(
        "--end",
        default=default_end,
        help="End date (exclusive), defaults to tomorrow in UTC to include today",
    )
    parser.add_argument("--granularity", default="1d", help="Bar interval, default 1d")
    parser.add_argument(
        "--source",
        choices=sorted(SOURCE_FETCHERS),
        default=None,
        help="Data source adapter (defaults to akshare for csi300, yfinance otherwise)",
    )
    parser.add_argument("--max-workers", type=int, default=8, help="Thread pool size, default 8")
    parser.add_argument("--limit", type=int, default=None, help="Limit to the first N symbols")
    parser.add_argument("--force-refresh", action="store_true", help="Bypass cache and re-fetch")
    return parser.parse_args()


def resolve_symbols(args: argparse.Namespace) -> list[str]:
    if args.symbols:
        symbols = args.symbols
    elif args.universe:
        symbols = UNIVERSE_BUILDERS[args.universe]()
    else:
        raise ValueError("Specify at least one of --symbols or --universe")

    return symbols[: args.limit] if args.limit is not None else symbols


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()

    source = args.source or UNIVERSE_DEFAULT_SOURCES.get(args.universe, "yfinance")
    symbols = resolve_symbols(args)
    print(f"Source: {source}, target symbols: {len(symbols)}, sample: {symbols[:5]}")

    dfs = get_ticker_dfs(
        symbols=symbols,
        start=args.start,
        end=args.end,
        granularity=args.granularity,
        source=source,
        force_refresh=args.force_refresh,
        max_workers=args.max_workers,
    )
    elapsed = time.perf_counter() - t0
    print(f"Loaded {len(dfs)} symbols in {elapsed:.2f}s")

    if dfs:
        sample = next(iter(dfs))
        print(f"\n[{sample}] preview (head 3 / tail 3):")
        print(dfs[sample].head(3))
        print(dfs[sample].tail(3))


if __name__ == "__main__":
    main()
