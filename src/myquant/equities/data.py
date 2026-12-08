"""A-share multi-dimensional data connectors (indices, valuation, financials, factors, minute, sentiment)."""

from __future__ import annotations

import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

import akshare as ak
import numpy as np
import pandas as pd

from myquant.core.data_loader import (
    ProgressCallback,
    _call_with_sina_init_guard,
    _to_akshare_tx_symbol,
    get_ticker_dfs,
    normalize_ohlcv,
)
from myquant.core.utils import (
    PROJECT_ROOT,
    ensure_utc,
    load_parquet,
    save_parquet,
)

RAW_DATA_ROOT = PROJECT_ROOT / "data" / "raw"
DEFAULT_INDEX_DIR = RAW_DATA_ROOT / "indices"
DEFAULT_VALUATION_DIR = RAW_DATA_ROOT / "valuation" / "akshare"
DEFAULT_FINANCIAL_DIR = RAW_DATA_ROOT / "financials" / "akshare"
DEFAULT_ADJ_FACTOR_DIR = RAW_DATA_ROOT / "adj_factors" / "akshare"
DEFAULT_SENTIMENT_DIR = RAW_DATA_ROOT / "sentiment" / "akshare"
DEFAULT_ETF_DIR = RAW_DATA_ROOT / "etfs" / "akshare"

CORE_DOMESTIC_ETFS = [
    "511260.SH",  # 10Y China Treasury Bond ETF
    "511010.SH",  # 5Y China Treasury Bond ETF
    "518880.SH",  # HuaAn Spot Gold ETF (SGE AU9999)
    "511880.SH",  # Yinhua Money Market ETF
]

BENCHMARK_INDICES = [
    "000300.SH",  # CSI 300
    "000905.SH",  # CSI 500
    "000852.SH",  # CSI 1000
    "932000.CSI",  # CSI 2000
    "000001.SH",  # SSE Composite
    "399006.SZ",  # ChiNext Index
]

_VALUATION_COL_MAP = {
    "数据日期": "datetime",
    "当日收盘价": "close",
    "当日涨跌幅": "pct_chg",
    "总市值": "total_mv",
    "流通市值": "circ_mv",
    "总股本": "total_share",
    "流通股本": "circ_share",
    "PE(TTM)": "pe_ttm",
    "PE(静)": "pe_static",
    "市净率": "pb",
    "PEG值": "peg",
    "市现率": "pcf",
    "市销率": "ps",
}

_REPORT_TYPE_MAP = {
    "income": "利润表",
    "balance": "资产负债表",
    "cashflow": "现金流量表",
}

_MARGIN_COL_MAP = {
    "日期": "datetime",
    "融资余额": "margin_balance",
    "融券余额": "short_balance",
    "融资买入额": "margin_buy",
    "融券卖出额": "short_sell",
    "证券公司数量": "broker_count",
    "营业部数量": "branch_count",
    "个人投资者数量": "retail_investors",
    "机构投资者数量": "inst_investors",
    "参与交易的投资者数量": "active_investors",
    "有融资融券负债的投资者数量": "debt_investors",
    "担保物总价值": "collateral_value",
    "平均维持担保比例": "avg_collateral_ratio",
}


def fetch_a_share_index_history(
    symbol: str,
    start: datetime,
    end: datetime,
    granularity: str = "1d",
) -> pd.DataFrame:
    """Fetch daily OHLCV bars for an A-share benchmark index (Tencent primary, Sina fallback, or CSIndex)."""
    if granularity != "1d":
        raise ValueError(f"Index daily fetcher only supports '1d', got {granularity!r}")

    code, _, suffix = symbol.strip().partition(".")
    suffix_upper = suffix.upper()
    start_ts = pd.Timestamp(ensure_utc(start))
    end_ts = pd.Timestamp(ensure_utc(end))
    inclusive_end = max(start, end - timedelta(days=1))

    # CSIndex-only indices such as CSI 2000 (932000.CSI) use index_hist_csindex.
    if suffix_upper == "CSI" or code.startswith("93"):
        df = ak.index_hist_csindex(
            symbol=code,
            start_date=start.strftime("%Y%m%d"),
            end_date=inclusive_end.strftime("%Y%m%d"),
        )
        if df is None or df.empty:
            return pd.DataFrame()
        df = df.rename(
            columns={
                "日期": "date",
                "开盘": "open",
                "最高": "high",
                "最低": "low",
                "收盘": "close",
                "成交量": "volume",
                "成交金额": "amount",
            }
        )
        norm = normalize_ohlcv(df)
        mask = (norm.index >= start_ts) & (norm.index < end_ts)
        return norm.loc[mask]

    tx_sym = f"{suffix_upper.lower()}{code}" if suffix_upper in {"SH", "SZ"} else _to_akshare_tx_symbol(code)
    if hasattr(ak, "index_zh_daily_tx"):
        try:
            tx_df = ak.index_zh_daily_tx(
                symbol=tx_sym,
                start_date=start.strftime("%Y%m%d"),
                end_date=inclusive_end.strftime("%Y%m%d"),
            )
            if tx_df is not None and not tx_df.empty:
                norm_tx = normalize_ohlcv(tx_df)
                mask_tx = (norm_tx.index >= start_ts) & (norm_tx.index < end_ts)
                sliced_tx = norm_tx.loc[mask_tx]
                if not sliced_tx.empty:
                    return sliced_tx
        except Exception:
            pass

    df = _call_with_sina_init_guard(ak.index_zh_daily_sina, symbol=tx_sym)
    if df is None or df.empty:
        return pd.DataFrame()
    norm = normalize_ohlcv(df)
    mask = (norm.index >= start_ts) & (norm.index < end_ts)
    return norm.loc[mask]


def get_index_dfs(
    symbols: Sequence[str] = BENCHMARK_INDICES,
    start: datetime | str = "2010-01-01",
    end: datetime | str | None = None,
    *,
    data_dir: Path | str = DEFAULT_INDEX_DIR,
    force_refresh: bool = False,
    max_workers: int = 1,
) -> dict[str, pd.DataFrame]:
    """Load and cache A-share benchmark index daily OHLCV series."""
    end_dt = ensure_utc(end) if end is not None else datetime.now(timezone.utc)
    return get_ticker_dfs(
        symbols=symbols,
        start=start,
        end=end_dt,
        granularity="1d",
        source="akshare_index",
        fetcher=fetch_a_share_index_history,
        data_dir=data_dir,
        force_refresh=force_refresh,
        max_workers=max_workers,
    )


def fetch_valuation_daily(symbol: str, *, max_retries: int = 3) -> pd.DataFrame:
    """Fetch daily market-cap and valuation multiples (PE-TTM, PB, PS, PCF) via AkShare."""
    code = symbol.strip().split(".", 1)[0]
    raw_df = pd.DataFrame()
    for attempt in range(max_retries):
        try:
            raw_df = ak.stock_value_em(symbol=code)
            break
        except Exception:
            if attempt == max_retries - 1:
                return pd.DataFrame()
            time.sleep(0.5 * (2**attempt))

    if raw_df is None or raw_df.empty:
        return pd.DataFrame()

    df = raw_df.rename(columns=_VALUATION_COL_MAP).copy()
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    df = df.dropna(subset=["datetime"]).set_index("datetime")
    df.index = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
    df = df[~df.index.duplicated(keep="last")].sort_index()

    keep_cols = [c for c in _VALUATION_COL_MAP.values() if c != "datetime" and c in df.columns]
    for col in keep_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    return df[keep_cols]


def get_valuation_dfs(
    symbols: Sequence[str],
    *,
    data_dir: Path | str = DEFAULT_VALUATION_DIR,
    force_refresh: bool = False,
    max_workers: int = 4,
    progress_callback: ProgressCallback | None = None,
    progress_every: int = 100,
) -> dict[str, pd.DataFrame]:
    """Load or fetch daily valuation DataFrames cached as uncompressed Parquet."""
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, pd.DataFrame] = {}
    missing: list[str] = []

    for sym in dict.fromkeys(symbols):
        path = out_dir / f"{sym}.parquet"
        if not force_refresh and path.exists():
            results[sym] = load_parquet(path)
        else:
            missing.append(sym)

    if missing:
        total_missing = len(missing)
        done = 0
        ok_since_cb = 0
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            fmap = {executor.submit(fetch_valuation_daily, sym): sym for sym in missing}
            for fut in as_completed(fmap):
                sym = fmap[fut]
                done += 1
                try:
                    df = fut.result()
                except Exception:
                    df = pd.DataFrame()
                if not df.empty:
                    save_parquet(df, out_dir / f"{sym}.parquet")
                    results[sym] = df
                    ok_since_cb += 1
                if progress_callback is not None and (done % progress_every == 0 or done == total_missing):
                    progress_callback(done, total_missing, ok_since_cb)
                    ok_since_cb = 0

    return {s: results[s] for s in symbols if s in results}


def fetch_financial_report(
    symbol: str,
    report_type: Literal["income", "balance", "cashflow"] = "income",
) -> pd.DataFrame:
    """Fetch Sina financial statements with Point-in-Time announcement dates (`announce_date`)."""
    cn_name = _REPORT_TYPE_MAP.get(report_type)
    if cn_name is None:
        raise ValueError(f"report_type must be one of {sorted(_REPORT_TYPE_MAP)}")

    sina_sym = _to_akshare_tx_symbol(symbol)
    raw_df = ak.stock_financial_report_sina(symbol=sina_sym, indicator=cn_name)
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()

    df = raw_df.copy()
    rename_map = {"报告日": "report_date", "公告日期": "announce_date", "更新日期": "update_date"}
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    for dt_col in ("report_date", "announce_date", "update_date"):
        if dt_col in df.columns:
            df[dt_col] = pd.to_datetime(df[dt_col], errors="coerce", utc=True)
    if "report_date" in df.columns:
        df = df.sort_values("report_date").reset_index(drop=True)
    return df


def fetch_financial_indicators(symbol: str, *, start_year: str = "2010") -> pd.DataFrame:
    """Fetch Sina quarterly financial ratios (EPS, ROE, cash flow, leverage)."""
    code = symbol.strip().split(".", 1)[0]
    raw_df = ak.stock_financial_analysis_indicator(symbol=code, start_year=start_year)
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()

    df = raw_df.rename(columns={"日期": "report_date"}).copy()
    if "report_date" in df.columns:
        df["report_date"] = pd.to_datetime(df["report_date"], errors="coerce", utc=True)
        df = df.sort_values("report_date").reset_index(drop=True)
    return df


def fetch_adj_factors(
    symbol: str,
    *,
    kind: Literal["hfq", "qfq"] = "hfq",
) -> pd.DataFrame:
    """Fetch dividend/split adjustment factor table for an A-share symbol."""
    sina_sym = _to_akshare_tx_symbol(symbol)
    raw_df = _call_with_sina_init_guard(
        ak.stock_zh_a_hist_sina,
        symbol=sina_sym,
        period="daily",
        adjust=f"{kind}-factor",
    )
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()

    df = raw_df.copy()
    df["datetime"] = pd.to_datetime(df["date"], errors="coerce", utc=True)
    df = df.dropna(subset=["datetime"]).set_index("datetime").drop(columns=["date"])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    return df


def fetch_akshare_minute(
    symbol: str,
    *,
    period: Literal["1", "5", "15", "30", "60"] = "5",
    adjust: Literal["", "qfq", "hfq"] = "",
) -> pd.DataFrame:
    """Fetch recent intraday minute OHLCV bars via AkShare (Sina endpoint)."""
    sina_sym = _to_akshare_tx_symbol(symbol)
    raw_df = _call_with_sina_init_guard(
        ak.stock_zh_a_hist_min_sina,
        symbol=sina_sym,
        period=period,
        adjust=adjust,
    )
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()

    df = raw_df.rename(columns={"day": "datetime"}).copy()
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    df = df.dropna(subset=["datetime"]).set_index("datetime")
    # Sina minute timestamps are China Standard Time (UTC+8); normalize to UTC.
    df.index = df.index.tz_localize("Asia/Shanghai").tz_convert("UTC")
    return normalize_ohlcv(df)


def fetch_market_margin(
    *,
    data_dir: Path | str = DEFAULT_SENTIMENT_DIR,
    save_local: bool = True,
) -> pd.DataFrame:
    """Fetch full-market daily margin/short balance and investor activity series."""
    raw_df = ak.stock_margin_account_info()
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()

    df = raw_df.rename(columns={k: v for k, v in _MARGIN_COL_MAP.items() if k in raw_df.columns}).copy()
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce", utc=True)
    df = df.dropna(subset=["datetime"]).set_index("datetime")
    df = df[~df.index.duplicated(keep="last")].sort_index()
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    if save_local:
        out_path = Path(data_dir) / "margin_market.parquet"
        save_parquet(df, out_path)
    return df


def fetch_etf_nav_history(
    symbol: str,
    *,
    start: datetime | str = "2016-12-01",
    end: datetime | str = "2099-12-31",
    include_market_quote: bool = True,
) -> pd.DataFrame:
    """Fetch official exchange ETF daily total-return NAV history and optional market quotes."""
    code = symbol.strip().split(".", 1)[0]
    start_str = ensure_utc(start).strftime("%Y%m%d")
    end_str = ensure_utc(end).strftime("%Y%m%d")

    raw_nav = ak.fund_exchange_nav_hist_em(fund=code, start_date=start_str, end_date=end_str)
    if raw_nav is None or raw_nav.empty:
        return pd.DataFrame()

    df = raw_nav.copy()
    df["datetime"] = pd.to_datetime(df["净值日期"], errors="coerce", utc=True)
    df["unit_nav"] = pd.to_numeric(df["单位净值"], errors="coerce").astype("float64")
    df["acc_nav"] = pd.to_numeric(df["累计净值"], errors="coerce").astype("float64")
    df["daily_ret_pct"] = pd.to_numeric(df["日增长率"], errors="coerce").astype("float64")
    df = df.dropna(subset=["datetime", "unit_nav"]).set_index("datetime").sort_index()
    df = df[~df.index.duplicated(keep="last")]

    unit_pct = df["unit_nav"].where(df["unit_nav"] > 0.0).pct_change(fill_method=None)
    ret = (df["daily_ret_pct"] / 100.0).fillna(unit_pct).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if df["daily_ret_pct"].isna().mean() > 0.5 and df["acc_nav"].notna().any():
        acc_pct = df["acc_nav"].where(df["acc_nav"] > 0.0).pct_change(fill_method=None)
        ret = acc_pct.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    df["tr_ret"] = ret.astype("float64")
    df["tr_nav"] = (1.0 + df["tr_ret"]).cumprod().astype("float64")

    keep_cols = ["unit_nav", "acc_nav", "daily_ret_pct", "tr_ret", "tr_nav"]
    df = df[keep_cols]

    if include_market_quote:
        try:
            sina_sym = _to_akshare_tx_symbol(symbol)
            raw_mkt = _call_with_sina_init_guard(ak.fund_etf_hist_sina, symbol=sina_sym)
            if raw_mkt is not None and not raw_mkt.empty:
                m = raw_mkt.copy()
                m["datetime"] = pd.to_datetime(m["date"], errors="coerce", utc=True)
                m = m.dropna(subset=["datetime"]).set_index("datetime").sort_index()
                m = m[~m.index.duplicated(keep="last")]
                for col in ("open", "close", "volume"):
                    if col in m.columns:
                        m[f"mkt_{col}"] = pd.to_numeric(m[col], errors="coerce").astype("float64")
                quote_cols = [c for c in ("mkt_open", "mkt_close", "mkt_volume") if c in m.columns]
                if quote_cols:
                    df = df.join(m[quote_cols], how="left")
                    if "mkt_close" in df.columns:
                        df["premium_pct"] = (df["mkt_close"] / df["unit_nav"] - 1.0).astype("float64")
        except Exception:
            pass

    return df


def get_etf_dfs(
    symbols: Sequence[str] = CORE_DOMESTIC_ETFS,
    *,
    start: datetime | str = "2017-01-01",
    end: datetime | str | None = None,
    data_dir: Path | str = DEFAULT_ETF_DIR,
    force_refresh: bool = False,
    include_market_quote: bool = True,
) -> dict[str, pd.DataFrame]:
    """Load or fetch domestic ETF official total-return NAV tables cached as uncompressed Parquet."""
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    end_dt = ensure_utc(end) if end is not None else datetime.now(timezone.utc)
    start_ts = pd.Timestamp(ensure_utc(start))
    end_ts = pd.Timestamp(end_dt)

    results: dict[str, pd.DataFrame] = {}
    for sym in dict.fromkeys(symbols):
        path = out_dir / f"{sym}.parquet"
        if not force_refresh and path.exists():
            df = load_parquet(path)
        else:
            df = fetch_etf_nav_history(
                sym,
                start="2016-12-01",
                end=end_dt,
                include_market_quote=include_market_quote,
            )
            if not df.empty:
                save_parquet(df, path)
        if not df.empty:
            sliced = df.loc[(df.index >= start_ts) & (df.index <= end_ts)]
            if not sliced.empty:
                results[sym] = sliced
    return results
