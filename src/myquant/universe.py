"""Asset universe discovery utilities."""

from __future__ import annotations

import io

import akshare as ak
import pandas as pd
import requests
from bs4 import BeautifulSoup

SP500_WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
DEFAULT_HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
}


def get_sp500_tickers(timeout: int = 15) -> list[str]:
    """Fetch canonical S&P 500 constituent symbols (e.g., BRK.B)."""
    resp = requests.get(SP500_WIKI_URL, headers=DEFAULT_HTTP_HEADERS, timeout=timeout)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "lxml")
    table = soup.find("table", id="constituents") or soup.find("table")
    if table is None:
        raise ValueError("Constituents table not found on Wikipedia page")

    df = pd.read_html(io.StringIO(str(table)))[0]
    symbols = df["Symbol"].astype(str).str.strip().tolist()
    return [symbol for symbol in symbols if symbol]


def _format_a_share_symbol(raw_symbol: str) -> str:
    """Convert exchange-prefixed symbol (e.g., sh600000) to canonical CODE.EXCHANGE."""
    s = raw_symbol.strip()
    if len(s) > 2 and s[:2].lower() in {"sh", "sz", "bj"}:
        return f"{s[2:]}.{s[:2].upper()}"
    return s


def get_csi300_tickers() -> list[str]:
    """Fetch canonical CSI 300 constituent symbols (e.g., 600519.SH, 000001.SZ)."""
    try:
        df = ak.index_stock_cons_sina("000300")
        if df is not None and not df.empty and "symbol" in df.columns:
            return [_format_a_share_symbol(s) for s in df["symbol"].astype(str)]
    except Exception:
        pass

    df = ak.index_stock_cons_csindex("000300")
    if df is None or df.empty:
        raise ValueError("Failed to fetch CSI 300 constituents from AkShare")

    exchange_map = {
        "上海证券交易所": "SH",
        "深圳证券交易所": "SZ",
        "北京证券交易所": "BJ",
    }
    symbols: list[str] = []
    for code, exch in zip(df["成分券代码"].astype(str), df["交易所"].astype(str)):
        suffix = exchange_map.get(exch.strip(), "")
        symbols.append(f"{code.strip()}.{suffix}" if suffix else code.strip())
    return symbols
