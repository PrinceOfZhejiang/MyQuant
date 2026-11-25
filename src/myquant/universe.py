"""Asset universe discovery and A-share classification catalog utilities."""

from __future__ import annotations

import io
import os
from datetime import datetime, timezone
from pathlib import Path

import akshare as ak
import pandas as pd
import requests
from bs4 import BeautifulSoup

from myquant.utils import PROJECT_ROOT, save_parquet

SP500_WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
DEFAULT_UNIVERSE_DIR = PROJECT_ROOT / "data" / "raw" / "universes"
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


def infer_a_share_exchange(code: str) -> str:
    """Infer exchange suffix (SH/SZ/BJ) from a 6-digit A-share code."""
    c = code.strip()
    if c.startswith(("4", "8", "92")):
        return "BJ"
    if c.startswith(("6", "90")):
        return "SH"
    return "SZ"


def classify_a_share_board(code: str) -> str:
    """Classify listing board from a 6-digit A-share code."""
    c = code.strip()
    if c.startswith(("688", "689")):
        return "star"
    if c.startswith(("300", "301", "302")):
        return "chinext"
    if c.startswith(("4", "8", "92")):
        return "bse"
    return "main"


def format_a_share_symbol(raw_symbol: str) -> str:
    """Convert raw code or exchange-prefixed symbol into canonical CODE.EXCHANGE."""
    s = raw_symbol.strip()
    if "." in s:
        code, exch = s.split(".", 1)
        return f"{code.strip()}.{exch.strip().upper()}"
    if len(s) > 2 and s[:2].lower() in {"sh", "sz", "bj"}:
        return f"{s[2:]}.{s[:2].upper()}"
    return f"{s}.{infer_a_share_exchange(s)}"


def get_csi_index_tickers(index_code: str, *, prefer_sina: bool = True) -> list[str]:
    """Fetch canonical constituents for a CSI index (e.g., 000300, 000905, 000852, 932000)."""
    if prefer_sina:
        try:
            df = ak.index_stock_cons_sina(index_code)
            if df is not None and not df.empty and "symbol" in df.columns:
                return [format_a_share_symbol(s) for s in df["symbol"].astype(str)]
        except Exception:
            pass

    df = ak.index_stock_cons_csindex(index_code)
    if df is None or df.empty:
        raise ValueError(f"Failed to fetch constituents for index {index_code} from AkShare")

    exchange_map = {
        "上海证券交易所": "SH",
        "深圳证券交易所": "SZ",
        "北京证券交易所": "BJ",
    }
    symbols: list[str] = []
    for code, exch in zip(df["成分券代码"].astype(str), df["交易所"].astype(str)):
        c = code.strip()
        suffix = exchange_map.get(exch.strip()) or infer_a_share_exchange(c)
        symbols.append(f"{c}.{suffix}")
    return list(dict.fromkeys(symbols))


def get_csi300_tickers() -> list[str]:
    """Fetch canonical CSI 300 constituent symbols."""
    return get_csi_index_tickers("000300", prefer_sina=True)


def get_csi500_tickers() -> list[str]:
    """Fetch canonical CSI 500 constituent symbols."""
    return get_csi_index_tickers("000905", prefer_sina=True)


def get_csi1000_tickers() -> list[str]:
    """Fetch canonical CSI 1000 constituent symbols."""
    return get_csi_index_tickers("000852", prefer_sina=False)


def get_csi2000_tickers() -> list[str]:
    """Fetch canonical CSI 2000 constituent symbols."""
    return get_csi_index_tickers("932000", prefer_sina=False)


def get_all_a_tickers() -> list[str]:
    """Fetch all A-share symbols across SH, SZ, and BJ."""
    df = ak.stock_info_a_code_name()
    if df is None or df.empty or "code" not in df.columns:
        raise ValueError("Failed to fetch A-share symbol list from AkShare")
    symbols = [format_a_share_symbol(c) for c in df["code"].astype(str)]
    return list(dict.fromkeys(symbols))


def _assign_tier(
    symbol: str,
    s300: set[str],
    s500: set[str],
    s1000: set[str],
    s2000: set[str],
) -> str:
    if symbol in s300:
        return "csi300"
    if symbol in s500:
        return "csi500"
    if symbol in s1000:
        return "csi1000"
    if symbol in s2000:
        return "csi2000"
    return "micro_other"


def build_a_share_catalog(output_dir: Path | str = DEFAULT_UNIVERSE_DIR) -> pd.DataFrame:
    """Build and persist an A-share classification catalog (board, index tier, ST status)."""
    base_df = ak.stock_info_a_code_name()
    if base_df is None or base_df.empty:
        raise ValueError("Failed to fetch base A-share list from AkShare")

    s300 = set(get_csi300_tickers())
    s500 = set(get_csi500_tickers())
    s1000 = set(get_csi1000_tickers())
    s2000 = set(get_csi2000_tickers())
    now_iso = datetime.now(timezone.utc).isoformat()

    records: list[dict[str, object]] = []
    seen: set[str] = set()
    for code_raw, name_raw in zip(base_df["code"].astype(str), base_df["name"].astype(str)):
        code = code_raw.strip()
        name = name_raw.strip()
        symbol = format_a_share_symbol(code)
        if symbol in seen:
            continue
        seen.add(symbol)

        records.append(
            {
                "symbol": symbol,
                "code": code,
                "name": name,
                "exchange": infer_a_share_exchange(code),
                "board": classify_a_share_board(code),
                "tier": _assign_tier(symbol, s300, s500, s1000, s2000),
                "is_st": "ST" in name.upper(),
                "in_csi300": symbol in s300,
                "in_csi500": symbol in s500,
                "in_csi1000": symbol in s1000,
                "in_csi2000": symbol in s2000,
                "updated_at": now_iso,
            }
        )

    catalog_df = pd.DataFrame(records)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_parquet(catalog_df, out_dir / "a_share_catalog.parquet")

    # Write UTF-8 with BOM CSV so Windows Excel opens Chinese names cleanly.
    tmp_csv = out_dir / "a_share_catalog.csv.tmp"
    catalog_df.to_csv(tmp_csv, index=False, encoding="utf-8-sig")
    os.replace(tmp_csv, out_dir / "a_share_catalog.csv")
    return catalog_df


def load_a_share_catalog(output_dir: Path | str = DEFAULT_UNIVERSE_DIR) -> pd.DataFrame:
    """Load the persisted A-share classification catalog."""
    parquet_path = Path(output_dir) / "a_share_catalog.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"Catalog not found at {parquet_path}; run build_a_share_catalog() first"
        )
    return pd.read_parquet(parquet_path, engine="pyarrow")
