"""Asset universe discovery and A-share classification catalog utilities."""

from __future__ import annotations

import io
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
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


def get_a_share_listing_dates() -> dict[str, str]:
    """Fetch official IPO listing dates across SH Main, SH STAR, SZ, and BJ exchanges."""
    dates_map: dict[str, str] = {}

    for board_name in ("主板A股", "科创板"):
        df_sh = ak.stock_info_sh_name_code(symbol=board_name)
        if df_sh is not None and not df_sh.empty:
            for code, ldate in zip(df_sh["证券代码"].astype(str), df_sh["上市日期"].astype(str)):
                dates_map[f"{code.strip()}.SH"] = ldate.strip()

    df_sz = ak.stock_info_sz_name_code(symbol="A股列表")
    if df_sz is not None and not df_sz.empty:
        for code, ldate in zip(df_sz["A股代码"].astype(str), df_sz["A股上市日期"].astype(str)):
            dates_map[f"{code.strip().zfill(6)}.SZ"] = ldate.strip()

    df_bj = ak.stock_info_bj_name_code()
    if df_bj is not None and not df_bj.empty:
        for code, ldate in zip(df_bj["证券代码"].astype(str), df_bj["上市日期"].astype(str)):
            dates_map[f"{code.strip()}.BJ"] = ldate.strip()

    return dates_map


def get_sw_industry_map(*, max_workers: int = 4) -> dict[str, tuple[str, str]]:
    """Fetch Shenwan Level-1 industry mapping {symbol: (sw_code, sw_name)}."""
    sw_first = ak.index_first_info_sw()
    if sw_first is None or sw_first.empty:
        raise ValueError("Failed to fetch Shenwan Level-1 industry list")

    industries = [
        (str(code).strip().split(".")[0], str(name).strip())
        for code, name in zip(sw_first["行业代码"], sw_first["行业名称"])
    ]
    industry_map: dict[str, tuple[str, str]] = {}

    def _fetch_one(ind_code: str, ind_name: str) -> tuple[str, str, list[str]]:
        comp = ak.index_component_sw(symbol=ind_code)
        if comp is None or comp.empty or "证券代码" not in comp.columns:
            return ind_code, ind_name, []
        syms = [format_a_share_symbol(str(c)) for c in comp["证券代码"]]
        return ind_code, ind_name, syms

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_fetch_one, c, n) for c, n in industries]
        for fut in as_completed(futures):
            try:
                ind_code, ind_name, syms = fut.result()
                for sym in syms:
                    industry_map[sym] = (ind_code, ind_name)
            except Exception:
                continue
    return industry_map


def build_a_share_delisted(output_dir: Path | str = DEFAULT_UNIVERSE_DIR) -> pd.DataFrame:
    """Fetch and persist historical SH and SZ delisted A-share registry."""
    rows: list[dict[str, str]] = []

    df_sh = ak.stock_info_sh_delist(symbol="全部")
    if df_sh is not None and not df_sh.empty:
        for _, r in df_sh.iterrows():
            code = str(r["公司代码"]).strip()
            rows.append(
                {
                    "symbol": f"{code}.SH",
                    "code": code,
                    "name": str(r["公司简称"]).strip(),
                    "exchange": "SH",
                    "list_date": str(r["上市日期"]).strip(),
                    "delist_date": str(r["暂停上市日期"]).strip(),
                }
            )

    df_sz = ak.stock_info_sz_delist(symbol="终止上市公司")
    if df_sz is not None and not df_sz.empty:
        for _, r in df_sz.iterrows():
            code = str(r["证券代码"]).strip().zfill(6)
            rows.append(
                {
                    "symbol": f"{code}.SZ",
                    "code": code,
                    "name": str(r["证券简称"]).strip(),
                    "exchange": "SZ",
                    "list_date": str(r["上市日期"]).strip(),
                    "delist_date": str(r["终止上市日期"]).strip(),
                }
            )

    delist_df = pd.DataFrame(rows).drop_duplicates(subset=["symbol"]).reset_index(drop=True)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_parquet(delist_df, out_dir / "a_share_delisted.parquet")

    tmp_csv = out_dir / "a_share_delisted.csv.tmp"
    delist_df.to_csv(tmp_csv, index=False, encoding="utf-8-sig")
    os.replace(tmp_csv, out_dir / "a_share_delisted.csv")
    return delist_df


def build_a_share_catalog(
    output_dir: Path | str = DEFAULT_UNIVERSE_DIR,
    *,
    include_list_date: bool = False,
    include_sw_industry: bool = False,
) -> pd.DataFrame:
    """Build and persist an A-share classification catalog (board, index tier, ST, optional IPO/industry)."""
    base_df = ak.stock_info_a_code_name()
    if base_df is None or base_df.empty:
        raise ValueError("Failed to fetch base A-share list from AkShare")

    s300 = set(get_csi300_tickers())
    s500 = set(get_csi500_tickers())
    s1000 = set(get_csi1000_tickers())
    s2000 = set(get_csi2000_tickers())
    list_dates = get_a_share_listing_dates() if include_list_date else {}
    sw_map = get_sw_industry_map() if include_sw_industry else {}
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

        sw_code, sw_name = sw_map.get(symbol, ("", ""))
        rec: dict[str, object] = {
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
        if include_list_date:
            rec["list_date"] = list_dates.get(symbol, "")
        if include_sw_industry:
            rec["sw_l1_code"] = sw_code
            rec["sw_l1_name"] = sw_name
        records.append(rec)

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
