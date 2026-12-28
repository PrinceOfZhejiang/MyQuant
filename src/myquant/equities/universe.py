"""Asset universe discovery and A-share classification catalog utilities."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import akshare as ak
import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

from myquant.core.signals import ts_shift
from myquant.core.utils import PROJECT_ROOT, save_parquet
from myquant.equities.config import SmallCapMLConfig
from myquant.equities.features import fast_cs_rank, rolling_mean, rolling_std, rolling_sum

DEFAULT_UNIVERSE_DIR = PROJECT_ROOT / "data" / "raw" / "universes"
DEFAULT_HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
}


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

    cols = ["symbol", "code", "name", "exchange", "list_date", "delist_date"]
    delist_df = (
        pd.DataFrame(rows, columns=cols).drop_duplicates(subset=["symbol"]).reset_index(drop=True)
        if rows
        else pd.DataFrame(columns=cols)
    )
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


@dataclass(frozen=True)
class CausalUniverseMasks:
    """Strictly causal daily masks and core liquidity arrays (zero static ST lookahead)."""

    base_liquid: np.ndarray
    smallcap_pool: np.ndarray
    tradable_universe: np.ndarray
    st_causal: np.ndarray
    distress_causal: np.ndarray
    yjyg_landmine: np.ndarray
    limit_up: np.ndarray
    limit_down: np.ndarray
    limit_up_open: np.ndarray
    limit_down_open: np.ndarray
    mv_rank: np.ndarray
    pv_mv: np.ndarray
    amt_20: np.ndarray
    vol_20: np.ndarray
    raw_price_est: np.ndarray | None = None


def estimate_causal_raw_price(
    close_p: np.ndarray,
    *,
    amount: np.ndarray | None = None,
    volume: np.ndarray | None = None,
    traded: np.ndarray | None = None,
    circ_mv: np.ndarray | None = None,
    out_sh: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate causal unadjusted (raw CNY/share) price invariant to future qfq rescaling.

    Priority order:
    1. Daily unadjusted VWAP `amount / volume` on traded sessions (strictly qfq-invariant).
    2. Unadjusted float-cap implied price `val_circ_mv / outstanding_share`.
    3. Strictly causal forward-fill across halted sessions.
    4. Fallback to `close_p` only when neither unadjusted source is available.
    """
    raw_px = np.full(close_p.shape, np.nan, dtype=np.float64)

    if amount is not None and volume is not None:
        amt = np.asarray(amount, dtype=np.float64)
        vol = np.asarray(volume, dtype=np.float64)
        tr = np.ones(close_p.shape, dtype=bool) if traded is None else np.asarray(traded, dtype=bool)
        ok_vwap = tr & np.isfinite(amt) & (amt > 0.0) & np.isfinite(vol) & (vol > 0.0)
        vwap = np.where(ok_vwap, amt / np.where(ok_vwap, vol, 1.0), np.nan)
        sane_vwap = np.isfinite(vwap) & (vwap >= 0.05) & (vwap <= 20_000.0)
        raw_px = np.where(sane_vwap, vwap, raw_px)

    if circ_mv is not None and out_sh is not None:
        cmv = np.asarray(circ_mv, dtype=np.float64)
        osh = np.asarray(out_sh, dtype=np.float64)
        ok_mv = np.isfinite(cmv) & (cmv > 0.0) & np.isfinite(osh) & (osh > 0.0)
        mv_px = np.where(ok_mv, cmv / np.where(ok_mv, osh, 1.0), np.nan)
        sane_mv = np.isfinite(mv_px) & (mv_px >= 0.05) & (mv_px <= 20_000.0)
        raw_px = np.where(np.isfinite(raw_px), raw_px, np.where(sane_mv, mv_px, np.nan))

    if np.any(~np.isfinite(raw_px)):
        raw_px = pd.DataFrame(raw_px).ffill().to_numpy(dtype=np.float64)

    close_f = np.asarray(close_p, dtype=np.float64)
    return np.where(np.isfinite(raw_px) & (raw_px > 0.0), raw_px, close_f)


def build_causal_st_band_mask(
    ret: np.ndarray,
    traded: np.ndarray,
    board: np.ndarray,
    window: int = 60,
) -> np.ndarray:
    """Detect active +/-5% ST price-limit regimes strictly causally on Main Board stocks.

    A Main Board stock is flagged on day t if over the trailing `window` trading days it hit
    the ~5% band (4.70% <= |ret| <= 5.35%) at least twice and never exceeded 5.55% |ret|.

    Note: ChiNext and STAR ST stocks retain +/-20% daily limits and cannot be identified from
    return bands alone; historical backtests rely on `pit_distress_flag` for those boards, while
    live signal generation filters ST names directly.
    """
    is_main = (board == "main")[None, :]
    abs_r = np.where(traded & np.isfinite(ret), np.abs(ret), np.nan)
    hit_5 = ((abs_r >= 0.0470) & (abs_r <= 0.0535)).astype(np.float64)
    gt_55 = (abs_r > 0.0555).astype(np.float64)
    tr_f = traded.astype(np.float64)

    cnt_hit5 = rolling_sum(hit_5, window, min_p=10)
    cnt_gt55 = rolling_sum(gt_55, window, min_p=10)
    cnt_tr = rolling_sum(tr_f, window, min_p=10)

    return is_main & (cnt_tr >= 20.0) & (cnt_hit5 >= 2.0) & (cnt_gt55 < 0.5)


def build_causal_limit_masks(
    open_p: np.ndarray,
    close_p: np.ndarray,
    board: np.ndarray,
    st_causal: np.ndarray,
    dates: pd.DatetimeIndex,
    *,
    traded: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal (limit_up, limit_down, limit_up_open, limit_down_open) masks."""
    prev_c = ts_shift(close_p, 1)
    n_t, n_s = close_p.shape
    is_bse = (board == "bse")[None, :]
    is_star = (board == "star")[None, :]
    is_chinext = (board == "chinext")[None, :]
    chi20_cutoff = pd.Timestamp("2020-08-24", tz=dates.tz)
    after_chi20 = np.asarray(dates >= chi20_cutoff, dtype=bool)[:, None]

    lim = np.full((n_t, n_s), 0.10, dtype=np.float64)
    lim = np.where(is_star | (is_chinext & after_chi20), 0.20, lim)
    lim = np.where(is_bse, 0.30, lim)
    lim = np.where(st_causal, 0.05, lim)

    valid_prev = np.isfinite(prev_c) & (prev_c > 0.0)
    prev_safe = np.where(valid_prev, prev_c, 1.0)
    ret_c = np.where(valid_prev & (close_p > 0.0), close_p / prev_safe - 1.0, np.nan)
    ret_o = np.where(valid_prev & (open_p > 0.0), open_p / prev_safe - 1.0, np.nan)

    tol = lim - 0.004
    lu_c = np.isfinite(ret_c) & (ret_c >= tol)
    ld_c = np.isfinite(ret_c) & (ret_c <= -tol)
    luo_c = np.isfinite(ret_o) & (ret_o >= tol)
    ldo_c = np.isfinite(ret_o) & (ret_o <= -tol)
    if traded is not None:
        tr = traded.astype(bool)
        lu_c = lu_c & tr
        ld_c = ld_c & tr
        luo_c = luo_c & tr
        ldo_c = ldo_c & tr
    return lu_c, ld_c, luo_c, ldo_c


def build_causal_liquid_universe(
    panel_data: dict[str, np.ndarray],
    hetero_data: dict[str, np.ndarray],
    hetero_extra_data: dict[str, np.ndarray],
    dates: pd.DatetimeIndex,
    cfg: SmallCapMLConfig,
) -> CausalUniverseMasks:
    """Build 100% causal clean liquid small-cap masks without using any static ST flags."""
    open_p = panel_data["open"].astype(np.float64)
    close_p = panel_data["close"].astype(np.float64)
    ret = panel_data["returns"].astype(np.float64)
    traded = panel_data["traded"].astype(bool)
    elig = panel_data["eligible"].astype(bool)
    board = panel_data["board"]
    ipo = panel_data["days_since_ipo"].astype(np.float64)
    circ_mv = panel_data["val_circ_mv"].astype(np.float64)
    out_sh = panel_data["outstanding_share"].astype(np.float64)
    amt_arr = panel_data["amount"].astype(np.float64)
    vol_arr = panel_data["volume"].astype(np.float64) if "volume" in panel_data else None

    raw_price_est = estimate_causal_raw_price(
        close_p,
        amount=amt_arr,
        volume=vol_arr,
        traded=traded,
        circ_mv=circ_mv,
        out_sh=out_sh,
    )
    use_raw_px = bool(getattr(cfg, "use_raw_price_proxy", True))
    price_for_filter = raw_price_est if use_raw_px else close_p

    pv_mv = np.where(
        np.isfinite(circ_mv) & (circ_mv > 0.0),
        circ_mv,
        np.where((price_for_filter > 0.0) & (out_sh > 0.0), price_for_filter * out_sh, np.nan),
    )
    amt_20 = rolling_mean(np.where(traded, amt_arr, np.nan), 20, min_p=10)
    vol_20 = rolling_std(np.where(traded, ret, np.nan), 20, min_p=10)

    st_causal = build_causal_st_band_mask(ret, traded, board, window=cfg.st_band_window)
    distress_causal = hetero_extra_data["pit_distress_flag"].astype(np.float32) > 0.5
    yjyg_lm = hetero_data["yjyg_neg_landmine"].astype(np.float32) > 0.5
    lu_c, ld_c, luo_c, ldo_c = build_causal_limit_masks(
        open_p, close_p, board, st_causal, dates, traded=traded
    )

    base_liquid = (
        elig
        & traded
        & (~st_causal)
        & (~distress_causal)
        & (ipo >= float(cfg.min_ipo_days))
        & (board != "bse")[None, :]
        & np.isfinite(pv_mv)
        & (pv_mv > 0.0)
        & (amt_20 >= cfg.min_amt_20d)
        & (price_for_filter >= cfg.min_close)
    )
    mv_rank = fast_cs_rank(pv_mv, mask=base_liquid, pct=True)
    smallcap_pool = base_liquid & (mv_rank <= cfg.smallcap_mv_pct)

    lu_sum_5 = rolling_sum((base_liquid & lu_c).astype(np.float64), 5, min_p=1)
    tradable_universe = smallcap_pool & (lu_sum_5 < float(cfg.max_recent_limit_ups_5d)) & (~lu_c)
    if cfg.exclude_yjyg_landmine:
        tradable_universe = tradable_universe & (~yjyg_lm)

    return CausalUniverseMasks(
        base_liquid=base_liquid,
        smallcap_pool=smallcap_pool,
        tradable_universe=tradable_universe,
        st_causal=st_causal,
        distress_causal=distress_causal,
        yjyg_landmine=yjyg_lm,
        limit_up=lu_c,
        limit_down=ld_c,
        limit_up_open=luo_c,
        limit_down_open=ldo_c,
        mv_rank=mv_rank,
        pv_mv=pv_mv,
        amt_20=amt_20,
        vol_20=vol_20,
        raw_price_est=raw_price_est,
    )
