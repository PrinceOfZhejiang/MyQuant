"""Survivorship-bias-free China A-share convertible bond data fetcher and panel builder.

Uses overseas/Kaggle-safe public endpoints:
- Master catalog (active + redeemed/matured/delisted): EastMoney datacenter
  `RPT_BOND_CB_LIST` (explicitly omitting `quoteColumns` to avoid push2).
- Historical daily valuation & pure bond floor: EastMoney datacenter
  `RPTA_WEB_KZZ_LS` (conversion value, pure bond value, premium, remaining face value).
- Historical daily OHLCV & turnover: Tencent (`ak.stock_zh_a_hist_tx`) with Sina fallback.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import time
from typing import Any

import akshare as ak
import numpy as np
import pandas as pd
import requests

from myquant.core.utils import PROJECT_ROOT, ensure_utc
from myquant.equities.universe import DEFAULT_HTTP_HEADERS, format_a_share_symbol

DEFAULT_CB_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "convertibles"
DEFAULT_CB_CACHE_DIR = PROJECT_ROOT / "data" / "raw" / "convertibles" / "daily"
DEFAULT_CB_PANEL_FILENAME = "cb_research_panel_2018_2026.npz"
DEFAULT_CB_CATALOG_FILENAME = "cb_catalog.csv"

CB_LIST_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
CB_VALUE_HIST_URL = "https://datacenter-web.eastmoney.com/api/data/get"
CB_VALUE_HIST_TOKEN = "894050c76af8597a853f5b408b759f5d"
CB_TX_KLINE_URL = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get"

_THREAD_LOCAL = threading.local()


def _get_http_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update(DEFAULT_HTTP_HEADERS)
        _THREAD_LOCAL.session = sess
    return sess

# SSE/SZSE adopted +/-20% daily price limits for convertible bonds on 2022-08-01
# (after the first 5 trading days of listing).
CB_PRICE_LIMIT_REGIME_DATE = pd.Timestamp("2022-08-01", tz="UTC")

RATING_SCORE_MAP: dict[str, float] = {
    "AAA": 7.0,
    "AA+": 6.0,
    "AA": 5.0,
    "AA-": 4.0,
    "A+": 3.0,
    "A": 2.0,
    "A-": 1.5,
    "BBB+": 1.0,
    "BBB": 0.75,
    "BBB-": 0.5,
    "BB+": 0.25,
    "BB": 0.2,
    "BB-": 0.15,
    "B+": 0.1,
    "B": 0.05,
    "CCC": 0.02,
    "CC": 0.01,
    "C": 0.01,
}


def format_cb_secucode(bond_code: str, raw_secucode: str | None = None) -> str:
    """Return canonical convertible bond symbol CODE.SH or CODE.SZ."""
    if raw_secucode and "." in str(raw_secucode):
        code, exch = str(raw_secucode).strip().split(".", 1)
        return f"{code}.{exch.upper()}"
    c = str(bond_code).strip()
    exch = "SH" if c.startswith(("11", "13")) else "SZ"
    return f"{c}.{exch}"


def cb_secucode_to_tx_symbol(secucode: str) -> str:
    """Convert canonical CODE.SH/CODE.SZ symbol into Tencent prefix format (sh/sz)."""
    code, exch = secucode.strip().split(".", 1)
    return f"{exch.lower()}{code}"


def parse_rating_score(raw_rating: Any) -> float:
    """Convert China domestic credit rating label into a monotonic numeric tier."""
    if raw_rating is None or (isinstance(raw_rating, float) and np.isnan(raw_rating)):
        return 0.0
    label = str(raw_rating).strip().upper()
    return float(RATING_SCORE_MAP.get(label, 0.0))


def _parse_iso_date(raw: Any) -> str:
    """Normalize EastMoney date strings into YYYY-MM-DD or empty string."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return ""
    s = str(raw).strip()
    if not s or s.lower() in {"none", "nan", "nat"}:
        return ""
    return s[:10]


def _request_json_with_retry(
    url: str,
    params: dict[str, Any],
    *,
    timeout: float = 20.0,
    max_retries: int = 3,
    backoff_sec: float = 0.8,
) -> dict[str, Any]:
    """Perform HTTP GET returning parsed JSON with bounded retries."""
    last_exc: Exception | None = None
    sess = _get_http_session()
    for attempt in range(max_retries):
        try:
            resp = sess.get(url, params=params, timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
            if isinstance(payload, dict):
                return payload
            raise ValueError(f"Unexpected non-dict JSON payload from {url}")
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < max_retries:
                time.sleep(backoff_sec * (attempt + 1))
    raise RuntimeError(f"Request failed after {max_retries} attempts for {url}: {last_exc}") from last_exc


def fetch_cb_master_catalog(
    *,
    start_date: str = "2017-01-01",
    end_date: str | None = None,
    timeout: float = 25.0,
) -> pd.DataFrame:
    """Fetch complete historical + active China A-share CB master catalog (zero survivorship bias).

    Queries EastMoney `RPT_BOND_CB_LIST` without `quoteColumns` so it works cleanly
    from overseas/Kaggle networks and includes all redeemed, matured, and delisted bonds.
    """
    rows: list[dict[str, Any]] = []
    page = 1
    total_pages = 1
    while page <= total_pages:
        params = {
            "sortColumns": "LISTING_DATE",
            "sortTypes": "-1",
            "pageSize": "500",
            "pageNumber": str(page),
            "reportName": "RPT_BOND_CB_LIST",
            "columns": "ALL",
            "source": "WEB",
            "client": "WEB",
        }
        payload = _request_json_with_retry(CB_LIST_URL, params, timeout=timeout)
        result = payload.get("result") or {}
        total_pages = int(result.get("pages") or 1)
        data = result.get("data") or []
        if not data:
            break
        rows.extend(data)
        page += 1

    if not rows:
        raise RuntimeError("Empty convertible bond catalog returned by EastMoney RPT_BOND_CB_LIST")

    start_cut = pd.Timestamp(start_date).strftime("%Y-%m-%d")
    end_cut = pd.Timestamp(end_date).strftime("%Y-%m-%d") if end_date else None

    records: list[dict[str, Any]] = []
    seen_codes: set[str] = set()
    for item in rows:
        bond_code = str(item.get("SECURITY_CODE") or "").strip()
        if not bond_code or len(bond_code) != 6 or bond_code in seen_codes:
            continue
        # Only standard SSE/SZSE exchange-traded convertible bonds (11xxxx SH, 12xxxx SZ)
        if not bond_code.startswith(("11", "12")):
            continue
        listing_date = _parse_iso_date(item.get("LISTING_DATE"))
        if not listing_date:
            continue
        if end_cut and listing_date > end_cut:
            continue

        today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        delist_date = _parse_iso_date(item.get("DELIST_DATE"))
        if not delist_date:
            cease_date = _parse_iso_date(item.get("CEASE_DATE"))
            if cease_date and cease_date <= today_str:
                delist_date = cease_date
        if delist_date and delist_date < start_cut:
            continue

        secucode = format_cb_secucode(bond_code, item.get("SECUCODE"))
        stock_code = str(item.get("CONVERT_STOCK_CODE") or "").strip()
        stock_secucode = format_a_share_symbol(stock_code) if len(stock_code) == 6 else ""

        raw_scale = item.get("ACTUAL_ISSUE_SCALE")
        try:
            issue_scale_yi = float(raw_scale) if raw_scale is not None else np.nan
        except (TypeError, ValueError):
            issue_scale_yi = np.nan

        rating = str(item.get("RATING") or "").strip().upper()
        records.append(
            {
                "bond_code": bond_code,
                "secucode": secucode,
                "tx_symbol": cb_secucode_to_tx_symbol(secucode),
                "bond_name": str(item.get("SECURITY_NAME_ABBR") or "").strip(),
                "stock_code": stock_code,
                "stock_secucode": stock_secucode,
                "issue_scale_yi": issue_scale_yi,
                "listing_date": listing_date,
                "delist_date": delist_date,
                "expire_date": _parse_iso_date(item.get("EXPIRE_DATE")),
                "transfer_start_date": _parse_iso_date(item.get("TRANSFER_START_DATE")),
                "notice_redeem_date": _parse_iso_date(item.get("NOTICE_DATE_SH")),
                "execute_redeem_date": _parse_iso_date(item.get("EXECUTE_START_DATESH")),
                "is_redeem": str(item.get("IS_REDEEM") or "").strip(),
                "rating": rating,
                "rating_score": parse_rating_score(rating),
            }
        )
        seen_codes.add(bond_code)

    df = pd.DataFrame(records)
    if df.empty:
        return df
    return df.sort_values(["listing_date", "secucode"]).reset_index(drop=True)


def fetch_cb_value_history(
    bond_code: str,
    *,
    timeout: float = 20.0,
) -> pd.DataFrame:
    """Fetch daily historical conversion value, pure bond value, and remaining face value."""
    params = {
        "type": "RPTA_WEB_KZZ_LS",
        "sty": "ALL",
        "token": CB_VALUE_HIST_TOKEN,
        "st": "date",
        "sr": "1",
        "source": "WEB",
        "filter": f'(zcode="{bond_code}")',
        "p": "1",
        "ps": "8000",
    }
    payload = _request_json_with_retry(CB_VALUE_HIST_URL, params, timeout=timeout)
    data = (payload.get("result") or {}).get("data") or []
    if not data:
        return pd.DataFrame(
            columns=[
                "date",
                "val_close",
                "conv_value",
                "pure_bond_value",
                "swap_premium_pct_raw",
                "pure_bond_premium_pct_raw",
                "syfe_rmb",
                "conv_price",
                "unconverted_pct",
            ]
        )

    df = pd.DataFrame(data)
    out = pd.DataFrame()
    out["date"] = pd.to_datetime(df.get("DATE"), errors="coerce").dt.strftime("%Y-%m-%d")
    out["val_close"] = pd.to_numeric(df.get("FCLOSE"), errors="coerce")
    out["conv_value"] = pd.to_numeric(df.get("SWAPVALUE"), errors="coerce")
    out["pure_bond_value"] = pd.to_numeric(df.get("PUREBONDVALUE"), errors="coerce")
    out["swap_premium_pct_raw"] = pd.to_numeric(df.get("SWAPOR"), errors="coerce")
    out["pure_bond_premium_pct_raw"] = pd.to_numeric(df.get("PUREBONDOR"), errors="coerce")
    out["syfe_rmb"] = pd.to_numeric(df.get("SYFE"), errors="coerce")
    out["conv_price"] = pd.to_numeric(df.get("SWAPPRICE"), errors="coerce")
    out["unconverted_pct"] = pd.to_numeric(df.get("USWAPTRATE"), errors="coerce")
    out = out.dropna(subset=["date"]).drop_duplicates(subset=["date"], keep="last")
    return out.sort_values("date").reset_index(drop=True)


def fetch_cb_ohlcv_tencent(
    tx_symbol: str,
    *,
    start_date: str = "2017-01-01",
    end_date: str | None = None,
    listing_date: str | None = None,
    delist_date: str | None = None,
    max_retries: int = 3,
    timeout: float = 15.0,
) -> pd.DataFrame:
    """Fetch daily historical OHLCV + amount + turnover for active or delisted CB via Tencent.

    Queries Tencent's kline endpoint directly in 2-year chunks bounded tightly to the bond's
    known active lifespan (`[max(start_date, listing_date), min(end_date, delist_date)]`),
    producing zero per-bond tqdm console output and avoiding wasted out-of-range HTTP calls.
    """
    os.environ.setdefault("TQDM_DISABLE", "1")
    eff_start = pd.Timestamp(start_date)
    if listing_date:
        try:
            eff_start = max(eff_start, pd.Timestamp(listing_date) - pd.Timedelta(days=5))
        except Exception:
            pass
    eff_end = pd.Timestamp(end_date) if end_date else pd.Timestamp(datetime.now(timezone.utc).date())
    if delist_date:
        try:
            eff_end = min(eff_end, pd.Timestamp(delist_date) + pd.Timedelta(days=5))
        except Exception:
            pass

    if eff_start > eff_end:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume_raw", "amount", "turnover"])

    sess = _get_http_session()
    start_iso = eff_start.strftime("%Y-%m-%d")
    end_iso = eff_end.strftime("%Y-%m-%d")
    raw_rows: list[list[Any]] = []

    for year in range(eff_start.year, eff_end.year + 1, 2):
        params = {
            "_var": f"kline_day{year}",
            "param": f"{tx_symbol},day,{year}-01-01,{year + 1}-12-31,640,",
            "r": "0.8205512681390605",
        }
        chunk_rows: list[list[Any]] = []
        for attempt in range(max_retries):
            try:
                resp = sess.get(CB_TX_KLINE_URL, params=params, timeout=timeout)
                resp.raise_for_status()
                text = resp.text
                eq_idx = text.find("={")
                if eq_idx < 0:
                    break
                payload = json.loads(text[eq_idx + 1 :])
                sym_data = (payload.get("data") or {}).get(tx_symbol) or {}
                day_list = sym_data.get("day") or sym_data.get("qfqday") or sym_data.get("hfqday") or []
                if isinstance(day_list, list):
                    chunk_rows = day_list
                break
            except Exception:
                if attempt + 1 < max_retries:
                    time.sleep(0.4 * (attempt + 1))
        if chunk_rows:
            raw_rows.extend(chunk_rows)

    if not raw_rows:
        # Secondary fallback: Sina daily CB endpoint (no turnover field, amount estimated from volume)
        try:
            sina = ak.bond_cb_daily_sina(symbol=tx_symbol)
            if sina is not None and not sina.empty:
                out = pd.DataFrame()
                out["date"] = pd.to_datetime(sina["date"], errors="coerce").dt.strftime("%Y-%m-%d")
                out["open"] = pd.to_numeric(sina["open"], errors="coerce")
                out["high"] = pd.to_numeric(sina["high"], errors="coerce")
                out["low"] = pd.to_numeric(sina["low"], errors="coerce")
                out["close"] = pd.to_numeric(sina["close"], errors="coerce")
                vol = pd.to_numeric(sina["volume"], errors="coerce")
                out["volume_raw"] = vol
                out["amount"] = vol * out["close"]
                out["turnover"] = np.nan
                out = out.dropna(subset=["date", "close"]).drop_duplicates(subset=["date"], keep="last")
                out = out[(out["date"] >= start_iso) & (out["date"] <= end_iso)]
                return out.sort_values("date").reset_index(drop=True)
        except Exception:
            pass
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume_raw", "amount", "turnover"])

    # Tencent kline layout: [0:date, 1:open, 2:close, 3:high, 4:low, 5:vol, 6:misc, 7:turnover_pct, 8:amount_wan]
    parsed = [r[:9] if len(r) >= 9 else (list(r) + [None] * (9 - len(r))) for r in raw_rows]
    df = pd.DataFrame(parsed)
    out = pd.DataFrame()
    out["date"] = pd.to_datetime(df[0], errors="coerce").dt.strftime("%Y-%m-%d")
    out["open"] = pd.to_numeric(df[1], errors="coerce")
    out["close"] = pd.to_numeric(df[2], errors="coerce")
    out["high"] = pd.to_numeric(df[3], errors="coerce")
    out["low"] = pd.to_numeric(df[4], errors="coerce")
    out["volume_raw"] = pd.to_numeric(df[5], errors="coerce") * 100.0
    # Tencent turnover is in percent -> fraction; amount is in 10k RMB -> exact RMB
    out["turnover"] = pd.to_numeric(df[7], errors="coerce") / 100.0
    out["amount"] = pd.to_numeric(df[8], errors="coerce") * 10000.0
    out = out.dropna(subset=["date", "close"]).drop_duplicates(subset=["date"], keep="last")
    out = out[(out["date"] >= start_iso) & (out["date"] <= end_iso)]
    return out.sort_values("date").reset_index(drop=True)


def normalize_cb_bond_series(
    ohlcv_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    issue_scale_yi: float = np.nan,
) -> pd.DataFrame:
    """Merge and causally normalize one convertible bond's daily OHLCV, valuation, and remaining scale.

    Key unit calibrations verified on live SSE/SZSE data:
    - Tencent `amount` is exact RMB notional; `bond_volume = amount / close` yields exact
      number of bonds (face value 100 RMB each), matching `lot_size=10` (1 hand = 10 bonds).
    - Point-in-time remaining face value (`rem_face_rmb`) is strictly causal:
      1) EastMoney `SYFE` when populated (> 0, standard for SZSE bonds).
      2) `issue_scale_rmb * unconverted_pct / 100` when `USWAPTRATE` is populated.
      3) Causal rolling-median of `(amount / turnover) / (close / 100)` when `turnover >= 0.002`
         (caps rounding jitter and works identically for SSE bonds where `SYFE` is missing).
      4) Monotonic non-increasing envelope (remaining CB face value cannot exceed initial issue
         scale and cannot grow over time) with causal forward-fill fallback to `issue_scale_rmb`.
    """
    if ohlcv_df is None or ohlcv_df.empty:
        return pd.DataFrame()

    df = ohlcv_df.copy().sort_values("date").reset_index(drop=True)
    if val_df is not None and not val_df.empty:
        v = val_df.sort_values("date").drop_duplicates(subset=["date"], keep="last")
        df = df.merge(v, on="date", how="left")
    else:
        for col in (
            "val_close",
            "conv_value",
            "pure_bond_value",
            "swap_premium_pct_raw",
            "pure_bond_premium_pct_raw",
            "syfe_rmb",
            "conv_price",
            "unconverted_pct",
        ):
            df[col] = np.nan

    close = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=np.float64)
    open_p = pd.to_numeric(df["open"], errors="coerce").to_numpy(dtype=np.float64)
    high = pd.to_numeric(df["high"], errors="coerce").to_numpy(dtype=np.float64)
    low = pd.to_numeric(df["low"], errors="coerce").to_numpy(dtype=np.float64)
    amount = pd.to_numeric(df["amount"], errors="coerce").to_numpy(dtype=np.float64)
    turnover = pd.to_numeric(df["turnover"], errors="coerce").to_numpy(dtype=np.float64)

    # Guard degenerate OHLC bars
    valid_close = np.isfinite(close) & (close > 0.0)
    open_p = np.where(np.isfinite(open_p) & (open_p > 0.0), open_p, close)
    high = np.where(np.isfinite(high) & (high > 0.0), np.maximum(high, np.maximum(open_p, close)), np.maximum(open_p, close))
    low = np.where(np.isfinite(low) & (low > 0.0), np.minimum(low, np.minimum(open_p, close)), np.minimum(open_p, close))
    amount = np.where(np.isfinite(amount) & (amount >= 0.0), amount, 0.0)
    bond_volume = np.where(valid_close & (amount > 0.0), amount / close, 0.0)

    # Strictly causal forward-fill for valuation fields (bounded window prevents stale leakage)
    conv_value = pd.Series(df["conv_value"], dtype=np.float64).ffill(limit=3).to_numpy(dtype=np.float64)
    pure_bond_value = pd.Series(df["pure_bond_value"], dtype=np.float64).ffill(limit=5).to_numpy(dtype=np.float64)
    conv_price = pd.Series(df["conv_price"], dtype=np.float64).ffill(limit=10).to_numpy(dtype=np.float64)

    raw_swap_prem = pd.to_numeric(df["swap_premium_pct_raw"], errors="coerce").to_numpy(dtype=np.float64)
    raw_pure_prem = pd.to_numeric(df["pure_bond_premium_pct_raw"], errors="coerce").to_numpy(dtype=np.float64)

    conv_premium_pct = np.where(
        valid_close & np.isfinite(conv_value) & (conv_value > 1e-6),
        (close / conv_value - 1.0) * 100.0,
        raw_swap_prem,
    )
    pure_bond_premium_pct = np.where(
        valid_close & np.isfinite(pure_bond_value) & (pure_bond_value > 1e-6),
        (close / pure_bond_value - 1.0) * 100.0,
        raw_pure_prem,
    )

    # Point-in-time remaining face value (RMB)
    issue_rmb = float(issue_scale_yi) * 1e8 if (np.isfinite(issue_scale_yi) and issue_scale_yi > 0.0) else np.nan
    syfe = pd.to_numeric(df["syfe_rmb"], errors="coerce").to_numpy(dtype=np.float64)
    syfe = np.where(np.isfinite(syfe) & (syfe > 1e5), syfe, np.nan)

    unconv_pct = pd.to_numeric(df["unconverted_pct"], errors="coerce").to_numpy(dtype=np.float64)
    rem_from_unconv = np.where(
        np.isfinite(issue_rmb) & np.isfinite(unconv_pct) & (unconv_pct > 0.0) & (unconv_pct <= 105.0),
        issue_rmb * (unconv_pct / 100.0),
        np.nan,
    )

    # Tencent amount/turnover recovers exact PIT remaining market value -> divide by (close/100) for face value
    valid_tx_to = valid_close & (amount > 0.0) & np.isfinite(turnover) & (turnover >= 0.002) & (turnover <= 20.0)
    safe_to = np.where(valid_tx_to, turnover, 1.0)
    safe_close = np.where(valid_tx_to, close, 100.0)
    raw_tx_face = np.where(valid_tx_to, (amount / safe_to) / (safe_close / 100.0), np.nan)
    if np.isfinite(issue_rmb):
        raw_tx_face = np.where(
            np.isfinite(raw_tx_face) & (raw_tx_face > 1e5) & (raw_tx_face <= issue_rmb * 1.15),
            np.minimum(raw_tx_face, issue_rmb),
            np.nan,
        )
    else:
        raw_tx_face = np.where(np.isfinite(raw_tx_face) & (raw_tx_face > 1e5), raw_tx_face, np.nan)

    # Smooth 5-day causal rolling median on Tencent implied face value to remove 4-decimal turnover quantization noise
    tx_face_smooth = pd.Series(raw_tx_face, dtype=np.float64).rolling(5, min_periods=1).median().to_numpy(dtype=np.float64)

    rem_face = np.where(np.isfinite(syfe), syfe, np.where(np.isfinite(rem_from_unconv), rem_from_unconv, tx_face_smooth))
    rem_face_s = pd.Series(rem_face, dtype=np.float64).ffill()
    if np.isfinite(issue_rmb):
        rem_face_s = rem_face_s.fillna(issue_rmb).clip(lower=1e5, upper=issue_rmb * 1.02)
    rem_face_arr = rem_face_s.to_numpy(dtype=np.float64)
    # Enforce causal non-increasing remaining face value envelope (a CB's face value cannot grow after issuance)
    rem_face_mono = np.full_like(rem_face_arr, np.nan)
    running_min = np.inf
    for i in range(len(rem_face_arr)):
        v = rem_face_arr[i]
        if np.isfinite(v):
            if v < running_min:
                running_min = v
            rem_face_mono[i] = running_min
    rem_mv_rmb = np.where(valid_close & np.isfinite(rem_face_mono), rem_face_mono * (close / 100.0), np.nan)

    # Recompute clean turnover_rate when Tencent turnover is missing
    clean_turnover = np.where(
        np.isfinite(turnover) & (turnover >= 0.0),
        turnover,
        np.where(np.isfinite(rem_mv_rmb) & (rem_mv_rmb > 1e5), amount / rem_mv_rmb, np.nan),
    )

    out = pd.DataFrame(
        {
            "date": df["date"].astype(str),
            "open": open_p,
            "high": high,
            "low": low,
            "close": close,
            "volume": bond_volume,
            "amount": amount,
            "turnover_rate": clean_turnover,
            "conv_value": conv_value,
            "pure_bond_value": pure_bond_value,
            "conv_premium_pct": conv_premium_pct,
            "pure_bond_premium_pct": pure_bond_premium_pct,
            "conv_price": conv_price,
            "rem_face_rmb": rem_face_mono,
            "rem_mv_rmb": rem_mv_rmb,
        }
    )
    out = out[valid_close].reset_index(drop=True)
    return out


def fetch_or_load_single_cb(
    row: dict[str, Any],
    *,
    start_date: str,
    end_date: str | None,
    cache_dir: Path | None = None,
    force_refresh: bool = False,
) -> tuple[str, pd.DataFrame]:
    """Fetch (or load cached) normalized daily DataFrame for a single convertible bond."""
    secucode = str(row["secucode"])
    cache_path = (cache_dir / f"{secucode}.parquet") if cache_dir is not None else None
    if cache_path is not None and cache_path.exists() and not force_refresh:
        try:
            cached = pd.read_parquet(cache_path)
            if not cached.empty:
                return secucode, cached
        except Exception:
            pass

    ohlcv = fetch_cb_ohlcv_tencent(
        str(row["tx_symbol"]),
        start_date=start_date,
        end_date=end_date,
        listing_date=str(row.get("listing_date") or "") or None,
        delist_date=str(row.get("delist_date") or "") or None,
    )
    if ohlcv.empty:
        return secucode, pd.DataFrame()
    val_df = fetch_cb_value_history(str(row["bond_code"]))
    norm = normalize_cb_bond_series(ohlcv, val_df, issue_scale_yi=float(row.get("issue_scale_yi", np.nan)))
    if cache_path is not None and not norm.empty:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        norm.to_parquet(cache_path, index=False)
    return secucode, norm


def build_cb_panel_arrays(
    catalog_df: pd.DataFrame,
    bond_dfs: dict[str, pd.DataFrame],
    *,
    start_date: str = "2017-01-01",
    end_date: str | None = None,
) -> dict[str, np.ndarray]:
    """Assemble aligned (T, N) survivorship-bias-free convertible bond panel arrays."""
    if catalog_df.empty or not bond_dfs:
        raise ValueError("Cannot build convertible bond panel from empty catalog or bond_dfs")

    start_ts = pd.Timestamp(ensure_utc(start_date)).normalize()
    end_ts = pd.Timestamp(ensure_utc(end_date)).normalize() if end_date else None

    valid_rows: list[dict[str, Any]] = []
    cleaned_dfs: dict[str, pd.DataFrame] = {}
    date_union: set[pd.Timestamp] = set()

    for _, r in catalog_df.iterrows():
        sec = str(r["secucode"])
        df = bond_dfs.get(sec)
        if df is None or df.empty:
            continue
        dt = pd.to_datetime(df["date"], utc=True).dt.normalize()
        mask = dt >= start_ts
        if end_ts is not None:
            mask &= dt <= end_ts
        sub = df.loc[mask].copy()
        if sub.empty:
            continue
        sub_dates = dt.loc[mask]
        sub.index = pd.DatetimeIndex(sub_dates, name="datetime").as_unit("ns")
        sub = sub[~sub.index.duplicated(keep="last")].sort_index()
        cleaned_dfs[sec] = sub
        valid_rows.append(r.to_dict())
        date_union.update(sub.index)

    if not valid_rows or not date_union:
        raise ValueError("No valid convertible bond observations within requested date window")

    all_dates = pd.DatetimeIndex(sorted(date_union), name="datetime").as_unit("ns")
    n_t = len(all_dates)
    n_s = len(valid_rows)
    date_to_idx = {ts: i for i, ts in enumerate(all_dates)}

    open_p = np.full((n_t, n_s), np.nan, dtype=np.float32)
    high_p = np.full((n_t, n_s), np.nan, dtype=np.float32)
    low_p = np.full((n_t, n_s), np.nan, dtype=np.float32)
    close_p = np.full((n_t, n_s), np.nan, dtype=np.float32)
    volume = np.zeros((n_t, n_s), dtype=np.float32)
    amount = np.zeros((n_t, n_s), dtype=np.float32)
    returns = np.zeros((n_t, n_s), dtype=np.float32)
    volatility = np.full((n_t, n_s), np.nan, dtype=np.float32)
    turnover_rate = np.full((n_t, n_s), np.nan, dtype=np.float32)
    traded = np.zeros((n_t, n_s), dtype=bool)
    eligible = np.zeros((n_t, n_s), dtype=bool)
    limit_up = np.zeros((n_t, n_s), dtype=bool)
    limit_down = np.zeros((n_t, n_s), dtype=bool)
    limit_up_open = np.zeros((n_t, n_s), dtype=bool)
    limit_down_open = np.zeros((n_t, n_s), dtype=bool)

    conv_value = np.full((n_t, n_s), np.nan, dtype=np.float32)
    pure_bond_value = np.full((n_t, n_s), np.nan, dtype=np.float32)
    conv_premium_pct = np.full((n_t, n_s), np.nan, dtype=np.float32)
    pure_bond_premium_pct = np.full((n_t, n_s), np.nan, dtype=np.float32)
    conv_price = np.full((n_t, n_s), np.nan, dtype=np.float32)
    rem_face_rmb = np.full((n_t, n_s), np.nan, dtype=np.float32)
    rem_mv_rmb = np.full((n_t, n_s), np.nan, dtype=np.float32)
    days_listed = np.full((n_t, n_s), -1.0, dtype=np.float32)
    years_to_maturity = np.full((n_t, n_s), np.nan, dtype=np.float32)
    notice_redeem_announced = np.zeros((n_t, n_s), dtype=bool)

    symbols: list[str] = []
    bond_codes: list[str] = []
    bond_names: list[str] = []
    stock_symbols: list[str] = []
    rating_score = np.zeros(n_s, dtype=np.float32)
    issue_scale_yi = np.full(n_s, np.nan, dtype=np.float32)
    listing_ns = np.full(n_s, -1, dtype=np.int64)
    delist_ns = np.full(n_s, -1, dtype=np.int64)
    expire_ns = np.full(n_s, -1, dtype=np.int64)
    notice_ns = np.full(n_s, -1, dtype=np.int64)

    dates_ns_arr = all_dates.asi8.astype(np.int64)
    post_20pct_regime = np.asarray(all_dates >= CB_PRICE_LIMIT_REGIME_DATE, dtype=bool)

    def _str_to_ns(s: str) -> int:
        if not s:
            return -1
        try:
            return int(pd.Timestamp(ensure_utc(s)).normalize().as_unit("ns").value)
        except Exception:
            return -1

    for j, row in enumerate(valid_rows):
        sec = str(row["secucode"])
        sub = cleaned_dfs[sec]
        symbols.append(sec)
        bond_codes.append(str(row["bond_code"]))
        bond_names.append(str(row.get("bond_name") or ""))
        stock_symbols.append(str(row.get("stock_secucode") or ""))
        rating_score[j] = float(row.get("rating_score", 0.0) or 0.0)
        sc_yi = row.get("issue_scale_yi", np.nan)
        issue_scale_yi[j] = float(sc_yi) if (sc_yi is not None and np.isfinite(sc_yi)) else np.nan

        l_ns = _str_to_ns(str(row.get("listing_date") or ""))
        d_ns = _str_to_ns(str(row.get("delist_date") or ""))
        e_ns = _str_to_ns(str(row.get("expire_date") or ""))
        n_ns = _str_to_ns(str(row.get("notice_redeem_date") or ""))
        listing_ns[j] = l_ns
        delist_ns[j] = d_ns
        expire_ns[j] = e_ns
        notice_ns[j] = n_ns

        idxs = np.fromiter((date_to_idx[ts] for ts in sub.index), dtype=np.int64, count=len(sub))
        c_vals = sub["close"].to_numpy(dtype=np.float64)
        o_vals = sub["open"].to_numpy(dtype=np.float64)
        h_vals = sub["high"].to_numpy(dtype=np.float64)
        l_vals = sub["low"].to_numpy(dtype=np.float64)
        v_vals = sub["volume"].to_numpy(dtype=np.float64)
        a_vals = sub["amount"].to_numpy(dtype=np.float64)

        open_p[idxs, j] = o_vals.astype(np.float32)
        high_p[idxs, j] = h_vals.astype(np.float32)
        low_p[idxs, j] = l_vals.astype(np.float32)
        close_p[idxs, j] = c_vals.astype(np.float32)
        volume[idxs, j] = v_vals.astype(np.float32)
        amount[idxs, j] = a_vals.astype(np.float32)
        turnover_rate[idxs, j] = sub["turnover_rate"].to_numpy(dtype=np.float32)
        conv_value[idxs, j] = sub["conv_value"].to_numpy(dtype=np.float32)
        pure_bond_value[idxs, j] = sub["pure_bond_value"].to_numpy(dtype=np.float32)
        conv_premium_pct[idxs, j] = sub["conv_premium_pct"].to_numpy(dtype=np.float32)
        pure_bond_premium_pct[idxs, j] = sub["pure_bond_premium_pct"].to_numpy(dtype=np.float32)
        conv_price[idxs, j] = sub["conv_price"].to_numpy(dtype=np.float32)
        rem_face_rmb[idxs, j] = sub["rem_face_rmb"].to_numpy(dtype=np.float32)
        rem_mv_rmb[idxs, j] = sub["rem_mv_rmb"].to_numpy(dtype=np.float32)

        is_tr = (a_vals > 0.0) & np.isfinite(c_vals) & (c_vals > 0.0)
        traded[idxs, j] = is_tr
        eligible[idxs, j] = is_tr

        # Active-bar returns & rolling 30d volatility (avoids halt/delist distortion)
        bar_ret = np.zeros(len(c_vals), dtype=np.float64)
        if len(c_vals) > 1:
            bar_ret[1:] = c_vals[1:] / np.maximum(c_vals[:-1], 1e-8) - 1.0
        returns[idxs, j] = bar_ret.astype(np.float32)
        bar_vol = (
            pd.Series(bar_ret)
            .rolling(30, min_periods=5)
            .std()
            .fillna(0.01)
            .clip(lower=1e-4)
            .to_numpy(dtype=np.float32)
        )
        volatility[idxs, j] = bar_vol

        # Days listed (trading bars since listing; exact calendar offset if listed before panel start)
        if l_ns > 0:
            cal_days = (dates_ns_arr - l_ns) / (86400.0 * 1e9)
            days_listed[:, j] = np.where(cal_days >= 0.0, cal_days, -1.0).astype(np.float32)
        else:
            days_listed[idxs, j] = np.arange(len(idxs), dtype=np.float32)

        if e_ns > 0:
            rem_years = (e_ns - dates_ns_arr) / (365.25 * 86400.0 * 1e9)
            years_to_maturity[:, j] = rem_years.astype(np.float32)

        # Strictly causal forced-redemption flag: active on/after public announcement date
        if n_ns > 0:
            notice_redeem_announced[:, j] = dates_ns_arr >= n_ns

        # Authentic China CB price limit detection (+/-20% post 2022-08-01 and after first 5 trading days)
        if len(idxs) > 1:
            prev_c = c_vals[:-1]
            cur_idxs = idxs[1:]
            # Number of observed trading days >= 5 AND calendar days >= 7
            after_first5 = np.arange(1, len(idxs)) >= 5
            if l_ns > 0:
                after_first5 = after_first5 | (days_listed[cur_idxs, j] >= 7.0)
            has_cap = post_20pct_regime[cur_idxs] & after_first5 & (prev_c > 0.0)
            c_ret = c_vals[1:] / np.maximum(prev_c, 1e-8) - 1.0
            o_ret = o_vals[1:] / np.maximum(prev_c, 1e-8) - 1.0
            limit_up[cur_idxs, j] = has_cap & (c_ret >= 0.195)
            limit_down[cur_idxs, j] = has_cap & (c_ret <= -0.195)
            limit_up_open[cur_idxs, j] = has_cap & (o_ret >= 0.195)
            limit_down_open[cur_idxs, j] = has_cap & (o_ret <= -0.195)

        # Forward-fill close/open/high/low strictly AFTER first traded bar for Mark-to-Market on halts
        # (never backfill before listing; engine locks suspended bars when traded=False)
        first_i = int(idxs[0])
        last_i = int(idxs[-1])
        if last_i > first_i:
            for arr in (close_p, open_p, high_p, low_p):
                s = pd.Series(arr[first_i : last_i + 1, j]).ffill().to_numpy(dtype=np.float32)
                arr[first_i : last_i + 1, j] = s

    return {
        "dates_ns": dates_ns_arr,
        "symbols": np.asarray(symbols, dtype="<U16"),
        "bond_codes": np.asarray(bond_codes, dtype="<U12"),
        "bond_names": np.asarray(bond_names, dtype="<U32"),
        "stock_symbols": np.asarray(stock_symbols, dtype="<U16"),
        "rating_score": rating_score,
        "issue_scale_yi": issue_scale_yi,
        "listing_dates_ns": listing_ns,
        "delist_dates_ns": delist_ns,
        "expire_dates_ns": expire_ns,
        "notice_redeem_dates_ns": notice_ns,
        "open": open_p,
        "high": high_p,
        "low": low_p,
        "close": close_p,
        "volume": volume,
        "amount": amount,
        "returns": returns,
        "volatility": volatility,
        "turnover_rate": turnover_rate,
        "traded": traded,
        "eligible": eligible,
        "limit_up": limit_up,
        "limit_down": limit_down,
        "limit_up_open": limit_up_open,
        "limit_down_open": limit_down_open,
        "conv_value": conv_value,
        "pure_bond_value": pure_bond_value,
        "conv_premium_pct": conv_premium_pct,
        "pure_bond_premium_pct": pure_bond_premium_pct,
        "conv_price": conv_price,
        "rem_face_rmb": rem_face_rmb,
        "rem_mv_rmb": rem_mv_rmb,
        "days_listed": days_listed,
        "years_to_maturity": years_to_maturity,
        "notice_redeem_announced": notice_redeem_announced,
    }


def build_cb_research_panel(
    *,
    output_path: Path | str = DEFAULT_CB_DATA_DIR / DEFAULT_CB_PANEL_FILENAME,
    catalog_path: Path | str | None = None,
    cache_dir: Path | str | None = DEFAULT_CB_CACHE_DIR,
    start_date: str = "2017-01-01",
    end_date: str | None = None,
    max_workers: int = 6,
    force_refresh: bool = False,
    verbose: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Fetch complete historical + active China A-share CB archive and write compressed `.npz` panel."""
    t0 = time.time()
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cat_path = Path(catalog_path) if catalog_path is not None else (out_path.parent / DEFAULT_CB_CATALOG_FILENAME)
    c_dir = Path(cache_dir) if cache_dir is not None else None

    if verbose:
        print(f"[CBData] Fetching complete CB master catalog ({start_date} .. {end_date or 'latest'})...", flush=True)
    catalog_df = fetch_cb_master_catalog(start_date=start_date, end_date=end_date)
    n_total = len(catalog_df)
    n_delisted = int((catalog_df["delist_date"] != "").sum())
    n_redeem = int((catalog_df["notice_redeem_date"] != "").sum())
    if verbose:
        print(
            f"[CBData] Catalog ready: {n_total} CBs ({n_delisted} historical delisted/redeemed, "
            f"{n_total - n_delisted} active, {n_redeem} with forced-redemption notice dates).",
            flush=True,
        )
    catalog_df.to_csv(cat_path, index=False, encoding="utf-8-sig")

    rows = catalog_df.to_dict(orient="records")
    bond_dfs: dict[str, pd.DataFrame] = {}
    failed: list[str] = []

    log_step = max(1, min(200, max(50, n_total // 5)))

    if max_workers <= 1:
        for i, row in enumerate(rows, 1):
            try:
                sec, df = fetch_or_load_single_cb(
                    row,
                    start_date=start_date,
                    end_date=end_date,
                    cache_dir=c_dir,
                    force_refresh=force_refresh,
                )
                if not df.empty:
                    bond_dfs[sec] = df
            except Exception:
                failed.append(str(row["secucode"]))
            if verbose and (i % log_step == 0 or i == n_total):
                el = time.time() - t0
                eta = el * (n_total - i) / max(i, 1)
                print(
                    f"[CBData] {i}/{n_total} ({100.0 * i / n_total:.0f}%) | "
                    f"loaded={len(bond_dfs)}, failed={len(failed)} | elapsed={el:.0f}s, eta={eta:.0f}s",
                    flush=True,
                )
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {
                ex.submit(
                    fetch_or_load_single_cb,
                    row,
                    start_date=start_date,
                    end_date=end_date,
                    cache_dir=c_dir,
                    force_refresh=force_refresh,
                ): str(row["secucode"])
                for row in rows
            }
            done = 0
            for fut in as_completed(futs):
                done += 1
                sec_code = futs[fut]
                try:
                    sec, df = fut.result()
                    if not df.empty:
                        bond_dfs[sec] = df
                except Exception:
                    failed.append(sec_code)
                if verbose and (done % log_step == 0 or done == n_total):
                    el = time.time() - t0
                    eta = el * (n_total - done) / max(done, 1)
                    print(
                        f"[CBData] {done}/{n_total} ({100.0 * done / n_total:.0f}%) | "
                        f"loaded={len(bond_dfs)}, failed={len(failed)} | elapsed={el:.0f}s, eta={eta:.0f}s",
                        flush=True,
                    )

    arrays = build_cb_panel_arrays(catalog_df, bond_dfs, start_date=start_date, end_date=end_date)
    tmp_path = out_path.with_name(out_path.name + ".tmp.npz")
    np.savez_compressed(tmp_path, **arrays)
    tmp_path.replace(out_path)

    all_dates = pd.DatetimeIndex(pd.to_datetime(arrays["dates_ns"], unit="ns", utc=True))
    traded = arrays["traded"]
    active_per_day = traded.sum(axis=1)
    summary = {
        "output_path": str(out_path),
        "catalog_path": str(cat_path),
        "n_days": int(len(all_dates)),
        "n_bonds": int(len(arrays["symbols"])),
        "n_delisted_in_catalog": n_delisted,
        "n_failed_fetch": int(len(failed)),
        "date_start": str(all_dates[0].date()),
        "date_end": str(all_dates[-1].date()),
        "median_active_per_day": float(np.median(active_per_day)),
        "min_active_2018_plus": int(
            active_per_day[all_dates >= pd.Timestamp("2018-01-01", tz="UTC")].min()
        )
        if np.any(all_dates >= pd.Timestamp("2018-01-01", tz="UTC"))
        else int(active_per_day.min()),
        "max_active_per_day": int(active_per_day.max()),
        "conv_val_coverage_pct": round(
            float(np.isfinite(arrays["conv_value"][traded]).mean() * 100.0), 2
        ),
        "rem_mv_coverage_pct": round(
            float(np.isfinite(arrays["rem_mv_rmb"][traded]).mean() * 100.0), 2
        ),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    if verbose:
        print(
            f"[CBData] Saved {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) | "
            f"{summary['n_days']}d x {summary['n_bonds']} CBs ({summary['date_start']}..{summary['date_end']}) | "
            f"conv_val_cov={summary['conv_val_coverage_pct']}% | rem_mv_cov={summary['rem_mv_coverage_pct']}%",
            flush=True,
        )
    return out_path, summary
