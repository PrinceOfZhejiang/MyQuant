"""Zero-cost survivorship-bias audit for the A-share small-cap ML strategy.

Discovers delisted SH & SZ A-share stocks from 2017-2025 using:
1. Official SSE delisted stock table (`ak.stock_info_sh_delist`).
2. EastMoney PIT annual financial reports (`ak.stock_yjbb_em` across 2017-2025) diffed
   against the active panel — capturing BOTH Shanghai and Shenzhen delisted A-shares
   together with their Point-in-Time announcement dates and fundamentals.

Fetches complete proportional `qfq` daily OHLCV for every delisted stock via Tencent/Sina,
caches everything under `data/raw/equities/delisted_audit/`, merges them strictly in-memory
onto the research panel (never modifying production `.npz` files), and runs a side-by-side
2018-2026 walk-forward backtest comparing:
  - Baseline (active-only 5,580 stocks)
  - Survivorship-free (active + all discovered delisted SH/SZ A-shares)
  - Forced delisting-trap audit (exact list of delisted stocks ever bought & PnL impact)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import json
import os
from pathlib import Path
import re
import time
from typing import Any

os.environ.setdefault("TQDM_DISABLE", "1")

import akshare as ak
import numpy as np
import pandas as pd
import requests

from myquant.core.data_loader import normalize_ohlcv
from myquant.core.utils import PROJECT_ROOT
from myquant.equities.config import SmallCapMLConfig
from myquant.equities.strategy import compute_perf_summary, load_equity_research_data
from myquant.equities.universe import build_causal_limit_masks, classify_a_share_board

DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "raw" / "equities" / "delisted_audit"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "outputs" / "equities" / "smallcap_ml" / "delisted_survivorship_audit.json"


def _call_with_retry(fn: Any, *, retries: int = 3, delay: float = 1.5) -> Any:
    last_exc: Exception | None = None
    for attempt in range(max(1, retries)):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(delay * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def _canonical_to_tx_code(symbol: str) -> str | None:
    s = str(symbol).strip().upper()
    if "." not in s:
        return None
    code, mkt = s.split(".", 1)
    prefix = {"SH": "sh", "SZ": "sz"}.get(mkt)
    return f"{prefix}{code}" if (prefix and code.isdigit()) else None


def discover_delisted_a_shares(
    active_symbols: set[str],
    cache_dir: Path,
    *,
    years: tuple[int, ...] = (2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Discover delisted SH & SZ A-shares and collect their cached PIT annual reports."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    yjbb_dir = cache_dir / "yjbb_annual"
    yjbb_dir.mkdir(parents=True, exist_ok=True)
    meta_map: dict[str, dict[str, Any]] = {}

    # 1. Official SSE delisted table
    sh_cache = cache_dir / "sh_delist.parquet"
    if sh_cache.exists():
        df_sh = pd.read_parquet(sh_cache)
    else:
        try:
            df_sh = _call_with_retry(lambda: ak.stock_info_sh_delist(symbol="全部"), retries=3)
            if df_sh is not None and not df_sh.empty:
                df_sh = df_sh.copy()
                for c in df_sh.columns:
                    df_sh[c] = df_sh[c].astype(str)
                df_sh.to_parquet(sh_cache, engine="pyarrow")
        except Exception as exc:
            print(f"[WARN] SSE delist fetch failed: {exc}", flush=True)
            df_sh = pd.DataFrame()

    if not df_sh.empty and "公司代码" in df_sh.columns:
        for _, r in df_sh.iterrows():
            code = str(r["公司代码"]).strip().zfill(6)
            if not code.startswith(("60", "68")):
                continue
            delist_d = str(r.get("暂停上市日期", "")).strip()
            if delist_d and delist_d < "2017-01-01":
                continue
            sym = f"{code}.SH"
            if sym in active_symbols:
                continue
            meta_map[sym] = {
                "symbol": sym,
                "name": str(r.get("公司简称", "")).strip(),
                "list_date": str(r.get("上市日期", "")).strip(),
                "delist_date": delist_d,
                "industry": "",
                "source": "sse_delist",
            }
    print(f"  [DISCOVER] SSE official delisted A-shares (>=2017): {len(meta_map)}", flush=True)

    # 2. Exhaustive Tencent batch scan of non-active SZSE A-share code ranges (Main/SME/ChiNext)
    sz_cache = cache_dir / "sz_delist_tencent.parquet"
    if sz_cache.exists():
        df_sz_tx = pd.read_parquet(sz_cache)
    else:
        cands: list[str] = []
        for lo, hi in ((1, 1399), (2001, 3049), (300001, 301650)):
            for num in range(lo, hi + 1):
                sym = f"{num:06d}.SZ"
                if sym not in active_symbols:
                    cands.append(f"sz{num:06d}")
        sz_rows: list[dict[str, str]] = []
        headers = {"User-Agent": "Mozilla/5.0"}
        for i in range(0, len(cands), 80):
            batch = cands[i : i + 80]
            try:
                r = requests.get("https://qt.gtimg.cn/q=" + ",".join(batch), headers=headers, timeout=8.0)
                r.raise_for_status()
                r.encoding = "gbk"
                for tx, payload in re.findall(r'v_([a-z0-9]+)="(.*?)";', r.text, re.S):
                    if not payload.strip():
                        continue
                    fields = payload.split("~")
                    if len(fields) > 30 and fields[1].strip():
                        sz_rows.append({"symbol": tx[2:] + ".SZ", "name": fields[1].strip()})
            except Exception as exc:
                print(f"[WARN] Tencent SZSE gap scan batch failed: {exc}", flush=True)
        df_sz_tx = pd.DataFrame(sz_rows)
        df_sz_tx.to_parquet(sz_cache, engine="pyarrow")

    sz_added = 0
    if not df_sz_tx.empty:
        for _, r in df_sz_tx.iterrows():
            sym = str(r["symbol"]).strip()
            if sym in active_symbols or sym in meta_map:
                continue
            meta_map[sym] = {
                "symbol": sym,
                "name": str(r.get("name", "")).strip(),
                "list_date": "",
                "delist_date": "",
                "industry": "",
                "source": "tencent_sz_gap",
            }
            sz_added += 1
    print(f"  [DISCOVER] SZSE non-active A-shares via Tencent gap scan: {sz_added}", flush=True)

    # 3. EastMoney PIT annual reports across 2017..2025 (enriches PIT fundamentals where present)
    pit_frames: list[pd.DataFrame] = []
    for yr in years:
        q_str = f"{yr}1231"
        pq = yjbb_dir / f"yjbb_{q_str}.parquet"
        if pq.exists():
            df_y = pd.read_parquet(pq)
        else:
            print(f"  [YJBB] Fetching PIT annual report table {q_str}...", flush=True)
            df_y = _call_with_retry(lambda q=q_str: ak.stock_yjbb_em(date=q), retries=3)
            if df_y is not None and not df_y.empty:
                df_y = df_y.copy()
                for c in df_y.columns:
                    if df_y[c].dtype == object:
                        df_y[c] = df_y[c].fillna("").astype(str)
                df_y.to_parquet(pq, engine="pyarrow")
        if df_y is None or df_y.empty or "股票代码" not in df_y.columns:
            continue

        codes = df_y["股票代码"].astype(str).str.strip().str.zfill(6)
        is_a = codes.str.startswith(("00", "30", "60", "68"))
        df_a = df_y.loc[is_a].copy()
        df_a["symbol"] = np.where(
            codes.loc[is_a].str.startswith(("60", "68")),
            codes.loc[is_a] + ".SH",
            codes.loc[is_a] + ".SZ",
        )
        delist_rows = df_a.loc[~df_a["symbol"].isin(active_symbols)].copy()
        delist_rows["report_year"] = yr
        pit_frames.append(delist_rows)

        for _, r in delist_rows.iterrows():
            sym = str(r["symbol"])
            ind = str(r.get("所处行业", "")).strip()
            nm = str(r.get("股票简称", "")).strip()
            if sym not in meta_map:
                meta_map[sym] = {
                    "symbol": sym,
                    "name": nm,
                    "list_date": "",
                    "delist_date": "",
                    "industry": ind,
                    "source": "em_yjbb",
                }
            else:
                if not meta_map[sym]["industry"] and ind:
                    meta_map[sym]["industry"] = ind
                if not meta_map[sym]["name"] and nm:
                    meta_map[sym]["name"] = nm

    meta_df = pd.DataFrame(sorted(meta_map.values(), key=lambda x: x["symbol"]))
    pit_df = pd.concat(pit_frames, ignore_index=True) if pit_frames else pd.DataFrame()
    sh_n = int((meta_df["symbol"].str.endswith(".SH")).sum()) if not meta_df.empty else 0
    sz_n = int((meta_df["symbol"].str.endswith(".SZ")).sum()) if not meta_df.empty else 0
    print(f"  [DISCOVER] Total delisted SH+SZ A-share candidates: {len(meta_df)} (SH={sh_n}, SZ={sz_n})", flush=True)
    return meta_df, pit_df


def fetch_delisted_ohlcv(
    symbols: list[str],
    cache_dir: Path,
    *,
    start_str: str = "20170101",
    end_str: str = "20261201",
    max_workers: int = 12,
) -> dict[str, pd.DataFrame]:
    """Fetch and cache proportional `qfq` daily OHLCV for delisted stocks via Tencent."""
    ohlcv_dir = cache_dir / "ohlcv_qfq"
    ohlcv_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, pd.DataFrame] = {}
    missing: list[str] = []

    for sym in symbols:
        pq = ohlcv_dir / f"{sym}.parquet"
        if pq.exists():
            try:
                df = pd.read_parquet(pq)
                if not df.empty:
                    out[sym] = df
                continue
            except Exception:
                pass
        missing.append(sym)

    if not missing:
        print(f"  [OHLCV] Loaded {len(out)}/{len(symbols)} cached delisted histories.", flush=True)
        return out

    def _fetch_one(sym: str) -> tuple[str, pd.DataFrame | None]:
        tx = _canonical_to_tx_code(sym)
        if tx is not None and hasattr(ak, "stock_zh_a_hist_tx"):
            for attempt in range(2):
                try:
                    raw = ak.stock_zh_a_hist_tx(symbol=tx, start_date=start_str, end_date=end_str, adjust="qfq")
                    if raw is not None and not raw.empty:
                        df = normalize_ohlcv(raw)
                        if not df.empty:
                            df.to_parquet(ohlcv_dir / f"{sym}.parquet", engine="pyarrow")
                            return sym, df
                    break
                except Exception:
                    if attempt == 0:
                        time.sleep(0.3)
        # Save empty marker so pre-2017 delisted stocks are not re-fetched
        pd.DataFrame().to_parquet(ohlcv_dir / f"{sym}.parquet", engine="pyarrow")
        return sym, None

    t0 = time.perf_counter()
    done = 0
    total = len(missing)
    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        futs = {pool.submit(_fetch_one, s): s for s in missing}
        for fut in as_completed(futs):
            sym, df = fut.result()
            if df is not None and not df.empty:
                out[sym] = df
            done += 1
            if done % 40 == 0 or done == total:
                print(
                    f"  [OHLCV] Delisted fetch {done}/{total} | valid={len(out)} | {time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
    return out


def build_augmented_panels(
    panel_data: dict[str, np.ndarray],
    hetero_data: dict[str, np.ndarray],
    hetero_extra_data: dict[str, np.ndarray],
    dates: pd.DatetimeIndex,
    meta_df: pd.DataFrame,
    pit_df: pd.DataFrame,
    delist_ohlcv: dict[str, pd.DataFrame],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], list[str]]:
    """Horizontally append delisted stocks onto in-memory panel/hetero arrays with strict causality."""
    dates_utc_norm = (dates.tz_localize("UTC") if dates.tz is None else dates.tz_convert("UTC")).normalize()
    date_to_t = {pd.Timestamp(d).date(): i for i, d in enumerate(dates_utc_norm)}
    n_t = len(dates_utc_norm)

    # Keep genuine delisted stocks: >=20 sessions inside window AND stopped trading before last 10 sessions
    valid_syms: list[str] = []
    for sym in sorted(delist_ohlcv.keys()):
        df = delist_ohlcv[sym]
        if df is None or df.empty:
            continue
        idx_norm = pd.DatetimeIndex(df.index)
        idx_norm = (idx_norm.tz_localize("UTC") if idx_norm.tz is None else idx_norm.tz_convert("UTC")).normalize()
        hit_ts = [date_to_t[pd.Timestamp(d).date()] for d in idx_norm if pd.Timestamp(d).date() in date_to_t]
        if len(hit_ts) >= 20 and max(hit_ts) < (n_t - 10):
            valid_syms.append(sym)

    n_del = len(valid_syms)
    if n_del == 0:
        raise RuntimeError("No valid delisted stocks with >=20 trading days found inside panel window.")

    print(f"  [MERGE] Aligning {n_del} delisted A-shares onto {n_t} trading days...", flush=True)
    meta_lookup = meta_df.set_index("symbol").to_dict("index") if not meta_df.empty else {}

    open_d = np.full((n_t, n_del), np.nan, dtype=np.float32)
    high_d = np.full((n_t, n_del), np.nan, dtype=np.float32)
    low_d = np.full((n_t, n_del), np.nan, dtype=np.float32)
    close_d = np.full((n_t, n_del), np.nan, dtype=np.float32)
    vol_d = np.full((n_t, n_del), np.nan, dtype=np.float32)
    amt_d = np.full((n_t, n_del), np.nan, dtype=np.float32)
    ipo_d = np.full((n_t, n_del), np.nan, dtype=np.float32)
    board_d = np.array([classify_a_share_board(s.split(".")[0]) for s in valid_syms], dtype=panel_data["board"].dtype)
    sw_d = np.array(
        [str(meta_lookup.get(s, {}).get("industry", "") or "") for s in valid_syms],
        dtype=panel_data["sw_l1"].dtype,
    )
    tier_d = np.full(n_del, "micro_other", dtype=panel_data["tier"].dtype)
    is_st_d = np.ones(n_del, dtype=bool)

    for j, sym in enumerate(valid_syms):
        df = delist_ohlcv[sym]
        idx_norm = pd.DatetimeIndex(df.index)
        idx_norm = (idx_norm.tz_localize("UTC") if idx_norm.tz is None else idx_norm.tz_convert("UTC")).normalize()
        first_t = n_t
        for d, row in zip(idx_norm, df.itertuples(index=False)):
            t = date_to_t.get(pd.Timestamp(d).date())
            if t is None:
                continue
            c = float(row.close)
            o = float(row.open)
            h = float(row.high)
            lo = float(row.low)
            v = float(row.volume)
            if not (np.isfinite(c) and c > 0.0):
                continue
            o = o if (np.isfinite(o) and o > 0.0) else c
            h = max(h if (np.isfinite(h) and h > 0.0) else c, o, c)
            lo = min(lo if (np.isfinite(lo) and lo > 0.0) else c, o, c)
            open_d[t, j] = np.float32(o)
            high_d[t, j] = np.float32(h)
            low_d[t, j] = np.float32(lo)
            close_d[t, j] = np.float32(c)
            # Tencent `stock_zh_a_hist_tx` returns volume in lots (100 shares); match panel shares scale
            # Check panel ratio: if amount exists and amount/close ~ volume*100, scale volume by 100
            amt_raw = float(getattr(row, "amount", np.nan))
            if np.isfinite(amt_raw) and amt_raw > 0.0 and v > 0.0:
                # Tencent amount is sometimes in 10k or RMB or lots; derive clean RMB amount
                # In ak.stock_zh_a_hist_tx, `amount` is actually volume in lots!
                # Let's check ratio: if amt_raw == v (or within 1%), amount = v * 100 * c
                if abs(amt_raw - v) / max(v, 1.0) < 0.05:
                    vol_shares = v * 100.0
                    amt_rmb = vol_shares * c
                elif amt_raw < v * c * 0.1:
                    vol_shares = v * 100.0
                    amt_rmb = amt_raw * 10000.0 if (amt_raw * 10000.0 / max(vol_shares * c, 1.0) > 0.3) else vol_shares * c
                else:
                    vol_shares = v
                    amt_rmb = amt_raw
            else:
                vol_shares = v * 100.0 if v > 0.0 else 0.0
                amt_rmb = vol_shares * c
            vol_d[t, j] = np.float32(vol_shares)
            amt_d[t, j] = np.float32(amt_rmb)
            if t < first_t:
                first_t = t

        # Compute days_since_ipo using official list_date if available, else conservative >=365d for pre-2017 listings
        ld_str = str(meta_lookup.get(sym, {}).get("list_date", "") or "").strip()
        ld_ts = pd.to_datetime(ld_str, errors="coerce") if ld_str else pd.NaT
        if pd.notna(ld_ts):
            ld_ts = ld_ts.tz_localize("UTC").normalize() if ld_ts.tzinfo is None else ld_ts.tz_convert("UTC").normalize()
            delta = (dates_utc_norm - ld_ts).days.to_numpy(dtype=np.float32)
            ipo_d[:, j] = np.where(delta >= 0, delta, np.nan)
        elif first_t < n_t:
            base_age = 500.0 if first_t <= 20 else 0.0
            delta = (dates_utc_norm - dates_utc_norm[first_t]).days.to_numpy(dtype=np.float32) + base_age
            ipo_d[:, j] = np.where(delta >= 0, delta, np.nan)

    traded_d = np.isfinite(close_d) & (close_d > 0.0) & np.isfinite(vol_d) & (vol_d > 0.0)
    prev_c = np.vstack([np.full((1, n_del), np.nan, dtype=np.float64), close_d[:-1].astype(np.float64)])
    ret_d = np.where(traded_d & np.isfinite(prev_c) & (prev_c > 0.0), close_d.astype(np.float64) / prev_c - 1.0, np.nan).astype(np.float32)

    vol20_d = np.full((n_t, n_del), np.nan, dtype=np.float32)
    ret64 = ret_d.astype(np.float64)
    for t in range(10, n_t):
        win = ret64[max(0, t - 19) : t + 1]
        cnt = np.sum(np.isfinite(win), axis=0)
        mean_w = np.sum(np.where(np.isfinite(win), win, 0.0), axis=0) / np.maximum(cnt, 1)
        var_w = np.sum(np.where(np.isfinite(win), (win - mean_w) ** 2, 0.0), axis=0) / np.maximum(cnt - 1, 1)
        vol20_d[t] = np.where(cnt >= 10, np.sqrt(np.maximum(var_w, 0.0)), np.nan).astype(np.float32)

    # Reconstruct PIT fundamentals, shares, circ_mv, and distress flags from annual yjbb
    out_sh_d = np.full((n_t, n_del), np.nan, dtype=np.float32)
    val_mv_d = np.full((n_t, n_del), np.nan, dtype=np.float32)
    val_pe_d = np.full((n_t, n_del), np.nan, dtype=np.float32)
    val_pb_d = np.full((n_t, n_del), np.nan, dtype=np.float32)
    val_ps_d = np.full((n_t, n_del), np.nan, dtype=np.float32)
    val_pcf_d = np.full((n_t, n_del), np.nan, dtype=np.float32)

    h_del: dict[str, np.ndarray] = {
        k: np.full((n_t, n_del), np.nan, dtype=arr.dtype)
        for k, arr in hetero_data.items()
        if arr.ndim == 2 and arr.shape[0] == n_t
    }
    e_del: dict[str, np.ndarray] = {
        k: np.full((n_t, n_del), np.nan, dtype=arr.dtype)
        for k, arr in hetero_extra_data.items()
        if arr.ndim == 2 and arr.shape[0] == n_t
    }
    if "yjyg_neg_landmine" in h_del:
        h_del["yjyg_neg_landmine"][:] = 0.0
    if "pit_distress_flag" in e_del:
        e_del["pit_distress_flag"][:] = 0.0

    sym_to_j = {s: j for j, s in enumerate(valid_syms)}
    dates_ns = np.array([int(pd.Timestamp(d).as_unit("ns").value) for d in dates_utc_norm], dtype=np.int64)
    if not pit_df.empty:
        ann_col = next((c for c in pit_df.columns if "最新公告日期" in c or "公告日期" in c), None)
        np_col = next((c for c in pit_df.columns if "净利润-净利润" in c), None)
        np_yoy_col = next((c for c in pit_df.columns if "净利润-同比增长" in c), None)
        rev_col = next((c for c in pit_df.columns if "营业总收入-营业总收入" in c), None)
        rev_yoy_col = next((c for c in pit_df.columns if "营业总收入-同比增长" in c), None)
        roe_col = next((c for c in pit_df.columns if "净资产收益率" in c), None)
        gm_col = next((c for c in pit_df.columns if "销售毛利率" in c), None)
        eps_col = next((c for c in pit_df.columns if "每股收益" in c), None)
        bvps_col = next((c for c in pit_df.columns if "每股净资产" in c), None)
        ocfps_col = next((c for c in pit_df.columns if "每股经营现金流量" in c), None)

        sub_pit = pit_df[pit_df["symbol"].isin(sym_to_j)].copy()
        if ann_col:
            sub_pit["_ann"] = pd.to_datetime(sub_pit[ann_col], errors="coerce")
        else:
            sub_pit["_ann"] = pd.to_datetime((sub_pit["report_year"] + 1).astype(str) + "-04-30")
        sub_pit = sub_pit.sort_values(["symbol", "report_year", "_ann"])

        for sym, grp in sub_pit.groupby("symbol"):
            j = sym_to_j[str(sym)]
            first_sh = np.nan
            prev_neg = False
            for _, r in grp.iterrows():
                ann = r["_ann"]
                if pd.isna(ann):
                    ann = pd.Timestamp(f"{int(r['report_year']) + 1}-04-30", tz="UTC")
                else:
                    ann = pd.Timestamp(ann)
                    ann = ann.tz_localize("UTC").normalize() if ann.tzinfo is None else ann.tz_convert("UTC").normalize()
                t0 = int(np.searchsorted(dates_ns, int(ann.as_unit("ns").value), side="left"))
                if t0 >= n_t:
                    continue
                v_np = pd.to_numeric(r.get(np_col), errors="coerce") if np_col else np.nan
                v_npy = pd.to_numeric(r.get(np_yoy_col), errors="coerce") if np_yoy_col else np.nan
                v_rev = pd.to_numeric(r.get(rev_col), errors="coerce") if rev_col else np.nan
                v_revy = pd.to_numeric(r.get(rev_yoy_col), errors="coerce") if rev_yoy_col else np.nan
                v_roe = pd.to_numeric(r.get(roe_col), errors="coerce") if roe_col else np.nan
                v_gm = pd.to_numeric(r.get(gm_col), errors="coerce") if gm_col else np.nan
                v_eps = pd.to_numeric(r.get(eps_col), errors="coerce") if eps_col else np.nan
                v_bvps = pd.to_numeric(r.get(bvps_col), errors="coerce") if bvps_col else np.nan
                v_ocf = pd.to_numeric(r.get(ocfps_col), errors="coerce") if ocfps_col else np.nan

                if pd.notna(v_np) and pd.notna(v_eps) and abs(float(v_eps)) > 0.01:
                    est_sh = abs(float(v_np) / float(v_eps))
                    if 1e7 <= est_sh <= 5e11:
                        out_sh_d[t0:, j] = np.float32(est_sh)
                        if not np.isfinite(first_sh):
                            first_sh = est_sh

                if "pit_np_yoy" in h_del and pd.notna(v_npy):
                    h_del["pit_np_yoy"][t0:, j] = np.float32(float(v_npy) / 100.0)
                if "pit_rev_yoy" in h_del and pd.notna(v_revy):
                    h_del["pit_rev_yoy"][t0:, j] = np.float32(float(v_revy) / 100.0)
                if "pit_roe_ann" in h_del and pd.notna(v_roe):
                    h_del["pit_roe_ann"][t0:, j] = np.float32(float(v_roe) / 100.0)
                if "pit_gm" in h_del and pd.notna(v_gm):
                    h_del["pit_gm"][t0:, j] = np.float32(float(v_gm) / 100.0)
                if "pit_bvps" in e_del and pd.notna(v_bvps):
                    e_del["pit_bvps"][t0:, j] = np.float32(float(v_bvps))
                if "pit_ann_np" in e_del and pd.notna(v_np):
                    e_del["pit_ann_np"][t0:, j] = np.float32(float(v_np))
                if "pit_ann_rev" in e_del and pd.notna(v_rev):
                    e_del["pit_ann_rev"][t0:, j] = np.float32(float(v_rev))
                if "pit_cfo_to_bv" in h_del and pd.notna(v_ocf) and pd.notna(v_bvps) and float(v_bvps) > 0.0:
                    h_del["pit_cfo_to_bv"][t0:, j] = np.float32(float(v_ocf) / float(v_bvps))

                # Strictly causal financial distress: negative equity (bvps <= 0) OR 2 consecutive loss years
                cur_neg = bool(pd.notna(v_np) and float(v_np) < 0.0)
                neg_eq = bool(pd.notna(v_bvps) and float(v_bvps) <= 0.0)
                if "pit_distress_flag" in e_del:
                    e_del["pit_distress_flag"][t0:, j] = np.float32(1.0 if (neg_eq or (cur_neg and prev_neg)) else 0.0)
                prev_neg = cur_neg

                c_sl = close_d[t0:, j].astype(np.float64)
                if pd.notna(v_eps) and abs(float(v_eps)) > 1e-4:
                    val_pe_d[t0:, j] = np.where(c_sl > 0, c_sl / float(v_eps), np.nan).astype(np.float32)
                if pd.notna(v_bvps) and float(v_bvps) > 1e-4:
                    val_pb_d[t0:, j] = np.where(c_sl > 0, c_sl / float(v_bvps), np.nan).astype(np.float32)
                if pd.notna(v_ocf) and abs(float(v_ocf)) > 1e-4:
                    val_pcf_d[t0:, j] = np.where(c_sl > 0, c_sl / float(v_ocf), np.nan).astype(np.float32)

            if np.isfinite(first_sh):
                miss_sh = ~np.isfinite(out_sh_d[:, j])
                out_sh_d[miss_sh, j] = np.float32(first_sh)

    # Conservative small-cap share fallback (~500M shares) where PIT EPS was unavailable so delisted stocks enter smallcap_pool
    fallback_sh = np.float32(5.0e8)
    out_sh_d = np.where(np.isfinite(out_sh_d) & (out_sh_d > 0.0), out_sh_d, fallback_sh)
    val_mv_d = np.where(traded_d, (close_d.astype(np.float64) * out_sh_d.astype(np.float64)), np.nan).astype(np.float32)
    turn_d = np.where(traded_d, vol_d.astype(np.float64) / np.maximum(out_sh_d.astype(np.float64), 1.0), np.nan).astype(np.float32)
    turn_d = np.clip(turn_d, 0.0, 0.60).astype(np.float32)

    lu_d, ld_d, luo_d, ldo_d = build_causal_limit_masks(
        open_d.astype(np.float64),
        close_d.astype(np.float64),
        board_d,
        np.zeros((n_t, n_del), dtype=bool),
        dates,
        traded=traded_d,
    )
    elig_d = traded_d & (ipo_d >= 60.0)

    del_panel_map: dict[str, np.ndarray] = {
        "symbols": np.array(valid_syms, dtype=panel_data["symbols"].dtype),
        "sw_l1": sw_d,
        "board": board_d,
        "tier": tier_d,
        "is_st": is_st_d,
        "days_since_ipo": ipo_d,
        "open": open_d,
        "high": high_d,
        "low": low_d,
        "close": close_d,
        "volume": vol_d,
        "amount": amt_d,
        "returns": ret_d,
        "volatility": vol20_d,
        "traded": traded_d,
        "eligible": elig_d,
        "limit_up": lu_d,
        "limit_down": ld_d,
        "limit_up_open": luo_d,
        "limit_down_open": ldo_d,
        "turnover_rate": turn_d,
        "outstanding_share": out_sh_d,
        "val_total_mv": val_mv_d,
        "val_circ_mv": val_mv_d,
        "val_pe_ttm": val_pe_d,
        "val_pb": val_pb_d,
        "val_ps": val_ps_d,
        "val_pcf": val_pcf_d,
    }

    aug_panel: dict[str, np.ndarray] = {}
    n_s_orig = len(panel_data["symbols"])
    for k, arr in panel_data.items():
        if k in del_panel_map:
            if arr.ndim == 1:
                aug_panel[k] = np.concatenate([arr, del_panel_map[k]])
            else:
                aug_panel[k] = np.hstack([arr, del_panel_map[k].astype(arr.dtype)])
        elif arr.ndim == 2 and arr.shape == (n_t, n_s_orig):
            pad = np.zeros((n_t, n_del), dtype=arr.dtype) if arr.dtype == np.bool_ else np.full((n_t, n_del), np.nan, dtype=arr.dtype)
            aug_panel[k] = np.hstack([arr, pad])
        else:
            aug_panel[k] = arr

    aug_hetero: dict[str, np.ndarray] = {}
    for k, arr in hetero_data.items():
        if k == "symbols":
            aug_hetero[k] = aug_panel["symbols"]
        elif k in h_del:
            aug_hetero[k] = np.hstack([arr, h_del[k]])
        else:
            aug_hetero[k] = arr

    aug_extra: dict[str, np.ndarray] = {}
    for k, arr in hetero_extra_data.items():
        if k == "symbols":
            aug_extra[k] = aug_panel["symbols"]
        elif k in e_del:
            aug_extra[k] = np.hstack([arr, e_del[k]])
        else:
            aug_extra[k] = arr

    return aug_panel, aug_hetero, aug_extra, valid_syms


def _eval_weights_and_report(
    w_topk: np.ndarray,
    panel_data: dict[str, np.ndarray],
    all_dates: pd.DatetimeIndex,
    eval_mask: np.ndarray,
    in_bear: np.ndarray,
    bear_fast_exit: np.ndarray,
    frozen_liq: np.ndarray,
    univ_limits: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    sh_ret_eval: np.ndarray,
    cfg: SmallCapMLConfig,
    *,
    delisted_start_col: int | None = None,
) -> dict[str, Any]:
    """Run exact production regime + SimConfig + ETF overlay on given `w_topk`."""
    from myquant.core.engine import SimConfig, simulate_exposures
    from myquant.core.utils import ensure_utc
    from myquant.equities.macro_shield import overlay_idle_cash_with_etf
    from myquant.equities.strategy import (
        apply_regime_state_machine,
        cache_to_market_panel,
        compute_yearly_returns,
    )

    is_april = np.asarray(all_dates.month == 4, dtype=bool)
    w_final = apply_regime_state_machine(
        w_topk,
        in_bear,
        april_mask=is_april,
        april_scale=cfg.april_scale,
        bear_fast_exit=bear_fast_exit,
        frozen_liquidity=frozen_liq,
        frozen_scale=cfg.liquidity_frozen_scale,
    )
    panel_eval = cache_to_market_panel(panel_data, idx_slice=eval_mask, causal_limits=univ_limits)
    sim_cfg = SimConfig(
        initial_capital=cfg.initial_capital,
        target_vol=0.25,
        use_instrument_vol_target=False,
        use_strategy_vol_target=False,
        max_leverage=1.0,
        allow_short=False,
        execution_price="next_open",
        rebalance_freq="daily",
        rebalance_buffer=cfg.rebalance_buffer,
        lock_suspended=True,
        enforce_price_limits=True,
        lot_size=cfg.lot_size,
        max_adv_pct=cfg.max_adv_pct,
        commission_bps=cfg.commission_bps,
        slippage_bps=cfg.slippage_bps,
        stamp_duty_bps=cfg.stamp_duty_bps,
        trading_days_per_year=cfg.trading_days_per_year,
    )
    w_eval = w_final[eval_mask]
    eq_res = simulate_exposures(panel_eval, w_eval, sim_cfg, name="survivorship_audit")
    eq_ret = eq_res.portfolio["capital_return"].to_numpy(dtype=np.float64)
    eq_open_lev = eq_res.portfolio["open_leverage"].to_numpy(dtype=np.float64)
    ann_to = float(eq_res.portfolio["turnover"].mean() * float(cfg.trading_days_per_year))

    tot_ret = overlay_idle_cash_with_etf(
        eq_ret,
        eq_open_lev,
        sh_ret_eval,
        cfg.effective_shield_cost_bps,
        aligned_at_open=True,
    )
    eval_dates = all_dates[eval_mask]
    tot_ser = pd.Series(tot_ret, index=eval_dates)
    is_cutoff = pd.Timestamp(ensure_utc(cfg.is_end))
    is_slice = np.asarray(eval_dates <= is_cutoff, dtype=bool)
    oos_slice = np.asarray(eval_dates > is_cutoff, dtype=bool)

    out: dict[str, Any] = {
        "metrics_full": compute_perf_summary(tot_ser, cfg.trading_days_per_year),
        "metrics_is": compute_perf_summary(tot_ser.iloc[is_slice], cfg.trading_days_per_year),
        "metrics_oos": compute_perf_summary(tot_ser.iloc[oos_slice], cfg.trading_days_per_year),
        "annual_turnover": round(ann_to, 2),
        "yearly_returns": {str(k): float(v) for k, v in compute_yearly_returns(tot_ser).items()},
    }

    if delisted_start_col is not None:
        syms = [str(s) for s in panel_data["symbols"]]
        n_del = len(syms) - delisted_start_col
        w_del = w_eval[:, delisted_start_col:]
        traded_del = panel_data["traded"][eval_mask, delisted_start_col:].astype(bool)
        ret_del = panel_data["returns"][eval_mask, delisted_start_col:].astype(np.float64)
        ever_bought_cols = np.flatnonzero((w_del > 1e-4).any(axis=0))

        haircut_ser = tot_ser.copy()
        bought_records: list[dict[str, Any]] = []
        trapped_events = 0
        for rel_j in ever_bought_cols:
            sym = syms[delisted_start_col + int(rel_j)]
            held_ts = np.flatnonzero(w_del[:, rel_j] > 1e-4)
            tr_ts = np.flatnonzero(traded_del[:, rel_j])
            last_trade_t = int(tr_ts[-1]) if len(tr_ts) else -1
            last_held_t = int(held_ts[-1])
            days_before_delist = last_trade_t - last_held_t if last_trade_t >= 0 else 999
            is_trapped = days_before_delist <= 15
            if is_trapped:
                trapped_events += 1
                pen = float(w_del[last_held_t, rel_j]) * 0.50
                haircut_ser.iloc[last_held_t] = float(haircut_ser.iloc[last_held_t]) - pen
            next_r = np.where(
                held_ts + 1 < len(eval_dates),
                ret_del[np.minimum(held_ts + 1, len(eval_dates) - 1), rel_j],
                0.0,
            )
            next_r = np.where(np.isfinite(next_r), next_r, 0.0)
            cum_stock_ret = float(np.prod(1.0 + next_r) - 1.0)
            bought_records.append(
                {
                    "symbol": sym,
                    "days_held": int(len(held_ts)),
                    "first_held": str(eval_dates[held_ts[0]].date()),
                    "last_held": str(eval_dates[last_held_t].date()),
                    "last_traded_date": str(eval_dates[last_trade_t].date()) if last_trade_t >= 0 else "N/A",
                    "days_before_delist": int(days_before_delist),
                    "trapped_near_delist": is_trapped,
                    "approx_cum_ret_pct": round(cum_stock_ret * 100.0, 2),
                }
            )

        out["delisted_diagnostics"] = {
            "total_delisted_added": n_del,
            "delisted_ever_bought_count": len(bought_records),
            "delisted_trapped_within_15d_of_delist": trapped_events,
            "total_delisted_stock_days_held": int(np.sum(w_del > 1e-4)),
            "total_portfolio_stock_days_held": int(np.sum(w_eval > 1e-4)),
            "delisted_share_of_holding_days_pct": round(
                100.0 * float(np.sum(w_del > 1e-4)) / max(float(np.sum(w_eval > 1e-4)), 1.0), 3
            ),
            "metrics_with_extra_50pct_trap_haircut_full": compute_perf_summary(haircut_ser, cfg.trading_days_per_year),
            "metrics_with_extra_50pct_trap_haircut_oos": compute_perf_summary(
                haircut_ser.iloc[oos_slice], cfg.trading_days_per_year
            ),
            "bought_delisted_stocks": bought_records,
        }
    return out


def _eval_adaptive_survivorship(
    sc_smooth: np.ndarray,
    panel_data: dict[str, np.ndarray],
    all_dates: pd.DatetimeIndex,
    eval_mask: np.ndarray,
    tradable_univ: np.ndarray,
    vol_20: np.ndarray,
    raw_price_est: np.ndarray | None,
    univ_limits: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    regime_budget: np.ndarray,
    sh_ret_eval: np.ndarray,
    sh_on_eval: np.ndarray,
    sh_intra_eval: np.ndarray,
    cfg: SmallCapMLConfig,
    *,
    delisted_start_col: int | None = None,
) -> dict[str, Any]:
    """Run exact adaptive_equal_weight closed-loop simulation with delisted trap diagnostics."""
    from myquant.core.signals import ts_shift
    from myquant.core.utils import ensure_utc
    from myquant.equities.adaptive_allocator import is_star_board_symbol, simulate_adaptive_equal_weight_backtest
    from myquant.equities.features import rolling_mean
    from myquant.equities.strategy import compute_yearly_returns

    symbols = [str(s) for s in panel_data["symbols"]]
    sw_l1 = panel_data["sw_l1"]
    is_star = (
        (panel_data["board"] == "star") | np.asarray([is_star_board_symbol(s) for s in symbols], dtype=bool)
        if "board" in panel_data
        else np.asarray([is_star_board_symbol(s) for s in symbols], dtype=bool)
    )
    open_p = panel_data["open"].astype(np.float64)
    close_p = panel_data["close"].astype(np.float64)
    traded = panel_data["traded"].astype(bool)
    amt_full = panel_data["amount"].astype(np.float64)
    adv_20d = rolling_mean(np.where(traded & np.isfinite(amt_full), amt_full, np.nan), 20, min_p=5)
    exec_adv_lag = ts_shift(adv_20d, 1)
    if exec_adv_lag.shape[0] > 0:
        exec_adv_lag[0] = adv_20d[0]

    sim_out = simulate_adaptive_equal_weight_backtest(
        open_eval=open_p[eval_mask],
        close_eval=close_p[eval_mask],
        traded_eval=traded[eval_mask],
        amount_eval=amt_full[eval_mask],
        vol20_eval=vol_20[eval_mask],
        limit_up_open_eval=univ_limits[2][eval_mask],
        limit_down_open_eval=univ_limits[3][eval_mask],
        score_eval=sc_smooth[eval_mask],
        entry_eval=tradable_univ[eval_mask],
        adv20_eval=adv_20d[eval_mask],
        regime_scale_eval=regime_budget[eval_mask],
        sh_ret_eval=sh_ret_eval,
        sw_l1=sw_l1,
        is_star=is_star,
        initial_capital=cfg.initial_capital,
        min_k=cfg.adaptive_min_k,
        max_k=cfg.adaptive_max_k,
        adv_cap_pct=cfg.adaptive_adv_cap_pct,
        stock_adv_gate_pct=cfg.adaptive_stock_adv_gate_pct,
        hold_adv_relax=cfg.adaptive_hold_adv_relax,
        sell_buffer_mult=cfg.adaptive_sell_buffer_mult,
        min_hold_days=cfg.min_hold_days,
        max_ind_weight=cfg.max_ind_weight,
        ema_span=cfg.adaptive_ema_span,
        max_daily_k_step=cfg.adaptive_max_daily_k_step,
        rebalance_buffer_mult=cfg.adaptive_rebalance_buffer_mult,
        enforce_star_200_lot=cfg.enforce_star_200_lot,
        max_adv_pct=cfg.max_adv_pct,
        commission_bps=cfg.commission_bps,
        slippage_bps=cfg.slippage_bps,
        stamp_duty_bps=cfg.stamp_duty_bps,
        shield_cost_bps=cfg.effective_shield_cost_bps,
        impact_coeff=cfg.impact_coeff,
        open_window_adv_frac=cfg.open_window_adv_frac,
        exec_adv_eval=exec_adv_lag[eval_mask] if cfg.use_lagged_exec_adv else None,
        raw_price_eval=raw_price_est[eval_mask] if (cfg.use_raw_price_proxy and raw_price_est is not None) else None,
        sh_on_eval=sh_on_eval,
        sh_intra_eval=sh_intra_eval,
        sync_held_age_to_executed=True,
        rebalance_every_days=int(getattr(cfg, "rebalance_every_days", 1)),
        trading_days_per_year=cfg.trading_days_per_year,
    )

    eval_dates = all_dates[eval_mask]
    tot_ser = pd.Series(sim_out["tot_ret"], index=eval_dates)
    eq_ser = pd.Series(sim_out["eq_ret"], index=eval_dates)
    is_cutoff = pd.Timestamp(ensure_utc(cfg.is_end))
    is_slice = np.asarray(eval_dates <= is_cutoff, dtype=bool)
    post_slice = np.asarray(eval_dates > is_cutoff, dtype=bool)

    out: dict[str, Any] = {
        "metrics_full": compute_perf_summary(tot_ser, cfg.trading_days_per_year),
        "metrics_is": compute_perf_summary(tot_ser.iloc[is_slice], cfg.trading_days_per_year) if np.any(is_slice) else {},
        "metrics_post2022": compute_perf_summary(tot_ser.iloc[post_slice], cfg.trading_days_per_year) if np.any(post_slice) else {},
        "metrics_equity_only": compute_perf_summary(eq_ser, cfg.trading_days_per_year),
        "annual_turnover": round(float(sim_out["ann_to"]), 2),
        "yearly_returns": {str(k): float(v) for k, v in compute_yearly_returns(tot_ser).items()},
    }

    if delisted_start_col is not None:
        w_eval = sim_out["equity_weights"]
        n_del = len(symbols) - delisted_start_col
        w_del = w_eval[:, delisted_start_col:]
        traded_del = panel_data["traded"][eval_mask, delisted_start_col:].astype(bool)
        ret_del = panel_data["returns"][eval_mask, delisted_start_col:].astype(np.float64)
        ever_bought_cols = np.flatnonzero((w_del > 1e-4).any(axis=0))

        haircut_ser = tot_ser.copy()
        bought_records: list[dict[str, Any]] = []
        trapped_events = 0
        for rel_j in ever_bought_cols:
            sym = symbols[delisted_start_col + int(rel_j)]
            held_ts = np.flatnonzero(w_del[:, rel_j] > 1e-4)
            tr_ts = np.flatnonzero(traded_del[:, rel_j])
            last_trade_t = int(tr_ts[-1]) if len(tr_ts) else -1
            last_held_t = int(held_ts[-1])
            days_before_delist = last_trade_t - last_held_t if last_trade_t >= 0 else 999
            is_trapped = days_before_delist <= 15
            if is_trapped:
                trapped_events += 1
                pen = float(w_del[last_held_t, rel_j]) * 0.50
                haircut_ser.iloc[last_held_t] = float(haircut_ser.iloc[last_held_t]) - pen
            next_r = np.where(
                held_ts + 1 < len(eval_dates),
                ret_del[np.minimum(held_ts + 1, len(eval_dates) - 1), rel_j],
                0.0,
            )
            next_r = np.where(np.isfinite(next_r), next_r, 0.0)
            cum_stock_ret = float(np.prod(1.0 + next_r) - 1.0)
            bought_records.append(
                {
                    "symbol": sym,
                    "days_held": int(len(held_ts)),
                    "first_held": str(eval_dates[held_ts[0]].date()),
                    "last_held": str(eval_dates[last_held_t].date()),
                    "last_traded_date": str(eval_dates[last_trade_t].date()) if last_trade_t >= 0 else "N/A",
                    "days_before_delist": int(days_before_delist),
                    "trapped_near_delist": is_trapped,
                    "approx_cum_ret_pct": round(cum_stock_ret * 100.0, 2),
                }
            )
        out["delisted_diagnostics"] = {
            "total_delisted_added": n_del,
            "delisted_ever_bought_count": len(bought_records),
            "delisted_trapped_within_15d_of_delist": trapped_events,
            "total_delisted_stock_days_held": int(np.sum(w_del > 1e-4)),
            "total_portfolio_stock_days_held": int(np.sum(w_eval > 1e-4)),
            "delisted_share_of_holding_days_pct": round(
                100.0 * float(np.sum(w_del > 1e-4)) / max(float(np.sum(w_eval > 1e-4)), 1.0), 3
            ),
            "metrics_with_extra_50pct_trap_haircut_full": compute_perf_summary(haircut_ser, cfg.trading_days_per_year),
            "metrics_with_extra_50pct_trap_haircut_post2022": (
                compute_perf_summary(haircut_ser.iloc[post_slice], cfg.trading_days_per_year) if np.any(post_slice) else {}
            ),
            "bought_delisted_stocks": bought_records,
        }
    return out


def _load_aug_work(work_dir: Path) -> tuple[Any, np.ndarray, dict[int, np.ndarray], np.ndarray, pd.DatetimeIndex]:
    from myquant.equities.features import EXTENDED_SMALLCAP_FEATURE_NAMES, PackedFeatureMatrix

    with np.load(work_dir / "packed_features.npz", allow_pickle=False) as zf:
        shp = tuple(int(x) for x in zf["shape"])
        X = PackedFeatureMatrix(
            values=zf["values"],
            offsets=zf["offsets"],
            row_t=zf["row_t"],
            col_s=zf["col_s"],
            shape_ts=(shp[0], shp[1]),
            feature_names=tuple(EXTENDED_SMALLCAP_FEATURE_NAMES),
        )
    with np.load(work_dir / "targets_and_masks.npz", allow_pickle=False) as zt:
        sc40 = zt["smallcap_pool"]
        vol20 = zt["vol_20"]
        dates = pd.DatetimeIndex(pd.to_datetime(zt["dates_ns"], unit="ns", utc=True))
        bind_tgts = {h: zt[f"bind_tgt_{h}"] for h in (5, 10, 20)}
    return X, sc40, bind_tgts, vol20, dates


def main() -> None:
    from myquant.core.utils import ensure_utc
    from myquant.equities.config import DEFAULT_EQUITY_DATA_DIR, DEFAULT_MACRO_ETF_DIR
    from myquant.equities.features import build_packed_smallcap_features, rolling_mean
    from myquant.equities.macro_shield import (
        build_macro_shield,
        build_macro_shield_aligned,
        compute_bear_regime,
        compute_equity_risk_budget_for_config,
        compute_liquidity_regime_signals,
    )
    from myquant.equities.models import (
        build_beta_ind_residual_target,
        build_open_to_open_target,
        build_training_targets,
        combine_asymmetric_classifier_horizons,
        combine_gbdt_horizons,
        neutralize_cross_section_styles,
        probit_rank_score,
        run_walkforward_asym_binary_gbdt,
        run_walkforward_gbdt,
        train_smallcap_ml_ensemble,
    )
    from myquant.equities.strategy import build_buffered_topk_weights
    from myquant.equities.universe import build_causal_liquid_universe

    parser = argparse.ArgumentParser(description="Run zero-cost delisted-stock survivorship-bias audit.")
    parser.add_argument("--equity-data-dir", type=Path, default=DEFAULT_EQUITY_DATA_DIR)
    parser.add_argument("--etf-dir", type=Path, default=DEFAULT_MACRO_ETF_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--max-workers", type=int, default=12)
    parser.add_argument("--n-seeds", type=int, default=2)
    parser.add_argument("--refit-months", type=int, default=2)
    parser.add_argument(
        "--parsimonious",
        action="store_true",
        help="Use style-neutralized low-turnover parsimonious_production config for `full_right_tail` audit.",
    )
    parser.add_argument(
        "--all-weather",
        action="store_true",
        help="Use institutional all_weather_production config for `full_right_tail` audit.",
    )
    parser.add_argument(
        "--step",
        choices=("prepare", "full_right_tail", "aug_features", "aug_m1", "aug_m2", "aug_m3_a", "aug_m3_b", "aug_m3_eval"),
        default="full_right_tail",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    n_threads = max(1, min(os.cpu_count() or 2, 4))
    aug_dir = args.cache_dir / "augmented_npz"
    work_dir = args.cache_dir / "aug_work"
    manifest_path = args.cache_dir / "delisted_manifest.json"

    print("=" * 95)
    print(
        f"MYQUANT ZERO-COST SURVIVORSHIP-BIAS AUDIT "
        f"(step={args.step}, all_weather={args.all_weather}, parsimonious={args.parsimonious}, "
        f"num_threads={n_threads}, n_seeds={args.n_seeds}, refit_months={args.refit_months})"
    )
    print("=" * 95)

    def _run_prepare() -> dict[str, Any]:
        cfg_base = SmallCapMLConfig(
            equity_data_dir=args.equity_data_dir,
            macro_etf_dir=args.etf_dir,
            num_threads=n_threads,
            n_seeds=args.n_seeds,
            refit_months=args.refit_months,
        )
        panel_data, hetero_data, hetero_extra_data, dates = load_equity_research_data(cfg_base)
        active_syms = set(str(s) for s in panel_data["symbols"])
        n_orig_loc = len(active_syms)
        print(f"Loaded production panel: {len(dates)} days x {n_orig_loc} active symbols.", flush=True)

        meta_df, pit_df = discover_delisted_a_shares(active_syms, args.cache_dir)
        delist_ohlcv = fetch_delisted_ohlcv(meta_df["symbol"].tolist(), args.cache_dir, max_workers=args.max_workers)
        aug_panel, aug_hetero, aug_extra, valid_del = build_augmented_panels(
            panel_data, hetero_data, hetero_extra_data, dates, meta_df, pit_df, delist_ohlcv
        )
        del panel_data, hetero_data, hetero_extra_data, delist_ohlcv, pit_df
        gc.collect()

        aug_dir.mkdir(parents=True, exist_ok=True)
        print(f"Saving uncompressed augmented archives to {aug_dir}...", flush=True)
        np.savez(aug_dir / cfg_base.panel_filename, **aug_panel)
        del aug_panel
        gc.collect()
        np.savez(aug_dir / cfg_base.hetero_filename, **aug_hetero)
        del aug_hetero
        gc.collect()
        np.savez(aug_dir / cfg_base.hetero_extra_filename, **aug_extra)
        del aug_extra
        gc.collect()

        man = {
            "active_symbols": n_orig_loc,
            "delisted_discovered": len(meta_df),
            "delisted_with_valid_history": len(valid_del),
            "valid_delisted_symbols": valid_del,
        }
        manifest_path.write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"Prepared augmented dataset: {n_orig_loc} active + {len(valid_del)} delisted "
            f"= {n_orig_loc + len(valid_del)} total symbols ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
        return man

    if args.step == "prepare":
        _run_prepare()
        return

    if args.step == "full_right_tail":
        if not manifest_path.exists() or not (aug_dir / "research_panel_2018_2026.npz").exists():
            manifest = _run_prepare()
        else:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        n_orig = int(manifest["active_symbols"])
        cfg_kw: dict[str, object] = dict(
            equity_data_dir=aug_dir,
            macro_etf_dir=args.etf_dir,
            num_threads=n_threads,
            n_seeds=args.n_seeds,
            refit_months=args.refit_months,
        )
        if args.all_weather:
            cfg_rt = SmallCapMLConfig.all_weather_production(**cfg_kw)
        elif args.parsimonious:
            cfg_rt = SmallCapMLConfig.parsimonious_production(**cfg_kw)
        else:
            cfg_rt = SmallCapMLConfig(**cfg_kw)  # type: ignore[arg-type]

        panel_data, hetero_data, hetero_extra_data, all_dates = load_equity_research_data(cfg_rt)
        eval_mask = np.asarray(all_dates >= pd.Timestamp(ensure_utc(cfg_rt.eval_start)), dtype=bool)
        sw_l1 = panel_data["sw_l1"]
        uniq_ind, ind_codes = np.unique(np.where(sw_l1 == "", "_OTHER", sw_l1), return_inverse=True)
        n_ind = len(uniq_ind)

        univ = build_causal_liquid_universe(panel_data, hetero_data, hetero_extra_data, all_dates, cfg_rt)
        del_tr = panel_data["traded"][eval_mask, n_orig:].astype(bool)
        del_base = univ.base_liquid[eval_mask, n_orig:]
        del_sc = univ.smallcap_pool[eval_mask, n_orig:]
        del_trad = univ.tradable_universe[eval_mask, n_orig:]
        filter_audit = {
            "delisted_total": int(del_tr.shape[1]),
            "delisted_traded_stock_days": int(del_tr.sum()),
            "delisted_passed_base_liquid_days": int(del_base.sum()),
            "delisted_passed_smallcap_pool_days": int(del_sc.sum()),
            "delisted_passed_tradable_days": int(del_trad.sum()),
            "delisted_blocked_by_causal_filters_pct": round(
                100.0 * (1.0 - float(del_trad.sum()) / max(float(del_tr.sum()), 1.0)), 2
            ),
            "delisted_ever_in_tradable_count": int(del_trad.any(axis=0).sum()),
        }
        print("  [FILTER AUDIT]", json.dumps(filter_audit, ensure_ascii=False), flush=True)

        X_packed = build_packed_smallcap_features(
            panel_data,
            hetero_data,
            hetero_extra_data,
            univ.base_liquid,
            univ.smallcap_pool,
            univ.pv_mv,
            feature_set=cfg_rt.feature_set,
        )
        del hetero_data, hetero_extra_data
        gc.collect()

        open_p = panel_data["open"].astype(np.float64)
        close_p = panel_data["close"].astype(np.float64)
        ret = panel_data["returns"].astype(np.float64)
        traded = panel_data["traded"].astype(bool)

        _, train_tgts = build_training_targets(
            open_p,
            ret,
            traded,
            univ.limit_up_open,
            univ.smallcap_pool,
            ind_codes,
            n_ind,
            cfg_rt,
            limit_down_open=univ.limit_down_open,
            pv_mv=univ.pv_mv,
            amt_20=univ.amt_20,
            vol_20=univ.vol_20,
        )
        scores = train_smallcap_ml_ensemble(
            X_packed,
            univ.smallcap_pool,
            train_tgts,
            univ.vol_20,
            all_dates,
            cfg_rt,
            predict_start_idx=0,
            verbose=True,
        )
        sc_ens = scores["probit_ensemble"]
        if bool(getattr(cfg_rt, "neutralize_score_styles", False)):
            sc_ens = neutralize_cross_section_styles(
                sc_ens,
                univ.smallcap_pool,
                ind_codes,
                n_ind,
                univ.pv_mv,
                univ.amt_20,
                univ.vol_20,
                min_pool_obs=20,
            )
        sc_smooth = rolling_mean(sc_ens, cfg_rt.score_smooth_days, min_p=1) if cfg_rt.score_smooth_days > 1 else sc_ens
        del X_packed, train_tgts, scores, sc_ens
        gc.collect()

        univ_limits = (univ.limit_up, univ.limit_down, univ.limit_up_open, univ.limit_down_open)
        trad_active_only = univ.tradable_universe.copy()
        trad_active_only[:, n_orig:] = False

        def _eval_config_pair(cfg_eval: SmallCapMLConfig, label: str) -> dict[str, Any]:
            reg_b, _, _, _, _ = compute_equity_risk_budget_for_config(
                close_p,
                ret,
                traded,
                univ.base_liquid,
                univ.mv_rank,
                univ.limit_down,
                all_dates,
                cfg_eval,
                margin_balance=panel_data.get("margin_balance"),
                margin_buy=panel_data.get("margin_buy"),
                amount=panel_data.get("amount"),
            )
            s_cc, s_on, s_intra, _, _ = build_macro_shield_aligned(all_dates, cfg_eval)
            print(f"\n[EVAL {label} 1/2] Survivorship-Free (active + delisted)...", flush=True)
            r_aug = _eval_adaptive_survivorship(
                sc_smooth,
                panel_data,
                all_dates,
                eval_mask,
                univ.tradable_universe,
                univ.vol_20,
                univ.raw_price_est,
                univ_limits,
                reg_b,
                s_cc[eval_mask],
                s_on[eval_mask],
                s_intra[eval_mask],
                cfg_eval,
                delisted_start_col=n_orig,
            )
            print(f"[EVAL {label} 2/2] Active-Only Counterfactual (masking delisted)...", flush=True)
            r_cf = _eval_adaptive_survivorship(
                sc_smooth,
                panel_data,
                all_dates,
                eval_mask,
                trad_active_only,
                univ.vol_20,
                univ.raw_price_est,
                univ_limits,
                reg_b,
                s_cc[eval_mask],
                s_on[eval_mask],
                s_intra[eval_mask],
                cfg_eval,
                delisted_start_col=None,
            )
            f_delta = round(
                float(r_aug["metrics_full"].get("CAGR%", 0.0)) - float(r_cf["metrics_full"].get("CAGR%", 0.0)), 2
            )
            p_delta = (
                round(
                    float(r_aug["metrics_post2022"].get("CAGR%", 0.0))
                    - float(r_cf["metrics_post2022"].get("CAGR%", 0.0)),
                    2,
                )
                if (r_aug["metrics_post2022"] and r_cf["metrics_post2022"])
                else 0.0
            )
            return {
                "survivorship_free": r_aug,
                "active_only_counterfactual": r_cf,
                "cagr_delta_vs_counterfactual_full_pct": f_delta,
                "cagr_delta_vs_counterfactual_post2022_pct": p_delta,
            }

        mode_lbl = (
            "all_weather_production"
            if args.all_weather
            else ("parsimonious_production" if args.parsimonious else "right_tail_extratrees_adaptive_ew")
        )
        primary_eval = _eval_config_pair(cfg_rt, mode_lbl)
        res_aug = primary_eval["survivorship_free"]
        res_active_cf = primary_eval["active_only_counterfactual"]
        full_delta = primary_eval["cagr_delta_vs_counterfactual_full_pct"]
        post_delta = primary_eval["cagr_delta_vs_counterfactual_post2022_pct"]

        companion_evals: dict[str, Any] = {}
        if args.parsimonious and not args.all_weather:
            cfg_comp = SmallCapMLConfig.all_weather_production(**cfg_kw)
            companion_evals["all_weather_production"] = _eval_config_pair(cfg_comp, "all_weather_production")
        elif args.all_weather:
            cfg_comp = SmallCapMLConfig.parsimonious_production(**cfg_kw)
            companion_evals["parsimonious_production"] = _eval_config_pair(cfg_comp, "parsimonious_production")

        report_rt = {
            "mode": mode_lbl,
            "active_symbols": n_orig,
            "delisted_discovered": manifest["delisted_discovered"],
            "delisted_with_valid_history": manifest["delisted_with_valid_history"],
            "delisted_filter_audit": filter_audit,
            "active_only_counterfactual": res_active_cf,
            "survivorship_free": res_aug,
            "cagr_delta_vs_counterfactual_full_pct": full_delta,
            "cagr_delta_vs_counterfactual_post2022_pct": post_delta,
            "companion_architectures": companion_evals,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(report_rt, indent=2, ensure_ascii=False), encoding="utf-8")
        print("=" * 95)
        print(f"[{mode_lbl}] SURVIVORSHIP-FREE FULL     : {res_aug['metrics_full']}")
        print(f"[{mode_lbl}] SURVIVORSHIP-FREE POST2022 : {res_aug['metrics_post2022']}")
        print(f"[{mode_lbl}] ACTIVE-ONLY CF FULL        : {res_active_cf['metrics_full']}")
        print(f"[{mode_lbl}] ACTIVE-ONLY CF POST2022    : {res_active_cf['metrics_post2022']}")
        print(f"[{mode_lbl}] CAGR DELTA (FULL / POST22) : {full_delta:+.2f}% / {post_delta:+.2f}%")
        for comp_name, comp_res in companion_evals.items():
            c_aug = comp_res["survivorship_free"]
            c_cf = comp_res["active_only_counterfactual"]
            print("-" * 95)
            print(f"[{comp_name}] SURVIVORSHIP-FREE FULL     : {c_aug['metrics_full']}")
            print(f"[{comp_name}] SURVIVORSHIP-FREE POST2022 : {c_aug['metrics_post2022']}")
            print(f"[{comp_name}] ACTIVE-ONLY CF FULL        : {c_cf['metrics_full']}")
            print(f"[{comp_name}] ACTIVE-ONLY CF POST2022    : {c_cf['metrics_post2022']}")
            print(
                f"[{comp_name}] CAGR DELTA (FULL / POST22) : "
                f"{comp_res['cagr_delta_vs_counterfactual_full_pct']:+.2f}% / "
                f"{comp_res['cagr_delta_vs_counterfactual_post2022_pct']:+.2f}%"
            )
        print(f"Full report saved -> {args.report_out}")
        print("=" * 95)
        return

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    n_orig = int(manifest["active_symbols"])
    cfg = SmallCapMLConfig.legacy_lowvol_baseline(
        equity_data_dir=aug_dir,
        macro_etf_dir=args.etf_dir,
        num_threads=n_threads,
        n_seeds=args.n_seeds,
        refit_months=args.refit_months,
    )
    work_dir.mkdir(parents=True, exist_ok=True)

    if args.step == "aug_features":
        needed_keys = {
            "dates_ns", "symbols", "sw_l1", "board", "days_since_ipo",
            "open", "high", "low", "close", "volume", "amount", "returns",
            "volatility", "traded", "eligible", "turnover_rate", "outstanding_share",
            "val_total_mv", "val_circ_mv", "val_pe_ttm", "val_pb", "val_ps",
            "val_pcf", "val_peg", "margin_balance", "margin_buy",
        }
        with np.load(cfg.panel_path, allow_pickle=False) as zp:
            panel_data = {k: zp[k] for k in zp.files if k in needed_keys}
        all_dates = pd.DatetimeIndex(pd.to_datetime(panel_data["dates_ns"], unit="ns", utc=True))
        sw_l1 = panel_data["sw_l1"]
        uniq_ind, ind_codes = np.unique(np.where(sw_l1 == "", "_OTHER", sw_l1), return_inverse=True)
        n_ind = len(uniq_ind)

        with np.load(cfg.hetero_path, allow_pickle=True) as zh1, np.load(cfg.hetero_extra_path, allow_pickle=True) as zh2:
            univ = build_causal_liquid_universe(panel_data, zh1, zh2, all_dates, cfg)
            eval_mask = np.asarray(all_dates >= pd.Timestamp(ensure_utc(cfg.eval_start)), dtype=bool)
            del_tr = panel_data["traded"][eval_mask, n_orig:].astype(bool)
            del_base = univ.base_liquid[eval_mask, n_orig:]
            del_sc = univ.smallcap_pool[eval_mask, n_orig:]
            del_trad = univ.tradable_universe[eval_mask, n_orig:]
            del_st = univ.st_causal[eval_mask, n_orig:]
            del_dist = univ.distress_causal[eval_mask, n_orig:]
            filter_audit = {
                "delisted_total": int(del_tr.shape[1]),
                "delisted_traded_stock_days": int(del_tr.sum()),
                "delisted_passed_base_liquid_days": int(del_base.sum()),
                "delisted_passed_smallcap_pool_days": int(del_sc.sum()),
                "delisted_passed_tradable_days": int(del_trad.sum()),
                "delisted_blocked_by_causal_filters_pct": round(
                    100.0 * (1.0 - float(del_trad.sum()) / max(float(del_tr.sum()), 1.0)), 2
                ),
                "delisted_flagged_causal_st_days": int((del_tr & del_st).sum()),
                "delisted_flagged_pit_distress_days": int((del_tr & del_dist).sum()),
                "delisted_ever_in_tradable_count": int(del_trad.any(axis=0).sum()),
            }
            (work_dir / "delisted_filter_audit.json").write_text(
                json.dumps(filter_audit, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print("  [FILTER AUDIT]", json.dumps(filter_audit, ensure_ascii=False), flush=True)

            pf_path = work_dir / "packed_features.npz"
            if pf_path.exists():
                print(f"  [CACHE] Reusing existing {pf_path} ({pf_path.stat().st_size / 1e9:.2f} GB)", flush=True)
            else:
                X = build_packed_smallcap_features(
                    panel_data, zh1, zh2, univ.base_liquid, univ.smallcap_pool, univ.pv_mv, feature_set=cfg.feature_set
                )
                print(f"  Packed features ready: shape={X.shape}, size={X.nbytes / 1e9:.2f} GB ({time.perf_counter() - t0:.1f}s)", flush=True)
                np.savez(
                    pf_path,
                    values=X.values,
                    row_t=X.row_t,
                    col_s=X.col_s,
                    offsets=X.offsets,
                    shape=np.array(X.shape, dtype=np.int64),
                )
                del X
                gc.collect()

        open_p = panel_data["open"].astype(np.float64)
        ret = panel_data["returns"].astype(np.float64)
        traded = panel_data["traded"].astype(bool)
        raw_tgts = {h: build_open_to_open_target(open_p, traded, univ.limit_up_open, h) for h in cfg.horizons}
        bind_tgts = {
            h: build_beta_ind_residual_target(raw_tgts[h], ret, traded, univ.smallcap_pool, ind_codes, n_ind).astype(np.float32)
            for h in cfg.horizons
        }
        np.savez(
            work_dir / "targets_and_masks.npz",
            dates_ns=panel_data["dates_ns"],
            base_liquid=univ.base_liquid,
            smallcap_pool=univ.smallcap_pool,
            tradable_universe=univ.tradable_universe,
            mv_rank=univ.mv_rank.astype(np.float32),
            vol_20=univ.vol_20.astype(np.float32),
            limit_up=univ.limit_up,
            limit_down=univ.limit_down,
            limit_up_open=univ.limit_up_open,
            limit_down_open=univ.limit_down_open,
            bind_tgt_5=bind_tgts[5],
            bind_tgt_10=bind_tgts[10],
            bind_tgt_20=bind_tgts[20],
        )
        print(f"Saved aug_features checkpoint -> {work_dir} ({time.perf_counter() - t0:.1f}s)", flush=True)
        return

    if args.step == "aug_m1":
        X, sc40, bind_tgts, vol20, dates = _load_aug_work(work_dir)
        p_lgbm = run_walkforward_gbdt(
            X, sc40, sc40, bind_tgts, vol20.astype(np.float64), dates,
            refit_months=cfg.refit_months, train_window=cfg.train_window, half_life=cfg.half_life,
            max_depth=cfg.lgbm_max_depth, num_leaves=cfg.lgbm_num_leaves,
            min_data_in_leaf=cfg.lgbm_min_data_in_leaf, feature_fraction=0.45,
            lambda_l2=cfg.lgbm_lambda_l2, n_rounds=cfg.lgbm_n_rounds, n_seeds=cfg.n_seeds, extra_trees=False,
            num_threads=cfg.num_threads, predict_start_idx=0, tag="lgbm_regression", verbose=True,
        )
        sc_lgbm = combine_gbdt_horizons(p_lgbm, sc40, horizons=cfg.horizons, horizon_weights=cfg.horizon_weights)
        np.save(work_dir / "sc_lgbm.npy", sc_lgbm.astype(np.float32))
        print(f"Saved sc_lgbm.npy ({time.perf_counter() - t0:.1f}s)", flush=True)
        return

    if args.step == "aug_m2":
        X, sc40, bind_tgts, vol20, dates = _load_aug_work(work_dir)
        p_et = run_walkforward_gbdt(
            X, sc40, sc40, bind_tgts, vol20.astype(np.float64), dates,
            refit_months=cfg.refit_months, train_window=cfg.train_window, half_life=cfg.half_life,
            max_depth=cfg.et_max_depth, num_leaves=cfg.et_num_leaves,
            min_data_in_leaf=cfg.et_min_data_in_leaf, feature_fraction=0.35,
            lambda_l2=cfg.et_lambda_l2, n_rounds=cfg.et_n_rounds, n_seeds=cfg.n_seeds, extra_trees=True,
            num_threads=cfg.num_threads, predict_start_idx=0, tag="extratrees_regression", verbose=True,
        )
        sc_et = combine_gbdt_horizons(p_et, sc40, horizons=cfg.horizons, horizon_weights=cfg.horizon_weights)
        np.save(work_dir / "sc_et.npy", sc_et.astype(np.float32))
        print(f"Saved sc_et.npy ({time.perf_counter() - t0:.1f}s)", flush=True)
        return

    if args.step in ("aug_m3_a", "aug_m3_b"):
        h_one = 5 if args.step == "aug_m3_a" else 10
        X, sc40, bind_tgts, vol20, dates = _load_aug_work(work_dir)
        p_sub = run_walkforward_asym_binary_gbdt(
            X, sc40, sc40, {h_one: bind_tgts[h_one]}, vol20.astype(np.float64), dates,
            refit_months=cfg.refit_months, train_window=cfg.train_window, half_life=cfg.half_life,
            extra_trees=True, max_depth=cfg.et_max_depth, num_leaves=cfg.et_num_leaves,
            min_data_in_leaf=cfg.et_min_data_in_leaf, feature_fraction=0.35,
            lambda_l2=cfg.et_lambda_l2, n_rounds=cfg.et_n_rounds, n_seeds=cfg.n_seeds,
            num_threads=cfg.num_threads, predict_start_idx=0, tag=f"asym_cls_h{h_one}", verbose=True,
        )
        np.savez(work_dir / f"p_cls_h{h_one}.npz", **p_sub)
        print(f"Saved p_cls_h{h_one}.npz ({time.perf_counter() - t0:.1f}s)", flush=True)
        return

    if args.step == "aug_m3_eval":
        cls_path = work_dir / "sc_cls.npy"
        if cls_path.exists():
            sc_cls = np.load(cls_path).astype(np.float64)
            with np.load(work_dir / "targets_and_masks.npz", allow_pickle=False) as zt:
                sc40 = zt["smallcap_pool"]
        else:
            X, sc40, bind_tgts, vol20, dates = _load_aug_work(work_dir)
            p_cls: dict[str, np.ndarray] = {}
            for h_prev in (5, 10):
                with np.load(work_dir / f"p_cls_h{h_prev}.npz", allow_pickle=False) as zp_sub:
                    for k_sub in zp_sub.files:
                        p_cls[k_sub] = zp_sub[k_sub]
            p_h20 = run_walkforward_asym_binary_gbdt(
                X, sc40, sc40, {20: bind_tgts[20]}, vol20.astype(np.float64), dates,
                refit_months=cfg.refit_months, train_window=cfg.train_window, half_life=cfg.half_life,
                extra_trees=True, max_depth=cfg.et_max_depth, num_leaves=cfg.et_num_leaves,
                min_data_in_leaf=cfg.et_min_data_in_leaf, feature_fraction=0.35,
                lambda_l2=cfg.et_lambda_l2, n_rounds=cfg.et_n_rounds, n_seeds=cfg.n_seeds,
                num_threads=cfg.num_threads, predict_start_idx=0, tag="asym_cls_h20", verbose=True,
            )
            p_cls.update(p_h20)
            sc_cls = combine_asymmetric_classifier_horizons(
                p_cls, sc40, w_bot=cfg.asym_bot_weight, horizons=cfg.horizons, horizon_weights=cfg.horizon_weights
            )
            np.save(cls_path, sc_cls.astype(np.float32))
            del X, p_cls, p_h20, bind_tgts, vol20
            gc.collect()

        sc_lgbm = np.load(work_dir / "sc_lgbm.npy").astype(np.float64)
        sc_et = np.load(work_dir / "sc_et.npy").astype(np.float64)
        w_lgbm, w_et, w_cls = cfg.model_weights
        sc_ensemble = (
            w_lgbm * probit_rank_score(sc_lgbm, sc40)
            + w_et * probit_rank_score(sc_et, sc40)
            + w_cls * probit_rank_score(sc_cls, sc40)
        )
        del sc_lgbm, sc_et, sc_cls
        gc.collect()

        sc_smooth = rolling_mean(sc_ensemble, cfg.score_smooth_days, min_p=1) if cfg.score_smooth_days > 1 else sc_ensemble
        del sc_ensemble
        gc.collect()

        with np.load(work_dir / "targets_and_masks.npz", allow_pickle=False) as zt:
            base_liquid = zt["base_liquid"]
            tradable_univ = zt["tradable_universe"]
            mv_rank = zt["mv_rank"].astype(np.float64)
            univ_limits = (zt["limit_up"], zt["limit_down"], zt["limit_up_open"], zt["limit_down_open"])

        sim_keys = {
            "dates_ns", "symbols", "sw_l1", "open", "high", "low", "close",
            "volume", "amount", "returns", "volatility", "traded", "eligible",
            "turnover_rate", "outstanding_share", "margin_balance", "margin_buy",
        }
        with np.load(cfg.panel_path, allow_pickle=False) as zp:
            panel_data = {k: zp[k] for k in zp.files if k in sim_keys}
        all_dates = pd.DatetimeIndex(pd.to_datetime(panel_data["dates_ns"], unit="ns", utc=True))
        eval_mask = np.asarray(all_dates >= pd.Timestamp(ensure_utc(cfg.eval_start)), dtype=bool)
        sw_l1 = panel_data["sw_l1"]

        in_bear = compute_bear_regime(
            panel_data["close"].astype(np.float64),
            panel_data["returns"].astype(np.float64),
            panel_data["traded"].astype(bool),
            base_liquid,
            mv_rank,
            univ_limits[1],
            min_dwell=cfg.bear_min_dwell,
            exit_ma20_mult=cfg.bear_exit_ma20_mult,
            exit_breadth_min=cfg.bear_exit_breadth_min,
            exit_confirm_days=cfg.bear_exit_confirm_days,
        )
        bear_fast_exit, frozen_liq = compute_liquidity_regime_signals(
            len(all_dates),
            mode=cfg.liquidity_regime_mode,
            margin_balance=panel_data.get("margin_balance"),
            margin_buy=panel_data.get("margin_buy"),
            amount=panel_data.get("amount"),
            traded=panel_data["traded"].astype(bool),
            z_window=cfg.liquidity_z_window,
            ignite_z=cfg.liquidity_ignite_z,
            market_amount_ignite_z=cfg.market_amount_ignite_z,
            capitulation_margin_chg20=cfg.liquidity_capitulation_margin_chg20,
            capitulation_rebound_z=cfg.liquidity_capitulation_rebound_z,
            frozen_z=cfg.liquidity_frozen_z,
            frozen_confirm_days=cfg.liquidity_frozen_confirm_days,
        )
        sh_ret_all, _, _ = build_macro_shield(all_dates, cfg)
        sh_ret_eval = sh_ret_all[eval_mask]

        print("\n[EVAL 1/2] Simulating Legacy Survivorship-Free Portfolio (active + delisted)...", flush=True)
        w_topk_full = build_buffered_topk_weights(
            sc_smooth, tradable_univ, sw_l1,
            top_k=cfg.top_k, sell_buffer_k=cfg.sell_buffer_k, max_ind_weight=cfg.max_ind_weight,
            min_hold_days=cfg.min_hold_days, check_every=cfg.check_every,
        )
        res_aug = _eval_weights_and_report(
            w_topk_full, panel_data, all_dates, eval_mask,
            in_bear, bear_fast_exit, frozen_liq, univ_limits, sh_ret_eval, cfg,
            delisted_start_col=n_orig,
        )

        print("[EVAL 2/2] Simulating Legacy Active-Only Counterfactual (masking delisted)...", flush=True)
        trad_active_only = tradable_univ.copy()
        trad_active_only[:, n_orig:] = False
        w_topk_active = build_buffered_topk_weights(
            sc_smooth, trad_active_only, sw_l1,
            top_k=cfg.top_k, sell_buffer_k=cfg.sell_buffer_k, max_ind_weight=cfg.max_ind_weight,
            min_hold_days=cfg.min_hold_days, check_every=cfg.check_every,
        )
        res_active_cf = _eval_weights_and_report(
            w_topk_active, panel_data, all_dates, eval_mask,
            in_bear, bear_fast_exit, frozen_liq, univ_limits, sh_ret_eval, cfg,
            delisted_start_col=None,
        )

        filter_audit = json.loads((work_dir / "delisted_filter_audit.json").read_text(encoding="utf-8"))
        full_delta_cf = round(
            float(res_aug["metrics_full"].get("CAGR%", 0.0)) - float(res_active_cf["metrics_full"].get("CAGR%", 0.0)),
            2,
        )
        oos_delta_cf = round(
            float(res_aug["metrics_oos"].get("CAGR%", 0.0)) - float(res_active_cf["metrics_oos"].get("CAGR%", 0.0)),
            2,
        )
        report = {
            "mode": "legacy_lowvol_three_tree_buffered_topk",
            "active_symbols": n_orig,
            "delisted_discovered": manifest["delisted_discovered"],
            "delisted_with_valid_history": manifest["delisted_with_valid_history"],
            "delisted_filter_audit": filter_audit,
            "active_only_counterfactual": res_active_cf,
            "survivorship_free": res_aug,
            "cagr_delta_vs_counterfactual_full_pct": full_delta_cf,
            "cagr_delta_vs_counterfactual_post2022_pct": oos_delta_cf,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print("=" * 95)
        print(f"SURVIVORSHIP-FREE FULL : {res_aug['metrics_full']}")
        print(f"SURVIVORSHIP-FREE POST : {res_aug['metrics_oos']}")
        print(f"ACTIVE-ONLY CF FULL    : {res_active_cf['metrics_full']}")
        print(f"ACTIVE-ONLY CF POST    : {res_active_cf['metrics_oos']}")
        print(f"Full report saved -> {args.report_out}")
        print("=" * 95)


if __name__ == "__main__":
    main()
