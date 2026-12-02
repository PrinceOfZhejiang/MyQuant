"""Annual full-universe maintenance and health audit for MyQuant A-share research archives.

Designed to run once per year (or on demand) from `notebooks/kaggle_annual_maintenance.ipynb`,
sharing the exact same Kaggle Private Dataset as the daily pipeline (`kaggle_daily_full_pipeline.ipynb`):

1. Discover newly listed A-share IPOs (SH/SZ/BJ) using 100% overseas/Kaggle-accessible sources
   (SSE official active lists + EastMoney `stock_yjbb_em` + Tencent `qt.gtimg.cn` frontier scan,
   with zero dependency on `szse.cn`).
2. Fetch full proportional `qfq` OHLCV and live valuation snapshots for newly listed stocks and
   cleanly expand all 3 `.npz` archives (`research_panel`, `hetero_pit_factors`, `hetero_pit_extra`)
   with exact schema, dtype, `days_since_ipo`, `board`, and causal price-limit parity.
3. Refresh full-universe live `is_st` flags and backfill missing Shenwan L1 (`sw_l1`) tags.
4. Reconcile the latest 5 quarters of Point-in-Time (PIT) financial reports (`stock_yjbb_em`)
   chronologically with strict announcement-date causality (`ann_dt <= date`) across both
   existing and newly added stocks.
5. Run a full structural & unit integrity health check before atomically saving all 3 archives.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import akshare as ak
import numpy as np
import pandas as pd

# Allow running directly as `python scripts/equities/annual_panel_maintenance.py`
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from myquant.core.data_loader import fetch_akshare_history, normalize_ohlcv
from myquant.equities.universe import (
    build_causal_limit_masks,
    classify_a_share_board,
    format_a_share_symbol,
)
from update_a_share_panel import (
    DEFAULT_HETERO_EXTRA_PATH,
    DEFAULT_HETERO_PATH,
    DEFAULT_PANEL_PATH,
    _build_symbol_lookup,
    _call_with_retry,
    _canonical_to_tx_code,
    _fetch_tencent_spot_snapshot,
    _normalize_code_to_symbol,
    _now_bjt,
    _quarter_annualize_factor,
    _recent_quarter_ends,
    _save_npz_atomic,
)

# Zero-initialized sparse/event keys when appending brand-new IPO stock columns
_ZERO_INIT_HETERO_KEYS: frozenset[str] = frozenset(
    {
        "lhb_inst_net_5d",
        "lhb_inst_net_20d",
        "lhb_inst_net_60d",
        "lhb_inst_cnt_diff_20d",
        "lhb_neg_hotmoney_20d",
        "yjyg_neg_landmine",
    }
)
_ZERO_INIT_EXTRA_KEYS: frozenset[str] = frozenset(
    {
        "pit_distress_flag",
        "yjyg_turnaround",
    }
)

# Active A-share IPO code prefixes scanned via fast Tencent batch probes (catches SZSE/SSE/BSE IPOs)
_IPO_FRONTIER_PREFIXES: tuple[tuple[str, str, int, int], ...] = (
    ("001", "SZ", 1300, 1550),   # SZSE Main Board recent IPOs
    ("301", "SZ", 301500, 302200),  # ChiNext recent IPOs
    ("603", "SH", 603000, 603999),  # SSE Main Board (603xxx)
    ("605", "SH", 605000, 605700),  # SSE Main Board (605xxx)
    ("688", "SH", 688700, 689050),  # STAR Market recent IPOs
    ("920", "BJ", 920000, 920999),  # BSE unified 920xxx code block
)


def _is_valid_a_share_symbol(sym: str) -> bool:
    """Return True if `sym` is a valid canonical SH/SZ/BJ A-share equity symbol."""
    s = str(sym).strip().upper()
    if "." not in s:
        return False
    code, mkt = s.split(".", 1)
    if len(code) != 6 or not code.isdigit():
        return False
    if mkt == "SH":
        return code.startswith(("600", "601", "603", "605", "688", "689"))
    if mkt == "SZ":
        return code.startswith(("000", "001", "002", "003", "300", "301", "302"))
    if mkt == "BJ":
        return code.startswith(("43", "83", "87", "88", "920"))
    return False


def _build_frontier_candidates(existing_symbols: set[str], *, span: int = 220) -> list[str]:
    """Generate candidate new-IPO symbols around the upper frontier of each active A-share block."""
    by_prefix: dict[tuple[str, str], list[int]] = {}
    for sym in existing_symbols:
        if "." not in sym:
            continue
        code, mkt = sym.split(".", 1)
        if len(code) == 6 and code.isdigit():
            by_prefix.setdefault((code[:3], mkt), []).append(int(code))

    candidates: list[str] = []
    for pfx, mkt, lo_floor, hi_ceil in _IPO_FRONTIER_PREFIXES:
        nums = by_prefix.get((pfx, mkt), [])
        if pfx == "603":
            # 603xxx has sparse gaps; rely primarily on SSE official list & YJBB
            continue
        if nums:
            hi_cur = max(nums)
            start_n = max(lo_floor, hi_cur - 30)
            end_n = min(hi_ceil, hi_cur + span)
        else:
            start_n, end_n = lo_floor, min(hi_ceil, lo_floor + span)
        for num in range(start_n, end_n + 1):
            sym = f"{num:06d}.{mkt}"
            if sym not in existing_symbols and _is_valid_a_share_symbol(sym):
                candidates.append(sym)
    return sorted(set(candidates))


def discover_new_ipo_symbols(
    existing_symbols: list[str] | set[str],
    *,
    yjbb_dfs: dict[str, pd.DataFrame] | None = None,
    probe_frontier: bool = True,
    max_workers: int = 8,
) -> list[str]:
    """Discover newly listed SH/SZ/BJ A-share stocks not yet in `existing_symbols` (overseas-IP safe)."""
    existing_set = {str(s).strip().upper() for s in existing_symbols}
    discovered: set[str] = set()

    # 1. Official SSE Main Board & STAR Market lists (fast and overseas-accessible)
    for board_name in ("主板A股", "科创板"):
        try:
            df_sh = _call_with_retry(lambda b=board_name: ak.stock_info_sh_name_code(symbol=b), retries=2)
            if df_sh is not None and not df_sh.empty:
                code_col = next((c for c in df_sh.columns if "代码" in c), None)
                if code_col:
                    for raw_c in df_sh[code_col].astype(str):
                        c = "".join(ch for ch in raw_c if ch.isdigit()).zfill(6)
                        sym = f"{c}.SH"
                        if _is_valid_a_share_symbol(sym) and sym not in existing_set:
                            discovered.add(sym)
        except Exception as exc:
            print(f"[WARN] SSE active list probe failed ({board_name}): {exc}", flush=True)

    # 2. EastMoney quarterly earnings tables (covers all SH/SZ/BJ issuers)
    if yjbb_dfs:
        for df_y in yjbb_dfs.values():
            if df_y is None or df_y.empty or "股票代码" not in df_y.columns:
                continue
            for raw_c in df_y["股票代码"].astype(str):
                digits = "".join(ch for ch in raw_c if ch.isdigit()).zfill(6)
                if len(digits) != 6:
                    continue
                sym = format_a_share_symbol(digits)
                if _is_valid_a_share_symbol(sym) and sym not in existing_set:
                    discovered.add(sym)

    # 3. Fast Tencent `qt.gtimg.cn` frontier scan (catches brand-new SZSE/SSE/BSE IPOs before first report)
    if probe_frontier:
        frontier_cands = _build_frontier_candidates(existing_set | discovered)
        if frontier_cands:
            try:
                spot_probe = _fetch_tencent_spot_snapshot(frontier_cands, max_workers=max_workers)
                if not spot_probe.empty:
                    for sym, row in spot_probe.iterrows():
                        close_v = float(row.get("close", np.nan))
                        name_s = str(row.get("name", "")).strip()
                        if np.isfinite(close_v) and close_v > 0.0 and name_s and sym not in existing_set:
                            discovered.add(str(sym))
            except Exception as exc:
                print(f"[WARN] Tencent IPO frontier probe failed: {exc}", flush=True)

    return sorted(discovered)


def _fetch_full_history_for_new_symbols(
    new_symbols: list[str],
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    *,
    max_workers: int = 8,
) -> dict[str, pd.DataFrame]:
    """Fetch proportional `qfq` daily OHLCV history for newly listed symbols (Tencent primary, Sina fallback)."""
    if not new_symbols:
        return {}
    s_dt = start_date.to_pydatetime()
    e_dt = (end_date + timedelta(days=1)).to_pydatetime()
    s_tx = s_dt.strftime("%Y%m%d")
    e_tx = e_dt.strftime("%Y%m%d")
    out: dict[str, pd.DataFrame] = {}

    def _fetch_one(sym: str) -> tuple[str, pd.DataFrame | None]:
        tx_code = _canonical_to_tx_code(sym)
        if tx_code is not None and hasattr(ak, "stock_zh_a_hist_tx"):
            for attempt in range(2):
                try:
                    raw = ak.stock_zh_a_hist_tx(symbol=tx_code, start_date=s_tx, end_date=e_tx, adjust="qfq")
                    if raw is not None and not raw.empty:
                        df = normalize_ohlcv(raw)
                        if not df.empty:
                            return sym, df
                except Exception:
                    if attempt == 0:
                        time.sleep(0.3)
        for attempt in range(2):
            try:
                raw = fetch_akshare_history(sym, s_dt, e_dt)
                df = normalize_ohlcv(raw)
                if not df.empty:
                    return sym, df
            except Exception:
                if attempt == 0:
                    time.sleep(0.3)
        return sym, None

    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        futs = [pool.submit(_fetch_one, s) for s in new_symbols]
        for fut in as_completed(futs):
            sym, df = fut.result()
            if df is not None and not df.empty:
                out[sym] = df
    return out


def expand_archives_with_new_symbols(
    panel_dict: dict[str, np.ndarray],
    hetero_dict: dict[str, np.ndarray],
    extra_dict: dict[str, np.ndarray],
    new_symbols: list[str],
    hist_map: dict[str, pd.DataFrame],
    spot_df: pd.DataFrame | None = None,
    *,
    sw_l1_map: dict[str, str] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], list[str]]:
    """Pure deterministic merger that appends newly listed A-share stocks across all 3 `.npz` archives."""
    existing_set = {str(s) for s in panel_dict["symbols"]}
    dates = pd.DatetimeIndex(pd.to_datetime(panel_dict["dates_ns"], unit="ns", utc=True)).normalize()
    date_to_idx = {d: i for i, d in enumerate(dates)}
    n_t = len(dates)
    old_n = int(panel_dict["symbols"].shape[0])

    valid_new: list[str] = []
    for sym in sorted(set(new_symbols)):
        if sym in existing_set or not _is_valid_a_share_symbol(sym):
            continue
        df = hist_map.get(sym)
        if df is None or df.empty:
            continue
        # Require at least 1 overlapping session inside the panel calendar with positive close & volume
        has_bar = False
        for d, row in df.iterrows():
            dn = (pd.Timestamp(d).tz_localize("UTC") if pd.Timestamp(d).tzinfo is None else pd.Timestamp(d).tz_convert("UTC")).normalize()
            if dn in date_to_idx:
                c_v = float(row.get("close", np.nan))
                v_v = float(row.get("volume", np.nan))
                if np.isfinite(c_v) and c_v > 0.0 and np.isfinite(v_v) and v_v > 0.0:
                    has_bar = True
                    break
        if has_bar:
            valid_new.append(sym)

    if not valid_new:
        return dict(panel_dict), dict(hetero_dict), dict(extra_dict), []

    m = len(valid_new)
    known_sw = {str(x) for x in panel_dict["sw_l1"] if str(x).strip()} if "sw_l1" in panel_dict else set()

    # Build (n_t, m) blocks for newly added symbols
    new_open = np.full((n_t, m), np.nan, dtype=np.float32)
    new_high = np.full((n_t, m), np.nan, dtype=np.float32)
    new_low = np.full((n_t, m), np.nan, dtype=np.float32)
    new_close = np.full((n_t, m), np.nan, dtype=np.float32)
    new_vol = np.full((n_t, m), np.nan, dtype=np.float32)
    new_amt = np.full((n_t, m), np.nan, dtype=np.float32)
    new_turn = np.full((n_t, m), np.nan, dtype=np.float32)
    new_os = np.full((n_t, m), np.nan, dtype=np.float32)
    new_ipo = np.full((n_t, m), np.nan, dtype=np.float32)
    new_tmv = np.full((n_t, m), np.nan, dtype=np.float32)
    new_cmv = np.full((n_t, m), np.nan, dtype=np.float32)
    new_pe = np.full((n_t, m), np.nan, dtype=np.float32)
    new_pb = np.full((n_t, m), np.nan, dtype=np.float32)

    new_boards = np.array([classify_a_share_board(s.split(".")[0]) for s in valid_new], dtype="<U16")
    new_tiers = np.array(["micro_other"] * m, dtype="<U16")
    new_st = np.zeros(m, dtype=np.bool_)
    new_sw = np.array([""] * m, dtype="<U16")

    for j, sym in enumerate(valid_new):
        df = hist_map[sym]
        first_dt: pd.Timestamp | None = None
        last_pos = -1
        for d, row in df.iterrows():
            ts = pd.Timestamp(d)
            dn = (ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")).normalize()
            pos = date_to_idx.get(dn)
            if pos is None:
                continue
            c_v = float(row.get("close", np.nan))
            v_v = float(row.get("volume", np.nan))
            if not (np.isfinite(c_v) and c_v > 0.0):
                continue
            o_v = float(row.get("open", c_v))
            o_v = o_v if (np.isfinite(o_v) and o_v > 0.0) else c_v
            h_v = float(row.get("high", max(o_v, c_v)))
            l_v = float(row.get("low", min(o_v, c_v)))
            h_v = max(h_v if (np.isfinite(h_v) and h_v > 0.0) else max(o_v, c_v), o_v, c_v)
            l_v = min(l_v if (np.isfinite(l_v) and l_v > 0.0) else min(o_v, c_v), o_v, c_v)

            new_open[pos, j] = np.float32(o_v)
            new_high[pos, j] = np.float32(h_v)
            new_low[pos, j] = np.float32(l_v)
            new_close[pos, j] = np.float32(c_v)
            if np.isfinite(v_v) and v_v > 0.0:
                new_vol[pos, j] = np.float32(v_v)
                a_v = float(row["amount"]) if ("amount" in row and pd.notna(row["amount"]) and float(row["amount"]) > 0.0) else (c_v * v_v)
                new_amt[pos, j] = np.float32(a_v)
            if "turnover" in row and pd.notna(row["turnover"]):
                tr_v = float(row["turnover"])
                if np.isfinite(tr_v) and tr_v > 0.0:
                    new_turn[pos, j] = np.float32(tr_v / 100.0 if tr_v > 1.0 else tr_v)
            if first_dt is None or dn < first_dt:
                first_dt = dn
            if pos > last_pos:
                last_pos = pos

        if first_dt is not None:
            for t_i in range(n_t):
                if dates[t_i] >= first_dt:
                    new_ipo[t_i, j] = np.float32(max(0, int((dates[t_i] - first_dt).days)))

        # Anchor live spot metadata & backward-scale valuation multiples across the new stock's traded history
        if spot_df is not None and not spot_df.empty and sym in spot_df.index:
            srow = spot_df.loc[sym]
            if "is_st" in srow and pd.notna(srow["is_st"]):
                new_st[j] = bool(srow["is_st"])
            elif "name" in srow and pd.notna(srow["name"]):
                nm = str(srow["name"]).strip()
                new_st[j] = ("ST" in nm.upper()) or ("退" in nm)

            ref_c = float(new_close[last_pos, j]) if last_pos >= 0 else float(srow.get("close", np.nan))
            if np.isfinite(ref_c) and ref_c > 0.0:
                ratio_col = np.where(
                    np.isfinite(new_close[:, j]) & (new_close[:, j] > 0.0),
                    new_close[:, j].astype(np.float64) / ref_c,
                    np.nan,
                )
                for col_arr, s_key in (
                    (new_tmv, "val_total_mv"),
                    (new_cmv, "val_circ_mv"),
                    (new_pe, "val_pe_ttm"),
                    (new_pb, "val_pb"),
                ):
                    sv = float(srow.get(s_key, np.nan))
                    if np.isfinite(sv) and sv != 0.0:
                        col_arr[:, j] = (sv * ratio_col).astype(np.float32)

                cmv_ref = float(srow.get("val_circ_mv", np.nan))
                if np.isfinite(cmv_ref) and cmv_ref > 0.0:
                    est_sh = cmv_ref / ref_c
                    new_os[:, j] = np.where(np.isfinite(ratio_col), est_sh, np.nan).astype(np.float32)

        # Fill missing turnover_rate from volume / outstanding_share
        miss_tr = (~np.isfinite(new_turn[:, j])) & np.isfinite(new_vol[:, j]) & (new_vol[:, j] > 0.0) & np.isfinite(new_os[:, j]) & (new_os[:, j] > 0.0)
        new_turn[miss_tr, j] = (new_vol[miss_tr, j] / np.maximum(new_os[miss_tr, j], 1.0)).astype(np.float32)

        if sw_l1_map and sym in sw_l1_map:
            cand_sw = str(sw_l1_map[sym]).strip()
            if (not known_sw) or (cand_sw in known_sw):
                new_sw[j] = cand_sw

    # Compute exact causal derived arrays for the newly added block
    c64 = new_close.astype(np.float64)
    o64 = new_open.astype(np.float64)
    v64 = new_vol.astype(np.float64)
    new_traded = np.isfinite(c64) & (c64 > 0.0) & np.isfinite(v64) & (v64 > 0.0)

    prev_c = np.vstack([np.full((1, m), np.nan), c64[:-1]])
    new_ret = np.where(new_traded & np.isfinite(prev_c) & (prev_c > 0.0), c64 / prev_c - 1.0, np.nan).astype(np.float32)

    new_volat = np.full((n_t, m), np.nan, dtype=np.float32)
    ret_df = pd.DataFrame(new_ret.astype(np.float64))
    new_volat[:] = ret_df.rolling(20, min_periods=10).std().to_numpy(dtype=np.float32)

    st_2d = np.broadcast_to(new_st[None, :], (n_t, m))
    lu, ld, luo, ldo = build_causal_limit_masks(o64, c64, new_boards, st_2d, dates, traded=new_traded)
    new_elig = new_traded & (new_ipo >= 60.0)

    new_cols_map: dict[str, np.ndarray] = {
        "symbols": np.array(valid_new, dtype="<U16"),
        "sw_l1": new_sw,
        "board": new_boards,
        "tier": new_tiers,
        "is_st": new_st,
        "days_since_ipo": new_ipo,
        "open": new_open,
        "high": new_high,
        "low": new_low,
        "close": new_close,
        "volume": new_vol,
        "amount": new_amt,
        "returns": new_ret,
        "volatility": new_volat,
        "traded": new_traded,
        "eligible": new_elig,
        "limit_up": lu,
        "limit_down": ld,
        "limit_up_open": luo,
        "limit_down_open": ldo,
        "turnover_rate": new_turn,
        "outstanding_share": new_os,
        "val_total_mv": new_tmv,
        "val_circ_mv": new_cmv,
        "val_pe_ttm": new_pe,
        "val_pb": new_pb,
    }

    out_panel: dict[str, np.ndarray] = {}
    for key, arr in panel_dict.items():
        if key in new_cols_map:
            add_arr = new_cols_map[key]
            if arr.ndim == 1:
                out_panel[key] = np.concatenate([arr, add_arr.astype(arr.dtype)])
            else:
                out_panel[key] = np.hstack([arr, add_arr.astype(arr.dtype)])
        elif arr.ndim == 2 and arr.shape == (n_t, old_n):
            fill_v = False if arr.dtype == np.bool_ else np.nan
            pad = np.full((n_t, m), fill_v, dtype=arr.dtype)
            out_panel[key] = np.hstack([arr, pad])
        else:
            out_panel[key] = arr.copy()

    def _expand_sidecar(src: dict[str, np.ndarray], zero_keys: frozenset[str]) -> dict[str, np.ndarray]:
        dst: dict[str, np.ndarray] = {}
        for key, arr in src.items():
            if key == "symbols":
                dst[key] = np.concatenate([arr, np.array(valid_new, dtype=arr.dtype)])
            elif arr.ndim == 2 and arr.shape == (n_t, old_n):
                fill_v = 0.0 if key in zero_keys else np.nan
                pad = np.full((n_t, m), fill_v, dtype=arr.dtype)
                dst[key] = np.hstack([arr, pad])
            else:
                dst[key] = arr.copy()
        return dst

    out_hetero = _expand_sidecar(hetero_dict, _ZERO_INIT_HETERO_KEYS)
    out_extra = _expand_sidecar(extra_dict, _ZERO_INIT_EXTRA_KEYS)
    return out_panel, out_hetero, out_extra, valid_new


def reconcile_recent_quarters_pit(
    panel_dict: dict[str, np.ndarray],
    hetero_dict: dict[str, np.ndarray],
    extra_dict: dict[str, np.ndarray],
    yjbb_by_quarter: dict[str, pd.DataFrame],
    *,
    lookback_days: int = 380,
) -> dict[str, int]:
    """Replay recent quarterly PIT reports chronologically with strict `ann_dt <= date` causality.

    Updates both existing stocks (catching late restatements) and newly added IPO stocks across
    all 20+ PIT financial indicators and recalibrates `val_ps`, `val_pcf`, `val_peg`.
    """
    if not yjbb_by_quarter:
        return {}

    dates = pd.DatetimeIndex(pd.to_datetime(panel_dict["dates_ns"], unit="ns", utc=True)).normalize()
    n_t = len(dates)
    sym_to_idx, code_to_sym = _build_symbol_lookup(panel_dict["symbols"])
    tail_lo = max(0, n_t - max(1, int(lookback_days)))
    min_panel_dt = dates[tail_lo]
    max_panel_dt = dates[-1]
    dates_ns_arr = dates.as_unit("ns").asi8

    quarter_counts: dict[str, int] = {}
    for q_str in sorted(yjbb_by_quarter.keys()):
        yjbb = yjbb_by_quarter[q_str]
        if yjbb is None or yjbb.empty or "股票代码" not in yjbb.columns:
            quarter_counts[q_str] = 0
            continue
        ann_col = next((c for c in yjbb.columns if "最新公告日期" in c or "公告日期" in c), None)
        if not ann_col:
            quarter_counts[q_str] = 0
            continue

        ann_factor = _quarter_annualize_factor(q_str)
        np_rmb_col = next((c for c in yjbb.columns if "净利润-净利润" in c), None)
        np_yoy_col = next((c for c in yjbb.columns if "净利润-同比增长" in c), None)
        np_qoq_col = next((c for c in yjbb.columns if "净利润-季度环比" in c), None)
        rev_rmb_col = next((c for c in yjbb.columns if "营业总收入-营业总收入" in c), None)
        rev_yoy_col = next((c for c in yjbb.columns if "营业总收入-同比增长" in c), None)
        rev_qoq_col = next((c for c in yjbb.columns if "营业总收入-季度环比" in c), None)
        roe_col = next((c for c in yjbb.columns if "净资产收益率" in c), None)
        gm_col = next((c for c in yjbb.columns if "销售毛利率" in c), None)
        eps_col = next((c for c in yjbb.columns if "每股收益" in c), None)
        bvps_col = next((c for c in yjbb.columns if "每股净资产" in c), None)
        ocfps_col = next((c for c in yjbb.columns if "每股经营现金流量" in c), None)

        def _num(row: Any, col: str | None) -> float:
            if not col:
                return float("nan")
            v = pd.to_numeric(row.get(col), errors="coerce")
            return float(v) if pd.notna(v) and np.isfinite(float(v)) else float("nan")

        updated_q = 0
        for _, r in yjbb.iterrows():
            sym = _normalize_code_to_symbol(r["股票代码"], code_to_sym)
            if not sym or sym not in sym_to_idx:
                continue
            ann_dt = pd.to_datetime(r.get(ann_col), errors="coerce")
            if pd.isna(ann_dt):
                continue
            ann_dt = ann_dt.tz_localize("UTC").normalize() if ann_dt.tzinfo is None else ann_dt.tz_convert("UTC").normalize()
            if ann_dt > max_panel_dt:
                continue
            # Start strictly at first trading date >= max(ann_dt, min_panel_dt)
            eff_dt = max(ann_dt, min_panel_dt)
            t0 = int(np.searchsorted(dates_ns_arr, int(eff_dt.as_unit("ns").value), side="left"))
            if t0 >= n_t:
                continue

            j = sym_to_idx[sym]
            idx_prev = max(0, t0 - 1)
            idx_1y = max(0, t0 - 242)

            v_np_rmb = _num(r, np_rmb_col)
            v_np_yoy = _num(r, np_yoy_col)
            v_np_qoq = _num(r, np_qoq_col)
            v_rev_rmb = _num(r, rev_rmb_col)
            v_rev_yoy = _num(r, rev_yoy_col)
            v_rev_qoq = _num(r, rev_qoq_col)
            v_roe = _num(r, roe_col)
            v_gm = _num(r, gm_col)
            v_eps = _num(r, eps_col)
            v_bvps = _num(r, bvps_col)
            v_ocfps = _num(r, ocfps_col)

            roe_ann = v_roe * ann_factor if np.isfinite(v_roe) else float("nan")
            ann_rev = v_rev_rmb * ann_factor if np.isfinite(v_rev_rmb) else float("nan")
            ann_np = v_np_rmb * ann_factor if np.isfinite(v_np_rmb) else float("nan")
            npm = (
                float(np.clip(v_np_rmb / v_rev_rmb, -2.0, 2.0))
                if (np.isfinite(v_np_rmb) and np.isfinite(v_rev_rmb) and abs(v_rev_rmb) > 1e3)
                else float("nan")
            )
            cfo_to_bv = (
                (v_ocfps * ann_factor) / v_bvps
                if (np.isfinite(v_ocfps) and np.isfinite(v_bvps) and v_bvps > 0.05)
                else float("nan")
            )
            if np.isfinite(v_ocfps) and np.isfinite(v_eps) and np.isfinite(v_bvps) and v_bvps > 0.05:
                accrual_qual = ((v_ocfps - v_eps) * ann_factor) / v_bvps
            elif np.isfinite(cfo_to_bv) and np.isfinite(roe_ann):
                accrual_qual = cfo_to_bv - (roe_ann / 100.0)
            else:
                accrual_qual = float("nan")
            cash_conv = (
                float(np.clip(v_ocfps / v_eps, -5.0, 5.0))
                if (np.isfinite(v_ocfps) and np.isfinite(v_eps) and abs(v_eps) > 1e-4)
                else float("nan")
            )

            prev_roe_1y = float(hetero_dict["pit_roe_ann"][idx_1y, j]) if "pit_roe_ann" in hetero_dict else float("nan")
            prev_gm_1y = float(hetero_dict["pit_gm"][idx_1y, j]) if "pit_gm" in hetero_dict else float("nan")
            prev_npm_1y = float(extra_dict["pit_npm"][idx_1y, j]) if "pit_npm" in extra_dict else float("nan")
            prev_ann_np_1y = float(extra_dict["pit_ann_np"][idx_1y, j]) if "pit_ann_np" in extra_dict else float("nan")
            prev_np_yoy = float(hetero_dict["pit_np_yoy"][idx_prev, j]) if "pit_np_yoy" in hetero_dict else float("nan")
            prev_rev_yoy = float(hetero_dict["pit_rev_yoy"][idx_prev, j]) if "pit_rev_yoy" in hetero_dict else float("nan")
            prev_streak = float(extra_dict["pit_prof_streak"][idx_prev, j]) if "pit_prof_streak" in extra_dict else 0.0

            sl = slice(t0, n_t)
            if np.isfinite(v_np_yoy):
                hetero_dict["pit_np_yoy"][sl, j] = np.float32(np.clip(v_np_yoy, -500.0, 1000.0))
                if "pit_np_accel" in hetero_dict and np.isfinite(prev_np_yoy) and abs(v_np_yoy - prev_np_yoy) > 1e-4:
                    hetero_dict["pit_np_accel"][sl, j] = np.float32(np.clip(v_np_yoy - prev_np_yoy, -500.0, 500.0))
                if "pit_fresh_earn_drift" in hetero_dict:
                    age_days = np.maximum(0.0, (dates_ns_arr[sl] - int(ann_dt.as_unit("ns").value)) / 86_400_000_000_000.0)
                    hetero_dict["pit_fresh_earn_drift"][sl, j] = (
                        np.tanh(v_np_yoy / 100.0) * np.exp(-age_days / 20.0)
                    ).astype(np.float32)
            if np.isfinite(v_rev_yoy):
                hetero_dict["pit_rev_yoy"][sl, j] = np.float32(np.clip(v_rev_yoy, -200.0, 500.0))
                if "pit_rev_accel" in extra_dict and np.isfinite(prev_rev_yoy) and abs(v_rev_yoy - prev_rev_yoy) > 1e-4:
                    extra_dict["pit_rev_accel"][sl, j] = np.float32(np.clip(v_rev_yoy - prev_rev_yoy, -200.0, 200.0))
            if "pit_np_qoq" in hetero_dict and np.isfinite(v_np_qoq):
                hetero_dict["pit_np_qoq"][sl, j] = np.float32(np.clip(v_np_qoq, -500.0, 1000.0))
            if "pit_rev_qoq" in hetero_dict and np.isfinite(v_rev_qoq):
                hetero_dict["pit_rev_qoq"][sl, j] = np.float32(np.clip(v_rev_qoq, -200.0, 500.0))
            if "pit_roe_ann" in hetero_dict and np.isfinite(roe_ann):
                hetero_dict["pit_roe_ann"][sl, j] = np.float32(np.clip(roe_ann, -200.0, 200.0))
                if "pit_roe_chg_yoy" in hetero_dict and np.isfinite(prev_roe_1y):
                    hetero_dict["pit_roe_chg_yoy"][sl, j] = np.float32(np.clip(roe_ann - prev_roe_1y, -100.0, 100.0))
            if "pit_gm" in hetero_dict and np.isfinite(v_gm):
                hetero_dict["pit_gm"][sl, j] = np.float32(np.clip(v_gm, -100.0, 100.0))
                if "pit_gm_chg_yoy" in hetero_dict and np.isfinite(prev_gm_1y):
                    hetero_dict["pit_gm_chg_yoy"][sl, j] = np.float32(np.clip(v_gm - prev_gm_1y, -100.0, 100.0))
            if "pit_cfo_to_bv" in hetero_dict and np.isfinite(cfo_to_bv):
                hetero_dict["pit_cfo_to_bv"][sl, j] = np.float32(np.clip(cfo_to_bv, -5.0, 5.0))
            if "pit_accrual_qual" in hetero_dict and np.isfinite(accrual_qual):
                hetero_dict["pit_accrual_qual"][sl, j] = np.float32(np.clip(accrual_qual, -5.0, 5.0))
            if "pit_bvps" in extra_dict and np.isfinite(v_bvps):
                extra_dict["pit_bvps"][sl, j] = np.float32(v_bvps)
            if "pit_ann_rev" in extra_dict and np.isfinite(ann_rev):
                extra_dict["pit_ann_rev"][sl, j] = np.float32(ann_rev)
            if "pit_ann_np" in extra_dict and np.isfinite(ann_np):
                extra_dict["pit_ann_np"][sl, j] = np.float32(ann_np)
            if "pit_npm" in extra_dict and np.isfinite(npm):
                extra_dict["pit_npm"][sl, j] = np.float32(npm)
                if "pit_npm_chg_yoy" in extra_dict and np.isfinite(prev_npm_1y):
                    extra_dict["pit_npm_chg_yoy"][sl, j] = np.float32(np.clip(npm - prev_npm_1y, -2.0, 2.0))
            if "pit_cash_conv" in extra_dict and np.isfinite(cash_conv):
                extra_dict["pit_cash_conv"][sl, j] = np.float32(cash_conv)
            if "pit_prof_streak" in extra_dict and np.isfinite(v_np_yoy):
                base_st = prev_streak if np.isfinite(prev_streak) else 0.0
                extra_dict["pit_prof_streak"][sl, j] = np.float32(min(4.0, base_st + 1.0) if v_np_yoy > 0.0 else 0.0)
            if "pit_distress_flag" in extra_dict:
                neg_eq = bool(np.isfinite(v_bvps) and v_bvps <= 0.0)
                consec_loss = bool(np.isfinite(ann_np) and ann_np < 0.0 and np.isfinite(prev_ann_np_1y) and prev_ann_np_1y < 0.0)
                extra_dict["pit_distress_flag"][sl, j] = np.float32(1.0 if (neg_eq or consec_loss) else 0.0)

            # Recalibrate valuation multiples across `[t0, n_t)` vectorized
            if "val_ps" in panel_dict and np.isfinite(ann_rev) and ann_rev > 1e4:
                tmv_s = panel_dict["val_total_mv"][sl, j].astype(np.float64)
                ok_m = np.isfinite(tmv_s) & (tmv_s > 0.0)
                panel_dict["val_ps"][sl, j] = np.where(ok_m, (tmv_s / ann_rev).astype(np.float32), panel_dict["val_ps"][sl, j])
            if "val_pcf" in panel_dict and np.isfinite(v_ocfps) and abs(v_ocfps * ann_factor) > 1e-4:
                c_s = panel_dict["close"][sl, j].astype(np.float64)
                ok_c = np.isfinite(c_s) & (c_s > 0.0)
                panel_dict["val_pcf"][sl, j] = np.where(
                    ok_c, (c_s / (v_ocfps * ann_factor)).astype(np.float32), panel_dict["val_pcf"][sl, j]
                )
            if "val_peg" in panel_dict and np.isfinite(v_np_yoy) and abs(v_np_yoy) > 1.0:
                pe_s = panel_dict["val_pe_ttm"][sl, j].astype(np.float64)
                ok_p = np.isfinite(pe_s) & (pe_s > 0.0)
                panel_dict["val_peg"][sl, j] = np.where(
                    ok_p, np.clip(pe_s / v_np_yoy, -100.0, 100.0).astype(np.float32), panel_dict["val_peg"][sl, j]
                )
            updated_q += 1
        quarter_counts[q_str] = updated_q
    return quarter_counts


def audit_archive_health(
    panel_dict: dict[str, np.ndarray],
    hetero_dict: dict[str, np.ndarray],
    extra_dict: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Run full structural, shape-parity, and unit sanity audit across all 3 `.npz` archives."""
    errors: list[str] = []
    dates_ns = panel_dict["dates_ns"].astype(np.int64)
    symbols = panel_dict["symbols"]
    n_t = int(dates_ns.shape[0])
    n_s = int(symbols.shape[0])

    if n_t < 2 or not bool(np.all(np.diff(dates_ns) > 0)):
        errors.append("panel dates_ns is not strictly ascending.")
    if len(set(str(s) for s in symbols)) != n_s:
        errors.append("panel symbols contains duplicates.")

    if "dates_ns" in hetero_dict and not np.array_equal(hetero_dict["dates_ns"].astype(np.int64), dates_ns):
        errors.append("hetero dates_ns does not match panel dates_ns.")
    if "symbols" in hetero_dict and not np.array_equal(hetero_dict["symbols"].astype(str), symbols.astype(str)):
        errors.append("hetero symbols does not match panel symbols.")

    for label, store in (("panel", panel_dict), ("hetero", hetero_dict), ("extra", extra_dict)):
        for k, arr in store.items():
            if arr.ndim == 2 and arr.shape != (n_t, n_s):
                errors.append(f"{label}.{k} has shape {arr.shape}, expected {(n_t, n_s)}.")

    # Latest session quality sanity checks
    tr_last = panel_dict["traded"][-1].astype(bool)
    c_last = panel_dict["close"][-1].astype(np.float64)
    v_last = panel_dict["volume"][-1].astype(np.float64)
    a_last = panel_dict["amount"][-1].astype(np.float64)
    turn_last = panel_dict["turnover_rate"][-1].astype(np.float64)

    non_pos = int(np.sum(tr_last & (c_last <= 0.0)))
    if non_pos > 0:
        errors.append(f"Latest session has {non_pos} traded stocks with non-positive close.")

    pva_mask = tr_last & np.isfinite(c_last) & (c_last > 0.0) & np.isfinite(v_last) & (v_last > 0.0) & np.isfinite(a_last) & (a_last > 0.0)
    pva_med = float(np.median(a_last[pva_mask] / (v_last[pva_mask] * c_last[pva_mask]))) if np.any(pva_mask) else float("nan")
    if np.isfinite(pva_med) and (pva_med < 0.75 or pva_med > 1.30):
        errors.append(f"Latest median amount/(volume*close)={pva_med:.4f} outside [0.75, 1.30].")

    fin_turn = turn_last[tr_last & np.isfinite(turn_last) & (turn_last > 0.0)]
    med_turn = float(np.median(fin_turn)) if fin_turn.size > 0 else float("nan")
    if n_s >= 100 and np.isfinite(med_turn) and (med_turn < 0.0005 or med_turn > 0.30):
        errors.append(f"Latest median turnover_rate={med_turn:.4f} outside [0.0005, 0.30].")

    mv_last = panel_dict["val_circ_mv"][-1].astype(np.float64)
    traded_n = int(np.sum(tr_last))
    mv_cov = float(np.sum(tr_last & np.isfinite(mv_last) & (mv_last > 0.0)) / max(traded_n, 1))
    sw_cov = float(np.mean(panel_dict["sw_l1"].astype(str) != "")) if "sw_l1" in panel_dict else 0.0
    dates_dt = pd.to_datetime(dates_ns, unit="ns", utc=True)

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "summary": {
            "n_days": n_t,
            "n_symbols": n_s,
            "first_date": str(dates_dt[0].date()),
            "last_date": str(dates_dt[-1].date()),
            "latest_traded_stocks": traded_n,
            "live_st_count": int(np.sum(panel_dict["is_st"])) if "is_st" in panel_dict else 0,
            "median_amt_over_vc": round(pva_med, 4) if np.isfinite(pva_med) else None,
            "median_turnover_rate": round(med_turn, 6) if np.isfinite(med_turn) else None,
            "latest_circ_mv_coverage": round(mv_cov, 4),
            "sw_l1_coverage": round(sw_cov, 4),
        },
    }


def run_annual_maintenance(
    *,
    panel_path: Path = DEFAULT_PANEL_PATH,
    hetero_path: Path = DEFAULT_HETERO_PATH,
    extra_path: Path = DEFAULT_HETERO_EXTRA_PATH,
    n_quarters: int = 5,
    lookback_days: int = 380,
    max_workers: int = 8,
    compressed: bool = True,
    skip_ipo_scan: bool = False,
    report_out: Path | None = None,
) -> dict[str, Any]:
    """Execute full annual maintenance: IPO expansion, live ST refresh, multi-quarter PIT audit, and atomic save."""
    t0 = time.perf_counter()
    print("=" * 92, flush=True)
    print(f"MYQUANT ANNUAL PANEL MAINTENANCE (BJT: {_now_bjt().strftime('%Y-%m-%d %H:%M:%S')})", flush=True)
    print("=" * 92, flush=True)

    with np.load(panel_path, allow_pickle=False) as zp:
        panel_dict = {k: zp[k] for k in zp.files}
    with np.load(hetero_path, allow_pickle=False) as zh:
        hetero_dict = {k: zh[k] for k in zh.files}
    with np.load(extra_path, allow_pickle=False) as ze:
        extra_dict = {k: ze[k] for k in ze.files}

    dates = pd.DatetimeIndex(pd.to_datetime(panel_dict["dates_ns"], unit="ns", utc=True)).normalize()
    old_n = int(panel_dict["symbols"].shape[0])
    existing_symbols = [str(s) for s in panel_dict["symbols"]]
    print(f"[1/5] Loaded archives: {len(dates)} days x {old_n} symbols ({dates[0].date()} .. {dates[-1].date()})", flush=True)

    # 1. Fetch latest `n_quarters` PIT financial report tables
    q_list = list(reversed(_recent_quarter_ends(dates[-1].to_pydatetime(), n=max(1, int(n_quarters)))))
    yjbb_by_q: dict[str, pd.DataFrame] = {}
    for q_str in q_list:
        try:
            df_q = _call_with_retry(lambda q=q_str: ak.stock_yjbb_em(date=q), retries=3)
            if df_q is not None and not df_q.empty:
                yjbb_by_q[q_str] = df_q
                print(f"  [YJBB] Fetched quarter {q_str}: {len(df_q)} rows.", flush=True)
        except Exception as exc:
            print(f"  [WARN] Failed to fetch YJBB quarter {q_str}: {exc}", flush=True)

    # 2. Discover newly listed IPO stocks
    new_cands: list[str] = []
    if not skip_ipo_scan:
        print("[2/5] Scanning for newly listed SH/SZ/BJ A-share IPOs...", flush=True)
        new_cands = discover_new_ipo_symbols(existing_symbols, yjbb_dfs=yjbb_by_q, max_workers=max_workers)
        print(f"  Found {len(new_cands)} new IPO candidate(s): {new_cands[:12]}{'...' if len(new_cands) > 12 else ''}", flush=True)
    else:
        print("[2/5] Skipping IPO scan (--skip-ipo-scan).", flush=True)

    # 3. Fetch full-universe Tencent live snapshot (updates ST flags + anchors new IPO valuations)
    all_probe_syms = existing_symbols + new_cands
    print(f"[3/5] Fetching live Tencent spot snapshot for {len(all_probe_syms)} symbols...", flush=True)
    spot_df = _fetch_tencent_spot_snapshot(all_probe_syms, max_workers=max_workers)
    print(f"  Received live snapshot for {len(spot_df)} symbols.", flush=True)

    # Refresh live `is_st` on existing symbols
    st_refreshed = 0
    if not spot_df.empty and "is_st" in spot_df.columns and "is_st" in panel_dict:
        sym_to_idx = {str(s): i for i, s in enumerate(panel_dict["symbols"])}
        new_st_arr = panel_dict["is_st"].copy()
        for sym, row in spot_df.iterrows():
            j = sym_to_idx.get(str(sym))
            if j is not None:
                flag = bool(row["is_st"])
                if bool(new_st_arr[j]) != flag:
                    st_refreshed += 1
                new_st_arr[j] = flag
        panel_dict["is_st"] = new_st_arr
        print(f"  Refreshed live `is_st` flags ({st_refreshed} status changes).", flush=True)

    # Expand archives with newly listed IPO stocks
    added_symbols: list[str] = []
    if new_cands:
        print(f"  Fetching daily qfq history for {len(new_cands)} new IPO symbol(s)...", flush=True)
        hist_map = _fetch_full_history_for_new_symbols(new_cands, dates[0], dates[-1], max_workers=max_workers)
        panel_dict, hetero_dict, extra_dict, added_symbols = expand_archives_with_new_symbols(
            panel_dict,
            hetero_dict,
            extra_dict,
            new_cands,
            hist_map,
            spot_df,
        )
        print(f"  Expanded all 3 archives by +{len(added_symbols)} newly listed stocks (total={len(panel_dict['symbols'])}).", flush=True)
        del hist_map
        gc.collect()

    # 4. Chronological multi-quarter PIT financial reconciliation
    print(f"[4/5] Reconciling {len(yjbb_by_q)} PIT financial quarters across {len(panel_dict['symbols'])} stocks...", flush=True)
    q_counts = reconcile_recent_quarters_pit(
        panel_dict,
        hetero_dict,
        extra_dict,
        yjbb_by_q,
        lookback_days=lookback_days,
    )
    print(f"  PIT reconciliation counts by quarter: {q_counts}", flush=True)
    del yjbb_by_q, spot_df
    gc.collect()

    # 5. Full archive health audit BEFORE atomic save
    print("[5/5] Running full archive structural & unit integrity health audit...", flush=True)
    health = audit_archive_health(panel_dict, hetero_dict, extra_dict)
    print(f"  Health audit passed={health['passed']} | summary={health['summary']}", flush=True)
    if not health["passed"]:
        err_msg = "\n".join(f"- {e}" for e in health["errors"])
        raise RuntimeError(f"Annual maintenance health check FAILED; aborting save:\n{err_msg}")

    print("Saving maintained .npz archives atomically...", flush=True)
    _save_npz_atomic(panel_path, panel_dict, compressed=compressed)
    _save_npz_atomic(hetero_path, hetero_dict, compressed=compressed)
    _save_npz_atomic(extra_path, extra_dict, compressed=compressed)

    report = {
        "completed_bjt": _now_bjt().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "old_n_symbols": old_n,
        "new_n_symbols": int(panel_dict["symbols"].shape[0]),
        "added_ipo_count": len(added_symbols),
        "added_ipo_sample": added_symbols[:20],
        "st_status_changes": st_refreshed,
        "pit_quarters_reconciled": q_counts,
        "health_audit": health,
    }
    if report_out is not None:
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 92, flush=True)
    print(
        f"ANNUAL MAINTENANCE COMPLETE in {report['elapsed_sec']}s | "
        f"Symbols: {old_n} -> {report['new_n_symbols']} (+{len(added_symbols)}) | Health=PASS",
        flush=True,
    )
    print("=" * 92, flush=True)
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Annual full-universe IPO expansion and PIT reconciliation for MyQuant.")
    p.add_argument("--panel-path", type=Path, default=DEFAULT_PANEL_PATH)
    p.add_argument("--hetero-path", type=Path, default=DEFAULT_HETERO_PATH)
    p.add_argument("--extra-path", type=Path, default=DEFAULT_HETERO_EXTRA_PATH)
    p.add_argument("--n-quarters", type=int, default=5, help="Number of recent financial quarters to reconcile (default: 5).")
    p.add_argument("--lookback-days", type=int, default=380, help="Trading-day tail window for PIT reconciliation (default: 380).")
    p.add_argument("--max-workers", type=int, default=8)
    p.add_argument("--skip-ipo-scan", action="store_true", help="Skip discovering new IPO symbols (audit & PIT refresh only).")
    p.add_argument("--fast-uncompressed", action="store_true")
    p.add_argument(
        "--report-out",
        type=Path,
        default=Path("outputs/equities/smallcap_ml/annual_maintenance_report.json"),
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_annual_maintenance(
        panel_path=args.panel_path,
        hetero_path=args.hetero_path,
        extra_path=args.extra_path,
        n_quarters=args.n_quarters,
        lookback_days=args.lookback_days,
        max_workers=args.max_workers,
        compressed=not args.fast_uncompressed,
        skip_ipo_scan=args.skip_ipo_scan,
        report_out=args.report_out,
    )


if __name__ == "__main__":
    main()
