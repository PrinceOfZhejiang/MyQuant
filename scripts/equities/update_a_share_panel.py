"""Gap-aware incremental updater for MyQuant A-share research panels and macro ETF parquets.

Designed to run identically on both Kaggle Notebooks and local machines:
1. `--check-connectivity`: 10-second probe of all domestic A-share data endpoints
   (Sina, EastMoney, SSE/SZSE Margin, Macro ETF NAV, PIT Financials/YJYG/GDHS/LHB).
2. Automatic gap detection: inspects the last date stored in `research_panel_2018_2026.npz`
   and backfills ALL missing trading days up to the latest completed A-share session
   (whether 1 day, 5 days, or 1 month behind).
3. Same-day margin patch: if the panel already has yesterday's OHLCV but official
   exchange margin (`margin_balance`, `margin_buy`) was still NaN (e.g. run at night),
   a morning run at 08:50-09:05 BJT patches yesterday's margin in seconds.
4. Atomic `.tmp.npz -> os.replace` writes so interrupted runs never corrupt existing data.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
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

from myquant.core.data_loader import fetch_akshare_history, normalize_ohlcv
from myquant.equities.config import (
    DEFAULT_EQUITY_DATA_DIR,
    DEFAULT_MACRO_ETF_DIR,
)
from myquant.equities.data import BENCHMARK_INDICES, fetch_a_share_index_history
from myquant.equities.macro_shield import DOMESTIC_MACRO_ETFS
from myquant.equities.universe import build_causal_limit_masks

DEFAULT_PANEL_PATH = DEFAULT_EQUITY_DATA_DIR / "research_panel_2018_2026.npz"
DEFAULT_HETERO_PATH = DEFAULT_EQUITY_DATA_DIR / "hetero_pit_factors_2018_2026.npz"
DEFAULT_HETERO_EXTRA_PATH = DEFAULT_EQUITY_DATA_DIR / "hetero_pit_extra_2018_2026.npz"

BENCHMARK_KEY_MAP: dict[str, str] = {
    "000300.SH": "bench_000300_SH",
    "000905.SH": "bench_000905_SH",
    "000852.SH": "bench_000852_SH",
    "932000.CSI": "bench_932000_CSI",
    "000001.SH": "bench_000001_SH",
    "399006.SZ": "bench_399006_SZ",
}

BJT = timezone(timedelta(hours=8))


def _now_bjt() -> datetime:
    return datetime.now(BJT)


def _normalize_code_to_symbol(code: str, symbol_lookup: dict[str, str]) -> str | None:
    s = str(code).strip()
    if s in symbol_lookup:
        return symbol_lookup[s]
    digits = "".join(ch for ch in s if ch.isdigit()).zfill(6)
    return symbol_lookup.get(digits)


def _build_symbol_lookup(symbols: np.ndarray) -> tuple[dict[str, int], dict[str, str]]:
    sym_to_idx: dict[str, int] = {}
    code_to_sym: dict[str, str] = {}
    for i, raw in enumerate(symbols):
        sym = str(raw)
        sym_to_idx[sym] = i
        code_to_sym[sym] = sym
        code = sym.split(".")[0]
        code_to_sym[code] = sym
    return sym_to_idx, code_to_sym


def _canonical_to_tx_code(symbol: str) -> str | None:
    """Convert canonical symbol (e.g. `600519.SH`, `000001.SZ`, `430047.BJ`) to Tencent code (`sh600519`)."""
    s = str(symbol).strip().upper()
    if "." not in s:
        return None
    code, mkt = s.split(".", 1)
    prefix = {"SH": "sh", "SZ": "sz", "BJ": "bj"}.get(mkt)
    if prefix is None or not code.isdigit():
        return None
    return f"{prefix}{code}"


def _save_npz_atomic(path: Path, payload: dict[str, np.ndarray], *, compressed: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.stem}.tmp.npz")
    if compressed:
        np.savez_compressed(tmp_path, **payload)
    else:
        np.savez(tmp_path, **payload)
    os.replace(tmp_path, path)


def _call_with_retry(fn: Any, *, retries: int = 3, delay: float = 2.0) -> Any:
    """Invoke a flaky HTTP/AKShare callable with short backoff retries."""
    last_exc: Exception | None = None
    for attempt in range(max(1, int(retries))):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(delay * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def _last_weekday_str(dt: datetime, days_back: int = 2) -> str:
    """Return a recent weekday YYYYMMDD string (avoiding Saturday/Sunday empty exchange queries)."""
    d = dt - timedelta(days=days_back)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d.strftime("%Y%m%d")


def _fetch_macro_etf_price_history(sym: str, start_str: str, end_str: str) -> pd.DataFrame:
    """Fetch A-share macro ETF daily OHLCV prioritizing push2-free Tencent/Sina sources."""
    tx_code = _canonical_to_tx_code(sym)
    # 1. Tencent daily history (fast, zero EastMoney push2 rate-limit)
    if tx_code is not None and hasattr(ak, "stock_zh_a_hist_tx"):
        try:
            raw = ak.stock_zh_a_hist_tx(symbol=tx_code, start_date=start_str, end_date=end_str, adjust="")
            if raw is not None and not raw.empty and "date" in raw.columns:
                out = raw.rename(
                    columns={"date": "dt", "open": "mkt_open", "close": "mkt_close", "volume": "mkt_volume"}
                )
                return out[["dt", "mkt_open", "mkt_close", "mkt_volume"]]
        except Exception:
            pass

    # 2. Sina ETF daily history (zero EastMoney push2 dependency)
    if tx_code is not None and hasattr(ak, "fund_etf_hist_sina"):
        try:
            raw = ak.fund_etf_hist_sina(symbol=tx_code)
            if raw is not None and not raw.empty and "date" in raw.columns:
                out = raw.rename(
                    columns={"date": "dt", "open": "mkt_open", "close": "mkt_close", "volume": "mkt_volume"}
                )
                dts = pd.to_datetime(out["dt"], errors="coerce")
                mask = dts.notna() & (dts >= pd.Timestamp(start_str)) & (dts <= pd.Timestamp(end_str))
                return out.loc[mask, ["dt", "mkt_open", "mkt_close", "mkt_volume"]]
        except Exception:
            pass

    # 3. Last fallback: EastMoney push2 ETF history
    code = sym.split(".")[0]
    raw = ak.fund_etf_hist_em(symbol=code, period="daily", start_date=start_str, end_date=end_str, adjust="")
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["dt", "mkt_open", "mkt_close", "mkt_volume"])
    out = raw.rename(columns={"日期": "dt", "开盘": "mkt_open", "收盘": "mkt_close", "成交量": "mkt_volume"})
    return out[["dt", "mkt_open", "mkt_close", "mkt_volume"]]


def run_connectivity_check() -> dict[str, dict[str, Any]]:
    """Probe all domestic A-share endpoints and print a concise PASS/FAIL latency table."""
    today = _now_bjt()
    start_10d = (today - timedelta(days=14)).strftime("%Y%m%d")
    end_str = today.strftime("%Y%m%d")
    q_date = _latest_quarter_end_str(today)
    szse_probe_day = _last_weekday_str(today, days_back=2)

    probes: list[tuple[str, Any]] = [
        (
            "Tencent A-Share OHLCV (stock_zh_a_hist_tx)",
            lambda: ak.stock_zh_a_hist_tx(symbol="sh600519", start_date=start_10d, end_date=end_str, adjust=""),
        ),
        (
            "Sina A-Share OHLCV (600519.SH)",
            lambda: fetch_akshare_history(
                "600519.SH",
                datetime(today.year, today.month, today.day, tzinfo=timezone.utc) - timedelta(days=14),
                datetime(today.year, today.month, today.day, tzinfo=timezone.utc) + timedelta(days=1),
            ),
        ),
        (
            "Tencent/Sina Benchmark Index (000001.SH)",
            lambda: fetch_a_share_index_history(
                "000001.SH",
                datetime(today.year, today.month, today.day, tzinfo=timezone.utc) - timedelta(days=14),
                datetime(today.year, today.month, today.day, tzinfo=timezone.utc) + timedelta(days=1),
            ),
        ),
        (
            "Tencent Batch Spot + Valuation (qt.gtimg.cn)",
            lambda: _fetch_tencent_spot_snapshot(["600519.SH", "000001.SZ", "300750.SZ"], max_workers=1),
        ),
        (
            f"EastMoney Daily Valuation (RPT_VALUEANALYSIS_DET {szse_probe_day})",
            lambda: _probe_eastmoney_daily_valuation(szse_probe_day),
        ),
        ("SSE Official Margin (stock_margin_sse)", lambda: ak.stock_margin_sse(start_date=start_10d, end_date=end_str)),
        ("SSE Jin10 Mirror Margin (stock_margin_sse_js)", lambda: ak.stock_margin_sse_js()),
        ("SZSE Jin10 Mirror Margin (stock_margin_szse_js)", lambda: ak.stock_margin_szse_js()),
        (f"SZSE Direct Margin [optional] ({szse_probe_day})", lambda: ak.stock_margin_szse(date=szse_probe_day)),
        ("EastMoney Margin Summary (stock_margin_account_info)", lambda: _call_with_retry(ak.stock_margin_account_info, retries=2)),
        (
            "Macro ETF Hist Tencent/Sina (511260.SH)",
            lambda: _fetch_macro_etf_price_history("511260.SH", start_10d, end_str),
        ),
        (
            "EastMoney Macro ETF NAV (511260)",
            lambda: _call_with_retry(lambda: ak.fund_open_fund_info_em(symbol="511260", indicator="单位净值走势"), retries=2),
        ),
        (
            f"EastMoney PIT Earnings Report ({q_date})",
            lambda: _call_with_retry(lambda: ak.stock_yjbb_em(date=q_date), retries=2),
        ),
        (
            "EastMoney Shareholder Count (gdhs)",
            lambda: _call_with_retry(lambda: ak.stock_zh_a_gdhs(symbol="最新"), retries=3),
        ),
        (
            "EastMoney LHB Inst Stats",
            lambda: _call_with_retry(lambda: ak.stock_lhb_jgmmtj_em(start_date=start_10d, end_date=end_str), retries=2),
        ),
    ]

    print("=" * 98)
    print(f"MYQUANT DOMESTIC A-SHARE CONNECTIVITY CHECK (BJT: {today.strftime('%Y-%m-%d %H:%M:%S')})")
    print("=" * 98)
    results: dict[str, dict[str, Any]] = {}
    for name, fn in probes:
        t0 = time.perf_counter()
        try:
            df = fn()
            dt_s = time.perf_counter() - t0
            n_rows = int(len(df)) if df is not None else 0
            status = "PASS" if n_rows > 0 else "EMPTY"
            results[name] = {"status": status, "rows": n_rows, "sec": round(dt_s, 2)}
            print(f"  [{status:<5s}] {name:<52s} | rows={n_rows:<6d} | {dt_s:5.2f}s", flush=True)
        except Exception as exc:
            dt_s = time.perf_counter() - t0
            err = f"{type(exc).__name__}: {str(exc)[:80]}"
            results[name] = {"status": "FAIL", "error": err, "sec": round(dt_s, 2)}
            print(f"  [FAIL ] {name:<52s} | {dt_s:5.2f}s | {err}", flush=True)
    print("=" * 98)

    def _ok(k: str) -> bool:
        return results.get(k, {}).get("status") == "PASS"

    readiness = {
        "Equity OHLCV": _ok("Tencent A-Share OHLCV (stock_zh_a_hist_tx)") or _ok("Sina A-Share OHLCV (600519.SH)"),
        "Spot + Valuation": _ok("Tencent Batch Spot + Valuation (qt.gtimg.cn)")
        or _ok(f"EastMoney Daily Valuation (RPT_VALUEANALYSIS_DET {szse_probe_day})"),
        "Official Hist Valuation": _ok(f"EastMoney Daily Valuation (RPT_VALUEANALYSIS_DET {szse_probe_day})"),
        "SSE+SZSE Margin": (
            (_ok("SSE Official Margin (stock_margin_sse)") or _ok("SSE Jin10 Mirror Margin (stock_margin_sse_js)"))
            and (
                _ok("SZSE Jin10 Mirror Margin (stock_margin_szse_js)")
                or _ok(f"SZSE Direct Margin [optional] ({szse_probe_day})")
            )
        )
        or _ok("EastMoney Margin Summary (stock_margin_account_info)"),
        "Macro ETF Shield": _ok("Macro ETF Hist Tencent/Sina (511260.SH)") and _ok("EastMoney Macro ETF NAV (511260)"),
        "PIT Factors": _ok(f"EastMoney PIT Earnings Report ({q_date})")
        and _ok("EastMoney Shareholder Count (gdhs)")
        and _ok("EastMoney LHB Inst Stats"),
    }
    all_ready = all(readiness.values())
    print("CATEGORY READINESS:", " | ".join(f"{k}={'OK' if v else 'MISS'}" for k, v in readiness.items()))
    print(f"OVERALL KAGGLE PIPELINE READY: {'YES (100% FULL POWER)' if all_ready else 'PARTIAL - CHECK MISSING CATEGORIES'}")
    print("=" * 98)
    return results


def _latest_quarter_end_str(dt: datetime) -> str:
    y, m = dt.year, dt.month
    if m <= 3:
        return f"{y - 1}1231"
    if m <= 6:
        return f"{y}0331"
    if m <= 9:
        return f"{y}0630"
    return f"{y}0930"


def _recent_quarter_ends(dt: datetime, n: int = 2) -> list[str]:
    q_ends = ["0331", "0630", "0930", "1231"]
    cands: list[str] = []
    for y in (dt.year, dt.year - 1):
        for q in reversed(q_ends):
            s = f"{y}{q}"
            if pd.Timestamp(s) <= pd.Timestamp(dt.strftime("%Y%m%d")):
                cands.append(s)
    return cands[:n]


def _default_target_date_bjt() -> pd.Timestamp:
    """Latest completed A-share trading session date (before 15:15 BJT -> yesterday)."""
    now = _now_bjt()
    if now.hour < 15 or (now.hour == 15 and now.minute < 15):
        d = (now - timedelta(days=1)).date()
    else:
        d = now.date()
    return pd.Timestamp(d, tz="UTC")


def _discover_missing_trading_dates(
    last_panel_date: pd.Timestamp,
    target_end: pd.Timestamp,
    *,
    tail_calendar_days: int = 50,
) -> tuple[list[pd.Timestamp], dict[str, pd.DataFrame]]:
    """Query benchmark index history to discover exact completed A-share trading days after last_panel_date."""
    start_dt = (last_panel_date - timedelta(days=max(10, int(tail_calendar_days)))).to_pydatetime()
    end_dt = (target_end + timedelta(days=1)).to_pydatetime()
    bench_dfs: dict[str, pd.DataFrame] = {}

    for sym in BENCHMARK_INDICES:
        try:
            df = fetch_a_share_index_history(sym, start_dt, end_dt)
            if df is not None and not df.empty:
                bench_dfs[sym] = df
        except Exception as exc:
            print(f"[WARN] Benchmark fetch failed for {sym}: {exc}", flush=True)

    cal_df = bench_dfs.get("000001.SH")
    if cal_df is None or cal_df.empty:
        cal_df = bench_dfs.get("000300.SH")
    if cal_df is None or cal_df.empty:
        # Fallback to liquid blue-chip Sina daily bar calendar
        cal_df = normalize_ohlcv(fetch_akshare_history("600519.SH", start_dt, end_dt))
    if cal_df is None or cal_df.empty:
        return [], bench_dfs

    idx = pd.DatetimeIndex(cal_df.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    idx = idx.normalize().unique().sort_values()
    missing = [d for d in idx if last_panel_date < d <= target_end]
    return missing, bench_dfs


def reconcile_recent_benchmarks(
    panel_dict: dict[str, np.ndarray],
    dates: pd.DatetimeIndex,
    bench_dfs: dict[str, pd.DataFrame],
    *,
    lookback_days: int = 30,
) -> dict[str, int]:
    """Self-heal missing/NaN benchmark index closes across the recent `lookback_days` sessions."""
    patched: dict[str, int] = {}
    if len(dates) == 0 or lookback_days <= 0:
        return patched
    lo = max(0, len(dates) - int(lookback_days))
    for sym, bkey in BENCHMARK_KEY_MAP.items():
        if bkey not in panel_dict:
            continue
        bdf = bench_dfs.get(sym)
        if bdf is None or bdf.empty or "close" not in bdf.columns:
            continue
        bidx = pd.DatetimeIndex(bdf.index)
        bidx = bidx.tz_localize("UTC") if bidx.tz is None else bidx.tz_convert("UTC")
        s_close = pd.Series(pd.to_numeric(bdf["close"], errors="coerce").to_numpy(), index=bidx.normalize())
        s_close = s_close[~s_close.index.duplicated(keep="last")]
        cnt = 0
        for idx_back in range(lo, len(dates)):
            cur = float(panel_dict[bkey][idx_back])
            if np.isfinite(cur) and cur > 0.0:
                continue
            d = dates[idx_back].tz_convert("UTC").normalize()
            if d in s_close.index:
                val = float(s_close.loc[d])
                if np.isfinite(val) and val > 0.0:
                    panel_dict[bkey][idx_back] = val
                    cnt += 1
        if cnt > 0:
            patched[bkey] = cnt
    return patched


def update_macro_etf_parquets(
    etf_dir: Path,
    target_end: pd.Timestamp,
) -> dict[str, str]:
    """Incrementally update all 7 pure-domestic macro ETF parquets with price + NAV + premium."""
    etf_dir.mkdir(parents=True, exist_ok=True)
    last_dates: dict[str, str] = {}
    end_str = target_end.strftime("%Y%m%d")

    for sym in DOMESTIC_MACRO_ETFS:
        path = etf_dir / f"{sym}.parquet"
        code = sym.split(".")[0]
        old_df = pd.read_parquet(path) if path.exists() else pd.DataFrame()
        if not old_df.empty:
            if not isinstance(old_df.index, pd.DatetimeIndex):
                old_df.index = pd.to_datetime(old_df["净值日期"])
            old_df.index = (
                old_df.index.tz_localize("UTC")
                if old_df.index.tz is None
                else old_df.index.tz_convert("UTC")
            )
            old_df = old_df.sort_index()
            last_dt = old_df.index[-1]
        else:
            last_dt = pd.Timestamp("2017-01-01", tz="UTC")

        start_str = (last_dt - timedelta(days=10)).strftime("%Y%m%d")
        try:
            px_raw = _fetch_macro_etf_price_history(sym, start_str, end_str)
            nav_raw = _call_with_retry(
                lambda c=code: ak.fund_open_fund_info_em(symbol=c, indicator="单位净值走势"), retries=2
            )
            acc_raw = _call_with_retry(
                lambda c=code: ak.fund_open_fund_info_em(symbol=c, indicator="累计净值走势"), retries=2
            )
        except Exception as exc:
            print(f"[WARN] Macro ETF update failed for {sym}: {exc}", flush=True)
            if not old_df.empty:
                last_dates[sym] = str(old_df.index[-1].date())
            continue

        if px_raw is None or px_raw.empty:
            if not old_df.empty:
                last_dates[sym] = str(old_df.index[-1].date())
            continue

        px = px_raw.copy()
        px["dt"] = pd.to_datetime(px["dt"]).dt.tz_localize("UTC").dt.normalize()
        px = px[["dt", "mkt_open", "mkt_close", "mkt_volume"]].drop_duplicates("dt").set_index("dt").sort_index()
        for c in ("mkt_open", "mkt_close", "mkt_volume"):
            px[c] = pd.to_numeric(px[c], errors="coerce")

        nav = pd.DataFrame()
        if nav_raw is not None and not nav_raw.empty:
            nav = nav_raw.rename(columns={"净值日期": "dt", "单位净值": "unit_nav", "日增长率": "daily_ret_pct"})
            nav["dt"] = pd.to_datetime(nav["dt"]).dt.tz_localize("UTC").dt.normalize()
            nav = nav[["dt", "unit_nav", "daily_ret_pct"]].drop_duplicates("dt").set_index("dt").sort_index()
            nav["unit_nav"] = pd.to_numeric(nav["unit_nav"], errors="coerce")
            nav["daily_ret_pct"] = pd.to_numeric(nav["daily_ret_pct"], errors="coerce")

        acc = pd.Series(dtype=float)
        if acc_raw is not None and not acc_raw.empty:
            acc_df = acc_raw.rename(columns={"净值日期": "dt", "累计净值": "acc_nav"})
            acc_df["dt"] = pd.to_datetime(acc_df["dt"]).dt.tz_localize("UTC").dt.normalize()
            acc = pd.to_numeric(acc_df.drop_duplicates("dt").set_index("dt")["acc_nav"], errors="coerce")

        new_dts = [d for d in px.index if d > last_dt and d <= target_end]
        if new_dts:
            prev_tr_nav = float(old_df["tr_nav"].iloc[-1]) if (not old_df.empty and "tr_nav" in old_df.columns) else 1.0
            prev_mc = float(old_df["mkt_close"].iloc[-1]) if (not old_df.empty and "mkt_close" in old_df.columns) else np.nan
            rows: list[dict[str, Any]] = []
            for d in new_dts:
                mo = float(px.loc[d, "mkt_open"])
                mc = float(px.loc[d, "mkt_close"])
                mv = float(px.loc[d, "mkt_volume"])
                unav = float(nav.loc[d, "unit_nav"]) if (not nav.empty and d in nav.index and pd.notna(nav.loc[d, "unit_nav"])) else mc
                dret_pct = float(nav.loc[d, "daily_ret_pct"]) if (not nav.empty and d in nav.index and pd.notna(nav.loc[d, "daily_ret_pct"])) else np.nan
                anav = float(acc.loc[d]) if (not acc.empty and d in acc.index and pd.notna(acc.loc[d])) else unav

                if np.isfinite(dret_pct):
                    tr_r = dret_pct / 100.0
                else:
                    tr_r = (mc / prev_mc - 1.0) if (np.isfinite(prev_mc) and prev_mc > 0.0 and np.isfinite(mc) and mc > 0.0) else 0.0
                    dret_pct = tr_r * 100.0
                if np.isfinite(mc) and mc > 0.0:
                    prev_mc = mc
                prev_tr_nav = prev_tr_nav * (1.0 + tr_r)
                prem = (mc / unav - 1.0) if unav > 0.0 else 0.0
                rows.append(
                    {
                        "datetime": d,
                        "净值日期": d.strftime("%Y-%m-%d"),
                        "单位净值": unav,
                        "累计净值": anav,
                        "日增长率": dret_pct,
                        "申购状态": "场内买入",
                        "赎回状态": "场内卖出",
                        "unit_nav": unav,
                        "acc_nav": anav,
                        "daily_ret_pct": dret_pct,
                        "tr_ret": tr_r,
                        "tr_nav": prev_tr_nav,
                        "mkt_open": mo,
                        "mkt_close": mc,
                        "mkt_volume": mv,
                        "premium_pct": prem,
                    }
                )
            add_df = pd.DataFrame(rows).set_index("datetime")
            add_df.index.name = "datetime"
            merged = pd.concat([old_df, add_df], axis=0)
            merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        elif not old_df.empty:
            merged = old_df.copy()
        else:
            continue

        # Self-heal last 30 sessions whenever official fund NAV/return publishes after an early afternoon crawl
        healed_from_pos: int | None = None
        if not nav.empty and not merged.empty:
            tail_start = max(0, len(merged) - 30)
            for pos in range(tail_start, len(merged)):
                d = merged.index[pos]
                if d not in nav.index:
                    continue
                off_unav = float(nav.loc[d, "unit_nav"]) if pd.notna(nav.loc[d, "unit_nav"]) else np.nan
                off_dret = float(nav.loc[d, "daily_ret_pct"]) if pd.notna(nav.loc[d, "daily_ret_pct"]) else np.nan
                if not (np.isfinite(off_unav) and off_unav > 0.0):
                    continue
                cur_unav = float(pd.to_numeric(merged.iloc[pos].get("unit_nav"), errors="coerce"))
                cur_dret = float(pd.to_numeric(merged.iloc[pos].get("daily_ret_pct"), errors="coerce"))
                unav_diff = (not np.isfinite(cur_unav)) or abs(cur_unav - off_unav) > 1e-5
                dret_diff = np.isfinite(off_dret) and ((not np.isfinite(cur_dret)) or abs(cur_dret - off_dret) > 1e-4)
                if not (unav_diff or dret_diff):
                    continue

                mc = float(pd.to_numeric(merged.iloc[pos].get("mkt_close"), errors="coerce"))
                off_anav = float(acc.loc[d]) if (not acc.empty and d in acc.index and pd.notna(acc.loc[d])) else off_unav
                merged.iloc[pos, merged.columns.get_loc("unit_nav")] = off_unav
                if "单位净值" in merged.columns:
                    merged.iloc[pos, merged.columns.get_loc("单位净值")] = off_unav
                if "acc_nav" in merged.columns:
                    merged.iloc[pos, merged.columns.get_loc("acc_nav")] = off_anav
                if "累计净值" in merged.columns:
                    merged.iloc[pos, merged.columns.get_loc("累计净值")] = off_anav
                if np.isfinite(off_dret):
                    merged.iloc[pos, merged.columns.get_loc("daily_ret_pct")] = off_dret
                    if "日增长率" in merged.columns:
                        merged.iloc[pos, merged.columns.get_loc("日增长率")] = off_dret
                    if "tr_ret" in merged.columns:
                        merged.iloc[pos, merged.columns.get_loc("tr_ret")] = off_dret / 100.0
                if "premium_pct" in merged.columns and np.isfinite(mc) and mc > 0.0:
                    merged.iloc[pos, merged.columns.get_loc("premium_pct")] = mc / off_unav - 1.0
                if healed_from_pos is None:
                    healed_from_pos = pos

            if healed_from_pos is not None and "tr_nav" in merged.columns and "tr_ret" in merged.columns:
                base_nav = float(merged["tr_nav"].iloc[healed_from_pos - 1]) if healed_from_pos > 0 else 1.0
                if not (np.isfinite(base_nav) and base_nav > 0.0):
                    base_nav = 1.0
                cur_nav = base_nav
                tr_nav_col = merged.columns.get_loc("tr_nav")
                tr_ret_col = merged.columns.get_loc("tr_ret")
                for pos in range(healed_from_pos, len(merged)):
                    r_val = float(pd.to_numeric(merged.iloc[pos, tr_ret_col], errors="coerce"))
                    cur_nav = cur_nav * (1.0 + (r_val if np.isfinite(r_val) else 0.0))
                    merged.iloc[pos, tr_nav_col] = cur_nav

        if not new_dts and healed_from_pos is None:
            last_dates[sym] = str(merged.index[-1].date())
            continue

        # Normalize mixed datetime.date / str / NaN object columns so pyarrow never fails
        merged["净值日期"] = pd.DatetimeIndex(merged.index).strftime("%Y-%m-%d").astype(str)
        for col in merged.columns:
            if col in ("申购状态", "赎回状态") or merged[col].dtype == object:
                merged[col] = merged[col].fillna("").astype(str)
        tmp_pq = path.with_suffix(".tmp.parquet")
        merged.to_parquet(tmp_pq, engine="pyarrow")
        os.replace(tmp_pq, path)
        last_dates[sym] = str(merged.index[-1].date())

    latest_etf = max(last_dates.values()) if last_dates else "N/A"
    print(f"  [ETF] Macro ETFs ready ({len(last_dates)}/{len(DOMESTIC_MACRO_ETFS)}, latest={latest_etf})", flush=True)
    return last_dates


def _to_1e8_rmb(val: float) -> float:
    """Normalize SSE/SZSE/CSDC margin figure (Yuan vs 1e8 RMB / Yi Yuan) into 1e8 RMB units."""
    if not np.isfinite(val):
        return np.nan
    return val / 1e8 if abs(val) > 1e5 else val


def _bse_to_1e8_rmb(val: float) -> float:
    """Normalize BSE margin figure (`stock_margin_bse` returns 1e4 RMB / Wan Yuan) into 1e8 RMB."""
    if not np.isfinite(val):
        return np.nan
    if abs(val) > 1e8:
        return val / 1e8  # Yuan fallback -> 1e8 RMB
    return val / 1e4  # Official BSE API always reports in 1e4 RMB (Wan Yuan) -> 1e8 RMB (Yi Yuan)


def _fetch_margin_series(
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    *,
    wait_seconds: int = 0,
) -> pd.DataFrame:
    """Fetch official A-share market margin combining exact CSDC totals with earliest direct exchange APIs.

    Priority:
      1. CSDC / EastMoney unified market summary (`stock_margin_account_info`, ~09:00-09:30 BJT):
         matches historical `.npz` schema to 6 decimals for all settled dates.
      2. Direct official exchange sums: SSE (`stock_margin_sse` / Jin10 mirror) + SZSE (`stock_margin_szse_js`
         / `stock_margin_szse`) + BSE (`stock_margin_bse`, converted from Wan Yuan to Yi Yuan via `/1e4`)
         fill the freshest 08:35-09:05 BJT session before CSDC publishes.
    """
    window_start = start_date - timedelta(days=10)
    s_str = window_start.strftime("%Y%m%d")
    e_str = end_date.strftime("%Y%m%d")

    def _query_sse_direct() -> pd.DataFrame:
        sse_rows: dict[pd.Timestamp, tuple[float, float]] = {}
        try:
            sse_df = ak.stock_margin_sse(start_date=s_str, end_date=e_str)
            if sse_df is not None and not sse_df.empty:
                dt_col = next((c for c in sse_df.columns if "日期" in c), None)
                bal_col = next((c for c in sse_df.columns if "融资余额" in c), None)
                buy_col = next((c for c in sse_df.columns if "融资买入" in c), None)
                if dt_col and bal_col and buy_col:
                    for _, r in sse_df.iterrows():
                        d = pd.to_datetime(r[dt_col], errors="coerce")
                        if pd.isna(d):
                            continue
                        dt = d.tz_localize("UTC").normalize() if d.tzinfo is None else d.tz_convert("UTC").normalize()
                        b = _to_1e8_rmb(float(pd.to_numeric(r[bal_col], errors="coerce")))
                        m = _to_1e8_rmb(float(pd.to_numeric(r[buy_col], errors="coerce")))
                        if np.isfinite(b) and np.isfinite(m):
                            sse_rows[dt] = (b, m)
        except Exception as exc:
            print(f"[WARN] Direct SSE margin query failed: {exc}", flush=True)

        # Jin10 SSE mirror fallback/supplement if SSE direct missed `end_date` or failed
        if (end_date not in sse_rows) and hasattr(ak, "stock_margin_sse_js"):
            try:
                js_df = ak.stock_margin_sse_js()
                if js_df is not None and not js_df.empty and "日期" in js_df.columns:
                    dts = pd.to_datetime(js_df["日期"], errors="coerce")
                    mask = dts.notna() & (dts >= window_start.tz_localize(None)) & (dts <= end_date.tz_localize(None))
                    for _, r in js_df.loc[mask].iterrows():
                        dt = pd.to_datetime(r["日期"]).tz_localize("UTC").normalize()
                        if dt in sse_rows:
                            continue
                        b = _to_1e8_rmb(float(pd.to_numeric(r.get("融资余额"), errors="coerce")))
                        m = _to_1e8_rmb(float(pd.to_numeric(r.get("融资买入额"), errors="coerce")))
                        if np.isfinite(b) and np.isfinite(m):
                            sse_rows[dt] = (b, m)
            except Exception as exc:
                print(f"[WARN] Jin10 SSE margin mirror failed: {exc}", flush=True)

        if not sse_rows:
            return pd.DataFrame(columns=["sse_bal", "sse_buy"])
        df_out = pd.DataFrame(
            [{"dt": k, "sse_bal": v[0], "sse_buy": v[1]} for k, v in sorted(sse_rows.items())]
        ).set_index("dt")
        return df_out

    def _query_szse_map(target_dates: pd.DatetimeIndex) -> dict[pd.Timestamp, tuple[float, float]]:
        sz_rows: dict[pd.Timestamp, tuple[float, float]] = {}
        # Try Jin10 SZSE mirror FIRST in a single fast JSON request (~1.5s, works on overseas/Kaggle IPs)
        if hasattr(ak, "stock_margin_szse_js"):
            try:
                js_df = ak.stock_margin_szse_js()
                if js_df is not None and not js_df.empty and "日期" in js_df.columns:
                    dts = pd.to_datetime(js_df["日期"], errors="coerce")
                    mask = dts.notna() & (dts >= window_start.tz_localize(None)) & (dts <= end_date.tz_localize(None))
                    for _, r in js_df.loc[mask].iterrows():
                        dt = pd.to_datetime(r["日期"]).tz_localize("UTC").normalize()
                        b = _to_1e8_rmb(float(pd.to_numeric(r.get("融资余额"), errors="coerce")))
                        m = _to_1e8_rmb(float(pd.to_numeric(r.get("融资买入额"), errors="coerce")))
                        if np.isfinite(b) and np.isfinite(m):
                            sz_rows[dt] = (b, m)
            except Exception as exc:
                print(f"[WARN] Jin10 SZSE margin mirror failed: {exc}", flush=True)

        # Supplement any still-missing date (e.g. freshest 08:35 BJT) via direct szse.cn; abort on first network error
        missing_sz = [d for d in target_dates if d not in sz_rows]
        for d in missing_sz:
            try:
                sz_df = ak.stock_margin_szse(date=d.strftime("%Y%m%d"))
                if sz_df is None or sz_df.empty:
                    continue
                sz_bal_s = pd.to_numeric(sz_df.get("融资余额"), errors="coerce").dropna()
                sz_buy_s = pd.to_numeric(sz_df.get("融资买入额"), errors="coerce").dropna()
                if sz_bal_s.empty or sz_buy_s.empty:
                    continue
                sz_b = _to_1e8_rmb(float(sz_bal_s.iloc[0]))
                sz_m = _to_1e8_rmb(float(sz_buy_s.iloc[0]))
                if np.isfinite(sz_b) and np.isfinite(sz_m):
                    sz_rows[d] = (sz_b, sz_m)
            except Exception:
                break
        return sz_rows

    def _query_once() -> pd.DataFrame:
        exch_df = pd.DataFrame(columns=["margin_balance", "margin_buy", "avg_collateral_ratio"])

        # 1. Exchange / Jin10 mirror APIs (SSE + SZSE + BSE, earliest at 08:30-08:45 BJT)
        sse_df = _query_sse_direct()
        if not sse_df.empty:
            sz_map = _query_szse_map(sse_df.index)
            bse_enabled = hasattr(ak, "stock_margin_bse")
            for d in sse_df.index:
                if d not in sz_map:
                    continue
                sz_b, sz_m = sz_map[d]
                bse_b = 0.0
                bse_m = 0.0
                if bse_enabled:
                    try:
                        bse_df = ak.stock_margin_bse(date=d.strftime("%Y%m%d"))
                        if bse_df is not None and not bse_df.empty:
                            bb = pd.to_numeric(bse_df.get("融资余额"), errors="coerce").dropna()
                            bm = pd.to_numeric(bse_df.get("融资买入额"), errors="coerce").dropna()
                            if not bb.empty and np.isfinite(bb.iloc[0]):
                                cand_b = _bse_to_1e8_rmb(float(bb.iloc[0]))
                                if 0.0 <= cand_b <= 2000.0:
                                    bse_b = cand_b
                            if not bm.empty and np.isfinite(bm.iloc[0]):
                                cand_m = _bse_to_1e8_rmb(float(bm.iloc[0]))
                                if 0.0 <= cand_m <= 500.0:
                                    bse_m = cand_m
                    except Exception:
                        bse_enabled = False

                tot_b = float(sse_df.loc[d, "sse_bal"]) + sz_b + bse_b
                tot_m = float(sse_df.loc[d, "sse_buy"]) + sz_m + bse_m
                if tot_b > 0.0 and 0.0 < tot_m < tot_b * 0.50:
                    exch_df.loc[d, "margin_balance"] = tot_b
                    exch_df.loc[d, "margin_buy"] = tot_m
                    exch_df.loc[d, "avg_collateral_ratio"] = np.nan

        # 2. EastMoney / CSDC unified summary (exact 6-decimal match for historical/settled dates)
        em_df = pd.DataFrame(columns=["margin_balance", "margin_buy", "avg_collateral_ratio"])
        try:
            df_csdc = ak.stock_margin_account_info()
            if df_csdc is not None and not df_csdc.empty and "日期" in df_csdc.columns:
                df_c = df_csdc.copy()
                df_c["dt"] = pd.to_datetime(df_c["日期"]).dt.tz_localize("UTC").dt.normalize()
                df_c = df_c.drop_duplicates("dt").set_index("dt").sort_index()
                c_bal = pd.to_numeric(df_c.get("融资余额"), errors="coerce").map(_to_1e8_rmb)
                c_buy = pd.to_numeric(df_c.get("融资买入额"), errors="coerce").map(_to_1e8_rmb)
                c_col = pd.to_numeric(df_c.get("平均维持担保比例"), errors="coerce")
                em_df = pd.DataFrame(
                    {"margin_balance": c_bal, "margin_buy": c_buy, "avg_collateral_ratio": c_col},
                    index=df_c.index,
                )
        except Exception as exc:
            print(f"[WARN] EastMoney/CSDC margin summary failed: {exc}", flush=True)

        if em_df.empty:
            return exch_df.sort_index()
        if exch_df.empty:
            return em_df.sort_index()
        # Prefer authoritative CSDC unified totals whenever settled, while preserving fresher 08:35 BJT exchange dates
        return em_df.combine_first(exch_df).sort_index()

    df_m = _query_once()
    deadline = time.time() + max(0, int(wait_seconds))
    while time.time() < deadline:
        if (not df_m.empty) and (end_date in df_m.index) and pd.notna(df_m.loc[end_date, "margin_balance"]):
            break
        print(
            f"  [MARGIN] Waiting for {end_date.date()} official exchange margin publication (retrying in 20s)...",
            flush=True,
        )
        time.sleep(20)
        df_m = _query_once()
    return df_m


def _parse_tencent_quote_text(text: str, tx_to_sym: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Parse raw `qt.gtimg.cn` response payload into panel-aligned OHLCV + valuation rows."""
    rows: dict[str, dict[str, Any]] = {}
    for tx_code, payload in re.findall(r'v_([A-Za-z0-9_]+)="(.*?)";', text, re.S):
        sym = tx_to_sym.get(tx_code.lower())
        if sym is None:
            continue
        fields = payload.split("~")
        if len(fields) < 47:
            continue

        def _f(idx: int) -> float:
            try:
                v = float(fields[idx])
                return v if np.isfinite(v) else np.nan
            except Exception:
                return np.nan

        name_s = str(fields[1]).strip()
        close_v = _f(3)
        prev_close_v = _f(4)
        open_v = _f(5)
        high_v = _f(33)
        low_v = _f(34)
        vol_lots = _f(36) if np.isfinite(_f(36)) else _f(6)
        amt_wan = _f(37)
        turn_pct = _f(38)
        pe_ttm = _f(39)
        circ_yi = _f(44)
        total_yi = _f(45)
        pb = _f(46)
        q_ts = str(fields[30]).strip()
        q_date = q_ts[:8] if len(q_ts) >= 8 and q_ts[:8].isdigit() else ""

        if not (np.isfinite(close_v) and close_v > 0.0):
            continue
        open_clean = open_v if (np.isfinite(open_v) and open_v > 0.0) else close_v
        high_clean = high_v if (np.isfinite(high_v) and high_v > 0.0) else max(open_clean, close_v)
        low_clean = low_v if (np.isfinite(low_v) and low_v > 0.0) else min(open_clean, close_v)
        high_clean = max(high_clean, open_clean, close_v)
        low_clean = min(low_clean, open_clean, close_v)
        # Tencent qt.gtimg.cn reports volume in shares for STAR Market (688/689) and in 100-share lots elsewhere
        vol_mult = 1.0 if sym.startswith(("688", "689")) else 100.0
        rows[sym] = {
            "name": name_s,
            "is_st": ("ST" in name_s.upper()) or ("退" in name_s),
            "prev_close": prev_close_v if (np.isfinite(prev_close_v) and prev_close_v > 0.0) else np.nan,
            "open": open_clean,
            "high": high_clean,
            "low": low_clean,
            "close": close_v,
            "volume": vol_lots * vol_mult if np.isfinite(vol_lots) else np.nan,  # normalize to shares
            "amount": amt_wan * 10000.0 if np.isfinite(amt_wan) else np.nan,  # 1e4 RMB -> RMB
            "turnover_rate": turn_pct / 100.0 if np.isfinite(turn_pct) else np.nan,  # % -> decimal fraction
            "val_total_mv": total_yi * 1e8 if np.isfinite(total_yi) else np.nan,  # 1e8 RMB -> RMB
            "val_circ_mv": circ_yi * 1e8 if np.isfinite(circ_yi) else np.nan,  # 1e8 RMB -> RMB
            "val_pe_ttm": pe_ttm,
            "val_pb": pb,
            "quote_date": q_date,
        }
    return rows


def _fetch_tencent_spot_snapshot(
    symbols: list[str],
    *,
    batch_size: int = 60,
    max_workers: int = 8,
    timeout: float = 10.0,
) -> pd.DataFrame:
    """Fetch A-share spot OHLCV + PE/PB/MV snapshot via Tencent `qt.gtimg.cn` (works on overseas IPs)."""
    tx_to_sym: dict[str, str] = {}
    tx_codes: list[str] = []
    for sym in symbols:
        tx = _canonical_to_tx_code(sym)
        if tx is not None:
            tx_to_sym[tx] = sym
            tx_codes.append(tx)
    if not tx_codes:
        return pd.DataFrame()

    batches = [tx_codes[i : i + batch_size] for i in range(0, len(tx_codes), batch_size)]
    headers = {"User-Agent": "Mozilla/5.0"}

    def _fetch_batch(batch: list[str]) -> dict[str, dict[str, Any]]:
        url = "https://qt.gtimg.cn/q=" + ",".join(batch)
        for attempt in range(2):
            try:
                r = requests.get(url, headers=headers, timeout=timeout)
                r.raise_for_status()
                r.encoding = "gbk"
                return _parse_tencent_quote_text(r.text, tx_to_sym)
            except Exception:
                if attempt == 0:
                    time.sleep(0.4)
        return {}

    merged: dict[str, dict[str, Any]] = {}
    if max_workers <= 1 or len(batches) <= 1:
        for b in batches:
            merged.update(_fetch_batch(b))
    else:
        with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
            for res in pool.map(_fetch_batch, batches):
                merged.update(res)
    return pd.DataFrame.from_dict(merged, orient="index")


def _fetch_spot_valuation_snapshot(
    code_to_sym: dict[str, str],
    *,
    symbols: list[str] | None = None,
    max_workers: int = 8,
) -> pd.DataFrame:
    """Fetch A-share spot + valuation snapshot (Tencent batch primary; EastMoney push2 fallback)."""
    if symbols:
        try:
            tx_df = _fetch_tencent_spot_snapshot(symbols, max_workers=max_workers)
            if not tx_df.empty:
                return tx_df
        except Exception as exc:
            print(f"[WARN] Tencent batch spot snapshot failed: {exc}", flush=True)

    try:
        raw = ak.stock_zh_a_spot_em()
    except Exception as exc:
        print(f"[WARN] EastMoney spot snapshot failed: {exc}", flush=True)
        return pd.DataFrame()
    if raw is None or raw.empty or "代码" not in raw.columns:
        return pd.DataFrame()

    rows: dict[str, dict[str, Any]] = {}
    for _, r in raw.iterrows():
        sym = _normalize_code_to_symbol(r["代码"], code_to_sym)
        if sym is None:
            continue
        name_s = str(r.get("名称", "")).strip()
        turn_pct = float(pd.to_numeric(r.get("换手率"), errors="coerce"))
        rows[sym] = {
            "name": name_s,
            "is_st": ("ST" in name_s.upper()) or ("退" in name_s),
            "prev_close": float(pd.to_numeric(r.get("昨收"), errors="coerce")),
            "open": float(pd.to_numeric(r.get("今开"), errors="coerce")),
            "high": float(pd.to_numeric(r.get("最高"), errors="coerce")),
            "low": float(pd.to_numeric(r.get("最低"), errors="coerce")),
            "close": float(pd.to_numeric(r.get("最新价"), errors="coerce")),
            "volume": float(pd.to_numeric(r.get("成交量"), errors="coerce")) * 100.0,  # lots -> shares
            "amount": float(pd.to_numeric(r.get("成交额"), errors="coerce")),
            "turnover_rate": turn_pct / 100.0 if np.isfinite(turn_pct) else np.nan,  # % -> decimal fraction
            "val_total_mv": float(pd.to_numeric(r.get("总市值"), errors="coerce")),
            "val_circ_mv": float(pd.to_numeric(r.get("流通市值"), errors="coerce")),
            "val_pe_ttm": float(pd.to_numeric(r.get("市盈率-动态"), errors="coerce")),
            "val_pb": float(pd.to_numeric(r.get("市净率"), errors="coerce")),
            "quote_date": "",
        }
    return pd.DataFrame.from_dict(rows, orient="index")


EASTMONEY_VALUATION_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
EASTMONEY_VALUATION_REPORT = "RPT_VALUEANALYSIS_DET"
EASTMONEY_VALUATION_COLUMNS = (
    "SECURITY_CODE,TRADE_DATE,TOTAL_MARKET_CAP,NOTLIMITED_MARKETCAP_A,"
    "FREE_SHARES_A,PE_TTM,PB_MRQ,PS_TTM,PCF_OCF_TTM,PEG_CAR"
)
# Empirically verified 1.000000 parity (p10/p50/p90) against historical research_panel_2018_2026.npz
EASTMONEY_VALUATION_FIELD_MAP: tuple[tuple[str, str], ...] = (
    ("TOTAL_MARKET_CAP", "val_total_mv"),
    ("NOTLIMITED_MARKETCAP_A", "val_circ_mv"),
    ("FREE_SHARES_A", "outstanding_share"),
    ("PE_TTM", "val_pe_ttm"),
    ("PB_MRQ", "val_pb"),
    ("PS_TTM", "val_ps"),
    ("PCF_OCF_TTM", "val_pcf"),
    ("PEG_CAR", "val_peg"),
)
OFFICIAL_VALUATION_KEYS: tuple[str, ...] = tuple(panel_k for _, panel_k in EASTMONEY_VALUATION_FIELD_MAP)
_POSITIVE_ONLY_VALUATION_KEYS: frozenset[str] = frozenset({"val_total_mv", "val_circ_mv", "outstanding_share"})


def _fetch_eastmoney_valuation_page(
    date_iso: str,
    *,
    page_number: int = 1,
    page_size: int = 500,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Fetch a single paginated JSON slice from EastMoney `RPT_VALUEANALYSIS_DET` for `date_iso` (YYYY-MM-DD)."""
    params = {
        "sortColumns": "SECURITY_CODE",
        "sortTypes": "1",
        "pageSize": str(int(page_size)),
        "pageNumber": str(int(page_number)),
        "reportName": EASTMONEY_VALUATION_REPORT,
        "columns": EASTMONEY_VALUATION_COLUMNS,
        "source": "WEB",
        "client": "WEB",
        "filter": f"(TRADE_DATE='{date_iso}')",
    }
    headers = {"User-Agent": "Mozilla/5.0"}

    def _req() -> dict[str, Any]:
        resp = requests.get(EASTMONEY_VALUATION_URL, params=params, headers=headers, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        return payload if isinstance(payload, dict) else {}

    return _call_with_retry(_req, retries=3, delay=1.0)


def _probe_eastmoney_daily_valuation(date_yyyymmdd: str, *, timeout: float = 15.0) -> pd.DataFrame:
    """Fast 1-page connectivity probe for EastMoney `RPT_VALUEANALYSIS_DET` cross-section endpoint."""
    date_iso = pd.Timestamp(date_yyyymmdd).strftime("%Y-%m-%d")
    payload = _fetch_eastmoney_valuation_page(date_iso, page_number=1, page_size=50, timeout=timeout)
    rows = (payload.get("result") or {}).get("data") or []
    return pd.DataFrame(rows)


def parse_eastmoney_valuation_rows(
    rows: list[dict[str, Any]],
    code_to_sym: dict[str, str],
) -> dict[str, dict[str, float]]:
    """Parse raw `RPT_VALUEANALYSIS_DET` JSON rows into canonical symbol -> panel-aligned valuation dict."""
    parsed: dict[str, dict[str, float]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        sym = _normalize_code_to_symbol(str(row.get("SECURITY_CODE", "")), code_to_sym)
        if sym is None:
            continue
        rec: dict[str, float] = {}
        for api_col, panel_key in EASTMONEY_VALUATION_FIELD_MAP:
            raw_v = row.get(api_col)
            num_v = pd.to_numeric(raw_v, errors="coerce")
            if pd.isna(num_v):
                val = float("nan")
            else:
                val = float(num_v)
                if (not np.isfinite(val)) or (panel_key in _POSITIVE_ONLY_VALUATION_KEYS and val <= 0.0):
                    val = float("nan")
            rec[panel_key] = val
        parsed[sym] = rec
    return parsed


def _fetch_eastmoney_daily_valuation_cross_section(
    trade_date: pd.Timestamp,
    code_to_sym: dict[str, str],
    *,
    page_size: int = 500,
    timeout: float = 15.0,
    min_symbols: int = 1000,
) -> dict[str, dict[str, float]]:
    """Fetch full A-share official historical valuation cross-section for `trade_date` (~12 JSON pages)."""
    date_iso = pd.Timestamp(trade_date).strftime("%Y-%m-%d")
    try:
        first = _fetch_eastmoney_valuation_page(date_iso, page_number=1, page_size=page_size, timeout=timeout)
    except Exception as exc:
        print(f"[WARN] EastMoney official valuation fetch failed for {date_iso}: {exc}", flush=True)
        return {}

    res = first.get("result") or {}
    first_rows = res.get("data") or []
    if not first_rows:
        return {}

    total_pages = max(1, int(res.get("pages") or 1))
    all_rows: list[dict[str, Any]] = list(first_rows)
    for page in range(2, total_pages + 1):
        try:
            pg = _fetch_eastmoney_valuation_page(date_iso, page_number=page, page_size=page_size, timeout=timeout)
            pg_rows = (pg.get("result") or {}).get("data") or []
            if not pg_rows:
                print(
                    f"[WARN] EastMoney official valuation page {page}/{total_pages} returned empty for {date_iso}; aborting day.",
                    flush=True,
                )
                return {}
            all_rows.extend(pg_rows)
        except Exception as exc:
            print(f"[WARN] EastMoney official valuation page {page}/{total_pages} failed for {date_iso}: {exc}", flush=True)
            return {}

    parsed = parse_eastmoney_valuation_rows(all_rows, code_to_sym)
    if len(parsed) < min_symbols:
        return {}
    return parsed


def _ratio_exact_match_fraction(
    arr: np.ndarray,
    t_idx: int,
    close_ratio: np.ndarray,
    base_mask: np.ndarray,
    *,
    tol: float = 1e-4,
) -> tuple[int, float]:
    """Return `(n_valid, exact_match_frac)` measuring how many stocks moved identically to `close[t]/close[t-1]`."""
    cur = arr[t_idx].astype(np.float64)
    prv = arr[t_idx - 1].astype(np.float64)
    m = base_mask & np.isfinite(cur) & np.isfinite(prv) & (np.abs(prv) > 1e-6)
    n_valid = int(np.sum(m))
    if n_valid == 0:
        return 0, 0.0
    r_v = cur[m] / prv[m]
    r_c = close_ratio[m]
    exact = np.abs(r_v - r_c) / np.maximum(np.abs(r_c), 1e-6) < tol
    return n_valid, float(np.mean(exact))


def detect_valuation_repair_indices(
    panel_dict: dict[str, np.ndarray],
    *,
    lookback_days: int = 30,
    min_stocks: int = 100,
) -> list[int]:
    """Detect recent rows whose valuation multiples were close-ratio scaled or incomplete.

    Whenever any row in the recent lookback window is flagged, returns the contiguous tail from
    the earliest flagged row through the latest row so intermediate spot-only days are healed too.
    """
    if "close" not in panel_dict or "val_pe_ttm" not in panel_dict or "val_circ_mv" not in panel_dict:
        return []
    close = panel_dict["close"].astype(np.float64)
    n_t = int(close.shape[0])
    if n_t < 2 or lookback_days <= 0:
        return []

    traded = panel_dict["traded"].astype(bool) if "traded" in panel_dict else (np.isfinite(close) & (close > 0.0))
    pe = panel_dict["val_pe_ttm"]
    cmv = panel_dict["val_circ_mv"]
    ps = panel_dict.get("val_ps")
    pcf = panel_dict.get("val_pcf")

    lo = max(1, n_t - int(lookback_days))
    bad_rows: list[int] = []
    for t in range(lo, n_t):
        tr_t = traded[t]
        n_tr = int(np.sum(tr_t))
        if n_tr < min_stocks:
            continue
        base_m = tr_t & np.isfinite(close[t]) & (close[t] > 0.0) & np.isfinite(close[t - 1]) & (close[t - 1] > 0.0)
        r_c = np.where(base_m, close[t] / np.where(base_m, close[t - 1], 1.0), np.nan)

        n_pe, pe_ex = _ratio_exact_match_fraction(pe, t, r_c, base_m)
        n_mv, mv_ex = _ratio_exact_match_fraction(cmv, t, r_c, base_m)
        full_ratio_scaled = (n_pe >= min_stocks) and (n_mv >= min_stocks) and (pe_ex >= 0.998) and (mv_ex >= 0.998)

        aux_ratio_scaled = False
        if ps is not None and pcf is not None:
            n_ps, ps_ex = _ratio_exact_match_fraction(ps, t, r_c, base_m)
            n_pcf, pcf_ex = _ratio_exact_match_fraction(pcf, t, r_c, base_m)
            aux_ratio_scaled = (n_ps >= min_stocks) and (n_pcf >= min_stocks) and (ps_ex >= 0.998) and (pcf_ex >= 0.998)

        low_cov = False
        for arr_chk in (cmv, pe, ps, pcf):
            if arr_chk is None:
                continue
            cov = float(np.sum(tr_t & np.isfinite(arr_chk[t])) / max(n_tr, 1))
            if cov < 0.70:
                low_cov = True
                break

        if full_ratio_scaled or aux_ratio_scaled or low_cov:
            bad_rows.append(t)

    if not bad_rows:
        return []
    return list(range(min(bad_rows), n_t))


def apply_official_valuation_row(
    panel_dict: dict[str, np.ndarray],
    row_idx: int,
    val_map: dict[str, dict[str, float]],
    sym_to_idx: dict[str, int],
) -> int:
    """Overlay verified official EastMoney valuation columns onto `panel_dict` at `row_idx`."""
    updated = 0
    for sym, rec in val_map.items():
        j = sym_to_idx.get(sym)
        if j is None:
            continue
        touched = False
        for key in OFFICIAL_VALUATION_KEYS:
            if key not in panel_dict:
                continue
            v = rec.get(key, float("nan"))
            if np.isfinite(v):
                panel_dict[key][row_idx, j] = np.asarray(v, dtype=panel_dict[key].dtype)
                touched = True
        if touched:
            updated += 1
    return updated


def heal_recent_valuation_tail(
    panel_dict: dict[str, np.ndarray],
    dates: pd.DatetimeIndex,
    code_to_sym: dict[str, str],
    sym_to_idx: dict[str, int],
    *,
    lookback_days: int = 30,
    force_days: int = 0,
    min_stocks: int = 100,
    fetcher: Any | None = None,
) -> list[str]:
    """Self-heal recent close-ratio scaled or spot-only valuation rows via EastMoney `RPT_VALUEANALYSIS_DET`."""
    n_t = len(dates)
    if force_days > 0:
        target_rows = list(range(max(0, n_t - int(force_days)), n_t))
    else:
        target_rows = detect_valuation_repair_indices(panel_dict, lookback_days=lookback_days, min_stocks=min_stocks)

    if not target_rows:
        return []

    fetch_fn = fetcher if fetcher is not None else _fetch_eastmoney_daily_valuation_cross_section
    healed_dates: list[str] = []
    for t_idx in target_rows:
        d = dates[t_idx]
        val_map = fetch_fn(d, code_to_sym)
        if not val_map:
            continue
        n_upd = apply_official_valuation_row(panel_dict, t_idx, val_map, sym_to_idx)
        if n_upd > 0:
            d_str = str(d.date())
            healed_dates.append(d_str)
            print(
                f"  [VALUATION-HEAL] {d_str}: replaced with EastMoney official RPT_VALUEANALYSIS_DET "
                f"({n_upd} stocks, 8/8 official cols).",
                flush=True,
            )
    return healed_dates


def _fetch_multiday_ohlcv(
    symbols: list[str],
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    *,
    max_workers: int = 8,
) -> dict[str, pd.DataFrame]:
    """Multi-threaded incremental OHLCV fetch (Tencent `stock_zh_a_hist_tx` primary, Sina fallback)."""
    s_dt = (start_date - timedelta(days=5)).to_pydatetime()
    e_dt = (end_date + timedelta(days=1)).to_pydatetime()
    s_tx = s_dt.strftime("%Y%m%d")
    e_tx = e_dt.strftime("%Y%m%d")
    out: dict[str, pd.DataFrame] = {}

    def _fetch_one(sym: str) -> pd.DataFrame | None:
        # 1. Tencent daily history FIRST (~2.2x faster on Kaggle, pure JSON without JS engine)
        tx_code = _canonical_to_tx_code(sym)
        if tx_code is not None and hasattr(ak, "stock_zh_a_hist_tx"):
            for attempt in range(2):
                try:
                    tx_raw = ak.stock_zh_a_hist_tx(symbol=tx_code, start_date=s_tx, end_date=e_tx, adjust="qfq")
                    if tx_raw is not None and not tx_raw.empty:
                        df = normalize_ohlcv(tx_raw)
                        if not df.empty:
                            return df
                except Exception:
                    if attempt == 0:
                        time.sleep(0.3)
        # 2. Fallback to Sina history (also proportional qfq)
        for attempt in range(2):
            try:
                raw = fetch_akshare_history(sym, s_dt, e_dt)
                df = normalize_ohlcv(raw)
                if not df.empty:
                    return df
            except Exception:
                if attempt == 0:
                    time.sleep(0.3)
        return None

    # Warm up Sina JS engine on one symbol sequentially before spawning threads
    if symbols:
        df0 = _fetch_one(symbols[0])
        if df0 is not None:
            out[symbols[0]] = df0

    def _worker(sym: str) -> tuple[str, pd.DataFrame | None]:
        return sym, _fetch_one(sym)

    def _fmt_eta(sec: float) -> str:
        s = max(0, int(round(sec)))
        return f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"

    t0 = time.perf_counter()
    total = len(symbols)
    rem = symbols[1:]
    done = 1 if symbols else 0
    step = max(1, min(500, total // 10)) if total >= 50 else max(1, total)
    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        futs = {pool.submit(_worker, sym): sym for sym in rem}
        for fut in as_completed(futs):
            sym, df = fut.result()
            if df is not None:
                out[sym] = df
            done += 1
            if done % step == 0 or done == total:
                elapsed = max(time.perf_counter() - t0, 1e-3)
                rate = done / elapsed
                pct = 100.0 * done / max(total, 1)
                filled = int(round(20 * done / max(total, 1)))
                bar = "#" * filled + "-" * (20 - filled)
                tail = f"elapsed {_fmt_eta(elapsed)}" if done == total else f"ETA {_fmt_eta((total - done) / max(rate, 1e-3))}"
                print(
                    f"  [OHLCV] [{bar}] {done:4d}/{total} ({pct:5.1f}%) | ok={len(out)} | {rate:4.1f} sym/s | {tail}",
                    flush=True,
                )
    return out


def reconcile_corporate_actions(
    panel_dict: dict[str, np.ndarray],
    new_ohlcv: dict[str, np.ndarray],
    *,
    prev_close_first_day: np.ndarray | None = None,
    overlap_close_map: dict[int, float] | None = None,
    threshold: float = 0.005,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[dict[str, Any]]]:
    """Keep historical panel prices continuous proportional `qfq` across ex-dividend/split days.

    Compares the exchange-adjusted previous close (from Tencent spot `prev_close` on single-day
    updates, or overlapping `qfq` history at `last_panel_date` on multi-day backfills) against
    the panel's prior close. Whenever a dividend or split creates a gap > `threshold` (0.5%),
    rescales historical OHLC columns for that stock by `ratio = ref_prev_close / old_close`
    and sanitizes OHLC envelopes on the newly appended bars.
    """
    adj_panel = dict(panel_dict)
    for col in ("open", "high", "low", "close"):
        if col in adj_panel:
            adj_panel[col] = adj_panel[col].copy()

    clean_new = {k: v.copy() for k, v in new_ohlcv.items()}
    # Enforce OHLC envelope consistency on newly appended bars
    if all(c in clean_new for c in ("open", "high", "low", "close")):
        o_n = clean_new["open"]
        h_n = clean_new["high"]
        l_n = clean_new["low"]
        c_n = clean_new["close"]
        valid_c = np.isfinite(c_n) & (c_n > 0.0)
        o_n = np.where(valid_c & (~(np.isfinite(o_n) & (o_n > 0.0))), c_n, o_n)
        hi_env = np.fmax(o_n, c_n)
        lo_env = np.fmin(o_n, c_n)
        h_n = np.where(valid_c, np.fmax(np.where(np.isfinite(h_n) & (h_n > 0.0), h_n, hi_env), hi_env), h_n)
        l_n = np.where(valid_c, np.fmin(np.where(np.isfinite(l_n) & (l_n > 0.0), l_n, lo_env), lo_env), l_n)
        clean_new["open"] = o_n.astype(np.float32)
        clean_new["high"] = h_n.astype(np.float32)
        clean_new["low"] = l_n.astype(np.float32)

    old_close = adj_panel["close"]
    old_t, n_s = old_close.shape
    syms = adj_panel["symbols"]
    events: list[dict[str, Any]] = []

    for j in range(n_s):
        ref_prev = np.nan
        if overlap_close_map is not None and j in overlap_close_map:
            ref_prev = float(overlap_close_map[j])
        elif prev_close_first_day is not None and j < len(prev_close_first_day):
            ref_prev = float(prev_close_first_day[j])

        if not (np.isfinite(ref_prev) and ref_prev > 0.0):
            continue

        # Find most recent valid historical close (look back up to 60 trading days if recently suspended)
        old_c = np.nan
        look_lo = max(0, old_t - 60)
        for t_idx in range(old_t - 1, look_lo - 1, -1):
            v = float(old_close[t_idx, j])
            if np.isfinite(v) and v > 0.0:
                old_c = v
                break
        if not (np.isfinite(old_c) and old_c > 0.0):
            continue

        ratio = ref_prev / old_c
        if 0.10 < ratio < 5.0 and abs(ratio - 1.0) > threshold:
            scale = np.float32(ratio)
            for col in ("open", "high", "low", "close"):
                if col in adj_panel:
                    adj_panel[col][:, j] = (adj_panel[col][:, j].astype(np.float64) * float(scale)).astype(
                        adj_panel[col].dtype
                    )
            events.append(
                {
                    "symbol": str(syms[j]),
                    "old_close": round(old_c, 4),
                    "ref_prev_close": round(ref_prev, 4),
                    "adj_ratio": round(ratio, 6),
                }
            )
    return adj_panel, clean_new, events


def validate_panel_quality(
    out_panel: dict[str, np.ndarray],
    old_t: int,
    *,
    strict_min_traded_ratio: float = 0.70,
) -> dict[str, Any]:
    """Pre-write data quality gate guarding against unit bugs, broken crawls, and bad prices."""
    errors: list[str] = []
    warnings: list[str] = []

    close_new = out_panel["close"][old_t:].astype(np.float64)
    open_new = out_panel["open"][old_t:].astype(np.float64)
    high_new = out_panel["high"][old_t:].astype(np.float64)
    low_new = out_panel["low"][old_t:].astype(np.float64)
    ret_new = out_panel["returns"][old_t:].astype(np.float64)
    tr_new = out_panel["traded"][old_t:].astype(bool)
    turn_new = out_panel["turnover_rate"][old_t:].astype(np.float64)
    ipo_new = out_panel["days_since_ipo"][old_t:].astype(np.float64)
    k, n_s = close_new.shape

    non_pos = int(np.sum(tr_new & ((close_new <= 0.0) | (open_new <= 0.0) | (high_new <= 0.0) | (low_new <= 0.0))))
    if non_pos > 0:
        errors.append(f"Found {non_pos} non-positive OHLC prices on newly appended traded bars.")

    ohlc_bad = int(
        np.sum(tr_new & ((high_new < low_new - 1e-6) | (high_new < close_new * 0.995) | (low_new > close_new * 1.005)))
    )
    if ohlc_bad > 0:
        errors.append(f"Found {ohlc_bad} OHLC envelope violations on newly appended traded bars.")

    traded_per_day = [int(np.sum(tr_new[i])) for i in range(k)]
    min_traded = min(traded_per_day) if traded_per_day else 0
    if n_s >= 1000:
        req_min = int(n_s * strict_min_traded_ratio)
        if min_traded < req_min:
            errors.append(
                f"Traded stock count dropped to {min_traded}/{n_s} (< {req_min}); possible broken feed."
            )

    fin_turn = turn_new[tr_new & np.isfinite(turn_new) & (turn_new > 0.0)]
    med_turn = float(np.median(fin_turn)) if fin_turn.size > 0 else float("nan")
    if n_s >= 100 and np.isfinite(med_turn):
        if med_turn > 0.30 or med_turn < 0.0005:
            errors.append(
                f"Turnover rate median={med_turn:.4f} outside decimal fraction bounds [0.0005, 0.30] (unit mismatch?)."
            )

    ext_ret_counts: list[int] = []
    for i in range(k):
        m_i = tr_new[i] & np.isfinite(ret_new[i]) & (ipo_new[i] >= 60.0)
        ext_i = int(np.sum(m_i & (np.abs(ret_new[i]) > 0.35)))
        ext_ret_counts.append(ext_i)
        lim_i = max(15, int(0.005 * max(traded_per_day[i], 1)))
        if ext_i > lim_i:
            errors.append(
                f"Day +{i} has {ext_i} extreme non-IPO returns (|ret|>35%, limit={lim_i}); check corporate actions."
            )

    vol_new = out_panel["volume"][old_t:].astype(np.float64) if "volume" in out_panel else np.full_like(close_new, np.nan)
    amt_new = out_panel["amount"][old_t:].astype(np.float64) if "amount" in out_panel else np.full_like(close_new, np.nan)
    pva_mask = tr_new & np.isfinite(close_new) & (close_new > 0.0) & np.isfinite(vol_new) & (vol_new > 0.0) & np.isfinite(amt_new) & (amt_new > 0.0)
    pva_ratio = float("nan")
    board_pva: dict[str, float] = {}
    if np.any(pva_mask):
        pva_vals = amt_new[pva_mask] / (vol_new[pva_mask] * close_new[pva_mask])
        pva_ratio = float(np.median(pva_vals))
        if pva_ratio < 0.75 or pva_ratio > 1.30:
            errors.append(
                f"Median amount/(volume*close)={pva_ratio:.4f} outside [0.75, 1.30] (lots-vs-shares or wan-vs-yuan unit mismatch?)."
            )
        # Also validate per listing board so a single-board 100x bug (e.g. STAR 688/689) cannot hide behind full-market median
        boards_arr: np.ndarray | None = None
        if "board" in out_panel and len(out_panel["board"]) == n_s:
            boards_arr = out_panel["board"].astype(str)
        elif "symbols" in out_panel and len(out_panel["symbols"]) == n_s:
            inferred: list[str] = []
            for s in out_panel["symbols"].astype(str):
                code = s.split(".", 1)[0]
                if code.startswith(("688", "689")):
                    inferred.append("star")
                elif code.startswith(("300", "301", "302")):
                    inferred.append("chinext")
                elif code.startswith(("4", "8", "92")):
                    inferred.append("bse")
                else:
                    inferred.append("main")
            boards_arr = np.array(inferred)
        if boards_arr is not None:
            for bname in ("main", "chinext", "star", "bse"):
                b_cols = boards_arr == bname
                b_mask = pva_mask[:, b_cols]
                if int(np.sum(b_mask)) >= 20:
                    b_vals = amt_new[:, b_cols][b_mask] / (vol_new[:, b_cols][b_mask] * close_new[:, b_cols][b_mask])
                    b_med = float(np.median(b_vals))
                    board_pva[bname] = round(b_med, 4)
                    if b_med < 0.75 or b_med > 1.30:
                        errors.append(
                            f"Board '{bname}' median amount/(volume*close)={b_med:.4f} outside [0.75, 1.30] (board-specific unit mismatch?)."
                        )

    amt_scale_ratio = float("nan")
    if old_t > 0 and "amount" in out_panel and np.any(pva_mask):
        prev_tr = out_panel["traded"][old_t - 1].astype(bool)
        prev_amt = out_panel["amount"][old_t - 1].astype(np.float64)
        prev_fin = prev_amt[prev_tr & np.isfinite(prev_amt) & (prev_amt > 0.0)]
        new_fin = amt_new[pva_mask]
        if prev_fin.size >= 100 and new_fin.size >= 100:
            prev_med = float(np.median(prev_fin))
            new_med = float(np.median(new_fin))
            if prev_med > 0.0:
                amt_scale_ratio = new_med / prev_med
                if amt_scale_ratio < 0.05 or amt_scale_ratio > 20.0:
                    errors.append(
                        f"Median traded amount jumped by {amt_scale_ratio:.4f}x vs prior session ({new_med:.2e} vs {prev_med:.2e}); possible unit shift."
                    )

    circ_cov = float("nan")
    if "val_circ_mv" in out_panel and k > 0:
        mv_last = out_panel["val_circ_mv"][-1].astype(np.float64)
        tr_last = tr_new[-1]
        denom = max(int(np.sum(tr_last)), 1)
        circ_cov = float(np.sum(tr_last & np.isfinite(mv_last) & (mv_last > 0.0)) / denom)
        if n_s >= 100 and circ_cov < 0.70:
            errors.append(f"Latest day circ_mv coverage is only {circ_cov:.1%} (< 70%).")

    if "margin_balance" in out_panel and "margin_buy" in out_panel and k > 0:
        mb_new = out_panel["margin_balance"][old_t:].astype(np.float64)
        my_new = out_panel["margin_buy"][old_t:].astype(np.float64)
        for i in range(k):
            if np.isfinite(mb_new[i]) and np.isfinite(my_new[i]):
                if mb_new[i] <= 0.0 or my_new[i] <= 0.0 or my_new[i] >= mb_new[i] * 0.50:
                    errors.append(
                        f"Day +{i} abnormal margin ratio: margin_buy={my_new[i]:.2f} vs margin_balance={mb_new[i]:.2f} (unit bug?)."
                    )
        if old_t > 0:
            prev_mb_fin = out_panel["margin_balance"][:old_t].astype(np.float64)
            prev_mb_fin = prev_mb_fin[np.isfinite(prev_mb_fin) & (prev_mb_fin > 0.0)]
            if prev_mb_fin.size > 0:
                ref_mb = float(prev_mb_fin[-1])
                for i in range(k):
                    if np.isfinite(mb_new[i]):
                        mb_r = mb_new[i] / ref_mb
                        if mb_r < 0.50 or mb_r > 2.00:
                            errors.append(
                                f"Day +{i} margin_balance jumped {mb_r:.3f}x vs prior ({mb_new[i]:.2f} vs {ref_mb:.2f})."
                            )

    if "margin_balance" in out_panel and not np.isfinite(float(out_panel["margin_balance"][-1])):
        warnings.append("Latest margin_balance is NaN (will auto-fallback to lag1 or patch on morning run).")

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "metrics": {
            "new_days": k,
            "min_traded_per_day": min_traded,
            "median_turnover_rate": round(med_turn, 6) if np.isfinite(med_turn) else None,
            "median_amt_over_vc": round(pva_ratio, 4) if np.isfinite(pva_ratio) else None,
            "board_median_amt_over_vc": board_pva,
            "median_amt_scale_ratio": round(amt_scale_ratio, 4) if np.isfinite(amt_scale_ratio) else None,
            "max_extreme_ret_per_day": max(ext_ret_counts) if ext_ret_counts else 0,
            "latest_circ_mv_coverage": round(circ_cov, 4) if np.isfinite(circ_cov) else None,
        },
    }


def _send_data_quality_alert(title: str, message: str) -> None:
    """Best-effort red Feishu alert when the pre-write data quality gate blocks a save."""
    webhook = os.environ.get("FEISHU_WEBHOOK_URL", "").strip()
    if not webhook:
        return
    try:
        import importlib.util

        fs_path = Path(__file__).resolve().with_name("feishu_notifier.py")
        if not fs_path.exists():
            return
        spec = importlib.util.spec_from_file_location("feishu_notifier", fs_path)
        if spec is None or spec.loader is None:
            return
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        card = mod.build_alert_card(title, message, color="red")
        mod.send_feishu_payload(webhook, card, secret=os.environ.get("FEISHU_WEBHOOK_SECRET", ""))
        print("[ALERT] Sent red Data Quality Gate alert to Feishu.", flush=True)
    except Exception as exc:
        print(f"[WARN] Failed to deliver Feishu data quality alert: {exc}", flush=True)


def append_panel_rows(
    panel_dict: dict[str, np.ndarray],
    hetero_dict: dict[str, np.ndarray],
    extra_dict: dict[str, np.ndarray],
    new_dates: list[pd.Timestamp],
    new_ohlcv: dict[str, np.ndarray],
    *,
    new_valuation: dict[str, np.ndarray] | None = None,
    new_margin: dict[str, np.ndarray] | None = None,
    new_benchmarks: dict[str, np.ndarray] | None = None,
    hetero_updates: dict[str, np.ndarray] | None = None,
    extra_updates: dict[str, np.ndarray] | None = None,
    prev_close_first_day: np.ndarray | None = None,
    overlap_close_map: dict[int, float] | None = None,
    live_is_st: dict[int, bool] | None = None,
    corporate_action_log: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Pure, deterministic array merger that appends `k` new trading days with exact schema parity."""
    k = len(new_dates)
    if k == 0:
        return dict(panel_dict), dict(hetero_dict), dict(extra_dict)

    adj_panel, clean_ohlcv, ca_events = reconcile_corporate_actions(
        panel_dict,
        new_ohlcv,
        prev_close_first_day=prev_close_first_day,
        overlap_close_map=overlap_close_map,
    )
    if corporate_action_log is not None:
        corporate_action_log.extend(ca_events)

    old_dates_ns = adj_panel["dates_ns"].astype(np.int64)
    old_t = int(old_dates_ns.shape[0])
    n_s = int(adj_panel["symbols"].shape[0])
    new_ns = np.array(
        [int(pd.Timestamp(d).tz_convert("UTC").normalize().as_unit("ns").value) for d in new_dates],
        dtype=np.int64,
    )
    all_dates_ns = np.concatenate([old_dates_ns, new_ns])
    all_dates = pd.DatetimeIndex(pd.to_datetime(all_dates_ns, unit="ns", utc=True))

    out_panel: dict[str, np.ndarray] = {}
    for key, arr in adj_panel.items():
        if key == "dates_ns":
            out_panel[key] = all_dates_ns
        elif arr.ndim == 1 and arr.shape[0] == n_s:
            out_panel[key] = arr.copy()
        elif arr.ndim == 1 and arr.shape[0] == old_t:
            pad = np.full(k, np.nan, dtype=arr.dtype)
            if new_margin and key in new_margin:
                pad = new_margin[key].astype(arr.dtype)
            elif new_benchmarks and key in new_benchmarks:
                pad = new_benchmarks[key].astype(arr.dtype)
            out_panel[key] = np.concatenate([arr, pad])
        elif arr.ndim == 2 and arr.shape == (old_t, n_s):
            if key in clean_ohlcv:
                pad = clean_ohlcv[key].astype(arr.dtype)
            elif new_valuation and key in new_valuation:
                pad = new_valuation[key].astype(arr.dtype)
            elif arr.dtype == np.bool_:
                pad = np.zeros((k, n_s), dtype=np.bool_)
            else:
                pad = np.full((k, n_s), np.nan, dtype=arr.dtype)
            out_panel[key] = np.vstack([arr, pad])
        else:
            out_panel[key] = arr.copy()

    if live_is_st and "is_st" in out_panel:
        for j, flag in live_is_st.items():
            if 0 <= j < n_s:
                out_panel["is_st"][j] = bool(flag)

    # Recompute derived causal fields across the newly appended tail (using prior 25-day context)
    ctx_lo = max(0, old_t - 25)
    close_tail = out_panel["close"][ctx_lo:].astype(np.float64)
    open_tail = out_panel["open"][ctx_lo:].astype(np.float64)
    high_tail = out_panel["high"][ctx_lo:].astype(np.float64)
    low_tail = out_panel["low"][ctx_lo:].astype(np.float64)
    vol_tail = out_panel["volume"][ctx_lo:].astype(np.float64)
    traded_tail = np.isfinite(close_tail) & (close_tail > 0.0) & np.isfinite(vol_tail) & (vol_tail > 0.0)
    out_panel["traded"][old_t:] = traded_tail[old_t - ctx_lo :]

    prev_c = np.vstack([np.full((1, n_s), np.nan), close_tail[:-1]])
    ret_tail = np.where(traded_tail & np.isfinite(prev_c) & (prev_c > 0.0), close_tail / prev_c - 1.0, np.nan)
    out_panel["returns"][old_t:] = ret_tail[old_t - ctx_lo :].astype(np.float32)

    # 20-day rolling volatility
    for t_rel in range(old_t - ctx_lo, close_tail.shape[0]):
        w_lo = max(0, t_rel - 19)
        win = ret_tail[w_lo : t_rel + 1]
        cnt = np.sum(np.isfinite(win), axis=0)
        mean_w = np.sum(np.where(np.isfinite(win), win, 0.0), axis=0) / np.maximum(cnt, 1)
        var_w = np.sum(np.where(np.isfinite(win), (win - mean_w) ** 2, 0.0), axis=0) / np.maximum(cnt - 1, 1)
        out_panel["volatility"][ctx_lo + t_rel] = np.where(cnt >= 10, np.sqrt(np.maximum(var_w, 0.0)), np.nan).astype(np.float32)

    # Increment days_since_ipo by calendar day delta from previous row
    last_ipo_days = out_panel["days_since_ipo"][old_t - 1].astype(np.float32)
    base_d = all_dates[old_t - 1]
    for i, d in enumerate(new_dates):
        delta_days = float((pd.Timestamp(d).tz_convert("UTC").normalize() - base_d).days)
        out_panel["days_since_ipo"][old_t + i] = np.where(np.isfinite(last_ipo_days), last_ipo_days + delta_days, np.nan)

    # Refresh outstanding_share from fresh val_circ_mv / close when available (handles stock splits/issuances),
    # otherwise forward-fill; then derive turnover_rate and scale missing valuation multiples.
    prev_out_sh = out_panel["outstanding_share"][old_t - 1]
    for i in range(k):
        row_idx = old_t + i
        c_now = out_panel["close"][row_idx].astype(np.float64)
        c_prv = out_panel["close"][row_idx - 1].astype(np.float64)
        cur_sh = out_panel["outstanding_share"][row_idx].astype(np.float64)
        if "val_circ_mv" in out_panel:
            cur_cmv = out_panel["val_circ_mv"][row_idx].astype(np.float64)
            imp_sh = np.where(
                np.isfinite(cur_cmv) & (cur_cmv > 0.0) & np.isfinite(c_now) & (c_now > 0.0),
                cur_cmv / np.where(c_now > 0.0, c_now, 1.0),
                np.nan,
            )
            cur_sh = np.where(np.isfinite(cur_sh) & (cur_sh > 0.0), cur_sh, imp_sh)
        out_panel["outstanding_share"][row_idx] = np.where(
            np.isfinite(cur_sh) & (cur_sh > 0.0), cur_sh, prev_out_sh
        ).astype(out_panel["outstanding_share"].dtype)
        prev_out_sh = out_panel["outstanding_share"][row_idx]
        # Fill turnover_rate if missing from volume / outstanding_share (decimal fraction)
        cur_tr = out_panel["turnover_rate"][row_idx]
        imp_tr = np.where(
            out_panel["traded"][row_idx] & np.isfinite(prev_out_sh) & (prev_out_sh > 0.0),
            out_panel["volume"][row_idx] / np.maximum(prev_out_sh, 1.0),
            np.nan,
        )
        out_panel["turnover_rate"][row_idx] = np.where(np.isfinite(cur_tr), cur_tr, imp_tr).astype(np.float32)

        # Fill missing valuation multiples proportionally by close ratio from prior day
        ratio = np.where(np.isfinite(c_now) & np.isfinite(c_prv) & (c_prv > 0.0), c_now / c_prv, 1.0)
        for vkey in ("val_total_mv", "val_circ_mv", "val_pe_ttm", "val_pb", "val_ps", "val_pcf", "val_peg"):
            if vkey in out_panel:
                cur_v = out_panel[vkey][row_idx]
                prv_v = out_panel[vkey][row_idx - 1].astype(np.float64)
                scaled = (prv_v * ratio).astype(np.float32)
                out_panel[vkey][row_idx] = np.where(np.isfinite(cur_v), cur_v, scaled)

    # Recompute exact causal price limits on the tail
    st_arr = np.broadcast_to(out_panel["is_st"].astype(bool)[None, :], close_tail.shape)
    lu, ld, luo, ldo = build_causal_limit_masks(
        open_tail,
        close_tail,
        out_panel["board"],
        st_arr,
        all_dates[ctx_lo:],
        traded=traded_tail,
    )
    sl_new = slice(old_t - ctx_lo, None)
    out_panel["limit_up"][old_t:] = lu[sl_new]
    out_panel["limit_down"][old_t:] = ld[sl_new]
    out_panel["limit_up_open"][old_t:] = luo[sl_new]
    out_panel["limit_down_open"][old_t:] = ldo[sl_new]
    out_panel["eligible"][old_t:] = out_panel["traded"][old_t:] & (out_panel["days_since_ipo"][old_t:] >= 60.0)

    # Extend hetero_pit_factors & hetero_pit_extra (forward-fill persistent PIT states + overlay fresh events)
    decay_zero_keys = {
        "lhb_inst_net_5d",
        "lhb_inst_net_20d",
        "lhb_inst_net_60d",
        "lhb_inst_cnt_diff_20d",
        "lhb_neg_hotmoney_20d",
        "pit_fresh_earn_drift",
        "yjyg_fresh_surprise",
        "gdhs_fresh_drop",
    }

    def _extend_hetero(src: dict[str, np.ndarray], updates: dict[str, np.ndarray] | None) -> dict[str, np.ndarray]:
        dst: dict[str, np.ndarray] = {}
        for key, arr in src.items():
            if key == "dates_ns":
                dst[key] = all_dates_ns
            elif arr.ndim == 2 and arr.shape == (old_t, n_s):
                if updates and key in updates:
                    pad = updates[key].astype(arr.dtype)
                elif key in decay_zero_keys:
                    # Decay transient event indicators smoothly if no new event
                    pad = np.repeat(arr[-1:] * np.float32(0.85), k, axis=0).astype(arr.dtype)
                else:
                    pad = np.repeat(arr[-1:], k, axis=0).astype(arr.dtype)
                dst[key] = np.vstack([arr, pad])
            else:
                dst[key] = arr.copy()
        return dst

    out_hetero = _extend_hetero(hetero_dict, hetero_updates)
    out_extra = _extend_hetero(extra_dict, extra_updates)
    return out_panel, out_hetero, out_extra


def _quarter_annualize_factor(q_str: str) -> float:
    """Return annualization multiplier for a YYYYMMDD quarter-end string."""
    s = str(q_str).strip()
    if s.endswith("0331"):
        return 4.0
    if s.endswith("0630"):
        return 2.0
    if s.endswith("0930"):
        return 4.0 / 3.0
    return 1.0


def apply_yjbb_pit_overlay(
    out_panel: dict[str, np.ndarray] | None,
    out_hetero: dict[str, np.ndarray],
    out_extra: dict[str, np.ndarray],
    yjbb: pd.DataFrame,
    q_str: str,
    code_to_sym: dict[str, str],
    sym_to_idx: dict[str, int],
    new_dates: list[pd.Timestamp],
    *,
    skip_valuation_positions: set[int] | None = None,
    strict_next_day: bool = True,
) -> int:
    """Overlay all PIT financial & valuation fields from `stock_yjbb_em` with exact historical unit parity.

    Historical `.npz` scale conventions (empirically verified against `hetero_pit_factors_2018_2026.npz`):
      - Percentage-point columns: `pit_np_yoy`, `pit_rev_yoy`, `pit_np_qoq`, `pit_rev_qoq`,
        `pit_roe_ann`, `pit_roe_chg_yoy`, `pit_gm`, `pit_gm_chg_yoy`, `pit_np_accel`, `pit_rev_accel`.
      - Decimal ratio columns: `pit_npm`, `pit_npm_chg_yoy`, `pit_cfo_to_bv`, `pit_accrual_qual`,
        `pit_cash_conv`, `pit_fresh_earn_drift`.
      - RMB / per-share columns: `pit_bvps`, `pit_ann_rev`, `pit_ann_np`.
    When `strict_next_day=True`, reports activate strictly on trading days `d > ann_dt`.
    """
    if yjbb is None or yjbb.empty or "股票代码" not in yjbb.columns or not new_dates:
        return 0
    ann_col = next((c for c in yjbb.columns if "最新公告日期" in c or "公告日期" in c), None)
    if not ann_col:
        return 0

    k = len(new_dates)
    ref_arr = out_hetero.get("pit_np_yoy")
    if ref_arr is None:
        return 0
    old_t = int(ref_arr.shape[0]) - k
    idx_1y = max(0, old_t - 242)
    idx_prev = max(0, old_t - 1)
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

    updated_syms = 0
    cutoff_lo = new_dates[0] - timedelta(days=45)

    for _, r in yjbb.iterrows():
        sym = _normalize_code_to_symbol(r["股票代码"], code_to_sym)
        if not sym or sym not in sym_to_idx:
            continue
        ann_dt = pd.to_datetime(r.get(ann_col), errors="coerce")
        if pd.isna(ann_dt):
            continue
        ann_dt = ann_dt.tz_localize("UTC").normalize() if ann_dt.tzinfo is None else ann_dt.tz_convert("UTC").normalize()
        if ann_dt < cutoff_lo or ann_dt > new_dates[-1]:
            continue

        j = sym_to_idx[sym]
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
        npm = float(np.clip(v_np_rmb / v_rev_rmb, -2.0, 2.0)) if (np.isfinite(v_np_rmb) and np.isfinite(v_rev_rmb) and abs(v_rev_rmb) > 1e3) else float("nan")
        cfo_to_bv = (v_ocfps * ann_factor) / v_bvps if (np.isfinite(v_ocfps) and np.isfinite(v_bvps) and v_bvps > 0.05) else float("nan")
        if np.isfinite(v_ocfps) and np.isfinite(v_eps) and np.isfinite(v_bvps) and v_bvps > 0.05:
            accrual_qual = ((v_ocfps - v_eps) * ann_factor) / v_bvps
        elif np.isfinite(cfo_to_bv) and np.isfinite(roe_ann):
            accrual_qual = cfo_to_bv - (roe_ann / 100.0)
        else:
            accrual_qual = float("nan")
        cash_conv = float(np.clip(v_ocfps / v_eps, -5.0, 5.0)) if (np.isfinite(v_ocfps) and np.isfinite(v_eps) and abs(v_eps) > 1e-4) else float("nan")

        prev_roe_1y = float(out_hetero["pit_roe_ann"][idx_1y, j]) if "pit_roe_ann" in out_hetero else float("nan")
        prev_gm_1y = float(out_hetero["pit_gm"][idx_1y, j]) if "pit_gm" in out_hetero else float("nan")
        prev_npm_1y = float(out_extra["pit_npm"][idx_1y, j]) if "pit_npm" in out_extra else float("nan")
        prev_ann_np_1y = float(out_extra["pit_ann_np"][idx_1y, j]) if "pit_ann_np" in out_extra else float("nan")
        prev_np_yoy = float(out_hetero["pit_np_yoy"][idx_prev, j]) if "pit_np_yoy" in out_hetero else float("nan")
        prev_rev_yoy = float(out_hetero["pit_rev_yoy"][idx_prev, j]) if "pit_rev_yoy" in out_hetero else float("nan")
        prev_streak = float(out_extra["pit_prof_streak"][idx_prev, j]) if "pit_prof_streak" in out_extra else 0.0

        brand_new_floor = (new_dates[0] - timedelta(days=1)) if strict_next_day else new_dates[0]
        is_brand_new = ann_dt >= brand_new_floor
        hit = False
        for i, d in enumerate(new_dates):
            if (ann_dt >= d) if strict_next_day else (ann_dt > d):
                continue
            hit = True
            t_idx = old_t + i
            if np.isfinite(v_np_yoy):
                out_hetero["pit_np_yoy"][t_idx, j] = np.float32(np.clip(v_np_yoy, -500.0, 1000.0))
                if "pit_np_accel" in out_hetero and is_brand_new and np.isfinite(prev_np_yoy) and abs(v_np_yoy - prev_np_yoy) > 1e-4:
                    out_hetero["pit_np_accel"][t_idx, j] = np.float32(np.clip(v_np_yoy - prev_np_yoy, -500.0, 500.0))
                if "pit_fresh_earn_drift" in out_hetero:
                    age_d = max(0, int((d - ann_dt).days))
                    out_hetero["pit_fresh_earn_drift"][t_idx, j] = np.float32(
                        np.tanh(v_np_yoy / 100.0) * np.exp(-float(age_d) / 20.0)
                    )
            if np.isfinite(v_rev_yoy):
                out_hetero["pit_rev_yoy"][t_idx, j] = np.float32(np.clip(v_rev_yoy, -200.0, 500.0))
                if "pit_rev_accel" in out_extra and is_brand_new and np.isfinite(prev_rev_yoy) and abs(v_rev_yoy - prev_rev_yoy) > 1e-4:
                    out_extra["pit_rev_accel"][t_idx, j] = np.float32(np.clip(v_rev_yoy - prev_rev_yoy, -200.0, 200.0))
            if "pit_np_qoq" in out_hetero and np.isfinite(v_np_qoq):
                out_hetero["pit_np_qoq"][t_idx, j] = np.float32(np.clip(v_np_qoq, -500.0, 1000.0))
            if "pit_rev_qoq" in out_hetero and np.isfinite(v_rev_qoq):
                out_hetero["pit_rev_qoq"][t_idx, j] = np.float32(np.clip(v_rev_qoq, -200.0, 500.0))
            if "pit_roe_ann" in out_hetero and np.isfinite(roe_ann):
                out_hetero["pit_roe_ann"][t_idx, j] = np.float32(np.clip(roe_ann, -200.0, 200.0))
                if "pit_roe_chg_yoy" in out_hetero and np.isfinite(prev_roe_1y):
                    out_hetero["pit_roe_chg_yoy"][t_idx, j] = np.float32(np.clip(roe_ann - prev_roe_1y, -100.0, 100.0))
            if "pit_gm" in out_hetero and np.isfinite(v_gm):
                out_hetero["pit_gm"][t_idx, j] = np.float32(np.clip(v_gm, -100.0, 100.0))
                if "pit_gm_chg_yoy" in out_hetero and np.isfinite(prev_gm_1y):
                    out_hetero["pit_gm_chg_yoy"][t_idx, j] = np.float32(np.clip(v_gm - prev_gm_1y, -100.0, 100.0))
            if "pit_cfo_to_bv" in out_hetero and np.isfinite(cfo_to_bv):
                out_hetero["pit_cfo_to_bv"][t_idx, j] = np.float32(np.clip(cfo_to_bv, -5.0, 5.0))
            if "pit_accrual_qual" in out_hetero and np.isfinite(accrual_qual):
                out_hetero["pit_accrual_qual"][t_idx, j] = np.float32(np.clip(accrual_qual, -5.0, 5.0))
            if "pit_bvps" in out_extra and np.isfinite(v_bvps):
                out_extra["pit_bvps"][t_idx, j] = np.float32(v_bvps)
            if "pit_ann_rev" in out_extra and np.isfinite(ann_rev):
                out_extra["pit_ann_rev"][t_idx, j] = np.float32(ann_rev)
            if "pit_ann_np" in out_extra and np.isfinite(ann_np):
                out_extra["pit_ann_np"][t_idx, j] = np.float32(ann_np)
            if "pit_npm" in out_extra and np.isfinite(npm):
                out_extra["pit_npm"][t_idx, j] = np.float32(npm)
                if "pit_npm_chg_yoy" in out_extra and np.isfinite(prev_npm_1y):
                    out_extra["pit_npm_chg_yoy"][t_idx, j] = np.float32(np.clip(npm - prev_npm_1y, -2.0, 2.0))
            if "pit_cash_conv" in out_extra and np.isfinite(cash_conv):
                out_extra["pit_cash_conv"][t_idx, j] = np.float32(cash_conv)
            if "pit_prof_streak" in out_extra and is_brand_new and np.isfinite(v_np_yoy):
                base_st = prev_streak if np.isfinite(prev_streak) else 0.0
                out_extra["pit_prof_streak"][t_idx, j] = np.float32(min(4.0, base_st + 1.0) if v_np_yoy > 0.0 else 0.0)
            if "pit_distress_flag" in out_extra:
                neg_eq = bool(np.isfinite(v_bvps) and v_bvps <= 0.0)
                consec_loss = bool(np.isfinite(ann_np) and ann_np < 0.0 and np.isfinite(prev_ann_np_1y) and prev_ann_np_1y < 0.0)
                out_extra["pit_distress_flag"][t_idx, j] = np.float32(1.0 if (neg_eq or consec_loss) else 0.0)

            # Recalibrate valuation multiples on `out_panel` directly when fresh report lands (unless skipped)
            if out_panel is not None and (skip_valuation_positions is None or i not in skip_valuation_positions):
                c_px = float(out_panel["close"][t_idx, j]) if "close" in out_panel else float("nan")
                raw_px_est = float("nan")
                if "amount" in out_panel and "volume" in out_panel:
                    a_v = float(out_panel["amount"][t_idx, j])
                    v_v = float(out_panel["volume"][t_idx, j])
                    if np.isfinite(a_v) and a_v > 0.0 and np.isfinite(v_v) and v_v > 0.0:
                        cand_px = a_v / v_v
                        if 0.05 <= cand_px <= 20_000.0:
                            raw_px_est = cand_px
                if not np.isfinite(raw_px_est) and "val_circ_mv" in out_panel and "outstanding_share" in out_panel:
                    cmv_v = float(out_panel["val_circ_mv"][t_idx, j])
                    osh_v = float(out_panel["outstanding_share"][t_idx, j])
                    if np.isfinite(cmv_v) and cmv_v > 0.0 and np.isfinite(osh_v) and osh_v > 0.0:
                        cand_px = cmv_v / osh_v
                        if 0.05 <= cand_px <= 20_000.0:
                            raw_px_est = cand_px
                pcf_px = raw_px_est if np.isfinite(raw_px_est) else c_px
                tot_mv = float(out_panel["val_total_mv"][t_idx, j]) if "val_total_mv" in out_panel else float("nan")
                pe_v = float(out_panel["val_pe_ttm"][t_idx, j]) if "val_pe_ttm" in out_panel else float("nan")
                if "val_ps" in out_panel and np.isfinite(tot_mv) and tot_mv > 0.0 and np.isfinite(ann_rev) and ann_rev > 1e4:
                    out_panel["val_ps"][t_idx, j] = np.float32(tot_mv / ann_rev)
                if "val_pcf" in out_panel and np.isfinite(pcf_px) and pcf_px > 0.0 and np.isfinite(v_ocfps) and abs(v_ocfps * ann_factor) > 1e-4:
                    out_panel["val_pcf"][t_idx, j] = np.float32(pcf_px / (v_ocfps * ann_factor))
                if "val_peg" in out_panel and np.isfinite(pe_v) and pe_v > 0.0 and np.isfinite(v_np_yoy) and abs(v_np_yoy) > 1.0:
                    out_panel["val_peg"][t_idx, j] = np.float32(np.clip(pe_v / v_np_yoy, -100.0, 100.0))
        if hit:
            updated_syms += 1
    return updated_syms


def _fetch_eastmoney_lhb_institutional(
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    *,
    page_size: int = 500,
    timeout: float = 15.0,
) -> pd.DataFrame:
    """Fetch compact EastMoney institutional Dragon-Tiger List (`RPT_ORGANIZATION_TRADE_DETAILS`) with retries."""
    s_iso = pd.Timestamp(start_date).strftime("%Y-%m-%d")
    e_iso = pd.Timestamp(end_date).strftime("%Y-%m-%d")
    flt = f"(TRADE_DATE>='{s_iso}')(TRADE_DATE<='{e_iso}')"
    headers = {"User-Agent": "Mozilla/5.0"}
    cols = "SECURITY_CODE,TRADE_DATE,BUY_TIMES,SELL_TIMES,RATIO"

    try:
        rows: list[dict[str, Any]] = []
        page = 1
        total_pages = 1
        while page <= total_pages:
            params = {
                "sortColumns": "TRADE_DATE,SECURITY_CODE",
                "sortTypes": "-1,1",
                "pageSize": str(int(page_size)),
                "pageNumber": str(int(page)),
                "reportName": "RPT_ORGANIZATION_TRADE_DETAILS",
                "columns": cols,
                "source": "WEB",
                "client": "WEB",
                "filter": flt,
            }

            def _req(p: dict[str, str] = params) -> dict[str, Any]:
                resp = requests.get(EASTMONEY_VALUATION_URL, params=p, headers=headers, timeout=timeout)
                resp.raise_for_status()
                payload = resp.json()
                return payload if isinstance(payload, dict) else {}

            payload = _call_with_retry(_req, retries=4, delay=1.5)
            res = payload.get("result") or {}
            total_pages = max(1, int(res.get("pages") or 1))
            data = res.get("data") or []
            if not data:
                break
            rows.extend(data)
            page += 1
        if rows:
            return pd.DataFrame(rows)
    except Exception as exc:
        print(f"[WARN] Direct compact LHB fetch failed ({exc}); falling back to ak.stock_lhb_jgmmtj_em...", flush=True)

    s_str = pd.Timestamp(start_date).strftime("%Y%m%d")
    e_str = pd.Timestamp(end_date).strftime("%Y%m%d")
    return _call_with_retry(lambda: ak.stock_lhb_jgmmtj_em(start_date=s_str, end_date=e_str), retries=3)


def apply_lhb_institutional_window(
    out_hetero: dict[str, np.ndarray],
    all_dates: pd.DatetimeIndex,
    lhb_df: pd.DataFrame,
    code_to_sym: dict[str, str],
    sym_to_idx: dict[str, int],
    target_positions: list[int],
) -> int:
    """Compute exact historical-parity institutional LHB rolling windows over `target_positions`.

    Empirically verified to 4 decimal places (10/10 exact match against `hetero_pit_factors_2018_2026.npz`):
      - `lhb_inst_net_5d / 20d / 60d`: trailing 5 / 20 / 60 trading-day sum of `RATIO`
        (institutional net buy % of total traded amount), clipped to [-50, 50] / [-100, 100] / [-150, 150].
      - `lhb_inst_cnt_diff_20d`: trailing 20 trading-day sum of (`BUY_TIMES - SELL_TIMES`).
      - `lhb_neg_hotmoney_20d`: kept identically 0.0 (verified 0 non-zero cells across 2017-2026 baseline).
    """
    if not target_positions or lhb_df is None or lhb_df.empty:
        return 0

    code_col = "SECURITY_CODE" if "SECURITY_CODE" in lhb_df.columns else ("代码" if "代码" in lhb_df.columns else None)
    dt_col = "TRADE_DATE" if "TRADE_DATE" in lhb_df.columns else ("上榜日期" if "上榜日期" in lhb_df.columns else None)
    ratio_col = (
        "RATIO"
        if "RATIO" in lhb_df.columns
        else next((c for c in lhb_df.columns if "占总成交额比" in c or "占总成交比" in c), None)
    )
    buy_col = "BUY_TIMES" if "BUY_TIMES" in lhb_df.columns else ("买方机构数" if "买方机构数" in lhb_df.columns else None)
    sell_col = "SELL_TIMES" if "SELL_TIMES" in lhb_df.columns else ("卖方机构数" if "卖方机构数" in lhb_df.columns else None)
    if not code_col or not dt_col or not ratio_col:
        return 0

    df = lhb_df.copy()
    dt_s = pd.to_datetime(df[dt_col], errors="coerce")
    dt_s = dt_s.dt.tz_localize("UTC") if dt_s.dt.tz is None else dt_s.dt.tz_convert("UTC")
    df["_dt"] = dt_s.dt.normalize()
    df["_ratio"] = pd.to_numeric(df[ratio_col], errors="coerce").fillna(0.0)
    if buy_col and sell_col:
        df["_cnt_diff"] = (
            pd.to_numeric(df[buy_col], errors="coerce").fillna(0.0)
            - pd.to_numeric(df[sell_col], errors="coerce").fillna(0.0)
        )
    else:
        df["_cnt_diff"] = 0.0
    df = df.dropna(subset=["_dt"])

    # Map valid rows into (date_norm, sym_idx) daily sums for fast exact trading-day windowing
    daily_ratio: dict[pd.Timestamp, dict[int, float]] = {}
    daily_cnt: dict[pd.Timestamp, dict[int, float]] = {}
    for code, dt_v, r_v, c_v in zip(df[code_col], df["_dt"], df["_ratio"], df["_cnt_diff"], strict=False):
        sym = _normalize_code_to_symbol(str(code), code_to_sym)
        if sym is None or sym not in sym_to_idx:
            continue
        j = sym_to_idx[sym]
        if r_v != 0.0:
            bucket_r = daily_ratio.setdefault(dt_v, {})
            bucket_r[j] = bucket_r.get(j, 0.0) + float(r_v)
        if c_v != 0.0:
            bucket_c = daily_cnt.setdefault(dt_v, {})
            bucket_c[j] = bucket_c.get(j, 0.0) + float(c_v)

    dates_norm = pd.DatetimeIndex(all_dates)
    dates_norm = dates_norm.tz_localize("UTC") if dates_norm.tz is None else dates_norm.tz_convert("UTC")
    dates_norm = dates_norm.normalize()

    changed_cells = 0
    window_specs = (
        ("lhb_inst_net_5d", 5, 50.0, daily_ratio),
        ("lhb_inst_net_20d", 20, 100.0, daily_ratio),
        ("lhb_inst_net_60d", 60, 150.0, daily_ratio),
        ("lhb_inst_cnt_diff_20d", 20, 50.0, daily_cnt),
    )

    for t_idx in target_positions:
        if "lhb_neg_hotmoney_20d" in out_hetero:
            prev_hm = out_hetero["lhb_neg_hotmoney_20d"][t_idx]
            if np.any(np.abs(prev_hm) > 1e-8):
                out_hetero["lhb_neg_hotmoney_20d"][t_idx, :] = np.float32(0.0)
                changed_cells += int(np.sum(np.abs(prev_hm) > 1e-8))

        for key, win_d, clip_lim, src_map in window_specs:
            if key not in out_hetero:
                continue
            lo = max(0, t_idx - win_d + 1)
            acc: dict[int, float] = {}
            for d_win in dates_norm[lo : t_idx + 1]:
                b = src_map.get(d_win)
                if not b:
                    continue
                for j, val in b.items():
                    acc[j] = acc.get(j, 0.0) + val

            new_row = np.zeros(out_hetero[key].shape[1], dtype=np.float32)
            for j, tot in acc.items():
                new_row[j] = np.float32(np.clip(tot, -clip_lim, clip_lim))
            old_row = out_hetero[key][t_idx]
            diff_m = (~np.isfinite(old_row)) | (np.abs(old_row - new_row) > 1e-5)
            n_diff = int(np.sum(diff_m))
            if n_diff > 0:
                out_hetero[key][t_idx, :] = new_row
                changed_cells += n_diff

    return changed_cells


def apply_gdhs_overlay(
    out_hetero: dict[str, np.ndarray],
    out_extra: dict[str, np.ndarray],
    all_dates: pd.DatetimeIndex,
    gdhs: pd.DataFrame,
    code_to_sym: dict[str, str],
    sym_to_idx: dict[str, int],
    target_positions: list[int],
) -> int:
    """Overlay latest shareholder counts (GDHS) including exact verified `gdhs_stealth_accum` formula.

    Empirically verified to 6 significant figures against `hetero_pit_factors_2018_2026.npz`:
      - `gdhs_neg_chg_pct = clip(-HOLDER_NUM_RATIO, -50, 50)`
      - `gdhs_stealth_accum = clip(gdhs_neg_chg_pct - 0.4 * clip(INTERVAL_CHRATE, -120, 120), -100, 100)`
      - `gdhs_neg_chg_2p = clip(gdhs_neg_chg_pct + prev_neg, -100, 100)` (idempotent via day before `ann_dt`)
      - `gdhs_fresh_drop = gdhs_neg_chg_pct * exp(-age_days / 15.0)`
    """
    if not target_positions or gdhs is None or gdhs.empty:
        return 0

    code_col = "代码" if "代码" in gdhs.columns else ("SECURITY_CODE" if "SECURITY_CODE" in gdhs.columns else None)
    chg_col = (
        "HOLDER_NUM_RATIO"
        if "HOLDER_NUM_RATIO" in gdhs.columns
        else next((c for c in gdhs.columns if "增减比例" in c or "较上期变化" in c), None)
    )
    ann_col = (
        "HOLD_NOTICE_DATE"
        if "HOLD_NOTICE_DATE" in gdhs.columns
        else next((c for c in gdhs.columns if "公告日期" in c), None)
    )
    ichg_col = (
        "INTERVAL_CHRATE"
        if "INTERVAL_CHRATE" in gdhs.columns
        else next((c for c in gdhs.columns if "区间涨跌幅" in c), None)
    )
    if not code_col or not chg_col:
        return 0

    dates_norm = pd.DatetimeIndex(all_dates)
    dates_norm = dates_norm.tz_localize("UTC") if dates_norm.tz is None else dates_norm.tz_convert("UTC")
    dates_norm = dates_norm.normalize()
    t_lo = min(target_positions)
    t_hi = max(target_positions)
    d_lo = dates_norm[t_lo]
    d_hi = dates_norm[t_hi]

    changed_cells = 0
    for _, r in gdhs.iterrows():
        sym = _normalize_code_to_symbol(str(r[code_col]), code_to_sym)
        if not sym or sym not in sym_to_idx:
            continue
        chg = pd.to_numeric(r.get(chg_col), errors="coerce")
        if pd.isna(chg) or not np.isfinite(float(chg)):
            continue
        ann_dt = pd.to_datetime(r.get(ann_col), errors="coerce") if ann_col else pd.NaT
        if pd.isna(ann_dt):
            continue
        ann_dt = ann_dt.tz_localize("UTC").normalize() if ann_dt.tzinfo is None else ann_dt.tz_convert("UTC").normalize()
        if ann_dt > d_hi:
            continue

        j = sym_to_idx[sym]
        neg_chg = float(np.clip(-float(chg), -50.0, 50.0))
        ichg_raw = pd.to_numeric(r.get(ichg_col), errors="coerce") if ichg_col else np.nan
        ichg_c = float(np.clip(float(ichg_raw), -120.0, 120.0)) if (pd.notna(ichg_raw) and np.isfinite(float(ichg_raw))) else 0.0
        stealth_v = float(np.clip(neg_chg - 0.4 * ichg_c, -100.0, 100.0))

        # Locate the earliest target index on/after `ann_dt` so `prev_neg` is always read from strictly before `ann_dt`
        hit_positions = [t_idx for t_idx in target_positions if ann_dt <= dates_norm[t_idx]]
        if not hit_positions:
            continue
        first_t = hit_positions[0]
        is_fresh_in_window = bool(ann_dt >= d_lo)
        prev_neg = (
            float(out_hetero["gdhs_neg_chg_pct"][max(0, first_t - 1), j])
            if "gdhs_neg_chg_pct" in out_hetero
            else float("nan")
        )
        can_update_2p = is_fresh_in_window and np.isfinite(prev_neg) and (abs(neg_chg - prev_neg) > 1e-4)

        for t_idx in hit_positions:
            d = dates_norm[t_idx]
            if "gdhs_neg_chg_pct" in out_hetero:
                new_v = np.float32(neg_chg)
                cur_v = float(out_hetero["gdhs_neg_chg_pct"][t_idx, j])
                if (not np.isfinite(cur_v)) or abs(cur_v - float(new_v)) > 1e-5:
                    out_hetero["gdhs_neg_chg_pct"][t_idx, j] = new_v
                    changed_cells += 1
            if "gdhs_stealth_accum" in out_hetero:
                new_s = np.float32(stealth_v)
                cur_s = float(out_hetero["gdhs_stealth_accum"][t_idx, j])
                if (not np.isfinite(cur_s)) or abs(cur_s - float(new_s)) > 1e-5:
                    out_hetero["gdhs_stealth_accum"][t_idx, j] = new_s
                    changed_cells += 1
            if "gdhs_neg_chg_2p" in out_hetero and can_update_2p:
                new_2p = np.float32(np.clip(neg_chg + prev_neg, -100.0, 100.0))
                cur_2p = float(out_hetero["gdhs_neg_chg_2p"][t_idx, j])
                if (not np.isfinite(cur_2p)) or abs(cur_2p - float(new_2p)) > 1e-5:
                    out_hetero["gdhs_neg_chg_2p"][t_idx, j] = new_2p
                    changed_cells += 1
            if "gdhs_chip_accel" in out_extra and can_update_2p:
                new_ac = np.float32(neg_chg - prev_neg)
                cur_ac = float(out_extra["gdhs_chip_accel"][t_idx, j])
                if (not np.isfinite(cur_ac)) or abs(cur_ac - float(new_ac)) > 1e-5:
                    out_extra["gdhs_chip_accel"][t_idx, j] = new_ac
                    changed_cells += 1
            if "gdhs_fresh_drop" in out_hetero:
                age_d = max(0, int((d - ann_dt).days))
                new_fd = np.float32(neg_chg * np.exp(-float(age_d) / 15.0))
                cur_fd = float(out_hetero["gdhs_fresh_drop"][t_idx, j])
                if (not np.isfinite(cur_fd)) or abs(cur_fd - float(new_fd)) > 1e-5:
                    out_hetero["gdhs_fresh_drop"][t_idx, j] = new_fd
                    changed_cells += 1

    return changed_cells


def heal_recent_lhb_and_gdhs_tail(
    out_hetero: dict[str, np.ndarray],
    out_extra: dict[str, np.ndarray],
    all_dates: pd.DatetimeIndex,
    code_to_sym: dict[str, str],
    sym_to_idx: dict[str, int],
    *,
    lookback_days: int = 30,
) -> dict[str, int]:
    """Refresh & self-heal the trailing `lookback_days` sessions of LHB (5/20/60d + cnt) and GDHS (incl. stealth)."""
    n_t = len(all_dates)
    if n_t == 0 or lookback_days <= 0:
        return {"lhb_cells": 0, "gdhs_cells": 0}
    lo = max(0, n_t - int(lookback_days))
    target_positions = list(range(lo, n_t))
    lhb_start = all_dates[max(0, lo - 60)]
    lhb_end = all_dates[-1]

    lhb_cells = 0
    try:
        lhb_df = _fetch_eastmoney_lhb_institutional(lhb_start, lhb_end)
        if lhb_df is not None and not lhb_df.empty:
            lhb_cells = apply_lhb_institutional_window(
                out_hetero, all_dates, lhb_df, code_to_sym, sym_to_idx, target_positions
            )
            print(
                f"  [LHB] Reconciled exact RATIO 5d/20d/60d + cnt_diff_20d over last {len(target_positions)}d "
                f"({len(lhb_df)} records, updated_cells={lhb_cells}).",
                flush=True,
            )
    except Exception as exc:
        print(f"[WARN] LHB overlay/self-heal skipped: {exc}", flush=True)

    gdhs_cells = 0
    try:
        gdhs_df = _call_with_retry(lambda: ak.stock_zh_a_gdhs(symbol="最新"), retries=3)
        if gdhs_df is not None and not gdhs_df.empty:
            gdhs_cells = apply_gdhs_overlay(
                out_hetero, out_extra, all_dates, gdhs_df, code_to_sym, sym_to_idx, target_positions
            )
            print(
                f"  [GDHS] Reconciled latest shareholder counts + gdhs_stealth_accum over last {len(target_positions)}d "
                f"({len(gdhs_df)} rows, updated_cells={gdhs_cells}).",
                flush=True,
            )
    except Exception as exc:
        print(f"[WARN] GDHS overlay/self-heal skipped: {exc}", flush=True)

    return {"lhb_cells": lhb_cells, "gdhs_cells": gdhs_cells}


def _overlay_latest_hetero_events(
    out_panel: dict[str, np.ndarray] | None,
    out_hetero: dict[str, np.ndarray],
    out_extra: dict[str, np.ndarray],
    code_to_sym: dict[str, str],
    sym_to_idx: dict[str, int],
    new_dates: list[pd.Timestamp],
    *,
    all_dates: pd.DatetimeIndex | None = None,
    skip_valuation_positions: set[int] | None = None,
    tail_lookback_days: int = 30,
) -> None:
    """Best-effort overlay of freshly announced LHB / GDHS / YJYG / YJBB with exact historical unit parity."""
    if not new_dates:
        return
    k = len(new_dates)
    old_t = out_hetero["pit_np_yoy"].shape[0] - k
    idx_prev = max(0, old_t - 1)
    eff_dates = (
        all_dates
        if all_dates is not None
        else pd.DatetimeIndex(pd.to_datetime(out_hetero["dates_ns"], unit="ns", utc=True))
    )

    # 1 & 2. Institutional Dragon-Tiger List (exact RATIO 5d/20d/60d + cnt_diff_20d) & GDHS (incl. gdhs_stealth_accum)
    heal_recent_lhb_and_gdhs_tail(
        out_hetero,
        out_extra,
        eff_dates,
        code_to_sym,
        sym_to_idx,
        lookback_days=max(k, int(tail_lookback_days)),
    )

    # 3. Earnings Forecasts (YJYG — percentage points, matching `yjyg_chg_pct` historical scale)
    for q_str in _recent_quarter_ends(new_dates[-1].to_pydatetime(), n=2):
        try:
            yjyg = _call_with_retry(lambda q=q_str: ak.stock_yjyg_em(date=q), retries=3)
            if yjyg is None or yjyg.empty or "股票代码" not in yjyg.columns:
                continue
            ann_col = next((c for c in yjyg.columns if "公告日期" in c), None)
            pct_col = next((c for c in yjyg.columns if "业绩变动幅度" in c), None)
            typ_col = next((c for c in yjyg.columns if "预告类型" in c), None)
            ind_col = next((c for c in yjyg.columns if "预测指标" in c), None)
            if not ann_col:
                continue
            yjyg_use = yjyg
            if ind_col:
                # Prioritize attributable net profit forecasts so revenue rows never overwrite profit forecasts
                np_mask = yjyg[ind_col].astype(str).str.contains("归属于上市公司股东的净利润", na=False)
                if np_mask.any():
                    yjyg_use = yjyg.loc[np_mask]
            for _, r in yjyg_use.iterrows():
                sym = _normalize_code_to_symbol(r["股票代码"], code_to_sym)
                if not sym or sym not in sym_to_idx:
                    continue
                ann_dt = pd.to_datetime(r.get(ann_col), errors="coerce")
                if pd.isna(ann_dt):
                    continue
                ann_dt = ann_dt.tz_localize("UTC").normalize() if ann_dt.tzinfo is None else ann_dt.tz_convert("UTC").normalize()
                if ann_dt < new_dates[0] - timedelta(days=45):
                    continue
                pct = pd.to_numeric(r.get(pct_col), errors="coerce") if pct_col else np.nan
                typ = str(r.get(typ_col, "")) if typ_col else ""
                is_neg = any(tag in typ for tag in ("首亏", "续亏", "预减", "略减")) or (pd.notna(pct) and float(pct) < -30.0)
                j = sym_to_idx[sym]
                prev_np_yoy = float(out_hetero["pit_np_yoy"][idx_prev, j]) if "pit_np_yoy" in out_hetero else float("nan")
                for i, d in enumerate(new_dates):
                    if ann_dt <= d:
                        t_idx = old_t + i
                        if pd.notna(pct):
                            pct_f = float(np.clip(float(pct), -500.0, 1000.0))
                            out_hetero["yjyg_chg_pct"][t_idx, j] = np.float32(pct_f)
                            if "yjyg_surp_vs_prev" in out_hetero and np.isfinite(prev_np_yoy):
                                out_hetero["yjyg_surp_vs_prev"][t_idx, j] = np.float32(
                                    np.clip(pct_f - prev_np_yoy, -500.0, 500.0)
                                )
                            if "yjyg_fresh_surprise" in out_hetero:
                                age_d = max(0, int((d - ann_dt).days))
                                out_hetero["yjyg_fresh_surprise"][t_idx, j] = np.float32(
                                    np.tanh(pct_f / 100.0) * np.exp(-float(age_d) / 15.0)
                                )
                        out_hetero["yjyg_neg_landmine"][t_idx, j] = np.float32(1.0 if is_neg else 0.0)
            print(f"  [YJYG] Overlaid earnings forecasts for {q_str} ({len(yjyg)} rows).", flush=True)
        except Exception as exc:
            print(f"[WARN] YJYG overlay skipped for {q_str}: {exc}", flush=True)

    # 4. Full PIT Quarterly Financial Reports (YJBB — older quarter first, then newest quarter)
    for q_str in reversed(_recent_quarter_ends(new_dates[-1].to_pydatetime(), n=2)):
        try:
            yjbb = _call_with_retry(lambda q=q_str: ak.stock_yjbb_em(date=q), retries=3)
            n_upd = apply_yjbb_pit_overlay(
                out_panel,
                out_hetero,
                out_extra,
                yjbb,
                q_str,
                code_to_sym,
                sym_to_idx,
                new_dates,
                skip_valuation_positions=skip_valuation_positions,
            )
            print(
                f"  [YJBB] Overlaid full PIT financials for {q_str} "
                f"(updated={n_upd} freshly announced stocks / {len(yjbb) if yjbb is not None else 0} rows).",
                flush=True,
            )
        except Exception as exc:
            print(f"[WARN] YJBB overlay skipped for {q_str}: {exc}", flush=True)


def update_all_data(
    *,
    panel_path: Path = DEFAULT_PANEL_PATH,
    hetero_path: Path = DEFAULT_HETERO_PATH,
    extra_path: Path = DEFAULT_HETERO_EXTRA_PATH,
    etf_dir: Path = DEFAULT_MACRO_ETF_DIR,
    target_end: pd.Timestamp | None = None,
    max_workers: int = 8,
    margin_wait_sec: int = 0,
    repair_valuation_lookback: int = 30,
    force_repair_valuation_days: int = 0,
    compressed: bool = True,
    status_out: Path | None = None,
) -> dict[str, Any]:
    """Run full gap-aware incremental update across panels, valuation, margin, benchmarks, and 7 macro ETFs."""
    t0 = time.perf_counter()
    target_dt = target_end if target_end is not None else _default_target_date_bjt()
    print(f"Starting gap-aware panel update (target completed session <= {target_dt.date()})...", flush=True)

    with np.load(panel_path, allow_pickle=False) as zp:
        panel_dict = {k: zp[k] for k in zp.files}
    with np.load(hetero_path, allow_pickle=False) as zh:
        hetero_dict = {k: zh[k] for k in zh.files}
    with np.load(extra_path, allow_pickle=False) as ze:
        extra_dict = {k: ze[k] for k in ze.files}

    dates = pd.DatetimeIndex(pd.to_datetime(panel_dict["dates_ns"], unit="ns", utc=True))
    last_date = dates[-1]
    symbols = [str(s) for s in panel_dict["symbols"]]
    sym_to_idx, code_to_sym = _build_symbol_lookup(panel_dict["symbols"])
    print(f"Loaded existing panel: {len(dates)} days x {len(symbols)} symbols (last date: {last_date.date()})", flush=True)

    # Always refresh the 7 macro ETFs up to target_dt
    etf_dates = update_macro_etf_parquets(etf_dir, target_dt)

    missing_dates, bench_dfs = _discover_missing_trading_dates(last_date, target_dt)
    print(f"Detected {len(missing_dates)} missing trading day(s): {[str(d.date()) for d in missing_dates]}", flush=True)

    margin_tail_start = dates[max(0, len(dates) - 30)]
    margin_df = _fetch_margin_series(
        margin_tail_start,
        missing_dates[-1] if missing_dates else last_date,
        wait_seconds=margin_wait_sec,
    )
    # Match margin unit scale to existing panel (panel stores Yuan or 亿元? Auto-detect from last valid value!)
    fin_m = panel_dict["margin_balance"][np.isfinite(panel_dict["margin_balance"])]
    panel_m_ref = float(fin_m[-1]) if fin_m.size > 0 else 1.5e12
    if not margin_df.empty and margin_df["margin_balance"].notna().any():
        api_m_ref = float(margin_df["margin_balance"].dropna().iloc[-1])
        if panel_m_ref > 1e8 and api_m_ref < 1e7:
            margin_df["margin_balance"] = margin_df["margin_balance"] * 1e8
            margin_df["margin_buy"] = margin_df["margin_buy"] * 1e8
        elif panel_m_ref < 1e7 and api_m_ref > 1e8:
            margin_df["margin_balance"] = margin_df["margin_balance"] / 1e8
            margin_df["margin_buy"] = margin_df["margin_buy"] / 1e8

    # Reconcile and self-heal the last 30 trading days of margin (fills NaNs and repairs any stale/corrupted values)
    patched_margin = False
    for idx_back in range(max(0, len(dates) - 30), len(dates)):
        d = dates[idx_back]
        if d in margin_df.index:
            for col in ("margin_balance", "margin_buy", "avg_collateral_ratio"):
                if col not in panel_dict or col not in margin_df.columns:
                    continue
                val = margin_df.loc[d, col]
                if pd.isna(val) or not np.isfinite(float(val)):
                    continue
                cur = float(panel_dict[col][idx_back])
                new_v = float(val)
                if (not np.isfinite(cur)) or (abs(new_v - cur) / max(abs(new_v), 1e-6) > 0.0005):
                    panel_dict[col][idx_back] = new_v
                    patched_margin = True

    # Self-heal any delayed NaN benchmark closes (e.g. CSI 2000 after-hours lag) across the last 30 trading days
    patched_bench = reconcile_recent_benchmarks(panel_dict, dates, bench_dfs, lookback_days=30)
    if patched_bench:
        print(f"  [BENCH-HEAL] Reconciled delayed benchmark closes on recent tail: {patched_bench}", flush=True)

    # Auto-detect and self-heal any recent close-ratio scaled or spot-only valuation rows via EastMoney official table
    healed_val_dates = heal_recent_valuation_tail(
        panel_dict,
        dates,
        code_to_sym,
        sym_to_idx,
        lookback_days=repair_valuation_lookback,
        force_days=force_repair_valuation_days,
    )

    if not missing_dates:
        hetero_healed = heal_recent_lhb_and_gdhs_tail(
            hetero_dict,
            extra_dict,
            dates,
            code_to_sym,
            sym_to_idx,
            lookback_days=30,
        )
        hetero_changed = (hetero_healed["lhb_cells"] + hetero_healed["gdhs_cells"]) > 0
        if patched_margin or patched_bench or healed_val_dates:
            _save_npz_atomic(panel_path, panel_dict, compressed=compressed)
            if patched_margin:
                print("Patched/reconciled official margin values on recent tail.", flush=True)
            if patched_bench:
                print(f"Saved self-healed benchmark closes: {patched_bench}", flush=True)
            if healed_val_dates:
                print(
                    f"Saved {len(healed_val_dates)} self-healed official valuation session(s): {healed_val_dates}",
                    flush=True,
                )
        if hetero_changed:
            _save_npz_atomic(hetero_path, hetero_dict, compressed=compressed)
            _save_npz_atomic(extra_path, extra_dict, compressed=compressed)
            print(f"Saved self-healed LHB/GDHS hetero tail: {hetero_healed}", flush=True)
        latest_margin_ok = bool(np.isfinite(panel_dict["margin_balance"][-1]) and np.isfinite(panel_dict["margin_buy"][-1]))
        status = {
            "last_panel_date": str(dates[-1].date()),
            "missing_days_filled": 0,
            "margin_fresh": latest_margin_ok,
            "margin_patched": patched_margin,
            "benchmarks_patched": patched_bench,
            "healed_valuation_dates": healed_val_dates,
            "healed_hetero_cells": hetero_healed,
            "official_valuation_dates": [],
            "etf_last_dates": etf_dates,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
        if status_out is not None:
            status_out.parent.mkdir(parents=True, exist_ok=True)
            status_out.write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"Panel already up to date ({status['last_panel_date']}). "
            f"Margin fresh={latest_margin_ok} | BenchPatched={sum(patched_bench.values())} | "
            f"HealedVal={len(healed_val_dates)} | HealedHetero={hetero_healed['lhb_cells'] + hetero_healed['gdhs_cells']}.",
            flush=True,
        )
        return status

    k = len(missing_dates)
    n_s = len(symbols)
    old_t = int(panel_dict["dates_ns"].shape[0])
    new_ohlcv = {c: np.full((k, n_s), np.nan, dtype=np.float32) for c in ("open", "high", "low", "close", "volume", "amount", "turnover_rate")}
    new_val = {c: np.full((k, n_s), np.nan, dtype=np.float64) for c in OFFICIAL_VALUATION_KEYS}
    prev_close_first_day = np.full(n_s, np.nan, dtype=np.float64)
    overlap_close_map: dict[int, float] = {}
    live_is_st: dict[int, bool] = {}

    spot_df = _fetch_spot_valuation_snapshot(code_to_sym, symbols=symbols, max_workers=max_workers)
    if not spot_df.empty and "is_st" in spot_df.columns:
        for sym, row in spot_df.iterrows():
            j = sym_to_idx.get(sym)
            if j is not None:
                live_is_st[j] = bool(row["is_st"])

    top_qdate = ""
    if not spot_df.empty and "quote_date" in spot_df.columns:
        valid_qdates = [d for d in spot_df["quote_date"].astype(str) if len(d) == 8 and d.isdigit()]
        if valid_qdates:
            top_qdate = str(pd.Series(valid_qdates).mode().iloc[0])
    spot_date_ok = (not top_qdate) or (top_qdate == missing_dates[0].strftime("%Y%m%d"))
    spot_matches_last = (not top_qdate) or (top_qdate == missing_dates[-1].strftime("%Y%m%d"))
    use_fast_spot = (k == 1) and (not spot_df.empty) and (len(spot_df) > 3500) and spot_date_ok

    if use_fast_spot:
        print(
            f"  [FAST-PATH] Filling 1 missing day ({missing_dates[0].date()}) via batch A-share spot snapshot "
            f"({len(spot_df)} stocks).",
            flush=True,
        )
        for sym, row in spot_df.iterrows():
            j = sym_to_idx.get(sym)
            if j is None:
                continue
            if "prev_close" in row and pd.notna(row["prev_close"]):
                prev_close_first_day[j] = float(row["prev_close"])
            for col in ("open", "high", "low", "close", "volume", "amount", "turnover_rate"):
                new_ohlcv[col][0, j] = np.float32(row[col])
            for col in ("val_total_mv", "val_circ_mv", "val_pe_ttm", "val_pb"):
                new_val[col][0, j] = float(row[col])
    else:
        print(f"  [BACKFILL] Fetching {k} missing trading days via multi-threaded Sina/Tencent qfq history...", flush=True)
        hist_map = _fetch_multiday_ohlcv(symbols, missing_dates[0], missing_dates[-1], max_workers=max_workers)
        date_to_pos = {d: i for i, d in enumerate(missing_dates)}
        last_date_norm = last_date.tz_convert("UTC").normalize()
        for sym, df in hist_map.items():
            j = sym_to_idx.get(sym)
            if j is None:
                continue
            for d, row in df.iterrows():
                ts = pd.Timestamp(d)
                dn = (ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")).normalize()
                if dn == last_date_norm and pd.notna(row["close"]) and float(row["close"]) > 0.0:
                    overlap_close_map[j] = float(row["close"])
                pos = date_to_pos.get(dn)
                if pos is None:
                    continue
                new_ohlcv["open"][pos, j] = np.float32(row["open"])
                new_ohlcv["high"][pos, j] = np.float32(row["high"])
                new_ohlcv["low"][pos, j] = np.float32(row["low"])
                new_ohlcv["close"][pos, j] = np.float32(row["close"])
                new_ohlcv["volume"][pos, j] = np.float32(row["volume"])
                if "amount" in row and pd.notna(row["amount"]):
                    new_ohlcv["amount"][pos, j] = np.float32(row["amount"])
                else:
                    new_ohlcv["amount"][pos, j] = np.float32(float(row["close"]) * float(row["volume"]))
                if "turnover" in row and pd.notna(row["turnover"]):
                    tr_v = float(row["turnover"])
                    # Panel stores turnover_rate as decimal fraction (e.g. 0.0037 = 0.37%)
                    new_ohlcv["turnover_rate"][pos, j] = np.float32(tr_v / 100.0 if tr_v > 1.0 else tr_v)

    # Populate official daily valuation cross-sections from EastMoney RPT_VALUEANALYSIS_DET (exact 1.000000 parity).
    # Falls back to date-matched Tencent spot (PE/PB/MV real) ONLY when EastMoney has not published today yet.
    official_val_dates: list[str] = []
    for pos, d in enumerate(missing_dates):
        em_val = _fetch_eastmoney_daily_valuation_cross_section(d, code_to_sym)
        if em_val:
            n_em = 0
            for sym, rec in em_val.items():
                j = sym_to_idx.get(sym)
                if j is None:
                    continue
                touched = False
                for col in OFFICIAL_VALUATION_KEYS:
                    v = rec.get(col, float("nan"))
                    if np.isfinite(v):
                        new_val[col][pos, j] = float(v)
                        touched = True
                if touched:
                    n_em += 1
            official_val_dates.append(str(d.date()))
            print(
                f"  [VALUATION] {d.date()}: EastMoney official RPT_VALUEANALYSIS_DET ({n_em} stocks, 8/8 cols real).",
                flush=True,
            )
        elif pos == k - 1 and (not spot_df.empty) and spot_matches_last:
            if not use_fast_spot:
                for sym, row in spot_df.iterrows():
                    j = sym_to_idx.get(sym)
                    if j is None:
                        continue
                    for col in ("val_total_mv", "val_circ_mv", "val_pe_ttm", "val_pb"):
                        new_val[col][pos, j] = float(row[col])
            print(
                f"  [VALUATION] {d.date()}: EastMoney not published yet -> Tencent real spot "
                f"(PE/PB/MV real; PS/PCF/PEG will auto-heal once EastMoney publishes).",
                flush=True,
            )
        else:
            print(
                f"  [VALUATION] {d.date()}: official valuation unavailable; using causal close-ratio fallback "
                f"(will auto-heal next run).",
                flush=True,
            )

    # Align benchmarks & margin onto missing_dates
    new_bench: dict[str, np.ndarray] = {}
    for sym, bkey in BENCHMARK_KEY_MAP.items():
        arr = np.full(k, np.nan, dtype=np.float64)
        bdf = bench_dfs.get(sym)
        if bdf is not None and not bdf.empty:
            bidx = pd.DatetimeIndex(bdf.index)
            bidx = bidx.tz_localize("UTC") if bidx.tz is None else bidx.tz_convert("UTC")
            s_close = pd.Series(pd.to_numeric(bdf["close"], errors="coerce").to_numpy(), index=bidx.normalize())
            s_close = s_close[~s_close.index.duplicated(keep="last")]
            for i, d in enumerate(missing_dates):
                if d in s_close.index:
                    arr[i] = float(s_close.loc[d])
        new_bench[bkey] = arr

    new_margin: dict[str, np.ndarray] = {}
    for col in ("margin_balance", "margin_buy", "avg_collateral_ratio"):
        arr = np.full(k, np.nan, dtype=np.float64)
        if not margin_df.empty and col in margin_df.columns:
            for i, d in enumerate(missing_dates):
                if d in margin_df.index and pd.notna(margin_df.loc[d, col]):
                    arr[i] = float(margin_df.loc[d, col])
        new_margin[col] = arr

    ca_log: list[dict[str, Any]] = []
    out_panel, out_hetero, out_extra = append_panel_rows(
        panel_dict,
        hetero_dict,
        extra_dict,
        missing_dates,
        new_ohlcv,
        new_valuation=new_val,
        new_margin=new_margin,
        new_benchmarks=new_bench,
        prev_close_first_day=prev_close_first_day if use_fast_spot else None,
        overlap_close_map=overlap_close_map if overlap_close_map else None,
        live_is_st=live_is_st if live_is_st else None,
        corporate_action_log=ca_log,
    )
    del panel_dict, hetero_dict, extra_dict
    gc.collect()

    if ca_log:
        sample_ca = ", ".join(f"{e['symbol']}({e['adj_ratio']:.4f})" for e in ca_log[:8])
        print(
            f"  [ADJ] Reconciled {len(ca_log)} corporate action(s) (proportional qfq): {sample_ca}",
            flush=True,
        )

    quality_report = validate_panel_quality(out_panel, old_t)
    print(
        f"  [QUALITY GATE] passed={quality_report['passed']} | metrics={quality_report['metrics']}",
        flush=True,
    )
    if not quality_report["passed"]:
        err_text = "\n".join(f"- {e}" for e in quality_report["errors"])
        _send_data_quality_alert(
            title=f"MyQuant Data Quality Gate BLOCKED ({missing_dates[-1].date()})",
            message=f"Panel save aborted to protect archive integrity:\n{err_text}\n\nMetrics: `{quality_report['metrics']}`",
        )
        raise RuntimeError(f"Pre-write Data Quality Gate failed:\n{err_text}")

    # Preserve official EastMoney valuation multiples (and allow unhealed early-afternoon spot rows to be detected cleanly)
    _overlay_latest_hetero_events(
        out_panel,
        out_hetero,
        out_extra,
        code_to_sym,
        sym_to_idx,
        missing_dates,
        skip_valuation_positions=set(range(k)),
    )

    print("Saving updated .npz archives atomically...", flush=True)
    _save_npz_atomic(panel_path, out_panel, compressed=compressed)
    _save_npz_atomic(hetero_path, out_hetero, compressed=compressed)
    _save_npz_atomic(extra_path, out_extra, compressed=compressed)

    latest_margin_ok = bool(np.isfinite(out_panel["margin_balance"][-1]) and np.isfinite(out_panel["margin_buy"][-1]))
    status = {
        "last_panel_date": str(missing_dates[-1].date()),
        "missing_days_filled": k,
        "margin_fresh": latest_margin_ok,
        "corporate_actions_adjusted": len(ca_log),
        "live_st_count": int(np.sum(out_panel["is_st"])) if "is_st" in out_panel else 0,
        "benchmarks_patched": patched_bench,
        "healed_valuation_dates": healed_val_dates,
        "official_valuation_dates": official_val_dates,
        "data_quality": quality_report,
        "etf_last_dates": etf_dates,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    if status_out is not None:
        status_out.parent.mkdir(parents=True, exist_ok=True)
        status_out.write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"Update complete in {status['elapsed_sec']}s | Latest date={status['last_panel_date']} | "
        f"+{k} days | OfficialVal={len(official_val_dates)}/{k} | HealedVal={len(healed_val_dates)} | "
        f"BenchPatched={sum(patched_bench.values())} | Adj={len(ca_log)} | Quality=PASS | Margin fresh={latest_margin_ok}",
        flush=True,
    )
    return status


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gap-aware incremental updater for MyQuant A-share data archives.")
    p.add_argument("--check-connectivity", action="store_true", help="Run 10s domestic endpoint connectivity check only.")
    p.add_argument("--panel-path", type=Path, default=DEFAULT_PANEL_PATH)
    p.add_argument("--hetero-path", type=Path, default=DEFAULT_HETERO_PATH)
    p.add_argument("--extra-path", type=Path, default=DEFAULT_HETERO_EXTRA_PATH)
    p.add_argument("--etf-dir", type=Path, default=DEFAULT_MACRO_ETF_DIR)
    p.add_argument("--end-date", default=None, help="Target inclusive session date YYYY-MM-DD (default: latest completed BJT session).")
    p.add_argument("--max-workers", type=int, default=8)
    p.add_argument("--margin-wait-sec", type=int, default=0, help="Optional retry window (seconds) waiting for 08:50 BJT margin.")
    p.add_argument(
        "--repair-valuation-days",
        type=int,
        default=0,
        help="Force-overwrite last N trading days' valuation with official EastMoney RPT_VALUEANALYSIS_DET (0 = auto-detect on last 30 days).",
    )
    p.add_argument("--fast-uncompressed", action="store_true", help="Write uncompressed .npz (faster I/O on Kaggle SSD).")
    p.add_argument("--status-out", type=Path, default=Path("outputs/equities/smallcap_ml/update_status.json"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.check_connectivity:
        run_connectivity_check()
        return
    target = pd.Timestamp(args.end_date, tz="UTC").normalize() if args.end_date else None
    update_all_data(
        panel_path=args.panel_path,
        hetero_path=args.hetero_path,
        extra_path=args.extra_path,
        etf_dir=args.etf_dir,
        target_end=target,
        max_workers=args.max_workers,
        margin_wait_sec=args.margin_wait_sec,
        force_repair_valuation_days=args.repair_valuation_days,
        compressed=not args.fast_uncompressed,
        status_out=args.status_out,
    )


if __name__ == "__main__":
    main()
