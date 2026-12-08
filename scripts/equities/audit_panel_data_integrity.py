"""Read-only end-to-end data integrity and unit audit for MyQuant A-share archives.

Designed to run identically on local machines and Kaggle Notebooks without ever modifying
production `.npz` or `.parquet` files. Checks:
  1. Structural & calendar/symbol alignment across all 3 `.npz` archives.
  2. Board-stratified OHLCV & unit parity (`main`, `chinext`, `star`, `bse`) to catch
     100x STAR-board volume bugs, turnover unit mismatches, and OHLC envelope violations.
  3. Valuation & corporate-action / adjustment parity (including yearly quantification of
     qfq-price vs unadjusted-per-share drift in `pit_bvps / close` and `val_pcf`).
  4. Market margin balance/buy unit continuity, sudden jumps, and recent tail table.
  5. Hetero PIT factor continuity, historical-vs-recent scale shifts, and stale/frozen columns.
  6. All 7 domestic macro ETF parquets (missing official NAV / zero-premium early-crawl pollution).
  7. Optional `--check-live-apis` probe for domestic endpoints (including `stock_margin_szse`
     and `stock_zh_a_spot_em` which may be blocked or rate-limited on overseas cloud IPs).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import gc
import json
import os
from pathlib import Path
import re
import time
from typing import Any

os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import pandas as pd

from myquant.equities.config import (
    DEFAULT_EQUITY_DATA_DIR,
    DEFAULT_EQUITY_OUTPUT_DIR,
    DEFAULT_MACRO_ETF_DIR,
)
from myquant.equities.macro_shield import DOMESTIC_MACRO_ETFS

DEFAULT_PANEL_PATH = DEFAULT_EQUITY_DATA_DIR / "research_panel_2018_2026.npz"
DEFAULT_HETERO_PATH = DEFAULT_EQUITY_DATA_DIR / "hetero_pit_factors_2018_2026.npz"
DEFAULT_HETERO_EXTRA_PATH = DEFAULT_EQUITY_DATA_DIR / "hetero_pit_extra_2018_2026.npz"
DEFAULT_REPORT_PATH = DEFAULT_EQUITY_OUTPUT_DIR / "smallcap_ml" / "panel_integrity_audit.json"

BJT = timezone(timedelta(hours=8))

BENCHMARK_KEYS: tuple[str, ...] = (
    "bench_000300_SH",
    "bench_000905_SH",
    "bench_000852_SH",
    "bench_932000_CSI",
    "bench_000001_SH",
    "bench_399006_SZ",
)

HETERO_AUDIT_KEYS: tuple[str, ...] = (
    "pit_np_yoy",
    "pit_rev_yoy",
    "pit_np_qoq",
    "pit_rev_qoq",
    "pit_roe_ann",
    "pit_roe_chg_yoy",
    "pit_gm",
    "pit_gm_chg_yoy",
    "pit_np_accel",
    "pit_cfo_to_bv",
    "pit_accrual_qual",
    "pit_fresh_earn_drift",
    "yjyg_chg_pct",
    "yjyg_surp_vs_prev",
    "yjyg_fresh_surprise",
    "yjyg_neg_landmine",
    "gdhs_neg_chg_pct",
    "gdhs_neg_chg_2p",
    "gdhs_fresh_drop",
    "gdhs_stealth_accum",
    "lhb_inst_net_5d",
    "lhb_inst_net_20d",
    "lhb_inst_net_60d",
    "lhb_neg_hotmoney_20d",
)

EXTRA_AUDIT_KEYS: tuple[str, ...] = (
    "pit_bvps",
    "pit_ann_rev",
    "pit_ann_np",
    "pit_npm",
    "pit_npm_chg_yoy",
    "pit_cash_conv",
    "pit_rev_accel",
    "pit_prof_streak",
    "pit_distress_flag",
    "gdhs_chip_accel",
)


def _fmt_num(val: float | None, digits: int = 4) -> str:
    if val is None or not np.isfinite(val):
        return "NaN"
    if abs(val) >= 1e6 or (0.0 < abs(val) < 1e-3):
        return f"{val:.3e}"
    return f"{val:.{digits}f}"


def _safe_quantiles(arr: np.ndarray) -> dict[str, float | None]:
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return {"count": 0, "p10": None, "p50": None, "p90": None}
    q10, q50, q90 = np.quantile(fin, [0.10, 0.50, 0.90])
    return {
        "count": int(fin.size),
        "p10": round(float(q10), 6),
        "p50": round(float(q50), 6),
        "p90": round(float(q90), 6),
    }


def _date_strs(dates_ns: np.ndarray) -> list[str]:
    idx = pd.to_datetime(dates_ns.astype(np.int64), unit="ns", utc=True)
    return [d.strftime("%Y-%m-%d") for d in idx]


def _classify_board_from_symbol(sym: str) -> str:
    code = str(sym).strip().split(".", 1)[0]
    if code.startswith(("688", "689")):
        return "star"
    if code.startswith(("300", "301", "302")):
        return "chinext"
    if code.startswith(("4", "8", "92")):
        return "bse"
    return "main"


def check_archive_structure(
    panel_path: Path,
    hetero_path: Path,
    extra_path: Path,
) -> dict[str, Any]:
    """Verify archive presence, date/symbol parity, array shapes, and Inf hygiene."""
    findings: list[dict[str, str]] = []
    meta: dict[str, Any] = {}

    for label, p in (("panel", panel_path), ("hetero", hetero_path), ("extra", extra_path)):
        if not p.exists():
            findings.append({"level": "FAIL", "code": "MISSING_FILE", "msg": f"Missing {label} archive: {p}"})
    if findings:
        return {"status": "FAIL", "findings": findings, "meta": meta}

    with np.load(panel_path, allow_pickle=False) as zp:
        p_dates = zp["dates_ns"].astype(np.int64)
        p_syms = zp["symbols"].astype(str)
        n_t, n_s = int(p_dates.shape[0]), int(p_syms.shape[0])
        p_keys = list(zp.files)
        p_bad_shapes: list[str] = []
        p_inf_keys: list[str] = []
        for k in p_keys:
            arr = zp[k]
            if arr.ndim == 2 and arr.shape != (n_t, n_s):
                p_bad_shapes.append(f"panel.{k}={arr.shape}")
            if np.issubdtype(arr.dtype, np.floating) and np.any(np.isinf(arr)):
                p_inf_keys.append(f"panel.{k}({int(np.sum(np.isinf(arr)))})")

    if n_t < 2 or not bool(np.all(np.diff(p_dates) > 0)):
        findings.append({"level": "FAIL", "code": "NON_MONOTONIC_DATES", "msg": "panel.dates_ns is not strictly ascending."})
    if len(set(p_syms.tolist())) != n_s:
        findings.append({"level": "FAIL", "code": "DUPLICATE_SYMBOLS", "msg": "panel.symbols contains duplicates."})

    for label, p in (("hetero", hetero_path), ("extra", extra_path)):
        with np.load(p, allow_pickle=True) as z:
            if "dates_ns" in z.files and not np.array_equal(z["dates_ns"].astype(np.int64), p_dates):
                findings.append({"level": "FAIL", "code": "DATE_MISMATCH", "msg": f"{label}.dates_ns != panel.dates_ns."})
            if "symbols" in z.files and not np.array_equal(z["symbols"].astype(str), p_syms):
                findings.append({"level": "FAIL", "code": "SYMBOL_MISMATCH", "msg": f"{label}.symbols != panel.symbols."})
            for k in z.files:
                arr = z[k]
                if arr.ndim == 2 and arr.shape != (n_t, n_s):
                    p_bad_shapes.append(f"{label}.{k}={arr.shape}")
                if np.issubdtype(arr.dtype, np.floating) and np.any(np.isinf(arr)):
                    p_inf_keys.append(f"{label}.{k}({int(np.sum(np.isinf(arr)))})")

    if p_bad_shapes:
        findings.append({"level": "FAIL", "code": "SHAPE_MISMATCH", "msg": f"Unexpected 2D shapes: {p_bad_shapes[:10]}"})
    if p_inf_keys:
        findings.append({"level": "FAIL", "code": "INF_VALUES", "msg": f"Infinite values found in: {p_inf_keys[:10]}"})

    d_strs = _date_strs(p_dates)
    meta = {
        "n_days": n_t,
        "n_symbols": n_s,
        "first_date": d_strs[0] if d_strs else None,
        "last_date": d_strs[-1] if d_strs else None,
        "panel_key_count": len(p_keys),
    }
    status = "FAIL" if any(f["level"] == "FAIL" for f in findings) else "PASS"
    return {"status": status, "findings": findings, "meta": meta}


def check_price_volume_units_by_board(
    panel_path: Path,
    *,
    recent_days: int = 60,
) -> dict[str, Any]:
    """Audit OHLCV unit parity stratified by board (`main`, `chinext`, `star`, `bse`)."""
    findings: list[dict[str, str]] = []
    board_reports: dict[str, Any] = {}

    with np.load(panel_path, allow_pickle=False) as zp:
        dates_ns = zp["dates_ns"].astype(np.int64)
        symbols = zp["symbols"].astype(str)
        board = zp["board"].astype(str) if "board" in zp.files else np.array([_classify_board_from_symbol(s) for s in symbols])
        open_p = zp["open"].astype(np.float64)
        high_p = zp["high"].astype(np.float64)
        low_p = zp["low"].astype(np.float64)
        close_p = zp["close"].astype(np.float64)
        vol_p = zp["volume"].astype(np.float64)
        amt_p = zp["amount"].astype(np.float64)
        ret_p = zp["returns"].astype(np.float64)
        turn_p = zp["turnover_rate"].astype(np.float64)
        out_sh = zp["outstanding_share"].astype(np.float64) if "outstanding_share" in zp.files else None
        traded = zp["traded"].astype(bool)
        ipo = zp["days_since_ipo"].astype(np.float64) if "days_since_ipo" in zp.files else np.full_like(close_p, 999.0)

    d_strs = _date_strs(dates_ns)
    n_t, n_s = close_p.shape
    rec_lo = max(0, n_t - recent_days)

    # 1. Global OHLC sanity
    non_pos = int(np.sum(traded & ((open_p <= 0.0) | (high_p <= 0.0) | (low_p <= 0.0) | (close_p <= 0.0))))
    ohlc_bad = int(
        np.sum(
            traded
            & (
                (high_p < low_p - 1e-6)
                | (high_p < np.fmax(open_p, close_p) * 0.995)
                | (low_p > np.fmin(open_p, close_p) * 1.005)
            )
        )
    )
    if non_pos > 0:
        findings.append({"level": "FAIL", "code": "NON_POS_OHLC", "msg": f"{non_pos} traded cells have non-positive OHLC."})
    if ohlc_bad > 0:
        findings.append({"level": "WARN", "code": "OHLC_ENVELOPE", "msg": f"{ohlc_bad} traded cells violate OHLC envelope."})

    # 2. Board-stratified amount / (volume * close) & turnover_rate checks
    for bname in ("main", "chinext", "star", "bse"):
        cols = np.flatnonzero(board == bname)
        if cols.size == 0:
            continue
        tr_b = traded[:, cols]
        c_b = close_p[:, cols]
        v_b = vol_p[:, cols]
        a_b = amt_p[:, cols]
        tu_b = turn_p[:, cols]

        pva_ok = tr_b & np.isfinite(c_b) & (c_b > 0.0) & np.isfinite(v_b) & (v_b > 0.0) & np.isfinite(a_b) & (a_b > 0.0)
        pva = np.where(pva_ok, a_b / np.where(pva_ok, v_b * c_b, 1.0), np.nan)

        bad_100x_hi_vol_dates: list[str] = []  # pva ~ 0.01 => volume 100x too large (or amount 100x too small)
        bad_100x_lo_vol_dates: list[str] = []  # pva ~ 100  => volume 100x too small (lots not converted to shares)
        bad_pva_other_dates: list[str] = []
        bad_turn_pct_dates: list[str] = []

        for t in range(n_t):
            row = pva[t]
            fin = row[np.isfinite(row)]
            if fin.size >= 10:
                med = float(np.median(fin))
                if med < 0.05:
                    bad_100x_hi_vol_dates.append(d_strs[t])
                elif med > 20.0:
                    bad_100x_lo_vol_dates.append(d_strs[t])
                elif med < 0.75 or med > 1.30:
                    bad_pva_other_dates.append(f"{d_strs[t]}({med:.3f})")

            tu_row = tu_b[t][tr_b[t] & np.isfinite(tu_b[t]) & (tu_b[t] > 0.0)]
            if tu_row.size >= 10:
                t_med = float(np.median(tu_row))
                if t_med > 0.35 or t_med < 0.0002:
                    bad_turn_pct_dates.append(f"{d_strs[t]}({t_med:.4f})")

        hist_q = _safe_quantiles(pva[:rec_lo])
        rec_q = _safe_quantiles(pva[rec_lo:])
        turn_hist_q = _safe_quantiles(np.where(tr_b[:rec_lo] & (tu_b[:rec_lo] > 0.0), tu_b[:rec_lo], np.nan))
        turn_rec_q = _safe_quantiles(np.where(tr_b[rec_lo:] & (tu_b[rec_lo:] > 0.0), tu_b[rec_lo:], np.nan))

        # Implied turnover consistency: (volume / outstanding_share) / turnover_rate
        imp_tr_ratio_q: dict[str, float | None] = {"count": 0, "p10": None, "p50": None, "p90": None}
        if out_sh is not None:
            os_b = out_sh[rec_lo:, cols]
            m_it = (
                tr_b[rec_lo:]
                & np.isfinite(v_b[rec_lo:])
                & (v_b[rec_lo:] > 0.0)
                & np.isfinite(os_b)
                & (os_b > 0.0)
                & np.isfinite(tu_b[rec_lo:])
                & (tu_b[rec_lo:] > 1e-6)
            )
            if np.any(m_it):
                imp_ratio = (v_b[rec_lo:][m_it] / os_b[m_it]) / tu_b[rec_lo:][m_it]
                imp_tr_ratio_q = _safe_quantiles(imp_ratio)

        board_reports[bname] = {
            "n_symbols": int(cols.size),
            "pva_hist": hist_q,
            "pva_recent": rec_q,
            "turn_hist": turn_hist_q,
            "turn_recent": turn_rec_q,
            "recent_imp_turn_over_reported": imp_tr_ratio_q,
            "n_days_pva_lt_0_05": len(bad_100x_hi_vol_dates),
            "sample_days_pva_lt_0_05": bad_100x_hi_vol_dates[-10:],
            "n_days_pva_gt_20": len(bad_100x_lo_vol_dates),
            "sample_days_pva_gt_20": bad_100x_lo_vol_dates[-10:],
            "n_days_pva_other_bad": len(bad_pva_other_dates),
            "sample_days_pva_other_bad": bad_pva_other_dates[-10:],
            "n_days_bad_turnover": len(bad_turn_pct_dates),
            "sample_days_bad_turnover": bad_turn_pct_dates[-10:],
        }

        if bad_100x_hi_vol_dates:
            findings.append(
                {
                    "level": "FAIL",
                    "code": f"VOL_100X_HIGH_{bname.upper()}",
                    "msg": (
                        f"Board '{bname}' has {len(bad_100x_hi_vol_dates)} day(s) with median amt/(vol*close) < 0.05 "
                        f"(likely 100x volume bug; latest: {bad_100x_hi_vol_dates[-5:]})."
                    ),
                }
            )
        if bad_100x_lo_vol_dates:
            findings.append(
                {
                    "level": "FAIL",
                    "code": f"VOL_100X_LOW_{bname.upper()}",
                    "msg": (
                        f"Board '{bname}' has {len(bad_100x_lo_vol_dates)} day(s) with median amt/(vol*close) > 20 "
                        f"(likely lots-vs-shares mismatch; latest: {bad_100x_lo_vol_dates[-5:]})."
                    ),
                }
            )
        if bad_pva_other_dates:
            findings.append(
                {
                    "level": "WARN",
                    "code": f"PVA_DRIFT_{bname.upper()}",
                    "msg": f"Board '{bname}' has {len(bad_pva_other_dates)} day(s) with median amt/(vol*close) outside [0.75, 1.30] (latest: {bad_pva_other_dates[-5:]}).",
                }
            )
        if bad_turn_pct_dates:
            findings.append(
                {
                    "level": "FAIL",
                    "code": f"TURNOVER_UNIT_{bname.upper()}",
                    "msg": f"Board '{bname}' has {len(bad_turn_pct_dates)} day(s) with abnormal median turnover_rate (latest: {bad_turn_pct_dates[-5:]}).",
                }
            )

    # 3. Extreme non-IPO returns (unadjusted corporate action / split detector)
    ext_days: list[str] = []
    for t in range(1, n_t):
        m = traded[t] & np.isfinite(ret_p[t]) & (ipo[t] >= 60.0)
        ext_n = int(np.sum(m & (np.abs(ret_p[t]) > 0.35)))
        if ext_n > 15:
            ext_days.append(f"{d_strs[t]}({ext_n})")
    if ext_days:
        findings.append(
            {
                "level": "WARN",
                "code": "EXTREME_RET_DAYS",
                "msg": f"{len(ext_days)} day(s) have >15 non-IPO stocks with |ret|>35% (sample: {ext_days[-8:]}).",
            }
        )

    # 4. Resumption-day returns audit (traded[t] & ~traded[t-1] after IPO)
    resumed = traded[1:] & (~traded[:-1]) & (ipo[1:] >= 20.0)
    n_resumed = int(np.sum(resumed))
    n_resumed_nan = int(np.sum(resumed & (~np.isfinite(ret_p[1:]))))
    n_resumed_rec = int(np.sum(resumed[max(0, rec_lo - 1) :]))
    n_resumed_rec_nan = int(np.sum(resumed[max(0, rec_lo - 1) :] & (~np.isfinite(ret_p[max(1, rec_lo) :]))))
    if n_resumed_rec > 0 and (n_resumed_rec_nan / n_resumed_rec) > 0.25:
        findings.append(
            {
                "level": "WARN",
                "code": "RESUMPTION_RET_NAN",
                "msg": f"Recent {recent_days}d resumption bars have {n_resumed_rec_nan}/{n_resumed_rec} NaN returns (check halt close ffill).",
            }
        )

    # 5. Recent traded stock count drop check
    rec_traded_cnts = np.sum(traded[rec_lo:], axis=1)
    min_rec_tr = int(np.min(rec_traded_cnts)) if rec_traded_cnts.size > 0 else 0
    min_rec_dt = d_strs[rec_lo + int(np.argmin(rec_traded_cnts))] if rec_traded_cnts.size > 0 else None
    if n_s >= 1000 and min_rec_tr < int(n_s * 0.70):
        findings.append(
            {
                "level": "FAIL",
                "code": "LOW_TRADED_COUNT",
                "msg": f"Recent traded count dropped to {min_rec_tr}/{n_s} on {min_rec_dt}.",
            }
        )

    del open_p, high_p, low_p, close_p, vol_p, amt_p, ret_p, turn_p, out_sh, traded, ipo
    gc.collect()

    status = (
        "FAIL"
        if any(f["level"] == "FAIL" for f in findings)
        else ("WARN" if findings else "PASS")
    )
    return {
        "status": status,
        "findings": findings,
        "boards": board_reports,
        "non_pos_ohlc": non_pos,
        "ohlc_envelope_violations": ohlc_bad,
        "extreme_ret_days_count": len(ext_days),
        "extreme_ret_days_sample": ext_days[-10:],
        "resumption_bars_total": n_resumed,
        "resumption_bars_nan_ret": n_resumed_nan,
        "recent_resumption_bars": n_resumed_rec,
        "recent_resumption_nan_ret": n_resumed_rec_nan,
        "recent_min_traded_stocks": min_rec_tr,
        "recent_min_traded_date": min_rec_dt,
    }


def check_valuation_and_adj_consistency(
    panel_path: Path,
    extra_path: Path,
    *,
    recent_days: int = 60,
) -> dict[str, Any]:
    """Audit valuation unit parity and quantify qfq-vs-unadjusted per-share drift by year."""
    findings: list[dict[str, str]] = []
    yearly_drift: dict[str, dict[str, float | int | None]] = {}
    val_summary: dict[str, Any] = {}

    with np.load(panel_path, allow_pickle=False) as zp:
        dates = pd.to_datetime(zp["dates_ns"].astype(np.int64), unit="ns", utc=True)
        traded = zp["traded"].astype(bool)
        close_p = zp["close"].astype(np.float64)
        out_sh = zp["outstanding_share"].astype(np.float64) if "outstanding_share" in zp.files else None
        tmv = zp["val_total_mv"].astype(np.float64) if "val_total_mv" in zp.files else None
        cmv = zp["val_circ_mv"].astype(np.float64) if "val_circ_mv" in zp.files else None
        pe = zp["val_pe_ttm"].astype(np.float64) if "val_pe_ttm" in zp.files else None
        pb = zp["val_pb"].astype(np.float64) if "val_pb" in zp.files else None
        ps = zp["val_ps"].astype(np.float64) if "val_ps" in zp.files else None
        pcf = zp["val_pcf"].astype(np.float64) if "val_pcf" in zp.files else None
        peg = zp["val_peg"].astype(np.float64) if "val_peg" in zp.files else None

    bvps = None
    ann_rev = None
    if extra_path.exists():
        with np.load(extra_path, allow_pickle=True) as ze:
            if "pit_bvps" in ze.files:
                bvps = ze["pit_bvps"].astype(np.float64)
            if "pit_ann_rev" in ze.files:
                ann_rev = ze["pit_ann_rev"].astype(np.float64)

    n_t = len(dates)
    rec_lo = max(0, n_t - recent_days)

    for key, arr in (
        ("val_total_mv", tmv),
        ("val_circ_mv", cmv),
        ("val_pe_ttm", pe),
        ("val_pb", pb),
        ("val_ps", ps),
        ("val_pcf", pcf),
        ("val_peg", peg),
    ):
        if arr is None:
            continue
        m_hist = traded[:rec_lo] & np.isfinite(arr[:rec_lo])
        m_rec = traded[rec_lo:] & np.isfinite(arr[rec_lo:])
        cov_h = float(np.sum(m_hist) / max(int(np.sum(traded[:rec_lo])), 1))
        cov_r = float(np.sum(m_rec) / max(int(np.sum(traded[rec_lo:])), 1))
        hq = _safe_quantiles(arr[:rec_lo][m_hist])
        rq = _safe_quantiles(arr[rec_lo:][m_rec])
        val_summary[key] = {
            "hist_cov": round(cov_h, 4),
            "recent_cov": round(cov_r, 4),
            "hist_p50": hq["p50"],
            "recent_p50": rq["p50"],
            "recent_p10": rq["p10"],
            "recent_p90": rq["p90"],
        }
        if key in ("val_total_mv", "val_circ_mv") and rq["p50"] is not None:
            if rq["p50"] < 1e7 or rq["p50"] > 1e12:
                findings.append(
                    {
                        "level": "FAIL",
                        "code": f"MV_UNIT_{key.upper()}",
                        "msg": f"{key} recent median={rq['p50']:.2e} outside expected RMB scale [1e7, 1e12].",
                    }
                )
        if key in ("val_total_mv", "val_circ_mv", "val_pe_ttm", "val_pb") and cov_r < 0.70:
            findings.append(
                {
                    "level": "WARN",
                    "code": f"LOW_COV_{key.upper()}",
                    "msg": f"{key} recent coverage dropped to {cov_r:.1%} (< 70%).",
                }
            )

    # Check total_mv >= circ_mv invariant
    if tmv is not None and cmv is not None:
        m_mv = traded & np.isfinite(tmv) & (tmv > 0.0) & np.isfinite(cmv) & (cmv > 0.0)
        bad_mv = int(np.sum(m_mv & (tmv < cmv * 0.98)))
        bad_mv_pct = float(bad_mv / max(int(np.sum(m_mv)), 1))
        val_summary["tmv_lt_cmv_ratio"] = round(bad_mv_pct, 5)
        if bad_mv_pct > 0.01:
            findings.append(
                {
                    "level": "WARN",
                    "code": "TMV_LT_CMV",
                    "msg": f"{bad_mv_pct:.2%} of traded bars have val_total_mv < 0.98 * val_circ_mv.",
                }
            )

    # Quantify yearly qfq-vs-raw drift:
    # 1) (pit_bvps / close) / (1 / val_pb) == val_pb * pit_bvps / close
    #    If close is qfq and pit_bvps is unadjusted, ratio > 1.0 in early years and ~1.0 in latest year.
    # 2) (pit_ann_rev / val_total_mv) / (1 / val_ps) == val_ps * pit_ann_rev / val_total_mv (should be ~1.0 all years)
    # 3) val_circ_mv / (close * outstanding_share) (checks qfq close vs raw shares)
    years = sorted(set(dates.year.tolist()))
    for yr in years:
        y_idx = np.flatnonzero(dates.year == yr)
        if y_idx.size == 0:
            continue
        # Sample up to 24 evenly spaced days per year to keep RAM & runtime tiny
        pick = y_idx[:: max(1, y_idx.size // 24)]
        tr_y = traded[pick]
        c_y = close_p[pick]
        rec_y: dict[str, float | int | None] = {"sampled_days": int(pick.size)}

        if bvps is not None and pb is not None:
            bv_y = bvps[pick]
            pb_y = pb[pick]
            m = tr_y & np.isfinite(bv_y) & (bv_y > 0.1) & np.isfinite(pb_y) & (pb_y > 0.1) & (c_y > 0.1)
            if np.any(m):
                ratio_bp = (pb_y[m] * bv_y[m]) / c_y[m]
                rec_y["bp_qfq_over_reported_p50"] = round(float(np.median(ratio_bp)), 4)
                rec_y["bp_qfq_over_reported_p90"] = round(float(np.quantile(ratio_bp, 0.90)), 4)

        if ann_rev is not None and ps is not None and tmv is not None:
            ar_y = ann_rev[pick]
            ps_y = ps[pick]
            tm_y = tmv[pick]
            m = tr_y & np.isfinite(ar_y) & (ar_y > 1e5) & np.isfinite(ps_y) & (ps_y > 0.05) & np.isfinite(tm_y) & (tm_y > 1e7)
            if np.any(m):
                ratio_sp = (ps_y[m] * ar_y[m]) / tm_y[m]
                rec_y["sp_pit_over_reported_p50"] = round(float(np.median(ratio_sp)), 4)

        if cmv is not None and out_sh is not None:
            cm_y = cmv[pick]
            os_y = out_sh[pick]
            m = tr_y & np.isfinite(cm_y) & (cm_y > 1e7) & np.isfinite(os_y) & (os_y > 1e4) & (c_y > 0.1)
            if np.any(m):
                ratio_cmv = cm_y[m] / (c_y[m] * os_y[m])
                rec_y["cmv_over_qfq_close_x_share_p50"] = round(float(np.median(ratio_cmv)), 4)

        yearly_drift[str(yr)] = rec_y

    # Flag if earliest year vs latest year bp_qfq_over_reported diverges significantly (>15%)
    bp_vals = [
        (yr, d["bp_qfq_over_reported_p50"])
        for yr, d in yearly_drift.items()
        if d.get("bp_qfq_over_reported_p50") is not None
    ]
    if len(bp_vals) >= 2:
        early_yr, early_v = bp_vals[0]
        late_yr, late_v = bp_vals[-1]
        assert isinstance(early_v, float) and isinstance(late_v, float)
        if abs(early_v - late_v) > 0.15:
            findings.append(
                {
                    "level": "WARN",
                    "code": "QFQ_VS_RAW_BVPS_DRIFT",
                    "msg": (
                        f"pit_bp_calc (pit_bvps/qfq_close) vs reported 1/PB drifts from {early_v:.3f} ({early_yr}) "
                        f"to {late_v:.3f} ({late_yr}) due to qfq-price vs unadjusted-BVPS mismatch."
                    ),
                }
            )

    del traded, close_p, out_sh, tmv, cmv, pe, pb, ps, pcf, peg, bvps, ann_rev
    gc.collect()

    status = (
        "FAIL"
        if any(f["level"] == "FAIL" for f in findings)
        else ("WARN" if findings else "PASS")
    )
    return {
        "status": status,
        "findings": findings,
        "valuation_summary": val_summary,
        "yearly_adj_drift": yearly_drift,
    }


def check_margin_and_benchmarks(
    panel_path: Path,
    *,
    tail_rows: int = 15,
) -> dict[str, Any]:
    """Audit full-market margin unit continuity and benchmark index series."""
    findings: list[dict[str, str]] = []
    margin_info: dict[str, Any] = {}
    bench_info: dict[str, Any] = {}

    with np.load(panel_path, allow_pickle=False) as zp:
        d_strs = _date_strs(zp["dates_ns"].astype(np.int64))
        mb = zp["margin_balance"].astype(np.float64) if "margin_balance" in zp.files else None
        my = zp["margin_buy"].astype(np.float64) if "margin_buy" in zp.files else None
        col = zp["avg_collateral_ratio"].astype(np.float64) if "avg_collateral_ratio" in zp.files else None
        benches = {k: zp[k].astype(np.float64) for k in BENCHMARK_KEYS if k in zp.files}

    if mb is not None and my is not None:
        fin_mb = mb[np.isfinite(mb) & (mb > 0.0)]
        med_mb = float(np.median(fin_mb)) if fin_mb.size > 0 else float("nan")
        inferred_unit = "RMB (Yuan)" if med_mb > 1e8 else ("1e8 RMB (Yi Yuan)" if np.isfinite(med_mb) else "UNKNOWN")

        bad_ratio_days: list[str] = []
        jump_days: list[str] = []
        prev_v = np.nan
        for t in range(len(mb)):
            b_t, y_t = mb[t], my[t]
            if np.isfinite(b_t) and np.isfinite(y_t):
                if b_t <= 0.0 or y_t <= 0.0 or y_t >= b_t * 0.50:
                    bad_ratio_days.append(f"{d_strs[t]}(buy={y_t:.2e},bal={b_t:.2e})")
            if np.isfinite(b_t) and b_t > 0.0:
                if np.isfinite(prev_v) and prev_v > 0.0:
                    chg = abs(b_t / prev_v - 1.0)
                    if chg > 0.15:
                        jump_days.append(f"{d_strs[t]}({b_t / prev_v:.3f}x)")
                prev_v = b_t

        if bad_ratio_days:
            findings.append(
                {
                    "level": "FAIL",
                    "code": "MARGIN_RATIO_BAD",
                    "msg": f"{len(bad_ratio_days)} day(s) have abnormal margin_buy/margin_balance (sample: {bad_ratio_days[-5:]}).",
                }
            )
        if jump_days:
            findings.append(
                {
                    "level": "FAIL",
                    "code": "MARGIN_BALANCE_JUMP",
                    "msg": f"{len(jump_days)} day(s) have >15% single-day margin_balance jump (sample: {jump_days[-5:]}).",
                }
            )
        if not (np.isfinite(mb[-1]) and np.isfinite(my[-1])):
            findings.append(
                {
                    "level": "WARN",
                    "code": "LATEST_MARGIN_NAN",
                    "msg": f"Latest session ({d_strs[-1]}) has NaN margin_balance or margin_buy.",
                }
            )

        tail_tbl: list[dict[str, Any]] = []
        for t in range(max(0, len(mb) - tail_rows), len(mb)):
            ratio_v = (my[t] / mb[t]) if (np.isfinite(mb[t]) and mb[t] > 0.0 and np.isfinite(my[t])) else float("nan")
            tail_tbl.append(
                {
                    "date": d_strs[t],
                    "margin_balance": round(float(mb[t]), 4) if np.isfinite(mb[t]) else None,
                    "margin_buy": round(float(my[t]), 4) if np.isfinite(my[t]) else None,
                    "buy_over_bal": round(float(ratio_v), 5) if np.isfinite(ratio_v) else None,
                    "collateral_ratio": round(float(col[t]), 2) if (col is not None and np.isfinite(col[t])) else None,
                }
            )
        margin_info = {
            "inferred_unit": inferred_unit,
            "median_balance": round(med_mb, 4) if np.isfinite(med_mb) else None,
            "missing_days_total": int(np.sum(~np.isfinite(mb))),
            "bad_ratio_days": bad_ratio_days[-10:],
            "jump_days": jump_days[-10:],
            "recent_tail": tail_tbl,
        }
    else:
        findings.append({"level": "WARN", "code": "MARGIN_MISSING", "msg": "margin_balance or margin_buy missing from panel."})

    for k, arr in benches.items():
        fin_idx = np.flatnonzero(np.isfinite(arr) & (arr > 0.0))
        if fin_idx.size == 0:
            bench_info[k] = {"valid_days": 0, "last_valid_date": None}
            findings.append({"level": "WARN", "code": f"BENCH_EMPTY_{k}", "msg": f"Benchmark {k} has zero valid rows."})
            continue
        first_i, last_i = int(fin_idx[0]), int(fin_idx[-1])
        sub = arr[first_i : last_i + 1]
        gaps = int(np.sum(~(np.isfinite(sub) & (sub > 0.0))))
        rets = np.diff(sub) / np.where(sub[:-1] > 0.0, sub[:-1], np.nan)
        max_abs_r = float(np.nanmax(np.abs(rets))) if rets.size > 0 and np.any(np.isfinite(rets)) else 0.0
        bench_info[k] = {
            "first_valid_date": d_strs[first_i],
            "last_valid_date": d_strs[last_i],
            "internal_gaps": gaps,
            "max_abs_daily_ret": round(max_abs_r, 5),
            "last_value": round(float(arr[last_i]), 3),
        }
        if last_i < len(arr) - 1:
            findings.append(
                {
                    "level": "WARN",
                    "code": f"BENCH_STALE_{k}",
                    "msg": f"Benchmark {k} last valid date is {d_strs[last_i]} vs panel tail {d_strs[-1]}.",
                }
            )
        if max_abs_r > 0.15:
            findings.append(
                {
                    "level": "WARN",
                    "code": f"BENCH_JUMP_{k}",
                    "msg": f"Benchmark {k} has max single-day |ret|={max_abs_r:.2%}.",
                }
            )

    status = (
        "FAIL"
        if any(f["level"] == "FAIL" for f in findings)
        else ("WARN" if findings else "PASS")
    )
    return {"status": status, "findings": findings, "margin": margin_info, "benchmarks": bench_info}


def check_hetero_pit_continuity(
    panel_path: Path,
    hetero_path: Path,
    extra_path: Path,
    *,
    recent_days: int = 60,
    stale_window: int = 30,
) -> dict[str, Any]:
    """Compare historical vs recent scales across PIT/YJYG/GDHS/LHB and detect frozen/broken columns."""
    findings: list[dict[str, str]] = []
    field_reports: dict[str, Any] = {}

    with np.load(panel_path, allow_pickle=False) as zp:
        d_strs = _date_strs(zp["dates_ns"].astype(np.int64))
        traded = zp["traded"].astype(bool)

    n_t = len(d_strs)
    rec_lo = max(0, n_t - recent_days)
    base_lo = max(0, rec_lo - 242)

    def _audit_store(path: Path, keys: tuple[str, ...], prefix: str) -> None:
        if not path.exists():
            return
        with np.load(path, allow_pickle=True) as z:
            for k in keys:
                if k not in z.files:
                    field_reports[f"{prefix}.{k}"] = {"present": False}
                    continue
                arr = z[k].astype(np.float64)
                tr_base = traded[base_lo:rec_lo]
                tr_rec = traded[rec_lo:]
                a_base = arr[base_lo:rec_lo]
                a_rec = arr[rec_lo:]

                m_base = tr_base & np.isfinite(a_base)
                m_rec = tr_rec & np.isfinite(a_rec)
                cov_base = float(np.sum(m_base) / max(int(np.sum(tr_base)), 1))
                cov_rec = float(np.sum(m_rec) / max(int(np.sum(tr_rec)), 1))

                # Use non-zero values for sparse event fields when checking scale
                v_base = a_base[m_base]
                v_rec = a_rec[m_rec]
                nz_base = v_base[np.abs(v_base) > 1e-8]
                nz_rec = v_rec[np.abs(v_rec) > 1e-8]

                q_base = _safe_quantiles(np.abs(nz_base) if nz_base.size >= 50 else v_base)
                q_rec = _safe_quantiles(np.abs(nz_rec) if nz_rec.size >= 50 else v_rec)

                # Stale/frozen check: quarterly PIT financials need a full-quarter window (~75 sessions)
                eff_stale_w = max(stale_window, 75) if k.startswith("pit_") else stale_window
                eff_stale_lo = max(0, n_t - eff_stale_w)
                tail = arr[eff_stale_lo:]
                changed_cells = 0
                if tail.shape[0] >= 2:
                    both_fin = np.isfinite(tail[1:]) & np.isfinite(tail[:-1])
                    changed_cells = int(np.sum(both_fin & (np.abs(tail[1:] - tail[:-1]) > 1e-6)))
                    new_fin = int(np.sum(np.isfinite(tail[1:]) & (~np.isfinite(tail[:-1]))))
                    changed_cells += new_fin

                # Detect abrupt cross-sectional median scale jump day-by-day over recent window
                jump_dates: list[str] = []
                prev_med = np.nan
                for t in range(rec_lo, n_t):
                    row = arr[t][traded[t] & np.isfinite(arr[t])]
                    nz = np.abs(row[np.abs(row) > 1e-8])
                    if nz.size >= 30:
                        cur_med = float(np.median(nz))
                        if np.isfinite(prev_med) and prev_med > 1e-6 and cur_med > 1e-6:
                            rat = cur_med / prev_med
                            if rat > 5.0 or rat < 0.2:
                                jump_dates.append(f"{d_strs[t]}({rat:.2f}x)")
                        prev_med = cur_med

                scale_ratio = None
                if q_base["p50"] and q_rec["p50"] and abs(q_base["p50"]) > 1e-6:
                    scale_ratio = round(float(q_rec["p50"] / q_base["p50"]), 4)

                full_k = f"{prefix}.{k}"
                field_reports[full_k] = {
                    "present": True,
                    "base_cov": round(cov_base, 4),
                    "recent_cov": round(cov_rec, 4),
                    "base_abs_nz_p50": q_base["p50"],
                    "recent_abs_nz_p50": q_rec["p50"],
                    "scale_ratio_rec_over_base": scale_ratio,
                    "stale_check_window": eff_stale_w,
                    "changed_cells_in_window": changed_cells,
                    "jump_dates": jump_dates[-5:],
                }

                if scale_ratio is not None and (scale_ratio > 8.0 or scale_ratio < 0.125):
                    findings.append(
                        {
                            "level": "FAIL",
                            "code": f"SCALE_SHIFT_{k.upper()}",
                            "msg": (
                                f"{full_k} recent/base median scale ratio={scale_ratio:.3f}x "
                                f"(recent={q_rec['p50']}, base={q_base['p50']}; possible unit mismatch)."
                            ),
                        }
                    )
                if jump_dates:
                    findings.append(
                        {
                            "level": "WARN",
                            "code": f"DAY_JUMP_{k.upper()}",
                            "msg": f"{full_k} had abrupt daily scale jump(s): {jump_dates[-5:]}.",
                        }
                    )
                if changed_cells == 0 and cov_base > 0.05 and nz_base.size > 0:
                    findings.append(
                        {
                            "level": "WARN",
                            "code": f"FROZEN_FIELD_{k.upper()}",
                            "msg": f"{full_k} had 0 cell updates across the last {eff_stale_w} sessions (likely stale forward-fill).",
                        }
                    )
                del arr

    _audit_store(hetero_path, HETERO_AUDIT_KEYS, "hetero")
    _audit_store(extra_path, EXTRA_AUDIT_KEYS, "extra")
    del traded
    gc.collect()

    status = (
        "FAIL"
        if any(f["level"] == "FAIL" for f in findings)
        else ("WARN" if findings else "PASS")
    )
    return {"status": status, "findings": findings, "fields": field_reports}


def check_macro_etf_parquets(
    etf_dir: Path,
    *,
    panel_last_date: str | None = None,
    recent_days: int = 30,
) -> dict[str, Any]:
    """Audit all 7 domestic macro ETF parquets for freshness, extreme returns, and early-crawl zero-premium bugs."""
    findings: list[dict[str, str]] = []
    etf_reports: dict[str, Any] = {}

    for sym, label in DOMESTIC_MACRO_ETFS.items():
        path = etf_dir / f"{sym}.parquet"
        if not path.exists():
            findings.append({"level": "FAIL", "code": f"ETF_MISSING_{sym}", "msg": f"Missing macro ETF parquet: {path}"})
            etf_reports[sym] = {"label": label, "exists": False}
            continue

        df = pd.read_parquet(path, engine="pyarrow")
        if "净值日期" in df.columns:
            dt = pd.to_datetime(df["净值日期"], errors="coerce")
        elif "datetime" in df.columns:
            dt = pd.to_datetime(df["datetime"], errors="coerce")
        elif isinstance(df.index, pd.DatetimeIndex):
            dt = pd.Series(df.index, index=df.index)
        else:
            findings.append({"level": "FAIL", "code": f"ETF_NO_DATE_{sym}", "msg": f"{sym} parquet lacks date index/column."})
            continue
        if getattr(dt.dt, "tz", None) is not None:
            dt = dt.dt.tz_convert("UTC").dt.tz_localize(None)
        df = df.copy()
        df["_dt"] = dt.dt.normalize()
        dup_cnt = int(df["_dt"].duplicated().sum())
        df = df.dropna(subset=["_dt"]).sort_values("_dt").drop_duplicates("_dt", keep="last").set_index("_dt")

        first_d = df.index[0].strftime("%Y-%m-%d") if not df.empty else None
        last_d = df.index[-1].strftime("%Y-%m-%d") if not df.empty else None

        tr_ret = pd.to_numeric(df.get("tr_ret"), errors="coerce") if "tr_ret" in df.columns else pd.Series(dtype=float)
        unit_nav = pd.to_numeric(df.get("unit_nav"), errors="coerce") if "unit_nav" in df.columns else pd.Series(dtype=float)
        mkt_close = pd.to_numeric(df.get("mkt_close"), errors="coerce") if "mkt_close" in df.columns else pd.Series(dtype=float)
        prem = pd.to_numeric(df.get("premium_pct"), errors="coerce") if "premium_pct" in df.columns else pd.Series(dtype=float)

        ext_ret_dates = [
            f"{d.strftime('%Y-%m-%d')}({v:.3%})"
            for d, v in tr_ret.dropna().items()
            if abs(float(v)) > 0.12
        ]
        # Detect early-crawl fallback pollution where unit_nav == mkt_close and premium_pct == 0.0
        fallback_mask = (
            unit_nav.notna()
            & mkt_close.notna()
            & (unit_nav > 0.0)
            & (np.abs(unit_nav - mkt_close) < 1e-6)
            & (prem.fillna(0.0).abs() < 1e-7)
        )
        rec_fb = fallback_mask.tail(recent_days)
        rec_fb_dates = [d.strftime("%Y-%m-%d") for d, flag in rec_fb.items() if bool(flag)]
        tot_fb_cnt = int(fallback_mask.sum())

        etf_reports[sym] = {
            "label": label,
            "exists": True,
            "rows": int(len(df)),
            "first_date": first_d,
            "last_date": last_d,
            "duplicate_dates": dup_cnt,
            "extreme_tr_ret_dates": ext_ret_dates[-5:],
            "total_zero_prem_fallback_days": tot_fb_cnt,
            "recent_zero_prem_fallback_dates": rec_fb_dates,
            "latest_unit_nav": round(float(unit_nav.iloc[-1]), 5) if not unit_nav.empty and pd.notna(unit_nav.iloc[-1]) else None,
            "latest_mkt_close": round(float(mkt_close.iloc[-1]), 5) if not mkt_close.empty and pd.notna(mkt_close.iloc[-1]) else None,
            "latest_premium_pct": round(float(prem.iloc[-1]), 6) if not prem.empty and pd.notna(prem.iloc[-1]) else None,
        }

        if dup_cnt > 0:
            findings.append({"level": "WARN", "code": f"ETF_DUP_{sym}", "msg": f"{sym} has {dup_cnt} duplicate date rows."})
        if ext_ret_dates:
            findings.append({"level": "WARN", "code": f"ETF_EXT_RET_{sym}", "msg": f"{sym} has |tr_ret|>12%: {ext_ret_dates[-5:]}"})
        if panel_last_date and last_d and last_d < panel_last_date:
            findings.append({"level": "WARN", "code": f"ETF_LAGGING_{sym}", "msg": f"{sym} ends at {last_d} < panel {panel_last_date}."})
        if rec_fb_dates:
            findings.append(
                {
                    "level": "WARN",
                    "code": f"ETF_UNBACKFILLED_NAV_{sym}",
                    "msg": f"{sym} has {len(rec_fb_dates)} recent day(s) with unit_nav==mkt_close & prem==0 (early crawl?): {rec_fb_dates}",
                }
            )

    status = (
        "FAIL"
        if any(f["level"] == "FAIL" for f in findings)
        else ("WARN" if findings else "PASS")
    )
    return {"status": status, "findings": findings, "etfs": etf_reports}


def check_live_domestic_apis() -> dict[str, Any]:
    """Optional live probe verifying raw units across Tencent, EastMoney, and exchange margin APIs."""
    import akshare as ak
    import requests

    results: dict[str, Any] = {}
    findings: list[dict[str, str]] = []

    # 1. Tencent qt.gtimg.cn across SH Main / SZ Main / ChiNext / STAR / BSE
    try:
        r = requests.get(
            "https://qt.gtimg.cn/q=sh600519,sz000001,sz300750,sh688981,sh688001,bj920000",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=10,
        )
        r.raise_for_status()
        r.encoding = "gbk"
        qt_rows: dict[str, Any] = {}
        for tx, payload in re.findall(r'v_([a-z0-9]+)="(.*?)";', r.text, re.S):
            f = payload.split("~")
            if len(f) < 54 or not f[3]:
                continue
            c = float(f[3])
            v36 = float(f[36] or 0.0)
            amt_wan = float(f[37] or 0.0)
            rat = (amt_wan * 10000.0) / (v36 * c) if (v36 > 0.0 and c > 0.0) else float("nan")
            unit_guess = "SHARES (x1)" if (np.isfinite(rat) and 0.5 < rat < 2.0) else ("LOTS (x100)" if (np.isfinite(rat) and 50 < rat < 200) else "UNKNOWN")
            qt_rows[tx] = {
                "close": c,
                "f36": v36,
                "amt_wan": amt_wan,
                "amt_over_f36_close": round(rat, 4) if np.isfinite(rat) else None,
                "inferred_vol_unit": unit_guess,
                "f38_turn_pct": f[38],
                "f39_pe_ttm": f[39],
                "f44_cmv_yi": f[44],
                "f45_tmv_yi": f[45],
                "f46_pb": f[46],
            }
        results["tencent_qt"] = {"status": "OK", "samples": qt_rows}
    except Exception as exc:
        results["tencent_qt"] = {"status": "FAIL", "error": f"{type(exc).__name__}: {str(exc)[:140]}"}

    # 2. EastMoney spot fallback (check STAR board volume unit & PE column)
    try:
        df_em = ak.stock_zh_a_spot_em()
        sub = df_em[df_em["代码"].astype(str).isin(["600519", "000001", "688981"])]
        em_rows: dict[str, Any] = {}
        for _, r in sub.iterrows():
            c = float(pd.to_numeric(r["最新价"], errors="coerce"))
            v = float(pd.to_numeric(r["成交量"], errors="coerce"))
            a = float(pd.to_numeric(r["成交额"], errors="coerce"))
            rat = a / (v * c) if (v > 0.0 and c > 0.0) else float("nan")
            em_rows[str(r["代码"])] = {
                "close": c,
                "vol": v,
                "amt": a,
                "amt_over_vol_close": round(rat, 4) if np.isfinite(rat) else None,
                "inferred_vol_unit": "SHARES (x1)" if (np.isfinite(rat) and 0.5 < rat < 2.0) else ("LOTS (x100)" if (np.isfinite(rat) and 50 < rat < 200) else "UNKNOWN"),
                "pe_dyn": float(pd.to_numeric(r.get("市盈率-动态"), errors="coerce")),
                "pb": float(pd.to_numeric(r.get("市净率"), errors="coerce")),
            }
        results["eastmoney_spot_em"] = {"status": "OK", "samples": em_rows}
    except Exception as exc:
        results["eastmoney_spot_em"] = {"status": "FAIL", "error": f"{type(exc).__name__}: {str(exc)[:140]}"}

    # 3. Direct exchange margin APIs (SSE / SZSE / BSE / CSDC)
    now_bjt = datetime.now(BJT)
    probe_day = now_bjt - timedelta(days=2)
    while probe_day.weekday() >= 5:
        probe_day -= timedelta(days=1)
    p_str = probe_day.strftime("%Y%m%d")
    s_str = (now_bjt - timedelta(days=14)).strftime("%Y%m%d")
    e_str = now_bjt.strftime("%Y%m%d")

    margin_probes = {
        "stock_margin_sse": lambda: ak.stock_margin_sse(start_date=s_str, end_date=e_str),
        "stock_margin_szse": lambda: ak.stock_margin_szse(date=p_str),
        "stock_margin_bse": lambda: ak.stock_margin_bse(date=p_str),
        "stock_margin_account_info": lambda: ak.stock_margin_account_info(),
    }
    m_out: dict[str, Any] = {}
    for name, fn in margin_probes.items():
        try:
            df = fn()
            if df is not None and not df.empty:
                last_rec = {str(k): str(v) for k, v in df.iloc[-1].to_dict().items()}
                m_out[name] = {"status": "OK", "rows": int(len(df)), "last_row": last_rec}
            else:
                m_out[name] = {"status": "EMPTY", "rows": 0}
        except Exception as exc:
            m_out[name] = {"status": "FAIL", "error": f"{type(exc).__name__}: {str(exc)[:140]}"}
            findings.append({"level": "WARN", "code": f"LIVE_API_{name.upper()}", "msg": f"{name} failed: {type(exc).__name__}"})
    results["margin_apis"] = m_out

    status = "WARN" if findings else "PASS"
    return {"status": status, "findings": findings, "results": results}


def run_full_audit(
    *,
    panel_path: Path = DEFAULT_PANEL_PATH,
    hetero_path: Path = DEFAULT_HETERO_PATH,
    extra_path: Path = DEFAULT_HETERO_EXTRA_PATH,
    etf_dir: Path = DEFAULT_MACRO_ETF_DIR,
    recent_days: int = 60,
    check_live_apis: bool = False,
    report_out: Path | None = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    """Run all read-only integrity checks serially and print a concise diagnostic summary."""
    t0 = time.perf_counter()
    print("=" * 98)
    print(f"MYQUANT READ-ONLY DATA INTEGRITY & UNIT AUDIT (BJT: {datetime.now(BJT).strftime('%Y-%m-%d %H:%M:%S')})")
    print("=" * 98)

    sections: dict[str, Any] = {}
    all_findings: list[dict[str, str]] = []

    print("[1/6] Checking 3-archive structure, calendar alignment, and Inf hygiene...", flush=True)
    sec1 = check_archive_structure(panel_path, hetero_path, extra_path)
    sections["structure"] = sec1
    all_findings.extend(sec1["findings"])
    print(f"      status={sec1['status']} | meta={sec1['meta']}", flush=True)

    panel_last_date = sec1["meta"].get("last_date")
    if sec1["status"] != "FAIL" or (panel_path.exists()):
        print(f"[2/6] Checking OHLCV & turnover units stratified by board (recent={recent_days}d)...", flush=True)
        sec2 = check_price_volume_units_by_board(panel_path, recent_days=recent_days)
        sections["price_volume_by_board"] = sec2
        all_findings.extend(sec2["findings"])
        for bname, info in sec2["boards"].items():
            print(
                f"      board={bname:<7s} (n={info['n_symbols']:4d}) | "
                f"pva hist/rec={_fmt_num(info['pva_hist']['p50'], 3)}/{_fmt_num(info['pva_recent']['p50'], 3)} | "
                f"turn hist/rec={_fmt_num(info['turn_hist']['p50'], 4)}/{_fmt_num(info['turn_recent']['p50'], 4)} | "
                f"100x_hi_days={info['n_days_pva_lt_0_05']} | 100x_lo_days={info['n_days_pva_gt_20']}",
                flush=True,
            )

        print("[3/6] Checking valuation units & yearly qfq-vs-unadjusted per-share drift...", flush=True)
        sec3 = check_valuation_and_adj_consistency(panel_path, extra_path, recent_days=recent_days)
        sections["valuation_and_adj"] = sec3
        all_findings.extend(sec3["findings"])
        for yr, info in sec3["yearly_adj_drift"].items():
            print(
                f"      year={yr} | (val_pb*pit_bvps/qfq_close) p50={_fmt_num(info.get('bp_qfq_over_reported_p50'), 3)} | "
                f"(val_ps*pit_rev/tmv) p50={_fmt_num(info.get('sp_pit_over_reported_p50'), 3)} | "
                f"cmv/(qfq_close*share) p50={_fmt_num(info.get('cmv_over_qfq_close_x_share_p50'), 3)}",
                flush=True,
            )

        print("[4/6] Checking market margin continuity and benchmark indices...", flush=True)
        sec4 = check_margin_and_benchmarks(panel_path)
        sections["margin_and_benchmarks"] = sec4
        all_findings.extend(sec4["findings"])
        m_info = sec4.get("margin", {})
        print(
            f"      status={sec4['status']} | margin_unit={m_info.get('inferred_unit')} | "
            f"med_bal={_fmt_num(m_info.get('median_balance'), 2)} | "
            f"missing={m_info.get('missing_days_total')} | jumps={len(m_info.get('jump_days', []))}",
            flush=True,
        )

        print(f"[5/6] Checking hetero PIT/YJYG/GDHS/LHB scale continuity & staleness (recent={recent_days}d)...", flush=True)
        sec5 = check_hetero_pit_continuity(panel_path, hetero_path, extra_path, recent_days=recent_days)
        sections["hetero_continuity"] = sec5
        all_findings.extend(sec5["findings"])
        print(f"      status={sec5['status']} | fields_checked={len(sec5['fields'])} | issues={len(sec5['findings'])}", flush=True)

    print("[6/6] Checking all 7 domestic macro ETF parquets...", flush=True)
    sec6 = check_macro_etf_parquets(etf_dir, panel_last_date=panel_last_date)
    sections["macro_etfs"] = sec6
    all_findings.extend(sec6["findings"])
    for sym, info in sec6["etfs"].items():
        if not info.get("exists"):
            print(f"      {sym} ({info.get('label')}): MISSING", flush=True)
            continue
        print(
            f"      {sym} ({info['label']:<15s}) | rows={info['rows']:4d} | last={info['last_date']} | "
            f"nav={_fmt_num(info['latest_unit_nav'], 4)} | px={_fmt_num(info['latest_mkt_close'], 4)} | "
            f"prem={_fmt_num(info['latest_premium_pct'], 5)} | rec_zero_prem_fb={len(info['recent_zero_prem_fallback_dates'])}",
            flush=True,
        )

    if check_live_apis:
        print("[LIVE] Probing live domestic endpoints for raw unit verification...", flush=True)
        sec_live = check_live_domestic_apis()
        sections["live_apis"] = sec_live
        all_findings.extend(sec_live["findings"])
        print(f"       status={sec_live['status']}", flush=True)

    n_fail = sum(1 for f in all_findings if f["level"] == "FAIL")
    n_warn = sum(1 for f in all_findings if f["level"] == "WARN")
    overall = "FAIL" if n_fail > 0 else ("WARN" if n_warn > 0 else "PASS")
    elapsed = round(time.perf_counter() - t0, 2)

    print("=" * 98)
    print(f"AUDIT VERDICT: {overall} | FAIL={n_fail} | WARN={n_warn} | elapsed={elapsed}s")
    if all_findings:
        print("-" * 98)
        for f in all_findings:
            print(f"  [{f['level']:<4s}] {f['code']:<28s} | {f['msg']}")
    print("=" * 98)

    report = {
        "audit_bjt": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": elapsed,
        "verdict": overall,
        "fail_count": n_fail,
        "warn_count": n_warn,
        "findings": all_findings,
        "sections": sections,
    }
    if report_out is not None:
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Full JSON report saved -> {report_out}", flush=True)
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Read-only integrity and unit audit for MyQuant A-share archives.")
    p.add_argument("--panel-path", type=Path, default=DEFAULT_PANEL_PATH)
    p.add_argument("--hetero-path", type=Path, default=DEFAULT_HETERO_PATH)
    p.add_argument("--extra-path", type=Path, default=DEFAULT_HETERO_EXTRA_PATH)
    p.add_argument("--etf-dir", type=Path, default=DEFAULT_MACRO_ETF_DIR)
    p.add_argument("--recent-days", type=int, default=60, help="Trailing trading days to compare against history (default: 60).")
    p.add_argument("--check-live-apis", action="store_true", help="Also probe live domestic APIs for raw unit verification.")
    p.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_PATH)
    p.add_argument("--no-save-report", action="store_true", help="Do not write JSON report file.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_full_audit(
        panel_path=args.panel_path,
        hetero_path=args.hetero_path,
        extra_path=args.extra_path,
        etf_dir=args.etf_dir,
        recent_days=args.recent_days,
        check_live_apis=args.check_live_apis,
        report_out=None if args.no_save_report else args.report_out,
    )


if __name__ == "__main__":
    main()
