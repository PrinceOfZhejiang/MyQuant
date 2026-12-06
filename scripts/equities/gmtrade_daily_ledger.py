"""After-close GoldMiner (`gmtrade`) ledger recorder and concise Chinese Feishu reporter.

Designed to run after A-share market close (~15:05-15:30 BJT) via isolated Python 3.10:
  uv run --no-project --python 3.10 --with gmtrade --with pandas --with requests \
      python scripts/equities/gmtrade_daily_ledger.py \
      --ledger-dir /kaggle/working/ledger_data/processed/equities \
      --send-feishu

Persists 3 idempotent CSV ledgers inside the shared Kaggle Private Dataset:
  1. `gmtrade_daily_equity.csv`    : Daily NAV, cash, PnL, return, peak NAV, drawdown, max drawdown.
  2. `gmtrade_daily_positions.csv` : Daily end-of-day holdings snapshot with Chinese names & PnL.
  3. `gmtrade_daily_trades.csv`    : Daily filled executions / orders history.

Sends a clean, jargon-free Chinese interactive card to Feishu so anyone can read daily PnL,
total assets, cash, cumulative PnL, drawdown from peak, and current holdings at a glance.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import pandas as pd

# Allow importing sibling helper modules directly under `uv run --no-project`
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from feishu_notifier import send_feishu_payload
from gmtrade_executor import (
    DEFAULT_ENDPOINT,
    _connect_gmtrade,
    _snapshot_gmtrade_account,
    fetch_live_quotes_tencent,
    gm_to_canonical_symbol,
    update_hold_days_tracker,
)

BJT = timezone(timedelta(hours=8))

EQUITY_LEDGER_FILENAME = "gmtrade_daily_equity.csv"
POSITIONS_LEDGER_FILENAME = "gmtrade_daily_positions.csv"
TRADES_LEDGER_FILENAME = "gmtrade_daily_trades.csv"

EQUITY_COLUMNS: list[str] = [
    "date",
    "initial_capital",
    "nav",
    "available_cash",
    "market_value",
    "position_ratio",
    "daily_pnl",
    "daily_ret",
    "cum_pnl",
    "cum_ret",
    "fpnl",
    "daily_commission",
    "cum_commission",
    "peak_nav",
    "drawdown",
    "max_drawdown",
    "n_positions",
    "n_trades_today",
    "recorded_at_bjt",
]

POSITION_COLUMNS: list[str] = [
    "date",
    "symbol",
    "name",
    "volume",
    "sellable",
    "price",
    "vwap",
    "cost",
    "market_value",
    "weight",
    "fpnl",
    "pnl_pct",
    "hold_days",
]

TRADE_COLUMNS: list[str] = [
    "date",
    "trade_time",
    "order_id",
    "exec_id",
    "symbol",
    "name",
    "side",
    "volume",
    "price",
    "amount",
    "commission",
    "status",
]


def _now_bjt() -> datetime:
    return datetime.now(BJT)


def resolve_ledger_date_bjt(now: datetime | None = None) -> tuple[str, bool]:
    """Resolve the A-share trading session date for an after-close ledger run.

    Rules (BJT):
      - Between 00:00 and 09:14 (prior to next session call auction): attribute to previous weekday.
      - Saturday / Sunday (any time): roll back to Friday.
      - Weekday 09:15 - 14:59 (intraday): keep today's date (never overwrite yesterday's close)
        and return `is_intraday=True` so caller can emit a warning.
      - Weekday >= 15:00 (normal after-close): attribute to today.
    """
    dt = (now or _now_bjt()).astimezone(BJT) if (now and now.tzinfo) else (now or _now_bjt())
    d = dt.date()
    is_intraday = False
    if dt.weekday() >= 5:
        while d.weekday() >= 5:
            d -= timedelta(days=1)
    elif dt.hour < 9 or (dt.hour == 9 and dt.minute < 15):
        d -= timedelta(days=1)
        while d.weekday() >= 5:
            d -= timedelta(days=1)
    elif dt.hour < 15:
        is_intraday = True
    return d.strftime("%Y-%m-%d"), is_intraday


def _fmt_timestamp_bjt(raw_ts: Any) -> str:
    """Normalize gmtrade protobuf/datetime/epoch timestamp into `HH:MM:SS` or ISO string."""
    if raw_ts is None or raw_ts == "":
        return ""
    if isinstance(raw_ts, datetime):
        dt = raw_ts.astimezone(BJT) if raw_ts.tzinfo else raw_ts
        return dt.strftime("%H:%M:%S")
    # Protobuf Timestamp object (`seconds` / `nanos`)
    sec = getattr(raw_ts, "seconds", None)
    if sec is not None:
        try:
            s_val = int(sec)
            if s_val > 0:
                return datetime.fromtimestamp(s_val, tz=BJT).strftime("%H:%M:%S")
        except Exception:
            pass
    s = str(raw_ts).strip()
    if not s:
        return ""
    try:
        dt_p = pd.to_datetime(s, errors="coerce")
        if pd.notna(dt_p):
            return dt_p.strftime("%H:%M:%S")
    except Exception:
        pass
    return s[:19]


def _side_label(raw_side: Any) -> str:
    try:
        v = int(raw_side)
        if v == 1:
            return "BUY"
        if v == 2:
            return "SELL"
    except Exception:
        pass
    s = str(raw_side or "").strip().upper()
    if "BUY" in s:
        return "BUY"
    if "SELL" in s:
        return "SELL"
    return s or "UNKNOWN"


def _extract_gmtrade_trades(
    gmt: Any,
    account_id: str,
    as_of_date: str,
) -> list[dict[str, Any]]:
    """Query intraday filled executions (falling back to filled orders if reports are empty)."""
    trades: list[dict[str, Any]] = []
    exec_trade_code = int(getattr(gmt, "ExecType_Trade", 15))

    raw_execs: list[Any] = []
    try:
        raw_execs = list(
            (gmt.get_execution_reports(account=account_id) if account_id else gmt.get_execution_reports()) or []
        )
    except Exception as exc:
        print(f"[WARN] gmtrade.get_execution_reports() failed: {exc}", flush=True)

    for er in raw_execs:
        exec_type = int(getattr(er, "exec_type", exec_trade_code) or 0)
        vol = int(round(float(getattr(er, "volume", 0) or 0)))
        if vol <= 0 or (exec_type not in (0, exec_trade_code)):
            continue
        sym = gm_to_canonical_symbol(str(getattr(er, "symbol", "")))
        px = float(getattr(er, "price", 0.0) or 0.0)
        amt = float(getattr(er, "amount", 0.0) or 0.0)
        if amt <= 0.0 and px > 0.0:
            amt = vol * px
        comm = float(getattr(er, "commission", 0.0) or 0.0)
        trades.append(
            {
                "date": as_of_date,
                "trade_time": _fmt_timestamp_bjt(getattr(er, "created_at", None)),
                "order_id": str(getattr(er, "order_id", "") or getattr(er, "cl_ord_id", "")),
                "exec_id": str(getattr(er, "exec_id", "") or ""),
                "symbol": sym,
                "name": "",
                "side": _side_label(getattr(er, "side", "")),
                "volume": vol,
                "price": round(px, 4),
                "amount": round(amt, 2),
                "commission": round(comm, 2),
                "status": "FILLED",
            }
        )

    if trades:
        return trades

    # Fallback: read filled orders if broker cleared execution reports
    raw_orders: list[Any] = []
    try:
        raw_orders = list((gmt.get_orders(account=account_id) if account_id else gmt.get_orders()) or [])
    except Exception as exc:
        print(f"[WARN] gmtrade.get_orders() failed: {exc}", flush=True)

    for od in raw_orders:
        filled_vol = int(round(float(getattr(od, "filled_volume", 0) or 0)))
        if filled_vol <= 0:
            continue
        sym = gm_to_canonical_symbol(str(getattr(od, "symbol", "")))
        vwap = float(getattr(od, "filled_vwap", 0.0) or getattr(od, "price", 0.0) or 0.0)
        amt = float(getattr(od, "filled_amount", 0.0) or 0.0)
        if amt <= 0.0 and vwap > 0.0:
            amt = filled_vol * vwap
        comm = float(getattr(od, "filled_commission", 0.0) or 0.0)
        oid = str(getattr(od, "order_id", "") or getattr(od, "cl_ord_id", ""))
        trades.append(
            {
                "date": as_of_date,
                "trade_time": _fmt_timestamp_bjt(getattr(od, "updated_at", None) or getattr(od, "created_at", None)),
                "order_id": oid,
                "exec_id": oid,
                "symbol": sym,
                "name": "",
                "side": _side_label(getattr(od, "side", "")),
                "volume": filled_vol,
                "price": round(vwap, 4),
                "amount": round(amt, 2),
                "commission": round(comm, 2),
                "status": "FILLED",
            }
        )
    return trades


def _fetch_cash_initial_capital(gmt: Any, account_id: str, cash_info: dict[str, float], default_capital: float) -> float:
    """Resolve account initial capital from gmtrade `cum_inout` or `nav - pnl`."""
    try:
        cash_obj = gmt.get_cash(account=account_id) if account_id else gmt.get_cash()
        if isinstance(cash_obj, list):
            cash_obj = cash_obj[0] if cash_obj else None
        if cash_obj is not None:
            cum_inout = float(getattr(cash_obj, "cum_inout", 0.0) or 0.0)
            if math.isfinite(cum_inout) and cum_inout > 0.0:
                return cum_inout
    except Exception:
        pass
    nav = float(cash_info.get("nav", 0.0))
    pnl = float(cash_info.get("pnl", 0.0))
    inferred = nav - pnl
    if math.isfinite(inferred) and inferred > 0.0:
        return round(inferred, 2)
    return float(default_capital)


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.csv")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)


def _read_csv_safe(path: Path, columns: list[str]) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=columns)
    try:
        df = pd.read_csv(path, dtype={"date": str, "symbol": str, "order_id": str, "exec_id": str})
        if df.empty:
            return pd.DataFrame(columns=columns)
        for col in columns:
            if col not in df.columns:
                df[col] = None
        return df[columns].copy()
    except Exception as exc:
        print(f"[WARN] Could not read existing ledger {path}: {exc}", flush=True)
        return pd.DataFrame(columns=columns)


def reset_paper_trading_ledgers(
    ledger_dir: Path,
    hold_days_json: Path | None = None,
) -> list[str]:
    """Delete prior paper-trading CSV ledgers and reset hold_days JSON for a clean Day-1 restart."""
    removed: list[str] = []
    for fname in (EQUITY_LEDGER_FILENAME, POSITIONS_LEDGER_FILENAME, TRADES_LEDGER_FILENAME):
        p = ledger_dir / fname
        if p.exists():
            p.unlink()
            removed.append(fname)
    if hold_days_json is not None:
        hold_days_json.parent.mkdir(parents=True, exist_ok=True)
        hold_days_json.write_text(
            json.dumps({"last_date": "", "hold_days": {}}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    return removed


def update_daily_ledgers(
    ledger_dir: Path,
    as_of_date: str,
    cash_info: dict[str, float],
    positions_map: dict[str, dict[str, float]],
    trades_today: list[dict[str, Any]],
    *,
    symbol_names: dict[str, str] | None = None,
    hold_days_map: dict[str, int] | None = None,
    initial_capital: float = 1_000_000.0,
    recorded_at_bjt: str | None = None,
    prune_future_dates: bool = False,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Idempotently upsert today's equity, positions, and trades into 3 CSV ledgers.

    Returns `(today_summary, equity_df, today_positions_df, today_trades_df)`.
    """
    names = symbol_names or {}
    hd_map = hold_days_map or {}
    rec_ts = recorded_at_bjt or _now_bjt().strftime("%Y-%m-%d %H:%M:%S")

    nav = float(cash_info.get("nav", 0.0) or 0.0)
    avail = float(cash_info.get("available", 0.0) or 0.0)
    cum_comm = float(cash_info.get("cum_commission", 0.0) or 0.0)
    acct_fpnl = float(cash_info.get("fpnl", 0.0) or 0.0)

    # 1. Build today's positions table
    pos_rows: list[dict[str, Any]] = []
    tot_mv = 0.0
    tot_pos_fpnl = 0.0
    for sym, p in sorted(positions_map.items()):
        vol = int(round(float(p.get("volume", 0) or 0)))
        if vol <= 0:
            continue
        sellable = int(round(float(p.get("sellable", vol) or 0)))
        px = float(p.get("price", 0.0) or 0.0)
        vwap = float(p.get("vwap", 0.0) or 0.0)
        mv = float(p.get("market_value", 0.0) or 0.0)
        if mv <= 0.0 and px > 0.0:
            mv = vol * px
        cost = vwap * vol if vwap > 0.0 else float(p.get("cost", 0.0) or 0.0)
        fpnl = float(p.get("fpnl", 0.0) or 0.0)
        if fpnl == 0.0 and cost > 0.0 and mv > 0.0:
            fpnl = mv - cost
        pnl_pct = (fpnl / cost) if cost > 0.0 else 0.0
        w = (mv / nav) if nav > 0.0 else 0.0
        tot_mv += mv
        tot_pos_fpnl += fpnl
        pos_rows.append(
            {
                "date": as_of_date,
                "symbol": sym,
                "name": str(names.get(sym, "")).strip(),
                "volume": vol,
                "sellable": sellable,
                "price": round(px, 4),
                "vwap": round(vwap, 4),
                "cost": round(cost, 2),
                "market_value": round(mv, 2),
                "weight": round(w, 6),
                "fpnl": round(fpnl, 2),
                "pnl_pct": round(pnl_pct, 6),
                "hold_days": int(hd_map.get(sym, 1)),
            }
        )

    today_pos_df = pd.DataFrame(pos_rows, columns=POSITION_COLUMNS)
    if not today_pos_df.empty:
        today_pos_df = today_pos_df.sort_values("market_value", ascending=False).reset_index(drop=True)

    # 2. Build today's trades table (enrich with Chinese names)
    trade_rows: list[dict[str, Any]] = []
    for tr in trades_today:
        sym = str(tr.get("symbol", "")).strip()
        row_t = dict(tr)
        row_t["date"] = as_of_date
        row_t["name"] = str(tr.get("name") or names.get(sym, "")).strip()
        trade_rows.append({col: row_t.get(col, "") for col in TRADE_COLUMNS})
    today_trades_df = pd.DataFrame(trade_rows, columns=TRADE_COLUMNS)

    # 3. Upsert equity ledger & recompute exact causal returns / peak NAV / drawdowns
    eq_path = ledger_dir / EQUITY_LEDGER_FILENAME
    old_eq = _read_csv_safe(eq_path, EQUITY_COLUMNS)
    if not old_eq.empty:
        old_eq["date"] = old_eq["date"].astype(str).str.strip()
        keep_mask = (old_eq["date"] < as_of_date) if prune_future_dates else (old_eq["date"] != as_of_date)
        old_eq = old_eq[keep_mask].copy()

    # Preserve initial capital from earliest historical record if present
    eff_init_cap = float(initial_capital)
    if not old_eq.empty:
        prev_caps = pd.to_numeric(old_eq["initial_capital"], errors="coerce").dropna()
        if not prev_caps.empty and float(prev_caps.iloc[0]) > 0.0:
            eff_init_cap = float(prev_caps.iloc[0])

    eff_fpnl = acct_fpnl if acct_fpnl != 0.0 else tot_pos_fpnl
    pos_ratio = (tot_mv / nav) if nav > 0.0 else 0.0
    cum_pnl = nav - eff_init_cap
    cum_ret = (cum_pnl / eff_init_cap) if eff_init_cap > 0.0 else 0.0

    new_row = {
        "date": as_of_date,
        "initial_capital": round(eff_init_cap, 2),
        "nav": round(nav, 2),
        "available_cash": round(avail, 2),
        "market_value": round(tot_mv, 2),
        "position_ratio": round(pos_ratio, 6),
        "daily_pnl": 0.0,
        "daily_ret": 0.0,
        "cum_pnl": round(cum_pnl, 2),
        "cum_ret": round(cum_ret, 6),
        "fpnl": round(eff_fpnl, 2),
        "daily_commission": 0.0,
        "cum_commission": round(cum_comm, 2),
        "peak_nav": round(max(eff_init_cap, nav), 2),
        "drawdown": 0.0,
        "max_drawdown": 0.0,
        "n_positions": int(len(today_pos_df)),
        "n_trades_today": int(len(today_trades_df)),
        "recorded_at_bjt": rec_ts,
    }
    eq_df = pd.concat([old_eq, pd.DataFrame([new_row], columns=EQUITY_COLUMNS)], ignore_index=True)
    eq_df["date"] = eq_df["date"].astype(str).str.strip()
    eq_df = eq_df.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)

    # Recompute exact sequential daily PnL, daily return, daily fee, peak NAV, drawdown, and max drawdown
    running_peak = eff_init_cap
    running_mdd = 0.0
    prev_nav_v: float | None = None
    prev_comm_v: float | None = None
    for idx in range(len(eq_df)):
        cur_nav = float(pd.to_numeric(eq_df.at[idx, "nav"], errors="coerce") or 0.0)
        cur_comm = float(pd.to_numeric(eq_df.at[idx, "cum_commission"], errors="coerce") or 0.0)
        base_nav = prev_nav_v if (prev_nav_v is not None and prev_nav_v > 0.0) else eff_init_cap
        d_pnl = cur_nav - base_nav
        d_ret = (d_pnl / base_nav) if base_nav > 0.0 else 0.0
        d_comm = max(0.0, cur_comm - prev_comm_v) if prev_comm_v is not None else cur_comm

        running_peak = max(running_peak, cur_nav)
        dd = (cur_nav / running_peak - 1.0) if running_peak > 0.0 else 0.0
        running_mdd = min(running_mdd, dd)

        eq_df.at[idx, "initial_capital"] = round(eff_init_cap, 2)
        eq_df.at[idx, "daily_pnl"] = round(d_pnl, 2)
        eq_df.at[idx, "daily_ret"] = round(d_ret, 6)
        eq_df.at[idx, "cum_pnl"] = round(cur_nav - eff_init_cap, 2)
        eq_df.at[idx, "cum_ret"] = round((cur_nav - eff_init_cap) / eff_init_cap, 6) if eff_init_cap > 0.0 else 0.0
        eq_df.at[idx, "daily_commission"] = round(d_comm, 2)
        eq_df.at[idx, "peak_nav"] = round(running_peak, 2)
        eq_df.at[idx, "drawdown"] = round(dd, 6)
        eq_df.at[idx, "max_drawdown"] = round(running_mdd, 6)

        prev_nav_v = cur_nav
        prev_comm_v = cur_comm

    _atomic_write_csv(eq_df, eq_path)

    # 4. Upsert positions history ledger (replace rows for `as_of_date`)
    pos_path = ledger_dir / POSITIONS_LEDGER_FILENAME
    old_pos = _read_csv_safe(pos_path, POSITION_COLUMNS)
    if not old_pos.empty:
        old_pos["date"] = old_pos["date"].astype(str).str.strip()
        keep_p = (old_pos["date"] < as_of_date) if prune_future_dates else (old_pos["date"] != as_of_date)
        old_pos = old_pos[keep_p].copy()
    merged_pos = pd.concat([old_pos, today_pos_df], ignore_index=True)
    if not merged_pos.empty:
        merged_pos = merged_pos.sort_values(["date", "market_value"], ascending=[True, False]).reset_index(drop=True)
    _atomic_write_csv(merged_pos, pos_path)

    # 5. Upsert trades history ledger (replace rows for `as_of_date`)
    tr_path = ledger_dir / TRADES_LEDGER_FILENAME
    old_tr = _read_csv_safe(tr_path, TRADE_COLUMNS)
    if not old_tr.empty:
        old_tr["date"] = old_tr["date"].astype(str).str.strip()
        keep_t = (old_tr["date"] < as_of_date) if prune_future_dates else (old_tr["date"] != as_of_date)
        old_tr = old_tr[keep_t].copy()
    merged_tr = pd.concat([old_tr, today_trades_df], ignore_index=True)
    if not merged_tr.empty:
        merged_tr = merged_tr.sort_values(["date", "trade_time", "order_id"]).reset_index(drop=True)
    _atomic_write_csv(merged_tr, tr_path)

    today_row = eq_df.loc[eq_df["date"] == as_of_date].iloc[-1].to_dict()
    today_row["total_days_recorded"] = int((eq_df["date"] <= as_of_date).sum())
    return today_row, eq_df, today_pos_df, today_trades_df


def _fmt_wan(val: float) -> str:
    """Format RMB amount into plain Chinese Wan Yuan when >= 10,000 RMB."""
    if abs(val) >= 10_000.0:
        return f"{val / 10_000.0:,.2f} 万元"
    return f"{val:,.2f} 元"


def _fmt_signed_rmb(val: float) -> str:
    clean = 0.0 if abs(val) < 0.005 else val
    sign = "+" if clean > 0.0 else ""
    return f"{sign}{clean:,.2f} 元"


def _fmt_signed_pct(val: float) -> str:
    clean = 0.0 if abs(val) < 5e-5 else val
    sign = "+" if clean > 0.0 else ""
    return f"{sign}{clean * 100.0:.2f}%"


def build_chinese_after_close_card(
    today_summary: dict[str, Any],
    today_positions: pd.DataFrame,
    today_trades: pd.DataFrame,
) -> dict[str, Any]:
    """Build a concise, jargon-free Chinese Feishu card (red for daily gain, green for daily loss)."""
    as_of = str(today_summary.get("date", "N/A"))
    nav = float(today_summary.get("nav", 0.0) or 0.0)
    avail = float(today_summary.get("available_cash", 0.0) or 0.0)
    mv = float(today_summary.get("market_value", 0.0) or 0.0)
    pos_r = float(today_summary.get("position_ratio", 0.0) or 0.0)
    d_pnl = float(today_summary.get("daily_pnl", 0.0) or 0.0)
    d_ret = float(today_summary.get("daily_ret", 0.0) or 0.0)
    c_pnl = float(today_summary.get("cum_pnl", 0.0) or 0.0)
    c_ret = float(today_summary.get("cum_ret", 0.0) or 0.0)
    fpnl = float(today_summary.get("fpnl", 0.0) or 0.0)
    c_comm = float(today_summary.get("cum_commission", 0.0) or 0.0)
    peak_nav = float(today_summary.get("peak_nav", nav) or nav)
    dd = float(today_summary.get("drawdown", 0.0) or 0.0)
    mdd = float(today_summary.get("max_drawdown", 0.0) or 0.0)
    dd = 0.0 if abs(dd) < 5e-5 else dd
    mdd = 0.0 if abs(mdd) < 5e-5 else mdd
    n_days = int(today_summary.get("total_days_recorded", 1) or 1)
    rec_ts = str(today_summary.get("recorded_at_bjt") or _now_bjt().strftime("%Y-%m-%d %H:%M:%S"))

    # A-share convention: red for gain, green for loss, blue for flat
    if d_pnl > 0.01:
        card_color = "red"
        mood_tag = "今日盈利"
    elif d_pnl < -0.01:
        card_color = "green"
        mood_tag = "今日小亏" if d_ret > -0.015 else "今日回撤"
    else:
        card_color = "blue"
        mood_tag = "今日持平"

    overview_lines = [
        f"**今日盈亏**：**{_fmt_signed_rmb(d_pnl)}** ({_fmt_signed_pct(d_ret)})",
        f"**目前总资产**：**{_fmt_wan(nav)}** ({nav:,.2f} 元)",
        f"**资金分配**：持仓市值 {_fmt_wan(mv)} (仓位 {pos_r * 100.0:.1f}%) | 可用资金 {_fmt_wan(avail)}",
        f"**历史累计盈亏**：{_fmt_signed_rmb(c_pnl)} ({_fmt_signed_pct(c_ret)}) | 持仓浮盈 {_fmt_signed_rmb(fpnl)}",
        f"**最高点回撤**：当前 **{dd * 100.0:.2f}%** (历史最高 {_fmt_wan(peak_nav)} | 历史最大回撤 {mdd * 100.0:.2f}%)",
        f"**累计手续费**：{c_comm:,.2f} 元 | 已连续记录 {n_days} 个交易日",
    ]

    elements: list[dict[str, Any]] = [
        {"tag": "markdown", "content": "\n".join(overview_lines)},
        {"tag": "hr"},
    ]

    if today_positions is not None and not today_positions.empty:
        pos_lines = [f"**当前持仓 ({len(today_positions)} 只)**："]
        for _, r in today_positions.head(50).iterrows():
            sym = str(r.get("symbol", "")).strip()
            nm = str(r.get("name", "")).strip()
            label = f"{sym} **{nm}**" if nm else f"**{sym}**"
            p_mv = float(r.get("market_value", 0.0) or 0.0)
            p_w = float(r.get("weight", 0.0) or 0.0) * 100.0
            p_fp = float(r.get("fpnl", 0.0) or 0.0)
            p_pct = float(r.get("pnl_pct", 0.0) or 0.0)
            pos_lines.append(
                f"- {label}：{_fmt_wan(p_mv)} (占 {p_w:.1f}%) | 盈亏 {_fmt_signed_rmb(p_fp)} ({_fmt_signed_pct(p_pct)})"
            )
        elements.append({"tag": "markdown", "content": "\n".join(pos_lines)})
    else:
        elements.append({"tag": "markdown", "content": "**当前持仓**：空仓 (100% 现金)"})

    elements.append({"tag": "hr"})
    if today_trades is not None and not today_trades.empty:
        grouped: dict[tuple[str, str], dict[str, Any]] = {}
        for _, r in today_trades.iterrows():
            side_u = str(r.get("side", "")).strip().upper()
            sym = str(r.get("symbol", "")).strip()
            if not sym:
                continue
            key = (side_u, sym)
            nm = str(r.get("name", "")).strip()
            vol = int(round(float(r.get("volume", 0) or 0)))
            amt = float(r.get("amount", 0.0) or 0.0)
            entry = grouped.get(key)
            if entry is None:
                grouped[key] = {"side": side_u, "symbol": sym, "name": nm, "volume": vol, "amount": amt}
            else:
                entry["volume"] += vol
                entry["amount"] += amt
                if (not entry["name"]) and nm:
                    entry["name"] = nm

        agg_rows = sorted(
            grouped.values(),
            key=lambda x: (0 if x["side"] == "SELL" else 1, -float(x["amount"]), x["symbol"]),
        )
        n_buy_syms = sum(1 for x in agg_rows if x["side"] == "BUY")
        n_sell_syms = sum(1 for x in agg_rows if x["side"] == "SELL")
        tr_lines = [f"**今日买卖成交 (买入 {n_buy_syms} 只 / 卖出 {n_sell_syms} 只)**："]
        for item in agg_rows[:50]:
            side_cn = "买入" if item["side"] == "BUY" else "卖出"
            sym = item["symbol"]
            nm = item["name"]
            lbl = f"{sym} {nm}" if nm else sym
            vol = int(item["volume"])
            amt = float(item["amount"])
            avg_px = (amt / vol) if vol > 0 else 0.0
            px_str = f"，均价 {avg_px:.3f} 元" if avg_px > 0.0 else ""
            tr_lines.append(f"- {side_cn} {lbl}：{vol:,} 股{px_str} ({_fmt_wan(amt)})")
        if len(agg_rows) > 50:
            tr_lines.append(f"- 其余 {len(agg_rows) - 50} 只标的明细已完整存入台账")
        elements.append({"tag": "markdown", "content": "\n".join(tr_lines)})
    else:
        elements.append({"tag": "markdown", "content": "**今日买卖成交**：今日无买卖成交"})

    elements.append(
        {
            "tag": "note",
            "elements": [{"tag": "plain_text", "content": f"完整账本已保存至共享数据集 | 记录时间 {rec_ts}"}],
        }
    )

    return {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {
                "title": {"tag": "plain_text", "content": f"模拟盘收盘日报 | {as_of} ({mood_tag})"},
                "template": card_color,
            },
            "elements": elements,
        },
    }


def run_after_close_ledger(
    *,
    ledger_dir: Path,
    token: str,
    account_id: str,
    endpoint: str = DEFAULT_ENDPOINT,
    hold_days_json: Path | None = None,
    as_of_date: str | None = None,
    initial_capital: float = 1_000_000.0,
    send_feishu: bool = False,
    feishu_webhook_url: str = "",
    feishu_webhook_secret: str = "",
    summary_out: Path | None = None,
    dry_run_feishu: bool = False,
    restart: bool = False,
) -> dict[str, Any]:
    """Connect to gmtrade, record daily ledgers, and optionally push Chinese report card to Feishu."""
    now_dt = _now_bjt()
    if as_of_date:
        date_str = str(as_of_date).strip()
        is_intraday = False
    else:
        date_str, is_intraday = resolve_ledger_date_bjt(now_dt)
    if is_intraday:
        print(
            f"[WARN] Running ledger during intraday hours ({now_dt.strftime('%H:%M:%S')} BJT); "
            f"recording under {date_str} (re-run after 15:05 BJT to overwrite with settled close).",
            flush=True,
        )
    rec_ts = now_dt.strftime("%Y-%m-%d %H:%M:%S")

    if restart:
        removed = reset_paper_trading_ledgers(ledger_dir, hold_days_json)
        print(
            f"[LEDGER RESTART] Cleared prior paper-trading ledgers (removed={removed}, hold_days reset); "
            f"recording {date_str} as Day 1.",
            flush=True,
        )

    gmt = _connect_gmtrade(token, account_id, endpoint)
    cash_info, pos_map = _snapshot_gmtrade_account(gmt, account_id)
    trades_today = _extract_gmtrade_trades(gmt, account_id, date_str)
    init_cap = _fetch_cash_initial_capital(gmt, account_id, cash_info, initial_capital)

    # Fetch Chinese names & fresh close prices for all held and traded symbols via Tencent quotes
    all_syms = sorted(set(pos_map.keys()) | {str(t.get("symbol", "")) for t in trades_today if t.get("symbol")})
    quotes = fetch_live_quotes_tencent(all_syms) if all_syms else {}
    sym_names = {s: str(q.get("name", "")).strip() for s, q in quotes.items() if q.get("name")}
    for sym, p in pos_map.items():
        if p.get("price", 0.0) <= 0.0 and sym in quotes:
            q_px = float(quotes[sym].get("last", 0.0) or 0.0)
            if math.isfinite(q_px) and q_px > 0.0:
                p["price"] = q_px
                p["market_value"] = float(p.get("volume", 0.0)) * q_px

    # Optionally load & update persistent hold_days tracker
    hold_days_map: dict[str, int] = {}
    if hold_days_json is not None:
        prev_hd: dict[str, Any] | None = None
        if hold_days_json.exists():
            try:
                prev_hd = json.loads(hold_days_json.read_text(encoding="utf-8"))
            except Exception:
                prev_hd = None
        updated_hd = update_hold_days_tracker(prev_hd, list(pos_map.keys()), date_str)
        hold_days_map = updated_hd["hold_days"]
        hold_days_json.parent.mkdir(parents=True, exist_ok=True)
        hold_days_json.write_text(json.dumps(updated_hd, indent=2, ensure_ascii=False), encoding="utf-8")

    today_summary, eq_df, today_pos_df, today_trades_df = update_daily_ledgers(
        ledger_dir=ledger_dir,
        as_of_date=date_str,
        cash_info=cash_info,
        positions_map=pos_map,
        trades_today=trades_today,
        symbol_names=sym_names,
        hold_days_map=hold_days_map,
        initial_capital=init_cap,
        recorded_at_bjt=rec_ts,
        prune_future_dates=not bool(as_of_date),
    )

    print(
        f"[LEDGER OK] date={date_str} | NAV={today_summary['nav']:,.2f} | "
        f"daily_pnl={today_summary['daily_pnl']:+,.2f} ({today_summary['daily_ret'] * 100:+.2f}%) | "
        f"cum_pnl={today_summary['cum_pnl']:+,.2f} ({today_summary['cum_ret'] * 100:+.2f}%) | "
        f"dd={today_summary['drawdown'] * 100:.2f}% (mdd={today_summary['max_drawdown'] * 100:.2f}%) | "
        f"pos={len(today_pos_df)} | trades={len(today_trades_df)}",
        flush=True,
    )

    card_payload = build_chinese_after_close_card(today_summary, today_pos_df, today_trades_df)
    if dry_run_feishu:
        print(json.dumps(card_payload, indent=2, ensure_ascii=False), flush=True)
    elif send_feishu:
        if feishu_webhook_url.strip():
            res = send_feishu_payload(feishu_webhook_url, card_payload, secret=feishu_webhook_secret)
            print(f"[FEISHU] After-close report delivered: {res}", flush=True)
        else:
            print("[WARN] --send-feishu requested but FEISHU_WEBHOOK_URL is empty; skipped.", flush=True)

    result = {
        "today_summary": today_summary,
        "equity_ledger_path": str(ledger_dir / EQUITY_LEDGER_FILENAME),
        "positions_ledger_path": str(ledger_dir / POSITIONS_LEDGER_FILENAME),
        "trades_ledger_path": str(ledger_dir / TRADES_LEDGER_FILENAME),
        "total_recorded_days": int(len(eq_df)),
        "feishu_card_title": card_payload["card"]["header"]["title"]["content"],
    }
    if summary_out is not None:
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        summary_out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Record after-close gmtrade ledgers and send Chinese Feishu report.")
    p.add_argument("--ledger-dir", type=Path, required=True, help="Directory storing the 3 persistent CSV ledgers.")
    p.add_argument("--hold-days-json", type=Path, default=None, help="Optional gmtrade_hold_days.json path.")
    p.add_argument("--as-of-date", default=None, help="Override trading date YYYY-MM-DD (default: today BJT).")
    p.add_argument("--initial-capital", type=float, default=1_000_000.0)
    p.add_argument("--token", default=os.environ.get("GMTRADE_TOKEN", ""))
    p.add_argument("--account-id", default=os.environ.get("GMTRADE_ACCOUNT_ID", ""))
    p.add_argument("--endpoint", default=os.environ.get("GMTRADE_ENDPOINT", DEFAULT_ENDPOINT))
    p.add_argument("--send-feishu", action="store_true", help="Send concise Chinese report card to Feishu webhook.")
    p.add_argument("--dry-run-feishu", action="store_true", help="Print Feishu card JSON without sending.")
    p.add_argument("--feishu-webhook-url", default=os.environ.get("FEISHU_WEBHOOK_URL", ""))
    p.add_argument("--feishu-webhook-secret", default=os.environ.get("FEISHU_WEBHOOK_SECRET", ""))
    p.add_argument("--summary-out", type=Path, default=None, help="Optional output path for JSON summary.")
    p.add_argument(
        "--restart",
        action="store_true",
        help="Clear all prior paper-trading CSV ledgers and hold_days JSON, recording today as Day 1.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_after_close_ledger(
        ledger_dir=args.ledger_dir,
        token=args.token,
        account_id=args.account_id,
        endpoint=args.endpoint,
        hold_days_json=args.hold_days_json,
        as_of_date=args.as_of_date,
        initial_capital=args.initial_capital,
        send_feishu=args.send_feishu,
        feishu_webhook_url=args.feishu_webhook_url,
        feishu_webhook_secret=args.feishu_webhook_secret,
        summary_out=args.summary_out,
        dry_run_feishu=args.dry_run_feishu,
        restart=args.restart,
    )


if __name__ == "__main__":
    main()
