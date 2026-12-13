"""Automated MyQuant execution bridge for GoldMiner (`gmtrade`) cloud paper trading.

Connects directly to GoldMiner's official cloud simulation server (`api.myquant.cn:9000`)
without requiring any desktop terminal:
1. `--check-connection`: Verify credentials and print live cash/positions.
2. `--export-state <csv>`: Pull real settled positions, NAV, and available cash, update
   persistent `hold_days`, and write `current_account_state.csv` for `generate_daily_signals.py`.
3. `--execute-csv <latest_target_weights.csv>`: Plan and execute sell-before-buy rebalance
   orders using live Tencent quotes, exact tick-size rounding (0.01 stock / 0.001 ETF),
   100-share Main/ChiNext and 200-share STAR board lot sizing, limit-up/limit-down
   protection, and dynamic drift buffer resolution.

Note: PyPI `gmtrade 3.0.6` ships wheels for Python 3.6-3.10. Run on Python 3.13 hosts via:
  uv run --python 3.10 --with gmtrade --with pandas --with requests \
      python scripts/equities/gmtrade_executor.py ...
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any

import pandas as pd
import requests

BJT = timezone(timedelta(hours=8))
DEFAULT_ENDPOINT = "api.myquant.cn:9000"


def canonical_to_gm_symbol(symbol: str) -> str:
    """Convert canonical symbol (`600519.SH`, `000001.SZ`) to gmtrade format (`SHSE.600519`)."""
    s = str(symbol).strip().upper()
    if s.startswith(("SHSE.", "SZSE.")):
        return s
    if "." not in s:
        raise ValueError(f"Invalid canonical symbol without exchange suffix: {symbol!r}")
    code, mkt = s.split(".", 1)
    prefix = {"SH": "SHSE", "SZ": "SZSE"}.get(mkt)
    if prefix is None:
        raise ValueError(f"Unsupported exchange for gmtrade (only SH/SZ supported): {symbol!r}")
    return f"{prefix}.{code}"


def gm_to_canonical_symbol(gm_symbol: str) -> str:
    """Convert gmtrade symbol (`SHSE.600519`, `SZSE.000001`) to canonical format (`600519.SH`)."""
    s = str(gm_symbol).strip().upper()
    if s.endswith((".SH", ".SZ")):
        return s
    if "." not in s:
        return s
    prefix, code = s.split(".", 1)
    suffix = {"SHSE": "SH", "SZSE": "SZ"}.get(prefix)
    return f"{code}.{suffix}" if suffix else s


def is_etf_symbol(symbol: str) -> bool:
    """Return True for Shanghai/Shenzhen exchange-traded funds (0.001 RMB tick size)."""
    code = gm_to_canonical_symbol(symbol).split(".")[0]
    return code.startswith(("51", "56", "58", "15", "16"))


def is_star_board_symbol(symbol: str) -> bool:
    """Return True for SSE STAR Market stocks (`688xxx` / `689xxx`, 200-share minimum lot)."""
    code = gm_to_canonical_symbol(symbol).split(".")[0]
    return code.startswith(("688", "689"))


def round_order_volume(
    raw_shares: float,
    symbol: str,
    *,
    is_full_exit: bool = False,
) -> int:
    """Round raw order shares using A-share Main/ChiNext (100x) and STAR (200+1x) rules."""
    if not math.isfinite(raw_shares) or raw_shares <= 0.0:
        return 0
    if is_full_exit:
        return max(0, int(round(raw_shares)))
    if not is_etf_symbol(symbol) and is_star_board_symbol(symbol):
        qty = int(math.floor(raw_shares + 1e-9))
        return qty if qty >= 200 else 0
    qty = int(math.floor((raw_shares + 1e-9) / 100.0)) * 100
    return qty if qty >= 100 else 0


def resolve_drift_buffer(
    target_csv: Path,
    explicit_buffer: float | None = None,
    *,
    default_buffer: float = 0.020,
) -> float:
    """Resolve rebalance drift buffer from override or sibling `latest_signal_summary.json`."""
    if explicit_buffer is not None:
        return float(explicit_buffer)
    summary_path = target_csv.parent / "latest_signal_summary.json"
    if summary_path.exists():
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            val = payload.get("recommended_drift_buffer")
            if val is not None and math.isfinite(float(val)) and float(val) >= 0.0:
                return float(val)
        except Exception:
            pass
    return float(default_buffer)


def round_to_tick(price: float, symbol: str, *, mode: str = "nearest") -> float:
    """Round order price to exchange tick size (0.001 for ETFs, 0.01 for A-share equities)."""
    tick = 0.001 if is_etf_symbol(symbol) else 0.01
    digits = 3 if is_etf_symbol(symbol) else 2
    if price <= 0.0 or not math.isfinite(price):
        return 0.0
    scaled = price / tick
    if mode == "down":
        val = math.floor(scaled + 1e-9) * tick
    elif mode == "up":
        val = math.ceil(scaled - 1e-9) * tick
    else:
        val = round(scaled) * tick
    return round(max(tick, val), digits)


def update_hold_days_tracker(
    prev_state: dict[str, Any] | None,
    current_symbols: list[str] | set[str],
    as_of_date: str,
) -> dict[str, Any]:
    """Update persistent trading-day `hold_days` map idempotently for `as_of_date`."""
    state = prev_state or {}
    last_date = str(state.get("last_date", "")).strip()
    prev_days = {str(k).strip(): max(1, int(v)) for k, v in (state.get("hold_days") or {}).items()}

    cur_set = sorted({str(s).strip() for s in current_symbols if str(s).strip() and str(s).strip().upper() != "CASH"})
    is_new_day = bool(last_date and as_of_date > last_date)

    new_days: dict[str, int] = {}
    for sym in cur_set:
        if sym in prev_days:
            new_days[sym] = prev_days[sym] + (1 if is_new_day else 0)
        else:
            new_days[sym] = 1

    return {
        "last_date": as_of_date if (not last_date or as_of_date >= last_date) else last_date,
        "hold_days": new_days,
    }


def _canonical_to_tx_code(symbol: str) -> str | None:
    s = gm_to_canonical_symbol(symbol).upper()
    if "." not in s:
        return None
    code, mkt = s.split(".", 1)
    prefix = {"SH": "sh", "SZ": "sz"}.get(mkt)
    return f"{prefix}{code}" if (prefix and code.isdigit()) else None


def is_blocked_live_buy_name(name: str) -> bool:
    """Return True if a live security name indicates ST, *ST, or delisting risk."""
    s = str(name or "").strip()
    if not s:
        return False
    return ("ST" in s.upper()) or ("退" in s)


def fetch_live_quotes_tencent(symbols: list[str], *, timeout: float = 8.0) -> dict[str, dict[str, Any]]:
    """Fetch real-time quotes (`name`, `is_st_or_delist`, `last`, `prev_close`, `bid1`, `ask1`, limits)."""
    tx_to_sym: dict[str, str] = {}
    tx_codes: list[str] = []
    for sym in sorted(set(symbols)):
        tx = _canonical_to_tx_code(sym)
        if tx is not None:
            tx_to_sym[tx] = gm_to_canonical_symbol(sym)
            tx_codes.append(tx)
    if not tx_codes:
        return {}

    quotes: dict[str, dict[str, Any]] = {}
    headers = {"User-Agent": "Mozilla/5.0"}
    for i in range(0, len(tx_codes), 60):
        batch = tx_codes[i : i + 60]
        url = "https://qt.gtimg.cn/q=" + ",".join(batch)
        try:
            r = requests.get(url, headers=headers, timeout=timeout)
            r.raise_for_status()
            r.encoding = "gbk"
        except Exception as exc:
            print(f"[WARN] Live quote fetch failed for batch: {exc}", flush=True)
            continue
        for tx_code, payload in re.findall(r'v_([A-Za-z0-9_]+)="(.*?)";', r.text, re.S):
            sym = tx_to_sym.get(tx_code.lower())
            if sym is None:
                continue
            fields = payload.split("~")
            if len(fields) < 40:
                continue

            def _f(idx: int) -> float:
                if idx >= len(fields):
                    return float("nan")
                try:
                    v = float(fields[idx])
                    return v if math.isfinite(v) else float("nan")
                except Exception:
                    return float("nan")

            live_name = str(fields[1]).strip()
            is_st_flag = is_blocked_live_buy_name(live_name)
            last_px = _f(3)
            prev_close = _f(4)
            open_px = _f(5)
            bid1 = _f(9)
            ask1 = _f(19)
            hi_lim = _f(47)
            lo_lim = _f(48)
            vol_lots = _f(36) if math.isfinite(_f(36)) else _f(6)

            if not (math.isfinite(last_px) and last_px > 0.0):
                last_px = prev_close
            if not (math.isfinite(hi_lim) and hi_lim > 0.0) and math.isfinite(prev_close) and prev_close > 0.0:
                code = sym.split(".")[0]
                if is_st_flag and not code.startswith(("30", "68")):
                    pct = 0.05
                elif code.startswith(("30", "68")):
                    pct = 0.20
                else:
                    pct = 0.10
                hi_lim = round_to_tick(prev_close * (1.0 + pct), sym, mode="nearest")
                lo_lim = round_to_tick(prev_close * (1.0 - pct), sym, mode="nearest")

            quotes[sym] = {
                "name": live_name,
                "is_st_or_delist": is_st_flag,
                "last": last_px,
                "prev_close": prev_close,
                "open": open_px,
                "bid1": bid1,
                "ask1": ask1,
                "high_limit": hi_lim,
                "low_limit": lo_lim,
                "volume_lots": vol_lots,
            }
    return quotes


def plan_rebalance_orders(
    target_weights: dict[str, float],
    current_positions: dict[str, dict[str, float]],
    nav: float,
    available_cash: float,
    live_quotes: dict[str, dict[str, Any]],
    *,
    drift_buffer: float = 0.020,
    cash_reserve_pct: float = 0.005,
    collar_pct: float = 0.008,
    fee_buffer: float = 0.0015,
    order_type: str = "limit",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Compute exact sell-before-buy lot-rounded order plan with limit-price and ST guards."""
    sell_orders: list[dict[str, Any]] = []
    buy_orders: list[dict[str, Any]] = []
    skipped: list[str] = []

    if nav <= 0.0:
        return sell_orders, buy_orders, ["Account NAV <= 0; skipping all orders."]

    norm_tgt = {gm_to_canonical_symbol(k): float(v) for k, v in target_weights.items() if float(v) > 1e-4}
    norm_pos = {gm_to_canonical_symbol(k): dict(v) for k, v in current_positions.items() if float(v.get("volume", 0)) > 0}

    def _ref_price(sym: str, side: str) -> tuple[float, float, float]:
        q = live_quotes.get(sym, {})
        p_pos = float(norm_pos.get(sym, {}).get("price", 0.0) or 0.0)
        last_px = float(q.get("last", 0.0) or 0.0)
        if not (math.isfinite(last_px) and last_px > 0.0):
            last_px = p_pos
        if side == "buy":
            ask1 = float(q.get("ask1", 0.0) or 0.0)
            base_px = ask1 if (math.isfinite(ask1) and ask1 > 0.0) else last_px
        else:
            bid1 = float(q.get("bid1", 0.0) or 0.0)
            base_px = bid1 if (math.isfinite(bid1) and bid1 > 0.0) else last_px
        hi_lim = float(q.get("high_limit", float("nan")))
        lo_lim = float(q.get("low_limit", float("nan")))
        return base_px, hi_lim, lo_lim

    est_sell_proceeds = 0.0

    # 1. Plan sells & trims FIRST
    for sym in sorted(norm_pos.keys()):
        pos = norm_pos[sym]
        vol = int(round(float(pos.get("volume", 0))))
        sellable = int(round(float(pos.get("sellable", pos.get("available", vol)))))
        base_px, hi_lim, lo_lim = _ref_price(sym, "sell")
        mv = float(pos.get("market_value", 0.0) or 0.0)
        if mv <= 0.0 and base_px > 0.0:
            mv = vol * base_px
        w_now = mv / nav
        w_tgt = norm_tgt.get(sym, 0.0)

        if w_tgt > 0.0 and (w_now - w_tgt) <= drift_buffer:
            continue
        if sellable <= 0:
            skipped.append(f"SELL {sym}: 0 sellable shares (T+1 locked)")
            continue
        if not (math.isfinite(base_px) and base_px > 0.0):
            skipped.append(f"SELL {sym}: missing valid quote")
            continue
        if math.isfinite(lo_lim) and lo_lim > 0.0 and base_px <= lo_lim * 1.001:
            skipped.append(f"SELL {sym}: at limit-down ({base_px} <= {lo_lim})")
            continue

        if w_tgt <= 1e-4:
            qty = sellable
        else:
            excess_val = max(0.0, mv - w_tgt * nav)
            qty = min(sellable, round_order_volume(excess_val / base_px, sym, is_full_exit=False))
            if (
                not is_etf_symbol(sym)
                and is_star_board_symbol(sym)
                and 0 < qty < 200
                and qty < sellable
            ):
                qty = 0
        if qty <= 0:
            continue

        limit_px = round_to_tick(base_px * (1.0 - collar_pct), sym, mode="down")
        if math.isfinite(lo_lim) and lo_lim > 0.0:
            limit_px = max(round_to_tick(lo_lim, sym, mode="up"), limit_px)
        est_sell_proceeds += qty * base_px
        sell_orders.append(
            {
                "symbol": sym,
                "gm_symbol": canonical_to_gm_symbol(sym),
                "side": "SELL",
                "volume": int(qty),
                "order_type": order_type,
                "ref_price": round(base_px, 4),
                "limit_price": limit_px,
                "est_notional": round(qty * base_px, 2),
                "from_weight": round(w_now, 4),
                "to_weight": round(w_tgt, 4),
            }
        )

    # 2. Plan buys & adds using available cash + expected settled sell proceeds
    budget = max(0.0, available_cash + est_sell_proceeds * (1.0 - fee_buffer) - nav * cash_reserve_pct)
    raw_buys: list[dict[str, Any]] = []
    for sym in sorted(norm_tgt.keys()):
        w_tgt = norm_tgt[sym]
        pos = norm_pos.get(sym, {})
        vol = int(round(float(pos.get("volume", 0))))
        q_info = live_quotes.get(sym, {})
        base_px, hi_lim, lo_lim = _ref_price(sym, "buy")
        mv = float(pos.get("market_value", 0.0) or 0.0)
        if mv <= 0.0 and base_px > 0.0:
            mv = vol * base_px
        w_now = mv / nav
        if w_now > 1e-6 and (w_tgt - w_now) <= drift_buffer:
            continue
        if not is_etf_symbol(sym):
            live_name = str(q_info.get("name", "") or "")
            if bool(q_info.get("is_st_or_delist", False)) or is_blocked_live_buy_name(live_name):
                skipped.append(f"BUY {sym}: blocked live ST/delisting ({live_name or 'flagged'})")
                continue
            prev_c = float(q_info.get("prev_close", float("nan")))
            if (
                math.isfinite(prev_c)
                and prev_c > 0.0
                and math.isfinite(hi_lim)
                and hi_lim > 0.0
                and (hi_lim / prev_c - 1.0) <= 0.06
            ):
                skipped.append(f"BUY {sym}: blocked 5% ST limit band ({hi_lim}/{prev_c})")
                continue
        if not (math.isfinite(base_px) and base_px > 0.0):
            skipped.append(f"BUY {sym}: missing valid quote")
            continue
        if math.isfinite(hi_lim) and hi_lim > 0.0 and base_px >= hi_lim * 0.999:
            skipped.append(f"BUY {sym}: at limit-up ({base_px} >= {hi_lim})")
            continue
        delta_val = max(0.0, w_tgt * nav - mv)
        min_shares = 200 if (not is_etf_symbol(sym) and is_star_board_symbol(sym)) else 100
        if delta_val < base_px * float(min_shares):
            continue
        limit_px = round_to_tick(base_px * (1.0 + collar_pct), sym, mode="up")
        if math.isfinite(hi_lim) and hi_lim > 0.0:
            limit_px = min(round_to_tick(hi_lim, sym, mode="down"), limit_px)
        raw_buys.append(
            {
                "symbol": sym,
                "gm_symbol": canonical_to_gm_symbol(sym),
                "base_px": base_px,
                "limit_px": limit_px,
                "delta_val": delta_val,
                "w_now": w_now,
                "w_tgt": w_tgt,
            }
        )

    total_desired = sum(x["delta_val"] for x in raw_buys)
    scale = min(1.0, budget / total_desired) if total_desired > 0.0 else 0.0
    rem_budget = budget

    for item in raw_buys:
        alloc = min(rem_budget, item["delta_val"] * scale)
        # Use limit_px for affordability check so gmtrade never rejects with NoEnoughCash
        px_for_qty = max(item["base_px"], item["limit_px"]) * (1.0 + fee_buffer)
        qty = round_order_volume(alloc / px_for_qty, item["symbol"], is_full_exit=False)
        if qty <= 0:
            continue
        est_cost = qty * px_for_qty
        rem_budget = max(0.0, rem_budget - est_cost)
        buy_orders.append(
            {
                "symbol": item["symbol"],
                "gm_symbol": item["gm_symbol"],
                "side": "BUY",
                "volume": int(qty),
                "order_type": order_type,
                "ref_price": round(item["base_px"], 4),
                "limit_price": item["limit_px"],
                "est_notional": round(qty * item["base_px"], 2),
                "from_weight": round(item["w_now"], 4),
                "to_weight": round(item["w_tgt"], 4),
            }
        )

    return sell_orders, buy_orders, skipped


def _connect_gmtrade(token: str, account_id: str, endpoint: str = DEFAULT_ENDPOINT) -> Any:
    """Lazy-import `gmtrade.api`, authenticate, and log into the cloud simulation account."""
    if not token.strip() or not account_id.strip():
        raise RuntimeError(
            "Missing GMTRADE_TOKEN or GMTRADE_ACCOUNT_ID. Configure them in Kaggle Secrets or .env."
        )
    try:
        from gmtrade import api as gmt  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "`gmtrade` is not installed in this Python interpreter. "
            "Run via `uv run --python 3.10 --with gmtrade --with pandas --with requests python ...`."
        ) from exc

    gmt.set_token(token.strip())
    gmt.set_endpoint(endpoint.strip() or DEFAULT_ENDPOINT)
    acc = gmt.account(account_id=account_id.strip(), account_alias="myquant_sim")
    gmt.login(acc)
    time.sleep(1.0)
    return gmt


def _snapshot_gmtrade_account(gmt: Any, account_id: str) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Query live cash & positions from `gmtrade` and normalize to canonical symbols."""
    cash_obj = gmt.get_cash(account=account_id) if account_id else gmt.get_cash()
    if isinstance(cash_obj, list):
        cash_obj = cash_obj[0] if cash_obj else None
    if cash_obj is None:
        raise RuntimeError("gmtrade.get_cash() returned empty; check GMTRADE_TOKEN and GMTRADE_ACCOUNT_ID.")

    cash_info = {
        "nav": float(getattr(cash_obj, "nav", 0.0) or 0.0),
        "available": float(getattr(cash_obj, "available", 0.0) or 0.0),
        "frozen": float(getattr(cash_obj, "frozen", 0.0) or 0.0),
        "order_frozen": float(getattr(cash_obj, "order_frozen", 0.0) or 0.0),
        "pnl": float(getattr(cash_obj, "pnl", 0.0) or 0.0),
        "fpnl": float(getattr(cash_obj, "fpnl", 0.0) or 0.0),
        "cum_commission": float(getattr(cash_obj, "cum_commission", 0.0) or 0.0),
    }

    raw_poses = gmt.get_positions(account=account_id) if account_id else gmt.get_positions()
    pos_map: dict[str, dict[str, float]] = {}
    for p in raw_poses or []:
        vol = int(round(float(getattr(p, "volume", 0) or 0)))
        if vol <= 0:
            continue
        sym = gm_to_canonical_symbol(str(getattr(p, "symbol", "")))
        vol_today = int(round(float(getattr(p, "volume_today", 0) or 0)))
        avail = int(round(float(getattr(p, "available", vol) or 0)))
        # Strict A-share T+1 sellable volume
        sellable = max(0, min(avail, vol - vol_today))
        px = float(getattr(p, "price", 0.0) or 0.0)
        vwap = float(getattr(p, "vwap", 0.0) or 0.0)
        eff_px = px if px > 0.0 else vwap
        mv = vol * eff_px if eff_px > 0.0 else float(getattr(p, "amount", 0.0) or 0.0)
        pos_map[sym] = {
            "volume": float(vol),
            "volume_today": float(vol_today),
            "available": float(avail),
            "sellable": float(sellable),
            "price": eff_px,
            "vwap": vwap,
            "market_value": mv,
            "fpnl": float(getattr(p, "fpnl", 0.0) or 0.0),
        }
    return cash_info, pos_map


def is_a_share_order_session(now: datetime | None = None) -> tuple[bool, str]:
    """Return `(allowed, reason)` for live A-share order submission in Beijing Time.

    Allowed windows (Mon-Fri BJT):
      - Morning call auction & continuous session: 09:15:00 - 11:29:59
      - Afternoon continuous session (before 14:57 closing auction): 13:00:00 - 14:56:59
    """
    if now is None:
        dt = datetime.now(BJT)
    else:
        dt = now.astimezone(BJT) if now.tzinfo else now.replace(tzinfo=BJT)
    if dt.weekday() >= 5:
        return False, f"Weekend ({dt.strftime('%Y-%m-%d %A %H:%M:%S')} BJT)"
    hhmm = (dt.hour, dt.minute)
    if (9, 15) <= hhmm < (11, 30) or (13, 0) <= hhmm < (14, 57):
        return True, f"In A-share order session ({dt.strftime('%Y-%m-%d %H:%M:%S')} BJT)"
    return (
        False,
        f"Outside A-share order hours ({dt.strftime('%Y-%m-%d %H:%M:%S')} BJT; "
        "allowed Mon-Fri 09:15-11:30, 13:00-14:57)",
    )


def _resolve_wait_target_bjt(hhmm: str, now: datetime) -> datetime | None:
    """Resolve `HH:MM` into today's `HH:MM:05` BJT datetime."""
    if not hhmm or not hhmm.strip():
        return None
    hh, mm = [int(x) for x in hhmm.strip().split(":", 1)]
    dt = now.astimezone(BJT) if now.tzinfo else now.replace(tzinfo=BJT)
    return dt.replace(hour=hh, minute=mm, second=5, microsecond=0)


def _wait_until_bjt(hhmm: str) -> None:
    """Sleep cleanly until `HH:MM:05` Beijing Time on today's date if currently earlier."""
    if not hhmm:
        return
    now = datetime.now(BJT)
    target = _resolve_wait_target_bjt(hhmm, now)
    if target is None:
        return
    wait_s = (target - now).total_seconds()
    if wait_s > 0:
        print(f"[WAIT] Waiting {int(wait_s)}s until {target.strftime('%H:%M:%S')} BJT to submit orders...", flush=True)
        while True:
            rem = (target - datetime.now(BJT)).total_seconds()
            if rem <= 0:
                break
            time.sleep(min(15.0, rem))


def _submit_gmtrade_order(gmt: Any, order: dict[str, Any], account_id: str) -> dict[str, Any]:
    side_enum = gmt.OrderSide_Buy if order["side"] == "BUY" else gmt.OrderSide_Sell
    eff_enum = gmt.PositionEffect_Open if order["side"] == "BUY" else gmt.PositionEffect_Close
    otype_enum = gmt.OrderType_Market if order["order_type"] == "market" else gmt.OrderType_Limit
    px = 0.0 if order["order_type"] == "market" else float(order["limit_price"])

    res = gmt.order_volume(
        symbol=order["gm_symbol"],
        volume=int(order["volume"]),
        side=side_enum,
        order_type=otype_enum,
        position_effect=eff_enum,
        price=px,
        account=account_id,
    )
    if isinstance(res, list):
        res = res[0] if res else None
    out = dict(order)
    if res is not None:
        out["cl_ord_id"] = str(getattr(res, "cl_ord_id", ""))
        out["status"] = int(getattr(res, "status", 0) or 0)
        out["rej_reason"] = str(getattr(res, "ord_rej_reason_detail", "") or "")
        out["filled_volume"] = int(getattr(res, "filled_volume", 0) or 0)
        out["filled_vwap"] = float(getattr(res, "filled_vwap", 0.0) or 0.0)
    return out


def resolve_hold_days_date_bjt(now: datetime | None = None) -> str:
    """Resolve effective weekday YYYY-MM-DD in BJT (rolls Sat/Sun back to Friday)."""
    if now is None:
        dt = datetime.now(BJT)
    else:
        dt = now.astimezone(BJT) if now.tzinfo else now.replace(tzinfo=BJT)
    d = dt.date()
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d.strftime("%Y-%m-%d")


def export_account_state(
    token: str,
    account_id: str,
    *,
    endpoint: str,
    state_csv_out: Path,
    hold_days_path: Path,
    now_bjt: datetime | None = None,
) -> dict[str, Any]:
    """Pull real account state from `gmtrade` and write `current_account_state.csv`."""
    gmt = _connect_gmtrade(token, account_id, endpoint)
    cash_info, pos_map = _snapshot_gmtrade_account(gmt, account_id)

    as_of = resolve_hold_days_date_bjt(now_bjt)
    had_tracker = hold_days_path.exists()
    prev_tracker = json.loads(hold_days_path.read_text(encoding="utf-8")) if had_tracker else {}
    tracker = update_hold_days_tracker(prev_tracker, list(pos_map.keys()), as_of)
    if pos_map or had_tracker:
        hold_days_path.parent.mkdir(parents=True, exist_ok=True)
        hold_days_path.write_text(json.dumps(tracker, indent=2, ensure_ascii=False), encoding="utf-8")

    nav = cash_info["nav"]
    avail = cash_info["available"]
    rows: list[dict[str, Any]] = []
    for sym in sorted(pos_map.keys()):
        p = pos_map[sym]
        mv = p["market_value"]
        rows.append(
            {
                "as_of_date": as_of,
                "portfolio_value": round(nav, 2),
                "available_cash": round(avail, 2),
                "symbol": sym,
                "amount": int(round(p["volume"])),
                "market_value": round(mv, 2),
                "current_weight": round(mv / nav, 6) if nav > 0.0 else 0.0,
                "hold_days": int(tracker["hold_days"].get(sym, 1)),
            }
        )
    if not rows:
        rows.append(
            {
                "as_of_date": as_of,
                "portfolio_value": round(nav, 2),
                "available_cash": round(avail, 2),
                "symbol": "CASH",
                "amount": 0,
                "market_value": round(avail, 2),
                "current_weight": 1.0 if nav > 0.0 else 0.0,
                "hold_days": 0,
            }
        )

    state_csv_out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(state_csv_out, index=False)
    print(
        f"[GMTRADE] Exported {len(pos_map)} live position(s) -> {state_csv_out} "
        f"(NAV={nav:,.2f}, cash={avail:,.2f}, PnL={cash_info['pnl']:+,.2f})",
        flush=True,
    )
    return {"cash": cash_info, "positions": pos_map, "hold_days": tracker["hold_days"]}


def execute_target_weights(
    token: str,
    account_id: str,
    target_csv: Path,
    *,
    endpoint: str,
    order_type: str = "limit",
    drift_buffer: float | None = None,
    collar_pct: float = 0.008,
    sell_settle_sec: int = 8,
    wait_until: str = "",
    dry_run: bool = False,
    allow_after_hours: bool = False,
    now_bjt: datetime | None = None,
    report_out: Path | None = None,
) -> dict[str, Any]:
    """Rebalance the `gmtrade` cloud sim account to match `latest_target_weights.csv`."""
    df = pd.read_csv(target_csv)
    if df.empty or "symbol" not in df.columns or "target_weight" not in df.columns:
        raise ValueError(f"Target CSV {target_csv} is empty or missing symbol/target_weight columns.")
    eff_drift_buffer = resolve_drift_buffer(target_csv, drift_buffer)
    target_w = {
        gm_to_canonical_symbol(str(s)): float(w)
        for s, w in zip(df["symbol"], df["target_weight"])
        if pd.notna(w) and float(w) > 1e-4
    }

    def _blocked_report(reason: str, ts_dt: datetime) -> dict[str, Any]:
        print("=" * 90, flush=True)
        print(f"[SAFETY LOCK] Live order submission blocked: {reason}", flush=True)
        print("[SAFETY LOCK] Zero orders submitted (use --dry-run to preview or --allow-after-hours to override).", flush=True)
        print("=" * 90, flush=True)
        rep = {
            "timestamp_bjt": ts_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "dry_run": False,
            "blocked_by_market_hours": True,
            "block_reason": reason,
            "order_type": order_type,
            "drift_buffer": round(eff_drift_buffer, 6),
            "account_before": {},
            "account_after": {},
            "sell_orders": [],
            "buy_orders": [],
            "skipped": [f"SAFETY LOCK: {reason}"],
            "errors": [],
        }
        if report_out is not None:
            report_out.parent.mkdir(parents=True, exist_ok=True)
            report_out.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Saved execution report -> {report_out}", flush=True)
        return rep

    if not dry_run:
        cur_bjt = (
            (now_bjt.astimezone(BJT) if now_bjt.tzinfo else now_bjt.replace(tzinfo=BJT))
            if now_bjt is not None
            else datetime.now(BJT)
        )
        if not allow_after_hours:
            target_dt = _resolve_wait_target_bjt(wait_until, cur_bjt) if wait_until else None
            check_dt = target_dt if (target_dt is not None and target_dt > cur_bjt) else cur_bjt
            allowed, reason = is_a_share_order_session(check_dt)
            if not allowed:
                return _blocked_report(reason, cur_bjt)
        if wait_until and now_bjt is None:
            _wait_until_bjt(wait_until)
        if not allow_after_hours:
            post_dt = check_dt if now_bjt is not None else datetime.now(BJT)
            allowed_now, reason_now = is_a_share_order_session(post_dt)
            if not allowed_now:
                return _blocked_report(reason_now, post_dt)

    gmt = _connect_gmtrade(token, account_id, endpoint)
    cash_before, pos_before = _snapshot_gmtrade_account(gmt, account_id)

    all_syms = sorted(set(target_w.keys()) | set(pos_before.keys()))
    quotes = fetch_live_quotes_tencent(all_syms)

    sell_plan, buy_plan, skipped = plan_rebalance_orders(
        target_w,
        pos_before,
        cash_before["nav"],
        cash_before["available"],
        quotes,
        drift_buffer=eff_drift_buffer,
        collar_pct=collar_pct,
        order_type=order_type,
    )

    errors: list[str] = []
    submitted_sells: list[dict[str, Any]] = []
    submitted_buys: list[dict[str, Any]] = []

    print("=" * 90)
    print(
        f"GMTRADE EXECUTION ({'DRY-RUN' if dry_run else 'LIVE-SIM'}) | "
        f"NAV={cash_before['nav']:,.2f} | Cash={cash_before['available']:,.2f} | "
        f"DriftBuf={eff_drift_buffer:.4f} | Planned SELL={len(sell_plan)} | BUY={len(buy_plan)}"
    )
    print("=" * 90)

    if dry_run:
        for o in sell_plan:
            print(f"  [DRY SELL] {o['gm_symbol']} x {o['volume']} @ {o['limit_price']} (ref {o['ref_price']})")
        for o in buy_plan:
            print(f"  [DRY BUY ] {o['gm_symbol']} x {o['volume']} @ {o['limit_price']} (ref {o['ref_price']})")
        submitted_sells = sell_plan
        submitted_buys = buy_plan
        cash_after = cash_before
    else:
        for o in sell_plan:
            try:
                res = _submit_gmtrade_order(gmt, o, account_id)
                submitted_sells.append(res)
                print(
                    f"  [SELL] {res['gm_symbol']} x {res['volume']} @ {res['limit_price']} "
                    f"| status={res.get('status')} {res.get('rej_reason', '')}",
                    flush=True,
                )
                if res.get("status") == 8:
                    errors.append(f"SELL {res['symbol']} rejected: {res.get('rej_reason')}")
            except Exception as exc:
                errors.append(f"SELL {o['symbol']} failed: {exc}")

        if sell_plan and buy_plan:
            print(f"  [SETTLE] Waiting {sell_settle_sec}s for sell proceeds to settle before buys...", flush=True)
            time.sleep(max(1, int(sell_settle_sec)))
            cash_mid, pos_mid = _snapshot_gmtrade_account(gmt, account_id)
            quotes = fetch_live_quotes_tencent(all_syms)
            _, buy_plan, buy_skips = plan_rebalance_orders(
                target_w,
                pos_mid,
                cash_mid["nav"],
                cash_mid["available"],
                quotes,
                drift_buffer=eff_drift_buffer,
                collar_pct=collar_pct,
                order_type=order_type,
            )
            skipped.extend(buy_skips)

        for o in buy_plan:
            try:
                res = _submit_gmtrade_order(gmt, o, account_id)
                submitted_buys.append(res)
                print(
                    f"  [BUY ] {res['gm_symbol']} x {res['volume']} @ {res['limit_price']} "
                    f"| status={res.get('status')} {res.get('rej_reason', '')}",
                    flush=True,
                )
                if res.get("status") == 8:
                    errors.append(f"BUY {res['symbol']} rejected: {res.get('rej_reason')}")
            except Exception as exc:
                errors.append(f"BUY {o['symbol']} failed: {exc}")

        time.sleep(3.0)
        cash_after, _ = _snapshot_gmtrade_account(gmt, account_id)

    if skipped:
        print("  [SKIPPED]", "; ".join(skipped), flush=True)
    if errors:
        print("  [ERRORS ]", "; ".join(errors), flush=True)

    report = {
        "timestamp_bjt": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S"),
        "dry_run": dry_run,
        "order_type": order_type,
        "drift_buffer": round(eff_drift_buffer, 6),
        "account_before": cash_before,
        "account_after": cash_after,
        "sell_orders": submitted_sells,
        "buy_orders": submitted_buys,
        "skipped": skipped,
        "errors": errors,
    }
    if report_out is not None:
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved execution report -> {report_out}", flush=True)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GoldMiner (gmtrade) cloud sim account bridge for MyQuant.")
    p.add_argument("--token", default=os.environ.get("GMTRADE_TOKEN", ""))
    p.add_argument("--account-id", default=os.environ.get("GMTRADE_ACCOUNT_ID", ""))
    p.add_argument("--endpoint", default=os.environ.get("GMTRADE_ENDPOINT", DEFAULT_ENDPOINT))
    p.add_argument("--check-connection", action="store_true", help="Login and print live account cash/positions.")
    p.add_argument("--export-state", type=Path, default=None, help="Export live positions to current_account_state.csv.")
    p.add_argument(
        "--hold-days-json",
        type=Path,
        default=Path("outputs/equities/gmtrade_hold_days.json"),
        help="Persistent JSON file tracking trading days held per symbol.",
    )
    p.add_argument("--execute-csv", type=Path, default=None, help="Execute rebalance from latest_target_weights.csv.")
    p.add_argument("--order-type", choices=("limit", "market"), default="limit")
    p.add_argument(
        "--drift-buffer",
        type=float,
        default=None,
        help="Override rebalance drift buffer (auto-resolved from latest_signal_summary.json or 0.020).",
    )
    p.add_argument("--collar-pct", type=float, default=0.008)
    p.add_argument("--sell-settle-sec", type=int, default=8)
    p.add_argument("--wait-until", default="", help="Optional HH:MM BJT to wait before submitting (e.g. 09:20 or 09:30).")
    p.add_argument("--dry-run", action="store_true", help="Plan orders without submitting them to gmtrade.")
    p.add_argument(
        "--allow-after-hours",
        action="store_true",
        help="Override the A-share trading-hours safety lock (Mon-Fri 09:15-11:30, 13:00-14:57 BJT).",
    )
    p.add_argument("--report-out", type=Path, default=Path("outputs/equities/gmtrade_execution_report.json"))
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    if args.check_connection:
        gmt = _connect_gmtrade(args.token, args.account_id, args.endpoint)
        cash, poses = _snapshot_gmtrade_account(gmt, args.account_id)
        print("[GMTRADE CHECK OK] Cash:", json.dumps(cash, ensure_ascii=False))
        print(f"[GMTRADE CHECK OK] Open positions ({len(poses)}):", list(poses.keys()))
        return

    if args.export_state is not None:
        export_account_state(
            args.token,
            args.account_id,
            endpoint=args.endpoint,
            state_csv_out=args.export_state,
            hold_days_path=args.hold_days_json,
        )
        return

    if args.execute_csv is not None:
        execute_target_weights(
            args.token,
            args.account_id,
            args.execute_csv,
            endpoint=args.endpoint,
            order_type=args.order_type,
            drift_buffer=args.drift_buffer,
            collar_pct=args.collar_pct,
            sell_settle_sec=args.sell_settle_sec,
            wait_until=args.wait_until,
            dry_run=args.dry_run,
            allow_after_hours=args.allow_after_hours,
            report_out=args.report_out,
        )
        return

    raise SystemExit("Specify one of --check-connection, --export-state, or --execute-csv.")


if __name__ == "__main__":
    main()
