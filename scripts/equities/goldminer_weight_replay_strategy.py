"""Universal GoldMiner 3 (`gm.api`) backtest replay template for MyQuant strategies.

How to use in GoldMiner 3 desktop client:
  1. Export any strategy's daily target weights CSV via `notebooks/kaggle_goldminer_backtest_export.ipynb`
     (or `uv run python scripts/equities/export_goldminer_backtest.py`).
  2. Download `<strategy>_goldminer_weights.csv` to your local drive and set `WEIGHTS_CSV_PATH` below.
  3. Copy this file into your GoldMiner 3 strategy `main.py`, keep your client-generated
     `strategy_id` and `token` (or set `GM_STRATEGY_ID` / `GM_TOKEN` env vars), and run via your
     isolated virtual environment (`D:\\goldminer-venv\\Scripts\\python.exe main.py`).

Execution alignment (strict zero-lookahead 1-to-1 parity with MyQuant `next_open`):
  - Signals are computed strictly after close of `signal_date` (T) and executed on `execute_date`
    (T+1) using T+1's exact unadjusted open price (`open`) with `ADJUST_NONE` (real dividends/splits).
  - GoldMiner updates `context.account()` cash and positions between scheduled events (not inside
    the same event callback). Therefore sells execute at `09:30:00` and buys execute 1 minute later
    at `09:31:00` on the SAME day using the SAME T+1 open price, ensuring 100% of sell proceeds are
    settled into `available` cash with zero 1-day cash drag and zero bogus rejections.
"""

from __future__ import annotations

from datetime import timedelta
import math
import os
from pathlib import Path
from typing import Any

import pandas as pd

_GM_IMPORT_ERROR: Exception | None = None
try:
    from gm.api import (  # type: ignore[import-not-found]
        ADJUST_NONE,
        MODE_BACKTEST,
        OrderSide_Buy,
        OrderSide_Sell,
        OrderType_Limit,
        PositionEffect_Close,
        PositionEffect_Open,
        get_history_instruments,
        history,
        order_volume,
        run,
        schedule,
    )
except ImportError as exc:  # Allows importing pure helper functions in unit tests without gm installed
    _GM_IMPORT_ERROR = exc
    ADJUST_NONE = 0
    MODE_BACKTEST = 2
    OrderSide_Buy = 1
    OrderSide_Sell = 2
    OrderType_Limit = 1
    PositionEffect_Open = 1
    PositionEffect_Close = 2
    get_history_instruments = None
    history = None
    order_volume = None
    run = None
    schedule = None


# === User Settings (edit paths & backtest window when pasting into GoldMiner 3 main.py) ===
WEIGHTS_CSV_PATH = os.environ.get(
    "MYQUANT_GOLDMINER_WEIGHTS_CSV",
    r"D:\MyQuant\outputs\equities\goldminer_backtest\smallcap_ml_goldminer_weights.csv",
)
DATE_COLUMN = "execute_date"         # Execute T's post-close signal on T+1 at exact open price
DRIFT_BUFFER = 0.020                 # Baseline drift buffer when target breadth < ADAPTIVE_MIN_K
REBALANCE_BUFFER_MULT = 0.40         # Dynamic adaptive buffer multiplier (`0.40 / n_eq`)
ADAPTIVE_MIN_K = 30                  # Minimum adaptive equity breadth floor
CASH_RESERVE_PCT = 0.003             # Small cash reserve for rounding & fee safety
BACKTEST_START_TIME = "2018-01-02 09:00:00"
BACKTEST_END_TIME = "2026-12-04 16:00:00"
BACKTEST_INITIAL_CASH = 1_000_000.0
# Round-trip equity cost parity: 2.5 bps buy + 7.5 bps sell (with 5 bps stamp duty) -> ~5 bps/side
BACKTEST_COMMISSION_RATIO = 0.0005
BACKTEST_SLIPPAGE_RATIO = 0.0008


def _is_etf_gm_symbol(gm_symbol: str) -> bool:
    code = str(gm_symbol).strip().upper().split(".")[-1]
    return code.startswith(("51", "56", "58", "15", "16"))


def _is_star_gm_symbol(gm_symbol: str) -> bool:
    code = str(gm_symbol).strip().upper().split(".")[-1]
    return code.startswith(("688", "689"))


def _round_lot_volume(raw_shares: float, gm_symbol: str) -> int:
    if not (math.isfinite(raw_shares) and raw_shares > 0.0):
        return 0
    if not _is_etf_gm_symbol(gm_symbol) and _is_star_gm_symbol(gm_symbol):
        qty = int(math.floor(raw_shares + 1e-9))
        return qty if qty >= 200 else 0
    qty = int(math.floor((raw_shares + 1e-9) / 100.0)) * 100
    return qty if qty >= 100 else 0


def resolve_day_drift_buffer(
    target_weights: dict[str, float],
    *,
    base_buffer: float = DRIFT_BUFFER,
    buffer_mult: float = REBALANCE_BUFFER_MULT,
    min_k: int = ADAPTIVE_MIN_K,
) -> float:
    """Resolve daily rebalance drift buffer (`0.40 / K_t` for adaptive breadth >= min_k)."""
    n_eq = sum(
        1
        for sym, w in target_weights.items()
        if float(w) > 1e-4 and not _is_etf_gm_symbol(sym)
    )
    if n_eq >= int(min_k):
        return float(buffer_mult) / float(n_eq)
    return float(base_buffer)


def _round_tick(price: float, gm_symbol: str) -> float:
    if not (math.isfinite(price) and price > 0.0):
        return 0.0
    digits = 3 if _is_etf_gm_symbol(gm_symbol) else 2
    return round(float(price), digits)


def load_weight_schedule(
    csv_path: str | Path,
    *,
    date_column: str = DATE_COLUMN,
) -> dict[str, dict[str, float]]:
    """Load exported MyQuant daily weights CSV into `{date_str: {gm_symbol: target_weight}}`."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"GoldMiner weights CSV not found: {path}")

    df = pd.read_csv(path, dtype={"signal_date": str, "execute_date": str, "gm_symbol": str})
    if date_column not in df.columns:
        raise ValueError(f"Column {date_column!r} not found in {path}; available: {list(df.columns)}")
    if "gm_symbol" not in df.columns or "target_weight" not in df.columns:
        raise ValueError(f"Weights CSV {path} must contain 'gm_symbol' and 'target_weight' columns.")

    schedule_map: dict[str, dict[str, float]] = {}
    for d_str, grp in df.groupby(date_column, sort=True):
        day_w: dict[str, float] = {}
        for sym_raw, w_raw in zip(grp["gm_symbol"], grp["target_weight"]):
            if pd.isna(sym_raw) or pd.isna(w_raw):
                continue
            sym = str(sym_raw).strip().upper()
            w = float(w_raw)
            if sym and w > 1e-4:
                day_w[sym] = day_w.get(sym, 0.0) + w
        # Explicitly keep empty dict on full-cash liquidation days
        schedule_map[str(d_str).strip()] = day_w
    return schedule_map


def plan_replay_sells(
    target_weights: dict[str, float],
    current_volumes: dict[str, int],
    open_prices: dict[str, float],
    nav: float,
    *,
    suspended_symbols: set[str] | None = None,
    lower_limits: dict[str, float] | None = None,
    drift_buffer: float = DRIFT_BUFFER,
) -> list[tuple[str, int, float]]:
    """Plan sell/trim orders as `(gm_symbol, volume, limit_price)` at T+1 open price."""
    if nav <= 0.0:
        return []
    susp = suspended_symbols or set()
    lo_map = lower_limits or {}
    sells: list[tuple[str, int, float]] = []

    for sym in sorted(current_volumes.keys()):
        vol = int(current_volumes.get(sym, 0))
        if vol <= 0 or sym in susp:
            continue
        px = _round_tick(float(open_prices.get(sym, 0.0)), sym)
        if px <= 0.0:
            continue
        lo_lim = float(lo_map.get(sym, 0.0) or 0.0)
        if lo_lim > 0.0 and px <= lo_lim * 1.002:
            continue

        mv = vol * px
        w_now = mv / nav
        w_tgt = float(target_weights.get(sym, 0.0))
        if w_tgt <= 1e-4:
            sells.append((sym, vol, px))
        elif (w_now - w_tgt) > drift_buffer:
            excess_val = max(0.0, mv - w_tgt * nav)
            qty = min(vol, _round_lot_volume(excess_val / px, sym))
            if (
                not _is_etf_gm_symbol(sym)
                and _is_star_gm_symbol(sym)
                and 0 < qty < 200
                and qty < vol
            ):
                qty = 0
            if qty > 0:
                sells.append((sym, qty, px))
    return sells


def plan_replay_buys(
    target_weights: dict[str, float],
    current_volumes: dict[str, int],
    open_prices: dict[str, float],
    nav: float,
    available_cash: float,
    *,
    suspended_symbols: set[str] | None = None,
    upper_limits: dict[str, float] | None = None,
    drift_buffer: float = DRIFT_BUFFER,
    cash_reserve_pct: float = CASH_RESERVE_PCT,
    cost_buffer: float = BACKTEST_COMMISSION_RATIO + BACKTEST_SLIPPAGE_RATIO + 0.0005,
) -> list[tuple[str, int, float]]:
    """Plan buy/add orders as `(gm_symbol, volume, limit_price)` bounded strictly by available cash."""
    if nav <= 0.0 or available_cash <= 0.0:
        return []
    susp = suspended_symbols or set()
    hi_map = upper_limits or {}
    budget = max(0.0, float(available_cash) - nav * float(cash_reserve_pct))
    if budget <= 0.0:
        return []

    raw_buys: list[tuple[str, float, float]] = []
    for sym in sorted(target_weights.keys()):
        w_tgt = float(target_weights.get(sym, 0.0))
        if w_tgt <= 1e-4 or sym in susp:
            continue
        px = _round_tick(float(open_prices.get(sym, 0.0)), sym)
        if px <= 0.0:
            continue
        hi_lim = float(hi_map.get(sym, 0.0) or 0.0)
        if hi_lim > 0.0 and px >= hi_lim * 0.998:
            continue

        vol = int(current_volumes.get(sym, 0))
        mv = vol * px
        w_now = mv / nav
        if w_now > 1e-5 and (w_tgt - w_now) <= drift_buffer:
            continue
        delta_val = max(0.0, w_tgt * nav - mv)
        min_shares = 200.0 if (not _is_etf_gm_symbol(sym) and _is_star_gm_symbol(sym)) else 100.0
        if delta_val >= px * min_shares:
            raw_buys.append((sym, px, delta_val))

    total_desired = sum(item[2] for item in raw_buys)
    if total_desired <= 0.0:
        return []

    scale = min(1.0, budget / total_desired)
    rem_budget = budget
    eff_mult = 1.0 + max(0.0, float(cost_buffer))
    buys: list[tuple[str, int, float]] = []

    for sym, px, delta_val in raw_buys:
        alloc = min(rem_budget, delta_val * scale)
        qty = _round_lot_volume(alloc / (px * eff_mult), sym)
        if qty <= 0:
            continue
        rem_budget = max(0.0, rem_budget - qty * px * eff_mult)
        buys.append((sym, qty, px))
    return buys


def _needs_rebalance_check(
    target_weights: dict[str, float],
    approx_current_weights: dict[str, float],
    drift_buffer: float,
) -> bool:
    """Fast pre-filter to avoid unnecessary RPC lookups on quiet unchanged holding days."""
    tgt_syms = {s for s, w in target_weights.items() if w > 1e-4}
    cur_syms = {s for s, w in approx_current_weights.items() if w > 1e-5}
    if tgt_syms != cur_syms:
        return True
    check_tol = max(0.005, float(drift_buffer) * 0.70)
    for sym in tgt_syms:
        if abs(float(target_weights.get(sym, 0.0)) - float(approx_current_weights.get(sym, 0.0))) > check_tol:
            return True
    return False


def _fetch_open_prices_and_limits(
    symbols: list[str],
    now_dt: Any,
    trade_date: str,
) -> tuple[dict[str, float], set[str], dict[str, float], dict[str, float]]:
    """Batch-fetch T+1 exact unadjusted open prices, suspension flags, and daily price limits."""
    open_prices: dict[str, float] = {}
    suspended: set[str] = set()
    upper_limits: dict[str, float] = {}
    lower_limits: dict[str, float] = {}
    if not symbols:
        return open_prices, suspended, upper_limits, lower_limits

    if history is not None:
        try:
            prev_ts = (now_dt - timedelta(days=1)).strftime("%Y-%m-%d") + " 23:59:00"
            end_ts = f"{trade_date} 23:59:00"
            bar_df = history(
                symbol=symbols,
                frequency="1d",
                start_time=prev_ts,
                end_time=end_ts,
                fields="symbol,open,eob",
                adjust=ADJUST_NONE,
                df=True,
            )
            if bar_df is not None and not bar_df.empty:
                for _, row in bar_df.iterrows():
                    sym = str(row.get("symbol", "")).strip().upper()
                    op = float(row.get("open", 0.0) or 0.0)
                    eob = row.get("eob")
                    eob_d = str(eob)[:10] if eob is not None else trade_date
                    if sym and op > 0.0 and eob_d == trade_date:
                        open_prices[sym] = op
        except Exception:
            pass

    if get_history_instruments is not None:
        try:
            inst_df = get_history_instruments(
                symbols=symbols,
                start_date=trade_date,
                end_date=trade_date,
                df=True,
            )
            if inst_df is not None and not inst_df.empty:
                for _, row in inst_df.iterrows():
                    sym = str(row.get("symbol", "")).strip().upper()
                    if not sym:
                        continue
                    if int(row.get("is_suspended", 0) or 0) == 1:
                        suspended.add(sym)
                    hi = float(row.get("upper_limit", 0.0) or 0.0)
                    lo = float(row.get("lower_limit", 0.0) or 0.0)
                    if math.isfinite(hi) and hi > 0.0:
                        upper_limits[sym] = hi
                    if math.isfinite(lo) and lo > 0.0:
                        lower_limits[sym] = lo
        except Exception:
            pass

    return open_prices, suspended, upper_limits, lower_limits


def _snapshot_positions(acct: Any) -> tuple[dict[str, int], dict[str, float], float]:
    """Read current account volumes, approximate weights, and NAV from GoldMiner account."""
    cash = acct.cash
    nav = float(getattr(cash, "nav", 0.0) or 0.0)
    volumes: dict[str, int] = {}
    approx_w: dict[str, float] = {}
    for pos in acct.positions() or []:
        vol = int(round(float(getattr(pos, "volume", 0) or 0)))
        if vol <= 0:
            continue
        sym = str(getattr(pos, "symbol", "")).strip().upper()
        if not sym:
            continue
        volumes[sym] = vol
        mv = float(getattr(pos, "amount", 0.0) or 0.0)
        if mv <= 0.0:
            px = float(getattr(pos, "price", 0.0) or getattr(pos, "vwap", 0.0) or 0.0)
            mv = vol * px
        if nav > 0.0 and mv > 0.0:
            approx_w[sym] = mv / nav
    return volumes, approx_w, nav


def init(context: Any) -> None:
    """GoldMiner initialization hook: register 09:30 sell phase and 09:31 buy phase."""
    context.weight_schedule = load_weight_schedule(WEIGHTS_CSV_PATH, date_column=DATE_COLUMN)
    context.total_exec_days = len(context.weight_schedule)
    context.exec_day_counter = 0
    context._day_cache = None
    dates = sorted(context.weight_schedule.keys())
    print(
        f"[MYQUANT REPLAY] Loaded {len(dates)} execution days "
        f"({dates[0] if dates else 'N/A'} -> {dates[-1] if dates else 'N/A'}) from {WEIGHTS_CSV_PATH}",
        flush=True,
    )
    # Split sells (09:30) and buys (09:31) across two events so GoldMiner updates account cash in between
    schedule(schedule_func=rebalance_sells_at_open, date_rule="1d", time_rule="09:30:00")
    schedule(schedule_func=rebalance_buys_at_open, date_rule="1d", time_rule="09:31:00")


def rebalance_sells_at_open(context: Any) -> None:
    """Phase 1 (09:30:00): fetch T+1 open prices & submit all sells/trims."""
    today = context.now.strftime("%Y-%m-%d")
    context._day_cache = None
    if today not in context.weight_schedule:
        return

    context.exec_day_counter += 1
    acct = context.account()
    volumes, approx_w, nav_acct = _snapshot_positions(acct)
    if nav_acct <= 0.0:
        return

    if context.exec_day_counter == 1 or context.exec_day_counter % 120 == 0:
        print(
            f"[PROGRESS] {today} ({context.exec_day_counter}/{context.total_exec_days}) | "
            f"NAV={nav_acct:,.2f} | Pos={len(volumes)}",
            flush=True,
        )

    target_w = context.weight_schedule[today]
    day_buf = resolve_day_drift_buffer(target_w)
    if not _needs_rebalance_check(target_w, approx_w, day_buf):
        return

    all_syms = sorted(set(volumes.keys()) | set(target_w.keys()))
    open_prices, suspended, upper_limits, lower_limits = _fetch_open_prices_and_limits(
        all_syms, context.now, today
    )
    context._day_cache = {
        "date": today,
        "target_w": target_w,
        "drift_buffer": day_buf,
        "open_prices": open_prices,
        "suspended": suspended,
        "upper_limits": upper_limits,
    }

    avail_before = float(getattr(acct.cash, "available", 0.0) or 0.0)
    open_mv = sum(
        (vol * float(open_prices[sym])) if float(open_prices.get(sym, 0.0) or 0.0) > 0.0 else (float(approx_w.get(sym, 0.0)) * nav_acct)
        for sym, vol in volumes.items()
    )
    eff_nav = (avail_before + open_mv) if (avail_before + open_mv) > 0.0 else nav_acct

    sells = plan_replay_sells(
        target_w,
        volumes,
        open_prices,
        eff_nav,
        suspended_symbols=suspended,
        lower_limits=lower_limits,
        drift_buffer=day_buf,
    )
    for sym, qty, px in sells:
        order_volume(
            symbol=sym,
            volume=qty,
            side=OrderSide_Sell,
            order_type=OrderType_Limit,
            position_effect=PositionEffect_Close,
            price=px,
        )


def rebalance_buys_at_open(context: Any) -> None:
    """Phase 2 (09:31:00): read settled post-sell cash & submit all buys at the exact T+1 open price."""
    cache = getattr(context, "_day_cache", None)
    today = context.now.strftime("%Y-%m-%d")
    if not cache or cache.get("date") != today:
        return
    context._day_cache = None

    acct = context.account()
    volumes_after, approx_w_after, nav_after = _snapshot_positions(acct)
    avail_after = float(getattr(acct.cash, "available", 0.0) or 0.0)
    open_prices = cache["open_prices"]
    open_mv_after = sum(
        (vol * float(open_prices[sym])) if float(open_prices.get(sym, 0.0) or 0.0) > 0.0 else (float(approx_w_after.get(sym, 0.0)) * nav_after)
        for sym, vol in volumes_after.items()
    )
    eff_nav_after = (avail_after + open_mv_after) if (avail_after + open_mv_after) > 0.0 else nav_after

    buys = plan_replay_buys(
        cache["target_w"],
        volumes_after,
        open_prices,
        eff_nav_after,
        avail_after,
        suspended_symbols=cache["suspended"],
        upper_limits=cache["upper_limits"],
        drift_buffer=float(cache.get("drift_buffer", DRIFT_BUFFER)),
        cash_reserve_pct=CASH_RESERVE_PCT,
    )
    for sym, qty, px in buys:
        order_volume(
            symbol=sym,
            volume=qty,
            side=OrderSide_Buy,
            order_type=OrderType_Limit,
            position_effect=PositionEffect_Open,
            price=px,
        )


if __name__ == "__main__":
    if run is None:
        raise RuntimeError(f"`gm` SDK import failed in this Python interpreter: {_GM_IMPORT_ERROR}")
    run(
        strategy_id=os.environ.get("GM_STRATEGY_ID", "YOUR_GOLDMINER_STRATEGY_ID"),
        filename=Path(__file__).name,
        mode=MODE_BACKTEST,
        token=os.environ.get("GM_TOKEN", "YOUR_GOLDMINER_TOKEN"),
        backtest_start_time=BACKTEST_START_TIME,
        backtest_end_time=BACKTEST_END_TIME,
        backtest_adjust=ADJUST_NONE,
        backtest_initial_cash=BACKTEST_INITIAL_CASH,
        backtest_commission_ratio=BACKTEST_COMMISSION_RATIO,
        backtest_slippage_ratio=BACKTEST_SLIPPAGE_RATIO,
        backtest_match_mode=1,
    )
