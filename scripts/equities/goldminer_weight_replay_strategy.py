"""Universal GoldMiner 3 (`gm.api`) backtest replay template for MyQuant strategies.

How to use in GoldMiner 3 desktop client:
  1. Export any strategy's daily target weights CSV via `notebooks/kaggle_goldminer_backtest_export.ipynb`
     (or `uv run python scripts/equities/export_goldminer_backtest.py`).
  2. Download `<strategy>_goldminer_weights.csv` to your local drive and set `WEIGHTS_CSV_PATH` below.
  3. Copy this file into your GoldMiner 3 strategy `main.py`, keep your client-generated
     `strategy_id` and `token` (or set `GM_STRATEGY_ID` / `GM_TOKEN` env vars), select your local
     Python interpreter with `gm` installed, and click Run Backtest.

Execution alignment (strict zero-lookahead 1-to-1 parity with MyQuant `next_open`):
  - Without bar subscriptions, GoldMiner `backtest_match_mode=0` fills orders submitted on day T
    at day T+1's exact open price.
  - Therefore, scheduling at `15:00:00` on `signal_date` (T) with `backtest_match_mode=0` and
    `backtest_adjust=ADJUST_NONE` executes T's post-close signal at T+1's real unadjusted open
    price with automatic corporate-action / dividend handling.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from gm.api import (  # type: ignore[import-not-found]
        ADJUST_NONE,
        MODE_BACKTEST,
        OrderType_Market,
        PositionSide_Long,
        get_history_instruments,
        order_target_percent,
        run,
        schedule,
    )
except ImportError:  # Allows importing pure helper functions in unit tests without gm installed
    ADJUST_NONE = 0
    MODE_BACKTEST = 2
    OrderType_Market = 2
    PositionSide_Long = 1
    get_history_instruments = None
    order_target_percent = None
    run = None
    schedule = None


# === User Settings (edit paths & backtest window when pasting into GoldMiner 3 main.py) ===
WEIGHTS_CSV_PATH = os.environ.get(
    "MYQUANT_GOLDMINER_WEIGHTS_CSV",
    r"D:\MyQuant\outputs\equities\goldminer_backtest\smallcap_ml_goldminer_weights.csv",
)
DATE_COLUMN = "signal_date"          # Matches backtest_match_mode=0 (signal on T -> fills at T+1 open)
DRIFT_BUFFER = 0.020                 # Skip tiny trims/adds within +/- 2.0% weight drift
CASH_RESERVE_PCT = 0.005             # Keep 0.5% cash buffer so commission/slippage never rejects buys
BACKTEST_START_TIME = "2018-01-02 09:00:00"
BACKTEST_END_TIME = "2026-12-04 16:00:00"
BACKTEST_INITIAL_CASH = 1_000_000.0
# Round-trip equity cost parity: 2.5 bps buy + 7.5 bps sell (with 5 bps stamp duty) -> ~5 bps/side
BACKTEST_COMMISSION_RATIO = 0.0005
BACKTEST_SLIPPAGE_RATIO = 0.0008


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


def compute_replay_rebalance_actions(
    target_weights: dict[str, float],
    current_weights: dict[str, float],
    *,
    suspended_symbols: set[str] | None = None,
    drift_buffer: float = DRIFT_BUFFER,
    cash_reserve_pct: float = CASH_RESERVE_PCT,
) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """Compute ordered `(sell_actions, buy_actions)` as `(gm_symbol, target_percent)` tuples.

    Sells and trims execute strictly before buys and adds; suspended symbols are skipped safely.
    """
    susp = suspended_symbols or set()
    usable_scale = max(0.0, 1.0 - float(cash_reserve_pct))
    tot_raw = sum(w for w in target_weights.values() if w > 1e-4)
    norm_scale = (usable_scale / tot_raw) if tot_raw > usable_scale else 1.0
    eff_targets = {sym: round(w * norm_scale, 6) for sym, w in target_weights.items() if w > 1e-4}

    sells: list[tuple[str, float]] = []
    buys: list[tuple[str, float]] = []

    # 1. Exits and trims first
    for sym in sorted(current_weights.keys()):
        if sym in susp:
            continue
        w_now = float(current_weights.get(sym, 0.0))
        if w_now <= 1e-5:
            continue
        w_tgt = float(eff_targets.get(sym, 0.0))
        if w_tgt <= 1e-4:
            sells.append((sym, 0.0))
        elif (w_now - w_tgt) > drift_buffer:
            sells.append((sym, w_tgt))

    # 2. New entries and adds second
    for sym in sorted(eff_targets.keys()):
        if sym in susp:
            continue
        w_tgt = float(eff_targets[sym])
        w_now = float(current_weights.get(sym, 0.0))
        if w_now <= 1e-5 or (w_tgt - w_now) > drift_buffer:
            buys.append((sym, w_tgt))

    return sells, buys


def _query_suspended_symbols(symbols: list[str], trade_date: str) -> set[str]:
    """Best-effort query of suspended symbols in GoldMiner on `trade_date`."""
    if not symbols or get_history_instruments is None:
        return set()
    try:
        inst_df = get_history_instruments(
            symbols=symbols,
            start_date=trade_date,
            end_date=trade_date,
            df=True,
        )
        if inst_df is not None and not inst_df.empty and "is_suspended" in inst_df.columns:
            susp_rows = inst_df[inst_df["is_suspended"] == 1]
            return {str(s).strip().upper() for s in susp_rows["symbol"].tolist()}
    except Exception:
        pass
    return set()


def init(context: Any) -> None:
    """GoldMiner initialization hook: load target weight schedule and register daily rebalance."""
    context.weight_schedule = load_weight_schedule(WEIGHTS_CSV_PATH, date_column=DATE_COLUMN)
    dates = sorted(context.weight_schedule.keys())
    print(
        f"[MYQUANT REPLAY] Loaded {len(dates)} signal days "
        f"({dates[0] if dates else 'N/A'} -> {dates[-1] if dates else 'N/A'}) from {WEIGHTS_CSV_PATH}",
        flush=True,
    )
    schedule(schedule_func=rebalance_on_signal_day, date_rule="1d", time_rule="15:00:00")


def rebalance_on_signal_day(context: Any) -> None:
    """Submit sell-before-buy target-percent orders (filled at next day's open when match_mode=0)."""
    today = context.now.strftime("%Y-%m-%d")
    if today not in context.weight_schedule:
        return

    target_w = context.weight_schedule[today]
    acct = context.account()
    cash = acct.cash
    nav = float(getattr(cash, "nav", 0.0) or 0.0)
    if nav <= 0.0:
        return

    current_w: dict[str, float] = {}
    for pos in acct.positions() or []:
        vol = int(round(float(getattr(pos, "volume", 0) or 0)))
        if vol <= 0:
            continue
        sym = str(getattr(pos, "symbol", "")).strip().upper()
        mv = float(getattr(pos, "amount", 0.0) or 0.0)
        if mv <= 0.0:
            px = float(getattr(pos, "price", 0.0) or getattr(pos, "vwap", 0.0) or 0.0)
            mv = vol * px
        if sym and mv > 0.0:
            current_w[sym] = mv / nav

    all_syms = sorted(set(current_w.keys()) | set(target_w.keys()))
    suspended = _query_suspended_symbols(all_syms, today)
    sells, buys = compute_replay_rebalance_actions(
        target_w,
        current_w,
        suspended_symbols=suspended,
        drift_buffer=DRIFT_BUFFER,
        cash_reserve_pct=CASH_RESERVE_PCT,
    )

    for sym, tgt_pct in sells:
        order_target_percent(
            symbol=sym,
            percent=tgt_pct,
            position_side=PositionSide_Long,
            order_type=OrderType_Market,
        )
    for sym, tgt_pct in buys:
        order_target_percent(
            symbol=sym,
            percent=tgt_pct,
            position_side=PositionSide_Long,
            order_type=OrderType_Market,
        )


if __name__ == "__main__":
    if run is None:
        raise RuntimeError("`gm` SDK is not installed in this Python interpreter.")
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
        backtest_match_mode=0,
    )
