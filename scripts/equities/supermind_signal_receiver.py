"""Lightweight Tonghuashun SuperMind paper-trading receiver for local MyQuant signals.

Workflow:
1. Run local MyQuant backtest/signal export to generate `latest_target_weights.csv`.
2. Upload `latest_target_weights.csv` to your SuperMind Research workspace root.
3. Paste this script into a SuperMind Python paper-trading strategy (<50 MB RAM).
   - `before_trading` loads target weights prior to market open.
   - `open_auction` (09:26) sells exits/trims first so cash settles immediately.
   - `handle_bar` (09:30) buys new entries/adds with a 2.5% drift buffer.
"""

from __future__ import annotations

import os
import pandas as pd

SIGNAL_CSV_PATH = "latest_target_weights.csv"
REBALANCE_DRIFT_BUFFER = 0.025


def init(context):
    set_benchmark("000852.SH")
    set_commission(PerShare(type="stock", cost=0.00025))
    set_slippage(PriceSlippage(0.0016))
    context.target_weights = {}


def before_trading(context):
    context.target_weights = {}
    if not os.path.exists(SIGNAL_CSV_PATH):
        log.warn(f"Signal CSV not found: {SIGNAL_CSV_PATH}; holding current positions.")
        return
    df = pd.read_csv(SIGNAL_CSV_PATH)
    if df.empty or "symbol" not in df.columns or "target_weight" not in df.columns:
        log.warn("Signal CSV is empty or malformed; holding current positions.")
        return
    context.target_weights = {
        str(sym).strip(): float(w)
        for sym, w in zip(df["symbol"], df["target_weight"])
        if pd.notna(w) and float(w) > 1e-4
    }
    log.info(f"Loaded {len(context.target_weights)} target positions from {SIGNAL_CSV_PATH}.")


def _current_weights(context) -> dict[str, float]:
    total_val = float(context.portfolio.portfolio_value)
    if total_val <= 0.0:
        return {}
    return {
        str(sym): float(pos.market_value) / total_val
        for sym, pos in context.portfolio.stock_account.positions.items()
        if float(pos.amount) > 0
    }


def open_auction(context, bar_dict):
    """Execute sells and weight reductions first at 09:26 so cash frees up before 09:30 buys."""
    if not context.target_weights:
        return
    curr_w = _current_weights(context)
    for sym, w_now in curr_w.items():
        w_tgt = context.target_weights.get(sym, 0.0)
        if w_tgt == 0.0 or (w_now - w_tgt) > REBALANCE_DRIFT_BUFFER:
            order_target_percent(sym, w_tgt)


def handle_bar(context, bar_dict):
    """Execute buys and weight increases at 09:30 using settled proceeds."""
    if not context.target_weights:
        return
    curr_w = _current_weights(context)
    for sym, w_tgt in context.target_weights.items():
        w_now = curr_w.get(sym, 0.0)
        if (w_tgt - w_now) > REBALANCE_DRIFT_BUFFER:
            order_target_percent(sym, w_tgt)
