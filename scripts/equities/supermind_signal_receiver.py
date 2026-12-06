"""Lightweight Tonghuashun SuperMind paper-trading receiver & account-state exporter.

Closed-Loop Workflow (Zero Performance Compromise — 100% Full 85-Feature 3-Tree Strategy):
1. Every trading day at 15:30 (`after_trading`), this script exports your real settled
   positions, cash, total equity, and tracked `hold_days` into `current_account_state.csv`
   in the SuperMind Research root (and prints it in the log for easy copy-paste).
2. Next morning (08:45-09:05 BJT, right after SSE/SZSE publish official margin at 08:30-08:45),
   pass `current_account_state.csv` (optional) into Kaggle `kaggle_daily_full_pipeline.ipynb`
   to generate `latest_target_weights.csv`.
3. Upload `latest_target_weights.csv` to the SuperMind Research root anytime before 09:24 BJT:
   - `before_trading` (09:00) pre-loads target weights if already uploaded.
   - `open_auction` (09:26) reloads `latest_target_weights.csv` (catching uploads up to 09:24)
     and executes exits/trims first so cash settles immediately.
   - `handle_bar` (09:30) executes buys/adds using settled cash with a 2.0% drift buffer.
"""

try:
    from mindgo_api import *  # noqa: F401, F403
except ImportError:
    pass

import datetime
import pandas as pd

SIGNAL_CSV_PATH = "latest_target_weights.csv"
ACCOUNT_STATE_CSV_PATH = "current_account_state.csv"
REBALANCE_DRIFT_BUFFER = 0.020


def _log_info(msg):
    try:
        log.info(msg)  # noqa: F821
    except Exception:
        print("[INFO]", msg)


def _log_warn(msg):
    try:
        log.warn(msg)  # noqa: F821
    except Exception:
        print("[WARN]", msg)


def _current_date_str(context):
    try:
        return get_datetime().strftime("%Y-%m-%d")  # noqa: F821
    except Exception:
        try:
            if context.current_dt is not None:
                return context.current_dt.strftime("%Y-%m-%d")
        except Exception:
            pass
        return datetime.datetime.now().strftime("%Y-%m-%d")


def init(context):
    try:
        enable_open_bar()  # noqa: F821
    except Exception:
        pass
    set_benchmark("000852.SH")  # noqa: F821
    set_commission(PerShare(type="stock", cost=0.00025, min_trade_cost=0.0))  # noqa: F821
    set_slippage(PriceSlippage(0.0016))  # noqa: F821
    set_volume_limit(daily=0.05, minute=0.5)  # noqa: F821
    context.target_weights = {}
    context.last_signal_date = ""
    context.hold_days = {}
    context.rebal_sell_date = ""
    context.rebal_buy_date = ""


def _load_target_weights(context, stage_name):
    """Load latest target weights CSV; keeps previous positions untouched if missing/malformed."""
    try:
        df = pd.read_csv(SIGNAL_CSV_PATH)
    except Exception as exc:
        _log_warn("[%s] Unable to read %s (%s); holding current positions." % (stage_name, SIGNAL_CSV_PATH, exc))
        return False

    if df.empty or "symbol" not in df.columns or "target_weight" not in df.columns:
        _log_warn("[%s] Signal CSV is empty or malformed; holding current positions." % stage_name)
        return False

    weights = {}
    for sym, w in zip(df["symbol"], df["target_weight"]):
        if pd.notna(w) and float(w) > 1e-4:
            weights[str(sym).strip()] = float(w)

    if not weights:
        _log_warn("[%s] Signal CSV contains zero positive weights; holding current positions." % stage_name)
        return False

    sig_date = ""
    if "signal_date" in df.columns and df["signal_date"].notna().any():
        sig_date = str(df["signal_date"].dropna().iloc[0])

    context.target_weights = weights
    context.last_signal_date = sig_date
    _log_info(
        "[%s] Loaded %d target positions from %s (signal_date=%s, total_w=%.4f)."
        % (stage_name, len(weights), SIGNAL_CSV_PATH, sig_date or "N/A", sum(weights.values()))
    )
    return True


def before_trading(context):
    context.target_weights = {}
    _load_target_weights(context, "before_trading")


def _get_positions(context):
    try:
        return context.portfolio.stock_account.positions
    except Exception:
        pass
    try:
        return context.portfolio.positions
    except Exception:
        return {}


def _get_available_cash(context):
    try:
        return float(context.portfolio.stock_account.available_cash)
    except Exception:
        pass
    try:
        return float(context.portfolio.available_cash)
    except Exception:
        pass
    try:
        return float(context.portfolio.cash)
    except Exception:
        return 0.0


def _get_portfolio_value(context):
    try:
        return float(context.portfolio.portfolio_value)
    except Exception:
        return 0.0


def _pos_amount(pos):
    try:
        return float(pos.amount)
    except Exception:
        return 0.0


def _pos_market_value(pos):
    try:
        return float(pos.market_value)
    except Exception:
        return 0.0


def _current_weights(context):
    total_val = _get_portfolio_value(context)
    if total_val <= 0.0:
        return {}
    out = {}
    for sym, pos in _get_positions(context).items():
        amt = _pos_amount(pos)
        if amt > 0.0:
            out[str(sym)] = _pos_market_value(pos) / total_val
    return out


def _is_tradable_bar(bar_dict, sym, side):
    """Best-effort guard against suspended or limit-locked bars."""
    if not bar_dict:
        return True
    try:
        bar = bar_dict[sym]
    except Exception:
        return True
    try:
        if bar.is_paused:
            return False
    except Exception:
        pass

    px = 0.0
    try:
        if bar.open:
            px = float(bar.open)
    except Exception:
        pass
    if px <= 0.0:
        try:
            if bar.close:
                px = float(bar.close)
        except Exception:
            pass
    if px <= 0.0:
        return True

    hi_lim = 0.0
    try:
        if bar.high_limit:
            hi_lim = float(bar.high_limit)
    except Exception:
        pass
    lo_lim = 0.0
    try:
        if bar.low_limit:
            lo_lim = float(bar.low_limit)
    except Exception:
        pass

    if side == "buy" and hi_lim > 0.0 and px >= hi_lim * 0.998:
        return False
    if side == "sell" and lo_lim > 0.0 and px <= lo_lim * 1.002:
        return False
    return True


def _current_time_str(context):
    try:
        return get_datetime().strftime("%H:%M:%S")  # noqa: F821
    except Exception:
        try:
            if context.current_dt is not None:
                return context.current_dt.strftime("%H:%M:%S")
        except Exception:
            pass
        return datetime.datetime.now().strftime("%H:%M:%S")


def _execute_sells(context, bar_dict, stage_name):
    curr_w = _current_weights(context)
    sold = []
    skipped = []
    for sym, w_now in sorted(curr_w.items()):
        w_tgt = context.target_weights.get(sym, 0.0)
        if w_tgt == 0.0 or (w_now - w_tgt) > REBALANCE_DRIFT_BUFFER:
            if _is_tradable_bar(bar_dict, sym, side="sell"):
                order_target_percent(sym, w_tgt)  # noqa: F821
                sold.append("%s(%.1f%%->%.1f%%)" % (sym, w_now * 100.0, w_tgt * 100.0))
            else:
                skipped.append(sym)
    bar_t = _current_time_str(context)
    if sold:
        _log_info("[%s %s] Submitted %d sell/trim order(s): %s" % (stage_name, bar_t, len(sold), ", ".join(sold)))
    else:
        _log_info("[%s %s] No sell/trim orders needed." % (stage_name, bar_t))
    if skipped:
        _log_warn("[%s %s] Skipped untradable/limit-down sell(s): %s" % (stage_name, bar_t, ", ".join(skipped)))


def open_auction(context, bar_dict):
    """Reload latest CSV right before 09:26 auction, then execute sells/trims first."""
    today_str = _current_date_str(context)
    _load_target_weights(context, "open_auction")
    if not context.target_weights:
        return
    try:
        sell_done = context.rebal_sell_date
    except Exception:
        sell_done = ""
    if sell_done != today_str:
        _execute_sells(context, bar_dict, "open_auction")
        context.rebal_sell_date = today_str


def handle_bar(context, bar_dict):
    """Reload latest CSV and execute buys once per day at 09:30 (or first bar on midday launch)."""
    today_str = _current_date_str(context)
    try:
        buy_done = context.rebal_buy_date
    except Exception:
        buy_done = ""
    if buy_done == today_str:
        return

    # Always reload latest CSV once per day before placing orders so late uploads up to 09:29 are picked up
    _load_target_weights(context, "handle_bar")
    if not context.target_weights:
        return

    try:
        sell_done = context.rebal_sell_date
    except Exception:
        sell_done = ""
    if sell_done != today_str:
        _execute_sells(context, bar_dict, "handle_bar")
        context.rebal_sell_date = today_str

    curr_w = _current_weights(context)
    bought = []
    skipped = []
    for sym, w_tgt in sorted(context.target_weights.items()):
        w_now = curr_w.get(sym, 0.0)
        if (w_now <= 1e-6 and w_tgt > 1e-4) or (w_tgt - w_now) > REBALANCE_DRIFT_BUFFER:
            if _is_tradable_bar(bar_dict, sym, side="buy"):
                order_target_percent(sym, w_tgt)  # noqa: F821
                bought.append("%s(%.1f%%->%.1f%%)" % (sym, w_now * 100.0, w_tgt * 100.0))
            else:
                skipped.append(sym)
    bar_t = _current_time_str(context)
    if bought:
        _log_info("[handle_bar %s] Submitted %d buy/add order(s): %s" % (bar_t, len(bought), ", ".join(bought)))
    else:
        _log_info("[handle_bar %s] No buy/add orders needed (all within %.1f%% drift buffer)." % (bar_t, REBALANCE_DRIFT_BUFFER * 100.0))
    if skipped:
        _log_warn("[handle_bar %s] Skipped untradable/limit-up buy(s): %s" % (bar_t, ", ".join(skipped)))
    context.rebal_buy_date = today_str


def after_trading(context):
    """Track real holding days and export settled account state CSV for next-day Kaggle run."""
    as_of = _current_date_str(context)
    total_val = _get_portfolio_value(context)
    avail_cash = _get_available_cash(context)
    positions = _get_positions(context)

    try:
        prev_hold = dict(context.hold_days)
    except Exception:
        prev_hold = {}
    new_hold = {}
    rows = []

    for sym, pos in sorted(positions.items()):
        amt = _pos_amount(pos)
        if amt <= 0.0:
            continue
        sym_str = str(sym).strip()
        mv = _pos_market_value(pos)
        w = (mv / total_val) if total_val > 0.0 else 0.0
        days_held = int(prev_hold.get(sym_str, 0)) + 1
        new_hold[sym_str] = days_held
        rows.append(
            {
                "as_of_date": as_of,
                "portfolio_value": round(total_val, 2),
                "available_cash": round(avail_cash, 2),
                "symbol": sym_str,
                "amount": int(round(amt)),
                "market_value": round(mv, 2),
                "current_weight": round(w, 6),
                "hold_days": days_held,
            }
        )

    context.hold_days = new_hold

    if not rows:
        rows.append(
            {
                "as_of_date": as_of,
                "portfolio_value": round(total_val, 2),
                "available_cash": round(avail_cash, 2),
                "symbol": "CASH",
                "amount": 0,
                "market_value": round(avail_cash, 2),
                "current_weight": 1.0 if total_val > 0.0 else 0.0,
                "hold_days": 0,
            }
        )

    df = pd.DataFrame(rows)
    try:
        df.to_csv(ACCOUNT_STATE_CSV_PATH, index=False)
        _log_info(
            "[after_trading] Exported %d positions to %s (equity=%.2f, cash=%.2f)."
            % (len(new_hold), ACCOUNT_STATE_CSV_PATH, total_val, avail_cash)
        )
    except Exception as exc:
        _log_warn("[after_trading] Could not write %s (%s); printing CSV to log instead." % (ACCOUNT_STATE_CSV_PATH, exc))
    _log_info("[ACCOUNT_STATE_CSV_BEGIN]\n" + df.to_csv(index=False).strip() + "\n[ACCOUNT_STATE_CSV_END]")
