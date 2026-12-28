"""Live/paper trading execution-slippage, weight-drift, and Page-CUSUM alpha-decay monitor.

Reads the idempotent CSV ledgers produced by `scripts/equities/gmtrade_daily_ledger.py`:
  - `gmtrade_daily_equity.csv`
  - `gmtrade_daily_trades.csv`
  - `gmtrade_daily_positions.csv`
  - Optional `latest_target_weights.csv` and benchmark / reference-open series

Produces pre-committed risk-scaling signals (`HEALTHY`, `WARN_HALF_RISK`, `ALARM_CUT_RISK`)
to guard against live implementation shortfall blowups and structural alpha decay.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from myquant.core.validation import compute_cusum_decay_monitor, newey_west_mean_tstat
from myquant.equities.strategy import compute_perf_summary


@dataclass(frozen=True)
class LiveMonitorThresholds:
    """Pre-committed live risk-governance thresholds (fixed prior to live deployment)."""

    expected_annual_edge: float = 0.08
    expected_annual_vol: float | None = 0.22
    cusum_drift_sigma: float = 0.25
    cusum_warn_sigma: float = 3.0
    cusum_alarm_sigma: float = 4.5
    drawdown_warn_pct: float = -15.0
    drawdown_alarm_pct: float = -22.0
    slippage_warn_bps: float = 25.0
    slippage_alarm_bps: float = 40.0
    weight_drift_warn_pct: float = 15.0
    trading_days_per_year: int = 242

    @classmethod
    def all_weather_defaults(cls) -> LiveMonitorThresholds:
        """Thresholds calibrated to `SmallCapMLConfig.all_weather_production` (~15% ann vol, -23% hist MDD)."""
        return cls(
            expected_annual_edge=0.08,
            expected_annual_vol=0.15,
            cusum_drift_sigma=0.25,
            cusum_warn_sigma=3.0,
            cusum_alarm_sigma=4.5,
            drawdown_warn_pct=-15.0,
            drawdown_alarm_pct=-22.0,
            slippage_warn_bps=25.0,
            slippage_alarm_bps=40.0,
            weight_drift_warn_pct=15.0,
            trading_days_per_year=242,
        )


def _read_csv_if_exists(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def compute_execution_slippage_audit(
    trades_df: pd.DataFrame,
    reference_prices: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Audit realized fill rate, commission bps, and signed slippage vs reference open prices."""
    if trades_df is None or trades_df.empty:
        return {
            "n_trade_rows": 0,
            "n_filled": 0,
            "fill_rate_pct": None,
            "total_notional_cny": 0.0,
            "avg_commission_bps": None,
            "n_slippage_matched": 0,
            "weighted_slippage_bps": None,
            "median_slippage_bps": None,
            "p90_slippage_bps": None,
        }

    df = trades_df.copy()
    n_total = len(df)
    if "status" in df.columns:
        st = df["status"].astype(str).str.lower()
        filled_mask = st.isin({"filled", "all_filled", "3", "success", "成交", "部成"}) | st.str.contains("fill", na=False)
        if not filled_mask.any():
            # Fallback if ledger records only filled executions with broker-specific codes
            filled_mask = pd.to_numeric(df.get("volume", 0), errors="coerce").fillna(0.0) > 0.0
    else:
        filled_mask = pd.to_numeric(df.get("volume", 0), errors="coerce").fillna(0.0) > 0.0

    filled = df.loc[filled_mask].copy()
    n_filled = len(filled)
    fill_rate = (100.0 * n_filled / n_total) if n_total > 0 else None

    amt = pd.to_numeric(filled.get("amount"), errors="coerce").fillna(0.0)
    comm = pd.to_numeric(filled.get("commission"), errors="coerce").fillna(0.0)
    tot_amt = float(amt.sum())
    avg_comm_bps = (float(comm.sum()) / tot_amt * 1e4) if tot_amt > 1.0 else None

    w_slip: float | None = None
    med_slip: float | None = None
    p90_slip: float | None = None
    n_matched = 0

    if reference_prices is not None and not reference_prices.empty and not filled.empty:
        req = {"date", "symbol", "ref_open_price"}
        if req.issubset(reference_prices.columns) and {"date", "symbol", "side", "price"}.issubset(filled.columns):
            ref = reference_prices[["date", "symbol", "ref_open_price"]].copy()
            ref["date"] = ref["date"].astype(str).str.slice(0, 10)
            ref["symbol"] = ref["symbol"].astype(str).str.strip().str.upper()
            ref["ref_open_price"] = pd.to_numeric(ref["ref_open_price"], errors="coerce")
            ref = ref.dropna(subset=["ref_open_price"]).drop_duplicates(["date", "symbol"], keep="last")

            f_sub = filled[["date", "symbol", "side", "price"]].copy()
            f_sub["date"] = f_sub["date"].astype(str).str.slice(0, 10)
            f_sub["symbol"] = f_sub["symbol"].astype(str).str.strip().str.upper()
            f_sub["price"] = pd.to_numeric(f_sub["price"], errors="coerce")
            f_sub["amount"] = amt.to_numpy(dtype=np.float64)
            merged = f_sub.merge(ref, on=["date", "symbol"], how="inner")
            merged = merged[(merged["price"] > 0.0) & (merged["ref_open_price"] > 0.0)]
            if not merged.empty:
                side_s = merged["side"].astype(str).str.lower()
                is_buy = side_s.str.contains("buy|1|买", regex=True)
                raw_ratio = merged["price"].to_numpy(dtype=np.float64) / merged["ref_open_price"].to_numpy(dtype=np.float64) - 1.0
                signed_bps = np.where(is_buy.to_numpy(), raw_ratio * 1e4, -raw_ratio * 1e4)
                wts = np.maximum(merged["amount"].to_numpy(dtype=np.float64), 1.0)
                n_matched = int(len(signed_bps))
                w_slip = round(float(np.sum(signed_bps * wts) / np.sum(wts)), 2)
                med_slip = round(float(np.median(signed_bps)), 2)
                p90_slip = round(float(np.quantile(signed_bps, 0.90)), 2)

    return {
        "n_trade_rows": int(n_total),
        "n_filled": int(n_filled),
        "fill_rate_pct": round(fill_rate, 2) if fill_rate is not None else None,
        "total_notional_cny": round(tot_amt, 2),
        "avg_commission_bps": round(avg_comm_bps, 2) if avg_comm_bps is not None else None,
        "n_slippage_matched": n_matched,
        "weighted_slippage_bps": w_slip,
        "median_slippage_bps": med_slip,
        "p90_slippage_bps": p90_slip,
    }


def compute_weight_drift_audit(
    positions_df: pd.DataFrame,
    target_weights_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compare latest live portfolio weights against target weights to measure implementation drift."""
    if positions_df is None or positions_df.empty or target_weights_df is None or target_weights_df.empty:
        return {
            "as_of_date": None,
            "n_live_positions": 0,
            "n_target_positions": 0,
            "overlap_count": 0,
            "one_way_weight_drift_pct": None,
            "missing_target_symbols": [],
            "extra_live_symbols": [],
        }

    pos = positions_df.copy()
    if "date" in pos.columns:
        pos["date"] = pos["date"].astype(str).str.slice(0, 10)
        latest_dt = str(pos["date"].max())
        pos = pos.loc[pos["date"] == latest_dt].copy()
    else:
        latest_dt = None

    pos["symbol"] = pos["symbol"].astype(str).str.strip().str.upper()
    pos["weight"] = pd.to_numeric(pos.get("weight", 0.0), errors="coerce").fillna(0.0)
    live_map = pos.groupby("symbol")["weight"].sum().to_dict()
    live_map = {k: float(v) for k, v in live_map.items() if float(v) > 1e-4}

    tgt = target_weights_df.copy()
    tgt["symbol"] = tgt["symbol"].astype(str).str.strip().str.upper()
    w_col = "target_weight" if "target_weight" in tgt.columns else "weight"
    tgt[w_col] = pd.to_numeric(tgt.get(w_col, 0.0), errors="coerce").fillna(0.0)
    tgt_map = tgt.groupby("symbol")[w_col].sum().to_dict()
    tgt_map = {k: float(v) for k, v in tgt_map.items() if float(v) > 1e-4}

    all_syms = sorted(set(live_map) | set(tgt_map))
    l1_diff = sum(abs(live_map.get(s, 0.0) - tgt_map.get(s, 0.0)) for s in all_syms)
    one_way_drift_pct = 0.5 * l1_diff * 100.0
    missing = [s for s in sorted(tgt_map) if s not in live_map]
    extra = [s for s in sorted(live_map) if s not in tgt_map]
    overlap = len(set(live_map) & set(tgt_map))

    return {
        "as_of_date": latest_dt,
        "n_live_positions": len(live_map),
        "n_target_positions": len(tgt_map),
        "overlap_count": overlap,
        "one_way_weight_drift_pct": round(one_way_drift_pct, 2),
        "missing_target_symbols": missing[:15],
        "extra_live_symbols": extra[:15],
    }


def evaluate_live_strategy_health(
    ledger_dir: Path | str,
    *,
    benchmark_returns: pd.Series | None = None,
    reference_prices: pd.DataFrame | None = None,
    target_weights_path: Path | str | None = None,
    thresholds: LiveMonitorThresholds | None = None,
) -> dict[str, Any]:
    """Evaluate live/paper account health from daily ledgers and emit pre-committed risk scale."""
    th = thresholds or LiveMonitorThresholds()
    root = Path(ledger_dir)
    eq_df = _read_csv_if_exists(root / "gmtrade_daily_equity.csv")
    tr_df = _read_csv_if_exists(root / "gmtrade_daily_trades.csv")
    pos_df = _read_csv_if_exists(root / "gmtrade_daily_positions.csv")

    tgt_path = Path(target_weights_path) if target_weights_path is not None else (root / "latest_target_weights.csv")
    tgt_df = _read_csv_if_exists(tgt_path)

    slippage_audit = compute_execution_slippage_audit(tr_df, reference_prices=reference_prices)
    drift_audit = compute_weight_drift_audit(pos_df, target_weights_df=tgt_df)

    if eq_df.empty or "daily_ret" not in eq_df.columns:
        return {
            "status": "NO_EQUITY_LEDGER",
            "recommended_risk_scale": 1.0,
            "alerts": ["No live equity ledger records found."],
            "performance": {},
            "cusum_monitor": {},
            "slippage_audit": slippage_audit,
            "weight_drift_audit": drift_audit,
        }

    eq = eq_df.copy()
    eq["date_dt"] = pd.to_datetime(eq["date"], errors="coerce")
    eq = eq.dropna(subset=["date_dt"]).sort_values("date_dt").drop_duplicates("date_dt", keep="last")
    eq["daily_ret"] = pd.to_numeric(eq["daily_ret"], errors="coerce").fillna(0.0)
    ret_ser = pd.Series(eq["daily_ret"].to_numpy(dtype=np.float64), index=pd.DatetimeIndex(eq["date_dt"]))

    perf = compute_perf_summary(ret_ser, th.trading_days_per_year)
    nw = newey_west_mean_tstat(ret_ser)
    latest_dd_pct = float(pd.to_numeric(eq["drawdown"].iloc[-1], errors="coerce") * 100.0) if "drawdown" in eq.columns else 0.0
    if not np.isfinite(latest_dd_pct):
        nav = (1.0 + ret_ser).cumprod()
        latest_dd_pct = float((nav.iloc[-1] / nav.cummax().iloc[-1] - 1.0) * 100.0)

    # Excess series for CUSUM alpha-decay detection
    if benchmark_returns is not None and not benchmark_returns.empty:
        b_idx = pd.to_datetime(benchmark_returns.index).tz_localize(None) if getattr(benchmark_returns.index, "tz", None) is not None else pd.to_datetime(benchmark_returns.index)
        b_ser = pd.Series(benchmark_returns.to_numpy(dtype=np.float64), index=b_idx.normalize())
        r_norm = pd.Series(ret_ser.to_numpy(dtype=np.float64), index=ret_ser.index.normalize())
        joined = pd.concat([r_norm.rename("live"), b_ser.rename("bench")], axis=1).dropna()
        mon_ret = (joined["live"] - joined["bench"]).to_numpy(dtype=np.float64) if len(joined) >= 5 else ret_ser.to_numpy(dtype=np.float64)
        cusum_basis = "excess_vs_benchmark" if len(joined) >= 5 else "absolute_live_return"
    else:
        mon_ret = ret_ser.to_numpy(dtype=np.float64)
        cusum_basis = "absolute_live_return"

    exp_daily_edge = float(th.expected_annual_edge) / float(th.trading_days_per_year)
    exp_daily_vol = (
        float(th.expected_annual_vol) / np.sqrt(float(th.trading_days_per_year))
        if th.expected_annual_vol is not None
        else None
    )
    cusum = compute_cusum_decay_monitor(
        mon_ret,
        expected_daily_edge=exp_daily_edge,
        expected_daily_vol=exp_daily_vol,
        drift_allowance_sigma=th.cusum_drift_sigma,
        warn_threshold_sigma=th.cusum_warn_sigma,
        alarm_threshold_sigma=th.cusum_alarm_sigma,
    )
    cusum["basis"] = cusum_basis

    alerts: list[str] = []
    rec_scale = float(cusum.get("recommended_scale", 1.0))
    status = str(cusum.get("status", "HEALTHY"))
    if status == "INSUFFICIENT_DATA":
        status = "HEALTHY"

    if cusum.get("status") == "ALARM_CUT_RISK":
        alerts.append(
            f"CUSUM alpha-decay ALARM ({cusum['current_cusum_sigma']:.2f} sigma >= {th.cusum_alarm_sigma:.1f} sigma)."
        )
    elif cusum.get("status") == "WARN_HALF_RISK":
        alerts.append(
            f"CUSUM alpha-decay WARN ({cusum['current_cusum_sigma']:.2f} sigma >= {th.cusum_warn_sigma:.1f} sigma)."
        )

    if latest_dd_pct <= th.drawdown_alarm_pct:
        alerts.append(f"Live drawdown ALARM ({latest_dd_pct:.2f}% <= {th.drawdown_alarm_pct:.1f}%).")
        rec_scale = min(rec_scale, 0.25)
        status = "ALARM_CUT_RISK"
    elif latest_dd_pct <= th.drawdown_warn_pct:
        alerts.append(f"Live drawdown WARN ({latest_dd_pct:.2f}% <= {th.drawdown_warn_pct:.1f}%).")
        rec_scale = min(rec_scale, 0.50)
        if status == "HEALTHY":
            status = "WARN_HALF_RISK"

    w_slip = slippage_audit.get("weighted_slippage_bps")
    if w_slip is not None:
        if float(w_slip) >= th.slippage_alarm_bps:
            alerts.append(f"Realized slippage ALARM ({w_slip:.1f} bps >= {th.slippage_alarm_bps:.1f} bps).")
            rec_scale = min(rec_scale, 0.25)
            status = "ALARM_CUT_RISK"
        elif float(w_slip) >= th.slippage_warn_bps:
            alerts.append(f"Realized slippage WARN ({w_slip:.1f} bps >= {th.slippage_warn_bps:.1f} bps).")
            rec_scale = min(rec_scale, 0.50)
            if status == "HEALTHY":
                status = "WARN_HALF_RISK"

    drift_pct = drift_audit.get("one_way_weight_drift_pct")
    if drift_pct is not None and float(drift_pct) >= th.weight_drift_warn_pct:
        alerts.append(f"Live-vs-target weight drift WARN ({drift_pct:.1f}% >= {th.weight_drift_warn_pct:.1f}%).")

    return {
        "status": status,
        "recommended_risk_scale": round(rec_scale, 2),
        "n_live_days": int(len(ret_ser)),
        "date_start": str(ret_ser.index[0].date()),
        "date_end": str(ret_ser.index[-1].date()),
        "latest_drawdown_pct": round(latest_dd_pct, 2),
        "nw_tstat": round(float(nw["tstat_nw"]), 2),
        "alerts": alerts,
        "performance": perf,
        "cusum_monitor": cusum,
        "slippage_audit": slippage_audit,
        "weight_drift_audit": drift_audit,
    }


def format_live_monitor_markdown(report: dict[str, Any]) -> str:
    """Format a compact Markdown governance report from `evaluate_live_strategy_health`."""
    lines = [
        "# MyQuant Live Strategy Health & Alpha-Decay Monitor",
        f"- **Status**: `{report.get('status')}` | **Recommended Risk Scale**: `{report.get('recommended_risk_scale')}`",
        f"- **Window**: `{report.get('date_start')} .. {report.get('date_end')}` ({report.get('n_live_days', 0)} trading days) | "
        f"Latest Drawdown: `{report.get('latest_drawdown_pct', 0.0)}%` | NW t-stat: `{report.get('nw_tstat', 0.0)}`",
    ]
    alerts = report.get("alerts") or []
    if alerts:
        lines.append("- **Active Alerts**:")
        for a in alerts:
            lines.append(f"  - {a}")
    else:
        lines.append("- **Active Alerts**: None")
    cusum = report.get("cusum_monitor") or {}
    if cusum:
        lines.append(
            f"- **Page CUSUM ({cusum.get('basis')})**: current=`{cusum.get('current_cusum_sigma')}s` | "
            f"max=`{cusum.get('max_cusum_sigma')}s` | status=`{cusum.get('status')}`"
        )
    slp = report.get("slippage_audit") or {}
    lines.append(
        f"- **Execution**: trades=`{slp.get('n_filled')}/{slp.get('n_trade_rows')}` | "
        f"comm=`{slp.get('avg_commission_bps')} bps` | "
        f"weighted_slippage=`{slp.get('weighted_slippage_bps')} bps` (matched={slp.get('n_slippage_matched')})"
    )
    dr = report.get("weight_drift_audit") or {}
    lines.append(
        f"- **Position Drift**: live=`{dr.get('n_live_positions')}` vs target=`{dr.get('n_target_positions')}` "
        f"(overlap=`{dr.get('overlap_count')}`) | one-way drift=`{dr.get('one_way_weight_drift_pct')}%`"
    )
    return "\n".join(lines) + "\n"
