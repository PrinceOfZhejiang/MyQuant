"""Quantitative backtest performance metrics and benchmark excess analysis."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from myquant.core.panel import MarketPanel


class _HasMetrics(Protocol):
    name: str
    metrics: dict[str, float]
    portfolio: pd.DataFrame


def compute_metrics(
    portfolio: pd.DataFrame,
    *,
    trading_days_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> dict[str, float]:
    """Compute standard risk-adjusted performance statistics from a portfolio DataFrame."""
    if portfolio.empty:
        return {}

    capital = portfolio["capital"].to_numpy(dtype=np.float64)
    rets = portfolio["capital_return"].to_numpy(dtype=np.float64)
    pnl = portfolio["pnl"].to_numpy(dtype=np.float64)
    leverage = portfolio["leverage"].to_numpy(dtype=np.float64)
    turnover = portfolio["turnover"].to_numpy(dtype=np.float64)
    cost = portfolio["cost"].to_numpy(dtype=np.float64)

    init_cap = float(capital[0] - pnl[0])
    end_cap = float(capital[-1])
    n_days = len(rets)

    total_return = (end_cap / init_cap - 1.0) if init_cap > 0.0 else 0.0
    if init_cap > 0.0 and end_cap > 0.0 and n_days > 1:
        cagr = float((end_cap / init_cap) ** (trading_days_per_year / n_days) - 1.0)
    else:
        cagr = -1.0 if end_cap <= 0.0 else 0.0

    daily_rf = risk_free_rate / trading_days_per_year
    excess = rets - daily_rf
    std = float(np.std(rets, ddof=1)) if n_days > 1 else 0.0
    ann_vol = std * float(np.sqrt(trading_days_per_year))
    sharpe = (float(np.mean(excess)) / std * float(np.sqrt(trading_days_per_year))) if std > 0.0 else 0.0

    downside = np.minimum(excess, 0.0)
    downside_std = float(np.sqrt(np.mean(downside**2)))
    sortino = (
        float(np.mean(excess)) / downside_std * float(np.sqrt(trading_days_per_year))
        if downside_std > 0.0
        else 0.0
    )

    running_max = np.maximum.accumulate(np.maximum(capital, 1e-12))
    drawdowns = capital / running_max - 1.0
    max_drawdown = float(np.min(drawdowns))
    calmar = (cagr / abs(max_drawdown)) if max_drawdown < 0.0 else 0.0

    underwater = drawdowns < 0.0
    max_dd_days = 0
    streak = 0
    for is_dd in underwater:
        if is_dd:
            streak += 1
            if streak > max_dd_days:
                max_dd_days = streak
        else:
            streak = 0

    active_rets = rets[rets != 0.0]
    win_rate = float(np.mean(active_rets > 0.0)) if len(active_rets) > 0 else 0.0

    gross_wins = float(np.sum(pnl[pnl > 0.0]))
    gross_losses = float(abs(np.sum(pnl[pnl < 0.0])))
    profit_factor = (gross_wins / gross_losses) if gross_losses > 0.0 else float("inf") if gross_wins > 0.0 else 0.0

    return {
        "ending_capital": round(end_cap, 2),
        "total_return": round(total_return, 6),
        "cagr": round(cagr, 6),
        "ann_volatility": round(ann_vol, 6),
        "sharpe": round(sharpe, 4),
        "sortino": round(sortino, 4),
        "calmar": round(calmar, 4),
        "max_drawdown": round(max_drawdown, 6),
        "max_dd_days": float(max_dd_days),
        "win_rate": round(win_rate, 4),
        "profit_factor": round(profit_factor, 4) if np.isfinite(profit_factor) else profit_factor,
        "avg_leverage": round(float(np.mean(leverage)), 4),
        "avg_daily_turnover": round(float(np.mean(turnover)), 4),
        "total_cost_pct": round(float(np.sum(cost)) / init_cap, 6) if init_cap > 0.0 else 0.0,
    }


def equal_weight_benchmark(panel: MarketPanel) -> pd.Series:
    """Compute daily equal-weight return across eligible instruments in `panel`."""
    # Day t return is earned by instruments that were eligible on day t - 1.
    prev_elig = np.zeros_like(panel.eligible, dtype=bool)
    if panel.n_dates > 1:
        prev_elig[1:] = panel.eligible[:-1]
    counts = np.sum(prev_elig, axis=1)
    summed = np.sum(np.where(prev_elig, panel.returns, 0.0), axis=1)
    bench = np.divide(summed, np.where(counts > 0, counts, 1), out=np.zeros(panel.n_dates), where=counts > 0)
    return pd.Series(bench, index=panel.dates, name="benchmark_return")


def compute_benchmark_metrics(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    *,
    trading_days_per_year: int = 252,
) -> dict[str, float]:
    """Compute excess return, tracking error, information ratio, beta, and annualized alpha."""
    aligned = pd.concat([strategy_returns.rename("s"), benchmark_returns.rename("b")], axis=1).dropna()
    if len(aligned) < 2:
        return {}

    s = aligned["s"].to_numpy(dtype=np.float64)
    b = aligned["b"].to_numpy(dtype=np.float64)
    excess = s - b
    n_days = len(excess)

    excess_eq = np.cumprod(1.0 + excess)
    excess_cagr = float(excess_eq[-1] ** (trading_days_per_year / n_days) - 1.0) if excess_eq[-1] > 0.0 else -1.0
    te = float(np.std(excess, ddof=1)) * float(np.sqrt(trading_days_per_year))
    ir = (float(np.mean(excess)) / float(np.std(excess, ddof=1)) * float(np.sqrt(trading_days_per_year))) if te > 0.0 else 0.0

    b_var = float(np.var(b, ddof=1))
    beta = float(np.cov(s, b, ddof=1)[0, 1] / b_var) if b_var > 0.0 else 0.0
    ann_alpha = float((np.mean(s) - beta * np.mean(b)) * trading_days_per_year)

    dd = excess_eq / np.maximum.accumulate(np.maximum(excess_eq, 1e-12)) - 1.0
    return {
        "excess_cagr": round(excess_cagr, 6),
        "tracking_error": round(te, 6),
        "info_ratio": round(ir, 4),
        "beta": round(beta, 4),
        "ann_alpha": round(ann_alpha, 6),
        "excess_max_dd": round(float(np.min(dd)), 6),
    }


def compare_results(
    results: Sequence[_HasMetrics],
    *,
    benchmark_returns: pd.Series | None = None,
    trading_days_per_year: int = 252,
) -> pd.DataFrame:
    """Build a side-by-side performance table, optionally including benchmark excess stats."""
    rows = []
    for res in results:
        row = {"strategy": res.name, **res.metrics}
        if benchmark_returns is not None:
            bench_stats = compute_benchmark_metrics(
                res.portfolio["capital_return"],
                benchmark_returns,
                trading_days_per_year=trading_days_per_year,
            )
            row.update(bench_stats)
        rows.append(row)
    return pd.DataFrame(rows).set_index("strategy")
