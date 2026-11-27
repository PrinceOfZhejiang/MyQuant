"""Factor diagnostic toolkit: vectorized RankIC/ICIR, decay, and quantile monotonicity."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from myquant.core.panel import MarketPanel
from myquant.core.signals import ArrayLike2D, cs_rank, to_array


@dataclass(frozen=True)
class FactorReport:
    """Summary report returned by `evaluate_factor`."""

    name: str
    ic_summary: pd.DataFrame
    ic_series: dict[int, pd.Series]
    quantile_summary: pd.DataFrame
    rank_autocorr: float


def compute_forward_returns(
    panel: MarketPanel,
    horizons: Sequence[int] = (1, 5, 10, 20),
    *,
    execution_price: Literal["close", "next_open"] = "next_open",
) -> dict[int, np.ndarray]:
    """Compute causal forward h-day returns aligned to signal date t."""
    n_dates, n_symbols = panel.n_dates, panel.n_symbols
    out: dict[int, np.ndarray] = {}

    for h in horizons:
        if h < 1:
            raise ValueError("Forward return horizons must be >= 1")
        fwd = np.full((n_dates, n_symbols), np.nan, dtype=np.float64)
        if execution_price == "close":
            if h < n_dates:
                entry = panel.close[:-h]
                exit_px = panel.close[h:]
                valid = np.isfinite(entry) & np.isfinite(exit_px) & (entry > 0.0)
                fwd[:-h] = np.where(valid, exit_px / np.where(valid, entry, 1.0) - 1.0, np.nan)
        else:
            # Signal at close[t] enters at open[t + 1] and exits at open[t + 1 + h].
            if h + 1 < n_dates:
                entry = panel.open[1:-h]
                exit_px = panel.open[1 + h :]
                valid = np.isfinite(entry) & np.isfinite(exit_px) & (entry > 0.0)
                fwd[: -(h + 1)] = np.where(valid, exit_px / np.where(valid, entry, 1.0) - 1.0, np.nan)
        out[h] = fwd
    return out


def _rowwise_pearson(x: np.ndarray, y: np.ndarray, *, min_obs: int) -> np.ndarray:
    """Vectorized row-wise Pearson correlation ignoring pairwise NaNs."""
    valid = np.isfinite(x) & np.isfinite(y)
    counts = np.sum(valid, axis=1)
    active = counts >= min_obs

    corr = np.full(x.shape[0], np.nan, dtype=np.float64)
    if not np.any(active):
        return corr

    xv = np.where(valid[active], x[active], np.nan)
    yv = np.where(valid[active], y[active], np.nan)
    xc = xv - np.nanmean(xv, axis=1, keepdims=True)
    yc = yv - np.nanmean(yv, axis=1, keepdims=True)

    num = np.nansum(xc * yc, axis=1)
    den = np.sqrt(np.nansum(xc * xc, axis=1) * np.nansum(yc * yc, axis=1))
    corr[active] = np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), np.nan)
    return corr


def compute_ic_series(
    factor: ArrayLike2D,
    forward_returns: np.ndarray,
    dates: pd.DatetimeIndex,
    *,
    mask: np.ndarray | None = None,
    method: Literal["spearman", "pearson"] = "spearman",
    min_obs: int = 10,
) -> pd.Series:
    """Compute cross-sectional IC (Pearson) or RankIC (Spearman) per date."""
    f = to_array(factor)
    r = to_array(forward_returns)
    if f.shape != r.shape:
        raise ValueError(f"factor shape {f.shape} does not match forward_returns {r.shape}")

    valid = np.isfinite(f) & np.isfinite(r)
    if mask is not None:
        valid &= mask

    x = np.where(valid, f, np.nan)
    y = np.where(valid, r, np.nan)
    if method == "spearman":
        x = cs_rank(x, pct=False)
        y = cs_rank(y, pct=False)

    ic = _rowwise_pearson(x, y, min_obs=min_obs)
    return pd.Series(ic, index=dates, name=f"{method}_ic")


def summarize_ic(
    ic_series: pd.Series,
    *,
    horizon: int = 1,
    trading_days_per_year: int = 252,
) -> dict[str, float]:
    """Summarize IC time-series statistics including ICIR and t-stat."""
    clean = ic_series.dropna().to_numpy(dtype=np.float64)
    n = len(clean)
    if n < 2:
        return {
            "ic_mean": 0.0,
            "ic_std": 0.0,
            "icir": 0.0,
            "ann_icir": 0.0,
            "ic_tstat": 0.0,
            "ic_win_rate": 0.0,
            "n_obs": float(n),
        }

    mean = float(np.mean(clean))
    std = float(np.std(clean, ddof=1))
    icir = (mean / std) if std > 0.0 else 0.0
    ann_icir = icir * float(np.sqrt(trading_days_per_year / max(horizon, 1)))
    tstat = (mean / (std / float(np.sqrt(n)))) if std > 0.0 else 0.0
    return {
        "ic_mean": round(mean, 5),
        "ic_std": round(std, 5),
        "icir": round(icir, 4),
        "ann_icir": round(ann_icir, 4),
        "ic_tstat": round(tstat, 3),
        "ic_win_rate": round(float(np.mean(clean > 0.0)), 4),
        "n_obs": float(n),
    }


def evaluate_factor_quantiles(
    panel: MarketPanel,
    factor: ArrayLike2D,
    *,
    n_quantiles: int = 5,
    horizon: int = 5,
    execution_price: Literal["close", "next_open"] = "next_open",
    trading_days_per_year: int = 252,
) -> pd.DataFrame:
    """Evaluate equal-weight forward returns across cross-sectional factor quantiles."""
    if n_quantiles < 2:
        raise ValueError("n_quantiles must be at least 2")

    fwd = compute_forward_returns(panel, horizons=(horizon,), execution_price=execution_price)[horizon]
    f = np.where(panel.eligible & np.isfinite(fwd), to_array(factor), np.nan)
    pct_ranks = cs_rank(f, pct=True)

    # Assign quantile labels 1..n_quantiles from percentile ranks in (0, 1].
    buckets = np.ceil(pct_ranks * n_quantiles)
    buckets = np.clip(buckets, 1.0, float(n_quantiles))

    q_series: dict[str, np.ndarray] = {}
    for q in range(1, n_quantiles + 1):
        in_q = np.isfinite(pct_ranks) & (buckets == float(q))
        counts = np.sum(in_q, axis=1)
        summed = np.sum(np.where(in_q, fwd, 0.0), axis=1)
        q_ret = np.where(counts > 0, summed / np.where(counts > 0, counts, 1), np.nan)
        q_series[f"Q{q}"] = q_ret

    q_series["LongShort_TopMinusBot"] = q_series[f"Q{n_quantiles}"] - q_series["Q1"]

    rows = []
    periods_per_year = trading_days_per_year / horizon
    for label, arr in q_series.items():
        clean = arr[np.isfinite(arr)]
        if len(clean) < 2:
            rows.append({"quantile": label, "mean_ret": 0.0, "ann_ret": 0.0, "sharpe": 0.0, "win_rate": 0.0})
            continue
        mean_r = float(np.mean(clean))
        std_r = float(np.std(clean, ddof=1))
        ann_r = mean_r * periods_per_year
        sharpe = (mean_r / std_r * float(np.sqrt(periods_per_year))) if std_r > 0.0 else 0.0
        rows.append(
            {
                "quantile": label,
                "mean_ret": round(mean_r, 6),
                "ann_ret": round(ann_r, 6),
                "sharpe": round(sharpe, 4),
                "win_rate": round(float(np.mean(clean > 0.0)), 4),
            }
        )
    return pd.DataFrame(rows).set_index("quantile")


def evaluate_factor(
    panel: MarketPanel,
    factor: ArrayLike2D,
    *,
    name: str = "Factor",
    horizons: Sequence[int] = (1, 5, 10, 20),
    n_quantiles: int = 5,
    quantile_horizon: int | None = None,
    execution_price: Literal["close", "next_open"] = "next_open",
    method: Literal["spearman", "pearson"] = "spearman",
    trading_days_per_year: int = 252,
    min_obs: int = 10,
) -> FactorReport:
    """Run a full factor diagnostic suite (IC decay, quantile monotonicity, signal stability)."""
    fwd_map = compute_forward_returns(panel, horizons=horizons, execution_price=execution_price)
    ic_series: dict[int, pd.Series] = {}
    ic_rows = []

    for h in horizons:
        ic_s = compute_ic_series(
            factor,
            fwd_map[h],
            panel.dates,
            mask=panel.eligible,
            method=method,
            min_obs=min_obs,
        )
        ic_series[h] = ic_s
        ic_rows.append({"horizon": h, **summarize_ic(ic_s, horizon=h, trading_days_per_year=trading_days_per_year)})

    q_h = quantile_horizon if quantile_horizon is not None else (5 if 5 in horizons else horizons[0])
    quantile_df = evaluate_factor_quantiles(
        panel,
        factor,
        n_quantiles=n_quantiles,
        horizon=q_h,
        execution_price=execution_price,
        trading_days_per_year=trading_days_per_year,
    )

    # Measure day-to-day rank autocorrelation as a turnover/stability proxy.
    ranks = cs_rank(np.where(panel.eligible, to_array(factor), np.nan), pct=False)
    if panel.n_dates > 1:
        ac = _rowwise_pearson(ranks[:-1], ranks[1:], min_obs=min_obs)
        valid_ac = ac[np.isfinite(ac)]
        rank_autocorr = round(float(np.mean(valid_ac)), 4) if len(valid_ac) > 0 else 0.0
    else:
        rank_autocorr = 0.0

    return FactorReport(
        name=name,
        ic_summary=pd.DataFrame(ic_rows).set_index("horizon"),
        ic_series=ic_series,
        quantile_summary=quantile_df,
        rank_autocorr=rank_autocorr,
    )
