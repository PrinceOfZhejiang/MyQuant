"""Reference alpha templates covering discrete basket, analog, and voting signals."""

from __future__ import annotations

import numpy as np

from myquant.engine import BaseAlpha
from myquant.panel import MarketPanel
from myquant.signals import (
    cs_quantile_basket,
    cs_zscore,
    safe_div,
    ts_rolling_mean,
)


class VolumeCLVReversalAlpha(BaseAlpha):
    """Cross-sectional volume-weighted close-location-value reversal (quantile basket)."""

    def __init__(
        self,
        *,
        window: int = 12,
        long_q: float = 0.25,
        short_q: float = 0.25,
        name: str = "Alpha1_VolumeCLVReversal",
    ) -> None:
        self.window = window
        self.long_q = long_q
        self.short_q = short_q
        self.name = name

    def compute_forecasts(self, panel: MarketPanel) -> np.ndarray:
        clv = safe_div((panel.close - panel.low) - (panel.high - panel.close), panel.high - panel.low)
        raw = panel.volume * clv
        z = cs_zscore(raw, mask=panel.eligible)
        score = -ts_rolling_mean(z, self.window)
        return cs_quantile_basket(
            score,
            mask=panel.eligible,
            long_q=self.long_q,
            short_q=self.short_q,
        )


class OpenCloseMeanRevAlpha(BaseAlpha):
    """Time-series intraday open/close mean-reversion (continuous analog forecast)."""

    def __init__(
        self,
        *,
        window: int = 12,
        name: str = "Alpha2_OpenCloseMeanRev",
    ) -> None:
        self.window = window
        self.name = name

    def compute_forecasts(self, panel: MarketPanel) -> np.ndarray:
        intraday_ratio = 1.0 - safe_div(panel.open, panel.close)
        return -ts_rolling_mean(intraday_ratio, self.window)


class MultiMATrendAlpha(BaseAlpha):
    """Multi-horizon moving-average crossover voting trend strategy (long-biased)."""

    def __init__(
        self,
        *,
        ma_pairs: tuple[tuple[int, int], ...] = ((10, 50), (20, 100), (50, 200)),
        name: str = "Alpha3_MultiMATrend",
    ) -> None:
        self.ma_pairs = ma_pairs
        self.name = name

    def compute_forecasts(self, panel: MarketPanel) -> np.ndarray:
        votes = np.zeros((panel.n_dates, panel.n_symbols), dtype=np.float64)
        for fast, slow in self.ma_pairs:
            fast_ma = ts_rolling_mean(panel.close, fast)
            slow_ma = ts_rolling_mean(panel.close, slow)
            valid = np.isfinite(fast_ma) & np.isfinite(slow_ma)
            votes += np.where(valid & (fast_ma > slow_ma), 1.0, 0.0)
        return votes
