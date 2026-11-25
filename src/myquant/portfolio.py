"""Multi-strategy portfolio combination with portfolio-level volatility targeting."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from myquant.engine import BacktestResult, BaseAlpha, SimConfig, simulate_exposures
from myquant.panel import MarketPanel


class MultiAlphaPortfolio:
    """Combine multiple sub-alpha target exposures with single-pass portfolio vol targeting.

    Combines signal-day `target_exposures` so execution timing (`close` or `next_open`)
    is applied once without double-lagging or double-counting instrument volatility.
    """

    def __init__(
        self,
        alphas: Sequence[BaseAlpha],
        *,
        strategy_weights: Sequence[float] | None = None,
        name: str = "MultiAlphaPortfolio",
    ) -> None:
        if not alphas:
            raise ValueError("alphas must not be empty")
        self.alphas = list(alphas)
        self.name = name

        if strategy_weights is None:
            w = np.full(len(self.alphas), 1.0 / len(self.alphas), dtype=np.float64)
        else:
            if len(strategy_weights) != len(self.alphas):
                raise ValueError("strategy_weights length must match alphas length")
            w = np.asarray(strategy_weights, dtype=np.float64)
            weight_norm = float(np.sum(np.abs(w)))
            if weight_norm <= 0.0:
                raise ValueError("strategy_weights must have positive L1 norm")
            w = w / weight_norm
        self.strategy_weights = w

    def combine_results(
        self,
        panel: MarketPanel,
        sub_results: Sequence[BacktestResult],
        config: SimConfig | None = None,
    ) -> BacktestResult:
        """Combine already-computed sub-alpha BacktestResults into a portfolio."""
        if len(sub_results) != len(self.alphas):
            raise ValueError("sub_results length must match alphas length")

        cfg = config or sub_results[0].config
        combined_exposures = np.zeros((panel.n_dates, panel.n_symbols), dtype=np.float64)
        for weight, res in zip(self.strategy_weights, sub_results):
            if res.target_exposures.shape != (panel.n_dates, panel.n_symbols):
                raise ValueError(f"Sub-result {res.name} shape mismatch with panel")
            combined_exposures += weight * res.target_exposures

        return simulate_exposures(panel, combined_exposures, cfg, name=self.name)

    def run(
        self,
        panel: MarketPanel,
        config: SimConfig | None = None,
        *,
        sub_config: SimConfig | None = None,
    ) -> tuple[BacktestResult, list[BacktestResult]]:
        """Run all sub-alphas on `panel` and combine them into the portfolio."""
        portfolio_cfg = config or SimConfig()
        child_cfg = sub_config or portfolio_cfg

        sub_results = [alpha.run(panel, child_cfg) for alpha in self.alphas]
        portfolio_result = self.combine_results(panel, sub_results, portfolio_cfg)
        return portfolio_result, sub_results
