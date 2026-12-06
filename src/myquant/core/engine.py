"""Vectorized single-alpha simulation engine with realistic execution constraints."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from myquant.core.metrics import compute_metrics
from myquant.core.panel import MarketPanel
from myquant.core.signals import ArrayLike2D, to_array

ExecutionPrice = Literal["close", "next_open"]
RebalanceFreq = Literal["daily", "weekly", "biweekly", "monthly"]


@dataclass(frozen=True)
class SimConfig:
    """Configuration for volatility-targeted backtests and market friction."""

    initial_capital: float = 100_000.0
    target_vol: float = 0.20
    use_instrument_vol_target: bool = True
    use_strategy_vol_target: bool = True
    ewma_alpha: float = 0.06
    init_strat_scalar: float = 1.0
    min_strat_scalar: float = 0.05
    max_strat_scalar: float = 20.0
    max_leverage: float | None = None
    allow_short: bool = True
    execution_price: ExecutionPrice = "close"
    rebalance_freq: RebalanceFreq = "daily"
    rebalance_buffer: float = 0.0
    lock_suspended: bool = False
    enforce_price_limits: bool = False
    lot_size: int = 1
    max_adv_pct: float | None = None
    commission_bps: float = 0.0
    slippage_bps: float = 0.0
    stamp_duty_bps: float = 0.0
    trading_days_per_year: int = 252
    risk_free_rate: float = 0.0

    def __post_init__(self) -> None:
        if self.initial_capital <= 0.0:
            raise ValueError("initial_capital must be positive")
        if self.target_vol <= 0.0:
            raise ValueError("target_vol must be positive")
        if not (0.0 < self.ewma_alpha < 1.0):
            raise ValueError("ewma_alpha must lie in (0, 1)")
        if self.max_leverage is not None and self.max_leverage <= 0.0:
            raise ValueError("max_leverage must be positive when provided")
        if self.rebalance_buffer < 0.0:
            raise ValueError("rebalance_buffer must be non-negative")
        if self.lot_size < 1:
            raise ValueError("lot_size must be at least 1")
        if self.max_adv_pct is not None and not (0.0 < self.max_adv_pct <= 1.0):
            raise ValueError("max_adv_pct must lie in (0, 1]")

    @classmethod
    def a_share_realistic(
        cls,
        *,
        initial_capital: float = 1_000_000.0,
        target_vol: float = 0.20,
        rebalance_freq: RebalanceFreq = "weekly",
        rebalance_buffer: float = 0.002,
        lot_size: int = 100,
        max_adv_pct: float | None = 0.05,
        commission_bps: float = 2.5,
        slippage_bps: float = 5.0,
        stamp_duty_bps: float = 5.0,
    ) -> SimConfig:
        """Preset modeling China A-share cash-account execution constraints."""
        return cls(
            initial_capital=initial_capital,
            target_vol=target_vol,
            use_instrument_vol_target=True,
            use_strategy_vol_target=True,
            max_leverage=1.0,
            allow_short=False,
            execution_price="next_open",
            rebalance_freq=rebalance_freq,
            rebalance_buffer=rebalance_buffer,
            lock_suspended=True,
            enforce_price_limits=True,
            lot_size=lot_size,
            max_adv_pct=max_adv_pct,
            commission_bps=commission_bps,
            slippage_bps=slippage_bps,
            stamp_duty_bps=stamp_duty_bps,
            trading_days_per_year=242,
        )


@dataclass
class BacktestResult:
    """Complete output of a backtest run, including state time-series and holdings."""

    name: str
    dates: pd.DatetimeIndex
    symbols: list[str]
    config: SimConfig
    portfolio: pd.DataFrame
    weights: np.ndarray
    exposures: np.ndarray
    target_exposures: np.ndarray
    units: np.ndarray
    metrics: dict[str, float]

    def weights_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.weights, index=self.dates, columns=self.symbols)

    def exposures_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.exposures, index=self.dates, columns=self.symbols)

    def units_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.units, index=self.dates, columns=self.symbols)

    def summary(self) -> pd.Series:
        return pd.Series(self.metrics, name=self.name)


def build_rebalance_mask(dates: pd.DatetimeIndex, freq: RebalanceFreq) -> np.ndarray:
    """Return a boolean mask indicating signal days that trigger rebalancing."""
    n = len(dates)
    if n == 0:
        return np.zeros(0, dtype=bool)
    if freq == "daily":
        return np.ones(n, dtype=bool)
    if freq == "biweekly":
        mask = np.zeros(n, dtype=bool)
        mask[::10] = True
        return mask

    mask = np.zeros(n, dtype=bool)
    mask[0] = True
    if freq == "weekly":
        iso = dates.isocalendar()
        keys = list(zip(iso.year.to_numpy(), iso.week.to_numpy()))
        for i in range(n - 1):
            if keys[i] != keys[i + 1]:
                mask[i] = True
        mask[-1] = True
    elif freq == "monthly":
        months = dates.month.to_numpy()
        years = dates.year.to_numpy()
        for i in range(n - 1):
            if years[i] != years[i + 1] or months[i] != months[i + 1]:
                mask[i] = True
        mask[-1] = True
    else:
        raise ValueError(f"Unsupported rebalance_freq: {freq!r}")
    return mask


def _apply_execution_constraints(
    prev_units: np.ndarray,
    raw_target_units: np.ndarray,
    exec_px: np.ndarray,
    capital_ref: float,
    traded_t: np.ndarray,
    limit_up_t: np.ndarray,
    limit_down_t: np.ndarray,
    amount_t: np.ndarray,
    config: SimConfig,
) -> np.ndarray:
    """Apply no-trade buffer, lot rounding, liquidity cap, price limits, and halts."""
    target = raw_target_units.copy()

    if config.rebalance_buffer > 0.0 and capital_ref > 0.0:
        curr_exp = (prev_units * exec_px) / capital_ref
        tgt_exp = (target * exec_px) / capital_ref
        keep = (prev_units != 0.0) & (target != 0.0) & (np.abs(tgt_exp - curr_exp) < config.rebalance_buffer)
        target = np.where(keep, prev_units, target)

    if config.lot_size > 1:
        lot = float(config.lot_size)
        is_buy = (target > prev_units) & (target > 0.0)
        is_partial_sell = (target < prev_units) & (target > 0.0)
        if np.any(is_buy):
            buy_lots = np.floor((target - prev_units) / lot) * lot
            target = np.where(is_buy, prev_units + buy_lots, target)
        if np.any(is_partial_sell):
            sell_lots = np.floor((prev_units - target) / lot) * lot
            target = np.where(is_partial_sell, prev_units - sell_lots, target)

    if config.max_adv_pct is not None:
        max_notional = config.max_adv_pct * amount_t
        valid_px = exec_px > 0.0
        max_delta = np.where(valid_px, max_notional / np.where(valid_px, exec_px, 1.0), 0.0)
        if config.lot_size > 1:
            lot = float(config.lot_size)
            max_delta = np.floor(max_delta / lot) * lot
        delta = np.clip(target - prev_units, -max_delta, max_delta)
        target = prev_units + delta

    if config.enforce_price_limits:
        blocked_buy = limit_up_t & (target > prev_units)
        blocked_sell = limit_down_t & (target < prev_units)
        target = np.where(blocked_buy | blocked_sell, prev_units, target)

    if config.lock_suspended:
        target = np.where(traded_t, target, prev_units)

    # Prevent new buys from breaching leverage/cash cap when existing holdings are locked.
    if not config.allow_short and config.max_leverage is not None and capital_ref > 0.0:
        max_notional_cap = config.max_leverage * capital_ref
        total_notional = float(np.sum(np.abs(target * exec_px)))
        if total_notional > max_notional_cap:
            buy_delta = np.maximum(target - prev_units, 0.0)
            buy_notional = float(np.sum(buy_delta * exec_px))
            base_notional = total_notional - buy_notional
            avail_buy = max(max_notional_cap - base_notional, 0.0)
            if buy_notional > 0.0:
                scale = avail_buy / buy_notional
                scaled_buy = buy_delta * scale
                if config.lot_size > 1:
                    lot = float(config.lot_size)
                    scaled_buy = np.floor(scaled_buy / lot) * lot
                target = np.where(buy_delta > 0.0, prev_units + scaled_buy, target)

    return target


def simulate_exposures(
    panel: MarketPanel,
    base_exposures: np.ndarray,
    config: SimConfig,
    *,
    name: str,
) -> BacktestResult:
    """Run a causal, O(T * N) NumPy simulation from pre-sized target exposures."""
    n_dates, n_symbols = panel.n_dates, panel.n_symbols
    if base_exposures.shape != (n_dates, n_symbols):
        raise ValueError(
            f"base_exposures shape {base_exposures.shape} does not match panel {(n_dates, n_symbols)}"
        )

    exposures_in = np.where(
        panel.eligible & np.isfinite(base_exposures),
        base_exposures,
        0.0,
    )
    if not config.allow_short:
        exposures_in = np.maximum(exposures_in, 0.0)

    open_px = panel.open
    close_px = panel.close
    returns = panel.returns
    traded = panel.traded
    amount = panel.amount
    rebalance_mask = build_rebalance_mask(panel.dates, config.rebalance_freq)

    capital = np.zeros(n_dates, dtype=np.float64)
    gross_pnl_arr = np.zeros(n_dates, dtype=np.float64)
    cost_arr = np.zeros(n_dates, dtype=np.float64)
    pnl_arr = np.zeros(n_dates, dtype=np.float64)
    nominal_arr = np.zeros(n_dates, dtype=np.float64)
    leverage_arr = np.zeros(n_dates, dtype=np.float64)
    open_leverage_arr = np.zeros(n_dates, dtype=np.float64)
    turnover_arr = np.zeros(n_dates, dtype=np.float64)
    nominal_ret_arr = np.zeros(n_dates, dtype=np.float64)
    capital_ret_arr = np.zeros(n_dates, dtype=np.float64)
    strat_scalar_arr = np.full(n_dates, config.init_strat_scalar, dtype=np.float64)

    units = np.zeros((n_dates, n_symbols), dtype=np.float64)
    weights = np.zeros((n_dates, n_symbols), dtype=np.float64)
    realized_exposures = np.zeros((n_dates, n_symbols), dtype=np.float64)
    target_exposures = np.zeros((n_dates, n_symbols), dtype=np.float64)

    prev_units = np.zeros(n_symbols, dtype=np.float64)
    prev_weights = np.zeros(n_symbols, dtype=np.float64)
    prev_close = np.zeros(n_symbols, dtype=np.float64)
    prev_capital = config.initial_capital
    prev_leverage = 0.0

    # Initialize EWMA daily variance at the target variance to avoid cold-start distortion.
    ewma_var = (config.target_vol**2) / config.trading_days_per_year
    ewma_scalar = config.init_strat_scalar
    strat_scalar = config.init_strat_scalar
    sqrt_ann = float(np.sqrt(config.trading_days_per_year))

    one_way_bps = (config.commission_bps + config.slippage_bps) / 1e4
    stamp_bps = config.stamp_duty_bps / 1e4
    has_costs = (one_way_bps > 0.0) or (stamp_bps > 0.0)
    use_next_open = config.execution_price == "next_open"

    def _update_vol_scalar(gross_cap_ret: float, active_lev: float) -> None:
        nonlocal ewma_var, ewma_scalar, strat_scalar
        if config.use_strategy_vol_target and active_lev > 0.0:
            ewma_var = (
                config.ewma_alpha * (gross_cap_ret**2)
                + (1.0 - config.ewma_alpha) * ewma_var
            )
            ewma_scalar = (
                config.ewma_alpha * strat_scalar
                + (1.0 - config.ewma_alpha) * ewma_scalar
            )
            ann_realized_vol = float(np.sqrt(max(ewma_var, 0.0))) * sqrt_ann
            if ann_realized_vol > 1e-8:
                raw_scalar = (config.target_vol / ann_realized_vol) * ewma_scalar
                strat_scalar = float(
                    np.clip(raw_scalar, config.min_strat_scalar, config.max_strat_scalar)
                )

    def _scale_exposure(raw_exp: np.ndarray, scalar: float) -> np.ndarray:
        eff = raw_exp * scalar
        if config.max_leverage is not None:
            gross_lev = float(np.sum(np.abs(eff)))
            if gross_lev > config.max_leverage:
                eff = eff * (config.max_leverage / gross_lev)
        return eff

    for t in range(n_dates):
        close_t = close_px[t]
        open_t = open_px[t]
        traded_t = traded[t]
        safe_close_t = np.where(np.isfinite(close_t) & (close_t > 0.0), close_t, prev_close if t > 0 else 0.0)
        fallback_open_t = prev_close if t > 0 else safe_close_t
        fallback_open_t = np.where(fallback_open_t > 0.0, fallback_open_t, safe_close_t)
        # Anchor suspended/non-traded bars at previous close so stale open values never create fake gaps.
        safe_open_t = np.where(traded_t & np.isfinite(open_t) & (open_t > 0.0), open_t, fallback_open_t)
        open_lev_t = 0.0

        if not use_next_open:
            # Close execution: mark-to-market previous positions, then rebalance at close_t.
            if t == 0:
                gross_pnl = 0.0
                nom_ret = 0.0
                capital_before_trade = prev_capital
            else:
                gross_pnl = float(np.dot(prev_units, safe_close_t - prev_close))
                nom_ret = float(np.dot(prev_weights, returns[t]))
                gross_cap_ret = (gross_pnl / prev_capital) if prev_capital > 0.0 else 0.0
                capital_before_trade = prev_capital + gross_pnl
                _update_vol_scalar(gross_cap_ret, prev_leverage)

            strat_scalar_arr[t] = strat_scalar
            eff_exp = _scale_exposure(exposures_in[t], strat_scalar)
            target_exposures[t] = eff_exp

            if rebalance_mask[t] and capital_before_trade > 0.0:
                valid_px = safe_close_t > 0.0
                raw_target_units = np.where(
                    valid_px,
                    (eff_exp * capital_before_trade) / np.where(valid_px, safe_close_t, 1.0),
                    0.0,
                )
                new_units = _apply_execution_constraints(
                    prev_units,
                    raw_target_units,
                    safe_close_t,
                    capital_before_trade,
                    traded_t,
                    panel.limit_up[t],
                    panel.limit_down[t],
                    amount[t],
                    config,
                )
            elif capital_before_trade <= 0.0:
                new_units = np.zeros(n_symbols, dtype=np.float64)
            else:
                new_units = prev_units

            exec_px = safe_close_t
            delta_units = new_units - prev_units
            buy_notional = float(np.sum(np.maximum(delta_units, 0.0) * exec_px))
            sell_notional = float(np.sum(np.maximum(-delta_units, 0.0) * exec_px))
            traded_notional = buy_notional + sell_notional
            cost = traded_notional * one_way_bps + sell_notional * stamp_bps if has_costs else 0.0
            net_capital = max(capital_before_trade - cost, 0.0)
        else:
            # Next-open execution: earn overnight gap on prev_units, trade at open_t, earn intraday on new_units.
            if t == 0:
                gross_pnl = 0.0
                nom_ret = 0.0
                cost = 0.0
                traded_notional = 0.0
                new_units = np.zeros(n_symbols, dtype=np.float64)
                net_capital = prev_capital
                open_lev_t = 0.0
                strat_scalar_arr[0] = strat_scalar
                target_exposures[0] = _scale_exposure(exposures_in[0], strat_scalar)
            else:
                overnight_pnl = float(np.dot(prev_units, safe_open_t - prev_close))
                capital_at_open = prev_capital + overnight_pnl
                pending_exp = target_exposures[t - 1]

                if rebalance_mask[t - 1] and capital_at_open > 0.0:
                    valid_px = safe_open_t > 0.0
                    raw_target_units = np.where(
                        valid_px,
                        (pending_exp * capital_at_open) / np.where(valid_px, safe_open_t, 1.0),
                        0.0,
                    )
                    new_units = _apply_execution_constraints(
                        prev_units,
                        raw_target_units,
                        safe_open_t,
                        capital_at_open,
                        traded_t,
                        panel.limit_up_open[t],
                        panel.limit_down_open[t],
                        amount[t],
                        config,
                    )
                elif capital_at_open <= 0.0:
                    new_units = np.zeros(n_symbols, dtype=np.float64)
                else:
                    new_units = prev_units

                delta_units = new_units - prev_units
                buy_notional = float(np.sum(np.maximum(delta_units, 0.0) * safe_open_t))
                sell_notional = float(np.sum(np.maximum(-delta_units, 0.0) * safe_open_t))
                traded_notional = buy_notional + sell_notional
                cost = traded_notional * one_way_bps + sell_notional * stamp_bps if has_costs else 0.0

                intraday_pnl = float(np.dot(new_units, safe_close_t - safe_open_t))
                gross_pnl = overnight_pnl + intraday_pnl
                net_capital = max(prev_capital + gross_pnl - cost, 0.0)

                gross_cap_ret = (gross_pnl / prev_capital) if prev_capital > 0.0 else 0.0
                open_notional = float(np.sum(np.abs(new_units * safe_open_t)))
                open_lev_t = (open_notional / capital_at_open) if capital_at_open > 0.0 else 0.0
                active_lev = max(prev_leverage, (open_notional / prev_capital) if prev_capital > 0.0 else 0.0)
                nom_ret = (gross_cap_ret / active_lev) if active_lev > 0.0 else 0.0

                _update_vol_scalar(gross_cap_ret, active_lev)
                strat_scalar_arr[t] = strat_scalar
                target_exposures[t] = _scale_exposure(exposures_in[t], strat_scalar)

        net_pnl = net_capital - prev_capital
        net_cap_ret = (net_pnl / prev_capital) if prev_capital > 0.0 else 0.0
        turnover_t = (traded_notional / prev_capital) if prev_capital > 0.0 else 0.0

        pos_notional = new_units * safe_close_t
        nominal_t = float(np.sum(np.abs(pos_notional)))
        leverage_t = (nominal_t / net_capital) if net_capital > 0.0 else 0.0
        weights_t = (pos_notional / nominal_t) if nominal_t > 0.0 else np.zeros(n_symbols, dtype=np.float64)
        exp_t = (pos_notional / net_capital) if net_capital > 0.0 else np.zeros(n_symbols, dtype=np.float64)

        capital[t] = net_capital
        gross_pnl_arr[t] = gross_pnl
        cost_arr[t] = cost
        pnl_arr[t] = net_pnl
        nominal_arr[t] = nominal_t
        leverage_arr[t] = leverage_t
        open_leverage_arr[t] = open_lev_t if use_next_open else leverage_t
        turnover_arr[t] = turnover_t
        nominal_ret_arr[t] = nom_ret
        capital_ret_arr[t] = net_cap_ret

        units[t] = new_units
        weights[t] = weights_t
        realized_exposures[t] = exp_t

        prev_units = new_units
        prev_weights = weights_t
        prev_close = safe_close_t
        prev_capital = net_capital
        prev_leverage = leverage_t

    portfolio_df = pd.DataFrame(
        {
            "capital": capital,
            "pnl": pnl_arr,
            "gross_pnl": gross_pnl_arr,
            "cost": cost_arr,
            "nominal": nominal_arr,
            "leverage": leverage_arr,
            "open_leverage": open_leverage_arr,
            "turnover": turnover_arr,
            "nominal_return": nominal_ret_arr,
            "capital_return": capital_ret_arr,
            "strat_scalar": strat_scalar_arr,
        },
        index=panel.dates,
    )

    metrics = compute_metrics(
        portfolio_df,
        trading_days_per_year=config.trading_days_per_year,
        risk_free_rate=config.risk_free_rate,
    )

    return BacktestResult(
        name=name,
        dates=panel.dates,
        symbols=panel.symbols,
        config=config,
        portfolio=portfolio_df,
        weights=weights,
        exposures=realized_exposures,
        target_exposures=target_exposures,
        units=units,
        metrics=metrics,
    )


class BaseAlpha(ABC):
    """Abstract base class for vectorized alpha strategies.

    Subclasses implement only `compute_forecasts(panel)` returning a (T, N) array
    or DataFrame of raw signal scores. Masking, volatility targeting, execution
    constraints, and PnL accounting are handled uniformly by the engine.
    """

    name: str = "BaseAlpha"

    @abstractmethod
    def compute_forecasts(self, panel: MarketPanel) -> ArrayLike2D:
        """Compute raw (T, N) alpha forecasts aligned with `panel`."""

    def run(
        self,
        panel: MarketPanel,
        config: SimConfig | None = None,
    ) -> BacktestResult:
        """Execute a full vectorized backtest on `panel`."""
        cfg = config or SimConfig()
        raw_forecasts = to_array(self.compute_forecasts(panel))
        if raw_forecasts.shape != (panel.n_dates, panel.n_symbols):
            raise ValueError(
                f"{self.name}.compute_forecasts returned {raw_forecasts.shape}, "
                f"expected {(panel.n_dates, panel.n_symbols)}"
            )

        forecasts = np.where(panel.eligible & np.isfinite(raw_forecasts), raw_forecasts, 0.0)
        if not cfg.allow_short:
            forecasts = np.maximum(forecasts, 0.0)

        chip_sum = np.sum(np.abs(forecasts), axis=1, keepdims=True)
        scaled = np.divide(
            forecasts,
            np.where(chip_sum > 0.0, chip_sum, 1.0),
            out=np.zeros_like(forecasts),
            where=chip_sum > 0.0,
        )

        if cfg.use_instrument_vol_target:
            daily_target_vol = cfg.target_vol / float(np.sqrt(cfg.trading_days_per_year))
            valid_vol = np.isfinite(panel.volatility) & (panel.volatility > 0.0)
            base_exposures = np.where(
                valid_vol,
                scaled * (daily_target_vol / np.where(valid_vol, panel.volatility, 1.0)),
                0.0,
            )
        else:
            base_exposures = scaled

        return simulate_exposures(panel, base_exposures, cfg, name=self.name)
