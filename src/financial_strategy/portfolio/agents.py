"""Allocation agents compared in the weekly portfolio simulations."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from financial_strategy.portfolio.estimates import scale_estimates
from financial_strategy.portfolio.optimize import (
    PortfolioRequest,
    _min_variance_weights,
    _sharpe,
    _volatility,
    optimize_from_estimates,
)

AllocationFn = Callable[[np.ndarray, list[str], PortfolioRequest], np.ndarray]


@dataclass(frozen=True)
class AllocationAgent:
    """One rule that turns a trailing daily-return window into capital weights."""

    name: str
    description: str
    allocate: AllocationFn


def default_agents() -> tuple[AllocationAgent, ...]:
    """Target matcher plus fully invested and cash baselines."""

    return (
        AllocationAgent(
            name="target",
            description=(
                "Matches the weekly return and volatility targets with at most "
                "the name limit, and leaves the rest in cash."
            ),
            allocate=allocate_target,
        ),
        AllocationAgent(
            name="equal_weight",
            description=(
                "Splits the capital equally across the highest-Sharpe names, "
                "up to the name limit."
            ),
            allocate=allocate_equal_weight,
        ),
        AllocationAgent(
            name="min_variance",
            description=(
                "Holds the lowest-volatility names at long-only minimum-variance weights."
            ),
            allocate=allocate_min_variance,
        ),
        AllocationAgent(
            name="cash",
            description="Holds only cash.",
            allocate=allocate_cash,
        ),
    )


def allocate_target(
    returns: np.ndarray,
    symbols: list[str],
    request: PortfolioRequest,
) -> np.ndarray:
    """Weekly target match. The search shortlist is capped so repeated weeks stay cheap."""

    estimates = _estimates(returns, request)
    fast = replace(request, shortlist_size=min(request.shortlist_size, 8))
    allocation = optimize_from_estimates(
        estimates.mean, estimates.covariance, symbols, fast
    )
    weights = np.zeros(len(symbols))
    index = {symbol: position for position, symbol in enumerate(symbols)}
    for holding in allocation.holdings:
        weights[index[holding.symbol]] = holding.weight
    return weights


def allocate_equal_weight(
    returns: np.ndarray,
    symbols: list[str],
    request: PortfolioRequest,
) -> np.ndarray:
    estimates = _estimates(returns, request)
    sharpe = _sharpe(estimates.mean, _volatility(estimates.covariance), request.cash_rate)
    count = min(request.max_names, len(symbols))
    chosen = np.argsort(-sharpe, kind="mergesort")[:count]
    weights = np.zeros(len(symbols))
    weights[chosen] = 1.0 / count
    return weights


def allocate_min_variance(
    returns: np.ndarray,
    symbols: list[str],
    request: PortfolioRequest,
) -> np.ndarray:
    estimates = _estimates(returns, request)
    volatility = _volatility(estimates.covariance)
    count = min(request.max_names, len(symbols))
    chosen = np.argsort(volatility, kind="mergesort")[:count]
    subset = estimates.covariance[np.ix_(chosen, chosen)]
    weights = np.zeros(len(symbols))
    weights[chosen] = _min_variance_weights(subset)
    return weights


def allocate_cash(
    returns: np.ndarray,
    symbols: list[str],
    request: PortfolioRequest,
) -> np.ndarray:
    del returns, request
    return np.zeros(len(symbols))


def _estimates(returns: np.ndarray, request: PortfolioRequest):
    return scale_estimates(
        returns,
        trading_days=request.trading_days,
        shrink_covariance=request.shrink_covariance,
        shrink_means=request.shrink_means,
    )
