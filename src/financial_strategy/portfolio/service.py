"""Turn a price history into a daily capital allocation."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta

import polars as pl

from financial_strategy.portfolio.estimates import scale_estimates
from financial_strategy.portfolio.market import (
    ReturnPanel,
    build_return_panel,
    download_closes,
    normalize_prices,
)
from financial_strategy.portfolio.optimize import (
    Allocation,
    PortfolioRequest,
    allocation_trades,
    apply_share_orders,
    investable_view,
    optimize_from_estimates,
)


def allocate_portfolio(
    prices: pl.DataFrame,
    request: PortfolioRequest,
    *,
    as_of: date | None = None,
) -> Allocation:
    """Allocate `request.capital` using prices available on `as_of`."""

    request.validate()
    panel = build_return_panel(
        prices,
        as_of=as_of,
        lookback=request.lookback,
        min_observations=request.min_observations,
    )
    return _allocate_panel(panel, request)


def download_portfolio_prices(
    symbols: list[str],
    request: PortfolioRequest,
    *,
    as_of: date | None = None,
) -> pl.DataFrame:
    """Download enough adjusted history for one allocation window."""

    end = as_of or date.today()
    start = end - timedelta(days=max(request.lookback * 2, 400))
    return download_closes(symbols, start=start, end=end)


def walk_forward(
    prices: pl.DataFrame,
    request: PortfolioRequest,
    *,
    start: date,
    end: date | None = None,
) -> list[dict]:
    """Re-allocate at each session from `start` through `end` using only past prices."""

    request.validate()
    frame = normalize_prices(prices)
    if end is not None:
        frame = frame.filter(pl.col("session") <= end)
    sessions = [
        session
        for session in frame.get_column("session").unique().sort().to_list()
        if session >= start and (end is None or session <= end)
    ]
    rows: list[dict] = []
    previous: dict[str, float] = {}
    seen: set[date] = set()
    for session in sessions:
        try:
            allocation = allocate_portfolio(frame, request, as_of=session)
        except ValueError:
            continue
        if allocation.as_of is None or allocation.as_of in seen or allocation.as_of < start:
            continue
        seen.add(allocation.as_of)
        payload = allocation.to_dict()
        payload["trades"] = allocation_trades(previous, allocation)
        book = allocation.orders if allocation.orders is not None else allocation.holdings
        previous = {item.symbol: item.dollars for item in book}
        rows.append(payload)
    return rows


def _allocate_panel(panel: ReturnPanel, request: PortfolioRequest) -> Allocation:
    estimates = scale_estimates(
        panel.returns,
        trading_days=request.trading_days,
        shrink_covariance=request.shrink_covariance,
        shrink_means=request.shrink_means,
    )
    stock_symbols, mean, covariance, benchmarks = investable_view(
        estimates.mean, estimates.covariance, panel.symbols, request.benchmark
    )
    allocation = optimize_from_estimates(
        mean, covariance, stock_symbols, request, benchmarks
    )
    notes = allocation.notes
    if panel.dropped:
        preview = ", ".join(
            f"{symbol} ({reason})" for symbol, reason in sorted(panel.dropped.items())[:8]
        )
        extra = "" if len(panel.dropped) <= 8 else f", and {len(panel.dropped) - 8} more"
        notes = (
            *notes,
            f"Dropped symbols with incomplete prices: {preview}{extra}.",
        )
    allocation = replace(
        allocation,
        as_of=panel.as_of,
        observations=estimates.observations,
        covariance_shrinkage=estimates.covariance_shrinkage,
        mean_weight_on_sample=estimates.mean_weight_on_sample,
        window_start=panel.window_start,
        window_end=panel.window_end,
        dropped_symbols=tuple(sorted(panel.dropped.items())),
        notes=notes,
    )
    return apply_share_orders(
        allocation,
        mean,
        covariance,
        stock_symbols,
        panel.last_prices,
        request,
    )
