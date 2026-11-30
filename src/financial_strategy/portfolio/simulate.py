"""Compare allocation agents on historical blocks and bootstrap market paths.

Each decision uses only the trailing lookback of daily returns. The book is then
held for one week. A simulation is a sequence of those weeks. Historical
simulations walk forward through the real sequence. Bootstrap simulations
rebuild a path by resampling whole weeks of the cross-section together, so
stocks keep the dependence they had in the sample.

Agents are ranked by the average distance between realized weekly return and
volatility and the user's two targets. Terminal wealth is reported beside that
score.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, replace

import numpy as np
import polars as pl

from financial_strategy.portfolio.agents import AllocationAgent, default_agents
from financial_strategy.portfolio.estimates import scale_estimates
from financial_strategy.portfolio.market import build_return_panel
from financial_strategy.portfolio.optimize import PortfolioRequest, optimize_from_estimates


@dataclass(frozen=True)
class SimulationSpec:
    """How many paths to run, and how long each path is scored."""

    n_simulations: int = 8
    horizon_weeks: int = 8
    seed: int = 0

    def validate(self) -> None:
        if (
            isinstance(self.n_simulations, bool)
            or not isinstance(self.n_simulations, int)
            or self.n_simulations < 1
        ):
            raise ValueError("n_simulations must be a positive integer")
        if (
            isinstance(self.horizon_weeks, bool)
            or not isinstance(self.horizon_weeks, int)
            or self.horizon_weeks < 1
        ):
            raise ValueError("horizon_weeks must be a positive integer")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")


def simulate_prices(
    prices: pl.DataFrame,
    request: PortfolioRequest,
    spec: SimulationSpec,
    agents: tuple[AllocationAgent, ...] | None = None,
) -> dict:
    """Align prices, then compare agents on historical and bootstrap weeks."""

    request.validate()
    spec.validate()
    panel = build_return_panel(
        prices,
        as_of=None,
        lookback=10**6,
        min_observations=request.min_observations,
    )
    report = simulate_returns(
        panel.returns,
        panel.symbols,
        request,
        spec,
        agents,
    )
    report["as_of"] = panel.as_of.isoformat()
    report["window_start"] = panel.window_start.isoformat()
    report["window_end"] = panel.window_end.isoformat()
    report["symbols"] = len(panel.symbols)
    report["dropped_symbols"] = [
        {"symbol": symbol, "reason": reason} for symbol, reason in sorted(panel.dropped.items())
    ]
    return report


def simulate_returns(
    returns: np.ndarray,
    symbols: list[str],
    request: PortfolioRequest,
    spec: SimulationSpec | None = None,
    agents: tuple[AllocationAgent, ...] | None = None,
) -> dict:
    """Compare agents on one return panel. `returns` is daily simple returns, shape (T, N)."""

    request.validate()
    spec = spec or SimulationSpec()
    spec.validate()
    _validate_window(request)
    history = np.asarray(returns, dtype=float)
    if history.ndim != 2 or history.shape[1] != len(symbols):
        raise ValueError("returns must have one column per symbol")
    if len(symbols) != len(set(symbols)):
        raise ValueError("symbols must be unique")
    if not np.isfinite(history).all():
        raise ValueError("returns must be finite")
    week = request.trading_days
    if history.shape[0] < week:
        raise ValueError("returns must contain at least one full week")
    roster = agents if agents is not None else default_agents()
    if not roster:
        raise ValueError("at least one agent is required")
    names = [agent.name for agent in roster]
    if len(names) != len(set(names)):
        raise ValueError("agent names must be unique")

    simulations = [
        _run_path(roster, history, symbols, request, starts, kind="historical", identifier=index)
        for index, starts in enumerate(_historical_starts(history.shape[0], request, spec))
    ]
    rng = np.random.default_rng(spec.seed)
    blocks = _week_blocks(history, week)
    path_days = request.lookback + spec.horizon_weeks * week
    for index in range(spec.n_simulations):
        path = _bootstrap_path(blocks, path_days, rng)
        starts = list(
            range(request.lookback, request.lookback + spec.horizon_weeks * week, week)
        )
        simulations.append(
            _run_path(
                roster,
                path,
                symbols,
                request,
                starts,
                kind="bootstrap",
                identifier=index,
            )
        )
    return {
        "targets": {
            "return": request.target_return,
            "volatility": request.target_volatility,
            "horizon": "weekly",
            "trading_days": week,
        },
        "capital": request.capital,
        "max_names": request.max_names,
        "cash_rate": request.cash_rate,
        "lookback": request.lookback,
        "horizon_weeks": spec.horizon_weeks,
        "seed": spec.seed,
        "summary": {
            "overall": _aggregate(simulations, names),
            "historical": _aggregate(
                [row for row in simulations if row["kind"] == "historical"], names
            ),
            "bootstrap": _aggregate(
                [row for row in simulations if row["kind"] == "bootstrap"], names
            ),
        },
        "simulations": simulations,
    }


def _validate_window(request: PortfolioRequest) -> None:
    if request.cash_rate <= -1:
        raise ValueError("cash_rate must be greater than -1")
    if request.lookback < request.trading_days:
        raise ValueError("lookback must cover at least one week")
    if request.lookback < request.min_observations:
        raise ValueError("lookback must be at least min_observations")


def _historical_starts(
    n_days: int, request: PortfolioRequest, spec: SimulationSpec
) -> list[list[int]]:
    week = request.trading_days
    starts = list(range(request.lookback, n_days - week + 1, week))
    groups = []
    width = spec.horizon_weeks
    for offset in range(0, len(starts) - width + 1, width):
        groups.append(starts[offset : offset + width])
    return groups


def _week_blocks(returns: np.ndarray, week: int) -> np.ndarray:
    usable = (returns.shape[0] // week) * week
    if usable < week:
        raise ValueError("returns must contain at least one full week")
    return returns[:usable].reshape(-1, week, returns.shape[1])


def _bootstrap_path(blocks: np.ndarray, n_days: int, rng: np.random.Generator) -> np.ndarray:
    week = blocks.shape[1]
    count = math.ceil(n_days / week)
    chosen = rng.integers(0, blocks.shape[0], size=count)
    return blocks[chosen].reshape(-1, blocks.shape[2])[:n_days]


def _run_path(
    agents: tuple[AllocationAgent, ...],
    returns: np.ndarray,
    symbols: list[str],
    request: PortfolioRequest,
    starts: list[int],
    *,
    kind: str,
    identifier: int,
) -> dict:
    week = request.trading_days
    payload = {"id": identifier, "kind": kind, "weeks": len(starts), "agents": {}}
    for agent in agents:
        weekly: list[float] = []
        name_counts: list[int] = []
        turnovers: list[float] = []
        previous = np.zeros(returns.shape[1])
        for start in starts:
            window = returns[start - request.lookback : start]
            try:
                raw = agent.allocate(window, symbols, request)
            except ValueError as exc:
                raise ValueError(f"agent {agent.name} failed: {exc}") from exc
            weights = _feasible_weights(raw, returns.shape[1])
            outcome = _weekly_portfolio_return(
                weights, returns[start : start + week], request.cash_rate
            )
            weekly.append(outcome)
            name_counts.append(int(np.count_nonzero(weights > 1e-8)))
            turnovers.append(0.5 * float(np.abs(weights - previous).sum()))
            previous = weights
        payload["agents"][agent.name] = _path_metrics(
            weekly, name_counts, turnovers, request
        )
    return payload


def _weekly_portfolio_return(
    weights: np.ndarray, week_returns: np.ndarray, cash_rate: float
) -> float:
    cash = 1.0 - float(weights.sum())
    daily_cash = 0.0 if cash_rate == 0 else (1.0 + cash_rate) ** (1.0 / len(week_returns)) - 1.0
    growth = 1.0
    for day in week_returns:
        growth *= 1.0 + float(weights @ day) + cash * daily_cash
    return growth - 1.0


def _feasible_weights(weights: np.ndarray, count: int) -> np.ndarray:
    values = np.asarray(weights, dtype=float)
    if values.shape != (count,):
        raise ValueError("agent weights must have one value per symbol")
    if not np.isfinite(values).all():
        raise ValueError("agent weights must be finite")
    values = np.clip(values, 0.0, None)
    total = float(values.sum())
    if total > 1.0:
        values = values / total
    return values


def _path_metrics(
    weekly: list[float],
    name_counts: list[int],
    turnovers: list[float],
    request: PortfolioRequest,
) -> dict:
    series = np.asarray(weekly, dtype=float)
    realized_return = float(series.mean())
    realized_volatility = float(series.std(ddof=0))
    return_gap = realized_return - request.target_return
    volatility_gap = realized_volatility - request.target_volatility
    wealth = request.capital
    for value in series:
        wealth *= 1.0 + float(value)
    return {
        "realized_return": realized_return,
        "realized_volatility": realized_volatility,
        "return_gap": return_gap,
        "volatility_gap": volatility_gap,
        "target_distance": math.sqrt(return_gap**2 + volatility_gap**2),
        "terminal_wealth": round(wealth, 2),
        "average_names": float(np.mean(name_counts)),
        "average_turnover": float(np.mean(turnovers)),
        "weekly_returns": weekly,
    }


def _aggregate(simulations: list[dict], names: list[str]) -> dict:
    if not simulations:
        return {"simulations": 0, "ranking": [], "agents": []}
    rows = {name: [simulation["agents"][name] for simulation in simulations] for name in names}
    wins = {name: 0 for name in names}
    for simulation in simulations:
        distances = {
            name: simulation["agents"][name]["target_distance"] for name in names
        }
        best = min(distances.values())
        for name, distance in distances.items():
            if distance <= best + 1e-12:
                wins[name] += 1
    agents = []
    for name in names:
        sample = rows[name]
        agents.append(
            {
                "name": name,
                "simulations": len(sample),
                "wins": wins[name],
                "mean_realized_return": _mean(sample, "realized_return"),
                "std_realized_return": _std(sample, "realized_return"),
                "mean_realized_volatility": _mean(sample, "realized_volatility"),
                "std_realized_volatility": _std(sample, "realized_volatility"),
                "mean_target_distance": _mean(sample, "target_distance"),
                "std_target_distance": _std(sample, "target_distance"),
                "mean_terminal_wealth": round(_mean(sample, "terminal_wealth"), 2),
                "std_terminal_wealth": round(_std(sample, "terminal_wealth"), 2),
                "mean_names": _mean(sample, "average_names"),
                "mean_turnover": _mean(sample, "average_turnover"),
            }
        )
    ranking = [
        item["name"]
        for item in sorted(agents, key=lambda item: (item["mean_target_distance"], item["name"]))
    ]
    return {"simulations": len(simulations), "ranking": ranking, "agents": agents}


def default_user_targets(count: int = 20) -> list[tuple[float, float]]:
    """Weekly (return, volatility) pairs, every return above 0. The default is a 5 by 4 grid."""

    if isinstance(count, bool) or not isinstance(count, int) or count < 20:
        raise ValueError("count must be an integer of at least 20")
    returns = (0.001, 0.002, 0.005, 0.01, 0.02)
    volatilities = (0.01, 0.02, 0.05, 0.10)
    grid = [(ret, vol) for ret in returns for vol in volatilities]
    if count == len(grid):
        return grid
    extra = count - len(grid)
    side = math.ceil(math.sqrt(extra))
    more_returns = np.linspace(0.001, 0.03, side)
    more_vols = np.linspace(0.015, 0.12, side)
    extra_pairs = [
        (round(float(ret), 6), round(float(vol), 6))
        for ret in more_returns
        for vol in more_vols
    ]
    return [*grid, *extra_pairs[:extra]]


def simulate_user_prices(
    prices: pl.DataFrame,
    request: PortfolioRequest,
    targets: list[tuple[float, float]],
    *,
    tolerance: float | None = None,
    progress: bool = False,
) -> dict:
    """Score many users on the realized weekly path of one price history."""

    request.validate()
    panel = build_return_panel(
        prices,
        as_of=None,
        lookback=10**6,
        min_observations=request.min_observations,
    )
    report = evaluate_users(
        panel.returns,
        panel.symbols,
        request,
        targets,
        tolerance=tolerance,
        progress=progress,
    )
    report["as_of"] = panel.as_of.isoformat()
    report["window_start"] = panel.window_start.isoformat()
    report["window_end"] = panel.window_end.isoformat()
    report["symbols"] = len(panel.symbols)
    return report


def evaluate_users(
    returns: np.ndarray,
    symbols: list[str],
    request: PortfolioRequest,
    targets: list[tuple[float, float]],
    *,
    tolerance: float | None = None,
    progress: bool = False,
) -> dict:
    """Hold each user's target-matching book for every real week, then compare.

    A user matches the market when the realized weekly return and volatility are
    both within `tolerance` of the equal-weight universe on the same weeks. A user
    matches their own target when both realized numbers are within `tolerance` of
    the return and volatility they asked for.
    """

    request.validate()
    _validate_window(request)
    history = np.asarray(returns, dtype=float)
    if history.ndim != 2 or history.shape[1] != len(symbols):
        raise ValueError("returns must have one column per symbol")
    if not np.isfinite(history).all():
        raise ValueError("returns must be finite")
    if len(targets) < 1:
        raise ValueError("at least one user target is required")
    band = request.tolerance if tolerance is None else tolerance
    if not math.isfinite(band) or band < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    week = request.trading_days
    starts = list(range(request.lookback, history.shape[0] - week + 1, week))
    if not starts:
        raise ValueError("price history is shorter than one scored week")
    user_requests = [
        replace(
            request,
            target_return=ret,
            target_volatility=vol,
            shortlist_size=min(request.shortlist_size, 8),
        )
        for ret, vol in targets
    ]
    for user_request in user_requests:
        user_request.validate()
    weekly = [[] for _ in user_requests]
    market_weekly: list[float] = []
    market_weights = np.full(history.shape[1], 1.0 / history.shape[1])
    for step, start in enumerate(starts, start=1):
        window = history[start - request.lookback : start]
        estimates = scale_estimates(
            window,
            trading_days=request.trading_days,
            shrink_covariance=request.shrink_covariance,
            shrink_means=request.shrink_means,
        )
        future = history[start : start + week]
        market_weekly.append(
            _weekly_portfolio_return(market_weights, future, request.cash_rate)
        )
        for index, user_request in enumerate(user_requests):
            allocation = optimize_from_estimates(
                estimates.mean, estimates.covariance, symbols, user_request
            )
            weights = _weights_from_allocation(allocation, symbols)
            weekly[index].append(
                _weekly_portfolio_return(weights, future, request.cash_rate)
            )
        if progress:
            print(f"scored week {step}/{len(starts)}", file=sys.stderr)
    market_return = float(np.mean(market_weekly))
    market_volatility = float(np.std(market_weekly, ddof=0))
    results = []
    matched_market = 0
    matched_target = 0
    for index, ((target_return, target_volatility), series) in enumerate(
        zip(targets, weekly, strict=True), start=1
    ):
        values = np.asarray(series, dtype=float)
        realized_return = float(values.mean())
        realized_volatility = float(values.std(ddof=0))
        wealth = request.capital
        for value in values:
            wealth *= 1.0 + float(value)
        matches_market = _within(realized_return, market_return, band) and _within(
            realized_volatility, market_volatility, band
        )
        matches_target = _within(realized_return, target_return, band) and _within(
            realized_volatility, target_volatility, band
        )
        matched_market += int(matches_market)
        matched_target += int(matches_target)
        results.append(
            {
                "user": index,
                "target_return": target_return,
                "target_volatility": target_volatility,
                "realized_return": realized_return,
                "realized_volatility": realized_volatility,
                "return_gap_vs_market": realized_return - market_return,
                "volatility_gap_vs_market": realized_volatility - market_volatility,
                "return_gap_vs_target": realized_return - target_return,
                "volatility_gap_vs_target": realized_volatility - target_volatility,
                "matches_market": matches_market,
                "matches_own_target": matches_target,
                "terminal_wealth": round(wealth, 2),
            }
        )
    return {
        "users": len(results),
        "weeks": len(starts),
        "tolerance": band,
        "market": {
            "name": "equal_weight_universe",
            "realized_return": market_return,
            "realized_volatility": market_volatility,
        },
        "matched_market": matched_market,
        "matched_own_target": matched_target,
        "results": results,
    }


def evaluate_index_days(prices: pl.DataFrame, request: PortfolioRequest, days: int) -> dict:
    """Score the last `days` sessions against one reference index.

    Each day's weights use only the trailing lookback. The weekly return target is
    the index's estimated return plus `target_return`. Volatility may be as high as
    the index's volatility plus `target_volatility`. A day is accurate when the
    realized excess over the index is at least that excess divided by the number of
    trading days in the week.
    """

    from financial_strategy.portfolio.optimize import BENCHMARKS, _benchmark_key, investable_view

    if isinstance(days, bool) or not isinstance(days, int) or days < 1:
        raise ValueError("days must be a positive integer")
    key = _benchmark_key(request.benchmark)
    if not key:
        raise ValueError("index scoring needs benchmark nasdaq or spx")
    _symbol, label = BENCHMARKS[key]
    panel = build_return_panel(
        prices,
        as_of=None,
        lookback=10**6,
        min_observations=request.min_observations,
    )
    if panel.returns.shape[0] < request.lookback + days:
        raise ValueError("not enough sessions for the lookback and the scored days")
    daily_excess_target = request.target_return / request.trading_days
    daily_slack = request.tolerance / request.trading_days
    scored = []
    hits = 0
    for offset in range(days):
        end = panel.returns.shape[0] - days + offset
        window = panel.returns[end - request.lookback : end]
        outcome = panel.returns[end]
        estimates = scale_estimates(
            window,
            trading_days=request.trading_days,
            shrink_covariance=request.shrink_covariance,
            shrink_means=request.shrink_means,
        )
        stock_symbols, mean, covariance, benchmarks = investable_view(
            estimates.mean, estimates.covariance, panel.symbols, request.benchmark
        )
        if benchmarks is None:
            raise ValueError(f"prices do not include the {label}")
        allocation = optimize_from_estimates(
            mean, covariance, stock_symbols, request, benchmarks
        )
        weights = _weights_from_allocation(allocation, stock_symbols)
        stock_pos = [panel.symbols.index(symbol) for symbol in stock_symbols]
        daily_cash = (1.0 + request.cash_rate) ** (1.0 / request.trading_days) - 1.0
        portfolio_return = float(weights @ outcome[stock_pos]) + (
            1.0 - float(weights.sum())
        ) * daily_cash
        index_return = float(outcome[panel.symbols.index(_symbol)])
        excess = portfolio_return - index_return
        day_ok = excess + daily_slack >= daily_excess_target
        hits += int(day_ok)
        index_volatility = float(benchmarks.variance[0]) ** 0.5
        scored.append(
            {
                "session": panel.return_sessions[end].isoformat(),
                "portfolio_return": portfolio_return,
                "index_return": index_return,
                "excess_return": excess,
                "daily_excess_target": daily_excess_target,
                "inside": day_ok,
                "holdings": [holding.symbol for holding in allocation.holdings],
                "cash_weight": allocation.cash_weight,
                "expected_return": allocation.expected_return,
                "expected_excess_return": allocation.expected_return - float(benchmarks.mean[0]),
                "expected_volatility": allocation.expected_volatility,
                "index_volatility": index_volatility,
                "volatility_cap": index_volatility + request.target_volatility,
            }
        )
    return {
        "days": days,
        "benchmark": label,
        "excess_return_target": request.target_return,
        "extra_volatility": request.target_volatility,
        "accurate_days": hits,
        "accuracy": hits / days,
        "results": scored,
    }


def _weights_from_allocation(allocation, symbols: list[str]) -> np.ndarray:
    weights = np.zeros(len(symbols))
    index = {symbol: position for position, symbol in enumerate(symbols)}
    for holding in allocation.holdings:
        weights[index[holding.symbol]] = holding.weight
    return _feasible_weights(weights, len(symbols))


def _within(actual: float, reference: float, tolerance: float) -> bool:
    return abs(actual - reference) <= tolerance


def _mean(rows: list[dict], key: str) -> float:
    return float(np.mean([row[key] for row in rows]))


def _std(rows: list[dict], key: str) -> float:
    return float(np.std([row[key] for row in rows], ddof=0))
