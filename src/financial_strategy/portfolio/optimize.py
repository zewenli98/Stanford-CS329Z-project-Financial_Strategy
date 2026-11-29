"""Choose at most K long-only stocks and a cash balance to match two targets.

The user supplies a weekly return target and a weekly volatility target, both
measured over 5 trading days. Cash earns `cash_rate` on that same weekly horizon
and has no volatility. Stock weights are
nonnegative and, together with cash, use exactly the capital: there is no
shorting and no leverage.

For a fully invested mix of a stock subset, cash moves the result on a straight
line from that mix to the cash rate. The cash fraction on that line is chosen
in closed form to minimize the sum of squared gaps to the two targets. Subsets
are searched exhaustively when the combination count is small, and otherwise
from a shortlist plus a forward-selection pass.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from itertools import combinations

import numpy as np

_LAMBDAS = np.geomspace(1e-2, 1e3, 12)
_FULL_ENUM_LIMIT = 2500
_LOSS_TOLERANCE = 1e-12


@dataclass(frozen=True)
class PortfolioRequest:
    """User capital, targets, and estimation window."""

    capital: float = 20_000.0
    target_return: float = 0.05
    target_volatility: float = 0.10
    benchmark: str = ""
    max_sigma: float = 1.0
    max_names: int = 5
    cash_rate: float = 0.0
    lookback: int = 252
    min_observations: int = 60
    shortlist_size: int = 12
    tolerance: float = 0.005
    trading_days: int = 5
    shrink_means: bool = True
    shrink_covariance: bool = True

    def validate(self) -> None:
        if not math.isfinite(self.capital) or self.capital <= 0:
            raise ValueError("capital must be a finite number above zero")
        if not math.isfinite(self.target_return):
            raise ValueError("target_return must be finite")
        if not math.isfinite(self.target_volatility):
            raise ValueError("target_volatility must be finite")
        if _benchmark_key(self.benchmark) == "" and self.target_volatility < 0:
            raise ValueError("target_volatility must be finite and nonnegative")
        if not math.isfinite(self.max_sigma) or self.max_sigma < 0:
            raise ValueError("max_sigma must be finite and nonnegative")
        if isinstance(self.max_names, bool) or not isinstance(self.max_names, int):
            raise ValueError("max_names must be a positive integer")
        if self.max_names < 1:
            raise ValueError("max_names must be a positive integer")
        if not math.isfinite(self.cash_rate):
            raise ValueError("cash_rate must be finite")
        if (
            isinstance(self.lookback, bool)
            or not isinstance(self.lookback, int)
            or self.lookback < 2
        ):
            raise ValueError("lookback must be an integer of at least 2")
        if (
            isinstance(self.min_observations, bool)
            or not isinstance(self.min_observations, int)
            or self.min_observations < 2
        ):
            raise ValueError("min_observations must be an integer of at least 2")
        if (
            isinstance(self.shortlist_size, bool)
            or not isinstance(self.shortlist_size, int)
            or self.shortlist_size < 1
        ):
            raise ValueError("shortlist_size must be a positive integer")
        if not math.isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative")
        if (
            isinstance(self.trading_days, bool)
            or not isinstance(self.trading_days, int)
            or self.trading_days < 1
        ):
            raise ValueError("trading_days must be a positive integer")


@dataclass(frozen=True)
class Holding:
    symbol: str
    weight: float
    dollars: float
    estimated_return: float
    estimated_volatility: float
    price: float | None = None
    shares: int | None = None


@dataclass(frozen=True)
class Allocation:
    """One capital mix, plus the same mix rounded to whole shares when prices exist."""

    holdings: tuple[Holding, ...]
    cash_weight: float
    cash_dollars: float
    expected_return: float
    expected_volatility: float
    return_gap: float
    volatility_gap: float
    targets_met: bool
    capital: float
    target_return: float
    target_volatility: float
    cash_rate: float
    max_names: int
    as_of: date | None = None
    observations: int | None = None
    covariance_shrinkage: float | None = None
    mean_weight_on_sample: float | None = None
    window_start: date | None = None
    window_end: date | None = None
    combinations_evaluated: int = 0
    exhaustive: bool = False
    dropped_symbols: tuple[tuple[str, str], ...] = ()
    notes: tuple[str, ...] = ()
    orders: tuple[Holding, ...] | None = None
    order_cash_dollars: float | None = None
    order_expected_return: float | None = None
    order_expected_volatility: float | None = None
    order_targets_met: bool | None = None
    max_sigma: float | None = None
    benchmark_sigmas: tuple[tuple[str, float], ...] = ()
    benchmark: str | None = None
    benchmark_return: float | None = None
    benchmark_volatility: float | None = None

    def to_dict(self) -> dict:
        payload = {
            "as_of": None if self.as_of is None else self.as_of.isoformat(),
            "capital": _round(self.capital, 2),
            "currency": "USD",
            "targets": {
                "return": self.target_return,
                "volatility": self.target_volatility,
                "benchmark": self.benchmark,
                "benchmark_return": None
                if self.benchmark_return is None
                else _round(self.benchmark_return, 6),
                "benchmark_volatility": None
                if self.benchmark_volatility is None
                else _round(self.benchmark_volatility, 6),
            },
            "cash_rate": self.cash_rate,
            "max_names": self.max_names,
            "model": {
                "expected_return": _round(self.expected_return, 6),
                "expected_volatility": _round(self.expected_volatility, 6),
                "return_gap": _round(self.return_gap, 6),
                "volatility_gap": _round(self.volatility_gap, 6),
                "targets_met": self.targets_met,
                "holdings": [_holding_dict(item) for item in self.holdings],
                "cash": {
                    "weight": _round(self.cash_weight, 6),
                    "dollars": _round(self.cash_dollars, 2),
                },
            },
            "estimates": {
                "observations": self.observations,
                "window_start": None
                if self.window_start is None
                else self.window_start.isoformat(),
                "window_end": None if self.window_end is None else self.window_end.isoformat(),
                "covariance_shrinkage": self.covariance_shrinkage,
                "mean_weight_on_sample": self.mean_weight_on_sample,
            },
            "search": {
                "combinations_evaluated": self.combinations_evaluated,
                "exhaustive": self.exhaustive,
            },
            "dropped_symbols": [
                {"symbol": symbol, "reason": reason} for symbol, reason in self.dropped_symbols
            ],
            "notes": list(self.notes),
        }
        if self.orders is not None:
            payload["orders"] = {
                "expected_return": None
                if self.order_expected_return is None
                else _round(self.order_expected_return, 6),
                "expected_volatility": None
                if self.order_expected_volatility is None
                else _round(self.order_expected_volatility, 6),
                "targets_met": self.order_targets_met,
                "holdings": [_holding_dict(item) for item in self.orders],
                "cash_dollars": None
                if self.order_cash_dollars is None
                else _round(self.order_cash_dollars, 2),
            }
        return payload


@dataclass(frozen=True)
class _Candidate:
    indices: tuple[int, ...]
    capital_weights: np.ndarray
    loss: float
    expected_return: float
    expected_volatility: float


def best_cash_fraction(
    risky_return: float,
    risky_volatility: float,
    cash_rate: float,
    target_return: float,
    target_volatility: float,
) -> float:
    """Cash-mix weight on the risky portfolio that minimizes squared target error.

    The result is the fraction of capital invested in the risky portfolio, in [0, 1].
    Portfolio return is `(1 - a) * cash_rate + a * risky_return` and portfolio
    volatility is `a * risky_volatility`.
    """

    excess = risky_return - cash_rate
    denominator = excess * excess + risky_volatility * risky_volatility
    if denominator <= 1e-18:
        return 0.0
    fraction = (
        (target_return - cash_rate) * excess + target_volatility * risky_volatility
    ) / denominator
    return float(min(1.0, max(0.0, fraction)))


@dataclass(frozen=True)
class BenchmarkSet:
    """One reference index, on the same weekly horizon as the stock estimates."""

    names: tuple[str, ...]
    mean: np.ndarray
    variance: np.ndarray
    covariance_with_stocks: np.ndarray

    def validate(self, n_stocks: int) -> None:
        mean = np.asarray(self.mean, dtype=float)
        variance = np.asarray(self.variance, dtype=float)
        link = np.asarray(self.covariance_with_stocks, dtype=float)
        if len(self.names) < 1 or len(set(self.names)) != len(self.names):
            raise ValueError("benchmark names must be unique and non-empty")
        if mean.shape != (len(self.names),) or variance.shape != (len(self.names),):
            raise ValueError("benchmark mean and variance must have one value per index")
        if link.shape != (len(self.names), n_stocks):
            raise ValueError(
                "benchmark covariance must have one row per index and one column per stock"
            )
        finite = np.isfinite(mean).all() and np.isfinite(variance).all() and np.isfinite(link).all()
        if not finite:
            raise ValueError("benchmark moments must be finite")
        if np.any(variance < 0):
            raise ValueError("benchmark variance must be nonnegative")


def tracking_variance(
    weights: np.ndarray,
    covariance: np.ndarray,
    benchmark_variance: float,
    covariance_with_stocks: np.ndarray,
) -> float:
    """Variance of portfolio return minus one index. Cash has variance zero."""

    variance = float(weights @ covariance @ weights)
    variance += float(benchmark_variance)
    variance -= 2.0 * float(weights @ covariance_with_stocks)
    return max(variance, 0.0)


def sigma_multiples(
    weights: np.ndarray, covariance: np.ndarray, benchmarks: BenchmarkSet
) -> list[tuple[str, float]]:
    """Tracking error of `weights` divided by each index's own volatility."""

    multiples = []
    for index, name in enumerate(benchmarks.names):
        error = math.sqrt(
            tracking_variance(
                weights,
                covariance,
                float(benchmarks.variance[index]),
                benchmarks.covariance_with_stocks[index],
            )
        )
        scale = math.sqrt(max(float(benchmarks.variance[index]), 0.0))
        multiples.append((name, 0.0 if scale <= 1e-12 else error / scale))
    return multiples


BENCHMARKS = {"spx": ("^GSPC", "S&P 500"), "nasdaq": ("^IXIC", "Nasdaq")}
INDEX_SYMBOLS = tuple(symbol for symbol, _label in BENCHMARKS.values())
INDEX_LABELS = {symbol: label for symbol, label in BENCHMARKS.values()}


def _benchmark_key(value: str) -> str:
    key = value.strip().lower()
    if key in {"", "none"}:
        return ""
    if key not in BENCHMARKS:
        raise ValueError("benchmark must be nasdaq, spx, or none")
    return key


def investable_view(
    mean: np.ndarray,
    covariance: np.ndarray,
    symbols: list[str],
    benchmark: str = "",
) -> tuple[list[str], np.ndarray, np.ndarray, BenchmarkSet | None]:
    """Drop index tickers from the investable set. A chosen index sets the target levels."""

    key = _benchmark_key(benchmark)
    index_symbols = set(INDEX_SYMBOLS)
    stock_pos = [index for index, symbol in enumerate(symbols) if symbol not in index_symbols]
    if not key and not any(symbol in index_symbols for symbol in symbols):
        return symbols, mean, covariance, None
    if not stock_pos:
        raise ValueError("no investable stocks besides the reference index")
    stock_index = np.asarray(stock_pos)
    stocks = [symbols[index] for index in stock_pos]
    stock_mean = mean[stock_index]
    stock_cov = covariance[np.ix_(stock_index, stock_index)]
    if not key:
        return stocks, stock_mean, stock_cov, None
    symbol, label = BENCHMARKS[key]
    if symbol not in symbols:
        raise ValueError(f"prices do not include {symbol} for the {label}")
    bench = symbols.index(symbol)
    benchmarks = BenchmarkSet(
        names=(label,),
        mean=np.array([float(mean[bench])]),
        variance=np.array([float(covariance[bench, bench])]),
        covariance_with_stocks=covariance[bench : bench + 1, stock_index],
    )
    return stocks, stock_mean, stock_cov, benchmarks


def optimize_from_estimates(
    mean: np.ndarray,
    covariance: np.ndarray,
    symbols: list[str],
    request: PortfolioRequest,
    benchmarks: BenchmarkSet | None = None,
) -> Allocation:
    """Find the closest long-only mix of at most `max_names` stocks and cash."""

    request.validate()
    mu, cov, names = _validate_estimates(mean, covariance, symbols)
    if benchmarks is not None:
        benchmarks.validate(len(names))
    count = len(names)
    limit = min(request.max_names, count)
    pool, exhaustive = _search_pool(count, limit, mu, cov, request, benchmarks)
    evaluated = 0
    best = _cash_candidate(count, request, mu, cov, benchmarks)

    def consider(candidate: _Candidate) -> None:
        nonlocal best
        if _better(candidate, best, names):
            best = candidate

    for size in range(1, limit + 1):
        for combo in combinations(pool, size):
            evaluated += 1
            consider(_best_on_subset(combo, mu, cov, request, benchmarks))
    if not exhaustive:
        greedy_pool = _greedy_pool(mu, cov, request, pool, benchmarks)
        selected: list[int] = []
        current_loss = best.loss
        for _ in range(limit):
            step: _Candidate | None = None
            step_symbol: int | None = None
            for index in greedy_pool:
                if index in selected:
                    continue
                evaluated += 1
                candidate = _best_on_subset(
                    tuple(sorted([*selected, index])), mu, cov, request, benchmarks
                )
                if step is None or _better(candidate, step, names):
                    step = candidate
                    step_symbol = index
            if step is None or step_symbol is None or step.loss >= current_loss - _LOSS_TOLERANCE:
                break
            selected.append(step_symbol)
            current_loss = step.loss
            consider(step)

    return _allocation_from_candidate(
        best,
        mu,
        cov,
        names,
        request,
        combinations_evaluated=evaluated,
        exhaustive=exhaustive,
        benchmarks=benchmarks,
    )


def apply_share_orders(
    allocation: Allocation,
    mean: np.ndarray,
    covariance: np.ndarray,
    symbols: list[str],
    prices: dict[str, float],
    request: PortfolioRequest,
) -> Allocation:
    """Buy whole shares with each model dollar amount and leave the residual in cash."""

    if not prices:
        return allocation
    symbol_index = {symbol: index for index, symbol in enumerate(symbols)}
    orders: list[Holding] = []
    spent_cents = 0
    unaffordable: list[str] = []
    for holding in allocation.holdings:
        price = prices.get(holding.symbol)
        shares, cost_cents = _whole_shares(holding.dollars, price)
        if shares <= 0 or cost_cents <= 0:
            unaffordable.append(holding.symbol)
            continue
        spent_cents += cost_cents
        orders.append(
            Holding(
                symbol=holding.symbol,
                weight=cost_cents / 100 / request.capital,
                dollars=cost_cents / 100,
                estimated_return=holding.estimated_return,
                estimated_volatility=holding.estimated_volatility,
                price=price,
                shares=shares,
            )
        )
    capital_cents = int(round(request.capital * 100))
    while orders and spent_cents > capital_cents:
        largest = max(range(len(orders)), key=lambda index: orders[index].dollars)
        order = orders[largest]
        price = order.price or 0.0
        current_cents = int(round(order.dollars * 100))
        reduced = (order.shares or 0) - 1
        if reduced <= 0 or price <= 0:
            spent_cents -= current_cents
            orders.pop(largest)
            continue
        reduced_cents = int(round(reduced * price * 100))
        spent_cents += reduced_cents - current_cents
        orders[largest] = Holding(
            symbol=order.symbol,
            weight=reduced_cents / 100 / request.capital,
            dollars=reduced_cents / 100,
            estimated_return=order.estimated_return,
            estimated_volatility=order.estimated_volatility,
            price=price,
            shares=reduced,
        )
    cash_cents = capital_cents - spent_cents
    if cash_cents < 0:
        raise ValueError("share costs exceed capital")
    weights = np.zeros(len(symbols))
    for order in orders:
        weights[symbol_index[order.symbol]] = order.dollars / request.capital
    expected_return, expected_volatility, _cash = _portfolio_stats(
        weights,
        np.asarray(mean, dtype=float),
        np.asarray(covariance, dtype=float),
        request.cash_rate,
    )
    return_gap = expected_return - request.target_return
    volatility_gap = expected_volatility - request.target_volatility
    notes = list(allocation.notes)
    if unaffordable:
        joined = ", ".join(unaffordable)
        notes.append(
            f"{joined} stayed in cash because one share costs more than the model allocation."
        )
    notes.append("Orders use whole shares. Unspent dollars stay in cash.")
    return _replace_orders(
        allocation,
        orders=tuple(orders),
        order_cash_dollars=cash_cents / 100,
        order_expected_return=expected_return,
        order_expected_volatility=expected_volatility,
        order_targets_met=(
            abs(return_gap) <= request.tolerance and abs(volatility_gap) <= request.tolerance
        ),
        notes=tuple(notes),
    )


def _whole_shares(dollars: float, price: float | None) -> tuple[int, int]:
    """Largest whole-share lot whose cent cost does not exceed `dollars`."""

    if price is None or not math.isfinite(price) or price <= 0 or dollars <= 0:
        return 0, 0
    shares = int(math.floor(dollars / price + 1e-9))
    while shares > 0 and int(round(shares * price * 100)) > int(round(dollars * 100)):
        shares -= 1
    if shares <= 0:
        return 0, 0
    return shares, int(round(shares * price * 100))


def allocation_trades(previous_dollars: dict[str, float], allocation: Allocation) -> list[dict]:
    """Dollar changes from the previous book to this one, using orders when present."""

    current = _book_dollars(allocation)
    symbols = sorted(set(previous_dollars) | set(current))
    trades = []
    for symbol in symbols:
        before = round(previous_dollars.get(symbol, 0.0), 2)
        after = round(current.get(symbol, 0.0), 2)
        delta = round(after - before, 2)
        if abs(delta) < 0.01:
            continue
        trades.append(
            {
                "symbol": symbol,
                "side": "buy" if delta > 0 else "sell",
                "dollars": abs(delta),
                "from_dollars": before,
                "to_dollars": after,
            }
        )
    return trades


def _book_dollars(allocation: Allocation) -> dict[str, float]:
    holdings = allocation.orders if allocation.orders is not None else allocation.holdings
    return {item.symbol: item.dollars for item in holdings}


def _replace_orders(allocation: Allocation, **changes) -> Allocation:
    from dataclasses import replace

    return replace(allocation, **changes)


def _validate_estimates(
    mean: np.ndarray, covariance: np.ndarray, symbols: list[str]
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    mu = np.asarray(mean, dtype=float)
    cov = np.asarray(covariance, dtype=float)
    if mu.ndim != 1 or cov.ndim != 2 or cov.shape != (len(mu), len(mu)):
        raise ValueError("mean and covariance shapes do not match")
    if len(symbols) != len(mu):
        raise ValueError("symbols and mean must have the same length")
    if not symbols:
        raise ValueError("at least one symbol is required")
    if len(set(symbols)) != len(symbols):
        raise ValueError("symbols must be unique")
    if any(not isinstance(symbol, str) or not symbol for symbol in symbols):
        raise ValueError("symbols must be non-empty strings")
    if not np.isfinite(mu).all() or not np.isfinite(cov).all():
        raise ValueError("mean and covariance must be finite")
    cov = 0.5 * (cov + cov.T)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    if np.any(eigenvalues < -1e-8):
        raise ValueError("covariance must be positive semidefinite")
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    cov = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
    return mu, cov, list(symbols)


def _search_pool(
    count: int,
    limit: int,
    mu: np.ndarray,
    cov: np.ndarray,
    request: PortfolioRequest,
    benchmarks: BenchmarkSet | None,
) -> tuple[list[int], bool]:
    total = sum(math.comb(count, size) for size in range(1, limit + 1))
    if total <= _FULL_ENUM_LIMIT:
        return list(range(count)), True
    return _shortlist(mu, cov, request, benchmarks), False


def _shortlist(
    mu: np.ndarray,
    cov: np.ndarray,
    request: PortfolioRequest,
    benchmarks: BenchmarkSet | None,
) -> list[int]:
    count = len(mu)
    size = min(request.shortlist_size, count)
    standalone = sorted(
        range(count),
        key=lambda index: _standalone_loss(index, mu, cov, request, benchmarks),
    )
    if size >= count or size < 6:
        return standalone[:size]
    volatility = _volatility(cov)
    sharpe = _sharpe(mu, volatility, request.cash_rate)
    selected: list[int] = []

    def add(indices: list[int], quota: int) -> None:
        added = 0
        for index in indices:
            if index in selected:
                continue
            selected.append(index)
            added += 1
            if added >= quota or len(selected) >= size:
                return

    add(standalone, 3)
    add(sorted(range(count), key=lambda index: (-sharpe[index], index)), 3)
    add(sorted(range(count), key=lambda index: (volatility[index], index)), 2)
    add(sorted(range(count), key=lambda index: (-mu[index], index)), 2)
    anchor = selected[0]
    correlation = _correlation_row(cov, volatility, anchor)
    add(sorted(range(count), key=lambda index: (correlation[index], index)), 2)
    add(standalone, size)
    return selected[:size]


def _greedy_pool(
    mu: np.ndarray,
    cov: np.ndarray,
    request: PortfolioRequest,
    shortlist: list[int],
    benchmarks: BenchmarkSet | None,
) -> list[int]:
    ranked = sorted(
        range(len(mu)),
        key=lambda index: _standalone_loss(index, mu, cov, request, benchmarks),
    )
    pool = list(dict.fromkeys([*shortlist, *ranked[:40]]))
    return pool


def _standalone_loss(
    index: int,
    mu: np.ndarray,
    cov: np.ndarray,
    request: PortfolioRequest,
    benchmarks: BenchmarkSet | None,
) -> float:
    return _best_on_subset((index,), mu, cov, request, benchmarks).loss


def _best_on_subset(
    indices: tuple[int, ...],
    mu: np.ndarray,
    cov: np.ndarray,
    request: PortfolioRequest,
    benchmarks: BenchmarkSet | None = None,
) -> _Candidate:
    idx = list(indices)
    sub_mu = mu[idx]
    sub_cov = cov[np.ix_(idx, idx)]
    width = len(idx)
    proposals = [
        np.full(width, 1.0 / width),
        _max_return_weights(sub_mu, sub_cov),
        _min_variance_weights(sub_cov),
        _inverse_volatility_weights(sub_cov),
    ]
    proposals.extend(_mean_variance_weights(sub_mu, sub_cov, float(lam)) for lam in _LAMBDAS)
    best: _Candidate | None = None
    for weights in proposals:
        if not np.isfinite(weights).all() or weights.sum() <= 0:
            continue
        weights = np.clip(weights, 0.0, None)
        weights = weights / weights.sum()
        for fraction in _cash_fractions(weights, sub_mu, sub_cov, request, benchmarks):
            capital_weights = np.zeros(len(mu))
            capital_weights[idx] = fraction * weights
            capital_weights[capital_weights < 1e-8] = 0.0
            loss, expected_return, expected_volatility = _mix_loss(
                capital_weights, mu, cov, request, benchmarks
            )
            active = tuple(int(index) for index in np.flatnonzero(capital_weights > 0))
            candidate = _Candidate(
                indices=active,
                capital_weights=capital_weights,
                loss=loss,
                expected_return=expected_return,
                expected_volatility=expected_volatility,
            )
            if best is None or _better(candidate, best, [str(i) for i in range(len(mu))]):
                best = candidate
    if best is None:
        raise ValueError("subset search produced no portfolio")
    return best


def _cash_fractions(
    weights: np.ndarray,
    sub_mu: np.ndarray,
    sub_cov: np.ndarray,
    request: PortfolioRequest,
    benchmarks: BenchmarkSet | None,
) -> list[float]:
    risky_return = float(weights @ sub_mu)
    risky_volatility = math.sqrt(max(float(weights @ sub_cov @ weights), 0.0))
    target_return, vol_cap = _reference_targets(request, benchmarks)
    anchored = best_cash_fraction(
        risky_return,
        risky_volatility,
        request.cash_rate,
        target_return,
        vol_cap,
    )
    if benchmarks is None:
        return [anchored]
    grid = [float(step) for step in np.linspace(0.0, 1.0, 11)]
    grid.append(anchored)
    return grid


def _reference_targets(
    request: PortfolioRequest, benchmarks: BenchmarkSet | None
) -> tuple[float, float]:
    """Absolute weekly return to aim at, and the weekly volatility that may not be exceeded."""

    if benchmarks is None:
        return request.target_return, request.target_volatility
    index_return = float(benchmarks.mean[0])
    index_volatility = math.sqrt(max(float(benchmarks.variance[0]), 0.0))
    cap = max(0.0, index_volatility + request.target_volatility)
    return index_return + request.target_return, cap


def _mix_loss(
    weights: np.ndarray,
    mu: np.ndarray,
    cov: np.ndarray,
    request: PortfolioRequest,
    benchmarks: BenchmarkSet | None,
) -> tuple[float, float, float]:
    expected_return, expected_volatility, _cash = _portfolio_stats(
        weights, mu, cov, request.cash_rate
    )
    target_return, vol_cap = _reference_targets(request, benchmarks)
    return_gap = expected_return - target_return
    if benchmarks is None:
        volatility_gap = expected_volatility - vol_cap
        return return_gap**2 + volatility_gap**2, expected_return, expected_volatility
    shortfall = max(0.0, target_return - expected_return)
    overrun = max(0.0, expected_volatility - vol_cap)
    # Extra return inside the volatility cap is kept. The small term breaks ties toward it.
    loss = (10.0 * overrun) ** 2 + shortfall**2 - 1e-4 * expected_return
    return loss, expected_return, expected_volatility


def _cash_candidate(
    count: int,
    request: PortfolioRequest,
    mu: np.ndarray,
    cov: np.ndarray,
    benchmarks: BenchmarkSet | None,
) -> _Candidate:
    weights = np.zeros(count)
    loss, expected_return, expected_volatility = _mix_loss(weights, mu, cov, request, benchmarks)
    return _Candidate(
        indices=(),
        capital_weights=weights,
        loss=loss,
        expected_return=expected_return,
        expected_volatility=expected_volatility,
    )


def _better(candidate: _Candidate, incumbent: _Candidate, symbols: list[str]) -> bool:
    if candidate.loss < incumbent.loss - _LOSS_TOLERANCE:
        return True
    if incumbent.loss < candidate.loss - _LOSS_TOLERANCE:
        return False
    if len(candidate.indices) != len(incumbent.indices):
        return len(candidate.indices) < len(incumbent.indices)
    left = tuple(symbols[index] for index in candidate.indices)
    right = tuple(symbols[index] for index in incumbent.indices)
    return left < right


def _allocation_from_candidate(
    candidate: _Candidate,
    mu: np.ndarray,
    cov: np.ndarray,
    symbols: list[str],
    request: PortfolioRequest,
    *,
    combinations_evaluated: int,
    exhaustive: bool,
    benchmarks: BenchmarkSet | None = None,
) -> Allocation:
    weights = candidate.capital_weights.copy()
    positive = np.flatnonzero(weights > 1e-8)
    pairs = [(symbols[index], float(weights[index]) * request.capital) for index in positive]
    dollar_pairs, cash_dollars = _cent_dollars(pairs, request.capital)
    dollar_map = dict(dollar_pairs)
    volatility = _volatility(cov)
    holdings = tuple(
        Holding(
            symbol=symbol,
            weight=dollar_map[symbol] / request.capital,
            dollars=dollar_map[symbol],
            estimated_return=float(mu[symbols.index(symbol)]),
            estimated_volatility=float(volatility[symbols.index(symbol)]),
        )
        for symbol, _dollars in sorted(dollar_pairs, key=lambda item: (-item[1], item[0]))
    )
    # Recompute published weights from the cent allocation so dollars and risk match.
    published = np.zeros(len(symbols))
    for holding in holdings:
        published[symbols.index(holding.symbol)] = holding.weight
    expected_return, expected_volatility, cash_weight = _portfolio_stats(
        published, mu, cov, request.cash_rate
    )
    target_level, vol_cap = _reference_targets(request, benchmarks)
    return_gap = expected_return - target_level
    volatility_gap = expected_volatility - vol_cap
    if benchmarks is None:
        targets_met = (
            abs(return_gap) <= request.tolerance and abs(volatility_gap) <= request.tolerance
        )
        reference_note = None
        reference_name = None
        reference_return = None
        reference_volatility = None
    else:
        reference_name = benchmarks.names[0]
        reference_return = float(benchmarks.mean[0])
        reference_volatility = math.sqrt(max(float(benchmarks.variance[0]), 0.0))
        targets_met = return_gap >= -request.tolerance and volatility_gap <= request.tolerance
        reference_note = (
            f"The weekly return target is {reference_name}'s estimated return "
            f"plus {request.target_return:.2%}. The volatility cap is "
            f"{reference_name}'s weekly volatility plus {request.target_volatility:.2%}, "
            "and it is not allowed to go below zero."
        )
    allocation = Allocation(
        holdings=holdings,
        cash_weight=cash_weight,
        cash_dollars=cash_dollars,
        expected_return=expected_return,
        expected_volatility=expected_volatility,
        return_gap=return_gap,
        volatility_gap=volatility_gap,
        targets_met=targets_met,
        capital=request.capital,
        target_return=request.target_return,
        target_volatility=request.target_volatility,
        benchmark=reference_name,
        benchmark_return=reference_return,
        benchmark_volatility=reference_volatility,
        cash_rate=request.cash_rate,
        max_names=request.max_names,
        combinations_evaluated=combinations_evaluated,
        exhaustive=exhaustive,
        notes=_notes(
            targets_met=targets_met,
            return_gap=return_gap,
            volatility_gap=volatility_gap,
            cash_weight=cash_weight,
            tolerance=request.tolerance,
            trading_days=request.trading_days,
            sigma_note=reference_note,
        ),
    )
    return allocation


def _notes(
    *,
    targets_met: bool,
    return_gap: float,
    volatility_gap: float,
    cash_weight: float,
    tolerance: float,
    trading_days: int,
    sigma_note: str | None = None,
) -> tuple[str, ...]:
    horizon = (
        sigma_note
        if sigma_note is not None
        else (
            f"Target return, target volatility, and the cash rate are weekly, over {trading_days} "
            "trading days. A stock's estimated return is its average daily simple return times "
            f"{trading_days}, and its volatility is its daily standard deviation times the square "
            f"root of {trading_days}."
        )
    )
    notes = [
        horizon,
        "The mix is long-only and does not borrow. Cash earns the cash rate and has no volatility. "
        "Unallocated capital stays in cash.",
    ]
    if sigma_note is not None:
        if targets_met:
            notes.append("The excess return and the volatility allowance are both met.")
        elif volatility_gap <= tolerance:
            notes.append(
                "Volatility stays inside the allowance. "
                "The expected return is still away from the index plus the requested excess."
            )
        else:
            notes.append(
                "No mix stays inside the volatility allowance and hits the excess return. "
                "The reported mix is the closest one found."
            )
        notes.append(
            "Expected return and volatility are estimates from the trailing price window, "
            "not a promise that the spread over the index will be realized."
        )
        return tuple(notes)
    if targets_met:
        notes.append("Both targets are within tolerance.")
    elif return_gap > tolerance and volatility_gap < -tolerance:
        notes.append(
            "The available stocks earn more return per unit of risk than the requested pair. "
            "Cash moves along a straight line toward the cash rate, so a lower return at the "
            "same volatility is out of reach. The mix splits the difference."
        )
    elif volatility_gap < -tolerance and cash_weight < 0.02:
        notes.append(
            "The target volatility is above the chosen stocks, and the mix does not borrow, "
            "so the volatility target cannot be reached."
        )
    elif abs(volatility_gap) <= tolerance and return_gap < -tolerance:
        if cash_weight < 0.02:
            notes.append(
                "Volatility is at the target, but the expected return of these stocks is still "
                "below the target."
            )
        else:
            notes.append(
                "Volatility can be matched with cash, but the expected return of that mix is "
                "still below the target."
            )
    else:
        notes.append(
            "No mix of this many stocks and cash lands on both targets. "
            "The reported mix is the closest one found."
        )
    notes.append(
        "Expected return and volatility are estimates from the trailing price window, "
        "not a promise that the targets will be realized."
    )
    return tuple(notes)


def _cent_dollars(
    pairs: list[tuple[str, float]], capital: float
) -> tuple[list[tuple[str, float]], float]:
    capital_cents = int(round(capital * 100))
    holdings = [(symbol, int(round(dollars * 100))) for symbol, dollars in pairs]
    holdings = [(symbol, cents) for symbol, cents in holdings if cents > 0]
    spent = sum(cents for _symbol, cents in holdings)
    cash_cents = capital_cents - spent
    while cash_cents < 0 and holdings:
        largest = max(range(len(holdings)), key=lambda index: holdings[index][1])
        symbol, cents = holdings[largest]
        if cents <= 0:
            break
        holdings[largest] = (symbol, cents - 1)
        cash_cents += 1
    holdings = [(symbol, cents) for symbol, cents in holdings if cents > 0]
    return [(symbol, cents / 100) for symbol, cents in holdings], cash_cents / 100


def _portfolio_stats(
    weights: np.ndarray, mu: np.ndarray, cov: np.ndarray, cash_rate: float
) -> tuple[float, float, float]:
    invested = float(weights.sum())
    cash = 1.0 - invested
    expected_return = float(weights @ mu + cash * cash_rate)
    variance = float(weights @ cov @ weights)
    volatility = math.sqrt(max(variance, 0.0))
    return expected_return, volatility, cash


def _mean_variance_weights(mu: np.ndarray, cov: np.ndarray, risk_aversion: float) -> np.ndarray:
    """Long-only fully invested weights maximizing return minus risk_aversion/2 * variance."""

    width = len(mu)
    active = list(range(width))
    for _ in range(width):
        sub_mu = mu[active]
        sub_cov = _ridge(cov[np.ix_(active, active)])
        ones = np.ones(len(active))
        inverse_ones = _solve(sub_cov, ones)
        inverse_mu = _solve(sub_cov, sub_mu)
        denominator = float(ones @ inverse_ones)
        if denominator <= 1e-18 or not math.isfinite(denominator):
            break
        gamma = (float(ones @ inverse_mu) - risk_aversion) / denominator
        solution = (inverse_mu - gamma * inverse_ones) / risk_aversion
        if not np.isfinite(solution).all():
            break
        if np.all(solution >= -1e-8):
            solution = np.clip(solution, 0.0, None)
            total = float(solution.sum())
            if total <= 1e-12:
                break
            weights = np.zeros(width)
            weights[active] = solution / total
            return weights
        active.pop(int(np.argmin(solution)))
    return _max_return_weights(mu, cov)


def _min_variance_weights(cov: np.ndarray) -> np.ndarray:
    width = len(cov)
    active = list(range(width))
    for _ in range(width):
        sub_cov = _ridge(cov[np.ix_(active, active)])
        ones = np.ones(len(active))
        solution = _solve(sub_cov, ones)
        total = float(solution.sum())
        if total <= 1e-18 or not np.isfinite(solution).all():
            break
        solution = solution / total
        if np.all(solution >= -1e-8):
            solution = np.clip(solution, 0.0, None)
            solution = solution / solution.sum()
            weights = np.zeros(width)
            weights[active] = solution
            return weights
        active.pop(int(np.argmin(solution)))
    return np.full(width, 1.0 / width)


def _max_return_weights(mu: np.ndarray, cov: np.ndarray) -> np.ndarray:
    volatility = _volatility(cov)
    chosen = min(range(len(mu)), key=lambda index: (-mu[index], volatility[index], index))
    weights = np.zeros(len(mu))
    weights[chosen] = 1.0
    return weights


def _inverse_volatility_weights(cov: np.ndarray) -> np.ndarray:
    volatility = _volatility(cov)
    inverse = np.zeros(len(volatility))
    positive = volatility > 1e-8
    if not np.any(positive):
        return np.full(len(volatility), 1.0 / len(volatility))
    inverse[positive] = 1.0 / volatility[positive]
    if np.any(~positive):
        inverse[~positive] = float(inverse[positive].max()) * 1000.0
    return inverse / inverse.sum()


def _volatility(cov: np.ndarray) -> np.ndarray:
    return np.sqrt(np.clip(np.diag(cov), 0.0, None))


def _sharpe(mu: np.ndarray, volatility: np.ndarray, cash_rate: float) -> np.ndarray:
    sharpe = np.empty(len(mu))
    for index, (mean, vol) in enumerate(zip(mu, volatility, strict=True)):
        if vol <= 1e-12:
            if abs(mean - cash_rate) <= 1e-12:
                sharpe[index] = 0.0
            else:
                sharpe[index] = 1e6 if mean > cash_rate else -1e6
        else:
            sharpe[index] = (mean - cash_rate) / vol
    return sharpe


def _correlation_row(cov: np.ndarray, volatility: np.ndarray, index: int) -> np.ndarray:
    denominator = volatility[index] * volatility
    correlation = np.divide(
        cov[index],
        denominator,
        out=np.ones(len(volatility)),
        where=denominator > 1e-12,
    )
    correlation[index] = 1.0
    return correlation


def _ridge(cov: np.ndarray) -> np.ndarray:
    return cov + 1e-10 * np.eye(len(cov))


def _solve(matrix: np.ndarray, target: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.solve(matrix, target)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(matrix, target, rcond=None)[0]


def _holding_dict(holding: Holding) -> dict:
    payload = {
        "symbol": holding.symbol,
        "weight": _round(holding.weight, 6),
        "dollars": _round(holding.dollars, 2),
        "estimated_return": _round(holding.estimated_return, 6),
        "estimated_volatility": _round(holding.estimated_volatility, 6),
    }
    if holding.price is not None:
        payload["price"] = _round(holding.price, 4)
    if holding.shares is not None:
        payload["shares"] = holding.shares
    return payload


def _round(value: float, digits: int) -> float:
    return round(float(value), digits)
