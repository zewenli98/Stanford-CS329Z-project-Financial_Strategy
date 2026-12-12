"""Walk-forward comparison of deterministic allocation rules under the paired scorer."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from run_llm_portfolio_days import MAX_NAMES, _stock_rows, pool_symbols, user_grid
from run_llm_portfolio_rebalance import _initial_state, _seed_portfolios
from scipy.stats import rankdata

from financial_strategy.data.calendar import TradingCalendar
from financial_strategy.data.earnings import ITEM_202, timing
from financial_strategy.portfolio.paired import cost_summary, execute_open, paired_contrast, summary

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "data/2023-11-01_2026-10-30"
LOOKBACK = 60
POSITION_CAP = 0.40
PLANNED_FEE = 10 / 10_000
EARNINGS_MULTIPLIERS = {"before_open": 2.17, "after_close": 1.86}
DEFAULT_WINDOWS = (
    "development=2026-07-01:2026-08-31",
    "evaluation=2026-09-01:2026-10-30",
)
POLICIES = (
    "buy_hold",
    "cash",
    "low_range_equal",
    "risk_budget_equal",
    "point_goal",
    "scenario_chance",
    "robust_scenario",
)


@dataclass(frozen=True)
class Market:
    sessions: list[date]
    symbols: list[str]
    close: np.ndarray  # session × stock, read solely from the frozen snapshot
    fill: np.ndarray  # session × stock, open or OHLC4
    ranges: np.ndarray  # session × stock, realized high-low range
    benchmark_return: np.ndarray  # close-to-close return on each session
    benchmark_range: np.ndarray


@dataclass(frozen=True)
class DecisionData:
    symbols: list[str]
    previous: np.ndarray
    candidates: np.ndarray  # candidate × stock, long-only weights with residual cash
    expected_ranges: np.ndarray  # stock, predicted for decision session
    historic_returns: np.ndarray  # history session × stock, paired with index rows
    historic_ranges: np.ndarray  # predicted-scale ranges on the same historical scenarios
    historic_gaps: np.ndarray  # returns from previous close to fill
    candidate_after_fill: np.ndarray  # history session × candidate, shrink drift toward market
    candidate_ranges: np.ndarray  # history session × candidate
    index_returns: np.ndarray
    index_ranges: np.ndarray
    low_range_equal: np.ndarray


def _frame(path: Path) -> pl.DataFrame:
    frame = pl.read_parquet(path) if path.suffix.lower() == ".parquet" else pl.read_csv(path)
    frame = frame.rename({column: column.lower().strip() for column in frame.columns})
    if "session" not in frame.columns and "date" in frame.columns:
        frame = frame.rename({"date": "session"})
    if "session" not in frame.columns:
        raise ValueError(f"expected session/date in {path}")
    return frame.with_columns(pl.col("session").cast(pl.Date))


def load_market(stocks: Path, index: Path, fill: str) -> Market:
    universe = pool_symbols()
    frame = (
        _frame(stocks)
        .with_columns(pl.col("symbol").str.to_uppercase().str.replace_all(r"\.", "-"))
        .filter(pl.col("symbol").is_in(universe))
        .sort("session", "symbol")
    )
    covered = set(frame["symbol"])
    if covered != universe:
        raise ValueError(f"frozen S&P 100 quote coverage is missing {sorted(universe - covered)}")
    symbols = sorted(covered)
    sessions = sorted(frame["session"].unique().to_list())
    order = pl.DataFrame({"session": sessions})
    benchmark = _frame(index)
    if "symbol" in benchmark.columns:
        benchmark = benchmark.filter(pl.col("symbol").str.to_uppercase() == "^GSPC")
    benchmark = order.join(
        benchmark.select("session", "high", "low", "close"),
        on="session",
        how="left",
        validate="1:1",
    )
    if benchmark["close"].null_count() == benchmark.height:
        raise ValueError(f"{index} contains no S&P 500 closes on the stock panel's dates")

    def panel(column: str) -> np.ndarray:
        pivoted = frame.select("session", "symbol", column).pivot(
            on="symbol", index="session", values=column
        )
        return order.join(pivoted, on="session", how="left").select(symbols).to_numpy()

    opens, high, low, close = (panel(column) for column in ("open", "high", "low", "close"))
    index_close = benchmark["close"].to_numpy()
    index_high = benchmark["high"].to_numpy()
    index_low = benchmark["low"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        ranges = np.where((low > 0) & (high >= low), (high - low) / low, np.nan)
        index_ranges = np.where(
            (index_low > 0) & (index_high >= index_low),
            (index_high - index_low) / index_low,
            np.nan,
        )
        index_returns = np.r_[np.nan, index_close[1:] / index_close[:-1] - 1]
    fills = opens if fill == "open" else (opens + high + low + close) / 4
    return Market(sessions, symbols, close, fills, ranges, index_returns, index_ranges)


def point_in_time_earnings(
    path: Path, sessions: list[date], symbols: list[str]
) -> dict[date, dict[str, float]]:
    """Use the first Item 2.02 8-K available after previous close and by the cutoff."""
    calendar = TradingCalendar()
    openings = {
        session: (
            calendar.session_close(calendar.previous_session(session)),
            calendar.session_open(session) - timedelta(minutes=30),
        )
        for session in sessions
    }
    earliest: dict[date, dict[str, datetime]] = {session: {} for session in sessions}
    universe = set(symbols)
    lookup: dict[date, list[date]] = {}
    for session, (start, end) in openings.items():
        day = start.date()
        while day <= end.date():
            lookup.setdefault(day, []).append(session)
            day += timedelta(days=1)
    with path.open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            symbol = record["symbol"].upper().replace(".", "-")
            if symbol not in universe or record.get("filing_form") != "8-K":
                continue
            instant = datetime.fromisoformat(record["available_at"]).astimezone(UTC)
            for session in lookup.get(instant.date(), []):
                start, end = openings[session]
                previous = earliest[session].get(symbol)
                if not start < instant <= end or (previous is not None and instant >= previous):
                    continue
                document = path.parent / record["content_path"]
                if document.is_file() and ITEM_202.search(
                    document.read_text(encoding="utf-8", errors="ignore")
                ):
                    earliest[session][symbol] = instant
    return {
        session: {
            symbol: EARNINGS_MULTIPLIERS[timing(instant)]
            for symbol, instant in events.items()
            if timing(instant) in EARNINGS_MULTIPLIERS
        }
        for session, events in earliest.items()
    }


def candidate_menu(stock_return: np.ndarray, expected_range: np.ndarray) -> np.ndarray:
    """Shared candidate set for point and scenario versions; every target is executable."""
    range_rank = rankdata(expected_range) / len(expected_range)
    return_rank = rankdata(-stock_return) / len(expected_range)
    bases = [np.zeros(len(expected_range))]
    for risk_priority in (0.0, 0.25, 0.5, 0.75, 1.0):
        score = risk_priority * range_rank + (1 - risk_priority) * return_rank
        ranking = np.argsort(score, kind="stable")
        for count in (3, 5):
            basket = np.zeros(len(expected_range))
            basket[ranking[:count]] = 1 / count
            for exposure in (0.2, 0.4, 0.6, 0.8, 1.0):
                bases.append(basket * exposure)
    # Protect a small low-risk or high-return preference from the equal weights grid.
    for rank in (range_rank, return_rank):
        basket = np.zeros(len(expected_range))
        basket[np.argsort(rank, kind="stable")[:5]] = (0.40, 0.25, 0.15, 0.10, 0.10)
        for exposure in (0.5, 0.75, 1.0):
            bases.append(basket * exposure)
    return np.unique(np.array(bases), axis=0)


def setup_day(
    market: Market,
    target: int,
    multipliers: dict[str, float],
    predictions: dict[str, float],
) -> DecisionData:
    """Only sessions strictly before target enter the account decision."""
    start = target - LOOKBACK
    past = slice(start, target)
    previous_close = market.close[start - 1 : target - 1]
    observed_close = market.close[past]
    observed_fills = market.fill[past]
    observed_ranges = market.ranges[past]
    tradable = (
        np.all(np.isfinite(previous_close) & (previous_close > 0), axis=0)
        & np.all(np.isfinite(observed_close) & (observed_close > 0), axis=0)
        & np.all(np.isfinite(observed_fills) & (observed_fills > 0), axis=0)
        & np.all(np.isfinite(observed_ranges), axis=0)
    )
    symbols = [name for name, valid in zip(market.symbols, tradable, strict=True) if valid]
    if len(symbols) < MAX_NAMES:
        raise ValueError(
            f"fewer than five stocks had complete decision history on {market.sessions[target]}"
        )
    if not (
        np.isfinite(market.benchmark_return[past]).all()
        and np.isfinite(market.benchmark_range[past]).all()
    ):
        raise ValueError(f"missing benchmark history before {market.sessions[target]}")
    gaps = observed_fills[:, tradable] / previous_close[:, tradable] - 1
    returns = observed_close[:, tradable] / previous_close[:, tradable] - 1
    after_fill = observed_close[:, tradable] / observed_fills[:, tradable] - 1
    historical_ranges = observed_ranges[:, tradable]
    mean20 = historical_ranges[-20:].mean(axis=0)
    predicted = np.array(
        [
            predictions.get(symbol, base * multipliers.get(symbol, 1.0))
            for symbol, base in zip(symbols, mean20, strict=True)
        ]
    )
    hist_mean = historical_ranges.mean(axis=0)
    future_scale = np.divide(predicted, hist_mean, out=np.ones_like(predicted), where=hist_mean > 0)
    scenarios = historical_ranges * future_scale
    returns_mean = returns.mean(axis=0)
    after_fill_mean = after_fill.mean(axis=0)
    after_fill -= 0.75 * (after_fill_mean - np.median(after_fill_mean))
    candidates = candidate_menu(returns_mean, predicted)
    low_range = np.zeros(len(symbols))
    low_range[np.argsort(predicted, kind="stable")[:5]] = 0.2
    return DecisionData(
        symbols,
        market.close[target - 1, tradable],
        candidates,
        predicted,
        returns,
        scenarios,
        gaps,
        after_fill @ candidates.T,
        scenarios @ candidates.T,
        market.benchmark_return[past],
        market.benchmark_range[past],
        low_range,
    )


def planned_targets(
    data: DecisionData, current: np.ndarray, user: dict, policy: str, min_invested: float = 0.0
) -> dict[str, float] | None:
    """Pick a submitted weight vector, or None for an exact no-trade hold."""
    if policy == "buy_hold":
        return None
    if policy == "cash":
        return {}
    if policy == "low_range_equal":
        chosen = data.low_range_equal
    elif policy == "risk_budget_equal":
        budget = max(0.0, float(data.index_ranges.mean()) + user["extra_volatility"])
        width = float(data.expected_ranges @ data.low_range_equal)
        exposure = min(1.0, budget / width) if width > 0 else 1.0
        chosen = max(min_invested, exposure) * data.low_range_equal
    else:
        chosen = search_targets(data, current, user, policy, min_invested)
    if chosen is None:
        return None
    return {
        symbol: float(weight)
        for symbol, weight in zip(data.symbols, chosen, strict=True)
        if weight > 0
    }


def search_targets(
    data: DecisionData, current: np.ndarray, user: dict, policy: str, min_invested: float = 0.0
) -> np.ndarray | None:
    # Column zero is the exact no-trade policy. Other columns rebalance at the simulated fill.
    trading = np.r_[0.0, np.sum(np.abs(data.candidates - current), axis=1)]
    invested = np.r_[current.sum(), data.candidates.sum(axis=1)]
    eligible = invested + 1e-12 >= min_invested
    prefill_nav = 1 + data.historic_gaps @ current
    no_trade_ranges = (data.historic_ranges * (1 + data.historic_gaps)) @ current / prefill_nav
    gross_returns = np.column_stack(
        (
            data.historic_returns @ current,
            prefill_nav[:, None] * (1 + data.candidate_after_fill) - 1,
        )
    )
    net_excess = gross_returns - data.index_returns[:, None] - PLANNED_FEE * trading
    widths = np.column_stack((no_trade_ranges, data.candidate_ranges))
    return_goal = user["excess_return"]
    range_slack = user["extra_volatility"]
    if policy == "point_goal":
        return_margin = net_excess.mean(axis=0) - return_goal
        cap = max(0.0, float(data.index_ranges.mean()) + range_slack)
        risk_margin = cap - widths.mean(axis=0)
        target_count = (return_margin >= 0).astype(int) + (risk_margin >= 0)
        shortfall = np.maximum(0, -return_margin) + np.maximum(0, -risk_margin)
        selected = int(np.lexsort((trading, shortfall, -target_count, ~eligible))[0])
    else:
        return_margin = net_excess - return_goal
        risk_margin = np.maximum(0, data.index_ranges + range_slack)[:, None] - widths
        both = (return_margin >= 0) & (risk_margin >= 0)
        probability = both.mean(axis=0)
        if policy == "scenario_chance":
            utility = probability - 0.01 * trading
        else:
            midpoint = len(both) // 2
            robust_probability = 0.75 * probability + 0.25 * np.minimum(
                both[:midpoint].mean(axis=0), both[midpoint:].mean(axis=0)
            )
            # Expected normalized shortfall in the worst quintile of paired sessions.
            shortfall = (np.maximum(0, -return_margin) + np.maximum(0, -risk_margin)) / 0.01
            tail_length = math.ceil(len(both) * 0.2)
            tail_start = len(both) - tail_length
            tail = np.partition(shortfall, tail_start, axis=0)[tail_start:].mean(axis=0)
            utility = robust_probability - 0.06 * tail - 0.03 * trading
        selected = int(np.argmax(np.where(eligible, utility, -np.inf)))
    return None if selected == 0 else data.candidates[selected - 1]


def simulate(
    market: Market,
    targets: list[int],
    baskets_count: int,
    seed: int,
    range_inputs: Callable[[date], tuple[dict[str, float], dict[str, float]]],
    policies: tuple[str, ...],
    min_invested: float = 0.0,
    *,
    executor: Callable[..., tuple[dict, dict, dict]] = execute_open,
) -> tuple[dict, list[dict]]:
    first = setup_day(market, targets[0], *range_inputs(market.sessions[targets[0]]))
    # Initial baskets must use actual trailing ranges, independent of forecast or arm.
    first_dates = slice(targets[0] - LOOKBACK, targets[0])
    indices = [market.symbols.index(symbol) for symbol in first.symbols]
    initial_rows = _stock_rows(
        first.historic_returns,
        market.ranges[first_dates, :][:, indices],
        first.symbols,
        list(range(len(first.symbols))),
    )
    baskets = _seed_portfolios(initial_rows, baskets_count, seed)
    users = user_grid()
    books = {
        (arm, basket_id, user["user"]): _initial_state(
            basket, first.symbols, first.previous, 100_000
        )
        for arm in policies
        for basket_id, basket in enumerate(baskets, 1)
        for user in users
    }
    rows = []
    for target in targets:
        session = market.sessions[target]
        data = setup_day(market, target, *range_inputs(session))
        previous = dict(zip(market.symbols, market.close[target - 1], strict=True))
        opening = dict(zip(market.symbols, market.fill[target], strict=True))
        closing = dict(zip(market.symbols, market.close[target], strict=True))
        ranges = dict(zip(market.symbols, market.ranges[target], strict=True))
        index_return = float(market.benchmark_return[target])
        index_range = float(market.benchmark_range[target])
        if not (math.isfinite(index_return) and math.isfinite(index_range)):
            raise ValueError(f"missing realized S&P 500 values on {session}")
        for (arm, basket_id, user_id), state in books.items():
            user = users[user_id - 1]
            holdings = state["shares"]
            if set(holdings).difference(data.symbols):
                raise ValueError(f"an existing position lost decision coverage on {session}")
            values = np.array(
                [
                    holdings.get(name, 0) * price
                    for name, price in zip(data.symbols, data.previous, strict=True)
                ]
            )
            weights = planned_targets(
                data, values / (values.sum() + state["cash"]), user, arm, min_invested
            )
            books[arm, basket_id, user_id], _, score = executor(
                state, weights, previous, opening, closing, ranges, index_return, index_range, user
            )
            rows.append(
                {
                    "session": session.isoformat(),
                    "strategy": arm,
                    "starting_portfolio_id": basket_id,
                    "user": user_id,
                    "user_group": user["group"],
                    "risk_spread": user["extra_volatility"],
                    "holding_count": len(books[arm, basket_id, user_id]["shares"]),
                    "submitted_no_trade": weights is None,
                    **{
                        field: score[field]
                        for field in (
                            "both_hit",
                            "return_hit",
                            "volatility_hit",
                            "risk_spread",
                            "return_gap",
                            "range_gap",
                            "cash_weight",
                            "turnover_one_way",
                            "portfolio_return",
                            "closing_nav",
                            "traded_dollars",
                            "cost_sensitivity",
                        )
                        if field in score
                    },
                }
            )
    return {"starting_baskets": baskets, "users": len(users)}, rows


def report_window(info: dict, rows: list[dict], policies: tuple[str, ...]) -> dict:
    by_policy = {arm: [row for row in rows if row["strategy"] == arm] for arm in policies}
    policies_summary = {}
    last_session = max(row["session"] for row in rows)
    for arm, arm_rows in by_policy.items():
        policies_summary[arm] = {
            **summary(arm_rows),
            "mean_daily_return": float(np.mean([row["portfolio_return"] for row in arm_rows])),
            "mean_terminal_return": float(
                np.mean(
                    [
                        row["closing_nav"] / 100_000 - 1
                        for row in arm_rows
                        if row["session"] == last_session
                    ]
                )
            ),
            "no_trade_rate": float(np.mean([row["submitted_no_trade"] for row in arm_rows])),
            "mean_holding_count": float(np.mean([row["holding_count"] for row in arm_rows])),
            "by_user_group": {
                group: summary([row for row in arm_rows if row["user_group"] == group])
                for group in ("cautious", "aggressive")
            },
        }
    pairs = {
        arm: {(r["session"], r["starting_portfolio_id"], r["user"]): r for r in arm_rows}
        for arm, arm_rows in by_policy.items()
    }
    comparisons = {}
    for arm, control in (
        ("low_range_equal", "buy_hold"),
        ("risk_budget_equal", "low_range_equal"),
        ("risk_budget_equal", "cash"),
        ("point_goal", "buy_hold"),
        ("point_goal", "risk_budget_equal"),
        ("scenario_chance", "point_goal"),
        ("scenario_chance", "cash"),
        ("scenario_chance", "risk_budget_equal"),
        ("robust_scenario", "scenario_chance"),
        ("robust_scenario", "point_goal"),
        ("robust_scenario", "cash"),
        ("robust_scenario", "risk_budget_equal"),
        ("robust_scenario", "buy_hold"),
    ):
        if arm in pairs and control in pairs:
            comparisons[f"{arm}-minus-{control}"] = paired_contrast(pairs[arm], pairs[control])
    return {
        **info,
        "sessions": sorted({row["session"] for row in rows}),
        "policies": policies_summary,
        "contrasts": comparisons,
        "cost_sensitivity": cost_summary(rows),
    }


def compare_account_days(control: Path, treatment: Path) -> dict:
    """Pair the same policy across two forecast or exposure runs on identical accounts."""

    def index(path):
        grouped = {}
        for row in pl.read_parquet(path).iter_rows(named=True):
            group = (row["window"], row["strategy"])
            key = (row["session"], row["starting_portfolio_id"], row["user"])
            pairs = grouped.setdefault(group, {})
            if key in pairs:
                raise ValueError(f"duplicate comparison row {group}/{key} in {path}")
            pairs[key] = row
        return grouped

    reference, alternative = index(control), index(treatment)
    if reference.keys() != alternative.keys():
        raise ValueError("the two runs must contain the same windows and policies")
    results = {}
    for (window, strategy), rows in reference.items():
        other = alternative[window, strategy]
        result = paired_contrast(other, rows)
        for field in ("cash_weight", "turnover_one_way", "portfolio_return"):
            result[f"mean_{field}"] = {
                "control": float(np.mean([row[field] for row in rows.values()])),
                "treatment": float(np.mean([row[field] for row in other.values()])),
                "delta": float(
                    np.mean([other[key][field] - row[field] for key, row in rows.items()])
                ),
            }
        result["cost_adjusted_joint_10bp_delta"] = float(
            np.mean(
                [
                    int(other[key]["cost_sensitivity"]["10"]["both_hit"])
                    - int(row["cost_sensitivity"]["10"]["both_hit"])
                    for key, row in rows.items()
                ]
            )
        )
        results.setdefault(window, {})[strategy] = result
    return {"control": str(control), "treatment": str(treatment), "windows": results}


def verify() -> None:
    """Check candidate limits, constant-price scoring, and invariance to target-day outcomes."""
    lengths = (LOOKBACK + 3, 8)
    gen = np.random.default_rng(31)
    price = 100 * np.cumprod(1 + gen.normal(0, 0.004, lengths), axis=0)
    market = Market(
        [date(2026, 1, 1) + timedelta(days=i) for i in range(lengths[0])],
        list("ABCDEFGH"),
        price,
        price * 0.998,
        gen.uniform(0.01, 0.03, lengths),
        np.full(lengths[0], 0.001),
        np.full(lengths[0], 0.012),
    )
    at = LOOKBACK + 1
    historical = setup_day(market, at, {}, {})
    historical_weights = historical.candidates
    assert np.all(historical_weights >= 0) and np.all(historical_weights <= POSITION_CAP)
    assert np.all(historical_weights.sum(axis=1) <= 1 + 1e-12)
    assert np.all((historical_weights > 0).sum(axis=1) <= MAX_NAMES)
    shocked = replace(
        market,
        close=market.close.copy(),
        fill=market.fill.copy(),
        ranges=market.ranges.copy(),
        benchmark_return=market.benchmark_return.copy(),
        benchmark_range=market.benchmark_range.copy(),
    )
    shocked.close[at:] *= 5
    shocked.fill[at:] *= 3
    shocked.ranges[at:] += 0.2
    shocked.benchmark_return[at:] -= 0.03
    shocked.benchmark_range[at:] += 0.06
    repeated = setup_day(shocked, at, {}, {})
    user = user_grid()[12]
    current = np.array([0.2] * 5 + [0.0] * 3)
    for policy in POLICIES:
        assert planned_targets(historical, current, user, policy) == planned_targets(
            repeated, current, user, policy
        )
        if policy not in {"buy_hold", "cash"}:
            limited = planned_targets(historical, 0.5 * current, user, policy, 0.6)
            assert limited is not None and sum(limited.values()) >= 0.6 - 1e-12
    fixed = dict.fromkeys(market.symbols, 100.0)
    ranges = dict.fromkeys(market.symbols, 0.02)
    old = {"shares": {"A": 500.0}, "cash": 50_000.0}
    target = {"A": 0.4, "B": 0.4}
    _, _, score = execute_open(old, target, fixed, fixed, fixed, ranges, 0.0, 0.02, user)
    assert score["portfolio_return"] == 0.0
    assert abs(score["portfolio_range"] - 0.016) < 1e-12
    assert abs(score["traded_dollars"] - 50_000) < 1e-12
    assert score["cost_sensitivity"]["10"]["portfolio_return"] < 0
    print("Verified candidate limits, target-outcome invariance, and exact paired scoring.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stocks", type=Path, default=SNAPSHOT / "market/daily_bars.parquet")
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--fill-price", choices=("open", "ohlc4"), default="open")
    parser.add_argument("--window", action="append", metavar="NAME=START:END")
    parser.add_argument("--starting-portfolios", type=int, default=3)
    parser.add_argument("--seed", type=int, default=329)
    parser.add_argument("--range-input", choices=("mean20", "earnings"), default="mean20")
    parser.add_argument(
        "--company-evidence", type=Path, default=SNAPSHOT / "company/evidence.jsonl"
    )
    parser.add_argument(
        "--predictions", type=Path, help="PIT panel: session, symbol, predicted_range"
    )
    parser.add_argument("--arms", default=",".join(POLICIES))
    parser.add_argument(
        "--min-invested",
        type=float,
        default=0.0,
        help="Minimum equity exposure at target submission, except buy_hold/cash controls",
    )
    parser.add_argument("--output", type=Path, default=Path("research_runs/allocation.json"))
    parser.add_argument("--account-days", type=Path)
    parser.add_argument(
        "--compare-account-days", nargs=2, type=Path, metavar=("CONTROL", "TREATMENT")
    )
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify()
        return
    if args.compare_account_days:
        comparison = compare_account_days(*args.compare_account_days)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(comparison, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        return
    if args.benchmark is None or not args.benchmark.is_file():
        parser.error("supply a frozen --benchmark S&P 500 OHLC parquet or CSV")
    if args.starting_portfolios < 1:
        parser.error("--starting-portfolios must be positive")
    if not 0 <= args.min_invested <= 1:
        parser.error("--min-invested must be in [0, 1]")
    policies = tuple(arm.strip() for arm in args.arms.split(","))
    if (
        not policies
        or len(set(policies)) != len(policies)
        or any(p not in POLICIES for p in policies)
    ):
        parser.error(f"--arms must be a comma-separated subset of {POLICIES}")
    market = load_market(args.stocks, args.benchmark, args.fill_price)
    windows = {}
    for window in args.window or DEFAULT_WINDOWS:
        name, date_range = window.split("=", 1)
        start, end = [date.fromisoformat(value) for value in date_range.split(":", 1)]
        if name in windows or start > end:
            parser.error(f"duplicate or invalid window {window}")
        if args.range_input == "earnings" and start < date(2026, 9, 1):
            parser.error("2.17/1.86 multipliers were calibrated through August 2026")
        windows[name] = [i for i, session in enumerate(market.sessions) if start <= session <= end]
        if not windows[name] or min(windows[name]) <= LOOKBACK:
            parser.error(f"missing scored or sufficient prior sessions for {window}")
    covered = sorted({market.sessions[i] for window in windows.values() for i in window})
    earnings = (
        point_in_time_earnings(args.company_evidence, covered, market.symbols)
        if args.range_input == "earnings"
        else {}
    )
    forecasts: dict[date, dict[str, float]] = {}
    if args.predictions:
        for session, symbol, prediction in (
            _frame(args.predictions).select("session", "symbol", "predicted_range").iter_rows()
        ):
            symbol = symbol.upper().replace(".", "-")
            by_day = forecasts.setdefault(session, {})
            if symbol in by_day or not (math.isfinite(prediction) and prediction >= 0):
                raise ValueError(f"duplicate or invalid stock forecast for {session} {symbol}")
            by_day[symbol] = prediction

    def range_inputs(session: date) -> tuple[dict[str, float], dict[str, float]]:
        return earnings.get(session, {}), forecasts.get(session, {})

    report = {
        "config": {
            "stocks": str(args.stocks),
            "benchmark": str(args.benchmark),
            "fill_price": args.fill_price,
            "seed": args.seed,
            "range_input": args.range_input,
            "predictions": str(args.predictions) if args.predictions else None,
            "point_in_time_earnings": sum(len(row) for row in earnings.values()),
            "forecast_coverage": sum(len(forecasts.get(session, {})) for session in covered),
            "lookback_sessions": LOOKBACK,
            "planned_cost_bp": 10,
            "scored_account_fee_bp": 0,
            "positions_cap": POSITION_CAP,
            "max_names": MAX_NAMES,
            "min_invested": args.min_invested,
        },
        "windows": {},
    }
    all_rows = []
    for name, targets in windows.items():
        print(
            f"{name}: {len(targets)} sessions, {args.starting_portfolios} starting portfolios",
            flush=True,
        )
        info, rows = simulate(
            market,
            targets,
            args.starting_portfolios,
            args.seed,
            range_inputs,
            policies,
            args.min_invested,
        )
        result = report_window(info, rows, policies)
        report["windows"][name] = result
        for arm, metrics in result["policies"].items():
            print(
                f"  {arm:19} joint {metrics['joint_hit_rate']:.2%} "
                f"return {metrics['return_hit_rate']:.2%} range {metrics['range_hit_rate']:.2%} "
                f"turnover {metrics['mean_turnover']:.2%}",
                flush=True,
            )
        if args.account_days:
            all_rows.extend({"window": name, **row} for row in rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.account_days:
        args.account_days.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(all_rows).write_parquet(args.account_days)


if __name__ == "__main__":
    main()
