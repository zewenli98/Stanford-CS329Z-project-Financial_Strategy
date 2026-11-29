"""Historical and bootstrap comparisons of the weekly allocation agents."""

import numpy as np
import pytest

from financial_strategy.portfolio.agents import (
    allocate_cash,
    allocate_equal_weight,
    allocate_min_variance,
    allocate_target,
)
from financial_strategy.portfolio.optimize import PortfolioRequest
from financial_strategy.portfolio.simulate import (
    SimulationSpec,
    default_user_targets,
    evaluate_users,
    simulate_returns,
)


def request(**overrides) -> PortfolioRequest:
    values = {
        "capital": 20_000.0,
        "target_return": 0.01,
        "target_volatility": 0.0,
        "max_names": 5,
        "cash_rate": 0.0,
        "lookback": 20,
        "min_observations": 10,
        "shrink_means": False,
        "shrink_covariance": False,
    }
    values.update(overrides)
    return PortfolioRequest(**values)


def panel(days: int = 60) -> tuple[np.ndarray, list[str]]:
    good = np.full(days, 0.002)
    bad = np.full(days, -0.001)
    return np.column_stack([good, bad]), ["GOOD", "BAD"]


def test_agents_stay_long_only_and_within_the_name_cap() -> None:
    returns, symbols = panel()
    window = returns[:20]
    budget = request()
    for allocate in (
        allocate_target,
        allocate_equal_weight,
        allocate_min_variance,
        allocate_cash,
    ):
        weights = allocate(window, symbols, budget)
        assert weights.shape == (2,)
        assert np.all(weights >= -1e-12)
        assert weights.sum() <= 1 + 1e-8
        assert np.count_nonzero(weights > 1e-8) <= 5


def test_target_agent_beats_the_baselines_when_one_stock_can_hit_the_week() -> None:
    report = simulate_returns(
        *panel(),
        request(),
        SimulationSpec(n_simulations=2, horizon_weeks=4, seed=1),
    )
    overall = report["summary"]["overall"]
    assert overall["ranking"][0] == "target"
    by_name = {item["name"]: item for item in overall["agents"]}
    target_distance = by_name["target"]["mean_target_distance"]
    assert target_distance < by_name["equal_weight"]["mean_target_distance"]
    assert target_distance < by_name["cash"]["mean_target_distance"]
    assert by_name["cash"]["mean_realized_return"] == pytest.approx(0.0)
    assert by_name["cash"]["mean_realized_volatility"] == pytest.approx(0.0)
    assert by_name["cash"]["mean_terminal_wealth"] == pytest.approx(20_000)


def test_same_seed_reproduces_the_bootstrap_paths() -> None:
    spec = SimulationSpec(n_simulations=2, horizon_weeks=4, seed=7)
    budget = request()
    first = simulate_returns(*panel(), budget, spec)
    second = simulate_returns(*panel(), budget, spec)
    assert first["summary"]["bootstrap"] == second["summary"]["bootstrap"]


def test_a_decision_week_does_not_use_later_returns() -> None:
    returns, symbols = panel()
    leaked = returns.copy()
    leaked[25:] = 0.2
    spec = SimulationSpec(n_simulations=1, horizon_weeks=1, seed=0)
    budget = request()
    original = simulate_returns(returns, symbols, budget, spec)
    contaminated = simulate_returns(leaked, symbols, budget, spec)
    original_week = original["simulations"][0]["agents"]["target"]["weekly_returns"][0]
    leaked_week = contaminated["simulations"][0]["agents"]["target"]["weekly_returns"][0]
    assert original["simulations"][0]["kind"] == "historical"
    assert leaked_week == pytest.approx(original_week)


def test_historical_and_bootstrap_counts_match_the_panel_length() -> None:
    report = simulate_returns(
        *panel(days=60),
        request(),
        SimulationSpec(n_simulations=3, horizon_weeks=4, seed=0),
    )
    # 60 days, 20-day warmup, weeks of 5: 8 scored weeks, grouped by 4.
    assert report["summary"]["historical"]["simulations"] == 2
    assert report["summary"]["bootstrap"]["simulations"] == 3
    assert report["summary"]["overall"]["simulations"] == 5
    assert report["summary"]["overall"]["ranking"][-1] in {"equal_weight", "min_variance", "cash"}


def test_at_least_twenty_users_are_scored_against_the_realized_market() -> None:
    returns = np.zeros((40, 2))
    report = evaluate_users(
        returns,
        ["AAA", "BBB"],
        request(),
        default_user_targets(20),
    )
    assert report["users"] == 20
    assert report["weeks"] == 4
    assert report["matched_market"] == 20
    assert report["matched_own_target"] == 0
    assert report["market"]["realized_return"] == pytest.approx(0.0)
    assert report["market"]["realized_volatility"] == pytest.approx(0.0)


def test_a_user_matches_their_own_target_when_the_market_realizes_it() -> None:
    report = evaluate_users(
        np.zeros((40, 1)),
        ["AAA"],
        request(),
        [(0.0, 0.0)],
    )
    assert report["matched_own_target"] == 1
    assert report["matched_market"] == 1
    assert report["results"][0]["terminal_wealth"] == pytest.approx(20_000)


def test_user_grid_rejects_fewer_than_twenty_users() -> None:
    with pytest.raises(ValueError, match="at least 20"):
        default_user_targets(19)
