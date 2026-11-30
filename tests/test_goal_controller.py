"""Invariants of the goal-based controller and conservative risk model."""

import numpy as np
import pytest

from financial_strategy.portfolio.goal import (
    RISK_FREE,
    Bounds,
    GoalSpec,
    decide,
    drawdown_cushion,
    efficient_frontier,
    feasibility,
    hit_probability,
    max_return,
    min_variance,
    prior_mu,
    sigma_allowed,
)
from financial_strategy.portfolio.risk_model import conservative_cov, qlike, shrunk_correlation


def _market(n=4, seed=0):
    rng = np.random.default_rng(seed)
    vols = np.linspace(0.12, 0.45, n)
    corr = 0.3 * np.ones((n, n)) + 0.7 * np.eye(n)
    cov = corr * np.outer(vols, vols)
    mu = RISK_FREE + 0.05 * np.linspace(0.6, 1.8, n)
    return mu, cov, rng


def _decide(mu, cov, goal, *, drawdown=0.0, value_ratio=1.0, remaining=None, cash=0.0, z=1.6, current=None):
    b = Bounds(min_weight=0.02, max_weight=0.6)
    n = len(mu)
    frontier = efficient_frontier(mu, cov, b)
    return decide(
        mu=mu,
        cov=cov,
        frontier=frontier,
        current=np.full(n, 1 / n) if current is None else current,
        current_cash=cash,
        goal=goal,
        value_ratio=value_ratio,
        drawdown=drawdown,
        remaining_sessions=goal.horizon_sessions if remaining is None else remaining,
        z=z,
        b=b,
    )


def test_goal_spec_validation():
    with pytest.raises(ValueError):
        GoalSpec(0.1, 252, 0.15)  # drawdown must be negative
    with pytest.raises(ValueError):
        GoalSpec(0.1, 5, -0.15)
    with pytest.raises(ValueError):
        GoalSpec(0.1, 252, -0.15, cash_cap=0.9)
    assert abs(GoalSpec(0.10, 126, -0.15).horizon_target - (1.1**0.5 - 1)) < 1e-12


def test_hit_probability_monotone():
    assert hit_probability(0.10, 0.2, 1, 0.05) > hit_probability(0.10, 0.2, 1, 0.15)
    assert hit_probability(0.12, 0.2, 1, 0.05) > hit_probability(0.08, 0.2, 1, 0.05)
    assert hit_probability(0.10, 0.2, 1, 0.05, cost=0.01) < hit_probability(0.10, 0.2, 1, 0.05)
    assert hit_probability(0.0, 0.2, 1, -1.0) == 1.0


def test_max_return_matches_bruteforce_lp():
    mu = np.array([0.03, 0.09, 0.05])
    w = max_return(mu, Bounds(min_weight=0.1, max_weight=0.6))
    assert np.allclose(w, [0.1, 0.6, 0.3])


def test_frontier_is_ordered_and_bounded():
    mu, cov, _ = _market(6)
    b = Bounds()
    f = efficient_frontier(mu, cov, b)
    s = [float(np.sqrt(w @ cov @ w)) for w in f]
    m = [float(w @ mu) for w in f]
    assert all(np.diff(s) > -1e-6) and all(np.diff(m) > -1e-6)
    for w in f:
        assert abs(w.sum() - 1) < 1e-9
        assert w.min() >= b.min_weight - 1e-9 and w.max() <= b.max_weight + 1e-9
    assert np.allclose(f[0], min_variance(cov, b), atol=1e-6)


def test_reachable_target_does_not_use_whole_risk_budget():
    mu, cov, _ = _market()
    easy = _decide(mu, cov, GoalSpec(0.02, 252, -0.40))
    hard = _decide(mu, cov, GoalSpec(0.20, 252, -0.40))
    assert easy["sigma"] < hard["sigma"]
    assert easy["sigma"] < 0.8 * easy["budget"]


def test_ahead_of_target_derisks():
    mu, cov, _ = _market()
    goal = GoalSpec(0.10, 252, -0.40)
    behind = _decide(mu, cov, goal, value_ratio=0.98, remaining=126)
    ahead = _decide(mu, cov, goal, value_ratio=1.20, remaining=126)
    assert ahead["required"] < 0 < behind["required"]
    assert ahead["sigma"] <= behind["sigma"] + 1e-9


def test_exhausted_drawdown_budget_is_reported_not_relaxed():
    mu, cov, _ = _market()
    goal = GoalSpec(0.10, 252, -0.15)
    d = _decide(mu, cov, goal, drawdown=-0.15)
    assert drawdown_cushion(-0.15, -0.15) == 0
    assert d["budget"] == 0 and d["status"] == "drawdown_budget_exhausted"
    w_min = min_variance(cov, Bounds(min_weight=0.02, max_weight=0.6))
    # Moves toward min variance within the turnover cap; never toward risk.
    assert d["sigma"] <= float(np.sqrt(np.full(4, 0.25) @ cov @ np.full(4, 0.25)))
    assert np.abs(d["weights"] - w_min).sum() < np.abs(np.full(4, 0.25) - w_min).sum()


def test_cash_used_only_as_capped_buffer():
    mu, cov, _ = _market()
    calm = _decide(mu, cov, GoalSpec(0.12, 252, -0.40, cash_cap=0.2))
    assert calm["cash"] == 0.0  # target above risk-free: no cash hoarding
    stressed = _decide(mu, cov, GoalSpec(0.12, 252, -0.15, cash_cap=0.2), drawdown=-0.15)
    assert 0 < stressed["cash"] <= 0.2 + 1e-12


def test_sigma_budget_shrinks_with_cushion():
    assert sigma_allowed(0.15, 252, 1.6) > sigma_allowed(0.05, 252, 1.6)
    assert sigma_allowed(0.10, 63, 1.6) > sigma_allowed(0.10, 252, 1.6)


def test_feasibility_flags_impossible_drawdown():
    mu, cov, _ = _market()
    f = efficient_frontier(mu, cov, Bounds(min_weight=0.02, max_weight=0.6))
    bad = feasibility(mu, cov, f, GoalSpec(0.10, 252, -0.05), z=1.6)
    good = feasibility(mu, cov, f, GoalSpec(0.10, 252, -0.40), z=1.6)
    assert not bad["drawdown_feasible"] and bad["options_if_infeasible"]
    assert good["drawdown_feasible"] and good["best_p_hit"] is not None


def _prices(seed=1, n=5, days=400):
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0004, 0.015, size=(days, n)) + rng.normal(0, 0.01, size=(days, 1))
    return 100 * np.cumprod(1 + r, axis=0)


def test_conservative_cov_psd_and_point_in_time():
    close = _prices()
    t = 300
    cov = conservative_cov(close, t)
    assert np.linalg.eigvalsh(cov).min() > 0 and np.allclose(cov, cov.T)
    future = close.copy()
    future[t:] *= 3
    assert np.allclose(conservative_cov(future, t), cov)
    with pytest.raises(ValueError):
        conservative_cov(close, 50)


def test_conservative_vol_reacts_to_recent_spike():
    close = _prices()
    spiked = close.copy()
    r = spiked[1:] / spiked[:-1] - 1
    r[-30:, 0] *= 4
    spiked = np.vstack([spiked[:1], spiked[0] * np.cumprod(1 + r, axis=0)])
    base = np.sqrt(np.diag(conservative_cov(close, len(close))))
    hot = np.sqrt(np.diag(conservative_cov(spiked, len(spiked))))
    assert hot[0] > 1.5 * base[0]


def test_vol_multipliers_validated():
    close = _prices()
    with pytest.raises(ValueError):
        conservative_cov(close, 300, vol_multipliers=[0.5, 1, 1, 1, 1])
    up = conservative_cov(close, 300, vol_multipliers=[2, 1, 1, 1, 1])
    assert up[0, 0] > 3.9 * conservative_cov(close, 300)[0, 0]


def test_shrunk_correlation_and_qlike():
    r = np.random.default_rng(3).normal(size=(60, 6))
    corr, lam = shrunk_correlation(r)
    assert 0 <= lam <= 1 and np.allclose(np.diag(corr), 1)
    assert qlike(0.04, 0.04) == pytest.approx(0)
    assert qlike(0.01, 0.04) > qlike(0.04, 0.04)


def test_prior_mu_uses_only_past_and_is_structural():
    close = _prices()
    index = close.mean(axis=1)
    mu, beta = prior_mu(close, index, 300)
    future = close.copy()
    future[300:] *= 2
    assert np.allclose(prior_mu(future, index, 300)[0], mu)
    assert np.all(mu >= RISK_FREE) and np.all(beta > 0)


def test_anchor_keeps_equal_weight_unless_model_sees_real_gain():
    n = 4
    cov = (0.3 * np.ones((n, n)) + 0.7 * np.eye(n)) * 0.04
    mu = np.full(n, 0.09) + np.array([0.0, 0.0005, 0.001, 0.0015])  # near-flat prior
    goal = GoalSpec(0.08, 252, -0.40)
    b = Bounds(min_weight=0.02, max_weight=0.6)
    ew = np.full(n, 1 / n)
    f = efficient_frontier(mu, cov, b)
    kw = dict(mu=mu, cov=cov, frontier=f, current=ew, current_cash=0.0, goal=goal,
              value_ratio=1.0, drawdown=0.0, remaining_sessions=252, z=1.6, b=b)
    anchored = decide(**kw, anchor=ew)
    assert not anchored["trade"] or np.abs(anchored["weights"] - ew).sum() < 0.05


def test_partial_derisk_stops_between_anchor_and_min_variance():
    mu, cov, _ = _market()
    b = Bounds(min_weight=0.02, max_weight=0.6)
    ew = np.full(4, 0.25)
    f = efficient_frontier(mu, cov, b)
    kw = dict(mu=mu, cov=cov, frontier=f, current=ew, current_cash=0.0,
              goal=GoalSpec(0.10, 252, -0.15), value_ratio=1.0, drawdown=-0.15,
              remaining_sessions=252, z=1.6, b=Bounds(min_weight=0.02, max_weight=0.6, max_turnover=1.0))
    full = decide(**kw, anchor=ew, derisk_frac=0.0)
    half = decide(**kw, anchor=ew, derisk_frac=0.5)
    s_ew = float(np.sqrt(ew @ cov @ ew))
    assert full["status"] == half["status"] == "drawdown_budget_exhausted"
    assert full["sigma"] < half["sigma"] < s_ew
