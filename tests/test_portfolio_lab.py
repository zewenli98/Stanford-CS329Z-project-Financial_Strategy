"""Independent numerical, information-boundary and spending invariants."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest

from financial_strategy.portfolio.core import (
    Document,
    EffectModel,
    Fact,
    Limits,
    compile_facts,
    optimize,
    scenario_priority,
    settle_period,
    verify_fact,
)
from financial_strategy.portfolio.live import DollarLedger
from financial_strategy.portfolio.study import baseline


def test_optimizer_matches_independent_two_asset_grid():
    mu = np.array([0.03, 0.005])
    cov = np.array([[0.09, 0.006], [0.006, 0.01]])
    current = np.array([0.5, 0.5])
    lim = Limits(annual_vol=0.18, min_weight=0.02, max_weight=0.98)
    sol = optimize(mu, cov, current, lim)
    assert sol.status == "optimal"
    grid = np.linspace(0.02, 0.98, 100001)
    w = np.c_[grid, 1 - grid]
    feasible = (np.einsum("ij,jk,ik->i", w, cov, w) <= lim.annual_vol**2) & (
        np.abs(w - current).sum(axis=1) / 2 <= lim.max_turnover
    )
    scores = w @ mu - lim.fee_bps / 1e4 * np.abs(w - current).sum(axis=1)
    assert abs(sol.net_expected_return - scores[feasible].max()) < 1e-6
    assert max(sol.residuals.values()) < 2e-7


def test_infeasible_risk_not_silently_relaxed():
    sol = optimize(
        [0.02, 0.01], np.diag([0.16, 0.16]), [0.5, 0.5], Limits(annual_vol=0.10, max_weight=0.8)
    )
    assert sol.status == "infeasible" and sol.weights is None
    assert sol.min_feasible_vol > 0.28


def test_transaction_cost_can_prevent_trading():
    lim = Limits(annual_vol=0.5, max_weight=0.8, fee_bps=200, min_gain_bps=0)
    sol = optimize([0.011, 0.01], np.eye(2) * 0.01, [0.5, 0.5], lim)
    assert sol.status == "optimal"
    assert np.allclose(sol.weights, [0.5, 0.5], atol=1e-6)


def test_invalid_matrix_and_nonfinite_inputs_rejected():
    for cov in [np.array([[0.1, 0.2], [0, 0.1]]), np.diag([-0.1, 0.1])]:
        with pytest.raises(ValueError):
            optimize([0.1, 0.2], cov, [0.5, 0.5], Limits(max_weight=0.8))
    with pytest.raises(ValueError):
        optimize([float("nan"), 0.1], np.eye(2), [0.5, 0.5], Limits())


def example():
    doc = Document(
        "d",
        "A",
        "2024-01-01T12:00:00+00:00",
        "The board approved a share repurchase program today.",
        "https://example.org",
        "event",
    )
    start = doc.text.index("board")
    end = len(doc.text)
    fact = Fact("d", "buyback", doc.text[start:end], start, end, doc.sha256)
    model = EffectModel([0, 0, 0.005, 0, 0], [0.01] * 5, [50] * 5, "2023-12-31")
    return doc, fact, model


def test_future_unread_and_fabricated_evidence_rejected():
    doc, fact, _ = example()
    assert verify_fact(fact, doc, "2023-12-31T00:00:00+00:00", {"d"})[1] == "future_source"
    assert verify_fact(fact, doc, "2024-01-02T00:00:00+00:00", set())[1] == "document_not_read"
    wrong = replace(fact, quote="invented " + fact.quote)
    assert not verify_fact(wrong, doc, "2024-01-02T00:00:00+00:00", {"d"})[0]


def test_repeated_claim_and_event_do_not_stack_alpha():
    doc, fact, model = example()
    delta, accepted, rejected = compile_facts(
        [fact, fact], {"d": doc}, "2024-01-02T00:00:00+00:00", {"d": 1}, model, {"d"}
    )
    assert delta["A"] == pytest.approx(0.005 * 0.95)
    assert len(accepted) == 1 and rejected[0]["reason"] == "duplicate_event"


def test_unsupported_effect_preserves_zero_update():
    doc, fact, model = example()
    model.counts = [0] * 5
    delta, accepted, _ = compile_facts(
        [fact], {"d": doc}, "2024-01-02T00:00:00+00:00", {"d": 1}, model, {"d"}
    )
    assert delta["A"] == 0 and not accepted[0]["effect"]["supported"]


def test_future_prices_cannot_change_baseline():
    rng = np.random.default_rng(329)
    close = np.cumprod(1 + rng.normal(0, 0.01, (200, 3)), axis=0) * 100
    before = baseline(close, 150)
    close[150:] *= 20
    after = baseline(close, 150)
    assert all(np.array_equal(a, b) for a, b in zip(before, after, strict=True))


def test_fee_and_weight_drift_accounting():
    w, r = settle_period([0.5, 0.5], [[0.1, -0.1], [0, 0.1]], 0.002)
    assert r[0] == pytest.approx(-0.002)
    assert r[1] == pytest.approx(0.045)
    assert w.sum() == pytest.approx(1)
    assert np.prod(1 + r) == pytest.approx(0.998 * 1.045)


def test_persistent_ledger_atomic_cap_and_unknown_usage(tmp_path):
    path = tmp_path / "ledger.json"
    ledger = DollarLedger(path, cap=1.0)

    def request(i):
        try:
            key = ledger.reserve(0.2, str(i))
            ledger.settle(key, None, "unknown_usage")
            return True
        except RuntimeError:
            return False

    with ThreadPoolExecutor(max_workers=6) as pool:
        completed = list(pool.map(request, range(20)))
    state = DollarLedger(path, cap=1.0).read()
    assert sum(completed) == 5 and state["spent_usd"] == pytest.approx(1)
    assert state["holds"] == {}
    with pytest.raises(ValueError):
        DollarLedger(path, cap=20)


def test_priority_zero_when_no_scenario_changes_input():
    lim = Limits(annual_vol=0.5, max_weight=0.8)
    mu = np.array([0.02, 0.01])
    cov = np.eye(2) * 0.01
    current = np.array([0.5, 0.5])
    sol = optimize(mu, cov, current, lim)
    p = scenario_priority(0, mu, cov, current, lim, np.array(sol.weights), [0, 0])
    assert p["regret"] < 1e-7
