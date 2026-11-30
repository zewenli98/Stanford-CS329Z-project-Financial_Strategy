from dataclasses import replace

import numpy as np
import pytest

from financial_strategy.portfolio.analogues import (
    AnaloguePolicy,
    EventQuery,
    HistoricalCase,
    Match,
    decision_envelope,
    estimate,
    research,
    retrieve,
)
from financial_strategy.portfolio.core import Limits, is_feasible
from financial_strategy.portfolio.triggers import WatchCondition


def event(key="target", symbol="A", day=400, direction=None, state=(0.0,) * 5):
    return EventQuery(
        key, symbol, day, "2026-01-01T14:00:00+00:00", "earnings", ("earnings",), state, direction
    )


def historical(key="past", symbol="B", day=100, value=0.02, direction=None):
    e = replace(event(key, symbol, day, direction), asof="2024-01-01T14:00:00+00:00")
    return HistoricalCase(e, day + 20, "2024-02-01T14:00:00+00:00", value)


def bank():
    return [
        historical(f"{block}:{issuer}", chr(65 + issuer), 10 + 40 * block, 0.02)
        for block in range(6)
        for issuer in range(4)
    ]


def test_future_labels_self_event_and_opposite_direction_are_excluded():
    q = event(direction=1)
    valid = historical(direction=1)
    future_label = replace(
        valid,
        event=replace(valid.event, key="future_label"),
        outcome_available_at="2026-01-02T14:00:00+00:00",
    )
    same_open_day = historical("same_open", day=380, direction=1)
    self_event = replace(valid, event=replace(valid.event, key=q.key))
    opposite = historical("opposite", day=200, direction=-1)
    result = retrieve(q, [future_label, same_open_day, self_event, opposite, valid], 20)
    assert [m.case.event.key for m in result] == [valid.event.key]


def test_ranking_and_inclusion_are_blind_to_historical_returns():
    cases = bank()
    original = retrieve(event(), cases, 12)
    reversed_labels = [replace(c, residual_return=(-1) ** i * 0.8) for i, c in enumerate(cases)]
    altered = retrieve(event(), reversed_labels, 12)
    assert [(m.case.event.key, m.similarity) for m in original] == [
        (m.case.event.key, m.similarity) for m in altered
    ]


def test_many_issuers_one_market_period_do_not_become_strong_evidence():
    cases = [historical(str(i), str(i), 100, value=0.10) for i in range(40)]
    result = estimate(retrieve(event(), cases, 48))
    assert result["blocks"] == 1
    assert not result["supported"]
    assert result["delta"] == 0
    assert result["lower"] < 0 < result["upper"]


def test_repeated_issuer_in_a_time_block_is_not_counted_twice():
    a, b = historical("a", day=100), historical("b", day=105)
    assert len(retrieve(event(), [a, b], 12)) == 1


def test_supported_effect_is_shrunk_and_not_an_outcome_probability():
    evidence = estimate(retrieve(event(), bank(), 48))
    assert evidence["supported"]
    assert evidence["blocks"] == pytest.approx(6)
    assert evidence["effective_blocks"] == pytest.approx(6)
    assert evidence["delta"] == pytest.approx(0.02 * 6 / (6 + 8))
    assert evidence["lower"] < evidence["delta"] < evidence["upper"]
    assert "not_outcome_probability" in evidence["band_kind"]


def test_allocation_envelope_keeps_units_covariance_and_hard_constraints():
    cov = np.eye(4) * 0.04
    original = cov.copy()
    current = np.full(4, 0.25)
    limits = Limits(annual_vol=0.15)
    e = {"delta": 0.005, "lower": -0.01, "upper": 0.02}
    result = decision_envelope(np.zeros(4), cov, current, limits, 0, e)
    assert result["status"] == "optimal"
    assert np.array_equal(cov, original)
    for value in result["scenarios"].values():
        assert is_feasible(value["weights"], cov, current, limits)
    with pytest.raises(ValueError, match="existing holding"):
        decision_envelope(np.zeros(4), cov, current, limits, 4, e)


def test_no_evidence_returns_base_and_valid_executable_followup():
    result = research(event(), [], np.zeros(4), np.eye(4) * 0.04, np.full(4, 0.25), Limits(), 0)
    assert not result["effect_used"]
    assert result["selected"] == result["rounds"][-1]["decision"]["base"]
    assert result["stop_reason"] == "available_evidence_exhausted"
    WatchCondition(**result["followup"])


def test_decision_insensitivity_can_stop_with_weak_evidence_without_using_effect():
    result = research(
        event(),
        [],
        np.array([0.1, -0.1, -0.1, -0.1]),
        np.eye(4) * 0.04,
        np.full(4, 0.25),
        Limits(),
        0,
    )
    assert result["stop_reason"] == "decision_insensitive_use_base"
    assert not result["effect_used"]
    assert len(result["rounds"]) == 1


def test_budget_exhaustion_does_not_publish_an_unstable_proposal():
    # Many cases are still only one time block; nonzero plausible effects matter.
    cases = [historical(str(i), str(i), 100) for i in range(60)]
    result = research(
        event(),
        cases,
        np.zeros(4),
        np.eye(4) * 0.04,
        np.full(4, 0.25),
        Limits(),
        0,
        AnaloguePolicy(batches=(12,)),
    )
    assert result["stop_reason"] == "research_budget_exhausted"
    assert not result["effect_used"]


def test_mean_uncertainty_is_not_replaced_by_case_count():
    matches = [Match(c, 1.0, 0.0, ()) for c in bank()]
    e = estimate(matches)
    doubled = estimate(matches + matches)
    assert e["effective_blocks"] == pytest.approx(doubled["effective_blocks"])
    assert e["lower"] == pytest.approx(doubled["lower"])


def test_invalid_cases_and_policies_fail_before_retrieval():
    with pytest.raises(ValueError, match="same 20-session"):
        replace(historical(), outcome_end_index=130)
    with pytest.raises(ValueError, match="increase"):
        AnaloguePolicy(batches=(24, 12))
    with pytest.raises(ValueError, match="direction"):
        event(direction=0)


def test_consistent_supported_evidence_can_publish_a_stable_proposal():
    result = research(event(), bank(), np.zeros(4), np.eye(4) * 0.04, np.full(4, 0.25), Limits(), 0)
    assert result["effect_used"]
    assert result["stop_reason"] == "evidence_and_decision_stable"
    assert result["selected"]["weights"][0] > 0.25


def test_many_mature_but_conflicting_cases_do_not_count_as_decision_certainty():
    cases = [replace(c, residual_return=0.1 if i % 8 < 4 else -0.1) for i, c in enumerate(bank())]
    result = research(event(), cases, np.zeros(4), np.eye(4) * 0.04, np.full(4, 0.25), Limits(), 0)
    assert result["rounds"][-1]["evidence"]["supported"]
    assert not result["effect_used"]
    assert result["stop_reason"] == "available_evidence_exhausted"
