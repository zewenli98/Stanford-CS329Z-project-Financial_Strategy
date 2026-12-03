from copy import deepcopy

import pytest

from financial_strategy.portfolio.alternatives import (
    alternative_summary,
    plan_alternatives,
    score_alternatives,
)
from financial_strategy.portfolio.paired import execute_open

USER = {"excess_return": 0.001, "extra_volatility": 0.005}
HISTORY = {"X": 0.002, "Y": 0.004}
RANGES = {"X": 0.03, "Y": 0.01}


def plan(current, weights, ranges=RANGES, max_names=5):
    return plan_alternatives(current, weights, HISTORY, ranges, (0.0, 0.01), USER, max_names, 0.4)


def evaluate(book, proposal, prepared, realized):
    previous = {"X": 10.0, "Y": 10.0}
    fills = {"X": 15.0, "Y": 8.0}
    closes = {"X": 12.0, "Y": 9.0}
    quotes = (previous, fills, closes, realized, 0.01, 0.02, USER)
    after, _, actual = execute_open(book, proposal, *quotes)
    original = deepcopy((book, after, actual))
    comparison = score_alternatives(prepared, book, actual, *quotes)
    assert (book, after, actual) == original
    return comparison, actual


def test_frozen_targets_and_identical_actual_result_with_price_gap():
    book = {"shares": {"X": 4}, "cash": 60}
    proposal = {"Y": 0.4}
    prepared = plan({"X": 0.4}, proposal)
    half = prepared["plans"]["half"]
    assert half["target_weights"] == {"X": 0.2, "Y": 0.2}
    preferred = prepared["preferred_before_session"]
    result, actual = evaluate(book, proposal, prepared, RANGES)
    assert result["preferred_before_session"] == preferred
    assert result["plans"]["hold"]["outcome"]["closing_nav"] == 108
    assert half["outcome"]["closing_nav"] == pytest.approx(
        120 * (0.6 + 0.2 * 12 / 15 + 0.2 * 9 / 8)
    )
    assert result["plans"]["model"]["outcome"].items() <= actual.items()


@pytest.mark.parametrize("proposal", [None, {}])
def test_atomic_fallback_and_deliberate_cash(proposal):
    prepared = plan({"X": 0.4}, proposal)
    result, _ = evaluate({"shares": {"X": 4}, "cash": 60}, proposal, prepared, RANGES)
    plans = result["plans"]
    if proposal is None:
        assert plans["half"]["outcome"] == plans["hold"]["outcome"] == plans["model"]["outcome"]
    else:
        assert plans["model"]["outcome"]["cash_weight"] == pytest.approx(1)
        assert plans["half"]["target_weights"] == {"X": 0.2}


def test_unexecutable_midpoint_missing_range_and_legacy_rows():
    book = {"shares": {"X": 4}, "cash": 60}

    def row(realized):
        options = plan({"X": 0.4}, {"Y": 0.4}, max_names=1)
        assert options["plans"]["half"]["constraint_issues"] == ["too_many_positions"]
        assert options["preferred_before_session"] != "half"
        result, _ = evaluate(book, {"Y": 0.4}, options, realized)
        return {"strategy": "llm_with_range", "alternatives": result}

    rows = [row(RANGES), row({"X": float("nan"), "Y": 0.01}), {"strategy": "llm_with_range"}]
    for p in rows[0]["alternatives"]["plans"].values():
        p["range_revision_impact"] = {"transition": "within_to_over"}
    stats = alternative_summary(rows)["llm_with_range"]
    assert stats["range_revision_transitions"] == {
        "model": {"within_to_over": 1}, "hold": {"within_to_over": 1},
    }
    assert (stats["total_account_days"], stats["recorded"], stats["matched"]) == (3, 2, 0)
    assert stats["model_minus_hold"]["pairs"] == 1
    assert stats["missing_outcomes"] == 1
    assert stats["by_plan"]["half"] is None


def test_missing_history_does_not_peek_at_realized_prices_or_default_to_zero():
    result = plan({"X": 0.4}, {"Y": 0.4}, ranges={"Y": 0.01})
    assert result["preferred_before_session"] is None
    assert result["plans"]["hold"]["estimate"] is None
    assert result["plans"]["model"]["estimate"]["portfolio_range"] == pytest.approx(0.004)


def test_revision_impact_uses_fixed_weights_signed_deltas_and_premarket_cap():
    from financial_strategy.portfolio.alternatives import range_revision_impact

    alternatives = plan({"X": 0.4}, {"Y": 0.4})
    caps = alternatives["estimated_range_cap"]
    states = []
    for item in alternatives["plans"].values():
        weights = item["target_weights"]
        r = range_revision_impact(
            alternatives["previous_weights"] if weights is None else weights,
            {"X": 0.02, "Y": 0.06},
            {"X": 0.06, "Y": 0.02},
            caps,
        )
        states.append(r["transition"])
        assert r["risk_delta"] == pytest.approx(
            sum(x["weighted_delta"] for x in r["contributions"].values())
        )
    assert states == ["within_to_over", "over_to_over", "over_to_within"]
    half = range_revision_impact(
        {"X": 0.2, "Y": 0.2}, {"X": 0.02, "Y": 0.06}, {"X": 0.06, "Y": 0.02}, 0.016
    )
    assert half["transition"] == "within_to_within"
    assert half["largest_symbols"] == ["X", "Y"]
    assert not half["contributions"]["X"]["reverting_revision_flips_status"]
    assert half["contributions"]["Y"]["reverting_revision_flips_status"]
    missing = range_revision_impact({"X": 0.2, "Y": 0.2}, {"X": 0.02}, {"X": 0.03, "Y": 0.04}, 0)
    assert missing["transition"] == "unavailable" and missing["missing_symbols"] == ["Y"]
    assert missing["largest_symbols"] == [] and missing["risk_delta"] is None
    cash = range_revision_impact({}, {}, {}, 0)
    assert cash["largest_symbols"] == [] and cash["transition"] == "within_to_within"
    stationary = range_revision_impact({"X": 0.3}, {"X": 0.02}, {"X": 0.02}, 0.001)
    assert stationary["largest_symbols"] == [] and stationary["transition"] == "over_to_over"


def test_realized_cap_transition_and_flipped_plan_movers():
    from financial_strategy.portfolio.alternatives import range_revision_impact

    r = range_revision_impact(
        {"X": 0.5}, {"X": 0.02}, {"X": 0.04}, cap=0.015, realized_cap=0.005
    )
    assert r["transition"] == "within_to_over"
    assert r["realized_cap_transition"] == "over_to_over"
    assert r["largest_symbols"] == ["X"]
    assert range_revision_impact({"X": 0.5}, {"X": 0.02}, {"X": 0.04}, 0.03)[
        "realized_cap_transition"
    ] == "unavailable"

    book = {"shares": {"X": 4}, "cash": 60}
    options = plan({"X": 0.4}, {"Y": 0.4})
    for p in options["plans"].values():
        w = p["target_weights"] or options["previous_weights"]
        p["range_revision_impact"] = range_revision_impact(
            w, {"X": 0.02, "Y": 0.06}, {"X": 0.06, "Y": 0.02}, 0.016, realized_cap=0.02
        )
    result, _ = evaluate(book, {"Y": 0.4}, options, RANGES)
    stats = alternative_summary([{"strategy": "llm_with_range", "alternatives": result}])[
        "llm_with_range"
    ]
    assert stats["realized_cap_transitions"]["hold"] == {"within_to_over": 1}
    assert stats["largest_revision_symbols"]["hold"]["largest_on_flipped_plans"] == [("X", 1)]
    assert set(stats["cost_by_plan"]) == {"hold", "half", "model"}
    assert stats["cost_by_plan"]["hold"]["0"] >= stats["cost_by_plan"]["hold"]["10"]
