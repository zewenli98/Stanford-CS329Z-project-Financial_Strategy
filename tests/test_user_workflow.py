"""The rebalance graph starts from the user and estimates range before weights."""

import pytest

from financial_strategy.portfolio.user_workflow import run_user_day


def test_range_estimate_runs_after_the_account_and_before_the_weights() -> None:
    order = []

    def estimate(request):
        order.append(("estimate", request["decision_day"]))
        return {"ranks": {"AAPL": 1}, "predicted_ranges": {"AAPL": 0.04}, "run_id": "day"}

    def rebalance(request, reference):
        order.append(("rebalance", reference["ranks"]["AAPL"]))
        assert request["account_count"] == 2
        return {"run_id": reference["run_id"]}

    result = run_user_day(
        {"account_count": 2, "decision_day": "2026-08-27"},
        estimate,
        rebalance,
    )

    assert order == [("estimate", "2026-08-27"), ("rebalance", 1)]
    assert result == {"run_id": "day"}


def test_a_day_with_no_account_does_not_estimate_a_range() -> None:
    def estimate(_request):
        raise AssertionError("range research must wait for an account")

    with pytest.raises(ValueError, match="at least one account"):
        run_user_day({"account_count": 0}, estimate, lambda _request, _reference: {})
