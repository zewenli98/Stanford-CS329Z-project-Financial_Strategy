import pytest

from financial_strategy.portfolio.paired import cost_summary, cost_table, execute_open

USER = {"excess_return": 0.0, "extra_volatility": 0.05}
PREV = {"X": 10.0, "Y": 10.0}
FILL = {"X": 10.0, "Y": 10.0}
CLOSE = {"X": 10.0, "Y": 10.05}
RANGES = {"X": 0.01, "Y": 0.01}


def run(weights):
    book = {"shares": {"X": 5.0}, "cash": 50.0}
    return execute_open(book, weights, PREV, FILL, CLOSE, RANGES, 0.0, 0.02, USER)


def test_cost_is_charged_on_traded_stock_dollars_only_and_does_not_touch_the_account():
    state, _, record = run({"Y": 1.0})
    # Sell $50 of X, buy $100 of Y. Using cash to buy is not charged twice.
    assert record["traded_dollars"] == pytest.approx(150.0)
    costs = record["cost_sensitivity"]
    assert costs["0"]["portfolio_return"] == pytest.approx(record["portfolio_return"])
    assert costs["10"]["cost_dollars"] == pytest.approx(0.15)
    assert costs["10"]["portfolio_return"] == pytest.approx((100.5 - 0.15) / 100 - 1)
    assert state["shares"] == {"Y": pytest.approx(10.0)} and state["cash"] == 0
    assert record["closing_nav"] == pytest.approx(100.5)


def test_cost_can_flip_a_narrow_joint_hit():
    _, _, record = run({"Y": 1.0})
    tight = {**USER, "excess_return": 0.0049}
    _, _, record = execute_open(
        {"shares": {"X": 5.0}, "cash": 50.0},
        {"Y": 1.0},
        PREV,
        FILL,
        CLOSE,
        RANGES,
        0.0,
        0.02,
        tight,
    )
    flags = [record["cost_sensitivity"][bp]["both_hit"] for bp in ("0", "5", "10")]
    assert flags == [True, False, False]


def test_holding_costs_nothing_and_summary_pairs_a_with_b():
    _, _, held = run(None)
    assert held["traded_dollars"] == 0
    assert held["cost_sensitivity"]["10"]["portfolio_return"] == held["portfolio_return"]
    _, _, traded = run({"Y": 1.0})
    rows = [
        {
            **held,
            "strategy": "llm_history_only",
            "session": "d",
            "starting_portfolio_id": 1,
            "user": "u",
        },
        {
            **traded,
            "strategy": "llm_with_range",
            "session": "d",
            "starting_portfolio_id": 1,
            "user": "u",
        },
    ]
    report = cost_summary(rows)
    delta = report["forecast_minus_history"]
    assert delta["0"]["pairs"] == 1
    assert delta["10"]["return_delta"] < delta["0"]["return_delta"]
    assert "B - A both goals" in cost_table(report)
