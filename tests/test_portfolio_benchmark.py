"""Baselines and the joint scorer for the daily allocation benchmark."""

from financial_strategy.portfolio.benchmark import (
    cash_weights,
    chase_weights,
    score_allocation,
    screen_weights,
    summarize,
)

ROWS = [
    {"symbol": "WILD", "daily_return": 0.02, "daily_volatility": 0.05},
    {"symbol": "CALM", "daily_return": 0.01, "daily_volatility": 0.01},
]


def test_cash_meets_a_nonnegative_cap_and_can_miss_the_return() -> None:
    assert cash_weights() == {}
    scored = score_allocation(
        {},
        {},
        {},
        index_return=0.01,
        index_range=0.02,
        excess_target=0.0,
        extra_volatility=0.0,
    )
    assert scored["volatility_hit"]
    assert not scored["return_hit"]
    assert not scored["both_hit"]


def test_screen_drops_a_name_whose_trailing_range_exceeds_the_cap() -> None:
    weights = screen_weights(ROWS, trailing_index_range=0.01, extra_volatility=0.0)
    assert weights == {"CALM": 1.0}


def test_chase_keeps_the_highest_trailing_return() -> None:
    assert chase_weights(ROWS, max_names=1) == {"WILD": 1.0}


def test_task_success_counts_only_days_that_clear_both_targets() -> None:
    report = summarize(
        [
            {"return_hit": True, "volatility_hit": True, "both_hit": True},
            {"return_hit": True, "volatility_hit": False, "both_hit": False},
        ]
    )
    assert report["task_success"] == 1
    assert report["return_hits"] == 2
    assert report["volatility_hits"] == 1
