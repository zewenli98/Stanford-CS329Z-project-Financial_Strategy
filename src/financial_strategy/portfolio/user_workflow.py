"""One user's day: from the user's question back to the user.

1. ``read_user``: the user asks for a return above the S&P 500 and a cap on the
   portfolio's range, starting from their shares and cash.
2. ``estimate_range``: controlling that risk needs tomorrow's range for each stock,
   so this node runs the range forecast (mean20, the earnings multiplier, then the
   four research subagents: researcher, verifier, sentiment, forecaster). The
   forecast is computed once per day and shared by every user.
3. ``rebalance``: the portfolio model picks weights for this user's two goals using
   that forecast. Orders fill at the open; after the close the account is graded on
   whether the return target and the range cap were met, and that result becomes
   the user's memory for the next day.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph


class UserDayState(TypedDict):
    request: dict[str, Any]
    range_reference: dict[str, Any]
    result: dict[str, Any]


def run_user_day(
    request: dict[str, Any],
    estimate_range: Callable[[dict[str, Any]], dict[str, Any]],
    rebalance: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    """Read the accounts, estimate tomorrow's range, then choose weights."""

    if not request.get("account_count"):
        raise ValueError("a user rebalance starts from at least one account")

    def read_user(state: UserDayState) -> dict[str, Any]:
        return {}

    def estimate(state: UserDayState) -> dict[str, Any]:
        reference = estimate_range(state["request"])
        if "ranks" not in reference or "predicted_ranges" not in reference:
            raise ValueError("the range node must return ranks and predicted ranges")
        return {"range_reference": reference}

    def decide(state: UserDayState) -> dict[str, Any]:
        return {"result": rebalance(state["request"], state["range_reference"])}

    builder = StateGraph(UserDayState)
    builder.add_node("read_user", read_user)
    builder.add_node("estimate_range", estimate)
    builder.add_node("rebalance", decide)
    builder.add_edge(START, "read_user")
    builder.add_edge("read_user", "estimate_range")
    builder.add_edge("estimate_range", "rebalance")
    builder.add_edge("rebalance", END)
    final = builder.compile().invoke(
        {"request": request, "range_reference": {}, "result": {}}
    )
    return final["result"]
