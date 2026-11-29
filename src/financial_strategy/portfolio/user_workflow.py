"""One rebalance workflow, starting from the user's account.

Estimating the next session's high-low range is a node in that workflow. The
node may run the research LangGraph. Its ranking is a risk reference for the
user's cap. The names the user may trade are chosen later, from stocks that
have a price on the decision day.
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
