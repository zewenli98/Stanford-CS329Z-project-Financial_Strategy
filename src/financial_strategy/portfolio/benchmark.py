"""CS329Z-style benchmark for one daily S&P allocation request.

The evaluation lecture splits a benchmark into a request, an environment, a
stopping rule, and scorers. Task success is separate from tool-call accuracy.
The workflows below use the same trailing table as the agent and never call a model.
"""

from __future__ import annotations

SPEC = {
    "name": "sp500_daily_allocation",
    "request": (
        "Allocate at most five long-only stocks plus cash so the next session's "
        "return beats the S&P 500 by the user's spread and the next session's "
        "high-low range stays within the index range plus the user's spread."
    ),
    "environment": (
        "Sixty trailing sessions of daily return and high-low range, identities "
        "masked as company ids. Tools are get_index, screen, get_symbols, and "
        "submit_portfolios. The scored session is hidden."
    ),
    "stopping": "Stop on submit_portfolios, or after six tool rounds.",
    "scorers": {
        "task_success": "The return spread and the high-low cap both hold that session.",
        "return_hit": "Next-session excess return is at least the user's spread.",
        "volatility_hit": "Next-session high-low range is within that day's cap.",
        "tool_accuracy": "Each tool name and its arguments match the contract.",
        "retrieval_precision": "Share of held ids that a successful lookup returned.",
    },
}


def score_allocation(
    weights: dict[str, float],
    stock_returns: dict[str, float],
    stock_ranges: dict[str, float],
    index_return: float,
    index_range: float,
    excess_target: float,
    extra_volatility: float,
) -> dict:
    """Score one book on the next session. Cash has zero return and zero range."""

    portfolio_return = sum(weight * stock_returns[symbol] for symbol, weight in weights.items())
    portfolio_range = sum(weight * stock_ranges[symbol] for symbol, weight in weights.items())
    excess = portfolio_return - index_return
    cap = max(0.0, index_range + extra_volatility)
    return_hit = excess >= excess_target
    volatility_hit = portfolio_range <= cap + 1e-12
    return {
        "portfolio_return": portfolio_return,
        "excess_return": excess,
        "return_hit": return_hit,
        "portfolio_range": portfolio_range,
        "volatility_cap": cap,
        "volatility_hit": volatility_hit,
        "both_hit": return_hit and volatility_hit,
    }


def cash_weights() -> dict[str, float]:
    return {}


def screen_weights(
    rows: list[dict],
    trailing_index_range: float,
    extra_volatility: float,
    max_names: int = 5,
) -> dict[str, float]:
    """Equal-weight the highest trailing-return names whose own range fits the cap."""

    cap = max(0.0, trailing_index_range + extra_volatility)
    eligible = [row for row in rows if row["daily_volatility"] <= cap + 1e-12]
    eligible.sort(key=lambda row: (-row["daily_return"], row["symbol"]))
    chosen = eligible[:max_names]
    if not chosen:
        return {}
    weight = 1.0 / len(chosen)
    return {row["symbol"]: weight for row in chosen}


def chase_weights(rows: list[dict], max_names: int = 5) -> dict[str, float]:
    """Equal-weight the highest trailing-return names, ignoring the range cap."""

    ordered = sorted(rows, key=lambda row: (-row["daily_return"], row["symbol"]))
    chosen = ordered[:max_names]
    if not chosen:
        return {}
    weight = 1.0 / len(chosen)
    return {row["symbol"]: weight for row in chosen}


def summarize(days: list[dict]) -> dict:
    """Aggregate one system across user-days."""

    count = len(days)
    if count == 0:
        return {"user_days": 0, "return_hits": 0, "volatility_hits": 0, "task_success": 0}
    return {
        "user_days": count,
        "return_hits": sum(int(day["return_hit"]) for day in days),
        "volatility_hits": sum(int(day["volatility_hit"]) for day in days),
        "task_success": sum(int(day["both_hit"]) for day in days),
    }
