"""Compare the masked agent with workflows on the same three sessions.

No model call. The agent column is the saved masked run. Cash, screen, and
chase see the same trailing table and are scored on the same next session.
"""

from __future__ import annotations

import json

from run_llm_portfolio_days import (
    DAYS,
    INDEX_SYMBOLS,
    LOOKBACK,
    ROOT,
    UNIVERSE,
    _load_bars,
    _mean,
    _stock_rows,
    _usable_columns,
    session_ranges,
    user_grid,
)

from financial_strategy.portfolio.benchmark import (
    SPEC,
    cash_weights,
    chase_weights,
    score_allocation,
    screen_weights,
    summarize,
)
from financial_strategy.portfolio.market import load_symbols

AGENT = ROOT / "runs/llm_portfolio_users_50_masked.json"
OUTPUT = ROOT / "runs/portfolio_benchmark.json"


def main() -> None:
    users = user_grid()
    panels = _sessions(set(load_symbols(UNIVERSE)))
    agent = json.loads(AGENT.read_text())
    agent_days = {
        (item["user"], day["session"]): day for item in agent["results"] for day in item["days"]
    }
    systems: dict[str, list[dict]] = {
        "cash": [],
        "screen_workflow": [],
        "chase_return": [],
        "masked_agent": [],
    }
    for panel in panels:
        for user in users:
            saved = agent_days[(user["user"], panel["session"])]
            agent_weights = {item["symbol"]: item["weight"] for item in saved["holdings"]}
            books = {
                "cash": cash_weights(),
                "screen_workflow": screen_weights(
                    panel["rows"],
                    panel["trailing_index_range"],
                    user["extra_volatility"],
                ),
                "chase_return": chase_weights(panel["rows"]),
                "masked_agent": agent_weights,
            }
            for name, weights in books.items():
                scored = score_allocation(
                    weights,
                    panel["stock_returns"],
                    panel["stock_ranges"],
                    panel["index_return"],
                    panel["index_range"],
                    user["excess_return"],
                    user["extra_volatility"],
                )
                systems[name].append(scored)
            agent_scored = systems["masked_agent"][-1]
            if (
                agent_scored["return_hit"] != saved["return_hit"]
                or agent_scored["volatility_hit"] != saved["volatility_hit"]
            ):
                raise SystemExit(
                    f"agent rescore mismatch on {panel['session']} user {user['user']}"
                )
    report = {
        "spec": SPEC,
        "sessions": [panel["session"] for panel in panels],
        "users": len(users),
        "systems": {name: summarize(days) for name, days in systems.items()},
        "procedure": agent["procedure"],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    for name, summary in report["systems"].items():
        count = summary["user_days"]
        print(
            f"{name} return {summary['return_hits']}/{count} "
            f"vol {summary['volatility_hits']}/{count} "
            f"both {summary['task_success']}/{count}"
        )


def _sessions(allowed: set[str]) -> list[dict]:
    bars = _load_bars(allowed)
    index_names = list(INDEX_SYMBOLS.values())
    symbols = [
        column for column in bars["close"].columns if column not in {"session", *index_names}
    ]
    sessions = bars["close"].get_column("session").to_list()
    closes = bars["close"].select([*symbols, *index_names]).to_numpy().astype(float)
    highs = bars["high"].select([*symbols, *index_names]).to_numpy().astype(float)
    lows = bars["low"].select([*symbols, *index_names]).to_numpy().astype(float)
    returns = closes[1:] / closes[:-1] - 1.0
    ranges = session_ranges(highs, lows)
    return_sessions = sessions[1:]
    panels = []
    for offset in range(DAYS):
        end = returns.shape[0] - DAYS + offset
        window = returns[end - LOOKBACK : end]
        range_window = ranges[end - LOOKBACK : end]
        outcome = returns[end]
        outcome_range = ranges[end]
        usable = _usable_columns(window, range_window, outcome, outcome_range, symbols)
        ticker = INDEX_SYMBOLS["spx"]
        index_column = len(symbols) + index_names.index(ticker)
        panels.append(
            {
                "session": str(return_sessions[end]),
                "rows": _stock_rows(window, range_window, symbols, usable),
                "stock_returns": {symbols[index]: float(outcome[index]) for index in usable},
                "stock_ranges": {symbols[index]: float(outcome_range[index]) for index in usable},
                "index_return": float(outcome[index_column]),
                "index_range": float(outcome_range[index_column]),
                "trailing_index_return": _mean(window[:, index_column]),
                "trailing_index_range": _mean(range_window[:, index_column]),
            }
        )
    return panels


if __name__ == "__main__":
    main()
