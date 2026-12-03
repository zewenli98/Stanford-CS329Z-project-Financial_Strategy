"""Tool-contract and retrieval checks for the portfolio allocator."""

from financial_strategy.portfolio.procedure import (
    company_aliases,
    judge_tool_call,
    mask_rows,
    procedure_table,
    retrieval_precision,
    score_account_process,
    score_allocation_process,
    submission_weights_ok,
)

UNIVERSE = {"AAPL", "MSFT"}


def test_index_lookup_accepts_only_the_s_and_p() -> None:
    assert judge_tool_call("get_index", {"benchmark": "spx"}, UNIVERSE)[0]
    assert not judge_tool_call("get_index", {"benchmark": "nasdaq"}, UNIVERSE)[0]
    assert not judge_tool_call("get_index", None, UNIVERSE)[0]


def test_symbol_lookup_rejects_unknown_and_oversized_requests() -> None:
    assert judge_tool_call("get_symbols", {"symbols": ["aapl"]}, UNIVERSE)[0]
    assert not judge_tool_call("get_symbols", {"symbols": ["AAPL", "ZZZ"]}, UNIVERSE)[0]
    assert not judge_tool_call("get_symbols", {"symbols": ["AAPL"] * 21}, UNIVERSE)[0]


def test_aliases_stay_put_when_a_day_is_missing_a_name() -> None:
    full = company_aliases(["MSFT", "AAPL", "ZZZ"])
    assert full == {"AAPL": "company_0001", "MSFT": "company_0002", "ZZZ": "company_0003"}
    visible = mask_rows([{"symbol": "MSFT", "daily_return": 0.01}], full)
    assert visible == [{"symbol": "company_0002", "daily_return": 0.01}]
    assert "MSFT" not in str(visible)


def test_masked_lookup_rejects_a_real_ticker() -> None:
    aliases = set(company_aliases(["AAPL", "MSFT"]).values())
    assert judge_tool_call("get_symbols", {"symbols": ["company_0001"]}, aliases)[0]
    assert not judge_tool_call("get_symbols", {"symbols": ["AAPL"]}, aliases)[0]
    assert judge_tool_call(
        "screen",
        {"sort": "daily_volatility", "descending": False, "limit": 5},
        aliases,
    )[0]


def test_procedure_table_prints_scored_rates_and_an_empty_section() -> None:
    text = procedure_table(
        [
            (
                "Portfolio procedure accuracy",
                [
                    {"name": "tool_schema", "source": "BFCL", "accuracy": 0.5, "count": 4},
                    {"name": "memory_write", "source": "memory", "accuracy": None, "count": 0},
                ],
            ),
            ("Research procedure accuracy", []),
        ]
    )
    assert "tool_schema" in text
    assert "50.0%" in text
    assert "n=4" in text
    assert "n/a" in text
    assert "Research procedure accuracy" in text
    assert "(none)" in text


def test_process_benchmarks_keep_schema_retrieval_stopping_and_memory_separate() -> None:
    ready = {
        "assigned_users": [1],
        "submitted": True,
        "submitted_users": [1],
        "retrieved": ["company_0001"],
        "held": {1: ["company_0001"]},
        "forbidden": {1: []},
        "calls": [
            {"name": "get_index", "correct": True, "symbols": []},
            {"name": "screen", "correct": True, "symbols": []},
            {"name": "submit_portfolios", "correct": True, "symbols": ["company_0001"]},
        ],
    }
    blocked = {
        **ready,
        "assigned_users": [2],
        "submitted_users": [2],
        "held": {2: ["company_0004"]},
        "forbidden": {2: ["company_0004"]},
        "retrieved": ["company_0004"],
        "calls": [
            {"name": "get_symbols", "correct": True, "symbols": ["AAPL"]},
            {"name": "submit_portfolios", "correct": True, "symbols": []},
        ],
    }
    report = score_allocation_process([ready, blocked])
    scores = {item["name"]: item["accuracy"] for item in report["benchmarks"]}
    assert scores["tool_schema"] == 1.0
    assert scores["required_tools"] == 0.5
    assert scores["retrieval_precision"] == 1.0
    assert scores["stop_by_submit"] == 1.0
    assert scores["mask_compliance"] == 0.5
    assert scores["user_coverage"] == 1.0
    assert scores["memory_adherence"] == 0.0
    assert scores["get_index"] == 1.0
    assert scores["screen"] == 1.0
    assert scores["get_symbols"] == 1.0
    assert scores["submit_portfolios"] == 1.0
    assert scores["submit_weights"] is None


def test_submission_weights_reject_an_oversized_book() -> None:
    legal = {
        "portfolios": [
            {
                "user": 1,
                "holdings": [{"symbol": "company_0001", "weight": 0.4}],
                "cash_weight": 0.6,
            }
        ]
    }
    oversized = {
        "portfolios": [
            {
                "user": 1,
                "holdings": [
                    {"symbol": f"company_{index:04d}", "weight": 0.2} for index in range(6)
                ],
                "cash_weight": 0.0,
            }
        ]
    }
    assert submission_weights_ok(legal)
    assert not submission_weights_ok(oversized)
    report = score_allocation_process(
        [
            {
                "assigned_users": [],
                "calls": [
                    {"name": "submit_portfolios", "correct": True, "weights_ok": True},
                    {"name": "submit_portfolios", "correct": True, "weights_ok": False},
                ],
            }
        ]
    )
    scores = {item["name"]: item["accuracy"] for item in report["benchmarks"]}
    assert scores["submit_weights"] == 0.5


def test_account_steps_score_memory_fill_and_grading() -> None:
    held = [{"alias": "company_0001", "weight": 0.2}]
    first = {
        "session": "2026-10-28",
        "starting_symbols": ["company_0001"],
        "portfolio_return": 0.01,
        "index_return": 0.002,
        "excess_return": 0.008,
        "daily_excess_target": 0.001,
        "return_hit": True,
        "portfolio_range": 0.01,
        "volatility_cap": 0.02,
        "volatility_hit": True,
        "holdings": held,
        "starting_nav": 100.0,
        "cash_weight": 0.8,
        "cash_dollars": 80.0,
        "account_before_trade": {
            "benchmark": "spx",
            "excess_return": 0.001,
            "extra_volatility": 0.0,
            "current_holdings": [{"symbol": "company_0001", "weight": 1.0}],
            "history": "Memory: no completed session yet.",
        },
    }
    second = {
        **first,
        "session": "2026-10-29",
        "account_before_trade": {
            "benchmark": "spx",
            "excess_return": 0.001,
            "extra_volatility": 0.0,
            "current_holdings": [{"symbol": "company_0002", "weight": 0.2}],
            "history": "forgotten",
        },
    }
    user = {
        "benchmark": "spx",
        "excess_return": 0.001,
        "extra_volatility": 0.0,
        "days": [first, second],
    }
    scores = {item["name"]: item for item in score_account_process([user])}

    assert scores["read_user"]["accuracy"] == 0.5
    assert scores["memory_read"]["accuracy"] == 0.5
    assert scores["memory_write"]["accuracy"] == 0.0
    assert scores["order_fill"]["accuracy"] == 1.0
    assert scores["grade_formula"]["accuracy"] == 1.0


def test_holdings_count_only_when_the_lookup_returned_them() -> None:
    assert retrieval_precision(["AAPL", "MSFT"], {"AAPL"}) == 0.5
    assert retrieval_precision([], {"AAPL"}) is None
