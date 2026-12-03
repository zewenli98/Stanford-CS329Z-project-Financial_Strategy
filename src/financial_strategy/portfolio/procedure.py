"""Whether an allocation call used the market tools and only the rows they returned."""

from __future__ import annotations

import math
import re

from financial_strategy.portfolio.memory import AllocationMemory, Episode

MAX_SYMBOLS = 20
_MASKED_ID = re.compile(r"company_[0-9]{4}")


def company_aliases(symbols: list[str]) -> dict[str, str]:
    """Opaque ids from the full sorted universe, stable when a day is missing names."""

    ordered = sorted(set(symbols))
    return {symbol: f"company_{index:04d}" for index, symbol in enumerate(ordered, start=1)}


def canonical_symbol(symbol: str) -> str:
    """Keep company ids lowercase. Exchange tickers stay uppercase."""

    text = symbol.strip()
    if text.lower().startswith("company_"):
        return text.lower()
    return text.upper()


def mask_rows(rows: list[dict], aliases: dict[str, str]) -> list[dict]:
    """Replace exchange tickers before a row can be shown to the model."""

    masked = []
    for row in rows:
        item = dict(row)
        item["symbol"] = aliases[row["symbol"]]
        masked.append(item)
    return masked


def judge_tool_call(name: str, arguments: object, universe: set[str]) -> tuple[bool, str]:
    """A call is correct when its name and arguments match the tool contract."""

    if not isinstance(arguments, dict):
        return False, "arguments must be an object"
    if name == "get_index":
        if arguments.get("benchmark") != "spx":
            return False, "benchmark must be spx"
        return True, ""
    if name == "get_symbols":
        symbols = arguments.get("symbols")
        if not isinstance(symbols, list) or not 1 <= len(symbols) <= MAX_SYMBOLS:
            return False, "symbols must contain 1 to 20 tickers"
        if any(not isinstance(symbol, str) or not symbol for symbol in symbols):
            return False, "symbols must be non-empty strings"
        normalized = [canonical_symbol(symbol) for symbol in symbols]
        if len(set(normalized)) != len(normalized):
            return False, "symbols must be unique"
        unknown = [symbol for symbol in normalized if symbol not in universe]
        if unknown:
            return False, "every symbol must be in the universe"
        return True, ""
    if name == "submit_portfolios":
        if not isinstance(arguments.get("portfolios"), list):
            return False, "portfolios must be a list"
        return True, ""
    if name == "screen":
        if arguments.get("sort") not in {"daily_return", "daily_volatility", "range_rank"}:
            return False, "unknown sort field"
        offset = arguments.get("offset", 0)
        if type(offset) is not int or offset < 0:
            return False, "offset must be a nonnegative integer"
        if not isinstance(arguments.get("descending"), bool):
            return False, "descending must be a boolean"
        limit = arguments.get("limit")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_SYMBOLS:
            return False, "limit must be an integer from 1 to 20"
        return True, ""
    return False, "unknown tool"


def retrieval_precision(held: list[str], retrieved: set[str]) -> float | None:
    """Share of held symbols that a successful lookup actually returned."""

    if not held:
        return None
    return sum(symbol in retrieved for symbol in held) / len(held)


def submission_weights_ok(arguments: object) -> bool:
    """A submission uses at most five positive weights that fit beside its cash weight."""

    if not isinstance(arguments, dict) or not isinstance(arguments.get("portfolios"), list):
        return False
    portfolios = arguments["portfolios"]
    if not portfolios:
        return False
    for portfolio in portfolios:
        if not isinstance(portfolio, dict) or not isinstance(portfolio.get("holdings"), list):
            return False
        holdings = portfolio["holdings"]
        cash = portfolio.get("cash_weight")
        if len(holdings) > 5 or not _unit_interval(cash):
            return False
        seen: set[str] = set()
        total = 0.0
        for item in holdings:
            if not isinstance(item, dict) or not isinstance(item.get("symbol"), str):
                return False
            if item["symbol"] in seen or not _positive_weight(item.get("weight")):
                return False
            seen.add(item["symbol"])
            total += float(item["weight"])
        if total > 1 + 1e-9 or total + float(cash) > 1 + 1e-6:
            return False
    return True


def score_allocation_process(batches: list[dict]) -> dict:
    """Process benchmarks for one allocation run.

    Tool schema is the BFCL check. Required tools is the relevance check.
    Retrieval precision is the RAG check. Stopping, masking, user coverage,
    and memory adherence are separate scorers.
    """

    calls = [call for batch in batches for call in batch.get("calls", [])]
    correct_calls = sum(bool(call.get("correct")) for call in calls)
    held_flags = []
    for batch in batches:
        retrieved = set(batch.get("retrieved") or [])
        for aliases in (batch.get("held") or {}).values():
            held_flags.extend(alias in retrieved for alias in aliases)
    symbol_arguments = [
        symbol for call in calls for symbol in call.get("symbols") or [] if isinstance(symbol, str)
    ]
    masked = sum(bool(_MASKED_ID.fullmatch(symbol)) for symbol in symbol_arguments)
    covered_users = 0
    assigned_users = 0
    memory_checks = 0
    memory_hits = 0
    for batch in batches:
        assigned = {int(user) for user in batch.get("assigned_users") or []}
        submitted = {int(user) for user in batch.get("submitted_users") or []}
        assigned_users += len(assigned)
        covered_users += len(assigned & submitted)
        forbidden = batch.get("forbidden") or {}
        held = batch.get("held") or {}
        for user in assigned:
            blocked = set(forbidden.get(user) or forbidden.get(str(user)) or [])
            if not blocked:
                continue
            memory_checks += 1
            used = set(held.get(user) or held.get(str(user)) or [])
            memory_hits += int(not used & blocked)
    benchmarks = [
        _benchmark("tool_schema", "BFCL", _rate(correct_calls, len(calls)), len(calls)),
        _benchmark(
            "required_tools", "BFCL relevance", _rate_flag(batches, _required_tools), len(batches)
        ),
        _benchmark("retrieval_precision", "RAG", _rate_mean(held_flags), len(held_flags)),
        _benchmark(
            "stop_by_submit",
            "evaluation stopping rule",
            _rate_flag(batches, lambda batch: bool(batch.get("submitted"))),
            len(batches),
        ),
        _benchmark(
            "mask_compliance",
            "observation masking",
            _rate(masked, len(symbol_arguments)),
            len(symbol_arguments),
        ),
        _benchmark(
            "user_coverage",
            "request completeness",
            _rate(covered_users, assigned_users),
            assigned_users,
        ),
        _benchmark("memory_adherence", "memory", _rate(memory_hits, memory_checks), memory_checks),
    ]
    for name in ("get_index", "screen", "get_symbols", "submit_portfolios"):
        matched = [call for call in calls if call.get("name") == name]
        correct = sum(bool(call.get("correct")) for call in matched)
        benchmarks.append(_benchmark(name, "BFCL", _rate(correct, len(matched)), len(matched)))
    weighted = [
        call for call in calls if call.get("name") == "submit_portfolios" and "weights_ok" in call
    ]
    benchmarks.append(
        _benchmark(
            "submit_weights",
            "portfolio contract",
            _rate(sum(bool(call.get("weights_ok")) for call in weighted), len(weighted)),
            len(weighted),
        )
    )
    return {"benchmarks": benchmarks}


def score_account_process(results: list[dict]) -> list[dict]:
    """Accuracy for the account handoff, memory, fill, and grading steps."""

    read_hits = memory_reads = memory_writes = fill_hits = grade_hits = 0
    read_count = memory_read_count = memory_write_count = fill_count = grade_count = 0
    for user in results:
        memory = AllocationMemory()
        days = user.get("days") or []
        for index, day in enumerate(days):
            account = day.get("account_before_trade") or {}
            read_count += 1
            read_hits += int(_account_read(user, days, index, account))
            memory_read_count += 1
            memory_reads += int(account.get("history") == memory.prompt_block())
            fill_count += 1
            fill_hits += int(_fill_ok(day))
            grade_count += 1
            grade_hits += int(_grade_ok(day))
            memory.remember(_episode(day))
            if index + 1 < len(days):
                memory_write_count += 1
                nxt = days[index + 1].get("account_before_trade") or {}
                memory_writes += int(nxt.get("history") == memory.prompt_block())
    return [
        _benchmark(
            "read_user",
            "account targets and prior holdings",
            _rate(read_hits, read_count),
            read_count,
        ),
        _benchmark(
            "memory_read",
            "today's prompt equals memory stored before this decision",
            _rate(memory_reads, memory_read_count),
            memory_read_count,
        ),
        _benchmark(
            "memory_write",
            "the next day's prompt contains this day's graded holdings and hits",
            _rate(memory_writes, memory_write_count),
            memory_write_count,
        ),
        _benchmark(
            "order_fill",
            "weights and cash sum to the account",
            _rate(fill_hits, fill_count),
            fill_count,
        ),
        _benchmark(
            "grade_formula",
            "hit flags match the return spread and the range cap",
            _rate(grade_hits, grade_count),
            grade_count,
        ),
    ]


def _account_read(user: dict, days: list[dict], index: int, account: dict) -> bool:
    if account.get("benchmark") != user.get("benchmark"):
        return False
    if not _close(account.get("excess_return"), user.get("excess_return")):
        return False
    if not _close(account.get("extra_volatility"), user.get("extra_volatility")):
        return False
    shown = _weight_map(account.get("current_holdings"), "symbol")
    if shown is None:
        return False
    if index == 0:
        symbols = days[0].get("starting_symbols") or []
        if not symbols:
            return False
        expected = {symbol: 1 / len(symbols) for symbol in symbols}
        return _weights_close(shown, expected)
    previous = _weight_map(days[index - 1].get("holdings"), "alias")
    return previous is not None and set(shown) == set(previous)


def _episode(day: dict) -> Episode:
    holdings = day.get("holdings") or []
    pairs = tuple(
        (item["alias"], float(item["weight"]))
        for item in holdings
        if isinstance(item, dict) and isinstance(item.get("alias"), str)
    )
    return Episode(
        session=str(day.get("session")),
        holdings=pairs,
        return_hit=bool(day.get("return_hit")),
        volatility_hit=bool(day.get("volatility_hit")),
    )


def _fill_ok(day: dict) -> bool:
    weights = _weight_map(day.get("holdings"), "alias")
    cash = day.get("cash_weight")
    dollars = day.get("cash_dollars")
    nav = day.get("execution_nav", day.get("starting_nav"))
    if weights is None or not _unit_interval(cash) or not _nonnegative_number(dollars):
        return False
    if not _nonnegative_number(nav) or float(nav) <= 0:
        return False
    invested = math.fsum(weights.values())
    return _close(invested + float(cash), 1.0) and _close(float(dollars), float(cash) * float(nav))


def _grade_ok(day: dict) -> bool:
    portfolio_return = day.get("portfolio_return")
    index_return = day.get("index_return")
    excess = day.get("excess_return")
    target = day.get("daily_excess_target")
    portfolio_range = day.get("portfolio_range")
    cap = day.get("volatility_cap")
    numbers = (portfolio_return, index_return, excess, target, portfolio_range, cap)
    if not all(_finite(value) for value in numbers):
        return False
    expected_excess = float(portfolio_return) - float(index_return)
    return_hit = expected_excess >= float(target)
    range_hit = float(portfolio_range) <= float(cap) + 1e-12
    return (
        _close(excess, expected_excess)
        and bool(day.get("return_hit")) is return_hit
        and bool(day.get("volatility_hit")) is range_hit
    )


def _weight_map(rows: object, key: str) -> dict[str, float] | None:
    if not isinstance(rows, list):
        return None
    weights: dict[str, float] = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get(key), str):
            return None
        weight = row.get("weight")
        if not _unit_interval(weight):
            return None
        alias = row[key]
        if alias in weights:
            return None
        weights[alias] = float(weight)
    return weights


def _weights_close(left: dict[str, float], right: dict[str, float]) -> bool:
    return set(left) == set(right) and all(_close(left[key], right[key]) for key in left)


def _close(left: object, right: object) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return False
    if not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
        return False
    return math.isfinite(left) and math.isfinite(right) and abs(float(left) - float(right)) <= 1e-8


def _finite(value: object) -> bool:
    return _nonnegative_number(value) or (
        isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    )


def _nonnegative_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value) and float(value) >= 0


def _required_tools(batch: dict) -> bool:
    saw_index = False
    saw_lookup = False
    for call in batch.get("calls") or []:
        if call.get("name") == "submit_portfolios" and call.get("correct"):
            return saw_index and saw_lookup
        if not call.get("correct"):
            continue
        if call.get("name") == "get_index":
            saw_index = True
        if call.get("name") in {"screen", "get_symbols"}:
            saw_lookup = True
    return False


def _benchmark(name: str, source: str, accuracy: float | None, count: int) -> dict:
    return {"name": name, "source": source, "accuracy": accuracy, "count": count}


def procedure_table(sections: list[tuple[str, list[dict]]]) -> str:
    """Terminal view of procedure accuracies already stored on the report.

    Each accuracy is correct checks divided by checks. None means nothing was scored.
    """

    lines: list[str] = []
    for title, benchmarks in sections:
        lines.append(title)
        if not benchmarks:
            lines.append("  (none)")
            continue
        for item in benchmarks:
            accuracy = item.get("accuracy")
            shown = "n/a" if accuracy is None else f"{float(accuracy):.1%}"
            lines.append(
                f"  {item['name']:<28} {shown:>8}  n={item.get('count', 0)}  {item.get('source', '')}"
            )
    return "\n".join(lines)


def _unit_interval(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value) and 0 <= float(value) <= 1


def _positive_weight(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value) and 0 < float(value) <= 1


def _rate(hits: int, count: int) -> float | None:
    return hits / count if count else None


def _rate_mean(flags: list[bool]) -> float | None:
    return sum(flags) / len(flags) if flags else None


def _rate_flag(batches: list[dict], check) -> float | None:
    if not batches:
        return None
    return sum(bool(check(batch)) for batch in batches) / len(batches)
