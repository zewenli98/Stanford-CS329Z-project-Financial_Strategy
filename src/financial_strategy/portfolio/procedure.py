"""Whether an allocation call used the market tools and only the rows they returned."""

from __future__ import annotations

import math
import re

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
