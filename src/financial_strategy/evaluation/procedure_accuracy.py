"""Whether each research role called its tools legally and opened only its own files.

company_evidence may read the assigned company and the shared macro archive.
sentiment_analysis may cite only evidence attached to the card it was given.
The verifier may cite only a span that the same question's researcher already read.
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

_MASKED_ALIAS = re.compile(r"company_[A-Za-z0-9]+")
_EXPLICIT_STOPS = frozenset({"accepted", "archive_insufficient", "no_card"})

TOOL_ARGUMENTS = {
    "search": {"query", "symbol", "scope", "top_n"},
    "read": {"evidence_id", "start", "end"},
    "features": {"symbol"},
    "timeline": {"symbol"},
    "cards": {"symbol"},
}
DEFAULT_TOOLS = frozenset(TOOL_ARGUMENTS)
RESEARCH_TOOLS = ("search", "read", "features", "timeline", "cards")


def score_procedure(run_dir: Path) -> dict[str, Any]:
    """Score one saved research run. Missing artifacts count as no calls."""

    questions = _questions(run_dir)
    results = _read_jsonl(run_dir / "research_results.jsonl")
    cards = _cards(run_dir)
    sentiments = _read_json(run_dir / "sentiment_assessments.json", [])
    catalog = _catalog(results)
    company = _score_company(questions, results)
    sentiment = _score_sentiment(sentiments, cards)
    verifier = _score_verifier(cards, results, questions, catalog)
    planner = _score_planner(questions)
    synthesis = _score_synthesis(run_dir)
    allocation = _score_allocation(run_dir)
    sentiment_effect = _score_sentiment_effect(run_dir)
    roles = {
        "macro_evidence": planner,
        "company_evidence": company,
        "verifier": verifier,
        "synthesis": synthesis,
        "sentiment_analysis": sentiment,
    }
    file_hits = sum(role["correct_file_reads"] for role in roles.values())
    file_count = sum(role["file_reads"] for role in roles.values())
    extra = _trajectory_benchmarks(questions, results)
    return {
        "tool_calls": company["tool_calls"],
        "correct_tool_calls": company["correct_tool_calls"],
        "tool_accuracy": _rate(company["correct_tool_calls"], company["tool_calls"]),
        "file_reads": file_count,
        "correct_file_reads": file_hits,
        "file_accuracy": _rate(file_hits, file_count),
        "roles": roles,
        "benchmarks": [
            {
                "name": "tool_schema",
                "source": "BFCL",
                "accuracy": _rate(company["correct_tool_calls"], company["tool_calls"]),
                "count": company["tool_calls"],
            },
            {
                "name": "file_assignment",
                "source": "role file boundary",
                "accuracy": _rate(file_hits, file_count),
                "count": file_count,
            },
            _benchmark(
                "company_file_reads",
                "assigned company or shared macro archive",
                company["file_accuracy"],
                company["file_reads"],
            ),
            _benchmark(
                "verifier_file_reads",
                "span already read for that question",
                verifier["file_accuracy"],
                verifier["file_reads"],
            ),
            _benchmark(
                "sentiment_file_reads",
                "evidence attached to the supplied card",
                sentiment["file_accuracy"],
                sentiment["file_reads"],
            ),
            _benchmark(
                "planner_question_contract",
                "question schema",
                planner["question_accuracy"],
                planner["questions"],
            ),
            _benchmark(
                "allocation_contract",
                "selected question is a listed candidate",
                allocation["accuracy"],
                allocation["decisions"],
            ),
            *[
                _benchmark(
                    f"{name}_contract",
                    "BFCL",
                    company["tools"][name]["accuracy"],
                    company["tools"][name]["calls"],
                )
                for name in RESEARCH_TOOLS
            ],
            _retrieved_benchmark(
                "search_file_hits",
                "search hit belongs to the assigned company or the macro archive",
                questions,
                results,
                "search",
                "hits",
            ),
            _retrieved_benchmark(
                "timeline_file_hits",
                "timeline event belongs to the assigned company or the macro archive",
                questions,
                results,
                "timeline",
                "events",
            ),
            _benchmark(
                "sentiment_score",
                "range impact in [-1, 1] and uncertainty in [0, 1]",
                sentiment["score_accuracy"],
                sentiment["assessments"],
            ),
            _benchmark(
                "sentiment_application",
                "range revision formula",
                sentiment_effect["accuracy"],
                sentiment_effect["updates"],
            ),
            _benchmark(
                "forecast_citation",
                "accepted card for the same company",
                synthesis["citation_accuracy"],
                synthesis["proposals"],
            ),
            _benchmark(
                "forecast_bound",
                "relative range bound",
                synthesis["bound_accuracy"],
                synthesis["accepted_updates"],
            ),
            extra["read_after_retrieval"],
            extra["mask_compliance"],
            extra["explicit_stop"],
            *_baseline_and_rank(run_dir),
            _research_memory(run_dir, "research_memory_read", "memory_initial.json"),
            _research_memory(run_dir, "research_memory_write", "research_cards.json"),
        ],
    }


def _trajectory_benchmarks(questions: dict[str, dict], results: list[dict]) -> dict[str, dict]:
    grounded = successful_reads = 0
    masked = symbol_arguments = 0
    explicit_stops = 0
    for result in results:
        question = questions.get(str(result.get("question_id", "")), {})
        seen = set(question.get("evidence_ids") or [])
        explicit_stops += int(result.get("stop_reason") in _EXPLICIT_STOPS)
        for trace in result.get("tool_traces") or []:
            if not isinstance(trace, dict):
                continue
            arguments = trace.get("arguments") or {}
            symbol = arguments.get("symbol") if isinstance(arguments, dict) else None
            if isinstance(symbol, str):
                symbol_arguments += 1
                masked += int(bool(_MASKED_ALIAS.fullmatch(symbol)))
            name = trace.get("tool")
            body = trace.get("result") if isinstance(trace.get("result"), dict) else {}
            if name == "search":
                for hit in body.get("hits") or []:
                    if isinstance(hit, dict) and hit.get("evidence_id"):
                        seen.add(hit["evidence_id"])
            if name == "read" and body.get("evidence_id") and not body.get("error_code"):
                successful_reads += 1
                grounded += int(body["evidence_id"] in seen)
    return {
        "read_after_retrieval": {
            "name": "read_after_retrieval",
            "source": "RAG",
            "accuracy": _rate(grounded, successful_reads),
            "count": successful_reads,
        },
        "mask_compliance": {
            "name": "mask_compliance",
            "source": "observation masking",
            "accuracy": _rate(masked, symbol_arguments),
            "count": symbol_arguments,
        },
        "explicit_stop": {
            "name": "explicit_stop",
            "source": "evaluation stopping rule",
            "accuracy": _rate(explicit_stops, len(results)),
            "count": len(results),
        },
    }


def tool_call_allowed(name: str, arguments: object, assigned: set[str], allowed: set[str]) -> bool:
    """A call is legal when its name and arguments stay inside that question's contract."""

    if name not in allowed or name not in TOOL_ARGUMENTS or not isinstance(arguments, dict):
        return False
    if set(arguments) - TOOL_ARGUMENTS[name]:
        return False
    if name == "search":
        return _search_allowed(arguments, assigned)
    if name == "read":
        return _read_arguments_allowed(arguments)
    symbol = arguments.get("symbol")
    if symbol is None:
        return name == "cards"
    return symbol in assigned


def _search_allowed(arguments: dict, assigned: set[str]) -> bool:
    scope = arguments.get("scope", "company")
    symbol = arguments.get("symbol")
    query = arguments.get("query", "")
    top_n = arguments.get("top_n", 8)
    if scope not in {"company", "macro"} or not isinstance(query, str) or len(query) > 1000:
        return False
    if isinstance(top_n, bool) or not isinstance(top_n, int) or not 1 <= top_n <= 20:
        return False
    if symbol is not None and symbol not in assigned:
        return False
    if scope == "company":
        return symbol in assigned
    return True


def _read_arguments_allowed(arguments: dict) -> bool:
    evidence_id = arguments.get("evidence_id")
    start = arguments.get("start", 0)
    end = arguments.get("end")
    if not isinstance(evidence_id, str) or not evidence_id:
        return False
    if isinstance(start, bool) or not isinstance(start, int) or start < 0:
        return False
    if end is None:
        return True
    if isinstance(end, bool) or not isinstance(end, int) or end <= start or end - start > 4000:
        return False
    return True


def _score_company(questions: dict[str, dict], results: list[dict]) -> dict[str, Any]:
    tool_calls = correct_tools = file_reads = correct_files = wrong_company = macro_reads = 0
    questions_with_a_read = 0
    by_tool = {name: {"calls": 0, "correct": 0} for name in RESEARCH_TOOLS}
    for result in results:
        question_id = str(result.get("question_id", ""))
        question = questions.get(question_id, {})
        assigned = set(question.get("symbols") or [])
        allowed = set(question.get("allowed_tools") or DEFAULT_TOOLS)
        traces = result.get("tool_traces") or []
        local_reads = 0
        for trace in traces:
            if not isinstance(trace, dict):
                continue
            name = str(trace.get("tool", ""))
            arguments = trace.get("arguments") or {}
            tool_calls += 1
            legal = tool_call_allowed(name, arguments, assigned, allowed)
            correct_tools += int(legal)
            if name in by_tool:
                by_tool[name]["calls"] += 1
                by_tool[name]["correct"] += int(legal)
            if name != "read":
                continue
            file_reads += 1
            local_reads += 1
            status = _file_status(trace.get("result"), assigned)
            if status == "macro":
                macro_reads += 1
                correct_files += 1
            elif status == "correct":
                correct_files += 1
            elif status == "wrong_company":
                wrong_company += 1
        questions_with_a_read += int(local_reads > 0)
    return {
        "questions": len(results),
        "questions_with_a_read": questions_with_a_read,
        "tool_calls": tool_calls,
        "correct_tool_calls": correct_tools,
        "tool_accuracy": _rate(correct_tools, tool_calls),
        "file_reads": file_reads,
        "correct_file_reads": correct_files,
        "wrong_company_reads": wrong_company,
        "macro_reads": macro_reads,
        "file_accuracy": _rate(correct_files, file_reads),
        "tools": {
            name: {**counts, "accuracy": _rate(counts["correct"], counts["calls"])}
            for name, counts in by_tool.items()
        },
    }


def _score_planner(questions: dict[str, dict]) -> dict[str, Any]:
    """Score published non-discovery questions. The planner does not open source files."""

    checked = correct = 0
    for question in questions.values():
        if not isinstance(question, dict) or question.get("discovery"):
            continue
        checked += 1
        correct += int(_question_contract(question))
    return {
        "questions": checked,
        "correct_questions": correct,
        "question_accuracy": _rate(correct, checked),
        "file_reads": 0,
        "correct_file_reads": 0,
        "file_accuracy": None,
    }


def _question_contract(question: dict) -> bool:
    symbols = question.get("symbols") or []
    if not _unique_strings(symbols):
        return False
    for name in ("evidence_ids", "event_ids", "allowed_tools"):
        if not _unique_strings(question.get(name) or [], allow_empty=True):
            return False
    allowed = {"search", "read", "features", "timeline", "cards"}
    if any(tool not in allowed for tool in question.get("allowed_tools") or []):
        return False
    outcomes = question.get("outcomes") or []
    if not isinstance(outcomes, list) or len(outcomes) not in {2, 3}:
        return False
    labels = []
    probabilities = []
    for item in outcomes:
        label = item.get("label") if isinstance(item, dict) else None
        if not isinstance(label, str) or not label:
            return False
        probability = item.get("probability")
        if isinstance(probability, bool) or not isinstance(probability, (int, float)):
            return False
        shifts = item.get("log_shifts") or {}
        if not isinstance(shifts, dict) or set(shifts) - set(symbols):
            return False
        labels.append(label)
        probabilities.append(float(probability))
    return len(set(labels)) == len(labels) and abs(sum(probabilities) - 1.0) <= 1e-6


def _unique_strings(values: object, *, allow_empty: bool = False) -> bool:
    if not isinstance(values, list) or (not values and not allow_empty):
        return False
    return (
        len(values) == len(set(values))
        and all(isinstance(value, str) and value for value in values)
    )


def _score_synthesis(run_dir: Path) -> dict[str, Any]:
    """Score forecast updates that cite an accepted card and stay inside the range bound."""

    adjustments = [
        row for row in _read_jsonl(run_dir / "forecast_adjustments.jsonl") if isinstance(row, dict)
    ]
    issues = _read_json(run_dir / "forecast_issues.json", [])
    rejected = len(issues) if isinstance(issues, list) else 0
    proposals = len(adjustments) + rejected
    inside_bound = sum(not row.get("was_clamped") for row in adjustments)
    return {
        "proposals": proposals,
        "accepted_updates": len(adjustments),
        "rejected_updates": rejected,
        "citation_accuracy": _rate(len(adjustments), proposals),
        "bound_accuracy": _rate(inside_bound, len(adjustments)),
        "file_reads": 0,
        "correct_file_reads": 0,
        "file_accuracy": None,
    }


def _benchmark(name: str, source: str, accuracy: float | None, count: int) -> dict:
    return {"name": name, "source": source, "accuracy": accuracy, "count": count}


def _score_sentiment(assessments: list[dict], cards: dict[str, dict]) -> dict[str, Any]:
    file_reads = correct_files = 0
    for assessment in assessments:
        if not isinstance(assessment, dict):
            continue
        card = cards.get(str(assessment.get("card_id", "")))
        allowed = set()
        if isinstance(card, dict):
            allowed = {
                span.get("evidence_id")
                for span in card.get("source_spans") or []
                if isinstance(span, dict)
            }
        for evidence_id in assessment.get("evidence_ids") or []:
            file_reads += 1
            correct_files += int(evidence_id in allowed)
    scored = sum(int(_sentiment_score_ok(item)) for item in assessments if isinstance(item, dict))
    count = sum(isinstance(item, dict) for item in assessments)
    return {
        "assessments": count,
        "scored_assessments": scored,
        "score_accuracy": _rate(scored, count),
        "file_reads": file_reads,
        "correct_file_reads": correct_files,
        "file_accuracy": _rate(correct_files, file_reads),
    }


def _sentiment_score_ok(assessment: dict) -> bool:
    return _in_range(assessment.get("range_impact"), -1.0, 1.0) and _in_range(
        assessment.get("uncertainty"), 0.0, 1.0
    )


def _score_sentiment_effect(run_dir: Path) -> dict[str, Any]:
    """Whether a stored sentiment score moved the range by the published formula."""

    rows = [
        row
        for row in _read_jsonl(run_dir / "forecast_adjustments.jsonl")
        if isinstance(row, dict) and "sentiment_impact" in row
    ]
    applied = sum(int(_sentiment_effect_ok(row)) for row in rows)
    return {"updates": len(rows), "applied": applied, "accuracy": _rate(applied, len(rows))}


def _sentiment_effect_ok(row: dict) -> bool:
    impact = row.get("sentiment_impact")
    before = row.get("range_before_sentiment")
    final = row.get("bounded_range")
    baseline = row.get("baseline_range")
    limit = row.get("max_relative_change")
    if not _in_range(impact, -1.0, 1.0) or not _nonnegative(before):
        return False
    if not _nonnegative(final) or not _nonnegative(baseline) or not _in_range(limit, 0.0, 1.0):
        return False
    lower = baseline * (1 - limit)
    upper = baseline * (1 + limit)
    expected = min(upper, max(lower, before * (1 + limit * impact)))
    return abs(final - expected) <= 1e-8


def _score_allocation(run_dir: Path) -> dict[str, Any]:
    rows = [
        row
        for row in _read_jsonl(run_dir / "allocation_decisions.jsonl")
        if isinstance(row, dict)
    ]
    correct = sum(int(_allocation_ok(row)) for row in rows)
    return {
        "decisions": len(rows),
        "correct_decisions": correct,
        "accuracy": _rate(correct, len(rows)),
    }


def _allocation_ok(row: dict) -> bool:
    if not _in_range(row.get("propensity"), 0.0, 1.0):
        return False
    if not _in_range(row.get("exploration_probability"), 0.0, 1.0):
        return False
    candidates = row.get("candidate_ids")
    if not isinstance(candidates, list) or len(candidates) != len(set(candidates)):
        return False
    question_id = row.get("question_id")
    if question_id is None:
        return bool(row.get("stop_reason"))
    return question_id in candidates


def _in_range(value: object, low: float, high: float) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value) and low <= float(value) <= high


def _nonnegative(value: object) -> bool:
    return _in_range(value, 0.0, math.inf)


def _score_verifier(
    cards: dict[str, dict],
    results: list[dict],
    questions: dict[str, dict],
    catalog: dict[str, dict],
) -> dict[str, Any]:
    reads_by_question: dict[str, set[str]] = {}
    for result in results:
        question_id = str(result.get("question_id", ""))
        found = reads_by_question.setdefault(question_id, set())
        for trace in result.get("tool_traces") or []:
            if not isinstance(trace, dict) or trace.get("tool") != "read":
                continue
            body = trace.get("result")
            if isinstance(body, dict) and body.get("evidence_id") and not body.get("error_code"):
                found.add(body["evidence_id"])
    file_reads = correct_files = 0
    for card in cards.values():
        question_id = str(card.get("question_id", ""))
        assigned = set(card.get("symbols") or questions.get(question_id, {}).get("symbols") or [])
        read_ids = reads_by_question.get(question_id, set())
        for span in card.get("source_spans") or []:
            if not isinstance(span, dict):
                continue
            evidence_id = span.get("evidence_id")
            file_reads += 1
            info = catalog.get(evidence_id)
            own_company = bool(info) and (
                info.get("scope") == "macro"
                or (info.get("scope") == "company" and info.get("symbol") in assigned)
            )
            correct_files += int(evidence_id in read_ids and own_company)
    return {
        "citations": file_reads,
        "file_reads": file_reads,
        "correct_file_reads": correct_files,
        "file_accuracy": _rate(correct_files, file_reads),
    }


def _retrieved_benchmark(
    name: str,
    source: str,
    questions: dict[str, dict],
    results: list[dict],
    tool: str,
    key: str,
) -> dict:
    """Score each file a lookup returned, not only the legality of its arguments."""

    total = correct = 0
    for result in results:
        assigned = set(questions.get(str(result.get("question_id", "")), {}).get("symbols") or [])
        for trace in result.get("tool_traces") or []:
            if not isinstance(trace, dict) or trace.get("tool") != tool:
                continue
            body = trace.get("result") if isinstance(trace.get("result"), dict) else {}
            rows = body.get(key) or []
            if not isinstance(rows, list):
                continue
            for row in rows:
                if not isinstance(row, dict):
                    continue
                total += 1
                correct += int(_file_status(row, assigned) in {"correct", "macro"})
    return _benchmark(name, source, _rate(correct, total), total)


def _baseline_and_rank(run_dir: Path) -> list[dict]:
    """The code baseline and the published widest-first ranking."""

    predictions = _read_json(run_dir / "range_predictions.json", [])
    baselines = _read_json(run_dir / "baseline_values.json", {})
    rows = []
    if isinstance(predictions, list):
        rows = [row for row in predictions if isinstance(row, dict)]
    stored = baselines if isinstance(baselines, dict) else {}
    matched = sum(
        int(_same(row.get("baseline_range"), stored.get(row.get("symbol"))))
        for row in rows
        if isinstance(row.get("symbol"), str)
    )
    ranked = [
        row
        for row in rows
        if isinstance(row.get("symbol"), str) and _nonnegative(row.get("predicted_range"))
    ]
    expected = sorted(ranked, key=lambda row: (-float(row["predicted_range"]), row["symbol"]))
    unique = len({row["symbol"] for row in ranked}) == len(ranked)
    placed = sum(
        int(unique and got["symbol"] == want["symbol"])
        for got, want in zip(ranked, expected, strict=True)
    )
    return [
        _benchmark(
            "baseline_range",
            "published baseline equals the stored 20-session baseline",
            _rate(matched, len(rows)),
            len(rows),
        ),
        _benchmark(
            "rank_order",
            "rank 1 is the widest predicted range",
            _rate(placed, len(ranked)),
            len(ranked),
        ),
    ]


def _research_memory(run_dir: Path, name: str, filename: str) -> dict:
    """A stored card is correct when a later read at this cutoff would still return it."""

    source = "accepted card visible at the decision cutoff"
    cutoff = _cutoff(run_dir)
    rows = _read_json(run_dir / filename, None)
    if cutoff is None or not isinstance(rows, list):
        return _benchmark(name, source, None, 0)
    cards = [row for row in rows if isinstance(row, dict)]
    if not cards:
        return _benchmark(name, source, 1.0, 1)
    correct = sum(int(_card_visible(card, cutoff)) for card in cards)
    return _benchmark(name, source, _rate(correct, len(cards)), len(cards))


def _cutoff(run_dir: Path) -> datetime | None:
    task = _read_json(run_dir / "task.json", {})
    raw = task.get("decision_cutoff") if isinstance(task, dict) else None
    if not isinstance(raw, str):
        return None
    parsed = datetime.fromisoformat(raw)
    if parsed.tzinfo is None:
        return None
    return parsed


def _card_visible(card: dict, cutoff: datetime) -> bool:
    if card.get("status") != "accepted":
        return False
    available = _aware(card.get("available_at"))
    if available is None or available > cutoff:
        return False
    expires = _aware(card.get("expires_at"))
    return expires is None or expires > cutoff


def _aware(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        return None
    return parsed


def _same(left: object, right: object) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return False
    if not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
        return False
    return math.isfinite(left) and math.isfinite(right) and abs(float(left) - float(right)) <= 1e-12


def _file_status(result: object, assigned: set[str]) -> str:
    if not isinstance(result, dict) or result.get("error_code"):
        return "incorrect"
    if result.get("scope") == "macro":
        return "macro"
    if result.get("scope") == "company" and result.get("symbol") in assigned:
        return "correct"
    if result.get("scope") == "company":
        return "wrong_company"
    return "incorrect"


def _catalog(results: list[dict]) -> dict[str, dict]:
    catalog: dict[str, dict] = {}
    for result in results:
        for trace in result.get("tool_traces") or []:
            if not isinstance(trace, dict):
                continue
            body = trace.get("result")
            if not isinstance(body, dict):
                continue
            rows = [body]
            rows.extend(hit for hit in body.get("hits") or [] if isinstance(hit, dict))
            for row in rows:
                evidence_id = row.get("evidence_id")
                if evidence_id and row.get("scope"):
                    catalog[evidence_id] = {"scope": row["scope"], "symbol": row.get("symbol")}
    return catalog


def _questions(run_dir: Path) -> dict[str, dict]:
    index: dict[str, dict] = {}
    for row in _read_jsonl(run_dir / "research_questions.jsonl"):
        question = row.get("question", row)
        if isinstance(question, dict) and question.get("question_id"):
            index[str(question["question_id"])] = question
    return index


def _cards(run_dir: Path) -> dict[str, dict]:
    cards: dict[str, dict] = {}
    for name in ("research_cards.json", "rejected_cards.json"):
        for card in _read_json(run_dir / name, []):
            if isinstance(card, dict) and card.get("card_id"):
                cards[str(card["card_id"])] = card
    return cards


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _read_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    return json.loads(path.read_text())


def _rate(hits: int, count: int) -> float | None:
    return hits / count if count else None
