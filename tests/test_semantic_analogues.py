from dataclasses import replace

import numpy as np
import pytest

from financial_strategy.portfolio.analogues import EventQuery, HistoricalCase
from financial_strategy.portfolio.core import Document, Limits
from financial_strategy.portfolio.semantic_analogues import (
    SemanticResearchAgent,
    allowed_actions,
    parse_command,
    semantic_matches,
    validate_profile,
)


def test_only_identical_duplicate_commands_are_collapsed():
    content = '{"action":"inspect_current","arguments":{},"reason":"check"}'
    command, duplicates = parse_command(content + "\n\n" + content)
    assert command["action"] == "inspect_current"
    assert duplicates == 1
    with pytest.raises(ValueError, match="one distinct"):
        parse_command(content + '\n{"action":"finish"}')


def test_unresolved_finish_is_not_offered_until_watch_is_registered():
    state = {
        "inspected": True,
        "matches": [],
        "evidence": {"supported": False},
        "decision": {"status": "optimal"},
        "watch": None,
    }
    assert "finish" not in allowed_actions(state)
    assert "register_watch" in allowed_actions(state)
    state["watch"] = {"kind": "filing"}
    assert "finish" in allowed_actions(state)


def query(key="current", day=200):
    return EventQuery(
        key, "A", day, "2025-01-01T14:00:00+00:00", "earnings", ("earnings",), (0.0,) * 5
    )


def doc(when="2024-01-01T14:00:00+00:00"):
    return Document("d", "A", when, "Revenue increased 10 percent year over year.", "url", "e")


def test_uncited_values_and_spoofed_or_future_quotes_are_not_numeric_inputs():
    raw = {
        "guidance_direction": "up",
        "facts": [
            {
                "field": "guidance_direction",
                "value": "up",
                "document_id": "d",
                "quote": "We raised our annual guidance.",
            }
        ],
    }
    assert validate_profile(raw, {"d": doc()}, query().asof)["guidance_direction"] == "unknown"
    raw["facts"][0]["quote"] = doc().text
    future = doc("2026-01-01T14:00:00+00:00")
    assert validate_profile(raw, {"d": future}, query().asof)["guidance_direction"] == "unknown"
    raw["facts"] = []
    assert validate_profile(raw, {"d": doc()}, query().asof)["guidance_direction"] == "unknown"


def test_yoy_growth_cannot_alone_support_an_expectations_surprise():
    raw = {
        "surprise_direction": "positive",
        "facts": [
            {
                "field": "surprise_direction",
                "value": "positive",
                "document_id": "d",
                "quote": doc().text,
            }
        ],
    }
    result = validate_profile(raw, {"d": doc()}, query().asof)
    assert result["surprise_direction"] == "unknown"
    assert len(result["rejected"]) == 1


def test_accepted_quote_keeps_actual_span_and_hash():
    raw = {
        "earnings_yoy_direction": "up",
        "facts": [
            {
                "field": "earnings_yoy_direction",
                "value": "up",
                "document_id": "d",
                "quote": doc().text,
            }
        ],
    }
    result = validate_profile(raw, {"d": doc()}, query().asof)
    fact = result["facts"][0]
    assert result["earnings_yoy_direction"] == "up"
    assert doc().text[fact["start"] : fact["end"]] == fact["quote"]
    assert fact["source_sha256"] == doc().sha256


def test_semantic_ranking_is_outcome_blind_and_rejects_opposite_known_direction():
    q = query()
    cases = [
        HistoricalCase(
            replace(query(k, day), asof="2023-01-01T14:00:00+00:00"),
            day + 20,
            "2024-01-01T14:00:00+00:00",
            value,
        )
        for k, day, value in (("same", 20, 0.2), ("opposite", 80, -0.2))
    ]

    def profile(direction):
        return {
            "validated": {
                "event_kind": "earnings",
                "guidance_direction": direction,
                "earnings_yoy_direction": "unknown",
                "surprise_direction": "unknown",
            }
        }

    profiles = {"current": profile("up"), "same": profile("up"), "opposite": profile("down")}
    first = semantic_matches(q, cases, profiles, 16)
    altered = semantic_matches(
        q, [replace(c, residual_return=-c.residual_return) for c in cases], profiles, 16
    )
    assert [m.case.event.key for m in first] == ["same"]
    assert [m.case.event.key for m in altered] == ["same"]


def test_agent_cannot_skip_numeric_comparison_or_emit_arbitrary_weights():
    state = {"inspected": False, "matches": None, "evidence": None, "decision": None, "watch": None}
    args = (query(), [], {}, np.zeros(4), np.eye(4) * 0.04, np.full(4, 0.25), Limits(), 0, state)
    with pytest.raises(ValueError, match="compare_portfolios"):
        SemanticResearchAgent.dispatch("finish", {"weights": [1, 0, 0, 0]}, *args)
    with pytest.raises(ValueError, match="unknown tool"):
        SemanticResearchAgent.dispatch("set_weights", {}, *args)
    with pytest.raises(ValueError, match="inspect_current"):
        SemanticResearchAgent.dispatch("retrieve_cases", {}, *args)
