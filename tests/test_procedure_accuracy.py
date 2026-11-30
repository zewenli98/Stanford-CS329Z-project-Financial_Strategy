"""Per-role tool contracts and file assignments for a research run."""

import json
from pathlib import Path

from financial_strategy.evaluation.procedure_accuracy import score_procedure


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_each_company_worker_must_read_its_own_file(tmp_path: Path) -> None:
    _write(
        tmp_path / "research_questions.jsonl",
        [
            {"question": {"question_id": "q1", "symbols": ["company_0001"]}},
            {"question": {"question_id": "q2", "symbols": ["company_0002"]}},
        ],
    )
    _write(
        tmp_path / "research_results.jsonl",
        [
            {
                "question_id": "q1",
                "tool_traces": [
                    {
                        "tool": "search",
                        "arguments": {"symbol": "company_0001", "scope": "company", "top_n": 2},
                        "result": {"hits": []},
                    },
                    {
                        "tool": "read",
                        "arguments": {"evidence_id": "source_a", "start": 0, "end": 20},
                        "result": {
                            "evidence_id": "source_a",
                            "scope": "company",
                            "symbol": "company_0001",
                        },
                    },
                ],
            },
            {
                "question_id": "q2",
                "tool_traces": [
                    {
                        "tool": "read",
                        "arguments": {"evidence_id": "source_a", "start": 0, "end": 20},
                        "result": {
                            "evidence_id": "source_a",
                            "scope": "company",
                            "symbol": "company_0001",
                        },
                    }
                ],
            },
        ],
    )
    (tmp_path / "research_cards.json").write_text(
        json.dumps(
            [
                {
                    "card_id": "c1",
                    "question_id": "q1",
                    "symbols": ["company_0001"],
                    "source_spans": [{"evidence_id": "source_a", "start": 0, "end": 20}],
                }
            ]
        )
    )
    (tmp_path / "rejected_cards.json").write_text("[]")
    (tmp_path / "sentiment_assessments.json").write_text(
        json.dumps([{"card_id": "c1", "evidence_ids": ["source_a", "source_other"]}])
    )

    report = score_procedure(tmp_path)
    company = report["roles"]["company_evidence"]

    assert company["tool_accuracy"] == 1.0
    assert company["correct_file_reads"] == 1
    assert company["wrong_company_reads"] == 1
    assert company["file_accuracy"] == 0.5
    assert report["roles"]["sentiment_analysis"]["file_accuracy"] == 0.5
    assert report["roles"]["verifier"]["file_accuracy"] == 1.0
    scores = {item["name"]: item["accuracy"] for item in report["benchmarks"]}
    assert scores["read_after_retrieval"] == 0.0
    assert scores["file_assignment"] == report["file_accuracy"]


def test_a_macro_read_is_allowed_and_another_companys_search_is_not(tmp_path: Path) -> None:
    _write(
        tmp_path / "research_questions.jsonl",
        [{"question": {"question_id": "q1", "symbols": ["company_0001"]}}],
    )
    _write(
        tmp_path / "research_results.jsonl",
        [
            {
                "question_id": "q1",
                "stop_reason": "accepted",
                "tool_traces": [
                    {
                        "tool": "search",
                        "arguments": {"symbol": "company_0002", "scope": "company"},
                        "result": {"hits": [{"evidence_id": "source_m"}]},
                    },
                    {
                        "tool": "read",
                        "arguments": {"evidence_id": "source_m", "start": 0, "end": 10},
                        "result": {"evidence_id": "source_m", "scope": "macro", "symbol": None},
                    },
                ],
            }
        ],
    )

    report = score_procedure(tmp_path)
    company = report["roles"]["company_evidence"]

    assert company["tool_accuracy"] == 0.5
    assert company["macro_reads"] == 1
    assert company["file_accuracy"] == 1.0
    scores = {item["name"]: item["accuracy"] for item in report["benchmarks"]}
    assert scores["read_after_retrieval"] == 1.0
    assert scores["mask_compliance"] == 1.0
    assert scores["explicit_stop"] == 1.0


def test_planner_and_forecaster_steps_have_their_own_scores(tmp_path: Path) -> None:
    _write(
        tmp_path / "research_questions.jsonl",
        [
            {
                "question": {
                    "question_id": "q1",
                    "symbols": ["company_0001"],
                    "evidence_ids": [],
                    "event_ids": [],
                    "allowed_tools": ["search", "read"],
                    "outcomes": [
                        {"label": "wide", "probability": 0.4, "log_shifts": {"company_0001": 0.1}},
                        {"label": "calm", "probability": 0.6, "log_shifts": {}},
                    ],
                }
            },
            {
                "question": {
                    "question_id": "bad",
                    "symbols": ["company_0001"],
                    "outcomes": [
                        {"label": "wide", "probability": 0.2, "log_shifts": {"company_0002": 0.1}},
                        {"label": "calm", "probability": 0.2, "log_shifts": {}},
                    ],
                }
            },
        ],
    )
    _write(
        tmp_path / "forecast_adjustments.jsonl",
        [
            {"symbol": "company_0001", "was_clamped": False},
            {"symbol": "company_0002", "was_clamped": True},
        ],
    )
    (tmp_path / "forecast_issues.json").write_text(
        json.dumps([{"symbol": "company_0003", "code": "UNSUPPORTED_FORECAST_UPDATE"}])
    )

    report = score_procedure(tmp_path)
    scores = {item["name"]: item for item in report["benchmarks"]}

    assert report["roles"]["macro_evidence"]["question_accuracy"] == 0.5
    assert scores["planner_question_contract"]["accuracy"] == 0.5
    assert scores["forecast_citation"]["accuracy"] == 2 / 3
    assert scores["forecast_bound"]["accuracy"] == 0.5


def test_search_hits_must_belong_to_the_assigned_company(tmp_path: Path) -> None:
    _write(
        tmp_path / "research_questions.jsonl",
        [{"question": {"question_id": "q1", "symbols": ["company_0001"]}}],
    )
    _write(
        tmp_path / "research_results.jsonl",
        [
            {
                "question_id": "q1",
                "tool_traces": [
                    {
                        "tool": "search",
                        "arguments": {
                            "query": "earnings",
                            "symbol": "company_0001",
                            "scope": "company",
                        },
                        "result": {
                            "hits": [
                                {
                                    "evidence_id": "own",
                                    "scope": "company",
                                    "symbol": "company_0001",
                                },
                                {
                                    "evidence_id": "other",
                                    "scope": "company",
                                    "symbol": "company_0002",
                                },
                                {
                                    "evidence_id": "macro",
                                    "scope": "macro",
                                    "symbol": None,
                                },
                            ]
                        },
                    }
                ],
            }
        ],
    )

    report = score_procedure(tmp_path)
    scores = {item["name"]: item for item in report["benchmarks"]}

    assert scores["search_file_hits"]["count"] == 3
    assert scores["search_file_hits"]["accuracy"] == 2 / 3


def test_baseline_rank_and_memory_cards_are_scored(tmp_path: Path) -> None:
    (tmp_path / "task.json").write_text(
        json.dumps({"decision_cutoff": "2026-10-27T20:00:00+00:00"})
    )
    (tmp_path / "baseline_values.json").write_text(json.dumps({"AAA": 0.02, "BBB": 0.01}))
    (tmp_path / "range_predictions.json").write_text(
        json.dumps(
            [
                {"symbol": "BBB", "baseline_range": 0.01, "predicted_range": 0.03},
                {"symbol": "AAA", "baseline_range": 0.02, "predicted_range": 0.04},
            ]
        )
    )
    (tmp_path / "memory_initial.json").write_text(
        json.dumps(
            [
                {
                    "status": "accepted",
                    "card_id": "old",
                    "available_at": "2026-10-20T00:00:00+00:00",
                    "expires_at": "2026-11-01T00:00:00+00:00",
                }
            ]
        )
    )
    (tmp_path / "research_cards.json").write_text(
        json.dumps(
            [
                {
                    "status": "accepted",
                    "card_id": "new",
                    "available_at": "2026-10-27T00:00:00+00:00",
                    "expires_at": "2026-11-03T00:00:00+00:00",
                },
                {
                    "status": "rejected",
                    "card_id": "bad",
                    "available_at": "2026-10-27T00:00:00+00:00",
                },
            ]
        )
    )
    scores = {item["name"]: item for item in score_procedure(tmp_path)["benchmarks"]}

    assert scores["baseline_range"]["accuracy"] == 1.0
    assert scores["rank_order"]["accuracy"] == 0.0
    assert scores["research_memory_read"]["accuracy"] == 1.0
    assert scores["research_memory_write"]["accuracy"] == 0.5


def test_each_research_step_has_a_score(tmp_path: Path) -> None:
    _write(
        tmp_path / "allocation_decisions.jsonl",
        [
            {
                "question_id": "q1",
                "propensity": 0.8,
                "exploration_probability": 0.2,
                "candidate_ids": ["q1", "q2"],
            },
            {
                "question_id": "missing",
                "propensity": 1,
                "exploration_probability": 0,
                "candidate_ids": ["q1"],
            },
        ],
    )
    (tmp_path / "sentiment_assessments.json").write_text(
        json.dumps(
            [
                {
                    "card_id": "c1",
                    "evidence_ids": ["source_a"],
                    "range_impact": 0.5,
                    "uncertainty": 0.25,
                },
                {"card_id": "c2", "evidence_ids": ["source_a"], "range_impact": 2},
            ]
        )
    )
    _write(
        tmp_path / "forecast_adjustments.jsonl",
        [
            {
                "sentiment_impact": 1.0,
                "range_before_sentiment": 0.025,
                "baseline_range": 0.025,
                "max_relative_change": 0.2,
                "bounded_range": 0.03,
            },
            {
                "sentiment_impact": 1.0,
                "range_before_sentiment": 0.025,
                "baseline_range": 0.025,
                "max_relative_change": 0.2,
                "bounded_range": 0.025,
            },
        ],
    )

    report = score_procedure(tmp_path)
    scores = {item["name"]: item for item in report["benchmarks"]}

    assert scores["allocation_contract"]["accuracy"] == 0.5
    assert scores["sentiment_score"]["accuracy"] == 0.5
    assert scores["sentiment_application"]["accuracy"] == 0.5
    for name in ("search", "read", "features", "timeline", "cards"):
        assert scores[f"{name}_contract"]["count"] == 0
