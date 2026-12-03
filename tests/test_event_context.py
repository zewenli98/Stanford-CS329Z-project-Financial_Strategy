from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

from financial_strategy.adaptive.event_context import build_event_context
from financial_strategy.adaptive.models import InfoCard, SentimentAssessment


def test_explanation_only_attributes_cited_time_safe_evidence():
    cutoff = datetime(2026, 10, 1, 13, 0, tzinfo=UTC)
    task = SimpleNamespace(decision_cutoff=cutoff, target_session=date(2026, 10, 1))
    view = SimpleNamespace(
        aliases={"ABC": "company_1", "DEF": "company_2"},
        evidence_map={
            key: SimpleNamespace(available_at=when, evidence_id=key.upper())
            for key, when in (("ok", cutoff), ("late", cutoff + timedelta(seconds=1)))
        },
        documents={"ok": "Some news.", "late": "Some news."},
    )
    card = InfoCard(
        card_id="used",
        question_id="q",
        symbols=["company_1"],
        event_id="e",
        event_type="earnings",
        observations=["Observed fact"],
        inferences=["Interpretation"],
        range_mechanism="Surprise can widen the range",
        available_at=cutoff,
        status="accepted",
        source_spans=[{"evidence_id": "ok", "start": 5, "end": 9, "quote": "news"}],
    )

    def variant(key, **patch):
        return InfoCard.model_validate({**card.model_dump(), "card_id": key, **patch})

    late = variant(
        "late", source_spans=[{"evidence_id": "late", "start": 5, "end": 9, "quote": "news"}]
    )
    mismatch = variant(
        "wrong_quote", source_spans=[{"evidence_id": "ok", "start": 5, "end": 9, "quote": "oops"}]
    )
    assessment = SentimentAssessment(
        card_id="used",
        evidence_ids=["ok"],
        range_impact=0.2,
        uncertainty=0.25,
        rationale="Potential surprise",
    )
    rows = [
        {
            "symbol": "ABC",
            "baseline_range": 0.02,
            "predicted_range": 0.04,
            "supporting_card_ids": ["used", "late", "wrong_quote", "unknown"],
        },
        {"symbol": "DEF", "baseline_range": 0.03, "predicted_range": 0.03},
    ]
    revision = {"symbol": "company_1", "votes": {"sentiment": 0.15}}
    earnings = {"symbol": "ABC", "history_baseline": 0.01, "multiplier": 2}
    report = build_event_context(
        rows,
        task,
        view,
        [card, late, mismatch, variant("unused")],
        [assessment],
        [revision],
        [earnings],
    )
    a, b = report["symbols"]
    assert a["market_baseline"]["history_range"] == 0.01
    assert a["ranking_impact"]["rank_delta"] == 1
    assert a["ranking_impact"]["agent_revisions_before_blend"] == [revision]
    assert a["event_context"]["unresolved_card_ids"] == ["late", "wrong_quote", "unknown"]
    (cited,) = a["event_context"]["cited_cards"]
    assert cited["card_id"] == "used"
    assert cited["citations"][0]["source_record_id"] == "OK"
    assert cited["sentiment_assessments"][0]["uncertainty"] == 0.25
    assert b["event_context"]["cited_cards"] == []
    assert b["ranking_impact"]["range_delta"] == 0
    assert b["ranking_impact"]["rank_delta"] == -1
