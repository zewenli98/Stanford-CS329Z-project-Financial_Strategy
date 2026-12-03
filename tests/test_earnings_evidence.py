from types import SimpleNamespace

import pytest

from financial_strategy.adaptive.earnings_evidence import earnings_evidence


def audit(document, *, lo=0, hi=None, issuer="ABC"):
    citation = dict(
        evidence_id="s",
        source_record_id="original",
        start=lo,
        end=len(document) if hi is None else hi,
        available_at="09:00",
    )
    card = dict(
        card_id="c",
        event_type="earnings",
        observations=["Company beat estimates"],
        citations=[citation],
        inferences=["Likely surprise"],
        range_mechanism="May widen",
    )
    context = dict(
        decision_cutoff="09:00",
        target_session="day",
        symbols=[
            dict(symbol="ABC", event_context=dict(cited_cards=[card], unresolved_card_ids=[]))
        ],
    )
    source = SimpleNamespace(symbol=issuer, scope="company", event_type="earnings", event_types=[])
    view = SimpleNamespace(documents={"s": document}, evidence_map={"s": source})
    return earnings_evidence(context, view)["symbols"]["ABC"]["cards"][0]


def test_report_guidance_and_consensus_have_separate_field_level_citations():
    doc = (
        "Headline\n• Sales increased 11% year-over-year to $20.7 billion\n"
        "• Net earnings increased 14% to $1.8 billion, or $7.97 per share. "
        "We raised our full-year EPS guidance. Adjusted EPS exceeded analysts' expectations. "
        "Revenue was $7 billion versus consensus of $8 billion."
    )
    card = audit(doc)
    assert card["relative_to_consensus"] == "mixed"
    fields = card["quote_backed_fields"]
    assert [f["field"] for f in fields] == [
        "reported_metric",
        "reported_metric",
        "guidance_change",
        "relative_to_consensus",
        "relative_to_consensus",
    ]
    assert fields[0]["comparison_basis"] == "year_over_year"
    assert fields[3]["direction"] == "above" and fields[4]["direction"] == "below"
    for fact in fields:
        assert doc[fact["start"] : fact["end"]] == fact["quote"]
        assert fact["source_record_id"] == "original"


@pytest.mark.parametrize(
    "text",
    [
        "Revenue increased 11% year-over-year.",
        "We raised our full-year EPS guidance.",
        "EPS did not beat consensus.",
        "If revenue exceeded analysts' expectations.",
        "EPS was $1.20 versus consensus of 80%.",
        "EPS exceeded consensus?",
        "Our competitor's EPS beat consensus.",
        "EPS of $1.00 exceeded consensus of $2.00.",
    ],
)
def test_no_surprise_assigned_from_context_tone_or_unverified_claims(text):
    assert audit(text)["relative_to_consensus"] == "unknown"


def test_wrong_issuer_or_partial_quote_is_not_comparison_evidence():
    text = "The company doubts EPS beat consensus. EPS matched consensus."
    assert (
        audit(text, lo=text.index("EPS"), hi=text.index(".") + 1)["relative_to_consensus"]
        == "unknown"
    )
    assert audit(text, issuer="DEF")["relative_to_consensus"] == "unknown"
    assert audit(text)["relative_to_consensus"] == "in_line"


# Verifier gate on the researcher's earnings_fields.
from financial_strategy.adaptive.earnings_evidence import check_earnings_fields  # noqa: E402
from financial_strategy.adaptive.models import EarningsFields, ReportedChange  # noqa: E402

SPAN = (
    "Revenue rose 12% year-over-year to $5.1 billion. We raised our full-year outlook. "
    "Results exceeded our own expectations. Adjusted EPS beat the consensus estimate of $1.10."
)


def fields(**overrides):
    base = dict(
        reported_changes=[
            ReportedChange(
                metric="revenue",
                direction="up",
                comparison_basis="year_over_year",
                quote="Revenue rose 12% year-over-year to $5.1 billion.",
            )
        ],
        guidance="raised",
        guidance_quote="We raised our full-year outlook.",
        vs_expectations="above",
        expectations_quote="Adjusted EPS beat the consensus estimate of $1.10.",
    )
    return EarningsFields(**{**base, **overrides})


def test_supported_facts_and_market_surprise_pass_unchanged():
    issues, out = check_earnings_fields(fields(), [SPAN])
    assert issues == [] and out.downgrades == []
    assert (out.vs_expectations, out.guidance) == ("above", "raised")
    assert out.reported_changes[0].comparison_basis == "year_over_year"


@pytest.mark.parametrize(
    "quote",
    [
        None,
        "Revenue rose 12% year-over-year to $5.1 billion.",
        "Results exceeded our own expectations.",
    ],
)
def test_growth_or_management_expectations_are_not_a_surprise(quote):
    issues, out = check_earnings_fields(fields(expectations_quote=quote), [SPAN])
    assert issues == []
    assert out.vs_expectations == "unknown" and out.expectations_quote is None
    assert out.downgrades and out.guidance == "raised"


def test_conflicting_direction_and_unsupported_labels_are_downgraded():
    issues, out = check_earnings_fields(
        fields(
            vs_expectations="below",
            guidance="lowered",
            reported_changes=[
                ReportedChange(
                    metric="revenue",
                    direction="up",
                    comparison_basis="quarter_over_quarter",
                    quote="Revenue rose 12% year-over-year to $5.1 billion.",
                )
            ],
        ),
        [SPAN],
    )
    assert issues == []
    assert out.vs_expectations == "unknown" and out.guidance == "not_stated"
    assert out.reported_changes[0].comparison_basis == "unspecified"
    assert len(out.downgrades) == 3


def test_quote_outside_cited_spans_blocks_the_card():
    issues, _ = check_earnings_fields(
        fields(expectations_quote="EPS beat the consensus estimate by 20%."), [SPAN]
    )
    assert issues == ["UNSUPPORTED_EARNINGS_FIELD"]
    assert check_earnings_fields(None, [SPAN]) == ([], None)
