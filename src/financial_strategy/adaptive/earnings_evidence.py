"""Quote-only earnings checks.

check_earnings_fields is the Verifier's deterministic gate on a researcher's
EarningsFields: every claim must quote an accepted source span, and a claim that
the result beat or missed expectations needs a quote that names the market's
expectation. earnings_evidence is a post-forecast record and never revises a forecast.
"""

import json
import re
from decimal import Decimal
from types import SimpleNamespace

from financial_strategy.adaptive.event_context import build_event_context
from financial_strategy.adaptive.models import InfoCard
from financial_strategy.adaptive.tools import OpaqueToolView
from financial_strategy.schemas import EvidenceRecord, MacroEvidenceRecord, ScreeningTask

# Recognize affirmative, issuer-level statements. Unknown wording stays unclassified.
_METRIC = (
    r"(?:adjusted |diluted |adjusted diluted |net |total )?"
    r"(?:EPS|earnings per share|revenues?|sales|income|earnings|profit)"
)
_PERIOD = (
    r"(?:(?:first|second|third|fourth)[- ]quarter(?: (?:of )?20\d{2})? |Q[1-4](?: 20\d{2})? )?"
)
_SUBJECT = rf"(?:our |the company's )?{_PERIOD}(?:reported )?(?P<metric>{_METRIC})"
_BASIS = (
    r"(?:(?:analysts?[’']?\s+|market\s+)(?:consensus\s+)?(?:expectations?|estimates?|consensus)"
    r"|(?:the\s+)?consensus(?:\s+(?:estimate|forecast))?)"
)
_NUMBER = r"-?\d+(?:\.\d+)?"
_VALUE = rf"(?:\$|USD\s*)?{_NUMBER}(?:\s+(?:million|billion|trillion)|%)?"
_DIRECTION = {
    "above": r"beat|exceeded|surpassed|(?:was|were|came in) (?:above|ahead of|higher than)",
    "below": r"missed|fell (?:short of|below)|(?:was|were|came in) (?:below|under|lower than)",
    "in_line": r"met|matched|(?:was|were|came in) in line with",
}
_EXPLICIT = {
    key: re.compile(
        rf"{_SUBJECT}(?: of (?P<actual>{_VALUE}))? (?:{verb}) {_BASIS}"
        rf"(?: of (?P<expected>{_VALUE}))?",
        re.I,
    )
    for key, verb in _DIRECTION.items()
}
_NUMERIC = re.compile(
    rf"{_SUBJECT} (?:was|were|totaled|came in at|of) (?P<actual>{_VALUE}),? "
    rf"(?:versus|vs\.?|compared (?:with|to)) {_BASIS} of (?P<expected>{_VALUE})",
    re.I,
)
_REPORTED = re.compile(
    rf"{_SUBJECT} (?:was|were|totaled|came in at|increased|rose|grew|decreased|fell|declined)"
    rf"(?: (?:by|to))? {_VALUE}"
    r"(?: (?:year[- ]over[- ]year|from (?:a|the prior) year(?: earlier)?))?"
    rf"(?: to {_VALUE})?(?:, or {_VALUE} per share)?",
    re.I,
)
_GUIDANCE = re.compile(
    rf"(?:we|the company) (?P<change>raised|increased|lowered|cut|reaffirmed|maintained) "
    rf"(?:(?:its|our) )?(?:(?:full[- ]year|quarterly) )?(?:{_METRIC} )?(?:guidance|outlook)"
    rf"(?: to {_VALUE})?",
    re.I,
)
# A market expectation, not management's own ("exceeded our expectations").
_MARKET = re.compile(
    r"consensus|analysts?[’']?\s+(?:average\s+)?(?:estimates?|expectations?|forecasts?|projections?)"
    r"|(?:wall\s+)?street(?:[’']s)?\s+(?:estimates?|expectations?|forecasts?)|wall street"
    r"|market\s+expectations?|FactSet|LSEG|Refinitiv|Zacks|Visible Alpha|estimates? of analysts",
    re.I,
)
_YOY = re.compile(
    r"year[- ]over[- ]year|\by/?o/?y\b|from (?:a|the) (?:prior|previous|year[- ]ago|same)"
    r"|(?:compared|versus|vs\.?)\s+(?:with |to )?(?:the )?(?:prior|previous|year[- ]ago|same)"
    r"[^.]{0,40}(?:year|quarter of 20\d{2})|year[- ]ago|a year earlier|prior[- ]year",
    re.I,
)
_QOQ = re.compile(
    r"sequential|quarter[- ]over[- ]quarter|\bq/?o/?q\b|(?:prior|previous) quarter", re.I
)
_GUIDANCE_WORD = re.compile(r"guidance|outlook|forecast|expects?|anticipates?|projects?", re.I)
_GUIDANCE_VERB = {
    "raised": r"rais|increas|lift|boost|higher",
    "lowered": r"lower|cut|reduc|decreas",
    "maintained": r"reaffirm|maintain|reiterat|unchanged|confirm",
    "initiated": r"initiat|introduc|provid|issu|expects?|anticipates?",
    "withdrawn": r"withdr|suspend|no longer",
}


def _squash(text):
    return " ".join(text.split()).casefold()


def check_earnings_fields(fields, quotes):
    """Return (blocking issues, normalized fields) for the Verifier.

    A quote missing from the accepted spans is a fabricated citation and blocks the card.
    A quoted sentence that does not support its label is downgraded, not rejected:
    vs_expectations becomes unknown, guidance not_stated, the basis unspecified.
    """
    if fields is None:
        return [], None
    sources = [_squash(q) for q in quotes]

    def cited(quote):
        return bool(quote) and any(_squash(quote) in text for text in sources)

    issues, downgrades, changes = [], [], []
    for item in fields.reported_changes:
        if not cited(item.quote):
            issues.append("UNSUPPORTED_EARNINGS_FIELD")
            continue
        basis = item.comparison_basis
        pattern = {"year_over_year": _YOY, "quarter_over_quarter": _QOQ}.get(basis)
        if pattern is not None and not pattern.search(item.quote):
            downgrades.append(f"reported_changes[{item.metric}].comparison_basis:{basis}->unspecified")
            basis = "unspecified"
        changes.append(item.model_copy(update={"comparison_basis": basis}))
    guidance, guidance_quote = fields.guidance, fields.guidance_quote
    if guidance != "not_stated":
        if guidance_quote and not cited(guidance_quote):
            issues.append("UNSUPPORTED_EARNINGS_FIELD")
        elif not (
            guidance_quote
            and _GUIDANCE_WORD.search(guidance_quote)
            and re.search(_GUIDANCE_VERB[guidance], guidance_quote, re.I)
        ):
            downgrades.append(f"guidance:{guidance}->not_stated")
            guidance, guidance_quote = "not_stated", None
    surprise, surprise_quote = fields.vs_expectations, fields.expectations_quote
    if surprise != "unknown":
        if surprise_quote and not cited(surprise_quote):
            issues.append("UNSUPPORTED_EARNINGS_FIELD")
        else:
            explicit = None
            if surprise_quote:
                found = _classify(" ".join(surprise_quote.strip().rstrip(".!?").split()))
                if found and found["field"] == "relative_to_consensus":
                    explicit = found["direction"]
            if not surprise_quote or not _MARKET.search(surprise_quote):
                downgrades.append(
                    f"vs_expectations:{surprise}->unknown (no market expectation quoted)"
                )
                surprise, surprise_quote = "unknown", None
            elif explicit is not None and surprise != "mixed" and explicit != surprise:
                downgrades.append(f"vs_expectations:{surprise}->unknown (quote says {explicit})")
                surprise, surprise_quote = "unknown", None
    normalized = fields.model_copy(
        update={
            "reported_changes": changes,
            "guidance": guidance,
            "guidance_quote": guidance_quote,
            "vs_expectations": surprise,
            "expectations_quote": surprise_quote,
            "downgrades": downgrades,
        }
    )
    return sorted(set(issues)), normalized


# Keep decimals intact, preserve the exact offsets in the masked source.
_BOUNDARY = re.compile(r"\n[ \t]*[•●][ \t]*|(?<=[.!?])(?<!\bvs\.)\s+|\n\s*\n", re.I)


def _amount(text):
    value = re.search(_NUMBER, text)
    unit = (
        text[: value.start()].strip().upper().replace("USD", "$"),
        text[value.end() :].strip().lower(),
    )
    return Decimal(value.group()), unit


def _numeric_direction(actual, expected):
    value, unit = _amount(actual)
    ref, ref_unit = _amount(expected)
    if unit != ref_unit:
        return None
    return "above" if value > ref else "below" if value < ref else "in_line"


def _classify(sentence):
    for direction, pattern in _EXPLICIT.items():
        match = pattern.fullmatch(sentence)
        if match:
            if match["actual"] and match["expected"]:
                if direction != _numeric_direction(match["actual"], match["expected"]):
                    return None
            return {
                "field": "relative_to_consensus",
                "direction": direction,
                "metric": match["metric"],
            }
    match = _NUMERIC.fullmatch(sentence)
    if match:
        direction = _numeric_direction(match["actual"], match["expected"])
        if direction is not None:
            return {
                "field": "relative_to_consensus",
                "direction": direction,
                "metric": match["metric"],
                "reported_value": match["actual"],
                "consensus_value": match["expected"],
            }
    match = _REPORTED.fullmatch(sentence)
    if match:
        return {
            "field": "reported_metric",
            "metric": match["metric"],
            "comparison_basis": "year_over_year"
            if re.search(r"year[- ]over[- ]year|from (?:a|the prior) year", sentence, re.I)
            else "unspecified",
        }
    match = _GUIDANCE.fullmatch(sentence)
    if match:
        return {"field": "guidance_change", "change": match["change"].lower()}
    return None


def earnings_evidence(context, view):
    """Only matching company sources already validated by the event-context builder."""
    symbols = {}
    for row in context["symbols"]:
        symbol = row["symbol"]
        cards = []
        for card in row["event_context"]["cited_cards"]:
            facts = []
            for citation in card["citations"]:
                source_id = citation["evidence_id"]
                source = view.evidence_map[source_id]
                if source.scope != "company" or source.symbol != symbol:
                    continue
                if not any(
                    tag in {"earnings", "guidance"}
                    for tag in [card["event_type"], source.event_type, *source.event_types]
                ):
                    continue
                document = view.documents[source_id]
                lo, hi = citation["start"], citation["end"]
                # A cited span may begin inside a conditional or a negated statement.
                # Classify only complete source sentences contained within the span.
                start = 0
                for stop in _BOUNDARY.finditer(document, 0, hi + 1):
                    if stop.start() >= lo and start < hi:
                        _add_fact(facts, document, start, stop.start(), lo, hi, citation)
                    start = stop.end()
                if hi == len(document) or (hi < len(document) and _BOUNDARY.match(document, hi)):
                    _add_fact(facts, document, start, hi, lo, hi, citation)
            directions = {f["direction"] for f in facts if f["field"] == "relative_to_consensus"}
            cards.append(
                {
                    "card_id": card["card_id"],
                    "card_observations": card["observations"],
                    # Researcher labels after the Verifier's quote check (new runs only).
                    "verified_fields": card.get("earnings_fields"),
                    "card_citation_ids": [c["evidence_id"] for c in card["citations"]],
                    "quote_backed_fields": facts,
                    "relative_to_consensus": (
                        next(iter(directions))
                        if len(directions) == 1
                        else "mixed"
                        if directions
                        else "unknown"
                    ),
                    "research_inferences": card["inferences"],
                    "proposed_range_mechanism": card["range_mechanism"],
                }
            )
        symbols[symbol] = {
            "cards": cards,
            "unresolved_card_ids": row["event_context"]["unresolved_card_ids"],
        }
    return {
        "decision_cutoff": context["decision_cutoff"],
        "target_session": context["target_session"],
        "symbols": symbols,
    }


def _add_fact(facts, document, start, end, lo, hi, citation):
    span = document[start:end]
    quote = span.strip()
    start += len(span) - len(span.lstrip())
    if not quote or quote.endswith("?") or start < lo or start + len(quote) > hi:
        return
    sentence = " ".join(quote.rstrip(".!?").split())
    field = _classify(sentence)
    if field:
        facts.append(
            {
                **field,
                "quote": quote,
                "start": start,
                "end": start + len(quote),
                "evidence_id": citation["evidence_id"],
                "source_record_id": citation["source_record_id"],
                "available_at": citation["available_at"],
            }
        )


def archived_earnings_evidence(run_dir):
    """Rebuild the diagnostic from frozen, cited inputs for a pre-diagnostic cache hit."""
    snapshot = run_dir / "snapshot"
    task_path = run_dir / "task.json"
    card_path = run_dir / "research_cards.json"
    mapping_path = run_dir / "private_mapping.json"
    forecasts_path = run_dir / "range_predictions.json"
    universe_path = snapshot / "universe.json"
    company_path = snapshot / "company_evidence.jsonl"
    macro_path = snapshot / "macro_evidence.jsonl"
    required = (
        task_path,
        card_path,
        mapping_path,
        forecasts_path,
        universe_path,
        company_path,
        macro_path,
    )
    if not all(f.is_file() for f in required):
        return None
    task = ScreeningTask.model_validate_json(task_path.read_text())
    cards = [InfoCard.model_validate(c) for c in json.loads(card_path.read_text())]
    mapping = json.loads(mapping_path.read_text())
    forecasts = json.loads(forecasts_path.read_text())
    referenced = {cid for f in forecasts for cid in f.get("supporting_card_ids", [])}
    cards = [c for c in cards if c.card_id in referenced and c.status == "accepted"]
    spans = {s.evidence_id for c in cards for s in c.source_spans}
    ids = {mapping["sources"][k]["evidence_id"] for k in spans if k in mapping["sources"]}
    aliases = {symbol: alias for alias, symbol in mapping["companies"].items()}

    def records(path, model):
        if not ids:
            return []
        with path.open() as stream:
            items = (json.loads(line) for line in stream if line.strip())
            return [model.model_validate(item) for item in items if item["evidence_id"] in ids]

    sources = SimpleNamespace(
        company_evidence=records(company_path, EvidenceRecord),
        macro_evidence=records(macro_path, MacroEvidenceRecord),
    )
    view = OpaqueToolView(
        sources,
        task,
        json.loads(universe_path.read_text()),
        dict.fromkeys(aliases),
        aliases,
        company_root=snapshot / "company",
        macro_root=snapshot / "macro",
    )
    context = build_event_context(forecasts, task, view, cards, [], [], [])
    return earnings_evidence(context, view)
