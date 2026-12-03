"""Post-forecast explanations for the full ranked universe. No model calls."""

from collections import defaultdict


def _card_context(card, alias, view, cutoff, sentiments):
    if card is None or card.status != "accepted" or alias not in card.symbols:
        return None
    if card.available_at > cutoff:
        return None
    citations = []
    for span in card.source_spans:
        source = view.evidence_map.get(span.evidence_id)
        document = view.documents.get(span.evidence_id)
        if (
            source is None
            or source.available_at > cutoff
            or document is None
            or not 0 <= span.start < span.end <= len(document)
            or document[span.start : span.end] != span.quote
        ):
            return None
        citations.append(
            {
                **span.model_dump(mode="json"),
                "source_record_id": source.evidence_id,
                "available_at": source.available_at.isoformat(),
            }
        )
    return {
        "card_id": card.card_id,
        "event_type": card.event_type,
        "observations": card.observations,
        "earnings_fields": (
            card.earnings_fields.model_dump(mode="json") if card.earnings_fields else None
        ),
        "citations": citations,
        "range_mechanism": card.range_mechanism,
        "inferences": card.inferences,
        "counterevidence": card.counterevidence,
        "missing_information": card.missing_information,
        "sentiment_assessments": sentiments.get(card.card_id, []),
    }


def build_event_context(rows, task, view, cards, sentiments, adjustments, earnings):
    """Explain the published range, including earnings scaling and the final blend."""
    baseline_order = sorted(rows, key=lambda row: (-row["baseline_range"], row["symbol"]))
    baseline_rank = {row["symbol"]: i for i, row in enumerate(baseline_order, 1)}
    by_id = {card.card_id: card for card in cards}
    earnings_by_symbol = {entry["symbol"]: entry for entry in earnings}
    scores = defaultdict(list)
    for item in sentiments:
        scores[item.card_id].append(item.model_dump(mode="json"))
    revisions = defaultdict(list)
    for entry in adjustments:
        revisions[entry["symbol"]].append(entry)

    explanations = []
    for final_rank, row in enumerate(rows, 1):
        symbol = row["symbol"]
        alias = view.aliases.get(symbol)
        cited, unresolved = [], []
        for card_id in row.get("supporting_card_ids", []):
            context = _card_context(by_id.get(card_id), alias, view, task.decision_cutoff, scores)
            if context is None:
                unresolved.append(card_id)
            else:
                cited.append(context)
        base, final = row["baseline_range"], row["predicted_range"]
        earnings_event = earnings_by_symbol.get(symbol)
        explanations.append(
            {
                "symbol": symbol,
                "market_baseline": {
                    "history_range": earnings_event["history_baseline"] if earnings_event else base,
                    "earnings_adjustment": earnings_event,
                    "baseline_range": base,
                    "baseline_rank": baseline_rank[symbol],
                },
                "event_context": {"cited_cards": cited, "unresolved_card_ids": unresolved},
                "ranking_impact": {
                    "final_range": final,
                    "range_delta": final - base,
                    "final_rank": final_rank,
                    "rank_delta": baseline_rank[symbol] - final_rank,
                    "agent_revisions_before_blend": revisions.get(alias, []),
                },
            }
        )
    return {
        "decision_cutoff": task.decision_cutoff.isoformat(),
        "target_session": task.target_session.isoformat(),
        "symbols": explanations,
    }
