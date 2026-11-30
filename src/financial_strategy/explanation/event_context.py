"""Unified three-layer Event-Context Layer and RQ1 faithfulness audits.

Separates every symbol's ranking decision into three auditable layers:
1. ``market_baseline``: historical price/volatility/volume rank and score from M.
2. ``event_context``: pre-cutoff events, verbatim source citations, range mechanism,
   explicitly labeled inferences/uncertainty, and independent verification status.
3. ``ranking_impact``: Agent adjustment, rank transition, Top-K membership impact,
   and structured event features used by the ranking head.
"""

from __future__ import annotations

import json
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

import polars as pl
from pydantic import Field

from financial_strategy.config import RankingConfig, load_mvp_config
from financial_strategy.ranking.ranker import (
    calibrate_market_scores,
    direct_verified_signed_residual,
    llm_residual_features,
    macro_interaction_residual,
    market_components,
    signed_llm_residual,
)
from financial_strategy.schemas import (
    ClaimType,
    EvidenceRecord,
    FeatureRecord,
    MacroContext,
    MacroEvidenceRecord,
    ResearchCard,
    ScreeningTask,
    SymbolMacroExposure,
    Verdict,
    WatchlistEntry,
)
from financial_strategy.schemas.models import StrictModel

VerificationStatus = Literal[
    "verified",
    "verified_no_catalyst",
    "rejected_or_abstained",
    "unresearched",
]
ScoringMode = Literal[
    "market_only",
    "direct_verified_residual",
    "learned_event_residual",
    "adaptive_range_revision",
]


class CitedSourceSpan(StrictModel):
    """One primary-source citation bound to a point-in-time snapshot record."""

    evidence_id: str = Field(min_length=1)
    opaque_evidence_id: str | None = None
    source_type: str = "unknown"
    title: str = ""
    published_at: datetime | None = None
    available_at: datetime | None = None
    before_cutoff: bool = True
    chunk_id: str | None = None
    start: int | None = Field(default=None, ge=0)
    end: int | None = Field(default=None, gt=0)
    quote: str = ""


class CitedEventItem(StrictModel):
    """One pre-cutoff or scheduled company event with supporting source spans."""

    event_id: str = Field(min_length=1)
    event_types: list[str] = Field(default_factory=list)
    status: str = "unknown"
    event_time: datetime | None = None
    available_at: datetime | None = None
    before_cutoff: bool = True
    citations: list[CitedSourceSpan] = Field(default_factory=list)


class CitedFactItem(StrictModel):
    """One atomic observed fact strictly separated from market inferences."""

    text: str = Field(min_length=1)
    feature_backed: bool = False
    citations: list[CitedSourceSpan] = Field(default_factory=list)


class CitedMetricItem(StrictModel):
    """One extracted numerical metric backed by a verbatim quote."""

    name: str
    value: float
    unit: str
    period: str
    kind: str
    citations: list[CitedSourceSpan] = Field(default_factory=list)


class CitedMacroItem(StrictModel):
    """One same-session macro release interacting with a symbol's risk exposure."""

    event_type: str
    target_session_relevance: str
    target_session_timing: str
    surprise_direction: str
    standardized_surprise: float | None = None
    affected_risk_factors: list[str] = Field(default_factory=list)
    symbol_exposure: float = Field(default=0.0, ge=0, le=1)
    citations: list[CitedSourceSpan] = Field(default_factory=list)


class MarketBaselineLayer(StrictModel):
    """Layer 1: quantitative historical price/volume baseline M."""

    symbol: str
    market_rank: int = Field(gt=0)
    full_universe_market_rank: int = Field(gt=0)
    in_market_top_k: bool
    baseline_metric: Literal["market_score", "baseline_range"]
    market_score: float | None = None
    baseline_range: float | None = None
    volatility_component: float | None = None
    anomaly_component: float | None = None


class EventContextLayer(StrictModel):
    """Layer 2: point-in-time verified event evidence and volatility mechanism."""

    researched: bool
    verification_status: VerificationStatus
    deterministic_verdict: str | None = None
    semantic_verdict: str | None = None
    supporting_card_ids: list[str] = Field(default_factory=list)
    events: list[CitedEventItem] = Field(default_factory=list)
    observed_facts: list[CitedFactItem] = Field(default_factory=list)
    extracted_metrics: list[CitedMetricItem] = Field(default_factory=list)
    range_mechanism: list[str] = Field(default_factory=list)
    inferences: list[str] = Field(default_factory=list)
    counterevidence: list[str] = Field(default_factory=list)
    uncertainty: list[str] = Field(default_factory=list)
    macro_events: list[CitedMacroItem] = Field(default_factory=list)


class RankingImpactLayer(StrictModel):
    """Layer 3: explicit numerical and rank transition impact on M."""

    scoring_mode: ScoringMode
    agent_adjustment: float
    relative_adjustment: float | None = None
    company_residual: float | None = None
    macro_residual: float | None = None
    structured_event_features: dict[str, float] = Field(default_factory=dict)
    final_value: float
    final_rank: int = Field(gt=0)
    rank_delta: int
    in_final_top_k: bool
    entered_top_k: bool
    left_top_k: bool
    top_k_membership_changed: bool
    score_changed: bool
    impact_summary: str


class SymbolEventExplanation(StrictModel):
    """Complete three-layer record for one symbol at the decision cutoff."""

    symbol: str
    market_baseline: MarketBaselineLayer
    event_context: EventContextLayer
    ranking_impact: RankingImpactLayer


class EventContextAuditSummary(StrictModel):
    """Deterministic RQ1 metrics: citation grounding, time boundary, faithfulness."""

    total_symbols: int = Field(ge=0)
    researched_symbols: int = Field(ge=0)
    verified_event_symbols: int = Field(ge=0)
    adjusted_symbols: int = Field(ge=0)
    top_k_changed_symbols: int = Field(ge=0)
    entered_top_k_symbols: list[str] = Field(default_factory=list)
    left_top_k_symbols: list[str] = Field(default_factory=list)
    grounded_fact_and_metric_count: int = Field(ge=0)
    total_fact_and_metric_count: int = Field(ge=0)
    citation_grounding_rate: float | None = None
    quote_exact_match_rate: float | None = None
    time_boundary_compliance_rate: float = Field(ge=0, le=1)
    adjustment_citation_coverage_rate: float | None = None
    fail_closed_faithfulness_rate: float | None = None
    rank_impact_consistency_rate: float = Field(ge=0, le=1)
    all_rq1_checks_passed: bool


class EventContextArtifact(StrictModel):
    """Published per-run artifact answering RQ1 across watchlist and universe."""

    schema_version: int = 1
    workflow: Literal["ranking_head_a", "adaptive_range_v1"]
    run_id: str
    target_session: date
    decision_cutoff: datetime
    top_k: int = Field(gt=0)
    summary: EventContextAuditSummary
    top_k_explanations: list[SymbolEventExplanation]
    all_symbol_explanations: list[SymbolEventExplanation]


def _normalize_ws(text: str) -> str:
    return " ".join(text.casefold().split())


def _evidence_span_from_record(
    record: EvidenceRecord | None,
    evidence_id: str,
    cutoff: datetime,
    *,
    chunk_id: str | None = None,
    quote: str = "",
) -> CitedSourceSpan:
    if record is None:
        return CitedSourceSpan(
            evidence_id=evidence_id,
            before_cutoff=False,
            chunk_id=chunk_id,
            quote=quote,
        )
    start: int | None = None
    end: int | None = None
    resolved_quote = quote
    if chunk_id is not None:
        chunk = next((item for item in record.chunks if item.chunk_id == chunk_id), None)
        if chunk is not None:
            start = chunk.start_char
            end = chunk.end_char
            if not resolved_quote and record.document_text is not None:
                resolved_quote = record.document_text[start:end][:400]
    if not resolved_quote:
        resolved_quote = record.excerpt[:400]
    return CitedSourceSpan(
        evidence_id=record.evidence_id,
        source_type=record.source_type,
        title=record.title,
        published_at=record.published_at,
        available_at=record.available_at,
        before_cutoff=record.available_at <= cutoff,
        chunk_id=chunk_id,
        start=start,
        end=end,
        quote=resolved_quote,
    )


def _impact_summary(
    *,
    verified_event: bool,
    score_changed: bool,
    adjustment: float,
    market_rank: int,
    final_rank: int,
    entered_top_k: bool,
    left_top_k: bool,
    top_k: int,
    is_range: bool,
) -> str:
    membership = (
        f"; entered Top-{top_k}"
        if entered_top_k
        else f"; left Top-{top_k}"
        if left_top_k
        else ""
    )
    unit_delta = f"{adjustment:+.4%}" if is_range else f"{adjustment:+.6f}"
    if score_changed:
        return (
            f"Verified pre-cutoff event context adjusted forecast by {unit_delta} "
            f"(rank {market_rank} -> {final_rank}{membership})."
        )
    if verified_event:
        return (
            f"Verified pre-cutoff event context recorded with neutral net adjustment "
            f"(rank {market_rank} -> {final_rank}{membership})."
        )
    return (
        f"No verified pre-cutoff catalyst adjustment; retained market baseline M "
        f"(rank {market_rank} -> {final_rank}{membership})."
    )


def build_ranking_event_context(
    *,
    run_id: str,
    task: ScreeningTask,
    features: dict[str, FeatureRecord],
    volatility: dict[str, float],
    anomaly: dict[str, float],
    cards: list[ResearchCard],
    macro_context: MacroContext,
    company_evidence: list[EvidenceRecord],
    macro_evidence: list[MacroEvidenceRecord],
    exposures: dict[str, SymbolMacroExposure],
    ranking_config: RankingConfig,
    watchlist: list[WatchlistEntry],
) -> EventContextArtifact:
    """Build the deterministic three-layer Event-Context artifact for Head A."""

    evidence_by_id: dict[str, EvidenceRecord] = {
        item.evidence_id: item for item in (*company_evidence, *macro_evidence)
    }
    weights = ranking_config.final_weights
    market_weight = weights.volatility + weights.anomaly
    universe_raw_scores = {
        symbol: (weights.volatility * volatility[symbol] + weights.anomaly * anomaly[symbol])
        / market_weight
        for symbol in features
    }
    universe_order = sorted(
        universe_raw_scores,
        key=lambda sym: (-universe_raw_scores[sym], sym),
    )
    universe_ranks = {sym: idx for idx, sym in enumerate(universe_order, start=1)}

    card_by_symbol = {card.symbol: card for card in cards}
    candidate_raw_scores = {card.symbol: universe_raw_scores[card.symbol] for card in cards}
    calibrated_scores = calibrate_market_scores(
        candidate_raw_scores,
        (
            ranking_config.residual_model.market_score_calibration
            if ranking_config.residual_model.enabled
            else "none"
        ),
    )

    # Market baseline rank over the ranked candidate set (or full universe when no cards).
    ranked_pool = list(card_by_symbol) if card_by_symbol else list(universe_order)
    pool_market_scores = {
        sym: calibrated_scores.get(sym, universe_raw_scores[sym]) for sym in ranked_pool
    }
    market_order = sorted(
        ranked_pool,
        key=lambda sym: (-pool_market_scores[sym], sym),
    )
    market_ranks = {sym: idx for idx, sym in enumerate(market_order, start=1)}
    market_top_k = {
        sym
        for sym in market_order
        if pool_market_scores[sym] >= ranking_config.minimum_score
    }
    market_top_k = set(
        sorted(market_top_k, key=lambda sym: (market_ranks[sym], sym))[: task.top_k]
    )

    final_scores: dict[str, float] = {}
    company_residuals: dict[str, float] = {}
    macro_residuals: dict[str, float] = {}
    scoring_modes: dict[str, ScoringMode] = {}
    for sym in ranked_pool:
        card = card_by_symbol.get(sym)
        m_score = pool_market_scores[sym]
        if card is None:
            final_scores[sym] = m_score
            company_residuals[sym] = 0.0
            macro_residuals[sym] = 0.0
            scoring_modes[sym] = "market_only"
            continue
        det_pass = (
            card.deterministic_verification is not None
            and card.deterministic_verification.verdict == Verdict.PASS
        )
        sem_pass = (
            card.semantic_verification is not None
            and card.semantic_verification.verdict == Verdict.PASS
        )
        agent_pass = det_pass and sem_pass
        if ranking_config.residual_model.enabled:
            comp_res = signed_llm_residual(card, ranking_config)
            mode: ScoringMode = "learned_event_residual"
        elif agent_pass:
            comp_res = direct_verified_signed_residual(card, ranking_config)
            mode = "direct_verified_residual" if abs(comp_res) > 1e-12 else "market_only"
        else:
            comp_res = 0.0
            mode = "market_only"
        mac_res = macro_interaction_residual(card, ranking_config)
        total_res = comp_res + mac_res
        final_scores[sym] = min(1.0, max(0.0, m_score + total_res))
        company_residuals[sym] = comp_res
        macro_residuals[sym] = mac_res
        scoring_modes[sym] = mode

    final_order = sorted(
        ranked_pool,
        key=lambda sym: (-final_scores[sym], sym),
    )
    final_ranks = {sym: idx for idx, sym in enumerate(final_order, start=1)}
    watchlist_symbols = {entry.symbol for entry in watchlist}

    explanations_by_symbol: dict[str, SymbolEventExplanation] = {}
    for sym in final_order:
        card = card_by_symbol.get(sym)
        m_score = pool_market_scores[sym]
        f_score = final_scores[sym]
        comp_res = company_residuals[sym]
        mac_res = macro_residuals[sym]
        adj = f_score - m_score
        m_rank = market_ranks[sym]
        f_rank = final_ranks[sym]
        in_m_top = sym in market_top_k
        in_f_top = sym in watchlist_symbols

        baseline_layer = MarketBaselineLayer(
            symbol=sym,
            market_rank=m_rank,
            full_universe_market_rank=universe_ranks[sym],
            in_market_top_k=in_m_top,
            baseline_metric="market_score",
            market_score=m_score,
            volatility_component=volatility[sym],
            anomaly_component=anomaly[sym],
        )

        if card is None:
            context_layer = EventContextLayer(
                researched=False,
                verification_status="unresearched",
            )
            encoded_features: dict[str, float] = {}
        else:
            det = card.deterministic_verification
            sem = card.semantic_verification
            det_verdict = det.verdict.value if det is not None else None
            sem_verdict = sem.verdict.value if sem is not None else None
            verified = det_verdict == "PASS" and sem_verdict == "PASS"

            events_out = [
                CitedEventItem(
                    event_id=ev.event_id,
                    event_types=list(ev.event_types),
                    status=ev.status.value,
                    event_time=ev.scheduled_at or ev.released_at,
                    available_at=max(
                        (
                            evidence_by_id[eid].available_at
                            for eid in ev.evidence_ids
                            if eid in evidence_by_id
                        ),
                        default=None,
                    ),
                    before_cutoff=all(
                        eid in evidence_by_id
                        and evidence_by_id[eid].available_at <= task.decision_cutoff
                        for eid in ev.evidence_ids
                    ),
                    citations=[
                        _evidence_span_from_record(
                            evidence_by_id.get(eid),
                            eid,
                            task.decision_cutoff,
                        )
                        for eid in ev.evidence_ids
                    ],
                )
                for ev in card.events
            ]
            facts_out = [
                CitedFactItem(
                    text=claim.text,
                    feature_backed=bool(claim.feature_ids) and not claim.evidence_ids,
                    citations=[
                        _evidence_span_from_record(
                            evidence_by_id.get(eid),
                            eid,
                            task.decision_cutoff,
                        )
                        for eid in claim.evidence_ids
                    ],
                )
                for claim in card.claims
                if claim.claim_type == ClaimType.OBSERVED_FACT
            ]
            metrics_out: list[CitedMetricItem] = []
            if card.catalyst_assessment is not None:
                for metric in card.catalyst_assessment.metrics:
                    metrics_out.append(
                        CitedMetricItem(
                            name=metric.name,
                            value=metric.value,
                            unit=metric.unit,
                            period=metric.period,
                            kind=metric.kind,
                            citations=[
                                _evidence_span_from_record(
                                    evidence_by_id.get(cit.evidence_id),
                                    cit.evidence_id,
                                    task.decision_cutoff,
                                    chunk_id=cit.chunk_id,
                                    quote=cit.quote,
                                )
                                for cit in metric.citations
                            ],
                        )
                    )
            macro_items: list[CitedMacroItem] = []
            exposure_map = exposures[sym].exposures if sym in exposures else {}
            for assessment in macro_context.assessments:
                if assessment.target_session_relevance in {"medium", "high"}:
                    factor_exp = max(
                        (exposure_map.get(f, 0.0) for f in assessment.affected_risk_factors),
                        default=0.0,
                    )
                    if factor_exp > 0:
                        macro_items.append(
                            CitedMacroItem(
                                event_type=assessment.event_type,
                                target_session_relevance=assessment.target_session_relevance,
                                target_session_timing=assessment.target_session_timing,
                                surprise_direction=assessment.surprise_direction,
                                standardized_surprise=assessment.standardized_surprise,
                                affected_risk_factors=list(assessment.affected_risk_factors),
                                symbol_exposure=factor_exp,
                                citations=[
                                    _evidence_span_from_record(
                                        evidence_by_id.get(eid),
                                        eid,
                                        task.decision_cutoff,
                                    )
                                    for eid in assessment.evidence_ids
                                ],
                            )
                        )
            has_cited_catalyst = bool(
                events_out
                or facts_out
                or metrics_out
                or (
                    card.catalyst_assessment is not None
                    and card.catalyst_assessment.evidence_ids
                )
            )
            status_label: VerificationStatus = (
                "verified"
                if verified and has_cited_catalyst
                else "verified_no_catalyst"
                if verified
                else "rejected_or_abstained"
            )
            inferences_out: list[str] = []
            if card.catalyst_assessment is not None and verified and has_cited_catalyst:
                ca = card.catalyst_assessment
                inferences_out.append(
                    f"relevance={ca.target_session_relevance}, "
                    f"materiality={ca.materiality}, "
                    f"expectedness={ca.expectedness}, "
                    f"impact_bucket={ca.expected_abs_impact_bucket}, "
                    f"signed_residual_bucket={ca.signed_residual_bucket}"
                )
            context_layer = EventContextLayer(
                researched=True,
                verification_status=status_label,
                deterministic_verdict=det_verdict,
                semantic_verdict=sem_verdict,
                supporting_card_ids=[f"card_{sym}"] if verified and has_cited_catalyst else [],
                events=events_out,
                observed_facts=facts_out,
                extracted_metrics=metrics_out,
                range_mechanism=list(card.prediction.rationale),
                inferences=inferences_out,
                counterevidence=list(card.prediction.counterarguments),
                uncertainty=list(card.prediction.uncertainty),
                macro_events=macro_items,
            )
            encoded_features = llm_residual_features(card) if verified else {}

        score_changed = abs(adj) > 1e-12
        entered = (not in_m_top) and in_f_top
        left = in_m_top and (not in_f_top)
        impact_layer = RankingImpactLayer(
            scoring_mode=scoring_modes[sym],
            agent_adjustment=adj,
            relative_adjustment=(adj / m_score) if m_score > 1e-12 else None,
            company_residual=comp_res,
            macro_residual=mac_res,
            structured_event_features=encoded_features,
            final_value=f_score,
            final_rank=f_rank,
            rank_delta=m_rank - f_rank,
            in_final_top_k=in_f_top,
            entered_top_k=entered,
            left_top_k=left,
            top_k_membership_changed=entered or left,
            score_changed=score_changed,
            impact_summary=_impact_summary(
                verified_event=context_layer.verification_status == "verified",
                score_changed=score_changed,
                adjustment=adj,
                market_rank=m_rank,
                final_rank=f_rank,
                entered_top_k=entered,
                left_top_k=left,
                top_k=task.top_k,
                is_range=False,
            ),
        )
        explanations_by_symbol[sym] = SymbolEventExplanation(
            symbol=sym,
            market_baseline=baseline_layer,
            event_context=context_layer,
            ranking_impact=impact_layer,
        )

    # Also append non-candidate universe symbols (if screening narrowed the pool)
    next_rank = len(final_order) + 1
    for sym in universe_order:
        if sym in explanations_by_symbol:
            continue
        m_score = universe_raw_scores[sym]
        u_rank = universe_ranks[sym]
        explanations_by_symbol[sym] = SymbolEventExplanation(
            symbol=sym,
            market_baseline=MarketBaselineLayer(
                symbol=sym,
                market_rank=next_rank,
                full_universe_market_rank=u_rank,
                in_market_top_k=False,
                baseline_metric="market_score",
                market_score=m_score,
                volatility_component=volatility[sym],
                anomaly_component=anomaly[sym],
            ),
            event_context=EventContextLayer(
                researched=False,
                verification_status="unresearched",
            ),
            ranking_impact=RankingImpactLayer(
                scoring_mode="market_only",
                agent_adjustment=0.0,
                relative_adjustment=0.0,
                company_residual=0.0,
                macro_residual=0.0,
                structured_event_features={},
                final_value=m_score,
                final_rank=next_rank,
                rank_delta=0,
                in_final_top_k=False,
                entered_top_k=False,
                left_top_k=False,
                top_k_membership_changed=False,
                score_changed=False,
                impact_summary=(
                    f"Outside deep-research candidate pool; retained market baseline M "
                    f"(universe rank {u_rank})."
                ),
            ),
        )
        next_rank += 1

    top_k_list = [explanations_by_symbol[entry.symbol] for entry in watchlist]
    all_list = [explanations_by_symbol[sym] for sym in final_order] + [
        explanations_by_symbol[sym] for sym in universe_order if sym not in final_ranks
    ]
    summary = audit_event_context_list(
        all_list,
        decision_cutoff=task.decision_cutoff,
        watchlist_symbols=[entry.symbol for entry in watchlist],
        evidence_by_id=evidence_by_id,
    )
    return EventContextArtifact(
        workflow="ranking_head_a",
        run_id=run_id,
        target_session=task.target_session,
        decision_cutoff=task.decision_cutoff,
        top_k=task.top_k,
        summary=summary,
        top_k_explanations=top_k_list,
        all_symbol_explanations=all_list,
    )


def _unredact_aliases(text: str, reverse_aliases: dict[str, str]) -> str:
    result = text
    for alias in sorted(reverse_aliases, key=len, reverse=True):
        result = re.sub(rf"\b{re.escape(alias)}\b", reverse_aliases[alias], result)
    return result


def build_adaptive_event_context(
    *,
    run_id: str,
    task: ScreeningTask,
    output_rows: list[dict[str, Any]],
    watchlist: list[dict[str, Any]],
    researched_symbols: set[str],
    accepted_cards: list[Any],
    rejected_cards: list[Any],
    reverse_aliases: dict[str, str],
    evidence_map: dict[str, EvidenceRecord],
    documents: dict[str, str] | None = None,
) -> EventContextArtifact:
    """Build the deterministic three-layer Event-Context artifact for Head B."""

    symbol_to_alias = {sym: alias for alias, sym in reverse_aliases.items()}
    market_order = sorted(
        output_rows,
        key=lambda row: (-float(row["baseline_range"]), str(row["symbol"])),
    )
    market_ranks = {str(row["symbol"]): idx for idx, row in enumerate(market_order, start=1)}
    market_top_k = {str(row["symbol"]) for row in market_order[: task.top_k]}

    final_order = sorted(
        output_rows,
        key=lambda row: (-float(row["predicted_range"]), str(row["symbol"])),
    )
    final_ranks = {str(row["symbol"]): idx for idx, row in enumerate(final_order, start=1)}
    watchlist_symbols = [str(row["symbol"]) for row in watchlist]
    watchlist_set = set(watchlist_symbols)

    accepted_by_id = {
        card.card_id: card
        for card in accepted_cards
        if getattr(card, "status", "accepted") == "accepted"
    }
    accepted_by_alias: dict[str, list[Any]] = {}
    for card in accepted_by_id.values():
        for alias in card.symbols:
            accepted_by_alias.setdefault(alias, []).append(card)
    rejected_by_alias: dict[str, list[Any]] = {}
    for card in rejected_cards:
        for alias in card.symbols:
            rejected_by_alias.setdefault(alias, []).append(card)

    private_evidence_by_id = {rec.evidence_id: rec for rec in evidence_map.values()}
    all_explanations: list[SymbolEventExplanation] = []
    for row in final_order:
        sym = str(row["symbol"])
        base_range = float(row["baseline_range"])
        pred_range = float(row["predicted_range"])
        adj = pred_range - base_range
        m_rank = market_ranks[sym]
        f_rank = final_ranks[sym]
        in_m_top = sym in market_top_k
        in_f_top = sym in watchlist_set

        baseline_layer = MarketBaselineLayer(
            symbol=sym,
            market_rank=m_rank,
            full_universe_market_rank=m_rank,
            in_market_top_k=in_m_top,
            baseline_metric="baseline_range",
            baseline_range=base_range,
        )

        alias = symbol_to_alias.get(sym)
        cited_ids = list(row.get("supporting_card_ids") or [])
        cited_cards = [accepted_by_id[cid] for cid in cited_ids if cid in accepted_by_id]
        if not cited_cards and alias is not None:
            cited_cards = accepted_by_alias.get(alias, [])

        if sym not in researched_symbols or alias is None:
            context_layer = EventContextLayer(
                researched=False,
                verification_status="unresearched",
            )
            structured_features: dict[str, float] = {}
        elif cited_cards:
            events_out: list[CitedEventItem] = []
            facts_out: list[CitedFactItem] = []
            mechanisms: list[str] = [
                _unredact_aliases(str(text), reverse_aliases)
                for text in (row.get("rationale") or [])
            ]
            inferences_out: list[str] = []
            counter_out: list[str] = []
            uncertainty_out: list[str] = []
            for card in cited_cards:
                spans_out: list[CitedSourceSpan] = []
                for span in card.source_spans:
                    rec = evidence_map.get(span.evidence_id)
                    spans_out.append(
                        CitedSourceSpan(
                            evidence_id=rec.evidence_id if rec is not None else span.evidence_id,
                            opaque_evidence_id=span.evidence_id,
                            source_type=rec.source_type if rec is not None else "unknown",
                            title=rec.title if rec is not None else "",
                            published_at=rec.published_at if rec is not None else None,
                            available_at=rec.available_at if rec is not None else card.available_at,
                            before_cutoff=(
                                rec.available_at <= task.decision_cutoff
                                if rec is not None
                                else card.available_at <= task.decision_cutoff
                            ),
                            start=span.start,
                            end=span.end,
                            quote=span.quote,
                        )
                    )
                events_out.append(
                    CitedEventItem(
                        event_id=card.event_id,
                        event_types=[card.event_type],
                        status="released_before_cutoff",
                        event_time=card.event_time,
                        available_at=card.available_at,
                        before_cutoff=card.available_at <= task.decision_cutoff,
                        citations=spans_out,
                    )
                )
                for obs in card.observations:
                    facts_out.append(
                        CitedFactItem(
                            text=_unredact_aliases(obs, reverse_aliases),
                            feature_backed=False,
                            citations=spans_out,
                        )
                    )
                mech = _unredact_aliases(card.range_mechanism, reverse_aliases)
                if mech not in mechanisms:
                    mechanisms.append(mech)
                inferences_out.extend(
                    _unredact_aliases(inf, reverse_aliases) for inf in card.inferences
                )
                counter_out.extend(
                    _unredact_aliases(ce, reverse_aliases) for ce in card.counterevidence
                )
                uncertainty_out.extend(
                    _unredact_aliases(mi, reverse_aliases) for mi in card.missing_information
                )
            context_layer = EventContextLayer(
                researched=True,
                verification_status="verified",
                deterministic_verdict="PASS",
                semantic_verdict="PASS",
                supporting_card_ids=(
                    cited_ids if cited_ids else [c.card_id for c in cited_cards]
                ),
                events=events_out,
                observed_facts=facts_out,
                range_mechanism=mechanisms,
                inferences=inferences_out,
                counterevidence=counter_out,
                uncertainty=uncertainty_out,
            )
            structured_features = {
                "accepted_card_count": float(len(cited_cards)),
                "cited_span_count": float(sum(len(c.source_spans) for c in cited_cards)),
                "forecast_revision_count": float(row.get("revision", 0)),
            }
        else:
            has_rejected = bool(rejected_by_alias.get(alias))
            context_layer = EventContextLayer(
                researched=True,
                verification_status=(
                    "rejected_or_abstained" if has_rejected else "verified_no_catalyst"
                ),
                deterministic_verdict="REJECTED" if has_rejected else "PASS",
                semantic_verdict="REJECTED" if has_rejected else "PASS",
                range_mechanism=[
                    _unredact_aliases(str(text), reverse_aliases)
                    for text in (row.get("rationale") or [])
                ],
            )
            structured_features = {}

        score_changed = abs(adj) > 1e-12
        entered = (not in_m_top) and in_f_top
        left = in_m_top and (not in_f_top)
        impact_layer = RankingImpactLayer(
            scoring_mode="adaptive_range_revision" if score_changed else "market_only",
            agent_adjustment=adj,
            relative_adjustment=(adj / base_range) if base_range > 1e-12 else None,
            structured_event_features=structured_features,
            final_value=pred_range,
            final_rank=f_rank,
            rank_delta=m_rank - f_rank,
            in_final_top_k=in_f_top,
            entered_top_k=entered,
            left_top_k=left,
            top_k_membership_changed=entered or left,
            score_changed=score_changed,
            impact_summary=_impact_summary(
                verified_event=context_layer.verification_status == "verified",
                score_changed=score_changed,
                adjustment=adj,
                market_rank=m_rank,
                final_rank=f_rank,
                entered_top_k=entered,
                left_top_k=left,
                top_k=task.top_k,
                is_range=True,
            ),
        )
        all_explanations.append(
            SymbolEventExplanation(
                symbol=sym,
                market_baseline=baseline_layer,
                event_context=context_layer,
                ranking_impact=impact_layer,
            )
        )

    by_sym = {item.symbol: item for item in all_explanations}
    top_k_list = [by_sym[sym] for sym in watchlist_symbols if sym in by_sym]
    summary = audit_event_context_list(
        all_explanations,
        decision_cutoff=task.decision_cutoff,
        watchlist_symbols=watchlist_symbols,
        evidence_by_id=private_evidence_by_id,
        opaque_documents=documents,
    )
    return EventContextArtifact(
        workflow="adaptive_range_v1",
        run_id=run_id,
        target_session=task.target_session,
        decision_cutoff=task.decision_cutoff,
        top_k=task.top_k,
        summary=summary,
        top_k_explanations=top_k_list,
        all_symbol_explanations=all_explanations,
    )


def audit_event_context_list(
    explanations: list[SymbolEventExplanation],
    *,
    decision_cutoff: datetime,
    watchlist_symbols: list[str],
    evidence_by_id: dict[str, EvidenceRecord] | None = None,
    opaque_documents: dict[str, str] | None = None,
) -> EventContextAuditSummary:
    """Deterministically score RQ1 traceability, time-boundary, and faithfulness."""

    total_symbols = len(explanations)
    researched = [e for e in explanations if e.event_context.researched]
    verified = [e for e in explanations if e.event_context.verification_status == "verified"]
    adjusted = [e for e in explanations if e.ranking_impact.score_changed]
    unverified = [e for e in explanations if e.event_context.verification_status != "verified"]

    entered = sorted(e.symbol for e in explanations if e.ranking_impact.entered_top_k)
    left = sorted(e.symbol for e in explanations if e.ranking_impact.left_top_k)
    top_k_changed = sum(e.ranking_impact.top_k_membership_changed for e in explanations)

    # 1. Citation grounding & quote exactness across verified contexts
    total_items = 0
    grounded_items = 0
    quote_checks = 0
    quote_matches = 0
    time_checks = 0
    time_compliant = 0

    for exp in explanations:
        ctx = exp.event_context
        for ev in ctx.events:
            if ev.available_at is not None:
                time_checks += 1
                time_compliant += ev.available_at <= decision_cutoff and ev.before_cutoff
            for cit in ev.citations:
                time_checks += 1
                rec = (
                    evidence_by_id.get(cit.evidence_id)
                    if evidence_by_id is not None
                    else None
                )
                rec_ok = (
                    rec.available_at <= decision_cutoff
                    if rec is not None
                    else cit.before_cutoff
                )
                time_compliant += bool(
                    cit.before_cutoff
                    and rec_ok
                    and (cit.available_at is None or cit.available_at <= decision_cutoff)
                )
        if ctx.verification_status == "verified":
            for fact in ctx.observed_facts:
                total_items += 1
                if fact.feature_backed:
                    grounded_items += 1
                    continue
                valid_cits = [
                    cit
                    for cit in fact.citations
                    if bool(cit.quote.strip())
                    and (evidence_by_id is None or cit.evidence_id in evidence_by_id)
                ]
                if valid_cits:
                    grounded_items += 1
                for cit in fact.citations:
                    checked, matched = _check_quote_match(cit, evidence_by_id, opaque_documents)
                    quote_checks += checked
                    quote_matches += matched
            for metric in ctx.extracted_metrics:
                total_items += 1
                valid_cits = [
                    cit
                    for cit in metric.citations
                    if bool(cit.quote.strip())
                    and (evidence_by_id is None or cit.evidence_id in evidence_by_id)
                ]
                if valid_cits:
                    grounded_items += 1
                for cit in metric.citations:
                    checked, matched = _check_quote_match(cit, evidence_by_id, opaque_documents)
                    quote_checks += checked
                    quote_matches += matched

    citation_grounding_rate = (grounded_items / total_items) if total_items else None
    quote_exact_match_rate = (quote_matches / quote_checks) if quote_checks else None
    time_compliance_rate = (time_compliant / time_checks) if time_checks else 1.0

    # 2. Adjustment citation coverage: non-zero adjustments need verified pre-cutoff citations
    adj_covered = 0
    for exp in adjusted:
        ctx = exp.event_context
        all_cits = [
            cit
            for group in (
                [c for ev in ctx.events for c in ev.citations],
                [c for f in ctx.observed_facts for c in f.citations],
                [c for m in ctx.extracted_metrics for c in m.citations],
            )
            for cit in group
        ]
        if (
            ctx.verification_status == "verified"
            and bool(all_cits)
            and all(c.before_cutoff for c in all_cits)
        ):
            adj_covered += 1
    adjustment_citation_coverage_rate = (adj_covered / len(adjusted)) if adjusted else None

    # 3. Fail-closed faithfulness: unverified/abstained/unresearched symbols must have 0 adjustment
    fail_closed_ok = sum(not exp.ranking_impact.score_changed for exp in unverified)
    fail_closed_rate = (fail_closed_ok / len(unverified)) if unverified else None

    # 4. Rank & arithmetic impact consistency against published watchlist
    consistent_count = 0
    watchlist_set = set(watchlist_symbols)
    in_top_sorted = [
        exp.symbol
        for exp in sorted(
            explanations,
            key=lambda item: (item.ranking_impact.final_rank, item.symbol),
        )
        if exp.ranking_impact.in_final_top_k
    ]
    watchlist_order_ok = in_top_sorted == watchlist_symbols
    for exp in explanations:
        base = exp.market_baseline
        imp = exp.ranking_impact
        base_val = (
            base.market_score
            if base.baseline_metric == "market_score"
            else base.baseline_range
        )
        expected_final = (
            min(1.0, max(0.0, float(base_val) + imp.agent_adjustment))
            if base.baseline_metric == "market_score"
            else float(base_val) + imp.agent_adjustment
        )
        arith_ok = base_val is not None and abs(imp.final_value - expected_final) <= 1e-9
        rank_ok = imp.rank_delta == (base.market_rank - imp.final_rank)
        top_k_ok = imp.in_final_top_k == (exp.symbol in watchlist_set) and watchlist_order_ok
        consistent_count += bool(arith_ok and rank_ok and top_k_ok)
    rank_consistency_rate = consistent_count / total_symbols if total_symbols else 1.0

    all_passed = (
        time_compliance_rate == 1.0
        and rank_consistency_rate == 1.0
        and (citation_grounding_rate is None or citation_grounding_rate == 1.0)
        and (quote_exact_match_rate is None or quote_exact_match_rate == 1.0)
        and (
            adjustment_citation_coverage_rate is None
            or adjustment_citation_coverage_rate == 1.0
        )
        and fail_closed_rate in (None, 1.0)
    )
    return EventContextAuditSummary(
        total_symbols=total_symbols,
        researched_symbols=len(researched),
        verified_event_symbols=len(verified),
        adjusted_symbols=len(adjusted),
        top_k_changed_symbols=top_k_changed,
        entered_top_k_symbols=entered,
        left_top_k_symbols=left,
        grounded_fact_and_metric_count=grounded_items,
        total_fact_and_metric_count=total_items,
        citation_grounding_rate=citation_grounding_rate,
        quote_exact_match_rate=quote_exact_match_rate,
        time_boundary_compliance_rate=time_compliance_rate,
        adjustment_citation_coverage_rate=adjustment_citation_coverage_rate,
        fail_closed_faithfulness_rate=fail_closed_rate,
        rank_impact_consistency_rate=rank_consistency_rate,
        all_rq1_checks_passed=all_passed,
    )


def _check_quote_match(
    cit: CitedSourceSpan,
    evidence_by_id: dict[str, EvidenceRecord] | None,
    opaque_documents: dict[str, str] | None,
) -> tuple[int, int]:
    if opaque_documents is not None and cit.opaque_evidence_id in opaque_documents:
        doc = opaque_documents[cit.opaque_evidence_id]
        if cit.start is not None and cit.end is not None and 0 <= cit.start < cit.end <= len(doc):
            return 1, int(doc[cit.start : cit.end] == cit.quote)
    if evidence_by_id is not None and cit.evidence_id in evidence_by_id:
        rec = evidence_by_id[cit.evidence_id]
        if rec.document_text is not None and cit.chunk_id is not None:
            chunk = next((c for c in rec.chunks if c.chunk_id == cit.chunk_id), None)
            if chunk is not None:
                passage = rec.document_text[chunk.start_char : chunk.end_char]
                return 1, int(_normalize_ws(cit.quote) in _normalize_ws(passage))
            return 1, 0
        if cit.quote:
            haystack = f"{rec.title}\n{rec.excerpt}\n{rec.document_text or ''}"
            return 1, int(_normalize_ws(cit.quote) in _normalize_ws(haystack))
    return 0, 0


def audit_event_context_artifact(
    artifact: EventContextArtifact,
    *,
    watchlist_symbols: list[str] | None = None,
    evidence_by_id: dict[str, EvidenceRecord] | None = None,
    opaque_documents: dict[str, str] | None = None,
) -> EventContextAuditSummary:
    """Re-verify an EventContextArtifact independently from its stored summary."""

    expected_watchlist = (
        watchlist_symbols
        if watchlist_symbols is not None
        else [item.symbol for item in artifact.top_k_explanations]
    )
    return audit_event_context_list(
        artifact.all_symbol_explanations,
        decision_cutoff=artifact.decision_cutoff,
        watchlist_symbols=expected_watchlist,
        evidence_by_id=evidence_by_id,
        opaque_documents=opaque_documents,
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_or_build_event_context(run_dir: str | Path) -> EventContextArtifact:
    """Load published ``event_context.json`` or deterministically build it from a run."""

    run_path = Path(run_dir)
    stored_path = run_path / "event_context.json"
    if stored_path.is_file():
        return EventContextArtifact.model_validate(json.loads(stored_path.read_text()))

    from financial_strategy.adaptive.config import is_adaptive_config

    task = ScreeningTask.model_validate(json.loads((run_path / "task.json").read_text()))
    if is_adaptive_config(run_path / "config.yaml"):
        from financial_strategy.adaptive.models import InfoCard

        predictions = json.loads((run_path / "range_predictions.json").read_text())
        watchlist = json.loads((run_path / "watchlist.json").read_text())
        screening = json.loads((run_path / "research_screening.json").read_text())
        accepted = [
            InfoCard.model_validate(item)
            for item in json.loads((run_path / "research_cards.json").read_text())
        ]
        rejected = [
            InfoCard.model_validate(item)
            for item in json.loads((run_path / "rejected_cards.json").read_text())
        ]
        private_map = json.loads((run_path / "private_mapping.json").read_text())
        company_ev = {
            row["evidence_id"]: EvidenceRecord.model_validate(row)
            for row in _read_jsonl(run_path / "snapshot/company_evidence.jsonl")
        }
        macro_ev = {
            row["evidence_id"]: MacroEvidenceRecord.model_validate(row)
            for row in _read_jsonl(run_path / "snapshot/macro_evidence.jsonl")
        }
        all_ev = {**company_ev, **macro_ev}
        evidence_map = {
            opaque_id: all_ev[meta["evidence_id"]]
            for opaque_id, meta in private_map.get("sources", {}).items()
            if meta.get("evidence_id") in all_ev
        }
        return build_adaptive_event_context(
            run_id=run_path.name,
            task=task,
            output_rows=predictions,
            watchlist=watchlist,
            researched_symbols=set(screening.get("candidate_symbols", [])),
            accepted_cards=accepted,
            rejected_cards=rejected,
            reverse_aliases=private_map.get("companies", {}),
            evidence_map=evidence_map,
        )

    config = load_mvp_config(run_path / "config.yaml")
    features = {
        row["symbol"]: FeatureRecord.model_validate(row)
        for row in pl.read_parquet(run_path / "features.parquet").to_dicts()
    }
    volatility, anomaly = market_components(features, config.ranking)
    documents_path = run_path / "snapshot/evidence_documents.json"
    docs = json.loads(documents_path.read_text()) if documents_path.is_file() else {}
    company_records = [
        EvidenceRecord.model_validate(row).model_copy(
            update={"document_text": docs.get(row["evidence_id"])}
        )
        for row in _read_jsonl(run_path / "snapshot/company_evidence.jsonl")
    ]
    macro_records = [
        MacroEvidenceRecord.model_validate(row).model_copy(
            update={"document_text": docs.get(row["evidence_id"])}
        )
        for row in _read_jsonl(run_path / "snapshot/macro_evidence.jsonl")
    ]
    cards = [
        ResearchCard.model_validate(row)
        for row in json.loads((run_path / "research_cards.json").read_text())
    ]
    macro_context = MacroContext.model_validate(
        json.loads((run_path / "macro_context.json").read_text())
    )
    exposures = {
        row["symbol"]: SymbolMacroExposure.model_validate(row)
        for row in json.loads((run_path / "snapshot/exposures.json").read_text())
    }
    watchlist = [
        WatchlistEntry.model_validate(row)
        for row in json.loads((run_path / "watchlist.json").read_text())
    ]
    return build_ranking_event_context(
        run_id=run_path.name,
        task=task,
        features=features,
        volatility=volatility,
        anomaly=anomaly,
        cards=cards,
        macro_context=macro_context,
        company_evidence=company_records,
        macro_evidence=macro_records,
        exposures=exposures,
        ranking_config=config.ranking,
        watchlist=watchlist,
    )
