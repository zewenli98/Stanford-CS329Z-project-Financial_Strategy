"""End-to-end and unit tests for RQ1 (Event-Context Layer)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from financial_strategy.adaptive.config import load_adaptive_config
from financial_strategy.adaptive.replay import replay_adaptive
from financial_strategy.adaptive.service import run_adaptive
from financial_strategy.audit.replay import replay_run
from financial_strategy.audit.writer import verify_manifest
from financial_strategy.cli import app
from financial_strategy.config import load_mvp_config
from financial_strategy.explanation import (
    audit_event_context_artifact,
    build_ranking_event_context,
    load_or_build_event_context,
)
from financial_strategy.ranking.ranker import rank_cards
from financial_strategy.schemas import (
    CatalystAssessment,
    Claim,
    Eligibility,
    EventRecord,
    EvidenceChunk,
    EvidenceCitation,
    EvidenceRecord,
    ExtractedMetric,
    FeatureRecord,
    MacroContext,
    Prediction,
    ResearchCard,
    ScreeningTask,
    SymbolMacroExposure,
    VerificationIssue,
    VerificationReport,
)
from financial_strategy.service import run_screening

ROOT = Path(__file__).resolve().parents[1]
RUNNER = CliRunner()


def _make_feature(symbol: str, vol: float = 0.02) -> FeatureRecord:
    return FeatureRecord(
        feature_id=f"feat_{symbol}",
        symbol=symbol,
        snapshot_id="snap_1",
        formula_version="v2",
        median_abs_oc_return_20d=vol,
        realized_volatility_20d=vol,
        return_5d=0.01,
        previous_session_relative_volume=1.1,
        distance_to_ma20=0.01,
        input_columns=["open", "high", "low", "close", "volume"],
        input_sessions=[date(2026, 10, 13)],
    )


def _make_evidence(
    symbol: str, evidence_id: str, text: str, available_at: datetime
) -> EvidenceRecord:
    digest = hashlib.sha256(text.encode()).hexdigest()
    return EvidenceRecord(
        evidence_id=evidence_id,
        scope="company",
        symbol=symbol,
        source_type="sec_filing",
        source_name="SEC",
        title=f"{symbol} 8-K Guidance Update",
        excerpt=text,
        published_at=available_at - timedelta(minutes=2),
        first_seen_at=available_at - timedelta(minutes=1),
        retrieved_at=available_at,
        available_at=available_at,
        content_hash=digest,
        snapshot_id="snap_1",
        timestamp_confidence="high",
        event_types=["earnings", "guidance"],
        event_status="released_before_cutoff",
        chunks=[
            EvidenceChunk(
                chunk_id=f"{evidence_id}_c0",
                start_char=0,
                end_char=len(text),
                content_hash=digest,
            )
        ],
        document_text=text,
    )


def test_rq1_ranking_event_context_three_layers_and_top_k_transition() -> None:
    config = load_mvp_config(ROOT / "configs/screening_2026-10-14.yaml")
    ranking = config.ranking.model_copy(update={"minimum_score": 0.0})
    cutoff = datetime(2026, 10, 14, 13, 0, tzinfo=UTC)
    task = ScreeningTask(
        task_id="task_rq1",
        universe_snapshot_id="u1",
        decision_cutoff=cutoff,
        target_session=date(2026, 10, 14),
        top_k=2,
        price_lookback_sessions=60,
        news_lookback_days=7,
        max_revision_rounds=2,
    )
    symbols = ("AAA", "BBB", "PROMO", "UNVERIFIED")
    features = {sym: _make_feature(sym) for sym in symbols}
    volatility = {"AAA": 0.80, "BBB": 0.60, "PROMO": 0.55, "UNVERIFIED": 0.50}
    anomaly = {"AAA": 0.80, "BBB": 0.60, "PROMO": 0.55, "UNVERIFIED": 0.50}

    quote = "Q4 revenue was 520.0 USD million vs consensus of 400.0 USD million."
    ev_promo = _make_evidence("PROMO", "ev_promo", quote, cutoff - timedelta(hours=1))
    ev_unv = _make_evidence("UNVERIFIED", "ev_unv", quote, cutoff - timedelta(hours=1))

    promo_card = ResearchCard(
        symbol="PROMO",
        task_id=task.task_id,
        decision_cutoff=cutoff,
        target_session=task.target_session,
        features=features["PROMO"],
        events=[
            EventRecord(
                event_id="event_000",
                event_types=["earnings", "guidance"],
                status="released_before_cutoff",
                released_at=cutoff - timedelta(hours=1),
                confidence="high",
                evidence_ids=["ev_promo"],
                sessions_ago=0,
            )
        ],
        claims=[
            Claim(
                claim_id="c1",
                text="PROMO reported Q4 revenue above consensus before market open.",
                claim_type="observed_fact",
                evidence_ids=["ev_promo"],
            )
        ],
        catalyst_assessment=CatalystAssessment(
            target_session_relevance="high",
            novelty="high",
            materiality="high",
            expectedness="surprising",
            expected_abs_impact_bucket="over_5pct",
            evidence_ids=["ev_promo"],
            surprise_direction="positive",
            target_session_timing="before_open",
            signed_residual_bucket="strong_promote",
            metrics=[
                ExtractedMetric(
                    name="revenue",
                    value=520.0,
                    unit="USD million",
                    period="Q4",
                    kind="reported",
                    citations=[
                        EvidenceCitation(
                            evidence_id="ev_promo",
                            chunk_id="ev_promo_c0",
                            quote=quote,
                        )
                    ],
                ),
                ExtractedMetric(
                    name="revenue consensus",
                    value=400.0,
                    unit="USD million",
                    period="Q4",
                    kind="consensus",
                    citations=[
                        EvidenceCitation(
                            evidence_id="ev_promo",
                            chunk_id="ev_promo_c0",
                            quote=quote,
                        )
                    ],
                ),
            ],
        ),
        prediction=Prediction(
            rationale=["Large pre-open revenue surprise increases price discovery range."],
            counterarguments=["Sector liquidity is deep."],
            uncertainty=["Direction after open remains uncertain."],
        ),
        deterministic_verification=VerificationReport(verdict="PASS"),
        semantic_verification=VerificationReport(verdict="PASS"),
        eligibility=Eligibility(eligible=True),
    )

    unverified_card = promo_card.model_copy(
        deep=True,
        update={
            "symbol": "UNVERIFIED",
            "features": features["UNVERIFIED"],
            "semantic_verification": VerificationReport(
                verdict="REVISE",
                issues=[
                    VerificationIssue(
                        code="MISSING_EVIDENCE",
                        severity="blocking",
                        field="claims.c1",
                        required_action="retrieve_primary_source",
                    )
                ],
            ),
            "eligibility": Eligibility(eligible=False, abstain_reasons=["MISSING_EVIDENCE"]),
        },
    )
    plain_cards = [
        ResearchCard(
            symbol=sym,
            task_id=task.task_id,
            decision_cutoff=cutoff,
            target_session=task.target_session,
            features=features[sym],
            deterministic_verification=VerificationReport(verdict="PASS"),
            semantic_verification=VerificationReport(verdict="PASS"),
            eligibility=Eligibility(eligible=True),
        )
        for sym in ("AAA", "BBB")
    ]
    cards = [*plain_cards, promo_card, unverified_card]
    exposures = {
        sym: SymbolMacroExposure(
            symbol=sym,
            sector="technology",
            exposure_method="sector_heuristic_v1",
            template_version="v1",
            exposures={},
        )
        for sym in symbols
    }
    macro = MacroContext(task_id=task.task_id, events=[], evidence_ids=[])
    watchlist = rank_cards(cards, volatility, anomaly, macro, exposures, ranking, task.top_k)
    assert [entry.symbol for entry in watchlist] == ["AAA", "PROMO"]

    artifact = build_ranking_event_context(
        run_id="run_rq1",
        task=task,
        features=features,
        volatility=volatility,
        anomaly=anomaly,
        cards=cards,
        macro_context=macro,
        company_evidence=[ev_promo, ev_unv],
        macro_evidence=[],
        exposures=exposures,
        ranking_config=ranking,
        watchlist=watchlist,
    )
    assert artifact.summary.all_rq1_checks_passed is True
    assert artifact.summary.citation_grounding_rate == 1.0
    assert artifact.summary.quote_exact_match_rate == 1.0
    assert artifact.summary.time_boundary_compliance_rate == 1.0
    assert artifact.summary.adjustment_citation_coverage_rate == 1.0
    assert artifact.summary.fail_closed_faithfulness_rate == 1.0
    assert artifact.summary.rank_impact_consistency_rate == 1.0
    assert artifact.summary.entered_top_k_symbols == ["PROMO"]
    assert artifact.summary.left_top_k_symbols == ["BBB"]

    by_symbol = {exp.symbol: exp for exp in artifact.all_symbol_explanations}
    promo_exp = by_symbol["PROMO"]
    assert promo_exp.market_baseline.market_rank == 3
    assert promo_exp.ranking_impact.final_rank == 2
    assert promo_exp.ranking_impact.rank_delta == 1
    assert promo_exp.ranking_impact.entered_top_k is True
    assert promo_exp.ranking_impact.agent_adjustment == pytest.approx(0.15)
    assert promo_exp.ranking_impact.structured_event_features["has_numeric_surprise"] == 1.0
    assert promo_exp.event_context.observed_facts[0].citations[0].before_cutoff is True

    unv_exp = by_symbol["UNVERIFIED"]
    assert unv_exp.event_context.verification_status == "rejected_or_abstained"
    assert unv_exp.ranking_impact.agent_adjustment == 0.0
    assert unv_exp.ranking_impact.score_changed is False


def test_rq1_audit_catches_time_leakage_uncited_adjustment_and_rank_tampering() -> None:
    config = load_mvp_config(ROOT / "configs/screening_2026-10-14.yaml")
    cutoff = datetime(2026, 10, 14, 13, 0, tzinfo=UTC)
    task = ScreeningTask(
        task_id="t",
        universe_snapshot_id="u",
        decision_cutoff=cutoff,
        target_session=date(2026, 10, 14),
        top_k=1,
        price_lookback_sessions=60,
        news_lookback_days=7,
        max_revision_rounds=2,
    )
    features = {"AAA": _make_feature("AAA")}
    ev = _make_evidence("AAA", "ev1", "Revenue was 10.0.", cutoff - timedelta(minutes=10))
    card = ResearchCard(
        symbol="AAA",
        task_id="t",
        decision_cutoff=cutoff,
        target_session=task.target_session,
        features=features["AAA"],
        deterministic_verification=VerificationReport(verdict="PASS"),
        semantic_verification=VerificationReport(verdict="PASS"),
        eligibility=Eligibility(eligible=True),
    )
    exposures = {
        "AAA": SymbolMacroExposure(
            symbol="AAA",
            sector="technology",
            exposure_method="sector_heuristic_v1",
            template_version="v1",
            exposures={},
        )
    }
    macro = MacroContext(task_id="t", events=[], evidence_ids=[])
    watchlist = rank_cards([card], {"AAA": 0.7}, {"AAA": 0.7}, macro, exposures, config.ranking, 1)
    clean = build_ranking_event_context(
        run_id="r",
        task=task,
        features=features,
        volatility={"AAA": 0.7},
        anomaly={"AAA": 0.7},
        cards=[card],
        macro_context=macro,
        company_evidence=[ev],
        macro_evidence=[],
        exposures=exposures,
        ranking_config=config.ranking,
        watchlist=watchlist,
    )
    assert audit_event_context_artifact(clean).all_rq1_checks_passed is True

    # 1. Tamper with unverified adjustment (phantom rank boost without verified event)
    uncited = clean.model_copy(deep=True)
    uncited.all_symbol_explanations[0].ranking_impact.agent_adjustment = 0.05
    uncited.all_symbol_explanations[0].ranking_impact.final_value += 0.05
    uncited.all_symbol_explanations[0].ranking_impact.score_changed = True
    uncited_summary = audit_event_context_artifact(uncited)
    assert uncited_summary.fail_closed_faithfulness_rate == 0.0
    assert uncited_summary.adjustment_citation_coverage_rate == 0.0
    assert uncited_summary.all_rq1_checks_passed is False

    # 2. Tamper with post-cutoff event timestamp
    leaked = clean.model_copy(deep=True)
    from financial_strategy.explanation import CitedEventItem

    leaked.all_symbol_explanations[0].event_context.events.append(
        CitedEventItem(
            event_id="future_ev",
            event_types=["earnings"],
            status="released_before_cutoff",
            available_at=cutoff + timedelta(minutes=5),
            before_cutoff=False,
        )
    )
    leaked_summary = audit_event_context_artifact(leaked)
    assert leaked_summary.time_boundary_compliance_rate < 1.0
    assert leaked_summary.all_rq1_checks_passed is False


def test_rq1_end_to_end_screening_and_adaptive_emit_and_replay_event_context(
    tmp_path: Path,
) -> None:
    # Head A screening + replay + CLI explain
    mvp = load_mvp_config(ROOT / "configs/screening_2026-10-14.yaml").model_dump(mode="json")
    for key in (
        "universe",
        "market_bars",
        "corporate_actions",
        "company_evidence",
        "macro_events",
        "macro_documents",
        "sector_exposures",
    ):
        mvp["data"][key] = str(ROOT / mvp["data"][key])
    mvp["agents"]["mode"] = "scripted"
    mvp["agents"]["model"] = "scripted"
    mvp["agents"]["recordings_path"] = str(ROOT / mvp["agents"]["recordings_path"])
    mvp["agents"]["cache_path"] = str(tmp_path / "cache_a")
    mvp["output"]["runs_path"] = str(tmp_path / "runs")
    cfg_a = tmp_path / "head_a.yaml"
    cfg_a.write_text(yaml.safe_dump(mvp, sort_keys=True))

    run_dir_a, watchlist_a = run_screening(cfg_a, run_id="rq1_head_a")
    assert (run_dir_a / "event_context.json").is_file()
    assert verify_manifest(run_dir_a)["status"] == "completed"
    ctx_a = load_or_build_event_context(run_dir_a)
    assert ctx_a.summary.all_rq1_checks_passed is True
    assert [e.symbol for e in ctx_a.top_k_explanations] == [w["symbol"] for w in watchlist_a]
    assert replay_run(run_dir_a) == watchlist_a

    cli_res_a = RUNNER.invoke(
        app,
        ["explain", "rq1_head_a", "--runs-path", str(tmp_path / "runs")],
    )
    assert cli_res_a.exit_code == 0, cli_res_a.stdout
    parsed_cli_a = json.loads(cli_res_a.stdout)
    assert parsed_cli_a["rq1_summary"]["all_rq1_checks_passed"] is True

    # Head B adaptive + replay + opaque redaction preserved + CLI explain
    raw_b = yaml.safe_load((ROOT / "configs/screening_2026-10-14.yaml").read_text())
    raw_b["workflow"] = "adaptive_range_v1"
    for key in (
        "universe",
        "market_bars",
        "corporate_actions",
        "company_evidence",
        "macro_events",
        "macro_documents",
        "sector_exposures",
    ):
        raw_b["data"][key] = str(ROOT / raw_b["data"][key])
    raw_b["agents"]["mode"] = "scripted"
    raw_b["agents"]["model"] = "scripted"
    raw_b["agents"]["cache_path"] = str(tmp_path / "cache_b")
    raw_b["agents"]["recordings_path"] = str(tmp_path / "rec_b")
    raw_b["agents"]["roles"]["macro_evidence"]["max_tokens"] = 8192
    raw_b["agents"]["roles"]["synthesis"]["max_tokens"] = 4096
    raw_b["output"]["runs_path"] = str(tmp_path / "runs")
    raw_b["adaptive"] = {
        "policy": "scenario",
        "daily_budget_usd": 2.0,
        "max_workers": 2,
        "max_batches": 1,
        "exploration_probability": 0.2,
        "seed": 17,
    }
    cfg_b = tmp_path / "head_b.yaml"
    cfg_b.write_text(yaml.safe_dump(raw_b, sort_keys=True))

    run_dir_b, watchlist_b = run_adaptive(load_adaptive_config(cfg_b), run_id="rq1_head_b")
    assert (run_dir_b / "event_context.json").is_file()
    ctx_b = load_or_build_event_context(run_dir_b)
    assert ctx_b.summary.all_rq1_checks_passed is True
    assert [e.symbol for e in ctx_b.top_k_explanations] == [w["symbol"] for w in watchlist_b]
    assert replay_adaptive(run_dir_b) == watchlist_b
