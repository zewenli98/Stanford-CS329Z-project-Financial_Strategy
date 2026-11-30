"""Point-in-time event analogues and a bounded, numerical research controller.

No LLM confidence scores, network calls, or historical outcomes enter similarity.
Uncertainty bands below are exploratory time-block heuristics, not calibrated CIs.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from datetime import timedelta

import numpy as np

from .core import Limits, net_value, optimize
from .triggers import instant, stamp


@dataclass(frozen=True)
class EventQuery:
    key: str
    symbol: str
    decision_index: int
    asof: str
    family: str
    tags: tuple[str, ...]
    state: tuple[float, ...]
    direction: int | None = None
    source_ids: tuple[str, ...] = ()

    def __post_init__(self):
        if not self.key or not self.symbol or not self.family or self.decision_index < 0:
            raise ValueError("invalid event identity")
        if len(self.state) != 5 or not np.isfinite(self.state).all():
            raise ValueError("five finite, pre-decision state features required")
        if self.direction not in (-1, 1, None):
            raise ValueError("direction is an explicit positive/negative fact or missing")
        instant(self.asof)


@dataclass(frozen=True)
class HistoricalCase:
    event: EventQuery
    outcome_end_index: int
    outcome_available_at: str
    residual_return: float  # 20-session open/open return minus frozen base forecast.

    def __post_init__(self):
        if self.outcome_end_index != self.event.decision_index + 20:
            raise ValueError("case labels must use the same 20-session horizon")
        if not np.isfinite(self.residual_return):
            raise ValueError("nonfinite historical label")
        if instant(self.outcome_available_at) <= instant(self.event.asof):
            raise ValueError("label cannot exist before its event")


@dataclass(frozen=True)
class AnaloguePolicy:
    batches: tuple[int, ...] = (12, 24, 48)
    minimum_similarity: float = 0.15
    block_sessions: int = 40
    min_blocks: int = 6
    min_effective_blocks: float = 5.0
    min_issuers: int = 4
    prior_blocks: float = 8.0
    effect_cap: float = 0.01
    uncertainty_floor: float = 0.002
    unresolved_radius: float = 0.01
    stop_regret: float = 0.0002

    def __post_init__(self):
        if not self.batches or tuple(sorted(set(self.batches))) != self.batches:
            raise ValueError("search batches must increase")
        if min(self.batches) < 1 or self.block_sessions < 20 or self.min_blocks < 2:
            raise ValueError("invalid evidence units")
        positive = (
            self.min_effective_blocks,
            self.min_issuers,
            self.prior_blocks,
            self.effect_cap,
            self.uncertainty_floor,
            self.unresolved_radius,
        )
        if not np.isfinite(positive).all() or min(positive) <= 0:
            raise ValueError("invalid positive evidence policy")
        if (
            not np.isfinite(self.stop_regret)
            or not 0 < self.minimum_similarity <= 1
            or self.stop_regret < 0
        ):
            raise ValueError("invalid similarity/stop threshold")


DEFAULT_POLICY = AnaloguePolicy()


@dataclass(frozen=True)
class Match:
    case: HistoricalCase
    similarity: float
    distance: float
    differences: tuple[str, ...]


def retrieve(
    query: EventQuery,
    bank: list[HistoricalCase],
    limit: int,
    policy: AnaloguePolicy = DEFAULT_POLICY,
) -> list[Match]:
    """Eligibility and ranking use features/timestamps only, never residual_return."""
    if limit < 1:
        raise ValueError("positive retrieval limit required")
    ranked = []
    now = instant(query.asof)
    for case in bank:
        event = case.event
        if (
            event.key == query.key
            or event.family != query.family
            or event.decision_index >= query.decision_index
            or case.outcome_end_index >= query.decision_index
            or instant(event.asof) > now
            or instant(case.outcome_available_at) > now
        ):
            continue
        if query.direction is not None and event.direction is not None:
            if query.direction != event.direction:
                continue
        differences = []
        missing_direction = query.direction is None or event.direction is None
        if missing_direction:
            differences.append("direction_missing_not_a_match_on_surprise")
        tags_a, tags_b = set(query.tags), set(event.tags)
        tag_distance = 1 - len(tags_a & tags_b) / max(1, len(tags_a | tags_b))
        delta = np.clip(np.asarray(query.state) - event.state, -3, 3)
        distance = float(np.mean(delta**2) + 0.5 * tag_distance + 0.25 * missing_direction)
        similarity = float(np.exp(-distance))
        if similarity < policy.minimum_similarity:
            continue
        differences.append("earnings_surprise_and_valuation_not_available_in_v0")
        ranked.append(Match(case, similarity, distance, tuple(differences)))
    ranked.sort(key=lambda m: (m.distance, hashlib.sha256(m.case.event.key.encode()).hexdigest()))
    selected = []
    seen_events = set()
    issuer_blocks = set()
    for match in ranked:
        e = match.case.event
        group = (e.symbol, e.decision_index // policy.block_sessions)
        if e.key in seen_events or group in issuer_blocks:
            continue
        seen_events.add(e.key)
        issuer_blocks.add(group)
        selected.append(match)
        if len(selected) == limit:
            break
    return selected


def estimate(matches: list[Match], policy: AnaloguePolicy = DEFAULT_POLICY) -> dict:
    """One weighted observation per TIME BLOCK; filings are not independent trials.

    Different blocks can still be dependent. The band is a sensitivity envelope
    for the conditional MEAN increment, not a prediction interval for one event.
    """
    groups = {}
    for m in matches:
        block = m.case.event.decision_index // policy.block_sessions
        groups.setdefault(block, []).append(m)
    means, weights = [], []
    for rows in groups.values():
        s = np.array([m.similarity for m in rows])
        y = np.array([m.case.residual_return for m in rows])
        means.append(float(s @ y / s.sum()))
        # More issuers in a common market period do not create more time evidence.
        weights.append(float(s.mean()))
    if weights:
        p = np.asarray(weights) / sum(weights)
        effective = float(1 / (p @ p))
        raw_mean = float(p @ means)
        variance = (
            float(p @ (np.asarray(means) - raw_mean) ** 2 / (1 - p @ p)) if len(means) > 1 else None
        )
    else:
        effective, raw_mean, variance = 0.0, 0.0, None
    issuers = len({m.case.event.symbol for m in matches})
    supported = (
        len(groups) >= policy.min_blocks
        and effective >= policy.min_effective_blocks
        and issuers >= policy.min_issuers
    )
    shrinkage = effective / (effective + policy.prior_blocks)
    delta = float(np.clip(shrinkage * raw_mean, -policy.effect_cap, policy.effect_cap))
    if supported:
        radius = max(policy.uncertainty_floor, 2 * np.sqrt(max(0, variance) / effective))
    else:
        delta, radius = 0.0, policy.unresolved_radius
    return {
        "supported": bool(supported),
        "matches": len(matches),
        "blocks": len(groups),
        "effective_blocks": effective,
        "issuers": issuers,
        "raw_mean": raw_mean,
        "shrinkage": shrinkage,
        "delta": delta,
        "lower": float(delta - radius),
        "upper": float(delta + radius),
        "positive_cases": sum(m.case.residual_return > 0 for m in matches),
        "negative_cases": sum(m.case.residual_return < 0 for m in matches),
        "band_kind": "uncalibrated_time_block_mean_sensitivity_not_outcome_probability",
    }


def decision_envelope(mu, cov, current, limits: Limits, symbol_index: int, evidence: dict) -> dict:
    """Reuse the existing hard constraints; the covariance is NOT overwritten.

    Label dispersion mixes event risk, market noise, and base-model error, so it
    must not be inserted into daily covariance as if it were annual volatility.
    """
    if not 0 <= symbol_index < len(mu):
        raise ValueError("event must map to an existing holding")
    bounds = [evidence[name] for name in ("lower", "delta", "upper")]
    if not np.isfinite(bounds).all() or bounds != sorted(bounds):
        raise ValueError("invalid event mean sensitivity envelope")
    base = optimize(mu, cov, current, limits)
    if base.status != "optimal":
        return {"status": base.status, "base": base.to_dict()}
    values = {}
    candidate_mu = np.asarray(mu).copy()
    candidate_mu[symbol_index] += evidence["delta"]
    candidate = optimize(candidate_mu, cov, current, limits)
    if candidate.status != "optimal":
        return {"status": candidate.status, "base": base.to_dict()}
    regrets, gains, weights = [], [], []
    for name in ("lower", "delta", "upper"):
        adjusted = np.asarray(mu).copy()
        adjusted[symbol_index] += evidence[name]
        solution = optimize(adjusted, cov, current, limits)
        values[name] = solution.to_dict()
        if solution.status != "optimal":
            return {"status": solution.status, "base": base.to_dict()}
        candidate_value = net_value(candidate.weights, adjusted, current, limits)
        regrets.append(max(0.0, solution.net_expected_return - candidate_value))
        gains.append(candidate_value - net_value(base.weights, adjusted, current, limits))
        weights.append(solution.weights)
    return {
        "status": "optimal",
        "base": base.to_dict(),
        "candidate": candidate.to_dict(),
        "scenarios": values,
        "max_regret": float(max(regrets)),
        "worst_gain_over_base": float(min(gains)),
        "weight_spread": float(
            max(np.abs(np.array(a) - b).sum() / 2 for a in weights for b in weights)
        ),
    }


def research(
    query,
    bank,
    mu,
    cov,
    current,
    limits,
    symbol_index,
    policy: AnaloguePolicy = DEFAULT_POLICY,
    *,
    pooled=False,
):
    """Deterministic controller prototype; no claims of a live LLM agent trial.

    Each round requests a larger feature-ranked set. Evidence strength and
    decision sensitivity determine stopping; favorable labels never determine
    which cases are admitted. On unresolved evidence, publish the base solution.
    """
    rounds = []
    for limit in policy.batches:
        if pooled:
            # A category-only comparator, with identical temporal/diversity gates.
            neutral = EventQuery(
                query.key,
                query.symbol,
                query.decision_index,
                query.asof,
                query.family,
                (),
                (0.0,) * 5,
            )
            neutral_bank = [
                HistoricalCase(
                    EventQuery(
                        c.event.key,
                        c.event.symbol,
                        c.event.decision_index,
                        c.event.asof,
                        c.event.family,
                        (),
                        (0.0,) * 5,
                    ),
                    c.outcome_end_index,
                    c.outcome_available_at,
                    c.residual_return,
                )
                for c in bank
            ]
            matches = retrieve(neutral, neutral_bank, limit, policy)
        else:
            matches = retrieve(query, bank, limit, policy)
        evidence = estimate(matches, policy)
        envelope = decision_envelope(mu, cov, current, limits, symbol_index, evidence)
        row = {"requested": limit, "evidence": evidence, "decision": envelope}
        rounds.append(row)
        if envelope["status"] != "optimal":
            reason = "solver_or_risk_failure"
            break
        stable = envelope["max_regret"] <= policy.stop_regret
        robust_gain = envelope["worst_gain_over_base"] >= -1e-10
        if stable and robust_gain:
            reason = (
                "evidence_and_decision_stable"
                if evidence["supported"]
                else ("decision_insensitive_use_base")
            )
            break
        if len(matches) < limit:
            reason = "available_evidence_exhausted"
            break
    else:
        reason = "research_budget_exhausted"
    last = rounds[-1]
    use_effect = reason == "evidence_and_decision_stable"
    envelope = last["decision"]
    selected = envelope.get("candidate") if use_effect else envelope["base"]
    return {
        "query": asdict(query),
        "stop_reason": reason,
        "rounds": rounds,
        "selected": selected,
        "effect_used": use_effect,
        "next_question": None
        if use_effect
        else (
            "verify_direction_or_surprise"
            if query.direction is None
            else "seek_distinct_regimes_or_resolve_counterexamples"
        ),
        "followup": None
        if use_effect
        else {
            "kind": "filing",
            "symbol": query.symbol,
            "expires_at": stamp(instant(query.asof) + timedelta(days=30)),
            "reason": "revisit unresolved event evidence",
        },
        "case_ids": [m.case.event.key for m in matches],
    }
