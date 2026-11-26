"""Deterministic numerical core; model predictions are never trading guarantees."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class Limits:
    annual_vol: float = 0.20
    min_weight: float = 0.02
    max_weight: float = 0.35
    max_turnover: float = 0.35  # half-L1; 0.35 means 35% one-way turnover
    fee_bps: float = 10.0  # charged per gross dollar bought OR sold
    horizon: int = 20
    min_gain_bps: float = 2.0

    def __post_init__(self):
        if not (0 < self.annual_vol <= 2 and 0 <= self.min_weight <= self.max_weight <= 1):
            raise ValueError("invalid risk/weight limits")
        if not (0 <= self.max_turnover <= 1 and self.fee_bps >= 0 and self.horizon > 0):
            raise ValueError("invalid trading limits")
        if not np.isfinite(list(asdict(self).values())).all() or self.min_gain_bps < 0:
            raise ValueError("nonfinite limits")


@dataclass
class Solution:
    status: str
    weights: list[float] | None
    annual_vol: float | None
    net_expected_return: float | None
    turnover: float | None
    fee_fraction: float | None
    min_feasible_vol: float | None
    reason: str = ""
    residuals: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


def validate_inputs(mu, cov, current, limits):
    mu, cov, current = map(lambda a: np.asarray(a, dtype=float), (mu, cov, current))
    n = len(mu)
    if mu.shape != (n,) or current.shape != (n,) or cov.shape != (n, n) or n < 2:
        raise ValueError("dimension mismatch; need >=2 fixed holdings")
    if not all(np.isfinite(x).all() for x in (mu, cov, current)):
        raise ValueError("nonfinite portfolio input")
    if abs(current.sum() - 1) > 1e-7 or current.min() < 0:
        raise ValueError("current weights must be long-only and sum to one")
    if not np.allclose(cov, cov.T, atol=1e-10) or np.linalg.eigvalsh(cov).min() < -1e-10:
        raise ValueError("covariance must be symmetric positive semidefinite")
    if n * limits.min_weight > 1 + 1e-10 or n * limits.max_weight < 1 - 1e-10:
        raise ValueError("weight bounds cannot sum to one")
    return mu, cov, current


def diagnostics(w, cov, current, lim):
    w = np.asarray(w)
    return {
        "budget_error": float(abs(w.sum() - 1)),
        "lower_violation": float(max(0, lim.min_weight - w.min())),
        "upper_violation": float(max(0, w.max() - lim.max_weight)),
        "turnover_violation": float(max(0, np.abs(w - current).sum() / 2 - lim.max_turnover)),
        "risk_variance_violation": float(max(0, w @ cov @ w - lim.annual_vol**2)),
    }


def is_feasible(w, cov, current, lim):
    d = diagnostics(w, cov, current, lim)
    return max(d.values()) <= 2e-7


def net_value(w, mu, current, lim):
    # First-order expected net return. Cash simulation below debits exact fees.
    return float(np.asarray(w) @ mu - lim.fee_bps / 1e4 * np.abs(np.asarray(w) - current).sum())


def optimize(mu, cov, current, lim: Limits) -> Solution:
    """Convex long-only problem with L1 epigraph, audited SLSQP solutions.

    cov is ANNUALIZED return covariance; mu is HORIZON expected simple return.
    No risk/turnover relaxation is allowed. An auxiliary minimum-variance problem
    establishes risk infeasibility under the SAME weight/turnover constraints.
    """
    mu, cov, current = validate_inputs(mu, cov, current, lim)
    n = len(mu)
    eye = np.eye(n)
    x0 = np.r_[np.full(n, 1 / n), np.abs(np.full(n, 1 / n) - current)]
    constraints = [
        {
            "type": "eq",
            "fun": lambda x: x[:n].sum() - 1,
            "jac": lambda x: np.r_[np.ones(n), np.zeros(n)],
        },
        {
            "type": "ineq",
            "fun": lambda x: x[n:] - x[:n] + current,
            "jac": lambda x: np.c_[-eye, eye],
        },
        {
            "type": "ineq",
            "fun": lambda x: x[n:] + x[:n] - current,
            "jac": lambda x: np.c_[eye, eye],
        },
        {
            "type": "ineq",
            "fun": lambda x: 2 * lim.max_turnover - x[n:].sum(),
            "jac": lambda x: np.r_[np.zeros(n), -np.ones(n)],
        },
    ]
    bounds = [(lim.min_weight, lim.max_weight)] * n + [(0, 2)] * n
    m = minimize(
        lambda x: float(x[:n] @ cov @ x[:n]),
        x0,
        jac=lambda x: np.r_[2 * cov @ x[:n], np.zeros(n)],
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 300},
    )
    if not m.success:
        return Solution(
            "solver_error",
            None,
            None,
            None,
            None,
            None,
            None,
            "minimum-variance solve failed: " + m.message,
        )
    mv = float(np.sqrt(max(0, m.x[:n] @ cov @ m.x[:n])))
    aux_checks = diagnostics(m.x[:n], cov, current, lim)
    aux_checks.pop("risk_variance_violation")
    if max(aux_checks.values()) > 2e-7:
        return Solution(
            "solver_error",
            None,
            None,
            None,
            None,
            None,
            mv,
            "auxiliary solution failed independent constraints",
        )
    if mv > lim.annual_vol + 2e-7:
        return Solution(
            "infeasible",
            None,
            None,
            None,
            None,
            None,
            mv,
            "risk cap below minimum feasible volatility with fixed holdings/turnover",
        )
    cons = constraints + [
        {
            "type": "ineq",
            "fun": lambda x: lim.annual_vol**2 - float(x[:n] @ cov @ x[:n]),
            "jac": lambda x: np.r_[-2 * cov @ x[:n], np.zeros(n)],
        }
    ]
    fee = lim.fee_bps / 1e4
    gradient = np.r_[-mu, np.full(n, fee)]
    result = minimize(
        lambda x: float(-x[:n] @ mu + fee * x[n:].sum()),
        m.x,
        jac=lambda x: gradient,
        method="SLSQP",
        bounds=bounds,
        constraints=cons,
        options={"ftol": 1e-11, "maxiter": 300},
    )
    if not result.success or not is_feasible(result.x[:n], cov, current, lim):
        return Solution(
            "solver_error",
            None,
            None,
            None,
            None,
            None,
            mv,
            "expected-return solve failed: " + result.message,
        )
    w = result.x[:n]
    # A hold decision is allowed only if it passes every original constraint.
    if is_feasible(current, cov, current, lim) and (
        net_value(w, mu, current, lim) - net_value(current, mu, current, lim)
        < lim.min_gain_bps / 1e4
    ):
        w = current.copy()
    turnover = float(np.abs(w - current).sum() / 2)
    return Solution(
        "optimal",
        w.tolist(),
        float(np.sqrt(w @ cov @ w)),
        net_value(w, mu, current, lim),
        turnover,
        2 * fee * turnover,
        mv,
        residuals=diagnostics(w, cov, current, lim),
    )


FEATURES = ("earnings", "guidance", "buyback", "dividend", "litigation_regulatory")
PATTERNS = {
    "earnings": r"\b(earnings|financial results|quarterly results|results for the)\b",
    "guidance": r"\b(guidance|outlook|expects? (?:revenue|sales|earnings))\b",
    "buyback": r"\b(repurchas\w*|buyback|buy back)\b",
    "dividend": r"\bdividends?\b",
    "litigation_regulatory": r"\b(litigation|lawsuit|settlement|investigation|regulatory)\b",
}


def detect_features(text):
    return np.array([bool(re.search(PATTERNS[k], text, re.I)) for k in FEATURES], dtype=float)


@dataclass(frozen=True)
class Document:
    document_id: str
    symbol: str
    available_at: str
    text: str
    source_url: str
    event_id: str

    @property
    def sha256(self):
        return hashlib.sha256(self.text.encode()).hexdigest()


@dataclass
class Fact:
    document_id: str
    category: str
    quote: str
    start: int
    end: int
    source_sha256: str


def verify_fact(fact: Fact, doc: Document, cutoff: str, allowed_ids=None):
    def dt(s):
        d = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if d.tzinfo is None:
            raise ValueError("timezone required")
        return d

    if allowed_ids is not None and doc.document_id not in allowed_ids:
        return False, "document_not_read"
    if fact.document_id != doc.document_id or fact.source_sha256 != doc.sha256:
        return False, "identity_or_hash_mismatch"
    if dt(doc.available_at) > dt(cutoff):
        return False, "future_source"
    if not (0 <= fact.start < fact.end <= len(doc.text)):
        return False, "invalid_span"
    if doc.text[fact.start : fact.end] != fact.quote or len(fact.quote.strip()) < 12:
        return False, "quote_mismatch"
    if fact.category not in FEATURES or not re.search(PATTERNS[fact.category], fact.quote, re.I):
        return False, "unsupported_category"
    return True, "accepted_lexical_fact"  # Mentions are facts; not claims of an economic surprise.


@dataclass
class EffectModel:
    beta: list[float]
    se: list[float]
    counts: list[int]
    fitted_through: str
    horizon: int = 20
    min_events: int = 20
    effect_cap: float = 0.01

    def convert(self, category, age_sessions):
        j = FEATURES.index(category)
        if self.counts[j] < self.min_events:
            return {"supported": False, "reason": "insufficient_training_events", "delta": 0.0}
        # Fixed ridge estimates; no LLM confidence or arbitrary forecast magnitudes.
        decay = max(0.0, 1 - age_sessions / self.horizon)
        raw = float(self.beta[j])
        delta = float(np.clip(raw, -self.effect_cap, self.effect_cap)) * decay
        return {
            "supported": True,
            "delta": delta,
            "raw_beta": raw,
            "training_se": float(self.se[j]),
            "count": self.counts[j],
            "decay": decay,
            "fitted_through": self.fitted_through,
            "note": "experimental association, not a causal effect or calibrated posterior",
        }


def compile_facts(facts, documents, cutoff, ages, model, allowed_ids=None):
    if model.fitted_through >= cutoff[:10]:
        raise ValueError("event model was not trained before this decision")
    vector = {}
    accepted = []
    rejected = []
    # Recompute from the accepted set; never increment a forecast once per repeated claim.
    keys = set()
    for fact in facts:
        doc = documents.get(fact.document_id)
        if doc is None:
            rejected.append({"fact": asdict(fact), "reason": "unknown_document"})
            continue
        valid, reason = verify_fact(fact, doc, cutoff, allowed_ids)
        key = (doc.symbol, doc.event_id, fact.category)
        if not valid or key in keys:
            rejected.append(
                {"fact": asdict(fact), "reason": reason if not valid else "duplicate_event"}
            )
            continue
        keys.add(key)
        age = ages[doc.document_id]
        if not np.isfinite(age) or age < 0:
            rejected.append({"fact": asdict(fact), "reason": "invalid_age"})
            continue
        effect = model.convert(fact.category, age)
        accepted.append(
            {
                "fact": asdict(fact),
                "symbol": doc.symbol,
                "event_id": doc.event_id,
                "available_at": doc.available_at,
                "effect": effect,
            }
        )
        # Same-category events use the most recent mention; avoid repeated releases stacking.
        catkey = (doc.symbol, fact.category)
        previous = vector.get(catkey)
        if previous is None or ages[doc.document_id] < previous[0]:
            vector[catkey] = (ages[doc.document_id], effect["delta"])
    deltas = {}
    for (symbol, _), (_age, value) in vector.items():
        deltas[symbol] = deltas.get(symbol, 0) + value
    # A pre-registered total cap is part of the mapping, not an agent choice.
    deltas = {k: float(np.clip(v, -0.02, 0.02)) for k, v in deltas.items()}
    return deltas, accepted, rejected


def scenario_priority(symbol_index, mu, cov, current, lim, incumbent, shifts, cost=1.0):
    """Sensitivity heuristic, NOT expected value of information.

    Counterfactual shifts are registered from training statistics. They are neither
    known facts nor probabilities. A risk-infeasible incumbent has first priority.
    """
    scenarios = []
    regret = 0.0
    for shift in shifts:
        candidate = np.asarray(mu).copy()
        candidate[symbol_index] += shift
        sol = optimize(candidate, cov, current, lim)
        if sol.status != "optimal":
            scenarios.append({"shift": shift, "status": sol.status})
            continue
        loss = max(0.0, sol.net_expected_return - net_value(incumbent, candidate, current, lim))
        regret = max(regret, loss)
        scenarios.append({"shift": shift, "regret": loss, "weights": sol.weights})
    return {
        "regret": regret,
        "score": regret / max(cost, 1e-12),
        "scenarios": scenarios,
        "risk_priority": not is_feasible(incumbent, cov, current, lim),
    }


def settle_period(weights, open_returns, fee_fraction):
    """Fee is paid first; buy-and-hold weights drift during a period.

    open_returns has shape (days, assets). It is measured from the decision open
    to subsequent opens; no same-close fills, no target-day prices in features.
    """
    weights = np.asarray(weights, dtype=float).copy()
    if not 0 <= fee_fraction < 1:
        raise ValueError("invalid fee")
    daily = []
    for t, row in enumerate(np.asarray(open_returns)):
        r = float(weights @ row)
        daily.append((1 - fee_fraction) * (1 + r) - 1 if t == 0 else r)
        weights = weights * (1 + row) / (1 + r)
    return weights, np.asarray(daily)
