"""Goal-based controller: reach the user's target within the user's drawdown budget.

The previous controller maximized forecast return subject to a volatility cap. It
used all of the risk budget and treated noise forecasts as real. This one:

1. takes the user's own target return T, horizon H and maximum drawdown D;
2. turns the remaining drawdown cushion into a volatility budget that shrinks as
   the portfolio approaches D (Grossman-Zhou style drawdown control);
3. among long-only portfolios inside that budget, maximizes the model probability
   of finishing at or above the target, so a reachable target is met with "just
   enough" risk rather than the whole budget;
4. reports infeasibility honestly instead of relaxing any user limit.

Expected returns are a structural prior (risk-free + shrunk beta x equity premium),
not a forecast of which stock will outperform; the old momentum forecast measured
rank IC 0.024 (t=0.49) and is kept only as an ablation input.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import minimize

# Pre-registered constants (set before any goal-study result was seen).
RISK_FREE = 0.04  # annual, cash sleeve yield and prior intercept
EQUITY_PREMIUM = 0.05  # annual price-return premium per unit beta
BETA_SHRINK = 2 / 3  # Vasicek-style: 2/3 sample beta + 1/3 * 1
DRAWDOWN_QUANTILE = 0.90  # calibration quantile for the drawdown multiplier
MIN_TAU_SESSIONS = 63  # floor on remaining horizon in the sqrt-time budget
NO_TRADE_BAND = 0.02  # scheduled reviews trade only if P(hit) improves >= 2pp
FRONTIER_POINTS = 12
ANCHOR_TOLERANCE = 0.01  # concentrate away from the anchor only for >= 1pp of P(hit)
ANCHOR_MIXES = (0.0, 0.25, 0.5, 0.75)


@dataclass(frozen=True)
class GoalSpec:
    target_annual: float
    horizon_sessions: int
    max_drawdown: float  # negative fraction, e.g. -0.15
    cash_cap: float = 0.0  # 0 = fully invested in the user's stocks

    def __post_init__(self):
        if not np.isfinite([self.target_annual, self.max_drawdown, self.cash_cap]).all():
            raise ValueError("nonfinite goal")
        if not -0.5 < self.target_annual <= 1.0:
            raise ValueError("target return outside supported range")
        if not 20 <= int(self.horizon_sessions) <= 2520:
            raise ValueError("horizon must be 20..2520 sessions")
        if not -0.9 < self.max_drawdown < 0:
            raise ValueError("max drawdown must be a negative fraction above -90%")
        if not 0 <= self.cash_cap <= 0.5:
            raise ValueError("cash cap must be in [0, 0.5]")

    @property
    def horizon_target(self):
        return float((1 + self.target_annual) ** (self.horizon_sessions / 252) - 1)

    def to_dict(self):
        return asdict(self) | {"horizon_target": self.horizon_target}


@dataclass(frozen=True)
class Bounds:
    min_weight: float = 0.02
    max_weight: float = 0.35
    max_turnover: float = 0.34  # one-way, per decision
    fee_bps: float = 10.0


def prior_mu(close, index_close, t, window=252):
    """Annual arithmetic expected return prior from data strictly before ``t``."""
    c = np.asarray(close[max(0, t - window - 1) : t], dtype=float)
    x = np.asarray(index_close[max(0, t - window - 1) : t], dtype=float)
    if len(c) < 127 or len(x) != len(c):
        raise ValueError("insufficient history for beta prior")
    sr = c[1:] / c[:-1] - 1
    nr = x[1:] / x[:-1] - 1
    center = nr - nr.mean()
    beta = ((sr - sr.mean(axis=0)) * center[:, None]).sum(axis=0) / max(
        1e-12, float((center**2).sum())
    )
    beta = BETA_SHRINK * np.clip(beta, 0, 3) + (1 - BETA_SHRINK)
    return RISK_FREE + beta * EQUITY_PREMIUM, beta


def _budget_constraints(n):
    return [{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)}]


def min_variance(cov, b: Bounds):
    n = cov.shape[0]
    res = minimize(
        lambda w: float(w @ cov @ w),
        np.full(n, 1 / n),
        jac=lambda w: 2 * cov @ w,
        method="SLSQP",
        bounds=[(b.min_weight, b.max_weight)] * n,
        constraints=_budget_constraints(n),
        options={"ftol": 1e-14, "maxiter": 500},
    )
    w = np.clip(res.x, b.min_weight, b.max_weight)
    return w / w.sum()


def max_return(mu, b: Bounds):
    """Exact LP solution: fill the highest-mu assets to the upper bound."""
    n = len(mu)
    w = np.full(n, b.min_weight)
    room = 1 - w.sum()
    for i in np.argsort(-np.asarray(mu)):
        add = min(b.max_weight - b.min_weight, room)
        w[i] += add
        room -= add
        if room <= 1e-15:
            break
    return w


def efficient_frontier(mu, cov, b: Bounds, points=FRONTIER_POINTS):
    """Long-only frontier from min variance to max return (no turnover constraint)."""
    mu = np.asarray(mu, dtype=float)
    cov = np.asarray(cov, dtype=float)
    n = len(mu)
    w_min = min_variance(cov, b)
    w_max = max_return(mu, b)
    s_min = float(np.sqrt(w_min @ cov @ w_min))
    s_max = float(np.sqrt(w_max @ cov @ w_max))
    out = [w_min]
    if s_max <= s_min + 1e-6:
        return out
    prev = w_min
    for s in np.linspace(s_min, s_max, points)[1:-1]:
        res = minimize(
            lambda w: -float(w @ mu),
            prev,
            jac=lambda w: -mu,
            method="SLSQP",
            bounds=[(b.min_weight, b.max_weight)] * n,
            constraints=_budget_constraints(n)
            + [
                {
                    "type": "ineq",
                    "fun": lambda w, s=s: s**2 - float(w @ cov @ w),
                    "jac": lambda w: -2 * cov @ w,
                }
            ],
            options={"ftol": 1e-12, "maxiter": 300},
        )
        w = np.clip(res.x, b.min_weight, b.max_weight)
        w = w / w.sum()
        if res.success and float(np.sqrt(w @ cov @ w)) <= s + 1e-6:
            out.append(w)
            prev = w
    out.append(w_max)
    return out


def hit_probability(m, sigma, tau, required, cost=0.0):
    """P(1+R >= 1+required) under a lognormal approximation.

    m: annual arithmetic mean, sigma: annual vol, tau: years remaining,
    required: simple return still needed over tau, cost: fees paid now (fraction).
    """
    if required <= -1:
        return 1.0
    drift = (m - 0.5 * sigma**2) * tau - cost
    hurdle = math.log1p(required)
    spread = sigma * math.sqrt(tau)
    if spread <= 1e-12:
        return float(drift >= hurdle)
    return 0.5 * (1.0 + math.erf((drift - hurdle) / spread / math.sqrt(2.0)))


def drawdown_cushion(drawdown, max_drawdown):
    """Fraction of current value that can still be lost before breaching D.

    ``drawdown`` is current value / running peak - 1 (<= 0).
    """
    return float(max(0.0, 1 - (1 + max_drawdown) / (1 + min(0.0, drawdown))))


def sigma_allowed(cushion, remaining_sessions, z):
    """Annual vol at which the z-scaled future drawdown just fits the cushion."""
    tau = max(remaining_sessions, MIN_TAU_SESSIONS) / 252
    return float(cushion / (z * np.sqrt(tau)))


def _limit_turnover(target, current, max_turnover):
    t = float(np.abs(target - current).sum() / 2)
    if t <= max_turnover + 1e-12:
        return target, t
    a = max_turnover / t
    return current + a * (target - current), max_turnover


def decide(
    *,
    mu,
    cov,
    frontier,
    current,
    current_cash,
    goal: GoalSpec,
    value_ratio,
    drawdown,
    remaining_sessions,
    z,
    b: Bounds = Bounds(),
    scheduled=True,
    anchor=None,
    anchor_tolerance=ANCHOR_TOLERANCE,
    derisk_frac=0.0,
):
    """Choose stock weights (summing to 1) and a cash fraction for the next period.

    Returns a dict with ``trade`` False when the controller holds. Never relaxes D:
    if even the least risky candidate exceeds the budget, the controller de-risks and
    reports ``drawdown_budget_exhausted``.

    ``anchor`` (e.g. equal weight) adds convex mixes of the anchor and the frontier.
    Among in-budget candidates within ``anchor_tolerance`` of the best hit
    probability, the one closest to the anchor wins: the model must see a real gain
    before concentrating. ``derisk_frac`` (with an anchor) makes an exhausted budget
    de-risk only part of the way from the anchor's risk toward minimum variance
    (0 = all the way to the least risky candidate).
    """
    mu = np.asarray(mu, dtype=float)
    cov = np.asarray(cov, dtype=float)
    current = np.asarray(current, dtype=float)
    tau = max(remaining_sessions, 1) / 252
    required = (1 + goal.horizon_target) / value_ratio - 1
    cushion = drawdown_cushion(drawdown, goal.max_drawdown)
    budget = sigma_allowed(cushion, remaining_sessions, z)
    fee = b.fee_bps / 1e4
    exposures = [1.0]
    if goal.cash_cap > 0:
        exposures = list(np.round(np.linspace(1.0, 1 - goal.cash_cap, 5), 6))
    cur_total = (1 - current_cash) * current

    def evaluate(w, e):
        s = float(e * np.sqrt(w @ cov @ w))
        m = float(e * (w @ mu) + (1 - e) * RISK_FREE)
        cost = fee * float(np.abs(e * w - cur_total).sum() + abs((1 - e) - current_cash))
        return s, m, cost

    s_cur, m_cur, _ = evaluate(current, 1 - current_cash)
    p_cur = hit_probability(m_cur, s_cur, tau, required, 0.0)
    stock = list(frontier)
    if anchor is not None:
        anchor = np.asarray(anchor, dtype=float)
        stock += [(1 - a) * anchor + a * f for f in frontier for a in ANCHOR_MIXES]
    candidates = []
    for w in stock:
        for e in exposures:
            s, m, cost = evaluate(w, e)
            dist = 0.0 if anchor is None else float(np.abs(e * w - anchor).sum() + (1 - e))
            candidates.append((hit_probability(m, s, tau, required, cost), s, m, w, e, dist))
    feasible = [c for c in candidates if c[1] <= budget + 1e-9]
    status = "ok"
    if feasible:
        if anchor is None:
            best = max(feasible, key=lambda c: (round(c[0], 6), -c[1]))
        else:
            top = max(c[0] for c in feasible)
            pool = [c for c in feasible if c[0] >= top - anchor_tolerance]
            best = min(pool, key=lambda c: (round(c[5], 9), c[1]))
    else:
        status = "drawdown_budget_exhausted"
        s_min = min(c[1] for c in candidates)
        if anchor is not None and derisk_frac > 0:
            s_anchor = float(np.sqrt(anchor @ cov @ anchor))
            limit = max(budget, s_min + derisk_frac * max(0.0, s_anchor - s_min))
            pool = [c for c in candidates if c[1] <= limit + 1e-9]
            best = min(pool, key=lambda c: (round(c[5], 9), c[1]))
        else:
            best = min(candidates, key=lambda c: c[1])
    current_ok = s_cur <= budget + 1e-9
    hold = current_ok and (
        not scheduled or best[0] - p_cur < NO_TRADE_BAND
    )
    if hold:
        return {
            "trade": False,
            "weights": current,
            "cash": current_cash,
            "p_hit": p_cur,
            "sigma": s_cur,
            "budget": budget,
            "required": required,
            "status": status,
        }
    w, _ = _limit_turnover(best[3], current, b.max_turnover)
    step = np.clip((1 - best[4]) - current_cash, -b.max_turnover, b.max_turnover)
    cash = float(current_cash + step)
    s, m, _ = evaluate(w, 1 - cash)
    return {
        "trade": True,
        "weights": w,
        "cash": cash,
        "p_hit": hit_probability(m, s, tau, required, 0.0),
        "sigma": s,
        "budget": budget,
        "required": required,
        "status": status,
        "turnover_limited": bool(np.abs(best[3] - current).sum() / 2 > b.max_turnover + 1e-12),
    }


def feasibility(mu, cov, frontier, goal: GoalSpec, z, b: Bounds = Bounds()):
    """Onboarding report: can this basket honour D, and how likely is T?"""
    w_min = frontier[0]
    s_min = float(np.sqrt(w_min @ cov @ w_min))
    if goal.cash_cap > 0:
        s_min *= 1 - goal.cash_cap
    budget = sigma_allowed(-goal.max_drawdown, goal.horizon_sessions, z)
    tau = goal.horizon_sessions / 252
    probs = []
    for w in frontier:
        s = float(np.sqrt(w @ cov @ w))
        if s <= budget + 1e-9:
            probs.append(hit_probability(float(w @ mu), s, tau, goal.horizon_target))
    drawdown_ok = s_min <= budget + 1e-9
    # Drawdown at the least risky mix if D cannot be honoured.
    implied_dd = -min(0.99, z * s_min * np.sqrt(max(goal.horizon_sessions, MIN_TAU_SESSIONS) / 252))
    return {
        "drawdown_feasible": bool(drawdown_ok),
        "min_sigma": s_min,
        "sigma_budget": budget,
        "best_p_hit": max(probs) if probs else None,
        "implied_min_drawdown": float(implied_dd),
        "options_if_infeasible": []
        if drawdown_ok
        else [
            f"loosen max drawdown to about {implied_dd:.0%}",
            "lower the target or lengthen the horizon",
            "choose lower-volatility holdings (or allow a capped cash buffer)",
        ],
    }
