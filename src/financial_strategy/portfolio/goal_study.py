"""Walk-forward study of the goal-based controller against the previous controller.

Phase 0 is quantitative only (no model calls, no spending). Every decision on
session ``t`` uses prices strictly before ``t`` and executes at the ``t`` open.

    python -m financial_strategy.portfolio.goal_study run --workers 16
    python -m financial_strategy.portfolio.goal_study report
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from . import goal as G
from .core import Limits, optimize
from .risk_model import conservative_cov, legacy_cov, qlike

ROOT = Path(__file__).resolve().parents[3]
LAB = ROOT / "runs/portfolio_lab"
CYCLE = ROOT / "runs/portfolio_cycle_v2"
OUT = ROOT / "runs/goal_v1"

ORIGINAL = {
    "diversified": ["AAPL", "MSFT", "JPM", "XOM", "JNJ", "PG", "CAT", "KO"],
    "technology": ["NVDA", "MSFT", "AAPL", "AMZN", "GOOGL", "META", "AMD", "AVGO"],
    "defensive": ["JNJ", "PG", "KO", "PEP", "WMT", "MRK", "MCD", "VZ"],
}
PLAN = {
    "version": "goal_v1_phase0",
    "seed": 20261129,
    "random_baskets": 60,
    "basket_size": 8,
    "test_start_date": "2025-07-01",
    "main_horizon": 126,
    "secondary_horizon": 252,
    "secondary_start_date": "2025-01-02",
    "start_step": 20,
    "review_every": 20,
    "legacy_review_every": 5,
    "legacy_risk_multiple": 1.25,
    "targets": [0.06, 0.10, 0.15],
    "drawdowns": [-0.10, -0.15, -0.25],
    "cash_cap_ablation": 0.20,
    "unscheduled_trade_rule": "off-schedule (risk-breach) trades only if forecast vol falls >= 5%",
    "calibration": "z = 90th pct of |MDD| / (sigma_forecast * sqrt(H/252)) over dev starts "
    "127..(test_start-126) step 10 with H=126, EW and min-var buy-and-hold, all baskets; "
    "the 252-session horizon reuses this z through the sqrt-time budget (no pure-dev 252 window exists)",
    "constants": {
        "risk_free": G.RISK_FREE,
        "equity_premium": G.EQUITY_PREMIUM,
        "beta_shrink": G.BETA_SHRINK,
        "drawdown_quantile": G.DRAWDOWN_QUANTILE,
        "min_tau_sessions": G.MIN_TAU_SESSIONS,
        "no_trade_band": G.NO_TRADE_BAND,
        "bounds": vars(G.Bounds()),
    },
    "arms": {
        "buy_hold": "equal weight at start, never trade",
        "ew_monthly": "reset to equal weight every 20 sessions",
        "minvar_monthly": "conservative-cov minimum variance every 20 sessions",
        "legacy_maxret": "previous controller: max momentum/beta mu s.t. vol <= 1.25 x q25 "
        "single-stock vol, EWMA cov, weekly + risk-breach reviews",
        "goal": "new controller, structural mu prior, no cash",
        "goal_legacy_mu": "new controller with the previous momentum/beta mu (ablation)",
        "goal_cash20": "new controller with a cash buffer capped at 20% (ablation)",
    },
}
UNSCHEDULED_RISK_CUT = 0.05
GOAL_ARMS = ("goal", "goal_legacy_mu", "goal_cash20")
FIXED_ARMS = ("buy_hold", "ew_monthly", "minvar_monthly", "legacy_maxret")

_DATA = None


def load_data():
    global _DATA
    if _DATA is None:
        meta = json.loads((LAB / "metadata.json").read_text(encoding="utf-8"))
        z = np.load(LAB / "prices.npz")
        _DATA = {
            "symbols": meta["symbols"],
            "dates": meta["dates"],
            "close": z["closes"],
            "open": z["opens"],
            "index": np.load(CYCLE / "nasdaq_aligned.npy"),
        }
    return _DATA


def baskets():
    d = load_data()
    rng = np.random.default_rng(PLAN["seed"])
    out = dict(ORIGINAL)
    seen = {tuple(sorted(v)) for v in out.values()}
    k = 0
    while k < PLAN["random_baskets"]:
        pick = sorted(rng.choice(d["symbols"], PLAN["basket_size"], replace=False).tolist())
        if {"GOOG", "GOOGL"} <= set(pick) or tuple(pick) in seen:
            continue
        seen.add(tuple(pick))
        out[f"random_{k:02d}"] = pick
        k += 1
    return out


class Basket:
    def __init__(self, symbols):
        d = load_data()
        idx = [d["symbols"].index(s) for s in symbols]
        self.symbols = symbols
        self.close = d["close"][:, idx]
        self.open = d["open"][:, idx]
        self.index = d["index"]
        self.n = len(idx)
        self._cov, self._legacy, self._prior, self._frontier = {}, {}, {}, {}

    def cov(self, t):
        if t not in self._cov:
            self._cov[t] = conservative_cov(self.close, t)
        return self._cov[t]

    def prior(self, t):
        if t not in self._prior:
            self._prior[t] = G.prior_mu(self.close, self.index, t)[0]
        return self._prior[t]

    def legacy(self, t):
        if t not in self._legacy:
            from .cycle_model import RiskSetting, market_inputs

            mu20, cov, _, _ = market_inputs(self.close, self.index, t)
            cap = RiskSetting(value=PLAN["legacy_risk_multiple"]).resolve(cov)["cap"]
            self._legacy[t] = (mu20, cov, cap)
        return self._legacy[t]

    def mu(self, t, kind):
        if kind == "prior":
            return self.prior(t)
        mu20 = self.legacy(t)[0]
        return mu20 * 252 / 20  # same horizon convention as the prior (annual)

    def frontier(self, t, kind):
        key = (t, kind)
        if key not in self._frontier:
            self._frontier[key] = G.efficient_frontier(self.mu(t, kind), self.cov(t), G.Bounds())
        return self._frontier[key]


def _cap_turnover(target, current, cap=G.Bounds().max_turnover):
    t = np.abs(target - current).sum() / 2
    return target if t <= cap else current + cap / t * (target - current)


def simulate(bk: Basket, start, horizon, arm, goal: G.GoalSpec | None, z, variant=None):
    """Daily path: decide pre-open with data < t, trade at the t open, mark at close.

    ``variant`` (goal arms only): {"anchor": bool, "derisk_frac": float}; None = v1.
    """
    variant = variant or {}
    anchor = np.full(bk.n, 1 / bk.n) if variant.get("anchor") else None
    fee = G.Bounds().fee_bps / 1e4
    h = np.full(bk.n, 1 / bk.n)  # dollar holdings, value 1 at start
    c = 0.0
    values = [1.0]
    peak = 1.0
    turnover = 0.0
    trades = 0
    cash_days = []
    statuses = {}
    sig_fc = []
    p_hit0 = None
    feas = None
    kind = "legacy" if arm == "goal_legacy_mu" else "prior"
    if arm in GOAL_ARMS:
        cov0 = bk.cov(start)
        feas = G.feasibility(bk.mu(start, kind), cov0, bk.frontier(start, kind), goal, z)
    for t in range(start, start + horizon):
        v_prev = values[-1]
        w_cur = h / h.sum()
        cash_cur = c / v_prev
        elapsed = t - start
        target = None  # (stock weights summing to 1, cash fraction)
        if arm == "ew_monthly" and elapsed % PLAN["review_every"] == 0 and elapsed:
            target = (_cap_turnover(np.full(bk.n, 1 / bk.n), w_cur), 0.0)
        elif arm == "minvar_monthly" and elapsed % PLAN["review_every"] == 0:
            target = (_cap_turnover(G.min_variance(bk.cov(t), G.Bounds()), w_cur), 0.0)
        elif arm == "legacy_maxret":
            mu20, lcov, cap = bk.legacy(t)
            breach = float(np.sqrt(w_cur @ lcov @ w_cur)) > cap + 1e-5
            if elapsed % PLAN["legacy_review_every"] == 0 or breach:
                sol = optimize(mu20, lcov, w_cur, replace(Limits(), annual_vol=cap, max_turnover=0.34))
                if sol.status == "optimal":
                    target = (np.asarray(sol.weights), 0.0)
                statuses[sol.status] = statuses.get(sol.status, 0) + 1
        elif arm in GOAL_ARMS:
            cov = bk.cov(t)
            scheduled = elapsed % PLAN["review_every"] == 0
            dd = v_prev / peak - 1
            remaining = start + horizon - t
            budget = G.sigma_allowed(G.drawdown_cushion(dd, goal.max_drawdown), remaining, z)
            s_cur = (1 - cash_cur) * float(np.sqrt(w_cur @ cov @ w_cur))
            if scheduled or s_cur > budget + 1e-9:
                dec = G.decide(
                    mu=bk.mu(t, kind),
                    cov=cov,
                    frontier=bk.frontier(t, kind),
                    current=w_cur,
                    current_cash=cash_cur,
                    goal=goal,
                    value_ratio=v_prev,
                    drawdown=dd,
                    remaining_sessions=remaining,
                    z=z,
                    scheduled=scheduled,
                    anchor=anchor,
                    derisk_frac=variant.get("derisk_frac", 0.0),
                )
                statuses[dec["status"]] = statuses.get(dec["status"], 0) + 1
                if elapsed == 0:
                    p_hit0 = dec["p_hit"]
                # Off-schedule trades must cut forecast risk by >= 5% (no daily churn
                # toward a min-variance mix that moves with every covariance update).
                meaningful = dec["sigma"] <= (1 - UNSCHEDULED_RISK_CUT) * s_cur
                if dec["trade"] and (scheduled or meaningful):
                    target = (dec["weights"], dec["cash"])
        # overnight on old holdings
        h = h * bk.open[t] / bk.close[t - 1]
        v_open = h.sum() + c
        if target is not None:
            w_new, cash_new = target
            new_h = v_open * (1 - cash_new) * w_new
            traded = float(np.abs(new_h - h).sum())
            if traded > 1e-9:
                cost = fee * traded
                scale = (v_open - cost) / v_open
                h = new_h * scale
                c = v_open * cash_new * scale
                turnover += traded / 2 / v_open
                trades += 1
        h = h * bk.close[t] / bk.open[t]
        c = c * (1 + G.RISK_FREE / 252)
        v = h.sum() + c
        values.append(v)
        peak = max(peak, v)
        cash_days.append(c / v)
        if arm in GOAL_ARMS or arm == "minvar_monthly":
            ww = h / h.sum()
            sig_fc.append((1 - c / v) * float(np.sqrt(ww @ bk.cov(t) @ ww)))
    values = np.asarray(values)
    daily = values[1:] / values[:-1] - 1
    mdd = float((values / np.maximum.accumulate(values) - 1).min())
    return {
        "return": float(values[-1] - 1),
        "vol": float(daily.std(ddof=1) * np.sqrt(252)),
        "mdd": mdd,
        "turnover": turnover,
        "trades": trades,
        "avg_cash": float(np.mean(cash_days)),
        "max_cash": float(np.max(cash_days)),
        "statuses": statuses,
        "mean_forecast_vol": float(np.mean(sig_fc)) if sig_fc else None,
        "p_hit0": p_hit0,
        "feasibility": feas,
    }


def calibrate_z(all_baskets, horizon):
    d = load_data()
    test = next(i for i, x in enumerate(d["dates"]) if x >= PLAN["test_start_date"])
    ratios = []
    for syms in all_baskets.values():
        bk = Basket(syms)
        for s in range(127, test - horizon + 1, 10):
            cov = bk.cov(s)
            for w in (np.full(bk.n, 1 / bk.n), G.min_variance(cov, G.Bounds())):
                path = bk.close[s - 1 : s + horizon] @ (w / bk.close[s - 1])
                mdd = float((path / np.maximum.accumulate(path) - 1).min())
                sig = float(np.sqrt(w @ cov @ w))
                ratios.append(-mdd / (sig * np.sqrt(horizon / 252)))
    ratios = np.asarray(ratios)
    return {
        "horizon": horizon,
        "z": float(np.quantile(ratios, G.DRAWDOWN_QUANTILE)),
        "z_by_quantile": {str(q): float(np.quantile(ratios, q)) for q in (0.5, 0.75, 0.9)},
        "samples": int(len(ratios)),
        "median_ratio": float(np.median(ratios)),
        "dev_starts": [127, test - horizon],
    }


def risk_calibration(bk: Basket, starts):
    rows = []
    for t in starts:
        if t + 20 >= len(bk.close):
            continue
        r = bk.close[t : t + 21][1:] / bk.close[t : t + 21][:-1] - 1
        for name, w in (("ew", np.full(bk.n, 1 / bk.n)), ("minvar", G.min_variance(bk.cov(t), G.Bounds()))):
            real = float((r @ w).var(ddof=1) * 252)
            for model, cov in (("conservative", bk.cov(t)), ("legacy", legacy_cov(bk.close, t))):
                f = float(w @ cov @ w)
                rows.append(
                    {
                        "t": t,
                        "portfolio": name,
                        "model": model,
                        "qlike": float(qlike(f, real)),
                        "vol_ratio": float(np.sqrt(real / f)),
                        "exceed": bool(real > f),
                    }
                )
    return rows


def run_basket(args):
    name, syms, starts_by_h, zs = args
    bk = Basket(syms)
    rows = []
    for horizon, starts in starts_by_h.items():
        z = zs[str(horizon)]
        goals = [G.GoalSpec(T, horizon, D) for T in PLAN["targets"] for D in PLAN["drawdowns"]]
        for s in starts:
            for arm in FIXED_ARMS:
                res = simulate(bk, s, horizon, arm, None, z)
                for g in goals:
                    rows.append(_row(name, s, horizon, arm, g, res))
            for arm in GOAL_ARMS:
                for g in goals:
                    gg = replace(g, cash_cap=PLAN["cash_cap_ablation"] if arm == "goal_cash20" else 0.0)
                    res = simulate(bk, s, horizon, arm, gg, z)
                    rows.append(_row(name, s, horizon, arm, gg, res))
    test_starts = starts_by_h[PLAN["main_horizon"]]
    return rows, [dict(r, basket=name) for r in risk_calibration(bk, test_starts)]


def _row(name, start, horizon, arm, goal, res):
    ht = goal.horizon_target
    return {
        "basket": name,
        "start": start,
        "horizon": horizon,
        "arm": arm,
        "target": goal.target_annual,
        "max_dd": goal.max_drawdown,
        "horizon_target": ht,
        "hit": res["return"] >= ht,
        "breach": res["mdd"] < goal.max_drawdown,
        "success": res["return"] >= ht and res["mdd"] >= goal.max_drawdown,
        "shortfall": max(0.0, ht - res["return"]),
        **{k: v for k, v in res.items() if k != "feasibility"},
        "drawdown_feasible": None
        if res["feasibility"] is None
        else res["feasibility"]["drawdown_feasible"],
    }


def _dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")
    os.replace(tmp, path)


def run(workers, smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    plan_path = OUT / "plan.json"
    if plan_path.exists():
        old = json.loads(plan_path.read_text(encoding="utf-8"))
        if {k: v for k, v in old.items() if k != "registered_at"} != json.loads(
            json.dumps(PLAN, default=float)
        ):
            raise RuntimeError("registered plan differs; refusing to overwrite")
    else:
        _dump(plan_path, PLAN | {"registered_at": datetime.now(UTC).isoformat()})
    d = load_data()
    all_b = baskets()
    if smoke:
        all_b = dict(list(all_b.items())[:4])
    test = next(i for i, x in enumerate(d["dates"]) if x >= PLAN["test_start_date"])
    sec = next(i for i, x in enumerate(d["dates"]) if x >= PLAN["secondary_start_date"])
    last = len(d["dates"]) - 1
    H1, H2 = PLAN["main_horizon"], PLAN["secondary_horizon"]
    starts = {
        H1: list(range(test, last - H1 + 2, PLAN["start_step"])),
        H2: list(range(sec, last - H2 + 2, PLAN["start_step"])),
    }
    if smoke:
        starts = {H1: starts[H1][:2], H2: starts[H2][:1]}
    calib_path = OUT / ("calibration_smoke.json" if smoke else "calibration.json")
    if calib_path.exists():
        calib = json.loads(calib_path.read_text(encoding="utf-8"))
    else:
        calib = {str(H1): calibrate_z(all_b, H1)}
        calib[str(H2)] = calib[str(H1)] | {"reused_for_horizon": H2}
        _dump(calib_path, calib)
    zs = {h: c["z"] for h, c in calib.items()}
    jobs = [(name, syms, starts, zs) for name, syms in all_b.items()]
    rows, risk = [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r, k in ex.map(run_basket, jobs):
            rows.extend(r)
            risk.extend(k)
    suffix = "_smoke" if smoke else ""
    _dump(OUT / f"rows{suffix}.json", rows)
    _dump(OUT / f"risk_calibration{suffix}.json", risk)
    _dump(OUT / f"baskets{suffix}.json", all_b)
    _dump(OUT / f"starts{suffix}.json", {str(k): [d["dates"][i] for i in v] for k, v in starts.items()})
    summary = summarize(rows, risk)
    _dump(OUT / f"summary{suffix}.json", summary)
    return summary


def _cluster_ci(rows, key, reps=2000, seed=0):
    """Bootstrap over start-date clusters (paths sharing a start share the market)."""
    by = {}
    for r in rows:
        by.setdefault(r["start"], []).append(float(r[key]))
    clusters = [np.asarray(v) for v in by.values()]
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(reps):
        pick = rng.integers(0, len(clusters), len(clusters))
        stats.append(np.concatenate([clusters[i] for i in pick]).mean())
    return [float(np.quantile(stats, 0.05)), float(np.quantile(stats, 0.95))]


def summarize(rows, risk):
    out = {"by_arm": {}, "by_arm_goal": {}, "by_feasibility": {}, "risk_model": {}}
    for h in sorted({r["horizon"] for r in rows}):
        hr = [r for r in rows if r["horizon"] == h]
        for arm in FIXED_ARMS + GOAL_ARMS:
            ar = [r for r in hr if r["arm"] == arm]
            if not ar:
                continue
            out["by_arm"][f"{h}/{arm}"] = _agg(ar, ci=True)
            for T in PLAN["targets"]:
                for D in PLAN["drawdowns"]:
                    gr = [r for r in ar if r["target"] == T and r["max_dd"] == D]
                    out["by_arm_goal"][f"{h}/{arm}/T{T:.2f}/D{D:.2f}"] = _agg(gr)
        # feasibility flag (from the goal arm's onboarding) applied to every arm
        flag = {
            (r["basket"], r["start"], r["target"], r["max_dd"]): r["drawdown_feasible"]
            for r in hr
            if r["arm"] == "goal"
        }
        for arm in FIXED_ARMS + GOAL_ARMS:
            for f in (True, False):
                ar = [
                    r
                    for r in hr
                    if r["arm"] == arm and flag.get((r["basket"], r["start"], r["target"], r["max_dd"])) is f
                ]
                if ar:
                    out["by_feasibility"][f"{h}/{arm}/feasible={f}"] = _agg(ar)
    for model in ("conservative", "legacy"):
        for p in ("ew", "minvar"):
            rr = [r for r in risk if r["model"] == model and r["portfolio"] == p]
            if rr:
                out["risk_model"][f"{model}/{p}"] = {
                    "n": len(rr),
                    "qlike": float(np.mean([r["qlike"] for r in rr])),
                    "median_vol_ratio": float(np.median([r["vol_ratio"] for r in rr])),
                    "exceed_rate": float(np.mean([r["exceed"] for r in rr])),
                }
    return out


def _agg(rows, ci=False):
    if not rows:
        return {"n": 0}
    a = {
        "n": len(rows),
        "success": float(np.mean([r["success"] for r in rows])),
        "hit": float(np.mean([r["hit"] for r in rows])),
        "breach": float(np.mean([r["breach"] for r in rows])),
        "mean_return": float(np.mean([r["return"] for r in rows])),
        "median_return": float(np.median([r["return"] for r in rows])),
        "mean_vol": float(np.mean([r["vol"] for r in rows])),
        "mean_mdd": float(np.mean([r["mdd"] for r in rows])),
        "mean_shortfall": float(np.mean([r["shortfall"] for r in rows])),
        "mean_turnover": float(np.mean([r["turnover"] for r in rows])),
        "mean_cash": float(np.mean([r["avg_cash"] for r in rows])),
        "max_cash": float(np.max([r["max_cash"] for r in rows])),
    }
    if ci:
        for k in ("success", "hit", "breach"):
            a[k + "_ci90"] = _cluster_ci(rows, k)
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["run", "smoke"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    s = run(a.workers, smoke=a.command == "smoke")
    print(json.dumps(s["by_arm"], indent=1))


if __name__ == "__main__":
    main()
