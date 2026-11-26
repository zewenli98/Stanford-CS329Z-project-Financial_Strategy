"""Frozen-data preparation, purged event fitting and paired portfolio experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import asdict, replace
from datetime import UTC, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from .core import (
    FEATURES,
    PATTERNS,
    Document,
    EffectModel,
    Fact,
    Limits,
    compile_facts,
    detect_features,
    optimize,
    scenario_priority,
    settle_period,
)

ROOT = Path(__file__).resolve().parents[3]
LAB = ROOT / "runs/portfolio_lab"
BASKETS = {
    "diversified": ["AAPL", "MSFT", "JPM", "XOM", "JNJ", "PG", "CAT", "KO"],
    "technology": ["NVDA", "MSFT", "AAPL", "AMZN", "GOOGL", "META", "AMD", "AVGO"],
    "defensive": ["JNJ", "PG", "KO", "PEP", "WMT", "MRK", "MCD", "VZ"],
}
CAPS = {"diversified": 0.20, "technology": 0.30, "defensive": 0.16}
ARMS = ["buy_hold", "quant", "fixed", "adaptive", "exhaustive"]


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x).__name__)

    data = json.dumps(obj, ensure_ascii=False, indent=2, default=default, allow_nan=False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(data, encoding="utf-8")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cutoff(day):
    return (
        datetime.combine(datetime.fromisoformat(day).date(), time(9), ZoneInfo("America/New_York"))
        .astimezone(UTC)
        .isoformat()
    )


def baseline(close, t, horizon=20):
    hist = close[max(0, t - 127) : t]
    r = hist[1:] / hist[:-1] - 1
    if len(r) < 100:
        raise ValueError("insufficient pre-decision history")
    mu = np.clip(0.5 * r.mean(axis=0) * horizon, -0.04, 0.04)
    weights = np.exp(-np.log(2) * np.arange(len(r) - 1, -1, -1) / 42)
    weights /= weights.sum()
    center = r - weights @ r
    cov = (center * weights[:, None]).T @ center
    cov = (0.8 * cov + 0.2 * np.diag(np.diag(cov))) * 252 + np.eye(r.shape[1]) * 1e-9
    return mu, cov


def prepare(source):
    if (LAB / "plan.json").exists():
        raise RuntimeError("plan already exists; preparation refuses to overwrite it")
    source = Path(source)
    snapshot = source / "data/2023-11-01_2026-10-30"
    selection = json.loads(
        (source / "data/research100_v1/preparation.json").read_text(encoding="utf-8")
    )
    selected = selection["selection"]["symbols_in_liquidity_order"]
    bars = pl.read_parquet(snapshot / "market/daily_bars.parquet").filter(
        pl.col("symbol").is_in(selected)
    )
    dates = sorted(str(s) for s in bars["session"].unique())
    symbols = sorted(selected)
    opens = np.full((len(dates), len(symbols)), np.nan)
    closes = opens.copy()
    di = {d: i for i, d in enumerate(dates)}
    si = {s: i for i, s in enumerate(symbols)}
    for r in bars.select("symbol", "session", "open", "close").iter_rows(named=True):
        i, j = di[str(r["session"])], si[r["symbol"]]
        opens[i, j], closes[i, j] = r["open"], r["close"]
    # Fixed per-symbol exclusion before evaluation; all user basket holdings must remain.
    good = np.isfinite(opens).all(axis=0) & np.isfinite(closes).all(axis=0)
    excluded = [s for s, g in zip(symbols, good, strict=True) if not g]
    symbols = [s for s, g in zip(symbols, good, strict=True) if g]
    opens, closes = opens[:, good], closes[:, good]
    if not set(sum(BASKETS.values(), [])) <= set(symbols):
        raise ValueError("a fixed user holding has missing prices; cannot silently replace it")
    si = {s: i for i, s in enumerate(symbols)}
    split_audit = []
    for line in (
        (snapshot / "market/corporate_actions.jsonl").read_text(encoding="utf-8").splitlines()
    ):
        action = json.loads(line)
        if action["symbol"] not in si:
            continue
        t = int(np.searchsorted(dates, action["effective_at"][:10]))
        if t == 0 or t >= len(dates):
            continue
        ratio = closes[t, si[action["symbol"]]] / closes[t - 1, si[action["symbol"]]]
        continuous = abs(np.log(ratio)) < abs(np.log(ratio * action["ratio"]))
        split_audit.append(
            {
                "symbol": action["symbol"],
                "date": dates[t],
                "price_ratio": ratio,
                "already_split_adjusted": bool(continuous),
            }
        )
    if not all(a["already_split_adjusted"] for a in split_audit):
        raise ValueError("split adjustment unresolved")
    docs = {}
    for line in (snapshot / "company/evidence.jsonl").read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        if e["symbol"] not in si:
            continue
        p = snapshot / "company" / e["content_path"]
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8")
        expected = e.get("document_content_hash")
        if expected and hashlib.sha256(text.encode()).hexdigest() != expected:
            raise ValueError("source hash mismatch: " + e["evidence_id"])
        event_id = e.get("accession_number", e["evidence_id"])
        docs[e["evidence_id"]] = dict(
            document_id=e["evidence_id"],
            symbol=e["symbol"],
            available_at=e["available_at"],
            text=text,
            source_url=e["source_url"],
            event_id=event_id,
        )
    LAB.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(LAB / "prices.npz", opens=opens, closes=closes)
    dump(LAB / "corpus.json", docs)
    dump(
        LAB / "metadata.json",
        {
            "symbols": symbols,
            "dates": dates,
            "excluded_incomplete": excluded,
            "split_audit": split_audit,
            "price_basis": "split-adjusted prices, cash dividends omitted",
            "availability": "retrospective SEC accepted/available timestamps; not a live capture",
        },
    )
    start = int(np.searchsorted(dates, "2025-01-02"))
    decisions = list(range(start, len(dates) - 20, 20))
    plan = {
        "version": "portfolio_lab_v1",
        "created_at": datetime.now(UTC).isoformat(),
        "source_root": str(source),
        "source_sha256": {
            "market/daily_bars.parquet": sha(snapshot / "market/daily_bars.parquet"),
            "company/evidence.jsonl": sha(snapshot / "company/evidence.jsonl"),
        },
        "baskets": BASKETS,
        "caps": CAPS,
        "limits": asdict(Limits()),
        "training_label_end_before": "2025-01-01",
        "development_before": "2025-07-01",
        "decisions": [
            {
                "index": t,
                "date": dates[t],
                "split": "development" if dates[t] < "2025-07-01" else "holdout",
            }
            for t in decisions
        ],
        "research_assignments": 2,
        "stop_regret_bps": 2.0,
        "policy": "risk first, then max scenario regret per registered unit cost",
        "arms": ARMS,
        "seed": 329,
        "aggregate_paid_cap_usd": 20.0,
        "limitations": [
            "current-constituent survivorship",
            "revised vendor prices",
            "price return excludes dividends",
            "retrospective availability assumptions",
            "lexical event mentions are not causal surprises",
            "LLM historical knowledge leakage",
            "historical holdout is prospective to this experiment, not prospective to LLM training",
        ],
    }
    dump(LAB / "plan.json", plan)
    print(
        json.dumps(
            {
                "prepared": True,
                "stocks": len(symbols),
                "sessions": len(dates),
                "documents": len(docs),
                "decisions": len(decisions),
            }
        ),
        flush=True,
    )


class Dataset:
    def __init__(self):
        self.meta = json.loads((LAB / "metadata.json").read_text(encoding="utf-8"))
        self.plan = json.loads((LAB / "plan.json").read_text(encoding="utf-8"))
        z = np.load(LAB / "prices.npz")
        self.opens, self.closes = z["opens"], z["closes"]
        self.dates = self.meta["dates"]
        self.symbols = self.meta["symbols"]
        self.si = {s: i for i, s in enumerate(self.symbols)}
        self.documents = {
            k: Document(**v)
            for k, v in json.loads((LAB / "corpus.json").read_text(encoding="utf-8")).items()
        }
        self.by_symbol = {s: [] for s in self.symbols}
        for doc in self.documents.values():
            # First 9am decision cutoff at which the document could be used.
            day = int(np.searchsorted(self.dates, doc.available_at[:10]))
            while day < len(self.dates) and cutoff(self.dates[day]) < doc.available_at:
                day += 1
            if day < len(self.dates):
                self.by_symbol[doc.symbol].append((day, doc))
        for rows in self.by_symbol.values():
            rows.sort(key=lambda x: (x[0], x[1].document_id))

    def candidates(self, symbols, t):
        result = []
        for s in symbols:
            # Latest accession per holding is a research assignment; its exhibits form its corpus.
            rows = [(day, doc) for day, doc in self.by_symbol[s] if 0 <= t - day < 20]
            if not rows:
                continue
            last = max(rows, key=lambda x: (x[0], x[1].available_at))
            event_id = last[1].event_id
            docs = [doc for day, doc in rows if doc.event_id == event_id]
            result.append(
                {
                    "id": s + ":" + event_id,
                    "symbol": s,
                    "age": t - last[0],
                    "documents": docs,
                    "available_at": last[1].available_at,
                }
            )
        return result

    def feature_vector(self, s, t):
        latest = np.zeros(len(FEATURES))
        for day, doc in self.by_symbol[s]:
            if day > t:
                break
            if t - day >= 20:
                continue
            latest = np.maximum(latest, detect_features(doc.text) * max(0, 1 - (t - day) / 20))
        return latest


def train():
    ds = Dataset()
    rows = []
    targets = []
    groups = []
    # Non-overlapping 20-session outcomes, purged so every label ends before 2025.
    start = int(np.searchsorted(ds.dates, "2024-01-02"))
    for t in range(start, len(ds.dates) - 20, 20):
        if ds.dates[t + 20] >= "2025-01-01":
            break
        mu, _ = baseline(ds.closes, t)
        outcome = ds.opens[t + 20] / ds.opens[t] - 1
        for j, s in enumerate(ds.symbols):
            f = ds.feature_vector(s, t)
            rows.append(np.r_[1.0, f])
            targets.append(outcome[j] - mu[j])
            groups.append(ds.dates[t])
    X = np.asarray(rows)
    y = np.asarray(targets)
    ridge = np.diag([1e-6] + [10.0] * len(FEATURES))
    inverse = np.linalg.inv(X.T @ X + ridge)
    beta = inverse @ X.T @ y
    residual = y - X @ beta
    # Date-cluster sandwich SEs acknowledge simultaneous market shocks (not full coverage).
    meat = np.zeros_like(inverse)
    for g in sorted(set(groups)):
        mask = np.asarray(groups) == g
        score = X[mask].T @ residual[mask]
        meat += np.outer(score, score)
    variance = inverse @ meat @ inverse
    se = np.sqrt(np.maximum(0, np.diag(variance)))
    model = EffectModel(
        beta=beta[1:].tolist(),
        se=se[1:].tolist(),
        counts=(X[:, 1:] > 0).sum(axis=0).tolist(),
        fitted_through="2024-12-31",
    )
    dump(LAB / "event_model.json", asdict(model))
    dump(
        LAB / "training_audit.json",
        {
            "rows": len(y),
            "date_clusters": len(set(groups)),
            "first_decision": min(groups),
            "last_decision": max(groups),
            "features": FEATURES,
            "intercept_not_applied": float(beta[0]),
            "ridge": 10.0,
            "method": "ridge residual association, date-cluster sandwich error, no causal claim",
            "counts_are_stock_windows_not_independent_events": True,
            "model": asdict(model),
        },
    )
    print(
        json.dumps(
            {"trained_rows": len(y), "date_clusters": len(set(groups)), "model": asdict(model)}
        ),
        flush=True,
    )


def read_facts(question, ds):
    import re

    facts = []
    for doc in question["documents"]:
        for category in FEATURES:
            m = re.search(PATTERNS[category], doc.text, re.I)
            if m:
                start = max(0, m.start() - 80)
                end = min(len(doc.text), m.end() + 160)
                facts.append(
                    Fact(doc.document_id, category, doc.text[start:end], start, end, doc.sha256)
                )
    return facts


def run_research(
    ds, symbols, t, current, mu, cov, lim, model, policy, assignments=2, live=None, stop_bps=2.0
):
    candidates = ds.candidates(symbols, t)
    base = optimize(mu, cov, current, lim)
    if base.status != "optimal":
        return (
            base,
            [],
            {
                "stop": "infeasible" if base.status == "infeasible" else "solver_error",
                "assignments": 0,
                "accepted": 0,
                "rejected": 0,
            },
        )
    updated = mu.copy()
    sol = base
    facts = []
    inspected = set()
    events = []
    allowed = set()
    ages = {}
    accepted = []
    rejected = []
    limit = len(candidates) if policy == "exhaustive" else assignments
    for batch in range(limit):
        remaining = [q for q in candidates if q["id"] not in inspected]
        if not remaining:
            break
        scored = []
        for q in remaining:
            j = symbols.index(q["symbol"])
            radius = float(np.clip(np.max(np.abs(model.beta) + np.asarray(model.se)), 0.002, 0.02))
            decay = max(0, 1 - q["age"] / 20)
            result = scenario_priority(
                j,
                updated,
                cov,
                current,
                lim,
                np.asarray(sol.weights),
                [-radius * decay, 0, radius * decay],
            )
            scored.append({"id": q["id"], "symbol": q["symbol"], "age": q["age"], **result})
        if policy in ("adaptive", "live_adaptive"):
            ranked = sorted(scored, key=lambda s: (-int(s["risk_priority"]), -s["score"], s["id"]))
            if ranked[0]["regret"] < stop_bps / 1e4 and not ranked[0]["risk_priority"]:
                events.append(
                    {
                        "round": batch,
                        "action": "stop",
                        "reason": "decision_stable",
                        "candidates": scored,
                    }
                )
                return (
                    sol,
                    events,
                    {
                        "stop": "decision_stable",
                        "assignments": len(inspected),
                        "accepted": len(accepted),
                        "rejected": len(rejected),
                    },
                )
        else:
            ranked = sorted(scored, key=lambda s: (s["age"], s["id"]))
        selection = ranked[0]["id"]
        if live is not None and policy == "live_adaptive":
            choice = live.choose(ranked, events[-1:] if events else [], len(inspected), limit)
            if choice.get("action") == "stop":
                events.append(
                    {
                        "round": batch,
                        "action": "stop",
                        "reason": "agent_stop",
                        "agent": choice,
                        "candidates": scored,
                    }
                )
                return (
                    sol,
                    events,
                    {
                        "stop": "agent_stop",
                        "assignments": len(inspected),
                        "accepted": len(accepted),
                        "rejected": len(rejected),
                    },
                )
            if choice.get("question_id") in {s["id"] for s in ranked}:
                selection = choice["question_id"]
        question = next(q for q in remaining if q["id"] == selection)
        inspected.add(selection)
        for doc in question["documents"]:
            ages[doc.document_id] = question["age"]
        if live is None:
            new_facts = read_facts(question, ds)
            allowed.update(d.document_id for d in question["documents"])
            tool_trace = {"mode": "deterministic_lexical_fixture", "calls": []}
        else:
            new_facts, read_ids, tool_trace = live.research(question, cutoff(ds.dates[t]))
            allowed.update(read_ids)
        facts.extend(new_facts)
        delta, accepted, rejected = compile_facts(
            facts, ds.documents, cutoff(ds.dates[t]), ages, model, allowed
        )
        updated = mu + np.array([delta.get(s, 0) for s in symbols])
        previous = sol
        next_sol = optimize(updated, cov, current, lim)
        if next_sol.status == "optimal":
            sol = next_sol
        events.append(
            {
                "round": batch,
                "action": "research",
                "selected": selection,
                "candidates": scored,
                "tools": tool_trace,
                "new_fact_count": len(new_facts),
                "accepted": accepted,
                "rejected": rejected,
                "delta": delta,
                "mu_before": mu.tolist(),
                "mu_after": updated.tolist(),
                "weights_before": previous.weights,
                "solution_after": next_sol.to_dict(),
            }
        )
    return (
        sol,
        events,
        {
            "stop": "assignment_limit" if len(inspected) >= limit and candidates else "no_actions",
            "assignments": len(inspected),
            "accepted": len(accepted),
            "rejected": len(rejected),
        },
    )


def metrics(returns, cap):
    r = np.asarray(returns)
    if len(r) == 0:
        return {}
    wealth = np.cumprod(1 + r)
    dd = wealth / np.maximum.accumulate(np.r_[1, wealth])[1:] - 1
    rolling = [float(np.std(r[i - 19 : i + 1], ddof=1) * np.sqrt(252)) for i in range(19, len(r))]
    return {
        "observations": len(r),
        "price_return_net_fees": float(wealth[-1] - 1),
        "annualized_price_growth": float(wealth[-1] ** (252 / len(r)) - 1),
        "realized_annual_vol": float(np.std(r, ddof=1) * np.sqrt(252)),
        "max_drawdown": float(dd.min()),
        "rolling20_vol_exceed_rate": float(np.mean(np.array(rolling) > cap)) if rolling else None,
    }


def backtest():
    ds = Dataset()
    model = EffectModel(**json.loads((LAB / "event_model.json").read_text(encoding="utf-8")))
    outdir = LAB / "deterministic"
    outdir.mkdir(exist_ok=True)
    results = []
    logs = []
    paths = {}
    for basket, symbols in BASKETS.items():
        idx = [ds.si[s] for s in symbols]
        close = ds.closes[:, idx]
        op = ds.opens[:, idx]
        lim = replace(Limits(), annual_vol=CAPS[basket])
        for arm in ARMS:
            current = np.full(len(idx), 1 / len(idx))
            all_daily = []
            stages = []
            dates = []
            infeasible = 0
            errors = 0
            turnover = []
            assigns = 0
            for decision in ds.plan["decisions"]:
                t = decision["index"]
                mu, cov = baseline(close, t)
                if arm == "buy_hold":
                    sol = None
                    w = current
                    fee = 0
                    trace = []
                    summary = {"assignments": 0, "stop": "buy_hold"}
                elif arm == "quant":
                    sol = optimize(mu, cov, current, lim)
                    trace = []
                    summary = {"assignments": 0, "stop": "no_research"}
                else:
                    sol, trace, summary = run_research(
                        ds, symbols, t, current, mu, cov, lim, model, arm
                    )
                if sol is not None and sol.status == "optimal":
                    w = np.asarray(sol.weights)
                    fee = sol.fee_fraction
                    turnover.append(sol.turnover)
                elif sol is not None:
                    infeasible += sol.status == "infeasible"
                    errors += sol.status == "solver_error"
                    # A failed allocation is not silently repaired; retain holdings and FLAG it.
                    w = current
                    fee = 0
                    turnover.append(0)
                else:
                    turnover.append(0)
                assigns += summary["assignments"]
                current_before = current.copy()
                future = op[t + 1 : t + 21] / op[t : t + 20] - 1
                current, dayreturns = settle_period(w, future, fee)
                all_daily.extend(dayreturns.tolist())
                stages.extend([decision["split"]] * 20)
                dates.extend(ds.dates[t : t + 20])
                logs.append(
                    {
                        "basket": basket,
                        "arm": arm,
                        "date": ds.dates[t],
                        "split": decision["split"],
                        "current_before": current_before.tolist(),
                        "solution": sol.to_dict() if sol else None,
                        "research": summary,
                        "trace": trace,
                        "realized_period_return": float(np.prod(1 + dayreturns) - 1),
                    }
                )
            paths[basket + ":" + arm] = {"dates": dates, "returns": all_daily, "splits": stages}
            for split in ("development", "holdout"):
                r = [x for x, s in zip(all_daily, stages, strict=True) if s == split]
                results.append(
                    {
                        "basket": basket,
                        "arm": arm,
                        "split": split,
                        "cap": lim.annual_vol,
                        **metrics(r, lim.annual_vol),
                        "infeasible_periods_all": int(infeasible),
                        "solver_errors_all": int(errors),
                        "one_way_turnover_all": float(sum(turnover)),
                        "research_assignments_all": assigns,
                    }
                )
            print(
                json.dumps(
                    {"done": basket + ":" + arm, "infeasible": infeasible, "errors": errors}
                ),
                flush=True,
            )
    dump(outdir / "summary.json", results)
    dump(outdir / "paths.json", paths)
    dump(outdir / "decisions.json", logs)
    print(json.dumps({"backtest_complete": True, "decisions": len(logs)}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "train", "backtest"])
    p.add_argument("--source", default=os.environ.get("PORTFOLIO_SOURCE_ROOT", ""))
    a = p.parse_args()
    {"prepare": lambda: prepare(a.source), "train": train, "backtest": backtest}[a.stage]()


if __name__ == "__main__":
    main()
