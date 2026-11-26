"""Daily time/event/watch portfolio replay with genuinely separate paid-study budget."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from .core import (
    FEATURES,
    EffectModel,
    Limits,
    compile_facts,
    optimize,
    scenario_priority,
)
from .cycle_agent import CycleClient, default_watches, watch_menu
from .cycle_data import CYCLE, align_nasdaq
from .cycle_model import RiskSetting, market_inputs, return_target
from .live import DollarLedger
from .study import BASKETS, LAB, ROOT, Dataset, cutoff, dump, read_facts
from .triggers import EventStore, MarketEvent, MarketScheduler, instant, stamp

ARMS = (
    "buy_hold",
    "daily_quant",
    "weekly_quant",
    "scheduled_research",
    "event_research",
    "watched_agent",
)


def source_hashes():
    return {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((ROOT / "src/financial_strategy/portfolio").glob("*.py"))
    }


def prepare():
    CYCLE.mkdir(parents=True, exist_ok=True)
    if (CYCLE / "plan.json").exists():
        raise RuntimeError("new study plan already exists")
    meta = json.loads((LAB / "metadata.json").read_text(encoding="utf-8"))
    index = align_nasdaq(meta["dates"])
    np.save(CYCLE / "nasdaq_aligned.npy", index)
    users = []
    rng = np.random.default_rng(20261125)
    for basket, symbols in BASKETS.items():
        tilted = rng.dirichlet(np.full(len(symbols), 12.0))
        assert tilted.min() > 0.02 and tilted.max() < 0.35
        for multiple in (1.0, 1.25, 1.5):
            for seed in (0, 1):
                users.append(
                    {
                        "id": basket + "_r" + str(multiple).replace(".", "p") + "_s" + str(seed),
                        "basket": basket,
                        "symbols": symbols,
                        "risk_multiple": multiple,
                        "seed": seed,
                        "initial_weights": np.full(len(symbols), 1 / len(symbols)).tolist()
                        if seed == 0
                        else tilted.tolist(),
                    }
                )
    dates = meta["dates"]
    start = int(np.searchsorted(dates, "2025-01-02"))
    live_start = int(np.searchsorted(dates, "2026-04-01"))
    plan = {
        "version": "portfolio_cycle_v2",
        "created_at": datetime.now(UTC).isoformat(),
        "deadline_utc": "2026-11-26T11:08:43+00:00",
        "aggregate_paid_cap_usd": 20.0,
        "users": users,
        "arms": ARMS,
        "start": start,
        "end": len(dates) - 1,
        "live_start": live_start,
        "live_users": [u["id"] for u in users if u["seed"] == 0],
        "live_arms": ["scheduled_research", "watched_agent"],
        "risk_floor_quantile": 0.25,
        "risk_setting": "user chooses a relative multiplier >=1; current floor recalculated daily",
        "absolute_mode": (
            "absolute submitted cap below current floor is rejected, never silently raised"
        ),
        "nasdaq_target_slope": 0.08,
        "horizon_sessions": 20,
        "research_assignments": 1,
        "daily_agent_limit": 1,
        "event_cooldown_sessions": 2,
        "watch_limit": 3,
        "execution": (
            "09:00 NY information cutoff, trade at following 09:30 open; mark daily closes"
        ),
        "initial_wealth": 100000,
        "training_labels_end_before": "2025-01-01",
        "evaluation_boundary": "2025-07-01",
        "historical_reuse": True,
        "limitations": [
            "reused historical evaluation, no confirmatory superiority claim",
            "cash dividends omitted; split-adjusted vendor prices may be revised",
            "current-constituent survivorship; retrospective source availability",
            "LLM may know historical outcomes; tools do not expose them",
            "daily observation grid cannot measure real intraday response latency",
            (
                "higher risk raises targets and feasible expected-return frontier, "
                "not guaranteed realized returns"
            ),
        ],
        "source_hashes_at_registration": source_hashes(),
    }
    dump(CYCLE / "plan.json", plan)
    # Fresh catalog and ledger; no calls or charges from the previous $20 authorization.
    import httpx
    from dotenv import load_dotenv

    load_dotenv(Path(os.environ["PORTFOLIO_SOURCE_ROOT"]) / ".env", override=False)
    old = json.loads((LAB / "provider_preflight.json").read_text(encoding="utf-8"))
    with httpx.Client(timeout=45) as client:
        r = client.get("https://openrouter.ai/api/v1/models")
        r.raise_for_status()
    model = next(m for m in r.json()["data"] if m["id"] == old["model"]["id"])
    if "tools" not in model.get("supported_parameters", []):
        raise ValueError("tools unavailable")
    record = {
        "time": datetime.now(UTC).isoformat(),
        "model": {k: model[k] for k in ("id", "pricing", "supported_parameters")},
        "budget_cap_usd": 20.0,
        "max_output_tokens": 1800,
        "max_request_bytes": 60000,
        "deadline_utc": "2026-11-26T11:00:00+00:00",
    }
    dump(CYCLE / "provider_preflight.json", record)
    DollarLedger(CYCLE / "cost_ledger.json")
    print(
        json.dumps(
            {
                "users": len(users),
                "daily_sessions": len(dates) - start,
                "live_start": dates[live_start],
                "live_users": len(plan["live_users"]),
                "model": model["id"],
            }
        ),
        flush=True,
    )


def train():
    ds = Dataset()
    index = np.load(CYCLE / "nasdaq_aligned.npy")
    rows = []
    targets = []
    groups = []
    start = max(127, int(np.searchsorted(ds.dates, "2024-01-02")))
    for t in range(start, len(ds.dates) - 20, 20):
        if ds.dates[t + 20] >= "2025-01-01":
            break
        mu, *_ = market_inputs(ds.closes, index, t)
        outcome = ds.opens[t + 20] / ds.opens[t] - 1
        for j, symbol in enumerate(ds.symbols):
            rows.append(np.r_[1, ds.feature_vector(symbol, t)])
            targets.append(outcome[j] - mu[j])
            groups.append(ds.dates[t])
    x = np.asarray(rows)
    y = np.asarray(targets)
    inv = np.linalg.inv(x.T @ x + np.diag([1e-6] + [10.0] * len(FEATURES)))
    beta = inv @ x.T @ y
    residual = y - x @ beta
    meat = np.zeros_like(inv)
    for group in sorted(set(groups)):
        mask = np.asarray(groups) == group
        score = x[mask].T @ residual[mask]
        meat += np.outer(score, score)
    se = np.sqrt(np.maximum(0, np.diag(inv @ meat @ inv)))
    model = EffectModel(
        beta[1:].tolist(), se[1:].tolist(), (x[:, 1:] > 0).sum(axis=0).tolist(), "2024-12-31"
    )
    dump(CYCLE / "event_model.json", asdict(model))
    dump(
        CYCLE / "training.json",
        {
            "rows": len(y),
            "date_clusters": len(set(groups)),
            "last_decision": max(groups),
            "model": asdict(model),
            "features": FEATURES,
            "basis": "ridge association in residuals from the new Nasdaq-anchored base model",
        },
    )
    print(json.dumps({"trained": len(y), "date_clusters": len(set(groups))}), flush=True)


class CycleData:
    def __init__(self):
        self.ds = Dataset()
        self.plan = json.loads((CYCLE / "plan.json").read_text(encoding="utf-8"))
        self.index = np.load(CYCLE / "nasdaq_aligned.npy")
        self.model = EffectModel(
            **json.loads((CYCLE / "event_model.json").read_text(encoding="utf-8"))
        )
        self.model_cache = {}
        self.doc_day = {
            doc.document_id: day for rows in self.ds.by_symbol.values() for day, doc in rows
        }
        self.filings = {}
        for symbol, rows in self.ds.by_symbol.items():
            for day, doc in rows:
                key = (day, symbol, doc.event_id)
                self.filings.setdefault(
                    key,
                    {
                        "key": symbol + ":" + doc.event_id,
                        "symbol": symbol,
                        "available_at": doc.available_at,
                        "documents": [],
                    },
                )["documents"].append(doc.document_id)
        self.daily_filings = {}
        for (day, _, _), event in self.filings.items():
            self.daily_filings.setdefault(day, []).append(event)
        for basket, symbols in BASKETS.items():
            idx = [self.ds.si[s] for s in symbols]
            close = self.ds.closes[:, idx]
            for t in range(self.plan["start"], self.plan["end"] + 1):
                self.model_cache[(basket, t)] = market_inputs(close, self.index, t)


def summarize_path(records):
    r = np.array([d["return"] for d in records])
    wealth = np.cumprod(1 + r)
    peak = np.maximum.accumulate(np.r_[1, wealth])[1:]
    vols = np.array(
        [
            np.std(r[i - 19 : i + 1], ddof=1) * np.sqrt(252) if i >= 19 else np.nan
            for i in range(len(r))
        ]
    )
    caps = np.array([d["cap"] for d in records])
    forecasts = np.array([d["forecast_vol"] for d in records])
    target_path = np.cumprod([1 + d["target_daily"] for d in records])
    return {
        "sessions": len(r),
        "return": float(wealth[-1] - 1),
        "annual_growth": float(wealth[-1] ** (252 / len(r)) - 1),
        "annual_vol": float(np.std(r, ddof=1) * np.sqrt(252)),
        "max_drawdown": float(np.min(wealth / peak - 1)),
        "mean_forecast_vol": float(np.mean(forecasts)),
        "mean_cap": float(np.mean(caps)),
        "min_cap": float(np.min(caps)),
        "max_cap": float(np.max(caps)),
        "mean_floor": float(np.mean([d["floor"] for d in records])),
        "rolling20_exceed_rate": float(np.mean(vols[19:] > caps[19:])) if len(r) >= 20 else None,
        "mean_annual_target": float(np.mean([d["target_annual"] for d in records])),
        "target_path_return": float(target_path[-1] - 1),
        "agent_wakes": sum(d["agent_wake"] for d in records),
        "research_assignments": sum(d["research_assignments"] for d in records),
        "trade_count": sum(d["traded"] for d in records),
        "one_way_turnover": float(sum(d["actual_turnover"] for d in records)),
        "fees_fraction_sum": float(sum(d["fee"] for d in records)),
        "infeasible_days": sum(d["status"] == "infeasible" for d in records),
        "solver_errors": sum(d["status"] == "solver_error" for d in records),
        "invalid_settings": sum(d["status"] == "risk_setting_below_floor" for d in records),
        "target_unattainable_days": sum(not d["target_feasible"] for d in records),
        "watch_fires": sum("watch_fired" in d["reasons"] for d in records),
        "event_wakes": sum("company_filing" in d["reasons"] and d["agent_wake"] for d in records),
        "execution_rejections": sum(d["execution_rejected"] for d in records),
    }


def research_cycle(
    data, user, t, current, mu, cov, lim, memory, inspected, client, snapshot, as_of=None
):
    ds = data.ds
    symbols = user["symbols"]
    now = stamp(as_of) if as_of is not None else cutoff(ds.dates[t])
    model = data.model
    # Rebuild from persistent accepted facts; stale events expire without repeated additions.
    memory = {k: f for k, f in memory.items() if 0 <= t - data.doc_day[f.document_id] < 20}

    def compile_now():
        ages = {f.document_id: t - data.doc_day[f.document_id] for f in memory.values()}
        return compile_facts(list(memory.values()), ds.documents, now, ages, model, set(ages))

    delta, accepted, rejected = compile_now()
    updated = mu + np.array([delta.get(s, 0) for s in symbols])
    solution = optimize(updated, cov, current, lim)
    trace = []
    used = 0
    if solution.status != "optimal":
        return solution, memory, inspected, trace, used, accepted
    candidates = []
    for question in ds.candidates(symbols, t):
        if question["id"] in inspected:
            continue
        eligible = [d for d in question["documents"] if instant(d.available_at) <= instant(now)]
        if eligible:
            candidates.append(dict(question, documents=eligible))
    if not candidates:
        return solution, memory, inspected, trace, used, accepted
    ranked = []
    radius = float(np.clip(np.max(np.abs(model.beta) + np.asarray(model.se)), 0.002, 0.02))
    for q in candidates:
        shift = radius * max(0, 1 - q["age"] / 20)
        impact = scenario_priority(
            symbols.index(q["symbol"]),
            updated,
            cov,
            current,
            lim,
            np.asarray(solution.weights),
            [-shift, 0, shift],
        )
        ranked.append({"id": q["id"], "symbol": q["symbol"], "age": q["age"], **impact})
    ranked.sort(key=lambda r: (-r["score"], r["id"]))
    if ranked[0]["regret"] < 0.0002:
        trace.append({"action": "stop", "reason": "decision_stable", "candidates": ranked})
        return solution, memory, inspected, trace, used, accepted
    selection = ranked[0]["id"]
    if client is not None:
        client.snapshot = snapshot
        choice = client.choose(ranked, [], 0, 1)
        trace.append({"action": "plan", "choice": choice})
        if choice["action"] == "stop":
            return solution, memory, inspected, trace, used, accepted
        selection = choice["question_id"]
    q = next(q for q in candidates if q["id"] == selection)
    inspected.add(selection)
    used = 1
    if client is None:
        facts = read_facts(q, ds)
        tools = {"mode": "deterministic_lexical_fixture", "calls": []}
    else:
        facts, _, tools = client.research(q, now, max_turns=5)
    for fact in facts:
        memory[(fact.document_id, fact.category)] = fact
    delta, accepted, rejected = compile_now()
    updated = mu + np.array([delta.get(s, 0) for s in symbols])
    after = optimize(updated, cov, current, lim)
    if after.status == "optimal":
        solution = after
    trace.append(
        {
            "action": "research",
            "selected": selection,
            "candidates": ranked,
            "tools": tools,
            "accepted": accepted,
            "rejected": rejected,
            "delta": delta,
            "mu_after": updated.tolist(),
            "solution": after.to_dict(),
        }
    )
    return solution, memory, inspected, trace, used, accepted


def simulate(data, user, arm, paid=False, start_override=None, end_override=None):
    ds = data.ds
    plan = data.plan
    symbols = user["symbols"]
    pid = user["id"]
    label = ("live" if paid else "deterministic") + ("_smoke" if end_override is not None else "")
    directory = CYCLE / label
    directory.mkdir(parents=True, exist_ok=True)
    outfile = directory / (pid + "__" + arm + ".json")
    if outfile.exists():
        return json.loads(outfile.read_text(encoding="utf-8"))
    idx = [ds.si[s] for s in symbols]
    start = (
        start_override
        if start_override is not None
        else (plan["live_start"] if paid else plan["start"])
    )
    end = end_override if end_override is not None else plan["end"]
    statefile = (
        CYCLE
        / "states"
        / (pid + "__" + arm + "__" + label + "__" + str(time.time_ns()) + ".sqlite")
    )
    store = EventStore(statefile)
    scheduler = MarketScheduler(store, ds.dates)
    risk = RiskSetting(value=user["risk_multiple"])
    weights = np.asarray(user["initial_weights"], dtype=float).copy()
    last_target = weights.copy()
    memory = {}
    inspected = set()
    records = []
    decisions = []
    last_wake = -100
    previous_gap = None
    client = None
    model_errors = []
    if paid:
        client = CycleClient(CYCLE, {"portfolio_id": pid, "arm": arm})
    began = time.monotonic()
    try:
        for t in range(start, end + 1):
            now = cutoff(ds.dates[t])
            current = weights.copy()
            mu, cov, reference, beta = data.model_cache[(user["basket"], t)]
            setting = risk.resolve(cov)
            cap = setting["cap"]
            floor = setting["floor"]
            target = return_target(reference, cap)
            lim = replace(Limits(), annual_vol=cap, max_turnover=0.34)
            # Expire persistent facts before every diagnostic, including days without agent calls.
            memory = {k: f for k, f in memory.items() if 0 <= t - data.doc_day[f.document_id] < 20}
            ages = {f.document_id: t - data.doc_day[f.document_id] for f in memory.values()}
            delta, accepted, _ = compile_facts(
                list(memory.values()), ds.documents, now, ages, data.model, set(ages)
            )
            effective = mu + np.array([delta.get(s, 0) for s in symbols])
            diagnostic = optimize(effective, cov, current, lim) if setting["valid"] else None
            forecast = float(np.sqrt(current @ cov @ current))
            gap = max(0.0, target["horizon"] - float(current @ effective))
            metrics = {
                "forecast_vol": forecast,
                "weight_drift": float(np.max(np.abs(current - last_target))),
                "target_shortfall": gap,
                "nasdaq_vol": reference["annual_vol"],
                "risk_cap": cap,
            }
            scheduler.tick(pid, now)
            filings = [f for f in data.daily_filings.get(t, []) if f["symbol"] in symbols]
            for f in filings:
                store.ingest(
                    pid,
                    MarketEvent(
                        "filing:" + f["key"],
                        "company_filing",
                        f["available_at"],
                        f["symbol"],
                        1,
                        {"event_id": f["key"], "document_ids": f["documents"]},
                    ),
                    now,
                )
            risk_bad = forecast > cap + 1e-5
            if risk_bad:
                store.ingest(
                    pid,
                    MarketEvent(
                        "risk:" + ds.dates[t],
                        "risk_breach",
                        now,
                        priority=3,
                        payload={"forecast_vol": forecast, "cap": cap},
                    ),
                    now,
                )
            if previous_gap is not None and gap > max(0.004, previous_gap + 0.003):
                store.ingest(
                    pid,
                    MarketEvent(
                        "target:" + ds.dates[t],
                        "target_gap",
                        now,
                        priority=1,
                        payload={"shortfall": gap},
                    ),
                    now,
                )
            fired = (
                store.evaluate_watches(pid, now, metrics, filings) if arm == "watched_agent" else []
            )
            pending = store.pending(pid, now)
            reasons = sorted({e["kind"] for e in pending})
            weekly = "weekly_review" in reasons or t == start
            news = "company_filing" in reasons
            watch = "watch_fired" in reasons
            cooled = t - last_wake >= plan["event_cooldown_sessions"]
            wake = (
                arm == "daily_quant"
                or (arm != "buy_hold" and (weekly or risk_bad))
                or (arm in ("event_research", "watched_agent") and news and cooled)
                or (arm == "watched_agent" and watch)
            )
            agent_wake = bool(
                wake and arm in ("scheduled_research", "event_research", "watched_agent")
            )
            solution = diagnostic
            proposed = current.copy()
            trace = []
            assigned = 0
            registered = 0
            followup = {}
            publication = None
            execution_late = False
            if wake and setting["valid"]:
                claim = store.claim(pid, now, lease_seconds=1800)
                if claim is None:
                    raise RuntimeError("single-controller claim unexpectedly unavailable")
                cycle_started = time.monotonic()
                snapshot = {
                    "portfolio_id": pid,
                    "date": ds.dates[t],
                    "symbols": symbols,
                    "current_weights": current.tolist(),
                    "trigger_reasons": reasons,
                    "risk_setting": setting,
                    "nasdaq_reference": reference,
                    "return_target": target,
                    "metrics": metrics,
                    "existing_watches": [
                        {"condition": json.loads(w["condition"]), "active": w["active"]}
                        for w in store.snapshot(pid)["watches"]
                        if w["active"]
                    ][:8],
                }
                selected_symbol = None
                if agent_wake and diagnostic.status == "optimal":
                    try:
                        if client:
                            client.snapshot = snapshot
                        solution, memory, inspected, trace, assigned, accepted = research_cycle(
                            data,
                            user,
                            t,
                            current,
                            mu,
                            cov,
                            lim,
                            memory,
                            inspected,
                            client,
                            snapshot,
                        )
                        researched = [e for e in trace if e["action"] == "research"]
                        if researched:
                            selected_symbol = researched[-1]["selected"].split(":")[0]
                    except Exception as exc:
                        model_errors.append(
                            {
                                "date": ds.dates[t],
                                "type": type(exc).__name__,
                                "message": str(exc)[:200],
                            }
                        )
                        trace.append({"action": "error", "reason": str(exc)[:200]})
                        solution = diagnostic
                if solution is not None and solution.status == "optimal":
                    proposed = np.asarray(solution.weights)
                if arm == "watched_agent":
                    future = [cutoff(d) for d in ds.dates[t + 1 : t + 16]]
                    menu = watch_menu(now, symbols, metrics, future)
                    if client:
                        try:
                            client.snapshot = snapshot
                            watches, followup = client.register_followups(
                                menu,
                                {
                                    "research_assignments": assigned,
                                    "accepted_categories": sorted(
                                        {a["fact"]["category"] for a in accepted}
                                    ),
                                    "selected_symbol": selected_symbol,
                                    "forecast_target_met": bool(
                                        solution
                                        and solution.net_expected_return is not None
                                        and solution.net_expected_return >= target["horizon"]
                                    ),
                                },
                            )
                        except Exception as exc:
                            watches = []
                            followup = {"source": "model_error", "error": str(exc)[:200]}
                            model_errors.append(
                                {
                                    "date": ds.dates[t],
                                    "type": type(exc).__name__,
                                    "message": str(exc)[:200],
                                }
                            )
                    else:
                        watches = default_watches(menu, selected_symbol)
                        followup = {"source": "deterministic_fixture"}
                else:
                    watches = []
                elapsed = time.monotonic() - cycle_started
                completed_at = stamp(instant(now) + timedelta(seconds=elapsed))
                execution_late = elapsed >= 1800
                publication = store.complete(
                    claim,
                    completed_at,
                    {
                        "status": solution.status if solution else "risk_setting_below_floor",
                        "target": target,
                        "proposed_weights": proposed.tolist(),
                    },
                    watches,
                    symbols,
                    metrics,
                )
                if not publication["published"]:
                    proposed = current.copy()
                registered = publication.get("registered", 0)
                decisions.append(
                    {
                        "date": ds.dates[t],
                        "cutoff": now,
                        "completed_at": completed_at,
                        "agent_wake": agent_wake,
                        "reasons": reasons,
                        "metrics": metrics,
                        "current_weights": current.tolist(),
                        "risk": setting,
                        "target": target,
                        "mu": mu.tolist(),
                        "covariance": cov.tolist(),
                        "reference": reference,
                        "solution": solution.to_dict() if solution else None,
                        "research": trace,
                        "followup": followup,
                        "watches": watches,
                        "publication": publication,
                        "latency_seconds": elapsed,
                    }
                )
                last_wake = t
            # Simulated fill uses the true opening price ONLY after all decisions are fixed.
            overnight = ds.opens[t, idx] / ds.closes[t - 1, idx]
            overnight_growth = float(current @ overnight)
            at_open = current * overnight / overnight_growth
            intent = bool(
                wake
                and solution is not None
                and solution.status == "optimal"
                and publication
                and publication["published"]
                and not np.allclose(proposed, current, atol=1e-8)
            )
            actual_turnover = float(np.abs(proposed - at_open).sum() / 2) if intent else 0.0
            rejection = bool(intent and (actual_turnover > 0.35 + 1e-9 or execution_late))
            if intent and not rejection:
                executed = proposed
                last_target = proposed.copy()
                fee = 2 * 0.001 * actual_turnover
            else:
                executed = at_open
                fee = 0.0
                actual_turnover = 0.0
            intraday = ds.closes[t, idx] / ds.opens[t, idx]
            intraday_growth = float(executed @ intraday)
            daily_return = overnight_growth * (1 - fee) * intraday_growth - 1
            weights = executed * intraday / intraday_growth
            forecast_post = float(np.sqrt(executed @ cov @ executed))
            target_feasible = bool(
                solution is not None
                and solution.status == "optimal"
                and solution.net_expected_return >= target["horizon"] - 1e-10
            )
            status = solution.status if solution else "risk_setting_below_floor"
            records.append(
                {
                    "date": ds.dates[t],
                    "return": daily_return,
                    "nasdaq_return": float(data.index[t] / data.index[t - 1] - 1),
                    "cap": cap,
                    "floor": floor,
                    "risk_multiple": user["risk_multiple"],
                    "forecast_vol": forecast_post,
                    "target_annual": target["annual"],
                    "target_horizon": target["horizon"],
                    "target_daily": float(np.expm1(np.log1p(target["annual"]) / 252)),
                    "target_feasible": target_feasible,
                    "agent_wake": agent_wake,
                    "research_assignments": assigned,
                    "traded": bool(intent and not rejection),
                    "actual_turnover": actual_turnover,
                    "fee": fee,
                    "status": status,
                    "execution_rejected": rejection,
                    "reasons": reasons if wake else [],
                    "registered_watches": registered,
                    "watch_fires_today": len(fired),
                    "weights_at_close": weights.tolist(),
                    "split": "development" if ds.dates[t] < "2025-07-01" else "evaluation",
                }
            )
            previous_gap = gap
        summary = summarize_path(records)
        eval_records = [r for r in records if r["split"] == "evaluation"]
        evaluation = summarize_path(eval_records) if len(eval_records) > 20 else None
        hits = []
        for i in range(0, len(records) - 19, 20):
            realized = float(np.prod([1 + d["return"] for d in records[i : i + 20]]) - 1)
            hits.append(realized >= records[i]["target_horizon"])
        summary["target_hit_rate_20d"] = float(np.mean(hits)) if hits else None
        result = {
            "user": user,
            "arm": arm,
            "paid": paid,
            "status": "completed",
            "start": ds.dates[start],
            "end": ds.dates[end],
            "summary": summary,
            "evaluation": evaluation,
            "records": records,
            "decisions": decisions,
            "model_errors": model_errors,
            "state_file": str(statefile),
            "state_counts": {k: len(v) for k, v in store.snapshot(pid).items()},
            "elapsed_seconds": time.monotonic() - began,
        }
        dump(outfile, result)
        print(
            json.dumps(
                {
                    "finished": pid,
                    "arm": arm,
                    "paid": paid,
                    "vol": summary["annual_vol"],
                    "return": summary["return"],
                    "wakes": summary["agent_wakes"],
                    "errors": len(model_errors),
                }
            ),
            flush=True,
        )
        return result
    finally:
        if client:
            client.client.close()


def run_study(paid=False, workers=3, smoke=False):
    data = CycleData()
    plan = data.plan
    users = [u for u in plan["users"] if not paid or u["id"] in plan["live_users"]]
    arms = plan["live_arms"] if paid else plan["arms"]
    if smoke:
        users = users[:1]
        arms = ["watched_agent"]
    jobs = [(u, a) for u in users for a in arms]
    results = []
    with ThreadPoolExecutor(max_workers=min(3, workers)) as pool:
        futures = {
            pool.submit(
                simulate,
                data,
                u,
                a,
                paid,
                plan["live_start"] if paid else plan["start"],
                (plan["live_start"] if paid else plan["start"]) + 9 if smoke else None,
            ): (u["id"], a)
            for u, a in jobs
        }
        for f in as_completed(futures):
            job = futures[f]
            try:
                r = f.result()
                results.append(
                    {"id": job[0], "arm": job[1], "status": "completed", "summary": r["summary"]}
                )
            except Exception as exc:
                failure = {
                    "id": job[0],
                    "arm": job[1],
                    "status": "failed",
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
                results.append(failure)
                print(json.dumps(failure), flush=True)
    suffix = (
        (("live_" if paid else "") + "smoke") if smoke else ("live" if paid else "deterministic")
    )
    dump(CYCLE / (suffix + "_summary.json"), results)
    if any(r["status"] == "failed" for r in results):
        raise RuntimeError("study has failed jobs")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "train", "smoke", "backtest", "live", "live-smoke"])
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    if a.stage == "prepare":
        prepare()
    elif a.stage == "train":
        train()
    else:
        run_study(a.stage.startswith("live"), a.workers, "smoke" in a.stage)


if __name__ == "__main__":
    main()
