"""Bounded real-LLM semantic analogue experiment, with a separate $1 ledger."""
# ruff: noqa: E402

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")
os.environ.setdefault(
    "PORTFOLIO_SOURCE_ROOT", r"C:\Users\71761\Desktop\Stanford-CS329Z-project-Financial_Strategy"
)

import httpx
import numpy as np

from financial_strategy.portfolio.analogues import EventQuery, HistoricalCase, estimate, retrieve
from financial_strategy.portfolio.core import Limits, diagnostics, optimize
from financial_strategy.portfolio.cycle_model import RiskSetting, market_inputs
from financial_strategy.portfolio.live import DollarLedger, PaidClient
from financial_strategy.portfolio.semantic_analogues import (
    FIELDS,
    SemanticResearchAgent,
    profile_event,
    semantic_matches,
)
from financial_strategy.portfolio.study import BASKETS, Dataset, dump, sha
from financial_strategy.portfolio.triggers import EventStore, MarketEvent, instant, stamp

OUT = ROOT / "runs/event_semantic_v1"
OLD = ROOT / "runs/event_analogue_v1"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def case_from_dict(raw):
    e = raw["event"]
    query = EventQuery(
        **(
            e
            | {
                "tags": tuple(e["tags"]),
                "state": tuple(e["state"]),
                "source_ids": tuple(e["source_ids"]),
            }
        )
    )
    return HistoricalCase(
        query, raw["outcome_end_index"], raw["outcome_available_at"], raw["residual_return"]
    )


def diverse_pool(query, bank):
    candidates = retrieve(query, bank, 48)
    blocks = defaultdict(list)
    for m in candidates:
        blocks[m.case.event.decision_index // 40].append(m.case)
    result = []
    while len(result) < 16 and any(blocks.values()):
        for rows in blocks.values():
            if rows and len(result) < 16:
                result.append(rows.pop(0))
    return result


def prepare(bank):
    OUT.mkdir(parents=True, exist_ok=True)
    plan_path = OUT / "plan.json"
    if plan_path.exists():
        return load(plan_path)
    allocations = load(OLD / "allocations.json")
    chosen = []
    lookup = {c.event.key: c for c in bank}
    for basket in BASKETS:
        rows = [r for r in allocations if r["basket"] == basket]
        for j in (len(rows) // 3, 2 * len(rows) // 3):
            r = rows[j]
            query = lookup[r["query"]].event
            chosen.append(
                {
                    "basket": basket,
                    "query_id": query.key,
                    "pool_ids": [c.event.key for c in diverse_pool(query, bank)],
                }
            )
    with httpx.Client(timeout=45) as client:
        catalog = client.get("https://openrouter.ai/api/v1/models")
        catalog.raise_for_status()
        model = next(m for m in catalog.json()["data"] if m["id"] == "openai/gpt-5.4-mini")
    for field in ("prompt", "completion"):
        if not 0 < float(model["pricing"][field]) < 0.00001:
            raise ValueError("model pricing outside this small-experiment bound")
    now = datetime.now(UTC)
    preflight = {
        "time": now.isoformat(),
        "model": {k: model[k] for k in ("id", "pricing", "supported_parameters")},
        "budget_cap_usd": 1.0,
        "deadline_utc": (now + timedelta(minutes=45)).isoformat(),
        "max_request_bytes": 60000,
        "max_output_tokens": 1800,
    }
    dump(OUT / "provider_preflight.json", preflight)
    DollarLedger(OUT / "cost_ledger.json", cap=1.0)
    old_ledgers = [
        ROOT / "runs/portfolio_lab/cost_ledger.json",
        ROOT / "runs/portfolio_cycle_v2/cost_ledger.json",
        ROOT / "runs/portfolio_cycle_v2/supplement/cost_ledger.json",
    ]
    plan = {
        "created_at": now.isoformat(),
        "cap_usd": 1.0,
        "queries": chosen,
        "sampling": "two chronological tertile positions per basket, no outcome selection",
        "pool": "outcome-blind top48 round-robin time blocks, at most16 per query",
        "profile_phase_soft_limit_usd": 0.60,
        "max_agent_turns": 10,
        "arms": ["base", "raw_same_pool", "semantic_same_pool", "llm_agent_gated"],
        "old_ledger_sha256": {str(p.relative_to(ROOT)): sha(p) for p in old_ledgers},
        "source_sha256": {
            str(p.relative_to(ROOT)): sha(p)
            for p in (
                OLD / "cases.json",
                OLD / "allocations.json",
                ROOT / "src/financial_strategy/portfolio/semantic_analogues.py",
                Path(__file__),
            )
        },
    }
    dump(plan_path, plan)
    return plan


def excerpts_for(query, ds):
    docs = [ds.documents[k] for k in query.source_ids]
    docs.sort(key=lambda d: len(d.text))
    sources = []
    for doc in docs[:2]:
        if instant(doc.available_at) > instant(query.asof):
            raise ValueError("future document cannot be profiled")
        ranges = [(0, min(600, len(doc.text)))]
        pattern = (
            r"financial results|quarter ended|fiscal year|guidance|outlook|"
            r"repurchase|dividend|litigation"
        )
        for m in re.finditer(pattern, doc.text, re.I):
            start, end = max(0, m.start() - 180), min(len(doc.text), m.end() + 620)
            if any(start < b and end > a for a, b in ranges):
                continue
            ranges.append((start, end))
            if sum(b - a for a, b in ranges) >= 4700:
                break
        sources.append(
            {
                "document_id": doc.document_id,
                "available_at": doc.available_at,
                "passages": [{"start": a, "text": doc.text[a:b]} for a, b in ranges],
            }
        )
    return sources, {d.document_id: d for d in docs[:2]}


def annotate(query, ds, target=False):
    path = OUT / "profiles" / (hashlib.sha256(query.key.encode()).hexdigest() + ".json")
    if path.exists():
        return query.key, load(path)
    if not target and load(OUT / "cost_ledger.json")["spent_usd"] >= 0.60:
        raise RuntimeError("profile phase limit; remaining budget retained for actual agent")
    client = PaidClient(OUT, {"phase": "semantic_profile", "event": query.key})
    try:
        excerpts, docs = excerpts_for(query, ds)
        result = profile_event(client, query, docs, excerpts)
        result.update(
            event=query.key,
            asof=query.asof,
            excerpt_document_ids=[s["document_id"] for s in excerpts],
        )
        dump(path, result)
        return query.key, result
    finally:
        client.client.close()


def grade(solution, ds, t, columns, cap):
    if solution["status"] != "optimal":
        return {"status": solution["status"]}
    w = np.array(solution["weights"])
    levels = (ds.opens[t : t + 21, columns] / ds.opens[t, columns]) @ w
    returns = levels[1:] / levels[:-1] - 1
    fee = 0.001 * np.abs(w - 1 / len(w)).sum()
    returns[0] = (1 - fee) * (1 + returns[0]) - 1
    vol = float(np.std(returns, ddof=1) * np.sqrt(252))
    return {
        "status": solution["status"],
        "weights": w.tolist(),
        "return": float(np.prod(1 + returns) - 1),
        "annual_vol": vol,
        "future_risk_exceeded": bool(vol > cap),
    }


def main(repair_agent=False):
    bank = [case_from_dict(r) for r in load(OLD / "cases.json")]
    lookup = {c.event.key: c for c in bank}
    plan = prepare(bank)
    for name, expected in plan["source_sha256"].items():
        path = ROOT / name
        if repair_agent and name.endswith(
            ("semantic_analogues.py", "run_semantic_analogue_experiment.py")
        ):
            path = OUT / "source_at_launch" / Path(name).name
        if sha(path) != expected:
            raise RuntimeError("registered source changed: " + name)
    result_dir = OUT / "protocol_repair" if repair_agent else OUT
    result_dir.mkdir(exist_ok=True)
    if repair_agent:
        repair_path = OUT / "protocol_repair_plan.json"
        repair = {
            "rule": "all six original queries, no outcome selection; protocol only",
            "original_summary_sha256": sha(OUT / "before_protocol_repair/summary.json"),
            "source_sha256": {
                name: sha(ROOT / name)
                for name in (
                    "src/financial_strategy/portfolio/semantic_analogues.py",
                    "scripts/run_semantic_analogue_experiment.py",
                )
            },
        }
        if repair_path.exists() and load(repair_path) != repair:
            raise RuntimeError("repair registration changed")
        if not repair_path.exists():
            dump(repair_path, repair)
    (OUT / "profiles").mkdir(exist_ok=True)
    ds = Dataset()
    profiles, failures = {}, []
    targets = [lookup[r["query_id"]].event for r in plan["queries"]]
    for q in targets:
        key, value = annotate(q, ds, target=True)
        profiles[key] = value
        print(json.dumps({"profiled_target": key}), flush=True)
    historical_ids = sorted({key for r in plan["queries"] for key in r["pool_ids"]} - set(profiles))
    with ThreadPoolExecutor(max_workers=2) as executor:
        jobs = {executor.submit(annotate, lookup[key].event, ds): key for key in historical_ids}
        for job in as_completed(jobs):
            try:
                key, value = job.result()
                profiles[key] = value
            except Exception as exc:
                failures.append(
                    {"event": jobs[job], "error": type(exc).__name__, "message": str(exc)}
                )
            print(json.dumps({"profiles": len(profiles), "failures": len(failures)}), flush=True)
    dump(OUT / "profiles.json", profiles)
    dump(OUT / "profile_failures.json", failures)
    index = np.load(ROOT / "runs/portfolio_cycle_v2/nasdaq_aligned.npy")
    runtime_name = (
        "semantic_runtime_protocol_repair.sqlite" if repair_agent else "semantic_runtime.sqlite"
    )
    store = EventStore(OUT / runtime_name)
    rows = []
    for i, selected in enumerate(plan["queries"]):
        path = result_dir / ("query_" + str(i) + ".json")
        if path.exists():
            rows.append(load(path))
            continue
        q = lookup[selected["query_id"]].event
        pool = [lookup[key] for key in selected["pool_ids"] if key in profiles]
        symbols = BASKETS[selected["basket"]]
        columns = [ds.si[s] for s in symbols]
        t = q.decision_index
        mu, cov, *_ = market_inputs(ds.closes[:, columns], index, t)
        cap = RiskSetting(value=1.25).resolve(cov)["cap"]
        limits, current = Limits(annual_vol=cap, max_turnover=0.34), np.full(8, 0.125)
        j = symbols.index(q.symbol)
        base = optimize(mu, cov, current, limits).to_dict()
        controls, evidences = {}, {}
        for arm, matches in (
            ("raw_same_pool", retrieve(q, pool, 16)),
            ("semantic_same_pool", semantic_matches(q, pool, profiles, 16)),
        ):
            evidence = estimate(matches)
            adjusted = mu.copy()
            adjusted[j] += evidence["delta"]
            controls[arm] = optimize(adjusted, cov, current, limits).to_dict()
            evidences[arm] = evidence
        pid = "semantic_" + str(i)
        store.ingest(pid, MarketEvent(q.key, "company_filing", q.asof, q.symbol), q.asof)
        claim = store.claim(pid, q.asof, lease_seconds=1800)
        phase = "semantic_agent_protocol_repair" if repair_agent else "semantic_agent"
        client = PaidClient(OUT, {"phase": phase, "query": q.key})
        started = time.monotonic()
        try:
            result = SemanticResearchAgent(client).run(
                q, pool, profiles, mu, cov, current, limits, j
            )
        finally:
            client.client.close()
        elapsed = time.monotonic() - started
        completed_at = stamp(instant(q.asof) + timedelta(seconds=max(0.001, elapsed)))
        watches = [result["watch"]] if result["watch"] else []
        publication = store.complete(claim, completed_at, result, watches, symbols)
        fire_count = 0
        if watches:
            future = [
                (day, doc)
                for day, doc in ds.by_symbol[q.symbol]
                if day > t
                and doc.event_id != q.key.split(":", 1)[1]
                and instant(doc.available_at) <= instant(watches[0]["expires_at"])
            ]
            if future:
                _, doc = min(future, key=lambda pair: pair[0])
                now = stamp(
                    max(instant(doc.available_at), instant(completed_at) + timedelta(seconds=1))
                )
                fire_count = len(
                    store.evaluate_watches(
                        pid, now, {}, [{"symbol": q.symbol, "available_at": doc.available_at}]
                    )
                )
        solutions = {"base": base, **controls, "llm_agent_gated": result["selected"]}
        checks = {
            arm: diagnostics(sol["weights"], cov, current, limits)
            for arm, sol in solutions.items()
            if sol["status"] == "optimal"
        }
        row = {
            "basket": selected["basket"],
            "query": q.key,
            "date": ds.dates[t],
            "cap": cap,
            "pool_count": len(pool),
            "profiles": {"current": profiles[q.key]["validated"]},
            "control_evidence": evidences,
            "agent": result,
            "publication": publication,
            "watch_fires": fire_count,
            "runtime_seconds": elapsed,
            "constraint_checks": checks,
            "outcomes": {arm: grade(sol, ds, t, columns, cap) for arm, sol in solutions.items()},
        }
        dump(path, row)
        rows.append(row)
        print(
            json.dumps(
                {
                    "completed_query": q.key,
                    "agent_finished": result["finished"],
                    "tools": [s.get("command", {}).get("action") for s in result["trace"]],
                    "publication": publication,
                }
            ),
            flush=True,
        )
    for name, expected in plan["old_ledger_sha256"].items():
        if sha(ROOT / name) != expected:
            raise RuntimeError("previous experiment ledger changed")
    ledger = load(OUT / "cost_ledger.json")
    if ledger["holds"]:
        raise RuntimeError("unsettled request reservations")
    costs = [load(p) for p in (OUT / "model_audit").glob("*.json")]
    metrics = {}
    for arm in plan["arms"]:
        valid = [r for r in rows if r["outcomes"][arm]["status"] == "optimal"]
        metrics[arm] = {
            "queries": len(valid),
            "mean_return": float(np.mean([r["outcomes"][arm]["return"] for r in valid])),
            "mean_gain_over_base": float(
                np.mean(
                    [r["outcomes"][arm]["return"] - r["outcomes"]["base"]["return"] for r in valid]
                )
            ),
        }
    summary = {
        "protocol_repair": repair_agent,
        "runtime_db": runtime_name,
        "queries": len(rows),
        "profiles": len(profiles),
        "profile_failures": len(failures),
        "accepted_source_facts": sum(len(v["validated"]["facts"]) for v in profiles.values()),
        "rejected_fields": sum(len(v["validated"]["rejected"]) for v in profiles.values()),
        "known_fields": dict(
            Counter(f for v in profiles.values() for f in FIELDS if v["validated"][f] != "unknown")
        ),
        "requests": len(costs),
        "failed_requests": sum(c["status"] != "completed" for c in costs),
        "spent_usd": ledger["spent_usd"],
        "cap_usd": 1.0,
        "provider_reported_usd": sum(
            c.get("response", {}).get("usage", {}).get("cost", 0) or 0 for c in costs
        ),
        "agent_finished": sum(r["agent"]["finished"] for r in rows),
        "effects_used": sum(r["agent"]["effect_used"] for r in rows),
        "published": sum(r["publication"]["published"] for r in rows),
        "watches_registered": sum(r["publication"]["registered"] for r in rows),
        "watch_fires": sum(r["watch_fires"] for r in rows),
        "constraint_violations": sum(
            max(c.values()) > 2e-7 for r in rows for c in r["constraint_checks"].values()
        ),
        "tools": dict(
            Counter(
                s.get("command", {}).get("action", "error")
                for r in rows
                for s in r["agent"]["trace"]
            )
        ),
        "metrics": metrics,
    }
    if repair_agent:
        summary["original_agent_finished"] = load(OUT / "before_protocol_repair/summary.json")[
            "agent_finished"
        ]
        summary["protocol_repair_additional_usd"] = (
            ledger["spent_usd"] - load(OUT / "before_protocol_repair/summary.json")["spent_usd"]
        )
        dump(result_dir / "summary.json", summary)
        for i, row in enumerate(rows):
            dump(OUT / f"query_{i}.json", row)
    dump(OUT / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repair-agent", action="store_true")
    main(parser.parse_args().repair_agent)
