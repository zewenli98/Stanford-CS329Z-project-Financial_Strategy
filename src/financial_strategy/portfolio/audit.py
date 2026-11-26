"""Independent replay, source-boundary and account reconciliation for saved runs."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np

from .core import Limits, diagnostics, optimize, settle_period
from .study import BASKETS, CAPS, LAB, Dataset, baseline, cutoff, dump


def main():
    ds = Dataset()
    checks = {}
    errors = []
    logs = json.loads((LAB / "deterministic/decisions.json").read_text(encoding="utf-8"))
    paths = json.loads((LAB / "deterministic/paths.json").read_text(encoding="utf-8"))
    count = 0
    feasible = 0
    source_facts = 0
    for row in logs:
        symbols = BASKETS[row["basket"]]
        idx = [ds.si[s] for s in symbols]
        t = ds.dates.index(row["date"])
        current = np.asarray(row["current_before"])
        mu, cov = baseline(ds.closes[:, idx], t)
        lim = replace(Limits(), annual_vol=CAPS[row["basket"]])
        sol = row["solution"]
        if sol and sol["status"] == "optimal":
            residual = diagnostics(np.asarray(sol["weights"]), cov, current, lim)
            if max(residual.values()) > 2e-7:
                errors.append("constraint:" + row["date"])
            feasible += 1
            if row["trace"]:
                last = next((e for e in reversed(row["trace"]) if e["action"] == "research"), None)
                if last:
                    mu = np.asarray(last["mu_after"])
            replay = optimize(mu, cov, current, lim)
            if replay.weights is None or not np.allclose(replay.weights, sol["weights"], atol=1e-7):
                errors.append("weight_replay:" + row["date"] + row["arm"])
            w = np.asarray(sol["weights"])
            fee = sol["fee_fraction"]
        else:
            w = current
            fee = 0
            if sol:
                replay = optimize(mu, cov, current, lim)
                if replay.status != sol["status"]:
                    errors.append("infeasible_replay:" + row["date"])
        future = ds.opens[t + 1 : t + 21][:, idx] / ds.opens[t : t + 20][:, idx] - 1
        _, daily = settle_period(w, future, fee)
        realized = float(np.prod(1 + daily) - 1)
        if abs(realized - row["realized_period_return"]) > 1e-12:
            errors.append("return_replay:" + row["date"])
        for event in row["trace"]:
            for accepted in event.get("accepted", []):
                doc = ds.documents[accepted["fact"]["document_id"]]
                if doc.available_at > cutoff(row["date"]):
                    errors.append("future_evidence")
                if accepted["effect"].get("fitted_through", "") >= row["date"]:
                    errors.append("future_model")
                source_facts += 1
        count += 1
    # Independently compound each recorded period against daily wealth paths.
    for key, path in paths.items():
        basket, arm = key.split(":")
        periods = [
            r["realized_period_return"] for r in logs if r["basket"] == basket and r["arm"] == arm
        ]
        a = float(np.prod(1 + np.asarray(periods)))
        b = float(np.prod(1 + np.asarray(path["returns"])))
        if abs(a - b) > 1e-10:
            errors.append("wealth_reconciliation:" + key)
    ledger = json.loads((LAB / "cost_ledger.json").read_text(encoding="utf-8"))
    spent = sum(e["usd"] for e in ledger["events"] if e["event"] == "settle")
    if abs(spent - ledger["spent_usd"]) > 1e-9:
        errors.append("ledger_reconciliation")
    if spent + sum(ledger["holds"].values()) > 20 + 1e-9:
        errors.append("budget_exceeded")
    model_calls = []
    reported = 0.0
    failures = 0
    for p in (LAB / "model_audit").glob("*.json"):
        a = json.loads(p.read_text(encoding="utf-8"))
        model_calls.append(a)
        reported += float(a.get("response", {}).get("usage", {}).get("cost", 0) or 0)
        failures += a["status"] == "failed"
    live = []
    tools = {}
    live_facts = 0
    for p in sorted((LAB / "live_v2").glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        live.append(r)
        if r["status"] != "completed":
            errors.append("live_failed:" + p.name)
            continue
        for event in r.get("events", []):
            for c in event.get("tools", {}).get("calls", []):
                tool = c.get("tool", "error")
                tools[tool] = tools.get(tool, 0) + 1
            for accepted in event.get("accepted", []):
                f = accepted["fact"]
                doc = ds.documents[f["document_id"]]
                if (
                    doc.text[f["start"] : f["end"]] != f["quote"]
                    or doc.sha256 != f["source_sha256"]
                ):
                    errors.append("live_quote_mismatch")
                live_facts += 1
        sol = r.get("solution", {})
        if sol.get("weights") is not None:
            d = diagnostics(
                np.asarray(sol["weights"]),
                np.asarray(r["covariance"]),
                np.asarray(r["current"]),
                Limits(**r["limits"]),
            )
            if max(d.values()) > 2e-7:
                errors.append("live_constraint")
    checks = {
        "rolling_decisions_replayed": count,
        "optimal_allocations_audited": feasible,
        "saved_fact_references_checked": source_facts,
        "live_fact_references_checked": live_facts,
        "live_episodes": len(live),
        "live_tools": tools,
        "model_requests": len(model_calls),
        "failed_requests_including_development": failures,
        "provider_reported_usd": reported,
        "conservative_ledger_usd": spent,
        "outstanding_reservations": ledger["holds"],
        "cap_usd": 20.0,
        "passed": not errors,
        "errors": errors,
        "limitations": [
            "quote, timestamp and lexical checks do not establish economic correctness",
            "risk audits apply to model volatility at decisions, not future realized volatility",
        ],
    }
    dump(LAB / "audit.json", checks)
    print(json.dumps(checks), flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
