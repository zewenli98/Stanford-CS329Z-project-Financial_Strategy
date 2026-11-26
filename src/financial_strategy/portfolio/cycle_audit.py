"""Independent daily accounting, risk-setting, watch and budget audit for cycle v2."""

import hashlib
import json
import sqlite3
from collections import Counter
from dataclasses import replace

import numpy as np

from .core import Limits, diagnostics
from .cycle_data import CYCLE
from .cycle_model import RiskSetting, market_inputs, return_target
from .study import LAB, ROOT, dump
from .triggers import WatchCondition, instant


def main(partial=False):
    plan = json.loads((CYCLE / "plan.json").read_text(encoding="utf-8"))
    meta = json.loads((LAB / "metadata.json").read_text(encoding="utf-8"))
    z = np.load(LAB / "prices.npz")
    opens = z["opens"]
    closes = z["closes"]
    nasdaq = np.load(CYCLE / "nasdaq_aligned.npy")
    source_root = ROOT / "data/2023-11-01_2026-10-30/company"
    sources = {
        e["evidence_id"]: e
        for e in (
            json.loads(line)
            for line in (source_root / "evidence.jsonl").read_text(encoding="utf-8").splitlines()
        )
    }
    source_cache = {}
    errors = []
    totals = Counter()
    summaries = []
    cache = {}
    targets = {}
    files = sorted((CYCLE / "deterministic").glob("*.json")) + sorted(
        (CYCLE / "live").glob("*.json")
    )
    files += sorted((CYCLE / "depth7/live").glob("*__watched_agent_7turn.json"))
    expected = {(u["id"], a, False) for u in plan["users"] for a in plan["arms"]}
    expected |= {(u, a, True) for u in plan["live_users"] for a in plan["live_arms"]}
    extension = CYCLE / "extension_launch.json"
    if extension.exists():
        ext = json.loads(extension.read_text(encoding="utf-8"))
        if ext.get("launched"):
            expected |= {(u, a, True) for u in ext["users"] for a in plan["live_arms"]}
    for name in (
        "completion_launch.json",
        "completion_coverage_launch.json",
        "pair_closure_launch.json",
        "supplement_event_launch.json",
        "supplement_event_extension_launch.json",
        "depth7_launch.json",
    ):
        completion = CYCLE / name
        if completion.exists():
            ext = json.loads(completion.read_text(encoding="utf-8"))
            if ext.get("launched"):
                expected |= {
                    (u, a, True) for u in ext["users"] for a in ext.get("arms", plan["live_arms"])
                }
    controls = CYCLE / "numerical_control_manifest.json"
    if controls.exists():
        ctl = json.loads(controls.read_text(encoding="utf-8"))
        expected |= {(u, a, True) for u in ctl["users"] for a in ctl["arms"]}
    actual = set()
    for file in files:
        r = json.loads(file.read_text(encoding="utf-8"))
        totals["controller_errors"] += len(r["model_errors"])
        user = r["user"]
        symbols = user["symbols"]
        actual.add((user["id"], r["arm"], r["paid"]))
        idx = [meta["symbols"].index(s) for s in symbols]
        current = np.asarray(user["initial_weights"])
        daily = []
        decisions = {d["date"]: d for d in r["decisions"]}
        peak = 1.0
        wealth = 1.0
        maximum_dd = 0.0
        post_breaches = 0
        for row in r["records"]:
            t = meta["dates"].index(row["date"])
            key = (user["basket"], t)
            if key not in cache:
                cache[key] = market_inputs(closes[:, idx], nasdaq, t)
            mu, cov, ref, _ = cache[key]
            setting = RiskSetting(value=user["risk_multiple"]).resolve(cov)
            target = return_target(ref, setting["cap"])
            if not setting["valid"] or row["cap"] + 1e-10 < row["floor"]:
                errors.append(file.name + ":risk_floor")
            if (
                abs(row["cap"] - setting["cap"]) > 1e-10
                or abs(row["floor"] - setting["floor"]) > 1e-10
            ):
                errors.append(file.name + ":risk_setting_replay")
            if abs(row["target_annual"] - target["annual"]) > 1e-10:
                errors.append(file.name + ":Nasdaq_target_replay")
            targets[(user["basket"], t, user["risk_multiple"])] = target["annual"]
            decision = decisions.get(row["date"])
            proposed = current.copy()
            intent = False
            if decision:
                totals["decisions"] += 1
                if not np.allclose(current, decision["current_weights"], atol=1e-10):
                    errors.append(file.name + ":input_weights")
                sol = decision["solution"]
                if sol and sol["status"] == "optimal":
                    w = np.asarray(sol["weights"])
                    check = diagnostics(
                        w, cov, current, replace(Limits(), annual_vol=row["cap"], max_turnover=0.34)
                    )
                    if max(check.values()) > 2e-7:
                        errors.append(file.name + ":optimizer_constraint")
                    totals["optimal_allocations"] += 1
                    proposed = w
                    intent = bool(
                        decision["publication"]["published"]
                        and not np.allclose(w, current, atol=1e-8)
                    )
                for step in decision["research"]:
                    for accepted in step.get("accepted", []):
                        if instant(accepted["available_at"]) > instant(decision["cutoff"]):
                            errors.append(file.name + ":future_evidence")
                        if accepted["effect"].get("fitted_through", "") >= row["date"]:
                            errors.append(file.name + ":future_model")
                        fact = accepted["fact"]
                        doc_id = fact["document_id"]
                        if doc_id not in source_cache:
                            text = (source_root / sources[doc_id]["content_path"]).read_text(
                                encoding="utf-8"
                            )
                            source_cache[doc_id] = (text, hashlib.sha256(text.encode()).hexdigest())
                        text, doc_hash = source_cache[doc_id]
                        if (
                            text[fact["start"] : fact["end"]] != fact["quote"]
                            or doc_hash != fact["source_sha256"]
                        ):
                            errors.append(file.name + ":source_quote_or_hash")
                        if fact["end"] - fact["start"] != len(fact["quote"]):
                            errors.append(file.name + ":quote_span")
                        totals["fact_references"] += 1
                for raw in decision["watches"]:
                    try:
                        WatchCondition.parse(raw, decision["completed_at"], symbols)
                    except (ValueError, TypeError):
                        errors.append(file.name + ":invalid_published_watch")
                    totals["registered_watch_proposals"] += 1
            overnight = opens[t, idx] / closes[t - 1, idx]
            growth = float(current @ overnight)
            at_open = current * overnight / growth
            turnover = float(np.abs(proposed - at_open).sum() / 2) if intent else 0.0
            late = bool(decision and decision["latency_seconds"] >= 1800)
            rejection = bool(intent and (turnover > 0.35 + 1e-9 or late))
            if intent and not rejection:
                executed = proposed
                fee = 0.002 * turnover
                if float(executed @ cov @ executed) > row["cap"] ** 2 + 2e-7:
                    errors.append(file.name + ":accepted_fill_risk")
            else:
                executed = at_open
                fee = 0.0
                turnover = 0.0
            intraday = closes[t, idx] / opens[t, idx]
            daygrowth = float(executed @ intraday)
            net = growth * (1 - fee) * daygrowth - 1
            if abs(net - row["return"]) > 1e-10 or abs(fee - row["fee"]) > 1e-10:
                errors.append(file.name + ":daily_accounting")
            if abs(turnover - row["actual_turnover"]) > 1e-10:
                errors.append(file.name + ":turnover")
            current = executed * intraday / daygrowth
            if not np.allclose(current, row["weights_at_close"], atol=1e-10):
                errors.append(file.name + ":weight_drift")
            wealth *= 1 + net
            peak = max(peak, wealth)
            maximum_dd = min(maximum_dd, wealth / peak - 1)
            daily.append(net)
            totals["daily_observations"] += 1
            post_breaches += float(executed @ cov @ executed) > row["cap"] ** 2 + 2e-7
        for name in (
            "solver_errors",
            "infeasible_days",
            "invalid_settings",
            "execution_rejections",
        ):
            totals[name] += r["summary"][name]
        forward = [
            float(np.std(daily[i + 1 : i + 21], ddof=1) * np.sqrt(252)) > r["records"][i]["cap"]
            for i in range(len(daily) - 20)
        ]
        forward_rate = float(np.mean(forward)) if forward else None
        annual_vol = float(np.std(daily, ddof=1) * np.sqrt(252))
        if abs(annual_vol - r["summary"]["annual_vol"]) > 1e-10:
            errors.append(file.name + ":volatility_replay")
        if abs(wealth - 1 - r["summary"]["return"]) > 1e-10:
            errors.append(file.name + ":wealth_replay")
        if abs(maximum_dd - r["summary"]["max_drawdown"]) > 1e-10:
            errors.append(file.name + ":drawdown_replay")
        db = sqlite3.connect(r["state_file"])
        db.row_factory = sqlite3.Row
        states = [dict(x) for x in db.execute("SELECT * FROM runs")]
        watches = [dict(x) for x in db.execute('SELECT * FROM events WHERE kind="watch_fired"')]
        if any(s["status"] == "running" for s in states):
            errors.append(file.name + ":unfinished_run")
        for w in watches:
            condition = json.loads(w["payload"])["condition"]
            if condition["kind"] == "date" and instant(w["available_at"]) < instant(
                condition["due_at"]
            ):
                errors.append(file.name + ":early_date_watch")
        db.close()
        totals["published_runs"] += sum(s["status"] == "published" for s in states)
        totals["watch_fired_events"] += len(watches)
        summaries.append(
            {
                "user": user["id"],
                "arm": r["arm"],
                "paid": r["paid"],
                "annual_vol": annual_vol,
                "forward20_exceed_rate": forward_rate,
                "return": wealth - 1,
                "post_forecast_above_cap_days": int(post_breaches),
                "model_errors": len(r["model_errors"]),
            }
        )
    for basket, t in {(k[0], k[1]) for k in targets}:
        available = sorted(
            (multiple, v) for (b, day, multiple), v in targets.items() if b == basket and day == t
        )
        if any(a[1] >= b[1] for a, b in zip(available, available[1:], strict=False)):
            errors.append("target_curve_not_strictly_increasing")
    missing = sorted(expected - actual)
    if missing and not partial:
        errors.append("missing_registered_trajectories:" + str(len(missing)))
    authorization = CYCLE / "additional_authorization.json"
    authorized_cap = (
        json.loads(authorization.read_text(encoding="utf-8"))["total_cap_usd"]
        if authorization.exists()
        else 20.0
    )
    budget_roots = [CYCLE]
    if (CYCLE / "supplement/cost_ledger.json").exists():
        budget_roots.append(CYCLE / "supplement")
    breakdown = []
    ledger = {"events": [], "holds": {}, "spent_usd": 0.0}
    for budget_root in budget_roots:
        state = json.loads((budget_root / "cost_ledger.json").read_text(encoding="utf-8"))
        budget_settled = sum(e["usd"] for e in state["events"] if e["event"] == "settle")
        cap = float(state["cap_usd"])
        if (
            abs(budget_settled - state["spent_usd"]) > 1e-9
            or budget_settled + sum(state["holds"].values()) > cap + 1e-9
        ):
            errors.append("budget_reconciliation:" + budget_root.name)
        breakdown.append(
            {
                "name": "main" if budget_root == CYCLE else "supplement",
                "cap_usd": cap,
                "spent_usd": budget_settled,
                "outstanding": len(state["holds"]),
            }
        )
        ledger["events"].extend(state["events"])
        ledger["holds"].update(state["holds"])
        ledger["spent_usd"] += budget_settled
    settled = ledger["spent_usd"]
    if ledger["holds"] and not partial:
        errors.append("outstanding_paid_reservations")
    if (
        sum(b["cap_usd"] for b in breakdown) > authorized_cap + 1e-9
        or settled + sum(ledger["holds"].values()) > authorized_cap + 1e-9
    ):
        errors.append("aggregate_authorization_exceeded")
    reservations = {e["id"]: e for e in ledger["events"] if e["event"] == "reserve"}
    settlements = {e["id"]: e for e in ledger["events"] if e["event"] == "settle"}
    preflight = json.loads((CYCLE / "provider_preflight.json").read_text(encoding="utf-8"))
    pricing = preflight["model"]["pricing"]
    verified_cost_records = 0
    requests = []
    provider = 0.0
    request_files = [
        f for budget_root in budget_roots for f in (budget_root / "model_audit").glob("*.json")
    ]
    for f in request_files:
        request = json.loads(f.read_text(encoding="utf-8"))
        requests.append(request)
        provider += float(request.get("response", {}).get("usage", {}).get("cost", 0) or 0)
        key = request["reservation_id"]
        if partial and key not in reservations:
            continue  # A worker may have reserved after this audit snapshot was read.
        if (
            key not in reservations
            or abs(reservations[key]["usd"] - request["reservation"]) > 1e-10
        ):
            errors.append("request_reservation_mismatch:" + key)
        if instant(request["started_at"]) >= instant(preflight["deadline_utc"]):
            errors.append("request_after_paid_deadline:" + key)
        if request.get("status"):
            expected_cost = request["reservation"]
            if request["status"] == "completed":
                usage = request["response"].get("usage", {})
                calculated = (
                    int(usage.get("prompt_tokens", 0)) * float(pricing["prompt"])
                    + int(usage.get("completion_tokens", 0)) * float(pricing["completion"])
                    + float(pricing.get("request", 0))
                )
                reported = usage.get("cost")
                expected_cost = (
                    max(calculated, float(reported))
                    if reported is not None
                    else (calculated if usage.get("prompt_tokens") else request["reservation"])
                )
            if key not in settlements:
                if not partial:
                    errors.append("missing_request_settlement:" + key)
            elif abs(settlements[key]["usd"] - expected_cost) > 1e-10:
                errors.append("per_request_charge_mismatch:" + key)
            else:
                verified_cost_records += 1
    repair_path = CYCLE / "lock_repair_manifest.json"
    repairs = json.loads(repair_path.read_text(encoding="utf-8")) if repair_path.exists() else {}
    result = {
        "archived_lock_error_paths": len(repairs.get("repairs", [])),
        "archived_controller_errors": sum(
            len(r["original_errors"]) for r in repairs.get("repairs", [])
        ),
        "repair_additional_spent_usd": sum(
            r["additional_charged_usd"] for r in repairs.get("repairs", [])
        ),
        "passed": not errors,
        "errors": errors[:100],
        "error_count": len(errors),
        "totals": dict(totals),
        "missing_trajectories": missing,
        "partial": partial,
        "trajectories": len(files),
        "portfolios": len(plan["users"]),
        "live_trajectories": sum(s["paid"] for s in summaries),
        "model_research_trajectories": sum(
            s["paid"]
            and s["arm"] in set(plan["live_arms"]) | {"event_research", "watched_agent_7turn"}
            for s in summaries
        ),
        "numerical_control_trajectories": sum(
            s["paid"] and s["arm"] in {"buy_hold", "daily_quant", "weekly_quant"}
            for s in summaries
        ),
        "requests": len(requests),
        "verified_cost_records": verified_cost_records,
        "failed_requests": sum(r.get("status") == "failed" for r in requests),
        "requests_in_progress": sum("status" not in r for r in requests),
        "provider_reported_usd": provider,
        "conservative_spent_usd": settled,
        "outstanding_reservations": ledger["holds"],
        "cap_usd": authorized_cap,
        "budget_breakdown": breakdown,
        "summaries": summaries,
        "notes": [
            "accepted fills satisfy forecast risk; held positions can breach after market moves",
            "target monotonicity does not impose monotonic realized investment returns",
        ],
    }
    dump(CYCLE / "audit.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "summaries"}), flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    main(parser.parse_args().partial)
