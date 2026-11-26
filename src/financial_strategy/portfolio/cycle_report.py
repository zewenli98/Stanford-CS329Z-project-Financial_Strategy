"""Self-contained per-user realized-volatility report for time/event/watch experiments."""

import json
import sqlite3
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .cycle_data import CYCLE
from .study import ROOT, dump
from .triggers import WatchCondition, instant


def main():
    plan = json.loads((CYCLE / "plan.json").read_text(encoding="utf-8"))
    audit = json.loads((CYCLE / "audit.json").read_text(encoding="utf-8"))
    trajectories = []
    watch_examples = []
    for kind in ("deterministic", "live"):
        for p in sorted((CYCLE / kind).glob("*.json")):
            r = json.loads(p.read_text(encoding="utf-8"))
            rows = r["records"]
            curves = {
                k: [row[k] for row in rows]
                for k in (
                    "date",
                    "return",
                    "nasdaq_return",
                    "cap",
                    "floor",
                    "forecast_vol",
                    "target_annual",
                    "target_daily",
                    "target_feasible",
                    "agent_wake",
                    "actual_turnover",
                    "fee",
                    "watch_fires_today",
                    "status",
                    "split",
                )
            }
            steps = [step for d in r["decisions"] for step in d["research"]]
            reviewed = [step for step in steps if step.get("action") == "research"]
            fact_keys = {
                (a["fact"]["document_id"], a["fact"]["category"])
                for step in reviewed
                for a in step.get("accepted", [])
            }
            quality = {
                "reviews": len(reviewed),
                "completed_reviews": sum(
                    bool(step.get("tools", {}).get("finished")) for step in reviewed
                ),
                "unique_facts": len(fact_keys),
                "agent_stop": sum(step.get("choice", {}).get("action") == "stop" for step in steps),
                "decision_stable_stop": sum(
                    step.get("reason") == "decision_stable" for step in steps
                ),
                "watch_fires": sum(row["watch_fires_today"] for row in rows),
            }
            forward = [
                float(np.std([x["return"] for x in rows[i + 1 : i + 21]], ddof=1) * np.sqrt(252))
                > rows[i]["cap"]
                for i in range(len(rows) - 20)
            ]
            summary = dict(
                r["summary"], forward20_exceed_rate=float(np.mean(forward)) if forward else None
            )
            audited = next(
                (
                    a
                    for a in audit["summaries"]
                    if a["user"] == r["user"]["id"]
                    and a["arm"] == r["arm"]
                    and a["paid"] == r["paid"]
                ),
                None,
            )
            if not audit["partial"] and (
                audited is None
                or abs(audited["forward20_exceed_rate"] - summary["forward20_exceed_rate"]) > 1e-12
            ):
                raise RuntimeError("forward volatility check differs from independent audit")
            trajectories.append(
                {
                    "user_id": r["user"]["id"],
                    "kind": kind,
                    "arm": r["arm"],
                    "summary": summary,
                    "quality": quality,
                    "evaluation": r["evaluation"],
                    "curves": curves,
                    "final_weights": rows[-1]["weights_at_close"],
                    "model_errors": len(r["model_errors"]),
                }
            )
            if r["arm"] == "watched_agent":
                db = sqlite3.connect(r["state_file"])
                db.row_factory = sqlite3.Row
                fires = [
                    dict(x)
                    for x in db.execute(
                        'SELECT * FROM events WHERE kind="watch_fired" ORDER BY seq'
                    )
                ]
                db.close()
                # Link each firing to the latest prior publication of that exact predicate.
                linked_fires = []
                for fire in fires:
                    condition = WatchCondition(**json.loads(fire["payload"])["condition"])
                    origins = [
                        d
                        for d in r["decisions"]
                        if d["publication"]["published"]
                        and instant(d["completed_at"]) < instant(fire["available_at"])
                        and any(WatchCondition(**w) == condition for w in d["watches"])
                    ]
                    if origins:
                        origin = origins[-1]
                        response = next(
                            (d for d in r["decisions"] if d["date"] == fire["available_at"][:10]),
                            None,
                        )
                        linked_fires.append(
                            {
                                "time": fire["available_at"],
                                "registered_at": origin["completed_at"],
                                "condition": json.loads(fire["payload"])["condition"],
                                "response_status": response["solution"]["status"]
                                if response
                                else None,
                                "response_reasons": response["reasons"] if response else [],
                            }
                        )
                chosen = next(
                    (
                        d
                        for d in r["decisions"]
                        if linked_fires and d["completed_at"] == linked_fires[0]["registered_at"]
                    ),
                    r["decisions"][0] if r["decisions"] else None,
                )
                if chosen:
                    compact = {
                        k: v for k, v in chosen.items() if k not in ("covariance", "research")
                    }
                    unique_conditions = {
                        WatchCondition(**w).identity(r["user"]["id"]): w for w in chosen["watches"]
                    }
                    compact["publication"] = dict(
                        compact["publication"],
                        registered=len(unique_conditions),
                        coalesced=len(chosen["watches"]) - len(unique_conditions),
                    )
                    compact["research"] = [
                        {k: v for k, v in step.items() if k != "tools"}
                        | {
                            "tool_counts": dict(
                                Counter(
                                    c.get("tool", "error")
                                    for c in step.get("tools", {}).get("calls", [])
                                )
                            )
                        }
                        for step in chosen["research"]
                    ]
                    watch_examples.append(
                        {
                            "user_id": r["user"]["id"],
                            "kind": kind,
                            "decision": compact,
                            "fires": linked_fires[:8],
                            "unlinked_fires": len(fires) - len(linked_fires),
                            "evidence": next(
                                (
                                    {"date": d["date"], "research": d["research"]}
                                    for d in r["decisions"]
                                    if any(step.get("accepted") for step in d["research"])
                                ),
                                None,
                            ),
                        }
                    )
    depth_results = []
    for path in sorted((CYCLE / "depth7/live").glob("*__watched_agent_7turn.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        reviewed = [
            step
            for d in result["decisions"]
            for step in d["research"]
            if step.get("action") == "research"
        ]
        facts = {
            (a["fact"]["document_id"], a["fact"]["category"])
            for step in reviewed
            for a in step.get("accepted", [])
        }
        reference = next(
            t
            for t in trajectories
            if t["kind"] == "live"
            and t["user_id"] == result["user"]["id"]
            and t["arm"] == "watched_agent"
        )
        depth_results.append(
            {
                "user_id": result["user"]["id"],
                "summary": result["summary"],
                "reference_summary": reference["summary"],
                "reference_quality": reference["quality"],
                "reviews": len(reviewed),
                "finished": sum(bool(s.get("tools", {}).get("finished")) for s in reviewed),
                "unique_facts": len(facts),
            }
        )
    pairs = []
    baseline_pairs = []
    event_pairs = []
    for kind in ("deterministic", "live"):
        for u in plan["users"]:
            arms = {
                r["arm"]: r for r in trajectories if r["kind"] == kind and r["user_id"] == u["id"]
            }
            if "watched_agent" in arms and "buy_hold" in arms:
                watched = arms["watched_agent"]["summary"]
                held = arms["buy_hold"]["summary"]
                baseline_pairs.append(
                    {
                        "kind": kind,
                        "user_id": u["id"],
                        "return_difference": watched["return"] - held["return"],
                        "vol_difference": watched["annual_vol"] - held["annual_vol"],
                    }
                )
            if "watched_agent" in arms and "event_research" in arms:
                watched = arms["watched_agent"]["summary"]
                event = arms["event_research"]["summary"]
                event_pairs.append(
                    {
                        "kind": kind,
                        "user_id": u["id"],
                        "return_difference": watched["return"] - event["return"],
                        "vol_difference": watched["annual_vol"] - event["annual_vol"],
                        "extra_wakes": watched["agent_wakes"] - event["agent_wakes"],
                    }
                )
            if "watched_agent" in arms and "scheduled_research" in arms:
                watched = arms["watched_agent"]["summary"]
                scheduled = arms["scheduled_research"]["summary"]
                pairs.append(
                    {
                        "kind": kind,
                        "user_id": u["id"],
                        "return_difference": watched["return"] - scheduled["return"],
                        "vol_difference": watched["annual_vol"] - scheduled["annual_vol"],
                        "extra_wakes": watched["agent_wakes"] - scheduled["agent_wakes"],
                        "extra_turnover": watched["one_way_turnover"]
                        - scheduled["one_way_turnover"],
                    }
                )
    benchmark = json.loads((CYCLE / "nasdaq.json").read_text(encoding="utf-8"))
    benchmark = {k: v for k, v in benchmark.items() if k != "records"}
    verification = {}
    if (CYCLE / "final_verification.json").exists():
        verification = json.loads((CYCLE / "final_verification.json").read_text(encoding="utf-8"))
    stress_path = CYCLE / "feasibility_stress.json"
    stress = json.loads(stress_path.read_text(encoding="utf-8")) if stress_path.exists() else None
    if stress:
        stress = {k: v for k, v in stress.items() if k != "records"}
    data = {
        "plan": plan,
        "audit": audit,
        "trajectories": trajectories,
        "watch_examples": watch_examples,
        "pairs": pairs,
        "baseline_pairs": baseline_pairs,
        "event_pairs": event_pairs,
        "depth_results": depth_results,
        "benchmark": benchmark,
        "verification": verification,
        "stress": stress,
        "operational_corrections": json.loads(
            (CYCLE / "operational_corrections.json").read_text(encoding="utf-8")
        ),
    }
    text = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    template = (Path(__file__).parent / "cycle_report_template.html").read_text(encoding="utf-8")
    target = ROOT / "docs/portfolio-cycle-v2-report.html"
    temporary = target.with_suffix(".html.tmp")
    temporary.write_text(template.replace("__DATA__", text), encoding="utf-8")
    for attempt in range(20):
        try:
            temporary.replace(target)
            break
        except OSError:
            if attempt == 19:
                raise
            time.sleep(0.1)
    dump(CYCLE / "comparison.json", pairs)
    print(
        json.dumps(
            {"report": str(target), "trajectories": len(trajectories), "comparisons": len(pairs)}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
