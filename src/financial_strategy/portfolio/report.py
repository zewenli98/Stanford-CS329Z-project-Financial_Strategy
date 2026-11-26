"""Build a self-contained report from saved results, never from invented fits."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from .study import BASKETS, LAB, ROOT, dump


def main():
    summary = json.loads((LAB / "deterministic/summary.json").read_text(encoding="utf-8"))
    paths = json.loads((LAB / "deterministic/paths.json").read_text(encoding="utf-8"))
    plan = json.loads((LAB / "plan.json").read_text(encoding="utf-8"))
    audit = json.loads((LAB / "audit.json").read_text(encoding="utf-8"))
    training = json.loads((LAB / "training_audit.json").read_text(encoding="utf-8"))
    live = []
    for p in sorted((LAB / "live_v2").glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        if r["status"] != "completed":
            continue
        compact = {
            "job": r["job"],
            "research": r["research"],
            "symbols": r["symbols"],
            "baseline": r["baseline_solution"],
            "solution": r["solution"],
            "baseline_mu": r["baseline_mu"],
            "current": r["current"],
            "realized_delta_vs_quant": r.get("realized_delta_vs_quant"),
            "events": [],
        }
        for e in r["events"]:
            compact["events"].append(
                {k: v for k, v in e.items() if k != "tools"}
                | {
                    "tool_counts": dict(
                        Counter(c.get("tool", "error") for c in e.get("tools", {}).get("calls", []))
                    ),
                    "worker_finished": e.get("tools", {}).get("finished"),
                }
            )
        live.append(compact)
    hold = [r for r in live if r["job"]["decision"]["split"] == "holdout"]
    pairs = []
    for b in BASKETS:
        dates = sorted({r["job"]["decision"]["date"] for r in hold if r["job"]["basket"] == b})
        for day in dates:
            pair = {
                r["job"]["arm"]: r
                for r in hold
                if r["job"]["basket"] == b and r["job"]["decision"]["date"] == day
            }
            a = pair["live_adaptive"]
            f = pair["live_fixed"]
            pairs.append(
                {
                    "basket": b,
                    "date": day,
                    "adaptive_delta": a["realized_delta_vs_quant"],
                    "fixed_delta": f["realized_delta_vs_quant"],
                    "adaptive_assignments": a["research"]["assignments"],
                    "fixed_assignments": f["research"]["assignments"],
                }
            )
    paired_deltas = [p["adaptive_delta"] - p["fixed_delta"] for p in pairs]
    live_result = {
        "paired_episodes": len(pairs),
        "mean_adaptive_minus_fixed": float(np.mean(paired_deltas)),
        "wins": sum(x > 1e-7 for x in paired_deltas),
        "losses": sum(x < -1e-7 for x in paired_deltas),
        "ties": sum(abs(x) <= 1e-7 for x in paired_deltas),
        "pairs": pairs,
        "note": ("equal-weight restarted 20-session episodes; "
                 "correlated baskets/dates, no significance claim"),
    }
    dump(LAB / "live_comparison.json", live_result)
    logs = json.loads((LAB / "deterministic/decisions.json").read_text(encoding="utf-8"))
    period_assignments = {}
    for r in logs:
        key = r["basket"] + ":" + r["arm"] + ":" + r["split"]
        period_assignments[key] = period_assignments.get(key, 0) + r["research"]["assignments"]
    data = {
        "periodAssignments": period_assignments,
        "summary": summary,
        "paths": paths,
        "plan": plan,
        "audit": audit,
        "training": training,
        "live": live,
        "live_comparison": live_result,
    }
    template = (Path(__file__).parent / "report_template.html").read_text(encoding="utf-8")
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    output = ROOT / "docs/portfolio-optimizer-lab-report.html"
    output.write_text(template.replace("__DATA__", encoded), encoding="utf-8")
    print(
        json.dumps({"report": str(output), "live_comparison": live_result}, ensure_ascii=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
