"""Execute the pre-registered second initial-weight cohort if budget/time allow."""
# ruff: noqa: E402

import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
os.environ.setdefault(
    "PORTFOLIO_SOURCE_ROOT", r"C:\Users\71761\Desktop\Stanford-CS329Z-project-Financial_Strategy"
)
os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime

from financial_strategy.portfolio.cycle_data import CYCLE
from financial_strategy.portfolio.cycle_study import CycleData, simulate
from financial_strategy.portfolio.study import dump

extension = json.loads((CYCLE / "extension_plan.json").read_text(encoding="utf-8"))
plan = json.loads((CYCLE / "plan.json").read_text(encoding="utf-8"))
for u in plan["live_users"]:
    for arm in plan["live_arms"]:
        if not (CYCLE / "live" / (u + "__" + arm + ".json")).exists():
            raise RuntimeError("main cohort not yet complete")
ledger = json.loads((CYCLE / "cost_ledger.json").read_text(encoding="utf-8"))
spent = ledger["spent_usd"]
projected = spent
seconds = (datetime.fromisoformat("2026-11-26T11:00:00+00:00") - datetime.now(UTC)).total_seconds()
chosen_ids = extension["candidates"]
selection_rule = "full_second_weight_cohort"
launch = spent + 1.5 * projected <= 19 and seconds >= 3600
if not launch and seconds >= 3600:
    fallback = json.loads(
        (CYCLE / "extension_budget_fallback_plan.json").read_text(encoding="utf-8")
    )
    for rule in fallback["fallbacks"]:
        candidates = [
            u["id"]
            for u in plan["users"]
            if u["seed"] == 1 and u["risk_multiple"] in rule["risk_multiples"]
        ]
        candidate_cost = spent * len(candidates) / 9
        if spent + 1.5 * candidate_cost <= 19:
            chosen_ids = candidates
            projected = candidate_cost
            selection_rule = "balanced_budget_fallback_" + str(len(candidates))
            launch = True
            break
record = {
    "launched": launch,
    "time": datetime.now(UTC).isoformat(),
    "spent_at_decision": spent,
    "projected_incremental_usd": projected,
    "seconds_remaining": seconds,
    "users": chosen_ids,
    "selection_rule": selection_rule,
    "outcome_based_selection": False,
}
manifest = CYCLE / "extension_launch.json"
if manifest.exists():
    existing = json.loads(manifest.read_text(encoding="utf-8"))
    if existing["launched"]:
        record = existing
        chosen_ids = existing["users"]
        launch = True
    if not existing["launched"]:
        print(json.dumps(existing))
        raise SystemExit(0)
else:
    dump(manifest, record)
if not launch:
    print(json.dumps(record))
    raise SystemExit(0)
data = CycleData()
users = [u for u in plan["users"] if u["id"] in chosen_ids]
users.sort(key=lambda u: (u["risk_multiple"], u["basket"]))
results = []
with ThreadPoolExecutor(max_workers=3) as pool:
    futures = [
        pool.submit(simulate, data, u, arm, True) for u in users for arm in plan["live_arms"]
    ]
    for future in as_completed(futures):
        result = future.result()
        results.append(
            {"id": result["user"]["id"], "arm": result["arm"], "summary": result["summary"]}
        )
dump(CYCLE / "extension_summary.json", results)
print(json.dumps({"extension_complete": len(results)}), flush=True)
