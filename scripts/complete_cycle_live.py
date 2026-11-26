"""Complete missing second-cohort users only when observed cost and time permit."""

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
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from financial_strategy.portfolio.cycle_data import CYCLE
from financial_strategy.portfolio.cycle_study import CycleData, simulate
from financial_strategy.portfolio.study import dump

plan = json.loads((CYCLE / "plan.json").read_text(encoding="utf-8"))
launch = json.loads((CYCLE / "extension_launch.json").read_text(encoding="utf-8"))
policy = json.loads((CYCLE / "completion_plan.json").read_text(encoding="utf-8"))
users = [u for u in plan["users"] if u["seed"] == 1 and u["id"] not in launch["users"]]
if not users or not launch["launched"]:
    raise SystemExit(0)
for uid in launch["users"]:
    for arm in plan["live_arms"]:
        if not (CYCLE / "live" / (uid + "__" + arm + ".json")).exists():
            raise RuntimeError("first extension not yet complete")
ledger = json.loads((CYCLE / "cost_ledger.json").read_text(encoding="utf-8"))
if ledger["holds"]:
    raise RuntimeError("active paid requests must settle before completion decision")
observed = max(0, ledger["spent_usd"] - launch["spent_at_decision"])
settlements = {e["id"]: e["usd"] for e in ledger["events"] if e["event"] == "settle"}
watched_observed = 0.0
for file in (CYCLE / "model_audit").glob("*.json"):
    audit = json.loads(file.read_text(encoding="utf-8"))
    context = audit.get("context", {})
    if context.get("portfolio_id") in launch["users"] and context.get("arm") == "watched_agent":
        watched_observed += settlements.get(audit["reservation_id"], 0.0)
# Correct interrupted existing paths before committing funds to optional new users.
subprocess.run([sys.executable, str(root / "scripts/repair_cycle_locks.py")], check=True)
ledger = json.loads((CYCLE / "cost_ledger.json").read_text(encoding="utf-8"))
spent = ledger["spent_usd"]
projected = observed / len(launch["users"]) * len(users)
seconds = (datetime.fromisoformat("2026-11-26T11:00:00+00:00") - datetime.now(UTC)).total_seconds()
allowed = (
    spent + policy["cost_safety_factor"] * projected + policy["repair_reserve_usd"]
    <= policy["projected_ceiling_usd"]
    and seconds >= policy["minimum_seconds"]
)
arms = plan["live_arms"]
safety_factor_used = policy["cost_safety_factor"]
selection_rule = "paired_completion"
if not allowed and seconds >= policy["minimum_seconds"]:
    if not (CYCLE / "completion_watch_fallback_plan.json").exists():
        raise RuntimeError("watch-only fallback was not registered")
    watch_projection = watched_observed / len(launch["users"]) * len(users)
    if (
        spent + policy["cost_safety_factor"] * watch_projection + policy["repair_reserve_usd"]
        <= policy["projected_ceiling_usd"]
    ):
        allowed = True
        arms = ["watched_agent"]
        projected = watch_projection
        selection_rule = "primary_strategy_for_all_remaining_users"
if not allowed and seconds >= policy["minimum_seconds"]:
    coverage_path = CYCLE / "completion_last_coverage_plan.json"
    if coverage_path.exists():
        coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
        watch_projection = watched_observed / len(launch["users"]) * len(users)
        if (
            spent
            + coverage["cost_safety_factor"] * watch_projection
            + coverage["additional_reserve_usd"]
            <= coverage["projected_ceiling_usd"]
        ):
            allowed = True
            arms = coverage["arms"]
            projected = watch_projection
            safety_factor_used = coverage["cost_safety_factor"]
            selection_rule = "primary_coverage_with_1p25_cost_margin"
record = {
    "time": datetime.now(UTC).isoformat(),
    "launched": allowed,
    "arms": arms,
    "selection_rule": selection_rule,
    "cost_safety_factor": safety_factor_used,
    "spent_at_decision": spent,
    "observed_first_extension_usd": observed,
    "projected_incremental_usd": projected,
    "users": [u["id"] for u in users],
    "outcome_based_selection": False,
}
path = CYCLE / "completion_launch.json"
if path.exists():
    previous = json.loads(path.read_text(encoding="utf-8"))
    if (
        not previous["launched"]
        and allowed
        and selection_rule == "primary_coverage_with_1p25_cost_margin"
    ):
        # Preserve the earlier declined decision; append the separately registered coverage rule.
        path = CYCLE / "completion_coverage_launch.json"
        if path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
        else:
            dump(path, record)
    else:
        record = previous
    allowed = record["launched"]
    arms = record.get("arms", plan["live_arms"])
else:
    dump(path, record)
print(json.dumps(record), flush=True)
if allowed:
    data = CycleData()
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(simulate, data, u, arm, True) for u in users for arm in arms]
        for f in futures:
            f.result()
    dump(CYCLE / "completion_summary.json", {"completed": len(users) * len(arms)})
