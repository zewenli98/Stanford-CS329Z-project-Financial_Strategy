"""Fill missing scheduled controls after complete primary-policy coverage, if affordable."""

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
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from financial_strategy.portfolio.cycle_data import CYCLE
from financial_strategy.portfolio.cycle_study import CycleData, simulate
from financial_strategy.portfolio.study import dump

plan = json.loads((CYCLE / "plan.json").read_text(encoding="utf-8"))
policy = json.loads((CYCLE / "pair_closure_plan.json").read_text(encoding="utf-8"))
launch = json.loads((CYCLE / "extension_launch.json").read_text(encoding="utf-8"))
if any(not (CYCLE / "live" / (u["id"] + "__watched_agent.json")).exists() for u in plan["users"]):
    raise RuntimeError("primary policy must cover every user before optional pair closure")
users = [
    u
    for u in plan["users"]
    if not (CYCLE / "live" / (u["id"] + "__scheduled_research.json")).exists()
]
ledger = json.loads((CYCLE / "cost_ledger.json").read_text(encoding="utf-8"))
if ledger["holds"]:
    raise RuntimeError("wait for active workers and settle before pair closure")
settled = {e["id"]: e["usd"] for e in ledger["events"] if e["event"] == "settle"}
observed = 0.0
for p in (CYCLE / "model_audit").glob("*.json"):
    a = json.loads(p.read_text(encoding="utf-8"))
    c = a.get("context", {})
    if c.get("portfolio_id") in launch["users"] and c.get("arm") == "scheduled_research":
        observed += settled.get(a["reservation_id"], 0.0)
projected = observed / len(launch["users"]) * len(users)
seconds = (datetime.fromisoformat("2026-11-26T11:00:00+00:00") - datetime.now(UTC)).total_seconds()
allowed = (
    bool(users)
    and ledger["spent_usd"] + policy["cost_safety_factor"] * projected + policy["extra_reserve_usd"]
    <= policy["projected_ceiling_usd"]
    and seconds >= policy["min_seconds"]
)
record = {
    "time": datetime.now(UTC).isoformat(),
    "launched": allowed,
    "users": [u["id"] for u in users],
    "arms": ["scheduled_research"],
    "projected_incremental_usd": projected,
    "spent_at_decision": ledger["spent_usd"],
    "outcome_based_selection": False,
}
p = CYCLE / "pair_closure_launch.json"
if p.exists():
    record = json.loads(p.read_text(encoding="utf-8"))
    allowed = record["launched"]
else:
    dump(p, record)
print(json.dumps(record), flush=True)
if allowed:
    data = CycleData()
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(simulate, data, u, "scheduled_research", True) for u in users]
        for f in futures:
            f.result()
    dump(CYCLE / "pair_closure_summary.json", {"completed": len(users)})
