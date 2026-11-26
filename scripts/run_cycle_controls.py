"""Same-window numerical controls for every profile; model calls are forbidden."""

# ruff: noqa: E402
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from types import SimpleNamespace

from financial_strategy.portfolio import cycle_study
from financial_strategy.portfolio.cycle_data import CYCLE
from financial_strategy.portfolio.study import dump


class NoModelClient:
    def __init__(self, *args, **kwargs):
        self.client = SimpleNamespace(close=lambda: None)

    def choose(self, *args, **kwargs):
        raise AssertionError("numerical control cannot call a model")

    research = choose
    register_followups = choose


cycle_study.CycleClient = NoModelClient
plan = json.loads((CYCLE / "plan.json").read_text(encoding="utf-8"))
arms = ["buy_hold", "daily_quant", "weekly_quant"]
manifest = {
    "registered_at": datetime.now(UTC).isoformat(),
    "users": [u["id"] for u in plan["users"]],
    "arms": arms,
    "start": plan["live_start"],
    "end": plan["end"],
    "model_calls_allowed": False,
    "note": "paid flag is the short-window simulation mode; these controls make no model calls",
}
path = CYCLE / "numerical_control_manifest.json"
if not path.exists():
    dump(path, manifest)
data = cycle_study.CycleData()
with ThreadPoolExecutor(max_workers=3) as pool:
    jobs = [
        pool.submit(cycle_study.simulate, data, u, arm, True) for u in plan["users"] for arm in arms
    ]
    for f in as_completed(jobs):
        r = f.result()
        r["control_no_model"] = True
        dump(CYCLE / "live" / (r["user"]["id"] + "__" + r["arm"] + ".json"), r)
dump(CYCLE / "numerical_control_summary.json", {"completed": len(jobs), "model_calls": 0})
