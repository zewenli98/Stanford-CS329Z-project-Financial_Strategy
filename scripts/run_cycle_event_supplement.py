"""Additional $10: matched event-only model controls, optionally expanded to tilted users."""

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

import argparse
import copy
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime

from financial_strategy.portfolio import cycle_study
from financial_strategy.portfolio.cycle_agent import CycleClient
from financial_strategy.portfolio.cycle_data import CYCLE
from financial_strategy.portfolio.live import DollarLedger
from financial_strategy.portfolio.study import dump


class EventControlClient(CycleClient):
    def __init__(self, lab, context):
        super().__init__(CYCLE / "supplement", dict(context, phase="additional_event_control"))

    def call(self, messages, **kwargs):
        if self.context["portfolio_id"].endswith("_s0"):
            messages = copy.deepcopy(messages)
            for message in messages:
                if message["role"] == "system":
                    message["content"] = message["content"].replace(
                        "at most 5 model turns", "at most 7 model turns"
                    )
        return super().call(messages, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tilted", action="store_true")
    args = parser.parse_args()
    supp = CYCLE / "supplement"
    ledger = DollarLedger(supp / "cost_ledger.json", cap=10)
    plan = json.loads((CYCLE / "plan.json").read_text(encoding="utf-8"))
    suffix = "extension_" if args.tilted else ""
    policy_path = CYCLE / ("supplement_event_" + suffix + "plan.json")
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    manifest = CYCLE / ("supplement_event_" + suffix + "launch.json")
    allowed = True
    if args.tilted:
        if not (CYCLE / "supplement_event_summary.json").exists():
            raise RuntimeError("equal-weight event controls must finish first")
        state = ledger.read()
        seconds = (
            datetime.fromisoformat("2026-11-26T11:00:00+00:00") - datetime.now(UTC)
        ).total_seconds()
        allowed = (
            not state["holds"]
            and state["spent_usd"] * (1 + policy["cost_safety_factor"])
            <= policy["projected_cap_usd"]
            and seconds >= policy["minimum_seconds_before_cutoff"]
        )
    if not manifest.exists():
        dump(
            manifest,
            dict(
                policy,
                launched=allowed,
                launched_at=datetime.now(UTC).isoformat(),
                spent_at_decision=ledger.read()["spent_usd"],
            ),
        )
    else:
        allowed = json.loads(manifest.read_text(encoding="utf-8"))["launched"]
    if not allowed:
        print(json.dumps({"extension_declined_for_cost_or_time": True}), flush=True)
        return
    cache = supp / "response_cache"
    cache.mkdir(exist_ok=True)
    for original in (CYCLE / "response_cache").glob("*.json"):
        target = cache / original.name
        if not target.exists():
            try:
                os.link(original, target)
            except OSError:
                pass
    cycle_study.CycleClient = EventControlClient
    data = cycle_study.CycleData()
    users = [u for u in plan["users"] if u["id"] in policy["users"]]
    users.sort(key=lambda u: (u["risk_multiple"], u["basket"]))
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [
            pool.submit(cycle_study.simulate, data, u, "event_research", True) for u in users
        ]
        for future in as_completed(futures):
            future.result()
    dump(
        CYCLE / ("supplement_event_" + suffix + "summary.json"),
        {"completed": len(users), "cap_usd": 10},
    )


if __name__ == "__main__":
    main()
