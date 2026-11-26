"""Three-user depth ablation: identical legacy prompt, 5 versus 7 hard research turns."""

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
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime

from financial_strategy.portfolio import cycle_study
from financial_strategy.portfolio.cycle_agent import CycleClient
from financial_strategy.portfolio.cycle_data import CYCLE
from financial_strategy.portfolio.study import dump

original = CYCLE
variant = original / "depth7"
variant.mkdir(exist_ok=True)
for name in ("plan.json", "event_model.json", "nasdaq_aligned.npy"):
    if not (variant / name).exists():
        shutil.copy2(original / name, variant / name)


class DeeperClient(CycleClient):
    def __init__(self, lab, context):
        super().__init__(original / "supplement", dict(context, phase="depth7_ablation"))

    def research(self, question, cutoff, max_turns=5):
        return super().research(question, cutoff, max_turns=7)


policy = json.loads((original / "depth7_plan.json").read_text(encoding="utf-8"))
manifest = original / "depth7_launch.json"
if not manifest.exists():
    dump(manifest, dict(policy, launched=True, launched_at=datetime.now(UTC).isoformat()))
cycle_study.CYCLE = variant
cycle_study.CycleClient = DeeperClient
data = cycle_study.CycleData()
users = [u for u in data.plan["users"] if u["id"] in policy["users"]]


def evaluate(user):
    target = variant / "live" / (user["id"] + "__watched_agent_7turn.json")
    if target.exists():
        return json.loads(target.read_text(encoding="utf-8"))
    result = cycle_study.simulate(data, user, "watched_agent", True)
    result["arm"] = "watched_agent_7turn"
    result["research_turn_limit"] = 7
    dump(target, result)
    (variant / "live" / (user["id"] + "__watched_agent.json")).unlink()
    return result


with ThreadPoolExecutor(max_workers=3) as pool:
    futures = [pool.submit(evaluate, u) for u in users]
    for f in as_completed(futures):
        f.result()
dump(original / "depth7_summary.json", {"completed": len(users)})
