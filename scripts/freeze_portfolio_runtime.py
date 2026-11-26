"""Freeze the exact experiment implementation before live holdout dispatch."""

import hashlib
from datetime import UTC, datetime

from financial_strategy.portfolio.study import LAB, ROOT, dump

files = sorted((ROOT / "src/financial_strategy/portfolio").glob("*.py"))
files += sorted((ROOT / "tests").glob("test_portfolio*.py"))
record = {
    "time": datetime.now(UTC).isoformat(),
    "files": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    "model_sha256": hashlib.sha256((LAB / "event_model.json").read_bytes()).hexdigest(),
    "plan_sha256": hashlib.sha256((LAB / "plan.json").read_bytes()).hexdigest(),
    "notes": [
        "No coefficients or strategy thresholds selected after reading holdout returns.",
        "Development transport failure fixed by removing unsupported parallel_tool_calls.",
        "Auxiliary constraint audit generalized; current weight audit serialized explicitly.",
        "These implementation corrections do not select a better-performing strategy.",
    ],
}
path = LAB / "runtime_before_live_holdout.json"
if path.exists():
    raise RuntimeError("runtime already frozen")
dump(path, record)
print("Runtime frozen:", path)
