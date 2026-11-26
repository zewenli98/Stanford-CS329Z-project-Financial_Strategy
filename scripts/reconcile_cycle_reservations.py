"""Reconcile reservations only after all model worker pools have exited."""

# ruff: noqa: E402
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")

import json
from datetime import UTC, datetime

from financial_strategy.portfolio.cycle_data import CYCLE
from financial_strategy.portfolio.live import DollarLedger
from financial_strategy.portfolio.study import dump

# The orchestrator invokes this only after the corresponding completion summary exists.
if not (CYCLE / "extension_summary.json").exists():
    raise RuntimeError("old worker pool has not joined")
ledger = DollarLedger(CYCLE / "cost_ledger.json")
manifest = CYCLE / "reservation_reconciliation.json"
record = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {"entries": []}
for key, reserved in list(ledger.read()["holds"].items()):
    audit_path = CYCLE / "model_audit" / (key + ".json")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("status") not in ("completed", "failed"):
        raise RuntimeError("cannot reconcile an unconfirmed model request automatically: " + key)
    cost = audit["charged_usd"] if audit["status"] == "completed" else reserved
    ledger.settle(key, cost, "reconciled_after_lock_error")
    record["entries"].append(
        {
            "id": key,
            "time": datetime.now(UTC).isoformat(),
            "cost": cost,
            "audit_status": audit["status"],
            "basis": "terminal provider audit after worker pool exit",
        }
    )
dump(manifest, record)
print(
    json.dumps(
        {"reconciled_total": len(record["entries"]), "holds_remaining": len(ledger.read()["holds"])}
    ),
    flush=True,
)
