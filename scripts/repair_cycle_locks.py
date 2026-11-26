"""Replay only lock-interrupted paths; preserve original results and original prompt policy."""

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

import copy
import hashlib
import json
from datetime import UTC, datetime

from financial_strategy.portfolio import cycle_study
from financial_strategy.portfolio.cycle_agent import CycleClient
from financial_strategy.portfolio.cycle_data import CYCLE
from financial_strategy.portfolio.study import dump


class CompatibleReplayClient(CycleClient):
    def call(self, messages, **kwargs):
        # Keep the first cohort's exact research request text to reuse its frozen responses.
        if self.context["portfolio_id"].endswith("_s0"):
            messages = copy.deepcopy(messages)
            for message in messages:
                if message["role"] == "system":
                    message["content"] = message["content"].replace(
                        "at most 5 model turns", "at most 7 model turns"
                    )
        return super().call(messages, **kwargs)


cycle_study.CycleClient = CompatibleReplayClient
files = []
for path in sorted((CYCLE / "live").glob("*.json")):
    result = json.loads(path.read_text(encoding="utf-8"))
    if any(
        e["type"] == "PermissionError" and "cost_ledger.lock" in e["message"]
        for e in result["model_errors"]
    ):
        files.append((path, result))
ledger = json.loads((CYCLE / "cost_ledger.json").read_text(encoding="utf-8"))
if ledger["holds"]:
    raise RuntimeError("wait for all live workers before lock replay")
archive = CYCLE / "before_lock_repair"
archive.mkdir(exist_ok=True)
manifest = CYCLE / "lock_repair_manifest.json"
record = (
    json.loads(manifest.read_text(encoding="utf-8"))
    if manifest.exists()
    else {
        "policy": (
            "all paths with observed lock PermissionError; "
            "selection does not use investment outcomes"
        ),
        "repairs": [],
    }
)
restored = []
if files:
    for audit_file in (CYCLE / "model_audit").glob("*.json"):
        audit = json.loads(audit_file.read_text(encoding="utf-8"))
        cached = CYCLE / "response_cache" / (audit["hash"] + ".json")
        if audit.get("status") != "completed" or cached.exists():
            continue
        if not audit.get("response", {}).get("choices"):
            continue
        expected_hash = hashlib.sha256(
            json.dumps(audit["request"], ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()
        if expected_hash != audit["hash"]:
            raise RuntimeError("original response hash mismatch")
        dump(cached, audit["response"])
        restored.append(audit_file.stem)
record.setdefault("restored_response_audits", []).extend(restored)
data = cycle_study.CycleData() if files else None
for path, original in files:
    archived = archive / (datetime.now(UTC).strftime("%H%M%S_") + path.name)
    path.rename(archived)
    spent_before = json.loads((CYCLE / "cost_ledger.json").read_text(encoding="utf-8"))["spent_usd"]
    try:
        repaired = cycle_study.simulate(data, original["user"], original["arm"], True)
    except BaseException:
        # Restore the original complete trajectory if the replay itself aborts.
        if not path.exists():
            archived.rename(path)
        raise
    record["repairs"].append(
        {
            "user": original["user"]["id"],
            "arm": original["arm"],
            "archived_path": str(archived),
            "original_errors": original["model_errors"],
            "original_summary": original["summary"],
            "repaired_summary": repaired["summary"],
            "remaining_errors": repaired["model_errors"],
            "additional_charged_usd": json.loads(
                (CYCLE / "cost_ledger.json").read_text(encoding="utf-8")
            )["spent_usd"]
            - spent_before,
        }
    )
    dump(manifest, record)
record["total_additional_charged_usd"] = sum(r["additional_charged_usd"] for r in record["repairs"])
record["finished_at"] = datetime.now(UTC).isoformat()
record["spent_usd_after"] = json.loads((CYCLE / "cost_ledger.json").read_text(encoding="utf-8"))[
    "spent_usd"
]
dump(manifest, record)
print(
    json.dumps({"repaired_paths": len(files), "spent_usd": record["spent_usd_after"]}), flush=True
)
