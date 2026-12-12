"""Read-only reconciliation of physical November calls, receipts and unresolved allocations."""

import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from decimal import Decimal

import polars as pl

from prepare_inputs import CAP, HERE, LEDGER, LOCAL, MODEL, write


def verify(out_dir=HERE):
    assert LEDGER.exists()
    with sqlite3.connect(LEDGER.resolve().as_uri() + "?mode=ro", uri=True) as con:
        calls = con.execute(
            "SELECT a.digest,a.model,a.status,a.reserved_nanos,a.charged_nanos,a.generation_id,r.data "
            "FROM attempts AS a LEFT JOIN responses AS r ON r.digest=a.digest ORDER BY a.rowid"
        ).fetchall()
    rowset = []
    generations = set()
    statuses = Counter()
    billed = defaultdict(int)
    unresolved = defaultdict(int)
    a_requests = {p.name.split(".")[0] for p in (LOCAL / "sent/manager/2026-11-A").glob("*.gz")}
    for digest, model, status, hold, charged, generation, raw in calls:
        assert model == MODEL
        stage = (
            "manager"
            if status.startswith("portfolio")
            else "research"
            if status.startswith("native")
            else "pending"
        )
        if digest.split(":")[0] in a_requests:
            stage = "history_manager"
        statuses[status] += 1
        if raw:
            body = json.loads(raw)
            assert body["provider"] == "OpenAI" and body["model"].startswith(MODEL)
            assert body["id"] == generation and generation not in generations and generation
            generations.add(generation)
            assert charged is not None and 0 <= charged <= hold
            nanos = Decimal(str(body["usage"]["cost"])) * 10**9
            # _clean_usage rounds a billed nonnegative amount upwards to nanodollars.
            assert 0 <= Decimal(charged) - nanos < 1
            receipt_hash = hashlib.sha256(raw.encode()).hexdigest()
        else:
            receipt_hash = None
        if charged is None:
            unresolved[stage] += hold
        else:
            billed[stage] += charged
        rowset.append(
            dict(
                stage=stage,
                status=status,
                wire_digest=digest,
                model=model,
                provider="OpenAI" if raw else None,
                generation_id=generation,
                receipt_sha256=receipt_hash,
                billed_nanos=charged,
                unknown_reserved_nanos=hold if charged is None else 0,
            )
        )
    commitment = (sum(billed.values()) + sum(unresolved.values())) / 1e9
    activation = HERE / "history/activation.json"
    effective_cap = (
        json.loads(activation.read_bytes())["activated_combined_cap_usd"]
        if activation.exists()
        else CAP
    )
    assert commitment <= effective_cap
    pl.DataFrame(rowset, infer_schema_length=None).write_parquet(out_dir / "cost_receipts.parquet")
    report = dict(
        physical=len(calls),
        confirmed_official=len(generations),
        statuses=dict(statuses),
        billed_usd={s: n / 1e9 for s, n in billed.items()},
        unknown_reserved_usd={s: n / 1e9 for s, n in unresolved.items()},
        committed_usd=commitment,
        hard_cap_usd=effective_cap,
        uncommitted_usd=round(effective_cap - commitment, 8),
    )
    write(out_dir / "cost.json", report)
    return report


if __name__ == "__main__":
    archive = HERE / "history" if (HERE / "history/activation.json").exists() else HERE
    print(json.dumps(verify(archive), indent=2))
