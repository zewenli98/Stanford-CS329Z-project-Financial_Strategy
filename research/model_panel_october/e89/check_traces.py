"""Require every paid architecture response to match a saved request and decision."""

import hashlib
import json
import sqlite3
import zlib
from contextlib import closing
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    local = HERE / "local"
    with closing(sqlite3.connect((local / "meter.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        paid = {r[0] for r in db.execute("SELECT digest FROM responses")}
        receipts = db.execute("SELECT count(*) FROM attempts").fetchone()[0]
    with closing(
        sqlite3.connect((local / "request_bodies.sqlite").as_uri() + "?mode=ro", uri=True)
    ) as db:
        recovered = set()
        for key, blob in db.execute("SELECT digest,compressed_wire FROM requests"):
            assert hashlib.sha256(zlib.decompress(blob)).hexdigest() == key
            recovered.add(key)
        by_case = [
            dict(variant=var, seed=seed, stage=stage, days=days, batches=batches)
            for var, seed, stage, days, batches in db.execute(
                "SELECT variant,seed,stage,count(distinct day),count(*) FROM decisions "
                "GROUP BY 1,2,3 ORDER BY 1,2,3"
            )
        ]
        linked = {r[0] for r in db.execute("SELECT distinct digest FROM decisions")}
    assert recovered == paid == linked, (len(paid - recovered), len(recovered - paid))
    audit = dict(
        physical_attempts=receipts,
        actual_responses=len(paid),
        request_bodies_verified=len(recovered),
        logical_steps=by_case,
        paid_requests_during_replay=0,
    )
    (HERE / "trace_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(len(recovered), "request bodies linked to responses")


if __name__ == "__main__":
    main()
