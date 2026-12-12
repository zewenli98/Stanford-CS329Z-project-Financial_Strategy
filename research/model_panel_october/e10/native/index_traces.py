"""Link request bytes, provider receipts, native research dates and simulated manager batches."""

import gzip
import hashlib
import json
import re
import sqlite3
from collections import Counter

import polars as pl

from prepare_inputs import HERE, LEDGER, LOCAL, sha, write


def index(out_dir=HERE):
    roots = {
        "captured at send": LOCAL / "sent",
        "reconstructed and hash-matched": LOCAL / "reconstructed",
    }
    bodies = {}
    for origin, root in roots.items():
        for path in root.glob("*/*/*.json.gz"):
            digest = path.name.split(".")[0]
            assert digest not in bodies
            bodies[digest] = origin, path
    by_gen = {}
    for path in (LOCAL / "wires").glob("*.json"):
        for r in json.loads(path.read_bytes()):
            if r.get("id"):
                by_gen[r["id"]] = (path.stem, r["schema"])
    with sqlite3.connect(LEDGER.resolve().as_uri() + "?mode=ro", uri=True) as con:
        records = con.execute(
            "SELECT a.digest,a.status,a.generation_id,r.data FROM attempts a "
            "LEFT JOIN responses r ON a.digest=r.digest ORDER BY a.rowid"
        ).fetchall()
    rows = []
    seen = set()
    for key, status, gen, response in records:
        digest = key.split(":")[0]
        if gen:
            assert gen not in seen
            seen.add(gen)
        response = json.loads(response) if response else None
        origin, path = bodies.get(digest, ("request digest only", None))
        date, schema = by_gen.get(gen, (None, None))
        stage = "manager" if status.startswith("portfolio") else "research"
        batch = None
        profiles = None
        n_messages = None
        request_sha = None
        if path:
            raw = gzip.decompress(path.read_bytes())
            request_sha = hashlib.sha256(raw).hexdigest()
            namespace = {
                "research": b"native-sdk-wire-v1\0",
                "manager": b"paired-portfolio-tools-v1\0",
            }[stage]
            assert hashlib.sha256(namespace + raw).hexdigest() == digest
            sent = json.loads(raw)
            n_messages = len(sent["messages"])
            if stage == "manager":
                prompt = sent["messages"][0]["content"]
                date = re.search(
                    r"^Before the regular session opens on (\d{4}-\d\d-\d\d)", prompt
                ).group(1)
                users = [int(x) for x in re.findall(r"^user (\d+):", prompt, re.M)]
                assert len(users) == 10 and users == list(range(users[0], users[0] + 10))
                profiles = ",".join(map(str, users))
                history = path.parent.name == "2026-11-A"
                manager_dir = "history_manager" if history else "manager"
                arm_tag = "llm_history_only" if history else "llm_with_range"
                batch = f"local/{manager_dir}/batches/{date}/{arm_tag}_1_{users[0] - 1}.json"
                assert (HERE / batch).exists(), batch
            else:
                assert date == path.parent.name
                assert schema == sent["response_format"]["json_schema"]["name"]
        if response:
            assert response["id"] == gen
        rows.append(
            dict(
                physical_attempt=key,
                stage=stage,
                date=date,
                native_schema=schema,
                profiles=profiles,
                manager_checkpoint=batch,
                request_origin=origin,
                request_path=path.relative_to(HERE).as_posix() if path else None,
                raw_http_body_sha256=request_sha,
                conversation_messages=n_messages,
                response_id=gen,
                response_available=bool(response),
                provider_status=status,
            )
        )
    out = out_dir / "trace_index.parquet"
    pl.DataFrame(rows, infer_schema_length=None).write_parquet(out)
    write(
        out_dir / "trace_coverage.json",
        dict(
            physical_attempts=len(rows),
            linked_research_dates=len(
                {r["date"] for r in rows if r["stage"] == "research" and r["date"]}
            ),
            linked_manager_batches=len(
                {r["manager_checkpoint"] for r in rows if r["manager_checkpoint"]}
            ),
            request_body_origins=dict(Counter(r["request_origin"] for r in rows)),
            original_responses=sum(r["response_available"] for r in rows),
            index_sha256=sha(out),
        ),
    )


if __name__ == "__main__":
    archive = HERE / "history" if (HERE / "history/activation.json").exists() else HERE
    index(archive)
