"""Match each offline-reconstructed request to its original receipt and provider response."""

import gzip
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

HERE = Path(__file__).resolve().parent


def check():
    local = HERE / "local"
    uri = (local / "budget.sqlite3").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        original = dict(db.execute("SELECT digest,generation_id FROM attempts"))
        replies = {r[0] for r in db.execute("SELECT digest FROM responses")}
        assert len(original) == db.execute("SELECT count(*) FROM attempts").fetchone()[0]
    assert set(original) == replies and len(set(original.values())) == len(original)
    recovered = set()
    by_date = {}
    for path in sorted((local / "wires").glob("*.json")):
        date = path.stem
        folder = local / "request_bodies" / date
        ids = {r["id"] for r in json.loads(path.read_bytes())}
        day = set()
        for f in folder.glob("*.json.gz"):
            raw = gzip.decompress(f.read_bytes())
            digest = hashlib.sha256(b"native-sdk-wire-v1\0" + raw).hexdigest()
            assert f.name == digest + ".json.gz" and digest not in recovered
            day.add(digest)
        assert {original[k] for k in day} == ids
        restored = json.loads((folder / "coverage.json").read_bytes())
        assert restored["expected"] == restored["matched"] == len(day)
        assert restored["network_calls"] == 0 and not restored["missing_digests"]
        recovered.update(day)
        by_date[date] = len(day)
    assert recovered == replies and len(by_date) == 16 and len(replies) == 5815
    output = dict(
        verified_days=by_date, verified_requests=len(recovered), provider_replies=len(replies)
    )
    (HERE / "wire_verification.json").write_text(json.dumps(output, indent=2) + "\n")
    print(len(recovered), "requests matched by digest and provider response ID")


if __name__ == "__main__":
    check()
