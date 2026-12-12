"""Replay the frozen October research graph against recorded responses only."""

import argparse
import gzip
import hashlib
import json
import shutil
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from threading import Lock
from unittest.mock import patch

import runner

HERE = Path(__file__).resolve().parent


def recover(day):
    local = HERE / "local"
    dest = local / "request_bodies" / day
    dest.mkdir(parents=True, exist_ok=True)
    ids = {r["id"] for r in json.loads((local / "wires" / (day + ".json")).read_bytes())}
    with closing(sqlite3.connect(runner.LEDGER.as_uri() + "?mode=ro", uri=True)) as db:
        known = {
            k: json.loads(v)
            for k, g, v in db.execute(
                "SELECT digest,generation_id,data FROM attempts JOIN responses USING(digest)"
            )
            if g in ids
        }
    assert len(known) == len(ids)
    originally = runner.setup()
    native = originally[0]
    to_wire = native._wire
    guard = Lock()

    def capture(obj):
        wire = to_wire(obj)
        key = hashlib.sha256(b"native-sdk-wire-v1\0" + wire).hexdigest()
        if key in known:
            with guard:
                output = dest / (key + ".json.gz")
                if not output.exists():
                    output.write_bytes(gzip.compress(wire, compresslevel=3, mtime=0))
        return wire

    class LocalResponses:
        def __init__(self, *args):
            pass

        def _reserve(self, key, model, limit):
            assert model == runner.MODEL
            if key in known:
                return {"status": "cached", "data": known[key]}
            return {"status": "offline_digest_missing"}

        def summary(self):
            return {"offline_replay": True}

    with tempfile.TemporaryDirectory(prefix="r",dir=local,ignore_cleanup_errors=True) as folder:
        scratch = Path(folder)
        stub = scratch / "ledger.sqlite"
        with closing(sqlite3.connect(stub)) as db:
            db.execute("CREATE TABLE attempts (reserved_nanos INTEGER,charged_nanos INTEGER)")
        if day != "2026-10-01":
            (scratch / "audits").mkdir()
            shutil.copyfile(local / "audits/2026-10-01.json", scratch / "audits/2026-10-01.json")
        with (
            patch.object(runner, "LOCAL", scratch),
            patch.object(runner, "LEDGER", stub),
            patch.object(runner, "setup", lambda: originally),
            patch.object(native, "_wire", capture),
            patch.object(native, "OpenRouterResearch", LocalResponses),
            patch.object(native.httpx, "post", side_effect=AssertionError("offline mode")),
        ):
            try:
                runner.run(day)
            finally:
                recovered = {p.name.split(".")[0] for p in dest.glob("*.json.gz")}
                assert recovered <= known.keys()
                record = dict(
                    expected=len(known),
                    matched=len(recovered),
                    network_calls=0,
                    missing_digests=sorted(known.keys() - recovered),
                )
                (dest / "coverage.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dates", nargs="+")
    for date in parser.parse_args().dates:
        print(date, recover(date), flush=True)
