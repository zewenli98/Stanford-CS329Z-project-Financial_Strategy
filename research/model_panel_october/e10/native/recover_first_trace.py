"""Recover the smoke day's original request bytes offline by matching the billed wire digests."""

import hashlib
import importlib.util
import json
import sqlite3
from unittest.mock import patch

from prepare_inputs import CAP, HERE, LEDGER, LOCAL, MODEL, ROOT, base, write
from trace_wire import record


def recover():
    day = "2026-11-03"
    report = json.loads((LOCAL / "audits" / (day + ".json")).read_bytes())
    assert report["clean"] and not report["provider_errors"]
    # The original graph emits full document names below a random temporary
    # directory. Keep this isolated replay root short on Windows.
    directory = LOCAL / "r"
    directory.mkdir(parents=True, exist_ok=True)
    expected_gens = {r["id"] for r in json.loads((LOCAL / "wires" / (day + ".json")).read_bytes())}
    with sqlite3.connect(LEDGER.resolve().as_uri() + "?mode=ro", uri=True) as con:
        source = {
            k: json.loads(data)
            for k, g, data in con.execute(
                "SELECT a.digest,a.generation_id,r.data FROM attempts a JOIN responses r ON a.digest=r.digest"
            )
            if g in expected_gens
        }
    assert len(source) == len(expected_gens)
    cfg = base()
    import research_native_revision as native

    class NoExternalRequests:
        def __init__(self, *_):
            pass

        def _reserve(self, digest, model, reservation):
            assert model == MODEL
            if digest not in source:
                return {"status": "reconstructed payload did not match an archived digest"}
            return {"status": "cached", "data": source[digest]}

        def summary(self):
            return {"method": "read-only returned receipt by original wire digest"}

    original_wire = native._wire

    def compare_wire(payload):
        data = original_wire(payload)
        if payload.get("provider", {}).get("only") == ["openai"]:
            key = hashlib.sha256(b"native-sdk-wire-v1\0" + data).hexdigest()
            if key in source:
                assert record(LOCAL / "reconstructed" / "research" / day, "research", data) == key
        return data

    pkg = importlib.util.spec_from_file_location("audit_template", HERE.parents[1] / "e7/runner.py")
    template = importlib.util.module_from_spec(pkg)
    pkg.loader.exec_module(template)
    template.HERE, template.ROOT, template.LOCAL = HERE, ROOT, directory
    template.LEDGER = directory / "zero_charge.sqlite"
    template.MODEL = template.REFERENCE = MODEL
    template.RATES = native.MODEL_RATES[MODEL]
    template.CAP, template.DAY_CAP = CAP, 0.45
    template.setup = lambda: (native, cfg, HERE / "macro/events.jsonl", None)
    with sqlite3.connect(template.LEDGER) as con:
        con.execute(
            "CREATE TABLE IF NOT EXISTS attempts(reserved_nanos INTEGER, charged_nanos INTEGER)"
        )
    with (
        patch.object(native, "OpenRouterResearch", NoExternalRequests),
        patch.object(native, "_wire", compare_wire),
        patch.object(native.httpx, "post", side_effect=AssertionError("network disabled")),
    ):
        try:
            template.run(day)
        finally:
            keys = {
                x.name.split(".")[0]
                for x in (LOCAL / "reconstructed" / "research" / day).glob("*.gz")
            }
            assert keys <= source.keys()
            names = [
                "range_predictions.json",
                "watchlist.json",
                "research_results.jsonl",
                "research_cards.json",
                "rejected_cards.json",
            ]
            matched_outputs = [
                n
                for n in names
                if (directory / "native" / day / n).exists()
                and (directory / "native" / day / n).read_bytes()
                == (LOCAL / "native" / day / n).read_bytes()
            ]
            if len(keys) == len(source):
                assert matched_outputs == names
            write(
                LOCAL / "reconstruction_audit.json",
                dict(
                    date=day,
                    available=len(source),
                    matched_original_wire_sha256=len(keys),
                    sent_during_replay=0,
                    matched_native_result_files=matched_outputs,
                    missing_digests=sorted(source.keys() - keys),
                ),
            )


if __name__ == "__main__":
    recover()
