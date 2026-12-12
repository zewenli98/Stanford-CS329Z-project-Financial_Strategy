"""Verify an adapter-reported Pydantic error using the pinned SDK and paid response offline."""

import argparse
import hashlib
import json
import os
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path

from run_october_original_research import LEDGER, ROOT, SNAP, materialize


def main(day):
    os.chdir(ROOT)
    config = materialize()
    import httpx
    from pydantic import ValidationError
    from probe_october_source_schema import decoded_worker, equivalent
    from research_native_revision import MeteredNativeClient, WorkerAction, _wire, load_adaptive_config

    base = SNAP / "short-id"
    audit_path = base / "audits" / f"{day}.json"
    saved = audit_path.with_suffix(".before-native-validation-audit.json")
    current = json.loads(audit_path.read_bytes())
    repeat = saved.is_file()
    original = saved.read_bytes() if repeat else audit_path.read_bytes()
    audit = json.loads(original)
    if repeat and current.get("original_transport_audit_sha256") != hashlib.sha256(original).hexdigest():
        raise ValueError("Initial producer receipt checksum mismatch")
    if audit["ok_to_import"] or audit["stop_reason"] or any(audit["counts"].get(k) for k in ("invalid_encoded_response", "skipped_after_stop")):
        raise ValueError("Expected an unreconciled, independently completed native run")
    if audit.get("distinct_questions_finished") != 100 or audit.get("full_candidate_count") != 100:
        raise ValueError("Incomplete day")
    day_dir = base / "native" / day
    manifest = (day_dir / "manifest.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != audit["native_manifest_sha256"] or json.loads(manifest)["status"] != "completed":
        raise ValueError("Native run has changed")
    calls = [json.loads(s) for s in (day_dir / "model_calls.jsonl").read_text(encoding="utf-8").splitlines()]
    failures = [c for c in calls if c.get("error_type") in {"JSONDecodeError", "ValidationError"} and c["schema_name"] == "WorkerAction"]
    if len(failures) != audit["counts"].get("native_invalid_model_reply"):
        raise ValueError("Cannot reconcile every affected attempt")
    received = {r["key"] for s in audit_path.with_suffix(".jsonl").read_text().splitlines() for r in [json.loads(s)]
                if r["http_status"] == 200 and r["dynamic_source_span"]}
    reports = []
    with tempfile.TemporaryDirectory() as temp:
        def replay(request):
            payload = json.loads(request.content)
            schema = payload["response_format"]["json_schema"]["schema"]
            before = schema["$defs"]["SourceSpan"]
            schema["$defs"]["SourceSpan"] = equivalent(before, "short-quote-id")
            payload["provider"] = {"only": ["openai"], "require_parameters": True, "allow_fallbacks": False,
                                   "max_price": {"prompt": 0.20, "completion": 1.20, "request": 0}}
            key = hashlib.sha256(b"native-sdk-wire-v1\0" + _wire(payload)).hexdigest()
            if key not in received:
                raise AssertionError("Wire request is absent from paid archive")
            with sqlite3.connect(LEDGER.resolve().as_uri()+"?mode=ro", uri=True) as db:
                data = db.execute("select r.data from responses r join attempts a using (digest) where a.digest=? and a.status='native_ok'", (key,)).fetchone()
            if data is None:
                raise AssertionError("Paid native response missing")
            counts = Counter()
            body = decoded_worker(json.loads(data[0]), before, "short-quote-id", stats=counts, validate_action=False)
            if not counts or set(counts) - {"decoded_exact_wire_spans", "model_returned_full_exact_original_span", "quote_free_native_parse"}:
                raise AssertionError("Citation could not be restored exactly")
            reports.append({"ledger_key": key, "wire_quotes": dict(counts)})
            return httpx.Response(200, request=request, json=body)

        agents = load_adaptive_config(config).agents.model_copy(update={"cache_path": Path(temp)/"cache", "recordings_path": Path(temp)/"recordings"})
        with httpx.Client(transport=httpx.MockTransport(replay)) as channel:
            client = MeteredNativeClient(agents, channel)
            for failure in failures:
                try:
                    parsed = client.generate(failure["role"], failure["payload"], WorkerAction, attempt_type=failure["attempt_type"])
                except (ValidationError, json.JSONDecodeError) as exc:
                    if type(exc).__name__ != failure["error_type"]:
                        raise ValueError(f"Original parser produced {type(exc).__name__}, recorded {failure['error_type']}") from exc
                    issues = ([dict(loc=e["loc"], type=e["type"], message=e["msg"]) for e in exc.errors()]
                              if isinstance(exc, ValidationError) else [dict(type="JSONDecodeError", message=str(exc))])
                    if not all(i["message"] in failure["error_message"] for i in issues):
                        raise ValueError("Pinned native diagnostic differs from recorded error")
                    reports[-1].update(issues=issues, original_error_type=failure["error_type"],
                                       expected_question=failure["payload"]["question"]["question_id"])
                else:
                    raise ValueError(f"Pinned native implementation accepted historical reply as {parsed.raw['tool']}: {reports[-1]}")
    if len(reports) != len(failures) or not all(r.get("issues") for r in reports):
        raise ValueError("Incomplete offline checks")
    if repeat:
        if json.loads(json.dumps(reports)) != current.get("offline_native_rejection_validation"):
            raise ValueError("Stored native replay proof differs from independently repeated result")
        print(f"Verified {len(reports)} recorded native domain rejection(s) for {day}; no writes")
        return
    saved.write_bytes(original)
    audit["original_transport_audit_sha256"] = hashlib.sha256(original).hexdigest()
    audit["offline_native_rejection_validation"] = reports
    audit["counts"]["native_domain_model_rejections_reproduced"] = audit["counts"].pop("native_invalid_model_reply")
    audit["counts"]["decoded_exact_wire_spans"] = audit["counts"].get("decoded_exact_wire_spans", 0) + sum(r["wire_quotes"].get("decoded_exact_wire_spans", 0) for r in reports)
    audit["ok_to_import"] = True
    temp_file = audit_path.with_suffix(".tmp")
    temp_file.write_text(json.dumps(audit, indent=2)+"\n", encoding="utf-8")
    temp_file.replace(audit_path)
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--day", required=True)
    main(cli.parse_args().day)
