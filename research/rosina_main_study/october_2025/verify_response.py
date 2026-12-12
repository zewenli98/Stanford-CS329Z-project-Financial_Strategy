"""Replay a complete native day using read-only paid records and its original SDK parser."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from copy import deepcopy
from unittest.mock import patch

import run_month as run


def summarize(day):
    root = run.LOCAL / "u"
    report = {}
    keys = []
    for name, folder in (("initial", "short-id"), ("replay", "short-id-replay")):
        day_dir = root / folder / "native" / day
        row = root / folder / "audits" / (day + ".json")
        audit = json.loads(row.read_bytes())
        trace = row.with_suffix(".jsonl")
        keys.append(Counter(x["key"] for x in map(json.loads, trace.read_bytes().splitlines())))
        report[name] = {
            k: audit[k]
            for k in (
                "paid_attempts",
                "day_charged_or_reserved_usd",
                "ok_to_import",
                "native_result_stop_reasons",
                "counts",
                "distinct_questions_finished",
                "native_manifest_sha256",
            )
        }
        report[name]["audit_sha256"] = hashlib.sha256(row.read_bytes()).hexdigest()
        report[name]["trace_sha256"] = hashlib.sha256(trace.read_bytes()).hexdigest()
        forecasts = day_dir / "range_predictions.json"
        report[name]["predictions_sha256"] = hashlib.sha256(forecasts.read_bytes()).hexdigest()
    if keys[0] != keys[1] or report["replay"]["paid_attempts"]:
        raise ValueError("The replay did not use exactly the original paid requests")
    if not report["replay"]["ok_to_import"]:
        raise ValueError("Replay did not pass native intake")
    report["wire_digest_multisets_equal"] = True
    report["paid_requests_replayed"] = keys[1].total()
    report["diagnosis"] = (
        "The gateway returned two concatenated JSON actions. The adapter failed to parse a single "
        "JSON document. Replaying the intact sequence after exact quote decoding through the "
        "pinned SDK led to abstention. The initial and recovered audits remain separate."
    )
    (run.HERE / (day + "_wire_replay.json")).write_text(json.dumps(report, indent=2) + "\n")


def decode_sequence(original):
    def decode(body, definition, mode, *, stats=None, validate_action=True):
        try:
            return original(body, definition, mode, stats=stats, validate_action=validate_action)
        except json.JSONDecodeError:
            if validate_action or mode != "short-quote-id":
                raise
        raw = body["choices"][0]["message"]["content"]
        decoder = json.JSONDecoder()
        output = []
        cursor = 0
        count = 0
        while cursor < len(raw):
            start = cursor + len(raw[cursor:]) - len(raw[cursor:].lstrip())
            output.append(raw[cursor:start])
            if start == len(raw):
                break
            action, end = decoder.raw_decode(raw, start)
            choice = deepcopy(body)
            choice["choices"][0]["message"]["content"] = raw[start:end]
            checked = original(choice, definition, mode, stats=stats, validate_action=False)
            restored = json.loads(checked["choices"][0]["message"]["content"])
            output.append(
                raw[start:end]
                if restored == action
                else json.dumps(restored, separators=(",", ":"), ensure_ascii=False)
            )
            cursor = end
            count += 1
        if count < 2:
            raise ValueError("Expected two or more complete JSON objects")
        translated = deepcopy(body)
        translated["choices"][0]["message"]["content"] = "".join(output)
        return translated

    return decode


def main(day, diagnose_only):
    run.setup()
    import probe_october_source_schema as transport
    import run_october_original_research as native
    import verify_october_native_rejections as verify

    native.SNAP = verify.SNAP = run.LOCAL / "u"
    verify.LEDGER = run.LEDGER
    native.LEDGER, native.SHARED_LIMIT = run.LEDGER, run.CAP
    with patch.object(transport, "decoded_worker", decode_sequence(transport.decoded_worker)):
        if diagnose_only:
            verify.main(day)
        else:
            sys.argv = [__file__, "--day", day, "--short-quote-id", "--replay-paid-only"]
            native.main()
            summarize(day)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("day")
    cli.add_argument("--diagnose-only", action="store_true")
    cli.add_argument("--summary-only", action="store_true")
    args = cli.parse_args()
    if args.summary_only:
        summarize(args.day)
    else:
        main(args.day, args.diagnose_only)
