"""Merge explicitly selected, completed October research runs with known nonresearch days."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from tempfile import gettempdir

import yaml
from october_portfolio_study import month_sessions
from prepare_october_research_inputs import (
    HEADER,
    OUTPUT,
    ROOT,
    canonical,
    csv_data,
    digest,
    publish,
    sorted_rank,
)
from run_llm_portfolio_rebalance import earnings_sessions

from financial_strategy.adaptive.config import load_adaptive_config
from financial_strategy.audit.writer import verify_manifest
from financial_strategy.data.calendar import TradingCalendar

CONFIG = "configs/adaptive_range_100_compact_live.yaml"
COMMIT = "1efcd2f8ae29db8de0c0e341736fd3be6b3dff8d"
PANEL = "rebuilt_forecasts.csv"
SOURCES = "rebuilt_forecasts_manifest.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def stored_path(path):
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def baseline_reference(directory):
    reference = read_json(directory / "manifest.json")
    require(reference["reference_commit"] == COMMIT, "Unexpected baseline reference commit")
    require(reference["source_sha256"][CONFIG] == digest(ROOT / CONFIG), "Source config differs")
    baseline_file = directory / "b0.csv"
    require(reference["result_sha256"]["b0.csv"] == digest(baseline_file), "B0 checksum differs")
    by_date = defaultdict(dict)
    with baseline_file.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            day, symbol = row["target_session"], canonical(row["symbol"])
            require(symbol not in by_date[day], f"Duplicate B0 row: {day} {symbol}")
            value = float(row["baseline_range"])
            require(math.isfinite(value) and value >= 0, f"Invalid B0 value: {day} {symbol}")
            by_date[day][symbol] = (value, int(row["baseline_rank"]))
    dates = reference["dates"]
    universe = {
        canonical(item["symbol"])
        for item in read_json(ROOT / load_adaptive_config(ROOT / CONFIG).data.universe)[
            "securities"
        ]
    }
    calendar = TradingCalendar()
    sessions = month_sessions(calendar, reference.get("study_month", "2026-10"))
    require(set(dates) == set(map(str, sessions)) == set(by_date), "Incorrect calendar dates")
    require(
        {d for d, r in dates.items() if r["original_research_triggered"]}
        == set(map(str, earnings_sessions(calendar, sessions))),
        "Invalid research schedule",
    )
    for day, values in by_date.items():
        require(len(universe) == 100 and set(values) == universe, f"Incorrect B0 universe: {day}")
        ranks = sorted_rank({s: v for s, (v, _) in values.items()})
        require(all(r == ranks[s] for s, (_, r) in values.items()), f"Incorrect B0 ranks: {day}")
    return reference, by_date


def native_outcomes(directory, pool, audit, day):
    aliases = read_json(directory / "private_mapping.json")["companies"]
    expected = {a for a, s in aliases.items() if canonical(s) in pool}
    require(len(expected) == 100, f"Missing company aliases: {day}")
    assignments = {}
    with (directory / "research_questions.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            q = json.loads(line)["question"]
            qid, names = q["question_id"], q["symbols"]
            require(
                len(names) == 1 and assignments.setdefault(qid, names[0]) == names[0],
                f"Ambiguous company assignment: {day} {qid}",
            )
    with (directory / "research_results.jsonl").open(encoding="utf-8") as stream:
        results = [json.loads(line) for line in stream]
    ids = {r["question_id"] for r in results}
    require(
        len(ids) == len(results) == 100 and {assignments.get(q) for q in ids} == expected,
        f"Native worker results omit a company: {day}",
    )
    reasons = dict(Counter(r["stop_reason"] for r in results))
    require(
        reasons == audit["native_result_stop_reasons"]
        and reasons.get("INPUT_LIMIT_EXCEEDED", 0) == audit["native_input_limit_count"],
        f"Native worker result counts do not match audit: {day}",
    )
    return reasons


def trace_outcomes(trace, counts, reasons, day):
    """A wrapped HTTP 502 can represent a provider receipt or unconfirmed delivery."""
    outcomes, receipts = Counter(), Counter()
    receipt_keys = defaultdict(set)
    if trace.exists():
        with trace.open(encoding="utf-8") as stream:
            for line in stream:
                entry = json.loads(line)
                ledger = (entry.get("ledger") or [None])[0]
                code, error = entry["http_status"], entry.get("local_error")
                key = entry.get("key")
                require(
                    isinstance(key, str) and re.fullmatch(r"[0-9a-f]{64}", key),
                    f"Missing metered request digest: {day}",
                )
                terminal_worker = entry.get("schema") == "WorkerAction" and bool(
                    entry.get("terminal")
                )
                outcomes["terminal_worker_attempts"] += terminal_worker
                if 200 <= code < 300:
                    require(
                        not error and ledger in {"native_ok", "native_ok_billing_unknown"},
                        f"Successful request lacks a model receipt: {day}",
                    )
                    outcomes["ok"] += 1
                    outcomes["terminal_worker_successes"] += terminal_worker
                    outcomes["success_price_unknown"] += ledger == "native_ok_billing_unknown"
                    continue
                # The ledger stores the provider code before unpriced failures are
                # wrapped in a 502. Replayed metered errors carry a previous_ prefix.
                receipt = re.fullmatch(
                    r"native_http_([45][0-9]{2})(?:_billing_unknown)?", ledger or ""
                )
                allowed_errors = {"native_billing_unknown", ledger, f"previous_{ledger}"}
                require(
                    error in allowed_errors and (receipt or ledger == "native_billing_unknown"),
                    f"Unverified or locally blocked metered request: {day} {error}",
                )
                if receipt:
                    receipts[receipt[1]] += 1
                    receipt_keys[receipt[1]].add(key)
                else:
                    outcomes["unconfirmed_delivery"] += 1
                outcomes["replayed_failure"] += error == f"previous_{ledger}"
                outcomes["error"] += 1
    require(
        outcomes["ok"] == counts.get("ok", 0)
        and outcomes["error"] == counts.get("error", 0)
        and outcomes["ok"] + outcomes["error"] == counts.get("forwarded_to_meter", 0),
        f"Incomplete transport ledger: {day}",
    )
    require(
        outcomes["ok"] + outcomes["error"] or reasons.get("INPUT_LIMIT_EXCEEDED") == 100,
        f"No requests or native input-limit outcomes: {day}",
    )
    require(
        outcomes["ok"] or receipts or not outcomes["error"],
        f"No confirmed upstream delivery for the entire research day: {day}",
    )
    # Zero accepted cards alone is legitimate. A day with no ordinary outcomes
    # after upstream failures cannot establish that no research signal existed.
    decided = sum(
        n
        for s, n in reasons.items()
        if s
        in {
            "accepted",
            "no_card",
            "archive_insufficient",
            "abstained",
            "repair_rejected",
            "repair_limit",
            "worker_limit",
            "tool_limit",
            "deterministic_rejected",
        }
    )
    all_terminals_failed = bool(
        outcomes["terminal_worker_attempts"]
        and not outcomes["terminal_worker_successes"]
        and not reasons.get("accepted")
    )
    systemic = bool(
        outcomes["error"] and (not outcomes["ok"] or not decided or all_terminals_failed)
    )
    return {
        "ok": outcomes["ok"],
        "errors": outcomes["error"],
        "provider_http_receipts": dict(receipts),
        "distinct_provider_http_request_digests": {
            code: len(keys) for code, keys in receipt_keys.items()
        },
        "unconfirmed_deliveries": outcomes["unconfirmed_delivery"],
        "replayed_failures": outcomes["replayed_failure"],
        "successful_responses_with_unknown_price": outcomes["success_price_unknown"],
        "native_worker_decisions": decided,
        "systemically_degraded": systemic,
        "terminal_worker_attempts": outcomes["terminal_worker_attempts"],
        "successful_terminal_worker_responses": outcomes["terminal_worker_successes"],
        "research_quality": (
            "all_requested_terminal_worker_responses_failed"
            if all_terminals_failed
            else "systemic_upstream_failure_no_usable_research"
            if systemic
            else "completed_with_upstream_errors"
            if outcomes["error"]
            else "all_assignments_input_limited"
            if reasons.get("INPUT_LIMIT_EXCEEDED") == 100
            else "completed_without_transport_errors"
        ),
    }


def read_completed_run(directory, reference, baselines, config):
    task = read_json(directory / "task.json")
    day = task["target_session"]
    dates = reference["dates"]
    require(
        day in dates and dates[day]["original_research_triggered"],
        f"Unexpected research date: {day}",
    )
    require(
        directory.parent.name == "native" and directory.name == day,
        f"Invalid native run path: {directory}",
    )
    audit_file = directory.parent.parent / "audits" / f"{day}.json"
    audit = read_json(audit_file)
    require(
        audit.get("ok_to_import") is True, f"Missing positive transport completion approval: {day}"
    )
    require("stop_reason" in audit and audit["stop_reason"] is None, f"Transport stopped: {day}")
    counts = audit["counts"]
    require(
        not any(
            counts.get(k)
            for k in (
                "skipped_after_stop",
                "invalid_encoded_response",
                "native_invalid_model_reply",
            )
        ),
        f"Transport skipped requests or failed response decoding: {day}",
    )
    cutoff = datetime.fromisoformat(dates[day]["cutoff"])
    require(
        datetime.fromisoformat(task["decision_cutoff"]) == cutoff
        and datetime.fromisoformat(audit["cutoff"]) == cutoff,
        f"Cutoff differs: {day}",
    )
    require(
        (audit["day"], audit["commit"], audit["universe"], audit["original_config_sha256"])
        == (day, COMMIT, 100, reference["source_sha256"][CONFIG]),
        f"Run source differs: {day}",
    )
    require(
        audit["worker_wire"] == "single_action_grounded_v4",
        f"Original worker protocol differs: {day}",
    )
    variant = audit["transport_variant"]
    replay_only = audit.get("paid_wire_replay_only") is True
    if replay_only:
        require(
            audit["paid_attempts"] == 0 and audit["shared"]["mode"] == "read-only-sqlite",
            f"Paid-wire replay made new requests: {day}",
        )
    require(
        variant in {"original", "json-literal-enum", "short-quote-id"},
        f"Unknown transport variant: {day}",
    )
    manifest_hash = digest(directory / "manifest.json")
    require(
        audit["native_manifest_sha256"] == manifest_hash,
        f"Transport approval belongs to another native archive: {day}",
    )
    manifest = verify_manifest(directory)
    status = read_json(directory / "status.json")
    for record in (manifest, status):
        require(
            record["status"] == "completed" and record["run_id"] == day,
            f"Unfinished native run: {day}",
        )
    trace = audit_file.with_suffix(".jsonl")
    native = yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8"))
    # The later exact-read worker introduced this field. It is absent in v4.
    require(
        native["adaptive"]
        == config.adaptive.model_dump(mode="json", exclude={"worker_citation_mode"}),
        f"Native research settings differ: {day}",
    )
    for k, v in config.agents.model_dump(mode="json").items():
        if k not in {"cache_path", "recordings_path"}:
            require(native["agents"][k] == v, f"Native model setting differs: {day} {k}")
    require(
        task["universe_snapshot_id"] == config.task.universe_snapshot_id,
        f"Frozen universe differs: {day}",
    )
    expected_task = config.task.model_dump(
        mode="json", exclude={"target_session", "decision_cutoff"}
    )
    for name, value in expected_task.items():
        require(
            task[name] == value and native["task"][name] == value,
            f"Task setting differs: {day} {name}",
        )
    require(
        native["task"]["target_session"] == day
        and datetime.fromisoformat(native["task"]["decision_cutoff"]) == cutoff,
        f"Native configuration cutoff differs: {day}",
    )
    pool = read_json(directory / "research_screening.json")
    base = baselines[day]
    require(
        pool["eligible_count"] == pool["candidate_count"] == len(pool["candidate_symbols"]) == 100
        and pool["candidate_limit"] is None
        and {canonical(s) for s in pool["candidate_symbols"]} == set(base),
        f"Research omitted candidates: {day}",
    )
    reasons = native_outcomes(directory, set(base), audit, day)
    transport = trace_outcomes(trace, counts, reasons, day)
    saved_base = read_json(directory / "baseline_values.json")
    expected_base = {s: v for s, (v, _) in base.items()}
    require(
        len(saved_base) == 100
        and {canonical(s): v for s, v in saved_base.items()} == expected_base,
        f"Native source baseline differs: {day}",
    )
    predictions = read_json(directory / "range_predictions.json")
    symbols = [canonical(row["symbol"]) for row in predictions]
    require(
        len(symbols) == 100 and set(symbols) == set(base), f"Incomplete published universe: {day}"
    )
    values = {}
    rows = []
    for rank, (symbol, entry) in enumerate(zip(symbols, predictions, strict=True), 1):
        value = entry["predicted_range"]
        require(
            type(value) in (float, int) and math.isfinite(value) and value >= 0,
            f"Invalid forecast: {day} {symbol}",
        )
        require(
            entry["baseline_range"] == base[symbol][0] and entry.get("range_rank", rank) == rank,
            f"Published baseline or rank differs: {day} {symbol}",
        )
        values[symbol] = value
        rows.append([day, symbol, *base[symbol], value, rank])
    require(symbols == list(sorted_rank(values)), f"Published rank order differs: {day}")
    provenance = {
        "source": "independent_research_rerun",
        "independently_rebuilt_research": True,
        "native_directory": stored_path(directory),
        "native_manifest_sha256": manifest_hash,
        "transport_audit": stored_path(audit_file),
        "transport_audit_sha256": digest(audit_file),
        "transport_trace_sha256": digest(trace) if trace.is_file() else None,
        "worker_wire": audit["worker_wire"],
        "transport_variant": variant,
        "paid_wire_replay_only": replay_only,
        "model": native["agents"]["model"],
        "cutoff": cutoff.isoformat(),
        "research_execution_stop_reason": read_json(directory / "execution.json")["stop_reason"],
        "native_input_limit_count": audit["native_input_limit_count"],
        "native_result_stop_reasons": audit["native_result_stop_reasons"],
        "transport_counts": counts,
        "transport_outcomes": transport,
        "predictions_changed_from_B0": sum(v != expected_base[s] for s, v in values.items()),
    }
    return day, rows, provenance


def merge(run_dirs, baseline_dir=OUTPUT, output=OUTPUT):
    # Two day completions may arrive simultaneously. Hold an OS-released lock across
    # the read/merge/publication so the second caller retains the first day's selection.
    key = hashlib.sha256(os.path.normcase(str(output.resolve())).encode()).hexdigest()
    with (Path(gettempdir()) / f"october-research-merge-{key}.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
        return merge_selected(run_dirs, baseline_dir, output)


def merge_selected(run_dirs, baseline_dir, output):
    reference, baselines = baseline_reference(baseline_dir)
    config = load_adaptive_config(ROOT / CONFIG)
    output.mkdir(parents=True, exist_ok=True)
    sources_file = output / SOURCES
    retained = {}
    if sources_file.exists():
        old = read_json(sources_file)
        for day, source in old["dates"].items():
            if source.get("independently_rebuilt_research"):
                retained[day] = source
    selected = {(ROOT / s["native_directory"]).resolve() for s in retained.values()}
    selected.update(Path(run).resolve() for run in run_dirs)
    coverage = {}
    for directory in sorted(selected):
        day, rows, source = read_completed_run(directory, reference, baselines, config)
        require(day not in coverage, f"Multiple selected research runs for {day}")
        if day in retained:
            for key in (
                "native_manifest_sha256",
                "transport_audit_sha256",
                "transport_trace_sha256",
            ):
                require(
                    retained[day][key] == source[key],
                    f"Previously published research changed: {day}",
                )
        coverage[day] = (rows, source)
    dates = sorted(reference["dates"])
    for day in dates:
        if not reference["dates"][day]["original_research_triggered"]:
            base = baselines[day]
            rows = [[day, s, *base[s], *base[s]] for s in sorted(base, key=lambda s: base[s][1])]
            coverage[day] = (
                rows,
                {
                    "source": "original_nonresearch_day_B_equals_B0",
                    "independently_rebuilt_research": False,
                    "cutoff": reference["dates"][day]["cutoff"],
                    "predictions_changed_from_B0": 0,
                },
            )
    missing = [d for d in dates if d not in coverage]
    prefix = dates[: dates.index(missing[0])] if missing else dates
    degraded = sorted(
        d
        for d, (_, s) in coverage.items()
        if s.get("transport_outcomes", {}).get("systemically_degraded")
    )
    output_rows = [row for d in dates if d in coverage for row in coverage[d][0]]
    data = csv_data(output_rows, HEADER)
    result = {
        "reference_commit": COMMIT,
        "contains_original_recorded_research_days": False,
        "baseline_manifest_sha256": digest(baseline_dir / "manifest.json"),
        "baseline_csv_sha256": reference["result_sha256"]["b0.csv"],
        "available_sessions": sorted(coverage),
        "missing_research_sessions": missing,
        "continuous_prefix": prefix,
        "systemically_degraded_sessions": degraded,
        "continuous_prefix_without_systemic_failures": [
            d for d in prefix if not degraded or d < degraded[0]
        ],
        "first_missing_session": missing[0] if missing else None,
        "rows": len(output_rows),
        "research_days_imported": len(selected),
        "dates": {d: coverage[d][1] for d in sorted(coverage)},
        "panel_sha256": publish(output, PANEL, data),
    }
    publish(output, SOURCES, (json.dumps(result, indent=2) + "\n").encode())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        nargs="+",
        action="extend",
        default=[],
        type=Path,
        help="Add completed native/YYYY-MM-DD runs to the previously selected archives",
    )
    parser.add_argument("--baseline-dir", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = merge(args.run_dir, args.baseline_dir, args.output)
    prefix = result["continuous_prefix"]
    print(
        f"{result['rows']} published rows, {result['research_days_imported']} research days. "
        f"Continuous prefix: {len(prefix)} trading days, "
        f"ending {prefix[-1] if prefix else 'none'}. "
        f"First missing: {result['first_missing_session']}."
    )
