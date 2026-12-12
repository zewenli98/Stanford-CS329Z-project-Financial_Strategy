"""Meter a fresh full-universe research run from the pinned Rosina source tree."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sqlite3
import subprocess
import sys
import tarfile
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from threading import Lock
from time import monotonic, sleep
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "1efcd2f8ae29db8de0c0e341736fd3be6b3dff8d"
SNAP = Path("research_runs/o26r")
CONFIG = "configs/adaptive_range_100_compact_live.yaml"
LEDGER = ROOT / "research_runs/api_budget.sqlite3"
DAILY_LIMIT = 0.80
SHARED_LIMIT = 10.0


def portfolio_reserve_nanos(database):
    # After both arms' first 18 sessions the remaining four uncapped original-
    # policy days take priority. The sidecar can be updated only by the study owner.
    rule = ROOT / "research_runs/o26r/portfolio_protection.json"
    reserve, rowid = 1_150_000_000, 3018
    if rule.exists():
        params = json.loads(rule.read_bytes())
        reserve, rowid = params["protected_nanos"], params["after_ledger_rowid"]
        if type(reserve) is not int or not 0 <= reserve <= 1_150_000_000 or type(rowid) is not int or rowid < 3018:
            raise ValueError("Unexpected October portfolio budget rule")
    used = database.execute("select coalesce(sum(coalesce(charged_nanos,reserved_nanos)),0) from attempts where rowid>? and status like 'portfolio%'", (rowid,)).fetchone()[0]
    return max(0, reserve - used)


def materialize():
    """Import the unedited release, independently of the mutable working copy."""
    archive = subprocess.check_output(["git", "archive", "--format=tar", COMMIT, "src", CONFIG])
    source = (SNAP / "original").resolve()
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            output = (source / member.name).resolve()
            if not output.is_relative_to(source):
                raise ValueError("Invalid source archive")
            data = tar.extractfile(member).read()
            if output.exists():
                if output.read_bytes() != data:
                    raise ValueError(f"Pinned source differs at {member.name}")
            else:
                output.parent.mkdir(exist_ok=True, parents=True)
                output.write_bytes(data)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source / "src"))
    # Import the package itself first. Research harness imports below are thereby
    # resolved against this package even if the harness appends the editable tree.
    import financial_strategy
    if not Path(financial_strategy.__file__).resolve().is_relative_to(source):
        raise RuntimeError("Refusing to mix research implementations")
    return source / CONFIG


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day", required=True, type=date.fromisoformat)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--equivalent-quote-enum", action="store_true",
                        help="Encode only the quote enum on provider wire and restore exact read tuples")
    parser.add_argument("--short-quote-id", action="store_true",
                        help="Encode unique read quotes as short IDs and validate returned tuples")
    parser.add_argument("--replay-paid-only", action="store_true", help="Rebuild the original day from the read-only paid-wire ledger")
    parser.add_argument("--reserve-portfolio-usd", type=float)
    parser.add_argument("--multimonth", action="store_true",
                        help="Use the additional experiment ledger and monthly audit directory.")
    args = parser.parse_args()
    os.chdir(ROOT)
    config_path = materialize()

    import httpx
    from research_native_revision import (
        MemoizedOpaqueToolView, MeteredNativeClient, NativeTransport, OpenRouterResearch,
        NANOS_PER_DOLLAR, TradingCalendar, _wire, load_adaptive_config, service, windowed_provider,
    )
    from financial_strategy.llm.structured import WORKER_WIRE_VERSION
    if WORKER_WIRE_VERSION != "single_action_grounded_v4":
        raise RuntimeError("Expected the original dynamic quote schema")
    run_id = args.day.isoformat()
    if args.short_quote_id and args.equivalent_quote_enum:
        parser.error("Choose one quote encoding")
    variant = "short-quote-id" if args.short_quote_id else "json-literal-enum" if args.equivalent_quote_enum else "original"
    transformed = variant != "original"
    base = SNAP / "short-id" if args.short_quote_id else SNAP / "equivalent" if args.equivalent_quote_enum else SNAP
    if args.multimonth:
        if run_id[:7] not in ("2026-08", "2026-09") or not args.short_quote_id or args.reserve_portfolio_usd is not None:
            parser.error("The cross-month study requires the registered dates and short quote IDs")
        # The pinned writer stages nested filenames under a UUID on Windows.
        base = Path("research_runs/as26")
    if args.replay_paid_only and not args.multimonth:
        if not args.short_quote_id:
            parser.error("The paid-wire replay requires --short-quote-id")
        base = SNAP / "short-id-replay"
    day_cap = 0.70 if transformed else DAILY_LIMIT
    coordinated_budget = args.reserve_portfolio_usd is not None
    initial_reserve = args.reserve_portfolio_usd or 0.0
    if not 0 <= initial_reserve < SHARED_LIMIT:
        parser.error("Portfolio reserve must be between zero and the shared limit")
    effective_limit = SHARED_LIMIT - initial_reserve
    output = base / "audits"
    output.mkdir(exist_ok=True, parents=True)
    config = load_adaptive_config(config_path)
    cutoff = TradingCalendar().session_open(args.day) - timedelta(minutes=30)
    dataset = ROOT / "data/2023-11-01_2026-10-30"
    events = json.loads((dataset / "company/earnings_events.json").read_text(encoding="utf-8"))
    from datetime import datetime
    if not any(e["impact_session"] == run_id and datetime.fromisoformat(e["accepted_at"]) <= cutoff for e in events):
        raise ValueError("Target is not an official visible-earnings day")
    restored = ROOT / "research_runs/native_guided/source/macro/events.jsonl"
    if restored.read_bytes() != (dataset / "macro/events.jsonl").read_bytes():
        raise ValueError("Restored macro index differs from original data")
    for record in json.loads((restored.parent / "restoration.json").read_text())["restored"]:
        if hashlib.sha256((restored.parent / record["path"]).read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError("Restored macro document checksum differs")
    agents = config.agents.model_copy(update={"cache_path": base / "cache" / run_id, "recordings_path": base / "recs" / run_id})
    config = config.model_copy(update={"agents": agents, "data": config.data.model_copy(update={"macro_events": restored}),
                                       "output": {"runs_path": base / "native"}})
    assert config.adaptive.daily_budget_usd == 80 and config.adaptive.research_candidate_limit is None
    plan = {"day": run_id, "commit": COMMIT, "cutoff": cutoff.isoformat(), "original_config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
            "universe": 100, "algorithm_daily_budget_usd": config.adaptive.daily_budget_usd,
            "worker_wire": WORKER_WIRE_VERSION, "transport_variant": variant, "shared_absolute_cap_usd": SHARED_LIMIT, "day_transport_cap_usd": day_cap,
            "protected_portfolio_reserve_usd": initial_reserve,
            "dynamic_portfolio_budget": coordinated_budget,
            "paid_wire_replay_only": args.replay_paid_only,
            "stop": ("Hard shared and day spending limits." if transformed else
                     "After three distinct explicit dynamic-schema HTTP 400s, three distinct unclassified failures, or a denied budget request, stop forwarding.")}
    if args.multimonth:
        plan.update(shared_absolute_cap_usd=60.75827377, untouchable_forward_reserve_usd=15,
                    shared_research_stage_cap_usd=8)
    if args.prepare_only:
        print(json.dumps(plan), flush=True)
        return
    if (output / f"{run_id}.json").exists() or (output / f"{run_id}.jsonl").exists():
        raise RuntimeError("A previous trial is already archived for this date")
    (output / f"{run_id}.plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    dotenv = ROOT / ".env"
    if not dotenv.is_file():
        dotenv = ROOT.parents[1] / ".env"
    if args.replay_paid_only:
        class ReadOnlyLedger:
            def _reserve(self, digest, model, reserved_nanos):
                with sqlite3.connect(LEDGER.resolve().as_uri() + "?mode=ro", uri=True) as db:
                    row = db.execute("select a.status,r.data from attempts a left join responses r using(digest) where a.digest=?", (digest,)).fetchone()
                if not row:
                    return {"status": "offline_wire_missing"}
                return {"status": "cached", "data": json.loads(row[1])} if row[1] else {"status": "previous_" + row[0]}

            def summary(self):
                return {"paid_requests": 0, "mode": "read-only-sqlite"}
        shared = ReadOnlyLedger()
    elif args.multimonth:
        from net50_event_orders import StageLedger
        shared = StageLedger("propose")
    elif coordinated_budget:
        class OctoberLedger(OpenRouterResearch):
            def _request_budget(self, database):
                return self._budget - portfolio_reserve_nanos(database)

            def _reserve(self, digest, model, reserved_nanos):
                # No wire has been sent on a denied reservation. Allow in-flight
                # calls to settle before deciding that the shared capacity is gone.
                deadline = monotonic() + 100
                while True:
                    result = super()._reserve(digest, model, reserved_nanos)
                    if not result or result["status"] != "budget_exhausted" or monotonic() >= deadline:
                        return result
                    sleep(4)
        shared = OctoberLedger(dotenv, LEDGER, SHARED_LIMIT)
        # Let funded earlier sessions finish first near the shared limit.
        while True:
            older = [p for p in output.glob("*.plan.json") if p.name[:10] < run_id and not (output / (p.name[:10] + ".json")).is_file()]
            with sqlite3.connect(LEDGER.resolve().as_uri() + "?mode=ro", uri=True) as db:
                held = db.execute("select sum(coalesce(charged_nanos,reserved_nanos)) from attempts").fetchone()[0] or 0
                free = SHARED_LIMIT - (held + portfolio_reserve_nanos(db)) / 1e9
            if not older or free > 0.60 or (free > 0.40 and len(older) == 1):
                break
            sleep(5)
    else:
        shared = OpenRouterResearch(dotenv, LEDGER, effective_limit)
    meter = NativeTransport(shared, day_cap, production_wire=True)
    if transformed:
        from probe_october_source_schema import decoded_worker, equivalent

        def allow_fully_validated_unpriced(submitted, raw):
            if submitted["response_format"]["json_schema"]["name"] != "WorkerAction":
                raise ValueError("Only fully validated worker replies are eligible")
            original_spans = [o["result"]["span"] for o in json.loads(submitted["messages"][1]["content"]).get("observations", [])
                              if isinstance(o.get("result"), dict) and "span" in o["result"]]
            definition = {"anyOf": [{"properties": {k: {"enum": [v]} for k, v in span.items()}} for span in original_spans]}
            return decoded_worker(raw, definition, variant)
        meter.validate_unpriced_body = allow_fully_validated_unpriced
    sql_uri = LEDGER.resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(sql_uri, uri=True) as db:
        known = dict(db.execute("SELECT digest,status FROM attempts"))
    lock = Lock()
    status = Counter()
    dynamic_failures, unknown_failures = set(), set()
    stop = []
    start = monotonic()

    def observe(request):
        with lock:
            if stop:
                status["skipped_after_stop"] += 1
                return httpx.Response(400, request=request, json={"error": {"message": "pilot_stop"}})
        payload = json.loads(request.content)
        body = json.loads(payload["messages"][1]["content"])
        fmt = payload["response_format"]["json_schema"]
        schema_dynamic = bool(fmt["schema"].get("$defs", {}).get("SourceSpan", {}).get("anyOf"))
        if body.get("final_action_required") and any((s.get("result") or {}).get("span") for s in body.get("observations", [])) and not schema_dynamic:
            raise ValueError("Expected the original read-bound schema for this observed final action")
        definition = fmt["schema"].get("$defs", {}).get("SourceSpan", {})
        if transformed and schema_dynamic:
            fmt["schema"]["$defs"]["SourceSpan"] = equivalent(definition, variant)
            wire_request = httpx.Request("POST", request.url, content=_wire(payload))
        else:
            wire_request = request
        response = meter.request(wire_request)
        payload["provider"] = {"only": ["openai"], "require_parameters": True, "allow_fallbacks": False,
                               "max_price": {"prompt": 0.20, "completion": 1.20, "request": 0}}
        key = hashlib.sha256(b"native-sdk-wire-v1\0" + _wire(payload)).hexdigest()
        with sqlite3.connect(sql_uri, uri=True) as db:
            state = db.execute("SELECT status,reserved_nanos,charged_nanos FROM attempts WHERE digest=?", (key,)).fetchone()
        error = (response.json().get("error") or {}).get("message") if response.is_error else None
        row = {"elapsed_seconds": round(monotonic()-start,2), "key": key, "schema": fmt["name"], "terminal": bool(body.get("final_action_required")),
               "dynamic_source_span": schema_dynamic, "prior_ledger_status": known.get(key),
               "http_status": response.status_code, "local_error": error, "ledger": state}
        with lock:
            with (output / f"{run_id}.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            status["forwarded_to_meter"] += 1
            status["ok" if response.is_success else "error"] += 1
            if response.is_error:
                if error == "offline_wire_missing":
                    status["missing_paid_replay_wire"] += 1
                if schema_dynamic and state and "http_400" in state[0]:
                    dynamic_failures.add(key)
                    status["dynamic_schema_400"] = len(dynamic_failures)
                elif "billing_unknown" in str(error):
                    unknown_failures.add(key)
                    status["unknown_failure"] = len(unknown_failures)
                if "budget_" in str(error) or (not transformed and (status["dynamic_schema_400"] >= 3 or status["unknown_failure"] >= 3)):
                    if not stop:
                        stop.append("budget" if "budget_" in str(error) else "schema_400" if status["dynamic_schema_400"] >= 3 else "unknown_billing_or_network")
        if response.is_success and transformed and schema_dynamic:
            try:
                quote_stats = Counter()
                # Once the wire tuples have been checked, the pinned LiveClient must
                # own domain-model failures and its original repair sequence.
                decoded = decoded_worker(response.json(), definition, variant, stats=quote_stats,
                                         validate_action=not args.short_quote_id)
            except (ValueError, KeyError, TypeError):
                with lock:
                    status["native_invalid_model_reply" if args.short_quote_id else "invalid_encoded_response"] += 1
                raise
            with lock:
                status.update(quote_stats)
            return httpx.Response(200, request=request, json=decoded)
        return response

    try:
        with httpx.Client(transport=httpx.MockTransport(observe)) as channel:
            client = MeteredNativeClient(agents, channel)
            with patch.multiple(service, OpaqueToolView=MemoizedOpaqueToolView,
                                LocalEvidenceProvider=windowed_provider(cutoff, config.task.news_lookback_days, sec_company_releases=True)):
                run_dir, _ = service.run_adaptive(config, run_id=run_id, task_overrides={"target_session": args.day, "decision_cutoff": cutoff},
                                                  _replay_base=client)
                print(run_dir, flush=True)
    finally:
        day_dir = base / "native" / run_id
        native_manifest = day_dir / "manifest.json"
        reasons = Counter(json.loads(line).get("stop_reason") for line in (day_dir / "research_results.jsonl").read_text(encoding="utf-8").splitlines()) if (day_dir / "research_results.jsonl").exists() else Counter()
        questions = [json.loads(line)["question_id"] for line in (day_dir / "research_results.jsonl").read_text(encoding="utf-8").splitlines()] if (day_dir / "research_results.jsonl").exists() else []
        pool = json.loads((day_dir / "research_screening.json").read_text()) if (day_dir / "research_screening.json").exists() else {}
        # A worker's native abstention or terminal error is itself a recorded outcome.
        # A locally suppressed assignment, unattempted company, or altered interpretation
        # is different: that day's research treatment is incomplete.
        fully_exercised = len(set(questions)) == pool.get("candidate_count") == 100
        summary = dict(plan, counts=dict(status), stop_reason=stop or None, paid_attempts=meter.paid_attempts,
                       provider_errors=meter.provider_errors, day_charged_or_reserved_usd=meter.held / NANOS_PER_DOLLAR,
                       elapsed_seconds=round(monotonic()-start,2), shared=shared.summary(),
                       native_input_limit_count=reasons["INPUT_LIMIT_EXCEEDED"], native_result_stop_reasons=dict(reasons),
                       distinct_questions_finished=len(set(questions)), full_candidate_count=pool.get("candidate_count"),
                       native_manifest_sha256=hashlib.sha256(native_manifest.read_bytes()).hexdigest() if native_manifest.exists() else None,
                       ok_to_import=bool(native_manifest.exists() and json.loads(native_manifest.read_text())["status"]=="completed" and not stop and
                                         not meter.cap_violation and fully_exercised and not status["skipped_after_stop"]
                                         and not status["invalid_encoded_response"] and not status["native_invalid_model_reply"] and not status["missing_paid_replay_wire"]))
        (output / f"{run_id}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
