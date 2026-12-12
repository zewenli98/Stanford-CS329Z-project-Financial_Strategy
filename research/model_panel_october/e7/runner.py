"""Researcher-only backbone substitution on the unedited Rosina graph."""

import argparse
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from threading import Lock
from unittest.mock import patch

import httpx

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARCH = ROOT / "tmp/rosina-optimization"
LOCAL = HERE / "local"
LEDGER = LOCAL / "budget.sqlite3"
CALENDAR = ARCH / "research_runs/october_22/forecast_inputs"
MODEL = "openai/gpt-4o-mini"
REFERENCE = "openai/gpt-5.6-luna"
RATES = (0.15, 0.60, 0.15)
CAP = 2.00
DAY_CAP = 0.36
CONFIG = "configs/adaptive_range_100_compact_live.yaml"
PIN = "68868a0162d1232eb308f88293703710d97059a7"
OLD = "1efcd2f8ae29db8de0c0e341736fd3be6b3dff8d"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


def setup():
    # All local production artifacts live in E7. Re-use original archived macro text,
    # evidence, and code only after verifying the pinned reference with Git.
    os.chdir(ARCH)
    sys.path.insert(0, str(ARCH / "scripts"))
    import run_october_original_research as old

    old.SNAP = LOCAL / "srcpin"
    cfgpath = old.materialize()
    import research_native_revision as native

    from financial_strategy.llm.structured import WORKER_WIRE_VERSION

    assert WORKER_WIRE_VERSION == "single_action_grounded_v4"
    native.MODEL = MODEL
    native.MODEL_RATES[MODEL] = RATES
    base = native.load_adaptive_config(cfgpath)
    subprocess.run(
        ["git", "-C", str(ROOT), "diff", "--exit-code", OLD, PIN, "--", "src", "configs"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    restore = ARCH / "research_runs/native_guided/source/macro/events.jsonl"
    dataset = ARCH / "data/2023-11-01_2026-10-30"
    assert sha(restore) == sha(dataset / "macro/events.jsonl")
    for row in json.loads((restore.parent / "restoration.json").read_bytes())["restored"]:
        assert sha(restore.parent / row["path"]) == row["sha256"]
    return native, base, restore, cfgpath


def register():
    native, base, restore, cfgpath = setup()
    e1 = json.loads((HERE.parent / "e1/design.json").read_bytes())["models"]["4o-mini"]
    assert (
        e1["slug"] == MODEL
        and e1["provider_tag"] == "openai"
        and tuple(e1["rates_usd_per_million"]) == RATES
    )
    metadata = json.loads((CALENDAR / "manifest.json").read_bytes())
    dates = {
        d: len(v["earnings_adjustments"])
        for d, v in metadata["dates"].items()
        if v["original_research_triggered"]
    }
    assert len(dates) == 16 and sum(dates.values()) == 68
    spec = dict(
        model=MODEL,
        reference_model=REFERENCE,
        routing="only openai; parameter support required; no fallbacks",
        rates_per_million=RATES,
        provider_catalog=e1,
        scope="All upstream LLM roles use the alternate default model; no new portfolio inference.",
        reference_commit=PIN,
        identical_graph_commit=OLD,
        original_config_sha256=sha(cfgpath),
        reference_signal_sha256=sha(CALENDAR / "rebuilt_forecasts.csv"),
        macro_index_sha256=sha(restore),
        frozen_trigger_dates=dates,
        smoke_day=min(dates),
        hard_cap_usd=CAP,
        day_cap_usd=DAY_CAP,
        preflight="Earliest qualifying session; admit the remaining dates only after a clean completed 100-stock smoke with priced official-route receipts.",
        execution="Exact same dynamic worker prompt and bounded quote spans; same short-quote-ID encoding/decoding as reference. Actual model and rates recorded in config. Original $80 algorithm ceiling kept; per-request absolute transport caps are separate.",
        legitimate_outcomes="Native evidence unavailable, worker/payload limits, verifier rejection and forecast fallback are logged. Provider/transport/receipt/quote decoding failures exclude the day from clean comparisons and may be replayed from confirmed cached outputs with retained uncertain charges.",
        metrics="Paired earnings/non-earnings/all-stock MAE; distinct revisions and improved/worsened vs B0, two-sided sign test; day-clustered MAE delta vs B0 and Luna, 10,000 bootstrap draws, seed 329. Accepted/rejected cards, support, stops and cost. Never impute missing research days.",
        schedule="Chronological dates from the reference. Full 100 assigned on every admitted date. Sequential first receipt checks; concurrent date processes only after smoke.",
        notes="Historical data and simulated dates were previously examined. One alternate upstream sample; no separate worker-vs-verifier causal attribution.",
    )
    dest = HERE / "design.json"
    if dest.exists() and json.loads(dest.read_bytes()) != json.loads(json.dumps(spec)):
        raise RuntimeError("Registered E7 design changed")
    write(dest, spec)
    print(
        "Verified original graph, pinned route, trigger days",
        len(dates),
        "filings",
        sum(dates.values()),
    )


def run(day):
    design = json.loads((HERE / "design.json").read_bytes())
    assert day in design["frozen_trigger_dates"] and design["hard_cap_usd"] == CAP
    native, base, restore, _ = setup()
    report = LOCAL / "audits" / (day + ".json")
    if report.exists() and json.loads(report.read_bytes())["clean"]:
        return
    smoke = LOCAL / "audits" / (design["smoke_day"] + ".json")
    if day != design["smoke_day"] and not (
        smoke.exists() and json.loads(smoke.read_bytes())["clean"]
    ):
        raise ValueError("A clean smoke is required")
    from probe_october_source_schema import decoded_worker, equivalent

    agents = base.agents.model_copy(
        update={
            "model": MODEL,
            "cache_path": LOCAL / "cache" / day,
            "recordings_path": LOCAL / "rec" / day,
        }
    )
    assert all(agents.model_for(role) == MODEL for role in agents.roles)
    prices = dict(base.adaptive.prices)
    prices[MODEL] = prices[REFERENCE].model_copy(
        update={"input_per_million": RATES[0], "output_per_million": RATES[1]}
    )
    config = base.model_copy(
        update={
            "agents": agents,
            "adaptive": base.adaptive.model_copy(update={"prices": prices}),
            "data": base.data.model_copy(update={"macro_events": restore}),
            "output": {"runs_path": LOCAL / "native"},
        }
    )
    cutoff = native.TradingCalendar().session_open(date.fromisoformat(day)) - timedelta(minutes=30)
    shared = native.OpenRouterResearch(ROOT / ".env", LEDGER, CAP)
    with sqlite3.connect(LEDGER, timeout=30) as db:
        db.execute(f"""CREATE TRIGGER IF NOT EXISTS e7_total BEFORE INSERT ON attempts
            WHEN (SELECT IFNULL(SUM(COALESCE(charged_nanos,reserved_nanos)),0) FROM attempts)+NEW.reserved_nanos>{int(CAP * 1e9)}
            BEGIN SELECT RAISE(ABORT,'E7 dollar limit'); END""")
    meter = native.NativeTransport(shared, DAY_CAP, production_wire=True)
    lock = Lock()
    history = []
    blocked = []
    first = Lock()
    gate_open = False

    def observe(request):
        nonlocal gate_open
        with lock:
            if blocked:
                return httpx.Response(
                    400, request=request, json={"error": {"message": "e7_transport_halted"}}
                )
        payload = json.loads(request.content)
        fmt = payload["response_format"]["json_schema"]
        body = json.loads(payload["messages"][1]["content"])
        assert payload["model"] == MODEL and body["_workflow"] == "adaptive_range_v1"
        definition = fmt["schema"].get("$defs", {}).get("SourceSpan", {})
        dynamic = bool(definition.get("anyOf"))
        if dynamic:
            fmt["schema"]["$defs"]["SourceSpan"] = equivalent(definition, "short-quote-id")
        forwarded = httpx.Request("POST", request.url, content=native._wire(payload))

        def dispatch():
            response = meter.request(forwarded)
            envelope = response.json()
            reason = (envelope.get("error") or {}).get("message") if response.is_error else None
            if not reason:
                if envelope.get("provider") != "OpenAI" or not str(
                    envelope.get("model", "")
                ).startswith(MODEL):
                    reason = "unverified official route or model"
                if (envelope.get("usage") or {}).get("cost") is None or not envelope.get("id"):
                    reason = "missing priced receipt"
            with lock:
                history.append(
                    dict(
                        schema=fmt["name"],
                        dynamic=dynamic,
                        provider=envelope.get("provider"),
                        model=envelope.get("model"),
                        id=envelope.get("id"),
                        error=reason,
                    )
                )
                if reason:
                    blocked.append(reason)
            if reason:
                return httpx.Response(400, request=request, json={"error": {"message": reason}})
            if dynamic:
                try:
                    envelope = decoded_worker(
                        envelope, definition, "short-quote-id", validate_action=False
                    )
                except (ValueError, TypeError, KeyError) as exc:
                    with lock:
                        blocked.append("invalid quote-ID encoding")
                    raise exc
            return httpx.Response(200, request=request, json=envelope)

        if not gate_open:
            with first:
                if blocked:
                    return httpx.Response(
                        400, request=request, json={"error": {"message": "e7_transport_halted"}}
                    )
                answer = dispatch()
                gate_open = answer.is_success
                return answer
        return dispatch()

    native_dir = LOCAL / "native" / day
    with httpx.Client(transport=httpx.MockTransport(observe)) as channel:
        with patch.multiple(
            native.service,
            OpaqueToolView=native.MemoizedOpaqueToolView,
            LocalEvidenceProvider=native.windowed_provider(
                cutoff, config.task.news_lookback_days, sec_company_releases=True
            ),
        ):
            native.service.run_adaptive(
                config,
                run_id=day,
                task_overrides={
                    "target_session": date.fromisoformat(day),
                    "decision_cutoff": cutoff,
                },
                _replay_base=native.MeteredNativeClient(agents, channel),
            )
    q = [json.loads(x) for x in (native_dir / "research_results.jsonl").read_bytes().splitlines()]
    accepted = json.loads((native_dir / "research_cards.json").read_bytes())
    rejected = json.loads((native_dir / "rejected_cards.json").read_bytes())
    predictions = json.loads((native_dir / "range_predictions.json").read_bytes())
    clean = (
        not blocked
        and bool(history)
        and len(q) == len({r["question_id"] for r in q}) == len(predictions) == 100
        and json.loads((native_dir / "manifest.json").read_bytes())["status"] == "completed"
        and not meter.cap_violation
    )
    write(
        report,
        dict(
            date=day,
            clean=clean,
            blocked=blocked,
            questions=len(q),
            accept=len(accepted),
            reject=len(rejected),
            total_calls=len(history),
            paid_attempts=meter.paid_attempts,
            day_receipted_or_reserved=meter.held / 1e9,
            schema_counts=Counter(r["schema"] for r in history),
            stops=Counter(r["stop_reason"] for r in q),
            provider_errors=meter.provider_errors,
            global_ledger=shared.summary(),
            native_manifest_sha256=sha(native_dir / "manifest.json"),
        ),
    )
    write(LOCAL / "wires" / (day + ".json"), history)
    print(
        day,
        "accepted",
        len(accepted),
        "verified",
        clean,
        "wire calls",
        len(history),
        "ledger",
        shared.summary(),
        flush=True,
    )
    if not clean:
        raise RuntimeError("Day excluded; inspect its receipt audit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["register", "run"])
    parser.add_argument("--day")
    args = parser.parse_args()
    register() if args.stage == "register" else run(args.day)
