"""Rebuild December 2025 inputs and run paid, price-capped reference arms on request."""

import argparse
import json
import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARCH = ROOT / "tmp/rosina-optimization"
SCRIPTS = ARCH / "scripts"
DATA = ARCH / "data/2023-11-01_2026-10-30"
INPUT = HERE / "inputs"
LOCAL = HERE / "local"
LEDGER = LOCAL / "study.sqlite3"
CAP = 10.0
PIN = "68868a0162d1232eb308f88293703710d97059a7"
OLD = "1efcd2f8ae29db8de0c0e341736fd3be6b3dff8d"
MONTH = "2025-12"


def runtime():
    if os.environ.get("DECEMBER_STUDY_PHASE") != "recovery":
        return LOCAL, LEDGER, CAP
    # The original ledger is closed. Keep every unresolved charge against the
    # common budget and retain its individual reservations without editing it.
    with sqlite3.connect(LEDGER.resolve().as_uri() + "?mode=ro", uri=True) as db:
        held = db.execute(
            "SELECT SUM(COALESCE(charged_nanos,reserved_nanos)) FROM attempts"
        ).fetchone()[0]
    if held != 3_590_303_490:
        raise RuntimeError("The original billing ledger changed; reconcile it before continuing")
    root = LOCAL / "recovery"
    root.mkdir(exist_ok=True)
    return root, root / "study.sqlite3", (10_000_000_000 - held) / 1e9


def setup():
    os.chdir(ARCH)
    sys.path[:0] = [str(SCRIPTS), str(ARCH / "src"), str(HERE)]
    LOCAL.mkdir(exist_ok=True)
    INPUT.mkdir(exist_ok=True)
    # Check that the reference harness' tagged sources have the same complete
    # native graph, prompts and research configuration as the current main pin.
    subprocess.run(
        [
            "git",
            "-C",
            str(ROOT),
            "diff",
            "--exit-code",
            OLD,
            PIN,
            "--",
            "src",
            "configs",
            "scripts/run_llm_portfolio_days.py",
            "scripts/run_llm_portfolio_rebalance.py",
        ],
        stdout=subprocess.DEVNULL,
        check=True,
    )


def make_client():
    from research_openrouter import OpenRouterResearch
    from rosina_exact_cash import _client

    _, ledger, cap = runtime()
    return _client(OpenRouterResearch(ROOT / ".env", ledger, cap))


def verify_connection():
    import httpx
    from dotenv import dotenv_values

    key = dotenv_values(ROOT / ".env")["OPENROUTER_API_KEY"]
    response = httpx.get(
        "https://openrouter.ai/api/v1/key", headers={"Authorization": "Bearer " + key}, timeout=20
    )
    print(
        "Account connectivity",
        response.status_code,
        response.headers.get("content-type"),
        flush=True,
    )
    response.raise_for_status()
    if not isinstance(response.json().get("data"), dict):
        raise ValueError("Provider did not return account metadata")


def location():
    return runtime()[0] / "u"


def prepare():
    import prepare_october_research_inputs as inputs

    inputs.prepare(INPUT, month=MONTH)
    m = json.loads((INPUT / "manifest.json").read_bytes())
    plan = {
        "main": PIN,
        "equivalent_research_source": OLD,
        "month": MONTH,
        "selected_before_new_inference": True,
        "absolute_new_ledger_cap_usd": CAP,
        "days": sorted(m["dates"]),
        "trigger_dates": [d for d, v in m["dates"].items() if v["original_research_triggered"]],
        "profiles": 50,
        "cash_at_fill": 0.2,
        "trade_fee_bp": 5,
        "primary_fill": "ohlc4",
    }
    (HERE / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(plan, flush=True)


def upstream(day, live):
    import run_october_original_research as ref

    triggers = json.loads((HERE / "plan.json").read_bytes())["trigger_dates"]
    if day not in triggers:
        raise ValueError("Day is outside the selected earnings dates")
    ref.SNAP = location()
    _, ref.LEDGER, ref.SHARED_LIMIT = runtime()
    # The imported release is byte-identical for src and configs (checked at startup).
    sys.argv = [__file__, "--day", day, "--short-quote-id"]
    if not live:
        sys.argv.append("--prepare-only")
    ref.main()


def assemble(source_for_day=None):
    plan = json.loads((HERE / "plan.json").read_bytes())
    dirs, audit = [], {}
    for day in plan["trigger_dates"]:
        base = source_for_day(day) if source_for_day else location() / "short-id"
        f = base / "audits" / (day + ".json")
        status = json.loads(f.read_bytes()) if f.exists() else {}
        audit[day] = {
            k: status.get(k)
            for k in (
                "ok_to_import",
                "counts",
                "full_candidate_count",
                "distinct_questions_finished",
                "native_result_stop_reasons",
                "day_charged_or_reserved_usd",
                "native_manifest_sha256",
                "stop_reason",
                "paid_attempts",
                "provider_errors",
            )
        }
        if status.get("ok_to_import") and status["counts"].get("ok", 0):
            dirs.append(base / "native" / day)
    folder, ledger_path, _ = runtime()
    suffix = "_recovery" if folder != LOCAL else ""
    (HERE / ("research_audit" + suffix + ".json")).write_text(json.dumps(audit, indent=2) + "\n")
    with sqlite3.connect(ledger_path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute("""SELECT status, COUNT(*), SUM(COALESCE(charged_nanos,0)),
                          SUM(CASE WHEN charged_nanos IS NULL THEN reserved_nanos ELSE 0 END)
                          FROM attempts GROUP BY status ORDER BY status""").fetchall()
    ledger = [
        {
            "status": status,
            "attempts": n,
            "charged_usd": charged / 1e9,
            "reserved_unknown_usd": reserved / 1e9,
        }
        for status, n, charged, reserved in rows
    ]
    (HERE / ("meter_summary" + suffix + ".json")).write_text(json.dumps(ledger, indent=2) + "\n")
    if len(dirs) != len(plan["trigger_dates"]):
        print("Native B incomplete; preserve B0 arm independently.", flush=True)
        return
    import merge_october_research_days as merger

    result = merger.merge(dirs, baseline_dir=INPUT, output=INPUT)
    if result["missing_research_sessions"] or result["systemically_degraded_sessions"]:
        raise ValueError("Incomplete native B")


def manager(arm, prefix=False, client="experiment:make_client"):
    import run_llm_portfolio_rebalance as rebalance

    panel = INPUT / ("b0.csv" if arm == "B0" else "rebuilt_forecasts.csv")
    folder, _, _ = runtime()
    report = folder / (arm + ".json")
    if prefix:
        if arm != "B":
            raise ValueError("Only the research arm needs a staged prefix")
        partial_dir = folder / "merge_check"
        partial = json.loads((partial_dir / "rebuilt_forecasts_manifest.json").read_bytes())
        if partial["systemically_degraded_sessions"] or not partial["continuous_prefix"]:
            raise ValueError("Missing verified research prefix")
        through = partial["continuous_prefix"][-1]
        panel = partial_dir / "rebuilt_forecasts.csv"
        report = folder / ("prefix-through-" + through + ".json")
    sys.argv = [
        __file__,
        "--study-month",
        MONTH,
        "--october-arm",
        arm,
        "--october-cash",
        "exact20",
        "--signal-panel",
        str(panel),
        "--portfolio-bars",
        str(ARCH / "research_runs/october_22/rosina_prices_retry.parquet"),
        "--portfolio-client",
        client,
        "--workers",
        "5",
        "--output",
        str(report),
        "--batch-dir",
        str(folder / "batches"),
    ]
    if prefix:
        sys.argv.extend(["--october-through", through])
    rebalance.main()


def recovery_batch():
    # December 4 is the separately metered connectivity smoke. All other
    # registered dates and the B0 arm can proceed independently of its outcomes.
    folder, meter, _ = runtime()
    if folder == LOCAL:
        raise ValueError("Use --recovery for a recovery batch")
    with sqlite3.connect(meter.resolve().as_uri() + "?mode=ro", uri=True) as db:
        successes = db.execute("SELECT COUNT(*) FROM attempts WHERE status='native_ok'").fetchone()[
            0
        ]
    if not successes:
        raise ValueError("Wait for the paid December 4 smoke to return a priced response")
    tasks = [
        (d, ["upstream", "--day", d])
        for d in json.loads((HERE / "plan.json").read_bytes())["trigger_dates"]
        if d != "2025-12-04"
    ]
    tasks.append(("B0", ["manager", "--arm", "B0"]))

    def run_task(task):
        label, args = task
        with (folder / (label + ".log")).open("ab") as log:
            r = subprocess.run(
                [sys.executable, "-X", "utf8", "-B", __file__, *args, "--recovery", "--live"],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        print(label, r.returncode, flush=True)
        return r.returncode

    with ThreadPoolExecutor(max_workers=len(tasks)) as workers:
        bad = any(list(workers.map(run_task, tasks)))
    if bad:
        raise RuntimeError("One or more recovery branches failed. Consult the per-date log.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=[
            "prepare",
            "upstream",
            "assemble",
            "manager",
            "verify-connection",
            "recovery-batch",
        ],
    )
    p.add_argument("--day")
    p.add_argument("--arm", choices=["B", "B0"])
    p.add_argument("--live", action="store_true")
    p.add_argument("--recovery", action="store_true")
    p.add_argument(
        "--prefix",
        action="store_true",
        help="Populate identity-checked B batch cache on the verified consecutive prefix",
    )
    a = p.parse_args()
    if a.recovery:
        os.environ["DECEMBER_STUDY_PHASE"] = "recovery"
    setup()
    if a.stage == "verify-connection":
        verify_connection()
    elif a.stage == "prepare":
        prepare()
    elif a.stage == "upstream":
        upstream(a.day, a.live)
    elif a.stage == "assemble":
        assemble()
    elif a.stage == "manager" and a.live and a.arm:
        manager(a.arm, a.prefix)
    elif a.stage == "recovery-batch" and a.live and a.recovery:
        recovery_batch()
    else:
        p.error("Paid portfolio calls require --arm B/B0 and --live")
