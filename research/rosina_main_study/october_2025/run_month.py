"""Run the registered October 2025 comparison using the December study's common code."""

import argparse
import csv
import importlib
import json
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parents[1]
LOCAL = HERE / "local"
LEDGER = LOCAL / "study.sqlite3"
CAP = 6.50
sys.path.insert(0, str(STUDY / "december_2025"))
base = importlib.import_module("experiment")


def fixed_ledger():
    totals = {
        "crossover": (
            [ROOT / "runs/rosina-main-study-crossover/meter.sqlite3"],
            3_476_260_020,
            468_982_750,
        ),
        "december": (
            [
                STUDY / "december_2025/local/study.sqlite3",
                STUDY / "december_2025/local/recovery/study.sqlite3",
            ],
            1_831_923_940,
            3_607_196_500,
        ),
    }
    for name, (paths, expected_charged, expected_unknown) in totals.items():
        charged = unknown = pending = 0
        for path in paths:
            with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
                row = db.execute("""SELECT SUM(COALESCE(charged_nanos,0)),
                    SUM(CASE WHEN charged_nanos IS NULL THEN reserved_nanos ELSE 0 END),
                    SUM(status='pending') FROM attempts""").fetchone()
            charged += row[0]
            unknown += row[1]
            pending += row[2]
        if (charged, unknown, pending) != (expected_charged, expected_unknown, 0):
            raise ValueError(
                f"Closed {name} ledger changed; review the global allowance before paid calls"
            )
    return LOCAL, LEDGER, CAP


def setup():
    base.HERE, base.INPUT, base.LOCAL, base.LEDGER = HERE, HERE / "inputs", LOCAL, LEDGER
    base.MONTH, base.CAP, base.runtime = "2025-10", CAP, fixed_ledger
    base.setup()
    fixed_ledger()


def make_client():
    setup()
    return base.make_client()


def source_for_day(day):
    replay = LOCAL / "u/short-id-replay"
    audit = replay / "audits" / (day + ".json")
    if audit.exists() and json.loads(audit.read_bytes())["ok_to_import"]:
        return replay
    return LOCAL / "u/short-id"


def dirs_ready():
    dates = json.loads((HERE / "plan.json").read_bytes())["trigger_dates"]
    ready = []
    for d in dates:
        parent = source_for_day(d)
        audit = parent / "audits" / (d + ".json")
        if audit.is_file() and json.loads(audit.read_bytes())["ok_to_import"]:
            ready.append(parent / "native" / d)
    return ready


def prefix():
    import merge_october_research_days as merge

    dest = LOCAL / "merge_check"
    result = merge.merge(dirs_ready(), baseline_dir=HERE / "inputs", output=dest)
    if result["systemically_degraded_sessions"] or not result["continuous_prefix"]:
        raise ValueError("No clean, contiguous prefix")
    print("Verified prefix through", result["continuous_prefix"][-1], flush=True)
    return result["continuous_prefix"]


def follow_manager():
    """Advance the managed portfolio only over a clean continuous signal history."""
    plan = json.loads((HERE / "plan.json").read_bytes())
    trigger = set(plan["trigger_dates"])
    last = ""
    while True:
        ready = {path.name for path in dirs_ready()}
        for day in trigger - ready:
            if (LOCAL / "u/short-id/audits" / (day + ".json")).exists():
                raise RuntimeError(
                    f"Research audit rejected {day}; stop before any new manager calls"
                )
        consecutive = []
        for day in plan["days"]:
            if day in trigger - ready:
                break
            consecutive.append(day)
        if consecutive and consecutive[-1] != last:
            checked = prefix()
            if checked != consecutive:
                # A research day may have finished while merging. Recheck before submission.
                continue
            last = consecutive[-1]
            if last == plan["days"][-1]:
                base.assemble(source_for_day)
                base.manager("B", client="run_month:make_client")
                base.assemble(source_for_day)
                return
            base.manager("B", prefix=True, client="run_month:make_client")
        time.sleep(20)


def batch():
    dates = json.loads((HERE / "plan.json").read_bytes())["trigger_dates"]
    with sqlite3.connect(LEDGER.resolve().as_uri() + "?mode=ro", uri=True) as db:
        if not db.execute("select 1 from attempts where status='native_ok' limit 1").fetchone():
            raise ValueError("Paid smoke has no priced reply")
    tasks = [d for d in dates[1:] if not (LOCAL / "u/short-id/audits" / (d + ".json")).exists()]

    def run(d):
        with (LOCAL / (d + ".log")).open("ab") as log:
            return subprocess.run(
                [sys.executable, "-X", "utf8", "-B", __file__, "upstream", "--day", d, "--live"],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            ).returncode

    with ThreadPoolExecutor(max_workers=5) as workers:
        exits = list(workers.map(run, tasks))
    if any(exits):
        raise RuntimeError(f"Native subprocess exits: {dict(zip(tasks, exits, strict=True))}")


def earnings_day_results():
    dates = json.loads((HERE / "plan.json").read_bytes())["trigger_dates"]
    with (HERE / "paired_daily.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = []
    for label, triggered in (("filing_visible", True), ("no_filing", False)):
        group = [row for row in rows if (row["session"] in dates) == triggered]
        item = {"filing_status": label, "sessions": len(group), "account_days": 50 * len(group)}
        for field in ("risk", "return", "joint"):
            for source, column in (("manager", field), ("rule", "paired_rule_" + field)):
                item[f"{source}_{field}_rate"] = mean(float(x[column]) for x in group)
        for source, column in (("manager", "net_return"), ("rule", "rule_return")):
            item[f"{source}_mean_daily_net_return"] = mean(float(x[column]) for x in group)
        result.append(item)
    with (HERE / "earnings_sessions.csv").open("w", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=result[0])
        out.writeheader()
        out.writerows(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=[
            "prepare",
            "upstream",
            "batch",
            "prefix",
            "manager",
            "follow-manager",
            "assemble",
            "score",
        ],
    )
    p.add_argument("--day")
    p.add_argument("--live", action="store_true")
    p.add_argument("--prefix", action="store_true")
    a = p.parse_args()
    if a.stage == "score":
        import score

        score.HERE, score.RUN_FOLDER = HERE, Path("local")
        score.main()
        earnings_day_results()
        sys.exit(0)
    setup()
    if a.stage == "prepare":
        base.prepare()
    elif a.stage == "upstream":
        base.upstream(a.day, a.live)
    elif a.stage == "batch" and a.live:
        batch()
    elif a.stage == "prefix":
        prefix()
    elif a.stage == "assemble":
        base.assemble(source_for_day)
    elif a.stage == "manager" and a.live:
        base.manager("B", a.prefix, client="run_month:make_client")
    elif a.stage == "follow-manager" and a.live:
        follow_manager()
    else:
        p.error("Paid batch or portfolio execution requires --live")
