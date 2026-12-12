"""Run the approved chronological calendar with bounded concurrency and one shared ledger."""

import json
import sqlite3
import subprocess
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from runner import CAP, HERE, LEDGER, LOCAL


def held():
    with sqlite3.connect(LEDGER.resolve().as_uri() + "?mode=ro", uri=True, timeout=30) as db:
        return (
            (
                db.execute(
                    "SELECT IFNULL(SUM(COALESCE(charged_nanos,reserved_nanos)),0) FROM attempts"
                ).fetchone()[0]
            )
            / 1e9
        )


def execute(day):
    with (LOCAL / (day + ".log")).open("wb") as log:
        return subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(HERE / "runner.py"), "run", "--day", day],
            stdout=log,
            stderr=subprocess.STDOUT,
        ).returncode


def main():
    design = json.loads((HERE / "design.json").read_bytes())
    dates = list(design["frozen_trigger_dates"])
    smoke = json.loads((LOCAL / "audits" / (dates[0] + ".json")).read_bytes())
    if not smoke["clean"] or smoke["paid_attempts"] < 1:
        raise RuntimeError("No qualifying smoke receipt")
    expectation = smoke["day_receipted_or_reserved"]
    print(
        "Verified smoke charged USD",
        expectation,
        "16-day extrapolation",
        16 * expectation,
        flush=True,
    )
    dates = [d for d in dates if not (LOCAL / "audits" / (d + ".json")).exists()]
    running = {}
    stop = False
    with ThreadPoolExecutor(max_workers=4) as pool:
        while dates or running:
            active_limit = 1 if CAP - held() < max(0.35, expectation * 3) else 4
            while dates and not stop and len(running) < active_limit:
                if CAP - held() < max(0.025, expectation * 0.65):
                    stop = True
                    break
                d = dates.pop(0)
                running[pool.submit(execute, d)] = d
            if not running:
                break
            ready, _ = wait(running, return_when=FIRST_COMPLETED)
            for f in ready:
                d = running.pop(f)
                code = f.result()
                print(d, "exit", code, "total cost plus outstanding", held(), flush=True)
                if code:
                    stop = True
    print("Unlaunched dates", dates, "ending commitment", held(), flush=True)


if __name__ == "__main__":
    main()
