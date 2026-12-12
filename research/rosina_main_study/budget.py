"""Consolidate the experiment ledgers offline. Unpriced attempts retain their full reservations."""

import argparse
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ENTRIES = {
    "same_state_ablation": (3.94524277, [ROOT / "runs/rosina-main-study-crossover/meter.sqlite3"]),
    "unconstrained_native": (6, [HERE / "native/local_runs/meter.sqlite"]),
    "december_2025": (
        5.43912044,
        [
            HERE / "december_2025/local/study.sqlite3",
            HERE / "december_2025/local/recovery/study.sqlite3",
        ],
    ),
    "june_2025": (6, [HERE / "june_2025/local/study.sqlite3"]),
    "october_2025": (6.5, [HERE / "october_2025/local/study.sqlite3"]),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finalize", action="store_true")
    final = parser.parse_args().finalize
    total = [0, 0]
    result = {}
    for name, (limit, paths) in ENTRIES.items():
        confirmed = unresolved = pending = attempts = successful = 0
        for path in paths:
            if not path.is_file() and not final:
                continue
            uri = path.resolve().as_uri() + "?mode=ro"
            with sqlite3.connect(uri, uri=True) as c:
                successful += c.execute("SELECT COUNT(*) FROM responses").fetchone()[0]
                rows = c.execute("SELECT status, charged_nanos, reserved_nanos FROM attempts")
                for status, charge, reserve in rows:
                    attempts += 1
                    if charge is None:
                        unresolved += reserve
                    else:
                        confirmed += charge
                    pending += status == "pending"
        assert confirmed + unresolved <= round(limit * 1_000_000_000)
        if final and pending:
            raise ValueError(f"{name} still has pending reservations")
        total[0] += confirmed
        total[1] += unresolved
        result[name] = dict(
            allotment=limit,
            attempts=attempts,
            cached_responses=successful,
            confirmed_usd=confirmed / 1e9,
            unconfirmed_upper_bound_usd=unresolved / 1e9,
            pending=pending,
        )
    assert sum(v[0] for v in ENTRIES.values()) <= 30
    record = dict(
        time_utc=datetime.now(UTC).isoformat(),
        inclusive_budget_usd=30,
        confirmed_usd=total[0] / 1e9,
        unconfirmed_upper_bound_usd=total[1] / 1e9,
        total_counted_usd=sum(total) / 1e9,
        below_limit_by_usd=(30_000_000_000 - sum(total)) / 1e9,
        studies=result,
    )
    print(json.dumps(record, indent=2))
    if final:
        (HERE / "budget.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
