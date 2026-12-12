"""Reconcile the new authorization in integer nanodollars from all live request ledgers."""

import argparse
import json
import sqlite3
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = {
    "E1_manager_panel": "e1/local/meter.sqlite",
    "E3_signal_controls": "e3/local/meter.sqlite3",
    "E6_masking_probe": "e6/local/meter.sqlite",
    "E7_researcher": "e7/local/budget.sqlite3",
    "E8_E9_architecture": "e89/local/meter.sqlite",
    "E10_November_native": "e10/native/local/meter.sqlite",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--close", action="store_true")
    args = parser.parse_args()
    design = json.loads((HERE / "design.json").read_bytes())
    caps = design["stage_ceilings_usd"]
    limit = int(Decimal(str(design["authorization_usd"])) * 10**9)
    assert set(FILES) == set(caps) and sum(Decimal(str(n)) * 10**9 for n in caps.values()) <= limit
    charges = unknowns = pending_total = 0
    stages = {}
    for stage, relative in FILES.items():
        path = (HERE / relative).resolve()
        if not path.is_file() and stage == "E10_November_native":
            stages[stage] = dict(
                cap_usd=caps[stage],
                confirmed_usd=0,
                unresolved_or_pending_upper_usd=0,
                pending=0,
                attempts=0,
                statuses={},
                started=False,
            )
            continue
        if not path.is_file():
            raise ValueError("Missing live stage ledger: " + stage)
        with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
            rows = db.execute(
                """SELECT status, count(*), coalesce(sum(charged_nanos),0),
                   coalesce(sum(case when charged_nanos is null then reserved_nanos else 0 end),0)
                   FROM attempts GROUP BY status"""
            ).fetchall()
        charged = sum(r[2] for r in rows)
        held = sum(r[3] for r in rows)
        pending = sum(r[1] for r in rows if r[0] == "pending")
        assert charged + held <= Decimal(str(caps[stage])) * 10**9
        stages[stage] = dict(
            cap_usd=caps[stage],
            confirmed_usd=charged / 1e9,
            unresolved_or_pending_upper_usd=held / 1e9,
            pending=pending,
            attempts=sum(r[1] for r in rows),
            statuses={r[0]: r[1] for r in rows},
        )
        charges += charged
        unknowns += held
        pending_total += pending
    assert charges + unknowns <= limit
    if args.close and pending_total:
        raise ValueError("Pending requests prevent final reconciliation")
    past = json.loads((HERE.parent / "rosina_main_study/budget.json").read_bytes())
    out = dict(
        snapshot_utc=datetime.now(UTC).isoformat(),
        closed=args.close,
        authorization_usd=limit / 1e9,
        confirmed_usd=charges / 1e9,
        unresolved_or_pending_upper_usd=unknowns / 1e9,
        total_upper_usd=(charges + unknowns) / 1e9,
        unspent_even_at_upper_usd=(limit - charges - unknowns) / 1e9,
        pending=pending_total,
        stages=stages,
        earlier_separate_authorization=dict(
            limit=past["inclusive_budget_usd"],
            confirmed=past["confirmed_usd"],
            upper=past["total_counted_usd"],
        ),
    )
    (HERE / "budget.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        json.dumps(
            {k: v for k, v in out.items() if k not in ("stages", "earlier_separate_authorization")}
        )
    )


if __name__ == "__main__":
    main()
