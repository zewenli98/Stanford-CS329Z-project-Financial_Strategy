"""Install a stricter live booking limit before any further external requests can be reserved."""

import argparse
import json
import sqlite3
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEDGER = HERE / "local/meter.sqlite3"
OCCUPIED = "SELECT COALESCE(SUM(COALESCE(charged_nanos,reserved_nanos)),0) FROM attempts"


def lower_cap(dollars):
    cap = int(Decimal(dollars) * 1_000_000_000)
    design = json.loads((HERE / "design.json").read_bytes())
    with sqlite3.connect(LEDGER.resolve().as_uri() + "?mode=rw", uri=True, timeout=60) as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS e3_limit(id INTEGER PRIMARY KEY CHECK(id=1), cap INTEGER)"
        )
        previous = db.execute("SELECT cap FROM e3_limit WHERE id=1").fetchone()
        old = previous[0] if previous else int(design["budget_usd"] * 1_000_000_000)
        held = db.execute(OCCUPIED).fetchone()[0]
        if not (held <= cap <= old):
            raise ValueError(
                "The new cap must cover existing bookings and cannot exceed the last cap"
            )
        db.execute("INSERT OR REPLACE INTO e3_limit VALUES (1,?)", (cap,))
        db.execute(f"""CREATE TRIGGER IF NOT EXISTS e3_check_reservation BEFORE INSERT ON attempts
            WHEN (({OCCUPIED}) + NEW.reserved_nanos) > (SELECT cap FROM e3_limit WHERE id=1)
            BEGIN SELECT RAISE(ABORT,'E3 authorized reservation ceiling reached'); END""")
        try:
            db.execute(
                "INSERT INTO attempts(digest,model,reserved_nanos,status) VALUES(?,?,?,?)",
                ("offline-cap-check", "offline", cap - held + 1, "pending"),
            )
        except sqlite3.IntegrityError as exc:
            if str(exc) != "E3 authorized reservation ceiling reached":
                raise
        else:
            raise RuntimeError("Ceiling verification failed; rollback adjustment")
        assert not db.execute("SELECT 1 FROM attempts WHERE digest='offline-cap-check'").fetchone()
    result = dict(
        ceiling_usd=cap / 1e9,
        occupied_when_registered_usd=held / 1e9,
        sql_trigger="e3_check_reservation",
        excess_test_rejected=True,
    )
    (HERE / "effective_cap.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dollars")
    lower_cap(cli.parse_args().dollars)
