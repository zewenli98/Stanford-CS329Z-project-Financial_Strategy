"""Apply the tightened E6 allowance to existing workers before opening the E7 ledger."""

import sqlite3
from pathlib import Path

CAP_NANOS = 2_000_000_000


def activate(path=None):
    file = path or Path(__file__).resolve().parent / "local/meter.sqlite"
    with sqlite3.connect(file, timeout=30) as db:
        db.execute("BEGIN IMMEDIATE")
        held = db.execute(
            "SELECT COALESCE(SUM(COALESCE(charged_nanos,reserved_nanos)),0) FROM attempts"
        ).fetchone()[0]
        if held >= CAP_NANOS:
            raise ValueError("Current reservations already consume the prospective E6 cap")
        db.execute("""CREATE TRIGGER IF NOT EXISTS e6_two_dollar_limit BEFORE INSERT ON attempts
            WHEN NEW.reserved_nanos +
            (SELECT COALESCE(SUM(COALESCE(charged_nanos,reserved_nanos)),0)
            FROM attempts) > 2000000000
            BEGIN SELECT RAISE(ABORT, 'E6 signed stage cap reached'); END""")
    return held / 1e9


if __name__ == "__main__":
    print("E6 cap enforced at $2.00; current commitment", activate())
