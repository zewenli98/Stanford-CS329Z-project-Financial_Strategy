"""Lower one stage's enforceable reservation limit before transferring the released allowance."""

import argparse
import json
import sqlite3
from datetime import UTC, datetime
from decimal import Decimal

from budget import FILES, HERE


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", choices=list(FILES))
    cli.add_argument("new_cap", type=Decimal)
    cli.add_argument("target", choices=list(FILES))
    args = cli.parse_args()
    assert args.source != args.target
    path = HERE / "design.json"
    design = json.loads(path.read_bytes())
    caps = design["stage_ceilings_usd"]
    current = Decimal(str(caps[args.source]))
    assert 0 < args.new_cap < current and args.new_cap.as_tuple().exponent >= -9
    nanos = int(args.new_cap * 10**9)
    name = f"stage_ceiling_{nanos}"
    with sqlite3.connect(HERE / FILES[args.source], timeout=30) as db:
        db.execute("BEGIN IMMEDIATE")
        amount, pending = db.execute("""
            SELECT coalesce(sum(coalesce(charged_nanos,reserved_nanos)),0),
                   count(case when status='pending' then 1 end)
            FROM attempts""").fetchone()
        assert amount <= nanos
        # Install the stricter guard before increasing the other stage.
        db.execute(f"""CREATE TRIGGER IF NOT EXISTS {name} BEFORE INSERT ON attempts
            WHEN NEW.reserved_nanos +
                 (SELECT coalesce(sum(coalesce(charged_nanos,reserved_nanos)),0) FROM attempts)
                 > {nanos}
            BEGIN SELECT RAISE(ABORT, 'Revised stage allocation exhausted'); END""")
    caps[args.target] = float(Decimal(str(caps[args.target])) + current - args.new_cap)
    caps[args.source] = float(args.new_cap)
    assert sum(Decimal(str(v)) for v in caps.values()) <= design["authorization_usd"]
    design.setdefault("transfers", []).append(
        dict(
            timestamp=datetime.now(UTC).isoformat(),
            source=args.source,
            target=args.target,
            amount=float(current - args.new_cap),
            held_including_pending=amount / 1e9,
            pending=pending,
            enforcement=name,
        )
    )
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(design, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    print(caps)


if __name__ == "__main__":
    main()
