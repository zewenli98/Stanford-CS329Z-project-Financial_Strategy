"""Estimate outstanding E1 costs from provider receipts and completed session counts."""

import json
import sqlite3

import numpy as np
from design import HERE


def main():
    root = HERE / "local"
    db = sqlite3.connect(root / "meter.sqlite")
    confirmed, unknown, pending = db.execute("""SELECT SUM(charged_nanos)/1e9,
      SUM(CASE WHEN charged_nanos IS NULL AND status!='pending' THEN reserved_nanos ELSE 0 END)/1e9,
      SUM(CASE WHEN charged_nanos IS NULL AND status='pending' THEN reserved_nanos ELSE 0 END)/1e9
      FROM attempts""").fetchone()
    models = {}
    for directory in sorted((root / "full").iterdir()):
        if not directory.is_dir():
            continue
        model = directory.name
        cases = []
        achieved = []
        partial_billed = 0
        for folder in sorted(directory.iterdir()):
            if not folder.is_dir():
                continue
            seed = int(folder.name)
            done = {p.stem for p in folder.glob("2026*.json")}
            exhausted = (
                db.execute(
                    """SELECT count(*) FROM detail JOIN attempts USING(digest)
                WHERE slot=? AND seed=? AND stage='full' AND status='http_502_unknown'
                AND digest LIKE '%:retry3'""",
                    (model, seed),
                ).fetchone()[0]
                > 0
            )
            target = len(done) if exhausted else 22
            cases.append({"seed": seed, "complete_days": len(done), "target_days": target})
            for day, paid in db.execute(
                """SELECT day, COALESCE(SUM(charged_nanos),0)/1e9
                FROM detail JOIN attempts USING(digest)
                WHERE slot=? AND seed=? AND stage='full' GROUP BY day""",
                (model, seed),
            ):
                if day in done:
                    achieved.append(paid)
                elif not exhausted:
                    partial_billed += paid
        pilot = (
            db.execute(
                """SELECT SUM(charged_nanos)/1e9 FROM detail JOIN attempts USING(digest)
                  WHERE slot=? AND stage='smoke'""",
                (model,),
            ).fetchone()[0]
            or 0
        )
        point_rate = np.mean(achieved) if achieved else pilot * 2.5
        # The envelope charges the larger of observed p90, 120% of the raw extrapolation
        # and 120% of the small-pilot extrapolation for every remaining normal date.
        high_rate = max(
            np.quantile(achieved, 0.9) if achieved else 0, point_rate * 1.2, pilot * 2.5 * 1.2
        )
        to_go = sum(c["target_days"] - c["complete_days"] for c in cases)
        models[model] = {
            "cases": cases,
            "remaining_pair_days": to_go,
            "billed_on_active_partial_days": partial_billed,
            "mean_usd_per_day": point_rate,
            "high_usd_per_day": high_rate,
            "remaining_point": max(0, to_go * point_rate - partial_billed),
            "remaining_high": max(0, to_go * high_rate - partial_billed),
        }
    out = {
        "confirmed_usd": confirmed,
        "unresolved_nonpending_usd": unknown,
        "in_flight_reservations_usd": pending,
        "point_total_usd": confirmed + unknown + sum(v["remaining_point"] for v in models.values()),
        "conservative_total_usd": confirmed
        + unknown
        + pending
        + sum(v["remaining_high"] for v in models.values()),
        "models": models,
    }
    (HERE / "budget_projection.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    print({k: round(v, 4) for k, v in out.items() if k != "models"})
    for m, e in models.items():
        print(
            m,
            int(e["remaining_pair_days"]),
            round(e["remaining_point"], 2),
            round(e["remaining_high"], 2),
        )


if __name__ == "__main__":
    main()
