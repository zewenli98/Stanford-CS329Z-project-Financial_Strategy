"""Project the cost of complete model triples without reading any account outcomes."""

import json
import sqlite3

from design import HERE


def main():
    root = HERE / "local"
    db = sqlite3.connect(root / "meter.sqlite")
    rows = dict(
        (k, (s / 1e9))
        for k, s in db.execute("""
        SELECT slot,COALESCE(SUM(charged_nanos),0) FROM detail JOIN attempts USING(digest)
        WHERE stage='smoke' GROUP BY slot""")
    )
    data = {}
    for model, smoke in rows.items():
        done = (root / "smoke" / model / "329/native.json").exists()
        dated = []
        for key, tag, charged in db.execute(
            """SELECT seed,day,SUM(charged_nanos)/1e9 FROM detail
            JOIN attempts USING(digest) WHERE stage='full' AND slot=? GROUP BY seed,day""",
            (model,),
        ):
            if (root / "full" / model / str(key) / (tag + ".json")).is_file():
                dated.append(charged)
        empirical = sum(dated) / len(dated) * 66 if dated else None
        data[model] = dict(
            smoke_complete=done,
            smoke_cost_usd=smoke,
            smoke_projection_3_seeds=smoke * 165 if done else None,
            observed_complete_days=len(dated),
            full_days_projection_3_seeds=empirical,
            conservative_projection=max(smoke * 165, empirical or 0),
        )
    confirmed, held = db.execute("""SELECT COALESCE(SUM(charged_nanos),0)/1e9,
        COALESCE(SUM(CASE WHEN charged_nanos IS NULL AND status!='pending'
                          THEN reserved_nanos END),0)/1e9
        FROM attempts""").fetchone()
    d = json.loads((HERE / "design.json").read_bytes())
    ready = set(data)
    c = sum(data[m]["conservative_projection"] for m in d["core"] if m in ready)
    snap = dict(
        models=data,
        confirmed_usd=confirmed,
        nonpending_unknown_usd=held,
        all_smoke_plus_unknown=sum(rows.values()) + held,
        six_core_projection=c,
        six_core_with_20pct_slack=(c * 1.2 + sum(rows.values()) + held),
    )
    print(json.dumps(snap, indent=2))
    (HERE / "admission_projection.json").write_text(json.dumps(snap, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
