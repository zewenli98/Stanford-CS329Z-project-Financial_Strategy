"""Grade the frozen November research panel on the same real outcomes as E10."""

import json

import numpy as np
import polars as pl
from scipy.stats import binomtest

from prepare_inputs import HERE, INPUTS, LOCAL


def score():
    import csv

    manifest = json.loads((INPUTS / "research_manifest.json").read_bytes())
    assert len(manifest["verified_native"]) == 11 and len(manifest["prefix"]) == 20
    models = pl.read_csv(INPUTS / "research.csv").rename(
        {"target_session": "date", "baseline_range": "B0", "predicted_range": "B"}
    )
    outcomes = pl.read_csv(HERE.parent / "forecasts.csv").select(
        "date", "symbol", "H20", "realized_range", pl.col("timing").is_not_null().alias("earnings")
    )
    pairs = models.join(outcomes, on=["date", "symbol"], validate="1:1").sort("date", "symbol")
    assert len(pairs) == 2000 and pairs["earnings"].sum() == 28
    assert pairs.filter(pl.col("earnings")).group_by("date").len().sort("date").select(
        "date", "len"
    ).to_dict(as_series=False) == {
        "date": sorted(manifest["verified_native"]),
        "len": list(
            json.loads((HERE / "design.json").read_bytes())["frozen_trigger_dates"].values()
        ),
    }
    pairs = pairs.with_columns(
        pl.col("date").is_in(list(manifest["verified_native"])).alias("trigger"),
        *[
            (pl.col(s) - pl.col("realized_range")).abs().alias(s + "_ae")
            for s in ["H20", "B0", "B"]
        ],
    )
    assert pairs.filter(~pl.col("trigger")).filter(pl.col("B0") != pl.col("B")).is_empty()
    pairs.write_parquet(HERE / "forecast_pairs.parquet")
    rows = []
    for cohort, frame in [
        ("all", pairs),
        ("trigger dates, all companies", pairs.filter(pl.col("trigger"))),
        ("qualifying earnings company-days", pairs.filter(pl.col("earnings"))),
        ("other company-days", pairs.filter(~pl.col("earnings"))),
    ]:
        for candidate, baseline in [("B0", "H20"), ("B", "B0"), ("B", "H20")]:
            delta = pl.col(candidate + "_ae") - pl.col(baseline + "_ae")
            daily = (
                frame.group_by("date")
                .agg(delta.sum().alias("de"), pl.len().alias("n"))
                .sort("date")
            )
            sums = daily["de"].to_numpy()
            sizes = daily["n"].to_numpy()
            n = len(daily)
            ix = np.random.default_rng(329).integers(n, size=(20000, n))
            low, high = np.quantile(sums[ix].sum(axis=1) / sizes[ix].sum(axis=1), [0.025, 0.975])
            win = int((sums < -1e-12).sum())
            loss = int((sums > 1e-12).sum())
            rows.append(
                dict(
                    cohort=cohort,
                    dates=n,
                    company_days=len(frame),
                    candidate=candidate,
                    baseline=baseline,
                    candidate_mae=frame[candidate + "_ae"].mean(),
                    baseline_mae=frame[baseline + "_ae"].mean(),
                    difference_mae=sums.sum() / sizes.sum(),
                    cluster95_low=low,
                    cluster95_high=high,
                    days_candidate_better=win,
                    days_candidate_worse=loss,
                    days_tied=n - win - loss,
                    date_sign_p=binomtest(win, win + loss).pvalue if win + loss else 1.0,
                )
            )
    pl.DataFrame(rows).write_csv(HERE / "forecast_summary.csv")
    funnel = []
    stops = []
    for d in sorted(manifest["verified_native"]):
        audit = json.loads((LOCAL / "audits" / (d + ".json")).read_bytes())
        assert sum(audit["stops"].values()) == 100
        stops.extend(
            dict(date=d, native_stop=reason, assigned_questions=count)
            for reason, count in audit["stops"].items()
        )
        day = pairs.filter(pl.col("date") == d)
        funnel.append(
            dict(
                date=d,
                assigned=audit["questions"],
                accepted_cards=audit["accept"],
                rejected_cards=audit["reject"],
                changed=(day["B"] != day["B0"]).sum(),
                earnings_changed=day.filter(pl.col("earnings"))
                .filter(pl.col("B") != pl.col("B0"))
                .height,
                top10_exited=day.filter(
                    (pl.col("baseline_rank") <= 10) & (pl.col("range_rank") > 10)
                ).height,
                physical_requests=audit["paid_attempts"],
                commitment=audit["day_receipted_or_reserved"],
            )
        )
    with (HERE / "research_funnel.csv").open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(funnel[0]))
        writer.writeheader()
        writer.writerows(funnel)
    pl.DataFrame(stops).sort("date", "native_stop").write_csv(HERE / "research_stops.csv")


if __name__ == "__main__":
    score()
