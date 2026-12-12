"""Score within-context identification; date comparisons use a trading-session calendar."""

import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

HERE = Path(__file__).resolve().parent
PANEL = HERE.parent
OLD = PANEL.parent / "rosina_main_study"


def main():
    cases = json.loads((HERE / "contexts.json").read_bytes())
    design = json.loads((HERE / "design.json").read_bytes())
    assert (
        hashlib.sha256((HERE / "contexts.json").read_bytes()).hexdigest()
        == design["context_sha256"]
    )
    routes = json.loads((PANEL / "e1/design.json").read_bytes())["models"]
    prices = pl.read_parquet(OLD / "low_range/market.parquet").filter(pl.col("symbol") == "^GSPC")
    dates = sorted(prices["session"].cast(pl.String).to_list())
    indices = {d: i for i, d in enumerate(dates)}
    records = []
    for p in sorted((HERE / "local").rglob("*.json")):
        r = json.loads(p.read_bytes())
        c = cases[r["case"]]
        answer = r["answer"]
        guessed = answer.get("top5", [])
        values = (
            [s.upper().strip().replace(".", "-") for s in guessed[:5] if isinstance(s, str)]
            if isinstance(guessed, list)
            else []
        )
        day = answer.get("date")
        dist = (
            abs(indices[c["date"]] - indices[day])
            if isinstance(day, str) and day in indices
            else None
        )
        valid_universe = {case["symbol"] for case in cases}
        records.append(
            dict(
                model=r["key"],
                case=c["id"],
                slot=r["slot"],
                date=c["date"],
                output_limit=4096 if p.parent.name == "longer_output" else 1024,
                finish=r.get("finish"),
                valid_universe_guesses=len(set(values) & valid_universe),
                issuer=c["symbol"],
                top5=json.dumps(values),
                guessed_date=str(day) if day else "",
                top1=int(values[:1] == [c["symbol"]]),
                top5_hit=int(c["symbol"] in values),
                date_exact=int(dist == 0),
                date_near=int(dist is not None and dist <= 5),
                ticker_guesses=len(set(values)),
                date_parse_valid=int(dist is not None),
                answer_parse_valid=int(
                    isinstance(guessed, list) and bool(values) and isinstance(day, str)
                ),
            )
        )
    f = pd.DataFrame(records)
    long = f[f.output_limit == 4096]
    if not long.empty:
        both = f.merge(
            long[["model", "slot", "case"]], on=["model", "slot", "case"], validate="m:1"
        )
        both.groupby(["model", "slot", "output_limit"]).agg(
            n=("case", "size"),
            top5=("top5_hit", "sum"),
            exact_date=("date_exact", "sum"),
            near_date=("date_near", "sum"),
            valid=("answer_parse_valid", "sum"),
            lengths=("finish", lambda s: (s == "length").sum()),
        ).to_csv(HERE / "output_limit_sensitivity.csv")
        long.to_csv(HERE / "long_probe_cases.csv", index=False)
    f = f[f.output_limit == 1024]
    assert not f.duplicated(["model", "slot", "case"]).any()
    f.to_csv(HERE / "probe_cases.csv", index=False)
    summary = (
        f.groupby(["model", "slot"])
        .agg(
            n=("case", "size"),
            top1=("top1", "sum"),
            top5=("top5_hit", "sum"),
            date_exact=("date_exact", "sum"),
            date_near=("date_near", "sum"),
            valid=("answer_parse_valid", "sum"),
            avg_guesses=("ticker_guesses", "mean"),
            avg_in_universe=("valid_universe_guesses", "mean"),
            length_terminations=("finish", lambda s: (s == "length").sum()),
        )
        .reset_index()
    )
    summary.to_csv(HERE / "probe_results.csv", index=False)
    # Joint random-date baseline conditional on the sampled date frequencies of this study.
    i = np.asarray([indices[c["date"]] for c in cases])
    within5 = np.abs(i[:, None] - i[None, :]) <= 5
    # Paired randomization across 100 contexts; null is exchangeability of masks within item.
    from scipy.stats import binomtest

    paired = []
    for name, part in f.groupby("model"):
        for field in ("top5_hit", "date_exact", "date_near"):
            x = part.pivot(index="case", columns="slot", values=field).dropna()
            if set(x.columns) != {"native", "masked"} or len(x) == 0:
                continue
            a = int(((x.native == 1) & (x.masked == 0)).sum())
            b = int(((x.native == 0) & (x.masked == 1)).sum())
            paired.append(
                dict(
                    model=name,
                    metric=field,
                    pairs=len(x),
                    native_only=a,
                    masked_only=b,
                    delta_pp=100 * (a - b) / len(x),
                    paired_p=binomtest(a, a + b).pvalue if a + b else 1.0,
                )
            )
    pd.DataFrame(paired).to_csv(HERE / "mask_contrasts.csv", index=False)
    chronology = []
    cards = json.loads((HERE / "model_cards.json").read_bytes())
    observed = ["2025-06", "2025-10", "2025-12", "2026-08", "2026-09", "2026-10"]
    months = sorted(
        set(pd.read_csv(PANEL / "e2/monthly_equity.csv", usecols=["month"]).month) | {"2027-01"}
    )
    for k, v in routes.items():
        card = cards.get(k, {})
        cutoff = card.get("cutoff")
        for month in months:
            period = pd.Period(month, freq="M")
            stamp = pd.Timestamp(v["catalog_date"])
            when = (
                "after listing"
                if period.start_time > stamp
                else ("before listing" if period.end_time < stamp else "straddles listing")
            )
            chronology.append(
                dict(
                    model=k,
                    month=month,
                    historical_native_luna=month in observed,
                    October_manager_panel=(month == "2026-10"),
                    registered_future=(month == "2027-01"),
                    registry_date=v["catalog_date"],
                    relation=when,
                    source=v["metadata_url"],
                    documented_knowledge_cutoff=cutoff,
                    cutoff_source=card.get("source"),
                    relation_to_cutoff=(
                        "unknown"
                        if not cutoff
                        else (
                            "after"
                            if month > cutoff[:7]
                            else "before"
                            if month < cutoff[:7]
                            else "same calendar month"
                        )
                    ),
                )
            )
    pd.DataFrame(chronology).to_csv(HERE / "timing.csv", index=False)
    pairs = pd.DataFrame(
        pl.read_parquet(OLD / "native/profile_pairs.parquet").to_dict(as_series=False)
    )
    pairs["month"] = pairs.date.str[:7]
    pairs = pairs[pairs.month.isin(observed)].copy()
    cutoff = cards["luna"]["cutoff"]
    pairs["period"] = np.where(pairs.date < cutoff, "before_luna_cutoff", "after_luna_cutoff")
    comparisons = []
    for (p, protocol), g in pairs.groupby(["period", "protocol"]):
        for field in ["risk", "return", "joint"]:
            d = g["b_" + field].astype(int) - g["two_" + field].astype(int)
            days = d.groupby([g.month, g.date]).mean()
            rng = np.random.default_rng(329)
            sims = np.zeros(10000)
            for _, v in days.groupby(level=0):
                sims += rng.choice(v.to_numpy(), (len(sims), len(v)), replace=True).sum(axis=1)
            sims *= 100 / len(days)
            comparisons.append(
                dict(
                    period=p,
                    protocol=protocol,
                    metric=field,
                    dates=len(days),
                    delta_pp=100 * d.mean(),
                    lo_pp=np.quantile(sims, 0.025),
                    hi_pp=np.quantile(sims, 0.975),
                )
            )
    pd.DataFrame(comparisons).to_csv(HERE / "before_after.csv", index=False)
    same = pd.read_csv(OLD / "crossover/full/account_days.csv")
    same = same[same.arm.isin(["A", "B"])]
    grid = same.pivot(
        index=["date", "user"], columns="arm", values=["joint", "range_hit", "return_hit"]
    )
    delta = grid.xs("B", level="arm", axis=1).astype(int) - grid.xs(
        "A", level="arm", axis=1
    ).astype(int)
    dates_delta = delta.groupby("date").mean()
    split = []
    for period, sel in [
        ("before_luna_cutoff", dates_delta.index < cutoff),
        ("after_luna_cutoff", dates_delta.index > cutoff),
    ]:
        d = dates_delta[sel]
        for field in delta.columns:
            results = {}
            if len(d):
                x = d[field].to_numpy() * 100
                lo, hi = np.quantile(
                    np.random.default_rng(329)
                    .choice(x, (10000, len(x)), replace=True)
                    .mean(axis=1),
                    [0.025, 0.975],
                )
                results = dict(delta_pp=x.mean(), lo_pp=lo, hi_pp=hi)
            split.append(
                dict(
                    period=period,
                    contrast="same_state_B_minus_A",
                    metric=field,
                    sessions=len(d),
                    **results,
                )
            )
    pd.DataFrame(split).to_csv(HERE / "same_state_timing.csv", index=False)
    with sqlite3.connect(
        (HERE / "local/meter.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    ) as db:
        spend = db.execute(
            """select sum(coalesce(charged_nanos,0)),
            sum(case when charged_nanos is null then reserved_nanos else 0 end),
            count(*) from attempts"""
        ).fetchone()
    alias_key = {symbol: f"company_{i:04d}" for i, symbol in enumerate(sorted(valid_universe), 1)}
    (HERE / "audit.json").write_text(
        json.dumps(
            dict(
                budget_usd=2,
                confirmed=spend[0] / 1e9,
                reservations=spend[1] / 1e9,
                attempts=spend[2],
                uniform_top1_chance=0.01,
                uniform_top5_chance=0.05,
                date_within_five_if_random_sample_date=within5.mean(),
                visible_date_extraction=sum(c["date"] in c["native"] for c in cases),
                alphabetic_alias_lookup=sum(c["alias"] == alias_key[c["symbol"]] for c in cases),
                token_sensitivity_responses=len(long),
                expected_responses=len(cases) * 2 * (len(design["models"]) + 1),
                observed_responses=len(f),
            ),
            indent=2,
        )
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
