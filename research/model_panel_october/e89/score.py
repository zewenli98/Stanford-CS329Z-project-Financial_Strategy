"""Compare complete native portfolio months and architecture-by-signal effects on matched dates."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

HERE = Path(__file__).resolve().parent


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--from-frozen",
        action="store_true",
        help="Reproduce all account-level and paired tables from the portable monthly export.",
    )
    offline = cli.parse_args().from_frozen
    results = []
    usage = []
    files = [] if offline else sorted((HERE / "local").glob("*/*/month_22.json"))
    for path in files:
        native = json.loads(path.read_bytes())
        names = {"llm_history_only": "A", "llm_with_range": "B"}
        raw = native["strategy_account_days"]
        assert len(raw) == 2200 and native["model"] == "openai/gpt-5.6-luna"
        for arm, cost in native["portfolio_model_usage"].items():
            usage.append(
                dict(
                    variant=path.parents[1].name,
                    replicate=int(path.parent.name),
                    arm=names[arm],
                    **cost,
                )
            )
        for r in raw:
            results.append(
                dict(
                    variant=path.parents[1].name,
                    replicate=int(path.parent.name),
                    date=r["session"],
                    user=r["user"],
                    arm=names[r["strategy"]],
                    joint=r["both_hit"],
                    risk=r["volatility_hit"],
                    return_hit=r["return_hit"],
                    cash=r["cash_weight"],
                    portfolio_return=r["portfolio_return"],
                    turnover=r["turnover_one_way"],
                    range_gap=r["range_gap"],
                    return_gap=r["return_gap"],
                    fallback=r["submission_fallback"],
                )
            )
    if not offline and (HERE.parent / "e1/account_days.parquet").exists():
        orig = pl.read_parquet(HERE.parent / "e1/account_days.parquet").filter(
            (pl.col("model") == "luna") & pl.col("replicate_id").is_in([329, 330])
        )
        if orig.height:
            results.extend(
                orig.select(
                    pl.lit("native_tools").alias("variant"),
                    pl.col("replicate_id").alias("replicate"),
                    "date",
                    "user",
                    "arm",
                    "joint",
                    "risk",
                    pl.col("hit").alias("return_hit"),
                    "cash",
                    pl.col("ret").alias("portfolio_return"),
                    pl.col("turn").alias("turnover"),
                    (pl.col("cap") - pl.col("width")).alias("range_gap"),
                    (pl.col("ret") - pl.col("return_target")).alias("return_gap"),
                    "fallback",
                ).to_dicts()
            )
    f = (
        pd.DataFrame(pl.read_parquet(HERE / "account_days.parquet").to_dict(as_series=False))
        if offline
        else pd.DataFrame(results)
    )
    assert not f.duplicated(["variant", "replicate", "date", "user", "arm"]).any()
    assert set(f.groupby(["variant", "replicate", "arm"]).size()) == {1100}
    if not offline:
        pl.DataFrame(results).write_parquet(HERE / "account_days.parquet")
        pd.DataFrame(usage).to_csv(HERE / "logical_usage.csv", index=False)
        pilots = []
        for pilot in sorted((HERE / "local").glob("*/*/month_2.json")):
            study = json.loads(pilot.read_bytes())
            rows = pd.DataFrame(study["strategy_account_days"])
            for label, g in rows.groupby("strategy"):
                assert len(g) == 100 and g.session.nunique() == 2
                pilots.append(
                    dict(
                        variant=pilot.parents[1].name,
                        replicate=int(pilot.parent.name),
                        arm=label,
                        sessions=2,
                        account_days=len(g),
                        joint_pct=100 * g.both_hit.mean(),
                        risk_pct=100 * g.volatility_hit.mean(),
                        return_hit_pct=100 * g.return_hit.mean(),
                        fallback_pct=100 * g.submission_fallback.mean(),
                    )
                )
        pd.DataFrame(pilots).to_csv(HERE / "two_day_pilots.csv", index=False)
    fields = ["joint", "risk", "return_hit", "cash", "portfolio_return", "turnover", "fallback"]
    mean = f.groupby(["variant", "replicate", "arm"])[fields].mean() * 100
    mean.to_csv(HERE / "by_seed.csv")
    mean.groupby(["variant", "arm"]).mean().to_csv(HERE / "means.csv")
    path_stats = []
    for (variant, rep, arm), sub in f.groupby(["variant", "replicate", "arm"]):
        wide = sub.pivot(index="date", columns="user", values="portfolio_return").sort_index()
        nav = np.r_[1.0, (1 + wide).cumprod().mean(axis=1).to_numpy()]
        day_return = np.diff(nav) / nav[:-1]
        sd = day_return.std(ddof=1)
        downside = np.sqrt((np.minimum(day_return, 0) ** 2).mean())
        path_stats.append(
            dict(
                variant=variant,
                replicate=rep,
                arm=arm,
                monthly_return_pct=100 * (nav[-1] - 1),
                max_drawdown_pct=100 * (1 - min(nav / np.maximum.accumulate(nav))),
                sharpe=np.sqrt(252) * day_return.mean() / sd if sd else None,
                sortino=np.sqrt(252) * day_return.mean() / downside if downside else None,
                conditional_cap_excess_pp=-100 * sub.loc[~sub.risk, "range_gap"].mean(),
                conditional_return_shortfall_pp=-100
                * sub.loc[~sub.return_hit, "return_gap"].mean(),
            )
        )
    pd.DataFrame(path_stats).to_csv(HERE / "paths.csv", index=False)
    daily = f.groupby(["variant", "replicate", "date", "arm"])[fields].mean().unstack("arm")
    diff = daily.xs("B", level="arm", axis=1) - daily.xs("A", level="arm", axis=1)
    variants = list(diff.index.get_level_values("variant").unique())
    comparisons = [(v, None) for v in variants] + [
        (a, b)
        for a, b in [("single", "native_tools"), ("critic", "single"), ("shuffled", "single")]
        if a in variants and b in variants
    ]
    contrasts = []
    estimands = [(a, b, "B_minus_A", diff) for a, b in comparisons]
    for arm in ("A", "B"):
        estimands.extend(
            (a, b, arm, daily.xs(arm, level="arm", axis=1)) for a, b in comparisons if b
        )
    for a, b, scope, performance in estimands:
        x = performance.loc[a] if b is None else (performance.loc[a] - performance.loc[b]).dropna()
        day = x.groupby("date").mean()
        assert len(day) == 22
        draw = np.random.default_rng(329).integers(len(day), size=(10000, len(day)))
        for field in fields:
            vals = day[field].to_numpy() * 100
            bvals = vals[draw].mean(axis=1)
            contrasts.append(
                dict(
                    variant=a,
                    reference=b or "within-variant",
                    metric=field,
                    estimand=scope,
                    replicates=x.index.get_level_values("replicate").nunique(),
                    delta_pp=vals.mean(),
                    lo_pp=np.quantile(bvals, 0.025),
                    hi_pp=np.quantile(bvals, 0.975),
                )
            )
    pd.DataFrame(contrasts).to_csv(HERE / "contrasts.csv", index=False)
    print(len(f), "whole-month account-arm-days", variants)


if __name__ == "__main__":
    main()
