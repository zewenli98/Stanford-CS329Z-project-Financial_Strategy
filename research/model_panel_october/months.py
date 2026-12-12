"""Compare month-level stability for genuine manager decisions and long deterministic references."""

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
FIELDS = ["joint", "risk", "return_hit"]
KEY = ["date", "protocol"]


def daily(frame):
    assert set(frame.group_by(*KEY).len()["len"]) == {50}
    return frame.group_by(*KEY).agg(pl.col(FIELDS).mean()).sort(KEY)


def main():
    complete = ["2025-06", "2025-10", "2025-12", "2026-08", "2026-09", "2026-10"]
    old = pl.read_parquet(HERE.parent / "rosina_main_study/native/profile_pairs.parquet").filter(
        pl.col("date").str.slice(0, 7).is_in(complete)
    )
    new = pl.read_parquet(
        HERE / "e2/account_days.parquet", columns=["method", "signal", *KEY, *FIELDS, "month"]
    )
    luna = daily(
        old.select(
            *KEY,
            pl.col("b_joint").alias("joint"),
            pl.col("b_risk").alias("risk"),
            pl.col("b_return").alias("return_hit"),
        )
    )
    rule = daily(new.filter(pl.col("method") == "low120_pair"))
    months = set(luna["date"].str.slice(0, 7))
    comparisons = [
        (
            "Rosina_B_minus_low120",
            "six_native",
            luna,
            rule.filter(pl.col("date").str.slice(0, 7).is_in(sorted(months))),
        )
    ]
    extra = HERE / "e10/native/profile_pairs.parquet"
    if extra.is_file():
        november = pl.read_parquet(extra).with_columns(pl.col("date").cast(pl.String))
        assert set(november["date"].str.slice(0, 7)) == {"2026-11"}
        assert november.height == 1000 and november.select("date", "user").n_unique() == 1000
        free = pl.col("protocol") == "native_free_cash_0bp"
        assert november.filter(free).height == 1000
        series = {}
        for tag in ("b", "two"):
            series[tag] = daily(
                november.select(
                    *KEY,
                    *(
                        pl.col(tag + "_" + source).alias(target)
                        for source, target in zip(("joint", "risk", "return"), FIELDS, strict=True)
                    ),
                )
            )
        original_reference = comparisons[0][3].filter(free)
        comparisons.append(
            (
                "Rosina_B_minus_low120",
                "seven_native",
                pl.concat([luna.filter(free), series["b"]], how="vertical_relaxed").sort(KEY),
                pl.concat([original_reference, series["two"]], how="vertical_relaxed").sort(KEY),
            )
        )
    for method in ("FDA_low", "FDA_beta"):
        h20 = daily(new.filter((pl.col("method") == method) & (pl.col("signal") == "H20")))
        b = daily(new.filter((pl.col("method") == method) & (pl.col("signal") == "B")))
        comparisons.append((method + "_H20_minus_low120", "35_historical", h20, rule))
        comparisons.append((method + "_B_minus_Rosina_B", "six_native", b, luna))
    monthly = []
    pooled = []
    for name, sample, a, b in comparisons:
        assert a.select(KEY).equals(b.select(KEY)), name
        matched = a.join(b, on=KEY, suffix="_other", validate="1:1").with_columns(
            pl.col("date").str.slice(0, 7).alias("month")
        )
        for field in FIELDS:
            if name == "Rosina_B_minus_low120":
                for (protocol,), block in matched.group_by("protocol"):
                    d = block.with_columns(
                        (100 * (pl.col(field) - pl.col(field + "_other"))).alias("delta")
                    )
                    rng = np.random.default_rng(329)
                    totals = np.zeros(10000)
                    for _, m in d.sort("date").group_by("month", maintain_order=True):
                        vals = m["delta"].to_numpy()
                        totals += rng.choice(vals, (len(totals), len(vals)), replace=True).sum(
                            axis=1
                        )
                    lo, hi = np.quantile(totals / d.height, [0.025, 0.975])
                    pooled.append(
                        dict(
                            sample=sample,
                            protocol=protocol,
                            metric=field,
                            sessions=d.height,
                            paired_accounts=50 * d.height,
                            manager_pct=100 * d[field].mean(),
                            rule_pct=100 * d[field + "_other"].mean(),
                            delta_pp=d["delta"].mean(),
                            lo_pp=lo,
                            hi_pp=hi,
                        )
                    )
            rows = matched.group_by("protocol", "month").agg(
                pl.len().alias("sessions"),
                (100 * pl.col(field).mean()).alias("first_pct"),
                (100 * pl.col(field + "_other").mean()).alias("second_pct"),
                (100 * (pl.col(field) - pl.col(field + "_other")).mean()).alias("delta_pp"),
            )
            monthly += rows.with_columns(
                pl.lit(name).alias("comparison"),
                pl.lit(sample).alias("sample"),
                pl.lit(field).alias("metric"),
            ).to_dicts()
    frame = pd.DataFrame(monthly).sort_values(["comparison", "protocol", "metric", "month"])
    frame.to_csv(HERE / "month_pairs.csv", index=False)
    pd.DataFrame(pooled).to_csv(HERE / "native_pooled.csv", index=False)
    summaries = []
    for (name, sample, protocol, metric), g in frame.groupby(
        ["comparison", "sample", "protocol", "metric"]
    ):
        d = g.delta_pp.to_numpy()
        wins, losses = int((d > 1e-10).sum()), int((d < -1e-10).sum())
        loo = (d.sum() - d) / (len(d) - 1)
        stats = dict(
            comparison=name,
            sample=sample,
            protocol=protocol,
            metric=metric,
            months=len(g),
            mean_month_pp=d.mean(),
            median_month_pp=np.median(d),
            positive=wins,
            equal=len(d) - wins - losses,
            negative=losses,
            leave_one_month_min=loo.min(),
            leave_one_month_max=loo.max(),
            unadjusted_sign_p=binomtest(wins, wins + losses).pvalue if wins + losses else 1.0,
        )
        if sample == "35_historical":
            # Resample consecutive three-calendar-month blocks, wrapping at the series end.
            assert (
                list(pd.period_range(g.month.min(), g.month.max(), freq="M").astype(str))
                == g.month.to_list()
            )
            first = np.random.default_rng(329).integers(0, len(d), size=(10000, (len(d) + 2) // 3))
            draw = (first[:, :, None] + np.arange(3)) % len(d)
            boot = d[draw.reshape(10000, -1)[:, : len(d)]].mean(1)
            stats.update(
                block3_low_pp=np.quantile(boot, 0.025), block3_high_pp=np.quantile(boot, 0.975)
            )
        summaries.append(stats)
    pd.DataFrame(summaries).to_csv(HERE / "month_stability.csv", index=False)


if __name__ == "__main__":
    main()
