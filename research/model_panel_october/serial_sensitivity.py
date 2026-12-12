"""Check whether the October panel conclusions depend on how nearby market days are resampled."""

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

HERE = Path(__file__).resolve().parent


def main():
    accounts = pl.read_parquet(HERE / "e1/account_days.parquet")
    rows = []
    for (model,), group in accounts.group_by("model"):
        assert group.height == 22 * 3 * 2 * 50
        day_arms = group.group_by("date", "arm").agg(pl.col("joint", "risk", "hit").mean())
        days = day_arms.filter(pl.col("arm") == "A").sort("date")
        with_forecast = day_arms.filter(pl.col("arm") == "B").sort("date")
        assert days["date"].equals(with_forecast["date"])
        for metric in ("joint", "risk", "hit"):
            increments = 100 * (with_forecast[metric] - days[metric]).to_numpy()
            n = len(increments)
            for block in (1, 3, 5):
                rng = np.random.default_rng(329)
                starts = rng.integers(n, size=(10000, (n + block - 1) // block))
                indices = (starts[:, :, None] + np.arange(block)) % n
                sample = increments[indices.reshape(10000, -1)[:, :n]].mean(1)
                omit_one = (increments.sum() - increments) / (n - 1)
                low, high = np.quantile(sample, [0.025, 0.975])
                rows.append(
                    dict(
                        model=model,
                        metric=metric,
                        sessions=n,
                        block_sessions=block,
                        delta_pp=increments.mean(),
                        low_pp=low,
                        high_pp=high,
                        omit_one_day_min_pp=omit_one.min(),
                        omit_one_day_max_pp=omit_one.max(),
                    )
                )
    pd.DataFrame(rows).sort_values(["model", "metric", "block_sessions"]).to_csv(
        HERE / "serial_sensitivity.csv", index=False
    )


if __name__ == "__main__":
    main()
