"""Pair identical dates, users, arms and replicate IDs in the supplementary ten-session window."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

HERE = Path(__file__).resolve().parent


def main():
    dates = json.loads((HERE.parent / "e1/design.json").read_bytes())["dates"][:10]
    archived = pl.read_parquet(HERE.parent / "e1/account_days.parquet").filter(
        (pl.col("model") == "luna")
        & pl.col("date").is_in(dates)
        & pl.col("replicate_id").is_in([329, 330])
    )
    frames = [
        pd.DataFrame(
            archived.select(
                pl.lit("native_tools").alias("variant"),
                pl.col("replicate_id").alias("seed"),
                "date",
                "user",
                "arm",
                "joint",
                "risk",
                pl.col("hit").alias("return_hit"),
            ).to_dict(as_series=False)
        )
    ]
    for seed, n in ((329, 22), (330, 10)):
        src = json.loads((HERE / f"local/single/{seed}/month_{n}.json").read_bytes())
        frame = pd.DataFrame(src["strategy_account_days"])
        frame = frame[frame.session.isin(dates)].copy()
        frame["variant"] = "single"
        frame["seed"] = seed
        frame["arm"] = frame.strategy.map({"llm_history_only": "A", "llm_with_range": "B"})
        frames.append(
            frame.rename(columns=dict(session="date", both_hit="joint", volatility_hit="risk"))[
                frames[0].columns
            ]
        )
    all_rows = pd.concat(frames, ignore_index=True)
    assert (
        len(all_rows) == 4000
        and not all_rows.duplicated(["variant", "seed", "date", "user", "arm"]).any()
    )
    fields = ["joint", "risk", "return_hit"]
    days = all_rows.groupby(["variant", "seed", "date", "arm"])[fields].mean().unstack("arm")
    delta = days.xs("B", level="arm", axis=1) - days.xs("A", level="arm", axis=1)
    compared = {
        "native_tools_B_minus_A": delta.loc["native_tools"],
        "single_B_minus_A": delta.loc["single"],
        "single_minus_native_increment": delta.loc["single"] - delta.loc["native_tools"],
    }
    rows = []
    for label, x in compared.items():
        for selected in ([329], [330], [329, 330]):
            averaged = x.loc[selected].groupby("date").mean().sort_index()
            assert list(averaged.index) == dates
            take = np.random.default_rng(329).integers(0, len(dates), size=(10000, len(dates)))
            for metric in fields:
                values = 100 * averaged[metric].to_numpy()
                lo, hi = np.quantile(values[take].mean(1), [0.025, 0.975])
                rows.append(
                    dict(
                        contrast=label,
                        seeds="+".join(map(str, selected)),
                        metric=metric,
                        sessions=10,
                        delta_pp=values.mean(),
                        lo_pp=lo,
                        hi_pp=hi,
                    )
                )
    pd.DataFrame(rows).to_csv(HERE / "first_ten_contrasts.csv", index=False)
    pl.DataFrame(all_rows.to_dict(orient="list")).write_parquet(HERE / "first_ten_accounts.parquet")


if __name__ == "__main__":
    main()
