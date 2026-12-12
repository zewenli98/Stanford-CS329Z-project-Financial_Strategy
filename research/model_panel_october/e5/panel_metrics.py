"""Prepare E5 monthly inputs and one-day target-severity slices on the E3 reset protocol."""

import argparse
from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parent
PANEL = HERE.parent


def monthly_accounts():
    f = pl.read_parquet(PANEL / "e1/account_days.parquet")
    assert f.select("model", "replicate_id", "date", "user", "arm").n_unique() == f.height
    assert set(f.group_by("model", "replicate_id", "arm").len()["len"]) == {1100}
    fields = {
        "model": "method",
        "replicate_id": "replicate",
        "arm": "signal",
        "hit": "return_hit",
        "ret": "portfolio_return",
        "width": "portfolio_range",
        "cap": "risk_cap",
        "turn": "turnover",
        "trigger": "earnings_day",
        **{f"ret{n}": f"return_{n}bp" for n in (0, 5, 10)},
    }
    basic = [
        "date",
        "user",
        "group",
        "risk",
        "joint",
        "return_target",
        "cash",
        "hhi",
        "index_range",
        "index_return",
        "fallback",
    ]
    f.select(
        *basic,
        *(pl.col(source).alias(target) for source, target in fields.items()),
        pl.col("date").cast(pl.String).str.slice(0, 7).alias("month"),
        pl.lit("native_free_cash_0bp").alias("protocol"),
    ).write_parquet(HERE / "e1_accounts.parquet")
    f.group_by("model", "arm").agg(
        pl.len().alias("account_days"),
        pl.col("replicate_id").n_unique().alias("replicates"),
        (100 * pl.col("joint").mean()).alias("joint_pct"),
        (~pl.col("risk")).sum().alias("breaches"),
        (~pl.col("hit")).sum().alias("return_misses"),
        (100 * (pl.col("width") - pl.col("cap")).filter(~pl.col("risk")).mean()).alias(
            "mean_excess_given_breach_pp"
        ),
        (100 * (pl.col("return_target") - pl.col("ret")).filter(~pl.col("hit")).mean()).alias(
            "mean_shortfall_given_miss_pp"
        ),
    ).sort("model", "arm").write_csv(HERE / "model_target_severity.csv")


def same_state():
    rules = pl.read_parquet(PANEL / "e2/e3_overlay_accounts.parquet")
    keys = ["date", "user", "group", "risk_cap", "return_target", "index_return", "index_range"]
    targets = rules.select(keys).unique()
    assert targets.height == 31 * 50
    manager = (
        pl.read_parquet(PANEL / "e3/account_days.parquet")
        .rename({"arm": "signal", "seed": "replicate", "range_proxy": "portfolio_range"})
        .join(targets, on=["date", "user"], how="left", validate="m:1")
        .with_columns(pl.lit("luna").alias("method"))
    )
    common = [
        "method",
        "signal",
        "replicate",
        "date",
        "user",
        "group",
        "risk",
        "joint",
        "return_hit",
        "portfolio_return",
        "portfolio_range",
        "risk_cap",
        "return_target",
    ]
    all_rows = pl.concat(
        [
            manager.select(common),
            rules.with_columns(pl.lit("rule").alias("replicate")).select(common),
        ],
        how="vertical_relaxed",
    )
    assert not all_rows.select(pl.col("risk_cap").is_null().any()).item()
    assert (all_rows["joint"] == (all_rows["risk"] & all_rows["return_hit"])).all()
    assert (all_rows["risk"] == (all_rows["portfolio_range"] <= all_rows["risk_cap"] + 1e-12)).all()
    assert (all_rows["return_hit"] == (all_rows["portfolio_return"] + 1e-12 >= all_rows["return_target"])).all()
    results = []
    for group in ([], ["group"]):
        g = all_rows.group_by("method", "signal", "replicate", *group).agg(
            pl.len().alias("account_days"),
            pl.col("date").n_unique().alias("sessions"),
            (100 * pl.col("joint").mean()).alias("joint_pct"),
            (100 * pl.col("risk").mean()).alias("risk_pct"),
            (100 * pl.col("return_hit").mean()).alias("return_hit_pct"),
            (
                100
                * (pl.col("portfolio_range") - pl.col("risk_cap")).filter(~pl.col("risk")).mean()
            ).alias("conditional_cap_excess_pp"),
            (
                100
                * (pl.col("return_target") - pl.col("portfolio_return"))
                .filter(~pl.col("return_hit"))
                .mean()
            ).alias("conditional_return_shortfall_pp"),
        )
        if not group:
            g = g.with_columns(pl.lit("all").alias("group"))
        results.append(g)
    pl.concat(results, how="diagonal_relaxed").sort(
        "method", "signal", "replicate", "group"
    ).write_csv(HERE / "reset_target_severity.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=["e1", "e3"])
    if parser.parse_args().panel == "e1":
        monthly_accounts()
    else:
        same_state()
