"""Reproduce the two daily-reset appendix comparisons from frozen account-level outcomes."""

from pathlib import Path

import numpy as np
import polars as pl

DATA = Path(__file__).resolve().parent / "model_panel_october"
METRICS = ("risk", "return_hit", "joint")


def paired_intervals(treatment, control, keys, cardinality):
    observations = treatment.join(control, on=keys, suffix="_control", validate=cardinality)
    assert observations.height == treatment.height == 3_100
    assert observations.select("date", "user", "seed").n_unique() == 3_100
    assert set(observations["seed"].unique()) == {329, 330}
    assert set(observations.group_by("date", "seed").len()["len"]) == {50}
    contrasts = [
        (pl.col(name).cast(pl.Int8) - pl.col(name + "_control").cast(pl.Int8)).mean().alias(name)
        for name in METRICS
    ]
    daily = observations.group_by("date").agg(contrasts).sort("date")
    assert daily.height == 31
    draws = np.random.default_rng(329).integers(31, size=(10_000, 31))
    results = {}
    for metric in METRICS:
        gaps = daily[metric].to_numpy()
        limits = np.quantile(gaps[draws].mean(axis=1), [0.025, 0.975])
        results[metric] = 100 * np.array([gaps.mean(), *limits])
    return results


def main():
    native = pl.read_parquet(DATA / "e3/account_days.parquet")
    h20 = native.filter(pl.col("arm") == "H20")
    no_hint = native.filter(pl.col("arm") == "rank_no_hint")
    guidance = paired_intervals(h20, no_hint, ["date", "user", "seed"], "1:1")
    published = pl.read_csv(DATA / "e3/contrasts.csv").filter(
        (pl.col("treatment") == "H20") & (pl.col("control") == "rank_no_hint")
    )
    for row in published.iter_rows(named=True):
        np.testing.assert_allclose(
            guidance[row["metric"]], [row["delta_pp"], row["low_pp"], row["high_pp"]], atol=1e-10
        )
    accounts = pl.read_parquet(DATA / "e2/e3_overlay_accounts.parquet")
    rule = accounts.filter(
        (pl.col("signal") == "B")
        & (pl.col("method") == "FDA_low")
        & (pl.col("protocol") == "reset_cash20_0bp")
    )
    assert rule.height == rule.select("date", "user").n_unique() == 1_550
    # Each deterministic decision is shared by both same-day Luna replicates.
    luna_b = native.filter(pl.col("arm") == "B")
    luna_minus_rule = paired_intervals(luna_b, rule, ["date", "user"], "m:1")
    rule_minus_luna = {
        metric: -estimate[[0, 2, 1]] for metric, estimate in luna_minus_rule.items()
    }
    for title, estimates in [("H20 - no guidance", guidance), ("FDA-low - Luna", rule_minus_luna)]:
        for metric, (average, low, high) in estimates.items():
            print(f"{title}, {metric}: {average:+.4f} pp [{low:+.4f}, {high:+.4f}]")


if __name__ == "__main__":
    main()
