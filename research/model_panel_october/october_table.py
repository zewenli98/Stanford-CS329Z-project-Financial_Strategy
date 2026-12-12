"""Combine the October main-table rows in common units and audit paired manager fallback states."""

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

HERE = Path(__file__).resolve().parent


def main():
    panel = pd.read_csv(HERE / "e1/arm_means.csv")
    source = pl.read_parquet(HERE / "e1/account_days.parquet")
    accounts = pd.DataFrame(source.to_dict(as_series=False))
    rules = pd.read_csv(HERE / "e2/october_main_table.csv")
    contrasts = pd.read_csv(HERE / "e1/contrasts.csv")
    primary = contrasts[(contrasts.group == "all") & (contrasts.metric == "joint")].set_index(
        "model"
    )
    rows = []
    for r in panel.itertuples():
        individual = accounts[(accounts.model == r.model) & (accounts.arm == r.arm)]
        day = individual.groupby("date").joint.mean().to_numpy()
        lo, hi = np.quantile(
            np.random.default_rng(329).choice(day, (10000, len(day)), replace=True).mean(axis=1)
            * 100,
            [0.025, 0.975],
        )
        rows.append(
            dict(
                method=r.model,
                signal=r.arm,
                replicates=3,
                days=22,
                account_days=len(individual),
                joint_pct=100 * r.joint,
                joint_lo_pct=lo,
                joint_hi_pct=hi,
                risk_pct=100 * r.risk,
                return_hit_pct=100 * r.hit,
                b_minus_a_joint_pp=primary.loc[r.model, "delta_pp"] if r.arm == "B" else None,
                monthly_return_pct=100 * r.monthly_return0,
                sharpe=r.sharpe0,
                max_drawdown_pct=100 * r.max_drawdown0,
                turnover_pct=100 * r.turn,
                cash_pct=100 * r.cash,
                manager_cost_per_1000_usd=r.confirmed_usd_per_1000_account_days,
                unresolved_per_1000_usd=r.unresolved_usd_per_1000_account_days,
                fallback_pct=100 * r.fallback,
            )
        )
    for r in rules[rules.protocol == "native_free_cash_0bp"].itertuples():
        rows.append(
            dict(
                method=r.method,
                signal=r.signal,
                replicates=1,
                days=r.days,
                account_days=r.account_days,
                joint_pct=100 * r.joint,
                joint_lo_pct=100 * r.joint_lo,
                joint_hi_pct=100 * r.joint_hi,
                risk_pct=100 * r.risk,
                return_hit_pct=100 * r.return_hit,
                monthly_return_pct=100 * r.terminal_return,
                sharpe=r.sharpe,
                max_drawdown_pct=-100 * r.max_drawdown,
                turnover_pct=100 * r.turnover,
                cash_pct=100 * r.cash,
                manager_cost_per_1000_usd=0,
                unresolved_per_1000_usd=0,
            )
        )
    pd.DataFrame(rows).to_csv(HERE / "october_main.csv", index=False)
    # This is a post-decision partition. Holdings already differ because feedback is continuous.
    keys = ["model", "replicate_id", "date", "user"]
    a = accounts[accounts.arm == "A"].set_index(keys)
    b = accounts[accounts.arm == "B"].set_index(keys)
    merged = a[["fallback", "joint", "risk", "hit"]].join(
        b[["fallback", "joint", "risk", "hit"]], rsuffix="_B", how="inner"
    )
    merged["outcome"] = np.select(
        [merged.fallback & merged.fallback_B, merged.fallback, merged.fallback_B],
        ["both_fallback", "only_A_fallback", "only_B_fallback"],
        default="both_submitted",
    )
    for field in ("joint", "risk", "hit"):
        merged[field + "_pp"] = 100 * (merged[field + "_B"].astype(int) - merged[field].astype(int))
    group = (
        merged.groupby(["model", "outcome"])
        .agg(
            account_pairs=("joint", "size"),
            joint_delta_pp=("joint_pp", "mean"),
            risk_delta_pp=("risk_pp", "mean"),
            return_hit_delta_pp=("hit_pp", "mean"),
        )
        .reset_index()
    )
    group["pair_share_pct"] = (
        100 * group.account_pairs / group.groupby("model").account_pairs.transform("sum")
    )
    group.to_csv(HERE / "fallback_pairs.csv", index=False)


if __name__ == "__main__":
    main()
