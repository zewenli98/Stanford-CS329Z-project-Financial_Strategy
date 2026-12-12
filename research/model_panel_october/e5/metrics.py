"""Path, downside-severity and regime diagnostics on frozen, matched account panels."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

HERE = Path(__file__).resolve().parent
PANEL = HERE.parent
ROOT = HERE.parents[2]
OLD = ROOT / "research/rosina_main_study"
KEY = ["method", "signal", "protocol", "replicate", "month"]
COLS = [
    "date",
    "user",
    "group",
    "risk",
    "return_hit",
    "joint",
    "portfolio_return",
    "portfolio_range",
    "return_target",
    "risk_cap",
    "cash",
    "turnover",
    "hhi",
    "return_0bp",
    "return_5bp",
    "return_10bp",
    "index_range",
    "index_return",
    "earnings_day",
    "method",
    "signal",
    "protocol",
    "month",
    "fallback",
    "replicate",
]


def frame(path):
    source = pl.read_parquet(path)
    if "fallback" not in source.columns:
        source = source.with_columns(pl.lit(None, dtype=pl.Boolean).alias("fallback"))
    if "replicate" not in source.columns:
        source = source.with_columns(
            pl.lit("archive" if path.name.startswith("archived") else "rule").alias("replicate")
        )
    return source.select(COLS).with_columns(pl.col("replicate", "date", "month").cast(pl.String))


def path_metrics(x):
    # All accounts start a month at the same NAV. Average their cumulative wealth,
    # so accounts that grow faster have their proper weight later in the month.
    wealth = []
    for col in ["portfolio_return", "return_0bp", "return_5bp", "return_10bp"]:
        wide = x.pivot(index="date", columns="user", values=col).sort_index()
        assert not wide.isna().any().any()
        wealth.append(np.r_[1.0, (1 + wide).cumprod().mean(axis=1).to_numpy()])
    nav = wealth[0]
    r = nav[1:] / nav[:-1] - 1
    vol = r.std(ddof=1)
    downside = np.sqrt(np.mean(np.minimum(r, 0) ** 2))
    dd = 1 - min(nav / np.maximum.accumulate(nav))
    growth = nav[-1] ** (252 / len(r)) - 1
    return dict(
        sessions=len(r),
        users=x.user.nunique(),
        account_days=len(x),
        monthly_pct=100 * (nav[-1] - 1),
        vol_ann_pct=100 * np.sqrt(252) * vol,
        sharpe=np.sqrt(252) * r.mean() / vol if vol > 1e-14 else np.nan,
        sortino=np.sqrt(252) * r.mean() / downside if downside > 1e-14 else np.nan,
        max_drawdown_pct=100 * dd,
        calmar=growth / dd if dd > 1e-14 else np.nan,
        fee_drag_5bp_pp=100 * (wealth[1][-1] - wealth[2][-1]),
        fee_drag_10bp_pp=100 * (wealth[1][-1] - wealth[3][-1]),
    )


def grouped_targets(f, groups):
    return (
        f.groupby(groups, observed=True, sort=False)
        .agg(
            account_days=("user", "size"),
            dates=("date", "nunique"),
            joint_pct=("joint", "mean"),
            risk_pct=("risk", "mean"),
            ret_hit_pct=("return_hit", "mean"),
            breached_by_pp=("overshoot", "mean"),
            missed_return_by_pp=("shortfall", "mean"),
            cash_pct=("cash", "mean"),
            one_way_turnover_pct=("turnover", "mean"),
            equity_hhi=("hhi", "mean"),
            fallback_pct=("fallback", "mean"),
        )
        .reset_index()
    )


def main():
    paths = [HERE / "archived_accounts.parquet", PANEL / "e2/account_days.parquet"]
    if (HERE / "e1_accounts.parquet").is_file():
        paths.append(HERE / "e1_accounts.parquet")
    inputs = [frame(path) for path in paths]
    rows_by_input = {path.relative_to(PANEL).as_posix(): rows.height
                     for path, rows in zip(paths, inputs, strict=True)}
    f = pd.DataFrame(pl.concat(inputs, how="vertical_relaxed").to_dict(as_series=False))
    del inputs
    assert not f.duplicated([*KEY, "date", "user"]).any()
    assert np.array_equal(f.joint, f.risk & f.return_hit)
    np.testing.assert_array_equal(f.risk, (f.portfolio_range <= f.risk_cap + 1e-12))
    miss = f.return_target - f.portfolio_return
    assert np.max(np.where(f.return_hit, miss, -miss)) < 1e-11
    f["overshoot"] = (100 * (f.portfolio_range - f.risk_cap)).where(~f.risk)
    f["shortfall"] = (100 * miss).where(~f.return_hit)
    f["fallback"] = pd.to_numeric(f.fallback, errors="coerce").astype(float)
    splits = json.loads((ROOT / "data/2023-11-01_2026-10-30/splits.json").read_bytes())
    hist = pl.read_parquet(OLD / "low_range/market.parquet").filter(
        (pl.col("symbol") == "^GSPC")
        & pl.col("session").cast(pl.String).is_in(splits["train_sessions"])
    )
    cuts = np.quantile(hist["width"].to_numpy(), [1 / 3, 2 / 3])
    f["index_range_band"] = np.select(
        [f.index_range <= cuts[0], f.index_range <= cuts[1]], ["low", "mid"], default="high"
    )
    f["index_direction"] = np.where(f.index_return >= 0, "nonnegative", "down")
    stats = []
    for labels, part in f.groupby(KEY, sort=True):
        stats.append(dict(zip(KEY, labels, strict=True), **path_metrics(part)))
    path_stats = pd.DataFrame(stats)
    slices = []
    for group in [None, "group", "earnings_day", "index_direction", "index_range_band"]:
        g = grouped_targets(f, KEY + ([group] if group else []))
        g["slice_type"] = group or "all"
        g["slice_value"] = g.pop(group).astype(str) if group else "all"
        slices.append(g)
    g = pd.concat(slices, ignore_index=True)
    for c in [
        "joint_pct",
        "risk_pct",
        "ret_hit_pct",
        "cash_pct",
        "one_way_turnover_pct",
        "fallback_pct",
    ]:
        g[c] = g[c].astype(float) * 100
    g.to_csv(HERE / "monthly_slices.csv", index=False)
    main = path_stats.merge(
        g[g.slice_type == "all"].drop(
            columns=["account_days", "dates", "slice_type", "slice_value"]
        ),
        on=KEY,
        validate="1:1",
    )
    main.to_csv(HERE / "monthly_metrics.csv", index=False)
    combined = []
    six = ["2025-06", "2025-10", "2025-12", "2026-08", "2026-09", "2026-10"]
    for label, group in [("six_selected", f[f.month.isin(six)]), ("all_available", f)]:
        metrics = grouped_targets(group, [k for k in KEY if k != "month"])
        for c in [
            "joint_pct",
            "risk_pct",
            "ret_hit_pct",
            "cash_pct",
            "one_way_turnover_pct",
            "fallback_pct",
        ]:
            metrics[c] = metrics[c].astype(float) * 100
        metrics["period"] = label
        combined.append(metrics)
    pd.concat(combined, ignore_index=True).to_csv(HERE / "pooled_targets.csv", index=False)
    wins = []
    managers = f[f.signal.isin(["A", "B"])]
    for key, part in managers.groupby(["method", "protocol", "replicate", "month"]):
        if set(part.signal) != {"A", "B"}:
            continue
        users = part.groupby(["user", "signal"]).joint.mean().unstack()
        delta = users["B"] - users["A"]
        wins.append(
            dict(
                zip(["method", "protocol", "replicate", "month"], key, strict=True),
                users=len(users),
                improved=int((delta > 0).sum()),
                equal=int((delta == 0).sum()),
                worse=int((delta < 0).sum()),
            )
        )
    pd.DataFrame(wins).to_csv(HERE / "user_wins.csv", index=False)
    (HERE / "audit.json").write_text(
        json.dumps(
            dict(
                rows=len(f),
                rows_by_input=rows_by_input,
                months=int(f.month.nunique()),
                monthly_paths=len(main),
                grouped_monthly_rows=len(g),
                regime_cutoffs=list(cuts),
                primary_prices="OHLC4",
                conditional_miss_definitions=(
                    "Mean given corresponding breach/miss; missing when zero breaches"
                ),
                annualization=(
                    "252 trading days, zero hurdle and risk-free rate, "
                    "monthly equal-start capital NAV"
                ),
                noncontiguous=(
                    "Drawdowns reset within each calendar month; never splice noncontiguous months"
                ),
            ),
            indent=2,
        )
    )
    print(len(f), "account decisions;", len(main), "monthly paths", len(g), "slices")


if __name__ == "__main__":
    main()
