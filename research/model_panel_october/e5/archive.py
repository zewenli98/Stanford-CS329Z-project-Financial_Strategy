"""Normalize previously frozen continuous manager portfolios and fund three execution fee paths."""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = ROOT / "research/rosina_main_study"
RUNS = ROOT / "tmp/rosina-optimization/research_runs"
NET = RUNS / "risk80/net50"
sys.path.insert(0, str(OLD / "native"))
import replay_orders as replay  # noqa: E402

MONTHS = ["2025-06", "2025-10", "2025-12", "2026-08", "2026-09", "2026-10"]
FREE = "native_free_cash_0bp"
FIXED = "matched_cash20_5bp"


def fixed_source(month):
    if month == "2026-10":
        return NET / "agentic_vs_rosina/rosina_native_exact.json"
    if month.startswith("2026"):
        return NET / "agentic_multimonth" / month / "rosina_native_exact.json"
    return (
        OLD
        / {
            "2025-06": "june_2025/local/manager/B.json",
            "2025-10": "october_2025/local/B.json",
            "2025-12": "december_2025/local/recovery/B.json",
        }[month]
    )


def orders_and_scores(report):
    records = []
    for profile in report["results"]:
        for d in profile["days"]:
            holdings = d["holdings"]
            w = [x["weight"] for x in holdings]
            records.append(
                dict(
                    date=d["session"],
                    user=profile["user"],
                    group=profile["group"],
                    symbols=[x["symbol"] for x in holdings],
                    fill_weights=w,
                    hhi=sum(v * v for v in w),
                    max_stock_weight=max(w, default=0),
                    holdings=len(w),
                    excess_return_target=profile["excess_return"],
                    range_allowance=profile["extra_volatility"],
                    fallback=bool(d["submission_fallback"]),
                    cash=d["cash_weight"],
                    turnover=d["turnover_one_way"],
                    portfolio_return=d["portfolio_return"],
                    portfolio_range=d["portfolio_range"],
                    risk_cap=d["volatility_cap"],
                    return_target=d["index_return"] + profile["excess_return"],
                    index_return=d["index_return"],
                    index_range=d["index_range"],
                    risk=d["volatility_hit"],
                    return_hit=d["return_hit"],
                    joint=d["both_hit"],
                )
            )
    return pl.DataFrame(records, infer_schema_length=None).sort("date", "user")


def main():
    prices = replay.market(pl.read_parquet(OLD / "low_range/market.parquet"))
    filing_dates = set(pl.read_parquet(OLD / "funnel/revised_panel.parquet")["date"])
    reference = pl.read_parquet(OLD / "native/profile_pairs.parquet")
    all_rows = []
    sources = [
        (m, "B", FREE, OLD / "native/local_runs" / (m + ".json")) for m in MONTHS if m != "2026-10"
    ]
    sources += [
        ("2026-10", a, FREE, RUNS / "october_22" / f"{a}_free.json") for a in ["A", "B0", "B"]
    ]
    sources += [(m, "B", FIXED, fixed_source(m)) for m in MONTHS]
    for month, arm, protocol, path in sources:
        report = json.loads(path.read_bytes())
        frame = orders_and_scores(report)
        funded = 5 if protocol == FIXED else 0
        hold = pl.col("fallback") if protocol == FREE else pl.lit(False)
        history = frame.with_columns(hold.alias("fallback_held"))
        seed = report["starting_baskets"][0]["symbols"]
        for fee in [0, 5, 10]:
            actual = replay.replay(prices, history, {}, seed, "ohlc4", fee, "b").sort(
                "date", "user"
            )
            assert actual.select("date", "user").equals(frame.select("date", "user"))
            if fee == funded:
                for f, col in [
                    ("portfolio_return", "b_ret"),
                    ("risk", "b_risk"),
                    ("return_hit", "b_return"),
                ]:
                    np.testing.assert_allclose(frame[f], actual[col], rtol=0, atol=3e-12)
            frame = frame.with_columns(actual["b_ret"].alias(f"return_{fee}bp"))
        if arm == "B":
            ref = reference.filter(
                (pl.col("protocol") == protocol) & pl.col("date").str.starts_with(month)
            ).sort("date", "user")
            assert ref.select("date", "user").equals(frame.select("date", "user"))
            np.testing.assert_array_equal(frame["joint"], ref["b_joint"])
        all_rows.append(
            frame.drop(
                "symbols", "fill_weights", "excess_return_target", "range_allowance"
            ).with_columns(
                pl.lit("archived_luna").alias("method"),
                pl.lit(arm).alias("signal"),
                pl.lit(protocol).alias("protocol"),
                pl.lit(month).alias("month"),
                pl.col("date").is_in(sorted(filing_dates)).alias("earnings_day"),
            )
        )
    result = pl.concat(all_rows)
    result.write_parquet(HERE / "archived_accounts.parquet", compression="zstd")
    print(result.height, "account paths independently verified")


if __name__ == "__main__":
    main()
