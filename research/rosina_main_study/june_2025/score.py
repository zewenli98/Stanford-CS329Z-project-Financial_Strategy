"""Verify funded ledgers and export per-user model outcomes for the monthly comparison."""

import hashlib
import json
import sqlite3

import numpy as np
import polars as pl
from experiment import CAP, HERE, LEDGER, LOCAL, configure, plan


def billing():
    with sqlite3.connect(LEDGER.resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute("""
            SELECT status, count(*), coalesce(sum(charged_nanos),0),
                coalesce(sum(CASE WHEN charged_nanos IS NULL THEN reserved_nanos ELSE 0 END),0)
            FROM attempts GROUP BY status ORDER BY status""").fetchall()
    paid, unknown = sum(r[2] for r in rows) / 1e9, sum(r[3] for r in rows) / 1e9
    assert paid + unknown <= CAP
    return {
        "hard_cap_usd": CAP,
        "charged_usd": paid,
        "unresolved_held_usd": unknown,
        "attempts_by_status": {k: n for k, n, _, _ in rows},
    }


def main():
    configure()
    from run_llm_portfolio_days import user_grid
    from run_multimonth_native_portfolio import export

    report = LOCAL / "manager/B.json"
    month = plan()["month"]
    summary = export(report, month)
    ledger = json.loads(report.read_bytes())
    rows = sorted(ledger["strategy_account_days"], key=lambda r: (r["session"], r["user"]))
    orders = [
        (r["session"], r["user"], symbol, weight)
        for r in rows
        for symbol, weight in sorted(r["fill_stock_weights"].items())
    ]
    pl.DataFrame(orders, schema=["date", "user", "symbol", "weight"], orient="row").write_parquet(
        HERE / "filled_weights.parquet"
    )
    model = pl.from_dicts(
        [
            {
                k: r[c]
                for k, c in (
                    ("date", "session"),
                    ("user", "user"),
                    ("risk", "volatility_hit"),
                    ("hit5", "return_hit"),
                    ("joint5", "both_hit"),
                    ("ret5", "portfolio_return"),
                )
            }
            | {"turn5": r["turnover_one_way"], "range": r["portfolio_range"]}
            for r in rows
        ]
    )
    model.write_parquet(HERE / "rosina_B.parquet")
    low = HERE.parent / "low_range"
    dates = plan()["sessions"]
    std = (
        pl.read_parquet(low / "daily.parquet")
        .filter(
            pl.col("month") == month,
            pl.col("fill") == "ohlc4",
            pl.col("bp") == 5,
            pl.col("arm") == "range120_k2",
        )
        .sort("date")
    )
    index = (
        pl.read_parquet(low / "market.parquet")
        .filter(pl.col("symbol") == "^GSPC")
        .select(
            pl.col("session").cast(pl.String).alias("date"), pl.col("width").alias("index_width")
        )
    )
    std = std.join(index, on="date", validate="1:1")
    assert std["date"].to_list() == dates
    users = sorted(user_grid(), key=lambda u: u["user"])
    assert model.select("date", "user").rows() == [(d, u["user"]) for d in dates for u in users]
    base_rows = []
    for d in std.iter_rows(named=True):
        for u in users:
            risk = d["width"] <= max(0.0, d["index_width"] + u["extra_volatility"]) + 1e-12
            hit = d["net_return"] - d["index_return"] >= u["excess_return"]
            base_rows.append(
                {
                    "date": d["date"],
                    "user": u["user"],
                    "risk": risk,
                    "hit5": hit,
                    "joint5": risk and hit,
                    "ret5": d["net_return"],
                }
            )
    base = pl.from_dicts(base_rows)
    base.write_parquet(HERE / "low120.parquet")
    for k, v in (("risk", "risk_hits"), ("hit5", "return_hits"), ("joint5", "joint_hits")):
        np.testing.assert_array_equal(
            base.group_by("date").agg(pl.col(k).sum()).sort("date")[k], std[v]
        )
    results = {}
    for name, df in (("rosina_B", model), ("low120", base)):
        results[name] = {
            "account_days": df.height,
            **{f: int(df[f].sum()) for f in ("risk", "hit5", "joint5")},
            "mean_monthly_net_return": df.group_by("user")
            .agg(((1 + pl.col("ret5")).product() - 1).alias("ret5"))["ret5"]
            .mean(),
        }
    n = len(dates)
    starts = np.random.default_rng(329).integers(n, size=(10000, (n + 4) // 5))
    draw = ((starts[:, :, None] + np.arange(5)) % n).reshape(10000, -1)[:, :n]
    effects = {}
    for col in ("risk", "hit5", "joint5"):
        days = (
            (model[col].cast(pl.Int8) - base[col].cast(pl.Int8))
            .to_numpy()
            .reshape(n, 50)
            .mean(axis=1)
        )
        delta = 100 * days.mean()
        ci = 100 * np.quantile(days[draw].mean(axis=1), [0.025, 0.975])
        effects[col] = {
            "rosina_minus_low120_pp": delta,
            "five_session_circular_block_95pct": ci.tolist(),
        }
    data = {
        "month": month,
        "dates": dates,
        "profiles": 50,
        "summary": results,
        "paired": effects,
        "replayed_to_tolerance": 1e-12,
        "source_cost": billing(),
        "missing_submission_holds": ledger["october_summary"]["missing_submission_holds"],
        "stock_orders_sha256": hashlib.sha256(
            (report.parent / "rosina_orders.jsonl").read_bytes()
        ).hexdigest(),
        "monthly_ledger_sha256": hashlib.sha256(
            (HERE / "rosina_B.parquet").read_bytes()
        ).hexdigest(),
    }
    assert summary["risk_hits"] == results["rosina_B"]["risk"]
    (HERE / "comparison.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(data["summary"]), json.dumps(data["source_cost"]), flush=True)


if __name__ == "__main__":
    main()
