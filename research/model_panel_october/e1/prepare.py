"""Validate both native paths and replay their unchanged orders at 0, 5 and 10 bp."""

import csv
import json
import pickle
import sys

import numpy as np
import polars as pl
from design import HERE, ROOT, SNAP, sha

sys.path.insert(0, str(ROOT / "research/rosina_main_study/native"))
from replay_orders import market, replay

D = json.loads((HERE / "design.json").read_bytes())
F = ROOT / "research/rosina_main_study/low_range/market.parquet"
ARM = {"llm_history_only": "A", "llm_with_range": "B"}


def summarize_prefixes():
    records = []
    for path in sorted((HERE / "local/full").glob("*/*/native.checkpoint.pkl")):
        if (path.parent / "native.json").exists():
            continue
        # Checkpoints are pickles written locally by this exact native runner.
        try:
            checkpoint = pickle.loads(path.read_bytes())
        except FileNotFoundError:
            if (path.parent / "native.json").exists():
                continue
            raise
        lookup = {}
        for row in checkpoint["comparison_rows"]:
            key = row["session"], ARM[row["strategy"]]
            lookup.setdefault(key, []).append(row)
        for (day, arm), values in sorted(lookup.items()):
            assert len(values) == 50 and {x["user"] for x in values} == set(range(1, 51))
            records.append(
                dict(
                    model=path.parents[1].name,
                    replicate_id=int(path.parent.name),
                    date=day,
                    arm=arm,
                    account_days=50,
                    risk=np.mean([x["volatility_hit"] for x in values]),
                    return_hit=np.mean([x["return_hit"] for x in values]),
                    joint=np.mean([x["both_hit"] for x in values]),
                    cash=np.mean([x["cash_weight"] for x in values]),
                    fallback=np.mean([x["submission_fallback"] for x in values]),
                )
            )
    if records:
        pl.DataFrame(records).write_csv(HERE / "incomplete_daily.csv")


def collect():
    assert sha(HERE / "watchlist.csv") == D["watchlist_sha256"]
    assert sha(SNAP / "rebuilt_forecasts.csv") == D["source_sha256"]
    prices = market(pl.read_parquet(F))
    frozen = {
        (r["target_session"], r["symbol"]): float(r["predicted_range"])
        for r in csv.DictReader((SNAP / "rebuilt_forecasts.csv").open(encoding="utf-8-sig"))
    }
    dates = D["dates"]
    manifest = json.loads((SNAP / "manifest.json").read_bytes())["dates"]
    groups = []
    weights = []
    checks = {}
    procedure = []
    for path in sorted((HERE / "local/full").glob("*/*/native.json")):
        model, replicate_id = path.parents[1].name, int(path.parent.name)
        j = json.loads(path.read_bytes())
        assert (
            j["max_position_weight"] == 0.4 and j["seed"] == 329 and j["transaction_cost_rate"] == 0
        )
        assert j["model"] == D["models"][model]["slug"] and j["arms"] == list(ARM)
        assert j["days"] == 22 and j["target_profiles"] == 50 and j["starting_portfolios"] == 1
        seed = j["starting_baskets"][0]["symbols"]
        assert seed == [
            "company_0059",
            "company_0064",
            "company_0092",
            "company_0033",
            "company_0048",
        ]
        profiles = {p["user"]: p for p in j["results"]}
        native = {
            (r["session"], r["user"], ARM[r["strategy"]]): r for r in j["strategy_account_days"]
        }
        assert len(native) == 2200
        books = []
        arms = []
        for date in dates:
            idx = prices[1].index(date)
            prior20 = prices[2]["width"][idx - 20 : idx, -1].mean()
            prior60 = prices[2]["width"][idx - 60 : idx, -1].mean()
            saved = json.loads((path.parent / (date + ".json")).read_bytes())
            assert len(saved) == 100
            for b in saved:
                arm, uid = b["arm"], b["user"]
                assert b["date"] == date
                w = b["weights"]
                r = native[(date, uid, arm)]
                p = profiles[uid]
                equity = sum(w.values())
                fall = r["submission_fallback"]
                assert abs(1 - equity - r["cash_weight"]) < 1e-10
                if not fall:
                    assert len(w) <= 5 and max(w.values(), default=0) <= 0.4000000001
                predicted = sum(v * frozen[date, k] for k, v in w.items())
                cap20 = max(0, prior20 + p["extra_volatility"])
                cap60 = max(0, prior60 + p["extra_volatility"])
                np.testing.assert_allclose(cap60, b["estimated_cap"], rtol=0, atol=2e-12)
                book = dict(
                    date=date,
                    user=uid,
                    arm=arm,
                    symbols=list(w),
                    fill_weights=list(w.values()),
                    fallback_held=fall,
                    excess_return_target=p["excess_return"],
                    range_allowance=p["extra_volatility"],
                )
                books.append(book)
                records = dict(
                    date=date,
                    user=uid,
                    group=p["group"],
                    arm=arm,
                    risk=r["volatility_hit"],
                    hit=r["return_hit"],
                    joint=r["both_hit"],
                    ret=r["portfolio_return"],
                    width=r["portfolio_range"],
                    cap=b["cap"],
                    index_return=b["index_return"],
                    index_range=b["index_range"],
                    return_target=b["index_return"] + p["excess_return"],
                    excess_return_target=p["excess_return"],
                    range_allowance=p["extra_volatility"],
                    cash=r["cash_weight"],
                    turn=r["turnover_one_way"],
                    hhi=sum(v * v for v in w.values()),
                    hhi_with_cash=sum(v * v for v in w.values()) + r["cash_weight"] ** 2,
                    names=len(w),
                    fallback=fall,
                    forecast_range=predicted,
                    forecast_cap=cap20,
                    forecast_over_cap=predicted > cap20 + 1e-12,
                    native_forecast_cap=cap60,
                    native_forecast_over_cap=predicted > cap60 + 1e-12,
                    trigger=bool(manifest[date]["original_research_triggered"]),
                )
                np.testing.assert_allclose(
                    b["nav"] / b["start_nav"] - 1, records["ret"], rtol=0, atol=2e-12
                )
                arms.append(records)
        batch = pl.DataFrame(arms).sort("arm", "date", "user")
        ords = pl.DataFrame(
            books,
            schema_overrides={"symbols": pl.List(pl.String), "fill_weights": pl.List(pl.Float64)},
        ).sort("arm", "date", "user")
        assert batch.select("arm", "date", "user").n_unique() == 2200
        for arm in ("A", "B"):
            f = batch.filter(pl.col("arm") == arm)
            h = ords.filter(pl.col("arm") == arm)
            for fee in (0, 5, 10):
                g = replay(prices, h, {}, seed, "ohlc4", fee, "b").sort("date", "user")
                assert g.select("date", "user").equals(f.select("date", "user"))
                if fee == 0:
                    for c, ref in (
                        ("b_ret", "ret"),
                        ("b_risk", "risk"),
                        ("b_return", "hit"),
                        ("b_joint", "joint"),
                    ):
                        np.testing.assert_allclose(g[c], f[ref], atol=2e-12, rtol=0)
                f = f.with_columns(
                    [
                        g["b_" + k].alias(n + str(fee))
                        for k, n in (
                            ("ret", "ret"),
                            ("joint", "joint"),
                            ("return", "hit"),
                            ("stock_traded", "traded"),
                        )
                    ]
                )
            f = f.with_columns(
                pl.lit(model).alias("model"), pl.lit(replicate_id).alias("replicate_id")
            )
            groups.append(f)
        weights.append(
            ords.with_columns(
                pl.lit(model).alias("model"), pl.lit(replicate_id).alias("replicate_id")
            )
        )
        checks[f"{model}/{replicate_id}"] = dict(
            native_sha256=sha(path),
            dates=22,
            profiles=50,
            profile_arm_days=2200,
            zero_fee_order_replay="all daily returns and all three flags verified",
        )
        procedure.extend(
            dict(model=model, replicate_id=replicate_id, reported_arm="native_B", **r)
            for r in j["procedure"]["benchmarks"]
        )
    if not groups:
        return
    accounts = pl.concat(groups).sort("model", "replicate_id", "date", "user", "arm")
    for name, frame in (("account_days.parquet", accounts), ("orders.parquet", pl.concat(weights))):
        temp = HERE / (name + ".pending")
        frame.write_parquet(temp)
        temp.replace(HERE / name)
    temp = HERE / "account_days.csv.pending"
    accounts.write_csv(temp)
    temp.replace(HERE / "account_days.csv")
    pl.DataFrame(procedure).write_csv(HERE / "native_procedure.csv")
    audit = dict(
        design_sha256=sha(HERE / "design.json"),
        stock_panel_sha256=sha(F),
        cases=checks,
        account_days_sha256=sha(HERE / "account_days.parquet"),
        orders_sha256=sha(HERE / "orders.parquet"),
    )
    temp = HERE / "audit.json.pending"
    temp.write_text(json.dumps(audit, indent=2), encoding="utf8")
    temp.replace(HERE / "audit.json")
    summarize_prefixes()


if __name__ == "__main__":
    collect()
