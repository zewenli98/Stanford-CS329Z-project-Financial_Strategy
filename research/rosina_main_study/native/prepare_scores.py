"""Validate frozen native books and export compact dated profile pairs for offline scoring."""

import argparse
import json
import sqlite3
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
from run_native import (
    ADDITIONAL,
    ARCHIVE,
    COMMIT,
    HERE,
    NET,
    PRICE,
    ROOT,
    RUNS,
    fingerprint,
    source,
)

MONTHS = ("2026-08", "2026-09", "2026-10")
MULTI = NET / "agentic_multimonth"
FIVE = "matched_cash20_5bp"
ZERO = "native_free_cash_0bp"


def checks(frame):
    frame = frame.sort("date", "user")
    assert len(frame) > 0 and frame.select("date", "user").n_unique() == len(frame)
    for _, block in frame.group_by("date"):
        assert sorted(block["user"].to_list()) == list(range(1, 51))
    return frame


def metric_rows(records, arm):
    return checks(
        pl.DataFrame(
            [
                {
                    "date": r["session"],
                    "user": r["user"],
                    "group": r["user_group"],
                    arm + "_risk": bool(r["volatility_hit"]),
                    arm + "_return": bool(r["return_hit"]),
                    arm + "_joint": bool(r["both_hit"]),
                    arm + "_ret": float(r["portfolio_return"]),
                    arm + "_cash": float(r["cash_weight"]),
                    arm + "_turn": float(r["turnover_one_way"]),
                    arm + "_width": float(r["portfolio_range"]),
                    arm + "_cap": float(r["portfolio_range"] + r["range_gap"]),
                }
                for r in records
            ]
        )
    )


def archived_arm(path, arm, fee):
    frame = checks(
        pl.read_parquet(path).select(
            "date",
            "user",
            "group",
            pl.col("risk").alias(arm + "_risk"),
            pl.col(f"hit{fee}").alias(arm + "_return"),
            pl.col(f"joint{fee}").alias(arm + "_joint"),
            pl.col(f"ret{fee}").alias(arm + "_ret"),
            pl.lit(0.2).alias(arm + "_cash"),
            pl.col(f"turn{fee}").alias(arm + "_turn"),
            pl.col("range").alias(arm + "_width"),
        )
    )
    return frame


def join(left, right, protocol):
    key = ["date", "user", "group"]
    assert left.select(key).equals(right.select(key)), "account identifiers or calendar differ"
    if "two_cap" in right.columns:
        np.testing.assert_allclose(left["b_cap"], right["two_cap"], atol=1e-12, rtol=0)
        right = right.drop("two_cap")
    return left.join(right, on=key, validate="1:1").with_columns(pl.lit(protocol).alias("protocol"))


def read_orders():
    original = NET / "local_orders.jsonl"
    table = {}
    for line in original.read_bytes().splitlines():
        r = json.loads(line)
        if r["strategy"] != "mean120":
            continue
        weights = r["weights"]
        assert sorted(weights.values()) == [0.4, 0.4]
        assert weights == table.setdefault(r["date"], weights)
    return table


def audit_native(report, seed, names, sessions, indices, close, fills, widths, users):
    """Price the reported fills from the common basket without using the native score function."""
    uid = {p["user"]: p for p in users}
    columns = {s: j for j, s in enumerate(names)}
    for profile in report["results"]:
        user = uid[profile["user"]]
        shares = np.array([seed["shares"].get(s, 0.0) for s in names])
        cash = float(seed["cash"])
        days = profile["days"]
        assert [d["session"] for d in days] == sessions
        for j, (i, row) in enumerate(zip(indices, days, strict=True)):
            old = shares != 0
            start = cash + shares[old] @ close[i - 1, :-1][old]
            available = cash + shares[old] @ fills[j, old]
            holdings = row["holdings"]
            held = [columns[h["symbol"]] for h in holdings]
            weights = np.array([h["weight"] for h in holdings], dtype=float)
            shares = np.zeros(len(names))
            shares[held] = available * weights / fills[j, held]
            cash = available * (1 - weights.sum())
            nav = cash + shares[held] @ close[i, held]
            width = weights @ widths[i, held]
            ret = nav / start - 1
            index_ret = close[i, -1] / close[i - 1, -1] - 1
            cap = max(0, widths[i, -1] + user["extra_volatility"])
            return_hit = ret - index_ret >= user["excess_return"]
            risk_hit = width <= cap + 1e-12
            np.testing.assert_allclose(
                [start, available, nav, ret, width, cap],
                [
                    row[k]
                    for k in (
                        "starting_nav",
                        "execution_nav",
                        "closing_nav",
                        "portfolio_return",
                        "portfolio_range",
                        "volatility_cap",
                    )
                ],
                rtol=2e-12,
                atol=2e-12,
            )
            assert (return_hit, risk_hit, return_hit and risk_hit) == (
                row["return_hit"],
                row["volatility_hit"],
                row["both_hit"],
            )


def benchmark(report, native_frame, days, rebalance, orders):
    from financial_strategy.portfolio.paired import execute_open
    from financial_strategy.portfolio.procedure import company_aliases

    users = days.user_grid()
    names = sorted(days.pool_symbols())
    index = "^GSPC"
    aliases = {alias: sym for sym, alias in company_aliases(names).items()}
    basket = [aliases[x] for x in report["starting_baskets"][0]["symbols"]]
    panels = days._load_bars(set(names))
    dates = panels["close"]["session"].to_list()
    names_and_index = names + [index]
    raw = {key: value.select(names_and_index).to_numpy() for key, value in panels.items()}
    session_dates = sorted(native_frame["date"].unique())
    ds = [i for i, d in enumerate(dates) if d.isoformat() in session_dates]
    assert ds == list(range(ds[0], ds[0] + len(session_dates)))
    close = raw["close"]
    high, low = raw["high"], raw["low"]
    widths = (high - low) / low
    fills = rebalance._fill_prices(names, dates[ds[0] : ds[-1] + 1], close[ds, :-1], "ohlc4")
    initial = rebalance._initial_state(basket, names, close[ds[0] - 1], 100_000)
    if report["transaction_cost_rate"] == 0:
        audit_native(report, initial, names, session_dates, ds, close, fills, widths, users)
    states = {u["user"]: initial for u in users}
    output = []
    for j, i in enumerate(ds):
        prev, fill, mark, width = [
            dict(zip(names, x, strict=True))
            for x in (close[i - 1, :-1], fills[j], close[i, :-1], widths[i, :-1])
        ]
        session = dates[i].isoformat()
        target = orders[session]
        # Check directly from adjusted session bars, without looking at session i.
        avg = np.nanmean(widths[i - 120 : i, :-1], axis=0)
        ok = np.isfinite(widths[i - 60 : i, :-1]).all(axis=0)
        best = np.argsort(np.where(ok, avg, np.inf), kind="stable")[:2]
        assert set(target) == {names[k] for k in best}, f"frozen selection differs on {session}"
        for u in users:
            uid = u["user"]
            states[uid], _, record = execute_open(
                states[uid],
                target,
                prev,
                fill,
                mark,
                width,
                close[i, -1] / close[i - 1, -1] - 1,
                widths[i, -1],
                u,
            )
            output.append(dict(record, user=uid, user_group=u["group"], session=session))
    return metric_rows(output, "two")


def same_metrics(left, right, arm):
    assert left.select("date", "user", "group").equals(right.select("date", "user", "group"))
    for col in ("risk", "return", "joint", "ret", "turn", "cash", "width"):
        name = arm + "_" + col
        np.testing.assert_allclose(
            left[name].to_numpy(), right[name].to_numpy(), atol=2e-12, rtol=0
        )


def funded_control(native, zero, month, users, passive_file):
    passive = pl.read_parquet(passive_file).filter(
        (pl.col("fill") == "ohlc4") & (pl.col("month") == month) & (pl.col("arm") == "range120_k2")
    )
    for (day,), x in zero.group_by("date"):
        r = passive.filter((pl.col("bp") == 0) & (pl.col("date") == day)).row(0, named=True)
        for field, kind in (
            ("return", "return_hits"),
            ("joint", "joint_hits"),
            ("risk", "risk_hits"),
        ):
            assert x["two_" + field].sum() == r[kind]
        np.testing.assert_allclose(x["two_ret"].to_numpy(), r["net_return"], atol=2e-12, rtol=0)
    targets = {u["user"]: u["excess_return"] for u in users}
    output = []
    for (date,), x in native.group_by("date"):
        r = passive.filter((pl.col("bp") == 5) & (pl.col("date") == date)).row(0, named=True)
        users_hit = []
        for row in x.iter_rows(named=True):
            risk = r["width"] <= row["b_cap"] + 1e-12
            hit = r["net_return"] - r["index_return"] >= targets[row["user"]]
            users_hit.append(
                dict(
                    date=date,
                    user=row["user"],
                    group=row["group"],
                    two_risk=risk,
                    two_return=hit,
                    two_joint=hit and risk,
                    two_ret=r["net_return"],
                    two_cash=0.2,
                    two_turn=r["one_way_turnover"],
                    two_width=r["width"],
                )
            )
        for field, key in (
            ("two_risk", "risk_hits"),
            ("two_return", "return_hits"),
            ("two_joint", "joint_hits"),
        ):
            assert sum(u[field] for u in users_hit) == r[key]
        output.extend(users_hit)
    return checks(pl.DataFrame(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Produce a provisional table while the registered model runs finish",
    )
    provisional = parser.parse_args().allow_incomplete
    provenance = {}

    def track(path):
        provenance[str(path.relative_to(ROOT))] = fingerprint(path)
        return path

    sections = []
    free_weights = []
    with tempfile.TemporaryDirectory() as tmp:
        days, rebalance = source(Path(tmp))
        orders = read_orders()
        track(PRICE)
        track(NET / "local_orders.jsonl")
        track(ARCHIVE / "data/2023-11-01_2026-10-30/market/daily_bars.parquet")
        track(ARCHIVE / "data/2023-11-01_2026-10-30/universe/sp100_symbols.json")
        for tool in ("paired_portfolio_client.py", "research_openrouter.py"):
            track(ARCHIVE / "scripts" / tool)
        for month in MONTHS:
            if month == "2026-10":
                folder = NET / "agentic_vs_rosina"
                low_path = folder / "mean120_ohlc4.parquet"
                b_path = folder / "rosina_live_exact_ohlc4.parquet"
            else:
                folder = MULTI / month
                low_path = MULTI / "scores" / month / "mean120/ohlc4.parquet"
                b_path = MULTI / "scores" / month / "rosina_live_exact/ohlc4.parquet"
            report = json.loads(track(folder / "rosina_native_exact.json").read_bytes())
            assert report["cash_rule"] == "exact20" and report["transaction_cost_rate"] == 0.0005
            native = metric_rows(report["strategy_account_days"], "b")
            same_metrics(native, archived_arm(track(b_path), "b", 5), "b")
            low = archived_arm(track(low_path), "two", 5)
            independent = benchmark(report, native, days, rebalance, orders)
            same_metrics(independent, archived_arm(low_path, "two", 0), "two")
            sections.append(join(native, low, FIVE))
        for month, folder in ADDITIONAL.items():
            experiment = HERE.parent / folder
            report_dir = {
                "2025-06": "local/manager",
                "2025-12": "local/recovery",
                "2025-10": "local",
            }[month]
            path = experiment / report_dir / "B.json"
            receipt = experiment / "rosina_B.parquet"
            if not path.exists() or not receipt.exists():
                if provisional:
                    continue
                raise FileNotFoundError(
                    f"Missing complete fixed-cash B report or receipt in {experiment}"
                )
            report = json.loads(track(path).read_bytes())
            assert report["transaction_cost_rate"] == 0.0005 and report["cash_rule"] == "exact20"
            native = metric_rows(report["strategy_account_days"], "b")
            np.testing.assert_allclose(native["b_cash"], 0.2, atol=1e-12, rtol=0)
            rows = pl.read_parquet(track(receipt)).sort("date", "user")
            assert native.select("date", "user").equals(rows.select("date", "user"))
            for native_col, checked in (
                ("b_risk", "risk"),
                ("b_return", "hit5"),
                ("b_joint", "joint5"),
                ("b_ret", "ret5"),
            ):
                np.testing.assert_allclose(native[native_col], rows[checked], atol=2e-12, rtol=0)
            low_zero = benchmark(report, native, days, rebalance, orders)
            passive = track(HERE.parent / "low_range/daily.parquet")
            sections.append(
                join(
                    native, funded_control(native, low_zero, month, days.user_grid(), passive), FIVE
                )
            )
        candidates = {
            m: HERE / "local_runs" / (m + ".json")
            for m in (*ADDITIONAL, "2026-06", "2026-08", "2026-09")
        }
        candidates["2026-10"] = RUNS / "october_22/B_free.json"
        fallbacks = {}
        native_runs = {}
        for month, path in candidates.items():
            if not path.exists():
                if provisional:
                    continue
                raise FileNotFoundError(f"Missing complete native free-cash B report: {path}")
            report = json.loads(track(path).read_bytes())
            assert report["transaction_cost_rate"] == 0 and report["starting_portfolios"] == 1
            assert report["arms"] == ["llm_with_range"] and report["target_profiles"] == 50
            records = report["strategy_account_days"]
            for profile in report["results"]:
                for record in profile["days"]:
                    free_weights.append(
                        {
                            "date": record["session"],
                            "user": profile["user"],
                            "symbols": [h["symbol"] for h in record["holdings"]],
                            "fill_weights": [h["weight"] for h in record["holdings"]],
                            "fallback_held": record["submission_fallback"],
                            "excess_return_target": profile["excess_return"],
                            "range_allowance": profile["extra_volatility"],
                        }
                    )
            native = metric_rows(records, "b")
            if month != "2026-10":
                calendar_path = HERE / "inputs" / month / "plan.json"
                plan = json.loads(track(calendar_path).read_bytes())
                assert sorted(native["date"].unique()) == plan["dates"]
                assert len(native) == len(plan["dates"]) * 50
            benchmark_rows = benchmark(report, native, days, rebalance, orders)
            fallbacks[month] = sum(r["submission_fallback"] for r in records)
            for older in (HERE / "local_runs").glob(month + "-through-*.json"):
                old_rows = json.loads(track(older).read_bytes())["strategy_account_days"]
                old_native = metric_rows(old_rows, "b")
                overlap = native.filter(pl.col("date").is_in(old_native["date"].unique().to_list()))
                same_metrics(old_native, overlap, "b")
            native_runs[month] = {
                "portfolio_model": report["model"],
                "archived_portfolio_or_live": "archived rerun" if month == "2026-10" else "new run",
                "reported_model_usd": report["portfolio_model_cost"],
                "first_session": native["date"].min(),
                "last_session": native["date"].max(),
                "sessions": native["date"].n_unique(),
                "profiles": native["user"].n_unique(),
                "initial_seed_basket": report["starting_baskets"],
            }
            for uid, block in native.group_by("user"):
                expected = sorted(
                    [r for r in records if r["user"] == uid[0]], key=lambda r: r["session"]
                )
                actual = 100_000 * np.cumprod(1 + block.sort("date")["b_ret"].to_numpy())
                np.testing.assert_allclose(actual, [r["closing_nav"] for r in expected], rtol=1e-12)
            sections.append(join(native, benchmark_rows, ZERO))
    all_pairs = pl.concat(sections).sort("protocol", "date", "user")
    all_pairs.write_parquet(HERE / "profile_pairs.parquet")
    pl.DataFrame(free_weights, infer_schema_length=None).sort("date", "user").write_parquet(
        HERE / "free_orders.parquet"
    )
    meta = {
        "native_main_commit": COMMIT,
        "source_sha256": provenance,
        "native_free_cash_submission_fallbacks": fallbacks,
        "native_runs": native_runs,
        "artifact_sha256": fingerprint(HERE / "profile_pairs.parquet"),
        "free_orders_sha256": fingerprint(HERE / "free_orders.parquet"),
        "paired_profiles": len(all_pairs),
    }
    (HERE / "source_audit.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    meter = HERE / "local_runs/meter.sqlite"
    if meter.exists():
        with sqlite3.connect(meter.resolve().as_uri() + "?mode=ro", uri=True) as db:
            rows = db.execute(
                "SELECT status,COUNT(*),COUNT(generation_id),COALESCE(SUM(charged_nanos),0),"
                "SUM(CASE WHEN charged_nanos IS NULL THEN reserved_nanos ELSE 0 END) "
                "FROM attempts GROUP BY status"
            ).fetchall()
        billing = {
            "cap_usd": 6,
            "confirmed_usd": sum(r[3] for r in rows) / 1e9,
            "unresolved_or_pending_usd": sum(r[4] for r in rows) / 1e9,
            "status": [
                dict(
                    status=s,
                    attempts=n,
                    provider_ids=ids,
                    confirmed_usd=c / 1e9,
                    unresolved_or_pending_usd=u / 1e9,
                )
                for s, n, ids, c, u in rows
            ],
        }
        (HERE / "billing.json").write_text(json.dumps(billing, indent=2), encoding="utf-8")
    print(all_pairs.group_by("protocol").len())


if __name__ == "__main__":
    main()
