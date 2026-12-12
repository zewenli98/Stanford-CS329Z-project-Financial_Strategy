"""Audit E3 replicate completeness, replay decisions and summarize date-paired contrasts."""

import argparse
import gzip
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CROSS = ROOT / "research/rosina_main_study/crossover"
LOCAL = HERE / "local"
LEDGER = LOCAL / "meter.sqlite3"
sys.path.insert(0, str(ROOT / "src"))
from financial_strategy.portfolio.paired import execute_open  # noqa: E402


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


SIGNAL = {"values_only": "H20", "rank_no_hint": "H20"}
ARM_ORDER = [
    "A",
    "shuffled",
    "values_only",
    "rank_no_hint",
    "H20",
    "B0",
    "B",
    "noisy75",
    "noisy50",
    "noisy25",
    "oracle",
]
CONTRASTS = [
    ("H20", "A"),
    ("H20", "shuffled"),
    ("shuffled", "A"),
    ("values_only", "A"),
    ("rank_no_hint", "values_only"),
    ("H20", "rank_no_hint"),
    ("B0", "H20"),
    ("B", "B0"),
    ("oracle", "B"),
    ("oracle", "H20"),
    ("noisy75", "B"),
    ("noisy50", "noisy75"),
    ("noisy25", "noisy50"),
    ("oracle", "noisy25"),
]
FIELDS = ["joint", "risk", "return_hit"]


def raw_orders(design):
    from manager import tool_hash

    archive = {}
    for path in [CROSS / "full/decisions.json", CROSS / "full/history20/decisions.json"]:
        for r in json.loads(path.read_bytes()):
            arm = r["arm"]
            name, seed = ("B0", 330) if arm == "B0_repeat" else (arm, 329)
            archive[name, seed, r["date"]] = r
    result = []
    coverage = []
    usage = []
    for arm in ARM_ORDER:
        for seed in design["sampling_seeds"]:
            records = []
            for day in design["sessions"]:
                if (arm, seed, day) in archive:
                    r = archive[arm, seed, day]
                    records.append(
                        dict(
                            date=day,
                            arm=arm,
                            seed=seed,
                            orders=r["orders"],
                            basket=r["seed_basket"],
                        )
                    )
                    continue
                decision = {}
                basket = None
                for g, ids in enumerate(design["batches"]):
                    path = LOCAL / "orders" / str(seed) / str(g) / f"{day}_{arm}.json"
                    if not path.exists():
                        break
                    r = json.loads(path.read_bytes())
                    if "messages" not in r:
                        break
                    assert (r["date"], r["arm"], r["seed"]) == (day, arm, seed)
                    assert r["tool_schema_sha256"] == tool_hash(r["mode"])
                    assert r["mode"] == (
                        arm if arm in ("values_only", "rank_no_hint") else "native"
                    )
                    assert (
                        set(map(int, r["orders"])) == set(ids)
                        and not decision.keys() & r["orders"].keys()
                    )
                    if basket is not None:
                        assert basket == r["seed_basket"]
                    basket = r["seed_basket"]
                    decision.update(r["orders"])
                    if arm in ("A", "values_only"):
                        assert r["seen_rank_stocks"] == 0
                    if arm == "A":
                        assert r["seen_value_stocks"] == 0
                    usage.append(
                        dict(
                            arm=arm,
                            seed=seed,
                            date=day,
                            group=g,
                            submitted=r["submitted"],
                            seen_values=r["seen_value_stocks"],
                            seen_ranks=r["seen_rank_stocks"],
                            **r["usage"],
                        )
                    )
                if len(decision) == 50:
                    records.append(
                        dict(date=day, arm=arm, seed=seed, orders=decision, basket=basket)
                    )
            complete = len(records) == len(design["sessions"])
            coverage.append(
                dict(arm=arm, seed=seed, complete_dates=len(records), complete=complete)
            )
            if complete:
                result.extend(records)
    return result, coverage, usage


def frozen_records(records):
    with (HERE / "orders.jsonl.gz").open("wb") as file:
        with gzip.GzipFile(fileobj=file, mode="wb", mtime=0, filename="") as keep:
            for r in sorted(records, key=lambda r: (r["date"], r["seed"], r["arm"])):
                keep.write((json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n").encode())


def score(records, market, users):
    rows = []
    for r in records:
        d = market[r["date"]]
        assert r["basket"] == list(d["seed"]) and len(r["orders"]) == 50
        overnight = 0.2 + sum(w * d["fills"][t] / d["previous"][t] for t, w in d["seed"].items())
        idx_ret, idx_width = d["index"]
        for u in users:
            uid = u["user"]
            order = r["orders"][str(uid)]
            w = order["weights"]
            assert 2 <= len(w) <= 5 and min(w.values()) > 0 and max(w.values()) <= 0.4 + 1e-10
            assert abs(sum(w.values()) - 0.8) < 1e-10
            if not order["valid"]:
                assert w == d["seed"]
            equity = overnight * (
                0.2 + sum(a * d["close"][t] / d["fills"][t] for t, a in w.items())
            )
            ret = equity - 1
            range_proxy = sum(a * d["realized"][t] for t, a in w.items())
            risk = range_proxy <= max(0, idx_width + u["extra_volatility"]) + 1e-12
            hit = ret - idx_ret >= u["excess_return"]
            _, _, native = execute_open(
                d["state"],
                w,
                d["previous"],
                d["fills"],
                d["close"],
                d["realized"],
                idx_ret,
                idx_width,
                u,
            )
            assert (
                abs(ret - native["portfolio_return"]) < 1e-12
                and abs(range_proxy - native["portfolio_range"]) < 1e-12
            )
            assert (hit, risk, hit and risk) == (
                native["return_hit"],
                native["volatility_hit"],
                native["both_hit"],
            )
            rows.append(
                dict(
                    date=r["date"],
                    arm=r["arm"],
                    seed=r["seed"],
                    user=uid,
                    valid=order["valid"],
                    risk=risk,
                    return_hit=hit,
                    joint=hit and risk,
                    portfolio_return=ret,
                    range_proxy=range_proxy,
                )
            )
    frame = pl.DataFrame(rows).sort("arm", "seed", "date", "user")
    assert frame.height == frame.select("arm", "seed", "date", "user").n_unique()
    legacy = pl.read_csv(CROSS / "full/history20/account_days.csv").with_columns(
        pl.when(pl.col("arm") == "B0_repeat")
        .then(pl.lit(330))
        .otherwise(pl.lit(329))
        .alias("seed"),
        pl.col("arm").replace({"B0_repeat": "B0"}),
    )
    matched = legacy.join(frame, on=["date", "user", "seed", "arm"], validate="1:1")
    assert matched.height == legacy.height
    for a, b in [
        ("joint", "joint_right"),
        ("range_hit", "risk"),
        ("return_hit", "return_hit_right"),
        ("valid", "valid_right"),
    ]:
        assert (matched[a] == matched[b]).all()
    return frame


def summary(frame):
    signal = pl.read_parquet(HERE / "signals.parquet")
    data = frame.group_by("arm", "seed", "date").agg(
        *(pl.col(x).mean() for x in [*FIELDS, "portfolio_return", "valid"])
    )
    data.sort("date", "arm", "seed").write_csv(HERE / "by_day.csv")
    rep = data.group_by("arm", "seed").agg(
        pl.len().alias("dates"), *(pl.col(x).mean() for x in [*FIELDS, "portfolio_return", "valid"])
    )
    rep.sort("arm", "seed").write_csv(HERE / "by_seed.csv")
    table = []
    for arm in ARM_ORDER:
        a = rep.filter(pl.col("arm") == arm)
        if a.is_empty():
            continue
        key = SIGNAL.get(arm, arm)
        item = dict(
            arm=arm,
            seeds=a.height,
            account_days=a["dates"].sum() * 50,
            all_mae_pp=None,
            earnings_mae_pp=None,
        )
        if key != "A":
            for name, s in [("all", signal), ("earnings", signal.filter("earnings"))]:
                item[name + "_mae_pp"] = 100 * (s[key] - s["realized"]).abs().mean()
        for field in FIELDS:
            item[field] = a[field].mean()
            item[field + "_seed_sd"] = a[field].std(ddof=1)
        item["invalid"] = 1 - a["valid"].mean()
        table.append(item)
    pl.DataFrame(table, infer_schema_length=None).write_csv(HERE / "summary.csv")
    contrasts = []
    for a, b in CONTRASTS:
        left = data.filter(pl.col("arm") == a)
        right = data.filter(pl.col("arm") == b)
        matched = left.join(right, on=["seed", "date"], suffix="_control").sort("date", "seed")
        if not matched.height:
            continue
        by_day = (
            matched.group_by("date")
            .agg(*((pl.col(f) - pl.col(f + "_control")).mean().alias(f) for f in FIELDS))
            .sort("date")
        )
        dates = len(by_day)
        idx = np.random.default_rng(329).integers(dates, size=(10_000, dates))
        # Preserve month boundaries and adjacency of the sampled earnings dates.
        blocks = []
        month_ids = np.array([s[:7] for s in by_day["date"]])
        block_rng = np.random.default_rng(329)
        for month in np.unique(month_ids):
            sel = np.flatnonzero(month_ids == month)
            starts = block_rng.integers(len(sel), size=(10_000, (len(sel) + 2) // 3))
            window = (starts[:, :, None] + np.arange(3)) % len(sel)
            blocks.append(sel[window.reshape(10_000, -1)[:, : len(sel)]])
        block_idx = np.hstack(blocks)
        pairs = frame.filter(pl.col("arm") == a).join(
            frame.filter(pl.col("arm") == b),
            on=["date", "seed", "user"],
            suffix="_control",
            validate="1:1",
        )
        both_valid = pairs.filter(pl.col("valid") & pl.col("valid_control"))
        for field in FIELDS:
            diff = by_day[field].to_numpy()
            simulated = diff[idx].mean(axis=1)
            lo, hi = np.quantile(simulated, [0.025, 0.975]) * 100
            tail = np.abs(simulated - diff.mean()) >= abs(diff.mean()) - 1e-14
            p_centered = (np.count_nonzero(tail) + 1) / (len(simulated) + 1)
            block_lo, block_hi = np.quantile(diff[block_idx].mean(axis=1), [0.025, 0.975]) * 100
            gains = (pairs[field] & ~pairs[field + "_control"]).sum()
            losses = (~pairs[field] & pairs[field + "_control"]).sum()
            if abs((gains - losses) / pairs.height - diff.mean()) > 1e-12:
                raise ValueError("Paired hit counts and date-average delta differ")
            contrasts.append(
                dict(
                    treatment=a,
                    control=b,
                    metric=field,
                    seeds=matched["seed"].n_unique(),
                    dates=dates,
                    delta_pp=100 * diff.mean(),
                    low_pp=lo,
                    high_pp=hi,
                    paired_day_centered_p=p_centered,
                    within_month_three_event_low_pp=block_lo,
                    within_month_three_event_high_pp=block_hi,
                    paired_accounts=pairs.height,
                    gains=gains,
                    losses=losses,
                    both_valid_accounts=both_valid.height,
                    both_valid_delta_pp=100
                    * (both_valid[field].mean() - both_valid[field + "_control"].mean()),
                )
            )
    for field in FIELDS:
        holm([r for r in contrasts if r["metric"] == field], "holm_within_metric")
    holm(contrasts, "holm_all_metrics")
    pl.DataFrame(contrasts).write_csv(HERE / "contrasts.csv")


def holm(rows, column):
    """Step-down adjustment, preserving the original contrast and metric order."""
    running = 0.0
    for index, row in enumerate(sorted(rows, key=lambda r: r["paired_day_centered_p"])):
        running = max(running, (len(rows) - index) * row["paired_day_centered_p"])
        row[column] = min(1.0, running)


def cost():
    original_cap = json.loads((HERE / "design.json").read_bytes())["budget_usd"]
    with sqlite3.connect(LEDGER.resolve().as_uri() + "?mode=ro", uri=True) as db:
        guard = db.execute(
            "select name from sqlite_master where name='e3_check_reservation'"
        ).fetchone()
        cap = (
            db.execute("select cap from e3_limit where id=1").fetchone()[0] / 1e9
            if guard
            else original_cap
        )
        for (name,) in db.execute(
            "select name from sqlite_master where type='trigger' and name like 'stage_ceiling_%'"
        ):
            cap = min(cap, int(name.split("_")[-1]) / 1e9)
        states = db.execute("""select status,count(*),sum(coalesce(charged_nanos,0)),
            sum(case when charged_nanos is null then reserved_nanos else 0 end)
            from attempts group by status""").fetchall()
    amount = sum(s[2] + s[3] for s in states)
    assert amount <= round(cap * 1e9)
    return dict(
        cap_usd=cap,
        original_cap_usd=original_cap,
        charged_usd=sum(s[2] for s in states) / 1e9,
        held_usd=sum(s[3] for s in states) / 1e9,
        statuses=[
            dict(status=s, n=n, charged_usd=c / 1e9, held_usd=h / 1e9) for s, n, c, h in states
        ],
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--freeze",
        action="store_true",
        help="Freeze fully complete replicate records from local receipts",
    )
    cli.add_argument(
        "--partial",
        action="store_true",
        help="Publish only arms whose full 31-day replicate has finished",
    )
    cfg = cli.parse_args()
    design = json.loads((HERE / "design.json").read_bytes())
    assert sha(HERE / "signals.parquet") == design["panel_sha256"]
    snapshot = HERE / "execution_inputs.json.gz"
    if cfg.freeze:
        from manager import inputs

        _, market, users, _ = inputs()
        keys = ["state", "seed", "previous", "fills", "close", "realized", "index"]
        compact = {day: {k: data[k] for k in keys} for day, data in market.items()}
        with snapshot.open("wb") as stream:
            with gzip.GzipFile(fileobj=stream, mode="wb", filename="", mtime=0) as compressed:
                compressed.write(
                    json.dumps(
                        {"market": compact, "users": users},
                        separators=(",", ":"),
                    ).encode()
                )
        records, coverage, usage = raw_orders(design)
        if not cfg.partial and not all(row["complete"] for row in coverage):
            raise ValueError("Incomplete replicate grid")
        frozen_records(records)
        pl.DataFrame(coverage).write_csv(HERE / "coverage.csv")
        if usage:
            pl.DataFrame(usage).sort("arm", "seed", "date", "group").write_csv(HERE / "usage.csv")
        (HERE / "cost.json").write_text(json.dumps(cost(), indent=2) + "\n")
    with gzip.open(snapshot, "rt", encoding="utf8") as stream:
        frozen_market = json.load(stream)
    with gzip.open(HERE / "orders.jsonl.gz", "rt", encoding="utf8") as stream:
        records = list(map(json.loads, stream))
    frame = score(records, frozen_market["market"], frozen_market["users"])
    frame.write_parquet(HERE / "account_days.parquet")
    summary(frame)
    print(
        frame.height,
        "independently verified profile-seed-days; SHA256",
        sha(HERE / "account_days.parquet"),
    )


if __name__ == "__main__":
    main()
