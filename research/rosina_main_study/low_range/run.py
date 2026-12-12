"""Reproduce the price-only monthly portfolio study from a frozen market panel."""

import argparse
import hashlib
import json
import random
from calendar import monthrange
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
REFERENCE = "range120_k2"
ARMS = {f"range{w}_k{k}": (w, k) for w in (20, 60, 120) for k in (2, 3, 5)}
ARMS.update(return_sd120_k2=(120, 2), seed5=(60, 5))
FEES = np.array([0, 5, 10])
TARGETS = [
    (ret, risk) for ret in (-0.004, -0.002, -0.001, -0.0005, -0.0002) for risk in (-0.004, -0.002)
] + [
    (ret, risk)
    for ret in (0.0005, 0.001, 0.002, 0.003, 0.004, 0.005, 0.0065, 0.008)
    for risk in (0.005, 0.009, 0.013, 0.018, 0.025)
]
EXCESS, SPREAD = np.array(TARGETS).T


def selection(past_width, past_close, seed_names):
    """Only completed bars are accepted. Columns are alphabetical tickers."""
    if len(past_width) != 120 or len(past_close) != 121:
        raise ValueError("Expected 120 preceding session ranges and 121 closes")
    ok = np.isfinite(past_width[-60:]).all(axis=0) & (past_close[-61:] > 0).all(axis=0)
    ranks = {}
    for n in (20, 60, 120):
        hist = past_width[-n:]
        counts = np.isfinite(hist).sum(axis=0)
        mean = np.divide(
            np.nansum(hist, axis=0), counts, out=np.full(hist.shape[1], np.nan), where=counts > 0
        )
        ranks[n] = np.argsort(np.where(ok, mean, np.inf), kind="stable")
    if ok.sum() < 5:
        raise ValueError("Too few eligible names")
    rets = past_close[1:] / past_close[:-1] - 1
    sd = rets.std(axis=0, ddof=1)
    if (ok & np.isfinite(sd)).sum() < 2:
        raise ValueError("Too few names with 120 returns")
    sd_ids = np.argsort(np.where(ok & np.isfinite(sd), sd, np.inf), kind="stable")[:2]
    by_arm = {name: ranks[n][:k] for name, (n, k) in ARMS.items()}
    by_arm.update(return_sd120_k2=sd_ids, seed5=seed_names)
    return by_arm


def month_seed(past_width, past_close):
    valid = np.isfinite(past_width).all(axis=0) & (past_close > 0).all(axis=0)
    eligible = np.flatnonzero(valid)
    order = eligible[np.argsort(past_width[:, eligible].mean(axis=0), kind="stable")]
    draw = random.Random(329)
    return np.array([draw.choice(bucket) for bucket in np.array_split(order, 5)])


def trade(prev, cash, target, fill_move, close_move):
    """Mark the previous book to the fill, pay both buy/sell fees, then mark to close."""
    held = (prev > 0) | (target > 0)
    if not (np.isfinite(fill_move[held]).all() and np.isfinite(close_move[held]).all()):
        raise ValueError("No fill or mark for a held instrument")
    fill_value = prev * np.nan_to_num(fill_move, nan=0)
    before = cash + fill_value.sum()
    old = fill_value / before
    z = np.ones(len(FEES))
    for _ in range(7):
        traded = np.abs(z[:, None] * target - old).sum(axis=1)
        z = 1 - FEES / 1e4 * traded
    traded = np.abs(z[:, None] * target - old).sum(axis=1)
    if np.max(np.abs(z + traded * FEES / 1e4 - 1)) > 1e-12:
        raise ValueError("Unbalanced post-fee capital")
    marked = target * np.nan_to_num(close_move, nan=0)
    total = 0.2 + marked.sum()
    turnover = (traded + np.abs(0.2 * z - cash / before)) / 2
    return (marked / total, 0.2 / total), before * z * total - 1, turnover


def study(input_dir=HERE, output_dir=HERE):
    provenance = json.loads((input_dir / "input_manifest.json").read_bytes())
    for name, digest in provenance["frozen_files"].items():
        if hashlib.sha256((input_dir / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Input differs from frozen file {name}")
    market = pl.read_parquet(input_dir / "market.parquet")
    output_dir.mkdir(parents=True, exist_ok=True)
    dates = sorted(market["session"].unique())
    cal = xcals.get_calendar("XNYS")
    if dates != list(cal.sessions_in_range(str(dates[0]), str(dates[-1])).date):
        raise ValueError("Historical panel skips a NYSE session")
    names = sorted(set(market["symbol"]) - {"^GSPC"})

    def panel(col):
        return (
            market.pivot(index="session", on="symbol", values=col)
            .sort("session")
            .select(*names, "^GSPC")
            .to_numpy()
        )

    close, widths = panel("close"), panel("width")
    fills = {name: panel(name) for name in ("open", "ohlc4")}
    rows, order_rows = [], []
    months = sorted({str(d)[:7] for d in dates})
    for month in months:
        idx = [i for i, d in enumerate(dates) if str(d).startswith(month)]
        start = idx[0]
        if start < 121:
            continue
        last_day = monthrange(*map(int, month.split("-")))[1]
        final_session = cal.sessions_in_range(month + "-01", f"{month}-{last_day}")
        complete = len(final_session) == len(idx)
        seed = month_seed(widths[start - 60 : start, :-1], close[start - 61 : start, :-1])
        weights = np.zeros(len(names))
        weights[seed] = 0.2
        states = {(fill, arm): (weights, 0.0) for fill in fills for arm in ARMS}
        for i in idx:
            day = str(dates[i])
            chosen = selection(widths[i - 120 : i, :-1], close[i - 121 : i, :-1], seed)
            index_r = close[i, -1] / close[i - 1, -1] - 1
            for arm, ids in chosen.items():
                target = np.zeros(len(names))
                target[ids] = 0.8 / len(ids)
                width = 0.8 * widths[i, ids].mean()
                if not np.isfinite(width):
                    raise ValueError(f"Missing realized range on {day} for {arm}")
                risk = width <= np.maximum(0, widths[i, -1] + SPREAD) + 1e-12
                syms = ",".join(names[j] for j in ids)
                order_rows.append((day, str(dates[i - 1]), arm, syms))
                for fill_name, fill in fills.items():
                    terms = states[fill_name, arm]
                    new, returns, turnover = trade(
                        *terms,
                        target,
                        fill[i, :-1] / close[i - 1, :-1],
                        close[i, :-1] / fill[i, :-1],
                    )
                    states[fill_name, arm] = new
                    for bp, value, turn in zip(FEES, returns, turnover, strict=True):
                        hit = value - index_r >= EXCESS
                        joint = hit & risk
                        rows.append(
                            (
                                day,
                                month,
                                complete,
                                arm,
                                fill_name,
                                int(bp),
                                float(value),
                                float(turn),
                                width,
                                int(risk.sum()),
                                int(hit.sum()),
                                int(joint.sum()),
                                int(risk[:10].sum()),
                                int(hit[:10].sum()),
                                int(joint[:10].sum()),
                                index_r,
                            )
                        )
    daily = pl.DataFrame(
        rows,
        schema=[
            "date",
            "month",
            "full_month",
            "arm",
            "fill",
            "bp",
            "net_return",
            "one_way_turnover",
            "width",
            "risk_hits",
            "return_hits",
            "joint_hits",
            "cautious_risk_hits",
            "cautious_return_hits",
            "cautious_joint_hits",
            "index_return",
        ],
        orient="row",
    )
    orders = pl.DataFrame(
        order_rows, schema=["date", "last_input_session", "arm", "symbols"], orient="row"
    )
    orders.write_parquet(output_dir / "orders.parquet")
    daily.write_parquet(output_dir / "daily.parquet")
    monthly = (
        daily.group_by("arm", "fill", "bp", "month", "full_month")
        .agg(
            pl.len().alias("sessions"),
            *((pl.col(c).sum()).alias(c) for c in daily.columns if c.endswith("_hits")),
            ((1 + pl.col("net_return")).product() - 1).alias("monthly_return"),
            ((1 + pl.col("index_return")).product() - 1).alias("index_return"),
            pl.col("one_way_turnover").mean(),
            pl.col("width").mean(),
        )
        .sort("arm", "fill", "bp", "month")
    )
    monthly.write_csv(output_dir / "monthly.csv")
    summary = (
        monthly.filter(pl.col("full_month"))
        .group_by("arm", "fill", "bp")
        .agg(
            pl.len().alias("months"),
            pl.col("sessions").sum(),
            *[
                (pl.col(c).sum() / (50 * pl.col("sessions").sum())).alias(
                    c.replace("_hits", "_rate")
                )
                for c in ("risk_hits", "return_hits", "joint_hits")
            ],
            pl.col("monthly_return").mean().alias("mean_month_return"),
            (pl.col("one_way_turnover") * pl.col("sessions"))
            .sum()
            .truediv(pl.col("sessions").sum())
            .alias("daily_turnover"),
        )
        .sort("fill", "bp", "arm")
    )
    summary.write_csv(output_dir / "summary.csv")
    compare(monthly, output_dir)
    verify(daily, orders, input_dir, output_dir)


def compare(monthly, output_dir=HERE):
    """Resample paired whole months, keeping all associated dates and profiles together."""
    sub = monthly.filter(pl.col("full_month"), pl.col("bp") == 5, pl.col("fill") == "open")
    ref = sub.filter(pl.col("arm") == REFERENCE).sort("month")
    n = ref.height
    sample = np.random.default_rng(329).integers(0, n, (10000, n))
    output = []
    for arm in ARMS:
        if arm == REFERENCE:
            continue
        left = sub.filter(pl.col("arm") == arm).sort("month")
        assert left["month"].equals(ref["month"])
        for field in ("risk_hits", "return_hits", "joint_hits", "monthly_return"):
            delta = (left[field] - ref[field]).to_numpy()
            denom = np.ones(n) if field == "monthly_return" else 50 * ref["sessions"].to_numpy()
            diff = 100 * delta.sum() / denom.sum()
            boot = 100 * delta[sample].sum(axis=1) / denom[sample].sum(axis=1)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            output.append(
                (
                    arm,
                    REFERENCE,
                    field,
                    diff,
                    lo,
                    hi,
                    int((delta > 1e-12).sum()),
                    int((delta < -1e-12).sum()),
                    n,
                )
            )
    pl.DataFrame(
        output,
        schema=[
            "arm",
            "reference",
            "metric",
            "difference_pp",
            "lo95_pp",
            "hi95_pp",
            "months_higher",
            "months_lower",
            "months",
        ],
        orient="row",
    ).write_csv(output_dir / "paired.csv")


def verify(daily, orders, input_dir=HERE, output_dir=HERE):
    base = daily.filter(pl.col("arm") == REFERENCE)
    ref = pl.read_csv(input_dir / "archive_reference.csv").rename({"session": "date"})
    q = (
        base.filter(pl.col("fill") == "ohlc4", pl.col("bp") == 0)
        .join(orders.filter(pl.col("arm") == REFERENCE).select("date", "symbols"), on="date")
        .join(ref, on="date", suffix="_archive", validate="1:1")
    )
    if q.height != ref.height or ref["accounts"].min() != 50 or ref["accounts"].max() != 50:
        raise ValueError("Incomplete zero-cost parity audit")

    def differences(table, pairs):
        return {a: float((table[a] - table[b]).abs().max()) for a, b in pairs}

    gross = differences(
        q,
        [(n, n + "_archive") for n in ("width", "risk_hits", "joint_hits", "return_hits")]
        + [("net_return", "gross_return")],
    )
    names = q.select(
        (
            pl.col("symbols").str.split(",").list.sort()
            != pl.col("symbols_archive").str.split(",").list.sort()
        ).sum()
    ).item()
    ref_net = pl.read_csv(input_dir / "archive_net_reference.csv")
    net = base.filter(pl.col("bp") == 5).join(
        ref_net, on=["date", "fill"], suffix="_archive", validate="1:1"
    )
    if net.height != ref_net.height:
        raise ValueError("Incomplete net-fee parity audit")
    fees = differences(
        net,
        [(n, n + "_archive") for n in ("net_return", "risk_hits", "joint_hits", "return_hits")]
        + [("one_way_turnover", "turnover")],
    )
    result = {
        "gross_ohlc4_sessions": q.height,
        "symbol_set_mismatches": names,
        "max_absolute_gross_differences": gross,
        "net_5bp_fill_session_comparisons": net.height,
        "max_absolute_5bp_differences": fees,
    }
    (output_dir / "validation.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    if names or max(gross.values()) > 1e-9 or max(fees.values()) > 1e-9:
        raise ValueError(f"Parity audit failed: {result}")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=HERE, help="Directory of frozen inputs")
    parser.add_argument(
        "--output-dir", type=Path, default=HERE, help="Directory for replay results"
    )
    args = parser.parse_args()
    study(args.input_dir, args.output_dir)
