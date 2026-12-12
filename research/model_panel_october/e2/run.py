"""Tune strictly chronologically; evaluate premarket allocators and reference books."""

import json
from collections import defaultdict

import numpy as np
import polars as pl
from engine import (
    EXCESS,
    GROUP,
    HERE,
    PAIRED,
    PROTOCOLS,
    SPREAD,
    STUDY,
    USER_RISK,
    Inputs,
    score_weights,
    targets,
)

DESIGN = json.loads((HERE / "design.json").read_bytes())
METHODS = ("FDA_low", "FDA_beta")


def month_starts(x, at):
    change = np.flatnonzero(np.r_[True, x.months[at][1:] != x.months[at][:-1]])
    assert set(at[change]).issubset(x.start)
    return change, x.seed[at[change]]


def tune(x):
    at = np.flatnonzero(x.train)
    starts, seed = month_starts(x, at)
    choices = {}
    records = []
    frozen_rows = []
    grid = sorted(
        ((k, v) for k in DESIGN["grid_k"] for v in DESIGN["grid_kappa"]),
        key=lambda z: (abs(z[1] - 1), z[0], z[1]),
    )
    months = sorted(set(x.months))
    for method in METHODS:
        for fixed in (False, True):
            bp = 5 if fixed else 0
            scores = []
            for k, kap in grid:
                w = targets(
                    method, x.h20[at], x.beta[at], x.sd[at], x.ok[at], x.cap[at], k, kap, fixed
                )
                s = score_weights(x, at, w, fixed, bp, starts, seed, False)
                good = s["width"] <= np.maximum(0, x.index_w[at, None] + SPREAD) + 1e-12
                hit = s["returns"][bp][:, USER_RISK] - x.index_r[at, None] >= EXCESS
                wins = (hit & good[:, USER_RISK]).sum(1)
                scores.append(wins)
                records.append(
                    dict(
                        method=method,
                        protocol=PROTOCOLS[int(fixed)],
                        k=k,
                        kappa=kap,
                        dates=len(at),
                        joint_hits=int(wins.sum()),
                        accounts=50 * len(at),
                    )
                )
            scores = np.array(scores)
            for month in months:
                before = x.months[at] < month
                if before.sum() < 20:
                    k, kap = 3, 1.0
                else:
                    k, kap = grid[int(np.argmax(scores[:, before].sum(1)))]
                choices[method, fixed, month] = k, kap
                frozen_rows.append(
                    dict(
                        month=month,
                        method=method,
                        protocol=PROTOCOLS[int(fixed)],
                        k=k,
                        kappa=kap,
                        train_dates=int(before.sum()),
                        train_last=x.dates[at[before][-1]] if before.any() else None,
                        default=before.sum() < 20,
                    )
                )
    pl.from_dicts(records).write_csv(HERE / "training_grid.csv")
    pl.from_dicts(frozen_rows).write_csv(HERE / "frozen_parameters.csv")
    return choices


def make_weights(x, at, method, signal, fixed, choices):
    n, g, stocks = len(at), len(SPREAD), len(x.names)
    if method == "low120_pair":
        w = np.zeros((n, g, stocks))
        np.put_along_axis(w, np.broadcast_to(x.low120[at, None, :], (n, g, 2)), 0.4, axis=2)
        return w
    if method == "buy_hold":
        return np.broadcast_to(x.seed_at_fill[at, None, :] * (0.8 if fixed else 1), (n, g, stocks))
    if method not in METHODS:
        return targets(method, signal, x.beta[at], x.sd[at], x.ok[at], x.cap[at], 3, 1.0, fixed)
    weights = np.empty((n, g, stocks))
    groups = defaultdict(list)
    for i, month in enumerate(x.months[at]):
        groups[choices[method, fixed, month]].append(i)
    for (k, kap), rows in groups.items():
        a = at[rows]
        weights[rows] = targets(
            method, signal[rows], x.beta[a], x.sd[a], x.ok[a], x.cap[a], k, kap, fixed
        )
    return weights


def account_frame(x, at, name, sig, protocol, pred, w, stats):
    n = len(at)
    bp = 5 if protocol == PROTOCOLS[1] else 0

    def exp(a):
        return a[:, USER_RISK].ravel()

    def rep(a):
        return np.repeat(a, 50)

    width = exp(stats["width"])
    ret = exp(stats["returns"][bp])
    risk_cap = np.maximum(0, rep(x.index_w[at]) + np.tile(SPREAD[USER_RISK], n))
    return_target = rep(x.index_r[at]) + np.tile(EXCESS, n)
    hit = ret - rep(x.index_r[at]) >= np.tile(EXCESS, n)
    risk = width <= risk_cap + 1e-12
    implied = exp((w * np.nan_to_num(pred[:, None, :])).sum(2))
    est_cap = exp(x.cap[at])
    return pl.DataFrame(
        dict(
            date=rep(x.dates[at]),
            month=rep(x.months[at]),
            user=np.tile(np.arange(1, 51, dtype=np.int16), n),
            group=np.tile(GROUP, n),
            risk=risk,
            return_hit=hit,
            joint=risk & hit,
            portfolio_return=ret,
            portfolio_range=width,
            index_return=rep(x.index_r[at]),
            index_range=rep(x.index_w[at]),
            risk_cap=risk_cap,
            return_target=return_target,
            premarket_cap=est_cap,
            implied_range=implied,
            implied_breach=implied > est_cap + 1e-12,
            turnover=exp(stats["turnover"]),
            cash=exp(stats["cash"]),
            hhi=exp(stats["hhi"]),
            max_stock_weight=exp(stats["max_weight"]),
            holdings=exp(stats["holdings"]).astype(np.int16),
            return_0bp=exp(stats["returns"][0]),
            return_5bp=exp(stats["returns"][5]),
            return_10bp=exp(stats["returns"][10]),
            earnings_day=rep(x.earnings[at]),
        )
    ).with_columns(
        pl.lit(name).alias("method"),
        pl.lit(sig).alias("signal"),
        pl.lit(protocol).alias("protocol"),
    )


def run(x, choices):
    pieces = []
    valid = x.dates >= "2024-01-01"
    signals = {"H20": x.h20, "B0": x.b0, "B": x.b, "oracle": x.real}
    for method in (*METHODS, "inverse100", "equal100", "low120_pair", "buy_hold"):
        for sig in tuple(signals) if method in (*METHODS, "inverse100") else ("none",):
            ix = valid.copy()
            if sig == "B":
                ix &= x.b_dates
            if sig == "B0":
                ix &= x.dates <= "2026-10-30"
            at = np.flatnonzero(ix)
            s = signals.get(sig, x.h20)[at]
            starts, seed = month_starts(x, at)
            for fixed in (False, True):
                w = make_weights(x, at, method, s, fixed, choices)
                stat = score_weights(x, at, w, fixed, 5 if fixed else 0, starts, seed)
                if method in METHODS:
                    assert w.max() <= 0.4 + 1e-12 and np.all(
                        (stat["holdings"] >= 2) & (stat["holdings"] <= 5)
                    )
                pieces.append(account_frame(x, at, method, sig, PROTOCOLS[int(fixed)], s, w, stat))
    return pl.concat(pieces).with_columns(
        pl.when(pl.col("date") <= "2026-10-30")
        .then(pl.col("earnings_day"))
        .otherwise(None)
        .alias("earnings_day")
    )


def yearly_summary(d):
    out = []
    month_returns = d.group_by("method", "signal", "protocol", "month").agg(
        ((1 + pl.col("portfolio_return")).product() - 1).alias("mean_account_portfolio_return")
    )
    # This is daily equity equally rebalanced across users. Group-level returns
    # (and the portfolio arithmetic) remain available in the account file.
    month_returns.write_csv(HERE / "monthly_equity.csv")
    cols = [
        "risk",
        "return_hit",
        "joint",
        "portfolio_return",
        "portfolio_range",
        "cash",
        "turnover",
        "hhi",
        "implied_breach",
    ]
    for tag, subset in (
        ("available_full_months", d),
        ("date_within_train", d.filter(pl.col("date") <= "2026-07-15")),
        ("date_after_train", d.filter(pl.col("date") > "2026-07-15")),
        ("six_paired", d.filter(pl.col("month").is_in(PAIRED))),
        ("post_training_paired", d.filter(pl.col("month").is_in(PAIRED[-3:]))),
        ("october_2026", d.filter(pl.col("month") == "2026-10")),
    ):
        tab = (
            subset.group_by("method", "signal", "protocol")
            .agg(
                pl.len().alias("dates"),
                pl.col("month").n_unique().alias("months"),
                pl.col(cols).mean(),
            )
            .with_columns(pl.lit(tag).alias("scope"))
        )
        out.append(tab)
    summary = pl.concat(out).sort("scope", "protocol", "method", "signal")
    summary.write_csv(HERE / "summary.csv")


def verify_and_contrast(x, accounts):
    # Legacy rule matches both daily native archives and all 35 independent
    # months, including gross/net return, width, turnover and 50-profile hits.
    ref = pl.read_parquet(STUDY / "low_range/daily.parquet").filter(
        (pl.col("arm") == "range120_k2") & (pl.col("fill") == "ohlc4") & pl.col("full_month")
    )
    rows = (
        accounts.filter(pl.col("method") == "low120_pair")
        .group_by("date", "protocol")
        .agg(
            pl.col("risk", "joint", "return_hit").sum(),
            pl.col("portfolio_range", "turnover", "portfolio_return").mean(),
        )
    )
    parity = {}
    for proto, bp in zip(PROTOCOLS, (0, 5), strict=True):
        table = rows.filter(pl.col("protocol") == proto).join(
            ref.filter(pl.col("bp") == bp), on="date", validate="1:1"
        )
        assert table.height == 731
        for l, r in (
            ("risk", "risk_hits"),
            ("joint", "joint_hits"),
            ("return_hit", "return_hits"),
            ("portfolio_return", "net_return"),
            ("portfolio_range", "width"),
            ("turnover", "one_way_turnover"),
        ):
            np.testing.assert_allclose(table[l], table[r], atol=2e-12, rtol=0)
        parity[proto] = table.height
    pairs = pl.read_parquet(STUDY / "native/profile_pairs.parquet").select(
        "date",
        "user",
        "protocol",
        "b_risk",
        "b_return",
        "b_joint",
        "b_ret",
        "two_risk",
        "two_return",
        "two_joint",
        "two_ret",
    )
    comparisons = []
    m = accounts.filter(pl.col("month").is_in(PAIRED)).join(
        pairs, on=["date", "user", "protocol"], validate="m:1"
    )
    rule = m.filter(pl.col("method") == "low120_pair")
    for a, b in (
        ("risk", "two_risk"),
        ("return_hit", "two_return"),
        ("joint", "two_joint"),
        ("portfolio_return", "two_ret"),
    ):
        np.testing.assert_allclose(rule[a], rule[b], rtol=0, atol=2e-12)
    keys = ["protocol", "method", "signal"]
    for tag, f in (
        ("six_paired", m),
        ("post_training_paired", m.filter(pl.col("month").is_in(PAIRED[-3:]))),
        ("october_2026", m.filter(pl.col("month") == "2026-10")),
    ):
        agg = (
            f.group_by(*keys, "date", "month")
            .agg(
                *[
                    (pl.col(a).cast(pl.Float64) - pl.col(b).cast(pl.Float64)).mean().alias(a)
                    for a, b in (
                        ("risk", "b_risk"),
                        ("return_hit", "b_return"),
                        ("joint", "b_joint"),
                        ("portfolio_return", "b_ret"),
                    )
                ]
            )
            .sort("date")
        )
        for vals, part in agg.group_by(keys):
            rng = np.random.default_rng(329)
            metrics = ["risk", "return_hit", "joint", "portfolio_return"]
            boot = np.zeros((10000, 4))
            for group in part.partition_by("month"):
                v = group.select(metrics).to_numpy()
                draws = rng.integers(len(v), size=(10000, len(v)))
                boot += v[draws].sum(1)
            for j, k in enumerate(metrics):
                lo, hi = np.quantile(boot[:, j] / len(part), [0.025, 0.975])
                comparisons.append(
                    dict(zip(keys, vals, strict=True))
                    | dict(
                        scope=tag,
                        outcome=k,
                        dates=len(part),
                        delta_vs_native_B=part[k].mean(),
                        lo=lo,
                        hi=hi,
                    )
                )
    pl.from_dicts(comparisons).sort("scope", "protocol", "method", "signal", "outcome").write_csv(
        HERE / "paired_vs_manager.csv"
    )
    return {
        "benchmark_parity_sessions": parity,
        "archived_matched_rule_account_days": rule.height,
        "train_usable": int(x.train.sum()),
        "first_usable": x.dates[0],
        "last_train": x.dates[x.train][-1],
        "h20_max_independent_price_source_diff": x.max_width_source_difference,
        "source_sha256": x.hashes,
    }


def main():
    x = Inputs()
    choices = tune(x)
    accounts = run(x, choices)
    accounts.write_parquet(HERE / "account_days.parquet", compression="zstd")
    keys = ["method", "signal", "protocol", "date", "month"]
    numeric = [
        "risk",
        "return_hit",
        "joint",
        "portfolio_return",
        "portfolio_range",
        "cash",
        "turnover",
        "hhi",
        "implied_breach",
        "return_0bp",
        "return_5bp",
        "return_10bp",
        "premarket_cap",
    ]
    daily = accounts.group_by(keys).agg(pl.col(numeric).mean()).sort(keys)
    daily.write_parquet(HERE / "daily.parquet", compression="zstd")
    yearly_summary(daily)
    check = verify_and_contrast(x, accounts)
    (HERE / "audit.json").write_text(json.dumps(check, indent=2) + "\n")
    print("Verified", len(accounts), len(daily), check["benchmark_parity_sessions"], flush=True)


if __name__ == "__main__":
    main()
