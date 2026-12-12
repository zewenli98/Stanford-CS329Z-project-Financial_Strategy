"""Reconcile November's native portfolio and share-ledger benchmark without model calls."""

import json
import sqlite3
import sys

import numpy as np
import polars as pl
from scipy.stats import binomtest

from prepare_inputs import CAP, HERE, INPUTS, LEDGER, LOCAL, ROOT, sha, write

ARCHIVE = ROOT / "research/rosina_main_study/native"
LOW = ARCHIVE.parent / "low_range"
sys.path.insert(0, str(ARCHIVE))
from prepare_scores import audit_native, checks, join, metric_rows
from replay_orders import market, replay

PROTOCOL = "native_free_cash_0bp"
KEY = ["date", "user", "group"]


def comparator():
    path = HERE.parents[1] / "e2/account_days.parquet"
    return checks(
        pl.scan_parquet(path)
        .filter(
            (pl.col("month") == "2026-11")
            & (pl.col("protocol") == PROTOCOL)
            & (pl.col("method") == "low120_pair")
            & (pl.col("signal") == "none")
        )
        .select(
            "date",
            pl.col("user").cast(pl.Int64),
            "group",
            *[
                pl.col(source).alias("two_" + dest)
                for source, dest in [
                    ("risk", "risk"),
                    ("return_hit", "return"),
                    ("joint", "joint"),
                    ("portfolio_return", "ret"),
                    ("cash", "cash"),
                    ("turnover", "turn"),
                    ("portfolio_range", "width"),
                    ("risk_cap", "cap"),
                ]
            ],
        )
        .collect()
    )


def extract_orders(report):
    output = []
    for person in report["results"]:
        for row in person["days"]:
            output.append(
                dict(
                    date=row["session"],
                    user=person["user"],
                    symbols=[h["symbol"] for h in row["holdings"]],
                    fill_weights=[h["weight"] for h in row["holdings"]],
                    fallback_held=row["submission_fallback"],
                    excess_return_target=person["excess_return"],
                    range_allowance=person["extra_volatility"],
                )
            )
    return checks(pl.DataFrame(output))


def verify_native_accounting(report, independent, sessions):
    names, dates, arrays = independent
    index = {s: i for i, s in enumerate(names)}
    selected = [dates.index(d) for d in sessions]
    start = selected[0] - 1
    basket = report["starting_baskets"][0]
    seed = [int(alias.rsplit("_", 1)[-1]) - 1 for alias in basket["symbols"]]
    value = basket["initial_dollars_per_name"]
    assert len(seed) == 5 and 5 * value == 100000
    initial = {"shares": {names[i]: value / arrays["close"][start, i] for i in seed}, "cash": 0.0}
    fills = arrays["ohlc4"][selected, :-1]
    audit_native(
        report,
        initial,
        names,
        sessions,
        selected,
        arrays["close"],
        fills,
        arrays["width"],
        report["results"],
    )
    for profile in report["results"]:
        cash = 0.0
        for fill, row in zip(fills, profile["days"], strict=True):
            trades = [q * fill[index[s]] for s, q in row["trades_shares"].items()]
            previous = cash
            cash -= sum(trades)
            nav = row["execution_nav"]
            turnover = (sum(abs(t) for t in trades) + abs(cash - previous)) / (2 * nav)
            np.testing.assert_allclose(
                [cash / nav, turnover],
                [row["cash_weight"], row["turnover_one_way"]],
                rtol=0,
                atol=2e-12,
            )


def statistics(pairs):
    rng = np.random.default_rng(329)
    day = (
        pairs.group_by("date")
        .agg(
            *[
                pl.col(arm + "_" + metric).mean()
                for arm in ("b", "two")
                for metric in ("joint", "risk", "return", "ret", "width", "cash", "turn")
            ]
        )
        .sort("date")
    )
    n = len(day)
    independent_dates = rng.integers(n, size=(20000, n))
    # Sample a whole day's 50 profiles jointly. The block sensitivity also preserves neighboring days.
    starts = rng.integers(n, size=(20000, (n + 4) // 5, 1))
    circular_blocks = ((starts + np.arange(5)) % n).reshape(-1, ((n + 4) // 5) * 5)[:, :n]
    summary = []
    for metric in ("joint", "risk", "return", "ret", "width", "cash", "turn"):
        a = day["b_" + metric].to_numpy()
        b = day["two_" + metric].to_numpy()
        delta = a - b
        wins = int((delta > 1e-12).sum())
        losses = int((delta < -1e-12).sum())
        lo, hi = np.quantile(delta[independent_dates].mean(axis=1), [0.025, 0.975])
        blo, bhi = np.quantile(delta[circular_blocks].mean(axis=1), [0.025, 0.975])
        summary.append(
            dict(
                metric=metric,
                b=a.mean(),
                two=b.mean(),
                difference=delta.mean(),
                date_cluster_low=lo,
                date_cluster_high=hi,
                block5_low=blo,
                block5_high=bhi,
                b_above_days=wins,
                b_below_days=losses,
                tied_days=n - wins - losses,
                sign_p=binomtest(wins, wins + losses).pvalue if wins + losses else 1.0,
            )
        )
    day.write_csv(HERE / "daily.csv")
    pl.DataFrame(summary).write_csv(HERE / "summary.csv")
    earnings_dates = list(json.loads((HERE / "design.json").read_bytes())["frozen_trigger_dates"])
    by_group = (
        pairs.with_columns(pl.col("date").is_in(earnings_dates).alias("research_trigger"))
        .group_by("research_trigger", "group")
        .agg(
            pl.len().alias("account_days"),
            pl.col("date").n_unique().alias("market_dates"),
            *[
                pl.col(arm + "_" + k).mean()
                for arm in ("b", "two")
                for k in ("joint", "risk", "return", "ret", "width", "cash", "turn")
            ],
        )
        .sort("research_trigger", "group")
    )
    by_group.write_csv(HERE / "profile_groups.csv")


def score():
    manager = LOCAL / "manager/B.json"
    report = json.loads(manager.read_bytes())
    assert report["transaction_cost_rate"] == 0 and report["starting_portfolios"] == 1
    assert report["arms"] == ["llm_with_range"] and report["target_profiles"] == 50
    core = metric_rows(report["strategy_account_days"], "b")
    pairs = join(core, comparator(), PROTOCOL)
    schema = pl.read_parquet_schema(ARCHIVE / "profile_pairs.parquet")
    pairs = pairs.select(list(schema)).cast(schema).sort("date", "user")
    assert len(pairs) == 1000 and pairs["date"].n_unique() == 20
    assert (
        sorted(pairs["date"].unique())
        == json.loads((INPUTS / "research_manifest.json").read_bytes())["prefix"]
    )
    order_book = extract_orders(report)
    independent = market(pl.read_parquet(LOW / "market.parquet"))
    frozen = dict(
        pl.read_parquet(LOW / "orders.parquet")
        .filter(pl.col("arm") == "range120_k2")
        .select("date", "symbols")
        .iter_rows()
    )
    seed = report["starting_baskets"][0]["symbols"]
    names, dates, arrays = independent
    verify_native_accounting(report, independent, sorted(pairs["date"].unique()))
    for d in pairs["date"].unique():
        i = dates.index(d)
        widths = arrays["width"][i - 120 : i, :-1]
        allowed = np.isfinite(widths[-60:]).all(axis=0)
        best = np.argsort(np.where(allowed, np.nanmean(widths, axis=0), np.inf), kind="stable")[:2]
        assert set(frozen[d].split(",")) == {names[j] for j in best}
    scenarios = []
    for fill, fee in [("ohlc4", 0), ("ohlc4", 5), ("open", 0), ("open", 5)]:
        for arm in ("b", "two"):
            revalued = replay(independent, order_book, frozen, seed, fill, fee, arm)
            assert revalued.select("date", "user").equals(pairs.select("date", "user"))
            if fill == "ohlc4" and fee == 0:
                for k in ("risk", "return", "joint", "ret"):
                    np.testing.assert_allclose(
                        revalued[arm + "_" + k], pairs[arm + "_" + k], rtol=0, atol=2e-12
                    )
            scenarios.append(
                dict(
                    fill=fill,
                    fee_bp=fee,
                    arm=arm,
                    **{
                        k: revalued[arm + "_" + k].mean()
                        for k in ("risk", "return", "joint", "stock_traded")
                    },
                    mean_month_return=revalued.group_by("user")
                    .agg(((pl.col(arm + "_ret") + 1).product() - 1).alias("r"))["r"]
                    .mean(),
                )
            )
    pairs.write_parquet(HERE / "profile_pairs.parquet")
    order_book.write_parquet(HERE / "free_orders.parquet")
    pl.DataFrame(scenarios).write_csv(HERE / "execution_sensitivity.csv")
    statistics(pairs)
    activation = HERE / "history/activation.json"
    if activation.exists():
        # Preserve the physical receipt set available when the B arm closed.
        receipt = HERE / "cost_receipts.parquet"
        assert sha(receipt) == json.loads(activation.read_bytes())["completed_b_receipt_sha256"]
        ledger = (
            pl.read_parquet(receipt)
            .group_by("status")
            .agg(
                pl.len().alias("requests"),
                (
                    (pl.col("billed_nanos").fill_null(0) + pl.col("unknown_reserved_nanos")).sum()
                    / 1e9
                ).alias("billed_or_reserved"),
            )
            .sort("status")
            .to_dicts()
        )
    else:
        with sqlite3.connect(LEDGER.resolve().as_uri() + "?mode=ro", uri=True) as db:
            ledger = [
                dict(status=s, requests=n, billed_or_reserved=u / 1e9)
                for s, n, u in db.execute(
                    "SELECT status,COUNT(*),SUM(COALESCE(charged_nanos,reserved_nanos)) FROM attempts GROUP BY status"
                )
            ]
    spec = json.loads((HERE / "design.json").read_bytes())
    audit = json.loads((INPUTS / "research_manifest.json").read_bytes())
    assert len(audit["verified_native"]) == 11 and len(audit["prefix"]) == 20
    total = sum(r["billed_or_reserved"] for r in ledger)
    assert total <= CAP
    write(
        HERE / "verification.json",
        dict(
            dates=len(audit["prefix"]),
            account_days=pairs.height,
            actual_research_dates=len(audit["verified_native"]),
            unchanged_no_trigger_dates=9,
            native_forecast_revisions=sum(r["changed"] for r in audit["verified_native"].values()),
            manager_fallbacks=order_book["fallback_held"].sum(),
            starting_basket=seed,
            independent_return_and_hit_replays=2000,
            native_nav_width_cap_cash_turnover_reconciliations=1000,
            paired_lookback_selection_checks=20,
            portfolio_sha256=sha(manager),
            forecast_sha256=sha(INPUTS / "research.csv"),
            comparator_account_days_sha256=sha(HERE.parents[1] / "e2/account_days.parquet"),
            comparator_selector=dict(
                month="2026-11", protocol=PROTOCOL, method="low120_pair", signal="none"
            ),
            independent_prices_sha256=sha(LOW / "market.parquet"),
            independently_checked_orders_sha256=sha(LOW / "orders.parquet"),
            pairs_sha256=sha(HERE / "profile_pairs.parquet"),
            orders_sha256=sha(HERE / "free_orders.parquet"),
            hard_cap_usd=spec["hard_cap_usd"],
            commitment_usd=total,
            physical_attempts=ledger,
        ),
    )


if __name__ == "__main__":
    score()
