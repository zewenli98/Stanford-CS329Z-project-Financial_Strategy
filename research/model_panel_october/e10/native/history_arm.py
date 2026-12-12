"""Preregister and independently score the conditional November history-only manager."""

import argparse
import json
import sqlite3

import numpy as np
import polars as pl
from scipy.stats import binomtest

from prepare_inputs import ARCH, CAP, HERE, INPUTS, LEDGER, LOCAL, MARKET, MODEL, sha, write
from score_study import LOW, extract_orders, market, metric_rows, verify_native_accounting

OUT = HERE / "history"
ACTIVATED_CAP = 3.15


def register():
    partial = json.loads((LOCAL / "manager/B-through-2026-11-18.json").read_bytes())
    reference = ARCH / "research_runs/october_22"
    historical = {}
    for arm in ("A", "B"):
        file = reference / (arm + "_free.json")
        data = json.loads(file.read_bytes())
        historical[arm] = dict(
            october_reported_cost_usd=data["portfolio_model_cost"], sha256=sha(file)
        )
    calendar = json.loads((INPUTS / "research_manifest.json").read_bytes())["prefix"]
    frozen = dict(
        month="2026-11",
        sessions=calendar,
        arm="llm_history_only",
        comparison="llm_with_range",
        model=MODEL,
        official_route="OpenAI only through OpenRouter",
        seed=329,
        protocol="native_free_cash_0bp",
        number_of_profiles=50,
        profiles=[
            dict(
                user=x["user"],
                group=x["group"],
                benchmark=x["benchmark"],
                excess_return=x["excess_return"],
                extra_volatility=x["extra_volatility"],
            )
            for x in partial["results"]
        ],
        starting_basket=partial["starting_baskets"],
        initial_capital=100000,
        positions="Original position caps and all native tools, same 100 candidates and index targets.",
        cash="Same free-cash protocol. The manager chooses its own portfolio on each arm.",
        execution="Continuous separate shares and cash from the same seed, OHLC4, zero fees, monthly reset.",
        treatment="History-only A gets the native trailing market and synthetic account contexts; its signal panel is empty. B gets those contexts and the archived research forecasts. Later holdings and memories evolve within each arm.",
        primary="Mean B minus A joint goal hit per matched account-day. Full 20-date, 50-account pairing. Also report risk hit, return hit, cash, turnover, width, average account-month compound return and unadjusted date sign tests.",
        uncertainty="Paired trading-date bootstrap, 20,000 draws, seed 329 and a circular block-of-5-date sensitivity; paired two-sided exact date sign test omits ties.",
        market_files={
            str(p.name): sha(p)
            for p in [MARKET / "daily_bars.parquet", MARKET / "adjusted_portfolio.parquet"]
        },
        b_signal_sha256=sha(INPUTS / "research.csv"),
        b_design_sha256=sha(HERE / "design.json"),
        original_engine_sha256=sha(ARCH / "scripts/run_llm_portfolio_rebalance.py"),
        prior_month_cost_reference=historical,
        same_combined_cap_usd=CAP,
        start_condition="B fully scored and cost reconciled; conditional activation requires confirmation. No separate funding allocation.",
        initial_b_13_session_report_sha256=sha(LOCAL / "manager/B-through-2026-11-18.json"),
    )
    assert len(calendar) == 20 and len(frozen["profiles"]) == 50
    path = OUT / "design.json"
    if path.exists():
        assert json.loads(path.read_bytes()) == frozen
    write(path, frozen)


def verify_registration():
    spec = json.loads((OUT / "design.json").read_bytes())
    b = json.loads((HERE / "verification.json").read_bytes())
    stem = LOCAL / "manager/B.json"
    assert b["account_days"] == 1000 and sha(stem) == b["portfolio_sha256"]
    assert sha(INPUTS / "research.csv") == spec["b_signal_sha256"]
    assert all(sha(MARKET / name) == digest for name, digest in spec["market_files"].items())
    assert spec["same_combined_cap_usd"] == CAP and spec["model"] == MODEL
    assert sha(ARCH / "scripts/run_llm_portfolio_rebalance.py") == spec["original_engine_sha256"]


def activate():
    verify_registration()
    spec = json.loads((OUT / "design.json").read_bytes())
    closure = json.loads((HERE / "cost.json").read_bytes())
    assert (
        closure["confirmed_official"] == closure["physical"] == 3161
        and not closure["unknown_reserved_usd"]
    )
    assert abs(closure["committed_usd"] - 2.44222549) < 1e-10
    rates = spec["prior_month_cost_reference"]
    expected = (
        closure["billed_usd"]["manager"]
        * rates["A"]["october_reported_cost_usd"]
        / rates["B"]["october_reported_cost_usd"]
    )
    # The subsequent activation tightened the authorization, leaving the preregistered design intact.
    limit = 3150000000
    signature = f"WHEN (SELECT COALESCE(SUM(COALESCE(charged_nanos,reserved_nanos)),0) FROM attempts) + NEW.reserved_nanos > {limit}"
    with sqlite3.connect(LEDGER, timeout=30) as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TRIGGER IF NOT EXISTS november_combined_315 BEFORE INSERT ON attempts "
            + signature
            + " BEGIN SELECT RAISE(ABORT,'November total request cap $3.15'); END"
        )
        trigger = db.execute(
            "SELECT sql FROM sqlite_master WHERE name='november_combined_315'"
        ).fetchone()[0]
        assert (
            signature in trigger
            and db.execute(
                "SELECT SUM(COALESCE(charged_nanos,reserved_nanos)) FROM attempts"
            ).fetchone()[0]
            <= limit
        )
    receipt = dict(
        preregistered_design_sha256=sha(OUT / "design.json"),
        original_registered_ceiling_usd=CAP,
        activated_combined_cap_usd=ACTIVATED_CAP,
        previous_november_actual_usd=closure["committed_usd"],
        maximum_additional_a_usd=round(ACTIVATED_CAP - closure["committed_usd"], 8),
        historic_ratio_estimated_usd=expected,
        actual_november_b_manager_usd=closure["billed_usd"]["manager"],
        physical_ledger="local/meter.sqlite",
        guard="november_combined_315",
        completed_b_receipt_sha256=sha(HERE / "cost_receipts.parquet"),
        authorization="Confirmed after final B scoring: original native Luna history-only A, all 20 November dates and 50 simulated goals, same official route, same seed/cash/fills, cumulative physical budget reduced to $3.15 including unreceipted calls.",
    )
    output = OUT / "activation.json"
    if output.exists():
        assert json.loads(output.read_bytes()) == receipt
    write(output, receipt)


def score():
    from index_traces import index
    from verify_cost import verify

    verify_registration()
    actual = json.loads((LOCAL / "history_manager/A.json").read_bytes())
    b = json.loads((LOCAL / "manager/B.json").read_bytes())
    spec = json.loads((OUT / "design.json").read_bytes())
    assert actual["arms"] == ["llm_history_only"] and actual["signal_arm"] == "A"
    assert actual["transaction_cost_rate"] == 0 and actual["cash_rule"] == "free"
    assert actual["starting_baskets"] == b["starting_baskets"] == spec["starting_basket"]
    assert actual["model"] == b["model"] == MODEL
    for k in ("seed", "capital", "fill_price", "max_position_weight", "market_files", "users"):
        assert actual["october_signature"][k] == b["october_signature"][k]
    for p, v in zip(actual["results"], spec["profiles"], strict=True):
        assert all(p[k] == value for k, value in v.items())
    a = metric_rows(actual["strategy_account_days"], "a")
    reference = pl.read_parquet(HERE / "profile_pairs.parquet")
    pairs = reference.join(a, on=["date", "user", "group"], validate="1:1")
    assert pairs.height == 1000 and a["date"].n_unique() == 20
    verify_native_accounting(
        actual, market(pl.read_parquet(LOW / "market.parquet")), spec["sessions"]
    )
    np.testing.assert_allclose(pairs["b_cap"], pairs["a_cap"], rtol=0, atol=2e-12)
    pairs.write_parquet(OUT / "profile_pairs.parquet")
    extract_orders(actual).write_parquet(OUT / "orders.parquet")
    metrics = ["joint", "risk", "return", "ret", "width", "cash", "turn"]
    dated = (
        pairs.group_by("date")
        .agg(*[pl.col(arm + "_" + m).mean() for arm in ("a", "b") for m in metrics])
        .sort("date")
    )
    dated.write_csv(OUT / "daily.csv")
    rng = np.random.default_rng(329)
    d = len(dated)
    draws = rng.integers(d, size=(20000, d))
    blocks = ((rng.integers(d, size=(20000, 4, 1)) + np.arange(5)) % d).reshape(-1, d)
    rows = []
    for m in metrics:
        av, bv = dated["a_" + m].to_numpy(), dated["b_" + m].to_numpy()
        delta = bv - av
        lo, hi = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
        blo, bhi = np.quantile(delta[blocks].mean(axis=1), [0.025, 0.975])
        w, l = int((delta > 1e-12).sum()), int((delta < -1e-12).sum())
        rows.append(
            dict(
                metric=m,
                history_a=av.mean(),
                research_b=bv.mean(),
                b_minus_a=delta.mean(),
                date95_low=lo,
                date95_high=hi,
                block5_low=blo,
                block5_high=bhi,
                b_above_days=w,
                b_below_days=l,
                ties=d - w - l,
                sign_p=binomtest(w, w + l).pvalue if w + l else 1.0,
            )
        )
    pl.DataFrame(rows).write_csv(OUT / "summary.csv")
    verify(OUT)
    index(OUT)
    write(
        OUT / "verification.json",
        dict(
            sessions=20,
            paired_account_days=1000,
            independent_navs_and_grades=1000,
            report_sha256=sha(LOCAL / "history_manager/A.json"),
            pairs_sha256=sha(OUT / "profile_pairs.parquet"),
            pairs_b_control_sha256=sha(HERE / "profile_pairs.parquet"),
            a_fallbacks=sum(r["submission_fallback"] for r in actual["strategy_account_days"]),
            terminal_average={
                arm: pairs.group_by("user")
                .agg(((1 + pl.col(arm + "_ret")).product() - 1).alias("ret"))["ret"]
                .mean()
                for arm in ("a", "b")
            },
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["register", "activate", "score"])
    {"register": register, "activate": activate, "score": score}[parser.parse_args().stage]()
