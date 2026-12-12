"""Score the longest consecutive prefix supported by verified full-universe Rosina research."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

import numpy as np
import score_risk80_net as native
from merge_october_research_days import merge
from net50_event_orders import atomic_lines
from october_portfolio_study import atomic_json
from run_llm_portfolio_days import ROOT

BASE = ROOT / "research_runs/risk80/net50/agentic_multimonth"
RESEARCH = ROOT / "research_runs/as26"
HISTORY = ROOT / "research_runs/october_22/rosina_prices_retry.parquet"
NAME = "rosina_live_exact"


def export(path, month):
    report = json.loads(path.read_bytes())
    if report["transaction_cost_rate"] != 0.0005 or report["cash_rule"] != "exact20":
        raise ValueError("Unexpected fee or cash at fill")
    rows = sorted(report["strategy_account_days"], key=lambda r: (r["session"], r["user"]))
    mk = native.market()
    ids = [i for i, d in enumerate(mk[0]) if str(d).startswith(month)]
    if len(rows) != 50 * len(ids) or any(abs(r["cash_weight"] - 0.2) > 1e-12 for r in rows):
        raise ValueError("Incomplete 50-account month or inexact cash at fill")
    orders = [
        {
            "date": r["session"],
            "user_id": r["user"],
            "strategy": NAME,
            "weights": r["fill_stock_weights"],
        }
        for r in rows
    ]
    output = path.parent / "rosina_orders.jsonl"
    atomic_lines(output, orders)
    books = native.orders([output], mk[1])
    replay = native.replay(books[NAME], mk, ids, "ohlc4").sort("date", "user")
    for c, k in [
        ("ret5", "portfolio_return"),
        ("turn5", "turnover_one_way"),
        ("risk", "volatility_hit"),
        ("joint5", "both_hit"),
    ]:
        np.testing.assert_allclose(replay[c].to_numpy(), [r[k] for r in rows], atol=1e-12, rtol=0)
    stats = native.stats(replay)
    atomic_json(
        path.parent / "rosina_native_audit.json",
        {
            "month": month,
            "strategy": NAME,
            "direct_and_replayed_agree_to": 1e-12,
            "model_reported_cost_usd": report["portfolio_model_cost"],
            "missing_submissions": report["october_summary"]["missing_submission_holds"],
            "starting_baskets": report["starting_baskets"],
            "native_metrics": stats,
        },
        indent=2,
    )
    return stats


def run(month, *, live):
    folder = BASE / month
    base = folder / "forecast_inputs"
    meta = json.loads((base / "manifest.json").read_bytes())
    expected = sorted(meta["dates"])
    dirs = []
    for d in expected:
        audit = RESEARCH / "audits" / (d + ".json")
        if audit.is_file() and json.loads(audit.read_bytes()).get("ok_to_import") is True:
            dirs.append(RESEARCH / "native" / d)
    panel = merge(dirs, baseline_dir=base, output=base)
    prefix = panel["continuous_prefix"]
    if not prefix:
        print(month, "awaiting", panel["first_missing_session"], flush=True)
        return False
    full = prefix == expected
    report = (
        folder / "rosina_native_exact.json" if full else folder / "prefix" / (prefix[-1] + ".json")
    )
    print(month, len(prefix), "verified consecutive sessions through", prefix[-1], flush=True)
    if not live:
        return full
    args = [
        sys.executable,
        "-B",
        str(ROOT / "scripts/run_llm_portfolio_rebalance.py"),
        "--study-month",
        month,
        "--october-arm",
        "B",
        "--october-cash",
        "exact20",
        "--signal-panel",
        str(base / "rebuilt_forecasts.csv"),
        "--portfolio-bars",
        str(HISTORY),
        "--portfolio-client",
        "rosina_exact_cash:make_multimonth_client",
        "--workers",
        "5",
        "--output",
        str(report),
        "--batch-dir",
        str(folder / "batches"),
    ]
    if not full:
        args.extend(["--october-through", prefix[-1]])
    subprocess.run(args, cwd=ROOT, check=True)
    if full:
        stats = export(report, month)
        print(month, stats["risk_hits"], stats["n"], stats["costs"]["5"], flush=True)
    return full


def watch(month):
    previous = None
    while True:
        audits = sorted((RESEARCH / "audits").glob(month + "-??.json"))
        revision = [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in audits]
        if revision != previous:
            try:
                complete = run(month, live=True)
            except json.JSONDecodeError:
                # The upstream writer is still finalizing its latest audit JSON.
                print(month, "waiting for a complete upstream receipt", flush=True)
            else:
                if complete:
                    return
                previous = revision
        time.sleep(30)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--month", choices=("2026-08", "2026-09"), required=True)
    p.add_argument(
        "--live",
        action="store_true",
        help="Run the metered portfolio within its $5 shared study allowance",
    )
    p.add_argument(
        "--watch",
        action="store_true",
        help="Process newly verified upstream days until the registered month is complete",
    )
    a = p.parse_args()
    if a.watch:
        if not a.live:
            p.error("--watch requires --live")
        watch(a.month)
    else:
        run(a.month, live=a.live)
