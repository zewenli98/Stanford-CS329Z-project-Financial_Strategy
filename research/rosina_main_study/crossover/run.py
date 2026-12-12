"""Paired one-session experiments. Run without --live to score saved decisions offline."""

import argparse
import csv
import hashlib
import json
import random
import sqlite3
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
import numpy as np
from openai import OpenAI

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
ARCHIVE = ROOT / "tmp/rosina-optimization"
RUNS = ARCHIVE / "research_runs"
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ARCHIVE / "scripts")]
import run_llm_portfolio_days as days  # noqa: E402
import run_llm_portfolio_rebalance as rebalance  # noqa: E402
from paired_portfolio_client import PortfolioTransport  # noqa: E402
from research_openrouter import ENDPOINT, OpenRouterResearch  # noqa: E402

ARMS = ("A", "B0", "B", "B0_repeat")
FOLDER = ROOT / "runs/rosina-main-study-crossover"
CASH_RULE = (
    "For this experiment the account mandate requires exactly 20% cash at the fill. "
    "Submit stock weights totaling exactly 0.80 across two to five stock IDs, "
    "with no individual weight above 0.40."
)


class RecoveryTransport(PortfolioTransport):
    """Retain the three inconclusive pre-recovery attempts for each affected wire."""

    def _reserve(self, digest, reserved):
        with sqlite3.connect(self.ledger._ledger_path) as db:
            prior = db.execute(
                "SELECT status FROM attempts WHERE digest IN (?,?,?) AND rowid <= 33",
                (digest, digest + ":retry1", digest + ":retry2"),
            ).fetchall()
        if prior == [("portfolio_billing_unknown",)] * 3:
            digest += ":verified-route"
        return super()._reserve(digest, reserved)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def inputs(user_ids=None):
    days.BARS = RUNS / "october_22/rosina_prices_retry.parquet"
    if not days.BARS.is_file():
        raise FileNotFoundError(days.BARS)
    stocks = sorted(days.pool_symbols())
    names = stocks + ["^GSPC"]
    bars = days._load_bars(set(stocks))
    sessions = bars["close"]["session"].to_list()
    close, high, low = [bars[c].select(names).to_numpy() for c in ("close", "high", "low")]
    ranges = (high - low) / low
    daily = close[1:] / close[:-1] - 1
    aliases = rebalance.company_aliases(stocks)
    rng = random.Random(329)
    profiles = days.user_grid()
    users = sorted(
        rng.sample(profiles[:10], 2) + rng.sample(profiles[10:], 8), key=lambda u: u["user"]
    )
    if user_ids is not None:
        users = [u for u in profiles if u["user"] in user_ids]
    all_days = {}
    hashes = {}
    for month in ("2026-08", "2026-09", "2026-10"):
        base = (
            RUNS / "october_22"
            if month == "2026-10"
            else RUNS / "risk80/net50/agentic_multimonth" / month
        ) / "forecast_inputs"
        meta = json.loads((base / "manifest.json").read_bytes())["dates"]
        panel = base / "rebuilt_forecasts.csv"
        hashes[month] = hashlib.sha256(panel.read_bytes()).hexdigest()
        recorded = json.loads((base / "rebuilt_forecasts_manifest.json").read_bytes())
        assert recorded["panel_sha256"] == hashes[month]
        with panel.open(encoding="utf-8-sig", newline="") as fh:
            rows_by_day = defaultdict(dict)
            for row in csv.DictReader(fh):
                table = rows_by_day[row["target_session"]]
                assert row["symbol"] not in table
                table[row["symbol"]] = row
        for i, session in enumerate(sessions):
            tag = str(session)
            if tag not in meta or not meta[tag]["original_research_triggered"]:
                continue
            info = meta[tag]
            assert str(sessions[i - 1]) == info["last_market_session"]
            signals = rows_by_day[tag]
            assert set(signals) == set(stocks)
            window, widths = daily[i - 61 : i - 1], ranges[i - 60 : i]
            eligible = rebalance._history_columns(window, widths, close[i - 1], stocks)
            history = days._stock_rows(window, widths, stocks, eligible)
            (basket,) = rebalance._seed_portfolios(history, 1, 329)
            previous = dict(zip(stocks, close[i - 1, :-1], strict=True))
            seed = {s: 0.16 for s in basket}
            state = {
                "shares": {s: 100_000 * w / previous[s] for s, w in seed.items()},
                "cash": 20_000.0,
            }
            profiles_for_day = [
                dict(
                    rebalance._user_context(
                        u, state, rebalance.AllocationMemory(), stocks, close[i - 1], aliases
                    ),
                    max_position_weight=0.40,
                )
                for u in users
            ]
            pools = {"A": rebalance.mask_rows(history, aliases)}
            for arm, value, rank in [
                ("B0", "baseline_range", "baseline_rank"),
                ("B", "predicted_range", "range_rank"),
            ]:
                candidates = [
                    dict(
                        r,
                        predicted_range=float(signals[r["symbol"]][value]),
                        range_rank=int(signals[r["symbol"]][rank]),
                    )
                    for r in history
                ]
                pools[arm] = rebalance.mask_rows(candidates, aliases)
            unscaled = {s: float(row["baseline_range"]) for s, row in signals.items()}
            for event in info["earnings_adjustments"]:
                ticker = event["symbol"].replace(".", "-")
                assert np.isclose(unscaled[ticker], event["baseline"], rtol=0, atol=1e-12)
                unscaled[ticker] = event["history_baseline"]
            rank = {
                s: i for i, s in enumerate(sorted(unscaled, key=lambda s: (-unscaled[s], s)), 1)
            }
            pools["H20"] = rebalance.mask_rows(
                [
                    dict(r, predicted_range=unscaled[r["symbol"]], range_rank=rank[r["symbol"]])
                    for r in history
                ],
                aliases,
            )
            fills = rebalance._fill_prices(stocks, [session], close[i : i + 1])[0]
            all_days[tag] = dict(
                session=session,
                profiles=profiles_for_day,
                pools=pools,
                state=state,
                seed=seed,
                previous=previous,
                fills=dict(zip(stocks, fills, strict=True)),
                close=dict(zip(stocks, close[i, :-1], strict=True)),
                realized=dict(zip(stocks, ranges[i, :-1], strict=True)),
                index=(daily[i - 1, -1], ranges[i, -1]),
                index_stats={"^GSPC": (window[:, -1].mean(), widths[:, -1].mean())},
                n_changed=sum(
                    r["baseline_range"] != r["predicted_range"] for r in signals.values()
                ),
            )
    return all_days, users, aliases, hashes


def ask(job, clients, aliases, order_dir=None):
    tag, arm, d = job
    source = "B0" if arm == "B0_repeat" else arm
    seed = 330 if arm == "B0_repeat" else 329
    rows = d["pools"][source]
    universe = {r["symbol"] for r in rows}
    inverse = {v: k for k, v in aliases.items()}
    users = d["profiles"]
    # Every arm receives the same account context and cash instruction. Only the
    # B0 repeat uses a different sampling seed; the other three share a seed.
    orders, trace = days._ask_model(
        clients[seed],
        d["session"],
        d["index_stats"],
        rows,
        users,
        universe,
        {u["user"]: u["history"] + "\n" + CASH_RULE for u in users},
        range_signal=source != "A",
    )
    selected = {int(o["user"]): o for o in orders if isinstance(o, dict) and "user" in o}
    result = {}
    for u in users:
        weights = days._accepted_weights(selected.get(u["user"], {}), universe)
        accepted = (
            2 <= len(weights) <= 5
            and max(weights.values(), default=0) <= 0.4 + 1e-10
            and abs(sum(weights.values()) - 0.8) <= 1e-8
        )
        # A failed submission gets the common five-stock 80/20 target at fill.
        # No stock suggestion or performance outcome is used to repair orders.
        result[str(u["user"])] = {
            "valid": accepted,
            "weights": {inverse[k]: v * 0.8 / sum(weights.values()) for k, v in weights.items()}
            if accepted
            else d["seed"],
        }
    record = {
        "date": tag,
        "arm": arm,
        "orders": result,
        "submitted": trace["submitted"],
        "usage": trace["usage"],
        "seed_basket": list(d["seed"]),
    }
    write_json((order_dir or FOLDER / "orders") / f"{tag}_{arm}.json", record)
    return tag, arm


def summarize(rows, comparisons):
    by_cell = defaultdict(dict)
    for r in rows:
        by_cell[r["date"], r["user"]][r["arm"]] = r
    fields = ("joint", "range_hit", "return_hit")
    for treated, control in comparisons:
        for valid_only in (False, True):
            diff = defaultdict(list)
            for (tag, _), arms in by_cell.items():
                b, a = arms[treated], arms[control]
                if valid_only and not (b["valid"] and a["valid"]):
                    continue
                diff[tag].append([int(b[f]) - int(a[f]) for f in fields])
            if not diff:
                continue
            totals = np.array([np.sum(z, axis=0) for z in diff.values()])
            ns = np.array([len(z) for z in diff.values()])
            rng = np.random.default_rng(329)
            draw = rng.integers(len(ns), size=(10_000, len(ns)))
            sims = totals[draw].sum(1) / ns[draw].sum(1)[:, None]
            for j, f in enumerate(fields):
                yield dict(
                    contrast=f"{treated}-{control}",
                    metric=f,
                    valid_only=valid_only,
                    dates=len(ns),
                    matched_accounts=int(ns.sum()),
                    diff_pp=100 * totals[:, j].sum() / ns.sum(),
                    lo_pp=100 * np.quantile(sims[:, j], 0.025),
                    hi_pp=100 * np.quantile(sims[:, j], 0.975),
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live", action="store_true")
    args = p.parse_args()
    dates, users, aliases, hashes = inputs()
    merged = OUT / "decisions.json"
    manifest = {
        "protocol": "every earnings-trigger session of August, September and October 2026",
        "sessions": list(dates),
        "profiles": users,
        "frozen_signal_sha256": hashes,
        "priced_transport_cap_usd": 8,
        "portfolio_model": days.MODEL,
    }
    write_json(OUT / "design.json", manifest)
    print("Sessions", len(dates), "conversations", len(dates) * len(ARMS), flush=True)
    if args.live:
        ledger = OpenRouterResearch(ROOT / ".env", FOLDER / "meter.sqlite3", 8)
        clients = {}
        for seed in (329, 330):
            transport = RecoveryTransport(ledger, seed)
            clients[seed] = OpenAI(
                api_key="metered-locally",
                base_url=ENDPOINT.removesuffix("/chat/completions"),
                max_retries=0,
                http_client=httpx.Client(transport=httpx.MockTransport(transport.request)),
            )
        jobs = [
            (tag, arm, d)
            for tag, d in dates.items()
            for arm in ARMS
            if not (FOLDER / "orders" / f"{tag}_{arm}.json").exists()
        ]
        # Finish one real conversation before allowing parallel chargeable calls.
        if jobs:
            print(
                "Verified a completed portfolio conversation:",
                ask(jobs.pop(0), clients, aliases),
                flush=True,
            )
        with ThreadPoolExecutor(max_workers=10) as ex:
            futures = [ex.submit(ask, job, clients, aliases) for job in jobs]
            for n, f in enumerate(as_completed(futures), 1):
                try:
                    f.result()
                except Exception:
                    for pending in futures:
                        pending.cancel()
                    raise
                if n % 12 == 0:
                    print("Completed", n, "of", len(jobs), ledger.summary(), flush=True)
        write_json(OUT / "cost.json", ledger.summary())
        records = [
            json.loads((FOLDER / "orders" / f"{tag}_{arm}.json").read_bytes())
            for tag in dates
            for arm in ARMS
        ]
        write_json(merged, records)
    score(json.loads(merged.read_bytes()), dates, users, OUT)


def score(records, dates, users, out, arms=ARMS, comparisons=None):
    assert len(records) == len(dates) * len(arms)
    assert {(r["date"], r["arm"]) for r in records} == {(d, a) for d in dates for a in arms}
    scores = []
    for rec in records:
        d = dates[rec["date"]]
        assert rec["seed_basket"] == list(d["seed"])
        for u in users:
            order = rec["orders"][str(u["user"])]
            assert abs(sum(order["weights"].values()) - 0.8) < 1e-10
            _, _, stat = rebalance.execute_open(
                d["state"],
                order["weights"],
                d["previous"],
                d["fills"],
                d["close"],
                d["realized"],
                *d["index"],
                u,
            )
            assert abs(stat["cash_weight"] - 0.2) < 1e-10
            scores.append(
                dict(
                    date=rec["date"],
                    arm=rec["arm"],
                    user=u["user"],
                    group=u["group"],
                    valid=order["valid"],
                    joint=stat["both_hit"],
                    range_hit=stat["volatility_hit"],
                    return_hit=stat["return_hit"],
                    portfolio_range=stat["portfolio_range"],
                    portfolio_return=stat["portfolio_return"],
                    turnover=stat["turnover_one_way"],
                    joint_5bp=stat["cost_sensitivity"]["5"]["both_hit"],
                )
            )
    save_csv(out / "account_days.csv", scores)
    if comparisons is None:
        comparisons = [("B0", "A"), ("B", "B0"), ("B", "A"), ("B0_repeat", "B0")]
    if comparisons:
        save_csv(out / "contrasts.csv", list(summarize(scores, comparisons)))
    print("Submission fallbacks", Counter(r["arm"] for r in scores if not r["valid"]))
    for arm in arms:
        arm_rows = [r for r in scores if r["arm"] == arm]
        print(
            arm,
            {f: np.mean([r[f] for r in arm_rows]) for f in ("joint", "range_hit", "return_hit")},
        )


if __name__ == "__main__":
    main()
