"""Roll fifty October simulated accounts with real constrained premarket portfolio choices."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl
from financial_strategy.portfolio.paired import execute_open
from financial_strategy.portfolio.procedure import company_aliases
from october_portfolio_study import atomic_json
from replay_october_cash_orders import market_inputs, summarize
from research_openrouter import OpenRouterResearch, _wire
from run_llm_portfolio_days import MODEL, user_grid
from run_llm_portfolio_rebalance import ROOT, _initial_state, _json_ready, _weights
from study_risk80_allocator import PRIMARY, load_market, plans


OCT = ROOT / "research_runs/october_22"
LIVE = ROOT / "research_runs/risk80/live"
BARS = OCT / "rosina_prices_retry.parquet"
FILL_BARS = ROOT / "data/2023-11-01_2026-10-30/market/daily_bars.parquet"
SIGNAL = OCT / "forecast_inputs/rebuilt_forecasts.csv"
HARX = ROOT / "research_runs/allocation_signal_robust_harx_evt_shrink.parquet"
LEDGER = ROOT / "research_runs/api_budget.sqlite3"
MENU = {
    "R2": "Two lowest trailing robust ranges; 40% each. Score averages the trailing 20-session "
          "median and the central 80% mean of 60 sessions.",
    "H2": "Two lowest robust HAR-X forecast ranges incorporating historical earnings-event "
          "shrinkage; 40% each.",
    "H5": "Five lowest ranges under the same robust HAR-X forecast; 16% each.",
}
INSTRUCTION = (
    "Before the regular session opens, choose exactly one allowed stock basket for each "
    "simulated account. Every basket invests 80% and holds 20% cash. Prioritize meeting "
    "the account's daily range ceiling (the S&P 500 session range plus its fixed allowance, "
    "floored at zero). Also seek the account's daily return target (S&P 500 return plus "
    "its fixed spread). Assess each account separately using only this premarket packet. "
    "Session range is (high minus low) / low; portfolio risk is the weighted sum of stock "
    "ranges. All financial quantities except NAV are fractions, e.g. 0.01 means 1%. "
    "Native B rank 1 is the LARGEST predicted range in the 100-name pool. Neither today's "
    "market return nor today's market range is known. Your selection is binding. Return "
    "one option code per requested account, matching every account key exactly."
)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def json_read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    atomic_json(path, value, default=_json_ready, indent=2)


def prepare():
    stocks, dates, closes, widths, returns = load_market(BARS)
    days = [str(d) for d in dates]
    aliases = company_aliases(stocks)
    native = pl.read_csv(SIGNAL).to_dicts()
    b = {(r["target_session"], r["symbol"]): r for r in native}
    harx_rows = pl.read_parquet(HARX, columns=["session", "symbol", "predicted_range"]).filter(
        pl.col("session").cast(pl.String).str.starts_with("2026-10")
    ).to_dicts()
    harx = {(str(r["session"]), r["symbol"]): r["predicted_range"] for r in harx_rows}
    october = [d for d in days if d.startswith("2026-10")]
    universe = {(d, s) for d in october for s in stocks}
    if len(october) != 22 or len(stocks) != 100 or len(native) != 2200 or len(harx_rows) != 2200:
        raise ValueError("Incomplete October inputs")
    if b.keys() != universe or harx.keys() != universe:
        raise ValueError("Forecast sources differ in date or stock coverage")
    return stocks, aliases, make_packets(
        october, days, stocks, aliases, closes, widths, returns, b, harx,
    )


def make_packets(sessions, days, stocks, aliases, closes, widths, returns, b, harx,
                 signal_label="native_B"):
    prepared = {}
    for d in sessions:
        i = days.index(d)
        native_order = sorted(stocks, key=lambda s: b[d, s]["range_rank"])
        if [b[d, s]["range_rank"] for s in native_order] != list(range(1, 101)) or any(
            b[d, s]["predicted_range"] < b[d, t]["predicted_range"]
            for s, t in zip(native_order, native_order[1:])
        ):
            raise ValueError("Native B rank convention or coverage changed")
        ranked = sorted(stocks, key=lambda s: (harx[d, s], s))
        best = plans(widths, closes, returns, i, [0.0])[PRIMARY][0.0]
        orders = {
            "R2": {stocks[j]: 0.4 for j in best},
            "H2": {s: 0.4 for s in ranked[:2]},
            "H5": {s: 0.16 for s in ranked[:5]},
        }
        components = {}
        for s in sorted(set().union(*orders.values())):
            j = stocks.index(s)
            components[aliases[s]] = {
                signal_label + "_range": b[d, s]["predicted_range"],
                signal_label + "_rank": b[d, s]["range_rank"],
                "HARX_range": harx[d, s],
                "median_range_past_20": float(np.median(widths[i - 20:i, j])),
                "mean_daily_return_past_20": float(returns[i - 20:i, j].mean()),
                "previous_session_return": float(returns[i - 1, j]),
            }
        packet = {
            "session": d, "latest_price_session": days[i - 1],
            "market_median_range_past_20": float(np.median(widths[i - 20:i, -1])),
            "market_mean_return_past_20": float(returns[i - 20:i, -1].mean()),
            "menu": {
                name: {aliases[s]: w for s, w in order.items()} for name, order in orders.items()
            },
            "components": components,
        }
        _wire(packet)  # Reject nonfinite input before any request.
        prepared[d] = (orders, packet)
    return prepared


def request_args(packet, profiles, states, history, stocks, aliases, previous,
                 instruction=INSTRUCTION, menu=MENU):
    prices = np.array([previous[s] for s in stocks])
    accounts = {}
    for profile in profiles:
        uid = profile["user"]
        weights, cash_weight, nav = _weights(states[uid], stocks, prices)
        accounts[str(uid)] = {
            "group": profile["group"], "return_spread": profile["excess_return"],
            "range_allowance": profile["extra_volatility"], "previous_close_NAV": round(nav, 4),
            "cash_weight": round(cash_weight, 8),
            "previous_close_weights": {aliases[s]: round(w, 8) for s, w in sorted(weights.items())},
            "recent_own_outcomes": history[uid][-5:],
        }
        if "recommended_by_allowance_bp" in packet:
            allowance = str(round(profile["extra_volatility"] * 10000))
            accounts[str(uid)]["premarket_recommendation"] = packet["recommended_by_allowance_bp"][allowance]
    schema = {
        "type": "object", "additionalProperties": False, "required": list(accounts),
        "properties": {u: {"type": "string", "enum": list(packet["menu"])} for u in accounts},
    }
    messages = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": _wire({
            "strategies": menu, "premarket": packet, "accounts": accounts
        }).decode()},
    ]
    return messages, schema


def select(ledger, batch_path, messages, schema, repair_cap=None, initial_limit=1200, sampling_seed=None):
    request_hash = hashlib.sha256(_wire([MODEL, messages, schema, initial_limit, sampling_seed])).hexdigest()
    existing = json_read(batch_path) if batch_path.is_file() else None
    if existing:
        if (existing["request_hash"] != request_hash or
            datetime.now(timezone.utc) - datetime.fromisoformat(existing["at_utc"]) > timedelta(days=7)):
            raise RuntimeError("Stored batch changed or is older than seven days")
        return existing
    attempts = []
    for attempt in range(1, 5 if repair_cap else 4):
        sent = messages if attempt == 1 else [*messages, {
            "role": "user",
            "content": f"Resubmit the ten account selections using only the allowed codes (attempt {attempt}).",
        }]
        token_limit = repair_cap if attempt == 4 else initial_limit
        result = ledger.complete(MODEL, sent, schema=schema, max_tokens=token_limit, seed=sampling_seed)
        evidence = {k: v for k, v in result.items() if k != "data"}
        if result["status"] == "previous_invalid_output" and result["generation_id"]:
            with sqlite3.connect(f"file:{LEDGER.as_posix()}?mode=ro", uri=True) as db:
                cost = db.execute("SELECT charged_nanos FROM attempts WHERE generation_id=? AND model=?",
                                  (result["generation_id"], MODEL)).fetchall()
            if len(cost) != 1 or cost[0][0] is None:
                raise RuntimeError("Missing charge for earlier invalid output")
            evidence.update(status="invalid_output", cost_usd=cost[0][0] / 1e9)
        if token_limit != 1200:
            evidence["max_tokens"] = token_limit
        attempts.append(evidence)
        success = result["status"] in ("ok", "cached")
        if success:
            choices = result["data"]
            if set(choices) != set(schema["required"]) or any(
                choice not in schema["properties"][u]["enum"] for u, choice in choices.items()
            ):
                raise ValueError("Invalid model assignment")
            with sqlite3.connect(f"file:{LEDGER.as_posix()}?mode=ro", uri=True) as db:
                receipt = db.execute(
                    "SELECT digest,charged_nanos FROM attempts WHERE generation_id=? AND model=?",
                    (result["generation_id"], MODEL),
                ).fetchall()
            if len(receipt) != 1 or receipt[0][1] is None:
                raise RuntimeError("Missing unique paid model receipt")
            record = {
                "model": MODEL, "request_hash": request_hash, "wire_sha256": receipt[0][0],
                "charged_nanos": receipt[0][1], "at_utc": datetime.now(timezone.utc).isoformat(),
                "schema": schema, "messages": sent, "choices": choices, "attempts": attempts,
            }
            write(batch_path, record)
            return record
        write(batch_path.with_suffix(".attempts.json"), attempts)
        if result["status"] not in ("invalid_output", "previous_invalid_output"):
            raise RuntimeError(f"Model call stopped: {result['status']}")
    raise RuntimeError("Model failed to submit its own choices within the allowed attempts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--budget", required=False, default="10")
    args = parser.parse_args()
    stocks, aliases, daily = prepare()
    market_stocks, initial, market = market_inputs(BARS)
    if stocks != market_stocks or list(daily) != list(market):
        raise ValueError("Signal and execution windows disagree")
    src = json_read(OCT / "B_free.json")
    seed_aliases = src["starting_baskets"][0]["symbols"]
    inverse = {a: s for s, a in aliases.items()}
    seed = [inverse[a] for a in seed_aliases]
    run_window(stocks, aliases, daily, market, initial, seed, LIVE, args.live, args.budget,
               {p.name: sha(p) for p in (BARS, FILL_BARS, SIGNAL, HARX)})


def run_window(stocks, aliases, daily, market, initial, seed, output, live, budget,
               fingerprints, *, instruction=INSTRUCTION, menu=MENU, extra=None, repair_cap=None,
               initial_limit=1200, ledger=None, sampling_seed=None, execute=execute_open):
    protocol = {
        "model": MODEL, "provider_only": "OpenAI", "temperature": "provider default", "seed": sampling_seed,
        "max_tokens": initial_limit, "budget_scope": "entire shared historical ledger, including unknown",
        "strategies": menu, "system_prompt": instruction, "seed_aliases": [aliases[s] for s in seed],
        "financial_inputs_sha256": fingerprints,
        "premarket_packets": {day: packet for day, (_, packet) in daily.items()},
        "model_interface": "One binding schema-constrained selection call per ten simulated "
            "accounts, five parallel calls per date. The menu packet prefills premarket facts. "
            "No optional interactive tool retrieval; each account sees its own previous five outcomes.",
        "execution": "Native execute_open, OHLC4, zero transaction fee, $100000 capital per account",
    }
    if extra:
        protocol.update(extra)
    protocol_path = output / "protocol.json"
    if protocol_path.is_file():
        if json_read(protocol_path) != protocol:
            raise ValueError("Existing risk-menu protocol differs")
    else:
        write(protocol_path, protocol)
    if not live:
        counts = [len(orders) for orders, _ in daily.values()]
        size = str(min(counts)) if min(counts) == max(counts) else f"{min(counts)}–{max(counts)}"
        print(f"Verified {len(daily)} premarket packets, {size} baskets per day", flush=True)
        return
    env = ROOT / ".env"
    if ledger is None:
        ledger = OpenRouterResearch(env if env.is_file() else ROOT.parents[1] / ".env", LEDGER, budget)
    users = user_grid()
    history = {p["user"]: [] for p in users}
    states = {uid: _initial_state(seed, stocks, initial, 100_000.0) for uid in history}
    rows, processed, batches = [], {}, []
    with ThreadPoolExecutor(max_workers=5) as pool:
        for d, (orders, packet) in daily.items():
            futures = []
            for start in range(0, len(users), 10):
                batch = users[start:start+10]
                msg, schema = request_args(packet, batch, states, history, stocks, aliases, market[d][0],
                                           instruction, menu)
                batch_path = output / "requests" / d / f"users_{start+1:02}_{start+10:02}.json"
                futures.append(pool.submit(select, ledger, batch_path, msg, schema, repair_cap, initial_limit, sampling_seed))
            day_choices = {}
            for future in futures:
                batch = future.result()
                day_choices.update(batch["choices"])
                batches.append(batch)
            if set(day_choices) != {str(p["user"]) for p in users}:
                raise ValueError("Incomplete batch choices")
            for p in users:
                uid = p["user"]
                choice = day_choices[str(uid)]
                target = orders[choice]
                new, filled, r = execute(states[uid], target, *market[d], p)
                if (not math.isclose(sum(filled.values()), 0.8, abs_tol=1e-12) or
                    not math.isclose(r["cash_weight"], 0.2, abs_tol=1e-12) or
                    max(filled.values()) > 0.4 + 1e-12):
                    raise ValueError("Executed target violated exposure rules")
                if history[uid] and not math.isclose(processed[uid], r["starting_nav"], abs_tol=1e-7):
                    raise ValueError("Account did not roll forward from its own prior close")
                states[uid], processed[uid] = new, r["closing_nav"]
                history[uid].append({
                    "session": d, "choice": choice, "return_gap": round(r["return_gap"], 7),
                    "range_gap": round(r["range_gap"], 7),
                })
                rows.append({
                    **r, "session": d, "user": uid, "group": p["group"], "selected": choice,
                    "executed_target": target, "fill_stock_weights": filled, "fallback": False,
                    "closing_shares": new["shares"], "closing_cash_dollars": new["cash"],
                })
            print(d, "model choices", dict(Counter(day_choices.values())), flush=True)
    keyed = {(r["session"], r["user"]): r for r in rows}
    if len(keyed) != len(daily) * len(users) or len({b["wire_sha256"] for b in batches}) != len(daily) * 5:
        raise RuntimeError("Incomplete account or model request coverage")
    outfile = output / "result.json"
    write(outfile, {
        "protocol_sha256": sha(protocol_path), "summary": summarize(keyed), "account_days": rows,
        "selection_counts": dict(Counter(r["selected"] for r in rows)),
        "model_batches": len(batches), "local_fallbacks": 0, "exposure_violations": 0,
        "model_invalid_replies": sum(len(b["attempts"])-1 for b in batches),
        "successful_request_cost_usd": sum(b["charged_nanos"] for b in batches) / 1e9,
        "all_attempts_cost_usd": sum(a["cost_usd"] for b in batches for a in b["attempts"]),
        "wire_sha256": [b["wire_sha256"] for b in batches], "shared_ledger": ledger.summary(),
    })
    print(json_read(outfile)["summary"], flush=True)


if __name__ == "__main__":
    main()
