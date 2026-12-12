"""Verify the live stock-menu wires, charged selections, rolling executions and paired metrics offline."""

import hashlib
import json
import math
import sqlite3
from collections import Counter, defaultdict

from replay_october_cash_orders import contrasts, market_inputs, summarize
from research_openrouter import MODEL_RATES, _wire
from run_llm_portfolio_days import MODEL, user_grid
from run_llm_portfolio_rebalance import _initial_state
import polars as pl
from run_october_risk_menu import BARS, LEDGER, LIVE, MENU, OCT, SIGNAL, json_read, prepare, request_args, sha, write
from financial_strategy.portfolio.paired import execute_open


def wire_hash(messages, schema, limit, seed=None):
    prompt, output, _ = MODEL_RATES[MODEL]
    payload = {
        "model": MODEL, "messages": messages, "max_tokens": limit,
        "reasoning": {"effort": "low", "exclude": True},
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "research_result", "strict": True, "schema": schema}},
        "provider": {"only": ["openai"], "require_parameters": True, "allow_fallbacks": False,
                     "max_price": {"prompt": prompt, "completion": output, "request": 0}},
    }
    if seed is not None:
        payload["seed"] = seed
    return hashlib.sha256(_wire(payload)).hexdigest()


def main():
    stocks, aliases, daily = prepare()
    _, first_prices, market = market_inputs(BARS)
    result, rows = verify_window(LIVE, stocks, aliases, daily, market, first_prices)
    baseline = {(r["session"], r["user"]): r
                for r in json_read(OCT / "B_cap20.json")["strategy_account_days"]}
    assert set(rows) == set(baseline)
    result["source_sha256"]["baseline"] = sha(OCT / "B_cap20.json")
    result["original_B_cap20"] = summarize(baseline)
    result["menu_minus_original_B_cap20"] = contrasts(baseline, rows)
    for group, group_result in result["by_profile_group"].items():
        group_result["original_B_cap20"] = summarize({k: v for k, v in baseline.items() if v["user_group"] == group})
    forecast = pl.read_csv(SIGNAL).to_dicts()
    visible = [r for r in forecast if aliases[r["symbol"]] in daily[r["target_session"]][1]["components"]]
    revised = {(r["target_session"], r["symbol"]) for r in visible
               if r["baseline_range"] != r["predicted_range"]}
    reranked = {(r["target_session"], r["symbol"]) for r in visible
                if r["baseline_rank"] != r["range_rank"]}

    def chosen_exposures(keys):
        return sum(any((d, s) in keys for s in r["executed_target"]) for (d, _), r in rows.items())

    result["visible_B_revisions_relative_to_B0"] = {
        "candidate_stock_days": len(visible), "numeric_revision_stock_days": len(revised),
        "rank_change_stock_days": len(reranked), "dates_with_numeric_revision": sorted({day for day, _ in revised}),
        "dates_with_rank_change": sorted({day for day, _ in reranked}),
        "selected_account_days_holding_numeric_revision": chosen_exposures(revised),
        "selected_account_days_holding_rank_change": chosen_exposures(reranked),
    }
    write(LIVE / "audit.json", result)
    print(json.dumps({k: result[k] for k in ("matched_accounts_dates", "attempt_status",
                     "settled_all_attempt_cost_usd", "model_selection_counts", "live_menu")}))


def verify_window(output, stocks, aliases, daily, market, first_prices, *, three_fixed=True, execute=execute_open):
    protocol = json_read(output / "protocol.json")
    report = json_read(output / "result.json")
    assert report["protocol_sha256"] == sha(output / "protocol.json")
    people = user_grid()
    symbols = {a: s for s, a in aliases.items()}
    seed = [symbols[a] for a in protocol["seed_aliases"]]
    history = {p["user"]: [] for p in people}
    states = {uid: _initial_state(seed, stocks, first_prices, 100_000.0) for uid in history}
    rows = {(r["session"], r["user"]): r for r in report["account_days"]}
    assert set(rows) == {(d, p["user"]) for d in daily for p in people}
    assert len(rows) == len(report["account_days"])
    costs, statuses, day_choices = {}, Counter(), {}
    group_options = defaultdict(Counter)
    with sqlite3.connect(f"file:{LEDGER.as_posix()}?mode=ro", uri=True) as db:
        for day, (orders, packet) in daily.items():
            assert day > packet["latest_price_session"] and packet == protocol["premarket_packets"][day]
            daily_choices = Counter()
            for i in range(0, 50, 10):
                group = people[i:i+10]
                saved = json_read(output / "requests" / day / f"users_{i+1:02}_{i+10:02}.json")
                original, schema = request_args(packet, group, states, history, stocks, aliases, market[day][0],
                                                protocol["system_prompt"], protocol["strategies"])
                assert saved["schema"] == schema and saved["messages"][:2] == original
                assert len(saved["messages"]) == (2 if len(saved["attempts"]) == 1 else 3)
                for j, attempt in enumerate(saved["attempts"], 1):
                    messages = original if j == 1 else [*original, {
                        "role": "user",
                        "content": f"Resubmit the ten account selections using only the allowed codes (attempt {j}).",
                    }]
                    max_tokens = attempt.get("max_tokens", 1200)
                    digest = wire_hash(messages, schema, max_tokens, protocol["seed"])
                    paid = db.execute(
                        "SELECT a.model,a.status,a.generation_id,a.charged_nanos,r.data FROM attempts a "
                        "LEFT JOIN responses r USING(digest) WHERE a.digest=?", (digest,)
                    ).fetchone()
                    assert paid and paid[0] == MODEL and paid[2] == attempt["generation_id"]
                    assert paid[3] is not None and paid[3] >= 0 and digest not in costs
                    costs[digest] = paid[3]
                    statuses[paid[1]] += 1
                    if j == len(saved["attempts"]):
                        assert paid[1] == "ok" and json.loads(paid[4]) == saved["choices"]
                        assert digest == saved["wire_sha256"] and paid[3] == saved["charged_nanos"]
                    else:
                        assert paid[1] == "invalid_output" and paid[4] is None
                assert set(saved["choices"]) == {str(p["user"]) for p in group}
                for p in group:
                    uid = p["user"]
                    selected = saved["choices"][str(uid)]
                    r = rows[day, uid]
                    assert r["selected"] == selected and selected in orders and not r["fallback"]
                    target = orders[selected]
                    new, filled, scored = execute(states[uid], target, *market[day], p)
                    assert r["executed_target"] == target and r["fill_stock_weights"] == filled
                    for field in ("starting_nav", "execution_nav", "closing_nav", "turnover_one_way",
                                  "cash_weight", "portfolio_range", "portfolio_return", "volatility_hit",
                                  "return_hit", "both_hit", "range_gap", "return_gap"):
                        assert r[field] == scored[field]
                    assert math.isclose(sum(filled.values()), 0.8, rel_tol=0, abs_tol=1e-12)
                    assert max(filled.values()) <= 0.4 + 1e-12
                    states[uid] = new
                    history[uid].append({
                        "session": day, "choice": selected, "return_gap": round(scored["return_gap"], 7),
                        "range_gap": round(scored["range_gap"], 7),
                    })
                    daily_choices[selected] += 1
                    group_options[p["group"]][selected] += 1
            day_choices[day] = dict(daily_choices)
    assert statuses["ok"] == len(daily) * 5 == len(report["wire_sha256"])
    basic = {
        "source_sha256": {"live": sha(output / "result.json")},
        "matched_accounts_dates": len(rows), "model_submission_batches_verified": statuses["ok"],
        "attempt_status": dict(statuses), "settled_all_attempt_cost_usd": sum(costs.values()) / 1e9,
        "model_selection_counts": report["selection_counts"], "daily_choices": day_choices,
        "choices_by_profile_group": dict(group_options), "live_menu": summarize(rows),
    }
    if not three_fixed:
        return basic, rows
    fixed = {}
    oracle = {}
    oracle_by_day = {}
    for strategy in (*MENU, "hindsight_minimum_realized_range"):
        accounts = {p["user"]: _initial_state(seed, stocks, first_prices, 100_000.0) for p in people}
        scored = {}
        for day, (orders, _) in daily.items():
            realized = market[day][3]
            candidate_width = {c: sum(w * realized[s] for s, w in target.items())
                               for c, target in orders.items()}
            choice = strategy if strategy in MENU else min(MENU, key=candidate_width.get)
            for p in people:
                uid = p["user"]
                accounts[uid], _, scored[day, uid] = execute_open(accounts[uid], orders[choice], *market[day], p)
                if strategy not in MENU:
                    ceiling = max(0.0, market[day][5] + p["extra_volatility"])
                    assert scored[day, uid]["volatility_hit"] == any(
                        width <= ceiling + 1e-12 for width in candidate_width.values()
                    )
                    assert not rows[day, uid]["volatility_hit"] or scored[day, uid]["volatility_hit"]
            if strategy not in MENU:
                oracle_by_day[day] = {"least_realized_range_choice": choice, "realized_ranges": candidate_width,
                                      "risk_hits": sum(scored[day, p["user"]]["volatility_hit"] for p in people)}
        if strategy in MENU:
            fixed[strategy] = {"summary": summarize(scored), "live_menu_minus_fixed": contrasts(scored, rows)}
        else:
            oracle = {
                "method": "Each date choose the candidate with the least realized weighted stock range "
                    "after observing its constituents' same-session highs/lows. Risk hits are independent "
                    "of prior shares for these fixed target weights. For every account-day this equals "
                    "whether any legal menu option could hit its own ceiling. Other metrics describe this "
                    "particular hindsight path alone. Ties follow the original menu order R2,H2,H5.",
                "summary": summarize(scored), "hindsight_minus_live": contrasts(rows, scored),
                "by_day": oracle_by_day,
                "risk_hits_by_user": {p["user"]: sum(scored[day, p["user"]]["volatility_hit"] for day in daily)
                                      for p in people},
            }
    paired = {g: {
        "live_menu": summarize({k: v for k, v in rows.items() if v["group"] == g}),
    } for g in group_options}
    result = {
        **basic, "by_profile_group": paired,
        "fixed_candidates_on_same_accounts": fixed,
        "hindsight_menu_risk_upper_bound": oracle,
        "distinct_executed_menu_choices_per_day": {
            d: len({tuple(sorted(x.items())) for x in orders.values()}) for d, (orders, _) in daily.items()
        },
    }
    return result, rows


if __name__ == "__main__":
    main()
