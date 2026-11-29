"""Rebalance from each user's account.

Each decision day reads the accounts first. Estimating the next session's range
is the next node, and that node runs the research LangGraph. The portfolio model
then chooses weights for that user. The range ranking is a risk reference.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from run_llm_portfolio_days import (
    INDEX_SYMBOLS,
    LOOKBACK,
    MAX_NAMES,
    MODEL,
    ROOT,
    UNIVERSE,
    _accepted_weights,
    _ask_model,
    _load_bars,
    _mean,
    _stock_rows,
    session_ranges,
    user_grid,
)

from financial_strategy.adaptive.config import load_adaptive_config
from financial_strategy.adaptive.service import run_adaptive
from financial_strategy.data.calendar import TradingCalendar
from financial_strategy.portfolio.market import load_symbols
from financial_strategy.portfolio.memory import AllocationMemory, Episode
from financial_strategy.portfolio.procedure import (
    company_aliases,
    mask_rows,
    score_allocation_process,
)
from financial_strategy.portfolio.user_workflow import run_user_day

FORECAST_CONFIG = ROOT / "configs/adaptive_range_100_compact_live.yaml"


def _universe_symbols(config) -> set[str]:
    path = config.data.universe
    if not path.is_absolute():
        path = ROOT / path
    payload = json.loads(path.read_text())
    return {
        item["symbol"].strip().upper().replace(".", "-")
        for item in payload["securities"]
    }


def _prepare_forecaster(path):
    config = load_adaptive_config(path)
    standard_universe = ROOT / "data/research100_v1/universe/symbols.json"
    if config.data.universe.resolve() == standard_universe and any(
        not artifact.is_file() for artifact in (
            config.data.universe, config.data.market_bars, config.data.corporate_actions
        )
    ):
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/prepare_research100.py"), "--screening-only"],
            cwd=ROOT, check=True,
        )
    return config


def _forecast_range_ranking(config, calendar, trade_day, target):
    if calendar.previous_session(target) != trade_day:
        raise ValueError(f"Missing a trading session between {trade_day} and {target}")
    cutoff = calendar.session_close(trade_day)
    run_dir, _watchlist = run_adaptive(config, task_overrides={
        "decision_cutoff": cutoff, "target_session": target,
    })
    forecasts = json.loads((run_dir / "range_predictions.json").read_text())
    ranked = {}
    predictions = {}
    for index, item in enumerate(forecasts, start=1):
        symbol = item["symbol"].upper().replace(".", "-")
        ranked[index] = (symbol, run_dir.name)
        predictions[symbol] = item["predicted_range"]
    if (
        not predictions
        or len(predictions) != len(forecasts)
        or set(ranked) != set(range(1, len(forecasts) + 1))
    ):
        raise ValueError(f"{run_dir}: expected a full ranking of distinct stocks for {target}")
    return ranked, predictions



def _watchlists(path: Path, policy: str) -> dict:
    days = {}
    values = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["policy"] != policy:
                continue
            session = date.fromisoformat(row["session"])
            rank = int(row["rank"])
            symbol = row["symbol"].strip().upper().replace(".", "-")
            table = days.setdefault(session, {})
            if not symbol or rank in table:
                raise ValueError(f"Invalid or duplicate rank on {session}: {rank}")
            table[rank] = (symbol, row["run_id"])
            forecasts = values.setdefault(session, {})
            if row.get("predicted_range"):
                value = float(row["predicted_range"])
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid predicted range on {session}: {symbol}")
                forecasts[symbol] = value
    for session, table in days.items():
        if (set(table) != set(range(1, len(table) + 1))
                or len({symbol for symbol, _ in table.values()}) != len(table)
                or len({run for _, run in table.values()}) != 1):
            raise ValueError(f"Expected distinct ranked stocks from one run on {session}")
    if not days:
        raise ValueError(f"No {policy} watchlists in {path}")
    return days, values


def _history_columns(window, range_window, prices, symbols):
    n = len(symbols)
    valid = (np.isfinite(window[:, :n]).all(axis=0)
             & np.isfinite(range_window[:, :n]).all(axis=0)
             & np.isfinite(prices[:n]) & (prices[:n] > 0))
    return np.flatnonzero(valid).tolist()


def _seed_portfolios(rows: list[dict], count: int, seed: int) -> list[list[str]]:
    """Build reproducible baskets with one stock from each trailing-range quintile."""

    if len(rows) < MAX_NAMES:
        raise ValueError("at least five eligible stocks are required")
    ordered = sorted(rows, key=lambda row: (row["daily_volatility"], row["symbol"]))
    buckets = [list(bucket) for bucket in np.array_split(ordered, MAX_NAMES)]
    if any(not bucket for bucket in buckets):
        raise ValueError("each risk stratum must contain an eligible stock")
    rng = random.Random(seed)
    portfolios = []
    for _ in range(count):
        portfolios.append([rng.choice(bucket)["symbol"] for bucket in buckets])
    return portfolios


def _weights(state: dict, symbols: list[str], close_row: np.ndarray) -> tuple[dict[str, float], float, float]:
    index = {symbol: position for position, symbol in enumerate(symbols)}
    values = {
        symbol: shares * float(close_row[index[symbol]])
        for symbol, shares in state["shares"].items()
        if symbol in index
    }
    nav = math.fsum(values.values()) + float(state["cash"])
    if nav <= 0:
        return {}, 1.0, 0.0
    return (
        {symbol: value / nav for symbol, value in values.items() if value > 0},
        float(state["cash"]) / nav,
        nav,
    )


def _initial_state(portfolio: list[str], symbols: list[str], close_row: np.ndarray, capital: float) -> dict:
    index = {symbol: position for position, symbol in enumerate(symbols)}
    per_name = capital / len(portfolio)
    return {
        "shares": {
            symbol: per_name / float(close_row[index[symbol]])
            for symbol in portfolio
        },
        "cash": 0.0,
    }


def _user_context(user, state, memory, symbols, prices, aliases):
    weights, cash_weight, nav = _weights(state, symbols, prices)
    return {
        **user,
        "current_holdings": [{"symbol": aliases[s], "weight": w} for s, w in sorted(weights.items())],
        "current_cash_weight": cash_weight,
        "current_cash_dollars": state["cash"],
        "current_nav": nav,
        "history": memory.prompt_block(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starting-portfolios", type=int, default=10)
    parser.add_argument("--days", type=int, default=3)
    parser.add_argument("--capital", type=float, default=100_000.0)
    parser.add_argument("--max-position-weight", type=float, default=0.40)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--watchlists", type=Path, help="Replay a dated research CSV")
    source.add_argument("--forecast-config", type=Path, help="Adaptive range screening config")
    parser.add_argument("--end-session", type=date.fromisoformat,
                        help="Last scoring session, YYYY-MM-DD")
    parser.add_argument("--watchlist-policy", default="scenario")
    parser.add_argument("--seed", type=int, default=329)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "runs/llm_portfolio_rebalance.json",
    )
    args = parser.parse_args()
    if (
        args.starting_portfolios < 1
        or args.days < 1
        or args.capital <= 0
        or not 0 < args.max_position_weight <= 1
    ):
        parser.error(
            "starting-portfolios/days/capital must be positive and "
            "max-position-weight must be in (0, 1]"
        )

    load_dotenv(ROOT / ".env", override=False)
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("OPENROUTER_API_KEY is required")

    users = user_grid()
    allowed = set(load_symbols(UNIVERSE))
    bars = _load_bars(allowed)
    index_names = list(INDEX_SYMBOLS.values())
    symbols = [
        column for column in bars["close"].columns
        if column not in {"session", *index_names}
    ]
    sessions = bars["close"].get_column("session").to_list()
    closes = bars["close"].select([*symbols, *index_names]).to_numpy().astype(float)
    highs = bars["high"].select([*symbols, *index_names]).to_numpy().astype(float)
    lows = bars["low"].select([*symbols, *index_names]).to_numpy().astype(float)
    returns = closes[1:] / closes[:-1] - 1.0
    ranges = session_ranges(highs, lows)
    return_sessions = sessions[1:]
    if returns.shape[0] < LOOKBACK + args.days:
        raise SystemExit("not enough sessions")

    client = OpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
        timeout=180,
    )
    aliases = company_aliases(symbols)
    reverse_aliases = {alias: symbol for symbol, alias in aliases.items()}
    lists = {}
    forecast_metadata = {}
    archived_ranges = {}
    forecaster = None
    calendar = TradingCalendar()
    if args.watchlists:
        lists, archived_ranges = _watchlists(args.watchlists, args.watchlist_policy)
    else:
        forecaster = _prepare_forecaster(args.forecast_config or FORECAST_CONFIG)
    # Each decision at sessions[end] is scored on sessions[end + 1].
    last_end = len(returns) - 1
    if args.end_session:
        if args.end_session not in return_sessions:
            parser.error(f"No market data for scoring session {args.end_session}")
        last_end = return_sessions.index(args.end_session)
    if args.watchlists:
        ends = [end for end in range(LOOKBACK + args.days - 1, last_end + 1)
                if all(day in lists for day in sessions[end-args.days+1:end+1])]
        if not ends or (args.end_session and ends[-1] != last_end):
            raise ValueError("No complete watchlist window for the requested sessions")
        last_end = ends[-1]
    first_end = last_end - args.days + 1
    if first_end < LOOKBACK:
        parser.error("Insufficient history before the first decision")
    first_window = returns[first_end - LOOKBACK:first_end]
    first_range_window = ranges[first_end - LOOKBACK:first_end]
    first_usable = _history_columns(
        first_window, first_range_window, closes[first_end], symbols
    )
    first_rows = _stock_rows(first_window, first_range_window, symbols, first_usable)
    if forecaster is not None:
        research_pool = _universe_symbols(forecaster)
        first_rows = [row for row in first_rows if row["symbol"] in research_pool]
    elif archived_ranges:
        first_pool = set(archived_ranges.get(sessions[first_end], {}))
        if first_pool:
            first_rows = [row for row in first_rows if row["symbol"] in first_pool]
    portfolios = _seed_portfolios(first_rows, args.starting_portfolios, args.seed)

    states: dict[tuple[int, int], dict] = {}
    memories: dict[tuple[int, int], AllocationMemory] = {}
    for portfolio_index, portfolio in enumerate(portfolios, start=1):
        for user in users:
            key = (portfolio_index, user["user"])
            states[key] = _initial_state(portfolio, symbols, closes[first_end], args.capital)
            memories[key] = AllocationMemory()

    by_scenario = {
        (portfolio_index, user["user"]): []
        for portfolio_index in range(1, args.starting_portfolios + 1)
        for user in users
    }
    process_batches: list[dict] = []
    total_return_hits = total_volatility_hits = 0
    index_ticker = INDEX_SYMBOLS["spx"]
    index_column = len(symbols) + index_names.index(index_ticker)

    for offset in range(args.days):
        end = first_end + offset
        window = returns[end - LOOKBACK:end]
        range_window = ranges[end - LOOKBACK:end]
        outcome = returns[end]
        outcome_range = ranges[end]
        session = return_sessions[end]
        decision_day = sessions[end]
        accounts = {
            (basket_id, user["user"]): _user_context(
                user, states[basket_id, user["user"]], memories[basket_id, user["user"]],
                symbols, closes[end], aliases,
            )
            for basket_id in range(1, len(portfolios) + 1)
            for user in users
        }

        request = {
            "account_count": len(accounts),
            "decision_day": decision_day,
            "session": session,
            "end": end,
            "offset": offset,
            "window": window,
            "range_window": range_window,
            "outcome": outcome,
            "outcome_range": outcome_range,
            "accounts": accounts,
        }

        def estimate_range(request):
            decision_day = request["decision_day"]
            session = request["session"]
            predicted = archived_ranges.get(decision_day, {})
            if forecaster is not None:
                lists[decision_day], predicted = _forecast_range_ranking(
                    forecaster, calendar, decision_day, session
                )
                forecast_metadata[str(decision_day)] = {
                    "target_session": str(session),
                    "decision_cutoff": calendar.session_close(decision_day).isoformat(),
                    "predicted_ranges": predicted,
                }
            ranked = lists[decision_day]
            return {
                "ranks": {symbol: rank for rank, (symbol, _) in ranked.items()},
                "predicted_ranges": predicted,
                "run_id": ranked[1][1],
            }

        def rebalance(request, reference):
            nonlocal total_return_hits, total_volatility_hits
            decision_day = request["decision_day"]
            session = request["session"]
            end = request["end"]
            offset = request["offset"]
            window = request["window"]
            range_window = request["range_window"]
            outcome = request["outcome"]
            outcome_range = request["outcome_range"]
            accounts = request["accounts"]
            ranks = reference["ranks"]
            predicted_ranges = reference["predicted_ranges"]
            usable = _history_columns(window, range_window, closes[end], symbols)
            if len(usable) < MAX_NAMES:
                raise SystemExit(f"not enough usable stocks on {session}")
            rows = _stock_rows(window, range_window, symbols, usable)
            rows = [row for row in rows if row["symbol"] in predicted_ranges]
            if len(rows) < MAX_NAMES:
                raise SystemExit(f"not enough researched stocks on {session}")
            for row in rows:
                symbol = row["symbol"]
                row["range_rank"] = ranks.get(symbol)
                row["predicted_range"] = predicted_ranges.get(symbol)
            masked_rows = mask_rows(rows, aliases)
            allowed_aliases = {row["symbol"] for row in masked_rows}
            index_stats = {
                name: (
                    _mean(window[:, len(symbols) + index]),
                    _mean(range_window[:, len(symbols) + index]),
                )
                for index, name in enumerate(index_names)
                if np.isfinite(window[:, len(symbols) + index]).all()
                and np.isfinite(range_window[:, len(symbols) + index]).all()
            }
            if set(index_stats) != set(index_names):
                raise SystemExit(f"missing an index return on {session}")

            if not np.isfinite([outcome[index_column], outcome_range[index_column]]).all():
                raise ValueError(f"Missing index scoring prices on {session}")

            for portfolio_index, seed_portfolio in enumerate(portfolios, start=1):
                for start in range(0, len(users), 10):
                    batch = users[start:start + 10]
                    model_users = []
                    for u in batch:
                        account = dict(
                            accounts[portfolio_index, u["user"]],
                            max_position_weight=args.max_position_weight,
                        )
                        holdings = account.get("current_holdings") or []
                        kept = [
                            item for item in holdings if item["symbol"] in allowed_aliases
                        ]
                        dropped = sum(
                            float(item["weight"])
                            for item in holdings
                            if item["symbol"] not in allowed_aliases
                        )
                        account["current_holdings"] = kept
                        account["current_cash_weight"] = (
                            float(account["current_cash_weight"]) + dropped
                        )
                        model_users.append(account)
                    notes = {u["user"]: u["history"] for u in model_users}
                    raw, trace = _ask_model(
                        client, decision_day, index_stats, masked_rows, model_users,
                        allowed_aliases, notes, range_signal=True,
                    )
                    batch_record = {
                        "session": str(session),
                        "starting_portfolio_id": portfolio_index,
                        "assigned_users": [user["user"] for user in batch],
                        "submitted": trace["submitted"],
                        "submitted_users": trace["submitted_users"],
                        "retrieved": sorted(trace["retrieved"]),
                        "calls": trace["calls"],
                        "held": {},
                    }
                    process_batches.append(batch_record)
                    retrieved_symbols = {
                        reverse_aliases[alias]
                        for alias in trace["retrieved"]
                        if alias in reverse_aliases
                    }
                    decisions = {
                        int(item["user"]): item for item in raw
                        if isinstance(item, dict) and "user" in item
                    }
                    forbidden = {
                        user["user"]: [
                            item["alias"]
                            for item in memories[
                                (portfolio_index, user["user"])
                            ].context()["procedural"]
                        ]
                        for user in batch
                    }
                    batch_record["forbidden"] = forbidden

                    for user in batch:
                        user_id = user["user"]
                        key = (portfolio_index, user_id)
                        state = states[key]
                        previous_weights, _old_cash_weight, nav = _weights(
                            state, symbols, closes[end]
                        )
                        previous_alias_weights = {
                            aliases[symbol]: weight
                            for symbol, weight in previous_weights.items()
                        }
                        decision = decisions.get(user_id)
                        fallback_used = False
                        in_pool = {
                            alias: weight
                            for alias, weight in previous_alias_weights.items()
                            if alias in allowed_aliases
                        }
                        if decision is None:
                            target_weights = in_pool
                            fallback_used = True
                        elif (
                            isinstance(decision.get("holdings"), list)
                            and not decision["holdings"]
                        ):
                            target_weights = {}
                        else:
                            target_weights = _accepted_weights(decision, allowed_aliases)
                            if not target_weights:
                                target_weights = in_pool
                                fallback_used = True
                        if not fallback_used:
                            # Holdings without valid trading data can only be kept or reduced.
                            target_weights = {
                                alias: min(
                                    weight,
                                    args.max_position_weight,
                                    1.0 if alias in allowed_aliases
                                    else previous_alias_weights[alias],
                                )
                                for alias, weight in target_weights.items()
                            }
                        for alias in target_weights:
                            col = symbols.index(reverse_aliases[alias])
                            if not np.isfinite([outcome[col], outcome_range[col]]).all():
                                raise ValueError(f"Missing scoring prices on {session} for {alias}")

                        shares = {
                            reverse_aliases[alias]: weight * nav
                            / float(closes[end, symbols.index(reverse_aliases[alias])])
                            for alias, weight in target_weights.items()
                            if alias in reverse_aliases and weight > 0
                        }
                        invested = math.fsum(target_weights.values())
                        cash = max(0.0, 1.0 - invested) * nav
                        portfolio_return = math.fsum(
                            weight * float(outcome[symbols.index(symbol)])
                            for alias, weight in target_weights.items()
                            if (symbol := reverse_aliases.get(alias)) is not None
                        )
                        portfolio_range = math.fsum(
                            weight * float(outcome_range[symbols.index(symbol)])
                            for alias, weight in target_weights.items()
                            if (symbol := reverse_aliases.get(alias)) is not None
                        )
                        index_return = float(outcome[index_column])
                        realized_index_range = float(outcome_range[index_column])
                        excess = portfolio_return - index_return
                        vol_cap = max(
                            0.0,
                            realized_index_range + user["extra_volatility"],
                        )
                        return_hit = excess >= user["excess_return"]
                        volatility_hit = portfolio_range <= vol_cap + 1e-12
                        closing_nav = math.fsum(
                            quantity * float(closes[end + 1, symbols.index(symbol)])
                            for symbol, quantity in shares.items()
                        ) + cash
                        closing_weights = {
                            symbol: (
                                quantity * float(closes[end + 1, symbols.index(symbol)])
                                / closing_nav
                            )
                            for symbol, quantity in shares.items()
                        } if closing_nav > 0 else {}
                        holdings = [
                            {
                                "symbol": symbol,
                                "alias": aliases[symbol],
                                "weight": target_weights.get(aliases[symbol], 0.0),
                                "shares": quantity,
                                "retrieved": symbol in retrieved_symbols,
                            }
                            for symbol, quantity in sorted(shares.items())
                        ]
                        day_record = {
                            "session": str(session),
                            "starting_portfolio_id": portfolio_index,
                            "starting_symbols": [aliases[symbol] for symbol in seed_portfolio],
                            "decision_session": str(decision_day),
                            "watchlist_run_id": reference["run_id"],
                            "trades_shares": {
                                symbol: shares.get(symbol, 0.0) - state["shares"].get(symbol, 0.0)
                                for symbol in sorted(shares.keys() | state["shares"].keys())
                            },
                            "starting_nav": args.capital if offset == 0 else nav,
                            "portfolio_return": portfolio_return,
                            "index_return": index_return,
                            "excess_return": excess,
                            "daily_excess_target": user["excess_return"],
                            "return_hit": return_hit,
                            "portfolio_range": portfolio_range,
                            "index_range": realized_index_range,
                            "volatility_cap": vol_cap,
                            "volatility_hit": volatility_hit,
                            "holdings": holdings,
                            "account_before_trade": accounts[key],
                            "closing_weights": closing_weights,
                            "cash_weight": cash / nav if nav > 0 else 1.0,
                            "cash_dollars": cash,
                            "turnover_one_way": 0.5 * (
                                abs(cash / nav - _old_cash_weight) + math.fsum(
                                abs(
                                    target_weights.get(alias, 0.0)
                                    - previous_alias_weights.get(alias, 0.0)
                                )
                                for alias in set(target_weights) | set(previous_alias_weights)
                            )),
                            "trailing_index_return": index_stats[index_ticker][0],
                            "trailing_index_range": index_stats[index_ticker][1],
                            "submission_fallback": fallback_used,
                        }
                        by_scenario[key].append(day_record)
                        batch_record["held"][user_id] = [
                            item["alias"] for item in holdings
                        ]
                        states[key] = {"shares": shares, "cash": cash}
                        memories[key].remember(
                            Episode(
                                session=str(session),
                                holdings=tuple(
                                    (item["alias"], item["weight"]) for item in holdings
                                ),
                                return_hit=return_hit,
                                volatility_hit=volatility_hit,
                            )
                        )
                        total_return_hits += int(return_hit)
                        total_volatility_hits += int(volatility_hit)

            print(
                f"{session}: {args.starting_portfolios} seed portfolios, "
                f"{len(users)} target profiles each",
                flush=True,
            )
            return {"run_id": reference["run_id"]}

        run_user_day(request, estimate_range, rebalance)


    results = []
    for portfolio_index, seed_portfolio in enumerate(portfolios, start=1):
        for user in users:
            days = by_scenario[(portfolio_index, user["user"])]
            results.append({
                **user,
                "starting_portfolio_id": portfolio_index,
                "starting_symbols": [aliases[symbol] for symbol in seed_portfolio],
                "accurate_days": sum(int(day["return_hit"]) for day in days),
                "volatility_days": sum(int(day["volatility_hit"]) for day in days),
                "days": days,
            })

    user_days = len(results) * args.days
    payload = {
        "spec": "user_rebalance_with_range_estimate_as_one_node",
        "workflow": [
            "read_user",
            "estimate_range",
            "rebalance",
        ],
        "identity_masking": "company_ ids, stable across the sorted universe",
        "memory": "separate episodic/semantic/procedural memory per seed portfolio and target profile",
        "model": MODEL,
        "horizon": "daily, continuous holdings across sessions",
        "fractional_shares": True,
        "transaction_cost_rate": 0.0,
        "seed": args.seed,
        "starting_capital_per_profile": args.capital,
        "max_position_weight": args.max_position_weight,
        "starting_portfolios": len(portfolios),
        "starting_portfolios_definition": "one stock from each trailing-range quintile; equal dollar weights",
        "target_profiles": len(users),
        "days": args.days,
        "portfolio_day_decisions": user_days,
        "return_hits": total_return_hits,
        "return_hit_rate": total_return_hits / user_days,
        "volatility_cap_met": total_volatility_hits,
        "volatility_cap_rate": total_volatility_hits / user_days,
        "procedure": score_allocation_process(process_batches),
        "watchlist_mode": "generated" if forecaster else "archived",
        "watchlist_policy": forecaster.adaptive.policy if forecaster else args.watchlist_policy,
        "watchlist_source": str(args.watchlists or args.forecast_config or FORECAST_CONFIG),
        "forecast_metadata": forecast_metadata,
        "ranking_is_advisory": True,
        "decision_watchlists": {
            str(day): [{"rank": rank, "symbol": symbol, "run_id": run}
                       for rank, (symbol, run) in sorted(lists[day].items())]
            for day in sessions[first_end:first_end + args.days]
        },
        "return_spreads": [user["excess_return"] for user in users],
        "volatility_spreads": [user["extra_volatility"] for user in users],
        "starting_baskets": [
            {
                "starting_portfolio_id": index,
                "symbols": [aliases[symbol] for symbol in portfolio],
                "initial_dollars_per_name": args.capital / len(portfolio),
            }
            for index, portfolio in enumerate(portfolios, start=1)
        ],
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"decisions {user_days}; return hits {total_return_hits}/{user_days}; "
        f"range caps {total_volatility_hits}/{user_days}"
    )


if __name__ == "__main__":
    main()
