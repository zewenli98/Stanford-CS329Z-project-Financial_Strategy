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
import pickle
import random
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import yaml
from dotenv import load_dotenv
from openai import OpenAI
from run_llm_portfolio_days import (
    INDEX_SYMBOLS,
    LOOKBACK,
    MAX_NAMES,
    MODEL,
    RETURN_SPREADS,
    ROOT,
    VOL_SPREADS,
    _accepted_weights,
    _ask_model,
    _load_bars,
    _mean,
    _stock_rows,
    pool_symbols,
    session_ranges,
    user_grid,
)

from financial_strategy.adaptive.config import load_adaptive_config
from financial_strategy.adaptive.earnings_evidence import archived_earnings_evidence
from financial_strategy.adaptive.service import effective_config, run_adaptive
from financial_strategy.audit.writer import _jsonable
from financial_strategy.data.calendar import TradingCalendar
from financial_strategy.evaluation.procedure_accuracy import score_procedure
from financial_strategy.portfolio.alternatives import (
    alternative_summary,
    alternative_table,
    plan_alternatives,
    range_revision_impact,
    score_alternatives,
)
from financial_strategy.portfolio.benchmark import screen_weights
from financial_strategy.portfolio.memory import AllocationMemory, Episode
from financial_strategy.portfolio.paired import (
    ARMS,
    DEFAULT_ARMS,
    LLM_ARMS,
    PAIRED_ARMS,
    comparison,
    cost_summary,
    cost_table,
    execute_open,
    forecast_scores,
    goal_table,
    headline,
    skill_summary,
)
from financial_strategy.portfolio.procedure import (
    company_aliases,
    mask_rows,
    procedure_table,
    score_account_process,
    score_allocation_process,
)
from financial_strategy.portfolio.user_workflow import run_user_day

FORECAST_CONFIG = ROOT / "configs/adaptive_range_100_compact_live.yaml"
FORECAST_EARNINGS = ROOT / "data/2023-11-01_2026-10-30/company/earnings_events.json"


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
    return load_adaptive_config(path)


def _completed_research(config, overrides) -> Path | None:
    """A finished research run whose config.yaml is byte-identical to this request.

    Research does not see users, so a run made for an earlier user grid is reusable.
    The newest published match wins.
    """

    expected = yaml.safe_dump(_jsonable(effective_config(config, overrides)), sort_keys=True)
    runs = Path(config.output["runs_path"])
    if not runs.is_absolute():
        runs = ROOT / runs
    best = None
    for run in runs.glob("adaptive_*"):
        try:
            status = json.loads((run / "status.json").read_text())
            if status.get("status") != "completed":
                continue
            if not (run / "range_predictions.json").is_file():
                continue
            if (run / "config.yaml").read_text() != expected:
                continue
        except (OSError, json.JSONDecodeError):
            continue
        stamp = str(status.get("published_at", ""))
        if best is None or stamp > best[0]:
            best = (stamp, run)
    return best[1] if best else None


# The premarket evidence cutoff is independent of the simulated fill price.
# Price features stop at the previous completed session.
RESEARCH_LEAD = timedelta(minutes=30)


def research_cutoff(calendar, target):
    return calendar.session_open(target) - RESEARCH_LEAD


def earnings_sessions(calendar, sessions):
    """Target sessions with an earnings 8-K visible by the research cutoff."""

    path = FORECAST_EARNINGS
    if not path.is_file():
        raise SystemExit(f"{path} is missing; run scripts/label_earnings.py first")
    wanted = {str(day) for day in sessions}
    out = set()
    for event in json.loads(path.read_text()):
        target = event["impact_session"]
        if target not in wanted:
            continue
        accepted = datetime.fromisoformat(event["accepted_at"])
        if accepted <= research_cutoff(calendar, date.fromisoformat(target)):
            out.add(date.fromisoformat(target))
    return out


def _forecast_range_ranking(config, calendar, trade_day, target, reuse=True, agents=True):
    if calendar.previous_session(target) != trade_day:
        raise ValueError(f"Missing a trading session between {trade_day} and {target}")
    if not agents:
        # No model calls: the forecast stays at the history baseline.
        config = config.model_copy(
            update={"adaptive": config.adaptive.model_copy(update={"policy": "baseline"})}
        )
    cutoff = research_cutoff(calendar, target)
    overrides = {"decision_cutoff": cutoff, "target_session": target}
    run_dir = _completed_research(config, overrides) if reuse else None
    if run_dir is not None:
        print(f"{target}: reusing research run {run_dir.name}", flush=True)
    else:
        run_dir, _watchlist = run_adaptive(config, task_overrides=overrides)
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
        raise ValueError(
            f"{run_dir}: expected a full ranking of distinct stocks for {target}"
        )
    baseline = {
        item["symbol"].upper().replace(".", "-"): item["baseline_range"]
        for item in forecasts
    }
    return ranked, predictions, baseline, run_dir


def _pool_benchmarks(days: list[dict]) -> list[dict]:
    """Add the same benchmark across decision days, weighted by how often it was scored."""

    pooled: dict[str, dict] = {}
    for day in days:
        for item in day.get("benchmarks") or []:
            slot = pooled.setdefault(
                item["name"], {"source": item["source"], "correct": 0.0, "count": 0}
            )
            count = int(item["count"])
            if item["accuracy"] is None or count == 0:
                continue
            slot["count"] += count
            slot["correct"] += float(item["accuracy"]) * count
    return [
        {
            "name": name,
            "source": slot["source"],
            "accuracy": slot["correct"] / slot["count"] if slot["count"] else None,
            "count": slot["count"],
        }
        for name, slot in pooled.items()
    ]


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
        if (
            set(table) != set(range(1, len(table) + 1))
            or len({symbol for symbol, _ in table.values()}) != len(table)
            or len({run for _, run in table.values()}) != 1
        ):
            raise ValueError(
                f"Expected distinct ranked stocks from one run on {session}"
            )
    if not days:
        raise ValueError(f"No {policy} watchlists in {path}")
    return days, values


def _history_columns(window, range_window, prices, symbols):
    n = len(symbols)
    valid = (
        np.isfinite(window[:, :n]).all(axis=0)
        & np.isfinite(range_window[:, :n]).all(axis=0)
        & np.isfinite(prices[:n])
        & (prices[:n] > 0)
    )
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


def _weights(
    state: dict, symbols: list[str], close_row: np.ndarray
) -> tuple[dict[str, float], float, float]:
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


def _initial_state(
    portfolio: list[str], symbols: list[str], close_row: np.ndarray, capital: float
) -> dict:
    index = {symbol: position for position, symbol in enumerate(symbols)}
    per_name = capital / len(portfolio)
    return {
        "shares": {
            symbol: per_name / float(close_row[index[symbol]]) for symbol in portfolio
        },
        "cash": 0.0,
    }


def _user_context(user, state, memory, symbols, prices, aliases):
    weights, cash_weight, nav = _weights(state, symbols, prices)
    return {
        **user,
        "current_holdings": [
            {"symbol": aliases[s], "weight": w} for s, w in sorted(weights.items())
        ],
        "current_cash_weight": cash_weight,
        "current_cash_dollars": state["cash"],
        "current_nav": nav,
        "history": memory.prompt_block(),
    }


def _fill_prices(symbols, sessions, closes, method="ohlc4"):
    """Execution price per stock and session, in the adjusted units used for holdings.

    ``ohlc4`` is (open + high + low + close) / 4: orders are assumed to fill spread
    across the session at its typical price. ``open`` fills everything at the open.
    A price divided by the close of the same raw bar cancels the daily adjustment.
    """

    path = ROOT / "data/2023-11-01_2026-10-30/market/daily_bars.parquet"
    source = pl.read_parquet(path, columns=["session", "symbol", "open", "high", "low", "close"])
    quotes = source.with_columns(pl.col("symbol").str.replace_all(r"\.", "-")).filter(
        pl.col("symbol").is_in(symbols) & pl.col("session").is_in(sessions)
    )
    price = (
        (pl.col("open") + pl.col("high") + pl.col("low") + pl.col("close")) / 4
        if method == "ohlc4"
        else pl.col("open")
    )
    ratio = quotes.with_columns((price / pl.col("close")).alias("ratio")).pivot(
        on="symbol", index="session", values="ratio"
    )
    panel = pl.DataFrame({"session": sessions}).join(ratio, on="session", how="left")
    return panel.select(symbols).to_numpy() * closes[:, : len(symbols)]


def _json_ready(value):
    """NumPy scalars are not JSON. float64 happens to encode; bool does not."""

    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starting-portfolios", type=int, default=10)
    parser.add_argument("--days", type=int, default=3)
    parser.add_argument("--capital", type=float, default=100_000.0)
    parser.add_argument("--max-position-weight", type=float, default=0.40)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--watchlists", type=Path, help="Replay a dated research CSV")
    source.add_argument(
        "--forecast-config", type=Path, help="Adaptive range screening config"
    )
    parser.add_argument(
        "--end-session",
        type=date.fromisoformat,
        help="Last scoring session, YYYY-MM-DD",
    )
    parser.add_argument("--watchlist-policy", default="scenario")
    parser.add_argument("--seed", type=int, default=329)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "runs/llm_portfolio_next_open.json",
    )
    parser.add_argument(
        "--arms",
        default=",".join(DEFAULT_ARMS),
        help=(
            f"Comma-separated strategies. Default: {','.join(DEFAULT_ARMS)}. "
            f"All: {','.join(ARMS)}"
        ),
    )
    parser.add_argument(
        "--workers", type=int, default=8, help="Concurrent portfolio-model conversations"
    )
    parser.add_argument(
        "--fill-price",
        choices=("ohlc4", "open"),
        default="ohlc4",
        help="Execution price: (open + high + low + close) / 4 (default) or the open",
    )
    parser.add_argument(
        "--agent-research",
        choices=("earnings", "all"),
        default="earnings",
        help="Run agent research only on sessions with a visible earnings 8-K (default), "
        "or on every session. Other sessions use the history baseline with no model calls.",
    )
    parser.add_argument(
        "--no-reuse-research",
        action="store_true",
        help="Always rerun research instead of reusing an identical completed run",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Resume file written after every day. Default: <output>.checkpoint.pkl",
    )
    args = parser.parse_args()
    arms = tuple(arm.strip() for arm in args.arms.split(",") if arm.strip())
    if not arms or any(arm not in ARMS for arm in arms) or len(set(arms)) != len(arms):
        parser.error(f"--arms must be distinct names from {', '.join(ARMS)}")
    llm_arms = tuple(arm for arm in arms if arm in LLM_ARMS)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    checkpoint = args.checkpoint or args.output.with_suffix(".checkpoint.pkl")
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
    allowed = pool_symbols()
    bars = _load_bars(allowed)
    index_names = list(INDEX_SYMBOLS.values())
    symbols = [
        column
        for column in bars["close"].columns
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
        if "llm_baseline_range" in arms:
            parser.error("llm_baseline_range needs stored baselines; drop it with --watchlists")
        lists, archived_ranges = _watchlists(args.watchlists, args.watchlist_policy)
    else:
        forecaster = _prepare_forecaster(args.forecast_config or FORECAST_CONFIG)
        if _universe_symbols(forecaster) != allowed:
            parser.error("Research universe must match the frozen S&P 100 constituents")
    if any(
        symbol not in allowed
        for table in lists.values()
        for symbol, _ in table.values()
    ):
        parser.error("Archive contains stocks outside the configured S&P 100")
    # Each decision at sessions[end] is scored on sessions[end + 1].
    last_end = len(returns) - 1
    if args.end_session:
        if args.end_session not in return_sessions:
            parser.error(f"No market data for scoring session {args.end_session}")
        last_end = return_sessions.index(args.end_session)
    if args.watchlists:
        ends = [
            end
            for end in range(LOOKBACK + args.days - 1, last_end + 1)
            if all(day in lists for day in sessions[end - args.days + 1 : end + 1])
        ]
        if not ends or (args.end_session and ends[-1] != last_end):
            raise ValueError("No complete watchlist window for the requested sessions")
        last_end = ends[-1]
    first_end = last_end - args.days + 1
    if first_end < LOOKBACK:
        parser.error("Insufficient history before the first decision")
    opens = _fill_prices(
        symbols,
        sessions[first_end + 1 : last_end + 2],
        closes[first_end + 1 : last_end + 2],
        args.fill_price,
    )
    if not np.isfinite(opens).all() or (opens <= 0).any():
        raise ValueError("Incomplete execution prices for selected S&P 100 window")
    research_days = (
        earnings_sessions(calendar, sessions[first_end + 1 : last_end + 2])
        if forecaster is not None and args.agent_research == "earnings"
        else set()
    )
    if research_days:
        print(f"agent research on {len(research_days)} earnings sessions", flush=True)
    first_window = returns[first_end - LOOKBACK : first_end]
    first_range_window = ranges[first_end - LOOKBACK : first_end]
    first_usable = _history_columns(
        first_window, first_range_window, closes[first_end], symbols
    )
    first_rows = _stock_rows(first_window, first_range_window, symbols, first_usable)
    portfolios = _seed_portfolios(first_rows, args.starting_portfolios, args.seed)

    states: dict[tuple[int, int], dict] = {}
    memories: dict[tuple[int, int], AllocationMemory] = {}
    for portfolio_index, portfolio in enumerate(portfolios, start=1):
        for user in users:
            key = (portfolio_index, user["user"])
            states[key] = _initial_state(
                portfolio, symbols, closes[first_end], args.capital
            )
            memories[key] = AllocationMemory()

    books = {arm: deepcopy(states) for arm in arms}
    histories = {arm: deepcopy(memories) for arm in llm_arms}
    usage = {
        arm: {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0}
        for arm in llm_arms
    }
    comparison_rows = []
    skill = {}
    by_scenario = {
        (portfolio_index, user["user"]): []
        for portfolio_index in range(1, args.starting_portfolios + 1)
        for user in users
    }
    process_batches: list[dict] = []
    research_procedure: list[dict] = []
    total_return_hits = total_volatility_hits = 0
    index_ticker = INDEX_SYMBOLS["spx"]
    index_column = len(symbols) + index_names.index(index_ticker)

    signature = {
        "days": args.days,
        "first_decision": str(sessions[first_end]),
        "starting_portfolios": args.starting_portfolios,
        "capital": args.capital,
        "max_position_weight": args.max_position_weight,
        "seed": args.seed,
        "arms": arms,
        "users": [RETURN_SPREADS, VOL_SPREADS],
        "source": str(args.watchlists or args.forecast_config or FORECAST_CONFIG),
        "model": MODEL,
        "agent_research": args.agent_research,
        "fill_price": args.fill_price,
    }
    start_offset = 0
    if checkpoint.is_file():
        saved = pickle.loads(checkpoint.read_bytes())
        if saved["signature"] != signature:
            raise SystemExit(
                f"{checkpoint} belongs to a different run; delete it or pass --checkpoint"
            )
        start_offset = saved["next_offset"]
        books, histories, usage = saved["books"], saved["histories"], saved["usage"]
        comparison_rows, skill = saved["comparison_rows"], saved["skill"]
        by_scenario, process_batches = saved["by_scenario"], saved["process_batches"]
        research_procedure = saved["research_procedure"]
        total_return_hits, total_volatility_hits = saved["totals"]
        lists.update(saved["lists"])
        forecast_metadata.update(saved["forecast_metadata"])
        print(f"resuming from {checkpoint} at day {start_offset + 1}", flush=True)

    for offset in range(start_offset, args.days):
        end = first_end + offset
        window = returns[end - LOOKBACK : end]
        range_window = ranges[end - LOOKBACK : end]
        outcome = returns[end]
        outcome_range = ranges[end]
        session = return_sessions[end]
        decision_day = sessions[end]
        accounts = {
            arm: {
                (basket_id, user["user"]): _user_context(
                    user,
                    books[arm][basket_id, user["user"]],
                    histories[arm][basket_id, user["user"]],
                    symbols,
                    closes[end],
                    aliases,
                )
                for basket_id in range(1, len(portfolios) + 1)
                for user in users
            }
            for arm in llm_arms
        }

        request = {
            "account_count": len(states),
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
            baseline = {}
            if forecaster is not None:
                lists[decision_day], predicted, baseline, run_dir = (
                    _forecast_range_ranking(
                        forecaster,
                        calendar,
                        decision_day,
                        session,
                        reuse=not args.no_reuse_research,
                        agents=args.agent_research == "all" or session in research_days,
                    )
                )
                research_procedure.append(
                    {
                        "decision_day": str(decision_day),
                        "target_session": str(session),
                        "run_id": run_dir.name,
                        "benchmarks": score_procedure(run_dir)["benchmarks"],
                    }
                )
                forecast_metadata[str(decision_day)] = {
                    "target_session": str(session),
                    "decision_cutoff": research_cutoff(calendar, session).isoformat(),
                    "event_context": str(run_dir / "event_context.json")
                    if (run_dir / "event_context.json").is_file() else None,
                    "earnings_evidence": str(run_dir / "earnings_evidence.json")
                    if (run_dir / "earnings_evidence.json").is_file() else None,
                    "baseline_ranges": baseline,
                    "predicted_ranges": predicted,
                }
                if not (run_dir / "earnings_evidence.json").is_file():
                    forecast_metadata[str(decision_day)]["archived_earnings_evidence"] = (
                        archived_earnings_evidence(run_dir)
                    )
            ranked = lists[decision_day]
            return {
                "baseline": baseline,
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

            if not np.isfinite(
                [outcome[index_column], outcome_range[index_column]]
            ).all():
                raise ValueError(f"Missing index scoring prices on {session}")

            clean_rows = [
                {
                    k: v
                    for k, v in row.items()
                    if k not in ("predicted_range", "range_rank")
                }
                for row in masked_rows
            ]
            signal_rows = {"llm_with_range": masked_rows}
            if "llm_baseline_range" in llm_arms:
                baseline = reference["baseline"]
                if not baseline:
                    raise SystemExit(f"no stored baseline ranges for {session}")
                order = sorted(baseline, key=lambda symbol: (-baseline[symbol], symbol))
                baseline_rank = {symbol: rank for rank, symbol in enumerate(order, 1)}
                signal_rows["llm_baseline_range"] = mask_rows(
                    [
                        dict(
                            row,
                            predicted_range=baseline.get(row["symbol"]),
                            range_rank=baseline_rank.get(row["symbol"]),
                        )
                        for row in rows
                    ],
                    aliases,
                )
            previous = dict(zip(symbols, closes[end][: len(symbols)], strict=True))
            opening = dict(zip(symbols, opens[offset][: len(symbols)], strict=True))
            closing = dict(zip(symbols, closes[end + 1][: len(symbols)], strict=True))
            realized = dict(zip(symbols, outcome_range[: len(symbols)], strict=True))
            index_return = float(outcome[index_column])
            index_range = float(outcome_range[index_column])
            avg_return, avg_range = index_stats[index_ticker]

            history_returns = {r["symbol"]: r["daily_return"] for r in rows}
            history_ranges = {r["symbol"]: r["daily_volatility"] for r in rows}
            forecast_ranges = {
                r["symbol"]: r["predicted_range"] for r in rows if r["predicted_range"] is not None
            }
            b_ranges = {**history_ranges, **forecast_ranges}
            batches = range(0, len(users), 10)
            jobs = [
                (arm, basket, start)
                for arm in llm_arms
                for basket in range(1, len(portfolios) + 1)
                for start in batches
            ]

            def ask(job):
                arm, basket, start = job
                profiles = [
                    dict(
                        accounts[arm][basket, u["user"]],
                        max_position_weight=args.max_position_weight,
                    )
                    for u in users[start : start + 10]
                ]
                return _ask_model(
                    client,
                    session,
                    index_stats,
                    signal_rows.get(arm, clean_rows),
                    profiles,
                    allowed_aliases,
                    {u["user"]: u["history"] for u in profiles},
                    range_signal=arm in signal_rows,
                    fill_price=args.fill_price,
                )

            # Conversations are independent within a day; accounts are executed below
            # in a fixed order so the report does not depend on completion order.
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                answers = dict(zip(jobs, pool.map(ask, jobs), strict=True))

            for arm in arms:
                with_signal = arm == "llm_with_range"
                for basket, seed_portfolio in enumerate(portfolios, 1):
                    for start in batches:
                        batch = users[start : start + 10]
                        decisions = {}
                        retrieved = set()
                        if arm in histories:
                            raw, trace = answers[arm, basket, start]
                            for field, value in trace["usage"].items():
                                usage[arm][field] += value
                            decisions = {
                                int(item["user"]): item
                                for item in raw
                                if isinstance(item, dict) and "user" in item
                            }
                            retrieved = trace["retrieved"]
                            if with_signal:
                                batch_record = dict(
                                    trace,
                                    assigned_users=[u["user"] for u in batch],
                                    forbidden={
                                        u["user"]: [
                                            x["alias"]
                                            for x in histories[arm][
                                                basket, u["user"]
                                            ].context()["procedural"]
                                        ]
                                        for u in batch
                                    },
                                    held={},
                                )
                                process_batches.append(batch_record)
                        for user in batch:
                            uid = user["user"]
                            key = basket, uid
                            fallback = False
                            if arm == "buy_hold":
                                weights = None
                            elif arm == "cash":
                                weights = {}
                            elif arm == "historical_screen":
                                weights = screen_weights(
                                    rows, avg_range, user["extra_volatility"]
                                )
                            else:
                                decision = decisions.get(uid, {})
                                selection = _accepted_weights(decision, allowed_aliases)
                                fallback = (
                                    not selection and decision.get("holdings") != []
                                )
                                weights = (
                                    None
                                    if fallback
                                    else {
                                        reverse_aliases[a]: v
                                        for a, v in selection.items()
                                    }
                                )
                            if weights is not None:
                                weights = {
                                    s: min(v, args.max_position_weight)
                                    for s, v in weights.items()
                                }
                            before = books[arm][key]
                            alternatives = None
                            if arm in PAIRED_ARMS:
                                current = {
                                    reverse_aliases[item["symbol"]]: item["weight"]
                                    for item in accounts[arm][key]["current_holdings"]
                                }
                                alternatives = plan_alternatives(
                                    current, weights, history_returns,
                                    b_ranges if with_signal else history_ranges,
                                    (avg_return, avg_range), user, MAX_NAMES, args.max_position_weight,
                                )
                                if with_signal:
                                    alternatives["historical_range_fallback"] = sorted(
                                        (current.keys() | (weights or {}).keys())
                                        & (history_ranges.keys() - forecast_ranges.keys())
                                    )
                            state, filled, record = execute_open(
                                before,
                                weights,
                                previous,
                                opening,
                                closing,
                                realized,
                                index_return,
                                index_range,
                                user,
                            )
                            books[arm][key] = state
                            record.update(
                                strategy=arm,
                                session=str(session),
                                decision_session=str(decision_day),
                                starting_portfolio_id=basket,
                                user=uid,
                                risk_spread=user["extra_volatility"],
                                user_group=user["group"],
                                submission_fallback=fallback,
                            )
                            comparison_rows.append(
                                {
                                    k: record[k]
                                    for k in (
                                        "strategy",
                                        "session",
                                        "starting_portfolio_id",
                                        "user",
                                        "risk_spread",
                                        "user_group",
                                        "both_hit",
                                        "return_hit",
                                        "volatility_hit",
                                        "cash_weight",
                                        "turnover_one_way",
                                        "portfolio_return",
                                        "portfolio_range",
                                        "return_gap",
                                        "range_gap",
                                        "closing_nav",
                                        "traded_dollars",
                                        "cost_sensitivity",
                                        "submission_fallback",
                                    )
                                }
                            )
                            if alternatives is not None:
                                # Both arms are already committed. The same offline diagnostic
                                # can inspect the research forecast even for the history-only arm.
                                alternatives["research_run_id"] = reference["run_id"]
                                for plan in alternatives["plans"].values():
                                    fixed = plan["target_weights"]
                                    plan["range_revision_impact"] = range_revision_impact(
                                        alternatives["previous_weights"] if fixed is None else fixed,
                                        reference["baseline"], predicted_ranges,
                                        alternatives["estimated_range_cap"],
                                        realized_cap=record["volatility_cap"],
                                    )
                                comparison_rows[-1]["alternatives"] = score_alternatives(
                                    alternatives, before, record, previous, opening, closing,
                                    realized, index_return, index_range, user,
                                )
                            if arm in histories:
                                holdings = [
                                    {
                                        "symbol": s,
                                        "alias": aliases[s],
                                        "weight": weight,
                                        "shares": state["shares"][s],
                                        "retrieved": aliases[s] in retrieved,
                                    }
                                    for s, weight in sorted(filled.items())
                                ]
                                histories[arm][key].remember(
                                    Episode(
                                        session=str(session),
                                        holdings=tuple(
                                            (h["alias"], h["weight"]) for h in holdings
                                        ),
                                        return_hit=record["return_hit"],
                                        volatility_hit=record["volatility_hit"],
                                    )
                                )
                                if with_signal:
                                    record.update(
                                        holdings=holdings,
                                        account_before_trade=accounts[arm][key],
                                        starting_symbols=[
                                            aliases[s] for s in seed_portfolio
                                        ],
                                        watchlist_run_id=reference["run_id"],
                                        trailing_index_return=avg_return,
                                        trailing_index_range=avg_range,
                                    )
                                    batch_record["held"][uid] = [
                                        h["alias"] for h in holdings
                                    ]
                                    by_scenario[key].append(record)
                                    total_return_hits += int(record["return_hit"])
                                    total_volatility_hits += int(
                                        record["volatility_hit"]
                                    )
            if reference["baseline"]:
                skill[str(session)] = forecast_scores(
                    predicted_ranges, reference["baseline"], realized
                )

            spent = sum(item["cost"] for item in usage.values())
            print(
                f"{session}: {args.starting_portfolios} seed portfolios, "
                f"{len(users)} target profiles each; portfolio-model cost so far "
                f"${spent:.2f}",
                flush=True,
            )
            return {"run_id": reference["run_id"]}

        run_user_day(request, estimate_range, rebalance)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        partial = checkpoint.with_suffix(".tmp")
        partial.write_bytes(
            pickle.dumps(
                {
                    "signature": signature,
                    "next_offset": offset + 1,
                    "books": books,
                    "histories": histories,
                    "usage": usage,
                    "comparison_rows": comparison_rows,
                    "skill": skill,
                    "by_scenario": by_scenario,
                    "process_batches": process_batches,
                    "research_procedure": research_procedure,
                    "totals": (total_return_hits, total_volatility_hits),
                    "lists": lists,
                    "forecast_metadata": forecast_metadata,
                }
            )
        )
        partial.replace(checkpoint)

    results = []
    for portfolio_index, seed_portfolio in enumerate(portfolios, start=1):
        for user in users:
            days = by_scenario[(portfolio_index, user["user"])]
            results.append(
                {
                    **user,
                    "starting_portfolio_id": portfolio_index,
                    "starting_symbols": [aliases[symbol] for symbol in seed_portfolio],
                    "accurate_days": sum(int(day["return_hit"]) for day in days),
                    "volatility_days": sum(int(day["volatility_hit"]) for day in days),
                    "days": days,
                }
            )

    user_days = len(results) * args.days
    strategy_comparison = comparison(comparison_rows, seed=args.seed)
    payload = {
        "spec": "user_rebalance_with_range_estimate_as_one_node",
        "pool": "frozen S&P 100 constituents; S&P 500 is the scoring index",
        "execution": (
            "target weights decided before the session; filled at "
            + ("(open + high + low + close) / 4" if args.fill_price == "ohlc4" else "the open")
        ),
        "arms": list(arms),
        "headline": headline(strategy_comparison),
        "strategy_comparison": strategy_comparison,
        "portfolio_model_usage": usage,
        "portfolio_model_cost": sum(item["cost"] for item in usage.values()),
        "strategy_account_days": comparison_rows,
        "alternative_comparison": alternative_summary(comparison_rows),
        "cost_sensitivity": cost_summary(comparison_rows),
        "forecast_skill_by_session": skill,
        "forecast_skill": skill_summary(skill),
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
        "cost_sensitivity_note": (
            "record only: 0/5/10 bp charged on the dollars of every stock bought or sold; "
            "accounts and the A/B headline still trade cost-free"
        ),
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
        "procedure": {
            "benchmarks": [
                *score_allocation_process(process_batches)["benchmarks"],
                *score_account_process(results),
            ]
        },
        "research_procedure": {
            "days": research_procedure,
            "benchmarks": _pool_benchmarks(research_procedure),
        },
        "watchlist_mode": "generated" if forecaster else "archived",
        "watchlist_policy": forecaster.adaptive.policy
        if forecaster
        else args.watchlist_policy,
        "watchlist_source": str(
            args.watchlists or args.forecast_config or FORECAST_CONFIG
        ),
        "forecast_metadata": forecast_metadata,
        "ranking_is_advisory": True,
        "decision_watchlists": {
            str(day): [
                {"rank": rank, "symbol": symbol, "run_id": run}
                for rank, (symbol, run) in sorted(lists[day].items())
            ]
            for day in sessions[first_end : first_end + args.days]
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
    args.output.write_text(json.dumps(payload, indent=2, default=_json_ready) + "\n")
    checkpoint.unlink(missing_ok=True)
    print(goal_table(strategy_comparison))
    print(
        procedure_table(
            [
                ("Portfolio procedure accuracy", payload["procedure"]["benchmarks"]),
                ("Research procedure accuracy", payload["research_procedure"]["benchmarks"]),
            ]
        )
    )
    if payload["alternative_comparison"]:
        print(alternative_table(payload["alternative_comparison"]))
    if payload["cost_sensitivity"]:
        print(cost_table(payload["cost_sensitivity"]))


if __name__ == "__main__":
    main()
