"""Shared market helpers for the user rebalance workflow.

Running this file starts that workflow. Return is the next close divided by
today's close, minus one. Range is that session's (high - low) / low.
"""

from __future__ import annotations

import json
import math
import time
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from openai import OpenAI

from financial_strategy.portfolio.procedure import (
    canonical_symbol,
    judge_tool_call,
    submission_weights_ok,
)

ROOT = Path(__file__).resolve().parents[1]
BARS = ROOT / "data/2023-11-01_2026-10-30/market/sp500_ranges.parquet"
POOL = ROOT / "data/2023-11-01_2026-10-30/universe/sp100_symbols.json"
MODEL = "openai/gpt-5.6-luna"
LOOKBACK = 60
MIN_OBSERVATIONS = 40
MAX_NAMES = 5
DAYS = 3
INDEX_SYMBOLS = {"spx": "^GSPC"}
# Two kinds of user, all graded every day against the S&P 500.
# Cautious users accept trailing the index in exchange for a smaller range than the
# index: a negative return target always comes with a negative range allowance.
# Aggressive users ask to beat the index and accept a wider range for it: a positive
# target always comes with a positive allowance. Mixed signs are excluded: nobody wants
# a lower return for more risk, and more return for less risk is not a fair ask.
CAUTIOUS_RETURNS = (-0.004, -0.002, -0.001, -0.0005, -0.0002)
# Kept small: the index's own daily range is about 1%, so -0.4% still leaves room for
# low-range stocks plus cash rather than forcing an all-cash book.
CAUTIOUS_RANGES = (-0.004, -0.002)
# On the S&P 100 panel (2023-11 to 2026-10) a random five-stock equal-weight book
# clears +0.05% on about 47% of days and +0.8% on about 15%.
AGGRESSIVE_RETURNS = (0.0005, 0.001, 0.002, 0.003, 0.004, 0.005, 0.0065, 0.008)
# Near the 10/25/50/75/90% quantiles of (five-stock book range - index range).
AGGRESSIVE_RANGES = (0.005, 0.009, 0.013, 0.018, 0.025)
USER_GROUPS = (
    ("cautious", CAUTIOUS_RETURNS, CAUTIOUS_RANGES),
    ("aggressive", AGGRESSIVE_RETURNS, AGGRESSIVE_RANGES),
)
RETURN_SPREADS = CAUTIOUS_RETURNS + AGGRESSIVE_RETURNS
VOL_SPREADS = CAUTIOUS_RANGES + AGGRESSIVE_RANGES


def user_grid() -> list[dict]:
    """10 cautious and 40 aggressive users; return and range allowance share a sign."""

    users = []
    for group, returns, ranges in USER_GROUPS:
        for excess_return in returns:
            for extra_volatility in ranges:
                if (excess_return > 0) != (extra_volatility > 0) or 0 in (
                    excess_return,
                    extra_volatility,
                ):
                    raise ValueError("Return target and range allowance must share a sign")
                users.append(
                    {
                        "user": len(users) + 1,
                        "group": group,
                        "benchmark": "spx",
                        "excess_return": excess_return,
                        "extra_volatility": extra_volatility,
                    }
                )
    return users


def pool_symbols() -> set[str]:
    """Return the S&P 100 price tickers. Alphabet is included once, as GOOGL."""

    payload = json.loads(POOL.read_text())
    symbols = {
        item["symbol"].strip().upper().replace(".", "-")
        for item in payload["securities"]
    }
    if len(symbols) != 100:
        raise ValueError(f"{POOL} must contain 100 symbols, found {len(symbols)}")
    return symbols


def main() -> None:
    """Run the user rebalance workflow. This file no longer builds a book from scratch."""

    from run_llm_portfolio_rebalance import main as rebalance_main

    rebalance_main()


def _load_bars(allowed: set[str]) -> dict[str, pl.DataFrame]:
    names = sorted(allowed | set(INDEX_SYMBOLS.values()))
    if BARS.exists():
        frame = pl.read_parquet(BARS)
    else:
        frame = _download_bars(names)
        BARS.parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(BARS)
    frame = frame.filter(pl.col("symbol").is_in(names))
    close = frame.pivot(on="symbol", index="session", values="close").sort("session")
    high = frame.pivot(on="symbol", index="session", values="high").sort("session")
    low = frame.pivot(on="symbol", index="session", values="low").sort("session")
    columns = [
        column
        for column in close.columns
        if column == "session" or (column in high.columns and column in low.columns)
    ]
    return {
        "close": close.select(columns),
        "high": high.select(columns),
        "low": low.select(columns),
    }


def _download_bars(symbols: list[str]) -> pl.DataFrame:
    import yfinance as yf

    frames: list[pl.DataFrame] = []
    exclusive_end = "2026-10-31"
    for offset in range(0, len(symbols), 40):
        chunk = symbols[offset : offset + 40]
        print(f"bars {offset // 40 + 1}/{(len(symbols) + 39) // 40}", flush=True)
        downloaded = yf.download(
            chunk,
            start="2023-07-01",
            end=exclusive_end,
            auto_adjust=True,
            group_by="ticker",
            threads=True,
            progress=False,
        )
        frames.append(_bars_from_yahoo(downloaded, chunk))
    bars = pl.concat([frame for frame in frames if frame.height], how="vertical")
    return bars.unique(subset=["session", "symbol"], keep="last").sort(["symbol", "session"])


def _bars_from_yahoo(downloaded: object, symbols: list[str]) -> pl.DataFrame:
    import pandas as pd

    empty = pl.DataFrame(
        schema={
            "session": pl.Date,
            "symbol": pl.Utf8,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
        }
    )
    if not isinstance(downloaded, pd.DataFrame) or downloaded.empty:
        return empty
    records: list[dict] = []
    if isinstance(downloaded.columns, pd.MultiIndex):
        levels = [set(downloaded.columns.get_level_values(level)) for level in range(2)]
        symbol_level = 0 if set(symbols) & levels[0] else 1
        panels = {
            symbol: downloaded.xs(symbol, axis=1, level=symbol_level)
            for symbol in symbols
            if symbol in downloaded.columns.get_level_values(symbol_level)
        }
    else:
        panels = {symbols[0]: downloaded} if len(symbols) == 1 else {}
    for symbol, panel in panels.items():
        columns = {str(name).lower(): name for name in panel.columns}
        if not {"high", "low", "close"} <= set(columns):
            continue
        for stamp, row in panel.iterrows():
            high = float(row[columns["high"]])
            low = float(row[columns["low"]])
            close = float(row[columns["close"]])
            if not (math.isfinite(high) and math.isfinite(low) and math.isfinite(close)):
                continue
            if low <= 0 or close <= 0 or high < low:
                continue
            session = stamp.date() if hasattr(stamp, "date") else stamp
            records.append(
                {"session": session, "symbol": symbol, "high": high, "low": low, "close": close}
            )
    if not records:
        return empty
    return pl.DataFrame(records).with_columns(pl.col("session").cast(pl.Date))


def _usable_columns(
    window: np.ndarray,
    range_window: np.ndarray,
    outcome: np.ndarray,
    outcome_range: np.ndarray,
    symbols: list[str],
) -> list[int]:
    usable = []
    for index, _symbol in enumerate(symbols):
        returns_ok = np.isfinite(window[:, index]).all() and np.isfinite(outcome[index])
        ranges_ok = np.isfinite(range_window[:, index]).all() and np.isfinite(outcome_range[index])
        if returns_ok and ranges_ok and window.shape[0] >= MIN_OBSERVATIONS:
            usable.append(index)
    return usable


def _stock_rows(
    window: np.ndarray, range_window: np.ndarray, symbols: list[str], usable: list[int]
) -> list[dict]:
    rows = [
        {
            "symbol": symbols[index],
            "daily_return": _mean(window[:, index]),
            "daily_volatility": _mean(range_window[:, index]),
        }
        for index in usable
    ]
    rows.sort(key=lambda item: item["daily_return"], reverse=True)
    return rows


def session_ranges(highs: np.ndarray, lows: np.ndarray) -> np.ndarray:
    """(high - low) / low for the session that the aligned close-to-close return covers."""

    session_low = lows[1:]
    width = highs[1:] - session_low
    ranges = np.full(width.shape, np.nan, dtype=float)
    ok = np.isfinite(session_low) & (session_low > 0) & np.isfinite(highs[1:])
    ranges[ok] = width[ok] / session_low[ok]
    return ranges


def _mean(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(finite.mean())


_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_index",
            "description": "Trailing average daily return and high-low range for the S&P 500.",
            "parameters": {
                "type": "object",
                "properties": {"benchmark": {"type": "string", "enum": ["spx"]}},
                "required": ["benchmark"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_symbols",
            "description": (
                "Trailing average daily return and trailing average high-low range for up to "
                "20 company ids. These are history through the previous close, not the target "
                "session's realized return or range."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "symbols": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "maxItems": 20,
                    }
                },
                "required": ["symbols"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "screen",
            "description": (
                "Rank company ids. daily_return and daily_volatility are trailing averages "
                "through the previous close for every eligible id. range_rank is the target "
                "session's swing forecast (1 = widest predicted swing) and is a risk reference "
                "for the user's cap. "
                "A range_rank sort lists only ids that have a forecast."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sort": {
                        "type": "string",
                        "enum": ["daily_return", "daily_volatility", "range_rank"],
                    },
                    "descending": {"type": "boolean"},
                    "offset": {"type": "integer", "minimum": 0},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20},
                },
                "required": ["sort", "descending", "limit"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_portfolios",
            "description": "Submit one portfolio per user.",
            "parameters": {
                "type": "object",
                "properties": {
                    "portfolios": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "user": {"type": "integer"},
                                "holdings": {"type": "array"},
                                "cash_weight": {"type": "number"},
                            },
                            "required": ["user", "holdings", "cash_weight"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["portfolios"],
                "additionalProperties": False,
            },
        },
    },
]


def _tool_result(
    name: str,
    arguments: object,
    ok: bool,
    reason: str,
    rows: list[dict],
    index_stats: dict[str, tuple[float, float]],
) -> dict:
    if not ok or not isinstance(arguments, dict):
        return {"error": reason or "invalid call"}
    if name == "get_index":
        average_return, average_range = index_stats["^GSPC"]
        return {
            "benchmark": "spx",
            "average_daily_return": average_return,
            "average_daily_range": average_range,
        }
    if name == "get_symbols":
        wanted = {canonical_symbol(symbol) for symbol in arguments["symbols"]}
        return {"rows": [row for row in rows if row["symbol"] in wanted]}
    if name == "screen":
        field = arguments["sort"]
        ordered = sorted(
            (row for row in rows if row.get(field) is not None),
            key=lambda row: row[field], reverse=arguments["descending"]
        )
        start = arguments.get("offset", 0)
        return {"rows": ordered[start:start + arguments["limit"]]}
    return {"accepted": True}


def _ask_model(
    client: OpenAI,
    session: date,
    index_stats: dict[str, tuple[float, float]],
    rows: list[dict],
    users: list[dict],
    universe: set[str],
    memory_notes: dict[int, str],
    *, range_signal: bool = False, fill_price: str = "ohlc4",
) -> tuple[list[dict], dict]:
    lines = []
    rebalance = any("current_holdings" in user for user in users)
    for user in users:
        current = ""
        if "current_holdings" in user:
            held = user.get("current_holdings") or []
            rendered = ", ".join(
                f"{item['symbol']} {float(item['weight']):.4f}"
                for item in held
            ) or "cash"
            current = (
                f"Current holdings at the previous close: {rendered}; "
                f"cash weight {float(user.get('current_cash_weight', 1.0)):.4f}.\n"
            )
            current += (
                f"Available cash USD {user['current_cash_dollars']:.2f}; "
                f"portfolio value USD {user['current_nav']:.2f}.\n" if "current_nav" in user else ""
            )
        lines.append(
            f"user {user['user']}: daily return spread {user['excess_return']:.6f}, "
            f"daily high-low spread {user['extra_volatility']:.6f} versus the S&P 500\n"
            f"{current}{memory_notes[user['user']]}"
        )
    action = (
        "Rebalance each user's current portfolio for the target session."
        if rebalance
        else "Allocate a portfolio for each user."
    )
    position_cap = ""
    if rebalance:
        caps = {
            float(user.get("max_position_weight", 1.0))
            for user in users
        }
        if len(caps) == 1:
            position_cap = (
                f"No single stock may exceed {next(iter(caps)):.0%} of portfolio value. "
            )
    fill_description = {
        "open": "the target session's opening price",
        "ohlc4": "the target session's simulated average price (open + high + low + close) / 4",
    }[fill_price]
    tool_plan = (
        "Start with the user's targets, holdings, cash and history. Choose target weights "
        f"before the target session opens. Orders fill at {fill_description}. "
        "Old holdings earn their return until that fill. "
        "The user's range is graded on the new weights over the whole session. Use get_index, screen and get_symbols on the S&P 100. Consider "
        "trailing daily_return and daily_volatility when balancing the user's two targets. "
        "Then submit the target weights. "
    )
    selection = "Only hold ids from the S&P 100 table returned by screen or get_symbols."
    if range_signal:
        selection += (
            " Where available, predicted_range is the target session's expected (high-low)/low, "
            "the session about to open. range_rank 1 is widest. Consider these signals "
            "alongside trailing risk and return."
        )
    prompt = (
        f"Before the regular session opens on {session.isoformat()}, {action} "
        "Company identities are masked. Use only ids such as company_0001, never exchange tickers. "
        "Working memory is today's tool results. The memory block under each user contains only "
        "earlier completed sessions. "
        + tool_plan
        + "Return target portfolio weights. Hold at most 5 ids. "
        + "Weights are positive and sum to at most 1; "
        + position_cap
        + "uninvested weight is cash. Fractional shares are allowed by the simulator. "
        "Cash has zero return and zero high-low range. "
        "The return goal is the target session's realized S&P 500 close-to-close return plus "
        "the user's spread. The index averages available now are historical references. "
        "The range cap is the target session's realized index high-low range plus the user's spread, "
        "and it cannot go below zero. Spreads can be negative: a cautious user accepts a return "
        "below the index's in exchange for a range below the index's, while an aggressive user "
        "asks to beat the index and allows a wider range. "
        f"{selection}\n"
        + "\n".join(lines)
    )
    messages: list[dict] = [{"role": "user", "content": prompt}]
    retrieved: set[str] = set()
    call_log: list[dict] = []
    portfolios: list[dict] = []
    submitted = False
    submitted_users: list[int] = []
    usage = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0}
    for _round in range(6):
        response = _create_with_retry(client, messages)
        usage["requests"] += 1
        if response.usage is not None:
            usage["prompt_tokens"] += int(response.usage.prompt_tokens or 0)
            usage["completion_tokens"] += int(response.usage.completion_tokens or 0)
            usage["cost"] += float(getattr(response.usage, "cost", None) or 0.0)
        message = response.choices[0].message
        calls = message.tool_calls or []
        if not calls:
            break
        messages.append(message.model_dump(exclude_none=True))
        for call in calls:
            try:
                arguments = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = None
            ok, reason = judge_tool_call(call.function.name, arguments, universe)
            entry = {
                "name": call.function.name,
                "correct": ok,
                "symbols": _argument_symbols(call.function.name, arguments),
            }
            if call.function.name == "submit_portfolios":
                entry["weights_ok"] = ok and submission_weights_ok(arguments)
            call_log.append(entry)
            body = _tool_result(call.function.name, arguments, ok, reason, rows, index_stats)
            if ok and call.function.name == "get_symbols":
                retrieved.update(canonical_symbol(symbol) for symbol in arguments["symbols"])
            if ok and call.function.name == "screen":
                retrieved.update(row["symbol"] for row in body["rows"])
            if ok and call.function.name == "submit_portfolios":
                portfolios = arguments["portfolios"]
                submitted = True
                submitted_users = [
                    int(item["user"])
                    for item in portfolios
                    if isinstance(item, dict) and "user" in item
                ]
            messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": json.dumps(body)}
            )
        if submitted:
            break
    return portfolios, {
        "retrieved": retrieved,
        "calls": call_log,
        "submitted": submitted,
        "submitted_users": submitted_users,
        "usage": usage,
    }


def _create_with_retry(client: OpenAI, messages: list[dict], attempts: int = 4):
    """Retry transient API failures so one bad request does not end a long run."""

    for attempt in range(attempts):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=_TOOLS,
                tool_choice="auto",
                max_tokens=8000,
                extra_body={"usage": {"include": True}},
            )
            if not response.choices:
                raise RuntimeError("empty model response")
            return response
        except Exception:
            if attempt == attempts - 1:
                raise
            time.sleep(5 * 2**attempt)
    raise AssertionError("unreachable")


def _argument_symbols(name: str, arguments: object) -> list[str]:
    if not isinstance(arguments, dict):
        return []
    if name == "get_symbols" and isinstance(arguments.get("symbols"), list):
        return [symbol for symbol in arguments["symbols"] if isinstance(symbol, str)]
    if name != "submit_portfolios" or not isinstance(arguments.get("portfolios"), list):
        return []
    symbols = []
    for portfolio in arguments["portfolios"]:
        if not isinstance(portfolio, dict):
            continue
        for holding in portfolio.get("holdings") or []:
            if isinstance(holding, dict) and isinstance(holding.get("symbol"), str):
                symbols.append(holding["symbol"])
    return symbols


def _accepted_weights(decision: dict, allowed: set[str]) -> dict[str, float]:
    holdings = decision.get("holdings")
    if not isinstance(holdings, list):
        return {}
    weights: dict[str, float] = {}
    for item in holdings:
        if not isinstance(item, dict):
            continue
        symbol = canonical_symbol(str(item.get("symbol", "")))
        try:
            weight = float(item.get("weight", 0))
        except (TypeError, ValueError):
            continue
        if symbol not in allowed or not math.isfinite(weight) or weight <= 0 or symbol in weights:
            continue
        weights[symbol] = weight
        if len(weights) == MAX_NAMES:
            break
    total = sum(weights.values())
    if total > 1.5:
        weights = {symbol: weight / 100 for symbol, weight in weights.items()}
        total = sum(weights.values())
    if total > 1:
        weights = {symbol: weight / total for symbol, weight in weights.items()}
    return weights


if __name__ == "__main__":
    main()
