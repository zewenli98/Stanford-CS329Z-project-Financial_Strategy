"""Apply the native cash guard to frozen free-cash model orders, carrying shares across sessions."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

import numpy as np
from october_portfolio_study import atomic_json, cash_guard
from report_october_portfolio_attribution import DIRECTORY, index_unique
from run_llm_portfolio_days import (
    INDEX_SYMBOLS,
    _load_bars,
    pool_symbols,
    session_ranges,
    user_grid,
)
from run_llm_portfolio_rebalance import ROOT, _fill_prices, _initial_state, _json_ready
from trace_october_research_effect import latest

from financial_strategy.portfolio.paired import execute_open
from financial_strategy.portfolio.procedure import company_aliases


def market_inputs(path):
    stocks = sorted(pool_symbols())
    idx = INDEX_SYMBOLS["spx"]
    bars = _load_bars(set(stocks), path=path)
    days = bars["close"]["session"].to_list()
    first = next(i for i, d in enumerate(days) if str(d) == "2026-10-01")
    last = next(i for i, d in enumerate(days) if str(d) == "2026-10-30")
    sessions = days[first : last + 1]
    if len(sessions) != 22 or str(days[first - 1]) != "2026-09-30":
        raise ValueError("Market snapshot does not cover the October experiment")
    cols = [*stocks, idx]
    prices = {
        f: x.select(cols).to_numpy()[first - 1 : last + 1].astype(float) for f, x in bars.items()
    }
    close = prices["close"]
    widths = session_ranges(prices["high"], prices["low"])
    opens = _fill_prices(stocks, sessions, close[1:], "ohlc4")
    if not np.isfinite(opens).all() or (opens <= 0).any():
        raise ValueError("Missing native fill prices")

    def stock_map(values):
        return dict(zip(stocks, values[: len(stocks)], strict=True))

    market = {
        str(d): (
            stock_map(close[i]),
            stock_map(opens[i]),
            stock_map(close[i + 1]),
            stock_map(widths[i]),
            close[i + 1, -1] / close[i, -1] - 1,
            widths[i, -1],
        )
        for i, d in enumerate(sessions)
    }
    return stocks, close[0], market


def read_report(path, signal, mode, dates, profiles, hashes):
    report = json.loads(path.read_text(encoding="utf-8"))
    sig = report["october_signature"]
    if (
        report["signal_arm"] != signal
        or report["cash_rule"] != mode
        or sig["market_files"] != hashes
        or sig["fill_price"] != "ohlc4"
        or report["transaction_cost_rate"] != 0
        or report["starting_portfolios"] != 1
        or sig["capital"] != 100_000
        or sig["max_position_weight"] != 0.4
    ):
        raise ValueError(f"Unexpected report settings: {path}")
    rows = index_unique(report["strategy_account_days"], lambda r: (r["session"], r["user"]))
    if set(rows) != {(d, u) for d in dates for u in profiles}:
        raise ValueError(f"Unexpected accounts or dates: {path}")
    return report, rows


def replay(free, profiles, seed, stocks, initial, market, guard):
    states = {u: _initial_state(seed, stocks, initial, 100_000.0) for u in profiles}
    outcome = {}
    for d in sorted({s for s, _ in free}):
        for uid, profile in profiles.items():
            original = free[d, uid]
            weights = original["native_target"]
            reason = "none"
            if guard:
                weights, reason = cash_guard(states[uid], weights, market[d][1], seed)
            state, filled, r = execute_open(states[uid], weights, *market[d], profile)
            r.update(
                closing_shares=state["shares"],
                closing_cash_dollars=state["cash"],
                closing_cash_weight=state["cash"] / r["closing_nav"],
                fill_stock_weights=filled,
                executed_target=weights,
                cash_guard=reason,
            )
            if guard:
                if r["cash_weight"] > 0.2 + 1e-12:
                    raise ValueError("Cash exceeds 20% at fill")
            else:
                for field in (
                    "starting_nav",
                    "execution_nav",
                    "closing_nav",
                    "closing_shares",
                    "closing_cash_dollars",
                    "fill_stock_weights",
                    "closing_cash_weight",
                    "cash_weight",
                    "turnover_one_way",
                    "traded_dollars",
                    "return_hit",
                    "volatility_hit",
                    "both_hit",
                    "portfolio_return",
                    "portfolio_range",
                    "return_gap",
                    "range_gap",
                    "executed_target",
                    "cash_guard",
                    "cost_sensitivity",
                ):
                    if original[field] != r[field]:
                        raise ValueError(
                            f"Free replay mismatch {d}/{uid}/{field}: "
                            f"{original[field]} vs {r[field]}"
                        )
            states[uid] = state
            outcome[d, uid] = r
    return outcome


def summarize(rows):
    terminal = max(d for d, _ in rows)
    nav = fmean(r["closing_nav"] for (d, _), r in rows.items() if d == terminal)
    summary = {
        "account_days": len(rows),
        "first_session": min(d for d, _ in rows),
        "last_session": terminal,
        "terminal_mean_nav": nav,
        "mean_cumulative_return_pct": 100 * (nav / 100_000.0 - 1),
        "mean_fill_cash_pct": 100 * fmean(r["cash_weight"] for r in rows.values()),
        "mean_daily_return_pct": 100 * fmean(r["portfolio_return"] for r in rows.values()),
        "mean_daily_range_pct": 100 * fmean(r["portfolio_range"] for r in rows.values()),
    }
    for field, label in (
        ("return_hit", "return"),
        ("volatility_hit", "risk"),
        ("both_hit", "joint"),
    ):
        hits = sum(bool(r[field]) for r in rows.values())
        summary[label + "_hits"] = hits
        summary[label + "_hit_rate_pct"] = 100 * hits / len(rows)
    return summary


def contrasts(left, right):
    if left.keys() != right.keys():
        raise ValueError("Unequal matched accounts")
    a, b = summarize(left), summarize(right)
    diffs = {
        k: b[k] - a[k] for k in b if k not in ("account_days", "first_session", "last_session")
    }
    flips = {}
    for field in ("volatility_hit", "return_hit", "both_hit"):
        flips[field] = {
            "gained": sum(not left[k][field] and right[k][field] for k in left),
            "lost": sum(left[k][field] and not right[k][field] for k in left),
        }
    return {"delta": diffs, "flips": flips}


def build(directory, price_path):
    stocks, initial, market = market_inputs(price_path)
    raw = ROOT / "data/2023-11-01_2026-10-30/market/daily_bars.parquet"
    hashes = {}
    for label, path in (("history", price_path), ("execution", raw)):
        with path.open("rb") as stream:
            hashes[label] = hashlib.file_digest(stream, "sha256").hexdigest()
    dates = list(market)
    profiles = {p["user"]: p for p in user_grid()}
    aliases = {v: k for k, v in company_aliases(stocks).items()}
    out = {
        "method": (
            "Each order is the original free-arm target for that account and date. None holds "
            "the existing shares. An empty order targets all cash. The replay carries shares "
            "and cash forward from the common starting basket and applies the native 20% "
            "cash guard at the fill. The separate live cap20 model makes its own decisions "
            "from its own accounts and histories."
        ),
        "verification": (
            "The unguarded replay reproduces each free account-day exactly, including starting, "
            "execution and closing NAV, fill weights, shares, cash, turnover, traded dollars, "
            "returns, ranges, orders, gaps, hits and cost sensitivities."
        ),
        "market_sha256": hashes,
        "arms": {},
    }
    for signal in ("A", "B0", "B"):
        free_path, free_dates = (
            latest(directory, "free", dates)
            if signal == "B"
            else (directory / f"{signal}_free.json", dates)
        )
        if free_path is None:
            continue
        source, free = read_report(free_path, signal, "free", free_dates, profiles, hashes)
        basket = [aliases[a] for a in source["starting_baskets"][0]["symbols"]]
        original = replay(free, profiles, basket, stocks, initial, market, False)
        imposed = replay(free, profiles, basket, stocks, initial, market, True)
        info = {
            "free_source": str(free_path),
            "unguarded_exact_match_account_days": len(free),
            "actual_free": summarize(original),
            "frozen_free_orders_with_cap20": summarize(imposed),
            "mechanical_minus_actual_free": contrasts(original, imposed),
            "guard_reasons": dict(Counter(r["cash_guard"] for r in imposed.values())),
        }
        cap_path, cap_dates = (
            latest(directory, "cap20", dates)
            if signal == "B"
            else (directory / f"{signal}_cap20.json", dates)
        )
        if cap_path is not None and cap_path.is_file():
            cap_report, cap = read_report(cap_path, signal, "cap20", cap_dates, profiles, hashes)
            if cap_report["starting_baskets"] != source["starting_baskets"]:
                raise ValueError("Starting baskets differ")
            overlap = original.keys() & cap.keys()
            f = {k: original[k] for k in overlap}
            m = {k: imposed[k] for k in overlap}
            c = {k: cap[k] for k in overlap}
            info["matched_live_window"] = {
                "live_cap_source": str(cap_path),
                "actual_free": summarize(f),
                "frozen_free_orders_with_cap20": summarize(m),
                "actual_model_with_cap20": summarize(c),
                "mechanical_minus_free": contrasts(f, m),
                "actual_cap_minus_mechanical": contrasts(m, c),
                "actual_cap_minus_free": contrasts(f, c),
            }
        out["arms"][signal] = info
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DIRECTORY)
    parser.add_argument("--portfolio-bars", type=Path)
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    d = opts.directory
    r = build(d, opts.portfolio_bars or d / "rosina_prices_retry.parquet")
    atomic_json(opts.output or d / "cash_order_replay.json", r, default=_json_ready, indent=2)
    print(
        "Matched original free account-days:",
        {s: v["unguarded_exact_match_account_days"] for s, v in r["arms"].items()},
    )
