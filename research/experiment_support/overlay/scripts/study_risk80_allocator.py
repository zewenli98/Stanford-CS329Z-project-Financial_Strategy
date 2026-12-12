"""Replay premarket low-range stock allocation policies under Rosina's 20% fill cash limit."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np
import polars as pl
from october_portfolio_study import atomic_json
from research_deterministic_allocation import point_in_time_earnings
from run_llm_portfolio_days import LOOKBACK, _load_bars, _stock_rows, pool_symbols, user_grid
from run_llm_portfolio_rebalance import (
    ROOT,
    _fill_prices,
    _history_columns,
    _initial_state,
    _seed_portfolios,
)

from financial_strategy.portfolio.paired import execute_open
from financial_strategy.portfolio.procedure import company_aliases

PRIMARY = "median20_trim60_low2"
DIAGNOSTICS = (
    "mean20_low2",
    "mean20_low3",
    "mean20_low5",
    "median20_low2",
    "mean60_low2",
    "mean120_low2",
    "har_low2",
    "upper_tail_low2",
    "relative_low2",
    "pair_hit60",
    "pair_hit120",
    "rolling_ridge_low2",
    "rolling_ridge_earnings_low2",
    "relative_earnings_low2",
    "mean252_low2",
    "relative252_low2",
    "quiet_market_low2",
    "pair_regime120",
)
WINDOWS = tuple(f"2026-{m:02d}" for m in range(1, 11)) + ("2025-10",)
CALIBRATION = ("2024-01", "2025-12")
OUTPUT = ROOT / "research_runs/risk80/allocator"


def load_market(path):
    stocks = sorted(pool_symbols())
    symbols = [*stocks, "^GSPC"]
    frames = _load_bars(set(stocks), path=path)
    dates = frames["close"]["session"].to_list()
    values = {name: f.select(symbols).to_numpy().astype(float) for name, f in frames.items()}
    closes = values["close"]
    widths = (values["high"] - values["low"]) / values["low"]
    returns = np.full_like(closes, np.nan)
    returns[1:] = closes[1:] / closes[:-1] - 1
    return stocks, dates, closes, widths, returns


def rolling_ridge(widths, returns):
    """Predict log(stock range / index range) from previous-close features only."""
    days, cols = widths.shape
    names = cols - 1
    size = 7
    predicted = np.full((days, names), np.nan)
    gram = np.zeros((days, size, size))
    cross = np.zeros((days, size))
    for d in range(60, days):
        rng = widths[d - 60 : d, :]
        movement = np.abs(returns[d - 60 : d, :])
        bench = rng[:, -1]

        def relative(series):
            return np.log(np.maximum(series[:-1], 1e-6) / max(series[-1], 1e-6))

        x = np.column_stack(
            [
                np.ones(names),
                relative(rng[-1]),
                relative(rng[-5:].mean(axis=0)),
                relative(np.median(rng[-20:], axis=0)),
                relative(rng.mean(axis=0)),
                relative(movement[-20:].mean(axis=0)),
                np.log(np.maximum(np.median(rng[:, :-1] / bench[:, None], axis=0), 1e-6)),
            ]
        )
        # Each refit includes at most 126 completed target sessions and all eligible names.
        past = slice(max(60, d - 126), d)
        g = gram[past].sum(axis=0)
        v = cross[past].sum(axis=0)
        if g[0, 0] >= 1000:
            reg = np.diag([0] + [0.01 * g[0, 0]] * (size - 1))
            beta = np.linalg.solve(g + reg, v)
            predicted[d] = np.exp(x @ beta)
        target = relative(widths[d])
        valid = np.isfinite(x).all(axis=1) & np.isfinite(target)
        xx = x[valid]
        gram[d] = xx.T @ xx
        cross[d] = xx.T @ target[valid]
    return predicted


def plans(widths, closes, returns, i, spreads, *, ridge=None, event=None):
    # All end-exclusive slices stop at yesterday's close. Today's width is scoring-only.
    h = widths[i - 120 : i, :-1]
    idx = widths[i - 120 : i, -1]
    ok = (
        np.isfinite(h[-60:]).all(axis=0)
        & np.isfinite(returns[i - 60 : i, :-1]).all(axis=0)
        & (closes[i - 1, :-1] > 0)
    )
    if int(ok.sum()) < 12:
        raise ValueError("Insufficient point-in-time eligible histories")
    m20 = h[-20:].mean(axis=0)
    med20 = np.median(h[-20:], axis=0)
    m60 = h[-60:].mean(axis=0)
    trimmed = np.sort(h[-60:], axis=0)[6:-6].mean(axis=0)
    primary = (med20 + trimmed) / 2
    longer = widths[max(0, i - 252) : i]
    relative60 = np.median(h[-60:] / idx[-60:, None], axis=0)
    quiet = idx <= np.median(idx)
    event = np.ones(len(primary)) if event is None else event
    scores = {
        PRIMARY: (primary, 2),
        "mean20_low2": (m20, 2),
        "mean20_low3": (m20, 3),
        "mean20_low5": (m20, 5),
        "median20_low2": (med20, 2),
        "mean60_low2": (m60, 2),
        "mean120_low2": (h.mean(axis=0), 2),
        "har_low2": (0.2 * h[-5:].mean(axis=0) + 0.3 * m20 + 0.5 * m60, 2),
        "upper_tail_low2": (0.5 * primary + 0.5 * np.quantile(h[-60:], 0.8, axis=0), 2),
        "relative_low2": (relative60, 2),
        "relative_earnings_low2": (relative60 * event, 2),
        "mean252_low2": (longer[:, :-1].mean(axis=0), 2),
        "relative252_low2": (np.median(longer[:, :-1] / longer[:, -1, None], axis=0), 2),
        "quiet_market_low2": (np.median(h[quiet] / idx[quiet, None], axis=0), 2),
    }
    if ridge is not None:
        scores.update(rolling_ridge_low2=(ridge, 2), rolling_ridge_earnings_low2=(ridge * event, 2))

    def minimum(score, k):
        finite = np.where(ok & np.isfinite(score), score, np.inf)
        ids = np.argsort(finite, kind="stable")[:k]
        if not np.isfinite(finite[ids]).all():
            raise ValueError("Insufficient eligible names")
        return tuple(int(x) for x in ids)

    result = {name: {v: minimum(cost, k) for v in spreads} for name, (cost, k) in scores.items()}
    # Search only currently low-risk stocks to reduce in-sample selection of lucky pairs.
    for days in (60, 120):
        recent = h[-days:]
        index = idx[-days:]
        allowed = ok & np.isfinite(recent).all(axis=0)
        names = minimum(np.where(allowed, primary, np.inf), 12)
        pairs = np.array(list(itertools.combinations(names, 2)))
        pair_width = 0.4 * (recent[:, pairs[:, 0]] + recent[:, pairs[:, 1]])
        age = np.arange(days - 1, -1, -1)
        weights = 2.0 ** (-age / (days / 2))
        weights /= weights.sum()
        choices = {}
        conditioned = {}
        if days == 120:
            # Each historical example receives a weight based only on its own prior five
            # index ranges and today's prior five. Use continuous weights to avoid a cutoff.
            before = widths[i - 125 : i, -1]
            if before.shape[0] != 125:
                raise ValueError("Insufficient index history")
            lag = np.convolve(before, np.ones(5) / 5, mode="valid")
            proximity = np.exp(-0.5 * (np.log(lag[:-1] / lag[-1]) / 0.35) ** 2)
            regime = weights * proximity
        for spread in spreads:
            gap = np.maximum(0.0, index + spread)[:, None] - pair_width
            p = 1 / (1 + np.exp(np.clip(-gap / 0.002, -60, 60)))
            best = int(np.argmax(np.sum(weights[:, None] * p, axis=0)))
            choices[spread] = tuple(int(x) for x in pairs[best])
            if days == 120:
                near = int(np.argmax(np.sum(regime[:, None] * p, axis=0)))
                conditioned[spread] = tuple(int(x) for x in pairs[near])
        result["pair_hit" + str(days)] = choices
        if days == 120:
            result["pair_regime120"] = conditioned
    return result


def summarize(rows):
    n = len(rows)
    last = max(r["session"] for r in rows)
    end = fmean(r["closing_nav"] for r in rows if r["session"] == last)
    out = {
        "account_days": n,
        "terminal_mean_nav": end,
        "mean_cumulative_return_pct": 100 * (end / 100000 - 1),
        "mean_fill_cash_pct": 100 * fmean(r["cash_weight"] for r in rows),
        "mean_daily_range_pct": 100 * fmean(r["portfolio_range"] for r in rows),
    }
    for field, alias in (
        ("volatility_hit", "risk"),
        ("return_hit", "return"),
        ("both_hit", "joint"),
    ):
        hits = sum(bool(r[field]) for r in rows)
        out[alias + "_hits"] = hits
        out[alias + "_hit_rate_pct"] = 100 * hits / n
    return out


def run(path, output, windows):
    stocks, dates, closes, widths, returns = load_market(path)
    users = user_grid()
    spread_count = defaultdict(int)
    for u in users:
        spread_count[u["extra_volatility"]] += 1
    months = [str(d)[:7] for d in dates]
    numbers = [j for j, m in enumerate(months) if m in windows]
    eval_set = set(numbers)
    calibration = [j for j, m in enumerate(months) if CALIBRATION[0] <= m <= CALIBRATION[1]]
    if not numbers or min([*calibration, *numbers]) < 125:
        raise ValueError("Not enough prior history")
    ridge = rolling_ridge(widths, returns)
    evidence = ROOT / "data/2023-11-01_2026-10-30/company/evidence.jsonl"
    covered = set(calibration) | eval_set
    all_dates = range(min(covered), max(covered) + 1)
    events = point_in_time_earnings(evidence, [dates[i] for i in all_dates], stocks)
    candidates = (PRIMARY, *DIAGNOSTICS)
    all_names = (*candidates, "online_by_spread60", "online_by_spread252")
    historic_scores = []
    choices = {}
    counters = defaultdict(int)
    cal_n = 0
    for i in all_dates:
        adjustments = np.array([events[dates[i]].get(s, 1.0) for s in stocks])
        result = plans(widths, closes, returns, i, spread_count, ridge=ridge[i], event=adjustments)
        for length in (60, 252):
            if len(historic_scores) < 20:
                result["online_by_spread" + str(length)] = result[PRIMARY]
                continue
            performance = np.mean(historic_scores[-length:], axis=0)
            # Shrink each spread group's estimate toward the strategy's across-group score.
            blend = 0.75 * performance + 0.25 * performance.mean(axis=1, keepdims=True)
            result["online_by_spread" + str(length)] = {
                spread: result[candidates[int(np.argmax(blend[:, ix]))]][spread]
                for ix, spread in enumerate(spread_count)
            }
        if i in eval_set:
            choices[i] = result
        # Update past comparative performance only after freezing the current choices.
        today = np.empty((len(candidates), len(spread_count)))
        for policy, spreads in result.items():
            for idx_sp, (spread, picks) in enumerate(spreads.items()):
                realized = 0.8 * widths[i, list(picks)].mean()
                if not np.isfinite(realized):
                    raise ValueError("Missing realized stock range")
                gap = max(0, widths[i, -1] + spread) - realized
                hit = int(gap >= -1e-12)
                if i in calibration:
                    counters[policy] += spread_count[spread] * hit
                if policy in candidates:
                    soft = 1 / (1 + np.exp(np.clip(-gap / 0.002, -60, 60)))
                    today[candidates.index(policy), idx_sp] = 0.8 * hit + 0.2 * soft
        historic_scores.append(today)
        if i in calibration:
            cal_n += len(users)
    calibration_winner = max(all_names, key=lambda name: counters[name])
    metadata = {
        "strategy_selected_before_scores": PRIMARY,
        "primary_definition": (
            "40% in each of the two stocks with the lowest average of the prior 20-session "
            "median daily range and the prior 60-session mean range after dropping the six "
            "highest and six lowest ranges. Alphabetical ties. 20% cash."
        ),
        "information_cutoff": (
            "Forecasts and ranking inputs stop at the previous close. Accounts start each "
            "window at the native seed-329 basket ($100,000). Orders fill at native adjusted "
            "OHLC4 with zero costs. Each date uses the same 50 official target profiles."
        ),
        "research_design": (
            "Primary rule was specified before its scores were inspected. Additional candidates "
            "are diagnostic and were developed after inspecting primary scores. Selection uses "
            "2024-01 to 2025-12 risk scores only. October 2025 overlaps selection. September "
            "and October 2026 follow selection. The highest October score is retrospective."
        ),
        "diagnostic_definitions": {
            "rolling_ridge_low2": (
                "Pooled ridge predicts log stock-to-index range, with up to 126 training dates. "
                "Features use earlier stock/index ranges over 1, 5, 20 and 60 days, absolute "
                "returns, and median stock-to-index range. Coefficients refit daily."
            ),
            "earnings": (
                "Item 2.02 8-Ks must become available after the previous close and at least "
                "30 minutes before opening. The repository multipliers are 1.86 for after-close "
                "and 2.17 for premarket filings."
            ),
            "pair_regime120": (
                "120 prior dates with logistic smoothing at 0.2pp. Dates with a similar "
                "previous five-day index range receive greater weight."
            ),
            "longer_history": "252-session methods start with the prior history available.",
            "online_by_spread": (
                "Only past 60 or 252 target sessions enter daily policy choice for each risk "
                "allowance. Score is 80% actual risk hit and 20% smoothed hit, with 25% shrinkage "
                "toward the average over allowance groups. The first 20 sessions use the primary."
            ),
        },
        "calibration": {
            "start_month": CALIBRATION[0],
            "end_month": CALIBRATION[1],
            "account_days": cal_n,
            "risk_hits": dict(counters),
            "highest_risk_hit_policy": calibration_winner,
        },
        "windows": {},
    }
    entries = []
    daily = []
    aliases = company_aliases(stocks)
    for month in windows:
        ix = [i for i in numbers if months[i] == month]
        start = ix[0]
        end = ix[-1]
        if dates[end].month != dates[start].month or max(dates[i].day for i in ix) < 25:
            raise ValueError("Partial month")
        rr = returns[start - LOOKBACK : start]
        rw = widths[start - LOOKBACK : start]
        usable = _history_columns(rr, rw, closes[start - 1], stocks)
        seed = _seed_portfolios(_stock_rows(rr, rw, stocks, usable), 1, 329)[0]
        fill = _fill_prices(stocks, [dates[i] for i in ix], closes[ix], "ohlc4")
        w = {"sessions": len(ix), "seed_basket": seed, "results": {}}
        metadata["windows"][month] = w
        if month == "2026-10":
            official = json.loads(
                (ROOT / "research_runs/october_22/A_free.json").read_text(encoding="utf-8")
            )
            if [aliases[s] for s in seed] != official["starting_baskets"][0]["symbols"]:
                raise ValueError("October initial basket differs")
        for policy in all_names:
            states = {
                u["user"]: _initial_state(seed, stocks, closes[start - 1], 100_000) for u in users
            }
            records = []
            for j, i in enumerate(ix):
                previous, opening, closing, realized = [
                    dict(zip(stocks, a, strict=True))
                    for a in (closes[i - 1, :-1], fill[j], closes[i, :-1], widths[i, :-1])
                ]
                selected = choices[i][policy]
                day = []
                for u in users:
                    uid = u["user"]
                    picks = selected[u["extra_volatility"]]
                    weight = 0.8 / len(picks)
                    orders = {stocks[k]: weight for k in picks}
                    state, filled, r = execute_open(
                        states[uid],
                        orders,
                        previous,
                        opening,
                        closing,
                        realized,
                        returns[i, -1],
                        widths[i, -1],
                        u,
                    )
                    if (
                        r["cash_weight"] > 0.2 + 1e-12
                        or len(filled) > 5
                        or max(filled.values()) > 0.4 + 1e-12
                    ):
                        raise ValueError("Fill limit violated")
                    if r["volatility_hit"] != (
                        sum(w * realized[s] for s, w in filled.items())
                        <= max(0, widths[i, -1] + u["extra_volatility"]) + 1e-12
                    ):
                        raise ValueError("Risk score mismatch")
                    states[uid] = state
                    row = {
                        k: r[k]
                        for k in (
                            "starting_nav",
                            "closing_nav",
                            "portfolio_return",
                            "portfolio_range",
                            "cash_weight",
                            "volatility_hit",
                            "return_hit",
                            "both_hit",
                        )
                    }
                    row.update(
                        policy=policy,
                        session=str(dates[i]),
                        user=uid,
                        range_cap=r["volatility_cap"],
                        holdings=",".join(orders),
                        per_name_weight=weight,
                    )
                    day.append(row)
                daily.append({"policy": policy, "session": str(dates[i]), **summarize(day)})
                records.extend(day)
            w["results"][policy] = summarize(records)
            entries.extend(records)
    post = [w for m, w in metadata["windows"].items() if m > CALIBRATION[1]]
    metadata["aggregate_after_selection_period"] = {}
    for p in all_names:
        scores = [w["results"][p] for w in post]
        n = sum(r["account_days"] for r in scores)
        if n:
            metadata["aggregate_after_selection_period"][p] = {
                "account_days": n,
                **{
                    field: sum(r[field] for r in scores)
                    for field in ("risk_hits", "joint_hits", "return_hits")
                },
                "months_at_or_above_80pct_risk": sum(
                    r["risk_hits"] * 5 >= r["account_days"] * 4 for r in scores
                ),
            }
    for key, f in [
        ("price_history", path),
        ("earnings_evidence_manifest", evidence),
        ("fill_quotes", ROOT / "data/2023-11-01_2026-10-30/market/daily_bars.parquet"),
    ]:
        with f.open("rb") as stream:
            metadata[key + "_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(entries).write_parquet(output / "account_days.parquet", compression="zstd")
    pl.DataFrame(daily).write_csv(output / "daily.csv")
    atomic_json(output / "summary.json", metadata, indent=2)
    return metadata


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--portfolio-bars",
        type=Path,
        default=ROOT / "research_runs/october_22/rosina_prices_retry.parquet",
    )
    ap.add_argument("--output", type=Path, default=OUTPUT)
    ap.add_argument("--windows", nargs="+", default=WINDOWS)
    args = ap.parse_args()
    res = run(args.portfolio_bars, args.output, args.windows)
    for month, window in res["windows"].items():
        print(
            month, {name: round(r["risk_hit_rate_pct"], 2) for name, r in window["results"].items()}
        )
    print("Prior-period winner:", res["calibration"]["highest_risk_hit_policy"])
