"""Select a risk rule on 2025 only, then replay it on the frozen 2026 market."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import expit

from financial_strategy.portfolio.paired import execute_open
from october_portfolio_study import atomic_json
from research_range_forecast import block_interval
from run_llm_portfolio_days import ROOT, pool_symbols, user_grid
from run_llm_portfolio_rebalance import _initial_state, _seed_portfolios

RUNS = ROOT / "research_runs"
OUT = RUNS / "risk80/scenarios"
MARKET = RUNS / "november_2026_market_panel.parquet"
ADJUSTED = RUNS / "october_22/rosina_prices_retry.parquet"
FORECAST = RUNS / "forecast_november/forecast_predictions.parquet"
EXT_ADJUSTED = RUNS / "risk80/december/yahoo_2026-10-30_2026-12-04_adjusted.parquet"
EXT_RAW = EXT_ADJUSTED.with_name(EXT_ADJUSTED.name.replace("_adjusted", "_raw"))
MODEL_NAMES = ("har_pair", "blend_pair", "filtered_pairs", "filtered_baskets")
USERS = user_grid()
SPREADS = sorted({u["extra_volatility"] for u in USERS})


def matrix(frame, field, symbols, dates):
    wide = frame.pivot(index="session", on="symbol", values=field)
    return pl.DataFrame({"session": dates}).join(wide, on="session", how="left").select(symbols).to_numpy()


def load_inputs(include_december=False):
    symbols = sorted(pool_symbols())
    all_names = [*symbols, "^GSPC"]
    frame = pl.read_parquet(MARKET)
    if include_december:
        new = pl.read_parquet(EXT_RAW).filter(pl.col("session") > frame["session"].max()).select(frame.columns)
        frame = pl.concat([frame, new])
    dates = sorted(frame["session"].unique())
    close = matrix(frame, "close", all_names, dates)
    high, low, opening = (matrix(frame, f, all_names, dates) for f in ("high", "low", "open"))
    fill_ratio = (opening + high + low + close) / (4 * close)
    ranges = (high - low) / low
    adjusted = pl.read_parquet(ADJUSTED)
    boundary = dates.index(adjusted["session"].max())
    canonical = matrix(adjusted, "close", all_names, dates)
    extension = pl.read_parquet(EXT_ADJUSTED)
    new_close = matrix(extension, "close", all_names, dates)
    close[boundary + 1:] = (new_close[boundary + 1:] * canonical[boundary] / new_close[boundary])
    close[:boundary + 1] = canonical[:boundary + 1]
    adj_high, adj_low = (matrix(adjusted, f, all_names, dates) for f in ("high", "low"))
    ranges[:boundary + 1] = ((adj_high - adj_low) / adj_low)[:boundary + 1]
    # For October and earlier, use the exact original raw OHLC4 ratio.
    # In the November research panel the frozen raw bars supply that ratio too.
    fills = fill_ratio * close
    predicted = matrix(pl.read_parquet(FORECAST, columns=["session", "symbol", "robust_harx_evt_shrink"]),
                       "robust_harx_evt_shrink", symbols, dates)
    if include_december:
        from research_range_forecast import SNAPSHOT, fit_monthly_har, har_features, load_archive, trailing_mean, calibrate_earnings
        archive = load_archive(SNAPSHOT, EXT_RAW)
        if archive.sessions != dates or archive.symbols != symbols:
            raise ValueError("December forecast calendar mismatch")
        _, x = har_features(archive, trailing_mean(archive.realized_range, 20))
        _, location = fit_monthly_har(archive, x, robust=True)
        _, extended = calibrate_earnings(archive, location)
        december = np.array([d.year == 2026 and d.month == 12 for d in dates])
        predicted[december] = extended[december]
    # The original strategy admits a stock only after 60 finite completed
    # close-to-close returns as well as 60 session ranges. The target close is excluded.
    finite_close = np.isfinite(close[:,:-1]) & (close[:,:-1] > 0)
    enough_history = np.zeros_like(predicted,dtype=bool)
    enough_history[61:] = sliding_window_view(finite_close,61,axis=0)[:-1].all(axis=-1)
    predicted[~enough_history] = np.nan
    return dates, symbols, close, fills, ranges, predicted


def scenario_targets(history, history_predictions, today):
    """No target-day outcomes are passed here. Arrays are trading sessions by name."""
    if len(history) != 60 or len(today) + 1 != history.shape[1]:
        raise ValueError("Expected a 60-session history of stocks and benchmark")
    stocks, index = history[:, :-1], history[:, -1]
    eligible = (np.isfinite(stocks).all(axis=0) & np.isfinite(history_predictions).all(axis=0)
                & (history_predictions > 0).all(axis=0) & np.isfinite(today) & (today > 0))
    if not np.isfinite(index).all() or eligible.sum() < 12:
        raise ValueError("Too few valid premarket forecasts")
    trailing = np.median(stocks[-20:], axis=0)
    blend = np.sqrt(trailing * today)
    order = np.argsort(np.where(eligible, blend, np.inf), kind="stable")[:12]
    har = np.argsort(np.where(eligible, today, np.inf), kind="stable")[:2]
    out = {name: {} for name in MODEL_NAMES}
    for spread in SPREADS:
        out["har_pair"][spread] = har
        out["blend_pair"][spread] = order[:2]
    # Keep each historical day's stock and benchmark shocks together.
    # Scale each stock's realized range by its then-current forecast.
    shocks = stocks[:, order] / history_predictions[:, order]
    simulations = shocks * today[order]
    # The two context windows reduce reliance on either an old or a very new regime.
    index_scale = np.median(index[-20:]) / max(np.median(index), 1e-6)
    forecast_index = index * np.clip(index_scale, 0.5, 2)
    for name, size in (("filtered_pairs", 2), ("filtered_baskets", 5)):
        menu = np.array(list(combinations(range(len(order)), size)), dtype=int)
        simulated_range = simulations[:, menu].mean(axis=2) * .8
        relative = simulated_range - forecast_index[:, None]
        for spread in SPREADS:
            # 20 basis points smooth a binary hit near the boundary. A small
            # width penalty breaks near-ties in favour of a smaller expected range.
            hit = expit((spread - relative) / .002).mean(axis=0)
            score = hit - 1.5 * simulated_range.mean(axis=0)
            out[name][spread] = order[menu[int(score.argmax())]]
    return out


def select_rule(dates, ranges, orders, mask):
    tally = Counter()
    for i in mask:
        cap = ranges[i, -1]
        for name, rules in orders[i].items():
            for u in USERS:
                spread = u["extra_volatility"]
                width = .8 * np.mean(ranges[i, rules[spread]])
                tally[name] += int(width <= max(0, cap + spread) + 1e-12)
    return dict(tally)


def replay(dates, symbols, prices, fills, ranges, orders, selected, mask):
    records, monthly, seed_names = [], {}, {}
    for i in mask:
        day = dates[i]
        month = day.strftime("%Y-%m")
        if month not in monthly:
            history = ranges[i-60:i, :-1]
            rows = [{"symbol": s, "daily_volatility": float(history[:, k].mean())}
                    for k, s in enumerate(symbols) if np.isfinite(history[:, k]).all()]
            seed = _seed_portfolios(rows, 1, 329)[0]
            seed_names[month] = seed
            states = {u["user"]: _initial_state(seed, symbols, prices[i-1], 100000) for u in USERS}
            monthly[month] = []
        prev, fill, last, realized = [dict(zip(symbols, vals[:-1], strict=True))
                                      for vals in (prices[i-1], fills[i], prices[i], ranges[i])]
        idx_ret = prices[i,-1] / prices[i-1,-1] - 1
        for u in USERS:
            ids = orders[i][selected][u["extra_volatility"]]
            order = {symbols[k]: .8 / len(ids) for k in ids}
            if len(order) > 5 or not np.isclose(sum(order.values()), .8) or max(order.values()) > .4:
                raise ValueError("Infeasible order")
            uid = u["user"]
            states[uid], filled, r = execute_open(states[uid], order, prev, fill, last, realized,
                                                  idx_ret, ranges[i,-1], u)
            assert abs(r["cash_weight"] - .20) < 1e-12 and len(filled) == len(order)
            row = {k: r[k] for k in ("portfolio_return", "portfolio_range", "volatility_hit",
                                     "return_hit", "both_hit", "cash_weight", "closing_nav")}
            records.append({**row, "session": day, "last_regular_session": dates[i-1], "user": uid,
                            "group": u["group"], "symbols": ",".join(order), "stock_weight": .8/len(ids)})
            monthly[month].append(records[-1])
    return records, seed_names


def stats(rows):
    daily = defaultdict(list)
    for row in rows:
        daily[row["session"]].append(int(row["volatility_hit"]))
    risk = np.array([np.mean(v) for v in daily.values()])
    return {"days": len(daily), "account_days": len(rows),
            **{f:sum(r[f] for r in rows) for f in ("volatility_hit","return_hit","both_hit")},
            "risk_rate": float(risk.mean()), "five_day_block_risk_interval": block_interval(risk)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    dates, symbols, prices, fills, ranges, predictions = load_inputs()
    train = [i for i,d in enumerate(dates) if d.year == 2025]
    test = [i for i,d in enumerate(dates) if d.year == 2026]
    orders = {i: scenario_targets(ranges[i-60:i], predictions[i-60:i], predictions[i])
              for i in train+test}
    training = select_rule(dates, ranges, orders, train)
    selection = max(MODEL_NAMES, key=training.get)
    records, seeds = replay(dates, symbols, prices, fills, ranges, orders, selection, test)
    by_month = defaultdict(list)
    for row in records:
        by_month[row["session"].strftime("%Y-%m")].append(row)
    summary = {"selection_rule": "largest 2025 risk-hit count; ties use declared order",
               "2025_development_hits": training, "development_account_days": len(train)*50,
               "selected": selection, "2026": stats(records),
               "groups": {g:stats([r for r in records if r["group"]==g]) for g in ("cautious","aggressive")},
               "monthly": {k:stats(v) for k,v in by_month.items()}, "seed_by_month": seeds,
               "evaluation": "Monthly seed 329, 50 profiles, OHLC4, zero fees, precommitted 80% equity",
               "source_sha256": {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (MARKET,ADJUSTED,FORECAST,EXT_ADJUSTED)}}
    if seeds["2026-10"] != ["MCD","MO","UNH","DHR","INTU"]:
        raise ValueError("October seed differs from original study")
    args.output.mkdir(parents=True, exist_ok=True)
    pl.from_dicts(records).write_parquet(args.output/"account_days.parquet")
    atomic_json(args.output/"selection.json", summary, indent=2)
    print(json.dumps({k:summary[k] for k in ("2025_development_hits","selected","2026")}))
    print({k:v["risk_rate"] for k,v in summary["monthly"].items()})


if __name__ == "__main__":
    main()
