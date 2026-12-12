"""Evaluate pre-open target weights on continuous, self-financing account paths."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from october_portfolio_study import atomic_json
from run_llm_portfolio_rebalance import _seed_portfolios
from study_risk80_scenarios import (
    ADJUSTED, EXT_RAW, MARKET, RUNS, USERS, matrix,
)


OUT = RUNS / "risk80/net50"
WINDOWS = {"validation": ("2025-01-01", "2025-12-31"),
           "jan_nov": ("2026-01-01", "2026-11-30"),
           "october": ("2026-10-01", "2026-10-30"),
           "december4": ("2026-12-01", "2026-12-04")}
BPS = (0, 5, 10)
SPREAD = np.array([u["extra_volatility"] for u in USERS])
TARGET = np.array([u["excess_return"] for u in USERS])
GROUP = np.array([u["group"] for u in USERS])
UID = np.array([u["user"] for u in USERS])


def market():
    from run_llm_portfolio_days import pool_symbols
    from study_risk80_scenarios import EXT_ADJUSTED
    symbols = sorted(pool_symbols())
    names = symbols + ["^GSPC"]
    raw = pl.read_parquet(MARKET)
    new = pl.read_parquet(EXT_RAW).filter(pl.col("session") > raw["session"].max())
    raw = pl.concat([raw, new.select(raw.columns)])
    dates = sorted(raw["session"].unique())
    close_raw, op_raw, hi, lo = [matrix(raw, col, names, dates) for col in ("close","open","high","low")]
    native = pl.read_parquet(ADJUSTED)
    adj = matrix(native, "close", names, dates)
    last = dates.index(native["session"].max())
    extended = matrix(pl.read_parquet(EXT_ADJUSTED), "close", names, dates)
    adj[last+1:] = extended[last+1:] * adj[last] / extended[last]
    widths = (hi - lo) / lo
    high = matrix(native, "high", names, dates)[:last+1]
    low = matrix(native, "low", names, dates)[:last+1]
    widths[:last+1] = (high - low) / low
    return dates, symbols, adj, {"ohlc4": (op_raw+hi+lo+close_raw)/(4*close_raw)*adj,
                                 "open": op_raw/close_raw*adj}, widths


def orders(paths, symbols):
    ix = {s:i for i,s in enumerate(symbols)}
    book = defaultdict(lambda: defaultdict(dict))
    for path in paths:
        with path.open(encoding="utf-8-sig") as handle:
            for line in handle:
                r = json.loads(line)
                name = r["strategy"]
                if not re.fullmatch("[A-Za-z0-9_.-]+", name):
                    raise ValueError(f"Bad strategy name {name}")
                weights = r["weights"]
                if not (0 < len(weights) <= 5 and abs(sum(weights.values())-0.8) < 1e-9
                        and all(0 < w <= 0.4 + 1e-12 and s in ix for s,w in weights.items())):
                    raise ValueError(f"Illegal equity weights: {r}")
                group = UID == int(r["user_id"]) if "user_id" in r else np.isclose(SPREAD, float(r["risk_spread"]),atol=1e-12,rtol=0)
                if not group.any():
                    raise ValueError(f"Unmatched profile {r}")
                action = tuple((ix[s], w) for s,w in sorted(weights.items()))
                accounts = book[name][r["date"]]
                for k in np.flatnonzero(group):
                    if k in accounts:
                        raise ValueError(f"Duplicate {name}, {r['date']}, user {UID[k]}")
                    accounts[k] = action
    return book


def seed_weights(widths, closes, i, symbols):
    hist = widths[i-60:i, :-1]
    eligible = np.isfinite(hist).all(axis=0) & np.isfinite(closes[i-61:i,:-1]).all(axis=0)
    rows = [{"symbol":s,"daily_volatility":float(hist[:,k].mean())} for k,s in enumerate(symbols) if eligible[k]]
    names = _seed_portfolios(rows, 1, 329)[0]
    initial = np.zeros((len(UID),len(symbols)))
    initial[:,[symbols.index(s) for s in names]] = 1/len(names)
    return initial


def net_after_fee(weights, old_fraction, fee):
    # In units of pretrade NAV, net NAV z satisfies z = 1 - f sum |w*z - old|.
    # f sum(w) <= .0008. Fixed-point iteration converges to numerical precision.
    z = np.ones(len(weights))
    for _ in range(6):
        traded = np.abs(weights*z[:,None]-old_fraction).sum(axis=1)
        z = 1 - fee*traded
    traded = np.abs(weights*z[:,None]-old_fraction).sum(axis=1)
    if np.max(np.abs(z + fee*traded - 1)) > 1e-13:
        raise ArithmeticError("Trades, fees and post-trade NAV do not balance.")
    return z, traded


def step(previous_stock, previous_cash, weights, rates, close_move, cash_target=0.2):
    # Holdings are fractions of yesterday's close NAV; target fractions use post-fee NAV.
    needed = (previous_stock != 0) | (weights != 0)
    if not np.isfinite(rates[needed.any(axis=0)]).all() or not np.isfinite(close_move[needed.any(axis=0)]).all():
        raise ValueError("Missing held-stock price")
    fill_stock = previous_stock * np.nan_to_num(rates,nan=0,posinf=0,neginf=0)
    before = previous_cash + fill_stock.sum(axis=1)
    old_fraction = fill_stock / before[:,None]
    marked = weights * np.nan_to_num(close_move,nan=0,posinf=0,neginf=0)
    at_close = cash_target + marked.sum(axis=1)
    ratios, traded, turns = [], [], []
    for bp in BPS:
        z, equity_traded = net_after_fee(weights,old_fraction,bp/1e4)
        ratios.append(before*z*at_close)
        traded.append(equity_traded)
        turns.append((equity_traded + np.abs(cash_target*z-previous_cash/before))/2)
    return marked/at_close[:,None], cash_target/at_close, np.array(ratios), np.array(traded), np.array(turns)


def replay(book, mk, mask, fill_name):
    dates, symbols, close, fills, widths = mk
    fill = fills[fill_name]
    old = seed_weights(widths,close,mask[0],symbols)
    cash = np.zeros(len(UID))
    frames = []
    for i in mask:
        d = str(dates[i])
        trades = book[d]
        if len(trades) != len(UID):
            raise ValueError(f"{d}: {len(trades)} / 50 orders")
        w = np.zeros_like(old)
        for k, values in trades.items():
            for j,v in values:
                w[k,j] = v
        if not np.isfinite(widths[i,:-1][w.any(axis=0)]).all():
            raise ValueError(f"Missing graded range {d}")
        previous = old
        old, cash, ratios, traded, turns = step(previous,cash,w,fill[i,:-1]/close[i-1,:-1],close[i,:-1]/fill[i,:-1])
        width = w @ np.nan_to_num(widths[i,:-1])
        idx_ret = close[i,-1]/close[i-1,-1]-1
        risk = width <= np.maximum(0, widths[i,-1]+SPREAD)+1e-12
        row = {"date":[d]*len(UID), "user":UID, "group":GROUP, "risk":risk, "range":width,
               "benchmark_return":[idx_ret]*len(UID), "excess_target":TARGET}
        for j,bp in enumerate(BPS):
            row[f"ret{bp}"] = ratios[j]-1
            row[f"traded{bp}"] = traded[j]
            row[f"turn{bp}"] = turns[j]
            row[f"hit{bp}"] = ratios[j]-1-idx_ret >= TARGET
            row[f"joint{bp}"] = row[f"hit{bp}"] & risk
        frames.append(pl.DataFrame(row))
    return pl.concat(frames)


def interval(x):
    x = np.asarray(x,dtype=float)
    if len(x) < 5:
        return None
    b = 5
    rng = np.random.default_rng(329)
    starts = rng.integers(0,len(x)-b+1,size=(5000,(len(x)+b-1)//b))
    indices = (starts[:,:,None]+np.arange(b)).reshape(5000,-1)[:,:len(x)]
    lo, one, hi = np.quantile(x[indices].mean(axis=1),[.025,.05,.975])
    return {"two_sided":[float(lo),float(hi)],"lower_one_sided_95":float(one)}


def stats(df):
    risk = df.group_by("date").agg(pl.col("risk").mean()).sort("date")["risk"].to_numpy()
    return {"days":len(risk),"n":df.height,"risk_hits":int(df["risk"].sum()),"risk_rate":float(risk.mean()),
            "risk_interval":interval(risk),"costs":{str(bp):{
                "mean_terminal_return":df.group_by("user").agg(((pl.col(f"ret{bp}")+1).product()-1).alias("total"))["total"].mean(),
                "mean_daily_return":df[f"ret{bp}"].mean(),"return_rate":df[f"hit{bp}"].mean(),
                "joint_rate":df[f"joint{bp}"].mean(),"joint_hits":int(df[f"joint{bp}"].sum()),
                "one_way_turnover":df[f"turn{bp}"].mean()
            } for bp in BPS}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--orders",type=Path,nargs="+",required=True)
    ap.add_argument("--windows",nargs="+",choices=WINDOWS,default=list(WINDOWS))
    args=ap.parse_args()
    mk = market()
    books = orders(args.orders,mk[1])
    for window in args.windows:
        left,right = WINDOWS[window]
        mask = [i for i,d in enumerate(mk[0]) if left<=str(d)<=right]
        for strategy,book in books.items():
            have = [str(mk[0][i]) in book for i in mask]
            if not all(have):
                print(f"{strategy}/{window}: outside full coverage ({sum(have)}/{len(mask)})")
                continue
            folder = OUT/"scores"/window/strategy
            folder.mkdir(parents=True,exist_ok=True)
            measures = {}
            for fill in ("ohlc4","open"):
                df = replay(book,mk,mask,fill)
                df.write_parquet(folder/(fill+".parquet"))
                measures[fill] = {group:stats(df if group=="all" else df.filter(pl.col("group")==group))
                                  for group in ("all","cautious","aggressive")}
            atomic_json(folder/"summary.json",measures,indent=2)
            print(window,strategy,measures["ohlc4"]["all"]["risk_rate"],flush=True)


if __name__ == "__main__":
    main()
