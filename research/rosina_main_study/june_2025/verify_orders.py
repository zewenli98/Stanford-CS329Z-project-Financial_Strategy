"""Offline replay of the saved filled model orders against the bundled price panel."""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
LOW = HERE.parent / "low_range"
sys.path.insert(0, str(LOW))


def verify():
    from run import EXCESS, SPREAD, month_seed, trade

    market = pl.read_parquet(LOW / "market.parquet")
    dates = sorted(market["session"].unique())
    names = sorted(set(market["symbol"]) - {"^GSPC"})
    tickers = names + ["^GSPC"]
    prices = {}
    for col in ("ohlc4", "close", "width"):
        prices[col] = (
            market.pivot(index="session", on="symbol", values=col)
            .sort("session")
            .select(tickers)
            .to_numpy()
        )
    close, fill, width = (prices[c] for c in ("close", "ohlc4", "width"))
    evaluation = json.loads((HERE / "plan.json").read_bytes())["sessions"]
    start = [str(d) for d in dates].index(evaluation[0])
    seed = month_seed(width[start - 60 : start, :-1], close[start - 61 : start, :-1])
    weights = np.zeros(len(names))
    weights[seed] = 0.2
    states = [(weights, 0.0) for _ in range(50)]
    book = pl.read_parquet(HERE / "filled_weights.parquet")
    scores = pl.read_parquet(HERE / "rosina_B.parquet").sort("date", "user")
    rebuilt = []
    for offset, day in enumerate(evaluation):
        i = start + offset
        assert str(dates[i]) == day
        orders = (
            book.filter(pl.col("date") == day).group_by("user").agg("symbol", "weight").sort("user")
        )
        assert orders["user"].to_list() == list(range(1, 51))
        for j, row in enumerate(orders.iter_rows(named=True)):
            target = np.zeros_like(weights)
            idx = [names.index(n) for n in row["symbol"]]
            target[idx] = row["weight"]
            assert (
                2 <= len(idx) <= 5 and max(target) <= 0.4 + 1e-12 and np.isclose(target.sum(), 0.8)
            )
            state, returns, turnover = trade(
                *states[j], target, fill[i, :-1] / close[i - 1, :-1], close[i, :-1] / fill[i, :-1]
            )
            states[j] = state
            realized = np.dot(target[idx], width[i, idx])
            risk = realized <= max(0.0, width[i, -1] + SPREAD[j]) + 1e-12
            hit = returns[1] - (close[i, -1] / close[i - 1, -1] - 1) >= EXCESS[j]
            rebuilt.append((day, j + 1, risk, hit, risk and hit, returns[1], turnover[1], realized))
    fields = ["date", "user", "risk", "hit5", "joint5", "ret5", "turn5", "range"]
    check = pl.DataFrame(rebuilt, schema=fields, orient="row")
    assert scores.select(fields[:5]).equals(check.select(fields[:5]))
    residuals = (
        (scores.select(fields[5:]) - check.select(fields[5:]))
        .select(pl.all().abs().max())
        .to_dicts()[0]
    )
    if max(residuals.values()) > 1e-12:
        raise ValueError(residuals)
    print(
        {"account_days": check.height, "decision_mismatches": 0, "max_absolute_errors": residuals}
    )


if __name__ == "__main__":
    verify()
