"""Independent scalar books: reselect names and solve fees in dollars by bisection."""

import json

import numpy as np
import polars as pl
from engine import EXCESS, HERE, PROTOCOLS, SPREAD, USER_RISK, Inputs


def select(method, q, beta, ok, budget, fixed, k):
    eligible = [i for i, v in enumerate(q) if ok[i] and v > 0 and np.isfinite(v)]
    if method == "FDA_low":
        names = sorted(eligible, key=lambda i: (q[i], i))[:k]
        fraction = 0.8 if fixed else min(1.0, 0.4 * k, budget / np.mean(q[names]))
        return {i: fraction / k for i in names}
    names = sorted(
        [i for i in eligible if np.isfinite(beta[i])], key=lambda i: (-beta[i] / q[i], i)
    )[:k]
    if fixed:
        cheap = sorted(names, key=lambda i: (q[i], names.index(i)))[:2]
        first, last = names[:2], cheap
        cost_first = 0.4 * sum(q[i] for i in first)
        cost_last = 0.4 * sum(q[i] for i in last)
        if cost_first <= budget or abs(cost_first - cost_last) < 1e-14:
            mix = 1.0
        elif cost_last >= budget:
            mix = 0.0
        else:
            mix = (budget - cost_last) / (cost_first - cost_last)
        return {i: 0.4 * (mix * (i in first) + (1 - mix) * (i in last)) for i in names}
    start = min(0.01, budget / sum(q[i] for i in names[:2]))
    book = {i: (start if i in names[:2] else 0.0) for i in names}
    for i in names:
        current_range = sum(book[j] * q[j] for j in names)
        extra = max(
            0.0, min(0.4 - book[i], 1 - sum(book.values()), (budget - current_range) / q[i])
        )
        book[i] += extra
    return book


def main():
    x = Inputs()
    chosen = pl.read_csv(HERE / "frozen_parameters.csv").filter(pl.col("month") == "2026-10")
    scored = pl.read_parquet(HERE / "account_days.parquet").filter(
        (pl.col("month") == "2026-10")
        & pl.col("method").is_in(["FDA_low", "FDA_beta"])
        & pl.col("signal").is_in(["H20", "B0", "B", "oracle"])
    )
    ref = {
        (r["date"], r["method"], r["signal"], r["protocol"], r["user"]): r
        for r in scored.to_dicts()
    }
    rows = 0
    largest = 0.0
    at = np.flatnonzero(x.months == "2026-10")
    for c in chosen.to_dicts():
        method, proto = c["method"], c["protocol"]
        fixed = proto == PROTOCOLS[1]
        fee = 0.0005 if fixed else 0
        for sig, pred in (("H20", x.h20), ("B0", x.b0), ("B", x.b), ("oracle", x.real)):
            for u in range(50):
                account = x.seed[at[0]].copy() * 100000
                cash = 0.0
                spread = SPREAD[USER_RISK[u]]
                for t in at:
                    nav = cash + sum(account)
                    book = select(
                        method,
                        pred[t],
                        x.beta[t],
                        x.ok[t],
                        c["kappa"] * max(0, x.index_hat[t] + spread),
                        fixed,
                        c["k"],
                    )
                    w = np.zeros(len(x.names))
                    for i, value in book.items():
                        w[i] = value
                    value = account * np.nan_to_num(x.gap[t])
                    pre = cash + sum(value)
                    left, right = 0.0, pre
                    for _ in range(42):
                        middle = 0.5 * (left + right)
                        if middle + fee * sum(np.abs(w * middle - value)) > pre:
                            right = middle
                        else:
                            left = middle
                    after = 0.5 * (left + right) if fee else pre
                    post_cash = after * (1 - sum(w))
                    turnover = (sum(np.abs(w * after - value)) + abs(post_cash - cash)) / (2 * pre)
                    cash = post_cash
                    account = w * after * np.nan_to_num(x.intraday[t])
                    ret = (cash + sum(account)) / nav - 1
                    width = sum(w * np.nan_to_num(x.real[t]))
                    risk = width <= max(0, x.index_w[t] + spread) + 1e-12
                    hit = ret - x.index_r[t] >= EXCESS[u]
                    r = ref[x.dates[t], method, sig, proto, u + 1]
                    errors = [
                        abs(ret - r["portfolio_return"]),
                        abs(width - r["portfolio_range"]),
                        abs(turnover - r["turnover"]),
                        abs(sum(w * w) - r["hhi"]),
                        abs(1 - sum(w) - r["cash"]),
                    ]
                    largest = max(largest, *errors)
                    assert (
                        risk == r["risk"]
                        and hit == r["return_hit"]
                        and (risk and hit) == r["joint"]
                        and max(errors) < 1e-11
                    )
                    rows += 1
    data = {
        "scope": "October 2026 × all 50 original profiles × both protocols × 2 FDA methods × 4 signals",
        "account_decisions_verified": rows,
        "maximum_absolute_error_in_returns_ranges_turnover_concentration_cash": largest,
    }
    (HERE / "scalar_verification.json").write_text(json.dumps(data, indent=2) + "\n")
    print(data)


if __name__ == "__main__":
    main()
