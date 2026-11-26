"""Run one historical fixed-universe portfolio decision from the frozen lab data."""

import argparse
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from financial_strategy.portfolio.core import EffectModel, Limits
from financial_strategy.portfolio.live import PaidClient
from financial_strategy.portfolio.study import (
    BASKETS,
    CAPS,
    LAB,
    Dataset,
    baseline,
    dump,
    run_research,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--date", required=True, help="Historical session in the frozen snapshot")
    p.add_argument("--basket", choices=list(BASKETS), default="diversified")
    p.add_argument(
        "--portfolio", type=Path, help="JSON: symbols, weights, annual_vol; overrides basket"
    )
    p.add_argument("--research", choices=["deterministic", "model"], default="deterministic")
    p.add_argument("--assignments", type=int, default=2)
    a = p.parse_args()
    if not 0 <= a.assignments <= 8:
        p.error("assignments must be between 0 and 8")
    ds = Dataset()
    if a.portfolio:
        portfolio = json.loads(a.portfolio.read_text(encoding="utf-8"))
        symbols = portfolio["symbols"]
        current = np.asarray(portfolio["weights"], dtype=float)
        cap = float(portfolio["annual_vol"])
        if len(symbols) != len(set(symbols)):
            p.error("duplicate user holdings")
    else:
        symbols = BASKETS[a.basket]
        current = np.full(len(symbols), 1 / len(symbols))
        cap = CAPS[a.basket]
    if not set(symbols) <= set(ds.symbols):
        p.error("unknown holding; adding/replacing stocks is prohibited")
    if a.date not in ds.dates:
        p.error("date outside frozen trading sessions")
    t = ds.dates.index(a.date)
    idx = [ds.si[s] for s in symbols]
    mu, cov = baseline(ds.closes[:, idx], t)
    model = EffectModel(**json.loads((LAB / "event_model.json").read_text(encoding="utf-8")))
    client = PaidClient() if a.research == "model" else None
    lim = replace(Limits(), annual_vol=cap)
    sol, events, summary = run_research(
        ds,
        symbols,
        t,
        current,
        mu,
        cov,
        lim,
        model,
        "live_adaptive" if client else "adaptive",
        assignments=a.assignments,
        live=client,
    )
    result = {
        "date": a.date,
        "symbols": symbols,
        "current_weights": current.tolist(),
        "solution": sol.to_dict(),
        "research": summary,
        "events": events,
        "notice": "Historical research simulation; no brokerage orders are placed.",
    }
    name = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
    out = LAB / "manual" / ("decision_" + name + ".json")
    dump(out, result)
    print(
        json.dumps(
            {
                "result": str(out),
                "status": sol.status,
                "symbols": symbols,
                "weights": sol.weights,
                "research": summary,
            },
            indent=2,
        )
    )
    if client:
        client.client.close()


if __name__ == "__main__":
    main()
