"""Mechanical feasibility stress checks; no return outcomes or paid model calls."""

# ruff: noqa: E402
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")

import json
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime

import numpy as np

from financial_strategy.portfolio.core import Limits, optimize
from financial_strategy.portfolio.cycle_data import CYCLE
from financial_strategy.portfolio.cycle_model import RiskSetting, market_inputs
from financial_strategy.portfolio.study import BASKETS, LAB, dump

meta = json.loads((LAB / "metadata.json").read_text(encoding="utf-8"))
prices = np.load(LAB / "prices.npz")["closes"]
index = np.load(CYCLE / "nasdaq_aligned.npy")
plan = json.loads((CYCLE / "plan.json").read_text(encoding="utf-8"))
dates = np.unique(np.linspace(plan["start"], plan["end"], 60).astype(int))
records = []
for basket, symbols in BASKETS.items():
    ix = [meta["symbols"].index(s) for s in symbols]
    for t in dates:
        mu, cov, *_ = market_inputs(prices[:, ix], index, int(t))
        concentrated = np.full(8, 0.05)
        concentrated[np.argsort(np.diag(cov))[-2:]] = 0.35
        tilt = np.array(
            next(
                u["initial_weights"]
                for u in plan["users"]
                if u["basket"] == basket and u["seed"] == 1
            )
        )
        states = {"equal": np.full(8, 0.125), "tilted": tilt, "high_vol_concentrated": concentrated}
        for state, current in states.items():
            for turnover in (0.05, 0.35):
                frontier = []
                for multiple in (1.0, 1.25, 1.5):
                    risk = RiskSetting(value=multiple).resolve(cov)
                    solution = optimize(
                        mu,
                        cov,
                        current,
                        replace(Limits(), annual_vol=risk["cap"], max_turnover=turnover),
                    )
                    record = {
                        "basket": basket,
                        "date": meta["dates"][int(t)],
                        "state": state,
                        "risk_multiple": multiple,
                        "turnover_cap": turnover,
                        "floor": risk["floor"],
                        "cap": risk["cap"],
                        "status": solution.status,
                        "minimum_feasible_vol": solution.min_feasible_vol,
                        "net_expected_return": solution.net_expected_return,
                    }
                    records.append(record)
                    if solution.status == "optimal":
                        frontier.append(solution.net_expected_return)
                if any(b < a - 2e-6 for a, b in zip(frontier, frontier[1:], strict=False)):
                    raise RuntimeError(
                        "expected return frontier decreased beyond numerical tolerance"
                    )
counts = []
for turn in (0.05, 0.35):
    for multiple in (1.0, 1.25, 1.5):
        subset = [
            r for r in records if r["turnover_cap"] == turn and r["risk_multiple"] == multiple
        ]
        counts.append(
            {
                "turnover_cap": turn,
                "risk_multiple": multiple,
                "cases": len(subset),
                "statuses": dict(Counter(r["status"] for r in subset)),
            }
        )
result = {
    "time": datetime.now(UTC).isoformat(),
    "kind": "mechanical stress, not investment returns",
    "states": len(records) // 6,
    "solves": len(records),
    "historical_dates_per_basket": len(dates),
    "outcomes_used": False,
    "paid_calls": 0,
    "frontier_check_passed": True,
    "summary": counts,
    "records": records,
}
dump(CYCLE / "feasibility_stress.json", result)
print(json.dumps({k: v for k, v in result.items() if k != "records"}), flush=True)
