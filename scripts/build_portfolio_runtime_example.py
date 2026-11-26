"""Build a genuine historical snapshot for the one-shot event runtime example."""

# ruff: noqa: E402
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")
import json

import numpy as np

from financial_strategy.portfolio.cycle_data import CYCLE
from financial_strategy.portfolio.cycle_model import RiskSetting, market_inputs, return_target
from financial_strategy.portfolio.study import BASKETS, LAB, cutoff, dump

meta = json.loads((LAB / "metadata.json").read_text(encoding="utf-8"))
prices = np.load(LAB / "prices.npz")["closes"]
index = np.load(CYCLE / "nasdaq_aligned.npy")
symbols = BASKETS["diversified"]
indices = [meta["symbols"].index(s) for s in symbols]
t = meta["dates"].index("2026-10-26")
mu, cov, reference, _ = market_inputs(prices[:, indices], index, t)
weights = np.full(len(symbols), 1 / len(symbols))
risk = RiskSetting(value=1.0).resolve(cov)
target = return_target(reference, risk["cap"])
snapshot = {
    "available_at": cutoff(meta["dates"][t]),
    "symbols": symbols,
    "current_weights": weights.tolist(),
    "mu": mu.tolist(),
    "annual_covariance": cov.tolist(),
    "risk": {"mode": "relative", "value": 1.0, "quantile": 0.25},
    "nasdaq_reference": reference,
    "metrics": {
        "forecast_vol": float(np.sqrt(weights @ cov @ weights)),
        "risk_cap": risk["cap"],
        "weight_drift": 0.0,
        "target_shortfall": max(0, target["horizon"] - float(weights @ mu)),
        "nasdaq_vol": reference["annual_vol"],
    },
    "future_sessions": [cutoff(d) for d in meta["dates"][t + 1 : t + 16]],
    "filings": [],
    "notice": "Historical example with genuine past prices; no future return labels or orders.",
}
dump(root / "configs/portfolio-runtime-example.json", snapshot)
dump(root / "configs/portfolio-runtime-sessions.json", meta["dates"])
print("Historical runtime example written.")
