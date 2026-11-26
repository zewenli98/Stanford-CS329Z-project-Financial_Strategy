"""Paired live-agent decision episodes; distinct from deterministic backtests."""

from __future__ import annotations

import argparse
import json
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace

import numpy as np

from .core import EffectModel, Limits, optimize, settle_period
from .live import PaidClient
from .study import BASKETS, CAPS, LAB, Dataset, baseline, dump, run_research


def registered_jobs(ds):
    path = LAB / "live_plan_v2.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    dev = [d for d in ds.plan["decisions"] if d["split"] == "development"]
    hold = [d for d in ds.plan["decisions"] if d["split"] == "holdout"]
    # Dates selected by position, never by performance or presence of favorable events.
    selected = dev[:1] + [hold[i] for i in sorted({0, len(hold) // 2, len(hold) - 1})]
    plan = {
        "model": json.loads((LAB / "provider_preflight.json").read_text(encoding="utf-8"))["model"][
            "id"
        ],
        "selection": "first development; first/middle/last holdout decision",
        "jobs": [
            {"basket": b, "decision": d, "arm": a}
            for d in selected
            for b in BASKETS
            for a in ("live_fixed", "live_adaptive")
        ],
        "assignments_per_episode": 2,
        "max_model_turns_per_assignment": 7,
        "note": "equal starting weights per episode; not a continuous live portfolio backtest",
    }
    dump(path, plan)
    return plan


def episode(job, ds, model):
    basket = job["basket"]
    decision = job["decision"]
    arm = job["arm"]
    t = decision["index"]
    directory = LAB / "live_v2"
    directory.mkdir(exist_ok=True)
    path = directory / (basket + "_" + decision["date"] + "_" + arm + ".json")
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    symbols = BASKETS[basket]
    idx = [ds.si[s] for s in symbols]
    current = np.full(len(idx), 1 / len(idx))
    mu, cov = baseline(ds.closes[:, idx], t)
    lim = replace(Limits(), annual_vol=CAPS[basket])
    base = optimize(mu, cov, current, lim)
    client = PaidClient()
    try:
        sol, events, summary = run_research(
            ds, symbols, t, current, mu, cov, lim, model, arm, live=client
        )
        future = ds.opens[t + 1 : t + 21][:, idx] / ds.opens[t : t + 20][:, idx] - 1

        def realized(s):
            if s.weights is None:
                return None
            _, r = settle_period(s.weights, future, s.fee_fraction)
            return float(np.prod(1 + r) - 1)

        result = {
            "job": job,
            "status": "completed",
            "cutoff_date": decision["date"],
            "symbols": symbols,
            "limits": asdict(lim),
            "baseline_mu": mu.tolist(),
            "covariance": cov.tolist(),
            "current": current.tolist(),
            "baseline_solution": base.to_dict(),
            "solution": sol.to_dict(),
            "research": summary,
            "events": events,
            "baseline_realized_return": realized(base),
            "realized_return": realized(sol),
        }
        if result["realized_return"] is not None and result["baseline_realized_return"] is not None:
            result["realized_delta_vs_quant"] = (
                result["realized_return"] - result["baseline_realized_return"]
            )
    except Exception as exc:
        result = {
            "job": job,
            "status": "failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
    finally:
        client.client.close()
    dump(path, result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["development", "holdout"], required=True)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    ds = Dataset()
    model = EffectModel(**json.loads((LAB / "event_model.json").read_text(encoding="utf-8")))
    plan = registered_jobs(ds)
    jobs = [j for j in plan["jobs"] if j["decision"]["split"] == a.stage]
    out = []
    with ThreadPoolExecutor(max_workers=min(a.workers, 3)) as pool:
        futures = {pool.submit(episode, j, ds, model): j for j in jobs}
        for f in as_completed(futures):
            r = f.result()
            out.append(r)
            print(
                json.dumps(
                    {
                        "job": r["job"],
                        "status": r["status"],
                        "research": r.get("research"),
                        "error": r.get("error"),
                    }
                ),
                flush=True,
            )
    dump(LAB / ("live_v2_" + a.stage + "_summary.json"), out)
    print(
        json.dumps(
            {
                "stage_complete": a.stage,
                "episodes": len(out),
                "ledger": PaidClient().ledger.read()["spent_usd"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
