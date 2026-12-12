"""Counterfactual signal quality at the exact E3 per-day starting book and grading."""

import json

import numpy as np
import polars as pl
from engine import HERE, PROTOCOLS, STUDY, Inputs, digest, pivot, score_weights
from run import METHODS, account_frame, make_weights


def main():
    x = Inputs()
    e3 = HERE.parent / "e3/signals.parquet"
    a = pl.read_parquet(e3).rename({"ticker": "symbol"})
    dates = sorted(a["date"].unique())
    at = np.flatnonzero(np.isin(x.dates, dates))
    assert len(at) == 31 and len(a) == 3100
    # Audit this reset against actual opening books preserved by the crossover.
    orders = STUDY / "crossover/decisions.json"
    seeds = {}
    for record in json.loads(orders.read_bytes()):
        d = record["date"]
        basket = sorted(record["seed_basket"])
        assert basket == seeds.setdefault(d, basket)
    seed = np.zeros((len(at), len(x.names)))
    for i, d in enumerate(dates):
        assert len(seeds[d]) == len(set(seeds[d])) == 5
        seed[i, [x.names.index(s) for s in seeds[d]]] = 0.16
    source = STUDY / "attribution/stock_days.csv.gz"
    grading = pl.read_csv(source).filter(pl.col("session").is_in(dates)).rename({"session": "date"})
    source_diff = {}
    for attr, col in (("gap", "fill_vs_prev"), ("intraday", "close_vs_fill"), ("real", "width")):
        original = getattr(x, attr)
        g = pivot(grading, col, x.names, "date")
        source_diff[col] = float(np.max(np.abs(original[at] - g)))
        original[at] = g
    indices = grading.group_by("date").agg(pl.first("index_range", "index_return")).sort("date")
    x.index_r[at] = indices["index_return"].to_numpy()
    x.index_w[at] = indices["index_range"].to_numpy()
    np.testing.assert_allclose(x.real[at], pivot(a, "realized", x.names, "date"), atol=1e-13)
    params = pl.read_csv(HERE / "frozen_parameters.csv").to_dicts()
    choices = {
        (r["method"], r["protocol"] == PROTOCOLS[1], r["month"]): (r["k"], r["kappa"])
        for r in params
    }
    all_accounts = []
    results = []
    for sig in ("H20", "B0", "B", "shuffled", "oracle", "noisy25", "noisy50", "noisy75"):
        forecast = pivot(a, sig, x.names, "date")
        err = (pl.col(sig) - pl.col("realized")).abs()
        mae = a.select(err.mean()).item()
        earnings_mae = a.filter(pl.col("earnings")).select(err.mean()).item()
        for arm in METHODS:
            w = make_weights(x, at, arm, forecast, True, choices)
            s = score_weights(x, at, w, True, 0, np.arange(len(at)), seed)
            f = account_frame(x, at, arm, sig, "reset_cash20_0bp", forecast, w, s)
            all_accounts.append(f)
            results.append(
                dict(
                    strategy=arm,
                    signal=sig,
                    dates=len(at),
                    accounts=len(f),
                    mae_all=mae,
                    mae_earnings=earnings_mae,
                    joint_hit=f["joint"].mean(),
                    risk_hit=f["risk"].mean(),
                    return_hit=f["return_hit"].mean(),
                )
            )
    f = pl.concat(all_accounts)
    f.write_parquet(HERE / "e3_overlay_accounts.parquet", compression="zstd")
    f.group_by("method", "signal", "date").agg(
        pl.col("joint", "risk", "return_hit", "portfolio_return", "turnover").mean()
    ).sort("method", "signal", "date").write_csv(HERE / "e3_overlay_daily.csv")
    pl.from_dicts(results).write_csv(HERE / "e3_overlay.csv")
    (HERE / "e3_audit.json").write_text(
        json.dumps(
            {
                "signal_sha256": digest(e3),
                "grading_sha256": digest(source),
                "starting_books_sha256": digest(orders),
                "max_difference_vs_continuous_market": source_diff,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
