"""Replay November's repaired SEC timing forecasts on the already frozen allocator rules."""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
E2 = HERE.parent / "e2"
sys.path.insert(0, str(E2))
from run import (  # noqa: E402
    METHODS,
    PROTOCOLS,
    Inputs,
    account_frame,
    make_weights,
    month_starts,
    score_weights,
)


def main():
    x = Inputs()
    at = np.flatnonzero(x.months == "2026-11")
    assert len(at) == 20
    starts, seed = month_starts(x, at)
    choices = {}
    for p in (
        pl.read_csv(E2 / "frozen_parameters.csv").filter(pl.col("month") == "2026-11").to_dicts()
    ):
        assert p["train_last"] == "2026-07-15"
        choices[p["method"], p["protocol"] == PROTOCOLS[1], "2026-11"] = (
            int(p["k"]),
            float(p["kappa"]),
        )
    forecast = pl.read_csv(HERE / "forecasts.csv")

    def wide(name):
        matrix = forecast.pivot(on="symbol", index="date", values=name).sort("date")
        assert matrix["date"].to_list() == list(x.dates[at])
        return matrix.select(x.names).to_numpy()

    np.testing.assert_allclose(wide("H20"), x.h20[at], atol=1e-14)
    delta = np.max(np.abs(wide("realized_range") - x.real[at]))
    assert delta < 1e-5, delta
    x.earnings[at] = np.isin(
        x.dates[at], forecast.filter(pl.col("timing").is_not_null())["date"].unique()
    )
    panels = []
    for m in (*METHODS, "low120_pair"):
        for signal in ("H20", "training_multiplier", "HAR_filing") if m in METHODS else ("none",):
            pred = wide("H20" if signal == "none" else signal)
            for fixed in (False, True):
                w = make_weights(x, at, m, pred, fixed, choices)
                stats = score_weights(x, at, w, fixed, 5 if fixed else 0, starts, seed)
                panels.append(
                    account_frame(x, at, m, signal, PROTOCOLS[int(fixed)], pred, w, stats)
                )
    all_rows = pl.concat(panels)
    all_rows.write_parquet(HERE / "allocation_accounts.parquet")
    cols = ["date", "user", "method", "signal", "protocol"]
    reference = pl.read_parquet(E2 / "account_days.parquet").filter(
        (pl.col("month") == "2026-11")
        & pl.col("method").is_in([*METHODS, "low120_pair"])
        & pl.col("signal").is_in(["H20", "none"])
    )
    exact = all_rows.join(reference, on=cols, how="inner", validate="1:1", suffix="_reference")
    for field in ("joint", "return_hit", "risk", "portfolio_return", "portfolio_range"):
        np.testing.assert_allclose(exact[field], exact[field + "_reference"], atol=2e-12, rtol=0)
    assert exact.height == 6000
    all_rows.group_by("method", "signal", "protocol").agg(
        pl.len().alias("account_days"),
        *[
            (100 * pl.col(s).mean()).alias(s + "_pct")
            for s in ("joint", "risk", "return_hit", "cash", "turnover")
        ],
    ).sort("protocol", "method", "signal").write_csv(HERE / "allocation_metrics.csv")
    daily = all_rows.group_by("method", "signal", "protocol", "date").agg(pl.col("joint").mean())
    paths = {
        key: day.sort("date")["joint"].to_numpy()
        for key, day in daily.group_by("method", "signal", "protocol")
    }
    contrasts = []
    for method in METHODS:
        for protocol in PROTOCOLS:
            for treatment in ("training_multiplier", "HAR_filing"):
                for reference in ("H20", "low120_pair"):

                    a = paths[method, treatment, protocol]
                    b = (
                        paths["low120_pair", "none", protocol]
                        if reference == "low120_pair"
                        else paths[method, reference, protocol]
                    )
                    diff = 100 * (a - b)
                    assert len(diff) == 20
                    boot = (
                        np.random.default_rng(329).choice(diff, (10000, 20), replace=True).mean(1)
                    )
                    contrasts.append(
                        dict(
                            method=method,
                            signal=treatment,
                            protocol=protocol,
                            reference=reference,
                            dates=len(diff),
                            joint_delta_pp=diff.mean(),
                            lo_pp=np.quantile(boot, 0.025),
                            hi_pp=np.quantile(boot, 0.975),
                        )
                    )
    pl.DataFrame(contrasts).write_csv(HERE / "allocation_contrasts.csv")
    (HERE / "allocation_audit.json").write_text(
        json.dumps(
            dict(
                accounts=all_rows.height,
                matched_earlier_account_days=exact.height,
                max_difference_between_frozen_realized_price_sources=float(delta),
                event_days=int(x.earnings[at].sum()),
                tuning_through="2026-07-15",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
