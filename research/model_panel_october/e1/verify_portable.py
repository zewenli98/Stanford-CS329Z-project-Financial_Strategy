"""Audit bundled account scores using the portable orders, frozen forecasts and market panel."""

import csv
import json
import sys

import numpy as np
import polars as pl
from design import HERE, ROOT, sha

sys.path.insert(0, str(ROOT / "research/rosina_main_study/native"))
from replay_orders import market, replay


def main():
    source = json.loads((HERE / "audit.json").read_bytes())
    design = json.loads((HERE / "design.json").read_bytes())
    paths = [
        (HERE / "account_days.parquet", source["account_days_sha256"]),
        (HERE / "orders.parquet", source["orders_sha256"]),
        (
            ROOT / "research/rosina_main_study/low_range/market.parquet",
            source["stock_panel_sha256"],
        ),
        (HERE / "watchlist.csv", design["watchlist_sha256"]),
    ]
    for path, expected in paths:
        assert sha(path) == expected
    accounts, orders = map(pl.read_parquet, [p for p, _ in paths[:2]])
    data = market(pl.read_parquet(paths[2][0]))
    lookup = {
        (r["run_id"].removeprefix("frozen-"), r["symbol"]): float(r["predicted_range"])
        for r in csv.DictReader(paths[3][0].open(encoding="utf8"))
    }
    assert len(lookup) == 2200
    seed = ["company_0059", "company_0064", "company_0092", "company_0033", "company_0048"]
    max_gap = 0.0
    flags = 0
    for (model, rep, arm), h in orders.group_by(["model", "replicate_id", "arm"]):
        h = h.sort("date", "user")
        n = len(h)
        assert n == 1100
        f = accounts.filter(
            (pl.col("model") == model) & (pl.col("replicate_id") == rep) & (pl.col("arm") == arm)
        ).sort("date", "user")
        assert f.select("date", "user").equals(h.select("date", "user"))
        q = np.array(
            [
                sum(w * lookup[(day, s)] for s, w in zip(ns, ws, strict=True))
                for day, ns, ws in h.select("date", "symbols", "fill_weights").iter_rows()
            ]
        )
        np.testing.assert_allclose(q, f["forecast_range"], rtol=0, atol=2e-12)
        for cap, flag in (
            ("forecast_cap", "forecast_over_cap"),
            ("native_forecast_cap", "native_forecast_over_cap"),
        ):
            np.testing.assert_array_equal(q > f[cap].to_numpy() + 1e-12, f[flag])
        for fee in (0, 5, 10):
            calc = replay(data, h, {}, seed, "ohlc4", fee, "b").sort("date", "user")
            for new, old in (
                ("b_risk", "risk"),
                ("b_return", "hit" + str(fee)),
                ("b_joint", "joint" + str(fee)),
            ):
                np.testing.assert_array_equal(calc[new].to_numpy(), f[old].to_numpy())
                flags += n
            calc_ret = calc["b_ret"].to_numpy()
            gap = np.max(np.abs(calc_ret - f["ret" + str(fee)].to_numpy()))
            max_gap = max(max_gap, float(gap))
            if fee == 0:
                max_gap = max(max_gap, float(np.max(abs(calc_ret - f["ret"].to_numpy()))))
    assert max_gap < 2e-12
    result = dict(
        account_arm_days=len(accounts),
        fees_bps=[0, 5, 10],
        independently_recomputed_hit_flags=flags,
        max_absolute_return_difference=max_gap,
        independent_replay="Self-financing shares and cash, using previously submitted weights.",
        forecast_checks="All account forecast sums and both cap-breach flags matched.",
        sources={str(p.relative_to(ROOT)): d for p, d in paths},
    )
    (HERE / "replay_audit.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(len(accounts), flags, max_gap)


if __name__ == "__main__":
    main()
