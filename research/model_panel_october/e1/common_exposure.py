"""Compare both stock mixes using the earlier attribution study's matched opening book."""

import json
import sys

import numpy as np
import pandas as pd
import polars as pl
from analyze import span
from design import HERE, ROOT, sha

sys.path.insert(0, str(ROOT))
from research.rosina_main_study.attribution.run import score


def main():
    archive = ROOT / "research/rosina_main_study/attribution"
    audit = json.loads((HERE / "audit.json").read_bytes())
    assert sha(HERE / "orders.parquet") == audit["orders_sha256"]
    assert sha(HERE / "account_days.parquet") == audit["account_days_sha256"]
    original = json.loads((archive / "inputs.json").read_bytes())
    assert sha(archive / "stock_days.csv.gz") == original["stock_days_sha256"]
    panel = pd.read_csv(archive / "stock_days.csv.gz")
    seed = original["starting_baskets"]["2026-10"]
    assert seed == ["MCD", "MO", "UNH", "DHR", "INTU"]
    prices = {
        day: {r.symbol: r for r in rows.itertuples(index=False)}
        for day, rows in panel[panel.session.str.startswith("2026-10")].groupby("session")
    }
    start = {d: np.mean([stocks[s].fill_vs_prev for s in seed]) for d, stocks in prices.items()}
    orders = pd.DataFrame(pl.read_parquet(HERE / "orders.parquet").to_dict(as_series=False))
    orders["weights"] = [
        dict(zip(s, w, strict=True))
        for s, w in zip(orders.symbols, orders.fill_weights, strict=True)
    ]
    orders["equity"] = orders.weights.map(lambda w: sum(w.values()))
    # Drifting fallback positions can exceed the per-name cap between successful submissions.
    # Their relative mix is preserved by reducing both arms' target to the stricter feasible level.
    orders["name_limit"] = [
        0.4 * e / max(w.values()) if e > 0 else 0
        for e, w in zip(orders.equity, orders.weights, strict=True)
    ]
    keys = ["model", "replicate_id", "date", "user"]
    a = orders[orders.arm == "A"].merge(
        orders[orders.arm == "B"], on=keys, suffixes=("_A", "_B"), validate="one_to_one"
    )
    a["ordinary"] = np.minimum(0.8, np.minimum(a.equity_A, a.equity_B))
    a["equity"] = np.minimum(a.ordinary, np.minimum(a.name_limit_A, a.name_limit_B))
    a["name_limit_bound"] = a.equity < a.ordinary - 1e-12
    profile = pl.read_parquet(HERE / "account_days.parquet").select("user", "group").unique()
    a["group"] = a.user.map(dict(profile.iter_rows()))
    for arm in ("A", "B"):
        scores = []
        for r in a.itertuples(index=False):
            assert r.excess_return_target_A == r.excess_return_target_B
            assert r.range_allowance_A == r.range_allowance_B
            stocks = prices[r.date]
            market = stocks[seed[0]]
            cap = max(0, market.index_range + r.range_allowance_A)
            hurdle = market.index_return + r.excess_return_target_A
            weights = getattr(r, "weights_" + arm)
            e = getattr(r, "equity_" + arm)
            w = {k: v * r.equity / e for k, v in weights.items()} if e > 0 else {}
            scores.append(score(w, stocks, start[r.date], cap, hurdle))
        out = pd.DataFrame(scores, index=a.index)
        np.testing.assert_allclose(1 - out.cash, a.equity, atol=2e-12, rtol=0)
        for name in ("risk", "return", "joint"):
            a[name + "_" + arm] = out[name]
    rows = []
    sample = np.random.default_rng(329).integers(0, 22, size=(10000, 22))
    for m, frame in a.groupby("model"):
        if set(frame.replicate_id) != {329, 330, 331}:
            continue
        assert len(frame) == 3300
        for group in ("all", "cautious", "aggressive"):
            g = frame if group == "all" else frame[frame.group == group]
            for field in ("risk", "return", "joint"):
                left, right = field + "_A", field + "_B"
                bydate = g.groupby("date")[[left, right]].mean()
                effect = span((bydate[right] - bydate[left]).to_numpy(), sample)
                rows.append(
                    dict(
                        model=m,
                        group=group,
                        metric=field,
                        profile_pairs=len(g),
                        common_cash=1 - g.equity.mean(),
                        per_name_cap_binds=int(g.name_limit_bound.sum()),
                        full_cash=int((g.equity < 1e-12).sum()),
                        A=g[left].mean(),
                        B=g[right].mean(),
                        **effect,
                    )
                )
    pd.DataFrame(rows).to_csv(HERE / "common_exposure.csv", index=False)


if __name__ == "__main__":
    main()
