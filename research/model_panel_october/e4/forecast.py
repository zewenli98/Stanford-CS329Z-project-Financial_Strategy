"""Point-in-time range forecasts; training and validation dates come from the published split."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from scipy.optimize import minimize
from scipy.signal import lfilter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = ROOT / "research/rosina_main_study"
SOURCE = ROOT / "tmp/rosina-optimization/research_runs/forecast_predictions.parquet"
SPLIT = ROOT / "data/2023-11-01_2026-10-30/splits.json"


def dataframe(path, columns):
    return pd.DataFrame(pl.read_parquet(path, columns=columns).to_dict(as_series=False))


def garch_forecast(returns, fit_mask):
    """Gaussian quasi-likelihood on training closes; variance at t uses r[t-1]."""
    r = returns.to_numpy(dtype=float) * 100
    valid = fit_mask & np.isfinite(r)
    mu = r[valid].mean()
    base = r[valid].var()
    z = np.square(r - mu)
    clean = np.where(np.isfinite(z), z, base)

    def variance(theta):
        omega, alpha, beta = theta
        prior = np.r_[base, clean[:-1]]
        return lfilter([1.0], [1.0, -beta], omega + alpha * prior, zi=[beta * base])[0]

    def objective(theta):
        var = variance(theta)[valid]
        return np.mean(np.log(var) + z[valid] / var)

    optim = minimize(
        objective,
        [0.03 * base, 0.07, 0.90],
        method="SLSQP",
        bounds=[(1e-5, max(50, base * 3)), (1e-6, 0.995), (1e-6, 0.995)],
        constraints=[{"type": "ineq", "fun": lambda p: 0.999 - p[1] - p[2]}],
        options={"ftol": 1e-9, "maxiter": 350},
    )
    if not optim.success:
        raise ValueError(f"GARCH fit failed for {returns.name}: {optim.message}")
    std = np.sqrt(variance(optim.x)) / 100
    std[~np.isfinite(returns.shift(1))] = np.nan
    return std, {
        "symbol": returns.name,
        "observations": int(valid.sum()),
        "mean_return_in_pct": mu,
        "initial_variance": base,
        **dict(zip(("omega", "alpha", "beta"), map(float, optim.x), strict=True)),
    }


def regression(frame, fields, mask):
    inputs = frame[fields].to_numpy(float)
    y = frame.realized_range.to_numpy(float)
    keep = mask & np.isfinite(inputs).all(axis=1) & np.isfinite(y)
    x = np.column_stack((np.ones(len(inputs)), inputs))
    beta = np.linalg.lstsq(x[keep], y[keep], rcond=None)[0]
    fitted = dict(zip(["intercept", *fields], map(float, beta), strict=True))
    return np.maximum(0.00001, x @ beta), fitted


def main():
    split = json.loads(SPLIT.read_bytes())
    source = dataframe(
        SOURCE, ["session", "symbol", "realized_range", "mean20", "rosina_fixed", "earnings_kind"]
    )
    source["session"] = pd.to_datetime(source.session)
    source = source.sort_values(["session", "symbol"]).reset_index(drop=True)
    assert not source.duplicated(["session", "symbol"]).any()
    y = source.pivot(index="session", columns="symbol", values="realized_range")
    # A missing bar supplies no target, and never becomes a zero-range label.
    assert y.shape[1] == 100
    pred = {
        "lag1": y.shift(1),
        "lag5": y.rolling(5).mean().shift(1),
        "lag22": y.rolling(22).mean().shift(1),
        "EWMA": y.ewm(alpha=0.06, adjust=False, min_periods=20).mean().shift(1),
    }
    bars = dataframe(OLD / "low_range/market.parquet", ["session", "symbol", "close"])
    bars["session"] = pd.to_datetime(bars.session)
    prices = bars.pivot(index="session", columns="symbol", values="close").reindex(
        index=y.index, columns=y.columns
    )
    returns = prices.pct_change(fill_method=None)
    train_dates = y.index.isin(pd.to_datetime(split["train_sessions"]))
    garch = {}
    params = []
    for symbol in y.columns:
        garch[symbol], fitted = garch_forecast(returns[symbol], train_dates)
        params.append(fitted)
    pred["conditional_sd"] = pd.DataFrame(garch, index=y.index)
    for name, panel in pred.items():
        # Panel and long source include the same sorted stock/date grid.
        source[name] = panel.to_numpy().reshape(-1)
    source["before_open"] = source.earnings_kind.eq("before_open").astype(int)
    source["after_close"] = source.earnings_kind.eq("after_close").astype(int)
    src_train = source.session.isin(pd.to_datetime(split["train_sessions"])).to_numpy()
    fields = ["lag1", "lag5", "lag22"]
    fits = {}
    source["train_multiplier"] = source.mean20.copy()
    fits["training_only_earnings_multipliers"] = {}
    for kind in ("before_open", "after_close"):
        event = source.earnings_kind == kind
        matched = source.loc[src_train & event, ["realized_range", "mean20"]].dropna()
        ratio = (matched.realized_range / matched.mean20).sort_values()
        weights = matched.mean20.loc[ratio.index].cumsum()
        multiplier = float(ratio.iloc[weights.searchsorted(0.5 * weights.iloc[-1])])
        source.loc[event, "train_multiplier"] *= multiplier
        fits["training_only_earnings_multipliers"][kind] = multiplier
    for name, columns in (
        ("HAR", fields),
        ("HAR_filing", fields + ["before_open", "after_close"]),
        ("GARCH", ["conditional_sd"]),
    ):
        source[name], fits[name] = regression(source, columns, src_train)
    out = pl.DataFrame(
        source.drop(columns=fields + ["conditional_sd", "before_open", "after_close"]).to_dict(
            "list"
        ),
        nan_to_null=True,
    ).with_columns(pl.col("session").cast(pl.Date))
    market = pl.read_parquet(HERE / "frozen_market.parquet")
    native = pl.read_parquet(OLD / "funnel/revised_panel.parquet").select(
        pl.col("date").str.to_date().alias("session"), "symbol", "B", "B0", "label"
    )
    out = out.join(market, on=["session", "symbol"], how="left", validate="1:1").join(
        native, on=["session", "symbol"], how="left", validate="1:1"
    )
    matched = out.filter(pl.col("B").is_not_null())
    assert matched.height == native.height == 5600
    for a, b in (("B0", "rosina_fixed"), ("label", "realized_range")):
        np.testing.assert_allclose(matched[a], matched[b], atol=1e-12, rtol=0)
    out.drop("B0", "label").write_parquet(HERE / "forecast_panel.parquet", compression="zstd")
    (HERE / "fit.json").write_text(
        json.dumps(
            {
                "train_start": split["train_sessions"][0],
                "train_end": split["train_sessions"][-1],
                "day_count": len(split["train_sessions"]),
                "pooled_regressions": fits,
                "garch": params,
            },
            indent=2,
            allow_nan=False,
        )
    )
    print(out.height, "grid rows;", matched.height, "verified native forecast rows")


if __name__ == "__main__":
    main()
