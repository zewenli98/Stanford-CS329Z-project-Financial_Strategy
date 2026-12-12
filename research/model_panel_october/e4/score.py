"""Evaluate paired forecasts on a common stock/date universe for each stated cohort."""

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
MODELS = [
    "mean20",
    "rosina_fixed",
    "train_multiplier",
    "EWMA",
    "HAR",
    "HAR_filing",
    "GARCH",
    "market20",
]


def qlike(real, pred):
    # The constant 1/(4 log 2) in the Parkinson variance proxy cancels from the ratio.
    ratio = (np.log1p(np.maximum(real, 1e-6)) / np.log1p(np.maximum(pred, 1e-6))) ** 2
    return ratio - np.log(ratio) - 1


def ranking(day, col):
    target = day.realized_range.to_numpy()
    prediction = day[col].to_numpy()
    if len(day) < 10:
        return np.nan, np.nan
    order = np.argsort(-prediction, kind="stable")[:10]
    best = np.argsort(-target, kind="stable")[:10]
    discounts = 1 / np.log2(2 + np.arange(10))
    value = np.dot(target[order], discounts) / np.dot(target[best], discounts)
    return value, day[col].rank().corr(day.realized_range.rank())


def compare_days(loss_delta):
    # One observation per date, preserving dependence across stocks on that date.
    values = np.asarray(loss_delta)
    n = len(values)
    centered = values - values.mean()
    lag = min(4, n - 1)
    lrv = centered @ centered / n
    for k in range(1, lag + 1):
        covariance = centered[:-k] @ centered[k:] / n
        lrv += 2 * (1 - k / (lag + 1)) * covariance
    se = np.sqrt(max(lrv, 0) / n)
    if not se:
        return values.mean(), se, np.nan, np.nan
    statistic = values.mean() / se
    return values.mean(), se, statistic, 2 * norm.sf(abs(statistic))


def run():
    data = pd.DataFrame(pl.read_parquet(HERE / "forecast_panel.parquet").to_dict(as_series=False))
    data["session"] = pd.to_datetime(data.session)
    event = data.earnings_kind.ne("none")
    validation = data.session.between("2026-07-16", "2026-10-30")
    cal_end = data.session.between("2026-09-01", "2026-10-30")
    history = data.session.between("2024-01-01", "2026-10-30")
    native = data.B.notna()
    cohorts = {
        "validation_all": validation,
        "validation_filings": validation & event,
        "sep_oct_all": cal_end,
        "sep_oct_filings": cal_end & event,
        "historical_filings_2024_on": history & event,
        "native_all": native,
        "native_filings": native & event,
        "native_validation_all": native & validation,
        "native_validation_filings": native & validation & event,
    }
    metrics, tests = [], []
    for cohort, condition in cohorts.items():
        models = [*MODELS, "B"] if cohort.startswith("native") else MODELS
        original = data.loc[condition]
        f = (
            original.dropna(subset=["realized_range", *models])
            .sort_values(["session", "symbol"])
            .copy()
        )
        assert len(f) and (f[models] > 0).all().all()
        y = f.realized_range
        for model in models:
            pred = f[model]
            each_day = (
                [ranking(day, model) for _, day in f.groupby("session")]
                if "filings" not in cohort
                else []
            )
            ae = (pred - y).abs()
            ql = qlike(y, pred)
            record = {
                "cohort": cohort,
                "model": model,
                "requested": len(original),
                "n": len(f),
                "dates": f.session.nunique(),
                "MAE_pp": 100 * ae.mean(),
                "RMSE_pp": 100 * np.sqrt(((pred - y) ** 2).mean()),
                "QLIKE": ql.mean(),
                "NDCG10": np.nan,
                "Spearman": np.nan,
            }
            if each_day:
                record["NDCG10"], record["Spearman"] = np.nanmean(each_day, axis=0)
            metrics.append(record)
            for ref in ("mean20", "rosina_fixed"):
                if model == ref:
                    continue
                for measure, delta in (
                    ("absolute_error", ae - (f[ref] - y).abs()),
                    ("QLIKE", ql - qlike(y, f[ref])),
                ):
                    day_loss = delta.groupby(f.session).mean()
                    diff, se, stat, prob = compare_days(day_loss)
                    tests.append(
                        dict(
                            cohort=cohort,
                            model=model,
                            reference=ref,
                            loss=measure,
                            days=len(day_loss),
                            mean_daily_delta=diff,
                            HAC_se=se,
                            DM_stat=stat,
                            p_raw=prob,
                            lo=diff - 1.96 * se,
                            hi=diff + 1.96 * se,
                        )
                    )
    tests = pd.DataFrame(tests)
    for _, part in tests.groupby(["cohort", "reference", "loss"]):
        p = part.p_raw.dropna().sort_values()
        tests.loc[p.index, "p_holm"] = np.minimum(
            1, np.maximum.accumulate(p * np.arange(len(p), 0, -1))
        )
    pd.DataFrame(metrics).to_csv(HERE / "metrics.csv", index=False)
    tests.to_csv(HERE / "paired_tests.csv", index=False)
    res = pd.DataFrame(metrics)
    print(
        res.loc[
            res.cohort.isin(["validation_all", "validation_filings", "native_validation_filings"]),
            ["cohort", "model", "n", "dates", "MAE_pp", "RMSE_pp", "QLIKE", "NDCG10"],
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
