"""Score the previously inspected November price labels with new SEC 8-K metadata."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = (
    ROOT / "tmp/rosina-optimization/research_runs/forecast_november/forecast_predictions.parquet"
)


def main():
    raw = pl.read_parquet(SOURCE).sort(["symbol", "session"])
    history = raw.with_columns(
        [
            pl.col("realized_range").rolling_mean(n).shift(1).over("symbol").alias(f"lag{n}")
            for n in (1, 5, 22)
        ]
    )
    november = history.filter(pl.col("session").dt.strftime("%Y-%m") == "2026-11")
    assert november.height == 2000 and set(november["earnings_kind"]) == {"none"}
    frame = pd.DataFrame(
        november.select(
            "symbol", "session", "mean20", "realized_range", "lag1", "lag5", "lag22"
        ).to_dict(as_series=False)
    )
    frame["date"] = frame.pop("session").astype(str)
    filings = pd.read_csv(HERE / "filings.csv", dtype=str, keep_default_na=False)
    event = (
        filings[(filings.target != "") & (filings.item202 == "1") & (filings.form == "8-K")]
        .sort_values("acceptanceDateTime")
        .drop_duplicates(["symbol", "target"])
    )
    coverage = pd.read_csv(HERE / "coverage.csv", dtype=str)
    frame = frame.merge(
        event[["symbol", "target", "timing", "accessionNumber"]].rename(columns={"target": "date"}),
        on=["date", "symbol"],
        how="left",
        validate="1:1",
    ).merge(
        coverage[["issuer", "last"]].rename(columns={"issuer": "symbol"}),
        on="symbol",
        validate="m:1",
    )
    frame["calendar_confirmed_through_date"] = frame.date <= frame["last"]
    props = json.loads((HERE.parent / "e4/fit.json").read_bytes())["pooled_regressions"]
    frame["H20"] = frame.mean20
    frame["training_multiplier"] = frame.mean20 * frame.timing.map(
        props["training_only_earnings_multipliers"]
    ).fillna(1.0)
    for method in ("HAR", "HAR_filing"):
        coef = props[method]
        pred = sum(coef[c] * frame[c] for c in ["lag1", "lag5", "lag22"]) + coef["intercept"]
        if method == "HAR_filing":
            pred += frame.timing.map({c: coef[c] for c in ("before_open", "after_close")}).fillna(
                0.0
            )
        frame[method] = pred.clip(lower=0.00001)
    assert frame[["H20", "training_multiplier", "HAR", "HAR_filing"]].notna().all().all()
    frame.to_csv(HERE / "forecasts.csv", index=False)
    rows = []
    for label, f in [
        ("all", frame),
        ("confirmed_source_dates", frame[frame.calendar_confirmed_through_date]),
        ("known_item202", frame[frame.timing.notna()]),
    ]:
        for m in ("H20", "training_multiplier", "HAR", "HAR_filing"):
            loss = (f[m] - f.realized_range).abs()
            # Bootstrap entire trading dates; ratios preserve equal weight per stock-day.
            paired = (
                ((loss - (f.H20 - f.realized_range).abs()) * 100)
                .groupby(f.date)
                .agg(["sum", "size"])
            )
            ids = np.random.default_rng(329).integers(len(paired), size=(10000, len(paired)))
            boot = paired["sum"].to_numpy()[ids].sum(axis=1) / paired["size"].to_numpy()[ids].sum(
                axis=1
            )
            rows.append(
                dict(
                    sample=label,
                    model=m,
                    stock_days=len(f),
                    dates=f.date.nunique(),
                    mae_pp=100 * loss.mean(),
                    rmse_pp=100 * np.sqrt(((f[m] - f.realized_range) ** 2).mean()),
                    delta_vs_h20_pp=paired["sum"].sum() / len(f),
                    lo_pp=np.quantile(boot, 0.025),
                    hi_pp=np.quantile(boot, 0.975),
                )
            )
    results = pd.DataFrame(rows)
    results.to_csv(HERE / "metrics.csv", index=False)
    docs = pd.read_csv(HERE / "document_manifest.csv", dtype=str, keep_default_na=False)
    audit = dict(
        fit_through="2026-07-15",
        forecast_source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        issuer_histories=len(coverage),
        sessions=frame.date.nunique(),
        stock_days=len(frame),
        previously_missing_all_tags=True,
        k8_eligible_stock_days=len(event),
        trigger_dates=int(event.target.nunique()),
        history_dated_through_nov30=int((coverage["last"] >= "2026-11-30").sum()),
        covered_stock_days=int(frame.calendar_confirmed_through_date.sum()),
        primary_documents_verified=int(
            ((docs.kind == "primary") & (docs.status == "verified")).sum()
        ),
        exhibits_verified=int(((docs.kind == "exhibit") & (docs.status == "verified")).sum()),
        document_outcomes=docs.status.value_counts().to_dict(),
        holdout_status=(
            "Historical, November labels and other strategies had been inspected "
            "before this experiment"
        ),
    )
    (HERE / "audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit))
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
