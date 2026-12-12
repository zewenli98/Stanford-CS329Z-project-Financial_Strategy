"""Build the portable, offline study inputs from this project's frozen price archives."""

import argparse
import hashlib
import json
from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parent
KEY = ["session", "symbol"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(archive):
    runs = archive / "research_runs"
    dec = runs / "risk80/december"
    latest = runs / "risk80/net50/forward/inputs/2026-12-09"
    sources = {
        "universe": archive / "data/2023-11-01_2026-10-30/universe/sp100_symbols.json",
        "raw_history": runs / "november_2026_market_panel.parquet",
        "adjusted_history": runs / "october_22/rosina_prices_retry.parquet",
        "dec_raw": dec / "yahoo_2026-10-30_2026-12-04_raw.parquet",
        "dec_adjusted": dec / "native_aligned_adjusted.parquet",
        "latest_raw": latest / "raw.parquet",
        "latest_adjusted": latest / "adjusted.parquet",
        "reference": runs / "risk80/reference120/account_days.parquet",
    }
    universe = json.loads(sources["universe"].read_bytes())
    tickers = {s["symbol"].replace(".", "-") for s in universe["securities"]}
    assert len(tickers) == 100
    raw = pl.read_parquet(sources["raw_history"])
    adj = pl.read_parquet(sources["adjusted_history"]).select(*KEY, "close", "high", "low")
    history_end = adj["session"].max()
    for period in ("dec", "latest"):
        extra = pl.read_parquet(sources[period + "_raw"])
        raw = pl.concat(
            [raw, extra.filter(pl.col("session") > raw["session"].max()).select(raw.columns)]
        )
        extra = pl.read_parquet(sources[period + "_adjusted"])
        adj = pl.concat(
            [adj, extra.filter(pl.col("session") > adj["session"].max()).select(adj.columns)]
        )
    if set(raw["symbol"].unique()) != tickers | {"^GSPC"}:
        raise ValueError("Archive and universe tickers differ")
    merged = raw.join(adj, on=KEY, how="left", suffix="_adj", validate="1:1")
    index_rows = merged.filter(pl.col("symbol") == "^GSPC")
    if index_rows.select(
        pl.any_horizontal(pl.col("close_adj", "high", "low").is_null()).any()
    ).item():
        raise ValueError("Missing index bar")
    high, low = pl.col("high"), pl.col("low")
    ah, al, ac = pl.col("high_adj"), pl.col("low_adj"), pl.col("close_adj")
    is_historical = pl.col("session") <= history_end
    bundle = merged.select(
        *KEY,
        ac.alias("close"),
        (pl.col("open") / pl.col("close") * ac).alias("open"),
        ((pl.col("open") + high + low + pl.col("close")) / (4 * pl.col("close")) * ac).alias(
            "ohlc4"
        ),
        pl.when(is_historical).then((ah - al) / al).otherwise((high - low) / low).alias("width"),
    ).sort(KEY)
    bundle.write_parquet(HERE / "market.parquet", compression="zstd")

    ref = pl.read_parquet(sources["reference"])
    ref.group_by("session").agg(
        pl.len().alias("accounts"),
        pl.col("symbols").first(),
        pl.col("volatility_hit").sum().alias("risk_hits"),
        pl.col("return_hit").sum().alias("return_hits"),
        pl.col("both_hit").sum().alias("joint_hits"),
        pl.col("portfolio_return").first().alias("gross_return"),
        pl.col("portfolio_range").first().alias("width"),
    ).sort("session").write_csv(HERE / "archive_reference.csv")
    frozen = []
    for month in ("2026-08", "2026-09", "2026-10"):
        for fill in ("open", "ohlc4"):
            if month == "2026-10":
                p = runs / f"risk80/net50/agentic_vs_rosina/mean120_{fill}.parquet"
            else:
                p = runs / f"risk80/net50/agentic_multimonth/scores/{month}/mean120/{fill}.parquet"
            sources[f"{month}_{fill}"] = p
            f = pl.read_parquet(p)
            frozen.append(
                f.group_by("date")
                .agg(
                    pl.col("risk").sum().alias("risk_hits"),
                    pl.col("joint5").sum().alias("joint_hits"),
                    pl.col("hit5").sum().alias("return_hits"),
                    pl.col("ret5").first().alias("net_return"),
                    pl.col("turn5").first().alias("turnover"),
                )
                .with_columns(pl.lit(fill).alias("fill"))
            )
    pl.concat(frozen).sort("fill", "date").write_csv(HERE / "archive_net_reference.csv")
    manifest = {
        "input_sources": {
            k: {"path": p.relative_to(archive).as_posix(), "sha256": sha(p)}
            for k, p in sources.items()
        },
        "frozen_files": {
            n: sha(HERE / n)
            for n in ("market.parquet", "archive_reference.csv", "archive_net_reference.csv")
        },
        "universe_as_of": universe["as_of"],
        "membership_policy": universe["membership_policy"],
        "dates": [str(bundle["session"].min()), str(bundle["session"].max())],
        "data_provider": (
            "Yahoo Finance, project archives. Adjusted close is in original Rosina price units."
        ),
        "source_bar_keys": bundle.height,
        "stock_count": len(tickers),
        "ticker_order": "alphabetical",
        "price_note": (
            "2026-10-30 and earlier use native adjusted highs/lows for range. "
            "Later dates use raw relative ranges and aligned adjusted closes. "
            "Fills scale raw open and OHLC4 by adjusted/raw close."
        ),
    }
    (HERE / "input_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "archive", type=Path, help="Project checkout containing the frozen research_runs"
    )
    freeze(p.parse_args().archive)
