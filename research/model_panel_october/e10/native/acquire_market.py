"""Freeze public Yahoo volume and split records, checking all prices against the prior archive."""

import gzip
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from urllib.parse import quote

import httpx
import numpy as np
import polars as pl
from financial_strategy.data.calendar import TradingCalendar
from financial_strategy.schemas import CorporateActionRecord, MarketBar

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ARCH = ROOT / "tmp/rosina-optimization"
SNAP = ARCH / "data/2023-11-01_2026-10-30"
RAW = HERE / "local/yahoo"
END = date(2026, 11, 30)
START = date(2026, 10, 1)
KEY = ["symbol", "session"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(symbol):
    RAW.mkdir(exist_ok=True, parents=True)
    dest = RAW / (symbol + ".json.gz")
    ykey = symbol.replace(".", "-")
    url = "https://query1.finance.yahoo.com/v8/finance/chart/" + quote(ykey, safe="")
    params = dict(
        period1=int(datetime(2026, 10, 1, tzinfo=UTC).timestamp()),
        period2=int(datetime(2026, 12, 1, tzinfo=UTC).timestamp()),
        interval="1d",
        events="splits",
        includeAdjustedClose="false",
    )
    if dest.is_file():
        raw = gzip.decompress(dest.read_bytes())
    else:
        for attempt in range(3):
            response = httpx.get(
                url,
                params=params,
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=30,
                follow_redirects=False,
            )
            if response.status_code in (429, 502, 503, 504) and attempt < 2:
                time.sleep(2 ** (attempt + 1))
                continue
            response.raise_for_status()
            raw = response.content
            break
        payload = json.loads(raw)["chart"]
        assert not payload["error"] and payload["result"][0]["meta"]["symbol"].upper() == ykey
        dest.write_bytes(gzip.compress(raw, mtime=0))
    result = json.loads(raw)["chart"]["result"][0]
    rows = []
    quotes = result["indicators"]["quote"][0]
    for i, stamp in enumerate(result["timestamp"]):
        d = datetime.fromtimestamp(stamp, UTC).date()
        rows.append(
            dict(
                symbol=symbol,
                session=d,
                **{k: quotes[k][i] for k in ("open", "high", "low", "close", "volume")},
            )
        )
    events = [
        dict(
            symbol=symbol,
            session=datetime.fromtimestamp(s["date"], UTC).date().isoformat(),
            ratio=s["numerator"] / s["denominator"],
        )
        for s in result.get("events", {}).get("splits", {}).values()
    ]
    return (
        rows,
        events,
        dict(
            symbol=symbol,
            sha256=hashlib.sha256(raw).hexdigest(),
            source=str(httpx.URL(url, params=params)),
        ),
    )


def main():
    universe = json.loads((SNAP / "universe/sp100_symbols.json").read_bytes())["securities"]
    symbols = sorted(s["symbol"] for s in universe)
    assert len(symbols) == 100
    results = [load(symbols[0])]
    with ThreadPoolExecutor(max_workers=3) as pool:
        results.extend(pool.map(load, symbols[1:]))
    chart = pl.from_dicts([r for rows, _, _ in results for r in rows])
    old = pl.read_parquet(SNAP / "market/daily_bars.parquet").filter(
        pl.col("symbol").is_in(symbols)
    )
    old = old.filter(pl.col("session") >= date(2026, 7, 1))
    frozen_file = ARCH / "research_runs/november_2026_market_panel.parquet"
    frozen = (
        pl.read_parquet(frozen_file)
        .with_columns(pl.col("symbol").str.replace_all("-", ".", literal=True))
        .filter(pl.col("symbol").is_in(symbols), pl.col("session") >= START)
    )
    assert frozen.height == chart.height and not chart.null_count().sum_horizontal().item()
    paired = frozen.join(chart, on=KEY, suffix="_now", validate="1:1").sort(KEY)
    max_price_error = 0
    for _, group in paired.group_by("symbol"):
        # Project freezes native price units by rescaling splits already reflected by Yahoo.
        factor = np.median((group["close"] / group["close_now"]).to_numpy())
        for k in ("open", "high", "low", "close"):
            deviation = np.max(
                np.abs(factor * group[k + "_now"].to_numpy() / group[k].to_numpy() - 1)
            )
            max_price_error = max(max_price_error, deviation)
    assert max_price_error < 0.004, max_price_error
    overlap = chart.join(old.select(*KEY, pl.col("volume").alias("volume_old")), on=KEY)
    assert overlap.height == 2200
    splits = [s for _, events, _ in results for s in events if s["session"] >= "2026-11-01"]
    # Historical volume units are explicitly checked. A later split that back-adjusts
    # old volume requires investigation before substituting a ticker-wide conversion.
    vol_gaps = (overlap["volume"] / overlap["volume_old"] - 1).abs()
    med = (
        overlap.with_columns((pl.col("volume") / pl.col("volume_old")).alias("ratio"))
        .group_by("symbol")
        .agg(pl.col("ratio").median())
        .sort("symbol")
    )
    assert np.max(abs(med["ratio"].to_numpy() - 1)) < 0.01, med.filter(
        (pl.col("ratio") - 1).abs() >= 0.01
    )
    calendar = TradingCalendar()
    entity = {s["symbol"]: s["permanent_entity_id"] for s in universe}
    rows = []
    for r in paired.filter(pl.col("session") >= date(2026, 11, 1)).iter_rows(named=True):
        d = r["session"]
        opening = calendar.session_open(d)
        closing = calendar.session_close(d)
        bar = MarketBar(
            symbol=r["symbol"],
            permanent_entity_id=entity[r["symbol"]],
            session=d,
            **{k: r[k] for k in ("open", "high", "low", "close", "volume")},
            bar_start=opening,
            bar_end=closing,
            available_at=closing + timedelta(minutes=15),
            feed="yfinance_public",
            adjustment_policy="raw_unadjusted",
            snapshot_id="november_2026_native_public_extension",
        )
        rows.append(bar.model_dump())
    assert len(rows) == 2000
    new = pl.from_dicts(rows).select(old.columns).cast(old.schema)
    target = HERE / "market"
    target.mkdir(exist_ok=True)
    bars = target / "daily_bars.parquet"
    raw_bars = pl.concat([old, new])
    # The archived Yahoo price and volume series are already expressed in post-split
    # units on both sides of a subsequently observed split, despite the feed label.
    # Recover actual share units beforehand. The native gateway applies the event
    # only after its effective opening and then reproduces the continuous series.
    for split in splits:
        before = (pl.col("symbol") == split["symbol"]) & (
            pl.col("session") < date.fromisoformat(split["session"])
        )
        multiplier = pl.when(before).then(pl.lit(split["ratio"])).otherwise(pl.lit(1.0))
        raw_bars = raw_bars.with_columns(
            *[(pl.col(k) * multiplier).alias(k) for k in ("open", "high", "low", "close")],
            (pl.col("volume") / multiplier).alias("volume"),
        )
    raw_bars.sort(["session", "symbol"]).write_parquet(bars, compression="zstd")
    old_acts = [
        json.loads(l)
        for l in (SNAP / "market/corporate_actions.jsonl").read_bytes().splitlines()
        if l
    ]
    for s in splits:
        sym = s["symbol"]
        d = date.fromisoformat(s["session"])
        clock = calendar.session_open(d)
        assert not any(
            a["symbol"] == sym and a["effective_at"][:10] == s["session"] for a in old_acts
        )
        typ = "split" if s["ratio"] >= 1 else "reverse_split"
        act = CorporateActionRecord(
            action_id=f"{sym}_{d}_{typ}",
            symbol=sym,
            permanent_entity_id=entity[sym],
            action_type=typ,
            ratio=s["ratio"],
            effective_at=clock,
            available_at=clock,
            source="yfinance_public",
        )
        old_acts.append(act.model_dump(mode="json"))
    ap = target / "corporate_actions.jsonl"
    ap.write_text("".join(json.dumps(r) + "\n" for r in old_acts), encoding="utf8")
    audit = dict(
        retrieved=datetime.now(UTC).isoformat(),
        provider="Yahoo Finance chart public GET",
        first="2026-11-02",
        last=END.isoformat(),
        new_bars=len(rows),
        overlap_october=overlap.height,
        maximum_relative_ohlc_difference_after_per_ticker_scale=float(max_price_error),
        october_volume_exact_match_count=int((vol_gaps == 0).sum()),
        october_volume_max_relative_revision=float(vol_gaps.max()),
        maximum_ticker_median_volume_ratio_difference=float(abs(med["ratio"].to_numpy() - 1).max()),
        november_splits=splits,
        previous_frozen_prices_sha256=sha(frozen_file),
        native_bars_sha256=sha(bars),
        share_unit_note="Restored pre-split raw trading units for newly observed Nov splits over the historical slice before enabling native as-of split adjustment; ratios, relative volumes, and prior closes are continuous across the split after adjustment.",
        corporate_actions_sha256=sha(ap),
        downloaded_sources=[s for _, _, s in results],
    )
    (target / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf8")
    print({k: v for k, v in audit.items() if k != "downloaded_sources"}, flush=True)


if __name__ == "__main__":
    main()
