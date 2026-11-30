"""Label earnings dates for the S&P 100 and check which session they move. No model calls.

Writes ``company/earnings_events.json`` and prints how the realized range on the
session before, on, and after the impact session compares with the 20-session mean.
"""

from __future__ import annotations

import argparse
import json
import statistics
from datetime import date
from pathlib import Path

import polars as pl

from financial_strategy.data.earnings import earnings_events

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "data/2023-11-01_2026-10-30"


def range_ratios(bars: pl.DataFrame) -> dict[tuple[str, object], float]:
    """Realized range divided by the mean of the 20 prior sessions."""

    frame = (
        bars.with_columns(
            symbol=pl.col("symbol").str.to_uppercase().str.replace_all(r"\.", "-"),
            realized=(pl.col("high") - pl.col("low")) / pl.col("low"),
        )
        .sort("symbol", "session")
        .with_columns(
            mean20=pl.col("realized").shift(1).rolling_mean(20).over("symbol"),
        )
        .drop_nulls("mean20")
        .filter(pl.col("mean20") > 0)
    )
    return {
        (symbol, session): realized / mean20
        for symbol, session, realized, mean20 in frame.select(
            "symbol", "session", "realized", "mean20"
        ).iter_rows()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    args = parser.parse_args()
    bars = pl.read_parquet(args.snapshot / "market/sp500_ranges.parquet")
    sessions = sorted(bars["session"].unique().to_list())
    universe = json.loads((args.snapshot / "universe/sp100_symbols.json").read_text())
    symbols = [item["symbol"] for item in universe["securities"]]
    events = earnings_events(args.snapshot / "company/evidence.jsonl", sessions, symbols)
    out = args.snapshot / "company/earnings_events.json"
    out.write_text(json.dumps(events, indent=2) + "\n")

    ratios = range_ratios(bars)
    index = {session: i for i, session in enumerate(sessions)}
    report: dict[str, dict] = {}
    for kind in ("before_open", "during_market", "after_close"):
        offsets: dict[str, list[float]] = {"day_before": [], "impact": [], "day_after": []}
        for event in events:
            if event["timing"] != kind or not event["regular"] or not event["impact_session"]:
                continue
            i = index[date.fromisoformat(event["impact_session"])]
            for name, step in (("day_before", -1), ("impact", 0), ("day_after", 1)):
                if 0 <= i + step < len(sessions):
                    ratio = ratios.get((event["symbol"], sessions[i + step]))
                    if ratio is not None:
                        offsets[name].append(ratio)
        report[kind] = {
            name: {"events": len(values), "median_ratio": round(statistics.median(values), 3)}
            for name, values in offsets.items()
            if values
        }
    covered = {event["symbol"] for event in events}
    print(
        json.dumps(
            {
                "output": str(out.relative_to(ROOT)),
                "events": len(events),
                "regular_events": sum(event["regular"] for event in events),
                "symbols_covered": len(covered),
                "symbols_missing": sorted(
                    {s.upper().replace(".", "-") for s in symbols} - covered
                ),
                "realized_over_mean20": report,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
