"""Score saved research forecasts against the 20-session baseline. No model calls.

Each completed ``runs/adaptive_*`` directory holds ``range_predictions.json`` with the
research forecast and the baseline it started from. This compares both with the
realized (high - low) / low of the target session. When several completed runs share a
target session, the most recently published one is used.
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import polars as pl

from financial_strategy.portfolio.paired import forecast_scores, skill_summary

ROOT = Path(__file__).resolve().parents[1]
BARS = ROOT / "data/2023-11-01_2026-10-30/market/sp500_ranges.parquet"


def latest_runs(runs: Path) -> dict[date, Path]:
    chosen: dict[date, tuple[str, Path]] = {}
    for run in runs.glob("adaptive_*"):
        status = run / "status.json"
        predictions = run / "range_predictions.json"
        if not (status.is_file() and predictions.is_file()):
            continue
        published = json.loads(status.read_text())
        if published.get("status") != "completed":
            continue
        task = json.loads((run / "task.json").read_text())
        target = date.fromisoformat(str(task["target_session"])[:10])
        stamp = str(published.get("published_at", ""))
        if target not in chosen or stamp > chosen[target][0]:
            chosen[target] = (stamp, run)
    return {target: run for target, (_, run) in sorted(chosen.items())}


def realized_ranges(sessions: list[date]) -> dict[date, dict[str, float]]:
    frame = (
        pl.read_parquet(BARS)
        .filter(pl.col("session").is_in(sessions))
        .with_columns(
            symbol=pl.col("symbol").str.to_uppercase().str.replace_all(r"\.", "-"),
            realized=(pl.col("high") - pl.col("low")) / pl.col("low"),
        )
    )
    out: dict[date, dict[str, float]] = {}
    for row in frame.select("session", "symbol", "realized").iter_rows():
        out.setdefault(row[0], {})[row[1]] = row[2]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--start", type=date.fromisoformat)
    parser.add_argument("--end", type=date.fromisoformat)
    args = parser.parse_args()
    runs = {
        target: run
        for target, run in latest_runs(args.runs).items()
        if (args.start is None or target >= args.start)
        and (args.end is None or target <= args.end)
    }
    if not runs:
        parser.error("No completed research runs in that window")
    realized = realized_ranges(list(runs))
    days = {}
    for target, run in runs.items():
        forecasts = json.loads((run / "range_predictions.json").read_text())
        predicted = {
            item["symbol"].upper().replace(".", "-"): item["predicted_range"]
            for item in forecasts
        }
        baseline = {
            item["symbol"].upper().replace(".", "-"): item["baseline_range"]
            for item in forecasts
        }
        changed = sum(
            abs(predicted[s] - baseline[s]) > 1e-12 for s in predicted if s in baseline
        )
        score = forecast_scores(predicted, baseline, realized.get(target, {}))
        score["changed_forecasts"] = changed
        score["run_id"] = run.name
        days[str(target)] = score
    print(json.dumps({"summary": skill_summary(days), "by_session": days}, indent=2))


if __name__ == "__main__":
    main()
