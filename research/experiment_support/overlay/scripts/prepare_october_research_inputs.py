"""Recover October 2026 B0 from frozen data; optionally import Rosina's original B."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from datetime import date, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import polars as pl
from october_portfolio_study import month_sessions
from run_llm_portfolio_rebalance import FORECAST_CONFIG, earnings_sessions, research_cutoff

from financial_strategy.adaptive.config import load_adaptive_config
from financial_strategy.adaptive.data import compute_range_features
from financial_strategy.adaptive.research_v2 import history_baselines
from financial_strategy.data.calendar import TradingCalendar
from financial_strategy.data.earnings import scale_for_earnings
from financial_strategy.data.gateway import PointInTimeGateway
from financial_strategy.data.providers import LocalMarketDataProvider, LocalUniverseProvider
from financial_strategy.schemas import EvidenceRecord
from financial_strategy.task.validator import validate_and_freeze_task

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "research_runs/october_22/forecast_inputs"
HEADER = [
    "target_session",
    "symbol",
    "baseline_range",
    "baseline_rank",
    "predicted_range",
    "range_rank",
]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(symbol: str) -> str:
    return symbol.upper().replace(".", "-")


class BaselineEvidence:
    """The baseline needs company record metadata and verified Item 2.02 text only."""

    def __init__(self, path, first, last):
        self.root = path.parent.resolve()
        self.records = []
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                raw = json.loads(line)
                available = datetime.fromisoformat(raw["available_at"].replace("Z", "+00:00"))
                if first <= available <= last:
                    self.records.append(EvidenceRecord.model_validate(raw))

    def company_evidence(self):
        return self.records

    def macro_evidence(self):
        return []

    def filing(self, record):
        if record.content_path is None:
            return None
        path = (self.root / record.content_path).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Filing outside the frozen archive")
        text = path.read_text(encoding="utf-8")
        if hashlib.sha256(text.encode()).hexdigest() != record.content_hash:
            raise ValueError(f"Invalid filing hash: {record.evidence_id}")
        return text


def csv_data(rows, columns):
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    return buffer.getvalue().encode()


def publish(output, name, data):
    target = output / name
    temporary = output / f".{name}.{uuid4().hex}.tmp"
    temporary.write_bytes(data)
    temporary.replace(target)
    return hashlib.sha256(data).hexdigest()


def archived_predictions(report_path, sessions, calendar):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    result = {}
    for previous, row in report["forecast_metadata"].items():
        target = date.fromisoformat(row["target_session"])
        if target not in sessions or target in result:
            raise ValueError(f"Unexpected/duplicate date in original report: {target}")
        if date.fromisoformat(previous) != calendar.previous_session(target):
            raise ValueError(f"Invalid prior session in report: {previous}")
        if datetime.fromisoformat(row["decision_cutoff"]) != research_cutoff(calendar, target):
            raise ValueError(f"Invalid stored cutoff: {target}")
        # The first rebalance implementation stored only predicted_ranges.
        result[target] = {
            key: {canonical(symbol): float(v) for symbol, v in row[key].items()}
            for key in ("baseline_ranges", "predicted_ranges")
            if key in row
        }
    if set(result) != set(sessions):
        raise ValueError("The original report must contain every October trading session")
    return result


def sorted_rank(values):
    return {s: rank for rank, s in enumerate(sorted(values, key=lambda s: (-values[s], s)), 1)}


def prepare(output: Path, original_report: Path | None = None, *, month="2026-10"):
    config = load_adaptive_config(FORECAST_CONFIG)
    calendar = TradingCalendar(config.calendar["name"])
    sessions = month_sessions(calendar, month)
    if not sessions or config.adaptive.baseline_method != "mean20":
        raise ValueError("Unexpected calendar or baseline configuration")
    triggered = earnings_sessions(calendar, sessions)
    universe_provider = LocalUniverseProvider(config.data.universe, config.data.sector_exposures)
    universe = universe_provider.universe()
    sectors = universe_provider.sector_exposures()
    entities = {s["symbol"]: s["permanent_entity_id"] for s in universe["securities"]}
    evidence = BaselineEvidence(
        config.data.company_evidence,
        research_cutoff(calendar, sessions[0]) - timedelta(days=config.task.news_lookback_days),
        research_cutoff(calendar, sessions[-1]),
    )
    market = LocalMarketDataProvider(config.data.market_bars, config.data.corporate_actions)
    gateway = PointInTimeGateway(market, evidence, calendar, config.data.input_adjustment_policy)
    original = archived_predictions(original_report, sessions, calendar) if original_report else {}
    rows, known, full, details = [], [], [], {}
    for day in sessions:
        cutoff = research_cutoff(calendar, day)
        task_config = config.task.model_copy(
            update={"target_session": day, "decision_cutoff": cutoff}
        )
        task, exposures, _ = validate_and_freeze_task(
            config.model_copy(update={"task": task_config}), calendar, universe, sectors
        )
        snapshot = gateway.freeze_inputs(task, exposures)
        bars = snapshot.bars.filter(pl.col("symbol").is_in(list(entities)))
        if any(
            entities[s] != e
            for s, e in bars.select("symbol", "permanent_entity_id").unique().iter_rows()
        ):
            raise ValueError(f"Unexpected market security: {day}")
        expected = calendar.completed_sessions_before(cutoff, 21)
        features, rejected = compute_range_features(
            bars, expected, symbol_sectors={s.symbol: s.sector for s in exposures}
        )
        if rejected or set(features) != set(entities) or len(features) != 100:
            raise ValueError(f"Incomplete eligible stock universe: {day}, {rejected}")
        previous = calendar.previous_session(day)
        base, changes = scale_for_earnings(
            history_baselines(features, bars, config.adaptive.baseline_method, config.ranking),
            snapshot.company_evidence,
            calendar.session_close(previous),
            cutoff,
            config.adaptive.earnings_multipliers,
            evidence.filing,
        )
        latest = bars["available_at"].max()
        if latest > cutoff or bars["session"].max() != previous:
            raise ValueError(f"Unexpected market-data time: {day}")
        base = {canonical(s): v for s, v in base.items()}
        ranks = sorted_rank(base)
        for s in sorted(base, key=ranks.get):
            row = [day.isoformat(), s, base[s], ranks[s]]
            rows.append(row)
            if day not in triggered:
                known.append(row + [base[s], ranks[s]])
        if original:
            native = original[day]
            final = native["predicted_ranges"]
            if native.get("baseline_ranges", base) != base or set(final) != set(base):
                raise ValueError(f"Original report baseline or coverage differs: {day}")
            if any(not math.isfinite(v) or v < 0 for v in final.values()):
                raise ValueError(f"Invalid original B: {day}")
            if day not in triggered and final != base:
                raise ValueError(f"Reported B differs on a baseline-only date: {day}")
            final_ranks = sorted_rank(final)
            full.extend(
                [day.isoformat(), s, base[s], ranks[s], final[s], final_ranks[s]]
                for s in sorted(final, key=final_ranks.get)
            )
        details[day.isoformat()] = {
            "cutoff": cutoff.isoformat(),
            "last_market_session": previous.isoformat(),
            "latest_eligible_bar_availability": latest.isoformat(),
            "stocks": len(base),
            "original_research_triggered": day in triggered,
            "earnings_adjustments": changes,
        }

    output.mkdir(parents=True, exist_ok=True)
    hashes = {"b0.csv": publish(output, "b0.csv", csv_data(rows, HEADER[:4]))}
    hashes["known_original_forecasts.csv"] = publish(
        output, "known_original_forecasts.csv", csv_data(known, HEADER)
    )
    if original:
        hashes["forecasts.csv"] = publish(output, "forecasts.csv", csv_data(full, HEADER))
    inputs = [
        FORECAST_CONFIG,
        config.data.universe,
        config.data.market_bars,
        config.data.corporate_actions,
        config.data.company_evidence,
        config.data.company_evidence.parent / "earnings_events.json",
    ]
    manifest = {
        "study_month": month,
        "reference_commit": "1efcd2f8ae29db8de0c0e341736fd3be6b3dff8d",
        "model_id_in_branch": config.agents.model,
        "reference_worker_wire": "single_action_grounded_v4",
        "paid_calls": 0,
        "source_sha256": {str(p.resolve().relative_to(ROOT).as_posix()): digest(p) for p in inputs},
        "result_sha256": hashes,
        "original_report_sha256": digest(original_report) if original_report else None,
        "baseline_rows": len(rows),
        "known_nonresearch_B_rows": len(known),
        "archived_B_rows_imported": len(full),
        "report_days_with_stored_baseline_verified": sum(
            "baseline_ranges" in native for native in original.values()
        ),
        "research_sessions": len(triggered),
        "universe_as_of": universe["as_of"],
        "dates": details,
    }
    publish(output, "manifest.json", (json.dumps(manifest, indent=2) + "\n").encode())
    print(
        f"{len(rows)} B0 rows, {len(known)} original nonresearch B rows, "
        f"{len(triggered)} research sessions."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--original-report", type=Path)
    parser.add_argument("--study-month", default="2026-10", help="Calendar month, YYYY-MM")
    args = parser.parse_args()
    destination = args.output.resolve()
    report_path = args.original_report.resolve() if args.original_report else None
    os.chdir(ROOT)
    if args.study_month != "2026-10" and destination == OUTPUT:
        parser.error("Specify a month-specific output outside the October archive")
    prepare(destination, report_path, month=args.study_month)
