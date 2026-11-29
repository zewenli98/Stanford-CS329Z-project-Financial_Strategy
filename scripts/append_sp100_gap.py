"""Add the five S&P 100 names missing from the frozen research archive.

Prices and filings come from the same public sources as the rest of the
snapshot: Yahoo Finance daily bars, and SEC EDGAR 8-K, 10-K, and 10-Q files.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import httpx
import polars as pl

from financial_strategy.data.calendar import TradingCalendar
from financial_strategy.data.company_events import classify_company_event
from scripts.build_expanded_data import (
    DEFAULT_SEC_USER_AGENT,
    download_market,
    fetch_sec_evidence,
    materialize_market,
)

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/2023-11-01_2026-10-30"
SECTORS = {
    "BNY": ("banks", "Bank of New York Mellon"),
    "COF": ("banks", "Capital One"),
    "GD": ("industrial", "General Dynamics"),
    "GEV": ("industrial", "GE Vernova"),
    "SNDK": ("technology", "Sandisk"),
}
CONFIG = {
    "snapshot_id": "2023-11-01_2026-10-30",
    "download_start": "2023-07-01",
    "evaluation_start": "2023-11-01",
    "evaluation_end": "2026-10-30",
    "market_source": {"chunk_size": 5},
    "company_source": {
        "forms": ["8-K", "10-K", "10-Q"],
        "max_requests_per_second": 5,
    },
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tickers(client: httpx.Client) -> dict[str, dict]:
    response = client.get("https://www.sec.gov/files/company_tickers.json")
    response.raise_for_status()
    found = {}
    for item in response.json().values():
        ticker = str(item["ticker"]).upper()
        if ticker in SECTORS:
            found[ticker] = item
    missing = sorted(set(SECTORS) - set(found))
    if missing:
        raise RuntimeError(f"SEC ticker file has no CIK for {missing}")
    return found


def _securities(tickers: dict[str, dict]) -> list[dict]:
    rows = []
    for symbol, (sector, company_name) in SECTORS.items():
        item = tickers[symbol]
        cik = f"{int(item['cik_str']):010d}"
        rows.append(
            {
                "symbol": symbol,
                "yahoo_symbol": symbol,
                "company_name": company_name,
                "cik": cik,
                "permanent_entity_id": f"sec_cik_{cik}",
                "sector": sector,
            }
        )
    return rows


def _cast_bars(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.with_columns(
        pl.col("session").cast(pl.Date),
        pl.col("open", "high", "low", "close", "volume").cast(pl.Float64),
        pl.col("bar_start", "bar_end", "available_at").cast(
            pl.Datetime(time_unit="us", time_zone="UTC")
        ),
    )


def _append_audit(records) -> None:
    path = DATASET / "company/event_classification_audit.json"
    audit = json.loads(path.read_text())
    type_counts = Counter(audit["event_types_counts"])
    rule_counts = Counter(audit["rule_match_counts"])
    coverage = audit["symbol_coverage"]
    classified = 0
    unclassified = 0
    multi_label = 0
    for item in records:
        types = list(item.event_types)
        if len(types) > 1:
            multi_label += 1
        if types:
            classified += 1
            coverage.setdefault(item.symbol, {})
            coverage[item.symbol]["classified"] = (
                coverage[item.symbol].get("classified", 0) + 1
            )
        else:
            unclassified += 1
            coverage.setdefault(item.symbol, {})
            coverage[item.symbol]["unclassified"] = (
                coverage[item.symbol].get("unclassified", 0) + 1
            )
        type_counts.update(types)
        document = DATASET / "company" / item.content_path
        rules = classify_company_event(
            title=item.title,
            text=document.read_text(),
            filing_form=item.filing_form,
        ).matched_rules
        rule_counts.update(rules)
    audit["record_count"] += len(records)
    audit["classified_record_count"] += classified
    audit["unclassified_record_count"] = audit.get("unclassified_record_count", 0) + unclassified
    audit["multi_label_record_count"] += multi_label
    audit["event_types_counts"] = dict(sorted(type_counts.items()))
    audit["rule_match_counts"] = dict(sorted(rule_counts.items()))
    audit["symbol_coverage"] = {
        symbol: dict(sorted(counts.items()))
        for symbol, counts in sorted(coverage.items())
    }
    path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    manifest_path = DATASET / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    taxonomy = manifest["company_event_taxonomy"]
    taxonomy["classified_record_count"] = audit["classified_record_count"]
    taxonomy["unclassified_record_count"] = audit["unclassified_record_count"]
    taxonomy["multi_label_record_count"] = audit["multi_label_record_count"]
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


def _refresh_hashes(paths: list[str]) -> None:
    manifest_path = DATASET / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for relative in paths:
        manifest["file_sha256"][relative] = _sha256(DATASET / relative)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    universe_path = DATASET / "universe/symbols.json"
    universe = json.loads(universe_path.read_text())
    present = {item["symbol"] for item in universe["securities"]}
    wanted = [symbol for symbol in SECTORS if symbol not in present]
    if not wanted:
        print("already present:", " ".join(SECTORS))
        return
    user_agent = os.environ.get("SEC_USER_AGENT", DEFAULT_SEC_USER_AGENT)
    headers = {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}
    with httpx.Client(headers=headers, timeout=90, follow_redirects=True) as client:
        securities = [row for row in _securities(_tickers(client)) if row["symbol"] in wanted]
        print("resolved", ", ".join(f"{row['symbol']} {row['cik']}" for row in securities))
        frames = download_market(CONFIG, securities)
        missing_prices = sorted(set(wanted) - set(frames))
        if missing_prices:
            raise RuntimeError(f"Yahoo returned no bars for {missing_prices}")
        calendar = TradingCalendar()
        bars, actions = materialize_market(CONFIG, securities, frames, calendar)
        retrieved_at = datetime.now(UTC)
        evidence, documents = fetch_sec_evidence(
            CONFIG, securities, client, retrieved_at
        )
    if bars.height == 0 or not evidence:
        raise RuntimeError("download produced no bars or no filings")
    for security in securities:
        symbol = security["symbol"]
        span = bars.filter(pl.col("symbol") == symbol)
        print(
            f"{symbol} bars {span.height} "
            f"{span['session'].min()}..{span['session'].max()} "
            f"filings {sum(item.symbol == symbol for item in evidence)}"
        )
    existing = pl.read_parquet(DATASET / "market/daily_bars.parquet")
    added = _cast_bars(bars)
    combined = pl.concat([existing, added], how="vertical").unique(
        subset=["symbol", "session"], keep="first"
    ).sort(["session", "symbol"])
    combined.write_parquet(DATASET / "market/daily_bars.parquet")
    if actions:
        action_path = DATASET / "market/corporate_actions.jsonl"
        with action_path.open("a") as handle:
            for action in actions:
                handle.write(action.model_dump_json() + "\n")
    document_root = DATASET / "company"
    for relative, text in documents.items():
        path = document_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    evidence_path = DATASET / "company/evidence.jsonl"
    with evidence_path.open("a") as handle:
        for item in evidence:
            payload = item.model_dump(mode="json", exclude={"document_text", "event_type"})
            handle.write(json.dumps(payload, sort_keys=True) + "\n")
    for security in securities:
        universe["securities"].append(
            {
                "cik": security["cik"],
                "company_name": security["company_name"],
                "country": "US",
                "permanent_entity_id": security["permanent_entity_id"],
                "sector": security["sector"],
                "security_type": "common_stock",
                "session_profile": "us_regular",
                "symbol": security["symbol"],
                "venue": "US",
            }
        )
    universe["securities"].sort(key=lambda item: item["symbol"])
    universe_path.write_text(json.dumps(universe, indent=2) + "\n")
    _append_audit(evidence)
    _refresh_hashes(
        [
            "universe/symbols.json",
            "market/daily_bars.parquet",
            "market/corporate_actions.jsonl",
            "company/evidence.jsonl",
            "company/event_classification_audit.json",
        ]
    )
    print(f"added {len(securities)} symbols, {added.height} bars, {len(evidence)} filings")


if __name__ == "__main__":
    main()
