"""Audit the portable SEC evidence archive offline using the native document reader."""

import csv
import gzip
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from financial_strategy.data.providers import LocalEvidenceProvider  # noqa: E402
from scripts.build_expanded_data import classify_company_event  # noqa: E402


def sha(data):
    return hashlib.sha256(data).hexdigest()


def csv_rows(name):
    with (HERE / name).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify():
    report = json.loads((HERE / "manifest.json").read_bytes())
    for name, checksum in report["method_inputs"].items():
        assert sha((HERE / name).read_bytes()) == checksum, name
    source = HERE / "evidence.jsonl"
    assert sha(source.read_bytes()) == report["normalized_content_sha256"]
    material = LocalEvidenceProvider(source, source).company_evidence()
    registry = {r["evidence_id"]: r for r in csv_rows("document_audit.csv")}
    companies = {s["cik"]: s for s in csv_rows("issuer_coverage.csv")}
    quarter = {r["accessionNumber"]: r for r in csv_rows("quarter_check.csv")}
    selected = {a for a, r in quarter.items() if r["in_utc_window"] == "True"}
    expected = {}
    for file in (HERE / "filing_directories").glob("*.json"):
        assert file.stem in selected
        listing = json.loads(file.read_bytes())
        acc = quarter[file.stem]
        accession_id = file.stem.replace("-", "")
        base = f"https://www.sec.gov/Archives/edgar/data/{int(acc['cik'])}/{accession_id}"
        assert listing["url"] == base + "/index.json"
        assert listing["files"][0] == acc["primaryDocument"]
        for i, filename in enumerate(listing["files"]):
            suffix = "primary" if i == 0 else f"exhibit_{i}"
            key = f"sec_{acc['symbol']}_{accession_id}_{suffix}"
            expected[key] = (acc, i, base + "/" + filename)
    assert len(expected) == len(material) == len(registry) == report["documents"]
    assert set(expected) == set(registry) == {r.evidence_id for r in material}
    assert {r.accession_number for r in material} == selected
    for row in material:
        receipt = registry[row.evidence_id]
        event, i, url = expected[row.evidence_id]
        text = row.document_text
        assert text and row.excerpt == text[:1000]
        assert row.title.endswith("primary filing" if i == 0 else "EX-99 exhibit")
        assert row.content_path == f"documents/{row.evidence_id}.txt"
        content = (HERE / row.content_path).read_bytes()
        assert row.content_hash == row.document_content_hash == receipt["sha256"] == sha(content)
        assert int(receipt["bytes"]) == len(content) and len(row.chunks) == int(receipt["chunks"])
        assert str(row.source_url) == url == receipt["source_url"]
        assert row.exhibit_type == (None if i == 0 else "EX-99")
        assert row.source_type == ("sec_filing" if i == 0 else "company_release")
        assert row.symbol == companies[event["cik"]]["symbol"] == event["symbol"]
        assert row.filing_form == event["form"] and row.scope == "company"
        assert row.source_name == "SEC EDGAR submissions" and row.schema_version == 1
        accepted = datetime.fromisoformat(event["acceptanceDateTime"].replace("Z", "+00:00"))
        assert row.available_at == row.published_at == row.event_time == row.first_seen_at == accepted
        assert row.timestamp_confidence == "high" and row.event_status == "released_before_cutoff"
        assert row.event_types == list(classify_company_event(
            title=row.title, text=text, filing_form=row.filing_form).event_types)
        for j, chunk in enumerate(row.chunks):
            start = 3600 * j
            assert chunk.chunk_id == f"{row.evidence_id}_chunk_{j:04}"
            assert (chunk.start_char, chunk.end_char) == (start, min(len(text), start + 4000))
        assert row.chunks[-1].end_char == len(text)
    assert len(companies) == 100 and len(quarter) == report["index_entries"]
    assert len(selected) == report["proper_utc_filings"]
    assert Counter(r.filing_form for r in material if r.exhibit_type is None) == report["forms"]
    assert Counter(r["acquisition"] for r in registry.values()) == report["acquisition"]
    assert len(list((HERE / "documents").glob("*.txt"))) == len(material)
    for day in csv_rows("decision_windows.csv"):
        start, end = map(datetime.fromisoformat, [day["window_start_utc"], day["cutoff_utc"]])
        group = [r for r in material if start <= r.available_at <= end]
        assert (len(group), len({r.accession_number for r in group}), len({r.symbol for r in group})) == (
            int(day["documents"]), int(day["filings"]), int(day["issuers"]))
    # Reparse the independent SEC quarter snapshot when available.
    quarter_pack = HERE / "quarter_master.idx.gz"
    master = gzip.decompress(quarter_pack.read_bytes())
    assert sha(master) == report["master_sha256"]
    official = {}
    for line in master.decode("latin1").splitlines():
        v = line.split("|")
        if len(v) != 5 or not v[0].isdigit():
            continue
        cik = v[0].zfill(10)
        if cik in companies and v[2] in {"8-K","10-K","10-Q"} and "2026-10-26" <= v[3] <= "2026-12-01":
            official[Path(v[4]).stem] = (cik, v[2], v[3])
    assert official == {a: (r["cik"], r["form"], r["filingDate"]) for a,r in quarter.items()}
    print(f"Passed {len(companies)} issuers, {len(official)} quarter entries, {len(selected)} filings, "
          f"{len(material)} documents, {sum(len(r.chunks) for r in material)} chunks, "
          f"{report['daily_lookback_sessions']} decision windows")


if __name__ == "__main__":
    verify()
