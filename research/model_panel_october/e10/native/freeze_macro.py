"""Assemble unmodified historical macro inputs with verified November extensions."""

import gzip
import hashlib
import json
import re
import shutil
import sys
from collections import Counter
from datetime import date, datetime

from prepare_inputs import ARCH, HERE, ROOT, sha, write

PUBLIC = HERE / "macro/sources"
OUT = HERE / "macro"
ARCHIVES = ARCH / "research_runs/native_guided/source/macro"
PNC = "https://www.pnc.com/content/dam/es/pnc-com/pdf/aboutpnc/EconomicReports/neoandrounduparchives/PNC_Economics_Research_Weekly_Economic_Roundup_02_November_2026.pdf"
BLS_JOBS = "https://www.bls.gov/news.release/archives/empsit_11062026.htm"
BLS_CPI = "https://www.bls.gov/news.release/archives/cpi_11102026.htm"


def cached(name):
    info = json.loads((PUBLIC / (name + ".json")).read_bytes())
    data = gzip.decompress((PUBLIC / (name + ".gz")).read_bytes())
    assert hashlib.sha256(data).hexdigest() == info["sha256"]
    return info, data


def employment():
    sys.path.insert(0, str(ROOT / "scripts"))
    import backfill_macro_history as orig
    from financial_strategy.schemas import MacroEvidenceRecord

    dst = OUT / "documents"
    dst.mkdir(parents=True, exist_ok=True)
    info, raw = cached("nasdaq_jobs_next")
    jobs = [r for r in json.loads(raw)["data"]["rows"] if r["country"] == "United States"]
    release = date(2026, 11, 6)
    records = []
    for event, actual, consensus in [("nonfarm_payrolls", 165.0, 65.0), ("unemployment", 4.1, 4.2)]:
        rows = orig._match_rows(jobs, event)
        assert len(rows) == 1
        row = {**rows[0], "_calendar_query_date": "2026-11-07"}
        path = f"documents/{event}_{release.isoformat()}.json"
        doc = json.dumps(row, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        (OUT / path).write_text(doc, encoding="utf8")
        record = orig._record(
            release=release,
            event_type=event,
            row=row,
            official_url=BLS_JOBS,
            retrieved_at=datetime.fromisoformat(info["retrieved"]),
            document_path=path,
            calendar_source_name="Nasdaq Economic Calendar",
            calendar_source_url=info["url"],
            source_type="official_date_with_reconstructed_consensus",
        )
        assert record["actual"] == actual and record["consensus"] == consensus
        assert record["timestamp_confidence"] == "low"
        record["document_content_hash"] = hashlib.sha256(doc.encode()).hexdigest()
        records.append(
            MacroEvidenceRecord.model_validate(record).model_dump(
                mode="json", exclude={"document_text"}
            )
        )
    _, nasdaq = cached("nasdaq_cpi_next")
    cpi = [r for r in json.loads(nasdaq)["data"]["rows"] if r["country"] == "United States"]
    _, tv = cached("tradingview_cpi")
    assert not orig._match_rows(cpi, "cpi_yoy")
    assert not orig._match_tradingview_rows(json.loads(tv)["result"], "cpi_yoy")
    _, fed = cached("fed_calendar")
    statement_dates = re.findall(rb"monetary(2026[0-9]{4})a\.htm", fed)
    assert b"20261028" in statement_dates and not any(
        v.startswith(b"202611") for v in statement_dates
    )
    evidence = dict(
        source_first_release=BLS_JOBS,
        reference_period="October 2026",
        available_at="2026-11-06T13:30:00Z",
        first_release_values={"payroll_thousands": 165, "unemployment_percent": 4.1},
        pre_release_consensus={"payroll_thousands": 65, "unemployment_percent": 4.2},
        contemporaneous_corroboration=PNC,
        publication_date="2026-11-02",
        page=4,
        note="PNC/Bloomberg consensus table available four calendar days before release independently matches both Nasdaq consensus values. The original low-confidence tag is retained.",
        missing_cpi_yoy=dict(
            date="2026-11-10",
            source=BLS_CPI,
            reason="The original BLS release's Table A has a dash for the twelve-month All items result: no October 2025 all-items index was collected during the lapse in government appropriations. The annual observation is absent from the Nasdaq and TradingView matches. The original builder skips an unmatched release.",
        ),
        fomc=dict(
            source=cached("fed_calendar")[0]["url"],
            decisions_in_november=0,
            note="October 27–28 and December 8–9 meetings surround the target month. The original statement and decision policy excludes meeting minutes.",
        ),
        source_hashes={
            k: cached(k)[0]["sha256"]
            for k in ("nasdaq_jobs_next", "nasdaq_cpi_next", "tradingview_cpi", "fed_calendar")
        },
    )
    write(OUT / "employment_release_audit.json", evidence)
    (OUT / "employment_records.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf8"
    )
    return records


def assemble():
    from financial_strategy.data.providers import LocalEvidenceProvider
    from financial_strategy.schemas import MacroEvidenceRecord

    new = employment()
    daily = HERE / "macro_daily/records.jsonl"
    if not daily.is_file():
        print(
            "Two employment records verified. Waiting for per-observation dated Treasury/VIX records."
        )
        return
    import csv

    decisions = list(csv.DictReader((HERE / "macro_daily/decision_receipts.csv").open()))
    assert len(decisions) == 33
    rows = [
        r
        for l in daily.read_bytes().splitlines()
        if (r := json.loads(l))["event_time"][:10] > "2026-10-30"
    ]
    assert len(rows) == 58 and all(r["event_time"][:10] != "2026-11-26" for r in rows)
    for r in rows:
        assert r["event_type"] in ("dgs2", "dgs10", "vixcls")
        MacroEvidenceRecord.model_validate(r)
    old = [json.loads(l) for l in (ARCHIVES / "events.jsonl").read_bytes().splitlines()]
    assert sha(ARCHIVES / "events.jsonl") == sha(
        ARCH / "data/2023-11-01_2026-10-30/macro/events.jsonl"
    )
    for doc in (ARCHIVES / "documents").iterdir():
        if doc.is_file():
            shutil.copyfile(doc, OUT / "documents" / doc.name)
    merged = sorted(old + new + rows, key=lambda r: (r["available_at"], r["evidence_id"]))
    assert len({r["evidence_id"] for r in merged}) == len(merged)
    dest = OUT / "events.jsonl"
    dest.write_text(
        "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in merged),
        encoding="utf8",
    )
    provider = LocalEvidenceProvider(HERE / "sec/evidence.jsonl", dest)
    assert len(provider.macro_evidence()) == len(merged)
    write(
        OUT / "audit.json",
        dict(
            total=len(merged),
            retained_original=len(old),
            added_employment=len(new),
            added_daily=dict(Counter(r["event_type"] for r in rows)),
            events_sha256=sha(dest),
            source_original_sha256=sha(ARCHIVES / "events.jsonl"),
            source_daily_sha256=sha(daily),
        ),
    )
    print("Macro archive validates with", len(merged), "records.", flush=True)


if __name__ == "__main__":
    assemble()
