"""Generate native daily macro cards with observation and publication clocks audited separately."""

import csv
import hashlib
import io
import json
import re
import sys
import zipfile
from collections import Counter
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from scripts import append_fred_daily_macro_events as native
from financial_strategy.data.calendar import TradingCalendar
from financial_strategy.schemas import MacroEvidenceRecord


def table(file):
    with file.open(encoding="utf8",newline="") as stream:
        return list(csv.DictReader(stream))


def out(name,rows):
    with (HERE/name).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)


def stamp(text):
    return datetime.fromisoformat(text.replace("Z","+00:00"))


def z(dt):
    return dt.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00","Z")


def main():
    bounds={}
    receipts=[]
    mismatches=[]
    excluded=[]
    zip_hashes={}
    cal=TradingCalendar()
    snapshots=table(HERE/"first_seen.csv")+table(HERE/"treasury_first_seen.csv")
    folder=HERE/"observations"
    folder.mkdir(exist_ok=True)
    official=HERE.parent/"alfred_export"
    archive_creation=[]
    for spec in native.SERIES:
        series=spec["column"]
        path=official/(series+".zip")
        zip_hashes[series]=hashlib.sha256(path.read_bytes()).hexdigest()
        with zipfile.ZipFile(path) as f:
            header=f.read("README.txt").decode("utf8")
            creation=re.search(r"File Created: (\d{4}-\d{2}-\d{2} \d{1,2}:\d{2} [AP]M) CST",header)
            assert creation
            archive_creation.append(datetime.strptime(creation[1],"%Y-%m-%d %I:%M %p").replace(
                tzinfo=ZoneInfo("America/Chicago")))
            name=next(n for n in f.namelist() if n.endswith(".csv"))
            rows=list(csv.DictReader(io.TextIOWrapper(f.open(name),encoding="utf8")))
        source_url=f"https://alfred.stlouisfed.org/series?seid={series}"
        eligible=[]
        for row in rows:
            d=date.fromisoformat(row["observation_date"])
            if d<date(2026,10,15): continue
            printed=[(datetime.strptime(k[len(series)+1:],"%Y%m%d").date(),v)
                     for k,v in row.items() if k!="observation_date" and v.strip() not in {"",".","NA"}]
            if not printed:
                excluded.append(dict(series=series,observation_date=d.isoformat(),reason="no printed value",
                                     first_vintage="",value=""))
                continue
            first,v=printed[0]
            assert len({Decimal(x) for _,x in printed})==1
            if not cal.is_session(d) or first<d:
                excluded.append(dict(series=series,observation_date=d.isoformat(),
                                     reason="non-XNYS trading day" if not cal.is_session(d) else "vintage predates observation",
                                     first_vintage=first.isoformat(),value=v))
                continue
            if not "2026-10-15"<=d.isoformat()<="2026-11-30": continue
            close=native.as_utc(d,spec["close"])
            # ALFRED dates have day resolution. Use the following Pacific midnight as a
            # conservative U.S. day-end bound, preserving the NY close as a separate lower gate.
            upper=datetime.combine(first+timedelta(days=1),time(),tzinfo=ZoneInfo("America/Los_Angeles"))
            candidates=[(upper,"end of ALFRED vintage day, Pacific bound",source_url)]
            for check in snapshots:
                if check["series"]!=series or check["date"]!=d.isoformat(): continue
                if Decimal(check["value"])!=Decimal(v):
                    mismatches.append(dict(series=series,date=d.isoformat(),alfred=v,external=check["value"],
                                           commit=check["first_observed_commit"]))
                    continue
                is_treasury=check.get("source")=="U.S. Treasury"
                repo="buzzkillb/yieldwatch.io" if is_treasury else "zifanzhou1024/market-weather-map"
                run=check["run"]
                url=run if run.startswith("https:") else f"https://github.com/{repo}/actions/runs/{run}"
                # Enforce a same-date market-close floor even on an anomalous upstream timestamp.
                # A Treasury publication can precede the native 16:00 rate proxy. Verify the
                # observation day, retain the receipt, and apply the close gate below.
                if stamp(check["observed_by"]).astimezone(native.NEW_YORK).date()>=d:
                    candidates.append((stamp(check["observed_by"]),
                                       "Treasury public archive" if is_treasury else
                                       ("Cboe public archive" if series=="VIXCLS" else "FRED public archive"),url))
            selected,method,link=min(candidates,key=lambda c:c[0])
            bound=z(max(stamp(close),selected))
            bounds[series,d.isoformat()]=bound
            eligible.append(dict(observation_date=d.isoformat(),**{series:v}))
            receipts.append(dict(series=series,observation_date=d.isoformat(),value=v,first_alfred_vintage=first.isoformat(),
                                 last_alfred_vintage=printed[-1][0].isoformat(),n_supporting_vintages=len(printed),
                                 original_assumed_close_utc=close,source_earliest_verified_by=z(selected),available_by_utc=bound,
                                 source=method,support_url=link,alfred_zip_sha256=zip_hashes[series]))
        out("observations/"+series+".csv",eligible)
    assert not mismatches,mismatches
    out("observation_receipts.csv",receipts)
    out("excluded_candidates.csv",excluded)
    cards=[]; native_refs=[]
    fetched=z(max(archive_creation))
    with patch.multiple(native,MACRO=folder,WINDOW_START=date(2026,10,26),WINDOW_END=date(2026,11,30),
                        SNAPSHOT_ID="rosina-e10-2026-11",RETRIEVED_AT=fetched):
        for spec in native.SERIES:
            for rec in native.build_records(spec):
                day=rec["evidence_id"][-10:]
                bound=bounds[spec["column"],day]
                pri=rec["consensus_published_at"]
                assert rec["consensus_content_hash"] and rec["consensus"] is not None
                prior_date=stamp(pri).astimezone(native.NEW_YORK).date().isoformat()
                previous=bounds[spec["column"],prior_date]
                assert stamp(previous)<=stamp(bound)
                native_refs.append(dict(rec))
                rec.update(published_at=bound,available_at=bound,first_seen_at=bound,consensus_published_at=previous)
                MacroEvidenceRecord.model_validate(rec)
                cards.append(rec)
    def export(name,rows):
        ordered=sorted(rows,key=lambda r:(r["available_at"],r["event_type"],r["evidence_id"]))
        with (HERE/name).open("wb") as f:
            for row in ordered: f.write((json.dumps(row,sort_keys=True)+"\n").encode())
    export("records.jsonl",cards)
    export("original_clock_reference.jsonl",native_refs)
    checks=[]
    receipts_by_key={(v["series"],v["observation_date"]):v for v in receipts}
    for entry in table(HERE.parent/"sec/decision_windows.csv"):
        cutoff=stamp(entry["cutoff_utc"])
        for spec in native.SERIES:
            clean=[r for r in cards if r["event_type"]==spec["event_type"] and stamp(r["available_at"])<=cutoff]
            ref=[r for r in native_refs if r["event_type"]==spec["event_type"] and stamp(r["available_at"])<=cutoff]
            # All historical printed days in this study, not only this morning's most recent print.
            assert {r["evidence_id"] for r in clean}=={r["evidence_id"] for r in ref},(entry,spec)
            r=max(clean,key=lambda r:r["event_time"])
            receipt=receipts_by_key[spec["column"],r["evidence_id"][-10:]]
            checks.append(dict(target=entry["date"],cutoff_utc=z(cutoff),**receipt,
                               previous_print=r["consensus"],previous_proven_by=r["consensus_published_at"],
                               eligible_native_records=len(ref),eligible_audited_records=len(clean)))
    assert len(checks)==33
    out("decision_receipts.csv",checks)
    overlap=[r for r in native_refs if r["evidence_id"][-10:]<="2026-10-30"]
    older=ROOT/"tmp/rosina-optimization/data/2023-11-01_2026-10-30/macro/events.jsonl"
    if not older.exists():
        older=ROOT/"data/2023-11-01_2026-10-30/macro/events.jsonl"
    if older.exists():
        old={r["evidence_id"]:r for r in map(json.loads,older.open(encoding="utf8"))}
        assert len(overlap)==15
        for entry in overlap:
            existing=old[entry["evidence_id"]]
            for key in ("actual","consensus","content_hash","consensus_content_hash","excerpt",
                        "available_at","source_type"):
                assert existing[key]==entry[key],(entry["evidence_id"],key)
    counts=Counter(r["event_type"] for r in cards)
    summary=dict(alfred_zip_sha256=zip_hashes,unique_cards=len(cards),cards_by_series=counts,
                 rows_after_october=sum(r["evidence_id"][-10:]>"2026-10-30" for r in cards),
                 evidence_set_parity_cutoff_series=len(checks),different_sequence_of_ids=0,
                 conflicting_independent_values=len(mismatches),first_source_for_latest=Counter(r["source"] for r in checks),
                 previous_archived_rows_validated=(len(overlap) if older.exists() else None),
                 official_clock_preserved_as_event_time=True,
                 available_at_is_conservative_publication_bound=True)
    (HERE/"audit.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    print(json.dumps(summary))


if __name__=="__main__":
    main()
