"""Freeze and validate November SEC source documents for the pinned native research graph."""

import argparse
import csv
import gzip
import hashlib
import json
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit
from unittest.mock import patch

import httpx

HERE = Path(__file__).resolve().parent
E10 = HERE.parents[1]
ROOT = E10.parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from scripts import build_expanded_data as native  # noqa: E402

START, END = "2026-10-26", "2026-11-30"
FORMS = {"8-K","10-Q","10-K"}
SOURCE = ROOT / "tmp/rosina-optimization/data/2023-11-01_2026-10-30"
QUARTER = "https://www.sec.gov/Archives/edgar/full-index/2026/QTR4/master.idx"
LOCAL = HERE / "local"
PATTERN = re.compile(r"(?:^|[-_])ex(?:hibit)?[-_]?99",re.I)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_bytes((json.dumps(obj,indent=2,ensure_ascii=False)+"\n").encode())
    tmp.replace(path)


def records(path):
    with path.open(newline="",encoding="utf8") as stream:
        return list(csv.DictReader(stream))


class Public:
    def __init__(self,offline):
        self.offline=offline
        self.guard=threading.Lock()
        self.next_time=0
        self.client=httpx.Client(headers={"User-Agent":native.DEFAULT_SEC_USER_AGENT},
                                 timeout=40, follow_redirects=False)

    def get(self,url):
        parsed=urlsplit(url)
        if parsed.scheme!="https" or parsed.netloc not in ("www.sec.gov","data.sec.gov"):
            raise ValueError(f"Unexpected public source: {url}")
        if self.offline:
            raise ValueError(f"Offline input absent: {url}")
        for i in range(5):
            with self.guard:
                time.sleep(max(0,self.next_time-time.monotonic()))
                self.next_time=time.monotonic()+.36
            try:
                r=self.client.get(url)
            except httpx.TransportError:
                if i==4:
                    raise
                time.sleep(2**(i+1))
                continue
            if r.status_code in (429,500,502,503,504) and i<4:
                time.sleep(2**(i+1))
                continue
            r.raise_for_status()
            return r
        raise RuntimeError(f"Public SEC retrieval failed: {url}")


def universe():
    packed = HERE / "universe.json"
    if packed.is_file():
        result = {r["cik"]:r for r in json.loads(packed.read_bytes())}
        assert len(result) == 100
        return result
    names={r["issuer"] for r in records(E10/"coverage.csv")}
    all_names=json.loads((SOURCE/"universe/symbols.json").read_bytes())["securities"]
    selected=[r for r in all_names if r["symbol"].replace(".","-") in names]
    result={r["cik"]:r for r in selected}
    assert len(result)==len(names)==len(selected)==100
    dump(packed, sorted(selected,key=lambda r:r["cik"]))
    return result


def quarter_rows(issuers):
    stable=HERE/"quarter_master.idx.gz"
    if not stable.exists():
        stable.write_bytes((E10/"local/quarter_index.gz").read_bytes())
    raw=gzip.decompress(stable.read_bytes())
    assert digest(raw)==json.loads((E10/"index_audit.json").read_bytes())["sha256"]
    found={}
    for line in raw.decode("latin1").splitlines():
        v=line.split("|")
        if len(v)!=5 or not v[0].isdigit() or v[0].zfill(10) not in issuers or v[2] not in FORMS:
            continue
        # SEC can assign the next business day's filingDate to an after-hours acceptance.
        if START<=v[3]<="2026-12-01":
            accession=Path(v[4]).stem
            assert accession not in found
            found[accession]={"cik":v[0].zfill(10),"filingDate":v[3],"form":v[2]}
    return found,digest(raw)


def history(cik,public,master):
    path=HERE/"submissions"/(cik+".json")
    url=f"https://data.sec.gov/submissions/CIK{cik}.json"
    if path.is_file():
        return json.loads(path.read_bytes())
    r=public.get(url)
    data=r.json()["filings"]
    sources=[{"url":url,"sha256":digest(r.content)}]
    tables=[data["recent"]]
    if min(data["recent"]["filingDate"])>START:
        for extra in data.get("files",[]):
            if extra["filingTo"]>=START and extra["filingFrom"]<="2026-12-01":
                sub_url="https://data.sec.gov/submissions/"+extra["name"]
                answer=public.get(sub_url)
                tables.append(answer.json())
                sources.append({"url":sub_url,"sha256":digest(answer.content)})
    columns=("accessionNumber","acceptanceDateTime","filingDate","form","primaryDocument","primaryDocDescription")
    all_rows={}
    for table in tables:
        for values in zip(*(table[k] for k in columns),strict=True):
            rec=dict(zip(columns,values,strict=True))
            if rec["form"] in FORMS and START<=rec["filingDate"]<="2026-12-01":
                all_rows[rec["accessionNumber"]]=rec
    expected={a for a,r in master.items() if r["cik"]==cik}
    if set(all_rows)!=expected:
        raise ValueError(f"Quarter index vs issuer {cik}: {set(all_rows)^expected}")
    for a,v in all_rows.items():
        assert (v["form"],v["filingDate"])==(master[a]["form"],master[a]["filingDate"])
    snapshot=dict(cik=cik,urls=sources,retrieved=datetime.now(UTC).isoformat(),
                  rows=sorted(all_rows.values(),key=lambda x:x["accessionNumber"]))
    dump(path,snapshot)
    return snapshot


def listing(rec,public):
    path=HERE/"filing_directories"/(rec["accessionNumber"]+".json")
    if path.is_file():
        return json.loads(path.read_bytes())
    url=rec["base"]+"/index.json"
    r=public.get(url)
    names=[entry["name"] for entry in r.json()["directory"]["item"]]
    primary=rec["primaryDocument"]
    if primary not in names:
        raise ValueError(f"Primary absent from official listing: {url} {primary}")
    picked=list(dict.fromkeys([primary]+[n for n in names if PATTERN.search(n)]))
    if any(Path(name).name!=name or "/" in name or "\\" in name for name in picked):
        raise ValueError("Unexpected document filename")
    result=dict(url=url,sha256=digest(r.content),files=picked)
    dump(path,result)
    return result


def prior_documents():
    cache={}
    for r in records(E10/"document_manifest.csv"):
        if r["status"]=="verified":
            cache[r["url"]]=(E10/r["file"],r["sha256"],"frozen_november_release")
    # Older documents use a different collector and evidence IDs. Require
    # fresh native-normalization parity before accepting their text.
    legacy={}
    with (SOURCE/"company/evidence.jsonl").open(encoding="utf8") as file:
        for r in map(json.loads,file):
            if START<=r["available_at"][:10]<=END and r["source_url"] not in cache:
                p=SOURCE/"company"/r["content_path"]
                if p.is_file():
                    legacy[r["source_url"]]=(p,r["document_content_hash"] or r["content_hash"])
    return cache,legacy


def acquire(item,public,cache,legacy):
    url=item["url"]
    # Persist exact canonical builder text and acquisition provenance per URL.
    path=LOCAL/"texts"/(digest(url.encode())+".gz")
    meta=path.with_suffix(".json")
    if meta.is_file() and path.is_file():
        info=json.loads(meta.read_bytes())
        assert info["url"]==url and digest(gzip.decompress(path.read_bytes()))==info["text_sha256"]
        return info
    if url in cache:
        loc,checksum,kind=cache[url]
        text=gzip.decompress(loc.read_bytes())
        assert digest(text)==checksum
        info=dict(url=url,source=kind,transport_sha256=None)
    else:
        response=public.get(url)
        text=native._normalize_document(response.text).encode()
        info=dict(url=url,source="public_sec",transport_sha256=digest(response.content))
        if url in legacy:
            loc,checksum=legacy[url]
            old=loc.read_bytes()
            # Historical Windows snapshots may store CRLF for text hashed with LF.
            old=old.replace(b"\r\n",b"\n")
            if digest(old)==checksum and old==text:
                text=old
                info["source"]="verified_october_archive"
            else:
                info["old_native_text_differs"]=True
    if not text.strip():
        raise ValueError(f"Empty normalized text: {url}")
    info.update(text_sha256=digest(text),bytes=len(text))
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(gzip.compress(text,mtime=0))
    dump(meta,info)
    return info


def go(offline):
    issuers=universe()
    master,quarter_hash=quarter_rows(issuers)
    public=Public(offline)
    with ThreadPoolExecutor(max_workers=4) as pool:
        histories=list(pool.map(lambda cik:history(cik,public,master),sorted(issuers)))
        all_rows={}
        active=[]
        for h in histories:
            for r in h["rows"]:
                a=r["accessionNumber"]
                assert a not in all_rows
                all_rows[a]=(h["cik"],r["form"],r["filingDate"])
                accepted=datetime.fromisoformat(r["acceptanceDateTime"].replace("Z","+00:00"))
                assert accepted.tzinfo is not None
                if START<=accepted.astimezone(UTC).date().isoformat()<=END:
                    base=f"https://www.sec.gov/Archives/edgar/data/{int(h['cik'])}/{a.replace('-','')}"
                    active.append({**r,"cik":h["cik"],"base":base})
        assert all_rows=={a:(r["cik"],r["form"],r["filingDate"]) for a,r in master.items()}
        print("Validated issuer filings",len(histories),len(all_rows),"in acceptance window",len(active),flush=True)
        folders=list(pool.map(lambda r:listing(r,public),active))
        docs=[dict(url=r["base"]+"/"+name,filing=r["accessionNumber"],i=i)
              for r,l in zip(active,folders,strict=True) for i,name in enumerate(l["files"])]
        assert len(set(x["url"] for x in docs))==len(docs)
        portable=HERE/"document_audit.csv"
        if offline and portable.is_file():
            acquired=[]
            lookup={r["source_url"]:r for r in records(portable)}
            for d in docs:
                r=lookup[d["url"]]
                if digest((HERE/r["content_path"]).read_bytes())!=r["sha256"]:
                    raise ValueError("Portable document hash mismatch "+d["url"])
                acquired.append(dict(url=d["url"],source=r["acquisition"],text_sha256=r["sha256"],
                                     transport_sha256=r["transport_sha256"] or None,
                                     old_native_text_differs=r["old_text_changed"]=="True",relpath=r["content_path"]))
        else:
            cache,legacy=prior_documents()
            acquired=list(pool.map(lambda x:acquire(x,public,cache,legacy),docs))
    print("Completed SEC documents",len(acquired),Counter(d["source"] for d in acquired),flush=True)
    assemble(issuers,histories,active,folders,docs,acquired,quarter_hash,len(master))


class NormalizedText(str):
    """A hash-verified payload already processed by the native HTML normalizer."""


class ReplayReply:
    def __init__(self, payload=None, text=None):
        self.payload = payload
        self.text = text

    def json(self):
        return self.payload

    def raise_for_status(self):
        return None


class ReplayClient:
    def __init__(self, histories, folders, acquired):
        self.index = {}
        self.documents = {r["url"]: r for r in acquired}
        for h in histories:
            fields = ("accessionNumber", "acceptanceDateTime", "filingDate",
                      "form", "primaryDocument", "primaryDocDescription")
            table = {k: [r[k] for r in h["rows"]] for k in fields}
            self.index[h["urls"][0]["url"]] = {"filings": {"recent": table}}
        for d in folders:
            self.index[d["url"]] = {"directory": {"item": [{"name": n} for n in d["files"]]}}

    def get(self, url):
        if url in self.index:
            return ReplayReply(payload=self.index[url])
        receipt = self.documents[url]
        packed = LOCAL / "texts" / (digest(url.encode()) + ".gz")
        content = ((HERE/receipt["relpath"]).read_bytes() if "relpath" in receipt
                   else gzip.decompress(packed.read_bytes()))
        assert digest(content) == receipt["text_sha256"]
        return ReplayReply(text=NormalizedText(content.decode("utf8")))


def verified_normalized(value):
    if not isinstance(value, NormalizedText):
        raise TypeError("Expected a verified, native-normalized input")
    return str(value)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def assemble(issuers, histories, active, folders, docs, acquired, quarter_hash, master_count):
    from financial_strategy.data.calendar import TradingCalendar
    # Preserve the time the consolidated archive was first materialized across replays.
    stamp = HERE / "collected.json"
    if not stamp.exists():
        dump(stamp, {"retrieved_at": datetime.now(UTC).isoformat()})
    observed = datetime.fromisoformat(json.loads(stamp.read_bytes())["retrieved_at"])
    snapshot = "rosina-native-sec-20261026-20261130"
    config = dict(snapshot_id=snapshot, evaluation_start="2026-11-02", evaluation_end=END,
                  company_source=dict(forms=sorted(FORMS), max_requests_per_second=8))
    with patch.object(native, "_normalize_document", verified_normalized):
        stream, documents = native.fetch_sec_evidence(
            config, [issuers[c] for c in sorted(issuers)], ReplayClient(histories,folders,acquired), observed)
    receipts = {r["url"]: r for r in acquired}
    filing = {r["accessionNumber"]: r for r in active}
    expected = {x["url"]: x for x in docs}
    assert len(stream) == len(documents) == len(docs)
    assert set(receipts) == set(expected) == {str(r.source_url) for r in stream}
    assert len({r.evidence_id for r in stream}) == len(stream)
    out = HERE / "evidence.jsonl.tmp"
    manifest = []
    (HERE / "documents").mkdir(exist_ok=True)
    with out.open("wb") as file:
        for row in stream:
            url = str(row.source_url)
            ref = receipts[url]
            acc = filing[row.accession_number]
            accepted = datetime.fromisoformat(acc["acceptanceDateTime"].replace("Z","+00:00"))
            assert row.available_at == row.event_time == row.first_seen_at == row.published_at == accepted
            assert row.symbol == issuers[acc["cik"]]["symbol"] and row.filing_form == acc["form"]
            assert expected[url]["filing"] == row.accession_number
            assert (row.source_type=="sec_filing") == (expected[url]["i"]==0)
            payload = documents[row.content_path].encode()
            assert digest(payload) == row.content_hash == row.document_content_hash == ref["text_sha256"]
            loc = HERE / row.content_path
            if not loc.is_file() or digest(loc.read_bytes()) != row.content_hash:
                tmp = loc.with_suffix(".tmp")
                tmp.write_bytes(payload)
                tmp.replace(loc)
            file.write(row.model_dump_json().encode() + b"\n")
            manifest.append(dict(evidence_id=row.evidence_id,symbol=row.symbol,cik=acc["cik"],
                                 accession=row.accession_number,form=row.filing_form,
                                 filename=url.rsplit("/",1)[-1],source_type=row.source_type,
                                 accepted_utc=accepted.isoformat(),source_url=url,
                                 content_path=row.content_path,bytes=len(payload),chunks=len(row.chunks),
                                 sha256=row.content_hash,acquisition=ref["source"],
                                 transport_sha256=ref["transport_sha256"] or "",
                                 old_text_changed=bool(ref.get("old_native_text_differs"))))
    write_csv(HERE / "document_audit.csv",manifest)
    selected = {r["accessionNumber"] for r in active}
    buffer = [dict(cik=h["cik"],symbol=issuers[h["cik"]]["symbol"],
                   **r,in_utc_window=r["accessionNumber"] in selected)
              for h in histories for r in h["rows"]]
    write_csv(HERE / "quarter_check.csv",buffer)
    issuer_counts=[]
    for h in histories:
        symbol = issuers[h["cik"]]["symbol"]
        subset = [r for r in manifest if r["symbol"]==symbol]
        prim = Counter(r["form"] for r in subset if r["source_type"]=="sec_filing")
        issuer_counts.append(dict(cik=h["cik"],symbol=symbol,index_entries=len(h["rows"]),
                                  accepted_filings=sum(prim.values()),form_8k=prim["8-K"],
                                  form_10q=prim["10-Q"],form_10k=prim["10-K"],
                                  exhibits=len(subset)-sum(prim.values()),total_documents=len(subset)))
    write_csv(HERE / "issuer_coverage.csv",issuer_counts)
    calendar = TradingCalendar()
    sessions = sorted({r["target"] for r in records(E10/"filings.csv")
                       if r["target"] and r["form"]=="8-K" and r["item202"]=="1"})
    assert len(sessions)==11
    windows=[]
    for day in sessions:
        cutoff=calendar.session_open(datetime.fromisoformat(day).date())-timedelta(minutes=30)
        start=cutoff-timedelta(days=7)
        group=[r for r in stream if start<=r.available_at<=cutoff]
        windows.append(dict(date=day,window_start_utc=start.isoformat(),cutoff_utc=cutoff.isoformat(),
                            documents=len(group),filings=len({r.accession_number for r in group}),
                            issuers=len({r.symbol for r in group})))
    assert windows[0]["window_start_utc"]=="2026-10-27T14:00:00+00:00"
    assert windows[-1]["cutoff_utc"]=="2026-11-25T14:00:00+00:00"
    write_csv(HERE / "decision_windows.csv", windows)
    primary=[r for r in manifest if r["source_type"]=="sec_filing"]
    assert len(primary)==len(selected) and len(active)==len(selected)
    audit = dict(snapshot_id=snapshot, retrieved_at=observed.isoformat(),
                 acceptance_window_utc=[START,END], index_filing_date_buffer=[START,"2026-12-01"],
                 master_url=QUARTER, master_sha256=quarter_hash,
                 master_last_data_received=json.loads((E10/"index_audit.json").read_bytes())["last_data_received"],
                 n_issuers=len(issuers),issuers_with_filings=len({r["symbol"] for r in primary}),
                 index_entries=master_count,index_unmatched=0,proper_utc_filings=len(active),
                 forms=dict(Counter(r["form"] for r in primary)),documents=len(stream),
                 exhibit_count=len(stream)-len(primary),chunks=sum(len(r.chunks) for r in stream),
                 utf8_bytes=sum(r["bytes"] for r in manifest),acquisition=dict(Counter(r["acquisition"] for r in manifest)),
                 old_native_text_differs=sum(r["old_text_changed"] for r in manifest),
                 event_type_counts=dict(Counter(tag for r in stream for tag in r.event_types)),
                 daily_lookback_sessions=len(windows),normalized_content_sha256=digest(out.read_bytes()),
                 method_inputs={str(p.relative_to(HERE)).replace("\\","/"):digest(p.read_bytes()) for p in
                                sorted([*HERE.glob("submissions/*.json"),*HERE.glob("filing_directories/*.json"),
                                        *HERE.glob("*.csv"),stamp,HERE/"universe.json"])})
    dump(HERE/"manifest.json",audit)
    out.replace(HERE/"evidence.jsonl")
    print(json.dumps({k:v for k,v in audit.items() if k!="method_inputs"},indent=2))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--offline",action="store_true")
    cfg=cli.parse_args()
    go(cfg.offline)
