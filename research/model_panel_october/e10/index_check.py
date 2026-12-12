"""Verify November issuer histories against the SEC's quarterly master index."""

import csv
import gzip
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from freeze_sec import DEFAULT_SEC_USER_AGENT, HERE, LOCAL, fetch

URL = "https://www.sec.gov/Archives/edgar/full-index/2026/QTR4/master.idx"


def main():
    path = LOCAL / "quarter_index.gz"
    if not path.exists():
        with httpx.Client(headers={"User-Agent": DEFAULT_SEC_USER_AGENT}, timeout=45) as client:
            raw = fetch(client, URL).content
        assert (
            b"Master Index of EDGAR" in raw[:500]
            and b"CIK|Company Name|Form Type|Date Filed|Filename" in raw[:3000]
        )
        path.write_bytes(gzip.compress(raw, mtime=0))
    raw = gzip.decompress(path.read_bytes())
    text = raw.decode("latin1")
    datestr = next(
        r.split(":", 1)[1].strip()
        for r in text.splitlines()[:12]
        if r.startswith("Last Data Received:")
    )
    from datetime import datetime

    assert datetime.strptime(datestr, "%B %d, %Y").date().isoformat() >= "2026-12-02"
    coverage = list(csv.DictReader((HERE / "coverage.csv").open()))
    tickers = {
        int(Path(urlsplit(row["source"]).path).stem.removeprefix("CIK")): row["issuer"]
        for row in coverage
    }
    reference = set()
    for r in text.splitlines():
        v = r.split("|")
        if (
            len(v) == 5
            and v[0].strip().isdigit()
            and int(v[0]) in tickers
            and v[2] in ("8-K", "8-K/A")
            and "2026-10-30" <= v[3] <= "2026-11-30"
        ):
            reference.add((tickers[int(v[0])], Path(v[4]).stem, v[3], v[2]))
    filings = list(csv.DictReader((HERE / "filings.csv").open()))
    ours = {
        (r["symbol"], r["accessionNumber"], r["filingDate"], r["form"])
        for r in filings
        if "2026-10-30" <= r["filingDate"] <= "2026-11-30"
    }
    fields = ["symbol", "accession", "filing_date", "form"]
    with (HERE / "quarter_index.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(sorted(reference))
    (HERE / "index_audit.json").write_text(
        json.dumps(
            dict(
                url=URL,
                last_data_received=datestr,
                sha256=hashlib.sha256(raw).hexdigest(),
                issuers=len(tickers),
                window="filing date 2026-10-30 to 2026-11-30 inclusive",
                index_rows=len(reference),
                matched_rows=len(ours & reference),
                missing_in_history=sorted(reference - ours),
                missing_in_index=sorted(ours - reference),
            ),
            indent=2,
        )
    )
    print(
        len(reference),
        "quarterly entries;",
        len(reference - ours),
        "missing in issuer history;",
        len(ours - reference),
        "missing in index",
    )


if __name__ == "__main__":
    main()
