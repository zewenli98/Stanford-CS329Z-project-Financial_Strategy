"""Rebuild the November pre-open 8-K calendar from official SEC submission histories."""

import csv
import gzip
import hashlib
import json
import re
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from financial_strategy.data.calendar import TradingCalendar  # noqa: E402
from financial_strategy.data.earnings import ITEM_202, timing  # noqa: E402
from scripts.build_expanded_data import DEFAULT_SEC_USER_AGENT, _normalize_document  # noqa: E402

FORECAST = (
    ROOT / "tmp/rosina-optimization/research_runs/forecast_november/forecast_predictions.parquet"
)
LOCAL = HERE / "local"
COLS = ["accessionNumber", "acceptanceDateTime", "filingDate", "form", "items", "primaryDocument"]


def fetch(client, url):
    for attempt in range(3):
        time.sleep(0.36 * (2**attempt))
        try:
            response = client.get(url)
            if response.status_code in {429, 502, 503, 504} and attempt < 2:
                time.sleep(2 ** (attempt + 1))
                continue
            response.raise_for_status()
            return response
        except httpx.TransportError:
            if attempt == 2:
                raise
    raise RuntimeError(url)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    LOCAL.mkdir(exist_ok=True)
    archive = HERE / "documents"
    archive.mkdir(exist_ok=True)
    panel = pl.read_parquet(FORECAST).filter(pl.col("session").dt.strftime("%Y-%m") == "2026-11")
    names = sorted(set(panel["symbol"]))
    sessions = sorted(set(panel["session"]))
    assert len(names) == 100 and len(sessions) == 20
    calendar = TradingCalendar()
    windows = [
        (
            calendar.session_close(calendar.previous_session(d)),
            calendar.session_open(d) - timedelta(minutes=30),
            d,
        )
        for d in sessions
    ]
    lookup = {
        r["symbol"].replace(".", "-"): r["cik"]
        for r in json.loads(
            (ROOT / "data/2023-11-01_2026-10-30/universe/symbols.json").read_bytes()
        )["securities"]
    }
    manifest = []
    filings = []
    documents = []
    with httpx.Client(
        headers={"User-Agent": DEFAULT_SEC_USER_AGENT}, timeout=25, follow_redirects=False
    ) as client:
        for name in names:
            cik = lookup[name].zfill(10)
            url = f"https://data.sec.gov/submissions/CIK{cik}.json"
            cache = LOCAL / f"{cik}.json"
            if not cache.exists():
                response = fetch(client, url)
                recent = response.json()["filings"]["recent"]
                assert min(recent["filingDate"]) < "2026-10-30", name
                records = [
                    dict(zip(COLS, values, strict=True))
                    for values in zip(*(recent[c] for c in COLS), strict=True)
                    if values[3] in ("8-K", "8-K/A")
                    and "2026-10-30" <= values[1][:10] <= "2026-12-01"
                ]
                cache.write_text(
                    json.dumps(
                        dict(
                            issuer=name,
                            source=url,
                            captured=datetime.now(UTC).isoformat(),
                            sha256=hashlib.sha256(response.content).hexdigest(),
                            first=min(recent["filingDate"]),
                            last=max(recent["filingDate"]),
                            records=records,
                        )
                    )
                )
            snapshot = json.loads(cache.read_bytes())
            manifest.append({k: v for k, v in snapshot.items() if k != "records"})
            for r in snapshot["records"]:
                accepted = datetime.fromisoformat(r["acceptanceDateTime"].replace("Z", "+00:00"))
                assert accepted.tzinfo is not None
                window = next(
                    (d.isoformat() for start, end, d in windows if start < accepted <= end), ""
                )
                accession = r["accessionNumber"].replace("-", "")
                base = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession}"
                item202 = "2.02" in re.findall(r"\d+\.\d+", r["items"] or "")
                filings.append(
                    dict(
                        symbol=name,
                        **r,
                        target=window,
                        timing=timing(accepted),
                        item202=int(item202),
                        url=f"{base}/{r['primaryDocument']}",
                        directory=base,
                    )
                )
    write_csv(HERE / "coverage.csv", manifest)
    if not filings:
        raise ValueError("SEC identified no November filings")
    write_csv(HERE / "filings.csv", filings)
    # The research graph needs document text. Record an explicit source failure
    # and stop that host on access denial while retaining the public item metadata.
    blocked = False
    with httpx.Client(
        headers={"User-Agent": DEFAULT_SEC_USER_AGENT}, timeout=25, follow_redirects=False
    ) as client:
        for r in filings:
            if not (r["form"] == "8-K" and r["item202"] and r["target"]):
                continue
            if blocked:
                documents.append(
                    dict(
                        symbol=r["symbol"],
                        accession=r["accessionNumber"],
                        kind="primary",
                        url=r["url"],
                        status="host_denied_previously",
                        file="",
                        sha256="",
                        mentions_item="",
                    )
                )
                continue
            links = [("primary", r["url"])]
            for kind, url in links:
                filename = archive / (
                    r["accessionNumber"] + "_" + url.rsplit("/", 1)[-1] + ".txt.gz"
                )
                try:
                    if filename.exists():
                        content = gzip.decompress(filename.read_bytes())
                    else:
                        content = _normalize_document(fetch(client, url).text).encode()
                        if not content:
                            raise ValueError("empty source")
                        filename.write_bytes(gzip.compress(content, mtime=0))
                    documents.append(
                        dict(
                            symbol=r["symbol"],
                            accession=r["accessionNumber"],
                            kind=kind,
                            url=url,
                            status="verified",
                            file=filename.relative_to(HERE).as_posix(),
                            sha256=hashlib.sha256(content).hexdigest(),
                            mentions_item=int(bool(ITEM_202.search(content.decode()))),
                        )
                    )
                    if kind == "primary":
                        listing = fetch(client, r["directory"] + "/index.json").json()["directory"][
                            "item"
                        ]
                        links.extend(
                            ("exhibit", r["directory"] + "/" + entry["name"])
                            for entry in listing
                            if re.search(r"(?:^|[-_])ex(?:hibit)?[-_]?99", entry["name"], re.I)
                        )
                except (httpx.HTTPError, ValueError, KeyError) as exc:
                    code = (
                        exc.response.status_code
                        if isinstance(exc, httpx.HTTPStatusError)
                        else type(exc).__name__
                    )
                    documents.append(
                        dict(
                            symbol=r["symbol"],
                            accession=r["accessionNumber"],
                            kind=kind
                            if not any(x["url"] == url for x in documents)
                            else "exhibit_index",
                            url=url
                            if not any(x["url"] == url for x in documents)
                            else r["directory"] + "/index.json",
                            status=str(code),
                            file="",
                            sha256="",
                            mentions_item="",
                        )
                    )
                    if code in (401, 403):
                        blocked = True
                        break
    if documents:
        write_csv(HERE / "document_manifest.csv", documents)
    print(
        "SEC issuer histories",
        len(manifest),
        "current report filings",
        len(filings),
        "eligible item 2.02 documents",
        sum(bool(r["item202"] and r["target"] and r["form"] == "8-K") for r in filings),
        "verified documents",
        sum(r["status"] == "verified" for r in documents),
        flush=True,
    )


if __name__ == "__main__":
    main()
