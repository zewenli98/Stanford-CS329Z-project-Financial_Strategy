"""Import official FOMC statement text into the frozen macro evidence snapshot."""

from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import date, datetime, time as day_time, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "data/2023-11-01_2026-10-30"
MACRO = SNAPSHOT / "macro"
DOCUMENTS = MACRO / "documents"
START = date(2023, 11, 1)
END = date(2026, 10, 30)
FED_BASE = "https://www.federalreserve.gov"
EASTERN = ZoneInfo("America/New_York")
UTC = timezone.utc

class AnchorCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.in_anchor = False
        self.href = ""
        self.parts: list[str] = []
        self.links: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            self.in_anchor = True
            self.href = dict(attrs).get("href") or ""
            self.parts = []

    def handle_data(self, data: str) -> None:
        if self.in_anchor:
            self.parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self.in_anchor:
            self.links.append((self.href, " ".join(" ".join(self.parts).split())))
            self.in_anchor = False


class ArticleText(HTMLParser):
    BLOCK = {"p", "h1", "h2", "h3", "h4", "li", "tr", "br"}
    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
    SKIP = {"script", "style", "noscript"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.in_article = False
        self.depth = 0
        self.skip_stack: list[str] = []
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if not self.in_article and tag == "div" and values.get("id") == "article":
            self.in_article = True
            self.depth = 1
            return
        if not self.in_article:
            return
        if tag in self.SKIP:
            self.skip_stack.append(tag)
        if self.skip_stack:
            if tag not in self.VOID:
                self.depth += 1
            return
        if tag in self.BLOCK:
            self.parts.append("\n")
        if tag not in self.VOID:
            self.depth += 1

    def handle_endtag(self, tag: str) -> None:
        if not self.in_article:
            return
        if self.skip_stack:
            if tag == self.skip_stack[-1]:
                self.skip_stack.pop()
            if tag not in self.VOID:
                self.depth -= 1
            if self.depth <= 0:
                self.in_article = False
            return
        if tag in self.BLOCK:
            self.parts.append("\n")
        if tag not in self.VOID:
            self.depth -= 1
        if self.depth <= 0:
            self.in_article = False

    def handle_data(self, data: str) -> None:
        if self.in_article and not self.skip_stack:
            self.parts.append(data)

    def text(self) -> str:
        lines = [re.sub(r"\s+", " ", item).strip() for item in "".join(self.parts).splitlines()]
        return "\n".join(line for line in lines if line)


def fetch(url: str) -> str:
    request = Request(
        url,
        headers={"User-Agent": "Stanford-CS329Z-financial-strategy research"},
    )
    with urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8", errors="replace")


def statement_links() -> list[tuple[date, str]]:
    found: dict[date, str] = {}
    for year in range(START.year, END.year + 1):
        index_url = f"{FED_BASE}/newsevents/pressreleases/{year}-press-fomc.htm"
        parser = AnchorCollector()
        parser.feed(fetch(index_url))
        for href, title in parser.links:
            match = re.search(r"monetary(\d{8})a\.htm", href)
            if not match or title != "Federal Reserve issues FOMC statement":
                continue
            token = match.group(1)
            release = date(int(token[:4]), int(token[4:6]), int(token[6:8]))
            if START <= release <= END:
                found[release] = href if href.startswith("http") else FED_BASE + href
        time.sleep(0.15)
    return sorted(found.items())


def parse_article(release: date, url: str, retrieved_at: datetime) -> tuple[str, dict]:
    parser = ArticleText()
    parser.feed(fetch(url))
    text = parser.text()
    if "Federal Reserve issues FOMC statement" not in text:
        raise ValueError(f"statement title missing for {release}: {url}")
    release_match = re.search(
        r"For release at\s+(\d{1,2}):(\d{2})\s*(a\.m\.|p\.m\.)\s*(EST|EDT)",
        text,
        re.IGNORECASE,
    )
    if not release_match:
        raise ValueError(f"explicit release time missing for {release}: {url}")
    hour = int(release_match.group(1)) % 12
    if release_match.group(3).lower() == "p.m.":
        hour += 12
    published_at = datetime.combine(
        release,
        day_time(hour, int(release_match.group(2))),
        EASTERN,
    )
    published_utc = published_at.astimezone(UTC)
    document_path = f"documents/fomc_statement_{release.isoformat()}.txt"
    document_hash = hashlib.sha256((text + "\n").encode("utf-8")).hexdigest()
    lines = text.splitlines()
    excerpt = " ".join(lines[3:]).strip()[:700]
    payload = {
        "evidence_id": f"macro_fomc_statement_{release.isoformat()}",
        "scope": "macro",
        "symbol": None,
        "source_type": "official_fomc_statement",
        "source_name": "Board of Governors of the Federal Reserve System",
        "source_url": url,
        "title": f"FOMC statement {release.isoformat()}",
        "excerpt": excerpt,
        "event_time": published_utc.isoformat(),
        "published_at": published_utc.isoformat(),
        "first_seen_at": published_utc.isoformat(),
        "retrieved_at": retrieved_at.isoformat(),
        "available_at": published_utc.isoformat(),
        "content_hash": document_hash,
        "snapshot_id": "2023-11-01_2026-10-30",
        "timestamp_confidence": "high",
        "content_path": document_path,
        "event_type": "fed_statement",
        "event_types": [],
        "event_status": "released_before_cutoff",
        "status": "released_before_cutoff",
        "actual": None,
        "consensus": None,
        "consensus_source_name": None,
        "consensus_source_url": None,
        "consensus_published_at": None,
        "consensus_content_hash": None,
        "unit": None,
        "affected_risk_factors": ["interest_rates", "usd"],
        "document_content_hash": document_hash,
        "schema_version": 1,
    }
    if payload["available_at"] != payload["published_at"]:
        raise ValueError(f"availability does not match official release time: {release}")
    if not payload["excerpt"] or len(payload["content_hash"]) != 64:
        raise ValueError(f"invalid statement record: {release}")
    return text + "\n", payload


def main() -> None:
    if not (MACRO / "events.jsonl").is_file() or not (SNAPSHOT / "manifest.json").is_file():
        raise FileNotFoundError(f"expected frozen snapshot at {SNAPSHOT}")
    retrieved_at = datetime.now(UTC)
    links = statement_links()
    if len(links) != 25:
        raise RuntimeError(f"expected 25 official statements, found {len(links)}")
    events_path = MACRO / "events.jsonl"
    existing_lines = [
        line
        for line in events_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    existing = [json.loads(line) for line in existing_lines]
    known_ids = {row["evidence_id"] for row in existing}
    existing_by_id = {row["evidence_id"]: row for row in existing}
    new_records = []
    manifest = json.loads((SNAPSHOT / "manifest.json").read_text(encoding="utf-8"))
    hashes = manifest["file_sha256"]
    for release, url in links:
        evidence_id = f"macro_fomc_statement_{release.isoformat()}"
        path = DOCUMENTS / f"fomc_statement_{release.isoformat()}.txt"
        if evidence_id in known_ids:
            if not path.is_file():
                raise RuntimeError(f"record exists but document is missing: {path}")
            stored_text = path.read_text(encoding="utf-8")
            stored_hash = hashlib.sha256(stored_text.encode("utf-8")).hexdigest()
            if stored_hash != existing_by_id[evidence_id].get("document_content_hash"):
                raise RuntimeError(f"document content hash mismatch: {path}")
            expected_file_hash = hashes.get(path.relative_to(SNAPSHOT).as_posix())
            if expected_file_hash != hashlib.sha256(path.read_bytes()).hexdigest():
                raise RuntimeError(f"snapshot manifest hash mismatch: {path}")
            continue
        document, record = parse_article(release, url, retrieved_at)
        if path.exists():
            if path.read_text(encoding="utf-8") != document:
                raise FileExistsError(f"existing document differs from source: {path}")
        else:
            path.write_text(document, encoding="utf-8", newline="\n")
        new_records.append(record)
        hashes[path.relative_to(SNAPSHOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        time.sleep(0.15)

    records = [*existing, *new_records]
    events_path.write_text(
        "".join(line + "\n" for line in existing_lines)
        + "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in new_records),
        encoding="utf-8",
        newline="\n",
    )
    hashes[events_path.relative_to(SNAPSHOT).as_posix()] = hashlib.sha256(events_path.read_bytes()).hexdigest()

    audit_path = MACRO / "audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    audit["fomc_statement_documents"] = {
        "count": sum(row.get("event_type") == "fed_statement" for row in records),
        "start_date": START.isoformat(),
        "end_date": END.isoformat(),
        "archive_urls": [
            f"{FED_BASE}/newsevents/pressreleases/{year}-press-fomc.htm"
            for year in range(START.year, END.year + 1)
        ],
        "event_time_policy": "use the release time stated in each official statement",
        "retrieved_at": retrieved_at.isoformat(),
        "timestamp_note": "Historical first_seen_at equals the explicit official release time; retrieval occurred later.",
    }
    audit["primary_eligible_count"] = sum(
        row.get("event_type") == "fed_statement" for row in records
    )
    audit.setdefault("released_event_counts", {})["fed_statement"] = audit[
        "primary_eligible_count"
    ]
    audit["primary_eligible_event_types"] = {"fed_statement": audit["primary_eligible_count"]}
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    hashes[audit_path.relative_to(SNAPSHOT).as_posix()] = hashlib.sha256(audit_path.read_bytes()).hexdigest()

    macro_info = manifest.setdefault("macro_backfill", {})
    macro_info["record_count"] = len(records)
    macro_info["document_count"] = sum(name.startswith("macro/documents/") for name in hashes)
    manifest.setdefault("document_enrichment", {})["fomc_statements_imported"] = sum(
        row.get("event_type") == "fed_statement" for row in records
    )
    manifest["source_limitations"] = [
        limitation
        for limitation in manifest.get("source_limitations", [])
        if limitation != "Official macro records without verifiable historical availability are excluded."
    ]
    manifest["source_limitations"].append(
        "FOMC statement first-seen times use explicit official release times; archived retrieval occurred later. Other reconstructed macro records may use availability assumptions."
    )
    (SNAPSHOT / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps({"downloaded": len(new_records), "total_statements": manifest["document_enrichment"]["fomc_statements_imported"], "macro_records": len(records)}, indent=2))


if __name__ == "__main__":
    main()
