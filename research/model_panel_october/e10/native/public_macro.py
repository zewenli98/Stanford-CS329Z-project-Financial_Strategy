"""Fetch named public macro archives used to validate November's historical release inputs."""

import gzip
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
OUT = HERE / "macro/sources"
SOURCES = {
    "fed_calendar": "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
    "nasdaq_jobs_next": "https://api.nasdaq.com/api/calendar/economicevents?date=2026-11-07",
    "nasdaq_cpi_next": "https://api.nasdaq.com/api/calendar/economicevents?date=2026-11-11",
    "tradingview_cpi": "https://economic-calendar.tradingview.com/events?from=2026-11-10T00%3A00%3A00.000Z&to=2026-11-11T00%3A00%3A00.000Z&countries=US",
}


def get(item):
    key, url = item
    target = OUT / (key + ".gz")
    meta = OUT / (key + ".json")
    if target.is_file() and meta.is_file():
        return json.loads(meta.read_bytes())
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/130.0 Safari/537.36",
            "Accept": "*/*",
            "Accept-Language": "en-US,en;q=0.9",
        }
        if key.startswith("tradingview"):
            headers["Origin"] = "https://www.tradingview.com"
        response = httpx.get(url, headers=headers, timeout=65, follow_redirects=True)
        response.raise_for_status()
        raw = response.content
    except httpx.HTTPError as exc:
        print(key, str(exc)[:120], flush=True)
        return None
    entry = dict(
        url=url,
        returned_url=str(response.url),
        bytes=len(raw),
        sha256=hashlib.sha256(raw).hexdigest(),
        retrieved=datetime.now(UTC).isoformat(),
    )
    target.write_bytes(gzip.compress(raw, mtime=0))
    meta.write_text(json.dumps(entry, indent=2) + "\n", encoding="utf8")
    print(key, len(raw), str(raw[:125]) if "graph" in key or "nasdaq" in key else "", flush=True)
    return entry


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(get, SOURCES.items()))
