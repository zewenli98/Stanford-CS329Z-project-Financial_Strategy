"""New benchmark data with immutable raw responses and explicit date alignment."""

import hashlib
import io
import json
from datetime import UTC, datetime

import httpx
import numpy as np

from .study import ROOT, dump

CYCLE = ROOT / "runs/portfolio_cycle_v2"


def fetch_nasdaq():
    CYCLE.mkdir(parents=True, exist_ok=True)
    target = CYCLE / "nasdaq.json"
    if target.exists():
        return json.loads(target.read_text(encoding="utf-8"))
    urls = [
        (
            "fred",
            "https://fred.stlouisfed.org/graph/fredgraph.csv?id=NASDAQCOM&cosd=2023-07-01&coed=2026-10-30",
        ),
        (
            "yahoo",
            "https://query1.finance.yahoo.com/v8/finance/chart/%5EIXIC?period1=1688169600&period2=1793491200&interval=1d",
        ),
    ]
    failures = []
    for provider, url in urls:
        try:
            with httpx.Client(timeout=45, follow_redirects=True) as client:
                r = client.get(url, headers={"User-Agent": "portfolio-research/0.2"})
                r.raise_for_status()
            raw = r.content
            (CYCLE / ("nasdaq_" + provider + "_raw.dat")).write_bytes(raw)
            if provider == "fred":
                import csv

                records = []
                for row in csv.DictReader(io.StringIO(raw.decode())):
                    day = row.get("observation_date", row.get("DATE"))
                    value = row.get("NASDAQCOM")
                    if value and value != ".":
                        records.append({"date": day, "close": float(value)})
            else:
                z = r.json()["chart"]["result"][0]
                records = [
                    {"date": datetime.fromtimestamp(t, UTC).date().isoformat(), "close": float(c)}
                    for t, c in zip(
                        z["timestamp"], z["indicators"]["quote"][0]["close"], strict=True
                    )
                    if c is not None
                ]
            records = sorted(
                [x for x in records if "2023-07-01" <= x["date"] <= "2026-10-30"],
                key=lambda x: x["date"],
            )
            if len(records) < 700:
                raise ValueError("benchmark history incomplete")
            result = {
                "symbol": "NASDAQCOM" if provider == "fred" else "^IXIC",
                "index_name": "Nasdaq Composite",
                "provider": provider,
                "source_url": url,
                "retrieved_at": datetime.now(UTC).isoformat(),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "records": records,
                "basis": "daily close price index; no dividends; revised historical data",
                "forecast_availability": "use only prior-session closes at 09:00 New York",
                "earlier_failures": failures,
            }
            dump(target, result)
            print(json.dumps({"benchmark": provider, "rows": len(records)}), flush=True)
            return result
        except Exception as exc:
            failures.append({"provider": provider, "error": type(exc).__name__})
    raise RuntimeError("No genuine Nasdaq Composite history available: " + str(failures))


def align_nasdaq(dates):
    data = fetch_nasdaq()
    values = {r["date"]: r["close"] for r in data["records"]}
    missing = [d for d in dates if d not in values]
    if missing:
        raise ValueError("Nasdaq dates missing; no interpolation: " + str(missing[:8]))
    return np.array([values[d] for d in dates], dtype=float)
