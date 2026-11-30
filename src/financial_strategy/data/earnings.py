"""Earnings dates from SEC 8-K filings that carry Item 2.02 (Results of Operations).

A filing accepted before the 16:00 New York close moves that same session; one accepted
after the close moves the next session. Filings during market hours are rare and are
usually the 8-K copy of a press release issued before the open, so they move the same
day too. The label says which session reacts, not when the news became tradable: use
the evidence ``available_at`` for that.
"""

from __future__ import annotations

import bisect
import json
import re
from collections.abc import Iterable, Sequence
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

NEW_YORK = ZoneInfo("America/New_York")
MARKET_OPEN = time(9, 30)
MARKET_CLOSE = time(16, 0)
ITEM_202 = re.compile(r"Item\s*2\.02", re.IGNORECASE)
# Two Item 2.02 filings closer than this are one quarter's report plus a follow-up.
REGULAR_GAP_DAYS = 45


def _normalize(symbol: str) -> str:
    return symbol.upper().replace(".", "-")


def timing(accepted_at: datetime) -> str:
    local = accepted_at.astimezone(NEW_YORK).time()
    if local < MARKET_OPEN:
        return "before_open"
    if local < MARKET_CLOSE:
        return "during_market"
    return "after_close"


def impact_session(accepted_at: datetime, sessions: Sequence[date]) -> date | None:
    """First trading session whose whole day can react to the filing."""

    local = accepted_at.astimezone(NEW_YORK)
    day = local.date()
    if local.time() >= MARKET_CLOSE:
        day += timedelta(days=1)
    index = bisect.bisect_left(sessions, day)
    return sessions[index] if index < len(sessions) else None


def earnings_events(
    evidence_path: Path,
    sessions: Sequence[date],
    symbols: Iterable[str] | None = None,
) -> list[dict]:
    """One row per earnings release, earliest Item 2.02 filing per symbol and day."""

    wanted = None if symbols is None else {_normalize(s) for s in symbols}
    documents = evidence_path.parent
    first: dict[tuple[str, date], dict] = {}
    with evidence_path.open() as handle:
        for line in handle:
            record = json.loads(line)
            symbol = _normalize(record["symbol"])
            if record.get("filing_form") != "8-K" or (wanted and symbol not in wanted):
                continue
            path = documents / record["content_path"]
            if not path.is_file() or not ITEM_202.search(path.read_text(errors="ignore")):
                continue
            accepted = datetime.fromisoformat(record["published_at"].replace("Z", "+00:00"))
            key = (symbol, accepted.astimezone(NEW_YORK).date())
            if key in first and first[key]["accepted_at"] <= accepted:
                continue
            first[key] = {
                "symbol": symbol,
                "accepted_at": accepted,
                "evidence_id": record["evidence_id"],
            }
    rows = sorted(first.values(), key=lambda row: (row["symbol"], row["accepted_at"]))
    last_regular: dict[str, datetime] = {}
    out = []
    for row in rows:
        accepted = row["accepted_at"]
        previous = last_regular.get(row["symbol"])
        regular = previous is None or (accepted - previous).days >= REGULAR_GAP_DAYS
        if regular:
            last_regular[row["symbol"]] = accepted
        session = impact_session(accepted, sessions)
        out.append(
            {
                "symbol": row["symbol"],
                "accepted_at": accepted.isoformat(),
                "accepted_new_york": accepted.astimezone(NEW_YORK).isoformat(),
                "timing": timing(accepted),
                "impact_session": None if session is None else session.isoformat(),
                "regular": regular,
                "evidence_id": row["evidence_id"],
            }
        )
    return out


def scale_for_earnings(
    baselines: dict[str, float],
    records: Iterable,
    window_start: datetime,
    cutoff: datetime,
    multipliers: dict[str, float],
    read_text,
) -> tuple[dict[str, float], list[dict]]:
    """Scale the baseline of companies whose earnings move the target session.

    An Item 2.02 8-K accepted after the previous session's close and at or before the
    cutoff moves the target session. Its timing picks the multiplier; the earliest such
    filing per company is used. ``read_text(record)`` returns the filing text or None.
    """

    found: dict[str, tuple[datetime, object]] = {}
    for record in records:
        symbol = record.symbol
        if (
            symbol not in baselines
            or record.filing_form != "8-K"
            or not window_start < record.available_at <= cutoff
            or (symbol in found and found[symbol][0] <= record.available_at)
        ):
            continue
        text = read_text(record)
        if text and ITEM_202.search(text):
            found[symbol] = (record.available_at, record)
    scaled = dict(baselines)
    applied = []
    for symbol, (accepted, record) in sorted(found.items()):
        kind = timing(accepted)
        factor = multipliers.get(kind)
        if factor is None:
            continue
        scaled[symbol] = baselines[symbol] * factor
        applied.append(
            {
                "symbol": symbol,
                "evidence_id": record.evidence_id,
                "accepted_at": accepted.isoformat(),
                "timing": kind,
                "multiplier": factor,
                "history_baseline": baselines[symbol],
                "baseline": scaled[symbol],
            }
        )
    return scaled, applied
