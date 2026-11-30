import json
from datetime import date, datetime, timezone

import pytest

from financial_strategy.data.earnings import earnings_events, impact_session, timing

SESSIONS = [date(2026, 9, 1), date(2026, 9, 2), date(2026, 9, 3), date(2026, 9, 8)]


def _utc(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc)


def test_before_close_moves_same_day_and_after_close_moves_next_session() -> None:
    # 06:47 New York, before the open.
    assert timing(_utc("2026-09-01T10:47")) == "before_open"
    assert impact_session(_utc("2026-09-01T10:47"), SESSIONS) == date(2026, 9, 1)
    # 10:30 New York, during the session: still the same day.
    assert timing(_utc("2026-09-01T14:30")) == "during_market"
    assert impact_session(_utc("2026-09-01T14:30"), SESSIONS) == date(2026, 9, 1)
    # 16:10 New York, after the close: next session.
    assert timing(_utc("2026-09-01T20:10")) == "after_close"
    assert impact_session(_utc("2026-09-01T20:10"), SESSIONS) == date(2026, 9, 2)
    # Thursday after the close skips the weekend and the holiday.
    assert impact_session(_utc("2026-09-03T20:30"), SESSIONS) == date(2026, 9, 8)


def test_only_item_202_counts_and_follow_ups_are_not_regular(tmp_path) -> None:
    docs = tmp_path / "documents"
    docs.mkdir()
    rows = []
    for name, symbol, published, text in (
        ("a", "DELL", "2026-06-01T20:10:00Z", "Item 2.02 Results of Operations"),
        ("b", "DELL", "2026-06-01T21:00:00Z", "Item 2.02 duplicate copy"),
        ("c", "DELL", "2026-06-20T12:00:00Z", "Item 2.02 preliminary update"),
        ("d", "DELL", "2026-09-01T20:10:00Z", "Item 2.02 Results of Operations"),
        ("e", "DELL", "2026-09-01T12:00:00Z", "Item 5.02 Departure of Directors"),
        ("f", "AAPL", "2026-09-01T20:30:00Z", "Item 2.02 Results of Operations"),
    ):
        (docs / f"{name}.txt").write_text(text)
        rows.append(
            {
                "evidence_id": name,
                "symbol": symbol,
                "filing_form": "8-K",
                "published_at": published,
                "content_path": f"documents/{name}.txt",
            }
        )
    evidence = tmp_path / "evidence.jsonl"
    evidence.write_text("\n".join(json.dumps(row) for row in rows))
    events = earnings_events(evidence, SESSIONS, symbols=["DELL"])
    assert [(e["evidence_id"], e["regular"]) for e in events] == [
        ("a", True),
        ("c", False),
        ("d", True),
    ]
    assert events[-1]["impact_session"] == "2026-09-02"
    assert events[0]["impact_session"] == "2026-09-01"  # first session on or after it


def test_scale_for_earnings_uses_filings_between_previous_close_and_cutoff() -> None:
    from types import SimpleNamespace

    from financial_strategy.data.earnings import scale_for_earnings

    def record(name, symbol, when, form="8-K"):
        return SimpleNamespace(
            evidence_id=name, symbol=symbol, filing_form=form, available_at=_utc(when)
        )

    texts = {"dell": "Item 2.02", "mdt": "Item 2.02", "old": "Item 2.02", "hr": "Item 5.02"}
    records = [
        record("dell", "DELL", "2026-09-01T20:10"),  # 16:10 after the prior close
        record("mdt", "MDT", "2026-09-02T10:47"),  # 06:47 before the open
        record("old", "AAPL", "2026-09-01T14:00"),  # during the prior session
        record("hr", "MSFT", "2026-09-02T11:00"),  # not an earnings item
    ]
    base = {"DELL": 0.05, "MDT": 0.02, "AAPL": 0.03, "MSFT": 0.02}
    scaled, applied = scale_for_earnings(
        base,
        records,
        window_start=_utc("2026-09-01T20:00"),
        cutoff=_utc("2026-09-02T13:00"),
        multipliers={"before_open": 2.0, "after_close": 1.5},
        read_text=lambda r: texts[r.evidence_id],
    )
    assert scaled == pytest.approx({"DELL": 0.075, "MDT": 0.04, "AAPL": 0.03, "MSFT": 0.02})
    assert [(a["symbol"], a["timing"]) for a in applied] == [
        ("DELL", "after_close"),
        ("MDT", "before_open"),
    ]
