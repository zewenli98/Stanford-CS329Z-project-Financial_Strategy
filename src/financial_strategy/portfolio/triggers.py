"""Persistent time/event scheduling, executable watches and fenced single-run leases."""

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo


def instant(value):
    dt = (
        value
        if isinstance(value, datetime)
        else datetime.fromisoformat(value.replace("Z", "+00:00"))
    )
    if dt.tzinfo is None:
        raise ValueError("timezone-aware timestamp required")
    return dt.astimezone(UTC)


def stamp(value):
    return instant(value).isoformat()


@dataclass(frozen=True)
class MarketEvent:
    key: str
    kind: str
    available_at: str
    symbol: str | None = None
    priority: int = 1
    payload: dict | None = None


@dataclass(frozen=True)
class WatchCondition:
    kind: str
    symbol: str | None = None
    metric: str | None = None
    operator: str = "above"
    threshold: float | None = None
    due_at: str | None = None
    expires_at: str | None = None
    reason: str = ""
    cooldown_hours: float = 24

    @classmethod
    def parse(cls, raw, now, symbols):
        import math

        value = cls(**raw)
        current = instant(now)
        if value.kind not in ("date", "filing", "metric"):
            raise ValueError("unsupported watch kind")
        if value.symbol is not None and value.symbol not in symbols:
            raise ValueError("watch symbol outside fixed holdings")
        if value.expires_at is None:
            raise ValueError("watch expiry required")
        expiry = instant(value.expires_at)
        if not current < expiry <= current + timedelta(days=90):
            raise ValueError("watch expiry must be within next 90 days")
        if not math.isfinite(value.cooldown_hours) or not 0.5 <= value.cooldown_hours <= 720:
            raise ValueError("watch cooldown out of bounds")
        if value.kind == "date":
            if value.due_at is None or not current < instant(value.due_at) <= expiry:
                raise ValueError("date watch must be strictly in the future and before expiry")
        if value.kind == "filing" and value.symbol is None:
            raise ValueError("filing watch needs a held symbol")
        if value.kind == "metric":
            if value.metric not in (
                "forecast_vol",
                "weight_drift",
                "target_shortfall",
                "nasdaq_vol",
            ):
                raise ValueError("unsupported monitored metric")
            if (
                value.operator not in ("above", "below")
                or value.threshold is None
                or not math.isfinite(value.threshold)
            ):
                raise ValueError("invalid metric predicate")
        return value

    def satisfied(self, metrics):
        value = metrics.get(self.metric)
        if value is None:
            return False
        return value > self.threshold if self.operator == "above" else value < self.threshold

    def identity(self, pid):
        # Updating the same predicate replaces it, instead of growing unlimited rules.
        key = [pid, self.kind, self.symbol, self.metric, self.operator]
        return hashlib.sha256(json.dumps(key).encode()).hexdigest()[:24]


class EventStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS portfolios(
                pid TEXT PRIMARY KEY, revision INTEGER NOT NULL DEFAULT 0,
                active_run TEXT, lease_until TEXT);
            CREATE TABLE IF NOT EXISTS events(
                seq INTEGER PRIMARY KEY AUTOINCREMENT,pid TEXT NOT NULL,
                event_key TEXT NOT NULL,kind TEXT NOT NULL,available_at TEXT NOT NULL,
                symbol TEXT,priority INTEGER NOT NULL,payload TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',UNIQUE(pid,event_key));
            CREATE TABLE IF NOT EXISTS runs(
                run_id TEXT PRIMARY KEY,pid TEXT NOT NULL,revision INTEGER NOT NULL,
                status TEXT NOT NULL,started_at TEXT NOT NULL,finished_at TEXT,
                event_ids TEXT NOT NULL,result TEXT);
            CREATE TABLE IF NOT EXISTS watches(
                watch_id TEXT PRIMARY KEY,pid TEXT NOT NULL,condition TEXT NOT NULL,
                created_at TEXT NOT NULL,expires_at TEXT NOT NULL,active INTEGER NOT NULL,
                last_satisfied INTEGER NOT NULL DEFAULT 0,last_fired TEXT,
                fires INTEGER NOT NULL DEFAULT 0,origin_run TEXT NOT NULL);
            """)

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=20, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            yield db
        finally:
            db.close()

    def ingest(self, pid, event: MarketEvent, now):
        if instant(event.available_at) > instant(now):
            raise ValueError("future event cannot be ingested")
        if not event.key or not event.kind or event.priority not in range(4):
            raise ValueError("invalid event")
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                fresh = self._ingest_in_transaction(db, pid, event)
                db.commit()
                return fresh
            except BaseException:
                db.rollback()
                raise

    @staticmethod
    def _ingest_in_transaction(db, pid, event):
        db.execute("INSERT OR IGNORE INTO portfolios(pid) VALUES (?)", (pid,))
        result = db.execute(
            "INSERT OR IGNORE INTO events "
            "(pid,event_key,kind,available_at,symbol,priority,payload) "
            "VALUES (?,?,?,?,?,?,?)",
            (
                pid,
                event.key,
                event.kind,
                stamp(event.available_at),
                event.symbol,
                event.priority,
                json.dumps(event.payload or {}),
            ),
        )
        fresh = result.rowcount == 1
        if fresh:
            db.execute("UPDATE portfolios SET revision=revision+1 WHERE pid=?", (pid,))
        return fresh

    def pending(self, pid, now):
        with self.connection() as db:
            rows = db.execute(
                "SELECT * FROM events WHERE pid=? AND status='pending' "
                "AND available_at<=? ORDER BY priority DESC,seq",
                (pid, stamp(now)),
            ).fetchall()
        return [dict(r) | {"payload": json.loads(r["payload"])} for r in rows]

    def claim(self, pid, now, lease_seconds=300):
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                state = db.execute("SELECT * FROM portfolios WHERE pid=?", (pid,)).fetchone()
                if state is None:
                    db.commit()
                    return None
                if state["active_run"] and instant(state["lease_until"]) > instant(now):
                    db.commit()
                    return None
                if state["active_run"]:
                    old = state["active_run"]
                    db.execute(
                        "UPDATE runs SET status='lease_expired',finished_at=? WHERE run_id=?",
                        (stamp(now), old),
                    )
                    db.execute(
                        "UPDATE events SET status='pending' WHERE pid=? AND status=?", (pid, old)
                    )
                events = db.execute(
                    "SELECT * FROM events WHERE pid=? AND status='pending' "
                    "AND available_at<=? ORDER BY priority DESC,seq",
                    (pid, stamp(now)),
                ).fetchall()
                if not events:
                    db.commit()
                    return None
                rid = uuid4().hex
                ids = [r["seq"] for r in events]
                db.execute(
                    "INSERT INTO runs VALUES (?,?,?,?,?,?,?,?)",
                    (
                        rid,
                        pid,
                        state["revision"],
                        "running",
                        stamp(now),
                        None,
                        json.dumps(ids),
                        None,
                    ),
                )
                db.executemany("UPDATE events SET status=? WHERE seq=?", [(rid, i) for i in ids])
                db.execute(
                    "UPDATE portfolios SET active_run=?,lease_until=? WHERE pid=?",
                    (rid, stamp(instant(now) + timedelta(seconds=lease_seconds)), pid),
                )
                db.commit()
                return {
                    "run_id": rid,
                    "started_at": stamp(now),
                    "pid": pid,
                    "revision": state["revision"],
                    "events": [dict(r) | {"payload": json.loads(r["payload"])} for r in events],
                }
            except BaseException:
                db.rollback()
                raise

    def complete(self, claim, now, result, watches=(), symbols=(), metrics=None):
        # Validate every proposed condition before a transaction. Invalid proposals are logged.
        good = []
        rejected = []
        for raw in list(watches)[:8]:
            try:
                good.append(WatchCondition.parse(raw, now, symbols))
            except (ValueError, TypeError) as exc:
                rejected.append({"condition": raw, "reason": str(exc)})
        proposed_count = len(good)
        good = list({w.identity(claim["pid"]): w for w in good}.values())
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                state = db.execute(
                    "SELECT * FROM portfolios WHERE pid=?", (claim["pid"],)
                ).fetchone()
                if state is None or state["active_run"] != claim["run_id"]:
                    db.commit()
                    return {"published": False, "reason": "stale_lease", "rejected": rejected}
                if instant(state["lease_until"]) < instant(now):
                    db.execute(
                        "UPDATE runs SET status='lease_expired',finished_at=? WHERE run_id=?",
                        (stamp(now), claim["run_id"]),
                    )
                    db.execute(
                        "UPDATE events SET status='pending' WHERE status=?", (claim["run_id"],)
                    )
                    db.execute(
                        "UPDATE portfolios SET active_run=NULL,lease_until=NULL WHERE pid=?",
                        (claim["pid"],),
                    )
                    db.commit()
                    return {"published": False, "reason": "lease_expired", "rejected": rejected}
                stale = state["revision"] != claim["revision"]
                status = "superseded" if stale else "published"
                db.execute(
                    "UPDATE runs SET status=?,finished_at=?,result=? WHERE run_id=?",
                    (status, stamp(now), json.dumps(result), claim["run_id"]),
                )
                db.execute(
                    "UPDATE events SET status=? WHERE status=?",
                    ("pending" if stale else "handled", claim["run_id"]),
                )
                db.execute(
                    "UPDATE portfolios SET active_run=NULL,lease_until=NULL WHERE pid=?",
                    (claim["pid"],),
                )
                if not stale:
                    for w in good:
                        db.execute(
                            """INSERT INTO watches
                        (watch_id,pid,condition,created_at,expires_at,
                        active,last_satisfied,origin_run)
                        VALUES (?,?,?,?,?,1,?,?) ON CONFLICT(watch_id) DO UPDATE SET
                        condition=excluded.condition,created_at=excluded.created_at,expires_at=excluded.expires_at,
                        active=1,last_satisfied=excluded.last_satisfied,origin_run=excluded.origin_run""",
                            (
                                w.identity(claim["pid"]),
                                claim["pid"],
                                json.dumps(asdict(w)),
                                stamp(now),
                                stamp(w.expires_at),
                                int(w.kind == "metric" and w.satisfied(metrics or {})),
                                claim["run_id"],
                            ),
                        )
                db.commit()
                return {
                    "published": not stale,
                    "reason": status,
                    "registered": len(good) if not stale else 0,
                    "coalesced": proposed_count - len(good),
                    "rejected": rejected,
                }
            except BaseException:
                db.rollback()
                raise

    def evaluate_watches(self, pid, now, metrics, filings=()):
        """Consume known snapshots only. Edge-trigger metric rules, one-shot dates/filings."""
        fired = []
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                rows = db.execute(
                    "SELECT * FROM watches WHERE pid=? AND active=1", (pid,)
                ).fetchall()
                for row in rows:
                    if instant(row["expires_at"]) < instant(now):
                        db.execute(
                            "UPDATE watches SET active=0 WHERE watch_id=?", (row["watch_id"],)
                        )
                        continue
                    condition = WatchCondition(**json.loads(row["condition"]))
                    if condition.kind == "date":
                        satisfied = instant(condition.due_at) <= instant(now)
                    elif condition.kind == "filing":
                        satisfied = any(
                            f["symbol"] == condition.symbol
                            and instant(row["created_at"])
                            < instant(f["available_at"])
                            <= instant(now)
                            for f in filings
                        )
                    else:
                        satisfied = condition.satisfied(metrics)
                    edge = satisfied and not row["last_satisfied"]
                    cooled = row["last_fired"] is None or instant(now) >= instant(
                        row["last_fired"]
                    ) + timedelta(hours=condition.cooldown_hours)
                    db.execute(
                        "UPDATE watches SET last_satisfied=? WHERE watch_id=?",
                        (int(satisfied), row["watch_id"]),
                    )
                    if edge and cooled:
                        count = row["fires"] + 1
                        fired.append(
                            MarketEvent(
                                "watch:" + row["watch_id"] + ":" + str(count),
                                "watch_fired",
                                stamp(now),
                                condition.symbol,
                                2,
                                {"watch_id": row["watch_id"], "condition": asdict(condition)},
                            )
                        )
                        db.execute(
                            "UPDATE watches SET fires=?,last_fired=?,active=? WHERE watch_id=?",
                            (count, stamp(now), int(condition.kind == "metric"), row["watch_id"]),
                        )
                # Predicate state and its queued event must survive or roll back together.
                for event in fired:
                    self._ingest_in_transaction(db, pid, event)
                db.commit()
            except BaseException:
                db.rollback()
                raise
        return fired

    def snapshot(self, pid):
        with self.connection() as db:
            return {
                name: [
                    dict(r) for r in db.execute("SELECT * FROM " + name + " WHERE pid=?", (pid,))
                ]
                for name in ("events", "runs", "watches")
            }


class MarketScheduler:
    def __init__(self, store, sessions):
        self.store = store
        self.sessions = sorted(set(sessions))
        self.session_set = set(self.sessions)

    def tick(self, pid, now):
        local = instant(now).astimezone(ZoneInfo("America/New_York"))
        day = local.date().isoformat()
        if day not in self.session_set or (local.hour, local.minute) < (9, 0):
            return []
        index = self.sessions.index(day)
        events = [MarketEvent("daily:" + day, "daily_check", stamp(now), priority=0)]
        previous = (
            datetime.fromisoformat(self.sessions[index - 1]).isocalendar()[:2] if index else None
        )
        if previous != local.date().isocalendar()[:2]:
            events.append(MarketEvent("weekly:" + day, "weekly_review", stamp(now), priority=1))
        return [event for event in events if self.store.ingest(pid, event, now)]
