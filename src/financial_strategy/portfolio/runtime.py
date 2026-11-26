"""A small real-clock runtime; observation feeds and decision handlers are explicit adapters."""

import hashlib
import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event

import numpy as np

from .core import Limits, optimize
from .cycle_agent import default_watches, watch_menu
from .cycle_model import RiskSetting, return_target
from .study import dump
from .triggers import EventStore, MarketEvent, MarketScheduler, instant, stamp


class EventRuntime:
    """One persistent event queue; the expensive handler is invoked only on a wake."""

    def __init__(self, store, sessions, pid, symbols, handler):
        self.store = store
        self.scheduler = MarketScheduler(store, sessions)
        self.pid = pid
        self.symbols = set(symbols)
        self.handler = handler

    def ingest_external_events(self, now, snapshot):
        """Adapters may supply verified news/macro events; filter by time and fixed holdings."""
        for raw in snapshot.get("events", []):
            event = MarketEvent(**raw)
            if event.kind not in ("breaking_news", "macro_release", "market_regime_change"):
                raise ValueError("unsupported external event kind")
            if instant(event.available_at) > instant(now):
                continue
            if event.symbol is not None and event.symbol not in self.symbols:
                continue
            if event.kind == "breaking_news" and event.symbol is None:
                continue
            self.store.ingest(self.pid, event, now)

    def poll(self, now, snapshot, refresh=None):
        if instant(snapshot["available_at"]) > instant(now):
            raise ValueError("future observation snapshot")
        if set(snapshot["symbols"]) != self.symbols:
            raise ValueError("snapshot cannot add or replace user holdings")
        with self.store.connection() as db:
            initialized = db.execute("SELECT 1 FROM portfolios WHERE pid=?", (self.pid,)).fetchone()
        if initialized is None:
            self.store.ingest(
                self.pid,
                MarketEvent("initial_review", "initial_review", stamp(now), priority=2),
                now,
            )
        self.scheduler.tick(self.pid, now)
        self.ingest_external_events(now, snapshot)
        filings = []
        for f in snapshot.get("filings", []):
            if f["symbol"] not in self.symbols or instant(f["available_at"]) > instant(now):
                continue
            filings.append(f)
            self.store.ingest(
                self.pid,
                MarketEvent(
                    "filing:" + f["key"],
                    "company_filing",
                    f["available_at"],
                    f["symbol"],
                    1,
                    {"source_id": f["key"]},
                ),
                now,
            )
        # Enforce policy even if a diversified portfolio remains below an invalid cap.
        if "risk" in snapshot and "annual_covariance" in snapshot:
            try:
                policy_valid = RiskSetting(**snapshot["risk"]).resolve(
                    snapshot["annual_covariance"]
                )["valid"]
            except (ValueError, TypeError):
                policy_valid = False
            if not policy_valid:
                key = hashlib.sha256(
                    json.dumps(
                        {"risk": snapshot["risk"], "as_of": snapshot["available_at"]},
                        sort_keys=True,
                    ).encode()
                ).hexdigest()[:24]
                self.store.ingest(
                    self.pid,
                    MarketEvent(
                        "invalid_setting:" + key,
                        "risk_setting_invalid",
                        snapshot["available_at"],
                        priority=3,
                    ),
                    now,
                )
        metrics = snapshot.get("metrics", {})
        if metrics.get("forecast_vol", 0) > metrics.get("risk_cap", float("inf")):
            # A snapshot version produces one event, not one request per poll.
            self.store.ingest(
                self.pid,
                MarketEvent(
                    "risk:" + snapshot["available_at"],
                    "risk_breach",
                    snapshot["available_at"],
                    priority=3,
                ),
                now,
            )
        self.store.evaluate_watches(self.pid, now, metrics, filings)
        pending = self.store.pending(self.pid, now)
        wake = any(
            e["kind"]
            in (
                "weekly_review",
                "initial_review",
                "breaking_news",
                "macro_release",
                "market_regime_change",
                "company_filing",
                "risk_breach",
                "risk_setting_invalid",
                "watch_fired",
                "source_refresh_failed",
            )
            for e in pending
        )
        if not wake:
            return {"state": "waiting", "pending": len(pending), "model_called": False}
        claim = self.store.claim(self.pid, now, lease_seconds=1800)
        if claim is None:
            return {"state": "already_running", "model_called": False}
        started = time.monotonic()
        try:
            output = self.handler(claim, snapshot)
        except Exception as exc:
            output = {
                "result": {
                    "status": "handler_error",
                    "error_type": type(exc).__name__,
                    "message": str(exc)[:200],
                },
                "watches": [],
            }
        completion = output.get(
            "completed_at", stamp(instant(now) + timedelta(seconds=time.monotonic() - started))
        )
        if refresh is not None:
            try:
                latest = refresh()
                if instant(latest["available_at"]) > instant(completion):
                    raise ValueError("future refreshed snapshot")
                if set(latest["symbols"]) != self.symbols:
                    raise ValueError("refreshed holdings differ")
                if latest.get("risk") != snapshot.get("risk"):
                    raise ValueError("risk setting changed during research")
                self.ingest_external_events(completion, latest)
            except (OSError, ValueError, TypeError, KeyError):
                self.store.ingest(
                    self.pid,
                    MarketEvent(
                        "refresh_failed:" + claim["run_id"],
                        "source_refresh_failed",
                        completion,
                        priority=2,
                    ),
                    completion,
                )
                latest = None
            if latest and set(latest["symbols"]) == self.symbols:
                for f in latest.get("filings", []):
                    if f["symbol"] in self.symbols and instant(f["available_at"]) <= instant(
                        completion
                    ):
                        self.store.ingest(
                            self.pid,
                            MarketEvent(
                                "filing:" + f["key"],
                                "company_filing",
                                f["available_at"],
                                f["symbol"],
                                1,
                            ),
                            completion,
                        )
                values = latest.get("metrics", {})
                if values.get("forecast_vol", 0) > values.get("risk_cap", float("inf")) and instant(
                    latest["available_at"]
                ) <= instant(completion):
                    self.store.ingest(
                        self.pid,
                        MarketEvent(
                            "risk:" + latest["available_at"],
                            "risk_breach",
                            latest["available_at"],
                            priority=3,
                        ),
                        completion,
                    )
        result = self.store.complete(
            claim,
            completion,
            output["result"],
            output.get("watches", []),
            sorted(self.symbols),
            metrics,
        )
        return {"state": result["reason"], "publication": result, "decision": output["result"]}

    def serve(self, provider, interval_seconds=30, stop_event=None, deadline=None):
        if not 0.1 <= interval_seconds <= 60:
            raise ValueError("poll interval must be <=60 seconds")
        stop_event = stop_event or Event()
        while not stop_event.is_set():
            now = datetime.now(UTC)
            if deadline and now >= instant(deadline):
                break
            try:
                snapshot = provider()
            except (OSError, ValueError):
                snapshot = None
            if snapshot is not None:
                self.poll(now, snapshot, refresh=provider)
            stop_event.wait(interval_seconds)


class SnapshotDecisionHandler:
    """Quantitative boundary plus optional agent-proposed follow-up conditions.

    A live data adapter publishes point-in-time forecasts and index references.
    No brokerage orders, remote scheduling, or arbitrary executable watch code.
    """

    def __init__(self, output_dir, client=None):
        self.output_dir = Path(output_dir)
        self.client = client

    def __call__(self, claim, snapshot):
        symbols = snapshot["symbols"]
        now = claim.get("started_at", snapshot["available_at"])
        if len(symbols) != len(set(symbols)):
            raise ValueError("duplicate holdings")
        cov = np.asarray(snapshot["annual_covariance"], dtype=float)
        try:
            risk = RiskSetting(**snapshot["risk"]).resolve(cov)
        except (ValueError, TypeError) as exc:
            return {
                "result": {"status": "invalid_risk_setting", "weights": None, "reason": str(exc)},
                "watches": [],
            }
        if not risk["valid"]:
            result = {"status": "risk_setting_below_floor", "risk": risk, "weights": None}
            watches = []
        else:
            from dataclasses import replace

            limit = replace(Limits(), annual_vol=risk["cap"])
            target = return_target(snapshot["nasdaq_reference"], risk["cap"])
            solution = optimize(snapshot["mu"], cov, snapshot["current_weights"], limit)
            result = {
                "status": solution.status,
                "risk": risk,
                "target": target,
                "solution": solution.to_dict(),
                "target_feasible": bool(
                    solution.net_expected_return is not None
                    and solution.net_expected_return >= target["horizon"]
                ),
            }
            menu = watch_menu(
                now, symbols, snapshot["metrics"], snapshot.get("future_sessions", [])
            )
            if self.client:
                self.client.snapshot = {
                    "trigger_reasons": [e["kind"] for e in claim["events"]],
                    "symbols": symbols,
                    "risk": risk,
                    "target": target,
                    "metrics": snapshot["metrics"],
                }
                watches, selection = self.client.register_followups(
                    menu, {"status": solution.status}
                )
                result["agent_followup"] = selection
            else:
                watches = default_watches(menu)
        dump(self.output_dir / (claim["run_id"] + ".json"), result)
        return {"result": result, "watches": watches}


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--sessions", type=Path, required=True, help="JSON list of market-session dates")
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--portfolio-id", required=True)
    p.add_argument("--now", help="One-shot replay time; omitted for the real clock")
    p.add_argument("--serve", action="store_true")
    p.add_argument("--research", choices=["none", "deterministic", "model"], default="none")
    p.add_argument("--until", help="Optional UTC shutdown deadline for serve mode")
    args = p.parse_args()

    def provider():
        return json.loads(args.snapshot.read_text(encoding="utf-8"))

    snapshot = provider()
    sessions = json.loads(args.sessions.read_text(encoding="utf-8"))
    store = EventStore(args.state)
    client = None
    if args.research == "none":
        handler = SnapshotDecisionHandler(args.state.parent / "decisions")
    else:
        from .cycle_agent import CycleClient
        from .cycle_data import CYCLE
        from .cycle_study import CycleData
        from .runtime_research import ResearchDecisionHandler

        client = (
            CycleClient(CYCLE, {"portfolio_id": args.portfolio_id, "mode": "runtime"})
            if args.research == "model"
            else None
        )
        handler = ResearchDecisionHandler(
            args.state.parent / "decisions", store, CycleData(), client
        )
    runtime = EventRuntime(store, sessions, args.portfolio_id, snapshot["symbols"], handler)
    if args.serve:
        runtime.serve(provider, deadline=args.until)
    else:
        print(json.dumps(runtime.poll(args.now or datetime.now(UTC), snapshot), ensure_ascii=False))
    if client:
        client.client.close()


if __name__ == "__main__":
    main()
