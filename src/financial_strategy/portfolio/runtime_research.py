"""Persistent research handler shared by real-clock event dispatch and replay data adapters."""

import json
from dataclasses import asdict, replace
from zoneinfo import ZoneInfo

import numpy as np

from .core import Fact, Limits
from .cycle_agent import default_watches, watch_menu
from .cycle_model import RiskSetting, return_target
from .cycle_study import research_cycle
from .runtime import SnapshotDecisionHandler
from .study import dump
from .triggers import instant


class ResearchDecisionHandler(SnapshotDecisionHandler):
    """Persist memory inside the published run, so stale workers cannot overwrite it."""

    def __init__(self, output_dir, store, data, client=None):
        super().__init__(output_dir, client)
        self.store = store
        self.data = data

    def __call__(self, claim, snapshot):
        symbols = snapshot["symbols"]
        now = claim.get("started_at", snapshot["available_at"])
        try:
            risk = RiskSetting(**snapshot["risk"]).resolve(snapshot["annual_covariance"])
        except (ValueError, TypeError) as exc:
            return {
                "result": {"status": "invalid_risk_setting", "weights": None, "reason": str(exc)}
            }
        if not risk["valid"]:
            return super().__call__(claim, snapshot)
        day = instant(now).astimezone(ZoneInfo("America/New_York")).date().isoformat()
        if day not in self.data.ds.dates:
            return {
                "result": {
                    "status": "data_unavailable",
                    "reason": "data adapter has no eligible session",
                }
            }
        t = self.data.ds.dates.index(day)
        with self.store.connection() as db:
            row = db.execute(
                "SELECT result FROM runs WHERE pid=? AND status='published' "
                "AND json_type(result,'$.research_state')='object' "
                "ORDER BY started_at DESC LIMIT 1",
                (claim["pid"],),
            ).fetchone()
        old = json.loads(row["result"]) if row else {}
        state = old.get("research_state", {})
        if state.get("as_of") and instant(state["as_of"]) > instant(now):
            raise ValueError("cannot rewind persistent research state")
        memory = {}
        for raw in state.get("facts", []):
            fact = Fact(**raw)
            memory[(fact.document_id, fact.category)] = fact
        inspected = set(state.get("inspected", []))
        current = np.asarray(snapshot["current_weights"], dtype=float)
        mu = np.asarray(snapshot["mu"], dtype=float)
        cov = np.asarray(snapshot["annual_covariance"], dtype=float)
        limits = replace(Limits(), annual_vol=risk["cap"])
        user = {"id": claim["pid"], "symbols": symbols}
        context = {
            "portfolio_id": claim["pid"],
            "date": day,
            "symbols": symbols,
            "risk_setting": risk,
            "metrics": snapshot["metrics"],
            "trigger_reasons": [e["kind"] for e in claim["events"]],
        }
        solution, memory, inspected, trace, used, accepted = research_cycle(
            self.data,
            user,
            t,
            current,
            mu,
            cov,
            limits,
            memory,
            inspected,
            self.client,
            context,
            as_of=now,
        )
        target = return_target(snapshot["nasdaq_reference"], risk["cap"])
        menu = watch_menu(now, symbols, snapshot["metrics"], snapshot.get("future_sessions", []))
        if self.client:
            self.client.snapshot = context
            watches, followup = self.client.register_followups(
                menu,
                {
                    "assignments": used,
                    "accepted_categories": sorted({a["fact"]["category"] for a in accepted}),
                },
            )
        else:
            watches = default_watches(menu)
            followup = {"source": "deterministic"}
        result = {
            "status": solution.status,
            "risk": risk,
            "target": target,
            "solution": solution.to_dict(),
            "target_feasible": bool(
                solution.net_expected_return is not None
                and solution.net_expected_return >= target["horizon"]
            ),
            "research": trace,
            "followup": followup,
            "research_state": {
                "as_of": now,
                "facts": [asdict(f) for f in memory.values()],
                "inspected": sorted(inspected),
            },
        }
        dump(self.output_dir / (claim["run_id"] + ".json"), result)
        return {"result": result, "watches": watches}
