"""State-machine, information-boundary and risk/target contracts for cycle v2."""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import numpy as np
import pytest

from financial_strategy.portfolio.cycle_model import RiskSetting, market_inputs, return_target
from financial_strategy.portfolio.triggers import (
    EventStore,
    MarketEvent,
    MarketScheduler,
    instant,
    stamp,
)

NOW = "2026-03-06T14:00:00+00:00"


def event(key="e", kind="company_filing"):
    return MarketEvent(key, kind, NOW, "A", 1)


def test_absolute_risk_floor_rejects_instead_of_clamping():
    covariance = np.diag([0.1, 0.2, 0.3, 0.4]) ** 2
    floor = float(np.quantile([0.1, 0.2, 0.3, 0.4], 0.25))
    low = RiskSetting("absolute", floor - 0.001).resolve(covariance)
    assert not low["valid"] and low["cap"] == pytest.approx(floor - 0.001)
    assert RiskSetting("absolute", floor).resolve(covariance)["valid"]
    with pytest.raises(ValueError):
        RiskSetting("relative", 0.9)
    assert RiskSetting(value=1.5).resolve(covariance)["cap"] == pytest.approx(floor * 1.5)


def test_higher_risk_increases_target_even_for_negative_nasdaq_forecast():
    reference = {"annual_return_forecast": -0.15, "annual_vol": 0.2, "horizon": 20}
    targets = [return_target(reference, r) for r in (0.15, 0.2, 0.3)]
    assert targets[0]["annual"] < targets[1]["annual"] < targets[2]["annual"]
    assert targets[0]["horizon"] < targets[1]["horizon"] < targets[2]["horizon"]
    assert targets[1]["annual"] == pytest.approx(-0.15)


def test_future_prices_do_not_change_current_nasdaq_inputs():
    rng = np.random.default_rng(329)
    close = np.cumprod(1 + rng.normal(0, 0.01, (330, 4)), axis=0) * 100
    index = np.cumprod(1 + rng.normal(0.0002, 0.01, 330)) * 1000
    before = market_inputs(close, index, 300)
    close[300:] *= 100
    index[300:] *= 0.01
    after = market_inputs(close, index, 300)
    assert np.array_equal(before[0], after[0]) and np.array_equal(before[1], after[1])
    assert before[2] == after[2]


def test_event_dedup_and_persistence(tmp_path):
    store = EventStore(tmp_path / "state.db")
    assert store.ingest("p", event(), NOW)
    assert not store.ingest("p", event(), NOW)
    reopened = EventStore(tmp_path / "state.db")
    assert len(reopened.pending("p", NOW)) == 1
    with pytest.raises(ValueError):
        store.ingest("p", event(), "2026-03-05T14:00:00+00:00")


def test_concurrent_claim_allows_only_one_active_run(tmp_path):
    store = EventStore(tmp_path / "state.db")
    store.ingest("p", event(), NOW)
    with ThreadPoolExecutor(max_workers=8) as pool:
        claims = list(pool.map(lambda _: store.claim("p", NOW), range(8)))
    assert sum(c is not None for c in claims) == 1


def test_new_event_during_research_blocks_stale_publication(tmp_path):
    store = EventStore(tmp_path / "state.db")
    store.ingest("p", event(), NOW)
    claim = store.claim("p", NOW)
    store.ingest("p", event("new"), NOW)
    outcome = store.complete(claim, NOW, {"weights": [0.5, 0.5]})
    assert not outcome["published"] and outcome["reason"] == "superseded"
    next_claim = store.claim("p", NOW)
    assert len(next_claim["events"]) == 2


def test_expired_lease_fences_old_worker(tmp_path):
    store = EventStore(tmp_path / "state.db")
    store.ingest("p", event(), NOW)
    old = store.claim("p", NOW, lease_seconds=1)
    later = stamp(instant(NOW) + timedelta(seconds=2))
    new = store.claim("p", later)
    assert new and new["run_id"] != old["run_id"]
    assert store.complete(old, later, {})["reason"] == "stale_lease"
    assert store.complete(new, later, {})["published"]


def test_date_watch_fires_once_and_survives_reopen(tmp_path):
    store = EventStore(tmp_path / "state.db")
    store.ingest("p", event(), NOW)
    claim = store.claim("p", NOW)
    watch = {
        "kind": "date",
        "due_at": "2026-03-09T13:00:00+00:00",
        "expires_at": "2026-03-20T13:00:00+00:00",
    }
    assert store.complete(claim, NOW, {}, [watch], ["A"])["registered"] == 1
    store = EventStore(tmp_path / "state.db")
    assert len(store.evaluate_watches("p", "2026-03-09T13:00:00+00:00", {})) == 1
    assert store.evaluate_watches("p", "2026-03-10T13:00:00+00:00", {}) == []


def test_metric_watch_needs_a_new_crossing(tmp_path):
    store = EventStore(tmp_path / "state.db")
    store.ingest("p", event(), NOW)
    claim = store.claim("p", NOW)
    watch = {
        "kind": "metric",
        "metric": "forecast_vol",
        "threshold": 0.2,
        "expires_at": "2026-03-20T13:00:00+00:00",
    }
    store.complete(claim, NOW, {}, [watch], ["A"], {"forecast_vol": 0.3})
    assert store.evaluate_watches("p", NOW, {"forecast_vol": 0.3}) == []
    assert store.evaluate_watches("p", NOW, {"forecast_vol": 0.1}) == []
    assert len(store.evaluate_watches("p", NOW, {"forecast_vol": 0.25})) == 1
    assert store.evaluate_watches("p", NOW, {"forecast_vol": 0.25}) == []


def test_filing_watch_ignores_old_and_future_documents(tmp_path):
    store = EventStore(tmp_path / "state.db")
    store.ingest("p", event(), NOW)
    claim = store.claim("p", NOW)
    watch = {"kind": "filing", "symbol": "A", "expires_at": "2026-03-20T13:00:00+00:00"}
    store.complete(claim, NOW, {}, [watch], ["A"])
    later = "2026-03-09T13:00:00+00:00"
    assert not store.evaluate_watches("p", later, {}, [{"symbol": "A", "available_at": NOW}])
    assert not store.evaluate_watches(
        "p", later, {}, [{"symbol": "A", "available_at": "2026-03-10T13:00:00+00:00"}]
    )
    assert (
        len(store.evaluate_watches("p", later, {}, [{"symbol": "A", "available_at": later}])) == 1
    )


def test_invalid_agent_watch_rejected_without_executable_code(tmp_path):
    store = EventStore(tmp_path / "state.db")
    store.ingest("p", event(), NOW)
    claim = store.claim("p", NOW)
    bad = {"kind": "python", "code": "arbitrary command", "expires_at": "2026-03-20T13:00:00+00:00"}
    result = store.complete(claim, NOW, {}, [bad], ["A"])
    assert result["published"] and len(result["rejected"]) == 1 and result["registered"] == 0


def test_scheduler_respects_sessions_dst_and_idempotence(tmp_path):
    store = EventStore(tmp_path / "state.db")
    scheduler = MarketScheduler(store, ["2026-03-06", "2026-03-09"])
    assert scheduler.tick("p", "2026-03-06T13:59:00+00:00") == []
    assert scheduler.tick("p", "2026-03-06T14:00:00+00:00")
    assert scheduler.tick("p", "2026-03-06T15:00:00+00:00") == []
    assert scheduler.tick("p", "2026-03-07T14:00:00+00:00") == []
    events = scheduler.tick("p", "2026-03-09T13:00:00+00:00")
    assert {e.kind for e in events} == {"daily_check", "weekly_review"}


def test_runtime_only_calls_handler_on_due_trigger(tmp_path):
    from financial_strategy.portfolio.runtime import EventRuntime

    store = EventStore(tmp_path / "state.db")
    calls = []

    def handler(claim, snapshot):
        calls.append(claim)
        return {
            "result": {"status": "held"},
            "watches": [
                {
                    "kind": "date",
                    "due_at": "2026-03-10T13:00:00+00:00",
                    "expires_at": "2026-03-20T13:00:00+00:00",
                }
            ],
        }

    runtime = EventRuntime(store, ["2026-03-06", "2026-03-09", "2026-03-10"], "p", ["A"], handler)
    snapshot = {"available_at": NOW, "symbols": ["A"], "metrics": {}}
    # First available market week creates a weekly review once.
    assert runtime.poll(NOW, snapshot)["state"] == "published"
    assert runtime.poll(NOW, snapshot)["state"] == "waiting"
    assert runtime.poll("2026-03-10T13:00:00+00:00", snapshot)["state"] == "published"
    assert len(calls) == 2


def test_runtime_refresh_blocks_publication_when_new_filing_arrives(tmp_path):
    from financial_strategy.portfolio.runtime import EventRuntime

    store = EventStore(tmp_path / "state.db")
    runtime = EventRuntime(
        store,
        ["2026-03-06"],
        "p",
        ["A"],
        lambda claim, snapshot: {"result": {"status": "proposed"}, "watches": []},
    )
    snapshot = {"available_at": NOW, "symbols": ["A"], "metrics": {}}
    newer = dict(snapshot, filings=[{"key": "new", "symbol": "A", "available_at": NOW}])
    result = runtime.poll(NOW, snapshot, refresh=lambda: newer)
    assert result["state"] == "superseded"
    assert len(store.pending("p", NOW)) >= 2


def test_runtime_handler_failure_does_not_leave_permanent_running_lock(tmp_path):
    from financial_strategy.portfolio.runtime import EventRuntime

    store = EventStore(tmp_path / "state.db")

    def fail(claim, snapshot):
        raise RuntimeError("temporary test failure")

    runtime = EventRuntime(store, ["2026-03-06"], "p", ["A"], fail)
    snapshot = {"available_at": NOW, "symbols": ["A"], "metrics": {}}
    result = runtime.poll(NOW, snapshot)
    assert result["decision"]["status"] == "handler_error"
    assert not any(r["status"] == "running" for r in store.snapshot("p")["runs"])


@pytest.mark.parametrize("with_source", [True, False])
def test_new_study_budget_isolated_and_deadline_allows_only_cached_replay(
    tmp_path, monkeypatch, with_source
):
    import hashlib
    import json

    from financial_strategy.portfolio.live import PaidClient

    if with_source:
        monkeypatch.setenv("PORTFOLIO_SOURCE_ROOT", str(tmp_path))
    else:
        monkeypatch.delenv("PORTFOLIO_SOURCE_ROOT", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-credential-not-sent")
    lab = tmp_path / "new_round"
    lab.mkdir()
    preflight = {
        "model": {
            "id": "test",
            "pricing": {"prompt": "0.000001", "completion": "0.000001"},
            "supported_parameters": [],
        },
        "deadline_utc": "2000-01-01T00:00:00+00:00",
    }
    (lab / "provider_preflight.json").write_text(json.dumps(preflight), encoding="utf-8")
    client = PaidClient(lab=lab)
    assert client.ledger.path == lab / "cost_ledger.json"
    with pytest.raises(RuntimeError, match="time limit"):
        client.call([])
    request = {
        "model": "test",
        "messages": [],
        "max_tokens": 1800,
        "provider": {"require_parameters": True},
    }
    h = hashlib.sha256(json.dumps(request, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    cached = {"choices": [{"message": {"content": "{}"}}]}
    (client.cache / (h + ".json")).write_text(json.dumps(cached), encoding="utf-8")
    assert client.call([]) == cached
    assert client.ledger.read()["spent_usd"] == 0
    client.client.close()


def test_public_handler_rejects_absolute_setting_below_hard_floor(tmp_path):
    from financial_strategy.portfolio.runtime import SnapshotDecisionHandler

    handler = SnapshotDecisionHandler(tmp_path)
    snapshot = {
        "symbols": ["A", "B", "C", "D"],
        "available_at": NOW,
        "annual_covariance": (np.eye(4) * 0.09).tolist(),
        "risk": {"mode": "absolute", "value": 0.1},
    }
    result = handler({"run_id": "test"}, snapshot)
    assert result["result"]["status"] == "risk_setting_below_floor"
    assert result["result"]["weights"] is None and result["watches"] == []


def test_same_watch_dimension_coalesces_to_latest_proposal(tmp_path):
    store = EventStore(tmp_path / "state.db")
    store.ingest("p", event(), NOW)
    claim = store.claim("p", NOW)
    early = {
        "kind": "date",
        "due_at": "2026-03-09T13:00:00+00:00",
        "expires_at": "2026-03-20T13:00:00+00:00",
    }
    later = dict(early, due_at="2026-03-10T13:00:00+00:00")
    result = store.complete(claim, NOW, {}, [early, later], ["A"])
    assert result["registered"] == 1 and result["coalesced"] == 1
    assert not store.evaluate_watches("p", "2026-03-09T13:00:00+00:00", {})
    assert len(store.evaluate_watches("p", "2026-03-10T13:00:00+00:00", {})) == 1


def test_runtime_refresh_failure_requeues_instead_of_publishing(tmp_path):
    from financial_strategy.portfolio.runtime import EventRuntime

    store = EventStore(tmp_path / "state.db")
    runtime = EventRuntime(
        store,
        ["2026-03-06"],
        "p",
        ["A"],
        lambda claim, snapshot: {"result": {"status": "proposed"}, "watches": []},
    )
    snapshot = {"available_at": NOW, "symbols": ["A"], "metrics": {}}

    def unavailable():
        raise OSError("feed temporarily unavailable")

    result = runtime.poll(NOW, snapshot, refresh=unavailable)
    assert result["state"] == "superseded"
    later = "2026-03-06T14:00:01+00:00"
    assert any(e["kind"] == "source_refresh_failed" for e in store.pending("p", later))


def test_persistent_research_loads_only_published_memory(tmp_path, monkeypatch):
    import types

    from financial_strategy.portfolio import runtime_research
    from financial_strategy.portfolio.core import Fact, Solution

    store = EventStore(tmp_path / "state.db")
    old_fact = Fact("old", "buyback", "repurchase program", 0, 18, "hash")
    store.ingest("p", event("first"), NOW)
    first = store.claim("p", NOW)
    store.complete(
        first,
        NOW,
        {
            "research_state": {
                "as_of": "2026-03-05T14:00:00+00:00",
                "facts": [old_fact.__dict__],
                "inspected": ["old-question"],
            }
        },
    )
    store.ingest("p", event("second"), NOW)
    stale = store.claim("p", NOW)
    store.ingest("p", event("third"), NOW)
    store.complete(
        stale, NOW, {"research_state": {"as_of": NOW, "facts": [], "inspected": ["wrong"]}}
    )
    claim = store.claim("p", NOW)

    def fake_research(
        data, user, t, current, mu, cov, limits, memory, inspected, client, context, as_of=None
    ):
        assert set(memory) == {("old", "buyback")}
        assert inspected == {"old-question"}
        solution = Solution("optimal", [0.25] * 4, 0.1, 0.002, 0.0, 0.0, 0.1)
        return solution, memory, inspected, [], 0, []

    monkeypatch.setattr(runtime_research, "research_cycle", fake_research)
    data = types.SimpleNamespace(ds=types.SimpleNamespace(dates=["2026-03-06"]))
    handler = runtime_research.ResearchDecisionHandler(tmp_path / "out", store, data)
    snapshot = {
        "available_at": NOW,
        "symbols": ["A", "B", "C", "D"],
        "annual_covariance": (np.eye(4) * 0.04).tolist(),
        "current_weights": [0.25] * 4,
        "mu": [0.002] * 4,
        "risk": {"mode": "relative", "value": 1.0},
        "nasdaq_reference": {"annual_return_forecast": 0.1, "annual_vol": 0.2, "horizon": 20},
        "metrics": {"risk_cap": 0.2, "target_shortfall": 0.001},
        "future_sessions": [],
    }
    result = handler(claim, snapshot)
    assert result["result"]["research_state"]["facts"][0]["document_id"] == "old"
    assert result["result"]["target_feasible"] is False


def test_research_memory_time_comparison_uses_actual_instants(tmp_path):
    import types

    from financial_strategy.portfolio.runtime_research import ResearchDecisionHandler

    store = EventStore(tmp_path / "state.db")
    store.ingest("p", event("first"), NOW)
    first = store.claim("p", NOW)
    store.complete(
        first, NOW, {"research_state": {"as_of": "2026-03-06T09:30:00-05:00", "facts": []}}
    )
    store.ingest("p", event("second"), NOW)
    claim = store.claim("p", NOW)
    data = types.SimpleNamespace(ds=types.SimpleNamespace(dates=["2026-03-06"]))
    handler = ResearchDecisionHandler(tmp_path / "out", store, data)
    snapshot = {
        "available_at": NOW,
        "symbols": ["A", "B", "C", "D"],
        "annual_covariance": (np.eye(4) * 0.04).tolist(),
        "risk": {"mode": "relative", "value": 1.0},
    }
    with pytest.raises(ValueError, match="rewind"):
        handler(claim, snapshot)


def test_user_cannot_bypass_hard_floor_by_lowering_system_quantile():
    with pytest.raises(ValueError, match="system policy"):
        RiskSetting(mode="absolute", value=0.1, quantile=0.01)


def test_watch_firing_and_event_enqueue_roll_back_together(tmp_path, monkeypatch):
    store = EventStore(tmp_path / "state.db")
    store.ingest("p", event(), NOW)
    claim = store.claim("p", NOW)
    watch = {
        "kind": "date",
        "due_at": "2026-03-09T13:00:00+00:00",
        "expires_at": "2026-03-20T13:00:00+00:00",
    }
    store.complete(claim, NOW, {}, [watch], ["A"])
    original = store._ingest_in_transaction

    def fail_after_enqueue(db, pid, event):
        original(db, pid, event)
        raise OSError("injected interruption before transaction commit")

    monkeypatch.setattr(store, "_ingest_in_transaction", fail_after_enqueue)
    later = "2026-03-09T13:00:00+00:00"
    with pytest.raises(OSError, match="injected interruption"):
        store.evaluate_watches("p", later, {})
    snapshot = store.snapshot("p")
    assert snapshot["watches"][0]["active"] == 1
    assert snapshot["watches"][0]["fires"] == 0
    assert not any(e["kind"] == "watch_fired" for e in snapshot["events"])
    monkeypatch.setattr(store, "_ingest_in_transaction", original)
    assert len(store.evaluate_watches("p", later, {})) == 1
    assert len(store.pending("p", later)) == 1


def test_research_prompt_uses_actual_controller_turn_limit():
    from types import SimpleNamespace

    from financial_strategy.portfolio.live import PaidClient

    seen = []

    def finish(messages, tools):
        seen.append(messages[0]["content"])
        return {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "id": "done",
                                "function": {
                                    "name": "finish",
                                    "arguments": '{"reason":"no evidence"}',
                                },
                            }
                        ]
                    }
                }
            ]
        }

    client = SimpleNamespace(call=finish)
    _, _, trace = PaidClient.research(
        client, {"id": "test", "symbol": "A", "documents": []}, NOW, max_turns=1
    )
    assert "at most 1 model turns" in seen[0]
    assert trace["finished"] and trace["turn_limit"] == 1


def test_external_macro_and_held_news_events_wake_and_deduplicate(tmp_path):
    from financial_strategy.portfolio.runtime import EventRuntime

    store = EventStore(tmp_path / "state.db")
    calls = []

    def handler(claim, snapshot):
        calls.append(claim)
        return {"result": {"status": "reviewed"}}

    runtime = EventRuntime(store, ["2026-03-06"], "p", ["A"], handler)
    snapshot = {"available_at": NOW, "symbols": ["A"], "metrics": {}}
    runtime.poll(NOW, snapshot)
    later = "2026-03-06T14:10:00+00:00"
    snapshot["events"] = [
        {"key": "macro:release", "kind": "macro_release", "available_at": later},
        {"key": "news:A", "kind": "breaking_news", "symbol": "A", "available_at": later},
        {"key": "news:B", "kind": "breaking_news", "symbol": "B", "available_at": later},
        {"key": "future", "kind": "macro_release", "available_at": "2026-03-09T13:00:00+00:00"},
    ]
    assert runtime.poll(later, snapshot)["state"] == "published"
    assert {e["kind"] for e in calls[-1]["events"]} == {"macro_release", "breaking_news"}
    assert len(calls[-1]["events"]) == 2
    assert runtime.poll(later, snapshot)["state"] == "waiting"
    assert len(calls) == 2


def test_external_event_arriving_during_research_fences_publication(tmp_path):
    from financial_strategy.portfolio.runtime import EventRuntime

    store = EventStore(tmp_path / "state.db")
    runtime = EventRuntime(
        store,
        ["2026-03-06"],
        "p",
        ["A"],
        lambda claim, snapshot: {"result": {"status": "proposed"}},
    )
    snapshot = {"available_at": NOW, "symbols": ["A"], "metrics": {}}
    latest = dict(
        snapshot, events=[{"key": "macro:new", "kind": "macro_release", "available_at": NOW}]
    )
    assert runtime.poll(NOW, snapshot, refresh=lambda: latest)["state"] == "superseded"


@pytest.mark.parametrize(
    "change", [{"symbols": ["B"]}, {"available_at": "2099-01-01T00:00:00+00:00"}]
)
def test_invalid_refresh_cannot_publish_old_decision(tmp_path, change):
    from financial_strategy.portfolio.runtime import EventRuntime

    store = EventStore(tmp_path / "state.db")
    runtime = EventRuntime(
        store,
        ["2026-03-06"],
        "p",
        ["A"],
        lambda claim, snapshot: {"result": {"status": "proposed"}},
    )
    snapshot = {"available_at": NOW, "symbols": ["A"], "metrics": {}}
    latest = dict(snapshot, **change)
    result = runtime.poll(NOW, snapshot, refresh=lambda: latest)
    assert result["state"] == "superseded"
    assert not any(r["status"] == "running" for r in store.snapshot("p")["runs"])


def test_changed_absolute_setting_below_floor_is_rejected_without_waiting_for_weekly_review(
    tmp_path,
):
    from financial_strategy.portfolio.runtime import EventRuntime, SnapshotDecisionHandler

    store = EventStore(tmp_path / "state.db")
    runtime = EventRuntime(
        store,
        ["2026-03-06", "2026-03-09", "2026-03-10"],
        "p",
        ["A", "B", "C", "D"],
        SnapshotDecisionHandler(tmp_path / "out"),
    )
    # Consume the week's review separately; there is no filing, watch or risk breach.
    scheduler = MarketScheduler(store, runtime.scheduler.sessions)
    scheduler.tick("p", "2026-03-09T13:00:00+00:00")
    claim = store.claim("p", "2026-03-09T13:00:00+00:00")
    store.complete(claim, "2026-03-09T13:00:00+00:00", {})
    now = "2026-03-10T13:00:00+00:00"
    snapshot = {
        "available_at": now,
        "symbols": ["A", "B", "C", "D"],
        "annual_covariance": (np.eye(4) * 0.09).tolist(),
        "risk": {"mode": "absolute", "value": 0.2},
        "metrics": {"forecast_vol": 0.15, "risk_cap": 0.2},
    }
    result = runtime.poll(now, snapshot)
    assert result["decision"]["status"] == "risk_setting_below_floor"
    assert result["decision"]["weights"] is None
    assert runtime.poll(now, snapshot)["state"] == "waiting"


def test_runtime_risk_breach_wakes_outside_weekly_review(tmp_path):
    from financial_strategy.portfolio.runtime import EventRuntime

    store = EventStore(tmp_path / "state.db")
    runtime = EventRuntime(
        store,
        ["2026-03-06", "2026-03-09", "2026-03-10"],
        "p",
        ["A"],
        lambda claim, snapshot: {"result": {"status": "reviewed"}},
    )
    now = "2026-03-09T13:00:00+00:00"
    snapshot = {"available_at": now, "symbols": ["A"], "metrics": {}}
    runtime.poll(now, snapshot)
    later = "2026-03-10T13:00:00+00:00"
    snapshot = dict(snapshot, available_at=later, metrics={"forecast_vol": 0.3, "risk_cap": 0.2})
    assert runtime.poll(later, snapshot)["state"] == "published"
    assert runtime.poll(later, snapshot)["state"] == "waiting"


def test_quantile_floor_acceptance_does_not_bypass_portfolio_feasibility():
    from dataclasses import replace

    from financial_strategy.portfolio.core import Limits, optimize

    # Five high-volatility holdings must each retain at least 2% weight.
    # Their variance contribution alone is 5 * (0.02 * 5)^2 = 0.05,
    # exceeding the Q25 floor's squared cap of 0.1^2 = 0.01.
    covariance = np.diag(np.array([0.1, 0.1, 0.1, 5, 5, 5, 5, 5]) ** 2)
    setting = RiskSetting(value=1).resolve(covariance)
    assert setting["valid"] and setting["floor"] == pytest.approx(0.1)
    solution = optimize(
        np.zeros(8), covariance, np.full(8, 0.125), replace(Limits(), annual_vol=setting["cap"])
    )
    assert solution.status == "infeasible" and solution.weights is None


def test_ledger_retries_transient_windows_lock_permission_error(tmp_path, monkeypatch):
    from financial_strategy.portfolio import live

    ledger = live.DollarLedger(tmp_path / "cost.json")
    original = live.os.open
    attempts = []

    def temporary_sharing_error(path, flags):
        attempts.append(path)
        if len(attempts) <= 2:
            raise PermissionError("transient Windows sharing violation")
        return original(path, flags)

    monkeypatch.setattr(live.os, "open", temporary_sharing_error)
    key = ledger.reserve(0.1, "test")
    ledger.settle(key, 0.03, "completed")
    assert len(attempts) >= 4
    assert ledger.read()["spent_usd"] == pytest.approx(0.03)
    assert ledger.read()["holds"] == {}


def test_concurrent_ledger_instances_share_lock_and_reconcile(tmp_path):
    from financial_strategy.portfolio.live import DollarLedger

    path = tmp_path / "cost.json"
    original = DollarLedger(path)
    ledgers = [DollarLedger(path) for _ in range(8)]
    assert all(ledger.thread_lock is original.thread_lock for ledger in ledgers)

    def spend(ledger):
        for _ in range(10):
            key = ledger.reserve(0.02, "concurrent-test")
            ledger.settle(key, 0.01, "completed")

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(spend, ledgers))
    state = original.read()
    assert state["spent_usd"] == pytest.approx(0.8)
    assert state["holds"] == {}
    assert len(state["events"]) == 160


def test_intraday_research_uses_actual_cutoff_and_filters_future_document_spans(monkeypatch):
    from types import SimpleNamespace

    from financial_strategy.portfolio import cycle_study
    from financial_strategy.portfolio.core import Limits, Solution

    now = "2026-03-06T19:00:00+00:00"
    known = SimpleNamespace(document_id="known", available_at="2026-03-06T18:00:00+00:00")
    future = SimpleNamespace(document_id="future", available_at="2026-03-06T20:00:00+00:00")
    question = {"id": "A:event", "symbol": "A", "age": 0, "documents": [known, future]}
    ds = SimpleNamespace(
        dates=["2026-03-06"], documents={}, candidates=lambda symbols, t: [question]
    )
    data = SimpleNamespace(
        ds=ds, doc_day={}, model=SimpleNamespace(beta=np.zeros(1), se=np.zeros(1))
    )
    solution = Solution("optimal", [0.25] * 4, 0.1, 0.002, 0, 0, 0.1)
    monkeypatch.setattr(cycle_study, "compile_facts", lambda *args: ({}, [], []))
    monkeypatch.setattr(cycle_study, "optimize", lambda *args: solution)
    monkeypatch.setattr(
        cycle_study, "scenario_priority", lambda *args: {"regret": 0.01, "score": 1}
    )
    observed = []

    def research(q, cutoff, max_turns):
        observed.append((cutoff, [d.document_id for d in q["documents"]]))
        return [], set(), {"calls": []}

    client = SimpleNamespace(
        choose=lambda *args: {"action": "research", "question_id": "A:event"}, research=research
    )
    cycle_study.research_cycle(
        data,
        {"symbols": ["A", "B", "C", "D"]},
        0,
        np.full(4, 0.25),
        np.zeros(4),
        np.eye(4),
        Limits(),
        {},
        set(),
        client,
        {},
        as_of=now,
    )
    assert observed == [(now, ["known"])]


def test_new_portfolio_initializes_midweek_without_waiting_for_next_monday(tmp_path):
    from financial_strategy.portfolio.runtime import EventRuntime

    now = "2026-03-11T13:00:00+00:00"
    store = EventStore(tmp_path / "state.db")
    calls = []

    def handler(claim, snapshot):
        calls.append(claim)
        return {"result": {"status": "initialized"}}

    runtime = EventRuntime(store, ["2026-03-09", "2026-03-10", "2026-03-11"], "p", ["A"], handler)
    snapshot = {"available_at": now, "symbols": ["A"], "metrics": {}}
    assert runtime.poll(now, snapshot)["state"] == "published"
    assert "initial_review" in {e["kind"] for e in calls[0]["events"]}
    assert "weekly_review" not in {e["kind"] for e in calls[0]["events"]}
    assert runtime.poll(now, snapshot)["state"] == "waiting"
    assert len(calls) == 1


def test_paid_client_honors_separate_supplement_authorization(tmp_path, monkeypatch):
    import json

    from financial_strategy.portfolio.live import DollarLedger, PaidClient

    monkeypatch.delenv("PORTFOLIO_SOURCE_ROOT", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-sent")
    main = DollarLedger(tmp_path / "main.json", cap=20)
    lab = tmp_path / "supplement"
    lab.mkdir()
    (lab / "provider_preflight.json").write_text(
        json.dumps(
            {
                "model": {
                    "id": "test",
                    "pricing": {"prompt": "0.000001", "completion": "0.000001"},
                    "supported_parameters": [],
                },
                "budget_cap_usd": 10,
                "deadline_utc": "2000-01-01T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )
    client = PaidClient(lab=lab)
    assert client.ledger.cap == 10 and client.ledger.read()["cap_usd"] == 10
    assert main.read()["cap_usd"] == 20 and main.read()["spent_usd"] == 0
    with pytest.raises(RuntimeError, match="time limit"):
        client.call([])
    client.client.close()
