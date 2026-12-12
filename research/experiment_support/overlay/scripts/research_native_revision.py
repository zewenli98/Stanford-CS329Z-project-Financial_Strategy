"""Evaluate the original guided research roles through an isolated, metered adapter."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from threading import Lock
from unittest.mock import patch
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
import polars as pl
from backfill_fomc_statements import parse_article
from research_openrouter import (
    ENDPOINT,
    MAX_REQUEST_BYTES,
    MODEL_RATES,
    NANOS_PER_DOLLAR,
    OpenRouterResearch,
    _clean_usage,
    _money_nanos,
    _reservation_nanos,
    _wire,
)

ROOT = Path(__file__).resolve().parents[1]
# The shared virtualenv has the original checkout installed as editable.
sys.path.insert(0, str(ROOT / "src"))

from financial_strategy.adaptive import service  # noqa: E402
from financial_strategy.adaptive.agents import ResearchAgentSuite  # noqa: E402
from financial_strategy.adaptive.config import load_adaptive_config  # noqa: E402
from financial_strategy.adaptive.models import WorkerAction  # noqa: E402
from financial_strategy.adaptive.tools import OpaqueToolView  # noqa: E402
from financial_strategy.data.calendar import TradingCalendar  # noqa: E402
from financial_strategy.data.providers import LocalEvidenceProvider, _load_documents  # noqa: E402
from financial_strategy.errors import StrategyError  # noqa: E402
from financial_strategy.llm.cache import AtomicJsonCache  # noqa: E402
from financial_strategy.llm.client import LiveClient  # noqa: E402
from financial_strategy.schemas import EvidenceRecord, MacroEvidenceRecord  # noqa: E402

OUTPUT = ROOT / "research_runs/native_guided"
MODEL = "openai/gpt-5.6-luna"
DATE_LIMIT_USD = 1.75
COMPANY_TYPES = {"sec_filing"}
COMPANY_HOSTS = {"www.sec.gov"}
MACRO_HOSTS = {"www.federalreserve.gov", "www.bls.gov", "fred.stlouisfed.org"}
ACCOUNT_FIELDS = {
    "current_holdings",
    "current_cash",
    "current_cash_dollars",
    "current_nav",
    "user_goals",
    "user_targets",
    "portfolio_weights",
    "account_id",
    "user_id",
    "trade_history",
}
SCHEMA_ERROR_KEYWORDS = (
    "response_format",
    "sourcespan",
    "enum",
    "anyof",
    "const",
    "required",
    "maxlength",
    "minlength",
    "additionalproperties",
    "valid schema",
    "unsupported",
    "type",
    "quote",
    "too long",
)


def _local_error(request, status, code):
    return httpx.Response(status, request=request, json={"error": {"message": code}})


def _has_account_fields(value) -> bool:
    if isinstance(value, dict):
        return bool(ACCOUNT_FIELDS.intersection(value)) or any(
            map(_has_account_fields, value.values())
        )
    if isinstance(value, list):
        return any(map(_has_account_fields, value))
    return False


def _provider_error_fields(status: int, body: dict) -> dict:
    error = body.get("error")
    error = error if isinstance(error, dict) else {}
    details = json.dumps(error, ensure_ascii=False).lower()
    code = error.get("code")
    if type(code) is not int and not (
        isinstance(code, str) and re.fullmatch(r"[A-Za-z0-9_]{1,45}", code)
    ):
        code = None
    return {
        "http_status": status,
        "provider_error_code": code,
        "schema_keyword_flags": [name for name in SCHEMA_ERROR_KEYWORDS if name in details],
    }


def _historical_quote_schema(schema: dict, role_input: dict) -> None:
    """Reproduce the pre-fix provider wire for the original diagnostic arm only."""
    spans = [
        item["result"]["span"] for item in role_input.get("observations", [])
        if isinstance(item.get("result"), dict) and "span" in item["result"]
    ]
    if spans and "SourceSpan" in schema.get("$defs", {}):
        keys = ("evidence_id", "start", "end", "quote")
        schema["$defs"]["SourceSpan"] = {"anyOf": [
            {
                "type": "object", "additionalProperties": False,
                "properties": {
                    key: {"type": "integer" if key in {"start", "end"} else "string",
                          "enum": [span[key]]}
                    for key in keys
                },
                "required": list(keys),
            }
            for span in spans
        ]}


class NativeTransport:
    """Forward the branch's native SDK payload after two conservative reservations."""

    def __init__(
        self, shared: OpenRouterResearch | None, limit: float = DATE_LIMIT_USD, *, compatible=False,
        production_wire=False,
    ):
        self.shared = shared
        self.limit = _money_nanos(limit)
        self.lock = Lock()
        self.held = 0
        self.paid_attempts = 0
        self.cap_violation = False
        self.wire_checks = []
        self.provider_errors = []
        self.compatible = compatible
        self.production_wire = production_wire

    def _admit(self, reservation: int) -> bool:
        with self.lock:
            if self.cap_violation or self.held + reservation > self.limit:
                return False
            self.held += reservation
            return True

    def _settle(self, reservation: int, charged: int | None) -> None:
        if charged is not None:
            with self.lock:
                self.held += charged - reservation
                self.cap_violation |= charged > reservation

    def request(self, request: httpx.Request) -> httpx.Response:
        if request.method != "POST" or str(request.url) != ENDPOINT:
            return _local_error(request, 403, "unrecognized_native_endpoint")
        try:
            payload = json.loads(request.content)
            model = payload["model"]
            messages = payload["messages"]
            schema = payload["response_format"]["json_schema"]["schema"]
            ceiling = payload.get("max_completion_tokens", payload.get("max_tokens"))
        except (KeyError, TypeError, ValueError):
            return _local_error(request, 400, "unrecognized_native_request")
        if (
            model != MODEL
            or type(ceiling) is not int
            or not 1 <= ceiling <= 8192
            or schema.get("type") != "object"
            or [m.get("role") for m in messages] != ["system", "user"]
            or any(not isinstance(m.get("content"), str) for m in messages)
            or payload.get("stream", False)
            or payload.get("n", 1) != 1
        ):
            return _local_error(request, 400, "unexpected_native_request_limits")
        try:
            role_input = json.loads(messages[1]["content"])
        except ValueError:
            return _local_error(request, 400, "native_role_input_json_required")
        if (
            not isinstance(role_input, dict)
            or role_input.get("_workflow") != "adaptive_range_v1"
            or _has_account_fields(role_input)
        ):
            return _local_error(request, 400, "only_public_range_research_payloads_allowed")
        terminal = role_input.get("final_action_required") is True
        static_terminal = self.compatible and terminal
        if (
            not self.production_wire
            and not static_terminal
            and payload["response_format"]["json_schema"].get("name") == "WorkerAction"
        ):
            _historical_quote_schema(schema, role_input)
        rates = MODEL_RATES[model]
        # Keep role content, tokens, schema, and sampling as built by LiveClient. Pin routing
        # to the priced provider to make the shared dollar reservation enforceable.
        payload["provider"] = {
            "only": ["openai"],
            "require_parameters": True,
            "allow_fallbacks": False,
            "max_price": {"prompt": rates[0], "completion": rates[1], "request": 0},
        }
        wire = _wire(payload)
        if len(wire) > MAX_REQUEST_BYTES:
            return _local_error(request, 400, "native_request_exceeds_metered_byte_limit")
        reservation = _reservation_nanos(len(wire), ceiling, rates)
        with self.lock:
            self.wire_checks.append(
                {
                    "schema": payload["response_format"]["json_schema"].get("name"),
                    "schema_requires_strict": payload["response_format"]["json_schema"].get(
                        "strict"
                    ),
                    "wire_bytes": len(wire),
                    "completion_limit": ceiling,
                    "reserved_usd": reservation / NANOS_PER_DOLLAR,
                    "wire_sha256": hashlib.sha256(wire).hexdigest(),
                    "terminal": terminal,
                    "adapted_terminal_schema": static_terminal,
                    "worker_wire_mode": "production" if self.production_wire else "historical",
                    "source_span_anyof": "anyOf" in schema.get("$defs", {}).get("SourceSpan", {}),
                }
            )
        if self.shared is None:
            return _local_error(request, 400, "dry_native_transport")
        if not self._admit(reservation):
            return _local_error(request, 400, "native_date_budget_exhausted")
        digest = hashlib.sha256(b"native-sdk-wire-v1\0" + wire).hexdigest()
        prior = self.shared._reserve(digest, model, reservation)
        if prior is not None:
            self._settle(reservation, 0)
            if prior["status"] == "cached":
                return httpx.Response(200, request=request, json=prior["data"])
            return _local_error(request, 400, str(prior["status"]))
        with self.lock:
            self.paid_attempts += 1
        try:
            response = httpx.post(
                ENDPOINT,
                content=wire,
                headers={
                    "Authorization": f"Bearer {self.shared._key}",
                    "Content-Type": "application/json",
                },
                follow_redirects=False,
                timeout=httpx.Timeout(45, connect=10),
            )
            body = response.json()
            if not isinstance(body, dict):
                raise ValueError("invalid response envelope")
        except (httpx.HTTPError, ValueError):
            self.shared._finish(digest, "native_billing_unknown")
            return _local_error(request, 502, "native_billing_unknown")
        generation_id = body.get("id")
        if not isinstance(generation_id, str) or not re.fullmatch(
            r"gen-[a-zA-Z0-9_-]{1,115}", generation_id
        ):
            generation_id = None
        charge, usage = _clean_usage(body)
        self._settle(reservation, charge)
        if response.is_error:
            error_fields = _provider_error_fields(response.status_code, body)
            with self.lock:
                self.provider_errors.append({"terminal": terminal, **error_fields})
        if charge is None:
            # Opt-in for experiments that fully validate an unpriced success. Keep
            # the entire durable reservation, including when replaying this body.
            validate = getattr(self, "validate_unpriced_body", None)
            if response.is_success and validate is not None:
                try:
                    validate(payload, body)
                except (KeyError, ValueError, TypeError):
                    pass
                else:
                    self.shared._finish(digest, "native_ok_billing_unknown", usage=usage,
                                        generation_id=generation_id, data=body)
                    return httpx.Response(200, request=request, json=body)
            status = (
                f"native_http_{response.status_code}_billing_unknown"
                if response.is_error
                else "native_billing_unknown"
            )
            self.shared._finish(digest, status, usage=usage, generation_id=generation_id)
            return _local_error(request, 502, "native_billing_unknown")
        if charge > reservation:
            self.shared._finish(digest, "native_reservation_exceeded", charge, usage, generation_id)
            return _local_error(request, 400, "native_reservation_exceeded")
        if response.is_error:
            status = f"native_http_{response.status_code}"
            self.shared._finish(digest, status, charge, usage, generation_id)
            return _local_error(request, response.status_code, status)
        self.shared._finish(digest, "native_ok", charge, usage, generation_id, body)
        return httpx.Response(200, request=request, json=body)


class MeteredNativeClient(LiveClient):
    """Keep the native formatter, parser, cache, and record/replay paths."""

    def __init__(self, config, channel: httpx.Client, *, compatible=False):
        self.config = config
        self.compatible = compatible
        self.cache = AtomicJsonCache(config.cache_path)
        self.recordings = AtomicJsonCache(config.recordings_path)
        self._model_kwargs = {
            "api_key": "native-metered-adapter",
            "base_url": "https://openrouter.ai/api/v1",
            "http_client": channel,
        }

    def generate(self, role, payload, schema, *, attempt_type="initial"):
        result = super().generate(role, payload, schema, attempt_type=attempt_type)
        if self.compatible and schema is WorkerAction and payload.get("final_action_required"):
            allowed = {
                _wire(item["result"]["span"])
                for item in payload.get("observations", [])
                if isinstance(item.get("result"), dict) and "span" in item["result"]
            }
            used = {
                _wire(span.model_dump(mode="json"))
                for card in result.response.cards
                for span in card.source_spans
            }
            if not used <= allowed:
                raise StrategyError(
                    "UNREAD_COMPATIBILITY_SPAN", "terminal citation differs from read span"
                )
        return result


class MemoizedOpaqueToolView(OpaqueToolView):
    """Cache pure views of the immutable daily snapshot and preserve return value ownership."""

    def __init__(self, *args, **kwargs):
        self._redaction_cache = lru_cache(maxsize=12_000)(super().redact_text)
        self._feature_cache = lru_cache(maxsize=200)(super().feature_payload)
        self._context_cache = lru_cache(maxsize=1)(super().model_context)
        self._leads_cache = lru_cache(maxsize=1)(super().lead_index)
        super().__init__(*args, **kwargs)

    def redact_text(self, text: str) -> str:
        return self._redaction_cache(str(text))

    def feature_payload(self, alias: str) -> dict:
        return deepcopy(self._feature_cache(alias))

    def model_context(self) -> dict:
        return deepcopy(self._context_cache())

    def lead_index(self) -> list[dict]:
        return deepcopy(self._leads_cache())


def plan_dates(events_path: Path) -> dict[str, list[dict]]:
    frame = pl.read_parquet(events_path).filter(
        pl.col("session").is_between(date(2026, 9, 1), date(2026, 10, 30))
    )
    by_date = {
        items["session"][0]: items.sort("symbol").to_dicts()
        for items in frame.partition_by("session")
    }

    def best(month: int, kinds: set[str]) -> date:
        return min(
            (
                day
                for day, rows in by_date.items()
                if day.month == month and {r["earnings_kind"] for r in rows} == kinds
            ),
            key=lambda day: (-len(by_date[day]), day),
        )

    sessions = [
        best(9, {"before_open"}),
        best(9, {"after_close"}),
        best(10, {"before_open"}),
        best(10, {"before_open", "after_close"}),
    ]
    return {
        day.isoformat(): [{**r, "session": day.isoformat()} for r in by_date[day]]
        for day in sessions
    }


def earnings_only_suite(symbols: set[str]):
    """Restrict the native discovery scheduler to pre-cutoff earnings names."""

    class EarningsOnlyResearchAgentSuite(ResearchAgentSuite):
        def plan(self, *args, **kwargs):
            return [
                question
                for question in super().plan(*args, **kwargs)
                if question.discovery
                and len(question.symbols) == 1
                and self.view.resolve_private(question.symbols[0]).replace(".", "-") in symbols
            ]

    return EarningsOnlyResearchAgentSuite


def windowed_provider(cutoff: datetime, lookback: int, anchor_ids: set[str] | None = None, *, sec_company_releases=False):
    """Apply the gateway's inclusive availability filter before opening archived documents."""
    window_start = cutoff - timedelta(days=lookback)

    def validate_host(raw, hosts):
        source = urlsplit(raw["source_url"])
        if source.scheme != "https" or source.hostname not in hosts:
            raise ValueError(
                f"Research source falls outside public allowlist: {raw['evidence_id']}"
            )

    class WindowedProvider(LocalEvidenceProvider):
        def company_evidence(self) -> list[EvidenceRecord]:
            records = []
            with self.company_path.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        raw = json.loads(line)
                        time = datetime.fromisoformat(raw["available_at"].replace("Z", "+00:00"))
                        if window_start <= time <= cutoff and (
                            anchor_ids is None or raw["evidence_id"] in anchor_ids
                        ):
                            release = sec_company_releases and raw["source_type"] == "company_release"
                            if release and not (raw.get("content_path") and raw.get("document_content_hash")):
                                raise ValueError("SEC exhibit requires a hashed frozen document")
                            if not release and raw["source_type"] not in COMPANY_TYPES:
                                raise ValueError(
                                    "Native company research requires public SEC filings"
                                )
                            validate_host(raw, COMPANY_HOSTS)
                            records.append(EvidenceRecord.model_validate(raw))
            return _load_documents(records, self.company_path.parent)

        def macro_evidence(self) -> list[MacroEvidenceRecord]:
            records = []
            with self.macro_path.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        raw = json.loads(line)
                        time = datetime.fromisoformat(raw["available_at"].replace("Z", "+00:00"))
                        if time <= cutoff:
                            validate_host(raw, MACRO_HOSTS)
                            records.append(MacroEvidenceRecord.model_validate(raw))
            return _load_documents(records, self.macro_path.parent)

    return WindowedProvider


def anchored_exhibit_case(events: dict[str, list[dict]]) -> dict:
    """Select the earliest predeclared event with an available same-accession Exhibit 99."""
    cfg = load_adaptive_config(ROOT / "configs/adaptive_range_100_compact_live.yaml")
    archive = cfg.data.company_evidence
    roots = {item["evidence_id"] for rows in events.values() for item in rows}
    filings = {}
    exhibits: dict[tuple[str, str], list[dict]] = {}
    with archive.open(encoding="utf-8") as handle:
        for row in map(json.loads, handle):
            if row["evidence_id"] in roots:
                filings[row["evidence_id"]] = row
            if (row.get("exhibit_type") or "").startswith("EX-99") and row.get("accession_number"):
                exhibits.setdefault((row["symbol"], row["accession_number"]), []).append(row)
    cal = TradingCalendar()
    for session, candidates in sorted(events.items()):
        day = date.fromisoformat(session)
        cutoff = cal.session_open(day) - timedelta(minutes=30)
        prior_close = cal.session_close(cal.previous_session(day))
        for candidate in sorted(candidates, key=lambda row: row["symbol"]):
            root = filings[candidate["evidence_id"]]
            available = datetime.fromisoformat(root["available_at"].replace("Z", "+00:00"))
            if not prior_close < available <= cutoff:
                continue
            companions = [
                item["evidence_id"]
                for item in exhibits.get((root["symbol"], root.get("accession_number")), [])
                if prior_close
                < datetime.fromisoformat(item["available_at"].replace("Z", "+00:00"))
                <= cutoff
                and (archive.parent / item["content_path"]).is_file()
            ]
            if companions:
                return {
                    "session": session,
                    "symbol": candidate["symbol"],
                    "cutoff": cutoff.isoformat(),
                    "accession": root["accession_number"],
                    "primary": root["evidence_id"],
                    "exhibit_99_ids": sorted(companions),
                }
    raise ValueError("No same-accession Exhibit 99 exists before a predeclared event cutoff")


def restore_macro(output: Path) -> Path:
    """Recreate missing archive files using the original parser and frozen hashes."""
    config = load_adaptive_config(ROOT / "configs/adaptive_range_100_compact_live.yaml")
    source_index = config.data.macro_events
    target_index = output / "source/macro/events.jsonl"
    target = target_index.parent
    target.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source_index.parent / "documents", target / "documents", dirs_exist_ok=True)
    with source_index.open(encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    missing = [
        r for r in records if r.get("content_path") and not (target / r["content_path"]).is_file()
    ]

    def restore(record):
        url = record["source_url"]
        relative = record["content_path"]
        expected_format = (
            r"https://www\.federalreserve\.gov/newsevents/pressreleases/monetary\d{8}a\.htm"
        )
        if record["event_type"] != "fed_statement" or not re.fullmatch(expected_format, url):
            raise ValueError(f"Missing document cannot be reconstructed: {relative}")
        release = date.fromisoformat(record["evidence_id"].removeprefix("macro_fomc_statement_"))
        text, _ = parse_article(release, url, datetime.now(UTC))
        content = text.encode("utf-8")
        digest = hashlib.sha256(content).hexdigest()
        if digest != record["document_content_hash"]:
            raise ValueError(f"Restored document hash differs: {relative}")
        path = (target / relative).resolve()
        if not path.is_relative_to(target.resolve()):
            raise ValueError(f"Unsafe macro document path: {relative}")
        path.write_bytes(content)
        return {"path": relative, "url": url, "sha256": digest}

    with ThreadPoolExecutor(max_workers=6) as pool:
        restored = list(pool.map(restore, missing))
    shutil.copyfile(source_index, target_index)
    emit_json(
        target / "restoration.json", {"restored": restored, "original_index_rows": len(records)}
    )
    return target_index


def run_date(day: date, phase: str, args, shared=None) -> Path:
    config = load_adaptive_config(ROOT / "configs/adaptive_range_100_compact_live.yaml")
    output = args.output / phase
    run_id = day.isoformat()
    resume = output / run_id
    if (resume / "range_predictions.json").is_file():
        return resume
    agents = config.agents.model_copy(
        update={
            "cache_path": args.output / "cache" / phase,
            "recordings_path": args.output / "recordings" / phase,
        }
    )
    restored_index = args.output / "source/macro/events.jsonl"
    data = config.data
    if (restored_index.parent / "restoration.json").is_file():
        data = data.model_copy(update={"macro_events": restored_index.resolve()})
    adaptive = {"daily_budget_usd": args.per_date_cap}
    if phase == "baseline":
        adaptive["policy"] = "baseline"
    elif phase in {"dry", "dry-memoized", "targeted-dry"}:
        adaptive |= {"max_batches": 1, "max_workers": 1}
    anchored = None
    if phase in {"packet", "packet-dry", "packet-terminal"}:
        anchored = anchored_exhibit_case(plan_dates(args.events))
        if run_id != anchored["session"]:
            raise ValueError("Packet diagnostic must use its deterministic first anchored session")
        adaptive |= {"research_protocol": "packet", "max_workers": 1}
        if phase == "packet-dry":
            adaptive["max_batches"] = 1
        if phase == "packet-terminal":
            adaptive["max_worker_model_calls"] = 2
        emit_json(args.output / "packet_plan.json", anchored)
    config = config.model_copy(
        update={
            "agents": agents,
            "data": data,
            "adaptive": config.adaptive.model_copy(update=adaptive),
            "output": {"runs_path": output},
        }
    )
    cutoff = TradingCalendar().session_open(day) - timedelta(minutes=30)
    kwargs = {
        "run_id": run_id,
        "task_overrides": {"target_session": day, "decision_cutoff": cutoff},
    }
    anchor_ids = {anchored["primary"], *anchored["exhibit_99_ids"]} if anchored else None
    provider = windowed_provider(cutoff, config.task.news_lookback_days, anchor_ids)
    view = (
        MemoizedOpaqueToolView
        if args.memoize_view
        or phase
        in {
            "dry-memoized",
            "targeted",
            "targeted-dry",
            "compatible",
            "production-exact",
            "packet",
            "packet-dry",
            "packet-terminal",
        }
        else OpaqueToolView
    )
    suite = ResearchAgentSuite
    if phase in {"targeted", "targeted-dry", "compatible", "production-exact"}:
        symbols = {row["symbol"] for row in plan_dates(args.events)[run_id]}
        suite = earnings_only_suite(symbols)
    with patch.multiple(
        service, LocalEvidenceProvider=provider, OpaqueToolView=view, ResearchAgentSuite=suite
    ):
        if phase == "baseline":
            return service.run_adaptive(config, **kwargs)[0]
        compatible = phase in {"compatible", "packet", "packet-dry", "packet-terminal"}
        transport = NativeTransport(
            shared, getattr(args, "transport_cap", args.per_date_cap), compatible=compatible,
            production_wire=phase == "production-exact",
        )
        with httpx.Client(transport=httpx.MockTransport(transport.request)) as channel:
            client = MeteredNativeClient(agents, channel, compatible=compatible)
            try:
                return service.run_adaptive(config, _replay_base=client, **kwargs)[0]
            finally:
                emit_json(
                    args.output / f"{phase}_{run_id}_transport.json",
                    {
                        "wire_checks": transport.wire_checks,
                        "provider_errors": transport.provider_errors,
                        "paid_attempts": transport.paid_attempts,
                        "provider_charged_or_reserved_usd": transport.held / NANOS_PER_DOLLAR,
                        "reservation_overage": transport.cap_violation,
                    },
                )


def emit_json(path: Path, report: dict) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def verify_memoization(output: Path, day: str) -> None:
    previous = output / "dry" / day
    memoized = output / "dry-memoized" / day
    files = ("research_questions.jsonl", "model_context.json", "range_predictions.json")
    identical = {
        name: (previous / name).read_bytes() == (memoized / name).read_bytes() for name in files
    }

    def visible_calls(folder):
        lines = (folder / "model_calls.jsonl").read_text(encoding="utf-8").splitlines()
        keys = ("role", "payload", "schema_name", "attempt_type")
        return [{key: row[key] for key in keys} for row in map(json.loads, lines)]

    original_calls = visible_calls(previous)
    identical["native_model_call_inputs"] = _wire(original_calls) == _wire(visible_calls(memoized))
    transport = NativeTransport(None)
    config = load_adaptive_config(ROOT / "configs/adaptive_range_100_compact_live.yaml").agents
    config = config.model_copy(
        update={
            "cache_path": output / "verify-cache",
            "recordings_path": output / "verify-recordings",
        }
    )
    with httpx.Client(transport=httpx.MockTransport(transport.request)) as channel:
        client = MeteredNativeClient(config, channel)
        for item in original_calls:
            assert item["schema_name"] == "WorkerAction"
            try:
                client.generate(
                    item["role"], item["payload"], WorkerAction, attempt_type=item["attempt_type"]
                )
            except Exception as exc:
                if "dry_native_transport" not in str(exc):
                    raise
    metadata = output / f"dry-memoized_{day}_transport.json"
    memo_transport = json.loads(metadata.read_text(encoding="utf-8"))
    original_digests = [entry["wire_sha256"] for entry in transport.wire_checks]
    memo_digests = [entry["wire_sha256"] for entry in memo_transport["wire_checks"]]
    identical["original_outbound_provider_wire"] = (
        bool(original_digests) and original_digests == memo_digests
    )
    emit_json(
        output / "memoization_check.json",
        {"date": day, "identical": identical, "wire": memo_digests},
    )
    if not all(identical.values()):
        raise RuntimeError(f"Memoization changed native behavior: {identical}")
    print(identical, flush=True)


def terminal_probe(args, shared) -> None:
    """Replay one terminal prompt with two schema variants as an explicit diagnostic."""
    day = (args.day or date(2026, 9, 2)).isoformat()
    original = args.output / "targeted" / day / "model_calls.jsonl"
    cases = list(map(json.loads, original.read_text(encoding="utf-8").splitlines()))
    item = next(
        row
        for row in cases
        if row["status"] == "failed" and row["payload"].get("final_action_required")
    )
    payload = {
        **item["payload"],
        "_diagnostic": "Read-only terminal provider schema probe. Return the abstain action.",
    }
    config = load_adaptive_config(ROOT / "configs/adaptive_range_100_compact_live.yaml").agents
    outputs = {}
    transport = NativeTransport(shared, min(0.10, args.per_date_cap))
    with httpx.Client(transport=httpx.MockTransport(transport.request)) as channel:
        for name in ("original_dynamic", "compatibility_static"):
            transport.compatible = name == "compatibility_static"
            isolated = config.model_copy(
                update={
                    "cache_path": args.output / "probe-cache" / name,
                    "recordings_path": args.output / "probe-recordings" / name,
                }
            )
            client = MeteredNativeClient(isolated, channel, compatible=transport.compatible)
            try:
                result = client.generate(item["role"], payload, WorkerAction)
                outcome = {"status": "ok", "action": result.response.tool}
            except Exception as exc:
                outcome = {"status": "failed", "error_type": type(exc).__name__}
            outputs[name] = outcome
    report = {
        "session": day,
        "variants": outputs,
        "wire_checks": transport.wire_checks,
        "provider_errors": transport.provider_errors,
        "paid_attempts": transport.paid_attempts,
        "charged_or_reserved_usd": transport.held / NANOS_PER_DOLLAR,
    }
    emit_json(args.output / "terminal_probe.json", report)
    print(report, flush=True)


def forecasts_report(args, plan: dict[str, list[dict]], phase: str) -> dict:
    reference = pl.read_parquet(args.predictions).select(
        "session", "symbol", "rosina_fixed", "realized_range"
    )
    results = []
    date_audit = {}
    for session, events in plan.items():
        day = date.fromisoformat(session)
        folder = args.output / phase / session
        path = folder / "range_predictions.json"
        if not path.is_file():
            continue
        eligible = {event["symbol"] for event in events}
        rows = (
            pl.DataFrame(json.loads(path.read_text(encoding="utf-8")))
            .with_columns(symbol=pl.col("symbol").str.replace_all(r"\.", "-"))
            .join(reference.filter(pl.col("session") == day), on="symbol", how="inner")
            .filter(pl.col("realized_range").is_finite())
        )
        date_audit[session] = {
            "eligible_earnings_count": len(eligible),
            "paired_symbols": rows.height,
            "revised_earnings_symbols": [
                row["symbol"]
                for row in rows.to_dicts()
                if row["symbol"] in eligible
                and abs(row["predicted_range"] - row["baseline_range"]) > 1e-12
            ],
        }
        for row in rows.to_dicts():
            results.append(
                {
                    "session": session,
                    "symbol": row["symbol"],
                    "earnings": row["symbol"] in eligible,
                    "baseline": row["baseline_range"],
                    "forecast": row["predicted_range"],
                    "fixed_offline_reference": row["rosina_fixed"],
                    "actual": row["realized_range"],
                    "revision": row["revision"],
                    "supporting_card_ids": row["supporting_card_ids"],
                }
            )
    summary = {}
    for label, rows in (
        ("all", results),
        ("earnings", [row for row in results if row["earnings"]]),
        ("revised", [row for row in results if abs(row["forecast"] - row["baseline"]) > 1e-12]),
    ):
        if not rows:
            summary[label] = {"stock_days": 0}
            continue
        summary[label] = {
            "stock_days": len(rows),
            "dates": len({r["session"] for r in rows}),
            "changed_predictions": sum(abs(r["forecast"] - r["baseline"]) > 1e-12 for r in rows),
            "baseline_mae": math.fsum(abs(r["baseline"] - r["actual"]) for r in rows) / len(rows),
            "forecast_mae": math.fsum(abs(r["forecast"] - r["actual"]) for r in rows) / len(rows),
            "max_gap_native_baseline_vs_offline_reference": max(
                abs(r["baseline"] - r["fixed_offline_reference"]) for r in rows
            ),
        }
    roles = Counter()
    for session in date_audit:
        path = args.output / phase / session / "model_attempts.jsonl"
        daily_roles = Counter()
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                label = f"{row['role']}/{row['status']}"
                roles[label] += 1
                daily_roles[label] += 1
        folder = args.output / phase / session
        execution_log = folder / "execution.json"
        if execution_log.is_file():
            date_audit[session]["execution"] = json.loads(execution_log.read_text(encoding="utf-8"))
        cards_path = folder / "research_cards.json"
        if cards_path.is_file():
            cards = json.loads(cards_path.read_text(encoding="utf-8"))
            mapping_path = folder / "private_mapping.json"
            aliases = json.loads(mapping_path.read_text(encoding="utf-8"))["companies"]
            companies = {alias: symbol.replace(".", "-") for alias, symbol in aliases.items()}
            eligible = {event["symbol"] for event in plan[session]}
            covered = {companies.get(alias) for card in cards for alias in card["symbols"]}
            date_audit[session]["accepted_cards"] = len(cards)
            date_audit[session]["earnings_symbols_with_accepted_cards"] = sorted(eligible & covered)
        transport_path = args.output / f"{phase}_{session}_transport.json"
        if transport_path.is_file():
            transport_stats = json.loads(transport_path.read_text(encoding="utf-8"))
            del transport_stats["wire_checks"]
            date_audit[session]["transport"] = transport_stats
        date_audit[session]["attempts_by_role_and_status"] = dict(daily_roles)
    return {
        "phase": phase,
        "metrics": summary,
        "date_audit": date_audit,
        "attempts_by_role_and_status": dict(roles),
        "rows": results,
    }


def summarize_reads(output: Path) -> None:
    config = load_adaptive_config(ROOT / "configs/adaptive_range_100_compact_live.yaml")
    source_classes = {}
    with config.data.company_evidence.open(encoding="utf-8") as handle:
        for row in map(json.loads, handle):
            source_classes[row["evidence_id"]] = (
                row.get("exhibit_type") or f"{row['filing_form']} primary"
            )
    observations = {}
    for phase in ("live", "targeted", "compatible", "packet", "packet-terminal"):
        for folder in sorted((output / phase).glob("20*")):
            mapping_path, calls = folder / "private_mapping.json", folder / "model_calls.jsonl"
            if not mapping_path.is_file() or not calls.is_file():
                continue
            mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
            with calls.open(encoding="utf-8") as handle:
                for row in map(json.loads, handle):
                    if row["role"] != "company_evidence":
                        continue
                    payload = row["payload"]
                    company = mapping["companies"].get(payload.get("symbol"))
                    for item in payload.get("observations", []):
                        result = item.get("result") or {}
                        span = result.get("span")
                        if item.get("tool") != "read" or not span:
                            continue
                        original = mapping["sources"][span["evidence_id"]]["evidence_id"]
                        key = phase, folder.name, company, original, span["start"], span["end"]
                        observations[key] = {
                            "phase": phase,
                            "session": folder.name,
                            "symbol": company,
                            "evidence_id": original,
                            "start": span["start"],
                            "end": span["end"],
                            "source_class": source_classes.get(original, result.get("source_type")),
                            "dollar_or_percent_markers": len(
                                re.findall(r"\$\s*\d|\d\s*%", span["quote"])
                            ),
                        }
    data = list(observations.values())
    summary = {
        phase: dict(Counter(row["source_class"] for row in data if row["phase"] == phase))
        for phase in sorted({row["phase"] for row in data})
    }
    emit_json(
        output / "read_coverage.json",
        {"counts_by_phase_and_source_class": summary, "distinct_reads": data},
    )
    print(summary, flush=True)


def main() -> None:
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=(
            "plan",
            "restore-macro",
            "baseline",
            "dry",
            "dry-memoized",
            "verify-memoization",
            "live",
            "score",
            "targeted",
            "targeted-dry",
            "score-targeted",
            "terminal-probe",
            "compatible",
            "score-compatible",
            "packet",
            "packet-dry",
            "packet-terminal",
            "audit-reads",
        ),
    )
    parser.add_argument("--day", type=date.fromisoformat)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument(
        "--events", type=Path, default=ROOT / "research_runs/forecast_earnings.parquet"
    )
    parser.add_argument(
        "--predictions", type=Path, default=ROOT / "research_runs/forecast_predictions.parquet"
    )
    parser.add_argument("--dotenv", type=Path, default=ROOT / ".env")
    parser.add_argument("--ledger", type=Path, default=ROOT / "research_runs/api_budget.sqlite3")
    parser.add_argument("--shared-cap", type=float, default=22.0)
    parser.add_argument("--per-date-cap", type=float, default=DATE_LIMIT_USD)
    parser.add_argument("--memoize-view", action="store_true")
    args = parser.parse_args()
    if not 0 < args.per_date_cap <= DATE_LIMIT_USD:
        parser.error(f"per-date cap must be in (0, {DATE_LIMIT_USD}]")
    if not 0 < args.shared_cap <= 30:
        parser.error("shared cap must be in (0, 30]")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase == "restore-macro":
        print(restore_macro(args.output), flush=True)
        return
    if args.phase == "verify-memoization":
        verify_memoization(args.output, (args.day or date(2026, 9, 2)).isoformat())
        return
    if args.phase == "terminal-probe":
        terminal_probe(args, OpenRouterResearch(args.dotenv, args.ledger, args.shared_cap))
        return
    if args.phase == "audit-reads":
        summarize_reads(args.output)
        return
    plan = plan_dates(args.events)
    emit_json(
        args.output / "plan.json",
        {
            "selection": "Maximize pre-cutoff event count in four month/timing groups. "
            "Ties go to the earlier date.",
            "dates": plan,
            "pilot": list(plan)[1],
            "per_date_cap": args.per_date_cap,
            "full_pilot_upper_bound_usd": len(plan) * args.per_date_cap,
        },
    )
    if args.phase == "plan":
        print({day: len(events) for day, events in plan.items()})
        return
    if args.day and args.day.isoformat() not in plan:
        parser.error("day must be in predeclared plan")
    if (
        args.phase
        in {
            "live",
            "targeted",
            "targeted-dry",
            "compatible",
            "packet",
            "packet-dry",
            "packet-terminal",
        }
        and args.day is None
    ):
        parser.error("live and targeted modes require an explicit predeclared date")
    phase = {"score": "live", "score-targeted": "targeted", "score-compatible": "compatible"}.get(
        args.phase, args.phase
    )
    if args.phase not in {"score", "score-targeted", "score-compatible"}:
        selected = [args.day] if args.day else [date.fromisoformat(day) for day in plan]
        shared = (
            OpenRouterResearch(args.dotenv, args.ledger, args.shared_cap)
            if phase in {"live", "targeted", "compatible", "packet", "packet-terminal"}
            else None
        )
        for day in selected:
            print(run_date(day, phase, args, shared), flush=True)
    report = forecasts_report(args, plan, phase)
    emit_json(args.output / f"{phase}_report.json", report)
    print(report["metrics"], flush=True)
    print(report["attempts_by_role_and_status"], flush=True)


if __name__ == "__main__":
    main()
