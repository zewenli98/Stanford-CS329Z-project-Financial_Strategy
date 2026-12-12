"""Metered OpenRouter calls for isolated research runs."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
from contextlib import closing, contextmanager
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, InvalidOperation
from pathlib import Path

import httpx
from dotenv import dotenv_values

ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
NANOS_PER_DOLLAR = 1_000_000_000
TOKENS_PER_RATE = 1_000_000
MAX_RESEARCH_USD = Decimal("30")
# OpenRouter rates per million tokens. Reserve for the more expensive cache write
# rate even when the provider might apply the cheaper read or regular prompt rate.
MODEL_RATES = {
    "openai/gpt-5.6-luna": (0.20, 1.20, 0.25),
    "openai/gpt-5.6-sol": (5.00, 30.00, 6.25),
}
MAX_REQUEST_BYTES = 120_000
PROMPT_PROTOCOL_MARGIN = 4_096


def _wire(value) -> bytes:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _money_nanos(value, *, rounding=ROUND_CEILING) -> int:
    if isinstance(value, bool):
        raise ValueError("invalid dollar amount")
    try:
        amount = Decimal(str(value))
    except InvalidOperation:
        raise ValueError("invalid dollar amount") from None
    if not amount.is_finite() or not 0 <= amount <= 1000:
        raise ValueError("invalid dollar amount")
    return int((amount * NANOS_PER_DOLLAR).to_integral_value(rounding=rounding))


def _reservation_nanos(payload_bytes: int, completion_tokens: int, rates: tuple) -> int:
    prompt_rate, completion_rate, cache_write_rate = map(lambda x: Decimal(str(x)), rates)
    # UTF-8 bytes (including schema) overestimate text tokens for this model family.
    # Add room for message framing. The completion cap includes reasoning tokens.
    prompt = Decimal(payload_bytes + PROMPT_PROTOCOL_MARGIN) * max(prompt_rate, cache_write_rate)
    completion = Decimal(completion_tokens) * completion_rate
    return _money_nanos((prompt + completion) / TOKENS_PER_RATE)


def _result(status, *, data=None, cost_nanos=0, usage=None, generation_id=None) -> dict:
    return {
        "data": data,
        "status": status,
        "cost_usd": cost_nanos / NANOS_PER_DOLLAR,
        "usage": usage or {},
        "generation_id": generation_id,
    }


def _checked_object(pairs: list[tuple]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def _clean_usage(body: dict) -> tuple[int | None, dict]:
    reported = body.get("usage")
    if not isinstance(reported, dict):
        return None, {}
    usage = {
        key: reported[key]
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        if type(reported.get(key)) is int and reported[key] >= 0
    }
    for field, keys in (
        ("prompt_tokens_details", ("cached_tokens", "cache_write_tokens")),
        ("completion_tokens_details", ("reasoning_tokens",)),
    ):
        details = reported.get(field)
        if isinstance(details, dict):
            usage[field] = {
                key: details[key]
                for key in keys
                if type(details.get(key)) is int and details[key] >= 0
            }
    if body.get("provider") == "OpenAI":
        usage["provider"] = "OpenAI"
    try:
        nanos = _money_nanos(reported["cost"])
    except (KeyError, ValueError):
        return None, usage
    return nanos, usage


def _matches_schema(data, schema: dict, root: dict) -> bool:
    if "$ref" in schema:
        path = schema["$ref"]
        if not path.startswith("#/"):
            return False
        target = root
        for part in path[2:].split("/"):
            target = target[part.replace("~1", "/").replace("~0", "~")]
        return _matches_schema(data, target, root)
    if "anyOf" in schema and not any(_matches_schema(data, s, root) for s in schema["anyOf"]):
        return False
    if "enum" in schema and not any(type(data) is type(x) and data == x for x in schema["enum"]):
        return False
    if "const" in schema and (type(data) is not type(schema["const"]) or data != schema["const"]):
        return False
    kind = schema.get("type")
    if isinstance(kind, list):
        return any(_matches_schema(data, schema | {"type": k}, root) for k in kind)
    primitive = {
        "object": (dict,),
        "array": (list,),
        "string": (str,),
        "integer": (int,),
        "number": (int, float),
        "boolean": (bool,),
        "null": (type(None),),
    }
    if kind is not None and type(data) not in primitive.get(kind, ()):
        return False
    if isinstance(data, dict):
        properties = schema.get("properties", {})
        extras_allowed = schema.get("additionalProperties") is not False
        return (
            set(schema.get("required", [])) <= data.keys()
            and (extras_allowed or data.keys() <= properties.keys())
            and all(
                _matches_schema(value, properties.get(key, {}), root) for key, value in data.items()
            )
        )
    if isinstance(data, list):
        return schema.get("minItems", 0) <= len(data) <= schema.get("maxItems", math.inf) and all(
            _matches_schema(item, schema.get("items", {}), root) for item in data
        )
    if isinstance(data, str):
        return schema.get("minLength", 0) <= len(data) <= schema.get("maxLength", math.inf) and (
            "pattern" not in schema or re.search(schema["pattern"], data) is not None
        )
    if type(data) in (int, float):
        exclusive_min = schema.get("exclusiveMinimum", -math.inf)
        exclusive_max = schema.get("exclusiveMaximum", math.inf)
        return (
            math.isfinite(data)
            and schema.get("minimum", -math.inf) <= data <= schema.get("maximum", math.inf)
            and exclusive_min < data < exclusive_max
        )
    return True


def _parsed_completion(body: dict, schema: dict) -> dict | None:
    try:
        (choice,) = body["choices"]
        message = choice["message"]
        if choice.get("finish_reason") != "stop" or message.get("refusal"):
            return None
        data = json.loads(message["content"], object_pairs_hook=_checked_object)
        if isinstance(data, dict) and _matches_schema(data, schema, schema):
            _wire(data)  # Fail closed on non-finite and non-UTF-8 content.
            return data
    except (KeyError, ValueError, TypeError, AttributeError, OverflowError, RecursionError):
        return None
    return None


class OpenRouterResearch:
    """Durable reservations and successful response reuse across workers and restarts."""
    maximum_budget_usd = MAX_RESEARCH_USD

    def __init__(self, dotenv_path: Path, ledger_path: Path, budget_usd: float):
        self._key = os.environ.get("OPENROUTER_API_KEY") or dotenv_values(
            dotenv_path, interpolate=False
        ).get("OPENROUTER_API_KEY")
        if not isinstance(self._key, str) or not self._key.strip():
            raise RuntimeError("OPENROUTER_API_KEY is unavailable")
        self._key = self._key.strip()
        self._budget = _money_nanos(budget_usd, rounding=ROUND_FLOOR)
        if not 0 < self._budget <= _money_nanos(self.maximum_budget_usd):
            raise ValueError(f"research budget must be greater than zero and at most {self.maximum_budget_usd} USD")
        self._ledger_path = Path(ledger_path).resolve()
        self._ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self._transaction() as database:
            database.execute("""
                CREATE TABLE IF NOT EXISTS attempts (
                    digest TEXT PRIMARY KEY, model TEXT NOT NULL,
                    reserved_nanos INTEGER NOT NULL, charged_nanos INTEGER,
                    status TEXT NOT NULL, usage TEXT, generation_id TEXT
                )
                """)
            database.execute("""
                CREATE TABLE IF NOT EXISTS responses (
                    digest TEXT PRIMARY KEY REFERENCES attempts(digest), data TEXT NOT NULL
                )
                """)

    @contextmanager
    def _transaction(self):
        with closing(sqlite3.connect(self._ledger_path, timeout=30)) as database, database:
            database.execute("PRAGMA synchronous=FULL")
            database.execute("BEGIN IMMEDIATE")
            yield database

    def summary(self) -> dict:
        with self._transaction() as database:
            spent, pending, calls = database.execute("""
                SELECT COALESCE(SUM(charged_nanos), 0),
                    COALESCE(SUM(CASE WHEN charged_nanos IS NULL THEN reserved_nanos END), 0),
                    COUNT(*) FROM attempts
                """).fetchone()
        return {
            "budget_usd": self._budget / NANOS_PER_DOLLAR,
            "charged_usd": spent / NANOS_PER_DOLLAR,
            "unknown_or_in_flight_usd": pending / NANOS_PER_DOLLAR,
            "available_usd": max(0, self._budget - spent - pending) / NANOS_PER_DOLLAR,
            "attempts": calls,
        }

    def _request_budget(self, database):
        return self._budget

    def _record_reservation(self, database, digest):
        pass

    def _reserve(self, digest, model, reserved_nanos):
        with self._transaction() as database:
            previous = database.execute(
                """
                SELECT attempts.status, attempts.usage, attempts.generation_id, responses.data
                FROM attempts LEFT JOIN responses USING (digest) WHERE digest = ?
                """,
                (digest,),
            ).fetchone()
            if previous is not None:
                status, usage, generation_id, data = previous
                return _result(
                    "cached" if data is not None else f"previous_{status}",
                    data=json.loads(data) if data is not None else None,
                    usage=json.loads(usage) if usage is not None else None,
                    generation_id=generation_id,
                )
            total, overages = database.execute("""
                SELECT COALESCE(SUM(COALESCE(charged_nanos, reserved_nanos)), 0),
                    COUNT(CASE WHEN charged_nanos > reserved_nanos THEN 1 END) FROM attempts
                """).fetchone()
            if overages:
                return _result("reservation_overage_halt")
            if total + reserved_nanos > self._request_budget(database):
                return _result("budget_exhausted")
            database.execute(
                """
                INSERT INTO attempts (digest, model, reserved_nanos, status)
                VALUES (?, ?, ?, 'pending')
                """,
                (digest, model, reserved_nanos),
            )
            self._record_reservation(database, digest)
        return None

    def _finish(
        self, digest, status, charged_nanos=None, usage=None, generation_id=None, data=None
    ):
        with self._transaction() as database:
            database.execute(
                """
                UPDATE attempts SET status = ?, charged_nanos = ?, usage = ?, generation_id = ?
                WHERE digest = ?
                """,
                (status, charged_nanos, _wire(usage or {}).decode(), generation_id, digest),
            )
            if data is not None:
                database.execute(
                    "INSERT INTO responses VALUES (?, ?)", (digest, _wire(data).decode())
                )
        return _result(
            status,
            data=data,
            cost_nanos=charged_nanos or 0,
            usage=usage,
            generation_id=generation_id,
        )

    def complete(
        self, model: str, messages: list[dict], *, schema: dict, max_tokens: int = 600,
        seed: int | None = 0,
    ) -> dict:
        rates = MODEL_RATES.get(model)
        if rates is None:
            return _result("unpriced_model")
        if (
            type(max_tokens) is not int
            or not 1 <= max_tokens <= 8_192
            or not isinstance(schema, dict)
            or schema.get("type") != "object"
            or not isinstance(messages, list)
            or not messages
            or any(
                not isinstance(message, dict)
                or set(message) != {"role", "content"}
                or message["role"] not in ("system", "developer", "user", "assistant")
                or not isinstance(message["content"], str)
                for message in messages
            )
        ):
            return _result("invalid_request")
        prompt_rate, completion_rate, _ = rates
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "reasoning": {"effort": "low", "exclude": True},
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "research_result",
                    "strict": True,
                    "schema": schema,
                },
            },
            "provider": {
                "only": ["openai"],
                "require_parameters": True,
                "allow_fallbacks": False,
                "max_price": {"prompt": prompt_rate, "completion": completion_rate, "request": 0},
            },
        }
        if seed is not None:
            payload["seed"] = seed
        try:
            wire = _wire(payload)
        except (ValueError, TypeError):
            return _result("invalid_request")
        if len(wire) > MAX_REQUEST_BYTES:
            return _result("request_too_large")
        digest = hashlib.sha256(wire).hexdigest()
        reserved = _reservation_nanos(len(wire), max_tokens, rates)
        prior = self._reserve(digest, model, reserved)
        if prior is not None:
            return prior
        try:
            response = httpx.post(
                ENDPOINT,
                content=wire,
                headers={
                    "Authorization": f"Bearer {self._key}",
                    "Content-Type": "application/json",
                },
                follow_redirects=False,
                timeout=httpx.Timeout(45, connect=10),
            )
            body = response.json()
        except (httpx.HTTPError, ValueError):
            return self._finish(digest, "billing_unknown")
        if not isinstance(body, dict):
            return self._finish(digest, "billing_unknown")
        generation_id = body.get("id")
        if not isinstance(generation_id, str) or not re.fullmatch(
            r"gen-[a-zA-Z0-9_-]{1,115}", generation_id
        ):
            generation_id = None
        charged, usage = _clean_usage(body)
        if charged is None:
            status = (
                f"http_{response.status_code}_billing_unknown"
                if response.is_error
                else "billing_unknown"
            )
            return self._finish(digest, status, usage=usage, generation_id=generation_id)
        if charged > reserved:
            return self._finish(digest, "reservation_exceeded", charged, usage, generation_id)
        data = _parsed_completion(body, schema) if response.is_success else None
        status = "ok" if data is not None else "invalid_output"
        return self._finish(digest, status, charged, usage, generation_id, data)
