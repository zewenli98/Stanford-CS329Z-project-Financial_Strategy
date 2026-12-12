"""Meter and replay Rosina's portfolio tool calls for paired synthetic-account studies."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path

import httpx
from openai import OpenAI
from research_openrouter import (
    ENDPOINT,
    MAX_REQUEST_BYTES,
    MODEL_RATES,
    OpenRouterResearch,
    _clean_usage,
    _reservation_nanos,
    _wire,
)
from run_llm_portfolio_days import _TOOLS, MODEL

ROOT = Path(__file__).resolve().parents[1]


def _portfolio_digest(wire):
    return hashlib.sha256(b"paired-portfolio-tools-v1\x00" + wire).hexdigest()


class PortfolioTransport:
    def __init__(
        self, ledger: OpenRouterResearch, seed: int | None = 329, *, resume_pending_through: int = 0
    ):
        self.ledger = ledger
        self.seed = seed
        self.resume_pending_through = resume_pending_through
        self._lock = threading.Lock()
        self._requests: dict[str, threading.Lock] = {}
        self._conversation = threading.local()

    def _prompt_bound(self, payload, wire):
        previous = getattr(self._conversation, "previous", None)
        messages = payload["messages"]
        if previous is None:
            return len(wire)
        digest, prompt_tokens, count = previous
        if len(messages) <= count or messages[count].get("role") != "assistant":
            return len(wire)
        parent = {**payload, "messages": messages[:count]}
        if _portfolio_digest(_wire(parent)) != digest:
            return len(wire)
        # Whole preceding messages and tool schemas are identical. Use the
        # provider's input count for them and one token per new serialized byte.
        # _reservation_nanos adds the full framing margin and completion limit.
        return min(len(wire), prompt_tokens + len(_wire(messages[count:])))

    def _remember_usage(self, digest, count, body):
        charge, usage = _clean_usage(body)
        tokens = usage.get("prompt_tokens")
        if (body.get("model") == MODEL and body.get("provider") == "OpenAI"
                and type(tokens) is int and tokens > 0
                and charge is not None):
            self._conversation.previous = (digest, tokens, count)
        else:
            self._conversation.previous = None

    def _reserve(self, digest, reserved):
        """Keep every prior charge or reservation when retrying interrupted calls."""
        for attempt in range(3):
            key = digest if attempt == 0 else f"{digest}:retry{attempt}"
            prior = self.ledger._reserve(key, MODEL, reserved)
            if prior is None or prior["status"] == "cached":
                return key, prior
            status = prior["status"]
            if status == "previous_pending" and self.resume_pending_through:
                with self.ledger._transaction() as db:
                    rowid = db.execute(
                        "SELECT rowid FROM attempts WHERE digest = ?", (key,)
                    ).fetchone()[0]
                if rowid <= self.resume_pending_through:
                    continue
            if status == "previous_portfolio_billing_unknown" or status.startswith(
                ("previous_portfolio_http_408", "previous_portfolio_http_429",
                 "previous_portfolio_http_5")
            ):
                continue
            raise RuntimeError(f"portfolio ledger: {status}")
        raise RuntimeError("portfolio retry limit reached; prior reservations retained")

    def request(self, request: httpx.Request) -> httpx.Response:
        if request.method != "POST" or str(request.url) != ENDPOINT:
            raise ValueError("unexpected portfolio endpoint")
        payload = json.loads(request.content)
        if payload["model"] != MODEL or payload.get("tools") != _TOOLS:
            raise ValueError("expected the native portfolio model and tools")
        messages = payload["messages"]
        if (
            not messages
            or messages[0].get("role") != "user"
            or not messages[0].get("content", "").startswith("Before the regular session opens on ")
        ):
            raise ValueError("expected a simulated premarket portfolio request")
        rates = MODEL_RATES[MODEL]
        if self.seed is not None:
            payload["seed"] = self.seed
        payload.update(
            provider={
                "only": ["openai"],
                "require_parameters": True,
                "allow_fallbacks": False,
                "max_price": {"prompt": rates[0], "completion": rates[1], "request": 0},
            },
        )
        wire = _wire(payload)
        limit = payload["max_tokens"]
        if type(limit) is not int or not 1 <= limit <= 8192 or len(wire) > MAX_REQUEST_BYTES:
            raise ValueError("portfolio request exceeds the priced limits")
        wire_digest = _portfolio_digest(wire)
        # Two arms frequently ask exactly the same question at the same time.
        with self._lock:
            lock = self._requests.setdefault(wire_digest, threading.Lock())
        with lock:
            reserved = _reservation_nanos(self._prompt_bound(payload, wire), limit, rates)
            digest, prior = self._reserve(wire_digest, reserved)
            if prior is not None:
                self._remember_usage(wire_digest, len(messages), prior["data"])
                return httpx.Response(200, request=request, json=prior["data"])
            try:
                response = httpx.post(
                    ENDPOINT,
                    content=wire,
                    headers={
                        "Authorization": f"Bearer {self.ledger._key}",
                        "Content-Type": "application/json",
                    },
                    follow_redirects=False,
                    timeout=httpx.Timeout(90, connect=10),
                )
                body = response.json()
                if not isinstance(body, dict):
                    raise ValueError("invalid response envelope")
            except (httpx.HTTPError, ValueError):
                self.ledger._finish(digest, "portfolio_billing_unknown")
                raise
            charge, usage = _clean_usage(body)
            ok = response.is_success and bool(body.get("choices"))
            status = "portfolio_ok" if ok else f"portfolio_http_{response.status_code}"
            if charge is not None and charge > reserved:
                self.ledger._finish(digest, "portfolio_reservation_exceeded", charge, usage)
                raise RuntimeError("portfolio cost exceeded reservation")
            if charge is None:
                status += "_billing_unknown"
            self.ledger._finish(digest, status, charge, usage, body.get("id"), body if ok else None)
            if not ok:
                error = body.get("error") or {}
                reason = str(error.get("message", "incomplete response"))[:300]
                raise RuntimeError(f"{status}: {reason}")
            self._remember_usage(wire_digest, len(messages), body)
            return httpx.Response(200, request=request, json=body)


def make_client(*, seed: int | None = 329) -> OpenAI:
    dotenv_path = ROOT / ".env"
    if not dotenv_path.is_file():
        dotenv_path = ROOT.parents[1] / ".env"
    # Applies to all historical and new calls in this checkout's existing ledger.
    budget = os.getenv("PAIRED_CUMULATIVE_BUDGET_USD", "10")
    ledger = OpenRouterResearch(dotenv_path, ROOT / "research_runs/api_budget.sqlite3", budget)
    transport = PortfolioTransport(
        ledger, seed=seed, resume_pending_through=int(os.getenv("PAIRED_RESUME_PENDING_THROUGH", "0"))
    )
    channel = httpx.Client(transport=httpx.MockTransport(transport.request))
    return OpenAI(
        api_key="metered-locally",
        base_url=ENDPOINT.removesuffix("/chat/completions"),
        max_retries=0,
        http_client=channel,
    )


def make_october_client() -> OpenAI:
    """The published portfolio implementation did not prescribe a model sampling seed."""
    return make_client(seed=None)
