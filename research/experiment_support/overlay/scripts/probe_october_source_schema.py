"""Evaluate an equivalent SourceSpan encoding on an unchanged archived worker prompt."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
import re
import sqlite3
from pathlib import Path
from unittest.mock import patch

from run_october_original_research import LEDGER, ROOT, SHARED_LIMIT, SNAP, materialize


def lookup_generation_prices(keys):
    """Read-only lookup for selected locally recorded unpriced generation IDs."""
    import httpx
    from dotenv import dotenv_values
    if not all(re.fullmatch(r"[a-f0-9]{64}", k) for k in keys):
        raise ValueError("Expected exact ledger digests")
    with sqlite3.connect(LEDGER.resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = [db.execute("SELECT digest,generation_id FROM attempts WHERE digest=? "
                           "AND status='native_billing_unknown'", (key,)).fetchone() for key in keys]
    if any(not row for row in rows):
        raise ValueError("One or more digests have no unresolved local generation")
    dotenv = ROOT / ".env"
    if not dotenv.is_file():
        dotenv = ROOT.parents[1] / ".env"
    key = os.getenv("OPENROUTER_API_KEY") or dotenv_values(dotenv, interpolate=False)["OPENROUTER_API_KEY"]
    result = []
    for digest, generation_id in rows:
        if not re.fullmatch(r"gen-[a-zA-Z0-9_-]+", generation_id):
            raise ValueError("Malformed generation id")
        response = httpx.get(
            "https://openrouter.ai/api/v1/generation", params={"id": generation_id},
            headers={"Authorization": f"Bearer {key}"}, follow_redirects=False, timeout=15,
        )
        data = response.json().get("data") or {}
        fields = {k: data.get(k) for k in ("native_finish_reason", "finish_reason", "total_cost",
                  "native_tokens_completion", "native_tokens_reasoning", "model", "provider_name")}
        result.append(dict(key=digest, http_status=response.status_code,
                           generation_id_matches=(data.get("id") == generation_id), **fields))
    (SNAP / "probes/price_lookup.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


def quote_codes(definition, mode):
    quotes = [b["properties"]["quote"]["enum"][0] for b in definition["anyOf"]]
    if mode == "short-quote-id":
        # Strings are case-sensitive. Equal quotes in different tuples share an ID.
        return {quote: f"Q{number}" for number, quote in enumerate(dict.fromkeys(quotes), 1)}
    return {q: json.dumps(q, ensure_ascii=True)[1:-1] if mode == "json-literal-enum" else q for q in quotes}


def equivalent(definition, mode):
    branches = definition.get("anyOf")
    if not branches:
        return definition
    variants = []
    codes = quote_codes(definition, mode)
    for b in branches:
        keys = ["evidence_id", "start", "end", "quote"]
        if b.get("required") != keys or b.get("additionalProperties") is not False or set(b.get("properties", {})) != set(keys):
            raise ValueError("Unexpected dynamic branch")
        if not all(set(b["properties"][k]) == {"type", "enum"} and len(b["properties"][k]["enum"]) == 1 for k in keys):
            raise ValueError("Expected singleton constraints")
        variant = deepcopy(b)
        if mode in {"json-literal-enum", "short-quote-id"}:
            prop = variant["properties"]["quote"]
            prop["enum"] = [codes[prop["enum"][0]]]
        if mode in {"literal", "literal-pattern", "inline-pattern"}:
            for k in keys:
                spec = variant["properties"][k]
                if mode in {"literal-pattern", "inline-pattern"} and k != "quote":
                    continue
                value, = spec.pop("enum")
                if k == "quote" and mode in {"literal-pattern", "inline-pattern"}:
                    escaped = re.sub(r"([\\^$.*+?()\[\]{}|])", r"\\\1", value)
                    encoded = "".join(
                        {10: r"\n", 13: r"\r", 9: r"\t"}.get(ord(c), f"\\u{ord(c):04x}")
                        if ord(c) < 32 or ord(c) in {0x2028, 0x2029} else c
                        for c in escaped
                    )
                    spec.update(pattern="^" + encoded + "$", minLength=len(value), maxLength=len(value))
                else:
                    spec["const"] = value
        if variant not in variants:
            variants.append(variant)
    return variants[0] if len(variants) == 1 and mode not in {"literal-pattern", "json-literal-enum"} else {"anyOf": variants}


def abstention_sequence(text):
    """Recognize multiple complete quote-free actions without choosing among them."""
    decoder = json.JSONDecoder()
    left = text.strip()
    count = 0
    while left:
        try:
            action, end = decoder.raw_decode(left)
        except ValueError:
            return False
        if not isinstance(action, dict) or action.get("tool") != "abstain" or action.get("cards") != []:
            return False
        count += 1
        left = left[end:].lstrip()
    return count > 1


def decoded_worker(body, definition, mode, *, stats=None, validate_action=True):
    """Validate the result and map the finite wire codebook back to actual reads."""
    from financial_strategy.adaptive.models import WorkerAction
    choices = body.get("choices")
    if (mode == "short-quote-id" and not validate_action and isinstance(choices, list)
            and len(choices) == 1 and choices[0].get("finish_reason") in {"length", "content_filter"}):
        # OpenAI's original strict SDK raises before yielding any parsed content.
        # Its native technical retry must see the original terminal event.
        if stats is not None:
            stats["native_incomplete_finish"] += 1
        return body
    if not isinstance(choices, list) or len(choices) != 1 or choices[0].get("finish_reason") != "stop":
        raise ValueError("No completed single choice")
    message = choices[0]["message"]
    if message.get("refusal"):
        raise ValueError("Refusal")
    try:
        action = json.loads(message["content"])
    except json.JSONDecodeError:
        if mode == "short-quote-id" and not validate_action and abstention_sequence(message["content"]):
            if stats is not None:
                stats["quote_free_native_parse"] += 1
            return body
        raise
    allowed, original_tuples = {}, set()
    codes = quote_codes(definition, mode)
    keys = ("evidence_id", "start", "end", "quote")
    for branch in definition["anyOf"]:
        values = tuple(branch["properties"][k]["enum"][0] for k in keys)
        q = codes[values[-1]]
        allowed[(*values[:3], q)] = values[-1]
        original_tuples.add(values)
    for card in action["cards"]:
        for span in card["source_spans"]:
            if set(span) != set(keys):
                raise ValueError("Wrong span fields")
            if tuple(type(span[k]) for k in keys) != (str, int, int, str):
                raise ValueError("Wrong primitive types for source span")
            returned = tuple(span[k] for k in keys)
            if returned in allowed:
                span["quote"] = allowed[returned]
                outcome = "decoded_exact_wire_spans"
            elif mode == "short-quote-id" and returned in original_tuples:
                outcome = "model_returned_full_exact_original_span"
            elif mode == "short-quote-id":
                eid, start, end, quote = returned
                # The pinned deterministic verifier rejects an unread interval or a
                # quote unequal to the indicated read substring. Keep that reply
                # verbatim so the original issue/repair and trace path executes.
                for source, low, high, text in original_tuples:
                    if source == eid and low <= start < end <= high and text[start-low:end-low] == quote:
                        raise ValueError("Provider emitted a valid subspan outside the allowed exact tuples")
                outcome = "model_invalid_quote_to_native_verifier"
            else:
                raise ValueError("Model quote outside allowed wire tuples")
            if stats is not None:
                stats[outcome] += 1
    if validate_action:
        WorkerAction.model_validate(action)
    fixed = deepcopy(body)
    fixed["choices"][0]["message"]["content"] = json.dumps(action, ensure_ascii=False)
    return fixed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoding", choices=["inline", "literal", "literal-pattern", "inline-pattern", "json-literal-enum", "short-quote-id"])
    parser.add_argument("--generation-prices", nargs="+", metavar="LEDGER_SHA256")
    parser.add_argument("--case", type=int, default=0)
    parser.add_argument("--archived-multispan", action="store_true",
                        help="Use the existing three-read September terminal worker prompt")
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.generation_prices:
        lookup_generation_prices(args.generation_prices)
        return
    if args.encoding is None:
        parser.error("Provide --encoding or --generation-prices")
    config_path = materialize()
    import httpx
    import research_native_revision as n

    run = ROOT / "research_runs/native_guided/packet-terminal/2026-09-01" if args.archived_multispan else SNAP / "native/2026-10-01"
    calls = [json.loads(l) for l in (run / "model_calls.jsonl").read_text(encoding="utf-8").splitlines()]
    seen = set()
    cases = []
    for record in calls:
        observed = [x["result"]["span"] for x in record["payload"].get("observations", [])
                    if isinstance(x.get("result"), dict) and x["result"].get("span")]
        if not (record["payload"].get("final_action_required") and (len(observed) > 1 if args.archived_multispan else "native_billing_unknown" in str(record.get("error_message")))):
            continue
        key = hashlib.sha256(n._wire(record["payload"])).hexdigest()
        if key not in seen:
            cases.append(record)
            seen.add(key)
    record = cases[args.case]
    label = f"{args.encoding}-{'archived-multispan-' if args.archived_multispan else ''}{args.case}"
    output = SNAP / "probes" / label
    output.mkdir(exist_ok=True, parents=True)
    receipt = output / "receipt.json"
    if receipt.exists():
        print(receipt.read_text(encoding="utf-8"), flush=True)
        return
    config = n.load_adaptive_config(config_path)
    roles = config.agents.model_copy(update={"cache_path": output / "cache", "recordings_path": output / "recordings"})
    dotenv = ROOT / ".env"
    if not dotenv.is_file():
        dotenv = ROOT.parents[1] / ".env"
    shared = n.OpenRouterResearch(dotenv, LEDGER, SHARED_LIMIT)
    meter = n.NativeTransport(shared, 0.05, production_wire=True)
    details = {}
    old_parser = n._provider_error_fields
    original_post = n.httpx.post

    def http_post(*params, **kwargs):
        try:
            reply = original_post(*params, **kwargs)
        except httpx.HTTPError as exc:
            details["transport_error_type"] = type(exc).__name__
            raise
        details["upstream_http_status"] = reply.status_code
        details["upstream_content_type"] = reply.headers.get("content-type")
        try:
            envelope = reply.json()
            details["envelope_fields"] = sorted(envelope)
            details["envelope_error"] = diagnostics(reply.status_code, envelope) if envelope.get("error") else None
            details["usage_fields"] = sorted(envelope.get("usage") or {})
            details["choices"] = len(envelope.get("choices") or [])
            if details["choices"]:
                choice = envelope["choices"][0]
                details["finish_reason"] = choice.get("finish_reason")
                details["choice_error"] = str(choice["error"])[:300] if choice.get("error") else None
                try:
                    action = n.WorkerAction.model_validate_json(choice["message"]["content"])
                    details["wire_action_schema_valid"] = True
                    details["wire_action"] = action.tool
                except (KeyError, ValueError, TypeError):
                    details["wire_action_schema_valid"] = False
        except (AttributeError, TypeError, ValueError):
            details["envelope_parse_failed"] = True
        return reply

    def diagnostics(status, body):
        fields = old_parser(status, body)
        error = body.get("error") or {}
        provider = (error.get("metadata") or {}).get("raw")
        try:
            provider = json.loads(provider)["error"]["message"] if isinstance(provider, str) else None
        except (KeyError, TypeError, ValueError):
            provider = None
        fields["message"] = str(provider or error.get("message", ""))[:750]
        return fields

    def send(request):
        body = json.loads(request.content)
        schema = body["response_format"]["json_schema"]["schema"]
        before = schema["$defs"]["SourceSpan"]
        schema["$defs"]["SourceSpan"] = equivalent(before, args.encoding)
        # Only the SourceSpan type definition changes; prompts, other fields and sampling stay identical.
        details.update(original_schema_hash=hashlib.sha256(n._wire(before)).hexdigest(),
                       equivalent_schema_hash=hashlib.sha256(n._wire(schema["$defs"]["SourceSpan"])).hexdigest(),
                       branches=len(before["anyOf"]), prompt_sha256=hashlib.sha256(n._wire(body["messages"])).hexdigest())
        routed = httpx.Request("POST", request.url, content=n._wire(body))
        prompt_price, completion_price, _ = n.MODEL_RATES[body["model"]]
        pinned = dict(body, provider={"only": ["openai"], "require_parameters": True, "allow_fallbacks": False,
                                    "max_price": {"prompt": prompt_price, "completion": completion_price, "request": 0}})
        details["ledger_key"] = hashlib.sha256(b"native-sdk-wire-v1\0" + n._wire(pinned)).hexdigest()
        meter.validate_unpriced_body = lambda submitted, raw: decoded_worker(raw, before, args.encoding)
        response = meter.request(routed)
        details["sdk_http_status"] = response.status_code
        if response.is_success:
            return httpx.Response(200, request=request, json=decoded_worker(response.json(), before, args.encoding))
        return response

    try:
        with patch.object(n, "_provider_error_fields", diagnostics), patch.object(n.httpx, "post", http_post), httpx.Client(transport=httpx.MockTransport(send)) as channel:
            client = n.MeteredNativeClient(roles, channel)
            result = client.generate(record["role"], record["payload"], n.WorkerAction, attempt_type=record["attempt_type"])
            details["validated_action"] = result.raw["tool"]
    except Exception as exc:
        details["local_error"] = str(exc)[:200]
    details.update(encoding=args.encoding, case=args.case, provider_errors=meter.provider_errors,
                   new_attempts=meter.paid_attempts, charged_or_reserved_usd=meter.held / n.NANOS_PER_DOLLAR)
    receipt.write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(details), flush=True)


if __name__ == "__main__":
    main()
