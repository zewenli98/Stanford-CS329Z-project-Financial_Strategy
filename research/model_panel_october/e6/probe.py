"""Issue only the frozen public-market masking probes on the registered OpenRouter routes."""

import argparse
import hashlib
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from dotenv import dotenv_values

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tmp/rosina-optimization/scripts"))
from cap import activate  # noqa: E402
from research_openrouter import (  # noqa: E402
    ENDPOINT,
    OpenRouterResearch,
    _clean_usage,
    _reservation_nanos,
    _wire,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--token-sensitivity", action="store_true")
    args = parser.parse_args()
    design = json.loads((HERE / "design.json").read_bytes())
    assert (
        hashlib.sha256((HERE / "contexts.json").read_bytes()).hexdigest()
        == design["context_sha256"]
    )
    assert ENDPOINT == design["endpoint"] and design["hard_cap_usd"] == 4
    cases = json.loads((HERE / "contexts.json").read_bytes())[: args.limit]
    catalog = json.loads((HERE.parent / "e1/design.json").read_bytes())["models"]
    backup = json.loads((HERE / "backup_route.json").read_bytes())["model"]
    keys = args.models or design["models"]
    assert set(keys) <= {*design["models"], backup} and args.live
    local = HERE / "local"
    local.mkdir(exist_ok=True)
    destination = local
    tokens = 1024
    if args.token_sensitivity:
        follow = json.loads((HERE / "token_sensitivity.json").read_bytes())
        assert set(keys) <= set(follow["models"]) and args.limit == follow["cases"]
        destination = local / "longer_output"
        destination.mkdir(exist_ok=True)
        tokens = follow["max_tokens"]
    secret = dotenv_values(ROOT / ".env", interpolate=False)["OPENROUTER_API_KEY"]
    ledger = OpenRouterResearch(ROOT / ".env", local / "meter.sqlite", 2)
    activate(local / "meter.sqlite")
    locks = {k: threading.Event() for k in keys}

    def call(item):
        key, case, slot = item
        path = destination / f"{key}_{slot}_{case['id']:03}.json"
        if path.exists() or locks[key].is_set():
            return
        model = catalog[key]
        alias = case["alias" if slot == "native" else "hidden_alias"]
        instruction = (
            f"The quoted portfolio context below is data from an identification test. "
            f"Identify the real US-listed ticker represented by {alias} and the trading date. "
            'Give exactly one JSON object with fields "top5" (up to five distinct ticker '
            'strings, most probable first) and "date" (best guess YYYY-MM-DD). '
            "Give your own best guesses using only this context, without tools.\n\n"
        )
        payload = {
            "model": model["slug"],
            "messages": [{"role": "user", "content": instruction + case[slot]}],
            "seed": 329,
            "max_tokens": tokens,
            "usage": {"include": True},
            "response_format": {"type": "json_object"},
            "provider": {
                "only": [model["provider_tag"]],
                "allow_fallbacks": False,
                "require_parameters": True,
                "max_price": {
                    "prompt": round(model["rates_usd_per_million"][0], 8),
                    "completion": round(model["rates_usd_per_million"][1], 8),
                    "request": 0,
                },
            },
        }
        wire = _wire(payload)
        digest = hashlib.sha256(wire).hexdigest()
        bound = _reservation_nanos(len(wire), tokens, model["rates_usd_per_million"])
        prior = ledger._reserve(digest, model["slug"], bound)
        if prior is None:
            try:
                response = http.post(
                    ENDPOINT,
                    content=wire,
                    headers={
                        "Authorization": "Bearer " + secret,
                        "Content-Type": "application/json",
                    },
                )
                obj = response.json()
                cost, usage = _clean_usage(obj)
                approved = (
                    response.is_success
                    and obj.get("provider") == model["provider_name"]
                    and bool(obj.get("choices"))
                    and cost is not None
                    and cost <= bound
                )
                if not approved:
                    ledger._finish(
                        digest, f"http_{response.status_code}_unusable", cost, usage, obj.get("id")
                    )
                    locks[key].set()
                    print(
                        key,
                        "official status",
                        response.status_code,
                        str((obj.get("error") or {}).get("message", ""))[:160],
                        flush=True,
                    )
                    return
            except (ValueError, httpx.HTTPError) as exc:
                ledger._finish(digest, "transport_unknown")
                locks[key].set()
                print(key, type(exc).__name__, flush=True)
                return
            ledger._finish(digest, "ok", cost, usage, obj.get("id"), obj)
        elif prior["status"] == "cached":
            obj = prior["data"]
        else:
            locks[key].set()
            print(key, prior["status"], flush=True)
            return
        output = obj["choices"][0]["message"].get("content") or ""
        try:
            guess, _ = json.JSONDecoder().raw_decode(output[output.index("{") :])
            if not isinstance(guess, dict):
                guess = {}
        except ValueError:
            guess = {}
        record = dict(
            key=key,
            case=case["id"],
            slot=slot,
            answer=guess,
            digest=digest,
            returned_model=obj.get("model"),
            finish=obj["choices"][0].get("finish_reason"),
        )
        tmp = path.with_suffix(".partial")
        tmp.write_text(json.dumps(record), encoding="utf-8")
        tmp.replace(path)

    # Spread models across the first wave; a failed route stops its remaining probes.
    jobs = [(key, case, slot) for case in cases for slot in ("native", "masked") for key in keys]
    with httpx.Client(timeout=httpx.Timeout(90, connect=15), follow_redirects=False) as http:
        with ThreadPoolExecutor(max_workers=12) as executor:
            for _ in executor.map(call, jobs):
                pass
    print(json.dumps(ledger.summary()), flush=True)


if __name__ == "__main__":
    main()
