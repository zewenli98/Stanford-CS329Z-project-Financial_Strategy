"""Run the original October manager, changing only the priced model route and requested seed."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx
from design import HERE, ROOT, sha
from dotenv import dotenv_values
from openai import OpenAI

LOCAL = HERE / "local"
DESIGN = json.loads((HERE / "design.json").read_bytes())
sys.path.insert(0, str(ROOT / "research/rosina_main_study/native"))
from run_native import ARCHIVE, source  # noqa: E402


class Halt(BaseException):
    """Stop the study on a metering/provider failure, before native retries a failed route."""


def run(a):
    model = DESIGN["models"][a.key]
    target = LOCAL / a.phase / a.key / str(a.seed)
    target.mkdir(parents=True, exist_ok=True)
    out = target / "native.json"
    if out.exists():
        return
    if sha(HERE / "watchlist.csv") != DESIGN["watchlist_sha256"]:
        raise Halt("Changed October signal")
    secret = dotenv_values(ROOT / ".env", interpolate=False).get("OPENROUTER_API_KEY")
    if not secret:
        raise Halt("No configured project credential")
    os.environ["OPENROUTER_API_KEY"] = secret
    os.chdir(ARCHIVE)
    with tempfile.TemporaryDirectory() as tree:
        days, reb = source(Path(tree))
        from research_openrouter import (
            ENDPOINT,
            OpenRouterResearch,
            _clean_usage,
            _reservation_nanos,
            _wire,
        )

        class Ledger(OpenRouterResearch):
            maximum_budget_usd = 31

        ledger = Ledger(ROOT / ".env", LOCAL / "meter.sqlite", 31)
        with ledger._transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS detail(digest TEXT PRIMARY KEY, slot TEXT,
            stage TEXT, seed INTEGER, arm TEXT, day TEXT, batch TEXT, elapsed REAL, provider TEXT,
            response_model TEXT, message TEXT)""")
            db.execute("""CREATE TABLE IF NOT EXISTS traces(slot TEXT,stage TEXT,seed INTEGER,
            arm TEXT,day TEXT,batch TEXT,trace TEXT,PRIMARY KEY(slot,stage,seed,arm,day,batch))""")
        context = threading.local()
        veto = threading.Event()
        slug = model["slug"]
        provider = model["provider_tag"]
        rates = model["rates_usd_per_million"]
        endpoints = json.loads((HERE / "catalog.json").read_bytes())["candidates"][slug][
            "endpoints"
        ]
        endpoint = next(e for e in endpoints if e["tag"] == provider)
        context_limit = int(endpoint["context_length"])
        http = httpx.Client(timeout=httpx.Timeout(150, connect=15), follow_redirects=False)

        def gateway(request):
            if veto.is_set():
                raise Halt("Earlier request stopped this run")
            p = json.loads(request.content)
            if (
                str(request.url) != ENDPOINT
                or request.method != "POST"
                or p["model"] != slug
                or p["tools"] != days._TOOLS
            ):
                raise Halt("Unexpected endpoint, model or tools")
            if not p["messages"][0]["content"].startswith("Before the regular session opens on "):
                raise Halt("Unexpected manager request")
            if p["max_tokens"] != 8000 or p["tool_choice"] != "auto":
                raise Halt("Changed native model settings")
            p.update(
                seed=a.seed,
                provider={
                    "only": [provider],
                    "allow_fallbacks": False,
                    "require_parameters": True,
                    "max_price": {"prompt": rates[0], "completion": rates[1], "request": 0},
                },
            )
            wire = _wire(p)
            arm, day, batch = context.tags
            scope = "|".join((a.key, a.phase, str(a.seed), arm, day, batch)).encode() + b"\x00"
            base = hashlib.sha256(scope + wire).hexdigest()
            # Long synthetic tool transcripts can exceed the research adapter's old byte guard.
            # The billed prompt is bounded by both serialized bytes + framing and the verified
            # endpoint context. Protect against every price tier the request could reach.
            prompt_bound = min(len(wire), context_limit)
            reserve_rates = list(rates)
            for tier in endpoint["pricing"].get("overrides", []):
                if min(context_limit, prompt_bound + 4096) >= tier.get("min_prompt_tokens", 0):
                    for i, key in enumerate(("prompt", "completion", "input_cache_write")):
                        reserve_rates[i] = max(reserve_rates[i], float(tier.get(key, 0)) * 1e6)
            bound = _reservation_nanos(prompt_bound, 8000, reserve_rates)
            # A preidentified, repeatedly empty response can receive one delayed single-worker
            # attempt. Other requests keep their original bound.
            cached_late = False
            if a.key == "gemini-lite":
                with ledger._transaction() as db:
                    cached_late = db.execute(
                        "SELECT 1 FROM responses WHERE digest=?", (base + ":retry3",)
                    ).fetchone()
            limit = 3 if base in a.late_digest or cached_late else a.retries
            for num in range(limit + 1):
                digest = base if num == 0 else base + f":retry{num}"
                prior = ledger._reserve(digest, slug, bound)
                if prior is None:
                    break
                if prior["status"] == "cached":
                    return httpx.Response(200, request=request, json=prior["data"])
                if prior["status"] not in (
                    "previous_network_unknown",
                    "previous_http_429_unknown",
                    "previous_http_500_unknown",
                    "previous_http_502_unknown",
                    "previous_http_503_unknown",
                    "previous_http_200_unknown",
                ):
                    raise Halt(prior["status"])
            else:
                raise Halt("Unknown prior attempt retained; retry not authorized for this run")
            tags = (digest, a.key, a.phase, a.seed, arm, day, batch)
            with ledger._transaction() as db:
                db.execute("INSERT INTO detail VALUES(?,?,?,?,?,?,?,NULL,NULL,NULL,NULL)", tags)
            start = time.monotonic()
            try:
                response = http.post(
                    ENDPOINT,
                    content=wire,
                    headers={
                        "Authorization": "Bearer " + secret,
                        "Content-Type": "application/json",
                    },
                )
                body = response.json()
                if not isinstance(body, dict):
                    raise ValueError("Expected object")
            except (httpx.HTTPError, ValueError) as exc:
                ledger._finish(digest, "network_unknown")
                with ledger._transaction() as db:
                    db.execute(
                        "UPDATE detail SET elapsed=?, message=? WHERE digest=?",
                        (time.monotonic() - start, type(exc).__name__, digest),
                    )
                if num < limit and isinstance(
                    exc, (httpx.ReadTimeout, httpx.RemoteProtocolError, httpx.ConnectTimeout)
                ):
                    time.sleep(3)
                    return gateway(request)
                veto.set()
                raise Halt(f"Official request incomplete: {type(exc).__name__}") from exc
            charge, usage = _clean_usage(body)
            provider_seen = body.get("provider")
            returned = body.get("model")
            model_match = returned in {slug, model["canonical_slug"]} or (
                isinstance(returned, str) and returned.startswith(slug + "-")
            )
            ok = (
                bool(body.get("choices"))
                and response.is_success
                and charge is not None
                and charge <= bound
                and provider_seen == model["provider_name"]
                and model_match
            )
            status = (
                "ok"
                if ok
                else f"http_{response.status_code}"
                + ("_unknown" if charge is None else "_rejected")
            )
            err = str((body.get("error") or {}).get("message", ""))[:400]
            ledger._finish(digest, status, charge, usage, body.get("id"), body if ok else None)
            with ledger._transaction() as db:
                db.execute(
                    "UPDATE detail SET elapsed=?,provider=?,response_model=?,message=? "
                    "WHERE digest=?",
                    (time.monotonic() - start, provider_seen, returned, err, digest),
                )
            if not ok:
                if num < limit and (
                    response.status_code in (429, 500, 502, 503)
                    or (status == "http_200_unknown" and "retry your request" in err.lower())
                ):
                    time.sleep(3)
                    return gateway(request)
                veto.set()
                raise Halt(f"{status}, provider={provider_seen}, model={returned}, {err}")
            if base in a.late_digest and a.stop_on_restored:
                veto.set()
                raise Halt("Delayed native response recovered and cached")
            return httpx.Response(200, request=request, json=body)

        client = OpenAI(
            api_key="local-meter",
            base_url=ENDPOINT.removesuffix("/chat/completions"),
            max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(gateway)),
        )
        reb.OpenAI = lambda **k: client
        days.MODEL = reb.MODEL = slug
        original = reb._ask_model

        def inspect(client, session, index_stats, rows, users, universe, memory_notes, **kw):
            arm = "B" if kw["range_signal"] else "A"
            batch = ",".join(str(u["user"]) for u in users)
            context.tags = (arm, str(session), batch)
            orders, trace = original(
                client, session, index_stats, rows, users, universe, memory_notes, **kw
            )
            with ledger._transaction() as db:
                db.execute(
                    "INSERT OR REPLACE INTO traces VALUES(?,?,?,?,?,?,?)",
                    (
                        a.key,
                        a.phase,
                        a.seed,
                        arm,
                        str(session),
                        batch,
                        json.dumps(
                            dict(trace, raw_orders=orders),
                            default=lambda x: sorted(x) if isinstance(x, set) else str(x),
                        ),
                    ),
                )
            return orders, trace

        reb._ask_model = inspect
        grid = days.user_grid()
        if a.phase == "smoke":
            reb.user_grid = lambda: [u for u in grid if u["user"] in DESIGN["smoke_users"]]
        if a.phase == "full":
            # Observe both arms at the original fill, before native reporting discards A's holdings.
            # Neither the submitted orders, fills nor downstream account state are modified.
            native_execute, native_score = reb.execute_open, reb.score_alternatives
            captured = {}
            daily = {}

            def observe_execute(*values, **kw):
                state, filled, record = native_execute(*values, **kw)
                captured[id(record)] = dict(filled)
                return state, filled, record

            def observe_score(plans, before, record, *values, **kw):
                arm = "B" if record["strategy"] == "llm_with_range" else "A"
                d = record["session"]
                uid = record["user"]
                daily[(arm, uid)] = dict(
                    date=d,
                    user=uid,
                    arm=arm,
                    weights=captured.pop(id(record)),
                    cap=record["volatility_cap"],
                    estimated_cap=plans["estimated_range_cap"],
                    index_return=record["index_return"],
                    index_range=record["index_range"],
                    nav=record["closing_nav"],
                    start_nav=record["starting_nav"],
                    execution_nav=record["execution_nav"],
                    traded=record["traded_dollars"],
                )
                if len(daily) == 100:
                    assert {r["date"] for r in daily.values()} == {d}
                    path = target / (d + ".json")
                    temp = path.with_suffix(".pending")
                    temp.write_text(json.dumps(list(daily.values())), encoding="utf8")
                    temp.replace(path)
                    daily.clear()
                return native_score(plans, before, record, *values, **kw)

            reb.execute_open, reb.score_alternatives = observe_execute, observe_score
        dates = DESIGN["dates"][:2] if a.phase == "smoke" else DESIGN["dates"]
        sys.argv = [
            sys.argv[0],
            "--starting-portfolios",
            "1",
            "--days",
            str(len(dates)),
            "--end-session",
            dates[-1],
            "--arms",
            "llm_history_only,llm_with_range",
            "--seed",
            "329",
            "--watchlists",
            str(HERE / "watchlist.csv"),
            "--output",
            str(out),
            "--workers",
            str(2 if a.phase == "smoke" else a.workers),
        ]
        try:
            reb.main()
        finally:
            http.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["smoke", "full"])
    p.add_argument("key", choices=DESIGN["models"])
    p.add_argument("seed", type=int, choices=DESIGN["replicate_ids"])
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--retries", type=int, choices=[0, 1, 2], default=0)
    p.add_argument("--late-digest", action="append", default=[])
    p.add_argument("--stop-on-restored", action="store_true")
    args = p.parse_args()
    if args.late_digest and (
        args.workers != 1 or args.phase != "full" or any(len(k) != 64 for k in args.late_digest)
    ):
        p.error("A delayed repair requires a known original request and one worker.")
    try:
        run(args)
    except Halt as exc:
        print(f"HALT {exc}", flush=True)
        sys.exit(2)
