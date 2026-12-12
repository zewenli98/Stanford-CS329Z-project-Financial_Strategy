"""Compare one-shot and risk-reviewed managers in Rosina's continuous monthly simulator."""

import argparse
import hashlib
import json
import os
import random
import sqlite3
import sys
import tempfile
import time
import zlib
from decimal import Decimal
from pathlib import Path
from types import FunctionType

import httpx
from dotenv import dotenv_values

HERE = Path(__file__).resolve().parent
PANEL = HERE.parent
ROOT = PANEL.parents[1]
sys.path.insert(0, str(ROOT / "research/rosina_main_study/native"))
from run_native import ARCHIVE, source  # noqa: E402


class PromptCaptured(Exception):
    pass


def intercept(client, messages):
    raise PromptCaptured(messages[0]["content"])


def original_prompt(days, args, kwargs):
    native = days._ask_model
    capture = FunctionType(
        native.__code__,
        dict(native.__globals__, _create_with_retry=intercept),
        native.__name__,
        native.__defaults__,
        native.__closure__,
    )
    capture.__kwdefaults__ = native.__kwdefaults__
    try:
        capture(*args, **kwargs)
    except PromptCaptured as exc:
        value = exc.args[0]
        value = value.replace(
            "Working memory is today's tool results.",
            "The stock table and benchmark below contain today's information.",
        )
        value = value.replace(
            "Use get_index, screen and get_symbols on the S&P 100.",
            "Use the supplied S&P 100 stock table and index summary.",
        )
        value = value.replace(
            "the S&P 100 table returned by screen or get_symbols.", "the S&P 100 table below."
        )
        return value
    raise ValueError("Failed to recover original pre-open instructions")


def risk_check(days, draft, users, rows, universe, index_range, field):
    by_user = {r["user"]: r for r in draft if isinstance(r, dict) and type(r.get("user")) is int}
    out = []
    width = {r["symbol"]: r[field] for r in rows}
    for u in users:
        decision = by_user.get(u["user"], {})
        weights = days._accepted_weights(decision, universe)
        valid = bool(weights) or decision.get("holdings") == []
        implied = sum(min(w, 0.4) * width[name] for name, w in weights.items()) if valid else None
        out.append(
            dict(
                user=u["user"],
                draft_usable=valid,
                implied_range=implied,
                estimated_range_cap=max(0.0, index_range + u["extra_volatility"]),
            )
        )
    return out


class Gateway:
    def __init__(self, seed, replay):
        from research_openrouter import ENDPOINT, OpenRouterResearch

        self.endpoint = ENDPOINT
        assert ENDPOINT == "https://openrouter.ai/api/v1/chat/completions"
        self.seed = seed
        self.route = json.loads((PANEL / "e1/design.json").read_bytes())["models"]["luna"]
        self.replay = replay
        if replay:
            self.key = "offline-replay"
            self.http = None
            with sqlite3.connect(HERE / "local/request_bodies.sqlite") as db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS requests "
                    "(digest TEXT PRIMARY KEY, compressed_wire BLOB NOT NULL)"
                )
                db.execute(
                    "CREATE TABLE IF NOT EXISTS decisions "
                    "(variant TEXT, seed INTEGER, day TEXT, arm TEXT, users TEXT, "
                    "stage TEXT, digest TEXT, PRIMARY KEY(variant,seed,day,arm,users,stage))"
                )
            return
        self.key = dotenv_values(ROOT / ".env", interpolate=False)["OPENROUTER_API_KEY"]
        ceiling = json.loads((PANEL / "design.json").read_bytes())["stage_ceilings_usd"][
            "E8_E9_architecture"
        ]

        class StageLedger(OpenRouterResearch):
            def _request_budget(self, database):
                registered = json.loads((PANEL / "design.json").read_bytes())
                caps = {k: Decimal(str(v)) for k, v in registered["stage_ceilings_usd"].items()}
                assert sum(caps.values()) <= registered["authorization_usd"] == 50
                return int(caps["E8_E9_architecture"] * 10**9)

        self.ledger = StageLedger(ROOT / ".env", HERE / "local/meter.sqlite", ceiling)
        self.http = httpx.Client(timeout=httpx.Timeout(150, connect=15), follow_redirects=False)

    def ask(self, prompt, context):
        from research_openrouter import MAX_REQUEST_BYTES, _clean_usage, _reservation_nanos, _wire

        rates = self.route["rates_usd_per_million"]
        payload = dict(
            model=self.route["slug"],
            messages=[dict(role="user", content=prompt)],
            seed=self.seed,
            max_tokens=8000,
            usage={"include": True},
            response_format={"type": "json_object"},
            provider=dict(
                only=["openai"],
                allow_fallbacks=False,
                require_parameters=True,
                max_price=dict(prompt=rates[0], completion=rates[1], request=0),
            ),
        )
        assert self.route["provider_tag"] == "openai" and payload["model"] == "openai/gpt-5.6-luna"
        wire = _wire(payload)
        if len(wire) > MAX_REQUEST_BYTES:
            raise RuntimeError("Oversized prompt")
        digest = hashlib.sha256(wire).hexdigest()
        bound = _reservation_nanos(len(wire), 8000, rates)
        if self.replay:
            uri = (HERE / "local/meter.sqlite").resolve().as_uri() + "?mode=ro"
            with sqlite3.connect(uri, uri=True) as db:
                stored = db.execute(
                    "SELECT data FROM responses WHERE digest=?", (digest,)
                ).fetchone()
            if stored is None:
                raise ValueError(
                    "Offline reproduction did not match the recorded request " + digest
                )
            prior = {"status": "cached", "data": json.loads(stored[0])}
            with sqlite3.connect(HERE / "local/request_bodies.sqlite", timeout=30) as db:
                db.execute(
                    "INSERT OR IGNORE INTO requests VALUES (?,?)", (digest, zlib.compress(wire))
                )
                db.execute(
                    "INSERT OR REPLACE INTO decisions VALUES (?,?,?,?,?,?,?)", (*context, digest)
                )
        else:
            prior = self.ledger._reserve(digest, self.route["slug"], bound)
        # The reviewer can share an identical draft with the single-call experiment.
        until = time.monotonic() + 160
        while prior and prior["status"] == "previous_pending" and time.monotonic() < until:
            time.sleep(2)
            prior = self.ledger._reserve(digest, self.route["slug"], bound)
        if prior is None:
            try:
                r = self.http.post(
                    self.endpoint,
                    content=wire,
                    headers={
                        "Authorization": "Bearer " + self.key,
                        "Content-Type": "application/json",
                    },
                )
                obj = r.json()
                cost, usage = _clean_usage(obj)
            except (httpx.HTTPError, ValueError):
                self.ledger._finish(digest, "transport_unknown")
                raise RuntimeError("No verifiable priced response") from None
            if not (
                r.is_success
                and obj.get("provider") == "OpenAI"
                and obj.get("choices")
                and cost is not None
                and cost <= bound
            ):
                self.ledger._finish(
                    digest, f"http_{r.status_code}_unusable", cost, usage, obj.get("id")
                )
                raise RuntimeError("Unusable official response")
            self.ledger._finish(digest, "ok", cost, usage, obj.get("id"), obj)
        elif prior["status"] == "cached":
            obj = prior["data"]
        else:
            raise RuntimeError(prior["status"])
        answer = obj["choices"][0]["message"].get("content") or ""
        try:
            decoded = json.loads(answer)
        except ValueError:
            decoded = {}
        proposed = decoded.get("portfolios", []) if isinstance(decoded, dict) else []
        allowed = (
            [r for r in proposed if isinstance(r, dict) and type(r.get("user")) is int]
            if isinstance(proposed, list)
            else []
        )
        return allowed, obj.get("usage") or {}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("variant", choices=["single", "critic", "shuffled"])
    cli.add_argument("seed", type=int, choices=[329, 330])
    cli.add_argument("--days", type=int, choices=[2, 10, 22], default=22)
    cli.add_argument("--workers", type=int, choices=range(1, 7), default=6)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--trace-replay", action="store_true")
    args = cli.parse_args()
    design = json.loads((PANEL / "e1/design.json").read_bytes())
    watch = PANEL / "e1/watchlist.csv"
    assert hashlib.sha256(watch.read_bytes()).hexdigest() == design["watchlist_sha256"]
    out = HERE / "local" / args.variant / str(args.seed) / f"month_{args.days}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and args.live:
        return
    if args.trace_replay and not out.is_file():
        raise ValueError("Offline reproduction requires the original completed account history")
    os.chdir(ARCHIVE)
    with tempfile.TemporaryDirectory() as tree:
        days, reb = source(Path(tree))
        gateway = Gateway(args.seed, args.trace_replay)
        # The native CLI expects an SDK key even though its SDK is replaced by this gateway.
        os.environ["OPENROUTER_API_KEY"] = gateway.key
        reb.OpenAI = lambda **kw: None
        reb.MODEL = days.MODEL = gateway.route["slug"]

        def decide(client, session, index_stats, rows, users, universe, memory_notes, **opts):
            prompt = original_prompt(
                days, (client, session, index_stats, rows, users, universe, memory_notes), opts
            )
            columns = ["symbol", "daily_return", "daily_volatility"]
            if opts["range_signal"]:
                columns += ["predicted_range", "range_rank"]
            forbidden = set(rows[0]) - set(columns)
            assert not forbidden and len(rows) == 100 and all(set(r) == set(columns) for r in rows)
            table = [[r[c] for c in columns] for r in rows]
            if args.variant == "shuffled":
                random.Random("CS329Z-order-" + session.isoformat()).shuffle(table)
            data = {
                "benchmark": days._tool_result(
                    "get_index", {"benchmark": "spx"}, True, "", rows, index_stats
                ),
                "columns": columns,
                "rows": table,
            }
            prompt += "\n" + json.dumps(data, separators=(",", ":"), allow_nan=False)
            prompt += (
                '\nReturn JSON {"portfolios":[{"user":1,"holdings":[{"symbol":"company_0001",'
                '"weight":0.2}],"cash_weight":0.8}]} with an entry for every requested user, '
                "using your own choices."
            )
            context = (
                args.variant,
                args.seed,
                session.isoformat(),
                "B" if opts["range_signal"] else "A",
                ",".join(str(u["user"]) for u in users),
            )
            proposals, usage = gateway.ask(prompt, (*context, "draft"))
            replies = [usage]
            if args.variant == "critic":
                field = "predicted_range" if opts["range_signal"] else "daily_volatility"
                arithmetic = risk_check(
                    days, proposals, users, rows, universe, index_stats["^GSPC"][1], field
                )
                review = (
                    prompt
                    + (
                        "\nReview the draft once as risk reviewer. Consider both goals and the "
                        "estimated cap. The cap uses the historical index range; the actual "
                        "session range is unknown. Retain or revise weights. Return the full final "
                        "portfolio JSON.\n"
                    )
                    + json.dumps(
                        {"draft": proposals, "range_source": field, "per_user_checks": arithmetic},
                        separators=(",", ":"),
                    )
                )
                proposals, usage = gateway.ask(review, (*context, "review"))
                replies.append(usage)
            totals = {
                k: sum(float(r.get(k, 0) or 0) for r in replies)
                for k in ("prompt_tokens", "completion_tokens", "cost")
            }
            totals["requests"] = len(replies)
            return proposals, dict(
                retrieved=set(universe),
                calls=[],
                submitted=bool(proposals),
                submitted_users=[p["user"] for p in proposals],
                usage=totals,
            )

        reb._ask_model = decide
        dates = design["dates"][: args.days]
        sys.argv = [
            sys.argv[0],
            "--starting-portfolios",
            "1",
            "--days",
            str(args.days),
            "--end-session",
            dates[-1],
            "--arms",
            "llm_history_only,llm_with_range",
            "--seed",
            "329",
            "--watchlists",
            str(watch),
            "--output",
            str(Path(tree) / "replay.json" if args.trace_replay else out),
            "--workers",
            str(args.workers),
        ]
        try:
            reb.main()
            if args.trace_replay:
                replayed = json.loads((Path(tree) / "replay.json").read_bytes())
                original = json.loads(out.read_bytes())
                fields = (
                    "session",
                    "user",
                    "strategy",
                    "both_hit",
                    "volatility_hit",
                    "return_hit",
                    "portfolio_return",
                    "turnover_one_way",
                    "cash_weight",
                )

                def ordered(history):
                    return sorted(
                        tuple(r[col] for col in fields) for r in history["strategy_account_days"]
                    )

                assert ordered(replayed) == ordered(original)
        finally:
            if gateway.http is not None:
                gateway.http.close()


if __name__ == "__main__":
    main()
