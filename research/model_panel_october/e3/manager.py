"""Run frozen E3 manager decisions. Model requests require --live and the independent $15 ledger."""

import argparse
import copy
import importlib
import json
import sqlite3
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx
import numpy as np
import polars as pl
from openai import OpenAI
from prepare import CAP, HERE, LEDGER, LOCAL, NEW, SEEDS, cross, sha

meter = importlib.import_module("paired_portfolio_client")

MODES = ("native", "values_only", "rank_no_hint")
SCHEDULE = [
    ("shuffled", 329),
    ("H20", 330),
    ("shuffled", 330),
    ("oracle", 329),
    ("oracle", 330),
    *((arm, seed) for arm in NEW[2:] for seed in SEEDS),
    ("A", 330),
    ("B", 330),
]


def bound(function, **globals_to_replace):
    """Isolate the pinned function's globals per interface; threads never mutate main modules."""
    clone = types.FunctionType(
        function.__code__,
        {**function.__globals__, **globals_to_replace},
        function.__name__,
        function.__defaults__,
        function.__closure__,
    )
    clone.__kwdefaults__ = function.__kwdefaults__
    return clone


def tools_for(mode):
    tools = copy.deepcopy(cross.days._TOOLS)
    if mode != "native":
        screen = next(t["function"] for t in tools if t["function"]["name"] == "screen")
        screen["description"] = screen["description"].split(" range_rank is the target")[0]
        if mode == "values_only":
            screen["parameters"]["properties"]["sort"]["enum"].remove("range_rank")
    return tools


def clients_for(mode, ledger, prior_last_rowid):
    schema = tools_for(mode)
    dispatch = bound(meter.PortfolioTransport.request, _TOOLS=schema)

    class Transport(meter.PortfolioTransport):
        def _reserve(self, digest, reserved):
            # Some HTTP-200 gateway envelopes omit both choices and usage. Keep
            # each unresolved reservation and allow two separately metered attempts.
            with sqlite3.connect(self.ledger._ledger_path) as db:
                for index in range(3):
                    key = digest if index == 0 else f"{digest}:empty-reply-{index}"
                    receipt = db.execute(
                        "SELECT status FROM attempts WHERE digest=?", (key,)
                    ).fetchone()
                    if not receipt or receipt[0] != "portfolio_http_200_billing_unknown":
                        break
                else:
                    raise RuntimeError("Three metered incomplete HTTP-200 replies")
            return super()._reserve(key, reserved)

        def request(self, req):
            body = json.loads(req.content)
            prompt = body["messages"][0]["content"]
            if mode != "native":
                assert (
                    "Where available, predicted_range" not in prompt
                    and "risk reference" not in json.dumps(schema)
                )
            scope = thread.audit
            scope["wire_messages"] += 1
            for message in body["messages"]:
                if message["role"] != "tool":
                    continue
                for row in json.loads(message["content"]).get("rows", []):
                    if mode == "values_only" and "range_rank" in row:
                        raise ValueError("Rank field leaked to the values-only arm")
                    if "predicted_range" in row:
                        scope["value_rows"].add(row["symbol"])
                    if "range_rank" in row:
                        scope["rank_rows"].add(row["symbol"])
            return dispatch(self, req)

    return {
        seed: OpenAI(
            api_key="metered-locally",
            base_url=meter.ENDPOINT.removesuffix("/chat/completions"),
            max_retries=0,
            http_client=httpx.Client(
                transport=httpx.MockTransport(
                    Transport(ledger, seed, resume_pending_through=prior_last_rowid).request
                )
            ),
        )
        for seed in SEEDS
    }


thread = threading.local()


def ask_for(mode):
    schema = tools_for(mode)
    create = bound(cross.days._create_with_retry, _TOOLS=schema)

    def judge(name, args, universe):
        if (
            mode == "values_only"
            and name == "screen"
            and isinstance(args, dict)
            and args.get("sort") == "range_rank"
        ):
            return False, "unsupported sort field"
        return cross.days.judge_tool_call(name, args, universe)

    daily = bound(cross.days._ask_model, _create_with_retry=create, judge_tool_call=judge)

    def ask(*args, range_signal, **kwargs):
        return daily(*args, range_signal=(mode == "native" and range_signal), **kwargs)

    native_days = types.SimpleNamespace(
        _ask_model=ask, _accepted_weights=cross.days._accepted_weights
    )

    def capture(path, record):
        thread.record = record

    return bound(cross.ask, days=native_days, write_json=capture)


def publish(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    for attempt in range(12):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(min(0.12 * (2**attempt), 2))


def inputs():
    design = json.loads((HERE / "design.json").read_bytes())
    assert design["panel_sha256"] == sha(HERE / "signals.parquet")
    data, users, aliases, raw_hashes = cross.inputs(list(range(1, 51)))
    assert raw_hashes == design["frozen_signal_sha256"] and list(data) == design["sessions"]
    signals = pl.read_parquet(HERE / "signals.parquet").partition_by("date", as_dict=True)
    for date, d in data.items():
        signal = {row["alias"]: row for row in signals[date,].to_dicts()}
        by_alias = {row["symbol"]: row for row in d["pools"]["H20"]}
        for alias, row in signal.items():
            assert aliases[row["ticker"]] == alias
            assert np.isclose(by_alias[alias]["predicted_range"], row["H20"], rtol=0, atol=2e-15)
            assert by_alias[alias]["range_rank"] == row["native_h20_rank"]
            assert np.isclose(d["realized"][row["ticker"]], row["realized"], rtol=0, atol=2e-12)
        for source in NEW:
            values = {}
            for alias, s in signal.items():
                if source == "shuffled":
                    origin = by_alias[aliases[s["shuffled_source_ticker"]]]
                    values[alias] = origin["predicted_range"]
                elif source in ("rank_no_hint", "values_only"):
                    values[alias] = by_alias[alias]["predicted_range"]
                else:
                    values[alias] = s[source]
            ranks = {a: i for i, a in enumerate(sorted(values, key=lambda a: (-values[a], a)), 1)}
            rows = []
            for historic in d["pools"]["A"]:
                alias = historic["symbol"]
                row = {**historic, "predicted_range": values[alias]}
                if source != "values_only":
                    row["range_rank"] = (
                        signal[alias]["shuffled_rank"] if source == "shuffled" else ranks[alias]
                    )
                rows.append(row)
            d["pools"][source] = rows
    return design, data, users, aliases


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--live", action="store_true")
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--workers", type=int, default=20)
    cfg = cli.parse_args()
    if not cfg.live:
        cli.error("Paid sampling requires --live")
    design, data, _, aliases = inputs()
    LOCAL.mkdir(exist_ok=True)
    limit_file = HERE / "effective_cap.json"
    cap = json.loads(limit_file.read_bytes())["ceiling_usd"] if limit_file.exists() else CAP
    if not 0 < cap <= CAP:
        raise ValueError("Invalid effective ceiling")
    ledger = cross.OpenRouterResearch(cross.ROOT / ".env", LEDGER, cap)
    with sqlite3.connect(LEDGER.resolve().as_uri() + "?mode=ro", uri=True) as db:
        prior_last_rowid = db.execute("SELECT COALESCE(MAX(rowid),0) FROM attempts").fetchone()[0]
    clients = {m: clients_for(m, ledger, prior_last_rowid) for m in MODES}
    asks = {m: ask_for(m) for m in MODES}
    planned = [
        (source, seed, date, g) for source, seed in SCHEDULE for date in data for g in range(5)
    ]

    def path(job):
        source, seed, date, g = job
        return LOCAL / "orders" / str(seed) / str(g) / f"{date}_{source}.json"

    def run(job):
        source, seed, date, g = job
        folder = path(job).parent
        mode = source if source in MODES else "native"
        ids = design["batches"][g]
        d = {**data[date], "profiles": [r for r in data[date]["profiles"] if r["user"] in ids]}
        assert [r["user"] for r in d["profiles"]] == ids
        thread.audit = {"wire_messages": 0, "value_rows": set(), "rank_rows": set()}
        # The original harness always selects key 329 here. Bind the requested replicate client.
        asks[mode]((date, source, d), {329: clients[mode][seed]}, aliases, folder)
        record = thread.record
        record.update(
            seed=seed,
            mode=mode,
            tool_schema_sha256=tool_hash(mode),
            seen_value_stocks=len(thread.audit["value_rows"]),
            seen_rank_stocks=len(thread.audit["rank_rows"]),
            messages=thread.audit["wire_messages"],
        )
        assert record["usage"]["requests"] > 0 and record["messages"] >= record["usage"]["requests"]
        publish(path(job), record)

    def done(job):
        return path(job).is_file() and json.loads(path(job).read_bytes()).get("seed") == job[1]

    smoke = planned[0]
    if not done(smoke):
        if not cfg.smoke:
            raise RuntimeError("Complete the priced --smoke run before scaling")
        run(smoke)
    if cfg.smoke:
        print("Priced smoke", ledger.summary(), flush=True)
        return
    remaining = [j for j in planned if not done(j)]
    with ThreadPoolExecutor(max_workers=cfg.workers) as pool:
        pending = {pool.submit(run, j): j for j in remaining}
        for i, f in enumerate(as_completed(pending), 1):
            try:
                f.result()
            except Exception:
                for other in pending:
                    other.cancel()
                print("Stopped on", pending[f], ledger.summary(), flush=True)
                raise
            if i % 100 == 0:
                print("Finished", i, "of", len(pending), ledger.summary(), flush=True)
    print("ALL COMPLETE", ledger.summary(), flush=True)


def tool_hash(mode):
    import hashlib

    return hashlib.sha256(json.dumps(tools_for(mode), sort_keys=True).encode()).hexdigest()


if __name__ == "__main__":
    main()
