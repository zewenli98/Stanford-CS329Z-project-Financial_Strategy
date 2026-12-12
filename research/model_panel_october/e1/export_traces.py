"""Recover exact request bytes from local receipts and verify their original ledger hashes."""

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import os
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
from collections import Counter, defaultdict
from pathlib import Path

import httpx
from design import HERE, ROOT, sha
from openai import OpenAI

sys.path.insert(0, str(ROOT / "research/rosina_main_study/native"))
from run_native import ARCHIVE, source

LOCAL = HERE / "local"
DB = LOCAL / "meter.sqlite"
OUT = LOCAL / "requests"
DESIGN = json.loads((HERE / "design.json").read_bytes())


class NoRecordedAnswer(BaseException):
    """A conversation reached the first unrecorded or unanswered native request."""


def connect():
    return sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)


def case(stage, model, seed):
    spec = DESIGN["models"][model]
    folder = OUT / stage / model
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{seed}.jsonl.gz"
    batches = folder / f"{seed}.batches.jsonl.gz"
    smoke_fills = folder / f"{seed}.fills.jsonl.gz"
    meta = folder / f"{seed}.json"
    with connect() as db:
        records = db.execute(
            """SELECT a.digest,a.status,r.data,d.arm,d.day,d.batch
            FROM attempts a JOIN detail d USING(digest) LEFT JOIN responses r USING(digest)
            WHERE d.slot=? AND d.stage=? AND d.seed=? ORDER BY a.rowid""",
            (model, stage, seed),
        ).fetchall()
        traces = {
            (a, d, b): json.loads(t)
            for a, d, b, t in db.execute(
                "SELECT arm,day,batch,trace FROM traces WHERE slot=? AND stage=? AND seed=?",
                (model, stage, seed),
            )
        }
    if not records or any(r[1] == "pending" for r in records):
        raise ValueError("The selected ledger case is missing or still in flight")
    by_digest = defaultdict(list)
    for digest, status, reply, arm, day, batch in records:
        by_digest[digest.split(":", 1)[0]].append((digest, status, reply, arm, day, batch))
    if meta.is_file() and target.is_file():
        audit = json.loads(meta.read_bytes())
        if (
            audit["attempts"] == len(records)
            and audit["requests"] == len(by_digest)
            and audit["file_sha256"] == sha(target)
            and batches.is_file()
            and audit.get("batches_sha256") == sha(batches)
            and (
                stage != "smoke"
                or (smoke_fills.is_file() and audit.get("fills_sha256") == sha(smoke_fills))
            )
        ):
            return
    saved = set()
    replayed = {}
    fills = []
    tags = threading.local()
    lock = threading.Lock()
    complete = (LOCAL / stage / model / str(seed) / "native.json").exists()
    os.environ["OPENROUTER_API_KEY"] = "offline-replay-only"

    def deny_connect(*_args, **_kwargs):
        raise AssertionError("An offline replay attempted a network connection")

    socket.socket.connect = deny_connect
    socket.socket.connect_ex = deny_connect
    os.chdir(ARCHIVE)
    with (
        tempfile.TemporaryDirectory() as tmp,
        gzip.open(
            target.with_suffix(".pending"), "wt", encoding="utf8", compresslevel=3
        ) as archive,
    ):
        work = Path(tmp)
        days, reb = source(work)
        from research_openrouter import _wire

        def gateway(req):
            p = json.loads(req.content)
            assert p["model"] == spec["slug"] and p["tools"] == days._TOOLS
            prices = spec["rates_usd_per_million"]
            p.update(
                seed=seed,
                provider={
                    "only": [spec["provider_tag"]],
                    "allow_fallbacks": False,
                    "require_parameters": True,
                    "max_price": {"prompt": prices[0], "completion": prices[1], "request": 0},
                },
            )
            wire = _wire(p)
            arm, day, batch = tags.value
            scope = "|".join((model, stage, str(seed), arm, day, batch))
            digest = hashlib.sha256(scope.encode() + b"\0" + wire).hexdigest()
            original = by_digest.get(digest)
            if original is None:
                raise NoRecordedAnswer
            assert all((arm, day, batch) == row[3:] for row in original)
            with lock:
                if digest not in saved:
                    obj = dict(
                        scoped_sha256=digest,
                        wire_sha256=hashlib.sha256(wire).hexdigest(),
                        model=model,
                        stage=stage,
                        seed=seed,
                        arm=arm,
                        date=day,
                        user_batch=batch,
                        attempts=[v[0] for v in original],
                        request_utf8=wire.decode("utf8"),
                    )
                    archive.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")
                    saved.add(digest)
            replies = [v[2] for v in original if v[2] is not None]
            if not replies:
                raise NoRecordedAnswer
            assert len(replies) == 1
            return httpx.Response(
                200,
                request=req,
                content=replies[0].encode(),
                headers={"content-type": "application/json"},
            )

        client = OpenAI(
            api_key="offline-only",
            base_url="https://offline.invalid/v1",
            max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(gateway)),
        )
        reb.OpenAI = lambda **_unused: client
        reb.load_dotenv = lambda *_args, **_kwargs: False
        days.MODEL = reb.MODEL = spec["slug"]
        original_ask = reb._ask_model

        def ask(client, session, index_stats, rows, users, universe, memory_notes, **kw):
            arm = "B" if kw["range_signal"] else "A"
            tags.value = (arm, str(session), ",".join(str(u["user"]) for u in users))
            orders, trace = original_ask(
                client, session, index_stats, rows, users, universe, memory_notes, **kw
            )
            data = json.loads(
                json.dumps(
                    dict(trace, raw_orders=orders),
                    default=lambda o: sorted(o) if isinstance(o, set) else str(o),
                )
            )
            old = traces.get(tags.value)
            if old is not None:
                assert all(data[k] == v for k, v in old.items()), "Original batch trace differs"
            with lock:
                replayed[tags.value] = data
            return orders, trace

        reb._ask_model = ask
        dates = DESIGN["dates"]
        if stage == "smoke":
            full_grid = days.user_grid()
            reb.user_grid = lambda: [u for u in full_grid if u["user"] in DESIGN["smoke_users"]]
            dates = dates[:2]
            original_execute = reb.execute_open
            original_score = reb.score_alternatives
            captured = {}

            def capture(*args, **kwargs):
                state, weights, record = original_execute(*args, **kwargs)
                captured[id(record)] = dict(weights)
                return state, weights, record

            def capture_result(plans, before, record, *args, **kwargs):
                arm = "B" if record["strategy"] == "llm_with_range" else "A"
                fills.append(
                    dict(
                        date=record["session"],
                        user=record["user"],
                        arm=arm,
                        weights=captured.pop(id(record)),
                        nav=record["closing_nav"],
                        start_nav=record["starting_nav"],
                    )
                )
                return original_score(plans, before, record, *args, **kwargs)

            reb.execute_open = capture
            reb.score_alternatives = capture_result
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
            str(work / "replay.json"),
            "--workers",
            "10",
        ]
        try:
            reb.main()
        except NoRecordedAnswer:
            if complete:
                raise AssertionError("A complete native case is missing an exact request") from None
        finally:
            client.close()
    missing = set(by_digest) - saved
    if missing:
        raise AssertionError(
            f"{len(missing)} ledger requests could not be regenerated: {sorted(missing)[:3]}"
        )
    pending = target.with_suffix(".pending")
    # Independently read back the written text and match each request to its original scoped digest.
    linked = set()
    with gzip.open(pending, "rt", encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            wire = row["request_utf8"].encode()
            keys = (
                row["model"],
                row["stage"],
                str(row["seed"]),
                row["arm"],
                row["date"],
                row["user_batch"],
            )
            assert hashlib.sha256(wire).hexdigest() == row["wire_sha256"]
            assert (
                hashlib.sha256("|".join(keys).encode() + b"\0" + wire).hexdigest()
                == row["scoped_sha256"]
            )
            linked.update(row["attempts"])
    assert linked == {r[0] for r in records}
    assert set(traces) <= replayed.keys()
    with gzip.open(batches.with_suffix(".pending"), "wt", encoding="utf8", compresslevel=3) as dst:
        for (arm, day, batch), result in sorted(replayed.items()):
            record = dict(
                model=model,
                stage=stage,
                seed=seed,
                arm=arm,
                date=day,
                user_batch=batch,
                verified_original=(arm, day, batch) in traces,
                native_result=result,
            )
            dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    batches.with_suffix(".pending").replace(batches)
    if stage == "smoke":
        if complete:
            native = json.loads((LOCAL / stage / model / str(seed) / "native.json").read_bytes())
            scores = {
                (r["strategy"], r["session"], r["user"]): r for r in native["strategy_account_days"]
            }
            assert len(fills) == len(scores) == 40
            for r in fills:
                score = scores[
                    "llm_with_range" if r["arm"] == "B" else "llm_history_only",
                    r["date"],
                    r["user"],
                ]
                assert abs(score["cash_weight"] + sum(r["weights"].values()) - 1) < 2e-12
                assert abs(score["portfolio_return"] - (r["nav"] / r["start_nav"] - 1)) < 2e-12
        with gzip.open(smoke_fills.with_suffix(".pending"), "wt", encoding="utf8") as dst:
            for fill in fills:
                dst.write(json.dumps(fill, separators=(",", ":")) + "\n")
        smoke_fills.with_suffix(".pending").replace(smoke_fills)
    pending.replace(target)
    audit = dict(
        stage=stage,
        model=model,
        seed=seed,
        native_complete=complete,
        attempts=len(records),
        requests=len(saved),
        raw_responses=sum(r[2] is not None for r in records),
        status=dict(Counter(r[1] for r in records)),
        file_sha256=sha(target),
        batches_sha256=sha(batches),
        replayed_native_batches=len(replayed),
        verified_original_native_batches=len(traces),
        fills_sha256=sha(smoke_fills) if stage == "smoke" else None,
    )
    meta.write_text(json.dumps(audit, indent=2), encoding="utf8")


def export(cases, workers):
    def run_one(which):
        stage, model, seed = which
        folder = OUT / stage / model
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / f"{seed}.replay.log").open("a", encoding="utf8") as log:
            print("Offline verification using the original local receipts", file=log, flush=True)
            args = [
                sys.executable,
                "-X",
                "utf8",
                "-B",
                str(Path(__file__).resolve()),
                "--case",
                stage,
                model,
                str(seed),
            ]
            env = dict(
                os.environ, OPENBLAS_NUM_THREADS="1", POLARS_MAX_THREADS="2", OMP_NUM_THREADS="1"
            )
            done = subprocess.run(args, env=env, stdout=log, stderr=subprocess.STDOUT)
        print(stage, model, seed, done.returncode, flush=True)
        return done.returncode

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        if any(list(pool.map(run_one, cases))):
            raise SystemExit(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", nargs=3, metavar=("STAGE", "MODEL", "SEED"))
    parser.add_argument("--skip-qwen32-full", action="store_true")
    parser.add_argument("--refresh-existing", action="store_true")
    parser.add_argument("--stage", choices=("full", "smoke"))
    parser.add_argument("--workers", default=3, type=int, choices=range(1, 7))
    args = parser.parse_args()
    if args.case:
        st, m, s = args.case
        case(st, m, int(s))
    else:
        with connect() as conn:
            cases = conn.execute(
                "SELECT DISTINCT stage,slot,seed FROM detail ORDER BY stage DESC,slot,seed"
            ).fetchall()
        if args.skip_qwen32_full:
            cases = [c for c in cases if c[:2] != ("full", "qwen32")]
        if args.stage:
            cases = [c for c in cases if c[0] == args.stage]
        if args.refresh_existing:
            cases = [c for c in cases if (OUT / c[0] / c[1] / f"{c[2]}.json").is_file()]
        export(cases, args.workers)
