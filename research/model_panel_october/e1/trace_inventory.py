"""Index audited request bodies, original model replies, tool calls, batches and filled orders."""

import argparse
import csv
import gzip
import hashlib
import json
import pickle
import sqlite3
import tempfile
import zlib
from collections import Counter, defaultdict
from pathlib import Path

from export_traces import DB, HERE, LOCAL, OUT, connect, sha

ARMS = {"llm_history_only": "A", "llm_with_range": "B"}
SCHEMA = """
CREATE TABLE wires(scoped_digest TEXT PRIMARY KEY, wire_sha256 TEXT, model TEXT, stage TEXT,
 seed INTEGER, arm TEXT, day TEXT, batch TEXT, wire_zlib BLOB, archive TEXT, jsonl_line INTEGER);
CREATE INDEX wire_scope ON wires(model,stage,seed,arm,day,batch);
CREATE TABLE wire_attempts(digest TEXT PRIMARY KEY, scoped_digest TEXT REFERENCES wires);
CREATE TABLE batch_users(model TEXT,stage TEXT,seed INTEGER,arm TEXT,day TEXT,
 batch TEXT,user INTEGER,
 PRIMARY KEY(model,stage,seed,arm,day,batch,user));
CREATE INDEX user_request_lookup ON batch_users(model,stage,seed,arm,day,user);
CREATE TABLE batch_results(model TEXT,stage TEXT,seed INTEGER,arm TEXT,day TEXT,batch TEXT,
 original_trace_verified INTEGER, trace_json TEXT, PRIMARY KEY(model,stage,seed,arm,day,batch));
CREATE TABLE fills(model TEXT,stage TEXT,seed INTEGER,arm TEXT,day TEXT,user INTEGER,
 weights TEXT,fill_json TEXT,score_json TEXT,PRIMARY KEY(model,stage,seed,arm,day,user));
"""


def load_lines(path):
    with gzip.open(path, "rt", encoding="utf8") as src:
        for line in src:
            yield json.loads(line)


def encoded(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def main(verify_available=False):
    with connect() as paid:
        if not verify_available:
            assert (
                paid.execute("SELECT count(*) FROM attempts WHERE status='pending'").fetchone()[0]
                == 0
            )
        cases = paid.execute(
            "SELECT DISTINCT stage,slot,seed FROM detail ORDER BY stage,slot,seed"
        ).fetchall()
        assert len(cases) == 29
        original_attempts = paid.execute("SELECT count(*) FROM attempts").fetchone()[0]
        assert original_attempts == paid.execute("SELECT count(*) FROM detail").fetchone()[0]
        originals = paid.execute("SELECT count(*) FROM traces").fetchone()[0]
        total_responses = paid.execute("SELECT count(*) FROM responses").fetchone()[0]
    if verify_available:
        ready = []
        original_attempts = originals = total_responses = 0
        for c in cases:
            stage, model, seed = c
            meta = OUT / stage / model / f"{seed}.json"
            if not meta.is_file():
                continue
            m = json.loads(meta.read_bytes())
            if "batches_sha256" not in m or (stage == "smoke" and not m.get("fills_sha256")):
                continue
            ready.append(c)
            original_attempts += m["attempts"]
            originals += m["verified_original_native_batches"]
            total_responses += m["raw_responses"]
        cases = ready
    stats = defaultdict(Counter)
    with tempfile.NamedTemporaryFile(
        dir=OUT, prefix=".trace-index-", suffix=".pending", delete=False
    ) as temp:
        pending = Path(temp.name)
    with sqlite3.connect(pending) as index, connect() as paid:
        index.execute("PRAGMA foreign_keys=ON")
        index.executescript(SCHEMA)
        for stage, model, seed in cases:
            tag = (model, stage, seed)
            folder = OUT / stage / model
            manifest = json.loads((folder / f"{seed}.json").read_bytes())
            wires, bat = folder / f"{seed}.jsonl.gz", folder / f"{seed}.batches.jsonl.gz"
            assert sha(wires) == manifest["file_sha256"] and sha(bat) == manifest["batches_sha256"]
            ledger = {
                d: (s, a, day, batch)
                for d, s, a, day, batch in paid.execute(
                    "SELECT digest,status,arm,day,batch FROM attempts JOIN detail USING(digest) "
                    "WHERE slot=? AND stage=? AND seed=?",
                    tag,
                )
            }
            linked = set()
            for line, row in enumerate(load_lines(wires), 1):
                arm, day, batch = row["arm"], row["date"], row["user_batch"]
                assert (row["model"], row["stage"], row["seed"]) == tag
                key = (*tag, arm, day, batch)
                body = row["request_utf8"].encode()
                digest = hashlib.sha256("|".join(map(str, key)).encode() + b"\0" + body).hexdigest()
                assert (
                    row["scoped_sha256"] == digest
                    and row["wire_sha256"] == hashlib.sha256(body).hexdigest()
                )
                index.execute(
                    "INSERT INTO wires VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        digest,
                        row["wire_sha256"],
                        *key,
                        zlib.compress(body, 3),
                        str(wires.relative_to(LOCAL).as_posix()),
                        line,
                    ),
                )
                s = stats[model, stage, seed, arm]
                s["unique_request_bodies"] += 1
                for d in row["attempts"]:
                    assert d.split(":", 1)[0] == digest and ledger[d][1:] == (arm, day, batch)
                    assert d not in linked
                    linked.add(d)
                    s["attempts"] += 1
                    index.execute("INSERT INTO wire_attempts VALUES(?,?)", (d, digest))
                index.executemany(
                    "INSERT OR IGNORE INTO batch_users VALUES(?,?,?,?,?,?,?)",
                    [(*key, int(u)) for u in batch.split(",")],
                )
            assert linked == set(ledger)
            for row in load_lines(bat):
                arm = row["arm"]
                result = row["native_result"]
                k = (*tag, arm, row["date"], row["user_batch"])
                index.execute(
                    "INSERT INTO batch_results VALUES(?,?,?,?,?,?,?,?)",
                    (*k, int(row["verified_original"]), encoded(result)),
                )
                s = stats[*tag, arm]
                s["replayed_batch_results"] += 1
                s["verified_original_batch_traces"] += int(row["verified_original"])
                s["native_tool_events"] += len(result["calls"])
                s["resolved_proposed_account_orders"] += len(result["raw_orders"])
            for arm, gen_id, txt in paid.execute(
                "SELECT arm,generation_id,data FROM responses JOIN attempts USING(digest) "
                "JOIN detail USING(digest) WHERE slot=? AND stage=? AND seed=?",
                tag,
            ):
                response = json.loads(txt)
                assert response["id"] == gen_id
                s = stats[*tag, arm]
                s["original_provider_responses"] += 1
                s["raw_tool_calls"] += sum(
                    len(c["message"].get("tool_calls") or []) for c in response["choices"]
                )
            casepath = LOCAL / stage / model / str(seed)
            if (casepath / "native.json").is_file():
                score_rows = json.loads((casepath / "native.json").read_bytes())[
                    "strategy_account_days"
                ]
            elif (casepath / "native.checkpoint.pkl").is_file():
                score_rows = pickle.loads((casepath / "native.checkpoint.pkl").read_bytes())[
                    "comparison_rows"
                ]
            else:
                score_rows = []
            scores = {(ARMS[r["strategy"]], r["session"], r["user"]): r for r in score_rows}
            if stage == "smoke":
                smoke = folder / f"{seed}.fills.jsonl.gz"
                assert sha(smoke) == manifest["fills_sha256"]
                fill_rows = list(load_lines(smoke))
            else:
                fill_rows = [
                    r
                    for f in sorted(casepath.glob("2026*.json"))
                    for r in json.loads(f.read_bytes())
                ]
            assert len(scores) == len(fill_rows)
            for r in fill_rows:
                arm, day, uid = r["arm"], r["date"], r["user"]
                score = scores[arm, day, uid]
                assert abs(1 - sum(r["weights"].values()) - score["cash_weight"]) < 2e-12
                index.execute(
                    "INSERT INTO fills VALUES(?,?,?,?,?,?,?,?,?)",
                    (*tag, arm, day, uid, encoded(r["weights"]), encoded(r), encoded(score)),
                )
                stats[*tag, arm]["scored_account_fills"] += 1
            index.commit()
        assert (
            index.execute("SELECT count(*) FROM wire_attempts").fetchone()[0] == original_attempts
        )
        assert (
            index.execute("SELECT sum(original_trace_verified) FROM batch_results").fetchone()[0]
            == originals
        )
        assert sum(r["original_provider_responses"] for r in stats.values()) == total_responses
        assert index.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert not index.execute("PRAGMA foreign_key_check").fetchall()
    index.close()
    if verify_available:
        print("Verified cases and attempts", len(cases), original_attempts)
        pending.unlink()
        return
    dest = OUT / "trace_index.sqlite"
    pending.replace(dest)
    archived = [DB]
    for folder in (LOCAL / "full", LOCAL / "smoke", OUT):
        archived.extend(
            p
            for p in folder.rglob("*")
            if p.is_file()
            and p.name not in ("retained_files.json", "stop_recovery")
            and not p.name.endswith(".pending")
        )
    retained = [
        {"path": p.relative_to(HERE).as_posix(), "bytes": p.stat().st_size, "sha256": sha(p)}
        for p in sorted(set(archived))
    ]
    retained_path = OUT / "retained_files.json"
    retained_path.write_text(json.dumps(retained, indent=2), encoding="utf8")
    totals = sum(stats.values(), Counter())
    rows = [
        dict(model=k[0], stage=k[1], seed=k[2], arm=k[3], **{col: v[col] for col in totals})
        for k, v in sorted(stats.items())
    ]
    with (HERE / "trace_coverage.csv").open("w", encoding="utf8", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    snapshot = dict(
        cases=len(cases),
        covered_attempts=original_attempts,
        counts=dict(totals),
        missing_official_responses=original_attempts - total_responses,
        source_meter_path="local/meter.sqlite",
        source_meter_sha256=sha(DB),
        index_path="local/requests/trace_index.sqlite",
        index_sha256=sha(dest),
        retained_file_count=len(retained),
        retained_file_manifest_sha256=sha(retained_path),
        native_results="local/{full,smoke}/{model}/{seed}/",
        gzipped_bodies="local/requests/{stage}/{model}/{seed}.jsonl.gz",
        all_stored_wire_bytes_match_original_scoped_hash=True,
        offline_replay_contacts=0,
    )
    (HERE / "trace_audit.json").write_text(json.dumps(snapshot, indent=2), encoding="utf8")
    print(json.dumps(dict(totals)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-available", action="store_true")
    main(parser.parse_args().verify_available)
