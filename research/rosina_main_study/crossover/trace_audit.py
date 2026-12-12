"""Replay cached conversations offline to identify when the two signal arms saw different data."""

import argparse
import json
import sqlite3
from unittest.mock import patch

import httpx
import run
from openai import OpenAI


class ReceiptTransport(run.PortfolioTransport):
    """Only completed, previously recorded requests can be read by this transport."""

    def __init__(self, connection):
        super().__init__(None, seed=329)
        self.db = connection

    def _reserve(self, digest, reserved):
        for base in (digest, digest + ":verified-route"):
            for suffix in ("", ":retry1", ":retry2"):
                key = base + suffix
                found = self.db.execute(
                    "SELECT data FROM responses WHERE digest=?", (key,)
                ).fetchone()
                if found:
                    return key, {"data": json.loads(found[0])}
        raise ValueError("Cached response missing; offline replay stopped.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", action="store_true")
    full = p.parse_args().full
    out = run.OUT / "full" if full else run.OUT
    batches = json.loads((out / "design.json").read_bytes()).get("batches", [None])
    output = []
    for i, ids in enumerate(batches):
        by_date, _, aliases, _ = run.inputs(ids)
        folder = run.FOLDER / (f"orders_{i}" if i else "orders")
        saved = {
            (d, a): json.loads((folder / f"{d}_{a}.json").read_bytes())
            for d in by_date
            for a in ("B", "B0")
        }
        output.extend(replay_batch(i, by_date, aliases, saved))
    run.write_json(out / "tool_exposure.json", output)
    for arm in ("B0", "B"):
        cases = [r for r in output if r["arm"] == arm]
        print(
            arm,
            len(cases),
            {
                k: sum(any(x[k] for x in r["tool_queries"]) for r in cases)
                for k in (
                    "different_response_to_same_query",
                    "different_values",
                    "different_ranks",
                    "different_name_order",
                )
            },
        )


def replay_batch(batch, by_date, aliases, saved):
    original = run.days._tool_result
    output = []
    uri = (run.FOLDER / "meter.sqlite3").resolve().as_uri() + "?mode=ro"
    with (
        sqlite3.connect(uri, uri=True) as db,
        httpx.Client(transport=httpx.MockTransport(ReceiptTransport(db).request)) as channel,
    ):
        client = OpenAI(
            api_key="offline",
            base_url=run.ENDPOINT.removesuffix("/chat/completions"),
            max_retries=0,
            http_client=channel,
        )
        for tag, d in by_date.items():
            for arm, other in [("B", "B0"), ("B0", "B")]:
                rows = d["pools"][arm]
                alternate = d["pools"][other]
                target_rows = {r["symbol"]: r for r in alternate}
                calls = []

                def observe(
                    name,
                    args,
                    ok,
                    reason,
                    rows,
                    idx,
                    alternate=alternate,
                    calls=calls,
                    target_rows=target_rows,
                ):
                    body = original(name, args, ok, reason, rows, idx)
                    if name in ("get_symbols", "screen") and ok:
                        compare = original(name, args, ok, reason, alternate, idx)
                        shown = body["rows"]
                        calls.append(
                            {
                                "name": name,
                                "arguments": args,
                                "different_response_to_same_query": body != compare,
                                "different_name_order": [r["symbol"] for r in shown]
                                != [r["symbol"] for r in compare["rows"]],
                                "different_values": sum(
                                    r["predicted_range"]
                                    != target_rows[r["symbol"]]["predicted_range"]
                                    for r in shown
                                ),
                                "different_ranks": sum(
                                    r["range_rank"] != target_rows[r["symbol"]]["range_rank"]
                                    for r in shown
                                ),
                            }
                        )
                    return body

                universe = set(target_rows)
                with patch.object(run.days, "_tool_result", observe):
                    orders, trace = run.days._ask_model(
                        client,
                        d["session"],
                        d["index_stats"],
                        rows,
                        d["profiles"],
                        universe,
                        {u["user"]: u["history"] + "\n" + run.CASH_RULE for u in d["profiles"]},
                        range_signal=True,
                    )
                rec = saved[tag, arm]
                assert rec["usage"] == trace["usage"] and rec["submitted"] == trace["submitted"]
                submitted = {int(r["user"]): r for r in orders}
                reverse = {v: k for k, v in aliases.items()}
                for uid, slot in rec["orders"].items():
                    if slot["valid"]:
                        weights = run.days._accepted_weights(submitted[int(uid)], universe)
                        assert {
                            reverse[s]: v * 0.8 / sum(weights.values()) for s, v in weights.items()
                        } == slot["weights"]
                output.append({"date": tag, "batch": batch, "arm": arm, "tool_queries": calls})
    return output


if __name__ == "__main__":
    main()
