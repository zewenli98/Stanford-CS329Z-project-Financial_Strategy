"""Extend the ten-profile first batch to the complete project grid, using the same $8 ledger."""

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx
import run
from openai import OpenAI

OUT = run.OUT / "full"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--history20", action="store_true", help="Add the plain 20-day signal arm")
    a = parser.parse_args()
    out = OUT / "history20" if a.history20 else OUT
    arms = ("H20",) if a.history20 else run.ARMS
    dates, initial, aliases, hashes = run.inputs()
    users = run.days.user_grid()
    first = [u["user"] for u in initial]
    groups = [first]
    rng = random.Random(329)
    remaining = [
        [u["user"] for u in users if u["user"] not in first and u["group"] == group]
        for group in ("cautious", "aggressive")
    ]
    for pool in remaining:
        rng.shuffle(pool)
    for i in range(4):
        groups.append(sorted(remaining[0][2 * i : 2 * i + 2] + remaining[1][8 * i : 8 * i + 8]))
    assert sorted(uid for group in groups for uid in group) == sorted(u["user"] for u in users)
    manifest = {
        "sessions": list(dates),
        "profiles": users,
        "batches": groups,
        "rule": (
            "First stratified ten retained. Other 40 assigned to four "
            "2-cautious/8-aggressive groups before reviewing outcome rates."
        ),
        "seeds": {"A": 329, "B0": 329, "B": 329, "B0_repeat": 330},
        "frozen_signal_sha256": hashes,
        "cumulative_including_first_batch_usd_cap": 8,
    }
    if a.history20:
        manifest["seeds"] = {"H20": 329}
        manifest["signal"] = (
            "Premarket 20-session mean range; same columns, instructions and seed as B0."
        )
    run.write_json(out / "design.json", manifest)
    if a.live:
        ledger = run.OpenRouterResearch(run.ROOT / ".env", run.FOLDER / "meter.sqlite3", 8)
        clients = {}
        for seed in (329, 330):
            channel = httpx.Client(
                transport=httpx.MockTransport(run.RecoveryTransport(ledger, seed).request)
            )
            clients[seed] = OpenAI(
                api_key="locally-metered",
                base_url=run.ENDPOINT.removesuffix("/chat/completions"),
                max_retries=0,
                http_client=channel,
            )
        work = []
        for i, ids in enumerate(groups):
            if i == 0 and not a.history20:
                continue
            folder = run.FOLDER / (f"orders_{i}" if i else "orders")
            data, _, alias_check, hash_check = run.inputs(ids)
            assert alias_check == aliases and hash_check == hashes
            for tag, d in data.items():
                for arm in arms:
                    if not (folder / f"{tag}_{arm}.json").exists():
                        work.append(((tag, arm, d), folder))
        with ThreadPoolExecutor(max_workers=8 if a.history20 else 15) as pool:
            futures = [pool.submit(run.ask, job, clients, aliases, folder) for job, folder in work]
            for n, f in enumerate(as_completed(futures), 1):
                try:
                    f.result()
                except Exception:
                    for other in futures:
                        other.cancel()
                    raise
                if n % 40 == 0:
                    print(n, "/", len(work), ledger.summary(), flush=True)
        records = []
        for day in dates:
            for arm in arms:
                orders = {}
                for i, ids in enumerate(groups):
                    folder = run.FOLDER / (f"orders_{i}" if i else "orders")
                    rec = json.loads((folder / f"{day}_{arm}.json").read_bytes())
                    assert sorted(map(int, rec["orders"])) == sorted(ids) and rec[
                        "seed_basket"
                    ] == list(dates[day]["seed"])
                    orders.update(rec["orders"])
                records.append(
                    dict(date=day, arm=arm, orders=orders, seed_basket=list(dates[day]["seed"]))
                )
        run.write_json(out / "decisions.json", records)
        run.write_json(out / "cost.json", ledger.summary())
    records = json.loads((out / "decisions.json").read_bytes())
    comparisons = None
    if a.history20:
        comparisons = []
        if (OUT / "decisions.json").is_file():
            records += json.loads((OUT / "decisions.json").read_bytes())
            arms = ("H20", *run.ARMS)
            comparisons = [
                ("H20", "A"),
                ("B0", "H20"),
                ("B", "B0"),
                ("B", "A"),
                ("B0_repeat", "B0"),
            ]
    run.score(records, dates, users, out, arms=arms, comparisons=comparisons)


if __name__ == "__main__":
    main()
