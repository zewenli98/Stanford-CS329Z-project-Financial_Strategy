"""Export priced request and reliability statistics without message text or credentials."""

import csv
import json
import sqlite3
import sys
from collections import Counter, defaultdict

import numpy as np
from design import HERE, ROOT

sys.path.insert(0, str(ROOT / "src"))
from financial_strategy.portfolio.procedure import score_allocation_process


def write(name, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (HERE / name).open("w", encoding="utf8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    db = sqlite3.connect(HERE / "local/meter.sqlite")
    db.row_factory = sqlite3.Row
    sql = """SELECT a.model,a.status,a.reserved_nanos,a.charged_nanos,a.usage,a.generation_id,
                  d.slot,d.stage,d.seed,d.arm,d.elapsed,d.provider,d.response_model
           FROM attempts a LEFT JOIN detail d USING(digest)"""
    approvals = {}
    aggregate = defaultdict(Counter)
    latencies = defaultdict(list)
    statuses = defaultdict(Counter)
    for r in db.execute(sql):
        key = tuple(r[k] for k in ("slot", "stage", "seed", "arm"))
        c = aggregate[key]
        c["requests"] += 1
        c["ok"] += r["status"] == "ok"
        c["receipts"] += r["generation_id"] is not None
        if r["charged_nanos"] is None:
            c["unconfirmed_nanos"] += r["reserved_nanos"]
        else:
            c["confirmed_nanos"] += r["charged_nanos"]
        u = json.loads(r["usage"] or "{}")
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            c[k] += u.get(k, 0)
        c["reasoning_tokens"] += (u.get("completion_tokens_details") or {}).get(
            "reasoning_tokens", 0
        )
        c["cached_tokens"] += (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        if r["elapsed"] is not None:
            latencies[key].append(r["elapsed"])
        statuses[r["status"]]["calls"] += 1
        statuses[r["status"]]["confirmed_usd"] += (r["charged_nanos"] or 0) / 1e9
        statuses[r["status"]]["unresolved_usd"] += (
            r["reserved_nanos"] if r["charged_nanos"] is None else 0
        ) / 1e9
        if r["status"] == "ok":
            approvals[str(r["slot"])] = (r["provider"], r["response_model"])
    out = []
    for k, c in sorted(aggregate.items(), key=lambda t: str(t[0])):
        durations = latencies[k]
        out.append(
            dict(
                model=k[0],
                stage=k[1],
                replicate_id=k[2],
                arm=k[3],
                **dict(c),
                confirmed_usd=c["confirmed_nanos"] / 1e9,
                unresolved_usd=c["unconfirmed_nanos"] / 1e9,
                sum_request_seconds=sum(durations),
                p50_seconds=np.median(durations) if durations else None,
                p95_seconds=np.quantile(durations, 0.95) if durations else None,
            )
        )
    trigger_limits = [
        (r[0], int(r[0].removeprefix("stage_ceiling_")) / 1e9)
        for r in db.execute("SELECT name FROM sqlite_master WHERE type='trigger'")
        if r[0].startswith("stage_ceiling_") and r[0].removeprefix("stage_ceiling_").isdigit()
    ]
    registered_cap = json.loads((HERE / "design.json").read_bytes())[
        "hard_budget_including_pending_usd"
    ]
    ledger = dict(
        initial_hard_cap_usd=registered_cap,
        hard_cap_usd=min([registered_cap] + [v for _, v in trigger_limits]),
        guard_triggers=[k for k, _ in trigger_limits],
        confirmed_usd=sum(c["confirmed_usd"] for c in statuses.values()),
        unresolved_or_pending_usd=sum(c["unresolved_usd"] for c in statuses.values()),
        statuses=dict(statuses),
        verified_routes=approvals,
    )
    used = ledger["confirmed_usd"] + ledger["unresolved_or_pending_usd"]
    assert used <= ledger["hard_cap_usd"] + 1e-7
    (HERE / "billing.json").write_text(json.dumps(ledger, indent=2), encoding="utf8")
    write("usage.csv", out)
    observed = defaultdict(Counter)
    groups = defaultdict(list)
    for r in db.execute("SELECT slot,seed,arm,batch,trace FROM traces WHERE stage='full'"):
        tag = (r["slot"], r["seed"], r["arm"])
        x = json.loads(r["trace"])
        x["assigned_users"] = [int(v) for v in r["batch"].split(",")]
        groups[tag].append(x)
    for r in db.execute("""SELECT d.slot,d.seed,d.arm,res.data FROM responses res JOIN detail d
                            USING(digest) WHERE d.stage='full'"""):
        c = observed[r["slot"], r["seed"], r["arm"]]
        msg = json.loads(r["data"])["choices"][0]["message"]
        for call in msg.get("tool_calls") or []:
            c["tool_calls"] += 1
            fun = call.get("function") or {}
            name = fun.get("name", "")
            try:
                args = json.loads(fun.get("arguments", ""))
            except (TypeError, ValueError):
                c["unparseable_tool_arguments"] += 1
                args = None
            if name != "submit_portfolios":
                continue
            c["submit_tool_calls"] += 1
            if not isinstance(args, dict) or not isinstance(args.get("portfolios"), list):
                continue
            for p in args["portfolios"]:
                if not isinstance(p, dict):
                    continue
                hs = p.get("holdings")
                if not isinstance(hs, list):
                    continue
                c["raw_portfolios"] += 1
                c["raw_more_than_5_names"] += len(hs) > 5
                raw = [v.get("weight") for v in hs if isinstance(v, dict)]
                valid = [float(w) for w in raw if isinstance(w, (int, float)) and np.isfinite(w)]
                c["raw_above_40pct"] += max(valid, default=0) > 0.400000001
                c["raw_name_weight_sum_above_1"] += sum(valid) > 1.000000001
    reliability = []
    procedure = []
    for k, gs in sorted(groups.items()):
        common = dict(model=k[0], replicate_id=k[1], arm=k[2])
        c = observed[k]
        calls = [v for e in gs for v in e["calls"]]
        assert c["tool_calls"] >= len(calls) or len(calls) == 0
        c["completed_batches"] = len(gs)
        c["native_tool_events"] = len(calls)
        c["native_invalid_tool_events"] = sum(not v["correct"] for v in calls)
        c["batches_without_accepted_submit"] = sum(not e["submitted"] for e in gs)
        reliability.append(dict(**common, **c))
        for v in score_allocation_process(gs)["benchmarks"]:
            if v["name"] in ("memory_adherence", "retrieval_precision"):
                continue
            procedure.append(dict(**common, **v))
    write("reliability.csv", reliability)
    write("procedure.csv", procedure)


if __name__ == "__main__":
    main()
