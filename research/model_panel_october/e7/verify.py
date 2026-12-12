"""Check archived input parity, stock-day pairing, and distinct supporting receipts offline."""

import hashlib
import json
import sqlite3
from collections import Counter
from math import fsum, isclose

import polars as pl
import yaml
from runner import ARCH, CALENDAR, HERE, LEDGER, LOCAL, MODEL, REFERENCE, write


def read(path):
    return json.loads(path.read_bytes())


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def ignore_fields(data, fields):
    if isinstance(data, dict):
        return {k: ignore_fields(v, fields) for k, v in data.items() if k not in fields}
    if isinstance(data, list):
        return [ignore_fields(v, fields) for v in data]
    return data


def questions(directory):
    rows = records(directory / "research_questions.jsonl")
    # The graph records prospective candidates again when it schedules later batches.
    return {
        json.dumps(ignore_fields(row["question"], {"reserved_cost_usd"}), sort_keys=True)
        for row in rows
    }


def assignments(directory):
    return {(r["question_id"], r["text"]) for r in records(directory / "research_results.jsonl")}


def inputs(reference, alternative):
    byte_files = [
        "earnings_adjustments.json",
        "baseline_values.json",
        "screening.json",
        "research_screening.json",
        "model_context.json",
        "private_mapping.json",
        "memory_initial.json",
    ]
    for name in byte_files:
        assert (reference / name).read_bytes() == (alternative / name).read_bytes(), name
    for name, ignored in (
        ("task.json", {"task_id"}),
        ("range_features.json", {"snapshot_id", "feature_id"}),
    ):
        assert ignore_fields(read(reference / name), ignored) == ignore_fields(
            read(alternative / name), ignored
        ), name
    config_a = yaml.safe_load((reference / "config.yaml").read_bytes())
    config_b = yaml.safe_load((alternative / "config.yaml").read_bytes())
    alt_price = config_b["adaptive"]["prices"].pop(MODEL)
    assert alt_price["input_per_million"] == 0.15 and alt_price["output_per_million"] == 0.60
    for config, model in ((config_a, REFERENCE), (config_b, MODEL)):
        assert config["agents"].pop("model") == model
        config["agents"].pop("cache_path")
        config["agents"].pop("recordings_path")
        config["output"].pop("runs_path")
    assert config_a == config_b
    qa = questions(reference)
    assert qa == questions(alternative)
    assigned = assignments(reference)
    assert len(assigned) == 100 and assigned == assignments(alternative)
    return hashlib.sha256("\n".join(sorted(qa)).encode()).hexdigest()


def supporting_cost(dbfile, key_col, ids):
    assert key_col in {"digest", "generation_id"}
    with sqlite3.connect(dbfile.resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute(
            f"SELECT {key_col},status,charged_nanos,reserved_nanos FROM attempts"
        ).fetchall()
    backing = [r for r in rows if r[0] in ids]
    assert len(backing) == len(ids) == len({r[0] for r in backing})
    return {
        "unique_supporting_requests": len(backing),
        "statuses": dict(Counter(r[1] for r in backing)),
        "confirmed_usd": sum(r[2] or 0 for r in backing) / 1e9,
        "unconfirmed_reservations_usd": sum(r[3] for r in backing if r[2] is None) / 1e9,
    }


def main():
    score = read(HERE / "audit.json")
    dates = score["verified_alternate_dates"]
    manifest = read(CALENDAR / "rebuilt_forecasts_manifest.json")["dates"]
    keys_ref, keys_alt, input_hashes = set(), set(), {}
    for day in dates:
        ref = ARCH / manifest[day]["native_directory"]
        audit = read(LOCAL / "audits" / (day + ".json"))
        assert audit["clean"] and not audit["blocked"] and not audit["provider_errors"]
        alt = LOCAL / audit.get("native_directory", "native/" + day)
        input_hashes[day] = inputs(ref, alt)
        keys_ref.update(x["key"] for x in records(ref.parent.parent / "audits" / (day + ".jsonl")))
        keys_alt.update(x["id"] for x in read(LOCAL / "wires" / (day + ".json")))
    backing = {
        REFERENCE: supporting_cost(ARCH / "research_runs/api_budget.sqlite3", "digest", keys_ref),
        MODEL: supporting_cost(LEDGER, "generation_id", keys_alt),
    }
    pairs = {}
    for r in pl.read_parquet(HERE / "forecast_rows.parquet").iter_rows(named=True):
        key = (r["date"], r["symbol"], r["model"])
        assert key not in pairs
        pairs[key] = r
    for r in (
        pl.read_csv(HERE / "metrics.csv").filter(pl.col("model") == MODEL).iter_rows(named=True)
    ):
        errors_a, errors_b = [], []
        for (d, sym, model), a in pairs.items():
            if (
                model != MODEL
                or (r["subset"] == "earnings" and not a["earnings"])
                or (r["subset"] == "non_earnings" and a["earnings"])
            ):
                continue
            ref = pairs[(d, sym, REFERENCE)]
            assert all(
                a[k] == ref[k] for k in ("earnings", "realized", "baseline", "original_luna")
            )
            errors_a.append(abs(a["predicted"] - a["realized"]))
            comparison = ref["predicted"] if r["reference"] == "original_luna" else ref["baseline"]
            errors_b.append(abs(comparison - ref["realized"]))
        n = len(errors_a)
        assert n == r["stock_days"]
        assert isclose(fsum(errors_a) / n, r["mae_model"], abs_tol=1e-14)
        assert isclose(fsum(errors_b) / n, r["mae_reference"], abs_tol=1e-14)
        assert isclose((fsum(errors_a) - fsum(errors_b)) / n, r["difference"], abs_tol=1e-14)
        assert sum(b - a > 1e-14 for a, b in zip(errors_a, errors_b, strict=True)) == r["better"]
        assert sum(a - b > 1e-14 for a, b in zip(errors_a, errors_b, strict=True)) == r["worse"]
    report = {
        "matched_dates": len(dates),
        "matched_companies_per_date": 100,
        "paired_input_hashes": input_hashes,
        "input_checks": [
            "Identical price histories after removing generated snapshot and feature IDs",
            "Identical prior-close cutoff, calendar and task after removing generated task ID",
            "Same assignments and eligible questions after removing model-priced reservation",
            "Identical model context, baseline, multipliers, screen, ticker mapping and memory",
            "Identical config apart from model slug, its prices and output locations",
        ],
        "paired_forecast_tests_reproduced": 6,
        "supporting_cost_matched_dates": backing,
    }
    if len(dates) == 16 and not score["unknown_or_pending_usd"]:
        assert backing[MODEL]["unique_supporting_requests"] == score["requests"]
        assert isclose(backing[MODEL]["confirmed_usd"], score["charged_usd"], abs_tol=1e-9)
    write(HERE / "verification.json", report)
    print("Matched inputs and scalar errors on", len(dates), "dates.", backing, flush=True)


if __name__ == "__main__":
    main()
