"""Verify published tables against independent groupings and the frozen public filing documents."""

import csv
import gzip
import hashlib
import json
import re
import sqlite3
import zlib
from contextlib import closing
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def verify():
    outputs = {}
    accounts = pl.read_parquet(HERE / "e1/account_days.parquet")
    assert (
        file_hash(HERE / "e1/account_days.parquet")
        == read_json(HERE / "e1/audit.json")["account_days_sha256"]
    )
    contrasts = pl.read_csv(HERE / "e1/contrasts.csv")
    for row in contrasts.filter(
        (pl.col("group") == "all") & (pl.col("metric") == "joint")
    ).to_dicts():
        m = accounts.filter(pl.col("model") == row["model"])
        assert m.height == 22 * 50 * 3 * 2
        a, b = (m.filter(pl.col("arm") == s)["joint"].mean() for s in ("A", "B"))
        np.testing.assert_allclose(100 * (b - a), row["delta_pp"], atol=1e-10)
    outputs["e1_verified_month_seeds"] = accounts.select("model", "replicate_id").n_unique()
    e2 = pl.read_parquet(HERE / "e2/account_days.parquet")
    assert e2.height == e2.select("method", "signal", "protocol", "date", "user").n_unique()
    assert (e2["risk"] & e2["return_hit"]).equals(e2["joint"])
    e3 = pl.read_parquet(HERE / "e3/account_days.parquet")
    assert set(e3.group_by("arm", "seed").len()["len"]) == {31 * 50}
    counts = pl.read_csv(HERE / "e3/contrasts.csv")
    for r in counts.to_dicts():
        np.testing.assert_allclose(
            100 * (r["gains"] - r["losses"]) / r["paired_accounts"], r["delta_pp"], atol=1e-10
        )
    outputs["e2_account_days"] = e2.height
    outputs["e3_account_days"] = e3.height
    e5 = read_json(HERE / "e5/audit.json")
    archived = (
        pl.scan_parquet(HERE / "e5/archived_accounts.parquet").select(pl.len()).collect().item()
    )
    assert e5["rows"] == archived + e2.height + accounts.height
    outputs["e5_account_days"] = e5["rows"]
    e6 = read_json(HERE / "e6/audit.json")
    assert e6["observed_responses"] == 1400 and e6["expected_responses"] == 1400
    outputs["e6_primary_responses"] = e6["observed_responses"]
    e7 = read_json(HERE / "e7/verification.json")
    assert e7["matched_dates"] == 16 and e7["matched_companies_per_date"] == 100
    assert e7["paired_forecast_tests_reproduced"] == 6
    outputs["e7_paired_research_dates"] = e7["matched_dates"]
    request_folder = HERE / "e7/local/request_bodies"
    counts = {}
    for date in request_folder.iterdir():
        day = read_json(date / "coverage.json")
        payloads = list(date.glob("*.json.gz"))
        assert day["expected"] == day["matched"] == len(payloads)
        for path in payloads:
            raw = gzip.decompress(path.read_bytes())
            assert (
                hashlib.sha256(b"native-sdk-wire-v1\0" + raw).hexdigest()
                == path.name.split(".")[0]
            )
        counts[date.name] = len(payloads)
    assert len(counts) == 16 and sum(counts.values()) == 5815
    outputs["e7_verified_wire_bodies"] = sum(counts.values())
    arch_trace = HERE / "e89/local/request_bodies.sqlite"
    if arch_trace.exists():
        with closing(sqlite3.connect(arch_trace.as_uri() + "?mode=ro", uri=True)) as db:
            for key, wire in db.execute("SELECT digest,compressed_wire FROM requests"):
                assert hashlib.sha256(zlib.decompress(wire)).hexdigest() == key
            outputs["e89_unique_verified_wire_bodies"] = db.execute(
                "SELECT count(*) FROM requests"
            ).fetchone()[0]
    arch_audit = read_json(HERE / "e89/trace_audit.json")
    assert outputs["e89_unique_verified_wire_bodies"] == arch_audit["actual_responses"]
    architecture = pl.read_parquet(HERE / "e89/account_days.parquet")
    assert (
        architecture.select("variant", "replicate", "arm", "date", "user").n_unique()
        == architecture.height
    )
    assert set(architecture.group_by("variant", "replicate", "arm").len()["len"]) == {1100}
    assert (architecture["risk"] & architecture["return_hit"]).equals(architecture["joint"])
    outputs["e89_complete_account_arm_days_including_native_reference"] = architecture.height
    days = pl.read_csv(HERE / "serial_sensitivity.csv")
    for r in contrasts.filter(pl.col("group") == "all").to_dicts():
        if r["metric"] not in {"risk", "joint", "hit"}:
            continue
        block = days.filter(
            (pl.col("model") == r["model"])
            & (pl.col("metric") == r["metric"])
            & (pl.col("block_sessions") == 5)
        ).row(0, named=True)
        np.testing.assert_allclose(
            [r["delta_pp"], r["block5_lo_pp"], r["block5_hi_pp"]],
            [block["delta_pp"], block["low_pp"], block["high_pp"]],
            atol=1e-8,
        )
    freeze = read_json(HERE / "e10/index_audit.json")
    assert freeze["issuers"] == 100 and freeze["matched_rows"] == freeze["index_rows"]
    assert not (freeze["missing_in_index"] or freeze["missing_in_history"])
    with (HERE / "e10/document_manifest.csv").open(encoding="utf-8") as file:
        docs = list(csv.DictReader(file))
    for r in docs:
        assert r["status"] == "verified"
        blob = gzip.decompress((HERE / "e10" / r["file"]).read_bytes())
        assert hashlib.sha256(blob).hexdigest() == r["sha256"]
        if r["kind"] == "primary":
            assert re.search(r"Item\s*2\.02", blob.decode("utf-8"), re.I)
    outputs["e10_verified_source_files"] = len(docs)
    extension = HERE / "e10/native/profile_pairs.parquet"
    if extension.exists():
        nov = pl.read_parquet(extension)
        assert nov.height == nov.select("date", "user").n_unique() == 1000
        assert nov["date"].n_unique() == 20
        assert set(nov["protocol"]) == {"native_free_cash_0bp"}
        for tag in ("b", "two"):
            assert (
                nov[tag + "_risk"].cast(pl.Boolean) & nov[tag + "_return"].cast(pl.Boolean)
            ).equals(nov[tag + "_joint"].cast(pl.Boolean))
        combined = pl.read_csv(HERE / "native_pooled.csv").filter(
            pl.col("sample") == "seven_native"
        )
        assert combined.height == 3 and set(combined["paired_accounts"]) == {7450}
        outputs["e10_native_manager_rule_pairs"] = nov.height
        history = pl.read_parquet(HERE / "e10/native/history/profile_pairs.parquet")
        assert history.select("date", "user").n_unique() == history.height == 1000
        for arm in ("a", "b", "two"):
            np.testing.assert_array_equal(
                history[arm + "_joint"],
                history[arm + "_risk"].cast(pl.Boolean) & history[arm + "_return"].cast(pl.Boolean),
            )
        outputs["e10_history_forecast_rule_triples"] = history.height
        comparison = pl.read_csv(HERE / "e10/native/history/comparisons.csv")
        for row in comparison.to_dicts():
            metric = row["metric"]
            first = history[row["first"] + "_" + metric].mean()
            second = history[row["second"] + "_" + metric].mean()
            np.testing.assert_allclose(row["difference"], first - second, atol=1e-12)
        allocators = read_json(HERE / "e10/extended_allocators/verification.json")
        assert allocators["manager_pairs_sha256"] == file_hash(extension)
        assert allocators["independently_replayed_allocator_decisions"] == 2000
        assert allocators["seven_unique_account_days"] == 7450
        outputs["seven_native_market_days"] = 149
    for doc in HERE.rglob("README.md"):
        if "local" in doc.relative_to(HERE).parts:
            continue
        for target in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
            if target.startswith(("https:", "http:", "#")):
                continue
            assert (doc.parent / target.split("#")[0]).exists(), (doc, target)
    return outputs


if __name__ == "__main__":
    results = verify()
    (HERE / "verification.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results)
