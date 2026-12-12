"""Offline paired forecast and process audit; admit only clean, complete upstream dates."""

import json
import sqlite3
import subprocess
from collections import Counter

import numpy as np
import polars as pl
import yaml
from runner import ARCH, CALENDAR, CAP, HERE, LEDGER, LOCAL, MODEL, REFERENCE, ROOT, sha, write
from scipy.stats import binomtest


def archive_inventory(dates):
    listed = subprocess.run(
        [
            "rg",
            "--files",
            "--hidden",
            "--no-ignore",
            "-g",
            "research_results.jsonl",
            "runs",
            "tmp/rosina-optimization/research_runs",
            "research/rosina_main_study",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    counts = Counter()
    alt = []
    for file in listed.stdout.splitlines():
        folder = (ROOT / file).parent
        if not (folder / "task.json").exists() or not (folder / "config.yaml").exists():
            continue
        date = json.loads((folder / "task.json").read_bytes()).get("target_session")
        if date not in dates:
            continue
        agents = yaml.safe_load((folder / "config.yaml").read_bytes()).get("agents", {})
        model = agents.get("model")
        mode = agents.get("mode")
        counts[str((mode, model))] += 1
        if mode == "live" and model == MODEL:
            alt.append(str(folder.relative_to(ROOT)))
    return dict(matches_by_mode_and_default_model=counts, matched_alternative_directories=alt)


def extract(folder, kind, day, expected, accepted_inputs, rows, quality, codes):
    tasks = [
        json.loads(line) for line in (folder / "research_results.jsonl").read_bytes().splitlines()
    ]
    pred = json.loads((folder / "range_predictions.json").read_bytes())
    ac = json.loads((folder / "research_cards.json").read_bytes())
    rc = json.loads((folder / "rejected_cards.json").read_bytes())
    ids = {v["card_id"] for v in ac}
    assert len(tasks) == len({v["question_id"] for v in tasks}) == len(pred) == 100
    known = {v["symbol"].replace(".", "-"): v for v in accepted_inputs}
    revised = 0
    with_support = 0
    all_support = set()
    for p in pred:
        sym = p["symbol"].replace(".", "-")
        original = expected[day, sym]
        assert np.isclose(p["baseline_range"], original["B0"], atol=1e-12)
        if kind == REFERENCE:
            assert np.isclose(p["predicted_range"], original["B"], atol=1e-12)
        different = p["baseline_range"] != p["predicted_range"]
        support = set(p["supporting_card_ids"])
        assert support <= ids
        revised += different
        with_support += different and bool(support)
        if different:
            all_support.update(support)
        rows.append(
            dict(
                date=day,
                symbol=sym,
                model=kind,
                earnings=sym in known,
                baseline=original["B0"],
                original_luna=original["B"],
                predicted=p["predicted_range"],
                realized=original["label"],
                changed=different,
                supported=bool(support),
            )
        )
    stops = Counter(r["stop_reason"] for r in tasks)
    for label, num in stops.items():
        codes.append(
            dict(date=day, model=kind, stage="question_stop", label=label, occurrences=num)
        )
    issues = Counter(msg.split(":", 1)[0] for card in rc for msg in card["verification_issues"])
    for label, num in issues.items():
        codes.append(
            dict(
                date=day,
                model=kind,
                stage="rejected_submission_issue",
                label=label,
                occurrences=num,
            )
        )
    sentiment = json.loads((folder / "sentiment_assessments.json").read_bytes())
    forecast_issues = json.loads((folder / "forecast_issues.json").read_bytes())
    field_cards = [c["earnings_fields"] for c in ac if c.get("earnings_fields")]
    field_downgrades = Counter(msg.split(":", 1)[0] for f in field_cards for msg in f["downgrades"])
    for label, num in field_downgrades.items():
        codes.append(
            dict(
                date=day,
                model=kind,
                stage="accepted_earnings_field_downgrade",
                label=label,
                occurrences=num,
            )
        )
    for label, num in Counter(item["surprise_evidence"] for item in sentiment).items():
        codes.append(
            dict(
                date=day,
                model=kind,
                stage="sentiment_surprise_evidence",
                label=label,
                occurrences=num,
            )
        )
    audit_source = (
        LOCAL / "audits" / (day + ".json")
        if kind == MODEL
        else folder.parent.parent / "audits" / (day + ".json")
    )
    source_audit = json.loads(audit_source.read_bytes())
    if kind == REFERENCE:
        wire_path = audit_source.with_suffix(".jsonl")
        ids = {json.loads(line)["key"] for line in wire_path.read_bytes().splitlines()}
        db_file = ARCH / "research_runs/api_budget.sqlite3"
        key_col = "digest"
    else:
        wire_path = LOCAL / "wires" / (day + ".json")
        ids = {wire["id"] for wire in json.loads(wire_path.read_bytes()) if wire["id"]}
        db_file = LEDGER
        key_col = "generation_id"
    with sqlite3.connect(db_file.resolve().as_uri() + "?mode=ro", uri=True) as db:
        placeholders = ",".join("?" for _ in ids)
        matched_prices = db.execute(
            f"SELECT charged_nanos,reserved_nanos,status FROM attempts "
            f"WHERE {key_col} IN ({placeholders})", tuple(ids),
        ).fetchall()
    if kind == MODEL:
        assert len(matched_prices) == len(ids)
    quality.append(
        dict(
            date=day,
            model=kind,
            questions=len(tasks),
            accepted_cards=len(ac),
            rejected_submissions=len(rc),
            accepted_cards_with_source_quote=sum(
                any(s.get("quote") for s in c["source_spans"]) for c in ac
            ),
            accepted_cards_with_earnings_fields=len(field_cards),
            earnings_cards_with_quoted_field=sum(
                bool(
                    f.get("guidance_quote")
                    or f.get("expectations_quote")
                    or any(x.get("quote") for x in f["reported_changes"])
                )
                for f in field_cards
            ),
            accepted_cards_with_downgrade=sum(bool(f["downgrades"]) for f in field_cards),
            accepted_earnings_field_downgrade_events=sum(field_downgrades.values()),
            earnings_field_downgrades_on_rejected_submissions=sum(
                len((c.get("earnings_fields") or {}).get("downgrades", [])) for c in rc
            ),
            sentiment_assessments=len(sentiment),
            quote_backed_surprise_assessments=sum(
                item["surprise_evidence"] == "quote_backed" for item in sentiment
            ),
            sentiment_surprise_downgrades=sum(
                item.get("code") == "UNVERIFIED_SURPRISE_DOWNGRADED" for item in forecast_issues
            ),
            charged_or_reserved_on_wire=source_audit.get(
                "day_receipted_or_reserved", source_audit.get("day_charged_or_reserved_usd")
            ),
            fresh_requests_in_original_day_run=source_audit["paid_attempts"],
            supporting_unique_ledger_wires=len(matched_prices),
            supporting_wire_ledger_keys_missing=len(ids) - len(matched_prices),
            supporting_wire_confirmed_usd=sum(p[0] or 0 for p in matched_prices) / 1e9,
            supporting_wire_unconfirmed_usd=sum(p[1] for p in matched_prices if p[0] is None) / 1e9,
            changed=revised,
            changed_with_support=with_support,
            distinct_citations_in_changes=len(all_support),
            stop_input_cap=stops["INPUT_LIMIT_EXCEEDED"],
            stop_worker_calls_cap=stops["WORKER_MODEL_LIMIT"],
            stop_no_evidence=stops["archive_insufficient"],
            stop_accepted=stops["accepted"],
            stop_other=len(tasks)
            - sum(
                stops[k]
                for k in (
                    "INPUT_LIMIT_EXCEEDED",
                    "WORKER_MODEL_LIMIT",
                    "archive_insufficient",
                    "accepted",
                )
            ),
            native_manifest_sha256=sha(folder / "manifest.json"),
        )
    )


def metrics(frame):
    result = []
    for (model,), group in frame.group_by("model"):
        for subset, df in (
            ("earnings", group.filter(pl.col("earnings"))),
            ("all", group),
            ("non_earnings", group.filter(~pl.col("earnings"))),
        ):
            for ref in ["baseline"] if model == REFERENCE else ["baseline", "original_luna"]:
                df = df.with_columns(
                    (
                        (pl.col("predicted") - pl.col("realized")).abs()
                        - (pl.col(ref) - pl.col("realized")).abs()
                    ).alias("delta")
                )
                days = (
                    df.group_by("date").agg(pl.len().alias("n"), pl.col("delta").sum()).sort("date")
                )
                draws = np.random.default_rng(329).integers(days.height, size=(10000, days.height))
                boot = days["delta"].to_numpy()[draws].sum(1) / days["n"].to_numpy()[draws].sum(1)
                wins = int((df["delta"] < -1e-14).sum())
                losses = int((df["delta"] > 1e-14).sum())
                lo, hi = np.quantile(boot, [0.025, 0.975])
                result.append(
                    dict(
                        model=model,
                        subset=subset,
                        reference=ref,
                        dates=days.height,
                        stock_days=df.height,
                        mae_model=(df["predicted"] - df["realized"]).abs().mean(),
                        mae_reference=(df[ref] - df["realized"]).abs().mean(),
                        difference=df["delta"].mean(),
                        lo=lo,
                        hi=hi,
                        better=wins,
                        worse=losses,
                        ties=df.height - wins - losses,
                        sign_p=binomtest(wins, wins + losses).pvalue if wins + losses else None,
                    )
                )
    return pl.from_dicts(result)


def main():
    dates = json.loads((HERE / "design.json").read_bytes())["frozen_trigger_dates"]
    m = json.loads((CALENDAR / "manifest.json").read_bytes())["dates"]
    manifest = json.loads((CALENDAR / "rebuilt_forecasts_manifest.json").read_bytes())["dates"]
    ref_file = ROOT / "research/rosina_main_study/funnel/revised_panel.parquet"
    expected = {
        (r["date"], r["symbol"]): r
        for r in pl.read_parquet(ref_file).filter(pl.col("month") == "2026-10").to_dicts()
    }
    rows, quality, codes = [], [], []
    inventory = archive_inventory(dates)
    for day in dates:
        path = ARCH / manifest[day]["native_directory"]
        assert sha(path / "manifest.json") == manifest[day]["native_manifest_sha256"]
        extract(
            path, REFERENCE, day, expected, m[day]["earnings_adjustments"], rows, quality, codes
        )
        audit = LOCAL / "audits" / (day + ".json")
        if audit.exists() and json.loads(audit.read_bytes())["clean"]:
            path = LOCAL / "native" / day
            assert (
                sha(path / "manifest.json")
                == json.loads(audit.read_bytes())["native_manifest_sha256"]
            )
            extract(
                path, MODEL, day, expected, m[day]["earnings_adjustments"], rows, quality, codes
            )
    frame = pl.from_dicts(rows).sort("model", "date", "symbol")
    frame.write_parquet(HERE / "forecast_rows.parquet", compression="zstd")
    q = pl.from_dicts(quality).sort("model", "date")
    q.write_csv(HERE / "quality.csv")
    pl.from_dicts(codes).sort("date", "model", "stage", "label").write_csv(
        HERE / "rejection_and_stop_codes.csv"
    )
    stat = metrics(frame)
    stat.write_csv(HERE / "metrics.csv")
    charged = unknown = requests = 0
    receipt_routes = []
    if LEDGER.exists():
        with sqlite3.connect(LEDGER.resolve().as_uri() + "?mode=ro", uri=True) as db:
            db.execute("BEGIN")
            requests, charged, unknown = db.execute(
                "SELECT COUNT(*),COALESCE(SUM(charged_nanos),0),"
                "COALESCE(SUM(CASE WHEN charged_nanos IS NULL "
                "THEN reserved_nanos ELSE 0 END),0) FROM attempts"
            ).fetchone()
            for provider, model, count, ids, input_tokens, out_tokens, max_diff in db.execute("""
                SELECT json_extract(r.data,'$.provider'),json_extract(r.data,'$.model'),COUNT(*),
                       COUNT(DISTINCT a.generation_id),
                       SUM(json_extract(r.data,'$.usage.prompt_tokens')),
                       SUM(json_extract(r.data,'$.usage.completion_tokens')),
                       MAX(ABS(a.charged_nanos-ROUND(1e9*json_extract(r.data,'$.usage.cost'))))
                FROM responses r JOIN attempts a USING(digest) WHERE a.status='native_ok'
                GROUP BY 1,2"""):
                assert (
                    provider == "OpenAI"
                    and model.startswith(MODEL)
                    and ids == count
                    and max_diff <= 1
                )
                receipt_routes.append(
                    dict(
                        provider=provider,
                        model=model,
                        priced_distinct_generations=count,
                        prompt_tokens=input_tokens,
                        completion_tokens=out_tokens,
                        maximum_charge_difference_nanos=max_diff,
                    )
                )
    assert charged + unknown <= CAP * 1e9
    alternate = q.filter(pl.col("model") == MODEL)["date"].to_list()
    write(
        HERE / "audit.json",
        dict(
            requests=requests,
            charged_usd=charged / 1e9,
            unknown_or_pending_usd=unknown / 1e9,
            hard_cap_usd=CAP,
            wire_receipts=receipt_routes,
            verified_alternate_dates=alternate,
            missing_alternate_dates=sorted(set(dates) - set(alternate)),
            reference_dates=16,
            reference_label_sha256=sha(ref_file),
            prior_archive_scan=inventory,
        ),
    )
    print(stat, flush=True)


if __name__ == "__main__":
    main()
