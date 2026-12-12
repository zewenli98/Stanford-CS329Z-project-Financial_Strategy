"""Re-score frozen earnings predictions and count recorded evidence stages offline."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import polars as pl
from report import report
from scipy.stats import binom, binomtest

OUT = Path(__file__).resolve().parent
STUDY = OUT.parent
ROOT = STUDY.parents[1]
ARCH = ROOT / "tmp/rosina-optimization"
RUNS = ARCH / "research_runs"
FNAME = "rebuilt_forecasts_manifest.json"


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(x) for x in path.read_bytes().splitlines() if x]


def save(name, obj):
    (OUT / name).write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def midpoint():
    p = ROOT / "results/first30_2026-11-06/adaptive/report.json"
    docs = read(p)
    by_day = defaultdict(dict)
    for r in docs["sessions"]:
        by_day[r["session"]][r["policy"]] = r
    tally, ends, issues = Counter(), Counter(), Counter()
    for arms in by_day.values():
        row = arms["scenario"]["integrity"]
        for k in (
            "research_question_attempt_count",
            "model_attempt_count",
            "model_call_count",
            "failed_model_attempt_count",
            "new_unique_accepted_card_count",
            "rejected_card_count",
            "accepted_evidence_resolution_count",
            "forecast_update_attempt_count",
            "changed_forecast_count",
        ):
            tally[k] += row[k]
        ends[row["stop_reason"]] += 1
        issues.update(row["rejection_code_distribution"])
        a, b = ([x["symbol"] for x in arms[k]["watchlist"][:10]] for k in ("baseline", "scenario"))
        assert len(a) == len(b) == 10
        tally["top10_order_changed_dates"] += a != b
        tally["top10_membership_changed_dates"] += set(a) != set(b)
    result = {
        "source": str(p.relative_to(ROOT)),
        "sha256": sha(p),
        "days": len(by_day),
        "totals": tally,
        "top_level_stop_by_session": ends,
        "rejection_code_occurrences": issues,
    }
    save("midpoint.json", result)


def native_sources():
    candidates = list(STUDY.glob(f"*/inputs/{FNAME}"))
    oct_base = STUDY / "october_2025"
    if (
        not (oct_base / "inputs" / FNAME).exists()
        and (oct_base / "local/merge_check" / FNAME).exists()
    ):
        candidates.append(oct_base / "local/merge_check" / FNAME)
    candidates.extend(
        (RUNS / "risk80/net50/agentic_multimonth").glob(f"2026-*/forecast_inputs/{FNAME}")
    )
    candidates.append(RUNS / f"october_22/forecast_inputs/{FNAME}")
    return sorted(candidates)


def date_interval(g, new_error, old_error):
    by_day = (
        g.group_by("date")
        .agg(pl.len().alias("n"), (pl.col(new_error) - pl.col(old_error)).sum().alias("sum"))
        .sort("date")
    )
    ns, total = by_day["n"].to_numpy(), by_day["sum"].to_numpy()
    draw = np.random.default_rng(329).integers(len(ns), size=(10000, len(ns)))
    boot = total[draw].sum(axis=1) / ns[draw].sum(axis=1)
    return np.quantile(boot, [0.025, 0.975]).tolist() if len(ns) > 1 else None


def matched(g):
    if not g.height:
        return None
    signed = g.filter(pl.col("B") != pl.col("B0"))
    gain = signed["err_B0"] - signed["err_B"]
    wins, losses = int((gain > 1e-14).sum()), int((gain < -1e-14).sum())
    return {
        "stock_days": g.height,
        "dates": g["date"].n_unique(),
        "mae_mean20": g["err_mean20"].mean(),
        "mae_B0": g["err_B0"].mean(),
        "mae_B": g["err_B"].mean(),
        "delta_mae_B_minus_B0": (g["err_B"] - g["err_B0"]).mean(),
        "paired_date_bootstrap95": date_interval(g, "err_B", "err_B0"),
        "changed": signed.height,
        "improved": wins,
        "worsened": losses,
        "tied_changed": signed.height - wins - losses,
        "exact_two_sided_sign_p": binomtest(wins, wins + losses, 0.5).pvalue
        if wins + losses
        else None,
    }


def sign_test_power(sample_size, alternative):
    # Symmetric exact binomial rejection region, with at most .025 in each tail.
    left = int(binom.ppf(0.025, sample_size, 0.5))
    if binom.cdf(left, sample_size, 0.5) > 0.025:
        left -= 1
    right = sample_size - left
    return binom.cdf(left, sample_size, alternative) + binom.sf(right - 1, sample_size, alternative)


def main():
    midpoint()
    file = RUNS / "forecast_november/forecast_predictions.parquet"
    cols = [
        "session",
        "symbol",
        "earnings_kind",
        "evidence_id",
        "mean20",
        "rosina_fixed",
        "mean20_evt_pool",
        "realized_range",
    ]
    archive = pl.read_parquet(file, columns=cols).with_columns(
        pl.col("session").cast(pl.String).alias("date")
    )
    event = archive.filter(pl.col("earnings_kind") != "none")
    complete = event.filter(
        pl.all_horizontal(pl.col("mean20", "rosina_fixed", "realized_range").is_finite())
    )
    complete = complete.with_columns(
        (pl.col("mean20") - pl.col("realized_range")).abs().alias("err_mean20"),
        (pl.col("rosina_fixed") - pl.col("realized_range")).abs().alias("err_B0"),
        (pl.col("mean20_evt_pool") - pl.col("realized_range")).abs().alias("err_prior_event_model"),
    )
    complete.write_parquet(OUT / "all_visible_earnings.parquet")
    quarters = (
        complete.with_columns(
            (
                pl.col("session").dt.year().cast(pl.String)
                + "Q"
                + pl.col("session").dt.quarter().cast(pl.String)
            ).alias("quarter")
        )
        .group_by("quarter")
        .agg(
            pl.len().alias("stock_days"),
            pl.col("date").n_unique().alias("dates"),
            pl.col("err_mean20", "err_B0", "err_prior_event_model").mean(),
        )
        .sort("quarter")
    )
    quarters.write_csv(OUT / "multiplier_by_quarter.csv")
    valid = archive.select(
        "date", "symbol", "earnings_kind", "evidence_id", "mean20", "rosina_fixed", "realized_range"
    )
    targets = {(r["date"], r["symbol"]): r for r in valid.to_dicts()}
    counts, stops, reasons, predictions, receipts = [], Counter(), Counter(), [], []
    published = {"2026-09", "2026-10"}
    seen = set()
    published_convention = []
    raw = read(ARCH / "data/2023-11-01_2026-10-30/company/earnings_events.json")
    impact_labels = {(r["impact_session"], r["symbol"].replace(".", "-")) for r in raw}
    impact_days = {d for d, _ in impact_labels}
    labelled_events = archive.join(
        pl.DataFrame([{"date": day, "symbol": sym} for day, sym in sorted(impact_labels)]),
        on=["date", "symbol"],
        how="inner",
    ).filter(pl.all_horizontal(pl.col("mean20", "rosina_fixed", "realized_range").is_finite()))
    labelled_events = labelled_events.with_columns(
        (pl.col("mean20") - pl.col("realized_range")).abs().alias("err_mean20"),
        (pl.col("rosina_fixed") - pl.col("realized_range")).abs().alias("err_B0"),
        (pl.col("mean20_evt_pool") - pl.col("realized_range")).abs().alias("err_prior_event_model"),
    )
    tagged_quarters = (
        labelled_events.group_by(
            (
                pl.col("session").dt.year().cast(pl.String)
                + "Q"
                + pl.col("session").dt.quarter().cast(pl.String)
            ).alias("quarter")
        )
        .agg(
            pl.len().alias("stock_days"),
            pl.col("date").n_unique().alias("dates"),
            pl.col("err_mean20", "err_B0", "err_prior_event_model").mean(),
        )
        .sort("quarter")
    )
    tagged_quarters.write_csv(OUT / "published_convention_by_quarter.csv")
    calendar = xcals.get_calendar("XNYS")
    for meta_path in native_sources():
        meta = read(meta_path)
        source = meta_path.with_name("rebuilt_forecasts.csv")
        assert sha(source) == meta["panel_sha256"]
        baseline_path = meta_path.with_name("manifest.json")
        if not baseline_path.exists():
            baseline_path = meta_path.parents[2] / "inputs/manifest.json"
        assert sha(baseline_path) == meta["baseline_manifest_sha256"]
        baseline_meta = read(baseline_path)
        panel = defaultdict(list)
        with source.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                panel[r["target_session"]].append(r)
        for day, info in meta["dates"].items():
            good_day = (
                day in meta["available_sessions"]
                and day not in meta["systemically_degraded_sessions"]
            )
            if good_day and day in impact_days:
                adjusted_today = bool(baseline_meta["dates"][day]["earnings_adjustments"])
                assert adjusted_today == bool(info.get("independently_rebuilt_research"))
                daily_rows = panel[day]
                assert len(daily_rows) == len({r["symbol"] for r in daily_rows}) == 100
                for r in daily_rows:
                    sym = r["symbol"]
                    price = targets[day, sym]
                    b0, b = float(r["baseline_range"]), float(r["predicted_range"])
                    assert np.isclose(price["rosina_fixed"], b0, atol=1e-10, rtol=1e-8)
                    assert adjusted_today or b == b0
                    published_convention.append(
                        dict(
                            date=day,
                            month=day[:7],
                            symbol=sym,
                            earnings=(day, sym) in impact_labels,
                            eligible_at_cutoff=price["earnings_kind"] != "none",
                            B0=b0,
                            B=b,
                            mean20=price["mean20"],
                            label=price["realized_range"],
                        )
                    )
            if (
                not info.get("independently_rebuilt_research")
                or day in meta["systemically_degraded_sessions"]
            ):
                continue
            assert day not in seen
            seen.add(day)
            ns = ARCH / Path(info["native_directory"])
            assert sha(ns / "manifest.json") == info["native_manifest_sha256"]
            known = baseline_meta["dates"][day]
            earned = {r["symbol"].replace(".", "-"): r for r in known["earnings_adjustments"]}
            cutoff = datetime.fromisoformat(known["cutoff"])
            previous_close = calendar.session_close(known["last_market_session"]).to_pydatetime()
            assert known["last_market_session"] == calendar.previous_session(day).date().isoformat()
            assert cutoff == calendar.session_open(day).to_pydatetime() - timedelta(minutes=30)
            assert all(
                previous_close < datetime.fromisoformat(r["accepted_at"]) <= cutoff
                for r in earned.values()
            )
            asserted = {
                sym
                for (date, sym), r in targets.items()
                if date == day and r["earnings_kind"] != "none"
            }
            assert set(earned) == asserted, (day, earned.keys(), asserted)
            rows = panel[day]
            assert len(rows) == len({r["symbol"] for r in rows}) == 100
            base_ids = [r["symbol"] for r in sorted(rows, key=lambda r: int(r["baseline_rank"]))][
                :10
            ]
            final_ids = [r["symbol"] for r in sorted(rows, key=lambda r: int(r["range_rank"]))][:10]
            changed = 0
            for r in rows:
                sym = r["symbol"]
                p = targets[day, sym]
                if sym in earned:
                    assert earned[sym]["evidence_id"] == p["evidence_id"]
                    assert earned[sym]["timing"] == p["earnings_kind"]
                b0, b = float(r["baseline_range"]), float(r["predicted_range"])
                before = earned[sym]["history_baseline"] if sym in earned else b0
                np.testing.assert_allclose(b0, p["rosina_fixed"], rtol=1e-8, atol=1e-10)
                np.testing.assert_allclose(before, p["mean20"], rtol=1e-8, atol=1e-10)
                changed += b0 != b
                predictions.append(
                    dict(
                        date=day,
                        symbol=sym,
                        month=day[:7],
                        earnings=sym in earned,
                        filing_id=p["evidence_id"],
                        cutoff=known["cutoff"],
                        last_input_session=known["last_market_session"],
                        accepted_at=earned[sym]["accepted_at"] if sym in earned else None,
                        mean20=before,
                        B0=b0,
                        B=b,
                        label=p["realized_range"],
                    )
                )
            assert changed == info["predictions_changed_from_B0"]
            qs = lines(ns / "research_results.jsonl")
            assert len({q["question_id"] for q in qs}) == len(qs) == 100
            ac, rc = read(ns / "research_cards.json"), read(ns / "rejected_cards.json")
            raw_predictions = read(ns / "range_predictions.json")
            revised = [r for r in raw_predictions if r["baseline_range"] != r["predicted_range"]]
            assert {r["symbol"].replace(".", "-") for r in revised} == {
                r["symbol"]
                for r in rows
                if float(r["baseline_range"]) != float(r["predicted_range"])
            }
            card_ids = {c["card_id"] for c in ac}
            assert len(ac) == len(card_ids)
            cited = {c for r in revised for c in r["supporting_card_ids"]}
            assert cited.issubset(card_ids)
            calls = lines(ns / "model_calls.jsonl")
            worker = Counter(q["stop_reason"] for q in qs)
            stops.update(worker)
            for card in rc:
                reasons.update(
                    [msg.split(":", 1)[0].strip() for msg in card["verification_issues"]]
                )
            counts.append(
                dict(
                    date=day,
                    questions=len(qs),
                    calls=len(calls),
                    input_cap=worker["INPUT_LIMIT_EXCEEDED"],
                    worker_cap=worker["WORKER_MODEL_LIMIT"],
                    accepted_cards=len(ac),
                    resolved_questions=sum(bool(x["accepted_card_ids"]) for x in qs),
                    rejected_submissions=len(rc),
                    changes=changed,
                    cited_accepted_cards=len(cited),
                    changes_with_cited_card=sum(bool(r["supporting_card_ids"]) for r in revised),
                    earnings_revised=sum(
                        r["symbol"] in earned
                        and float(r["baseline_range"]) != float(r["predicted_range"])
                        for r in rows
                    ),
                    top10_order_changed=base_ids != final_ids,
                    top10_membership_changed=set(base_ids) != set(final_ids),
                )
            )
        receipts.append(
            {
                "panel": str(source.relative_to(ROOT)),
                "sha256": meta["panel_sha256"],
                "dates": len(meta["available_sessions"]),
                "independent_research_dates": meta["research_days_imported"],
                "missing_research_dates": meta["missing_research_sessions"],
                "degraded_research_dates": meta["systemically_degraded_sessions"],
            }
        )
    f = (
        pl.from_dicts(predictions)
        .sort("date", "symbol")
        .with_columns(
            *[(pl.col(k) - pl.col("label")).abs().alias("err_" + k) for k in ("mean20", "B0", "B")]
        )
    )
    f.write_parquet(OUT / "revised_panel.parquet")
    funnel = pl.from_dicts(counts).sort("date")
    funnel.write_csv(OUT / "funnel_by_date.csv")
    sets = {
        "all_available": f,
        "published_months_rerun": f.filter(pl.col("month").is_in(sorted(published))),
        "new_dates_only": f.filter(~pl.col("month").is_in(sorted(published))),
    }
    for mo in sorted(set(f["month"])):
        sets[mo] = f.filter(pl.col("month") == mo)
    out = {
        k: {
            name: matched(g)
            for name, g in (
                ("earnings", grp.filter(pl.col("earnings"))),
                ("non_earnings", grp.filter(~pl.col("earnings"))),
                ("all", grp),
            )
        }
        for k, grp in sets.items()
    }
    official = [r for r in raw if str(r["impact_session"])[:7] in published]
    tagged = (
        pl.from_dicts(published_convention)
        .sort("date", "symbol")
        .with_columns(
            *[(pl.col(k) - pl.col("label")).abs().alias("err_" + k) for k in ("mean20", "B0", "B")]
        )
    )
    assert tagged.unique(["date", "symbol"]).height == tagged.height
    tagged.write_parquet(OUT / "published_convention_panel.parquet")
    tagged_groups = {
        "all_available": tagged,
        "published_months_rerun": tagged.filter(pl.col("month").is_in(sorted(published))),
        "new_dates_only": tagged.filter(~pl.col("month").is_in(sorted(published))),
    }
    tagged_groups.update(
        {mo: tagged.filter(pl.col("month") == mo) for mo in sorted(set(tagged["month"]))}
    )
    tagged_out = {
        k: {
            name: matched(g)
            for name, g in (
                ("earnings", grp.filter(pl.col("earnings"))),
                ("non_earnings", grp.filter(~pl.col("earnings"))),
                ("all", grp),
            )
        }
        for k, grp in tagged_groups.items()
    }
    published_means = {
        "earnings": (0.0281, 0.0149),
        "non_earnings": (0.0076, 0.0076),
        "all": (0.0083, 0.0079),
    }
    for subset, expected in published_means.items():
        values = tagged_out["published_months_rerun"][subset]
        assert tuple(round(values[k], 4) for k in ("mae_mean20", "mae_B0")) == expected
    visible = set(
        event.filter(pl.col("date").str.slice(0, 7).is_in(sorted(published)))["evidence_id"]
    )
    excluded = [
        {k: r[k] for k in ("symbol", "accepted_new_york", "impact_session", "evidence_id")}
        for r in official
        if r["evidence_id"] not in visible
    ]
    save(
        "results.json",
        {
            "published_reference": {
                "wins": 25,
                "losses": 16,
                "p": binomtest(25, 41, 0.5).pvalue,
                "earnings_stock_days": 77,
                "all_stock_days": 2200,
                "unfiltered_impact_filings": len(official),
                "unfiltered_impact_dates": len({r["impact_session"] for r in official}),
                "outside_visible_window": excluded,
                "iid_sign_power_if_true_probability_is_25_over_41": {
                    "n41": sign_test_power(41, 25 / 41),
                    "first_n_with_power_at_least_80pct": next(
                        n for n in range(1, 500) if sign_test_power(n, 25 / 41) >= 0.80
                    ),
                    "n162": sign_test_power(162, 25 / 41),
                },
            },
            "archive_comparison": out,
            "published_impact_label_comparison": tagged_out,
            "published_label_deterministic_baselines": {
                name: {
                    "date_count": df["date"].n_unique(),
                    "stock_days": df.height,
                    "mae_mean20": df["err_mean20"].mean(),
                    "mae_B0": df["err_B0"].mean(),
                    "mae_earlier_events": df["err_prior_event_model"].mean(),
                }
                for name, df in (
                    ("all", labelled_events),
                    ("2024_to_2026", labelled_events.filter(pl.col("date") >= "2024-01-01")),
                )
            },
            "full_evidence_archive": {
                "file": str(file.relative_to(ROOT)),
                "sha256": sha(file),
                "visible_earnings": event.height,
                "with_complete_label_and_forecasts": complete.height,
                "2025Q2_by_month": (
                    complete.filter(
                        (pl.col("date") >= "2025-04-01") & (pl.col("date") <= "2025-06-30")
                    )
                    .group_by(pl.col("date").str.slice(0, 7).alias("month"))
                    .agg(
                        pl.len(),
                        pl.col(
                            "mean20", "rosina_fixed", "realized_range", "err_mean20", "err_B0"
                        ).mean(),
                    )
                    .sort("month")
                    .to_dicts()
                ),
                "periods": {
                    name: {
                        "earnings_stock_days": a.height,
                        "dates": a["date"].n_unique(),
                        "first": a["date"].min(),
                        "last": a["date"].max(),
                        "mae_mean20": a["err_mean20"].mean(),
                        "mae_B0": a["err_B0"].mean(),
                        "mae_prior_event_model": a["err_prior_event_model"].mean(),
                        "paired_date95_B0_minus_mean20": date_interval(a, "err_B0", "err_mean20"),
                        "paired_date95_prior_event_minus_mean20": date_interval(
                            a, "err_prior_event_model", "err_mean20"
                        ),
                    }
                    for name, a in (
                        ("all", complete),
                        ("2024_to_2026", complete.filter(pl.col("date") >= "2024-01-01")),
                        ("pre_sept_2026", complete.filter(pl.col("date") < "2026-09-01")),
                        ("post_calibration", complete.filter(pl.col("date") >= "2026-09-01")),
                    )
                },
            },
            "post_midpoint_funnel": {
                k: int(funnel[k].sum()) for k in funnel.columns if k != "date"
            },
            "worker_stop_reasons": stops,
            "rejected_card_issue_occurrences": reasons,
            "sources": receipts,
        },
    )
    print(
        "available",
        out["all_available"]["earnings"],
        "extension",
        out["new_dates_only"]["earnings"],
    )
    report()


if __name__ == "__main__":
    main()
