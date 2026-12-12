"""Render results for actually completed dates only."""
# ruff: noqa: E501

import json

import polars as pl
from runner import HERE, MODEL, REFERENCE


def main():
    audit = json.loads((HERE / "audit.json").read_bytes())
    completed = audit["verified_alternate_dates"]
    n = len(completed)
    text = [
        "# Research-backbone results",
        "",
        f"**{n} of 16 qualifying dates** completed with the alternative model. This intervention swaps all upstream language-model roles to OpenAI GPT-4o-mini. Model inputs, graph, 100-name candidate pool, source availability, hard worker limits, and funding rules were held fixed. The reference is the independently frozen Luna research rerun. Calendar coverage and publication-label differences for the original demo are documented in the previous study. [Study definition](README.md) · [Original forecast audit](../../rosina_main_study/funnel/README.md)",
        "",
        f"The E7 request ledger contains {audit['requests']:,} attempts, with **${audit['charged_usd']:.6f}** of confirmed charges and **${audit['unknown_or_pending_usd']:.6f}** reserved for unconfirmed or pending attempts. The binding limit is ${audit['hard_cap_usd']:.2f} including those reservations. [Receipt audit](audit.json)",
        "",
    ]
    if completed:
        stats = pl.read_csv(HERE / "metrics.csv")
        alt = stats.filter(pl.col("model") == MODEL)
        focal = alt.filter(
            (pl.col("subset") == "earnings") & (pl.col("reference") == "baseline")
        ).row(0, named=True)
        versus_luna = alt.filter(
            (pl.col("subset") == "earnings") & (pl.col("reference") == "original_luna")
        ).row(0, named=True)
        direction = "lower" if focal["difference"] < 0 else "higher"
        luna_direction = "lower" if versus_luna["difference"] < 0 else "higher"
        text += [
            f"Among the {focal['stock_days']} reporting-company stock-days, GPT-4o-mini produced {direction} mean absolute error than the earnings multiplier by {abs(focal['difference']):.6f} in daily-range units. Its error was {luna_direction} than Luna’s by {abs(versus_luna['difference']):.6f}. The two date-clustered intervals and the ties are shown below. The metric compares each premarket forecast to the frozen session’s (high − low) / low. The multiplier scales a 20-session historical mean for qualifying earnings announcements.",
            "",
        ]
        text += [
            "| Evaluated companies | Baseline | Dates / stock-days | Alternative MAE | Baseline MAE | Difference [95%] | Better / worse / tied | Sign p |",
            "|---|---|---:|---:|---:|---|---:|---:|",
        ]
        for r in alt.iter_rows(named=True):
            interval = (
                f"[{r['lo']:+.6f}, {r['hi']:+.6f}]" if r["dates"] > 1 else "one observed date"
            )
            p = f"{r['sign_p']:.3f}" if r["sign_p"] is not None else "—"
            text.append(
                f"| {r['subset']} | {'B0 multiplier' if r['reference'] == 'baseline' else 'Luna'} | {r['dates']} / {r['stock_days']} | {r['mae_model']:.6f} | {r['mae_reference']:.6f} | {r['difference']:+.6f} {interval} | {r['better']} / {r['worse']} / {r['ties']} | {p} |"
            )
        text += [
            "",
            "Counts compare absolute errors on the same stock and date. In the B0 contrast, unchanged forecasts yield ties. In the Luna contrast, the models may change different stocks. A positive difference favors the baseline in the column heading. The 95% interval resamples entire dates 10,000 times with seed 329. The two-sided exact sign test counts only non-tied stock-days and assumes independent signs. Several firms can report on the same day. Repeated filings, calendar dependence across trading dates, model stochasticity and alternative samples of months remain sources of uncertainty.",
            "",
            "| Matched dates only | Questions | Accepted cards | Rejected submissions | Revised forecasts | Revisions citing evidence | Input-byte stops | Worker-call stops |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        quality = pl.read_csv(HERE / "quality.csv").filter(pl.col("date").is_in(completed))
        fields = (
            "questions",
            "accepted_cards",
            "rejected_submissions",
            "changed",
            "changed_with_support",
            "stop_input_cap",
            "stop_worker_calls_cap",
        )
        for model in (REFERENCE, MODEL):
            vals = quality.filter(pl.col("model") == model).select(pl.col(fields).sum()).row(0)
            text.append("| " + model + " | " + " | ".join(str(v) for v in vals) + " |")
        text += [
            "",
            "Accepted and rejected units are card submissions. Repairs can produce multiple rejected submissions. A card may contain more than one rejection code. Support means a changed prediction cited at least one card accepted on that date. The audit checks every cited ID against the accepted set. [Issue codes and individual question stops](rejection_and_stop_codes.csv)",
        ]
        text += [
            "",
            "| Matched dates only | Accepted cards with any source quote | Earnings cards with a quoted field | Assessments with quote-backed surprise | Downgraded accepted earnings cards | Downgraded label events | Sentiment surprise downgrades |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for model in (REFERENCE, MODEL):
            row = (
                quality.filter(pl.col("model") == model)
                .select(pl.exclude(["date", "model", "native_manifest_sha256"]).sum())
                .row(0, named=True)
            )
            text.append(
                f"| {model} | {row['accepted_cards_with_source_quote']} / {row['accepted_cards']} | {row['earnings_cards_with_quoted_field']} / {row['accepted_cards_with_earnings_fields']} | {row['quote_backed_surprise_assessments']} / {row['sentiment_assessments']} | {row['accepted_cards_with_downgrade']} / {row['accepted_cards_with_earnings_fields']} | {row['accepted_earnings_field_downgrade_events']} | {row['sentiment_surprise_downgrades']} |"
            )
        text += [
            "",
            "The verifier can retain a sourced card while resetting a numerical comparison, guidance label or claimed surprise when its quote does not support that particular label. A quoted field records a quote attached to a reported change, guidance or expectations on a retained earnings card. A quote-backed surprise is the stricter downstream sentiment label for a verified departure from expectations. One card can have several field downgrades. [Native field definitions](../../../docs/adaptive-range-v1.md)",
        ]
        reasons = pl.read_csv(HERE / "rejection_and_stop_codes.csv").filter(
            pl.col("date").is_in(completed)
        )
        for model in (REFERENCE, MODEL):
            current = reasons.filter(pl.col("model") == model)

            def top(frame, stage):
                counts = (
                    frame.filter(pl.col("stage") == stage)
                    .group_by("label")
                    .agg(pl.col("occurrences").sum())
                    .sort(["occurrences", "label"], descending=[True, False])
                    .head(3)
                )
                return ", ".join(
                    f"{r['label']} ({r['occurrences']})" for r in counts.iter_rows(named=True)
                )

            text += [
                "",
                f"For {model.split('/')[-1]}, the most frequent question stops were {top(current,'question_stop')}. The most frequent rejected-card issues were {top(current,'rejected_submission_issue')}.",
            ]
        receipt = HERE / "verification.json"
        if receipt.exists():
            check = json.loads(receipt.read_bytes())
            if check["matched_dates"] == n:
                price = check["supporting_cost_matched_dates"]
                text += [
                    "",
                    "The following costs count each request supporting a matched completed date once across the entire window. Luna’s row includes archived requests reused from earlier runs. The new experiment paid for the GPT-4o-mini row. The raw ledger also counts any in-flight or failed attempts separately above. [Independent verification](verification.json)",
                    "",
                    "| Research backbone | Distinct supporting requests | Confirmed USD | Average USD per matched day | Unconfirmed reservations USD |",
                    "|---|---:|---:|---:|---:|",
                ]
                for model in (REFERENCE, MODEL):
                    cost = price[model]
                    text.append(
                        f"| {model} | {cost['unique_supporting_requests']:,} | {cost['confirmed_usd']:.6f} | {cost['confirmed_usd'] / n:.6f} | {cost['unconfirmed_reservations_usd']:.6f} |"
                    )
    if audit["missing_alternate_dates"]:
        text += [
            "",
            "Unevaluated research dates: "
            + ", ".join(audit["missing_alternate_dates"])
            + ". The contrast uses complete matched dates only.",
        ]
    else:
        text += [
            "",
            "The comparison includes all 16 premarket-trigger sessions in the registered October window. Each date contributes one realised draw per assigned model, so differences across upstream backbones remain conditional on these runs.",
        ]
    text += [
        "",
        "[Raw paired stock-day forecasts](forecast_rows.parquet) · [Machine-readable tests](metrics.csv) · [Per-date research quality](quality.csv)",
    ]
    (HERE / "results.md").write_text("\n".join(text) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
