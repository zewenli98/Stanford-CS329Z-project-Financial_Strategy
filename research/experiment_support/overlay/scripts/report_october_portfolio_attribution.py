"""Audit completed October arms and attribute paired risk hits to cash and stock composition."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import polars as pl
from october_portfolio_study import atomic_json
from run_llm_portfolio_days import BARS, ROOT, pool_symbols, user_grid

from financial_strategy.portfolio.procedure import company_aliases

DIRECTORY = ROOT / "research_runs/october_22"
TOL = 1e-9


def index_unique(rows, key):
    result = {}
    for row in rows:
        k = key(row)
        if k in result:
            raise ValueError(f"Duplicate {k}")
        result[k] = row
    return result


def hit(width, cap):
    return int(width <= cap + 1e-12)


def split_risk(con, trt, cap):
    """Average cash-first and basket-first changes in risk-goal indicator (account units)."""
    c0, c1 = con["cash_weight"], trt["cash_weight"]
    w0, w1 = con["portfolio_range"], trt["portfolio_range"]
    h0, h1 = hit(w0, cap), hit(w1, cap)
    if min(1 - c0, 1 - c1) <= 1e-12:
        return None
    h_cash_first = hit((1 - c1) * w0 / (1 - c0), cap)
    h_stocks_first = hit((1 - c0) * w1 / (1 - c1), cap)
    cash = 0.5 * ((h_cash_first - h0) + (h1 - h_stocks_first))
    stocks = 0.5 * ((h_stocks_first - h0) + (h1 - h_cash_first))
    assert cash + stocks == h1 - h0
    return cash, stocks


def cash_bounds_for_full_cash(con, trt, cap):
    """Bounds on a pair's cash component. The stock component is the remaining change."""

    def mixed(cash_policy, basket_source):
        exposure = 1 - cash_policy["cash_weight"]
        observed_invested = 1 - basket_source["cash_weight"]
        if exposure <= 1e-12:
            return 1, 1  # Any stock mix carries zero weight with 100% cash.
        if observed_invested <= 1e-12:
            return 0, 1  # The stock mix that would be held is unobserved.
        score = hit(exposure * basket_source["portfolio_range"] / observed_invested, cap)
        return score, score

    cf_low, cf_high = mixed(trt, con)
    sf_low, sf_high = mixed(con, trt)
    endpoint_difference = hit(trt["portfolio_range"], cap) - hit(con["portfolio_range"], cap)
    return (
        0.5 * (cf_low - sf_high + endpoint_difference),
        0.5 * (cf_high - sf_low + endpoint_difference),
    )


def fixed_mix_cash_limit(rows):
    counts = Counter()
    for r in rows:
        original = int(r["volatility_hit"])
        counts["original_risk_hits"] += original
        if r["cash_weight"] <= 0.20 + 1e-12:
            counts["already_within_cash_limit"] += 1
            continue
        invested = 1 - r["cash_weight"]
        if invested <= 1e-12:
            if original != 1:
                raise ValueError("A zero-range all-cash account missed a nonnegative range cap")
            counts["all_cash_undefined_mix"] += 1
            continue
        counts["partly_invested_scaled_to_80pct"] += 1
        ratio = 0.8 / invested
        projected_width = r["portfolio_range"] * ratio
        lost = original - hit(projected_width, r["checked_cap"])
        if lost < 0:
            raise ValueError("Increasing stock exposure reduced its nonnegative weighted range")
        counts["identified_risk_hits_lost"] += lost
        if any(w * ratio > 0.40 + 1e-12 for w in r["fill_stock_weights"].values()):
            counts["scaled_rows_over_40pct_name_limit"] += 1
            counts["identified_losses_on_over_40pct_rows"] += lost
    n = len(rows)
    low = counts["identified_risk_hits_lost"]
    high = low + counts["all_cash_undefined_mix"]
    fields = (
        "original_risk_hits",
        "already_within_cash_limit",
        "all_cash_undefined_mix",
        "partly_invested_scaled_to_80pct",
        "identified_risk_hits_lost",
        "scaled_rows_over_40pct_name_limit",
        "identified_losses_on_over_40pct_rows",
    )
    return {
        **{k: counts[k] for k in fields},
        "pairs": n,
        "total_risk_hits_lost_bounds": [low, high],
        "risk_hit_rate_decline_bounds_pp": [100 * low / n, 100 * high / n],
        "counterfactual_risk_hits_bounds": [
            counts["original_risk_hits"] - high,
            counts["original_risk_hits"] - low,
        ],
        "counterfactual_method": (
            "Raise stock exposure to 80% at each fill above 20% cash. Preserve the observed "
            "relative stock weights. Evaluate each realized day independently."
        ),
    }


def compare(rows0, rows1):
    if rows0.keys() != rows1.keys() or not rows0:
        raise ValueError("Incomplete paired rows")
    flips = {f: Counter() for f in ("both_hit", "return_hit", "volatility_hit")}
    by_cash = defaultdict(Counter)
    allocation = Counter()
    changed_by_date = defaultdict(list)
    names_changed = 0
    daily = defaultdict(Counter)
    labels = ("miss", "hit")
    deltas = defaultdict(list)
    for key, r0 in rows0.items():
        r1 = rows1[key]
        if (r0["user_group"], r0["risk_spread"], r0["checked_cap"]) != (
            r1["user_group"],
            r1["risk_spread"],
            r1["checked_cap"],
        ):
            raise ValueError(f"Targets differ on {key}")
        cash_delta = r1["cash_weight"] - r0["cash_weight"]
        direction = (
            "increased" if cash_delta > TOL else "decreased" if cash_delta < -TOL else "same"
        )
        by_cash[direction]["pairs"] += 1
        for field in flips:
            a, b = int(r0[field]), int(r1[field])
            change = f"{labels[a]}_to_{labels[b]}"
            flips[field][change] += 1
            if a != b:
                by_cash[direction][f"{field}_{change}"] += 1
                daily[key[0]][f"{field}_{change}"] += 1
        part = split_risk(r0, r1, r0["checked_cap"])
        if part is None:
            allocation["unidentified_full_cash_pairs"] += 1
            allocation["unidentified_net_risk_hits"] += int(r1["volatility_hit"]) - int(
                r0["volatility_hit"]
            )
            lower, upper = cash_bounds_for_full_cash(r0, r1, r0["checked_cap"])
            allocation["unidentified_cash_lower"] += lower
            allocation["unidentified_cash_upper"] += upper
        else:
            allocation["identified_pairs"] += 1
            for prefix, value in zip(("cash", "stock_mix"), part, strict=True):
                allocation[f"{prefix}_net_risk_hits"] += value
                allocation[f"{prefix}_positive_equivalent_hits"] += max(0, value)
                allocation[f"{prefix}_negative_equivalent_hits"] += min(0, value)
        left, right = r0["fill_stock_weights"], r1["fill_stock_weights"]
        names_changed += int(left.keys() != right.keys())
        if abs(cash_delta) > TOL or any(
            abs(left.get(s, 0) - right.get(s, 0)) > TOL for s in left.keys() | right.keys()
        ):
            changed_by_date[key[0]].append(key[2])
        for field in (
            "cash_weight",
            "portfolio_range",
            "portfolio_return",
            "return_gap",
            "range_gap",
            "closing_nav",
            "turnover_one_way",
        ):
            deltas[field].append(r1[field] - r0[field])
    n = len(rows0)
    risk_delta = flips["volatility_hit"]["miss_to_hit"] - flips["volatility_hit"]["hit_to_miss"]
    if (
        allocation["cash_net_risk_hits"]
        + allocation["stock_mix_net_risk_hits"]
        + allocation["unidentified_net_risk_hits"]
        != risk_delta
    ):
        raise ValueError("Paired risk attribution incomplete")
    last = max(k[0] for k in rows0)
    low_cash = allocation["cash_net_risk_hits"] + allocation["unidentified_cash_lower"]
    high_cash = allocation["cash_net_risk_hits"] + allocation["unidentified_cash_upper"]
    fields = (
        "identified_pairs",
        "unidentified_full_cash_pairs",
        "unidentified_net_risk_hits",
        "cash_net_risk_hits",
        "stock_mix_net_risk_hits",
        "cash_positive_equivalent_hits",
        "cash_negative_equivalent_hits",
        "stock_mix_positive_equivalent_hits",
        "stock_mix_negative_equivalent_hits",
    )
    return {
        "pairs": n,
        "sessions": len(set(k[0] for k in rows0)),
        "cash_direction": {k: dict(by_cash[k]) for k in ("decreased", "same", "increased")},
        "outcome_transitions": {
            f: {k: counts[k] for k in ("miss_to_miss", "miss_to_hit", "hit_to_miss", "hit_to_hit")}
            for f, counts in flips.items()
        },
        "hit_rate_delta_pp": {
            f: 100 * (c["miss_to_hit"] - c["hit_to_miss"]) / n for f, c in flips.items()
        },
        "cash_and_stock_risk_attribution": {
            **{k: allocation[k] for k in fields},
            "cash_total_contribution_bounds_pp": [100 * low_cash / n, 100 * high_cash / n],
            "stock_mix_total_contribution_bounds_pp": [
                100 * (risk_delta - high_cash) / n,
                100 * (risk_delta - low_cash) / n,
            ],
            "cash_contribution_pp_of_all_pairs": 100 * allocation["cash_net_risk_hits"] / n,
            "stock_mix_contribution_pp_of_all_pairs": 100
            * allocation["stock_mix_net_risk_hits"]
            / n,
            "unidentified_net_contribution_pp_of_all_pairs": 100
            * allocation["unidentified_net_risk_hits"]
            / n,
        },
        "changed_fill_weights": sum(map(len, changed_by_date.values())),
        "changed_fill_stock_names": names_changed,
        "distinct_users_with_any_weight_change": len(
            {uid for ids in changed_by_date.values() for uid in ids}
        ),
        "daily_goal_flips": {d: dict(daily[d]) for d in sorted({k[0] for k in rows0})},
        "changed_users_by_date": dict(sorted(changed_by_date.items())),
        "mean_treatment_minus_control": {k: fmean(v) for k, v in deltas.items()},
        "mean_terminal_nav_delta_usd": fmean(
            rows1[k]["closing_nav"] - v["closing_nav"] for k, v in rows0.items() if k[0] == last
        ),
    }


def signal_changes(path):
    if not path.is_file():
        return {}
    forecasts = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            name = r["symbol"].upper().replace(".", "-")
            if name in forecasts[r["target_session"]]:
                raise ValueError("Duplicate forecast row")
            forecasts[r["target_session"]][name] = (
                float(r["baseline_range"]) != float(r["predicted_range"]),
                int(r["baseline_rank"]) != int(r["range_rank"]),
            )
    if any(set(values) != pool_symbols() for values in forecasts.values()):
        raise ValueError("Incomplete daily forecast revision panel")
    return forecasts


def batch_views(path, arm, dates, changes):
    folder = path.parent / (path.name + ".batches")
    if not folder.is_dir():
        return {"available": False}
    reverse = {v: k for k, v in company_aliases(sorted(pool_symbols())).items()}
    daily = {}
    for d in dates:
        b = Counter()
        for file in sorted((folder / d).glob("*.json")):
            item = json.loads(file.read_text(encoding="utf-8"))["trace"]
            seen = {reverse[a] for a in item["observed_rows"]}
            b["batches"] += 1
            b["unique_stock_rows_per_batch_summed"] += len(seen)
            if arm != "A":
                b["forecast_rows_seen_per_batch_summed"] += len(seen)
            if arm != "A" and d in changes:
                numeric = {s for s in seen if changes[d][s][0]}
                ranks = {s for s in seen if changes[d][s][1]}
                b["batches_seeing_revised_value"] += int(bool(numeric))
                b["batches_seeing_changed_rank"] += int(bool(ranks))
                b["batches_touched_by_value_or_rank"] += int(bool(numeric | ranks))
        if b["batches"] != 5:
            raise ValueError(f"Expected five batch audits on {path.stem}/{d}")
        daily[d] = {**dict(b), "revision_data_available": d in changes}
    return {
        "available": True,
        "dates": daily,
        "batches": sum(r["batches"] for r in daily.values()),
        "forecast_rows_seen_per_batch_summed": sum(
            r.get("forecast_rows_seen_per_batch_summed", 0) for r in daily.values()
        ),
        "touched_batches_on_known_dates": sum(
            r.get("batches_touched_by_value_or_rank", 0) for r in daily.values()
        ),
    }


def build(directory, bar_path, forecast_path):
    with bar_path.open("rb") as f:
        bar_hash = hashlib.file_digest(f, "sha256").hexdigest()
    changes = signal_changes(forecast_path)
    panel = pl.read_parquet(
        bar_path, columns=["session", "symbol", "high", "low", "close"]
    ).with_columns(pl.col("session").cast(pl.Date), pl.col("symbol").str.replace_all(r"\.", "-"))
    index_quotes = panel.filter(pl.col("symbol") == "^GSPC").sort("session")
    dates = [str(d) for d in index_quotes["session"] if str(d).startswith("2026-10-")]
    if len(dates) != 22:
        raise ValueError("Market index is missing October sessions")
    prior_index = {
        str(d): v
        for d, v in zip(index_quotes["session"][1:], index_quotes["close"][:-1], strict=True)
    }
    bars = {
        (str(r["session"]), r["symbol"]): r
        for r in panel.filter(pl.col("session").cast(pl.String).is_in(dates)).iter_rows(named=True)
    }
    widths = {
        key: (q["high"] - q["low"]) / q["low"]
        for key, q in bars.items()
        if q["low"] and q["high"] is not None
    }
    users = {u["user"]: u for u in user_grid()}
    expected = {(d, 1, uid) for d in dates for uid in users}
    reports, arm_summary = {}, {}
    seed_reference = None
    for cash in ("free", "cap20"):
        for arm in ("A", "B0", "B"):
            label = f"{arm}_{cash}"
            path = directory / (label + ".json")
            if not path.is_file():
                continue
            rep = json.loads(path.read_text(encoding="utf-8"))
            if rep["signal_arm"] != arm or rep["cash_rule"] != cash:
                raise ValueError(f"Mislabeled arm: {label}")
            if rep["october_signature"]["market_files"]["history"] != bar_hash:
                raise ValueError(f"Scoring prices differ from the run: {label}")
            if (
                rep["transaction_cost_rate"] != 0
                or rep["october_signature"]["fill_price"] != "ohlc4"
            ):
                raise ValueError("Expected zero-fee OHLC4 execution")
            if seed_reference is not None and rep["starting_baskets"] != seed_reference:
                raise ValueError("Initial baskets differ")
            seed_reference = rep["starting_baskets"]
            specs = index_unique(rep["results"], lambda r: r["user"])
            if set(specs) != set(users) or any(
                any(specs[uid][k] != u[k] for k in ("group", "extra_volatility", "excess_return"))
                for uid, u in users.items()
            ):
                raise ValueError(f"User targets differ from the official grid: {label}")
            rows = index_unique(
                rep["strategy_account_days"],
                lambda r: (r["session"], r["starting_portfolio_id"], r["user"]),
            )
            if rows.keys() != expected:
                raise ValueError(f"Incomplete 1,100 account-days: {label}")
            mismatches = []
            max_width_error = 0
            previous_date = dict(zip(dates[1:], dates[:-1], strict=True))
            for (d, _, uid), r in rows.items():
                if (
                    r["user_group"] != users[uid]["group"]
                    or r["risk_spread"] != users[uid]["extra_volatility"]
                ):
                    raise ValueError(f"Account targets differ: {label}/{d}/{uid}")
                cap = max(0, widths[d, "^GSPC"] + r["risk_spread"])
                w = r["fill_stock_weights"]
                cash_weight = r["cash_weight"]
                if abs(math.fsum(w.values()) + cash_weight - 1) > 1e-10:
                    raise ValueError(f"Fill weights do not add up: {label}/{d}/{uid}")
                width = math.fsum(q * widths[d, s] for s, q in w.items())
                max_width_error = max(max_width_error, abs(width - r["portfolio_range"]))
                idx_ret = bars[d, "^GSPC"]["close"] / prior_index[d] - 1
                expected_nav = (
                    rows[previous_date[d], 1, uid]["closing_nav"]
                    if d in previous_date
                    else rep["starting_capital_per_profile"]
                )
                if abs(r["starting_nav"] - expected_nav) > 1e-6:
                    raise ValueError(f"Opening book did not carry forward: {label}/{d}/{uid}")
                realized_return = r["closing_nav"] / r["starting_nav"] - 1
                return_gap = realized_return - idx_ret - users[uid]["excess_return"]
                ret_hit = return_gap >= 0
                if (
                    abs(width - r["portfolio_range"]) > 1e-12
                    or abs(cap - width - r["range_gap"]) > 1e-12
                    or abs(return_gap - r["return_gap"]) > 1e-12
                    or hit(width, cap) != r["volatility_hit"]
                    or ret_hit != r["return_hit"]
                    or bool(ret_hit and hit(width, cap)) != r["both_hit"]
                ):
                    mismatches.append((d, uid))
                r["checked_cap"] = cap
            if mismatches:
                raise ValueError(
                    f"Independent risk/return validation failed {label}: {mismatches[:3]}"
                )
            reports[label] = rows
            arm_summary[label] = {
                **rep["october_summary"],
                "verified_risk_rows": len(rows),
                "maximum_absolute_range_recompute_error": max_width_error,
                "forecast_visibility": batch_views(path, arm, dates, changes),
            }
            if cash == "free":
                arm_summary[label]["fixed_stock_mix_20pct_cash_counterfactual"] = (
                    fixed_mix_cash_limit(rows.values())
                )
    pairs = []
    for c in ("free", "cap20"):
        pairs.extend(
            (f"{left}_{c}", f"{right}_{c}")
            for left, right in (("A", "B0"), ("A", "B"), ("B0", "B"))
        )
    pairs.extend((f"{arm}_free", f"{arm}_cap20") for arm in ("A", "B0", "B"))
    return {
        "completed_arms": list(arm_summary),
        "arms": arm_summary,
        "market_sha256": bar_hash,
        "risk_weight_basis": "Post-trade stock weights at the OHLC4 fill. Cash has zero range.",
        "attribution_method": (
            "Average of cash-first and stock-mix-first replacements on the same realized session. "
            "An all-cash book has an undefined stock mix. Such pairs are counted separately."
        ),
        "scope": (
            "Each portfolio follows its own prior trades and memory. The decomposition measures "
            "realized exposure changes and how they move accounts across the risk threshold."
        ),
        "visibility_note": (
            "Distinct aliases in model follow-up requests per batch. Ten users share each batch. "
            "Original revisions are unknown on dates missing from the supplied forecast file."
        ),
        "comparisons": {
            f"{treatment}_minus_{control}": compare(reports[control], reports[treatment])
            for control, treatment in pairs
            if control in reports and treatment in reports
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=DIRECTORY)
    p.add_argument("--portfolio-bars", type=Path, default=BARS)
    p.add_argument("--forecasts", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    forecasts = args.forecasts or args.directory / "forecast_inputs/forecasts.csv"
    if args.forecasts is None and not forecasts.exists():
        forecasts = args.directory / "forecast_inputs/known_original_forecasts.csv"
    result = build(args.directory, args.portfolio_bars, forecasts)
    if not result["arms"]:
        p.exit(1, "No completed October arm reports yet.\n")
    out = args.output or args.directory / "attribution.json"
    atomic_json(out, result, indent=2)
    print(
        f"Wrote {len(result['arms'])} completed arms and "
        f"{len(result['comparisons'])} contrasts to {out}"
    )


if __name__ == "__main__":
    main()
