"""Trace the first visible and executed B/B0 differences on consecutive October sessions."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import polars as pl
from october_portfolio_study import atomic_json, digest, load_panel
from report_october_portfolio_attribution import DIRECTORY, index_unique
from run_llm_portfolio_days import pool_symbols, user_grid

from financial_strategy.portfolio.procedure import company_aliases

TOL = 1e-9


def groups(ids):
    return ",".join(f"{n + 1}-{n + 10}" for n in sorted(ids))


def visible_account(account):
    # Match the precision and holdings order in run_llm_portfolio_days._ask_model.
    return (
        account["user"],
        f"{account['excess_return']:.6f}",
        f"{account['extra_volatility']:.6f}",
        tuple((h["symbol"], f"{h['weight']:.4f}") for h in account["current_holdings"]),
        f"{account['current_cash_weight']:.4f}",
        f"{account['current_cash_dollars']:.2f}",
        f"{account['current_nav']:.2f}",
        account["history"],
    )


def read_batches(path, day, aliases):
    folder = path.parent / (path.name + ".batches") / day
    files = sorted(folder.glob("*.json"))
    result = {}
    for f in files:
        start = int(f.stem.rsplit("_", 1)[1])
        if start in result:
            raise ValueError(f"Duplicate batch {f}")
        trace = json.loads(f.read_text(encoding="utf-8"))["trace"]
        result[start] = {aliases[a] for a in trace["observed_rows"]}
    if set(result) != set(range(0, 50, 10)):
        raise ValueError(f"Missing batches in {folder}")
    return result


def changed_targets(base, new):
    if base is None or new is None:
        return (base is None) != (new is None)
    return any(abs(new.get(s, 0) - base.get(s, 0)) > TOL for s in base.keys() | new.keys())


def flip(a, b, field):
    return int(b[field]) - int(a[field])


def describe_case(r0, r1, kind):
    w0, w1 = r0["fill_stock_weights"], r1["fill_stock_weights"]
    shifts = {s: 100 * (w1.get(s, 0) - w0.get(s, 0)) for s in w0.keys() | w1.keys()}
    shifts["CASH"] = 100 * (r1["cash_weight"] - r0["cash_weight"])
    return {
        "user": r0["user"],
        "batch": groups([r0["batch_start"]]),
        "comparison_context": kind,
        "actual_B_minus_B0_fill_changes_pp": {
            s: round(v, 6) for s, v in sorted(shifts.items()) if abs(v) > TOL * 100
        },
        "return_hit_delta": flip(r0, r1, "return_hit"),
        "risk_hit_delta": flip(r0, r1, "volatility_hit"),
        "joint_hit_delta": flip(r0, r1, "both_hit"),
        "closing_nav_delta_usd": r1["closing_nav"] - r0["closing_nav"],
    }


def check_day(r, uid, date, market, idx_return, prev_nav, profiles):
    if abs(r["starting_nav"] - prev_nav) > 1e-5:
        raise ValueError(f"Nonconsecutive account NAV {date}/{uid}")
    fill = r["fill_stock_weights"]
    if abs(math.fsum(fill.values()) + r["cash_weight"] - 1) > 1e-10:
        raise ValueError(f"Fill weights do not reconcile {date}/{uid}")
    width = math.fsum(w * market[(date, s)] for s, w in fill.items())
    cap = max(0.0, market[(date, "^GSPC")] + profiles[uid]["extra_volatility"])
    ret = r["closing_nav"] / r["starting_nav"] - 1
    return_gap = ret - idx_return - profiles[uid]["excess_return"]
    expected = (return_gap >= 0, width <= cap + 1e-12)
    if (
        abs(ret - r["portfolio_return"]) > 1e-11
        or abs(r["portfolio_range"] - width) > 1e-11
        or abs(return_gap - r["return_gap"]) > 1e-11
        or abs(cap - width - r["range_gap"]) > 1e-11
        or expected != (r["return_hit"], r["volatility_hit"])
        or all(expected) != r["both_hit"]
    ):
        raise ValueError(f"Independent outcome scoring disagreed {date}/{uid}")


def latest(directory, cash, full_dates):
    full = directory / f"B_{cash}.json"
    if full.is_file():
        return full, full_dates
    named = sorted((directory / "prefix").glob(f"B_{cash}_2026-10-??.json"))
    if not named:
        return None, []
    path = named[-1]
    last = path.stem[-10:]
    if last not in full_dates:
        raise ValueError(f"Unexpected prefix endpoint: {path.name}")
    return path, full_dates[: full_dates.index(last) + 1]


def guaranteed_risk_hits(dates, cash, market, universe, profiles):
    sure = {}
    for date in dates:
        widths = [market.get((date, s)) for s in universe]
        if not widths or any(w is None or not math.isfinite(w) or w < 0 for w in widths):
            continue
        # Long-only fill weights sum to at most one. The cap20 fill has >=80% in stocks.
        # Outward slack covers floating-point tolerances in the guard and daily scoring.
        largest = max(widths)
        smallest = min(widths) * (0.8 if cash == "cap20" else 0)
        slack = 1e-9 * max(1.0, largest)
        for uid, profile in profiles.items():
            cap = max(0.0, market[date, "^GSPC"] + profile["extra_volatility"])
            if largest + slack <= cap + 1e-12:
                sure[date, uid] = True
            elif smallest - slack > cap + 1e-12:
                sure[date, uid] = False
    return sure


def month_bounds(known, dates, cash, market, universe, profiles):
    missing_keys = {(d, uid) for d in dates for uid in profiles} - known.keys()
    missing = sorted({d for d, _ in missing_keys})
    denominator = len(dates) * len(profiles)
    count = len(missing_keys)
    sure = guaranteed_risk_hits(dates, cash, market, universe, profiles)
    if any(sure[k] != r["volatility_hit"] for k, r in known.items() if k in sure):
        raise ValueError("Market-based risk bound disagrees with a realized cap outcome")
    passes = sum(v for k, v in sure.items() if k in missing_keys)
    fails = sum(not v for k, v in sure.items() if k in missing_keys)

    def limits(lower, upper):
        return {
            "hits": [lower, upper],
            "percent": [100 * lower / denominator, 100 * upper / denominator],
        }

    result = {
        "denominator": denominator,
        "missing_sessions": missing,
        "missing_accounts_by_session": dict(sorted(Counter(d for d, _ in missing_keys).items())),
        "missing_account_days": count,
        "missing_guaranteed_risk_hits": passes,
        "missing_guaranteed_risk_misses": fails,
        "method": (
            "All completed hits are fixed. A missing day's long-only portfolio range is at "
            "most the widest stock range and at least the minimum required stock exposure "
            "times the narrowest range in the full stock universe. Cash has zero range. "
            "A guaranteed risk miss also rules out joint success. Endpoints are conservative."
        ),
    }
    for key, flag in (("risk", "volatility_hit"), ("joint", "both_hit")):
        hits = sum(r[flag] for r in known.values())
        result[key] = {
            "observed_hits": hits,
            "all_missing_0_or_1": limits(hits, hits + count),
            "market_and_cash_bounds": limits(
                hits + (passes if key == "risk" else 0), hits + count - fails
            ),
        }
    # A one-decimal displayed risk rate of 67.8% is [67.75%, 67.85%) under half-up rounding.
    possible = [
        n for n in range(denominator + 1) if 6775 * denominator <= n * 10000 < 6785 * denominator
    ]
    lo, hi = result["risk"]["market_and_cash_bounds"]["hits"]
    result["risk_comparison_to_displayed_67_8_pct"] = {
        "comparison_hits_for_equal_denominator": possible,
        "bounds_do_not_rule_out_67_8": any(lo <= n <= hi for n in possible),
        "must_fall_below_67_8_rounding_band": hi * 10000 < 6775 * denominator,
        "must_exceed_67_8_rounding_band": lo * 10000 >= 6785 * denominator,
    }
    return result


def compare_path(bpath, control_path, days, cash, base, final, market, returns, aliases, bar_hash):
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in (control_path, bpath)]
    if reports[0]["starting_baskets"] != reports[1]["starting_baskets"]:
        raise ValueError("Different initial baskets")
    stock_universe = set(aliases.values())
    profiles = {p["user"]: p for p in user_grid()}
    orders, contexts = [], []
    for label, report, panel in zip(("B0", "B"), reports, (base, final), strict=True):
        sig = report["october_signature"]
        if (
            sig["market_files"]["history"] != bar_hash
            or sig["model"] != reports[0]["october_signature"]["model"]
            or sig["client"] != reports[0]["october_signature"]["client"]
            or sig["fill_price"] != "ohlc4"
            or report["signal_arm"] != label
            or report["cash_rule"] != cash
            or report["transaction_cost_rate"] != 0
            or sig["forecast_values"] != digest(panel)
        ):
            raise ValueError(f"Scoring setup or forecast checksum differs for {label}/{cash}")
        subset = [r for r in report["strategy_account_days"] if r["session"] in days]
        orders.append(index_unique(subset, lambda r: (r["session"], r["user"])))
        records = [r for user in report["results"] for r in user["days"] if r["session"] in days]
        contexts.append(index_unique(records, lambda r: (r["session"], r["user"])))
        if not all(set(p["ranges"]) == stock_universe for p in panel.values()):
            raise ValueError("Forecast universe mismatch")
    expected = {(d, u) for d in days for u in profiles}
    if any(view.keys() != expected for view in (*orders, *contexts)):
        raise ValueError("Incomplete account pairs")
    if (
        reports[1]["days"] != len(days)
        or sorted(set(r["session"] for r in reports[1]["strategy_account_days"])) != days
    ):
        raise ValueError("Published B report is not the declared consecutive prefix")

    event_days, differences = {}, {}
    first_fill = None
    first_target = None
    first_observed = None
    first_batch_state = None
    sums = [Counter(), Counter()]
    outcomes = Counter()
    context_counts = Counter()
    context_flips = defaultdict(Counter)
    for ix, d in enumerate(days):
        b0, b = base[d], final[d]
        revised = {s for s in stock_universe if b0["ranges"][s] != b["ranges"][s]}
        rank = {s for s in stock_universe if b0["ranks"][s] != b["ranks"][s]}
        seen = [read_batches(p, d, aliases) for p in (control_path, bpath)]
        if revised or rank:
            detail = []
            for s in sorted(revised | rank):
                detail.append(
                    {
                        "symbol": s,
                        "baseline_range_pct": b0["ranges"][s] * 100,
                        "final_range_pct": b["ranges"][s] * 100,
                        "change_pp": 100 * (b["ranges"][s] - b0["ranges"][s]),
                        "baseline_rank": b0["ranks"][s],
                        "final_rank": b["ranks"][s],
                        "type": "numeric_revision" if s in revised else "rank_only",
                        "B0_batches_viewing": groups(
                            start for start, v in seen[0].items() if s in v
                        ),
                        "B_batches_viewing": groups(
                            start for start, v in seen[1].items() if s in v
                        ),
                    }
                )
                if s in revised:
                    change = {
                        u: orders[1][d, u]["fill_stock_weights"].get(s, 0.0)
                        - orders[0][d, u]["fill_stock_weights"].get(s, 0.0)
                        for u in profiles
                    }
                    viewed = [
                        u for u in profiles if any(s in arm[((u - 1) // 10) * 10] for arm in seen)
                    ]
                    detail[-1]["own_fill_weight_B_minus_B0"] = {
                        "higher_users": sum(v > TOL for v in change.values()),
                        "lower_users": sum(v < -TOL for v in change.values()),
                        "mean_change_pp_all_50": 100 * fmean(change.values()),
                        "users_in_viewing_batches": len(viewed),
                        "higher_in_viewing_batches": sum(change[u] > TOL for u in viewed),
                        "lower_in_viewing_batches": sum(change[u] < -TOL for u in viewed),
                    }
            event_days[d] = detail
        day_stats = Counter()
        first_day_cases = []
        for start in range(0, 50, 10):
            occupants = list(range(start + 1, start + 11))
            prior_equal = all(
                visible_account(contexts[0][d, u]["account_before_trade"])
                == visible_account(contexts[1][d, u]["account_before_trade"])
                for u in occupants
            )
            visible = bool((seen[0][start] | seen[1][start]) & (revised | rank))
            if not prior_equal and first_batch_state is None:
                first_batch_state = d
            if visible and first_observed is None:
                first_observed = d
            kind = (
                "same_prior_batch_inputs" if prior_equal else "different_prior_batch_inputs"
            ) + ("_observed_revision" if visible else "_no_observed_revision")
            for uid in occupants:
                rows = [v[d, uid] for v in orders]
                for j, r in enumerate(rows):
                    profile = contexts[j][d, uid]["account_before_trade"]
                    if (
                        profile["user"] != uid
                        or profile["extra_volatility"] != profiles[uid]["extra_volatility"]
                        or profile["excess_return"] != profiles[uid]["excess_return"]
                        or r["batch_start"] != start
                        or r["starting_portfolio_id"] != 1
                    ):
                        raise ValueError("Inconsistent matched users or batches")
                    prior = orders[j][days[ix - 1], uid]["closing_nav"] if ix else 100_000.0
                    check_day(r, uid, d, market, returns[d], prior, profiles)
                    for f in ("both_hit", "volatility_hit", "return_hit"):
                        sums[j][f] += int(r[f])
                r0, r1 = rows
                target = changed_targets(r0["executed_target"], r1["executed_target"])
                fill = (
                    changed_targets(r0["fill_stock_weights"], r1["fill_stock_weights"])
                    or abs(r0["cash_weight"] - r1["cash_weight"]) > TOL
                )
                if target and first_target is None:
                    first_target = d
                if fill and first_fill is None:
                    first_fill = d
                if fill:
                    context_counts[kind] += 1
                    day_stats[kind] += 1
                day_stats["different_submitted_targets"] += target
                day_stats["different_fills"] += fill
                for f in ("both_hit", "volatility_hit", "return_hit"):
                    delta = flip(r0, r1, f)
                    if delta:
                        label = f + ("_gained" if delta > 0 else "_lost")
                        day_stats[label] += 1
                        outcomes[label] += 1
                        context_flips[kind][label] += 1
                if d in (first_fill, first_target) and (fill or target):
                    first_day_cases.append(describe_case(r0, r1, kind))
        if any(day_stats.values()):
            differences[d] = {k: v for k, v in sorted(day_stats.items()) if v}
            if first_day_cases:
                differences[d]["first_action_divergence_cases"] = first_day_cases
    n = len(expected)
    score = {}
    for j, label in enumerate(("B0", "B")):
        vals = orders[j]
        last_nav = fmean(vals[days[-1], u]["closing_nav"] for u in profiles)
        score[label] = {
            "return_hits": sums[j]["return_hit"],
            "risk_hits": sums[j]["volatility_hit"],
            "joint_hits": sums[j]["both_hit"],
            "terminal_mean_nav": last_nav,
            "mean_cumulative_return": last_nav / 100_000 - 1,
            "mean_daily_return": fmean(r["portfolio_return"] for r in vals.values()),
        }
    score["B_minus_B0"] = {f: (score["B"][f] - score["B0"][f]) for f in score["B"]}
    for label in ("B0", "B", "B_minus_B0"):
        for field in ("return", "risk", "joint"):
            score[label][f"{field}_hit_rate_pct"] = 100 * score[label][f"{field}_hits"] / n
    revised_rows = [
        item
        for daily in event_days.values()
        for item in daily
        if item["type"] == "numeric_revision"
    ]
    pending = {}
    if len(days) < len(returns):
        pending["incomplete_month_bounds_for_B"] = month_bounds(
            orders[1], sorted(returns), cash, market, stock_universe, profiles
        )
    return {
        "B_report": str(bpath),
        "market_sessions": len(days),
        "first_session": days[0],
        "last_session": days[-1],
        "complete_month": len(days) == 22,
        "pairs": n,
        "score_validation": (
            "All paired daily returns, realized ranges, return/risk/joint hits "
            "and consecutive NAVs reconstructed."
        ),
        "first_revision_visible_to_either_arm": first_observed,
        "first_executed_target_difference": first_target,
        "first_filled_weight_difference": first_fill,
        "first_visible_prior_batch_state_difference": first_batch_state,
        "scores": score,
        "outcome_flips": dict(outcomes),
        **pending,
        "numeric_revision_stock_days": len(revised_rows),
        "numeric_revision_stock_days_read_by_either_arm": sum(
            bool(item["B0_batches_viewing"] or item["B_batches_viewing"]) for item in revised_rows
        ),
        "outcome_flips_by_comparison_context": {k: dict(v) for k, v in context_flips.items()},
        "different_fills_by_comparison_context": dict(context_counts),
        "revisions": event_days,
        "days_with_changed_actions_or_outcomes": differences,
    }


def build(directory, bar_path, forecast_path):
    with bar_path.open("rb") as stream:
        bar_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    bars = pl.read_parquet(
        bar_path, columns=["session", "symbol", "high", "low", "close"]
    ).with_columns(pl.col("session").cast(pl.String), pl.col("symbol").str.replace_all(r"\.", "-"))
    bench = (
        bars.filter(pl.col("symbol") == "^GSPC")
        .sort("session")
        .with_columns((pl.col("close") / pl.col("close").shift(1) - 1).alias("ret"))
        .filter(pl.col("session").str.starts_with("2026-10-"))
    )
    dates = bench["session"].to_list()
    if len(dates) != 22 or dates[0] != "2026-10-01":
        raise ValueError("Incomplete October benchmark")
    market = {
        (r["session"], r["symbol"]): (r["high"] - r["low"]) / r["low"]
        for r in bars.filter(
            pl.col("session").is_in(dates) & pl.col("low").gt(0) & pl.col("high").is_not_null()
        ).to_dicts()
    }
    returns = dict(bench.select("session", "ret").iter_rows())
    universe = pool_symbols()
    aliases = {v: k for k, v in company_aliases(sorted(universe)).items()}
    base = load_panel(directory / "forecast_inputs/b0.csv", "B0", dates, universe)
    result = {
        "final_forecast_source": str(forecast_path),
        "portfolio_price_sha256": bar_hash,
        "interpretation": (
            "The model sees ten accounts together. Exposure means at least one arm showed "
            "a changed value or rank in a follow-up model request. Differences under changed "
            "prior accounts can reflect earlier decisions. Differing model inputs retain "
            "sampling variability. Simultaneously visible revisions cannot be isolated by stock "
            "in a single comparison."
        ),
        "available": {},
        "pending": [],
    }
    for cash in ("free", "cap20"):
        path, days = latest(directory, cash, dates)
        if path is None:
            result["pending"].append(cash)
            continue
        final = load_panel(forecast_path, "B", days, universe)
        result["available"][cash] = compare_path(
            path,
            directory / f"B0_{cash}.json",
            days,
            cash,
            base,
            final,
            market,
            returns,
            aliases,
            bar_hash,
        )
    return result


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--directory", type=Path, default=DIRECTORY)
    args.add_argument("--portfolio-bars", type=Path)
    args.add_argument("--forecasts", type=Path)
    args.add_argument("--output", type=Path)
    opts = args.parse_args()
    r = build(
        opts.directory,
        opts.portfolio_bars or opts.directory / "rosina_prices_retry.parquet",
        opts.forecasts or opts.directory / "forecast_inputs/rebuilt_forecasts.csv",
    )
    if not r["available"]:
        args.exit(1, "Awaiting the first scored, consecutive B prefix.\n")
    output = opts.output or opts.directory / "research_effect.json"
    atomic_json(output, r, indent=2)
    print("Verified", [(c, v["pairs"], v["last_session"]) for c, v in r["available"].items()])


if __name__ == "__main__":
    main()
