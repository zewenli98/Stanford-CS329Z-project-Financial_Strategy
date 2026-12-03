"""One-session alternatives branching from an executed A or B account."""

import math
from collections import Counter
from statistics import mean

from financial_strategy.portfolio.paired import PAIRED_ARMS, execute_open, summary

PLANS = ("hold", "half", "model")
FLIPS = ("within_to_over", "over_to_within")
OUTCOME_FIELDS = (
    "portfolio_return",
    "portfolio_range",
    "return_gap",
    "range_gap",
    "return_hit",
    "volatility_hit",
    "both_hit",
    "turnover_one_way",
    "cash_weight",
    "closing_nav",
    "traded_dollars",
    "cost_sensitivity",
)


def plan_alternatives(
    current, proposal, daily_returns, daily_ranges, index_history, user, max_names, max_weight
):
    """Freeze targets and preference from previous-close weights and arm-visible data."""
    targets = {"hold": None, "half": None, "model": proposal}
    if proposal is not None:
        targets["half"] = {
            s: (current.get(s, 0.0) + proposal.get(s, 0.0)) / 2
            for s in sorted(current.keys() | proposal.keys())
        }
    ref_return = index_history[0] + user["excess_return"]
    ref_range = max(0.0, index_history[1] + user["extra_volatility"])
    plans = {}
    preferences = {}
    for name, target in targets.items():
        weights = current if target is None else target
        cash = max(0.0, 1 - sum(weights.values()))
        turnover = (
            abs(cash - (1 - sum(current.values())))
            + sum(
                abs(weights.get(s, 0) - current.get(s, 0)) for s in weights.keys() | current.keys()
            )
        ) / 2
        issues = []
        if target is not None:
            if len(weights) > max_names:
                issues.append("too_many_positions")
            if any(w > max_weight + 1e-12 for w in weights.values()):
                issues.append("over_position_cap")
        estimate = None
        if all(s in daily_returns and s in daily_ranges for s in weights):
            ret = sum(w * daily_returns[s] for s, w in weights.items())
            risk = sum(w * daily_ranges[s] for s, w in weights.items())
            if math.isfinite(ret) and math.isfinite(risk):
                return_gap, range_gap = ret - ref_return, ref_range - risk
                estimate = dict(
                    portfolio_return=ret,
                    portfolio_range=risk,
                    return_gap=return_gap,
                    range_gap=range_gap,
                )
                if not issues:
                    deficits = [max(0, -g) for g in (return_gap, range_gap)]
                    preferences[name] = (
                        sum(d > 1e-12 for d in deficits),
                        round(sum(deficits), 12),
                        round(turnover, 12),
                    )
        plans[name] = dict(
            target_weights=target,
            constraint_issues=issues,
            estimated_turnover=turnover,
            estimate=estimate,
        )
    # Stable ties follow PLANS order. Abstain if any eligible alternative lacks inputs.
    complete = len(preferences) == sum(not p["constraint_issues"] for p in plans.values())
    preferred = min(preferences, key=preferences.get) if complete and preferences else None
    return dict(
        previous_weights=current,
        estimated_return_target=ref_return,
        estimated_range_cap=ref_range,
        preferred_before_session=preferred,
        plans=plans,
    )


def _status(risk, cap):
    return "within" if risk <= cap + 1e-12 else "over"


def range_revision_impact(weights, baseline, forecast, cap, realized_cap=None):
    """Compare the same premarket weights and cap against two published risk vectors.

    cap is the premarket estimate (recent index range plus the user's allowance).
    realized_cap, when given, is the cap the user is graded on after the close; it
    shows whether the revision moved this plan across the user's actual limit.
    """
    contributions = {}
    missing = []
    for symbol, weight in sorted(weights.items()):
        if weight == 0:
            continue
        base, final = baseline.get(symbol), forecast.get(symbol)
        if any(v is None or not math.isfinite(v) or v < 0 for v in (base, final)):
            missing.append(symbol)
            continue
        contributions[symbol] = {
            "weight": weight,
            "baseline_range": base,
            "final_range": final,
            "weighted_delta": weight * (final - base),
        }
    result = dict(
        cap=cap,
        contributions=contributions,
        missing_symbols=missing,
        baseline_risk=None,
        final_risk=None,
        risk_delta=None,
        largest_symbols=[],
        baseline_within_cap=None,
        final_within_cap=None,
        transition="unavailable",
        realized_cap=realized_cap,
        realized_cap_transition="unavailable",
    )
    if missing:
        return result
    before = math.fsum(x["weight"] * x["baseline_range"] for x in contributions.values())
    after = math.fsum(x["weight"] * x["final_range"] for x in contributions.values())
    largest = max((abs(x["weighted_delta"]) for x in contributions.values()), default=0)
    before_hit = bool(before <= cap + 1e-12)
    after_hit = bool(after <= cap + 1e-12)
    for contribution in contributions.values():
        without_stock = after - contribution["weighted_delta"]
        without_stock_within_cap = bool(without_stock <= cap + 1e-12)
        contribution["reverting_revision_flips_status"] = without_stock_within_cap != after_hit
    names = [
        s
        for s, x in contributions.items()
        if largest > 0.0
        and math.isclose(abs(x["weighted_delta"]), largest, rel_tol=1e-12, abs_tol=0.0)
    ]
    return dict(
        result,
        baseline_risk=before,
        final_risk=after,
        risk_delta=after - before,
        largest_symbols=names,
        baseline_within_cap=before_hit,
        final_within_cap=after_hit,
        transition=_status(before, cap) + "_to_" + _status(after, cap),
        realized_cap_transition=(
            "unavailable"
            if realized_cap is None
            else _status(before, realized_cap) + "_to_" + _status(after, realized_cap)
        ),
    )


def score_alternatives(
    comparison, before, actual, previous, fill, close, ranges, index_return, index_range, user
):
    """Attach outcomes to frozen plans. Never return an account for tomorrow."""
    for name, plan in comparison["plans"].items():
        if name == "model":
            result = actual
        else:
            # The actual book can sell a stock whose target-day range is unavailable.
            held = before["shares"] if plan["target_weights"] is None else plan["target_weights"]
            missing = sorted(s for s in held if not math.isfinite(ranges.get(s, math.nan)))
            if missing:
                plan.update(outcome=None, missing_realized_range=missing)
                continue
            _, _, result = execute_open(
                before,
                plan["target_weights"],
                previous,
                fill,
                close,
                ranges,
                index_return,
                index_range,
                user,
            )
        plan["outcome"] = {field: result[field] for field in OUTCOME_FIELDS}
    return comparison


def alternative_summary(rows):
    report = {}
    for arm in PAIRED_ARMS:
        arm_rows = [r for r in rows if r["strategy"] == arm]
        if not arm_rows:
            continue
        recorded = [r["alternatives"] for r in arm_rows if "alternatives" in r]
        matched = [
            r
            for r in recorded
            if all(
                not p["constraint_issues"] and p["outcome"] is not None for p in r["plans"].values()
            )
        ]
        rates = {}
        for name in PLANS:
            outcomes = [r["plans"][name]["outcome"] for r in matched]
            rates[name] = summary(outcomes) if outcomes else None
        report[arm] = dict(
            total_account_days=len(arm_rows),
            recorded=len(recorded),
            matched=len(matched),
            excluded_by_constraints=sum(
                any(p["constraint_issues"] for p in r["plans"].values()) for r in recorded
            ),
            missing_outcomes=sum(
                any(p["outcome"] is None for p in r["plans"].values()) for r in recorded
            ),
            by_plan=rates,
            premarket_choices=dict(
                Counter(r["preferred_before_session"] or "unavailable" for r in recorded)
            ),
        )
        # Counts describe forecasted cap crossings on eligible fixed-weight plans.
        # Old checkpoint rows have no diagnostic; keep them out of the denominator.
        crossings = {}
        for name in PLANS:
            plans = (row["plans"][name] for row in recorded)
            counts = Counter(
                p["range_revision_impact"]["transition"]
                for p in plans
                if "range_revision_impact" in p and not p["constraint_issues"]
            )
            if counts:
                crossings[name] = dict(counts)
        if crossings:
            report[arm]["range_revision_transitions"] = crossings
        # Same counts against the cap the user was graded on, and which stock's revision
        # was largest on plans whose status flipped.
        realized, movers = {}, {}
        for name in PLANS:
            impacts = [
                row["plans"][name]["range_revision_impact"]
                for row in recorded
                if "range_revision_impact" in row["plans"][name]
                and not row["plans"][name]["constraint_issues"]
            ]
            counts = Counter(
                i.get("realized_cap_transition", "unavailable") for i in impacts
            )
            if counts.keys() - {"unavailable"}:
                realized[name] = dict(counts)
            flipped = Counter(
                symbol
                for i in impacts
                if i["transition"] in FLIPS or i.get("realized_cap_transition") in FLIPS
                for symbol in i.get("largest_symbols", [])
            )
            largest = Counter(s for i in impacts for s in i.get("largest_symbols", []))
            if largest:
                movers[name] = dict(
                    most_often_largest=largest.most_common(5),
                    largest_on_flipped_plans=flipped.most_common(5),
                )
        if realized:
            report[arm]["realized_cap_transitions"] = realized
        if movers:
            report[arm]["largest_revision_symbols"] = movers
        # Cost sensitivity on the same matched account-days as by_plan.
        report[arm]["cost_by_plan"] = {
            name: {
                bp: mean(
                    r["plans"][name]["outcome"]["cost_sensitivity"][bp]["both_hit"]
                    for r in matched
                )
                for bp in ("0", "5", "10")
            }
            for name in PLANS
            if matched and all("cost_sensitivity" in r["plans"][name]["outcome"] for r in matched)
        }
        # Hold vs model remains informative even on complete stock replacements.
        pairs = [
            (r["plans"]["hold"]["outcome"], r["plans"]["model"]["outcome"])
            for r in recorded
            if r["plans"]["hold"]["outcome"] is not None
        ]
        report[arm]["model_minus_hold"] = {
            "pairs": len(pairs),
            "joint_hit_delta": mean(int(m["both_hit"]) - int(h["both_hit"]) for h, m in pairs)
            if pairs
            else None,
        }
    return report


def alternative_table(report):
    lines = ["One-day alternatives (same eligible account-days within each arm)"]
    for arm, data in report.items():
        lines.append(
            f"{arm}: matched {data['matched']}, "
            f"recorded {data['recorded']}/{data['total_account_days']}"
        )
        for name, row in data["by_plan"].items():
            if row:
                lines.append(
                    f"  {name:5}  both {row['joint_hit_rate']:.1%}  "
                    f"return {row['return_hit_rate']:.1%}  range {row['range_hit_rate']:.1%}"
                )
        for name, counts in data.get("range_revision_transitions", {}).items():
            lines.append(
                f"  {name:5}  predicted cap: within->over {counts.get('within_to_over', 0)}, "
                f"over->within {counts.get('over_to_within', 0)} "
                f"of {sum(counts.values()) - counts.get('unavailable', 0)} comparable plans"
            )
        for name, counts in data.get("realized_cap_transitions", {}).items():
            lines.append(
                f"  {name:5}  graded cap:    within->over {counts.get('within_to_over', 0)}, "
                f"over->within {counts.get('over_to_within', 0)}"
            )
        for name, row in data.get("largest_revision_symbols", {}).items():
            if row["largest_on_flipped_plans"]:
                top = ", ".join(f"{s} x{n}" for s, n in row["largest_on_flipped_plans"][:3])
                lines.append(f"  {name:5}  largest revision on flipped plans: {top}")
        for name, rates in data.get("cost_by_plan", {}).items():
            lines.append(
                f"  {name:5}  both after cost: "
                + ", ".join(f"{bp}bp {rate:.1%}" for bp, rate in rates.items())
            )
        pair = data["model_minus_hold"]
        if pair["pairs"]:
            lines.append(
                f"  model - hold (all {pair['pairs']} pairs): "
                f"{100 * pair['joint_hit_delta']:+.1f} pp"
            )
    return "\n".join(lines)
