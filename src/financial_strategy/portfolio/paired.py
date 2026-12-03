"""Execution and scoring shared by every portfolio strategy.

LLM arms, all managed by the same portfolio model from identical starting accounts:

- ``llm_with_range`` (B): history plus the research forecast and its rank.
- ``llm_baseline_range`` (B0): history plus the 20-session baseline range shown in the
  same columns. B minus B0 isolates what the research adds beyond an extra range column.
- ``llm_history_only`` (A): history only.
- ``llm_history_repeat`` (A'): an independent second copy of A. A' minus A is the
  run-to-run noise of the model, the floor any other difference has to clear.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from statistics import mean, median

from scipy.stats import spearmanr

LLM_ARMS = ("llm_with_range", "llm_baseline_range", "llm_history_only", "llm_history_repeat")
RULE_ARMS = ("cash", "buy_hold", "historical_screen")
ARMS = (*LLM_ARMS, *RULE_ARMS)
# A and B, the paired arms every report compares; buy_hold is the no-trade reference.
PAIRED_ARMS = ("llm_history_only", "llm_with_range")
DEFAULT_ARMS = (*PAIRED_ARMS, "buy_hold")
# (name, treatment, control). Each contrast is reported only when both arms ran.
CONTRASTS = (
    ("research_vs_history", "llm_with_range", "llm_history_only"),
    ("research_vs_baseline_signal", "llm_with_range", "llm_baseline_range"),
    ("baseline_signal_vs_history", "llm_baseline_range", "llm_history_only"),
    ("history_repeat_vs_history", "llm_history_repeat", "llm_history_only"),
)


def execute_open(
    state, weights, previous, opens, closes, ranges, index_return, index_range, user
):
    """None holds shares unchanged. All other orders are precommitted target weights."""
    old = state["shares"]
    for symbol in set(old) | set(weights or {}):
        for price in (previous[symbol], opens[symbol], closes[symbol]):
            if not math.isfinite(price) or price <= 0:
                raise ValueError(f"Missing valuation or execution price for {symbol}")
    start = state["cash"] + sum(q * previous[s] for s, q in old.items())
    nav = state["cash"] + sum(q * opens[s] for s, q in old.items())
    if weights is None:
        shares, cash = dict(old), state["cash"]
    else:
        shares = {s: w * nav / opens[s] for s, w in weights.items() if w > 0}
        cash = nav * max(0.0, 1.0 - sum(weights.values()))
    filled = {s: q * opens[s] / nav for s, q in shares.items()}
    if any(not math.isfinite(ranges[s]) for s in filled):
        raise ValueError("Missing realized range for held stock")
    end = cash + sum(q * closes[s] for s, q in shares.items())
    trades = {
        s: shares.get(s, 0.0) - old.get(s, 0.0)
        for s in sorted(shares.keys() | old.keys())
    }
    turnover = (
        sum(abs(q) * opens[s] for s, q in trades.items()) + abs(cash - state["cash"])
    ) / (2 * nav)
    ret = end / start - 1.0
    width = sum(w * ranges[s] for s, w in filled.items())
    cap = max(0.0, index_range + user["extra_volatility"])
    record = dict(
        starting_nav=start,
        execution_nav=nav,
        closing_nav=end,
        overnight_pnl=nav - start,
        intraday_pnl=end - nav,
        cash_weight=cash / nav,
        cash_dollars=cash,
        trades_shares=trades,
        closing_weights={s: q * closes[s] / end for s, q in shares.items()},
        turnover_one_way=turnover,
        portfolio_return=ret,
        portfolio_range=width,
        excess_return=ret - index_return,
        index_return=index_return,
        index_range=index_range,
        daily_excess_target=user["excess_return"],
        volatility_cap=cap,
        return_hit=bool(ret - index_return >= user["excess_return"]),
        volatility_hit=bool(width <= cap + 1e-12),
    )
    record["both_hit"] = record["return_hit"] and record["volatility_hit"]
    # Distance to the user's goals. Positive means the goal was met with room to spare.
    record["return_gap"] = record["excess_return"] - user["excess_return"]
    record["range_gap"] = cap - width
    # Record only: what the day would look like after paying a cost on every stock
    # bought or sold. Cash moves are free. The account itself still trades cost-free.
    traded = math.fsum(abs(q) * opens[s] for s, q in trades.items())
    record["traded_dollars"] = traded
    record["cost_sensitivity"] = cost_sensitivity(record, traded, start, end, user)
    return {"shares": shares, "cash": cash}, filled, record


COST_BPS = (0, 5, 10)


def cost_sensitivity(record, traded, start, end, user):
    out = {}
    for bp in COST_BPS:
        ret = (end - traded * bp / 10_000) / start - 1.0
        excess = ret - record["index_return"]
        return_hit = bool(excess >= user["excess_return"])
        out[str(bp)] = dict(
            cost_dollars=traded * bp / 10_000,
            portfolio_return=ret,
            return_gap=excess - user["excess_return"],
            return_hit=return_hit,
            both_hit=return_hit and record["volatility_hit"],
        )
    return out


def cost_summary(rows):
    """Joint hit and return under 0/5/10 bp on traded stock dollars, per arm and B-A."""
    report = {}
    arms = sorted({r["strategy"] for r in rows if "cost_sensitivity" in r})
    for arm in arms:
        arm_rows = [r for r in rows if r["strategy"] == arm and "cost_sensitivity" in r]
        report[arm] = {
            bp: dict(
                account_days=len(arm_rows),
                joint_hit_rate=mean(r["cost_sensitivity"][bp]["both_hit"] for r in arm_rows),
                return_hit_rate=mean(r["cost_sensitivity"][bp]["return_hit"] for r in arm_rows),
                mean_return=mean(r["cost_sensitivity"][bp]["portfolio_return"] for r in arm_rows),
                mean_cost_dollars=mean(r["cost_sensitivity"][bp]["cost_dollars"] for r in arm_rows),
            )
            for bp in map(str, COST_BPS)
        }
        report[arm]["mean_traded_dollars"] = mean(r["traded_dollars"] for r in arm_rows)
    a, b = PAIRED_ARMS
    if a in report and b in report:
        key = lambda r: (r["session"], r["starting_portfolio_id"], r["user"])  # noqa: E731
        left = {key(r): r for r in rows if r["strategy"] == a and "cost_sensitivity" in r}
        right = {key(r): r for r in rows if r["strategy"] == b and "cost_sensitivity" in r}
        pairs = [(left[k], right[k]) for k in sorted(left.keys() & right.keys())]
        if pairs:
            report["forecast_minus_history"] = {
                bp: dict(
                    pairs=len(pairs),
                    joint_hit_delta=mean(
                        int(y["cost_sensitivity"][bp]["both_hit"])
                        - int(x["cost_sensitivity"][bp]["both_hit"])
                        for x, y in pairs
                    ),
                    return_delta=mean(
                        y["cost_sensitivity"][bp]["portfolio_return"]
                        - x["cost_sensitivity"][bp]["portfolio_return"]
                        for x, y in pairs
                    ),
                )
                for bp in map(str, COST_BPS)
            }
    return report


def cost_table(report):
    lines = ["Trading-cost sensitivity (record only; accounts trade cost-free)"]
    for arm, data in report.items():
        if arm == "forecast_minus_history":
            parts = [
                f"{bp}bp {100 * row['joint_hit_delta']:+.1f} pp" for bp, row in data.items()
            ]
            lines.append("  B - A both goals: " + ", ".join(parts))
            continue
        parts = [
            f"{bp}bp both {data[bp]['joint_hit_rate']:.1%} ret {data[bp]['mean_return']:+.3%}"
            for bp in map(str, COST_BPS)
        ]
        lines.append(f"  {arm}: " + " | ".join(parts))
    return "\n".join(lines)


GAP_FIELDS = ("return_gap", "range_gap")


def summary(rows):
    out = {
        "account_days": len(rows),
        **{
            field: mean(d[source] for d in rows)
            for field, source in (
                ("joint_hit_rate", "both_hit"),
                ("return_hit_rate", "return_hit"),
                ("range_hit_rate", "volatility_hit"),
                ("mean_cash_weight", "cash_weight"),
                ("mean_turnover", "turnover_one_way"),
            )
        },
    }
    for field in GAP_FIELDS:
        values = [d[field] for d in rows if field in d]
        if not values:
            continue
        misses = [-v for v in values if v < 0]
        out[f"mean_{field}"] = mean(values)
        out[f"median_{field}"] = median(values)
        # How far short the account fell on the days it missed this goal.
        out[f"mean_{field}_shortfall_when_missed"] = mean(misses) if misses else 0.0
    return out


def _cluster_interval(by_session, draws, seed):
    """95% interval for the mean of per-session means, resampling whole sessions."""

    sessions = sorted(by_session)
    if len(sessions) < 2:
        return None
    rng = random.Random(seed)
    stats = sorted(
        mean(by_session[rng.choice(sessions)] for _ in sessions) for _ in range(draws)
    )
    return [stats[int(0.025 * draws)], stats[min(draws - 1, int(0.975 * draws))]]


def paired_contrast(signal, control, *, draws=2000, seed=0):
    """Treatment minus control on matching (session, starting portfolio, user) accounts.

    Accounts that share a session share one market, so the interval resamples sessions.
    """

    if signal.keys() != control.keys():
        raise ValueError("Incomplete paired accounts")
    result = {"pairs": len(signal), "sessions": len({k[0] for k in signal})}
    for field in ("both_hit", "return_hit", "volatility_hit"):
        per_session = defaultdict(list)
        for k, a in signal.items():
            per_session[k[0]].append(int(a[field]) - int(control[k][field]))
        session_means = {k: mean(v) for k, v in per_session.items()}
        result[field] = {
            "delta": mean(session_means.values()) if session_means else None,
            "ci95": _cluster_interval(session_means, draws, seed),
        }
    for field in GAP_FIELDS:
        if not all(field in a and field in control[k] for k, a in signal.items()):
            continue
        per_session = defaultdict(list)
        for k, a in signal.items():
            per_session[k[0]].append(a[field] - control[k][field])
        session_means = {k: mean(v) for k, v in per_session.items()}
        result[field] = {
            "delta": mean(session_means.values()) if session_means else None,
            "ci95": _cluster_interval(session_means, draws, seed),
        }
    sessions = defaultdict(list)
    risk = defaultdict(list)
    for k, a in signal.items():
        difference = int(a["both_hit"]) - int(control[k]["both_hit"])
        sessions[k[0]].append(difference)
        risk[a["risk_spread"]].append(difference)
    result["joint_delta_by_session"] = {k: mean(v) for k, v in sorted(sessions.items())}
    result["joint_delta_by_risk_spread"] = {str(k): mean(v) for k, v in sorted(risk.items())}
    first = min(sessions) if sessions else None
    # On the first session every arm starts from the same shares, so this is the
    # cleanest one-step comparison. Later sessions also carry earlier decisions.
    result["first_session_joint_delta"] = mean(sessions[first]) if first else None
    return result


def comparison(rows, *, draws=2000, seed=0):
    groups = defaultdict(list)
    for row in rows:
        groups[row["strategy"]].append(row)

    def paired(values):
        keyed = {(v["session"], v["starting_portfolio_id"], v["user"]): v for v in values}
        if len(keyed) != len(values):
            raise ValueError("Duplicate paired accounts")
        return keyed

    keyed = {arm: paired(group) for arm, group in groups.items()}
    contrasts = {
        name: paired_contrast(keyed[treated], keyed[control], draws=draws, seed=seed)
        for name, treated, control in CONTRASTS
        if treated in keyed and control in keyed
    }
    out = {
        "strategies": {arm: summary(group) for arm, group in groups.items()},
        "contrasts": contrasts,
    }
    by_group = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if "user_group" in row:
            by_group[row["user_group"]][row["strategy"]].append(row)
    if by_group:
        out["strategies_by_user_group"] = {
            group: {arm: summary(values) for arm, values in arms.items()}
            for group, arms in sorted(by_group.items())
        }
        if main := contrasts.get("research_vs_history"):
            main["joint_delta_by_user_group"] = {
                group: mean(
                    int(a["both_hit"]) - int(keyed["llm_history_only"][k]["both_hit"])
                    for k, a in keyed["llm_with_range"].items()
                    if a.get("user_group") == group
                )
                for group in sorted(by_group)
            }
    main = contrasts.get("research_vs_history")
    if main:
        out["paired_joint_hit_delta"] = main["both_hit"]["delta"]
        out["delta_by_session"] = main["joint_delta_by_session"]
        out["delta_by_risk_spread"] = main["joint_delta_by_risk_spread"]
    return out


def forecast_scores(predicted, baseline, realized):
    names = sorted(
        s
        for s in predicted.keys() & baseline.keys() & realized.keys()
        if all(math.isfinite(x[s]) for x in (predicted, baseline, realized))
    )
    result = {"stocks": len(names)}
    for name, estimates in (("research", predicted), ("history", baseline)):
        vals = [estimates[s] for s in names]
        actual = [realized[s] for s in names]
        rho = (
            float(spearmanr(vals, actual).statistic)
            if len(set(vals)) > 1 and len(set(actual)) > 1
            else None
        )
        result[name] = {
            "mae": mean(abs(x - y) for x, y in zip(vals, actual, strict=True)) if names else None,
            "spearman": rho,
        }
    return result


def skill_summary(days):
    count = sum(d["stocks"] for d in days.values())
    if not count:
        return {"stock_days": 0, "sessions": 0}
    out = {"stock_days": count, "sessions": len(days)}
    for model in ("history", "research"):
        rhos = [
            day[model]["spearman"]
            for day in days.values()
            if day[model]["spearman"] is not None
        ]
        out[model] = {
            "mae": sum(
                day[model]["mae"] * day["stocks"]
                for day in days.values()
                if day["stocks"]
            )
            / count,
            "mean_daily_spearman": mean(rhos) if rhos else None,
        }
    return out


def headline(strategy_comparison: dict, forecast_skill: dict | None = None) -> dict:
    """The report's first section: did users get what they asked for?

    User goals come first. Forecast accuracy is an intermediate step and is reported
    separately, because a more accurate range only matters if it helps users.
    """

    keys = (
        "joint_hit_rate",
        "return_hit_rate",
        "range_hit_rate",
        "mean_return_gap",
        "mean_return_gap_shortfall_when_missed",
        "mean_range_gap",
        "mean_range_gap_shortfall_when_missed",
    )
    out = {
        "user_goals": {
            arm: {k: stats[k] for k in ("account_days", *keys) if k in stats}
            for arm, stats in strategy_comparison["strategies"].items()
        }
    }
    groups = strategy_comparison.get("strategies_by_user_group")
    if groups:
        out["user_goals_by_group"] = {
            group: {
                arm: {k: stats[k] for k in ("account_days", *keys) if k in stats}
                for arm, stats in arms.items()
            }
            for group, arms in groups.items()
        }
    main = strategy_comparison["contrasts"].get("research_vs_history")
    if main:
        out["forecast_vs_no_forecast"] = {
            "meaning": "llm_with_range minus llm_history_only on matching accounts",
            **{
                k: main[k]
                for k in ("both_hit", "return_hit", "volatility_hit", *GAP_FIELDS)
                if k in main
            },
        }
    if forecast_skill is not None:
        out["intermediate_forecast_accuracy"] = forecast_skill
    return out


def goal_table(comparison_result):
    """Terminal view of the same paired estimates saved in the report."""
    contrast = comparison_result["contrasts"].get("research_vs_history")
    if contrast is None:
        return "A/B comparison requires llm_history_only (A) and llm_with_range (B)."
    control, signal = (comparison_result["strategies"][arm] for arm in PAIRED_ARMS)
    lines = [
        f"Matched account-days: {contrast['pairs']} across {contrast['sessions']} sessions",
        f"{'Goal':<16} {'A history':>12} {'B +forecast':>12} {'Paired B-A':>12}",
    ]
    for label, rate, hit in (
        ("Both goals", "joint_hit_rate", "both_hit"),
        ("Return target", "return_hit_rate", "return_hit"),
        ("Range cap", "range_hit_rate", "volatility_hit"),
    ):
        delta_pp = 100 * contrast[hit]["delta"]
        lines.append(f"{label:<16} {control[rate]:>12.1%} {signal[rate]:>12.1%} {delta_pp:>+9.1f} pp")
    return "\n".join(lines)
