"""Choose an expanded low-range portfolio menu on 2024–25, then evaluate its frozen selector."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import polars as pl
from october_portfolio_study import atomic_json
from scipy.special import expit
from study_risk80_scenarios import RUNS, SPREADS, USERS, load_inputs, replay

OUT = RUNS / "risk80/menu_coverage"
LAYOUTS = ((8, 4), (12, 4), (12, 8))
PICKERS = ("forecast", "history", "scaled", "matching_regime", "tail_loss")
ALLOWANCES = np.asarray(SPREADS)
MULTIPLICITY = np.asarray([sum(u["extra_volatility"] == s for u in USERS) for s in SPREADS])


def hist_widths(values, ids):
    return 0.8 * values[:, ids].mean(axis=1)


def layout_name(layout):
    return f"top{layout[0]}_add{layout[1]}"


def proposals(history, close_history, today_har, layout):
    """Inputs stop at yesterday's close, except the same-day pre-open HAR estimate."""
    if history.shape[0] != 121 or close_history.shape[0] != 61:
        raise ValueError("Expected 121 completed sessions and 61 completed closes")
    stocks = history[1:, :-1]
    benchmark = history[1:, -1]
    eligible = (
        np.isfinite(stocks[-60:]).all(axis=0)
        & np.isfinite(close_history).all(axis=0)
        & np.isfinite(today_har)
        & (today_har > 0)
    )
    robust = 0.5 * (
        np.median(stocks[-20:], axis=0) + np.sort(stocks[-60:], axis=0)[6:-6].mean(axis=0)
    )

    # Preserve the historical three options before adding portfolios.
    def order(values):
        return np.argsort(np.where(eligible, values, np.inf), kind="stable")

    old = [
        tuple(sorted(order(robust)[:2])),
        tuple(sorted(order(today_har)[:2])),
        tuple(sorted(order(today_har)[:5])),
    ]
    with np.errstate(invalid="ignore"):
        long_mean = np.mean(stocks, axis=0)
        forecast = (robust * np.maximum(today_har, 1e-8) * long_mean) ** (1 / 3)
    full_history = eligible & np.isfinite(forecast) & np.isfinite(stocks).all(axis=0)
    if not all(full_history[k] for ids in old for k in ids):
        # Original options remain offered for newly eligible names. Impute missing older
        # scenarios with each ticker's own preceding 60-session mean, available today.
        fill = np.nanmean(stocks[-60:, eligible], axis=0)
        stocks = stocks.copy()
        stocks[:, eligible] = np.where(np.isfinite(stocks[:, eligible]), stocks[:, eligible], fill)
        long_mean = np.mean(stocks, axis=0)
        forecast = (robust * np.maximum(today_har, 1e-8) * long_mean) ** (1 / 3)
    n, extras = layout
    names = np.argsort(np.where(full_history, forecast, np.inf), kind="stable")[:n]
    if len(names) != n or not full_history[names].all():
        raise ValueError("Incomplete set of low-risk equities")
    all_pairs = [tuple(sorted(ids)) for ids in combinations(names, 2)]
    # Predict today's stock levels, preserving historical cross-stock and stock/index shocks.
    rebased = stocks * (forecast / np.maximum(long_mean, 1e-8))
    scenario_index = benchmark * np.clip(np.mean(benchmark[-20:]) / np.mean(benchmark), 0.5, 2.0)
    menus = list(dict.fromkeys(old))
    options = [p for p in all_pairs if p not in menus]
    sims = np.column_stack([hist_widths(rebased, ids) for ids in options])
    floor = np.min([hist_widths(rebased, ids) for ids in menus], axis=0)
    # Greedy additions reduce the width of the best already-offered option in historical
    # joint scenarios. Reward reductions near the seven profile thresholds more strongly.
    for _ in range(extras):
        nearest_cutoff = np.min(abs(floor[:, None] - scenario_index[:, None] - ALLOWANCES), axis=1)
        important = 0.25 + np.exp(-nearest_cutoff / 0.003)
        improvements = np.maximum(0.0, floor[:, None] - sims)
        benefit = np.mean(important[:, None] * improvements, axis=0)
        k = int(np.argmax(benefit))
        menus.append(options.pop(k))
        floor = np.minimum(floor, sims[:, k])
        sims = np.delete(sims, k, axis=1)
    raw = np.column_stack([hist_widths(stocks, ids) for ids in menus])
    sim = np.column_stack([hist_widths(rebased, ids) for ids in menus])
    gap = sim[:, :, None] - np.maximum(0.0, scenario_index[:, None] + ALLOWANCES)[:, None, :]
    raw_gap = raw[:, :, None] - np.maximum(0.0, benchmark[:, None] + ALLOWANCES)[:, None, :]
    level = hist_widths(forecast[None, :], menus[0]).item()
    estimates = np.array(
        [level] + [hist_widths(forecast[None, :], ids).item() for ids in menus[1:]]
    )
    recency = 0.5 ** (np.arange(119, -1, -1) / 60)
    prior_index = history[:-1, -1]
    similarity = np.exp(
        -np.abs(np.log(np.maximum(prior_index, 1e-5) / max(benchmark[-1], 1e-5))) / 0.5
    )
    smooth_hits = expit(-gap / 0.0015)

    def expected(a, w):
        return np.average(a, weights=w, axis=0)

    penalty = estimates[:, None]
    choices = {
        "forecast": np.full(len(SPREADS), int(np.argmin(estimates))),
        "history": (expected(expit(-raw_gap / 0.0015), recency) - penalty).argmax(axis=0),
        "scaled": (expected(smooth_hits, recency) - penalty).argmax(axis=0),
        "matching_regime": (expected(smooth_hits, recency * similarity) - penalty).argmax(axis=0),
        "tail_loss": (expected(np.maximum(gap, 0.0), recency * similarity) + 0.15 * penalty).argmin(
            axis=0
        ),
    }
    return old, menus, choices


def score(menus, realized):
    widths = np.array([0.8 * np.mean(realized[list(ids)]) for ids in menus])
    flags = widths[:, None] <= np.maximum(0.0, realized[-1] + ALLOWANCES) + 1e-12
    return widths, flags


def evaluate(dates, symbols, prices, fills, ranges, predicted, mask, layouts, locked=None):
    totals = {}
    menu_rows, native_orders = [], {}
    for layout in layouts:
        key = layout_name(layout)
        totals[key] = Counter()
        for i in mask:
            old, menu, choices = proposals(
                ranges[i - 121 : i], prices[i - 61 : i, :-1], predicted[i], layout
            )
            # The ex-ante menu and all selector indices are now fixed. Pass realized
            # values downstream for scoring only.
            w, flags = score(menu, ranges[i])
            _, core_flags = score(old, ranges[i])
            cap = totals[key]
            cap["oracle"] += int(flags.any(axis=0) @ MULTIPLICITY)
            cap["core_oracle"] += int(core_flags.any(axis=0) @ MULTIPLICITY)
            for name, ix in choices.items():
                cap[name] += int(flags[ix, np.arange(len(ix))] @ MULTIPLICITY)
            if locked:
                selected = choices[locked["selector"]]
                native_orders[i] = {
                    "selected": {s: menu[k] for s, k in zip(SPREADS, selected, strict=True)}
                }
                menu_rows.append(
                    {
                        "session": str(dates[i]),
                        "menu": [[symbols[k] for k in ids] for ids in menu],
                        "selector_menu_index_by_allowance": dict(
                            zip(map(str, SPREADS), map(int, selected), strict=True)
                        ),
                        "hindsight_lowest_width_index": int(w.argmin()),
                        "three_menu_risk_hits": int(core_flags.any(axis=0) @ MULTIPLICITY),
                        "expanded_menu_risk_hits": int(flags.any(axis=0) @ MULTIPLICITY),
                    }
                )
    if not locked:
        return totals
    rows, seeds = replay(dates, symbols, prices, fills, ranges, native_orders, "selected", mask)
    return totals, menu_rows, rows, seeds


def summarize(rows):
    out = {}
    for name in ("all", "cautious", "aggressive"):
        r = [v for v in rows if name == "all" or v["group"] == name]
        out[name] = {
            "account_days": len(r),
            **{k: int(sum(v[k] for v in r)) for k in ("volatility_hit", "return_hit", "both_hit")},
            "mean_daily_return": float(np.mean([v["portfolio_return"] for v in r])),
        }
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=["develop", "evaluate"])
    args = cli.parse_args()
    dates, symbols, prices, fills, ranges, predicted = load_inputs()
    OUT.mkdir(parents=True, exist_ok=True)
    lock = OUT / "lock.json"
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if args.phase == "develop":
        mask = np.flatnonzero([d.year in (2024, 2025) for d in dates])
        horizon = mask[-1] + 1
        key = panel_digest(prices[:horizon], ranges[:horizon], predicted[:horizon])
        scores = evaluate(
            dates[:horizon],
            symbols,
            prices[:horizon],
            fills[:horizon],
            ranges[:horizon],
            predicted[:horizon],
            mask,
            LAYOUTS,
        )
        layout = max(LAYOUTS, key=lambda v: scores[layout_name(v)]["oracle"])
        selector = max(PICKERS, key=scores[layout_name(layout)].get)
        result = {
            "development_first": str(dates[mask[0]]),
            "development_last": str(dates[mask[-1]]),
            "sessions": len(mask),
            "layout": list(layout),
            "selector": selector,
            "scores": scores,
            "criteria": (
                "Highest 2024-25 attainable menu risk hits, then highest executable "
                "selector risk hits in that menu. Ties use declaration order."
            ),
            "script_sha256": digest,
            "development_numeric_sha256": key,
        }
        if lock.exists() and json.loads(lock.read_bytes()) != result:
            raise ValueError("Conflicting existing development lock")
        atomic_json(lock, result, indent=2)
        print(json.dumps(result))
        return
    locked = json.loads(lock.read_bytes())
    end = max(i for i, d in enumerate(dates) if d.year <= 2025) + 1
    if (
        digest != locked["script_sha256"]
        or panel_digest(prices[:end], ranges[:end], predicted[:end])
        != locked["development_numeric_sha256"]
    ):
        raise ValueError("Evaluation must use the frozen code and development input fingerprint")
    mask = np.flatnonzero([d.year == 2026 and d.month <= 11 for d in dates])
    _, menu, rows, seeds = evaluate(
        dates, symbols, prices, fills, ranges, predicted, mask, [tuple(locked["layout"])], locked
    )
    months = defaultdict(list)
    for r in rows:
        months[str(r["session"])[:7]].append(r)

    def summarize_slice(account, daily):
        return {
            "ex_ante": summarize(account),
            "original_hindsight_hits": sum(x["three_menu_risk_hits"] for x in daily),
            "expanded_hindsight_hits": sum(x["expanded_menu_risk_hits"] for x in daily),
        }

    report = {
        "layout": locked["layout"],
        "selector": locked["selector"],
        "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
        "full": summarize_slice(rows, menu),
        "months": {
            k: summarize_slice(v, [x for x in menu if x["session"].startswith(k)])
            for k, v in months.items()
        },
        "monthly_seed": seeds,
        "scope": (
            "Monthly native restarts, continuous shares within each month, frozen "
            "universe, OHLC4, zero fees, no December. Original-HAR earnings absent "
            "after October in this snapshot."
        ),
    }
    pl.from_dicts(rows).write_parquet(OUT / "account_days.parquet")
    atomic_json(OUT / "daily_menu.json", menu, indent=2)
    atomic_json(OUT / "assessment.json", report, indent=2)
    print(
        json.dumps(
            {
                k: v
                for k, v in [("2026-10", report["months"]["2026-10"]), ("Jan-Nov", report["full"])]
            }
        )
    )


def panel_digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a, dtype="<f8").tobytes())
    return h.hexdigest()


if __name__ == "__main__":
    main()
