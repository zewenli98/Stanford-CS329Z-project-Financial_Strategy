"""Cash-standardized allocation replay and same-state signal ablation, offline."""

import hashlib
import json
import math
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TOL = 1e-12
HITS = ("risk", "return", "joint")


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Changed input: {path.name}")


def blocks_ci(days, sums, counts):
    """Within-month circular blocks of 5 dates, keeping the original month sizes."""
    dates = np.asarray(days)
    months = np.array([str(d)[:7] for d in dates])
    rng = np.random.default_rng(329)
    total = np.zeros(5000)
    n = np.zeros(5000)
    for month in sorted(set(months)):
        idx = np.flatnonzero(months == month)
        length = len(idx)
        starts = rng.integers(length, size=(5000, math.ceil(length / 5)))
        draw = idx[((starts[:, :, None] + np.arange(5)) % length).reshape(5000, -1)[:, :length]]
        total += np.asarray(sums)[draw].sum(axis=1)
        n += np.asarray(counts)[draw].sum(axis=1)
    ok = n > 0
    return np.quantile(total[ok] / n[ok], [0.025, 0.975]).tolist() if ok.any() else None


def score(weights, prices, start_factor, cap, hurdle):
    exposure = sum(weights.values())
    if (
        exposure > 1 + TOL
        or len(weights) > 5
        or any(w < 0 or w > 0.4 + TOL for w in weights.values())
    ):
        raise ValueError("Infeasible portfolio")
    width = sum(w * prices[s].width for s, w in weights.items())
    end_factor = 1 + sum(w * (prices[s].close_vs_fill - 1) for s, w in weights.items())
    ret = start_factor * end_factor - 1
    risk_hit = width <= cap + TOL
    ret_hit = ret >= hurdle
    return {
        "risk": int(risk_hit),
        "return": int(ret_hit),
        "joint": int(risk_hit and ret_hit),
        "realized_range": width,
        "realized_return": ret,
        "cash": max(0, 1 - exposure),
    }


def append_score(rows, session, user, prices, start, cap, hurdle, method, arm, weights):
    rows.append(
        {
            "session": session,
            "user": user,
            "method": method,
            "arm": arm,
            **score(weights, prices, start, cap, hurdle),
        }
    )


def report_contrasts(frame, arms, calendar):
    if frame.duplicated(["session", "user", "arm"]).any():
        raise ValueError("Duplicate portfolio")
    counts = frame.groupby("arm").size()
    if counts.nunique() != 1:
        raise ValueError("Unpaired sample")
    means = (
        frame.groupby("arm")[list(HITS) + ["cash", "realized_range", "realized_return"]]
        .mean()
        .to_dict("index")
    )
    delta = {}
    u = frame.set_index(["session", "user", "arm"])
    for treatment, control in [(arms[1], arms[0]), (arms[2], arms[1]), (arms[2], arms[0])]:
        pair = {}
        for field in HITS:
            pivot = u[field].unstack("arm")
            if pivot.isna().any().any():
                raise ValueError("Missing matched day/profile")
            changes = pivot[treatment] - pivot[control]
            group = changes.groupby(level="session")
            sums = group.sum().reindex(calendar, fill_value=0)
            n = group.size().reindex(calendar, fill_value=0)
            pair[field] = {
                "delta_pp": 100 * changes.mean(),
                "block95_pp": blocks_ci(calendar, 100 * sums, n),
                "gains": int(changes.gt(0).sum()),
                "losses": int(changes.lt(0).sum()),
            }
        delta[f"{treatment}-{control}"] = pair
    return {
        "paired_account_days": int(counts.iloc[0]),
        "sessions": frame.session.nunique(),
        "rates_and_means": means,
        "contrasts": delta,
    }


def forecast_study(frame):
    outputs = {}
    for month, group in [("all", frame), *frame.groupby(frame.session.str[:7])]:
        periods = {}
        calendar = sorted(group.session.unique())
        changed = (group.B - group.B0).abs() > TOL
        for label, sample in (
            ("all", group),
            ("earnings", group[group.earnings]),
            ("revised", group[changed]),
        ):
            if sample.empty:
                continue
            err = sample[["H", "B0", "B"]].sub(sample.label, axis=0).abs() * 100
            result = {
                "stock_days": len(sample),
                "sessions": sample.session.nunique(),
                "mae_pp": err.mean().to_dict(),
                "paired_error_delta": {},
            }
            for a, b in (("B0", "H"), ("B", "B0")):
                diff = err[a] - err[b]
                grouped = diff.groupby(sample.session)
                sums = grouped.sum().reindex(calendar, fill_value=0)
                counts = grouped.size().reindex(calendar, fill_value=0)
                result["paired_error_delta"][f"{a}-{b}"] = {
                    "pp": diff.mean(),
                    "block95_pp": blocks_ci(calendar, sums, counts),
                    "improved": int((diff < -100 * TOL).sum()),
                    "worsened": int((diff > 100 * TOL).sum()),
                }
            periods[label] = result
        outputs[month] = periods
    return outputs


def paired_manager():
    """Rescale independently reset LLM orders. Range alone is invariant to entry P&L."""
    rows = pd.read_csv(HERE / "paired_manager_orders.csv.gz", float_precision="round_trip")
    if (
        rows.duplicated(["session", "user", "signal"]).any()
        or not rows.groupby(["session", "user"]).size().eq(2).all()
    ):
        raise ValueError("Incomplete paired-manager data")
    for i, row in rows.iterrows():
        weights = json.loads(row.stocks)
        exposure = sum(weights.values())
        if exposure < 0.8 - TOL or max(weights.values()) * 0.8 / exposure > 0.4 + TOL:
            raise ValueError("Paired order infeasible at exact 20% cash")
        cap = row.portfolio_range + row.range_gap
        if (
            abs(exposure + row.cash_weight - 1) > TOL
            or (row.portfolio_range <= cap + TOL) != row.volatility_hit
        ):
            raise ValueError("Paired archive failed risk checks")
        rows.loc[i, "exact20_risk"] = int(row.portfolio_range * 0.8 / exposure <= cap + TOL)
    risk = rows.pivot(index=["session", "user"], columns="signal", values="exact20_risk")
    changes = risk.B - risk.B0
    return {
        "paired_account_days": len(risk),
        "rates": risk.mean().to_dict(),
        "gains": int(changes.gt(0).sum()),
        "losses": int(changes.lt(0).sum()),
        "days": risk.groupby("session").mean().to_dict("index"),
        "submission_status": rows.groupby(["signal", "status"])
        .size()
        .unstack(fill_value=0)
        .to_dict("index"),
    }


def main():
    spec = json.loads((HERE / "inputs.json").read_text())
    for name in ("stock_days", "october_orders", "paired_manager_orders"):
        verify(HERE / (name + ".csv.gz"), spec[name + "_sha256"])
    panel = pd.read_csv(HERE / "stock_days.csv.gz", float_precision="round_trip")
    orders = pd.read_csv(HERE / "october_orders.csv.gz", float_precision="round_trip")
    if (
        panel.duplicated(["session", "symbol"]).any()
        or not panel.groupby("session").size().eq(100).all()
    ):
        raise ValueError("Stock panel is incomplete")
    if (
        orders.duplicated(["arm", "session", "user"]).any()
        or not orders.groupby(["session", "user"]).size().eq(3).all()
    ):
        raise ValueError("Incomplete three-arm orders")
    orders["weights"] = orders.stocks.map(json.loads)
    by_key = orders.set_index(["session", "user", "arm"]).to_dict("index")
    all_rows = []
    mixes = []
    archive_hits = (
        orders.groupby("arm")[
            ["volatility_hit", "return_hit", "both_hit", "cash_weight", "submission_fallback"]
        ]
        .mean()
        .to_dict("index")
    )
    exact_exclusions, all_cash = 0, 0
    for day, stocks in panel.groupby("session", sort=True):
        prices = {r.symbol: r for r in stocks.itertuples(index=False)}
        start = np.mean([prices[s].fill_vs_prev for s in spec["starting_baskets"][day[:7]]])
        ir, ix = stocks.index_range.iloc[0], stocks.index_return.iloc[0]
        targets = {}
        for k in (2, 5):
            for signal in ("H", "B0", "B"):
                chosen = tuple(stocks.sort_values([signal, "symbol"]).symbol.iloc[:k])
                targets[k, signal] = {s: 0.8 / k for s in chosen}
                mixes.append(
                    {"session": day, "arm": signal, "names": k, "stocks": "|".join(chosen)}
                )
        for uid, (r, v) in enumerate(
            zip(spec["return_spreads"], spec["risk_spreads"], strict=True), 1
        ):
            cap, hurdle = max(0, ir + v), ix + r

            record = partial(append_score, all_rows, day, uid, prices, start, cap, hurdle)

            for (k, arm), weights in targets.items():
                record(f"lowest_{k}", arm, weights)
            if not day.startswith("2026-10"):
                continue
            arms = {arm: by_key[day, uid, arm] for arm in ("A", "B0", "B")}
            exposures = [sum(o["weights"].values()) for o in arms.values()]
            common = min(0.8, *exposures)
            all_cash += common <= TOL
            exact_possible = True
            for o in arms.values():
                w = o["weights"]
                exact_possible &= bool(w) and 0.8 * max(w.values()) <= 0.4 * sum(w.values()) + TOL
                raw_width = sum(weight * prices[s].width for s, weight in w.items())
                if (
                    abs(raw_width - o["portfolio_range"]) > TOL
                    or abs(sum(w.values()) + o["cash_weight"] - 1) > TOL
                    or (raw_width <= cap + TOL) != o["volatility_hit"]
                ):
                    raise ValueError(f"Archive scoring mismatch {day}/{uid}")
            exact_exclusions += not exact_possible
            for arm, o in arms.items():
                weights = o["weights"]
                exposure = sum(weights.values())
                record("submitted_cash_same_start", arm, weights)
                matched = (
                    {s: w * common / exposure for s, w in weights.items()}
                    if exposure > TOL and common > TOL
                    else {}
                )
                record("common_feasible_cash", arm, matched)
                if exact_possible:
                    record(
                        "exact20_preserve_mix",
                        arm,
                        {s: 0.8 * w / exposure for s, w in weights.items()},
                    )
    scores = pd.DataFrame(all_rows)
    choices = pd.DataFrame(mixes)
    choices.to_csv(HERE / "selected_stocks.csv", index=False, lineterminator="\n")
    score_cols = list(HITS) + ["cash", "realized_range", "realized_return"]
    daily = scores.groupby(["method", "session", "arm"], as_index=False)[score_cols].mean()
    daily["profiles"] = scores.groupby(["method", "session", "arm"], sort=True).size().to_numpy()
    daily.to_csv(HERE / "daily.csv", index=False, lineterminator="\n")
    results = {
        "scope": "August–October 2026 archived forecasts and October archived submitted mixes",
        "new_paid_usd": 0,
        "october_archived_paths": archive_hits,
        "same_start_manager_exact20": paired_manager(),
        "forecast_error": forecast_study(panel),
        "portfolio": {},
        "matched_cash_diagnostics": {
            "october_pairs": len(orders) // 3,
            "any_arm_all_cash": int(all_cash),
            "infeasible_exact20_at_observed_mix": int(exact_exclusions),
        },
    }
    for method, group in scores.groupby("method"):
        deterministic = method.startswith("lowest_")
        arms = ["H" if deterministic else "A", "B0", "B"]
        eligible = panel if deterministic else panel[panel.session.str.startswith("2026-10")]
        all_days = sorted(eligible.session.unique())
        results["portfolio"][method] = {"all": report_contrasts(group, arms, all_days)}
        if deterministic:
            names = choices[choices.names == int(method[-1])].copy()
            names["set"] = names.stocks.map(lambda s: tuple(sorted(s.split("|"))))
            sets = names.pivot(index="session", columns="arm", values="set")
            change_days = {
                p: list(sets.index[sets[t] != sets[c]])
                for p, t, c in (("B0-H", "B0", "H"), ("B-B0", "B", "B0"))
            }
            results["portfolio"][method]["stock_set_change_days"] = change_days
            for month, subgroup in group.groupby(group.session.str[:7]):
                results["portfolio"][method][month] = report_contrasts(
                    subgroup, arms, sorted(subgroup.session.unique())
                )
    (HERE / "results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
