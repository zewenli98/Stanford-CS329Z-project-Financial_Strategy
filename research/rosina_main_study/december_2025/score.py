"""Compare frozen manager orders to the two-stock benchmark with native mark/fee parity."""

import csv
import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
LOW = HERE.parent / "low_range"
RUN_FOLDER = Path("local/recovery")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_reference():
    spec = importlib.util.spec_from_file_location("price_study", LOW / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def freeze_report(arm):
    path = HERE / RUN_FOLDER / (arm + ".json")
    frozen = HERE / (arm + "_orders.jsonl.gz")
    if path.exists():
        run = json.loads(path.read_bytes())
        if (
            run["transaction_cost_rate"] != 0.0005
            or run["cash_rule"] != "exact20"
            or run["signal_arm"] != arm
        ):
            raise ValueError("Unexpected manager execution policy")
        stats = {
            "report_hash": sha(path),
            "true_model_usage": run["portfolio_model_usage"],
            "starting_basket": run["starting_baskets"][0]["symbols"],
            "run_audit": run["october_summary"],
        }
        if sum(v["requests"] for v in stats["true_model_usage"].values()) <= 0:
            raise ValueError("No successful model calls")
        with (
            frozen.open("wb") as stream,
            gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as output,
        ):
            for row in sorted(
                run["strategy_account_days"], key=lambda r: (r["session"], r["user"])
            ):
                compact = {
                    k: row[k]
                    for k in (
                        "session",
                        "user",
                        "fill_stock_weights",
                        "volatility_hit",
                        "return_hit",
                        "both_hit",
                        "closing_nav",
                        "portfolio_return",
                        "cash_weight",
                        "submission_fallback",
                        "cash_guard",
                    )
                }
                output.write(
                    (json.dumps(compact, sort_keys=True, separators=(",", ":")) + "\n").encode()
                )
        stats["orders_sha256"] = sha(frozen)
        (HERE / (arm + "_run.json")).write_text(json.dumps(stats, indent=2) + "\n")
    if not frozen.exists():
        return None
    stats = json.loads((HERE / (arm + "_run.json")).read_bytes())
    if stats["orders_sha256"] != sha(frozen):
        raise ValueError("Manager orders changed")
    with gzip.open(frozen, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream], stats


def paired_delta(diff):
    # The mean difference is over equally weighted trading days, each with 50 profiles.
    rng = np.random.default_rng(329)
    starts = rng.integers(len(diff), size=(5000, math.ceil(len(diff) / 5)))
    indices = ((starts[:, :, None] + np.arange(5)) % len(diff)).reshape(5000, -1)[:, : len(diff)]
    return {
        "delta_pp": 100 * float(np.mean(diff)),
        "day_block95_pp": (100 * np.quantile(diff[indices].mean(axis=1), [0.025, 0.975])).tolist(),
    }


def execution_sensitivity(
    ref, targets, seed, dates, sessions, closes, fills, widths, reference_days
):
    """Replay the same pre-selected targets with two fills and three funded fees."""
    lookup = {(r["date"], r["fill"], r["bp"]): r for r in reference_days}
    results = []
    for label, fill in fills.items():
        funds = np.ones((50, 3))
        stock_weights = np.zeros((50, closes.shape[1] - 1))
        stock_weights[:, seed] = 0.2
        cash = np.zeros(50)
        daily = {int(bp): [] for bp in ref.FEES}
        for i in dates:
            date = str(sessions[i])
            index_return = closes[i, -1] / closes[i - 1, -1] - 1
            index_width = widths[i, -1]
            hits = np.zeros(3, dtype=int)
            for u in range(50):
                target = targets[(date, u + 1)]
                next_book, ret, _ = ref.trade(
                    stock_weights[u],
                    cash[u],
                    target,
                    fill[i, :-1] / closes[i - 1, :-1],
                    closes[i, :-1] / fill[i, :-1],
                )
                stock_weights[u], cash[u] = next_book
                funds[u] *= 1 + ret
                mask = target > 0
                risk = (widths[i, :-1][mask] @ target[mask]) <= max(
                    0, index_width + ref.SPREAD[u]
                ) + 1e-12
                hits += (ret - index_return >= ref.EXCESS[u]) & risk
            for k, bp in enumerate(ref.FEES):
                partner = lookup[date, label, int(bp)]
                daily[int(bp)].append((hits[k], partner["joint_hits"], partner["net_return"]))
        for k, bp in enumerate(ref.FEES):
            daily_hits = np.asarray(daily[int(bp)])
            results.append(
                {
                    "fill": label,
                    "fee_bp": int(bp),
                    "manager_joint": daily_hits[:, 0].mean() / 50,
                    "rule_joint": daily_hits[:, 1].mean() / 50,
                    "manager_month_return": funds[:, k].mean() - 1,
                    "rule_month_return": np.prod(1 + daily_hits[:, 2]) - 1,
                }
            )
    return results


def forecast_quality():
    """Join already frozen forecast values to target-day high/low only at scoring."""
    inp = HERE / "inputs"
    path = inp / "rebuilt_forecasts.csv"
    if not path.exists():
        return None
    baseline = json.loads((inp / "manifest.json").read_bytes())
    recovery = json.loads((inp / "rebuilt_forecasts_manifest.json").read_bytes())
    if (
        recovery["panel_sha256"] != sha(path)
        or recovery["missing_research_sessions"]
        or recovery["systemically_degraded_sessions"]
    ):
        raise ValueError("Unverified forecasts")
    output = HERE / "forecast_outcomes.csv.gz"
    if not output.exists():
        # Use native raw bars for labels, independent of the price-only execution panel.
        market_rel = "data/2023-11-01_2026-10-30/market/daily_bars.parquet"
        market = HERE.parents[2] / "tmp/rosina-optimization" / market_rel
        if baseline["source_sha256"][market_rel] != sha(market):
            raise ValueError("Unexpected native forecast evaluation bars")
        bars = pl.read_parquet(market, columns=["session", "symbol", "high", "low"]).with_columns(
            pl.col("session").cast(pl.String), pl.col("symbol").str.replace_all(r"\.", "-")
        )
        records = pl.read_csv(path).rename({"target_session": "session"})
        joined = records.join(bars, on=["symbol", "session"], how="left", validate="1:1")
        outcomes = joined.select(
            "session", "symbol", (pl.col("high") / pl.col("low") - 1).alias("realized")
        )
        if outcomes["realized"].null_count() or outcomes.height != len(baseline["dates"]) * 100:
            raise ValueError("Missing native range outcomes")
        with (
            output.open("wb") as stream,
            gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as zipped,
        ):
            zipped.write(outcomes.write_csv().encode())
    with gzip.open(output, "rt", encoding="utf-8") as f:
        labels = {(r["session"], r["symbol"]): float(r["realized"]) for r in csv.DictReader(f)}
    events = {
        (day, e["symbol"]): e["history_baseline"]
        for day, d in baseline["dates"].items()
        for e in d["earnings_adjustments"]
    }
    errors = {"all": [], "earnings": [], "revised": []}
    revisions = dict.fromkeys(baseline["dates"], 0)
    for row in csv.DictReader(path.open(encoding="utf-8")):
        key = row["target_session"], row["symbol"]
        b0, b = float(row["baseline_range"]), float(row["predicted_range"])
        h = events.get(key, b0)
        ae = tuple(100 * abs(pred - labels[key]) for pred in (h, b0, b))
        errors["all"].append(ae)
        if key in events:
            errors["earnings"].append(ae)
        if abs(b - b0) > 1e-12:
            errors["revised"].append(ae)
            revisions[key[0]] += 1
    return {
        "labels_sha256": sha(output),
        "revisions_by_day": revisions,
        "groups": {
            g: {
                "n": len(obs),
                "mae_pp": dict(zip(("H", "B0", "B"), np.mean(obs, axis=0), strict=True)),
            }
            for g, obs in errors.items()
            if obs
        },
    }


def main():
    plan = json.loads((HERE / "plan.json").read_bytes())
    month = plan["month"]
    ref = load_reference()
    raw = pl.read_parquet(LOW / "market.parquet")
    sessions = sorted(raw["session"].unique().to_list())
    dates = [i for i, d in enumerate(sessions) if str(d).startswith(month)]
    if [str(sessions[i]) for i in dates] != plan["days"]:
        raise ValueError("Benchmark does not have all planned dates")
    names = sorted(set(raw["symbol"].to_list()) - {"^GSPC"})
    columns = names + ["^GSPC"]

    def wide(col):
        return (
            raw.pivot(index="session", on="symbol", values=col)
            .sort("session")
            .select(columns)
            .to_numpy()
        )

    close, fill, width = wide("close"), wide("ohlc4"), wide("width")
    start = dates[0]
    seed = ref.month_seed(width[start - 60 : start, :-1], close[start - 61 : start, :-1])
    idmap = {s: j for j, s in enumerate(names)}
    matching = pl.read_parquet(LOW / "daily.parquet").filter(
        (pl.col("month") == month) & (pl.col("arm") == "range120_k2")
    )
    baseline = (
        matching.filter((pl.col("bp") == 5) & (pl.col("fill") == "ohlc4")).sort("date").to_dicts()
    )
    if len(baseline) != len(dates):
        raise ValueError("Missing paired two-stock benchmark")
    detail = []
    info = {}
    sensitivity = []
    submitted = {}
    fills = {"open": wide("open"), "ohlc4": fill}
    for arm in ("B0", "B"):
        frozen = freeze_report(arm)
        if frozen is None:
            continue
        orders, stat = frozen
        keys = {(r["session"], r["user"]): r for r in orders}
        if len(keys) != len(dates) * 50 or len(keys) != len(orders):
            raise ValueError("Incomplete or duplicate manager orders")
        if [names[int(s.split("_")[1]) - 1] for s in stat["starting_basket"]] != [
            names[i] for i in seed
        ]:
            raise ValueError("Different initial portfolio")
        states = [None] * 50
        targets = {}
        submitted[arm] = targets
        for u in range(50):
            opening = np.zeros(len(names))
            opening[seed] = 0.2
            states[u] = (opening, 0.0, 100_000.0)
        for i, b in zip(dates, baseline, strict=True):
            day = str(sessions[i])
            assert b["date"] == day
            idx_ret = close[i, -1] / close[i - 1, -1] - 1
            for u in range(50):
                r = keys[(day, u + 1)]
                st, cash, nav = states[u]
                target = np.zeros(len(names))
                for ticker, w in r["fill_stock_weights"].items():
                    target[idmap[ticker]] = w
                targets[day, u + 1] = target
                if (
                    abs(target.sum() - 0.8) > 1e-12
                    or max(target) > 0.4 + 1e-12
                    or min(target) < 0
                    or np.count_nonzero(target) > 5
                ):
                    raise ValueError("Infeasible manager order")
                nst, rets, _ = ref.trade(
                    st, cash, target, fill[i, :-1] / close[i - 1, :-1], close[i, :-1] / fill[i, :-1]
                )
                actual = float(rets[1])
                nav *= 1 + actual
                realized = target[target > 0] @ width[i, :-1][target > 0]
                limit = max(0, width[i, -1] + ref.SPREAD[u])
                risk = realized <= limit + 1e-12
                hit = actual - idx_ret >= ref.EXCESS[u]
                br = b["width"] <= limit + 1e-12
                bh = b["net_return"] - idx_ret >= ref.EXCESS[u]
                if (
                    (risk, hit, risk and hit)
                    != (r["volatility_hit"], r["return_hit"], r["both_hit"])
                    or abs(nav - r["closing_nav"]) > 1e-6
                    or abs(actual - r["portfolio_return"]) > 1e-12
                ):
                    raise ValueError(f"Independent execution differs {day}/{u + 1}")
                states[u] = (*nst, nav)
                detail.append(
                    {
                        "arm": arm,
                        "session": day,
                        "user": u + 1,
                        "risk": int(risk),
                        "return": int(hit),
                        "joint": int(risk and hit),
                        "net_return": actual,
                        "paired_rule_risk": int(br),
                        "paired_rule_return": int(bh),
                        "paired_rule_joint": int(br and bh),
                        "rule_return": b["net_return"],
                    }
                )
        info[arm] = {
            "manager_net_month_return": float(np.mean([s[2] for s in states]) / 100_000 - 1),
            "missing_submissions": stat["run_audit"]["missing_submission_holds"],
            "cash_or_size_guarded": stat["run_audit"]["guarded_submissions"],
        }
        for row in execution_sensitivity(
            ref, targets, seed, dates, sessions, close, fills, width, matching.to_dicts()
        ):
            sensitivity.append({"arm": arm, **row})
    if not detail:
        raise ValueError("No complete paid manager report")
    frame = pl.DataFrame(detail)
    pl.DataFrame(sensitivity).sort("arm", "fill", "fee_bp").write_csv(
        HERE / "execution_sensitivity.csv"
    )
    daily = (
        frame.group_by("arm", "session")
        .agg(pl.exclude("arm", "session", "user").mean())
        .sort("arm", "session")
    )
    daily.write_csv(HERE / "paired_daily.csv")
    for arm, x in info.items():
        subset = frame.filter(pl.col("arm") == arm)
        subset.select(
            pl.col("session").alias("date"),
            "user",
            pl.col("risk").cast(pl.Boolean),
            pl.col("return").cast(pl.Boolean).alias("hit5"),
            pl.col("joint").cast(pl.Boolean).alias("joint5"),
            pl.col("net_return").alias("ret5"),
        ).sort("date", "user").write_parquet(HERE / f"rosina_{arm}.parquet")
        byday = daily.filter(pl.col("arm") == arm)
        x["account_days"] = subset.height
        x["rule_net_month_return"] = float(np.prod(1 + byday["rule_return"].to_numpy()) - 1)
        x["hits"] = {}
        for field in ("risk", "return", "joint"):
            benchmark = "paired_rule_" + field
            d = byday[field].to_numpy() - byday[benchmark].to_numpy()
            diff = subset[field].to_numpy() - subset[benchmark].to_numpy()
            x["hits"][field] = {
                "manager_rate": subset[field].mean(),
                "rule_rate": subset[benchmark].mean(),
                "wins": int((diff > 0).sum()),
                "losses": int((diff < 0).sum()),
                **paired_delta(d),
            }
    if {"B", "B0"} <= info.keys():
        b = daily.filter(pl.col("arm") == "B")
        b0 = daily.filter(pl.col("arm") == "B0")
        info["B_minus_B0"] = {
            k: paired_delta(b[k].to_numpy() - b0[k].to_numpy()) for k in ("risk", "return", "joint")
        }
        left = frame.filter(pl.col("arm") == "B").sort("session", "user")
        right = frame.filter(pl.col("arm") == "B0").sort("session", "user")
        for name in ("risk", "return", "joint"):
            changes = left[name].to_numpy() - right[name].to_numpy()
            info["B_minus_B0"][name].update(
                gains=int((changes > 0).sum()), losses=int((changes < 0).sum())
            )
    quality = forecast_quality()
    if {"B", "B0"} <= submitted.keys() and quality:
        effects = []
        for day in plan["days"]:
            different = 0
            half_l1 = []
            for uid in range(1, 51):
                w = submitted["B"][day, uid] - submitted["B0"][day, uid]
                different += int(np.max(np.abs(w)) > 1e-9)
                half_l1.append(0.5 * np.sum(np.abs(w)))
            effects.append(
                {
                    "session": day,
                    "forecast_values_changed": quality["revisions_by_day"][day],
                    "account_positions_changed": different,
                    "mean_fraction_of_capital_reallocated": float(np.mean(half_l1)),
                }
            )
        pl.DataFrame(effects).write_csv(HERE / "signal_and_orders.csv")
    result = {
        "month": month,
        "sessions": len(dates),
        "seed_tickers": [names[i] for i in seed],
        "low_range_market_sha256": sha(LOW / "market.parquet"),
        "per_user_replay_passed": True,
        "results": info,
        "forecast_quality": quality,
    }
    (HERE / "paired_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["results"], indent=2))


if __name__ == "__main__":
    main()
