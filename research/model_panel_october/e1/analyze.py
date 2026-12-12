"""Reproduce prespecified paired, date-clustered inference from portable account rows."""

import itertools
import json

import numpy as np
import pandas as pd
import polars as pl
from design import HERE, sha
from scipy.stats import rankdata

KEY = ["model", "replicate_id", "date", "user"]


def nav_metrics(returns):
    x = np.asarray(returns)
    nav = np.r_[1, np.cumprod(1 + x)]
    dd = 1 - np.min(nav / np.maximum.accumulate(nav))
    sd = x.std(ddof=1)
    down = np.sqrt(np.mean(np.minimum(0, x) ** 2))
    return {
        "monthly_return": nav[-1] - 1,
        "sharpe": np.sqrt(252) * x.mean() / sd if sd else np.nan,
        "sortino": np.sqrt(252) * x.mean() / down if down else np.nan,
        "max_drawdown": dd,
        "calmar": (nav[-1] ** (252 / len(x)) - 1) / dd if dd else np.nan,
    }


def average_account(x, col):
    # Month opens with equal dollar accounts. Their relative values drift through the month.
    assets = (
        (1 + x.pivot(index="date", columns="user", values=col).sort_index()).cumprod().mean(axis=1)
    )
    return np.diff(np.r_[1, assets]) / np.r_[1, assets][:-1]


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    out = np.empty(len(p))
    out[order] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    return out


def span(x, sample):
    arr = x[sample].mean(axis=1)
    v = x.mean()
    lo, hi = np.quantile(arr, [0.025, 0.975])
    p = (1 + np.count_nonzero(abs(arr - v) >= abs(v) - 1e-14)) / (len(arr) + 1)
    return dict(delta_pp=100 * v, lo_pp=100 * lo, hi_pp=100 * hi, p_raw=p)


def compare_controls(accounts, sample):
    source = pl.scan_parquet(HERE.parent / "e2/account_days.parquet").filter(
        (pl.col("month") == "2026-10") & (pl.col("protocol") == "native_free_cash_0bp")
    )
    fields = ["date", "user", "risk", "return_hit", "joint", "risk_cap", "return_target"]
    records = []
    for method, signal in (("buy_hold", "none"), ("low120_pair", "none"), ("FDA_low", "B")):
        control = (
            source.filter((pl.col("method") == method) & (pl.col("signal") == signal))
            .select(fields)
            .collect()
        )
        assert len(control) == 1100 and control.select("date", "user").n_unique() == 1100
        control = pd.DataFrame(
            control.rename({"return_hit": "hit", "risk_cap": "cap"}).to_dict(as_series=False)
        )
        for model, g in accounts[accounts.arm == "B"].groupby("model"):
            matched = g.merge(
                control, on=["date", "user"], validate="many_to_one", suffixes=("_B", "_control")
            )
            assert len(matched) == len(g) == 3300
            for col in ("cap", "return_target"):
                np.testing.assert_allclose(
                    matched[col + "_B"], matched[col + "_control"], rtol=0, atol=2e-12
                )
            for metric in ("risk", "hit", "joint"):
                b, r = metric + "_B", metric + "_control"
                dates = matched.groupby("date")[[b, r]].mean()
                paired = span((dates[b] - dates[r]).to_numpy(), sample)
                records.append(
                    dict(
                        model=model,
                        control=method,
                        signal=signal,
                        metric=metric,
                        B=matched[b].mean(),
                        control_rate=matched[r].mean(),
                        profile_pairs=len(matched),
                        **paired,
                    )
                )
    pd.DataFrame(records).to_csv(HERE / "paired_vs_controls.csv", index=False)


def main():
    audit = json.loads((HERE / "audit.json").read_bytes())
    assert sha(HERE / "account_days.parquet") == audit["account_days_sha256"]
    rows = pd.DataFrame(pl.read_parquet(HERE / "account_days.parquet").to_dict(as_series=False))
    usage = pd.read_csv(HERE / "usage.csv")
    costs = usage[usage.stage == "full"].set_index(["model", "replicate_id", "arm"])
    seeds = []
    groups = []
    contrast = []
    daily = []
    per_user = []
    for (model, rep, arm), x in rows.groupby(["model", "replicate_id", "arm"]):
        assert len(x) == 1100 and not x.duplicated(["date", "user"]).any()
        spent = costs.loc[model, rep, arm]
        v = dict(model=model, replicate_id=rep, arm=arm, sessions=22, account_days=len(x))
        for k in (
            "risk",
            "hit",
            "joint",
            "cash",
            "turn",
            "hhi",
            "joint5",
            "joint10",
            "fallback",
            "traded5",
            "traded10",
        ):
            v[k] = x[k].mean()
        v["submissions_count"] = int((~x.fallback).sum())
        v["forecast_over_cap_rate"] = x.loc[~x.fallback, "forecast_over_cap"].mean()
        v["native_forecast_over_cap_rate"] = x.loc[~x.fallback, "native_forecast_over_cap"].mean()
        for fee in [0, 5, 10]:
            v.update(
                {
                    k + str(fee): n
                    for k, n in nav_metrics(average_account(x, "ret" + str(fee))).items()
                }
            )
        for k in (
            "confirmed_usd",
            "unresolved_usd",
            "sum_request_seconds",
            "prompt_tokens",
            "completion_tokens",
            "reasoning_tokens",
            "ok",
            "requests",
        ):
            v[k + "_per_1000_account_days"] = spent[k] * 1000 / len(x)
        v["p50_request_seconds"] = spent["p50_seconds"]
        v["p95_request_seconds"] = spent["p95_seconds"]
        seeds.append(v)
    seedtable = pd.DataFrame(seeds)
    seedtable.to_csv(HERE / "arm_replicates.csv", index=False)
    full_models = [m for m, g in rows.groupby("model") if set(g.replicate_id) == {329, 330, 331}]
    if not full_models:
        return
    rows = rows[rows.model.isin(full_models)]
    ac = rows[rows.arm == "A"].merge(
        rows[rows.arm == "B"], on=KEY, validate="one_to_one", suffixes=("_A", "_B")
    )
    assert (ac["cap_A"] == ac["cap_B"]).all() and (ac["group_A"] == ac["group_B"]).all()
    equity = np.minimum(1 - ac.cash_A, 1 - ac.cash_B).clip(0, 1)
    for arm in ("A", "B"):
        exp = (1 - ac["cash_" + arm]).clip(0, 1)
        scaled = np.divide(ac["width_" + arm] * equity, exp, out=np.zeros(len(ac)), where=exp > 0)
        ac["common_risk_" + arm] = scaled <= ac["cap_" + arm] + 1e-12
    metrics = ["joint", "risk", "hit", "joint5", "common_risk"]
    sample = np.random.default_rng(329).integers(0, 22, size=(10000, 22))
    compare_controls(rows, sample)
    starts = np.random.default_rng(329).integers(0, 22, size=(10000, 5, 1))
    block_sample = ((starts + np.arange(5)) % 22).reshape(10000, -1)[:, :22]
    for model, frame in ac.groupby("model"):
        for group in ("all", "cautious", "aggressive"):
            f = frame if group == "all" else frame[frame.group_A == group]
            for metric in metrics:
                a, b = metric + "_A", metric + "_B"
                cols = f.groupby(["date", "replicate_id"])[[a, b]].mean()
                bydate = cols.groupby("date").mean()
                diff = bydate[b] - bydate[a]
                res = span(diff.to_numpy(), sample)
                block = span(diff.to_numpy(), block_sample)
                res.update(block5_lo_pp=block["lo_pp"], block5_hi_pp=block["hi_pp"])
                seed_effect = (cols[b] - cols[a]).groupby("replicate_id").mean()
                res["seed_sd_pp"] = 100 * seed_effect.std(ddof=1)
                contrast.append(
                    dict(
                        model=model,
                        group=group,
                        metric=metric,
                        A=f[a].mean(),
                        B=f[b].mean(),
                        n_paired_profile_days=len(f),
                        **res,
                    )
                )
                if group == "all":
                    daily.extend(
                        dict(model=model, date=d, metric=metric, A=v[a], B=v[b])
                        for d, v in bydate.iterrows()
                    )
            for arm in ("A", "B"):
                eligible = ~f["fallback_" + arm]
                invested = eligible & (f["cash_" + arm] < 1 - 1e-12)
                groups.append(
                    dict(
                        model=model,
                        group=group,
                        arm=arm,
                        cash=f["cash_" + arm].mean(),
                        two_target=f["joint_" + arm].mean(),
                        risk=f["risk_" + arm].mean(),
                        return_hit=f["hit_" + arm].mean(),
                        mean_common_equity=equity[f.index].mean(),
                        forecast_over_cap=f.loc[eligible, "forecast_over_cap_" + arm].mean(),
                        native_forecast_over_cap=f.loc[
                            eligible, "native_forecast_over_cap_" + arm
                        ].mean(),
                        decisions_count=len(f),
                        accepted_submission_count=int(eligible.sum()),
                        accepted_invested_submission_count=int(invested.sum()),
                        invested_native_forecast_over_cap=f.loc[
                            invested, "native_forecast_over_cap_" + arm
                        ].mean(),
                    )
                )
        for uid, u in frame.groupby("user"):
            per_user.append(
                dict(
                    model=model,
                    user=uid,
                    A=u.joint_A.mean(),
                    B=u.joint_B.mean(),
                    B_better=u.joint_B.sum() > u.joint_A.sum(),
                    equal=u.joint_B.sum() == u.joint_A.sum(),
                )
            )
    result = pd.DataFrame(contrast)
    main_rows = (result.group == "all") & (result.metric == "joint")
    result.loc[main_rows, "p_holm_primary"] = holm(result.loc[main_rows, "p_raw"].to_numpy())
    result.to_csv(HERE / "contrasts.csv", index=False)
    pd.DataFrame(daily).to_csv(HERE / "daily.csv", index=False)
    pd.DataFrame(groups).to_csv(HERE / "groups.csv", index=False)
    pd.DataFrame(per_user).to_csv(HERE / "user_comparison.csv", index=False)
    table = (
        seedtable[seedtable.model.isin(full_models)]
        .groupby(["model", "arm"])
        .mean(numeric_only=True)
        .reset_index()
    )
    table.to_csv(HERE / "arm_means.csv", index=False)
    main = result[main_rows].set_index("model").sort_index()
    capability = []

    def rho(x, y):
        rank = rankdata(x)
        return np.corrcoef(rank, rankdata(y))[0, 1] if rank.std() and rankdata(y).std() else np.nan

    costs_all = (
        table.groupby("model")["confirmed_usd_per_1000_account_days"].mean().reindex(main.index)
    )
    for col, values in (("A_joint", main["A"]), ("confirmed_cost_per_1000", costs_all)):
        x, y = values.to_numpy(), main.delta_pp.to_numpy()
        observed = rho(x, y)
        null = np.array([rho(x, perm) for perm in itertools.permutations(y)])
        p = np.mean(np.abs(null) >= abs(observed) - 1e-12) if np.isfinite(observed) else np.nan
        capability.append(dict(predictor=col, models=len(x), rho=observed, exact_permutation_p=p))
    # The main capability proxy and main contrast share their A outcomes. Hold out each
    # replicate's A scores when estimating its corresponding two-replicate contrast.
    arm_scores = seedtable.pivot(
        index="model", columns=["replicate_id", "arm"], values="joint"
    ).reindex(main.index)
    reps = (329, 330, 331)
    x_rank = []
    y_rank = []
    for held in reps:
        x = arm_scores[held, "A"].to_numpy()
        delta = np.mean(
            [arm_scores[s, "B"] - arm_scores[s, "A"] for s in reps if s != held], axis=0
        )
        x_rank.append(rankdata(x))
        y_rank.append(rankdata(delta))
    x_rank = np.asarray(x_rank)
    y_rank = np.asarray(y_rank)
    x_rank = x_rank - x_rank.mean(axis=1, keepdims=True)
    y_rank = y_rank - y_rank.mean(axis=1, keepdims=True)
    denom = np.linalg.norm(x_rank, axis=1) * np.linalg.norm(y_rank, axis=1)
    if np.all(denom > 0):

        def average_rank_correlation(order):
            return ((x_rank * y_rank[:, order]).sum(axis=1) / denom).mean()

        indices = list(range(len(main)))
        observed = average_rank_correlation(indices)
        permutations = [average_rank_correlation(list(q)) for q in itertools.permutations(indices)]
        p = np.mean(np.abs(permutations) >= abs(observed) - 1e-12)
    else:
        observed = p = np.nan
    capability.append(
        dict(
            predictor="A_joint_held_out_replicate",
            models=len(main),
            rho=observed,
            exact_permutation_p=p,
        )
    )
    pd.DataFrame(capability).to_csv(HERE / "capability.csv", index=False)


if __name__ == "__main__":
    main()
