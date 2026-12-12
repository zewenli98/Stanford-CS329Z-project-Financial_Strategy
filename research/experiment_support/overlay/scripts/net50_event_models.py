"""Run the four preregistered October event-menu cells and reconcile every model choice."""

from __future__ import annotations

import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
from audit_october_risk_menu import verify_window
from net50_event_orders import (
    CAP_NANOS,
    OUT,
    RUN,
    StageLedger,
    atomic_lines,
    existing_orders,
    json_read,
    locked,
    make_inputs,
    source_view,
    user_grid,
    write,
)
from run_expanded_risk_menu import DESCRIPTION, PROMPT
from run_expanded_risk_menu import prepare as original_inputs
from run_llm_portfolio_days import MODEL as MODEL_NAME
from run_october_risk_menu import run_window, sha
from scipy.special import expit
from score_risk80_net import net_after_fee
from study_risk80_scenarios import SPREADS

from financial_strategy.portfolio.paired import execute_open

INSTRUCTION = PROMPT + (
    " A common verified premarket SEC disclosures list is supplied for both portfolio treatments. "
    "An Item 2.02 label identifies an operating-results filing, not its magnitude or earnings "
    "surprise. You may keep the recommended option. Use a different allowed option only when "
    "its risk and return case fits this profile. Each "
    "source ID refers to a locally verified text span."
)


def funded_execute(
    state, weights, previous, opens, closes, ranges, index_return, index_range, user, fee_bp
):
    new, filled, r = execute_open(
        state, weights, previous, opens, closes, ranges, index_return, index_range, user
    )
    if not fee_bp:
        return new, filled, r
    before = r["execution_nav"]
    names = sorted(set(weights) | set(state["shares"]))
    old = np.array([[state["shares"].get(s, 0) * opens[s] / before for s in names]])
    target = np.array([[weights.get(s, 0) for s in names]])
    z, volume = net_after_fee(target, old, fee_bp / 10000)
    scale = float(z[0])
    for s in new["shares"]:
        new["shares"][s] *= scale
    new["cash"] *= scale
    end = new["cash"] + sum(q * closes[s] for s, q in new["shares"].items())
    r.update(
        closing_nav=end,
        execution_nav=before * scale,
        cash_dollars=new["cash"],
        cash_weight=new["cash"] / (before * scale),
        portfolio_return=end / r["starting_nav"] - 1,
        intraday_pnl=end - before,
        traded_dollars=float(volume[0]) * before,
        fees=before * (1 - scale),
    )
    r["return_gap"] = r["portfolio_return"] - index_return - user["excess_return"]
    r["return_hit"] = r["return_gap"] >= 0
    r["both_hit"] = r["return_hit"] and r["volatility_hit"]
    r["excess_return"] = r["portfolio_return"] - index_return
    r["trades_shares"] = {s: new["shares"].get(s, 0) - state["shares"].get(s, 0) for s in names}
    r["turnover_one_way"] = (r["traded_dollars"] + abs(new["cash"] - state["cash"])) / (2 * before)
    r.pop("cost_sensitivity", None)
    return new, filled, r


def candidate_stats(weights, symbols, h, har):
    ids = [symbols.index(x) for x in weights]
    ob = h[1:, ids]
    if not np.isfinite(ob).all():
        raise ValueError("New evidence edit lacks full prior 120-day observations")
    robust = (np.median(ob[-20:], axis=0) + np.sort(ob[-60:], axis=0)[6:-6].mean(axis=0)) * 0.5
    mean = ob.mean(axis=0)
    forecast = (robust * np.maximum(har[ids], 1e-8) * mean) ** (1 / 3)
    shares = np.array(list(weights.values()))
    estimate = float(forecast @ shares)
    simulated = (ob * (forecast / np.maximum(mean, 1e-8))) @ shares
    index = h[1:, -1]
    idx = index * np.clip(index[-20:].mean() / index.mean(), 0.5, 2.0)
    allowances = np.array(SPREADS)
    gaps = simulated[:, None] - np.maximum(0, idx[:, None] + allowances)
    hits = np.average(expit(-gaps / 0.0015), axis=0, weights=np.exp2(-np.arange(119, -1, -1) / 60))
    keys = [str(round(x * 10000)) for x in SPREADS]
    return {
        "estimated_range": estimate,
        "smoothed_risk_hit_by_allowance_bp": dict(zip(keys, map(float, hits), strict=True)),
        "selector_score_by_allowance_bp": dict(zip(keys, map(float, hits - estimate), strict=True)),
    }


def make_cells(data):
    *_, widths, har, events, packets = data
    (stocks, aliases, original, market, initial, seed), fingerprints, _ = original_inputs()
    baseline = copy.deepcopy(original)
    augmented = copy.deepcopy(original)
    for d, info in packets.items():
        if d not in original:
            continue
        p = json_read(OUT / "october_proposals" / (d + ".json"))
        evidence = [source_view(events[d][s]) for s in sorted(events[d])]
        for group in (baseline, augmented):
            group[d][1]["sec_item_2_02_before_open"] = evidence
        if not p["proposal"]:
            continue
        i = info["i"]
        target = p["proposal"]["weights"]
        group, packet = augmented[d]
        if any(weights == target for weights in group.values()):
            raise ValueError("Proposal already exists in menu")
        for label, w in group.items():
            score = candidate_stats(w, stocks, widths[i - 121 : i], har[i])
            if (
                abs(score["estimated_range"] - packet["option_estimates"][label]["estimated_range"])
                > 1e-12
            ):
                raise ValueError("New and old candidate scores differ under the frozen estimator")
        name = "XEVENT"
        group[name] = target
        packet["menu"][name] = {aliases[s]: w for s, w in target.items()}
        packet["option_estimates"][name] = candidate_stats(
            target, stocks, widths[i - 121 : i], har[i]
        )
        packet["event_proposal"] = {
            "option": name,
            "base_option": p["proposal"]["base_id"],
            "removed_alias": aliases[p["proposal"]["remove"]],
            "added_alias": aliases[p["proposal"]["add"]],
            "evidence_id": p["proposal"]["evidence"],
            "range_assessment": "fresh_event_may_widen_range",
        }
        for bp in packet["recommended_by_allowance_bp"]:
            packet["recommended_by_allowance_bp"][bp] = max(
                group,
                key=lambda k: packet["option_estimates"][k]["selector_score_by_allowance_bp"][bp],
            )
        for s in target:
            if aliases[s] not in packet["components"]:
                import polars as pl
                from run_october_risk_menu import SIGNAL

                b = (
                    pl.read_csv(SIGNAL)
                    .filter((pl.col("target_session") == d) & (pl.col("symbol") == s))
                    .row(0, named=True)
                )
                j = stocks.index(s)
                close = data[2]
                returns = close[i - 20 : i, j] / close[i - 21 : i - 1, j] - 1
                packet["components"][aliases[s]] = {
                    "native_B_rank": b["range_rank"],
                    "native_B_range": b["predicted_range"],
                    "median_range_past_20": float(np.median(widths[i - 20 : i, j])),
                    "mean_daily_return_past_20": float(returns.mean()),
                    "previous_session_return": float(returns[-1]),
                }
    fingerprints = dict(
        fingerprints,
        both_arms_sec_confirmation=sha(OUT / "evidence_local.jsonl"),
        development_gate=sha(OUT / "development_gate.json"),
        event_protocol=sha(OUT / "protocol.json"),
    )
    return (
        stocks,
        aliases,
        {"original": baseline, "augmented": augmented},
        market,
        initial,
        seed,
        fingerprints,
    )


def publish(data, cells):
    original, archived = existing_orders(data)
    result = [*original, *archived]
    for d, (orders, packet) in cells["augmented"].items():
        for p in user_grid():
            name = packet["recommended_by_allowance_bp"][str(round(p["extra_volatility"] * 10000))]
            result.append(
                {
                    "date": d,
                    "strategy": "event_augmented_fixed",
                    "user_id": p["user"],
                    "weights": orders[name],
                }
            )
    for folder in sorted((OUT / "paired").glob("*")):
        if not (folder / "result.json").is_file():
            continue
        for r in json_read(folder / "result.json")["account_days"]:
            result.append(
                {
                    "date": r["session"],
                    "strategy": "event_" + folder.name + "_model",
                    "user_id": r["user"],
                    "weights": r["executed_target"],
                }
            )
    atomic_lines(RUN / "event_orders.jsonl", result)
    return len(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--feedback-fee-bp", type=int, choices=[0, 5, 10], required=True)
    parser.add_argument("--seed", type=int, default=329)
    parser.add_argument("--repeat-arm", choices=["original", "augmented"])
    opts = parser.parse_args()
    data = make_inputs()
    if json_read(OUT / "development_gate.json")["dates_gaining"] < 1:
        raise RuntimeError("Proposal gate closed")
    stocks, aliases, cells, market, initial, seed, fingerprints = make_cells(data)
    count = publish(data, cells)
    print("Published completed account-day orders", count, flush=True)
    stage = "repeat" if opts.repeat_arm else "paired"
    group = OUT / (f"repeat_seed_{opts.seed}" if opts.repeat_arm else "paired")
    treatment = [opts.repeat_arm] if opts.repeat_arm else list(cells)
    locked(
        group / "lock.json",
        {
            "seed": opts.seed,
            "model": MODEL_NAME,
            "policy": INSTRUCTION,
            "menu": DESCRIPTION,
            "fee_bp_for_rolling_context": opts.feedback_fee_bp,
            "stage_allowance_nanos": CAP_NANOS[stage],
            "shared_source_evidence_across_arms": True,
            "identical_requests_share_real_output": True,
            "test_windows": "October 2026 diagnostic; already studied",
            "selection": "same instructions and model in both arms",
        },
    )
    if not opts.live:
        return
    ledger = StageLedger(stage)
    execute = partial(funded_execute, fee_bp=opts.feedback_fee_bp)
    for t in treatment:
        if not cells[t]:
            raise ValueError("Empty treatment")

    def run_arm(t):
        out = group / t
        run_window(
            stocks,
            aliases,
            cells[t],
            market,
            initial,
            seed,
            out,
            True,
            "0",
            fingerprints,
            instruction=INSTRUCTION,
            menu=DESCRIPTION,
            initial_limit=3000,
            repair_cap=6000,
            ledger=ledger,
            sampling_seed=opts.seed,
            execute=execute,
            extra={
                "cash_rule": "20% at fill",
                "rolling_context_fee_bp": opts.feedback_fee_bp,
                "execution": f"OHLC4 with {opts.feedback_fee_bp} bps per stock "
                "dollar bought or sold. Starting capital $100000.",
                "source_event": "Frozen SEC 8-K Item 2.02, as of 09:00 America/New_York",
            },
        )
        aud, _ = verify_window(
            out, stocks, aliases, cells[t], market, initial, three_fixed=False, execute=execute
        )
        write(out / "audit.json", aud)

    with ThreadPoolExecutor(max_workers=len(treatment)) as pool:
        futures = [pool.submit(run_arm, t) for t in treatment]
        for future in futures:
            future.result()
    print("Published completed account-day orders", publish(data, cells), flush=True)


if __name__ == "__main__":
    main()
