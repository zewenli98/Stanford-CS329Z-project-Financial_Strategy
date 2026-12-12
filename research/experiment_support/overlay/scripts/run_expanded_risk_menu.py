"""Run the locked, premarket-only expanded October menu and audit model decisions."""

import argparse
import hashlib
import re
from collections import Counter

import numpy as np
import polars as pl
from audit_october_risk_menu import verify_window
from export_risk80_menu_packets import premarket_packet
from financial_strategy.portfolio.paired import execute_open
from financial_strategy.portfolio.procedure import company_aliases
from replay_october_cash_orders import contrasts, market_inputs, summarize
from research_openrouter import _wire
from run_llm_portfolio_days import user_grid
from run_llm_portfolio_rebalance import ROOT, _initial_state
from run_october_risk_menu import BARS, FILL_BARS, INSTRUCTION, OCT, SIGNAL, json_read, request_args, run_window, sha, write
from study_risk80_menu_coverage import SPREADS
from study_risk80_scenarios import FORECAST, load_inputs

OUT = ROOT / "research_runs/risk80/live_expanded"
SOURCE = ROOT / "research_runs/risk80/menu_coverage"
PACKETS = SOURCE / "october_premarket_packets.json"
PACKET_SHA256 = "cd529c167e671a25a8c6a366ae18a20527547c8e274cdc0f26c8c207c9fdf81d"
ALLOWANCES = {str(round(10000 * s)) for s in SPREADS}
PROMPT = INSTRUCTION + (
    " The legal option IDs apply only to today's menu. The premarket selector recommends an "
    "option for the account's fixed range allowance. The committee uses historical scenarios "
    "and penalizes estimated portfolio range. Smoothed hit fractions are historical estimates, "
    "not guarantees. You may follow or override the recommendation based on the supplied "
    "forecasts, return history, exposures and account targets. Use the candidate-level estimates "
    "from before the open and your own judgement. Every menu option is executable at its stated weights."
)
DESCRIPTION = {
    "coverage": "Each session has a different menu locked by a 2024-25 development rule. "
                "Choose a listed option ID separately for each account.",
    "risk_estimates": "Each option has an estimated range, smoothed scenario risk-hit fractions and "
                      "risk-adjusted selector scores indexed by the account's signed range allowance in basis points.",
}


def make_day(d, last_day, stocks, aliases, inputs, previous_ranges, previous_closes, signals):
    if set(inputs) != {"options", "recommended_by_allowance_bp"}:
        raise ValueError("Unexpected fields in premarket export")
    rec = inputs["recommended_by_allowance_bp"]
    if set(rec) != ALLOWANCES or not set(rec.values()) <= inputs["options"].keys():
        raise ValueError("Incomplete recommendations")
    orders, facts, components = {}, {}, {}
    for name, v in inputs["options"].items():
        if not re.fullmatch(r"M\d{2}", name) or set(v) != {
            "weights", "estimated_range", "smoothed_risk_hit_by_allowance_bp", "selector_score_by_allowance_bp",
        }:
            raise ValueError("Unexpected candidate or field")
        w = v["weights"]
        if (not 2 <= len(w) <= 5 or not set(w) <= set(stocks) or abs(sum(w.values()) - .8) > 1e-12
                or min(w.values()) <= 0 or max(w.values()) > .4):
            raise ValueError("Candidate violates weights or pool")
        if any(set(v[k]) != ALLOWANCES for k in ("smoothed_risk_hit_by_allowance_bp", "selector_score_by_allowance_bp")):
            raise ValueError("Missing allowance estimate")
        orders[name] = w
        facts[name] = {k: v[k] for k in ("estimated_range", "smoothed_risk_hit_by_allowance_bp",
                                          "selector_score_by_allowance_bp")}
    prev_returns = previous_closes[1:] / previous_closes[:-1] - 1
    for s in sorted(set().union(*orders.values())):
        j = stocks.index(s)
        rank, value = signals[s]
        components[aliases[s]] = {
            "native_B_rank": rank, "native_B_range": value,
            "median_range_past_20": float(np.median(previous_ranges[-20:, j])),
            "mean_daily_return_past_20": float(prev_returns[-20:, j].mean()),
            "previous_session_return": float(prev_returns[-1, j]),
        }
    packet = {
        "session": d, "latest_price_session": last_day,
        "market_median_range_past_20": float(np.median(previous_ranges[-20:, -1])),
        "market_mean_return_past_20": float(prev_returns[-20:, -1].mean()),
        "menu": {k: {aliases[s]: w for s, w in weights.items()} for k, weights in orders.items()},
        "option_estimates": facts, "recommended_by_allowance_bp": rec, "components": components,
    }
    _wire(packet)
    return orders, packet


def prepare():
    frozen = json_read(PACKETS)
    lock = json_read(SOURCE / "lock.json")
    receipt = json_read(SOURCE / "october_packets_audit.json")
    if (sha(PACKETS) != PACKET_SHA256 or receipt["packets_sha256"] != PACKET_SHA256
            or not receipt["all_22_invariant_under_perturbation"]
            or receipt["source_lock_sha256"] != sha(SOURCE / "lock.json")
            or lock["selector"] != "scaled" or lock["layout"] != [12, 8]):
        raise ValueError("Expanded menu inputs differ from the locked selector")
    dates, stocks, prices, _, widths, har = load_inputs()
    symbols, first, market = market_inputs(BARS)
    if stocks != symbols or set(frozen) != set(market) or len(frozen) != 22:
        raise ValueError("Expanded menu date/pool mismatch")
    aliases = company_aliases(stocks)
    by_alias = {a: s for s, a in aliases.items()}
    seed = [by_alias[a] for a in json_read(OCT / "B_free.json")["starting_baskets"][0]["symbols"]]
    panel = pl.read_csv(SIGNAL)
    signals = {d: {r["symbol"]: (r["range_rank"], r["predicted_range"]) for r in frame.to_dicts()}
               for (d,), frame in panel.group_by("target_session")}
    daily, hashes = {}, {}
    profiles = user_grid()
    sentinel_states = {p["user"]: _initial_state(seed, stocks, first, 100000) for p in profiles}
    sentinel_history = {p["user"]: [] for p in profiles}
    for i, date in enumerate(dates):
        d = str(date)
        if d not in frozen:
            continue
        def build(p, r, h, b):
            past_r, past_p = r[i-121:i], p[i-61:i]
            raw = premarket_packet(stocks, past_r, past_p[:, :-1], h[i], (12, 8))
            if raw != frozen[d]:
                raise ValueError("Pure premarket reconstruction diverged from the frozen export")
            return make_day(d, str(dates[i-1]), stocks, aliases, raw, past_r, past_p, b[d])
        valid = build(prices, widths, har, signals)
        poison_p, poison_r, poison_h = (x.copy(order="K") for x in (prices, widths, har))
        poison_p[i:] = 71.3
        poison_r[i:] = 12.7
        poison_h[i+1:] = 99.8
        poison_b = {day: value if day <= d else {} for day, value in signals.items()}
        poison = build(poison_p, poison_r, poison_h, poison_b)
        if valid != poison:
            raise ValueError("Future data changed today's options, recommendation or candidate facts")
        daily[d] = valid
        hashes[d] = []
        for j in range(0, 50, 10):
            m = []
            for packet in (valid[1], poison[1]):
                payload = request_args(packet, profiles[j:j+10], sentinel_states, sentinel_history,
                                       stocks, aliases, market[d][0], PROMPT, DESCRIPTION)
                m.append(_wire(payload))
            if m[0] != m[1]:
                raise ValueError("Future data changed the serialized outbound messages or schema")
            hashes[d].append(hashlib.sha256(m[0]).hexdigest())
    fingerprints = {p.name: sha(p) for p in (BARS, FILL_BARS, SIGNAL, FORECAST, PACKETS, SOURCE / "lock.json")}
    return (stocks, aliases, daily, market, first, seed), fingerprints, hashes


def audit(inputs):
    stocks, aliases, daily, market, first, seed = inputs
    out, rows = verify_window(OUT, stocks, aliases, daily, market, first, three_fixed=False)
    people = user_grid()
    original = {(r["session"], r["user"]): r for r in json_read(OCT / "B_cap20.json")["strategy_account_days"]}
    choices = Counter()
    for method in ("premarket_selector", "hindsight_menu_risk_upper_bound"):
        states = {p["user"]: _initial_state(seed, stocks, first, 100000) for p in people}
        scored = {}
        for d, (orders, packet) in daily.items():
            widths = {n: sum(w * market[d][3][s] for s, w in t.items()) for n, t in orders.items()}
            for p in people:
                u = p["user"]
                recommendation = packet["recommended_by_allowance_bp"][str(round(10000*p["extra_volatility"]))]
                picked = recommendation if method == "premarket_selector" else min(widths, key=widths.get)
                states[u], _, scored[d,u] = execute_open(states[u], orders[picked], *market[d], p)
                if method == "premarket_selector":
                    choices["followed" if rows[d,u]["selected"] == picked else "overrode"] += 1
                else:
                    assert not rows[d,u]["volatility_hit"] or scored[d,u]["volatility_hit"]
        out[method] = summarize(scored)
        out["live_minus_" + method] = contrasts(scored, rows)
    assert out["premarket_selector"]["risk_hits"] == 863
    assert out["hindsight_menu_risk_upper_bound"]["risk_hits"] == 887
    out["original_B_cap20"] = summarize(original)
    out["live_minus_original_B_cap20"] = contrasts(original, rows)
    earlier = {(r["session"], r["user"]): r for r in
               json_read(ROOT / "research_runs/risk80/live/result.json")["account_days"]}
    out["three_option_model"] = summarize(earlier)
    out["live_minus_three_option_model"] = contrasts(earlier, rows)
    out["recommendations"] = dict(choices)
    out["constraint_violations"] = 0
    out["local_fallbacks"] = 0
    write(OUT / "audit.json", out)
    summary = {k: v for k, v in out.items() if k not in ("daily_choices", "choices_by_profile_group")}
    summary["shared_ledger_at_run_completion"] = json_read(OUT / "result.json")["shared_ledger"]
    write(OUT / "summary.json", summary)
    print(summary["live_menu"], summary["recommendations"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--budget", default="10")
    args = parser.parse_args()
    inputs, fingerprints, hashes = prepare()
    metadata = {
        "candidate_generation": "2024-25 frozen scaled selector, (12,8) proposal layout; "
            "all choices invest 80% in 2–5 stocks, 40% maximum single stock.",
        "allowed_source_fields": ["weights", "estimated_range", "smoothed_risk_hit_by_allowance_bp",
                                  "selector_score_by_allowance_bp", "recommended_by_allowance_bp"],
        "perturbation_before_first_call": "For each of 22 dates replace all current/future "
            "realized prices/ranges, all future HAR and future B signals. Recompute the published "
            "selector and require byte-identical full messages and schema in all five synthetic "
            "account batches. The separate model audit replicates actual rolling accounts and compares paid wires.",
        "five_test_payload_hashes_by_day": hashes,
        "retry_policy": "3000 completion tokens on the initial request and its first two retries; "
                        "after three invalid submissions allow a technical retry capped at 6000.",
    }
    run_window(*inputs, OUT, args.live, args.budget, fingerprints, instruction=PROMPT, menu=DESCRIPTION,
               extra=metadata, initial_limit=3000, repair_cap=6000)
    if args.live or args.audit:
        audit(inputs)


if __name__ == "__main__":
    main()
