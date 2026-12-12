"""Report paired manager results alongside their unseeded historical reference."""
# ruff: noqa: E501

import json

import numpy as np
import pandas as pd
from design import HERE, ROOT, sha

NAMES = {
    "luna": "GPT-5.6 Luna",
    "4o-mini": "GPT-4o mini",
    "4.1-mini": "GPT-4.1 mini",
    "5-mini": "GPT-5 mini",
    "qwen32": "Qwen3 32B",
    "qwen235": "Qwen3 235B",
    "oss20": "GPT-OSS 20B",
    "gemini-lite": "Gemini 2.5 Flash Lite",
}


def ref():
    out = []
    for arm in ("A", "B0", "B"):
        p = ROOT / "tmp/rosina-optimization/research_runs/october_22" / (arm + "_free.json")
        native = json.loads(p.read_bytes())
        rows = native["strategy_account_days"]
        assert native["target_profiles"] == 50 and native["days"] == 22 and len(rows) == 1100
        out.append(
            dict(
                arm=arm,
                model=native["model"],
                basket_seed=native["seed"],
                manager_seed=None,
                days=22,
                account_days=1100,
                input_sha256=sha(p),
                joint=np.mean([r["both_hit"] for r in rows]),
                hit=np.mean([r["return_hit"] for r in rows]),
                risk=np.mean([r["volatility_hit"] for r in rows]),
            )
        )
    (HERE / "archived_reference.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    return out


def main():
    historical = ref()
    design = json.loads((HERE / "design.json").read_bytes())
    cards = json.loads((HERE.parent / "e6/model_cards.json").read_bytes())
    bill = json.loads((HERE / "billing.json").read_bytes())
    a = pd.read_csv(HERE / "arm_means.csv").set_index(["model", "arm"])
    c = pd.read_csv(HERE / "contrasts.csv")
    groups = pd.read_csv(HERE / "groups.csv")
    users = pd.read_csv(HERE / "user_comparison.csv")
    common = pd.read_csv(HERE / "common_exposure.csv").set_index(["model", "group", "metric"])
    controls = pd.read_csv(HERE / "paired_vs_controls.csv").set_index(
        ["model", "control", "metric"]
    )
    reliability = pd.read_csv(HERE / "reliability.csv").groupby("model").sum(numeric_only=True)
    coverage = []
    for model in design["models"]:
        stage = HERE / "local/full" / model
        for seed in design["replicate_ids"]:
            root = stage / str(seed)
            n = len(list(root.glob("2026*.json")))
            if root.is_dir():
                coverage.append(
                    dict(
                        model=model,
                        replicate_id=seed,
                        completed_sessions=n,
                        full_native_output=(root / "native.json").is_file(),
                    )
                )
    pd.DataFrame(coverage).to_csv(HERE / "coverage.csv", index=False)
    primary = c[(c.group == "all") & (c.metric == "joint")].set_index("model")
    models = [m for m in NAMES if m in primary.index]
    sig = [m for m in models if primary.loc[m, "p_holm_primary"] < 0.05]
    directions = []
    for sign, label in ((1, "increased it for "), (-1, "reduced it for ")):
        selected = [NAMES[m] for m in sig if sign * primary.loc[m, "delta_pp"] > 0]
        if selected:
            directions.append(label + ", ".join(selected))
    pos = sum(primary.loc[m, "delta_pp"] > 0 for m in models)
    lines = [
        "# Do premarket forecasts help different portfolio managers?",
        "",
        f"The replicated panel contains {len(models)} complete manager backbones. Each saw the same 22 "
        "October 2026 sessions and the same 50 target profiles under both arms, with three separately "
        "metered model replicates per arm. Each model contributes 3,300 paired profile-days. "
        "The resampling unit is one of the 22 market dates.",
        "",
        f"B’s estimated joint hit rate exceeded A for {pos} of {len(models)} backbones. "
        + (
            "After adjustment across models, forecast access "
            + " and ".join(directions)
            + " (Holm p < 0.05)."
            if sig
            else "Every Holm-adjusted primary paired test had p ≥ 0.05."
        ),
        "",
        "| Manager | A joint | B joint | B − A, pp (95% interval) | Seed SD, pp | Holm p | A / B risk hit | A / B return hit |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in models:
        p = primary.loc[m]
        x = a.loc[m, "A"]
        y = a.loc[m, "B"]
        lines.append(
            f"| {NAMES[m]} | {p.A:.2%} | {p.B:.2%} | {p.delta_pp:+.2f} [{p.lo_pp:+.2f}, {p.hi_pp:+.2f}] "
            f"| {p.seed_sd_pp:.2f} | {p.p_holm_primary:.3f} | {x.risk:.2%} / {y.risk:.2%} | "
            f"{x.hit:.2%} / {y.hit:.2%} |"
        )
    lines += [
        "",
        "A receives historical data and B also sees the frozen stock-level forecast and rank. "
        "The outcome is the fraction of account-days that meet both the return target and the range cap. "
        "Positive differences favor forecast access. User averages are taken within each replicate/date, "
        "then the three replicates are averaged within date. Each of 10,000 bootstrap draws with seed 329 "
        "resamples 22 entire paired dates. The table reports percentile intervals and centered two-sided "
        "bootstrap tests, with Holm adjustment across the primary model contrasts. The seed SD is the "
        "sample standard deviation of the three separate paired month effects. The CSV also includes "
        "five-session circular-block intervals for sensitivity to serial dependence. Both intervals "
        "condition on one selected market month and starting basket.",
        "",
        "![Manager joint-hit rates by seed, with deterministic portfolio references](model_panel.png)",
        "",
        "### Forecast-assisted managers against the 120-day rule",
        "",
        "| Manager B | B joint | 120-day pair joint | B − 120-day pair, pp (95% interval) | B − E2 forecast allocator, pp (95% interval) |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in models:
        pair, allocator = [
            controls.loc[(m, control, "joint")] for control in ("low120_pair", "FDA_low")
        ]
        lines.append(
            f"| {NAMES[m]} | {pair.B:.2%} | {pair.control_rate:.2%} | "
            f"{pair.delta_pp:+.2f} [{pair.lo_pp:+.2f}, {pair.hi_pp:+.2f}] | "
            f"{allocator.delta_pp:+.2f} [{allocator.lo_pp:+.2f}, {allocator.hi_pp:+.2f}] |"
        )
    lines += [
        "",
        "Each comparison pairs the same market date, account return hurdle and realized range cap. "
        "All methods use the same starting basket, zero fees and OHLC4 fills. The 120-day rule buys "
        "the two stocks with the smallest trailing average daily ranges at 40% each. The E2 allocator "
        "uses the same B signal as the manager. The intervals are secondary whole-date bootstrap "
        "intervals without a multiplicity correction. [All three deterministic controls and component hits](paired_vs_controls.csv)",
        "",
        "## Model behavior and execution",
        "",
        "| Manager | A / B mean cash | A / B common-exposure risk | B over estimated cap, 20d / native 60d | A / B order fallback | A / B joint at 5 bp |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m in models:
        x, y = a.loc[m, "A"], a.loc[m, "B"]
        eq = c[(c.model == m) & (c.group == "all") & (c.metric == "common_risk")].iloc[0]
        group = groups[(groups.model == m) & (groups.group == "all") & (groups.arm == "B")].iloc[0]
        lines.append(
            f"| {NAMES[m]} | {x.cash:.2%} / {y.cash:.2%} | {eq.A:.2%} / {eq.B:.2%} "
            f"| {group.forecast_over_cap:.2%} / {group.native_forecast_over_cap:.2%} "
            f"({int(group.accepted_submission_count):,} accepted) "
            f"| {x.fallback:.2%} / {y.fallback:.2%} | {x.joint5:.2%} / {y.joint5:.2%} |"
        )
    invested = groups[(groups.group == "all") & (groups.arm == "B")].set_index("model")
    conditional = ", ".join(
        f"{NAMES[m]} {invested.loc[m, 'invested_native_forecast_over_cap']:.1%} "
        f"({int(invested.loc[m, 'accepted_invested_submission_count']):,} orders)"
        for m in models
    )
    lines += [
        "",
        "The common-exposure analysis scales each account’s filled A and B stock weights to the lower "
        "of the two equity shares, preserving their within-stock mix. Both sides then have the same cash "
        "share and are scored against the original realized cap. The premarket utilization diagnostic "
        "weights each held name’s frozen forecast by its filled weight and compares their sum to the "
        "historical average index range plus the profile allowance, floored at zero. The registered "
        "allocator-compatible diagnostic uses 20 sessions. The original manager's index tool actually "
        "averages 60 sessions, so we independently verify that native cap and show both rates. The denominator "
        "contains accepted B submissions including explicit all-cash orders. A model can achieve a low "
        "breach rate by holding cash. The 5 and 10 bp replays fund both buys and sells from the portfolio "
        "and carry cash and shares forward through the month.",
        "",
        f"Among accepted B submissions that invested in at least one stock, the native estimated cap was exceeded "
        f"at the following rates: {conditional}. [All and invested-only submissions by risk group](groups.csv)",
        "",
        "### Stock selection at a shared starting book and matched stock exposure",
        "",
        "| Manager | Matched cash | A / B joint | B − A joint, pp (95% interval) | B − A risk, pp | B − A return hit, pp |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m in models:
        j = common.loc[(m, "all", "joint")]
        r = common.loc[(m, "all", "risk")]
        h = common.loc[(m, "all", "return")]
        lines.append(
            f"| {NAMES[m]} | {j.common_cash:.2%} | {j.A:.2%} / {j.B:.2%} | "
            f"{j.delta_pp:+.2f} [{j.lo_pp:+.2f}, {j.hi_pp:+.2f}] | {r.delta_pp:+.2f} | {h.delta_pp:+.2f} |"
        )
    lines += [
        "",
        "This supplementary attribution starts every date in the same equal five-stock basket at the prior close. "
        "At the OHLC4 fill, the A and B target mixes receive the smaller of 80%, each book’s observed stock "
        "exposure, and the maximum exposure that keeps either book’s largest stock at or below 40%. That "
        "last adjustment matters when fallback positions drift above the cap. If either mix is empty both "
        "hold cash after the fill. This preserves the original within-stock ratios while giving the books "
        "identical returns up to the fill. It values one day at a time, so its paired differences describe "
        "stock selection under matched conditions. The observed mixes themselves still depend on each arm’s "
        "previous holdings and model memory. [Account counts, risk and return effects by group](common_exposure.csv)",
        "",
        "| Manager | A / B confirmed $ per 1,000 | A / B Sharpe | A / B max drawdown | A / B gross monthly return | Users with B joint > A |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m in models:
        x, y = a.loc[m, "A"], a.loc[m, "B"]
        lines.append(
            f"| {NAMES[m]} | {x.confirmed_usd_per_1000_account_days:.3f} / "
            f"{y.confirmed_usd_per_1000_account_days:.3f} | {x.sharpe0:.2f} / {y.sharpe0:.2f} "
            f"| {x.max_drawdown0:.2%} / {y.max_drawdown0:.2%} | "
            f"{x.monthly_return0:.2%} / {y.monthly_return0:.2%} | "
            f"{users[users.model == m].B_better.sum()}/50 |"
        )
    lines += [
        "",
        "The wealth series starts all 50 accounts equally and averages their NAVs each day. "
        "Daily returns on this wealth series are used for Sharpe (252-day convention, zero risk-free rate), "
        "Sortino (root-mean-square negative daily return), drawdown from the running peak including "
        "the initial NAV, and Calmar (compounded annualized return divided by maximum drawdown). "
        "The three complete replicate statistics receive equal weight. Annualization from 22 sessions "
        "is sensitive to individual market days. [Account, execution and performance results](arm_replicates.csv)",
        "",
        "### Risk profiles and order validation",
        "",
        "| Manager | Joint B − A, cautious / aggressive, pp | Valid tool calls | Malformed arguments | Submitted portfolios over five names / over 40% in one name |",
        "|---|---:|---:|---:|---:|",
    ]
    effects = c[c.metric == "joint"].set_index(["model", "group"])
    for m in models:
        flags = reliability.loc[m].fillna(0)
        checked = int(flags.native_tool_events)
        correct = checked - int(flags.native_invalid_tool_events)
        cautious = effects.loc[(m, "cautious"), "delta_pp"]
        aggressive = effects.loc[(m, "aggressive"), "delta_pp"]
        lines.append(
            f"| {NAMES[m]} | {cautious:+.2f} / {aggressive:+.2f} | {correct / checked:.2%} "
            f"({correct:,}/{checked:,}) | {int(flags.get('unparseable_tool_arguments', 0)):,} "
            f"| {int(flags.get('raw_more_than_5_names', 0)):,} / {int(flags.get('raw_above_40pct', 0)):,} "
            f"of {int(flags.raw_portfolios):,} |"
        )
    lines += [
        "",
        "The profile split covers 10 cautious and 40 aggressive accounts. Validation counts combine both arms "
        "and all three runs. Rosina checks the schema and argument values of each tool event. Malformed raw "
        "argument strings count each provider tool call whose argument text could not be parsed as JSON. "
        "The last column counts proposed portfolios before native validation and clipping, including repeated "
        "submissions. [Full contrast table](contrasts.csv) · [Tool-level denominators](reliability.csv)",
        "",
        "![Cost and paired model effects](cost_and_benefit.png)",
        "",
        "## Routes, cost and controls",
        "",
        "| Model | Official listing date | Documented knowledge cutoff | Pinned route | Completed paired seeds |",
        "|---|---|---|---|---|",
    ]
    corr = pd.read_csv(HERE / "capability.csv").set_index("predictor")
    left, right = corr.loc["A_joint"], corr.loc["confirmed_cost_per_1000"]
    separate = corr.loc["A_joint_held_out_replicate"]
    loc = lines.index("## Routes, cost and controls")
    lines[loc:loc] = [
        f"Across {len(models)} manager backbones, Spearman’s rank correlation between the forecast "
        f"benefit and the A-only joint hit rate was {left.rho:+.2f} (exact permutation p "
        f"{left.exact_permutation_p:.3f}). The correlation with billed cost per 1,000 account-days "
        f"was {right.rho:+.2f} (p {right.exact_permutation_p:.3f}). These selected backbones span "
        "few model families. A-only hit rate also appears with a minus sign in B − A, which creates "
        "mathematical coupling. In a supplementary check, each model's A score in one held-out replicate "
        "was related to B − A in the two other replicates. Averaging the three rank correlations gave "
        f"{separate.rho:+.2f} (p {separate.exact_permutation_p:.3f}, permuting model labels jointly across folds). "
        "All replicates still share the same market dates. These associations do not establish a capability effect. "
        "[Backbone associations](capability.csv)",
        "",
    ]
    for m, s in design["models"].items():
        status = (
            ", ".join(
                str(v["replicate_id"])
                for v in coverage
                if v["model"] == m and v["full_native_output"]
            )
            or "—"
        )
        cutoff = cards.get(m, {}).get("cutoff") or "Unverified"
        lines.append(
            f"| {NAMES[m]} | {s['catalog_date']} | {cutoff} | {s['provider_tag']} | {status} |"
        )
    remaining = [v for v in coverage if not v["full_native_output"] and v["model"] == "gemini-lite"]
    if remaining:
        counts = ", ".join(
            f"{NAMES[v['model']]} seed {v['replicate_id']}: {v['completed_sessions']}/22"
            for v in remaining
        )
        lines.extend(
            [
                "",
                f"Interrupted native paths completed the following paired sessions: {counts}. "
                "The affected Gemini requests received repeated empty HTTP 502 gateway responses. "
                "Without a provider reply, later holdings and model memory cannot be reconstructed. "
                "Only fully observed dates appear in the auxiliary prefix file. The primary analysis "
                "requires all three complete replicates. [Partial-path daily scores](incomplete_daily.csv)",
            ]
        )
    lines += [
        "",
        "All model routes were registered using the official OpenRouter catalogue and endpoint "
        "listings. The displayed dates establish that each model was publicly listed before the "
        "evaluation month. The manufacturers document knowledge cutoffs for the four OpenAI managers "
        "and Gemini. The Qwen model cards leave the knowledge date unspecified. The receipts identify "
        "the provider and model, but do not establish an exact deployed weight revision. "
        "[Manufacturer model cards and cutoff sources](../e6/model_cards.json)",
        "",
        "Requested API seeds 329–331 are best effort. The basket seed was fixed at 329 in every run, "
        "with the native user grid, the same five starting stocks and $100,000 per account, no fees, "
        "40% per-stock maximum and opening/high/low/closing mean fill. Each monthly arm carried its "
        "own holdings, cash and memory through time. The provider-default reasoning setting and native "
        "8,000-token maximum were retained. [Dated route, parameter and price snapshot](catalog.json) · "
        "[Admission decisions and release sources](route_decisions.json)",
        "",
        f"New E1 receipts confirm ${bill['confirmed_usd']:.6f}, and ${bill['unresolved_or_pending_usd']:.6f} "
        f"remains reserved at this snapshot. The registered ceiling was ${bill['initial_hard_cap_usd']:.2f}. "
        "It was reduced in stages to $28.50 during the paid runs. The ledger ceiling at this reporting "
        f"snapshot is ${bill['hard_cap_usd']:.2f}. "
        "The per-request time measures include the complete HTTP wait. Their sum measures worker "
        "time. Parallel execution reduces elapsed wall time. "
        "[Token, latency and cost accounting](usage.csv) · [Billing reconciliation](billing.json)",
        "",
        "The historical unseeded rerun on the same signal is reported separately. Its A, B0 and B "
        "risk-hit rates were "
        + ", ".join(f"{r['risk']:.2%}" for r in historical)
        + ". The corresponding "
        "joint rates were " + ", ".join(f"{r['joint']:.2%}" for r in historical) + ". "
        "The replicated comparisons use fresh seeded runs. [Archived comparison](archived_reference.json)",
        "",
        "Raw export identifiers are opaque simulated accounts. Model outputs pass through Rosina’s "
        "original validation, weight limits and hold-on-invalid behavior. The risk statistic is the "
        "stock-weighted individual range, so cross-stock intraday diversification is absent. Stock "
        "membership was frozen in September 2026. The common market path and small set of backbones "
        "limit extrapolation to other months or model families. [Procedure checks](procedure.csv) · "
        "[Failure types](reliability.csv) · [Risk groups](groups.csv) · [Individual profiles](user_comparison.csv) · "
        "[Seed completion and prefixes](coverage.csv)",
        "",
        "To reproduce the analysis offline, run `verify_portable.py` against the published orders, market bars and "
        "account rows, followed by `analyze.py`, `common_exposure.py` and `figures.py`. `prepare.py` also performs an independent "
        "rebuild from the local native orders and portfolio reports. The order file retains the original "
        "stock targets and fallback flags. [Account-days and 0/5/10-bp scores](account_days.parquet) · "
        "[Orders](orders.parquet) · [Portable replay checks](replay_audit.json) · [Native inputs and validation](audit.json)",
        "",
        "For the complete locally retained request, response, tool and order records, use the two SQLite "
        "databases and the query by simulated account, seed and date. [Trace archive and query](trace_archive.md) · "
        "[Preservation counts and checksums](trace_audit.json)",
        "",
    ]
    (HERE / "README.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    main()
