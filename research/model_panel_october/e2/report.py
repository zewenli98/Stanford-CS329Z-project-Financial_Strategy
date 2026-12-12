"""Produce October table with whole-day uncertainty and the E2 results note."""
# Keep reader-facing Markdown paragraphs together.
# ruff: noqa: E501

from math import sqrt

import numpy as np
import polars as pl
from engine import HERE, PROTOCOLS


def main():
    d = pl.read_parquet(HERE / "daily.parquet")
    oct = d.filter(pl.col("month") == "2026-10")
    rows = []
    for (method, signal, protocol), g in oct.group_by("method", "signal", "protocol"):
        g = g.sort("date")
        row = dict(
            method=method,
            signal=signal,
            protocol=protocol,
            days=g.height,
            account_days=g.height * 50,
            cost_per_1000_accounts=0,
            invalid_fraction=0,
        )
        draws = np.random.default_rng(329).integers(g.height, size=(10000, g.height))
        for k in ("joint", "risk", "return_hit", "cash", "turnover", "implied_breach"):
            a = g[k].to_numpy()
            row[k] = a.mean()
            row[k + "_lo"], row[k + "_hi"] = np.quantile(a[draws].mean(1), [0.025, 0.975])
        r = g["portfolio_return"].to_numpy()
        nav = np.r_[1, np.cumprod(1 + r)]
        row.update(
            sharpe=sqrt(252) * r.mean() / r.std(ddof=1),
            max_drawdown=float((nav / np.maximum.accumulate(nav) - 1).min()),
            terminal_return=nav[-1] - 1,
        )
        rows.append(row)
    main_table = pl.from_dicts(rows).sort("protocol", "method", "signal")
    main_table.write_csv(HERE / "october_main_table.csv")
    summary = pl.read_csv(HERE / "summary.csv")
    sections = [
        "# Forecast-aware allocation without an LLM",
        "",
        "Over the six matched months (129 sessions, 50 profiles), the lowest-range allocator using the same B forecasts exceeded the native B manager’s joint hit rate by **6.22 percentage points** with free cash and zero fees (paired 95% interval +2.06 to +10.45). With both strategies required to invest 80% at a 5 bp fee, its difference was **+0.67 points** (−3.27 to +4.76). The beta/range allocator’s corresponding differences were **+9.95** (+4.15 to +15.86) and **−4.29** (−9.33 to +0.82). Cash discretion changes this comparison materially. These six frozen months support competitive deterministic allocation on this grading objective. They do not establish a general model advantage or its absence. [Paired results by outcome](paired_vs_manager.csv)",
        "",
        "## October 2026",
        "",
        "Each entry below is the mean across the same 22 sessions and 50 profiles. The October machine-readable main table also reports absolute day-bootstrap intervals for all three hit rates, average-account daily Sharpe (annualized using 252 sessions and zero risk-free rate), maximum drawdown and transaction measures. Generation cost for the allocator is zero; rows conditioned on B inherit its upstream inference cost. Oracle rows consume the realized target-day ranges and are retrospective diagnostics. [October main table](october_main_table.csv)",
        "",
        "| Policy | Input | Cash protocol | Joint | Risk | Return | Fill cash | Turnover |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in main_table.iter_rows(named=True):
        if row["signal"] not in ("none", "H20", "B", "oracle") or (
            row["method"] == "inverse100" and row["signal"] != "H20"
        ):
            continue
        sections.append(
            "| {} | {} | {} | {} |".format(
                row["method"],
                row["signal"],
                "free, 0 bp" if row["protocol"] == PROTOCOLS[0] else "20%, 5 bp",
                " | ".join(
                    f"{100 * row[k]:.2f}%"
                    for k in ("joint", "risk", "return_hit", "cash", "turnover")
                ),
            )
        )
    sections += [
        "",
        "## All 35 full months",
        "",
        "H20, an oracle for the realized range and the references cover January 2024–November 2026. The SEC snapshot ends in October 2026, so B0 covers 34 full months and 711 sessions; November’s locally stored default multipliers are excluded. Native B covers six months with signed complete 100-stock forecast panels. The table below uses only H20 or the price-only references; the summary file reports the actual number of dates and months for each signal. [All scopes](summary.csv)",
        "",
        "| Policy | Protocol | Sessions | Joint | Risk | Return | Cash |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in summary.filter(
        (pl.col("scope") == "available_full_months") & pl.col("signal").is_in(("H20", "none"))
    ).iter_rows(named=True):
        sections.append(
            "| {} | {} | {} | {} |".format(
                r["method"],
                "free, 0 bp" if r["protocol"] == PROTOCOLS[0] else "20%, 5 bp",
                r["dates"],
                " | ".join(f"{100 * r[k]:.2f}%" for k in ("joint", "risk", "return_hit", "cash")),
            )
        )
    sections += [
        "",
        "## Construction and temporal controls",
        "",
        "Both FDA rules select 2–5 of the same frozen index constituents and cap each name at 40%. The estimated personal cap is the preceding 20-session average S&P 500 high–low range plus the user’s offset, floored at zero. The grader uses the actual index range and the original user’s excess-return requirement. Fifty target pairs collapse to seven distinct risk offsets for the allocator: users with the same risk offset receive identical weights, and can score differently because their relative-return hurdles differ.",
        "",
        "**FDA-low** takes the lowest k predicted ranges and splits equity equally. Free equity is bounded by 100%, by 40% times k and by κ × personal cap divided by the selected mean range. Fixed cash forces equity to 80%, removing the scaling channel. **FDA-beta** estimates beta from the previous 120 stock/index daily close-to-close returns, takes the k highest beta/range names, then spends its range budget in priority order. The free rule reserves up to 1% for each of the two leading names so a small budget still obeys the minimum holding count. For the fixed mandate, we form the lowest-range feasible 80% book within those candidates and interpolate toward the highest-priority feasible 80% book while the risk budget permits. If the least-risk candidate book already exceeds the estimated cap, it is retained and the breach is counted. When k=2, fixed 80% and a 40% name cap force exactly 40/40. FDA-beta targets benchmark exposure per unit of predicted range; it has no explicit expected-alpha prediction. [Registered definitions](design.json)",
        "",
        "The original split spans 2023-11-01–2026-07-15. A common 120-return warm-up left 640 usable training sessions beginning 2023-12-22. Each strategy/protocol searches k=2,3,4,5 and κ=0.5,0.75,1,1.25,1.5,2 on H20, maximizing total joint hits over the 50 original profiles. Ties prioritize κ nearest one, then smaller k and smaller κ. Every month uses only training dates preceding its first session. Fewer than 20 earlier eligible dates trigger the registered defaults. For months from August 2026 all selections use the final July 15 training cutoff. The walk-forward guard prevents shopping on the 2024/2025 evaluation months. Historical B0 still uses fixed coefficients calibrated through August 2026; revised B also reflects a later model. The freeze-date September 2026 universe adds survivorship bias. [Training scores](training_grid.csv) · [Monthly parameters](frozen_parameters.csv)",
        "",
        "Inverse-volatility weights eligible stocks by reciprocal trailing 120-close return standard deviation. Its free-cash version scales the basket to the user’s forecast budget with κ=1. Fixed 80% removes that scaling, so changing its range signal cannot change holdings. Daily equal weights cover all eligible stocks; both broad-market references intentionally exceed the five-name limit. The free buy-and-hold book leaves the original five holdings untouched, and the fixed-cash version preserves relative shares within that basket while restoring the 80% equity sleeve. The 120-session low-range pair is fixed 40/40 in both protocols. Days before index membership, model release and previous research inspection are included in labeled retrospective results.",
        "",
        "Each month starts with the reference stratified five-stock basket, 20% in each name, marked at the previous close. All strategies carry holdings between sessions and fill at OHLC4, the simulated mean of open/high/low/close. The previous portfolio earns the gap to the simulated fill. Fees per dollar bought or sold come from investable NAV before that day’s target position earns its fill-to-close return. Daily index returns use the price index. Individual ranges use (high−low)/low; the grader takes their fill-weighted sum. The oracle reveals only realized constituent ranges; market direction, overnight gains on the old book, user's return hurdle and index cap still constrain outcomes. Improving range forecasts therefore need not increase joint targets monotonically.",
        "",
        "All six month/date/profile controls and both independently archived 731-session low-range references match for returns and hits. The 35-month reference additionally matches portfolio range and turnover within 2×10⁻¹². As a separate input check the H20 rolling mean reconstructed from the portfolio market differs from the frozen research-side H20 by at most 0.0000018 in ratio units; the allocator takes the exact research-side values. Confidence intervals versus native B resample whole dates within each observed month, keeping all matched users and all arms paired, 10,000 draws with seed 329. They describe within-month sampling uncertainty, not uncertainty over newly sampled months. [Audit and source hashes](audit.json)",
        "",
        "An independent scalar implementation reselected stocks and recomputed each trade from dollar holdings with a bisection solution for transaction fees. It matched every risk, return, and joint outcome across all 17,600 October decisions (50 profiles × 22 sessions × 4 signals × 2 rules × 2 protocols). The maximum absolute error in returns, scored ranges, turnover, cash weights or concentration was 1.11×10⁻¹³. [Independent verification](scalar_verification.json)",
        "",
        "## Common-state E3 controls",
        "",
        "The same two allocators are also replayed on 31 native earnings sessions from August–October 2026. Each day resets to the identical five shares at 16% each plus 20% cash, fills with 20% ending target cash and incurs zero fees. The E2 decision uses its registered 20-day index cap even though the native E3 LLM context has a 60-day index history summary. Signals and outcomes are identical to E3. These independent one-day counterfactuals have a different starting book from the continuous E2 monthly results. [Placebo and oracle curve](e3_overlay.csv) · [Per-day results](e3_overlay_daily.csv) · [Exact input and price checks](e3_audit.json)",
        "",
        "## Reproduction",
        "",
        "From the repository root, run the project Python environment on `research/model_panel_october/e2/run.py`, then `e3_overlay.py` and `report.py` from the same directory. The scripts use the original archived data and local frozen inputs. [Account-level results](account_days.parquet) contain all 0/5/10 bp fee sensitivities for the same selected targets, including the cash/weight path changes caused by those trades. [Per-day results](daily.parquet) aggregate the 50 users equally.",
    ]
    (HERE / "README.md").write_text("\n".join(sections) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
