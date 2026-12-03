"""Summarize paired portfolio decisions in a saved rebalance report without inference."""

import argparse
import json
from pathlib import Path

from financial_strategy.portfolio.alternatives import alternative_summary, alternative_table
from financial_strategy.portfolio.paired import comparison, goal_table, skill_summary
from financial_strategy.portfolio.procedure import procedure_table

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report", type=Path, default=ROOT / "runs/llm_portfolio_next_open.json"
    )
    parser.add_argument("--json", action="store_true", help="Print all available diagnostics as JSON")
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    if not report.get("strategy_account_days"):
        parser.error(
            "This report predates the paired portfolio experiment; use a new rebalance report."
        )
    result = comparison(report["strategy_account_days"], seed=report.get("seed", 0))
    rows = report["strategy_account_days"]
    alternatives = alternative_summary(rows) if any("alternatives" in r for r in rows) else {}
    if args.json:
        diagnostics = {"strategy_comparison": result}
        if alternatives:
            diagnostics["alternative_comparison"] = alternatives
        if "forecast_skill_by_session" in report:
            diagnostics["forecast_skill"] = skill_summary(report["forecast_skill_by_session"])
        diagnostics["procedure"] = {
            "benchmarks": (report.get("procedure") or {}).get("benchmarks") or []
        }
        diagnostics["research_procedure"] = {
            "benchmarks": (report.get("research_procedure") or {}).get("benchmarks") or []
        }
        print(json.dumps(diagnostics, indent=2))
    else:
        print(goal_table(result))
        print(
            procedure_table(
                [
                    ("Portfolio procedure accuracy", (report.get("procedure") or {}).get("benchmarks") or []),
                    (
                        "Research procedure accuracy",
                        (report.get("research_procedure") or {}).get("benchmarks") or [],
                    ),
                ]
            )
        )
        if alternatives:
            print(alternative_table(alternatives))


if __name__ == "__main__":
    main()
