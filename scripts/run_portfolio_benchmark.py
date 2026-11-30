"""Summarize paired next-open portfolios in a saved rebalance report without inference."""

import argparse
import json
from pathlib import Path

from financial_strategy.portfolio.paired import comparison, skill_summary

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report", type=Path, default=ROOT / "runs/llm_portfolio_next_open.json"
    )
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    if not report.get("strategy_account_days"):
        parser.error(
            "This report predates the paired next-open experiment; use a new rebalance report."
        )
    print(
        json.dumps(
            {
                "strategy_comparison": comparison(report["strategy_account_days"]),
                "forecast_skill": skill_summary(report["forecast_skill_by_session"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
