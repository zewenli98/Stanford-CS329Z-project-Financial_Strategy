"""Print markdown tables from runs/goal_v1/summary.json (no model calls)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/goal_v1"
ARMS = [
    "buy_hold",
    "ew_monthly",
    "minvar_monthly",
    "legacy_maxret",
    "goal",
    "goal_legacy_mu",
    "goal_cash20",
]


def pct(x):
    return f"{100 * x:.1f}%"


def main(suffix=""):
    s = json.loads((OUT / f"summary{suffix}.json").read_text(encoding="utf-8"))
    calib = json.loads((OUT / f"calibration{suffix}.json").read_text(encoding="utf-8"))
    print(f"drawdown multiplier z = {calib['126']['z']:.3f} ({calib['126']['samples']} dev samples)\n")
    for h in (126, 252):
        print(f"### horizon {h}\n")
        print("| arm | n | success | 90% CI | hit | breach | mean ret | vol | mean MDD | turnover | cash |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for a in ARMS:
            v = s["by_arm"].get(f"{h}/{a}")
            if not v:
                continue
            ci = v["success_ci90"]
            print(
                f"| {a} | {v['n']} | {pct(v['success'])} | {pct(ci[0])}..{pct(ci[1])} | {pct(v['hit'])} | "
                f"{pct(v['breach'])} | {pct(v['mean_return'])} | {pct(v['mean_vol'])} | "
                f"{pct(v['mean_mdd'])} | {v['mean_turnover']:.2f} | {pct(v['mean_cash'])} |"
            )
        print()
        print("success rate by goal (rows T, cols D): buy_hold / legacy_maxret / goal / goal_cash20\n")
        ds = sorted({float(k.split('/D')[1]) for k in s["by_arm_goal"]}, reverse=True)
        ts = sorted({float(k.split('/T')[1].split('/')[0]) for k in s["by_arm_goal"]})
        print("| T \\ D | " + " | ".join(f"{d:.0%}" for d in ds) + " |")
        print("|---|" + "---|" * len(ds))
        for t in ts:
            cells = []
            for d in ds:
                vals = [
                    s["by_arm_goal"][f"{h}/{a}/T{t:.2f}/D{d:.2f}"]
                    for a in ("buy_hold", "legacy_maxret", "goal", "goal_cash20")
                ]
                cells.append(" / ".join(f"{100 * v['success']:.0f}" for v in vals))
            print(f"| {t:.0%} | " + " | ".join(cells) + " |")
        print()
        print("by onboarding feasibility flag (goal arm's drawdown check):\n")
        print("| arm | feasible | n | success | hit | breach |")
        print("|---|---|---|---|---|---|")
        for a in ARMS:
            for f in ("True", "False"):
                v = s["by_feasibility"].get(f"{h}/{a}/feasible={f}")
                if v:
                    print(
                        f"| {a} | {f} | {v['n']} | {pct(v['success'])} | {pct(v['hit'])} | {pct(v['breach'])} |"
                    )
        print()
    print("### risk model (next-20-session realized vs forecast, test starts)\n")
    print("| model/portfolio | n | QLIKE | median realized/forecast vol | exceed rate |")
    print("|---|---|---|---|---|")
    for k, v in s["risk_model"].items():
        print(f"| {k} | {v['n']} | {v['qlike']:.3f} | {v['median_vol_ratio']:.2f} | {pct(v['exceed_rate'])} |")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
