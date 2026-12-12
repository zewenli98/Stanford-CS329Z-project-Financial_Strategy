"""Update the observed-month comparison directly from paired account-level summaries."""
# ruff: noqa: E501 -- Complete Markdown rows and sentences are rendered into the evidence table.

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


def records(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    data = records("month_pairs.csv")
    paired = [
        r for r in data if r["comparison"] == "Rosina_B_minus_low120" and r["metric"] == "joint"
    ]
    sample = "seven_native" if any(r["sample"] == "seven_native" for r in paired) else "six_native"
    free = {
        r["month"]: r
        for r in paired
        if r["sample"] == sample and r["protocol"] == "native_free_cash_0bp"
    }
    fixed = {r["month"]: r for r in paired if r["protocol"] == "matched_cash20_5bp"}
    marker = [
        "| 完整月份 | 交易日 | Rosina B 联合达标 | 120 日两股联合达标 | 原版差，百分点 | "
        "双方固定 20% 现金及 5 基点的差 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for month in sorted(free):
        r = free[month]
        with_fees = (
            f"{float(fixed[month]['delta_pp']):+.2f}" if month in fixed else "无同协议经理路径"
        )
        marker.append(
            f"| {month} | {r['sessions']} | {float(r['first_pct']):.2f}% | {float(r['second_pct']):.2f}% "
            f"| {float(r['delta_pp']):+.2f} | {with_fees} |"
        )
    pooled = {
        r["metric"]: r
        for r in records("native_pooled.csv")
        if r["sample"] == sample and r["protocol"] == "native_free_cash_0bp"
    }
    jr, rr, hr = [pooled[k] for k in ("joint", "risk", "return_hit")]
    marker.extend(
        [
            "",
            f"按交易日合并，{len(free)} 个完整月份共有 {jr['sessions']} 个交易日、"
            f"{int(jr['paired_accounts']):,} 个配对账户日。Rosina B 相对两股规则的联合达标率差为 "
            f"**{float(jr['delta_pp']):+.2f} 个百分点**，95% 区间 [{float(jr['lo_pp']):+.2f}, {float(jr['hi_pp']):+.2f}]。"
            f"风险达标率差为 {float(rr['delta_pp']):+.2f}，收益达标率差为 {float(hr['delta_pp']):+.2f}。"
            "区间在各月内对整日配对抽样，条件是这些市场月份已经给定。"
            "前六个月另有固定现金和费用的真实经理路径。[按日合并及三项区间](native_pooled.csv) · "
            "[以月等权及逐月留一检验](month_stability.csv)",
        ]
    )
    p = HERE / "README.md"
    first, rest = p.read_text(encoding="utf-8").split("<!-- month-table -->", 1)
    _, tail = rest.split("<!-- end-month-table -->", 1)
    p.write_text(
        first + "<!-- month-table -->\n" + "\n".join(marker) + "\n<!-- end-month-table -->" + tail,
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
