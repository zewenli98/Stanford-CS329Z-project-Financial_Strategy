"""Render the architecture study from its complete-month exports."""
# ruff: noqa: E501 -- Keep Markdown table rows and source links together in the report template.

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
LABELS = {
    "native_tools": "原生工具经理",
    "single": "整表、单次决策",
    "critic": "整表、决策后一次风险复核",
    "shuffled": "整表、单次决策、打乱行序",
}


def main():
    seeds = pd.read_csv(HERE / "by_seed.csv")
    pairs = pd.read_csv(HERE / "contrasts.csv")
    rows = [
        "# 呈现顺序与风险复核是否改变经理表现？",
        "",
        "重复使用 E1 的 Luna、十月 22 个交易日、50 类账户、冻结 B 预测及原生连续持仓模拟。"
        "原生经理可按需查股票；单次决策向同一批十个用户一次展示完整 100 行的盘前特征与指数摘要，直接返回权重。"
        "风险复核先用同一经理生成草稿，再由同一模型看草稿、预测加权振幅与每个用户的盘前估计上限，允许一次修正。"
        "A 的复核用历史股票振幅，B 用冻结预测，两者都只看已知的历史指数上限。行序实验在同一日期对两臂使用相同的固定随机排列，其他输入与单次经理一致。[预设方案](design.json)",
        "",
        "| 经理 | 完整重复数 | 条件 | 联合达标 | 风险达标 | 收益达标 | 现金 | 日均单边换手 | 回退 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for (v, arm), g in seeds.groupby(["variant", "arm"]):
        m = g.mean(numeric_only=True)
        values = " | ".join(
            f"{m[k]:.2f}%" for k in ["joint", "risk", "return_hit", "cash", "turnover", "fallback"]
        )
        rows.append(f"| {LABELS[v]} | {g.replicate.nunique()} | {arm} | {values} |")
    rows.extend(
        [
            "",
            "按同一重复编号配对，每个比较都要求两边覆盖十月全部 22 个交易日。下表的联合达标率差以百分点计，"
            "区间用 10,000 次整日配对抽样。每行列出实际纳入的重复数。[逐日账户与完整路径](account_days.parquet) · [净值、回撤和目标缺口](paths.csv)",
            "",
            "| 比较 | 指标 | 成对重复数 | 差值 | 95% 区间 |",
            "|---|---|---:|---:|---:|",
        ]
    )
    p = pairs[pairs.metric == "joint"]
    for r in p.itertuples():
        ref = LABELS.get(r.reference, "")
        name = LABELS[r.variant] + (" 相对 " + ref if ref else "")
        metric = {"A": "仅历史", "B": "提供预测", "B_minus_A": "预测增量 B−A"}[r.estimand]
        rows.append(
            f"| {name} | {metric} | {r.replicates} | {r.delta_pp:+.2f} | [{r.lo_pp:+.2f}, {r.hi_pp:+.2f}] |"
        )
    rows.extend(
        [
            "",
            "单次经理相对原生工具经理的比较，同时改变可见行数、交互方式与提交格式。复核相对单次经理的差异还会通过次日持仓和记忆累积。"
            "这些表只能评价相应程序在这段行情上的总体效果。预设的额外重复若缺少整月，主表仅计已完成的重复。"
            "两日预试的覆盖单列，不能解释为更多独立月份。[两日预试](two_day_pilots.csv) · [各重复](by_seed.csv) · [所有配对差异](contrasts.csv)",
            "",
            "各方案完整月的逻辑请求量包括复用的相同草稿；真实消费以共用的回执总账为准。"
            "同一研究账户的模型输入都在开盘前形成，建议权重由原版成交、回退和记忆机制执行。"
            "其他推理强度和其他提示改写仍需独立实验。[请求量](logical_usage.csv) · [实际账目](../budget.json)",
            "",
            "在项目环境运行 `score.py --from-frozen` 可从已保存账户表离线重算结果。",
        ]
    )
    (HERE / "README.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    short = HERE / "first_ten_contrasts.csv"
    if short.is_file():
        subset = pd.read_csv(short)
        paired = subset[(subset.metric == "joint") & (subset.seeds == "329+330")].set_index("contrast")
        native = paired.loc["native_tools_B_minus_A","delta_pp"]
        single = paired.loc["single_B_minus_A","delta_pp"]
        effect = paired.loc["single_minus_native_increment"]
        with (HERE / "README.md").open("a",encoding="utf-8") as out:
            out.write("\n十月头 10 个交易日有两次配对重复。在同样的账户、日期和重复编号中，"
                      f"原生工具经理的预测增量为 {native:+.2f} 个百分点，整表单次经理为 {single:+.2f}，"
                      f"两者的增量相差 {effect.delta_pp:+.2f} [{effect.lo_pp:+.2f}, {effect.hi_pp:+.2f}]。"
                      "这个窗口保留了月初持仓，不能把后半月效应外推成相同数值。"
                      "[补充窗口设计](replicate_coverage.json) · [按重复配对](first_ten_contrasts.csv) · "
                      "[4,000 个账户臂日](first_ten_accounts.parquet)\n")


if __name__ == "__main__":
    main()
