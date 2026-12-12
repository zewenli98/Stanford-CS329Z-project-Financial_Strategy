"""Render the audit tables from the frozen, machine-readable evidence."""
# Long localized Markdown paragraphs and table rows are kept as complete strings.
# ruff: noqa: E501

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def report():
    result = json.loads((HERE / "results.json").read_bytes())
    native = result["archive_comparison"]
    tagged = result["published_impact_label_comparison"]
    periods = result["full_evidence_archive"]["periods"]
    funnel = result["post_midpoint_funnel"]
    stops = result["worker_stop_reasons"]
    broad = periods["2024_to_2026"]
    fixed_ci = broad["paired_date95_B0_minus_mean20"]
    earlier_ci = broad["paired_date95_prior_event_minus_mean20"]
    missing = [d for s in result["sources"] for d in s["missing_research_dates"]]
    partial = (
        "待归档的触发日为 " + "、".join(missing) + "。这些日期未计入。"
        if missing
        else "这些月份的所有符合条件的触发日均已归档。"
    )

    text = [
        "# 财报日振幅预测与证据审核",
        "",
        "最终演示第 11 页第一项是 **Scale multi-quarter earnings power**，要求把 2026 年 9–10 月以外的财报季加入第 9 页的 25 胜、16 负检验。第二项是隔离代理相对财报基线的信号。较早的中期演示第 8 页第一项是 **Audit the rejection funnel**。本页前两节检验最终演示的第一项，末节复核中期演示。[仓库中的发表结果](../../../docs/adaptive-range-v1.md)",
        "",
        "## 模型修改有多少次降低了误差？",
        "",
        "观察单位是股票－交易日。目标是当日常规交易时段的（最高价−最低价）/最低价。三个预测依次为前 20 个交易日的平均振幅（历史），该均值按财报时间放大（B0，前收盘后 1.86 倍、当日开盘前 2.17 倍），以及根据原生证据流程修订后的预测（B）。平均绝对误差（MAE）取所有合格股票－日的绝对偏差平均值，数值以比例记，0.01 代表一个百分点。胜负只在 B 实际修改 B0 的股票－日上计算。若修改使误差相等则记平，符号检验剔除平局。",
        "",
        "| 财报样本 | 日期 | 股票－日 | 历史 MAE | B0 MAE | B MAE | 改善 / 恶化 | 双侧符号 p | B−B0 MAE，日期聚类 95% 区间 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        "| 发表值，2026/09–10 | 22 | 77 | .0281 | .0149 | .0146 | 25 / 16 | .211 | 原始逐日预测未保存于所用面板 |",
    ]
    names = {
        "new_dates_only": "新增月份，剔除发表窗口",
        "published_months_rerun": "发表窗口重跑",
        "all_available": "所有已归档重跑",
    }
    header = text[-3:-1]
    text[-3:-3] = [
        "**发表评分口径。** 按事后确认的财报影响日期给股票－日分组，包括 09:00 后才出现的公告。预测在 09:00 冻结，晚到公告不会得到财报倍数。",
        "",
    ]
    for convention in [tagged, native]:
        if convention is native:
            text.extend(
                ["", "**盘前可见财报。** 下表把评分也限于截止前已收到的财报。", "", *header]
            )
        for key in [*names, *sorted(k for k in convention if k[:4].isdigit())]:
            r = convention[key]["earnings"]
            lo, hi = r["paired_date_bootstrap95"]
            text.append(
                f"| {names.get(key, key)} | {r['dates']} | {r['stock_days']} | {r['mae_mean20']:.5f} | {r['mae_B0']:.5f} | {r['mae_B']:.5f} | {r['improved']} / {r['worsened']} | {r['exact_two_sided_sign_p']:.3f} | {r['delta_mae_B_minus_B0']:+.6f} [{lo:+.6f}, {hi:+.6f}] |"
            )
    new = native["new_dates_only"]["earnings"]
    recent = native["published_months_rerun"]["earnings"]
    allr = native["all_available"]
    publication = tagged["published_months_rerun"]
    legacy_later = result["published_label_deterministic_baselines"]["2024_to_2026"]
    text += [
        "",
        f"按发表评分口径重算，财报股票的历史 / B0 MAE 为 {publication['earnings']['mae_mean20']:.8f} / {publication['earnings']['mae_B0']:.8f}，四舍五入重现投影片 .0281 / .0149。其他股票为 {publication['non_earnings']['mae_mean20']:.8f} / {publication['non_earnings']['mae_B0']:.8f}，全体为 {publication['all']['mae_mean20']:.8f} / {publication['all']['mae_B0']:.8f}，全部六项均匹配原表。晚到公告仅改变评估分组；没有把此信息回填给当天模型。[按发表口径逐股票复算](published_convention_panel.parquet)",
        "",
        f"新增月份包括 2025 年 6、10、12 月和 2026 年 8 月。{partial} 新增样本中，{new['stock_days']} 个财报股票－日有 {new['changed']} 个发生修订。修订增量的均值区间包含零。发表窗口重跑中有 {recent['stock_days']} 个合格股票－日，实际修订 {recent['changed']} 个，方向也与发表值不同。模型重跑、版本与档案重建以及下列截止时间差异均可能影响结果。原作只提供汇总，本表把原始 25/16 保留为单独一行。",
        "",
        f"按最终演示的三个股票分组，所有已归档重跑覆盖 {allr['all']['stock_days']:,} 个股票－日。财报外的 {allr['non_earnings']['stock_days']:,} 行 MAE（历史 / B0 / B）为 {allr['non_earnings']['mae_mean20']:.5f} / {allr['non_earnings']['mae_B0']:.5f} / {allr['non_earnings']['mae_B']:.5f}。全体为 {allr['all']['mae_mean20']:.5f} / {allr['all']['mae_B0']:.5f} / {allr['all']['mae_B']:.5f}。发表值对应 2,123 行的 .0076 / .0076 / .0076 与 2,200 行的 .0083 / .0079 / .0079。",
        "",
        "配对方法：同一股票、同一目标日比较 B 与 B0。符号检验在改善与恶化等可能、且非平局修订彼此独立的假设下，用二项分布计算双侧概率。同日股票可能相关，所以另按目标日有放回地抽 10,000 次，每次保留该日所有股票，再计算合并后逐股票－日平均的 B−B0 误差差，取 2.5% 和 97.5% 分位数（种子 329）。负值表示 B 误差较小。区间考虑日内相关性，未覆盖跨日序列相关或同一模型重新抽样的不确定性。小样本月份区间仅作描述。",
        "",
        "为什么仍然难以分辨小幅增益？以原表的 25/41 仅作为假设的真实改善概率，并假设每次修改相互独立。在 5% 双侧水平，41 次修改只能在改善数不超过 13 或不少于 28 时拒绝胜负等可能假设。按真实概率 25/41 把两个尾部的二项概率相加，检验力为 21.3%。遍历样本量并对每个样本量重新确定拒绝界限，首次达到 80% 检验力需要 162 次有胜负的独立修改（80.3%）。同日修改相关时，有效独立信息会减少。这个演算用于理解修订数与估计精度，不把发表胜率当作确定效果。",
        "",
        "## 财报资格与季度覆盖",
        "",
        f"采用发表评分发布日标签，2024 年至 2026 年 10 月共有 {legacy_later['stock_days']:,} 个有价格与预测的财报股票－日，分布在 {legacy_later['date_count']} 天。历史、固定 B0、仅校准于较早财报的预测 MAE 依次为 {legacy_later['mae_mean20']:.5f}、{legacy_later['mae_B0']:.5f}、{legacy_later['mae_earlier_events']:.5f}。[发表评分口径逐季数值](published_convention_by_quarter.csv)",
        "",
        "每个目标日以纽约证券交易所日历核对前一交易日收盘和当日开盘。财报必须是 SEC 8-K Item 2.02，并落在（前收盘，当天开盘前 30 分钟］。常规截止为美东 09:00。使用未过滤的 impact_session 标签可得发表窗口的 22 天、77 个股票－日。两份文件在 09:00 之后出现：TSLA 于 2026-10-02 09:04:26、C 于 2026-10-13 10:09:22。剔除后为 21 天、75 个股票－日，10 月 2 日整日因没有其他合格财报退出。这解释标签覆盖差异；原始 41 个修订的逐行标识不可从发表表恢复。",
        "",
        "下表使用所有已保存且有价格标签的合格财报，包括缺完整 100 股研究面板的早期年份。固定倍数用到 2026 年 8 月的数据，因此 2026 年 9 月以前的 B0 误差是回顾值。同时展示严格按时间更新的历史倍数：每个财报日仅用此前日期、按公告时段分组的已实现振幅/历史预测比，以历史预测为权重求加权中位数；同一日期全部评分后才更新，没有同类记录时优先用另一时段、再回退到 1。这里每个事件都有已实现目标。2024 年的 371 个财报股票－日均有数值基线，当前档案没有同协议的 2024 年原生研究修订，故无法扩充该年的 B 胜负样本。",
        "",
        "| 期间 | 日期 | 股票－日 | 历史 MAE | 固定 B0 MAE | 仅用较早财报的倍数 MAE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, label in (
        ("all", "2023-10-25 至 2026-10-30"),
        ("2024_to_2026", "2024–2026（至 10 月）"),
        ("pre_sept_2026", "固定倍数校准范围内"),
        ("post_calibration", "固定倍数校准后"),
    ):
        p = periods[k]
        text.append(
            f"| {label} | {p['dates']} | {p['earnings_stock_days']} | {p['mae_mean20']:.5f} | {p['mae_B0']:.5f} | {p['mae_prior_event_model']:.5f} |"
        )
    with (HERE / "multiplier_by_quarter.csv").open(encoding="utf-8", newline="") as stream:
        for p in csv.DictReader(stream):
            text.append(
                f"| {p['quarter']} | {p['dates']} | {p['stock_days']} | {float(p['err_mean20']):.5f} | {float(p['err_B0']):.5f} | {float(p['err_prior_event_model']):.5f} |"
            )
    text += [
        "",
        "固定倍数在 13 个有记录的季度中有 12 个降低了 MAE。2025 年第二季度方向相反（.01770 → .03214），动态倍数的 MAE 同样回升至 .03030。冻结的标普 100 成分会带来存活偏差，2023 年第四季度和 2026 年第四季度覆盖不完整。即便在 2026 年 9 月以后，早前研究也使用过这些日期；这里没有独立、事先封存的新测试集。研究面板集中在六个选定月份，无法从 13 个季度的 B0 证据推断 13 个季度的 B 修订效果。",
        "",
        "该季度反例集中在 4、5 月。4 月的 51 个财报股票－日中，固定 B0 平均预测 8.18%，实际振幅平均 5.09%，MAE 由历史预测的 1.64 个百分点升至 3.59。5 月的 36 个股票－日中，固定 B0 平均预测 6.95%，实际振幅平均 4.58%，MAE 从 1.77 升至 2.89 个百分点。6 月仅 6 个股票－日，乘数改善了 MAE（2.89 至 1.98 个百分点）。这为季平均变化给出了具体来源。",
        "",
        f"单看 2024–2026 年的 {broad['earnings_stock_days']:,} 行，固定倍数相对历史预测的 MAE 差为 {broad['mae_B0'] - broad['mae_mean20']:+.5f}，同日聚类 95% 区间 [{fixed_ci[0]:+.5f}, {fixed_ci[1]:+.5f}]。仅用较早财报的倍数相对历史的 MAE 差为 {broad['mae_prior_event_model'] - broad['mae_mean20']:+.5f}，区间 [{earlier_ci[0]:+.5f}, {earlier_ci[1]:+.5f}]。两项均固定已有预测后按日期重抽，未在抽样中重新拟合倍数。",
        "",
        "## 研究问题到前十名单",
        "",
        "中期演示的原表覆盖 2026-07-16 至 08-26 共 30 个日期，逐日配对基线与情景方法。82 次研究问题尝试，有 30 个问题通过证据解决。记录到 30 张新的不同已接纳卡片和 47 次卡片拒绝；37 次预测更新尝试产生 18 次预测改变。按股票代码直接比较前十排序，3 个日期顺序变化，其中 1 个日期有成分进出。20 天因输入大小上限停下，10 天达到批次上限；这是每个交易日的最终停止原因。模型尝试、调用与失败字段独立记账（477、456、22）。主要拒绝标签为数值事实无支持 20 次、实体不一致 19 次、语义警告 7 次、缺证据 6 次。单次拒绝可有多个标签，警告也会随拒绝一起保存。[中期原始报告](../../../results/first30_2026-11-06/adaptive/report.json) · [全部拒绝原因](midpoint.json)",
        "",
        f"随后采用财报触发的原生重跑，在 {allr['all']['dates']} 天每天询问 100 个候选股票，共 {funnel['questions']:,} 个问题。最终停止原因中，{stops.get('INPUT_LIMIT_EXCEEDED', 0):,} 个问题触发输入字节大小限制，{stops.get('WORKER_MODEL_LIMIT', 0)} 个达到本次分工的模型调用上限，{stops.get('archive_insufficient', 0)} 个报告档案不足，{stops.get('repair_rejected', 0)} 个修复后仍被拒绝，{stops.get('no_card', 0)} 个没有卡片。接受证据解决了 {funnel['resolved_questions']} 个问题。另有 {funnel['rejected_submissions']} 次卡片拒绝记录，包含同一卡片的重试；可与其他问题结局交叉。{funnel['accepted_cards']} 张已接纳卡中，{funnel['cited_accepted_cards']} 张在实际改变的预测中被引用。全体 {funnel['changes']} 个改变中 {funnel['changes_with_cited_card']} 个附有已接纳卡，{funnel['earnings_revised']} 个来自发布财报的当事公司。前十顺序在 {funnel['top10_order_changed']} 天改变，前十成分在 {funnel['top10_membership_changed']} 天改变。两个时期的停止字段分别按日期和问题计数，不能当成同一口径的转化率。[逐日计数](funnel_by_date.csv) · [全部停止原因与卡片标签](results.json)",
        "",
        "## 复算",
        "",
        "本次追加分析使用冻结的预测、财报和逐日记录，全部离线完成。",
        "",
        "在仓库 Python 环境运行 `python -B research/rosina_main_study/funnel/audit.py`。此命令仅读取本地归档，校验来源面板和原生运行的 SHA-256、每个触发日 100 个不同问题、交易日时间界限、原生输出和合并面板预测以及数值基线一致性。可从逐股票文件重算符号检验和误差。[研究日预测及评分](revised_panel.parquet) · [全部可见财报与确定性预测](all_visible_earnings.parquet) · [机器可读结果与来源哈希](results.json)",
    ]
    (HERE / "README.md").write_text("\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    report()
