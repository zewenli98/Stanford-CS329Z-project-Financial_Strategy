"""Render a compact results note from verified November outputs."""

import json

import polars as pl

from prepare_inputs import HERE


def render():
    monthly = pl.read_csv(HERE / "summary.csv")
    head = pl.read_csv(HERE / "execution_sensitivity.csv")
    fc = pl.read_csv(HERE / "forecast_summary.csv")
    primary = head.filter((pl.col("fill") == "ohlc4") & (pl.col("fee_bp") == 0))
    b, two = [primary.filter(pl.col("arm") == a).row(0, named=True) for a in ("b", "two")]
    costs = json.loads((HERE / "cost.json").read_bytes())
    trace = json.loads((HERE / "trace_coverage.json").read_bytes())
    verify = json.loads((HERE / "verification.json").read_bytes())
    funnel = pl.read_csv(HERE / "research_funnel.csv")
    text = [
        "# 十一月原生 B 与 120 日双股",
        "",
        "比较覆盖 2026 年 11 月全部 20 个交易日、50 个模拟账户，共 1,000 个配对账户日。B 自主决定现金，双股每天各投 40%，留有 20% 现金。二者持有相同的初始股票，以当日开盘、最高、最低、收盘的算术平均价成交，主结果按零费率连续记账。",
        "",
        "| 月内账户日指标 | Luna B | 120 日双股 | B 减双股 | 交易日自助法 95% 区间 | 五日区块 95% 区间 | 日期符号检验 p |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "joint": "同时达到两目标",
        "risk": "满足风险上限",
        "return": "满足收益目标",
        "ret": "平均每日收益",
        "width": "平均组合日内振幅",
        "cash": "成交时现金权重",
        "turn": "平均单边换手",
    }
    for row in monthly.to_dicts():
        d = lambda key: 100 * row[key]
        p = "<0.001" if row["sign_p"] < 0.001 else f"{row['sign_p']:.3f}"
        text.append(
            f"| {labels[row['metric']]} | {d('b'):.2f}% | {d('two'):.2f}% | {d('difference'):+.2f} 个百分点 | [{d('date_cluster_low'):+.2f}, {d('date_cluster_high'):+.2f}] | [{d('block5_low'):+.2f}, {d('block5_high'):+.2f}] | {p} |"
        )
    text.extend(
        [
            "",
            f"跨账户平均的整月复合收益为 B {b['mean_month_return']:.2%}、双股 {two['mean_month_return']:.2%}。模拟经理的 {verify['manager_fallbacks']} 个账户日由原程序执行缺失提交处理。复算两条持仓路径的 2,000 个账户日逐项重现了收益、风险和联合命中。",
            "",
            "日内振幅使用每只持仓股票当日最高价减最低价后除以最低价，再按成交权重相加。风险上限为当天标普 500 振幅加该账户的风险容差，最低取零。收益目标为当天指数收益加该账户的超额收益目标。各账户共享市场冲击，区间把同一天的 50 个账户一同抽取，五日区块检验对连续行情的敏感性。二十个日期对月外推广的支持有限。",
            "",
            "## 财报研究模块",
            "",
            f"11 个触发日均实际运行原生研究图，每日分配 100 道问题。{int(funnel['accepted_cards'].sum())} 张证据卡获接受，{int(funnel['rejected_cards'].sum())} 张被拒绝。相对包含财报倍数的固定基线 B0，{verify['native_forecast_revisions']} 份发布预测发生变化，其中 {int(funnel['earnings_changed'].sum())} 份涉及当天满足发布时点要求的财报。其余 9 个交易日按原规则沿用 B0。",
            "",
            "| 样本 | 公司日 | B 的平均绝对误差 | B0 的平均绝对误差 | B 减 B0 | 日期聚类 95% 区间 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for cohort, name in [
        ("all", "全月"),
        ("qualifying earnings company-days", "盘前可见财报公司日"),
    ]:
        r = fc.filter(
            (pl.col("cohort") == cohort)
            & (pl.col("candidate") == "B")
            & (pl.col("baseline") == "B0")
        ).row(0, named=True)
        text.append(
            f"| {name} | {r['company_days']} | {r['candidate_mae']:.6f} | {r['baseline_mae']:.6f} | {r['difference_mae']:+.6f} | [{r['cluster95_low']:+.6f}, {r['cluster95_high']:+.6f}] |"
        )
    text.extend(
        [
            "",
            "误差单位为日内振幅的小数比例，0.01 表示一个百分点。账户比较同时包含经理决策、持仓选择和现金差异。要单独归因阅读财报的效果，应看固定基线的逐股票预测误差以及共享初始状态的经理实验。",
            "",
            "## 记账与记录",
            "",
            f"截至本次核对，账本含 {costs['physical']} 次物理请求，{costs['confirmed_official']} 个带价格的 OpenAI 实际回复，含任何未核销预留的总占用为 ${costs['committed_usd']:.6f}，上限 ${costs['hard_cap_usd']:.2f}。请求正文按来源区分，{trace['request_body_origins'].get('captured at send', 0)} 次为发送时存档，{trace['request_body_origins'].get('reconstructed and hash-matched', 0)} 次为离线复原且与原始请求指纹逐字节吻合，{trace['request_body_origins'].get('request digest only', 0)} 次仅有请求指纹。",
            "",
            "逐户配对、逐日差值、委托重估、研究误差、费用与记录索引均可独立查看。[逐户配对](profile_pairs.parquet) · [逐日结果](daily.csv) · [换成交价和费率后的表现](execution_sensitivity.csv) · [预测配对](forecast_pairs.parquet) · [费用](cost.json) · [请求与检查点索引](trace_index.parquet)",
            "",
            "十一月公司文件来自 SEC 公开记录，宏观数据按首发与可见性检查，成交量采用可核验的后取 Yahoo 快照。此月的行情与模型均在事后重跑。[方案与数据限制](README.md)",
        ]
    )
    (HERE / "results.md").write_text("\n".join(text) + "\n", encoding="utf8")


if __name__ == "__main__":
    render()
