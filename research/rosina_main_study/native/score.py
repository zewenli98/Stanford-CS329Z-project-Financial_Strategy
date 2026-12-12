"""Reproduce summaries from the supplied paired profiles and order records (no API calls)."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
MONTHS = ("2026-08", "2026-09", "2026-10")
EXPANSION = ("2025-06", "2025-12")
PERIODS = (
    ("Aug–Sep", MONTHS[:2]),
    ("Aug–Oct", MONTHS),
    ("2025 extension", EXPANSION),
    ("All five", EXPANSION + MONTHS),
    ("Two Octobers", ("2025-10", "2026-10")),
    ("All six", EXPANSION + ("2025-10",) + MONTHS),
)
REGULAR = "native_free_cash_0bp"
MATCHED = "matched_cash20_5bp"


def reduce(blocks, label, group):
    all_rows = pl.concat(blocks)
    first = all_rows["protocol"][0]
    item = dict(
        protocol=first,
        period=label,
        group=group,
        days=all_rows["date"].n_unique(),
        account_days=len(all_rows),
    )
    for arm in ("b", "two"):
        for key in ("risk", "return", "joint", "cash", "turn"):
            item[arm + "_" + key] = all_rows[arm + "_" + key].mean()
        monthly = [
            x.group_by("user")
            .agg(((pl.col(arm + "_ret") + 1).product() - 1).alias("nav"))["nav"]
            .mean()
            for x in blocks
        ]
        item[arm + "_terminal"] = float(np.mean(monthly))
    for metric in ("risk", "return", "joint"):
        left, right = (all_rows[k + "_" + metric].to_numpy() for k in ("b", "two"))
        item[metric + "_b_only"] = int((left & ~right).sum())
        item[metric + "_two_only"] = int((~left & right).sum())
        item[metric + "_delta_pp"] = (left.mean() - right.mean()) * 100
    # Each month's account paths restart. Keep all accounts on a date together
    # and resample 5-day circular blocks independently within each month.
    rng = np.random.default_rng(329)
    keys = ["risk", "return", "joint"]
    if all(b["date"].n_unique() >= 5 for b in blocks):
        sums = np.zeros((5000, len(keys)))
        monthly_return_difference = np.zeros(5000)
        for b in blocks:
            d = (
                b.group_by("date")
                .agg([(pl.col("b_" + k).mean() - pl.col("two_" + k).mean()).alias(k) for k in keys])
                .sort("date")
                .select(keys)
                .to_numpy()
            )
            n = len(d)
            starts = rng.integers(0, n, size=(5000, (n + 4) // 5, 1))
            indices = ((starts + np.arange(5)) % n).reshape(5000, -1)[:, :n]
            sums += d[indices].sum(axis=1)
            counts = (indices[:, :, None] == np.arange(n)).sum(axis=1)
            sorted_accounts = b.sort("date", "user")
            gross = {}
            for arm in ("b", "two"):
                realized = sorted_accounts[arm + "_ret"].to_numpy().reshape(n, -1)
                gross[arm] = np.exp(counts @ np.log1p(realized)).mean(axis=1)
            monthly_return_difference += (gross["b"] - gross["two"]) / len(blocks)
        for i, k in enumerate(keys):
            lo, hi = np.quantile(sums[:, i] * 100 / item["days"], [0.025, 0.975])
            item[k + "_lo_pp"], item[k + "_hi_pp"] = float(lo), float(hi)
        item["terminal_lo_pp"], item["terminal_hi_pp"] = np.quantile(
            monthly_return_difference * 100, [0.025, 0.975]
        ).tolist()
    return item


def write_csv(name, records):
    fields = list(dict.fromkeys(k for record in records for k in record))
    with (HERE / name).open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(records)


def equal_equity(blocks, label, group):
    comparisons = []
    for d in blocks:
        equity = np.clip(1 - d["b_cash"].to_numpy(), 0, 1)
        common = np.minimum(equity, 0.8)
        assert np.all(np.isfinite(common)) and np.all(common >= 0)
        b = np.divide(
            d["b_width"].to_numpy() * common, equity, out=np.zeros_like(equity), where=equity > 0
        )
        two = d["two_width"].to_numpy() * common / 0.8
        cap = d["b_cap"].to_numpy() + 1e-12
        comparisons.append(
            d.with_columns(
                pl.Series("scaled_b", b <= cap),
                pl.Series("scaled_two", two <= cap),
                pl.Series("exposure", common),
            )
        )
    ds = pl.concat(comparisons)
    row = dict(
        period=label,
        group=group,
        n=len(ds),
        sessions=ds["date"].n_unique(),
        mean_common_equity=ds["exposure"].mean(),
        both_cash=(ds["exposure"] < 1e-12).sum(),
        native_b_risk=ds["b_risk"].mean(),
        original_two_risk=ds["two_risk"].mean(),
        equal_b_risk=ds["scaled_b"].mean(),
        equal_two_risk=ds["scaled_two"].mean(),
    )
    row["delta_pp"] = 100 * (row["equal_b_risk"] - row["equal_two_risk"])
    if all(x["date"].n_unique() >= 5 for x in comparisons):
        rng = np.random.default_rng(329)
        sums = np.zeros(5000)
        for x in comparisons:
            diff = (
                x.group_by("date")
                .agg((pl.col("scaled_b").mean() - pl.col("scaled_two").mean()).alias("d"))
                .sort("date")["d"]
                .to_numpy()
            )
            n = len(diff)
            starts = rng.integers(0, n, size=(5000, (n + 4) // 5, 1))
            ix = ((starts + np.arange(5)) % n).reshape(5000, -1)[:, :n]
            sums += diff[ix].sum(axis=1)
        row["lo_pp"], row["hi_pp"] = np.quantile(
            100 * sums / row["sessions"], [0.025, 0.975]
        ).tolist()
    return row


def month_sensitivity(rows):
    output = []
    for protocol in (REGULAR, MATCHED):
        monthly = {
            r["period"]: r
            for r in rows
            if r["protocol"] == protocol and r["group"] == "all" and r["period"][:4].isdigit()
        }
        for period, months in PERIODS:
            if (
                period not in ("Aug–Oct", "All five", "All six")
                or not set(months) <= monthly.keys()
            ):
                continue
            for excluded in months:
                retained = [monthly[m] for m in months if m != excluded]
                n = sum(r["account_days"] for r in retained)
                item = dict(protocol=protocol, period=period, excluded=excluded, account_days=n)
                for metric in ("risk", "return", "joint"):
                    excess_hits = sum(
                        r[metric + "_b_only"] - r[metric + "_two_only"] for r in retained
                    )
                    item[metric + "_delta_pp"] = 100 * excess_hits / n
                output.append(item)
    return output


def markdown(rows, matched, omissions, fallbacks):
    available = {r["period"] for r in rows if r["protocol"] == REGULAR}
    pool = next((name for name in ("All six", "All five", "Aug–Oct") if name in available), "")
    complete = {r["protocol"]: r for r in rows if r["period"] == pool and r["group"] == "all"}
    n_months = {"All six": "六", "All five": "五", "Aug–Oct": "三"}.get(pool, "")
    lines = [
        "# Rosina B 与全池 120 日双股的逐户配对",
        "",
        "比较同一天、同一初始持仓和同一目标的 50 个模拟账户（10 个谨慎型、40 个进取型）。"
        "模型可以看到盘前预测的振幅和排名。双股规则每日把各 40% "
        "资金配给过去 120 个交易日平均日内振幅最低的两只股票，另留 20% 现金。"
        "日内振幅为当日最高与最低价之差除以最低价。原项目的组合风险指标"
        "是成交权重加权的个股振幅，股票之间的盘中相关性不进入这一指标。",
        "",
        "收益达标表示账户当日净值回报达到标普 500 当日回报加上用户要求的收益差。"
        "风险达标表示组合振幅低于或等于标普 500 当日振幅加上用户的振幅容差，"
        "这个上限最低为零。同一账户、同一天同时满足两项即为一次联合达标。",
        "",
        "![各月和合并月份中，B 相对双股策略的风险与联合达标率差](paired_differences.png)",
        "",
        "### 原版账户与统一现金账户",
        "",
        "原版 B 可自行决定现金比例，交易费用为零。2026 年十月取同口径的存档重跑；"
        "其余月份用 Rosina 主分支固定版本、已核验的每日盘前预测和真实组合模型重跑。"
        "2025 年扩展月份的触发日重新执行了财报研究，"
        "2026 年八至十月复用此前重建的完整盘前预测。"
        "统一现金实验在 2026 年八至十月使用归档委托，在 2025 年扩展月份重新运行组合模型，"
        "并重新核对 20% 现金和每美元股票成交额 5 基点费用。"
        "两种口径的下单提示、现金限制、费用、"
        "模型抽样与后续账户状态可能不同，跨表差值包含这些因素的共同作用。"
        "每月按当时的历史振幅分层抽取五股初始组合。该月两边和各类账户共用这一组合，"
        "从 10 万美元起步，随后持仓在该月内逐日结转。不同月份的初始五股可以不同。"
        "成交价使用当日开高低收四价均值。这是一种模拟成交约定。",
        "",
        "表中每格按 B / 双股排列。收益为逐户复利后取 50 户均值，跨月行取各月末收益的算术平"
        "均。联合差为 B 减双股，括号为按月分层、五日循环块重采样的 95% 区间，单位为百分点。",
    ]
    if REGULAR in complete:
        r = complete[REGULAR]
        if r["joint_lo_pp"] <= 0 <= r["joint_hi_pp"]:
            comparison = "这个区间同时包含 B 更高和双股更高的可能值。"
        else:
            comparison = "这组月份的整个五日块区间位于零的同一侧。"
        lines[2:2] = [
            f"{n_months}个完整月份共 {r['days']} 个交易日、{r['account_days']:,} 个配对账户日。"
            f"原版 B 联合达标 {r['b_joint']:.2%}，双股 {r['two_joint']:.2%}，"
            f"差 {r['joint_delta_pp']:+.2f} 个百分点"
            f"（95% 区间 {r['joint_lo_pp']:+.2f} 至 {r['joint_hi_pp']:+.2f}）。"
            + comparison
            + f"两边的风险达标分别为 {r['b_risk']:.2%}、{r['two_risk']:.2%}，"
            f"收益达标分别为 {r['b_return']:.2%}、{r['two_return']:.2%}。",
            "",
        ]
    if fallbacks:
        samples = "、".join(
            f"{day} 的账户 " + "、".join(str(user) for user in users) for day, users in fallbacks
        )
        lines += [
            "",
            f"自由现金 B 的正式运行中，{samples} 触发了主分支的持仓保留规则。"
            "这些账户在该次决策中没有提交可接受的股票权重或明确的清仓指令，"
            "当天沿用先前的股数和现金。表中保留这些真实执行结果。",
        ]
    for protocol, title in [
        (REGULAR, "原版自由现金、零费率"),
        (MATCHED, "两臂均固定 20% 现金、5 基点"),
    ]:
        lines += [
            "",
            "#### " + title,
            "",
            "| 时段 | 天数 | 风险达标 | 收益达标 | 联合达标 "
            "| 联合差及 95% 区间 | 平均月末或窗口末收益 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for r in rows:
            if r["protocol"] != protocol or r["group"] != "all":
                continue

            def pair(k, record=r):
                return f"{record['b_' + k]:.2%} / {record['two_' + k]:.2%}"

            text = f"{r['joint_delta_pp']:+.2f}"
            if "joint_lo_pp" in r:
                text += f" [{r['joint_lo_pp']:+.2f}, {r['joint_hi_pp']:+.2f}]"
            lines += [
                f"| {r['period']} | {r['days']} | {pair('risk')} | {pair('return')} | "
                f"{pair('joint')} | {text} | {pair('terminal')} |"
            ]
        if protocol in complete:
            r = complete[protocol]
            both = round(r["b_joint"] * r["account_days"]) - r["joint_b_only"]
            neither = r["account_days"] - both - r["joint_b_only"] - r["joint_two_only"]
            lines += [
                "",
                f"{n_months}个整月中，两边都达成双目标的账户日有 {both:,} 个，"
                f"仅 B 达标 {r['joint_b_only']:,} 个，仅双股达标 {r['joint_two_only']:,} 个，"
                f"两边都未同时满足双目标 {neither:,} 个。",
            ]
    group_period = pool
    if any(x["period"] == pool for x in omissions):
        lines += [
            "",
            "#### 逐月剔除检验",
            "",
            "依次剔除一个完整月份，按其余交易日的账户数重新计算联合达标率差。"
            "下表给出所有剔除结果的最小值和最大值，括号内是被剔除的月份。"
            "这种敏感性衡量已测月份中单月对合计结论的影响。",
            "",
            "| 口径 | 最小 B 减双股（百分点） | 最大 B 减双股（百分点） |",
            "|---|---:|---:|",
        ]
        for protocol, title in ((REGULAR, "原版自由现金"), (MATCHED, "统一现金与费用")):
            cases = [x for x in omissions if x["period"] == pool and x["protocol"] == protocol]
            if cases:
                ranked = sorted(cases, key=lambda x: x["joint_delta_pp"])
                low, high = ranked[0], ranked[-1]
                lines.append(
                    f"| {title} | {low['joint_delta_pp']:+.2f}（{low['excluded']}） | "
                    f"{high['joint_delta_pp']:+.2f}（{high['excluded']}） |"
                )
    if any(r["protocol"] == REGULAR and r["period"] == group_period for r in rows):
        lines += [
            "",
            "#### 自由现金模式下，不同账户有不同结果",
            "",
            "完整月份合并后，40 个进取型账户要求超过指数收益，"
            "10 个谨慎型账户接受较低收益，希望把日内振幅压至指数以下。",
            "",
            "| 目标类型 | B 平均现金 | B / 双股风险达标 | B / 双股联合达标 |",
            "|---|---:|---:|---:|",
        ]
        for r in rows:
            if r["protocol"] != REGULAR or r["period"] != group_period or r["group"] == "all":
                continue
            group = {"cautious": "谨慎型", "aggressive": "进取型"}[r["group"]]
            lines.append(
                f"| {group} | {r['b_cash']:.2%} | {r['b_risk']:.2%} / {r['two_risk']:.2%} | "
                f"{r['b_joint']:.2%} / {r['two_joint']:.2%} |"
            )
        targets = {
            r["group"]: r for r in rows if r["protocol"] == REGULAR and r["period"] == group_period
        }
        c, a, overall = targets["cautious"], targets["aggressive"], targets["all"]
        equal_b = (c["b_joint"] + a["b_joint"]) / 2
        equal_two = (c["two_joint"] + a["two_joint"]) / 2
        lines += [
            "",
            f"按原来的 10 比 40 账户数加权，B 与双股联合达标分别为 "
            f"{overall['b_joint']:.2%} 和 {overall['two_joint']:.2%}。"
            f"若这两类目标各占一半，对两类命中率取算术平均，结果为 "
            f"{equal_b:.2%} 和 {equal_two:.2%}。此处固定原始订单，仅改变汇总口径。",
        ]
    lines += [
        "",
        "### 相同股票敞口下，选股能解释多少风险差异？",
        "",
        "同一天、同一账户，取 B 原始股票占比和 80% 中较小者作为共同股票占比。"
        "按比例缩小 B 持股，双股各持共同占比的一半，其余留现金。"
        "这样保留每边股票组合内部的相对权重，也满足原模型单股 "
        "40% 上限。任一账户的 B 为全现金时，两边都持现金。"
        "这是基于已提交委托的逐日风险归因，"
        "具有与原项目相同的风险指标，不涉及重选委托或新的动态账户路径。",
        "",
        "| 时段 | 共同股票占比（平均） | B 股票组合风险达标 "
        "| 双股组合风险达标 | B 减双股（百分点） |",
        "|---|---:|---:|---:|---:|",
    ]
    for x in matched:
        if x["group"] == "all":
            ci = f" [{x['lo_pp']:+.2f}, {x['hi_pp']:+.2f}]" if "lo_pp" in x else ""
            lines += [
                f"| {x['period']} | {x['mean_common_equity']:.2%} | {x['equal_b_risk']:.2%} | "
                f"{x['equal_two_risk']:.2%} | {x['delta_pp']:+.2f}{ci} |"
            ]
    lines += [
        "",
        "### 解释与复核",
        "",
        "2026 年六月的四日补充样本按财报日期选择。最初计划找连续五个无财报触发的交易日。"
        "在查看组合收益前，发现六月最长只有四天，取 6 月 5、8、9、10 日。"
        "这些日期按 Rosina 原规则全部使用历史基准振幅，"
        "适合检验调仓策略在无触发日的表现。这个窗口单列，样本不足以估计五日块区间。",
        "",
        "2025 年六月和十二月在这两个窗口的新模型推理前选定。"
        "六月依照既定备用规则通过了全池输入及财报触发数量检查。"
        "后续增加 2025 年十月，检验另一年同一日历月份的活跃财报季。"
        "前五个月合计保留为 All five。额外十月与原十月合计为 Two Octobers。"
        "这些历史窗口经过选择，结果不能代表随机抽到的市场时期。",
        "",
        "2026 年十月是此前用于发现策略差异的月份。2026 年八、九月的行情也已用于先前研究，"
        "且成分表冻结于 2026 年 9 月 21 日，较早的回测含成分回看。"
        "只有一个起始篮子和一次模型抽样，每天 50 户共享市场行情。"
        "区间衡量给定这些月份、模型决策及目标组合时的交易日波动；"
        "跨市场时期及模型重采样的不确定性仍在区间之外。各指标的区间均未作多重比较校正。",
        "",
        "同一批委托也按开盘价及每美元股票成交额 5 基点费用进行了重放。"
        "[成交价和费用的敏感性](execution_sensitivity.md)",
        "",
        "离线运行 `python score.py` 可从随附的 `profile_pairs.parquet` 和 `free_orders.parquet` "
        "生成分月、分目标类型的 `summary.csv` 及 `daily.csv`。"
        "输入来源、校验和及模型回退次数见 `source_audit.json`。"
        "要从大型本地归档重建逐户数据，运行 `python prepare_scores.py`；"
        "它逐户核对风险与收益命中、回算净值、"
        "从原始价格独立复算双股成交，并验证选股与此前冻结的委托一致。",
        "",
        "本机大型历史归档位于项目的 `tmp/rosina-optimization`。"
        "使用项目 Python 环境运行 `python run_native.py 2025-12` 会校验盘前输入。"
        "追加 `--live` 才会通过硬限额账本调用模型。"
        "用于结果复核的冻结权重、行情和逐户得分均随本研究提供。",
        "",
    ]
    bill_path = HERE / "billing.json"
    if bill_path.exists():
        bill = json.loads(bill_path.read_bytes())
        lines += [
            "本组自由现金实验的新调用已确认 "
            f"${bill['confirmed_usd']:.6f}，本地仍预留 ${bill['unresolved_or_pending_usd']:.6f}。"
            "旧存档的历史费用单独保存在来源审计中。[本组费用账本汇总](billing.json)",
            "",
        ]
    (HERE / "README.md").write_text("\n".join(lines), encoding="utf8")


def main():
    reference = json.loads((HERE / "source_audit.json").read_bytes())
    for name, key in (
        ("profile_pairs.parquet", "artifact_sha256"),
        ("free_orders.parquet", "free_orders_sha256"),
    ):
        with (HERE / name).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != reference[key]:
                raise ValueError(f"{name} differs from the source audit")
    frame = pl.read_parquet(HERE / "profile_pairs.parquet")
    assert frame.select("protocol", "date", "user").n_unique() == len(frame)
    assert set(frame["group"]) == {"cautious", "aggressive"}
    frame = frame.with_columns(pl.col("date").str.slice(0, 7).alias("month"))
    rows, daily, matched = [], [], []
    for protocol in (REGULAR, MATCHED):
        filtered = frame.filter(pl.col("protocol") == protocol)
        months = sorted(filtered["month"].unique())
        for group in ("all", "cautious", "aggressive"):
            block = filtered if group == "all" else filtered.filter(pl.col("group") == group)
            window = {m: block.filter(pl.col("month") == m) for m in months}
            for m, x in window.items():
                rows.append(reduce([x], m, group))
                if protocol == REGULAR:
                    matched.append(equal_equity([x], m, group))
            for k, ms in PERIODS:
                if all(m in months for m in ms):
                    rows.append(reduce([window[m] for m in ms], k, group))
                    if protocol == REGULAR:
                        matched.append(equal_equity([window[m] for m in ms], k, group))
            for (date,), x in block.group_by("date"):
                row = {"protocol": protocol, "date": date, "group": group, "profiles": len(x)}
                for arm in ("b", "two"):
                    for k in ("risk", "return", "joint", "ret", "turn", "cash"):
                        row[arm + "_" + k] = x[arm + "_" + k].mean()
                daily.append(row)
    write_csv("summary.csv", rows)
    write_csv("daily.csv", sorted(daily, key=lambda r: (r["protocol"], r["group"], r["date"])))
    write_csv("equal_equity.csv", matched)
    omissions = month_sensitivity(rows)
    write_csv("leave_one_month_out.csv", omissions)
    fallbacks = (
        pl.read_parquet(HERE / "free_orders.parquet")
        .filter(pl.col("fallback_held"))
        .group_by("date")
        .agg(pl.col("user").sort())
        .sort("date")
        .rows()
    )
    markdown(rows, matched, omissions, fallbacks)


if __name__ == "__main__":
    main()
