"""Verify the effective information intervention in the sent conversations and report all arms."""

import gzip
import hashlib
import json
import sqlite3

import numpy as np
import polars as pl
from scipy.stats import binomtest

from prepare_inputs import HERE, LEDGER, LOCAL, write

OUT = HERE / "history"


def forecast_fields(item):
    if isinstance(item, list):
        return sum(forecast_fields(x) for x in item)
    if isinstance(item, dict):
        return sum(
            int(k in ("predicted_range", "range_rank") and type(v) in (int, float))
            + forecast_fields(v)
            for k, v in item.items()
        )
    return 0


def render():
    spec = json.loads((OUT / "design.json").read_bytes())
    report = json.loads((LOCAL / "history_manager/A.json").read_bytes())
    assert report["october_signature"]["forecast_values"] == hashlib.sha256(b"{}").hexdigest()
    coverage = {}
    for arm, folder in [("a", "2026-11-A"), ("b", "2026-11")]:
        tool_replies = {}
        for file in (LOCAL / "sent/manager" / folder).glob("*.gz"):
            wire = json.loads(gzip.decompress(file.read_bytes()))
            first_prompt = hashlib.sha256(wire["messages"][0]["content"].encode()).hexdigest()
            for turn, msg in enumerate(wire["messages"]):
                if msg["role"] == "tool":
                    key = (first_prompt, turn, msg["tool_call_id"])
                    assert tool_replies.setdefault(key, msg["content"]) == msg["content"]
        numeric = [forecast_fields(json.loads(x)) for x in tool_replies.values()]
        coverage[arm] = dict(
            unique_tool_replies=len(tool_replies),
            replies_with_numeric_forecast_or_rank=sum(n > 0 for n in numeric),
            numeric_forecast_fields=sum(numeric),
        )
    assert coverage["a"]["numeric_forecast_fields"] == 0 < coverage["b"]["numeric_forecast_fields"]
    write(OUT / "information_check.json", coverage)
    pairs = pl.read_parquet(OUT / "profile_pairs.parquet")
    kinds = ["joint", "risk", "return", "ret", "width", "cash", "turn"]
    daily = (
        pairs.group_by("date")
        .agg(*[pl.col(arm + "_" + m).mean() for arm in ("a", "b", "two") for m in kinds])
        .sort("date")
    )
    d = len(daily)
    rng = np.random.default_rng(329)
    dates = rng.integers(d, size=(20000, d))
    block = ((rng.integers(d, size=(20000, 4, 1)) + np.arange(5)) % d).reshape(-1, d)
    rows = []
    for first, second in [("b", "a"), ("a", "two"), ("b", "two")]:
        for m in kinds:
            av = daily[first + "_" + m].to_numpy()
            bv = daily[second + "_" + m].to_numpy()
            diff = av - bv
            lo, hi = np.quantile(diff[dates].mean(axis=1), [0.025, 0.975])
            blo, bhi = np.quantile(diff[block].mean(axis=1), [0.025, 0.975])
            w, l = int((diff > 1e-12).sum()), int((diff < -1e-12).sum())
            rows.append(
                dict(
                    first=first,
                    second=second,
                    metric=m,
                    first_mean=av.mean(),
                    second_mean=bv.mean(),
                    difference=diff.mean(),
                    date95_low=lo,
                    date95_high=hi,
                    block5_low=blo,
                    block5_high=bhi,
                    first_above_days=w,
                    first_below_days=l,
                    ties=d - w - l,
                    sign_p=binomtest(w, w + l).pvalue if w + l else 1.0,
                )
            )
    table = pl.DataFrame(rows)
    table.write_csv(OUT / "comparisons.csv")
    primary = table.filter(
        (pl.col("first") == "b") & (pl.col("second") == "a") & (pl.col("metric") == "joint")
    ).row(0, named=True)
    original = (
        pl.read_csv(OUT / "summary.csv").filter(pl.col("metric") == "joint").row(0, named=True)
    )
    np.testing.assert_allclose(
        [
            primary[k]
            for k in ["difference", "date95_low", "date95_high", "block5_low", "block5_high"]
        ],
        [
            original[k]
            for k in ["b_minus_a", "date95_low", "date95_high", "block5_low", "block5_high"]
        ],
    )
    costs = json.loads((OUT / "cost.json").read_bytes())
    lock_name = "stage_ceiling_2870000000"
    with sqlite3.connect(LEDGER.resolve().as_uri() + "?mode=ro", uri=True) as db:
        rule = db.execute(
            "SELECT sql FROM sqlite_master WHERE type='trigger' AND name=?", (lock_name,)
        ).fetchone()
        physical, billed, unknown = db.execute(
            "SELECT COUNT(*),SUM(charged_nanos),SUM(charged_nanos IS NULL) FROM attempts"
        ).fetchone()
    assert rule and "2870000000" in rule[0] and "BEFORE INSERT" in rule[0].upper()
    assert (
        unknown == 0
        and physical == costs["confirmed_official"]
        and billed == round(costs["committed_usd"] * 1e9)
    )
    settlement = dict(
        original_b_ceiling_usd=3.34,
        combined_a_execution_ceiling_usd=costs["hard_cap_usd"],
        post_run_locked_cap_usd=2.87,
        final_billed_usd=billed / 1e9,
        operating_headroom_before_lock_usd=costs["uncommitted_usd"],
        released_after_run_usd=0.28,
        remaining_under_post_run_lock_usd=(2870000000 - billed) / 1e9,
        unknown_usd=0,
        physical_requests=physical,
        verified_existing_sql_lock=lock_name,
    )
    write(OUT / "settlement.json", settlement)
    verification = json.loads((OUT / "verification.json").read_bytes())
    lines = [
        "# 十一月同一经理的历史对照",
        "",
        f"在 20 个交易日、50 个模拟账户上，显示财报研究预测的 B 同时满足风险与收益目标的比例为 {primary['first_mean']:.1%}，只看历史数据的 A 为 {primary['second_mean']:.1%}。配对差为 {(100 * primary['difference']):+.2f} 个百分点，按完整日期重抽样的 95% 区间为 [{100 * primary['date95_low']:+.2f}, {100 * primary['date95_high']:+.2f}]，五日区块区间为 [{100 * primary['block5_low']:+.2f}, {100 * primary['block5_high']:+.2f}]。日期均值中，B 较高 {primary['first_above_days']} 天、较低 {primary['first_below_days']} 天、相同 {primary['ties']} 天，双侧符号检验 p={primary['sign_p']:.3g}。",
        "",
        "| 策略 | 联合达标 | 风险达标 | 收益达标 | 平均现金 | 平均单边换手 | 平均账户整月复合收益 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, label in [("a", "仅历史 A"), ("b", "财报研究预测 B"), ("two", "120 日双股")]:
        terminal = (
            pairs.group_by("user")
            .agg(((1 + pl.col(arm + "_ret")).product() - 1).alias("ret"))["ret"]
            .mean()
        )
        values = [
            pairs[arm + "_" + m].mean() for m in ("joint", "risk", "return", "cash", "turn")
        ] + [terminal]
        lines.append("| " + label + " | " + " | ".join(f"{x:.2%}" for x in values) + " |")
    lines.extend(
        [
            "",
            f"两个经理都使用固定的官方 OpenAI Luna、种子 {spec['seed']}、同一初始五股篮子、相同账户目标、自由现金和零成本 OHLC4 成交。已检查 A 的空预测发布摘要，并在实际发送的 {coverage['a']['unique_tool_replies']} 份不同工具返回中确认有数值的预测/排名字段为零；B 中有 {coverage['b']['replies_with_numeric_forecast_or_rank']} 份工具返回包含这些字段。各账户随后按各自的持仓、现金和记忆连续演进。因此 B−A 同时包含预测改变当日决策及其后续持仓路径的结果。这个月的行情及一次模型抽样限制了外推。",
            "",
            f"离线股份账逐日核对了 A 的 {verification['independent_navs_and_grades']} 个账户日。A 实付 ${costs['billed_usd'].get('history_manager', 0):.8f}，连同财报研究与 B 共付 ${costs['committed_usd']:.8f}。{costs['confirmed_official']:,} 次物理调用全部有官方回执，未核销预留为 ${sum(costs['unknown_reserved_usd'].values()):.8f}。",
            "",
            "[预先冻结的对照](design.json) · [降额与激活](activation.json) · [逐户三臂配对](profile_pairs.parquet) · [全部三组对照](comparisons.csv) · [模型工具输入核验](information_check.json) · [最终费用](cost.json) · [请求索引](trace_index.parquet)",
            "",
            f"执行时的硬上限为 $3.15。完工后已释放 $0.28 给其他实验，核验后的实际账本锁额为 $2.87，锁额内余额为 ${settlement['remaining_under_post_run_lock_usd']:.8f}。[收尾锁额](settlement.json)",
        ]
    )
    (OUT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    render()
