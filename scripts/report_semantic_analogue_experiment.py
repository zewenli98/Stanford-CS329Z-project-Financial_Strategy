"""Audit completed real-model research and write the requested Markdown report."""
# ruff: noqa: E402

import ast
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")

import numpy as np
from run_semantic_analogue_experiment import case_from_dict

from financial_strategy.portfolio.analogues import DEFAULT_POLICY
from financial_strategy.portfolio.core import Limits, diagnostics, optimize, settle_period
from financial_strategy.portfolio.cycle_model import RiskSetting, market_inputs
from financial_strategy.portfolio.semantic_analogues import (
    FIELDS,
    SemanticResearchAgent,
    validate_profile,
)
from financial_strategy.portfolio.study import BASKETS, Dataset, dump, sha
from financial_strategy.portfolio.triggers import EventStore, instant

OUT = ROOT / "runs/event_semantic_v1"
REPORT = ROOT / "docs/event-analogue-architecture-and-results.md"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rounded(value):
    if isinstance(value, float):
        return round(value, 9)
    if isinstance(value, (list, tuple)):
        return [rounded(v) for v in value]
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    return value


def safe(value):
    return str(value).replace("|", " / ").replace("\n", " ")


def main():
    summary, plan = read(OUT / "summary.json"), read(OUT / "plan.json")
    profiles = read(OUT / "profiles.json")
    bank = {
        c.event.key: c
        for c in map(case_from_dict, read(ROOT / "runs/event_analogue_v1/cases.json"))
    }
    rows = [read(OUT / f"query_{i}.json") for i in range(len(plan["queries"]))]
    ds = Dataset()
    index = np.load(ROOT / "runs/portfolio_cycle_v2/nasdaq_aligned.npy")
    errors, facts, references, replays, allocations = [], 0, 0, 0, 0
    for name, expected in plan["source_sha256"].items():
        path = ROOT / name
        if name.endswith(("semantic_analogues.py", "run_semantic_analogue_experiment.py")):
            path = OUT / "source_at_launch" / Path(name).name
        if sha(path) != expected:
            errors.append("original_source_snapshot_mismatch:" + name)
    if summary.get("protocol_repair"):
        repair = read(OUT / "protocol_repair_plan.json")
        for name, expected in repair["source_sha256"].items():
            path = OUT / "source_protocol_repair" / Path(name).name
            if sha(path) != expected:
                errors.append("repair_source_snapshot_mismatch:" + name)
            old_ast = ast.dump(ast.parse(path.read_text(encoding="utf-8")))
            new_ast = ast.dump(ast.parse((ROOT / name).read_text(encoding="utf-8")))
            if old_ast != new_ast:
                errors.append("working_source_behavior_changed_after_repair:" + name)
    for key, profile in profiles.items():
        q = bank[key].event
        docs = {k: ds.documents[k] for k in profile["excerpt_document_ids"]}
        if not set(docs) <= set(q.source_ids):
            errors.append("unoffered_profile_document:" + key)
        verified = validate_profile(profile["raw"], docs, q.asof)
        if verified != profile["validated"]:
            errors.append("profile_validation_mismatch:" + key)
        facts += len(verified["facts"])
    for selected, row in zip(plan["queries"], rows, strict=True):
        q = bank[selected["query_id"]].event
        pool = [bank[k] for k in selected["pool_ids"] if k in profiles]
        for case in pool:
            references += 1
            if case.outcome_end_index >= q.decision_index or instant(
                case.outcome_available_at
            ) > instant(q.asof):
                errors.append("future_case:" + case.event.key)
        symbols = BASKETS[row["basket"]]
        columns, t = [ds.si[s] for s in symbols], q.decision_index
        mu, cov, *_ = market_inputs(ds.closes[:, columns], index, t)
        if abs(RiskSetting(value=1.25).resolve(cov)["cap"] - row["cap"]) > 1e-12:
            errors.append("risk_cap_mismatch:" + q.key)
        limits, current = Limits(annual_vol=row["cap"], max_turnover=0.34), np.full(8, 0.125)
        state = {
            "inspected": False,
            "matches": None,
            "evidence": None,
            "decision": None,
            "watch": None,
            "finished": False,
        }
        for step in row["agent"]["trace"]:
            if "command" not in step:
                continue
            command = step["command"]
            actual = SemanticResearchAgent.dispatch(
                command["action"],
                command.get("arguments", {}),
                q,
                pool,
                profiles,
                mu,
                cov,
                current,
                limits,
                symbols.index(q.symbol),
                state,
            )
            replays += 1
            if rounded(actual) != rounded(step["result"]):
                errors.append("tool_replay_mismatch:" + q.key + ":" + command["action"])
        if state["finished"] != row["agent"]["finished"]:
            errors.append("finish_state_mismatch:" + q.key)
        for arm, output in row["outcomes"].items():
            if output["status"] != "optimal":
                continue
            allocations += 1
            if max(diagnostics(output["weights"], cov, current, limits).values()) > 2e-7:
                errors.append("constraint_violation:" + q.key + arm)
            w = np.asarray(output["weights"])
            fee = 0.001 * np.abs(w - current).sum()
            daily_prices = ds.opens[t : t + 21, columns]
            _, daily = settle_period(w, daily_prices[1:] / daily_prices[:-1] - 1, fee)
            vol = float(np.std(daily, ddof=1) * np.sqrt(252))
            independent = {
                "status": "optimal",
                "weights": w.tolist(),
                "return": float(np.prod(1 + daily) - 1),
                "annual_vol": vol,
                "future_risk_exceeded": bool(vol > row["cap"]),
            }
            if rounded(independent) != rounded(output):
                errors.append("realized_result_mismatch:" + q.key + arm)
        if row["agent"]["effect_used"]:
            d, e = row["agent"]["decision"], row["agent"]["evidence"]
            if (
                not e["supported"]
                or d["max_regret"] > DEFAULT_POLICY.stop_regret
                or d["worst_gain_over_base"] < -1e-10
            ):
                errors.append("publication_gate_bypassed:" + q.key)
        expected_solution = (
            row["agent"]["decision"]["candidate"]
            if row["agent"]["effect_used"]
            else optimize(mu, cov, current, limits).to_dict()
        )
        if rounded(expected_solution) != rounded(row["agent"]["selected"]):
            errors.append("selected_solution_mismatch:" + q.key)
    ledger = read(OUT / "cost_ledger.json")
    preflight = read(OUT / "provider_preflight.json")
    requests = [read(p) for p in (OUT / "model_audit").glob("*.json")]
    settlements = {e["id"]: e for e in ledger["events"] if e["event"] == "settle"}
    for request in requests:
        key = request["reservation_id"]
        if key not in settlements or request.get("status") is None:
            errors.append("incomplete_request:" + key)
            continue
        usage, p = request.get("response", {}).get("usage", {}), preflight["model"]["pricing"]
        calculated = (
            int(usage.get("prompt_tokens", 0)) * float(p["prompt"])
            + int(usage.get("completion_tokens", 0)) * float(p["completion"])
            + float(p.get("request", 0))
        )
        expected = (
            max(calculated, float(usage.get("cost") or 0))
            if request["status"] == "completed"
            else request["reservation"]
        )
        if abs(settlements[key]["usd"] - expected) > 1e-10:
            errors.append("request_cost_mismatch:" + key)
    if ledger["holds"] or ledger["spent_usd"] > 1 or ledger["cap_usd"] != 1:
        errors.append("budget_or_reservation_failure")
    if abs(sum(e["usd"] for e in settlements.values()) - ledger["spent_usd"]) > 1e-9:
        errors.append("aggregate_cost_mismatch")
    for name, expected in plan["old_ledger_sha256"].items():
        if sha(ROOT / name) != expected:
            errors.append("old_ledger_changed:" + name)
    store = EventStore(OUT / summary.get("runtime_db", "semantic_runtime.sqlite"))
    with store.connection() as db:
        published = db.execute("SELECT count(*) FROM runs WHERE status='published'").fetchone()[0]
        watch_count = db.execute("SELECT count(*) FROM watches").fetchone()[0]
    if published != summary["published"] or watch_count != summary["watches_registered"]:
        errors.append("persistent_state_count_mismatch")
    audit = {
        "passed": not errors,
        "errors": errors,
        "verified_source_facts": facts,
        "eligible_history_references": references,
        "deterministic_tool_replays": replays,
        "allocations_checked": allocations,
        "requests_verified": len(requests),
        "old_ledgers_unchanged": True,
        "spent_usd": ledger["spent_usd"],
    }
    test_path = OUT / "tests.xml"
    if test_path.exists():
        suite = ET.parse(test_path).getroot()[0].attrib
        audit["tests"] = {
            key: int(suite[key]) for key in ("tests", "failures", "errors", "skipped")
        }
    dump(OUT / "audit.json", audit)
    if errors:
        raise RuntimeError(json.dumps(audit))
    render(summary, plan, profiles, rows, audit, preflight)
    print(json.dumps({"report": str(REPORT), "audit": audit}), flush=True)


def render(s, plan, profiles, rows, audit, preflight):
    tests = audit.get("tests", {})
    old = read(ROOT / "runs/event_analogue_v1/summary.json")
    original = read(OUT / "before_protocol_repair/summary.json")
    future_exceeds = sum(r["outcomes"]["llm_agent_gated"]["future_risk_exceeded"] for r in rows)
    realized_rows = "\n".join(
        f"| {r['date']} | {r['basket']} | {r['cap']:.2%} | "
        f"{r['outcomes']['llm_agent_gated']['annual_vol']:.2%} | "
        f"{r['outcomes']['llm_agent_gated']['return']:.2%} |"
        for r in rows
    )
    metric_rows = "\n".join(
        f"| {arm} | {m['queries']} | {m['mean_return']:.3%} | "
        f"{m['mean_gain_over_base'] * 100:+.3f} |"
        for arm, m in s["metrics"].items()
    )
    query_rows = "\n".join(
        f"| {r['date']} | {r['basket']} / {r['query'].split(':')[0]} | "
        f"{r['profiles']['current']['event_kind']} | {r['pool_count']} | "
        f"{len(r['agent']['trace'])} | {r['agent']['finished']} | "
        f"{r['agent']['effect_used']} | {r['publication']['registered']} |"
        for r in rows
    )
    profile_rows = "\n".join(
        "| "
        + r["query"].split(":")[0]
        + " | "
        + " | ".join(safe(r["profiles"]["current"][f]) for f in FIELDS)
        + " |"
        for r in rows
    )
    tool_counts = "\n".join(f"| {safe(k)} | {v} |" for k, v in s["tools"].items())
    traces = []
    for row in rows:
        lines = []
        for step in row["agent"]["trace"]:
            command = step.get("command", {})
            lines.append(
                f"| {step['turn']} | {safe(command.get('action', step.get('error')))} | "
                f"{safe(command.get('reason', step.get('message', '')))} |"
            )
        traces.append(
            f"### {row['date']} · {row['basket']} · {row['query']}\n\n"
            "| 轮次 | 模型选择的工具 | 模型说明的研究理由 |\n|---|---|---|\n" + "\n".join(lines)
        )
    document = f"""# 历史事件类比 Agent：架构、真实模型实验与结果

## 1. 本次交付与结论

上一轮 `event_analogue_v1` 只执行了数值检索、估计和优化，没有让真实 LLM 理解事件和决定下一步研究。
这是我把实验范围收窄为免费数值原型造成的遗漏，不是用户未授权，也不是已经证明无法接入。
本轮补上了真实模型事件解释、LLM 工具选择、优化器比较，以及持久化观察条件的完整实验链路。

- 模型：`{preflight["model"]["id"]}`，通过 OpenRouter 实际调用。
- 六个当前事件：每类固定股票组合选两个时间位置；选择不读取后续收益。
- 真实模型请求：{s["requests"]} 次；失败 {s["failed_requests"]} 次。
- 已生成事件描述：{s["profiles"]} 个；归档的引用校验通过事实：{s["accepted_source_facts"]} 条。
- Agent 主动完成：{s["agent_finished"]}/{s["queries"]}；
  允许使用事件增量：{s["effects_used"]}/{s["queries"]}。
- 已发布到实验事件库：{s["published"]} 次；
  已登记观察条件：{s["watches_registered"]} 项；后续历史公告触发：{s["watch_fires"]} 次。
- 本轮费用硬上限 $1；保守结算 **${s["spent_usd"]:.4f}**；
  服务端已报告 **${s["provider_reported_usd"]:.4f}**。
- 原先三份实验账本保持不变；没有未结模型请求预留。

这是六个事件的集成与探索性实验，不足以建立收益优势或可靠的目标达成概率。
原有 8 个百分点目标斜率没有改变；本轮也没有通过调整目标或风险门槛改善指标。

## 2. 当前已经运行的架构

```mermaid
flowchart TD
    A[冻结当前事件与原始文档] --> B[真实LLM提取事件字段与连续引文]
    B --> C[代码校验来源 时间 字符位置与哈希]
    C --> D[真实LLM选择下一步研究工具]
    D --> E[检索已成熟历史案例与阅读代表案例引文]
    E --> F[按时间块汇总与收缩事件增量]
    F --> G[原有optimizer比较基础与三种增量情景]
    G --> D
    G --> H[独立数值放行检查]
    H --> I[发布事件增量方案或基础量化方案]
    D --> J[选择停止与后续观察条件]
    J --> K[现有SQLite事件库持久化]
    K --> L[后续公告满足条件再次进入队列]
```

LLM 实际决定是否阅读代表案例、检索12还是16个候选、是否扩大检索、何时调用估计与比较、何时结束。
代码规定必要前置步骤和数值放行规则；模型不能直接填收益增量、修改股票名单或放宽风险约束。
工具路由采用真实模型的 JSON 动作选择，由程序执行并回传结果，并非假数据或固定响应回放。

本轮运行的是新增的语义研究实验入口，已复用原有 optimizer 和 EventStore；
它还没有替换默认持续运行服务。没有留下常驻监控或模型调用进程。

## 3. 当前事件怎么表达

每个事件都有 `event_id`、股票、决策时点、允许读取的文档列表，以及以下字段：

| 字段 | 含义 | 缺失时的处理 |
|---|---|---|
| event_kind | 财报、指引、回购、分红、诉讼监管 | unknown，不强行类比 |
| guidance_direction | 指引上调、下调、维持 | unknown，不当成方向相同 |
| earnings_yoy_direction | 同比上升、下降、混合 | 不等同于市场超预期 |
| surprise_direction | 明确相对共识预期的正向、负向或混合变化 | 无明确预期比较时必须 unknown |

每个非 unknown 字段必须带文档ID和连续原文引文。程序验证文档是否在事件当时可用、引文是否存在，
并保存字符位置和内容哈希。对 surprise 另加共识/预期比较词检查，避免只凭同比增长填写正向惊喜。
**引用完整性通过不等于语义必然正确**；目前没有人工金标准，不能报告语义准确率。

本轮只向事件提取模型提供最多两份文档、每份约5千字符的相关摘录。
研究规划模型读取结构化描述与所附引文，inspect_case 返回案例引用，并未新增开放网页或全文搜索。
摘录可能遗漏关键信息，因此 unknown 不必然表示完整原文没有相应事实。
{s["rejected_fields"]} 个未通过引用/字段检查的提议被降为 unknown，不能把它们全部解释成语义判断错误。

六个当前事件的模型解释如下；unknown 是保留信息缺失，不代表零影响。

| 股票 | 事件类别 | 指引方向 | 同比方向 | 相对预期方向 |
|---|---|---|---|---|
{profile_rows}

尚未完善：变化幅度、行业/估值、信息新颖性、公告后已经发生的价格反应。
例如，重新披露之前的指引与真正更新指引需要进一步区分；年报/季报本身也不一定构成新信息冲击。

## 4. 历史事件怎么选

先从前一轮冻结事件库进行不读取结果的市场状态检索，取最多48个候选，按时间块轮流选择最多16个供本轮模型解释。
相同查询的数值与语义对照使用相同的可用历史池，避免把更多数据误当成语义的效果。

必须满足：

1. 历史案例事件已经发生，而且20日结果在当前决策时已完整可知；同日尚未发生的开盘不算已知。
2. 语义类别相同；已明确相反的指引、同比或预期方向不混合。
3. 未知字段保留为未知；不把缺失值当成“符合”。
4. 排序只使用事件字段、事件前个股/纳指波动、标准化动量和 beta，不使用案例之后赚了多少钱。
5. 同一公司同一40交易日块最多贡献一例；公司共同经历的市场阶段不能重复计算成许多次独立证据。

Agent 可以阅读反例并解释差异，但不能看过收益后删掉不喜欢的案例；
只能在预先声明的12/16个嵌套集合间扩大检索。
本轮模型只搜索已有本地档案，外部请求用于模型目录和真实推理，没有下载新的市场历史数据。

## 5. 历史结果怎么成为 optimizer 输入

对第 i 个历史案例，令 R_i 为事件决策开盘到20交易日后开盘的简单价格收益，
b_i 为当时冻结的基础20日预测，
两者都是小数形式的标量。标签 z_i = R_i − b_i，是预测残差，仍可能含共同市场误差，不能解释成因果收益。

先按40交易日块汇总相似度加权残差，再跨时间块估计均值，按有效时间块数量向零收缩。
本轮继续使用前一原型的预登记参数：至少6个时间块、4家公司且有效块数不少于5；点增量限制在 ±1%。
样本不足时事件点增量回到0，但仍保留 ±1% 的未解决情景。
均值敏感性区间采用块均值标准误，并保留20基点最小半径；尚未做概率覆盖率校准。

对 n 只原有股票，定义：

- μ⁽⁰⁾：n维基础20日期望简单收益向量。
- Δ：上面统计得到的单个事件20日收益增量，是标量。
- e_j：n维向量，仅受影响的第 j 只股票分量为1，其余为0。
- Σ：n×n 年化收益协方差矩阵，使用原有模型，要求对称半正定。
- w：n维目标权重；w⁽⁰⁾ 为当前权重；c=0.001 为每美元买入或卖出的模拟费用系数。

新的收益输入是 μ = μ⁽⁰⁾ + Δe_j。optimizer 最大化：

```text
目标：wᵀμ − c × sum_i |w_i − w_i⁽⁰⁾|
约束：sum_i w_i = 1
      0.02 ≤ w_i ≤ 0.35
      0.5 × sum_i |w_i − w_i⁽⁰⁾| ≤ 0.34
      sqrt(wᵀΣw) ≤ 用户允许的年化波动上限
```

这里 sum_i 表示对 i=1…n 求和，与协方差矩阵 Σ 的上下文不同。
本轮用户上限仍为单股预测年化波动率第25百分位的1.25倍。
案例残差离散程度没有直接塞进年化协方差矩阵，避免混用时间尺度与风险含义。

## 6. 谁决定什么时候结束

真实模型选择下一步工具和结束理由，程序另行检查是否允许使用事件增量。

| 状态 | 研究动作与处理 |
|---|---|
| 当前信息不清楚 | 阅读当前字段与引用，承认缺失 |
| 类比适用性不明确 | 阅读被提供的代表案例，解释差异 |
| 样本范围不足 | 在12与16个候选之间扩大检索 |
| 已有数值证据 | 估计事件增量，再比较三种情景的配置 |
| 未得到可靠的行动依据 | 登记下一份公告观察条件，然后结束 |
| 模型轮次或请求预算用完 | 停止本轮，回退到基础量化配置 |

程序会用增量下界、点估计和上界分别求解原约束问题，并要求：

- 证据覆盖门槛满足；
- 候选方案相对各情景最优方案的最大模型净收益损失不超过2基点，即0.02个百分点；
- 候选方案相对基础方案的最差模型净改善不为负。

这是三种预登记情景的决策检查，不能解释成实际风险或收益保证。
不使用事件增量时回退的是**基础量化方案**，不一定保持最初仓位不动。
本轮没有因结果不好而调小区间、增加收益加成或放宽风险。

## 7. 真实模型调用与持久化结果

| 日期 | 组合/股票 | 模型事件类别 | 可用历史池 | 模型轮次 | 主动结束 | 使用事件增量 | 登记观察条件 |
|---|---|---|---|---|---|---|---|
{query_rows}

| 实际模型选择的工具 | 次数 |
|---|---|
{tool_counts}

### 协议修复及原始结果保留

第一版真实研究仅 {original["agent_finished"]}/6 主动结束，记录了
{original["tools"].get("error", 0)} 次解析或非法动作错误。
原因包括重复输出同一JSON动作，以及缺少显式状态菜单时反复尝试提前结束。
修复后把完全相同的重复JSON归一为一个动作，拒绝一轮中的不同动作，
每轮明确给出可执行动作，并把非法动作反馈给模型。

对同样六个事件全部重跑后，主动结束 {s["agent_finished"]}/6；
仍有 {s["tools"].get("error", 0)} 次被拒绝的动作，均在当轮预算内得到处理，不能声称零协议错误。
原始六条轨迹和原始汇总保存在 before_protocol_repair/；
本轮总计12条研究轨迹，主表展示修复后的六条，费用包含两次运行。
修复额外保守计费 ${s.get("protocol_repair_additional_usd", 0):.4f}，已包括在总额中。
没有修改样本、数值收益估计、风险限额或证据阈值，也没有重新调用98个已缓存的事件解释。

所有请求、响应、模型理由、错误和工具结果保留在 `runs/event_semantic_v1/`。
观察条件通过原有 EventStore.complete 登记，并用后续真实归档公告验证触发；
这是历史状态回放，不是实时新闻服务。
后续触发在本轮只验证条件执行和事件入队，没有为这些未来事件继续追加第二轮LLM研究。

## 8. 结果与对照

下表是六个独立配置快照的平均20日扣费价格收益，不是连续策略收益，不是年化收益；
各快照从原有8股等权仓位开始，未模拟把一个连续账户重置为等权的成本。

| 方法 | 快照数 | 平均20日净收益 | 相对base平均收益差（百分点） |
|---|---|---|---|
{metric_rows}

最终agent配置的实现风险与收益如下。
所有模型约束检查通过，未来20日实际波动超过快照日上限的快照数为 {future_exceeds}/6；
这个小样本的20日波动估计噪声较大，只作描述，不视为经过校准的风险控制保证。

| 日期 | 组合 | 模型风险上限 | 未来20日实现年化波动 | 20日净收益 |
|---|---|---|---|---|
{realized_rows}

- base：基础预测与原优化器。
- raw_same_pool：同一小历史池的原数值匹配点估计，不经过语义过滤。
- semantic_same_pool：真实LLM解释后的同池语义匹配点估计。
- llm_agent_gated：真实LLM选择研究工具，并通过独立的证据与配置检查后发布。

六个快照不能证明策略优越性。模型可能把类型过滤做得更合理，却仍无法从稀疏、噪声大的类比中获得可执行收益信号。
当前事件中不被五类定义覆盖的事件会保留 unknown，体现了事件分类体系仍需扩展。
还需区分新信息与重述、补足相对预期的幅度，并做人工语义标签与新的时间段验证。

### 前一数值原型结果，单独保留

上一轮没有调用新LLM：{old["cases"]} 个成熟标签候选、{old["forecast_cases"]} 个预测检查、
{old["allocation_snapshots"]} 个配置快照。
基础预测RMSE为{old["forecast_metrics"]["base"]["rmse"] * 100:.3f}个百分点，
状态类比RMSE为{old["forecast_metrics"]["state_analogue"]["rmse"] * 100:.3f}个百分点；
未看到预测改善。
53个快照没有放行事件增量。这个结果不能冒充真实语义 agent 的实验结果，
也不能直接与本轮六个不同快照比较平均收益。

## 9. 审计、费用与局限

- 审计通过：{audit["passed"]}；核对原文事实 {audit["verified_source_facts"]} 条。
- 相关检查：{tests.get("tests", "未记录")} 项；
  失败 {tests.get("failures", "未记录")}、错误 {tests.get("errors", "未记录")}。
- 历史引用时间检查 {audit["eligible_history_references"]} 次；
  确定性工具重放 {audit["deterministic_tool_replays"]} 步。
- 核对最终配置 {audit["allocations_checked"]} 个，检查仓位、风险、换手、费用和实现收益。
- 逐请求核对模型费用 {audit["requests_verified"]} 条；原先账本未改变；本轮没有未结预留。
- 引文校验通过不代表语义准确率100%；尚无人工标注集。
- 40日块不保证独立；此前已研究过这些历史，不能当成未见样本。
- 当前股票选择有幸存偏差、历史价格与来源时间存在修订/回溯假设，价格收益不含现金股息。
- 工具不展示未来标签，但LLM自身可能知道历史结果；提示词不能完全消除这一风险。
- 当前敏感性区间不是未来收益分布，因此本轮不新增“目标利润实现概率”。此前38.9%仅是另一轮历史达成率。

## 10. 代码、记录与复核入口

- `src/financial_strategy/portfolio/semantic_analogues.py`：
  真实模型事件解释、源校验、语义筛选和工具式研究循环。
- `scripts/run_semantic_analogue_experiment.py`：
  六个预选查询、独立费用账本、持久化发布与观察条件触发。
- `scripts/report_semantic_analogue_experiment.py`：来源、工具、费用与配置复核，并生成本文件。
- `tests/test_semantic_analogues.py`：
  无效引用、未来来源、同比/超预期混淆、结果盲排序和动作越权检查。
- `runs/event_semantic_v1/plan.json`：模型请求前登记的样本与范围。
- `runs/event_semantic_v1/profiles.json`、`query_*.json`：真实模型解释和完整研究轨迹。
- `runs/event_semantic_v1/model_audit/`：原始请求与响应；不含API密钥。
- `runs/event_semantic_v1/cost_ledger.json`、`audit.json`：费用与审计。

付费复跑受本轮45分钟截止时间与1美元硬上限约束；不会重置先前账本。
复核已有结果不调用模型：

```powershell
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
$env:POLARS_SKIP_CPU_CHECK = '1'
python scripts/report_semantic_analogue_experiment.py
```

## 11. 下一步优先级

1. 给“新信息还是重述”、变化幅度、相对预期和披露阶段增加可核验字段，
   建立人工标注的小样本，先测字段与案例适用性的准确率。
2. 给规划模型补充按需搜索和读取原文的工具；摘录不够时能主动补证据，
   而不是把 unknown 一律解释为没有信息。保留来源、时点与检索结果盲排序检查。
3. 在语义质量可测后扩大历史案例，并用新的时间段比较同数据、同风险约束的策略。
   目标收益、模型预测和达标概率分开检验，不能把小样本集成成功当成收益验证。

## 附录：真实模型逐步研究轨迹

{"\n\n".join(traces)}
"""
    REPORT.write_text(document, encoding="utf-8")


if __name__ == "__main__":
    main()
