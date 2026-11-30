"""Local-only, frozen-data analogue probe; never calls providers or downloads data."""

from __future__ import annotations

import html
import json
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")

import numpy as np  # noqa: E402

from financial_strategy.portfolio.analogues import (  # noqa: E402
    AnaloguePolicy,
    EventQuery,
    HistoricalCase,
    decision_envelope,
    estimate,
    research,
    retrieve,
)
from financial_strategy.portfolio.core import (  # noqa: E402
    FEATURES,
    Limits,
    detect_features,
    optimize,
    settle_period,
)
from financial_strategy.portfolio.cycle_model import RiskSetting, market_inputs  # noqa: E402
from financial_strategy.portfolio.study import (  # noqa: E402
    BASKETS,
    LAB,
    Dataset,
    cutoff,
    dump,
    sha,
)

OUT = ROOT / "runs/event_analogue_v1"
POLICY = AnaloguePolicy()


def register():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "plan.json"
    if path.exists():
        raise RuntimeError("refusing to overwrite registered analogue experiment")
    plan = {
        "created_at": datetime.now(UTC).isoformat(),
        "paid_budget_usd": 0,
        "network_calls": False,
        "llm_calls": False,
        "policy": asdict(POLICY),
        "start": "2025-01-02",
        "horizon": 20,
        "forecast_cases_max": 240,
        "forecast_sampling": "equally spaced chronological events, without consulting outcomes",
        "allocation_sampling": "first fresh-event date then >=20 sessions apart per basket",
        "allocation_risk_multiple": 1.25,
        "allocation_initial": "equal fixed 8 holdings",
        "arms": ["base", "category_only", "state_analogue"],
        "outcome": "20-session open/open price return minus frozen Nasdaq/base forecast",
        "missing": ["consensus surprise", "valuation", "reliably standardized sectors"],
        "limitations": [
            "reused historical archive, exploratory, not unseen confirmation",
            "lexical event families/directions are proxies, not semantic agent extraction",
            "rolling, matured labels can be added online; hyperparameters never tuned in probe",
            "40-session blocks reduce common-period duplication but do not prove independence",
            "uncertainty envelope is about conditional mean, not calibrated outcome probability",
            "allocation snapshots reset to equal holdings; not a continuous NAV backtest",
            "common market/base-forecast errors remain in labels; no causal event-effect claim",
        ],
        "source_sha256": {f: sha(LAB / f) for f in ("metadata.json", "prices.npz", "corpus.json")},
        "code_sha256": {
            f: sha(ROOT / f)
            for f in (
                "scripts/run_event_analogue_probe.py",
                "src/financial_strategy/portfolio/analogues.py",
            )
        },
    }
    dump(path, plan)
    return plan


def build_cases(ds, index):
    events = defaultdict(list)
    for rows in ds.by_symbol.values():
        for t, doc in rows:
            events[(doc.symbol, doc.event_id)].append((t, doc))
    cache, bank, provenance = {}, [], {}
    for (symbol, event_id), docs in sorted(events.items()):
        t = min(day for day, _ in docs)
        if t < 127 or t + 21 >= len(ds.dates):
            continue
        # Accession exhibits becoming available later are not included early.
        known = [doc for day, doc in docs if day == t and doc.available_at <= cutoff(ds.dates[t])]
        flags = np.zeros(len(FEATURES))
        positive, negative, spans = False, False, []
        for doc in known:
            flags = np.maximum(flags, detect_features(doc.text))
            for direction, pattern in (
                (
                    1,
                    r"\b(?:raises?|increases?|raised|increased)\b[^.\n]{0,45}\b(?:guidance|outlook)\b",
                ),
                (
                    -1,
                    r"\b(?:lowers?|reduces?|lowered|reduced)\b[^.\n]{0,45}\b(?:guidance|outlook)\b",
                ),
            ):
                match = re.search(pattern, doc.text, re.I)
                if match:
                    positive |= direction == 1
                    negative |= direction == -1
                    spans.append(
                        {
                            "document_id": doc.document_id,
                            "direction": direction,
                            "quote": match.group(),
                            "start": match.start(),
                            "end": match.end(),
                            "sha256": doc.sha256,
                        }
                    )
        tags = tuple(f for f, present in zip(FEATURES, flags, strict=True) if present)
        if not tags:
            continue
        # These are lexical families, explicitly not a semantic surprise classifier.
        family = next(
            f
            for f in ("earnings", "guidance", "buyback", "dividend", "litigation_regulatory")
            if f in tags
        )
        if t not in cache:
            mu, cov, ref, beta = market_inputs(ds.closes, index, t)
            cache[t] = mu, np.sqrt(np.diag(cov)), ref, beta
        mu, stock_vol, ref, beta = cache[t]
        j = ds.si[symbol]
        market_momentum = index[t - 1] / index[t - 21] - 1
        stock_momentum = ds.closes[t - 1, j] / ds.closes[t - 21, j] - 1
        state = (
            np.log(stock_vol[j] / 0.25),
            np.log(ref["annual_vol"] / 0.20),
            stock_momentum / (stock_vol[j] * np.sqrt(20 / 252)),
            market_momentum / (ref["annual_vol"] * np.sqrt(20 / 252)),
            beta[j] / 1.5,
        )
        query = EventQuery(
            symbol + ":" + event_id,
            symbol,
            t,
            cutoff(ds.dates[t]),
            family,
            tags,
            tuple(float(x) for x in state),
            1 if positive and not negative else (-1 if negative and not positive else None),
            tuple(doc.document_id for doc in known),
        )
        actual = float(ds.opens[t + 20, j] / ds.opens[t, j] - 1)
        bank.append(HistoricalCase(query, t + 20, cutoff(ds.dates[t + 21]), actual - mu[j]))
        provenance[query.key] = {
            "date": ds.dates[t],
            "base_forecast": float(mu[j]),
            "actual": actual,
            "direction_evidence": spans,
            "source_ids": list(query.source_ids),
        }
    return bank, provenance


def forecast_probe(bank, provenance):
    eligible = sorted(
        [c for c in bank if c.event.asof[:10] >= "2025-01-02"],
        key=lambda c: (c.event.decision_index, c.event.key),
    )
    chosen = [
        eligible[i] for i in np.linspace(0, len(eligible) - 1, min(240, len(eligible)), dtype=int)
    ]
    rows = []
    for case in chosen:
        q = case.event
        matches = retrieve(q, bank, 48, POLICY)
        evidence = estimate(matches, POLICY)
        neutral = EventQuery(q.key, q.symbol, q.decision_index, q.asof, q.family, (), (0.0,) * 5)
        neutral_bank = [
            HistoricalCase(
                EventQuery(
                    c.event.key,
                    c.event.symbol,
                    c.event.decision_index,
                    c.event.asof,
                    c.event.family,
                    (),
                    (0.0,) * 5,
                ),
                c.outcome_end_index,
                c.outcome_available_at,
                c.residual_return,
            )
            for c in bank
        ]
        category = estimate(retrieve(neutral, neutral_bank, 48, POLICY), POLICY)
        rows.append(
            {
                "id": q.key,
                "date": q.asof[:10],
                "family": q.family,
                "base": 0.0,
                "category_only": category["delta"],
                "state_analogue": evidence["delta"],
                "actual_residual": case.residual_return,
                "evidence": evidence,
                "case_ids": [m.case.event.key for m in matches],
                "base_forecast": provenance[q.key]["base_forecast"],
            }
        )
    metrics = {}
    for arm in ("base", "category_only", "state_analogue"):
        errors = np.array([r[arm] - r["actual_residual"] for r in rows])
        metrics[arm] = {
            "rmse": float(np.sqrt(np.mean(errors**2))),
            "mae": float(np.mean(abs(errors))),
        }
    return rows, metrics


def allocation_probe(ds, index, bank):
    rows = []
    by_day = defaultdict(list)
    for case in bank:
        if case.event.asof[:10] >= "2025-01-02":
            by_day[case.event.decision_index].append(case.event)
    for basket, symbols in BASKETS.items():
        columns = [ds.si[s] for s in symbols]
        close = ds.closes[:, columns]
        current = np.full(8, 1 / 8)
        next_index = 0
        for t, events in sorted(by_day.items()):
            fresh = [q for q in events if q.symbol in symbols]
            if not fresh or t < next_index:
                continue
            next_index = t + 20
            mu, cov, *_ = market_inputs(close, index, t)
            risk = RiskSetting(value=1.25).resolve(cov)
            limits = Limits(annual_vol=risk["cap"], max_turnover=0.34)
            base = optimize(mu, cov, current, limits)
            initial = {"delta": 0.0, "lower": -0.01, "upper": 0.01}
            priorities = [
                (
                    decision_envelope(
                        mu, cov, current, limits, symbols.index(q.symbol), initial
                    ).get("max_regret", 0),
                    q,
                )
                for q in fresh
            ]
            priorities.sort(key=lambda x: (-x[0], x[1].key))
            query = priorities[0][1]
            labels = ds.opens[t + 1 : t + 21, columns] / ds.opens[t : t + 20, columns] - 1
            entry = {
                "basket": basket,
                "date": ds.dates[t],
                "query": query.key,
                "risk_cap": risk["cap"],
                "arms": {},
                "question_priorities": [(v, q.key) for v, q in priorities],
            }
            for arm in ("base", "category_only", "state_analogue"):
                trace = (
                    None
                    if arm == "base"
                    else research(
                        query,
                        bank,
                        mu,
                        cov,
                        current,
                        limits,
                        symbols.index(query.symbol),
                        POLICY,
                        pooled=arm == "category_only",
                    )
                )
                solution = base.to_dict() if trace is None else trace["selected"]
                if solution["status"] != "optimal":
                    entry["arms"][arm] = {"status": solution["status"], "trace": trace}
                    continue
                _, daily = settle_period(solution["weights"], labels, solution["fee_fraction"])
                entry["arms"][arm] = {
                    "status": solution["status"],
                    "solution": solution,
                    "net_return": float(np.prod(1 + daily) - 1),
                    "future_annual_vol": float(np.std(daily, ddof=1) * np.sqrt(252)),
                    "future_risk_exceeded": bool(
                        np.std(daily, ddof=1) * np.sqrt(252) > risk["cap"]
                    ),
                    "trace": trace,
                }
            rows.append(entry)
            print(
                json.dumps({"allocation_probe": len(rows), "basket": basket, "date": ds.dates[t]}),
                flush=True,
            )
    return rows


def report(summary):
    esc = html.escape
    frows = "".join(
        f"<tr><td>{arm}</td><td>{m['rmse']:.3%}</td><td>{m['mae']:.3%}</td></tr>"
        for arm, m in summary["forecast_metrics"].items()
    )
    arows = "".join(
        f"<tr><td>{arm}</td><td>{m['snapshots']}</td>"
        f"<td>{m['mean_net_return']:.3%}</td><td>{m['mean_paired_gain']:+.3%}</td>"
        f"<td>{m['future_risk_exceed_rate']:.1%}</td></tr>"
        for arm, m in summary["allocation_metrics"].items()
    )
    text = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>历史事件类比原型</title>
<style>body{{font:17px/1.8 system-ui,sans-serif;background:#f6f3eb;color:#24332e;margin:0}}
main{{max-width:1050px;margin:40px auto;padding:30px;background:#fffef9;border-radius:18px}}
h1,h2{{line-height:1.4}}table{{border-collapse:collapse;width:100%;font-size:15px}}
td,th{{padding:10px;border-bottom:1px solid #ddd;text-align:left}}.scroll{{overflow:auto}}
.note{{padding:18px;background:#fff1ce;border-left:4px solid #ad8040}}pre{{overflow:auto;
font-size:13px;background:#edf2ec;padding:20px}}@media(max-width:700px){{main{{margin:0;padding:18px}}}}
</style><main><p>Portfolio research / analogue prototype · $0 模型费用 · 无下载</p>
<h1>历史事件 → 可核验类比 → 优化输入 → 有界研究</h1>
<p>{summary["cases"]} 个成熟标签事件；{summary["forecast_cases"]} 个按时间预选的预测检查；
{summary["allocation_snapshots"]} 个持仓配置快照。没有调用 LLM，控制器是数值代理原型。</p>
<div class="note">本轮验证接口与失败路径，不声称历史类比有效、因果效应成立或获得可靠概率。
所有评估仍使用此前接触过的历史数据。</div>
<h2>相似性先于结果</h2><p>先按事件类别、已知方向、标签成熟时间过滤；按公告标签与
事件前的个股/纳指波动、标准化20日动量和 beta 排序。方向未知单独标记，不伪装成方向一致。
排名不读取历史收益；同一公司同一40交易日块最多保留一个案例。</p>
<h2>从案例到数值</h2><p>历史标签为：20日开盘到开盘股票价格收益，减去当时冻结的基础预测。
先在40日时间块内汇总，再跨时间块估计平均残差；按有效时间块数量向零收缩，点增量限制在 ±1%。
至少6块、4家公司且有效块数不少于5，才允许非零增量。
收益输入 μ 为20日期望收益，协方差仍为原有年化矩阵。</p>
<p>均值敏感性区间采用两倍块均值标准误，并有20基点最小半径；证据不足时用 ±1% 的未解决情景。
这些是待校准政策参数。区间不表示单个事件收益范围，也不能转成目标利润达成概率。</p>
<h2>什么时候停止</h2><p>每轮检索12/24/48个候选，最多3轮；若证据充足，且区间两端的最大方案遗憾不超过2基点、
相对基础配置最差净改善不为负，允许使用增量。证据不足但所有情景都不影响决策时停止并用基础配置。
案例耗尽、预算耗尽或求解失败同样终止，保留基础配置并返回下一份公告的复核条件，供运行器登记。
风险、仓位、换手和费用约束与原优化器相同。</p>
<h2>预测检查</h2><p>误差单位是20日收益百分点；RMSE/MAE越低越好。base 为零事件增量，
category_only 只按类别筛选，state_analogue 增加状态相似性。相同过滤、聚类和收缩规则。</p>
<div class="scroll"><table><tr><th>方案</th><th>RMSE</th><th>MAE</th></tr>{frows}</table></div>
<h2>配对配置快照</h2><p>每次均从固定8股等权仓位独立开始，风险上限为单股波动Q25的1.25倍，
每类组合的观察窗口相隔至少20交易日；不同组合仍共享市场。下面是快照平均值，不是连续策略年收益，
未模拟连续账户之间重置仓位的成本。future 风险比较20日实现波动与快照日上限，
属于噪声较大的描述性统计。</p>
<div class="scroll"><table><tr><th>方案</th><th>快照</th><th>平均20日净收益</th>
<th>相对base平均收益差</th><th>未来波动超限比例</th></tr>{arows}</table></div>
<h2>这次尚未解决什么</h2><p>公告类别和指引方向仍由词法代理提取，没有共识超预期、估值或可靠行业字段。
市场共同误差仍可能残留在标签里。40日块不保证统计独立，区间尚未做覆盖率校准。
不修改原有8个百分点目标斜率，不把条件均值区间充当未来利润概率，不替换当前主运行入口。</p>
<h2>完整审计摘要</h2><details><summary>展开参数、覆盖与停止原因</summary>
<pre>{esc(json.dumps(summary, ensure_ascii=False, indent=2))}</pre></details>
<p>本地记录：runs/event_analogue_v1/ · 实现：portfolio/analogues.py</p></main></html>"""
    (ROOT / "docs/event-analogue-prototype.html").write_text(text, encoding="utf-8")


def main():
    plan = register()
    ds = Dataset()
    index = np.load(ROOT / "runs/portfolio_cycle_v2/nasdaq_aligned.npy")
    bank, provenance = build_cases(ds, index)
    dump(OUT / "cases.json", [asdict(c) for c in bank])
    dump(OUT / "provenance.json", provenance)
    print(
        json.dumps({"cases": len(bank), "families": dict(Counter(c.event.family for c in bank))}),
        flush=True,
    )
    predictions, forecast_metrics = forecast_probe(bank, provenance)
    dump(OUT / "forecast.json", predictions)
    snapshots = allocation_probe(ds, index, bank)
    dump(OUT / "allocations.json", snapshots)
    metrics = {}
    for arm in plan["arms"]:
        valid = [
            r
            for r in snapshots
            if r["arms"][arm]["status"] == "optimal" and r["arms"]["base"]["status"] == "optimal"
        ]
        metrics[arm] = {
            "snapshots": len(valid),
            "mean_net_return": float(np.mean([r["arms"][arm]["net_return"] for r in valid])),
            "mean_paired_gain": float(
                np.mean(
                    [r["arms"][arm]["net_return"] - r["arms"]["base"]["net_return"] for r in valid]
                )
            ),
            "future_risk_exceed_rate": float(
                np.mean([r["arms"][arm]["future_risk_exceeded"] for r in valid])
            ),
            "stops": dict(Counter(r["arms"][arm]["trace"]["stop_reason"] for r in valid))
            if arm != "base"
            else {},
            "effects_used": sum(r["arms"][arm]["trace"]["effect_used"] for r in valid)
            if arm != "base"
            else 0,
        }
    summary = {
        "cases": len(bank),
        "forecast_cases": len(predictions),
        "allocation_snapshots": len(snapshots),
        "paid_usd": 0,
        "known_direction_cases": sum(c.event.direction is not None for c in bank),
        "forecast_supported": sum(r["evidence"]["supported"] for r in predictions),
        "forecast_metrics": forecast_metrics,
        "allocation_metrics": metrics,
        "policy": asdict(POLICY),
        "limitations": plan["limitations"],
    }
    dump(OUT / "summary.json", summary)
    report(summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
