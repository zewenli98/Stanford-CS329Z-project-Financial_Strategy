"""Independently check temporal eligibility, fees, weights and paired probe results."""

import html
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")

import numpy as np  # noqa: E402

from financial_strategy.portfolio.core import Limits, diagnostics  # noqa: E402
from financial_strategy.portfolio.cycle_model import RiskSetting, market_inputs  # noqa: E402
from financial_strategy.portfolio.study import BASKETS, LAB, cutoff, dump, sha  # noqa: E402
from financial_strategy.portfolio.triggers import WatchCondition, instant  # noqa: E402

OUT = ROOT / "runs/event_analogue_v1"


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def main():
    plan, cases, predictions, allocations = (
        read(name) for name in ("plan.json", "cases.json", "forecast.json", "allocations.json")
    )
    summary = read("summary.json")
    source = json.loads((LAB / "metadata.json").read_text(encoding="utf-8"))
    prices = np.load(LAB / "prices.npz")
    index = np.load(ROOT / "runs/portfolio_cycle_v2/nasdaq_aligned.npy")
    dates, symbols = source["dates"], source["symbols"]
    errors, references, solutions = [], 0, 0
    proposal_diagnostics = {arm: [] for arm in ("category_only", "state_analogue")}
    for folder, hashes in ((LAB, plan["source_sha256"]), (ROOT, plan["code_sha256"])):
        for name, expected in hashes.items():
            if sha(folder / name) != expected:
                errors.append("source_changed:" + name)
    lookup = {c["event"]["key"]: c for c in cases}
    if len(lookup) != len(cases):
        errors.append("duplicate_case_identity")

    def check_matches(query, ids):
        nonlocal references
        seen = set()
        for key in ids:
            references += 1
            case = lookup[key]
            event = case["event"]
            if (
                case["outcome_end_index"] >= query["decision_index"]
                or instant(case["outcome_available_at"]) > instant(query["asof"])
                or event["key"] == query["key"]
                or event["family"] != query["family"]
            ):
                errors.append("ineligible_case:" + key)
            block = event["decision_index"] // plan["policy"]["block_sessions"]
            group = event["symbol"], block
            if group in seen:
                errors.append("duplicate_issuer_time_block:" + key)
            seen.add(group)

    for case in cases:
        t = case["event"]["decision_index"]
        if case["outcome_end_index"] != t + 20 or case["outcome_available_at"] != cutoff(
            dates[t + 21]
        ):
            errors.append("label_timing:" + case["event"]["key"])
    for prediction in predictions:
        case = lookup[prediction["id"]]
        check_matches(case["event"], prediction["case_ids"])
        j, t = symbols.index(case["event"]["symbol"]), case["event"]["decision_index"]
        actual = prices["opens"][t + 20, j] / prices["opens"][t, j] - 1
        if abs(actual - prediction["base_forecast"] - prediction["actual_residual"]) > 1e-12:
            errors.append("forecast_label_recalculation:" + prediction["id"])
    for arm, metrics in summary["forecast_metrics"].items():
        residuals = np.array([p[arm] - p["actual_residual"] for p in predictions])
        if (
            abs(np.sqrt(np.mean(residuals**2)) - metrics["rmse"]) > 1e-12
            or abs(np.mean(abs(residuals)) - metrics["mae"]) > 1e-12
        ):
            errors.append("forecast_metric_recalculation:" + arm)

    last_index = {}
    for snapshot in allocations:
        basket = snapshot["basket"]
        columns = [symbols.index(s) for s in BASKETS[basket]]
        t = dates.index(snapshot["date"])
        if t < last_index.get(basket, -100) + 20:
            errors.append("overlapping_allocation_window:" + basket)
        last_index[basket] = t
        _, cov, *_ = market_inputs(prices["closes"][:, columns], index, t)
        current = np.full(8, 1 / 8)
        cap = RiskSetting(value=1.25).resolve(cov)["cap"]
        limits = Limits(annual_vol=cap, max_turnover=0.34)
        for arm, value in snapshot["arms"].items():
            if value["status"] != "optimal":
                continue
            solutions += 1
            solution = value["solution"]
            w = np.asarray(solution["weights"])
            if max(diagnostics(w, cov, current, limits).values()) > 2e-7:
                errors.append("allocation_constraint:" + snapshot["date"] + arm)
            fee = float(0.001 * np.abs(w - current).sum())
            if abs(fee - solution["fee_fraction"]) > 1e-12:
                errors.append("allocation_fee:" + arm)
            levels = (prices["opens"][t : t + 21, columns] / prices["opens"][t, columns]) @ w
            daily = levels[1:] / levels[:-1] - 1
            daily[0] = (1 - fee) * (1 + daily[0]) - 1
            if abs(np.prod(1 + daily) - 1 - value["net_return"]) > 1e-10:
                errors.append("allocation_realized_return:" + arm)
            vol = float(np.std(daily, ddof=1) * np.sqrt(252))
            if abs(vol - value["future_annual_vol"]) > 1e-10:
                errors.append("allocation_realized_vol:" + arm)
            if bool(vol > cap) != value["future_risk_exceeded"]:
                errors.append("allocation_future_risk_check:" + arm)
            if value["trace"]:
                trace = value["trace"]
                final = trace["rounds"][-1]
                proposed = final["decision"]["candidate"]
                proposed_w = np.asarray(proposed["weights"])
                proposed_fee = 0.001 * np.abs(proposed_w - current).sum()
                proposed_return = (1 - proposed_fee) * float(
                    (prices["opens"][t + 20, columns] / prices["opens"][t, columns]) @ proposed_w
                ) - 1
                proposal_diagnostics[arm].append(
                    {
                        "date": snapshot["date"],
                        "basket": basket,
                        "evidence_supported": final["evidence"]["supported"],
                        "band_crosses_zero": final["evidence"]["lower"]
                        <= 0
                        <= final["evidence"]["upper"],
                        "weights_changed": bool(
                            np.max(
                                abs(proposed_w - np.asarray(final["decision"]["base"]["weights"]))
                            )
                            > 1e-5
                        ),
                        "ungated_mean_proposal_gain": float(
                            proposed_return - snapshot["arms"]["base"]["net_return"]
                        ),
                    }
                )
                check_matches(trace["query"], trace["case_ids"])
                if trace["query"]["decision_index"] != t:
                    errors.append("stale_event_snapshot")
                if trace["followup"]:
                    WatchCondition(**trace["followup"])
                if not trace["effect_used"]:
                    if solution != trace["rounds"][-1]["decision"]["base"]:
                        errors.append("unsupported_effect_used")
                else:
                    end = trace["rounds"][-1]
                    if (
                        not end["evidence"]["supported"]
                        or end["decision"]["max_regret"] > plan["policy"]["stop_regret"]
                        or end["decision"]["worst_gain_over_base"] < -1e-10
                    ):
                        errors.append("unstable_effect_used")
    tests = ET.parse(OUT / "tests.xml").getroot()[0].attrib
    diagnostic_summary = {
        arm: {
            "supported": sum(x["evidence_supported"] for x in rows),
            "bands_crossing_zero": sum(x["band_crosses_zero"] for x in rows),
            "mean_proposals_changing_weights": sum(x["weights_changed"] for x in rows),
            "posthoc_ungated_mean_proposal_gain": float(
                np.mean([x["ungated_mean_proposal_gain"] for x in rows])
            ),
        }
        for arm, rows in proposal_diagnostics.items()
    }
    dump(
        OUT / "proposal_diagnostics.json",
        {
            "kind": "posthoc_diagnostic_not_a_preregistered_deployed_arm",
            "summary": diagnostic_summary,
            "rows": proposal_diagnostics,
        },
    )
    result = {
        "passed": not errors,
        "errors": errors,
        "cases": len(cases),
        "eligible_case_references_checked": references,
        "allocations_checked": solutions,
        "tests": {k: int(tests[k]) for k in ("tests", "errors", "failures", "skipped")},
        "paid_usd": 0,
        "network_or_llm_calls": 0,
        "diagnostics": diagnostic_summary,
    }
    dump(OUT / "audit.json", result)
    print(json.dumps(result), flush=True)
    if errors:
        raise SystemExit(1)
    path = ROOT / "docs/event-analogue-prototype.html"
    marker = "<!-- independent audit -->"
    report = path.read_text(encoding="utf-8").split(marker)[0].replace("</main></html>", "")
    d = diagnostic_summary["state_analogue"]
    extra = f"""<h2>Agent 下一步工具接口（设计，尚未接入新LLM策略）</h2>
<p>inspect_event 核验当前事件的主语、时段、方向与预期变化，输出带引文的事实或缺失值；
retrieve_cases 按已核验字段检索，inspect_case 阅读案例原文并解释差异；
estimate_effect 使用锁定的完整检索集合，compare_portfolios 比较基础与情景方案；
register_watch 通过现有运行器登记可执行的后续观察条件。</p>
<p>每次继续研究需说明尚未解决的问题及其可能改变的配置。若缺少方向/超预期，应先查证当前事件；
若时间块不足，再扩大历史范围；若案例结构不匹配，先查差异而非不断加样本。
不能因为看到不喜欢的历史收益而删除案例或改写查询；修改检索条件必须有新的引用事实支持。</p>
<h2>独立复核与未放行原因</h2><p>{d["bands_crossing_zero"]}个类比配置的敏感性区间跨零；
{d["mean_proposals_changing_weights"]}个点估计方案本来会改变配置，但没有通过本轮放行规则。
主三组最终配置完全一致，因此收益和未来风险一致，不能解读为类比策略已经控制住风险。</p>
<p>另行检查已计算的未放行点估计方案，仅用于事后诊断，不是预登记主策略，也不据此修改阈值。
其相对base的平均20日收益差为 {d["posthoc_ungated_mean_proposal_gain"] * 100:+.3f} 个百分点。</p>"""
    report += (
        marker
        + extra
        + "<pre>"
        + html.escape(json.dumps(result, ensure_ascii=False, indent=2))
        + "</pre>"
    )
    path.write_text(report + "</main></html>", encoding="utf-8")


if __name__ == "__main__":
    main()
