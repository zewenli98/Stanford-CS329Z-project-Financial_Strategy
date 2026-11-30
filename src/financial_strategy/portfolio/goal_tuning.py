"""Dev-only tuning of the goal controller, then a single registered test run.

The v1 test period (2025-07..2026-10) has already been looked at, so variants are
ranked on the development period only (decisions starting 2024-01..2024-12 with
126-session horizons ending before 2025-07-01). The selection rule is fixed here,
the selection is written to disk with a timestamp, and only then is the test
period re-run once ("second look", not a clean holdout).

    python -m financial_strategy.portfolio.goal_tuning tune --workers 24
    python -m financial_strategy.portfolio.goal_tuning confirm --workers 24
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from . import goal as G
from . import goal_study as S

OUT = S.ROOT / "runs/goal_v2"
VARIANTS = {
    "v1_minvar_q90": {"anchor": False, "derisk_frac": 0.0, "q": "0.9"},
    "v1_minvar_q75": {"anchor": False, "derisk_frac": 0.0, "q": "0.75"},
    "anchor_full_q90": {"anchor": True, "derisk_frac": 0.0, "q": "0.9"},
    "anchor_full_q75": {"anchor": True, "derisk_frac": 0.0, "q": "0.75"},
    "anchor_half_q90": {"anchor": True, "derisk_frac": 0.5, "q": "0.9"},
    "anchor_half_q75": {"anchor": True, "derisk_frac": 0.5, "q": "0.75"},
}
TUNE_PLAN = {
    "version": "goal_v2_dev_tuning",
    "reason": "v1 controller sat at concentrated min variance in 95% of reviews and lost "
    "hit rate versus equal weight; dev data show no upward vol bias (median realized/"
    "forecast vol 0.97), so only policy variants are tuned",
    "dev_horizon": 126,
    "dev_starts": "127..(first 2025-07-01 session - 126) step 20",
    "variants": VARIANTS,
    "goal_grid": {"targets": S.PLAN["targets"], "drawdowns": S.PLAN["drawdowns"]},
    "baskets": "same 63 as goal_v1",
    "selection_rule": "highest dev success rate (hit AND no breach) over all baskets x goals x "
    "starts; if within 0.5pp of the best, prefer lower dev breach rate",
    "confirm": "after selection is written, re-run test (H=126 main, H=252 secondary) once with "
    "goal_v1 (unchanged), goal_v2 (selected), goal_v2_cash20 and the fixed baselines",
}
FIXED = ("buy_hold", "ew_monthly", "minvar_monthly", "legacy_maxret")


def _dump(path, obj):
    S._dump(path, obj)


def _register(path, plan):
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        old.pop("registered_at", None)
        if old != json.loads(json.dumps(plan, default=float)):
            raise RuntimeError(f"{path.name} differs from the registered plan; refusing")
        return
    _dump(path, plan | {"registered_at": datetime.now(UTC).isoformat()})


def _dates():
    d = S.load_data()
    test = next(i for i, x in enumerate(d["dates"]) if x >= S.PLAN["test_start_date"])
    return d, test


def _goals(h):
    return [G.GoalSpec(T, h, D) for T in S.PLAN["targets"] for D in S.PLAN["drawdowns"]]


def _tune_basket(args):
    name, syms, starts, zq = args
    bk = S.Basket(syms)
    rows = []
    for s in starts:
        for arm in ("buy_hold", "ew_monthly", "legacy_maxret"):
            res = S.simulate(bk, s, 126, arm, None, zq["0.9"])
            rows += [S._row(name, s, 126, arm, g, res) for g in _goals(126)]
        for vname, v in VARIANTS.items():
            for g in _goals(126):
                res = S.simulate(bk, s, 126, "goal", g, zq[v["q"]], v)
                rows.append(S._row(name, s, 126, vname, g, res))
    return rows


def tune(workers):
    OUT.mkdir(parents=True, exist_ok=True)
    _register(OUT / "tune_plan.json", TUNE_PLAN)
    _, test = _dates()
    all_b = S.baskets()
    calib_path = OUT / "calibration.json"
    if calib_path.exists():
        calib = json.loads(calib_path.read_text(encoding="utf-8"))
    else:
        calib = S.calibrate_z(all_b, 126)
        _dump(calib_path, calib)
    zq = calib["z_by_quantile"]
    starts = list(range(127, test - 126 + 1, 20))
    jobs = [(n, syms, starts, zq) for n, syms in all_b.items()]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_tune_basket, jobs):
            rows += r
    _dump(OUT / "dev_rows.json", rows)
    table = {}
    for arm in sorted({r["arm"] for r in rows}):
        table[arm] = S._agg([r for r in rows if r["arm"] == arm], ci=True)
    ranked = sorted(VARIANTS, key=lambda k: -table[k]["success"])
    top = table[ranked[0]]["success"]
    near = [k for k in ranked if table[k]["success"] >= top - 0.005]
    chosen = min(near, key=lambda k: table[k]["breach"])
    selection = {
        "chosen": chosen,
        "variant": VARIANTS[chosen],
        "z": zq[VARIANTS[chosen]["q"]],
        "dev_table": table,
        "dev_starts": starts,
        "selected_at": datetime.now(UTC).isoformat(),
    }
    sel_path = OUT / "selection.json"
    if sel_path.exists():
        raise RuntimeError("selection already written; refusing to reselect")
    _dump(sel_path, selection)
    return selection


def _confirm_basket(args):
    name, syms, starts_by_h, z1, sel = args
    bk = S.Basket(syms)
    v = sel["variant"]
    rows = []
    for h, starts in starts_by_h.items():
        for s in starts:
            for arm in FIXED:
                res = S.simulate(bk, s, h, arm, None, z1)
                rows += [S._row(name, s, h, arm, g, res) for g in _goals(h)]
            for g in _goals(h):
                rows.append(S._row(name, s, h, "goal_v1", g, S.simulate(bk, s, h, "goal", g, z1)))
                rows.append(
                    S._row(name, s, h, "goal_v2", g, S.simulate(bk, s, h, "goal", g, sel["z"], v))
                )
                gc = replace(g, cash_cap=S.PLAN["cash_cap_ablation"])
                rows.append(
                    S._row(
                        name, s, h, "goal_v2_cash20", gc,
                        S.simulate(bk, s, h, "goal_cash20", gc, sel["z"], v),
                    )
                )
    return rows


def confirm(workers):
    sel_path = OUT / "selection.json"
    if not sel_path.exists():
        raise RuntimeError("run tune first; confirm requires a written selection")
    if (OUT / "test_rows.json").exists():
        raise RuntimeError("test already confirmed once; refusing a second look")
    sel = json.loads(sel_path.read_text(encoding="utf-8"))
    d, test = _dates()
    sec = next(i for i, x in enumerate(d["dates"]) if x >= S.PLAN["secondary_start_date"])
    last = len(d["dates"]) - 1
    starts = {
        126: list(range(test, last - 126 + 2, 20)),
        252: list(range(sec, last - 252 + 2, 20)),
    }
    z1 = json.loads((S.OUT / "calibration.json").read_text(encoding="utf-8"))["126"]["z"]
    jobs = [(n, syms, starts, z1, sel) for n, syms in S.baskets().items()]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_confirm_basket, jobs):
            rows += r
    _dump(OUT / "test_rows.json", rows)
    summary = {"by_arm": {}, "by_arm_goal": {}, "by_feasibility": {}}
    arms = FIXED + ("goal_v1", "goal_v2", "goal_v2_cash20")
    for h in (126, 252):
        hr = [r for r in rows if r["horizon"] == h]
        flag = {
            (r["basket"], r["start"], r["target"], r["max_dd"]): r["drawdown_feasible"]
            for r in hr
            if r["arm"] == "goal_v1"
        }
        for arm in arms:
            ar = [r for r in hr if r["arm"] == arm]
            summary["by_arm"][f"{h}/{arm}"] = S._agg(ar, ci=True)
            for T in S.PLAN["targets"]:
                for D in S.PLAN["drawdowns"]:
                    summary["by_arm_goal"][f"{h}/{arm}/T{T:.2f}/D{D:.2f}"] = S._agg(
                        [r for r in ar if r["target"] == T and r["max_dd"] == D]
                    )
            for f in (True, False):
                fr = [r for r in ar if flag.get((r["basket"], r["start"], r["target"], r["max_dd"])) is f]
                summary["by_feasibility"][f"{h}/{arm}/feasible={f}"] = S._agg(fr)
    _dump(OUT / "test_summary.json", summary)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["tune", "confirm"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = tune(a.workers) if a.command == "tune" else confirm(a.workers)
    keys = out["dev_table"] if a.command == "tune" else out["by_arm"]
    for k, v in keys.items():
        print(f"{k:28s} n={v['n']} success={v['success']:.3f} hit={v['hit']:.3f} breach={v['breach']:.3f} "
              f"ret={v['mean_return']:.3f} vol={v['mean_vol']:.3f} turn={v['mean_turnover']:.2f} cash={v['mean_cash']:.2f}")
    if a.command == "tune":
        print("chosen:", out["chosen"])


if __name__ == "__main__":
    main()
