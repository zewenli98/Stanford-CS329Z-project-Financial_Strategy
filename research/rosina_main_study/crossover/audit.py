"""Independently score the exported orders, using only bundled offline inputs."""

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ARMS = ("A", "B0", "B", "B0_repeat")


def load_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def paired_summary(selected):
    out = {}
    for other, strategies in [
        ("A", ("B", "B0", "H20")),
        ("H20", ("B0",)),
        ("B0", ("B", "B0_repeat")),
    ]:
        for strategy in strategies:
            if strategy not in selected[0] or other not in selected[0]:
                continue
            paired = [(cell[strategy], cell[other]) for cell in selected]
            gains = sum(b["risk"] and not a["risk"] for b, a in paired)
            losses = sum(a["risk"] and not b["risk"] for b, a in paired)
            out[f"{strategy}-{other}"] = {
                "paired": len(paired),
                "risk_gains": gains,
                "risk_losses": losses,
                "joint_gains": sum(b["joint"] and not a["joint"] for b, a in paired),
                "joint_losses": sum(a["joint"] and not b["joint"] for b, a in paired),
                "different_names": sum(
                    b["weights"].keys() != a["weights"].keys() for b, a in paired
                ),
                "different_orders": sum(b["weights"] != a["weights"] for b, a in paired),
                "mean_change_in_range_pp": 100 * mean(b["width"] - a["width"] for b, a in paired),
            }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    out = HERE / "full" if parser.parse_args().full else HERE
    records = json.loads((out / "decisions.json").read_bytes())
    score_folder = out
    expected_arms = ARMS
    if (out / "history20/decisions.json").is_file():
        score_folder = out / "history20"
        expected_arms = (*ARMS, "H20")
        records += json.loads((score_folder / "decisions.json").read_bytes())
    design = json.loads((out / "design.json").read_bytes())
    users = {u["user"]: u for u in design["profiles"]}
    by_day = defaultdict(dict)
    with gzip.open(HERE.parent / "attribution/stock_days.csv.gz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            by_day[r["session"]][r["symbol"]] = r
    native = {
        (r["date"], int(r["user"]), r["arm"]): r
        for r in load_csv(score_folder / "account_days.csv")
    }
    cells = defaultdict(dict)
    for record in records:
        day, arm = record["date"], record["arm"]
        quotes, seed = by_day[day], record["seed_basket"]
        assert len(seed) == len(set(seed)) == 5 and len(quotes) == 100
        # Prior NAV is 1, consisting of .2 in cash and .16 in each of the five stocks.
        old_at_fill = {s: 0.16 * float(quotes[s]["fill_vs_prev"]) for s in seed}
        nav_at_fill = 0.2 + math.fsum(old_at_fill.values())
        benchmark = next(iter(quotes.values()))
        index_range = float(benchmark["index_range"])
        index_ret = float(benchmark["index_return"])
        revised = {s for s, q in quotes.items() if abs(float(q["B"]) - float(q["B0"])) > 1e-12}
        assert {int(uid) for uid in record["orders"]} == users.keys()
        for uid, order in record["orders"].items():
            uid = int(uid)
            u = users[uid]
            weights = order["weights"]
            assert 2 <= len(weights) <= 5 and max(weights.values()) <= 0.4 + 1e-10
            assert min(weights.values()) > 0 and abs(sum(weights.values()) - 0.8) < 1e-10
            ret = (
                nav_at_fill
                * (
                    0.2
                    + math.fsum(w * float(quotes[s]["close_vs_fill"]) for s, w in weights.items())
                )
                - 1
            )
            width = math.fsum(w * float(quotes[s]["width"]) for s, w in weights.items())
            turnover_dollars = math.fsum(
                abs(nav_at_fill * weights.get(s, 0) - old_at_fill.get(s, 0))
                for s in weights.keys() | old_at_fill.keys()
            )
            cap = max(0, index_range + u["extra_volatility"])
            risk = width <= cap + 1e-12
            ret_hit = ret - index_ret >= u["excess_return"]
            joint5 = risk and ret - 0.0005 * turnover_dollars - index_ret >= u["excess_return"]
            expected = native[day, uid, arm]
            for metric, val in [
                ("joint", risk and ret_hit),
                ("range_hit", risk),
                ("return_hit", ret_hit),
                ("joint_5bp", joint5),
            ]:
                assert val == (expected[metric] == "True"), (day, uid, arm, metric)
            assert abs(ret - float(expected["portfolio_return"])) < 1e-12
            assert abs(width - float(expected["portfolio_range"])) < 1e-12
            cells[day, uid][arm] = dict(
                risk=risk,
                joint=risk and ret_hit,
                joint5=joint5,
                ret_hit=ret_hit,
                valid=order["valid"],
                weights=weights,
                width=width,
                revised_held=bool(weights.keys() & revised),
                over_cap=max(width - cap, 0),
                portfolio_ret=ret,
            )
    assert len(cells) == len(users) * len(design["sessions"])
    groups = {"all": list(cells.values())}
    for (day, uid), cell in cells.items():
        assert set(cell) == set(expected_arms)
        for label in (day[:7], users[uid]["group"]):
            groups.setdefault(label, []).append(cell)
    summary = {}
    for group, selected in groups.items():
        arms = {}
        for arm in expected_arms:
            rows = [cell[arm] for cell in selected]
            arms[arm] = {
                "n": len(rows),
                "valid": sum(r["valid"] for r in rows),
                "risk_hits": sum(r["risk"] for r in rows),
                "return_hits": sum(r["ret_hit"] for r in rows),
                "joint_hits": sum(r["joint"] for r in rows),
                "joint_hits_5bp": sum(r["joint5"] for r in rows),
                "holding_a_revised_stock": sum(r["revised_held"] for r in rows),
                "mean_cap_exceedance_pp": 100 * mean(r["over_cap"] for r in rows),
            }
        summary[group] = {"arms": arms, "paired": paired_summary(selected)}
    output = {"checked_account_arm_days": len(native), "groups": summary}
    (out / "audit.json").write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary["all"], indent=2))


if __name__ == "__main__":
    main()
