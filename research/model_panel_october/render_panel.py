"""Populate the report's October table directly from the verified paired contrasts."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = {
    "luna": "GPT-5.6 Luna",
    "4o-mini": "GPT-4o mini",
    "4.1-mini": "GPT-4.1 mini",
    "5-mini": "GPT-5 mini",
    "qwen32": "Qwen3-32B",
    "qwen235": "Qwen3-235B",
}


def main():
    with (HERE / "e1/contrasts.csv").open() as f:
        rows = {(r["model"], r["metric"]): r for r in csv.DictReader(f) if r["group"] == "all"}
    with (HERE / "e1/common_exposure.csv").open() as f:
        common = {
            r["model"]: float(r["delta_pp"])
            for r in csv.DictReader(f)
            if r["group"] == "all" and r["metric"] == "joint"
        }
    text = [
        "| 经理模型 | 仅历史 A | 增加预测 B | B−A，百分点 [95% 区间] "
        "| 跨重复标准差，百分点 | Holm 校正 p | 同股票敞口重算的 B−A |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, label in NAMES.items():
        if (name, "joint") not in rows:
            continue
        r = rows[name, "joint"]
        a, b, delta, lo, hi, sd, p = (
            float(r[k])
            for k in ("A", "B", "delta_pp", "lo_pp", "hi_pp", "seed_sd_pp", "p_holm_primary")
        )
        text.append(
            f"| {label} | {100 * a:.2f}% | {100 * b:.2f}% | {delta:+.2f} [{lo:+.2f}, {hi:+.2f}] "
            f"| {sd:.2f} | {p:.4f} | {common[name]:+.2f} |"
        )
    doc = HERE / "README.md"
    source = doc.read_text(encoding="utf-8")
    start, rest = source.split("<!-- october-panel -->", 1)
    _, end = rest.split("<!-- end-october-panel -->", 1)
    doc.write_text(
        start + "<!-- october-panel -->\n" + "\n".join(text) + "\n<!-- end-october-panel -->" + end,
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
