"""Rebuild the two research figures from final paired results without model calls."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MaxNLocator

HERE = Path(__file__).resolve().parent
INK = "#253744"
TEAL = "#136f75"
RUST = "#b2532e"


def read(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def draw(ax, table, categories, labels, subtitle):
    y = np.arange(len(categories))[::-1]
    ax.axvline(0, color="#768188", lw=1, zorder=1)
    for category, pos in zip(categories, y, strict=True):
        for metric, offset, color, marker in [
            ("risk", 0.14, TEAL, "o"),
            ("joint", -0.14, RUST, "s"),
        ]:
            value, low, high = table[category, metric]
            ax.hlines(pos + offset, low, high, linewidth=1.6, color=color, zorder=3)
            ax.plot(value, pos + offset, marker=marker, markersize=6, color=color, zorder=4)
    ax.set_yticks(y, labels=labels)
    ax.set_ylim(-0.6, len(categories) - 0.4)
    ax.set_title(subtitle, loc="left", fontsize=13, pad=14, fontweight="bold", color=INK)
    ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:+g}" if x else "0"))
    ax.set_xlabel("Difference in hit rate (percentage points)", fontsize=10)
    ax.grid(axis="x", color="#e3e6e6", lw=0.7)
    ax.tick_params(axis="both", length=0, labelsize=10, colors=INK, pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)


def main():
    cross = {}
    for row in read(HERE / "crossover/full/history20/contrasts.csv"):
        if row["valid_only"] == "False" and row["metric"] in ("range_hit", "joint"):
            metric = "risk" if row["metric"] == "range_hit" else "joint"
            cross[row["contrast"], metric] = [float(row[k]) for k in ("diff_pp", "lo_pp", "hi_pp")]
    portfolio = {}
    for row in read(HERE / "paired_months/summary.csv"):
        if row["metric"] in ("risk", "joint5"):
            metric = "risk" if row["metric"] == "risk" else "joint"
            portfolio[row["period"], metric] = [
                float(row[k]) for k in ("delta_pp", "lo_pp", "hi_pp")
            ]
    periods = sorted({key[0] for key in portfolio if key[0].startswith("20")}) + ["all"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9))
    fig.subplots_adjust(left=0.185, right=0.98, top=0.77, bottom=0.19, wspace=0.62)
    draw(
        axes[0],
        cross,
        ["H20-A", "B0-H20", "B-B0", "B0_repeat-B0"],
        [
            "20-day signal vs history",
            "Earnings multiplier added",
            "Agent revisions added",
            "Repeat baseline draw",
        ],
        "Same-state signal ablation",
    )
    draw(
        axes[1],
        portfolio,
        periods,
        [s.replace("all", "Pooled") for s in periods],
        "Rosina minus the 120-day rule",
    )
    for metric, color, marker in [("Range cap met", TEAL, "o"), ("Both goals met", RUST, "s")]:
        axes[0].plot([], [], marker=marker, linestyle="-", color=color, label=metric)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.08, 0.995),
        frameon=False,
        ncol=2,
    )
    fig.text(
        0.085,
        0.035,
        "Bars show 95% paired trading-day bootstrap intervals. "
        "The pooled monthly comparison keeps the observed month weights.",
        fontsize=9,
        color=INK,
    )
    fig.savefig(HERE / "ablation_and_months.png", dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
