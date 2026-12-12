"""Create the paired day-block interval figure from summary.csv using Matplotlib."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
PERIODS = (
    "2025-06",
    "2025-10",
    "2025-12",
    "2026-06",
    "2026-08",
    "2026-09",
    "2026-10",
    "2025 extension",
    "Aug–Oct",
    "All five",
    "All six",
)
LABELS = (
    "Jun 2025",
    "Oct 2025",
    "Dec 2025",
    "Jun 2026 (4 days)",
    "Aug 2026",
    "Sep 2026",
    "Oct 2026",
    "Jun & Dec 2025",
    "Aug–Oct 2026",
    "Five excl. Oct 2025",
    "All six months",
)


def main():
    with (HERE / "summary.csv").open(encoding="utf-8") as handle:
        table = {
            (r["protocol"], r["period"]): r for r in csv.DictReader(handle) if r["group"] == "all"
        }
    titles = {
        "native_free_cash_0bp": "Rosina chooses cash · zero fees",
        "matched_cash20_5bp": "Both hold 20% cash · 5 bp fees",
    }
    metrics = {"risk": ("#28626A", "Risk-limit hit"), "joint": ("#C2663D", "Both goals hit")}
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(10, 6.0))
    for (protocol, title), axis in zip(titles.items(), axes, strict=True):
        axis.axvline(0, color="#515762", lw=0.9)
        axis.axhline(6.5, color="#D8D9D7", lw=0.8)
        for y, period in enumerate(PERIODS):
            row = table.get((protocol, period))
            if not row:
                continue
            for j, (metric, (color, _)) in enumerate(metrics.items()):
                center = float(row[metric + "_delta_pp"])
                pos = y + (-0.13 if j == 0 else 0.13)
                if row.get(metric + "_lo_pp"):
                    lo, hi = (float(row[metric + "_" + side + "_pp"]) for side in ("lo", "hi"))
                    axis.plot([lo, hi], [pos, pos], color=color, lw=2, solid_capstyle="round")
                axis.plot(center, pos, "o", color=color, markersize=5.5)
        axis.set_title(title, fontsize=11, fontweight="semibold", loc="left", pad=13)
        axis.set_yticks(range(len(PERIODS)), LABELS)
        axis.set_ylim(len(PERIODS) - 0.45, -0.65)
        axis.grid(axis="x", color="#DADDDC", lw=0.6, alpha=0.6)
        axis.set_axisbelow(True)
        axis.spines[["top", "left", "right"]].set_visible(False)
        axis.spines["bottom"].set_color("#BCC0BE")
        axis.tick_params(length=0, pad=5)
    fig.suptitle(
        "Rosina B vs. the 120-day two-stock rule",
        x=0.13,
        y=0.99,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    fig.legend(
        handles=[Line2D([0], [0], color=c, marker="o", lw=2, label=t) for c, t in metrics.values()],
        loc="upper right",
        ncol=2,
        bbox_to_anchor=(0.99, 1),
        frameon=False,
        fontsize=9,
    )
    fig.supxlabel(
        "Rosina B minus the two-stock rule in account-day hit rate (percentage points)",
        y=0.09,
        fontsize=10,
    )
    fig.text(
        0.13,
        0.025,
        "95% intervals resample five-session blocks within each month. "
        "The June 2026 window is too short for an interval.",
        fontsize=9,
        color="#4B5154",
    )
    fig.subplots_adjust(left=0.13, right=0.98, top=0.78, bottom=0.21, wspace=0.09)
    fig.savefig(HERE / "paired_differences.png", dpi=170, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


if __name__ == "__main__":
    main()
