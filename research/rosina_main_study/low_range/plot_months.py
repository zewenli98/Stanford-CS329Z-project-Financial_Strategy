"""Plot complete-month risk and joint target hits from the saved score table."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent


def main():
    with (HERE / "monthly.csv").open(encoding="utf-8", newline="") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["fill"] == "open" and r["bp"] == "5" and r["full_month"] == "true"
        ]
    colors = {"range120_k2": "#075e56", "range20_k2": "#bf621f", "seed5": "#686785"}
    labels = {
        "range120_k2": "120 sessions, 2 stocks",
        "range20_k2": "20 sessions, 2 stocks",
        "seed5": "5 seed stocks",
    }
    months = sorted({r["month"] for r in rows})
    fig, ax = plt.subplots(2, 1, figsize=(11.4, 6.5), sharex=True, layout="constrained")
    for axis, metric, label in zip(
        ax, ("risk_hits", "joint_hits"), ("Risk target met", "Both targets met"), strict=True
    ):
        for arm, color in colors.items():
            m = {r["month"]: r for r in rows if r["arm"] == arm}
            y = [int(m[t][metric]) / (50 * int(m[t]["sessions"])) for t in months]
            axis.plot(
                range(len(months)),
                y,
                color=color,
                lw=2 if arm == "range120_k2" else 1.4,
                linestyle="--" if arm == "range20_k2" else "-",
                label=labels[arm],
            )
        axis.set_ylabel(label)
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        axis.grid(axis="y", color="#dfdfdd", lw=0.7)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        for i in (11.5, 23.5):
            axis.axvline(i, color="#bfbfbc", lw=0.8)
    ax[0].set_ylim(0.20, 1)
    ax[1].set_ylim(0, 0.5)
    ax[0].legend(loc="upper left", ncol=3, frameon=False)
    ax[-1].set_xticks(range(0, len(months), 4), [months[i] for i in range(0, len(months), 4)])
    fig.suptitle(
        "Monthly target attainment on the frozen 100-stock universe",
        x=0.065,
        ha="left",
        fontsize=16,
    )
    fig.savefig(HERE / "monthly_targets.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
