"""Draw the paper's Luna month comparison from the paired results of each run."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
PANEL = HERE / "model_panel_october"
OUTPUT = HERE / "overleaf_update/figures/luna_transfer.pdf"
OUTCOMES = {
    "risk": "Risk range limit met",
    "return": "Return target met",
    "joint": "Both goals met",
}


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def intervals():
    october = {}
    for row in records(PANEL / "e1/contrasts.csv"):
        if row["model"] == "luna" and row["group"] == "all":
            metric = "return" if row["metric"] == "hit" else row["metric"]
            if metric in OUTCOMES:
                assert metric not in october
                october[metric] = tuple(float(row[k]) for k in ("delta_pp", "lo_pp", "hi_pp"))

    november = {}
    for row in records(PANEL / "e10/native/history/summary.csv"):
        if row["metric"] in OUTCOMES:
            assert row["metric"] not in november
            november[row["metric"]] = tuple(
                100 * float(row[k]) for k in ("b_minus_a", "date95_low", "date95_high")
            )
    assert october.keys() == november.keys() == OUTCOMES.keys()
    return october, november


def signed(value, decimals):
    if value == 0:
        return "0"
    return f"{value:+.{decimals}f}".replace("-", "−")


def main():
    october, november = intervals()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(5.5, 2.1))
    fig.subplots_adjust(left=0.25, right=0.894, top=0.80, bottom=0.235)
    months = [
        ("October (3 runs)", october, 0.165, "#254e67", "o", "#254e67"),
        ("November (1 run)", november, -0.165, "#864821", "D", "white"),
    ]
    handles = []
    for label, month, offset, edge, marker, face in months:
        handles.append(
            Line2D(
                [], [], label=label, color=edge, marker=marker, markerfacecolor=face,
                markeredgewidth=1.1, markersize=4.8, linewidth=1.2,
            )
        )
        for y, metric in zip((2, 1, 0), OUTCOMES, strict=True):
            value, low, high = month[metric]
            assert low <= value <= high
            ax.errorbar(
                value, y + offset, xerr=[[value - low], [high - value]], fmt=marker,
                color=edge, markerfacecolor=face, markeredgewidth=1.1, markersize=4.8,
                elinewidth=1.2, capsize=2.4, zorder=3,
            )
            ax.text(
                1.105, y + offset, signed(value, 1), transform=ax.get_yaxis_transform(),
                va="center", ha="right", color=edge, fontsize=8,
            )
    ax.axvline(0, lw=0.9, color="#474747", ls=(0, (2.4, 2.2)), zorder=1)
    for tick in (10, 20, 30, 40):
        ax.axvline(tick, lw=0.55, color="#dedede", zorder=0)
    ax.set(
        xlim=(-7, 42), ylim=(-0.44, 2.44), yticks=(2, 1, 0),
        yticklabels=list(OUTCOMES.values()), xticks=(-5, 0, 10, 20, 30, 40),
        xlabel="Change in attainment with forecasts (B − A, percentage points)",
    )
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: signed(v, 0)))
    ax.tick_params(axis="y", length=0, pad=5)
    ax.tick_params(axis="x", length=2.5, color="#888888", pad=2)
    ax.xaxis.labelpad = 3
    for side in ("top", "left", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#adadad")
    ax.spines["bottom"].set_linewidth(0.6)
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.975), frameon=False,
        ncol=2, columnspacing=1.8, handlelength=1.5, handletextpad=0.55,
    )
    fig.text(0.965, 0.865, "B − A", ha="right", va="center", fontsize=7.5)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        OUTPUT,
        metadata={"Title": "Luna forecast effects by month and outcome", "CreationDate": None},
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
