"""Plot only observed months for each matched comparison."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    f = pd.read_csv(HERE / "month_pairs.csv")
    f = f[f.metric == "joint"].copy()
    f["when"] = pd.to_datetime(f.month + "-15")
    configs = [
        ("native_free_cash_0bp", "Flexible cash, zero fees", "#00786f", "o"),
        ("matched_cash20_5bp", "20% cash, 5 bp", "#9b4d32", "s"),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.8), sharex=True, layout="constrained")
    rows = [
        ("FDA_low_H20_minus_low120", "Low-range rule with 20-day history (H20)", True),
        ("Rosina_B_minus_low120", "Luna B with premarket forecasts", False),
    ]
    for ax, (key, title, connected) in zip(axes, rows, strict=True):
        data = f[f.comparison == key]
        if key == "Rosina_B_minus_low120" and "seven_native" in set(data["sample"]):
            keep = (data["sample"] == "seven_native") | (data.protocol == "matched_cash20_5bp")
            data = data[keep]
        for i, (protocol, label, color, marker) in enumerate(configs):
            series = data[data.protocol == protocol].sort_values("when")
            offset = pd.Timedelta(days=0 if connected else (-3 if i == 0 else 3))
            ax.plot(
                series.when + offset,
                series.delta_pp,
                color=color,
                marker=marker,
                linestyle="-" if connected else "None",
                linewidth=1.3,
                markersize=3.3 if connected else 7,
                label=label,
                zorder=3,
            )
        ax.axhline(0, color="#3e4847", linewidth=0.9)
        ax.grid(axis="y", color="#d9dddd", linewidth=0.65)
        ax.set_axisbelow(True)
        coverage = f"{data.month.nunique()} matched months"
        if key == "Rosina_B_minus_low120" and len(set(data.groupby("protocol").size())) > 1:
            coverage = "7 flexible-cash months, 6 fixed-cash months"
        ax.set_title(f"{title}  ·  {coverage}", loc="left", fontsize=12)
        ax.set_ylabel("Joint-hit difference (pp)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=0.025, y=0.17)
    axes[0].legend(loc="upper left", frameon=False, ncols=2, fontsize=9)
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    fig.suptitle(
        "Monthly performance relative to the 120-day low-range two-stock rule",
        fontsize=15,
        fontweight="bold",
    )
    fig.savefig(HERE / "monthly_comparisons.png", dpi=165, bbox_inches="tight")
    # The paper includes this vector version, which uses the standard PDF fonts.
    with matplotlib.rc_context({"pdf.use14corefonts": True, "pdf.compression": 9}):
        fig.savefig(HERE / "monthly_comparisons.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
