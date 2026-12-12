"""Plot error versus realized account compliance for managers and deterministic allocators."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
MARKERS = {"shuffled": "X", "H20": "s", "B0": "v", "B": "P", "oracle": "*"}
ORDER = ["oracle", "noisy25", "noisy50", "noisy75"]
COLORS = ["#145997", "#b4541f", "#397653"]


def figure():
    with (HERE / "summary.csv").open(newline="") as stream:
        manager = list(csv.DictReader(stream))
    sets = {
        "Luna manager": {
            r["arm"]: (
                float(r["all_mae_pp"]) if r["all_mae_pp"] else None,
                float(r["earnings_mae_pp"]) if r["earnings_mae_pp"] else None,
                100 * float(r["risk"]),
                100 * float(r["joint"]),
            )
            for r in manager
        }
    }
    overlay = HERE.parent / "e2/e3_overlay.csv"
    if overlay.is_file():
        with overlay.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        for r in rows:
            # E2 writes MAE as a decimal return; normalize to percentage points.
            reference = next(x for x in manager if x["arm"] == "B")
            if r["signal"] == "B":
                ratio = float(reference["all_mae_pp"]) / float(r["mae_all"])
                break
        if not any(abs(ratio - unit) < 1e-6 for unit in (1, 100)):
            raise ValueError("Unknown E2 MAE units or different dates")
        for r in rows:
            key = r["signal"]
            if key in sets["Luna manager"] and key != "A":
                point = (
                    ratio * float(r["mae_all"]),
                    ratio * float(r["mae_earnings"]),
                    100 * float(r["risk_hit"]),
                    100 * float(r["joint_hit"]),
                )
                own = sets["Luna manager"][key]
                if abs(point[0] - own[0]) > 1e-7 or abs(point[1] - own[1]) > 1e-7:
                    raise ValueError("The E2 overlay used different forecast errors")
                sets.setdefault(r["strategy"], {})[key] = point
    fig, axes = plt.subplots(2, 2, figsize=(11.3, 7.4), sharex="col", sharey="row")
    for col in range(2):
        for row in range(2):
            axis = axes[row, col]
            for series, color in zip(sets.values(), COLORS, strict=False):
                curve = [series[k] for k in ORDER if k in series]
                if curve:
                    axis.plot(
                        [p[col] for p in curve],
                        [p[row + 2] for p in curve],
                        color=color,
                        lw=1.6,
                        marker="o",
                        ms=5,
                        alpha=0.85,
                        zorder=2,
                    )
                for sig, mark in MARKERS.items():
                    if sig in series:
                        p = series[sig]
                        axis.scatter(
                            p[col],
                            p[row + 2],
                            marker=mark,
                            s=88 if mark == "*" else 49,
                            c=color,
                            edgecolors="white",
                            linewidths=0.5,
                            zorder=3,
                        )
            axis.axhline(
                sets["Luna manager"]["A"][row + 2], ls=":", color="#62717a", lw=1.25, zorder=0
            )
            axis.grid(axis="y", color="#e0e6e9", linestyle="-", linewidth=0.7)
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(labelsize=10)
        axes[1, col].set_xlabel("Forecast MAE (percentage points)")
    axes[0, 0].set_title("All 3,100 stock-days", fontweight="bold", loc="left")
    axes[0, 1].set_title("102 eligible earnings stock-days", fontweight="bold", loc="left")
    axes[0, 0].set_ylabel("Risk cap met (%)")
    axes[1, 0].set_ylabel("Both goals met (%)")
    fig.suptitle(
        "Forecast error and portfolio goals on 31 earnings sessions",
        x=0.073,
        y=0.985,
        ha="left",
        fontweight="bold",
        fontsize=18,
    )
    curves = [
        Line2D([], [], color=c, lw=2, label=k.replace("_", " "))
        for k, c in zip(sets, COLORS, strict=False)
    ]
    curves.append(Line2D([], [], color="#62717a", ls=":", label="Manager A (no forecast)"))
    markers = [
        Line2D([], [], marker=m, color="#30373c", ls="None", label=label)
        for label, m in [
            ("Shuffled", "X"),
            ("H20", "s"),
            ("B0", "v"),
            ("B", "P"),
            ("Oracle", "*"),
            ("Noisy oracle", "o"),
        ]
    ]
    fig.legend(
        handles=curves,
        loc="lower center",
        bbox_to_anchor=(0.51, 0.053),
        ncol=len(curves),
        frameon=False,
    )
    fig.legend(
        handles=markers, loc="lower center", bbox_to_anchor=(0.51, 0.012), ncol=6, frameon=False
    )
    fig.subplots_adjust(top=0.88, bottom=0.18, left=0.075, right=0.985, hspace=0.24, wspace=0.13)
    fig.savefig(HERE / "forecast_and_accounts.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    figure()
