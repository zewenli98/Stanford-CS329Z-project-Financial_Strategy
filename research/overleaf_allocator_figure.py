"""Render the six-month allocator comparison for the Overleaf Results section."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "model_panel_october/e2/paired_vs_manager.csv"
OUTPUT = ROOT / "overleaf_update/figures/allocator_protocols.pdf"


def main():
    with SOURCE.open(encoding="utf-8", newline="") as data:
        rows = {
            (row["method"], row["protocol"]): row
            for row in csv.DictReader(data)
            if row["method"] in {"FDA_low", "FDA_beta"} and row["scope"] == "six_paired"
            and row["signal"] == "B" and row["outcome"] == "joint"
        }
    protocols = ["native_free_cash_0bp", "matched_cash20_5bp"]
    styles = [
        ("FDA_low", "Low-range rule", "#17665f", "o", "-", -0.045),
        ("FDA_beta", "Beta/range rule", "#8c481c", "s", "--", 0.045),
    ]
    assert len(rows) == 4 and {row["dates"] for row in rows.values()} == {"129"}
    plt.rcParams.update({"font.size": 8.4, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(5.45, 2.0))
    fig.subplots_adjust(left=0.15, right=0.99, bottom=0.23, top=0.84)
    for key, label, color, marker, linestyle, offset in styles:
        means, lower, upper = [], [], []
        for protocol in protocols:
            row = rows[key, protocol]
            mean, lo, hi = [100 * float(row[name]) for name in ("delta_vs_native_B", "lo", "hi")]
            assert lo <= mean <= hi
            means.append(mean)
            lower.append(mean - lo)
            upper.append(hi - mean)
        x = [offset, 1 + offset]
        ax.errorbar(
            x, means, yerr=[lower, upper], color=color, fmt=marker, linestyle=linestyle,
            linewidth=1.5, elinewidth=1.0, markersize=5, capsize=3, label=label,
        )
        for i, mean in enumerate(means):
            ax.annotate(
                f"{mean:+.2f}".replace("-", "−"), (x[i], mean),
                xytext=(-12 if i == 0 else 12, 0), textcoords="offset points",
                ha="right" if i == 0 else "left", va="center", color=color, fontweight="bold",
                bbox=dict(boxstyle="square,pad=0.1", facecolor="white", edgecolor="none"),
            )
    ax.set_xlim(-0.39, 1.40)
    ax.set_ylim(-10, 17.4)
    ax.set_yticks([-10, -5, 0, 5, 10, 15])
    ax.set_ylabel("Rule minus Luna\nJoint hit rate (pp)")
    ax.set_xticks([0, 1], ["Flexible cash\nNo fee", "Fixed 20% cash\n5 bp per dollar traded"])
    ax.axhline(0, color="#616865", linewidth=0.9, zorder=0)
    ax.grid(axis="y", color="#e0e4e2", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, pad=4)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=2, frameon=False)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, metadata={"Title": "Allocator performance under two trading protocols",
                                  "CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
