"""Plot the Results figure and verify its 15 paired estimates from frozen daily data."""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
E3 = HERE / "model_panel_october" / "e3"
FIGURE = HERE / "overleaf_update" / "figures" / "signal_ablation.pdf"
ROWS = [
    ("H20", "shuffled", "Correct vs. shuffled H20"),
    ("values_only", "A", "20-day values vs. history"),
    ("H20", "rank_no_hint", "Add usage instructions"),
    ("B", "B0", "Research revisions vs. B0"),
    ("oracle", "B", "Oracle vs. B (ex post)"),
]
PANELS = [("risk", "Risk range limit"), ("joint", "Both goals"), ("return_hit", "Return target")]


def read_table(filename):
    with (E3 / filename).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def verified_estimates():
    contrasts = {
        (r["treatment"], r["control"], r["metric"]): np.array(
            [float(r[col]) for col in ("delta_pp", "low_pp", "high_pp")]
        )
        for r in read_table("contrasts.csv")
    }
    by_day = read_table("by_day.csv")
    days = sorted({r["date"] for r in by_day})
    seeds = sorted({r["seed"] for r in by_day})
    assert len(days) == 31 and seeds == ["329", "330"]
    daily = {(r["arm"], r["date"], r["seed"]): r for r in by_day}
    assert len(daily) == len(by_day)
    sample = np.random.default_rng(329).integers(len(days), size=(10_000, len(days)))
    for treatment, control, _ in ROWS:
        for metric, _ in PANELS:
            gaps = np.array(
                [
                    np.mean(
                        [
                            float(daily[treatment, day, seed][metric])
                            - float(daily[control, day, seed][metric])
                            for seed in seeds
                        ]
                    )
                    for day in days
                ]
            )
            interval = np.quantile(gaps[sample].mean(axis=1), [0.025, 0.975])
            np.testing.assert_allclose(
                100 * np.array([gaps.mean(), *interval]),
                contrasts[treatment, control, metric],
                rtol=0,
                atol=1e-10,
            )
    return contrasts


def main():
    contrasts = verified_estimates()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "pdf.fonttype": 42,
            "axes.unicode_minus": True,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.25), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.295, right=0.995, bottom=0.235, top=0.865, wspace=0.21)
    for panel, (metric, heading) in zip(axes, PANELS, strict=True):
        panel.set_xlim(-7, 25)
        panel.set_ylim(-0.5, 4.5)
        panel.set_xticks([-5, 0, 10, 20])
        panel.set_yticks([])
        panel.set_title(heading, fontsize=9, weight="semibold", pad=5)
        panel.spines[["left", "right", "top"]].set_visible(False)
        panel.spines["bottom"].set_color("#7F8588")
        panel.spines["bottom"].set_linewidth(0.55)
        panel.tick_params(axis="x", labelsize=7.35, pad=2, width=0.55, length=2.5)
        panel.axvline(0, color="#686F72", linewidth=0.7, linestyle=(0, (2.5, 2)), zorder=1)
        for index, (treatment, control, label) in enumerate(ROWS):
            y = len(ROWS) - 1 - index
            mean, low, high = contrasts[treatment, control, metric]
            primary = index == 0
            color = "#164E63" if primary else "#303A40"
            panel.axhline(y, color="#E1E5E7", linewidth=0.45, zorder=0)
            panel.errorbar(
                mean,
                y,
                xerr=[[mean - low], [high - mean]],
                fmt="D" if treatment == "oracle" else "o",
                markersize=4.5 if primary else 3.9,
                markerfacecolor="white" if treatment == "oracle" else color,
                markeredgewidth=0.9,
                color=color,
                elinewidth=1.5 if primary else 1.1,
                capsize=2,
                zorder=3,
            )
            if panel is axes[0]:
                panel.text(
                    -0.08,
                    y,
                    label,
                    transform=panel.get_yaxis_transform(),
                    ha="right",
                    va="center",
                    fontsize=7.8,
                    weight="semibold" if primary else "normal",
                    color=color,
                )
    fig.text(
        0.645, 0.045, "Change in attainment (percentage points)", ha="center", fontsize=8
    )
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
