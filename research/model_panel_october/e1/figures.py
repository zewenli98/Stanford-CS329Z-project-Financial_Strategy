"""Make standalone figures from complete, validated three-replicate results."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

HERE = Path(__file__).resolve().parent
LABELS = {
    "luna": "GPT-5.6 Luna",
    "4o-mini": "GPT-4o mini",
    "4.1-mini": "GPT-4.1 mini",
    "5-mini": "GPT-5 mini",
    "qwen32": "Qwen3 32B",
    "qwen235": "Qwen3 235B",
    "oss20": "GPT-OSS 20B",
    "gemini-lite": "Gemini 2.5 Flash Lite",
}


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    contrasts = {
        r["model"]: r
        for r in read(HERE / "contrasts.csv")
        if r["metric"] == "joint" and r["group"] == "all"
    }
    models = [s for s in LABELS if s in contrasts]
    seeds = read(HERE / "arm_replicates.csv")
    refs = read(HERE.parent / "e2/summary.csv")
    controls = {
        ("buy_hold", "none"): "Buy & hold",
        ("low120_pair", "none"): "120d pair",
        ("FDA_low", "B"): "Forecast allocator",
    }
    benchmarks = [
        (controls[(r["method"], r["signal"])], 100 * float(r["joint"]))
        for r in refs
        if r["scope"] == "october_2026"
        and r["protocol"] == "native_free_cash_0bp"
        and (r["method"], r["signal"]) in controls
    ]
    colors = ("#375B71", "#BC5D35")
    plt.rcParams.update(
        {
            "font.size": 10,
            "figure.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, ax = plt.subplots(figsize=(8.6, max(4.8, 0.48 * len(models) + 2.0)))
    for i, m in enumerate(models):
        x = [
            [100 * float(r["joint"]) for r in seeds if (r["model"], r["arm"]) == (m, a)]
            for a in ("A", "B")
        ]
        for j, values in enumerate(x):
            ax.scatter(values, i + np.array([-0.11, 0, 0.11]), s=16, color=colors[j], alpha=0.58)
        means = [np.mean(v) for v in x]
        ax.plot(means, [i, i], color="#A6B0B2", lw=2)
        for n, c in zip(means, colors, strict=True):
            ax.scatter([n], [i], color=c, s=62, zorder=5)
    for j, (_, n) in enumerate(sorted(benchmarks, key=lambda x: x[1])):
        ax.axvline(n, color=("#6b7074", "#819579", "#967C5C")[j], lw=1, ls="--", alpha=0.8)
    ax.set_yticks(range(len(models)), [LABELS[m] for m in models])
    ax.invert_yaxis()
    ax.set_xlabel("Account-days meeting both the return target and the range cap (%)")
    ax.grid(axis="x", alpha=0.16)
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(
        "October 2026  |  History alone and history plus frozen forecasts",
        loc="left",
        pad=36,
        fontweight="bold",
        fontsize=13,
    )
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", lw=0, color=color, label=label)
            for color, label in zip(colors, ["A · history", "B · history + forecast"], strict=True)
        ],
        loc="lower left",
        bbox_to_anchor=(0, 1),
        ncol=2,
        frameon=False,
        borderaxespad=0,
    )
    fig.text(
        0.02,
        0.058,
        "Large points show means across three runs. Small points show individual runs.",
        fontsize=9,
    )
    fig.text(
        0.02,
        0.012,
        "Dashed references: "
        + ",  ".join(f"{k} {v:.1f}%" for k, v in sorted(benchmarks, key=lambda x: x[1]))
        + ".",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.12, 1, 0.99))
    fig.savefig(HERE / "model_panel.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.4, 5.3))
    for j, m in enumerate(models):
        s = [float(r["confirmed_usd_per_1000_account_days"]) for r in seeds if r["model"] == m]
        c = contrasts[m]
        x = np.mean(s)
        y = float(c["delta_pp"])
        lo = float(c["lo_pp"])
        hi = float(c["hi_pp"])
        ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="o", capsize=4, color=colors[0], zorder=4)
        ax.annotate(
            str(j + 1),
            (x, y),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
        )
    ax.axhline(0, color="#6C7475", lw=1)
    ax.set_xscale("log")
    xmin, xmax = ax.get_xlim()
    ticks = [x for x in (0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1, 1.3, 2, 3, 5) if xmin <= x <= xmax]
    ax.set_xticks(ticks, [f"${v:.2f}" for v in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(alpha=0.18)
    ax.set_title(
        "Forecast benefit and confirmed manager cost", loc="left", fontweight="bold", pad=12
    )
    ax.set_ylabel("B minus A in joint hit rate (percentage points)")
    ax.set_xlabel("Confirmed provider cost per 1,000 account-days (USD, log scale)")
    fig.text(
        0.04,
        0.09,
        "   ".join(f"{j + 1}  {LABELS[m]}" for j, m in enumerate(models[:4])),
        fontsize=9,
    )
    fig.text(
        0.04,
        0.045,
        "   ".join(f"{j + 5}  {LABELS[m]}" for j, m in enumerate(models[4:])),
        fontsize=9,
    )
    fig.text(
        0.04,
        0.003,
        "Intervals resample the 22 paired market sessions; point labels identify the models.",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(HERE / "cost_and_benefit.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
