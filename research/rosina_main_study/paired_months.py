"""Combine matched 80/20 portfolio-manager months and certify low120 against archived controls."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_llm_portfolio_days import user_grid  # noqa: E402

OUT = HERE / "paired_months"
ARCH = ROOT / "tmp/rosina-optimization/research_runs/risk80/net50"
KEYS = ["date", "user"]
METRICS = ["risk", "hit5", "joint5", "ret5"]
PERIODS = ("2025-06", "2025-10", "2025-12", "2026-08", "2026-09", "2026-10")


def load_rows(path):
    f = (
        pl.read_parquet(path)
        .select(*KEYS, *METRICS)
        .with_columns(
            pl.col("date").cast(pl.String),
            pl.col("user").cast(pl.Int64),
            pl.col("risk", "hit5", "joint5").cast(pl.Boolean),
            pl.col("ret5").cast(pl.Float64),
        )
    )
    if f.select(pl.struct(KEYS).is_duplicated().any()).item() or any(f.null_count().row(0)):
        raise ValueError(f"Duplicate or missing values in {path}")
    if not f.select((pl.col("joint5") == (pl.col("risk") & pl.col("hit5"))).all()).item():
        raise ValueError(f"Inconsistent joint outcome in {path}")
    return f.sort(KEYS)


def freeze_archives():
    OUT.mkdir(exist_ok=True)
    rows = []
    manifest = {}
    for m in PERIODS[-3:]:
        for name in ("rosina_live_exact", "mean120"):
            source = (
                ARCH / "agentic_vs_rosina" / (name + "_ohlc4.parquet")
                if m == "2026-10"
                else ARCH / "agentic_multimonth/scores" / m / name / "ohlc4.parquet"
            )
            rows.append(
                load_rows(source).with_columns(pl.lit(m).alias("month"), pl.lit(name).alias("arm"))
            )
            manifest[source.relative_to(ROOT).as_posix()] = hashlib.sha256(
                source.read_bytes()
            ).hexdigest()
    pl.concat(rows).write_parquet(OUT / "frozen_2026.parquet", compression="zstd")
    manifest["portable_bundle_sha256"] = hashlib.sha256(
        (OUT / "frozen_2026.parquet").read_bytes()
    ).hexdigest()
    (OUT / "sources.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def rule_panel():
    daily = (
        pl.read_parquet(HERE / "low_range/daily.parquet")
        .filter(
            (pl.col("arm") == "range120_k2")
            & (pl.col("fill") == "ohlc4")
            & (pl.col("bp") == 5)
            & pl.col("month").is_in(PERIODS)
        )
        .with_columns(pl.col("date").cast(pl.String))
    )
    idx = (
        pl.read_parquet(HERE / "low_range/market.parquet")
        .filter(pl.col("symbol") == "^GSPC")
        .select(pl.col("session").cast(pl.String).alias("date"), pl.col("width").alias("idx_width"))
    )
    users = pl.DataFrame(user_grid())
    f = (
        daily.join(idx, on="date", validate="1:1")
        .join(users, how="cross")
        .with_columns(
            (pl.col("net_return") - pl.col("index_return") >= pl.col("excess_return")).alias(
                "hit5"
            ),
            (
                pl.col("width")
                <= (pl.col("idx_width") + pl.col("extra_volatility")).clip(lower_bound=0) + 1e-12
            ).alias("risk"),
            pl.col("net_return").alias("ret5"),
        )
        .with_columns((pl.col("risk") & pl.col("hit5")).alias("joint5"))
    )
    for name, count in [("joint5", "joint_hits"), ("hit5", "return_hits"), ("risk", "risk_hits")]:
        check = f.group_by("date").agg(
            pl.col(name).sum().alias("hits"), pl.col(count).first().alias("reported")
        )
        assert check.select((pl.col("hits") == pl.col("reported")).all()).item()
    return f.select(*KEYS, "month", "group", *METRICS).sort(KEYS)


def rows_for_month(m, frozen, rule):
    benchmark = rule.filter(pl.col("month") == m)
    if m in PERIODS[-3:]:
        source = frozen.filter(pl.col("month") == m)
        model = source.filter(pl.col("arm") == "rosina_live_exact").select(*KEYS, *METRICS)
        original = source.filter(pl.col("arm") == "mean120").select(*KEYS, *METRICS)
        parity = benchmark.join(original, on=KEYS, validate="1:1", suffix="_ref")
        assert parity.height == original.height == benchmark.height
        for k in METRICS:
            np.testing.assert_allclose(parity[k], parity[k + "_ref"], rtol=0, atol=1e-12)
    else:
        folder = {"2025-06": "june_2025", "2025-10": "october_2025", "2025-12": "december_2025"}[m]
        model = load_rows(HERE / folder / "rosina_B.parquet")
    pairs = benchmark.join(model, on=KEYS, suffix="_model", validate="1:1")
    if (
        pairs.height != model.height
        or pairs.height != benchmark.height
        or pairs.height != 50 * pairs["date"].n_unique()
    ):
        raise ValueError(f"Date/profile mismatch in {m}")
    return pairs.sort(KEYS)


def summarize(f, tag):
    # All 50 profiles form one date cluster. Resample trading dates within
    # month, preserving the observed month weights and cross-strategy pairing.
    days = (
        f.group_by("month", "date")
        .agg(
            [
                (pl.col(k + "_model").cast(pl.Float64) - pl.col(k).cast(pl.Float64)).mean().alias(k)
                for k in METRICS[:3]
            ]
        )
        .sort("month", "date")
    )
    rng = np.random.default_rng(329)
    block_rng = np.random.default_rng(329)
    boot = np.zeros((10000, 3))
    block_boot = np.zeros_like(boot)
    for group in days.partition_by("month"):
        v = group.select(METRICS[:3]).to_numpy()
        draws = rng.integers(len(v), size=(len(boot), len(v)))
        boot += v[draws].sum(axis=1)
        starts = block_rng.integers(len(v), size=(len(boot), (len(v) + 4) // 5))
        indices = (starts[:, :, None] + np.arange(5)) % len(v)
        draws5 = indices.reshape(len(boot), -1)[:, : len(v)]
        block_boot += v[draws5].sum(axis=1)
    boot *= 100 / days.height
    block_boot *= 100 / days.height
    stats = []
    for j, k in enumerate(METRICS[:3]):
        a, b = f[k].to_numpy(), f[k + "_model"].to_numpy()
        stats.append(
            dict(
                period=tag,
                dates=days.height,
                profiles=f["user"].n_unique(),
                pairs=f.height,
                metric=k,
                model_hits=int(b.sum()),
                rule_hits=int(a.sum()),
                model_pct=100 * b.mean(),
                rule_pct=100 * a.mean(),
                delta_pp=100 * (b.mean() - a.mean()),
                gains=int((b & ~a).sum()),
                losses=int((a & ~b).sum()),
                lo_pp=np.quantile(boot[:, j], 0.025),
                hi_pp=np.quantile(boot[:, j], 0.975),
                block5_lo_pp=np.quantile(block_boot[:, j], 0.025),
                block5_hi_pp=np.quantile(block_boot[:, j], 0.975),
            )
        )
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze-2026", action="store_true")
    p.add_argument("--months", nargs="+", choices=PERIODS, default=list(PERIODS))
    a = p.parse_args()
    if a.freeze_2026:
        freeze_archives()
    src = OUT / "frozen_2026.parquet"
    assert (
        hashlib.sha256(src.read_bytes()).hexdigest()
        == json.loads((OUT / "sources.json").read_bytes())["portable_bundle_sha256"]
    )
    frozen = pl.read_parquet(src)
    rule = rule_panel()
    combined = pl.concat([rows_for_month(m, frozen, rule) for m in a.months])
    rows = []
    for group in combined.partition_by("month"):
        rows.extend(summarize(group, group["month"][0]))
    rows.extend(summarize(combined, "all"))
    for g in ("cautious", "aggressive"):
        rows.extend(summarize(combined.filter(pl.col("group") == g), "all_" + g))
    pl.DataFrame(rows).write_csv(OUT / "summary.csv")
    robustness = []
    for month in a.months:
        remainder = combined.filter(pl.col("month") != month)
        if remainder.is_empty():
            continue
        for field in METRICS[:3]:
            delta = remainder.select(
                (pl.col(field + "_model").mean() - pl.col(field).mean()) * 100
            ).item()
            robustness.append(
                dict(omitted=month, remaining_pairs=remainder.height, metric=field, delta_pp=delta)
            )
    if robustness:
        pl.DataFrame(robustness).write_csv(OUT / "leave_one_month_out.csv")
    wealth = combined.group_by("month", "group", "user").agg(
        ((1 + pl.col("ret5_model")).product() - 1).alias("rosina"),
        ((1 + pl.col("ret5")).product() - 1).alias("two_stock"),
    )
    pl.concat(
        [
            wealth.group_by("month")
            .agg(pl.mean("rosina", "two_stock"))
            .with_columns(pl.lit("all").alias("group")),
            wealth.group_by("month", "group")
            .agg(pl.mean("rosina", "two_stock"))
            .select("month", "rosina", "two_stock", "group"),
        ]
    ).with_columns(((pl.col("rosina") - pl.col("two_stock")) * 100).alias("delta_pp")).sort(
        "month", "group"
    ).write_csv(OUT / "monthly_returns.csv")
    combined.write_parquet(OUT / "paired_accounts.parquet", compression="zstd")
    print(
        pl.DataFrame(rows)
        .filter(pl.col("metric") == "joint5")
        .select("period", "pairs", "model_pct", "rule_pct", "delta_pp")
    )


if __name__ == "__main__":
    main()
