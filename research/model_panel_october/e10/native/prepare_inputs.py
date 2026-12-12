"""Freeze source-aligned November upstream signals and portfolio prices, without model calls."""

import csv
import hashlib
import json
import os
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ARCH = ROOT / "tmp/rosina-optimization"
MARKET = HERE / "market"
LOCAL = HERE / "local"
INPUTS = HERE / "inputs"
MONTH = "2026-11"
MODEL = "openai/gpt-5.6-luna"
CAP = 3.34
LEDGER = LOCAL / "meter.sqlite"
PIN = "68868a0162d1232eb308f88293703710d97059a7"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf8")


def base():
    import subprocess

    os.chdir(ARCH)
    sys.path.insert(0, str(ARCH / "scripts"))
    import run_october_original_research as ref

    ref.SNAP = LOCAL / "srcpin"
    conf = ref.materialize()
    subprocess.run(
        [
            "git",
            "-C",
            str(ROOT),
            "diff",
            "--exit-code",
            ref.COMMIT,
            PIN,
            "--",
            "src",
            "configs",
            "scripts/run_llm_portfolio_rebalance.py",
            "scripts/run_llm_portfolio_days.py",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    from financial_strategy.adaptive.config import load_adaptive_config

    cfg = load_adaptive_config(conf)
    assert cfg.agents.model == MODEL and all(
        cfg.agents.model_for(role) == MODEL for role in cfg.agents.roles
    )
    return cfg.model_copy(
        update={
            "data": cfg.data.model_copy(
                update={
                    "market_bars": MARKET / "daily_bars.parquet",
                    "corporate_actions": MARKET / "corporate_actions.jsonl",
                    "company_evidence": HERE / "sec/evidence.jsonl",
                    "macro_events": HERE / "macro/events.jsonl",
                    "macro_documents": HERE / "macro/documents",
                }
            )
        }
    )


def prepare():
    cfg = base()
    from financial_strategy.adaptive.data import compute_range_features
    from financial_strategy.adaptive.research_v2 import history_baselines
    from financial_strategy.data.calendar import TradingCalendar
    from financial_strategy.data.earnings import scale_for_earnings
    from financial_strategy.data.gateway import PointInTimeGateway
    from financial_strategy.data.providers import LocalMarketDataProvider, LocalUniverseProvider
    from financial_strategy.task.validator import validate_and_freeze_task
    from october_portfolio_study import month_sessions
    from prepare_october_research_inputs import BaselineEvidence, canonical, sorted_rank
    from run_llm_portfolio_rebalance import research_cutoff

    c = TradingCalendar()
    days = month_sessions(c, MONTH)
    assert len(days) == 20
    un = LocalUniverseProvider(cfg.data.universe, cfg.data.sector_exposures)
    universe = un.universe()
    sectors = un.sector_exposures()
    ev = BaselineEvidence(
        cfg.data.company_evidence,
        research_cutoff(c, days[0]) - timedelta(days=7),
        research_cutoff(c, days[-1]),
    )
    gate = PointInTimeGateway(
        LocalMarketDataProvider(cfg.data.market_bars, cfg.data.corporate_actions),
        ev,
        c,
        cfg.data.input_adjustment_policy,
    )
    independent = {
        (r["date"], r["symbol"]): r for r in pl.read_csv(HERE.parent / "forecasts.csv").to_dicts()
    }
    hist = []
    known = []
    meta = {}
    n = 0
    for d in days:
        cut = research_cutoff(c, d)
        task, exposure, _ = validate_and_freeze_task(
            cfg.model_copy(
                update={
                    "task": cfg.task.model_copy(
                        update={"decision_cutoff": cut, "target_session": d}
                    )
                }
            ),
            c,
            universe,
            sectors,
        )
        snap = gate.freeze_inputs(task, exposure)
        previous = c.previous_session(d)
        assert snap.bars["session"].max() == previous and snap.bars["available_at"].max() <= cut
        feat, dropped = compute_range_features(
            snap.bars,
            c.completed_sessions_before(cut, 21),
            symbol_sectors={s.symbol: s.sector for s in exposure},
        )
        assert len(feat) == 100 and not dropped
        h20 = history_baselines(feat, snap.bars, cfg.adaptive.baseline_method, cfg.ranking)
        b0, chg = scale_for_earnings(
            h20,
            snap.company_evidence,
            c.session_close(previous),
            cut,
            cfg.adaptive.earnings_multipliers,
            ev.filing,
        )
        flagged = {canonical(x["symbol"]) for x in chg}
        expected = {
            s for (ds, s), r in independent.items() if ds == d.isoformat() and r["accessionNumber"]
        }
        assert flagged == expected, (d, flagged ^ expected)
        n += len(chg)
        b0 = {canonical(k): v for k, v in b0.items()}
        ranks = sorted_rank(b0)
        for s, value in h20.items():
            r = independent[d.isoformat(), canonical(s)]
            assert np.isclose(value, r["H20"], atol=1e-12, rtol=1e-9), (d, s, value, r["H20"])
            factor = cfg.adaptive.earnings_multipliers.get(r["timing"], 1.0)
            assert np.isclose(b0[canonical(s)], r["H20"] * factor, atol=1e-12, rtol=1e-9)
        for s in sorted(b0, key=ranks.get):
            v = [d.isoformat(), s, b0[s], ranks[s]]
            hist.append(v)
            if not chg:
                known.append(v + [b0[s], ranks[s]])
        meta[d.isoformat()] = dict(
            cutoff=cut.isoformat(),
            last_market_session=previous.isoformat(),
            original_research_triggered=bool(chg),
            earnings_adjustments=chg,
            stocks=100,
        )
    assert (
        sum(bool(d["earnings_adjustments"]) for d in meta.values()) == 11
        and n == 28
        and len(known) == 900
    )
    INPUTS.mkdir(exist_ok=True, parents=True)
    cols = [
        "target_session",
        "symbol",
        "baseline_range",
        "baseline_rank",
        "predicted_range",
        "range_rank",
    ]
    for name, header, rows in (
        ("b0.csv", cols[:4], hist),
        ("known_original_forecasts.csv", cols, known),
    ):
        with (INPUTS / name).open("w", newline="", encoding="utf8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header)
            w.writerows(rows)
    src = ARCH / "research_runs"
    h = pl.read_parquet(src / "october_22/rosina_prices_retry.parquet").select(
        "session", "symbol", "high", "low", "close"
    )
    new = pl.read_parquet(src / "risk80/december/native_aligned_adjusted.parquet").select(h.columns)
    monthly = pl.concat(
        [h, new.filter((pl.col("session") > h["session"].max()) & (pl.col("session") <= days[-1]))]
    ).sort(["session", "symbol"])
    monthly.write_parquet(MARKET / "adjusted_portfolio.parquet", compression="zstd")
    assert monthly.filter(pl.col("session").is_in(days)).height == 20 * 101
    mfile = ROOT / "research/rosina_main_study/low_range/market.parquet"
    portfolio = (
        pl.read_parquet(mfile).filter(pl.col("session").is_in(days)).sort(["session", "symbol"])
    )
    np.testing.assert_allclose(
        monthly.filter(pl.col("session").is_in(days))["close"].to_numpy(),
        portfolio["close"].to_numpy(),
        rtol=0,
        atol=0,
    )
    freeze = dict(
        study_month=MONTH,
        reference_commit=PIN,
        model_id_in_branch=MODEL,
        model=MODEL,
        paid_calls=0,
        baseline_rows=len(hist),
        known_nonresearch_B_rows=len(known),
        archived_B_rows_imported=0,
        research_sessions=11,
        dates=meta,
        source_sha256={
            str(p.resolve().relative_to(ROOT).as_posix()): sha(p)
            for p in [
                cfg.data.company_evidence,
                cfg.data.market_bars,
                cfg.data.corporate_actions,
                cfg.data.universe,
                MARKET / "adjusted_portfolio.parquet",
                mfile,
            ]
        },
        result_sha256={f: sha(INPUTS / f) for f in ("b0.csv", "known_original_forecasts.csv")},
        design="20 sequential November sessions, 100 candidates and 50 profiles, native Luna B, free cash, OHLC4, zero fees, 120-day low-range pair, inclusive single USD 3.34 ledger, first 100-stock upstream date must verify before fan-out. No B0 imputation on trigger days.",
    )
    write(INPUTS / "manifest.json", freeze)
    print(
        "Native baseline and prior-only market verified on",
        len(hist),
        "stock-days;",
        n,
        "earnings; eligible for",
        freeze["research_sessions"],
        "upstream days; nine deterministic nontrigger B days.",
        flush=True,
    )


if __name__ == "__main__":
    prepare()
