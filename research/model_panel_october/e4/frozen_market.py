"""Replay the repository's fixed 20-feature scoring function on the portfolio universe."""

import json
import os
import sys
from datetime import UTC, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

os.environ.setdefault("POLARS_MAX_THREADS", "2")
import polars as pl
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
from financial_strategy.adaptive.data import compute_range_features  # noqa: E402
from financial_strategy.adaptive.research_v2 import history_baselines  # noqa: E402
from financial_strategy.config import RankingConfig  # noqa: E402

DATA = ROOT / "data/2023-11-01_2026-10-30"
ARCH = ROOT / "research/rosina_main_study"


def main():
    config = yaml.safe_load((ROOT / "configs/screening_research100_llm_live.yaml").read_bytes())
    ranking = RankingConfig.model_validate(config["ranking"])
    assert len(ranking.market_feature_weights) == 20
    sectors = {
        item["symbol"].replace(".", "-"): item["sector"]
        for item in json.loads((DATA / "universe/symbols.json").read_bytes())["securities"]
    }
    eligible = set(pl.read_parquet(ARCH / "low_range/market.parquet")["symbol"]) - {"^GSPC"}
    bars = (
        pl.read_parquet(DATA / "market/daily_bars.parquet")
        .with_columns(pl.col("symbol").str.replace_all(r"\.", "-"))
        .filter(pl.col("symbol").is_in(eligible))
        .sort(["session", "symbol"])
    )
    calendar = bars["session"].unique().sort().to_list()
    validation = json.loads((DATA / "splits.json").read_bytes())["validation_sessions"]
    event_dates = pl.read_parquet(ARCH / "funnel/all_visible_earnings.parquet")["date"]
    live_dates = pl.read_parquet(ARCH / "funnel/revised_panel.parquet")["date"]
    targets = set(validation) | set(event_dates) | set(live_dates)
    rows = []
    for i, day in enumerate(calendar):
        if str(day) not in targets or i < 61:
            continue
        sessions = calendar[i - 61 : i]
        cutoff = datetime.combine(day, time(9), ZoneInfo("America/New_York")).astimezone(UTC)
        prior = bars.filter(
            pl.col("session").is_between(sessions[0], sessions[-1]),
            pl.col("available_at") <= cutoff,
        )
        features, _ = compute_range_features(prior, sessions, 21, sectors)
        pred = history_baselines(features, prior, "market_score", ranking)
        rows.extend((day, symbol, value) for symbol, value in pred.items())
    out = pl.DataFrame(rows, schema=["session", "symbol", "market20"], orient="row")
    assert out.select(pl.struct("session", "symbol").is_duplicated().any()).item() is False
    out.write_parquet(HERE / "frozen_market.parquet")
    print(out.height, "stock-days,", out["session"].n_unique(), "dates")


if __name__ == "__main__":
    main()
