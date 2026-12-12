"""Export compact frozen inputs from the archived Rosina reruns. No provider calls."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARCHIVE = ROOT / "tmp/rosina-optimization"


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main(archive):
    runs = archive / "research_runs"
    oct_path = runs / "october_22"
    market = archive / "data/2023-11-01_2026-10-30/market"
    hashes = {}

    def track(p):
        hashes[p.relative_to(archive).as_posix()] = digest(p)
        return p

    def read(p):
        return json.loads(track(p).read_text(encoding="utf-8"))

    def load_market(path):
        bars = pd.read_parquet(track(path))
        bars["session"] = bars["session"].astype(str)
        bars["symbol"] = bars["symbol"].str.replace(".", "-", regex=False)
        return bars.sort_values(["symbol", "session"])

    adjusted_path = oct_path / "rosina_prices_retry.parquet"
    adj = load_market(adjusted_path)
    adj["prev"] = adj.groupby("symbol").close.shift()
    adj["width"] = adj.high / adj.low - 1
    idx = adj[adj.symbol == "^GSPC"].set_index("session")
    raw = load_market(market / "daily_bars.parquet")
    raw["label"] = raw.high / raw.low - 1
    raw["fill_ratio"] = (raw.open + raw.high + raw.low + raw.close) / (4 * raw.close)
    market_days = adj.merge(
        raw[["session", "symbol", "fill_ratio", "label"]], validate="one_to_one"
    )
    market_days["fill_vs_prev"] = market_days.close * market_days.fill_ratio / market_days.prev
    market_days["close_vs_fill"] = 1 / market_days.fill_ratio
    provenance = {}
    panels = []
    for month in ("2026-08", "2026-09", "2026-10"):
        base = (
            oct_path if month.endswith("10") else runs / "risk80/net50/agentic_multimonth" / month
        )
        folder = base / "forecast_inputs"
        manifest = read(folder / "manifest.json")
        rerun = read(folder / "rebuilt_forecasts_manifest.json")
        fp = track(folder / "rebuilt_forecasts.csv")
        if digest(fp) != rerun["panel_sha256"] or rerun["missing_research_sessions"]:
            raise ValueError("Incomplete or changed forecast archive")
        records = pd.read_csv(fp).rename(
            columns={"target_session": "session", "baseline_range": "B0", "predicted_range": "B"}
        )
        records["H"] = records.B0.copy()
        records["earnings"] = False
        for day, info in manifest["dates"].items():
            if (
                info["last_market_session"] >= day
                or info["latest_eligible_bar_availability"] > info["cutoff"]
            ):
                raise ValueError(f"Future market input on {day}")
            for e in info["earnings_adjustments"]:
                mask = records.session.eq(day) & records.symbol.eq(e["symbol"])
                if (
                    e["accepted_at"] > info["cutoff"]
                    or mask.sum() != 1
                    or not np.isclose(records.loc[mask, "B0"].item(), e["baseline"], atol=1e-12)
                ):
                    raise ValueError(f"Inconsistent earnings signal on {day}/{e['symbol']}")
                records.loc[mask, "H"] = e["history_baseline"]
                records.loc[mask, "earnings"] = True
        joined = records.merge(
            market_days, on=["session", "symbol"], how="left", validate="one_to_one"
        )
        joined["index_range"] = joined.session.map(idx.width)
        joined["index_return"] = joined.session.map(idx.close / idx.prev - 1)
        fields = [
            "session",
            "symbol",
            "earnings",
            "H",
            "B0",
            "B",
            "label",
            "width",
            "fill_vs_prev",
            "close_vs_fill",
            "index_range",
            "index_return",
        ]
        if joined[fields].isna().any().any() or not joined.groupby("session").size().eq(100).all():
            raise ValueError("Missing frozen eligibility, signals, or execution prices")
        panels.append(joined[fields])
        provenance[month] = {
            "reference": rerun["reference_commit"],
            "research_days": rerun["research_days_imported"],
            "source_sessions": len(rerun["available_sessions"]),
            "degraded_sessions": rerun["systemically_degraded_sessions"],
            "universe_as_of": manifest["universe_as_of"],
        }

    panel = pd.concat(panels).sort_values(["session", "symbol"])
    rows = []
    refs = {}
    for arm in ("A", "B0", "B"):
        r = read(oct_path / (arm + "_free.json"))
        sig = r["october_signature"]
        if (
            sig["market_files"]["history"] != digest(adjusted_path)
            or sig["market_files"]["execution"] != digest(market / "daily_bars.parquet")
            or sig["fill_price"] != "ohlc4"
            or r["transaction_cost_rate"] != 0
        ):
            raise ValueError(f"Execution data or rules differ on arm {arm}")
        for day in r["strategy_account_days"]:
            rows.append(
                {
                    "arm": arm,
                    **{
                        k: day[k]
                        for k in (
                            "session",
                            "user",
                            "cash_weight",
                            "portfolio_range",
                            "volatility_hit",
                            "return_hit",
                            "both_hit",
                            "submission_fallback",
                        )
                    },
                    "stocks": json.dumps(
                        day["fill_stock_weights"], separators=(",", ":"), sort_keys=True
                    ),
                }
            )
        refs[arm] = (r["starting_baskets"], r["return_spreads"], r["volatility_spreads"])
    if refs["A"] != refs["B0"] or refs["B"] != refs["A"]:
        raise ValueError("Account profiles or initial holdings differ")
    symbols = sorted(panel.symbol.unique())
    basket_ids = {"2026-10": refs["A"][0][0]["symbols"]}
    for month in ("2026-08", "2026-09"):
        seed_run = read(
            runs / "risk80/net50/agentic_multimonth" / month / "rosina_native_exact.json"
        )
        if seed_run["october_signature"]["first_decision"] >= month + "-01":
            raise ValueError("Monthly seed basket was selected too late")
        basket_ids[month] = seed_run["starting_baskets"][0]["symbols"]
    baskets = {
        month: [symbols[int(s.removeprefix("company_")) - 1] for s in ids]
        for month, ids in basket_ids.items()
    }
    spec = {
        "starting_baskets": baskets,
        "return_spreads": refs["A"][1],
        "risk_spreads": refs["A"][2],
        "archive_sha256": hashes,
        "months": provenance,
    }
    paired = read(runs / "paired_cash_rebalance_live.json")
    spec["paired_manager_design"] = paired["design"]
    spec["paired_manager_visible_revisions"] = [
        {
            k: b[k]
            for k in (
                "session",
                "signal",
                "start",
                "observed_value_changes",
                "observed_rank_changes",
            )
        }
        for b in paired["batches"]
        if b["observed_value_changes"] or b["observed_rank_changes"]
    ]
    four_days = []
    for account in paired["accounts"]:
        if account["policy"] == "llm":
            four_days.append(
                {
                    **{
                        k: account[k]
                        for k in (
                            "session",
                            "user",
                            "signal",
                            "portfolio_range",
                            "range_gap",
                            "cash_weight",
                            "status",
                            "volatility_hit",
                        )
                    },
                    "stocks": json.dumps(
                        account["opening_weights"], separators=(",", ":"), sort_keys=True
                    ),
                }
            )
    for frame, name in (
        (panel, "stock_days"),
        (pd.DataFrame(rows), "october_orders"),
        (pd.DataFrame(four_days), "paired_manager_orders"),
    ):
        dest = HERE / (name + ".csv.gz")
        frame.to_csv(
            dest, index=False, compression={"method": "gzip", "mtime": 0}, lineterminator="\n"
        )
        spec[name + "_sha256"] = digest(dest)
    (HERE / "inputs.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    main(parser.parse_args().archive)
