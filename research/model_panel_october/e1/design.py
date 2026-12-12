"""Verify the source and provider registry and register the experiment before paid calls."""

import csv
import datetime as dt
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SNAP = ROOT / "tmp/rosina-optimization/research_runs/october_22/forecast_inputs"
COMMIT = "68868a0162d1232eb308f88293703710d97059a7"
HASH = "5dbe40c74801e6eb1275a602c08de5a4fba7967fb61bd401b33e4872af7799bd"
SLOTS = {
    "luna": ("openai/gpt-5.6-luna", "openai"),
    "4o-mini": ("openai/gpt-4o-mini", "openai"),
    "4.1-mini": ("openai/gpt-4.1-mini", "openai"),
    "5-mini": ("openai/gpt-5-mini", "openai"),
    "qwen32": ("qwen/qwen3-32b", "deepinfra/fp8"),
    "gemini-lite": ("google/gemini-2.5-flash-lite", "google-ai-studio"),
    "qwen235": ("qwen/qwen3-235b-a22b-2507", "deepinfra/fp8"),
    "oss20": ("openai/gpt-oss-20b", "deepinfra/bf16"),
}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    catalog = json.loads((HERE / "catalog.json").read_bytes())
    prices = {}
    for key, (slug, tag) in SLOTS.items():
        row = catalog["candidates"][slug]
        e = next(e for e in row["endpoints"] if e["tag"] == tag)
        created = dt.datetime.fromtimestamp(row["catalog"]["created"], dt.UTC).date()
        assert created < dt.date(2026, 10, 1)
        assert {"tools", "seed", "structured_outputs", "tool_choice"} <= set(
            e["supported_parameters"]
        )
        p = e["pricing"]
        assert not any(float(p.get(k, 0)) for k in ("request", "input_file", "file"))
        prices[key] = dict(
            slug=slug,
            provider_tag=tag,
            provider_name=e["provider_name"],
            catalog_date=created.isoformat(),
            canonical_slug=row["catalog"]["canonical_slug"],
            rates_usd_per_million=[float(p[k]) * 1e6 for k in ("prompt", "completion")]
            + [float(p.get("input_cache_write", p["prompt"])) * 1e6],
            metadata_url=f"https://openrouter.ai/api/v1/models/{slug}/endpoints",
        )
    assert sha(SNAP / "rebuilt_forecasts.csv") == HASH
    dates = json.loads((SNAP / "manifest.json").read_bytes())["dates"]
    rows = list(csv.DictReader((SNAP / "rebuilt_forecasts.csv").open(encoding="utf-8-sig")))
    assert len(dates) == 22 and len(rows) == 2200
    assert all(len({r["symbol"] for r in rows if r["target_session"] == d}) == 100 for d in dates)
    out = HERE / "watchlist.csv"
    with out.open("w", newline="", encoding="utf8") as h:
        w = csv.writer(h)
        w.writerow(["policy", "session", "rank", "symbol", "run_id", "predicted_range"])
        for r in rows:
            d = r["target_session"]
            w.writerow(
                [
                    "scenario",
                    dates[d]["last_market_session"],
                    r["range_rank"],
                    r["symbol"],
                    "frozen-" + d,
                    r["predicted_range"],
                ]
            )
    output = dict(
        baseline_commit=COMMIT,
        source_sha256=HASH,
        catalog_sha256=sha(HERE / "catalog.json"),
        watchlist_sha256=sha(out),
        dates=sorted(dates),
        models=prices,
        core=["luna", "4o-mini", "4.1-mini", "5-mini", "qwen32", "gemini-lite"],
        reserve=["qwen235", "oss20"],
        reserve_rule=(
            "Replace an unavailable open-weight endpoint with qwen235 then oss20. "
            "Add only if all admitted core fits with 20% forecast slack, "
            "before evaluating hit rates."
        ),
        admission=(
            "2-date, 10-profile, A+B real smoke per model. Choose complete triples by cost and "
            "route operation without consulting hits. If expensive prefer complete low-cost "
            "family coverage; log exclusions."
        ),
        arms=["A", "B"],
        replicate_ids=[329, 330, 331],
        smoke_users=[1, 6, 11, 16, 21, 26, 31, 36, 41, 46],
        initial_basket_seed=329,
        capital_usd=100000,
        profiles=50,
        manager_seed="best effort, separate wire cache per model/replicate/arm/phase",
        fee_bp=0,
        fill="ohlc4",
        cash="free",
        position_cap=0.4,
        max_tokens=8000,
        tool_choice="auto",
        reasoning="provider default for every arm and replicate; collect reported reasoning tokens",
        hard_budget_including_pending_usd=31,
        prior_reference=(
            "Published and archived unseeded runs reported separately, "
            "excluded from replicated panel"
        ),
        inference=(
            "Average over users and three replicates within date; B-A; whole-day pairs, 10000 "
            "iid resamples seed 329; centered bootstrap two-sided p and Holm across complete "
            "models. Association uses Spearman with A-joint and receipt cost. "
            "No causal capability inference."
        ),
        common_equity=(
            "Within model/seed/date/account scale A and B positions to the smaller invested "
            "fraction; compare realized weighted range to cap, without changing the stock mix."
        ),
        forecast_over_cap=(
            "Accepted B submissions whose forecast-weighted executed stock range exceeds "
            "max(0,trailing 20-day index range+user allowance). Exclude fallback holds "
            "and show denominator."
        ),
    )
    text = json.dumps(output, indent=2)
    path = HERE / "design.json"
    if path.exists() and path.read_text(encoding="utf8") != text:
        raise ValueError("Registered design changed")
    path.write_text(text, encoding="utf8")


if __name__ == "__main__":
    main()
