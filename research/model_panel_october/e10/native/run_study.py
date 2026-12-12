"""Run the registered one-backbone November comparison from local, verified inputs."""

import argparse
import csv
import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
import time
from contextlib import contextmanager
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from unittest.mock import patch

from prepare_inputs import (
    ARCH,
    CAP,
    HERE,
    INPUTS,
    LEDGER,
    LOCAL,
    MARKET,
    MODEL,
    ROOT,
    base,
    sha,
    write,
)


def metadata():
    return json.loads((INPUTS / "manifest.json").read_bytes())


def balance():
    if not LEDGER.is_file():
        return 0.0
    with sqlite3.connect(LEDGER.resolve().as_uri() + "?mode=ro", uri=True, timeout=30) as db:
        return (
            db.execute(
                "SELECT IFNULL(SUM(COALESCE(charged_nanos,reserved_nanos)),0) FROM attempts"
            ).fetchone()[0]
            / 1e9
        )


def preflight():
    cfg = base()
    import research_native_revision as native
    from datetime import datetime

    meta = metadata()
    dates = {
        d: len(v["earnings_adjustments"])
        for d, v in meta["dates"].items()
        if v["original_research_triggered"]
    }
    assert len(dates) == 11 and sum(dates.values()) == 28
    for p, digest in meta["source_sha256"].items():
        assert sha(ROOT / p) == digest, (p, digest)
    macro_file = HERE / "macro/events.jsonl"
    macro_audit = json.loads((HERE / "macro/audit.json").read_bytes())
    assert sha(macro_file) == macro_audit["events_sha256"] and set(macro_audit["added_daily"]) == {
        "dgs2",
        "dgs10",
        "vixcls",
    }
    daily_counts = {}
    for day in dates:
        cutoff = datetime.fromisoformat(meta["dates"][day]["cutoff"])
        provider = native.windowed_provider(cutoff, 7, sec_company_releases=True)(
            cfg.data.company_evidence, macro_file
        )
        company = provider.company_evidence()
        macro = provider.macro_evidence()
        assert all(r.available_at <= cutoff for r in company + macro)
        latest = {
            t: max(x.available_at for x in macro if x.event_type == t)
            for t in ("dgs2", "dgs10", "vixcls")
        }
        assert all(x.year == 2026 and x.month == 11 for x in latest.values()), (day, latest)
        daily_counts[day] = dict(
            company=len(company), macro=len(macro), latest_daily_availability=latest
        )
    spec = dict(
        frozen_trigger_dates=dates,
        smoke_day=min(dates),
        hard_cap_usd=CAP,
        model=MODEL,
        route="OpenAI only through OpenRouter with no provider fallback",
        replicate_id=cfg.adaptive.replicate_id,
        seed=329,
        native_research="Eleven full 100-name research runs. Nine nontrigger days retain their native unchanged baseline. Each complete research date must have only confirmed official-route receipts and a unique assignment for every stock.",
        portfolio="November 20 sequential sessions, 50 profiles, B only with unbounded cash inside the native other position limits, OHLC4 and zero fees. Pair against 120 prior sessions' two lowest average ranges. Single shared physical-request ledger including unknowns.",
        input_sha256=sha(INPUTS / "manifest.json"),
        macro_sha256=sha(macro_file),
        transport_sha256=sha(HERE.parent.parent / "e7/runner.py"),
        raw_rule=dict(
            daily_records="observation close, credible public availability and request cutoff must all be ordered"
        ),
        window_counts=daily_counts,
    )
    dest = HERE / "design.json"
    data = json.loads(json.dumps(spec, default=str))
    if dest.is_file():
        assert json.loads(dest.read_bytes()) == data
    write(dest, spec)
    print(
        "Preflight passed",
        len(dates),
        "100-name earnings sessions. Opening UTC",
        meta["dates"][min(dates)]["cutoff"],
        flush=True,
    )


def design():
    spec = json.loads((HERE / "design.json").read_bytes())
    assert (
        sha(INPUTS / "manifest.json") == spec["input_sha256"]
        and sha(HERE / "macro/events.jsonl") == spec["macro_sha256"]
        and spec["hard_cap_usd"] == CAP
    )
    return spec


@contextmanager
def exclusive_date(day):
    """Serialize work on a single date across processes, releasing the lock on exit."""
    folder = LOCAL / "day_locks"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / (day + ".lock")).open("a+b") as lock:
        if os.name != "nt":
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
            return

        import msvcrt

        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        while True:
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except PermissionError:
                time.sleep(5)
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def upstream(day):
    spec = design()
    assert day in spec["frozen_trigger_dates"]
    completed = LOCAL / "audits" / (day + ".json")
    if completed.is_file():
        audit = json.loads(completed.read_bytes())
        assert audit["clean"] and not audit["provider_errors"] and not audit["blocked"]
        assert sha(LOCAL / "native" / day / "manifest.json") == audit["native_manifest_sha256"]
        return
    template = HERE.parent.parent / "e7/runner.py"
    assert sha(template) == spec["transport_sha256"]
    pkg = importlib.util.spec_from_file_location("prior_native_transport", template)
    audit = importlib.util.module_from_spec(pkg)
    pkg.loader.exec_module(audit)
    cfg = base()
    import research_native_revision as native

    assert native.MODEL == MODEL and tuple(native.MODEL_RATES[MODEL]) == (0.20, 1.20, 0.25)
    assert (
        cfg.adaptive.prices[MODEL].input_per_million == 0.20
        and cfg.adaptive.prices[MODEL].output_per_million == 1.2
    )

    def setup():
        return native, cfg, HERE / "macro/events.jsonl", None

    # Re-use E7's validated official-route and reversible short-quote-ID transport.
    # All pins, paths, rates, task calendar and DB are November's own.
    audit.HERE = HERE
    audit.ROOT = ROOT
    audit.LOCAL = LOCAL
    audit.LEDGER = LEDGER
    audit.MODEL = audit.REFERENCE = MODEL
    audit.RATES = native.MODEL_RATES[MODEL]
    audit.CAP = CAP
    audit.DAY_CAP = 0.45
    audit.setup = setup
    from trace_wire import capture

    with capture(native, "research", day):
        audit.run(day)


def launch_one(day, trace_dir=None):
    log_dir = trace_dir or LOCAL
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / (day + ".log")).open("ab") as out:
        return subprocess.run(
            [
                sys.executable,
                "-B",
                "-X",
                "utf8",
                str(HERE / "run_study.py"),
                "day",
                "--day",
                day,
                "--live",
            ],
            stdout=out,
            stderr=subprocess.STDOUT,
        ).returncode


def remainder():
    spec = design()
    smoke = spec["smoke_day"]
    assert json.loads((LOCAL / "audits" / (smoke + ".json")).read_bytes())["clean"]
    dates = [
        d for d in spec["frozen_trigger_dates"] if not (LOCAL / "audits" / (d + ".json")).exists()
    ]
    outstanding = {}
    stop = False
    with ThreadPoolExecutor(max_workers=3) as ex:
        while dates or outstanding:
            while dates and not stop and len(outstanding) < 3 and CAP - balance() > 0.78:
                d = dates.pop(0)
                outstanding[ex.submit(launch_one, d)] = d
            if not outstanding:
                break
            done, _ = wait(outstanding, return_when=FIRST_COMPLETED)
            for future in done:
                day = outstanding.pop(future)
                code = future.result()
                stop = stop or bool(code)
                print("Research", day, "exit", code, "commitment USD", balance(), flush=True)
    if dates or stop:
        raise RuntimeError(f"Research not complete. Unstarted dates: {dates}")


def final_wave():
    spec = design()
    smoke = json.loads((LOCAL / "audits" / (spec["smoke_day"] + ".json")).read_bytes())
    assert smoke["clean"] and not smoke["blocked"]
    dates = sorted(spec["frozen_trigger_dates"])[-3:]
    assert dates == ["2026-11-20", "2026-11-24", "2026-11-25"]
    if CAP - balance() < 0.78 + len(dates) * 0.45:
        raise RuntimeError("Insufficient headroom for this extra concurrent wave")
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {d: pool.submit(launch_one, d, LOCAL / "tail") for d in dates}
        failures = [d for d, job in jobs.items() if job.result()]
        if failures:
            raise RuntimeError(f"See original receipts for failed dates {failures}")


def publish():
    spec = design()
    rows = []
    days = metadata()["dates"]
    with (INPUTS / "known_original_forecasts.csv").open() as source:
        rows.extend(csv.DictReader(source))
    baseline = {
        (r["target_session"], r["symbol"]): r for r in csv.DictReader((INPUTS / "b0.csv").open())
    }
    audits = {}
    for day in spec["frozen_trigger_dates"]:
        folder = LOCAL / "native" / day
        receipt_file = LOCAL / "audits" / (day + ".json")
        if not receipt_file.is_file():
            continue
        receipt = json.loads(receipt_file.read_bytes())
        assert receipt["clean"] and not receipt["blocked"] and not receipt["provider_errors"]
        assert sha(folder / "manifest.json") == receipt["native_manifest_sha256"]
        predictions = json.loads((folder / "range_predictions.json").read_bytes())
        assert len(predictions) == len({r["symbol"] for r in predictions}) == 100
        assert predictions == sorted(
            predictions, key=lambda r: (-r["predicted_range"], r["symbol"])
        )
        native_top = json.loads((folder / "watchlist.json").read_bytes())
        assert native_top == [dict(rank=i, **r) for i, r in enumerate(predictions[:10], 1)]
        for rank, r in enumerate(predictions, 1):
            s = r["symbol"].replace(".", "-")
            b = baseline[day, s]
            assert abs(float(b["baseline_range"]) - r["baseline_range"]) < 1e-12
            rows.append({**b, "predicted_range": r["predicted_range"], "range_rank": rank})
        audits[day] = {
            "changed": sum(r["baseline_range"] != r["predicted_range"] for r in predictions),
            "manifest_sha256": receipt["native_manifest_sha256"],
            "paid_requests": receipt["paid_attempts"],
        }
    published = sorted({r["target_session"] for r in rows})
    prefix = []
    for d in days:
        if d not in published:
            break
        prefix.append(d)
    selected = sorted(rows, key=lambda r: (r["target_session"], int(r["range_rank"])))
    publ = INPUTS / "research.csv"
    with publ.open("w", newline="", encoding="utf8") as out:
        w = csv.DictWriter(out, fieldnames=list(selected[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(selected)
    write(
        INPUTS / "research_manifest.json",
        dict(
            verified_native=audits,
            expected=11,
            known_nontrigger=9,
            prefix=prefix,
            signal_sha256=sha(publ),
        ),
    )
    return prefix


def make_client():
    import httpx
    from openai import OpenAI
    from paired_portfolio_client import PortfolioTransport, ENDPOINT
    from research_openrouter import OpenRouterResearch

    activated=HERE/"history/activation.json"
    ceiling=json.loads(activated.read_bytes())["activated_combined_cap_usd"] if activated.exists() else CAP
    shared = OpenRouterResearch(ROOT / ".env", LEDGER, ceiling)

    class Verified(PortfolioTransport):
        def request(self, request):
            r = super().request(request)
            body = r.json()
            if not (
                body.get("provider") == "OpenAI"
                and str(body.get("model", "")).startswith(MODEL)
                and body.get("id")
                and (body.get("usage") or {}).get("cost") is not None
            ):
                raise RuntimeError("Unconfirmed official Luna portfolio receipt")
            return r

    transport = Verified(shared, seed=329)
    return OpenAI(
        api_key="metered-locally",
        base_url=ENDPOINT.removesuffix("/chat/completions"),
        http_client=httpx.Client(transport=httpx.MockTransport(transport.request)),
        max_retries=0,
    )


def manager(through=None, arm="B"):
    import numpy as np
    import polars as pl

    base()
    import october_portfolio_study as october
    import paired_portfolio_client as providers
    import run_llm_portfolio_rebalance as native
    from trace_wire import capture

    prefix = publish()
    if through is None:
        assert len(prefix) == 20
    elif through not in prefix:
        raise ValueError(
            "All research panels from the month start through the requested date must be verified"
        )
    assert arm in ("A", "B")
    if arm == "A":
        from history_arm import verify_registration, ACTIVATED_CAP

        verify_registration()
        assert json.loads((HERE/"history/activation.json").read_bytes())["activated_combined_cap_usd"] == ACTIVATED_CAP
    folder = LOCAL / ("manager" if arm == "B" else "history_manager")
    folder.mkdir(parents=True, exist_ok=True)
    market = MARKET / "adjusted_portfolio.parquet"
    # The original fill function reads one hard-coded raw-bar path. Supply the
    # frozen extension at that layout and leave its actual calculation intact.
    fixture = LOCAL / "execution_input"
    path = fixture / "data/2023-11-01_2026-10-30/market/daily_bars.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        os.link(MARKET / "daily_bars.parquet", path)
    assert sha(path) == sha(MARKET / "daily_bars.parquet")
    original = native._fill_prices
    portable = pl.read_parquet(ROOT / "research/rosina_main_study/low_range/market.parquet")

    def fills(symbols, sessions, closes, method="ohlc4"):
        with patch.object(native, "ROOT", fixture):
            values = original(symbols, sessions, closes, method)
        # Native requests also include earlier rows; only November is used for
        # executions and every used fill must match the standalone 120d study.
        dates = [i for i, d in enumerate(sessions) if str(d).startswith("2026-11")]
        comparison = (
            portable.filter(pl.col("session").is_in([sessions[i] for i in dates]))
            .pivot(on="symbol", index="session", values="ohlc4")
            .sort("session")
            .select(symbols)
            .to_numpy()
        )
        np.testing.assert_allclose(values[dates], comparison, rtol=1e-8, atol=1e-12)
        return values

    native._fill_prices = fills
    october.market_fingerprints = lambda _: {"history": sha(market), "execution": sha(path)}
    sys.path.insert(0, str(HERE))
    sys.argv = [
        __file__,
        "--study-month",
        "2026-11",
        "--october-arm",
        arm,
        "--october-cash",
        "free",
        *(["--signal-panel", str(INPUTS / "research.csv")] if arm == "B" else []),
        "--portfolio-bars",
        str(market),
        "--portfolio-client",
        "run_study:make_client",
        "--workers",
        "5",
        "--output",
        str(folder / (f"{arm}.json" if through is None else f"{arm}-through-{through}.json")),
        "--batch-dir",
        str(folder / "batches"),
    ]
    if through is not None:
        sys.argv.extend(["--october-through", through])
    with capture(providers, "manager", "2026-11" if arm == "B" else "2026-11-A"):
        native.main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=["preflight", "day", "remaining", "tail", "publish", "manager", "history"]
    )
    parser.add_argument("--day")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if args.stage in ("day", "remaining", "tail", "manager", "history") and not args.live:
        parser.error("Use --live for registered paid stages.")
    if args.stage == "preflight":
        preflight()
    elif args.stage == "day":
        with exclusive_date(args.day):
            upstream(args.day)
    elif args.stage == "remaining":
        remainder()
    elif args.stage == "tail":
        final_wave()
    elif args.stage == "publish":
        publish()
    elif args.stage == "history":
        manager(args.day, "A")
    else:
        manager(args.day)
