"""Run the earliest eligible sparse 2025 month in the exact-cash comparison."""

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARCH = ROOT / "tmp/rosina-optimization"
LOCAL = HERE / "local"
LEDGER = LOCAL / "study.sqlite3"
PIN = "68868a0162d1232eb308f88293703710d97059a7"
OLD = "1efcd2f8ae29db8de0c0e341736fd3be6b3dff8d"
CAP = 6.0


def configure():
    os.chdir(ARCH)
    sys.path[:0] = [str(ARCH / "scripts"), str(ARCH / "src"), str(HERE)]
    LOCAL.mkdir(exist_ok=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(ROOT),
            "diff",
            "--exit-code",
            OLD,
            PIN,
            "--",
            "src",
            "configs",
            "scripts/run_llm_portfolio_days.py",
            "scripts/run_llm_portfolio_rebalance.py",
        ],
        stdout=subprocess.DEVNULL,
        check=True,
    )


def prepare():
    from october_portfolio_study import month_sessions
    from prepare_october_research_inputs import prepare as freeze
    from run_llm_portfolio_rebalance import earnings_sessions

    from financial_strategy.data.calendar import TradingCalendar

    cal = TradingCalendar()
    reasons = {}
    import polars as pl

    market = pl.read_parquet(HERE.parent / "low_range/market.parquet").filter(
        pl.col("symbol") != "^GSPC"
    )
    for month in ["2024-03", "2025-03", *(f"2025-{m:02d}" for m in range(4, 12))]:
        days = month_sessions(cal, month)
        registered = sorted(str(d) for d in earnings_sessions(cal, days))
        if len(registered) > 8:
            reasons[month] = (
                f"{len(registered)} earnings-trigger days exceed the registered limit of 8"
            )
            continue
        prev = [d for d in sorted(market["session"].unique()) if d < days[0]][-61:]
        counts = (
            market.filter(pl.col("session").is_in(prev), pl.col("close") > 0)
            .group_by("symbol")
            .len()
        )
        if counts.height != 100 or counts["len"].min() < 61:
            covered = set(counts.filter(pl.col("len") == 61)["symbol"])
            missing = sorted(set(market["symbol"]) - covered)
            reasons[month] = f"Missing 61 completed seed-basket close prices for {missing}"
            continue
        try:
            freeze(HERE / "inputs", month=month)
        except ValueError as ex:
            if "Incomplete eligible stock universe" not in str(ex):
                raise
            reasons[month] = str(ex)
            print(reasons[month], flush=True)
            continue
        manifest = json.loads((HERE / "inputs/manifest.json").read_bytes())
        assert sorted(manifest["dates"]) == list(map(str, days))
        assert registered == sorted(
            d for d, v in manifest["dates"].items() if v["original_research_triggered"]
        )
        plan = {
            "month": month,
            "sessions": list(map(str, days)),
            "trigger_dates": registered,
            "selection": (
                "March 2024 then March 2025 were ineligible for full-pool native research. "
                "Prespecified fallback: first subsequent untested full month with at most eight "
                "earnings triggers, full native input coverage, and 61 starting closes for each "
                "stock. No strategy outcome was used for the fallback choice."
            ),
            "ineligible_months": reasons,
            "model_source": PIN,
            "verified_reference_source": OLD,
            "absolute_cap_usd": CAP,
            "accounts": 50,
            "cash": 0.20,
            "transaction_fee_bp": 5,
            "fill": "ohlc4",
            "comparison": "native B vs 120 trailing session mean-range two-stock rule",
        }
        (HERE / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(plan), flush=True)
        return
    raise RuntimeError(f"No eligible prespecified month: {reasons}")


def plan():
    return json.loads((HERE / "plan.json").read_bytes())


def make_client():
    import httpx
    from openai import OpenAI
    from paired_portfolio_client import ENDPOINT, PortfolioTransport
    from research_openrouter import OpenRouterResearch

    class Transport(PortfolioTransport):
        smoke_sent = False

        def _reserve(self, digest, reserved):
            prior = self.ledger._reserve(digest, "openai/gpt-5.6-luna", reserved)
            if prior and prior["status"] == "previous_portfolio_billing_unknown":
                with self.ledger._transaction() as db:
                    row = db.execute(
                        "SELECT rowid FROM attempts WHERE digest = ?", (digest,)
                    ).fetchone()[0]
                if row in {1634, 1635, 1637, 1639, 1640}:
                    # One new reservation for each of five interrupted June 25 wires.
                    # The original unknown charges still consume the common hard cap.
                    digest += ":june25-retry1"
                    prior = self.ledger._reserve(digest, "openai/gpt-5.6-luna", reserved)
            if prior is not None and prior["status"] != "cached":
                raise RuntimeError(f"Reservation retained: {prior['status']}")
            self.was_fresh = prior is None
            return digest, prior

        def request(self, request):
            smoke = os.environ.get("MARCH_VERIFY_ONE")
            if smoke not in ("1", "recovery"):
                return super().request(request)
            if self.smoke_sent:
                raise SystemExit(0)
            try:
                response = super().request(request)
                if smoke == "recovery" and not self.was_fresh:
                    return response
                self.smoke_sent = True
                usage = response.json().get("usage", {})
                if response.status_code != 200 or "cost" not in usage:
                    raise ValueError("Native request returned no provider cost")
            except Exception as ex:
                self.smoke_sent = True
                raise SystemExit(f"Native smoke stopped: {ex}") from ex
            print("Native paid smoke", response.status_code, usage["cost"], flush=True)
            raise SystemExit(0)

    ledger = OpenRouterResearch(ROOT / ".env", LEDGER, CAP)
    transport = Transport(ledger, seed=329)
    return OpenAI(
        api_key="metered-locally",
        base_url=ENDPOINT.removesuffix("/chat/completions"),
        http_client=httpx.Client(transport=httpx.MockTransport(transport.request)),
        max_retries=0,
    )


def receipt():
    if not LEDGER.exists():
        return False
    with sqlite3.connect(LEDGER.resolve().as_uri() + "?mode=ro", uri=True) as db:
        return bool(
            db.execute(
                "SELECT COUNT(*) FROM attempts WHERE status='portfolio_ok' "
                "AND charged_nanos IS NOT NULL"
            ).fetchone()[0]
        )


def upstream(day):
    import run_october_original_research as ref

    if day not in plan()["trigger_dates"] or not receipt():
        raise ValueError("Expected a registered research day and a priced smoke receipt")
    ref.SNAP = LOCAL / "u"
    ref.LEDGER = LEDGER
    ref.SHARED_LIMIT = CAP
    sys.argv = [__file__, "--day", day, "--short-quote-id"]
    ref.main()


def batch():
    # Create and verify the shared pinned code directory before launching any
    # readers. Windows can resolve a path differently while it is being created.
    import run_october_original_research as ref

    ref.SNAP = LOCAL / "u"
    (ref.SNAP / "original").mkdir(parents=True, exist_ok=True)
    ref.materialize()
    audits = ref.SNAP / "short-id/audits"
    dates = [day for day in plan()["trigger_dates"] if not (audits / (day + ".plan.json")).exists()]

    def one(day):
        with (LOCAL / (day + ".log")).open("ab") as log:
            child = subprocess.run(
                [sys.executable, "-X", "utf8", "-B", __file__, "upstream", "--day", day, "--live"],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        print(day, child.returncode, flush=True)
        return child.returncode

    with ThreadPoolExecutor(max_workers=5) as ex:
        codes = list(ex.map(one, dates))
    if any(codes):
        raise RuntimeError(f"Upstream exit codes: {codes}")


def assemble(partial=False):
    from merge_october_research_days import merge

    native = LOCAL / "u/short-id"
    dirs, audits = [], {}
    for day in plan()["trigger_dates"]:
        audit = native / "audits" / (day + ".json")
        if partial and not audit.exists():
            continue
        a = json.loads(audit.read_bytes())
        audits[day] = {
            k: a.get(k)
            for k in (
                "ok_to_import",
                "counts",
                "full_candidate_count",
                "distinct_questions_finished",
                "native_result_stop_reasons",
                "day_charged_or_reserved_usd",
                "native_manifest_sha256",
                "stop_reason",
                "paid_attempts",
                "provider_errors",
            )
        }
        if not a["ok_to_import"] or not a["counts"].get("ok", 0):
            raise ValueError(f"Incomplete or errored full-pool research on {day}: {audits[day]}")
        dirs.append(native / "native" / day)
    (HERE / "research_audit.json").write_text(json.dumps(audits, indent=2) + "\n", encoding="utf-8")
    merged = merge(dirs, baseline_dir=HERE / "inputs", output=HERE / "inputs")
    print("Verified continuous prefix:", merged["continuous_prefix"], flush=True)
    if (not partial and merged["missing_research_sessions"]) or merged[
        "systemically_degraded_sessions"
    ]:
        raise ValueError("Incomplete upstream panel")


def publish():
    files = [LOCAL / "u/short-id/audits" / (d + ".json") for d in plan()["trigger_dates"]]
    previous = -1
    while True:
        have = sum(f.is_file() for f in files)
        if have != previous:
            try:
                assemble(partial=have < len(files))
            except json.JSONDecodeError:
                time.sleep(2)
                continue
            previous = have
        if have == len(files):
            return
        time.sleep(10)


def manager(smoke=False, prefix=False, through=None):
    import run_llm_portfolio_rebalance as native

    if smoke:
        # The first session is a non-research date. B and B0 receive identical signals.
        os.environ["MARCH_VERIFY_ONE"] = "1"
    elif not receipt():
        raise ValueError("The exact metered route has no successful native receipt")
    filename = (
        "b0.csv" if smoke else "known_original_forecasts.csv" if prefix else "rebuilt_forecasts.csv"
    )
    panel = HERE / "inputs" / filename
    arm = "B0" if smoke else "B"
    folder = LOCAL / ("smoke" if smoke else "manager")
    folder.mkdir(exist_ok=True)
    report = "prefix.json" if prefix else f"prefix-{through}.json" if through else "B.json"
    sys.argv = [
        __file__,
        "--study-month",
        plan()["month"],
        "--october-arm",
        arm,
        "--october-cash",
        "exact20",
        "--signal-panel",
        str(panel),
        "--portfolio-bars",
        str(ARCH / "research_runs/october_22/rosina_prices_retry.parquet"),
        "--portfolio-client",
        "experiment:make_client",
        "--workers",
        "1" if smoke or os.environ.get("MARCH_VERIFY_ONE") == "recovery" else "5",
        "--output",
        str(folder / report),
        "--batch-dir",
        str(folder / "batches"),
    ]
    if prefix:
        data = plan()
        first_research_index = data["sessions"].index(min(data["trigger_dates"]))
        if first_research_index < 1:
            raise ValueError("No complete nonresearch prefix")
        sys.argv.extend(["--october-through", data["sessions"][first_research_index - 1]])
    elif through:
        sys.argv.extend(["--october-through", through])
    native.main()


def follow():
    data = plan()
    previous = data["sessions"][data["sessions"].index(min(data["trigger_dates"])) - 1]
    while True:
        src = HERE / "inputs/rebuilt_forecasts_manifest.json"
        info = json.loads(src.read_bytes())
        prefix = info["continuous_prefix"]
        if info["systemically_degraded_sessions"]:
            raise ValueError("Degraded upstream date")
        if prefix == data["sessions"]:
            manager()
            return
        if prefix[-1] > previous:
            manager(through=prefix[-1])
            previous = prefix[-1]
        time.sleep(10)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=[
            "prepare",
            "smoke",
            "batch",
            "upstream",
            "assemble",
            "refresh",
            "manager",
            "prefix",
            "publish",
            "follow",
            "recovery-smoke",
        ],
    )
    p.add_argument("--day")
    p.add_argument("--live", action="store_true")
    args = p.parse_args()
    configure()
    if args.stage == "prepare":
        prepare()
    elif args.stage in ("assemble", "refresh"):
        assemble(partial=args.stage == "refresh")
    elif args.stage == "publish":
        publish()
    elif not args.live:
        p.error("Metered requests require --live")
    elif args.stage == "upstream":
        upstream(args.day)
    elif args.stage == "batch":
        batch()
    elif args.stage == "smoke":
        manager(smoke=True)
    elif args.stage == "recovery-smoke":
        os.environ["MARCH_VERIFY_ONE"] = "recovery"
        manager()
    elif args.stage == "prefix":
        manager(prefix=True)
    elif args.stage == "follow":
        follow()
    else:
        manager()
