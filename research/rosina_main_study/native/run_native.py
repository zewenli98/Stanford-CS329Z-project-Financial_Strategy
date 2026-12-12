"""Run Rosina's pinned, unconstrained-cash Portfolio B with a shared hard spending cap.

Launch from the repository root with its venv, e.g. python <this file> 2026-08 --live.
The default only prepares inputs. It never issues a model request.
"""

import argparse
import csv
import hashlib
import io
import itertools
import json
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import httpx
from openai import OpenAI

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARCHIVE = ROOT / "tmp/rosina-optimization"
RUNS = ARCHIVE / "research_runs"
PRICE = RUNS / "october_22/rosina_prices_retry.parquet"
NET = RUNS / "risk80/net50"
COMMIT = "68868a0162d1232eb308f88293703710d97059a7"
CAP_USD = 6
ADDITIONAL = {"2025-06": "june_2025", "2025-12": "december_2025", "2025-10": "october_2025"}


def fingerprint(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def source(tree):
    code = subprocess.check_output(
        ["git", "-C", str(ROOT), "archive", "--format=zip", COMMIT, "scripts", "src"]
    )
    with zipfile.ZipFile(io.BytesIO(code)) as archive:
        archive.extractall(tree)
    sys.path[:0] = [str(tree / "src"), str(tree / "scripts"), str(ARCHIVE / "scripts")]
    import run_llm_portfolio_days as days
    import run_llm_portfolio_rebalance as rebalance

    days.BARS = PRICE
    days.POOL = ARCHIVE / "data/2023-11-01_2026-10-30/universe/sp100_symbols.json"
    rebalance.ROOT = ARCHIVE
    return days, rebalance


def panel_dir(study):
    for path in (
        study / "inputs",
        study / "local/merge_check",
        study / "local/recovery/merge_check",
    ):
        if (path / "rebuilt_forecasts_manifest.json").is_file():
            return path
    return study / "inputs"


def follow_panel(options):
    """Consume verified prefixes and replay exact previous requests from the shared ledger."""
    study = HERE.parent / ADDITIONAL[options.month]
    local = HERE / "local_runs"
    while not (local / (options.month + ".json")).exists():
        base = study / "inputs/manifest.json"
        manifest = panel_dir(study) / "rebuilt_forecasts_manifest.json"
        if not base.is_file() or not manifest.is_file():
            time.sleep(10)
            continue
        calendar = sorted(json.loads(base.read_bytes())["dates"])
        published = json.loads(manifest.read_bytes())["continuous_prefix_without_systemic_failures"]
        previous = sorted(local.glob(options.month + "-through-*.json"))
        last = previous[-1].stem.split("-through-")[-1] if previous else ""
        if not published or published[-1] <= last and published != calendar:
            time.sleep(10)
            continue
        args = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), options.month, "--live"]
        if published != calendar:
            args.append("--prefix")
        for row in options.retry_ledger_row:
            args.extend(["--retry-ledger-row", str(row)])
        subprocess.run(args, check=True)


def watchlist(month, days, rebalance, prefix=False):
    from datetime import date

    from financial_strategy.data.calendar import TradingCalendar

    folder = HERE / "inputs" / month
    calendar = TradingCalendar()
    data = None
    if month in ADDITIONAL:
        study = HERE.parent / ADDITIONAL[month]
        source_dir = panel_dir(study)
        meta = json.loads((source_dir / "rebuilt_forecasts_manifest.json").read_bytes())
        panel = source_dir / "rebuilt_forecasts.csv"
        data = panel.read_bytes()
        if meta["panel_sha256"] != hashlib.sha256(data).hexdigest():
            raise ValueError("Forecast panel and published receipt disagree")
        calendar_receipt = json.loads((study / "inputs/manifest.json").read_bytes())
        assert meta["baseline_manifest_sha256"] == fingerprint(study / "inputs/manifest.json")
        expected = sorted(calendar_receipt["dates"])
        selected = meta["continuous_prefix_without_systemic_failures"]
        if not selected or expected[: len(selected)] != selected:
            raise ValueError("Invalid calendar prefix")
        for day in selected:
            ref = meta["dates"][day]
            trigger = calendar_receipt["dates"][day]["original_research_triggered"]
            if trigger != ref["independently_rebuilt_research"]:
                raise ValueError(f"Incomplete native research for {day}")
        if not prefix and selected != expected:
            raise ValueError(f"Awaiting complete science panel past {selected[-1]}")
        if prefix:
            folder = folder / ("prefix-through-" + selected[-1])
    elif month in ("2026-08", "2026-09"):
        source_dir = NET / "agentic_multimonth" / month / "forecast_inputs"
        panel = source_dir / "rebuilt_forecasts.csv"
        meta = json.loads((source_dir / "rebuilt_forecasts_manifest.json").read_bytes())
        assert meta["panel_sha256"] == fingerprint(panel)
        assert not meta["missing_research_sessions"] and not meta["systemically_degraded_sessions"]
        selected = meta["available_sessions"]
    else:
        from prepare_october_research_inputs import prepare

        rebalance.FORECAST_CONFIG = ARCHIVE / "configs/adaptive_range_100_compact_live.yaml"
        rebalance.FORECAST_EARNINGS = (
            ARCHIVE / "data/2023-11-01_2026-10-30/company/earnings_events.json"
        )
        import prepare_october_research_inputs as prep

        prep.FORECAST_CONFIG = rebalance.FORECAST_CONFIG
        prepare(folder, month=month)
        meta = json.loads((folder / "manifest.json").read_bytes())
        dates = sorted(meta["dates"])

        def quiet(day):
            return not meta["dates"][day]["original_research_triggered"]

        blocks = [list(group) for eligible, group in itertools.groupby(dates, quiet) if eligible]
        if not blocks:
            raise ValueError("No nonresearch session in the selected month")
        # The calendar has no five-session quiet interval. Select the longest
        # contiguous run on the filing calendar, breaking ties by earliest date.
        selected = max(blocks, key=len)[:5]
        panel = folder / "known_original_forecasts.csv"
    folder.mkdir(parents=True, exist_ok=True)
    if data is None:
        data = panel.read_bytes()
    with io.StringIO(data.decode("utf-8-sig"), newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["target_session"] in selected]
    counts = {d: set() for d in selected}
    out = folder / "native_watchlist.csv"
    with out.open("w", encoding="utf-8", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["policy", "session", "rank", "symbol", "run_id", "predicted_range"])
        for r in rows:
            day = r["target_session"]
            counts[day].add(r["symbol"])
            w.writerow(
                [
                    "scenario",
                    calendar.previous_session(date.fromisoformat(day)),
                    r["range_rank"],
                    r["symbol"],
                    "frozen-" + day,
                    r["predicted_range"],
                ]
            )
    if not all(s == days.pool_symbols() for s in counts.values()) or len(rows) != 100 * len(
        selected
    ):
        raise ValueError("incomplete full-universe panel")
    plan = dict(
        reference=COMMIT,
        dates=selected,
        forecast_panel_hash=hashlib.sha256(data).hexdigest(),
        watchlist_hash=fingerprint(out),
        price_hash=fingerprint(PRICE),
        cash="Rosina native free cash",
        fees=0,
        profiles=50,
        baskets=1,
        forecast_source=str(panel.relative_to(ROOT)),
        model=days.MODEL,
        portfolio_seed=None,
        seed_basket=329,
        absolute_new_ledger_limit_usd=CAP_USD,
    )
    (folder / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf8")
    return selected, out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("month", choices=["2026-06", "2026-08", "2026-09", *ADDITIONAL, "all"])
    ap.add_argument("--live", action="store_true")
    ap.add_argument(
        "--retry-ledger-row",
        type=int,
        action="append",
        default=[],
        help="Give an identified interrupted request one additional reserved attempt",
    )
    ap.add_argument("--prefix", action="store_true", help="Run only the verified calendar prefix")
    ap.add_argument(
        "--follow-panel",
        action="store_true",
        help="Run each published continuous prefix until the full B month completes",
    )
    ap.add_argument(
        "--wait-for-panel",
        action="store_true",
        help="Wait for every daily research audit in the additional month",
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="Stop after the first successful native portfolio API response",
    )
    a = ap.parse_args()
    if a.follow_panel:
        if not a.live or a.month not in ADDITIONAL or a.smoke or a.prefix or a.wait_for_panel:
            ap.error("Following requires one live additional month")
        follow_panel(a)
        return
    if a.prefix and a.month not in ADDITIONAL:
        ap.error("Prefix mode is for additional months")
    if a.wait_for_panel:
        if a.prefix or a.month not in ADDITIONAL:
            ap.error("Panel waiting requires a full additional month")
        folder = HERE.parent / ADDITIONAL[a.month] / "inputs"
        expected = sorted(json.loads((folder / "manifest.json").read_bytes())["dates"])
        manifest = folder / "rebuilt_forecasts_manifest.json"
        while (
            not manifest.exists()
            or json.loads(manifest.read_bytes()).get("continuous_prefix_without_systemic_failures")
            != expected
        ):
            time.sleep(10)
    if a.smoke and (not a.live or a.month == "all"):
        ap.error("Smoke requires one live month")
    if a.month == "all":
        from concurrent.futures import ThreadPoolExecutor

        def run(month):
            args = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), month]
            if a.live:
                args.append("--live")
            return subprocess.run(args).returncode

        with ThreadPoolExecutor(max_workers=3) as jobs:
            codes = list(jobs.map(run, ("2026-06", "2026-08", "2026-09")))
        raise SystemExit(max(codes))
    os.chdir(ARCHIVE)
    with tempfile.TemporaryDirectory() as directory:
        days, rebalance = source(Path(directory))
        dates, watch = watchlist(a.month, days, rebalance, a.prefix)
        print("Verified dates", dates, flush=True)
        if not a.live:
            return
        from dotenv import load_dotenv
        from paired_portfolio_client import ENDPOINT, PortfolioTransport
        from research_openrouter import OpenRouterResearch

        load_dotenv(ROOT / ".env", override=False)
        output_dir = HERE / "local_runs"
        output_dir.mkdir(exist_ok=True)
        ledger = OpenRouterResearch(ROOT / ".env", output_dir / "meter.sqlite", CAP_USD)

        class ResumedTransport(PortfolioTransport):
            smoke_finished = False

            def _reserve(self, digest, reserved):
                # Old proxy failures stay on the same cumulative balance.
                # A failed resumed request is never resent without a receipt.
                with self.ledger._transaction() as db:
                    old = db.execute(
                        "SELECT rowid,status FROM attempts WHERE digest=?", (digest,)
                    ).fetchone()
                    follow = f"{digest}:retry-row-{old[0]}" if old else None
                    saved_follow = (
                        db.execute(
                            "SELECT COUNT(*) FROM responses WHERE digest=?", (follow,)
                        ).fetchone()[0]
                        if follow
                        else 0
                    )
                precheck_failure = old and old[0] <= 30 and old[1] == "portfolio_billing_unknown"
                key = digest + ":after-proxy-check" if precheck_failure else digest
                if (
                    old
                    and old[1]
                    in ("portfolio_billing_unknown", "portfolio_http_200_billing_unknown")
                    and (
                        old[0] in a.retry_ledger_row
                        or saved_follow
                        or getattr(self._conversation, "retry_digest", None) == digest
                    )
                ):
                    key = follow
                prior = self.ledger._reserve(key, days.MODEL, reserved)
                if prior is not None and prior["status"] != "cached":
                    raise RuntimeError(f"request halted: {prior['status']}")
                if prior is None and key == digest:
                    self._conversation.new_request = digest
                return key, prior

            def request(self, request):
                if self.smoke_finished:
                    raise SystemExit(0)
                self._conversation.new_request = None
                try:
                    response = super().request(request)
                except Exception as error:
                    retryable = isinstance(
                        error, (httpx.ReadTimeout, httpx.RemoteProtocolError)
                    ) or (
                        str(error).startswith("portfolio_http_200_billing_unknown:")
                        and "retry your request" in str(error).lower()
                    )
                    if retryable and self._conversation.new_request:
                        # Only the just-attempted original may get one more reservation.
                        # A failed follow-up retains both holds and cannot trigger a third.
                        self._conversation.retry_digest = self._conversation.new_request
                    print(
                        f"Portfolio transport stopped: {type(error).__name__}: {error}", flush=True
                    )
                    raise
                if a.smoke:
                    self.smoke_finished = True
                    print("Native receipt:", response.status_code, ledger.summary(), flush=True)
                    raise SystemExit(0)
                return response

        transport = ResumedTransport(ledger, seed=None)
        channel = httpx.Client(transport=httpx.MockTransport(transport.request))
        client = OpenAI(
            api_key="locally-metered",
            base_url=ENDPOINT.removesuffix("/chat/completions"),
            http_client=channel,
            max_retries=0,
        )
        rebalance.OpenAI = lambda **_: client
        sys.argv = [
            sys.argv[0],
            "--starting-portfolios",
            "1",
            "--days",
            str(len(dates)),
            "--arms",
            "llm_with_range",
            "--end-session",
            dates[-1],
            "--watchlists",
            str(watch),
            "--output",
            str(
                output_dir
                / ((a.month + "-through-" + dates[-1] if a.prefix else a.month) + ".json")
            ),
            "--workers",
            "1" if a.smoke else "5",
        ]
        rebalance.main()


if __name__ == "__main__":
    main()
