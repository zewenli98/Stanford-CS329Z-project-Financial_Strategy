"""Freeze within-day E3 exposures, interface conditions and retrospective noise calibration."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STUDY = ROOT / "research/rosina_main_study"
CROSS = STUDY / "crossover"
sys.path.insert(0, str(CROSS))
import run as cross  # noqa: E402

NEW = ("shuffled", "oracle", "values_only", "rank_no_hint", "noisy25", "noisy50", "noisy75")
CONTROLS = ("A", "H20", "B0", "B")
SEEDS = (329, 330)
CAP = 15.00
LOCAL = HERE / "local"
LEDGER = LOCAL / "meter.sqlite3"
MODEL = "openai/gpt-5.6-luna"
source = CROSS / "full/design.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rng(date, purpose):
    digest = hashlib.sha256(("e3-v1:329:" + purpose + ":" + date).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def prepare():
    d = json.loads(source.read_bytes())
    basket = (
        pl.read_csv(STUDY / "attribution/stock_days.csv.gz")
        .filter(pl.col("session").is_in(d["sessions"]))
        .sort("session", "symbol")
    )
    rows = []
    fixed = 0
    for day in d["sessions"]:
        block = basket.filter(pl.col("session") == day)
        assert block.height == 100
        permutation = rng(day, "placebo").permutation(100)
        fixed += int(np.count_nonzero(permutation == np.arange(100)))
        noise = rng(day, "oracle-noise").normal(size=100)
        names = block["symbol"].to_list()
        native_ranks = np.empty(100, dtype=int)
        for rank, i in enumerate(sorted(range(100), key=lambda i: (-block["H"][i], names[i])), 1):
            native_ranks[i] = rank
        for i, row in enumerate(block.iter_rows(named=True)):
            j = int(permutation[i])
            rows.append(
                dict(
                    date=day,
                    ticker=row["symbol"],
                    alias=f"company_{i + 1:04d}",
                    earnings=row["earnings"],
                    realized=row["width"],
                    raw_label=row["label"],
                    H20=row["H"],
                    B0=row["B0"],
                    B=row["B"],
                    shuffled=block["H"][j],
                    shuffled_rank=int(native_ranks[j]),
                    shuffled_source_ticker=names[j],
                    native_h20_rank=int(native_ranks[i]),
                    oracle=row["width"],
                    noise=float(noise[i]),
                )
            )
    panel = pl.DataFrame(rows)
    y, z = panel["realized"].to_numpy(), panel["noise"].to_numpy()
    b_error = float(np.abs(panel["B"].to_numpy() - y).mean())
    sigmas = {}
    for frac in (0.25, 0.50, 0.75):

        def mae(sigma):
            return np.abs(y * np.exp(sigma * z) - y).mean()

        lo, hi = 0.0, 4.0
        for _ in range(64):
            mid = (lo + hi) / 2
            if mae(mid) < frac * b_error:
                lo = mid
            else:
                hi = mid
        sigmas[str(frac)] = (lo + hi) / 2
        col = "noisy" + str(int(100 * frac))
        panel = panel.with_columns(pl.Series(col, y * np.exp(sigmas[str(frac)] * z)))
    panel.write_parquet(HERE / "signals.parquet")
    design = {
        "protocol": (
            "31 native earnings-trigger sessions, one-session daily reset, zero fees, "
            "OHLC4, exactly 20% cash, 50 matched profiles"
        ),
        "sessions": d["sessions"],
        "batches": d["batches"],
        "sampling_seeds": SEEDS,
        "new_arms": NEW,
        "historical_controls": CONTROLS,
        "control_reuse": (
            "All seed-329 controls and seed-330 B0 from verified same-state native study; "
            "run missing controls if funded."
        ),
        "models": [MODEL],
        "provider": "OpenAI via OpenRouter",
        "budget_usd": CAP,
        "ledger": "local/meter.sqlite3",
        "legacy_design_sha256": sha(source),
        "frozen_signal_sha256": d["frozen_signal_sha256"],
        "stock_days_source_sha256": sha(STUDY / "attribution/stock_days.csv.gz"),
        "panel_sha256": sha(HERE / "signals.parquet"),
        "placebo": (
            "Single daily permuted (H20 value, native rank) pair across sorted tickers; "
            "identical in both replicates and E2. History is unchanged."
        ),
        "placebo_fixed_stock_days": fixed,
        "decomposition": (
            "values_only removes native usage hint from prompt and screen metadata and "
            "removes rank from rows and screen sort enum. rank_no_hint retains numerical "
            "ranks and sort enum and removes both prompt and schema usage directions. "
            "Full H20 has both hints."
        ),
        "oracle": (
            "Ex-post diagnostics only. The oracle takes the realized individual-stock "
            "range graded by the account scorer. Shared per-ticker-date standard normal "
            "draw across the three noisy oracles and both seed replicates. On these "
            "retrospective evaluation labels, choose positive sigma by bisection for 25%, "
            "50%, 75% of B's all-stock-day MAE. Labels do not enter deployable arms."
        ),
        "noise_scale_sigma": sigmas,
        "B_all_mae_target_units": b_error,
        "bootstrap": (
            "10,000 paired days sampled with replacement; each date carries all accounts "
            "and both seed IDs together, matching the predecessor crossover. Seed "
            "differences descriptive."
        ),
        "priority": (
            "Placebo, H20 replicates, oracle, values_only, rank_no_hint, calibrated noisy "
            "oracles, extra controls. No outcome-driven selection."
        ),
    }
    cross.write_json(HERE / "design.json", design)
    print(
        "Frozen stock-days",
        panel.height,
        "earnings",
        panel["earnings"].sum(),
        "B MAE",
        b_error,
        "sigmas",
        sigmas,
    )


if __name__ == "__main__":
    prepare()
