"""Offline signal loading, fill-time cash constraint, and resumable native conversations."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import time
from calendar import monthrange
from datetime import date
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile

ARMS = {"A": "llm_history_only", "B0": "llm_baseline_range", "B": "llm_with_range"}
SIGNATURE = "rosina_october_ohlc4_zero_fee_v1"


def month_sessions(calendar, month):
    start = date.fromisoformat(month + "-01")
    end = start.replace(day=monthrange(start.year, start.month)[1])
    return [date.fromisoformat(r["session"]) for r in calendar.schedule_snapshot(start, end)]


def market_fingerprints(history):
    from run_llm_portfolio_days import BARS, ROOT

    paths = {
        "history": history or BARS,
        "execution": ROOT / "data/2023-11-01_2026-10-30/market/daily_bars.parquet",
    }
    result = {}
    for name, path in paths.items():
        with path.open("rb") as stream:
            result[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def digest(obj):
    data = json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def replace_checkpoint(source, target):
    # On Windows a read of the previous checkpoint can briefly lock its directory entry.
    for delay in (.05, .1, .2, .4, .8, 1.6):
        try:
            source.replace(target)
            return
        except PermissionError:
            if os.name != "nt":
                raise
            time.sleep(delay)
    source.replace(target)


def atomic_json(path, obj, *, default=None, indent=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
        try:
            json.dump(obj, tmp, ensure_ascii=False, allow_nan=False, default=default, indent=indent)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp.close()
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


def load_panel(path, arm, sessions, universe):
    if arm == "A":
        return {}
    if path is None:
        raise ValueError(f"Arm {arm} requires a signal panel")
    column = "baseline_range" if arm == "B0" else "predicted_range"
    grouped = {str(d): {} for d in sessions}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            session = row["target_session"]
            if session not in grouped:
                continue
            symbol = row["symbol"].upper().replace(".", "-")
            if symbol in grouped[session]:
                raise ValueError(f"Duplicate {session} forecast for {symbol}")
            value = float(row[column])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {arm} forecast for {symbol} on {session}")
            # The native B ranking comes directly from the final publication.
            rank = int(row["range_rank"]) if arm == "B" else None
            grouped[session][symbol] = (value, rank)
    published = {}
    for session, table in grouped.items():
        if set(table) != set(universe):
            raise ValueError(f"Incomplete {arm} panel on {session}: {len(table)} distinct stocks")
        ranked = sorted(table, key=lambda s: (-table[s][0], s))
        if arm == "B":
            if sorted(r for _, r in table.values()) != list(range(1, len(table) + 1)):
                raise ValueError(f"Incomplete published ranks on {session}")
            ranked = sorted(table, key=lambda s: table[s][1])
            if any(table[a][0] < table[b][0] for a, b in zip(ranked, ranked[1:], strict=False)):
                raise ValueError(f"Published rank order conflicts with predictions on {session}")
        published[session] = {
            "ranges": {s: table[s][0] for s in ranked},
            "ranks": {s: i for i, s in enumerate(ranked, 1)},
        }
    return published


def cash_guard(state, weights, fill, seed_symbols):
    """Enforce <=20% cash at the actual OHLC4 fill, with no buffer or fees.

    Keep exact shares on a valid hold. On a cash breach, keep chosen names when
    feasible. Fill remaining capacity on prior holdings and then the common seed
    basket. Name choices depend only on the instruction and the prior account.
    """
    if weights is None:
        current = {s: q * fill[s] for s, q in state["shares"].items()}
        nav = state["cash"] + math.fsum(current.values())
        if state["cash"] / nav <= 0.20 + 1e-12:
            return None, "none"
        chosen = {s: v / nav for s, v in current.items()}
        action = "cash_drift_on_hold"
    else:
        if math.fsum(weights.values()) >= 0.8 - 1e-12:
            return weights, "none"
        chosen = dict(weights)
        action = "submitted_cash_over_limit"
    chosen = {s: min(w, 0.4) for s, w in chosen.items()}
    for symbol in (*sorted(state["shares"]), *seed_symbols):
        if len(chosen) * 0.4 >= 0.8:
            break
        chosen.setdefault(symbol, 0.0)
    if len(chosen) * 0.4 < 0.8 or len(chosen) > 5:
        raise ValueError("Cannot satisfy cash and position limits")
    shortfall = 0.8 - math.fsum(chosen.values())
    room = math.fsum(0.4 - w for w in chosen.values())
    adjusted = {s: w + shortfall * (0.4 - w) / room for s, w in chosen.items()}
    if not math.isclose(math.fsum(adjusted.values()), 0.8, abs_tol=1e-12):
        raise ValueError("Cash cap projection failed")
    return adjusted, action


def batch_answer(path, identity, ask):
    fingerprint = digest(identity)
    if path.is_file():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["input_digest"] != fingerprint:
            raise ValueError(f"Batch checkpoint does not match current inputs: {path}")
        return saved["decisions"], saved["trace"]
    decisions, trace = ask()
    trace = dict(trace)
    for field in ("retrieved", "observed_rows"):
        trace[field] = sorted(trace.get(field, ()))
    atomic_json(path, {"input_digest": fingerprint, "decisions": decisions, "trace": trace})
    return decisions, trace


def summarize(rows):
    last_day = max(r["session"] for r in rows)
    return {
        "account_days": len(rows),
        "joint_hit_rate": fmean(r["both_hit"] for r in rows),
        "return_hit_rate": fmean(r["return_hit"] for r in rows),
        "risk_hit_rate": fmean(r["volatility_hit"] for r in rows),
        "mean_terminal_nav": fmean(r["closing_nav"] for r in rows if r["session"] == last_day),
        "mean_daily_return": fmean(r["portfolio_return"] for r in rows),
        "mean_range": fmean(r["portfolio_range"] for r in rows),
        "mean_fill_cash": fmean(r["cash_weight"] for r in rows),
        "max_fill_cash": max(r["cash_weight"] for r in rows),
        "fill_cash_above_20pct": sum(bool(r["cash_weight"] > 0.20 + 1e-12) for r in rows),
        "max_closing_cash": max(r["closing_cash_weight"] for r in rows),
        "closing_cash_above_20pct": sum(
            bool(r["closing_cash_weight"] > 0.20 + 1e-12) for r in rows
        ),
        "mean_one_way_turnover": fmean(r["turnover_one_way"] for r in rows),
        "mean_return_gap": fmean(r["return_gap"] for r in rows),
        "mean_range_gap": fmean(r["range_gap"] for r in rows),
        "guarded_submissions": sum(r["cash_guard"] != "none" for r in rows),
        "missing_submission_holds": sum(bool(r["submission_fallback"]) for r in rows),
    }
