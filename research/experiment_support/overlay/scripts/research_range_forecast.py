"""Walk-forward comparisons for the frozen S&P 100 range forecast. No API calls."""

from __future__ import annotations

import argparse
import bisect
import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import rankdata

from financial_strategy.data.calendar import TradingCalendar
from financial_strategy.data.earnings import ITEM_202, timing

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "data/2023-11-01_2026-10-30"
EVENT_NAMES = ("none", "before_open", "after_close")
EVENT_CODES = {name: code for code, name in enumerate(EVENT_NAMES) if code}
FIXED_MULTIPLIERS = np.array([1.0, 2.17, 1.86])


@dataclass
class Archive:
    sessions: list[date]
    symbols: list[str]
    realized_range: np.ndarray
    realized_return: np.ndarray
    earnings_kind: np.ndarray
    earnings_ids: dict[tuple[date, str], str]


def _earnings_panel(
    snapshot: Path, sessions: list[date], symbols: list[str], calendar: TradingCalendar
) -> tuple[np.ndarray, dict[tuple[date, str], str]]:
    """Find the first citeable Item 2.02 filing in each symbol's exact decision window."""
    cutoffs = [calendar.session_open(session) - timedelta(minutes=30) for session in sessions]
    closes = [calendar.session_close(calendar.previous_session(session)) for session in sessions]
    stock_indices = {symbol: index for index, symbol in enumerate(symbols)}
    company = snapshot / "company"
    found: dict[tuple[int, int], tuple[datetime, str]] = {}
    with (company / "evidence.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            symbol = record["symbol"].upper().replace(".", "-")
            if symbol not in stock_indices or record.get("filing_form") != "8-K":
                continue
            relative_path = record.get("content_path")
            if not relative_path or not record.get("available_at"):
                continue
            available = datetime.fromisoformat(record["available_at"].replace("Z", "+00:00"))
            day = bisect.bisect_left(cutoffs, available)
            if day >= len(sessions) or available <= closes[day]:
                continue
            key = day, stock_indices[symbol]
            if key in found and found[key][0] <= available:
                continue
            path = company / relative_path
            if path.is_file() and ITEM_202.search(
                path.read_text(encoding="utf-8", errors="ignore")
            ):
                found[key] = available, record["evidence_id"]
    events = np.zeros((len(sessions), len(symbols)), dtype=np.uint8)
    ids = {}
    for (day, stock), (available, evidence_id) in found.items():
        kind = timing(available)
        if kind in EVENT_CODES:
            events[day, stock] = EVENT_CODES[kind]
            ids[sessions[day], symbols[stock]] = evidence_id
    return events, ids


def load_archive(snapshot: Path, forward_market: Path | None = None) -> Archive:
    """Read aligned day-by-stock panels and use only archived data."""
    payload = json.loads((snapshot / "universe/sp100_symbols.json").read_text(encoding="utf-8"))
    symbols = sorted(item["symbol"].upper().replace(".", "-") for item in payload["securities"])
    fields = ("session", "symbol", "high", "low", "close", "bar_status", "available_at")
    bars = (
        pl.read_parquet(snapshot / "market/daily_bars.parquet")
        .with_columns(symbol=pl.col("symbol").str.to_uppercase().str.replace_all(r"\.", "-"))
        .filter(pl.col("symbol").is_in(symbols))
        .select(fields)
    )
    calendar = TradingCalendar()
    archive_end = bars["session"].max()
    if forward_market is not None:
        extension = (
            pl.read_parquet(forward_market)
            .filter(pl.col("symbol").is_in(symbols) & (pl.col("session") > archive_end))
            .select("session", "symbol", "high", "low", "close")
        )
        forward_sessions = sorted(extension["session"].unique())
        if (
            not forward_sessions
            or extension.select(pl.struct("session", "symbol").is_duplicated().sum()).item()
            or extension.height != len(forward_sessions) * len(symbols)
        ):
            raise ValueError("Forward market requires one row per ticker and session")
        bounds = pl.DataFrame(
            {
                "session": forward_sessions,
                "available_at": [calendar.session_close(day) for day in forward_sessions],
            }
        )
        extension = extension.join(bounds, on="session", validate="m:1").with_columns(
            pl.lit("traded").alias("bar_status"),
            pl.col("available_at").cast(bars.schema["available_at"]),
        )
        bars = pl.concat([bars, extension.select(fields)])
    sessions = [
        date.fromisoformat(row["session"])
        for row in calendar.schedule_snapshot(bars["session"].min(), bars["session"].max())
    ]
    cutoffs = pl.DataFrame(
        {
            "session": sessions,
            "next_cutoff": [
                calendar.session_open(day) - timedelta(minutes=30) for day in sessions[1:]
            ]
            + [None],
        }
    )
    data = bars.join(cutoffs, on="session", how="inner").filter(
        (pl.col("bar_status") == "traded")
        & pl.col("available_at").is_not_null()
        & (pl.col("high") >= pl.col("low"))
        & (pl.col("low") > 0)
        & (pl.col("close") > 0)
    )
    delayed = data.filter(pl.col("available_at") > pl.col("next_cutoff"))
    if delayed.height:
        raise ValueError(f"{delayed.height} bars were unavailable by the next forecast cutoff")
    on_sessions = pl.DataFrame({"session": sessions})
    range_panel = data.with_columns(
        daily_range=(pl.col("high") - pl.col("low")) / pl.col("low")
    ).pivot(on="symbol", index="session", values="daily_range")
    close_panel = data.pivot(on="symbol", index="session", values="close")
    realized_range = (
        on_sessions.join(range_panel, on="session", how="left").select(symbols).to_numpy()
    )
    closes = on_sessions.join(close_panel, on="session", how="left").select(symbols).to_numpy()
    realized_return = np.full_like(closes, np.nan)
    realized_return[1:] = closes[1:] / closes[:-1] - 1.0
    historical = [day for day in sessions if day <= archive_end]
    earnings_kind, earnings_ids = _earnings_panel(snapshot, historical, symbols, calendar)
    if len(sessions) > len(historical):
        # The forward snapshot contains public bars only and carries no SEC event signal.
        earnings_kind = np.pad(earnings_kind, ((0, len(sessions) - len(historical)), (0, 0)))
    return Archive(sessions, symbols, realized_range, realized_return, earnings_kind, earnings_ids)


def event_frame(archive: Archive) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "session": archive.sessions[day],
                "symbol": archive.symbols[stock],
                "earnings_kind": EVENT_NAMES[archive.earnings_kind[day, stock]],
                "evidence_id": archive.earnings_ids[
                    (archive.sessions[day], archive.symbols[stock])
                ],
            }
            for day, stock in zip(*archive.earnings_kind.nonzero(), strict=True)
        ]
    )


def trailing_mean(values: np.ndarray, width: int) -> np.ndarray:
    result = np.full_like(values, np.nan)
    if len(values) > width:
        windows = sliding_window_view(values, width, axis=0)
        result[width:] = windows[:-1].mean(axis=-1)
    return result


def trailing_ewma(values: np.ndarray, halflife: int = 8) -> np.ndarray:
    decay = np.exp2(-1.0 / halflife)
    result = np.full_like(values, np.nan)
    smoothed = values[0].copy()
    for day in range(1, len(values)):
        result[day] = smoothed
        observed = values[day]
        updated = decay * smoothed + (1 - decay) * observed
        smoothed = np.where(
            np.isfinite(observed), np.where(np.isfinite(smoothed), updated, observed), smoothed
        )
    result[:20] = np.nan
    return result


def har_features(archive: Archive, mean20: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    observed = archive.realized_range
    lagged = trailing_mean(observed, 1)
    mean5 = trailing_mean(observed, 5)
    mean60 = trailing_mean(observed, 60)

    def safe_log(values):
        return np.log(np.maximum(values, 1e-5))

    har = np.stack([safe_log(values) for values in (lagged, mean5, mean20)], axis=-1)
    market = np.nanmedian(observed, axis=1)
    market_jump = safe_log(trailing_mean(market, 1)) - safe_log(trailing_mean(market, 20))
    stress = np.broadcast_to(market_jump[:, None], mean20.shape)
    stock_shock = safe_log(lagged) - safe_log(mean20)
    downside = np.maximum(0.0, -trailing_mean(archive.realized_return, 1))
    har_extended = np.concatenate(
        [
            har,
            np.stack(
                [safe_log(mean60), stress, stock_shock * np.maximum(stress, 0), downside], axis=-1
            ),
        ],
        axis=-1,
    )
    return har, har_extended


def fit_monthly_har(
    archive: Archive,
    features: np.ndarray,
    *,
    robust: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit on past non-event stock-days, with one refit per target month."""
    means = np.full_like(archive.realized_range, np.nan)
    medians = np.full_like(archive.realized_range, np.nan)
    for first_day, session in enumerate(archive.sessions):
        if first_day < 120 or session.month == archive.sessions[first_day - 1].month:
            continue
        last_day = first_day + 1
        while (
            last_day < len(archive.sessions) and archive.sessions[last_day].month == session.month
        ):
            last_day += 1
        start = max(0, first_day - 504)
        training = features[start:first_day]
        labels = archive.realized_range[start:first_day]
        regular = archive.earnings_kind[start:first_day] == 0
        eligible = regular & (labels > 0) & np.isfinite(training).all(axis=-1)
        train_x = training[eligible]
        train_y = np.log(labels[eligible])

        center = train_x.mean(axis=0)
        scale = np.maximum(train_x.std(axis=0), 1e-8)
        train_x = np.column_stack(((train_x - center) / scale, np.ones(len(train_x))))
        ridge = np.diag([10.0] * features.shape[-1] + [0.0])
        coefficients = np.linalg.solve(train_x.T @ train_x + ridge, train_x.T @ train_y)
        if robust:
            for _ in range(4):
                residual = train_y - train_x @ coefficients
                mad = np.median(np.abs(residual - np.median(residual)))
                bound = max(1.345 * 1.4826 * mad, 1e-8)
                weights = np.minimum(1.0, bound / np.maximum(np.abs(residual), 1e-8))
                weighted_x = train_x * weights[:, None]
                coefficients = np.linalg.solve(
                    train_x.T @ weighted_x + ridge, weighted_x.T @ train_y
                )
        residual_factors = np.exp(train_y - train_x @ coefficients)
        predictors = (features[first_day:last_day] - center) / scale
        raw = np.exp(predictors @ coefficients[:-1] + coefficients[-1])
        means[first_day:last_day] = raw * residual_factors.mean()
        medians[first_day:last_day] = raw * np.median(residual_factors)
    return means, medians


def weighted_median(ratios: list[tuple[float, float]]) -> float:
    pairs = np.asarray(ratios, dtype=float)
    ordered = pairs[np.argsort(pairs[:, 0])]
    cumulative_weights = np.cumsum(ordered[:, 1])
    return float(ordered[np.searchsorted(cumulative_weights, cumulative_weights[-1] / 2), 0])


def calibrate_earnings(
    archive: Archive,
    baseline: np.ndarray,
    shrinkage: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Calibrate each event from already scored earlier sessions, in chronological order."""
    by_timing: dict[int, list[tuple[float, float]]] = {code: [] for code in EVENT_CODES.values()}
    by_stock: dict[int, list[tuple[float, float]]] = {i: [] for i in range(len(archive.symbols))}
    pooled = baseline.copy()
    shrunk = baseline.copy()
    for day, event_codes in enumerate(archive.earnings_kind):
        pending = []
        for stock in np.flatnonzero(event_codes):
            code = int(event_codes[stock])
            base = baseline[day, stock]
            actual = archive.realized_range[day, stock]
            if not np.isfinite(base) or base <= 0:
                continue
            timing_history = by_timing[code]
            if timing_history:
                timing_factor = weighted_median(timing_history)
            elif by_timing[3 - code]:
                timing_factor = weighted_median(by_timing[3 - code])
            else:
                timing_factor = 1.0
            timing_factor = max(timing_factor, 1e-4)
            pooled[day, stock] *= timing_factor
            own_history = by_stock[stock]
            if own_history:
                own_share = len(own_history) / (len(own_history) + shrinkage)
                relative_factor = (1 - own_share) + own_share * weighted_median(own_history)
            else:
                relative_factor = 1.0
            shrunk[day, stock] *= timing_factor * relative_factor
            if np.isfinite(actual):
                pending.append((code, stock, actual / base, actual / (base * timing_factor), base))
        for code, stock, ratio, residual_ratio, base in pending:
            by_timing[code].append((ratio, base))
            by_stock[stock].append((residual_ratio, base))
    return pooled, shrunk


def predictions(archive: Archive) -> dict[str, np.ndarray]:
    realized = archive.realized_range
    mean20 = trailing_mean(realized, 20)
    median20 = np.full_like(realized, np.nan)
    median20[20:] = np.median(sliding_window_view(realized, 20, axis=0)[:-1], axis=-1)
    ewma = trailing_ewma(realized)
    har, har_extended = har_features(archive, mean20)
    har_mean, har_median = fit_monthly_har(archive, har, robust=False)
    _, har_extended_median = fit_monthly_har(archive, har_extended, robust=True)
    mean20_pool, mean20_shrunk = calibrate_earnings(archive, mean20)
    ewma_pool, _ = calibrate_earnings(archive, ewma)
    har_mean_pool, _ = calibrate_earnings(archive, har_mean)
    har_median_pool, _ = calibrate_earnings(archive, har_median)
    extended_pool, extended_shrunk = calibrate_earnings(archive, har_extended_median)
    return {
        "mean20": mean20,
        "rosina_fixed": mean20 * FIXED_MULTIPLIERS[archive.earnings_kind],
        "mean20_evt_pool": mean20_pool,
        "mean20_evt_shrink": mean20_shrunk,
        "median20_evt_pool": calibrate_earnings(archive, median20)[0],
        "ewma_evt_pool": ewma_pool,
        "har_mean_evt_pool": har_mean_pool,
        "har_median_evt_pool": har_median_pool,
        "robust_harx_evt_pool": extended_pool,
        "robust_harx_evt_shrink": extended_shrunk,
    }


def intervals(archive: Archive, point: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Calibrate empirical 10th/90th percentiles using only prior-session labels."""
    lower = np.full_like(point, np.nan)
    upper = np.full_like(point, np.nan)
    ratio = np.full_like(point, np.nan)
    np.divide(archive.realized_range, point, out=ratio, where=point > 0)
    for day in range(120, len(point)):
        recent = ratio[day - 120 : day]
        events = archive.earnings_kind[day - 120 : day] > 0
        current = archive.earnings_kind[day] > 0
        for event in (False, True):
            past = recent[(events == event) & np.isfinite(recent)]
            if len(past) < 30:
                continue
            factors = np.quantile(past, [0.10, 0.90])
            lower[day, current == event] = point[day, current == event] * factors[0]
            upper[day, current == event] = point[day, current == event] * factors[1]
    return lower, upper


def block_interval(daily: np.ndarray, *, draws: int = 2000, width: int = 5) -> list[float] | None:
    """Bootstrap consecutive trading-session blocks while keeping same-day rows together."""
    if len(daily) < width or np.isfinite(daily).sum() < width:
        return None
    rng = np.random.default_rng(1128)
    blocks = (len(daily) + width - 1) // width
    starts = rng.integers(0, len(daily), size=(draws, blocks))
    sampled = (starts[..., None] + np.arange(width)) % len(daily)
    boot = daily[sampled.reshape(draws, -1)[:, : len(daily)]]
    valid = np.isfinite(boot).any(axis=1)
    return np.quantile(np.nanmean(boot[valid], axis=1), [0.025, 0.975]).tolist()


def point_metrics(
    actual: np.ndarray,
    estimate: np.ndarray,
    prev: np.ndarray,
    mask: np.ndarray,
    days: np.ndarray,
) -> dict:
    errors = (estimate - actual)[mask]
    by_day = []
    cors = []
    regret = []
    for observed, predicted, comparator, row_mask in zip(actual, estimate, prev, mask, strict=True):
        y = observed[row_mask]
        fitted = predicted[row_mask]
        baseline = comparator[row_mask]
        by_day.append(
            float(np.mean(np.abs(fitted - y) - np.abs(baseline - y))) if len(y) else np.nan
        )
        if len(y) >= 10 and np.std(y) and np.std(fitted):
            cors.append(float(np.corrcoef(rankdata(y), rankdata(fitted))[0, 1]))
            top_actual = np.argsort(-y, kind="stable")[:5]
            top_predicted = np.argsort(-fitted, kind="stable")[:5]
            regret.append(float(np.mean(y[top_actual]) - np.mean(y[top_predicted])))
    daily = np.array(by_day)[days]
    if not len(errors):
        return {"stock_days": 0}
    return {
        "stock_days": len(errors),
        "scored_dates": int(np.count_nonzero(mask.any(axis=1))),
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "forecast_minus_realized": float(np.mean(errors)),
        "mean_daily_spearman": float(np.mean(cors)) if cors else None,
        "mean_daily_top5_regret": float(np.mean(regret)) if regret else None,
        "daily_mean_mae_delta_vs_rosina_fixed": float(np.nanmean(daily)),
        "block_bootstrap95_mae_delta_vs_rosina_fixed": block_interval(daily),
    }


def report_experiment(
    archive: Archive,
    values: dict[str, np.ndarray],
    lower: np.ndarray,
    upper: np.ndarray,
    dev_start: date,
    holdout_start: date,
    interval_model: str,
) -> dict:
    actual = archive.realized_range
    matched = np.isfinite(actual) & np.logical_and.reduce([np.isfinite(p) for p in values.values()])
    sessions = np.array(archive.sessions)
    event = archive.earnings_kind > 0
    scopes = {
        "all": np.ones_like(event),
        "earnings": event,
        "non_earnings": ~event,
    }
    out = {
        "target": "(regular-session high - regular-session low) / regular-session low",
        "development_start": str(dev_start),
        "holdout_start": str(holdout_start),
        "archive_end": str(archive.sessions[-1]),
        "symbols": len(archive.symbols),
        "notes": [
            "All dates use the branch's frozen S&P 100 snapshot.",
            "The September–October period is a retrospective pseudo-holdout used in earlier work.",
            "Published fixed multipliers used data through August 2026. They are a forward "
            "comparator from September onward. Candidate fits always use earlier data.",
            "Point results use identical finite stock-days across candidates within each scope.",
            "Intervals use 120 prior sessions of pooled residuals by earnings status. "
            "Coverage is measured empirically under market dependence.",
        ],
        "interval_model": interval_model,
    }
    for name, days in (
        ("development", (sessions >= dev_start) & (sessions < holdout_start)),
        ("holdout", sessions >= holdout_start),
    ):
        window = {}
        for scope, scope_mask in scopes.items():
            mask = days[:, None] & matched & scope_mask
            points = {
                model: point_metrics(actual, estimate, values["rosina_fixed"], mask, days)
                for model, estimate in values.items()
            }
            interval_mask = mask & np.isfinite(lower) & np.isfinite(upper)
            y, lo, hi = (x[interval_mask] for x in (actual, lower, upper))
            band = {"stock_days": len(y)}
            if len(y):
                band.update(
                    coverage=float(np.mean((y >= lo) & (y <= hi))),
                    upper_tail_rate=float(np.mean(y > hi)),
                    mean_width=float(np.mean(hi - lo)),
                )
            window[scope] = {"points": points, "nominal_80_interval": band}
        out[name] = window
    return out


def prediction_frame(archive: Archive, values: dict[str, np.ndarray]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "session": np.repeat(
                np.asarray(archive.sessions, dtype="datetime64[D]"), len(archive.symbols)
            ),
            "symbol": np.tile(archive.symbols, len(archive.sessions)),
            "earnings_kind": np.array(EVENT_NAMES)[archive.earnings_kind.ravel()],
            "evidence_id": [
                archive.earnings_ids.get((day, s))
                for day in archive.sessions
                for s in archive.symbols
            ],
            "realized_range": archive.realized_range.ravel(),
            **{model: prediction.ravel() for model, prediction in values.items()},
        }
    )


def adaptive_basket_adjustments(errors: np.ndarray, seed_day: int) -> tuple[np.ndarray, np.ndarray]:
    """Update a one-sided error quantile after each session closes."""
    target, step = 0.20, 0.08
    alpha = target
    adjustments = np.full(len(errors), np.nan)
    alphas = np.full(len(errors), np.nan)
    for day in range(seed_day + 30, len(errors)):
        prior = errors[max(seed_day, day - 120) : day]
        prior = prior[np.isfinite(prior)]
        if len(prior) < 30:
            continue
        adjustments[day] = np.quantile(prior, 1 - alpha)
        alphas[day] = alpha
        realized = errors[day, np.isfinite(errors[day])]
        if len(realized):
            misses = np.mean(realized > adjustments[day])
            alpha = np.clip(alpha + step * (target - misses), 0.01, 0.45)
    return adjustments, alphas


def basket_cap_report(
    forecast_path: Path, benchmark_path: Path, dev_start: date, holdout_start: date, point_name: str
) -> dict:
    """Measure risk-cap classification on equal-weight portfolios held fixed across methods."""
    frame = pl.read_parquet(forecast_path)
    names = ("realized_range", "mean20", "rosina_fixed", point_name, "range_p90")
    wide = frame.pivot(on="symbol", index="session", values=names).sort("session")
    sessions = np.array(wide["session"].to_list())
    symbols = sorted(frame["symbol"].unique().to_list())
    values = {name: wide.select([f"{name}_{s}" for s in symbols]).to_numpy() for name in names}
    benchmark = (
        pl.read_parquet(benchmark_path)
        .filter(pl.col("symbol") == "^GSPC")
        .select("session", actual=(pl.col("high") - pl.col("low")) / pl.col("low"))
    )
    index_actual = (
        wide.select("session")
        .join(benchmark, on="session", how="left", maintain_order="left")["actual"]
        .to_numpy()
    )
    index_forecast = trailing_mean(index_actual, 20)

    # Sample equal-weight baskets from strata known at the beginning of the dev window.
    seed_day = int(np.searchsorted(sessions, dev_start))
    if seed_day >= len(sessions) or sessions[seed_day] > holdout_start:
        raise ValueError("Basket-cap diagnostic needs archive coverage from development start")
    initial = values["mean20"][seed_day]
    entries = np.flatnonzero(np.isfinite(initial))
    if len(entries) < 5:
        raise ValueError("Basket-cap diagnostic needs five names with valid prior ranges")
    strata = np.array_split(entries[np.argsort(initial[entries], kind="stable")], 5)
    rng = np.random.default_rng(1128)
    baskets = np.stack([rng.choice(group, size=200) for group in strata], axis=1)
    basket_ranges = {name: margins[:, baskets].mean(axis=-1) for name, margins in values.items()}

    def rm_index(name, index):
        return basket_ranges[name] - index[:, None]

    observed_spread = rm_index("realized_range", index_actual)
    fixed_spread = rm_index("rosina_fixed", index_forecast)
    point_spread = rm_index(point_name, index_forecast)
    upper_stock_spread = rm_index("range_p90", index_forecast)
    past_error = observed_spread - point_spread
    levels = np.array([0.50, 0.70, 0.90])
    basket_adjustments = np.full((len(sessions), len(levels)), np.nan)
    for day in range(seed_day + 30, len(sessions)):
        prior = past_error[max(seed_day, day - 120) : day]
        prior = prior[np.isfinite(prior)]
        if len(prior) >= 30:
            basket_adjustments[day] = np.quantile(prior, levels)
    adaptive, alphas = adaptive_basket_adjustments(past_error, seed_day)
    audit_day = int(np.searchsorted(sessions, holdout_start))
    changed = past_error.copy()
    changed[audit_day:] += 0.5
    rerun, _ = adaptive_basket_adjustments(changed, seed_day)
    np.testing.assert_allclose(adaptive[: audit_day + 1], rerun[: audit_day + 1], equal_nan=True)

    spreads = {
        "rosina_fixed_point": fixed_spread,
        "harx_point": point_spread,
        "stock_p90_weighted": upper_stock_spread,
        "basket_minus_index_adaptive20": point_spread + adaptive[:, None],
        **{
            f"basket_minus_index_p{level * 100:.0f}": point_spread + adjustment[:, None]
            for level, adjustment in zip(levels, basket_adjustments.T, strict=True)
        },
    }
    common = (sessions >= holdout_start)[:, None] & np.isfinite(observed_spread)
    common &= np.logical_and.reduce([np.isfinite(estimate) for estimate in spreads.values()])
    if not common.any():
        raise ValueError("Basket-cap diagnostic has no matched holdout forecasts")
    allowances = np.array([-0.004, -0.002, 0.005, 0.009, 0.013, 0.018, 0.025])
    realized_safe = observed_spread[common, None] <= allowances
    result = {}
    for key, predicted in spreads.items():
        predicted_safe = predicted[common, None] <= allowances
        error = predicted[common] - observed_spread[common]
        conditional_miss = ~realized_safe[predicted_safe]
        result[key] = {
            "forecast_spread_mae": float(np.mean(np.abs(error))),
            "mean_spread_error": float(np.mean(error)),
            "spread_upper_exceedance": float(np.mean(error < 0)),
            "safe_flag_rate": float(np.mean(predicted_safe)),
            "actual_miss_rate_among_safe_flags": float(conditional_miss.mean())
            if len(conditional_miss)
            else None,
            "correct_cap_classification_rate": float(np.mean(predicted_safe == realized_safe)),
        }
    return {
        "holdout_start": str(holdout_start),
        "dates": int(common.any(axis=1).sum()),
        "basket_days": int(common.sum()),
        "basket_goal_checks": int(realized_safe.size),
        "actual_safe_rate": float(realized_safe.mean()),
        "selected_point_model": point_name,
        "adaptive_alpha_minmax": [
            float(np.nanmin(alphas[common.any(axis=1)])),
            float(np.nanmax(alphas[common.any(axis=1)])),
        ],
        "risk_allowances": allowances.tolist(),
        "results": result,
        "notes": [
            "200 equal-weight portfolios with five names drawn from development-start risk strata.",
            "All methods use the same fixed holdings and prior 20-session index range.",
            "Direct relative-range correction pools realized-minus-forecast errors "
            "from the prior 120 sessions across these fixed baskets.",
            "Exploratory adaptive correction targets 20% exceedance, updating by "
            "0.08 times the prior completed session's coverage error.",
            "This is a cap classification diagnostic. It holds trades and returns outside scope.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument(
        "--forward-market",
        type=Path,
        help="append complete public equity bars after the old snapshot, with zero event input",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "research_runs")
    parser.add_argument("--events-only", action="store_true")
    parser.add_argument(
        "--basket-cap-benchmark",
        type=Path,
        help="score a fixed-basket risk-cap diagnostic using the existing forecast outputs",
    )
    parser.add_argument("--dev-start", type=date.fromisoformat, default=date(2026, 1, 1))
    parser.add_argument("--holdout-start", type=date.fromisoformat, default=date(2026, 9, 1))
    args = parser.parse_args()
    if args.dev_start >= args.holdout_start:
        parser.error("holdout start must follow development start")
    if args.basket_cap_benchmark:
        summary = json.loads((args.output / "forecast_report.json").read_text(encoding="utf-8"))
        if args.holdout_start < date.fromisoformat(summary["holdout_start"]):
            parser.error(
                "basket-cap scoring cannot start within the saved forecast development set"
            )
        report = basket_cap_report(
            args.output / "forecast_predictions.parquet",
            args.basket_cap_benchmark,
            date.fromisoformat(summary["development_start"]),
            args.holdout_start,
            summary["interval_model"],
        )
        (args.output / "forecast_basket_cap_report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        return
    archive = load_archive(args.snapshot, args.forward_market)
    args.output.mkdir(parents=True, exist_ok=True)
    events = event_frame(archive)
    events.write_parquet(args.output / "forecast_earnings.parquet")
    print(
        f"{events.height} eligible symbol-sessions in {args.output / 'forecast_earnings.parquet'}"
    )
    if args.events_only:
        return
    values = predictions(archive)
    development = np.array(
        [(args.dev_start <= day < args.holdout_start) for day in archive.sessions]
    )
    candidates = {k: p for k, p in values.items() if k not in {"mean20", "rosina_fixed"}}
    matched = development[:, None] & np.isfinite(archive.realized_range)
    matched &= np.logical_and.reduce([np.isfinite(p) for p in candidates.values()])
    if not matched.any():
        raise ValueError("Development window has no matched predictions")
    actual_dev = archive.realized_range[matched]
    interval_model = min(
        candidates, key=lambda name: np.mean(np.abs(candidates[name][matched] - actual_dev))
    )
    lower, upper = intervals(archive, values[interval_model])
    report = report_experiment(
        archive, values, lower, upper, args.dev_start, args.holdout_start, interval_model
    )
    frame = prediction_frame(archive, {**values, "range_p10": lower, "range_p90": upper})
    frame.write_parquet(args.output / "forecast_predictions.parquet")
    (args.output / "forecast_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Development-selected candidate for point prediction and interval: {interval_model}")
    for scope in ("all", "earnings", "non_earnings"):
        print(f"Holdout / {scope}")
        for model, row in report["holdout"][scope]["points"].items():
            if row["stock_days"]:
                print(f"  {model}: MAE {row['mae'] * 100:.4f} pp ({row['stock_days']} stock-days)")


if __name__ == "__main__":
    main()
