"""Price panels and public-price downloads for portfolio allocation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl


@dataclass(frozen=True)
class ReturnPanel:
    """Daily simple returns aligned on one shared session calendar."""

    returns: np.ndarray
    symbols: list[str]
    return_sessions: list[date]
    last_prices: dict[str, float]
    as_of: date
    window_start: date
    window_end: date
    dropped: dict[str, str]


def load_prices(path: Path) -> pl.DataFrame:
    """Read a CSV or parquet file with session, symbol, and close columns."""

    if path.suffix == ".parquet":
        frame = pl.read_parquet(path)
    else:
        frame = pl.read_csv(path)
    return normalize_prices(frame)


def load_symbols(path: Path) -> list[str]:
    """Read one ticker per line. Blank lines and `#` comments are ignored."""

    symbols: list[str] = []
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip().upper()
        if not line:
            continue
        if line not in symbols:
            symbols.append(line)
    if not symbols:
        raise ValueError(f"no symbols in {path}")
    return symbols


def normalize_prices(frame: pl.DataFrame) -> pl.DataFrame:
    """Return columns `session`, `symbol`, and `close` with one row per symbol-session."""

    lookup = {name.lower().strip(): name for name in frame.columns}

    def column(*aliases: str) -> str:
        for alias in aliases:
            if alias in lookup:
                return lookup[alias]
        raise ValueError(
            "prices need session/date, symbol/ticker, and close columns; "
            f"found {list(frame.columns)}"
        )

    session_name = column("session", "date")
    symbol_name = column("symbol", "ticker")
    close_name = column("close", "adj_close", "adjusted_close")
    out = frame.select(
        pl.col(session_name).alias("session"),
        pl.col(symbol_name).cast(pl.Utf8).str.strip_chars().str.to_uppercase().alias("symbol"),
        pl.col(close_name).cast(pl.Float64).alias("close"),
    )
    session_type = out.schema["session"]
    if session_type == pl.Utf8:
        out = out.with_columns(pl.col("session").str.to_date().alias("session"))
    elif session_type == pl.Datetime:
        out = out.with_columns(pl.col("session").dt.date().alias("session"))
    elif session_type != pl.Date:
        raise ValueError(f"session column has unsupported type {session_type}")
    return out.filter(pl.col("symbol") != "")


def build_return_panel(
    prices: pl.DataFrame,
    *,
    as_of: date | None,
    lookback: int,
    min_observations: int,
) -> ReturnPanel:
    """Build a point-in-time return matrix using only sessions on or before `as_of`.

    The calendar is the set of sessions where at least 80% of the typical
    cross-section has a price. A symbol that misses any session in the trailing
    window is dropped instead of shortening the window for everyone else.
    """

    if lookback < 2 or min_observations < 2:
        raise ValueError("lookback and min_observations must be at least 2")
    frame = normalize_prices(prices)
    if as_of is not None:
        frame = frame.filter(pl.col("session") <= as_of)
    frame = frame.filter(pl.col("close").is_finite() & (pl.col("close") > 0))
    frame = frame.unique(subset=["session", "symbol"], keep="last")
    if frame.is_empty():
        raise ValueError("no prices on or before the as-of date")

    counts = frame.group_by("session").len()
    median_count = float(counts.get_column("len").median())
    minimum_names = max(1, math.floor(0.8 * median_count))
    calendar = (
        counts.filter(pl.col("len") >= minimum_names)
        .sort("session")
        .get_column("session")
        .to_list()
    )
    window = calendar[-(lookback + 1) :]
    if len(window) < min_observations + 1:
        raise ValueError(
            f"need at least {min_observations + 1} shared sessions, found {len(window)}"
        )

    wide = (
        frame.filter(pl.col("session").is_in(window))
        .pivot(on="symbol", index="session", values="close", aggregate_function="last")
        .sort("session")
    )
    present = [column for column in wide.columns if column != "session"]
    kept = [
        symbol
        for symbol in present
        if wide.get_column(symbol).null_count() == 0 and wide.height == len(window)
    ]
    dropped = {symbol: "INCOMPLETE_WINDOW" for symbol in present if symbol not in kept}
    everyone = set(frame.get_column("symbol").unique().to_list())
    for symbol in sorted(everyone - set(present)):
        dropped[symbol] = "TOO_SHORT"
    if not kept:
        raise ValueError("no symbol has a complete price window")

    kept = sorted(kept)
    closes = wide.select(["session", *kept])
    matrix = closes.select(kept).to_numpy().astype(float)
    if np.any(matrix <= 0) or not np.isfinite(matrix).all():
        raise ValueError("price window contains a nonpositive close")
    returns = matrix[1:] / matrix[:-1] - 1.0
    sessions = [_as_date(value) for value in closes.get_column("session").to_list()]
    return ReturnPanel(
        returns=returns,
        symbols=kept,
        return_sessions=sessions[1:],
        last_prices={symbol: float(matrix[-1, index]) for index, symbol in enumerate(kept)},
        as_of=sessions[-1],
        window_start=sessions[0],
        window_end=sessions[-1],
        dropped=dropped,
    )


def download_closes(
    symbols: list[str],
    *,
    start: date,
    end: date,
    chunk_size: int = 40,
) -> pl.DataFrame:
    """Download split- and dividend-adjusted closes from Yahoo Finance."""

    import yfinance as yf

    if end < start:
        raise ValueError("end date is before the start date")
    if not symbols:
        raise ValueError("at least one symbol is required")
    frames: list[pl.DataFrame] = []
    # yfinance treats `end` as exclusive.
    exclusive_end = (end + timedelta(days=1)).isoformat()
    for offset in range(0, len(symbols), chunk_size):
        chunk = symbols[offset : offset + chunk_size]
        downloaded = yf.download(
            chunk,
            start=start.isoformat(),
            end=exclusive_end,
            auto_adjust=True,
            group_by="ticker",
            threads=True,
            progress=False,
        )
        frames.append(closes_from_yahoo(downloaded, chunk))
    if not frames:
        raise ValueError("no prices returned")
    return pl.concat(frames, how="vertical")


def closes_from_yahoo(downloaded: object, symbols: list[str]) -> pl.DataFrame:
    """Extract close rows from a yfinance download frame."""

    import pandas as pd

    if downloaded is None or not isinstance(downloaded, pd.DataFrame) or downloaded.empty:
        return pl.DataFrame({"session": [], "symbol": [], "close": []})
    records: list[dict] = []
    if isinstance(downloaded.columns, pd.MultiIndex):
        levels = [
            set(downloaded.columns.get_level_values(level))
            for level in range(downloaded.columns.nlevels)
        ]
        symbol_level = 0 if set(symbols) & levels[0] else 1
        for symbol in symbols:
            if symbol not in downloaded.columns.get_level_values(symbol_level):
                continue
            series = downloaded.xs(symbol, axis=1, level=symbol_level)
            close = _close_column(series)
            if close is None:
                continue
            records.extend(_close_records(symbol, close))
    else:
        close = _close_column(downloaded)
        if close is not None and len(symbols) == 1:
            records.extend(_close_records(symbols[0], close))
    if not records:
        return pl.DataFrame(
            schema={"session": pl.Date, "symbol": pl.Utf8, "close": pl.Float64}
        )
    return pl.DataFrame(records).with_columns(pl.col("session").cast(pl.Date))


def _close_column(frame):
    for name in frame.columns:
        if str(name).lower() == "close":
            return frame[name]
    return None


def _close_records(symbol: str, close) -> list[dict]:
    records = []
    for stamp, value in close.items():
        if value is None or not isinstance(value, int | float):
            try:
                value = float(value)
            except (TypeError, ValueError):
                continue
        if not math.isfinite(float(value)) or float(value) <= 0:
            continue
        records.append({"session": _as_date(stamp), "symbol": symbol, "close": float(value)})
    return records


def _as_date(value: object) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    iso = getattr(value, "date", None)
    if callable(iso):
        converted = iso()
        if isinstance(converted, datetime):
            return converted.date()
        if isinstance(converted, date):
            return converted
    raise ValueError(f"cannot read a session date from {value!r}")
