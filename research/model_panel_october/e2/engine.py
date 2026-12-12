"""Forecast-to-weight functions and self-financing monthly account simulation."""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STUDY = ROOT / "research/rosina_main_study"
ARCH = ROOT / "tmp/rosina-optimization/research_runs"
PAIRED = ("2025-06", "2025-10", "2025-12", "2026-08", "2026-09", "2026-10")
spec = importlib.util.spec_from_file_location("frozen_low", STUDY / "low_range/run.py")
low = importlib.util.module_from_spec(spec)
spec.loader.exec_module(low)
SPREAD, USER_RISK = np.unique(low.SPREAD, return_inverse=True)
EXCESS = low.EXCESS
GROUP = np.where(np.arange(50) < 10, "cautious", "aggressive")
PROTOCOLS = ("native_free_cash_0bp", "matched_cash20_5bp")
FEES = (0, 5, 10)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pivot(df, col, names, date_col):
    return df.pivot(on="symbol", index=date_col, values=col).sort(date_col).select(names).to_numpy()


class Inputs:
    def __init__(self):
        market_path = STUDY / "low_range/market.parquet"
        s = pl.read_parquet(market_path)
        self.names = sorted(set(s["symbol"]) - {"^GSPC"})
        columns = self.names + ["^GSPC"]
        self.hashes = {str(market_path.relative_to(ROOT)): digest(market_path)}
        all_dates = np.array(sorted({str(d) for d in s["session"]}))
        close, fill, w = (pivot(s, c, columns, "session") for c in ("close", "ohlc4", "width"))
        # The initial partial warm-up month is shared across all methods; the long
        # evaluation begins at the first full January. Training may use December.
        use = np.flatnonzero((np.arange(len(all_dates)) >= 121) & (all_dates <= "2026-11-30"))
        self.dates = all_dates[use]
        self.months = np.array([d[:7] for d in self.dates])
        self.start = np.flatnonzero(np.r_[True, self.months[1:] != self.months[:-1]])
        self.seed = np.zeros((len(use), len(self.names)))
        self.ok = np.array(
            [
                np.isfinite(w[i - 60 : i, :-1]).all(0) & (close[i - 61 : i, :-1] > 0).all(0)
                for i in use
            ]
        )
        self.index_hat = np.array([w[i - 20 : i, -1].mean() for i in use])
        self.h20 = np.array([w[i - 20 : i, :-1].mean(0) for i in use])
        self.low120 = np.array(
            [
                low.selection(w[i - 120 : i, :-1], close[i - 121 : i, :-1], [])[low.REFERENCE]
                for i in use
            ]
        )
        self.beta = np.empty_like(self.h20)
        self.sd = np.empty_like(self.h20)
        for t, i in enumerate(use):
            ret = close[i - 120 : i + 0] / close[i - 121 : i - 1] - 1
            rd = ret - ret.mean(0)
            self.beta[t] = (rd[:, :-1] * rd[:, -1:]).sum(0) / (rd[:, -1] ** 2).sum()
            self.sd[t] = np.std(ret[:, :-1], ddof=1, axis=0)
        self.cap = np.maximum(0, self.index_hat[:, None] + SPREAD)
        self.real = w[use, :-1]
        self.index_w = w[use, -1]
        self.index_r = close[use, -1] / close[use - 1, -1] - 1
        self.gap = fill[use, :-1] / close[use - 1, :-1]
        self.intraday = close[use, :-1] / fill[use, :-1]
        self.seed_at_fill = np.zeros_like(self.real)
        for u, v in zip(self.start, np.r_[self.start[1:], len(use)], strict=True):
            i = use[u]
            seed = low.month_seed(w[i - 60 : i, :-1], close[i - 61 : i, :-1])
            self.seed[u, seed] = 0.2
            growth = fill[use[u:v], :][:, seed] / close[i - 1, seed]
            self.seed_at_fill[u:v, seed] = growth / growth.sum(1, keepdims=True)
        forecast_path = ARCH / "forecast_november/forecast_predictions.parquet"
        self.hashes[str(forecast_path.relative_to(ROOT))] = digest(forecast_path)
        archive = pl.read_parquet(forecast_path).filter(
            pl.col("session").cast(pl.String).is_in(self.dates.tolist())
        )
        assert archive["session"].n_unique() == len(use)
        disk_h = pivot(archive, "mean20", self.names, "session")
        # The native market and research archive coincide on all eligible names through Oct.
        check = self.ok & (self.dates[:, None] <= "2026-10-30")
        self.max_width_source_difference = float(np.max(np.abs(self.h20[check] - disk_h[check])))
        assert self.max_width_source_difference < 0.00001
        self.h20 = disk_h
        self.b0 = pivot(archive, "rosina_fixed", self.names, "session")
        self.b0[self.dates > "2026-10-30"] = np.nan
        self.b = np.full_like(self.b0, np.nan)
        self.earnings = np.zeros(len(use), dtype=bool)
        tags = (
            archive.group_by("session")
            .agg((pl.col("earnings_kind") != "none").any().alias("trigger"))
            .sort("session")
        )
        self.earnings[:] = tags["trigger"].to_numpy()
        self.b_dates = np.isin(self.months, PAIRED)
        for mo in PAIRED:
            if mo.startswith("2025"):
                d = (
                    STUDY
                    / (
                        {
                            "2025-06": "june_2025",
                            "2025-10": "october_2025",
                            "2025-12": "december_2025",
                        }[mo]
                    )
                    / "inputs"
                )
            else:
                d = (
                    ARCH / "october_22"
                    if mo == "2026-10"
                    else ARCH / "risk80/net50/agentic_multimonth" / mo
                ) / "forecast_inputs"
            file = d / "rebuilt_forecasts.csv"
            h = digest(file)
            assert (
                h
                == json.loads((d / "rebuilt_forecasts_manifest.json").read_bytes())["panel_sha256"]
            )
            self.hashes[str(file.relative_to(ROOT))] = h
            native = pl.read_csv(file)
            idx = self.months == mo
            assert sorted(native["target_session"].unique()) == self.dates[idx].tolist()
            native_b0 = pivot(native, "baseline_range", self.names, "target_session")
            np.testing.assert_allclose(
                native_b0, self.b0[idx], rtol=1e-8, atol=1e-10, equal_nan=True
            )
            self.b[idx] = pivot(native, "predicted_range", self.names, "target_session")
        split_file = ROOT / "data/2023-11-01_2026-10-30/splits.json"
        self.hashes[str(split_file.relative_to(ROOT))] = digest(split_file)
        train = json.loads(split_file.read_bytes())["train_sessions"]
        assert train[0] == "2023-11-01" and train[-1] == "2026-07-15"
        self.train = np.isin(self.dates, train)


def targets(arm, pred, beta, sd, eligible, cap, k, kappa, fixed):
    """Output [session,risk-offset,stock] target weights determined pre-fill."""
    n, g = cap.shape
    stocks = pred.shape[1]
    result = np.zeros((n, g, stocks))
    valid = eligible & np.isfinite(pred) & (pred > 0)
    if arm in ("equal100", "inverse100"):
        if arm == "inverse100":
            valid &= np.isfinite(sd) & (sd > 0)
            scores = np.divide(1, sd, out=np.zeros_like(sd), where=valid)
        else:
            scores = valid.astype(float)
        unit = scores / scores.sum(axis=1, keepdims=True)
        expo = (
            np.ones((n, g))
            if arm == "equal100"
            else np.minimum(1, cap / (unit * np.nan_to_num(pred)).sum(1)[:, None])
        )
        if fixed:
            expo = np.full_like(cap, 0.8)
        return unit[:, None, :] * expo[:, :, None]
    if arm == "FDA_beta":
        valid &= np.isfinite(beta)
        scores = np.divide(beta, pred, out=np.zeros_like(pred), where=valid)
    elif arm == "FDA_low":
        scores = -pred
    else:
        raise ValueError(arm)
    if (valid.sum(1) < k).any():
        raise ValueError("Too few eligible stocks in an evaluated session")
    idx = np.argsort(np.where(valid, -scores, np.inf), axis=1, kind="stable")[:, :k]
    r = np.take_along_axis(pred, idx, axis=1)
    budget = kappa * cap
    if arm == "FDA_low":
        equity = (
            np.full_like(cap, 0.8)
            if fixed
            else np.minimum(np.minimum(1, 0.4 * k), budget / r.mean(1)[:, None])
        )
        selected = np.broadcast_to((equity / k)[:, :, None], (n, g, k)).copy()
    elif fixed:
        # Both endpoints are feasible 80%-invested books. Move as far toward
        # the beta/range priority book as the range budget allows.
        cheap = np.argsort(r, axis=1, kind="stable")[:, :2]
        anchor = np.zeros_like(r)
        np.put_along_axis(anchor, cheap, 0.4, axis=1)
        priority = np.zeros_like(r)
        priority[:, :2] = 0.4
        base = (anchor * r).sum(1)
        gap = ((priority - anchor) * r).sum(1)
        fraction = np.divide(
            budget - base[:, None],
            gap[:, None],
            out=np.ones_like(budget),
            where=gap[:, None] > 1e-14,
        )
        selected = (
            anchor[:, None, :]
            + np.clip(fraction, 0, 1)[:, :, None] * (priority - anchor)[:, None, :]
        )
    else:
        selected = np.zeros((n, g, k))
        reserve = np.minimum(0.01, budget / (r[:, 0] + r[:, 1])[:, None])
        selected[:, :, :2] = reserve[:, :, None]
        budget = budget - reserve * (r[:, 0] + r[:, 1])[:, None]
        equity = 1 - 2 * reserve
        for j in range(k):
            add = np.maximum(
                0, np.minimum(np.minimum(0.4 - selected[:, :, j], equity), budget / r[:, j, None])
            )
            selected[:, :, j] += add
            budget -= add * r[:, j, None]
            equity -= add
    np.put_along_axis(result, np.broadcast_to(idx[:, None, :], selected.shape), selected, axis=2)
    return result


def score_weights(inp, at, w, fixed, bp, starts, seed, all_fees=True):
    """Exact close → OHLC4 fill → close, with a post-fee target and fractional shares."""
    n, g, stocks = w.shape
    gap = inp.gap[at, None, :]
    intraday = inp.intraday[at, None, :]
    live = w > 1e-14
    assert np.all(np.isfinite(inp.real[at, None, :]) | ~live)
    assert np.all(np.isfinite(intraday) | ~live)
    w_cash = 1 - w.sum(2)
    assert w_cash.min() >= -1e-12
    if fixed:
        np.testing.assert_allclose(w_cash, 0.2, atol=1e-12)
    marked = w * np.nan_to_num(intraday, nan=0)
    close_factor = marked.sum(2) + w_cash
    before = np.empty_like(w)
    before[1:] = marked[:-1] / close_factor[:-1, :, None]
    before[starts] = seed[:, None, :]
    cash = 1 - before.sum(2)
    assert np.all(np.isfinite(gap) | (before <= 1e-14))
    old_fill = before * np.nan_to_num(gap, nan=0)
    pre = old_fill.sum(2) + cash
    old_fill /= pre[:, :, None]
    ret = {}
    for fee in FEES if all_fees else (bp,):
        z = np.ones_like(pre)
        if fee:
            for _ in range(5):
                z = 1 - (np.abs(w * z[:, :, None] - old_fill).sum(2)) * (fee / 1e4)
        turnover_stock = np.abs(w * z[:, :, None] - old_fill).sum(2)
        ret[fee] = pre * z * close_factor - 1
        if fee == bp:
            turn = (turnover_stock + np.abs(z * w_cash - cash / pre)) / 2
    width = np.sum(w * np.nan_to_num(inp.real[at, None, :]), axis=2)
    return dict(
        returns=ret,
        width=width,
        turnover=turn,
        cash=w_cash,
        hhi=(w * w).sum(2),
        max_weight=w.max(2),
        holdings=(w > 1e-12).sum(2),
    )
