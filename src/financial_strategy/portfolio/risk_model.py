"""Conservative covariance for goal-based control.

All inputs stop BEFORE decision session ``t`` (``close[:t]``). Volatility takes the
larger of a long sample estimate and a fast EWMA estimate, so a calm long window
cannot hide a fresh volatility spike, and a single spike cannot dominate forever.
Correlation is a convex mix of shrunk long and short correlation matrices, which is
positive semidefinite by construction; ``cov = D corr D`` is therefore PSD too.
"""

from __future__ import annotations

import numpy as np

LONG_WINDOW = 252
SHORT_WINDOW = 63
HALF_LIFE = 21
MIN_HISTORY = 126
SHORT_CORR_WEIGHT = 0.25


def past_returns(close, t, window):
    hist = np.asarray(close[max(0, t - window - 1) : t], dtype=float)
    if not np.isfinite(hist).all() or (hist <= 0).any():
        raise ValueError("nonfinite or nonpositive prices before decision")
    return hist[1:] / hist[:-1] - 1


def shrunk_correlation(r):
    """Schafer-Strimmer shrinkage of the sample correlation toward the identity."""
    r = np.asarray(r, dtype=float)
    n = r.shape[0]
    if n < 3:
        raise ValueError("need at least three observations")
    sd = r.std(axis=0, ddof=1)
    if (sd <= 1e-12).any():
        raise ValueError("zero-variance asset")
    x = (r - r.mean(axis=0)) / sd
    corr = x.T @ x / (n - 1)
    w = np.einsum("ti,tj->tij", x, x)
    var_corr = n / (n - 1) ** 3 * ((w - w.mean(axis=0)) ** 2).sum(axis=0)
    off = ~np.eye(corr.shape[0], dtype=bool)
    denom = float((corr[off] ** 2).sum())
    lam = 1.0 if denom <= 1e-12 else float(np.clip(var_corr[off].sum() / denom, 0, 1))
    out = (1 - lam) * corr
    np.fill_diagonal(out, 1.0)
    return out, lam


def ewma_moments(r, half_life=HALF_LIFE):
    r = np.asarray(r, dtype=float)
    w = np.exp(-np.log(2) * np.arange(len(r) - 1, -1, -1) / half_life)
    w /= w.sum()
    center = r - w @ r
    cov = (center * w[:, None]).T @ center
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-16))
    corr = cov / np.outer(sd, sd)
    np.fill_diagonal(corr, 1.0)
    return sd, corr


def conservative_cov(close, t, vol_multipliers=None):
    """Annualized covariance from data strictly before ``t``.

    ``vol_multipliers`` (>=1 per asset) scales single-stock volatility for known
    risk events; it is produced by code from historical estimates, never by an LLM.
    """
    r_long = past_returns(close, t, LONG_WINDOW)
    if len(r_long) < MIN_HISTORY:
        raise ValueError("insufficient pre-decision history for risk model")
    r_short = r_long[-SHORT_WINDOW:]
    vol_long = r_long.std(axis=0, ddof=1) * np.sqrt(252)
    sd_short, corr_short = ewma_moments(r_short)
    vol_short = sd_short * np.sqrt(252)
    corr_long, _ = shrunk_correlation(r_long)
    corr = (1 - SHORT_CORR_WEIGHT) * corr_long + SHORT_CORR_WEIGHT * corr_short
    vol = np.maximum(vol_long, vol_short)
    if vol_multipliers is not None:
        m = np.asarray(vol_multipliers, dtype=float)
        if m.shape != vol.shape or not np.isfinite(m).all() or (m < 1).any():
            raise ValueError("volatility multipliers must be finite and >= 1")
        vol = vol * m
    cov = corr * np.outer(vol, vol)
    cov = (cov + cov.T) / 2
    if np.linalg.eigvalsh(cov).min() < -1e-12:
        raise ValueError("risk model produced a non-PSD matrix")
    return cov + np.eye(len(vol)) * 1e-10


def legacy_cov(close, t):
    """The previous controller's 126-day, 42-day-half-life EWMA covariance."""
    hist = np.asarray(close[max(0, t - 127) : t], dtype=float)
    r = hist[1:] / hist[:-1] - 1
    w = np.exp(-np.log(2) * np.arange(len(r) - 1, -1, -1) / 42)
    w /= w.sum()
    center = r - w @ r
    cov = (center * w[:, None]).T @ center
    return (0.8 * cov + 0.2 * np.diag(np.diag(cov))) * 252 + np.eye(r.shape[1]) * 1e-9


def qlike(forecast_var, realized_var):
    """QLIKE loss; robust to noise in the realized-variance proxy (Patton 2011)."""
    f = np.maximum(np.asarray(forecast_var, dtype=float), 1e-12)
    ratio = np.asarray(realized_var, dtype=float) / f
    return ratio - np.log(np.maximum(ratio, 1e-12)) - 1
