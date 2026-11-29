"""Weekly return and covariance estimates from a daily return panel."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ReturnEstimates:
    """Weekly arithmetic means and covariance of simple daily returns."""

    mean: np.ndarray
    covariance: np.ndarray
    observations: int
    trading_days: int
    covariance_shrinkage: float
    mean_weight_on_sample: float


def scale_estimates(
    returns: np.ndarray,
    *,
    trading_days: int = 5,
    shrink_covariance: bool = True,
    shrink_means: bool = True,
) -> ReturnEstimates:
    """Scale daily simple returns to a week of `trading_days` sessions.

    Means are the sample average daily simple return multiplied by `trading_days`.
    Covariance is the daily covariance multiplied by `trading_days`, so volatility
    is multiplied by the square root of `trading_days`. The default week is 5
    trading days. Covariance is optionally shrunk toward a scaled identity
    (Ledoit-Wolf). Means are optionally shrunk toward their cross-sectional
    average, with more shrinkage when the sample mean is noisy relative to the
    spread across stocks.
    """

    values = np.asarray(returns, dtype=float)
    if values.ndim != 2:
        raise ValueError("returns must be a two-dimensional array")
    observations, names = values.shape
    if observations < 2 or names < 1:
        raise ValueError("returns must contain at least two rows and one symbol")
    if isinstance(trading_days, bool) or not isinstance(trading_days, int) or trading_days < 1:
        raise ValueError("trading_days must be a positive integer")
    if not np.isfinite(values).all():
        raise ValueError("returns must be finite")

    daily_mean = values.mean(axis=0)
    centered = values - daily_mean
    if shrink_covariance:
        daily_cov, shrinkage = ledoit_wolf_covariance(centered)
    else:
        daily_cov = (centered.T @ centered) / (observations - 1)
        shrinkage = 0.0
    scaled_mean = daily_mean * trading_days
    scaled_cov = _psd(daily_cov * trading_days)
    if shrink_means:
        scaled_mean, mean_weight = shrink_means_to_cross_section(
            scaled_mean, scaled_cov, observations, trading_days
        )
    else:
        mean_weight = 1.0
    return ReturnEstimates(
        mean=scaled_mean,
        covariance=scaled_cov,
        observations=observations,
        trading_days=trading_days,
        covariance_shrinkage=shrinkage,
        mean_weight_on_sample=mean_weight,
    )


def ledoit_wolf_covariance(centered_returns: np.ndarray) -> tuple[np.ndarray, float]:
    """Shrink the MLE covariance toward a scaled identity.

    `centered_returns` has one row per observation and one column per symbol.
    The shrinkage intensity is the Ledoit-Wolf (2004) intensity toward
    `trace(S) / n * I`, clipped to [0, 1].
    """

    values = np.asarray(centered_returns, dtype=float)
    observations, names = values.shape
    if observations < 2 or names < 1:
        raise ValueError("centered returns must contain at least two rows and one symbol")
    sample = (values.T @ values) / observations
    scale = float(np.trace(sample) / names)
    target = scale * np.eye(names)
    delta = sample - target
    delta_squared = float(np.sum(delta * delta))
    squared = values * values
    phi_matrix = (squared.T @ squared) / observations - sample * sample
    phi = max(0.0, float(np.sum(phi_matrix)))
    if delta_squared <= 1e-18:
        intensity = 0.0
    else:
        intensity = min(1.0, phi / (delta_squared * observations))
    shrunk = (1.0 - intensity) * sample + intensity * target
    return _psd(shrunk), intensity


def shrink_means_to_cross_section(
    scaled_mean: np.ndarray,
    scaled_covariance: np.ndarray,
    observations: int,
    trading_days: int,
) -> tuple[np.ndarray, float]:
    """Shrink each weekly mean toward the cross-sectional average.

    The variance of a scaled sample mean is `scaled variance * trading_days /
    observations`. The prior variance is the cross-sectional variance of the raw
    means. The returned weight is the average fraction kept on the raw mean.
    """

    mean = np.asarray(scaled_mean, dtype=float)
    covariance = np.asarray(scaled_covariance, dtype=float)
    if observations < 2:
        raise ValueError("observations must be at least 2")
    variance = np.clip(np.diag(covariance), 0.0, None)
    sampling_variance = variance * (trading_days / observations)
    center = float(np.mean(mean))
    prior = float(np.var(mean))
    if prior <= 1e-18:
        return mean.copy(), 1.0
    raw_weight = prior / (prior + sampling_variance)
    shrunk = raw_weight * mean + (1.0 - raw_weight) * center
    return shrunk, float(np.mean(raw_weight))


def _psd(covariance: np.ndarray) -> np.ndarray:
    symmetric = 0.5 * (covariance + covariance.T)
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    return eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
