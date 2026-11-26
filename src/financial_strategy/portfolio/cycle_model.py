"""Hard risk-setting floor and a Nasdaq-anchored, increasing return target."""

from dataclasses import dataclass

import numpy as np

from .study import baseline


@dataclass(frozen=True)
class RiskSetting:
    mode: str = "relative"
    value: float = 1.0
    quantile: float = 0.25

    def __post_init__(self):
        if self.mode not in ("relative", "absolute") or not np.isfinite(self.value):
            raise ValueError("invalid risk setting")
        if abs(self.quantile - 0.25) > 1e-12:
            raise ValueError("the hard floor quantile is fixed by system policy at 0.25")
        if not 0 < self.quantile < 0.5 or self.value <= 0:
            raise ValueError("invalid risk floor or value")
        if self.mode == "relative" and self.value < 1:
            raise ValueError("risk multiple cannot be below the hard floor of 1")

    def resolve(self, covariance):
        cov = np.asarray(covariance, dtype=float)
        if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or not np.isfinite(cov).all():
            raise ValueError("invalid covariance for risk setting")
        if not np.allclose(cov, cov.T) or np.linalg.eigvalsh(cov).min() < -1e-10:
            raise ValueError("covariance must be symmetric positive semidefinite")
        floor = float(
            np.quantile(np.sqrt(np.maximum(0, np.diag(cov))), self.quantile, method="linear")
        )
        cap = floor * self.value if self.mode == "relative" else self.value
        valid = cap + 1e-10 >= floor and 0 < cap <= 2
        return {
            "valid": bool(valid),
            "floor": floor,
            "cap": cap,
            "mode": self.mode,
            "value": self.value,
            "quantile": self.quantile,
            "reason": "accepted" if valid else "risk_setting_below_floor",
        }


def benchmark_forecast(index_close, t, horizon=20):
    """All inputs stop BEFORE decision day; no future realized benchmark targets."""
    history = np.asarray(index_close[max(0, t - 253) : t], dtype=float)
    if len(history) < 127 or not np.isfinite(history).all() or np.min(history) <= 0:
        raise ValueError("insufficient genuine prior Nasdaq history")
    daily = history[1:] / history[:-1] - 1
    annual = float(
        np.clip(np.expm1(np.log(history[-1] / history[0]) * 252 / (len(history) - 1)), -0.20, 0.35)
    )
    vol = float(np.std(daily[-126:], ddof=1) * np.sqrt(252))
    if vol <= 1e-8:
        raise ValueError("Nasdaq reference volatility is zero")
    horizon_return = float(np.expm1(np.log1p(annual) * horizon / 252))
    return {
        "annual_return_forecast": annual,
        "annual_vol": vol,
        "horizon_return_forecast": horizon_return,
        "horizon": horizon,
        "method": "trailing up-to-252-session geometric return, clipped [-20%,35%]",
    }


def return_target(reference, risk_cap, premium=0.08):
    if risk_cap <= 0 or premium <= 0:
        raise ValueError("positive risk and slope required")
    ratio = float(risk_cap / reference["annual_vol"])
    annual = float(reference["annual_return_forecast"] + premium * (ratio - 1))
    if annual <= -1:
        raise ValueError("invalid annual target")
    horizon = float(np.expm1(np.log1p(annual) * reference["horizon"] / 252))
    return {
        "annual": annual,
        "horizon": horizon,
        "risk_ratio": ratio,
        "premium_slope": premium,
        "definition": "Nasdaq annual forecast + 8 percentage points * (risk ratio - 1)",
        "kind": "aspirational target, not a return forecast or guarantee",
    }


def market_inputs(close, index_close, t, horizon=20):
    stock_mu, cov = baseline(close, t, horizon)
    reference = benchmark_forecast(index_close, t, horizon)
    sr = close[t - 127 : t][1:] / close[t - 127 : t][:-1] - 1
    nr = index_close[t - 127 : t][1:] / index_close[t - 127 : t][:-1] - 1
    center = nr - nr.mean()
    beta = ((sr - sr.mean(axis=0)) * center[:, None]).sum(axis=0) / np.maximum(
        1e-12, (center**2).sum()
    )
    beta = np.clip(beta, 0, 3)
    mu = 0.5 * stock_mu + 0.5 * beta * reference["horizon_return_forecast"]
    return mu, cov, reference, beta
