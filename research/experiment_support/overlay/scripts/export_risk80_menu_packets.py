"""Export only ex-ante option weights and scenario scores to the October portfolio caller."""

from __future__ import annotations

import hashlib
import json

import numpy as np
from october_portfolio_study import atomic_json
from scipy.special import expit
from study_risk80_menu_coverage import ALLOWANCES, OUT, SPREADS, proposals
from study_risk80_scenarios import ROOT, load_inputs


def premarket_packet(symbols, prior_ranges, prior_closes, morning_har, layout):
    """Consume only 121 prior ranges, 61 prior closes and a published pre-open forecast."""
    old, menu, choices = proposals(prior_ranges, prior_closes, morning_har, layout)
    stocks = prior_ranges[1:, :-1]
    index = prior_ranges[1:, -1]
    recency = np.exp2(-np.arange(119, -1, -1) / 60)
    projected_index = index * np.clip(index[-20:].mean() / index.mean(), 0.5, 2.0)
    options = {}
    labels = [f"M{k:02d}" for k in range(1, len(menu) + 1)]
    allowance_keys = [str(round(10000 * s)) for s in SPREADS]
    for label, ids in zip(labels, menu, strict=True):
        observations = stocks[:, ids]
        if not np.isfinite(observations).all():
            if ids not in old:
                raise ValueError("A newly added option must have all 120 prior observations")
            observations = np.where(
                np.isfinite(observations), observations, observations[-60:].mean(axis=0)
            )
        robust = 0.5 * (
            np.median(observations[-20:], axis=0)
            + np.sort(observations[-60:], axis=0)[6:-6].mean(axis=0)
        )
        long_mean = observations.mean(axis=0)
        forecast = (robust * np.maximum(morning_har[list(ids)], 1e-8) * long_mean) ** (1 / 3)
        estimated = 0.8 * forecast.mean()
        scenarios = 0.8 * (observations * (forecast / np.maximum(long_mean, 1e-8))).mean(axis=1)
        gap = scenarios[:, None] - np.maximum(0, projected_index[:, None] + ALLOWANCES)
        hits = np.average(expit(-gap / 0.0015), axis=0, weights=recency)
        options[label] = {
            "weights": {symbols[k]: 0.8 / len(ids) for k in ids},
            "estimated_range": float(estimated),
            "smoothed_risk_hit_by_allowance_bp": dict(
                zip(allowance_keys, map(float, hits), strict=True)
            ),
            "selector_score_by_allowance_bp": dict(
                zip(allowance_keys, map(float, hits - estimated), strict=True)
            ),
        }
    recommended = {a: labels[k] for a, k in zip(allowance_keys, choices["scaled"], strict=True)}
    for key, selection in recommended.items():
        winner = max(
            labels, key=lambda label: options[label]["selector_score_by_allowance_bp"][key]
        )
        if winner != selection:
            raise ValueError("Reconstructed scenario scores disagree with frozen selector")
    return {"options": options, "recommended_by_allowance_bp": recommended}


def main():
    lock_path = OUT / "lock.json"
    lock = json.loads(lock_path.read_bytes())
    source = ROOT / "scripts/study_risk80_menu_coverage.py"
    if (
        lock["script_sha256"] != hashlib.sha256(source.read_bytes()).hexdigest()
        or lock["selector"] != "scaled"
    ):
        raise ValueError("Development selection differs from the frozen protocol")
    dates, symbols, prices, _, ranges, har = load_inputs()
    mask = [i for i, d in enumerate(dates) if (d.year, d.month) == (2026, 10)]
    if len(mask) != 22:
        raise ValueError("Incomplete October session list")

    def packet(i, p, r, h):
        return premarket_packet(
            symbols, r[i - 121 : i], p[i - 61 : i, :-1], h[i], tuple(lock["layout"])
        )

    result, counts = {}, {}
    for i in mask:
        day = str(dates[i])
        baseline = packet(i, prices, ranges, har)
        poison_prices, poison_ranges, poison_har = (
            a.copy(order="K") for a in (prices, ranges, har)
        )
        poison_prices[i:] = 0.25
        poison_ranges[i:] = 7
        poison_har[i + 1 :] = 20
        if baseline != packet(i, poison_prices, poison_ranges, poison_har):
            raise ValueError(f"{day} outbound packet changed under future data perturbation")
        result[day] = baseline
        counts[day] = len(baseline["options"])
    target = OUT / "october_premarket_packets.json"
    atomic_json(target, result, indent=2)
    receipt = {
        "source_lock_sha256": hashlib.sha256(lock_path.read_bytes()).hexdigest(),
        "packets_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "all_22_invariant_under_perturbation": True,
        "changes": (
            "All prices and realized stock/index ranges from t onward and all HAR "
            "forecasts after t overwritten. Published HAR for the current decision retained."
        ),
        "fields": [
            (
                "options: weights, estimated_range, smoothed_risk_hit_by_allowance_bp, "
                "selector_score_by_allowance_bp"
            ),
            "recommended_by_allowance_bp",
        ],
        "units": (
            "Fractions of NAV for weights and estimated range. Keys are signed integer "
            "basis points. Smoothed historical scenario hit fractions are not calibrated "
            "probabilities."
        ),
        "menu_sizes": counts,
    }
    atomic_json(OUT / "october_packets_audit.json", receipt, indent=2)
    print(target, receipt["packets_sha256"], len(result))


if __name__ == "__main__":
    main()
