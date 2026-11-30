"""Deterministic paired moving-block bootstrap over chronological sessions."""

from __future__ import annotations

import math
import random


def paired_moving_block_bootstrap(
    challenger: dict[str, float | None],
    baseline: dict[str, float | None],
    *,
    seed: int = 329,
    samples: int = 2_000,
    block_sizes: list[int] | tuple[int, ...] = (5, 10, 20),
    confidence: float = 0.95,
) -> dict:
    """Return challenger-minus-baseline inference on paired dated observations."""

    sessions = sorted(challenger.keys() & baseline.keys())
    pairs = [
        (session, challenger[session], baseline[session])
        for session in sessions
        if challenger[session] is not None and baseline[session] is not None
    ]
    deltas = [float(left) - float(right) for _, left, right in pairs]
    if not deltas:
        return {
            "paired_session_count": 0,
            "nonzero_session_count": 0,
            "positive_session_count": 0,
            "negative_session_count": 0,
            "mean_delta": None,
            "bootstrap_se": None,
            "confidence_interval": None,
            "one_sided_p_value": None,
            "two_sided_p_value": None,
            "statistically_significant_positive": False,
            "effective_block": None,
            "block_sensitivity": {},
        }
    nonzero_count = sum(abs(value) > 1e-12 for value in deltas)
    positive_count = sum(value > 1e-12 for value in deltas)
    negative_count = sum(value < -1e-12 for value in deltas)
    mean_delta = sum(deltas) / len(deltas)

    sensitivity = {}
    stats_by_block = {}
    for block in block_sizes:
        effective = min(int(block), len(deltas))
        rng = random.Random(f"{seed}:{block}:{len(deltas)}")
        means = []
        for _ in range(samples):
            sampled: list[float] = []
            while len(sampled) < len(deltas):
                start = rng.randrange(len(deltas))
                sampled.extend(
                    deltas[(start + offset) % len(deltas)] for offset in range(effective)
                )
            means.append(sum(sampled[: len(deltas)]) / len(deltas))
        means.sort()
        alpha = (1 - confidence) / 2
        lower = means[max(0, math.floor(alpha * (samples - 1)))]
        upper = means[min(samples - 1, math.ceil((1 - alpha) * (samples - 1)))]
        boot_mean = sum(means) / len(means)
        boot_se = math.sqrt(sum((m - boot_mean) ** 2 for m in means) / len(means))
        if nonzero_count == 0:
            one_sided_p = 1.0
            two_sided_p = 1.0
        else:
            nonpositive = sum(m <= 0.0 for m in means)
            nonnegative = sum(m >= 0.0 for m in means)
            one_sided_p = (nonpositive + 1) / (samples + 1)
            two_sided_p = min(
                1.0,
                2.0 * min((nonpositive + 1) / (samples + 1), (nonnegative + 1) / (samples + 1)),
            )
        sensitivity[str(block)] = {
            "effective_block": effective,
            "confidence_interval": [lower, upper],
        }
        stats_by_block[str(block)] = (boot_se, one_sided_p, two_sided_p)
    requested = list(block_sizes)
    selected = str(requested[len(requested) // 2])
    ci = sensitivity[selected]["confidence_interval"]
    boot_se, one_sided_p, two_sided_p = stats_by_block[selected]
    return {
        "paired_session_count": len(deltas),
        "nonzero_session_count": nonzero_count,
        "positive_session_count": positive_count,
        "negative_session_count": negative_count,
        "mean_delta": mean_delta,
        "bootstrap_se": boot_se,
        "confidence_interval": ci,
        "one_sided_p_value": one_sided_p,
        "two_sided_p_value": two_sided_p,
        "statistically_significant_positive": bool(
            nonzero_count > 0 and mean_delta > 0.0 and ci[0] > 0.0
        ),
        "effective_block": sensitivity[selected]["effective_block"],
        "block_sensitivity": sensitivity,
    }
