"""Small portfolio and inference checks that need only synthetic data."""

from pathlib import Path

import numpy as np

PANEL = Path(__file__).resolve().parent


def test_allocators_agree_with_scalar_replay(monkeypatch):
    monkeypatch.syspath_prepend(str(PANEL / "e2"))
    from engine import targets
    from validate_fda import select

    # A tie in range, a high-beta stock, an unavailable range and an ineligible stock.
    ranges = np.array([[0.02, 0.02, 0.065, np.nan, 0.005]])
    betas = np.array([[0.3, 0.6, 4.0, 1.0, 2.0]])
    eligible = np.array([[True, True, True, True, False]])
    caps = np.array([[0.0, 0.018, 0.04, 0.08]])
    for method in ("FDA_low", "FDA_beta"):
        for fixed_cash in (True, False):
            books = targets(method, ranges, betas, ranges, eligible, caps, 3, 1, fixed_cash)[0]
            for weights, cap in zip(books, caps[0], strict=True):
                scalar = select(method, ranges[0], betas[0], eligible[0], cap, fixed_cash, 3)
                expected = [scalar.get(stock, 0) for stock in range(ranges.shape[1])]
                np.testing.assert_allclose(weights, expected, atol=1e-12)
                assert weights.max() <= 0.4 + 1e-12
                if fixed_cash:
                    np.testing.assert_allclose(weights.sum(), 0.8)
                else:
                    assert np.nansum(weights * ranges[0]) <= cap + 1e-12


def test_joint_goal_effect_uses_percentage_points_and_day_pairs(monkeypatch):
    monkeypatch.syspath_prepend(str(PANEL / "e1"))
    from analyze import holm, span

    # Two dates have B-A joint hit differences of 0 and 0.2.
    resamples = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    estimate = span(np.array([0.0, 0.2]), resamples)
    assert estimate["delta_pp"] == 10
    np.testing.assert_allclose([estimate["lo_pp"], estimate["hi_pp"]], [0.75, 19.25])
    np.testing.assert_allclose(holm([0.03, 0.01, 0.04]), [0.06, 0.03, 0.06])


def test_qlike_rewards_an_exact_range_forecast():
    from research.model_panel_october.e4.score import qlike

    observed = np.array([0.01, 0.03])
    np.testing.assert_allclose(qlike(observed, observed), 0, atol=1e-12)
    assert (qlike(observed, observed * 1.5) > 0).all()
