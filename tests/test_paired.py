import pytest

from financial_strategy.portfolio.paired import comparison, paired_contrast


def _row(strategy, session, user, both, risk=0.01):
    return {
        "strategy": strategy,
        "session": session,
        "starting_portfolio_id": 1,
        "user": user,
        "risk_spread": risk,
        "both_hit": both,
        "return_hit": both,
        "volatility_hit": True,
        "cash_weight": 0.0,
        "turnover_one_way": 0.0,
    }


def test_contrasts_are_reported_only_for_arms_that_ran() -> None:
    rows = []
    for session in ("2026-09-01", "2026-09-02", "2026-09-03"):
        for user in (1, 2):
            rows.append(_row("llm_with_range", session, user, True))
            rows.append(_row("llm_history_only", session, user, user == 1))
            rows.append(_row("llm_history_repeat", session, user, user == 1))
    out = comparison(rows)
    assert set(out["contrasts"]) == {"research_vs_history", "history_repeat_vs_history"}
    main = out["contrasts"]["research_vs_history"]
    assert main["both_hit"]["delta"] == pytest.approx(0.5)
    assert main["both_hit"]["ci95"] == [pytest.approx(0.5), pytest.approx(0.5)]
    assert main["first_session_joint_delta"] == pytest.approx(0.5)
    assert out["paired_joint_hit_delta"] == pytest.approx(0.5)
    assert out["contrasts"]["history_repeat_vs_history"]["both_hit"]["delta"] == 0


def test_interval_resamples_sessions_not_accounts() -> None:
    signal, control = {}, {}
    # One good day and one bad day: many accounts per day must not shrink the interval.
    for session, value in (("d1", True), ("d2", False)):
        for user in range(200):
            key = (session, 1, user)
            signal[key] = _row("b", session, user, value)
            control[key] = _row("a", session, user, not value)
    result = paired_contrast(signal, control, draws=500, seed=1)
    assert result["both_hit"]["delta"] == pytest.approx(0.0)
    low, high = result["both_hit"]["ci95"]
    assert low == pytest.approx(-1.0) and high == pytest.approx(1.0)


def test_single_session_has_no_interval_and_mismatched_pairs_fail() -> None:
    a = {("d1", 1, 1): _row("b", "d1", 1, True)}
    assert paired_contrast(a, a)["both_hit"]["ci95"] is None
    with pytest.raises(ValueError, match="Incomplete"):
        paired_contrast(a, {})
    with pytest.raises(ValueError, match="Duplicate"):
        comparison([_row("cash", "d1", 1, True), _row("cash", "d1", 1, False)])


def test_goal_gaps_are_summarized_and_paired() -> None:
    rows = []
    for session in ("d1", "d2"):
        for user in (1, 2):
            a = _row("llm_history_only", session, user, False)
            b = _row("llm_with_range", session, user, True)
            a.update(return_gap=-0.002, range_gap=-0.001)
            b.update(return_gap=0.001, range_gap=0.003)
            rows += [a, b]
    out = comparison(rows)
    history = out["strategies"]["llm_history_only"]
    assert history["mean_return_gap"] == pytest.approx(-0.002)
    assert history["mean_return_gap_shortfall_when_missed"] == pytest.approx(0.002)
    assert out["strategies"]["llm_with_range"]["mean_range_gap_shortfall_when_missed"] == 0
    main = out["contrasts"]["research_vs_history"]
    assert main["return_gap"]["delta"] == pytest.approx(0.003)
    assert main["range_gap"]["delta"] == pytest.approx(0.004)


def test_headline_puts_user_goals_first() -> None:
    from financial_strategy.portfolio.paired import headline

    rows = []
    for session in ("d1", "d2"):
        a = _row("llm_history_only", session, 1, False)
        b = _row("llm_with_range", session, 1, True)
        a.update(return_gap=-0.001, range_gap=0.0)
        b.update(return_gap=0.002, range_gap=0.001)
        rows += [a, b]
    out = headline(comparison(rows), {"forecast_mae": 0.01})
    assert list(out) == ["user_goals", "forecast_vs_no_forecast", "intermediate_forecast_accuracy"]
    assert out["user_goals"]["llm_with_range"]["joint_hit_rate"] == 1
    assert out["forecast_vs_no_forecast"]["both_hit"]["delta"] == 1


def test_results_are_split_by_user_group() -> None:
    from financial_strategy.portfolio.paired import headline

    rows = []
    for session in ("d1", "d2"):
        for user, group in ((1, "cautious"), (2, "aggressive")):
            a = _row("llm_history_only", session, user, False)
            b = _row("llm_with_range", session, user, group == "cautious")
            for row in (a, b):
                row["user_group"] = group
            rows += [a, b]
    out = comparison(rows)
    assert out["strategies_by_user_group"]["cautious"]["llm_with_range"]["joint_hit_rate"] == 1
    assert out["contrasts"]["research_vs_history"]["joint_delta_by_user_group"] == {
        "aggressive": 0,
        "cautious": 1,
    }
    assert set(headline(out)["user_goals_by_group"]) == {"aggressive", "cautious"}
