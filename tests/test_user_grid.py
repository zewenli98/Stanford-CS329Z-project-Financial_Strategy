from financial_strategy.portfolio.simulate import default_user_targets
from scripts.run_llm_portfolio_days import user_grid


def test_ten_cautious_and_forty_aggressive_users_with_matching_signs() -> None:
    users = user_grid()
    assert len(users) == 50
    assert [u["user"] for u in users] == list(range(1, 51))
    cautious = [u for u in users if u["group"] == "cautious"]
    aggressive = [u for u in users if u["group"] == "aggressive"]
    assert len(cautious) == 10 and len(aggressive) == 40
    assert all(u["excess_return"] < 0 and u["extra_volatility"] < 0 for u in cautious)
    assert all(u["excess_return"] > 0 and u["extra_volatility"] > 0 for u in aggressive)
    assert len({(u["excess_return"], u["extra_volatility"]) for u in users}) == 50


def test_weekly_users_all_ask_for_a_positive_return() -> None:
    assert all(ret > 0 for ret, _ in default_user_targets(30))
