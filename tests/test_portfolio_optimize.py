"""Cardinality-constrained allocation against a return target and a volatility target."""

import json
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from typer.testing import CliRunner

from financial_strategy.cli import app
from financial_strategy.portfolio.estimates import ledoit_wolf_covariance, scale_estimates
from financial_strategy.portfolio.market import build_return_panel, closes_from_yahoo, load_symbols
from financial_strategy.portfolio.optimize import (
    BenchmarkSet,
    PortfolioRequest,
    _mean_variance_weights,
    _min_variance_weights,
    apply_share_orders,
    best_cash_fraction,
    optimize_from_estimates,
    sigma_multiples,
    tracking_variance,
)
from financial_strategy.portfolio.service import allocate_portfolio, walk_forward
from financial_strategy.portfolio.simulate import evaluate_index_days

runner = CliRunner()


def request(**overrides) -> PortfolioRequest:
    values = {
        "capital": 20_000.0,
        "target_return": 0.05,
        "target_volatility": 0.10,
        "max_names": 5,
        "cash_rate": 0.0,
    }
    values.update(overrides)
    return PortfolioRequest(**values)


def test_cash_mix_that_hits_both_targets_is_one_quarter_invested() -> None:
    # 20% return and 40% volatility, scaled by 0.25, lands on 5% and 10%.
    fraction = best_cash_fraction(0.20, 0.40, 0.0, 0.05, 0.10)
    assert fraction == pytest.approx(0.25)


def test_exact_single_name_keeps_the_rest_of_the_budget_in_cash() -> None:
    mean = np.array([0.20, -0.50, 0.0])
    covariance = np.diag([0.16, 0.64, 0.25])
    allocation = optimize_from_estimates(mean, covariance, ["GOOD", "BAD", "MID"], request())

    assert [item.symbol for item in allocation.holdings] == ["GOOD"]
    assert allocation.holdings[0].weight == pytest.approx(0.25)
    assert allocation.holdings[0].dollars == pytest.approx(5_000)
    assert allocation.cash_dollars == pytest.approx(15_000)
    assert allocation.expected_return == pytest.approx(0.05)
    assert allocation.expected_volatility == pytest.approx(0.10)
    assert allocation.targets_met
    assert len(allocation.holdings) <= 5


def test_two_uncorrelated_names_beat_either_name_alone() -> None:
    mean = np.array([0.20, 0.20])
    covariance = np.diag([0.16, 0.16])
    allocation = optimize_from_estimates(
        mean,
        covariance,
        ["AAA", "BBB"],
        request(target_return=0.07, target_volatility=0.10),
    )

    assert {item.symbol for item in allocation.holdings} == {"AAA", "BBB"}
    assert allocation.targets_met
    assert allocation.expected_return == pytest.approx(0.07, abs=0.002)
    assert allocation.expected_volatility == pytest.approx(0.10, abs=0.002)
    alone = optimize_from_estimates(
        mean[:1],
        covariance[:1, :1],
        ["AAA"],
        request(target_return=0.07, target_volatility=0.10),
    )
    pair_loss = allocation.return_gap**2 + allocation.volatility_gap**2
    alone_loss = alone.return_gap**2 + alone.volatility_gap**2
    assert pair_loss < alone_loss


def test_never_holds_more_names_than_requested_or_spends_more_than_capital() -> None:
    mean = np.linspace(0.04, 0.16, 6)
    covariance = np.diag(np.linspace(0.04, 0.09, 6))
    allocation = optimize_from_estimates(
        mean,
        covariance,
        [f"S{i}" for i in range(6)],
        request(max_names=2),
    )

    assert len(allocation.holdings) <= 2
    assert all(item.weight >= 0 and item.dollars > 0 for item in allocation.holdings)
    invested = sum(item.dollars for item in allocation.holdings)
    assert invested + allocation.cash_dollars == pytest.approx(20_000)
    assert allocation.cash_dollars >= 0


def test_all_cash_when_both_targets_are_the_cash_rate_and_zero_risk() -> None:
    allocation = optimize_from_estimates(
        np.array([0.20, 0.10]),
        np.diag([0.04, 0.09]),
        ["AAA", "BBB"],
        request(target_return=0.0, target_volatility=0.0),
    )
    assert allocation.holdings == ()
    assert allocation.cash_dollars == pytest.approx(20_000)
    assert allocation.expected_volatility == 0
    assert allocation.targets_met


def test_volatility_above_every_stock_cannot_be_reached_without_leverage() -> None:
    allocation = optimize_from_estimates(
        np.array([0.05]),
        np.array([[0.01]]),
        ["AAA"],
        request(target_return=0.05, target_volatility=0.50),
    )
    assert allocation.expected_volatility == pytest.approx(0.10)
    assert allocation.cash_weight == pytest.approx(0.0, abs=1e-6)
    assert not allocation.targets_met
    assert any("does not borrow" in note for note in allocation.notes)


def test_shortlist_search_still_respects_the_name_cap_and_the_budget() -> None:
    count = 20
    mean = np.linspace(0.02, 0.20, count)
    mean[7] = 0.20
    covariance = np.diag(np.full(count, 0.09))
    covariance[7, 7] = 0.16
    allocation = optimize_from_estimates(
        mean,
        covariance,
        [f"S{i:02d}" for i in range(count)],
        request(shortlist_size=6),
    )
    assert allocation.exhaustive is False
    assert len(allocation.holdings) <= 5
    invested = sum(item.dollars for item in allocation.holdings)
    assert invested + allocation.cash_dollars == pytest.approx(20_000)
    assert "S07" in {item.symbol for item in allocation.holdings}


def test_minimum_variance_and_mean_variance_weights_match_the_two_asset_solution() -> None:
    covariance = np.diag([0.04, 0.04])
    assert _min_variance_weights(covariance) == pytest.approx([0.5, 0.5])
    cautious = _mean_variance_weights(np.array([0.10, 0.0]), covariance, 1000)
    aggressive = _mean_variance_weights(np.array([0.10, 0.0]), covariance, 0.01)
    assert cautious == pytest.approx([0.50125, 0.49875], abs=1e-6)
    assert aggressive == pytest.approx([1.0, 0.0])


def test_whole_shares_leave_the_unspent_dollars_in_cash() -> None:
    allocation = optimize_from_estimates(
        np.array([0.20]),
        np.array([[0.16]]),
        ["GOOD"],
        request(),
    )
    tradable = apply_share_orders(
        allocation,
        np.array([0.20]),
        np.array([[0.16]]),
        ["GOOD"],
        {"GOOD": 180.0},
        request(),
    )
    assert tradable.orders is not None
    assert tradable.orders[0].shares == 27  # floor(5000 / 180)
    assert tradable.orders[0].dollars == pytest.approx(27 * 180)
    assert tradable.order_cash_dollars == pytest.approx(20_000 - 27 * 180)
    assert tradable.orders[0].dollars + tradable.order_cash_dollars == pytest.approx(20_000)


def test_share_that_costs_more_than_its_allocation_stays_in_cash() -> None:
    allocation = optimize_from_estimates(
        np.array([0.20]),
        np.array([[0.16]]),
        ["RICH"],
        request(),
    )
    tradable = apply_share_orders(
        allocation,
        np.array([0.20]),
        np.array([[0.16]]),
        ["RICH"],
        {"RICH": 12_000.0},
        request(),
    )
    assert tradable.orders == ()
    assert tradable.order_cash_dollars == pytest.approx(20_000)
    assert any("RICH" in note for note in tradable.notes)


def test_ledoit_wolf_shrinkage_is_bounded_and_positive_semidefinite() -> None:
    rng = np.random.default_rng(7)
    centered = rng.normal(0, 0.01, size=(40, 5))
    covariance, intensity = ledoit_wolf_covariance(centered)
    assert 0 <= intensity <= 1
    assert np.linalg.eigvalsh(covariance).min() >= -1e-10


def test_noisy_means_shrink_toward_the_cross_section() -> None:
    rng = np.random.default_rng(4)
    returns = np.zeros((30, 3))
    returns[:, 0] = 0.001
    returns[:, 1] = 0.0
    returns[:, 2] = rng.normal(0.02, 0.05, size=30)
    raw = scale_estimates(returns, shrink_means=False, shrink_covariance=False)
    shrunk = scale_estimates(returns, shrink_means=True, shrink_covariance=False)
    center = float(np.mean(raw.mean))
    assert abs(shrunk.mean[2] - center) < abs(raw.mean[2] - center)
    assert shrunk.mean_weight_on_sample < 1


def test_vol_match_without_cash_reports_the_return_shortfall() -> None:
    allocation = optimize_from_estimates(
        np.array([0.006, 0.006]),
        np.diag([0.01, 0.01]),
        ["AAA", "BBB"],
        request(target_return=0.05, target_volatility=0.10),
    )
    assert allocation.cash_weight == pytest.approx(0.0, abs=0.02)
    assert allocation.expected_volatility == pytest.approx(0.10, abs=0.005)
    assert allocation.return_gap < -0.03
    assert any("expected return of these stocks is still" in note for note in allocation.notes)


def test_constant_daily_return_scales_to_five_trading_days() -> None:
    returns = np.full((40, 1), 0.001)
    estimates = scale_estimates(returns, shrink_means=False, shrink_covariance=False)
    assert estimates.trading_days == 5
    assert estimates.mean[0] == pytest.approx(0.005)
    assert estimates.covariance[0, 0] == pytest.approx(0.0)


def test_price_window_drops_incomplete_symbols_and_ignores_later_sessions() -> None:
    sessions = [date(2024, 1, 1) + timedelta(days=offset) for offset in range(40)]
    rows = []
    for index, session in enumerate(sessions):
        rows.append({"session": session, "symbol": "AAA", "close": 100 * (1.001**index)})
        rows.append({"session": session, "symbol": "BBB", "close": 50 * (1.0004**index)})
        if index < len(sessions) - 1:
            rows.append({"session": session, "symbol": "CCC", "close": 80 * (1.0002**index)})
    prices = pl.DataFrame(rows)
    panel = build_return_panel(prices, as_of=sessions[-1], lookback=20, min_observations=10)
    assert panel.symbols == ["AAA", "BBB"]
    assert panel.dropped["CCC"] == "INCOMPLETE_WINDOW"
    assert panel.as_of == sessions[-1]
    assert len(panel.returns) == 20

    early = allocate_portfolio(
        prices.filter(pl.col("session") <= sessions[25]),
        request(lookback=15, min_observations=10, shrink_means=False, shrink_covariance=False),
        as_of=sessions[25],
    )
    later_prices = pl.concat(
        [
            prices,
            pl.DataFrame(
                {
                    "session": [sessions[25] + timedelta(days=1)] * 2,
                    "symbol": ["AAA", "BBB"],
                    "close": [1.0, 1.0],
                }
            ),
        ]
    )
    repeated = allocate_portfolio(
        later_prices,
        request(lookback=15, min_observations=10, shrink_means=False, shrink_covariance=False),
        as_of=sessions[25],
    )
    assert repeated.as_of == early.as_of
    assert repeated.expected_return == pytest.approx(early.expected_return)
    assert [item.symbol for item in repeated.holdings] == [item.symbol for item in early.holdings]
    assert [item.dollars for item in repeated.holdings] == pytest.approx(
        [item.dollars for item in early.holdings]
    )


def test_walk_forward_changes_the_book_only_with_prices_known_that_day() -> None:
    sessions = [date(2024, 1, 1) + timedelta(days=offset) for offset in range(36)]
    rows = []
    for index, session in enumerate(sessions):
        rows.append({"session": session, "symbol": "AAA", "close": 100 * (1.001**index)})
        shock = 1.02 if index >= 30 else 1.0002
        previous = 40 if index == 0 else None
        rows.append({"session": session, "symbol": "BBB", "close": 40 * (shock**index)})
        del previous
    prices = pl.DataFrame(rows)
    books = walk_forward(
        prices,
        request(lookback=12, min_observations=8, shrink_means=False, shrink_covariance=False),
        start=sessions[20],
        end=sessions[28],
    )
    assert books
    assert all(date.fromisoformat(book["as_of"]) <= sessions[28] for book in books)
    assert books[0]["trades"]
    assert {trade["side"] for trade in books[0]["trades"]} == {"buy"}
    assert [book["as_of"] for book in books] == sorted(book["as_of"] for book in books)


def test_rejects_a_covariance_that_is_not_positive_semidefinite() -> None:
    with pytest.raises(ValueError, match="positive semidefinite"):
        optimize_from_estimates(
            np.array([0.1, 0.1]),
            np.array([[0.04, 0.2], [0.2, 0.04]]),
            ["AAA", "BBB"],
            request(),
        )


def test_allocate_command_prints_a_budget_that_sums_to_the_capital(tmp_path) -> None:
    path = tmp_path / "prices.csv"
    lines = ["session,symbol,close"]
    for index in range(70):
        session = (date(2024, 1, 2) + timedelta(days=index)).isoformat()
        lines.append(f"{session},AAA,{100 * (1.001**index)}")
        lines.append(f"{session},BBB,{50 * (1.0005**index)}")
        lines.append(f"{session},CCC,{80 * (0.999**index)}")
    path.write_text("\n".join(lines) + "\n")
    output = tmp_path / "allocation.json"

    result = runner.invoke(
        app,
        [
            "allocate",
            "--prices",
            str(path),
            "--symbols",
            "AAA,BBB",
            "--capital",
            "20000",
            "--target-return",
            "0.002",
            "--target-volatility",
            "0",
            "--benchmark",
            "none",
            "--max-names",
            "5",
            "--min-observations",
            "20",
            "--output",
            str(output),
        ],
    )

    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    holdings = payload["model"]["holdings"]
    assert [item["symbol"] for item in holdings] == ["AAA"]
    assert payload["model"]["expected_return"] == pytest.approx(0.002, abs=0.0005)
    spent = sum(item["dollars"] for item in holdings) + payload["model"]["cash"]["dollars"]
    assert spent == pytest.approx(20_000)
    orders = payload["orders"]["holdings"]
    order_spent = sum(item["dollars"] for item in orders) + payload["orders"]["cash_dollars"]
    assert order_spent == pytest.approx(20_000)
    assert orders[0]["shares"] >= 1
    assert json.loads(output.read_text())["capital"] == 20_000
    assert "CCC" not in {item["symbol"] for item in holdings}


def test_yahoo_parser_reads_a_multi_ticker_close_panel() -> None:
    pandas = pytest.importorskip("pandas")
    index = pandas.to_datetime(["2024-01-02", "2024-01-03"])
    columns = pandas.MultiIndex.from_product([["AAA", "BBB"], ["Open", "Close"]])
    frame = pandas.DataFrame(
        [[1.0, 10.0, 2.0, 20.0], [1.5, 11.0, 2.5, 21.0]],
        index=index,
        columns=columns,
    )
    parsed = closes_from_yahoo(frame, ["AAA", "BBB"])
    aaa = parsed.filter(pl.col("symbol") == "AAA").sort("session")
    assert aaa.get_column("close").to_list() == [10.0, 11.0]


def test_negative_volatility_spread_tightens_the_index_cap() -> None:
    benchmarks = BenchmarkSet(
        names=("Nasdaq",),
        mean=np.array([0.01]),
        variance=np.array([0.04]),
        covariance_with_stocks=np.zeros((1, 2)),
    )
    allocation = optimize_from_estimates(
        np.array([0.02, 0.08]),
        np.diag([0.0025, 0.04]),
        ["CALM", "WILD"],
        request(benchmark="nasdaq", target_return=0.0, target_volatility=-0.10),
        benchmarks,
    )
    assert allocation.expected_volatility <= 0.101
    assert allocation.expected_return >= 0.009
    with pytest.raises(ValueError):
        request(target_volatility=-0.01).validate()


def test_cash_is_one_index_sigma_and_a_clone_is_zero() -> None:
    covariance = np.array([[0.04]])
    benchmarks = BenchmarkSet(
        names=("S&P 500", "Nasdaq"),
        mean=np.array([0.01, 0.01]),
        variance=np.array([0.04, 0.04]),
        covariance_with_stocks=np.array([[0.04], [0.04]]),
    )
    cash = sigma_multiples(np.zeros(1), covariance, benchmarks)
    clone = sigma_multiples(np.array([1.0]), covariance, benchmarks)
    assert [value for _name, value in cash] == pytest.approx([1.0, 1.0])
    assert [value for _name, value in clone] == pytest.approx([0.0, 0.0])
    assert tracking_variance(np.zeros(1), covariance, 0.04, np.array([0.04])) == pytest.approx(0.04)


def test_excess_target_keeps_the_stock_that_matches_the_index_spread() -> None:
    # Nasdaq is 1% return and 20% vol. The user wants at least 2% more return and no extra vol.
    # RICH clears that return at the same vol. WILD's return is higher, but its vol is over the cap.
    benchmarks = BenchmarkSet(
        names=("Nasdaq",),
        mean=np.array([0.01]),
        variance=np.array([0.04]),
        covariance_with_stocks=np.zeros((1, 3)),
    )
    allocation = optimize_from_estimates(
        np.array([0.03, 0.06, 0.10]),
        np.diag([0.04, 0.04, 0.16]),
        ["STEADY", "RICH", "WILD"],
        request(target_return=0.02, target_volatility=0.0, tolerance=0.001),
        benchmarks,
    )
    assert {holding.symbol for holding in allocation.holdings} == {"RICH", "WILD"}
    assert allocation.benchmark == "Nasdaq"
    assert allocation.expected_return > 0.06
    assert allocation.expected_volatility <= 0.201
    assert allocation.targets_met


def test_recent_days_count_when_the_excess_over_nasdaq_clears_the_daily_target() -> None:
    sessions = [date(2026, 1, 1) + timedelta(days=index) for index in range(40)]
    rows = []
    level = {"STEADY": 100.0, "^IXIC": 100.0}
    rng = np.random.default_rng(0)
    for session in sessions:
        shock = float(rng.normal(0.0004, 0.01))
        moves = {"^IXIC": shock, "STEADY": shock + 0.001}
        for symbol, move in moves.items():
            level[symbol] = max(level[symbol] * (1.0 + move), 1.0)
            rows.append({"session": session, "symbol": symbol, "close": level[symbol]})
    report = evaluate_index_days(
        pl.DataFrame(rows),
        request(
            benchmark="nasdaq",
            target_return=0.005,
            target_volatility=0.0,
            lookback=20,
            min_observations=10,
            shrink_means=False,
            shrink_covariance=False,
        ),
        days=3,
    )
    assert report["benchmark"] == "Nasdaq"
    assert report["results"][0]["holdings"] == ["STEADY"]
    assert report["accurate_days"] == 3
    assert report["accuracy"] == 1.0


def test_symbol_file_ignores_comments_and_duplicates(tmp_path) -> None:
    path = tmp_path / "universe.txt"
    path.write_text("# comment\n\naapl\nMSFT\nAAPL\n")
    assert load_symbols(path) == ["AAPL", "MSFT"]
