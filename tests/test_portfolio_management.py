from types import SimpleNamespace

import numpy as np
import pytest

import footix.strategy.portfolio_management as portfolio_management
from footix.strategy.bets import Bet
from footix.strategy.kelly_strategies import kelly_strategy
from footix.strategy.portfolio_management import PortfolioScenarios, optimise_portfolio


def _scenarios(
    bets: list[Bet], win_prob: list[float], rng: np.random.Generator
) -> PortfolioScenarios:
    """Independent Bernoulli scenarios matching each bet's odds/probability."""
    n = 10_000
    won = rng.random((n, len(bets))) < np.asarray(win_prob)
    odds = np.array([bet.odds for bet in bets], dtype=float)
    returns = odds[None, :] * won - 1.0
    keys = tuple((bet.match_id, bet.market) for bet in bets)
    return PortfolioScenarios(returns=returns, bet_keys=keys)


def test_optimise_portfolio_handles_empty_input() -> None:
    scenarios = PortfolioScenarios(np.empty((0, 0)), ())
    assert optimise_portfolio([], bankroll=100.0, scenarios=scenarios) == []


def test_optimise_portfolio_respects_rounded_bankroll_cap() -> None:
    bets = [Bet("m1", "H", 2.2, 0.55), Bet("m2", "H", 2.1, 0.54)]
    scenarios = _scenarios(bets, [0.55, 0.54], np.random.default_rng(0))
    result = optimise_portfolio(
        bets,
        bankroll=100.0,
        scenarios=scenarios,
        max_fraction=0.30,
        iters=200,
        verbose=False,
    )

    assert sum(bet.stake for bet in result) <= 30.0


def test_optimise_portfolio_rejects_misaligned_scenarios() -> None:
    bets = [Bet("m1", "H", 2.2, 0.55), Bet("m2", "H", 2.1, 0.54)]
    scenarios = _scenarios(bets, [0.55, 0.54], np.random.default_rng(1))
    scenarios = PortfolioScenarios(scenarios.returns, (("m1", "H"), ("m3", "A")))

    with pytest.raises(ValueError, match="bet_keys"):
        optimise_portfolio(bets, bankroll=100.0, scenarios=scenarios)


def test_optimise_portfolio_rejects_non_finite_returns() -> None:
    bets = [Bet("m1", "H", 2.2, 0.55)]
    scenarios = PortfolioScenarios(np.full((100, 1), np.nan), (("m1", "H"),))

    with pytest.raises(ValueError, match="finite"):
        optimise_portfolio(bets, bankroll=100.0, scenarios=scenarios)


def test_optimise_portfolio_rejects_max_fraction_at_one() -> None:
    bets = [Bet("m1", "H", 2.2, 0.55)]
    scenarios = _scenarios(bets, [0.55], np.random.default_rng(2))

    with pytest.raises(ValueError, match="max_fraction"):
        optimise_portfolio(bets, bankroll=100.0, scenarios=scenarios, max_fraction=1.0)


def test_kelly_tilts_toward_lower_variance_bet() -> None:
    # Same mean edge (~+0.5), very different variance.
    high_var = Bet("m1", "H", 3.0, 0.5)
    low_var = Bet("m2", "H", 1.6667, 0.9)
    scenarios = _scenarios([high_var, low_var], [0.5, 0.9], np.random.default_rng(3))

    result = optimise_portfolio(
        [high_var, low_var],
        bankroll=100.0,
        scenarios=scenarios,
        max_fraction=0.30,
        iters=500,
        verbose=False,
    )

    assert result[1].stake > result[0].stake


def test_optimise_portfolio_deterministic_given_scenarios() -> None:
    bets = [Bet("m1", "H", 2.2, 0.55), Bet("m2", "H", 2.1, 0.54)]
    scenarios = _scenarios(bets, [0.55, 0.54], np.random.default_rng(5))

    def run() -> list[float]:
        fresh = [Bet("m1", "H", 2.2, 0.55), Bet("m2", "H", 2.1, 0.54)]
        optimise_portfolio(fresh, bankroll=100.0, scenarios=scenarios, iters=100)
        return [bet.stake for bet in fresh]

    assert run() == run()


def test_kelly_strategy_respects_total_cap() -> None:
    bets = [Bet("m1", "H", 2.0, 0.60), Bet("m2", "H", 2.0, 0.60)]
    result = kelly_strategy(bets, bankroll=100.0, fraction_kelly=0.25, max_fraction=0.30)

    assert sum(bet.stake for bet in result) <= 30.0
    assert all(bet.stake > 0 for bet in result)


def test_optimise_portfolio_rejects_two_outcomes_winning_same_match() -> None:
    bets = [Bet("m1", "H", 2.0, 0.5), Bet("m1", "D", 4.0, 0.25)]
    # Row 0: home and draw both win — an impossible scenario.
    returns = np.array([[1.0, 3.0], [-1.0, -1.0]])
    scenarios = PortfolioScenarios(returns=returns, bet_keys=(("m1", "H"), ("m1", "D")))

    with pytest.raises(ValueError, match="one outcome"):
        optimise_portfolio(bets, bankroll=100.0, scenarios=scenarios)


def test_optimise_portfolio_accepts_one_outcome_per_match() -> None:
    bets = [Bet("m1", "H", 2.0, 0.5), Bet("m1", "D", 4.0, 0.25)]
    # H wins, D wins, then A realized (both lose): all legitimate.
    returns = np.array([[1.0, -1.0], [-1.0, 3.0], [-1.0, -1.0]])
    scenarios = PortfolioScenarios(returns=returns, bet_keys=(("m1", "H"), ("m1", "D")))

    optimise_portfolio(bets, bankroll=100.0, scenarios=scenarios, iters=10)  # no raise


def test_optimise_portfolio_accepts_duplicate_market_columns() -> None:
    bets = [Bet("m1", "H", 2.0, 0.5), Bet("m1", "H", 2.1, 0.5), Bet("m1", "D", 4.0, 0.25)]
    # Same outcome at two bookmakers wins together; the draw loses.
    returns = np.array([[1.0, 1.1, -1.0], [-1.0, -1.0, -1.0]])
    scenarios = PortfolioScenarios(
        returns=returns, bet_keys=(("m1", "H"), ("m1", "H"), ("m1", "D"))
    )

    optimise_portfolio(bets, bankroll=100.0, scenarios=scenarios, iters=10)  # no raise


def test_optimise_portfolio_accepts_result_and_totals_co_winning() -> None:
    # A 3-0 home win pays both the match-result bet and the over-2.5 bet.
    bets = [Bet("m1", "H", 2.0, 0.5), Bet("m1", "O2.5", 1.9, 0.5)]
    returns = np.array([[1.0, 0.9], [-1.0, -1.0]])
    scenarios = PortfolioScenarios(returns=returns, bet_keys=(("m1", "H"), ("m1", "O2.5")))

    optimise_portfolio(bets, bankroll=100.0, scenarios=scenarios, iters=10)  # no raise


def test_optimise_portfolio_rejects_totals_double_win() -> None:
    bets = [Bet("m1", "U2.5", 2.0, 0.5), Bet("m1", "O2.5", 2.1, 0.5)]
    # Under and over 2.5 can never win in the same scenario.
    returns = np.array([[1.0, 1.1], [-1.0, -1.0]])
    scenarios = PortfolioScenarios(returns=returns, bet_keys=(("m1", "U2.5"), ("m1", "O2.5")))

    with pytest.raises(ValueError, match="one outcome"):
        optimise_portfolio(bets, bankroll=100.0, scenarios=scenarios)


def test_optimise_portfolio_reports_non_finite_returns_first() -> None:
    bets = [Bet("m1", "H", 2.0, 0.5), Bet("m1", "D", 4.0, 0.25)]
    returns = np.array([[np.inf, 3.0]])
    scenarios = PortfolioScenarios(returns=returns, bet_keys=(("m1", "H"), ("m1", "D")))

    with pytest.raises(ValueError, match="finite"):
        optimise_portfolio(bets, bankroll=100.0, scenarios=scenarios)


def test_optimise_portfolio_matches_single_bet_kelly_reference() -> None:
    # Kelly fraction for odds 2.0, p=0.6: f* = (p*odds - 1) / (odds - 1) = 0.2
    # -> stake 20 on a bankroll of 100, below the 0.30 cap. Exactly 60% of
    # the scenarios win so the reference is exact, not sampled.
    bets = [Bet("m1", "H", 2.0, 0.6)]
    returns = np.where(np.arange(10_000) < 6_000, 1.0, -1.0).reshape(-1, 1)
    scenarios = PortfolioScenarios(returns=returns, bet_keys=(("m1", "H"),))

    result = optimise_portfolio(bets, bankroll=100.0, scenarios=scenarios, max_fraction=0.30)

    assert result[0].stake == 20.0


def test_optimise_portfolio_stakes_nothing_on_unfavorable_bet() -> None:
    bets = [Bet("m1", "H", 2.0, 0.45)]
    scenarios = _scenarios(bets, [0.45], np.random.default_rng(8))

    result = optimise_portfolio(bets, bankroll=100.0, scenarios=scenarios)

    assert result[0].stake == 0.0


def test_optimise_portfolio_stakes_nothing_when_cap_is_near_one() -> None:
    # 40 wins out of 100 even-money scenarios: the Kelly optimum is zero.
    # A cap near 1.0 must not lure the solver into staking almost everything.
    bets = [Bet("m1", "H", 2.0, 0.4)]
    returns = np.where(np.arange(100) < 40, 1.0, -1.0).reshape(-1, 1)
    scenarios = PortfolioScenarios(returns=returns, bet_keys=(("m1", "H"),))

    result = optimise_portfolio(bets, bankroll=100.0, scenarios=scenarios, max_fraction=0.999999)

    assert result[0].stake == 0.0


def test_optimise_portfolio_warns_when_lr_is_passed() -> None:
    bets = [Bet("m1", "H", 2.0, 0.6)]
    scenarios = _scenarios(bets, [0.6], np.random.default_rng(9))

    with pytest.warns(DeprecationWarning, match="lr"):
        optimise_portfolio(bets, bankroll=100.0, scenarios=scenarios, lr=0.01)


def test_optimise_portfolio_rejects_gpu_device() -> None:
    bets = [Bet("m1", "H", 2.0, 0.6)]
    scenarios = _scenarios(bets, [0.6], np.random.default_rng(10))

    with pytest.raises(ValueError, match="device"):
        optimise_portfolio(bets, bankroll=100.0, scenarios=scenarios, device="cuda")


def test_optimise_portfolio_raises_when_solver_diverges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bets = [Bet("m1", "H", 2.0, 0.6), Bet("m2", "H", 2.0, 0.6)]
    scenarios = _scenarios(bets, [0.6, 0.6], np.random.default_rng(11))

    def fake_minimize(*args: object, **kwargs: object) -> object:
        # success=True isolates the non-finite guard from the convergence
        # warning, which has its own test.
        return SimpleNamespace(x=np.full(2, np.nan), success=True, message="")

    monkeypatch.setattr(portfolio_management, "minimize", fake_minimize)

    with pytest.raises(RuntimeError, match="non-finite"):
        portfolio_management.optimise_portfolio(bets, bankroll=100.0, scenarios=scenarios)


def test_optimise_portfolio_warns_when_solver_does_not_converge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bets = [Bet("m1", "H", 2.2, 0.55), Bet("m2", "H", 2.1, 0.54)]
    scenarios = _scenarios(bets, [0.55, 0.54], np.random.default_rng(12))

    def fake_minimize(*args: object, **kwargs: object) -> object:
        return SimpleNamespace(
            x=np.full(2, 0.05), success=False, message="Iteration limit reached"
        )

    monkeypatch.setattr(portfolio_management, "minimize", fake_minimize)

    with pytest.warns(RuntimeWarning, match="did not converge"):
        result = portfolio_management.optimise_portfolio(bets, bankroll=100.0, scenarios=scenarios)

    assert sum(bet.stake for bet in result) == 10.0


def test_optimise_portfolio_rejects_same_line_totals_double_win() -> None:
    # Under and over the SAME line never win in the same scenario, whatever
    # the line value.
    bets = [Bet("m1", "U3.5", 2.0, 0.5), Bet("m1", "O3.5", 2.1, 0.5)]
    returns = np.array([[1.0, 1.1], [-1.0, -1.0]])
    scenarios = PortfolioScenarios(returns=returns, bet_keys=(("m1", "U3.5"), ("m1", "O3.5")))

    with pytest.raises(ValueError, match="one outcome"):
        optimise_portfolio(bets, bankroll=100.0, scenarios=scenarios)


def test_optimise_portfolio_accepts_totals_on_different_lines_co_winning() -> None:
    # A 3-goal match pays both over 2.5 and under 3.5: different lines are
    # not exclusive.
    bets = [Bet("m1", "O2.5", 1.9, 0.5), Bet("m1", "U3.5", 2.0, 0.5)]
    returns = np.array([[0.9, 1.0], [-1.0, -1.0]])
    scenarios = PortfolioScenarios(returns=returns, bet_keys=(("m1", "O2.5"), ("m1", "U3.5")))

    optimise_portfolio(bets, bankroll=100.0, scenarios=scenarios, iters=10)  # no raise
