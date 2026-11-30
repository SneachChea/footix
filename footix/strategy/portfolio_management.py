from __future__ import annotations

import itertools
import re
import warnings
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, minimize

from footix.strategy.bets import Bet


@dataclass(frozen=True)
class PortfolioScenarios:
    """Joint P&L scenarios for a set of bets.

    Attributes:
        returns (np.ndarray): Array of shape ``(n_scenarios, n_bets)`` giving
            the return per euro staked (``odds_i * won - 1``) of each bet in
            each scenario.
        bet_keys (tuple[tuple[str, str], ...]): ``(match_id, market)`` keys in
            column order, used to verify the matrix is aligned with the bets
            being optimised.

    """

    returns: np.ndarray
    bet_keys: tuple[tuple[str, str], ...]


def optimise_portfolio(
    list_bets: list[Bet],
    bankroll: float,
    scenarios: PortfolioScenarios,
    max_fraction: float = 0.30,
    lr: float = 5e-2,
    iters: int = 5_000,
    verbose: bool = False,
    device: str = "cpu",
) -> list[Bet]:
    """Optimizes bet stakes by maximizing expected log-growth over scenarios.

    Maximizes the expected log-growth of the bankroll over joint P&L
    scenarios:

        G(f) = (1/M) * sum_m log(1 + R_m @ f)

    where ``R_m`` is the vector of per-euro returns of the bets in scenario
    ``m`` and ``f`` the fractions of bankroll staked. Scenario returns keep
    the discrete, asymmetric payoff structure (``odds - 1`` or ``-1``) and
    the joint dependence across bets, so no normality assumption is needed.

    ``G`` is concave and the feasible set (``f >= 0``, ``sum(f) <=
    max_fraction``) is convex, so SciPy's SLSQP finds the global optimum:
    the solution may keep cash or stake nothing at all.

    Each scenario must be realizable by one outcome per checked family:
    within the match-result family (``H``/``D``/``A``) or one totals line
    (``U<line>``/``O<line>``, whatever the line value), two different
    selections never win in the same row. Selections from different
    families may win together (a 3-0 home win pays both ``H`` and
    ``O2.5``). Other market vocabularies (double chance, BTTS, Asian
    handicaps) are not checked: the caller guarantees realizable rows.
    A solver that exits before convergence emits a ``RuntimeWarning``
    and returns the feasible stakes found so far.

    Args:
        list_bets (list[Bet]): List of bets to optimize.
        bankroll (float): Total available funds for betting.
        scenarios (PortfolioScenarios): Joint P&L scenarios, one column per
            bet in the same order as ``list_bets``.
        max_fraction (float, optional): Maximum fraction of bankroll to stake.
            Must be strictly below 1 so the simulated bankroll stays positive.
            Defaults to 0.30.
        lr (float, optional): Deprecated and ignored; the optimiser no
            longer runs gradient descent. Kept for backward compatibility.
            Defaults to 5e-2.
        iters (int, optional): Maximum SLSQP iterations. Defaults to 5_000.
        verbose (bool, optional): Whether to print diagnostic information.
            Defaults to False.
        device (str, optional): Deprecated; only "cpu" is supported since
            PyTorch was removed. Defaults to "cpu".

    Returns:
        list[Bet]: Input bets with optimized stakes set in their stake attribute.

    Raises:
        ValueError: If inputs are invalid or the scenarios are not aligned
            with the bets.
        RuntimeError: If the optimization produces a non-finite solution.

    """
    if not list_bets:
        return list_bets
    if bankroll <= 0:
        raise ValueError("bankroll must be positive")
    if not 0 < max_fraction < 1:
        raise ValueError("max_fraction must be in (0, 1)")
    if lr <= 0 or iters <= 0:
        raise ValueError("lr and iters must be positive")
    if device != "cpu":
        raise ValueError("device is no longer supported: pyfootix dropped PyTorch")
    if lr != 5e-2:
        warnings.warn(
            "lr is deprecated and ignored: stakes are optimised with scipy SLSQP",
            DeprecationWarning,
            stacklevel=2,
        )

    if scenarios.returns.ndim != 2:
        raise ValueError("scenario returns must be a 2D array")
    n_scenarios, n_bets = scenarios.returns.shape
    if n_scenarios == 0:
        raise ValueError("scenarios must contain at least one row")
    if n_bets != len(list_bets):
        raise ValueError("scenarios must have one column per bet")
    expected_keys = tuple((bet.match_id, bet.market) for bet in list_bets)
    if len(scenarios.bet_keys) != n_bets or scenarios.bet_keys != expected_keys:
        raise ValueError("scenarios.bet_keys do not match the bets passed in")
    if not np.all(np.isfinite(scenarios.returns)):
        raise ValueError("scenario returns must be finite")

    # One realized outcome per checked family per match: within the 1X2
    # family or one totals line, two selections never win in the same row.
    # Totals families are derived from the labels so any U<line>/O<line>
    # pair is covered; other market vocabularies are the caller's job.
    match_markets: dict[str, dict[str, list[int]]] = defaultdict(dict)
    for column, (match_id, market) in enumerate(scenarios.bet_keys):
        match_markets[match_id].setdefault(market, []).append(column)
    for match_id, market_columns in match_markets.items():
        families: list[dict[str, list[int]]] = []
        match_result = {
            market: cols for market, cols in market_columns.items() if market in ("H", "D", "A")
        }
        if len(match_result) >= 2:
            families.append(match_result)
        totals_lines: dict[str, dict[str, list[int]]] = defaultdict(dict)
        for market, cols in market_columns.items():
            line = re.fullmatch(r"[UO](\d+(?:\.\d+)?)", market)
            if line:
                totals_lines[line.group(1)].setdefault(market, []).extend(cols)
        families.extend(members for members in totals_lines.values() if len(members) >= 2)
        for members in families:
            win_masks = {
                market: (scenarios.returns[:, cols] > 0).any(axis=1)
                for market, cols in members.items()
            }
            for (market_a, wins_a), (market_b, wins_b) in itertools.combinations(
                win_masks.items(), 2
            ):
                if bool(np.any(wins_a & wins_b)):
                    raise ValueError(
                        f"scenarios must realize one outcome per match per scenario: "
                        f"markets {market_a!r} and {market_b!r} of match {match_id!r} "
                        f"both win in the same scenario"
                    )

    returns = np.asarray(scenarios.returns, dtype=float)
    stake_cap = bankroll * max_fraction

    def objective(fractions: np.ndarray) -> tuple[float, np.ndarray]:
        """Negative expected log-growth and its gradient for SLSQP."""
        # Feasibility keeps 1 + R @ f > 0; errstate only silences transient
        # SLSQP line-search points that leave the feasible set.
        with np.errstate(divide="ignore", invalid="ignore"):
            portfolio_returns = returns @ fractions
            growth = float(np.mean(np.log1p(portfolio_returns)))
            gradient = -(returns.T @ (1.0 / (1.0 + portfolio_returns))) / n_scenarios
        return -growth, gradient

    budget = {
        "type": "ineq",
        "fun": lambda fractions: max_fraction - float(fractions.sum()),
        "jac": lambda fractions: -np.ones_like(fractions),
    }
    # Start at zero: always feasible, and unlike a share of a near-one cap
    # it never sits in the log(1 - f) -> -inf region that can stop SLSQP
    # before it finds the real optimum.
    result = minimize(
        objective,
        np.zeros(n_bets),
        jac=True,
        method="SLSQP",
        bounds=Bounds(np.zeros(n_bets), np.full(n_bets, np.inf)),
        constraints=[budget],
        options={"maxiter": iters, "ftol": 1e-9},
    )

    if not result.success:
        warnings.warn(f"SLSQP did not converge: {result.message}", RuntimeWarning, stacklevel=2)

    final_fractions = np.asarray(result.x, dtype=float)
    if not np.all(np.isfinite(final_fractions)):
        raise RuntimeError("Portfolio optimization produced a non-finite solution")
    final_fractions = np.maximum(final_fractions, 0.0)
    portfolio_returns = returns @ final_fractions
    if np.any(portfolio_returns <= -1.0):
        raise RuntimeError("Portfolio returns leave the bankroll non-positive")
    # Holding cash (f = 0) is feasible with G = 0, so the true optimum is
    # never negative: a negative growth means the solver stopped early, and
    # staking nothing is the Kelly answer for a negative-edge slate.
    if float(np.mean(np.log1p(portfolio_returns))) < 0.0:
        final_fractions = np.zeros_like(final_fractions)

    final_stakes = final_fractions * bankroll
    rounded = np.rint(final_stakes).astype(int)
    rounded = np.maximum(rounded, 0)
    cap = int(np.floor(stake_cap))
    excess = max(int(rounded.sum()) - cap, 0)
    for index in np.argsort(-rounded):
        if excess == 0:
            break
        reduction = min(excess, int(rounded[index]))
        rounded[index] -= reduction
        excess -= reduction
    for b, s in zip(list_bets, rounded):
        b.stake = float(s)

    if verbose:
        # Diagnostics on the rounded stakes actually returned.
        stake_sum = rounded.sum()
        stake_fractions = rounded / bankroll
        portfolio_returns = returns @ stake_fractions
        log_returns = np.log1p(portfolio_returns)
        g_hat = float(np.mean(log_returns))
        se_g = (
            float(np.std(log_returns, ddof=1) / np.sqrt(n_scenarios)) if n_scenarios > 1 else 0.0
        )
        tail_q = float(np.quantile(portfolio_returns, 0.05))
        tail_return = float(np.mean(portfolio_returns[portfolio_returns <= tail_q]))
        print(
            f"\nTotal stake used: {stake_sum:.2f} ({stake_sum / bankroll * 100:.1f} % of bankroll)"
        )
        print(f"Mean log-growth G: {g_hat:.6f} (SE {se_g:.6f})")
        print(f"Mean return: {float(portfolio_returns.mean()):.2%}")
        print(f"P(loss): {(portfolio_returns < 0).mean():.2%}")
        print(f"Q5% return: {tail_q:.2%} | Tail return (5% worst): {tail_return:.2%}")
        print(f"Worst scenario: {float(portfolio_returns.min()):.2%}")
        for b in list_bets:
            print(b)

    return list_bets
