from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from tqdm.auto import tqdm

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


# Selections that cannot win together on the same match: within each family,
# one realized match outcome lets at most one member win. Selections outside
# these families may legitimately co-win with anything.
_EXCLUSIVE_SELECTION_FAMILIES: tuple[frozenset[str], ...] = (
    frozenset({"H", "D", "A"}),
    frozenset({"U2.5", "O2.5"}),
)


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
    """Optimizes bet stakes using scenario Kelly with gradient descent.

    Maximizes the expected log-growth of the bankroll over joint P&L
    scenarios:

        G(f) = (1/M) * sum_m log(1 + R_m @ f)

    where ``R_m`` is the vector of per-euro returns of the bets in scenario
    ``m`` and ``f`` the fractions of bankroll staked. Scenario returns keep
    the discrete, asymmetric payoff structure (``odds - 1`` or ``-1``) and
    the joint dependence across bets, so no normality assumption is needed.

    The total exposure is parameterized as ``max_fraction * sigmoid(a)`` so
    the optimiser can choose to keep cash, and the per-bet weights are a
    softmax so each stake is non-negative.

    Each scenario must be realizable by one outcome per selection family:
    within the match-result family (``H``/``D``/``A``) or one totals line
    (``U2.5``/``O2.5``), two different selections never win in the same row.
    Selections from different families may win together (a 3-0 home win pays
    both ``H`` and ``O2.5``).

    Args:
        list_bets (list[Bet]): List of bets to optimize.
        bankroll (float): Total available funds for betting.
        scenarios (PortfolioScenarios): Joint P&L scenarios, one column per
            bet in the same order as ``list_bets``.
        max_fraction (float, optional): Maximum fraction of bankroll to stake.
            Must be strictly below 1 so the simulated bankroll stays positive.
            Defaults to 0.30.
        lr (float, optional): Learning rate for Adam optimizer. Defaults to 5e-2.
        iters (int, optional): Number of optimization iterations. Defaults to 5_000.
        verbose (bool, optional): Whether to print diagnostic information.
            Defaults to False.
        device (str, optional): PyTorch device to use ('cpu' or 'cuda').
            Defaults to "cpu".

    Returns:
        list[Bet]: Input bets with optimized stakes set in their stake attribute.

    Raises:
        ValueError: If inputs are invalid or the scenarios are not aligned
            with the bets.
        RuntimeError: If the optimization produces a non-finite loss.

    """
    if not list_bets:
        return list_bets
    if bankroll <= 0:
        raise ValueError("bankroll must be positive")
    if not 0 < max_fraction < 1:
        raise ValueError("max_fraction must be in (0, 1)")
    if lr <= 0 or iters <= 0:
        raise ValueError("lr and iters must be positive")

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

    # One realized outcome per selection family per match: within a family,
    # two different selections never win in the same row. Selections from
    # different families can win together — a 3-0 home win pays both "H"
    # and "O2.5".
    match_markets: dict[str, dict[str, list[int]]] = defaultdict(dict)
    for column, (match_id, market) in enumerate(scenarios.bet_keys):
        match_markets[match_id].setdefault(market, []).append(column)
    for match_id, market_columns in match_markets.items():
        for family in _EXCLUSIVE_SELECTION_FAMILIES:
            members = {market: cols for market, cols in market_columns.items() if market in family}
            if len(members) < 2:
                continue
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

    returns_t: Tensor = torch.tensor(scenarios.returns, device=device, dtype=torch.float64)
    stake_cap = bankroll * max_fraction

    exposure_raw = torch.zeros(1, device=device, requires_grad=True, dtype=torch.float64)
    weight_raw = torch.zeros(n_bets, device=device, requires_grad=True, dtype=torch.float64)
    opt = torch.optim.Adam([exposure_raw, weight_raw], lr=lr)

    def fractions_from_raw() -> Tensor:
        """Non-negative fractions whose sum stays strictly below max_fraction."""
        exposure = max_fraction * torch.sigmoid(exposure_raw)
        weights = torch.softmax(weight_raw, dim=0)
        return exposure * weights

    pbar = tqdm(range(iters), disable=not verbose)
    for _ in pbar:
        opt.zero_grad()
        fractions = fractions_from_raw()
        portfolio_returns = returns_t @ fractions
        if torch.min(1.0 + portfolio_returns) <= 0.0:
            raise RuntimeError("Portfolio returns leave the bankroll non-positive")
        log_growth = torch.mean(torch.log1p(portfolio_returns))
        loss = -log_growth
        if not torch.isfinite(loss):
            raise RuntimeError("Portfolio optimization produced a non-finite loss")
        loss.backward()
        opt.step()

    with torch.no_grad():
        final_fractions = fractions_from_raw().cpu().numpy()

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
        stake_fractions = torch.tensor(rounded, dtype=torch.float64) / bankroll
        with torch.no_grad():
            portfolio_returns = (returns_t @ stake_fractions).numpy()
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
