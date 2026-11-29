import numpy as np

from footix.strategy.bets import Bet


def kelly_strategy(
    list_bets: list[Bet],
    bankroll: float,
    fraction_kelly: float = 0.25,
    max_fraction: float = 0.30,
    min_stake: float = 1.0,
) -> list[Bet]:
    """Compute Kelly stakes with a configurable fraction and one bankroll cap.

    With ``fraction_kelly=1`` this is the full (classic) Kelly stake, still
    subject to the caps; lower fractions scale it down.

    Each bet receives ``fraction_kelly`` times its full Kelly fraction
    ``max(edge_mean / (odds - 1.0), 0)``, capped at ``max_fraction *
    bankroll`` per bet and rescaled when the raw total exceeds the cap.
    Raw stakes below ``min_stake`` are dropped before rounding — a rounded
    stake can therefore still land below ``min_stake`` — and stakes are
    then reduced until the rounded total respects ``max_fraction *
    bankroll``.
    """
    if bankroll <= 0:
        raise ValueError("bankroll must be positive")
    if not 0 <= fraction_kelly <= 1:
        raise ValueError("fraction_kelly must be in [0, 1]")
    if not 0 < max_fraction <= 1:
        raise ValueError("max_fraction must be in (0, 1]")
    if min_stake < 0:
        raise ValueError("min_stake must be non-negative")

    stake_cap = bankroll * max_fraction
    raw_stakes = []
    for bet in list_bets:
        if bet.odds <= 1:
            raise ValueError("decimal odds must be greater than 1")
        full_fraction = max(bet.edge_mean / (bet.odds - 1.0), 0.0)
        raw_stakes.append(min(bankroll * fraction_kelly * full_fraction, stake_cap))

    total = sum(raw_stakes)
    if total > stake_cap and total > 0:
        scale = stake_cap / total
        raw_stakes = [stake * scale for stake in raw_stakes]

    rounded = [float(round(stake)) if stake >= min_stake else 0.0 for stake in raw_stakes]
    rounded_total = sum(rounded)
    if rounded_total > np.floor(stake_cap):
        excess = int(rounded_total - np.floor(stake_cap))
        for index in sorted(range(len(rounded)), key=rounded.__getitem__, reverse=True):
            reduction = min(excess, int(rounded[index]))
            rounded[index] -= reduction
            excess -= reduction
            if excess == 0:
                break
    for bet, stake in zip(list_bets, rounded):
        bet.stake = stake
    return list_bets
