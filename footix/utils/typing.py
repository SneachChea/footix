from typing import NamedTuple, Sequence, TypeAlias

import numpy as np
from numpy.typing import NDArray

ArrayLikeF: TypeAlias = Sequence[float] | NDArray[np.floating]


class RPSResult(NamedTuple):
    """Named tuple for Ranked Probability Score statistics."""

    z_score: float
    mean: float
    std_dev: float


class ProbaResult(NamedTuple):
    """Named tuple for Probabilities."""

    proba_home: float
    proba_draw: float
    proba_away: float


class SampleProbaResult(NamedTuple):
    """A NamedTuple representing the probability results for a match outcome.

    Attributes:
        proba_home (np.ndarray): Array of probabilities for the home team winning.
        proba_draw (np.ndarray): Array of probabilities for a draw.
        proba_away (np.ndarray): Array of probabilities for the away team winning.

    """

    proba_home: np.ndarray
    proba_draw: np.ndarray
    proba_away: np.ndarray


class LineSettlementProbabilities(NamedTuple):
    """Settlement probabilities for one side of an Asian-style line.

    The five fields are probabilities of mutually exclusive settlement
    outcomes and always sum to 1. For whole and half lines only ``win``,
    ``push`` and ``loss`` can be non-zero; quarter lines produce ``half_win``
    or ``half_loss`` outcomes.

    - ``win``: the full stake wins.
    - ``half_win``: half the stake wins and half is pushed.
    - ``push``: the full stake is pushed.
    - ``half_loss``: half the stake loses and half is pushed.
    - ``loss``: the full stake loses.

    The expected stake fractions are ``win + 0.5 * half_win`` won,
    ``push + 0.5 * (half_win + half_loss)`` pushed, and
    ``loss + 0.5 * half_loss`` lost.

    """

    win: float
    half_win: float
    push: float
    half_loss: float
    loss: float

    def reversed(self) -> "LineSettlementProbabilities":
        """Return the settlement probabilities for the opposite side of the line."""
        return LineSettlementProbabilities(
            win=self.loss,
            half_win=self.half_loss,
            push=self.push,
            half_loss=self.half_win,
            loss=self.win,
        )
