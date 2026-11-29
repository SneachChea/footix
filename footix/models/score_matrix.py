import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from matplotlib.figure import Figure

from footix.utils.typing import ArrayLikeF, LineSettlementProbabilities, ProbaResult
from footix.vizu.score_matrix import plot_goal_matrix

__all__ = ["GoalMatrix"]

_LINE_TOLERANCE = 1e-9


def _validate_line(line: float) -> None:
    """Validate that a line is finite and a multiple of 0.25."""
    if not np.isfinite(line):
        raise ValueError("line must be finite")
    quarters = line * 4.0
    if not np.isfinite(quarters):
        raise ValueError("line is too large")
    if not np.isclose(quarters, round(quarters), rtol=0.0, atol=1e-9):
        raise ValueError("line must be a multiple of 0.25")


def _snap_quarter_line(line: float) -> float:
    """Return the exact quarter-multiple value a validated line represents."""
    return round(line * 4.0) / 4.0


def _split_quarter_line(line: float) -> tuple[float, ...]:
    """Split a 0.25-multiple line into the lines it represents.

    Args:
        line: Total-goals or Asian-handicap line.

    Returns:
        A one-element tuple for whole (``.0``) and half (``.5``) lines, or the
        two adjacent lines for quarter (``.25``/``.75``) lines.

    Raises:
        ValueError: If ``line`` is not finite or not a multiple of 0.25.
    """
    line = float(line)
    _validate_line(line)
    line = _snap_quarter_line(line)
    quarters = round(line * 4.0)
    if quarters % 2 != 0:
        return (line - 0.25, line + 0.25)
    return (line,)


def _is_integer_line(line: float) -> bool:
    """Return whether a .0 line (the only line where a push is possible) is given."""
    return abs(line - round(line)) <= _LINE_TOLERANCE


def _settle_margin(margin: np.ndarray, matrix: np.ndarray) -> LineSettlementProbabilities:
    """Settle one whole or half line from a grid of ``side - opponent`` margins."""
    win = float(np.sum(matrix[margin > _LINE_TOLERANCE]))
    push = float(np.sum(matrix[np.abs(margin) <= _LINE_TOLERANCE]))
    loss = float(np.sum(matrix[margin < -_LINE_TOLERANCE]))
    return LineSettlementProbabilities(win=win, half_win=0.0, push=push, half_loss=0.0, loss=loss)


def _line_settlement(
    base_grid: np.ndarray, matrix: np.ndarray, line: float
) -> LineSettlementProbabilities:
    """Settle an arbitrary (whole, half or quarter) line for one side.

    A quarter line is half the stake on each of the two neighbouring lines.
    Because those two lines differ by 0.5 goals, one of them is always a whole
    line: the push probability of that whole line is exactly the ``half_win``
    or ``half_loss`` probability of the quarter line.
    """
    marks = _split_quarter_line(line)
    lower = _settle_margin(base_grid + marks[0], matrix)
    if len(marks) == 1:
        return lower

    upper = _settle_margin(base_grid + marks[1], matrix)
    if _is_integer_line(marks[0]):
        return LineSettlementProbabilities(
            win=lower.win,
            half_win=lower.push,
            push=0.0,
            half_loss=0.0,
            loss=lower.loss,
        )
    return LineSettlementProbabilities(
        win=upper.win,
        half_win=0.0,
        push=0.0,
        half_loss=upper.push,
        loss=upper.loss,
    )


@dataclass
class GoalMatrix:
    """Utilities for match score probability matrices.

    `GoalMatrix` builds a joint distribution over football scores
    (home_goals, away_goals). It can be built either from two marginal
    probability vectors or, when a model already produces a joint matrix, with
    :meth:`from_joint`. Optionally, a non-negative correlation/weight matrix can
    be applied element-wise to reweight scorelines.

    Notes:
        The input probability vectors are validated and normalized to sum to 1.
        ``home_goals_probs`` and ``away_goals_probs`` describe how the matrix
        was built: when ``correlation_matrix`` reweights scorelines they are not
        necessarily the marginals of the final matrix. Read
        ``home_marginals``/``away_marginals`` for the effective marginals.
        ``matrix_array`` (also available as ``joint``) is the joint score matrix
        and the source of truth for every market method.
        The stored arrays (``matrix_array``, the input vectors and
        ``correlation_matrix``) are read-only: build a new ``GoalMatrix``
        instead of mutating an existing one. Derived properties such as
        ``home_marginals`` return fresh arrays.

    Args:
        home_goals_probs: 1D array-like of non-negative goal probabilities for the home team.
        away_goals_probs: 1D array-like of non-negative goal probabilities for the away team.
        correlation_matrix: Optional 2D non-negative array of shape (n, n) applied
            element-wise to the outer product.

    Raises:
        ValueError: If inputs are not 1D, contain NaN/Inf, contain negative values,
            have incompatible lengths, have zero total probability mass, or if the
            correlation matrix is invalid.

    """

    home_goals_probs: ArrayLikeF
    away_goals_probs: ArrayLikeF
    correlation_matrix: np.ndarray | None = None
    matrix_array: np.ndarray = field(init=False)

    @classmethod
    def from_joint(cls, joint: np.ndarray | Sequence[Sequence[float]]) -> "GoalMatrix":
        """Build a matrix from a joint score distribution.

        This is the preferred constructor when the caller already has the joint
        distribution (for example a posterior-predictive score matrix): the
        score-level probabilities are preserved instead of being reconstructed
        from two independent marginals.

        Args:
            joint: 2D square array-like of non-negative score probabilities.
                It is normalized to sum to 1.

        Returns:
            GoalMatrix whose ``matrix_array`` is the normalized joint matrix —
            stored directly, so no score cell is lost to floating-point
            underflow — and whose ``home_marginals``/``away_marginals`` are its
            row/column sums.

        Raises:
            ValueError: If ``joint`` is not a non-empty square 2D array, or if it
                contains non-finite or negative values, or has zero mass.

        """
        joint_array = np.array(joint, dtype=float, copy=True)
        if joint_array.ndim != 2:
            raise ValueError("joint must be a 2D array")
        if joint_array.size == 0:
            raise ValueError("joint must be non-empty")
        if joint_array.shape[0] != joint_array.shape[1]:
            raise ValueError("joint must be square")
        if not np.all(np.isfinite(joint_array)):
            raise ValueError("joint must contain only finite values")
        if np.any(joint_array < 0.0):
            raise ValueError("joint must be non-negative")

        mass = float(np.sum(joint_array))
        if (not np.isfinite(mass)) or (mass <= 0.0):
            raise ValueError("joint must have positive total probability mass")
        joint_array = joint_array / mass

        home_marginals = joint_array.sum(axis=1)
        away_marginals = joint_array.sum(axis=0)
        # Divide by each marginal in turn: dividing by their product would
        # underflow it for rare cells and store a false weight of 1 there.
        # Zero marginals divide by 1 — their joint cells are zero anyway.
        safe_home = np.where(home_marginals > 0.0, home_marginals, 1.0)
        safe_away = np.where(away_marginals > 0.0, away_marginals, 1.0)
        with np.errstate(over="ignore"):  # only reachable with subnormal marginals
            correlation = joint_array / safe_home[:, None] / safe_away[None, :]

        # shortcut: store the joint directly, rebuilding it from the marginals
        # would flush rare cells whose marginal product underflows to zero
        goal_matrix = cls.__new__(cls)
        goal_matrix.home_goals_probs = home_marginals
        goal_matrix.away_goals_probs = away_marginals
        goal_matrix.correlation_matrix = correlation
        goal_matrix.matrix_array = joint_array
        for stored in (home_marginals, away_marginals, correlation, joint_array):
            stored.flags.writeable = False
        return goal_matrix

    def __post_init__(self) -> None:
        self._checks_init()
        self.matrix_array = np.outer(self.home_goals_probs, self.away_goals_probs)
        if self.correlation_matrix is not None:
            self.matrix_array = self.matrix_array * self.correlation_matrix
            mass = float(np.sum(self.matrix_array))
            if (not np.isfinite(mass)) or (mass <= 0.0):
                raise ValueError(
                    "correlation_matrix produces zero or non-finite total probability mass"
                )
            self.matrix_array = self.matrix_array / mass
        self.matrix_array.flags.writeable = False

    def _checks_init(self) -> None:
        """Validate and normalize initialization inputs.

        Raises:
            ValueError: If any of the invariants described in the class docstring are violated.

        """
        self.home_goals_probs = np.array(self.home_goals_probs, dtype=float, copy=True)
        self.away_goals_probs = np.array(self.away_goals_probs, dtype=float, copy=True)

        if (self.home_goals_probs.ndim != 1) or (self.away_goals_probs.ndim != 1):
            raise ValueError("home_goals_probs and away_goals_probs must be 1D arrays")

        if self.home_goals_probs.size == 0:
            raise ValueError("home_goals_probs and away_goals_probs must be non-empty")

        if self.home_goals_probs.shape[0] != self.away_goals_probs.shape[0]:
            raise ValueError("home_goals_probs and away_goals_probs must have the same length")

        for name, arr in (
            ("home_goals_probs", self.home_goals_probs),
            ("away_goals_probs", self.away_goals_probs),
        ):
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} must contain only finite values")
            if np.any(arr < 0.0):
                raise ValueError(f"{name} must be non-negative")
            mass = float(np.sum(arr))
            if (not np.isfinite(mass)) or (mass <= 0.0):
                raise ValueError(f"{name} must have positive total probability mass")

        self.home_goals_probs = self.home_goals_probs / float(np.sum(self.home_goals_probs))
        self.away_goals_probs = self.away_goals_probs / float(np.sum(self.away_goals_probs))

        if self.correlation_matrix is not None:
            corr = np.array(self.correlation_matrix, dtype=float, copy=True)
            if corr.ndim != 2:
                raise ValueError("correlation_matrix must be a 2D array")
            n = int(self.home_goals_probs.shape[0])
            if corr.shape != (n, n):
                raise ValueError(
                    "correlation_matrix must have shape (n, n) matching probabilities length"
                )
            if not np.all(np.isfinite(corr)):
                raise ValueError("correlation_matrix must contain only finite values")
            if np.any(corr < 0.0):
                raise ValueError("correlation_matrix must be non-negative")
            self.correlation_matrix = corr

        self.home_goals_probs.flags.writeable = False
        self.away_goals_probs.flags.writeable = False
        if self.correlation_matrix is not None:
            self.correlation_matrix.flags.writeable = False

    @property
    def joint(self) -> np.ndarray:
        """Joint score probability matrix (alias of ``matrix_array``)."""
        return self.matrix_array

    @property
    def home_marginals(self) -> np.ndarray:
        """Effective home-goal marginals of the joint matrix."""
        return self.matrix_array.sum(axis=1)

    @property
    def away_marginals(self) -> np.ndarray:
        """Effective away-goal marginals of the joint matrix."""
        return self.matrix_array.sum(axis=0)

    def return_probas(self) -> ProbaResult:
        """Return results probabilities in this order: home_win, draw, away_win.

        Returns:
            ProbaResult: NamedTuple of probabilities

        Raises:
            ValueError: If the internal probability matrix has zero mass.

        """
        home_win = np.sum(np.tril(self.matrix_array, -1))
        draw = np.sum(np.diag(self.matrix_array))
        away_win = np.sum(np.triu(self.matrix_array, 1))

        total = float(home_win + draw + away_win)
        if (not np.isfinite(total)) or (total <= 0.0):
            raise ValueError("matrix_array must have positive total probability mass")
        if not np.isclose(total, 1.0, rtol=1e-12, atol=1e-12):
            home_win, draw, away_win = home_win / total, draw / total, away_win / total
        return ProbaResult(proba_home=home_win, proba_draw=draw, proba_away=away_win)

    def total_goals_probs(self) -> np.ndarray:
        """Probability distribution of the total number of goals.

        Returns:
            np.ndarray: Probabilities for totals from ``0`` to ``2 * (n - 1)``.
        """
        indices = np.arange(self.matrix_array.shape[0])
        totals = (indices[:, None] + indices[None, :]).ravel()
        weights = self.matrix_array.ravel()
        return np.bincount(totals, weights=weights, minlength=2 * indices.size - 1)

    def under_probability(self, line: float) -> float:
        """Probability that the total number of goals stays below ``line``.

        For a quarter line the stake is split across the two neighbouring
        whole/half lines, so the result is the expected fraction of the stake
        that wins. Integer lines can push; therefore
        ``under_probability + push_probability + over_probability == 1``.

        Args:
            line: Total-goals line, a non-negative multiple of 0.25.

        Returns:
            Expected fraction of the stake that wins on the Under side.
        """
        settlement = self.total_goals_settlement(line)
        return settlement.win + 0.5 * settlement.half_win

    def over_probability(self, line: float) -> float:
        """Probability that the total number of goals goes above ``line``.

        The mirror of :meth:`under_probability`: the Over side reads the
        Under settlement's losing outcomes directly. Computing it as
        ``1 - under - push`` instead could return a negative value or drop
        mass smaller than float precision.

        Args:
            line: Total-goals line, a non-negative multiple of 0.25.

        Returns:
            Expected fraction of the stake that wins on the Over side.
        """
        settlement = self.total_goals_settlement(line)
        return settlement.loss + 0.5 * settlement.half_loss

    def push_probability(self, line: float) -> float:
        """Probability that a total-goals line is pushed.

        Only integer lines can push; quarter lines return the expected fraction
        of the stake that is returned.

        Args:
            line: Total-goals line, a non-negative multiple of 0.25.

        Returns:
            Expected fraction of the stake that is pushed.
        """
        settlement = self.total_goals_settlement(line)
        return settlement.push + 0.5 * (settlement.half_win + settlement.half_loss)

    def total_goals_settlement(self, line: float) -> LineSettlementProbabilities:
        """Settlement probabilities for the Under side of a total-goals line.

        Args:
            line: Total-goals line, a non-negative multiple of 0.25.

        Returns:
            LineSettlementProbabilities for the Under side.

        Raises:
            ValueError: If ``line`` is negative, not finite, not a multiple of
                0.25, or not representable by the score matrix.
        """
        line = float(line)
        _validate_line(line)
        if line < 0.0:
            raise ValueError("total-goals line must be non-negative")
        self._require_supported_line(line)
        indices = np.arange(self.matrix_array.shape[0])
        total_goals = indices[:, None] + indices[None, :]
        return _line_settlement(-total_goals, self.matrix_array, line)

    def _require_supported_line(self, line: float) -> None:
        """Reject lines above the maximum total represented by the matrix."""
        max_total = 2 * (self.matrix_array.shape[0] - 1)
        minimum = math.ceil(_snap_quarter_line(line))
        if max_total < minimum:
            raise ValueError(
                f"line {line:g} requires a score matrix supporting at least {minimum} "
                f"total goals; this matrix supports up to {max_total}"
            )

    def less_15_goals(self) -> float:
        """Probability of under 1.5 goals (shortcut for ``under_probability(1.5)``)."""
        self.assert_format_15()
        return self.under_probability(1.5)

    def less_25_goals(self) -> float:
        """Probability of under 2.5 goals (shortcut for ``under_probability(2.5)``)."""
        self.assert_format_25()
        return self.under_probability(2.5)

    def more_25_goals(self) -> float:
        """Probability of over 2.5 goals (shortcut for ``over_probability(2.5)``)."""
        self.assert_format_25()
        return self.over_probability(2.5)

    def more_15_goals(self) -> float:
        """Probability of over 1.5 goals (shortcut for ``over_probability(1.5)``)."""
        self.assert_format_15()
        return self.over_probability(1.5)

    def assert_format_15(self) -> None:
        if len(self.home_goals_probs) < 2:
            raise ValueError(
                "home_goals_probs and away_goals_probs must have length >= 2 for less_15_goals"
            )

    def assert_format_25(self) -> None:
        if len(self.home_goals_probs) < 3:
            raise ValueError(
                "home_goals_probs and away_goals_probs must have length >= 3 for less_25_goals"
            )

    def visualize(self, n_goals: int = 5) -> Figure:
        """Visualize the goal matrix.

        Args:
            n_goals (int): Number of goals to visualize in the matrix. Defaults to 5.

        Returns:
            matplotlib.figure.Figure: The generated figure.
        """
        return plot_goal_matrix(self.matrix_array, n_goals=n_goals)

    def asian_handicap_results(self, handicap: float) -> ProbaResult:
        """Result probabilities for the adjusted scoreline.

        The handicap is added to the home team's goal count and the resulting
        home win / draw / away win probabilities are returned. For quarter lines
        this describes the adjusted-score result only; use
        :meth:`asian_handicap_settlement` to account for the split stake.

        Args:
            handicap (float): The handicap to be applied to the home team's score.

        Returns:
            ProbaResult: home_win, draw, away_win probabilities.

        """
        n = len(self.home_goals_probs)
        tol = 1e-6  # tolerance for float equality

        # Create a grid of differences between home and away goals
        home_indices = np.arange(n)[:, None] + handicap  # Add handicap to home goals
        away_indices = np.arange(n)
        diff_matrix = home_indices - away_indices

        # Calculate probabilities based on the difference matrix
        home_win = np.sum(self.matrix_array[diff_matrix > tol])
        away_win = np.sum(self.matrix_array[diff_matrix < -tol])
        draw = np.sum(self.matrix_array[np.abs(diff_matrix) <= tol])

        return ProbaResult(proba_home=home_win, proba_draw=draw, proba_away=away_win)

    def asian_handicap_settlement(self, handicap: float) -> LineSettlementProbabilities:
        """Settlement probabilities for the home side of an Asian handicap.

        Quarter lines are split into the two neighbouring whole/half lines, so
        the returned values describe how the stake is settled. Use
        :meth:`~footix.utils.typing.LineSettlementProbabilities.reversed` on the
        result for the away side.

        Args:
            handicap: Asian-handicap line, a multiple of 0.25.

        Returns:
            LineSettlementProbabilities for the home side.

        Raises:
            ValueError: If ``handicap`` is not finite or not a multiple of 0.25.
        """
        indices = np.arange(self.matrix_array.shape[0])
        difference = indices[:, None] - indices[None, :]
        return _line_settlement(difference, self.matrix_array, handicap)

    def __str__(self) -> str:
        home_str = ", ".join(f"{x:.2f}" for x in self.home_goals_probs[:5])
        away_str = ", ".join(f"{x:.2f}" for x in self.away_goals_probs[:5])
        return f"Goal Matrix computed using [{home_str}, ...] and [{away_str}, ...]."

    def get_probable_score(self) -> tuple[int, int]:
        """Return the most probable score (home_goals, away_goals) based on the matrix_array.

        Returns
        -------
        tuple of int
            The (home_goals, away_goals) corresponding to the highest probability in matrix_array.

        Examples
        --------
        >>> gm = GoalMatrix(home_goals_probs, away_goals_probs)
        >>> gm.get_probable_score()
        (2, 1)

        """
        idx = np.unravel_index(np.argmax(self.matrix_array), self.matrix_array.shape)
        return int(idx[0]), int(idx[1])

    def double_chance(self) -> tuple[float, float, float]:
        """Calculates the double chance probabilities for a football match outcome.

        Double chance is a betting market that covers two of the three possible outcomes
        in a match:

        - Home win or Draw (1X)
        - Draw or Away win (X2)
        - Home win or Away win (12)

        Returns:
            tuple[float, float, float]: A tuple containing:
                - Probability of Home win or Draw (1X)
                - Probability of Draw or Away win (X2)
                - Probability of Home win or Away win (12)

        """
        probas = self.return_probas()
        p_1_x = probas.proba_home + probas.proba_draw
        p_x_2 = probas.proba_draw + probas.proba_away
        p_1_2 = probas.proba_home + probas.proba_away
        return p_1_x, p_x_2, p_1_2

    def probability_both_teams_scores(self) -> float:
        return np.sum(self.matrix_array[1:, 1:])
