import math
import re

import numpy as np
import pytest

from footix.models.score_matrix import GoalMatrix
from footix.utils.typing import LineSettlementProbabilities, ProbaResult


class TestGoalMatrixInitialization:
    """Tests for GoalMatrix initialization and validation."""

    def test_basic_initialization(self):
        """Test basic initialization with valid inputs."""
        home_probs = [0.1, 0.3, 0.4, 0.2]
        away_probs = [0.2, 0.3, 0.35, 0.15]
        gm = GoalMatrix(home_probs, away_probs)

        assert isinstance(gm.matrix_array, np.ndarray)
        assert gm.matrix_array.shape == (4, 4)
        assert gm.correlation_matrix is None

    def test_initialization_with_correlation(self):
        """Test initialization with correlation matrix."""
        home_probs = [0.1, 0.3, 0.4, 0.2]
        away_probs = [0.2, 0.3, 0.35, 0.15]
        corr_matrix = np.eye(4)
        gm = GoalMatrix(home_probs, away_probs, correlation_matrix=corr_matrix)

        assert gm.correlation_matrix is not None
        assert gm.matrix_array.shape == (4, 4)

    def test_initialization_converts_to_array(self):
        """Test that inputs are converted to numpy arrays."""
        home_probs = [0.2, 0.5, 0.3]
        away_probs = [0.3, 0.4, 0.3]
        gm = GoalMatrix(home_probs, away_probs)

        assert isinstance(gm.home_goals_probs, np.ndarray)
        assert isinstance(gm.away_goals_probs, np.ndarray)

    def test_mismatched_array_lengths(self):
        """Test that mismatched array lengths raise ValueError."""
        home_probs = [0.2, 0.5, 0.3]
        away_probs = [0.3, 0.4]

        with pytest.raises(
            ValueError, match="home_goals_probs and away_goals_probs must have the same length"
        ):
            GoalMatrix(home_probs, away_probs)

    def test_multidimensional_home_probs(self):
        """Test that multidimensional home_probs raises ValueError."""
        home_probs = [[0.2, 0.5], [0.3, 0.2]]
        away_probs = [0.3, 0.4, 0.3]

        with pytest.raises(ValueError, match="must be 1D arrays"):
            GoalMatrix(home_probs, away_probs)

    def test_multidimensional_away_probs(self):
        """Test that multidimensional away_probs raises ValueError."""
        home_probs = [0.2, 0.5, 0.3]
        away_probs = [[0.3, 0.4], [0.2, 0.1]]

        with pytest.raises(ValueError, match="must be 1D arrays"):
            GoalMatrix(home_probs, away_probs)

    def test_mismatched_correlation_matrix_size(self):
        """Test that correlation matrix size mismatch raises ValueError."""
        home_probs = [0.2, 0.5, 0.3]
        away_probs = [0.3, 0.4, 0.3]
        corr_matrix = np.eye(4)

        with pytest.raises(
            ValueError,
            match=re.escape(
                "correlation_matrix must have shape (n, n) matching probabilities length"
            ),
        ):
            GoalMatrix(home_probs, away_probs, correlation_matrix=corr_matrix)

    def test_initialization_normalizes_inputs(self):
        """Test that probability vectors are normalized to sum to 1."""
        home_probs = [1.0, 1.0, 2.0]
        away_probs = [2.0, 1.0, 1.0]
        gm = GoalMatrix(home_probs, away_probs)

        assert math.isclose(float(np.sum(gm.home_goals_probs)), 1.0, rel_tol=1e-12)
        assert math.isclose(float(np.sum(gm.away_goals_probs)), 1.0, rel_tol=1e-12)
        assert math.isclose(float(np.sum(gm.matrix_array)), 1.0, rel_tol=1e-12)

    def test_negative_probabilities_raise(self):
        """Test that negative probabilities are rejected."""
        home_probs = [-0.1, 1.1]
        away_probs = [0.5, 0.5]
        with pytest.raises(ValueError, match="home_goals_probs must be non-negative"):
            GoalMatrix(home_probs, away_probs)

    def test_nan_probabilities_raise(self):
        """Test that NaN values are rejected."""
        home_probs = [np.nan, 1.0]
        away_probs = [0.5, 0.5]
        with pytest.raises(ValueError, match="home_goals_probs must contain only finite values"):
            GoalMatrix(home_probs, away_probs)

    def test_zero_mass_probabilities_raise(self):
        """Test that zero total probability mass is rejected."""
        home_probs = [0.0, 0.0]
        away_probs = [0.5, 0.5]
        with pytest.raises(
            ValueError, match="home_goals_probs must have positive total probability mass"
        ):
            GoalMatrix(home_probs, away_probs)

    def test_invalid_correlation_matrix_ndim_raise(self):
        """Test that non-2D correlation matrices are rejected."""
        home_probs = [0.5, 0.5]
        away_probs = [0.5, 0.5]
        corr_matrix = np.zeros((2, 2, 1))
        with pytest.raises(ValueError, match="correlation_matrix must be a 2D array"):
            GoalMatrix(home_probs, away_probs, correlation_matrix=corr_matrix)

    def test_negative_correlation_matrix_raise(self):
        """Test that negative values in correlation_matrix are rejected."""
        home_probs = [0.5, 0.5]
        away_probs = [0.5, 0.5]
        corr_matrix = np.array([[1.0, -1.0], [1.0, 1.0]])
        with pytest.raises(ValueError, match="correlation_matrix must be non-negative"):
            GoalMatrix(home_probs, away_probs, correlation_matrix=corr_matrix)

    def test_non_finite_correlation_matrix_raise(self):
        """Test that non-finite values in correlation_matrix are rejected."""
        home_probs = [0.5, 0.5]
        away_probs = [0.5, 0.5]
        corr_matrix = np.array([[1.0, np.nan], [1.0, 1.0]])
        with pytest.raises(ValueError, match="correlation_matrix must contain only finite values"):
            GoalMatrix(home_probs, away_probs, correlation_matrix=corr_matrix)


class TestReturnProbas:
    """Tests for return_probas method."""

    def test_return_probas_basic(self):
        """Test basic probability calculation."""
        home_probs = [0.5, 0.5]
        away_probs = [0.5, 0.5]
        gm = GoalMatrix(home_probs, away_probs)

        result = gm.return_probas()

        assert isinstance(result, ProbaResult)
        assert math.isclose(result.proba_home + result.proba_draw + result.proba_away, 1.0)

    def test_return_probas_values(self):
        """Test that probabilities are correctly calculated."""
        home_probs = np.array([0.6, 0.4])
        away_probs = np.array([0.6, 0.4])
        gm = GoalMatrix(home_probs, away_probs)

        result = gm.return_probas()

        # Draw: matrix[0,0] + matrix[1,1] = 0.36 + 0.16 = 0.52
        # Home win: matrix[1,0] = 0.24
        # Away win: matrix[0,1] = 0.24
        expected_draw = 0.36 + 0.16
        assert math.isclose(result.proba_draw, expected_draw, rel_tol=1e-5)

    def test_return_probas_with_correlation(self):
        """Test probability calculation with correlation matrix."""
        home_probs = [0.5, 0.5]
        away_probs = [0.5, 0.5]
        corr_matrix = np.eye(2)
        gm = GoalMatrix(home_probs, away_probs, correlation_matrix=corr_matrix)

        result = gm.return_probas()

        assert math.isclose(
            result.proba_home + result.proba_draw + result.proba_away, 1.0, rel_tol=1e-5
        )


class TestGoalMarketMethods:
    """Tests for under/over goal methods."""

    def test_less_15_goals(self):
        """Test less than 1.5 goals calculation."""
        home_probs = [0.3, 0.3, 0.2, 0.2]
        away_probs = [0.3, 0.3, 0.2, 0.2]
        gm = GoalMatrix(home_probs, away_probs)

        result = gm.less_15_goals()

        # Should be: (0,0) + (0,1) + (1,0)
        expected = gm.matrix_array[0, 0] + gm.matrix_array[0, 1] + gm.matrix_array[1, 0]
        assert math.isclose(result, expected)

    def test_less_15_goals_insufficient_length(self):
        """Test that less_15_goals raises TypeError with short arrays."""
        home_probs = [0.5]
        away_probs = [0.5]
        gm = GoalMatrix(home_probs, away_probs)

        with pytest.raises(ValueError, match="must have length >= 2 for less_15_goals"):
            gm.less_15_goals()

    def test_less_25_goals(self):
        """Test less than 2.5 goals calculation."""
        home_probs = [0.3, 0.3, 0.2, 0.2]
        away_probs = [0.3, 0.3, 0.2, 0.2]
        gm = GoalMatrix(home_probs, away_probs)

        result = gm.less_25_goals()

        # Should include all cells up to 2 goals for each team
        assert result >= 0 and result <= 1

    def test_less_25_goals_insufficient_length(self):
        """Test that less_25_goals raises TypeError with short arrays."""
        home_probs = [0.5, 0.5]
        away_probs = [0.5, 0.5]
        gm = GoalMatrix(home_probs, away_probs)

        with pytest.raises(ValueError, match="must have length >= 3 for less_25_goals"):
            gm.less_25_goals()

    def test_more_15_goals(self):
        """Test more than 1.5 goals calculation."""
        home_probs = [0.3, 0.3, 0.2, 0.2]
        away_probs = [0.3, 0.3, 0.2, 0.2]
        gm = GoalMatrix(home_probs, away_probs)

        result = gm.more_15_goals()
        less_result = gm.less_15_goals()

        assert math.isclose(result + less_result, 1.0, rel_tol=1e-5)

    def test_more_25_goals(self):
        """Test more than 2.5 goals calculation."""
        home_probs = [0.3, 0.3, 0.2, 0.2]
        away_probs = [0.3, 0.3, 0.2, 0.2]
        gm = GoalMatrix(home_probs, away_probs)

        result = gm.more_25_goals()
        less_result = gm.less_25_goals()

        assert math.isclose(result + less_result, 1.0, rel_tol=1e-5)


class TestAsianHandicap:
    """Tests for asian_handicap_results method."""

    def test_asian_handicap_no_handicap(self):
        """Test Asian handicap with zero handicap (should equal return_probas)."""
        home_probs = [0.5, 0.5]
        away_probs = [0.5, 0.5]
        gm = GoalMatrix(home_probs, away_probs)

        ah_result = gm.asian_handicap_results(0)
        probas_result = gm.return_probas()

        assert math.isclose(ah_result.proba_home, probas_result.proba_home, rel_tol=1e-5)
        assert math.isclose(ah_result.proba_draw, probas_result.proba_draw, rel_tol=1e-5)
        assert math.isclose(ah_result.proba_away, probas_result.proba_away, rel_tol=1e-5)

    def test_asian_handicap_positive_handicap(self):
        """Test Asian handicap with positive handicap favoring home."""
        home_probs = [0.5, 0.5]
        away_probs = [0.5, 0.5]
        gm = GoalMatrix(home_probs, away_probs)

        ah_result = gm.asian_handicap_results(0.5)

        # Home should have higher probability with positive handicap
        assert math.isclose(
            ah_result.proba_home + ah_result.proba_draw + ah_result.proba_away, 1.0, rel_tol=1e-5
        )

    def test_asian_handicap_negative_handicap(self):
        """Test Asian handicap with negative handicap favoring away."""
        home_probs = [0.5, 0.5]
        away_probs = [0.5, 0.5]
        gm = GoalMatrix(home_probs, away_probs)

        ah_result = gm.asian_handicap_results(-0.5)

        assert math.isclose(
            ah_result.proba_home + ah_result.proba_draw + ah_result.proba_away, 1.0, rel_tol=1e-5
        )

    def test_asian_handicap_probabilities_sum(self):
        """Test that Asian handicap probabilities sum to 1."""
        home_probs = [0.3, 0.3, 0.2, 0.2]
        away_probs = [0.3, 0.3, 0.2, 0.2]
        gm = GoalMatrix(home_probs, away_probs)

        for handicap in [-1.5, -0.5, 0, 0.5, 1.5]:
            ah_result = gm.asian_handicap_results(handicap)
            total = ah_result.proba_home + ah_result.proba_draw + ah_result.proba_away
            assert math.isclose(total, 1.0, rel_tol=1e-5)


class TestDoubbleChance:
    """Tests for double_chance method."""

    def test_double_chance_basic(self):
        """Test basic double chance calculation."""
        home_probs = [0.5, 0.5]
        away_probs = [0.5, 0.5]
        gm = GoalMatrix(home_probs, away_probs)

        p_1x, p_x2, p_12 = gm.double_chance()

        # All should be between 0 and 1
        assert 0 <= p_1x <= 1
        assert 0 <= p_x2 <= 1
        assert 0 <= p_12 <= 1

    def test_double_chance_sum(self):
        """Test that double chance probabilities make sense."""
        home_probs = [0.3, 0.3, 0.2, 0.2]
        away_probs = [0.3, 0.3, 0.2, 0.2]
        gm = GoalMatrix(home_probs, away_probs)

        probas = gm.return_probas()
        p_1x, p_x2, p_12 = gm.double_chance()

        # Verify calculations
        assert math.isclose(p_1x, probas.proba_home + probas.proba_draw, rel_tol=1e-5)
        assert math.isclose(p_x2, probas.proba_draw + probas.proba_away, rel_tol=1e-5)
        assert math.isclose(p_12, probas.proba_home + probas.proba_away, rel_tol=1e-5)


class TestProbabilityBothTeamsScore:
    """Tests for probability_both_teams_scores method."""

    def test_probability_both_teams_scores_basic(self):
        """Test basic both teams to score calculation."""
        home_probs = [0.3, 0.3, 0.2, 0.2]
        away_probs = [0.3, 0.3, 0.2, 0.2]
        gm = GoalMatrix(home_probs, away_probs)

        result = gm.probability_both_teams_scores()

        # Should be between 0 and 1
        assert 0 <= result <= 1

    def test_probability_both_teams_scores_exclusion(self):
        """Test that 0-0 and shutout scores are excluded."""
        home_probs = [0.3, 0.3, 0.2, 0.2]
        away_probs = [0.3, 0.3, 0.2, 0.2]
        gm = GoalMatrix(home_probs, away_probs)

        result = gm.probability_both_teams_scores()

        # Should not include matrix[0,0] (0-0), matrix[0,1:]
        # (away scores, home 0), matrix[1:,0] (home scores, away 0)
        expected = np.sum(gm.matrix_array[1:, 1:])
        assert math.isclose(result, expected)


class TestGetProbableScore:
    """Tests for get_probable_score method."""

    def test_get_probable_score_basic(self):
        """Test getting the most probable score."""
        home_probs = [0.1, 0.5, 0.4]
        away_probs = [0.2, 0.6, 0.2]
        gm = GoalMatrix(home_probs, away_probs)

        score = gm.get_probable_score()

        assert isinstance(score, tuple)
        assert len(score) == 2
        assert isinstance(score[0], int)
        assert isinstance(score[1], int)

    def test_get_probable_score_matches_max(self):
        """Test that returned score matches the maximum in matrix."""
        home_probs = [0.1, 0.5, 0.4]
        away_probs = [0.2, 0.6, 0.2]
        gm = GoalMatrix(home_probs, away_probs)

        score = gm.get_probable_score()
        idx = np.unravel_index(np.argmax(gm.matrix_array), gm.matrix_array.shape)

        assert score[0] == idx[0]
        assert score[1] == idx[1]


class TestStringRepresentation:
    """Tests for __str__ method."""

    def test_str_representation(self):
        """Test string representation."""
        home_probs = [0.1, 0.3, 0.4, 0.2]
        away_probs = [0.2, 0.3, 0.35, 0.15]
        gm = GoalMatrix(home_probs, away_probs)

        result = str(gm)

        assert "Goal Matrix" in result
        assert "[" in result
        assert "]" in result


class TestJointConstruction:
    """Tests for building a GoalMatrix from a joint distribution."""

    def test_from_joint_preserves_score_probabilities(self):
        """The normalized joint matrix is reproduced cell by cell."""
        joint = np.array([[0.10, 0.20], [0.15, 0.55]])

        gm = GoalMatrix.from_joint(joint)

        assert np.allclose(gm.matrix_array, joint)
        assert np.allclose(gm.joint, joint)
        assert gm.joint is gm.matrix_array

    def test_from_joint_normalizes_input(self):
        """An unnormalized joint distribution is normalized to unit mass."""
        joint = np.array([[1.0, 2.0], [3.0, 4.0]])

        gm = GoalMatrix.from_joint(joint)

        assert math.isclose(float(np.sum(gm.matrix_array)), 1.0, rel_tol=1e-12)

    def test_from_joint_sets_effective_marginals(self):
        """Marginals of the joint become the construction vectors."""
        joint = np.array([[0.10, 0.20], [0.15, 0.55]])

        gm = GoalMatrix.from_joint(joint)

        assert np.allclose(gm.home_marginals, joint.sum(axis=1))
        assert np.allclose(gm.away_marginals, joint.sum(axis=0))
        assert np.allclose(gm.home_goals_probs, gm.home_marginals)
        assert np.allclose(gm.away_goals_probs, gm.away_marginals)

    def test_from_joint_preserves_correlation(self):
        """A joint matrix that is not an outer product keeps its score-level mass."""
        joint = np.array([[0.4, 0.0], [0.0, 0.6]])

        gm = GoalMatrix.from_joint(joint)

        assert np.allclose(gm.matrix_array, joint)
        assert math.isclose(gm.return_probas().proba_draw, 1.0, rel_tol=1e-12)

    def test_from_joint_handles_zero_marginals(self):
        """Rows/columns with zero marginal do not produce NaN correlations."""
        joint = np.array([[0.5, 0.5], [0.0, 0.0]])

        gm = GoalMatrix.from_joint(joint)

        assert np.all(np.isfinite(gm.correlation_matrix))
        assert np.allclose(gm.matrix_array, joint)
        assert np.allclose(gm.home_marginals, [1.0, 0.0])
        assert np.allclose(gm.away_marginals, [0.5, 0.5])

    def test_from_joint_preserves_rare_cells(self):
        """A rare cell whose marginal product underflows must be stored intact."""
        joint = np.array([[1.0, 0.0], [0.0, 1e-200]])

        gm = GoalMatrix.from_joint(joint)

        assert gm.matrix_array[1, 1] == 1e-200
        assert gm.home_marginals[1] == pytest.approx(1e-200, abs=0.0)
        stored = gm.correlation_matrix
        assert isinstance(stored, np.ndarray)
        assert stored[1, 1] == pytest.approx(1e200)

    def test_from_joint_copies_its_input(self):
        """Mutating the caller's joint array must not change the matrix."""
        joint = np.array([[0.25, 0.25], [0.25, 0.25]])
        gm = GoalMatrix.from_joint(joint)

        joint[0, 0] = 0.9

        assert np.allclose(gm.matrix_array, 0.25)

    def test_from_joint_rejects_non_2d(self):
        with pytest.raises(ValueError, match="joint must be a 2D array"):
            GoalMatrix.from_joint([0.5, 0.5])

    def test_from_joint_rejects_non_square(self):
        with pytest.raises(ValueError, match="joint must be square"):
            GoalMatrix.from_joint(np.zeros((2, 3)))

    def test_from_joint_rejects_empty(self):
        with pytest.raises(ValueError, match="joint must be non-empty"):
            GoalMatrix.from_joint(np.empty((0, 0)))

    def test_from_joint_rejects_negative(self):
        with pytest.raises(ValueError, match="joint must be non-negative"):
            GoalMatrix.from_joint(np.array([[1.0, -0.1], [0.5, 0.5]]))

    def test_from_joint_rejects_non_finite(self):
        with pytest.raises(ValueError, match="joint must contain only finite values"):
            GoalMatrix.from_joint(np.array([[1.0, np.nan], [0.5, 0.5]]))

    def test_from_joint_rejects_zero_mass(self):
        with pytest.raises(ValueError, match="joint must have positive total probability mass"):
            GoalMatrix.from_joint(np.zeros((2, 2)))


class TestImmutabilityAndMarginals:
    """Tests for the read-only contract and effective marginals."""

    def test_matrix_array_is_read_only(self):
        gm = GoalMatrix([0.5, 0.5], [0.5, 0.5])

        with pytest.raises(ValueError, match="read-only"):
            gm.matrix_array[0, 0] = 1.0

    def test_input_vectors_are_read_only(self):
        gm = GoalMatrix([0.5, 0.5], [0.5, 0.5])
        home = gm.home_goals_probs
        away = gm.away_goals_probs
        assert isinstance(home, np.ndarray)
        assert isinstance(away, np.ndarray)

        with pytest.raises(ValueError, match="read-only"):
            home[0] = 1.0
        with pytest.raises(ValueError, match="read-only"):
            away[0] = 1.0

    def test_correlation_matrix_is_read_only_but_caller_copy_is_not(self):
        correlation = np.eye(2)

        gm = GoalMatrix([0.5, 0.5], [0.5, 0.5], correlation_matrix=correlation)
        stored = gm.correlation_matrix
        assert isinstance(stored, np.ndarray)

        with pytest.raises(ValueError, match="read-only"):
            stored[0, 0] = 2.0
        assert correlation.flags.writeable

    def test_inputs_are_copied_not_aliased(self):
        """Mutating the caller's arrays after construction must not leak in."""
        home = np.array([0.5, 0.5])
        away = np.array([0.5, 0.5])
        correlation = np.eye(2)
        gm = GoalMatrix(home, away, correlation_matrix=correlation)

        home[0] = 0.9
        away[1] = 0.9
        correlation[0, 0] = 3.0

        assert np.allclose(gm.home_goals_probs, [0.5, 0.5])
        assert np.allclose(gm.away_goals_probs, [0.5, 0.5])
        assert np.allclose(gm.correlation_matrix, np.eye(2))

    def test_marginals_sum_to_one(self):
        gm = GoalMatrix([0.2, 0.5, 0.3], [0.3, 0.4, 0.3])

        assert math.isclose(float(np.sum(gm.home_marginals)), 1.0, rel_tol=1e-12)
        assert math.isclose(float(np.sum(gm.away_marginals)), 1.0, rel_tol=1e-12)

    def test_effective_marginals_differ_after_reweighting(self):
        """Input vectors are construction inputs, not always final marginals."""
        correlation = np.array([[1.0, 9.0], [1.0, 1.0]])

        gm = GoalMatrix([0.5, 0.5], [0.5, 0.5], correlation_matrix=correlation)

        assert not np.allclose(gm.home_goals_probs, gm.home_marginals)
        assert math.isclose(float(np.sum(gm.home_marginals)), 1.0, rel_tol=1e-12)
        assert math.isclose(float(np.sum(gm.away_marginals)), 1.0, rel_tol=1e-12)


class TestProbabilityInvariants:
    """Invariants that every properly built score matrix must satisfy."""

    def test_matrix_is_normalized(self):
        gm = GoalMatrix([0.2, 0.5, 0.3], [0.3, 0.4, 0.3])

        assert math.isclose(float(np.sum(gm.matrix_array)), 1.0, rel_tol=1e-12)

    def test_1x2_sums_to_one(self):
        gm = GoalMatrix([0.2, 0.5, 0.3], [0.3, 0.4, 0.3])
        probas = gm.return_probas()

        assert math.isclose(
            probas.proba_home + probas.proba_draw + probas.proba_away, 1.0, rel_tol=1e-12
        )

    def test_home_away_symmetry(self):
        home_probs = [0.1, 0.3, 0.4, 0.2]
        away_probs = [0.2, 0.3, 0.35, 0.15]

        direct = GoalMatrix(home_probs, away_probs)
        swapped = GoalMatrix(away_probs, home_probs)

        direct_probas = direct.return_probas()
        swapped_probas = swapped.return_probas()
        assert math.isclose(direct_probas.proba_home, swapped_probas.proba_away, rel_tol=1e-12)
        assert math.isclose(direct_probas.proba_draw, swapped_probas.proba_draw, rel_tol=1e-12)
        assert math.isclose(direct_probas.proba_away, swapped_probas.proba_home, rel_tol=1e-12)
        assert math.isclose(
            direct.probability_both_teams_scores(),
            swapped.probability_both_teams_scores(),
            rel_tol=1e-12,
        )
        assert np.allclose(direct.total_goals_probs(), swapped.total_goals_probs())

    def test_asian_handicap_mirror_symmetry(self):
        home_probs = [0.1, 0.3, 0.4, 0.2]
        away_probs = [0.2, 0.3, 0.35, 0.15]

        direct = GoalMatrix(home_probs, away_probs)
        swapped = GoalMatrix(away_probs, home_probs)

        for handicap in (-0.75, -0.5, 0.0, 0.25, 0.5):
            mirrored = direct.asian_handicap_settlement(handicap).reversed()
            assert swapped.asian_handicap_settlement(-handicap) == pytest.approx(mirrored)

    def test_double_chance_counts_each_outcome_twice(self):
        gm = GoalMatrix([0.2, 0.5, 0.3], [0.3, 0.4, 0.3])

        p_1x, p_x2, p_12 = gm.double_chance()

        assert math.isclose(p_1x + p_x2 + p_12, 2.0, rel_tol=1e-12)

    def test_btts_complement_identity(self):
        gm = GoalMatrix([0.2, 0.5, 0.3], [0.3, 0.4, 0.3])

        p_home_zero = float(np.sum(gm.matrix_array[0, :]))
        p_away_zero = float(np.sum(gm.matrix_array[:, 0]))
        p_zero_zero = float(gm.matrix_array[0, 0])
        expected = 1.0 - p_home_zero - p_away_zero + p_zero_zero

        assert math.isclose(gm.probability_both_teams_scores(), expected, rel_tol=1e-12)

    def test_total_goals_distribution_sums_to_one(self):
        gm = GoalMatrix([0.2, 0.5, 0.3], [0.3, 0.4, 0.3])

        totals = gm.total_goals_probs()

        assert totals.shape == (5,)
        assert math.isclose(float(np.sum(totals)), 1.0, rel_tol=1e-12)


class TestGenericTotals:
    """Tests for the arbitrary-line total-goals API."""

    def test_shortcuts_match_generic_api(self):
        gm = GoalMatrix([0.3, 0.3, 0.2, 0.2], [0.3, 0.3, 0.2, 0.2])

        assert math.isclose(gm.less_15_goals(), gm.under_probability(1.5), rel_tol=1e-12)
        assert math.isclose(gm.more_15_goals(), gm.over_probability(1.5), rel_tol=1e-12)
        assert math.isclose(gm.less_25_goals(), gm.under_probability(2.5), rel_tol=1e-12)
        assert math.isclose(gm.more_25_goals(), gm.over_probability(2.5), rel_tol=1e-12)

    def test_under_push_over_partition(self):
        gm = GoalMatrix([0.3, 0.3, 0.2, 0.2], [0.3, 0.3, 0.2, 0.2])

        for line in (0.0, 0.5, 1.25, 1.5, 2.0, 2.25, 2.5, 2.75, 3.0):
            total = (
                gm.under_probability(line) + gm.push_probability(line) + gm.over_probability(line)
            )
            assert math.isclose(total, 1.0, rel_tol=1e-12), line

    def test_over_probability_is_never_negative(self):
        """Over reads the Under settlement's losses, never ``1 - under - push``."""
        gm = GoalMatrix.from_joint([[5.0, 4.0], [1.0, 0.0]])

        assert gm.over_probability(1.5) == 0.0

    def test_over_probability_keeps_tiny_mass(self):
        """Mass far below float precision must not be cancelled away."""
        gm = GoalMatrix.from_joint([[1.0, 1e-18], [0.0, 0.0]])

        assert gm.over_probability(0.5) == pytest.approx(1e-18, abs=0.0)

    def test_quarter_line_splits_the_stake(self):
        gm = GoalMatrix([0.3, 0.3, 0.2, 0.2], [0.3, 0.3, 0.2, 0.2])

        assert math.isclose(
            gm.under_probability(2.25),
            0.5 * (gm.under_probability(2.0) + gm.under_probability(2.5)),
            rel_tol=1e-12,
        )
        assert math.isclose(
            gm.under_probability(2.75),
            0.5 * (gm.under_probability(2.5) + gm.under_probability(3.0)),
            rel_tol=1e-12,
        )

    def test_push_probability_only_on_integer_lines(self):
        gm = GoalMatrix([0.3, 0.3, 0.2, 0.2], [0.3, 0.3, 0.2, 0.2])
        m = gm.matrix_array
        expected = m[0, 2] + m[1, 1] + m[2, 0]

        assert math.isclose(gm.push_probability(2.0), expected, rel_tol=1e-12)
        assert math.isclose(gm.push_probability(2.5), 0.0, abs_tol=1e-12)

    def test_total_goals_distribution_matches_direct_sums(self):
        gm = GoalMatrix([0.1, 0.2, 0.7], [0.3, 0.3, 0.4])
        m = gm.matrix_array
        expected = np.array(
            [
                m[0, 0],
                m[0, 1] + m[1, 0],
                m[0, 2] + m[1, 1] + m[2, 0],
                m[1, 2] + m[2, 1],
                m[2, 2],
            ]
        )

        assert np.allclose(gm.total_goals_probs(), expected)

    def test_total_goals_settlement_quarter_line(self):
        gm = GoalMatrix([0.3, 0.3, 0.2, 0.2], [0.3, 0.3, 0.2, 0.2])
        m = gm.matrix_array

        settlement = gm.total_goals_settlement(2.25)

        assert isinstance(settlement, LineSettlementProbabilities)
        assert math.isclose(settlement.win, m[0, 0] + m[0, 1] + m[1, 0], rel_tol=1e-12)
        assert math.isclose(settlement.half_win, m[0, 2] + m[1, 1] + m[2, 0], rel_tol=1e-12)
        assert math.isclose(settlement.push, 0.0, abs_tol=1e-12)
        assert math.isclose(settlement.half_loss, 0.0, abs_tol=1e-12)
        assert math.isclose(settlement.loss, 1.0 - settlement.win - settlement.half_win)

    def test_total_goals_settlement_integer_line(self):
        gm = GoalMatrix([0.3, 0.3, 0.2, 0.2], [0.3, 0.3, 0.2, 0.2])
        m = gm.matrix_array

        settlement = gm.total_goals_settlement(2.0)

        assert math.isclose(settlement.push, m[0, 2] + m[1, 1] + m[2, 0], rel_tol=1e-12)
        assert math.isclose(settlement.half_win, 0.0, abs_tol=1e-12)
        assert math.isclose(settlement.half_loss, 0.0, abs_tol=1e-12)

    def test_total_goals_settlement_upper_whole_line(self):
        """For 2.75 the whole line is the upper split (3.0), not the lower one."""
        gm = GoalMatrix([0.3, 0.3, 0.2, 0.2], [0.3, 0.3, 0.2, 0.2])
        totals = gm.total_goals_probs()

        settlement = gm.total_goals_settlement(2.75)

        assert math.isclose(settlement.win, float(np.sum(totals[:3])), rel_tol=1e-12)
        assert math.isclose(settlement.half_win, 0.0, abs_tol=1e-12)
        assert math.isclose(settlement.push, 0.0, abs_tol=1e-12)
        assert math.isclose(settlement.half_loss, totals[3], rel_tol=1e-12)
        assert math.isclose(settlement.loss, float(np.sum(totals[4:])), rel_tol=1e-12)
        assert math.isclose(gm.push_probability(2.75), 0.5 * totals[3], rel_tol=1e-12)
        assert math.isclose(
            gm.over_probability(2.75),
            float(np.sum(totals[4:])) + 0.5 * totals[3],
            rel_tol=1e-12,
        )

    def test_generic_markets_use_the_joint_matrix(self):
        """Correlated scorelines must not be reduced to the input marginals."""
        correlation = np.array([[1.0, 9.0], [1.0, 1.0]])
        gm = GoalMatrix([0.5, 0.5], [0.5, 0.5], correlation_matrix=correlation)
        totals = gm.total_goals_probs()

        assert np.allclose(totals, [1 / 12, 10 / 12, 1 / 12])
        assert math.isclose(gm.under_probability(1.5), float(np.sum(totals[:2])))
        assert math.isclose(gm.under_probability(1.25), totals[0] + 0.5 * totals[1])
        settlement = gm.asian_handicap_settlement(0.25)
        assert math.isclose(settlement.win, 1 / 12)
        assert math.isclose(settlement.half_win, 2 / 12)
        assert math.isclose(settlement.loss, 9 / 12)

    def test_line_must_be_a_multiple_of_quarter(self):
        gm = GoalMatrix([0.5, 0.5], [0.5, 0.5])

        with pytest.raises(ValueError, match="multiple of 0.25"):
            gm.under_probability(2.1)

    def test_line_must_be_finite(self):
        gm = GoalMatrix([0.5, 0.5], [0.5, 0.5])

        with pytest.raises(ValueError, match="line must be finite"):
            gm.under_probability(np.inf)

    def test_line_must_be_non_negative(self):
        gm = GoalMatrix([0.5, 0.5], [0.5, 0.5])

        with pytest.raises(ValueError, match="total-goals line must be non-negative"):
            gm.under_probability(-0.5)

    def test_line_must_be_supported_by_the_matrix(self):
        gm = GoalMatrix([0.5, 0.5], [0.5, 0.5])

        with pytest.raises(ValueError, match="supports up to 2"):
            gm.under_probability(2.5)

    def test_line_within_tolerance_of_an_integer_is_snapped(self):
        """A line a rounding error above the boundary uses the boundary line."""
        gm = GoalMatrix([0.5, 0.5], [0.5, 0.5])

        assert math.isclose(
            gm.under_probability(2.0 + 1e-10),
            gm.under_probability(2.0),
            rel_tol=1e-12,
        )

    def test_line_overflow_raises_value_error(self):
        gm = GoalMatrix([0.5, 0.5], [0.5, 0.5])

        with pytest.raises(ValueError, match="line is too large"):
            gm.under_probability(1e308)

    def test_one_by_one_matrix_zero_line(self):
        gm = GoalMatrix([1.0], [1.0])

        assert math.isclose(gm.under_probability(0.0), 0.0, abs_tol=1e-12)
        assert math.isclose(gm.push_probability(0.0), 1.0, rel_tol=1e-12)
        assert math.isclose(gm.over_probability(0.0), 0.0, abs_tol=1e-12)
        with pytest.raises(ValueError, match="supports up to 0"):
            gm.under_probability(0.25)


class TestAsianHandicapSettlement:
    """Tests for the stake-aware Asian handicap API."""

    def test_whole_and_half_lines_match_result_probabilities(self):
        gm = GoalMatrix([0.3, 0.3, 0.2, 0.2], [0.3, 0.3, 0.2, 0.2])

        for handicap in (-1.5, -0.5, 0.0, 0.5, 1.5):
            result = gm.asian_handicap_results(handicap)
            settlement = gm.asian_handicap_settlement(handicap)

            assert math.isclose(settlement.win, result.proba_home, rel_tol=1e-12)
            assert math.isclose(settlement.push, result.proba_draw, rel_tol=1e-12)
            assert math.isclose(settlement.loss, result.proba_away, rel_tol=1e-12)
            assert math.isclose(settlement.half_win, 0.0, abs_tol=1e-12)
            assert math.isclose(settlement.half_loss, 0.0, abs_tol=1e-12)

    def test_quarter_line_half_win(self):
        """A draw on +0.25 is half a win and half a push."""
        gm = GoalMatrix([0.6, 0.4], [0.6, 0.4])

        settlement = gm.asian_handicap_settlement(0.25)

        assert math.isclose(settlement.win, 0.24, rel_tol=1e-12)
        assert math.isclose(settlement.half_win, 0.36 + 0.16, rel_tol=1e-12)
        assert math.isclose(settlement.push, 0.0, abs_tol=1e-12)
        assert math.isclose(settlement.half_loss, 0.0, abs_tol=1e-12)
        assert math.isclose(settlement.loss, 0.24, rel_tol=1e-12)

    def test_quarter_line_half_loss(self):
        """Losing by one on +0.75 is half a loss and half a push."""
        gm = GoalMatrix([0.6, 0.4], [0.6, 0.4])

        settlement = gm.asian_handicap_settlement(0.75)

        assert math.isclose(settlement.win, 0.36 + 0.24 + 0.16, rel_tol=1e-12)
        assert math.isclose(settlement.half_win, 0.0, abs_tol=1e-12)
        assert math.isclose(settlement.push, 0.0, abs_tol=1e-12)
        assert math.isclose(settlement.half_loss, 0.24, rel_tol=1e-12)
        assert math.isclose(settlement.loss, 0.0, abs_tol=1e-12)

    def test_quarter_line_full_loss_on_two_goal_margin(self):
        """Away by two goals is a full loss on +0.75, not a half loss."""
        gm = GoalMatrix([0.1, 0.2, 0.7], [0.1, 0.2, 0.7])
        m = gm.matrix_array
        expected_loss = m[0, 2]
        expected_half_loss = m[0, 1] + m[1, 2]

        settlement = gm.asian_handicap_settlement(0.75)

        assert math.isclose(settlement.loss, expected_loss, rel_tol=1e-12)
        assert math.isclose(settlement.half_loss, expected_half_loss, rel_tol=1e-12)
        assert math.isclose(
            settlement.win,
            1.0 - expected_loss - expected_half_loss,
            rel_tol=1e-12,
        )

    def test_settlement_always_sums_to_one(self):
        gm = GoalMatrix([0.3, 0.3, 0.2, 0.2], [0.3, 0.3, 0.2, 0.2])

        for handicap in (-1.75, -1.5, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.5):
            settlement = gm.asian_handicap_settlement(handicap)
            total = (
                settlement.win
                + settlement.half_win
                + settlement.push
                + settlement.half_loss
                + settlement.loss
            )
            assert math.isclose(total, 1.0, rel_tol=1e-12), handicap

    def test_handicap_must_be_a_multiple_of_quarter(self):
        gm = GoalMatrix([0.5, 0.5], [0.5, 0.5])

        with pytest.raises(ValueError, match="multiple of 0.25"):
            gm.asian_handicap_settlement(0.1)

    def test_reversed_swaps_the_sides(self):
        settlement = LineSettlementProbabilities(
            win=0.1, half_win=0.2, push=0.3, half_loss=0.25, loss=0.15
        )

        reversed_settlement = settlement.reversed()

        assert reversed_settlement == LineSettlementProbabilities(
            win=0.15, half_win=0.25, push=0.3, half_loss=0.2, loss=0.1
        )
