GoalMatrix cookbook
===================

:class:`~footix.models.score_matrix.GoalMatrix` wraps a joint distribution
over scores ``(home_goals, away_goals)``. It is the output of
:class:`~footix.models.basic_poisson.PoissonModel.predict` and the building
block for every market probability in footix.

Build a matrix from two marginal goal distributions (here Poisson PMFs with
expected goals 1.5 and 1.2, truncated at 20 scorelines per team):

.. testcode::

   from footix.models.score_matrix import GoalMatrix
   from footix.models.utils import poisson_proba

   gm = GoalMatrix(
       home_goals_probs=poisson_proba(lambda_param=1.5, k=20),
       away_goals_probs=poisson_proba(lambda_param=1.2, k=20),
   )

The input vectors are validated (finite, non-negative, same length,
positive mass) and normalized to sum to 1.

Build from a joint distribution
-------------------------------

When a model already produces a joint score matrix (for example the
posterior-predictive matrix of :class:`~footix.models.bayesian.BayesianModel`),
pass it to :meth:`~footix.models.score_matrix.GoalMatrix.from_joint` instead of
reconstructing it from two marginals:

.. testcode::

   import numpy as np

   joint = np.outer(
       poisson_proba(lambda_param=1.5, k=20),
       poisson_proba(lambda_param=1.2, k=20),
   )
   gm_joint = GoalMatrix.from_joint(joint)
   print(np.allclose(gm_joint.matrix_array, joint))

.. testoutput::

   True

The joint matrix is normalized to unit mass, and ``home_marginals`` /
``away_marginals`` are its row and column sums.

Input marginals vs effective marginals
--------------------------------------

``home_goals_probs`` and ``away_goals_probs`` are the normalized vectors used
to build the matrix. A ``correlation_matrix`` reweights scorelines, so those
vectors are not necessarily the marginals of the final matrix; read
``home_marginals`` and ``away_marginals`` for the effective marginals. The
stored arrays (``matrix_array``, the input vectors and ``correlation_matrix``)
are read-only; derived properties return fresh arrays.

.. testcode::

   print(f"Home marginals sum: {gm.home_marginals.sum():.4f}")
   print(f"Away marginals sum: {gm.away_marginals.sum():.4f}")

.. testoutput::

   Home marginals sum: 1.0000
   Away marginals sum: 1.0000

1X2 probabilities
-----------------

.. testcode::

   probas = gm.return_probas()
   print(f"Home: {probas.proba_home:.4f} Draw: {probas.proba_draw:.4f} Away: {probas.proba_away:.4f}")

.. testoutput::

   Home: 0.4415 Draw: 0.2548 Away: 0.3037

Most probable score
-------------------

.. testcode::

   print(gm.get_probable_score())

.. testoutput::

   (1, 1)

Over / Under goals
------------------

.. testcode::

   print(f"Under 1.5: {gm.less_15_goals():.4f}  Over 1.5: {gm.more_15_goals():.4f}")
   print(f"Under 2.5: {gm.less_25_goals():.4f}  Over 2.5: {gm.more_25_goals():.4f}")

.. testoutput::

   Under 1.5: 0.2487  Over 1.5: 0.7513
   Under 2.5: 0.4936  Over 2.5: 0.5064

Every other multiple-of-0.25 line goes through ``under_probability``,
``over_probability`` and ``push_probability``. Quarter lines split the stake
across the two neighbouring lines; integer lines can push, so the three
probabilities still sum to 1:

.. testcode::

   print(f"Under 2.25: {gm.under_probability(2.25):.4f}  Over 2.25: {gm.over_probability(2.25):.4f}")
   print(f"Push on the 2.25 line: {gm.push_probability(2.25):.4f}")
   print(f"Push on the 2.0 line: {gm.push_probability(2.0):.4f}")
   totals = gm.total_goals_probs()
   print(f"Total-goals bins: {totals.shape[0]} (sum {totals.sum():.4f})")

.. testoutput::

   Under 2.25: 0.3711  Over 2.25: 0.5064
   Push on the 2.25 line: 0.1225
   Push on the 2.0 line: 0.2450
   Total-goals bins: 39 (sum 1.0000)

Both teams to score
-------------------

.. testcode::

   print(f"BTTS: {gm.probability_both_teams_scores():.4f}")

.. testoutput::

   BTTS: 0.5429

Double chance
-------------

.. testcode::

   one_x, x_two, one_two = gm.double_chance()
   print(f"1X: {one_x:.4f}  X2: {x_two:.4f}  12: {one_two:.4f}")

.. testoutput::

   1X: 0.6963  X2: 0.5585  12: 0.7452

Asian handicap
--------------

Handicaps are applied to the home team's goal count. A half-line handicap
(e.g. -0.5) removes the draw outcome:

.. testcode::

   ah = gm.asian_handicap_results(handicap=-0.5)
   print(f"AH -0.5 Home: {ah.proba_home:.4f} Draw: {ah.proba_draw:.4f} Away: {ah.proba_away:.4f}")

.. testoutput::

   AH -0.5 Home: 0.4415 Draw: 0.0000 Away: 0.5585

A zero handicap reproduces the 1X2 probabilities:

.. testcode::

   ah0 = gm.asian_handicap_results(handicap=0.0)
   print(f"AH 0 Home: {ah0.proba_home:.4f} Draw: {ah0.proba_draw:.4f} Away: {ah0.proba_away:.4f}")

.. testoutput::

   AH 0 Home: 0.4415 Draw: 0.2548 Away: 0.3037

Quarter lines split the stake between the two neighbouring half/whole lines, so
``asian_handicap_results`` only describes the adjusted scoreline. Use
``asian_handicap_settlement`` to get the five stake-aware outcomes:

.. testcode::

   settlement = gm.asian_handicap_settlement(0.25)
   print(
       f"AH +0.25 win={settlement.win:.4f} half_win={settlement.half_win:.4f} "
       f"push={settlement.push:.4f} half_loss={settlement.half_loss:.4f} "
       f"loss={settlement.loss:.4f}"
   )

.. testoutput::

   AH +0.25 win=0.4415 half_win=0.2548 push=0.0000 half_loss=0.0000 loss=0.3037

Visualize the matrix
--------------------

.. plot::

   from footix.models.score_matrix import GoalMatrix
   from footix.models.utils import poisson_proba

   gm = GoalMatrix(
       home_goals_probs=poisson_proba(lambda_param=1.5, k=20),
       away_goals_probs=poisson_proba(lambda_param=1.2, k=20),
   )
   gm.visualize()

Caveats
-------

* Scorelines above ``n_goals - 1`` are not represented: the matrix is
  truncated, so market probabilities are renormalized over the supported
  range.
* ``less_15_goals`` needs at least 2 scorelines per team,
  ``less_25_goals`` at least 3 — ``GoalMatrix`` raises otherwise. The generic
  total-goals API raises when the line is not a multiple of 0.25 or exceeds
  the maximum total represented by the matrix, ``2 * (n - 1)``.
* An optional ``correlation_matrix`` (non-negative, same shape) can
  reweight scorelines element-wise before renormalization.
* Every exposed array is read-only. Build a new ``GoalMatrix`` (or use
  :meth:`~footix.models.score_matrix.GoalMatrix.from_joint`) instead of
  mutating an existing instance.
