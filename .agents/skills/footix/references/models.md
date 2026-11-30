# footix models, markets and evaluation

Every model follows the same discipline: fit on a date-sorted DataFrame of
past matches, predict one fixture at a time.

Examples below continue the quickstart from `SKILL.md`: `dataset` is the
loaded, date-sorted DataFrame and `train = dataset.iloc[:-9]`.

Required training columns per model (the fit decorators enforce them):

| Model | Required columns |
|-------|------------------|
| `PoissonModel` | `home_team`, `away_team`, `fthg`, `ftag`, `ftr` |
| `BayesianModel` | `home_team`, `away_team`, `fthg`, `ftag` |
| `EloDavidson` (via `EloDataReader`) | `date`, `home_team`, `away_team`, `fthg`, `ftag`, `ftr` |

`ftr` (`"H"` / `"D"` / `"A"`) is the realized outcome: Elo updates its ratings
on it, and `PoissonModel.fit` requires the column even though its likelihood
only uses the goals.

## PoissonModel — fast maximum-likelihood baseline

```python
from footix.models.basic_poisson import PoissonModel

model = PoissonModel(n_teams=18, n_goals=20)
model.fit(X_train=train)                # ftr is required too -- see the table above
gm = model.predict(home_team="Lens", away_team="Monaco")  # -> GoalMatrix
```

- `n_goals` keeps scorelines 0..n_goals-1 and renormalizes the matrix; larger
  is more accurate, 20 is a sane default.
- `fit` raises if the number of distinct teams differs from `n_teams`.
- `predict` raises on teams not seen during `fit`.
- `goal_expectation(home_team_id, away_team_id)` returns expected goal rates
  and takes **team ids**, not names; build the mapping with
  `model.mapping_team_index(teams: pd.Series) -> dict[str, int]`.
- `model.print_parameters()` prints attack/defence parameters.

## BayesianModel — hierarchical posterior (slower, richer)

```python
from footix.models.bayesian import BayesianModel

model = BayesianModel(n_goals=10)       # n_teams inferred at first fit
model.fit(
    X_train=train,
    sample_kwargs={"draws": 500, "tune": 500, "chains": 4, "cores": 4},  # pm.sample kwargs
)
```

- MCMC via PyMC — budget minutes, and always check
  `model.get_diagnostics()` (a dict of convergence diagnostics) after `fit`.
- `predict(home_team, away_team)` returns a `GoalMatrix` of posterior
  predictive means.
- `get_samples(home_team, away_team)` returns a `SampleProbaResult` with
  **per-draw** home/draw/away probability arrays — this is what the
  confidence metrics and the JSON export consume. Cached per match.
- `get_market_samples(home_team, away_team, market)` with
  `market in ("1X2", "O/U2.5")` (aliases `"O2.5"`, `"U2.5"`) returns
  `(n_draws, n_outcomes)`.
- `get_market_samples_batch(matches, market)` returns
  `(n_draws, n_matches, n_outcomes)` where axis 0 is the **shared posterior
  draw** — use it to build correlated portfolio scenarios.
- `posterior_predictive_distribution(home_team, away_team)` returns the
  `n_goals x n_goals` joint posterior predictive matrix.
- `goal_expectation(home_id, away_id)` returns posterior mean rates
  `E[lambda | D]` (ids, not names).
- Refitting drops all cached predictions; a failed fit restores the previous
  posterior.
- `use_stats=True` enables the experimental shots/SOT/corners channels —
  not part of the baseline; avoid unless asked.

## EloDavidson — chronological ratings

```python
from footix.data_io.data_reader import EloDataReader
from footix.models.elo import EloDavidson

model = EloDavidson(
    n_teams=18,
    k0=75,              # base K-factor
    lambd=0.1,          # K scales with goal difference: K = k0 * (1 + gamma)**lambd
    sigma=400,          # rating scale
    agnostic_probs=(0.45, 0.25, 0.30),  # league-average H/D/A that centers the model
)
model.fit(X_train=train)            # DataFrame or EloDataReader; MUST be date-sorted
probas = model.predict(home_team="Lens", away_team="Monaco")  # -> ProbaResult
```

- Ratings live in `model.championnat: dict[str, EloTeam]`; `print(model)`
  renders the table, strongest first.
- Sanity-check the ranking against reality with
  `footix.metrics.standings.compute_standings(train)`.
- Order matters: `EloDavidson` replays the season chronologically, unlike the
  likelihood-based models.

## OutcomeCalibrator — causal 1X2 temperature-and-bias calibration

```python
import numpy as np

from footix.models.calibration import OutcomeCalibrator

rng = np.random.default_rng(0)
past_probs = rng.dirichlet([2, 2, 2], size=120)  # past OUT-OF-SAMPLE forecasts, (n, 3)
past_outcomes = rng.integers(0, 3, size=120)     # realized outcomes, H=0/D=1/A=2

calibrator = OutcomeCalibrator(warmup=50, reg=1e-2)
calibrator.accumulate(probs=past_probs, outcomes=past_outcomes)
calibrator.fit()                                  # no-op before `warmup` observations
calibrated = calibrator.apply(past_probs[-1])     # (3,) or (..., 3), same shape back
```

- `tau=1.0`, `bias=0` is the identity: an unfitted calibrator changes nothing.
- The accumulated forecasts must themselves be **out-of-sample** —
  calibrating on in-sample forecasts calibrates the leak, not the model.

## GoalMatrix — every market off one score matrix

Constructors:

- `GoalMatrix(home_goals_probs=..., away_goals_probs=...)` — independent
  marginals.
- `GoalMatrix.from_joint(joint)` — from an `n_goals x n_goals` joint matrix,
  preserving score-level covariance.

Markets:

| Method | Returns |
|--------|---------|
| `return_probas()` | `ProbaResult(proba_home, proba_draw, proba_away)` |
| `get_probable_score()` | `(home_goals, away_goals)` |
| `double_chance()` | `(p_1X, p_X2, p_12)` — home-or-draw, draw-or-away, home-or-away |
| `probability_both_teams_scores()` | BTTS probability |
| `total_goals_probs()` | distribution of total goals, index 0..`2*(n-1)` |
| `under_probability(line)` / `over_probability(line)` / `push_probability(line)` | expected winning / pushed stake fractions; they sum to 1 |
| `less_15_goals()`, `more_15_goals()`, `less_25_goals()`, `more_25_goals()` | shortcuts for `under/over_probability(1.5 or 2.5)` |
| `total_goals_settlement(line)` | `LineSettlementProbabilities` for the Under side |
| `asian_handicap_results(handicap)` | `ProbaResult` on the score adjusted by the handicap (added to the home team) |
| `asian_handicap_settlement(handicap)` | `LineSettlementProbabilities` for the home side; `.reversed()` gives the away side |
| `visualize(n_goals=5)` | matplotlib `Figure` |
| `.joint`, `.home_marginals`, `.away_marginals` | raw arrays |

Total-goals lines must be non-negative multiples of 0.25; handicap lines may
be negative (the quickstart uses -1.5 and -0.25). Both must be representable
by the matrix size (a 20x20 matrix supports totals up to 38).

`LineSettlementProbabilities` fields: `win`, `half_win`, `push`, `half_loss`,
`loss` — mutually exclusive, sum to 1. Whole and half lines only use
`win/push/loss`; quarter lines split the stake and produce half outcomes.

## footix.metrics — evaluation

```python
from footix.metrics import (
    accuracy, brier_score, confidence_1x2_from_samples, incertity, log_loss, rps, zscore,
)
```

- Point metrics — `rps`, `log_loss`, `brier_score`, `accuracy`, `incertity` —
  all take `(probas, outcome_idx)` with outcome indices H=0, D=1, A=2.
  `probas` is any sequence summing to 1, including a `ProbaResult`.
- `zscore(probas, rps_observed, n_iter=10_000, seed=None)` returns
  `RPSResult(z_score, mean, std_dev)` — how many standard deviations the
  observed RPS sits from a perfect-forecast Monte Carlo distribution.
- Posterior confidence: `confidence_1x2_from_samples(SampleProbaResult)` →
  `ConfidenceComponents` (`.confidence`), shaped by
  `footix.metrics.confidence_curve(x, gamma)`.
