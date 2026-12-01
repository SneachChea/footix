# Prediction JSON export

Implemented in `footix.data_io.prediction_export`. Turns model predictions
into JSON-ready records with distributions, confidence and a 5x5 score matrix.

## The model protocol — BayesianModel only

`PredictionExportModel` requires **both**:

- `predict(home_team, away_team) -> GoalMatrix`
- `get_samples(home_team, away_team) -> SampleProbaResult` (posterior draws)

`BayesianModel` satisfies both. **`PoissonModel` and `EloDavidson` do not
implement `get_samples` — the model-based helper rejects them** (Poisson
callers can still report `GoalMatrix.return_probas()`; Elo's `predict()`
already returns a `ProbaResult`). The artifact-based helper below accepts
any supplied matrices and samples, whatever produced them.

## High-level API

```python
import json
from pathlib import Path

from footix.data_io.prediction_export import export_prediction_records_from_model
from footix.models.bayesian import BayesianModel

bayesian_model = BayesianModel(n_goals=10)
bayesian_model.fit(                    # train = the quickstart's training frame
    X_train=train,
    sample_kwargs={"draws": 500, "tune": 500, "chains": 4, "cores": 4},
)
fixtures = [
    {"home_team": "Lens", "away_team": "Monaco", "kickoff": "2026-01-15T20:45:00+01:00"},
]

records, errors = export_prediction_records_from_model(
    model=bayesian_model,
    fixtures=fixtures,
    payload_metadata={"league": "FRA Ligue 1", "league_url": None},
    team_normalizer=None,       # callable(str) -> str, applied to fixture names
    confidence_gamma=0.7,       # confidence curve shape; None = raw confidence
)
Path("prediction_export.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
Path("prediction_export_errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
```

`predict_kwargs` / `sample_kwargs` forward extra arguments to
`predict` / `get_samples` when supplied.

Already computed the predictions? Build records from artifacts instead — both
maps are keyed by `"Home - Away"`:

```python
from footix.data_io.prediction_export import build_prediction_records_from_predictions

# goal_matrix / sample_result: e.g. bayesian_model.predict(...) and
# bayesian_model.get_samples(...) for the same fixture.
records, errors = build_prediction_records_from_predictions(
    fixtures=fixtures,
    goal_matrices={"Lens - Monaco": goal_matrix},
    samples={"Lens - Monaco": sample_result},
    payload_metadata={"league": "FRA Ligue 1"},
)
```

## Fixture dicts

Each fixture mapping needs:

- `home_team` / `away_team` (aliases `team_home`/`home` and
  `team_away`/`away` are accepted)
- a kickoff, resolved from `kickoff_paris`, `kickoff` or `datetime` (there is
  a fallback when missing)
- optional `gameweek` / `game_week`

## Record schema

Records are sorted by `kickoff`:

- `id` — `"{league-slug}-{home-slug}-{away-slug}-{kickoff-date}"`
- `league`, `kickoff` (ISO), `home_team`, `away_team`
- `prediction`: `home_win_prob`, `draw_prob`, `away_win_prob`
  (normalized to sum ~1), `confidence_score` (0-1, rounded to 2 decimals,
  from posterior draws via `confidence_1x2_from_samples` shaped by
  `confidence_curve`)
- `home_distribution` / `draw_distribution` / `away_distribution` —
  KDE-smoothed from the posterior samples, length 20, normalized
- `distribution_bins` — length 21
- `score_matrix` — forced 5x5 (truncated/padded from the `GoalMatrix`)
- `gameweek` when the fixture carries one

## Errors

Invalid matches are excluded from `records` and reported in `errors` as
`{"match": ..., "error": ...}`. Common causes:

- missing posterior samples (a model without `get_samples`, e.g. PoissonModel)
- team-name mismatch between fixtures and the fitted model — pass a
  `team_normalizer` backed by `TeamNameResolver`, or normalize the fixtures
  beforehand
- probabilities that do not sum to 1 after sanitization

Three contract details:

- **A missing kickoff never rejects a fixture**: it falls back to the payload
  metadata, then to the current time.
- **`len(errors)` is not the rejected-match count**: one failed fixture can
  produce several entries (the predict/sample loop and the record builder
  each report it). Count rejected matches as `len(fixtures) - len(records)`.
- **A raising `team_normalizer` aborts the whole batch** — it runs outside
  the per-match error handling. Make it total (return the input unchanged on
  no match) instead of raising.

Persist `records` and `errors` as two separate JSON files.
