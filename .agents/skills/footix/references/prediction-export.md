# Prediction JSON export

Implemented in `footix.data_io.prediction_export`. Turns model predictions
into JSON-ready records with distributions, confidence and a 5x5 score matrix.

## The model protocol — BayesianModel only

`PredictionExportModel` requires **both**:

- `predict(home_team, away_team) -> GoalMatrix`
- `get_samples(home_team, away_team) -> SampleProbaResult` (posterior draws)

`BayesianModel` satisfies both. **`PoissonModel` and `EloDavidson` do not
implement `get_samples` and cannot be exported** — attempting it puts every
match in the errors list. For point-probability models, report
`return_probas()` directly instead.

## High-level API

```python
import json
from pathlib import Path

from footix.data_io.prediction_export import export_prediction_records_from_model

records, errors = export_prediction_records_from_model(
    model=model,                    # fitted BayesianModel
    fixtures=fixtures,              # list of fixture dicts, see below
    payload_metadata={"league": "FRA Ligue 1", "league_url": None},
    team_normalizer=None,           # callable(str) -> str, applied to fixture names
    predict_kwargs=None,             # extra kwargs forwarded to model.predict
    sample_kwargs=None,             # extra kwargs forwarded to model.get_samples
    confidence_gamma=0.7,            # confidence curve shape; None = raw confidence
)
Path("prediction_export.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
Path("prediction_export_errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
```

Already computed the predictions? Build records from artifacts instead — both
maps are keyed by `"Home - Away"`:

```python
from footix.data_io.prediction_export import build_prediction_records_from_predictions

records, errors = build_prediction_records_from_predictions(
    fixtures=fixtures,
    goal_matrices={"St Etienne - Monaco": goal_matrix},
    samples={"St Etienne - Monaco": sample_result},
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

Invalid matches are excluded from `records` and returned in `errors` as
`{"match": ..., "error": ...}`. Common causes:

- missing posterior samples (model without `get_samples`)
- team-name mismatch between fixtures and the fitted model — pass a
  `team_normalizer` backed by `TeamNameResolver`, or normalize the fixtures
  beforehand
- missing kickoff, or probabilities that do not sum to 1

Persist `records` and `errors` as two separate JSON files and always report
how many matches were rejected.
