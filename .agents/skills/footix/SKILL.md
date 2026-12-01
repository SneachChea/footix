---
name: footix
description: Predict football (soccer) matches, analyze betting value and manage a bankroll with the pyfootix Python package (imported as footix). Use when the user wants to train or apply a match-outcome model (Poisson, hierarchical Bayesian, Elo Davidson), read 1X2 / over-under / Asian handicap / double-chance / BTTS probabilities from a score matrix, evaluate or calibrate forecasts (RPS, log loss, Brier, z-score), scrape football results or upcoming fixtures (football-data.co.uk, Understat, football-data.org, APIFootball), normalize bookmaker odds (multiplicative, power, Shin), select and size bets (edge floors, Kelly, portfolio optimisation), or export predictions to JSON.
license: MIT
compatibility: Requires Python 3.12-3.14 and the pyfootix package (uv add pyfootix / pip install pyfootix). Everything is a Python API; there is no CLI.
---

# footix — football prediction and betting analysis

## When to use this skill

Use it whenever the task involves the **pyfootix** package (imported as
`footix`): training or applying match-outcome models, reading market
probabilities, evaluating or calibrating forecasts, scraping football data,
analyzing bookmaker odds, selecting or sizing bets, or exporting predictions
to JSON.

## Setup

```bash
uv add pyfootix        # or: pip install pyfootix
```

```python
import footix
print(footix.__version__)   # confirm the install
```

## Ground rules — read before writing any code

1. **Causal training only.** Sort by `date`, train strictly on past matches,
   and evaluate only on fixtures that fall after the training cutoff. Never
   shuffle, never let the training set overlap the evaluation date.
2. **Competition keys, not provider slugs.** Use `"FRA Ligue 1"`,
   `"ENG Premier League"`, `"DEU Bundesliga 1"`, ... The source of truth is
   `footix.data_io.utils_scrapper.MAPPING_COMPETITIONS`.
3. **Team names must match the training data exactly.** Scrapers use different
   naming conventions. Resolve with `TeamNameResolver` (pass
   `interactive=False` in automation) before predicting. `predict()` raises on
   unknown teams.
4. **A held-out matchday is a smoke test, not a backtest.** Say so when
   reporting scores.
5. **The JSON export pipeline needs posterior samples** (`predict()` +
   `get_samples()`). Only `BayesianModel` implements both — `PoissonModel`
   cannot be exported.
6. **API credentials come from the environment**, never hard-coded.

## Quickstart: train a Poisson model, predict a match

```python
import pandas as pd

from footix.data_io.footballdata import ScrapFootballData
from footix.models.basic_poisson import PoissonModel

dataset = ScrapFootballData(
    competition="FRA Ligue 1",   # key from MAPPING_COMPETITIONS
    season="2024-2025",           # "2024/2025" and the compact "2425" also work;
                                   # a bare year like "2025" raises ValueError
    path="./data",                # CSV cached here; force_reload=True re-downloads
).get_fixtures()

dataset["date"] = pd.to_datetime(dataset["date"], dayfirst=True)
dataset = dataset.sort_values("date").reset_index(drop=True)

train = dataset.iloc[:-9]        # hold out the last matchday
model = PoissonModel(n_teams=18, n_goals=20)
model.fit(X_train=train)         # needs home_team, away_team, fthg, ftag, ftr

gm = model.predict(home_team="Lens", away_team="Monaco")  # a held-out fixture
probas = gm.return_probas()      # ProbaResult: proba_home / proba_draw / proba_away
```

## Read markets off the GoalMatrix

```python
gm.get_probable_score()                # (home_goals, away_goals), most likely scoreline
p_1x, p_x2, p_12 = gm.double_chance()  # home-or-draw, draw-or-away, home-or-away
gm.probability_both_teams_scores()     # BTTS
gm.under_probability(2.5)              # lines are multiples of 0.25; see also
gm.over_probability(1.5)               # less_25_goals(), more_15_goals(), ...
gm.asian_handicap_results(-1.5)        # ProbaResult, handicap added to the home score
gm.asian_handicap_settlement(-0.25)    # win / half_win / push / half_loss / loss
gm.total_goals_probs()                  # distribution of total goals
gm.visualize()                         # matplotlib figure of the joint matrix
```

## Evaluate the forecast

```python
from footix.metrics import incertity, rps, zscore

row = dataset.loc[
    (dataset["home_team"] == "Lens") & (dataset["away_team"] == "Monaco")
].iloc[-1]  # held-out fixture: 2025-05-17, after the training cutoff
outcome_idx = {"H": 0, "D": 1, "A": 2}[row["ftr"]]
observed_rps = rps(probas=probas, outcome_idx=outcome_idx)      # lower is better
surprise = incertity(probas=probas, outcome_idx=outcome_idx)    # 0 = confident hit
z = zscore(probas=probas, rps_observed=observed_rps, seed=42)    # .z_score, .mean, .std_dev
```

## Find value bets and size them

```python
import numpy as np

from footix.strategy.bets import OddsInput
from footix.strategy.kelly_strategies import kelly_strategy
from footix.strategy.select_bets import simple_select_bets

odds_input = [OddsInput(home_team="Lens", away_team="Monaco", odds=[2.10, 3.40, 3.20])]
probas_matrix = np.array([[probas.proba_home, probas.proba_draw, probas.proba_away]])

bets = simple_select_bets(odds_input, probas_matrix, edge_floor=0.05)  # edge = p*odds - 1
bets = kelly_strategy(bets, bankroll=1000.0)  # fractional Kelly, per-bet and total caps
for bet in bets:
    print(bet)  # "[match | market] odds=..., edge=..., p=..., stake=..."
```

## No model, just a score matrix

Build a `GoalMatrix` straight from expected goals — no training data needed:

```python
from footix.models.score_matrix import GoalMatrix
from footix.models.utils import poisson_proba

gm = GoalMatrix(
    home_goals_probs=poisson_proba(lambda_param=1.5, k=20),
    away_goals_probs=poisson_proba(lambda_param=1.2, k=20),
)
```

## Export Bayesian predictions to JSON

```python
from footix.data_io.prediction_export import export_prediction_records_from_model

# bayesian_model: any fitted BayesianModel. PoissonModel has no get_samples()
# and cannot be exported. references/prediction-export.md carries the complete
# runnable example (fit + export + error handling).
records, errors = export_prediction_records_from_model(
    model=bayesian_model,
    fixtures=[{"home_team": "Lens", "away_team": "Monaco", "kickoff": "2026-01-15T20:45:00+01:00"}],
    payload_metadata={"league": "FRA Ligue 1"},
)
```

Persist `records` and `errors` as separate JSON files; `errors` carries every
rejected match with the reason (missing samples, team-name mismatch, ...).

## Where to go deeper

Relative paths below are relative to this skill's directory.

| Task | Import | Details in |
|------|--------|------------|
| Historical results CSV | `footix.data_io.footballdata` | `references/data-sources.md` |
| xG / shots / forecasts | `footix.data_io.understat` | `references/data-sources.md` |
| Upcoming fixtures | `footix.data_io.football_data_org`, `footix.data_io.apifootball_com` | `references/data-sources.md` |
| Team-name normalization | `footix.utils.team_name_resolver` | `references/data-sources.md` |
| Poisson / Bayesian / Elo models | `footix.models.basic_poisson`, `footix.models.bayesian`, `footix.models.elo` | `references/models.md` |
| Score-matrix markets | `footix.models.score_matrix.GoalMatrix` | `references/models.md` |
| 1X2 calibration | `footix.models.calibration` | `references/models.md` |
| Evaluation metrics | `footix.metrics` | `references/models.md` |
| Implied probabilities | `footix.implied_odds` | `references/betting.md` |
| Bet selection and staking | `footix.strategy` | `references/betting.md` |
| Prediction JSON export | `footix.data_io.prediction_export` | `references/prediction-export.md` |
| Plots | `footix.vizu.plot_goal_matrix` (or `gm.visualize()`) | — |

Official documentation and runnable tutorials:
<https://github.com/SneachChea/footix> (tutorials under `docs/source/tutorials/`).
