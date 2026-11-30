# Odds, bet selection and staking

## Implied probabilities from bookmaker odds

```python
from footix.implied_odds import multiplicative_method, power_method, shin_method

probs, margin = multiplicative_method([2.10, 3.40, 3.20])   # margin = overround - 1
probs, margin = power_method([2.10, 3.40, 3.20])            # finds the exponent that normalizes
probs, margin = shin_method([2.10, 3.40, 3.20])   # the Shin z is fitted
                                                   # internally, NOT returned:
                                                   # the second value is the
                                                   # overround margin
```

All three take decimal odds and return probabilities summing to 1.
`multiplicative_method` accepts multidimensional arrays (use `axis=`).

## Bet and OddsInput — the betting domain objects

```python
from footix.strategy.bets import Bet, OddsInput

odds_input = OddsInput(home_team="Lens", away_team="Monaco", odds=[2.10, 3.40, 3.20])
# odds_input.odd_dict -> {"H": 2.10, "D": 3.40, "A": 3.20}
# odds_input.match_id -> "Lens - Monaco"

bet = Bet(match_id=odds_input.match_id, market="H", odds=2.10, prob_mean=0.55)
# bet.edge_mean is computed automatically: prob_mean * odds - 1
# optional: edge_std, prob_edge_pos (probability the edge is positive)
```

Accumulators: `Bet.combine_many([b1, b2])` or simply `b1 + b2` — odds and
probabilities multiply, edges compound.

## Selecting value bets

```python
import numpy as np

from footix.strategy.select_bets import EdgeFloorConfig, OddsRange, simple_select_bets

bets = simple_select_bets(
    odds_input=[odds_input],
    probas=np.array([[0.55, 0.25, 0.20]]),   # (n_matches, 3), rows sum to 1
    edge_floor=0.05,                          # float, or an EdgeFloorConfig
    single_bet_per_game=True,                 # keep only the best edge per match
)
```

For per-odds-range edge floors with `single_bet_per_game=True`, pass a config
instead of a float:

```python
config = EdgeFloorConfig(
    ranges=[OddsRange(min_odds=1.5, max_odds=2.5, edge=0.06, prob_edge=None)],
    default_edge_floor=0.05,
    default_prob_edge=None,     # probability-of-positive-edge threshold;
                                # NOT enforced by simple_select_bets
)
```

The other selectors have distinct contracts — they are not interchangeable:

- `simple_select_bets(odds_input, probas, edge_floor, single_bet_per_game)`
  — point probabilities; with `single_bet_per_game=False` the edge floor must
  be a float (an `EdgeFloorConfig` raises), and no probability threshold is
  enforced.
- `select_matches_posterior(odds_input, lambda_samples, edge_floor=0.1,
  prob_edge_threshold=0.55, single_bet_per_game=True)` — posterior draws;
  `lambda_samples` maps match id (`"Home - Away"`) to `SampleProbaResult`.
  Fills `edge_std` / `prob_edge_pos` on each `Bet` and enforces both
  thresholds.
- `select_bets_by_probability(odds_input, probas, prob_floor=0.55,
  single_bet_per_game=True)` — point probabilities; keeps outcomes whose
  probability clears `prob_floor` outright.
- `select_bets_posterior(candidates, probability_samples, alpha=0.10,
  delta=0.0, rho_min=0.60)` — filters PRE-BUILT candidate `Bet`s using
  posterior draws keyed `(match_id, market)`. A bet survives only when its
  pessimistic edge quantile `Q_alpha` clears `delta` and it is the match's
  best bet in more than `rho_min` of the draws; at most one bet per match,
  stakes and posterior fields untouched.
- `select_bets_diagnostics` — candidate diagnostics for these posterior
  selectors (see `footix/strategy/select_bets.py`).

## Staking

```python
from footix.strategy.kelly_strategies import kelly_strategy
from footix.strategy.simple_strategy import flat_staking

bets = kelly_strategy(
    list_bets=bets,
    bankroll=1000.0,
    fraction_kelly=0.25,   # 1.0 = full Kelly; 0.25 is the sane default
    max_fraction=0.30,     # per-bet AND total cap as a fraction of bankroll
    min_stake=1.0,         # raw stakes below this are dropped
)
# or flat staking: flat_staking(list_bets, bankroll, fraction_bankroll)
```

Kelly detail: each bet gets `fraction_kelly * max(edge_mean / (odds - 1), 0)`
of the bankroll, capped at `max_fraction * bankroll`; if the raw total
exceeds the cap it is rescaled, then stakes are rounded. Negative-edge bets
get stake 0.

## Portfolio optimisation over joint scenarios

```python
import numpy as np

from footix.strategy.portfolio_management import PortfolioScenarios, optimise_portfolio

bets = [
    Bet(match_id="Lens - Monaco", market="H", odds=2.10, prob_mean=0.55),
    Bet(match_id="Lille - Reims", market="H", odds=2.50, prob_mean=0.50),
]
# returns: (n_scenarios, n_bets) — per-euro return of each bet in each
# scenario: win -> odds - 1, lose -> -1. Every scenario must be realizable
# (one outcome per match, so mutually exclusive selections never win together).
returns_matrix = np.array([
    [0.10, 1.50],   # both bets win
    [0.10, -1.0],   # bet 1 wins, bet 2 loses
    [-1.0, 1.50],   # bet 1 loses, bet 2 wins
    [-1.0, -1.0],   # both lose
])
scenarios = PortfolioScenarios(
    returns=returns_matrix,
    bet_keys=tuple((bet.match_id, bet.market) for bet in bets),  # column order
)
staked_bets = optimise_portfolio(list_bets=bets, bankroll=1000.0, scenarios=scenarios)
# stakes land on bet.stake — the optimiser mutates and returns the input bets
```

`optimise_portfolio` maximizes expected log-growth
`G(f) = (1/M) sum_m log(1 + R_m @ f)` over the scenarios with SLSQP — the
problem is convex, so the continuous optimum is global when the solver
converges; the returned stakes are its rounded form, and the solution may
keep cash or stake nothing.

**Scenario rules:** each scenario must be realizable — within one match the
`H`/`D`/`A` selections never win together, and a totals line settles against
its own outcomes only. Build honest scenarios from the posterior:
`BayesianModel.get_market_samples_batch(matches, market)` returns
`(n_draws, n_matches, n_outcomes)` where every row is one shared posterior
draw, so cross-match dependence survives the simulation.
