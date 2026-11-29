# Strategy Staking Cleanup — Trusted Methods Only

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reduce `footix.strategy` staking to the trusted set — `flat_staking`, `fractional_kelly`, and `optimise_portfolio` (renamed from `optimise_portfolio_torch`) — and reject scenario matrices where two mutually exclusive outcomes of the same match win in one scenario.

**Architecture:** `portfolio_management.py` keeps only `PortfolioScenarios` and the renamed PyTorch optimiser, which gains a one-outcome-per-match-per-scenario validation after its existing `bet_keys` alignment check. `kelly_strategies.py` keeps `fractional_kelly` (plus `classic_kelly` only if the user chooses to keep it); `realKelly`, `bayesian_kelly`, `kelly_shrinkage` and `kelly_portfolio_torch` are deleted together with `_utils.py`, their only consumer. Docs pages use `automodule`, so no rst edits are expected; only AGENTS.md's strategy bullet changes.

**Tech Stack:** Python >=3.12, numpy, torch, pytest, Sphinx autodoc with `-W`.

**Spec:** User directive (session, 2026-11-29): follow the audit verdict; keep `flat_staking` and `fractional_kelly`; rename `optimise_portfolio_torch` to `optimise_portfolio`; enforce one realized outcome per match per scenario. Related: `todo/honest.md` point 1 (impossible double-win scenarios).

## Global Constraints

- Run everything through `uv run`; Python `>=3.12, <3.15`.
- Lint = `uv run pre-commit run --all-files` (Ruff format/lint + mypy); tests = `uv run pytest -q` (includes the `slow` Sphinx builds).
- Google-style docstrings; English error messages; no backward-compatibility alias for the renamed function.
- `flat_staking` and `fractional_kelly` are kept as-is (known quirks — negative fraction accepted by `flat_staking`, `min_stake` applied pre-rounding in `fractional_kelly` — are out of scope).

## Review Focus

1. A scenario row where two different markets of the same match both show a positive return must be rejected. → Task 2 test `rejects_two_outcomes_winning_same_match`.
2. Two columns sharing the same `(match_id, market)` (same outcome, e.g. two bookmakers) legitimately win together and must NOT be rejected. → Task 2 test `accepts_duplicate_market_columns`.
3. Legitimate one-outcome rows — H wins/D loses, D wins/H loses, both lose (realized outcome A) — must pass. → Task 2 test `accepts_one_outcome_per_match`.
4. The new validation runs after the existing `bet_keys` alignment check so the raised error stays specific. → Task 2 step 3.
5. Sphinx `-W` html and doctest builds must stay green after deletions (docstring examples vanish with their functions; no rst names functions explicitly). → Task 4 step 2.

---

### Task 1: One portfolio optimiser, renamed

**Files:**
- Modify: `footix/strategy/portfolio_management.py` (delete `stack_bets`, lines 34–59; delete the SciPy `optimise_portfolio`, lines 78–160; rename `optimise_portfolio_torch`, line 163, to `optimise_portfolio`; prune `scipy.optimize` and `scipy.stats.norm` imports)
- Modify: `tests/test_portfolio_management.py`

**Interfaces:**
- Produces: `optimise_portfolio(list_bets: list[Bet], bankroll: float, scenarios: PortfolioScenarios, max_fraction: float = 0.30, lr: float = 5e-2, iters: int = 5_000, verbose: bool = False, device: str = "cpu") -> list[Bet]` — identical behavior to the former `optimise_portfolio_torch`.

- [ ] **Step 1: Update the tests to the new name**

In `tests/test_portfolio_management.py`, change the import (line 6) to
`from footix.strategy.portfolio_management import PortfolioScenarios, optimise_portfolio` and replace every `optimise_portfolio_torch(` call site with `optimise_portfolio(`.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/test_portfolio_management.py -q`
Expected: FAIL — `ImportError: cannot import name 'optimise_portfolio'`.

- [ ] **Step 3: Delete the SciPy optimiser and rename the torch one**

In `footix/strategy/portfolio_management.py`: delete `stack_bets` and the SciPy `optimise_portfolio` (freeing the name), rename `optimise_portfolio_torch` to `optimise_portfolio` (docstring first line: "Optimizes bet stakes using scenario Kelly with gradient descent."), and drop the now-unused imports `Bounds`, `NonlinearConstraint`, `minimize`, `norm`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_portfolio_management.py -q`
Expected: PASS (8 tests).

- [ ] **Step 5: Commit**

```bash
git add footix/strategy/portfolio_management.py tests/test_portfolio_management.py
git commit -m "refactor: rename optimise_portfolio_torch to optimise_portfolio, drop SciPy optimiser"
```

### Task 2: One realized outcome per match per scenario

**Files:**
- Modify: `footix/strategy/portfolio_management.py` (validation inside `optimise_portfolio`, after the `bet_keys` check)
- Modify: `tests/test_portfolio_management.py` (three new tests)

**Interfaces:**
- Consumes: Task 1's `optimise_portfolio`.
- Produces: `ValueError` on scenario matrices where two distinct markets of one match win in the same row. Message contains "one outcome" and the match id.

- [ ] **Step 1: Write the three failing tests**

```python
def test_optimise_portfolio_rejects_two_outcomes_winning_same_match() -> None:
    bets = [Bet("m1", "H", 2.0, 0.5), Bet("m1", "D", 4.0, 0.25)]
    # Row 0: home and draw both win — an impossible scenario.
    returns = np.array([[1.0, 3.0], [-1.0, -1.0]])
    scenarios = PortfolioScenarios(returns=returns, bet_keys=(("m1", "H"), ("m1", "D")))

    with pytest.raises(ValueError, match="one outcome"):
        optimise_portfolio(bets, bankroll=100.0, scenarios=scenarios)


def test_optimise_portfolio_accepts_one_outcome_per_match() -> None:
    bets = [Bet("m1", "H", 2.0, 0.5), Bet("m1", "D", 4.0, 0.25)]
    # H wins, D wins, then A realized (both lose): all legitimate.
    returns = np.array([[1.0, -1.0], [-1.0, 3.0], [-1.0, -1.0]])
    scenarios = PortfolioScenarios(returns=returns, bet_keys=(("m1", "H"), ("m1", "D")))

    optimise_portfolio(bets, bankroll=100.0, scenarios=scenarios, iters=10)  # no raise


def test_optimise_portfolio_accepts_duplicate_market_columns() -> None:
    bets = [Bet("m1", "H", 2.0, 0.5), Bet("m1", "H", 2.1, 0.5)]
    # Same outcome at two bookmakers: they win together.
    returns = np.array([[1.0, 1.1], [-1.0, -1.0]])
    scenarios = PortfolioScenarios(returns=returns, bet_keys=(("m1", "H"), ("m1", "H")))

    optimise_portfolio(bets, bankroll=100.0, scenarios=scenarios, iters=10)  # no raise
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/test_portfolio_management.py -q -k "outcome or duplicate"`
Expected: FAIL — `rejects_two_outcomes_winning_same_match` gets no `ValueError` (DID NOT RAISE); the two accept-tests already pass and keep passing.

- [ ] **Step 3: Implement the validation**

In `optimise_portfolio`, directly after the existing `bet_keys` mismatch check and before the finite check, add (`itertools` needs importing at module top):

```python
# One realized outcome per match per scenario: two different markets of
# the same match may never show a win in the same row.
match_markets: dict[str, dict[str, list[int]]] = defaultdict(dict)
for column, (match_id, market) in enumerate(scenarios.bet_keys):
    match_markets[match_id].setdefault(market, []).append(column)
for match_id, market_columns in match_markets.items():
    if len(market_columns) < 2:
        continue
    win_masks = {
        market: (scenarios.returns[:, cols] > 0).any(axis=1)
        for market, cols in market_columns.items()
    }
    for (market_a, wins_a), (market_b, wins_b) in itertools.combinations(win_masks.items(), 2):
        if bool(np.any(wins_a & wins_b)):
            raise ValueError(
                f"scenarios must realize one outcome per match per scenario: "
                f"markets {market_a!r} and {market_b!r} of match {match_id!r} "
                f"both win in the same scenario"
            )
```

The per-market `.any(axis=1)` makes duplicate same-market columns count as one market, so two bookmakers on the same outcome stay valid.

- [ ] **Step 4: Run the full test file to verify it passes**

Run: `uv run pytest tests/test_portfolio_management.py -q`
Expected: PASS (11 tests).

- [ ] **Step 5: Commit**

```bash
git add footix/strategy/portfolio_management.py tests/test_portfolio_management.py
git commit -m "feat: reject scenarios where two outcomes of a match win together"
```

### Task 3: Remove the condemned staking methods

**Files:**
- Modify: `footix/strategy/kelly_strategies.py` (delete `realKelly`, `bayesian_kelly`, `kelly_shrinkage`, `kelly_portfolio_torch`)
- Modify: `footix/strategy/portfolio_management.py` (delete `bayesian_portfolio_optim`, `mean_variance_markowitz`, `stack_markowitz`)
- Delete: `footix/strategy/_utils.py`, `tests/test_strategy.py`
- Modify: remaining imports in both modules

**Interfaces:**
- Produces: `footix.strategy.kelly_strategies` exposing only `classic_kelly` (if kept) and `fractional_kelly`; `footix.strategy.portfolio_management` exposing only `PortfolioScenarios` and `optimise_portfolio`.

Scope note: `classic_kelly`, `bayesian_portfolio_optim` and `mean_variance_markowitz` are deleted too unless the user chooses otherwise — they have no caller and no test anywhere in the repo. If `classic_kelly` is kept, also keep its docstring reference in `fractional_kelly`; if deleted, reword that line to drop the `classic_kelly` mention.

- [ ] **Step 1: Delete the functions and their helpers**

In `kelly_strategies.py`: delete `realKelly`, `bayesian_kelly`, `kelly_shrinkage`, `kelly_portfolio_torch` (and `classic_kelly` per scope decision); prune imports `math`, `time`, `defaultdict`, `datetime`, `Literal`, `torch`, `Adam`, `tqdm`, `footix.strategy._utils`, `SampleProbaResult`. In `portfolio_management.py`: delete `bayesian_portfolio_optim`, `mean_variance_markowitz`, `stack_markowitz`; prune `Mapping`. Delete `footix/strategy/_utils.py` (only `realKelly` consumed it) and `tests/test_strategy.py` (it only tests `_utils`).

- [ ] **Step 2: Run lint and tests to verify nothing else breaks**

Run: `uv run pre-commit run --all-files` then `uv run pytest -q`
Expected: pre-commit clean (no unused imports); all tests pass (fewer tests than before — the deleted module's tests are gone).

- [ ] **Step 3: Commit**

```bash
git add -A footix/strategy tests/test_strategy.py
git commit -m "refactor: drop untrusted staking methods, keep fractional Kelly and scenario optimiser"
```

### Task 4: AGENTS.md and full verification

**Files:**
- Modify: `AGENTS.md` (the `footix/strategy/` bullet)
- Verify: docs build

- [ ] **Step 1: Update the strategy bullet in AGENTS.md**

Replace the bullet's tail "classic/fractional/Bayesian/shrinkage Kelly, flat staking, and SciPy/PyTorch portfolio optimizers (`PortfolioScenarios`)" with "fractional Kelly, flat staking, and the scenario-based PyTorch portfolio optimiser `optimise_portfolio` (`PortfolioScenarios`; scenarios must realize one outcome per match per scenario)". Adjust if `classic_kelly` is kept.

- [ ] **Step 2: Verify the docs build warning-free**

Run: `uv run pytest tests/test_docs.py -v`
Expected: PASS — `automodule` pages shrink with the deleted functions; no rst names them explicitly.

- [ ] **Step 3: Full suite and lint**

Run: `uv run pre-commit run --all-files` then `uv run pytest -q`
Expected: all green.

- [ ] **Step 4: Commit**

```bash
git add AGENTS.md
git commit -m "docs: update strategy description after staking cleanup"
```
