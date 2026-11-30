Use with AI coding agents
=========================

Footix ships an `Agent Skill <https://agentskills.io>`_: a portable folder of
instructions that teaches skill-compatible coding agents (Claude Code, Cursor,
GitHub Copilot, OpenCode, ...) how to use the package correctly — the
train → predict → markets workflow, the pitfalls that bite (causal splits,
competition keys, team-name resolution) and the full public API.

The skill lives in the repository under ``.agents/skills/footix/``:

- ``SKILL.md`` — when to use the skill, ground rules, the main workflows;
- ``references/models.md`` — Poisson, Bayesian, Elo, calibration, the
  :class:`~footix.models.score_matrix.GoalMatrix` markets and the evaluation
  metrics;
- ``references/data-sources.md`` — data providers, competition keys and
  team-name resolution;
- ``references/betting.md`` — implied probabilities, bet selection, Kelly
  staking and portfolio optimisation;
- ``references/prediction-export.md`` — the prediction JSON export pipeline.

The examples the skill teaches are the same code paths as the
:doc:`tutorials <../tutorials/index>` and the
:doc:`data contracts <data_sources>` described in this documentation.

Install it into your own project — most agents discover skills in
``.agents/skills/`` (Claude Code's documented project path is
``.claude/skills/``):

.. code-block:: bash

   mkdir -p /path/to/your-project/.agents/skills/footix
   cp -r .agents/skills/footix/. /path/to/your-project/.agents/skills/footix/

The ``/.`` source form makes the command idempotent: re-running it refreshes
the files in place instead of nesting a second copy.
