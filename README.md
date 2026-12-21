<div align="center">
    <img src="img/logo_footix.png" alt="Footix Logo" width="200">
</div>

# 🐓 Footix: Smart Sports Analysis & Prediction Toolkit

[Features](#-features) • [Installation](#-installation) • [Quick Start](#-quick-start)

## 🎮 Overview

Footix is your intelligent companion for sports analysis and prediction. Leveraging advanced machine learning algorithms and comprehensive data analysis, it helps you make data-driven decisions in sports betting and analysis.

Supports Python 3.12 through 3.14. The package is published as `pyfootix` and imported as `footix`.

## ✨ Features

- 📊 **Advanced Data Analysis**
  - Import data from multiple sports databases
  - Clean and preprocess sports statistics
  - Comprehensive historical data analysis

- 🤖 **Smart Prediction Engine**
  - Machine learning-powered outcome prediction

- 💰 **Strategic Betting Tools**
  - Risk assessment algorithms
  - Bankroll management system
  - Multiple betting strategy templates

## 🚀 Installation

```bash
# uv (recommended)
uv add pyfootix

# pip
pip install pyfootix
```

## 🎯 Quick Start

Build a score matrix straight from expected goals and read off the 1X2 probabilities:

```python
from footix.models.score_matrix import GoalMatrix
from footix.models.utils import poisson_proba

gm = GoalMatrix(
    home_goals_probs=poisson_proba(lambda_param=1.5, k=20),
    away_goals_probs=poisson_proba(lambda_param=1.2, k=20),
)
probas = gm.return_probas()
print(f"Home: {probas.proba_home:.2f}, Draw: {probas.proba_draw:.2f}, Away: {probas.proba_away:.2f}")
```

Want to train a model on real match data? Follow the [Elo](docs/source/tutorials/elo.rst) or
[Poisson](docs/source/tutorials/poisson.rst) tutorial.

## 📤 Exporting Predictions

You can export Bayesian predictions to JSON using:

- Core Python utilities for script/automation workflows

See the full tutorial in [docs/source/prediction_export_tutorial.rst](docs/source/prediction_export_tutorial.rst).

## 🤖 Use with AI Coding Agents

This repository ships an [Agent Skill](https://agentskills.io) that teaches
skill-compatible coding agents (Claude Code, Cursor, GitHub Copilot, OpenCode,
...) how to use footix correctly: the train → predict → markets workflow, the
pitfalls (causal splits, competition keys, team-name resolution) and the full
public API, with detailed references per domain.

Copy it into your project — most agents discover skills in `.agents/skills/`
(Claude Code's documented project path is `.claude/skills/`):

```bash
mkdir -p /path/to/your-project/.agents/skills/footix
cp -r .agents/skills/footix/. /path/to/your-project/.agents/skills/footix/
```

## 📝 License

This project is distributed under the source-available [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE).

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.
