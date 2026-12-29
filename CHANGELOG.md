# Changelog

Primary documentation is in English. Supplementary Russian version:
[CHANGELOG.ru.md](CHANGELOG.ru.md).

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- (Nothing yet.)

## [3.0.0] - 2026-12-27

### Changed
- GIDE is now **crossover-assisted** (default on): a diversity-aware elite
  archive supplies recombination partners for deepening children and ILS
  restarts; local children use a structured rotating coordinate sweep
  covering every parameter and both directions instead of repeated random
  single-parameter guesses.  Legacy mutation-only behaviour is available
  by setting crossover/structured probabilities to zero (`GIDE-Legacy`
  control in the scenario suite).
- All committed baseline artifacts regenerated with 3.0.0, including the
  ``GIDE-Legacy`` control in scenario comparisons.  See
  `experiments/baseline/SCENARIOS.md` for the statistical comparison with
  the genetic algorithm.

### Added
- Optional `IdeaGenerator.structured_improvements` and `crossover` hooks
  with graceful fallback for generators that omit them; multi-parent
  recombination (`multi_parent_depth`) and optional memetic population
  generations (`population_size > 0`); diversity-preserving v3 checkpoints.
- New CLI knobs in `experiments.scenario_suite.py` for the crossover,
  archive, and local-search hyperparameters.

## [2.3.0] - 2026-12-27

### Added
- `experiments/scenario_suite.py`: 10 air-defence regimes × 2 budgets ×
  paired seeds, with bootstrap CIs, paired Wilcoxon/Mann-Whitney tests,
  win/tie/loss, symlog AUC, time-to-first-feasible, and cross-scenario
  tactic transfer; committed baseline results and conclusions in
  `experiments/baseline/SCENARIOS.md` ([Russian](experiments/baseline/SCENARIOS.ru.md)),
  including a focused 10-seed high-power check on the hardest regimes.

## [2.2.0] - 2026-12-26

### Added
- Sectorised air defence (per-quadrant engagement channels), finite
  interceptor stock, per-run wind and moving target, and the low-altitude
  terminal-accuracy trade-off in the simulator.
- Parallel child evaluation (`GIDE(n_workers=...)`, `--workers` flags).
- Checkpoint/resume for GIDE runs (`--checkpoint`, `--resume`).
- LRU-bounded simulator cache (`CachingSimulator(max_size=...)`).
- Structured logging through the `gide.core` logger.
- Ablation study (`experiments.ablation`, 10-seed baseline) and
  robustness/Pareto study (`experiments.robustness`) with committed
  baseline artifacts under `experiments/baseline/`.
- Bootstrap median confidence intervals and Mann-Whitney comparisons in the
  method comparison; IQR bands on convergence plots.
- Console entry points: `gide-run`, `gide-compare`, `gide-plot`.
- Coverage/ruff/mypy configuration and CI build checks; `uv.lock`.
- MIT LICENSE and this changelog.

## [2.1.0] - 2026-12-15

### Added
- Full overhaul of the optimiser and the drone-swarm simulator (see README).
- English-first documentation with supplementary Russian versions.

## [2.0.0] - 2026-12-15

### Changed
- Gradient-bearing fitness encoding with a safety margin, per-idea RNG
  derivation, effective-signature caching, evaluation budgets, sideways
  moves, and ILS restarts.
- All documentation translated to English-first layout; code comments in
  English throughout.

## [1.0.0]

### Added
- Initial GIDE implementation and drone-swarm problem definition.
