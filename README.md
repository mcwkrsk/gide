# GIDE: Greedy Idea Deepening Evolution

**Primary documentation is in English.** A supplementary Russian version is available: [README.ru.md](README.ru.md).

GIDE is a reusable evolutionary optimiser built around *greedy deepening*:
sample a population of ideas, walk greedily from the best ones by repeatedly
moving to the best improving child, then perturb the winner and repeat
(iterated local search).  The bundled application problem is the
optimisation of drone-swarm tactics against an air-defence system: find the
cheapest tactic (fewest deployed drones) whose probability of destroying
the target reaches at least 0.95.  See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
for the full design ([Russian](docs/ARCHITECTURE.ru.md)).

## Highlights of the current design (3.0)

- **Crossover-assisted deepening.** A diverse elite archive (best-fitness
  slots + genotypically distinct slots) feeds recombination into greedy
  deepening walks and ILS restarts, so GIDE combines complementary partial
  tactics instead of being trapped in one descent line.  Local children use
  a rotating structured coordinate sweep covering every parameter and both
  step directions.  The original mutation-only behaviour is available by
  setting all crossover/structured probabilities to zero (`GIDE-Legacy`).

- **Gradient-bearing fitness.** The simulator returns a detailed result, and
  the scalar fitness encodes (feasibility margin, drone count) lexicographically
  instead of a flat penalty.  Moves that only increase the hit-probability
  margin are accepted, so the search can later trade margin for fewer drones.
  A safety margin above the 0.95 threshold protects the selection from
  Monte Carlo noise (winner's curse).
- **Every parameter is causal.** Scout formations and attack patterns change
  start geometry and wave timing; scouts jam air defence and carry no warhead;
  decoys soak up engagement channels; excessive approach speed costs terminal
  accuracy; altitude matters through its band.
- **Budgeted, reproducible search.** GIDE honours a hard `max_evaluations`
  budget, stops at a target fitness, crosses plateaus with sideways moves,
  and escapes local optima with ILS restarts.  Simulator RNG streams are
  derived per idea, so results are independent of evaluation order.
- **Effective-signature caching.** Tactics that are equivalent for the
  simulator (e.g. two altitudes in the same band) share one cache entry, and
  cache keys include the simulator configuration fingerprint.  The cache is
  LRU-bounded with `CachingSimulator(max_size=...)`.
- **Richer simulator.** Sectorised air defence with per-sector channels and
  a finite interceptor stock, per-run wind and a moving target, and a
  low-altitude trade-off (harder to intercept, worse terminal accuracy).
- **Operational features.** Parallel child evaluation (`--workers`),
  checkpoint/resume of long runs (`--checkpoint`/`--resume`), structured
  logging, and console entry points (`gide-run`, `gide-compare`, `gide-plot`).

## Installation

Requires Python 3.10+.

```bash
pip install -e ".[dev]"     # package + pytest + matplotlib
# or, without installing the package:
pip install -r requirements.txt
```

## Quick start

Run from the repository root (the package must be installed, or run with the
root on `PYTHONPATH`):

```bash
# Main optimisation run (42 by default, deterministic):
python -m experiments.run_gide

# Useful knobs:
python -m experiments.run_gide --seed 7 --max-evaluations 300 --restarts 8 --no-plot

# Compare GIDE vs random search vs genetic algorithm under one budget:
python -m experiments.compare_methods --budget 500 --runs 5

# Hyperparameter ablation study:
python -m experiments.ablation --budget 100 --mc-runs 50 --seeds 42 1051 2060

# Robustness/Pareto study across air-defence scenarios:
python -m experiments.robustness --validation-runs 500

# 10-scenario benchmark: GIDE vs GA vs random search, paired statistics:
python -m experiments.scenario_suite --budgets 150 500 --runs 5 --workers 4

# Long run with checkpoints, parallel workers, and resume:
python -m experiments.run_gide --workers 4 --checkpoint experiments/ckpt.json --max-evaluations 2000
python -m experiments.run_gide --workers 4 --checkpoint experiments/ckpt.json --resume --max-evaluations 5000

# Plot the stored convergence curve:
python -m experiments.plot_results

# Tests:
pytest -q
```

Direct script execution (`python experiments/run_gide.py`) also works.
`python -m experiments.run_gide --help` lists all options.

## Example result (default seed)

A default `run_gide` run finds a feasible 5-drone tactic and validates it on
an independent simulator seed:

| Parameter | Value |
| --- | --- |
| num_scout_drones | 1 |
| scout_formation | line |
| attack_drones | 4 |
| attack_pattern | flank |
| altitude | 45.30 |
| approach_speed | 14.70 |
| evasion_maneuver | barrel |
| use_decoy | True |

- Selection estimate: P(hit) = 0.990 (200 Monte Carlo runs per evaluation)
- Independent validation: P(hit) = 0.981, 95% CI 0.977–0.984 (5,000 runs)
- Search cost: 173 evaluation calls, 156 unique simulations

Re-running with the same seed reproduces this result.  Exact numbers can
drift slightly across library versions; the search/validation protocol is
described in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## How the algorithm works

1. **Sample** `num_initial_ideas` random tactics and rank them.
2. **Deepen** the top seeds: each child batch mixes elite recombinations
   (from a diversity-aware archive) with a structured coordinate sweep over
   every parameter; move to the best child while it improves the parent.
   Equal-fitness sideways moves are allowed a limited number of times to
   cross plateaus.
3. **Perturb (ILS):** restart from the global best or a fitness-biased elite,
   cross over or mutate, and deepen again, keeping the overall winner.
   Phases stop when the evaluation budget is exhausted or the target
   fitness is reached.

## Repository layout

```
gide/                  Reusable optimiser core (problem-independent)
  interfaces.py        Idea / IdeaGenerator / Simulator contracts, EvaluationResult
  core.py              GIDE search (deepening, sideways moves, ILS, budget)
  caching.py           Memoising simulator wrapper (effective signatures)
  utils.py             Ranking helpers and idea signatures
drone_problem/         Drone-swarm problem definition
  config.py            Parameter ranges and simulator configuration
  idea.py              DroneIdea (tactic parameters)
  generator.py         Initial sampling, local steps, mutation, crossover
  simulator.py         Monte Carlo air-defence simulator, fitness encoding
  visualize.py         Trajectory plots and animation
experiments/           Command-line experiment scripts (argparse-based)
  baseline/            Committed reference results (see its README)
tests/                 pytest suite (core, simulator, generator, experiments)
docs/                  Architecture documentation (English + Russian)
LICENSE                MIT license
CHANGELOG.md           Release history (English; Russian supplementary)
uv.lock                Locked dependency resolution (uv)
```

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — design, simulator model,
  fitness encoding, reproducibility, experiment protocol, limitations.
- [docs/ARCHITECTURE.ru.md](docs/ARCHITECTURE.ru.md) — supplementary Russian version.
- [experiments/baseline/README.md](experiments/baseline/README.md) — committed
  baseline artifacts with full protocols and headline numbers
  ([Russian](experiments/baseline/README.ru.md)); the 10-scenario optimiser
  comparison lives in [experiments/baseline/SCENARIOS.md](experiments/baseline/SCENARIOS.md)
  ([Russian](experiments/baseline/SCENARIOS.ru.md)).
- [CHANGELOG.md](CHANGELOG.md) — release history ([Russian](CHANGELOG.ru.md)).

## Development

```bash
pip install -e ".[dev]"        # or: uv sync --extra dev (uses uv.lock)
pytest --cov -q                # coverage gate: fail_under = 90 in pyproject.toml
ruff check .
mypy gide drone_problem experiments
python -m build                # sdist + wheel; entry points: gide-run / gide-compare / gide-plot
```

CI (`.github/workflows/ci.yml`) runs lint, type checks, tests with coverage,
and builds/inspects the distributions on Python 3.11 and 3.12.
Code comments and docstrings are in English throughout the codebase.
