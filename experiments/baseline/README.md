# Committed baseline results

Primary documentation is in English. Supplementary Russian version:
[README.ru.md](README.ru.md).

These artifacts are tracked deliberately (unlike the git-ignored top-level
experiment outputs) so future changes can be compared against fixed
reference runs.  All runs use `--seed 42` unless stated otherwise and are
reproducible with the commands below (from the repository root).

## Files and protocols

| File | Generating command | Protocol |
| --- | --- | --- |
| `run_gide_result.json`, `best_trajectory.png` | `python -m experiments.run_gide --output experiments/baseline/run_gide_result.json` | defaults: 200 MC runs/evaluation, 5,000 validation runs |
| `compare_results.json`, `convergence_comparison.png` | `python -m experiments.compare_methods --budget 150 --runs 10 --mc-runs 50 --seed 42 --output-json experiments/baseline/compare_results.json --output-plot experiments/baseline/convergence_comparison.png` | 10 runs × 3 methods × 150 evaluations |
| `ablation_results.json`, `ablation_results_plot.png` | `python -m experiments.ablation --budget 100 --mc-runs 50 --seeds 42 1051 2060 3069 4078 5087 6096 7105 8114 9123 --workers 2 --output experiments/baseline/ablation_results.json` | one factor at a time, 10 seeds |
| `robustness_results.json`, `robustness_results_pareto.png` | `python -m experiments.robustness --validation-runs 500 --output experiments/baseline/robustness_results.json` | 24 candidates × 4 scenarios × 500 runs |

For the ten-scenario GIDE vs GA vs Random Search benchmark, see
[SCENARIOS.md](SCENARIOS.md) ([Russian](SCENARIOS.ru.md)).

## Headline numbers

**run_gide (default seed).** 5 drones (1 scout/wedge + 4 attackers/swarm,
altitude 36.54 m, speed 17.11 m/s, barrel, decoy on); selection P(hit)=0.980;
independent validation P(hit)=0.980, 95% CI 0.976–0.984 (5,000 runs);
148 evaluation calls, 124 unique simulations.

**Method comparison (budget 150, 10 runs).**

| Method | Median fitness | Bootstrap 95% CI | Best | Feasible |
| --- | --- | --- | --- | --- |
| GIDE | 5.00 | 4.50–6.50 | 4.00 | 100% |
| Random Search | 6.00 | 6.00–6.50 | 5.00 | 100% |
| Genetic Algorithm | 5.50 | 5.00–6.00 | 4.00 | 100% |

Mann–Whitney vs GIDE: Random Search U=27.5, p=0.087; Genetic Algorithm
U=49.0, p=0.968.  At this budget there is **no statistically significant**
advantage at the 0.05 level — only a favourable trend over random search.
All methods find feasible tactics because the feasible region is large.

**Ablation (budget 100, 10 seeds).** Median final fitness per level:
mutation probability 0/0.1/0.2/0.4→6 (no detectable effect);
children 3/5/10→6 (no effect); depth 3/5/8→6 (no effect); restarts
0→6.5, 3→6, 5→6 (ILS restarts give a small advantage); seeds-to-deepen
1→6, 3→6, 8→6.5 (deepening every seed slightly hurts).  With coarse
integer fitness values and 10 seeds the study supports two modest
conclusions — keep ILS restarts on, do not deepen all seeds — and shows
the other hyperparameters are insensitive at this scale.

**Robustness (portfolio of fixed-parameter candidates, 500 runs).**
Cheapest feasible portfolio tactic per scenario: base 6 drones
(P=0.964), weak_ad 4 drones (P=0.962), long_range 6 drones (P=0.980);
under strong_ad no portfolio candidate is feasible (best: 11 drones,
P=0.910).  The robust (worst-case) Pareto front runs from 3 drones
(worst-case P=0.138) to 11 drones (worst-case P=0.910).  The optimiser's
5-drone baseline tactic above (P=0.980 on the base scenario) beats every
5-drone portfolio candidate (best 0.888), because its parameters were
optimised rather than fixed.
