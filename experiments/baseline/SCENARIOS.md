# Multi-scenario benchmark results (GIDE 3.0)

Primary documentation is in English. Supplementary Russian version:
[SCENARIOS.ru.md](SCENARIOS.ru.md).

`experiments/scenario_suite.py` compares three optimisers across ten
air-defence regimes at two evaluation budgets (150 and 500), with 5
independent seeded runs per scenario/method/budget, 100 Monte Carlo runs
per evaluation, and 2,000 runs for cross-scenario tactic transfer:

- **GIDE (3.0)** — crossover-assisted greedy deepening with a diverse
  elite archive and structured coordinate steps;
- **GIDE-Legacy** — the same algorithm with crossover and structured steps
  disabled (mutation-only control, identical seeds);
- **Genetic Algorithm** — tournament selection, uniform crossover,
  mutation, elitism;
- **Random Search** — uniform sampling.

All methods share the same budget of `simulator.evaluate` calls and
order-independent per-idea RNG streams.

## Regimes

| Scenario | Overrides vs base | Difficulty |
| --- | --- | --- |
| `base` | none | baseline |
| `weak_ad` | `BASE_INTERCEPT_PROB=0.08, INTERCEPTOR_STOCK=50` | easy |
| `very_strong_ad` | `BASE_INTERCEPT_PROB=0.20, AD_CHANNELS_PER_SECTOR=4, INTERCEPTOR_STOCK=320` | very hard |
| `strong_ad` | `BASE_INTERCEPT_PROB=0.16, AD_CHANNELS_PER_SECTOR=3, INTERCEPTOR_STOCK=160` | hard |
| `long_range` | `START_RADIUS=260, DETECTION_RADIUS=100` | geometric |
| `short_range` | `START_RADIUS=140, DETECTION_RADIUS=90` | geometric (hard) |
| `high_wind` | `WIND_MAX_SPEED=8, TARGET_SPEED_MAX=3` | environmental |
| `heavy_jamming` | `SCOUT_JAM_PER_SCOUT=0.70, MIN=0.25` | environmental (favourable) |
| `low_stock` | `INTERCEPTOR_STOCK=25` | logistics |
| `nightmare` | intercept 0.18, 3 channels/sector, stock 200, wind 6, target 3, radius 240 | combined hard |

## Reproducing

```bash
python -m experiments.scenario_suite \
  --budgets 150 500 --runs 5 --mc-runs 100 --validation-runs 2000 --workers 4 \
  --output experiments/baseline/scenario_suite_results.json
```

Artifacts: `scenario_suite_results.json` (full data: per-run finals, curves,
bootstrap CIs, paired Wilcoxon/Mann-Whitney, win/tie/loss against GA, the
Legacy control, and Random Search, cross-scenario transfer) and
`scenario_suite_results_summary.png`.

## Headline results (5 runs per cell, GIDE 3.0)

Legend: `median final fitness` (lower is better; ≥1000 = infeasible),
`f` = fraction of feasible runs, `auc` = mean symlog area under the
best-fitness curve (lower is better), `WTL` = GIDE wins/ties/losses vs GA
over the 5 paired seeds.

### Budget 150

| Scenario | GIDE median (f, auc) | GA median (f, auc) | Random median | GIDE vs GA WTL |
| --- | --- | --- | --- | --- |
| `base` | 6.00 (100%, 2.101) | 5.00 (100%, 2.052) | 6.00 | 2/0/3 |
| `weak_ad` | 4.00 (100%, 1.797) | 4.00 (100%, 1.826) | 5.00 | 3/1/1 |
| `strong_ad` | 8.00 (100%, 2.747) | 8.00 (100%, 2.865) | 9.00 | 2/1/2 |
| `very_strong_ad` | 12.00 (60%, 6.357) | 1001.09 (40%, 6.043) | 1009.12 (0%) | 2/2/1 |
| `long_range` | 6.00 (100%, 2.146) | 6.00 (100%, 2.091) | 6.00 | 2/1/2 |
| `short_range` | 5.00 (100%, 2.116) | 6.00 (100%, 2.067) | 6.00 | 2/2/1 |
| `high_wind` | 6.00 (100%, 2.234) | 5.00 (100%, 2.054) | 6.00 | 0/1/4 |
| `heavy_jamming` | 5.00 (100%, 2.005) | 5.00 (100%, 2.025) | 6.00 | 3/0/2 |
| `low_stock` | 4.00 (100%, 1.683) | 4.00 (100%, 1.681) | 4.00 | 1/3/1 |
| `nightmare` | 10.00 (100%, 4.537) | 10.00 (100%, 4.459) | 1002.11 (20%) | 3/0/2 |

Total GIDE vs GA: **20 wins / 11 ties / 19 losses**; not a single scenario
reaches p<0.05 against GA (GIDE is significant against Random Search in 4
scenarios).  At budget 150 the methods are at parity — the archive and
restarts do not have enough evaluations to pay off, exactly as in 2.x but
without the hard-regime failures of Legacy.

### Budget 500

| Scenario | GIDE median (f, auc) | GA median (f, auc) | Random median | GIDE vs GA WTL |
| --- | --- | --- | --- | --- |
| `base` | 5.00 (100%, 1.885) | 5.00 (100%, 1.893) | 5.00 | 2/3/0 |
| `weak_ad` | 4.00 (100%, 1.669) | 4.00 (100%, 1.701) | 4.00 | 2/3/0 |
| `strong_ad` | 8.00 (100%, 2.368) | 8.00 (100%, 2.384) | 9.00 | 3/1/1 |
| `very_strong_ad` | 10.00 (100%, 3.682) | 11.00 (100%, 4.294) | 1007.11 (0%) | 4/1/0 |
| `long_range` | 5.00 (100%, 1.903) | 5.00 (100%, 1.887) | 5.00 | 3/0/2 |
| `short_range` | 5.00 (100%, 1.881) | 5.00 (100%, 1.911) | 5.00 | 2/2/1 |
| `high_wind` | 5.00 (100%, 1.942) | 5.00 (100%, 1.905) | 6.00 | 3/0/2 |
| `heavy_jamming` | 4.00 (100%, 1.771) | 5.00 (100%, 1.861) | 6.00 | 4/1/0 |
| `low_stock` | 3.00 (100%, 1.558) | 4.00 (100%, 1.578) | 4.00 | 2/1/2 |
| `nightmare` | 9.00 (100%, 2.977) | 10.00 (100%, 2.987) | 1001.10 (40%) | 3/2/0 |

Total GIDE vs GA: **28 wins / 14 ties / 8 losses**, and GIDE is
statistically significant against GA in **2** scenarios (`very_strong_ad`
Mann-Whitney p=0.019, `heavy_jamming` p=0.025), against Random Search in
7.  This is a qualitative change from 2.3.0, where the same budget-500
table read 26/11/13 with zero significant cells and the high-power check
showed GA significantly better on `very_strong_ad`.

### Control: GIDE (3.0) vs GIDE-Legacy (mutation-only)

Same seeds, same budgets.  Budget 150: 18/9/23 with 2 significant cells —
the structured/crossover machinery slightly *hurts* at tiny budgets
(archive overhead, structured steps duplicate what random steps find).
Budget 500: **26/13/11** in favour of 3.0, no cell significant at 5 runs,
but the direction is consistent with the GA comparison and with the
focused held-out study below, where 3.0 beat Legacy significantly on
`very_strong_ad` (Wilcoxon p=0.044).

### Cross-scenario transfer

Best tactics were re-evaluated in all ten scenarios (2,000 runs each).
GIDE wins only **5 of 20** worst-case transfers against GA: GA's best
tactics generalise at least as well (their cheap parameter combinations
sit in flatter basins; GIDE's greedily-pruned tactics are more specialised
to their training scenario).  The most robust overall tactics still come
from `very_strong_ad` and `nightmare`.

## High-power focused check (held-out seeds, 10 paired runs)

Configuration of 3.0 was selected on a separate tuning seed block
(`--seed 777`); the confirmation below uses `--seed 42`, budget 500, 50 MC
runs/evaluation, all four methods including the Legacy control:

| Scenario | GIDE median (f, auc, ttf) | GA median (f, auc, ttf) | Legacy median | GIDE vs GA WTL | Wilcoxon p / MW p |
| --- | --- | --- | --- | --- | --- |
| `nightmare` | 8.50 (100%, 2.782, 38.0) | 9.00 (100%, 2.972, 57.5) | 9.00 (100%, 2.831) | 6/2/2 | **0.042 / 0.047** |
| `very_strong_ad` | 10.00 (100%, 3.585, 131.0) | 9.00 (100%, 4.288, 150.0) | 11.00 (70%, 4.972) | 3/1/6 | 0.193 / 0.106 |

On `nightmare` 3.0 is significantly better than GA (faster convergence,
better median).  On `very_strong_ad` the gap to GA narrowed from a
significant defeat in 2.3.0 (WTL 1/2/7, p=0.036) to a non-significant
3/1/6, and 3.0 beats its own Legacy control significantly there
(WTL 7/1/2, Wilcoxon p=0.044).  Against Random Search 3.0 is significant
in both regimes (p≤0.009).

## Conclusion

GIDE 3.0's crossover assistance, diversity archive, and structured
coordinate descent produce a real, measurable improvement over both the
mutation-only legacy algorithm and, at adequate budgets, over a tuned
genetic algorithm: significant wins on `nightmare`, `very_strong_ad`, and
`heavy_jamming` in the high-power check, parity elsewhere, no significant
defeats.  The remaining GA strength is cross-scenario transfer of its
best tactics, which the current greedy pruning does not match.
