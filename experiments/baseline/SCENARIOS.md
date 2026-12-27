# Multi-scenario benchmark results

Primary documentation is in English. Supplementary Russian version:
[SCENARIOS.ru.md](SCENARIOS.ru.md).

`experiments/scenario_suite.py` compares GIDE, a genetic algorithm, and
random search across ten air-defence regimes at two evaluation budgets
(150 and 500), with 5 independent seeded runs per scenario/method/budget,
100 Monte Carlo runs per evaluation, and 2,000 runs for cross-scenario
tactic transfer.  All methods share the same budget of
`simulator.evaluate` calls and order-independent per-idea RNG streams.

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
bootstrap CIs, paired Wilcoxon/Mann-Whitney, win/tie/loss, cross-scenario
transfer) and `scenario_suite_results_summary.png` (median convergence and
worst-case transfer bars).

## Headline results (5 runs per cell)

Legend: `median final fitness` (lower is better; ≥1000 = infeasible),
`f` = fraction of feasible runs, `auc` = mean symlog area under the
best-fitness curve (lower is better), `WTL` = GIDE wins/ties/losses vs GA
over the 5 paired seeds.

### Budget 150

| Scenario | GIDE median (f, auc) | GA median (f, auc) | Random median | GIDE vs GA WTL |
| --- | --- | --- | --- | --- |
| `base` | 5.00 (100%, 2.049) | 5.00 (100%, 2.052) | 6.00 | 3/0/2 |
| `weak_ad` | 4.00 (100%, 1.829) | 4.00 (100%, 1.826) | 5.00 | 3/1/1 |
| `strong_ad` | 9.00 (100%, 2.756) | 8.00 (100%, 2.865) | 9.00 | 2/1/2 |
| `very_strong_ad` | 11.00 (60%, 5.929) | 1001.09 (40%, 6.043) | 1009.12 (0%) | 3/0/2 |
| `long_range` | 5.00 (100%, 2.165) | 6.00 (100%, 2.091) | 6.00 | 3/1/1 |
| `short_range` | 5.00 (100%, 2.081) | 6.00 (100%, 2.067) | 6.00 | 2/2/1 |
| `high_wind` | 6.00 (100%, 2.170) | 5.00 (100%, 2.054) | 6.00 | 1/0/4 |
| `heavy_jamming` | 5.00 (100%, 2.059) | 5.00 (100%, 2.025) | 6.00 | 0/2/3 |
| `low_stock` | 4.00 (100%, 1.742) | 4.00 (100%, 1.681) | 4.00 | 0/3/2 |
| `nightmare` | 1001.10 (40%, 6.494) | 10.00 (100%, 4.459) | 1002.11 (20%) | 2/0/3 |

Total GIDE vs GA: **19 wins / 10 ties / 21 losses**; not a single
scenario reaches p<0.05 (Wilcoxon or Mann-Whitney).  The easiest
explanations: at budget 150 the method is dominated by seed luck, and GA
with crossover is a genuinely strong baseline on this landscape.

### Budget 500

| Scenario | GIDE median (f, auc) | GA median (f, auc) | Random median | GIDE vs GA WTL |
| --- | --- | --- | --- | --- |
| `base` | 5.00 (100%, 1.837) | 5.00 (100%, 1.893) | 5.00 | 3/2/0 |
| `weak_ad` | 4.00 (100%, 1.665) | 4.00 (100%, 1.701) | 4.00 | 3/2/0 |
| `strong_ad` | 8.00 (100%, 2.367) | 8.00 (100%, 2.384) | 9.00 | 3/0/2 |
| `very_strong_ad` | 10.00 (80%, 4.519) | 11.00 (100%, 4.294) | 1007.11 (0%) | 3/1/1 |
| `long_range` | 5.00 (100%, 1.920) | 5.00 (100%, 1.887) | 5.00 | 2/1/2 |
| `short_range` | 5.00 (100%, 1.838) | 5.00 (100%, 1.911) | 5.00 | 3/1/1 |
| `high_wind` | 5.00 (100%, 1.967) | 5.00 (100%, 1.905) | 6.00 | 1/1/3 |
| `heavy_jamming` | 5.00 (100%, 1.840) | 5.00 (100%, 1.861) | 6.00 | 3/0/2 |
| `low_stock` | 4.00 (100%, 1.632) | 4.00 (100%, 1.578) | 4.00 | 1/3/1 |
| `nightmare` | 9.00 (100%, 3.607) | 10.00 (100%, 2.987) | 1001.10 (40%) | 4/0/1 |

Total GIDE vs GA: **26 wins / 11 ties / 13 losses** — a clear directional
trend, but still **zero** statistically significant scenarios at 5 runs.
Against Random Search, GIDE reaches p<0.05 in 3 scenarios (`base`,
`very_strong_ad`, `nightmare`), confirming that the suite can detect real
differences when they exist.  GIDE's advantage grows with budget (ILS
restarts and deepening need evaluations to pay off), while GA's crossover
makes it a tough competitor on moderate budgets.

### Cross-scenario transfer

Each scenario's best GIDE and GA tactic was re-evaluated in all ten
scenarios (2,000 runs each).  GIDE wins 9 / loses 11 worst-case transfers
over the 20 (scenario × budget) pairs — no transfer advantage either.
The most robust tactics overall come from `very_strong_ad` and `nightmare`
(worst-case P≈0.87–0.95 across all scenarios); tactics tuned on `base`
fail badly under severe defence (worst-case P≈0.05–0.16).

## High-power focused check (10 paired runs)

To test whether the budget-500 trend survives more seeds, a focused run on
the two hardest regimes was executed with 10 paired seeds, budget 500 and
50 MC runs/evaluation:

```bash
python -m experiments.scenario_suite \
  --scenarios nightmare,very_strong_ad --budgets 500 \
  --runs 10 --mc-runs 50 --validation-runs 1000 --workers 4 \
  --output experiments/baseline/scenario_high_power.json --no-plot
```

| Scenario | GIDE median (f, auc, ttf) | GA median (f, auc, ttf) | Random median | GIDE vs GA WTL | Wilcoxon p | MW p |
| --- | --- | --- | --- | --- | --- | --- |
| `nightmare` | 9.00 (100%, 3.144, 35.0) | 9.00 (100%, 2.972, 57.5) | 11.00 (70%) | 6/0/4 | 1.000 | 0.939 |
| `very_strong_ad` | 11.00 (80%, 4.988, 245.5) | 9.00 (100%, 4.288, 150.0) | 1005.09 (0%) | 1/2/7 | **0.036** | **0.020** |

Against Random Search GIDE is significantly better in both regimes
(`nightmare` Wilcoxon p=0.036 / MW p=0.007; `very_strong_ad` p=0.006 /
p=0.003).  Against GA it is indistinguishable on `nightmare` and
**significantly worse on `very_strong_ad`**, where GA's crossover combines
good partial tactics reliably while GIDE's greedy walks get stuck more
often (20% infeasible runs, higher AUC, later time-to-first-feasible).

## Conclusion

Across 10 scenarios × 2 budgets, **GIDE has no statistically proven
advantage over a well-tuned GA**; on the hardest regime with 10 paired
seeds GA is significantly better.  GIDE does reliably beat random search
in hard regimes and reaches feasibility faster on `nightmare`, but the
honest scientific statement is: GIDE is a competitive alternative to GA
on this problem, **not** an improvement over it.  The crossover operator
of GA is the main reason; if GIDE is to beat GA, hybridising
deepening with crossover is the most promising next step.
