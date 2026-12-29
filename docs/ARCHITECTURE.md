# GIDE architecture

Primary documentation is in English. Supplementary Russian version:
[ARCHITECTURE.ru.md](ARCHITECTURE.ru.md).

## 1. Layers and contracts

The code is split into a problem-independent core and one concrete problem.

| Layer | Implementation | Responsibility |
| --- | --- | --- |
| Contract | `gide/interfaces.py` | `Idea`, `IdeaGenerator`, `Simulator`, `EvaluationResult` |
| Search | `gide/core.py` | `GIDE`: sampling, crossover-assisted greedy deepening, diverse elite archive, structured coordinate steps, ILS restarts, budget |
| Caching | `gide/caching.py` | `CachingSimulator`: memoisation by effective signature + config fingerprint |
| Problem | `drone_problem/` | Tactic parameters, generation operators, Monte Carlo simulator, fitness |

`Simulator.evaluate` returns one ranking scalar.  `evaluate_detailed`
returns an `EvaluationResult(fitness, feasible, metrics)`; the drone
simulator fills in the hit probability, drone counts, and run count.
Ranking problems (flat fitness landscapes, hidden penalty cliffs) belong
in the encoding of that scalar — see section 3.

## 2. Search procedure (`GIDE.run`)

1. **Initial sample.** `num_initial_ideas` ideas are generated and ranked.
2. **Diverse elite archive.** `GIDE` keeps the top `elite_pool_size`
   distinct ideas by fitness plus `elite_diversity_size` genotypically
   distinct ideas (greedy max-min Hamming distance over parameter dicts)
   among the best evaluated candidates, rebuilt lazily every
   `elite_refresh_interval` new distinct ideas.  This supplies genuinely
   different recombination partners instead of near-clones.
3. **Crossover-assisted greedy deepening.** Seeds are walked one by one
   (top `num_seeds_to_deepen`, or all).  Each step allocates
   `round(num_children_per_step * crossover_probability)` children to
   recombination (`generator.crossover(parent, mate)` with a diverse elite
   mate, plus optional local polish) and the remaining slots to local
   search: with probability `structured_step_probability` the generator's
   `structured_improvements` sweeps parameters in a rotating order and
   alternating direction (so every coordinate and direction is covered
   evenly); otherwise random improvement/mutation is used.  The walk
   moves to the best child while it strictly improves the parent,
   accepting up to `sideways_patience` equal-fitness sideways moves
   (signatures tracked, so cycles are impossible).  A walk ends at the
   first non-improving step, at `max_deepening_depth`, or when the budget
   runs out.
4. **Iterated local search (ILS).** A restart base is drawn from the global
   best or a fitness-biased elite (`restart_from_elite_probability`), then
   perturbed either by elite crossover (`ils_crossover_probability`) or by
   `generate_random_mutation`, deepened, and kept if it wins.
   `max_restarts` bounds this phase; a finite `max_evaluations` budget
   bounds it absolutely.  When `population_size > 0`, every second phase
   additionally runs a memetic population generation (crossover + local
   child per elite) before deepening its best offspring.

Setting `crossover_probability=0`, `ils_crossover_probability=0` and
`structured_step_probability=0` recovers the legacy mutation-only GIDE
(used as the ``GIDE-Legacy`` control in the scenario suite).

Stopping: the budget counts `simulator.evaluate` calls.  With
`CachingSimulator`, the number of *real* simulations is the miss count
(`simulator.misses`), while calls may hit the cache.  Experiments report
both numbers.  `target_fitness` stops the search as soon as the best
observed fitness reaches it.

Progress is emitted through the `gide.core` logger (structured logging;
`verbose` only maps to the logger level).  `n_workers > 1` evaluates each
child batch in a process pool with identical results for deterministic
per-idea simulators, and `checkpoint_path`/`resume` persist and restore
the best idea plus evaluation history between processes (section 5).

All randomness in the core flows through an injected `random.Random`;
generators receive their own injected instance.  No global random state
is used anywhere in the search path.

## 3. Fitness encoding (drone problem)

The reported feasibility flag uses `SUCCESS_THRESHOLD = 0.95`.  Ranking
uses a slightly stricter threshold,
`SUCCESS_THRESHOLD + FITNESS_SAFETY_MARGIN = 0.97`, so borderline ideas
estimated from finite Monte Carlo samples are pushed to improve instead
of being selected on noise (winner's curse).  With `n` deployed drones
and estimated hit probability `p`:

- `p >= 0.97`:  `fitness = n - (p - 0.97) * 0.1` — cheaper wins; at equal
  cost a larger margin wins.
- `p < 0.97`:   `fitness = 1000 + (0.97 - p) * 100 + n * 0.01` — the deficit
  dominates, then cost, so near-feasible ideas always outrank hopeless ones.

Every feasible idea outranks every infeasible one, and there is a usable
gradient on both sides of the boundary.  Two tactics that differ only by
altitude inside one band have identical fitness, because altitude enters
the simulator only through its band (see section 5).

## 4. Simulator model

Two-dimensional field, target starts at the origin, drones start at
radius ≈200 m and home at the target.  Roles differ: only **attackers**
can destroy the target; **scouts** carry no warhead but jam air defence.
Each run redraws wind (up to `WIND_MAX_SPEED = 3 m/s`, random direction)
and target velocity (up to `TARGET_SPEED_MAX = 2 m/s`): both shift each
drone's closing speed along its ray, bend the recorded path, and reduce
terminal accuracy (reduced-order homing model, see limitations).

### Start layout (formations and patterns are causal)

| Choice | Effect |
| --- | --- |
| `scout_formation=line` | Scouts on a simultaneous arc. |
| `scout_formation=wedge` | Leader closest to the target; followers trail at larger radii (staggered arrival). |
| `scout_formation=random` | Uniform random start angles/radii (per run). |
| `attack_pattern=frontal` | One simultaneous wave inside a single sector. |
| `attack_pattern=flank` | Early fixing wave (40%, starting closer) + later main wave on one offset axis. |
| `attack_pattern=pincer` | Two opposite sectors (π/4 and 5π/4); the second wave is slightly delayed. |
| `attack_pattern=swarm` | Evenly spread axes across all four sectors in staggered waves. |

Approach axes matter through sector assignment below (paths have the
same length inside the zone) and through radii/wave timing.  Concentrating
in one sector saturates only that sector's channels; spreading over
sectors faces the sum of all sector channels.

### Air defence per step

1. Move all live drones towards the target at their wind/target-adjusted
   closing speeds along their initial rays.
2. Attackers entering the target radius roll terminal accuracy: success
   probability starts at 1 and drops with approach speed above
   `TERMINAL_SPEED_THRESHOLD = 22 m/s` (`1 - 0.02 * (speed - 22)`), with
   the altitude-band factor (low ×0.9, mid/high ×1.0 — the low-altitude
   trade-off), and with per-run wind/target factors (floor 0.5 overall).
   A miss expends the attacker.
3. The defence is sectorised into four quadrants with
   `AD_CHANNELS_PER_SECTOR = 2` engagements each per step.  In every
   occupied sector it chooses targets uniformly among that sector's
   drones in the detection zone (radius 80 m) plus its share of
   `DECOY_COUNT = 2` phantom tracks (when decoys are used).  Every
   engagement consumes one interceptor from `INTERCEPTOR_STOCK = 80`;
   when the stock is empty the defence stops firing.
4. A targeted drone is destroyed with probability
   `0.12 * altitude_band_mod * evasion_mod * jam`, where `jam` is
   `0.85 ** (live scouts in the zone)`, floored at 0.4.  Altitude bands
   are low (<50 m, ×0.6), mid (×1.0), high (×1.4); evasion modifiers are
   none ×1.0, zigzag ×0.7, barrel ×0.5.

The run succeeds when any attacker destroys the target.  The estimate is
the fraction of successes over `NUM_MONTE_CARLO_RUNS` (200 by default).

### Known modelling limitations

- Wind and target motion use a reduced-order homing approximation
  (closing-speed shifts plus blended recorded paths), not full
  six-degree-of-freedom flight physics.
- Sectors are quadrants with identical channels; there is no per-site
  radar quality, tracking degradation, or interceptor reload model
  (the stock is simply finite).
- Altitude is a three-step modifier with a terminal trade-off, not
  weather/terrain physics.  These are deliberate simplifications of a
  teaching model, not claims about real systems.

## 5. Reproducibility and caching

Each estimation derives its NumPy stream from
`SHA256(seed | "evaluation" | effective_signature(idea))`, where the
effective signature collapses altitude to its band.  Consequences:

- results are independent of evaluation order and parallel-safe;
- equivalent tactics get identical estimates even without the cache;
- final validation uses a different base seed, so selection bias is
  measured rather than hidden.

`CachingSimulator` keys entries by
`SHA256(config_fingerprint | effective_signature)`.  Changing any
simulator configuration therefore cannot resurrect stale results.  An
optional `max_size` bounds the cache with LRU eviction.

Two operational notes: with `GIDE(n_workers > 1)` child batches are
evaluated in a process pool (each worker holds its own simulator/cache
copy, so the parent's cache counters do not reflect worker simulations —
`evaluations_used` remains the authoritative call count; per-idea RNG
derivation keeps results identical to sequential evaluation).  With
`checkpoint_path` set, the best idea, fitness, and full evaluation
history are written atomically (temp file + rename) after every phase;
`resume=True` restores them and continues with ILS restarts under the new
run's budget (the RNG stream itself is not restored).

## 6. Experiment protocol

- `experiments/run_gide.py` — one optimised run plus **independent
  validation** (fresh simulator, different seed, `--validation-runs`
  default 5000) with a Wilson 95% confidence interval.  All knobs are CLI
  flags; results are written to JSON (default `gide_result.json`;
  generated artifacts are git-ignored).
- `experiments/compare_methods.py` — GIDE vs random search vs a genetic
  algorithm (tournament selection, uniform crossover, mutation,
  elitism) under the same `simulator.evaluate` budget.  GIDE receives
  the budget as `max_evaluations`; methods that stop early are padded
  and their actual evaluation/unique-simulation counts are reported.
  Curves shown are medians over runs with IQR bands; the JSON summary
  records final fitness, bootstrap median CIs, Mann-Whitney comparisons
  against GIDE, feasibility rate, and per-run diagnostics.  Because every
  method shares the per-idea simulator streams, ordering effects are
  eliminated.
- `experiments/ablation.py` — one-factor-at-a-time sensitivity of the GIDE
  hyperparameters (mutation probability, children per step, depth, ILS
  restarts, seeds deepened) under a fixed evaluation budget, summarised by
  median fitness and feasible rate per level.
- `experiments/robustness.py` — a fixed candidate portfolio scored under
  several air-defence scenarios (base/strong/weak/long-range); per-scenario
  and worst-case (robust) Pareto fronts over (drones, hit probability).
- Committed reference artifacts live in `experiments/baseline/` (tracked,
  unlike the git-ignored top-level outputs) with exact regeneration
  commands.  Current headline numbers: the default run validates a
  5-drone tactic at P=0.980 (95% CI 0.976–0.984); the 10-run comparison
  (budget 150) yields medians GIDE 5.0 / GA 5.5 / Random 6.0 with bootstrap
  CIs and Mann–Whitney p=0.087 (vs Random) and p=0.968 (vs GA) — no
  significant advantage at 0.05; ablation signals favour stronger mutation
  and ILS restarts; under the strong-AD scenario no portfolio candidate is
  feasible.
- `experiments/scenario_suite.py` — the broadest comparison: 10 air-defence
  regimes × 2 budgets × repeated paired seeds, with bootstrap CIs, paired
  Wilcoxon/Mann-Whitney tests, win/tie/loss counts, AUC of best-fitness
  curves, time-to-first-feasible, and cross-scenario transfer of the best
  tactics.  Results and conclusions are in
  `experiments/baseline/SCENARIOS.md` (GIDE 3.0: no significant advantage
  at budget 150, significant wins vs GA at budget 500 on the hardest
  regimes, and a 10-seed held-out confirmation including the Legacy
  control).
- `experiments/plot_results.py` — redraws the convergence curve from a
  saved result JSON (symlog axis, since fitness spans the penalty cliff).

Fitness values around and above the penalty boundary (≥1000) are not
interpretable as drone counts; feasibility is reported separately in all
outputs for exactly that reason.

## 7. Extending to a new problem

Implement `Idea` (`clone`, `to_dict`), `IdeaGenerator`
(`generate_initial`, `generate_improvement`, `generate_random_mutation`),
and `Simulator` (`evaluate`, optionally `evaluate_detailed` and
`effective_signature`).  Inject seeded RNG instances into the generator
and into `GIDE(rng=...)` for reproducibility.  Optionally wrap the
simulator in `CachingSimulator`.  No core changes are needed.
