# GIDE architecture

Primary documentation is in English. Supplementary Russian version:
[ARCHITECTURE.ru.md](ARCHITECTURE.ru.md).

## 1. Layers and contracts

The code is split into a problem-independent core and one concrete problem.

| Layer | Implementation | Responsibility |
| --- | --- | --- |
| Contract | `gide/interfaces.py` | `Idea`, `IdeaGenerator`, `Simulator`, `EvaluationResult` |
| Search | `gide/core.py` | `GIDE`: sampling, greedy deepening, sideways moves, ILS restarts, budget |
| Caching | `gide/caching.py` | `CachingSimulator`: memoisation by effective signature + config fingerprint |
| Problem | `drone_problem/` | Tactic parameters, generation operators, Monte Carlo simulator, fitness |

`Simulator.evaluate` returns one ranking scalar.  `evaluate_detailed`
returns an `EvaluationResult(fitness, feasible, metrics)`; the drone
simulator fills in the hit probability, drone counts, and run count.
Ranking problems (flat fitness landscapes, hidden penalty cliffs) belong
in the encoding of that scalar — see section 3.

## 2. Search procedure (`GIDE.run`)

1. **Initial sample.** `num_initial_ideas` ideas are generated and ranked.
2. **Greedy deepening.** Seeds are walked one by one (top
   `num_seeds_to_deepen`, or all).  Each step generates
   `num_children_per_step` children — local improvements, plus full
   mutations with probability `mutation_probability` — and moves to the
   best child while it strictly improves the parent.  Equal-fitness
   children may be accepted as *sideways moves* up to `sideways_patience`
   times (signatures are tracked, so cycles are impossible).  A walk ends
   at the first non-improving step, at `max_deepening_depth`, or when the
   budget runs out.
3. **Iterated local search.** The global best is strongly perturbed
   (`generate_random_mutation`), deepened, and kept if it wins.
   `max_restarts` bounds this phase; a finite `max_evaluations` budget
   bounds it absolutely.

Stopping: the budget counts `simulator.evaluate` calls.  With
`CachingSimulator`, the number of *real* simulations is the miss count
(`simulator.misses`), while calls may hit the cache.  Experiments report
both numbers.  `target_fitness` stops the search as soon as the best
observed fitness reaches it.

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

Two-dimensional field, target at the origin, drones start at radius
≈200 m and fly straight at the target.  Roles differ: only **attackers**
can destroy the target; **scouts** carry no warhead but jam air defence.

### Start layout (formations and patterns are causal)

| Choice | Effect |
| --- | --- |
| `scout_formation=line` | Scouts on a simultaneous arc. |
| `scout_formation=wedge` | Leader closest to the target; followers trail at larger radii (staggered arrival). |
| `scout_formation=random` | Uniform random start angles/radii (per run). |
| `attack_pattern=frontal` | One simultaneous wave on one axis. |
| `attack_pattern=flank` | Early fixing wave (40%, starting closer) + later main wave on one offset axis. |
| `attack_pattern=pincer` | Two axes (0 and π); the second wave is slightly delayed. |
| `attack_pattern=swarm` | Evenly spread axes in four staggered waves. |

Approach axes by themselves do not change exposure (all paths have the
same length inside the zone); radii/wave timing do, through the channel
limit below.  Angles are still meaningful for visualisation.

### Air defence per step

1. Move all live drones towards the target (`approach_speed * DT`).
2. Attackers entering the target radius roll terminal accuracy: success
   probability 1 above `TERMINAL_SPEED_THRESHOLD = 22 m/s`, then
   `1 - 0.02 * (speed - 22)` (floor 0.5).  A miss expends the attacker.
3. The defence has `AD_CHANNELS = 3` engagement channels.  Each step it
   chooses up to 3 targets uniformly among drones in the detection zone
   (radius 80 m) plus, when `use_decoy` is set, `DECOY_COUNT = 2` phantom
   tracks that absorb engagements.  Simultaneous arrivals therefore
   saturate the defence.
4. A targeted drone is destroyed with probability
   `0.12 * altitude_band_mod * evasion_mod * jam`, where `jam` is
   `0.85 ** (live scouts in the zone)`, floored at 0.4.  Altitude bands
   are low (<50 m, ×0.6), mid (×1.0), high (×1.4); evasion modifiers are
   none ×1.0, zigzag ×0.7, barrel ×0.5.

The run succeeds when any attacker destroys the target.  The estimate is
the fraction of successes over `NUM_MONTE_CARLO_RUNS` (200 by default).

### Known modelling limitations

- No sectorised air defence: `frontal` vs `pincer` differ only through
  wave timing, not opposing axes facing separate defences.
- Saturation makes concentration attractive; real trade-offs (radar
  tracking quality per axis, interceptor inventory per site) are absent.
- Altitude is a three-step modifier, not weather/terrain physics.
  These are deliberate simplifications of a teaching model, not claims
  about real systems.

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
simulator configuration therefore cannot resurrect stale results.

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
  Curves shown are medians over runs; the JSON summary records final
  fitness, feasibility rate, and per-run diagnostics.  Because every
  method shares the per-idea simulator streams, ordering effects are
  eliminated.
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
